"""Tests for scalable multi-query RAG, optional hybrid RRF, and verbatim policy_quote verification."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.agents.eligibility_verifier import EligibilityVerifier
from app.agents.risk_auditor import CitationValidationError, CommercialRiskAuditorAgent
from app.db.database import DatabaseManager
from app.models.schemas import ExtractedTenderData
from app.rag.policy_retriever import PolicyRetriever
from tests.conftest import (
    ScriptedMockLLMClient,
    packet_1_icmr_extracted,
    packet_1_icmr_risk_audit,
)


def test_dynamic_new_policy_clause_retrieved_without_hardcoding(
    tmp_path: Path, seeded_db: DatabaseManager
) -> None:
    """Adding a brand-new policy clause works via extracted citations with zero Python code changes."""
    policy_file = tmp_path / "expanded_policy.md"
    policy_file.write_text(
        "# Policy\n\n"
        "## Section 2: Technical\n"
        "- **2.1 Warranty Duration:** Standard hardware bids with up to 3 years of onsite warranty are LOW risk.\n"
        "## Section 4: Penalties\n"
        "- **4.1 Liquidated Damages Cap:** Liquidated damages exceeding 10% of contract value are HIGH risk and require escalation.\n",
        encoding="utf-8",
    )
    retriever = PolicyRetriever(policy_file)

    payload = packet_1_icmr_extracted()
    payload["field_citations"].append(
        {
            "field_name": "liquidated_damages",
            "source_doc": "BASE_PDF",
            "page_or_section": "Page 8, LD Clause",
            "quote": "Liquidated damages up to 15% of contract value for delivery delay",
        }
    )
    tender = ExtractedTenderData.model_validate(payload)
    eligibility, _ = EligibilityVerifier(db=seeded_db).verify(tender)

    queries = CommercialRiskAuditorAgent._build_rag_queries(tender, eligibility)
    assert all("None" not in q for q in queries)

    hits = retriever.retrieve_multi(queries, top_k_per_query=2, max_results=5)
    assert "Policy Section 4.1" in {c.section_id for c in hits}


def test_hybrid_bm25_rrf_resolves_synonym_mismatch(policy_retriever: PolicyRetriever) -> None:
    """When embed_fn is supplied, dense similarity retrieves clauses even with zero keyword overlap."""
    def fake_embed(texts: list[str]) -> list[list[float]]:
        vecs: list[list[float]] = []
        for t in texts:
            low = t.lower()
            if "security collateral" in low or "epbg" in low:
                vecs.append([1.0, 0.0])
            else:
                vecs.append([0.0, 1.0])
        return vecs

    hybrid = PolicyRetriever(policy_retriever.policy_path, embed_fn=fake_embed)
    assert hybrid.retrieval_mode == "hybrid_bm25_rrf"

    hits = hybrid.retrieve("security collateral", top_k=1)
    assert hits[0].section_id == "Policy Section 1.3"
    assert hits[0].score > 0.0


def test_auditor_rejects_fabricated_policy_quote(
    seeded_db: DatabaseManager, policy_retriever: PolicyRetriever
) -> None:
    """Valid policy_section with a fabricated policy_quote must fail grounding validation."""
    tender = ExtractedTenderData.model_validate(packet_1_icmr_extracted())
    eligibility, _ = EligibilityVerifier(db=seeded_db).verify(tender)

    bad_audit = packet_1_icmr_risk_audit()
    bad_audit["risk_flags"][0]["policy_quote"] = "Completely invented rule never written in policy."

    auditor = CommercialRiskAuditorAgent(
        llm_client=ScriptedMockLLMClient([bad_audit]),
        policy_retriever=policy_retriever,
    )
    with pytest.raises(CitationValidationError, match="policy_quote does not match"):
        auditor.run(tender, eligibility)


def test_auditor_rejects_section_not_in_retrieved_chunks(
    tmp_path: Path, seeded_db: DatabaseManager
) -> None:
    """Citing a real policy section that was NOT retrieved for this tender must be rejected."""
    policy_file = tmp_path / "policy.md"
    policy_file.write_text(
        "# Policy\n\n"
        "## Section 2: Technical\n"
        "- **2.1 Warranty Duration:** Standard hardware bids with up to 3 years of onsite warranty are LOW risk.\n"
        "## Section 5: Compliance\n"
        "- **5.1 Cybersecurity Audit:** Vendors must maintain SOC2 Type II certification.\n",
        encoding="utf-8",
    )
    retriever = PolicyRetriever(policy_file)
    tender = ExtractedTenderData.model_validate(packet_1_icmr_extracted())
    eligibility, _ = EligibilityVerifier(db=seeded_db).verify(tender)

    unretrieved_audit = {
        "overall_risk_level": "LOW",
        "escalation_required": False,
        "risk_flags": [
            {
                "title": "Unretrieved Compliance Rule",
                "severity": "LOW",
                "policy_section": "Policy Section 5.1",
                "policy_quote": "Vendors must maintain SOC2 Type II certification.",
                "tender_citation": "Base PDF Page 1",
                "reasoning": "Trying to cite a clause that was never retrieved.",
                "requires_escalation": False,
            }
        ],
        "retrieved_policy_sections": ["Policy Section 5.1"],
        "summary": "Audit attempting to cite an unretrieved clause.",
    }

    auditor = CommercialRiskAuditorAgent(
        llm_client=ScriptedMockLLMClient([unretrieved_audit]),
        policy_retriever=retriever,
    )
    with pytest.raises(CitationValidationError, match="was not in the retrieved policy clauses"):
        auditor.run(tender, eligibility)


def test_retrieve_multi_batches_embeddings_in_single_call(policy_retriever: PolicyRetriever) -> None:
    """Multiple sub-queries must be embedded in a single batch call, not one call per query."""
    call_sizes: list[int] = []

    def tracking_embed(texts: list[str]) -> list[list[float]]:
        call_sizes.append(len(texts))
        return [[1.0, 0.0] if "warranty" in t.lower() else [0.0, 1.0] for t in texts]

    hybrid = PolicyRetriever(policy_retriever.policy_path, embed_fn=tracking_embed)
    assert len(call_sizes) == 1  # 1 batch call at index time

    hits = hybrid.retrieve_multi(["5 year warranty", "10 day CRAC payment", "ePBG 5%"])
    assert len(call_sizes) == 2  # Exactly 1 batch call for all 3 sub-queries
    assert call_sizes[1] == 3
    assert len(hits) >= 2


def test_hybrid_retriever_falls_back_to_bm25_on_embedding_failure(
    policy_retriever: PolicyRetriever,
) -> None:
    """Embedding errors at startup or query time must degrade cleanly to BM25 without crashing."""
    def broken_embed(texts: list[str]) -> list[list[float]]:
        raise RuntimeError("Embedding API 503 unavailable")

    retriever = PolicyRetriever(policy_retriever.policy_path, embed_fn=broken_embed)
    assert retriever.retrieval_mode == "bm25"
    hits = retriever.retrieve("5 year onsite OEM warranty", top_k=1)
    assert hits[0].section_id == "Policy Section 2.1"

    # Also test query-time failure after indexing succeeded
    calls = {"n": 0}

    def flaky_embed(texts: list[str]) -> list[list[float]]:
        calls["n"] += 1
        if calls["n"] == 1:
            return [[1.0, 0.0] for _ in texts]
        raise RuntimeError("Transient query embedding timeout")

    flaky_retriever = PolicyRetriever(policy_retriever.policy_path, embed_fn=flaky_embed)
    assert flaky_retriever.retrieval_mode == "hybrid_bm25_rrf"
    multi_hits = flaky_retriever.retrieve_multi(["5 year onsite OEM warranty"])
    assert multi_hits[0].section_id == "Policy Section 2.1"


def test_build_embed_fn_respects_provider_and_toggle() -> None:
    from app.config import Settings
    from app.llm.client import build_embed_fn

    assert build_embed_fn(Settings(llm_provider="mock", enable_hybrid_rag=True)) is None
    assert (
        build_embed_fn(
            Settings(llm_provider="gemini", gemini_api_key="dummy", enable_hybrid_rag=False)
        )
        is None
    )
    assert build_embed_fn(Settings(llm_provider="gemini", gemini_api_key="")) is None
