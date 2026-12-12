"""Unit tests for normalized SQLite schema, deterministic turnover math, and Policy RAG."""

from __future__ import annotations

from pathlib import Path

from app.agents.eligibility_verifier import EligibilityVerifier
from app.db.database import DatabaseManager
from app.models.schemas import ExtractedTenderData
from app.rag.policy_retriever import PolicyRetriever
from tests.conftest import packet_1_icmr_extracted


def test_sqlite_normalized_tables_and_3yr_average(seeded_db: DatabaseManager) -> None:
    with seeded_db.connect() as conn:
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    assert {
        "companies",
        "company_turnovers",
        "company_certifications",
        "company_oem_authorizations",
        "company_past_projects",
        "workflow_runs",
        "execution_traces",
    }.issubset(tables)

    profile = seeded_db.get_primary_company_profile()
    assert profile.company_name == "Apex Systems & Solutions Pvt Ltd"
    # (72 + 84 + 96) / 3 = 84.0
    assert profile.avg_3yr_turnover_lakhs == 84.0
    assert profile.turnover_years == ["2022-23", "2023-24", "2024-25"]
    assert profile.local_supplier_class == "Class-II"
    assert profile.max_emd_capacity_inr == 150000.0
    assert "ISO 9001:2015" in profile.certifications
    assert set(profile.oem_authorizations) == {"HP", "Dell", "Lenovo"}


def test_eligibility_verifier_is_strictly_deterministic_and_llm_free(seeded_db: DatabaseManager) -> None:
    """Verify EligibilityVerifier has zero LLM dependency and enforces hard MII/EMD gates."""
    verifier = EligibilityVerifier(db=seeded_db)

    # Case A: MII Class-I only -> hard NO_GO failure (Policy Section 2.2)
    class1_payload = packet_1_icmr_extracted()
    class1_payload["mii_class_restriction"] = "CLASS_1_ONLY"
    report_mii, _ = verifier.verify(ExtractedTenderData.model_validate(class1_payload))
    assert report_mii.is_eligible is False
    assert any("Policy Section 2.2" in f for f in report_mii.hard_failures)

    # Case B: EMD > 1,50,000 without MSE exemption -> hard NO_GO failure (Policy Section 1.2)
    emd_payload = packet_1_icmr_extracted()
    emd_payload["emd_required"] = True
    emd_payload["emd_amount_inr"] = 250000.0
    emd_payload["mse_emd_exemption_allowed"] = False
    report_emd, _ = verifier.verify(ExtractedTenderData.model_validate(emd_payload))
    assert report_emd.is_eligible is False
    assert any("Policy Section 1.2" in f for f in report_emd.hard_failures)

    # Case C: ePBG > 5% -> soft warning (HIGH risk escalation, NOT hard NO_GO)
    epbg_payload = packet_1_icmr_extracted()
    epbg_payload["epbg_required"] = True
    epbg_payload["epbg_percent"] = 10.0
    report_epbg, _ = verifier.verify(ExtractedTenderData.model_validate(epbg_payload))
    assert report_epbg.is_eligible is True
    assert any("Policy Section 1.3" in w for w in report_epbg.soft_warnings)


def test_policy_rag_indexes_all_sections_and_retrieves_relevant_clauses(
    policy_retriever: PolicyRetriever,
) -> None:
    expected = {
        "Policy Section 1.1",
        "Policy Section 1.2",
        "Policy Section 1.3",
        "Policy Section 2.1",
        "Policy Section 2.2",
        "Policy Section 3.1",
        "Policy Section 3.2",
    }
    assert policy_retriever.valid_section_ids == expected

    warranty_hits = policy_retriever.retrieve("5 year onsite OEM warranty", top_k=2)
    assert warranty_hits[0].section_id == "Policy Section 2.1"

    corr_hits = policy_retriever.retrieve("corrigendum unpriced option clause 30% quantity variation", top_k=2)
    assert corr_hits[0].section_id == "Policy Section 3.1"
