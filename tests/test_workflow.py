"""Deterministic Pytest suite for multi-agent workflow orchestration."""

from __future__ import annotations

import pytest

from app.db.database import DatabaseManager
from app.models.schemas import BidDecision, HumanDecision, RunStatus
from app.orchestrator.workflow import BidDecisionOrchestrator, WorkflowResumeError
from app.rag.policy_retriever import PolicyRetriever
from app.utils.resilience import LLMTimeoutError
from tests.conftest import (
    ScriptedMockLLMClient,
    make_simple_pdf_bytes,
    packet_1_icmr_extracted,
    packet_1_icmr_risk_audit,
    packet_2_ignou_extracted,
    packet_3_iit_ropar_extracted,
    packet_3_iit_ropar_risk_audit,
)


def test_happy_path_go_decision(
    seeded_db: DatabaseManager, policy_retriever: PolicyRetriever
) -> None:
    """1. Happy path (GO) — Packet 1 (ICMR): passes deterministic checks and low-risk audit."""
    mock_llm = ScriptedMockLLMClient(
        [packet_1_icmr_extracted(), packet_1_icmr_risk_audit()]
    )
    orch = BidDecisionOrchestrator(
        db=seeded_db, llm_client=mock_llm, policy_retriever=policy_retriever
    )
    pdf = make_simple_pdf_bytes(["Bid Number: GEM/2025/B/6950738", "3 year onsite warranty"])

    result = orch.analyze_tender(pdf, "packet_1_GEM_2025_B_6950738.pdf")

    assert result.status == RunStatus.COMPLETED
    assert result.decision == BidDecision.GO
    assert result.hitl_required is False
    assert result.eligibility_report is not None
    assert result.eligibility_report.is_eligible is True
    assert result.eligibility_report.computed_3yr_avg_turnover_lakhs == 84.0
    assert result.risk_audit is not None
    assert len(result.citations) >= 4

    trace = orch.get_run_trace(result.run_id)
    assert trace is not None
    assert trace.total_retries == 0
    executed_nodes = [t.node_name for t in trace.traces]
    assert executed_nodes == [
        "parse_documents",
        "extract_tender",
        "verify_eligibility",
        "audit_risks",
        "finalize_decision",
    ]


def test_deterministic_eligibility_failure_short_circuits_no_go(
    seeded_db: DatabaseManager, policy_retriever: PolicyRetriever
) -> None:
    """2. Hard gate (NO_GO) — Packet 2 (IGNOU): 84L avg turnover < 120L required; Risk Auditor skipped."""
    # Only ONE LLM response provided — proving Risk Auditor is never invoked after hard gate failure!
    mock_llm = ScriptedMockLLMClient([packet_2_ignou_extracted()])
    orch = BidDecisionOrchestrator(
        db=seeded_db, llm_client=mock_llm, policy_retriever=policy_retriever
    )
    pdf = make_simple_pdf_bytes(["Bid Number: GEM/2025/B/6985823", "Min Turnover: 120 Lakh"])

    result = orch.analyze_tender(pdf, "packet_2_GEM_2025_B_6985823.pdf")

    assert result.status == RunStatus.COMPLETED
    assert result.decision == BidDecision.NO_GO
    assert result.hitl_required is False
    assert result.eligibility_report is not None
    assert result.eligibility_report.is_eligible is False
    assert any("120.0 Lakhs" in f for f in result.eligibility_report.hard_failures)
    assert result.risk_audit is None
    assert len(mock_llm.calls) == 1  # Strictly extractor only; verifier=0 LLM, auditor=skipped

    trace = orch.get_run_trace(result.run_id)
    assert trace is not None
    audit_steps = [t for t in trace.traces if t.node_name == "audit_risks"]
    assert len(audit_steps) == 1 and audit_steps[0].status == "SKIPPED"


def test_validation_retry_recovery_for_extractor_and_risk_auditor(
    seeded_db: DatabaseManager, policy_retriever: PolicyRetriever
) -> None:
    """3a. Bounded retry recovery: Extractor schema failure + Risk Auditor missing citation recover via feedback."""
    invalid_extraction = {
        "bid_number": "X",  # Violates min_length=3 and omits required fields/citations
    }
    invalid_audit_missing_citation = {
        "overall_risk_level": "LOW",
        "escalation_required": False,
        "risk_flags": [
            {
                "title": "Warranty Check",
                "severity": "LOW",
                "policy_section": "Warranty Rule",  # Invalid format! Must be 'Policy Section X.Y'
                "tender_citation": "Page 5",
                "reasoning": "3 years onsite warranty is acceptable.",
                "requires_escalation": False,
            }
        ],
        "retrieved_policy_sections": [],
        "summary": "Acceptable commercial terms overall.",
    }

    mock_llm = ScriptedMockLLMClient(
        [
            invalid_extraction,
            packet_1_icmr_extracted(),
            invalid_audit_missing_citation,
            packet_1_icmr_risk_audit(),
        ]
    )
    orch = BidDecisionOrchestrator(
        db=seeded_db,
        llm_client=mock_llm,
        policy_retriever=policy_retriever,
        max_validation_retries=2,
    )
    pdf = make_simple_pdf_bytes(["Bid Number: GEM/2025/B/6950738"])

    result = orch.analyze_tender(pdf, "packet_1_GEM_2025_B_6950738.pdf")

    assert result.status == RunStatus.COMPLETED
    assert result.decision == BidDecision.GO

    # Confirm structured feedback was injected into retry prompts
    assert "PREVIOUS OUTPUT FAILED VALIDATION" in mock_llm.calls[1]["user_prompt"]
    assert "PREVIOUS AUDIT OUTPUT FAILED CITATION/SCHEMA VALIDATION" in mock_llm.calls[3]["user_prompt"]

    trace = orch.get_run_trace(result.run_id)
    assert trace is not None
    assert trace.retry_counts == {"extract_tender": 1, "audit_risks": 1}
    assert trace.total_retries == 2


def test_validation_retry_hard_cap_prevents_infinite_loop(
    seeded_db: DatabaseManager, policy_retriever: PolicyRetriever
) -> None:
    """3b. Hard cap: persistent hallucinated policy section stops after exactly 2 retries (3 attempts total)."""
    hallucinated_audit = {
        "overall_risk_level": "LOW",
        "escalation_required": False,
        "risk_flags": [
            {
                "title": "Invented Clause",
                "severity": "LOW",
                "policy_section": "Policy Section 9.9",  # Valid regex, NOT in internal_bid_policy.md!
                "policy_quote": "Invented policy text.",
                "tender_citation": "Page 1",
                "reasoning": "Hallucinated policy clause reference.",
                "requires_escalation": False,
            }
        ],
        "retrieved_policy_sections": [],
        "summary": "Hallucinated policy audit summary.",
    }

    mock_llm = ScriptedMockLLMClient(
        [
            packet_1_icmr_extracted(),
            hallucinated_audit,  # attempt 1
            hallucinated_audit,  # retry 1 (attempt 2)
            hallucinated_audit,  # retry 2 (attempt 3 -> hard stop)
        ]
    )
    orch = BidDecisionOrchestrator(
        db=seeded_db,
        llm_client=mock_llm,
        policy_retriever=policy_retriever,
        max_validation_retries=2,
    )
    pdf = make_simple_pdf_bytes(["Bid Number: GEM/2025/B/6950738"])

    result = orch.analyze_tender(pdf, "packet_1.pdf")

    assert result.status == RunStatus.FAILED
    assert result.decision is None
    assert "exceeded max retries (2)" in result.decision_rationale

    trace = orch.get_run_trace(result.run_id)
    assert trace is not None
    audit_attempts = [t for t in trace.traces if t.node_name == "audit_risks"]
    assert len(audit_attempts) == 3
    assert [t.status for t in audit_attempts] == ["RETRYING", "RETRYING", "FAILED"]


def test_hitl_checkpointing_pause_and_resume_approve_and_reject(
    seeded_db: DatabaseManager, policy_retriever: PolicyRetriever
) -> None:
    """4. HITL flow — Packet 3 (IIT Ropar + Corrigendum C1): pauses in SQLite, resumes on APPROVE & REJECT."""
    pdf = make_simple_pdf_bytes(["Bid Number: GEM/2025/B/6826106", "OPTION CLAUSE 25%"])
    corr = b"Bid Corrigendum: GEM/2025/B/6826106-C1\n1. OPTION CLAUSE: 30%\n2. 5-year warranty mandatory"

    # Run A -> APPROVE
    mock_llm_a = ScriptedMockLLMClient(
        [packet_3_iit_ropar_extracted(), packet_3_iit_ropar_risk_audit()]
    )
    orch_a = BidDecisionOrchestrator(
        db=seeded_db, llm_client=mock_llm_a, policy_retriever=policy_retriever
    )
    paused_a = orch_a.analyze_tender(
        pdf,
        "packet_3_GEM_2025_B_6826106.pdf",
        corrigendum_bytes=corr,
        corrigendum_filename="packet_3_corrigendum_C1.txt",
    )

    assert paused_a.status == RunStatus.PAUSED_FOR_HUMAN_REVIEW
    assert paused_a.decision == BidDecision.ESCALATE_TO_BID_MANAGER
    assert paused_a.hitl_required is True
    assert paused_a.extracted_tender is not None
    assert paused_a.extracted_tender.option_clause_percent == 30.0
    assert len(paused_a.extracted_tender.amendments) == 3

    # Verify state is checkpointed in SQLite and resumable by a brand-new orchestrator instance
    orch_restarted = BidDecisionOrchestrator(
        db=seeded_db, llm_client=ScriptedMockLLMClient([]), policy_retriever=policy_retriever
    )
    resumed_a = orch_restarted.resume_run(
        run_id=paused_a.run_id,
        human_decision=HumanDecision.APPROVE,
        reviewer_notes="OEM HP confirmed 5-year warranty pricing fits within margin.",
    )
    assert resumed_a.status == RunStatus.COMPLETED
    assert resumed_a.previous_decision == BidDecision.ESCALATE_TO_BID_MANAGER
    assert resumed_a.final_decision == BidDecision.GO

    # Double-resume must fail cleanly
    with pytest.raises(WorkflowResumeError):
        orch_restarted.resume_run(paused_a.run_id, HumanDecision.REJECT, "Too late")

    # Run B -> REJECT
    mock_llm_b = ScriptedMockLLMClient(
        [packet_3_iit_ropar_extracted(), packet_3_iit_ropar_risk_audit()]
    )
    orch_b = BidDecisionOrchestrator(
        db=seeded_db, llm_client=mock_llm_b, policy_retriever=policy_retriever
    )
    paused_b = orch_b.analyze_tender(
        pdf, "packet_3.pdf", corrigendum_bytes=corr, corrigendum_filename="c1.txt"
    )
    resumed_b = orch_b.resume_run(
        run_id=paused_b.run_id,
        human_decision=HumanDecision.REJECT,
        reviewer_notes="30% unpriced option clause risk is unacceptable for current hardware volatility.",
    )
    assert resumed_b.status == RunStatus.COMPLETED
    assert resumed_b.final_decision == BidDecision.NO_GO


def test_transient_timeout_resilience_recovers_cleanly(
    seeded_db: DatabaseManager, policy_retriever: PolicyRetriever
) -> None:
    """5. Tool resilience: transient LLMTimeoutError recovers automatically via backoff without crashing."""
    mock_llm = ScriptedMockLLMClient(
        [
            LLMTimeoutError("Simulated gateway timeout 504"),
            packet_1_icmr_extracted(),
            packet_1_icmr_risk_audit(),
        ]
    )
    orch = BidDecisionOrchestrator(
        db=seeded_db,
        llm_client=mock_llm,
        policy_retriever=policy_retriever,
        max_transient_retries=2,
        transient_backoff_seconds=0.0,
    )
    pdf = make_simple_pdf_bytes(["Bid Number: GEM/2025/B/6950738"])

    result = orch.analyze_tender(pdf, "packet_1.pdf")
    assert result.status == RunStatus.COMPLETED
    assert result.decision == BidDecision.GO

    trace = orch.get_run_trace(result.run_id)
    assert trace is not None
    extract_step = next(t for t in trace.traces if t.node_name == "extract_tender")
    statuses = [tc.status for tc in extract_step.tool_calls]
    assert statuses == ["TRANSIENT_ERROR_RETRIED", "SUCCESS"]
