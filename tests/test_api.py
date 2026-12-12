"""FastAPI endpoint integration tests using TestClient with mocked LLM responses."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.db.database import DatabaseManager
from app.main import create_app
from app.orchestrator.workflow import BidDecisionOrchestrator
from app.rag.policy_retriever import PolicyRetriever
from tests.conftest import (
    ScriptedMockLLMClient,
    make_simple_pdf_bytes,
    packet_1_icmr_extracted,
    packet_1_icmr_risk_audit,
    packet_2_ignou_extracted,
    packet_3_iit_ropar_extracted,
    packet_3_iit_ropar_risk_audit,
)


def _make_client(
    seeded_db: DatabaseManager,
    policy_retriever: PolicyRetriever,
    responses: list,
) -> TestClient:
    orch = BidDecisionOrchestrator(
        db=seeded_db,
        llm_client=ScriptedMockLLMClient(responses),
        policy_retriever=policy_retriever,
        transient_backoff_seconds=0.0,
    )
    app = create_app(orchestrator_override=orch)
    return TestClient(app)


def test_api_analyze_trace_and_health(
    seeded_db: DatabaseManager, policy_retriever: PolicyRetriever
) -> None:
    pdf = make_simple_pdf_bytes(["Bid Number: GEM/2025/B/6950738"])
    with _make_client(
        seeded_db, policy_retriever, [packet_1_icmr_extracted(), packet_1_icmr_risk_audit()]
    ) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["computed_3yr_avg_turnover_lakhs"] == 84.0

        resp = client.post(
            "/tenders/analyze",
            files={"tender_pdf": ("packet_1.pdf", pdf, "application/pdf")},
            data={"simulate_transient_failure": "true"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["decision"] == "GO"
        assert body["status"] == "COMPLETED"

        trace_resp = client.get(f"/runs/{body['run_id']}/trace")
        assert trace_resp.status_code == 200
        trace = trace_resp.json()
        extract_node = next(t for t in trace["traces"] if t["node_name"] == "extract_tender")
        assert extract_node["tool_calls"][0]["status"] == "TRANSIENT_ERROR_RETRIED"
        assert extract_node["tool_calls"][1]["status"] == "SUCCESS"


def test_api_no_go_and_hitl_resume_endpoints(
    seeded_db: DatabaseManager, policy_retriever: PolicyRetriever
) -> None:
    pdf_p2 = make_simple_pdf_bytes(["Bid Number: GEM/2025/B/6985823"])
    pdf_p3 = make_simple_pdf_bytes(["Bid Number: GEM/2025/B/6826106"])
    corr_p3 = b"Bid Corrigendum: GEM/2025/B/6826106-C1\n1. OPTION CLAUSE: 30%"

    with _make_client(
        seeded_db,
        policy_retriever,
        [
            packet_2_ignou_extracted(),
            packet_3_iit_ropar_extracted(),
            packet_3_iit_ropar_risk_audit(),
        ],
    ) as client:
        # Packet 2 -> NO_GO
        r2 = client.post(
            "/tenders/analyze",
            files={"tender_pdf": ("packet_2.pdf", pdf_p2, "application/pdf")},
        )
        assert r2.status_code == 200
        assert r2.json()["decision"] == "NO_GO"

        # Packet 3 -> ESCALATE_TO_BID_MANAGER
        r3 = client.post(
            "/tenders/analyze",
            files={
                "tender_pdf": ("packet_3.pdf", pdf_p3, "application/pdf"),
                "corrigendum_file": ("packet_3_corrigendum_C1.txt", corr_p3, "text/plain"),
            },
        )
        assert r3.status_code == 200
        body3 = r3.json()
        assert body3["decision"] == "ESCALATE_TO_BID_MANAGER"
        assert body3["status"] == "PAUSED_FOR_HUMAN_REVIEW"
        assert body3["hitl_required"] is True

        # Resume -> APPROVE
        resume = client.post(
            f"/runs/{body3['run_id']}/resume",
            json={
                "decision": "APPROVE",
                "reviewer_notes": "Approved 5-year warranty buffer with HP OEM quote.",
            },
        )
        assert resume.status_code == 200
        assert resume.json()["final_decision"] == "GO"
        assert resume.json()["status"] == "COMPLETED"

        # Verify trace includes human_review node
        trace = client.get(f"/runs/{body3['run_id']}/trace").json()
        assert trace["traces"][-1]["node_name"] == "human_review"
        assert trace["human_review"]["decision"] == "APPROVE"
