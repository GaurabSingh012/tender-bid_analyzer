"""Typed Multi-Agent State Machine Orchestrator with Bounded Retries, Hard Gates, and HITL."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Optional

from pydantic import ValidationError

from app.agents.eligibility_verifier import EligibilityVerifier
from app.agents.extractor import SemanticExtractionError, TenderExtractorAgent
from app.agents.risk_auditor import CitationValidationError, CommercialRiskAuditorAgent
from app.db.database import DatabaseManager
from app.llm.client import LLMClient, TransientFailureInjectorClient
from app.models.schemas import (
    AnalyzeResponse,
    BidDecision,
    CitationSummary,
    HumanDecision,
    HumanReviewRecord,
    NodeExecutionTrace,
    ResumeResponse,
    RiskSeverity,
    RunStatus,
    RunTraceResponse,
    ToolCallTrace,
    WorkflowState,
)
from app.rag.policy_retriever import PolicyRetriever
from app.utils.pdf_parser import extract_corrigendum_text, extract_pdf_text


class WorkflowResumeError(ValueError):
    """Raised when attempting to resume a missing or non-paused workflow run."""


class BidDecisionOrchestrator:
    """Explicit Orchestrator-Worker state machine backed by SQLite checkpointing.

    Workflow Graph:
      [parse_documents]
             │
             ▼
      [extract_tender] ──(Validation/Semantic error, <=2 retries)──┐
             ▲                                                      │
             └──────────────────────────────────────────────────────┘
             │
             ▼
      [verify_eligibility] (Deterministic Python + SQLite)
             │
             ├──(Hard Gate Failed)──► [short_circuit_no_go] ──► COMPLETED (NO_GO)
             │
             ▼ (Eligible)
      [audit_risks] ──(Citation/Schema error, <=2 retries)──┐
             ▲                                               │
             └───────────────────────────────────────────────┘
             │
             ▼
      [finalize_decision]
             ├──(HIGH Risk / Escalation / Strict Mode Unverified)──► PAUSED_FOR_HUMAN_REVIEW (ESCALATE_TO_BID_MANAGER)
             │                                                              │
             │                                                     POST /runs/{run_id}/resume
             │                                                              ▼
             │                                                      COMPLETED (GO or NO_GO)
             └──(Acceptable Risk)─────────────────────────────────► COMPLETED (GO)
    """

    def __init__(
        self,
        db: DatabaseManager,
        llm_client: LLMClient,
        policy_retriever: PolicyRetriever,
        max_validation_retries: int = 2,
        max_transient_retries: int = 2,
        transient_backoff_seconds: float = 0.2,
    ) -> None:
        self.db = db
        self.llm_client = llm_client
        self.policy_retriever = policy_retriever
        self.max_validation_retries = max_validation_retries
        self.max_transient_retries = max_transient_retries
        self.transient_backoff_seconds = transient_backoff_seconds
        self.eligibility_verifier = EligibilityVerifier(db=db)

    def analyze_tender(
        self,
        tender_pdf_bytes: bytes,
        tender_filename: str,
        corrigendum_bytes: Optional[bytes] = None,
        corrigendum_filename: Optional[str] = None,
        simulate_transient_failure: bool = False,
        strict_mode: bool = False,
    ) -> AnalyzeResponse:
        run_id = str(uuid.uuid4())
        state = WorkflowState(
            run_id=run_id,
            tender_filename=tender_filename,
            corrigendum_filename=corrigendum_filename,
            strict_mode=strict_mode,
            status=RunStatus.RUNNING,
            current_node="parse_documents",
        )
        self.db.save_run_state(state)

        step_index = 0
        active_llm: LLMClient = (
            TransientFailureInjectorClient(self.llm_client, fail_count=1)
            if simulate_transient_failure
            else self.llm_client
        )
        extractor = TenderExtractorAgent(
            llm_client=active_llm,
            max_transient_retries=self.max_transient_retries,
            transient_backoff_seconds=self.transient_backoff_seconds,
        )
        auditor = CommercialRiskAuditorAgent(
            llm_client=active_llm,
            policy_retriever=self.policy_retriever,
            max_transient_retries=self.max_transient_retries,
            transient_backoff_seconds=self.transient_backoff_seconds,
        )

        # ------------------------------------------------------------------
        # Node 0: Document Parsing (PDF + Optional Corrigendum)
        # ------------------------------------------------------------------
        step_index += 1
        t0 = time.perf_counter()
        try:
            parsed_pdf = extract_pdf_text(tender_pdf_bytes, filename=tender_filename)
            parsed_corr = (
                extract_corrigendum_text(corrigendum_bytes, filename=corrigendum_filename or "corrigendum.txt")
                if corrigendum_bytes is not None
                else None
            )
            parse_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.db.append_trace(
                run_id,
                NodeExecutionTrace(
                    step_index=step_index,
                    node_name="parse_documents",
                    status="SUCCESS",
                    attempt=1,
                    latency_ms=parse_ms,
                    input_summary={
                        "tender_filename": tender_filename,
                        "tender_bytes": len(tender_pdf_bytes),
                        "corrigendum_filename": corrigendum_filename,
                    },
                    output_summary={
                        "pdf_pages": parsed_pdf.page_count,
                        "pdf_chars": len(parsed_pdf.annotated_text),
                        "corrigendum_chars": len(parsed_corr.annotated_text) if parsed_corr else 0,
                    },
                    tool_calls=[
                        ToolCallTrace(
                            tool_name="pdf_parser.extract_pdf_text",
                            inputs={"filename": tender_filename},
                            output_summary=f"Extracted {parsed_pdf.page_count} page(s)",
                            latency_ms=parse_ms,
                            status="SUCCESS",
                        )
                    ],
                ),
            )
        except Exception as exc:
            parse_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.db.append_trace(
                run_id,
                NodeExecutionTrace(
                    step_index=step_index,
                    node_name="parse_documents",
                    status="FAILED",
                    attempt=1,
                    latency_ms=parse_ms,
                    input_summary={"tender_filename": tender_filename},
                    error_message=str(exc),
                ),
            )
            return self._fail_run(state, f"Document parsing failed: {exc}")

        # ------------------------------------------------------------------
        # Node 1: Tender & Amendment Extractor (Bounded Retry Loop: max 2 retries)
        # ------------------------------------------------------------------
        state = self._update_state(state, current_node="extract_tender")
        extracted_tender, step_index, extract_err = self._run_bounded_extraction(
            state=state,
            extractor=extractor,
            base_text=parsed_pdf.annotated_text,
            corrigendum_text=parsed_corr.annotated_text if parsed_corr else None,
            step_index=step_index,
        )
        if extract_err is not None or extracted_tender is None:
            return self._fail_run(state, extract_err or "Extraction failed.")

        state = self._update_state(state, extracted_tender=extracted_tender)

        # ------------------------------------------------------------------
        # Node 2: Deterministic Eligibility & Financial Verifier (NO LLM)
        # ------------------------------------------------------------------
        state = self._update_state(state, current_node="verify_eligibility")
        step_index += 1
        t0 = time.perf_counter()
        eligibility_report, elig_tool_traces = self.eligibility_verifier.verify(extracted_tender)
        elig_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.db.append_trace(
            run_id,
            NodeExecutionTrace(
                step_index=step_index,
                node_name="verify_eligibility",
                status="SUCCESS",
                attempt=1,
                latency_ms=elig_ms,
                input_summary={
                    "bid_number": extracted_tender.bid_number,
                    "min_turnover_lakhs": extracted_tender.min_avg_annual_turnover_lakhs,
                    "emd_inr": extracted_tender.emd_amount_inr,
                    "mii_restriction": extracted_tender.mii_class_restriction.value,
                },
                output_summary={
                    "is_eligible": eligibility_report.is_eligible,
                    "computed_3yr_avg_turnover_lakhs": eligibility_report.computed_3yr_avg_turnover_lakhs,
                    "hard_failures": eligibility_report.hard_failures,
                    "soft_warnings": eligibility_report.soft_warnings,
                },
                tool_calls=elig_tool_traces,
            ),
        )
        state = self._update_state(state, eligibility_report=eligibility_report)

        # ------------------------------------------------------------------
        # Hard Gate Check: Short-circuit NO_GO if deterministic eligibility fails
        # ------------------------------------------------------------------
        if not eligibility_report.is_eligible:
            step_index += 1
            self.db.append_trace(
                run_id,
                NodeExecutionTrace(
                    step_index=step_index,
                    node_name="audit_risks",
                    status="SKIPPED",
                    attempt=0,
                    latency_ms=0.0,
                    input_summary={"reason": "Short-circuited due to deterministic eligibility hard-gate failure"},
                    output_summary={"skipped": True},
                ),
            )
            step_index += 1
            rationale = (
                "Automatic NO_GO: Failed mandatory deterministic eligibility gate(s): "
                + " | ".join(eligibility_report.hard_failures)
            )
            self.db.append_trace(
                run_id,
                NodeExecutionTrace(
                    step_index=step_index,
                    node_name="finalize_decision",
                    status="SUCCESS",
                    attempt=1,
                    latency_ms=0.1,
                    input_summary={"hard_failures_count": len(eligibility_report.hard_failures)},
                    output_summary={"decision": BidDecision.NO_GO.value, "short_circuited": True},
                ),
            )
            state = self._update_state(
                state,
                current_node="finalize_decision",
                status=RunStatus.COMPLETED,
                decision=BidDecision.NO_GO,
                decision_rationale=rationale,
            )
            return self._to_analyze_response(state)

        # ------------------------------------------------------------------
        # Node 3: Commercial Risk Auditor (RAG + Mandatory Citations + Bounded Retry)
        # ------------------------------------------------------------------
        state = self._update_state(state, current_node="audit_risks")
        risk_report, step_index, audit_err = self._run_bounded_risk_audit(
            state=state,
            auditor=auditor,
            step_index=step_index,
        )
        if audit_err is not None or risk_report is None:
            return self._fail_run(state, audit_err or "Commercial risk audit failed.")

        state = self._update_state(state, risk_audit=risk_report)

        # ------------------------------------------------------------------
        # Node 4: Finalize Decision or Pause for HITL Checkpointing
        # ------------------------------------------------------------------
        step_index += 1
        t0 = time.perf_counter()

        policy_soft_warnings = [
            w for w in eligibility_report.soft_warnings if not w.startswith("[Unverified Requirement")
        ]
        unverified_items = extracted_tender.unverified_requirements
        strict_unverified_escalation = strict_mode and len(unverified_items) > 0

        needs_escalation = (
            risk_report.escalation_required
            or risk_report.overall_risk_level == RiskSeverity.HIGH
            or any(f.severity == RiskSeverity.HIGH or f.requires_escalation for f in risk_report.risk_flags)
            or len(policy_soft_warnings) > 0
            or strict_unverified_escalation
        )

        if needs_escalation:
            reasons: list[str] = []
            high_flags = [
                f"{f.title} ({f.policy_section})"
                for f in risk_report.risk_flags
                if f.severity == RiskSeverity.HIGH or f.requires_escalation
            ]
            if high_flags:
                reasons.append("HIGH commercial risk / Corrigendum trigger(s): " + ", ".join(high_flags))
            if policy_soft_warnings:
                reasons.append("Policy soft warning(s): " + "; ".join(policy_soft_warnings))
            if strict_unverified_escalation:
                unverified_summary = "; ".join(
                    f"{u.requirement} [{u.source_doc} {u.page_or_section}] — Reason: {u.reason}"
                    for u in unverified_items
                )
                reasons.append(
                    f"Strict-mode unverified tender/ATC requirement(s) ({len(unverified_items)}): {unverified_summary}"
                )

            rationale = (
                "Eligible on deterministic gates, but paused for Bid Manager approval due to: "
                + " | ".join(reasons)
            )
            decision = BidDecision.ESCALATE_TO_BID_MANAGER
            status = RunStatus.PAUSED_FOR_HUMAN_REVIEW
            trace_status = "PAUSED"
        else:
            rationale = (
                f"GO: Tender {extracted_tender.bid_number} passed all deterministic eligibility gates "
                f"(3-yr avg turnover INR {eligibility_report.computed_3yr_avg_turnover_lakhs}L) "
                f"and commercial risk audit ({risk_report.overall_risk_level.value} risk)."
            )
            decision = BidDecision.GO
            status = RunStatus.COMPLETED
            trace_status = "SUCCESS"

        decision_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.db.append_trace(
            run_id,
            NodeExecutionTrace(
                step_index=step_index,
                node_name="finalize_decision",
                status=trace_status,
                attempt=1,
                latency_ms=decision_ms,
                input_summary={
                    "is_eligible": eligibility_report.is_eligible,
                    "overall_risk_level": risk_report.overall_risk_level.value,
                    "strict_mode": strict_mode,
                    "unverified_requirements_count": len(unverified_items),
                    "escalation_required": needs_escalation,
                },
                output_summary={
                    "decision": decision.value,
                    "status": status.value,
                    "hitl_checkpointed": needs_escalation,
                },
            ),
        )
        state = self._update_state(
            state,
            current_node="human_review_checkpoint" if needs_escalation else "finalize_decision",
            status=status,
            decision=decision,
            decision_rationale=rationale,
        )
        return self._to_analyze_response(state)

    def resume_run(
        self,
        run_id: str,
        human_decision: HumanDecision,
        reviewer_notes: str,
    ) -> ResumeResponse:
        """Resume a checkpointed ESCALATE_TO_BID_MANAGER run from SQLite."""
        state = self.db.load_run_state(run_id)
        if state is None:
            raise WorkflowResumeError(f"Run '{run_id}' not found.")
        if state.status != RunStatus.PAUSED_FOR_HUMAN_REVIEW:
            raise WorkflowResumeError(
                f"Run '{run_id}' is in status '{state.status.value}' and cannot be resumed "
                f"(only '{RunStatus.PAUSED_FOR_HUMAN_REVIEW.value}' runs can be resumed)."
            )

        previous_decision = state.decision or BidDecision.ESCALATE_TO_BID_MANAGER
        final_decision = (
            BidDecision.GO if human_decision == HumanDecision.APPROVE else BidDecision.NO_GO
        )
        review_record = HumanReviewRecord(
            decision=human_decision,
            reviewer_notes=reviewer_notes.strip(),
        )

        existing_traces = self.db.get_traces(run_id)
        next_step = (existing_traces[-1].step_index + 1) if existing_traces else 1

        rationale = (
            f"Human Bid Manager {human_decision.value}D escalated tender -> Final Decision: {final_decision.value}. "
            f"Reviewer notes: {review_record.reviewer_notes}"
        )

        self.db.append_trace(
            run_id,
            NodeExecutionTrace(
                step_index=next_step,
                node_name="human_review",
                status="SUCCESS",
                attempt=1,
                latency_ms=0.1,
                input_summary={
                    "previous_decision": previous_decision.value,
                    "human_decision": human_decision.value,
                },
                output_summary={
                    "final_decision": final_decision.value,
                    "reviewer_notes": review_record.reviewer_notes,
                },
            ),
        )

        updated_state = self._update_state(
            state,
            current_node="human_review",
            status=RunStatus.COMPLETED,
            decision=final_decision,
            decision_rationale=rationale,
            human_review=review_record,
        )

        return ResumeResponse(
            run_id=updated_state.run_id,
            status=updated_state.status,
            previous_decision=previous_decision,
            final_decision=final_decision,
            decision_rationale=updated_state.decision_rationale,
            human_review=review_record,
            updated_at=updated_state.updated_at,
        )

    def get_run_trace(self, run_id: str) -> Optional[RunTraceResponse]:
        state = self.db.load_run_state(run_id)
        if state is None:
            return None
        traces = self.db.get_traces(run_id)
        total_latency = round(sum(t.latency_ms for t in traces), 2)
        total_retries = sum(state.retry_counts.values())
        return RunTraceResponse(
            run_id=state.run_id,
            tender_filename=state.tender_filename,
            corrigendum_filename=state.corrigendum_filename,
            status=state.status,
            decision=state.decision,
            decision_rationale=state.decision_rationale,
            total_latency_ms=total_latency,
            total_retries=total_retries,
            retry_counts=state.retry_counts,
            human_review=state.human_review,
            traces=traces,
            created_at=state.created_at,
            updated_at=state.updated_at,
        )

    # ------------------------------------------------------------------
    # Internal Bounded Retry Loops
    # ------------------------------------------------------------------

    def _run_bounded_extraction(
        self,
        state: WorkflowState,
        extractor: TenderExtractorAgent,
        base_text: str,
        corrigendum_text: Optional[str],
        step_index: int,
    ):
        feedback: Optional[str] = None
        max_attempts = self.max_validation_retries + 1  # 1 initial + up to 2 retries

        for attempt in range(1, max_attempts + 1):
            step_index += 1
            t0 = time.perf_counter()
            try:
                extracted, tool_traces = extractor.run(
                    base_pdf_text=base_text,
                    corrigendum_text=corrigendum_text,
                    retry_feedback=feedback,
                )
                elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                self.db.append_trace(
                    state.run_id,
                    NodeExecutionTrace(
                        step_index=step_index,
                        node_name="extract_tender",
                        status="SUCCESS",
                        attempt=attempt,
                        latency_ms=elapsed,
                        input_summary={
                            "attempt": attempt,
                            "has_corrigendum": bool(corrigendum_text),
                            "had_feedback": bool(feedback),
                        },
                        output_summary={
                            "bid_number": extracted.bid_number,
                            "min_turnover_lakhs": extracted.min_avg_annual_turnover_lakhs,
                            "warranty_years": extracted.warranty_years,
                            "option_clause_percent": extracted.option_clause_percent,
                            "amendments_count": len(extracted.amendments),
                            "citations_count": len(extracted.field_citations),
                            "unverified_requirements_count": len(extracted.unverified_requirements),
                        },
                        tool_calls=tool_traces,
                    ),
                )
                return extracted, step_index, None

            except (ValidationError, SemanticExtractionError, ValueError) as exc:
                elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                will_retry = attempt < max_attempts
                feedback = f"Attempt {attempt} validation error: {exc}"
                if will_retry:
                    state.retry_counts["extract_tender"] = state.retry_counts.get("extract_tender", 0) + 1
                    self.db.save_run_state(state)

                self.db.append_trace(
                    state.run_id,
                    NodeExecutionTrace(
                        step_index=step_index,
                        node_name="extract_tender",
                        status="RETRYING" if will_retry else "FAILED",
                        attempt=attempt,
                        latency_ms=elapsed,
                        input_summary={"attempt": attempt, "has_corrigendum": bool(corrigendum_text)},
                        output_summary={"will_retry": will_retry},
                        error_message=str(exc),
                    ),
                )
                if not will_retry:
                    return (
                        None,
                        step_index,
                        f"Extractor exceeded max retries ({self.max_validation_retries}): {exc}",
                    )
            except Exception as exc:
                elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                self.db.append_trace(
                    state.run_id,
                    NodeExecutionTrace(
                        step_index=step_index,
                        node_name="extract_tender",
                        status="FAILED",
                        attempt=attempt,
                        latency_ms=elapsed,
                        input_summary={"attempt": attempt},
                        error_message=f"{type(exc).__name__}: {exc}",
                    ),
                )
                return None, step_index, f"Extractor error: {type(exc).__name__}: {exc}"

        return None, step_index, "Extractor failed unexpectedly."

    def _run_bounded_risk_audit(
        self,
        state: WorkflowState,
        auditor: CommercialRiskAuditorAgent,
        step_index: int,
    ):
        assert state.extracted_tender is not None
        assert state.eligibility_report is not None
        feedback: Optional[str] = None
        max_attempts = self.max_validation_retries + 1

        for attempt in range(1, max_attempts + 1):
            step_index += 1
            t0 = time.perf_counter()
            try:
                report, tool_traces = auditor.run(
                    tender=state.extracted_tender,
                    eligibility=state.eligibility_report,
                    retry_feedback=feedback,
                )
                elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                self.db.append_trace(
                    state.run_id,
                    NodeExecutionTrace(
                        step_index=step_index,
                        node_name="audit_risks",
                        status="SUCCESS",
                        attempt=attempt,
                        latency_ms=elapsed,
                        input_summary={
                            "attempt": attempt,
                            "bid_number": state.extracted_tender.bid_number,
                            "had_feedback": bool(feedback),
                        },
                        output_summary={
                            "overall_risk_level": report.overall_risk_level.value,
                            "escalation_required": report.escalation_required,
                            "risk_flags_count": len(report.risk_flags),
                            "cited_policy_sections": sorted({f.policy_section for f in report.risk_flags}),
                        },
                        tool_calls=tool_traces,
                    ),
                )
                return report, step_index, None

            except (ValidationError, CitationValidationError, ValueError) as exc:
                elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                will_retry = attempt < max_attempts
                feedback = (
                    f"Attempt {attempt} citation/schema validation error: {exc}. "
                    "Ensure every risk_flag includes an exact valid 'Policy Section X.Y' and non-empty 'tender_citation'."
                )
                if will_retry:
                    state.retry_counts["audit_risks"] = state.retry_counts.get("audit_risks", 0) + 1
                    self.db.save_run_state(state)

                self.db.append_trace(
                    state.run_id,
                    NodeExecutionTrace(
                        step_index=step_index,
                        node_name="audit_risks",
                        status="RETRYING" if will_retry else "FAILED",
                        attempt=attempt,
                        latency_ms=elapsed,
                        input_summary={"attempt": attempt},
                        output_summary={"will_retry": will_retry},
                        error_message=str(exc),
                    ),
                )
                if not will_retry:
                    return (
                        None,
                        step_index,
                        f"Risk Auditor exceeded max retries ({self.max_validation_retries}): {exc}",
                    )
            except Exception as exc:
                elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                self.db.append_trace(
                    state.run_id,
                    NodeExecutionTrace(
                        step_index=step_index,
                        node_name="audit_risks",
                        status="FAILED",
                        attempt=attempt,
                        latency_ms=elapsed,
                        input_summary={"attempt": attempt},
                        error_message=f"{type(exc).__name__}: {exc}",
                    ),
                )
                return None, step_index, f"Risk Auditor error: {type(exc).__name__}: {exc}"

        return None, step_index, "Risk Auditor failed unexpectedly."

    def _update_state(self, state: WorkflowState, **updates) -> WorkflowState:
        updates["updated_at"] = datetime.now(timezone.utc).isoformat()
        updated = state.model_copy(update=updates)
        self.db.save_run_state(updated)
        return updated

    def _fail_run(self, state: WorkflowState, message: str) -> AnalyzeResponse:
        failed = self._update_state(
            state,
            status=RunStatus.FAILED,
            decision=None,
            decision_rationale=message,
            error_message=message,
        )
        return self._to_analyze_response(failed)

    @staticmethod
    def _to_analyze_response(state: WorkflowState) -> AnalyzeResponse:
        citations: list[CitationSummary] = []
        if state.extracted_tender:
            for fc in state.extracted_tender.field_citations:
                citations.append(
                    CitationSummary(
                        source_type="TENDER_FIELD",
                        reference=f"{fc.source_doc} | {fc.page_or_section}",
                        detail=f"{fc.field_name}: {fc.quote}",
                    )
                )
            for am in state.extracted_tender.amendments:
                citations.append(
                    CitationSummary(
                        source_type="CORRIGENDUM_AMENDMENT",
                        reference=f"{am.corrigendum_citation} (supersedes {am.original_citation})",
                        detail=f"{am.field_name}: '{am.original_value}' -> '{am.amended_value}'",
                    )
                )
            for uv in state.extracted_tender.unverified_requirements:
                citations.append(
                    CitationSummary(
                        source_type="UNVERIFIED_REQUIREMENT",
                        reference=f"{uv.source_doc} | {uv.page_or_section}",
                        detail=f"{uv.requirement}: {uv.reason}",
                    )
                )
        if state.eligibility_report:
            for g in state.eligibility_report.gates:
                citations.append(
                    CitationSummary(
                        source_type="ELIGIBILITY_GATE",
                        reference=g.policy_section,
                        detail=f"{g.gate_name} ({'PASS' if g.passed else 'FAIL'}): {g.reason}",
                    )
                )
        if state.risk_audit:
            for rf in state.risk_audit.risk_flags:
                citations.append(
                    CitationSummary(
                        source_type="POLICY_RISK",
                        reference=f"{rf.policy_section} | {rf.tender_citation}",
                        detail=f"[{rf.severity.value}] {rf.title}: {rf.reasoning}",
                    )
                )

        return AnalyzeResponse(
            run_id=state.run_id,
            status=state.status,
            strict_mode=state.strict_mode,
            decision=state.decision,
            decision_rationale=state.decision_rationale,
            hitl_required=(state.status == RunStatus.PAUSED_FOR_HUMAN_REVIEW),
            extracted_tender=state.extracted_tender,
            eligibility_report=state.eligibility_report,
            risk_audit=state.risk_audit,
            citations=citations,
            created_at=state.created_at,
            updated_at=state.updated_at,
        )