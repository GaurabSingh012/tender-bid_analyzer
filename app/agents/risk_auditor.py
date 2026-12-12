"""Agent 3: Commercial Risk Auditor Agent (RAG + Mandatory Policy & Source Citations)."""

from __future__ import annotations

import json
import time
from typing import Optional

from app.llm.client import LLMClient
from app.models.schemas import (
    EligibilityReport,
    ExtractedTenderData,
    RiskAuditReport,
    RiskSeverity,
    ToolCallTrace,
)
from app.rag.policy_retriever import PolicyRetriever
from app.utils.resilience import execute_with_transient_retry


RISK_AUDITOR_SYSTEM_PROMPT = """You are a meticulous Commercial Risk Auditor for an Indian IT Hardware & Services bidder on GeM.

Your task:
Evaluate the extracted tender terms (and any Corrigendum overrides) strictly against the retrieved Internal Bid Policy clauses.

Mandatory Rules:
1. Every risk flag MUST cite an exact policy section in the format `Policy Section X.Y` (e.g., `Policy Section 2.1`, `Policy Section 3.1`) from the retrieved policy clauses. NEVER invent section numbers.
2. Every risk flag MUST include a specific `tender_citation` pointing to the exact Base PDF page/section or Corrigendum clause.
3. Severity & Escalation alignment:
   - `Policy Section 1.3`: ePBG > 5% -> HIGH risk, requires_escalation = true.
   - `Policy Section 2.1`: Onsite OEM warranty > 3 years (e.g., 5 years) -> HIGH risk, requires_escalation = true. Up to 3 years -> LOW risk.
   - `Policy Section 3.1`: If a Corrigendum introduces an ambiguous commercial obligation or an unpriced Option Clause (>25% quantity variation) -> HIGH risk, requires_escalation = true. (Note: a base-PDF-only option clause without Corrigendum expansion is at most MEDIUM risk unless explicitly ambiguous.)
   - `Policy Section 3.2`: Standard GeM 10-day CRAC payment terms -> LOW risk. Custom payment milestones > 45 days -> MEDIUM risk.
4. Set `escalation_required = true` if and only if any risk flag has `severity == "HIGH"` or `requires_escalation == true`.
5. Set `overall_risk_level` to the maximum severity across all `risk_flags`."""


class CitationValidationError(ValueError):
    """Raised when the Risk Auditor omits required citations or hallucinates policy sections."""


class CommercialRiskAuditorAgent:
    """Retrieves relevant internal bid policy clauses via RAG and audits commercial risks."""

    def __init__(
        self,
        llm_client: LLMClient,
        policy_retriever: PolicyRetriever,
        max_transient_retries: int = 2,
        transient_backoff_seconds: float = 0.2,
    ) -> None:
        self.llm_client = llm_client
        self.policy_retriever = policy_retriever
        self.max_transient_retries = max_transient_retries
        self.transient_backoff_seconds = transient_backoff_seconds

    def run(
        self,
        tender: ExtractedTenderData,
        eligibility: EligibilityReport,
        retry_feedback: Optional[str] = None,
    ) -> tuple[RiskAuditReport, list[ToolCallTrace]]:
        # Step 1: Retrieve relevant policy chunks via RAG
        rag_query = self._build_rag_query(tender)
        t0 = time.perf_counter()
        retrieved_chunks = self.policy_retriever.retrieve(rag_query, top_k=7)
        rag_latency = round((time.perf_counter() - t0) * 1000.0, 2)

        tool_traces: list[ToolCallTrace] = [
            ToolCallTrace(
                tool_name="rag.policy_retriever",
                inputs={"query": rag_query, "top_k": 7},
                output_summary=(
                    f"Retrieved {len(retrieved_chunks)} policy clauses: "
                    + ", ".join(f"{c.section_id} ({c.score})" for c in retrieved_chunks)
                ),
                latency_ms=rag_latency,
                status="SUCCESS",
            )
        ]

        # Step 2: Invoke LLM with structured context + retrieved policy clauses
        user_prompt = self._build_user_prompt(tender, eligibility, retrieved_chunks, retry_feedback)
        raw_dict, llm_traces = execute_with_transient_retry(
            tool_name=f"llm.audit_commercial_risks[{self.llm_client.provider_name}]",
            fn=lambda: self.llm_client.generate_json(
                system_prompt=RISK_AUDITOR_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                response_schema=RiskAuditReport,
            ),
            inputs_summary={
                "bid_number": tender.bid_number,
                "retrieved_sections": [c.section_id for c in retrieved_chunks],
                "has_retry_feedback": bool(retry_feedback),
            },
            max_retries=self.max_transient_retries,
            base_backoff_seconds=self.transient_backoff_seconds,
        )
        tool_traces.extend(llm_traces)

        # Step 3: Strict schema & grounding validation
        report = RiskAuditReport.model_validate(raw_dict)
        self._validate_grounding(report)
        if not report.retrieved_policy_sections:
            report = report.model_copy(
                update={"retrieved_policy_sections": [c.section_id for c in retrieved_chunks]}
            )
        return report, tool_traces

    def _validate_grounding(self, report: RiskAuditReport) -> None:
        valid_sections = self.policy_retriever.valid_section_ids
        errors: list[str] = []

        for idx, flag in enumerate(report.risk_flags):
            if flag.policy_section not in valid_sections:
                errors.append(
                    f"risk_flags[{idx}].policy_section='{flag.policy_section}' does not exist in internal_bid_policy.md. "
                    f"Allowed sections: {sorted(valid_sections)}."
                )
            if not flag.tender_citation or len(flag.tender_citation.strip()) < 4:
                errors.append(
                    f"risk_flags[{idx}].tender_citation must cite a specific page, clause, or Corrigendum reference."
                )

        has_high = any(
            f.severity == RiskSeverity.HIGH or f.requires_escalation for f in report.risk_flags
        )
        if has_high and not report.escalation_required:
            errors.append(
                "One or more risk_flags are HIGH or mark requires_escalation=true, so `escalation_required` must be true."
            )

        if errors:
            raise CitationValidationError(" ; ".join(errors))

    @staticmethod
    def _build_rag_query(tender: ExtractedTenderData) -> str:
        terms = [
            f"warranty {tender.warranty_years} years onsite OEM",
            f"ePBG {tender.epbg_percent} percent",
            f"EMD {tender.emd_amount_inr}",
            f"MII {tender.mii_class_restriction.value}",
            f"payment terms {tender.payment_terms_days} days CRAC",
        ]
        if tender.has_corrigendum or tender.option_clause_percent:
            terms.append(
                f"corrigendum addendum option clause {tender.option_clause_percent}% quantity variation"
            )
        return " ; ".join(terms)

    @staticmethod
    def _build_user_prompt(
        tender: ExtractedTenderData,
        eligibility: EligibilityReport,
        retrieved_chunks: list,
        retry_feedback: Optional[str],
    ) -> str:
        policy_block = "\n".join(
            f"- [{c.section_id} | {c.title}] (relevance={c.score}): {c.content}"
            for c in retrieved_chunks
        )
        parts = [
            f"EXTRACTED_TENDER_JSON:\n{json.dumps(tender.model_dump(), indent=2)}",
            f"RETRIEVED_POLICY_CLAUSES:\n{policy_block}",
            f"DETERMINISTIC_ELIGIBILITY_SUMMARY:\n{json.dumps(eligibility.model_dump(), indent=2)}",
        ]
        if retry_feedback:
            parts.append(
                "PREVIOUS AUDIT OUTPUT FAILED CITATION/SCHEMA VALIDATION. FIX ALL ISSUES BELOW:\n"
                f"{retry_feedback}"
            )
        return "\n\n".join(parts)
