"""Agent 3: Commercial Risk Auditor Agent (RAG + Mandatory Policy & Source Citations)."""

from __future__ import annotations

import json
import re
import time
from typing import Optional

from app.llm.client import LLMClient
from app.models.schemas import (
    EligibilityReport,
    ExtractedTenderData,
    MIIClassRestriction,
    OptionClauseSource,
    PolicyChunk,
    RiskAuditReport,
    RiskSeverity,
    ToolCallTrace,
)
from app.rag.policy_retriever import PolicyRetriever
from app.utils.resilience import execute_with_transient_retry


RISK_AUDITOR_SYSTEM_PROMPT = """You are a meticulous Commercial Risk Auditor for an Indian IT Hardware & Services bidder on GeM.

Your task:
Evaluate the active commercial terms of the tender (and any Corrigendum overrides) strictly against the retrieved Internal Bid Policy clauses provided in the user message.

Mandatory Rules:
1. Rely ONLY on the retrieved policy clauses for all thresholds, limits, and redlines. Never assume unstated company limits.
2. Every risk flag MUST cite an exact `policy_section` in the format `Policy Section X.Y` present in the retrieved clauses. NEVER invent section numbers.
3. Every risk flag MUST include a `policy_quote` copied verbatim from that cited policy clause proving the rule or threshold applied.
4. Every risk flag MUST include a specific `tender_citation` pointing to the exact Base PDF page/section or Corrigendum clause.
5. Severity mapping:
  - `HIGH` (`requires_escalation = true`): Tender term breaches a policy redline, triggers mandatory Bid Manager escalation in the retrieved clause, or introduces an unpriced/ambiguous Corrigendum obligation.
  - `MEDIUM` (`requires_escalation = false`): Non-standard or elevated commercial exposure that does not breach a hard escalation threshold in the retrieved policy.
  - `LOW` (`requires_escalation = false`): Compliant with the retrieved policy clause.
6. Set `escalation_required = true` if and only if any risk flag has `severity == "HIGH"` or `requires_escalation == true`.
7. Set `overall_risk_level` to the maximum severity across all `risk_flags`.
8. Be concise and signal-focused: ONLY create risk flags for active commercial clauses present in the tender (e.g., warranty, option clause, payment terms, active ePBG/EMD, Corrigendum overrides, or policy breaches). Do NOT emit redundant `LOW` flags for inactive/not-required terms (e.g., EMD not required, ePBG not required, no Corrigendum issued). Keep `reasoning` and `summary` to 1-2 crisp sentences."""

_SEVERITY_RANK = {
    RiskSeverity.LOW: 0,
    RiskSeverity.MEDIUM: 1,
    RiskSeverity.HIGH: 2,
}

# Fields excluded from raw field_citation RAG expansion:
# - Pure tender header metadata (never maps to policy clauses)
# - Stage 2 deterministic fields (queried explicitly below only when active)
# - Commercial fields already emitted as clean structured queries below (avoids duplicates)
# NOTE: Any unknown/new field_name (e.g., liquidated_damages) is intentionally NOT skipped.
_SKIP_CITATION_FIELDS = frozenset(
    {
        "bid_number",
        "buyer_organization",
        "item_category",
        "quantity",
        "estimated_bid_value_inr",
        "bid_end_date",
        "min_avg_annual_turnover_lakhs",
        "mse_exemption_turnover",
        "mse_exemption_experience",
        "startup_exemption_turnover",
        "startup_exemption_experience",
        "emd_required",
        "emd_amount_inr",
        "mse_emd_exemption_allowed",
        "epbg_required",
        "epbg_percent",
        "epbg_duration_months",
        "mii_purchase_preference",
        "mii_class_restriction",
        "warranty_years",
        "warranty_details",
        "option_clause_percent",
        "option_clause_source",
        "option_clause_unpriced",
        "payment_terms_days",
        "payment_terms_summary",
    }
)


def _normalize_text(text: str) -> str:
    """Strip Markdown emphasis/quotes and collapse whitespace for verbatim quote verification."""
    cleaned = re.sub(r"[*_`\"']", "", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


class CitationValidationError(ValueError):
    """Raised when the Risk Auditor omits required citations, quotes, or hallucinates policy sections."""


class CommercialRiskAuditorAgent:
    """Retrieves relevant internal bid policy clauses via per-clause RAG and audits commercial risks."""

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
        # Step 1: Retrieve relevant policy chunks via focused per-clause multi-query RAG
        rag_queries = self._build_rag_queries(tender, eligibility)
        t0 = time.perf_counter()
        retrieved_chunks = self.policy_retriever.retrieve_multi(
            rag_queries,
            top_k_per_query=2,
            max_results=8,
        )
        rag_latency = round((time.perf_counter() - t0) * 1000.0, 2)

        tool_traces: list[ToolCallTrace] = [
            ToolCallTrace(
                tool_name="rag.policy_retriever",
                inputs={
                    "mode": self.policy_retriever.retrieval_mode,
                    "queries": rag_queries,
                    "top_k_per_query": 2,
                },
                output_summary=(
                    f"Retrieved {len(retrieved_chunks)} policy clauses via {len(rag_queries)} sub-queries: "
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

        # Step 3: Strict schema & grounding validation against the retrieved clauses
        report = RiskAuditReport.model_validate(raw_dict)
        self._validate_grounding(report, retrieved_chunks)
        if not report.retrieved_policy_sections:
            report = report.model_copy(
                update={"retrieved_policy_sections": [c.section_id for c in retrieved_chunks]}
            )
        return report, tool_traces

    def _validate_grounding(
        self,
        report: RiskAuditReport,
        retrieved_chunks: list[PolicyChunk],
    ) -> None:
        valid_sections = self.policy_retriever.valid_section_ids
        retrieved_by_id = {c.section_id: c for c in retrieved_chunks}
        errors: list[str] = []

        for idx, flag in enumerate(report.risk_flags):
            if flag.policy_section not in valid_sections:
                errors.append(
                    f"risk_flags[{idx}].policy_section='{flag.policy_section}' does not exist in internal_bid_policy.md. "
                    f"Allowed sections: {sorted(valid_sections)}."
                )
            elif flag.policy_section not in retrieved_by_id:
                errors.append(
                    f"risk_flags[{idx}].policy_section='{flag.policy_section}' was not in the retrieved policy clauses. "
                    f"Retrieved sections: {sorted(retrieved_by_id)}."
                )
            else:
                chunk = retrieved_by_id[flag.policy_section]
                norm_quote = _normalize_text(flag.policy_quote)
                norm_clause = _normalize_text(f"{chunk.title}: {chunk.content}")
                if len(norm_quote) < 8 or norm_quote not in norm_clause:
                    errors.append(
                        f"risk_flags[{idx}].policy_quote does not match verbatim text of '{flag.policy_section}'. "
                        f"Copy an exact snippet from that clause."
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

        max_flag_severity = max(
            (f.severity for f in report.risk_flags),
            key=lambda s: _SEVERITY_RANK[s],
        )
        if _SEVERITY_RANK[report.overall_risk_level] < _SEVERITY_RANK[max_flag_severity]:
            errors.append(
                f"overall_risk_level='{report.overall_risk_level.value}' is lower than the highest risk flag "
                f"severity '{max_flag_severity.value}'."
            )

        if errors:
            raise CitationValidationError(" ; ".join(errors))

    @staticmethod
    def _build_rag_queries(
        tender: ExtractedTenderData,
        eligibility: EligibilityReport,
    ) -> list[str]:
        """Build focused per-clause RAG queries from active commercial terms and custom citations."""
        raw_queries: list[str] = []

        # 1. Dynamic/custom PDF or Corrigendum citations (skip metadata & duplicates handled below)
        for citation in tender.field_citations:
            if citation.field_name in _SKIP_CITATION_FIELDS:
                continue
            if citation.quote.strip():
                field_label = citation.field_name.replace("_", " ")
                raw_queries.append(f"{field_label}: {citation.quote.strip()}")

        # 2. Reconciled Corrigendum amendments
        for amendment in tender.amendments:
            field_label = amendment.field_name.replace("_", " ")
            raw_queries.append(
                f"corrigendum {field_label}: {amendment.amended_value} ({amendment.rationale})"
            )

        # 3. Active commercial fields directly from extracted tender data
        if tender.warranty_details:
            raw_queries.append(f"warranty: {tender.warranty_details}")
        elif tender.warranty_years is not None:
            raw_queries.append(f"warranty {tender.warranty_years} years")

        if tender.epbg_required or tender.epbg_percent > 0:
            raw_queries.append(f"ePBG {tender.epbg_percent}%")

        if tender.emd_required or tender.emd_amount_inr > 0:
            raw_queries.append(f"EMD {tender.emd_amount_inr}")

        if tender.mii_class_restriction != MIIClassRestriction.NONE:
            raw_queries.append(f"Make in India MII {tender.mii_class_restriction.value}")

        if tender.option_clause_percent is not None:
            if tender.option_clause_source == OptionClauseSource.CORRIGENDUM:
                raw_queries.append(f"corrigendum option clause {tender.option_clause_percent}%")
            else:
                raw_queries.append(f"option clause {tender.option_clause_percent}%")

        if tender.payment_terms_summary:
            raw_queries.append(f"payment terms: {tender.payment_terms_summary}")

        # 4. Policy soft warnings from Agent 2 (exclude manual unverified ATC items)
        for warning in eligibility.soft_warnings:
            cleaned = warning.strip()
            if cleaned and not cleaned.startswith("[Unverified Requirement"):
                raw_queries.append(cleaned)

        seen: set[str] = set()
        unique_queries: list[str] = []
        for q in raw_queries:
            key = q.lower()
            if key not in seen:
                seen.add(key)
                unique_queries.append(q)
        return unique_queries

    @staticmethod
    def _build_user_prompt(
        tender: ExtractedTenderData,
        eligibility: EligibilityReport,
        retrieved_chunks: list[PolicyChunk],
        retry_feedback: Optional[str],
    ) -> str:
        policy_block = "\n".join(
            f"- [{c.section_id} | {c.title}] (relevance={c.score}): {c.content}"
            for c in retrieved_chunks
        )
        tender_payload = tender.model_dump(exclude={"unverified_requirements"})
        parts = [
            f"EXTRACTED_TENDER_JSON:\n{json.dumps(tender_payload, separators=(',', ':'))}",
            f"RETRIEVED_POLICY_CLAUSES:\n{policy_block}",
            f"DETERMINISTIC_ELIGIBILITY_SUMMARY:\n{json.dumps(eligibility.model_dump(), separators=(',', ':'))}",
        ]
        if retry_feedback:
            parts.append(
                "PREVIOUS AUDIT OUTPUT FAILED CITATION/SCHEMA VALIDATION. FIX ALL ISSUES BELOW:\n"
                f"{retry_feedback}"
            )
        return "\n\n".join(parts)