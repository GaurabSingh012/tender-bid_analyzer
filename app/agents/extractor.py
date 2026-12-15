"""Agent 1: Tender & Amendment Extractor Agent (LLM + Strict Pydantic Validation)."""

from __future__ import annotations

import re
from typing import Optional

from app.llm.client import LLMClient
from app.models.schemas import ExtractedTenderData, MIIClassRestriction, ToolCallTrace
from app.utils.resilience import execute_with_transient_retry


EXTRACTOR_SYSTEM_PROMPT = """You are an expert Indian GeM (Government e-Marketplace) Tender & Corrigendum Extractor.

Your task:
1. Extract all structured fields from the GeM Bid PDF accurately.
2. Pay close attention to:
  - Bid Number, Buyer Organization, Item Category, Quantity, Estimated Bid Value (in INR)
  - Minimum Average Annual Turnover (in INR Lakhs; null if not specified)
  - MSE Exemption for Turnover vs Experience (NOTE: Partial relaxation for Experience does NOT grant Turnover exemption!)
  - Startup Exemption for Turnover vs Experience
  - EMD Required & EMD Amount (in INR), ePBG Required, ePBG Percentage & Duration (months)
  - Make in India (MII) Purchase Preference & MII Class Restriction:
    - "NONE" if MII class restriction is not applied
    - "CLASS_1_AND_2" if both Class-I and Class-II local suppliers are eligible to bid (IMPORTANT: Standard GeM tenders say "Preference shall be given to Class 1 local supplier" AND "Allow participation only from Class 1/Class 2 local suppliers" / "Only Class-I and Class-II Local suppliers will be eligible to bid" — that is ALWAYS "CLASS_1_AND_2", NOT "CLASS_1_ONLY"!)
    - "CLASS_1_ONLY" ONLY if Class-II suppliers are explicitly barred from participating and ONLY Class-I (>=50% local content) may bid
  - Onsite OEM Warranty Duration (in years) — check Technical Specifications, Additional Specification Parameters, AND Buyer ATC
  - Option Clause Percentage (e.g., 25, 30, 50), its source ("BASE_PDF", "CORRIGENDUM", or "NONE"), and whether it is unpriced ("without any change in unit price")
  - Payment Terms (default 10 days for standard GeM CRAC unless custom milestones are specified)
3. CORRIGENDUM RECONCILIATION RULE:
  - If a Corrigendum is provided, its clauses SUPERSEDE the base PDF.
  - Put the superseding values into the top-level fields (e.g., option_clause_percent=30, option_clause_source="CORRIGENDUM").
  - Record EVERY amended or clarified term in `amendments` with BOTH `original_value` + `original_citation` AND `amended_value` + `corrigendum_citation`.
4. CITATIONS RULE:
  - Provide grounded `field_citations` referencing exact `--- PAGE N ---` / section headers or Corrigendum clause numbers.
  - Never invent values not supported by the source documents.
5. UNVERIFIED REQUIREMENTS RULE (FAIL-SAFE):
  - Populate `unverified_requirements` with any mandatory tender or Buyer-Added ATC requirement that is NOT covered by the automated numeric/boolean eligibility fields above.
  - Specifically look for:
    - Mandatory years of past experience (when not exempted) and past performance percentage (e.g., 50% quantity supplied in last 3 FYs)
    - Mandatory OEM Authorization Certificate (MAF), OEM turnover requirements, or functional local service centre mandates
    - Contradictory ATC clauses (e.g., header says MII Purchase Preference = No, but Buyer ATC mandates a Make in India certificate)
    - Unusual or restrictive technical/licensing requirements (e.g., perpetual software licenses, uncommon hardware combinations)
  - Each entry must cite the exact `source_doc` ("BASE_PDF" or "CORRIGENDUM"), `page_or_section`, and a concise `reason` explaining what the bid manager must verify. Leave as an empty list if none exist."""


MII_CLASS_1_AND_2_RE = re.compile(
    r"(?:only\s+from\s+class\s*[- ]?(?:1|i)\s*/\s*class\s*[- ]?(?:2|ii)|only\s+class\s*[- ]?(?:1|i)\s+and\s+class\s*[- ]?(?:2|ii))",
    re.IGNORECASE,
)


class SemanticExtractionError(ValueError):
    """Raised when Pydantic parsing succeeds but mandatory grounding/corrigendum rules fail."""


class TenderExtractorAgent:
    """Extracts canonical tender fields and reconciles corrigenda with exact citations."""

    def __init__(
        self,
        llm_client: LLMClient,
        max_transient_retries: int = 2,
        transient_backoff_seconds: float = 0.2,
    ) -> None:
        self.llm_client = llm_client
        self.max_transient_retries = max_transient_retries
        self.transient_backoff_seconds = transient_backoff_seconds

    def run(
        self,
        base_pdf_text: str,
        corrigendum_text: Optional[str] = None,
        retry_feedback: Optional[str] = None,
    ) -> tuple[ExtractedTenderData, list[ToolCallTrace]]:
        user_prompt = self._build_user_prompt(base_pdf_text, corrigendum_text, retry_feedback)

        raw_dict, tool_traces = execute_with_transient_retry(
            tool_name=f"llm.extract_tender[{self.llm_client.provider_name}]",
            fn=lambda: self.llm_client.generate_json(
                system_prompt=EXTRACTOR_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                response_schema=ExtractedTenderData,
            ),
            inputs_summary={
                "base_chars": len(base_pdf_text),
                "has_corrigendum": bool(corrigendum_text),
                "has_retry_feedback": bool(retry_feedback),
            },
            max_retries=self.max_transient_retries,
            base_backoff_seconds=self.transient_backoff_seconds,
        )

        extracted = ExtractedTenderData.model_validate(raw_dict)
        self._validate_semantics(
            extracted,
            has_corrigendum=bool(corrigendum_text),
            base_pdf_text=base_pdf_text,
        )
        return extracted, tool_traces

    @staticmethod
    def _validate_semantics(
        data: ExtractedTenderData,
        has_corrigendum: bool,
        base_pdf_text: str = "",
    ) -> None:
        if has_corrigendum:
            if not data.has_corrigendum:
                raise SemanticExtractionError(
                    "A Corrigendum document was provided, so `has_corrigendum` must be true."
                )
            if len(data.amendments) == 0:
                raise SemanticExtractionError(
                    "A Corrigendum document was provided, so `amendments` must list every superseded/clarified clause with original and amended citations."
                )

        if (
            data.mii_class_restriction == MIIClassRestriction.CLASS_1_ONLY
            and base_pdf_text
            and MII_CLASS_1_AND_2_RE.search(base_pdf_text)
        ):
            raise SemanticExtractionError(
                "Extracted mii_class_restriction='CLASS_1_ONLY', but the base PDF explicitly permits both "
                "Class-I and Class-II local suppliers ('Class 1/Class 2' or 'Class-I and Class-II'). "
                "Purchase preference for Class-I does not bar Class-II. Set mii_class_restriction to 'CLASS_1_AND_2'."
            )

    @staticmethod
    def _build_user_prompt(
        base_pdf_text: str,
        corrigendum_text: Optional[str],
        retry_feedback: Optional[str],
    ) -> str:
        parts = [f"BASE GEM TENDER DOCUMENT:\n{base_pdf_text}"]
        if corrigendum_text:
            parts.append(
                f"OFFICIAL CORRIGENDUM (SUPERSEDES BASE DOCUMENT WHERE APPLICABLE):\n{corrigendum_text}"
            )
        if retry_feedback:
            parts.append(
                "PREVIOUS OUTPUT FAILED VALIDATION. FIX ALL ERRORS BELOW AND RETURN VALID JSON:\n"
                f"{retry_feedback}"
            )
        return "\n\n".join(parts)