"""Strictly typed Pydantic v2 models for inter-agent state and API contracts."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


POLICY_SECTION_PATTERN = re.compile(r"^Policy Section \d+(\.\d+)*$")


class BidDecision(str, Enum):
    GO = "GO"
    NO_GO = "NO_GO"
    ESCALATE_TO_BID_MANAGER = "ESCALATE_TO_BID_MANAGER"


class RunStatus(str, Enum):
    RUNNING = "RUNNING"
    PAUSED_FOR_HUMAN_REVIEW = "PAUSED_FOR_HUMAN_REVIEW"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class RiskSeverity(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class HumanDecision(str, Enum):
    APPROVE = "APPROVE"
    REJECT = "REJECT"


class MIIClassRestriction(str, Enum):
    NONE = "NONE"
    CLASS_1_AND_2 = "CLASS_1_AND_2"
    CLASS_1_ONLY = "CLASS_1_ONLY"


class OptionClauseSource(str, Enum):
    NONE = "NONE"
    BASE_PDF = "BASE_PDF"
    CORRIGENDUM = "CORRIGENDUM"


# ---------------------------------------------------------------------------
# Agent 1: Tender & Amendment Extractor Models
# ---------------------------------------------------------------------------


class FieldCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field_name: str = Field(..., min_length=1, description="Schema field name supported by this citation.")
    source_doc: Literal["BASE_PDF", "CORRIGENDUM"] = Field(..., description="Originating document.")
    page_or_section: str = Field(..., min_length=1, description="Exact page number and/or clause reference.")
    quote: str = Field(..., min_length=1, description="Short verbatim snippet proving the extracted value.")


class AmendmentRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field_name: str = Field(..., min_length=1)
    original_value: str = Field(..., min_length=1)
    amended_value: str = Field(..., min_length=1)
    original_citation: str = Field(..., min_length=1, description="Base PDF page/clause citation.")
    corrigendum_citation: str = Field(..., min_length=1, description="Corrigendum clause/line citation.")
    rationale: str = Field(..., min_length=1)


class UnverifiedRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requirement: str = Field(
        ...,
        min_length=3,
        description="Mandatory tender or ATC requirement not covered by automated eligibility checks.",
    )
    source_doc: Literal["BASE_PDF", "CORRIGENDUM"] = Field(..., description="Originating document.")
    page_or_section: str = Field(..., min_length=1, description="Exact page number and/or ATC clause reference.")
    reason: str = Field(
        ...,
        min_length=5,
        description="Why a bid manager must manually verify this before bidding.",
    )


class ExtractedTenderData(BaseModel):
    """Canonical structured extraction output from Agent 1 (reconciled with Corrigendum if present)."""

    model_config = ConfigDict(extra="forbid")

    bid_number: str = Field(..., min_length=3)
    buyer_organization: str = Field(..., min_length=2)
    item_category: str = Field(..., min_length=2)
    quantity: Optional[int] = Field(default=None, ge=1)
    estimated_bid_value_inr: Optional[float] = Field(default=None, ge=0)
    min_avg_annual_turnover_lakhs: Optional[float] = Field(default=None, ge=0)
    mse_exemption_turnover: bool = False
    mse_exemption_experience: bool = False
    startup_exemption_turnover: bool = False
    startup_exemption_experience: bool = False
    emd_required: bool = False
    emd_amount_inr: float = Field(default=0.0, ge=0)
    mse_emd_exemption_allowed: bool = False
    epbg_required: bool = False
    epbg_percent: float = Field(default=0.0, ge=0, le=100)
    epbg_duration_months: Optional[int] = Field(default=None, ge=0)
    mii_purchase_preference: bool = False
    mii_class_restriction: MIIClassRestriction = MIIClassRestriction.NONE
    warranty_years: Optional[float] = Field(default=None, ge=0)
    warranty_details: Optional[str] = None
    option_clause_percent: Optional[float] = Field(default=None, ge=0, le=100)
    option_clause_source: OptionClauseSource = OptionClauseSource.NONE
    option_clause_unpriced: bool = False
    payment_terms_days: int = Field(default=10, ge=0)
    payment_terms_summary: str = Field(default="Standard GeM 10-day CRAC payment terms")
    bid_end_date: Optional[str] = None
    has_corrigendum: bool = False
    corrigendum_id: Optional[str] = None
    amendments: list[AmendmentRecord] = Field(default_factory=list)
    field_citations: list[FieldCitation] = Field(default_factory=list)
    unverified_requirements: list[UnverifiedRequirement] = Field(default_factory=list)

    @field_validator("field_citations")
    @classmethod
    def must_include_citations(cls, value: list[FieldCitation]) -> list[FieldCitation]:
        if len(value) < 2:
            raise ValueError("At least 2 grounded field_citations with page/section references are required.")
        return value


# ---------------------------------------------------------------------------
# Agent 2: Deterministic Eligibility & Financial Verifier Models (NO LLM)
# ---------------------------------------------------------------------------


class EligibilityGateResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gate_name: str
    policy_section: str
    passed: bool
    is_hard_gate: bool = True
    company_value: str
    tender_requirement: str
    reason: str


class EligibilityReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    company_name: str
    computed_3yr_avg_turnover_lakhs: float
    turnover_years_used: list[str]
    is_eligible: bool
    hard_failures: list[str] = Field(default_factory=list)
    soft_warnings: list[str] = Field(default_factory=list)
    gates: list[EligibilityGateResult] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Agent 3: Commercial Risk Auditor Models (RAG + Mandatory Citations)
# ---------------------------------------------------------------------------


class PolicyChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    section_id: str  # e.g. "Policy Section 2.1"
    parent_heading: str
    title: str
    content: str
    score: float = 0.0


class RiskFlag(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=3)
    severity: RiskSeverity
    policy_section: str = Field(
        ...,
        description="Must match exact format 'Policy Section X' or 'Policy Section X.Y(.Z)' (e.g. 'Policy Section 2.1').",
    )
    policy_quote: str = Field(
        ...,
        min_length=8,
        description="Short verbatim quote copied from the cited policy clause proving the redline.",
    )
    tender_citation: str = Field(
        ...,
        min_length=3,
        description="Exact base PDF page/clause or Corrigendum clause supporting this risk flag.",
    )
    reasoning: str = Field(..., min_length=10)
    requires_escalation: bool = False

    @field_validator("policy_section")
    @classmethod
    def validate_policy_section_format(cls, value: str) -> str:
        cleaned = value.strip()
        if not POLICY_SECTION_PATTERN.match(cleaned):
            raise ValueError(
                f"Invalid policy_section '{value}'. Must match 'Policy Section X' or 'Policy Section X.Y(.Z)' (e.g., 'Policy Section 2.1')."
            )
        return cleaned


class RiskAuditReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    overall_risk_level: RiskSeverity
    escalation_required: bool
    risk_flags: list[RiskFlag] = Field(..., min_length=1)
    retrieved_policy_sections: list[str] = Field(default_factory=list)
    summary: str = Field(..., min_length=10)


# ---------------------------------------------------------------------------
# Observability, Trace & Orchestrator State Models
# ---------------------------------------------------------------------------


class ToolCallTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str
    inputs: dict[str, Any] = Field(default_factory=dict)
    output_summary: str
    latency_ms: float
    status: Literal["SUCCESS", "TRANSIENT_ERROR_RETRIED", "FAILED"] = "SUCCESS"
    error: Optional[str] = None


class NodeExecutionTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_index: int
    node_name: str
    status: Literal["SUCCESS", "RETRYING", "FAILED", "PAUSED", "SKIPPED"]
    attempt: int = 1
    latency_ms: float = 0.0
    input_summary: dict[str, Any] = Field(default_factory=dict)
    output_summary: dict[str, Any] = Field(default_factory=dict)
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    error_message: Optional[str] = None
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class HumanReviewRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: HumanDecision
    reviewer_notes: str
    reviewed_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class WorkflowState(BaseModel):
    """Typed state machine payload persisted to SQLite at checkpoints and completion."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    tender_filename: str
    corrigendum_filename: Optional[str] = None
    strict_mode: bool = False
    status: RunStatus = RunStatus.RUNNING
    current_node: str = "init"
    decision: Optional[BidDecision] = None
    decision_rationale: str = ""
    extracted_tender: Optional[ExtractedTenderData] = None
    eligibility_report: Optional[EligibilityReport] = None
    risk_audit: Optional[RiskAuditReport] = None
    human_review: Optional[HumanReviewRecord] = None
    retry_counts: dict[str, int] = Field(default_factory=dict)
    error_message: Optional[str] = None
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


# ---------------------------------------------------------------------------
# FastAPI Request / Response Contracts
# ---------------------------------------------------------------------------


class CitationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_type: Literal[
        "TENDER_FIELD",
        "CORRIGENDUM_AMENDMENT",
        "POLICY_RISK",
        "ELIGIBILITY_GATE",
        "UNVERIFIED_REQUIREMENT",
    ]
    reference: str
    detail: str


class AnalyzeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    status: RunStatus
    strict_mode: bool = False
    decision: Optional[BidDecision]
    decision_rationale: str
    hitl_required: bool
    extracted_tender: Optional[ExtractedTenderData] = None
    eligibility_report: Optional[EligibilityReport] = None
    risk_audit: Optional[RiskAuditReport] = None
    citations: list[CitationSummary] = Field(default_factory=list)
    created_at: str
    updated_at: str


class ResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: HumanDecision
    reviewer_notes: str = Field(..., min_length=3, max_length=2000)


class ResumeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    status: RunStatus
    previous_decision: BidDecision
    final_decision: BidDecision
    decision_rationale: str
    human_review: HumanReviewRecord
    updated_at: str


class RunTraceResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    tender_filename: str
    corrigendum_filename: Optional[str]
    status: RunStatus
    decision: Optional[BidDecision]
    decision_rationale: str
    total_latency_ms: float
    total_retries: int
    retry_counts: dict[str, int]
    human_review: Optional[HumanReviewRecord]
    traces: list[NodeExecutionTrace]
    created_at: str
    updated_at: str