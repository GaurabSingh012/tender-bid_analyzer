"""Agent 2: Deterministic Eligibility & Financial Verifier (Pure Python + SQLite — NO LLM).

STRICT ARCHITECTURAL BOUNDARY:
This module must NEVER import or invoke any LLM client. All turnover averages,
exemptions, EMD/ePBG thresholds, and MII class gates are computed deterministically
against normalized SQLite tables.
"""

from __future__ import annotations

import time

from app.db.database import DatabaseManager
from app.models.schemas import (
    EligibilityGateResult,
    EligibilityReport,
    ExtractedTenderData,
    MIIClassRestriction,
    ToolCallTrace,
)


class EligibilityVerifier:
    """Deterministically verifies hard eligibility gates against SQLite company profile."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def verify(self, tender: ExtractedTenderData) -> tuple[EligibilityReport, list[ToolCallTrace]]:
        start = time.perf_counter()
        company = self.db.get_primary_company_profile()
        db_latency = round((time.perf_counter() - start) * 1000.0, 2)

        tool_traces = [
            ToolCallTrace(
                tool_name="sqlite.get_primary_company_profile",
                inputs={"query": "normalized companies + 3yr AVG(company_turnovers)"},
                output_summary=(
                    f"Loaded '{company.company_name}': 3yr avg turnover={company.avg_3yr_turnover_lakhs}L "
                    f"({', '.join(company.turnover_years)}), MSME={company.msme_registered} ({company.msme_category}), "
                    f"Class={company.local_supplier_class} ({company.local_content_percent}%), "
                    f"Max EMD=INR {company.max_emd_capacity_inr:,.0f}, Max ePBG={company.max_epbg_percent}%"
                ),
                latency_ms=db_latency,
                status="SUCCESS",
            )
        ]

        gates: list[EligibilityGateResult] = []
        hard_failures: list[str] = []
        soft_warnings: list[str] = []

        # ------------------------------------------------------------------
        # Gate 1: Minimum Average Annual Turnover (Policy Section 1.1)
        # ------------------------------------------------------------------
        req_turnover = tender.min_avg_annual_turnover_lakhs or 0.0
        turnover_exempt = (
            (company.msme_registered and tender.mse_exemption_turnover)
            or (company.startup_dpiit_recognized and tender.startup_exemption_turnover)
        )
        if req_turnover <= 0.0:
            turnover_passed = True
            turnover_reason = "Tender does not stipulate a minimum average annual turnover requirement."
        elif turnover_exempt:
            turnover_passed = True
            ex_type = "MSE" if (company.msme_registered and tender.mse_exemption_turnover) else "DPIIT Startup"
            turnover_reason = (
                f"Exempt via verified {ex_type} turnover exemption "
                f"(company 3-yr avg: INR {company.avg_3yr_turnover_lakhs} Lakhs vs required INR {req_turnover} Lakhs)."
            )
        elif company.avg_3yr_turnover_lakhs >= req_turnover:
            turnover_passed = True
            turnover_reason = (
                f"Company 3-year average turnover (INR {company.avg_3yr_turnover_lakhs} Lakhs) "
                f"meets/exceeds required INR {req_turnover} Lakhs."
            )
        else:
            turnover_passed = False
            turnover_reason = (
                f"Company 3-year average turnover (INR {company.avg_3yr_turnover_lakhs} Lakhs across "
                f"{', '.join(company.turnover_years)}) is below mandatory INR {req_turnover} Lakhs "
                f"and no applicable MSE/Startup turnover exemption applies."
            )
            hard_failures.append(f"[Policy Section 1.1] Turnover Gate failed: {turnover_reason}")

        gates.append(
            EligibilityGateResult(
                gate_name="Minimum Average Annual Turnover (3 Years)",
                policy_section="Policy Section 1.1",
                passed=turnover_passed,
                is_hard_gate=True,
                company_value=f"INR {company.avg_3yr_turnover_lakhs} Lakhs (MSME={company.msme_registered}, Startup={company.startup_dpiit_recognized})",
                tender_requirement=(
                    f"INR {req_turnover} Lakhs (MSE turnover exemption={tender.mse_exemption_turnover})"
                    if req_turnover > 0
                    else "Not specified"
                ),
                reason=turnover_reason,
            )
        )

        # ------------------------------------------------------------------
        # Gate 2: EMD Capacity Cap (Policy Section 1.2)
        # ------------------------------------------------------------------
        emd_amt = tender.emd_amount_inr if tender.emd_required else 0.0
        emd_exempt = company.msme_registered and tender.mse_emd_exemption_allowed
        if not tender.emd_required or emd_amt <= 0.0:
            emd_passed = True
            emd_reason = "No EMD is required for this tender."
        elif emd_amt <= company.max_emd_capacity_inr:
            emd_passed = True
            emd_reason = (
                f"Required EMD (INR {emd_amt:,.0f}) is within company EMD cap "
                f"(INR {company.max_emd_capacity_inr:,.0f})."
            )
        elif emd_exempt:
            emd_passed = True
            emd_reason = (
                f"Required EMD (INR {emd_amt:,.0f}) exceeds cap (INR {company.max_emd_capacity_inr:,.0f}), "
                "but company qualifies for verified MSE EMD exemption."
            )
        else:
            emd_passed = False
            emd_reason = (
                f"Required EMD (INR {emd_amt:,.0f}) exceeds company max EMD capacity "
                f"(INR {company.max_emd_capacity_inr:,.0f}) without verified MSE EMD exemption."
            )
            hard_failures.append(f"[Policy Section 1.2] EMD Cap failed: {emd_reason}")

        gates.append(
            EligibilityGateResult(
                gate_name="EMD Financial Capacity Cap",
                policy_section="Policy Section 1.2",
                passed=emd_passed,
                is_hard_gate=True,
                company_value=f"Max INR {company.max_emd_capacity_inr:,.0f}",
                tender_requirement=f"INR {emd_amt:,.0f}" if tender.emd_required else "Not Required",
                reason=emd_reason,
            )
        )

        # ------------------------------------------------------------------
        # Gate 3: Make in India (MII) Local Supplier Class (Policy Section 2.2)
        # ------------------------------------------------------------------
        is_class_1 = company.local_supplier_class.upper().replace(" ", "") in ("CLASS-I", "CLASS-1", "CLASSI")
        if tender.mii_class_restriction == MIIClassRestriction.CLASS_1_ONLY and not is_class_1:
            mii_passed = False
            mii_reason = (
                f"Tender is restricted exclusively to Class-I Local Suppliers (>=50% local content), "
                f"but company is {company.local_supplier_class} ({company.local_content_percent}% local content)."
            )
            hard_failures.append(f"[Policy Section 2.2] MII Class Gate failed: {mii_reason}")
        else:
            mii_passed = True
            mii_reason = (
                f"Company ({company.local_supplier_class}, {company.local_content_percent}% local content) "
                f"is eligible under tender MII restriction '{tender.mii_class_restriction.value}'."
            )

        gates.append(
            EligibilityGateResult(
                gate_name="Make in India (MII) Supplier Class",
                policy_section="Policy Section 2.2",
                passed=mii_passed,
                is_hard_gate=True,
                company_value=f"{company.local_supplier_class} ({company.local_content_percent}% local content)",
                tender_requirement=tender.mii_class_restriction.value,
                reason=mii_reason,
            )
        )

        # ------------------------------------------------------------------
        # Advisory Check 4: ePBG Threshold (Policy Section 1.3 — Escalation Gate, NOT Hard NO_GO)
        # ------------------------------------------------------------------
        epbg_pct = tender.epbg_percent if tender.epbg_required else 0.0
        if not tender.epbg_required or epbg_pct <= company.max_epbg_percent:
            epbg_ok = True
            epbg_reason = (
                f"ePBG ({epbg_pct:.2f}%) is within internal cap ({company.max_epbg_percent:.2f}%)."
                if tender.epbg_required
                else "No ePBG required."
            )
        else:
            epbg_ok = False
            epbg_reason = (
                f"ePBG ({epbg_pct:.2f}%) exceeds company cap ({company.max_epbg_percent:.2f}%); "
                "classified as HIGH commercial risk requiring Bid Manager escalation."
            )
            soft_warnings.append(f"[Policy Section 1.3] ePBG exceeds {company.max_epbg_percent:g}% cap: {epbg_reason}")

        gates.append(
            EligibilityGateResult(
                gate_name="ePBG Percentage Threshold",
                policy_section="Policy Section 1.3",
                passed=epbg_ok,
                is_hard_gate=False,
                company_value=f"Max {company.max_epbg_percent:.2f}%",
                tender_requirement=(
                    f"{epbg_pct:.2f}% ({tender.epbg_duration_months} months)"
                    if tender.epbg_required and tender.epbg_duration_months
                    else (f"{epbg_pct:.2f}%" if tender.epbg_required else "Not Required")
                ),
                reason=epbg_reason,
            )
        )

        # ------------------------------------------------------------------
        # Advisory Check 5: Unverified Tender / ATC Requirements (Fail-Safe Soft Gate)
        # ------------------------------------------------------------------
        unverified = tender.unverified_requirements
        if not unverified:
            unverified_ok = True
            unverified_reason = "No unverified mandatory tender or ATC requirements flagged."
        else:
            unverified_ok = False
            unverified_reason = (
                f"{len(unverified)} mandatory tender/ATC requirement(s) are not covered by automated "
                "eligibility gates and require manual Bid Manager verification."
            )
            for item in unverified:
                soft_warnings.append(
                    f"[Unverified Requirement | {item.source_doc} {item.page_or_section}] "
                    f"{item.requirement}: {item.reason}"
                )

        gates.append(
            EligibilityGateResult(
                gate_name="Unverified Mandatory Tender / ATC Requirements",
                policy_section="Manual Verification",
                passed=unverified_ok,
                is_hard_gate=False,
                company_value="Automated checks cover Turnover, EMD, MII Class, and ePBG only",
                tender_requirement=(
                    f"{len(unverified)} unverified clause(s) flagged" if unverified else "None"
                ),
                reason=unverified_reason,
            )
        )

        report = EligibilityReport(
            company_name=company.company_name,
            computed_3yr_avg_turnover_lakhs=company.avg_3yr_turnover_lakhs,
            turnover_years_used=company.turnover_years,
            is_eligible=(len(hard_failures) == 0),
            hard_failures=hard_failures,
            soft_warnings=soft_warnings,
            gates=gates,
        )
        return report, tool_traces