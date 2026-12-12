"""Shared Pytest fixtures, synthetic PDF builder, and deterministic scripted LLM mocks."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Callable, Type

import pytest
from pydantic import BaseModel

from app.db.database import DatabaseManager
from app.rag.policy_retriever import PolicyRetriever

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def make_simple_pdf_bytes(pages: list[str]) -> bytes:
    """Create a valid minimal multi-page PDF in memory with zero external dependencies."""
    objects: list[bytes] = []

    def add_obj(content: bytes) -> int:
        objects.append(content)
        return len(objects)

    # Reserve catalog (1) and pages (2)
    add_obj(b"")
    add_obj(b"")
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for text in pages:
        safe_lines = [
            line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            for line in text.splitlines()
        ]
        stream_parts = ["BT", "/F1 10 Tf", "40 760 Td", "14 TL"]
        for line in safe_lines:
            stream_parts.append(f"({line}) Tj T*")
        stream_parts.append("ET")
        stream_bytes = "\n".join(stream_parts).encode("latin-1", errors="replace")
        content_id = add_obj(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode()
            + stream_bytes
            + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>".encode()
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode()

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(buf.tell())
        buf.write(f"{idx} 0 obj\n".encode())
        buf.write(obj)
        buf.write(b"\nendobj\n")

    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n".encode())
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode())
    buf.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode()
    )
    return buf.getvalue()


class ScriptedMockLLMClient:
    """Deterministic scripted LLM mock that yields responses or raises errors in sequence."""

    provider_name = "scripted_mock"

    def __init__(self, responses: list[dict[str, Any] | Exception | Callable[..., dict[str, Any]]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[BaseModel],
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "schema": response_schema.__name__,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
        )
        if not self._responses:
            raise AssertionError(f"Unexpected extra LLM call for schema {response_schema.__name__}")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        if callable(nxt):
            return nxt(system_prompt, user_prompt, response_schema)
        return nxt


@pytest.fixture
def seeded_db(tmp_path: Path) -> DatabaseManager:
    db = DatabaseManager(tmp_path / "test_tender.db")
    db.seed_company_profile(PROJECT_ROOT / "data" / "company_profile.json")
    return db


@pytest.fixture
def policy_retriever() -> PolicyRetriever:
    return PolicyRetriever(PROJECT_ROOT / "data" / "internal_bid_policy.md")


# ---------------------------------------------------------------------------
# Realistic Ground-Truth Payloads Matching the 3 GeM Starter Packets
# ---------------------------------------------------------------------------


def packet_1_icmr_extracted() -> dict[str, Any]:
    return {
        "bid_number": "GEM/2025/B/6950738",
        "buyer_organization": "ICMR National Institute For Research In Reproductive Health, Mumbai",
        "item_category": "High End Laptop - Notebook (Q2)",
        "quantity": 5,
        "estimated_bid_value_inr": 460000.0,
        "min_avg_annual_turnover_lakhs": 2.0,
        "mse_exemption_turnover": False,
        "mse_exemption_experience": False,
        "startup_exemption_turnover": False,
        "startup_exemption_experience": False,
        "emd_required": False,
        "emd_amount_inr": 0.0,
        "mse_emd_exemption_allowed": False,
        "epbg_required": False,
        "epbg_percent": 0.0,
        "epbg_duration_months": None,
        "mii_purchase_preference": False,
        "mii_class_restriction": "NONE",
        "warranty_years": 3.0,
        "warranty_details": "3 year onsite warranty for parts and labour",
        "option_clause_percent": 50.0,
        "option_clause_source": "BASE_PDF",
        "option_clause_unpriced": False,
        "payment_terms_days": 10,
        "payment_terms_summary": "Standard GeM 10-day CRAC payment terms",
        "bid_end_date": "26-12-2025 10:00:00",
        "has_corrigendum": False,
        "corrigendum_id": None,
        "amendments": [],
        "field_citations": [
            {
                "field_name": "bid_number",
                "source_doc": "BASE_PDF",
                "page_or_section": "Page 1, Header",
                "quote": "Bid Number: GEM/2025/B/6950738",
            },
            {
                "field_name": "min_avg_annual_turnover_lakhs",
                "source_doc": "BASE_PDF",
                "page_or_section": "Page 1, Bid Details",
                "quote": "Minimum Average Annual Turnover of the bidder (For 3 Years): 2 Lakh(s)",
            },
            {
                "field_name": "warranty_years",
                "source_doc": "BASE_PDF",
                "page_or_section": "Page 5, Additional Specification Parameters",
                "quote": "3 year onsite warranty for parts and labour",
            },
        ],
    }


def packet_1_icmr_risk_audit() -> dict[str, Any]:
    return {
        "overall_risk_level": "LOW",
        "escalation_required": False,
        "risk_flags": [
            {
                "title": "Standard 3-Year Onsite Warranty",
                "severity": "LOW",
                "policy_section": "Policy Section 2.1",
                "policy_quote": "Standard hardware bids with up to 3 years of onsite warranty are LOW risk.",
                "tender_citation": "Base PDF Page 5 Additional Specifications & Page 9 ATC Clause 16",
                "reasoning": "3-year onsite warranty falls within the standard <=3-year low-risk policy window.",
                "requires_escalation": False,
            },
            {
                "title": "Standard GeM Payment Terms",
                "severity": "LOW",
                "policy_section": "Policy Section 3.2",
                "policy_quote": "Standard GeM 10-day CRAC payment terms are LOW risk.",
                "tender_citation": "Base PDF GeM GTC / CRAC Terms (Page 7)",
                "reasoning": "Standard GeM 10-day CRAC payment cycle poses low cashflow risk.",
                "requires_escalation": False,
            },
        ],
        "retrieved_policy_sections": ["Policy Section 2.1", "Policy Section 3.2"],
        "summary": "All commercial and warranty terms fall within low-risk internal bid policy boundaries.",
    }


def packet_2_ignou_extracted() -> dict[str, Any]:
    return {
        "bid_number": "GEM/2025/B/6985823",
        "buyer_organization": "Indira Gandhi National Open University (IGNOU)",
        "item_category": "Internet Bandwidth and Replication Service - Internet Leased Line",
        "quantity": 1,
        "estimated_bid_value_inr": 3150000.0,
        "min_avg_annual_turnover_lakhs": 120.0,
        "mse_exemption_turnover": False,
        "mse_exemption_experience": True,
        "startup_exemption_turnover": False,
        "startup_exemption_experience": True,
        "emd_required": True,
        "emd_amount_inr": 31500.0,
        "mse_emd_exemption_allowed": True,
        "epbg_required": True,
        "epbg_percent": 5.0,
        "epbg_duration_months": 38,
        "mii_purchase_preference": True,
        "mii_class_restriction": "NONE",
        "warranty_years": None,
        "warranty_details": "3-year managed service contract",
        "option_clause_percent": 25.0,
        "option_clause_source": "BASE_PDF",
        "option_clause_unpriced": False,
        "payment_terms_days": 10,
        "payment_terms_summary": "Standard GeM CRAC terms",
        "bid_end_date": "13-02-2026 14:00:00",
        "has_corrigendum": False,
        "corrigendum_id": None,
        "amendments": [],
        "field_citations": [
            {
                "field_name": "min_avg_annual_turnover_lakhs",
                "source_doc": "BASE_PDF",
                "page_or_section": "Page 1, Bid Details",
                "quote": "Minimum Average Annual Turnover of the bidder (For 3 Years): 120 Lakh(s)",
            },
            {
                "field_name": "emd_amount_inr",
                "source_doc": "BASE_PDF",
                "page_or_section": "Page 2, EMD Detail",
                "quote": "EMD Amount: 31500",
            },
        ],
    }


def packet_3_iit_ropar_extracted() -> dict[str, Any]:
    return {
        "bid_number": "GEM/2025/B/6826106",
        "buyer_organization": "Indian Institute Of Technology (IIT) Ropar",
        "item_category": "High End Desktop Computer (Q2)",
        "quantity": 55,
        "estimated_bid_value_inr": None,
        "min_avg_annual_turnover_lakhs": None,
        "mse_exemption_turnover": False,
        "mse_exemption_experience": False,
        "startup_exemption_turnover": False,
        "startup_exemption_experience": False,
        "emd_required": True,
        "emd_amount_inr": 97860.0,
        "mse_emd_exemption_allowed": False,
        "epbg_required": True,
        "epbg_percent": 5.0,
        "epbg_duration_months": 62,
        "mii_purchase_preference": True,
        "mii_class_restriction": "CLASS_1_AND_2",
        "warranty_years": 5.0,
        "warranty_details": "5-year onsite OEM warranty mandatory and non-negotiable",
        "option_clause_percent": 30.0,
        "option_clause_source": "CORRIGENDUM",
        "option_clause_unpriced": True,
        "payment_terms_days": 10,
        "payment_terms_summary": "Standard GeM 10-day CRAC payment terms",
        "bid_end_date": "26-11-2025 16:00:00",
        "has_corrigendum": True,
        "corrigendum_id": "GEM/2025/B/6826106-C1",
        "amendments": [
            {
                "field_name": "option_clause_percent",
                "original_value": "25% (Base PDF Page 9, ATC Clause 1)",
                "amended_value": "30% without change in unit price",
                "original_citation": "Base PDF Page 9, Buyer Added ATC Clause 1 (OPTION CLAUSE)",
                "corrigendum_citation": "Corrigendum GEM/2025/B/6826106-C1, Clause 1",
                "rationale": "Supersedes base 25% option clause to 30% unpriced quantity variation.",
            },
            {
                "field_name": "warranty_years",
                "original_value": "3, 4, 5 or higher (table) / 5 Years (Additional Specs)",
                "amended_value": "5-year onsite OEM warranty mandatory and non-negotiable",
                "original_citation": "Base PDF Page 6, Warranty & Additional Spec Parameters",
                "corrigendum_citation": "Corrigendum GEM/2025/B/6826106-C1, Clause 2",
                "rationale": "Confirms 5-year onsite OEM warranty cannot be negotiated down.",
            },
            {
                "field_name": "bid_end_date",
                "original_value": "19-11-2025 16:00:00",
                "amended_value": "Extended by 7 days (26-11-2025 16:00:00)",
                "original_citation": "Base PDF Page 1, Bid End Date/Time",
                "corrigendum_citation": "Corrigendum GEM/2025/B/6826106-C1, Clause 3",
                "rationale": "Bid submission deadline extended by 7 days.",
            },
        ],
        "field_citations": [
            {
                "field_name": "emd_amount_inr",
                "source_doc": "BASE_PDF",
                "page_or_section": "Page 2, EMD Detail",
                "quote": "EMD Amount: 97860",
            },
            {
                "field_name": "mii_class_restriction",
                "source_doc": "BASE_PDF",
                "page_or_section": "Page 3, MII Purchase Preference",
                "quote": "Allow participation only from Class 1/Class 2 local suppliers",
            },
            {
                "field_name": "option_clause_percent",
                "source_doc": "CORRIGENDUM",
                "page_or_section": "Corrigendum C1, Clause 1",
                "quote": "increase or decrease the contract quantity up to 30% without any change in unit price",
            },
        ],
    }


def packet_3_iit_ropar_risk_audit() -> dict[str, Any]:
    return {
        "overall_risk_level": "HIGH",
        "escalation_required": True,
        "risk_flags": [
            {
                "title": "Mandatory 5-Year Onsite OEM Warranty",
                "severity": "HIGH",
                "policy_section": "Policy Section 2.1",
                "policy_quote": "Any bid mandating more than 3 years of onsite OEM warranty (e.g., 5 years) is classified as HIGH risk and must be escalated to the Bid Manager for margin approval.",
                "tender_citation": "Corrigendum GEM/2025/B/6826106-C1 Clause 2 & Base PDF Page 6",
                "reasoning": "5-year non-negotiable onsite OEM warranty exceeds the 3-year policy threshold and requires Bid Manager margin approval.",
                "requires_escalation": True,
            },
            {
                "title": "Corrigendum Unpriced Option Clause (30%)",
                "severity": "HIGH",
                "policy_section": "Policy Section 3.1",
                "policy_quote": "If a Corrigendum introduces an ambiguous commercial obligation or an unpriced Option Clause (>25% quantity variation), flag as HIGH risk and ESCALATE.",
                "tender_citation": "Corrigendum GEM/2025/B/6826106-C1 Clause 1 (superseding Base PDF Page 9 ATC Clause 1)",
                "reasoning": "Corrigendum raises the option clause from 25% to 30% without unit price adjustment, triggering mandatory HIGH risk escalation.",
                "requires_escalation": True,
            },
        ],
        "retrieved_policy_sections": ["Policy Section 2.1", "Policy Section 3.1"],
        "summary": "Two HIGH commercial risk flags triggered by 5-year mandatory warranty and Corrigendum 30% unpriced option clause.",
    }
