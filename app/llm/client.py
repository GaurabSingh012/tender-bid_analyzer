"""Pluggable LLM client interface supporting Gemini, OpenAI, and offline Mock mode."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Optional, Protocol, Type

from pydantic import BaseModel

from app.config import Settings
from app.utils.resilience import LLMTimeoutError, TransientToolError


class LLMClient(Protocol):
    """Protocol for structured JSON generation across LLM providers and test mocks."""

    provider_name: str

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[BaseModel],
    ) -> dict[str, Any]:
        """Return a parsed JSON dictionary matching the requested response schema."""
        ...


class GeminiLLMClient:
    """Google Gemini client using the official `google-genai` SDK."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash",
        timeout: float = 90.0,
        thinking_budget: int = 512,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini.")
        from google import genai  # Lazy import so tests don't require SDK installed
        from google.genai import types

        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(timeout * 1000)),
        )
        self._types = types
        self._model = model
        self._timeout = timeout
        self._thinking_budget = thinking_budget

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[BaseModel],
    ) -> dict[str, Any]:
        # Compact JSON schema cuts unnecessary prompt tokens
        schema_json = json.dumps(response_schema.model_json_schema(), separators=(",", ":"))
        full_system = (
            f"{system_prompt}\n\n"
            f"You MUST return ONLY a valid JSON object strictly conforming to this JSON Schema:\n"
            f"{schema_json}"
        )

        config_kwargs: dict[str, Any] = {
            "system_instruction": full_system,
            "response_mime_type": "application/json",
            "temperature": 0.0,
        }
        if self._thinking_budget >= 0 and hasattr(self._types, "ThinkingConfig"):
            config_kwargs["thinking_config"] = self._types.ThinkingConfig(
                thinking_budget=self._thinking_budget
            )

        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=user_prompt,
                config=self._types.GenerateContentConfig(**config_kwargs),
            )
        except TimeoutError as exc:
            raise LLMTimeoutError(str(exc)) from exc
        except Exception as exc:
            msg = str(exc).lower()
            # Fallback if a model requires thinking enabled (e.g., rejects thinking_budget=0)
            if "thinking" in msg and "thinking_config" in config_kwargs:
                config_kwargs.pop("thinking_config", None)
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=user_prompt,
                    config=self._types.GenerateContentConfig(**config_kwargs),
                )
            elif any(k in msg for k in ("timeout", "deadline", "504")):
                raise LLMTimeoutError(str(exc)) from exc
            elif any(k in msg for k in ("429", "500", "503", "rate limit", "unavailable")):
                raise TransientToolError(str(exc)) from exc
            else:
                raise

        text = (response.text or "").strip()
        return _parse_json_payload(text)


class OpenAILLMClient:
    """OpenAI client using the official `openai` SDK."""

    provider_name = "openai"

    def __init__(self, api_key: str, model: str = "gpt-4o-mini", timeout: float = 45.0) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        from openai import OpenAI  # Lazy import

        self._client = OpenAI(api_key=api_key, timeout=timeout)
        self._model = model

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[BaseModel],
    ) -> dict[str, Any]:
        schema_json = json.dumps(response_schema.model_json_schema(), indent=2)
        full_system = (
            f"{system_prompt}\n\n"
            f"Return ONLY a strict JSON object matching this JSON Schema (no extra keys):\n"
            f"{schema_json}"
        )
        try:
            completion = self._client.chat.completions.create(
                model=self._model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": full_system},
                    {"role": "user", "content": user_prompt},
                ],
            )
        except TimeoutError as exc:
            raise LLMTimeoutError(str(exc)) from exc
        except Exception as exc:
            msg = str(exc).lower()
            if any(k in msg for k in ("timeout", "deadline", "504")):
                raise LLMTimeoutError(str(exc)) from exc
            if any(k in msg for k in ("429", "500", "503", "rate limit", "connection", "unavailable")):
                raise TransientToolError(str(exc)) from exc
            raise

        content = (completion.choices[0].message.content or "").strip()
        return _parse_json_payload(content)


class LocalHeuristicMockLLMClient:
    """Offline heuristic LLM substitute for zero-key local Swagger demos.

    NOTE: Intended strictly for offline smoke testing without an API key.
    Set LLM_PROVIDER=gemini or LLM_PROVIDER=openai for real LLM reasoning.
    """

    provider_name = "mock"

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[BaseModel],
    ) -> dict[str, Any]:
        schema_name = response_schema.__name__
        if schema_name == "ExtractedTenderData":
            return self._mock_extract(user_prompt)
        if schema_name == "RiskAuditReport":
            return self._mock_risk_audit(user_prompt)
        raise ValueError(f"Unsupported mock schema: {schema_name}")

    def _mock_extract(self, prompt: str) -> dict[str, Any]:
        has_corr = "--- CORRIGENDUM" in prompt
        base_part, corr_part = (prompt.split("--- CORRIGENDUM", 1) + [""])[:2]

        bid_match = re.search(r"GEM/\d{4}/B/\d+", base_part)
        bid_number = bid_match.group(0) if bid_match else "GEM/2025/B/UNKNOWN"

        org_match = re.search(r"Organisation Name\s*[|\n]\s*([^\n]+)", base_part, re.I)
        buyer_org = org_match.group(1).strip() if org_match else "Government Buyer Organization"

        cat_match = re.search(r"Item Category\s*[|\n]\s*([^\n]+)", base_part, re.I)
        item_cat = cat_match.group(1).strip() if cat_match else "IT Hardware / Services"

        qty_match = re.search(r"Total Quantity\s*[|\n]\s*(\d+)", base_part, re.I)
        qty = int(qty_match.group(1)) if qty_match else 1

        est_match = re.search(r"Estimated Bid Value\s*[|\n]\s*(\d+(?:\.\d+)?)", base_part, re.I)
        est_val = float(est_match.group(1)) if est_match else None

        turn_match = re.search(
            r"Minimum Average Annual Turnover of the\s*bidder.*?(\d+(?:\.\d+)?)\s*Lakh",
            base_part,
            re.I | re.S,
        )
        min_turnover = float(turn_match.group(1)) if turn_match else None

        emd_amt_match = re.search(r"EMD Amount\s*[|\n]\s*(\d+(?:\.\d+)?)", base_part, re.I)
        emd_amt = float(emd_amt_match.group(1)) if emd_amt_match else 0.0
        emd_req = emd_amt > 0

        epbg_pct_match = re.search(r"ePBG Percentage\(%\)\s*[|\n]\s*(\d+(?:\.\d+)?)", base_part, re.I)
        epbg_pct = float(epbg_pct_match.group(1)) if epbg_pct_match else 0.0
        epbg_req = epbg_pct > 0

        epbg_dur_match = re.search(r"Duration of ePBG\s*required.*?(\d+)", base_part, re.I | re.S)
        epbg_dur = int(epbg_dur_match.group(1)) if epbg_dur_match else None

        mii_class = "NONE"
        if re.search(r"Only Class-I and Class-II|Class 1/\s*Class 2", base_part, re.I):
            mii_class = "CLASS_1_AND_2"
        elif re.search(r"exclusively.*Class-?I|only Class-?I Local", base_part, re.I):
            mii_class = "CLASS_1_ONLY"

        warranty_years = None
        if re.search(r"OEM onsite warranty\s*=\s*5\s*Year", base_part, re.I):
            warranty_years = 5.0
        elif re.search(r"3\s*year[s]?\s*onsite\s*warranty|Warranty period.*?3\s*years", base_part, re.I | re.S):
            warranty_years = 3.0

        opt_pct = None
        opt_src = "NONE"
        opt_unpriced = False
        base_opt = re.search(r"OPTION CLAUSE:.*?up to\s*(\d+)\s*(?:percent|%)", base_part, re.I | re.S)
        if base_opt:
            opt_pct = float(base_opt.group(1))
            opt_src = "BASE_PDF"

        amendments: list[dict[str, Any]] = []
        corrigendum_id = None
        bid_end_match = re.search(r"Bid End Date/Time\s*[|\n]\s*([\d\-: ]+)", base_part, re.I)
        bid_end_date = bid_end_match.group(1).strip() if bid_end_match else None

        if has_corr:
            cid = re.search(r"Bid Corrigendum:\s*(\S+)", corr_part, re.I)
            corrigendum_id = cid.group(1).strip() if cid else f"{bid_number}-C1"

            c_opt = re.search(r"OPTION CLAUSE:.*?up to\s*(\d+)%", corr_part, re.I | re.S)
            if c_opt:
                new_opt = float(c_opt.group(1))
                amendments.append(
                    {
                        "field_name": "option_clause_percent",
                        "original_value": f"{int(opt_pct)}%" if opt_pct is not None else "Not specified",
                        "amended_value": f"{int(new_opt)}% without change in unit price",
                        "original_citation": "Base PDF Page 9, Buyer Added ATC Clause 1 (OPTION CLAUSE)",
                        "corrigendum_citation": f"Corrigendum {corrigendum_id}, Clause 1 (OPTION CLAUSE)",
                        "rationale": "Corrigendum increases option clause quantity variation from 25% to 30% without unit price change.",
                    }
                )
                opt_pct = new_opt
                opt_src = "CORRIGENDUM"
                opt_unpriced = "without any change in unit price" in corr_part.lower()

            c_war = re.search(r"WARRANTY CLARIFICATION:.*?(\d+)-year onsite OEM warranty", corr_part, re.I | re.S)
            if c_war:
                new_w = float(c_war.group(1))
                amendments.append(
                    {
                        "field_name": "warranty_years",
                        "original_value": "3, 4, 5 or higher (Base Table Page 6) / 5 Years (Additional Spec Page 6)",
                        "amended_value": f"{int(new_w)} years mandatory and non-negotiable",
                        "original_citation": "Base PDF Page 6, Technical Specifications & Additional Spec Parameters",
                        "corrigendum_citation": f"Corrigendum {corrigendum_id}, Clause 2 (WARRANTY CLARIFICATION)",
                        "rationale": "Corrigendum clarifies that 5-year onsite OEM warranty is strictly mandatory and non-negotiable.",
                    }
                )
                warranty_years = new_w

            c_ext = re.search(r"Extended by\s*(\d+)\s*days", corr_part, re.I)
            if c_ext:
                amendments.append(
                    {
                        "field_name": "bid_end_date",
                        "original_value": bid_end_date or "Original Bid End Date",
                        "amended_value": f"Extended by {c_ext.group(1)} days",
                        "original_citation": "Base PDF Page 1, Bid Details (Bid End Date/Time)",
                        "corrigendum_citation": f"Corrigendum {corrigendum_id}, Clause 3 (BID SUBMISSION)",
                        "rationale": "Bid submission deadline extended by 7 days.",
                    }
                )

        citations = [
            {
                "field_name": "bid_number",
                "source_doc": "BASE_PDF",
                "page_or_section": "Page 1, Header",
                "quote": f"Bid Number: {bid_number}",
            },
            {
                "field_name": "min_avg_annual_turnover_lakhs",
                "source_doc": "BASE_PDF",
                "page_or_section": "Page 1, Bid Details",
                "quote": f"Minimum Average Annual Turnover: {min_turnover} Lakh(s)" if min_turnover is not None else "Turnover requirement not specified",
            },
            {
                "field_name": "emd_amount_inr",
                "source_doc": "BASE_PDF",
                "page_or_section": "Page 2, EMD Detail",
                "quote": f"EMD Amount: {emd_amt}" if emd_req else "EMD Required: No",
            },
        ]
        if warranty_years is not None:
            citations.append(
                {
                    "field_name": "warranty_years",
                    "source_doc": "CORRIGENDUM" if has_corr else "BASE_PDF",
                    "page_or_section": f"Corrigendum {corrigendum_id}, Clause 2" if has_corr else "Page 5/6, Warranty Specification",
                    "quote": f"{int(warranty_years)} year(s) onsite OEM warranty",
                }
            )

        return {
            "bid_number": bid_number,
            "buyer_organization": buyer_org,
            "item_category": item_cat,
            "quantity": qty,
            "estimated_bid_value_inr": est_val,
            "min_avg_annual_turnover_lakhs": min_turnover,
            "mse_exemption_turnover": False,
            "mse_exemption_experience": bool(re.search(r"MSE Relaxation for Years Of Experience\s*[|\n]\s*Yes", base_part, re.I)),
            "startup_exemption_turnover": False,
            "startup_exemption_experience": bool(re.search(r"Startup Relaxation for Years Of Experience\s*[|\n]\s*Yes", base_part, re.I)),
            "emd_required": emd_req,
            "emd_amount_inr": emd_amt,
            "mse_emd_exemption_allowed": False,
            "epbg_required": epbg_req,
            "epbg_percent": epbg_pct,
            "epbg_duration_months": epbg_dur,
            "mii_purchase_preference": bool(re.search(r"MII (?:Purchase Preference|Compliance)\s*[|\n]\s*Yes", base_part, re.I)),
            "mii_class_restriction": mii_class,
            "warranty_years": warranty_years,
            "warranty_details": f"{int(warranty_years)}-year onsite OEM warranty" if warranty_years else None,
            "option_clause_percent": opt_pct,
            "option_clause_source": opt_src,
            "option_clause_unpriced": opt_unpriced,
            "payment_terms_days": 10,
            "payment_terms_summary": "Standard GeM 10-day CRAC payment terms",
            "bid_end_date": bid_end_date,
            "has_corrigendum": has_corr,
            "corrigendum_id": corrigendum_id,
            "amendments": amendments,
            "field_citations": citations,
        }

    def _mock_risk_audit(self, prompt: str) -> dict[str, Any]:
        # Parse embedded extracted_tender JSON block from the prompt
        match = re.search(r"EXTRACTED_TENDER_JSON:\n(\{.*?\})\n\nRETRIEVED_POLICY_CLAUSES:", prompt, re.S)
        tender = json.loads(match.group(1)) if match else {}
        flags: list[dict[str, Any]] = []

        warranty = tender.get("warranty_years")
        if warranty is not None and warranty > 3:
            cite = (
                f"Corrigendum {tender.get('corrigendum_id')}, Clause 2 & Base PDF Page 6"
                if tender.get("has_corrigendum")
                else "Base PDF Warranty Specification"
            )
            flags.append(
                {
                    "title": f"Extended {int(warranty)}-Year Mandatory Onsite OEM Warranty",
                    "severity": "HIGH",
                    "policy_section": "Policy Section 2.1",
                    "policy_quote": "Any bid mandating more than 3 years of onsite OEM warranty (e.g., 5 years) is classified as HIGH risk and must be escalated to the Bid Manager for margin approval.",
                    "tender_citation": cite,
                    "reasoning": f"Tender mandates {warranty} years of onsite OEM warranty, exceeding the 3-year threshold and requiring Bid Manager margin approval.",
                    "requires_escalation": True,
                }
            )
        elif warranty is not None:
            flags.append(
                {
                    "title": f"Standard {int(warranty)}-Year Onsite Warranty",
                    "severity": "LOW",
                    "policy_section": "Policy Section 2.1",
                    "policy_quote": "Standard hardware bids with up to 3 years of onsite warranty are LOW risk.",
                    "tender_citation": "Base PDF Page 5 Additional Specifications & Page 9 ATC Clause 16",
                    "reasoning": f"{int(warranty)}-year onsite warranty is within the standard <=3 year low-risk limit.",
                    "requires_escalation": False,
                }
            )

        epbg = tender.get("epbg_percent") or 0.0
        if epbg > 5.0:
            flags.append(
                {
                    "title": f"Elevated ePBG Requirement ({epbg}%)",
                    "severity": "HIGH",
                    "policy_section": "Policy Section 1.3",
                    "policy_quote": "Performance Bank Guarantees (ePBG) above 5% of contract value are classified as HIGH risk and require Bid Manager escalation.",
                    "tender_citation": "Base PDF Page 2, ePBG Detail",
                    "reasoning": f"ePBG of {epbg}% exceeds the 5% internal cap and requires Bid Manager escalation.",
                    "requires_escalation": True,
                }
            )

        opt_pct = tender.get("option_clause_percent") or 0.0
        opt_src = tender.get("option_clause_source")
        if opt_src == "CORRIGENDUM" and opt_pct > 25:
            flags.append(
                {
                    "title": f"Corrigendum Unpriced Option Clause Expansion ({int(opt_pct)}%)",
                    "severity": "HIGH",
                    "policy_section": "Policy Section 3.1",
                    "policy_quote": "If a Corrigendum introduces an ambiguous commercial obligation or an unpriced Option Clause (>25% quantity variation), flag as HIGH risk and ESCALATE.",
                    "tender_citation": f"Corrigendum {tender.get('corrigendum_id')}, Clause 1 (superseding Base PDF Page 9 ATC Clause 1)",
                    "reasoning": f"Corrigendum supersedes the original 25% option clause to {int(opt_pct)}% without unit price revision, exceeding the 25% Corrigendum escalation threshold.",
                    "requires_escalation": True,
                }
            )
        elif opt_src == "BASE_PDF" and opt_pct > 25:
            flags.append(
                {
                    "title": f"Base Bid Quantity Option Clause ({int(opt_pct)}%)",
                    "severity": "MEDIUM",
                    "policy_section": "Policy Section 3.1",
                    "policy_quote": "Any official Corrigendum or Addendum supersedes the original Bid Document.",
                    "tender_citation": "Base PDF Page 8, Buyer Added ATC Clause 8 (OPTION CLAUSE)",
                    "reasoning": f"Base bid includes a {int(opt_pct)}% quantity option clause (not introduced by a Corrigendum); monitor pricing headroom.",
                    "requires_escalation": False,
                }
            )

        pay_days = tender.get("payment_terms_days", 10)
        flags.append(
            {
                "title": "Payment Terms Assessment",
                "severity": "MEDIUM" if pay_days > 45 else "LOW",
                "policy_section": "Policy Section 3.2",
                "policy_quote": (
                    "Custom payment milestones exceeding 45 days are MEDIUM risk."
                    if pay_days > 45
                    else "Standard GeM 10-day CRAC payment terms are LOW risk."
                ),
                "tender_citation": "Base PDF GeM GTC / CRAC Acceptance Terms",
                "reasoning": (
                    f"Custom payment cycle of {pay_days} days exceeds 45 days."
                    if pay_days > 45
                    else "Standard GeM 10-day CRAC payment terms apply (LOW risk)."
                ),
                "requires_escalation": False,
            }
        )

        has_high = any(f["severity"] == "HIGH" or f["requires_escalation"] for f in flags)
        has_med = any(f["severity"] == "MEDIUM" for f in flags)
        overall = "HIGH" if has_high else ("MEDIUM" if has_med else "LOW")

        return {
            "overall_risk_level": overall,
            "escalation_required": has_high,
            "risk_flags": flags,
            "retrieved_policy_sections": sorted({f["policy_section"] for f in flags}),
            "summary": (
                "Commercial risk audit identified HIGH risk redlines requiring Bid Manager escalation."
                if has_high
                else "Commercial terms comply with internal bid policy within acceptable risk limits."
            ),
        }


class TransientFailureInjectorClient:
    """Wrapper that injects a single transient timeout on the first call to prove resilience."""

    def __init__(self, inner: LLMClient, fail_count: int = 1) -> None:
        self._inner = inner
        self._remaining_failures = fail_count
        self.provider_name = f"{inner.provider_name}+transient_fault_injector"

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[BaseModel],
    ) -> dict[str, Any]:
        if self._remaining_failures > 0:
            self._remaining_failures -= 1
            raise LLMTimeoutError("Simulated transient LLM gateway timeout (HTTP 504).")
        return self._inner.generate_json(system_prompt, user_prompt, response_schema)


def _parse_json_payload(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("LLM output must be a JSON object.")
    return data


def build_llm_client(settings: Settings) -> LLMClient:
    if settings.llm_provider == "gemini":
        return GeminiLLMClient(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            timeout=settings.llm_timeout_seconds,
            thinking_budget=settings.gemini_thinking_budget,
        )
    if settings.llm_provider == "openai":
        return OpenAILLMClient(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            timeout=settings.llm_timeout_seconds,
        )
    if settings.llm_provider == "mock":
        return LocalHeuristicMockLLMClient()
    raise ValueError(
        f"Unsupported LLM_PROVIDER '{settings.llm_provider}'. Choose 'gemini', 'openai', or 'mock'."
    )


def build_embed_fn(
    settings: Settings,
) -> Optional[Callable[[list[str]], list[list[float]]]]:
    """Build a batch embedding callable for Hybrid BM25 + Dense RRF policy retrieval."""
    if not settings.enable_hybrid_rag or settings.llm_provider == "mock":
        return None

    if settings.llm_provider == "gemini":
        if not settings.gemini_api_key:
            return None
        from google import genai

        client = genai.Client(api_key=settings.gemini_api_key)
        model = settings.gemini_embedding_model

        def _embed_gemini(texts: list[str]) -> list[list[float]]:
            response = client.models.embed_content(model=model, contents=texts)
            return [list(emb.values) for emb in response.embeddings]

        return _embed_gemini

    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            return None
        from openai import OpenAI

        client = OpenAI(
            api_key=settings.openai_api_key,
            timeout=settings.llm_timeout_seconds,
        )
        model = settings.openai_embedding_model

        def _embed_openai(texts: list[str]) -> list[list[float]]:
            response = client.embeddings.create(model=model, input=texts)
            return [list(item.embedding) for item in response.data]

        return _embed_openai

    return None
