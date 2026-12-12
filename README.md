# Multi-Agent GeM Tender Bid / No-Bid Analyzer

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Pydantic v2](https://img.shields.io/badge/Pydantic-v2%20Strict-E92063?logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![SQLite](https://img.shields.io/badge/SQLite-Normalized%20%2B%20Checkpointing-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Pytest](https://img.shields.io/badge/Tests-18%20Passing-2EA44F?logo=pytest&logoColor=white)](#testing--verification)

A FastAPI-backed **Orchestrator–Worker Multi-Agent AI service** that ingests Indian **GeM (Government e-Marketplace)** tender packets (base PDF + optional Corrigendum), verifies bidder eligibility deterministically against a normalized SQLite company profile with zero LLM calls, audits commercial risks against `internal_bid_policy.md` using batched **Hybrid BM25 + Dense RRF** policy retrieval with mandatory verbatim quote grounding, and checkpoints high-risk bids for **Human-in-the-Loop (HITL)** Bid Manager approval.

---

## Table of Contents

- [System Architecture](#system-architecture)
- [HITL Pause / Resume Lifecycle](#hitl-pause--resume-lifecycle)
- [Agent & Boundary Design](#agent--boundary-design)
- [Database Schema (SQLite)](#database-schema-sqlite)
- [Guardrails, Retries & Resilience](#guardrails-retries--resilience)
- [Verified Results on GeM Starter Packets](#verified-results-on-gem-starter-packets)
- [API Reference](#api-reference)
- [Quickstart & Local Setup](#quickstart--local-setup)
- [Usage Examples (CLI & cURL)](#usage-examples-cli--curl)
- [Testing & Verification](#testing--verification)
- [Design Trade-offs & Production Scaling Roadmap](#design-trade-offs--production-scaling-roadmap)
- [Project Structure](#project-structure)

---

## System Architecture

~~~mermaid
flowchart LR
    Client["Client / Swagger UI"] --> API["FastAPI Gateway"]
    API --> Parser["Document Parser"]
    Parser --> Extractor["Extraction & Corrigendum Agent"]
    Extractor --> Eligibility["Deterministic Eligibility Engine"]

    Eligibility -->|"Ineligible"| NoGo["NO_GO (Short-Circuit)"]
    Eligibility -->|"Eligible"| Auditor["Commercial Risk Auditor"]

    Policy[("Policy Store<br/>Hybrid BM25 + RRF")] <--> Auditor
    DB[("SQLite<br/>Profile, Runs & Traces")] <--> Eligibility
    DB <--> Escalate

    Auditor -->|"Low / Medium Risk"| Go["COMPLETED: GO"]
    Auditor -->|"High Risk"| Escalate["PAUSED: ESCALATE_TO_BID_MANAGER"]
    Escalate -->|"Human Review"| Final["COMPLETED: GO / NO_GO"]
~~~

---

## HITL Pause / Resume Lifecycle

~~~mermaid
sequenceDiagram
    autonumber
    participant Analyst as Bid Analyst
    participant API as FastAPI
    participant Orch as Orchestrator
    participant DB as SQLite
    participant Manager as Bid Manager

    Analyst->>API: POST /tenders/analyze (PDF + Corrigendum)
    API->>Orch: Execute pipeline
    Orch->>DB: Checkpoint PAUSED_FOR_HUMAN_REVIEW
    API-->>Analyst: 200 OK (ESCALATE_TO_BID_MANAGER + run_id)

    Manager->>API: GET /runs/{run_id}/trace
    API->>DB: Load execution trace & citations
    API-->>Manager: Audit trail & risk flags

    Manager->>API: POST /runs/{run_id}/resume (APPROVE / REJECT)
    API->>Orch: Reload checkpoint from SQLite
    Orch->>DB: Save final decision + human_review trace
    API-->>Manager: 200 OK (COMPLETED: GO / NO_GO)
~~~

---

## Agent & Boundary Design

All inter-agent handoffs enforce strictly typed **Pydantic v2 models** (`ConfigDict(extra="forbid")`) in `app/models/schemas.py`—no raw text strings or untyped dictionaries are passed between nodes.

| Node / Component | Implementation | LLM Used? | Core Responsibility |
|---|---|---|---|
| **0. Document Parser** (`app/utils/pdf_parser.py`) | `pdfplumber` + `pypdf` fallback | **No** | Extracts full text with `--- PAGE N ---` markers and `--- CORRIGENDUM ---` headers for grounded citations. |
| **1. Tender & Amendment Extractor** (`app/agents/extractor.py`) | `LLMClient` + `ExtractedTenderData` | **Yes** | Extracts commercial/technical terms, applies Corrigendum precedence, records old vs. amended citations, and enforces semantic guardrails with minimal thinking budget. |
| **2. Eligibility & Financial Verifier** (`app/agents/eligibility_verifier.py`) | Pure Python + SQLite | **Strictly NO** | Computes 3-year average turnover via SQL `AVG()`, verifies hard gates (Turnover `1.1`, EMD `1.2`, MII `2.2`) and advisory ePBG warning (`1.3`). Zero LLM imports. |
| **3. Commercial Risk Auditor** (`app/agents/risk_auditor.py`) | Per-Clause Queries + Hybrid `PolicyRetriever` + `LLMClient` | **Yes** | Builds per-clause queries from extracted citations, amendments, active fields, and soft warnings; runs batched Hybrid BM25 + Dense RRF retrieval (`retrieve_multi`); verifies `policy_section` was retrieved and `policy_quote` matches verbatim. |
| **4. Bid Decision Orchestrator** (`app/orchestrator/workflow.py`) | Pure Python State Machine | **No** | Coordinates bounded retries, hard-gate short-circuiting, SQLite HITL checkpointing, resume transitions, and structured trace persistence. |

---

## Database Schema (SQLite)

`app/db/database.py` initializes **7 normalized tables** with foreign keys enabled (`PRAGMA foreign_keys = ON`):

- **Company Capability Profile (seeded idempotently from `data/company_profile.json`):**
  1. `companies` — Registration flags (MSME, DPIIT Startup), MII supplier class, local content %, EMD & ePBG caps.
  2. `company_turnovers` — Financial year turnover & net worth records (`UNIQUE(company_id, fy)`), queried via SQL `AVG()` across the latest 3 FYs.
  3. `company_certifications` — ISO / quality certifications.
  4. `company_oem_authorizations` — Authorized OEM brands (`HP`, `Dell`, `Lenovo`).
  5. `company_past_projects` — Completed government/institutional project history.
- **Orchestration & Observability Persistence:**
  6. `workflow_runs` — Checkpointed Pydantic `WorkflowState` JSON, current node, status, and final decision keyed by `run_id`.
  7. `execution_traces` — Ordered per-node execution records (attempt number, latency in ms, input/output summaries, serialized `tool_calls`, errors, UTC timestamps).

---

## Guardrails, Retries & Resilience

1. **Two Separate Retry Layers**
   - **Transport Resilience (`app/utils/resilience.py`):** Handles transient infrastructure faults (`LLMTimeoutError`, HTTP `429`/`503`, `ConnectionError`) with bounded exponential backoff (`MAX_TRANSIENT_RETRIES=2`). Logged inside `tool_calls` as `TRANSIENT_ERROR_RETRIED`. Live-testable via `simulate_transient_failure=true`.
   - **Validation & Grounding Retry Loop (`app/orchestrator/workflow.py`):** Handles Pydantic `ValidationError`, missing Corrigendum amendments, or invalid/unretrieved policy sections and non-verbatim `policy_quote` strings by injecting the exact error message into the next prompt. Hard-capped at **2 retries (3 total attempts)** before cleanly failing the run.
2. **Anti-Hallucination Citation & Quote Grounding (`app/agents/risk_auditor.py`)**
   - Every `RiskFlag.policy_section` must pass strict regex validation (`^Policy Section \d+\.\d+$`), exist in `PolicyRetriever.valid_section_ids`, **and** appear in the clauses actually retrieved for that run.
   - Every `RiskFlag.policy_quote` (`min_length=8`) must match verbatim inside that exact policy clause, and any `HIGH` severity flag or `requires_escalation=True` deterministically enforces `escalation_required = True` and `overall_risk_level = "HIGH"`.
3. **Strict Precondition & MII Guardrails (`app/agents/risk_auditor.py` & `app/agents/extractor.py`)**
   - Risk auditing requires all preconditions of a retrieved policy clause (such as Corrigendum origin or unpriced status) to hold before marking a flag `HIGH`.
   - Standard GeM tenders pairing *"Preference shall be given to Class 1 local supplier"* with *"Only Class-I and Class-II Local suppliers will be eligible to bid"* are guarded against false `CLASS_1_ONLY` classification.

---

## Verified Results on GeM Starter Packets

Evaluated against **Apex Systems & Solutions Pvt Ltd** (3-year avg turnover = **₹84.0 Lakhs** across FY22–25, MSME Small, Non-Startup, Class-II Local Supplier at 25% local content, Max EMD ₹1,50,000, Max ePBG 5%):

| Packet | Buyer & Bid Number | Deterministic Gates | Risk Audit & Citations | Final Decision |
|---|---|---|---|---|
| **Packet 1** (`packet_1_GEM_2025_B_6950738.pdf`) | ICMR (`GEM/2025/B/6950738`) | Turnover ₹2L vs ₹84L (**PASS**), EMD No (**PASS**), MII None (**PASS**) | 3-yr onsite warranty (`Policy Section 2.1` LOW), standard 10-day CRAC (`Policy Section 3.2` LOW); 50% base-PDF option clause does not trigger Corrigendum `HIGH` rule | **`GO`** |
| **Packet 2** (`packet_2_GEM_2025_B_6985823.pdf`) | IGNOU (`GEM/2025/B/6985823`) | Turnover **₹120L vs ₹84L (FAIL)**; MSE relaxation covers Experience only, not Turnover (`Policy Section 1.1`) | **Short-circuited (`SKIPPED`)** | **`NO_GO`** |
| **Packet 3 + C1** (`packet_3_GEM_2025_B_6826106.pdf` + `packet_3_corrigendum_C1.txt`) | IIT Ropar (`GEM/2025/B/6826106`) | EMD ₹97,860 ≤ ₹1.5L (**PASS**), ePBG 5% ≤ 5% (**PASS**), MII Class-I/II (**PASS** `Policy Section 2.2`) | **2 HIGH risks with verbatim quotes:** Mandatory 5-yr onsite OEM warranty (`Policy Section 2.1`) + Corrigendum C1 expanding Option Clause 25% → **30% unpriced** (`Policy Section 3.1`) | **`ESCALATE_TO_BID_MANAGER`** *(pauses in SQLite; `/resume` → `GO` / `NO_GO`)* |

---

## API Reference

Interactive Swagger UI is served at **`http://127.0.0.1:8000/docs`**.

| Method | Endpoint | Description | Key Status Codes |
|---|---|---|---|
| `GET` | `/health` | Returns active LLM provider, `rag_retrieval_mode` (`hybrid_bm25_rrf` or `bm25`), seeded SQLite company turnover (`84.0L`), and indexed policy sections. | `200` |
| `GET` | `/runs` | Lists recent workflow runs (`run_id`, filenames, status, decision, timestamps). | `200` |
| `POST` | `/tenders/analyze` | Multipart upload (`tender_pdf`, optional `corrigendum_file`, optional `simulate_transient_failure`). Runs pipeline and returns structured findings + citations. | `200`, `400`, `422` |
| `GET` | `/runs/{run_id}/trace` | Full audit trail: every node executed, attempt counts, latencies, tool calls (SQLite, Hybrid RAG, LLM, transient retries), and human review record. | `200`, `404` |
| `POST` | `/runs/{run_id}/resume` | Resumes a `PAUSED_FOR_HUMAN_REVIEW` run with `{"decision": "APPROVE" \| "REJECT", "reviewer_notes": "..."}`. | `200`, `404`, `409`, `422` |

---

## Quickstart & Local Setup

### 1. Clone & Install Dependencies

~~~bash
git clone https://github.com/GaurabSingh012/tender-bid_analyzer
cd gem-tender-analyzer
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
~~~

### 2. Configure Environment Variables

~~~bash
cp .env.example .env
~~~

Edit `.env` to choose your LLM backend and embedding/RAG options (never commit `.env`):

~~~env
# Options: "gemini", "openai", or "mock" (zero-key offline demo mode)
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
ENABLE_HYBRID_RAG=true
~~~

### 3. Start the FastAPI Server

~~~bash
uvicorn app.main:app --reload
~~~

Open **`http://127.0.0.1:8000/docs`** in your browser.

---

## Usage Examples (CLI & cURL)

### Built-in CLI Runner

~~~bash
# Packet 1 -> GO
python scripts/demo_cli.py --pdf data/tenders/packet_1_GEM_2025_B_6950738.pdf

# Packet 2 -> NO_GO (deterministic turnover gate short-circuit)
python scripts/demo_cli.py --pdf data/tenders/packet_2_GEM_2025_B_6985823.pdf

# Packet 3 + Corrigendum C1 -> transient timeout recovery + HITL pause -> APPROVE -> GO
python scripts/demo_cli.py \
  --pdf data/tenders/packet_3_GEM_2025_B_6826106.pdf \
  --corrigendum data/tenders/packet_3_corrigendum_C1.txt \
  --simulate-timeout \
  --auto-resume APPROVE
~~~

### Sample cURL Commands

~~~bash
# 1. Health check
curl -s http://127.0.0.1:8000/health | jq

# 2. Analyze Packet 3 + Corrigendum C1 with simulated transient timeout recovery
curl -s -X POST http://127.0.0.1:8000/tenders/analyze \
  -F "tender_pdf=@data/tenders/packet_3_GEM_2025_B_6826106.pdf" \
  -F "corrigendum_file=@data/tenders/packet_3_corrigendum_C1.txt" \
  -F "simulate_transient_failure=true" | jq

# 3. Inspect full execution trace
curl -s "http://127.0.0.1:8000/runs/<RUN_ID>/trace" | jq

# 4. Resume paused HITL run (decision must be uppercase APPROVE or REJECT)
curl -s -X POST "http://127.0.0.1:8000/runs/<RUN_ID>/resume" \
  -H "Content-Type: application/json" \
  -d '{
    "decision": "APPROVE",
    "reviewer_notes": "OEM confirmed 5-year warranty pricing fits target margin."
  }' | jq
~~~

---

## Testing & Verification

Run the deterministic Pytest suite (zero external API calls; uses mock LLM clients, in-memory PDFs, and isolated temporary SQLite databases):

~~~bash
pytest
~~~

**Test Coverage (18 Tests):**

| Test Suite | Tests Covered |
|---|---|
| `tests/test_database_and_rag.py` | Normalized 7-table SQLite schema & SQL 3-year avg turnover (`84.0L`), strictly LLM-free deterministic verifier (MII Class-I, EMD cap, ePBG soft warning), section-aware Okapi BM25 Policy RAG indexing & ranking. |
| `tests/test_risk_auditor_rag.py` | Dynamic new policy clauses with zero code changes, hybrid RRF synonym matching, verbatim `policy_quote` grounding validation, unretrieved-section rejection, single-batch embedding calls, and BM25 fallback on embedding errors. |
| `tests/test_workflow.py` | Happy path (`GO`), deterministic turnover failure short-circuiting (`NO_GO` with skipped Risk Auditor), schema + citation validation retry recovery with feedback injection, retry hard-cap enforcement (max 2 retries / 3 attempts), HITL SQLite checkpoint survival across orchestrator restart (`APPROVE` & `REJECT` + double-resume rejection), transient `LLMTimeoutError` backoff recovery. |
| `tests/test_api.py` | End-to-end FastAPI `TestClient` integration for `/health`, `/tenders/analyze` (including `simulate_transient_failure=true`), `/runs/{run_id}/trace`, and `/runs/{run_id}/resume`. |

---

## Design Trade-offs & Production Scaling Roadmap

| Area | Current Design Choice | Trade-off | Production Scaling Path |
|---|---|---|---|
| **Orchestration** | Pure-Python typed state machine (`BidDecisionOrchestrator`) | Minimal boilerplate, 100% transparent transitions, zero framework lock-in. | Migrate to Temporal / LangGraph only if dynamic branching or parallel multi-tender fan-out is needed. |
| **Policy RAG** | Batched Hybrid Okapi BM25 + Dense Cosine RRF (`PolicyRetriever.retrieve_multi`) with BM25 fallback | Captures exact acronyms/numbers and semantic paraphrases with zero external vector-DB infra and offline fallback. | Move clause embeddings and index storage to pgvector / Qdrant with cross-encoder reranking for large policy corpora. |
| **PDF Ingestion** | Whole-document extraction with `--- PAGE N ---` headers | Preserves cross-page clauses (e.g., Page 6 warranty vs. Page 9 ATC) without chunk boundary loss; scanned image PDFs fail cleanly. | Add OCR fallback (Textract/PaddleOCR) or multimodal PDF ingestion, plus map-reduce section extraction for 200+ page EPC tenders. |
| **Execution & Storage** | Synchronous FastAPI endpoints + SQLite | Zero deployment friction and single-file portability; blocks HTTP worker during LLM calls and hits write contention at high concurrency. | Return `202 Accepted` with background workers (Celery/ARQ), migrate state/traces to PostgreSQL (`JSONB`), and add content-hash deduplication caching. |

---

## Project Structure

~~~text
gem-tender-analyzer/
├── app/
│   ├── agents/
│   │   ├── eligibility_verifier.py   # Agent 2: Deterministic Python + SQLite (ZERO LLM)
│   │   ├── extractor.py              # Agent 1: GeM PDF + Corrigendum Extractor + Guardrails
│   │   └── risk_auditor.py           # Agent 3: Per-Clause Queries + Hybrid RAG + Quote Grounding
│   ├── db/
│   │   └── database.py               # 7-table SQLite schema, seeding, state & trace persistence
│   ├── llm/
│   │   └── client.py                 # LLMClient Protocol, Embeddings & Thinking Budget Config
│   ├── models/
│   │   └── schemas.py                # Strict Pydantic v2 state, agent & API contracts
│   ├── orchestrator/
│   │   └── workflow.py               # State machine, bounded retries, short-circuit, HITL
│   ├── rag/
│   │   └── policy_retriever.py       # Clause-level Okapi BM25 + Hybrid RRF policy retriever
│   ├── utils/
│   │   ├── pdf_parser.py             # pdfplumber + pypdf page-annotated parser
│   │   └── resilience.py             # Exponential backoff for transient LLM/network faults
│   ├── config.py                     # Environment configuration loader
│   └── main.py                       # FastAPI app, lifespan seeding & endpoints
├── data/
│   ├── tenders/                      # GeM starter tender PDFs + Corrigendum C1
│   ├── company_profile.json          # Mock company capability profile
│   └── internal_bid_policy.md        # Internal bid policy rules (v2.1)
├── scripts/
│   └── demo_cli.py                   # End-to-end CLI demo client
├── tests/
│   ├── conftest.py                   # In-memory PDF builder & mock LLM clients
│   ├── test_api.py                   # FastAPI endpoint integration tests
│   ├── test_database_and_rag.py      # SQLite & Okapi BM25 Policy RAG unit tests
│   ├── test_risk_auditor_rag.py      # Hybrid RRF, quote grounding & fallback tests
│   └── test_workflow.py              # Orchestrator, retry, resilience & HITL tests
├── .env.example
├── .gitignore
├── pyproject.toml
├── README.md
└── requirements.txt
~~~
