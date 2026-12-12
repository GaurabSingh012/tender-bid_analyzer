# Multi-Agent GeM Tender Bid / No-Bid Analyzer

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Pydantic v2](https://img.shields.io/badge/Pydantic-v2%20Strict-E92063?logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![SQLite](https://img.shields.io/badge/SQLite-Normalized%20%2B%20Checkpointing-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Pytest](https://img.shields.io/badge/Tests-11%20Passing-2EA44F?logo=pytest&logoColor=white)](#testing--verification)

A FastAPI-backed **Orchestrator–Worker Multi-Agent AI service** that ingests real Indian **GeM (Government e-Marketplace)** tender packets (base PDF + optional Corrigendum), verifies company eligibility **deterministically against normalized SQLite tables (zero LLM calls)**, audits commercial redlines against `internal_bid_policy.md` using **section-aware Okapi BM25 RAG** with mandatory citations, and outputs an auditable **`GO`**, **`NO_GO`**, or **`ESCALATE_TO_BID_MANAGER`** decision with SQLite-backed **Human-in-the-Loop (HITL)** pause/resume.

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

```mermaid
flowchart TD
    Client["Client / Swagger UI (/docs) / CLI"]
    API["FastAPI Service (app/main.py)<br/>POST /tenders/analyze"]

    N0["Node 0: Document Parser<br/>pdfplumber + pypdf fallback<br/>Injects --- PAGE N --- markers"]
    N1["Node 1: Tender & Amendment Extractor<br/>(LLM + Strict Pydantic v2 + Corrigendum Override)<br/>+ Semantic Guardrails (MII Class-I/II & Amendments)"]
    R1["Bounded Validation Retry<br/>Injects exact Pydantic/Semantic error<br/>Hard Cap: max 2 retries"]
    T1["Transport Resilience<br/>Exponential backoff on<br/>Timeout / HTTP 429 / 503"]

    N2["Node 2: Eligibility & Financial Verifier<br/>100% Deterministic Python + SQLite<br/>ZERO LLM CALLS"]
    DB[("SQLite DB<br/>Normalized Company Tables<br/>workflow_runs & execution_traces")]

    G1{"All Hard Gates<br/>Passed?"}
    SC["Short-Circuit NO_GO<br/>(audit_risks marked SKIPPED)"]

    N3["Node 3: Commercial Risk Auditor<br/>(Section-Aware Okapi BM25 RAG + LLM)<br/>Mandatory Policy Section X.Y + Tender Citations"]
    RAG[("Policy Retriever (Okapi BM25)<br/>internal_bid_policy.md<br/>Indexed Policy Sections 1.1 – 3.2")]
    R3["Bounded Citation Retry<br/>Rejects missing/hallucinated sections<br/>Hard Cap: max 2 retries"]

    N4{"HIGH Risk or<br/>Escalation Trigger?"}
    GO["COMPLETED: GO"]
    HITL["PAUSED_FOR_HUMAN_REVIEW<br/>ESCALATE_TO_BID_MANAGER<br/>Checkpointed in SQLite"]
    RESUME["POST /runs/{run_id}/resume<br/>Bid Manager: APPROVE / REJECT"]
    FINAL["COMPLETED: GO / NO_GO<br/>+ human_review trace appended"]

    Client --> API --> N0 --> N1
    N1 -.->|Transient Error| T1 -.-> N1
    N1 -.->|Schema / Semantic Failure| R1 -.->|Attempt <= 3| N1
    N1 --> N2
    N2 <-->|SQL 3-yr AVG Turnover| DB
    N2 --> G1

    G1 -->|No: Turnover / EMD / MII Fail| SC --> DB
    G1 -->|Yes| N3
    RAG <-->|Ranked Clauses + Valid Section IDs| N3
    N3 -.->|Citation / Schema Failure| R3 -.->|Attempt <= 3| N3
    N3 --> N4

    N4 -->|No| GO --> DB
    N4 -->|Yes| HITL --> DB
    DB --> RESUME --> FINAL --> DB
```

---

## HITL Pause / Resume Lifecycle

```mermaid
sequenceDiagram
    autonumber
    actor User as Bid Analyst / Swagger UI
    participant API as FastAPI (/tenders/analyze & /resume)
    participant Orch as BidDecisionOrchestrator
    participant DB as SQLite (workflow_runs & traces)
    actor Manager as Bid Manager

    User->>API: POST /tenders/analyze (Packet 3 PDF + Corrigendum C1)
    API->>Orch: analyze_tender(...)
    Orch->>Orch: parse_documents -> extract_tender -> verify_eligibility (PASS)
    Orch->>Orch: audit_risks (HIGH: Policy Section 2.1 & Policy Section 3.1)
    Orch->>DB: Checkpoint full WorkflowState (status=PAUSED_FOR_HUMAN_REVIEW)
    Orch-->>API: 200 OK (decision=ESCALATE_TO_BID_MANAGER, hitl_required=true)
    API-->>User: Returns run_id + grounded citations

    Note over API,DB: Process can safely restart here — state lives in SQLite, not RAM

    Manager->>API: GET /runs/{run_id}/trace (inspect full audit trail)
    API->>DB: Load workflow_runs + execution_traces
    DB-->>Manager: Step-by-step latency, BM25 scores, amendments, citations

    Manager->>API: POST /runs/{run_id}/resume {"decision": "APPROVE", "reviewer_notes": "..."}
    API->>Orch: resume_run(run_id, APPROVE, notes)
    Orch->>DB: Reload checkpointed state & verify PAUSED status (409 if already resumed)
    Orch->>DB: Append human_review trace + update status=COMPLETED, decision=GO
    Orch-->>Manager: 200 OK (previous=ESCALATE_TO_BID_MANAGER, final=GO)
```

---

## Agent & Boundary Design

All inter-agent handoffs enforce strictly typed **Pydantic v2 models** (`ConfigDict(extra="forbid")`) in `app/models/schemas.py`—no raw text strings or untyped dictionaries are passed between nodes.

| Node / Component | Implementation | LLM Used? | Core Responsibility |
|---|---|---|---|
| **0. Document Parser** (`app/utils/pdf_parser.py`) | `pdfplumber` + `pypdf` fallback | **No** | Extracts full text with `--- PAGE N ---` markers and `--- CORRIGENDUM ---` headers for grounded citations. |
| **1. Tender & Amendment Extractor** (`app/agents/extractor.py`) | `LLMClient` + `ExtractedTenderData` | **Yes** | Extracts commercial/technical terms, applies Corrigendum precedence, records old vs. amended citations, and enforces semantic guardrails. |
| **2. Eligibility & Financial Verifier** (`app/agents/eligibility_verifier.py`) | Pure Python + SQLite | **Strictly NO** | Computes 3-year average turnover via SQL `AVG()`, verifies hard gates (Turnover `1.1`, EMD `1.2`, MII `2.2`) and advisory ePBG warning (`1.3`). Zero LLM imports. |
| **3. Commercial Risk Auditor** (`app/agents/risk_auditor.py`) | Okapi BM25 `PolicyRetriever` + `LLMClient` | **Yes** | Retrieves ranked `internal_bid_policy.md` clauses, flags `LOW`/`MEDIUM`/`HIGH` risks, and enforces exact `Policy Section X.Y` + tender citations. |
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
   - **Validation & Grounding Retry Loop (`app/orchestrator/workflow.py`):** Handles Pydantic `ValidationError`, missing Corrigendum amendments, or invalid policy citations by injecting the exact error message into the next prompt. Hard-capped at **2 retries (3 total attempts)** before cleanly failing the run.
2. **Anti-Hallucination Citation Validation (`app/agents/risk_auditor.py`)**
   - Every `RiskFlag.policy_section` must pass strict regex validation (`^Policy Section \d+\.\d+$`) **and** exist in `PolicyRetriever.valid_section_ids` (rejecting invented clauses like `Policy Section 9.9`).
   - Any `HIGH` severity flag deterministically enforces `escalation_required = True`.
3. **MII Class-I/II Semantic Guardrail (`app/agents/extractor.py`)**
   - Standard GeM tenders pair *"Preference shall be given to Class 1 local supplier"* with *"Only Class-I and Class-II Local suppliers will be eligible to bid"*. A deterministic semantic check catches if an LLM misclassifies this as `CLASS_1_ONLY` and forces an automatic corrective retry.

---

## Verified Results on GeM Starter Packets

Evaluated against **Apex Systems & Solutions Pvt Ltd** (3-year avg turnover = **₹84.0 Lakhs** across FY22–25, MSME Small, Non-Startup, Class-II Local Supplier at 25% local content, Max EMD ₹1,50,000, Max ePBG 5%):

| Packet | Buyer & Bid Number | Deterministic Gates | Risk Audit & Citations | Final Decision |
|---|---|---|---|---|
| **Packet 1** (`packet_1_GEM_2025_B_6950738.pdf`) | ICMR-NIRRH, Mumbai (`GEM/2025/B/6950738`) | Turnover ₹2L vs ₹84L (**PASS**), EMD No (**PASS**), MII None (**PASS**) | 3-yr onsite warranty (`Policy Section 2.1` LOW), standard 10-day CRAC (`Policy Section 3.2` LOW) | **`GO`** |
| **Packet 2** (`packet_2_GEM_2025_B_6985823.pdf`) | IGNOU, New Delhi (`GEM/2025/B/6985823`) | Turnover **₹120L vs ₹84L (FAIL)**; MSE relaxation covers Experience only, not Turnover (`Policy Section 1.1`) | **Short-circuited (`SKIPPED`)** | **`NO_GO`** |
| **Packet 3 + C1** (`packet_3_GEM_2025_B_6826106.pdf` + `packet_3_corrigendum_C1.txt`) | IIT Ropar (`GEM/2025/B/6826106`) | EMD ₹97,860 ≤ ₹1.5L (**PASS**), ePBG 5% ≤ 5% (**PASS**), MII Class-I/II (**PASS** `Policy Section 2.2`) | **2 HIGH risks:** Mandatory 5-yr onsite OEM warranty (`Policy Section 2.1`) + Corrigendum C1 expanding Option Clause 25% → **30% unpriced** (`Policy Section 3.1`) | **`ESCALATE_TO_BID_MANAGER`** *(pauses in SQLite; `/resume` → `GO` / `NO_GO`)* |

---

## API Reference

Interactive Swagger UI is served at **`http://127.0.0.1:8000/docs`**.

| Method | Endpoint | Description | Key Status Codes |
|---|---|---|---|
| `GET` | `/health` | Returns active LLM provider, seeded SQLite company turnover (`84.0L`), and indexed policy sections. | `200` |
| `GET` | `/runs` | Lists recent workflow runs (`run_id`, filenames, status, decision, timestamps). | `200` |
| `POST` | `/tenders/analyze` | Multipart upload (`tender_pdf`, optional `corrigendum_file`, optional `simulate_transient_failure`). Runs pipeline and returns structured findings + citations. | `200`, `400`, `422` |
| `GET` | `/runs/{run_id}/trace` | Full audit trail: every node executed, attempt counts, latencies, tool calls (SQLite, Okapi BM25 RAG, LLM, transient retries), and human review record. | `200`, `404` |
| `POST` | `/runs/{run_id}/resume` | Resumes a `PAUSED_FOR_HUMAN_REVIEW` run with `{"decision": "APPROVE" \| "REJECT", "reviewer_notes": "..."}`. | `200`, `404`, `409`, `422` |

---

## Quickstart & Local Setup

### 1. Clone & Install Dependencies

```bash
git clone <https://github.com/GaurabSingh012/tender-bid_analyzer>
cd gem-tender-analyzer
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` to choose your LLM backend (never commit `.env`):

```env
# Options: "gemini", "openai", or "mock" (zero-key offline demo mode)
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

### 3. Start the FastAPI Server

```bash
uvicorn app.main:app --reload
```

Open **`http://127.0.0.1:8000/docs`** in your browser.

---

## Usage Examples (CLI & cURL)

### Built-in CLI Runner

```bash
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
```

### Sample cURL Commands

```bash
# 1. Health check
curl -s [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health) | jq

# 2. Analyze Packet 3 + Corrigendum C1 with simulated transient timeout recovery
curl -s -X POST [http://127.0.0.1:8000/tenders/analyze](http://127.0.0.1:8000/tenders/analyze) \
  -F "tender_pdf=@data/tenders/packet_3_GEM_2025_B_6826106.pdf" \
  -F "corrigendum_file=@data/tenders/packet_3_corrigendum_C1.txt" \
  -F "simulate_transient_failure=true" | jq

# 3. Inspect full execution trace
curl -s "[http://127.0.0.1:8000/runs/](http://127.0.0.1:8000/runs/)<RUN_ID>/trace" | jq

# 4. Resume paused HITL run (decision must be uppercase APPROVE or REJECT)
curl -s -X POST "[http://127.0.0.1:8000/runs/](http://127.0.0.1:8000/runs/)<RUN_ID>/resume" \
  -H "Content-Type: application/json" \
  -d '{
    "decision": "APPROVE",
    "reviewer_notes": "OEM confirmed 5-year warranty pricing fits target margin."
  }' | jq
```

---

## Testing & Verification

Run the deterministic Pytest suite (zero external API calls; uses `ScriptedMockLLMClient`, in-memory PDFs, and isolated temporary SQLite databases):

```bash
pytest
```

**Test Coverage (11 Tests):**

| Test Suite | Tests Covered |
|---|---|
| `tests/test_database_and_rag.py` | Normalized 7-table SQLite schema & SQL 3-year avg turnover (`84.0L`), strictly LLM-free deterministic verifier (MII Class-I, EMD cap, ePBG soft warning), section-aware Okapi BM25 Policy RAG indexing & ranking. |
| `tests/test_workflow.py` | Happy path (`GO`), deterministic turnover failure short-circuiting (`NO_GO` with skipped Risk Auditor), schema + citation validation retry recovery with feedback injection, retry hard-cap enforcement (max 2 retries / 3 attempts), HITL SQLite checkpoint survival across orchestrator restart (`APPROVE` & `REJECT` + double-resume rejection), transient `LLMTimeoutError` backoff recovery. |
| `tests/test_api.py` | End-to-end FastAPI `TestClient` integration for `/health`, `/tenders/analyze` (including `simulate_transient_failure=true`), `/runs/{run_id}/trace`, and `/runs/{run_id}/resume`. |

---

## Design Trade-offs & Production Scaling Roadmap

| Area | Current Design Choice | Trade-off | Production Scaling Path |
|---|---|---|---|
| **Orchestration** | Pure-Python typed state machine (`BidDecisionOrchestrator`) | Minimal boilerplate, 100% transparent transitions, zero framework lock-in. | Migrate to Temporal / LangGraph only if dynamic branching or parallel multi-tender fan-out is needed. |
| **Policy RAG** | Section-aware Okapi BM25 (`PolicyRetriever`) | Zero vector-DB infra, sub-millisecond latency, 100% deterministic tests, exact `valid_section_ids` allowlist. | Swap `PolicyRetriever.retrieve()` for hybrid BM25 + dense vector embeddings + reranker when policies exceed ~50 pages. |
| **PDF Ingestion** | Whole-document extraction with `--- PAGE N ---` headers | Preserves cross-page clauses (e.g., Page 6 warranty vs. Page 9 ATC) without chunk boundary loss; scanned image PDFs fail cleanly. | Add OCR fallback (Textract/PaddleOCR) or multimodal PDF ingestion, plus map-reduce section extraction for 200+ page EPC tenders. |
| **Execution & Storage** | Synchronous FastAPI endpoints + SQLite | Zero deployment friction and single-file portability; blocks HTTP worker during LLM calls and hits write contention at high concurrency. | Return `202 Accepted` with background workers (Celery/ARQ), migrate state/traces to PostgreSQL (`JSONB`), and add content-hash deduplication caching. |

---

## Project Structure

```text
gem-tender-analyzer/
├── app/
│   ├── agents/
│   │   ├── eligibility_verifier.py   # Agent 2: Deterministic Python + SQLite (ZERO LLM)
│   │   ├── extractor.py              # Agent 1: GeM PDF + Corrigendum Extractor + Guardrails
│   │   └── risk_auditor.py           # Agent 3: Okapi BM25 Policy RAG + Mandatory Citations
│   ├── db/
│   │   └── database.py               # 7-table SQLite schema, seeding, state & trace persistence
│   ├── llm/
│   │   └── client.py                 # LLMClient Protocol (Gemini, OpenAI, Mock, Fault Injector)
│   ├── models/
│   │   └── schemas.py                # Strict Pydantic v2 state, agent & API contracts
│   ├── orchestrator/
│   │   └── workflow.py               # State machine, bounded retries, short-circuit, HITL
│   ├── rag/
│   │   └── policy_retriever.py       # Clause-level Okapi BM25 retriever for internal_bid_policy.md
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
│   ├── conftest.py                   # In-memory PDF builder & ScriptedMockLLMClient
│   ├── test_api.py                   # FastAPI endpoint integration tests
│   ├── test_database_and_rag.py      # SQLite & Okapi BM25 Policy RAG unit tests
│   └── test_workflow.py              # Orchestrator, retry, resilience & HITL tests
├── .env.example
├── .gitignore
├── pyproject.toml
├── README.md
└── requirements.txt
```