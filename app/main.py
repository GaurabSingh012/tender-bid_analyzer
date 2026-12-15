"""FastAPI entrypoint for the Multi-Agent GeM Tender Bid / No-Bid Analyzer."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile

from app.config import Settings, get_settings
from app.db.database import DatabaseManager
from app.llm.client import build_embed_fn, build_llm_client
from app.models.schemas import (
    AnalyzeResponse,
    ResumeRequest,
    ResumeResponse,
    RunTraceResponse,
)
from app.orchestrator.workflow import BidDecisionOrchestrator, WorkflowResumeError
from app.rag.policy_retriever import PolicyRetriever


def create_app(
    settings: Optional[Settings] = None,
    orchestrator_override: Optional[BidDecisionOrchestrator] = None,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if orchestrator_override is not None:
            application.state.orchestrator = orchestrator_override
            application.state.db = orchestrator_override.db
        else:
            db = DatabaseManager(cfg.database_path)
            db.seed_company_profile(cfg.company_profile_path)
            embed_fn = build_embed_fn(cfg)
            retriever = PolicyRetriever(cfg.policy_path, embed_fn=embed_fn)
            llm_client = build_llm_client(cfg)
            application.state.db = db
            application.state.orchestrator = BidDecisionOrchestrator(
                db=db,
                llm_client=llm_client,
                policy_retriever=retriever,
                max_validation_retries=cfg.max_validation_retries,
                max_transient_retries=cfg.max_transient_retries,
                transient_backoff_seconds=cfg.transient_backoff_seconds,
            )
        yield

    app = FastAPI(
        title="Multi-Agent GeM Tender Bid / No-Bid Analyzer",
        description=(
            "Ingests GeM tender PDFs (+ optional Corrigenda), verifies eligibility deterministically "
            "against SQLite, audits commercial risks via policy RAG with mandatory citations, and "
            "supports HITL pause/resume checkpointing."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    def get_orchestrator(request: Request) -> BidDecisionOrchestrator:
        return request.app.state.orchestrator

    @app.get("/health", tags=["System"])
    def health_check(orch: BidDecisionOrchestrator = Depends(get_orchestrator)):
        company = orch.db.get_primary_company_profile()
        return {
            "status": "ok",
            "llm_provider": orch.llm_client.provider_name,
            "rag_retrieval_mode": orch.policy_retriever.retrieval_mode,
            "company_loaded": company.company_name,
            "computed_3yr_avg_turnover_lakhs": company.avg_3yr_turnover_lakhs,
            "indexed_policy_sections": sorted(orch.policy_retriever.valid_section_ids),
        }

    @app.get("/runs", tags=["Observability"])
    def list_runs(
        limit: int = 25,
        orch: BidDecisionOrchestrator = Depends(get_orchestrator),
    ):
        return {"runs": orch.db.list_runs(limit=limit)}

    @app.post("/tenders/analyze", response_model=AnalyzeResponse, tags=["Tender Analysis"])
    async def analyze_tender(
        tender_pdf: UploadFile = File(..., description="Base GeM Tender PDF document"),
        corrigendum_file: Optional[UploadFile] = File(
            default=None,
            description="Optional official Corrigendum file (.txt, .md, or .pdf)",
        ),
        strict_mode: bool = Form(
            default=False,
            description=(
                "Fail-safe mode: when true, any mandatory tender/ATC requirement not covered by "
                "automated eligibility gates forces ESCALATE_TO_BID_MANAGER instead of GO."
            ),
        ),
        simulate_transient_failure: bool = Form(
            default=False,
            description="Optional demo toggle: injects a single transient LLM timeout to demonstrate automatic recovery.",
        ),
        orch: BidDecisionOrchestrator = Depends(get_orchestrator),
    ) -> AnalyzeResponse:
        if not tender_pdf.filename or not tender_pdf.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail="tender_pdf must be a valid .pdf file.",
            )

        pdf_bytes = await tender_pdf.read()
        if not pdf_bytes:
            raise HTTPException(status_code=400, detail="Uploaded tender_pdf is empty.")

        corr_bytes: Optional[bytes] = None
        corr_name: Optional[str] = None
        if corrigendum_file is not None and corrigendum_file.filename:
            corr_bytes = await corrigendum_file.read()
            corr_name = corrigendum_file.filename

        return orch.analyze_tender(
            tender_pdf_bytes=pdf_bytes,
            tender_filename=tender_pdf.filename,
            corrigendum_bytes=corr_bytes,
            corrigendum_filename=corr_name,
            simulate_transient_failure=simulate_transient_failure,
            strict_mode=strict_mode,
        )

    @app.get("/runs/{run_id}/trace", response_model=RunTraceResponse, tags=["Observability"])
    def get_run_trace(
        run_id: str,
        orch: BidDecisionOrchestrator = Depends(get_orchestrator),
    ) -> RunTraceResponse:
        trace = orch.get_run_trace(run_id)
        if trace is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return trace

    @app.post("/runs/{run_id}/resume", response_model=ResumeResponse, tags=["Human-in-the-Loop"])
    def resume_run(
        run_id: str,
        payload: ResumeRequest,
        orch: BidDecisionOrchestrator = Depends(get_orchestrator),
    ) -> ResumeResponse:
        try:
            return orch.resume_run(
                run_id=run_id,
                human_decision=payload.decision,
                reviewer_notes=payload.reviewer_notes,
            )
        except WorkflowResumeError as exc:
            msg = str(exc)
            code = 404 if "not found" in msg.lower() else 409
            raise HTTPException(status_code=code, detail=msg) from exc

    return app


app = create_app()