"""Normalized SQLite persistence layer for Company Profile, Run Checkpoints, and Traces."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

from app.models.schemas import NodeExecutionTrace, WorkflowState


@dataclass(frozen=True)
class CompanyProfileDBRecord:
    company_id: int
    company_name: str
    incorporation_year: int
    msme_registered: bool
    msme_category: str
    startup_dpiit_recognized: bool
    local_supplier_class: str
    local_content_percent: float
    max_emd_capacity_inr: float
    max_epbg_percent: float
    avg_3yr_turnover_lakhs: float
    turnover_years: list[str]
    all_net_worth_positive: bool
    certifications: list[str]
    oem_authorizations: list[str]
    past_projects: list[dict[str, Any]]


class DatabaseManager:
    """Manages SQLite connections, normalized schema creation, seeding, and run checkpointing."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS companies (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    company_name TEXT NOT NULL UNIQUE,
                    incorporation_year INTEGER NOT NULL,
                    msme_registered INTEGER NOT NULL,
                    msme_category TEXT NOT NULL,
                    startup_dpiit_recognized INTEGER NOT NULL,
                    local_supplier_class TEXT NOT NULL,
                    local_content_percent REAL NOT NULL,
                    max_emd_capacity_inr REAL NOT NULL,
                    max_epbg_percent REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS company_turnovers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    company_id INTEGER NOT NULL,
                    fy TEXT NOT NULL,
                    turnover_inr_lakhs REAL NOT NULL,
                    net_worth_positive INTEGER NOT NULL,
                    UNIQUE(company_id, fy),
                    FOREIGN KEY (company_id) REFERENCES companies(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS company_certifications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    company_id INTEGER NOT NULL,
                    certification TEXT NOT NULL,
                    UNIQUE(company_id, certification),
                    FOREIGN KEY (company_id) REFERENCES companies(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS company_oem_authorizations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    company_id INTEGER NOT NULL,
                    oem_name TEXT NOT NULL,
                    UNIQUE(company_id, oem_name),
                    FOREIGN KEY (company_id) REFERENCES companies(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS company_past_projects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    company_id INTEGER NOT NULL,
                    client TEXT NOT NULL,
                    category TEXT NOT NULL,
                    value_inr_lakhs REAL NOT NULL,
                    year INTEGER NOT NULL,
                    UNIQUE(company_id, client, category, year),
                    FOREIGN KEY (company_id) REFERENCES companies(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS workflow_runs (
                    run_id TEXT PRIMARY KEY,
                    tender_filename TEXT NOT NULL,
                    corrigendum_filename TEXT,
                    status TEXT NOT NULL,
                    decision TEXT,
                    current_node TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS execution_traces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    step_index INTEGER NOT NULL,
                    node_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    input_summary_json TEXT NOT NULL,
                    output_summary_json TEXT NOT NULL,
                    tool_calls_json TEXT NOT NULL,
                    error_message TEXT,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES workflow_runs(run_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_traces_run_step
                    ON execution_traces(run_id, step_index);
                """
            )

    def seed_company_profile(self, profile_path: Path | str) -> int:
        """Idempotently load company_profile.json into normalized SQLite tables."""
        raw = json.loads(Path(profile_path).read_text(encoding="utf-8"))
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO companies (
                    company_name, incorporation_year, msme_registered, msme_category,
                    startup_dpiit_recognized, local_supplier_class, local_content_percent,
                    max_emd_capacity_inr, max_epbg_percent
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(company_name) DO UPDATE SET
                    incorporation_year = excluded.incorporation_year,
                    msme_registered = excluded.msme_registered,
                    msme_category = excluded.msme_category,
                    startup_dpiit_recognized = excluded.startup_dpiit_recognized,
                    local_supplier_class = excluded.local_supplier_class,
                    local_content_percent = excluded.local_content_percent,
                    max_emd_capacity_inr = excluded.max_emd_capacity_inr,
                    max_epbg_percent = excluded.max_epbg_percent
                """,
                (
                    raw["company_name"],
                    int(raw["incorporation_year"]),
                    int(bool(raw["msme_registered"])),
                    raw["msme_category"],
                    int(bool(raw["startup_dpiit_recognized"])),
                    raw["local_supplier_class"],
                    float(raw["local_content_percent"]),
                    float(raw["max_emd_capacity_inr"]),
                    float(raw["max_epbg_percent"]),
                ),
            )
            row = conn.execute(
                "SELECT id FROM companies WHERE company_name = ?",
                (raw["company_name"],),
            ).fetchone()
            company_id = int(row["id"])

            # Refresh child rows cleanly so updates remain consistent
            conn.execute("DELETE FROM company_turnovers WHERE company_id = ?", (company_id,))
            for item in raw.get("annual_turnover_lakhs", []):
                conn.execute(
                    """
                    INSERT INTO company_turnovers (company_id, fy, turnover_inr_lakhs, net_worth_positive)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        company_id,
                        item["fy"],
                        float(item["turnover_inr_lakhs"]),
                        int(bool(item["net_worth_positive"])),
                    ),
                )

            conn.execute("DELETE FROM company_certifications WHERE company_id = ?", (company_id,))
            for cert in raw.get("certifications", []):
                conn.execute(
                    "INSERT INTO company_certifications (company_id, certification) VALUES (?, ?)",
                    (company_id, cert),
                )

            conn.execute("DELETE FROM company_oem_authorizations WHERE company_id = ?", (company_id,))
            for oem in raw.get("oem_authorizations", []):
                conn.execute(
                    "INSERT INTO company_oem_authorizations (company_id, oem_name) VALUES (?, ?)",
                    (company_id, oem),
                )

            conn.execute("DELETE FROM company_past_projects WHERE company_id = ?", (company_id,))
            for proj in raw.get("past_projects", []):
                conn.execute(
                    """
                    INSERT INTO company_past_projects (company_id, client, category, value_inr_lakhs, year)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        company_id,
                        proj["client"],
                        proj["category"],
                        float(proj["value_inr_lakhs"]),
                        int(proj["year"]),
                    ),
                )

            return company_id

    def get_primary_company_profile(self) -> CompanyProfileDBRecord:
        """Deterministically query normalized company tables and compute 3-year average turnover via SQL."""
        with self.connect() as conn:
            company = conn.execute(
                "SELECT * FROM companies ORDER BY id ASC LIMIT 1"
            ).fetchone()
            if company is None:
                raise RuntimeError("No company profile seeded in SQLite database.")
            company_id = int(company["id"])

            # Compute 3-year average directly from the latest 3 financial years in SQLite
            turnover_rows = conn.execute(
                """
                SELECT fy, turnover_inr_lakhs, net_worth_positive
                FROM company_turnovers
                WHERE company_id = ?
                ORDER BY fy DESC
                LIMIT 3
                """,
                (company_id,),
            ).fetchall()

            avg_row = conn.execute(
                """
                SELECT AVG(turnover_inr_lakhs) AS avg_turnover
                FROM (
                    SELECT turnover_inr_lakhs
                    FROM company_turnovers
                    WHERE company_id = ?
                    ORDER BY fy DESC
                    LIMIT 3
                )
                """,
                (company_id,),
            ).fetchone()

            avg_turnover = round(float(avg_row["avg_turnover"] or 0.0), 4)
            turnover_years = [r["fy"] for r in reversed(turnover_rows)]
            all_nw_pos = all(bool(r["net_worth_positive"]) for r in turnover_rows)

            certs = [
                r["certification"]
                for r in conn.execute(
                    "SELECT certification FROM company_certifications WHERE company_id = ? ORDER BY id",
                    (company_id,),
                ).fetchall()
            ]
            oems = [
                r["oem_name"]
                for r in conn.execute(
                    "SELECT oem_name FROM company_oem_authorizations WHERE company_id = ? ORDER BY id",
                    (company_id,),
                ).fetchall()
            ]
            projects = [
                dict(r)
                for r in conn.execute(
                    "SELECT client, category, value_inr_lakhs, year FROM company_past_projects WHERE company_id = ? ORDER BY year DESC",
                    (company_id,),
                ).fetchall()
            ]

            return CompanyProfileDBRecord(
                company_id=company_id,
                company_name=company["company_name"],
                incorporation_year=int(company["incorporation_year"]),
                msme_registered=bool(company["msme_registered"]),
                msme_category=company["msme_category"],
                startup_dpiit_recognized=bool(company["startup_dpiit_recognized"]),
                local_supplier_class=company["local_supplier_class"],
                local_content_percent=float(company["local_content_percent"]),
                max_emd_capacity_inr=float(company["max_emd_capacity_inr"]),
                max_epbg_percent=float(company["max_epbg_percent"]),
                avg_3yr_turnover_lakhs=avg_turnover,
                turnover_years=turnover_years,
                all_net_worth_positive=all_nw_pos,
                certifications=certs,
                oem_authorizations=oems,
                past_projects=projects,
            )

    # ------------------------------------------------------------------
    # Workflow State Checkpointing & Trace Persistence
    # ------------------------------------------------------------------

    def save_run_state(self, state: WorkflowState) -> None:
        payload = state.model_dump_json()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO workflow_runs (
                    run_id, tender_filename, corrigendum_filename, status,
                    decision, current_node, state_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    status = excluded.status,
                    decision = excluded.decision,
                    current_node = excluded.current_node,
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at
                """,
                (
                    state.run_id,
                    state.tender_filename,
                    state.corrigendum_filename,
                    state.status.value,
                    state.decision.value if state.decision else None,
                    state.current_node,
                    payload,
                    state.created_at,
                    state.updated_at,
                ),
            )

    def load_run_state(self, run_id: str) -> Optional[WorkflowState]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT state_json FROM workflow_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            return WorkflowState.model_validate_json(row["state_json"])

    def list_runs(self, limit: int = 25) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, tender_filename, corrigendum_filename, status, decision,
                       current_node, created_at, updated_at
                FROM workflow_runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def append_trace(self, run_id: str, trace: NodeExecutionTrace) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO execution_traces (
                    run_id, step_index, node_name, status, attempt, latency_ms,
                    input_summary_json, output_summary_json, tool_calls_json,
                    error_message, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    trace.step_index,
                    trace.node_name,
                    trace.status,
                    trace.attempt,
                    trace.latency_ms,
                    json.dumps(trace.input_summary),
                    json.dumps(trace.output_summary),
                    json.dumps([tc.model_dump() for tc in trace.tool_calls]),
                    trace.error_message,
                    trace.timestamp,
                ),
            )

    def get_traces(self, run_id: str) -> list[NodeExecutionTrace]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT step_index, node_name, status, attempt, latency_ms,
                       input_summary_json, output_summary_json, tool_calls_json,
                       error_message, timestamp
                FROM execution_traces
                WHERE run_id = ?
                ORDER BY step_index ASC, id ASC
                """,
                (run_id,),
            ).fetchall()
            return [
                NodeExecutionTrace.model_validate(
                    {
                        "step_index": r["step_index"],
                        "node_name": r["node_name"],
                        "status": r["status"],
                        "attempt": r["attempt"],
                        "latency_ms": r["latency_ms"],
                        "input_summary": json.loads(r["input_summary_json"]),
                        "output_summary": json.loads(r["output_summary_json"]),
                        "tool_calls": json.loads(r["tool_calls_json"]),
                        "error_message": r["error_message"],
                        "timestamp": r["timestamp"],
                    }
                )
                for r in rows
            ]
