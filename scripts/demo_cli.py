#!/usr/bin/env python3
"""Simple CLI runner to demonstrate GeM tender analysis, trace inspection, and HITL resume."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx


def main() -> int:
    parser = argparse.ArgumentParser(description="CLI demo for Multi-Agent Tender Bid/No-Bid Analyzer")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="FastAPI server base URL")
    parser.add_argument("--pdf", required=True, type=Path, help="Path to GeM tender PDF")
    parser.add_argument("--corrigendum", type=Path, default=None, help="Optional Corrigendum file")
    parser.add_argument(
        "--simulate-timeout",
        action="store_true",
        help="Inject one transient timeout to demonstrate resilience",
    )
    parser.add_argument(
        "--auto-resume",
        choices=["APPROVE", "REJECT"],
        default=None,
        help="Automatically resume if status is PAUSED_FOR_HUMAN_REVIEW",
    )
    parser.add_argument(
        "--notes",
        default="Reviewed warranty margin and option clause exposure with sales director.",
        help="Reviewer notes when resuming",
    )
    args = parser.parse_args()

    if not args.pdf.exists():
        print(f"Error: PDF not found at {args.pdf}", file=sys.stderr)
        return 1

    with httpx.Client(timeout=120.0) as client:
        files = {"tender_pdf": (args.pdf.name, args.pdf.read_bytes(), "application/pdf")}
        if args.corrigendum:
            if not args.corrigendum.exists():
                print(f"Error: Corrigendum not found at {args.corrigendum}", file=sys.stderr)
                return 1
            files["corrigendum_file"] = (
                args.corrigendum.name,
                args.corrigendum.read_bytes(),
                "text/plain",
            )

        data = {"simulate_transient_failure": str(args.simulate_timeout).lower()}
        print(f"\n>>> POST {args.base_url}/tenders/analyze ({args.pdf.name})")
        resp = client.post(f"{args.base_url}/tenders/analyze", files=files, data=data)
        resp.raise_for_status()
        result = resp.json()

        run_id = result["run_id"]
        print(f"Run ID   : {run_id}")
        print(f"Status   : {result['status']}")
        print(f"Decision : {result['decision']}")
        print(f"Rationale: {result['decision_rationale']}")

        if result.get("hitl_required") and args.auto_resume:
            print(f"\n>>> POST {args.base_url}/runs/{run_id}/resume ({args.auto_resume})")
            r_resp = client.post(
                f"{args.base_url}/runs/{run_id}/resume",
                json={"decision": args.auto_resume, "reviewer_notes": args.notes},
            )
            r_resp.raise_for_status()
            print(json.dumps(r_resp.json(), indent=2))

        print(f"\n>>> GET {args.base_url}/runs/{run_id}/trace")
        t_resp = client.get(f"{args.base_url}/runs/{run_id}/trace")
        t_resp.raise_for_status()
        trace = t_resp.json()
        print(f"Total Latency: {trace['total_latency_ms']} ms | Retries: {trace['total_retries']}")
        for step in trace["traces"]:
            print(
                f"  [{step['step_index']}] {step['node_name']} "
                f"(attempt={step['attempt']}, status={step['status']}, {step['latency_ms']} ms)"
            )
            for tc in step.get("tool_calls", []):
                print(f"       -> tool: {tc['tool_name']} [{tc['status']}] {tc['output_summary']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
