"""Transient failure exceptions and bounded exponential-backoff retry utilities."""

from __future__ import annotations

import time
from typing import Callable, TypeVar

from app.models.schemas import ToolCallTrace

T = TypeVar("T")


class TransientToolError(Exception):
    """Raised on recoverable transient failures (network timeouts, 429s, 503s)."""


class LLMTimeoutError(TransientToolError):
    """Simulated or real LLM API timeout."""


def execute_with_transient_retry(
    tool_name: str,
    fn: Callable[[], T],
    inputs_summary: dict,
    max_retries: int = 2,
    base_backoff_seconds: float = 0.2,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[T, list[ToolCallTrace]]:
    """Run a tool/LLM callable with bounded exponential backoff on transient failures.

    Returns both the successful result and structured ToolCallTrace entries documenting
    any recovered transient error attempts for observability.
    """
    traces: list[ToolCallTrace] = []
    total_attempts = max_retries + 1

    for attempt in range(1, total_attempts + 1):
        start = time.perf_counter()
        try:
            result = fn()
            elapsed = round((time.perf_counter() - start) * 1000.0, 2)
            traces.append(
                ToolCallTrace(
                    tool_name=tool_name,
                    inputs={**inputs_summary, "transport_attempt": attempt},
                    output_summary="Call succeeded",
                    latency_ms=elapsed,
                    status="SUCCESS",
                )
            )
            return result, traces
        except (TransientToolError, TimeoutError, ConnectionError) as exc:
            elapsed = round((time.perf_counter() - start) * 1000.0, 2)
            will_retry = attempt < total_attempts
            traces.append(
                ToolCallTrace(
                    tool_name=tool_name,
                    inputs={**inputs_summary, "transport_attempt": attempt},
                    output_summary=(
                        f"Transient error encountered; retrying with backoff (attempt {attempt}/{total_attempts})"
                        if will_retry
                        else f"Transient retries exhausted ({total_attempts} attempts)"
                    ),
                    latency_ms=elapsed,
                    status="TRANSIENT_ERROR_RETRIED" if will_retry else "FAILED",
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            if not will_retry:
                raise
            delay = base_backoff_seconds * (2 ** (attempt - 1))
            if delay > 0:
                sleep_fn(delay)

    raise RuntimeError("Unreachable retry state")
