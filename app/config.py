"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "gemini").lower()
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    gemini_embedding_model: str = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    gemini_thinking_budget: int = int(os.getenv("GEMINI_THINKING_BUDGET", "1024"))
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    openai_embedding_model: str = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    enable_hybrid_rag: bool = _env_bool("ENABLE_HYBRID_RAG", True)
    database_path: Path = Path(
        os.getenv("DATABASE_PATH", str(PROJECT_ROOT / "tender_analyzer.db"))
    )
    company_profile_path: Path = Path(
        os.getenv(
            "COMPANY_PROFILE_PATH",
            str(PROJECT_ROOT / "data" / "company_profile.json"),
        )
    )
    policy_path: Path = Path(
        os.getenv(
            "POLICY_PATH",
            str(PROJECT_ROOT / "data" / "internal_bid_policy.md"),
        )
    )
    max_validation_retries: int = int(os.getenv("MAX_VALIDATION_RETRIES", "2"))
    max_transient_retries: int = int(os.getenv("MAX_TRANSIENT_RETRIES", "2"))
    transient_backoff_seconds: float = float(
        os.getenv("TRANSIENT_BACKOFF_SECONDS", "0.25")
    )
    llm_timeout_seconds: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "45.0"))


def get_settings() -> Settings:
    """Create a Settings snapshot from current environment variables."""
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "gemini").lower(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        gemini_embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"),
        gemini_thinking_budget=int(os.getenv("GEMINI_THINKING_BUDGET", "1024")),
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        openai_embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        enable_hybrid_rag=_env_bool("ENABLE_HYBRID_RAG", True),
        database_path=Path(
            os.getenv("DATABASE_PATH", str(PROJECT_ROOT / "tender_analyzer.db"))
        ),
        company_profile_path=Path(
            os.getenv(
                "COMPANY_PROFILE_PATH",
                str(PROJECT_ROOT / "data" / "company_profile.json"),
            )
        ),
        policy_path=Path(
            os.getenv(
                "POLICY_PATH",
                str(PROJECT_ROOT / "data" / "internal_bid_policy.md"),
            )
        ),
        max_validation_retries=int(os.getenv("MAX_VALIDATION_RETRIES", "2")),
        max_transient_retries=int(os.getenv("MAX_TRANSIENT_RETRIES", "2")),
        transient_backoff_seconds=float(
            os.getenv("TRANSIENT_BACKOFF_SECONDS", "0.25")
        ),
        llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "45.0")),
    )