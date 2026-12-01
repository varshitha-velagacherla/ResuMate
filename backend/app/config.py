"""Backend configuration loaded from backend/.env and environment variables."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from .schemas import SampleJob, SampleJobsCatalog

BACKEND_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BACKEND_DIR / ".env"
JOBS_PATH = BACKEND_DIR / "data" / "jobs.json"

# Provisional cosine rescaling bounds calibrated in Phase 5 against gemini-embedding-2
# on strong, medium, and unrelated fictional resume-job pairs.
PROVISIONAL_COSINE_LOW = 0.75
PROVISIONAL_COSINE_HIGH = 0.92

load_dotenv(dotenv_path=ENV_PATH, override=False)

_PLACEHOLDER_PREFIXES = ("REPLACE_WITH", "YOUR_", "PLACEHOLDER", "CHANGEME")


def is_placeholder_key(value: str | None) -> bool:
    """Return True if an API key is missing, blank, or an obvious placeholder."""
    if not value:
        return True
    cleaned = value.strip()
    if not cleaned:
        return True
    upper = cleaned.upper()
    return any(upper.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


@dataclass(frozen=True)
class Settings:
    """Immutable runtime configuration for the backend service."""

    gemini_api_key: str
    backend_host: str
    backend_port: int
    gemini_text_model: str
    gemini_embedding_model: str
    embedding_dimensions: int
    max_file_size_mb: int
    max_files_per_batch: int
    max_text_chars: int
    max_embedding_tokens: int
    semantic_cosine_low: float = PROVISIONAL_COSINE_LOW
    semantic_cosine_high: float = PROVISIONAL_COSINE_HIGH

    @property
    def api_key_configured(self) -> bool:
        return not is_placeholder_key(self.gemini_api_key)

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024


def load_settings() -> Settings:
    """Load settings from environment (after loading backend/.env)."""
    load_dotenv(dotenv_path=ENV_PATH, override=False)
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        backend_host=os.getenv("BACKEND_HOST", "127.0.0.1").strip() or "127.0.0.1",
        backend_port=int(os.getenv("BACKEND_PORT", "8000")),
        gemini_text_model=os.getenv("GEMINI_TEXT_MODEL", "gemini-3.8-flash").strip(),
        gemini_embedding_model=os.getenv(
            "GEMINI_EMBEDDING_MODEL", "gemini-embedding-2"
        ).strip(),
        embedding_dimensions=int(os.getenv("EMBEDDING_DIMENSIONS", "3072")),
        max_file_size_mb=int(os.getenv("MAX_FILE_SIZE_MB", "5")),
        max_files_per_batch=int(os.getenv("MAX_FILES_PER_BATCH", "10")),
        max_text_chars=int(os.getenv("MAX_TEXT_CHARS", "50000")),
        max_embedding_tokens=int(os.getenv("MAX_EMBEDDING_TOKENS", "8192")),
        semantic_cosine_low=PROVISIONAL_COSINE_LOW,
        semantic_cosine_high=PROVISIONAL_COSINE_HIGH,
    )


def load_sample_jobs(path: Path = JOBS_PATH) -> list[SampleJob]:
    """Load and validate the 10 built-in sample jobs from disk."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    catalog = SampleJobsCatalog.model_validate(raw)
    return catalog.jobs
