"""MOCKED unit tests for Gemini extraction, retries, and error mapping (Phase 4)."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
from google.genai import errors as genai_errors

from app.config import Settings
from app.gemini_client import GeminiClient
from app.schemas import AppError, ExtractedJobProfile, ExtractedSkill, ResumeProfile


def _make_settings(api_key: str = "TEST_DUMMY_API_KEY_FOR_MOCKED_TESTS") -> Settings:
    return Settings(
        gemini_api_key=api_key,
        backend_host="127.0.0.1",
        backend_port=8000,
        gemini_text_model="gemini-3.8-flash",
        gemini_embedding_model="gemini-embedding-2",
        embedding_dimensions=3072,
        max_file_size_mb=5,
        max_files_per_batch=10,
        max_text_chars=50000,
        max_embedding_tokens=8192,
    )


class _StubModels:
    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)
        self.calls = 0

    def generate_content(self, **_kwargs):
        self.calls += 1
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _stub_client(outcomes: list[object]) -> tuple[SimpleNamespace, _StubModels]:
    models = _StubModels(outcomes)
    return SimpleNamespace(models=models), models


def test_mocked_extract_resume_profile_parsed() -> None:
    expected = ResumeProfile(
        role_title="Backend Software Engineer",
        experience_level="Mid-Level",
        summary="Built Python microservices and PostgreSQL databases for 3 years.",
        skills=[
            ExtractedSkill(
                name="Python",
                supporting_quote="Built Python microservices with FastAPI.",
                quote_supports_skill=True,
                verification_reason="Explicitly states building services in Python.",
            )
        ],
    )
    client, models = _stub_client([SimpleNamespace(parsed=expected, text=None)])
    svc = GeminiClient(settings=_make_settings(), client=client, sleep_fn=lambda _s: None)
    profile = svc.extract_resume_profile("Built Python microservices with FastAPI.")
    assert profile == expected
    assert models.calls == 1


def test_mocked_extract_job_profile_from_json_text() -> None:
    expected = ExtractedJobProfile(
        title="Product Data Analyst",
        experience_level="Entry-Level",
        required_skills=["SQL", "Python", "A/B Testing", "Data Visualization"],
        preferred_skills=["Tableau"],
        summary="Analyze e-commerce experiments and build dashboards.",
    )
    client, _ = _stub_client(
        [SimpleNamespace(parsed=None, text=expected.model_dump_json())]
    )
    svc = GeminiClient(settings=_make_settings(), client=client, sleep_fn=lambda _s: None)
    job = svc.extract_job_profile("Hiring a Product Data Analyst...")
    assert job == expected


def test_mocked_invalid_ai_response_raises_structured_error() -> None:
    client, _ = _stub_client([SimpleNamespace(parsed=None, text="not-valid-json")])
    svc = GeminiClient(settings=_make_settings(), client=client, sleep_fn=lambda _s: None)
    with pytest.raises(AppError) as exc:
        svc.extract_resume_profile("Resume text here.")
    assert exc.value.code == "AI_INVALID_RESPONSE"
    assert exc.value.status_code == 502


def test_mocked_placeholder_key_fails_fast() -> None:
    svc = GeminiClient(settings=_make_settings(api_key="REPLACE_WITH_YOUR_GEMINI_API_KEY"))
    with pytest.raises(AppError) as exc:
        svc.extract_resume_profile("Resume text here.")
    assert exc.value.code == "INVALID_API_KEY"
    assert exc.value.status_code == 503


def test_mocked_non_retryable_client_error_does_not_retry() -> None:
    err = genai_errors.ClientError(401, {"error": {"message": "API_KEY_INVALID"}})
    sleeps: list[float] = []
    client, models = _stub_client([err])
    svc = GeminiClient(
        settings=_make_settings(),
        client=client,
        sleep_fn=sleeps.append,
        max_retries=2,
    )
    with pytest.raises(AppError) as exc:
        svc.extract_resume_profile("Resume text here.")
    assert exc.value.code == "INVALID_API_KEY"
    assert models.calls == 1
    assert sleeps == []


def test_mocked_temporary_server_error_retries_and_recovers() -> None:
    err = genai_errors.ServerError(503, {"error": {"message": "Temporarily unavailable"}})
    expected = ResumeProfile(
        role_title="Designer",
        experience_level="Senior",
        summary="Senior UI/UX designer with Figma experience.",
        skills=[],
    )
    sleeps: list[float] = []
    client, models = _stub_client([err, SimpleNamespace(parsed=expected, text=None)])
    svc = GeminiClient(
        settings=_make_settings(),
        client=client,
        sleep_fn=sleeps.append,
        max_retries=2,
    )
    result = svc.extract_resume_profile("Senior designer using Figma.")
    assert result == expected
    assert models.calls == 2
    assert len(sleeps) == 1


def test_mocked_rate_limit_exhausted_maps_to_429() -> None:
    err = genai_errors.ClientError(429, {"error": {"message": "Per-minute quota exceeded"}})
    client, models = _stub_client([err, err, err])
    svc = GeminiClient(
        settings=_make_settings(),
        client=client,
        sleep_fn=lambda _s: None,
        max_retries=2,
    )
    with pytest.raises(AppError) as exc:
        svc.extract_resume_profile("Resume text here.")
    assert exc.value.code == "RATE_LIMITED"
    assert exc.value.status_code == 429
    assert models.calls == 3


def test_mocked_daily_quota_429_does_not_retry() -> None:
    err = genai_errors.ClientError(
        429,
        {"error": {"message": "GenerateRequestsPerDayPerProjectPerModel-FreeTier exceeded"}},
    )
    client, models = _stub_client([err, err])
    svc = GeminiClient(
        settings=_make_settings(),
        client=client,
        sleep_fn=lambda _s: None,
        max_retries=2,
    )
    with pytest.raises(AppError) as exc:
        svc.extract_resume_profile("Resume text here.")
    assert exc.value.code == "RATE_LIMITED"
    assert exc.value.status_code == 429
    assert "Daily" in exc.value.message
    assert models.calls == 1


def test_mocked_network_timeout_maps_to_502() -> None:
    err = httpx.ReadTimeout("Timed out")
    client, models = _stub_client([err, err, err])
    svc = GeminiClient(
        settings=_make_settings(),
        client=client,
        sleep_fn=lambda _s: None,
        max_retries=2,
    )
    with pytest.raises(AppError) as exc:
        svc.extract_resume_profile("Resume text here.")
    assert exc.value.code == "UPSTREAM_NETWORK_ERROR"
    assert exc.value.status_code == 502
    assert models.calls == 2
