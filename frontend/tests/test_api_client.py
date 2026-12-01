"""MOCKED unit tests for frontend/api_client.py (no backend imports or live calls)."""

from __future__ import annotations

import json

import httpx
import pytest

from api_client import BackendAPIClient, BackendAPIError, FrontendConfig


def _config(timeout: float = 10.0) -> FrontendConfig:
    return FrontendConfig(
        backend_url="http://127.0.0.1:8000",
        request_timeout_seconds=timeout,
    )


def test_mocked_health_and_jobs_success() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/health":
            return httpx.Response(200, json={"status": "ok", "api_key_configured": True})
        if request.url.path == "/api/v1/jobs":
            return httpx.Response(200, json={"jobs": [{"id": "job-01", "title": "Engineer"}]})
        return httpx.Response(404)

    client = BackendAPIClient(config=_config(), transport=httpx.MockTransport(handler))
    assert client.check_health()["status"] == "ok"
    assert len(client.get_sample_jobs()) == 1


def test_mocked_candidate_match_pdf_and_text_success() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/candidate/match"
        return httpx.Response(
            200,
            json={
                "profile": {"role_title": "Backend Engineer", "skills": []},
                "matches": [{"job_id": "job-01-backend-python", "final_score": 85.0}],
                "total_jobs_compared": 10,
                "disclaimers": {},
            },
        )

    client = BackendAPIClient(config=_config(), transport=httpx.MockTransport(handler))
    res_pdf = client.match_candidate_pdf("resume.pdf", b"%PDF-1.4 sample")
    res_txt = client.match_candidate_text("Python FastAPI developer.")
    assert res_pdf["matches"][0]["final_score"] == 85.0
    assert res_txt["profile"]["role_title"] == "Backend Engineer"


def test_mocked_backend_stopped_raises_clear_connection_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    client = BackendAPIClient(config=_config(), transport=httpx.MockTransport(handler))
    with pytest.raises(BackendAPIError) as exc:
        client.check_health()
    assert exc.value.code == "BACKEND_UNREACHABLE"
    assert exc.value.is_connection_error is True
    assert "127.0.0.1:8000" in exc.value.message


def test_mocked_slow_backend_raises_clear_timeout_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out", request=request)

    client = BackendAPIClient(config=_config(timeout=30.0), transport=httpx.MockTransport(handler))
    with pytest.raises(BackendAPIError) as exc:
        client.match_candidate_text("Some resume text.")
    assert exc.value.code == "BACKEND_TIMEOUT"
    assert exc.value.is_timeout is True
    assert "30s" in exc.value.message


def test_mocked_backend_structured_error_is_mapped() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            422,
            content=json.dumps(
                {
                    "error": {
                        "code": "SCANNED_PDF",
                        "message": "No readable text was found in this PDF.",
                        "details": {},
                    }
                }
            ),
            headers={"content-type": "application/json"},
        )

    client = BackendAPIClient(config=_config(), transport=httpx.MockTransport(handler))
    with pytest.raises(BackendAPIError) as exc:
        client.match_candidate_pdf("scan.pdf", b"%PDF-1.4")
    assert exc.value.code == "SCANNED_PDF"
    assert exc.value.status_code == 422
    assert "No readable text" in exc.value.message
