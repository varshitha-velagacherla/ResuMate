"""HTTP client for all frontend-to-backend communication (no backend imports)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

FRONTEND_DIR = Path(__file__).resolve().parent
ENV_PATH = FRONTEND_DIR / ".env"


@dataclass(frozen=True)
class FrontendConfig:
    """Runtime settings loaded from frontend/.env."""

    backend_url: str
    request_timeout_seconds: float


def load_frontend_config() -> FrontendConfig:
    """Load backend URL and timeout settings from frontend/.env."""
    load_dotenv(dotenv_path=ENV_PATH, override=False)
    url = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").strip().rstrip("/")
    timeout = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "60"))
    return FrontendConfig(
        backend_url=url or "http://127.0.0.1:8000",
        request_timeout_seconds=timeout,
    )


class BackendAPIError(Exception):
    """Structured error raised when the backend is unreachable, slow, or returns an error."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int | None = None,
        *,
        is_connection_error: bool = False,
        is_timeout: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.is_connection_error = is_connection_error
        self.is_timeout = is_timeout


class BackendAPIClient:
    """Synchronous HTTP client talking exclusively to the FastAPI backend."""

    def __init__(
        self,
        config: FrontendConfig | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.config = config or load_frontend_config()
        self._transport = transport

    def _client(self, timeout_seconds: float | None = None) -> httpx.Client:
        timeout = timeout_seconds or self.config.request_timeout_seconds
        return httpx.Client(
            base_url=self.config.backend_url,
            timeout=httpx.Timeout(timeout, connect=5.0),
            transport=self._transport,
        )

    def _handle_request_error(self, exc: Exception) -> BackendAPIError:
        if isinstance(exc, httpx.TimeoutException):
            return BackendAPIError(
                code="BACKEND_TIMEOUT",
                message=(
                    f"The backend server took longer than {self.config.request_timeout_seconds:.0f}s "
                    "to respond. The AI service may be busy — please try again."
                ),
                is_timeout=True,
            )
        if isinstance(exc, httpx.ConnectError):
            return BackendAPIError(
                code="BACKEND_UNREACHABLE",
                message=(
                    f"Cannot connect to the backend server at {self.config.backend_url}. "
                    "Please verify the FastAPI backend is running locally."
                ),
                is_connection_error=True,
            )
        return BackendAPIError(
            code="NETWORK_ERROR",
            message=f"Network error while contacting backend at {self.config.backend_url}: {exc}",
        )

    @staticmethod
    def _parse_error_response(response: httpx.Response) -> BackendAPIError:
        try:
            payload = response.json()
        except ValueError:
            return BackendAPIError(
                code="HTTP_ERROR",
                message=f"Backend returned HTTP {response.status_code} with an unreadable response.",
                status_code=response.status_code,
            )

        err = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(err, dict):
            return BackendAPIError(
                code=str(err.get("code", "BACKEND_ERROR")),
                message=str(err.get("message", f"Backend error (HTTP {response.status_code}).")),
                status_code=response.status_code,
            )
        return BackendAPIError(
            code="HTTP_ERROR",
            message=f"Backend returned HTTP {response.status_code}.",
            status_code=response.status_code,
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        timeout_seconds: float | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        try:
            with self._client(timeout_seconds=timeout_seconds) as client:
                response = client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise self._handle_request_error(exc) from exc

        if response.status_code >= 400:
            raise self._parse_error_response(response)

        try:
            data = response.json()
        except ValueError as exc:
            raise BackendAPIError(
                code="INVALID_JSON",
                message="Backend returned invalid JSON.",
                status_code=response.status_code,
            ) from exc
        if not isinstance(data, dict):
            raise BackendAPIError(
                code="INVALID_JSON",
                message="Backend returned an unexpected response shape.",
                status_code=response.status_code,
            )
        return data

    def check_health(self) -> dict[str, Any]:
        """Call GET /api/v1/health."""
        return self._request("GET", "/api/v1/health", timeout_seconds=5.0)

    def get_sample_jobs(self) -> list[dict[str, Any]]:
        """Call GET /api/v1/jobs."""
        data = self._request("GET", "/api/v1/jobs", timeout_seconds=10.0)
        jobs = data.get("jobs", [])
        return jobs if isinstance(jobs, list) else []

    def match_candidate_pdf(self, filename: str, file_bytes: bytes) -> dict[str, Any]:
        """Call POST /api/v1/candidate/match with an uploaded PDF resume."""
        return self._request(
            "POST",
            "/api/v1/candidate/match",
            files={"file": (filename, file_bytes, "application/pdf")},
        )

    def match_candidate_text(self, resume_text: str) -> dict[str, Any]:
        """Call POST /api/v1/candidate/match with pasted resume text."""
        return self._request(
            "POST",
            "/api/v1/candidate/match",
            data={"resume_text": resume_text},
        )

    def extract_job(
        self,
        *,
        job_id: str | None = None,
        job_description: str | None = None,
    ) -> dict[str, Any]:
        """Call POST /api/v1/recruiter/extract-job."""
        payload: dict[str, Any] = {}
        if job_id is not None:
            payload["job_id"] = job_id
        if job_description is not None:
            payload["job_description"] = job_description
        return self._request("POST", "/api/v1/recruiter/extract-job", json=payload)

    def screen_resumes(
        self,
        job_spec: dict[str, Any],
        files: list[tuple[str, bytes]],
    ) -> dict[str, Any]:
        """Call POST /api/v1/recruiter/screen with a reviewed job and multiple PDFs."""
        import json

        multipart_files = [
            ("files", (fname, data, "application/pdf")) for fname, data in files
        ]
        return self._request(
            "POST",
            "/api/v1/recruiter/screen",
            data={"job_json": json.dumps(job_spec)},
            files=multipart_files,
        )
