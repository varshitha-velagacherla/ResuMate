"""MOCKED FastAPI endpoint tests covering success and error paths (Phase 6)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.gemini_client import GeminiClient
from app.main import app, get_gemini_client, get_settings
from app.schemas import (
    AppError,
    CandidateMatchExplanationBatch,
    CandidateMatchExplanationItem,
    ExtractedJobProfile,
    ExtractedSkill,
    JobSpecInput,
    RecruiterCandidateExplanationBatch,
    RecruiterCandidateExplanationItem,
    RelatedSkillBatchResponse,
    RelatedSkillEvidence,
    ResumeProfile,
)
from tests.test_parser import (
    make_encrypted_pdf,
    make_scanned_blank_pdf,
    make_text_pdf,
)


def _test_settings(max_files_per_batch: int = 10) -> Settings:
    return Settings(
        gemini_api_key="TEST_DUMMY_API_KEY_FOR_MOCKED_TESTS",
        backend_host="127.0.0.1",
        backend_port=8000,
        gemini_text_model="gemini-3.5-flash-lite",
        gemini_embedding_model="gemini-embedding-2",
        embedding_dimensions=3072,
        max_file_size_mb=5,
        max_files_per_batch=max_files_per_batch,
        max_text_chars=50000,
        max_embedding_tokens=8192,
    )


class FakeGeminiClient(GeminiClient):
    """Deterministic MOCKED GeminiClient for API route tests."""

    def __init__(self, settings: Settings, *, fail_code: str | None = None) -> None:
        super().__init__(settings=settings, client=SimpleNamespace())
        self.fail_code = fail_code

    def _maybe_fail(self) -> None:
        if self.fail_code == "INVALID_API_KEY":
            raise AppError("INVALID_API_KEY", "Invalid API key.", status_code=401)
        if self.fail_code == "RATE_LIMITED":
            raise AppError("RATE_LIMITED", "Rate limited.", status_code=429)

    def count_embedding_tokens(self, text: str) -> int:
        self._maybe_fail()
        return max(1, len(text.split()))

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self._maybe_fail()
        vecs: list[list[float]] = []
        for t in texts:
            lower = t.lower()
            is_backend = 1.0 if ("python" in lower or "fastapi" in lower) else 0.1
            is_design = 1.0 if ("figma" in lower or "wireframing" in lower) else 0.1
            vecs.append([is_backend, is_design, 0.5])
        return vecs

    def extract_resume_profile(self, scrubbed_resume_text: str) -> ResumeProfile:
        self._maybe_fail()
        skills: list[ExtractedSkill] = []
        if "python" in scrubbed_resume_text.lower():
            quote = scrubbed_resume_text.splitlines()[0]
            skills.append(
                ExtractedSkill(
                    name="Python",
                    supporting_quote=quote,
                    quote_supports_skill=True,
                    verification_reason="Python explicitly stated.",
                )
            )
        if "fastapi" in scrubbed_resume_text.lower():
            quote = scrubbed_resume_text.splitlines()[0]
            skills.append(
                ExtractedSkill(
                    name="FastAPI",
                    supporting_quote=quote,
                    quote_supports_skill=True,
                    verification_reason="FastAPI explicitly stated.",
                )
            )
        return ResumeProfile(
            role_title="Backend Engineer" if skills else "General Applicant",
            experience_level="Mid-Level",
            summary="Fictional candidate summary for API endpoint testing.",
            skills=skills,
        )

    def extract_job_profile(self, job_description_text: str) -> ExtractedJobProfile:
        self._maybe_fail()
        if "no skills listed" in job_description_text.lower():
            return ExtractedJobProfile(
                title="General Role",
                experience_level="Mid-Level",
                required_skills=[],
                preferred_skills=[],
                summary="Vague description without explicit required skills.",
            )
        return ExtractedJobProfile(
            title="Backend Python Engineer",
            experience_level="Mid-Level",
            required_skills=["Python", "FastAPI", "PostgreSQL", "Docker"],
            preferred_skills=["Redis"],
            summary="Build FastAPI microservices.",
        )

    def evaluate_related_skills(
        self,
        scrubbed_resume_text: str,
        verified_resume_skills: list[str],
        unmatched_job_skills: list[str],
    ) -> list[RelatedSkillEvidence]:
        self._maybe_fail()
        return [
            RelatedSkillEvidence(
                job_skill=sk,
                is_related=(sk == "REST APIs" and "fastapi" in scrubbed_resume_text.lower()),
                reason="FastAPI work involves building REST APIs." if sk == "REST APIs" else "Not evidenced.",
            )
            for sk in unmatched_job_skills
        ]

    def explain_candidate_matches_batch(
        self,
        candidate_role: str,
        candidate_summary: str,
        match_contexts: list[dict],
    ) -> dict[str, CandidateMatchExplanationItem]:
        self._maybe_fail()
        return {
            ctx["job_id"]: CandidateMatchExplanationItem(
                job_id=ctx["job_id"],
                why_it_fits=f"Alignment based on {len(ctx['matched_skills'])} matched skills.",
                what_to_learn=ctx["missing_skills"][:3],
            )
            for ctx in match_contexts
        }

    def explain_recruiter_candidates_batch(
        self,
        job_title: str,
        candidate_contexts: list[dict],
    ) -> dict[str, RecruiterCandidateExplanationItem]:
        self._maybe_fail()
        return {
            ctx["candidate_key"]: RecruiterCandidateExplanationItem(
                candidate_key=ctx["candidate_key"],
                reasons=[
                    f"Matched {len(ctx['matched_skills'])} skills for {job_title}.",
                    f"Overall score is {ctx['final_score']}/100.",
                ],
            )
            for ctx in candidate_contexts
        }


@pytest.fixture()
def api_client():
    settings = _test_settings()
    fake = FakeGeminiClient(settings)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_gemini_client] = lambda: fake
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def test_get_jobs_returns_10_sample_jobs(api_client: TestClient) -> None:
    resp = api_client.get("/api/v1/jobs")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["jobs"]) == 10
    assert data["jobs"][0]["id"] == "job-01-backend-python"


def test_mocked_candidate_match_text_and_pdf_success(api_client: TestClient) -> None:
    resp_text = api_client.post(
        "/api/v1/candidate/match",
        data={
            "resume_text": "Built REST APIs with Python and FastAPI for cloud services over 4 years."
        },
    )
    assert resp_text.status_code == 200
    body = resp_text.json()
    assert body["total_jobs_compared"] == 10
    assert len(body["matches"]) == 5
    assert body["matches"][0]["job_id"] == "job-01-backend-python"
    assert "not a probability" in body["disclaimers"]["not_hiring_probability"].lower()

    pdf_bytes = make_text_pdf(
        [["Built microservices in Python and FastAPI with PostgreSQL and Docker."]]
    )
    resp_pdf = api_client.post(
        "/api/v1/candidate/match",
        files={"file": ("candidate.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp_pdf.status_code == 200
    assert resp_pdf.json()["matches"][0]["job_id"] == "job-01-backend-python"


def test_mocked_candidate_match_error_cases(api_client: TestClient) -> None:
    # Empty input
    r_empty = api_client.post("/api/v1/candidate/match", data={"resume_text": "   "})
    assert r_empty.status_code == 400
    assert r_empty.json()["error"]["code"] == "EMPTY_INPUT"

    # Non-PDF
    r_txt = api_client.post(
        "/api/v1/candidate/match",
        files={"file": ("resume.txt", b"hello world resume text", "text/plain")},
    )
    assert r_txt.status_code == 400
    assert r_txt.json()["error"]["code"] == "INVALID_PDF"

    # Encrypted PDF
    r_enc = api_client.post(
        "/api/v1/candidate/match",
        files={"file": ("locked.pdf", make_encrypted_pdf(), "application/pdf")},
    )
    assert r_enc.status_code == 400
    assert r_enc.json()["error"]["code"] == "ENCRYPTED_PDF"

    # Scanned blank PDF
    r_scan = api_client.post(
        "/api/v1/candidate/match",
        files={"file": ("scan.pdf", make_scanned_blank_pdf(), "application/pdf")},
    )
    assert r_scan.status_code == 422
    assert r_scan.json()["error"]["code"] == "SCANNED_PDF"


def test_mocked_candidate_match_api_key_and_rate_limit_errors() -> None:
    settings = _test_settings()
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        app.dependency_overrides[get_gemini_client] = lambda: FakeGeminiClient(
            settings, fail_code="INVALID_API_KEY"
        )
        with TestClient(app) as client:
            r_key = client.post(
                "/api/v1/candidate/match",
                data={"resume_text": "Experienced Python FastAPI backend developer."},
            )
            assert r_key.status_code == 401
            assert r_key.json()["error"]["code"] == "INVALID_API_KEY"

        app.dependency_overrides[get_gemini_client] = lambda: FakeGeminiClient(
            settings, fail_code="RATE_LIMITED"
        )
        with TestClient(app) as client:
            r_rl = client.post(
                "/api/v1/candidate/match",
                data={"resume_text": "Experienced Python FastAPI backend developer."},
            )
            assert r_rl.status_code == 429
            assert r_rl.json()["error"]["code"] == "RATE_LIMITED"
    finally:
        app.dependency_overrides.clear()


def test_mocked_recruiter_extract_job_sample_custom_and_missing_skills(
    api_client: TestClient,
) -> None:
    r_sample = api_client.post(
        "/api/v1/recruiter/extract-job",
        json={"job_id": "job-01-backend-python"},
    )
    assert r_sample.status_code == 200
    assert r_sample.json()["source"] == "sample"
    assert "Python" in r_sample.json()["required_skills"]

    r_custom = api_client.post(
        "/api/v1/recruiter/extract-job",
        json={"job_description": "Hiring Backend Python Engineer with FastAPI and Docker."},
    )
    assert r_custom.status_code == 200
    assert r_custom.json()["source"] == "custom"

    r_missing = api_client.post(
        "/api/v1/recruiter/extract-job",
        json={"job_description": "General role with no skills listed anywhere in this posting."},
    )
    assert r_missing.status_code == 422
    assert r_missing.json()["error"]["code"] == "MISSING_REQUIRED_SKILLS"


def test_mocked_recruiter_screen_ranks_valid_and_isolates_damaged_pdf(
    api_client: TestClient,
) -> None:
    job = JobSpecInput(
        id="job-01-backend-python",
        title="Backend Software Engineer (Python)",
        company="Northwind Harbor Cloud (Fictional)",
        experience_level="Mid-Level",
        description="Build Python and FastAPI microservices.",
        required_skills=["Python", "FastAPI", "PostgreSQL", "Docker"],
        preferred_skills=["Redis"],
    )
    strong_pdf = make_text_pdf([["Senior Python and FastAPI backend microservices engineer."]])
    weak_pdf = make_text_pdf([["Retail Store Cashier with customer checkout experience."]])
    damaged_pdf = b"%PDF-1.4\n1 0 obj\n<<broken"

    resp = api_client.post(
        "/api/v1/recruiter/screen",
        data={"job_json": job.model_dump_json()},
        files=[
            ("files", ("strong.pdf", strong_pdf, "application/pdf")),
            ("files", ("damaged.pdf", damaged_pdf, "application/pdf")),
            ("files", ("weak.pdf", weak_pdf, "application/pdf")),
        ],
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_uploaded"] == 3
    assert len(body["ranked_candidates"]) == 2
    assert len(body["failed_files"]) == 1
    assert body["failed_files"][0]["filename"] == "damaged.pdf"
    assert body["failed_files"][0]["error_code"] == "DAMAGED_PDF"
    assert body["ranked_candidates"][0]["filename"] == "strong.pdf"
    assert (
        body["ranked_candidates"][0]["final_score"]
        > body["ranked_candidates"][1]["final_score"]
    )
    assert "human makes the hiring decision" in body["disclaimers"]["human_decision_notice"].lower()


def test_mocked_recruiter_screen_rejects_too_many_files() -> None:
    settings = _test_settings(max_files_per_batch=2)
    fake = FakeGeminiClient(settings)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_gemini_client] = lambda: fake

    try:
        job = JobSpecInput(
            title="Backend Engineer",
            experience_level="Mid-Level",
            description="Build Python and FastAPI microservices.",
            required_skills=["Python", "FastAPI", "SQL", "Docker"],
        )
        sample_pdf = make_text_pdf([["Python backend developer with FastAPI experience."]])

        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/recruiter/screen",
                data={"job_json": job.model_dump_json()},
                files=[
                    ("files", ("r1.pdf", sample_pdf, "application/pdf")),
                    ("files", ("r2.pdf", sample_pdf, "application/pdf")),
                    ("files", ("r3.pdf", sample_pdf, "application/pdf")),
                ],
            )
            assert resp.status_code == 400
            assert resp.json()["error"]["code"] == "TOO_MANY_FILES"
    finally:
        app.dependency_overrides.clear()
