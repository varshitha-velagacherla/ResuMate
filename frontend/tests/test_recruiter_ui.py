"""MOCKED Streamlit AppTest tests for Recruiter Mode UI (Phase 8)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from api_client import BackendAPIError

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")

HEALTH_PAYLOAD = {
    "status": "ok",
    "api_key_configured": True,
    "text_model": "gemini-3.5-flash-lite",
    "embedding_model": "gemini-embedding-2",
    "embedding_dimensions": 3072,
    "limits": {"max_file_size_mb": 5, "max_files_per_batch": 10, "max_text_chars": 50000},
}

SAMPLE_JOBS = [
    {
        "id": "job-01-backend-python",
        "title": "Backend Software Engineer (Python)",
        "company": "Northwind Harbor Cloud (Fictional)",
        "experience_level": "Mid-Level",
        "description": "Build scalable RESTful microservices in Python and FastAPI.",
        "required_skills": ["Python", "FastAPI", "PostgreSQL", "Docker"],
        "preferred_skills": ["Redis"],
    }
]


def _fake_screen_response() -> dict:
    return {
        "job": SAMPLE_JOBS[0],
        "total_uploaded": 5,
        "failed_files": [
            {
                "filename": "damaged.pdf",
                "error_code": "DAMAGED_PDF",
                "message": "Could not read this PDF because the file appears damaged.",
            }
        ],
        "ranked_candidates": [
            {
                "filename": f"candidate_{i}.pdf",
                "profile": {
                    "role_title": "Backend Engineer",
                    "experience_level": "Mid-Level",
                    "summary": f"Candidate {i} summary.",
                    "skills": [{"name": "Python", "supporting_quote": "Used Python."}],
                    "rejected_skills": [],
                    "redacted_categories": [],
                },
                "final_score": 90.0 - i * 15.0,
                "score_breakdown": {
                    "final_score": 90.0 - i * 15.0,
                    "semantic_score": 85.0,
                    "skill_score": 80.0,
                    "required_percent": 85.0,
                    "preferred_percent": 60.0,
                    "raw_cosine": 0.89,
                    "cosine_low": 0.75,
                    "cosine_high": 0.92,
                    "calibration_note": "Provisional cosine bounds [0.75, 0.92].",
                },
                "matched_skills": [
                    {
                        "job_skill": "Python",
                        "matched_resume_skill": "Python",
                        "match_type": "exact",
                        "supporting_quote": "Used Python.",
                    }
                ],
                "related_skills": [],
                "missing_skills": ["Docker"],
                "suggestion": (
                    "Recommend interview"
                    if i == 0
                    else ("Review manually" if i == 1 else "Limited evidence of fit")
                ),
                "suggestion_reasons": ["Matched Python.", "Score calculated in Python."],
            }
            for i in range(4)
        ],
        "disclaimers": {
            "not_hiring_probability": "Scores reflect alignment only, not a probability of being hired.",
            "pii_anonymity_notice": "PII removal does not eliminate bias or guarantee anonymity.",
            "ai_privacy_notice": "Sent to Gemini.",
            "human_decision_notice": "A human makes the hiring decision. Never auto-reject anyone.",
        },
    }


def test_mocked_recruiter_custom_jd_missing_required_skills_shows_error() -> None:
    with (
        patch("api_client.BackendAPIClient.check_health", return_value=HEALTH_PAYLOAD),
        patch(
            "api_client.BackendAPIClient.extract_job",
            side_effect=BackendAPIError(
                "MISSING_REQUIRED_SKILLS",
                "No required skills could be identified in this job description.",
                status_code=422,
            ),
        ),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        at.sidebar.radio(key="app_mode_switch").set_value("Recruiter Mode").run()
        at.radio(key="recruiter_job_source").set_value("Paste Job Description").run()
        at.text_area(key="recruiter_jd_textarea").set_value(
            "We want a great team player with strong motivation."
        ).run()
        at.button(key="recruiter_extract_jd_btn").click().run()
        assert not at.exception
        assert any("MISSING_REQUIRED_SKILLS" in e.value for e in at.error)


def test_mocked_recruiter_renders_ranked_and_failed_files() -> None:
    fake_uploads = [
        SimpleNamespace(name=f"candidate_{i}.pdf", getvalue=lambda i=i: f"%PDF-1.4 {i}".encode())
        for i in range(4)
    ] + [SimpleNamespace(name="damaged.pdf", getvalue=lambda: b"%PDF-1.4 broken")]

    with (
        patch("api_client.BackendAPIClient.check_health", return_value=HEALTH_PAYLOAD),
        patch("api_client.BackendAPIClient.get_sample_jobs", return_value=SAMPLE_JOBS),
        patch(
            "api_client.BackendAPIClient.screen_resumes",
            return_value=_fake_screen_response(),
        ) as mock_screen,
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        at.sidebar.radio(key="app_mode_switch").set_value("Recruiter Mode").run()
        assert not at.exception
        # Inject session-backed widget value for file_uploader simulation via direct call check
        at.session_state["recruiter_result"] = _fake_screen_response()
        at.run()
        assert not at.exception
        md = "\n".join(el.value for el in at.markdown)
        assert "#1 · candidate_0.pdf" in md
        assert "#4 · candidate_3.pdf" in md
        assert any("damaged.pdf" in e.value and "DAMAGED_PDF" in e.value for e in at.error)
        assert any("human makes the hiring decision" in i.value.lower() for i in at.info)
        assert mock_screen.call_count == 0  # result was rendered directly from session state
