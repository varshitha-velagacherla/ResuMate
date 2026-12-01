"""MOCKED Streamlit AppTest tests for Candidate Mode UI (Phase 7)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from api_client import BackendAPIError

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _fake_candidate_response() -> dict:
    return {
        "profile": {
            "role_title": "Backend Software Engineer",
            "experience_level": "Mid-Level",
            "summary": "Experienced Python and FastAPI developer.",
            "skills": [
                {
                    "name": "Python",
                    "supporting_quote": "Built Python services with FastAPI.",
                }
            ],
            "rejected_skills": [],
            "redacted_categories": ["email"],
        },
        "matches": [
            {
                "job_id": "job-01-backend-python",
                "title": "Backend Software Engineer (Python)",
                "company": "Northwind Harbor Cloud (Fictional)",
                "experience_level": "Mid-Level",
                "final_score": 84.5,
                "score_breakdown": {
                    "final_score": 84.5,
                    "semantic_score": 88.0,
                    "skill_score": 82.2,
                    "required_percent": 90.0,
                    "preferred_percent": 50.0,
                    "raw_cosine": 0.90,
                    "cosine_low": 0.75,
                    "cosine_high": 0.92,
                    "calibration_note": "Provisional cosine bounds [0.75, 0.92].",
                },
                "matched_skills": [
                    {
                        "job_skill": "Python",
                        "matched_resume_skill": "Python",
                        "match_type": "exact",
                        "supporting_quote": "Built Python services with FastAPI.",
                    }
                ],
                "related_skills": [
                    {
                        "job_skill": "REST APIs",
                        "reason": "FastAPI services implement REST APIs.",
                    }
                ],
                "missing_skills": ["Kubernetes"],
                "why_it_fits": "Strong alignment in Python and backend frameworks.",
                "what_to_learn": ["Kubernetes"],
                "weak_match": False,
                "weak_match_note": None,
            },
            {
                "job_id": "job-10-people-operations",
                "title": "People Operations & Talent Coordinator",
                "company": "Quarryline Logistics (Fictional)",
                "experience_level": "Entry-Level",
                "final_score": 12.0,
                "score_breakdown": {
                    "final_score": 12.0,
                    "semantic_score": 30.0,
                    "skill_score": 0.0,
                    "required_percent": 0.0,
                    "preferred_percent": 0.0,
                    "raw_cosine": 0.80,
                    "cosine_low": 0.75,
                    "cosine_high": 0.92,
                    "calibration_note": "Provisional cosine bounds [0.75, 0.92].",
                },
                "matched_skills": [],
                "related_skills": [],
                "missing_skills": ["Recruiting Coordination"],
                "why_it_fits": "Minimal overlap with people operations requirements.",
                "what_to_learn": ["Recruiting Coordination"],
                "weak_match": True,
                "weak_match_note": "Weak match: several core required skills are missing.",
            },
        ],
        "total_jobs_compared": 10,
        "disclaimers": {
            "not_hiring_probability": "Scores reflect alignment only, not a probability of being hired.",
            "pii_anonymity_notice": "PII removal reduces exposure but does not guarantee anonymity.",
            "ai_privacy_notice": "Sent to Gemini.",
        },
    }


def test_mocked_candidate_ui_renders_pasted_text_results() -> None:
    health_payload = {
        "status": "ok",
        "api_key_configured": True,
        "text_model": "gemini-3.5-flash-lite",
        "embedding_model": "gemini-embedding-2",
        "embedding_dimensions": 3072,
        "limits": {"max_file_size_mb": 5, "max_text_chars": 50000},
    }
    with (
        patch("api_client.BackendAPIClient.check_health", return_value=health_payload),
        patch(
            "api_client.BackendAPIClient.match_candidate_text",
            return_value=_fake_candidate_response(),
        ) as mock_match,
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        assert not at.exception
        at.radio(key="candidate_input_method").set_value("Paste Resume Text").run()
        at.text_area(key="candidate_resume_textarea").set_value(
            "Built Python services with FastAPI and PostgreSQL for 4 years."
        ).run()
        at.button(key="candidate_submit_btn").click().run()
        assert not at.exception
        assert mock_match.call_count == 1

        markdown_text = "\n".join(el.value for el in at.markdown)
        assert "Backend Software Engineer" in markdown_text
        assert "Matched Skills (1)" in markdown_text
        assert "Related Skills (1)" in markdown_text
        assert "Missing Skills (1)" in markdown_text
        assert any("Weak match" in w.value for w in at.warning)

        # Second click with identical text uses session cache without calling backend again
        at.button(key="candidate_submit_btn").click().run()
        assert mock_match.call_count == 1


def test_mocked_candidate_ui_shows_clear_error_when_backend_stopped() -> None:
    with patch(
        "api_client.BackendAPIClient.check_health",
        side_effect=BackendAPIError(
            "BACKEND_UNREACHABLE",
            "Cannot connect to the backend server at http://127.0.0.1:8000.",
            is_connection_error=True,
        ),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        assert not at.exception
        assert any("Backend unavailable" in e.value for e in at.sidebar.error)
