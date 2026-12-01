"""Streamlit entry point and mode switch for ResuMate (Version 1)."""

from __future__ import annotations

import streamlit as st

from api_client import BackendAPIClient, BackendAPIError
from views.candidate import render_candidate_view
from views.recruiter import render_recruiter_view

st.set_page_config(
    page_title="ResuMate — AI Resume Screener (V1)",
    page_icon="📄",
    layout="wide",
)


def main() -> None:
    api_client = BackendAPIClient()

    with st.sidebar:
        st.title("ResuMate (V1)")
        st.caption("Two-sided AI Resume Screening & Job Recommendation")
        mode = st.radio(
            "Select Mode",
            options=["Candidate Mode", "Recruiter Mode"],
            key="app_mode_switch",
        )
        st.divider()

        health: dict | None = None
        backend_error: BackendAPIError | None = None
        try:
            health = api_client.check_health()
            if health.get("api_key_configured"):
                st.success("Backend connected · AI ready")
            else:
                st.warning(
                    health.get("message")
                    or "Backend connected, but GEMINI_API_KEY is not configured in backend/.env."
                )
            st.caption(
                f"Text: `{health.get('text_model', 'N/A')}`\n\n"
                f"Embeddings: `{health.get('embedding_model', 'N/A')}`"
            )
        except BackendAPIError as exc:
            backend_error = exc
            st.error(f"Backend unavailable: {exc.message}")

        st.divider()
        st.caption(
            "Local Version 1 (`127.0.0.1`). Scores are alignment aids only, not hiring probabilities. "
            "Do not upload real personal resumes on the free tier."
        )

    if backend_error is not None:
        st.error(
            f"**Backend connection error ({backend_error.code}):** {backend_error.message}\n\n"
            "Start the backend server in `backend/` with:\n"
            "`uvicorn app.main:app --host 127.0.0.1 --port 8000`"
        )

    if mode == "Candidate Mode":
        render_candidate_view(api_client, health)
    else:
        render_recruiter_view(api_client, health)


if __name__ == "__main__":
    main()
