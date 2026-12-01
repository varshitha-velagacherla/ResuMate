"""Candidate Mode view: upload PDF or paste text -> profile + top 5 job recommendations."""

from __future__ import annotations

import hashlib
from typing import Any

import streamlit as st

from api_client import BackendAPIClient, BackendAPIError


def _compute_cache_key(
    input_mode: str,
    raw_bytes: bytes,
    health: dict[str, Any] | None,
    backend_url: str,
) -> str:
    hasher = hashlib.sha256()
    hasher.update(backend_url.encode("utf-8"))
    hasher.update(input_mode.encode("utf-8"))
    if health:
        hasher.update(str(health.get("text_model", "")).encode("utf-8"))
        hasher.update(str(health.get("embedding_model", "")).encode("utf-8"))
        hasher.update(str(health.get("embedding_dimensions", "")).encode("utf-8"))
    hasher.update(raw_bytes)
    return hasher.hexdigest()


def _render_profile(profile: dict[str, Any]) -> None:
    st.subheader("Candidate Profile")
    with st.container(border=True):
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f"### {profile.get('role_title', 'Unknown Role')}")
            st.write(profile.get("summary", ""))
        with col2:
            st.metric("Experience Level", profile.get("experience_level", "N/A"))

        redacted = profile.get("redacted_categories") or []
        if redacted:
            st.caption(
                f"Detected personal/contact fields redacted before matching: {', '.join(redacted)}."
            )

        skills = profile.get("skills") or []
        if skills:
            st.markdown(f"**Verified Skills ({len(skills)})**")
            with st.expander("View verified skills & supporting resume quotes", expanded=False):
                for sk in skills:
                    st.markdown(f"- **{sk['name']}** — *\"{sk['supporting_quote']}\"*")
        else:
            st.warning(
                "No skills with verified supporting quotes were extracted from this resume."
            )

        rejected = profile.get("rejected_skills") or []
        if rejected:
            st.caption(
                f"Excluded unverified/unsupported skill claims (0 credit): {', '.join(rejected)}"
            )


def _render_job_match_card(rank: int, match: dict[str, Any]) -> None:
    score = float(match.get("final_score", 0.0))
    weak = bool(match.get("weak_match", False))
    breakdown = match.get("score_breakdown") or {}

    with st.container(border=True):
        top_left, top_right = st.columns([4, 1])
        with top_left:
            st.markdown(f"#### #{rank} · {match.get('title', 'Untitled Role')}")
            st.caption(
                f"{match.get('company', 'Fictional Company')} · {match.get('experience_level', '')}"
            )
        with top_right:
            st.metric("Final Score", f"{score:.1f} / 100")

        st.progress(max(0.0, min(1.0, score / 100.0)))

        if weak:
            st.warning(
                match.get("weak_match_note")
                or "Weak match: several core required skills are missing or limited."
            )

        st.markdown(f"**Why it fits:** {match.get('why_it_fits', '')}")

        what_to_learn = match.get("what_to_learn") or []
        if what_to_learn:
            st.markdown(f"**What to learn next:** {', '.join(what_to_learn)}")

        with st.expander("Score breakdown & skill evidence", expanded=(rank == 1)):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Semantic (40%)", f"{breakdown.get('semantic_score', 0.0):.1f}")
            c2.metric("Skill (60%)", f"{breakdown.get('skill_score', 0.0):.1f}")
            c3.metric("Required %", f"{breakdown.get('required_percent', 0.0):.1f}%")
            pref = breakdown.get("preferred_percent")
            c4.metric("Preferred %", f"{pref:.1f}%" if pref is not None else "N/A")

            st.caption(
                f"Raw cosine: {breakdown.get('raw_cosine', 0.0):.4f} · "
                f"{breakdown.get('calibration_note', '')}"
            )

            col_m, col_r, col_miss = st.columns(3)
            with col_m:
                matched = match.get("matched_skills") or []
                st.markdown(f"**Matched Skills ({len(matched)})**")
                if matched:
                    for item in matched:
                        badge = "alias" if item.get("match_type") == "alias" else "exact"
                        st.markdown(
                            f"- **{item['job_skill']}** ({badge}: *{item['matched_resume_skill']}*)"
                        )
                else:
                    st.caption("None")

            with col_r:
                related = match.get("related_skills") or []
                st.markdown(f"**Related Skills ({len(related)})**")
                if related:
                    for item in related:
                        st.markdown(f"- **{item['job_skill']}** — {item['reason']}")
                else:
                    st.caption("None")

            with col_miss:
                missing = match.get("missing_skills") or []
                st.markdown(f"**Missing Skills ({len(missing)})**")
                if missing:
                    for sk in missing:
                        st.markdown(f"- {sk}")
                else:
                    st.caption("None")


def render_candidate_view(
    api_client: BackendAPIClient,
    health: dict[str, Any] | None,
) -> None:
    """Render Candidate Mode UI for resume upload/paste and top-5 job matching."""
    st.header("Candidate Mode — Job Recommendations")
    st.write(
        "Upload a fictional PDF resume or paste resume text to see your extracted profile "
        "and top 5 matches across our 10 sample roles."
    )

    limits = (health or {}).get("limits") or {}
    max_mb = limits.get("max_file_size_mb", 5)
    max_chars = limits.get("max_text_chars", 50000)

    st.info(
        f"**Privacy & Limits:** Resume text is sent to Google Gemini for processing — **do not upload real "
        f"personal resumes on the free tier**. Max PDF size: **{max_mb} MB** · Max pasted text: **{max_chars:,} chars**."
    )

    input_method = st.radio(
        "Choose resume input method",
        options=["Upload PDF Resume", "Paste Resume Text"],
        horizontal=True,
        key="candidate_input_method",
    )

    uploaded_file = None
    pasted_text = ""

    if input_method == "Upload PDF Resume":
        uploaded_file = st.file_uploader(
            "Upload your resume (PDF only)",
            type=["pdf"],
            accept_multiple_files=False,
            key="candidate_pdf_uploader",
        )
    else:
        pasted_text = st.text_area(
            "Paste resume text",
            height=220,
            placeholder="Paste a fictional resume (skills, experience, projects)...",
            key="candidate_resume_textarea",
        )

    col_run, col_clear = st.columns([2, 1])
    submit = col_run.button(
        "Find Top 5 Matching Jobs",
        type="primary",
        use_container_width=True,
        key="candidate_submit_btn",
    )
    if col_clear.button("Clear Results", use_container_width=True, key="candidate_clear_btn"):
        st.session_state.pop("candidate_result", None)
        st.session_state.pop("candidate_cache", None)
        st.session_state.pop("candidate_active_key", None)
        st.rerun()

    # Determine current input signature so changing input/settings never shows stale results.
    current_key: str | None = None
    file_bytes: bytes | None = None
    if input_method == "Upload PDF Resume" and uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        current_key = _compute_cache_key(
            "pdf",
            uploaded_file.name.encode("utf-8") + b"\x00" + file_bytes,
            health,
            api_client.config.backend_url,
        )
    elif input_method == "Paste Resume Text" and pasted_text.strip():
        current_key = _compute_cache_key(
            "text",
            pasted_text.encode("utf-8"),
            health,
            api_client.config.backend_url,
        )

    if st.session_state.get("candidate_active_key") != current_key:
        st.session_state.pop("candidate_result", None)

    if submit:
        if input_method == "Upload PDF Resume":
            if uploaded_file is None or file_bytes is None:
                st.error("Please select a PDF file before submitting.")
                return
            if len(file_bytes) == 0:
                st.error("The selected PDF file is empty.")
                return
            if len(file_bytes) > max_mb * 1024 * 1024:
                st.error(f"PDF file exceeds the {max_mb} MB size limit.")
                return
        else:
            if not pasted_text.strip():
                st.error("Please paste resume text before submitting.")
                return
            if len(pasted_text) > max_chars:
                st.error(f"Pasted text exceeds the {max_chars:,} character limit.")
                return

        cache: dict[str, dict[str, Any]] = st.session_state.setdefault("candidate_cache", {})
        if current_key and current_key in cache:
            st.session_state["candidate_result"] = cache[current_key]
            st.session_state["candidate_active_key"] = current_key
            st.caption("Loaded cached result from your current browser session.")
        else:
            with st.status("Analyzing resume & matching against 10 jobs...", expanded=True) as status:
                try:
                    st.write("Sending resume to backend API...")
                    if input_method == "Upload PDF Resume" and uploaded_file is not None and file_bytes is not None:
                        result = api_client.match_candidate_pdf(uploaded_file.name, file_bytes)
                    else:
                        result = api_client.match_candidate_text(pasted_text)
                    status.update(label="Matching complete!", state="complete", expanded=False)
                except BackendAPIError as exc:
                    status.update(label="Matching failed", state="error", expanded=False)
                    st.error(f"**{exc.code}:** {exc.message}")
                    return

            if current_key:
                cache[current_key] = result
                st.session_state["candidate_active_key"] = current_key
            st.session_state["candidate_result"] = result

    result = st.session_state.get("candidate_result")
    if not result:
        st.caption("Empty state: submit a PDF or pasted resume above to view your profile and top 5 job matches.")
        return

    _render_profile(result.get("profile") or {})

    matches = result.get("matches") or []
    total_compared = result.get("total_jobs_compared", 10)
    st.subheader(f"Top {len(matches)} Job Matches (out of {total_compared})")

    if not matches:
        st.info("No job matches were returned.")
    else:
        for idx, match in enumerate(matches, start=1):
            _render_job_match_card(idx, match)

    disclaimers = result.get("disclaimers") or {}
    st.divider()
    st.caption(
        f"**Important Notices:** {disclaimers.get('not_hiring_probability', '')} "
        f"{disclaimers.get('pii_anonymity_notice', '')}"
    )
