"""Recruiter Mode view: job selection/extraction, skill review, and multi-PDF ranking."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import streamlit as st

from api_client import BackendAPIClient, BackendAPIError


def _parse_skill_csv(text: str) -> list[str]:
    items: list[str] = []
    seen: set[str] = set()
    for part in text.split(","):
        cleaned = part.strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            items.append(cleaned)
    return items


def _compute_screen_cache_key(
    job_spec: dict[str, Any],
    files: list[tuple[str, bytes]],
    health: dict[str, Any] | None,
    backend_url: str,
) -> str:
    hasher = hashlib.sha256()
    hasher.update(backend_url.encode("utf-8"))
    if health:
        hasher.update(str(health.get("text_model", "")).encode("utf-8"))
        hasher.update(str(health.get("embedding_model", "")).encode("utf-8"))
    hasher.update(json.dumps(job_spec, sort_keys=True).encode("utf-8"))
    for fname, data in sorted(files, key=lambda pair: pair[0]):
        hasher.update(fname.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(hashlib.sha256(data).digest())
    return hasher.hexdigest()


def _render_suggestion_badge(suggestion: str) -> None:
    if suggestion == "Recommend interview":
        st.success(f"Suggestion: **{suggestion}**")
    elif suggestion == "Review manually":
        st.info(f"Suggestion: **{suggestion}**")
    else:
        st.warning(f"Suggestion: **{suggestion}**")


def _render_candidate_card(rank: int, cand: dict[str, Any]) -> None:
    score = float(cand.get("final_score", 0.0))
    profile = cand.get("profile") or {}
    breakdown = cand.get("score_breakdown") or {}
    suggestion = cand.get("suggestion", "Review manually")

    with st.container(border=True):
        left, right = st.columns([4, 1])
        with left:
            st.markdown(f"#### #{rank} · {cand.get('filename', 'resume.pdf')}")
            st.caption(
                f"{profile.get('role_title', 'Applicant')} · {profile.get('experience_level', '')}"
            )
        with right:
            st.metric("Final Score", f"{score:.1f} / 100")

        st.progress(max(0.0, min(1.0, score / 100.0)))
        _render_suggestion_badge(suggestion)

        reasons = cand.get("suggestion_reasons") or []
        if reasons:
            for reason in reasons:
                st.markdown(f"- {reason}")

        with st.expander("Score breakdown, skills & candidate evidence", expanded=(rank == 1)):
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
                matched = cand.get("matched_skills") or []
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
                related = cand.get("related_skills") or []
                st.markdown(f"**Related Skills ({len(related)})**")
                if related:
                    for item in related:
                        st.markdown(f"- **{item['job_skill']}** — {item['reason']}")
                else:
                    st.caption("None")

            with col_miss:
                missing = cand.get("missing_skills") or []
                st.markdown(f"**Missing Skills ({len(missing)})**")
                if missing:
                    for sk in missing:
                        st.markdown(f"- {sk}")
                else:
                    st.caption("None")

            st.markdown(f"**Summary:** {profile.get('summary', '')}")
            verified = profile.get("skills") or []
            if verified:
                quotes = ", ".join(f"{s['name']}" for s in verified)
                st.caption(f"Verified resume skills: {quotes}")
            redacted = profile.get("redacted_categories") or []
            if redacted:
                st.caption(
                    f"Redacted personal/contact fields before matching: {', '.join(redacted)}."
                )


def _get_sample_jobs_cached(api_client: BackendAPIClient) -> list[dict[str, Any]]:
    cache_url = st.session_state.get("sample_jobs_url")
    if (
        cache_url == api_client.config.backend_url
        and isinstance(st.session_state.get("sample_jobs_list"), list)
        and st.session_state["sample_jobs_list"]
    ):
        return st.session_state["sample_jobs_list"]
    jobs = api_client.get_sample_jobs()
    st.session_state["sample_jobs_list"] = jobs
    st.session_state["sample_jobs_url"] = api_client.config.backend_url
    return jobs


def render_recruiter_view(
    api_client: BackendAPIClient,
    health: dict[str, Any] | None,
) -> None:
    """Render Recruiter Mode UI for job review and multi-PDF resume ranking."""
    st.header("Recruiter Mode — Multi-Resume Screening")
    st.write(
        "Select a sample job or paste a job description, review extracted skills, "
        "and upload multiple fictional PDF resumes to rank candidates."
    )

    limits = (health or {}).get("limits") or {}
    max_mb = limits.get("max_file_size_mb", 5)
    max_files = limits.get("max_files_per_batch", 10)
    max_chars = limits.get("max_text_chars", 50000)

    st.info(
        f"**Privacy & Limits:** Resume and job text is sent to Google Gemini for processing — "
        f"**do not upload real personal resumes on the free tier**. Max files per batch: **{max_files}** · "
        f"Max PDF size: **{max_mb} MB** each · Max pasted job text: **{max_chars:,} chars**."
    )

    # --- Step 1: Select or extract job ---
    st.subheader("1. Select or Paste Job Description")
    job_source = st.radio(
        "Job input source",
        options=["Pick a Sample Job", "Paste Job Description"],
        horizontal=True,
        key="recruiter_job_source",
    )

    selected_job: dict[str, Any] | None = None

    if job_source == "Pick a Sample Job":
        try:
            sample_jobs = _get_sample_jobs_cached(api_client)
        except BackendAPIError as exc:
            st.error(f"**{exc.code}:** {exc.message}")
            return

        if not sample_jobs:
            st.warning("No sample jobs were returned by the backend.")
            return

        labels = [
            f"{j['title']} — {j['company']} ({j['experience_level']})"
            for j in sample_jobs
        ]
        chosen_idx = st.selectbox(
            "Choose one of the 10 built-in sample jobs",
            options=list(range(len(sample_jobs))),
            format_func=lambda idx: labels[idx],
            key="recruiter_sample_job_idx",
        )
        raw_job = sample_jobs[chosen_idx]
        selected_job = {
            "id": raw_job["id"],
            "title": raw_job["title"],
            "company": raw_job["company"],
            "experience_level": raw_job["experience_level"],
            "description": raw_job["description"],
            "required_skills": list(raw_job["required_skills"]),
            "preferred_skills": list(raw_job.get("preferred_skills") or []),
            "source": "sample",
        }
    else:
        jd_text = st.text_area(
            "Paste job description",
            height=180,
            placeholder="Paste a fictional job description with required and preferred skills...",
            key="recruiter_jd_textarea",
        )
        extract_clicked = st.button(
            "Extract & Review Job Skills",
            key="recruiter_extract_jd_btn",
        )
        jd_sig = hashlib.sha256(
            (api_client.config.backend_url + "\x00" + jd_text).encode("utf-8")
        ).hexdigest()

        if st.session_state.get("recruiter_jd_sig") != jd_sig:
            st.session_state.pop("recruiter_extracted_job", None)

        if extract_clicked:
            if not jd_text.strip():
                st.error("Please paste a job description before extracting skills.")
            elif len(jd_text) > max_chars:
                st.error(f"Job description exceeds the {max_chars:,} character limit.")
            else:
                with st.status("Extracting required and preferred skills...", expanded=False) as status:
                    try:
                        extracted = api_client.extract_job(job_description=jd_text)
                        st.session_state["recruiter_extracted_job"] = {
                            "id": None,
                            "title": extracted["title"],
                            "company": extracted.get("company"),
                            "experience_level": extracted["experience_level"],
                            "description": extracted["description"],
                            "required_skills": list(extracted.get("required_skills") or []),
                            "preferred_skills": list(extracted.get("preferred_skills") or []),
                            "source": "custom",
                        }
                        st.session_state["recruiter_jd_sig"] = jd_sig
                        status.update(label="Job skills extracted!", state="complete")
                    except BackendAPIError as exc:
                        status.update(label="Skill extraction failed", state="error")
                        st.error(f"**{exc.code}:** {exc.message}")
                        return

        selected_job = st.session_state.get("recruiter_extracted_job")

    if not selected_job:
        st.caption("Empty state: extract skills from a pasted job description (or pick a sample job) to continue.")
        return

    # --- Step 2: Review extracted skills ---
    st.subheader("2. Review Required & Preferred Skills")
    job_key_suffix = selected_job.get("id") or st.session_state.get("recruiter_jd_sig", "custom")
    with st.container(border=True):
        st.markdown(
            f"**{selected_job['title']}** · {selected_job['experience_level']}"
            + (f" · {selected_job['company']}" if selected_job.get("company") else "")
        )
        st.write(selected_job["description"])

        col_req, col_pref = st.columns(2)
        req_text = col_req.text_input(
            "Required skills (comma-separated, reviewed before scoring)",
            value=", ".join(selected_job["required_skills"]),
            key=f"recruiter_req_skills_{job_key_suffix}",
        )
        pref_text = col_pref.text_input(
            "Preferred skills (comma-separated, optional)",
            value=", ".join(selected_job["preferred_skills"]),
            key=f"recruiter_pref_skills_{job_key_suffix}",
        )

    reviewed_required = _parse_skill_csv(req_text)
    reviewed_preferred = _parse_skill_csv(pref_text)

    if not reviewed_required:
        st.warning(
            "At least one required skill is needed before screening. "
            "Please add required skills or provide a clearer job description."
        )

    reviewed_job_spec = {
        "id": selected_job.get("id"),
        "title": selected_job["title"],
        "company": selected_job.get("company"),
        "experience_level": selected_job["experience_level"],
        "description": selected_job["description"],
        "required_skills": reviewed_required,
        "preferred_skills": reviewed_preferred,
    }

    # --- Step 3: Upload PDF resumes & screen ---
    st.subheader("3. Upload PDF Resumes & Screen Candidates")
    uploaded_files = st.file_uploader(
        f"Upload up to {max_files} PDF resumes",
        type=["pdf"],
        accept_multiple_files=True,
        key="recruiter_pdf_uploader",
    )

    col_run, col_clear = st.columns([2, 1])
    screen_clicked = col_run.button(
        "Screen & Rank Candidates",
        type="primary",
        use_container_width=True,
        key="recruiter_screen_btn",
    )
    if col_clear.button("Clear Screening Results", use_container_width=True, key="recruiter_clear_btn"):
        st.session_state.pop("recruiter_result", None)
        st.session_state.pop("recruiter_cache", None)
        st.session_state.pop("recruiter_active_key", None)
        st.rerun()

    file_payloads: list[tuple[str, bytes]] = []
    if uploaded_files:
        for uf in uploaded_files:
            file_payloads.append((uf.name, uf.getvalue()))

    current_screen_key: str | None = None
    if file_payloads and reviewed_required:
        current_screen_key = _compute_screen_cache_key(
            reviewed_job_spec,
            file_payloads,
            health,
            api_client.config.backend_url,
        )

    if st.session_state.get("recruiter_active_key") != current_screen_key:
        st.session_state.pop("recruiter_result", None)

    if screen_clicked:
        if not reviewed_required:
            st.error("Cannot score without required skills. Add required skills or refine the job description.")
            return
        if not file_payloads:
            st.error("Please upload at least one PDF resume.")
            return
        if len(file_payloads) > max_files:
            st.error(f"Too many files selected ({len(file_payloads)}). Maximum allowed is {max_files} PDFs.")
            return

        cache: dict[str, dict[str, Any]] = st.session_state.setdefault("recruiter_cache", {})
        if current_screen_key and current_screen_key in cache:
            st.session_state["recruiter_result"] = cache[current_screen_key]
            st.session_state["recruiter_active_key"] = current_screen_key
            st.caption("Loaded cached screening results from your current browser session.")
        else:
            with st.status(
                f"Screening {len(file_payloads)} uploaded PDF(s) via backend...",
                expanded=True,
            ) as status:
                try:
                    st.write("Parsing PDFs, extracting skills, computing embeddings, and ranking...")
                    result = api_client.screen_resumes(reviewed_job_spec, file_payloads)
                    status.update(label="Screening complete!", state="complete", expanded=False)
                except BackendAPIError as exc:
                    status.update(label="Screening failed", state="error", expanded=False)
                    st.error(f"**{exc.code}:** {exc.message}")
                    return

            if current_screen_key:
                cache[current_screen_key] = result
                st.session_state["recruiter_active_key"] = current_screen_key
            st.session_state["recruiter_result"] = result

    result = st.session_state.get("recruiter_result")
    if not result:
        st.caption("Empty state: upload PDF resumes above and click Screen & Rank Candidates.")
        return

    disclaimers = result.get("disclaimers") or {}
    st.info(
        f"**Human Decision Required:** {disclaimers.get('human_decision_notice', 'A human makes the hiring decision. This tool never auto-rejects anyone.')}"
    )

    failed_files = result.get("failed_files") or []
    if failed_files:
        st.subheader(f"Failed / Unreadable Files ({len(failed_files)})")
        for failed in failed_files:
            st.error(
                f"**{failed.get('filename', 'file.pdf')}** failed (`{failed.get('error_code', 'ERROR')}`): "
                f"{failed.get('message', 'Could not process file.')} *(Shown as failed, not scored as 0.)*"
            )

    ranked = result.get("ranked_candidates") or []
    st.subheader(f"Ranked Candidates ({len(ranked)} valid of {result.get('total_uploaded', len(ranked))})")
    if not ranked:
        st.warning("No valid PDF resumes could be scored in this batch.")
    else:
        for idx, cand in enumerate(ranked, start=1):
            _render_candidate_card(idx, cand)

    st.divider()
    st.caption(
        f"**Important Notices:** {disclaimers.get('not_hiring_probability', '')} "
        f"{disclaimers.get('pii_anonymity_notice', '')}"
    )
