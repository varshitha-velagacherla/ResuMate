"""Deterministic skill matching, quote verification, and scoring calculations."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Sequence

from .config import PROVISIONAL_COSINE_HIGH, PROVISIONAL_COSINE_LOW, Settings
from .gemini_client import GeminiClient
from .parser import ParsedInput, parse_pdf_bytes
from .schemas import (
    AppError,
    CandidateJobMatchItem,
    CandidateMatchResponse,
    CandidateProfileSummary,
    DisclaimersPayload,
    ExtractedSkill,
    FailedResumeItem,
    JobSpecInput,
    MatchedSkillItem,
    RecruiterScreenResponse,
    RecruiterSuggestion,
    RelatedSkillEvidence,
    RelatedSkillItem,
    ResumeProfile,
    SampleJob,
    ScoreBreakdown,
    ScreenedCandidateItem,
    VerifiedSkillDisplay,
)

SKILL_EXACT_CREDIT = 1.0
SKILL_RELATED_CREDIT = 0.7
SKILL_MISSING_CREDIT = 0.0

SKILL_ALIASES: dict[str, str] = {
    "js": "javascript",
    "javascript": "javascript",
    "ts": "typescript",
    "typescript": "typescript",
    "py": "python",
    "python": "python",
    "postgres": "postgresql",
    "postgresql": "postgresql",
    "k8s": "kubernetes",
    "kubernetes": "kubernetes",
    "reactjs": "react",
    "react.js": "react",
    "react js": "react",
    "react": "react",
    "nextjs": "next.js",
    "next.js": "next.js",
    "next js": "next.js",
    "vuejs": "vue",
    "vue.js": "vue",
    "vue js": "vue",
    "vue": "vue",
    "nodejs": "node.js",
    "node.js": "node.js",
    "node js": "node.js",
    "golang": "go",
    "go": "go",
    "csharp": "c#",
    "c#": "c#",
    "cpp": "c++",
    "c++": "c++",
    "aws": "aws",
    "amazon web services": "aws",
    "gcp": "gcp",
    "google cloud": "gcp",
    "google cloud platform": "gcp",
    "ci/cd": "ci/cd",
    "ci cd": "ci/cd",
    "continuous integration / continuous deployment": "ci/cd",
    "continuous integration and continuous deployment": "ci/cd",
    "rest api": "rest apis",
    "rest apis": "rest apis",
    "restful api": "rest apis",
    "restful apis": "rest apis",
    "seo": "seo",
    "search engine optimization": "seo",
    "search engine optimization (seo)": "seo",
    "sem": "paid search (sem)",
    "paid search": "paid search (sem)",
    "paid search (sem)": "paid search (sem)",
    "search engine marketing": "paid search (sem)",
    "search engine marketing (sem)": "paid search (sem)",
    "cro": "conversion rate optimization",
    "conversion rate optimization": "conversion rate optimization",
    "conversion rate optimization (cro)": "conversion rate optimization",
    "ats": "applicant tracking systems",
    "applicant tracking system": "applicant tracking systems",
    "applicant tracking systems": "applicant tracking systems",
    "wcag": "accessibility (wcag)",
    "accessibility (wcag)": "accessibility (wcag)",
    "wcag accessibility": "accessibility (wcag)",
    "ui/ux": "ui/ux design",
    "ui / ux": "ui/ux design",
    "ui/ux design": "ui/ux design",
    "a/b testing": "a/b testing",
    "ab testing": "a/b testing",
    "split testing": "a/b testing",
    "iam": "iam security",
    "iam security": "iam security",
    "identity and access management": "iam security",
    "excel": "excel",
    "microsoft excel": "excel",
    "spark": "apache spark",
    "apache spark": "apache spark",
    "airflow": "airflow",
    "apache airflow": "airflow",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "scikit-learn": "scikit-learn",
    "automated testing": "automated testing",
    "test automation": "automated testing",
    "ga4": "google analytics",
    "google analytics": "google analytics",
}


def normalize_for_quote_check(text: str) -> str:
    """Normalize case and collapse whitespace for verbatim quote existence checks."""
    return re.sub(r"\s+", " ", text).strip().casefold()


def quote_exists_in_text(quote: str, source_text: str) -> bool:
    """Return True if a non-trivial supporting quote exists in source_text."""
    norm_quote = normalize_for_quote_check(quote)
    if len(norm_quote) < 2:
        return False
    norm_source = normalize_for_quote_check(source_text)
    return norm_quote in norm_source


def verify_resume_skills(
    skills: Sequence[ExtractedSkill],
    scrubbed_resume_text: str,
) -> tuple[list[ExtractedSkill], list[str]]:
    """Keep only skills whose supporting quote exists in the resume AND supports the skill."""
    verified: list[ExtractedSkill] = []
    rejected: list[str] = []
    seen_verified: set[str] = set()

    for skill in skills:
        quote_ok = quote_exists_in_text(skill.supporting_quote, scrubbed_resume_text)
        if skill.quote_supports_skill and quote_ok:
            key = canonicalize_skill(skill.name)
            if key not in seen_verified:
                seen_verified.add(key)
                verified.append(skill)
        else:
            rejected.append(skill.name)

    return verified, rejected


def canonicalize_skill(skill_name: str) -> str:
    """Normalize a skill name using exact token cleanup and the reviewed alias map."""
    cleaned = re.sub(r"\s+", " ", skill_name).strip().casefold()
    return SKILL_ALIASES.get(cleaned, cleaned)


def _raw_normalized(skill_name: str) -> str:
    return re.sub(r"\s+", " ", skill_name).strip().casefold()


def match_exact_or_alias_skills(
    job_skills: Sequence[str],
    verified_skills: Sequence[ExtractedSkill],
) -> tuple[list[MatchedSkillItem], list[str]]:
    """Match job skills against verified resume skills using exact or reviewed aliases only."""
    resume_lookup: dict[str, ExtractedSkill] = {}
    for sk in verified_skills:
        canon = canonicalize_skill(sk.name)
        if canon not in resume_lookup:
            resume_lookup[canon] = sk

    matched: list[MatchedSkillItem] = []
    unmatched: list[str] = []

    for job_skill in job_skills:
        job_canon = canonicalize_skill(job_skill)
        if job_canon in resume_lookup:
            res_sk = resume_lookup[job_canon]
            match_type = (
                "exact"
                if _raw_normalized(job_skill) == _raw_normalized(res_sk.name)
                else "alias"
            )
            matched.append(
                MatchedSkillItem(
                    job_skill=job_skill,
                    matched_resume_skill=res_sk.name,
                    match_type=match_type,
                    supporting_quote=res_sk.supporting_quote,
                )
            )
        else:
            unmatched.append(job_skill)

    return matched, unmatched


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def clamp(value: float, low: float, high: float) -> float:
    """Clamp numeric value to [low, high]."""
    return max(low, min(high, value))


def compute_semantic_score(
    raw_cosine: float,
    cosine_low: float = PROVISIONAL_COSINE_LOW,
    cosine_high: float = PROVISIONAL_COSINE_HIGH,
) -> float:
    """Rescale cosine similarity to [0, 100] using provisional calibration bounds."""
    if cosine_high <= cosine_low:
        raise ValueError("cosine_high must be greater than cosine_low.")
    scaled = clamp((raw_cosine - cosine_low) / (cosine_high - cosine_low), 0.0, 1.0)
    return scaled * 100.0


def compute_scores(
    required_skills: Sequence[str],
    preferred_skills: Sequence[str],
    matched_job_skills: set[str],
    related_job_skills: set[str],
    raw_cosine: float,
    cosine_low: float = PROVISIONAL_COSINE_LOW,
    cosine_high: float = PROVISIONAL_COSINE_HIGH,
) -> ScoreBreakdown:
    """Calculate exact skill, semantic, and final scores in Python."""
    if not required_skills:
        raise AppError(
            code="MISSING_REQUIRED_SKILLS",
            message=(
                "Cannot score without required skills. Please provide a clearer job "
                "description that states required qualifications."
            ),
            status_code=422,
        )

    def _credit_for(skill: str) -> float:
        key = _raw_normalized(skill)
        if key in matched_job_skills:
            return SKILL_EXACT_CREDIT
        if key in related_job_skills:
            return SKILL_RELATED_CREDIT
        return SKILL_MISSING_CREDIT

    req_credits = sum(_credit_for(s) for s in required_skills)
    required_percent = (req_credits / len(required_skills)) * 100.0

    if preferred_skills:
        pref_credits = sum(_credit_for(s) for s in preferred_skills)
        preferred_percent: float | None = (pref_credits / len(preferred_skills)) * 100.0
        skill_score = 0.8 * required_percent + 0.2 * preferred_percent
    else:
        preferred_percent = None
        skill_score = required_percent

    semantic_score = compute_semantic_score(
        raw_cosine=raw_cosine,
        cosine_low=cosine_low,
        cosine_high=cosine_high,
    )
    final_score = 0.4 * semantic_score + 0.6 * skill_score

    return ScoreBreakdown(
        final_score=round(final_score, 2),
        semantic_score=round(semantic_score, 2),
        skill_score=round(skill_score, 2),
        required_percent=round(required_percent, 2),
        preferred_percent=round(preferred_percent, 2) if preferred_percent is not None else None,
        raw_cosine=round(raw_cosine, 6),
        cosine_low=cosine_low,
        cosine_high=cosine_high,
        calibration_note=(
            f"Provisional cosine bounds [{cosine_low:.2f}, {cosine_high:.2f}] calibrated on "
            "fictional sample pairs; score is an alignment aid, not a hiring probability."
        ),
    )


def recruiter_suggestion_for_score(final_score: float) -> RecruiterSuggestion:
    """Assign human-review recommendation category from Python-computed final_score."""
    if final_score >= 75.0:
        return "Recommend interview"
    if final_score >= 50.0:
        return "Review manually"
    return "Limited evidence of fit"


def format_job_for_embedding(job: JobSpecInput) -> str:
    """Format a job consistently for semantic similarity embedding."""
    parts = [f"{job.title} ({job.experience_level}).", job.description]
    if job.required_skills:
        parts.append(f"Required skills: {', '.join(job.required_skills)}.")
    if job.preferred_skills:
        parts.append(f"Preferred skills: {', '.join(job.preferred_skills)}.")
    return " ".join(parts)


@dataclass(frozen=True)
class PairEvaluation:
    """Internal complete evaluation result for one resume against one job."""

    job: JobSpecInput
    verified_skills: list[ExtractedSkill]
    rejected_skills: list[str]
    matched_skills: list[MatchedSkillItem]
    related_skills: list[RelatedSkillItem]
    missing_skills: list[str]
    score_breakdown: ScoreBreakdown


def evaluate_resume_against_job(
    scrubbed_resume_text: str,
    profile: ResumeProfile,
    job: JobSpecInput,
    resume_vector: Sequence[float],
    job_vector: Sequence[float],
    gemini_client: GeminiClient,
    cosine_low: float = PROVISIONAL_COSINE_LOW,
    cosine_high: float = PROVISIONAL_COSINE_HIGH,
) -> PairEvaluation:
    """Verify quotes, match skills, check related evidence, and compute final scores."""
    if not job.required_skills:
        raise AppError(
            code="MISSING_REQUIRED_SKILLS",
            message=(
                "Cannot score without required skills. Please provide a clearer job "
                "description that states required qualifications."
            ),
            status_code=422,
        )

    verified_skills, rejected_skills = verify_resume_skills(
        profile.skills, scrubbed_resume_text
    )
    all_job_skills = list(job.required_skills) + list(job.preferred_skills)
    matched_items, unmatched_skills = match_exact_or_alias_skills(
        all_job_skills, verified_skills
    )

    related_items: list[RelatedSkillItem] = []
    missing_skills: list[str] = []

    if unmatched_skills:
        verified_names = [s.name for s in verified_skills]
        evaluations: list[RelatedSkillEvidence] = gemini_client.evaluate_related_skills(
            scrubbed_resume_text=scrubbed_resume_text,
            verified_resume_skills=verified_names,
            unmatched_job_skills=unmatched_skills,
        )
        eval_by_skill = {_raw_normalized(ev.job_skill): ev for ev in evaluations}
        for skill in unmatched_skills:
            ev = eval_by_skill.get(_raw_normalized(skill))
            if ev is not None and ev.is_related:
                related_items.append(RelatedSkillItem(job_skill=skill, reason=ev.reason))
            else:
                missing_skills.append(skill)

    matched_set = {_raw_normalized(item.job_skill) for item in matched_items}
    related_set = {_raw_normalized(item.job_skill) for item in related_items}
    raw_cos = cosine_similarity(resume_vector, job_vector)

    breakdown = compute_scores(
        required_skills=job.required_skills,
        preferred_skills=job.preferred_skills,
        matched_job_skills=matched_set,
        related_job_skills=related_set,
        raw_cosine=raw_cos,
        cosine_low=cosine_low,
        cosine_high=cosine_high,
    )

    return PairEvaluation(
        job=job,
        verified_skills=verified_skills,
        rejected_skills=rejected_skills,
        matched_skills=matched_items,
        related_skills=related_items,
        missing_skills=missing_skills,
        score_breakdown=breakdown,
    )


def build_disclaimers(*, include_human_decision: bool = False) -> DisclaimersPayload:
    """Create required transparency and safety disclaimers."""
    return DisclaimersPayload(
        not_hiring_probability=(
            "Scores measure skill and text alignment only; a score is not a probability of being hired."
        ),
        pii_anonymity_notice=(
            "Detectable contact and demographic details were removed before embedding and matching. "
            "This reduces exposure but does not eliminate bias or guarantee anonymity."
        ),
        ai_privacy_notice=(
            "Submitted text is sent to Google Gemini for processing. Do not upload real personal resumes "
            "on the free tier."
        ),
        human_decision_notice=(
            "A human makes the hiring decision. Suggestions are advisory only and this system never "
            "auto-rejects any candidate."
            if include_human_decision
            else None
        ),
    )


def _eval_with_related_map(
    job: JobSpecInput,
    verified_skills: list[ExtractedSkill],
    rejected_skills: list[str],
    related_map: dict[str, RelatedSkillEvidence],
    resume_vector: Sequence[float],
    job_vector: Sequence[float],
    cosine_low: float,
    cosine_high: float,
) -> PairEvaluation:
    all_job_skills = list(job.required_skills) + list(job.preferred_skills)
    matched_items, unmatched = match_exact_or_alias_skills(all_job_skills, verified_skills)

    related_items: list[RelatedSkillItem] = []
    missing_skills: list[str] = []
    for skill in unmatched:
        ev = related_map.get(_raw_normalized(skill))
        if ev is not None and ev.is_related:
            related_items.append(RelatedSkillItem(job_skill=skill, reason=ev.reason))
        else:
            missing_skills.append(skill)

    matched_set = {_raw_normalized(m.job_skill) for m in matched_items}
    related_set = {_raw_normalized(r.job_skill) for r in related_items}
    raw_cos = cosine_similarity(resume_vector, job_vector)

    breakdown = compute_scores(
        required_skills=job.required_skills,
        preferred_skills=job.preferred_skills,
        matched_job_skills=matched_set,
        related_job_skills=related_set,
        raw_cosine=raw_cos,
        cosine_low=cosine_low,
        cosine_high=cosine_high,
    )
    return PairEvaluation(
        job=job,
        verified_skills=verified_skills,
        rejected_skills=rejected_skills,
        matched_skills=matched_items,
        related_skills=related_items,
        missing_skills=missing_skills,
        score_breakdown=breakdown,
    )


def match_candidate_against_jobs(
    parsed_resume: ParsedInput,
    jobs: Sequence[SampleJob],
    gemini_client: GeminiClient,
    settings: Settings,
    top_k: int = 5,
) -> CandidateMatchResponse:
    """Run candidate profiling, batch embedding, skill matching, and top-K ranking."""
    profile = gemini_client.extract_resume_profile(parsed_resume.scrubbed_text)
    verified_skills, rejected_skills = verify_resume_skills(
        profile.skills, parsed_resume.scrubbed_text
    )

    job_specs = [
        JobSpecInput(
            id=j.id,
            title=j.title,
            company=j.company,
            experience_level=j.experience_level,
            description=j.description,
            required_skills=j.required_skills,
            preferred_skills=j.preferred_skills,
        )
        for j in jobs
    ]

    all_texts = [parsed_resume.scrubbed_text] + [
        format_job_for_embedding(js) for js in job_specs
    ]
    vectors = gemini_client.embed_texts(all_texts)
    resume_vector = vectors[0]
    job_vectors = vectors[1:]

    # Collect unique unmatched skills across all 10 jobs so we evaluate relatedness in 1 call.
    unique_unmatched: list[str] = []
    seen_unmatched: set[str] = set()
    for js in job_specs:
        _, unmatched = match_exact_or_alias_skills(
            list(js.required_skills) + list(js.preferred_skills), verified_skills
        )
        for sk in unmatched:
            key = _raw_normalized(sk)
            if key not in seen_unmatched:
                seen_unmatched.add(key)
                unique_unmatched.append(sk)

    related_map: dict[str, RelatedSkillEvidence] = {}
    if unique_unmatched:
        evaluations = gemini_client.evaluate_related_skills(
            scrubbed_resume_text=parsed_resume.scrubbed_text,
            verified_resume_skills=[s.name for s in verified_skills],
            unmatched_job_skills=unique_unmatched,
        )
        related_map = {_raw_normalized(ev.job_skill): ev for ev in evaluations}

    pair_evals: list[PairEvaluation] = []
    for js, j_vec in zip(job_specs, job_vectors):
        pair_evals.append(
            _eval_with_related_map(
                job=js,
                verified_skills=verified_skills,
                rejected_skills=rejected_skills,
                related_map=related_map,
                resume_vector=resume_vector,
                job_vector=j_vec,
                cosine_low=settings.semantic_cosine_low,
                cosine_high=settings.semantic_cosine_high,
            )
        )

    pair_evals.sort(
        key=lambda ev: (
            -ev.score_breakdown.final_score,
            -ev.score_breakdown.skill_score,
            ev.job.id or ev.job.title,
        )
    )
    top_evals = pair_evals[:top_k]

    match_contexts = [
        {
            "job_id": ev.job.id or f"job-{idx}",
            "job_title": ev.job.title,
            "job_description": ev.job.description,
            "final_score": ev.score_breakdown.final_score,
            "matched_skills": [m.job_skill for m in ev.matched_skills],
            "related_skills": [r.job_skill for r in ev.related_skills],
            "missing_skills": ev.missing_skills,
        }
        for idx, ev in enumerate(top_evals)
    ]
    explanations = gemini_client.explain_candidate_matches_batch(
        candidate_role=profile.role_title,
        candidate_summary=profile.summary,
        match_contexts=match_contexts,
    )

    match_items: list[CandidateJobMatchItem] = []
    for idx, ev in enumerate(top_evals):
        job_id = ev.job.id or f"job-{idx}"
        exp = explanations.get(job_id)
        weak_match = (
            ev.score_breakdown.final_score < 50.0
            or ev.score_breakdown.required_percent < 40.0
        )
        if exp is not None:
            why_it_fits = exp.why_it_fits
            what_to_learn = exp.what_to_learn
        else:
            why_it_fits = (
                f"Matched {len(ev.matched_skills)} skills directly and {len(ev.related_skills)} related skills."
                if not weak_match
                else "Limited alignment with the required skills for this role."
            )
            what_to_learn = ev.missing_skills[:5]

        weak_note = (
            "Weak match: several core required skills are missing or only partially evidenced."
            if weak_match
            else None
        )
        match_items.append(
            CandidateJobMatchItem(
                job_id=job_id,
                title=ev.job.title,
                company=ev.job.company or "Fictional Company",
                experience_level=ev.job.experience_level,
                final_score=ev.score_breakdown.final_score,
                score_breakdown=ev.score_breakdown,
                matched_skills=ev.matched_skills,
                related_skills=ev.related_skills,
                missing_skills=ev.missing_skills,
                why_it_fits=why_it_fits,
                what_to_learn=what_to_learn,
                weak_match=weak_match,
                weak_match_note=weak_note,
            )
        )

    return CandidateMatchResponse(
        profile=CandidateProfileSummary(
            role_title=profile.role_title,
            experience_level=profile.experience_level,
            summary=profile.summary,
            skills=[
                VerifiedSkillDisplay(name=s.name, supporting_quote=s.supporting_quote)
                for s in verified_skills
            ],
            rejected_skills=rejected_skills,
            redacted_categories=parsed_resume.redacted_categories,
        ),
        matches=match_items,
        total_jobs_compared=len(jobs),
        disclaimers=build_disclaimers(include_human_decision=False),
    )


_GLOBAL_ABORT_CODES = {
    "INVALID_API_KEY",
    "RATE_LIMITED",
    "UPSTREAM_UNAVAILABLE",
    "UPSTREAM_NETWORK_ERROR",
}


def screen_resumes_for_job(
    job: JobSpecInput,
    uploaded_files: Sequence[tuple[str, bytes]],
    gemini_client: GeminiClient,
    settings: Settings,
) -> RecruiterScreenResponse:
    """Parse, score, and rank multiple uploaded PDF resumes against one job."""
    if not job.required_skills:
        raise AppError(
            code="MISSING_REQUIRED_SKILLS",
            message=(
                "Cannot score without required skills. Please review the job or provide "
                "a clearer job description."
            ),
            status_code=422,
        )

    if not uploaded_files:
        raise AppError(
            code="EMPTY_INPUT",
            message="Please upload at least one PDF resume to screen.",
            status_code=400,
        )

    if len(uploaded_files) > settings.max_files_per_batch:
        raise AppError(
            code="TOO_MANY_FILES",
            message=f"You can upload at most {settings.max_files_per_batch} PDF resumes at once.",
            status_code=400,
            details={"max_files_per_batch": settings.max_files_per_batch, "uploaded": len(uploaded_files)},
        )

    parsed_valid: list[tuple[str, ParsedInput]] = []
    failed_files: list[FailedResumeItem] = []

    for filename, data in uploaded_files:
        safe_name = filename or "unnamed.pdf"
        try:
            parsed = parse_pdf_bytes(
                data=data,
                filename=safe_name,
                max_file_size_bytes=settings.max_file_size_bytes,
                max_text_chars=settings.max_text_chars,
            )
            gemini_client.count_embedding_tokens(parsed.scrubbed_text)
            parsed_valid.append((safe_name, parsed))
        except AppError as exc:
            if exc.code in _GLOBAL_ABORT_CODES:
                raise
            failed_files.append(
                FailedResumeItem(
                    filename=safe_name,
                    error_code=exc.code,
                    message=exc.message,
                )
            )

    if not parsed_valid:
        return RecruiterScreenResponse(
            job=job,
            ranked_candidates=[],
            failed_files=failed_files,
            total_uploaded=len(uploaded_files),
            disclaimers=build_disclaimers(include_human_decision=True),
        )

    texts_to_embed = [format_job_for_embedding(job)] + [
        parsed.scrubbed_text for _, parsed in parsed_valid
    ]
    vectors = gemini_client.embed_texts(texts_to_embed)
    job_vector = vectors[0]
    resume_vectors = vectors[1:]

    candidates_raw: list[tuple[str, ParsedInput, ResumeProfile, PairEvaluation, RecruiterSuggestion]] = []
    for (filename, parsed), res_vec in zip(parsed_valid, resume_vectors):
        try:
            profile = gemini_client.extract_resume_profile(parsed.scrubbed_text)
            pair_eval = evaluate_resume_against_job(
                scrubbed_resume_text=parsed.scrubbed_text,
                profile=profile,
                job=job,
                resume_vector=res_vec,
                job_vector=job_vector,
                gemini_client=gemini_client,
                cosine_low=settings.semantic_cosine_low,
                cosine_high=settings.semantic_cosine_high,
            )
            suggestion = recruiter_suggestion_for_score(pair_eval.score_breakdown.final_score)
            candidates_raw.append((filename, parsed, profile, pair_eval, suggestion))
        except AppError as exc:
            if exc.code in _GLOBAL_ABORT_CODES:
                raise
            failed_files.append(
                FailedResumeItem(
                    filename=filename,
                    error_code=exc.code,
                    message=exc.message,
                )
            )

    candidates_raw.sort(
        key=lambda item: (
            -item[3].score_breakdown.final_score,
            -item[3].score_breakdown.skill_score,
            item[0].casefold(),
        )
    )

    explanation_contexts = [
        {
            "candidate_key": f"cand-{idx}",
            "filename": filename,
            "role_title": profile.role_title,
            "summary": profile.summary,
            "final_score": ev.score_breakdown.final_score,
            "suggestion": suggestion,
            "matched_skills": [m.job_skill for m in ev.matched_skills],
            "related_skills": [r.job_skill for r in ev.related_skills],
            "missing_skills": ev.missing_skills,
        }
        for idx, (filename, _parsed, profile, ev, suggestion) in enumerate(candidates_raw)
    ]
    explanations = gemini_client.explain_recruiter_candidates_batch(
        job_title=job.title,
        candidate_contexts=explanation_contexts,
    )

    ranked_candidates: list[ScreenedCandidateItem] = []
    for idx, (filename, parsed, profile, ev, suggestion) in enumerate(candidates_raw):
        key = f"cand-{idx}"
        exp = explanations.get(key)
        reasons = (
            exp.reasons
            if exp is not None
            else [
                f"Matched {len(ev.matched_skills)} required/preferred skills directly.",
                f"Computed alignment score is {ev.score_breakdown.final_score:.1f}/100.",
            ]
        )
        ranked_candidates.append(
            ScreenedCandidateItem(
                filename=filename,
                profile=CandidateProfileSummary(
                    role_title=profile.role_title,
                    experience_level=profile.experience_level,
                    summary=profile.summary,
                    skills=[
                        VerifiedSkillDisplay(name=s.name, supporting_quote=s.supporting_quote)
                        for s in ev.verified_skills
                    ],
                    rejected_skills=ev.rejected_skills,
                    redacted_categories=parsed.redacted_categories,
                ),
                final_score=ev.score_breakdown.final_score,
                score_breakdown=ev.score_breakdown,
                matched_skills=ev.matched_skills,
                related_skills=ev.related_skills,
                missing_skills=ev.missing_skills,
                suggestion=suggestion,
                suggestion_reasons=reasons,
            )
        )

    return RecruiterScreenResponse(
        job=job,
        ranked_candidates=ranked_candidates,
        failed_files=failed_files,
        total_uploaded=len(uploaded_files),
        disclaimers=build_disclaimers(include_human_decision=True),
    )
