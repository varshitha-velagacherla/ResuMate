"""Pydantic schemas for backend requests, responses, and errors."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class ErrorDetail(BaseModel):
    """Structured error payload returned for all API failures."""

    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    """Top-level error envelope."""

    error: ErrorDetail


class AppError(Exception):
    """Application-level error with a safe structured payload."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 400,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details or {}


class LimitsInfo(BaseModel):
    """Enforced upload and input limits exposed by health check."""

    max_file_size_mb: int
    max_files_per_batch: int
    max_text_chars: int
    max_embedding_tokens: int


class HealthResponse(BaseModel):
    """Health check response without any sensitive configuration values."""

    status: str
    api_key_configured: bool
    text_model: str
    embedding_model: str
    embedding_dimensions: int
    limits: LimitsInfo
    message: str | None = None


ExperienceLevel = Literal["Entry-Level", "Mid-Level", "Senior", "Lead"]


class SampleJob(BaseModel):
    """Schema for a single built-in sample job posting."""

    id: str = Field(..., min_length=3, max_length=80)
    title: str = Field(..., min_length=3, max_length=120)
    company: str = Field(..., min_length=2, max_length=120)
    experience_level: ExperienceLevel
    description: str = Field(..., min_length=40, max_length=4000)
    required_skills: list[str] = Field(..., min_length=4, max_length=8)
    preferred_skills: list[str] = Field(default_factory=list, max_length=8)

    @field_validator("id", "title", "company", "description")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned

    @field_validator("required_skills", "preferred_skills")
    @classmethod
    def _clean_skill_list(cls, skills: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for skill in skills:
            item = skill.strip()
            if not item:
                raise ValueError("Skill entries must not be blank.")
            key = item.casefold()
            if key in seen:
                raise ValueError(f"Duplicate skill entry: {item}")
            seen.add(key)
            cleaned.append(item)
        return cleaned

    @model_validator(mode="after")
    def _no_overlap_between_required_and_preferred(self) -> SampleJob:
        req = {s.casefold() for s in self.required_skills}
        pref = {s.casefold() for s in self.preferred_skills}
        overlap = req & pref
        if overlap:
            raise ValueError(
                f"Skills cannot appear in both required and preferred: {sorted(overlap)}"
            )
        return self


class SampleJobsCatalog(BaseModel):
    """Schema for backend/data/jobs.json containing exactly 10 sample jobs."""

    jobs: list[SampleJob] = Field(..., min_length=10, max_length=10)

    @model_validator(mode="after")
    def _unique_job_ids(self) -> SampleJobsCatalog:
        ids = [job.id for job in self.jobs]
        if len(ids) != len(set(ids)):
            raise ValueError("Sample job IDs must be unique.")
        return self


class ExtractedSkill(BaseModel):
    """A single skill extracted from a resume along with quote verification."""

    name: str = Field(..., min_length=1, max_length=100)
    supporting_quote: str = Field(..., min_length=1, max_length=500)
    quote_supports_skill: bool = Field(
        ...,
        description="True only if the verbatim quote genuinely demonstrates experience or knowledge of the skill.",
    )
    verification_reason: str = Field(..., min_length=3, max_length=300)

    @field_validator("name", "supporting_quote", "verification_reason")
    @classmethod
    def _strip_fields(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Extracted skill fields must not be blank.")
        return cleaned


class ResumeProfile(BaseModel):
    """Structured candidate profile extracted from a resume."""

    role_title: str = Field(..., min_length=2, max_length=120)
    experience_level: ExperienceLevel
    summary: str = Field(..., min_length=10, max_length=1000)
    skills: list[ExtractedSkill] = Field(default_factory=list)

    @field_validator("role_title", "summary")
    @classmethod
    def _strip_profile_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Profile fields must not be blank.")
        return cleaned


class ExtractedJobProfile(BaseModel):
    """Structured job requirements extracted from a pasted job description."""

    title: str = Field(..., min_length=2, max_length=120)
    experience_level: ExperienceLevel
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    summary: str = Field(..., min_length=10, max_length=1000)

    @field_validator("title", "summary")
    @classmethod
    def _strip_job_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Job profile fields must not be blank.")
        return cleaned

    @field_validator("required_skills", "preferred_skills")
    @classmethod
    def _dedupe_skills(cls, skills: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for skill in skills:
            item = skill.strip()
            if not item:
                continue
            key = item.casefold()
            if key not in seen:
                seen.add(key)
                cleaned.append(item)
        return cleaned


class RelatedSkillEvidence(BaseModel):
    """Gemini evaluation of whether an unmatched job skill has related resume evidence."""

    job_skill: str = Field(..., min_length=1, max_length=120)
    is_related: bool
    reason: str = Field(..., min_length=3, max_length=300)


class RelatedSkillBatchResponse(BaseModel):
    """Structured batch of related-skill evaluations."""

    evaluations: list[RelatedSkillEvidence] = Field(default_factory=list)


class CandidateMatchExplanation(BaseModel):
    """Grounded explanation for why a job fits and what skills to learn next."""

    why_it_fits: str = Field(..., min_length=10, max_length=600)
    what_to_learn: list[str] = Field(default_factory=list, max_length=8)


class RecruiterSuggestionExplanation(BaseModel):
    """Grounded bullet reasons supporting a recruiter review suggestion."""

    reasons: list[str] = Field(..., min_length=1, max_length=5)


class MatchedSkillItem(BaseModel):
    """Job skill matched via exact or reviewed alias match."""

    job_skill: str
    matched_resume_skill: str
    match_type: Literal["exact", "alias"]
    supporting_quote: str


class RelatedSkillItem(BaseModel):
    """Job skill credited as related (0.7) with supporting reason."""

    job_skill: str
    reason: str


class ScoreBreakdown(BaseModel):
    """Detailed transparent breakdown of Python-computed scores."""

    final_score: float
    semantic_score: float
    skill_score: float
    required_percent: float
    preferred_percent: float | None = None
    raw_cosine: float
    cosine_low: float
    cosine_high: float
    calibration_note: str


RecruiterSuggestion = Literal[
    "Recommend interview",
    "Review manually",
    "Limited evidence of fit",
]


class JobSpecInput(BaseModel):
    """Unified job representation used for matching & recruiter screening."""

    id: str | None = None
    title: str = Field(..., min_length=2, max_length=120)
    company: str | None = None
    experience_level: ExperienceLevel
    description: str = Field(..., min_length=20, max_length=6000)
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)


class JobsListResponse(BaseModel):
    """Response payload for GET /api/v1/jobs."""

    jobs: list[SampleJob]


class VerifiedSkillDisplay(BaseModel):
    """Verified resume skill shown in candidate and recruiter views."""

    name: str
    supporting_quote: str


class CandidateProfileSummary(BaseModel):
    """Sanitized candidate profile returned by candidate and recruiter flows."""

    role_title: str
    experience_level: ExperienceLevel
    summary: str
    skills: list[VerifiedSkillDisplay]
    rejected_skills: list[str] = Field(default_factory=list)
    redacted_categories: list[str] = Field(default_factory=list)


class CandidateMatchExplanationItem(BaseModel):
    """Single job explanation inside a batched candidate explanation response."""

    job_id: str
    why_it_fits: str = Field(..., min_length=10, max_length=600)
    what_to_learn: list[str] = Field(default_factory=list, max_length=8)


class CandidateMatchExplanationBatch(BaseModel):
    """Batched grounded explanations for top candidate job matches."""

    items: list[CandidateMatchExplanationItem]


class CandidateJobMatchItem(BaseModel):
    """One ranked job recommendation returned to the candidate."""

    job_id: str
    title: str
    company: str
    experience_level: ExperienceLevel
    final_score: float
    score_breakdown: ScoreBreakdown
    matched_skills: list[MatchedSkillItem]
    related_skills: list[RelatedSkillItem]
    missing_skills: list[str]
    why_it_fits: str
    what_to_learn: list[str]
    weak_match: bool
    weak_match_note: str | None = None


class DisclaimersPayload(BaseModel):
    """Standard safety and transparency disclaimers returned with results."""

    not_hiring_probability: str
    pii_anonymity_notice: str
    ai_privacy_notice: str
    human_decision_notice: str | None = None


class CandidateMatchResponse(BaseModel):
    """Response payload for POST /api/v1/candidate/match."""

    profile: CandidateProfileSummary
    matches: list[CandidateJobMatchItem]
    total_jobs_compared: int
    disclaimers: DisclaimersPayload


class RecruiterExtractJobRequest(BaseModel):
    """Request payload for POST /api/v1/recruiter/extract-job."""

    job_id: str | None = None
    job_description: str | None = None


class ExtractedJobReviewResponse(BaseModel):
    """Reviewed job specification returned before screening resumes."""

    job_id: str | None = None
    title: str
    company: str | None = None
    experience_level: ExperienceLevel
    description: str
    required_skills: list[str]
    preferred_skills: list[str]
    summary: str
    source: Literal["sample", "custom"]


class RecruiterCandidateExplanationItem(BaseModel):
    """Single candidate explanation inside a batched recruiter explanation response."""

    candidate_key: str
    reasons: list[str] = Field(..., min_length=1, max_length=5)


class RecruiterCandidateExplanationBatch(BaseModel):
    """Batched grounded reasons for screened candidates."""

    items: list[RecruiterCandidateExplanationItem]


class ScreenedCandidateItem(BaseModel):
    """Ranked candidate entry returned by POST /api/v1/recruiter/screen."""

    filename: str
    profile: CandidateProfileSummary
    final_score: float
    score_breakdown: ScoreBreakdown
    matched_skills: list[MatchedSkillItem]
    related_skills: list[RelatedSkillItem]
    missing_skills: list[str]
    suggestion: RecruiterSuggestion
    suggestion_reasons: list[str]


class FailedResumeItem(BaseModel):
    """Details for a single uploaded resume that could not be processed."""

    filename: str
    error_code: str
    message: str


class RecruiterScreenResponse(BaseModel):
    """Response payload for POST /api/v1/recruiter/screen."""

    job: JobSpecInput
    ranked_candidates: list[ScreenedCandidateItem]
    failed_files: list[FailedResumeItem] = Field(default_factory=list)
    total_uploaded: int
    disclaimers: DisclaimersPayload
