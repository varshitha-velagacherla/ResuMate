"""FastAPI application entry point (API routes and error handlers only)."""

from __future__ import annotations

import json

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from .config import Settings, load_sample_jobs, load_settings
from .gemini_client import GeminiClient
from .matcher import match_candidate_against_jobs, screen_resumes_for_job
from .parser import parse_pasted_text, parse_pdf_bytes
from .schemas import (
    AppError,
    CandidateMatchResponse,
    ErrorDetail,
    ErrorResponse,
    ExtractedJobReviewResponse,
    HealthResponse,
    JobsListResponse,
    JobSpecInput,
    LimitsInfo,
    RecruiterExtractJobRequest,
    RecruiterScreenResponse,
)

app = FastAPI(
    title="ResuMate API",
    version="1.0.0",
    description="Two-sided AI Resume Screening and Job Recommendation backend (Version 1).",
)


@app.exception_handler(AppError)
async def app_error_handler(_request: Request, exc: AppError) -> JSONResponse:
    payload = ErrorResponse(
        error=ErrorDetail(code=exc.code, message=exc.message, details=exc.details)
    )
    return JSONResponse(status_code=exc.status_code, content=payload.model_dump())


@app.exception_handler(RequestValidationError)
async def request_validation_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    payload = ErrorResponse(
        error=ErrorDetail(
            code="VALIDATION_ERROR",
            message="The request was missing required fields or had invalid formatting.",
            details={"errors": exc.errors()},
        )
    )
    return JSONResponse(status_code=422, content=payload.model_dump())


@app.exception_handler(HTTPException)
async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
    payload = ErrorResponse(
        error=ErrorDetail(
            code="HTTP_ERROR",
            message=str(exc.detail),
            details={"status_code": exc.status_code},
        )
    )
    return JSONResponse(status_code=exc.status_code, content=payload.model_dump())


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
    payload = ErrorResponse(
        error=ErrorDetail(
            code="INTERNAL_ERROR",
            message="An unexpected internal server error occurred.",
            details={},
        )
    )
    return JSONResponse(status_code=500, content=payload.model_dump())


def get_settings() -> Settings:
    """Return runtime backend settings."""
    return load_settings()


def get_gemini_client(settings: Settings = Depends(get_settings)) -> GeminiClient:
    """Dependency provider for GeminiClient (easily overridden in tests)."""
    return GeminiClient(settings=settings)


@app.get("/api/v1/health", response_model=HealthResponse)
def health_check(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Report backend readiness and enforced limits without revealing secrets."""
    note = (
        None
        if settings.api_key_configured
        else "GEMINI_API_KEY is missing or still set to a placeholder in backend/.env."
    )
    return HealthResponse(
        status="ok",
        api_key_configured=settings.api_key_configured,
        text_model=settings.gemini_text_model,
        embedding_model=settings.gemini_embedding_model,
        embedding_dimensions=settings.embedding_dimensions,
        limits=LimitsInfo(
            max_file_size_mb=settings.max_file_size_mb,
            max_files_per_batch=settings.max_files_per_batch,
            max_text_chars=settings.max_text_chars,
            max_embedding_tokens=settings.max_embedding_tokens,
        ),
        message=note,
    )


@app.get("/api/v1/jobs", response_model=JobsListResponse)
def list_sample_jobs() -> JobsListResponse:
    """Return the 10 built-in fictional sample jobs."""
    return JobsListResponse(jobs=load_sample_jobs())


@app.post("/api/v1/candidate/match", response_model=CandidateMatchResponse)
async def candidate_match(
    file: UploadFile | None = File(default=None),
    resume_text: str | None = Form(default=None),
    settings: Settings = Depends(get_settings),
    gemini_client: GeminiClient = Depends(get_gemini_client),
) -> CandidateMatchResponse:
    """Parse one candidate resume (PDF or pasted text) and return top 5 job matches."""
    has_file = file is not None and bool(file.filename)
    has_text = bool(resume_text and resume_text.strip())

    if has_file and has_text:
        raise AppError(
            code="AMBIGUOUS_INPUT",
            message="Please submit either a PDF file or pasted resume text, not both at once.",
            status_code=400,
        )
    if not has_file and not has_text:
        raise AppError(
            code="EMPTY_INPUT",
            message="Please upload a PDF resume or paste your resume text.",
            status_code=400,
        )

    if has_file and file is not None:
        raw_bytes = await file.read(settings.max_file_size_bytes + 1)
        parsed = parse_pdf_bytes(
            data=raw_bytes,
            filename=file.filename,
            max_file_size_bytes=settings.max_file_size_bytes,
            max_text_chars=settings.max_text_chars,
        )
    else:
        parsed = parse_pasted_text(
            text=resume_text or "",
            max_text_chars=settings.max_text_chars,
            label="resume",
        )

    jobs = load_sample_jobs()
    return match_candidate_against_jobs(
        parsed_resume=parsed,
        jobs=jobs,
        gemini_client=gemini_client,
        settings=settings,
        top_k=5,
    )


@app.post("/api/v1/recruiter/extract-job", response_model=ExtractedJobReviewResponse)
def recruiter_extract_job(
    payload: RecruiterExtractJobRequest,
    settings: Settings = Depends(get_settings),
    gemini_client: GeminiClient = Depends(get_gemini_client),
) -> ExtractedJobReviewResponse:
    """Return a sample job or extract structured skills from a pasted job description."""
    has_id = bool(payload.job_id and payload.job_id.strip())
    has_desc = bool(payload.job_description and payload.job_description.strip())

    if has_id and has_desc:
        raise AppError(
            code="AMBIGUOUS_INPUT",
            message="Provide either a sample job_id or a custom job_description, not both.",
            status_code=400,
        )
    if not has_id and not has_desc:
        raise AppError(
            code="EMPTY_INPUT",
            message="Please select a sample job or paste a job description.",
            status_code=400,
        )

    if has_id:
        target_id = (payload.job_id or "").strip()
        for job in load_sample_jobs():
            if job.id == target_id:
                return ExtractedJobReviewResponse(
                    job_id=job.id,
                    title=job.title,
                    company=job.company,
                    experience_level=job.experience_level,
                    description=job.description,
                    required_skills=job.required_skills,
                    preferred_skills=job.preferred_skills,
                    summary=job.description,
                    source="sample",
                )
        raise AppError(
            code="JOB_NOT_FOUND",
            message=f"Sample job '{target_id}' was not found.",
            status_code=404,
        )

    parsed_jd = parse_pasted_text(
        text=payload.job_description or "",
        max_text_chars=settings.max_text_chars,
        label="job description",
    )
    extracted = gemini_client.extract_job_profile(parsed_jd.scrubbed_text)
    if not extracted.required_skills:
        raise AppError(
            code="MISSING_REQUIRED_SKILLS",
            message=(
                "No required skills could be identified in this job description. "
                "Please provide a clearer job description listing required skills."
            ),
            status_code=422,
        )

    return ExtractedJobReviewResponse(
        job_id=None,
        title=extracted.title,
        company=None,
        experience_level=extracted.experience_level,
        description=parsed_jd.raw_text,
        required_skills=extracted.required_skills,
        preferred_skills=extracted.preferred_skills,
        summary=extracted.summary,
        source="custom",
    )


@app.post("/api/v1/recruiter/screen", response_model=RecruiterScreenResponse)
async def recruiter_screen(
    job_json: str = Form(...),
    files: list[UploadFile] = File(...),
    settings: Settings = Depends(get_settings),
    gemini_client: GeminiClient = Depends(get_gemini_client),
) -> RecruiterScreenResponse:
    """Screen and rank multiple uploaded PDF resumes against a reviewed job specification."""
    try:
        raw_job = json.loads(job_json)
        job = JobSpecInput.model_validate(raw_job)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise AppError(
            code="INVALID_JOB_SPEC",
            message="The provided job specification JSON is invalid.",
            status_code=400,
        ) from exc

    if not job.required_skills:
        raise AppError(
            code="MISSING_REQUIRED_SKILLS",
            message=(
                "Cannot score without required skills. Please provide a clearer job "
                "description that includes required qualifications."
            ),
            status_code=422,
        )

    if len(files) > settings.max_files_per_batch:
        raise AppError(
            code="TOO_MANY_FILES",
            message=f"You can upload at most {settings.max_files_per_batch} PDF resumes at once.",
            status_code=400,
            details={"max_files_per_batch": settings.max_files_per_batch, "uploaded": len(files)},
        )

    uploaded_payloads: list[tuple[str, bytes]] = []
    for upload in files:
        data = await upload.read(settings.max_file_size_bytes + 1)
        uploaded_payloads.append((upload.filename or "unnamed.pdf", data))

    return screen_resumes_for_job(
        job=job,
        uploaded_files=uploaded_payloads,
        gemini_client=gemini_client,
        settings=settings,
    )
