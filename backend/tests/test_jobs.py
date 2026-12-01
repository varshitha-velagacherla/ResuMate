"""Tests for sample jobs schema and backend/data/jobs.json."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import load_sample_jobs
from app.schemas import SampleJob, SampleJobsCatalog

JOBS_PATH = Path(__file__).resolve().parent.parent / "data" / "jobs.json"


def test_jobs_json_validates_against_schema() -> None:
    assert JOBS_PATH.exists(), f"Missing sample jobs file at {JOBS_PATH}"
    jobs = load_sample_jobs(JOBS_PATH)

    assert len(jobs) == 10
    ids = [job.id for job in jobs]
    assert len(set(ids)) == 10

    for job in jobs:
        assert 4 <= len(job.required_skills) <= 8
        assert len(job.preferred_skills) >= 1
        assert "(Fictional)" in job.company


def test_sample_jobs_covers_varied_roles() -> None:
    raw = json.loads(JOBS_PATH.read_text(encoding="utf-8"))
    catalog = SampleJobsCatalog.model_validate(raw)
    titles = " ".join(job.title.lower() for job in catalog.jobs)

    assert "software engineer" in titles or "frontend engineer" in titles
    assert "data" in titles
    assert "designer" in titles
    assert "marketing" in titles
    assert "product manager" in titles or "security" in titles or "people operations" in titles


def test_schema_rejects_fewer_than_4_required_skills() -> None:
    with pytest.raises(ValidationError):
        SampleJob(
            id="job-bad-1",
            title="Test Role",
            company="Fictional Corp",
            experience_level="Mid-Level",
            description="A sufficiently long fictional job description for schema testing.",
            required_skills=["Python", "SQL", "Docker"],
            preferred_skills=["Redis"],
        )


def test_schema_rejects_duplicate_job_ids() -> None:
    raw = json.loads(JOBS_PATH.read_text(encoding="utf-8"))
    raw["jobs"][1]["id"] = raw["jobs"][0]["id"]
    with pytest.raises(ValidationError):
        SampleJobsCatalog.model_validate(raw)
