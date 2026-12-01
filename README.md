# ResuMate — AI Resume Screening & Job Recommendation (Version 1)

A two-sided AI resume screening and job recommendation web application with a separated **FastAPI** backend and **Streamlit** frontend.

* **Candidate Mode:** Upload a PDF resume or paste resume text to view an extracted profile and your top 5 matches across 10 built-in fictional sample jobs.
* **Recruiter Mode:** Pick one of the 10 sample jobs or paste a job description, review extracted required and preferred skills, and upload multiple PDF resumes to rank candidates with structured evidence and advisory human-review suggestions.

> **Privacy & Free-Tier Notice:** Submitted resume and job text is sent to the Google Gemini API for processing. **Do not upload real personal resumes on the Gemini API Free Tier.**

---

## Project Structure

```text
ResuMate/
  backend/
    app/
      __init__.py
      main.py            # FastAPI routes and HTTP error handlers only
      config.py          # Environment config, limits, sample job loader, provisional bounds
      schemas.py         # Pydantic request/response/extraction/scoring schemas
      parser.py          # In-memory PDF/text parsing, validation, and PII scrubbing
      gemini_client.py   # google-genai SDK wrapper (structured extraction, token checks, embeddings)
      matcher.py         # Quote verification, skill matching, cosine rescaling, Python scoring
    data/
      jobs.json          # 10 fictional sample jobs
    tests/               # Backend unit & API tests
    requirements.txt
    .env                 # Local only (git-ignored, never committed)
  frontend/
    app.py               # Streamlit entry point, sidebar mode switch, backend health banner
    api_client.py        # HTTP-only client talking to the FastAPI backend
    views/
      candidate.py       # Candidate Mode UI
      recruiter.py       # Recruiter Mode UI
    tests/               # Frontend API client & Streamlit AppTest tests
    requirements.txt
    .env                 # Local only (git-ignored, never committed)
  .gitignore
  README.md
```

---

## Prerequisites

* **Python 3.11 or newer** (tested with Python `3.12.16`)
* A **Google Gemini API key** from [Google AI Studio](https://aistudio.google.com/apikey)

---

## Setup Steps

### 1. Backend Setup
```bash
cd backend
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create `backend/.env` (local only; never commit it):
```env
GEMINI_API_KEY=REPLACE_WITH_YOUR_GEMINI_API_KEY
BACKEND_HOST=127.0.0.1
BACKEND_PORT=8000
GEMINI_TEXT_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-2
EMBEDDING_DIMENSIONS=3072
MAX_FILE_SIZE_MB=5
MAX_FILES_PER_BATCH=10
MAX_TEXT_CHARS=50000
MAX_EMBEDDING_TOKENS=8192
```

### 2. Frontend Setup
```bash
cd frontend
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create `frontend/.env` (local only; never contain `GEMINI_API_KEY`):
```env
BACKEND_URL=http://127.0.0.1:8000
REQUEST_TIMEOUT_SECONDS=60
```

---

## Environment Variables Reference (Placeholders Only)

| File | Variable | Purpose | Placeholder / Default |
| :--- | :--- | :--- | :--- |
| `backend/.env` | `GEMINI_API_KEY` | Google AI Studio API key (required) | `REPLACE_WITH_YOUR_GEMINI_API_KEY` |
| `backend/.env` | `BACKEND_HOST` | Local host bind address | `127.0.0.1` |
| `backend/.env` | `BACKEND_PORT` | Local FastAPI port | `8000` |
| `backend/.env` | `GEMINI_TEXT_MODEL` | Gemini model for structured extraction & explanations | `gemini-3.5-flash-lite` |
| `backend/.env` | `GEMINI_EMBEDDING_MODEL` | Gemini embedding model | `gemini-embedding-2` |
| `backend/.env` | `EMBEDDING_DIMENSIONS` | Output embedding vector dimensions | `3072` |
| `backend/.env` | `MAX_FILE_SIZE_MB` | Maximum PDF file size in MB | `5` |
| `backend/.env` | `MAX_FILES_PER_BATCH` | Maximum PDFs per recruiter screening batch | `10` |
| `backend/.env` | `MAX_TEXT_CHARS` | Maximum characters for pasted/extracted text | `50000` |
| `backend/.env` | `MAX_EMBEDDING_TOKENS` | Hard token limit enforced before embedding | `8192` |
| `frontend/.env` | `BACKEND_URL` | Base URL of the local FastAPI backend | `http://127.0.0.1:8000` |
| `frontend/.env` | `REQUEST_TIMEOUT_SECONDS` | HTTP timeout for backend calls | `60` |

---

## Running the Application (Two Terminals)

### Terminal 1 — Start the Backend (`127.0.0.1` local only)
```bash
cd backend
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Verify health: `curl http://127.0.0.1:8000/api/v1/health`

### Terminal 2 — Start the Frontend
```bash
cd frontend
.venv/bin/streamlit run app.py
```
Open the local URL printed by Streamlit (usually `http://localhost:8501`).

---

## Running Automated Tests

```bash
# Backend tests (MOCKED Gemini & local unit tests)
cd backend && .venv/bin/pytest -v

# Frontend tests (MOCKED HTTP client & Streamlit AppTest)
cd frontend && .venv/bin/pytest -v
```

---

## API Endpoints

* `GET /api/v1/health` — Backend readiness, model names, enforced limits (no secrets).
* `GET /api/v1/jobs` — Returns all 10 fictional sample jobs.
* `POST /api/v1/candidate/match` — Multipart PDF (`file`) or text (`resume_text`) → candidate profile + top 5 jobs.
* `POST /api/v1/recruiter/extract-job` — JSON (`job_id` or `job_description`) → reviewed required & preferred skills.
* `POST /api/v1/recruiter/screen` — Multipart (`job_json` + multiple PDF `files`) → ranked candidates + failed files.

All errors return a uniform JSON envelope: `{"error": {"code": "...", "message": "...", "details": {...}}}`.

---

## How Scoring Works (Python-Calculated)

Gemini extracts structured skills and evaluates adjacent skill evidence, while **all numeric scores are calculated deterministically in Python**:

1. **Quote Verification:** Every extracted resume skill must cite a verbatim `supporting_quote` found in the resume text (allowing for whitespace/case differences) AND pass Gemini's check that the quote genuinely supports the skill. Unsupported or prompt-injected claims earn `0` credit.
2. **Skill Matching Credits:**
   * **Exact or reviewed alias match** (token/canonical matching, never substring matching — e.g., `JS` = `JavaScript`, while `Java` ≠ `JavaScript` and `C` ≠ `CSS`): **`1.0`**
   * **Related evidence** (evaluated by Gemini with a reason; broad labels such as `"Frontend development"` alone never count as knowing `"React"`): **`0.7`**
   * **Missing:** **`0.0`**
3. **Skill Score:**
   * `required_percent = (sum_required_credits / len(required_skills)) * 100`
   * If preferred skills exist: `skill_score = 0.8 * required_percent + 0.2 * preferred_percent`
   * If no preferred skills exist: `skill_score = required_percent`
   * If no required skills exist: scoring is refused (`422 MISSING_REQUIRED_SKILLS`).
4. **Semantic Score (`gemini-embedding-2`):**
   * Both resume and job text are formatted identically as `"task: sentence similarity | query: {text}"` in separate `Content` objects after verifying token count `<= 8,192`.
   * Raw cosine similarity is rescaled with **provisional** calibration bounds (`low = 0.75`, `high = 0.92`):
     `semantic_score = clamp((cosine - 0.75) / (0.92 - 0.75), 0, 1) * 100`
5. **Final Score:**
   * `final_score = 0.4 * semantic_score + 0.6 * skill_score`
6. **Recruiter Advisory Suggestions:**
   * `>= 75`: `"Recommend interview"`
   * `50 – 74.9`: `"Review manually"`
   * `< 50`: `"Limited evidence of fit"`

---

## Limitations & Safety Notes

* **Not a Hiring Probability:** A score measures text and skill overlap only, not a candidate's probability of success or of being hired. A human always makes the final decision; this app never auto-rejects anyone.
* **PII Scrubbing Caveats:** Detectable emails, phone numbers, URLs, and labeled personal headers (`Name:`, `Address:`, `Age:`, `Gender:`, etc.) are redacted before embedding and matching. This reduces exposure but **does not eliminate bias or guarantee anonymity** (e.g., unlabeled names in prose or indirect signals).
* **Scanned / Encrypted PDFs:** Image-only (scanned) PDFs without embedded text and password-protected PDFs are rejected with clear errors (no OCR in Version 1).
* **Embedding Token Limit:** Inputs exceeding `8,192` tokens are rejected cleanly (`TOKEN_LIMIT_EXCEEDED`) rather than silently truncated.
* **Local-Only Version 1 Security:** This version has no authentication, database, or rate-limiting middleware and binds only to `127.0.0.1`. Before any public deployment, add user authentication/RBAC, HTTPS/TLS, per-user/IP rate limiting, strict CORS rules, secret management, paid-tier Gemini API agreements, and privacy/data-retention controls.
