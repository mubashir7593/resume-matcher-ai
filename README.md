# Resume Matcher AI

An explainable AI-powered resume-to-job matching system built with Python, FastAPI, Pydantic, and scikit-learn.

## Features

- Technical skill extraction and normalization.
- Hybrid candidate-to-job matching.
- Mandatory and preferred skill coverage.
- TF-IDF cosine text similarity.
- Experience alignment.
- Configurable ranking weights.
- Mandatory skill coverage guardrail.
- FastAPI REST API.
- Strict Pydantic v2 validation.
- Request IDs and latency monitoring.
- Interactive Swagger documentation.

## Installation

Clone the repository:

```bash
git clone https://github.com/mubashir7593/resume-matcher-ai.git
cd resume-matcher-ai


### Create virtual environment:
python -m venv venv


### Activate on Windows PowerShell:
.\venv\Scripts\Activate.ps1


### Install dependencies:
python -m pip install -r requirements.txt


Run API
python -m uvicorn matcher.api.main:app --reload


API URL:

http://127.0.0.1:8000

Swagger documentation:

http://127.0.0.1:8000/docs
API Endpoints
Health Check
GET /healthz

Example response:
{
  "status": "ok",
  "model_version": "hybrid-v1.0"
}


Resume Matching
POST /api/v1/match

Example request:
{
  "candidate_resume": "BSCS graduate with Python, SQL, FastAPI, Git and software development experience.",
  "candidate_years_exp": 1.5,
  "job_title": "Junior AI Engineer",
  "required_skills": [
    "python",
    "fastapi",
    "sql",
    "docker"
  ],
  "preferred_skills": [
    "pytest",
    "redis"
  ]
}


Example response:
{
  "score": 54.142,
  "matched_required": [
    "fastapi",
    "python",
    "sql"
  ],
  "missing_required": [
    "docker"
  ],
  "model_version": "hybrid-v1.0",
  "latency_ms": 19.45,
  "request_id": "req_example123456"
}


Actual score and latency depend on request data and runtime.
Validation
- Maximum resume size: 50 KB (UTF-8).
- Maximum required skills: 100.
- Maximum preferred skills: 100.
- Experience must be non-negative.
- Empty skill names are rejected.
- Unknown request fields are rejected.
- Invalid payloads return HTTP 422.
Ranking Configuration
Configuration file:

config/ranking_weights.json
Component	Weight
Mandatory skill coverage	0.55
Preferred skill coverage	0.20
TF-IDF cosine similarity	0.15
Experience alignment	0.10
Weights must sum to 1.0.

A mandatory skill coverage guardrail caps the final score at 55.0 when coverage falls below the configured threshold.

The API loads ranking configuration during application startup through FastAPI lifespan.
Testing
Run all tests:
python -m pytest -v


Run API tests:
python -m pytest tests/test_api.py -v


Automated tests cover API health, matching, validation, oversized resumes, skill limits, normalization, and ranking logic.
Benchmark
python scripts/benchmark_hybrid_matcher.py


## Technology Stack
- Python 3.12
- FastAPI
- Pydantic v2
- scikit-learn
- TF-IDF
- Cosine Similarity
- pytest
- Uvicorn
## Model Version
hybrid-v1.0
## License
Educational and internship project purposes.
