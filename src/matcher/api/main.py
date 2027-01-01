"""FastAPI application for the Resume Matcher service."""

import logging
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    field_validator,
)

from matcher.ranking.hybrid_matcher import load_config, match_candidate
from matcher.safety.guardrails import (
    CareerFeedback,
    detect_and_strip_injection,
    generate_offline_feedback,
    redact_pii,
    validate_grounded_output,
)


MODEL_VERSION = "hybrid-v1.0"
MAX_RESUME_BYTES = 50 * 1024

logger = logging.getLogger("matcher.api")


class MatchRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    candidate_resume: StrictStr = Field(min_length=1)
    candidate_years_exp: float = Field(ge=0, allow_inf_nan=False)
    job_title: StrictStr = Field(min_length=1, max_length=200)
    required_skills: list[StrictStr] = Field(max_length=100)
    preferred_skills: list[StrictStr] = Field(default_factory=list, max_length=100)

    @field_validator("candidate_resume")
    @classmethod
    def validate_resume_size(cls, value: str) -> str:
        if len(value.encode("utf-8")) > MAX_RESUME_BYTES:
            raise ValueError("Resume must not exceed 50 KB.")
        return value

    @field_validator("required_skills", "preferred_skills")
    @classmethod
    def validate_skill_values(cls, values: list[str]) -> list[str]:
        if any(not skill.strip() for skill in values):
            raise ValueError("Skill names cannot be empty.")
        return values


class MatchResponse(BaseModel):
    model_config = ConfigDict(strict=True)

    score: float
    matched_required: list[str]
    missing_required: list[str]
    model_version: str
    latency_ms: float
    request_id: str


class CareerTipsRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    missing_required: list[StrictStr] = Field(max_length=50)

    @field_validator("missing_required")
    @classmethod
    def validate_skills(cls, values: list[str]) -> list[str]:
        if any(not skill.strip() for skill in values):
            raise ValueError("Skill names cannot be empty.")
        return values


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.matcher_config = load_config()
    yield
    del app.state.matcher_config


app = FastAPI(
    title="Resume Matcher API",
    version=MODEL_VERSION,
    description="Explainable AI-powered resume matching and safe career feedback.",
    lifespan=lifespan,
)


@app.get("/healthz")
def health_check():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/api/v1/match", response_model=MatchResponse)
def match_resume(payload: MatchRequest, request: Request):
    start_time = perf_counter()
    request_id = f"req_{uuid4().hex[:12]}"

    # Security pipeline: redact PII before processing resume content.
    sanitized_resume = redact_pii(payload.candidate_resume)

    # Detect and remove known prompt-injection instructions.
    safe_resume, injection_flag = detect_and_strip_injection(
        sanitized_resume
    )

    # Log only safe metadata. Never log resume content or PII.
    if injection_flag:
        logger.warning(
            "Prompt injection pattern detected",
            extra={
                "request_id": request_id,
                "injection_flag": True,
            },
        )

    candidate = {
        "resume_text": safe_resume,
        "years_exp": payload.candidate_years_exp,
        "raw_skills": [],
    }

    job = {
        "title": payload.job_title,
        "required_skills": payload.required_skills,
        "preferred_skills": payload.preferred_skills,
    }

    result = match_candidate(
        candidate,
        job,
        loaded_config=request.app.state.matcher_config,
    )

    latency_ms = (perf_counter() - start_time) * 1000

    return MatchResponse(
        score=result["score"],
        matched_required=result["matched_required_skills"],
        missing_required=result["missing_required_skills"],
        model_version=MODEL_VERSION,
        latency_ms=round(latency_ms, 2),
        request_id=request_id,
    )


@app.post("/api/v1/career-tips", response_model=CareerFeedback)
def career_tips(payload: CareerTipsRequest):
    # Deterministic offline fallback: no external API or LLM is required.
    feedback = generate_offline_feedback(payload.missing_required)

    # Enforce the grounded-output contract.
    validated_feedback = validate_grounded_output(
        feedback.model_dump(),
        payload.missing_required,
    )

    return validated_feedback
