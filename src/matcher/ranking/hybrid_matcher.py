
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from matcher.taxonomy.normalizer import extract_skills


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "ranking_weights.json"

WEIGHT_NAMES = {
    "mandatory_skill_coverage",
    "preferred_skill_coverage",
    "text_similarity_cosine",
    "experience_alignment",
}


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate matcher configuration."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH

    with path.open("r", encoding="utf-8-sig") as file:
        config = json.load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object.")

    weights = config.get("weights")

    if not isinstance(weights, dict) or set(weights) != WEIGHT_NAMES:
        raise ValueError("Configuration must define all four component weights.")

    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 <= value <= 1
        for value in weights.values()
    ):
        raise ValueError("All weights must be between 0 and 1.")

    if not abs(sum(weights.values()) - 1.0) <= 1e-9:
        raise ValueError("Component weights must sum to 1.0.")

    threshold = config.get("mandatory_skill_threshold")
    cap = config.get("mandatory_score_cap")
    default_experience = config.get("default_experience_alignment")

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not 0 <= threshold <= 1
    ):
        raise ValueError("mandatory_skill_threshold must be between 0 and 1.")

    if (
        isinstance(cap, bool)
        or not isinstance(cap, (int, float))
        or not 0 <= cap <= 100
    ):
        raise ValueError("mandatory_score_cap must be between 0 and 100.")

    if (
        isinstance(default_experience, bool)
        or not isinstance(default_experience, (int, float))
        or not 0 <= default_experience <= 100
    ):
        raise ValueError(
            "default_experience_alignment must be between 0 and 100."
        )

    return config


def _canonicalize_skills(skills: list[str]) -> set[str]:
    """Convert raw skill names into canonical taxonomy names."""
    if not isinstance(skills, list):
        raise TypeError("Skills must be provided as a list.")

    canonical = set()

    for skill in skills:
        if not isinstance(skill, str):
            raise TypeError("Every skill must be a string.")

        canonical.update(extract_skills(skill)["canonical_skills"])

    return canonical


def _coverage(required: set[str], available: set[str]) -> float:
    """Calculate skill coverage as a value between zero and one."""
    if not required:
        return 1.0

    return len(required & available) / len(required)


def _cosine_similarity(candidate_text: str, job_text: str) -> float:
    """Calculate TF-IDF cosine similarity."""
    if not candidate_text.strip() or not job_text.strip():
        return 0.0

    vectorizer = TfidfVectorizer(sublinear_tf=True)

    try:
        matrix = vectorizer.fit_transform([candidate_text, job_text])
    except ValueError:
        return 0.0

    return float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])


def _experience_alignment(
    candidate_years: float,
    job: dict[str, Any],
    default_score: float,
) -> float:
    """Calculate experience alignment when a job requirement is available."""
    minimum = job.get("min_years_experience")
    maximum = job.get("max_years_experience")

    if minimum is None and maximum is None:
        return float(default_score)

    if (
        isinstance(candidate_years, bool)
        or not isinstance(candidate_years, (int, float))
        or candidate_years < 0
    ):
        raise ValueError("candidate years of experience must be non-negative.")

    if minimum is not None and (
        isinstance(minimum, bool)
        or not isinstance(minimum, (int, float))
        or minimum < 0
    ):
        raise ValueError("min_years_experience must be non-negative.")

    if maximum is not None and (
        isinstance(maximum, bool)
        or not isinstance(maximum, (int, float))
        or maximum < 0
    ):
        raise ValueError("max_years_experience must be non-negative.")

    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError("Minimum experience cannot exceed maximum experience.")

    if minimum is not None and candidate_years < minimum:
        return candidate_years / minimum * 100 if minimum else 100.0

    if maximum is not None and candidate_years > maximum:
        return maximum / candidate_years * 100 if candidate_years else 100.0

    return 100.0


def match_candidate(
    candidate: dict[str, Any],
    job: dict[str, Any],
    config_path: str | Path | None = None,
    *,
    loaded_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Score a candidate against a job.

    Returns final score, matched and missing required skills,
    and a component-wise score breakdown.
    """
    if not isinstance(candidate, dict) or not isinstance(job, dict):
        raise TypeError("Candidate and job must be dictionaries.")

    config = loaded_config if loaded_config is not None else load_config(config_path)
    weights = config["weights"]

    candidate_skills = set(candidate.get("canonical_skills", []))
    candidate_skills.update(
        _canonicalize_skills(candidate.get("raw_skills", []))
    )

    if not candidate_skills and candidate.get("resume_text"):
        candidate_skills.update(
            extract_skills(candidate["resume_text"])["canonical_skills"]
        )

    required_skills = _canonicalize_skills(job.get("required_skills", []))
    preferred_skills = _canonicalize_skills(job.get("preferred_skills", []))

    matched_required = sorted(required_skills & candidate_skills)
    missing_required = sorted(required_skills - candidate_skills)

    mandatory_coverage = _coverage(required_skills, candidate_skills)
    preferred_coverage = _coverage(preferred_skills, candidate_skills)

    candidate_text = candidate.get("resume_text", "")

    if not isinstance(candidate_text, str):
        raise TypeError("candidate resume_text must be a string.")

    job_text = " ".join(
        [str(job.get("title", ""))]
        + sorted(required_skills)
        + sorted(preferred_skills)
    )

    text_score = _cosine_similarity(candidate_text, job_text) * 100

    experience_score = _experience_alignment(
        candidate.get("years_exp", 0),
        job,
        config["default_experience_alignment"],
    )

    components = {
        "mandatory_skill_coverage": mandatory_coverage * 100,
        "preferred_skill_coverage": preferred_coverage * 100,
        "text_similarity_cosine": text_score,
        "experience_alignment": experience_score,
    }

    weighted_score = sum(
        components[name] * weights[name]
        for name in weights
    )

    final_score = weighted_score

    if mandatory_coverage < config["mandatory_skill_threshold"]:
        final_score = min(final_score, config["mandatory_score_cap"])

    breakdown = {
        name: {
            "score": round(score, 4),
            "weight": weights[name],
            "weighted_score": round(score * weights[name], 4),
        }
        for name, score in components.items()
    }

    return {
        "score": round(max(0.0, min(100.0, final_score)), 4),
        "matched_required_skills": matched_required,
        "missing_required_skills": missing_required,
        "component_breakdown": breakdown,
    }
