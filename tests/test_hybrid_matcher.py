import pytest

from matcher.ranking.hybrid_matcher import match_candidate


def make_candidate(skills, years=3):
    return {
        "raw_skills": skills,
        "resume_text": "Experienced developer with " + " ".join(skills),
        "years_exp": years,
    }


def make_job(required, preferred=None):
    return {
        "title": "Software Developer",
        "required_skills": required,
        "preferred_skills": preferred or [],
    }


def test_mandatory_skill_cap_applies():
    candidate = make_candidate(["Python"])
    job = make_job(["Python", "Java", "SQL", "Docker"])

    result = match_candidate(candidate, job)

    assert result["component_breakdown"]["mandatory_skill_coverage"]["score"] < 50
    assert result["score"] <= 55.0


def test_mandatory_skill_cap_does_not_apply_at_threshold():
    candidate = make_candidate(["Python", "Java"])
    job = make_job(["Python", "Java", "SQL", "Docker"])

    result = match_candidate(candidate, job)

    assert result["component_breakdown"]["mandatory_skill_coverage"]["score"] == 50.0
    assert result["score"] > 0.0


def test_component_scores_are_between_zero_and_one_hundred():
    candidate = make_candidate(["Python", "Pandas", "NumPy"])
    job = make_job(
        ["Python", "Pandas"],
        ["NumPy", "Docker"],
    )

    result = match_candidate(candidate, job)

    for component in result["component_breakdown"].values():
        assert 0.0 <= component["score"] <= 100.0


def test_matched_and_missing_required_skills():
    candidate = make_candidate(["Python", "Pandas"])
    job = make_job(["Python", "SQL"])

    result = match_candidate(candidate, job)

    assert result["matched_required_skills"] == ["python"]
    assert result["missing_required_skills"] == ["sql"]


def test_missing_experience_requirement_uses_neutral_score():
    candidate = make_candidate(["Python"], years=5)
    job = make_job(["Python"])

    result = match_candidate(candidate, job)

    assert result["component_breakdown"]["experience_alignment"]["score"] == 100.0


def test_empty_required_skills():
    candidate = make_candidate(["Python"])
    job = make_job([])

    result = match_candidate(candidate, job)

    assert result["component_breakdown"]["mandatory_skill_coverage"]["score"] == 100.0


def test_invalid_candidate_input():
    with pytest.raises(TypeError):
        match_candidate("invalid", make_job(["Python"]))


def test_mandatory_cap_reduces_score_to_55():
    preferred = ["Pandas", "NumPy", "React", "FastAPI", "Git", "AWS"]
    required = ["Python", "Java", "SQL", "Docker"]

    candidate = {
        "raw_skills": ["Python"] + preferred,
        "resume_text": (
            "Software Developer "
            "docker java python sql "
            "aws fastapi git numpy pandas react"
        ),
        "years_exp": 10,
    }
    job = {
        "title": "Software Developer",
        "required_skills": required,
        "preferred_skills": preferred,
    }

    result = match_candidate(candidate, job)

    assert result["component_breakdown"]["mandatory_skill_coverage"]["score"] == 25.0
    assert result["score"] == 55.0

def test_experience_below_minimum_requirement():
    candidate = make_candidate(["Python"], years=2)
    job = make_job(["Python"])
    job["min_years_experience"] = 4

    result = match_candidate(candidate, job)

    assert result["component_breakdown"]["experience_alignment"]["score"] == 50.0


def test_experience_above_maximum_requirement():
    candidate = make_candidate(["Python"], years=8)
    job = make_job(["Python"])
    job["max_years_experience"] = 4

    result = match_candidate(candidate, job)

    assert result["component_breakdown"]["experience_alignment"]["score"] == 50.0


def test_config_rejects_boolean_threshold(tmp_path):
    import json
    from matcher.ranking.hybrid_matcher import load_config

    config = {
        "weights": {
            "mandatory_skill_coverage": 0.55,
            "preferred_skill_coverage": 0.20,
            "text_similarity_cosine": 0.15,
            "experience_alignment": 0.10,
        },
        "mandatory_skill_threshold": True,
        "mandatory_score_cap": 55.0,
        "default_experience_alignment": 100.0,
    }

    config_path = tmp_path / "invalid_config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError):
        load_config(config_path)

def test_experience_below_minimum_requirement():
    candidate = make_candidate(["Python"], years=2)
    job = make_job(["Python"])
    job["min_years_experience"] = 4

    result = match_candidate(candidate, job)

    assert result["component_breakdown"]["experience_alignment"]["score"] == 50.0


def test_experience_above_maximum_requirement():
    candidate = make_candidate(["Python"], years=8)
    job = make_job(["Python"])
    job["max_years_experience"] = 4

    result = match_candidate(candidate, job)

    assert result["component_breakdown"]["experience_alignment"]["score"] == 50.0


def test_config_rejects_boolean_threshold(tmp_path):
    import json
    from matcher.ranking.hybrid_matcher import load_config

    config = {
        "weights": {
            "mandatory_skill_coverage": 0.55,
            "preferred_skill_coverage": 0.20,
            "text_similarity_cosine": 0.15,
            "experience_alignment": 0.10,
        },
        "mandatory_skill_threshold": True,
        "mandatory_score_cap": 55.0,
        "default_experience_alignment": 100.0,
    }

    config_path = tmp_path / "invalid_config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError):
        load_config(config_path)
