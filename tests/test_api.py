import pytest
from fastapi.testclient import TestClient

from matcher.api.main import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def valid_payload():
    return {
        "candidate_resume": (
            "BSCS graduate with Python, SQL, FastAPI, Git and "
            "software development experience."
        ),
        "candidate_years_exp": 1.5,
        "job_title": "Junior AI Engineer",
        "required_skills": ["python", "fastapi", "sql", "docker"],
        "preferred_skills": ["pytest", "redis"],
    }


def test_health_check(client):
    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_version": "hybrid-v1.0",
    }


def test_valid_match(client):
    response = client.post("/api/v1/match", json=valid_payload())

    assert response.status_code == 200
    data = response.json()
    assert 0 <= data["score"] <= 100
    assert "python" in data["matched_required"]
    assert "docker" in data["missing_required"]
    assert data["model_version"] == "hybrid-v1.0"
    assert data["latency_ms"] >= 0
    assert data["request_id"].startswith("req_")


def test_missing_required_skill(client):
    payload = valid_payload()
    payload["required_skills"] = ["python", "docker"]

    response = client.post("/api/v1/match", json=payload)

    assert response.status_code == 200
    assert response.json()["matched_required"] == ["python"]
    assert response.json()["missing_required"] == ["docker"]


@pytest.mark.parametrize(
    "changes",
    [
        {"candidate_resume": 123},
        {"candidate_years_exp": -1},
        {"candidate_years_exp": "1.5"},
        {"job_title": ""},
        {"required_skills": "python"},
        {"required_skills": ["python", 123]},
        {"unknown_field": "not allowed"},
    ],
)
def test_invalid_payload_returns_422(client, changes):
    payload = valid_payload()
    payload.update(changes)

    response = client.post("/api/v1/match", json=payload)

    assert response.status_code == 422


def test_resume_over_50kb_returns_422(client):
    payload = valid_payload()
    payload["candidate_resume"] = "x" * (50 * 1024 + 1)

    response = client.post("/api/v1/match", json=payload)

    assert response.status_code == 422


def test_more_than_100_required_skills_returns_422(client):
    payload = valid_payload()
    payload["required_skills"] = [f"skill-{i}" for i in range(101)]

    response = client.post("/api/v1/match", json=payload)

    assert response.status_code == 422


def test_more_than_100_preferred_skills_returns_422(client):
    payload = valid_payload()
    payload["preferred_skills"] = [f"skill-{i}" for i in range(101)]

    response = client.post("/api/v1/match", json=payload)

    assert response.status_code == 422


def test_multibyte_resume_over_50kb_returns_422(client):
    payload = valid_payload()
    payload["candidate_resume"] = "é" * (25 * 1024 + 1)

    response = client.post("/api/v1/match", json=payload)

    assert response.status_code == 422

