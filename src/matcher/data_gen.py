
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Project configuration
SEED = 42
OUTPUT_DIR = Path("data/synthetic")

SKILLS = [
    "Python", "python ", "PYTHON",
    "Java", "JavaScript",
    "Node.js", "NodeJS",
    "React", "SQL", "Machine Learning",
    "TensorFlow", "Pandas", "NumPy",
    "FastAPI", "Docker", "Git"
]

CITIES = [
    "Islamabad", "Lahore", "Karachi",
    "Rawalpindi", "Peshawar", "Faisalabad"
]

JOB_TITLES = [
    "Python Developer",
    "Data Scientist",
    "Machine Learning Engineer",
    "Frontend Developer",
    "Backend Developer",
    "AI Engineer"
]


def save_jsonl(filename, records):
    """Save records as deterministic JSONL."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    path = OUTPUT_DIR / filename

    with path.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            line = json.dumps(
                record,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":")
            )
            file.write(line + "\n")


def generate_data(seed=SEED):
    """Generate synthetic candidates, jobs and outcomes."""

    rng = random.Random(seed)

    candidates = []
    jobs = []
    outcomes = []

    start_date = datetime(
        2026, 1, 1, tzinfo=timezone.utc
    )

    # Generate 300 candidates
    for i in range(300):

        skill_count = rng.randint(0, 7)
        raw_skills = rng.sample(SKILLS, skill_count)

        years_exp = rng.choice([
            0, 0, 0, 1, 2, 3, 4, 5, 6, 8, 10
        ])

        candidate = {
            "candidate_id": f"C{i + 1:04d}",
            "city": rng.choice(CITIES),
            "years_exp": years_exp,
            "raw_skills": raw_skills,
            "resume_text": (
                f"Synthetic candidate with {years_exp} "
                f"years of experience. "
                f"Skills: {', '.join(raw_skills)}"
            )
        }

        candidates.append(candidate)

    # Generate 60 jobs
    for i in range(60):

        required = rng.sample(SKILLS, rng.randint(2, 4))

        available = [
            skill for skill in SKILLS
            if skill not in required
        ]

        preferred = rng.sample(
            available, rng.randint(1, 3)
        )

        created_at = start_date + timedelta(
            days=rng.randint(0, 179),
            hours=rng.randint(0, 23)
        )

        job = {
            "job_id": f"J{i + 1:04d}",
            "title": rng.choice(JOB_TITLES),
            "required_skills": required,
            "preferred_skills": preferred,
            "created_at": created_at.isoformat()
        }

        jobs.append(job)

    # Generate 1,200 application outcomes
    for i in range(1200):

        candidate = rng.choice(candidates)
        job = rng.choice(jobs)

        applied_at = start_date + timedelta(
            days=rng.randint(0, 179),
            hours=rng.randint(0, 23)
        )

        outcome = {
            "candidate_id": candidate["candidate_id"],
            "job_id": job["job_id"],
            "applied_at": applied_at.isoformat(),
            "shortlisted": rng.randint(0, 1)
        }

        outcomes.append(outcome)

    # Save all generated datasets
    save_jsonl("candidates.jsonl", candidates)
    save_jsonl("jobs.jsonl", jobs)
    save_jsonl("outcomes.jsonl", outcomes)

    return candidates, jobs, outcomes


if __name__ == "__main__":

    candidates, jobs, outcomes = generate_data()

    print("\nResume Matcher AI - Synthetic Data Generator")
    print("--------------------------------------------")
    print("Random seed: 42")
    print("Candidates:", len(candidates))
    print("Job postings:", len(jobs))
    print("Application outcomes:", len(outcomes))
    print("\nDataset generated successfully!")
