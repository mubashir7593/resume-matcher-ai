
from matcher import data_gen


def test_dataset_sizes():
    candidates, jobs, outcomes = data_gen.generate_data(seed=42)

    assert len(candidates) == 300
    assert len(jobs) == 60
    assert len(outcomes) == 1200


def test_reproducibility(tmp_path, monkeypatch):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"

    monkeypatch.setattr(
        data_gen, "OUTPUT_DIR", first_dir
    )
    data_gen.generate_data(seed=42)

    first_files = {
        name: (first_dir / name).read_bytes()
        for name in [
            "candidates.jsonl",
            "jobs.jsonl",
            "outcomes.jsonl"
        ]
    }

    monkeypatch.setattr(
        data_gen, "OUTPUT_DIR", second_dir
    )
    data_gen.generate_data(seed=42)

    second_files = {
        name: (second_dir / name).read_bytes()
        for name in [
            "candidates.jsonl",
            "jobs.jsonl",
            "outcomes.jsonl"
        ]
    }

    assert first_files == second_files


def test_shortlisted_values():
    _, _, outcomes = data_gen.generate_data(seed=42)

    assert all(
        item["shortlisted"] in (0, 1)
        for item in outcomes
    )


def test_candidate_fields():
    candidates, _, _ = data_gen.generate_data(seed=42)

    required_fields = {
        "candidate_id",
        "city",
        "years_exp",
        "raw_skills",
        "resume_text"
    }

    assert all(
        required_fields.issubset(candidate.keys())
        for candidate in candidates
    )
