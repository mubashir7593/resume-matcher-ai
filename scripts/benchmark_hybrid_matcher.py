import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from matcher.ranking.hybrid_matcher import match_candidate
from matcher.taxonomy.normalizer import extract_skills


DATA = ROOT / "data" / "synthetic"


def load_jsonl(filename):
    path = DATA / filename
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def canonical_skills(skills):
    result = set()
    for skill in skills:
        result.update(extract_skills(skill)["canonical_skills"])
    return result


def baseline_score(candidate, job):
    candidate_skills = canonical_skills(candidate.get("raw_skills", []))
    required = canonical_skills(job.get("required_skills", []))

    if not required:
        return 1.0

    return len(candidate_skills & required) / len(required)


def precision_at_5(ranked):
    top_five = ranked[:5]
    return sum(item["label"] for item in top_five) / 5


def ndcg_at_10(ranked):
    def dcg(items):
        return sum(
            (2 ** item["label"] - 1) / math.log2(index + 2)
            for index, item in enumerate(items[:10])
        )

    actual = dcg(ranked)
    ideal = dcg(sorted(ranked, key=lambda item: item["label"], reverse=True))

    return actual / ideal if ideal else 0.0


def evaluate(groups, score_key):
    precision_values = []
    ndcg_values = []

    for job_id, records in groups.items():
        ranked = sorted(
            records,
            key=lambda item: (-item[score_key], item["candidate_id"])
        )

        precision_values.append(precision_at_5(ranked))
        ndcg_values.append(ndcg_at_10(ranked))

    return (
        sum(precision_values) / len(precision_values),
        sum(ndcg_values) / len(ndcg_values),
    )


def main():
    candidates = load_jsonl("candidates.jsonl")
    jobs = load_jsonl("jobs.jsonl")
    outcomes = load_jsonl("outcomes.jsonl")

    candidate_map = {row["candidate_id"]: row for row in candidates}
    job_map = {row["job_id"]: row for row in jobs}

    # Keep the latest application record for each candidate-job pair.
    latest = {}

    for row in outcomes:
        key = (row["candidate_id"], row["job_id"])

        if key not in latest or row["applied_at"] > latest[key]["applied_at"]:
            latest[key] = row

    groups = defaultdict(list)

    for row in latest.values():
        candidate_id = row["candidate_id"]
        job_id = row["job_id"]

        candidate = candidate_map[candidate_id]
        job = job_map[job_id]

        hybrid = match_candidate(candidate, job)

        groups[job_id].append({
            "candidate_id": candidate_id,
            "label": int(row["shortlisted"]),
            "baseline_score": baseline_score(candidate, job),
            "hybrid_score": hybrid["score"],
        })

    baseline_p5, baseline_ndcg = evaluate(groups, "baseline_score")
    hybrid_p5, hybrid_ndcg = evaluate(groups, "hybrid_score")

    print("\nSYNTHETIC OBSERVED-OUTCOME PROXY BENCHMARK")
    print("=" * 58)
    print(f"Original outcome rows: {len(outcomes)}")
    print(f"Deduplicated pairs: {len(latest)}")
    print(f"Jobs evaluated: {len(groups)}")
    print("Deduplication policy: latest applied_at per candidate-job pair")
    print("Baseline: required-skill keyword overlap")
    print("Hybrid: configured weighted matcher")
    print("\nMetric                 Baseline       Hybrid")
    print("-" * 48)
    print(f"Precision@5            {baseline_p5:.4f}         {hybrid_p5:.4f}")
    print(f"NDCG@10                {baseline_ndcg:.4f}         {hybrid_ndcg:.4f}")
    print("-" * 48)
    print(f"Precision@5 change: {hybrid_p5 - baseline_p5:+.4f}")
    print(f"NDCG@10 change:     {hybrid_ndcg - baseline_ndcg:+.4f}")
    print("\nNote: This is a proxy benchmark using observed synthetic outcomes.")
    print("It is not the Week 2 Golden Benchmark.")


if __name__ == "__main__":
    main()
