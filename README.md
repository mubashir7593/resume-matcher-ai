@'
# Resume Matcher AI

An AI-powered resume-to-job matching system built with Python, scikit-learn, and a normalized skill taxonomy.

## Current Features

### Resume Skill Normalization
- Extracts skills from resume text.
- Normalizes aliases and inconsistent skill names.
- Uses a centralized skill taxonomy.

### Hybrid Candidate Matcher
- Mandatory skill coverage.
- Preferred skill coverage.
- TF-IDF cosine text similarity.
- Experience alignment when job requirements are available.
- Configurable component weights.
- Mandatory skill coverage guardrail that caps the final score.

## Configuration

Ranking weights and guardrail settings are stored in:

`config/ranking_weights.json`

The default component weights are:

| Component | Weight |
|---|---:|
| Mandatory skill coverage | 0.55 |
| Preferred skill coverage | 0.20 |
| TF-IDF cosine similarity | 0.15 |
| Experience alignment | 0.10 |

Weights must sum to 1.0.

If mandatory skill coverage falls below the configured threshold, the final score is capped at 55.0.

## Benchmark

Run the synthetic observed-outcome proxy benchmark:

```bash
python scripts/benchmark_hybrid_matcher.py