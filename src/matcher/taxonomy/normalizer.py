
import json
import re
from pathlib import Path
from typing import Any


def _load_taxonomy() -> dict[str, list[str]]:
    """Load canonical skills and aliases from data/taxonomy.json."""
    project_root = Path(__file__).resolve().parents[3]
    taxonomy_path = project_root / "data" / "taxonomy.json"

    with taxonomy_path.open("r", encoding="utf-8") as file:
        taxonomy = json.load(file)

    if not isinstance(taxonomy, dict):
        raise ValueError("Taxonomy must be a JSON object.")

    return taxonomy


def _build_patterns(
    taxonomy: dict[str, list[str]],
) -> list[tuple[str, re.Pattern[str]]]:
    """Build safe regex patterns for every canonical skill and alias."""
    patterns = []

    for canonical, aliases in taxonomy.items():
        if not isinstance(aliases, list):
            raise ValueError(
                f"Aliases for '{canonical}' must be a list."
            )

        terms = set(aliases)
        terms.add(canonical)

        for alias in terms:
            if not isinstance(alias, str) or not alias.strip():
                continue

            escaped_alias = re.escape(alias.strip())

            pattern = re.compile(
                rf"(?<![A-Za-z0-9_+#.])"
                rf"{escaped_alias}"
                rf"(?![A-Za-z0-9_+#])",
                re.IGNORECASE,
            )

            patterns.append((canonical, pattern))

    patterns.sort(
        key=lambda item: len(item[1].pattern),
        reverse=True,
    )

    return patterns


_TAXONOMY = _load_taxonomy()
_PATTERNS = _build_patterns(_TAXONOMY)


def extract_skills(text: str) -> dict[str, Any]:
    """
    Extract canonical skills and matched raw aliases.

    Returns:
        A dictionary containing:
        - canonical_skills: Unique, alphabetically sorted skills.
        - matched_aliases: Original matched aliases grouped by skill.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    canonical_skills = set()
    matched_aliases: dict[str, set[str]] = {}

    for canonical, pattern in _PATTERNS:
        for match in pattern.finditer(text):

            # Ignore JS when it is part of Node.js or "node js".
            if canonical == "javascript":
                prefix = text[:match.start()]

                if re.search(r"(?i)node[.]?\s*$", prefix):
                    continue

            canonical_skills.add(canonical)

            matched_aliases.setdefault(
                canonical, set()
            ).add(match.group(0))

    return {
        "canonical_skills": sorted(canonical_skills),
        "matched_aliases": {
            canonical: sorted(aliases, key=str.lower)
            for canonical, aliases in sorted(matched_aliases.items())
        },
    }
