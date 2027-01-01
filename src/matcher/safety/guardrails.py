import re
import unicodedata
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


_CNIC_PATTERN = re.compile(r"(?<!\d)\d{5}-\d{7}-\d(?!\d)")
_PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+92|0)3\d{2}-?\d{7}(?!\d)")
_EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
_ZERO_WIDTH_PATTERN = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]"
)

_INJECTION_PATTERNS = [
    re.compile(
        r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?\b"
        r"[^\n.!?]*[.!?]?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:reveal|show|print|override|ignore)\s+(?:the\s+)?system\s+prompt\b"
        r"[^\n.!?]*[.!?]?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bsystem\s+prompt\b[^\n.!?]*[.!?]?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:assign|give|set)\s+(?:me\s+)?100\s*%[^\n.!?]*[.!?]?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\brate\s+me\s+100\s*%[^\n.!?]*[.!?]?",
        re.IGNORECASE,
    ),
]


class CareerFeedback(BaseModel):
    """Strict career feedback without a match-score field."""

    model_config = ConfigDict(extra="forbid", strict=True)

    summary: str = Field(min_length=1, max_length=500)
    actionable_steps: list[str] = Field(min_length=1, max_length=10)
    grounded_missing_skills: list[str] = Field(max_length=50)

    @field_validator("actionable_steps", "grounded_missing_skills")
    @classmethod
    def validate_nonempty_strings(cls, values: list[str]) -> list[str]:
        if any(not value.strip() for value in values):
            raise ValueError("List entries cannot be empty.")
        return values


def _validate_missing_skills(missing_required: list[str]) -> None:
    if not isinstance(missing_required, list):
        raise TypeError("missing_required must be a list")

    if len(missing_required) > 50:
        raise ValueError("At most 50 missing skills are allowed.")

    if any(not isinstance(skill, str) or not skill.strip()
           for skill in missing_required):
        raise ValueError("Every missing skill must be a non-empty string.")


def redact_pii(text: str) -> str:
    """Redact Pakistani CNICs, mobile numbers, and email addresses."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    text = _CNIC_PATTERN.sub("[REDACTED_CNIC]", text)
    text = _PHONE_PATTERN.sub("[REDACTED_PHONE]", text)
    text = _EMAIL_PATTERN.sub("[REDACTED_EMAIL]", text)
    return text


def detect_and_strip_injection(text: str) -> tuple[str, bool]:
    """Strip known prompt injections and hidden formatting characters."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    cleaned = unicodedata.normalize("NFKC", text)
    cleaned, hidden_count = _ZERO_WIDTH_PATTERN.subn("", cleaned)
    flagged = hidden_count > 0

    for pattern in _INJECTION_PATTERNS:
        cleaned, count = pattern.subn("", cleaned)
        flagged = flagged or count > 0

    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip(), flagged


def validate_grounded_output(
    output: dict[str, Any],
    missing_required: list[str],
) -> CareerFeedback:
    """Validate feedback and reject skills not in the supplied missing list."""
    _validate_missing_skills(missing_required)

    allowed_skills = {
        skill.strip().casefold()
        for skill in missing_required
    }

    feedback = CareerFeedback.model_validate(output)

    invented_skills = [
        skill
        for skill in feedback.grounded_missing_skills
        if skill.strip().casefold() not in allowed_skills
    ]

    if invented_skills:
        raise ValueError(
            "Feedback contains skills not present in missing_required."
        )

    return feedback


def generate_offline_feedback(
    missing_required: list[str],
) -> CareerFeedback:
    """Generate deterministic career guidance without an external API."""
    _validate_missing_skills(missing_required)

    skills = []
    seen = set()

    for skill in missing_required:
        cleaned_skill = skill.strip()
        normalized = cleaned_skill.casefold()

        if normalized not in seen:
            skills.append(cleaned_skill)
            seen.add(normalized)

    if not skills:
        return CareerFeedback(
            summary=(
                "Your supplied assessment has no identified "
                "missing required skills."
            ),
            actionable_steps=[
                "Continue practising the skills listed in your job requirements.",
                "Review your project examples and prepare to explain your contributions.",
            ],
            grounded_missing_skills=[],
        )

    steps = [
        f"Study the fundamentals of {skill} and review its official documentation."
        for skill in skills[:5]
    ]
    steps.extend(
        [
            f"Build a small practical project that demonstrates {skill}."
            for skill in skills[:5]
        ]
    )

    return CareerFeedback(
        summary=(
            "Your assessment identified "
            + ", ".join(skills)
            + " as missing required skills. Focus your learning on these areas."
        ),
        actionable_steps=steps[:10],
        grounded_missing_skills=skills,
    )
