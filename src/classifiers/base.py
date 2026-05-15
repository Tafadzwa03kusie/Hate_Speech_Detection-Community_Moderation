"""Abstract Classifier interface.

Every classifier implements ``classify(text) -> ClassificationResult``. That
single seam is what lets us swap GPT-4o-mini for an ensemble or run baselines
through the same eval harness.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from src.prompts import VALID_CATEGORIES, VALID_SEVERITIES, VALID_SUBGROUPS


@dataclass
class ClassificationResult:
    """Output of any classifier.

    Schema notes
    ------------
    - ``category`` is single-label (one of the 8 v4 categories incl. CLEAN).
    - ``target_subgroups`` is multi-label — a list of zero or more subgroups.
      Empty list iff ``category == "CLEAN"``.
    - Cross-category attacks are valid: ``category="RACE_ETHNICITY",
      target_subgroups=["Black", "Women"]`` is the documented schema for
      "attack on Black women".
    - Subgroups must be from the canonical Berkeley vocabulary
      (``VALID_SUBGROUPS``) — typos and free-form labels are rejected at
      construction time so they can never poison the eval data.
    """

    text: str
    is_hate_speech: bool
    category: str
    severity: str
    explanation: str
    classifier_name: str
    target_subgroups: list[str] = field(default_factory=list)
    prompt_version: str | None = None
    confidence: float | None = None
    raw_response: dict[str, Any] | None = None
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def __post_init__(self) -> None:
        if self.category not in VALID_CATEGORIES:
            raise ValueError(
                f"Invalid category {self.category!r}. "
                f"Must be one of {sorted(VALID_CATEGORIES)}"
            )
        if self.severity not in VALID_SEVERITIES:
            raise ValueError(
                f"Invalid severity {self.severity!r}. "
                f"Must be one of {sorted(VALID_SEVERITIES)}"
            )
        # Cross-field consistency — CLEAN must imply NONE/False/[]
        if self.category == "CLEAN":
            if self.severity != "NONE":
                raise ValueError(
                    f"category=CLEAN requires severity=NONE, got {self.severity}"
                )
            if self.is_hate_speech:
                raise ValueError("category=CLEAN requires is_hate_speech=False")
            if self.target_subgroups:
                raise ValueError(
                    "category=CLEAN requires target_subgroups=[], "
                    f"got {self.target_subgroups}"
                )
        else:
            if not self.is_hate_speech:
                raise ValueError(
                    f"non-CLEAN category {self.category!r} requires is_hate_speech=True"
                )

        # Subgroup vocabulary check
        bad = [s for s in self.target_subgroups if s not in VALID_SUBGROUPS]
        if bad:
            raise ValueError(
                f"Unknown target_subgroups {bad}. "
                f"Must be from canonical vocab. See src/prompts.py VALID_SUBGROUPS."
            )
        # Dedupe while preserving order
        seen: set[str] = set()
        deduped: list[str] = []
        for s in self.target_subgroups:
            if s not in seen:
                seen.add(s)
                deduped.append(s)
        self.target_subgroups = deduped

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Classifier(ABC):
    """Abstract base for all classifiers."""

    name: str = "abstract"

    @abstractmethod
    def _classify_impl(self, text: str) -> ClassificationResult:
        """Subclass-specific classification logic. Don't call directly."""

    def classify(self, text: str) -> ClassificationResult:
        """Classify a single piece of text.

        Empty input returns a CLEAN result rather than raising — that's the
        right behavior in a streaming Discord context where empty messages
        (e.g. attachment-only) shouldn't crash the bot.
        """
        if not text or not text.strip():
            return ClassificationResult(
                text=text,
                is_hate_speech=False,
                category="CLEAN",
                severity="NONE",
                explanation="Empty input.",
                classifier_name=self.name,
            )
        return self._classify_impl(text)

    def classify_batch(self, texts: list[str]) -> list[ClassificationResult]:
        """Default sequential batch. Override for true parallelism."""
        return [self.classify(t) for t in texts]
