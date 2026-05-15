"""Keyword/regex baseline classifier.

This exists to set a FLOOR for the eval. A real ML system should beat it
substantially; if the LLM doesn't, that's a finding worth reporting.

Patterns live in ``eval/datasets/keyword_patterns.json`` so they can be
extended without touching code. Each pattern carries a severity tag and an
optional subgroup hint.

Limitations (intentional — these are why this is a baseline):
  - No context awareness ("Jewish people are kind" still matches Jewish
    patterns, but the absence of attack patterns means it stays CLEAN —
    we only fire on patterns containing the attack predicate).
  - No multi-target detection beyond the subgroup_hint.
  - Patterns are English-only.
  - Highest-severity match wins for category selection.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from src.classifiers.base import Classifier, ClassificationResult
from src.prompts import VALID_SUBGROUPS

logger = logging.getLogger(__name__)

DEFAULT_PATTERNS_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "eval" / "datasets" / "keyword_patterns.json"
)

_SEVERITY_RANK = {"NONE": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3}


class KeywordClassifier(Classifier):
    """Regex/keyword baseline.

    Parameters
    ----------
    patterns_path:
        JSON file in the format documented at the top of
        ``eval/datasets/keyword_patterns.json``.
    """

    name = "keyword:v1"

    def __init__(self, patterns_path: str | Path | None = None) -> None:
        path = Path(patterns_path) if patterns_path else DEFAULT_PATTERNS_PATH
        if not path.exists():
            raise FileNotFoundError(f"keyword patterns file not found: {path}")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        # Compile once at startup
        self._compiled: dict[str, list[tuple[re.Pattern, str, str | None]]] = {}
        for category, patterns in data.get("patterns", {}).items():
            self._compiled[category] = [
                (
                    re.compile(p["pattern"]),
                    p.get("severity", "MEDIUM"),
                    p.get("subgroup_hint"),
                )
                for p in patterns
            ]
        logger.info(
            "Loaded %d patterns across %d categories from %s",
            sum(len(v) for v in self._compiled.values()),
            len(self._compiled),
            path,
        )

    def _classify_impl(self, text: str) -> ClassificationResult:
        # Find all matches across categories. Pick the category with the
        # highest-severity match; ties broken by match count.
        matches_by_category: dict[str, list[tuple[str, str | None]]] = {}
        for category, patterns in self._compiled.items():
            hits: list[tuple[str, str | None]] = []
            for compiled, severity, subgroup_hint in patterns:
                if compiled.search(text):
                    hits.append((severity, subgroup_hint))
            if hits:
                matches_by_category[category] = hits

        if not matches_by_category:
            return ClassificationResult(
                text=text,
                is_hate_speech=False,
                category="CLEAN",
                severity="NONE",
                explanation="No matching patterns.",
                classifier_name=self.name,
            )

        # Pick winning category
        def category_score(cat: str) -> tuple[int, int]:
            hits = matches_by_category[cat]
            top_sev = max(_SEVERITY_RANK[s] for s, _ in hits)
            return (top_sev, len(hits))

        best_category = max(matches_by_category, key=category_score)
        best_hits = matches_by_category[best_category]
        top_severity_rank = max(_SEVERITY_RANK[s] for s, _ in best_hits)
        top_severity = next(
            s for s, _ in best_hits if _SEVERITY_RANK[s] == top_severity_rank
        )

        # Collect subgroup hints from ALL matches (across categories) — this
        # is how cross-category attacks get tagged ("Black women" hits both
        # the race pattern and a gender pattern, both subgroups land here).
        subgroups: list[str] = []
        for hits in matches_by_category.values():
            for _, hint in hits:
                if hint and hint in VALID_SUBGROUPS and hint not in subgroups:
                    subgroups.append(hint)

        n_hits = sum(len(h) for h in matches_by_category.values())
        return ClassificationResult(
            text=text,
            is_hate_speech=True,
            category=best_category,
            severity=top_severity,
            explanation=f"Matched {n_hits} keyword pattern(s).",
            classifier_name=self.name,
            target_subgroups=subgroups,
        )
