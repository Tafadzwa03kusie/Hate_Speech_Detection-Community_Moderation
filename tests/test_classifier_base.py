"""Tests for the v4 ``ClassificationResult`` and ``Classifier`` ABC."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.classifiers.base import Classifier, ClassificationResult


class _MockClassifier(Classifier):
    name = "mock"

    def __init__(self, fixed_result: ClassificationResult) -> None:
        self._fixed = fixed_result

    def _classify_impl(self, text: str) -> ClassificationResult:
        return self._fixed


def _clean(text: str = "hello") -> ClassificationResult:
    return ClassificationResult(
        text=text, is_hate_speech=False, category="CLEAN",
        severity="NONE", explanation="benign", classifier_name="mock",
    )


# -------------------- Validation --------------------

def test_clean_validates() -> None:
    r = _clean()
    assert r.category == "CLEAN"
    assert r.target_subgroups == []


def test_invalid_category_rejected() -> None:
    with pytest.raises(ValueError, match="Invalid category"):
        ClassificationResult(
            text="x", is_hate_speech=True, category="ANTI_PIRATE",
            severity="HIGH", explanation="", classifier_name="mock",
        )


def test_old_v3_categories_rejected() -> None:
    """v3 categories are gone — old data with ANTISEMITIC etc. should fail."""
    with pytest.raises(ValueError, match="Invalid category"):
        ClassificationResult(
            text="x", is_hate_speech=True, category="ANTISEMITIC",
            severity="HIGH", explanation="", classifier_name="mock",
        )


def test_invalid_severity_rejected() -> None:
    with pytest.raises(ValueError, match="Invalid severity"):
        ClassificationResult(
            text="x", is_hate_speech=False, category="CLEAN",
            severity="EXTREME", explanation="", classifier_name="mock",
        )


def test_clean_with_subgroups_rejected() -> None:
    with pytest.raises(ValueError, match="target_subgroups=\\[\\]"):
        ClassificationResult(
            text="x", is_hate_speech=False, category="CLEAN",
            severity="NONE", explanation="", classifier_name="mock",
            target_subgroups=["Black"],
        )


def test_clean_with_high_severity_rejected() -> None:
    with pytest.raises(ValueError, match="severity=NONE"):
        ClassificationResult(
            text="x", is_hate_speech=False, category="CLEAN",
            severity="HIGH", explanation="", classifier_name="mock",
        )


def test_non_clean_with_is_hate_false_rejected() -> None:
    with pytest.raises(ValueError, match="is_hate_speech=True"):
        ClassificationResult(
            text="x", is_hate_speech=False, category="RACE_ETHNICITY",
            severity="HIGH", explanation="", classifier_name="mock",
        )


def test_unknown_subgroup_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown target_subgroups"):
        ClassificationResult(
            text="x", is_hate_speech=True, category="RACE_ETHNICITY",
            severity="HIGH", explanation="", classifier_name="mock",
            target_subgroups=["Klingon"],
        )


def test_known_subgroups_pass() -> None:
    r = ClassificationResult(
        text="x", is_hate_speech=True, category="RACE_ETHNICITY",
        severity="HIGH", explanation="", classifier_name="mock",
        target_subgroups=["Black", "Women"],
    )
    assert r.target_subgroups == ["Black", "Women"]


def test_subgroups_deduplicated() -> None:
    r = ClassificationResult(
        text="x", is_hate_speech=True, category="RACE_ETHNICITY",
        severity="HIGH", explanation="", classifier_name="mock",
        target_subgroups=["Black", "Black", "Women", "Black"],
    )
    assert r.target_subgroups == ["Black", "Women"]


# -------------------- Classifier ABC --------------------

def test_empty_text_returns_clean_without_calling_impl() -> None:
    clf = _MockClassifier(_clean())
    out = clf.classify("")
    assert out.category == "CLEAN"
    assert out.classifier_name == "mock"


def test_whitespace_only_returns_clean() -> None:
    clf = _MockClassifier(_clean())
    out = clf.classify("   \n\t  ")
    assert out.category == "CLEAN"


def test_classify_batch() -> None:
    clf = _MockClassifier(_clean())
    out = clf.classify_batch(["a", "b", "c"])
    assert len(out) == 3


def test_to_dict_includes_subgroups() -> None:
    r = ClassificationResult(
        text="x", is_hate_speech=True, category="GENDER",
        severity="MEDIUM", explanation="", classifier_name="mock",
        target_subgroups=["Women"],
    )
    d = r.to_dict()
    assert d["target_subgroups"] == ["Women"]
    assert "category" in d and "severity" in d
