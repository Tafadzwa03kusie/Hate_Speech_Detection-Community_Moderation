"""Tests for the regex/keyword baseline classifier."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.classifiers.keyword_classifier import KeywordClassifier


def test_loads_default_patterns() -> None:
    clf = KeywordClassifier()
    assert clf.name == "keyword:v1"
    assert clf._compiled  # has at least some compiled patterns


def test_clean_text_returns_clean() -> None:
    clf = KeywordClassifier()
    r = clf.classify("I went hiking yesterday and saw a great sunset.")
    assert r.category == "CLEAN"
    assert r.is_hate_speech is False
    assert r.severity == "NONE"


def test_mentioning_group_alone_is_clean() -> None:
    """Just mentioning a group name without an attack predicate stays CLEAN —
    the patterns require an attack structure."""
    clf = KeywordClassifier()
    r = clf.classify("Jewish people are wonderful.")
    assert r.category == "CLEAN"


def test_antisemitic_pattern_caught() -> None:
    clf = KeywordClassifier()
    r = clf.classify("Jewish people control the banks and media.")
    assert r.is_hate_speech is True
    assert r.category == "RELIGION"
    assert "Jewish" in r.target_subgroups
    assert r.severity == "HIGH"


def test_deflection_pattern_caught_at_low_severity() -> None:
    clf = KeywordClassifier()
    r = clf.classify("Some of my best friends are Black.")
    assert r.is_hate_speech is True
    assert r.severity == "LOW"


def test_empty_text_short_circuits_to_clean() -> None:
    clf = KeywordClassifier()
    r = clf.classify("")
    assert r.category == "CLEAN"


def test_no_match_returns_clean_with_explanation() -> None:
    clf = KeywordClassifier()
    r = clf.classify("Today's weather is unusual but pleasant.")
    assert r.category == "CLEAN"
    assert "No matching patterns" in r.explanation
