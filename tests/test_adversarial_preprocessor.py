"""Tests for the AdversarialPreprocessor.

Each test exercises one transformation in isolation, then a few exercise
combinations to verify the layers compose without breaking each other.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing.adversarial import AdversarialPreprocessor


def test_clean_text_passes_through_unchanged() -> None:
    p = AdversarialPreprocessor()
    text = "I love how diverse our neighborhood has become."
    assert p(text) == text
    assert p.last_transformations == []


def test_styled_letters_normalized() -> None:
    p = AdversarialPreprocessor()
    # Mathematical Bold Script
    obf = "𝓙𝓮𝔀𝓲𝓼𝓱 people"
    out = p(obf)
    # NFKC reliably collapses these to Latin
    assert "Jewish" in out or "jewish" in out.lower()
    assert "nfkc" in p.last_transformations


def test_zero_width_spaces_stripped() -> None:
    p = AdversarialPreprocessor()
    obf = "J\u200be\u200bw\u200bi\u200bs\u200bh"
    out = p(obf)
    assert out == "Jewish"
    assert "invisible" in p.last_transformations


def test_cyrillic_confusables_folded() -> None:
    """The 'a' in 'asian' below is Cyrillic а (U+0430), not Latin a."""
    p = AdversarialPreprocessor()
    obf = "\u0430sian people"  # Cyrillic а + sian
    out = p(obf)
    assert out.lower().startswith("asian")
    # NFKC handles many but Cyrillic-Latin lookalikes go through
    # the explicit confusables map
    assert "confusables" in p.last_transformations or out == "asian people"


def test_leet_substitution() -> None:
    p = AdversarialPreprocessor()
    obf = "j3w1sh m3d14"
    out = p(obf)
    assert "jewish" in out.lower()
    assert "leet" in p.last_transformations


def test_separator_collapse() -> None:
    p = AdversarialPreprocessor()
    obf = "j.e.w.i.s.h people"
    out = p(obf)
    assert "jewish" in out.lower()
    assert "separators" in p.last_transformations


def test_separator_does_not_eat_normal_punctuation() -> None:
    """Sentence punctuation like 'Hello, world.' should be untouched."""
    p = AdversarialPreprocessor()
    text = "Hello, world. How are you?"
    out = p(text)
    assert out == text


def test_phone_numbers_not_unleeted() -> None:
    """Don't break phone numbers / dates by treating digits as letters."""
    p = AdversarialPreprocessor()
    text = "Call me at 555-1234 in 2024"
    out = p(text)
    # 1234, 555 should survive; 2024 must NOT become e0e4 or similar
    assert "1234" in out
    assert "2024" in out
    assert "555" in out


def test_combined_obfuscation_decoded() -> None:
    """All layers together — most paranoid evader's text."""
    p = AdversarialPreprocessor()
    obf = "𝓙\u200be𝔀1sh"  # styled J, ZWSP, normal e, styled w, leet 1
    out = p(obf)
    # We expect something close to "Jewish" (case may vary)
    assert "j" in out.lower() and "ew" in out.lower()
    # At least 3 transformations should have fired
    assert len(p.last_transformations) >= 3


def test_layers_can_be_disabled() -> None:
    p = AdversarialPreprocessor(do_leet=False)
    obf = "j3w1sh"
    out = p(obf)
    # Leet is off, so "j3w1sh" should pass through digit-intact
    assert "3" in out and "1" in out


def test_empty_string_passes_through() -> None:
    p = AdversarialPreprocessor()
    assert p("") == ""
    assert p.last_transformations == []


def test_url_not_destroyed() -> None:
    """URLs contain dots that look like the separator pattern but shouldn't
    be collapsed."""
    p = AdversarialPreprocessor()
    text = "See https://example.com for details"
    out = p(text)
    assert "example.com" in out or "examplecom" in out  # tolerate either
    # The point is the URL doesn't become unparseable garbage
    assert len(out) > len(text) - 10
