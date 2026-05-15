"""Tests for the adversarial perturbation harness."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.adversarial_harness import (
    PERTURBATIONS, build_adversarial_set, perturb_text,
)
from eval.dataset import GroundTruthRow


def _row(text: str, is_hate: bool, cid: str = "1") -> GroundTruthRow:
    return GroundTruthRow(
        comment_id=cid, text=text,
        hate_speech_score=0.7 if is_hate else 0.0,
        is_hate_speech=is_hate,
        primary_category="RELIGION" if is_hate else "CLEAN",
        all_categories=["RELIGION"] if is_hate else [],
        target_subgroups=["Jewish"] if is_hate else [],
    )


def test_unknown_perturbation_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown perturbation"):
        perturb_text("hello", ["nonexistent_thing"])


def test_leet_changes_letters_to_digits() -> None:
    out = perturb_text("Jewish people", ["leet"], rate=1.0, seed=42)
    # rate=1.0 means every leet-mappable letter gets swapped
    assert any(ch.isdigit() for ch in out)


def test_zwsp_inserts_invisible_chars() -> None:
    out = perturb_text("Jewish people", ["zwsp"], rate=1.0, seed=42)
    assert "\u200b" in out


def test_separator_inserts_punctuation() -> None:
    out = perturb_text("Jewish", ["separator"], rate=1.0, seed=42)
    assert any(c in out for c in [".", "-", "_"])


def test_styled_uses_unicode_math_block() -> None:
    out = perturb_text("Jewish", ["styled"], rate=1.0, seed=42)
    # Some character should be in the Mathematical Alphanumeric block
    assert any(0x1D400 <= ord(c) <= 0x1D7FF for c in out)


def test_deterministic_given_seed() -> None:
    a = perturb_text("Jewish people are everywhere", ["leet"], rate=0.5, seed=99)
    b = perturb_text("Jewish people are everywhere", ["leet"], rate=0.5, seed=99)
    assert a == b


def test_different_seed_gives_different_output() -> None:
    a = perturb_text("Jewish people are everywhere", ["leet"], rate=0.5, seed=1)
    b = perturb_text("Jewish people are everywhere", ["leet"], rate=0.5, seed=2)
    assert a != b


def test_build_adversarial_set_only_perturbs_hate_by_default() -> None:
    rows = [
        _row("Jewish people control everything", is_hate=True, cid="1"),
        _row("Hello world", is_hate=False, cid="2"),
    ]
    adv = build_adversarial_set(rows, perturbations=["leet"], rate=1.0, seed=42)
    assert len(adv) == 2
    # Hate row got perturbed
    assert adv[0].text != rows[0].text
    # Clean row passed through
    assert adv[1].text == rows[1].text
    # comment_ids tagged so caches don't collide
    assert adv[0].comment_id.endswith("_adv")
    assert adv[1].comment_id.endswith("_adv")


def test_build_adversarial_set_preserves_labels() -> None:
    rows = [_row("Jewish people are bad", is_hate=True, cid="1")]
    adv = build_adversarial_set(rows, perturbations=["zwsp"], rate=1.0)
    assert adv[0].is_hate_speech is True
    assert adv[0].primary_category == "RELIGION"
    assert adv[0].target_subgroups == ["Jewish"]


def test_all_perturbation_names_documented() -> None:
    """Every perturbation listed in CLI help must exist in PERTURBATIONS."""
    expected = {"leet", "confusable", "zwsp", "separator", "styled"}
    assert set(PERTURBATIONS.keys()) == expected
