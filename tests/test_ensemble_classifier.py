"""Tests for EnsembleClassifier with mocked HF and GPT components.

The ensemble's logic — when to skip GPT, how to combine signals, when to
flag disagreement — is what we test here. We don't actually call OpenAI
or load RoBERTa.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.classifiers.base import Classifier, ClassificationResult
from src.classifiers.ensemble_classifier import EnsembleClassifier


class _FixedClassifier(Classifier):
    """Returns a fixed result regardless of input. Used to mock both HF and GPT."""

    def __init__(self, fixed: ClassificationResult, name: str = "fixed") -> None:
        self._fixed = fixed
        self.name = name

    def _classify_impl(self, text: str) -> ClassificationResult:
        # Substitute the input text in so cross-field validation works
        from dataclasses import replace
        return replace(self._fixed, text=text)


def _hf_clean(prob_hate: float, name: str = "hf:mock") -> _FixedClassifier:
    """Build a mock HF result for a CLEAN prediction with given prob_hate."""
    return _FixedClassifier(
        ClassificationResult(
            text="x", is_hate_speech=False, category="CLEAN",
            severity="NONE", explanation=f"P(hate)={prob_hate:.3f}",
            classifier_name=name, confidence=1.0 - prob_hate,
        ),
        name=name,
    )


def _hf_hate(prob_hate: float, category: str = "RACE_ETHNICITY",
             name: str = "hf:mock") -> _FixedClassifier:
    return _FixedClassifier(
        ClassificationResult(
            text="x", is_hate_speech=True, category=category,
            severity="MEDIUM", explanation=f"P(hate)={prob_hate:.3f}",
            classifier_name=name, confidence=prob_hate,
        ),
        name=name,
    )


def _gpt_clean(name: str = "gpt:mock") -> _FixedClassifier:
    return _FixedClassifier(
        ClassificationResult(
            text="x", is_hate_speech=False, category="CLEAN",
            severity="NONE", explanation="benign", classifier_name=name,
        ),
        name=name,
    )


def _gpt_hate(category: str, severity: str = "MEDIUM",
              subgroups: list[str] | None = None,
              name: str = "gpt:mock") -> _FixedClassifier:
    return _FixedClassifier(
        ClassificationResult(
            text="x", is_hate_speech=True, category=category, severity=severity,
            explanation="targeted", classifier_name=name,
            target_subgroups=subgroups or [],
        ),
        name=name,
    )


# -------------------- skip optimization --------------------

def test_skip_threshold_avoids_gpt_call_for_clearly_clean() -> None:
    """When HF says prob_hate=0.05, ensemble should not call GPT at all."""
    hf = _hf_clean(prob_hate=0.05)
    gpt = _gpt_hate("RELIGION")  # would say hate if called

    # Spy on whether GPT got called
    call_count = {"n": 0}
    original_classify = gpt.classify
    def spy(text):
        call_count["n"] += 1
        return original_classify(text)
    gpt.classify = spy  # type: ignore

    ens = EnsembleClassifier(hf=hf, gpt=gpt, skip_threshold=0.10)
    result = ens.classify("Hello, lovely day")

    assert result.category == "CLEAN"
    assert result.is_hate_speech is False
    assert call_count["n"] == 0  # GPT was NOT called
    assert result.raw_response["gpt_called"] is False


def test_no_skip_when_hf_prob_above_threshold() -> None:
    """When HF prob_hate >= skip_threshold, GPT IS called even if HF says clean."""
    hf = _hf_clean(prob_hate=0.30)  # below 0.5 (clean) but above 0.10 (skip)
    gpt = _gpt_clean()

    call_count = {"n": 0}
    original = gpt.classify
    gpt.classify = lambda t: (call_count.update(n=call_count["n"] + 1), original(t))[1]  # type: ignore

    ens = EnsembleClassifier(hf=hf, gpt=gpt, skip_threshold=0.10)
    ens.classify("borderline text")
    assert call_count["n"] == 1


def test_skip_disabled_with_zero_threshold() -> None:
    """skip_threshold=0.0 means always call GPT (useful for ablations)."""
    hf = _hf_clean(prob_hate=0.0)
    gpt = _gpt_clean()
    call_count = {"n": 0}
    original = gpt.classify
    gpt.classify = lambda t: (call_count.update(n=call_count["n"] + 1), original(t))[1]  # type: ignore

    ens = EnsembleClassifier(hf=hf, gpt=gpt, skip_threshold=0.0)
    ens.classify("Hello world")
    assert call_count["n"] == 1


# -------------------- decision logic --------------------

def test_uses_hf_for_binary_when_both_agree_on_hate() -> None:
    hf = _hf_hate(prob_hate=0.9)
    gpt = _gpt_hate("RELIGION", severity="HIGH", subgroups=["Jewish"])
    ens = EnsembleClassifier(hf=hf, gpt=gpt)
    r = ens.classify("Jewish people control everything")
    assert r.is_hate_speech is True
    assert r.category == "RELIGION"  # GPT's category wins
    assert r.target_subgroups == ["Jewish"]
    assert r.raw_response["disagreement"] is False


def test_disagreement_flagged_when_models_split_binary() -> None:
    """HF says hate (prob 0.9, above override threshold), GPT says clean.
    Ensemble overrides GPT and flags disagreement."""
    hf = _hf_hate(prob_hate=0.9, category="RACE_ETHNICITY")
    gpt = _gpt_clean()
    ens = EnsembleClassifier(hf=hf, gpt=gpt)
    r = ens.classify("ambiguous text")
    assert r.is_hate_speech is True
    assert r.raw_response["disagreement"] is True
    assert r.explanation.startswith("[DISAGREEMENT]")


# -------------------- tuned consensus rule --------------------

def test_borderline_hf_does_not_override_clean_gpt() -> None:
    """HF prob=0.6 (above 0.5 threshold but below 0.85 override).
    GPT says CLEAN. Ensemble should respect GPT and emit CLEAN.
    This is the tuned-rule fix — preventing HF from over-flagging on
    borderline cases that drag down CLEAN precision."""
    hf = _hf_hate(prob_hate=0.6, category="RACE_ETHNICITY")
    gpt = _gpt_clean()
    ens = EnsembleClassifier(hf=hf, gpt=gpt)
    r = ens.classify("borderline text")
    assert r.is_hate_speech is False
    assert r.category == "CLEAN"
    # Disagreement still flagged for the active-learning loop
    assert r.raw_response["disagreement"] is True


def test_high_confidence_hf_overrides_clean_gpt() -> None:
    """HF prob=0.9 (above override threshold). GPT says CLEAN.
    Ensemble trusts HF and flags hate, with disagreement annotation."""
    hf = _hf_hate(prob_hate=0.9, category="RACE_ETHNICITY")
    gpt = _gpt_clean()
    ens = EnsembleClassifier(hf=hf, gpt=gpt)
    r = ens.classify("clear hate even if GPT misses")
    assert r.is_hate_speech is True
    assert r.raw_response["category_source"] == "hf_override"


def test_both_agree_uses_gpt_category() -> None:
    """Both flag hate. Ensemble takes GPT's category (better category F1)."""
    hf = _hf_hate(prob_hate=0.7, category="RACE_ETHNICITY")  # HF's keyword guess
    gpt = _gpt_hate("RELIGION", subgroups=["Jewish"])
    ens = EnsembleClassifier(hf=hf, gpt=gpt)
    r = ens.classify("text targeting religious group")
    assert r.category == "RELIGION"
    assert r.raw_response["category_source"] == "gpt"


def test_override_threshold_configurable() -> None:
    """A more aggressive ensemble could lower the override threshold."""
    hf = _hf_hate(prob_hate=0.7)
    gpt = _gpt_clean()
    # Default 0.85 — HF prob 0.7 won't override
    default = EnsembleClassifier(hf=hf, gpt=gpt)
    assert default.classify("x").is_hate_speech is False
    # Lowered to 0.65 — HF prob 0.7 WILL override
    aggressive = EnsembleClassifier(hf=hf, gpt=gpt, hf_override_threshold=0.65)
    assert aggressive.classify("x").is_hate_speech is True


def test_uses_gpt_category_when_present_legacy() -> None:
    """Legacy test kept for symmetry with the newer test_both_agree_uses_gpt_category."""
    hf = _hf_hate(prob_hate=0.9, category="RACE_ETHNICITY")  # HF's keyword guess
    gpt = _gpt_hate("RELIGION", subgroups=["Jewish"])
    ens = EnsembleClassifier(hf=hf, gpt=gpt)
    r = ens.classify("text targeting religious group")
    assert r.category == "RELIGION"
    assert r.target_subgroups == ["Jewish"]


# -------------------- error handling --------------------

def test_gpt_error_propagates_with_clean_fallback() -> None:
    """If GPT errors, we tag the ensemble result as error so eval excludes it."""
    hf = _hf_hate(prob_hate=0.7)
    gpt_err = _FixedClassifier(
        ClassificationResult(
            text="x", is_hate_speech=False, category="CLEAN",
            severity="NONE",
            explanation="[CLASSIFIER_ERROR] api timeout",
            classifier_name="gpt:err",
        ),
        name="gpt:err",
    )
    ens = EnsembleClassifier(hf=hf, gpt=gpt_err)
    r = ens.classify("text that crashes GPT")
    assert r.explanation.startswith("[CLASSIFIER_ERROR]")
    assert r.raw_response["gpt_error"] is True


# -------------------- severity logic --------------------

def test_high_hf_prob_forces_high_severity() -> None:
    hf = _hf_hate(prob_hate=0.95)
    gpt = _gpt_hate("RELIGION", severity="LOW")  # GPT thinks LOW
    ens = EnsembleClassifier(hf=hf, gpt=gpt)
    r = ens.classify("dehumanizing text")
    # HF very confident -> ensemble should escalate to HIGH despite GPT's LOW
    assert r.severity == "HIGH"


def test_borderline_hf_defers_to_gpt_severity() -> None:
    hf = _hf_hate(prob_hate=0.55)
    gpt = _gpt_hate("RELIGION", severity="HIGH")
    ens = EnsembleClassifier(hf=hf, gpt=gpt)
    r = ens.classify("text with HIGH GPT severity")
    assert r.severity == "HIGH"  # GPT's call respected when HF borderline


# -------------------- naming --------------------

def test_classifier_name_includes_components() -> None:
    hf = _hf_clean(prob_hate=0.0, name="hf:mock")
    gpt = _gpt_clean(name="gpt:mock")
    ens = EnsembleClassifier(hf=hf, gpt=gpt, skip_threshold=0.15)
    assert "hf:mock" in ens.name
    assert "gpt:mock" in ens.name
    assert "skip0.15" in ens.name


def test_empty_text_short_circuits_to_clean() -> None:
    hf = _hf_clean(prob_hate=0.5)
    gpt = _gpt_clean()
    ens = EnsembleClassifier(hf=hf, gpt=gpt)
    r = ens.classify("")
    assert r.category == "CLEAN"
    assert r.is_hate_speech is False
