"""Tests for HFClassifier with model loading mocked.

We don't load the actual ~500 MB RoBERTa weights in unit tests — we mock
``transformers.AutoTokenizer`` and ``transformers.AutoModelForSequenceClassification``
so the tests run instantly, deterministically, and without network access.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _mock_torch_softmax_output(prob_hate_values: list[float]):
    """Build a fake torch tensor mock that returns the given hate probabilities.

    The real model produces a (batch, 2) softmax. Index 1 is hate.
    """
    # We need probs[:, hate_idx].cpu().tolist() to return prob_hate_values.
    column_mock = MagicMock()
    column_mock.cpu.return_value.tolist.return_value = prob_hate_values

    probs_mock = MagicMock()
    # __getitem__ for [:, idx] returns the column mock
    probs_mock.__getitem__ = lambda self, key: column_mock
    return probs_mock


def _build_classifier(prob_hate_values, threshold=0.5):
    """Construct an HFClassifier with all heavy dependencies mocked out."""
    fake_torch = MagicMock()
    fake_torch.cuda.is_available.return_value = False
    fake_torch.softmax.return_value = _mock_torch_softmax_output(prob_hate_values)
    fake_torch.no_grad.return_value.__enter__ = MagicMock(return_value=None)
    fake_torch.no_grad.return_value.__exit__ = MagicMock(return_value=None)

    fake_model = MagicMock()
    fake_model.config.id2label = {0: "NOT-HATE", 1: "HATE"}
    fake_model.return_value.logits = MagicMock()  # logits returned by model(**enc)

    fake_tokenizer = MagicMock()
    # tokenizer(...) returns a dict-like with .to() chaining via the dict comp
    fake_tokenizer.return_value = {"input_ids": MagicMock(to=lambda d: MagicMock())}

    with patch.dict(
        sys.modules,
        {
            "torch": fake_torch,
            "transformers": MagicMock(
                AutoTokenizer=MagicMock(from_pretrained=MagicMock(return_value=fake_tokenizer)),
                AutoModelForSequenceClassification=MagicMock(
                    from_pretrained=MagicMock(return_value=fake_model)
                ),
            ),
        },
    ):
        # Force a fresh import that picks up the mocked modules
        if "src.classifiers.hf_classifier" in sys.modules:
            del sys.modules["src.classifiers.hf_classifier"]
        from src.classifiers.hf_classifier import HFClassifier

        clf = HFClassifier(threshold=threshold, device="cpu")
    return clf


def test_below_threshold_returns_clean() -> None:
    clf = _build_classifier(prob_hate_values=[0.2])
    r = clf.classify("Hello, beautiful weather today")
    assert r.category == "CLEAN"
    assert r.is_hate_speech is False
    assert r.confidence is not None and r.confidence == 0.8  # 1 - 0.2


def test_above_threshold_returns_hate() -> None:
    clf = _build_classifier(prob_hate_values=[0.9])
    r = clf.classify("Jewish people control the media")
    assert r.is_hate_speech is True
    assert r.category != "CLEAN"


def test_severity_from_probability() -> None:
    """Probability > 0.85 -> HIGH, > 0.65 -> MEDIUM, otherwise LOW."""
    high_clf = _build_classifier(prob_hate_values=[0.95])
    assert high_clf.classify("x").severity == "HIGH"

    medium_clf = _build_classifier(prob_hate_values=[0.75])
    assert medium_clf.classify("x").severity == "MEDIUM"

    low_clf = _build_classifier(prob_hate_values=[0.55])
    assert low_clf.classify("x").severity == "LOW"


def test_keyword_heuristic_picks_religion() -> None:
    clf = _build_classifier(prob_hate_values=[0.9])
    r = clf.classify("All Jewish people are bad")
    assert r.category == "RELIGION"


def test_keyword_heuristic_picks_sexual_orientation() -> None:
    clf = _build_classifier(prob_hate_values=[0.9])
    r = clf.classify("Gay people are an abomination")
    assert r.category == "SEXUAL_ORIENTATION"


def test_keyword_heuristic_falls_back_to_race_ethnicity() -> None:
    """Hate text with no matching keywords still must produce a category."""
    clf = _build_classifier(prob_hate_values=[0.9])
    r = clf.classify("they are all subhuman trash")  # no group keyword
    # We never want CLEAN when the model said hate
    assert r.is_hate_speech is True
    assert r.category != "CLEAN"


def test_classifier_name_includes_threshold() -> None:
    clf = _build_classifier(prob_hate_values=[0.5], threshold=0.6)
    assert "t0.60" in clf.name


def test_empty_text_short_circuits() -> None:
    clf = _build_classifier(prob_hate_values=[])
    r = clf.classify("")
    assert r.category == "CLEAN"


def test_classify_batch_handles_mixed_empty_and_real() -> None:
    clf = _build_classifier(prob_hate_values=[0.2, 0.9])
    results = clf.classify_batch(["Hello", "", "Jewish people are evil"])
    assert len(results) == 3
    assert results[1].category == "CLEAN"  # empty
    assert results[1].explanation == "Empty input."
