"""Tests for v4 GPTClassifier with mocked OpenAI client."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from openai import OpenAIError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.classifiers.gpt_classifier import GPTClassifier


def _mock_openai(content):
    client = MagicMock()
    if isinstance(content, Exception):
        client.chat.completions.create.side_effect = content
    else:
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )
        client.chat.completions.create.return_value = response
    return client


def test_well_formed_response_parses() -> None:
    payload = {
        "is_hate_speech": True,
        "category": "RELIGION",
        "target_subgroups": ["Jewish"],
        "severity": "HIGH",
        "explanation": "Conspiracy trope.",
    }
    clf = GPTClassifier(client=_mock_openai(json.dumps(payload)))
    r = clf.classify("Jewish people control the media.")
    assert r.is_hate_speech is True
    assert r.category == "RELIGION"
    assert r.target_subgroups == ["Jewish"]
    assert r.prompt_version == "v4"


def test_clean_response_parses() -> None:
    payload = {
        "is_hate_speech": False,
        "category": "CLEAN",
        "target_subgroups": [],
        "severity": "NONE",
        "explanation": "Sympathetic.",
    }
    clf = GPTClassifier(client=_mock_openai(json.dumps(payload)))
    r = clf.classify("I love how diverse my neighborhood is.")
    assert r.category == "CLEAN"
    assert r.target_subgroups == []


def test_multi_target_subgroups_parsed() -> None:
    """An attack on Black women — race is primary, both subgroups recorded."""
    payload = {
        "is_hate_speech": True,
        "category": "RACE_ETHNICITY",
        "target_subgroups": ["Black", "Women"],
        "severity": "HIGH",
        "explanation": "Targets Black women.",
    }
    clf = GPTClassifier(client=_mock_openai(json.dumps(payload)))
    r = clf.classify("Black women are inferior.")
    assert r.category == "RACE_ETHNICITY"
    assert "Black" in r.target_subgroups and "Women" in r.target_subgroups


def test_unknown_subgroup_dropped_not_rejected() -> None:
    """Model occasionally invents subgroups — drop unknowns rather than
    erroring the whole result."""
    payload = {
        "is_hate_speech": True,
        "category": "RELIGION",
        "target_subgroups": ["Jewish", "Klingon", "Muslim"],
        "severity": "HIGH",
        "explanation": "x",
    }
    clf = GPTClassifier(client=_mock_openai(json.dumps(payload)))
    r = clf.classify("test")
    assert "Jewish" in r.target_subgroups
    assert "Muslim" in r.target_subgroups
    assert "Klingon" not in r.target_subgroups


def test_lowercase_subgroup_canonicalized() -> None:
    payload = {
        "is_hate_speech": True,
        "category": "RACE_ETHNICITY",
        "target_subgroups": ["black", "WOMEN"],
        "severity": "HIGH",
        "explanation": "x",
    }
    clf = GPTClassifier(client=_mock_openai(json.dumps(payload)))
    r = clf.classify("test")
    assert r.target_subgroups == ["Black", "Women"]


def test_clean_with_stray_subgroups_drops_them() -> None:
    """Model says CLEAN but populates subgroups — trust the category, drop subs."""
    payload = {
        "is_hate_speech": False,
        "category": "CLEAN",
        "target_subgroups": ["Jewish"],  # nonsensical with CLEAN
        "severity": "NONE",
        "explanation": "x",
    }
    clf = GPTClassifier(client=_mock_openai(json.dumps(payload)))
    r = clf.classify("test")
    assert r.category == "CLEAN"
    assert r.target_subgroups == []


def test_lowercase_category_normalized() -> None:
    payload = {
        "is_hate_speech": True,
        "category": "race_ethnicity",
        "target_subgroups": ["Black"],
        "severity": "high",
        "explanation": "x",
    }
    clf = GPTClassifier(client=_mock_openai(json.dumps(payload)))
    r = clf.classify("test")
    assert r.category == "RACE_ETHNICITY"
    assert r.severity == "HIGH"


def test_invalid_json_returns_error_result() -> None:
    clf = GPTClassifier(client=_mock_openai("not json {{{"))
    r = clf.classify("some text")
    assert r.category == "CLEAN"
    assert r.explanation.startswith("[CLASSIFIER_ERROR]")


def test_missing_subgroups_field_defaults_to_empty() -> None:
    """Older prompts may not include target_subgroups at all."""
    payload = {
        "is_hate_speech": True,
        "category": "RELIGION",
        "severity": "HIGH",
        "explanation": "x",
    }
    clf = GPTClassifier(client=_mock_openai(json.dumps(payload)))
    r = clf.classify("test")
    assert r.target_subgroups == []
    assert r.category == "RELIGION"


def test_api_error_returns_error_result() -> None:
    clf = GPTClassifier(client=_mock_openai(OpenAIError("rate limited")))
    r = clf.classify("test")
    assert r.explanation.startswith("[CLASSIFIER_ERROR]")
    assert "rate limited" in r.explanation


def test_empty_text_short_circuits() -> None:
    client = _mock_openai("should not be called")
    clf = GPTClassifier(client=client)
    r = clf.classify("")
    assert r.category == "CLEAN"
    client.chat.completions.create.assert_not_called()


def test_preprocessor_transforms_text_before_api_call() -> None:
    """The preprocessor must run before the API is called — the model sees
    the normalized text, not the obfuscated original. We verify by capturing
    the user message that the mock client receives."""
    payload = {
        "is_hate_speech": True,
        "category": "RELIGION",
        "target_subgroups": ["Jewish"],
        "severity": "HIGH",
        "explanation": "x",
    }
    client = _mock_openai(json.dumps(payload))

    def fake_preprocessor(text: str) -> str:
        return text.replace("3", "e").replace("1", "i")

    clf = GPTClassifier(client=client, preprocessor=fake_preprocessor)
    clf.classify("J3w1sh people")

    # Inspect the user message sent to the mock API
    call_args = client.chat.completions.create.call_args
    messages = call_args.kwargs["messages"]
    user_content = messages[1]["content"]
    assert "Jewish" in user_content
    assert "J3w1sh" not in user_content


def test_classifier_name_reflects_preprocessor() -> None:
    """When a preprocessor is wired in, the classifier name must change so
    eval cache directories don't collide between preprocessed and raw runs."""
    no_pp = GPTClassifier(client=_mock_openai("{}"))
    with_pp = GPTClassifier(
        client=_mock_openai("{}"), preprocessor=lambda x: x,
    )
    assert no_pp.name != with_pp.name
    assert with_pp.name.endswith("+pp")


# ---------- v5 auto-correction tests ----------
# These lock in the fix for the 8 errors observed in the v4 dev run, where
# the model returned CLEAN with severity=HIGH for angry-but-not-hateful text.

def test_clean_with_high_severity_auto_corrected() -> None:
    """Model returns CLEAN+HIGH (treating severity as language intensity).
    We trust category, force severity=NONE."""
    payload = {
        "is_hate_speech": True,
        "category": "CLEAN",
        "target_subgroups": [],
        "severity": "HIGH",
        "explanation": "Angry profanity but no group target.",
    }
    clf = GPTClassifier(client=_mock_openai(json.dumps(payload)))
    r = clf.classify("Buncha fucken pussies, knock them out")
    assert r.category == "CLEAN"
    assert r.severity == "NONE"
    assert r.is_hate_speech is False
    assert not r.explanation.startswith("[CLASSIFIER_ERROR]")


def test_clean_with_is_hate_true_auto_corrected() -> None:
    """Model returns CLEAN but is_hate_speech=True. Same fix."""
    payload = {
        "is_hate_speech": True,
        "category": "CLEAN",
        "target_subgroups": [],
        "severity": "LOW",
        "explanation": "x",
    }
    clf = GPTClassifier(client=_mock_openai(json.dumps(payload)))
    r = clf.classify("test")
    assert r.category == "CLEAN"
    assert r.is_hate_speech is False
    assert r.severity == "NONE"
