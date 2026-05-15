"""Tests for ``src/bot/policy.py``.

Pure-function tests with no I/O. Verify the conservative-mode policy
matches the documented decision precedence.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bot.policy import (
    EMOJI_DISAGREEMENT,
    EMOJI_HATE_HIGH,
    EMOJI_HATE_MEDIUM,
    decide_action,
    should_skip_message,
)
from src.classifiers.base import ClassificationResult


def _clean_result() -> ClassificationResult:
    return ClassificationResult(
        text="Hello!", is_hate_speech=False, category="CLEAN",
        severity="NONE", explanation="benign", classifier_name="test",
    )


def _hate(severity: str, raw: dict | None = None) -> ClassificationResult:
    return ClassificationResult(
        text="hateful text", is_hate_speech=True, category="RACE_ETHNICITY",
        severity=severity, explanation="hateful", classifier_name="test",
        target_subgroups=["Black"], raw_response=raw,
    )


# ---------- decide_action ----------

def test_clean_message_is_log_only() -> None:
    action = decide_action(_clean_result())
    assert action.action_type == "logged"
    assert action.reaction_emoji is None
    assert action.log_only is True


def test_high_severity_hate_gets_warning_emoji() -> None:
    action = decide_action(_hate("HIGH"))
    assert action.action_type == "reacted"
    assert action.reaction_emoji == EMOJI_HATE_HIGH


def test_medium_severity_hate_gets_red_flag() -> None:
    action = decide_action(_hate("MEDIUM"))
    assert action.action_type == "reacted"
    assert action.reaction_emoji == EMOJI_HATE_MEDIUM


def test_low_severity_hate_logs_without_emoji() -> None:
    """LOW-severity hate is logged but doesn't react — avoids noise."""
    action = decide_action(_hate("LOW"))
    assert action.action_type == "logged"
    assert action.reaction_emoji is None


def test_disagreement_on_clean_verdict_gets_robot_emoji() -> None:
    """Even on a CLEAN verdict, ensemble disagreement triggers review."""
    result = ClassificationResult(
        text="x", is_hate_speech=False, category="CLEAN",
        severity="NONE", explanation="ensemble disagreed",
        classifier_name="ensemble:test",
        raw_response={"disagreement": True},
    )
    action = decide_action(result)
    assert action.reaction_emoji == EMOJI_DISAGREEMENT


def test_high_severity_hate_takes_precedence_over_disagreement() -> None:
    """HIGH-severity warning beats robot emoji when both apply."""
    result = _hate("HIGH", raw={"disagreement": True})
    action = decide_action(result)
    assert action.reaction_emoji == EMOJI_HATE_HIGH


def test_no_disagreement_field_is_safe() -> None:
    """Classifiers without raw_response don't crash the policy."""
    result = _clean_result()
    assert result.raw_response is None
    action = decide_action(result)
    assert action.reaction_emoji is None


# ---------- should_skip_message ----------

def test_skip_bot_authored() -> None:
    skip, reason = should_skip_message("hello world", author_is_bot=True)
    assert skip is True
    assert reason == "author_is_bot"


def test_skip_empty_text() -> None:
    skip, reason = should_skip_message("", author_is_bot=False)
    assert skip is True
    assert reason == "empty_text"


def test_skip_whitespace_only() -> None:
    skip, reason = should_skip_message("   \n\t  ", author_is_bot=False)
    assert skip is True
    assert reason == "empty_text"


def test_skip_too_short() -> None:
    skip, reason = should_skip_message("ok", author_is_bot=False)
    assert skip is True
    assert reason == "too_short"


def test_dont_skip_normal_message() -> None:
    skip, reason = should_skip_message("Hello, this is a real message",
                                       author_is_bot=False)
    assert skip is False
    assert reason == ""


def test_three_chars_minimum_is_inclusive() -> None:
    """3 chars is the boundary — should NOT be skipped."""
    skip, reason = should_skip_message("yes", author_is_bot=False)
    assert skip is False
