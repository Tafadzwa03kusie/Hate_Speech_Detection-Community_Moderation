"""Bot moderation policy — pure functions, no I/O.

Decides what action the bot should take based on a ``ClassificationResult``.
Pure functions = trivially testable without Discord, Supabase, or the
classifier itself.

Conservative-mode policy (Phase 4 default):
    * Always log every classification regardless of verdict
    * React with ⚠️ on flagged hate speech (HIGH severity)
    * React with 🚩 on flagged hate speech (MEDIUM severity)
    * No emoji on LOW severity, but still logged
    * React with 🤖 on ensemble disagreement (HF and GPT split) — useful
      moderator-review signal regardless of final verdict
    * Never delete messages, never timeout users — those are dashboard-
      driven moderator actions, not bot-automated ones

The policy returns a ``BotAction`` describing what the bot should do.
The caller (the bot main loop) executes the I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.classifiers.base import ClassificationResult


@dataclass(frozen=True)
class BotAction:
    """What the bot should do with a message after classification.

    Attributes
    ----------
    action_type:
        One of ``"logged"``, ``"reacted"``. The current conservative policy
        never returns ``"deleted"`` or ``"muted"`` — those are reserved for
        future modes when the bot has more permissions.
    reaction_emoji:
        Unicode emoji to add as a reaction, or None.
    log_only:
        True iff the bot performs no user-visible action. Convenience flag
        equal to ``reaction_emoji is None``.
    """

    action_type: str
    reaction_emoji: Optional[str]

    @property
    def log_only(self) -> bool:
        return self.reaction_emoji is None


# Emoji palette. Unicode codepoints chosen so they render reliably across
# Discord clients without depending on custom server emojis.
EMOJI_HATE_HIGH = "⚠️"      # warning sign
EMOJI_HATE_MEDIUM = "🚩"    # red flag
EMOJI_DISAGREEMENT = "🤖"   # robot — "AIs disagree, human review useful"


def decide_action(result: ClassificationResult) -> BotAction:
    """Return the conservative-mode action for this classification.

    Decision precedence (highest first):
      1. HIGH-severity hate -> ⚠️ reaction
      2. MEDIUM-severity hate -> 🚩 reaction
      3. Ensemble disagreement (regardless of final verdict) -> 🤖 reaction
      4. Otherwise -> log only, no reaction
    """
    if result.is_hate_speech:
        if result.severity == "HIGH":
            return BotAction(action_type="reacted", reaction_emoji=EMOJI_HATE_HIGH)
        if result.severity == "MEDIUM":
            return BotAction(action_type="reacted", reaction_emoji=EMOJI_HATE_MEDIUM)
        # LOW severity hate: log without reaction. We don't want a noisy
        # bot adding emojis to mildly-classified content.

    if _is_ensemble_disagreement(result):
        return BotAction(
            action_type="reacted",
            reaction_emoji=EMOJI_DISAGREEMENT,
        )

    return BotAction(action_type="logged", reaction_emoji=None)


def _is_ensemble_disagreement(result: ClassificationResult) -> bool:
    """True iff the result came from the ensemble and HF and GPT disagreed.

    The ensemble classifier stashes ``disagreement: bool`` in
    ``raw_response``. Other classifiers don't set this key.
    """
    if not result.raw_response:
        return False
    return bool(result.raw_response.get("disagreement", False))


def should_skip_message(text: str, author_is_bot: bool) -> tuple[bool, str]:
    """Return (skip, reason). Don't classify messages we shouldn't.

    Skipped categories:
      * Empty / whitespace-only messages (no content to classify)
      * Bot-authored messages (we don't moderate other bots, and this also
        prevents infinite loops if our own bot ever sends an analyzable
        message)
      * Very-short messages (<3 characters) — typically reactions like
        "ok", "lol", "ya" that have no meaningful classification
    """
    if author_is_bot:
        return True, "author_is_bot"
    if not text or not text.strip():
        return True, "empty_text"
    if len(text.strip()) < 3:
        return True, "too_short"
    return False, ""
