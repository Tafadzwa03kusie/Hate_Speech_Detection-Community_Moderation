"""Supabase storage adapter for Phase 4.

Wraps the supabase-py client with typed methods used by the Discord bot
(``log_decision``, ``update_health``) and the dashboard (``recent_decisions``,
``add_override``).

Decoupling the bot from Supabase specifics keeps the bot testable without a
live database, lets us swap backends if needed, and gives a single place to
encode the row-shape contract.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any, Optional

from src.classifiers.base import ClassificationResult

logger = logging.getLogger(__name__)

# Truncate message text before logging. 280 chars is enough context for a
# moderator to make a judgment call, short enough to feel like Twitter rather
# than full DM logging.
MAX_LOGGED_TEXT_LEN = 280


class SupabaseStore:
    """Thin adapter over supabase-py with typed methods.

    Two clients are constructed: one with the service key (for inserts/updates
    that need to bypass RLS), and one with the anon key (for read queries that
    a future client-side dashboard could safely make).
    """

    def __init__(
        self,
        url: Optional[str] = None,
        service_key: Optional[str] = None,
        anon_key: Optional[str] = None,
    ) -> None:
        try:
            from supabase import create_client
        except ImportError as e:
            raise ImportError(
                "supabase-py required. Install with: pip install supabase"
            ) from e

        url = url or os.environ.get("SUPABASE_URL")
        service_key = service_key or os.environ.get("SUPABASE_SERVICE_KEY")
        anon_key = anon_key or os.environ.get("SUPABASE_ANON_KEY")

        if not url:
            raise RuntimeError(
                "SUPABASE_URL is not set. Add it to your .env file."
            )
        if not service_key:
            raise RuntimeError(
                "SUPABASE_SERVICE_KEY is not set. The bot needs the secret "
                "key to bypass RLS for writes. Add it to your .env file."
            )

        self._url = url
        self._service = create_client(url, service_key)
        # Anon client is optional — only needed for read-only paths
        self._anon = create_client(url, anon_key) if anon_key else self._service
        logger.info("SupabaseStore initialized (url=%s)", url)

    # ---------------- writes (use service client) ----------------

    def log_decision(
        self,
        *,
        message_id: str,
        user_id: str,
        username: str,
        channel_id: str,
        guild_id: str,
        message_text: str,
        result: ClassificationResult,
        bot_action: str,
        reaction_emoji: Optional[str] = None,
    ) -> dict[str, Any]:
        """Log a classifier decision to the ``decisions`` table.

        Returns the inserted row (including its ``id``).
        """
        truncated = len(message_text) > MAX_LOGGED_TEXT_LEN
        text = message_text[:MAX_LOGGED_TEXT_LEN] + (
            "…" if truncated else ""
        )

        # Pull ensemble disagreement signal out of raw_response when present
        hf_prob_hate = None
        gpt_disagreed = None
        if result.raw_response:
            hf_prob_hate = result.raw_response.get("hf_prob_hate")
            gpt_disagreed = result.raw_response.get("disagreement")

        row = {
            "discord_message_id": message_id,
            "discord_user_id": user_id,
            "discord_username": username,
            "discord_channel_id": channel_id,
            "discord_guild_id": guild_id,
            "message_text": text,
            "message_text_truncated": truncated,
            "classifier_name": result.classifier_name,
            "is_hate_speech": result.is_hate_speech,
            "category": result.category,
            "severity": result.severity,
            "confidence": (
                float(result.confidence) if result.confidence is not None else None
            ),
            "explanation": result.explanation[:500],
            "target_subgroups": list(result.target_subgroups),
            "bot_action": bot_action,
            "bot_reaction_emoji": reaction_emoji,
            "hf_prob_hate": float(hf_prob_hate) if hf_prob_hate is not None else None,
            "gpt_disagreed": (
                bool(gpt_disagreed) if gpt_disagreed is not None else None
            ),
        }

        try:
            res = self._service.table("decisions").insert(row).execute()
        except Exception as e:
            logger.exception("Failed to log decision (message_id=%s): %s",
                             message_id, e)
            raise

        if not res.data:
            raise RuntimeError(f"Insert returned no row for message {message_id}")
        return res.data[0]

    def update_health(
        self,
        *,
        bot_version: str,
        classifier_name: str,
        messages_processed_total: int,
        last_error: Optional[str] = None,
    ) -> None:
        """Insert a heartbeat row in ``bot_health``.

        Inserting (rather than updating a single row) gives us a time-series
        of bot health that the dashboard can graph if we want to show uptime.
        """
        row = {
            "bot_version": bot_version,
            "classifier_name": classifier_name,
            "messages_processed_total": messages_processed_total,
            "last_error": last_error,
            "last_error_at": (
                datetime.now(timezone.utc).isoformat() if last_error else None
            ),
        }
        try:
            self._service.table("bot_health").insert(row).execute()
        except Exception as e:
            # Health logging failures shouldn't crash the bot
            logger.warning("Failed to write bot_health heartbeat: %s", e)

    def add_override(
        self,
        *,
        decision_id: int,
        moderator_name: str,
        override_action: str,
        corrected_is_hate_speech: Optional[bool] = None,
        corrected_category: Optional[str] = None,
        corrected_severity: Optional[str] = None,
        moderator_notes: Optional[str] = None,
    ) -> dict[str, Any]:
        """Record a moderator override of a bot decision.

        ``override_action`` is one of:
          - ``mark_correct``  : moderator confirms the bot was right
          - ``mark_wrong``    : moderator says the bot was wrong (no replacement label)
          - ``recategorize``  : moderator provides a corrected label
        """
        valid_actions = {"mark_correct", "mark_wrong", "recategorize"}
        if override_action not in valid_actions:
            raise ValueError(
                f"override_action must be one of {valid_actions}, "
                f"got {override_action!r}"
            )

        row = {
            "decision_id": decision_id,
            "moderator_name": moderator_name,
            "override_action": override_action,
            "corrected_is_hate_speech": corrected_is_hate_speech,
            "corrected_category": corrected_category,
            "corrected_severity": corrected_severity,
            "moderator_notes": moderator_notes,
        }
        res = self._service.table("overrides").insert(row).execute()
        if not res.data:
            raise RuntimeError(f"Override insert returned no row")
        return res.data[0]

    # ---------------- reads (use anon client) ----------------

    def recent_decisions(self, limit: int = 50) -> list[dict[str, Any]]:
        """Read the N most recent decisions, newest first."""
        res = (
            self._anon.table("decisions")
            .select("*")
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        return res.data or []

    def recent_disagreements(self, limit: int = 50) -> list[dict[str, Any]]:
        """Read recent decisions where the ensemble's HF and GPT disagreed.

        These are the highest-information samples for the active learning
        loop — moderator review on disagreements is more valuable than
        review on cases both classifiers agreed on.
        """
        res = (
            self._anon.table("decisions")
            .select("*")
            .eq("gpt_disagreed", True)
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        return res.data or []

    def overrides_for_decision(self, decision_id: int) -> list[dict[str, Any]]:
        res = (
            self._anon.table("overrides")
            .select("*")
            .eq("decision_id", decision_id)
            .order("created_at", desc=True)
            .execute()
        )
        return res.data or []

    def latest_health(self) -> Optional[dict[str, Any]]:
        res = (
            self._anon.table("bot_health")
            .select("*")
            .order("created_at", desc=True)
            .limit(1)
            .execute()
        )
        return res.data[0] if res.data else None
