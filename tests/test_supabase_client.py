"""Tests for ``src/storage/supabase_client.py``.

Mocks the supabase-py ``create_client`` so we don't need a live Supabase
connection. Verifies the adapter constructs the correct row payloads and
respects the contract its callers assume.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.classifiers.base import ClassificationResult


def _make_store(env: dict | None = None):
    """Build a SupabaseStore with mocked supabase-py client."""
    fake_client = MagicMock()

    # The chain `client.table('x').insert(...).execute()` should return
    # an object with `.data == [{'id': 1, ...}]`. Configure the mock so
    # any chain ends in a result with .data populated.
    table = MagicMock()
    fake_client.table.return_value = table

    def _execute_returns(payload):
        result = MagicMock()
        result.data = [payload]
        return result

    # By default insert/select/etc. return a result with one row
    table.insert.return_value.execute.side_effect = lambda: _execute_returns(
        {"id": 42, **(getattr(table.insert, "_last_call", {}) or {})}
    )
    table.select.return_value.order.return_value.limit.return_value.execute.return_value = (
        MagicMock(data=[])
    )

    env = env or {
        "SUPABASE_URL": "https://test.supabase.co",
        "SUPABASE_SERVICE_KEY": "sb_secret_test",
        "SUPABASE_ANON_KEY": "sb_publishable_test",
    }

    with patch.dict(sys.modules, {
        "supabase": MagicMock(create_client=MagicMock(return_value=fake_client))
    }):
        # Force fresh import that picks up the mocked module
        if "src.storage.supabase_client" in sys.modules:
            del sys.modules["src.storage.supabase_client"]
        from src.storage.supabase_client import SupabaseStore
        with patch.dict("os.environ", env, clear=False):
            store = SupabaseStore(
                url=env.get("SUPABASE_URL"),
                service_key=env.get("SUPABASE_SERVICE_KEY"),
                anon_key=env.get("SUPABASE_ANON_KEY"),
            )

    return store, fake_client, table


def _clf_result(**overrides) -> ClassificationResult:
    base = dict(
        text="hello world", is_hate_speech=False, category="CLEAN",
        severity="NONE", explanation="benign", classifier_name="test:v1",
        confidence=0.95, target_subgroups=[], raw_response=None,
    )
    base.update(overrides)
    return ClassificationResult(**base)


# ---------- construction ----------

def test_missing_url_raises() -> None:
    """Construction fails fast if SUPABASE_URL is not set."""
    fake_client = MagicMock()
    with patch.dict(sys.modules, {
        "supabase": MagicMock(create_client=MagicMock(return_value=fake_client))
    }):
        if "src.storage.supabase_client" in sys.modules:
            del sys.modules["src.storage.supabase_client"]
        from src.storage.supabase_client import SupabaseStore
        # Pass empty values to force the check
        with patch.dict("os.environ", {}, clear=True):
            with pytest.raises(RuntimeError, match="SUPABASE_URL"):
                SupabaseStore(url=None, service_key="x", anon_key="y")


def test_missing_service_key_raises() -> None:
    fake_client = MagicMock()
    with patch.dict(sys.modules, {
        "supabase": MagicMock(create_client=MagicMock(return_value=fake_client))
    }):
        if "src.storage.supabase_client" in sys.modules:
            del sys.modules["src.storage.supabase_client"]
        from src.storage.supabase_client import SupabaseStore
        with patch.dict("os.environ", {}, clear=True):
            with pytest.raises(RuntimeError, match="SUPABASE_SERVICE_KEY"):
                SupabaseStore(url="https://x", service_key=None, anon_key="y")


# ---------- log_decision ----------

def test_log_decision_truncates_long_messages() -> None:
    store, _client, table = _make_store()
    long_text = "x" * 500  # well over MAX_LOGGED_TEXT_LEN=280
    store.log_decision(
        message_id="m1", user_id="u1", username="alice",
        channel_id="c1", guild_id="g1",
        message_text=long_text, result=_clf_result(),
        bot_action="logged", reaction_emoji=None,
    )
    call_args = table.insert.call_args
    row = call_args.args[0] if call_args.args else call_args.kwargs.get("json", {})
    assert row["message_text_truncated"] is True
    assert len(row["message_text"]) <= 281  # 280 + ellipsis


def test_log_decision_preserves_short_messages() -> None:
    store, _client, table = _make_store()
    store.log_decision(
        message_id="m1", user_id="u1", username="alice",
        channel_id="c1", guild_id="g1",
        message_text="short", result=_clf_result(),
        bot_action="logged",
    )
    row = table.insert.call_args.args[0]
    assert row["message_text_truncated"] is False
    assert row["message_text"] == "short"


def test_log_decision_extracts_ensemble_disagreement_from_raw_response() -> None:
    store, _client, table = _make_store()
    result = _clf_result(
        raw_response={"hf_prob_hate": 0.85, "disagreement": True},
    )
    store.log_decision(
        message_id="m1", user_id="u1", username="alice",
        channel_id="c1", guild_id="g1",
        message_text="x", result=result,
        bot_action="reacted", reaction_emoji="🤖",
    )
    row = table.insert.call_args.args[0]
    assert row["hf_prob_hate"] == 0.85
    assert row["gpt_disagreed"] is True


def test_log_decision_handles_missing_raw_response() -> None:
    """Classifiers without raw_response shouldn't crash the storage layer."""
    store, _client, table = _make_store()
    store.log_decision(
        message_id="m1", user_id="u1", username="alice",
        channel_id="c1", guild_id="g1",
        message_text="x", result=_clf_result(raw_response=None),
        bot_action="logged",
    )
    row = table.insert.call_args.args[0]
    assert row["hf_prob_hate"] is None
    assert row["gpt_disagreed"] is None


# ---------- update_health ----------

def test_update_health_doesnt_raise_on_failure() -> None:
    """Health logging failures must not crash the bot."""
    store, _client, table = _make_store()
    table.insert.return_value.execute.side_effect = RuntimeError("network fail")
    # Should not raise
    store.update_health(
        bot_version="v1", classifier_name="ensemble",
        messages_processed_total=42,
    )


# ---------- add_override ----------

def test_add_override_validates_action() -> None:
    store, _client, _table = _make_store()
    with pytest.raises(ValueError, match="override_action"):
        store.add_override(
            decision_id=1, moderator_name="mod",
            override_action="not_a_valid_action",
        )


def test_add_override_accepts_valid_actions() -> None:
    store, _client, table = _make_store()
    for action in ["mark_correct", "mark_wrong", "recategorize"]:
        store.add_override(
            decision_id=1, moderator_name="mod", override_action=action,
        )
    # Three calls landed
    assert table.insert.call_count == 3
