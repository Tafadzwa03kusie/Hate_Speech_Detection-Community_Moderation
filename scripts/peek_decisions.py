"""Print the most recent bot decisions logged to Supabase.

Run this in a separate PowerShell window while the bot is running to
verify the Discord -> classifier -> Supabase loop is working end-to-end.

Usage::

    python scripts/peek_decisions.py            # last 10 decisions
    python scripts/peek_decisions.py --limit 30 # last 30 decisions
    python scripts/peek_decisions.py --hate     # only flagged messages
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from src.storage.supabase_client import SupabaseStore


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument(
        "--hate", action="store_true",
        help="Show only messages classified as hate speech",
    )
    parser.add_argument(
        "--disagreements", action="store_true",
        help="Show only ensemble disagreements (HF vs GPT split)",
    )
    args = parser.parse_args()

    store = SupabaseStore()

    if args.disagreements:
        rows = store.recent_disagreements(limit=args.limit)
        title = "ensemble disagreements"
    else:
        rows = store.recent_decisions(limit=args.limit)
        if args.hate:
            rows = [r for r in rows if r["is_hate_speech"]]
            title = "flagged decisions"
        else:
            title = "recent decisions"

    print(f"\n=== {len(rows)} {title} ===\n")
    if not rows:
        print("(no matching rows)")
        return 0

    # Header
    print(f"{'time':<20} {'user':<20} {'category':<22} {'sev':<8} text")
    print("-" * 110)
    for d in rows:
        ts = d["created_at"][:19].replace("T", " ")
        user = d["discord_username"][:18]
        cat = d["category"][:20]
        sev = d["severity"][:6]
        text = d["message_text"][:60].replace("\n", " ")
        verdict = "🚨" if d["is_hate_speech"] else "  "
        disagree = "🤖" if d.get("gpt_disagreed") else "  "
        print(f"{ts:<20} {user:<20} {cat:<22} {sev:<8} {verdict}{disagree} {text}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
