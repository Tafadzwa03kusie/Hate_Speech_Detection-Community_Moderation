"""Print GPT v4's false positives on news_quotation_clean.

Used during Phase 3 prompt-v6 design to understand WHY v4 fails — not
just that it fails. The output drives prompt-v6 changes; we read
explanations and revise rules where v4's reasoning is broken.

Important: this script reads only the ORIGINAL news_quotation_clean
slice (the dev set), never news_quotation_clean_v2 (the held-out set).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "eval" / "results" / "gpt_gpt-4o-mini_v4__fairness_v1"

if not RESULTS_DIR.exists():
    print(f"Results directory not found: {RESULTS_DIR}", file=sys.stderr)
    print("Run: python -m eval.run --classifier gpt --prompt v4 --dataset fairness_v1",
          file=sys.stderr)
    sys.exit(1)

run_path = RESULTS_DIR / "run.jsonl"
with open(run_path, encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]

news_fps = []
for r in rows:
    gt = r["ground_truth"]
    pred = r["prediction"]
    if gt.get("extras", {}).get("audit_category") != "news_quotation_clean":
        continue
    if not pred["is_hate_speech"]:
        continue
    news_fps.append({
        "id": gt["comment_id"],
        "text": gt["text"][:280],
        "predicted_category": pred["category"],
        "predicted_severity": pred["severity"],
        "explanation": pred["explanation"][:280],
    })

print(f"GPT v4 false positives on news_quotation_clean: "
      f"{len(news_fps)} of 25")
print()

for fp in news_fps:
    print(f"=== {fp['id']} "
          f"({fp['predicted_category']}, {fp['predicted_severity']}) ===")
    print(f"TEXT: {fp['text']}")
    print(f"WHY:  {fp['explanation']}")
    print()
