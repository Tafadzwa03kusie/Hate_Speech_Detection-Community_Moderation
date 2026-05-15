"""Inspect an eval run: show disagreements and errors."""
import json
import sys
from pathlib import Path

run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("eval/results/gpt_gpt-4o-mini_v4")
jsonl = run_dir / "run.jsonl"

rows = [json.loads(line) for line in open(jsonl, encoding="utf-8")]
print(f"Total: {len(rows)}\n")

# 1. Errors
errors = [r for r in rows if r["prediction"]["explanation"].startswith("[CLASSIFIER_ERROR]")]
print(f"=== {len(errors)} ERRORS ===")
for r in errors:
    print(f"  - {r['prediction']['explanation'][:200]}")

# 2. Binary disagreements (gt and pred disagree on is_hate_speech)
print(f"\n=== BINARY DISAGREEMENTS (first 10) ===")
disagreements = [
    r for r in rows
    if r["ground_truth"]["is_hate_speech"] != r["prediction"]["is_hate_speech"]
    and not r["prediction"]["explanation"].startswith("[CLASSIFIER_ERROR]")
]
print(f"({len(disagreements)} total)\n")

for i, r in enumerate(disagreements[:10], 1):
    gt = r["ground_truth"]
    pr = r["prediction"]
    text = gt["text"][:250]
    if len(gt["text"]) > 250:
        text += "..."
    print(f"--- #{i} | gt_hate={gt['is_hate_speech']} pred_hate={pr['is_hate_speech']} | "
          f"gt_cat={gt['primary_category']} pred_cat={pr['category']} ---")
    print(f"TEXT: {text}")
    print(f"GPT says: {pr['explanation']}\n")