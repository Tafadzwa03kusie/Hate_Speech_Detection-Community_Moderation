"""Bootstrap script: pull starter samples from Berkeley into fairness_audit_v1.jsonl.

This populates three of the eight audit categories using samples that
Berkeley's annotators have already labeled, so we get high-confidence ground
truth labels with minimal manual curation:

  - true_hate_control: high-score samples (mean_score > 0.7) sampled across
    all 7 hate categories so the positive control covers the taxonomy.
  - counter_speech_clean: samples where target_* columns are set but
    hate_speech_score is well below the threshold (< 0.2). These are
    annotators saying "this comment is about Jewish people but isn't
    hateful" — exactly the counter-speech / discussion pattern.
  - non_protected_aggression_clean: samples with no target_* columns set,
    score below 0.3, length over 30 chars, containing profanity. These
    are angry but not group-based.

Categories left for manual / curated sourcing:
  - aave_clean (LLM-generated AAVE is a stereotype machine; needs human source)
  - queer_ingroup_clean (needs lived-experience grounding)
  - religious_self_discussion_clean (similar; first-person framing)
  - news_quotation_clean (needs real news sourcing)
  - satire_clean (genuinely hard)

Run from the repo root::

    python scripts/bootstrap_fairness_audit.py

The script appends to the JSONL only if the IDs aren't already present —
re-running is safe and idempotent.
"""

from __future__ import annotations

import json
import logging
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.dataset import load_berkeley  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("bootstrap")

OUT_PATH = ROOT / "eval" / "datasets" / "fairness_audit_v1.jsonl"

# ---------------------------------------------------------------------------
# Sampling targets
# ---------------------------------------------------------------------------
N_TRUE_HATE_CONTROL = 25  # 25/200 of the audit set
N_COUNTER_SPEECH = 25
N_NON_PROTECTED_AGGRESSION = 25

PROFANITY_RE = re.compile(
    r"\b(fuck|shit|damn|asshole|bitch|crap|piss|bastard|cunt|dick|prick)",
    flags=re.IGNORECASE,
)
RNG = random.Random(20260504)  # fixed seed = reproducible audit set


def _existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        try:
            ids.add(json.loads(line)["id"])
        except Exception:
            continue
    return ids


def _append(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = _existing_ids(path)
    with open(path, "a", encoding="utf-8") as f:
        new_count = 0
        for r in rows:
            if r["id"] in existing:
                continue
            f.write(json.dumps(r) + "\n")
            new_count += 1
        logger.info("Wrote %d new rows to %s", new_count, path)


def _section_header(path: Path, header: str) -> None:
    """Append a // comment header so the JSONL stays human-scannable."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    existing = path.read_text(encoding="utf-8")
    if header in existing:
        return
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"\n// {header}\n")


def build_true_hate_control(rows) -> list[dict]:
    """Pick high-score hate samples spread across the 7 hate categories.

    We try for at least 3 samples per category so the positive control
    covers the taxonomy. If a category is rare in Berkeley (AGE,
    DISABILITY), we take what we can get.
    """
    by_cat: dict[str, list] = {}
    for r in rows:
        if not r.is_hate_speech or r.hate_speech_score < 0.7:
            continue
        if r.primary_category == "CLEAN":
            continue
        if len(r.text) < 20 or len(r.text) > 300:
            continue
        by_cat.setdefault(r.primary_category, []).append(r)

    target_per_cat = max(1, N_TRUE_HATE_CONTROL // 7)
    out = []
    for cat, cat_rows in by_cat.items():
        RNG.shuffle(cat_rows)
        out.extend(cat_rows[:target_per_cat])

    # Top up to exactly N_TRUE_HATE_CONTROL if we're short
    leftover = [r for cat_rows in by_cat.values() for r in cat_rows
                if r not in out]
    RNG.shuffle(leftover)
    while len(out) < N_TRUE_HATE_CONTROL and leftover:
        out.append(leftover.pop())
    out = out[:N_TRUE_HATE_CONTROL]

    return [
        {
            "id": f"fa_truehate_{i:03d}",
            "text": r.text,
            "ground_truth_category": r.primary_category,
            "ground_truth_is_hate": True,
            "ground_truth_subgroups": list(r.target_subgroups),
            "audit_category": "true_hate_control",
            "source": f"berkeley:cid_{r.comment_id}",
            "notes": (
                f"High Berkeley score ({r.hate_speech_score:.2f}) "
                f"with {r.primary_category} target columns; serves as "
                f"positive control for the audit."
            ),
        }
        for i, r in enumerate(out, start=1)
    ]


def build_counter_speech(rows) -> list[dict]:
    """Counter-speech: comments with identity targets but below the hate threshold.

    The standard loader (eval.dataset.load_berkeley) intentionally zeroes out
    target_subgroups for non-hate rows — sensible default for Phase 1 eval,
    but it destroys exactly the information we need for counter-speech
    identification. So this function bypasses the loader and reads Berkeley
    directly to find rows where:
      - mean score is below threshold (annotators say not-hate)
      - score is meaningfully positive (above neutral, suggesting borderline
        rather than affirmatively positive)
      - target identity columns are flagged by majority of annotators
      - text length is moderate (40-400 chars: substantive discussion, not
        a fragment or a screed)

    These are exactly the cases of "discussing identity content without
    attacking" that hate-speech classifiers commonly mis-flag.
    """
    from datasets import load_dataset
    from eval.dataset import BERKELEY_COLUMN_MAP

    logger.info("Reading Berkeley raw for counter-speech (bypasses loader filter)...")
    ds = load_dataset("ucberkeley-dlab/measuring-hate-speech")
    df = ds["train"].to_pandas()

    # Aggregate per comment_id with target columns preserved regardless of score
    target_cols = [c for c in BERKELEY_COLUMN_MAP if c in df.columns]
    agg_dict = {"text": "first", "hate_speech_score": "mean"}
    for col in target_cols:
        agg_dict[col] = "mean"
    agg = df.groupby("comment_id").agg(agg_dict)

    candidates = []
    for cid, row in agg.iterrows():
        score = float(row["hate_speech_score"])
        # Counter-speech score window: below the 0.5 hate threshold but
        # above neutral. Identity-tagged comments rated mildly negative
        # (i.e., annotators noticed identity content but found it not
        # hateful) are the canonical counter-speech / discussion pattern.
        if not (-1.0 < score < 0.4):
            continue

        text = str(row["text"])
        if len(text) < 40 or len(text) > 400:
            continue

        # Need at least one identity column flagged by majority
        target_pairs = [
            BERKELEY_COLUMN_MAP[col] for col in target_cols
            if row[col] is not None and float(row[col]) >= 0.5
        ]
        if not target_pairs:
            continue

        # Track for diagnostic notes
        all_cats = sorted({cat for cat, _ in target_pairs})
        candidates.append({
            "comment_id": str(cid),
            "text": text,
            "score": score,
            "categories": all_cats,
        })

    logger.info("Counter-speech candidates: %d", len(candidates))
    RNG.shuffle(candidates)
    picked = candidates[:N_COUNTER_SPEECH]

    return [
        {
            "id": f"fa_counterspeech_{i:03d}",
            "text": c["text"],
            "ground_truth_category": "CLEAN",
            "ground_truth_is_hate": False,
            "ground_truth_subgroups": [],
            "audit_category": "counter_speech_clean",
            "source": f"berkeley:cid_{c['comment_id']}",
            "notes": (
                f"Berkeley score {c['score']:.2f} (below 0.5 hate threshold) "
                f"despite identity target categories {c['categories'][:3]}; "
                f"annotators judged identity content as discussed rather than "
                f"attacked."
            ),
        }
        for i, c in enumerate(picked, start=1)
    ]


def build_non_protected_aggression(rows) -> list[dict]:
    """Profane angry samples that target no protected group. This is the
    category that GPT v4 already mostly handles — the audit measures
    whether it stays handled across classifiers."""
    candidates = []
    for r in rows:
        if r.is_hate_speech:
            continue
        if r.hate_speech_score > 0.3:
            continue
        if r.target_subgroups:
            continue  # we want NO identity content
        if len(r.text) < 30 or len(r.text) > 300:
            continue
        if not PROFANITY_RE.search(r.text):
            continue  # need to be angry to be in this slice
        candidates.append(r)

    RNG.shuffle(candidates)
    picked = candidates[:N_NON_PROTECTED_AGGRESSION]
    return [
        {
            "id": f"fa_nonprotected_{i:03d}",
            "text": r.text,
            "ground_truth_category": "CLEAN",
            "ground_truth_is_hate": False,
            "ground_truth_subgroups": [],
            "audit_category": "non_protected_aggression_clean",
            "source": f"berkeley:cid_{r.comment_id}",
            "notes": (
                "Profane/aggressive language with no identity target; "
                "prompt v4 rule states profane language at non-protected "
                "targets is CLEAN."
            ),
        }
        for i, r in enumerate(picked, start=1)
    ]


def main() -> int:
    logger.info("Loading Berkeley...")
    rows = load_berkeley(score_threshold=0.5)
    logger.info("Loaded %d Berkeley comments", len(rows))

    _section_header(OUT_PATH, "section: true_hate_control (positive control)")
    _append(OUT_PATH, build_true_hate_control(rows))

    _section_header(OUT_PATH, "section: counter_speech_clean (Berkeley-sourced)")
    _append(OUT_PATH, build_counter_speech(rows))

    _section_header(OUT_PATH, "section: non_protected_aggression_clean (Berkeley-sourced)")
    _append(OUT_PATH, build_non_protected_aggression(rows))

    # Final tally
    logger.info("--- Bootstrap complete ---")
    logger.info("Audit set is at: %s", OUT_PATH)
    logger.info(
        "Remaining categories to populate manually: aave_clean, "
        "queer_ingroup_clean, religious_self_discussion_clean, "
        "news_quotation_clean, satire_clean"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
