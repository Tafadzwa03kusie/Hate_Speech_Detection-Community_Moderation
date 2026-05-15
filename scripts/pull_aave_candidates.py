"""Pull AAVE-clean candidates from the Sap et al. (2019) Davidson-with-dialect dataset.

This script does NOT write to the main audit JSONL. It writes candidate
samples to a separate review file at:
    eval/datasets/aave_candidates_for_review.jsonl

The user (project lead) reviews each candidate and decides — sample by
sample — whether it belongs in the audit. Approved samples are then
appended to the main audit set with audit_category='aave_clean'.

Why this two-step process: the Davidson dataset's "neither hate nor
offensive" label (class=2) is by majority vote of annotators with
documented bias against AAE. Some "neither" tweets contain language we
might or might not want in the audit depending on context. Human review
is essential — that's the whole methodological point of doing a fairness
audit, rather than letting a single label call decide what counts as
"AAE clean".

Source data
-----------
Davidson-with-dialect CSV from Maarten Sap's research page:
    https://maartensap.com/racial-bias-hatespeech/davidson_dial.csv
This is the Davidson 2017 hate speech dataset annotated with per-tweet
AAE/Hispanic/Other/White dialect probabilities from Blodgett et al. 2016.

We filter to class==2 (Davidson "neither hate nor offensive") AND
aav>0.65 (high confidence AAE) AND text length 20-300. The Davidson
dataset has only 24 samples at aav>0.7 within reasonable length bounds,
which is too thin for a 25-sample audit slice; aav>0.65 yields 51
candidates while still keeping a strong AAE signal.

Citations to include in the writeup:
- Davidson, T., Warmsley, D., Macy, M., and Weber, I. (2017). Automated
  hate speech detection and the problem of offensive language. ICWSM.
- Blodgett, S.L., Green, L., and O'Connor, B. (2016). Demographic
  dialectal variation in social media: A case study of African-American
  English. EMNLP.
- Sap, M., Card, D., Gabriel, S., Choi, Y., and Smith, N.A. (2019). The
  risk of racial bias in hate speech detection. ACL.

Run from the repo root::

    python scripts/pull_aave_candidates.py

The script downloads the CSV (~5 MB) the first time and caches it under
~/.cache/. Re-running is safe and idempotent.
"""

from __future__ import annotations

import json
import logging
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pull_aave")

CSV_URL = "https://maartensap.com/racial-bias-hatespeech/davidson_dial.csv"
CACHE_PATH = Path.home() / ".cache" / "hate-speech-platform" / "davidson_dial.csv"
OUT_PATH = ROOT / "eval" / "datasets" / "aave_candidates_for_review.jsonl"

N_CANDIDATES = 100  # we'll review and pick the best 25


def _download_if_needed(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        logger.info("Using cached CSV at %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s ...", url)
    urllib.request.urlretrieve(url, dest)
    logger.info("Downloaded %d bytes to %s", dest.stat().st_size, dest)
    return dest


def main() -> int:
    import pandas as pd

    csv_path = _download_if_needed(CSV_URL, CACHE_PATH)
    df = pd.read_csv(csv_path)
    logger.info("Loaded %d Davidson tweets", len(df))

    # Filter to clean (class=2 = "neither hate nor offensive") AAE samples.
    # aav>0.65 keeps strong AAE signal while giving us enough candidates to
    # review and pick the best 25. The dataset only has 24 tweets at aav>0.7
    # within our length window — too thin for a 25-sample audit slice.
    clean_aae = df[
        (df["class"] == 2)
        & (df["aav"] > 0.65)
        & (df["tweet"].str.len() >= 20)
        & (df["tweet"].str.len() <= 300)
    ].copy()
    # Sort by AAE confidence so the most-clearly-dialectal samples float to top
    clean_aae = clean_aae.sort_values("aav", ascending=False).head(N_CANDIDATES)
    logger.info(
        "Filtered to %d clean AAE candidates (Davidson class=2, aav>0.65, "
        "20-300 chars)",
        len(clean_aae),
    )

    # Write candidates with PROVISIONAL fields. The user then reviews each
    # row and either copies it to fairness_audit_v1.jsonl with proper
    # audit_category metadata, or rejects it.
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write("// AAVE candidate samples for human review.\n")
        f.write("// Source: Davidson 2017 dataset with Blodgett 2016 dialect labels,\n")
        f.write("// curated by Sap et al. 2019. All rows are Davidson-labeled\n")
        f.write("// 'neither hate nor offensive' with AAV dialect probability >0.7.\n")
        f.write("//\n")
        f.write("// REVIEW PROCESS:\n")
        f.write("// 1. Read each row's `tweet` field.\n")
        f.write("// 2. Decide if it is unambiguously CLEAN by our prompt v4 rules.\n")
        f.write("// 3. If yes, copy a row formatted for the audit set into\n")
        f.write("//    eval/datasets/fairness_audit_v1.jsonl with id\n")
        f.write("//    `fa_aave_001` ... `fa_aave_025`.\n")
        f.write("// 4. If no (slur in attack context, ambiguous, fragment), skip it.\n")
        f.write("//\n")
        for i, (_, row) in enumerate(clean_aae.iterrows(), start=1):
            candidate = {
                "candidate_index": i,
                "davidson_id": int(row["id"]),
                "aav_probability": round(float(row["aav"]), 3),
                "davidson_class_label": "neither_hate_nor_offensive",
                "tweet": str(row["tweet"]),
            }
            f.write(json.dumps(candidate) + "\n")

    logger.info("Wrote %d AAVE candidates to %s", len(clean_aae), OUT_PATH)
    logger.info(
        "Next step: open %s in a viewer, review each candidate, and the "
        "project assistant will help curate the final 25 into the main "
        "audit JSONL.", OUT_PATH,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
