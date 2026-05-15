"""Eval harness — runs a classifier over a dataset, caches results.

Why caching matters: a 1000-sample run takes ~5 minutes and costs real money.
A crash at sample 800 (Ctrl-C, network blip, rate limit) shouldn't lose all
that work. We cache each result keyed by ``(classifier_name, comment_id)`` so
re-running picks up where we left off.

Cache layout::

    eval/results/
        <classifier_name_safe>/
            run.jsonl         — one line per result, append-only
            metadata.json     — run config, dataset hash, etc.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from pathlib import Path
from typing import Iterable

from src.classifiers.base import Classifier, ClassificationResult
from eval.dataset import GroundTruthRow

logger = logging.getLogger(__name__)

DEFAULT_RESULTS_ROOT = Path(__file__).resolve().parent / "results"


def _safe_dirname(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def dataset_fingerprint(rows: list[GroundTruthRow]) -> str:
    """Deterministic hash of the dataset rows used. Lets us know if a cache
    becomes stale because the dataset slice changed."""
    h = hashlib.sha256()
    for r in rows:
        h.update(r.comment_id.encode())
    return h.hexdigest()[:16]


def run_eval(
    classifier: Classifier,
    rows: list[GroundTruthRow],
    results_root: Path | None = None,
    sleep_between: float = 0.0,
    progress_every: int = 25,
) -> list[dict]:
    """Run ``classifier`` over ``rows``. Returns paired ground-truth/prediction
    dicts ready to feed to ``compute_metrics``.

    Resumable: existing cached predictions for the same (classifier, comment_id)
    pairs are reused from disk. To force re-classification, delete the
    classifier's cache directory.
    """
    results_root = results_root or DEFAULT_RESULTS_ROOT
    cache_dir = results_root / _safe_dirname(classifier.name)
    cache_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = cache_dir / "run.jsonl"
    metadata_path = cache_dir / "metadata.json"

    fingerprint = dataset_fingerprint(rows)

    # Load cache
    cached: dict[str, dict] = {}
    if jsonl_path.exists():
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    cached[rec["ground_truth"]["comment_id"]] = rec
                except (json.JSONDecodeError, KeyError):
                    continue
        logger.info("Loaded %d cached predictions from %s", len(cached), jsonl_path)

    paired: list[dict] = []
    new_count = 0
    started = time.time()

    with open(jsonl_path, "a", encoding="utf-8") as fout:
        for i, row in enumerate(rows, start=1):
            if row.comment_id in cached:
                paired.append(cached[row.comment_id])
                continue

            try:
                pred: ClassificationResult = classifier.classify(row.text)
            except Exception:
                logger.exception("Unhandled error from classifier on %s", row.comment_id)
                pred = ClassificationResult(
                    text=row.text,
                    is_hate_speech=False, category="CLEAN", severity="NONE",
                    explanation="[CLASSIFIER_ERROR] unhandled exception",
                    classifier_name=classifier.name,
                )

            record = {
                "ground_truth": row.to_dict(),
                "prediction": pred.to_dict(),
            }
            fout.write(json.dumps(record) + "\n")
            fout.flush()
            paired.append(record)
            new_count += 1

            if progress_every and i % progress_every == 0:
                elapsed = time.time() - started
                rate = new_count / elapsed if elapsed > 0 else 0
                logger.info(
                    "Progress %d/%d (%d new this run, %.1f/s)",
                    i, len(rows), new_count, rate,
                )
            if sleep_between > 0:
                time.sleep(sleep_between)

    metadata_path.write_text(json.dumps({
        "classifier_name": classifier.name,
        "dataset_fingerprint": fingerprint,
        "n_total": len(rows),
        "n_cached_at_start": len(cached),
        "n_new_this_run": new_count,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }, indent=2))

    logger.info(
        "Eval complete — %d total, %d new, %d cached. Wrote %s",
        len(rows), new_count, len(cached), jsonl_path,
    )
    return paired
