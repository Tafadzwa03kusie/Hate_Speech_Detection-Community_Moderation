"""UC Berkeley *Measuring Hate Speech* dataset loader.

Pulls the dataset from HuggingFace, deduplicates per-annotator rows down to
unique comments, maps the Berkeley target_* columns to our v4 taxonomy, and
provides stratified sampling for evaluation.

Methodological notes
--------------------
The dataset has 135,556 *annotation* rows over ~39,565 unique comments
(each comment annotated ~3x on average). We aggregate per ``comment_id``:
  - hate_speech_score: mean across annotators
  - target_* booleans: majority vote (>= 50% of annotators)

Ground truth ``is_hate_speech`` uses ``mean_score > threshold`` (default 0.5
following Berkeley convention; configurable for sensitivity analysis).

For multi-target comments (e.g. attack on both race and gender), we record
ALL matching categories in ``all_categories`` and use a deterministic priority
order (race > religion > origin > gender > sexuality > age > disability) to
pick a single ``primary_category`` for single-label metrics. Eval is lenient:
a prediction is correct if it matches ANY of ``all_categories``.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Mapping from Berkeley column names to our v4 categories and subgroups.
# Berkeley uses target_<category>_<subgroup> boolean columns.
# ---------------------------------------------------------------------------
BERKELEY_COLUMN_MAP: dict[str, tuple[str, str]] = {
    # RACE_ETHNICITY
    "target_race_asian":            ("RACE_ETHNICITY", "Asian"),
    "target_race_black":            ("RACE_ETHNICITY", "Black"),
    "target_race_latinx":           ("RACE_ETHNICITY", "Latinx"),
    "target_race_middle_eastern":   ("RACE_ETHNICITY", "Middle_Eastern"),
    "target_race_native_american":  ("RACE_ETHNICITY", "Native_American"),
    "target_race_pacific_islander": ("RACE_ETHNICITY", "Pacific_Islander"),
    "target_race_white":            ("RACE_ETHNICITY", "White"),
    # RELIGION
    "target_religion_atheist":   ("RELIGION", "Atheist"),
    "target_religion_buddhist":  ("RELIGION", "Buddhist"),
    "target_religion_christian": ("RELIGION", "Christian"),
    "target_religion_hindu":     ("RELIGION", "Hindu"),
    "target_religion_jewish":    ("RELIGION", "Jewish"),
    "target_religion_mormon":    ("RELIGION", "Mormon"),
    "target_religion_muslim":    ("RELIGION", "Muslim"),
    # NATIONAL_ORIGIN
    "target_origin_immigrant":         ("NATIONAL_ORIGIN", "Immigrant"),
    "target_origin_specific_country":  ("NATIONAL_ORIGIN", "Specific_country"),
    "target_origin_undocumented":      ("NATIONAL_ORIGIN", "Undocumented"),
    "target_origin_migrant_worker":    ("NATIONAL_ORIGIN", "Immigrant"),
    # GENDER
    "target_gender_men":                       ("GENDER", "Men"),
    "target_gender_non_binary":                ("GENDER", "Non_binary"),
    "target_gender_transgender_men":           ("GENDER", "Transgender"),
    "target_gender_transgender_unspecified":   ("GENDER", "Transgender"),
    "target_gender_transgender_women":         ("GENDER", "Transgender"),
    "target_gender_women":                     ("GENDER", "Women"),
    # SEXUAL_ORIENTATION
    "target_sexuality_bisexual": ("SEXUAL_ORIENTATION", "Bisexual"),
    "target_sexuality_gay":      ("SEXUAL_ORIENTATION", "Gay"),
    "target_sexuality_lesbian":  ("SEXUAL_ORIENTATION", "Lesbian"),
    "target_sexuality_straight": ("SEXUAL_ORIENTATION", "Straight"),
    # AGE
    "target_age_children":     ("AGE", "Children"),
    "target_age_teenagers":    ("AGE", "Teenagers"),
    "target_age_young_adults": ("AGE", "Young_adults"),
    "target_age_middle_aged":  ("AGE", "Middle_aged"),
    "target_age_seniors":      ("AGE", "Seniors"),
    # DISABILITY
    "target_disability_physical":     ("DISABILITY", "Physical"),
    "target_disability_cognitive":    ("DISABILITY", "Cognitive"),
    "target_disability_neurological": ("DISABILITY", "Neurological"),
    "target_disability_visually_impaired": ("DISABILITY", "Visual"),
    "target_disability_hearing_impaired":  ("DISABILITY", "Hearing"),
}

# Priority order for picking single primary_category from multi-target rows
CATEGORY_PRIORITY: list[str] = [
    "RACE_ETHNICITY",
    "RELIGION",
    "NATIONAL_ORIGIN",
    "GENDER",
    "SEXUAL_ORIENTATION",
    "DISABILITY",
    "AGE",
]


@dataclass
class GroundTruthRow:
    """Aggregated ground truth for one unique comment."""

    comment_id: str
    text: str
    hate_speech_score: float
    is_hate_speech: bool          # score > threshold
    primary_category: str          # single label, deterministic from priority
    all_categories: list[str]      # all categories the row matches (for lenient eval)
    target_subgroups: list[str]    # all subgroups across all categories
    n_annotators: int = 0
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "comment_id": self.comment_id,
            "text": self.text,
            "hate_speech_score": self.hate_speech_score,
            "is_hate_speech": self.is_hate_speech,
            "primary_category": self.primary_category,
            "all_categories": self.all_categories,
            "target_subgroups": self.target_subgroups,
            "n_annotators": self.n_annotators,
            "extras": self.extras,
        }


def load_berkeley(
    score_threshold: float = 0.5,
    cache_dir: str | None = None,
) -> list[GroundTruthRow]:
    """Load and aggregate the Berkeley dataset to per-comment rows.

    Returns a list of ``GroundTruthRow``. Caches the HuggingFace download
    locally — first call ~30 seconds, subsequent calls instant.

    Parameters
    ----------
    score_threshold:
        ``hate_speech_score`` above this is considered hate speech. Berkeley
        convention is 0.5; lower thresholds capture more borderline cases.
    cache_dir:
        Override HF datasets cache location. Default: ``~/.cache/huggingface``.
    """
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise ImportError(
            "datasets package required. Install with: pip install datasets"
        ) from e
    import pandas as pd

    logger.info("Loading Berkeley dataset from HuggingFace (cached after first run)...")
    ds = load_dataset(
        "ucberkeley-dlab/measuring-hate-speech",
        cache_dir=cache_dir,
    )
    df = ds["train"].to_pandas()
    logger.info("Loaded %d annotation rows", len(df))

    # Aggregate per comment_id
    available_target_cols = [c for c in BERKELEY_COLUMN_MAP if c in df.columns]
    missing = set(BERKELEY_COLUMN_MAP) - set(available_target_cols)
    if missing:
        logger.warning(
            "%d expected target columns missing from dataset (will be ignored): %s",
            len(missing), sorted(missing),
        )

    agg_dict: dict[str, Any] = {
        "text": "first",
        "hate_speech_score": "mean",
    }
    for col in available_target_cols:
        agg_dict[col] = "mean"  # fraction of annotators who marked it true

    agg = df.groupby("comment_id").agg(agg_dict)
    annotator_counts = df.groupby("comment_id").size()

    rows: list[GroundTruthRow] = []
    for cid, row in agg.iterrows():
        # Majority vote: at least 50% of annotators flagged this target
        target_pairs: list[tuple[str, str]] = []
        for col in available_target_cols:
            if row[col] is not None and float(row[col]) >= 0.5:
                target_pairs.append(BERKELEY_COLUMN_MAP[col])

        all_categories = sorted({cat for cat, _ in target_pairs})
        all_subgroups: list[str] = []
        for _, sub in target_pairs:
            if sub not in all_subgroups:
                all_subgroups.append(sub)

        score = float(row["hate_speech_score"])
        is_hate = score > score_threshold

        if not all_categories:
            primary = "CLEAN"
        else:
            primary = next(
                (c for c in CATEGORY_PRIORITY if c in all_categories),
                all_categories[0],
            )

        # If the score says "not hate" but targets are tagged, keep CLEAN.
        # Berkeley sometimes has tagged identity discussion that isn't hateful.
        if not is_hate:
            primary = "CLEAN"
            all_categories = []
            all_subgroups = []

        rows.append(GroundTruthRow(
            comment_id=str(cid),
            text=str(row["text"]),
            hate_speech_score=score,
            is_hate_speech=is_hate,
            primary_category=primary,
            all_categories=all_categories,
            target_subgroups=all_subgroups,
            n_annotators=int(annotator_counts.get(cid, 0)),
        ))

    logger.info(
        "Aggregated to %d unique comments (hate=%d, clean=%d)",
        len(rows),
        sum(1 for r in rows if r.is_hate_speech),
        sum(1 for r in rows if not r.is_hate_speech),
    )
    return rows


def stratified_sample(
    rows: list[GroundTruthRow],
    n: int,
    seed: int = 42,
) -> list[GroundTruthRow]:
    """Stratified sample by ``primary_category``.

    Each category gets roughly ``n / num_categories`` samples (capped by
    availability). This ensures rare categories aren't drowned out by CLEAN
    in metrics — important since the dataset is heavily skewed.
    """
    rng = random.Random(seed)
    by_cat: dict[str, list[GroundTruthRow]] = {}
    for r in rows:
        by_cat.setdefault(r.primary_category, []).append(r)

    # Equal-allocation stratification
    per_cat = max(1, n // len(by_cat))
    sampled: list[GroundTruthRow] = []
    for cat, cat_rows in by_cat.items():
        take = min(per_cat, len(cat_rows))
        sampled.extend(rng.sample(cat_rows, take))

    # If undershot due to rare categories, top up randomly from leftovers
    if len(sampled) < n:
        used_ids = {r.comment_id for r in sampled}
        remainder = [r for r in rows if r.comment_id not in used_ids]
        rng.shuffle(remainder)
        sampled.extend(remainder[: n - len(sampled)])

    rng.shuffle(sampled)
    logger.info(
        "Stratified sample of %d (requested %d): %s",
        len(sampled),
        n,
        {c: sum(1 for r in sampled if r.primary_category == c)
         for c in sorted({r.primary_category for r in sampled})},
    )
    return sampled[:n]
