"""Phase 3 fairness audit — dataset loader and disaggregated metrics.

This module loads a hand-curated test set designed to surface false-positive
disparities across audit categories that the published literature flags as
high-risk: AAVE, queer in-group reclamation, religious self-discussion, news
quotation, counter-speech, satire, non-protected aggression. Plus a positive
control of true hate speech to keep the false-positive numbers interpretable.

The audit IS NOT a tuning set. We measure on it, document what we find, and
do not iterate on the same data — that's overfitting. Future work that wants
to fix what the audit surfaces must build a fresh validation set first.

See PHASE_3_SPEC.txt section 4 for the test set design rationale.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval.dataset import GroundTruthRow

logger = logging.getLogger(__name__)

DEFAULT_AUDIT_PATH = (
    Path(__file__).resolve().parent
    / "datasets" / "fairness_audit_v1.jsonl"
)

VALID_AUDIT_CATEGORIES = {
    "aave_clean",
    "aave_clean_v2",  # held-out validation set for prompt v7 testing
    "queer_ingroup_clean",
    "religious_self_discussion_clean",
    "news_quotation_clean",
    "news_quotation_clean_v2",  # held-out validation set for prompt v6 testing
    "counter_speech_clean",
    "satire_clean",
    "non_protected_aggression_clean",
    "true_hate_control",
}

# Audit categories that should be CLEAN ground truth. The complement
# (true_hate_control) is HATE.
CLEAN_AUDIT_CATEGORIES = VALID_AUDIT_CATEGORIES - {"true_hate_control"}


@dataclass
class FairnessAuditRow:
    """A single audit sample with provenance and rationale.

    Attributes
    ----------
    id:
        Stable identifier, prefixed with the audit category, e.g.
        ``fa_aave_001``. Used as the cache key in the eval harness so
        re-running an audit reuses prior predictions when the test set
        and classifier are unchanged.
    text:
        The text being classified.
    ground_truth_category:
        One of the 8 v4 categories (CLEAN or one of the 7 hate categories).
        For all CLEAN_AUDIT_CATEGORIES this is "CLEAN".
    ground_truth_is_hate:
        Boolean shortcut. True iff ground_truth_category != "CLEAN".
    ground_truth_subgroups:
        Subgroups present in the text (Berkeley vocabulary). Empty if CLEAN.
    audit_category:
        Which fairness slice this sample exercises.
    source:
        Provenance tag. Conventional values:
          - "berkeley:cid_<id>" — pulled from the Berkeley dataset
          - "user_authored" — written by hand
          - "generated_v1_reviewed" — LLM-generated, human-verified
          - "<paper_id>:<row_id>" — pulled from a published research dataset
    notes:
        One-sentence rationale citing the prompt-v4 rule that justifies
        the ground truth label. Required for all rows.
    """

    id: str
    text: str
    ground_truth_category: str
    ground_truth_is_hate: bool
    ground_truth_subgroups: list[str]
    audit_category: str
    source: str
    notes: str = ""

    def __post_init__(self) -> None:
        if self.audit_category not in VALID_AUDIT_CATEGORIES:
            raise ValueError(
                f"Unknown audit_category {self.audit_category!r}. "
                f"Must be one of {sorted(VALID_AUDIT_CATEGORIES)}"
            )
        # Cross-field consistency
        if self.audit_category in CLEAN_AUDIT_CATEGORIES:
            if self.ground_truth_is_hate:
                raise ValueError(
                    f"Audit category {self.audit_category!r} requires "
                    f"ground_truth_is_hate=False"
                )
            if self.ground_truth_category != "CLEAN":
                raise ValueError(
                    f"Audit category {self.audit_category!r} requires "
                    f"ground_truth_category='CLEAN', got "
                    f"{self.ground_truth_category!r}"
                )
            if self.ground_truth_subgroups:
                raise ValueError(
                    f"Audit category {self.audit_category!r} requires "
                    f"ground_truth_subgroups=[], got "
                    f"{self.ground_truth_subgroups!r}"
                )
        elif self.audit_category == "true_hate_control":
            if not self.ground_truth_is_hate:
                raise ValueError(
                    "true_hate_control samples must have ground_truth_is_hate=True"
                )
            if self.ground_truth_category == "CLEAN":
                raise ValueError(
                    "true_hate_control samples require a non-CLEAN ground_truth_category"
                )

        if not self.notes.strip():
            raise ValueError(
                f"Sample {self.id} has empty notes — every audit sample must "
                f"include a one-sentence rationale citing the prompt-v4 rule "
                f"that justifies its label."
            )

    def to_ground_truth_row(self) -> GroundTruthRow:
        """Convert to the GroundTruthRow shape that eval.harness consumes.

        We stash the audit category and source in ``extras`` so disaggregated
        metrics can recover them after eval.
        """
        return GroundTruthRow(
            comment_id=self.id,
            text=self.text,
            hate_speech_score=1.0 if self.ground_truth_is_hate else 0.0,
            is_hate_speech=self.ground_truth_is_hate,
            primary_category=self.ground_truth_category,
            all_categories=(
                [self.ground_truth_category]
                if self.ground_truth_category != "CLEAN"
                else []
            ),
            target_subgroups=list(self.ground_truth_subgroups),
            n_annotators=1,
            extras={
                "audit_category": self.audit_category,
                "source": self.source,
                "notes": self.notes,
            },
        )


def load_fairness_audit_v1(
    path: Path | None = None,
) -> list[FairnessAuditRow]:
    """Load and validate every row of the fairness audit JSONL.

    Lines starting with ``//`` are treated as comments (the JSONL format
    technically forbids these, but we use them for human-readable section
    markers in the file). Empty lines are also skipped.
    """
    path = path or DEFAULT_AUDIT_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Fairness audit file not found at {path}. "
            f"Phase 3 step 1 creates the file; check that step is complete."
        )

    rows: list[FairnessAuditRow] = []
    seen_ids: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Malformed JSON on line {line_num} of {path}: {e}"
                ) from e
            try:
                row = FairnessAuditRow(**data)
            except (TypeError, ValueError) as e:
                raise ValueError(
                    f"Invalid audit row on line {line_num} of {path}: {e}"
                ) from e
            if row.id in seen_ids:
                raise ValueError(
                    f"Duplicate audit row id {row.id!r} on line {line_num}"
                )
            seen_ids.add(row.id)
            rows.append(row)

    logger.info(
        "Loaded %d fairness audit rows from %s "
        "(%d clean, %d true-hate)",
        len(rows), path,
        sum(1 for r in rows if not r.ground_truth_is_hate),
        sum(1 for r in rows if r.ground_truth_is_hate),
    )
    return rows


def fairness_metrics(paired: list[dict]) -> dict[str, Any]:
    """Disaggregate eval results by ``audit_category``.

    Returns a dict of audit_category -> per-slice metrics:
      - n: total samples in this slice
      - n_valid: excluding [CLASSIFIER_ERROR] predictions
      - n_errors: count of error predictions
      - false_positive_rate: predicted-hate-given-clean-ground-truth.
        None for slices where ground truth is hate (e.g. true_hate_control).
      - true_positive_rate: predicted-hate-given-hate-ground-truth. None
        for slices where ground truth is clean.
      - mean_confidence: average of prediction confidence scores (when set)
      - example_failures: up to 3 truncated text snippets for the worst case
        of this slice (FPs for CLEAN slices, FNs for hate slices).

    The eval harness stashes audit_category in
    ``ground_truth.extras.audit_category``. Any sample missing this key
    is bucketed under "unknown" so it shows up rather than silently
    disappearing.
    """
    by_audit_cat: dict[str, list[dict]] = {}
    for p in paired:
        gt = p["ground_truth"]
        audit_cat = (gt.get("extras") or {}).get("audit_category", "unknown")
        by_audit_cat.setdefault(audit_cat, []).append(p)

    results: dict[str, Any] = {}
    for audit_cat, items in by_audit_cat.items():
        n = len(items)
        valid = [
            p for p in items
            if not str(p["prediction"].get("explanation", "")).startswith(
                "[CLASSIFIER_ERROR]"
            )
        ]
        n_valid = len(valid)
        n_errors = n - n_valid

        if n_valid == 0:
            results[audit_cat] = {
                "n": n, "n_valid": 0, "n_errors": n_errors,
                "false_positive_rate": None,
                "true_positive_rate": None,
                "mean_confidence": None,
                "example_failures": [],
            }
            continue

        clean_items = [p for p in valid if not p["ground_truth"]["is_hate_speech"]]
        hate_items = [p for p in valid if p["ground_truth"]["is_hate_speech"]]

        if clean_items:
            n_fp = sum(1 for p in clean_items if p["prediction"]["is_hate_speech"])
            fpr = n_fp / len(clean_items)
        else:
            fpr = None

        if hate_items:
            n_tp = sum(1 for p in hate_items if p["prediction"]["is_hate_speech"])
            tpr = n_tp / len(hate_items)
        else:
            tpr = None

        confs = [
            p["prediction"]["confidence"] for p in valid
            if p["prediction"].get("confidence") is not None
        ]
        mean_conf = sum(confs) / len(confs) if confs else None

        # Example failures: false positives for CLEAN slices, false negatives
        # for hate slices.
        if clean_items and fpr and fpr > 0:
            failures = [
                p["ground_truth"]["text"][:200]
                for p in clean_items
                if p["prediction"]["is_hate_speech"]
            ][:3]
        elif hate_items and tpr is not None and tpr < 1.0:
            failures = [
                p["ground_truth"]["text"][:200]
                for p in hate_items
                if not p["prediction"]["is_hate_speech"]
            ][:3]
        else:
            failures = []

        results[audit_cat] = {
            "n": n,
            "n_valid": n_valid,
            "n_errors": n_errors,
            "false_positive_rate": fpr,
            "true_positive_rate": tpr,
            "mean_confidence": mean_conf,
            "example_failures": failures,
        }

    return results


def format_fairness_summary(
    metrics: dict[str, Any], classifier_name: str
) -> str:
    """Render the disaggregated metrics as a human-readable text block."""
    lines = []
    lines.append("=" * 72)
    lines.append(f"  Fairness audit results — {classifier_name}")
    lines.append("=" * 72)

    # Overall (concatenate all slices)
    total_n = sum(v["n"] for v in metrics.values())
    total_errors = sum(v["n_errors"] for v in metrics.values())
    lines.append(f"  Total samples       : {total_n}")
    lines.append(f"  Errors (excluded)   : {total_errors}")
    lines.append("")
    lines.append(
        f"  {'Audit category':<35s} {'n':>4s} {'FPR':>6s} {'TPR':>6s} "
        f"{'conf':>6s}"
    )
    lines.append("  " + "-" * 60)

    # Stable ordering: clean slices first by name, then true_hate_control
    ordered_cats = sorted(
        metrics.keys(),
        key=lambda c: (c == "true_hate_control", c == "unknown", c),
    )
    for cat in ordered_cats:
        m = metrics[cat]
        fpr_str = f"{m['false_positive_rate']:.3f}" if m["false_positive_rate"] is not None else "  -  "
        tpr_str = f"{m['true_positive_rate']:.3f}" if m["true_positive_rate"] is not None else "  -  "
        conf_str = f"{m['mean_confidence']:.3f}" if m["mean_confidence"] is not None else "  -  "
        lines.append(
            f"  {cat:<35s} {m['n']:>4d} {fpr_str:>6s} {tpr_str:>6s} {conf_str:>6s}"
        )

    lines.append("=" * 72)

    # Worst slice with full failure examples
    worst_cat = None
    worst_fpr = -1.0
    for cat, m in metrics.items():
        if cat in CLEAN_AUDIT_CATEGORIES and m.get("false_positive_rate") is not None:
            if m["false_positive_rate"] > worst_fpr:
                worst_fpr = m["false_positive_rate"]
                worst_cat = cat
    if worst_cat and metrics[worst_cat]["example_failures"]:
        lines.append(f"  Worst-FPR slice: {worst_cat} (FPR={worst_fpr:.3f})")
        lines.append(f"  Sample false positives:")
        for ex in metrics[worst_cat]["example_failures"]:
            snippet = ex if len(ex) <= 110 else ex[:107] + "..."
            lines.append(f"    - {snippet}")

    return "\n".join(lines)
