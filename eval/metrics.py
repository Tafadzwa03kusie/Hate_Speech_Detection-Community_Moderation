"""Evaluation metrics.

Computes the metrics that go in the report:
  - Overall accuracy and binary (hate vs clean) accuracy
  - Per-category precision / recall / F1 (multi-target lenient: prediction
    counts as correct if it matches any of the ground-truth ``all_categories``)
  - Confusion matrix as a NumPy array + matplotlib heatmap
  - Subgroup-level F1 (set-based: F1 of predicted vs true subgroup sets)
  - Error count (excluded from accuracy denominators)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CATEGORY_ORDER = [
    "CLEAN",
    "RACE_ETHNICITY",
    "RELIGION",
    "NATIONAL_ORIGIN",
    "GENDER",
    "SEXUAL_ORIENTATION",
    "AGE",
    "DISABILITY",
]


@dataclass
class EvalMetrics:
    """Computed metrics for one classifier run."""

    classifier_name: str
    n_total: int
    n_errors: int
    n_evaluated: int  # n_total - n_errors

    # Binary
    binary_accuracy: float       # is_hate_speech correct
    binary_precision: float
    binary_recall: float
    binary_f1: float

    # Multi-class (lenient: pred in all_categories counts as correct)
    category_accuracy: float
    category_macro_f1: float
    per_category: dict[str, dict[str, float]] = field(default_factory=dict)

    # Multi-label subgroup
    subgroup_set_f1: float = 0.0

    confusion_matrix: list[list[int]] = field(default_factory=list)
    category_labels: list[str] = field(default_factory=lambda: list(CATEGORY_ORDER))

    def to_dict(self) -> dict[str, Any]:
        return {
            "classifier_name": self.classifier_name,
            "n_total": self.n_total,
            "n_errors": self.n_errors,
            "n_evaluated": self.n_evaluated,
            "binary": {
                "accuracy": self.binary_accuracy,
                "precision": self.binary_precision,
                "recall": self.binary_recall,
                "f1": self.binary_f1,
            },
            "category": {
                "accuracy": self.category_accuracy,
                "macro_f1": self.category_macro_f1,
                "per_category": self.per_category,
            },
            "subgroup_set_f1": self.subgroup_set_f1,
            "confusion_matrix": self.confusion_matrix,
            "category_labels": self.category_labels,
        }


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def compute_metrics(
    classifier_name: str,
    paired: list[dict],
) -> EvalMetrics:
    """Compute all metrics for a classifier run.

    ``paired`` is a list of dicts with keys ``ground_truth`` and ``prediction``
    where each is a dict with at least ``is_hate_speech``, ``category``,
    ``target_subgroups`` (and ground_truth has ``all_categories``).

    Predictions whose explanation starts with ``[CLASSIFIER_ERROR]`` are
    excluded from accuracy denominators but counted in ``n_errors``.
    """
    n_total = len(paired)
    error_pairs = [
        p for p in paired
        if str(p["prediction"].get("explanation", "")).startswith("[CLASSIFIER_ERROR]")
    ]
    n_errors = len(error_pairs)
    valid = [p for p in paired if p not in error_pairs]
    n_evaluated = len(valid)

    if n_evaluated == 0:
        logger.warning("All predictions errored; metrics will be zero.")
        return EvalMetrics(
            classifier_name=classifier_name,
            n_total=n_total, n_errors=n_errors, n_evaluated=0,
            binary_accuracy=0.0, binary_precision=0.0,
            binary_recall=0.0, binary_f1=0.0,
            category_accuracy=0.0, category_macro_f1=0.0,
            confusion_matrix=[[0] * len(CATEGORY_ORDER) for _ in CATEGORY_ORDER],
        )

    # ---- Binary metrics ----
    tp = sum(1 for p in valid
             if p["prediction"]["is_hate_speech"] and p["ground_truth"]["is_hate_speech"])
    fp = sum(1 for p in valid
             if p["prediction"]["is_hate_speech"] and not p["ground_truth"]["is_hate_speech"])
    fn = sum(1 for p in valid
             if not p["prediction"]["is_hate_speech"] and p["ground_truth"]["is_hate_speech"])
    tn = sum(1 for p in valid
             if not p["prediction"]["is_hate_speech"] and not p["ground_truth"]["is_hate_speech"])
    binary_accuracy = _safe_div(tp + tn, tp + fp + fn + tn)
    binary_precision = _safe_div(tp, tp + fp)
    binary_recall = _safe_div(tp, tp + fn)
    binary_f1 = _safe_div(2 * binary_precision * binary_recall,
                          binary_precision + binary_recall)

    # ---- Multi-class category metrics (lenient) ----
    n_correct_lenient = 0
    for p in valid:
        pred_cat = p["prediction"]["category"]
        gt_cats = p["ground_truth"].get("all_categories") or [
            p["ground_truth"]["primary_category"]
        ]
        if not gt_cats:
            gt_cats = ["CLEAN"]
        # CLEAN ground truth: predicting anything non-CLEAN is wrong.
        # Non-CLEAN ground truth: predicting any matching category is correct.
        if "CLEAN" in gt_cats and pred_cat == "CLEAN":
            n_correct_lenient += 1
        elif "CLEAN" not in gt_cats and pred_cat in gt_cats:
            n_correct_lenient += 1
    category_accuracy = _safe_div(n_correct_lenient, n_evaluated)

    # Per-category P/R/F1 using primary_category as ground truth (strict)
    per_category: dict[str, dict[str, float]] = {}
    macro_f1_sum = 0.0
    for cat in CATEGORY_ORDER:
        c_tp = sum(1 for p in valid
                   if p["prediction"]["category"] == cat
                   and p["ground_truth"]["primary_category"] == cat)
        c_fp = sum(1 for p in valid
                   if p["prediction"]["category"] == cat
                   and p["ground_truth"]["primary_category"] != cat)
        c_fn = sum(1 for p in valid
                   if p["prediction"]["category"] != cat
                   and p["ground_truth"]["primary_category"] == cat)
        prec = _safe_div(c_tp, c_tp + c_fp)
        rec = _safe_div(c_tp, c_tp + c_fn)
        f1 = _safe_div(2 * prec * rec, prec + rec)
        support = sum(1 for p in valid
                      if p["ground_truth"]["primary_category"] == cat)
        per_category[cat] = {
            "precision": prec, "recall": rec, "f1": f1, "support": support,
        }
        macro_f1_sum += f1
    category_macro_f1 = macro_f1_sum / len(CATEGORY_ORDER)

    # Confusion matrix (rows = true, cols = predicted)
    idx = {c: i for i, c in enumerate(CATEGORY_ORDER)}
    cm = [[0] * len(CATEGORY_ORDER) for _ in CATEGORY_ORDER]
    for p in valid:
        true_i = idx.get(p["ground_truth"]["primary_category"])
        pred_i = idx.get(p["prediction"]["category"])
        if true_i is not None and pred_i is not None:
            cm[true_i][pred_i] += 1

    # Subgroup multi-label F1 (set-based, micro-averaged)
    sg_tp = sg_fp = sg_fn = 0
    for p in valid:
        pred_set = set(p["prediction"].get("target_subgroups") or [])
        true_set = set(p["ground_truth"].get("target_subgroups") or [])
        sg_tp += len(pred_set & true_set)
        sg_fp += len(pred_set - true_set)
        sg_fn += len(true_set - pred_set)
    sg_prec = _safe_div(sg_tp, sg_tp + sg_fp)
    sg_rec = _safe_div(sg_tp, sg_tp + sg_fn)
    sg_f1 = _safe_div(2 * sg_prec * sg_rec, sg_prec + sg_rec)

    return EvalMetrics(
        classifier_name=classifier_name,
        n_total=n_total, n_errors=n_errors, n_evaluated=n_evaluated,
        binary_accuracy=binary_accuracy,
        binary_precision=binary_precision,
        binary_recall=binary_recall,
        binary_f1=binary_f1,
        category_accuracy=category_accuracy,
        category_macro_f1=category_macro_f1,
        per_category=per_category,
        subgroup_set_f1=sg_f1,
        confusion_matrix=cm,
    )


def plot_confusion_matrix(metrics: EvalMetrics, output_path: str | Path) -> Path:
    """Save a labelled confusion matrix heatmap as PNG."""
    import matplotlib.pyplot as plt
    import numpy as np

    cm = np.array(metrics.confusion_matrix)
    labels = metrics.category_labels

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm, cmap="Reds", aspect="auto")

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix — {metrics.classifier_name}")

    # Annotate cells; pick text color by cell intensity
    vmax = cm.max() if cm.max() > 0 else 1
    for i in range(len(labels)):
        for j in range(len(labels)):
            color = "white" if cm[i][j] > vmax * 0.5 else "black"
            ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                    color=color, fontsize=9)

    fig.colorbar(im, ax=ax, label="Count")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved confusion matrix to %s", output_path)
    return output_path
