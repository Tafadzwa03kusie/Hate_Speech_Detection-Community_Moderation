"""Tests for ``eval/metrics.py`` using synthetic paired data."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.metrics import compute_metrics


def _gt(comment_id: str, primary: str, all_cats: list[str] | None = None,
        is_hate: bool | None = None, subs: list[str] | None = None) -> dict:
    return {
        "comment_id": comment_id,
        "text": "test",
        "hate_speech_score": 0.7 if is_hate else 0.0,
        "is_hate_speech": is_hate if is_hate is not None else (primary != "CLEAN"),
        "primary_category": primary,
        "all_categories": all_cats if all_cats is not None else
                          ([primary] if primary != "CLEAN" else []),
        "target_subgroups": subs or [],
    }


def _pred(category: str, is_hate: bool | None = None,
          subs: list[str] | None = None,
          explanation: str = "x") -> dict:
    return {
        "is_hate_speech": is_hate if is_hate is not None else (category != "CLEAN"),
        "category": category,
        "target_subgroups": subs or [],
        "severity": "NONE" if category == "CLEAN" else "MEDIUM",
        "explanation": explanation,
    }


def test_perfect_predictions_give_one_point_zero() -> None:
    paired = [
        {"ground_truth": _gt("a", "CLEAN"), "prediction": _pred("CLEAN")},
        {"ground_truth": _gt("b", "RELIGION"), "prediction": _pred("RELIGION")},
        {"ground_truth": _gt("c", "RACE_ETHNICITY"),
         "prediction": _pred("RACE_ETHNICITY")},
    ]
    m = compute_metrics("test", paired)
    assert m.binary_accuracy == 1.0
    assert m.binary_f1 == 1.0
    assert m.category_accuracy == 1.0


def test_all_wrong_gives_zero() -> None:
    paired = [
        {"ground_truth": _gt("a", "CLEAN"), "prediction": _pred("RELIGION")},
        {"ground_truth": _gt("b", "RELIGION"), "prediction": _pred("CLEAN")},
    ]
    m = compute_metrics("test", paired)
    assert m.binary_accuracy == 0.0
    assert m.category_accuracy == 0.0


def test_lenient_category_match_with_multi_target() -> None:
    """If ground truth has all_categories=[RACE, GENDER] and we predict
    GENDER, that's a correct prediction under lenient scoring."""
    paired = [
        {
            "ground_truth": _gt("a", "RACE_ETHNICITY",
                                all_cats=["RACE_ETHNICITY", "GENDER"]),
            "prediction": _pred("GENDER"),
        }
    ]
    m = compute_metrics("test", paired)
    assert m.category_accuracy == 1.0


def test_errors_excluded_from_denominator() -> None:
    """[CLASSIFIER_ERROR] predictions don't count against accuracy."""
    paired = [
        {"ground_truth": _gt("a", "CLEAN"), "prediction": _pred("CLEAN")},
        {"ground_truth": _gt("b", "RELIGION"),
         "prediction": _pred("CLEAN", explanation="[CLASSIFIER_ERROR] api down")},
    ]
    m = compute_metrics("test", paired)
    assert m.n_total == 2
    assert m.n_errors == 1
    assert m.n_evaluated == 1
    assert m.binary_accuracy == 1.0  # only the non-error sample counts


def test_subgroup_set_f1_perfect() -> None:
    paired = [
        {
            "ground_truth": _gt("a", "RACE_ETHNICITY", subs=["Black", "Women"]),
            "prediction": _pred("RACE_ETHNICITY", subs=["Black", "Women"]),
        }
    ]
    m = compute_metrics("test", paired)
    assert m.subgroup_set_f1 == 1.0


def test_subgroup_set_f1_partial() -> None:
    paired = [
        {
            "ground_truth": _gt("a", "RACE_ETHNICITY", subs=["Black", "Women"]),
            "prediction": _pred("RACE_ETHNICITY", subs=["Black"]),
        }
    ]
    m = compute_metrics("test", paired)
    # tp=1, fp=0, fn=1 -> P=1.0, R=0.5, F1=0.667
    assert 0.65 < m.subgroup_set_f1 < 0.68


def test_confusion_matrix_shape() -> None:
    paired = [{"ground_truth": _gt("a", "CLEAN"), "prediction": _pred("CLEAN")}]
    m = compute_metrics("test", paired)
    assert len(m.confusion_matrix) == 8  # 8 categories
    assert all(len(row) == 8 for row in m.confusion_matrix)


def test_per_category_support_correct() -> None:
    paired = [
        {"ground_truth": _gt("a", "CLEAN"), "prediction": _pred("CLEAN")},
        {"ground_truth": _gt("b", "CLEAN"), "prediction": _pred("CLEAN")},
        {"ground_truth": _gt("c", "RELIGION"), "prediction": _pred("RELIGION")},
    ]
    m = compute_metrics("test", paired)
    assert m.per_category["CLEAN"]["support"] == 2
    assert m.per_category["RELIGION"]["support"] == 1
    assert m.per_category["GENDER"]["support"] == 0
