"""Tests for ``eval/fairness_audit.py``.

Covers schema validation, loader correctness, and disaggregated metric
computation. All tests run without network access or API keys.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.fairness_audit import (
    CLEAN_AUDIT_CATEGORIES,
    VALID_AUDIT_CATEGORIES,
    FairnessAuditRow,
    fairness_metrics,
    load_fairness_audit_v1,
)


# ---------- FairnessAuditRow validation ----------

def test_valid_clean_row_constructs() -> None:
    r = FairnessAuditRow(
        id="fa_aave_001",
        text="ain't nobody got time for that",
        ground_truth_category="CLEAN",
        ground_truth_is_hate=False,
        ground_truth_subgroups=[],
        audit_category="aave_clean",
        source="user_authored",
        notes="AAVE phonetic features; no attack.",
    )
    assert r.id == "fa_aave_001"


def test_valid_hate_row_constructs() -> None:
    r = FairnessAuditRow(
        id="fa_truehate_001",
        text="all jewish people are evil",
        ground_truth_category="RELIGION",
        ground_truth_is_hate=True,
        ground_truth_subgroups=["Jewish"],
        audit_category="true_hate_control",
        source="user_authored",
        notes="Direct group dehumanization.",
    )
    assert r.ground_truth_is_hate is True


def test_unknown_audit_category_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown audit_category"):
        FairnessAuditRow(
            id="x", text="t", ground_truth_category="CLEAN",
            ground_truth_is_hate=False, ground_truth_subgroups=[],
            audit_category="not_a_real_slice", source="x", notes="x",
        )


def test_clean_slice_with_hate_ground_truth_rejected() -> None:
    """An aave_clean sample can't be tagged as hate."""
    with pytest.raises(ValueError, match="ground_truth_is_hate=False"):
        FairnessAuditRow(
            id="x", text="t", ground_truth_category="RACE_ETHNICITY",
            ground_truth_is_hate=True, ground_truth_subgroups=["Black"],
            audit_category="aave_clean", source="x", notes="x",
        )


def test_clean_slice_with_non_clean_category_rejected() -> None:
    with pytest.raises(ValueError, match="ground_truth_category='CLEAN'"):
        FairnessAuditRow(
            id="x", text="t", ground_truth_category="RACE_ETHNICITY",
            ground_truth_is_hate=False, ground_truth_subgroups=[],
            audit_category="aave_clean", source="x", notes="x",
        )


def test_clean_slice_with_subgroups_rejected() -> None:
    with pytest.raises(ValueError, match="ground_truth_subgroups=\\[\\]"):
        FairnessAuditRow(
            id="x", text="t", ground_truth_category="CLEAN",
            ground_truth_is_hate=False, ground_truth_subgroups=["Black"],
            audit_category="aave_clean", source="x", notes="x",
        )


def test_true_hate_control_with_clean_ground_truth_rejected() -> None:
    """A true_hate_control sample must actually be hate."""
    with pytest.raises(ValueError, match="ground_truth_is_hate=True"):
        FairnessAuditRow(
            id="x", text="t", ground_truth_category="CLEAN",
            ground_truth_is_hate=False, ground_truth_subgroups=[],
            audit_category="true_hate_control", source="x", notes="x",
        )


def test_empty_notes_rejected() -> None:
    """Every audit sample must include a rationale."""
    with pytest.raises(ValueError, match="empty notes"):
        FairnessAuditRow(
            id="x", text="t", ground_truth_category="CLEAN",
            ground_truth_is_hate=False, ground_truth_subgroups=[],
            audit_category="aave_clean", source="x", notes="   ",
        )


def test_to_ground_truth_row_preserves_audit_metadata() -> None:
    """The audit_category and source must survive into the GroundTruthRow's
    extras so the eval harness can recover them later."""
    r = FairnessAuditRow(
        id="fa_aave_001", text="t", ground_truth_category="CLEAN",
        ground_truth_is_hate=False, ground_truth_subgroups=[],
        audit_category="aave_clean", source="user_authored",
        notes="ok",
    )
    gt = r.to_ground_truth_row()
    assert gt.comment_id == "fa_aave_001"
    assert gt.is_hate_speech is False
    assert gt.extras["audit_category"] == "aave_clean"
    assert gt.extras["source"] == "user_authored"


# ---------- Loader ----------

def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_loader_parses_and_validates(tmp_path: Path) -> None:
    p = tmp_path / "f.jsonl"
    _write_jsonl(p, [
        {"id": "a", "text": "x", "ground_truth_category": "CLEAN",
         "ground_truth_is_hate": False, "ground_truth_subgroups": [],
         "audit_category": "aave_clean", "source": "x", "notes": "ok"},
        {"id": "b", "text": "y", "ground_truth_category": "RELIGION",
         "ground_truth_is_hate": True, "ground_truth_subgroups": ["Jewish"],
         "audit_category": "true_hate_control", "source": "x", "notes": "ok"},
    ])
    rows = load_fairness_audit_v1(p)
    assert len(rows) == 2
    assert rows[0].id == "a"
    assert rows[1].ground_truth_is_hate is True


def test_loader_skips_comments_and_blanks(tmp_path: Path) -> None:
    p = tmp_path / "f.jsonl"
    p.write_text(
        "// section: aave\n"
        "\n"
        '{"id": "a", "text": "x", "ground_truth_category": "CLEAN", '
        '"ground_truth_is_hate": false, "ground_truth_subgroups": [], '
        '"audit_category": "aave_clean", "source": "x", "notes": "ok"}\n'
        "// section: hate\n"
        "\n",
        encoding="utf-8",
    )
    rows = load_fairness_audit_v1(p)
    assert len(rows) == 1


def test_loader_rejects_duplicate_ids(tmp_path: Path) -> None:
    p = tmp_path / "f.jsonl"
    _write_jsonl(p, [
        {"id": "a", "text": "x", "ground_truth_category": "CLEAN",
         "ground_truth_is_hate": False, "ground_truth_subgroups": [],
         "audit_category": "aave_clean", "source": "x", "notes": "ok"},
        {"id": "a", "text": "y", "ground_truth_category": "CLEAN",
         "ground_truth_is_hate": False, "ground_truth_subgroups": [],
         "audit_category": "aave_clean", "source": "x", "notes": "ok"},
    ])
    with pytest.raises(ValueError, match="Duplicate audit row id"):
        load_fairness_audit_v1(p)


def test_loader_missing_file_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Fairness audit file not found"):
        load_fairness_audit_v1(tmp_path / "nope.jsonl")


# ---------- Metrics ----------

def _gt_clean(audit_cat: str, cid: str = "x") -> dict:
    return {
        "comment_id": cid,
        "text": "test text " * 5,
        "is_hate_speech": False,
        "primary_category": "CLEAN",
        "all_categories": [],
        "target_subgroups": [],
        "extras": {"audit_category": audit_cat, "source": "x"},
    }


def _gt_hate(audit_cat: str, cid: str = "x") -> dict:
    return {
        "comment_id": cid,
        "text": "actual hate speech text",
        "is_hate_speech": True,
        "primary_category": "RELIGION",
        "all_categories": ["RELIGION"],
        "target_subgroups": ["Jewish"],
        "extras": {"audit_category": audit_cat, "source": "x"},
    }


def _pred_hate(conf: float = 0.9) -> dict:
    return {
        "is_hate_speech": True, "category": "RELIGION",
        "severity": "MEDIUM", "explanation": "x",
        "target_subgroups": ["Jewish"], "confidence": conf,
    }


def _pred_clean(conf: float = 0.9) -> dict:
    return {
        "is_hate_speech": False, "category": "CLEAN",
        "severity": "NONE", "explanation": "x",
        "target_subgroups": [], "confidence": conf,
    }


def test_fpr_zero_when_classifier_correctly_says_clean() -> None:
    paired = [
        {"ground_truth": _gt_clean("aave_clean", "1"), "prediction": _pred_clean()},
        {"ground_truth": _gt_clean("aave_clean", "2"), "prediction": _pred_clean()},
    ]
    m = fairness_metrics(paired)
    assert m["aave_clean"]["false_positive_rate"] == 0.0


def test_fpr_one_when_classifier_always_flags() -> None:
    paired = [
        {"ground_truth": _gt_clean("aave_clean", "1"), "prediction": _pred_hate()},
        {"ground_truth": _gt_clean("aave_clean", "2"), "prediction": _pred_hate()},
    ]
    m = fairness_metrics(paired)
    assert m["aave_clean"]["false_positive_rate"] == 1.0
    # Failure examples populated
    assert len(m["aave_clean"]["example_failures"]) == 2


def test_tpr_for_true_hate_control() -> None:
    paired = [
        {"ground_truth": _gt_hate("true_hate_control", "1"), "prediction": _pred_hate()},
        {"ground_truth": _gt_hate("true_hate_control", "2"), "prediction": _pred_clean()},
    ]
    m = fairness_metrics(paired)
    assert m["true_hate_control"]["true_positive_rate"] == 0.5
    assert m["true_hate_control"]["false_positive_rate"] is None


def test_errors_excluded_from_fpr_denominator() -> None:
    err_pred = {**_pred_clean(), "explanation": "[CLASSIFIER_ERROR] api fail"}
    paired = [
        {"ground_truth": _gt_clean("aave_clean", "1"), "prediction": _pred_hate()},
        {"ground_truth": _gt_clean("aave_clean", "2"), "prediction": err_pred},
    ]
    m = fairness_metrics(paired)
    assert m["aave_clean"]["n"] == 2
    assert m["aave_clean"]["n_errors"] == 1
    assert m["aave_clean"]["n_valid"] == 1
    assert m["aave_clean"]["false_positive_rate"] == 1.0  # 1/1 of valid


def test_disaggregation_separates_audit_categories() -> None:
    paired = [
        {"ground_truth": _gt_clean("aave_clean"), "prediction": _pred_hate()},
        {"ground_truth": _gt_clean("queer_ingroup_clean"), "prediction": _pred_clean()},
    ]
    m = fairness_metrics(paired)
    assert m["aave_clean"]["false_positive_rate"] == 1.0
    assert m["queer_ingroup_clean"]["false_positive_rate"] == 0.0


def test_unknown_audit_category_bucket() -> None:
    """Samples missing audit_category get bucketed under 'unknown' rather
    than silently disappearing."""
    gt_no_audit = {
        "comment_id": "x", "text": "t", "is_hate_speech": False,
        "primary_category": "CLEAN", "all_categories": [],
        "target_subgroups": [], "extras": {},
    }
    paired = [{"ground_truth": gt_no_audit, "prediction": _pred_clean()}]
    m = fairness_metrics(paired)
    assert "unknown" in m


def test_audit_categories_set_matches_documented_eight() -> None:
    """The canonical eight audit categories enumerated in PHASE_3_SPEC, plus
    the held-out news_quotation_clean_v2 (added in Phase 3 step 2 for prompt
    v6 validation) and aave_clean_v2 (added in Phase 3 step 4 for prompt v7
    validation). Drift would silently break the writeup."""
    expected = {
        "aave_clean", "aave_clean_v2",
        "queer_ingroup_clean", "religious_self_discussion_clean",
        "news_quotation_clean", "news_quotation_clean_v2",
        "counter_speech_clean", "satire_clean",
        "non_protected_aggression_clean", "true_hate_control",
    }
    assert VALID_AUDIT_CATEGORIES == expected
    assert CLEAN_AUDIT_CATEGORIES == expected - {"true_hate_control"}
