"""Unit tests for soft multi-label error metrics in Sproutly.Engine.oracle."""

from __future__ import annotations

import pytest

from Sproutly.Core.schemas import LabelAssignment, LabelMode
from Sproutly.Engine.oracle import (
    InteractiveCallbackAuditor,
    OracleAuditor,
    compute_label_set_error,
)


def test_compute_label_set_error_single_label_and_validation() -> None:
    assert compute_label_set_error(["cat"], ["cat"]) == 0.0
    assert compute_label_set_error(["cat", ""], ["cat"], label_mode="single_label") == 0.0
    assert (
        compute_label_set_error(
            ["cat", "dog"],
            ["cat"],
            label_mode=LabelMode.SINGLE_LABEL,
            multilabel_error_metric="jaccard",
        )
        == 1.0
    )

    with pytest.raises(ValueError, match="multilabel_error_metric"):
        compute_label_set_error(["cat"], ["cat"], multilabel_error_metric="hamming")  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        compute_label_set_error(["cat"], ["cat"], label_mode="invalid_mode")


def test_compute_label_set_error_multilabel_modes() -> None:
    # Exact mode in multi-label
    assert (
        compute_label_set_error(
            ["b", "a"],
            ["a", "b"],
            label_mode=LabelMode.MULTI_LABEL,
            multilabel_error_metric="exact",
        )
        == 0.0
    )
    assert (
        compute_label_set_error(
            ["a", "b"],
            ["a"],
            label_mode=LabelMode.MULTI_LABEL,
            multilabel_error_metric="exact",
        )
        == 1.0
    )

    # Empty set boundaries
    assert (
        compute_label_set_error([], [], label_mode=LabelMode.MULTI_LABEL, multilabel_error_metric="jaccard")
        == 0.0
    )
    assert (
        compute_label_set_error(["a"], [], label_mode=LabelMode.MULTI_LABEL, multilabel_error_metric="jaccard")
        == 1.0
    )
    assert (
        compute_label_set_error([], ["a"], label_mode=LabelMode.MULTI_LABEL, multilabel_error_metric="f1")
        == 1.0
    )

    # Partial overlap: {a, b} vs {a, c} -> |inter|=1, |union|=3, |A|+|B|=4
    assert compute_label_set_error(
        ["a", "b"],
        ["a", "c"],
        label_mode=LabelMode.MULTI_LABEL,
        multilabel_error_metric="jaccard",
    ) == pytest.approx(2.0 / 3.0)
    assert compute_label_set_error(
        ["a", "b"],
        ["a", "c"],
        label_mode=LabelMode.MULTI_LABEL,
        multilabel_error_metric="f1",
    ) == pytest.approx(0.5)

    # Subset: {a, b} vs {a} -> jaccard=0.5, f1=1-2/3=1/3
    assert compute_label_set_error(
        ["a", "b"],
        ["a"],
        label_mode=LabelMode.MULTI_LABEL,
        multilabel_error_metric="jaccard",
    ) == pytest.approx(0.5)
    assert compute_label_set_error(
        ["a", "b"],
        ["a"],
        label_mode=LabelMode.MULTI_LABEL,
        multilabel_error_metric="f1",
    ) == pytest.approx(1.0 / 3.0)


def test_oracle_auditor_multilabel_metrics_and_single_label_compat() -> None:
    gt = {
        "s0": ["a", "c"],
        "s1": ["a", "b"],
    }
    candidates = [
        LabelAssignment("s0", ["a", "b"], "bloom", 1, 0.55, "auto"),
        LabelAssignment("s1", ["a", "b"], "bloom", 1, 0.85, "auto"),
    ]

    # Default single_label behavior stays exact: s0=1.0, s1=0.0 -> 0.5
    single_auditor = OracleAuditor(gt, sample_size=2, boundary_ratio=0.5, seed=42)
    _, single_err = single_auditor.audit(candidates, round_idx=1)
    assert single_err == pytest.approx(0.5)

    # Multi-label exact: s0=1.0, s1=0.0 -> 0.5
    exact_auditor = OracleAuditor(
        gt,
        sample_size=2,
        boundary_ratio=0.5,
        seed=42,
        label_mode=LabelMode.MULTI_LABEL,
        multilabel_error_metric="exact",
    )
    _, exact_err = exact_auditor.audit(candidates, round_idx=1)
    assert exact_err == pytest.approx(0.5)

    # Multi-label jaccard: s0=2/3, s1=0.0 -> 1/3
    jaccard_auditor = OracleAuditor(
        gt,
        sample_size=2,
        boundary_ratio=0.5,
        seed=42,
        label_mode=LabelMode.MULTI_LABEL,
        multilabel_error_metric="jaccard",
    )
    reviewed, jaccard_err = jaccard_auditor.audit(candidates, round_idx=1)
    assert len(reviewed) == 2
    assert jaccard_err == pytest.approx(1.0 / 3.0)
    assert jaccard_auditor.audit_history[-1]["errors"] == pytest.approx(2.0 / 3.0)

    # Multi-label f1: s0=0.5, s1=0.0 -> 0.25
    f1_auditor = OracleAuditor(
        gt,
        sample_size=2,
        boundary_ratio=0.5,
        seed=42,
        label_mode=LabelMode.MULTI_LABEL,
        multilabel_error_metric="f1",
    )
    _, f1_err = f1_auditor.audit(candidates, round_idx=1)
    assert f1_err == pytest.approx(0.25)

    with pytest.raises(ValueError, match="multilabel_error_metric"):
        OracleAuditor(gt, multilabel_error_metric="bad")  # type: ignore[arg-type]


def test_oracle_auditor_multilabel_random_only() -> None:
    gt = {
        "boundary": ["z"],
        "random": ["a"],
    }
    candidates = [
        LabelAssignment("boundary", ["a"], "bloom", 1, 0.10, "auto"),
        LabelAssignment("random", ["a", "b"], "bloom", 1, 0.90, "auto"),
    ]

    jaccard_rand = OracleAuditor(
        gt,
        sample_size=2,
        boundary_ratio=0.5,
        seed=7,
        rollback_error_mode="random_only",
        label_mode=LabelMode.MULTI_LABEL,
        multilabel_error_metric="jaccard",
    )
    _, err_j = jaccard_rand.audit(candidates, round_idx=1)
    assert err_j == pytest.approx(0.5)

    f1_rand = OracleAuditor(
        gt,
        sample_size=2,
        boundary_ratio=0.5,
        seed=7,
        rollback_error_mode="random_only",
        label_mode=LabelMode.MULTI_LABEL,
        multilabel_error_metric="f1",
    )
    _, err_f1 = f1_rand.audit(candidates, round_idx=1)
    assert err_f1 == pytest.approx(1.0 / 3.0)


def test_interactive_callback_auditor_multilabel_and_random_only() -> None:
    candidates = [
        LabelAssignment("b0", ["a"], "bloom", 1, 0.10, "auto"),
        LabelAssignment("r0", ["a", "b"], "bloom", 1, 0.90, "auto"),
        LabelAssignment("r1", ["x"], "bloom", 1, 0.95, "auto"),
    ]

    def _cb(batch: list[LabelAssignment], round_idx: int) -> list[LabelAssignment]:
        out: list[LabelAssignment] = []
        for item in batch:
            if item.sample_id == "b0":
                out.append(LabelAssignment("b0", [], "interactive", round_idx, 1.0, "unknown"))
            elif item.sample_id == "r0":
                out.append(LabelAssignment("r0", ["a"], "interactive", round_idx, 1.0, "reviewed"))
            else:
                out.append(
                    LabelAssignment("r1", ["x"], "interactive", round_idx, 0.0, "review_queue")
                )
        return out

    # sample_size=3, boundary_ratio=0.33 -> 1 boundary (b0), 2 random (r0, r1; r1 skipped as review_queue)
    auditor_all = InteractiveCallbackAuditor(
        callback=_cb,
        sample_size=3,
        boundary_ratio=0.33,
        seed=42,
        rollback_error_mode="all",
        label_mode=LabelMode.MULTI_LABEL,
        multilabel_error_metric="jaccard",
    )
    _, err_all = auditor_all.audit(candidates, round_idx=1)
    # b0: unknown -> 1.0; r0: {a,b} vs {a} -> 0.5; mean = 0.75
    assert err_all == pytest.approx(0.75)
    assert auditor_all.total_human_queries == 2

    auditor_rand = InteractiveCallbackAuditor(
        callback=_cb,
        sample_size=3,
        boundary_ratio=0.33,
        seed=42,
        rollback_error_mode="random_only",
        label_mode=LabelMode.MULTI_LABEL,
        multilabel_error_metric="f1",
    )
    _, err_rand = auditor_rand.audit(candidates, round_idx=1)
    # random audited item is r0 only: {a,b} vs {a} -> f1 error = 1/3
    assert err_rand == pytest.approx(1.0 / 3.0)

    # Single-label default keeps exact mismatch
    auditor_single = InteractiveCallbackAuditor(
        callback=_cb,
        sample_size=3,
        boundary_ratio=0.33,
        seed=42,
        rollback_error_mode="random_only",
    )
    _, err_single = auditor_single.audit(candidates, round_idx=1)
    assert err_single == pytest.approx(1.0)

    with pytest.raises(ValueError, match="multilabel_error_metric"):
        InteractiveCallbackAuditor(callback=None, multilabel_error_metric="bad")  # type: ignore[arg-type]
