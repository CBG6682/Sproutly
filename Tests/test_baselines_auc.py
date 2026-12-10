"""Unit tests for cost_curve_auc domain normalization and multi-label OracleAuditor wiring."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
import torch

from Benchmark.ablation import run_ablation
from Benchmark.baselines import BaselineRunner, _normalize_cost_curve_on_domain
from Sproutly.Core.schemas import BloomConfig, LabelMode
from Sproutly.Engine.evaluator import compute_cost_curve_auc
from Sproutly.Engine.oracle import OracleAuditor as RealOracleAuditor


def test_normalize_cost_curve_right_step_no_phantom_triangle() -> None:
    # B4 starts at cost=0 (domain_min=0), while a static baseline starts at seed_cost=10 with acc=0.80.
    norm_c, norm_a = _normalize_cost_curve_on_domain(
        costs=[10.0],
        accs=[0.80],
        domain_min=0.0,
        domain_max=20.0,
    )
    assert norm_c == [0.0, 10.0, 10.0, 20.0]
    assert norm_a == [0.0, 0.0, 0.80, 0.80]

    # Exact area: [0, 10] has 0.0 area, [10, 20] has 0.80 * (10/20) = 0.40 (no 0.20 phantom triangle).
    auc = compute_cost_curve_auc(norm_c, norm_a)
    assert auc == pytest.approx(0.40, rel=1e-6, abs=1e-6)


def test_normalize_cost_curve_same_domain_min_preserves_exact_accuracy() -> None:
    norm_c, norm_a = _normalize_cost_curve_on_domain(
        costs=[10.0],
        accs=[0.75],
        domain_min=10.0,
        domain_max=30.0,
    )
    assert norm_c == [10.0, 30.0]
    assert norm_a == [0.75, 0.75]
    assert compute_cost_curve_auc(norm_c, norm_a) == pytest.approx(0.75, rel=1e-6, abs=1e-6)


def test_baseline_runner_run_all_no_phantom_triangle_with_applicable_b4() -> None:
    torch.manual_seed(0)
    n_samples = 16
    emb = torch.randn(n_samples, 8, dtype=torch.float32)
    sample_ids = [f"s{i}" for i in range(n_samples)]
    classes = ["c0", "c1"]
    gt = {sid: [classes[i % 2]] for i, sid in enumerate(sample_ids)}
    seed_labels = {sample_ids[0]: ["c0"], sample_ids[1]: ["c1"], sample_ids[2]: ["c0"], sample_ids[3]: ["c1"]}
    zs_scores = torch.zeros((n_samples, 2), dtype=torch.float32)
    for i in range(n_samples):
        zs_scores[i, i % 2] = 2.0

    runner = BaselineRunner(
        label_mode=LabelMode.SINGLE_LABEL,
        bloom_cfg=BloomConfig(min_cluster_size=2, audit_sample_size=2, max_rounds=2),
    )
    results = runner.run_all(
        embeddings=emb,
        sample_ids=sample_ids,
        ground_truth=gt,
        seed_labels=seed_labels,
        baselines=["B1", "B4", "B7"],
        zero_shot_scores=zs_scores,
        zero_shot_classes=classes,
        seed=42,
    )
    by_method = {r["method"]: r for r in results}
    assert not by_method["B4"]["extra"].get("not_applicable", False)

    b1_acc = float(by_method["B1"]["metrics"]["accuracy"])
    b1_cost = float(by_method["B1"]["human_cost"])
    domain_max = max(float(r["human_cost"]) for r in results)
    # Without phantom triangle on [0, b1_cost], B1 AUC equals b1_acc * (domain_max - b1_cost) / domain_max.
    expected_b1_auc = b1_acc * ((domain_max - b1_cost) / domain_max) if domain_max > 0 else b1_acc
    assert by_method["B1"]["cost_curve_auc"] == pytest.approx(expected_b1_auc, rel=1e-6, abs=1e-6)


def test_baseline_runner_and_ablation_pass_multilabel_auditor_params() -> None:
    torch.manual_seed(1)
    n_samples = 12
    emb = torch.randn(n_samples, 8, dtype=torch.float32)
    sample_ids = [f"m{i}" for i in range(n_samples)]
    gt = {
        sid: (["a", "b"] if i % 2 == 0 else ["b", "c"])
        for i, sid in enumerate(sample_ids)
    }
    seed_labels = {
        sample_ids[0]: ["a", "b"],
        sample_ids[1]: ["b", "c"],
        sample_ids[2]: ["a", "b"],
        sample_ids[3]: ["b", "c"],
    }
    cfg = BloomConfig(
        min_cluster_size=2,
        audit_sample_size=2,
        max_rounds=2,
        multilabel_audit_metric="f1",
    )

    baseline_calls: list[dict[str, Any]] = []

    def _spy_baseline_auditor(*args: Any, **kwargs: Any) -> RealOracleAuditor:
        baseline_calls.append(dict(kwargs))
        return RealOracleAuditor(*args, **kwargs)

    runner = BaselineRunner(label_mode=LabelMode.MULTI_LABEL, bloom_cfg=cfg)
    with patch("Benchmark.baselines.OracleAuditor", side_effect=_spy_baseline_auditor):
        runner.run_baseline(
            "B7",
            embeddings=emb,
            sample_ids=sample_ids,
            ground_truth=gt,
            seed_labels=seed_labels,
            seed=42,
        )

    assert len(baseline_calls) == 1
    assert baseline_calls[0]["label_mode"] == LabelMode.MULTI_LABEL
    assert baseline_calls[0]["multilabel_error_metric"] == "f1"

    ablation_calls: list[dict[str, Any]] = []

    def _spy_ablation_auditor(*args: Any, **kwargs: Any) -> RealOracleAuditor:
        ablation_calls.append(dict(kwargs))
        return RealOracleAuditor(*args, **kwargs)

    with patch("Benchmark.ablation.OracleAuditor", side_effect=_spy_ablation_auditor):
        df = run_ablation(
            embeddings=emb,
            sample_ids=sample_ids,
            ground_truth=gt,
            seed_labels=seed_labels,
            label_mode=LabelMode.MULTI_LABEL,
            bloom_cfg=cfg,
            ablation_grid={"tau_sim": [0.65]},
            seed=42,
            k_seeds=2,
            smoke_test=True,
        )

    assert not df.empty
    assert len(ablation_calls) == 1
    assert ablation_calls[0]["label_mode"] == LabelMode.MULTI_LABEL
    assert ablation_calls[0]["multilabel_error_metric"] == "f1"
