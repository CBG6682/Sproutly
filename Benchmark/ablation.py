"""Ablation suite for Sproutly hyperparameters, anchoring, unknown handling, and ensemble."""

from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

import pandas as pd
import torch

from Benchmark.baselines import (
    _build_seed_assignments,
    _collapse_cost_curve,
    _collect_classes,
    _compute_class_centroids,
    _run_bloom_with_trajectory,
    select_multilabel_from_scores,
)
from Sproutly.Core.schemas import (
    BloomConfig,
    LabelAssignment,
    LabelMode,
)
from Sproutly.Engine.bloom_loop import BloomEngine
from Sproutly.Engine.evaluator import compute_cost_curve_auc, evaluate_predictions
from Sproutly.Engine.oracle import OracleAuditor
from Sproutly.Modules.bloom_ops import cosine_prototype_scores, l2_normalize_fp32


def _force_assign_unknowns(
    assignments: dict[str, LabelAssignment],
    embeddings: torch.Tensor,
    sample_ids: Sequence[str],
    seed_labels: Mapping[str, Sequence[str]],
    classes: Sequence[str],
    label_mode: LabelMode,
) -> dict[str, LabelAssignment]:
    """Assign nearest seed centroid to any remaining unknown/review_queue sample."""
    if not classes:
        return assignments

    updated = dict(assignments)
    emb_fp32 = l2_normalize_fp32(embeddings.detach().cpu())
    centroids = _compute_class_centroids(emb_fp32, sample_ids, seed_labels, classes)
    scores = cosine_prototype_scores(emb_fp32, centroids)

    for i, sid in enumerate(sample_ids):
        cur = updated.get(sid)
        if cur is not None and cur.status in ("seed", "auto", "reviewed") and cur.labels:
            continue
        row = scores[i]
        best_idx = int(row.argmax().item())
        if label_mode == LabelMode.SINGLE_LABEL:
            lbls = [classes[best_idx]]
            conf = max(0.0, min(1.0, float(row[best_idx].item())))
        else:
            lbls, conf = select_multilabel_from_scores(row, classes)
        updated[sid] = LabelAssignment(
            sample_id=sid,
            labels=lbls,
            source="ablation_forced_nearest",
            round_idx=cur.round_idx if cur is not None else 1,
            confidence=conf,
            status="auto",
        )
    return updated


def _evaluate_bloom_variant(
    *,
    factor: str,
    value: Any,
    embeddings: torch.Tensor | Sequence[torch.Tensor],
    sample_ids: Sequence[str],
    ground_truth: Mapping[str, Sequence[str]],
    seed_labels: Mapping[str, Sequence[str]],
    bloom_cfg: BloomConfig,
    label_mode: LabelMode,
    seed: int,
    k_seeds: int,
    anchor_seeds: bool = True,
    allow_unknown: bool = True,
    zero_shot_scores: torch.Tensor | None = None,
    zero_shot_classes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run one Bloom configuration variant and summarize its metrics."""
    sample_id_list = list(sample_ids)
    if isinstance(embeddings, torch.Tensor):
        emb_input: torch.Tensor | Sequence[torch.Tensor] = l2_normalize_fp32(embeddings.detach().cpu())
        primary_emb = emb_input
        n_backbones = 1
    else:
        norm_list = [l2_normalize_fp32(e.detach().cpu()) for e in embeddings]
        emb_input = norm_list
        primary_emb = norm_list[0]
        n_backbones = len(norm_list)
    classes = _collect_classes(seed_labels, ground_truth)

    cfg = copy.deepcopy(bloom_cfg)
    cfg.seed = int(seed)
    cfg.anchor_seeds = bool(anchor_seeds)
    auditor = OracleAuditor(
        ground_truth=ground_truth,
        sample_size=cfg.audit_sample_size,
        boundary_ratio=cfg.audit_boundary_ratio,
        seed=seed,
        rollback_error_mode=cfg.audit_error_mode,
        label_mode=label_mode,
        multilabel_error_metric=cfg.multilabel_audit_metric,
    )

    engine = BloomEngine(config=cfg, label_mode=label_mode)
    assignments, _rounds, step_costs, step_accs = _run_bloom_with_trajectory(
        engine,
        embeddings=emb_input,
        sample_ids=sample_id_list,
        seed_labels=seed_labels,
        ground_truth=ground_truth,
        auditor=auditor,
        label_mode=label_mode,
        zero_shot_scores=zero_shot_scores,
        zero_shot_classes=zero_shot_classes,
    )

    if not allow_unknown:
        assignments = _force_assign_unknowns(
            assignments, primary_emb, sample_id_list, seed_labels, classes, label_mode
        )

    metrics = evaluate_predictions(assignments, ground_truth, label_mode)
    seed_acc = float(
        evaluate_predictions(
            _build_seed_assignments(sample_id_list, seed_labels),
            ground_truth,
            label_mode,
        )["accuracy"]
    )
    human_cost = len(seed_labels) + int(auditor.total_human_queries)
    curve_costs = [len(seed_labels)] + list(step_costs) + [human_cost]
    curve_accs = [seed_acc] + list(step_accs) + [float(metrics["accuracy"])]
    collapsed_costs, collapsed_accs = _collapse_cost_curve(curve_costs, curve_accs)
    auc = compute_cost_curve_auc(collapsed_costs, collapsed_accs)

    return {
        "factor": factor,
        "value": str(value),
        "seed": int(seed),
        "k_seeds": int(k_seeds),
        "n_backbones": int(n_backbones),
        "ensemble_mode": str(cfg.ensemble_mode),
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "micro_f1": float(metrics["micro_f1"]),
        "coverage": float(metrics["coverage"]),
        "auto_accuracy": float(metrics["auto_accuracy"]),
        "selective_risk": float(metrics["selective_risk"]),
        "effective_auto_yield": float(metrics["effective_auto_yield"]),
        "human_cost": int(human_cost),
        "cost_curve_auc": float(auc),
    }


def run_ablation(
    *,
    embeddings: torch.Tensor,
    sample_ids: Sequence[str],
    ground_truth: Mapping[str, Sequence[str]],
    seed_labels: Mapping[str, Sequence[str]],
    task_name: str = "image_cls",
    label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
    bloom_cfg: BloomConfig | None = None,
    ablation_grid: Mapping[str, Sequence[Any]] | None = None,
    ensemble_embeddings: Sequence[torch.Tensor] | None = None,
    zero_shot_scores: torch.Tensor | None = None,
    zero_shot_classes: Sequence[str] | None = None,
    seed: int = 42,
    k_seeds: int = 3,
    smoke_test: bool = False,
) -> pd.DataFrame:
    """Sweep Bloom hyperparameters, anchoring, unknown policy, B7 optimizations, and ensemble."""
    _ = task_name
    mode = label_mode if isinstance(label_mode, LabelMode) else LabelMode(str(label_mode))
    base_bloom = copy.deepcopy(bloom_cfg) if bloom_cfg is not None else BloomConfig()

    default_grid: dict[str, list[Any]] = {
        "tau_sim": [0.65, 0.75, 0.85],
        "tau_margin": [0.04, 0.08, 0.12],
        "rho": [0.70, 0.80, 0.90],
        "max_prototypes_per_class": [1, 3, 5],
        "anchor_seeds": [True, False],
        "allow_unknown": [True, False],
        "ensemble_mode": ["softmax", "vote", "concat"],
        "ensemble_temperature": [0.10, 0.25, 0.40],
        "adaptive_ensemble_weights": [False, True],
        "zero_shot_prior_weight": [0.0, 0.35],
        "rollback_mode": ["round", "cluster_soft"],
        "adaptive_cluster_size": [False, True],
        "probe_weight_max": [0.30, 0.50, 0.65],
    }
    grid = {k: list(v) for k, v in (ablation_grid or default_grid).items()}
    if smoke_test:
        # Keep at most 2 values per factor so smoke tests verify all branches quickly on CPU.
        for key, vals in grid.items():
            if len(vals) > 2:
                grid[key] = [vals[0], vals[-1]]

    records: list[dict[str, Any]] = []

    # 1. Bloom threshold & prototype-budget sweeps.
    for val in grid.get("tau_sim", []):
        cfg = copy.deepcopy(base_bloom)
        cfg.tau_sim = float(val)
        cfg.tau_min = min(cfg.tau_min, cfg.tau_sim)
        cfg.tau_max = max(cfg.tau_max, cfg.tau_sim)
        cfg.auto_calibrate_tau = False
        records.append(
            _evaluate_bloom_variant(
                factor="tau_sim",
                value=val,
                embeddings=embeddings,
                sample_ids=sample_ids,
                ground_truth=ground_truth,
                seed_labels=seed_labels,
                bloom_cfg=cfg,
                label_mode=mode,
                seed=seed,
                k_seeds=k_seeds,
            )
        )

    for val in grid.get("tau_margin", []):
        cfg = copy.deepcopy(base_bloom)
        cfg.tau_margin = float(val)
        cfg.auto_calibrate_tau = False
        records.append(
            _evaluate_bloom_variant(
                factor="tau_margin",
                value=val,
                embeddings=embeddings,
                sample_ids=sample_ids,
                ground_truth=ground_truth,
                seed_labels=seed_labels,
                bloom_cfg=cfg,
                label_mode=mode,
                seed=seed,
                k_seeds=k_seeds,
            )
        )

    for val in grid.get("rho", []):
        cfg = copy.deepcopy(base_bloom)
        cfg.rho = float(val)
        records.append(
            _evaluate_bloom_variant(
                factor="rho",
                value=val,
                embeddings=embeddings,
                sample_ids=sample_ids,
                ground_truth=ground_truth,
                seed_labels=seed_labels,
                bloom_cfg=cfg,
                label_mode=mode,
                seed=seed,
                k_seeds=k_seeds,
            )
        )

    for val in grid.get("max_prototypes_per_class", []):
        cfg = copy.deepcopy(base_bloom)
        cfg.max_prototypes_per_class = int(val)
        records.append(
            _evaluate_bloom_variant(
                factor="max_prototypes_per_class",
                value=val,
                embeddings=embeddings,
                sample_ids=sample_ids,
                ground_truth=ground_truth,
                seed_labels=seed_labels,
                bloom_cfg=cfg,
                label_mode=mode,
                seed=seed,
                k_seeds=k_seeds,
            )
        )

    # 2. Structural & B7 optimization sweeps.
    for val in grid.get("anchor_seeds", []):
        records.append(
            _evaluate_bloom_variant(
                factor="anchor_seeds",
                value=bool(val),
                embeddings=embeddings,
                sample_ids=sample_ids,
                ground_truth=ground_truth,
                seed_labels=seed_labels,
                bloom_cfg=base_bloom,
                label_mode=mode,
                seed=seed,
                k_seeds=k_seeds,
                anchor_seeds=bool(val),
            )
        )

    for val in grid.get("allow_unknown", []):
        records.append(
            _evaluate_bloom_variant(
                factor="allow_unknown",
                value=bool(val),
                embeddings=embeddings,
                sample_ids=sample_ids,
                ground_truth=ground_truth,
                seed_labels=seed_labels,
                bloom_cfg=base_bloom,
                label_mode=mode,
                seed=seed,
                k_seeds=k_seeds,
                allow_unknown=bool(val),
            )
        )

    for val in grid.get("rollback_mode", []):
        cfg = copy.deepcopy(base_bloom)
        cfg.rollback_mode = str(val)  # type: ignore[assignment]
        records.append(
            _evaluate_bloom_variant(
                factor="rollback_mode",
                value=str(val),
                embeddings=embeddings,
                sample_ids=sample_ids,
                ground_truth=ground_truth,
                seed_labels=seed_labels,
                bloom_cfg=cfg,
                label_mode=mode,
                seed=seed,
                k_seeds=k_seeds,
            )
        )

    for val in grid.get("adaptive_cluster_size", []):
        cfg = copy.deepcopy(base_bloom)
        cfg.adaptive_cluster_size = bool(val)
        records.append(
            _evaluate_bloom_variant(
                factor="adaptive_cluster_size",
                value=bool(val),
                embeddings=embeddings,
                sample_ids=sample_ids,
                ground_truth=ground_truth,
                seed_labels=seed_labels,
                bloom_cfg=cfg,
                label_mode=mode,
                seed=seed,
                k_seeds=k_seeds,
            )
        )

    for val in grid.get("probe_weight_max", []):
        cfg = copy.deepcopy(base_bloom)
        cfg.probe_weight_max = max(cfg.probe_weight, float(val))
        records.append(
            _evaluate_bloom_variant(
                factor="probe_weight_max",
                value=float(val),
                embeddings=embeddings,
                sample_ids=sample_ids,
                ground_truth=ground_truth,
                seed_labels=seed_labels,
                bloom_cfg=cfg,
                label_mode=mode,
                seed=seed,
                k_seeds=k_seeds,
            )
        )

    # 3. Multi-backbone ensemble sweeps (if >= 2 backbone embeddings are available, else single fallback).
    ens_input: torch.Tensor | Sequence[torch.Tensor] = (
        list(ensemble_embeddings)
        if ensemble_embeddings is not None and len(ensemble_embeddings) >= 2
        else embeddings
    )
    for val in grid.get("ensemble_mode", []):
        cfg = copy.deepcopy(base_bloom)
        cfg.ensemble_mode = str(val)  # type: ignore[assignment]
        records.append(
            _evaluate_bloom_variant(
                factor="ensemble_mode",
                value=str(val),
                embeddings=ens_input,
                sample_ids=sample_ids,
                ground_truth=ground_truth,
                seed_labels=seed_labels,
                bloom_cfg=cfg,
                label_mode=mode,
                seed=seed,
                k_seeds=k_seeds,
                zero_shot_scores=zero_shot_scores,
                zero_shot_classes=zero_shot_classes,
            )
        )

    for val in grid.get("ensemble_temperature", []):
        cfg = copy.deepcopy(base_bloom)
        cfg.ensemble_temperature = float(val)
        records.append(
            _evaluate_bloom_variant(
                factor="ensemble_temperature",
                value=float(val),
                embeddings=ens_input,
                sample_ids=sample_ids,
                ground_truth=ground_truth,
                seed_labels=seed_labels,
                bloom_cfg=cfg,
                label_mode=mode,
                seed=seed,
                k_seeds=k_seeds,
                zero_shot_scores=zero_shot_scores,
                zero_shot_classes=zero_shot_classes,
            )
        )

    for val in grid.get("adaptive_ensemble_weights", []):
        cfg = copy.deepcopy(base_bloom)
        cfg.adaptive_ensemble_weights = bool(val)
        records.append(
            _evaluate_bloom_variant(
                factor="adaptive_ensemble_weights",
                value=bool(val),
                embeddings=ens_input,
                sample_ids=sample_ids,
                ground_truth=ground_truth,
                seed_labels=seed_labels,
                bloom_cfg=cfg,
                label_mode=mode,
                seed=seed,
                k_seeds=k_seeds,
                zero_shot_scores=zero_shot_scores,
                zero_shot_classes=zero_shot_classes,
            )
        )

    for val in grid.get("zero_shot_prior_weight", []):
        cfg = copy.deepcopy(base_bloom)
        cfg.zero_shot_prior_weight = float(val)
        records.append(
            _evaluate_bloom_variant(
                factor="zero_shot_prior_weight",
                value=float(val),
                embeddings=ens_input,
                sample_ids=sample_ids,
                ground_truth=ground_truth,
                seed_labels=seed_labels,
                bloom_cfg=cfg,
                label_mode=mode,
                seed=seed,
                k_seeds=k_seeds,
                zero_shot_scores=zero_shot_scores,
                zero_shot_classes=zero_shot_classes,
            )
        )

    return pd.DataFrame(records)
