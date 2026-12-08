"""Ablation suite for Sproutly hyperparameters, anchoring, unknown handling, and LoRA."""

from __future__ import annotations

import copy
import gc
import warnings
from typing import Any, Mapping, Sequence

import pandas as pd
import torch

from Benchmark.baselines import (
    _build_seed_assignments,
    _clone_task_for_adapt,
    _collapse_cost_curve,
    _collect_classes,
    _compute_class_centroids,
    _run_bloom_with_trajectory,
    select_multilabel_from_scores,
)
from Sproutly.Core.schemas import (
    AdaptConfig,
    BloomConfig,
    LabelAssignment,
    LabelMode,
    SampleRecord,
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
    embeddings: torch.Tensor,
    sample_ids: Sequence[str],
    ground_truth: Mapping[str, Sequence[str]],
    seed_labels: Mapping[str, Sequence[str]],
    bloom_cfg: BloomConfig,
    label_mode: LabelMode,
    seed: int,
    k_seeds: int,
    anchor_seeds: bool = True,
    allow_unknown: bool = True,
    adapted: bool = False,
    guard_passed: bool = True,
    adapt_error: str | None = None,
) -> dict[str, Any]:
    """Run one Bloom configuration variant and summarize its metrics."""
    sample_id_list = list(sample_ids)
    emb_fp32 = l2_normalize_fp32(embeddings.detach().cpu())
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
    )

    engine = BloomEngine(config=cfg, label_mode=label_mode)
    assignments, _rounds, step_costs, step_accs = _run_bloom_with_trajectory(
        engine,
        embeddings=emb_fp32,
        sample_ids=sample_id_list,
        seed_labels=seed_labels,
        ground_truth=ground_truth,
        auditor=auditor,
        label_mode=label_mode,
    )

    if not allow_unknown:
        assignments = _force_assign_unknowns(
            assignments, emb_fp32, sample_id_list, seed_labels, classes, label_mode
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
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "micro_f1": float(metrics["micro_f1"]),
        "coverage": float(metrics["coverage"]),
        "auto_accuracy": float(metrics["auto_accuracy"]),
        "human_cost": int(human_cost),
        "cost_curve_auc": float(auc),
        "adapted": bool(adapted),
        "guard_passed": bool(guard_passed),
        "error": adapt_error,
    }


def _run_adapt_variant(
    *,
    factor: str,
    value: Any,
    task: Any | None,
    samples: Sequence[SampleRecord] | None,
    base_embeddings: torch.Tensor,
    sample_ids: Sequence[str],
    ground_truth: Mapping[str, Sequence[str]],
    seed_labels: Mapping[str, Sequence[str]],
    bloom_cfg: BloomConfig,
    adapt_cfg: AdaptConfig,
    label_mode: LabelMode,
    seed: int,
    k_seeds: int,
    synthetic_images: Mapping[str, torch.Tensor] | None = None,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Run one LoRA adaptation variant and evaluate the resulting Bloom loop."""
    eval_emb = l2_normalize_fp32(base_embeddings.detach().cpu())
    adapted = False
    guard_passed = not bool(adapt_cfg.enabled)
    adapt_error: str | None = None

    if (
        adapt_cfg.enabled
        and task is not None
        and samples is not None
        and hasattr(task, "adapt")
        and hasattr(task, "featurize")
    ):
        variant_task = _clone_task_for_adapt(task)
        cfg_copy = copy.deepcopy(adapt_cfg)
        cfg_copy.training.seed = int(seed)
        if smoke_test:
            cfg_copy.training.epochs = 1
            cfg_copy.training.batch_size = min(cfg_copy.training.batch_size, max(2, len(samples)))

        id_to_idx = {sid: i for i, sid in enumerate(sample_ids)}
        seed_indices: list[int] = []
        filtered_seed_labels: dict[str, list[str]] = {}
        for sid, lbls in seed_labels.items():
            if sid in id_to_idx and lbls:
                seed_indices.append(id_to_idx[sid])
                filtered_seed_labels[sid] = [str(x) for x in lbls if str(x)]

        adapt_kwargs: dict[str, Any] = {
            "samples": samples,
            "adapt_cfg": cfg_copy,
            "seed_indices": seed_indices if len(seed_indices) >= 2 else None,
            "seed_labels": filtered_seed_labels if len(seed_indices) >= 2 else None,
            "use_lora": True,
            "smoke_test": smoke_test,
        }
        if synthetic_images is not None:
            adapt_kwargs["synthetic_images"] = synthetic_images

        try:
            out = variant_task.adapt(**adapt_kwargs)
            adapted = bool(out.get("adapted", False))
            guard_metrics = out.get("guard")
            if guard_metrics is not None:
                guard_passed = bool(getattr(guard_metrics, "passed", False))
            else:
                guard_passed = bool(adapted)
            if adapted and not bool(out.get("rolled_back", False)):
                feat_kwargs: dict[str, Any] = {}
                if synthetic_images is not None:
                    feat_kwargs["synthetic_images"] = synthetic_images
                new_emb, _ = variant_task.featurize(samples, **feat_kwargs)
                eval_emb = l2_normalize_fp32(new_emb.detach().cpu())
        except (ImportError, FloatingPointError, RuntimeError) as exc:
            adapted = False
            guard_passed = False
            adapt_error = f"{type(exc).__name__}: {exc}"
            warnings.warn(
                f"Ablation variant '{factor}={value}' skipped LoRA due to error ({adapt_error}).",
                RuntimeWarning,
                stacklevel=2,
            )
        finally:
            del variant_task
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    elif adapt_cfg.enabled:
        guard_passed = False
        adapt_error = "Ablation adaptation skipped: task with adapt/featurize and samples are required."
        warnings.warn(adapt_error, RuntimeWarning, stacklevel=2)

    return _evaluate_bloom_variant(
        factor=factor,
        value=value,
        embeddings=eval_emb,
        sample_ids=sample_ids,
        ground_truth=ground_truth,
        seed_labels=seed_labels,
        bloom_cfg=bloom_cfg,
        label_mode=label_mode,
        seed=seed,
        k_seeds=k_seeds,
        anchor_seeds=True,
        allow_unknown=True,
        adapted=adapted,
        guard_passed=guard_passed,
        adapt_error=adapt_error,
    )


def run_ablation(
    *,
    embeddings: torch.Tensor,
    sample_ids: Sequence[str],
    ground_truth: Mapping[str, Sequence[str]],
    seed_labels: Mapping[str, Sequence[str]],
    task_name: str = "image_cls",
    label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
    bloom_cfg: BloomConfig | None = None,
    adapt_cfg: AdaptConfig | None = None,
    ablation_grid: Mapping[str, Sequence[Any]] | None = None,
    task: Any | None = None,
    samples: Sequence[SampleRecord] | None = None,
    synthetic_images: Mapping[str, torch.Tensor] | None = None,
    seed: int = 42,
    k_seeds: int = 3,
    smoke_test: bool = False,
) -> pd.DataFrame:
    """Sweep Bloom hyperparameters, anchoring, unknown policy, and LoRA options."""
    mode = label_mode if isinstance(label_mode, LabelMode) else LabelMode(str(label_mode))
    base_bloom = copy.deepcopy(bloom_cfg) if bloom_cfg is not None else BloomConfig()
    base_adapt = copy.deepcopy(adapt_cfg) if adapt_cfg is not None else AdaptConfig()

    default_grid: dict[str, list[Any]] = {
        "tau_sim": [0.65, 0.75, 0.85],
        "tau_margin": [0.04, 0.08, 0.12],
        "rho": [0.70, 0.80, 0.90],
        "max_prototypes_per_class": [1, 3, 5],
        "anchor_seeds": [True, False],
        "allow_unknown": [True, False],
        "lora_enabled": [False, True],
        "vision_objective": ["simmim", "mae"],
        "mask_schedule": ["curriculum", "fixed"],
        "lora_rank": [4, 8, 16],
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

    # 2. Structural choices: anchor_seeds and allow_unknown.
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

    # 3. LoRA adaptation sweeps (disabled vs enabled, SimMIM vs MAE, mask schedule, rank).
    if base_adapt.enabled:
        for val in grid.get("lora_enabled", []):
            cfg_a = copy.deepcopy(base_adapt)
            cfg_a.enabled = bool(val)
            records.append(
                _run_adapt_variant(
                    factor="lora_enabled",
                    value=bool(val),
                    task=task,
                    samples=samples,
                    base_embeddings=embeddings,
                    sample_ids=sample_ids,
                    ground_truth=ground_truth,
                    seed_labels=seed_labels,
                    bloom_cfg=base_bloom,
                    adapt_cfg=cfg_a,
                    label_mode=mode,
                    seed=seed,
                    k_seeds=k_seeds,
                    synthetic_images=synthetic_images,
                    smoke_test=smoke_test,
                )
            )

        if task_name == "image_cls":
            for val in grid.get("vision_objective", []):
                cfg_a = copy.deepcopy(base_adapt)
                cfg_a.enabled = True
                cfg_a.vision.objective = str(val)
                records.append(
                    _run_adapt_variant(
                        factor="vision_objective",
                        value=str(val),
                        task=task,
                        samples=samples,
                        base_embeddings=embeddings,
                        sample_ids=sample_ids,
                        ground_truth=ground_truth,
                        seed_labels=seed_labels,
                        bloom_cfg=base_bloom,
                        adapt_cfg=cfg_a,
                        label_mode=mode,
                        seed=seed,
                        k_seeds=k_seeds,
                        synthetic_images=synthetic_images,
                        smoke_test=smoke_test,
                    )
                )

            for val in grid.get("mask_schedule", []):
                cfg_a = copy.deepcopy(base_adapt)
                cfg_a.enabled = True
                if str(val) == "fixed":
                    cfg_a.vision.mask_ratio_start = 0.60
                    cfg_a.vision.mask_ratio_end = 0.60
                else:
                    cfg_a.vision.mask_ratio_start = 0.40
                    cfg_a.vision.mask_ratio_end = 0.75
                records.append(
                    _run_adapt_variant(
                        factor="mask_schedule",
                        value=str(val),
                        task=task,
                        samples=samples,
                        base_embeddings=embeddings,
                        sample_ids=sample_ids,
                        ground_truth=ground_truth,
                        seed_labels=seed_labels,
                        bloom_cfg=base_bloom,
                        adapt_cfg=cfg_a,
                        label_mode=mode,
                        seed=seed,
                        k_seeds=k_seeds,
                        synthetic_images=synthetic_images,
                        smoke_test=smoke_test,
                    )
                )

        for val in grid.get("lora_rank", []):
            cfg_a = copy.deepcopy(base_adapt)
            cfg_a.enabled = True
            cfg_a.lora.rank = int(val)
            cfg_a.lora.alpha = int(val) * 2
            records.append(
                _run_adapt_variant(
                    factor="lora_rank",
                    value=int(val),
                    task=task,
                    samples=samples,
                    base_embeddings=embeddings,
                    sample_ids=sample_ids,
                    ground_truth=ground_truth,
                    seed_labels=seed_labels,
                    bloom_cfg=base_bloom,
                    adapt_cfg=cfg_a,
                    label_mode=mode,
                    seed=seed,
                    k_seeds=k_seeds,
                    synthetic_images=synthetic_images,
                    smoke_test=smoke_test,
                )
            )

    return pd.DataFrame(records)
