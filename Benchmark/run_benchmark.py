"""Benchmark runner CLI: B0-B8 evaluation, step latency/VRAM, ablation, and plots."""

from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import contextlib
import copy
import csv
import gc
import json
import re
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

# Ensure project root is importable when invoked as `python Benchmark/run_benchmark.py`.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import torch
import torch.nn as nn

from Benchmark.ablation import run_ablation
from Benchmark.baselines import (
    SUPPORTED_BASELINES,
    BaselineRunner,
    _normalize_cost_curve_on_domain,
    sample_k_seeds,
)
from Sproutly.Core.hardware import HardwareProfile, detect_hardware, resolve_amp_dtype
from Sproutly.Core.schemas import BloomConfig, LabelMode, SampleRecord
from Sproutly.Data.importers import (
    _select_sample_indices,
    default_hf_cache_dir,
    import_hf_dataset,
    import_image_folder,
    import_tabular,
)
from Sproutly.Engine.bloom_loop import SecondaryLinearProbe
from Sproutly.Engine.evaluator import compute_cost_curve_auc
from Sproutly.Models.text_backbone import TfidfSvdTextBackbone, TinySyntheticTextEncoder
from Sproutly.Models.vision_backbone import TinySyntheticViT
from Sproutly.Tasks.image_cls import ImageClassificationTask
from Sproutly.Tasks.text_cls import TextClassificationTask
from Sproutly.Utils.hf_hub import HFHubManager
from Sproutly.Utils.repro import load_yaml_config, seed_everything
from Sproutly.Utils.secrets import get_hf_token
from Sproutly.Utils.visualize import plot_ablation_summary, plot_benchmark_comparison
from Sproutly.cli import build_synthetic_smoke_dataset

_DEFAULT_BENCHMARK_DATASETS: dict[str, list[str]] = {
    "vision": ["cifar10", "eurosat", "dtd"],
    "text": ["ag_news", "sst2", "banking77"],
}

_DEFAULT_REAL_BACKBONES: dict[str, str] = {
    "image_cls": "vit_small_patch14_dinov2.lvd142m",
    "text_cls": "sentence-transformers/all-MiniLM-L6-v2",
}

_DEFAULT_ENSEMBLE_BACKBONES: dict[str, list[str]] = {
    "image_cls": [
        "vit_small_patch14_dinov2.lvd142m",
        "openai/clip-vit-base-patch16",
    ],
    "text_cls": [
        "sentence-transformers/all-MiniLM-L6-v2",
        "intfloat/multilingual-e5-small",
    ],
}

REAL_DATASET_SPECS: dict[str, dict[str, Any]] = {
    "cifar10": {
        "hf_name": "uoft-cs/cifar10",
        "fallback_hf_names": ["cifar10"],
        "modality": "image",
        "task_name": "image_cls",
        "split": "test",
        "image_col": "img",
        "label_col": "label",
    },
    "eurosat": {
        "hf_name": "blanchon/EuroSAT_RGB",
        "fallback_hf_names": ["timm/eurosat-rgb", "tanganke/eurosat"],
        "modality": "image",
        "task_name": "image_cls",
        "split": "test",
        "image_col": "image",
        "label_col": "label",
    },
    "dtd": {
        "hf_name": "tanganke/dtd",
        "fallback_hf_names": ["cansa/Describable-Textures-Dataset-DTD"],
        "modality": "image",
        "task_name": "image_cls",
        "split": "test",
        "image_col": "image",
        "label_col": "label",
    },
    "ag_news": {
        "hf_name": "fancyzhx/ag_news",
        "fallback_hf_names": ["ag_news"],
        "modality": "text",
        "task_name": "text_cls",
        "split": "test",
        "text_col": "text",
        "label_col": "label",
    },
    "sst2": {
        "hf_name": "stanfordnlp/sst2",
        "fallback_hf_names": [],
        "modality": "text",
        "task_name": "text_cls",
        "split": "validation",
        "text_col": "sentence",
        "label_col": "label",
    },
    "banking77": {
        "hf_name": "PolyAI/banking77",
        "fallback_hf_names": ["mteb/banking77"],
        "modality": "text",
        "task_name": "text_cls",
        "split": "test",
        "text_col": "text",
        "label_col": "label",
        "candidate_label_cols": {"mteb/banking77": "label_text"},
    },
    "amazon_planet": {
        "hf_name": "timm/amazon-from-space",
        "fallback_hf_names": [],
        "subset": "default",
        "data_files": {"validation": "data/validation-*.parquet"},
        "modality": "image",
        "task_name": "image_cls",
        "label_mode": "multi_label",
        "split": "validation",
        "image_col": "image",
        "label_col": "labels",
    },
    "go_emotions": {
        "hf_name": "google-research-datasets/go_emotions",
        "fallback_hf_names": [],
        "subset": "simplified",
        "modality": "text",
        "task_name": "text_cls",
        "label_mode": "multi_label",
        "split": "test",
        "text_col": "text",
        "label_col": "labels",
    },
}


def _load_optional_yaml(
    path: str | Path | None,
    *,
    required: bool = False,
) -> dict[str, Any]:
    if path is None:
        return {}
    p = Path(path)
    if not p.exists():
        if required:
            raise FileNotFoundError(f"Configuration file not found: {p}")
        return {}
    if required:
        return load_yaml_config(p)
    try:
        return load_yaml_config(p)
    except Exception as exc:
        warnings.warn(
            f"Failed to parse optional config '{p}': {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return {}


def _is_text_sequence(inputs: Any) -> bool:
    return (
        isinstance(inputs, Sequence)
        and not isinstance(inputs, (str, bytes, bytearray))
        and len(inputs) > 0
        and all(isinstance(item, str) for item in inputs)
    )


def _move_inputs_to_device(
    inputs: torch.Tensor | Mapping[str, Any] | Sequence[Any],
    device: torch.device,
) -> Any:
    if _is_text_sequence(inputs):
        return list(inputs)
    if isinstance(inputs, torch.Tensor):
        return inputs.to(device)
    if isinstance(inputs, Mapping):
        return {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in inputs.items()
        }
    return tuple(v.to(device) if isinstance(v, torch.Tensor) else v for v in inputs)


def _infer_batch_size(inputs: torch.Tensor | Mapping[str, Any] | Sequence[Any]) -> int:
    if _is_text_sequence(inputs):
        return len(inputs)
    if isinstance(inputs, torch.Tensor):
        return int(inputs.shape[0])
    if isinstance(inputs, Mapping):
        for val in inputs.values():
            if isinstance(val, torch.Tensor) and val.ndim >= 1:
                return int(val.shape[0])
    if isinstance(inputs, Sequence) and inputs:
        first = inputs[0]
        if isinstance(first, torch.Tensor) and first.ndim >= 1:
            return int(first.shape[0])
    return 1


def _forward_model(
    model: nn.Module,
    inputs: torch.Tensor | Mapping[str, Any] | Sequence[Any],
) -> Any:
    if _is_text_sequence(inputs):
        return model(list(inputs))
    if isinstance(inputs, torch.Tensor):
        return model(inputs)
    if isinstance(inputs, Mapping):
        return model(**inputs)
    return model(*inputs)


def _extract_loss(output: Any, loss_fn: Callable[[Any], torch.Tensor] | None) -> torch.Tensor:
    if loss_fn is not None:
        return loss_fn(output)
    if isinstance(output, Mapping) and "loss" in output:
        return output["loss"]
    if isinstance(output, torch.Tensor):
        return output.float().pow(2).mean()
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0].float().pow(2).mean()
    raise TypeError("Cannot derive scalar loss from model output; provide loss_fn.")


def _sync_cuda(is_cuda: bool) -> None:
    if is_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()


def measure_step_latency_and_vram(
    model: nn.Module,
    inputs: torch.Tensor | Mapping[str, Any] | Sequence[Any],
    *,
    loss_fn: Callable[[Any], torch.Tensor] | None = None,
    device: str | torch.device = "cpu",
    amp_dtype: str = "auto",
    warmup_steps: int = 5,
    num_iters: int = 20,
    batch_size: int | None = None,
) -> dict[str, float]:
    """Measure Training step and Inference latency, throughput, and peak VRAM.

    Follows strict GPU timing protocol: warmup, CUDA synchronize before/after timing,
    and reset_peak_memory_stats() before measuring peak memory. Returns 0.0 VRAM on CPU.
    """
    dev = torch.device(device)
    is_cuda = dev.type == "cuda" and torch.cuda.is_available()
    if dev.type == "cuda" and not is_cuda:
        dev = torch.device("cpu")

    model = model.to(dev)
    dev_inputs = _move_inputs_to_device(inputs, dev)
    if (
        _is_text_sequence(dev_inputs)
        and hasattr(model, "fit")
        and not getattr(model, "_is_fitted", True)
    ):
        model.fit(list(dev_inputs))
    resolved_batch = int(batch_size) if batch_size is not None else _infer_batch_size(dev_inputs)
    resolved_batch = max(1, resolved_batch)

    amp_torch_dtype = resolve_amp_dtype(amp_dtype, dev.type)
    use_amp = is_cuda and amp_torch_dtype is not None
    scaler = (
        torch.amp.GradScaler("cuda", enabled=True)
        if is_cuda and amp_torch_dtype == torch.float16
        else None
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-4) if trainable_params else None

    def _autocast_ctx() -> Any:
        if use_amp:
            return torch.amp.autocast(device_type="cuda", dtype=amp_torch_dtype)
        return contextlib.nullcontext()

    # 1. Measure Training step (forward + backward + optimizer step).
    model.train()
    for _ in range(max(1, int(warmup_steps))):
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        with _autocast_ctx():
            out = _forward_model(model, dev_inputs)
            loss = _extract_loss(out, loss_fn)
        if trainable_params and loss.requires_grad:
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if optimizer is not None:
                    optimizer.step()

    if is_cuda:
        _sync_cuda(True)
        torch.cuda.reset_peak_memory_stats(dev)

    _sync_cuda(is_cuda)
    t0 = time.perf_counter()
    iters = max(1, int(num_iters))
    for _ in range(iters):
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        with _autocast_ctx():
            out = _forward_model(model, dev_inputs)
            loss = _extract_loss(out, loss_fn)
        if trainable_params and loss.requires_grad:
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if optimizer is not None:
                    optimizer.step()
    _sync_cuda(is_cuda)
    train_elapsed_s = max(time.perf_counter() - t0, 1e-9)
    train_peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 2) if is_cuda else 0.0
    )

    # 2. Measure Inference (eval + inference_mode).
    model.eval()
    with torch.inference_mode():
        for _ in range(max(1, int(warmup_steps))):
            with _autocast_ctx():
                _ = _forward_model(model, dev_inputs)

    if is_cuda:
        _sync_cuda(True)
        torch.cuda.reset_peak_memory_stats(dev)

    _sync_cuda(is_cuda)
    t1 = time.perf_counter()
    with torch.inference_mode():
        for _ in range(iters):
            with _autocast_ctx():
                _ = _forward_model(model, dev_inputs)
    _sync_cuda(is_cuda)
    infer_elapsed_s = max(time.perf_counter() - t1, 1e-9)
    infer_peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 2) if is_cuda else 0.0
    )

    train_ms = (train_elapsed_s * 1000.0) / iters
    infer_ms = (infer_elapsed_s * 1000.0) / iters
    train_tps = (resolved_batch * iters) / train_elapsed_s
    infer_tps = (resolved_batch * iters) / infer_elapsed_s

    return {
        "train_latency_ms": float(train_ms),
        "train_throughput_samples_per_sec": float(train_tps),
        "train_peak_vram_mb": float(train_peak_vram_mb),
        "infer_latency_ms": float(infer_ms),
        "infer_throughput_samples_per_sec": float(infer_tps),
        "infer_peak_vram_mb": float(infer_peak_vram_mb),
        "latency_ms": float(infer_ms),
        "throughput_samples_per_sec": float(infer_tps),
        "peak_vram_mb": float(max(train_peak_vram_mb, infer_peak_vram_mb)),
    }


def _aggregate_summary(raw_df: pd.DataFrame) -> pd.DataFrame:
    if raw_df.empty:
        return pd.DataFrame()
    metric_cols = [
        "accuracy",
        "macro_f1",
        "micro_f1",
        "coverage",
        "auto_accuracy",
        "selective_risk",
        "effective_auto_yield",
        "human_cost",
        "cost_curve_auc",
        "latency_ms",
        "throughput_samples_per_sec",
        "peak_vram_mb",
    ]
    available = [c for c in metric_cols if c in raw_df.columns]
    group_cols = ["dataset", "method", "k_seeds"] if "dataset" in raw_df.columns else ["method", "k_seeds"]
    grouped = raw_df.groupby(group_cols, sort=False)[available].agg(["mean", "std"])
    flat_rows: list[dict[str, Any]] = []
    for keys, row in grouped.iterrows():
        if len(group_cols) == 3:
            ds_name, method, k_seeds = keys
            entry: dict[str, Any] = {"dataset": ds_name, "method": method, "k_seeds": int(k_seeds)}
        else:
            method, k_seeds = keys
            entry = {"method": method, "k_seeds": int(k_seeds)}
        for col in available:
            mean_val = float(row[(col, "mean")])
            std_val = float(row[(col, "std")]) if pd.notna(row[(col, "std")]) else 0.0
            entry[f"{col}_mean"] = mean_val
            entry[f"{col}_std"] = std_val
            entry[f"{col}_mean_std"] = f"{mean_val:.4f} ± {std_val:.4f}"
        flat_rows.append(entry)
    summary_df = pd.DataFrame(flat_rows)
    if summary_df.empty:
        return summary_df

    # Compute cross-k budget_curve_auc per (dataset, method) on each dataset's shared cost domain.
    if "human_cost_mean" in summary_df.columns and "accuracy_mean" in summary_df.columns:
        has_dataset = "dataset" in summary_df.columns
        partitions = (
            list(summary_df.groupby("dataset", sort=False))
            if has_dataset
            else [(None, summary_df)]
        )
        auc_map: dict[tuple[str | None, str], float] = {}
        for ds_name, ds_df in partitions:
            ds_key = str(ds_name) if has_dataset else None
            domain_min = float(ds_df["human_cost_mean"].min())
            domain_max = float(ds_df["human_cost_mean"].max())
            for method, m_df in ds_df.groupby("method", sort=False):
                norm_c, norm_a = _normalize_cost_curve_on_domain(
                    m_df["human_cost_mean"].tolist(),
                    m_df["accuracy_mean"].tolist(),
                    domain_min,
                    domain_max,
                )
                auc_map[(ds_key, str(method))] = float(compute_cost_curve_auc(norm_c, norm_a))
        summary_df["budget_curve_auc"] = [
            auc_map[(str(r["dataset"]) if has_dataset else None, str(r["method"]))]
            for _, r in summary_df.iterrows()
        ]
    return summary_df


def _load_benchmark_datasets(cfg_dict: Mapping[str, Any]) -> dict[str, list[str]]:
    """Resolve configured vision/text/multilabel dataset lists from benchmark.yaml with defaults."""
    raw_ds = cfg_dict.get("datasets")
    if isinstance(raw_ds, Mapping):
        vision_ds = [str(d) for d in raw_ds.get("vision", _DEFAULT_BENCHMARK_DATASETS["vision"])]
        text_ds = [str(d) for d in raw_ds.get("text", _DEFAULT_BENCHMARK_DATASETS["text"])]
    else:
        vision_ds = list(_DEFAULT_BENCHMARK_DATASETS["vision"])
        text_ds = list(_DEFAULT_BENCHMARK_DATASETS["text"])
    raw_ml = cfg_dict.get("multilabel_datasets")
    ml_ds = (
        [str(d) for d in raw_ml]
        if isinstance(raw_ml, Sequence) and not isinstance(raw_ml, (str, bytes))
        else []
    )
    return {"vision": vision_ds, "text": text_ds, "multilabel": ml_ds}


def _infer_dataset_label_mode(
    dataset_name: str,
    label_mode: LabelMode | str | None = None,
) -> LabelMode:
    """Resolve LabelMode from explicit override or dataset spec (defaulting to single_label)."""
    if label_mode is not None:
        return label_mode if isinstance(label_mode, LabelMode) else LabelMode(str(label_mode))
    spec = REAL_DATASET_SPECS.get(dataset_name.strip().lower(), {})
    spec_mode = spec.get("label_mode", LabelMode.SINGLE_LABEL.value)
    return LabelMode(str(spec_mode))


def _resolve_target_datasets(
    *,
    task_name: str,
    dataset: str | None,
    dataset_subset: Sequence[str] | str | None,
    configured_datasets: Mapping[str, list[str]],
) -> list[str]:
    """Resolve target dataset list from --dataset, --dataset-subset, and benchmark.yaml."""
    task_datasets = list(configured_datasets["vision" if task_name == "image_cls" else "text"])
    ml_all = list(configured_datasets.get("multilabel", []))
    task_ml = [
        d
        for d in ml_all
        if REAL_DATASET_SPECS.get(d.lower(), {}).get("task_name", task_name) == task_name
    ]

    subset_items: list[str] | None = None
    if isinstance(dataset_subset, str):
        parsed = [s.strip() for s in dataset_subset.split(",") if s.strip()]
        subset_items = parsed or None
    elif isinstance(dataset_subset, Sequence):
        parsed = [str(s).strip() for s in dataset_subset if str(s).strip()]
        subset_items = parsed or None

    if dataset is None:
        if subset_items is None:
            return [task_datasets[0]]
        base_pool = task_datasets + [d for d in task_ml if d not in task_datasets]
    elif dataset.strip().lower() == "all":
        base_pool = task_datasets
    elif dataset.strip().lower() in {"multilabel", "multilabel_datasets"}:
        base_pool = task_ml
    else:
        base_pool = [dataset]

    if subset_items is None:
        return base_pool

    lowered = [s.lower() for s in subset_items]
    if lowered in (["multilabel"], ["multilabel_datasets"]):
        if not task_ml:
            raise ValueError(f"No multilabel_datasets configured for task '{task_name}'.")
        return task_ml
    if lowered in (["datasets"], ["single_label"]):
        return task_datasets

    candidate_pool = (
        task_datasets + [d for d in task_ml if d not in task_datasets]
        if (dataset is None or dataset.strip().lower() == "all")
        else base_pool
    )
    pool_by_lower = {d.lower(): d for d in candidate_pool}
    selected: list[str] = []
    for item in subset_items:
        key = item.lower()
        if key in pool_by_lower:
            selected.append(pool_by_lower[key])
        elif dataset is None and (key in REAL_DATASET_SPECS or Path(item).exists()):
            selected.append(item)
    if not selected:
        raise ValueError(
            f"No datasets matched --dataset-subset={subset_items} for task '{task_name}' "
            f"(available: {candidate_pool})."
        )
    return selected


def _resolve_default_backbone(
    task_name: str,
    *,
    is_synthetic: bool,
    models_cfg: Mapping[str, Any],
) -> str:
    """Resolve default synthetic or pretrained backbone name from Configs/models.yaml."""
    if is_synthetic:
        return "TinySyntheticViT" if task_name == "image_cls" else "TinySyntheticTextEncoder"
    section = "vision" if task_name == "image_cls" else "text"
    tier = "small" if task_name == "image_cls" else "tiny"
    sec_map = models_cfg.get(section)
    if isinstance(sec_map, Mapping):
        entries = sec_map.get(tier) or sec_map.get("tiny")
        if isinstance(entries, Sequence) and entries:
            first = entries[0]
            if isinstance(first, Mapping) and first.get("name"):
                return str(first["name"])
    return _DEFAULT_REAL_BACKBONES[task_name]


def _resolve_ensemble_backbones(
    task_name: str,
    *,
    is_synthetic: bool,
    models_cfg: Mapping[str, Any],
    primary_backbone: str,
    override: Sequence[str] | str | None = None,
) -> list[str]:
    """Resolve multi-backbone ensemble list for B8 from override, models.yaml, or defaults."""
    if override is not None:
        if isinstance(override, str):
            parsed = _parse_csv_strs(override) or []
        else:
            parsed = [str(x).strip() for x in override if str(x).strip()]
        if parsed:
            return parsed

    if is_synthetic:
        if task_name == "image_cls":
            return [primary_backbone, "TinySyntheticViT_32"]
        return [primary_backbone, "TinySyntheticTextEncoder_32"]

    ens_cfg = models_cfg.get("ensemble_defaults") if isinstance(models_cfg, Mapping) else None
    section = "vision" if task_name == "image_cls" else "text"
    if isinstance(ens_cfg, Mapping) and isinstance(ens_cfg.get(section), Sequence):
        configured = [str(x).strip() for x in ens_cfg[section] if str(x).strip()]
        if configured:
            return configured
    return list(_DEFAULT_ENSEMBLE_BACKBONES[task_name])


def _infer_tabular_columns(
    file_path: Path,
    *,
    task_name: str,
    text_col: str | None,
    label_col: str | None,
) -> tuple[str, str]:
    """Auto-detect text/image and label columns from the first row of a tabular file."""
    columns: list[str] = []
    suffix = file_path.suffix.lower()
    try:
        if suffix == ".csv":
            with file_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames:
                    columns = [str(c) for c in reader.fieldnames if c is not None]
        elif suffix == ".jsonl":
            with file_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    stripped = line.strip()
                    if stripped:
                        obj = json.loads(stripped)
                        if isinstance(obj, Mapping):
                            columns = [str(k) for k in obj.keys()]
                        break
        elif suffix == ".json":
            with file_path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            if isinstance(data, list) and data and isinstance(data[0], Mapping):
                columns = [str(k) for k in data[0].keys()]
    except Exception:
        columns = []

    col_set = set(columns)
    if text_col is not None:
        resolved_text = text_col
    else:
        text_candidates = (
            ("image", "image_path", "img", "path", "uri", "file", "filename", "text")
            if task_name == "image_cls"
            else ("text", "sentence", "content", "document", "utterance", "query")
        )
        resolved_text = next((c for c in text_candidates if c in col_set), "text")

    if label_col is not None:
        resolved_label = label_col
    else:
        label_candidates = ("label", "labels", "target", "class", "category", "label_text", "y")
        resolved_label = next((c for c in label_candidates if c in col_set), "label")

    return resolved_text, resolved_label


def _load_benchmark_dataset(
    dataset_name: str,
    *,
    task_name: str,
    label_mode: LabelMode,
    max_samples: int | None,
    seed: int,
    sample_fraction: float | None = None,
    cache_dir: Path | None = None,
    split: str | None = None,
    text_col: str | None = None,
    label_col: str | None = None,
    hf_dataset_repo_id: str | None = None,
    hf_dataset_subset: str | None = None,
    hf_dataset_split: str = "train",
    hf_secret_name: str = "HF_TOKEN",
    use_filtered_dataset: bool = False,
) -> tuple[list[SampleRecord], dict[str, list[str]], dict[str, torch.Tensor] | None, str]:
    """Load either synthetic smoke data, an HF filtered dataset, or a real local/HF dataset."""
    if sample_fraction is not None:
        sample_fraction = float(sample_fraction)
        if not (0.0 < sample_fraction <= 1.0):
            raise ValueError(f"sample_fraction must be in (0.0, 1.0], got {sample_fraction}.")

    if dataset_name == "synthetic":
        sample_count = int(max_samples or 60)
        samples, _, ground_truth, synthetic_images = build_synthetic_smoke_dataset(
            task_name="image_cls" if task_name == "image_cls" else "text_cls",
            label_mode=label_mode,
            num_samples=sample_count,
            seed=seed,
        )
        return samples, ground_truth, synthetic_images, "synthetic"

    loaded_from_filtered = False
    resolved_ds_label = dataset_name
    samples: list[SampleRecord] = []
    ground_truth: dict[str, list[str]] = {}

    if use_filtered_dataset:
        if hf_dataset_repo_id and hf_dataset_repo_id.strip():
            clean_repo = hf_dataset_repo_id.strip()
            resolved_subset = (
                hf_dataset_subset.strip()
                if isinstance(hf_dataset_subset, str) and hf_dataset_subset.strip()
                else task_name
            )
            resolved_hf_split = (
                hf_dataset_split.strip()
                if isinstance(hf_dataset_split, str) and hf_dataset_split.strip()
                else "train"
            )
            hub = HFHubManager(
                repo_id=clean_repo,
                secret_name=hf_secret_name,
                repo_type="dataset",
            )
            if hub.has_filtered_dataset(subset=resolved_subset, split=resolved_hf_split):
                token = get_hf_token(secret_name=hf_secret_name)
                modality: Literal["image", "text"] = "image" if task_name == "image_cls" else "text"
                safe_repo = re.sub(r"[^A-Za-z0-9_.-]+", "_", clean_repo)
                base_cache = cache_dir.parent if cache_dir is not None else default_hf_cache_dir("hf_datasets")
                filtered_cache_dir = base_cache / f"{safe_repo}__{resolved_subset}__{resolved_hf_split}"
                samples, ground_truth = import_hf_dataset(
                    clean_repo,
                    split=resolved_hf_split,
                    subset=resolved_subset,
                    text_col="text" if modality == "text" else None,
                    image_col="image" if modality == "image" else None,
                    label_col="label",
                    id_col="id",
                    modality=modality,
                    label_mode=label_mode,
                    max_samples=max_samples,
                    sample_fraction=None,
                    cache_dir=filtered_cache_dir,
                    seed=seed,
                    stratified=True,
                    token=token,
                )
                loaded_from_filtered = True
                resolved_ds_label = f"{clean_repo}:{resolved_subset}"
            else:
                warnings.warn(
                    f"Filtered dataset '{clean_repo}' (subset={resolved_subset}, split={resolved_hf_split}) "
                    f"was not found on Hugging Face Hub; falling back to '{dataset_name}'.",
                    UserWarning,
                    stacklevel=2,
                )
        else:
            warnings.warn(
                f"use_filtered_dataset=True requires hf_dataset_repo_id; falling back to '{dataset_name}'.",
                UserWarning,
                stacklevel=2,
            )

    ds_path = Path(dataset_name)
    is_local_source = (not loaded_from_filtered) and (ds_path.is_dir() or ds_path.is_file())
    if not loaded_from_filtered:
        if ds_path.is_dir():
            samples, ground_truth = import_image_folder(ds_path)
        elif ds_path.is_file():
            resolved_text_col, resolved_label_col = _infer_tabular_columns(
                ds_path,
                task_name=task_name,
                text_col=text_col,
                label_col=label_col,
            )
            samples, ground_truth = import_tabular(
                ds_path,
                text_col=resolved_text_col,
                label_col=resolved_label_col,
                modality="image" if task_name == "image_cls" else "text",
                label_mode=label_mode,
            )
        else:
            spec = REAL_DATASET_SPECS.get(dataset_name.lower(), {})
            if spec and spec.get("task_name") and spec["task_name"] != task_name:
                raise ValueError(
                    f"Dataset '{dataset_name}' belongs to task '{spec['task_name']}', "
                    f"but '--task {task_name}' was requested."
                )
            modality = spec.get("modality", "image" if task_name == "image_cls" else "text")
            resolved_split = split or str(spec.get("split", "test"))
            image_col = spec.get("image_col")
            spec_text_col = text_col if text_col is not None else spec.get("text_col")
            default_label_col = (
                "label_text"
                if dataset_name.lower() == "mteb/banking77"
                else str(spec.get("label_col", "label"))
            )
            candidate_label_cols = spec.get("candidate_label_cols", {})
            candidates = [str(spec.get("hf_name", dataset_name))] + [
                str(n) for n in spec.get("fallback_hf_names", [])
            ]

            last_exc: Exception | None = None
            samples, ground_truth = [], {}
            for hf_id in candidates:
                hf_label_col = (
                    label_col
                    if label_col is not None
                    else str(
                        candidate_label_cols.get(
                            hf_id,
                            "label_text" if hf_id.lower() == "mteb/banking77" else default_label_col,
                        )
                    )
                )
                safe_hf = hf_id.replace("/", "__")
                safe_split = resolved_split.replace("/", "__")
                spec_subset = spec.get("subset") or spec.get("config_name")
                if cache_dir is not None:
                    hf_cache_dir = (
                        cache_dir / f"{safe_hf}__{str(spec_subset).replace('/', '__')}__{safe_split}"
                        if spec_subset
                        else cache_dir / f"{safe_hf}__{safe_split}"
                    )
                else:
                    hf_cache_dir = None
                spec_data_files = spec.get("data_files")
                try:
                    if spec_data_files:
                        try:
                            samples, ground_truth = import_hf_dataset(
                                hf_id,
                                split=resolved_split,
                                subset=None,
                                data_files=spec_data_files,
                                verification_mode="no_checks",
                                modality=modality,
                                image_col=image_col,
                                text_col=spec_text_col,
                                label_col=hf_label_col,
                                label_mode=label_mode,
                                max_samples=max_samples,
                                sample_fraction=sample_fraction,
                                cache_dir=hf_cache_dir,
                                seed=seed,
                                stratified=True,
                            )
                            last_exc = None
                            break
                        except ImportError:
                            raise
                        except Exception as data_files_exc:
                            warnings.warn(
                                f"data_files fast-load failed for '{hf_id}': {data_files_exc}; "
                                "falling back to full subset.",
                                UserWarning,
                                stacklevel=2,
                            )
                    samples, ground_truth = import_hf_dataset(
                        hf_id,
                        split=resolved_split,
                        subset=str(spec_subset) if spec_subset else None,
                        modality=modality,
                        image_col=image_col,
                        text_col=spec_text_col,
                        label_col=hf_label_col,
                        label_mode=label_mode,
                        max_samples=max_samples,
                        sample_fraction=sample_fraction,
                        cache_dir=hf_cache_dir,
                        seed=seed,
                        stratified=True,
                    )
                    last_exc = None
                    break
                except ImportError:
                    raise
                except Exception as exc:
                    last_exc = exc
            if last_exc is not None:
                raise RuntimeError(
                    f"Failed to load dataset '{dataset_name}' from candidates {candidates}: {last_exc}"
                ) from last_exc

    labeled_samples = [s for s in samples if s.id in ground_truth and ground_truth[s.id]]
    if is_local_source and sample_fraction is not None and labeled_samples:
        frac_cap = max(1, int(round(len(labeled_samples) * sample_fraction)))
        effective_cap = min(int(max_samples), frac_cap) if max_samples is not None else frac_cap
        if effective_cap < len(labeled_samples):
            raw_labels = [ground_truth[s.id] for s in labeled_samples]
            selected_indices = _select_sample_indices(
                len(labeled_samples),
                effective_cap,
                raw_labels=raw_labels,
                seed=seed,
                stratified=True,
            )
            labeled_samples = [labeled_samples[i] for i in selected_indices]
    if max_samples is not None:
        labeled_samples = labeled_samples[: int(max_samples)]
    labeled_ids = {s.id for s in labeled_samples}
    filtered_gt = {sid: list(ground_truth[sid]) for sid in labeled_ids if sid in ground_truth}
    if not labeled_samples:
        raise ValueError(f"Loaded dataset '{dataset_name}' contains 0 labeled samples.")
    return labeled_samples, filtered_gt, None, resolved_ds_label


def _infer_vision_image_size(backbone: Any, preferred_size: int = 224) -> tuple[int, int]:
    """Infer spatial (H, W) expected by a vision backbone, preferring 224x224 for dynamic ViTs."""
    inner = getattr(backbone, "model", None)
    patch_embed = getattr(inner, "patch_embed", None)

    raw_ps = getattr(backbone, "patch_size", None)
    if raw_ps is None and patch_embed is not None:
        raw_ps = getattr(patch_embed, "patch_size", None)
    if isinstance(raw_ps, (tuple, list)) and raw_ps:
        patch_size = int(raw_ps[0])
    elif raw_ps is not None:
        patch_size = int(raw_ps)
    else:
        patch_size = 0

    has_dynamic = bool(
        getattr(backbone, "dynamic_img_size", False)
        or getattr(inner, "dynamic_img_size", False)
        or getattr(patch_embed, "dynamic_img_size", False)
        or (patch_embed is not None and getattr(patch_embed, "strict_img_size", True) is False)
    )
    pref = max(1, int(preferred_size))
    if has_dynamic and patch_size > 0 and pref % patch_size == 0:
        return (pref, pref)

    for attr in ("default_cfg", "pretrained_cfg"):
        cfg = getattr(inner, attr, None)
        if isinstance(cfg, Mapping):
            inp = cfg.get("input_size")
            if isinstance(inp, (tuple, list)) and len(inp) == 3:
                return (int(inp[1]), int(inp[2]))
    return (pref, pref)


def _lookup_model_spec(
    models_cfg: Mapping[str, Any],
    task_name: str,
    backbone_name: str,
) -> dict[str, Any]:
    """Look up model metadata (pooling, max_length, pool_mode) in Configs/models.yaml."""
    section = "vision" if task_name == "image_cls" else "text"
    sec_map = models_cfg.get(section)
    if not isinstance(sec_map, Mapping):
        return {}
    for entries in sec_map.values():
        if isinstance(entries, Mapping) and entries.get("name") == backbone_name:
            return dict(entries)
        if isinstance(entries, Sequence) and not isinstance(entries, (str, bytes)):
            for item in entries:
                if isinstance(item, Mapping) and item.get("name") == backbone_name:
                    return dict(item)
    return {}


def _clone_backbone_for_timing(backbone: Any) -> Any | None:
    """Create an isolated backbone copy for timing without mutating caller weights."""
    if backbone is None:
        return None
    bb_tok = getattr(backbone, "tokenizer", None)
    bb_seg = getattr(backbone, "word_segmenter", None)
    if hasattr(backbone, "tokenizer"):
        backbone.tokenizer = None
    if hasattr(backbone, "word_segmenter"):
        backbone.word_segmenter = None
    try:
        return copy.deepcopy(backbone)
    except Exception:
        return None
    finally:
        if hasattr(backbone, "tokenizer"):
            backbone.tokenizer = bb_tok
        if hasattr(backbone, "word_segmenter"):
            backbone.word_segmenter = bb_seg


def _build_synthetic_backbone_variant(task_name: str, name: str, idx: int) -> Any:
    """Create a deterministic synthetic backbone with distinct seed/dim for offline ensemble."""
    seed_everything(42 + (idx + 1) * 97)
    dim = 32 if ("_32" in name or idx % 2 == 1) else 64
    if task_name == "image_cls":
        return TinySyntheticViT(image_size=32, patch_size=8, embed_dim=dim)
    return TinySyntheticTextEncoder(vocab_size=256, embed_dim=dim, max_length=64)


def _featurize_ensemble_for_benchmark(
    *,
    task: Any,
    task_name: str,
    samples: Sequence[SampleRecord],
    synthetic_images: Mapping[str, torch.Tensor] | None,
    primary_backbone: str,
    primary_embeddings: torch.Tensor,
    ensemble_names: Sequence[str],
    is_synthetic: bool,
) -> list[torch.Tensor]:
    """Extract L2-normalized embeddings per backbone, reusing primary embeddings when aligned."""
    feat_kwargs: dict[str, Any] = {}
    if task_name == "image_cls" and synthetic_images is not None:
        feat_kwargs["synthetic_images"] = synthetic_images

    if is_synthetic or any(n.startswith("TinySynthetic") for n in ensemble_names):
        embs: list[torch.Tensor] = []
        for idx, name in enumerate(ensemble_names):
            if name == primary_backbone:
                embs.append(primary_embeddings)
                continue
            sec_bb = _build_synthetic_backbone_variant(task_name, name, idx)
            emb_sec, _ = task.featurize(samples, backbone=sec_bb, use_cache=False, **feat_kwargs)
            embs.append(emb_sec)
        return embs

    if len(ensemble_names) >= 2 and ensemble_names[0] == primary_backbone:
        rest_embs, _ = task.featurize_ensemble(
            samples,
            backbone_names=list(ensemble_names[1:]),
            **feat_kwargs,
        )
        return [primary_embeddings, *rest_embs]

    all_embs, _ = task.featurize_ensemble(
        samples,
        backbone_names=list(ensemble_names),
        **feat_kwargs,
    )
    return all_embs


def _measure_probe_train_step(
    embeddings: torch.Tensor,
    ground_truth: Mapping[str, Sequence[str]],
    sample_ids: Sequence[str],
    label_mode: LabelMode,
) -> float:
    """Measure SecondaryLinearProbe fit latency in milliseconds."""
    if len(sample_ids) < 2 or embeddings.shape[0] < 2:
        return 0.0
    probe = SecondaryLinearProbe(
        label_mode=label_mode,
        seed=42,
        max_iter=100,
    )
    classes = sorted({str(lbl) for lbls in ground_truth.values() for lbl in lbls if str(lbl)})
    if len(classes) < 2:
        return 0.0
    train_n = min(len(sample_ids), 64)
    train_embs = embeddings[:train_n].detach().cpu().float()
    train_labels = [list(ground_truth.get(sid, [])) for sid in sample_ids[:train_n]]
    t0 = time.perf_counter()
    probe.fit(train_embs, train_labels, classes)
    return float((time.perf_counter() - t0) * 1000.0)


def _build_task_and_timing_inputs(
    *,
    task_name: str,
    mode: LabelMode,
    backbone_name: str,
    samples: Sequence[SampleRecord],
    synthetic_images: Mapping[str, torch.Tensor] | None,
    hw_device: str,
    hw_amp_dtype: str,
    hw_batch_size: int,
    is_synthetic: bool,
    hardware: HardwareProfile | None = None,
    model_spec: Mapping[str, Any] | None = None,
    preferred_image_size: int = 224,
    preferred_max_length: int = 256,
) -> tuple[Any, Any, Any]:
    """Build TaskPlugin, active backbone, and dummy timing inputs for latency/VRAM measurement."""
    spec = dict(model_spec or {})
    batch_sz = min(max(1, hw_batch_size), max(1, len(samples)))
    timing_bs = min(4, max(1, len(samples)))

    if task_name == "image_cls":
        if backbone_name == "TinySyntheticViT" or backbone_name.startswith("TinySyntheticViT_"):
            init_backbone: Any = TinySyntheticViT(image_size=32, patch_size=8, embed_dim=64)
            img_size = (32, 32)
        else:
            init_backbone = None
            img_size = (int(preferred_image_size), int(preferred_image_size))

        task = ImageClassificationTask(
            label_mode=mode,
            backbone=init_backbone,
            backbone_name=backbone_name,
            image_size=img_size,
            batch_size=batch_sz,
            device=hw_device,
            amp_dtype=hw_amp_dtype,
            synthetic_images=synthetic_images,
            allow_synthetic_fallback=is_synthetic,
            hardware=hardware,
        )
        active_backbone = task.backbone
        if spec.get("pool_mode") and hasattr(active_backbone, "pool_mode"):
            active_backbone.pool_mode = str(spec["pool_mode"])
        if not backbone_name.startswith("TinySyntheticViT"):
            img_size = _infer_vision_image_size(active_backbone, preferred_size=preferred_image_size)
            task.image_size = img_size
        in_chans = int(getattr(active_backbone, "in_chans", 3))
        timing_inputs: Any = torch.randn(timing_bs, in_chans, img_size[0], img_size[1])
        return task, active_backbone, timing_inputs

    if task_name == "text_cls":
        if backbone_name == "TinySyntheticTextEncoder" or backbone_name.startswith("TinySyntheticTextEncoder_"):
            max_len = int(spec.get("max_length", 64))
            init_backbone = TinySyntheticTextEncoder(vocab_size=256, embed_dim=64, max_length=max_len)
        else:
            init_backbone = None
            max_len = int(spec.get("max_length", preferred_max_length))

        task = TextClassificationTask(
            label_mode=mode,
            backbone=init_backbone,
            backbone_name=backbone_name,
            max_length=max_len,
            batch_size=batch_sz,
            device=hw_device,
            amp_dtype=hw_amp_dtype,
            hardware=hardware,
        )
        active_backbone = task.backbone
        if spec.get("pooling") and hasattr(active_backbone, "pooling"):
            active_backbone.pooling = str(spec["pooling"])
        if isinstance(active_backbone, TfidfSvdTextBackbone) or backbone_name == "TfidfSvdTextBackbone":
            sample_texts = [s.uri_or_text for s in samples[:timing_bs]] or ["sample text"]
            if hasattr(active_backbone, "fit") and not getattr(active_backbone, "_is_fitted", False):
                fit_texts = [s.uri_or_text for s in samples] or sample_texts
                active_backbone.fit(fit_texts)
            timing_inputs = sample_texts
            return task, active_backbone, timing_inputs

        vocab_size = int(getattr(active_backbone, "vocab_size", 256))
        seq_len = min(64, int(getattr(active_backbone, "max_length", max_len)))
        timing_inputs = {
            "input_ids": torch.randint(0, vocab_size, (timing_bs, seq_len), dtype=torch.long),
            "attention_mask": torch.ones((timing_bs, seq_len), dtype=torch.long),
        }
        return task, active_backbone, timing_inputs

    raise ValueError(f"Unsupported task_name '{task_name}'. Expected 'image_cls' or 'text_cls'.")


def _measure_backbone_infer_vram(
    *,
    task_name: str,
    mode: LabelMode,
    backbone_name: str,
    samples: Sequence[SampleRecord],
    synthetic_images: Mapping[str, torch.Tensor] | None,
    hw_for_run: HardwareProfile,
    is_synth_ds: bool,
    models_cfg: Mapping[str, Any],
    preferred_image_size: int,
    preferred_max_length: int,
    warmup_steps: int,
    num_iters: int,
) -> float:
    """Measure inference Peak VRAM (MB) for an auxiliary backbone and release it."""
    if is_synth_ds or backbone_name.startswith("TinySynthetic"):
        return 0.0
    spec = _lookup_model_spec(models_cfg, task_name, backbone_name)
    sec_task = None
    sec_backbone = None
    try:
        sec_task, sec_backbone, sec_inputs = _build_task_and_timing_inputs(
            task_name=task_name,
            mode=mode,
            backbone_name=backbone_name,
            samples=samples,
            synthetic_images=synthetic_images,
            hw_device=hw_for_run.device,
            hw_amp_dtype=hw_for_run.amp_dtype,
            hw_batch_size=hw_for_run.batch_size,
            is_synthetic=is_synth_ds,
            hardware=hw_for_run,
            model_spec=spec,
            preferred_image_size=preferred_image_size,
            preferred_max_length=preferred_max_length,
        )
        sec_timing = measure_step_latency_and_vram(
            sec_backbone,
            sec_inputs,
            device=hw_for_run.device,
            amp_dtype=hw_for_run.amp_dtype,
            warmup_steps=warmup_steps,
            num_iters=num_iters,
        )
        return float(sec_timing.get("infer_peak_vram_mb", sec_timing.get("peak_vram_mb", 0.0)))
    except Exception:
        return 0.0
    finally:
        if sec_backbone is not None:
            del sec_backbone
        if sec_task is not None:
            del sec_task
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _flush_benchmark_outputs(
    *,
    raw_rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Persist benchmark_raw.csv and benchmark_summary.csv incrementally."""
    raw_df = pd.DataFrame(raw_rows)
    summary_df = _aggregate_summary(raw_df)
    raw_df.to_csv(out_dir / "benchmark_raw.csv", index=False)
    summary_df.to_csv(out_dir / "benchmark_summary.csv", index=False)
    return raw_df, summary_df


def run_benchmark(
    *,
    task_name: str = "image_cls",
    label_mode: LabelMode | str | None = None,
    dataset: str | None = None,
    dataset_subset: Sequence[str] | str | None = None,
    backbone_name: str | None = None,
    ensemble_backbones: Sequence[str] | str | None = None,
    ensemble_mode: str | None = None,
    ensemble_temperature: float | None = None,
    dataset_split: str | None = None,
    config_path: str | Path | None = None,
    bloom_config_path: str | Path | None = None,
    k_seeds_list: Sequence[int] | None = None,
    random_seeds: Sequence[int] | None = None,
    baselines: Sequence[str] | None = None,
    run_ablation_study: bool = True,
    output_dir: str | Path | None = None,
    assets_dir: str | Path | None = None,
    smoke_test: bool = False,
    num_samples: int | None = None,
    sample_fraction: float | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
    image_size: int | None = None,
    max_length: int | None = None,
    text_col: str | None = None,
    label_col: str | None = None,
    amp_dtype: str | None = None,
    hf_dataset_repo_id: str | None = None,
    hf_dataset_subset: str | None = None,
    hf_dataset_split: str = "train",
    hf_secret_name: str = "HF_TOKEN",
    use_filtered_dataset: bool = False,
) -> dict[str, Any]:
    """Execute full B0-B8 benchmark, timing/VRAM measurement, ablation, and plotting."""
    hw = detect_hardware()
    hw_for_run = replace(hw, batch_size=int(batch_size)) if batch_size is not None else hw
    if num_workers is not None:
        hw_for_run = replace(hw_for_run, num_workers=max(0, int(num_workers)))
    cfg_dict = _load_optional_yaml(
        config_path if config_path is not None else (_PROJECT_ROOT / "Configs" / "benchmark.yaml"),
        required=config_path is not None,
    )
    models_cfg = _load_optional_yaml(_PROJECT_ROOT / "Configs" / "models.yaml")
    presets_cfg = _load_optional_yaml(_PROJECT_ROOT / "Configs" / "presets.yaml")
    bloom_dict = _load_optional_yaml(
        bloom_config_path if bloom_config_path is not None else (_PROJECT_ROOT / "Configs" / "bloom.yaml"),
        required=bloom_config_path is not None,
    )

    bloom_cfg = BloomConfig.from_dict(bloom_dict) if bloom_dict else BloomConfig()
    if ensemble_mode is not None and str(ensemble_mode).strip():
        bloom_cfg.ensemble_mode = str(ensemble_mode).strip()  # type: ignore[assignment]
    if ensemble_temperature is not None:
        bloom_cfg.ensemble_temperature = float(ensemble_temperature)
    bloom_cfg.__post_init__()

    resolved_amp_override = (
        amp_dtype.strip() if isinstance(amp_dtype, str) and amp_dtype.strip() else None
    )
    if resolved_amp_override is not None:
        hw_for_run = replace(hw_for_run, amp_dtype=resolved_amp_override)

    presets_map = presets_cfg.get("presets", {}) if isinstance(presets_cfg, Mapping) else {}
    preset_entry = presets_map.get(hw.recommended_preset, {}) if isinstance(presets_map, Mapping) else {}
    preferred_image_size = (
        int(image_size) if image_size is not None else int(preset_entry.get("image_size", 224))
    )
    preferred_max_length = (
        int(max_length) if max_length is not None else int(preset_entry.get("max_length", 256))
    )

    configured_datasets = _load_benchmark_datasets(cfg_dict)

    if smoke_test:
        k_list = list(k_seeds_list) if k_seeds_list is not None else [2]
        seed_list = list(random_seeds) if random_seeds is not None else [42]
        baseline_list = list(baselines) if baselines is not None else list(SUPPORTED_BASELINES)
        sample_count: int | None = int(num_samples or 24)
        timing_cfg = {"warmup_steps": 2, "num_iters": 3}
        # Relax cluster threshold slightly on tiny smoke sets so Bloom rounds exercise clustering.
        bloom_cfg.min_cluster_size = min(bloom_cfg.min_cluster_size, 3)
        bloom_cfg.audit_sample_size = min(bloom_cfg.audit_sample_size, 6)
        bloom_cfg.max_rounds = min(bloom_cfg.max_rounds, 4)
        target_datasets = [dataset or "synthetic"]
        warnings.warn(
            "Running SYNTHETIC SMOKE-TEST (--smoke-test). Results are synthetic sanity checks, "
            "NOT real experimental benchmarks.",
            UserWarning,
            stacklevel=2,
        )
        print(
            "[WARNING] Running SYNTHETIC SMOKE-TEST (--smoke-test): results use synthetic "
            "data and tiny encoders and must NOT be reported as experimental benchmarks.",
            file=sys.stderr,
        )
    else:
        k_list = list(k_seeds_list or cfg_dict.get("k_seeds", [1, 3, 5, 10]))
        seed_list = list(random_seeds or cfg_dict.get("random_seeds", [42, 43, 44, 45, 46]))
        baseline_list = list(baselines or cfg_dict.get("baselines", list(SUPPORTED_BASELINES)))
        sample_count = int(num_samples) if num_samples is not None else None
        timing_cfg = cfg_dict.get("timing", {"warmup_steps": 5, "num_iters": 20})
        target_datasets = _resolve_target_datasets(
            task_name=task_name,
            dataset=dataset,
            dataset_subset=dataset_subset,
            configured_datasets=configured_datasets,
        )

    output_cfg = cfg_dict.get("output") if isinstance(cfg_dict.get("output"), Mapping) else {}
    out_dir = Path(output_dir if output_dir is not None else output_cfg.get("results_dir", "Docs/Results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    asset_dir = Path(assets_dir if assets_dir is not None else output_cfg.get("assets_dir", "Assets"))
    asset_dir.mkdir(parents=True, exist_ok=True)

    raw_rows: list[dict[str, Any]] = []
    ablation_frames: list[pd.DataFrame] = []
    timing_by_dataset: dict[str, dict[str, float]] = {}
    used_backbones: list[str] = []

    for ds_item in target_datasets:
        mode = _infer_dataset_label_mode(ds_item, label_mode=label_mode)
        is_synth_ds = smoke_test or ds_item.strip().lower() == "synthetic"
        resolved_backbone = backbone_name or _resolve_default_backbone(
            task_name,
            is_synthetic=is_synth_ds,
            models_cfg=models_cfg,
        )
        used_backbones.append(resolved_backbone)
        model_spec = _lookup_model_spec(models_cfg, task_name, resolved_backbone)

        safe_ds_item = re.sub(r"[^A-Za-z0-9_.-]+", "_", ds_item)
        t_stage = time.perf_counter()
        print(
            f"[benchmark] [{ds_item}] load_dataset: starting (task={task_name}, mode={mode.value})...",
            file=sys.stderr,
            flush=True,
        )
        samples, ground_truth, synthetic_images, ds_label = _load_benchmark_dataset(
            "synthetic" if is_synth_ds else ds_item,
            task_name=task_name,
            label_mode=mode,
            max_samples=sample_count,
            seed=seed_list[0],
            sample_fraction=sample_fraction,
            cache_dir=default_hf_cache_dir("hf_datasets") / safe_ds_item,
            split=dataset_split,
            text_col=text_col,
            label_col=label_col,
            hf_dataset_repo_id=hf_dataset_repo_id,
            hf_dataset_subset=hf_dataset_subset,
            hf_dataset_split=hf_dataset_split,
            hf_secret_name=hf_secret_name,
            use_filtered_dataset=bool(use_filtered_dataset) and not is_synth_ds,
        )
        print(
            f"[benchmark] [{ds_item}] load_dataset: done ({len(samples)} samples, {time.perf_counter() - t_stage:.1f}s)",
            file=sys.stderr,
            flush=True,
        )

        task, active_backbone, timing_inputs = _build_task_and_timing_inputs(
            task_name=task_name,
            mode=mode,
            backbone_name=resolved_backbone,
            samples=samples,
            synthetic_images=synthetic_images,
            hw_device=hw_for_run.device,
            hw_amp_dtype=hw_for_run.amp_dtype,
            hw_batch_size=hw_for_run.batch_size,
            is_synthetic=is_synth_ds,
            hardware=hw_for_run,
            model_spec=model_spec,
            preferred_image_size=preferred_image_size,
            preferred_max_length=preferred_max_length,
        )

        t_stage = time.perf_counter()
        print(
            f"[benchmark] [{ds_item}] featurize ({resolved_backbone}): starting...",
            file=sys.stderr,
            flush=True,
        )
        if task_name == "image_cls" and synthetic_images is not None:
            embeddings, sample_ids = task.featurize(samples, synthetic_images=synthetic_images)
        else:
            embeddings, sample_ids = task.featurize(samples)
        print(
            f"[benchmark] [{ds_item}] featurize: done (shape={tuple(embeddings.shape)}, {time.perf_counter() - t_stage:.1f}s)",
            file=sys.stderr,
            flush=True,
        )

        resolved_ensemble_names = _resolve_ensemble_backbones(
            task_name,
            is_synthetic=is_synth_ds,
            models_cfg=models_cfg,
            primary_backbone=resolved_backbone,
            override=ensemble_backbones,
        )
        need_ensemble = ("B8" in [b.strip().upper() for b in baseline_list]) or run_ablation_study
        ensemble_embs: list[torch.Tensor] | None = None
        if need_ensemble and len(resolved_ensemble_names) >= 2:
            t_stage = time.perf_counter()
            print(
                f"[benchmark] [{ds_item}] featurize_ensemble ({resolved_ensemble_names}): starting...",
                file=sys.stderr,
                flush=True,
            )
            ensemble_embs = _featurize_ensemble_for_benchmark(
                task=task,
                task_name=task_name,
                samples=samples,
                synthetic_images=synthetic_images,
                primary_backbone=resolved_backbone,
                primary_embeddings=embeddings,
                ensemble_names=resolved_ensemble_names,
                is_synthetic=is_synth_ds,
            )
            print(
                f"[benchmark] [{ds_item}] featurize_ensemble: done ({len(ensemble_embs)} backbones, {time.perf_counter() - t_stage:.1f}s)",
                file=sys.stderr,
                flush=True,
            )

        all_classes = sorted(
            {str(lbl) for lbls in ground_truth.values() for lbl in lbls if str(lbl)}
        )
        zs_scores: torch.Tensor | None = None
        zs_class_embs: torch.Tensor | None = None
        zs_embeddings: torch.Tensor | None = None
        if hasattr(task, "compute_zero_shot_scores") and all_classes:
            t_stage = time.perf_counter()
            print(
                f"[benchmark] [{ds_item}] zero_shot ({len(all_classes)} classes): starting...",
                file=sys.stderr,
                flush=True,
            )
            if task_name == "image_cls" and ensemble_embs is not None and len(ensemble_embs) >= 2:
                zs_scores, zs_class_embs = task.compute_zero_shot_scores(
                    ensemble_embs,
                    all_classes,
                    backbone_names=resolved_ensemble_names,
                )
                if zs_scores is not None:
                    clip_idx = next(
                        (i for i, n in enumerate(resolved_ensemble_names) if "clip" in n.lower()),
                        None,
                    )
                    if clip_idx is not None and clip_idx != 0 and clip_idx < len(ensemble_embs):
                        zs_embeddings = ensemble_embs[clip_idx]
            else:
                zs_scores, zs_class_embs = task.compute_zero_shot_scores(
                    embeddings,
                    all_classes,
                    backbone_names=[resolved_backbone],
                )
            print(
                f"[benchmark] [{ds_item}] zero_shot: done ({time.perf_counter() - t_stage:.1f}s)",
                file=sys.stderr,
                flush=True,
            )

        # Measure step latency & peak VRAM on an isolated backbone copy; snapshot/restore if un-cloneable.
        t_stage = time.perf_counter()
        print(
            f"[benchmark] [{ds_item}] timing_vram: starting...",
            file=sys.stderr,
            flush=True,
        )
        timing_backbone = _clone_backbone_for_timing(active_backbone)
        if timing_backbone is not None:
            try:
                timing_metrics = measure_step_latency_and_vram(
                    timing_backbone,
                    timing_inputs,
                    device=hw_for_run.device,
                    amp_dtype=hw_for_run.amp_dtype,
                    warmup_steps=int(timing_cfg.get("warmup_steps", 5)),
                    num_iters=int(timing_cfg.get("num_iters", 20)),
                )
            finally:
                del timing_backbone
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        else:
            cpu_snapshot = {
                k: v.detach().cpu().clone() for k, v in active_backbone.state_dict().items()
            }
            try:
                timing_metrics = measure_step_latency_and_vram(
                    active_backbone,
                    timing_inputs,
                    device=hw_for_run.device,
                    amp_dtype=hw_for_run.amp_dtype,
                    warmup_steps=int(timing_cfg.get("warmup_steps", 5)),
                    num_iters=int(timing_cfg.get("num_iters", 20)),
                )
            finally:
                if cpu_snapshot:
                    active_backbone.load_state_dict(cpu_snapshot)
                active_backbone.eval()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        timing_metrics["probe_train_latency_ms"] = _measure_probe_train_step(
            embeddings, ground_truth, sample_ids, mode
        )

        primary_infer_vram = float(
            timing_metrics.get("infer_peak_vram_mb", timing_metrics.get("peak_vram_mb", 0.0))
        )
        backbone_vram_map: dict[str, float] = {resolved_backbone: primary_infer_vram}
        if ensemble_embs is not None and len(resolved_ensemble_names) >= 2:
            for sec_name in resolved_ensemble_names:
                if sec_name in backbone_vram_map:
                    continue
                backbone_vram_map[sec_name] = _measure_backbone_infer_vram(
                    task_name=task_name,
                    mode=mode,
                    backbone_name=sec_name,
                    samples=samples,
                    synthetic_images=synthetic_images,
                    hw_for_run=hw_for_run,
                    is_synth_ds=is_synth_ds,
                    models_cfg=models_cfg,
                    preferred_image_size=preferred_image_size,
                    preferred_max_length=preferred_max_length,
                    warmup_steps=int(timing_cfg.get("warmup_steps", 5)),
                    num_iters=int(timing_cfg.get("num_iters", 20)),
                )
        max_ensemble_infer_vram = max(backbone_vram_map.values()) if backbone_vram_map else primary_infer_vram
        clip_infer_vram = next(
            (v for k, v in backbone_vram_map.items() if "clip" in k.lower()),
            primary_infer_vram if (task_name == "text_cls" and zs_scores is not None) else 0.0,
        )
        timing_metrics["ensemble_infer_peak_vram_mb"] = float(max_ensemble_infer_vram)
        timing_metrics["clip_infer_peak_vram_mb"] = float(clip_infer_vram)
        timing_metrics["zero_shot_infer_peak_vram_mb"] = float(clip_infer_vram)
        timing_by_dataset[ds_label] = timing_metrics
        print(
            f"[benchmark] [{ds_item}] timing_vram: done ({time.perf_counter() - t_stage:.1f}s)",
            file=sys.stderr,
            flush=True,
        )

        # Run baselines B0-B8 across k_seeds and random_seeds with incremental CSV persistence.
        runner = BaselineRunner(label_mode=mode, bloom_cfg=bloom_cfg)
        for k in k_list:
            for seed in seed_list:
                t_ks = time.perf_counter()
                seed_everything(int(seed))
                k_seeds_map = sample_k_seeds(
                    sample_ids, ground_truth, k=int(k), seed=int(seed), label_mode=mode
                )
                results = runner.run_all(
                    embeddings=embeddings,
                    sample_ids=sample_ids,
                    ground_truth=ground_truth,
                    seed_labels=k_seeds_map,
                    baselines=baseline_list,
                    task=task,
                    samples=samples,
                    synthetic_images=synthetic_images,
                    class_embeddings=zs_class_embs,
                    zero_shot_embeddings=zs_embeddings,
                    zero_shot_scores=zs_scores,
                    zero_shot_classes=all_classes if zs_scores is not None else None,
                    ensemble_embeddings=ensemble_embs,
                    ensemble_backbone_names=resolved_ensemble_names,
                    seed=int(seed),
                    smoke_test=smoke_test,
                )
                for res in results:
                    m = res["metrics"]
                    extra = res.get("extra", {})
                    method_name = str(res["method"]).upper()
                    is_na = bool(extra.get("not_applicable", False))
                    if method_name == "B0":
                        method_vram_mb = 0.0
                    elif method_name == "B4":
                        method_vram_mb = 0.0 if is_na else float(clip_infer_vram)
                    elif method_name == "B8":
                        method_vram_mb = float(primary_infer_vram if is_na else max_ensemble_infer_vram)
                    else:
                        method_vram_mb = float(primary_infer_vram)
                    method_vram_mb = max(float(res.get("peak_vram_mb", 0.0)), method_vram_mb)
                    raw_rows.append(
                        {
                            "dataset": ds_label,
                            "backbone": resolved_backbone,
                            "is_synthetic_smoke": bool(is_synth_ds),
                            "task": task_name,
                            "label_mode": mode.value,
                            "method": res["method"],
                            "k_seeds": int(k),
                            "seed": int(seed),
                            "accuracy": float(m["accuracy"]),
                            "macro_f1": float(m["macro_f1"]),
                            "micro_f1": float(m["micro_f1"]),
                            "coverage": float(m["coverage"]),
                            "auto_accuracy": float(m["auto_accuracy"]),
                            "selective_risk": float(m["selective_risk"]),
                            "effective_auto_yield": float(m["effective_auto_yield"]),
                            "auto_count": int(m["auto_count"]),
                            "unknown_count": int(m["unknown_count"]),
                            "human_cost": int(res["human_cost"]),
                            "cost_curve_auc": float(res["cost_curve_auc"]),
                            "latency_ms": float(res["latency_ms"]),
                            "throughput_samples_per_sec": float(res["throughput_samples_per_sec"]),
                            "peak_vram_mb": float(method_vram_mb),
                            "n_backbones": int(extra.get("n_backbones", 1)),
                            "ensemble_mode": str(extra.get("ensemble_mode", "single")),
                            "not_applicable": is_na,
                            "error": extra.get("error"),
                        }
                    )
                _flush_benchmark_outputs(raw_rows=raw_rows, out_dir=out_dir)
                print(
                    f"[benchmark] [{ds_item}] (k={k}, seed={seed}): done ({time.perf_counter() - t_ks:.1f}s)",
                    file=sys.stderr,
                    flush=True,
                )

        if run_ablation_study:
            first_k = k_list[0]
            first_seed = seed_list[0]
            ablation_seeds = sample_k_seeds(
                sample_ids, ground_truth, k=int(first_k), seed=int(first_seed), label_mode=mode
            )
            ds_ablation_df = run_ablation(
                embeddings=embeddings,
                sample_ids=sample_ids,
                ground_truth=ground_truth,
                seed_labels=ablation_seeds,
                task_name=task_name,
                label_mode=mode,
                bloom_cfg=bloom_cfg,
                ablation_grid=cfg_dict.get("ablation_grid"),
                ensemble_embeddings=ensemble_embs,
                zero_shot_scores=zs_scores,
                zero_shot_classes=all_classes if zs_scores is not None else None,
                seed=int(first_seed),
                k_seeds=int(first_k),
                smoke_test=smoke_test,
            )
            if not ds_ablation_df.empty:
                ds_ablation_df.insert(0, "dataset", ds_label)
                ablation_frames.append(ds_ablation_df)
                pd.concat(ablation_frames, ignore_index=True).to_csv(
                    out_dir / "ablation_results.csv", index=False
                )

        del task, active_backbone, embeddings
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    raw_df, summary_df = _flush_benchmark_outputs(raw_rows=raw_rows, out_dir=out_dir)
    primary_timing = timing_by_dataset[next(iter(timing_by_dataset))]

    raw_csv_path = out_dir / "benchmark_raw.csv"
    summary_csv_path = out_dir / "benchmark_summary.csv"
    summary_json_path = out_dir / "benchmark_summary.json"
    timing_json_path = out_dir / "timing_vram.json"

    summary_json_path.write_text(
        json.dumps(summary_df.to_dict(orient="records"), indent=2),
        encoding="utf-8",
    )
    timing_json_path.write_text(
        json.dumps(
            primary_timing if len(timing_by_dataset) == 1 else timing_by_dataset,
            indent=2,
        ),
        encoding="utf-8",
    )

    ablation_df = pd.concat(ablation_frames, ignore_index=True) if ablation_frames else pd.DataFrame()
    ablation_csv_path: Path | None = None
    ablation_plot_path: Path | None = None
    if run_ablation_study:
        ablation_csv_path = out_dir / "ablation_results.csv"
        ablation_df.to_csv(ablation_csv_path, index=False)
        if not ablation_df.empty:
            ablation_plot_path = plot_ablation_summary(
                ablation_df, save_path=asset_dir / "ablation_summary.png"
            )

    # Plot benchmark comparison chart into Assets/.
    plot_path = plot_benchmark_comparison(raw_df, save_path=asset_dir / "benchmark_comparison.png")

    is_any_synthetic = bool(smoke_test or all(d.strip().lower() == "synthetic" for d in target_datasets))
    return {
        "hardware": hw.device,
        "mode": "synthetic_smoke" if is_any_synthetic else "real_benchmark",
        "is_synthetic_smoke": is_any_synthetic,
        "dataset": target_datasets[0] if len(target_datasets) == 1 else ",".join(target_datasets),
        "datasets": list(target_datasets),
        "configured_datasets": configured_datasets,
        "backbone": used_backbones[0] if len(used_backbones) == 1 else ",".join(used_backbones),
        "raw_df": raw_df,
        "summary_df": summary_df,
        "ablation_df": ablation_df,
        "timing_vram": primary_timing,
        "artifacts": {
            "raw_csv": str(raw_csv_path),
            "summary_csv": str(summary_csv_path),
            "summary_json": str(summary_json_path),
            "timing_json": str(timing_json_path),
            "ablation_csv": str(ablation_csv_path) if ablation_csv_path else None,
            "ablation_plot": str(ablation_plot_path) if ablation_plot_path else None,
            "benchmark_plot": str(plot_path),
        },
    }


def _parse_csv_ints(raw: str | None) -> list[int] | None:
    """Parse a comma-separated list of integers into a list, or None if unset."""
    if raw is None or not raw.strip():
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return [int(p) for p in parts] if parts else None


def _parse_csv_strs(raw: str | None) -> list[str] | None:
    """Parse a comma-separated list of strings into a list, or None if unset."""
    if raw is None or not raw.strip():
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return parts or None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Sproutly B0-B8 benchmark and ablation.")
    parser.add_argument("--config", type=str, default=None, help="Path to benchmark.yaml.")
    parser.add_argument(
        "--task",
        type=str,
        default="image_cls",
        choices=["image_cls", "text_cls"],
        help="Task modality to benchmark.",
    )
    parser.add_argument(
        "--label-mode",
        type=str,
        default=None,
        choices=["single_label", "multi_label"],
        help="Classification label mode (defaults to None: auto-inferred from dataset spec).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help=(
            "Dataset name from Configs/benchmark.yaml (e.g. cifar10, eurosat, dtd, "
            "ag_news, sst2, banking77, amazon_planet, go_emotions), 'all', 'multilabel', "
            "local file/folder path, or 'synthetic'."
        ),
    )
    parser.add_argument(
        "--dataset-subset",
        type=str,
        default=None,
        help=(
            "Optional comma-separated dataset subset (e.g. 'cifar10,dtd' or 'amazon_planet') "
            "or 'multilabel' to filter configured datasets."
        ),
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default=None,
        help="Primary backbone name (e.g. vit_small_patch14_dinov2.lvd142m, sentence-transformers/all-MiniLM-L6-v2, TinySyntheticViT).",
    )
    parser.add_argument(
        "--ensemble-backbones",
        type=str,
        default=None,
        help="Comma-separated ensemble backbone names for B8 (defaults to Configs/models.yaml ensemble_defaults).",
    )
    parser.add_argument(
        "--ensemble-mode",
        type=str,
        default=None,
        choices=["softmax", "vote", "concat"],
        help="Ensemble score fusion mode for B8 (default from Configs/bloom.yaml).",
    )
    parser.add_argument(
        "--ensemble-temperature",
        type=float,
        default=None,
        help="Softmax temperature for B8 ensemble score fusion.",
    )
    parser.add_argument("--split", type=str, default=None, help="Optional dataset split override.")
    parser.add_argument("--text-col", type=str, default=None, help="Optional text/image column name override for tabular/HF datasets.")
    parser.add_argument("--label-col", type=str, default=None, help="Optional label column name override for tabular/HF datasets.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap on loaded dataset samples.")
    parser.add_argument("--sample-fraction", type=float, default=None, help="Optional stratified fraction of dataset samples in (0.0, 1.0].")
    parser.add_argument("--random-seeds", type=str, default=None, help="Comma-separated random seeds (e.g. '42' or '42,43').")
    parser.add_argument("--k-seeds", type=str, default=None, help="Comma-separated k-seed values (e.g. '1,3,5,10').")
    parser.add_argument("--baselines", type=str, default=None, help="Comma-separated baseline IDs (e.g. 'B0,B1,B7,B8').")
    parser.add_argument("--batch-size", type=int, default=None, help="Override inference batch size.")
    parser.add_argument("--num-workers", type=int, default=None, help="Override DataLoader num_workers (e.g. 0 to avoid fork deadlocks).")
    parser.add_argument("--image-size", type=int, default=None, help="Override vision input image size.")
    parser.add_argument("--max-length", type=int, default=None, help="Override text sequence max length.")
    parser.add_argument("--amp-dtype", type=str, default=None, help="Optional AMP dtype override (e.g. auto, fp32, fp16, bf16).")
    parser.add_argument("--hf-dataset-repo-id", type=str, default=None, help="Optional Hugging Face Dataset repo ID for filtered datasets.")
    parser.add_argument("--hf-dataset-subset", type=str, default=None, help="Optional subset/config name inside the HF Dataset repo (defaults to task name).")
    parser.add_argument("--hf-dataset-split", type=str, default="train", help="Dataset split inside the HF Dataset repo (default: train).")
    parser.add_argument("--hf-secret-name", type=str, default="HF_TOKEN", help="Environment/Colab secret name for Hugging Face token.")
    parser.add_argument("--use-filtered-dataset", action="store_true", help="Load pre-filtered dataset from HF Dataset repo when available.")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast synthetic CPU smoke benchmark.")
    parser.add_argument("--no-ablation", action="store_true", help="Skip ablation sweep.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for CSV/JSON outputs (defaults to Configs/benchmark.yaml output.results_dir).")
    parser.add_argument("--assets-dir", type=str, default=None, help="Directory for matplotlib plots (defaults to Configs/benchmark.yaml output.assets_dir).")
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = run_benchmark(
        task_name=args.task,
        label_mode=args.label_mode,
        dataset=args.dataset,
        dataset_subset=args.dataset_subset,
        backbone_name=args.backbone,
        ensemble_backbones=_parse_csv_strs(args.ensemble_backbones),
        ensemble_mode=args.ensemble_mode,
        ensemble_temperature=args.ensemble_temperature,
        dataset_split=args.split,
        config_path=args.config,
        k_seeds_list=_parse_csv_ints(args.k_seeds),
        random_seeds=_parse_csv_ints(args.random_seeds),
        baselines=_parse_csv_strs(args.baselines),
        run_ablation_study=not args.no_ablation,
        output_dir=args.output_dir,
        assets_dir=args.assets_dir,
        smoke_test=bool(args.smoke_test),
        num_samples=args.max_samples,
        sample_fraction=args.sample_fraction,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        max_length=args.max_length,
        text_col=args.text_col,
        label_col=args.label_col,
        amp_dtype=args.amp_dtype,
        hf_dataset_repo_id=args.hf_dataset_repo_id,
        hf_dataset_subset=args.hf_dataset_subset,
        hf_dataset_split=args.hf_dataset_split,
        hf_secret_name=args.hf_secret_name,
        use_filtered_dataset=bool(args.use_filtered_dataset),
    )
    print(
        json.dumps(
            {
                "hardware": result["hardware"],
                "mode": result["mode"],
                "is_synthetic_smoke": result["is_synthetic_smoke"],
                "dataset": result["dataset"],
                "backbone": result["backbone"],
                "num_raw_rows": int(len(result["raw_df"])),
                "num_ablation_rows": int(len(result["ablation_df"])),
                "timing_vram": result["timing_vram"],
                "artifacts": result["artifacts"],
            },
            indent=2,
        )
    )
    return result


if __name__ == "__main__":
    main()
