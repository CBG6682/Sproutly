"""Benchmark runner CLI: B0-B8 evaluation, step latency/VRAM, ablation, and plots."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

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
    sample_k_seeds,
)
from Sproutly.Core.hardware import detect_hardware, resolve_amp_dtype
from Sproutly.Core.schemas import AdaptConfig, BloomConfig, LabelMode
from Sproutly.Models.text_backbone import TinySyntheticTextEncoder
from Sproutly.Models.vision_backbone import TinySyntheticViT
from Sproutly.Tasks.image_cls import ImageClassificationTask
from Sproutly.Tasks.text_cls import TextClassificationTask
from Sproutly.Utils.repro import load_yaml_config, seed_everything
from Sproutly.Utils.visualize import plot_benchmark_comparison
from Sproutly.cli import build_synthetic_smoke_dataset


def _load_optional_yaml(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    try:
        return load_yaml_config(p)
    except Exception:
        return {}


def _move_inputs_to_device(
    inputs: torch.Tensor | Mapping[str, Any] | Sequence[Any],
    device: torch.device,
) -> Any:
    if isinstance(inputs, torch.Tensor):
        return inputs.to(device)
    if isinstance(inputs, Mapping):
        return {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in inputs.items()
        }
    return tuple(v.to(device) if isinstance(v, torch.Tensor) else v for v in inputs)


def _infer_batch_size(inputs: torch.Tensor | Mapping[str, Any] | Sequence[Any]) -> int:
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
    resolved_batch = int(batch_size) if batch_size is not None else _infer_batch_size(dev_inputs)
    resolved_batch = max(1, resolved_batch)

    amp_torch_dtype = resolve_amp_dtype(amp_dtype, dev.type)
    use_amp = is_cuda and amp_torch_dtype is not None
    scaler = torch.amp.GradScaler("cuda", enabled=is_cuda and amp_torch_dtype == torch.float16)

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
            if scaler.is_enabled():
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
            if scaler.is_enabled():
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
        "human_cost",
        "cost_curve_auc",
        "latency_ms",
        "throughput_samples_per_sec",
        "peak_vram_mb",
    ]
    available = [c for c in metric_cols if c in raw_df.columns]
    grouped = raw_df.groupby(["method", "k_seeds"], sort=False)[available].agg(["mean", "std"])
    flat_rows: list[dict[str, Any]] = []
    for (method, k_seeds), row in grouped.iterrows():
        entry: dict[str, Any] = {"method": method, "k_seeds": int(k_seeds)}
        for col in available:
            mean_val = float(row[(col, "mean")])
            std_val = float(row[(col, "std")]) if pd.notna(row[(col, "std")]) else 0.0
            entry[f"{col}_mean"] = mean_val
            entry[f"{col}_std"] = std_val
            entry[f"{col}_mean_std"] = f"{mean_val:.4f} ± {std_val:.4f}"
        flat_rows.append(entry)
    return pd.DataFrame(flat_rows)


def run_benchmark(
    *,
    task_name: str = "image_cls",
    label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
    config_path: str | Path | None = None,
    bloom_config_path: str | Path | None = None,
    adapt_config_path: str | Path | None = None,
    k_seeds_list: Sequence[int] | None = None,
    random_seeds: Sequence[int] | None = None,
    baselines: Sequence[str] | None = None,
    run_ablation_study: bool = True,
    output_dir: str | Path = "Docs/Results",
    assets_dir: str | Path = "Assets",
    smoke_test: bool = False,
    num_samples: int | None = None,
) -> dict[str, Any]:
    """Execute full B0-B8 benchmark, timing/VRAM measurement, ablation, and plotting."""
    hw = detect_hardware()
    cfg_dict = _load_optional_yaml(config_path or (_PROJECT_ROOT / "Configs" / "benchmark.yaml"))
    bloom_dict = _load_optional_yaml(bloom_config_path or (_PROJECT_ROOT / "Configs" / "bloom.yaml"))
    adapt_dict = _load_optional_yaml(adapt_config_path or (_PROJECT_ROOT / "Configs" / "adapt.yaml"))

    bloom_cfg = BloomConfig.from_dict(bloom_dict) if bloom_dict else BloomConfig()
    adapt_cfg = AdaptConfig.from_dict(adapt_dict) if adapt_dict else AdaptConfig()
    mode = label_mode if isinstance(label_mode, LabelMode) else LabelMode(str(label_mode))

    if smoke_test:
        k_list = list(k_seeds_list) if k_seeds_list is not None else [2]
        seed_list = list(random_seeds) if random_seeds is not None else [42]
        baseline_list = list(baselines) if baselines is not None else list(SUPPORTED_BASELINES)
        sample_count = int(num_samples or 24)
        timing_cfg = {"warmup_steps": 2, "num_iters": 3}
        # Relax cluster threshold slightly on tiny smoke sets so Bloom rounds exercise clustering.
        bloom_cfg.min_cluster_size = min(bloom_cfg.min_cluster_size, 3)
        bloom_cfg.audit_sample_size = min(bloom_cfg.audit_sample_size, 6)
        bloom_cfg.max_rounds = min(bloom_cfg.max_rounds, 4)
    else:
        k_list = list(k_seeds_list or cfg_dict.get("k_seeds", [1, 3, 5, 10]))
        seed_list = list(random_seeds or cfg_dict.get("random_seeds", [42, 43, 44, 45, 46]))
        baseline_list = list(baselines or cfg_dict.get("baselines", list(SUPPORTED_BASELINES)))
        sample_count = int(num_samples or 60)
        timing_cfg = cfg_dict.get("timing", {"warmup_steps": 5, "num_iters": 20})

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    asset_dir = Path(assets_dir)
    asset_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build task + synthetic evaluation dataset (or local synthetic benchmark fixture).
    if task_name == "image_cls":
        samples, _, ground_truth, synthetic_images = build_synthetic_smoke_dataset(
            task_name="image_cls",
            label_mode=mode,
            num_samples=sample_count,
            seed=seed_list[0],
        )
        backbone = TinySyntheticViT(image_size=32, patch_size=8, embed_dim=64)
        task = ImageClassificationTask(
            label_mode=mode,
            backbone=backbone,
            backbone_name="TinySyntheticViT",
            image_size=(32, 32),
            batch_size=min(16, sample_count),
            device=hw.device,
            amp_dtype=hw.amp_dtype,
            synthetic_images=synthetic_images,
            allow_synthetic_fallback=True,
        )
        adapt_cfg.vision.patch_size = 8
        timing_inputs: Any = torch.randn(4, 3, 32, 32)
        embeddings, sample_ids = task.featurize(samples, synthetic_images=synthetic_images)
    elif task_name == "text_cls":
        samples, _, ground_truth, synthetic_images = build_synthetic_smoke_dataset(
            task_name="text_cls",
            label_mode=mode,
            num_samples=sample_count,
            seed=seed_list[0],
        )
        backbone = TinySyntheticTextEncoder(vocab_size=256, embed_dim=64, max_length=64)
        task = TextClassificationTask(
            label_mode=mode,
            backbone=backbone,
            backbone_name="TinySyntheticTextEncoder",
            max_length=64,
            batch_size=min(16, sample_count),
            device=hw.device,
            amp_dtype=hw.amp_dtype,
        )
        timing_inputs = {
            "input_ids": torch.randint(0, 256, (4, 32), dtype=torch.long),
            "attention_mask": torch.ones((4, 32), dtype=torch.long),
        }
        embeddings, sample_ids = task.featurize(samples)
    else:
        raise ValueError(f"Unsupported task_name '{task_name}'. Expected 'image_cls' or 'text_cls'.")

    # 2. Measure step latency & peak VRAM (Train & Inference separated).
    timing_metrics = measure_step_latency_and_vram(
        backbone,
        timing_inputs,
        device=hw.device,
        amp_dtype=hw.amp_dtype,
        warmup_steps=int(timing_cfg.get("warmup_steps", 5)),
        num_iters=int(timing_cfg.get("num_iters", 20)),
    )

    # 3. Run baselines B0-B8 across k_seeds and random_seeds.
    runner = BaselineRunner(label_mode=mode, bloom_cfg=bloom_cfg, adapt_cfg=adapt_cfg)
    raw_rows: list[dict[str, Any]] = []

    for k in k_list:
        for seed in seed_list:
            seed_everything(int(seed))
            k_seeds_map = sample_k_seeds(sample_ids, ground_truth, k=int(k), seed=int(seed), label_mode=mode)
            results = runner.run_all(
                embeddings=embeddings,
                sample_ids=sample_ids,
                ground_truth=ground_truth,
                seed_labels=k_seeds_map,
                baselines=baseline_list,
                task=task,
                samples=samples,
                synthetic_images=synthetic_images,
                seed=int(seed),
                smoke_test=smoke_test,
            )
            for res in results:
                m = res["metrics"]
                raw_rows.append(
                    {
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
                        "auto_count": int(m["auto_count"]),
                        "unknown_count": int(m["unknown_count"]),
                        "human_cost": int(res["human_cost"]),
                        "cost_curve_auc": float(res["cost_curve_auc"]),
                        "latency_ms": float(res["latency_ms"]),
                        "throughput_samples_per_sec": float(res["throughput_samples_per_sec"]),
                        "peak_vram_mb": float(max(res["peak_vram_mb"], timing_metrics["peak_vram_mb"])),
                    }
                )

    raw_df = pd.DataFrame(raw_rows)
    summary_df = _aggregate_summary(raw_df)

    raw_csv_path = out_dir / "benchmark_raw.csv"
    summary_csv_path = out_dir / "benchmark_summary.csv"
    summary_json_path = out_dir / "benchmark_summary.json"
    timing_json_path = out_dir / "timing_vram.json"

    raw_df.to_csv(raw_csv_path, index=False)
    summary_df.to_csv(summary_csv_path, index=False)
    summary_json_path.write_text(
        json.dumps(summary_df.to_dict(orient="records"), indent=2),
        encoding="utf-8",
    )
    timing_json_path.write_text(json.dumps(timing_metrics, indent=2), encoding="utf-8")

    # 4. Run optional ablation study.
    ablation_df = pd.DataFrame()
    ablation_csv_path: Path | None = None
    if run_ablation_study:
        first_k = k_list[0]
        first_seed = seed_list[0]
        ablation_seeds = sample_k_seeds(
            sample_ids, ground_truth, k=int(first_k), seed=int(first_seed), label_mode=mode
        )
        ablation_df = run_ablation(
            embeddings=embeddings,
            sample_ids=sample_ids,
            ground_truth=ground_truth,
            seed_labels=ablation_seeds,
            task_name=task_name,
            label_mode=mode,
            bloom_cfg=bloom_cfg,
            adapt_cfg=adapt_cfg,
            ablation_grid=cfg_dict.get("ablation_grid"),
            task=task,
            samples=samples,
            synthetic_images=synthetic_images,
            seed=int(first_seed),
            k_seeds=int(first_k),
            smoke_test=smoke_test,
        )
        ablation_csv_path = out_dir / "ablation_results.csv"
        ablation_df.to_csv(ablation_csv_path, index=False)

    # 5. Plot benchmark comparison chart into Assets/.
    plot_path = plot_benchmark_comparison(raw_df, save_path=asset_dir / "benchmark_comparison.png")

    return {
        "hardware": hw.device,
        "raw_df": raw_df,
        "summary_df": summary_df,
        "ablation_df": ablation_df,
        "timing_vram": timing_metrics,
        "artifacts": {
            "raw_csv": str(raw_csv_path),
            "summary_csv": str(summary_csv_path),
            "summary_json": str(summary_json_path),
            "timing_json": str(timing_json_path),
            "ablation_csv": str(ablation_csv_path) if ablation_csv_path else None,
            "benchmark_plot": str(plot_path),
        },
    }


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
        default="single_label",
        choices=["single_label", "multi_label"],
        help="Classification label mode.",
    )
    parser.add_argument("--smoke-test", action="store_true", help="Run fast synthetic CPU smoke benchmark.")
    parser.add_argument("--no-ablation", action="store_true", help="Skip ablation sweep.")
    parser.add_argument("--output-dir", type=str, default="Docs/Results", help="Directory for CSV/JSON outputs.")
    parser.add_argument("--assets-dir", type=str, default="Assets", help="Directory for matplotlib plots.")
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = run_benchmark(
        task_name=args.task,
        label_mode=args.label_mode,
        config_path=args.config,
        run_ablation_study=not args.no_ablation,
        output_dir=args.output_dir,
        assets_dir=args.assets_dir,
        smoke_test=bool(args.smoke_test),
    )
    print(
        json.dumps(
            {
                "hardware": result["hardware"],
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
