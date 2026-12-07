"""Command-line interface and end-to-end pipeline runners for Sproutly."""

from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import inspect
import json
import sqlite3
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np
import torch

from Sproutly.Core.hardware import HardwareProfile, detect_hardware, resolve_amp_dtype
from Sproutly.Core.schemas import (
    AdaptConfig,
    BloomConfig,
    LabelAssignment,
    LabelMode,
    RoundSummary,
    SampleRecord,
    TaskType,
)
from Sproutly.Core.session import SessionStore
from Sproutly.Data.exporters import export_predictions
from Sproutly.Data.importers import import_image_folder, import_tabular, parse_labels
from Sproutly.Engine.bloom_loop import PrototypeBank
from Sproutly.Engine.evaluator import compute_cost_curve_auc, evaluate_predictions
from Sproutly.Engine.oracle import InteractiveCallbackAuditor, OracleAuditor
from Sproutly.Modules.bloom_ops import (
    select_candidates_multi_label,
    select_candidates_single_label,
)
from Sproutly.Tasks.image_cls import ImageClassificationTask
from Sproutly.Tasks.text_cls import TextClassificationTask
from Sproutly.Utils.repro import load_yaml_config, seed_everything
from Sproutly.Utils.visualize import (
    plot_embedding_projection,
    plot_prediction_cases,
    plot_training_curves,
)

try:
    import typer

    HAS_TYPER = True
except ImportError:  # pragma: no cover - optional in minimal CPU environments
    typer = None  # type: ignore[assignment]
    HAS_TYPER = False


# ---------------------------------------------------------------------------
# Fallback CLI shim when typer is not installed
# ---------------------------------------------------------------------------
class _FallbackTyper:
    """Minimal Typer-compatible CLI wrapper backed by argparse."""

    def __init__(self, name: str = "sproutly", help: str = "", add_completion: bool = False) -> None:
        self.name = name
        self.help = help
        self._commands: dict[str, Callable[..., Any]] = {}

    def command(self, name: str | None = None) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Register a subcommand callback."""

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            cmd_name = name or fn.__name__.replace("_", "-")
            self._commands[cmd_name] = fn
            return fn

        return decorator

    def __call__(self, args: Sequence[str] | None = None) -> Any:
        parser = argparse.ArgumentParser(prog=self.name, description=self.help)
        subparsers = parser.add_subparsers(dest="command", required=True)
        for cmd_name, fn in self._commands.items():
            sub = subparsers.add_parser(cmd_name, help=(fn.__doc__ or "").strip())
            sig = inspect.signature(fn)
            for param_name, param in sig.parameters.items():
                flag = f"--{param_name.replace('_', '-')}"
                default = None if param.default is inspect.Parameter.empty else param.default
                ann = param.annotation
                if ann is bool or isinstance(default, bool):
                    sub.add_argument(
                        flag,
                        dest=param_name,
                        action="store_true" if not default else "store_false",
                        default=bool(default),
                    )
                elif ann is int or isinstance(default, int):
                    sub.add_argument(flag, dest=param_name, type=int, default=default)
                elif ann is float or isinstance(default, float):
                    sub.add_argument(flag, dest=param_name, type=float, default=default)
                else:
                    sub.add_argument(flag, dest=param_name, type=str, default=default)

        parsed = parser.parse_args(list(args) if args is not None else None)
        cmd_fn = self._commands[parsed.command]
        kwargs = {k: v for k, v in vars(parsed).items() if k != "command"}
        return cmd_fn(**kwargs)


def _create_app() -> Any:
    if HAS_TYPER and typer is not None:
        return typer.Typer(
            name="sproutly",
            help="Sproutly local-first seed-to-bloom annotation CLI.",
            add_completion=False,
        )
    return _FallbackTyper(
        name="sproutly",
        help="Sproutly local-first seed-to-bloom annotation CLI.",
    )


app = _create_app()


# ---------------------------------------------------------------------------
# Configuration, dataset, and state helpers
# ---------------------------------------------------------------------------
def _has_package(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _resolve_latest_session_id(session_db: str | Path, session_id: str | None) -> str:
    """Resolve explicit session_id or fall back to the most recent session in SQLite."""
    if session_id is not None:
        return session_id
    with sqlite3.connect(str(session_db)) as conn:
        row = conn.execute("SELECT session_id FROM sessions ORDER BY rowid DESC LIMIT 1").fetchone()
    if row is None or not row[0]:
        raise ValueError(f"No sessions found in database: {session_db}")
    return str(row[0])


def _resolve_device(device: str) -> tuple[str, HardwareProfile]:
    hw = detect_hardware()
    if device == "auto":
        return hw.device, hw
    return device, hw


def load_config_dict(config_path: str | Path | None) -> dict[str, Any]:
    """Load configuration from JSON or YAML file into a dictionary."""
    if config_path is None:
        return {}
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError(f"Config root must be a JSON object: {path}")
        return data
    return load_yaml_config(path)


def _parse_configs(
    config_dict: Mapping[str, Any],
    *,
    max_rounds: int | None = None,
    seed: int | None = None,
) -> tuple[BloomConfig, AdaptConfig]:
    bloom_raw = dict(config_dict.get("bloom", config_dict)) if config_dict else {}
    bloom_fields = set(BloomConfig.__dataclass_fields__.keys())
    bloom_kwargs = {k: v for k, v in bloom_raw.items() if k in bloom_fields}
    if max_rounds is not None:
        bloom_kwargs["max_rounds"] = int(max_rounds)
    if seed is not None:
        bloom_kwargs["seed"] = int(seed)
    bloom_cfg = BloomConfig.from_dict(bloom_kwargs)

    adapt_raw = dict(config_dict.get("adapt", config_dict)) if config_dict else {}
    adapt_keys = {"enabled", "vision", "nlp", "lora", "training", "guard"}
    adapt_kwargs = {k: v for k, v in adapt_raw.items() if k in adapt_keys}
    adapt_cfg = AdaptConfig.from_dict(adapt_kwargs)
    if seed is not None:
        adapt_cfg.training.seed = int(seed)
    return bloom_cfg, adapt_cfg


def build_synthetic_smoke_dataset(
    task_name: Literal["image_cls", "text_cls"] = "image_cls",
    label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
    num_samples: int = 12,
    seed: int = 42,
) -> tuple[
    list[SampleRecord],
    dict[str, list[str]],
    dict[str, list[str]],
    dict[str, torch.Tensor] | None,
]:
    """Generate a compact separable synthetic dataset for CPU smoke testing."""
    mode = LabelMode(label_mode)
    rng = torch.Generator().manual_seed(seed)
    half = max(2, num_samples // 2)
    total = half * 2

    samples: list[SampleRecord] = []
    ground_truth: dict[str, list[str]] = {}
    seed_labels: dict[str, list[str]] = {}
    synthetic_images: dict[str, torch.Tensor] | None = {} if task_name == "image_cls" else None

    for idx in range(total):
        is_first = idx < half
        cls_name = "class_a" if is_first else "class_b"
        sample_id = f"{'img' if task_name == 'image_cls' else 'txt'}_{idx:03d}"

        if mode == LabelMode.MULTI_LABEL and idx in (half - 1, total - 1):
            gt = ["class_a", "class_b"]
        else:
            gt = [cls_name]
        ground_truth[sample_id] = gt

        if task_name == "image_cls":
            base_val = 0.85 if is_first else -0.85
            if mode == LabelMode.MULTI_LABEL and len(gt) == 2:
                base_val = 0.0
            noise = 0.1 * torch.randn((3, 32, 32), generator=rng)
            tensor = torch.full((3, 32, 32), base_val, dtype=torch.float32) + noise
            if synthetic_images is not None:
                synthetic_images[sample_id] = tensor
            samples.append(
                SampleRecord(
                    id=sample_id,
                    uri_or_text=f"synthetic_{sample_id}.png",
                    modality="image",
                    split="train",
                )
            )
        else:
            if is_first:
                text = f"alpha sprout vision token pattern {idx}"
            else:
                text = f"omega forest label cluster signal {idx}"
            if mode == LabelMode.MULTI_LABEL and len(gt) == 2:
                text = f"alpha sprout omega forest hybrid {idx}"
            samples.append(
                SampleRecord(
                    id=sample_id,
                    uri_or_text=text,
                    modality="text",
                    split="train",
                )
            )

    # Select 2 seeds per class from the pure samples
    class_a_ids = [s.id for s in samples[:2]]
    class_b_ids = [s.id for s in samples[half : half + 2]]
    for sid in class_a_ids + class_b_ids:
        seed_labels[sid] = list(ground_truth[sid])

    return samples, seed_labels, ground_truth, synthetic_images


def _load_label_mapping(
    path: str | Path,
    *,
    label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
    id_col: str = "sample_id",
    label_col: str = "label",
    delimiter: str = ";",
) -> dict[str, list[str]]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Label file not found: {file_path}")

    suffix = file_path.suffix.lower()
    mapping: dict[str, list[str]] = {}
    if suffix == ".json":
        with file_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        if not isinstance(raw, dict):
            raise ValueError(f"JSON label mapping must be an object: {file_path}")
        for sid, val in raw.items():
            labels = parse_labels(val, label_mode=label_mode, delimiter=delimiter)
            if labels:
                mapping[str(sid)] = labels
        return mapping

    if suffix == ".jsonl":
        with file_path.open("r", encoding="utf-8") as handle:
            for idx, line in enumerate(handle):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                sid = str(row.get(id_col) or row.get("id") or f"row_{idx:05d}")
                raw_lbl = row.get(label_col) if label_col in row else row.get("labels")
                labels = parse_labels(raw_lbl, label_mode=label_mode, delimiter=delimiter)
                if labels:
                    mapping[sid] = labels
        return mapping

    if suffix == ".csv":
        with file_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for idx, row in enumerate(reader):
                sid = str(row.get(id_col) or row.get("id") or f"row_{idx:05d}")
                raw_lbl = row.get(label_col) if label_col in row else row.get("labels")
                labels = parse_labels(raw_lbl, label_mode=label_mode, delimiter=delimiter)
                if labels:
                    mapping[sid] = labels
        return mapping

    raise ValueError(f"Unsupported label file format '{suffix}': {file_path}")


def load_assignments_from_file(
    path: str | Path,
    *,
    delimiter: str = ";",
) -> dict[str, LabelAssignment]:
    """Load exported LabelAssignment records from CSV or JSONL."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Predictions file not found: {file_path}")

    rows: list[dict[str, Any]] = []
    if file_path.suffix.lower() == ".jsonl":
        with file_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
    elif file_path.suffix.lower() == ".csv":
        with file_path.open("r", encoding="utf-8", newline="") as handle:
            rows.extend(csv.DictReader(handle))
    else:
        raise ValueError(f"Unsupported predictions format: {file_path.suffix}")

    assignments: dict[str, LabelAssignment] = {}
    for idx, row in enumerate(rows):
        sid = str(row.get("sample_id") or row.get("id") or f"sample_{idx:05d}")
        raw_labels = row.get("labels", [])
        if isinstance(raw_labels, str):
            labels = [x.strip() for x in raw_labels.split(delimiter) if x.strip()]
        elif isinstance(raw_labels, list):
            labels = [str(x).strip() for x in raw_labels if str(x).strip()]
        else:
            labels = []
        status_raw = str(row.get("status") or ("auto" if labels else "unknown"))
        if status_raw not in {"seed", "auto", "reviewed", "unknown", "review_queue"}:
            status_raw = "auto" if labels else "unknown"
        assignments[sid] = LabelAssignment(
            sample_id=sid,
            labels=labels,
            source=str(row.get("source") or "loaded"),
            round_idx=int(row.get("round_idx", 0) or 0),
            confidence=float(row.get("confidence", 0.0) or 0.0),
            status=status_raw,  # type: ignore[arg-type]
        )
    return assignments


def _load_dataset_for_task(
    task_name: Literal["image_cls", "text_cls"],
    data_path: str | Path | None,
    *,
    label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
    seeds_path: str | Path | None = None,
    text_col: str = "text",
    label_col: str | None = "label",
    id_col: str | None = "id",
) -> tuple[list[SampleRecord], dict[str, list[str]], dict[str, list[str]]]:
    if data_path is None:
        raise ValueError("--data is required unless --smoke-test is specified.")
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset path not found: {path}")

    if path.is_dir():
        samples, file_labels = import_image_folder(path)
    else:
        modality: Literal["image", "text"] = "image" if task_name == "image_cls" else "text"
        samples, file_labels = import_tabular(
            path,
            text_col=text_col,
            label_col=label_col,
            id_col=id_col,
            modality=modality,
            label_mode=label_mode,
        )

    if seeds_path is not None:
        seed_labels = _load_label_mapping(seeds_path, label_mode=label_mode)
    else:
        seed_labels = dict(file_labels)
    return samples, seed_labels, dict(file_labels)


def _create_task_plugin(
    task_name: Literal["image_cls", "text_cls"],
    *,
    label_mode: LabelMode | str,
    backbone_name: str | None,
    device: str,
    amp_dtype: str,
    batch_size: int,
    synthetic_images: Mapping[str, torch.Tensor] | None = None,
    allow_synthetic_fallback: bool = False,
) -> ImageClassificationTask | TextClassificationTask:
    if task_name == "image_cls":
        return ImageClassificationTask(
            label_mode=label_mode,
            backbone_name=backbone_name or "TinySyntheticViT",
            batch_size=batch_size,
            device=device,
            amp_dtype=amp_dtype,
            pretrained=False if backbone_name in (None, "TinySyntheticViT") else True,
            synthetic_images=synthetic_images,
            allow_synthetic_fallback=allow_synthetic_fallback,
        )
    return TextClassificationTask(
        label_mode=label_mode,
        backbone_name=backbone_name or "TinySyntheticTextEncoder",
        batch_size=batch_size,
        device=device,
        amp_dtype=amp_dtype,
    )


def _build_prediction_records(
    samples: Sequence[SampleRecord],
    assignments: Mapping[str, LabelAssignment],
    ground_truth: Mapping[str, Sequence[str]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for sample in samples:
        if sample.id not in ground_truth:
            continue
        gt = sorted(ground_truth[sample.id])
        assign = assignments.get(sample.id)
        pred = sorted(assign.labels) if assign is not None else []
        conf = float(assign.confidence) if assign is not None else 0.0
        records.append(
            {
                "sample_id": sample.id,
                "content": sample.uri_or_text,
                "ground_truth": ",".join(gt),
                "prediction": ",".join(pred) if pred else "unknown",
                "confidence": conf,
                "is_correct": pred == gt,
            }
        )
    return records


def save_inference_state(
    output_dir: str | Path,
    *,
    task_name: str,
    backbone_name: str,
    label_mode: LabelMode | str,
    embeddings: torch.Tensor,
    sample_ids: Sequence[str],
    assignments: Mapping[str, LabelAssignment],
    bloom_cfg: BloomConfig,
    backbone: torch.nn.Module | None = None,
) -> tuple[Path, Path]:
    """Persist prototype tensors, optional backbone weights, and metadata for inference."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    labeled_map: dict[str, list[str]] = {}
    for sid, assign in assignments.items():
        if assign.status in ("seed", "auto", "reviewed") and assign.labels:
            labeled_map[sid] = list(assign.labels)

    bank = PrototypeBank(
        max_prototypes_per_class=bloom_cfg.max_prototypes_per_class,
        update_mode=bloom_cfg.prototype_update_mode,
        ema_momentum=bloom_cfg.ema_momentum,
    )
    if labeled_map:
        bank.init_anchors(embeddings, sample_ids, labeled_map)

    proto_tensors: dict[str, torch.Tensor] = {}
    for cls_name in bank.classes:
        proto_tensors[f"proto::{cls_name}"] = bank.get_class_prototypes(cls_name).detach().cpu()

    if backbone is not None:
        for key, tensor in backbone.state_dict().items():
            proto_tensors[f"backbone::{key}"] = tensor.detach().cpu()

    state_path = out / "infer_state.pt"
    torch.save(proto_tensors, state_path)

    meta = {
        "task": task_name,
        "backbone_name": backbone_name,
        "label_mode": LabelMode(label_mode).value,
        "classes": list(bank.classes),
        "tau_sim": float(bloom_cfg.tau_sim),
        "tau_margin": float(bloom_cfg.tau_margin),
        "has_backbone_weights": backbone is not None,
    }
    meta_path = out / "infer_meta.json"
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)

    return state_path, meta_path


def load_inference_state(state_dir_or_file: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    """Load saved prototypes, backbone weights, and metadata for batch inference."""
    target = Path(state_dir_or_file)
    if target.is_dir():
        state_path = target / "infer_state.pt"
        meta_path = target / "infer_meta.json"
    else:
        state_path = target
        meta_path = target.parent / "infer_meta.json"

    if not state_path.exists():
        raise FileNotFoundError(f"Inference state file not found: {state_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Inference metadata file not found: {meta_path}")

    raw_tensors = torch.load(state_path, map_location="cpu", weights_only=True)
    with meta_path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)

    prototypes: dict[str, torch.Tensor] = {}
    backbone_state: dict[str, torch.Tensor] = {}
    for key, tensor in raw_tensors.items():
        if key.startswith("proto::"):
            prototypes[key[len("proto::") :]] = tensor
        elif key.startswith("backbone::"):
            backbone_state[key[len("backbone::") :]] = tensor

    return prototypes, backbone_state, meta


# ---------------------------------------------------------------------------
# Reusable pipeline runners
# ---------------------------------------------------------------------------
def run_train_pipeline(
    *,
    task_name: Literal["image_cls", "text_cls"] = "image_cls",
    label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
    config_path: str | Path | None = None,
    data_path: str | Path | None = None,
    seeds_path: str | Path | None = None,
    backbone_name: str | None = None,
    adapt: bool = True,
    use_lora: bool = True,
    run_bloom: bool = True,
    output_dir: str | Path = "Outputs/train",
    assets_dir: str | Path = "Assets",
    export_format: Literal["csv", "jsonl", "folder"] = "csv",
    smoke_test: bool = False,
    visualize: bool = False,
    seed: int = 42,
    device: str = "auto",
    max_rounds: int | None = None,
    text_col: str = "text",
    label_col: str | None = "label",
    id_col: str | None = "id",
) -> dict[str, Any]:
    """Execute end-to-end training: DataLoader -> Adapt -> Checkpoint -> Featurize -> Bloom -> Export."""
    seed_everything(seed)
    resolved_device, hw_profile = _resolve_device(device)
    if smoke_test:
        resolved_device = "cpu"

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cfg_dict = load_config_dict(config_path)
    bloom_cfg, adapt_cfg = _parse_configs(cfg_dict, max_rounds=max_rounds, seed=seed)

    synthetic_images: dict[str, torch.Tensor] | None = None
    if smoke_test:
        samples, seed_labels, ground_truth, synthetic_images = build_synthetic_smoke_dataset(
            task_name=task_name,
            label_mode=label_mode,
            seed=seed,
        )
        effective_backbone = backbone_name or (
            "TinySyntheticViT" if task_name == "image_cls" else "TinySyntheticTextEncoder"
        )
        effective_batch_size = min(6, len(samples))
        allow_synth_fallback = True
    else:
        samples, seed_labels, ground_truth = _load_dataset_for_task(
            task_name,
            data_path,
            label_mode=label_mode,
            seeds_path=seeds_path,
            text_col=text_col,
            label_col=label_col,
            id_col=id_col,
        )
        effective_backbone = backbone_name or (
            "TinySyntheticViT" if task_name == "image_cls" else "TinySyntheticTextEncoder"
        )
        effective_batch_size = adapt_cfg.training.batch_size
        allow_synth_fallback = False

    task = _create_task_plugin(
        task_name,
        label_mode=label_mode,
        backbone_name=effective_backbone,
        device=resolved_device,
        amp_dtype=adapt_cfg.training.amp_dtype,
        batch_size=effective_batch_size,
        synthetic_images=synthetic_images,
        allow_synthetic_fallback=allow_synth_fallback,
    )

    adapt_result: dict[str, Any] | None = None
    actual_use_lora = bool(use_lora and _has_package("peft"))
    if adapt:
        adapt_result = task.adapt(
            samples,
            adapt_cfg=adapt_cfg,
            use_lora=actual_use_lora,
            checkpoint_dir=ckpt_dir,
            smoke_test=smoke_test,
        )
        ckpt_path = (adapt_result.get("train_result") or {}).get("checkpoint_path")
        if ckpt_path and Path(ckpt_path).exists():
            # Verify saved checkpoint payload contains full resume state without mutating rollback state
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            required_keys = {"model", "optimizer", "scheduler", "rng_state"}
            has_keys = required_keys.issubset(payload.keys())
            all_finite = all(
                torch.isfinite(v).all().item()
                for v in payload.get("model", {}).values()
                if isinstance(v, torch.Tensor)
            )
            adapt_result["checkpoint_verified"] = bool(has_keys and all_finite)

    embeddings, sample_ids = task.featurize(samples, use_cache=False)
    if not torch.isfinite(embeddings).all():
        raise ValueError("Extracted embeddings contain NaN or Inf values.")

    propose_result: dict[str, Any] = {}
    exported_path: Path | None = None
    session_db_path = out_dir / "session.db"

    if run_bloom:
        if not seed_labels:
            raise ValueError("Seed labels are required to run the Bloom loop.")
        session = SessionStore(session_db_path)
        task_enum = TaskType.IMAGE_CLS if task_name == "image_cls" else TaskType.TEXT_CLS
        session.create_session(task_type=task_enum, label_mode=label_mode, config=bloom_cfg)

        if ground_truth:
            auditor = OracleAuditor(
                ground_truth=ground_truth,
                sample_size=bloom_cfg.audit_sample_size,
                boundary_ratio=bloom_cfg.audit_boundary_ratio,
                seed=seed,
            )
        else:
            auditor = InteractiveCallbackAuditor(
                sample_size=bloom_cfg.audit_sample_size,
                boundary_ratio=bloom_cfg.audit_boundary_ratio,
                seed=seed,
            )

        propose_result = task.propose(
            embeddings,
            sample_ids,
            seed_labels,
            auditor=auditor,
            bloom_cfg=bloom_cfg,
            session=session,
        )
        session.close()
        assignments: dict[str, LabelAssignment] = propose_result["assignments"]
        exported_path = task.export(samples, assignments, out_dir, fmt=export_format)
        state_path, meta_path = save_inference_state(
            out_dir,
            task_name=task_name,
            backbone_name=effective_backbone,
            label_mode=label_mode,
            embeddings=embeddings,
            sample_ids=sample_ids,
            assignments=assignments,
            bloom_cfg=bloom_cfg,
            backbone=task.backbone if isinstance(task.backbone, torch.nn.Module) else None,
        )
    else:
        assignments = {}
        state_path = out_dir / "infer_state.pt"
        meta_path = out_dir / "infer_meta.json"

    eval_metrics: dict[str, float] | None = None
    if assignments and ground_truth:
        eval_metrics = evaluate_predictions(assignments, ground_truth, label_mode=label_mode)
        metrics_path = out_dir / "metrics.json"
        with metrics_path.open("w", encoding="utf-8") as handle:
            json.dump(eval_metrics, handle, indent=2)

    plot_paths: dict[str, str] = {}
    if visualize:
        vis_dir = Path(assets_dir)
        vis_dir.mkdir(parents=True, exist_ok=True)
        if adapt_result and adapt_result.get("train_result"):
            tr = adapt_result["train_result"]
            history = {
                "step_losses": [float(x) for x in tr.get("step_losses", [])],
                "grad_norms": [float(x) for x in tr.get("grad_norms", [])],
            }
            if history["step_losses"]:
                p_curve = plot_training_curves(history, vis_dir / "training_curves.png")
                plot_paths["training_curves"] = str(p_curve)

        vis_labels = [
            (assignments[sid].labels[0] if sid in assignments and assignments[sid].labels else "unknown")
            for sid in sample_ids
        ]
        anchor_mask = [sid in seed_labels for sid in sample_ids]
        p_proj = plot_embedding_projection(
            embeddings,
            vis_labels,
            method="umap",
            save_path=vis_dir / "embedding_projection.png",
            seed=seed,
            anchor_mask=anchor_mask,
        )
        plot_paths["embedding_projection"] = str(p_proj)

        if assignments and ground_truth:
            records = _build_prediction_records(samples, assignments, ground_truth)
            if records:
                p_cases = plot_prediction_cases(records, vis_dir / "prediction_cases.png")
                plot_paths["prediction_cases"] = str(p_cases)

    return {
        "task": task_name,
        "device": resolved_device,
        "hardware": hw_profile.recommended_preset,
        "num_samples": len(samples),
        "embeddings_shape": tuple(embeddings.shape),
        "embeddings_dtype": str(embeddings.dtype),
        "adapt_result": adapt_result,
        "bloom_result": propose_result,
        "metrics": eval_metrics,
        "exported_path": str(exported_path) if exported_path else None,
        "session_db": str(session_db_path) if run_bloom else None,
        "infer_state": str(state_path) if run_bloom else None,
        "infer_meta": str(meta_path) if run_bloom else None,
        "plots": plot_paths,
    }


def run_eval_pipeline(
    *,
    config_path: str | Path | None = None,
    session_db: str | Path | None = None,
    session_id: str | None = None,
    predictions_path: str | Path | None = None,
    ground_truth_path: str | Path | None = None,
    label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
    embeddings_path: str | Path | None = None,
    history_path: str | Path | None = None,
    output_dir: str | Path = "Outputs/eval",
    assets_dir: str | Path = "Assets",
    visualize: bool = False,
    smoke_test: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate predictions from a session or exported file and optionally generate charts."""
    seed_everything(seed)
    _ = load_config_dict(config_path)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    round_summaries: list[RoundSummary] = []
    embeddings: torch.Tensor | None = None
    history: dict[str, list[float]] | None = None
    samples: list[SampleRecord] = []

    if smoke_test:
        samples, seed_labels, ground_truth, syn = build_synthetic_smoke_dataset(
            task_name="image_cls",
            label_mode=label_mode,
            seed=seed,
        )
        task = ImageClassificationTask(
            label_mode=label_mode,
            synthetic_images=syn,
            allow_synthetic_fallback=True,
        )
        embeddings, sample_ids = task.featurize(samples, use_cache=False)
        auditor = OracleAuditor(ground_truth=ground_truth, sample_size=4, seed=seed)
        bloom_cfg = BloomConfig(max_rounds=3, min_cluster_size=3, seed=seed)
        propose_res = task.propose(embeddings, sample_ids, seed_labels, auditor=auditor, bloom_cfg=bloom_cfg)
        assignments = propose_res["assignments"]
        round_summaries = propose_res["rounds"]
        history = {"step_losses": [0.9, 0.6, 0.4], "grad_norms": [1.1, 0.8, 0.5]}
    else:
        if session_db is not None:
            resolved_sid = _resolve_latest_session_id(session_db, session_id)
            store = SessionStore(session_db)
            try:
                assignments = store.get_current_assignments(session_id=resolved_sid)
                round_summaries = store.get_round_summaries(session_id=resolved_sid)
            finally:
                store.close()
        elif predictions_path is not None:
            assignments = load_assignments_from_file(predictions_path)
        else:
            raise ValueError("Provide either --session-db or --predictions unless --smoke-test is set.")

        if ground_truth_path is None:
            raise ValueError("--ground-truth is required unless --smoke-test is set.")
        ground_truth = _load_label_mapping(ground_truth_path, label_mode=label_mode)
        samples = [
            SampleRecord(id=sid, uri_or_text=sid, modality="text")
            for sid in sorted(set(assignments.keys()) | set(ground_truth.keys()))
        ]

        if embeddings_path is not None:
            emb_file = Path(embeddings_path)
            if emb_file.suffix.lower() == ".pt":
                loaded = torch.load(emb_file, map_location="cpu", weights_only=True)
                embeddings = loaded if isinstance(loaded, torch.Tensor) else loaded["embeddings"]
            elif emb_file.suffix.lower() == ".npy":
                embeddings = torch.from_numpy(np.load(emb_file)).float()
            else:
                raise ValueError(f"Unsupported embeddings file format: {emb_file.suffix}")

        if history_path is not None:
            with Path(history_path).open("r", encoding="utf-8") as handle:
                history = json.load(handle)

    metrics = evaluate_predictions(assignments, ground_truth, label_mode=label_mode)
    if round_summaries:
        costs = [max(1, (i + 1) * 4) for i in range(len(round_summaries))]
        accs = [min(1.0, max(0.0, r.coverage * metrics["accuracy"])) for r in round_summaries]
        metrics["cost_curve_auc"] = float(compute_cost_curve_auc(costs, accs))

    metrics_file = out_dir / "eval_metrics.json"
    with metrics_file.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    plot_paths: dict[str, str] = {}
    if visualize:
        vis_dir = Path(assets_dir)
        vis_dir.mkdir(parents=True, exist_ok=True)
        if history and history.get("step_losses"):
            p_curve = plot_training_curves(history, vis_dir / "training_curves.png")
            plot_paths["training_curves"] = str(p_curve)

        if embeddings is not None and embeddings.shape[0] >= 2:
            ordered_ids = [s.id for s in samples[: embeddings.shape[0]]]
            vis_labels = [
                (assignments[sid].labels[0] if sid in assignments and assignments[sid].labels else "unknown")
                for sid in ordered_ids
            ]
            p_proj = plot_embedding_projection(
                embeddings,
                vis_labels,
                method="umap",
                save_path=vis_dir / "embedding_projection.png",
                seed=seed,
            )
            plot_paths["embedding_projection"] = str(p_proj)

        records = _build_prediction_records(samples, assignments, ground_truth)
        if records:
            p_cases = plot_prediction_cases(records, vis_dir / "prediction_cases.png")
            plot_paths["prediction_cases"] = str(p_cases)

    return {
        "metrics": metrics,
        "metrics_file": str(metrics_file),
        "plots": plot_paths,
        "num_evaluated": len(assignments),
    }


@torch.inference_mode()
def run_infer_pipeline(
    *,
    config_path: str | Path | None = None,
    state_path: str | Path | None = None,
    task_name: Literal["image_cls", "text_cls"] | None = None,
    label_mode: LabelMode | str | None = None,
    data_path: str | Path | None = None,
    output_dir: str | Path = "Outputs/infer",
    assets_dir: str | Path = "Assets",
    export_format: Literal["csv", "jsonl", "folder"] = "csv",
    batch_size: int = 16,
    device: str = "auto",
    visualize: bool = False,
    smoke_test: bool = False,
    seed: int = 42,
    text_col: str = "text",
    id_col: str | None = "id",
) -> dict[str, Any]:
    """Run @torch.inference_mode() batch prediction from saved prototypes and backbone."""
    seed_everything(seed)
    resolved_device, _ = _resolve_device(device)
    if smoke_test:
        resolved_device = "cpu"

    cfg_dict = load_config_dict(config_path)
    bloom_cfg, adapt_cfg = _parse_configs(cfg_dict, seed=seed)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    synthetic_images: dict[str, torch.Tensor] | None = None
    if smoke_test:
        eff_task: Literal["image_cls", "text_cls"] = task_name or "image_cls"
        eff_mode = LabelMode(label_mode or LabelMode.SINGLE_LABEL)
        samples, seed_labels, _, synthetic_images = build_synthetic_smoke_dataset(
            task_name=eff_task,
            label_mode=eff_mode,
            seed=seed,
        )
        ref_task = _create_task_plugin(
            eff_task,
            label_mode=eff_mode,
            backbone_name=None,
            device=resolved_device,
            amp_dtype="fp32",
            batch_size=min(6, len(samples)),
            synthetic_images=synthetic_images,
            allow_synthetic_fallback=True,
        )
        ref_emb, ref_ids = ref_task.featurize(samples, use_cache=False)
        seed_assigns = {
            sid: LabelAssignment(
                sample_id=sid,
                labels=lbls,
                source="seed",
                round_idx=0,
                confidence=1.0,
                status="seed",
            )
            for sid, lbls in seed_labels.items()
        }
        state_file, _ = save_inference_state(
            out_dir,
            task_name=eff_task,
            backbone_name="TinySyntheticViT" if eff_task == "image_cls" else "TinySyntheticTextEncoder",
            label_mode=eff_mode,
            embeddings=ref_emb,
            sample_ids=ref_ids,
            assignments=seed_assigns,
            bloom_cfg=bloom_cfg,
            backbone=ref_task.backbone if isinstance(ref_task.backbone, torch.nn.Module) else None,
        )
        prototypes, backbone_state, meta = load_inference_state(state_file)
        infer_samples = samples
    else:
        if state_path is None:
            raise ValueError("--state-path is required unless --smoke-test is set.")
        prototypes, backbone_state, meta = load_inference_state(state_path)
        eff_task = task_name or meta["task"]  # type: ignore[assignment]
        eff_mode = LabelMode(label_mode or meta["label_mode"])
        infer_samples, _, _ = _load_dataset_for_task(
            eff_task,
            data_path,
            label_mode=eff_mode,
            text_col=text_col,
            label_col=None,
            id_col=id_col,
        )

    task = _create_task_plugin(
        eff_task,
        label_mode=eff_mode,
        backbone_name=meta.get("backbone_name"),
        device=resolved_device,
        amp_dtype=adapt_cfg.training.amp_dtype,
        batch_size=batch_size,
        synthetic_images=synthetic_images,
        allow_synthetic_fallback=smoke_test,
    )
    if isinstance(task.backbone, torch.nn.Module):
        if backbone_state:
            task.backbone.load_state_dict(backbone_state, strict=False)
        task.backbone.eval()

    amp_torch_dtype = resolve_amp_dtype(adapt_cfg.training.amp_dtype, resolved_device)
    amp_ctx = (
        torch.amp.autocast(
            device_type="cuda" if resolved_device.startswith("cuda") else "cpu",
            dtype=amp_torch_dtype,
        )
        if amp_torch_dtype is not None
        else contextlib.nullcontext()
    )
    with amp_ctx:
        embeddings, sample_ids = task.featurize(infer_samples, use_cache=False)

    bank = PrototypeBank(
        max_prototypes_per_class=bloom_cfg.max_prototypes_per_class,
        update_mode=bloom_cfg.prototype_update_mode,
        ema_momentum=bloom_cfg.ema_momentum,
    )
    proto_vecs: list[torch.Tensor] = []
    proto_ids: list[str] = []
    proto_seed_labels: dict[str, list[str]] = {}
    proto_idx = 0
    for cls_name, proto_tensor in prototypes.items():
        if proto_tensor.ndim == 1:
            proto_tensor = proto_tensor.unsqueeze(0)
        for row in proto_tensor:
            pid = f"__proto_{proto_idx}__"
            proto_vecs.append(row.to(dtype=torch.float32))
            proto_ids.append(pid)
            proto_seed_labels[pid] = [cls_name]
            proto_idx += 1

    if not proto_vecs:
        raise ValueError("Loaded inference state contains no class prototypes.")
    bank.init_anchors(torch.stack(proto_vecs, dim=0), proto_ids, proto_seed_labels)

    scores = bank.compute_class_scores(embeddings)
    tau_sim = float(meta.get("tau_sim", bloom_cfg.tau_sim))
    tau_margin = float(meta.get("tau_margin", bloom_cfg.tau_margin))

    def _clamp_conf(val: float) -> float:
        return max(0.0, min(1.0, float(val)))

    assignments: dict[str, LabelAssignment] = {}
    if eff_mode == LabelMode.SINGLE_LABEL:
        accepted, pred_idx, conf = select_candidates_single_label(scores, tau_sim=tau_sim, tau_margin=tau_margin)
        for row_idx, sid in enumerate(sample_ids):
            score_conf = _clamp_conf(conf[row_idx].item())
            if bool(accepted[row_idx].item()):
                cls_label = bank.classes[int(pred_idx[row_idx].item())]
                assignments[sid] = LabelAssignment(
                    sample_id=sid,
                    labels=[cls_label],
                    source="infer",
                    round_idx=0,
                    confidence=score_conf,
                    status="auto",
                )
            else:
                assignments[sid] = LabelAssignment(
                    sample_id=sid,
                    labels=[],
                    source="infer",
                    round_idx=0,
                    confidence=score_conf,
                    status="unknown",
                )
    else:
        accepted_m, pred_m, conf_m = select_candidates_multi_label(scores, tau_sim=tau_sim, tau_margin=tau_margin)
        for row_idx, sid in enumerate(sample_ids):
            pos_cols = [
                c for c in range(len(bank.classes)) if bool((accepted_m[row_idx, c] & pred_m[row_idx, c]).item())
            ]
            if pos_cols:
                lbls = [bank.classes[c] for c in pos_cols]
                mean_conf = _clamp_conf(conf_m[row_idx, pos_cols].mean().item())
                assignments[sid] = LabelAssignment(
                    sample_id=sid,
                    labels=lbls,
                    source="infer",
                    round_idx=0,
                    confidence=mean_conf,
                    status="auto",
                )
            else:
                assignments[sid] = LabelAssignment(
                    sample_id=sid,
                    labels=[],
                    source="infer",
                    round_idx=0,
                    confidence=_clamp_conf(conf_m[row_idx].max().item()),
                    status="unknown",
                )

    exported_path = export_predictions(infer_samples, assignments, out_dir, fmt=export_format)

    plot_paths: dict[str, str] = {}
    if visualize and embeddings.shape[0] >= 2:
        vis_dir = Path(assets_dir)
        vis_dir.mkdir(parents=True, exist_ok=True)
        pred_labels = [
            (assignments[sid].labels[0] if assignments[sid].labels else "unknown")
            for sid in sample_ids
        ]
        p_proj = plot_embedding_projection(
            embeddings,
            pred_labels,
            method="umap",
            save_path=vis_dir / "infer_projection.png",
            seed=seed,
        )
        plot_paths["infer_projection"] = str(p_proj)

    accepted_count = sum(1 for a in assignments.values() if a.status == "auto")
    return {
        "task": eff_task,
        "label_mode": eff_mode.value,
        "num_samples": len(sample_ids),
        "accepted_count": accepted_count,
        "unknown_count": len(sample_ids) - accepted_count,
        "embeddings_shape": tuple(embeddings.shape),
        "embeddings_dtype": str(embeddings.dtype),
        "exported_path": str(exported_path),
        "plots": plot_paths,
    }


def run_export_pipeline(
    *,
    session_db: str | Path,
    output_dir: str | Path,
    task_name: Literal["image_cls", "text_cls"] = "image_cls",
    data_path: str | Path | None = None,
    session_id: str | None = None,
    fmt: Literal["csv", "jsonl", "folder"] = "csv",
) -> Path:
    """Export current assignments from a SessionStore SQLite database."""
    resolved_sid = _resolve_latest_session_id(session_db, session_id)
    store = SessionStore(session_db)
    try:
        assignments = store.get_current_assignments(session_id=resolved_sid)
    finally:
        store.close()
    if data_path is not None:
        samples, _, _ = _load_dataset_for_task(task_name, data_path)
    else:
        modality: Literal["image", "text"] = "image" if task_name == "image_cls" else "text"
        samples = [
            SampleRecord(id=sid, uri_or_text=sid, modality=modality)
            for sid in sorted(assignments.keys())
        ]
    return export_predictions(samples, assignments, output_dir, fmt=fmt)


# ---------------------------------------------------------------------------
# CLI Commands (Typer or fallback argparse)
# ---------------------------------------------------------------------------
@app.command("init")
def cmd_init(
    workspace: str = ".",
) -> None:
    """Initialize output directories and inspect local hardware profile."""
    root = Path(workspace)
    for sub in ("Assets", "Docs/Results", "Outputs"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    hw = detect_hardware()
    print(
        f"Sproutly initialized at {root.resolve()} | "
        f"device={hw.device} preset={hw.recommended_preset} "
        f"ram_gb={hw.ram_gb:.1f} vram_gb={hw.vram_gb:.1f}"
    )


@app.command("adapt")
def cmd_adapt(
    task: str = "image_cls",
    config: str | None = None,
    data: str | None = None,
    backbone: str | None = None,
    output_dir: str = "Outputs/adapt",
    assets_dir: str = "Assets",
    no_lora: bool = False,
    smoke_test: bool = False,
    visualize: bool = False,
    seed: int = 42,
    device: str = "auto",
) -> None:
    """Run unsupervised domain adaptation (SimMIM/MAE or MLM/SimCSE/TSDAE) with AdaptGuard."""
    result = run_train_pipeline(
        task_name=task,  # type: ignore[arg-type]
        config_path=config,
        data_path=data,
        backbone_name=backbone,
        adapt=True,
        use_lora=not no_lora,
        run_bloom=False,
        output_dir=output_dir,
        assets_dir=assets_dir,
        smoke_test=smoke_test,
        visualize=visualize,
        seed=seed,
        device=device,
    )
    adapt_res = result.get("adapt_result") or {}
    print(
        f"Adapt completed | task={task} adapted={adapt_res.get('adapted')} "
        f"rolled_back={adapt_res.get('rolled_back')} reason={adapt_res.get('reason')}"
    )


@app.command("bloom")
def cmd_bloom(
    task: str = "image_cls",
    label_mode: str = "single_label",
    config: str | None = None,
    data: str | None = None,
    seeds: str | None = None,
    backbone: str | None = None,
    adapt: bool = False,
    no_lora: bool = False,
    output_dir: str = "Outputs/bloom",
    assets_dir: str = "Assets",
    export_format: str = "csv",
    smoke_test: bool = False,
    visualize: bool = False,
    seed: int = 42,
    device: str = "auto",
) -> None:
    """Run iterative Bloom expansion and export labeled outputs."""
    result = run_train_pipeline(
        task_name=task,  # type: ignore[arg-type]
        label_mode=label_mode,
        config_path=config,
        data_path=data,
        seeds_path=seeds,
        backbone_name=backbone,
        adapt=adapt,
        use_lora=not no_lora,
        run_bloom=True,
        output_dir=output_dir,
        assets_dir=assets_dir,
        export_format=export_format,  # type: ignore[arg-type]
        smoke_test=smoke_test,
        visualize=visualize,
        seed=seed,
        device=device,
    )
    bloom_res = result.get("bloom_result") or {}
    print(
        f"Bloom completed | task={task} coverage={bloom_res.get('coverage', 0.0):.3f} "
        f"exported={result.get('exported_path')}"
    )


@app.command("eval")
def cmd_eval(
    config: str | None = None,
    session_db: str | None = None,
    session_id: str | None = None,
    predictions: str | None = None,
    ground_truth: str | None = None,
    label_mode: str = "single_label",
    output_dir: str = "Outputs/eval",
    assets_dir: str = "Assets",
    visualize: bool = False,
    smoke_test: bool = False,
    seed: int = 42,
) -> None:
    """Evaluate predictions against ground truth and optionally generate plots."""
    result = run_eval_pipeline(
        config_path=config,
        session_db=session_db,
        session_id=session_id,
        predictions_path=predictions,
        ground_truth_path=ground_truth,
        label_mode=label_mode,
        output_dir=output_dir,
        assets_dir=assets_dir,
        visualize=visualize,
        smoke_test=smoke_test,
        seed=seed,
    )
    print(f"Eval completed | metrics={result['metrics']} saved={result['metrics_file']}")


@app.command("export")
def cmd_export(
    session_db: str = "",
    output_dir: str = "Outputs/export",
    task: str = "image_cls",
    data: str | None = None,
    session_id: str | None = None,
    fmt: str = "csv",
) -> None:
    """Export predictions from a saved SQLite session database."""
    if not session_db:
        raise ValueError("--session-db is required.")
    out_path = run_export_pipeline(
        session_db=session_db,
        output_dir=output_dir,
        task_name=task,  # type: ignore[arg-type]
        data_path=data,
        session_id=session_id,
        fmt=fmt,  # type: ignore[arg-type]
    )
    print(f"Exported predictions to {out_path}")


@app.command("ui")
def cmd_ui(
    session_dir: str | None = None,
    server_port: int = 7860,
    share: bool = False,
) -> None:
    """Launch the minimal Gradio interactive labeling UI."""
    try:
        from Sproutly.Ui.gradio_app import launch_app
    except ImportError as exc:
        raise ImportError(
            "Sproutly UI requires the optional [ui] dependencies. Install with `pip install sproutly[ui]`."
        ) from exc
    launch_app(session_dir=Path(session_dir) if session_dir else None, server_port=server_port, share=share)


if __name__ == "__main__":
    app()
