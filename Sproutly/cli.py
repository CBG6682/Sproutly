"""Command-line interface and end-to-end pipeline runners for Sproutly."""

from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import inspect
import json
import math
import random
import re
import sqlite3
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np
import torch

from Sproutly.Core.hardware import HardwareProfile, detect_hardware, resolve_amp_dtype
from Sproutly.Core.schemas import (
    BloomConfig,
    LabelAssignment,
    LabelMode,
    RoundSummary,
    SampleRecord,
    TaskType,
)
from Sproutly.Core.session import SessionStore
from Sproutly.Data.exporters import export_filtered_dataset, export_predictions
from Sproutly.Data.importers import (
    default_hf_cache_dir,
    import_hf_dataset,
    import_image_folder,
    import_tabular,
    parse_labels,
)
from Sproutly.Engine.bloom_loop import PrototypeBank, SecondaryLinearProbe
from Sproutly.Engine.evaluator import compute_cost_curve_auc, evaluate_predictions
from Sproutly.Engine.oracle import InteractiveCallbackAuditor, OracleAuditor
from Sproutly.Models.text_backbone import TinySyntheticTextEncoder
from Sproutly.Models.vision_backbone import TinySyntheticViT
from Sproutly.Modules.bloom_ops import (
    blend_proto_and_probe_scores,
    center_and_normalize_fp32,
    concat_ensemble_embeddings,
    fuse_ensemble_scores,
    select_candidates_multi_label,
    select_candidates_single_label,
)
from Sproutly.Tasks.image_cls import ImageClassificationTask
from Sproutly.Tasks.text_cls import TextClassificationTask
from Sproutly.Utils.hf_hub import HFHubManager
from Sproutly.Utils.repro import load_yaml_config, seed_everything
from Sproutly.Utils.secrets import get_hf_token
from Sproutly.Utils.visualize import (
    plot_bloom_curves,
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
                ann_str = str(ann) if ann is not inspect.Parameter.empty else ""
                if ann is bool or isinstance(default, bool) or ann_str == "bool":
                    sub.add_argument(
                        flag,
                        dest=param_name,
                        action="store_true" if not default else "store_false",
                        default=bool(default),
                    )
                elif ann is int or isinstance(default, int) or ann_str in ("int", "int | None"):
                    sub.add_argument(flag, dest=param_name, type=int, default=default)
                elif ann is float or isinstance(default, float) or ann_str in ("float", "float | None"):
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
DEFAULT_DB_NAME: str = "session.db"


def _has_package(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _validate_db_name(db_name: str) -> str:
    cleaned = Path(db_name.strip()).name if db_name and db_name.strip() else ""
    if not cleaned or cleaned in (".", ".."):
        raise ValueError(f"Invalid --db-name '{db_name}'. Expected a valid filename such as 'session.db'.")
    return cleaned


def _resolve_session_db_path(session_db: str | Path, db_name: str = DEFAULT_DB_NAME) -> Path:
    """Resolve a SQLite session database path, supporting directory inputs via db_name."""
    safe_name = _validate_db_name(db_name)
    target = Path(session_db)
    if target.is_dir():
        target = target / safe_name
    if not target.exists():
        raise FileNotFoundError(f"Session database not found: {target}")
    return target


def _resolve_latest_session_id(session_db: str | Path, session_id: str | None) -> str:
    """Resolve explicit session_id or fall back to the most recent session in SQLite."""
    if session_id is not None:
        return session_id
    with contextlib.closing(sqlite3.connect(str(session_db))) as conn:
        row = conn.execute("SELECT session_id FROM sessions ORDER BY rowid DESC LIMIT 1").fetchone()
    if row is None or not row[0]:
        raise ValueError(f"No sessions found in database: {session_db}")
    return str(row[0])


def _resolve_device(device: str) -> tuple[str, HardwareProfile]:
    hw = detect_hardware()
    if device == "auto":
        return hw.device, hw
    return device, hw


def _find_default_config(filename: str) -> Path | None:
    candidates = (
        Path.cwd() / "Configs" / filename,
        Path(__file__).resolve().parents[1] / "Configs" / filename,
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


def _load_optional_yaml_defaults(filename: str) -> dict[str, Any]:
    """Load default YAML config from Configs/<filename> when PyYAML and the file exist."""
    cfg_path = _find_default_config(filename)
    if cfg_path is None:
        return {}
    try:
        return load_yaml_config(cfg_path)
    except ImportError:
        return {}


def _deep_merge_dicts(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        if isinstance(val, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge_dicts(merged[key], val)
        else:
            merged[key] = val
    return merged


def load_config_dict(config_path: str | Path | None) -> dict[str, Any]:
    """Load configuration from JSON or YAML file into a dictionary."""
    if config_path is None:
        return {}
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    if path.suffix.lower() == ".json":
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON syntax in config file {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"Config root must be a JSON object: {path}")
        return data
    return load_yaml_config(path)


def _parse_configs(
    config_dict: Mapping[str, Any],
    *,
    max_rounds: int | None = None,
    seed: int | None = None,
    ensemble_mode: str | None = None,
    ensemble_temperature: float | None = None,
) -> BloomConfig:
    """Parse BloomConfig, auto-filling missing settings from Configs/bloom.yaml."""
    if not isinstance(config_dict, Mapping):
        raise ValueError("Configuration root must be a mapping/dictionary.")

    bloom_fields = set(BloomConfig.__dataclass_fields__.keys())

    # Auto-load default Configs/bloom.yaml and merge any explicit bloom settings.
    bloom_base = _load_optional_yaml_defaults("bloom.yaml")
    if "bloom" in config_dict:
        if not isinstance(config_dict["bloom"], Mapping):
            raise ValueError("Config section 'bloom' must be a mapping.")
        bloom_override = dict(config_dict["bloom"])
    else:
        bloom_override = {k: v for k, v in config_dict.items() if k in bloom_fields}
    bloom_merged = _deep_merge_dicts(bloom_base, bloom_override)
    bloom_kwargs = {k: v for k, v in bloom_merged.items() if k in bloom_fields}
    if max_rounds is not None:
        bloom_kwargs["max_rounds"] = int(max_rounds)
    if seed is not None:
        bloom_kwargs["seed"] = int(seed)
    if ensemble_mode is not None and str(ensemble_mode).strip():
        bloom_kwargs["ensemble_mode"] = str(ensemble_mode).strip()
    if ensemble_temperature is not None:
        bloom_kwargs["ensemble_temperature"] = float(ensemble_temperature)
    try:
        bloom_cfg = BloomConfig.from_dict(bloom_kwargs)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Bloom configuration: {exc}") from exc
    return bloom_cfg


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
                sid = str(row.get(id_col) or row.get("id") or f"row_{idx}")
                raw_lbl = row.get(label_col) if label_col in row else row.get("labels")
                labels = parse_labels(raw_lbl, label_mode=label_mode, delimiter=delimiter)
                if labels:
                    mapping[sid] = labels
        return mapping

    if suffix == ".csv":
        with file_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for idx, row in enumerate(reader):
                sid = str(row.get(id_col) or row.get("id") or f"row_{idx}")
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
        raw_round = row.get("round_idx", 0)
        try:
            round_idx = max(0, int(raw_round if raw_round not in (None, "") else 0))
        except (TypeError, ValueError):
            round_idx = 0
        raw_conf = row.get("confidence", 0.0)
        try:
            conf_val = float(raw_conf if raw_conf not in (None, "") else 0.0)
        except (TypeError, ValueError):
            conf_val = 0.0
        if not math.isfinite(conf_val):
            conf_val = 0.0
        confidence = max(0.0, min(1.0, conf_val))
        assignments[sid] = LabelAssignment(
            sample_id=sid,
            labels=labels,
            source=str(row.get("source") or "loaded"),
            round_idx=round_idx,
            confidence=confidence,
            status=status_raw,  # type: ignore[arg-type]
        )
    return assignments


def _sample_k_seeds_per_class(
    file_labels: Mapping[str, list[str]],
    *,
    k: int,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Deterministically sample up to k seed items per primary class from file labels."""
    if k <= 0 or not file_labels:
        return {}
    by_class: dict[str, list[str]] = {}
    for sid in sorted(file_labels.keys()):
        lbls = file_labels[sid]
        if lbls:
            by_class.setdefault(lbls[0], []).append(sid)

    rng = random.Random(int(seed))
    sampled: dict[str, list[str]] = {}
    for cls_name in sorted(by_class.keys()):
        ids = list(by_class[cls_name])
        rng.shuffle(ids)
        for sid in ids[: int(k)]:
            sampled[sid] = list(file_labels[sid])
    return sampled


_HF_DATASET_DEFAULTS: dict[str, dict[str, Any]] = {
    "uoft-cs/cifar10": {"repo_id": "uoft-cs/cifar10", "split": "train", "image_col": "img", "label_col": "label"},
    "cifar10": {"repo_id": "uoft-cs/cifar10", "split": "train", "image_col": "img", "label_col": "label"},
    "fancyzhx/ag_news": {"repo_id": "fancyzhx/ag_news", "split": "train", "text_col": "text", "label_col": "label"},
    "ag_news": {"repo_id": "fancyzhx/ag_news", "split": "train", "text_col": "text", "label_col": "label"},
    "stanfordnlp/sst2": {"repo_id": "stanfordnlp/sst2", "split": "train", "text_col": "sentence", "label_col": "label"},
    "sst2": {"repo_id": "stanfordnlp/sst2", "split": "train", "text_col": "sentence", "label_col": "label"},
    "blanchon/EuroSAT_RGB": {"repo_id": "blanchon/EuroSAT_RGB", "split": "train", "image_col": "image", "label_col": "label"},
    "eurosat": {"repo_id": "blanchon/EuroSAT_RGB", "split": "test", "image_col": "image", "label_col": "label"},
    "tanganke/dtd": {"repo_id": "tanganke/dtd", "split": "train", "image_col": "image", "label_col": "label"},
    "dtd": {"repo_id": "tanganke/dtd", "split": "train", "image_col": "image", "label_col": "label"},
    "mteb/banking77": {"repo_id": "mteb/banking77", "split": "test", "text_col": "text", "label_col": "label_text"},
    "banking77": {"repo_id": "mteb/banking77", "split": "test", "text_col": "text", "label_col": "label_text"},
}


def _load_dataset_for_task(
    task_name: Literal["image_cls", "text_cls"],
    data_path: str | Path | None,
    *,
    label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
    seeds_path: str | Path | None = None,
    seeds_per_class: int | None = None,
    seed: int = 42,
    text_col: str = "text",
    label_col: str | None = "label",
    id_col: str | None = "id",
    hf_split: str | None = None,
    hf_subset: str | None = None,
    image_col: str | None = None,
    max_samples: int | None = None,
    sample_fraction: float | None = None,
) -> tuple[list[SampleRecord], dict[str, list[str]], dict[str, list[str]]]:
    if data_path is None:
        raise ValueError("--data is required unless --smoke-test is specified.")

    raw_data = str(data_path).strip()
    if raw_data.lower().startswith("hf://"):
        hf_name = raw_data[5:].strip().strip("/")
        if not hf_name:
            raise ValueError("Empty Hugging Face dataset identifier after 'hf://'.")
        preset = _HF_DATASET_DEFAULTS.get(hf_name, {})
        repo_id = str(preset.get("repo_id", hf_name))
        resolved_split = hf_split or str(preset.get("split", "train"))
        resolved_subset = hf_subset if hf_subset is not None else preset.get("subset")
        modality: Literal["image", "text"] = "image" if task_name == "image_cls" else "text"
        resolved_text_col = (
            None
            if modality == "image"
            else (text_col if text_col != "text" else str(preset.get("text_col", text_col)))
        )
        resolved_image_col = (
            (image_col or preset.get("image_col") or "image")
            if modality == "image"
            else None
        )
        resolved_label_col = (
            None
            if label_col is None
            else (label_col if label_col != "label" else str(preset.get("label_col", label_col)))
        )
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", repo_id)
        cache_dir = default_hf_cache_dir("hf_datasets") / safe_name
        samples, file_labels = import_hf_dataset(
            repo_id,
            split=resolved_split,
            subset=resolved_subset,
            text_col=resolved_text_col,
            image_col=resolved_image_col,
            label_col=resolved_label_col,
            id_col=id_col,
            modality=modality,
            label_mode=label_mode,
            max_samples=max_samples,
            sample_fraction=sample_fraction,
            cache_dir=cache_dir,
            seed=seed,
            stratified=True,
        )
    else:
        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset path not found: {path}")

        if path.is_dir():
            samples, file_labels = import_image_folder(path)
        else:
            modality = "image" if task_name == "image_cls" else "text"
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
        ground_truth = dict(file_labels)
    elif seeds_per_class is not None:
        seed_labels = _sample_k_seeds_per_class(file_labels, k=seeds_per_class, seed=seed)
        ground_truth = dict(file_labels)
    elif 0 < len(file_labels) < len(samples):
        # Partial labels without --seeds are explicit seed rows, not held-out ground truth.
        seed_labels = dict(file_labels)
        ground_truth = {}
    else:
        # Keep 100% file labels as ground_truth only instead of treating every sample as a seed.
        seed_labels = {}
        ground_truth = dict(file_labels)
    return samples, seed_labels, ground_truth


def _lookup_model_spec(
    task_name: Literal["image_cls", "text_cls"],
    backbone_name: str,
) -> dict[str, Any]:
    """Look up optional model metadata in Configs/models.yaml."""
    models_cfg = _load_optional_yaml_defaults("models.yaml")
    section = "vision" if task_name == "image_cls" else "text"
    sec_map = models_cfg.get(section)
    if not isinstance(sec_map, Mapping):
        return {}
    for tier_val in sec_map.values():
        if isinstance(tier_val, Mapping) and tier_val.get("name") == backbone_name:
            return dict(tier_val)
        if isinstance(tier_val, Sequence) and not isinstance(tier_val, (str, bytes)):
            for entry in tier_val:
                if isinstance(entry, Mapping) and entry.get("name") == backbone_name:
                    return dict(entry)
    return {}


def _resolve_default_backbone(
    task_name: Literal["image_cls", "text_cls"],
    *,
    smoke_test: bool = False,
) -> str:
    """Resolve default synthetic or production backbone from Configs/models.yaml."""
    if smoke_test:
        return "TinySyntheticViT" if task_name == "image_cls" else "TinySyntheticTextEncoder"
    models_cfg = _load_optional_yaml_defaults("models.yaml")
    section = "vision" if task_name == "image_cls" else "text"
    tier = "small" if task_name == "image_cls" else "tiny"
    sec_map = models_cfg.get(section)
    if isinstance(sec_map, Mapping):
        entries = sec_map.get(tier) or sec_map.get("tiny")
        if isinstance(entries, Sequence) and not isinstance(entries, (str, bytes)):
            for entry in entries:
                if isinstance(entry, Mapping) and entry.get("name"):
                    return str(entry["name"])
    return (
        "vit_small_patch14_dinov2.lvd142m"
        if task_name == "image_cls"
        else "sentence-transformers/all-MiniLM-L6-v2"
    )


def _normalize_backbone_names(
    task_name: Literal["image_cls", "text_cls"],
    *,
    backbone_name: str | None = None,
    backbone_names: Sequence[str] | str | None = None,
    smoke_test: bool = False,
) -> list[str]:
    """Normalize single or comma-separated/sequence backbone names into a non-empty list."""
    parsed: list[str] = []
    if isinstance(backbone_names, str):
        parsed = [part.strip() for part in backbone_names.split(",") if part.strip()]
    elif backbone_names is not None:
        parsed = [str(part).strip() for part in backbone_names if str(part).strip()]

    if not parsed and isinstance(backbone_name, str) and backbone_name.strip():
        parsed = [part.strip() for part in backbone_name.split(",") if part.strip()]

    if not parsed:
        parsed = [_resolve_default_backbone(task_name, smoke_test=smoke_test)]
    return parsed


def _build_synthetic_backbones(
    task_name: Literal["image_cls", "text_cls"],
    backbone_names: Sequence[str],
    *,
    image_size: tuple[int, int] | int = 32,
    embed_dims: Sequence[int] | None = None,
    seed: int = 42,
) -> list[torch.nn.Module]:
    """Build distinct synthetic backbones for offline multi-backbone smoke tests."""
    img_sz = int(image_size[0] if isinstance(image_size, (tuple, list)) else image_size)
    built: list[torch.nn.Module] = []
    for idx, _ in enumerate(backbone_names):
        dim = int(embed_dims[idx]) if embed_dims is not None and idx < len(embed_dims) else (64 + 16 * idx)
        with torch.random.fork_rng():
            torch.manual_seed(int(seed) + idx)
            if task_name == "image_cls":
                mod: torch.nn.Module = TinySyntheticViT(image_size=img_sz, embed_dim=dim)
            else:
                mod = TinySyntheticTextEncoder(embed_dim=dim)
        built.append(mod)
    return built


def _infer_initial_image_size(
    backbone_name: str,
    model_spec: Mapping[str, Any] | None = None,
    image_size: int | None = None,
) -> tuple[int, int]:
    """Infer initial (H, W) for a vision backbone before model instantiation."""
    if image_size is not None:
        base_size = max(1, int(image_size))
    elif backbone_name == "TinySyntheticViT":
        return (32, 32)
    else:
        spec_size = (model_spec or {}).get("image_size")
        base_size = int(spec_size[0] if isinstance(spec_size, (tuple, list)) else spec_size) if spec_size else 224
        base_size = max(1, base_size)

    raw_ps = (model_spec or {}).get("patch_size")
    patch_size = int(raw_ps) if raw_ps else 0
    if patch_size <= 0:
        match = re.search(r"patch(\d+)", backbone_name.lower())
        if match:
            patch_size = int(match.group(1))
    if patch_size > 0 and base_size % patch_size != 0:
        base_size = max(patch_size, ((base_size + patch_size - 1) // patch_size) * patch_size)
    return (base_size, base_size)


def _infer_vision_image_size(backbone: Any, preferred_size: int = 224) -> tuple[int, int]:
    """Refine (H, W) from an instantiated vision backbone's patch_size and dynamic_img_size."""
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
                h, w = int(inp[1]), int(inp[2])
                if patch_size > 0 and (h % patch_size != 0 or w % patch_size != 0):
                    h = max(patch_size, ((h + patch_size - 1) // patch_size) * patch_size)
                    w = max(patch_size, ((w + patch_size - 1) // patch_size) * patch_size)
                return (h, w)

    if patch_size > 0 and pref % patch_size != 0:
        aligned = max(patch_size, ((pref + patch_size - 1) // patch_size) * patch_size)
        return (aligned, aligned)
    return (pref, pref)


def _infer_text_max_length(
    backbone_name: str,
    model_spec: Mapping[str, Any] | None = None,
    max_length: int | None = None,
) -> int:
    """Infer token max_length for a text backbone."""
    if max_length is not None:
        return max(1, int(max_length))
    if backbone_name == "TinySyntheticTextEncoder":
        return 64
    raw_len = (model_spec or {}).get("max_length")
    if raw_len is not None:
        return max(1, int(raw_len))
    return 256


def _create_task_plugin(
    task_name: Literal["image_cls", "text_cls"],
    *,
    label_mode: LabelMode | str,
    backbone_name: str | None,
    backbone_names: Sequence[str] | None = None,
    backbones: Sequence[Any] | None = None,
    device: str,
    amp_dtype: str,
    batch_size: int,
    image_size: int | None = None,
    max_length: int | None = None,
    synthetic_images: Mapping[str, torch.Tensor] | None = None,
    allow_synthetic_fallback: bool = False,
    hardware: HardwareProfile | None = None,
) -> ImageClassificationTask | TextClassificationTask:
    resolved_names = _normalize_backbone_names(
        task_name,
        backbone_name=backbone_name,
        backbone_names=backbone_names,
        smoke_test=allow_synthetic_fallback,
    )
    resolved_backbone = resolved_names[0]
    model_spec = _lookup_model_spec(task_name, resolved_backbone)
    if task_name == "image_cls":
        resolved_image_size = _infer_initial_image_size(
            resolved_backbone,
            model_spec,
            image_size=image_size,
        )
        return ImageClassificationTask(
            label_mode=label_mode,
            backbone_name=resolved_backbone,
            backbone_names=resolved_names,
            backbones=backbones,
            image_size=resolved_image_size,
            batch_size=batch_size,
            device=device,
            amp_dtype=amp_dtype,
            pretrained=False if resolved_backbone == "TinySyntheticViT" else True,
            synthetic_images=synthetic_images,
            allow_synthetic_fallback=allow_synthetic_fallback,
            hardware=hardware,
        )
    resolved_max_length = _infer_text_max_length(
        resolved_backbone,
        model_spec,
        max_length=max_length,
    )
    return TextClassificationTask(
        label_mode=label_mode,
        backbone_name=resolved_backbone,
        backbone_names=resolved_names,
        backbones=backbones,
        max_length=resolved_max_length,
        batch_size=batch_size,
        device=device,
        amp_dtype=amp_dtype,
        hardware=hardware,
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


def _restore_samples_from_output_dir(
    session_db_path: Path | None,
    sample_ids: Sequence[str],
    default_modality: Literal["image", "text"] = "text",
) -> list[SampleRecord]:
    """Restore real uri_or_text and modality from exported predictions next to session_db_path."""
    restored: dict[str, tuple[str, Literal["image", "text"], str]] = {}
    if session_db_path is not None:
        db_path = Path(session_db_path)
        if db_path.is_file() and db_path.suffix.lower() in {".csv", ".jsonl"}:
            candidates = [db_path]
        else:
            base_dir = db_path if db_path.is_dir() else db_path.parent
            candidates = [
                cand
                for cand in (base_dir / "predictions.jsonl", base_dir / "predictions.csv")
                if cand.is_file()
            ]
            candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)

        for cand in candidates:
            rows: list[Mapping[str, Any]] = []
            try:
                if cand.suffix.lower() == ".jsonl":
                    with cand.open("r", encoding="utf-8") as handle:
                        for line in handle:
                            if line.strip():
                                rows.append(json.loads(line))
                elif cand.suffix.lower() == ".csv":
                    with cand.open("r", encoding="utf-8", newline="") as handle:
                        rows.extend(csv.DictReader(handle))
            except Exception:
                continue
            for row in rows:
                sid = str(row.get("sample_id") or row.get("id") or "").strip()
                if not sid or sid in restored:
                    continue
                raw_uri = row.get("uri_or_text")
                uri = str(raw_uri) if raw_uri is not None and str(raw_uri) != "" else sid
                raw_mod = str(row.get("modality") or default_modality).strip().lower()
                mod: Literal["image", "text"] = "image" if raw_mod == "image" else "text"
                split_val = str(row.get("split") or "train")
                restored[sid] = (uri, mod, split_val)
            if restored:
                break

    samples: list[SampleRecord] = []
    for sid in sample_ids:
        if sid in restored:
            uri, mod, split_val = restored[sid]
            samples.append(SampleRecord(id=sid, uri_or_text=uri, modality=mod, split=split_val))
        else:
            samples.append(SampleRecord(id=sid, uri_or_text=sid, modality=default_modality))
    return samples


def _load_filtered_hf_dataset(
    task_name: Literal["image_cls", "text_cls"],
    repo_id: str,
    *,
    subset: str | None = None,
    split: str = "train",
    secret_name: str = "HF_TOKEN",
    label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
    seeds_path: str | Path | None = None,
    seeds_per_class: int | None = None,
    seed: int = 42,
    max_samples: int | None = None,
) -> tuple[list[SampleRecord], dict[str, list[str]], dict[str, list[str]]] | None:
    """Load an already-filtered dataset from an HF Dataset repo if present."""
    clean_repo = repo_id.strip()
    if not clean_repo:
        return None
    resolved_subset = subset.strip() if isinstance(subset, str) and subset.strip() else task_name
    resolved_split = split.strip() if isinstance(split, str) and split.strip() else "train"

    hub = HFHubManager(
        repo_id=clean_repo,
        secret_name=secret_name,
        repo_type="dataset",
    )
    if not hub.has_filtered_dataset(subset=resolved_subset, split=resolved_split):
        return None

    token = get_hf_token(secret_name=secret_name)
    modality: Literal["image", "text"] = "image" if task_name == "image_cls" else "text"
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", clean_repo)
    cache_dir = default_hf_cache_dir("hf_datasets") / safe_name

    # Preserve every filtered row unless max_samples is explicitly bounded.
    samples, file_labels = import_hf_dataset(
        clean_repo,
        split=resolved_split,
        subset=resolved_subset,
        text_col="text" if modality == "text" else None,
        image_col="image" if modality == "image" else None,
        label_col="label",
        id_col="id",
        modality=modality,
        label_mode=label_mode,
        max_samples=max_samples,
        sample_fraction=None,
        cache_dir=cache_dir,
        seed=seed,
        stratified=True,
        token=token,
    )
    if seeds_path is not None:
        seed_labels = _load_label_mapping(seeds_path, label_mode=label_mode)
        ground_truth = dict(file_labels)
    elif seeds_per_class is not None:
        seed_labels = _sample_k_seeds_per_class(file_labels, k=seeds_per_class, seed=seed)
        ground_truth = dict(file_labels)
    elif 0 < len(file_labels) < len(samples):
        seed_labels = dict(file_labels)
        ground_truth = {}
    else:
        seed_labels = {}
        ground_truth = dict(file_labels)
    return samples, seed_labels, ground_truth


def save_inference_state(
    output_dir: str | Path,
    *,
    task_name: str,
    backbone_name: str,
    label_mode: LabelMode | str,
    embeddings: torch.Tensor | Sequence[torch.Tensor],
    sample_ids: Sequence[str],
    assignments: Mapping[str, LabelAssignment],
    bloom_cfg: BloomConfig,
    backbone: torch.nn.Module | None = None,
    embedding_center: torch.Tensor | None = None,
    calibrated_tau_sim: float | None = None,
    calibrated_tau_margin: float | None = None,
    backbone_names: Sequence[str] | None = None,
    backbones: Sequence[torch.nn.Module | None] | None = None,
    per_backbone_centers: Sequence[torch.Tensor | None] | None = None,
    per_backbone_banks: Sequence[PrototypeBank] | None = None,
    per_backbone_probes: Sequence[SecondaryLinearProbe | None] | None = None,
    per_backbone_probe_weights: Sequence[float] | None = None,
    learned_ensemble_weights: Sequence[float] | None = None,
) -> tuple[Path, Path]:
    """Persist prototype tensors, optional embedding centers, probe params, backbone weights, and metadata."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    resolved_names = (
        [str(n).strip() for n in backbone_names if str(n).strip()]
        if backbone_names is not None
        else [backbone_name]
    )
    if not resolved_names:
        resolved_names = [backbone_name]

    raw_emb_list: list[torch.Tensor] = (
        [embeddings] if isinstance(embeddings, torch.Tensor) else list(embeddings)
    )
    if not raw_emb_list:
        raise ValueError("embeddings must contain at least one embedding tensor.")

    n_backbones = max(len(resolved_names), len(raw_emb_list))
    ensemble_mode = str(getattr(bloom_cfg, "ensemble_mode", "softmax"))
    ensemble_temperature = float(getattr(bloom_cfg, "ensemble_temperature", 0.25))
    if learned_ensemble_weights is not None and len(learned_ensemble_weights) > 0:
        ensemble_weights = [float(w) for w in learned_ensemble_weights]
    elif getattr(bloom_cfg, "ensemble_weights", None) is not None:
        ensemble_weights = [float(w) for w in bloom_cfg.ensemble_weights]
    else:
        ensemble_weights = None

    used_centers: list[torch.Tensor | None] = []
    normed_list: list[torch.Tensor] = []
    for idx, emb in enumerate(raw_emb_list):
        cand_center: torch.Tensor | None = None
        if per_backbone_centers is not None and idx < len(per_backbone_centers):
            cand_center = per_backbone_centers[idx]
        elif idx == 0 and embedding_center is not None:
            cand_center = embedding_center

        if cand_center is not None:
            center_cpu = cand_center.detach().cpu().to(dtype=torch.float32)
            if center_cpu.ndim == 1:
                center_cpu = center_cpu.unsqueeze(0)
            if center_cpu.ndim != 2 or center_cpu.shape != (1, emb.shape[1]):
                raise ValueError(
                    f"embedding_center must have shape [1, {emb.shape[1]}] or [{emb.shape[1]}], "
                    f"got {tuple(cand_center.shape)}."
                )
            used_centers.append(center_cpu)
            if emb.shape[0] > 0:
                norm_emb, _ = center_and_normalize_fp32(emb, center=center_cpu)
            else:
                norm_emb = emb
            normed_list.append(norm_emb)
        elif getattr(bloom_cfg, "center_embeddings", False):
            norm_emb, used_center_dev = center_and_normalize_fp32(emb)
            used_centers.append(used_center_dev.detach().cpu().to(dtype=torch.float32))
            normed_list.append(norm_emb)
        else:
            used_centers.append(None)
            normed_list.append(emb)

    labeled_map: dict[str, list[str]] = {}
    for sid, assign in assignments.items():
        if assign.status in ("seed", "auto", "reviewed") and assign.labels:
            labeled_map[sid] = list(assign.labels)

    if per_backbone_banks is not None and len(per_backbone_banks) > 0:
        banks = list(per_backbone_banks)
    else:
        banks = []
        if len(normed_list) >= 2 and ensemble_mode == "concat":
            fused_emb = concat_ensemble_embeddings(normed_list, weights=ensemble_weights)
            bank = PrototypeBank(
                max_prototypes_per_class=bloom_cfg.max_prototypes_per_class,
                update_mode=bloom_cfg.prototype_update_mode,
                ema_momentum=bloom_cfg.ema_momentum,
                anchor_seeds=bloom_cfg.anchor_seeds,
                scoring_mode=bloom_cfg.scoring_mode,
                centroid_weight=bloom_cfg.centroid_weight,
            )
            if labeled_map:
                bank.init_anchors(fused_emb, sample_ids, labeled_map)
            banks.append(bank)
        else:
            for norm_emb in normed_list:
                bank = PrototypeBank(
                    max_prototypes_per_class=bloom_cfg.max_prototypes_per_class,
                    update_mode=bloom_cfg.prototype_update_mode,
                    ema_momentum=bloom_cfg.ema_momentum,
                    anchor_seeds=bloom_cfg.anchor_seeds,
                    scoring_mode=bloom_cfg.scoring_mode,
                    centroid_weight=bloom_cfg.centroid_weight,
                )
                if labeled_map:
                    bank.init_anchors(norm_emb, sample_ids, labeled_map)
                banks.append(bank)

    proto_tensors: dict[str, torch.Tensor] = {}
    primary_bank = banks[0]
    if len(banks) == 1:
        for cls_name in primary_bank.classes:
            proto_tensors[f"proto::{cls_name}"] = primary_bank.get_class_prototypes(cls_name).detach().cpu()

    for b_idx, bank in enumerate(banks):
        for cls_name in bank.classes:
            proto_tensors[f"proto_b{b_idx}::{cls_name}"] = bank.get_class_prototypes(cls_name).detach().cpu()

    if used_centers and used_centers[0] is not None:
        proto_tensors["meta::embedding_center"] = used_centers[0]
    for c_idx, center_t in enumerate(used_centers):
        if center_t is not None:
            proto_tensors[f"meta::center_b{c_idx}"] = center_t

    backbone_modules: list[torch.nn.Module | None] = []
    if backbones is not None and len(backbones) > 0:
        backbone_modules = list(backbones)
    elif backbone is not None:
        backbone_modules = [backbone]

    has_any_backbone_weights = False
    for m_idx, mod in enumerate(backbone_modules):
        if mod is None or not isinstance(mod, torch.nn.Module):
            continue
        has_any_backbone_weights = True
        for key, tensor in mod.state_dict().items():
            cpu_t = tensor.detach().cpu()
            if m_idx == 0 and len(backbone_modules) == 1:
                proto_tensors[f"backbone::{key}"] = cpu_t
            proto_tensors[f"backbone_b{m_idx}::{key}"] = cpu_t

    if per_backbone_probes is not None:
        for p_idx, probe in enumerate(per_backbone_probes):
            if probe is not None and callable(getattr(probe, "export_linear_params", None)):
                exported = probe.export_linear_params()
                if exported is not None:
                    w_t, b_t = exported
                    proto_tensors[f"probe_weight_b{p_idx}"] = w_t.detach().cpu().to(dtype=torch.float32)
                    proto_tensors[f"probe_bias_b{p_idx}"] = b_t.detach().cpu().to(dtype=torch.float32)

    state_path = out / "infer_state.pt"
    torch.save(proto_tensors, state_path)

    eff_tau_sim = float(calibrated_tau_sim if calibrated_tau_sim is not None else bloom_cfg.tau_sim)
    eff_tau_margin = float(
        calibrated_tau_margin if calibrated_tau_margin is not None else bloom_cfg.tau_margin
    )
    meta: dict[str, Any] = {
        "task": task_name,
        "backbone_name": resolved_names[0],
        "backbone_names": resolved_names,
        "n_backbones": n_backbones,
        "ensemble_mode": ensemble_mode,
        "ensemble_temperature": ensemble_temperature,
        "ensemble_weights": ensemble_weights,
        "ensemble_calibrate_confidence": bool(getattr(bloom_cfg, "ensemble_calibrate_confidence", True)),
        "per_backbone_dims": [int(emb.shape[1]) for emb in raw_emb_list],
        "has_per_backbone_centers": [c is not None for c in used_centers],
        "per_backbone_probe_weights": (
            [float(w) for w in per_backbone_probe_weights] if per_backbone_probe_weights is not None else []
        ),
        "probe_mode": str(getattr(bloom_cfg, "probe_mode", "blend")),
        "label_mode": LabelMode(label_mode).value,
        "classes": list(primary_bank.classes),
        "tau_sim": eff_tau_sim,
        "tau_margin": eff_tau_margin,
        "center_embeddings": any(c is not None for c in used_centers),
        "scoring_mode": str(bloom_cfg.scoring_mode),
        "centroid_weight": float(bloom_cfg.centroid_weight),
        "has_backbone_weights": has_any_backbone_weights,
    }
    meta_path = out / "infer_meta.json"
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)

    return state_path, meta_path


def load_inference_state(state_dir_or_file: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    """Load saved prototypes, backbone weights, and metadata for single/multi-backbone inference."""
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
    indexed_protos: dict[int, dict[str, torch.Tensor]] = {}
    indexed_centers: dict[int, torch.Tensor] = {}
    indexed_backbones: dict[int, dict[str, torch.Tensor]] = {}
    indexed_probe_weights: dict[int, torch.Tensor] = {}
    indexed_probe_biases: dict[int, torch.Tensor] = {}

    for key, tensor in raw_tensors.items():
        if key == "meta::embedding_center":
            meta["_embedding_center"] = tensor.detach().cpu().to(dtype=torch.float32)
        elif key.startswith("meta::center_b"):
            idx_str, _, _ = key[len("meta::center_b") :].partition("::")
            if idx_str.isdigit():
                indexed_centers[int(idx_str)] = tensor.detach().cpu().to(dtype=torch.float32)
        elif key.startswith("proto::"):
            prototypes[key[len("proto::") :]] = tensor
        elif key.startswith("proto_b"):
            rest = key[len("proto_b") :]
            idx_str, sep, cls_name = rest.partition("::")
            if sep and idx_str.isdigit():
                indexed_protos.setdefault(int(idx_str), {})[cls_name] = tensor
        elif key.startswith("backbone::"):
            backbone_state[key[len("backbone::") :]] = tensor
        elif key.startswith("backbone_b"):
            rest = key[len("backbone_b") :]
            idx_str, sep, param_key = rest.partition("::")
            if sep and idx_str.isdigit():
                indexed_backbones.setdefault(int(idx_str), {})[param_key] = tensor
        elif key.startswith("probe_weight_b"):
            idx_str = key[len("probe_weight_b") :]
            if idx_str.isdigit():
                indexed_probe_weights[int(idx_str)] = tensor.detach().cpu().to(dtype=torch.float32)
        elif key.startswith("probe_bias_b"):
            idx_str = key[len("probe_bias_b") :]
            if idx_str.isdigit():
                indexed_probe_biases[int(idx_str)] = tensor.detach().cpu().to(dtype=torch.float32)

    if not prototypes and 0 in indexed_protos:
        prototypes = dict(indexed_protos[0])
    if not backbone_state and 0 in indexed_backbones:
        backbone_state = dict(indexed_backbones[0])

    n_backbones = int(meta.get("n_backbones", len(meta.get("backbone_names", [])) or 1))
    if indexed_protos:
        meta["_per_backbone_prototypes"] = [indexed_protos[i] for i in sorted(indexed_protos)]
    elif prototypes:
        meta["_per_backbone_prototypes"] = [prototypes]
    else:
        meta["_per_backbone_prototypes"] = []

    if indexed_centers:
        meta["_per_backbone_centers"] = [indexed_centers.get(i) for i in range(n_backbones)]
    elif "_embedding_center" in meta:
        meta["_per_backbone_centers"] = [meta["_embedding_center"]]
    else:
        meta["_per_backbone_centers"] = [None] * n_backbones

    if indexed_backbones:
        meta["_per_backbone_states"] = [indexed_backbones.get(i, {}) for i in range(n_backbones)]
    elif backbone_state:
        meta["_per_backbone_states"] = [backbone_state]
    else:
        meta["_per_backbone_states"] = [{} for _ in range(n_backbones)]

    meta["_per_backbone_probe_params"] = [
        (indexed_probe_weights[i], indexed_probe_biases[i])
        if i in indexed_probe_weights and i in indexed_probe_biases
        else None
        for i in range(n_backbones)
    ]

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
    seeds_per_class: int | None = None,
    backbone_name: str | None = None,
    backbone_names: Sequence[str] | str | None = None,
    ensemble_mode: str | None = None,
    ensemble_temperature: float | None = None,
    run_bloom: bool = True,
    output_dir: str | Path = "Outputs/train",
    assets_dir: str | Path = "Assets",
    db_name: str = DEFAULT_DB_NAME,
    export_format: Literal["csv", "jsonl", "folder"] = "csv",
    smoke_test: bool = False,
    visualize: bool = False,
    seed: int = 42,
    device: str = "auto",
    max_rounds: int | None = None,
    text_col: str = "text",
    label_col: str | None = "label",
    id_col: str | None = "id",
    batch_size: int | None = None,
    image_size: int | None = None,
    max_length: int | None = None,
    amp_dtype: str | None = None,
    hf_split: str | None = None,
    hf_subset: str | None = None,
    image_col: str | None = None,
    max_samples: int | None = None,
    sample_fraction: float | None = None,
    hf_secret_name: str = "HF_TOKEN",
    hf_dataset_repo_id: str | None = None,
    hf_dataset_subset: str | None = None,
    hf_dataset_split: str = "train",
    use_filtered_dataset: bool = False,
    filtered_min_confidence: float = 0.0,
) -> dict[str, Any]:
    """Execute end-to-end pipeline: DataLoader -> Featurize (single/ensemble) -> Bloom -> Export."""
    seed_everything(seed)
    safe_db_name = _validate_db_name(db_name)
    resolved_device, hw_profile = _resolve_device(device)
    if smoke_test:
        resolved_device = "cpu"

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_dict = load_config_dict(config_path)
    bloom_cfg = _parse_configs(
        cfg_dict,
        max_rounds=max_rounds,
        seed=seed,
        ensemble_mode=ensemble_mode,
        ensemble_temperature=ensemble_temperature,
    )
    resolved_amp_dtype = (
        str(amp_dtype).strip()
        if amp_dtype is not None and str(amp_dtype).strip()
        else ("fp32" if smoke_test else hw_profile.amp_dtype)
    )

    synthetic_images: dict[str, torch.Tensor] | None = None
    if smoke_test:
        samples, seed_labels, ground_truth, synthetic_images = build_synthetic_smoke_dataset(
            task_name=task_name,
            label_mode=label_mode,
            seed=seed,
        )
        effective_batch_size = (
            min(max(1, int(batch_size)), len(samples))
            if batch_size is not None
            else min(6, len(samples))
        )
        allow_synth_fallback = True
    else:
        loaded_from_filtered = False
        if use_filtered_dataset:
            if hf_dataset_repo_id and hf_dataset_repo_id.strip():
                filtered_loaded = _load_filtered_hf_dataset(
                    task_name,
                    hf_dataset_repo_id.strip(),
                    subset=hf_dataset_subset,
                    split=hf_dataset_split,
                    secret_name=hf_secret_name,
                    label_mode=label_mode,
                    seeds_path=seeds_path,
                    seeds_per_class=seeds_per_class,
                    seed=seed,
                    max_samples=max_samples,
                )
                if filtered_loaded is not None:
                    samples, seed_labels, ground_truth = filtered_loaded
                    loaded_from_filtered = True
                else:
                    warnings.warn(
                        f"Filtered dataset '{hf_dataset_repo_id.strip()}' "
                        f"(subset={hf_dataset_subset or task_name}, split={hf_dataset_split}) "
                        "was not found on Hugging Face Hub; falling back to --data.",
                        UserWarning,
                        stacklevel=2,
                    )
            else:
                warnings.warn(
                    "use_filtered_dataset=True requires hf_dataset_repo_id; falling back to --data.",
                    UserWarning,
                    stacklevel=2,
                )

        if not loaded_from_filtered:
            samples, seed_labels, ground_truth = _load_dataset_for_task(
                task_name,
                data_path,
                label_mode=label_mode,
                seeds_path=seeds_path,
                seeds_per_class=seeds_per_class,
                seed=seed,
                text_col=text_col,
                label_col=label_col,
                id_col=id_col,
                hf_split=hf_split,
                hf_subset=hf_subset,
                image_col=image_col,
                max_samples=max_samples,
                sample_fraction=sample_fraction,
            )
        effective_batch_size = max(1, int(batch_size)) if batch_size is not None else hw_profile.batch_size
        allow_synth_fallback = False

    resolved_backbone_names = _normalize_backbone_names(
        task_name,
        backbone_name=backbone_name,
        backbone_names=backbone_names,
        smoke_test=smoke_test,
    )
    effective_backbone = resolved_backbone_names[0]

    if ground_truth:
        gt_path = out_dir / "ground_truth.json"
        with gt_path.open("w", encoding="utf-8") as handle:
            json.dump(ground_truth, handle, indent=2)

    if smoke_test:
        task_hw = None
    else:
        task_hw = hw_profile
        if batch_size is not None:
            # Keep explicit CLI batch_size from being clamped down by hardware preset defaults.
            task_hw = replace(task_hw, batch_size=max(1, int(batch_size)))
        if amp_dtype is not None and str(amp_dtype).strip():
            task_hw = replace(task_hw, amp_dtype=resolved_amp_dtype)

    synth_backbones: list[torch.nn.Module] | None = None
    if smoke_test and len(resolved_backbone_names) > 1:
        img_sz = (max(1, int(image_size)), max(1, int(image_size))) if image_size is not None else (32, 32)
        synth_backbones = _build_synthetic_backbones(
            task_name,
            resolved_backbone_names,
            image_size=img_sz,
            seed=seed,
        )

    task = _create_task_plugin(
        task_name,
        label_mode=label_mode,
        backbone_name=effective_backbone,
        backbone_names=resolved_backbone_names,
        backbones=synth_backbones,
        device=resolved_device,
        amp_dtype=resolved_amp_dtype,
        batch_size=effective_batch_size,
        image_size=image_size,
        max_length=max_length,
        synthetic_images=synthetic_images,
        allow_synthetic_fallback=allow_synth_fallback,
        hardware=task_hw,
    )
    if (
        not smoke_test
        and task_name == "image_cls"
        and len(task.backbone_names) == 1
        and effective_backbone != "TinySyntheticViT"
    ):
        preferred_sz = max(1, int(image_size)) if image_size is not None else task.image_size[0]
        task.image_size = _infer_vision_image_size(task.backbone, preferred_size=preferred_sz)

    if len(task.backbone_names) > 1:
        embeddings_list, sample_ids = task.featurize_ensemble(samples, use_cache=not smoke_test)
        for emb in embeddings_list:
            if not torch.isfinite(emb).all():
                raise ValueError("Extracted ensemble embeddings contain NaN or Inf values.")
        embeddings_for_bloom: torch.Tensor | list[torch.Tensor] = embeddings_list
        vis_embeddings = concat_ensemble_embeddings(
            embeddings_list,
            weights=bloom_cfg.ensemble_weights,
        )
    else:
        single_embeddings, sample_ids = task.featurize(samples, use_cache=not smoke_test)
        if not torch.isfinite(single_embeddings).all():
            raise ValueError("Extracted embeddings contain NaN or Inf values.")
        embeddings_for_bloom = single_embeddings
        vis_embeddings = single_embeddings

    propose_result: dict[str, Any] = {}
    exported_path: Path | None = None
    filtered_summary: dict[str, Any] | None = None
    bloom_history: dict[str, list[float]] = {}
    bloom_history_path: Path | None = None
    session_db_path = out_dir / safe_db_name

    if run_bloom:
        if not seed_labels:
            if ground_truth:
                raise ValueError(
                    "Seed labels are required for the Bloom loop. "
                    "Full file labels were preserved as ground truth; pass --seeds <path> or --seeds-per-class <k>."
                )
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
                rollback_error_mode=bloom_cfg.audit_error_mode,
                label_mode=label_mode,
                multilabel_error_metric=bloom_cfg.multilabel_audit_metric,
            )
        else:
            auditor = InteractiveCallbackAuditor(
                sample_size=bloom_cfg.audit_sample_size,
                boundary_ratio=bloom_cfg.audit_boundary_ratio,
                seed=seed,
                rollback_error_mode=bloom_cfg.audit_error_mode,
                label_mode=label_mode,
                multilabel_error_metric=bloom_cfg.multilabel_audit_metric,
            )

        seed_class_counts: dict[str, int] = {}
        for lbls in seed_labels.values():
            for lbl in lbls:
                seed_class_counts[lbl] = seed_class_counts.get(lbl, 0) + 1
        min_seeds_per_class = min(seed_class_counts.values()) if seed_class_counts else 0
        zero_shot_scores: torch.Tensor | None = None
        if (
            not smoke_test
            and min_seeds_per_class <= 2
            and float(getattr(bloom_cfg, "zero_shot_prior_weight", 0.0)) > 0.0
            and seed_class_counts
        ):
            compute_zs = getattr(task, "compute_zero_shot_scores", None)
            if callable(compute_zs):
                zero_shot_scores, _ = compute_zs(embeddings_for_bloom, sorted(seed_class_counts.keys()))

        propose_result = task.propose(
            embeddings_for_bloom,
            sample_ids,
            seed_labels,
            auditor=auditor,
            bloom_cfg=bloom_cfg,
            session=session,
            zero_shot_scores=zero_shot_scores,
        )
        session.close()
        rounds: list[RoundSummary] = list(propose_result.get("rounds") or [])
        bloom_history = {
            "coverage": [float(r.coverage) for r in rounds],
            "accepted_count": [float(r.accepted_count) for r in rounds],
            "audit_error_rate": [float(r.audit_error_rate) for r in rounds],
            "tau_sim": [float(r.tau_sim_used) for r in rounds],
        }
        bloom_history_path = out_dir / "bloom_history.json"
        with bloom_history_path.open("w", encoding="utf-8") as handle:
            json.dump(bloom_history, handle, indent=2)

        assignments: dict[str, LabelAssignment] = propose_result["assignments"]
        exported_path = task.export(samples, assignments, out_dir, fmt=export_format)
        infer_tau_sim = propose_result.get("infer_tau_sim")
        if infer_tau_sim is None:
            infer_tau_sim = propose_result.get("final_tau_sim")
        if infer_tau_sim is None:
            infer_tau_sim = propose_result.get("calibrated_tau_sim")
        backbone_modules = (
            list(task._backbones)
            if getattr(task, "_backbones", None) is not None
            else ([task.backbone] if isinstance(task.backbone, torch.nn.Module) else None)
        )
        state_path, meta_path = save_inference_state(
            out_dir,
            task_name=task_name,
            backbone_name=effective_backbone,
            backbone_names=task.backbone_names,
            label_mode=label_mode,
            embeddings=embeddings_for_bloom,
            sample_ids=sample_ids,
            assignments=assignments,
            bloom_cfg=bloom_cfg,
            backbone=task.backbone if isinstance(task.backbone, torch.nn.Module) else None,
            backbones=backbone_modules,
            embedding_center=propose_result.get("embedding_center"),
            per_backbone_centers=propose_result.get("per_backbone_centers"),
            per_backbone_banks=propose_result.get("per_backbone_banks"),
            calibrated_tau_sim=infer_tau_sim,
            calibrated_tau_margin=propose_result.get("calibrated_tau_margin"),
            per_backbone_probes=propose_result.get("final_probes"),
            per_backbone_probe_weights=propose_result.get("final_probe_weights"),
            learned_ensemble_weights=propose_result.get("learned_ensemble_weights"),
        )
        filtered_summary = export_filtered_dataset(
            samples,
            assignments,
            out_dir / "filtered_dataset",
            min_confidence=filtered_min_confidence,
            label_mode=label_mode,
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
        if bloom_history.get("coverage"):
            p_curve = plot_bloom_curves(bloom_history, vis_dir / "training_curves.png")
            plot_paths["training_curves"] = str(p_curve)
            plot_paths["bloom_curves"] = str(p_curve)

        vis_labels = [
            (assignments[sid].labels[0] if sid in assignments and assignments[sid].labels else "unknown")
            for sid in sample_ids
        ]
        anchor_mask = [sid in seed_labels for sid in sample_ids]
        p_proj = plot_embedding_projection(
            vis_embeddings,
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
        "backbone_names": list(task.backbone_names),
        "n_backbones": len(task.backbone_names),
        "ensemble_mode": bloom_cfg.ensemble_mode,
        "embeddings_shape": tuple(vis_embeddings.shape),
        "embeddings_dtype": str(vis_embeddings.dtype),
        "bloom_result": propose_result,
        "bloom_history": str(bloom_history_path) if bloom_history_path is not None else None,
        "metrics": eval_metrics,
        "exported_path": str(exported_path) if exported_path else None,
        "session_db": str(session_db_path) if run_bloom else None,
        "infer_state": str(state_path) if run_bloom else None,
        "infer_meta": str(meta_path) if run_bloom else None,
        "filtered_dataset": filtered_summary,
        "plots": plot_paths,
    }


def _compute_session_cost_curve_auc(
    session_db_path: Path,
    session_id: str,
    round_summaries: Sequence[RoundSummary],
    ground_truth: Mapping[str, Sequence[str]],
    label_mode: LabelMode | str,
) -> float | None:
    """Compute cost-curve AUC from actual per-round SessionStore assignments and human query counts."""
    if not session_db_path.exists():
        return None
    round_points = sorted({0, *(r.round_idx for r in round_summaries if not r.rolled_back)})
    if not round_points:
        return None

    costs: list[int] = []
    accs: list[float] = []
    with contextlib.closing(sqlite3.connect(str(session_db_path))) as conn:
        conn.row_factory = sqlite3.Row
        for r_idx in round_points:
            rows = conn.execute(
                """
                SELECT a.sample_id, a.labels_json, a.source, a.round_idx, a.confidence, a.status
                FROM assignments a
                INNER JOIN (
                    SELECT sample_id, MAX(round_idx) AS max_round
                    FROM assignments
                    WHERE session_id = ? AND round_idx <= ?
                    GROUP BY sample_id
                ) latest
                ON a.sample_id = latest.sample_id AND a.round_idx = latest.max_round
                WHERE a.session_id = ?;
                """,
                (session_id, r_idx, session_id),
            ).fetchall()
            if not rows:
                continue
            r_assigns = {
                row["sample_id"]: LabelAssignment(
                    sample_id=row["sample_id"],
                    labels=json.loads(row["labels_json"]),
                    source=row["source"],
                    round_idx=int(row["round_idx"]),
                    confidence=float(row["confidence"]),
                    status=row["status"],
                )
                for row in rows
            }
            human_cost = sum(
                1
                for item in r_assigns.values()
                if item.status in ("seed", "reviewed") and len(item.labels) > 0
            )
            acc = evaluate_predictions(r_assigns, ground_truth, label_mode=label_mode)["accuracy"]
            costs.append(human_cost)
            accs.append(float(acc))

    if not costs:
        return None
    return float(compute_cost_curve_auc(costs, accs))


def run_eval_pipeline(
    *,
    config_path: str | Path | None = None,
    session_db: str | Path | None = None,
    session_id: str | None = None,
    db_name: str = DEFAULT_DB_NAME,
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
    safe_db_name = _validate_db_name(db_name)
    if config_path is not None:
        cfg_dict = load_config_dict(config_path)
        _parse_configs(cfg_dict, seed=seed)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    round_summaries: list[RoundSummary] = []
    resolved_db_path: Path | None = None
    resolved_sid: str | None = None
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
        resolved_db_path = out_dir / safe_db_name
        smoke_store = SessionStore(resolved_db_path)
        try:
            resolved_sid = smoke_store.create_session(
                task_type=TaskType.IMAGE_CLS,
                label_mode=label_mode,
                config=bloom_cfg,
            )
            propose_res = task.propose(
                embeddings,
                sample_ids,
                seed_labels,
                auditor=auditor,
                bloom_cfg=bloom_cfg,
                session=smoke_store,
            )
        finally:
            smoke_store.close()
        assignments = propose_res["assignments"]
        round_summaries = propose_res["rounds"]
        history = {
            "coverage": [float(r.coverage) for r in round_summaries],
            "accepted_count": [float(r.accepted_count) for r in round_summaries],
            "audit_error_rate": [float(r.audit_error_rate) for r in round_summaries],
            "tau_sim": [float(r.tau_sim_used) for r in round_summaries],
        }
    else:
        if session_db is not None:
            resolved_db_path = _resolve_session_db_path(session_db, safe_db_name)
            resolved_sid = _resolve_latest_session_id(resolved_db_path, session_id)
            store = SessionStore(resolved_db_path)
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
        all_sample_ids = sorted(set(assignments.keys()) | set(ground_truth.keys()))
        restore_source = (
            resolved_db_path
            if resolved_db_path is not None
            else (Path(predictions_path) if predictions_path is not None else None)
        )
        samples = _restore_samples_from_output_dir(
            restore_source,
            all_sample_ids,
            default_modality="text",
        )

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
    if resolved_db_path is not None and resolved_sid is not None and round_summaries:
        auc = _compute_session_cost_curve_auc(
            resolved_db_path,
            resolved_sid,
            round_summaries,
            ground_truth,
            label_mode,
        )
        if auc is not None:
            metrics["cost_curve_auc"] = auc

    metrics_file = out_dir / "eval_metrics.json"
    with metrics_file.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    plot_paths: dict[str, str] = {}
    if visualize:
        vis_dir = Path(assets_dir)
        vis_dir.mkdir(parents=True, exist_ok=True)
        if history and (history.get("coverage") or history.get("step_losses")):
            p_curve = plot_bloom_curves(history, vis_dir / "training_curves.png")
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
    db_name: str = DEFAULT_DB_NAME,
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
    image_size: int | None = None,
    max_length: int | None = None,
    amp_dtype: str | None = None,
    hf_split: str | None = None,
    hf_subset: str | None = None,
    image_col: str | None = None,
    max_samples: int | None = None,
    sample_fraction: float | None = None,
    backbone_names: Sequence[str] | str | None = None,
) -> dict[str, Any]:
    """Run @torch.inference_mode() batch prediction from saved prototypes and single/multi-backbone."""
    seed_everything(seed)
    _validate_db_name(db_name)
    resolved_device, _ = _resolve_device(device)
    if smoke_test:
        resolved_device = "cpu"

    cfg_dict = load_config_dict(config_path)
    bloom_cfg = _parse_configs(cfg_dict, seed=seed)
    resolved_amp_dtype = amp_dtype or ("fp32" if smoke_test else "auto")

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
        smoke_names = _normalize_backbone_names(
            eff_task,
            backbone_names=backbone_names,
            smoke_test=True,
        )
        smoke_backbones = (
            _build_synthetic_backbones(eff_task, smoke_names, image_size=(32, 32), seed=seed)
            if len(smoke_names) > 1
            else None
        )
        ref_task = _create_task_plugin(
            eff_task,
            label_mode=eff_mode,
            backbone_name=smoke_names[0],
            backbone_names=smoke_names,
            backbones=smoke_backbones,
            device=resolved_device,
            amp_dtype="fp32",
            batch_size=min(6, len(samples)),
            synthetic_images=synthetic_images,
            allow_synthetic_fallback=True,
        )
        if len(smoke_names) > 1:
            ref_emb: torch.Tensor | list[torch.Tensor]
            ref_emb, ref_ids = ref_task.featurize_ensemble(samples, use_cache=False)
        else:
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
            backbone_name=smoke_names[0],
            backbone_names=smoke_names,
            label_mode=eff_mode,
            embeddings=ref_emb,
            sample_ids=ref_ids,
            assignments=seed_assigns,
            bloom_cfg=bloom_cfg,
            backbone=ref_task.backbone if isinstance(ref_task.backbone, torch.nn.Module) else None,
            backbones=smoke_backbones,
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
            seed=seed,
            text_col=text_col,
            label_col=None,
            id_col=id_col,
            hf_split=hf_split,
            hf_subset=hf_subset,
            image_col=image_col,
            max_samples=max_samples,
            sample_fraction=sample_fraction,
        )

    meta_backbone_names = meta.get("backbone_names") or (
        [meta["backbone_name"]] if meta.get("backbone_name") else None
    )
    n_backbones = int(meta.get("n_backbones", len(meta_backbone_names) if meta_backbone_names else 1))
    ensemble_mode = str(meta.get("ensemble_mode", bloom_cfg.ensemble_mode))
    ensemble_temperature = float(meta.get("ensemble_temperature", bloom_cfg.ensemble_temperature))
    ensemble_weights = meta.get("ensemble_weights", bloom_cfg.ensemble_weights)
    per_backbone_centers: list[torch.Tensor | None] = list(
        meta.get("_per_backbone_centers") or [meta.get("_embedding_center")]
    )
    per_backbone_protos: list[dict[str, torch.Tensor]] = list(
        meta.get("_per_backbone_prototypes") or ([prototypes] if prototypes else [])
    )
    per_backbone_states: list[dict[str, torch.Tensor]] = list(
        meta.get("_per_backbone_states") or ([backbone_state] if backbone_state else [])
    )
    per_backbone_probe_params: list[tuple[torch.Tensor, torch.Tensor] | None] = list(
        meta.get("_per_backbone_probe_params") or []
    )
    per_backbone_probe_weights: list[float] = [
        float(w) for w in (meta.get("per_backbone_probe_weights") or [])
    ]
    probe_mode = str(meta.get("probe_mode", getattr(bloom_cfg, "probe_mode", "blend")))
    ensemble_calibrate_confidence = bool(
        meta.get(
            "ensemble_calibrate_confidence",
            getattr(bloom_cfg, "ensemble_calibrate_confidence", True),
        )
    )

    def _build_bank_from_proto_dict(
        proto_dict: Mapping[str, torch.Tensor],
        scoring_mode: str,
        centroid_weight: float,
    ) -> PrototypeBank:
        bank = PrototypeBank(
            max_prototypes_per_class=bloom_cfg.max_prototypes_per_class,
            update_mode=bloom_cfg.prototype_update_mode,
            ema_momentum=bloom_cfg.ema_momentum,
            anchor_seeds=bloom_cfg.anchor_seeds,
            scoring_mode=scoring_mode,
            centroid_weight=centroid_weight,
        )
        proto_vecs: list[torch.Tensor] = []
        proto_ids: list[str] = []
        proto_seed_labels: dict[str, list[str]] = {}
        proto_idx = 0
        for cls_name, proto_tensor in proto_dict.items():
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
        return bank

    raw_scoring_mode = meta.get("scoring_mode") or bloom_cfg.scoring_mode
    raw_centroid_weight = meta.get("centroid_weight")
    eff_centroid_weight = float(
        bloom_cfg.centroid_weight if raw_centroid_weight is None else raw_centroid_weight
    )

    def _score_with_optional_probe(
        bank_obj: PrototypeBank,
        emb_tensor: torch.Tensor,
        backbone_idx: int,
        cls_list: Sequence[str],
    ) -> torch.Tensor:
        proto_scores = bank_obj.compute_class_scores(emb_tensor)
        if backbone_idx < len(per_backbone_probe_params) and per_backbone_probe_params[backbone_idx] is not None:
            w_t, b_t = per_backbone_probe_params[backbone_idx]
            if (
                w_t.ndim == 2
                and b_t.ndim == 1
                and w_t.shape[0] == len(cls_list)
                and w_t.shape[1] == emb_tensor.shape[1]
            ):
                probe = SecondaryLinearProbe.from_linear_params(
                    w_t,
                    b_t,
                    cls_list,
                    label_mode=eff_mode,
                )
                probe_probs = probe.predict_proba(emb_tensor)
                p_weight = (
                    float(per_backbone_probe_weights[backbone_idx])
                    if backbone_idx < len(per_backbone_probe_weights)
                    else float(bloom_cfg.probe_weight)
                )
                if probe_probs is not None and p_weight > 0.0:
                    return blend_proto_and_probe_scores(
                        proto_scores,
                        probe_probs,
                        weight=p_weight,
                        probe_mode=probe_mode,  # type: ignore[arg-type]
                        label_mode=eff_mode.value,
                    )
        return proto_scores

    amp_torch_dtype = resolve_amp_dtype(resolved_amp_dtype, resolved_device)
    amp_ctx = (
        torch.amp.autocast(
            device_type="cuda" if resolved_device.startswith("cuda") else "cpu",
            dtype=amp_torch_dtype,
        )
        if amp_torch_dtype is not None
        else contextlib.nullcontext()
    )

    if n_backbones >= 2:
        resolved_names = _normalize_backbone_names(
            eff_task,
            backbone_names=meta_backbone_names,
            smoke_test=smoke_test,
        )
        loaded_backbones: list[torch.nn.Module] | None = None
        if smoke_test or (
            per_backbone_states
            and len(per_backbone_states) == len(resolved_names)
            and all(bool(st) for st in per_backbone_states)
            and all(
                n in ("TinySyntheticViT", "TinySyntheticTextEncoder") or n.startswith("TinySynthetic")
                for n in resolved_names
            )
        ):
            dims = meta.get("per_backbone_dims")
            loaded_backbones = _build_synthetic_backbones(
                eff_task,
                resolved_names,
                image_size=(32, 32),
                embed_dims=dims,
                seed=seed,
            )
            for idx, mod in enumerate(loaded_backbones):
                if idx < len(per_backbone_states) and per_backbone_states[idx]:
                    mod.load_state_dict(per_backbone_states[idx], strict=False)
                mod.eval()

        task = _create_task_plugin(
            eff_task,
            label_mode=eff_mode,
            backbone_name=resolved_names[0],
            backbone_names=resolved_names,
            backbones=loaded_backbones,
            device=resolved_device,
            amp_dtype=resolved_amp_dtype,
            batch_size=batch_size,
            image_size=image_size,
            max_length=max_length,
            synthetic_images=synthetic_images,
            allow_synthetic_fallback=smoke_test,
        )
        with amp_ctx:
            embeddings_list, sample_ids = task.featurize_ensemble(infer_samples, use_cache=False)

        normed_list: list[torch.Tensor] = []
        for idx, emb in enumerate(embeddings_list):
            c_t = per_backbone_centers[idx] if idx < len(per_backbone_centers) else None
            if isinstance(c_t, torch.Tensor):
                emb_norm, _ = center_and_normalize_fp32(emb, center=c_t)
                normed_list.append(emb_norm)
            else:
                normed_list.append(emb)

        if ensemble_mode == "concat":
            embeddings = concat_ensemble_embeddings(normed_list, weights=ensemble_weights)
            bank = _build_bank_from_proto_dict(per_backbone_protos[0], raw_scoring_mode, eff_centroid_weight)
            classes_list = list(bank.classes)
            scores = _score_with_optional_probe(bank, embeddings, 0, classes_list)
        else:
            if len(per_backbone_protos) != len(normed_list):
                raise ValueError(
                    f"Mismatch between saved prototype banks ({len(per_backbone_protos)}) "
                    f"and ensemble backbones ({len(normed_list)})."
                )
            per_scores: list[torch.Tensor] = []
            classes_list = []
            for idx, emb_norm in enumerate(normed_list):
                bank_i = _build_bank_from_proto_dict(
                    per_backbone_protos[idx],
                    raw_scoring_mode,
                    eff_centroid_weight,
                )
                if idx == 0:
                    classes_list = list(bank_i.classes)
                per_scores.append(_score_with_optional_probe(bank_i, emb_norm, idx, classes_list))
            scores, _ = fuse_ensemble_scores(
                per_scores,
                mode="vote" if ensemble_mode == "vote" else "softmax",
                weights=ensemble_weights,
                temperature=ensemble_temperature,
                label_mode=eff_mode.value,
                calibrate_confidence=ensemble_calibrate_confidence,
            )
            embeddings = concat_ensemble_embeddings(normed_list, weights=ensemble_weights)
    else:
        task = _create_task_plugin(
            eff_task,
            label_mode=eff_mode,
            backbone_name=meta.get("backbone_name"),
            device=resolved_device,
            amp_dtype=resolved_amp_dtype,
            batch_size=batch_size,
            image_size=image_size,
            max_length=max_length,
            synthetic_images=synthetic_images,
            allow_synthetic_fallback=smoke_test,
        )
        if isinstance(task.backbone, torch.nn.Module):
            if backbone_state:
                expected_keys = set(task.backbone.state_dict().keys())
                matched_keys = expected_keys & set(backbone_state.keys())
                if not matched_keys:
                    raise RuntimeError(
                        "Loaded backbone state matched 0 expected parameters; "
                        "the saved weights are incompatible with the target backbone."
                    )
                task.backbone.load_state_dict(backbone_state, strict=False)
            task.backbone.eval()

        if not smoke_test and eff_task == "image_cls" and task.backbone_name != "TinySyntheticViT":
            preferred_sz = max(1, int(image_size)) if image_size is not None else task.image_size[0]
            task.image_size = _infer_vision_image_size(task.backbone, preferred_size=preferred_sz)

        with amp_ctx:
            embeddings, sample_ids = task.featurize(infer_samples, use_cache=False)

        center = meta.get("_embedding_center")
        if isinstance(center, torch.Tensor):
            embeddings, _ = center_and_normalize_fp32(embeddings, center=center)

        bank = _build_bank_from_proto_dict(prototypes, raw_scoring_mode, eff_centroid_weight)
        classes_list = list(bank.classes)
        scores = _score_with_optional_probe(bank, embeddings, 0, classes_list)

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
                cls_label = classes_list[int(pred_idx[row_idx].item())]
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
                c for c in range(len(classes_list)) if bool((accepted_m[row_idx, c] & pred_m[row_idx, c]).item())
            ]
            if pos_cols:
                lbls = [classes_list[c] for c in pos_cols]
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
    num_samples = len(sample_ids)
    coverage = float(accepted_count) / float(num_samples) if num_samples > 0 else 0.0
    return {
        "task": eff_task,
        "label_mode": eff_mode.value,
        "num_samples": num_samples,
        "accepted_count": accepted_count,
        "unknown_count": num_samples - accepted_count,
        "coverage": coverage,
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
    db_name: str = DEFAULT_DB_NAME,
    fmt: Literal["csv", "jsonl", "folder"] = "csv",
) -> Path:
    """Export current assignments from a SessionStore SQLite database."""
    resolved_db_path = _resolve_session_db_path(session_db, db_name)
    resolved_sid = _resolve_latest_session_id(resolved_db_path, session_id)
    store = SessionStore(resolved_db_path)
    try:
        assignments = store.get_current_assignments(session_id=resolved_sid)
    finally:
        store.close()
    if data_path is not None:
        samples, _, _ = _load_dataset_for_task(task_name, data_path)
    else:
        modality: Literal["image", "text"] = "image" if task_name == "image_cls" else "text"
        samples = _restore_samples_from_output_dir(
            resolved_db_path,
            sorted(assignments.keys()),
            default_modality=modality,
        )
    return export_predictions(samples, assignments, output_dir, fmt=fmt)


def run_hub_push_dataset_pipeline(
    *,
    source_dir: str | Path,
    repo_id: str,
    subset: str = "default",
    split: str = "train",
    secret_name: str = "HF_TOKEN",
    token: str | None = None,
    private: bool = False,
    commit_message: str | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """Push an exported filtered dataset from source_dir to a Hugging Face Dataset repo."""
    hub = HFHubManager(
        repo_id=repo_id,
        token=token,
        secret_name=secret_name,
        repo_type="dataset",
    )
    return hub.push_filtered_dataset(
        source_dir,
        subset=subset,
        split=split,
        commit_message=commit_message,
        private=private,
        strict=strict,
    )


def run_hub_push_pipeline(
    *,
    source_dir: str | Path,
    repo_id: str,
    path_in_repo: str = "weights",
    secret_name: str = "HF_TOKEN",
    token: str | None = None,
    repo_type: str = "model",
    private: bool = False,
    commit_message: str | None = None,
    include_checkpoints: bool = False,
    strict: bool = False,
) -> dict[str, Any]:
    """Push generated inference state, prototypes, and metrics to Hugging Face Hub."""
    hub = HFHubManager(
        repo_id=repo_id,
        token=token,
        secret_name=secret_name,
        repo_type=repo_type,
    )
    ignore_patterns = None if include_checkpoints else ["checkpoints/*", "checkpoints/**"]
    return hub.upload_artifacts(
        source_dir,
        path_in_repo=path_in_repo,
        commit_message=commit_message,
        private=private,
        ignore_patterns=ignore_patterns,
        strict=strict,
    )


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


@app.command("bloom")
def cmd_bloom(
    task: str = "image_cls",
    label_mode: str = "single_label",
    config: str | None = None,
    data: str | None = None,
    seeds: str | None = None,
    seeds_per_class: int | None = None,
    backbone: str | None = None,
    backbones: str | None = None,
    ensemble_mode: str | None = None,
    ensemble_temperature: float | None = None,
    output_dir: str = "Outputs/bloom",
    assets_dir: str = "Assets",
    db_name: str = DEFAULT_DB_NAME,
    export_format: str = "csv",
    smoke_test: bool = False,
    visualize: bool = False,
    seed: int = 42,
    device: str = "auto",
    batch_size: int | None = None,
    image_size: int | None = None,
    max_length: int | None = None,
    amp_dtype: str | None = None,
    hf_split: str | None = None,
    hf_subset: str | None = None,
    image_col: str | None = None,
    max_samples: int | None = None,
    sample_fraction: float | None = None,
) -> None:
    """Run iterative Bloom expansion and export labeled outputs."""
    result = run_train_pipeline(
        task_name=task,  # type: ignore[arg-type]
        label_mode=label_mode,
        config_path=config,
        data_path=data,
        seeds_path=seeds,
        seeds_per_class=seeds_per_class,
        backbone_name=backbone,
        backbone_names=backbones,
        ensemble_mode=ensemble_mode,
        ensemble_temperature=ensemble_temperature,
        run_bloom=True,
        output_dir=output_dir,
        assets_dir=assets_dir,
        db_name=db_name,
        export_format=export_format,  # type: ignore[arg-type]
        smoke_test=smoke_test,
        visualize=visualize,
        seed=seed,
        device=device,
        batch_size=batch_size,
        image_size=image_size,
        max_length=max_length,
        amp_dtype=amp_dtype,
        hf_split=hf_split,
        hf_subset=hf_subset,
        image_col=image_col,
        max_samples=max_samples,
        sample_fraction=sample_fraction,
    )
    bloom_res = result.get("bloom_result") or {}
    print(
        f"Bloom completed | task={task} coverage={bloom_res.get('coverage', 0.0):.3f} "
        f"exported={result.get('exported_path')}"
    )


@app.command("hub-push")
def cmd_hub_push(
    source_dir: str = "Outputs/train_image_cls",
    repo_id: str = "",
    path_in_repo: str = "weights",
    secret_name: str = "HF_TOKEN",
    token: str | None = None,
    repo_type: str = "model",
    private: bool = False,
    commit_message: str | None = None,
    include_checkpoints: bool = False,
    strict: bool = False,
) -> None:
    """Upload generated weights and artifacts from source_dir to Hugging Face Hub."""
    if not repo_id.strip():
        raise ValueError("--repo-id is required for hub-push.")
    result = run_hub_push_pipeline(
        source_dir=source_dir,
        repo_id=repo_id,
        path_in_repo=path_in_repo,
        secret_name=secret_name,
        token=token,
        repo_type=repo_type,
        private=private,
        commit_message=commit_message,
        include_checkpoints=include_checkpoints,
        strict=strict,
    )
    print(
        f"Hub push | pushed={result.get('pushed_remote')} repo={result.get('repo_id')} "
        f"path={result.get('path_in_repo')} url={result.get('remote_url')} reason={result.get('reason')}"
    )


@app.command("hub-push-dataset")
def cmd_hub_push_dataset(
    source_dir: str = "Outputs/train_image_cls/filtered_dataset",
    repo_id: str = "",
    subset: str = "default",
    split: str = "train",
    secret_name: str = "HF_TOKEN",
    token: str | None = None,
    private: bool = False,
    commit_message: str | None = None,
    strict: bool = False,
) -> None:
    """Upload exported filtered dataset from source_dir to a Hugging Face Dataset repo."""
    if not repo_id.strip():
        raise ValueError("--repo-id is required for hub-push-dataset.")
    result = run_hub_push_dataset_pipeline(
        source_dir=source_dir,
        repo_id=repo_id,
        subset=subset,
        split=split,
        secret_name=secret_name,
        token=token,
        private=private,
        commit_message=commit_message,
        strict=strict,
    )
    print(
        f"Hub push dataset | pushed={result.get('pushed_remote')} repo={result.get('repo_id')} "
        f"subset={result.get('subset')} split={result.get('split')} rows={result.get('num_rows')} "
        f"url={result.get('remote_url')} reason={result.get('reason')}"
    )


@app.command("eval")
def cmd_eval(
    config: str | None = None,
    session_db: str | None = None,
    session_id: str | None = None,
    db_name: str = DEFAULT_DB_NAME,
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
        db_name=db_name,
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
    db_name: str = DEFAULT_DB_NAME,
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
        db_name=db_name,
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
