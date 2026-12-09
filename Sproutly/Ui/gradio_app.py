"""Minimal 4-tab Gradio UI and state controller for Sproutly."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import torch
from PIL import Image

from Sproutly.Core.hardware import HardwareProfile, detect_hardware
from Sproutly.Core.schemas import (
    BloomConfig,
    LabelAssignment,
    LabelMode,
    RoundSummary,
    SampleRecord,
    TaskType,
)
from Sproutly.Core.session import SessionStore
from Sproutly.Data import import_image_folder, import_tabular
from Sproutly.Engine import (
    BloomEngine,
    InteractiveCallbackAuditor,
    PrototypeBank,
)
from Sproutly.Modules.bloom_ops import concat_ensemble_embeddings
from Sproutly.Tasks import ImageClassificationTask, TaskPlugin, TextClassificationTask
from Sproutly.Utils.repro import load_yaml_config
from Sproutly.Utils.visualize import plot_embedding_projection

try:
    import gradio as gr
except ImportError:
    gr = None  # type: ignore[assignment]

HAS_GRADIO: bool = gr is not None


def _default_ui_dir() -> Path:
    cache_root = Path(os.environ.get("SPROUTLY_CACHE_DIR", Path.home() / ".cache" / "sproutly"))
    return cache_root / "ui_sessions"


def _load_optional_yaml(filename: str) -> dict[str, Any]:
    """Load Configs/<filename> when present and PyYAML is installed."""
    candidates = (
        Path.cwd() / "Configs" / filename,
        Path(__file__).resolve().parents[2] / "Configs" / filename,
    )
    for path in candidates:
        if path.is_file():
            try:
                return load_yaml_config(path)
            except ImportError:
                return {}
    return {}


def _lookup_ui_model_spec(
    task_name: Literal["image_cls", "text_cls"],
    backbone_name: str,
) -> dict[str, Any]:
    """Look up model metadata from Configs/models.yaml when available."""
    models_cfg = _load_optional_yaml("models.yaml")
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


def _infer_ui_image_size(backbone_name: str) -> tuple[int, int]:
    """Infer image spatial size for UI tasks (32x32 synthetic, >=224x224 real)."""
    if backbone_name == "TinySyntheticViT":
        return (32, 32)
    spec = _lookup_ui_model_spec("image_cls", backbone_name)
    raw_size = spec.get("image_size")
    base_size = int(raw_size[0] if isinstance(raw_size, (tuple, list)) else raw_size) if raw_size else 224
    base_size = max(1, base_size)
    raw_ps = spec.get("patch_size")
    patch_size = int(raw_ps) if raw_ps else 0
    if patch_size <= 0:
        match = re.search(r"patch(\d+)", backbone_name.lower())
        if match:
            patch_size = int(match.group(1))
    if patch_size > 0 and base_size % patch_size != 0:
        base_size = max(patch_size, ((base_size + patch_size - 1) // patch_size) * patch_size)
    return (base_size, base_size)


def _infer_ui_max_length(backbone_name: str) -> int:
    """Infer token max_length for UI text tasks (64 synthetic, 256+ real)."""
    if backbone_name == "TinySyntheticTextEncoder":
        return 64
    spec = _lookup_ui_model_spec("text_cls", backbone_name)
    raw_len = spec.get("max_length")
    if raw_len is not None:
        return max(1, int(raw_len))
    return 256


def _load_default_bloom_config() -> BloomConfig:
    raw = _load_optional_yaml("bloom.yaml")
    return BloomConfig.from_dict(raw) if raw else BloomConfig()


def _parse_backbone_list(primary: str, extra: str | Sequence[str] | None = None) -> list[str]:
    """Merge primary backbone with comma-separated or sequence extra backbones."""
    items: list[str] = []
    if primary.strip():
        items.append(primary.strip())
    if isinstance(extra, str):
        items.extend(part.strip() for part in extra.split(",") if part.strip())
    elif extra is not None:
        items.extend(str(part).strip() for part in extra if str(part).strip())
    return list(dict.fromkeys(items))


def _parse_label_mode(value: LabelMode | str) -> LabelMode:
    return value if isinstance(value, LabelMode) else LabelMode(value)


def _parse_labels_string(raw: str, label_mode: LabelMode, delimiter: str = ";") -> list[str]:
    text = raw.strip()
    if not text:
        return []
    parts = [p.strip() for p in text.replace(",", delimiter).split(delimiter) if p.strip()]
    if label_mode == LabelMode.SINGLE_LABEL and parts:
        return [parts[0]]
    return list(dict.fromkeys(parts))


def _build_synthetic_dataset(
    task_name: Literal["image_cls", "text_cls"],
    label_mode: LabelMode,
    num_samples: int = 12,
    seed: int = 42,
) -> tuple[list[SampleRecord], dict[str, list[str]], dict[str, torch.Tensor] | None]:
    """Create a small deterministic offline dataset with initial seeds for UI demos."""
    num_samples = max(4, int(num_samples))
    gen = torch.Generator().manual_seed(seed)
    classes = ["alpha", "beta"]
    samples: list[SampleRecord] = []
    seed_labels: dict[str, list[str]] = {}
    synthetic_images: dict[str, torch.Tensor] | None = {} if task_name == "image_cls" else None

    for idx in range(num_samples):
        sid = f"syn_{idx:03d}"
        cls_idx = idx % len(classes)
        cls_name = classes[cls_idx]
        if task_name == "image_cls":
            base = torch.zeros(3, 32, 32, dtype=torch.float32)
            base[cls_idx % 3] = 0.85
            noise = 0.1 * torch.randn(3, 32, 32, generator=gen)
            assert synthetic_images is not None
            synthetic_images[sid] = (base + noise).clamp(0.0, 1.0)
            samples.append(SampleRecord(id=sid, uri_or_text=f"synthetic://{sid}.png", modality="image"))
        else:
            phrase = (
                f"{cls_name} domain sample item {idx} clear pattern"
                if cls_idx == 0
                else f"{cls_name} target document token {idx} distinct signal"
            )
            samples.append(SampleRecord(id=sid, uri_or_text=phrase, modality="text"))

        # Mark the first 2 samples per class as initial human seeds.
        if idx < 4:
            if label_mode == LabelMode.MULTI_LABEL and idx == 3:
                seed_labels[sid] = ["alpha", "beta"]
            else:
                seed_labels[sid] = [cls_name]

    return samples, seed_labels, synthetic_images


@dataclass
class _RoundSnapshot:
    """In-memory snapshot to pair PrototypeBank state with SessionStore rollback."""

    round_idx: int
    tau_sim: float
    consecutive_rollbacks: int
    proto_snapshots: list[dict[str, torch.Tensor]] = field(default_factory=list)


@dataclass
class UIAppState:
    """Mutable session state managed by SproutlyUIController."""

    session_dir: Path
    session_id: str | None = None
    session_store: SessionStore | None = None
    hardware: HardwareProfile = field(default_factory=detect_hardware)
    task_name: Literal["image_cls", "text_cls"] = "image_cls"
    label_mode: LabelMode = LabelMode.SINGLE_LABEL
    backbone_name: str = "TinySyntheticViT"
    backbone_names: list[str] = field(default_factory=lambda: ["TinySyntheticViT"])
    extra_backbones: list[str] = field(default_factory=list)
    ensemble_mode: str = field(default_factory=lambda: _load_default_bloom_config().ensemble_mode)
    ensemble_temperature: float = field(default_factory=lambda: _load_default_bloom_config().ensemble_temperature)
    task: TaskPlugin | None = None
    samples: list[SampleRecord] = field(default_factory=list)
    synthetic_images: dict[str, torch.Tensor] | None = None
    seed_labels: dict[str, list[str]] = field(default_factory=dict)
    embeddings: torch.Tensor | None = None
    per_backbone_embeddings: list[torch.Tensor] | None = None
    sample_ids: list[str] = field(default_factory=list)
    assignments: dict[str, LabelAssignment] = field(default_factory=dict)
    round_summaries: list[RoundSummary] = field(default_factory=list)
    current_round: int = 0
    tau_sim_current: float = field(default_factory=lambda: _load_default_bloom_config().tau_sim)
    last_input_tau_sim: float | None = None
    consecutive_rollbacks: int = 0
    prototype_bank: PrototypeBank | None = None
    per_backbone_banks: list[PrototypeBank] = field(default_factory=list)
    undo_stack: list[_RoundSnapshot] = field(default_factory=list)
    last_projection_path: Path | None = None


class SproutlyUIController:
    """Backend state controller decoupling Gradio UI callbacks from widget wiring."""

    def __init__(self, session_dir: str | Path | None = None) -> None:
        resolved_dir = Path(session_dir) if session_dir is not None else _default_ui_dir()
        resolved_dir.mkdir(parents=True, exist_ok=True)
        self.state = UIAppState(session_dir=resolved_dir)

    def close(self) -> None:
        """Close the active SessionStore handle if open."""
        if self.state.session_store is not None:
            try:
                self.state.session_store.close()
            except Exception:
                pass
            self.state.session_store = None

    # ------------------------------------------------------------------
    # Tab 1: Hardware Preset & Dataset Loading
    # ------------------------------------------------------------------

    def get_hardware_summary(self) -> str:
        """Detect hardware and format a readable preset summary."""
        hw = detect_hardware()
        self.state.hardware = hw
        gpu_label = hw.gpu_name or "CPU only"
        return (
            f"Device: {hw.device} ({gpu_label}) | VRAM: {hw.vram_gb:.2f} GB | "
            f"RAM: {hw.ram_gb:.2f} GB | Cores: {hw.cpu_count} | "
            f"Preset: {hw.recommended_preset} | Batch Size: {hw.batch_size} | AMP: {hw.amp_dtype}"
        )

    def _build_task(
        self,
        task_name: Literal["image_cls", "text_cls"],
        label_mode: LabelMode,
        backbone_name: str | None,
        synthetic_images: dict[str, torch.Tensor] | None,
        backbone_names: Sequence[str] | None = None,
    ) -> TaskPlugin:
        device = self.state.hardware.device
        amp_dtype = self.state.hardware.amp_dtype
        batch_size = max(1, min(self.state.hardware.batch_size, 32))
        if task_name == "image_cls":
            chosen = backbone_name.strip() if backbone_name and backbone_name.strip() else "TinySyntheticViT"
            resolved_names = _parse_backbone_list(chosen, backbone_names[1:] if backbone_names else None)
            if backbone_names:
                resolved_names = _parse_backbone_list(backbone_names[0], backbone_names[1:]) or [chosen]
                chosen = resolved_names[0]
            image_size = _infer_ui_image_size(chosen)
            return ImageClassificationTask(
                label_mode=label_mode,
                backbone_name=chosen,
                backbone_names=resolved_names,
                image_size=image_size,
                batch_size=batch_size,
                device=device,
                amp_dtype=amp_dtype,
                pretrained=False if chosen == "TinySyntheticViT" else True,
                synthetic_images=synthetic_images,
                allow_synthetic_fallback=True,
                hardware=self.state.hardware,
            )
        chosen = backbone_name.strip() if backbone_name and backbone_name.strip() else "TinySyntheticTextEncoder"
        resolved_names = [chosen]
        if backbone_names:
            resolved_names = _parse_backbone_list(backbone_names[0], backbone_names[1:]) or [chosen]
            chosen = resolved_names[0]
        max_length = _infer_ui_max_length(chosen)
        return TextClassificationTask(
            label_mode=label_mode,
            backbone_name=chosen,
            backbone_names=resolved_names,
            max_length=max_length,
            batch_size=batch_size,
            device=device,
            amp_dtype=amp_dtype,
            hardware=self.state.hardware,
        )

    def load_dataset(
        self,
        task_name: Literal["image_cls", "text_cls"] = "image_cls",
        label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
        data_source: Literal["synthetic", "image_folder", "tabular"] = "synthetic",
        data_path: str = "",
        backbone_name: str = "",
        text_col: str = "text",
        label_col: str = "label",
        id_col: str = "",
        delimiter: str = ";",
        synthetic_count: int = 12,
        extra_backbones: str | Sequence[str] | None = None,
        ensemble_mode: str | None = None,
        ensemble_temperature: float | None = None,
    ) -> dict[str, Any]:
        """Load dataset, create SQLite session, and initialize round-0 seed assignments."""
        mode = _parse_label_mode(label_mode)
        samples: list[SampleRecord]
        imported_labels: dict[str, list[str]]
        synthetic_images: dict[str, torch.Tensor] | None = None

        try:
            if data_source == "synthetic":
                samples, imported_labels, synthetic_images = _build_synthetic_dataset(
                    task_name=task_name,
                    label_mode=mode,
                    num_samples=synthetic_count,
                )
            elif data_source == "image_folder":
                if not data_path.strip():
                    return self._error_payload("Please provide an image folder path.")
                if task_name != "image_cls":
                    return self._error_payload("image_folder source requires task 'image_cls'.")
                samples, imported_labels = import_image_folder(Path(data_path.strip()))
            elif data_source == "tabular":
                if not data_path.strip():
                    return self._error_payload("Please provide a CSV or JSONL file path.")
                modality: Literal["image", "text"] = "image" if task_name == "image_cls" else "text"
                samples, imported_labels = import_tabular(
                    Path(data_path.strip()),
                    text_col=text_col.strip() or "text",
                    label_col=label_col.strip() or None,
                    id_col=id_col.strip() or None,
                    modality=modality,
                    label_mode=mode,
                    delimiter=delimiter or ";",
                )
            else:
                return self._error_payload(f"Unsupported data source: {data_source}")
        except Exception as exc:
            return self._error_payload(f"Failed to load dataset: {exc}")

        if not samples:
            return self._error_payload("Dataset is empty; no samples were loaded.")

        default_backbone = "TinySyntheticViT" if task_name == "image_cls" else "TinySyntheticTextEncoder"
        chosen_backbone = backbone_name.strip() or default_backbone
        backbone_list = _parse_backbone_list(chosen_backbone, extra_backbones)
        task = self._build_task(
            task_name,
            mode,
            chosen_backbone,
            synthetic_images,
            backbone_names=backbone_list,
        )

        # Close previous SQLite connection before opening a new dataset session.
        self.close()
        db_path = self.state.session_dir / "session.db"
        store = SessionStore(db_path)
        task_type = TaskType.IMAGE_CLS if task_name == "image_cls" else TaskType.TEXT_CLS
        default_bloom = _load_default_bloom_config()
        resolved_mode = str(ensemble_mode).strip() if ensemble_mode and str(ensemble_mode).strip() else default_bloom.ensemble_mode
        resolved_temp = float(ensemble_temperature) if ensemble_temperature is not None else default_bloom.ensemble_temperature
        session_id = store.create_session(
            task_type=task_type,
            label_mode=mode,
            config={
                "backbone": chosen_backbone,
                "backbone_names": backbone_list,
                "ensemble_mode": resolved_mode,
                "ensemble_temperature": resolved_temp,
                "data_source": data_source,
            },
        )

        # Save initial seed assignments at round 0.
        assignments: dict[str, LabelAssignment] = {}
        seed_labels: dict[str, list[str]] = {}
        seed_assignments: list[LabelAssignment] = []
        for sid, labels in imported_labels.items():
            clean_labels = [lbl for lbl in labels if lbl]
            if not clean_labels:
                continue
            seed_labels[sid] = clean_labels
            asn = LabelAssignment(
                sample_id=sid,
                labels=clean_labels,
                source="human",
                round_idx=0,
                confidence=1.0,
                status="seed",
            )
            assignments[sid] = asn
            seed_assignments.append(asn)

        if seed_assignments:
            store.save_assignments(0, seed_assignments, session_id=session_id)

        self.state.session_store = store
        self.state.session_id = session_id
        self.state.task_name = task_name
        self.state.label_mode = mode
        self.state.backbone_name = chosen_backbone
        self.state.backbone_names = backbone_list
        self.state.extra_backbones = backbone_list[1:]
        self.state.ensemble_mode = resolved_mode
        self.state.ensemble_temperature = resolved_temp
        self.state.task = task
        self.state.samples = samples
        self.state.synthetic_images = synthetic_images
        self.state.seed_labels = seed_labels
        self.state.embeddings = None
        self.state.per_backbone_embeddings = None
        self.state.sample_ids = [s.id for s in samples]
        self.state.assignments = assignments
        self.state.round_summaries = []
        self.state.current_round = 0
        self.state.tau_sim_current = default_bloom.tau_sim
        self.state.last_input_tau_sim = None
        self.state.consecutive_rollbacks = 0
        self.state.prototype_bank = None
        self.state.per_backbone_banks = []
        self.state.undo_stack = []
        self.state.last_projection_path = None

        return {
            "ok": True,
            "message": f"Loaded {len(samples)} samples ({len(seed_labels)} seeds) in session {session_id}.",
            "session_id": session_id,
            "sample_count": len(samples),
            "seed_count": len(seed_labels),
            "tau_sim": self.state.tau_sim_current,
            "image_previews": self.get_image_preview_items(),
            "preview_rows": self.get_sample_preview_rows(),
            "assignments_rows": self.get_assignments_rows(),
            "review_rows": self.get_review_queue_rows(),
            "round_rows": self.get_round_rows(),
        }

    # ------------------------------------------------------------------
    # Tab 2: Seed Editing & Multi-Backbone Ensemble Configuration
    # ------------------------------------------------------------------

    def _invalidate_banks(self) -> None:
        self.state.prototype_bank = None
        self.state.per_backbone_banks = []

    def _require_session(self) -> str | None:
        if self.state.session_id is None or self.state.session_store is None or not self.state.samples:
            return "Session is empty. Load a dataset in Tab 1 first."
        return None

    def add_seed(self, sample_id: str, labels_str: str) -> dict[str, Any]:
        """Add or update a single human seed label at round 0."""
        err = self._require_session()
        if err:
            return self._error_payload(err)

        sid = sample_id.strip()
        known_ids = {s.id for s in self.state.samples}
        if sid not in known_ids:
            return self._error_payload(f"Unknown sample_id '{sid}'.")

        labels = _parse_labels_string(labels_str, self.state.label_mode)
        if not labels:
            return self._error_payload("Please provide at least one non-empty label.")

        self.state.seed_labels[sid] = labels
        asn = LabelAssignment(
            sample_id=sid,
            labels=labels,
            source="human",
            round_idx=self.state.current_round,
            confidence=1.0,
            status="seed",
        )
        self.state.assignments[sid] = asn
        self._invalidate_banks()
        assert self.state.session_store is not None
        self.state.session_store.save_assignments(
            self.state.current_round,
            [asn],
            session_id=self.state.session_id,
        )
        return {
            "ok": True,
            "message": f"Saved seed '{sid}' -> {labels}. Total seeds: {len(self.state.seed_labels)}.",
            "seed_count": len(self.state.seed_labels),
            "preview_rows": self.get_sample_preview_rows(),
            "assignments_rows": self.get_assignments_rows(),
        }

    def apply_bulk_seeds(self, bulk_text: str) -> dict[str, Any]:
        """Parse bulk seeds from JSON mapping or 'sample_id: label1;label2' lines."""
        err = self._require_session()
        if err:
            return self._error_payload(err)

        raw = bulk_text.strip()
        if not raw:
            return self._error_payload("Bulk seed input is empty.")

        known_ids = {s.id for s in self.state.samples}
        parsed: dict[str, list[str]] = {}
        if raw.startswith("{"):
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                return self._error_payload(f"Invalid JSON bulk seed payload: {exc}")
            if not isinstance(obj, Mapping):
                return self._error_payload("Bulk JSON must map sample_id to label(s).")
            for k, v in obj.items():
                sid = str(k).strip()
                if isinstance(v, (list, tuple)):
                    labels = [str(x).strip() for x in v if str(x).strip()]
                else:
                    labels = _parse_labels_string(str(v), self.state.label_mode)
                if sid in known_ids and labels:
                    parsed[sid] = labels[:1] if self.state.label_mode == LabelMode.SINGLE_LABEL else labels
        else:
            for line in raw.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                sep = ":" if ":" in stripped else ","
                if sep not in stripped:
                    continue
                sid, lbl_part = stripped.split(sep, 1)
                sid = sid.strip()
                labels = _parse_labels_string(lbl_part, self.state.label_mode)
                if sid in known_ids and labels:
                    parsed[sid] = labels

        if not parsed:
            return self._error_payload("No valid sample_id/label pairs matched the loaded dataset.")

        to_save: list[LabelAssignment] = []
        for sid, labels in parsed.items():
            self.state.seed_labels[sid] = labels
            asn = LabelAssignment(
                sample_id=sid,
                labels=labels,
                source="human",
                round_idx=self.state.current_round,
                confidence=1.0,
                status="seed",
            )
            self.state.assignments[sid] = asn
            to_save.append(asn)

        self._invalidate_banks()
        assert self.state.session_store is not None
        self.state.session_store.save_assignments(
            self.state.current_round,
            to_save,
            session_id=self.state.session_id,
        )
        return {
            "ok": True,
            "message": f"Updated {len(to_save)} seeds. Total seeds: {len(self.state.seed_labels)}.",
            "seed_count": len(self.state.seed_labels),
            "preview_rows": self.get_sample_preview_rows(),
            "assignments_rows": self.get_assignments_rows(),
        }

    def extract_features(
        self,
        extra_backbones: str | Sequence[str] | None = None,
        ensemble_mode: str | None = None,
        ensemble_temperature: float | None = None,
    ) -> dict[str, Any]:
        """Extract FP32 L2-normalized embeddings for single or multi-backbone ensemble."""
        err = self._require_session()
        if err:
            return self._error_payload(err)

        if ensemble_mode is not None and str(ensemble_mode).strip():
            self.state.ensemble_mode = str(ensemble_mode).strip()
        if ensemble_temperature is not None:
            self.state.ensemble_temperature = float(ensemble_temperature)

        if extra_backbones is not None:
            new_backbones = _parse_backbone_list(self.state.backbone_name, extra_backbones)
            if new_backbones != self.state.backbone_names:
                self.state.backbone_names = new_backbones
                self.state.extra_backbones = new_backbones[1:]
                self.state.task = self._build_task(
                    self.state.task_name,
                    self.state.label_mode,
                    self.state.backbone_name,
                    self.state.synthetic_images,
                    backbone_names=new_backbones,
                )

        assert self.state.task is not None
        try:
            if len(self.state.backbone_names) > 1 and hasattr(self.state.task, "featurize_ensemble"):
                emb_list, sample_ids = self.state.task.featurize_ensemble(  # type: ignore[attr-defined]
                    self.state.samples,
                    backbone_names=self.state.backbone_names,
                    use_cache=False,
                )
                per_backbone = list(emb_list)
                fused_emb = concat_ensemble_embeddings(per_backbone)
            else:
                embeddings, sample_ids = self.state.task.featurize(self.state.samples, use_cache=False)
                per_backbone = [embeddings]
                fused_emb = embeddings
        except Exception as exc:
            return self._error_payload(f"Feature extraction failed: {exc}")

        self.state.per_backbone_embeddings = per_backbone
        self.state.embeddings = fused_emb
        self.state.sample_ids = list(sample_ids)
        self._invalidate_banks()
        self.state.undo_stack = []
        shapes = [list(e.shape) for e in per_backbone]
        return {
            "ok": True,
            "message": (
                f"Extracted {len(per_backbone)} backbone(s): shapes={shapes}, "
                f"mode={self.state.ensemble_mode}, temp={self.state.ensemble_temperature:.3f}."
            ),
            "embedding_shape": list(fused_emb.shape),
            "per_backbone_shapes": shapes,
            "n_backbones": len(per_backbone),
        }

    def re_featurize_ensemble(
        self,
        extra_backbones: str | Sequence[str] | None = None,
        ensemble_mode: str | None = None,
        ensemble_temperature: float | None = None,
    ) -> dict[str, Any]:
        """Re-extract embeddings after updating ensemble backbones or fusion settings."""
        return self.extract_features(
            extra_backbones=extra_backbones,
            ensemble_mode=ensemble_mode,
            ensemble_temperature=ensemble_temperature,
        )

    # ------------------------------------------------------------------
    # Tab 3: Step-by-Step Bloom, Auto Bloom, Audit/Rollback & Review Queue
    # ------------------------------------------------------------------

    def _build_bloom_config(
        self,
        tau_sim: float | None = None,
        tau_margin: float | None = None,
        rho: float | None = None,
        eps: float | None = None,
        max_prototypes_per_class: int | None = None,
        min_cluster_size: int | None = None,
        audit_sample_size: int | None = None,
        max_rounds: int | None = None,
        auto_calibrate_tau: bool | None = None,
        ensemble_mode: str | None = None,
        ensemble_temperature: float | None = None,
    ) -> BloomConfig:
        cfg = _load_default_bloom_config()
        if auto_calibrate_tau is not None:
            cfg.auto_calibrate_tau = bool(auto_calibrate_tau)
        elif tau_sim is not None or tau_margin is not None:
            # Explicit caller thresholds must not be overwritten by quantile calibration.
            cfg.auto_calibrate_tau = False
        if tau_sim is not None:
            cfg.tau_sim = float(tau_sim)
            cfg.tau_min = min(cfg.tau_min, cfg.tau_sim)
            cfg.tau_max = max(cfg.tau_max, cfg.tau_sim)
        if tau_margin is not None:
            cfg.tau_margin = float(tau_margin)
        if rho is not None:
            cfg.rho = float(rho)
        if eps is not None:
            cfg.eps = float(eps)
        if max_prototypes_per_class is not None:
            cfg.max_prototypes_per_class = max(1, int(max_prototypes_per_class))
        if min_cluster_size is not None:
            cfg.min_cluster_size = max(1, int(min_cluster_size))
        if audit_sample_size is not None:
            cfg.audit_sample_size = max(1, int(audit_sample_size))
        if max_rounds is not None:
            cfg.max_rounds = max(1, int(max_rounds))
        resolved_mode = ensemble_mode if ensemble_mode is not None else self.state.ensemble_mode
        if resolved_mode:
            cfg.ensemble_mode = str(resolved_mode).strip()  # type: ignore[assignment]
        resolved_temp = ensemble_temperature if ensemble_temperature is not None else self.state.ensemble_temperature
        if resolved_temp is not None:
            cfg.ensemble_temperature = float(resolved_temp)
        cfg.__post_init__()
        return cfg

    def _build_auditor(
        self,
        audit_mode: Literal["auto_approve", "queue_for_review"],
        sample_size: int,
        boundary_ratio: float,
        seed: int,
        audit_callback: Callable[[list[LabelAssignment], int], tuple[list[LabelAssignment], float] | list[LabelAssignment]] | None = None,
        rollback_error_mode: Literal["all", "random_only"] = "all",
    ) -> InteractiveCallbackAuditor:
        if audit_callback is not None:
            return InteractiveCallbackAuditor(
                callback=audit_callback,
                sample_size=sample_size,
                boundary_ratio=boundary_ratio,
                seed=seed,
                rollback_error_mode=rollback_error_mode,
            )
        if audit_mode == "queue_for_review":
            def _queue_callback(candidates: list[LabelAssignment], round_idx: int) -> tuple[list[LabelAssignment], float]:
                queued = [
                    LabelAssignment(
                        sample_id=c.sample_id,
                        labels=list(c.labels),
                        source="interactive_queue",
                        round_idx=round_idx,
                        confidence=c.confidence,
                        status="review_queue",
                    )
                    for c in candidates
                ]
                return queued, 0.0

            return InteractiveCallbackAuditor(
                callback=_queue_callback,
                sample_size=sample_size,
                boundary_ratio=boundary_ratio,
                seed=seed,
                rollback_error_mode=rollback_error_mode,
            )
        return InteractiveCallbackAuditor(
            callback=None,
            sample_size=sample_size,
            boundary_ratio=boundary_ratio,
            seed=seed,
            rollback_error_mode=rollback_error_mode,
        )

    def _ensure_ready_for_bloom(self) -> str | None:
        err = self._require_session()
        if err:
            return err
        if not self.state.seed_labels:
            return "No seed labels available. Add at least one seed label in Tab 2."
        if self.state.embeddings is None and self.state.per_backbone_embeddings is None:
            feat_res = self.extract_features()
            if not feat_res["ok"]:
                return str(feat_res["message"])
        return None

    def _get_model_embeddings(self, cfg: BloomConfig) -> list[torch.Tensor]:
        raw_list = self.state.per_backbone_embeddings
        if raw_list is None:
            assert self.state.embeddings is not None
            raw_list = [self.state.embeddings]
        if len(raw_list) >= 2 and cfg.ensemble_mode == "concat":
            return [concat_ensemble_embeddings(raw_list, weights=cfg.ensemble_weights)]
        return list(raw_list)

    def _build_single_bank(self, emb: torch.Tensor, cfg: BloomConfig) -> PrototypeBank:
        bank = PrototypeBank(
            max_prototypes_per_class=cfg.max_prototypes_per_class,
            update_mode=cfg.prototype_update_mode,
            ema_momentum=cfg.ema_momentum,
            anchor_seeds=cfg.anchor_seeds,
            scoring_mode=cfg.scoring_mode,
            centroid_weight=cfg.centroid_weight,
        )
        anchor_labels: dict[str, list[str]] = {
            sid: list(lbls) for sid, lbls in self.state.seed_labels.items() if lbls
        }
        for sid, asn in self.state.assignments.items():
            if asn.status == "reviewed" and asn.labels:
                anchor_labels[sid] = list(asn.labels)
        bank.init_anchors(emb, self.state.sample_ids, anchor_labels)

        # Re-populate dynamic prototypes from committed auto assignments if mid-session.
        sid_to_idx = {sid: idx for idx, sid in enumerate(self.state.sample_ids)}
        auto_by_class: dict[str, list[int]] = {}
        for sid, asn in self.state.assignments.items():
            if asn.status == "auto" and asn.labels and sid in sid_to_idx:
                for lbl in asn.labels:
                    if lbl in bank.classes:
                        auto_by_class.setdefault(lbl, []).append(sid_to_idx[sid])
        for cls_name, idx_list in auto_by_class.items():
            if idx_list:
                bank.update_dynamic(cls_name, emb[idx_list])
        return bank

    def _ensure_prototype_banks(self, cfg: BloomConfig) -> list[PrototypeBank]:
        model_embs = self._get_model_embeddings(cfg)
        if not self.state.per_backbone_banks or len(self.state.per_backbone_banks) != len(model_embs):
            banks = [self._build_single_bank(emb, cfg) for emb in model_embs]
            self.state.per_backbone_banks = banks
            self.state.prototype_bank = banks[0]
            if self.state.current_round == 0 and self.state.last_input_tau_sim is None:
                self.state.tau_sim_current = cfg.tau_sim
                self.state.consecutive_rollbacks = 0
        return self.state.per_backbone_banks

    def _ensure_prototype_bank(self, cfg: BloomConfig) -> PrototypeBank:
        return self._ensure_prototype_banks(cfg)[0]

    def step_bloom_round(
        self,
        tau_sim: float | None = None,
        tau_margin: float | None = None,
        rho: float | None = None,
        eps: float | None = None,
        max_prototypes_per_class: int | None = None,
        min_cluster_size: int | None = None,
        audit_sample_size: int | None = None,
        audit_mode: Literal["auto_approve", "queue_for_review"] = "auto_approve",
        audit_callback: Callable[[list[LabelAssignment], int], tuple[list[LabelAssignment], float] | list[LabelAssignment]] | None = None,
        ensemble_mode: str | None = None,
        ensemble_temperature: float | None = None,
    ) -> dict[str, Any]:
        """Execute one incremental Bloom round via BloomEngine.step_round()."""
        err = self._ensure_ready_for_bloom()
        if err:
            return self._error_payload(err)

        prev_mode = self.state.ensemble_mode
        try:
            cfg = self._build_bloom_config(
                tau_sim=tau_sim,
                tau_margin=tau_margin,
                rho=rho,
                eps=eps,
                max_prototypes_per_class=max_prototypes_per_class,
                min_cluster_size=min_cluster_size,
                audit_sample_size=audit_sample_size,
                ensemble_mode=ensemble_mode,
                ensemble_temperature=ensemble_temperature,
            )
        except Exception as exc:
            return self._error_payload(f"Invalid Bloom configuration: {exc}")
        self.state.ensemble_mode = cfg.ensemble_mode
        self.state.ensemble_temperature = cfg.ensemble_temperature
        if prev_mode != cfg.ensemble_mode and ("concat" in (prev_mode, cfg.ensemble_mode)):
            self._invalidate_banks()

        assert self.state.session_store is not None

        # Ensure every sample_id has a valid initial assignment entry before step_round().
        for sid in self.state.sample_ids:
            if sid not in self.state.assignments:
                if sid in self.state.seed_labels and self.state.seed_labels[sid]:
                    self.state.assignments[sid] = LabelAssignment(
                        sample_id=sid,
                        labels=list(self.state.seed_labels[sid]),
                        source="human",
                        round_idx=0,
                        confidence=1.0,
                        status="seed",
                    )
                else:
                    self.state.assignments[sid] = LabelAssignment(
                        sample_id=sid,
                        labels=[],
                        source="init",
                        round_idx=0,
                        confidence=0.0,
                        status="unknown",
                    )

        # Honor interactive user edits to tau_sim on any round while preserving adaptive steps.
        if tau_sim is not None:
            req_tau = float(tau_sim)
            if self.state.last_input_tau_sim is None or (
                abs(req_tau - self.state.last_input_tau_sim) > 1e-9
                and abs(req_tau - self.state.tau_sim_current) > 1e-9
            ):
                self.state.tau_sim_current = req_tau
            self.state.last_input_tau_sim = req_tau

        model_embs = self._get_model_embeddings(cfg)
        banks = self._ensure_prototype_banks(cfg)
        tau_used = float(self.state.tau_sim_current)
        next_round = self.state.current_round + 1
        total_n = len(self.state.sample_ids)

        pre_snapshot = _RoundSnapshot(
            round_idx=self.state.current_round,
            tau_sim=tau_used,
            consecutive_rollbacks=self.state.consecutive_rollbacks,
            proto_snapshots=[b.snapshot() for b in banks],
        )

        auditor = self._build_auditor(
            audit_mode=audit_mode,
            sample_size=cfg.audit_sample_size,
            boundary_ratio=cfg.audit_boundary_ratio,
            seed=cfg.seed + next_round,
            audit_callback=audit_callback,
            rollback_error_mode=cfg.audit_error_mode,
        )
        engine = BloomEngine(cfg, label_mode=self.state.label_mode)
        prev_log_count = len(self.state.session_store.get_round_summaries(self.state.session_id))
        step_embs: torch.Tensor | Sequence[torch.Tensor] = (
            model_embs[0] if len(model_embs) == 1 else model_embs
        )
        step_banks: PrototypeBank | Sequence[PrototypeBank] = (
            banks[0] if len(banks) == 1 else banks
        )
        step_res = engine.step_round(
            round_idx=next_round,
            embeddings=step_embs,
            sample_ids=self.state.sample_ids,
            bank=step_banks,
            assignments=self.state.assignments,
            current_tau_sim=tau_used,
            auditor=auditor,
            consecutive_rollbacks=self.state.consecutive_rollbacks,
            session_store=self.state.session_store,
            session_id=self.state.session_id,
        )

        summary: RoundSummary = step_res["summary"]
        self.state.assignments = dict(step_res["assignments"])
        self.state.tau_sim_current = float(step_res["next_tau_sim"])
        self.state.consecutive_rollbacks = int(step_res["consecutive_rollbacks"])
        self.state.round_summaries = self.state.session_store.get_round_summaries(self.state.session_id)

        if step_res.get("stop_reason") == "pool_exhausted" and len(self.state.round_summaries) == prev_log_count:
            return {
                "ok": True,
                "message": f"No unlabeled candidates left (coverage={summary.coverage:.2%}).",
                "round_summary": None,
                "tau_sim": self.state.tau_sim_current,
                "assignments_rows": self.get_assignments_rows(),
                "review_rows": self.get_review_queue_rows(),
                "round_rows": self.get_round_rows(),
            }

        if bool(step_res["rolled_back"]):
            return {
                "ok": True,
                "message": (
                    f"Round {next_round} rolled back automatically "
                    f"(audit_error_rate={summary.audit_error_rate:.2%} > eps={cfg.eps:.2%}). "
                    f"Tightened tau_sim -> {self.state.tau_sim_current:.3f}."
                ),
                "round_summary": summary,
                "tau_sim": self.state.tau_sim_current,
                "assignments_rows": self.get_assignments_rows(),
                "review_rows": self.get_review_queue_rows(),
                "round_rows": self.get_round_rows(),
            }

        self.state.undo_stack.append(pre_snapshot)
        self.state.current_round = next_round
        return {
            "ok": True,
            "message": (
                f"Round {next_round} completed: accepted={summary.accepted_count}, "
                f"review_queue={summary.review_count}, unknown={summary.unknown_count}, "
                f"coverage={summary.coverage:.2%} ({total_n} total)."
            ),
            "round_summary": summary,
            "tau_sim": self.state.tau_sim_current,
            "assignments_rows": self.get_assignments_rows(),
            "review_rows": self.get_review_queue_rows(),
            "round_rows": self.get_round_rows(),
        }

    def run_auto_bloom(
        self,
        tau_sim: float | None = None,
        tau_margin: float | None = None,
        rho: float | None = None,
        eps: float | None = None,
        max_prototypes_per_class: int | None = None,
        min_cluster_size: int | None = None,
        audit_sample_size: int | None = None,
        max_rounds: int = 4,
        audit_mode: Literal["auto_approve", "queue_for_review"] = "auto_approve",
        ensemble_mode: str | None = None,
        ensemble_temperature: float | None = None,
    ) -> dict[str, Any]:
        """Run full BloomEngine loop from current seeds and sync SessionStore."""
        err = self._ensure_ready_for_bloom()
        if err:
            return self._error_payload(err)

        try:
            cfg = self._build_bloom_config(
                tau_sim=tau_sim,
                tau_margin=tau_margin,
                rho=rho,
                eps=eps,
                max_prototypes_per_class=max_prototypes_per_class,
                min_cluster_size=min_cluster_size,
                audit_sample_size=audit_sample_size,
                max_rounds=max_rounds,
                ensemble_mode=ensemble_mode,
                ensemble_temperature=ensemble_temperature,
            )
        except Exception as exc:
            return self._error_payload(f"Invalid Bloom configuration: {exc}")
        self.state.ensemble_mode = cfg.ensemble_mode
        self.state.ensemble_temperature = cfg.ensemble_temperature
        assert self.state.session_store is not None

        # Combine initial seeds and human-reviewed labels as trusted anchors before resetting SQLite rounds.
        effective_seeds: dict[str, list[str]] = {k: list(v) for k, v in self.state.seed_labels.items()}
        for sid, asn in self.state.assignments.items():
            if asn.status == "reviewed" and asn.labels:
                effective_seeds[sid] = list(asn.labels)

        if self.state.session_id is not None:
            self.state.session_store.rollback_to_round(0, session_id=self.state.session_id)

        auditor = self._build_auditor(
            audit_mode=audit_mode,
            sample_size=cfg.audit_sample_size,
            boundary_ratio=cfg.audit_boundary_ratio,
            seed=cfg.seed,
            rollback_error_mode=cfg.audit_error_mode,
        )
        engine = BloomEngine(cfg, label_mode=self.state.label_mode)
        run_embs: torch.Tensor | Sequence[torch.Tensor]
        if self.state.per_backbone_embeddings and len(self.state.per_backbone_embeddings) > 1:
            run_embs = self.state.per_backbone_embeddings
        else:
            assert self.state.embeddings is not None
            run_embs = self.state.embeddings

        result = engine.run(
            embeddings=run_embs,
            sample_ids=self.state.sample_ids,
            seed_labels=effective_seeds,
            auditor=auditor,
            session=self.state.session_store,
        )

        self.state.assignments = dict(result["assignments"])
        self.state.round_summaries = list(result["rounds"])
        completed_rounds = [r.round_idx for r in self.state.round_summaries if not r.rolled_back]
        self.state.current_round = max(completed_rounds) if completed_rounds else 0
        self.state.tau_sim_current = (
            float(self.state.round_summaries[-1].tau_sim_used)
            if self.state.round_summaries
            else cfg.tau_sim
        )
        self.state.last_input_tau_sim = None
        result_banks = list(result.get("per_backbone_banks") or [])
        self.state.per_backbone_banks = result_banks
        self.state.prototype_bank = result_banks[0] if result_banks else None
        self.state.undo_stack = []

        return {
            "ok": True,
            "message": (
                f"Auto Bloom finished in {len(self.state.round_summaries)} round(s); "
                f"coverage={float(result['coverage']):.2%}, human_cost={result['human_cost']}, "
                f"n_backbones={result.get('n_backbones', 1)} ({result.get('ensemble_mode', cfg.ensemble_mode)})."
            ),
            "coverage": float(result["coverage"]),
            "human_cost": int(result["human_cost"]),
            "n_backbones": int(result.get("n_backbones", 1)),
            "ensemble_mode": str(result.get("ensemble_mode", cfg.ensemble_mode)),
            "tau_sim": self.state.tau_sim_current,
            "assignments_rows": self.get_assignments_rows(),
            "review_rows": self.get_review_queue_rows(),
            "round_rows": self.get_round_rows(),
        }

    def undo_round(self) -> dict[str, Any]:
        """Roll back the most recent committed Bloom round via SessionStore."""
        err = self._require_session()
        if err:
            return self._error_payload(err)

        assert self.state.session_store is not None
        db_history = self.state.session_store.export_history(self.state.session_id)
        db_current_round = int(db_history["session"]["current_round"])
        effective_round = min(self.state.current_round, db_current_round)
        if effective_round <= 0:
            self.state.current_round = db_current_round
            self.state.round_summaries = self.state.session_store.get_round_summaries(self.state.session_id)
            self.state.undo_stack = []
            return {
                "ok": False,
                "message": "Already at Round 0 (human seeds only). Nothing to undo.",
                "current_round": self.state.current_round,
                "assignments_rows": self.get_assignments_rows(),
                "review_rows": self.get_review_queue_rows(),
                "round_rows": self.get_round_rows(),
            }

        target_round = max(0, min(effective_round - 1, db_current_round))
        try:
            restored = self.state.session_store.rollback_to_round(
                target_round,
                session_id=self.state.session_id,
            )
        except ValueError as exc:
            refreshed = self.state.session_store.export_history(self.state.session_id)
            self.state.current_round = int(refreshed["session"]["current_round"])
            self.state.round_summaries = self.state.session_store.get_round_summaries(self.state.session_id)
            self.state.assignments = self.state.session_store.get_current_assignments(self.state.session_id)
            return {
                "ok": False,
                "message": f"Undo synchronized to Round {self.state.current_round}: {exc}",
                "current_round": self.state.current_round,
                "assignments_rows": self.get_assignments_rows(),
                "review_rows": self.get_review_queue_rows(),
                "round_rows": self.get_round_rows(),
            }

        self.state.assignments = dict(restored)
        self.state.current_round = target_round
        self.state.round_summaries = self.state.session_store.get_round_summaries(self.state.session_id)

        if self.state.undo_stack:
            snap = self.state.undo_stack.pop()
            self.state.tau_sim_current = snap.tau_sim
            self.state.consecutive_rollbacks = snap.consecutive_rollbacks
            if (
                self.state.per_backbone_banks
                and len(self.state.per_backbone_banks) == len(snap.proto_snapshots)
            ):
                for bank, proto_snap in zip(self.state.per_backbone_banks, snap.proto_snapshots):
                    bank.restore(proto_snap)
                self.state.prototype_bank = self.state.per_backbone_banks[0]
            else:
                self._invalidate_banks()
        else:
            # Re-align prototype bank if rounds were executed via Auto Bloom.
            self._invalidate_banks()
        self.state.last_input_tau_sim = None

        return {
            "ok": True,
            "message": f"Rolled back to Round {target_round}. Active assignments: {len(self.state.assignments)}.",
            "current_round": target_round,
            "tau_sim": self.state.tau_sim_current,
            "assignments_rows": self.get_assignments_rows(),
            "review_rows": self.get_review_queue_rows(),
            "round_rows": self.get_round_rows(),
        }

    def submit_review(
        self,
        sample_id: str,
        corrected_labels_str: str = "",
        action: Literal["approve", "relabel", "mark_unknown"] = "approve",
    ) -> dict[str, Any]:
        """Resolve a sample from the Review Queue (or update an existing assignment)."""
        err = self._require_session()
        if err:
            return self._error_payload(err)

        sid = sample_id.strip()
        known_ids = {s.id for s in self.state.samples}
        if sid not in known_ids:
            return self._error_payload(f"Unknown sample_id '{sid}'.")

        existing = self.state.assignments.get(sid)
        if action == "mark_unknown":
            updated = LabelAssignment(
                sample_id=sid,
                labels=[],
                source="human_review",
                round_idx=self.state.current_round,
                confidence=0.0,
                status="unknown",
            )
        elif action == "approve":
            labels = list(existing.labels) if existing and existing.labels else _parse_labels_string(
                corrected_labels_str, self.state.label_mode
            )
            if not labels:
                return self._error_payload(f"Sample '{sid}' has no proposed label to approve; provide one.")
            updated = LabelAssignment(
                sample_id=sid,
                labels=labels,
                source="human_review",
                round_idx=self.state.current_round,
                confidence=1.0,
                status="reviewed",
            )
        elif action == "relabel":
            labels = _parse_labels_string(corrected_labels_str, self.state.label_mode)
            if not labels:
                return self._error_payload("Provide corrected label(s) when action is 'relabel'.")
            updated = LabelAssignment(
                sample_id=sid,
                labels=labels,
                source="human_review",
                round_idx=self.state.current_round,
                confidence=1.0,
                status="reviewed",
            )
        else:
            return self._error_payload(f"Unsupported review action: {action}")

        self.state.assignments[sid] = updated
        self._invalidate_banks()
        assert self.state.session_store is not None
        self.state.session_store.save_assignments(
            self.state.current_round,
            [updated],
            session_id=self.state.session_id,
        )
        return {
            "ok": True,
            "message": f"Updated review for '{sid}' -> status={updated.status}, labels={updated.labels}.",
            "assignments_rows": self.get_assignments_rows(),
            "review_rows": self.get_review_queue_rows(),
        }

    # ------------------------------------------------------------------
    # Tab 4: 2D Embedding Projection & Export
    # ------------------------------------------------------------------

    def render_projection(self, method: str = "umap") -> dict[str, Any]:
        """Plot 2D UMAP/PCA projection of embeddings and return the saved PNG path."""
        err = self._require_session()
        if err:
            return {**self._error_payload(err), "image_path": None}

        if self.state.embeddings is None:
            feat_res = self.extract_features()
            if not feat_res["ok"]:
                return {**self._error_payload(str(feat_res["message"])), "image_path": None}

        assert self.state.embeddings is not None
        labels: list[str] = []
        anchor_mask: list[bool] = []
        for sid in self.state.sample_ids:
            asn = self.state.assignments.get(sid)
            if asn and asn.labels:
                labels.append(";".join(asn.labels))
                anchor_mask.append(asn.status == "seed")
            elif sid in self.state.seed_labels and self.state.seed_labels[sid]:
                labels.append(";".join(self.state.seed_labels[sid]))
                anchor_mask.append(True)
            else:
                labels.append("unknown")
                anchor_mask.append(False)

        save_path = self.state.session_dir / "embedding_projection.png"
        try:
            out_path = plot_embedding_projection(
                self.state.embeddings,
                labels=labels,
                method=method,
                save_path=save_path,
                seed=BloomConfig().seed,
                anchor_mask=anchor_mask,
            )
        except Exception as exc:
            return {**self._error_payload(f"Projection failed: {exc}"), "image_path": None}

        self.state.last_projection_path = out_path
        return {
            "ok": True,
            "message": f"Saved 2D projection ({method}) to {out_path}.",
            "image_path": str(out_path),
        }

    def export_results(
        self,
        output_dir: str = "",
        fmt: Literal["csv", "jsonl", "folder"] = "csv",
    ) -> dict[str, Any]:
        """Export current session assignments via the active TaskPlugin."""
        err = self._require_session()
        if err:
            return {**self._error_payload(err), "export_path": None}

        assert self.state.task is not None
        target_dir = Path(output_dir.strip()) if output_dir.strip() else (self.state.session_dir / "exports")
        try:
            exported = self.state.task.export(
                self.state.samples,
                self.state.assignments,
                target_dir,
                fmt=fmt,
            )
        except Exception as exc:
            return {**self._error_payload(f"Export failed: {exc}"), "export_path": None}

        return {
            "ok": True,
            "message": f"Exported {len(self.state.samples)} records ({fmt}) to {exported}.",
            "export_path": str(exported),
        }

    # ------------------------------------------------------------------
    # Table Formatting & Helpers
    # ------------------------------------------------------------------

    def _compute_coverage(self) -> float:
        total = len(self.state.samples)
        if total == 0:
            return 0.0
        labeled = sum(
            1
            for s in self.state.samples
            if s.id in self.state.assignments
            and self.state.assignments[s.id].status in {"seed", "auto", "reviewed"}
            and bool(self.state.assignments[s.id].labels)
        )
        return float(labeled / total)

    def _error_payload(self, message: str) -> dict[str, Any]:
        return {
            "ok": False,
            "message": message,
            "tau_sim": self.state.tau_sim_current,
            "image_previews": self.get_image_preview_items(),
            "preview_rows": self.get_sample_preview_rows(),
            "assignments_rows": self.get_assignments_rows(),
            "review_rows": self.get_review_queue_rows(),
            "round_rows": self.get_round_rows(),
        }

    def get_image_preview_items(self, limit: int = 12) -> list[tuple[Any, str]]:
        """Build (image_or_path, caption) pairs for Vision gallery preview."""
        if self.state.task_name != "image_cls" or not self.state.samples:
            return []
        items: list[tuple[Any, str]] = []
        for s in self.state.samples[:limit]:
            seeds = ";".join(self.state.seed_labels.get(s.id, []))
            caption = f"{s.id} ({seeds or 'unlabeled'})"
            if self.state.synthetic_images is not None and s.id in self.state.synthetic_images:
                tensor = self.state.synthetic_images[s.id].detach().cpu()
                if tensor.ndim == 3 and tensor.shape[0] in (1, 3):
                    rgb = tensor if tensor.shape[0] == 3 else tensor.repeat(3, 1, 1)
                    arr = (rgb.clamp(0.0, 1.0) * 255.0).to(torch.uint8).permute(1, 2, 0).numpy()
                    items.append((Image.fromarray(arr, mode="RGB"), caption))
                continue
            img_path = Path(s.uri_or_text)
            if img_path.is_file():
                items.append((str(img_path), caption))
        return items

    def get_sample_preview_rows(self, limit: int = 50) -> list[list[Any]]:
        rows: list[list[Any]] = []
        for s in self.state.samples[:limit]:
            seeds = ";".join(self.state.seed_labels.get(s.id, []))
            content = s.uri_or_text[:80]
            rows.append([s.id, s.modality, content, seeds or "(unlabeled)"])
        return rows

    def get_assignments_rows(self, limit: int = 100) -> list[list[Any]]:
        rows: list[list[Any]] = []
        for s in self.state.samples[:limit]:
            asn = self.state.assignments.get(s.id)
            if asn is None:
                rows.append([s.id, "", "unlabeled", 0, 0.0, "none"])
            else:
                rows.append([
                    asn.sample_id,
                    ";".join(asn.labels),
                    asn.status,
                    asn.round_idx,
                    round(float(asn.confidence), 4),
                    asn.source,
                ])
        return rows

    def get_review_queue_rows(self) -> list[list[Any]]:
        rows: list[list[Any]] = []
        for s in self.state.samples:
            asn = self.state.assignments.get(s.id)
            if asn is not None and asn.status in {"review_queue", "unknown"}:
                rows.append([
                    asn.sample_id,
                    ";".join(asn.labels),
                    asn.status,
                    round(float(asn.confidence), 4),
                    s.uri_or_text[:80],
                ])
        return rows

    def get_round_rows(self) -> list[list[Any]]:
        return [
            [
                r.round_idx,
                r.accepted_count,
                r.review_count,
                r.unknown_count,
                round(float(r.audit_error_rate), 4),
                r.rolled_back,
                round(float(r.tau_sim_used), 4),
                round(float(r.coverage), 4),
            ]
            for r in self.state.round_summaries
        ]


def build_gradio_app(
    session_dir: str | Path | None = None,
    *,
    controller: SproutlyUIController | None = None,
) -> Any:
    """Build the 4-tab Gradio Blocks UI with per-session gr.State isolation."""
    if not HAS_GRADIO or gr is None:
        raise ImportError(
            "gradio is required to build the Sproutly UI. Install with `pip install sproutly[ui]`."
        )

    resolved_session_dir = Path(session_dir) if session_dir is not None else _default_ui_dir()
    resolved_session_dir.mkdir(parents=True, exist_ok=True)
    probe_ctrl = controller or SproutlyUIController(session_dir=resolved_session_dir)
    default_bloom = _load_default_bloom_config()

    def _resolve_ctrl(state_ctrl: SproutlyUIController | None) -> SproutlyUIController:
        if isinstance(state_ctrl, SproutlyUIController):
            return state_ctrl
        if controller is not None:
            return controller
        return SproutlyUIController(session_dir=resolved_session_dir)

    with gr.Blocks(title="Sproutly — Seed-to-Bloom Labeling") as demo:
        ctrl_state = gr.State(None)
        gr.Markdown("# Sproutly — Local-First Seed-to-Bloom Labeling")

        with gr.Tab("1. Data & Hardware Preset"):
            hw_box = gr.Textbox(
                label="Hardware Profile & Recommended Preset",
                value=probe_ctrl.get_hardware_summary(),
                interactive=False,
            )
            refresh_hw_btn = gr.Button("Refresh Hardware")
            with gr.Row():
                task_dd = gr.Dropdown(choices=["image_cls", "text_cls"], value="image_cls", label="Task")
                mode_dd = gr.Dropdown(
                    choices=["single_label", "multi_label"], value="single_label", label="Label Mode"
                )
                source_dd = gr.Dropdown(
                    choices=["synthetic", "image_folder", "tabular"], value="synthetic", label="Data Source"
                )
            with gr.Row():
                data_path_tb = gr.Textbox(label="Data Path (Folder / CSV / JSONL)", value="")
                backbone_tb = gr.Textbox(
                    label="Backbone Name (optional)", placeholder="TinySyntheticViT / TinySyntheticTextEncoder"
                )
                syn_count_num = gr.Number(label="Synthetic Sample Count", value=12, precision=0)
            with gr.Row():
                text_col_tb = gr.Textbox(label="Text/URI Column", value="text")
                label_col_tb = gr.Textbox(label="Label Column", value="label")
                id_col_tb = gr.Textbox(label="ID Column (optional)", value="")
                delim_tb = gr.Textbox(label="Multi-label Delimiter", value=";")
            load_btn = gr.Button("Load Dataset & Init Session", variant="primary")
            load_status = gr.Textbox(label="Status", interactive=False)
            image_gallery = gr.Gallery(label="Sample Image Preview (Vision)", columns=4, height="auto")
            preview_df = gr.Dataframe(
                headers=["sample_id", "modality", "content", "seeds"],
                label="Dataset Preview",
                interactive=False,
            )

        with gr.Tab("2. Seeds & Ensemble Config"):
            with gr.Row():
                seed_id_tb = gr.Textbox(label="Sample ID", placeholder="syn_004")
                seed_lbl_tb = gr.Textbox(label="Label(s) (use ';' for multi-label)", placeholder="alpha")
                add_seed_btn = gr.Button("Add / Update Seed")
            bulk_seed_tb = gr.Textbox(
                label="Bulk Seeds (JSON or lines 'sample_id: label1;label2')",
                lines=3,
                placeholder='{"syn_004": ["alpha"], "syn_005": ["beta"]}',
            )
            with gr.Row():
                bulk_seed_btn = gr.Button("Apply Bulk Seeds")
                extract_btn = gr.Button("Extract Embeddings", variant="secondary")
            seed_status = gr.Textbox(label="Seed / Feature Status", interactive=False)

            gr.Markdown("### Multi-Backbone Ensemble Configuration")
            with gr.Row():
                extra_backbones_tb = gr.Textbox(
                    label="Extra Backbones (comma-separated)",
                    placeholder="vit_base_patch16_clip_224.openai",
                    value="",
                )
                ensemble_mode_dd = gr.Dropdown(
                    choices=["softmax", "vote", "concat"],
                    value=default_bloom.ensemble_mode,
                    label="Ensemble Mode",
                )
                ensemble_temp_num = gr.Number(
                    label="Ensemble Temperature",
                    value=default_bloom.ensemble_temperature,
                )
            refeaturize_btn = gr.Button("Re-featurize Ensemble", variant="primary")
            ensemble_status = gr.Textbox(label="Ensemble / Feature Status", interactive=False)

        with gr.Tab("3. Bloom Loop, Audit & Review Queue"):
            with gr.Row():
                tau_sim_num = gr.Number(label="tau_sim", value=default_bloom.tau_sim)
                tau_margin_num = gr.Number(label="tau_margin", value=default_bloom.tau_margin)
                rho_num = gr.Number(label="rho (Cluster Purity)", value=default_bloom.rho)
                eps_num = gr.Number(label="eps (Audit Rollback)", value=default_bloom.eps)
            with gr.Row():
                max_proto_num = gr.Number(
                    label="Max Dynamic Prototypes / Class",
                    value=default_bloom.max_prototypes_per_class,
                    precision=0,
                )
                min_cluster_num = gr.Number(
                    label="Min Cluster Size", value=default_bloom.min_cluster_size, precision=0
                )
                audit_size_num = gr.Number(
                    label="Audit Sample Size", value=default_bloom.audit_sample_size, precision=0
                )
                audit_mode_dd = gr.Dropdown(
                    choices=["auto_approve", "queue_for_review"], value="auto_approve", label="Audit Mode"
                )
            with gr.Row():
                step_bloom_btn = gr.Button("Run 1 Bloom Round", variant="primary")
                auto_bloom_btn = gr.Button("Run Auto Bloom")
                undo_btn = gr.Button("Undo Round (Rollback)", variant="stop")
            bloom_status = gr.Textbox(label="Bloom Round Status", interactive=False)
            rounds_df = gr.Dataframe(
                headers=[
                    "round_idx",
                    "accepted",
                    "review_queue",
                    "unknown",
                    "audit_err",
                    "rolled_back",
                    "tau_sim",
                    "coverage",
                ],
                label="Round History",
                interactive=False,
            )
            review_df = gr.Dataframe(
                headers=["sample_id", "labels", "status", "confidence", "content"],
                label="Review Queue & Unknown Samples",
                interactive=False,
            )
            with gr.Row():
                rev_id_tb = gr.Textbox(label="Review Sample ID")
                rev_lbl_tb = gr.Textbox(label="Corrected Label(s)")
                rev_act_dd = gr.Dropdown(
                    choices=["approve", "relabel", "mark_unknown"], value="approve", label="Action"
                )
                rev_btn = gr.Button("Submit Review")
            assignments_df = gr.Dataframe(
                headers=["sample_id", "labels", "status", "round_idx", "confidence", "source"],
                label="Current Assignments",
                interactive=False,
            )

        with gr.Tab("4. 2D Projection & Export"):
            with gr.Row():
                proj_method_dd = gr.Dropdown(choices=["umap", "pca"], value="umap", label="Projection Method")
                proj_btn = gr.Button("Generate 2D Projection", variant="primary")
            proj_status = gr.Textbox(label="Projection Status", interactive=False)
            proj_image = gr.Image(label="2D Embedding Projection", type="filepath")

            with gr.Row():
                export_dir_tb = gr.Textbox(
                    label="Export Directory", value=str(resolved_session_dir / "exports")
                )
                export_fmt_dd = gr.Dropdown(choices=["csv", "jsonl", "folder"], value="csv", label="Format")
                export_btn = gr.Button("Export Predictions", variant="secondary")
            export_status = gr.Textbox(label="Export Status", interactive=False)

        # Wire UI callbacks through per-session controller state.
        def _on_refresh_hw(state_ctrl: SproutlyUIController | None) -> tuple[SproutlyUIController, str]:
            ctrl = _resolve_ctrl(state_ctrl)
            return ctrl, ctrl.get_hardware_summary()

        def _on_load(
            state_ctrl: SproutlyUIController | None,
            *args: Any,
        ) -> tuple[
            SproutlyUIController,
            str,
            list[tuple[Any, str]],
            list[list[Any]],
            list[list[Any]],
            list[list[Any]],
            list[list[Any]],
            float,
        ]:
            ctrl = _resolve_ctrl(state_ctrl)
            res = ctrl.load_dataset(*args)
            return (
                ctrl,
                str(res["message"]),
                res.get("image_previews", []),
                res.get("preview_rows", []),
                res.get("assignments_rows", []),
                res.get("review_rows", []),
                res.get("round_rows", []),
                float(res.get("tau_sim", ctrl.state.tau_sim_current)),
            )

        def _on_add_seed(
            state_ctrl: SproutlyUIController | None,
            sid: str,
            lbls: str,
        ) -> tuple[SproutlyUIController, str, list[list[Any]], list[list[Any]]]:
            ctrl = _resolve_ctrl(state_ctrl)
            res = ctrl.add_seed(sid, lbls)
            return ctrl, str(res["message"]), res.get("preview_rows", []), res.get("assignments_rows", [])

        def _on_bulk_seed(
            state_ctrl: SproutlyUIController | None,
            bulk: str,
        ) -> tuple[SproutlyUIController, str, list[list[Any]], list[list[Any]]]:
            ctrl = _resolve_ctrl(state_ctrl)
            res = ctrl.apply_bulk_seeds(bulk)
            return ctrl, str(res["message"]), res.get("preview_rows", []), res.get("assignments_rows", [])

        def _on_extract(state_ctrl: SproutlyUIController | None) -> tuple[SproutlyUIController, str]:
            ctrl = _resolve_ctrl(state_ctrl)
            return ctrl, str(ctrl.extract_features()["message"])

        def _on_refeaturize(
            state_ctrl: SproutlyUIController | None,
            extra_backbones: str,
            ensemble_mode: str,
            ensemble_temp: float,
        ) -> tuple[SproutlyUIController, str]:
            ctrl = _resolve_ctrl(state_ctrl)
            res = ctrl.re_featurize_ensemble(
                extra_backbones=extra_backbones,
                ensemble_mode=ensemble_mode,
                ensemble_temperature=float(ensemble_temp),
            )
            return ctrl, str(res["message"])

        def _on_step_bloom(
            state_ctrl: SproutlyUIController | None,
            *args: Any,
        ) -> tuple[SproutlyUIController, str, list[list[Any]], list[list[Any]], list[list[Any]], float]:
            ctrl = _resolve_ctrl(state_ctrl)
            res = ctrl.step_bloom_round(*args)
            return (
                ctrl,
                str(res["message"]),
                res.get("round_rows", []),
                res.get("review_rows", []),
                res.get("assignments_rows", []),
                float(res.get("tau_sim", ctrl.state.tau_sim_current)),
            )

        def _on_auto_bloom(
            state_ctrl: SproutlyUIController | None,
            *args: Any,
        ) -> tuple[SproutlyUIController, str, list[list[Any]], list[list[Any]], list[list[Any]], float]:
            ctrl = _resolve_ctrl(state_ctrl)
            res = ctrl.run_auto_bloom(*args)
            return (
                ctrl,
                str(res["message"]),
                res.get("round_rows", []),
                res.get("review_rows", []),
                res.get("assignments_rows", []),
                float(res.get("tau_sim", ctrl.state.tau_sim_current)),
            )

        def _on_undo(
            state_ctrl: SproutlyUIController | None,
        ) -> tuple[SproutlyUIController, str, list[list[Any]], list[list[Any]], list[list[Any]], float]:
            ctrl = _resolve_ctrl(state_ctrl)
            res = ctrl.undo_round()
            return (
                ctrl,
                str(res["message"]),
                res.get("round_rows", []),
                res.get("review_rows", []),
                res.get("assignments_rows", []),
                float(res.get("tau_sim", ctrl.state.tau_sim_current)),
            )

        def _on_review(
            state_ctrl: SproutlyUIController | None,
            sid: str,
            lbls: str,
            action: str,
        ) -> tuple[SproutlyUIController, str, list[list[Any]], list[list[Any]]]:
            ctrl = _resolve_ctrl(state_ctrl)
            res = ctrl.submit_review(sid, lbls, action=action)  # type: ignore[arg-type]
            return ctrl, str(res["message"]), res.get("review_rows", []), res.get("assignments_rows", [])

        def _on_project(
            state_ctrl: SproutlyUIController | None,
            method: str,
        ) -> tuple[SproutlyUIController, str, str | None]:
            ctrl = _resolve_ctrl(state_ctrl)
            res = ctrl.render_projection(method=method)
            return ctrl, str(res["message"]), res.get("image_path")

        def _on_export(
            state_ctrl: SproutlyUIController | None,
            out_dir: str,
            fmt: str,
        ) -> tuple[SproutlyUIController, str]:
            ctrl = _resolve_ctrl(state_ctrl)
            res = ctrl.export_results(output_dir=out_dir, fmt=fmt)  # type: ignore[arg-type]
            return ctrl, str(res["message"])

        refresh_hw_btn.click(fn=_on_refresh_hw, inputs=[ctrl_state], outputs=[ctrl_state, hw_box])
        load_btn.click(
            fn=_on_load,
            inputs=[
                ctrl_state,
                task_dd,
                mode_dd,
                source_dd,
                data_path_tb,
                backbone_tb,
                text_col_tb,
                label_col_tb,
                id_col_tb,
                delim_tb,
                syn_count_num,
            ],
            outputs=[
                ctrl_state,
                load_status,
                image_gallery,
                preview_df,
                assignments_df,
                review_df,
                rounds_df,
                tau_sim_num,
            ],
        )
        add_seed_btn.click(
            fn=_on_add_seed,
            inputs=[ctrl_state, seed_id_tb, seed_lbl_tb],
            outputs=[ctrl_state, seed_status, preview_df, assignments_df],
        )
        bulk_seed_btn.click(
            fn=_on_bulk_seed,
            inputs=[ctrl_state, bulk_seed_tb],
            outputs=[ctrl_state, seed_status, preview_df, assignments_df],
        )
        extract_btn.click(fn=_on_extract, inputs=[ctrl_state], outputs=[ctrl_state, seed_status])
        refeaturize_btn.click(
            fn=_on_refeaturize,
            inputs=[ctrl_state, extra_backbones_tb, ensemble_mode_dd, ensemble_temp_num],
            outputs=[ctrl_state, ensemble_status],
        )
        step_bloom_btn.click(
            fn=_on_step_bloom,
            inputs=[
                ctrl_state,
                tau_sim_num,
                tau_margin_num,
                rho_num,
                eps_num,
                max_proto_num,
                min_cluster_num,
                audit_size_num,
                audit_mode_dd,
                gr.State(None),
                ensemble_mode_dd,
                ensemble_temp_num,
            ],
            outputs=[ctrl_state, bloom_status, rounds_df, review_df, assignments_df, tau_sim_num],
        )
        auto_bloom_btn.click(
            fn=_on_auto_bloom,
            inputs=[
                ctrl_state,
                tau_sim_num,
                tau_margin_num,
                rho_num,
                eps_num,
                max_proto_num,
                min_cluster_num,
                audit_size_num,
                gr.State(default_bloom.max_rounds),
                audit_mode_dd,
                ensemble_mode_dd,
                ensemble_temp_num,
            ],
            outputs=[ctrl_state, bloom_status, rounds_df, review_df, assignments_df, tau_sim_num],
        )
        undo_btn.click(
            fn=_on_undo,
            inputs=[ctrl_state],
            outputs=[ctrl_state, bloom_status, rounds_df, review_df, assignments_df, tau_sim_num],
        )
        rev_btn.click(
            fn=_on_review,
            inputs=[ctrl_state, rev_id_tb, rev_lbl_tb, rev_act_dd],
            outputs=[ctrl_state, bloom_status, review_df, assignments_df],
        )
        proj_btn.click(
            fn=_on_project,
            inputs=[ctrl_state, proj_method_dd],
            outputs=[ctrl_state, proj_status, proj_image],
        )
        export_btn.click(
            fn=_on_export,
            inputs=[ctrl_state, export_dir_tb, export_fmt_dd],
            outputs=[ctrl_state, export_status],
        )

    return demo


def launch_app(
    session_dir: str | Path | None = None,
    *,
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
    share: bool = False,
    **launch_kwargs: Any,
) -> Any:
    """Build and launch the Sproutly Gradio web application."""
    if not HAS_GRADIO or gr is None:
        raise ImportError(
            "gradio is required to launch the Sproutly UI. Install with `pip install sproutly[ui]`."
        )
    resolved_session_dir = Path(session_dir) if session_dir is not None else _default_ui_dir()
    resolved_session_dir.mkdir(parents=True, exist_ok=True)
    kwargs = dict(launch_kwargs)
    existing_allowed = list(kwargs.get("allowed_paths") or [])
    resolved_str = str(resolved_session_dir)
    if resolved_str not in existing_allowed:
        existing_allowed.append(resolved_str)
    kwargs["allowed_paths"] = existing_allowed

    app = build_gradio_app(session_dir=resolved_session_dir)
    return app.launch(server_name=server_name, server_port=server_port, share=share, **kwargs)
