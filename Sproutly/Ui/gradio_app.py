"""Minimal 4-tab Gradio UI and state controller for Sproutly."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import torch

from Sproutly.Core.hardware import HardwareProfile, detect_hardware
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
from Sproutly.Data import import_image_folder, import_tabular
from Sproutly.Engine import (
    BloomClusterer,
    BloomEngine,
    GuardMetrics,
    InteractiveCallbackAuditor,
    PrototypeBank,
    SecondaryLinearProbe,
)
from Sproutly.Modules.bloom_ops import (
    select_candidates_multi_label,
    select_candidates_single_label,
)
from Sproutly.Tasks import ImageClassificationTask, TaskPlugin, TextClassificationTask
from Sproutly.Utils.visualize import plot_embedding_projection

try:
    import gradio as gr
except ImportError:
    gr = None  # type: ignore[assignment]

HAS_GRADIO: bool = gr is not None


def _default_ui_dir() -> Path:
    cache_root = Path(os.environ.get("SPROUTLY_CACHE_DIR", Path.home() / ".cache" / "sproutly"))
    return cache_root / "ui_sessions"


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
    proto_snapshot: dict[str, torch.Tensor] | None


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
    task: TaskPlugin | None = None
    samples: list[SampleRecord] = field(default_factory=list)
    synthetic_images: dict[str, torch.Tensor] | None = None
    seed_labels: dict[str, list[str]] = field(default_factory=dict)
    embeddings: torch.Tensor | None = None
    sample_ids: list[str] = field(default_factory=list)
    guard_metrics: GuardMetrics | None = None
    assignments: dict[str, LabelAssignment] = field(default_factory=dict)
    round_summaries: list[RoundSummary] = field(default_factory=list)
    current_round: int = 0
    tau_sim_current: float = BloomConfig().tau_sim
    consecutive_rollbacks: int = 0
    prototype_bank: PrototypeBank | None = None
    undo_stack: list[_RoundSnapshot] = field(default_factory=list)
    last_projection_path: Path | None = None


class SproutlyUIController:
    """Backend state controller decoupling Gradio UI callbacks from widget wiring."""

    def __init__(self, session_dir: str | Path | None = None) -> None:
        resolved_dir = Path(session_dir) if session_dir is not None else _default_ui_dir()
        resolved_dir.mkdir(parents=True, exist_ok=True)
        self.state = UIAppState(session_dir=resolved_dir)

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
    ) -> TaskPlugin:
        device = self.state.hardware.device
        amp_dtype = self.state.hardware.amp_dtype
        batch_size = max(1, min(self.state.hardware.batch_size, 32))
        if task_name == "image_cls":
            chosen = backbone_name.strip() if backbone_name and backbone_name.strip() else "TinySyntheticViT"
            return ImageClassificationTask(
                label_mode=label_mode,
                backbone_name=chosen,
                batch_size=batch_size,
                device=device,
                amp_dtype=amp_dtype,
                pretrained=False if chosen == "TinySyntheticViT" else True,
                synthetic_images=synthetic_images,
                allow_synthetic_fallback=True,
            )
        chosen = backbone_name.strip() if backbone_name and backbone_name.strip() else "TinySyntheticTextEncoder"
        return TextClassificationTask(
            label_mode=label_mode,
            backbone_name=chosen,
            batch_size=batch_size,
            device=device,
            amp_dtype=amp_dtype,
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
        task = self._build_task(task_name, mode, chosen_backbone, synthetic_images)

        db_path = self.state.session_dir / "session.sqlite"
        store = SessionStore(db_path)
        task_type = TaskType.IMAGE_CLS if task_name == "image_cls" else TaskType.TEXT_CLS
        session_id = store.create_session(
            task_type=task_type,
            label_mode=mode,
            config={"backbone": chosen_backbone, "data_source": data_source},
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
        self.state.task = task
        self.state.samples = samples
        self.state.synthetic_images = synthetic_images
        self.state.seed_labels = seed_labels
        self.state.embeddings = None
        self.state.sample_ids = [s.id for s in samples]
        self.state.guard_metrics = None
        self.state.assignments = assignments
        self.state.round_summaries = []
        self.state.current_round = 0
        self.state.tau_sim_current = BloomConfig().tau_sim
        self.state.consecutive_rollbacks = 0
        self.state.prototype_bank = None
        self.state.undo_stack = []
        self.state.last_projection_path = None

        return {
            "ok": True,
            "message": f"Loaded {len(samples)} samples ({len(seed_labels)} seeds) in session {session_id}.",
            "session_id": session_id,
            "sample_count": len(samples),
            "seed_count": len(seed_labels),
            "preview_rows": self.get_sample_preview_rows(),
            "assignments_rows": self.get_assignments_rows(),
            "review_rows": self.get_review_queue_rows(),
            "round_rows": self.get_round_rows(),
        }

    # ------------------------------------------------------------------
    # Tab 2: Seed Editing, Featurize & LoRA Adapt Guard
    # ------------------------------------------------------------------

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

    def extract_features(self) -> dict[str, Any]:
        """Extract FP32 L2-normalized embeddings for all loaded samples."""
        err = self._require_session()
        if err:
            return self._error_payload(err)

        assert self.state.task is not None
        try:
            embeddings, sample_ids = self.state.task.featurize(self.state.samples, use_cache=False)
        except Exception as exc:
            return self._error_payload(f"Feature extraction failed: {exc}")

        self.state.embeddings = embeddings
        self.state.sample_ids = list(sample_ids)
        return {
            "ok": True,
            "message": f"Extracted embeddings: shape={tuple(embeddings.shape)}, dtype={embeddings.dtype}.",
            "embedding_shape": list(embeddings.shape),
        }

    def run_adapt(
        self,
        use_lora: bool = True,
        objective: str = "auto",
        epochs: int = 1,
        lora_rank: int = 8,
        lr: float = 1e-4,
        smoke_test: bool = True,
    ) -> dict[str, Any]:
        """Run domain adaptation + AdaptGuard validation and refresh embeddings."""
        err = self._require_session()
        if err:
            return self._error_payload(err)

        assert self.state.task is not None
        cfg = AdaptConfig()
        cfg.lora.rank = max(1, int(lora_rank))
        cfg.training.epochs = max(1, int(epochs))
        cfg.training.lr = float(lr)
        if objective != "auto":
            if self.state.task_name == "image_cls" and objective in {"simmim", "mae"}:
                cfg.vision.objective = objective  # type: ignore[assignment]
            elif self.state.task_name == "text_cls" and objective in {"mlm", "simcse", "tsdae"}:
                cfg.nlp.objective = objective  # type: ignore[assignment]

        id_to_idx = {s.id: i for i, s in enumerate(self.state.samples)}
        seed_indices: list[int] = []
        seed_lbls: list[str] = []
        for sid, lbls in self.state.seed_labels.items():
            if sid in id_to_idx and lbls:
                seed_indices.append(id_to_idx[sid])
                seed_lbls.append(lbls[0])

        try:
            res = self.state.task.adapt(
                self.state.samples,
                cfg,
                seed_indices=seed_indices if len(seed_indices) >= 2 else None,
                seed_labels=seed_lbls if len(seed_lbls) >= 2 else None,
                use_lora=use_lora,
                smoke_test=smoke_test,
            )
        except Exception as exc:
            return self._error_payload(f"Domain adaptation failed: {exc}")

        guard: GuardMetrics | None = res.get("guard")
        self.state.guard_metrics = guard
        after_emb = res.get("after_embeddings")
        if isinstance(after_emb, torch.Tensor):
            self.state.embeddings = after_emb
        if res.get("sample_ids"):
            self.state.sample_ids = list(res["sample_ids"])

        guard_summary = self._format_guard_metrics(guard)
        status = "Adapted" if res.get("adapted") else "Rolled back by AdaptGuard"
        return {
            "ok": True,
            "message": f"{status}: {res.get('reason', 'completed')}",
            "adapted": bool(res.get("adapted")),
            "rolled_back": bool(res.get("rolled_back")),
            "guard_summary": guard_summary,
        }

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
    ) -> BloomConfig:
        cfg = BloomConfig()
        if tau_sim is not None:
            cfg.tau_sim = float(tau_sim)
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
        return cfg

    def _build_auditor(
        self,
        audit_mode: Literal["auto_approve", "queue_for_review"],
        sample_size: int,
        boundary_ratio: float,
        seed: int,
        audit_callback: Callable[[list[LabelAssignment], int], tuple[list[LabelAssignment], float] | list[LabelAssignment]] | None = None,
    ) -> InteractiveCallbackAuditor:
        if audit_callback is not None:
            return InteractiveCallbackAuditor(
                callback=audit_callback,
                sample_size=sample_size,
                boundary_ratio=boundary_ratio,
                seed=seed,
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
            )
        return InteractiveCallbackAuditor(
            callback=None,
            sample_size=sample_size,
            boundary_ratio=boundary_ratio,
            seed=seed,
        )

    def _ensure_ready_for_bloom(self) -> str | None:
        err = self._require_session()
        if err:
            return err
        if not self.state.seed_labels:
            return "No seed labels available. Add at least one seed label in Tab 2."
        if self.state.embeddings is None:
            feat_res = self.extract_features()
            if not feat_res["ok"]:
                return str(feat_res["message"])
        return None

    def _ensure_prototype_bank(self, cfg: BloomConfig) -> PrototypeBank:
        assert self.state.embeddings is not None
        if self.state.prototype_bank is None:
            bank = PrototypeBank(
                max_prototypes_per_class=cfg.max_prototypes_per_class,
                update_mode=cfg.prototype_update_mode,
                ema_momentum=cfg.ema_momentum,
            )
            bank.init_anchors(self.state.embeddings, self.state.sample_ids, self.state.seed_labels)
            self.state.prototype_bank = bank
            self.state.tau_sim_current = cfg.tau_sim
            self.state.consecutive_rollbacks = 0
        return self.state.prototype_bank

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
    ) -> dict[str, Any]:
        """Execute one incremental Bloom round with clustering, audit, and rollback guard."""
        err = self._ensure_ready_for_bloom()
        if err:
            return self._error_payload(err)

        cfg = self._build_bloom_config(
            tau_sim=tau_sim,
            tau_margin=tau_margin,
            rho=rho,
            eps=eps,
            max_prototypes_per_class=max_prototypes_per_class,
            min_cluster_size=min_cluster_size,
            audit_sample_size=audit_sample_size,
        )
        assert self.state.embeddings is not None
        assert self.state.session_store is not None

        if self.state.prototype_bank is None:
            self.state.tau_sim_current = cfg.tau_sim
        bank = self._ensure_prototype_bank(cfg)
        tau_used = self.state.tau_sim_current
        next_round = self.state.current_round + 1
        total_n = len(self.state.sample_ids)

        # Save snapshot prior to round execution for Undo Round support.
        pre_snapshot = _RoundSnapshot(
            round_idx=self.state.current_round,
            tau_sim=tau_used,
            consecutive_rollbacks=self.state.consecutive_rollbacks,
            proto_snapshot=bank.snapshot(),
        )

        # Identify remaining unlabeled / unknown / review_queue sample indices.
        trusted_statuses = {"seed", "auto", "reviewed"}
        cand_indices = [
            idx
            for idx, sid in enumerate(self.state.sample_ids)
            if sid not in self.state.assignments or self.state.assignments[sid].status not in trusted_statuses
        ]

        if not cand_indices:
            coverage = self._compute_coverage()
            return {
                "ok": True,
                "message": f"No unlabeled candidates left (coverage={coverage:.2%}).",
                "round_summary": None,
                "assignments_rows": self.get_assignments_rows(),
                "review_rows": self.get_review_queue_rows(),
                "round_rows": self.get_round_rows(),
            }

        cand_emb = self.state.embeddings[cand_indices]
        proto_scores = bank.compute_class_scores(cand_emb)
        classes = list(bank.classes)

        # Blend prototype scores with SecondaryLinearProbe when enabled and fitted.
        blended_scores = proto_scores
        if cfg.use_secondary_probe:
            labeled_indices = [
                idx
                for idx, sid in enumerate(self.state.sample_ids)
                if sid in self.state.assignments
                and self.state.assignments[sid].status in trusted_statuses
                and self.state.assignments[sid].labels
            ]
            if len(labeled_indices) >= 2:
                probe = SecondaryLinearProbe(label_mode=self.state.label_mode, seed=cfg.seed)
                fit_emb = self.state.embeddings[labeled_indices]
                fit_lbls = [self.state.assignments[self.state.sample_ids[i]].labels for i in labeled_indices]
                if probe.fit(fit_emb, fit_lbls, classes):
                    probe_probs = probe.predict_proba(cand_emb)
                    if probe_probs is not None:
                        w = float(cfg.probe_weight)
                        blended_scores = (1.0 - w) * proto_scores + w * probe_probs

        # Candidate selection (single-label vs multi-label).
        if self.state.label_mode == LabelMode.SINGLE_LABEL:
            sel_mask, pred_cls, conf = select_candidates_single_label(
                blended_scores, tau_sim=tau_used, tau_margin=cfg.tau_margin
            )
            selected_local = torch.nonzero(sel_mask, as_tuple=False).squeeze(1)
            pred_tensor = pred_cls[selected_local]
            conf_tensor = conf[selected_local]
            proposed_labels_list = [[classes[int(c.item())]] for c in pred_tensor]
        else:
            sel_mat, pred_mat, conf_mat = select_candidates_multi_label(
                blended_scores, tau_sim=tau_used, tau_margin=cfg.tau_margin
            )
            row_has_pos = (sel_mat & pred_mat).any(dim=1)
            selected_local = torch.nonzero(row_has_pos, as_tuple=False).squeeze(1)
            pred_tensor = pred_mat[selected_local]
            conf_tensor = conf_mat[selected_local].max(dim=1).values if selected_local.numel() > 0 else torch.empty(0)
            proposed_labels_list = [
                [classes[c_i] for c_i, flag in enumerate(row.tolist()) if flag]
                for row in pred_tensor
            ]

        accepted_assignments: list[LabelAssignment] = []
        review_assignments: list[LabelAssignment] = []
        unknown_assignments: list[LabelAssignment] = []

        selected_set = set(selected_local.tolist())
        if selected_local.numel() > 0:
            clusterer = BloomClusterer(min_cluster_size=cfg.min_cluster_size, rho=cfg.rho, seed=cfg.seed)
            c_res = clusterer.filter_candidates(
                candidate_embeddings=cand_emb[selected_local],
                candidate_preds=pred_tensor,
                candidate_confidences=conf_tensor,
                num_classes=len(classes),
                high_conf_threshold=min(cfg.tau_max, tau_used + 0.05),
                label_mode=self.state.label_mode,
            )
            for pos_i, local_i in enumerate(selected_local.tolist()):
                sid = self.state.sample_ids[cand_indices[local_i]]
                lbls = proposed_labels_list[pos_i]
                score_val = float(conf_tensor[pos_i].item())
                if bool(c_res.accepted_mask[pos_i].item()):
                    accepted_assignments.append(
                        LabelAssignment(
                            sample_id=sid,
                            labels=lbls,
                            source="bloom",
                            round_idx=next_round,
                            confidence=score_val,
                            status="auto",
                        )
                    )
                else:
                    review_assignments.append(
                        LabelAssignment(
                            sample_id=sid,
                            labels=lbls,
                            source="bloom_cluster_review",
                            round_idx=next_round,
                            confidence=score_val,
                            status="review_queue",
                        )
                    )

        # Remaining unselected candidates become unknown.
        for local_i, global_i in enumerate(cand_indices):
            if local_i not in selected_set:
                sid = self.state.sample_ids[global_i]
                best_score = float(blended_scores[local_i].max().item()) if blended_scores.numel() > 0 else 0.0
                unknown_assignments.append(
                    LabelAssignment(
                        sample_id=sid,
                        labels=[],
                        source="bloom",
                        round_idx=next_round,
                        confidence=best_score,
                        status="unknown",
                    )
                )

        # Audit accepted candidates via InteractiveCallbackAuditor.
        auditor = self._build_auditor(
            audit_mode=audit_mode,
            sample_size=cfg.audit_sample_size,
            boundary_ratio=cfg.audit_boundary_ratio,
            seed=cfg.seed + next_round,
            audit_callback=audit_callback,
        )
        audited_list, audit_error_rate = auditor.audit(accepted_assignments, next_round)
        audited_map = {a.sample_id: a for a in audited_list}

        round_assignments: list[LabelAssignment] = []
        final_accepted_for_proto: dict[str, list[int]] = {c: [] for c in classes}
        sid_to_global = {sid: idx for idx, sid in enumerate(self.state.sample_ids)}

        for asn in accepted_assignments:
            final_asn = audited_map.get(asn.sample_id, asn)
            round_assignments.append(final_asn)
            if final_asn.status in {"auto", "reviewed"}:
                for lbl in final_asn.labels:
                    if lbl in final_accepted_for_proto:
                        final_accepted_for_proto[lbl].append(sid_to_global[final_asn.sample_id])

        round_assignments.extend(review_assignments)
        round_assignments.extend(unknown_assignments)

        # Persist round assignments and check rollback threshold.
        self.state.session_store.save_assignments(next_round, round_assignments, session_id=self.state.session_id)

        rolled_back = audit_error_rate > cfg.eps
        accepted_count = sum(1 for a in round_assignments if a.status in {"auto", "reviewed"})
        review_count = sum(1 for a in round_assignments if a.status == "review_queue")
        unknown_count = sum(1 for a in round_assignments if a.status == "unknown")

        if rolled_back:
            restored = self.state.session_store.rollback_to_round(
                self.state.current_round,
                session_id=self.state.session_id,
            )
            bank.restore(pre_snapshot.proto_snapshot or {})
            self.state.assignments = dict(restored)
            self.state.consecutive_rollbacks += 1
            self.state.tau_sim_current = min(cfg.tau_max, tau_used + cfg.tau_step_up)
            coverage = self._compute_coverage()
            summary = RoundSummary(
                round_idx=next_round,
                accepted_count=0,
                unknown_count=unknown_count,
                review_count=review_count,
                audit_error_rate=float(audit_error_rate),
                rolled_back=True,
                tau_sim_used=tau_used,
                coverage=coverage,
            )
            self.state.session_store.log_round(summary, session_id=self.state.session_id)
            self.state.round_summaries = self.state.session_store.get_round_summaries(self.state.session_id)
            return {
                "ok": True,
                "message": (
                    f"Round {next_round} rolled back automatically "
                    f"(audit_error_rate={audit_error_rate:.2%} > eps={cfg.eps:.2%}). "
                    f"Tightened tau_sim -> {self.state.tau_sim_current:.3f}."
                ),
                "round_summary": summary,
                "assignments_rows": self.get_assignments_rows(),
                "review_rows": self.get_review_queue_rows(),
                "round_rows": self.get_round_rows(),
            }

        # Commit round updates in memory and update dynamic prototypes.
        for asn in round_assignments:
            self.state.assignments[asn.sample_id] = asn
        for cls_name, global_idxs in final_accepted_for_proto.items():
            if global_idxs:
                bank.update_dynamic(cls_name, self.state.embeddings[global_idxs])

        self.state.undo_stack.append(pre_snapshot)
        self.state.current_round = next_round
        self.state.consecutive_rollbacks = 0
        self.state.tau_sim_current = max(cfg.tau_min, tau_used - cfg.tau_step_down)

        coverage = self._compute_coverage()
        summary = RoundSummary(
            round_idx=next_round,
            accepted_count=accepted_count,
            unknown_count=unknown_count,
            review_count=review_count,
            audit_error_rate=float(audit_error_rate),
            rolled_back=False,
            tau_sim_used=tau_used,
            coverage=coverage,
        )
        self.state.session_store.log_round(summary, session_id=self.state.session_id)
        self.state.round_summaries = self.state.session_store.get_round_summaries(self.state.session_id)

        return {
            "ok": True,
            "message": (
                f"Round {next_round} completed: accepted={accepted_count}, "
                f"review_queue={review_count}, unknown={unknown_count}, "
                f"coverage={coverage:.2%} ({total_n} total)."
            ),
            "round_summary": summary,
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
    ) -> dict[str, Any]:
        """Run full BloomEngine loop from current seeds and sync SessionStore."""
        err = self._ensure_ready_for_bloom()
        if err:
            return self._error_payload(err)

        cfg = self._build_bloom_config(
            tau_sim=tau_sim,
            tau_margin=tau_margin,
            rho=rho,
            eps=eps,
            max_prototypes_per_class=max_prototypes_per_class,
            min_cluster_size=min_cluster_size,
            audit_sample_size=audit_sample_size,
            max_rounds=max_rounds,
        )
        assert self.state.embeddings is not None
        assert self.state.session_store is not None

        # Combine initial seeds and human-reviewed labels as trusted anchors.
        effective_seeds: dict[str, list[str]] = {k: list(v) for k, v in self.state.seed_labels.items()}
        for sid, asn in self.state.assignments.items():
            if asn.status == "reviewed" and asn.labels:
                effective_seeds[sid] = list(asn.labels)

        auditor = self._build_auditor(
            audit_mode=audit_mode,
            sample_size=cfg.audit_sample_size,
            boundary_ratio=cfg.audit_boundary_ratio,
            seed=cfg.seed,
        )
        engine = BloomEngine(cfg, label_mode=self.state.label_mode)
        result = engine.run(
            embeddings=self.state.embeddings,
            sample_ids=self.state.sample_ids,
            seed_labels=effective_seeds,
            auditor=auditor,
            session=self.state.session_store,
        )

        self.state.assignments = dict(result["assignments"])
        self.state.round_summaries = list(result["rounds"])
        completed_rounds = [r.round_idx for r in self.state.round_summaries if not r.rolled_back]
        self.state.current_round = max(completed_rounds) if completed_rounds else 0
        self.state.prototype_bank = None
        self.state.undo_stack = []

        return {
            "ok": True,
            "message": (
                f"Auto Bloom finished in {len(self.state.round_summaries)} round(s); "
                f"coverage={float(result['coverage']):.2%}, human_cost={result['human_cost']}."
            ),
            "coverage": float(result["coverage"]),
            "human_cost": int(result["human_cost"]),
            "assignments_rows": self.get_assignments_rows(),
            "review_rows": self.get_review_queue_rows(),
            "round_rows": self.get_round_rows(),
        }

    def undo_round(self) -> dict[str, Any]:
        """Roll back the most recent committed Bloom round via SessionStore."""
        err = self._require_session()
        if err:
            return self._error_payload(err)

        if self.state.current_round <= 0:
            return {
                "ok": False,
                "message": "Already at Round 0 (human seeds only). Nothing to undo.",
                "assignments_rows": self.get_assignments_rows(),
                "review_rows": self.get_review_queue_rows(),
                "round_rows": self.get_round_rows(),
            }

        target_round = self.state.current_round - 1
        assert self.state.session_store is not None
        restored = self.state.session_store.rollback_to_round(
            target_round,
            session_id=self.state.session_id,
        )
        self.state.assignments = dict(restored)
        self.state.current_round = target_round
        self.state.round_summaries = self.state.session_store.get_round_summaries(self.state.session_id)

        if self.state.undo_stack:
            snap = self.state.undo_stack.pop()
            self.state.tau_sim_current = snap.tau_sim
            self.state.consecutive_rollbacks = snap.consecutive_rollbacks
            if self.state.prototype_bank is not None and snap.proto_snapshot is not None:
                self.state.prototype_bank.restore(snap.proto_snapshot)
        else:
            # Re-align prototype bank if rounds were executed via Auto Bloom.
            self.state.prototype_bank = None

        return {
            "ok": True,
            "message": f"Rolled back to Round {target_round}. Active assignments: {len(self.state.assignments)}.",
            "current_round": target_round,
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
            "preview_rows": self.get_sample_preview_rows(),
            "assignments_rows": self.get_assignments_rows(),
            "review_rows": self.get_review_queue_rows(),
            "round_rows": self.get_round_rows(),
        }

    @staticmethod
    def _format_guard_metrics(guard: GuardMetrics | None) -> str:
        if guard is None:
            return "AdaptGuard did not run (insufficient samples or skipped)."
        loso = f"{guard.loso_accuracy:.4f}" if guard.loso_accuracy is not None else "N/A"
        reasons = "; ".join(guard.reasons) if guard.reasons else "All checks passed"
        return (
            f"Passed: {guard.passed} | kNN Stability: {guard.knn_stability:.4f} | "
            f"Silhouette: {guard.silhouette_score:.4f} | Effective Rank: {guard.effective_rank:.2f} | "
            f"LOSO Acc: {loso} | Reasons: {reasons}"
        )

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
    """Build the 4-tab Gradio Blocks UI for Sproutly."""
    if not HAS_GRADIO or gr is None:
        raise ImportError(
            "gradio is required to build the Sproutly UI. Install with `pip install sproutly[ui]`."
        )

    ctrl = controller or SproutlyUIController(session_dir=session_dir)
    default_bloom = BloomConfig()
    default_adapt = AdaptConfig()

    with gr.Blocks(title="Sproutly — Seed-to-Bloom Labeling") as demo:
        gr.Markdown("# Sproutly — Local-First Seed-to-Bloom Labeling")

        with gr.Tab("1. Data & Hardware Preset"):
            hw_box = gr.Textbox(
                label="Hardware Profile & Recommended Preset",
                value=ctrl.get_hardware_summary(),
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
            preview_df = gr.Dataframe(
                headers=["sample_id", "modality", "content", "seeds"],
                label="Dataset Preview",
                interactive=False,
            )

        with gr.Tab("2. Seeds & LoRA Adapt Guard"):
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

            gr.Markdown("### Unsupervised Domain Adaptation + AdaptGuard")
            with gr.Row():
                use_lora_cb = gr.Checkbox(label="Enable LoRA (requires peft)", value=False)
                obj_dd = gr.Dropdown(
                    choices=["auto", "simmim", "mae", "mlm", "simcse", "tsdae"], value="auto", label="Objective"
                )
                epochs_num = gr.Number(label="Epochs", value=default_adapt.training.epochs, precision=0)
                rank_num = gr.Number(label="LoRA Rank", value=default_adapt.lora.rank, precision=0)
                lr_num = gr.Number(label="Learning Rate", value=default_adapt.training.lr)
                smoke_cb = gr.Checkbox(label="Smoke Test (1-2 batches)", value=True)
            adapt_btn = gr.Button("Run LoRA Adapt + Guard", variant="primary")
            adapt_status = gr.Textbox(label="Adaptation Status", interactive=False)
            guard_box = gr.Textbox(label="AdaptGuard Metrics", interactive=False)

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
                    label="Export Directory", value=str(ctrl.state.session_dir / "exports")
                )
                export_fmt_dd = gr.Dropdown(choices=["csv", "jsonl", "folder"], value="csv", label="Format")
                export_btn = gr.Button("Export Predictions", variant="secondary")
            export_status = gr.Textbox(label="Export Status", interactive=False)

        # Wire UI callbacks through controller methods.
        def _on_load(*args: Any) -> tuple[str, list[list[Any]], list[list[Any]], list[list[Any]], list[list[Any]]]:
            res = ctrl.load_dataset(*args)
            return (
                str(res["message"]),
                res.get("preview_rows", []),
                res.get("assignments_rows", []),
                res.get("review_rows", []),
                res.get("round_rows", []),
            )

        def _on_add_seed(sid: str, lbls: str) -> tuple[str, list[list[Any]], list[list[Any]]]:
            res = ctrl.add_seed(sid, lbls)
            return str(res["message"]), res.get("preview_rows", []), res.get("assignments_rows", [])

        def _on_bulk_seed(bulk: str) -> tuple[str, list[list[Any]], list[list[Any]]]:
            res = ctrl.apply_bulk_seeds(bulk)
            return str(res["message"]), res.get("preview_rows", []), res.get("assignments_rows", [])

        def _on_extract() -> str:
            return str(ctrl.extract_features()["message"])

        def _on_adapt(
            use_lora: bool, objective: str, epochs: float, rank: float, lr: float, smoke: bool
        ) -> tuple[str, str]:
            res = ctrl.run_adapt(
                use_lora=bool(use_lora),
                objective=str(objective),
                epochs=int(epochs),
                lora_rank=int(rank),
                lr=float(lr),
                smoke_test=bool(smoke),
            )
            return str(res["message"]), str(res.get("guard_summary", ""))

        def _on_step_bloom(*args: Any) -> tuple[str, list[list[Any]], list[list[Any]], list[list[Any]]]:
            res = ctrl.step_bloom_round(*args)
            return (
                str(res["message"]),
                res.get("round_rows", []),
                res.get("review_rows", []),
                res.get("assignments_rows", []),
            )

        def _on_auto_bloom(*args: Any) -> tuple[str, list[list[Any]], list[list[Any]], list[list[Any]]]:
            res = ctrl.run_auto_bloom(*args)
            return (
                str(res["message"]),
                res.get("round_rows", []),
                res.get("review_rows", []),
                res.get("assignments_rows", []),
            )

        def _on_undo() -> tuple[str, list[list[Any]], list[list[Any]], list[list[Any]]]:
            res = ctrl.undo_round()
            return (
                str(res["message"]),
                res.get("round_rows", []),
                res.get("review_rows", []),
                res.get("assignments_rows", []),
            )

        def _on_review(sid: str, lbls: str, action: str) -> tuple[str, list[list[Any]], list[list[Any]]]:
            res = ctrl.submit_review(sid, lbls, action=action)  # type: ignore[arg-type]
            return str(res["message"]), res.get("review_rows", []), res.get("assignments_rows", [])

        def _on_project(method: str) -> tuple[str, str | None]:
            res = ctrl.render_projection(method=method)
            return str(res["message"]), res.get("image_path")

        def _on_export(out_dir: str, fmt: str) -> str:
            res = ctrl.export_results(output_dir=out_dir, fmt=fmt)  # type: ignore[arg-type]
            return str(res["message"])

        refresh_hw_btn.click(fn=ctrl.get_hardware_summary, inputs=[], outputs=[hw_box])
        load_btn.click(
            fn=_on_load,
            inputs=[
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
            outputs=[load_status, preview_df, assignments_df, review_df, rounds_df],
        )
        add_seed_btn.click(
            fn=_on_add_seed,
            inputs=[seed_id_tb, seed_lbl_tb],
            outputs=[seed_status, preview_df, assignments_df],
        )
        bulk_seed_btn.click(
            fn=_on_bulk_seed,
            inputs=[bulk_seed_tb],
            outputs=[seed_status, preview_df, assignments_df],
        )
        extract_btn.click(fn=_on_extract, inputs=[], outputs=[seed_status])
        adapt_btn.click(
            fn=_on_adapt,
            inputs=[use_lora_cb, obj_dd, epochs_num, rank_num, lr_num, smoke_cb],
            outputs=[adapt_status, guard_box],
        )
        step_bloom_btn.click(
            fn=_on_step_bloom,
            inputs=[
                tau_sim_num,
                tau_margin_num,
                rho_num,
                eps_num,
                max_proto_num,
                min_cluster_num,
                audit_size_num,
                audit_mode_dd,
            ],
            outputs=[bloom_status, rounds_df, review_df, assignments_df],
        )
        auto_bloom_btn.click(
            fn=_on_auto_bloom,
            inputs=[
                tau_sim_num,
                tau_margin_num,
                rho_num,
                eps_num,
                max_proto_num,
                min_cluster_num,
                audit_size_num,
                gr.State(default_bloom.max_rounds),
                audit_mode_dd,
            ],
            outputs=[bloom_status, rounds_df, review_df, assignments_df],
        )
        undo_btn.click(
            fn=_on_undo,
            inputs=[],
            outputs=[bloom_status, rounds_df, review_df, assignments_df],
        )
        rev_btn.click(
            fn=_on_review,
            inputs=[rev_id_tb, rev_lbl_tb, rev_act_dd],
            outputs=[bloom_status, review_df, assignments_df],
        )
        proj_btn.click(fn=_on_project, inputs=[proj_method_dd], outputs=[proj_status, proj_image])
        export_btn.click(fn=_on_export, inputs=[export_dir_tb, export_fmt_dd], outputs=[export_status])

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
    app = build_gradio_app(session_dir=session_dir)
    return app.launch(server_name=server_name, server_port=server_port, share=share, **launch_kwargs)
