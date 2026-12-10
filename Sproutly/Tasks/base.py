"""Abstract task plugin contract for Sproutly."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence
import warnings

import torch

from Sproutly.Core.cache import EmbeddingCache, compute_dataset_hash
from Sproutly.Core.hardware import HardwareProfile, detect_hardware
from Sproutly.Core.schemas import (
    BloomConfig,
    LabelAssignment,
    LabelMode,
    SampleRecord,
    TaskType,
)
from Sproutly.Core.session import SessionStore
from Sproutly.Data.exporters import export_predictions
from Sproutly.Engine.bloom_loop import BloomEngine
from Sproutly.Engine.oracle import BaseAuditor, InteractiveCallbackAuditor
from Sproutly.Modules.bloom_ops import l2_normalize_fp32


class TaskPlugin(ABC):
    """Abstract base class defining the plugin contract for labeling tasks."""

    task_type: TaskType
    name: str

    def __init__(
        self,
        label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
        hardware: HardwareProfile | None = None,
    ) -> None:
        self.label_mode = (
            label_mode
            if isinstance(label_mode, LabelMode)
            else LabelMode(str(label_mode))
        )
        self.hardware = hardware

    @abstractmethod
    def schema_info(self) -> dict[str, Any]:
        """Return task metadata, modality, and supported label/export schemas."""

    @abstractmethod
    def featurize(
        self,
        samples: Sequence[SampleRecord],
        **kwargs: Any,
    ) -> tuple[torch.Tensor, list[str]]:
        """Extract FP32 L2-normalized embeddings [N, D] and aligned sample IDs."""

    @abstractmethod
    def propose(
        self,
        embeddings: torch.Tensor | Sequence[torch.Tensor] | None,
        sample_ids: Sequence[str] | None,
        seed_labels: Mapping[str, Sequence[str]],
        auditor: BaseAuditor | None = None,
        bloom_cfg: BloomConfig | None = None,
        session: SessionStore | None = None,
        zero_shot_scores: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run label propagation/proposal on embeddings and return round results."""

    @abstractmethod
    def export(
        self,
        samples: Sequence[SampleRecord],
        assignments: Mapping[str, LabelAssignment] | Sequence[LabelAssignment],
        output_dir: str | Path,
        fmt: Literal["csv", "jsonl", "folder"] = "csv",
        **kwargs: Any,
    ) -> Path:
        """Export final label assignments to the requested output format."""

    def _run_bloom_propose(
        self,
        embeddings: torch.Tensor | Sequence[torch.Tensor],
        sample_ids: Sequence[str],
        seed_labels: Mapping[str, Sequence[str]],
        auditor: BaseAuditor | None = None,
        bloom_cfg: BloomConfig | None = None,
        session: SessionStore | None = None,
        zero_shot_scores: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Execute shared BloomEngine expansion flow for classification tasks."""
        cfg = bloom_cfg or BloomConfig()
        if auditor is None:
            warnings.warn(
                "No auditor supplied to TaskPlugin.propose(); falling back to "
                "InteractiveCallbackAuditor(callback=None), which auto-approves candidates "
                "with error_rate=0.0.",
                UserWarning,
                stacklevel=2,
            )
            active_auditor: BaseAuditor = InteractiveCallbackAuditor(
                sample_size=cfg.audit_sample_size,
                boundary_ratio=cfg.audit_boundary_ratio,
                seed=cfg.seed,
                rollback_error_mode=cfg.audit_error_mode,
                label_mode=self.label_mode,
                multilabel_error_metric=cfg.multilabel_audit_metric,
            )
        else:
            active_auditor = auditor
        engine = BloomEngine(config=cfg, label_mode=self.label_mode)
        normalized_seeds = {str(k): list(v) for k, v in seed_labels.items()}
        return engine.run(
            embeddings=embeddings,
            sample_ids=list(sample_ids),
            seed_labels=normalized_seeds,
            auditor=active_auditor,
            session=session,
            zero_shot_scores=zero_shot_scores,
        )

    def _export_task_predictions(
        self,
        samples: Sequence[SampleRecord],
        assignments: Mapping[str, LabelAssignment] | Sequence[LabelAssignment],
        output_dir: str | Path,
        fmt: Literal["csv", "jsonl", "folder"] = "csv",
        **kwargs: Any,
    ) -> Path:
        """Delegate label export to Sproutly.Data.exporters."""
        return export_predictions(
            samples=samples,
            assignments=assignments,
            output_dir=output_dir,
            fmt=fmt,
            **kwargs,
        )

    def _resolve_target_device(
        self,
        device: str | None = None,
        hardware: HardwareProfile | None = None,
    ) -> str:
        """Resolve execution device from explicit override, hardware profile, or task default."""
        if device is not None:
            return device
        if getattr(self, "_explicit_device", None) is None and hardware is not None:
            return hardware.device
        return getattr(self, "device", "cpu")

    def _resolve_dataloader_kwargs(
        self,
        hardware: HardwareProfile | None,
        smoke_test: bool = False,
        device: str | None = None,
    ) -> dict[str, Any]:
        """Resolve DataLoader num_workers and pin_memory from HardwareProfile and target device."""
        explicit_hw = hardware if hardware is not None else self.hardware
        hw = explicit_hw if explicit_hw is not None else detect_hardware()
        target_device = device if device is not None else hw.device
        is_cuda = str(target_device).startswith("cuda")
        num_workers = (
            0
            if (explicit_hw is None and (smoke_test or not is_cuda))
            else max(0, int(hw.num_workers))
        )
        pin_memory = is_cuda
        return {"num_workers": num_workers, "pin_memory": pin_memory}

    def _try_load_cached_embeddings(
        self,
        cache: EmbeddingCache | None,
        cache_key: str | None,
        samples: Sequence[SampleRecord],
        backbone_name: str,
        *,
        use_cache: bool = True,
        backbone_override: Any = None,
    ) -> tuple[torch.Tensor, list[str]] | None:
        """Load cached embeddings only when dataset hash and backbone name match."""
        if not use_cache or cache_key is None or cache is None or backbone_override is not None:
            return None
        if not cache.has(cache_key):
            return None
        cached_emb, meta = cache.load(cache_key, as_torch=True)
        meta_info = meta.get("metadata", {}) if isinstance(meta, dict) else {}
        expected_ids = [s.id for s in samples]
        cached_ids = list(meta.get("sample_ids", []))
        dataset_hash = compute_dataset_hash(samples)
        if (
            meta_info.get("dataset_hash") == dataset_hash
            and meta_info.get("backbone") == backbone_name
            and cached_ids == expected_ids
            and int(cached_emb.shape[0]) == len(samples)
        ):
            return l2_normalize_fp32(cached_emb), cached_ids
        return None

    def _save_cached_embeddings(
        self,
        cache: EmbeddingCache | None,
        cache_key: str | None,
        embeddings: torch.Tensor,
        samples: Sequence[SampleRecord],
        sample_ids: Sequence[str],
        backbone_name: str,
        *,
        backbone_override: Any = None,
    ) -> None:
        """Persist embeddings with dataset hash and backbone metadata."""
        if cache is None or cache_key is None or backbone_override is not None:
            return
        cache.save(
            cache_key,
            embeddings,
            sample_ids=sample_ids,
            metadata={
                "task": self.name,
                "backbone": backbone_name,
                "dataset_hash": compute_dataset_hash(samples),
            },
        )
