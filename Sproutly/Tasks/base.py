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
    AdaptConfig,
    BloomConfig,
    LabelAssignment,
    LabelMode,
    SampleRecord,
    TaskType,
)
from Sproutly.Core.session import SessionStore
from Sproutly.Data.exporters import export_predictions
from Sproutly.Engine.adapt_guard import AdaptGuard
from Sproutly.Engine.bloom_loop import BloomEngine
from Sproutly.Engine.oracle import BaseAuditor, InteractiveCallbackAuditor
from Sproutly.Models.lora_adapter import LoRAManager
from Sproutly.Modules.bloom_ops import l2_normalize_fp32


def _build_train_history(train_result: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Build per-epoch summary records from LoRAAdaptTrainer output."""
    if not train_result:
        return []
    losses = list(train_result.get("train_loss", []))
    return [{"epoch": idx, "train_loss": float(loss)} for idx, loss in enumerate(losses)]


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
        self._adapter_fingerprint: str | None = None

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
    def adapt(
        self,
        samples: Sequence[SampleRecord],
        adapt_cfg: AdaptConfig | Mapping[str, Sequence[str]] | Sequence[Any] | None = None,
        seed_labels: Mapping[str, Sequence[str]] | Sequence[Any] | AdaptConfig | None = None,
        hardware: HardwareProfile | None = None,
        checkpoint_dir: str | Path | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run self-supervised domain adaptation with AdaptGuard protection."""

    @abstractmethod
    def propose(
        self,
        embeddings: torch.Tensor,
        sample_ids: Sequence[str],
        seed_labels: Mapping[str, Sequence[str]],
        auditor: BaseAuditor | None = None,
        bloom_cfg: BloomConfig | None = None,
        session: SessionStore | None = None,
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
        embeddings: torch.Tensor,
        sample_ids: Sequence[str],
        seed_labels: Mapping[str, Sequence[str]],
        auditor: BaseAuditor | None = None,
        bloom_cfg: BloomConfig | None = None,
        session: SessionStore | None = None,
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
        """Load cached embeddings only when dataset hash, backbone, and adapter fingerprint match."""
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
            and meta_info.get("fingerprint") == self._adapter_fingerprint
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
        """Persist embeddings with dataset hash and active adapter fingerprint metadata."""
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
                "fingerprint": self._adapter_fingerprint,
            },
        )

    @staticmethod
    def _is_non_string_sequence(val: Any) -> bool:
        """Return True for sequence inputs excluding string/bytes scalars."""
        return isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray))

    def _format_seed_label(self, raw_labels: Any) -> str | list[str] | None:
        """Normalize a single-label or multi-label seed entry without truncating multi-label lists."""
        if raw_labels is None:
            return None
        if isinstance(raw_labels, (str, bytes)):
            text = (
                raw_labels.decode("utf-8", errors="ignore")
                if isinstance(raw_labels, bytes)
                else raw_labels
            )
            if not text:
                return None
            return [text] if self.label_mode == LabelMode.MULTI_LABEL else text
        if isinstance(raw_labels, Sequence):
            items = [str(item) for item in raw_labels if item is not None and str(item) != ""]
            if not items:
                return None
            return items if self.label_mode == LabelMode.MULTI_LABEL else items[0]
        return [str(raw_labels)] if self.label_mode == LabelMode.MULTI_LABEL else str(raw_labels)

    def _resolve_adapt_inputs(
        self,
        samples: Sequence[SampleRecord],
        adapt_cfg: AdaptConfig | Mapping[str, Sequence[str]] | Sequence[Any] | None,
        seed_labels: Mapping[str, Sequence[str]] | Sequence[Any] | AdaptConfig | None,
        seed_indices: Sequence[int] | None,
        hardware: HardwareProfile | None,
    ) -> tuple[AdaptConfig, HardwareProfile | None, Sequence[int] | None, Sequence[Any] | None]:
        """Normalize adapt configuration, hardware profile, and guard seed inputs."""
        resolved_cfg: AdaptConfig | None
        resolved_seeds: Mapping[str, Sequence[str]] | Sequence[Any] | None

        if not isinstance(adapt_cfg, AdaptConfig) and (
            isinstance(adapt_cfg, Mapping)
            or self._is_non_string_sequence(adapt_cfg)
            or isinstance(seed_labels, AdaptConfig)
        ):
            resolved_cfg = seed_labels if isinstance(seed_labels, AdaptConfig) else None
            resolved_seeds = None if isinstance(adapt_cfg, AdaptConfig) else adapt_cfg
        else:
            resolved_cfg = adapt_cfg
            resolved_seeds = seed_labels

        cfg = resolved_cfg or AdaptConfig()
        active_hw = hardware if hardware is not None else self.hardware
        if active_hw is not None:
            cfg = cfg.resolve_with_hardware(active_hw)

        guard_indices = seed_indices
        guard_labels: Sequence[Any] | None = None
        if guard_indices is not None:
            if isinstance(resolved_seeds, Mapping):
                filtered_indices: list[int] = []
                mapped_labels: list[Any] = []
                for raw_idx in guard_indices:
                    idx = int(raw_idx)
                    if 0 <= idx < len(samples):
                        sid = samples[idx].id
                        if sid in resolved_seeds:
                            formatted = self._format_seed_label(resolved_seeds[sid])
                            if formatted is not None:
                                filtered_indices.append(idx)
                                mapped_labels.append(formatted)
                if filtered_indices:
                    guard_indices = filtered_indices
                    guard_labels = mapped_labels
                else:
                    guard_indices = None
                    guard_labels = None
            elif self._is_non_string_sequence(resolved_seeds):
                if len(resolved_seeds) == len(guard_indices):
                    formatted_seq: list[Any] = []
                    valid_indices: list[int] = []
                    for raw_idx, raw_lbl in zip(guard_indices, resolved_seeds):
                        formatted = self._format_seed_label(raw_lbl)
                        if formatted is not None:
                            valid_indices.append(int(raw_idx))
                            formatted_seq.append(formatted)
                    if valid_indices:
                        guard_indices = valid_indices
                        guard_labels = formatted_seq
                    else:
                        guard_indices = None
                        guard_labels = None
                else:
                    guard_labels = list(resolved_seeds)
        elif isinstance(resolved_seeds, Mapping):
            id_to_idx = {s.id: idx for idx, s in enumerate(samples)}
            idx_list: list[int] = []
            lbl_list: list[Any] = []
            for sid, lbls in resolved_seeds.items():
                if sid in id_to_idx:
                    formatted = self._format_seed_label(lbls)
                    if formatted is not None:
                        idx_list.append(id_to_idx[sid])
                        lbl_list.append(formatted)
            if len(idx_list) >= 2:
                guard_indices = idx_list
                guard_labels = lbl_list
        elif self._is_non_string_sequence(resolved_seeds) and len(resolved_seeds) == len(samples):
            idx_list = []
            lbl_list = []
            for idx, lbls in enumerate(resolved_seeds):
                formatted = self._format_seed_label(lbls)
                if formatted is not None:
                    idx_list.append(idx)
                    lbl_list.append(formatted)
            if len(idx_list) >= 2:
                guard_indices = idx_list
                guard_labels = lbl_list

        return cfg, active_hw, guard_indices, guard_labels

    @staticmethod
    def _adapt_noop_result(
        before_emb: torch.Tensor,
        sample_ids: list[str],
        reason: str,
    ) -> dict[str, Any]:
        """Return standardized non-adapted result payload."""
        return {
            "adapted": False,
            "rolled_back": False,
            "reason": reason,
            "before_embeddings": before_emb,
            "after_embeddings": before_emb,
            "sample_ids": sample_ids,
            "guard": None,
            "train_result": None,
            "train_history": [],
            "adapter_path": None,
            "fingerprint": None,
        }

    @staticmethod
    def _is_peft_wrapped(model: Any) -> bool:
        """Return True if model appears to be a PEFT LoRA wrapper."""
        return model is not None and (
            hasattr(model, "peft_config")
            or hasattr(model, "unload")
            or hasattr(model, "disable_adapter_layers")
        )

    @staticmethod
    def _restore_trainable_params(model: Any) -> Any:
        """Restore requires_grad=True on base model parameters after PEFT removal."""
        if hasattr(model, "requires_grad_"):
            model.requires_grad_(True)
        elif hasattr(model, "parameters"):
            for param in model.parameters():
                param.requires_grad_(True)
        return model

    @classmethod
    def _unwrap_peft_backbone(cls, model: Any) -> Any:
        """Unwrap an existing PEFT wrapper back to a trainable base backbone."""
        current = model
        for _ in range(4):
            if hasattr(current, "unload"):
                current = current.unload()
                continue
            if hasattr(current, "disable_adapter_layers"):
                current.disable_adapter_layers()
                if hasattr(current, "get_base_model"):
                    current = current.get_base_model()
                    continue
                if hasattr(current, "base_model"):
                    current = current.base_model
                    continue
            break
        return cls._restore_trainable_params(current)

    @staticmethod
    def _rollback_backbone(
        candidate_backbone: Any,
        cpu_state_snapshot: dict[str, torch.Tensor] | None,
        target_device: str = "cpu",
    ) -> Any:
        """Restore base backbone via PEFT unload/disable or CPU state_dict snapshot."""
        if cpu_state_snapshot is None:
            if TaskPlugin._is_peft_wrapped(candidate_backbone):
                return TaskPlugin._unwrap_peft_backbone(candidate_backbone)
            return TaskPlugin._restore_trainable_params(candidate_backbone)

        candidate_backbone.load_state_dict(cpu_state_snapshot, strict=True)
        return candidate_backbone.to(target_device)

    def _finalize_adaptation(
        self,
        adapt_cfg: AdaptConfig,
        before_emb: torch.Tensor,
        after_emb: torch.Tensor,
        sample_ids: list[str],
        base_snapshot: Any,
        candidate_backbone: Any,
        train_result: dict[str, Any],
        seed_indices: Sequence[int] | None = None,
        seed_labels: Sequence[Any] | None = None,
        *,
        cpu_state_snapshot: dict[str, torch.Tensor] | None = None,
        target_device: str = "cpu",
        checkpoint_dir: str | Path | None = None,
        fingerprint: str | None = None,
        use_lora: bool = True,
    ) -> tuple[Any, dict[str, Any]]:
        """Evaluate AdaptGuard and return active backbone plus result payload."""
        guard = AdaptGuard(adapt_cfg)
        guard_metrics = guard.evaluate(
            before_emb=before_emb,
            after_emb=after_emb,
            seed_indices=seed_indices,
            seed_labels=seed_labels,
        )
        train_history = _build_train_history(train_result)
        if not guard_metrics.passed:
            restored = (
                base_snapshot
                if base_snapshot is not None
                else self._rollback_backbone(
                    candidate_backbone,
                    cpu_state_snapshot,
                    target_device=target_device,
                )
            )
            self._adapter_fingerprint = None
            return restored, {
                "adapted": False,
                "rolled_back": True,
                "reason": "; ".join(guard_metrics.reasons) or "AdaptGuard check failed.",
                "before_embeddings": before_emb,
                "after_embeddings": before_emb,
                "sample_ids": sample_ids,
                "guard": guard_metrics,
                "train_result": train_result,
                "train_history": train_history,
                "adapter_path": None,
                "fingerprint": None,
            }

        adapter_path: str | None = None
        if checkpoint_dir is not None and use_lora:
            adapter_dir = Path(checkpoint_dir) / "adapter"
            if hasattr(candidate_backbone, "save_pretrained") or hasattr(
                getattr(candidate_backbone, "backbone", None), "save_pretrained"
            ):
                LoRAManager.save_adapter(candidate_backbone, adapter_dir)
                adapter_path = str(adapter_dir)

        self._adapter_fingerprint = fingerprint
        return candidate_backbone, {
            "adapted": True,
            "rolled_back": False,
            "reason": "AdaptGuard passed.",
            "before_embeddings": before_emb,
            "after_embeddings": after_emb,
            "sample_ids": sample_ids,
            "guard": guard_metrics,
            "train_result": train_result,
            "train_history": train_history,
            "adapter_path": adapter_path,
            "fingerprint": fingerprint,
        }
