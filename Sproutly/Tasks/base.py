"""Abstract task plugin contract for Sproutly."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import torch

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


class TaskPlugin(ABC):
    """Abstract base class defining the plugin contract for labeling tasks."""

    task_type: TaskType
    name: str

    def __init__(self, label_mode: LabelMode | str = LabelMode.SINGLE_LABEL) -> None:
        self.label_mode = (
            label_mode
            if isinstance(label_mode, LabelMode)
            else LabelMode(str(label_mode))
        )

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
        active_auditor = auditor if auditor is not None else InteractiveCallbackAuditor()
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
    ) -> tuple[Any, dict[str, Any]]:
        """Evaluate AdaptGuard and return active backbone plus result payload."""
        guard = AdaptGuard(adapt_cfg)
        guard_metrics = guard.evaluate(
            before_emb=before_emb,
            after_emb=after_emb,
            seed_indices=seed_indices,
            seed_labels=seed_labels,
        )
        if not guard_metrics.passed:
            return base_snapshot, {
                "adapted": False,
                "rolled_back": True,
                "reason": "; ".join(guard_metrics.reasons) or "AdaptGuard check failed.",
                "before_embeddings": before_emb,
                "after_embeddings": before_emb,
                "sample_ids": sample_ids,
                "guard": guard_metrics,
                "train_result": train_result,
            }
        return candidate_backbone, {
            "adapted": True,
            "rolled_back": False,
            "reason": "AdaptGuard passed.",
            "before_embeddings": before_emb,
            "after_embeddings": after_emb,
            "sample_ids": sample_ids,
            "guard": guard_metrics,
            "train_result": train_result,
        }
