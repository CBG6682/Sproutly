"""Text classification task plugin (single-label and multi-label)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import torch
from torch.utils.data import DataLoader

from Sproutly.Core.cache import EmbeddingCache
from Sproutly.Core.hardware import resolve_amp_dtype
from Sproutly.Core.registry import REGISTRY, register_component
from Sproutly.Core.schemas import (
    AdaptConfig,
    BloomConfig,
    LabelAssignment,
    LabelMode,
    SampleRecord,
    TaskType,
)
from Sproutly.Core.session import SessionStore
from Sproutly.Data.collators import MLMCollator, TextCollator
from Sproutly.Data.datasets import TextClassificationDataset
from Sproutly.Engine.adapt_trainer import LoRAAdaptTrainer
from Sproutly.Engine.oracle import BaseAuditor
from Sproutly.Models.lora_adapter import LoRAManager, TextAdaptWrapper
from Sproutly.Models.text_backbone import BaseTextBackbone, TfidfSvdTextBackbone
from Sproutly.Modules.bloom_ops import l2_normalize_fp32
from Sproutly.Tasks.base import TaskPlugin


def _build_text_backbone(
    backbone_name: str,
    max_length: int = 64,
    trust_remote_code: bool = False,
) -> BaseTextBackbone | TfidfSvdTextBackbone:
    """Instantiate a registered text backbone by name."""
    if backbone_name == "TinySyntheticTextEncoder":
        cls = REGISTRY.get("text_backbone", "TinySyntheticTextEncoder")
        return cls(max_length=max_length)
    if backbone_name == "TfidfSvdTextBackbone":
        cls = REGISTRY.get("text_backbone", "TfidfSvdTextBackbone")
        return cls()
    if REGISTRY.has("text_backbone", backbone_name):
        cls = REGISTRY.get("text_backbone", backbone_name)
        return cls()
    hf_cls = REGISTRY.get("text_backbone", "HFTextBackbone")
    return hf_cls(
        model_name=backbone_name,
        max_length=max_length,
        trust_remote_code=trust_remote_code,
    )


@register_component("task", "text_cls", overwrite=True)
class TextClassificationTask(TaskPlugin):
    """Task plugin for single-label and multi-label text classification."""

    task_type = TaskType.TEXT_CLS
    name = "text_cls"

    def __init__(
        self,
        label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
        backbone: BaseTextBackbone | TfidfSvdTextBackbone | None = None,
        backbone_name: str = "TinySyntheticTextEncoder",
        max_length: int = 64,
        batch_size: int = 16,
        device: str = "cpu",
        amp_dtype: str = "auto",
        trust_remote_code: bool = False,
        tokenizer: Callable[..., Any] | None = None,
        cache: EmbeddingCache | None = None,
    ) -> None:
        super().__init__(label_mode=label_mode)
        self.backbone_name = backbone_name
        self.max_length = max(1, int(max_length))
        self.batch_size = max(1, int(batch_size))
        self.device = device
        self.amp_dtype = amp_dtype
        self.trust_remote_code = trust_remote_code
        self.tokenizer = tokenizer
        self.cache = cache
        self._backbone = backbone

    @property
    def backbone(self) -> BaseTextBackbone | TfidfSvdTextBackbone:
        """Lazily construct and return the text backbone."""
        if self._backbone is None:
            self._backbone = _build_text_backbone(
                backbone_name=self.backbone_name,
                max_length=self.max_length,
                trust_remote_code=self.trust_remote_code,
            )
        return self._backbone

    @backbone.setter
    def backbone(self, model: BaseTextBackbone | TfidfSvdTextBackbone) -> None:
        self._backbone = model

    def _resolve_tokenizer(self, model: Any) -> Callable[..., Any] | None:
        """Resolve tokenizer from explicit config or HFTextBackbone attribute."""
        if self.tokenizer is not None:
            return self.tokenizer
        return getattr(model, "tokenizer", None)

    def schema_info(self) -> dict[str, Any]:
        """Return task schema metadata for text classification."""
        return {
            "name": self.name,
            "task_type": self.task_type.value,
            "modality": "text",
            "label_mode": self.label_mode.value,
            "supported_label_modes": [
                LabelMode.SINGLE_LABEL.value,
                LabelMode.MULTI_LABEL.value,
            ],
            "supported_exports": ["csv", "jsonl", "folder"],
            "backbone_name": self.backbone_name,
            "max_length": self.max_length,
        }

    @torch.inference_mode()
    def featurize(
        self,
        samples: Sequence[SampleRecord],
        *,
        backbone: BaseTextBackbone | TfidfSvdTextBackbone | None = None,
        cache_key: str | None = None,
        use_cache: bool = True,
        batch_size: int | None = None,
        device: str | None = None,
    ) -> tuple[torch.Tensor, list[str]]:
        """Extract FP32 L2-normalized text embeddings [N, D] and sample IDs."""
        if use_cache and cache_key is not None and self.cache is not None and self.cache.has(cache_key):
            cached_emb, meta = self.cache.load(cache_key, as_torch=True)
            cached_ids = list(meta.get("sample_ids", [s.id for s in samples]))
            return l2_normalize_fp32(cached_emb), cached_ids

        model = backbone if backbone is not None else self.backbone
        if len(samples) == 0:
            embed_dim = getattr(model, "embed_dim", getattr(model, "n_components", 64))
            return torch.empty((0, int(embed_dim)), dtype=torch.float32), []

        if isinstance(model, TfidfSvdTextBackbone):
            texts = [s.uri_or_text for s in samples]
            sample_ids = [s.id for s in samples]
            if not getattr(model, "_is_fitted", False):
                model.fit(texts)
            embeddings = l2_normalize_fp32(model.encode(texts).detach().cpu())
            if self.cache is not None and cache_key is not None:
                self.cache.save(
                    cache_key,
                    embeddings,
                    sample_ids=sample_ids,
                    metadata={"task": self.name, "backbone": self.backbone_name},
                )
            return embeddings, sample_ids

        target_device = device or self.device
        resolved_amp = resolve_amp_dtype(self.amp_dtype, target_device)
        model = model.to(target_device)
        model.eval()

        dataset = TextClassificationDataset(samples=samples, label_mode=self.label_mode)
        vocab_size = int(getattr(model, "vocab_size", 256))
        collator = TextCollator(
            tokenizer=self._resolve_tokenizer(model),
            max_length=self.max_length,
            vocab_size=vocab_size,
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size or self.batch_size,
            shuffle=False,
            collate_fn=collator,
        )

        emb_chunks: list[torch.Tensor] = []
        sample_ids: list[str] = []
        use_autocast = resolved_amp is not None and str(target_device).startswith("cuda")

        for batch in loader:
            input_ids = batch["input_ids"].to(target_device)
            attention_mask = batch["attention_mask"].to(target_device)
            if use_autocast:
                with torch.amp.autocast(device_type="cuda", dtype=resolved_amp):
                    feats = model(input_ids, attention_mask)
            else:
                feats = model(input_ids, attention_mask)
            emb_chunks.append(l2_normalize_fp32(feats.detach().cpu()))
            sample_ids.extend(list(batch["sample_ids"]))

        embeddings = torch.cat(emb_chunks, dim=0)
        if self.cache is not None and cache_key is not None:
            self.cache.save(
                cache_key,
                embeddings,
                sample_ids=sample_ids,
                metadata={"task": self.name, "backbone": self.backbone_name},
            )
        return embeddings, sample_ids

    def adapt(
        self,
        samples: Sequence[SampleRecord],
        adapt_cfg: AdaptConfig | None = None,
        *,
        seed_indices: Sequence[int] | None = None,
        seed_labels: Sequence[Any] | None = None,
        use_lora: bool = True,
        checkpoint_dir: Path | str | None = None,
        resume_from: Path | str | None = None,
        smoke_test: bool = False,
    ) -> dict[str, Any]:
        """Run self-supervised NLP adaptation with AdaptGuard rollback protection."""
        cfg = adapt_cfg or AdaptConfig()
        before_emb, sample_ids = self.featurize(samples, use_cache=False)

        if not cfg.enabled or len(samples) == 0:
            return {
                "adapted": False,
                "rolled_back": False,
                "reason": "Adaptation disabled or empty dataset.",
                "before_embeddings": before_emb,
                "after_embeddings": before_emb,
                "sample_ids": sample_ids,
                "guard": None,
                "train_result": None,
            }

        if isinstance(self.backbone, TfidfSvdTextBackbone) or not getattr(
            self.backbone, "supports_lora", True
        ):
            return {
                "adapted": False,
                "rolled_back": False,
                "reason": "Backbone does not support LoRA adaptation; using frozen embeddings.",
                "before_embeddings": before_emb,
                "after_embeddings": before_emb,
                "sample_ids": sample_ids,
                "guard": None,
                "train_result": None,
            }

        base_snapshot = copy.deepcopy(self.backbone)
        candidate_backbone = copy.deepcopy(self.backbone)
        if use_lora:
            candidate_backbone = LoRAManager.apply_lora(
                candidate_backbone,
                rank=cfg.lora.rank,
                alpha=cfg.lora.alpha,
                dropout=cfg.lora.dropout,
                target_modules=cfg.lora.target_modules,
            )

        vocab_size = int(getattr(self.backbone, "vocab_size", 256))
        wrapper = TextAdaptWrapper(
            backbone=candidate_backbone,
            objective=cfg.nlp.objective,
            vocab_size=vocab_size,
            temperature=cfg.nlp.simcse_temperature,
        )

        dataset = TextClassificationDataset(samples=samples, label_mode=self.label_mode)
        tok = self._resolve_tokenizer(self.backbone)
        if cfg.nlp.objective.lower() == "mlm":
            collator: Any = MLMCollator(
                tokenizer=tok,
                max_length=self.max_length,
                vocab_size=vocab_size,
                mlm_probability=cfg.nlp.mlm_probability,
                seed=cfg.training.seed,
            )
        else:
            collator = TextCollator(
                tokenizer=tok,
                max_length=self.max_length,
                vocab_size=vocab_size,
            )

        dataloader = DataLoader(
            dataset,
            batch_size=max(1, min(cfg.training.batch_size, len(dataset))),
            shuffle=True,
            collate_fn=collator,
        )

        trainer = LoRAAdaptTrainer()
        train_result = trainer.train(
            wrapper=wrapper,
            dataloader=dataloader,
            adapt_cfg=cfg,
            device=self.device,
            amp_dtype=cfg.training.amp_dtype,
            checkpoint_dir=checkpoint_dir,
            resume_from=resume_from,
            smoke_test=smoke_test,
        )

        after_emb, _ = self.featurize(
            samples,
            backbone=candidate_backbone,
            use_cache=False,
        )
        active_backbone, payload = self._finalize_adaptation(
            adapt_cfg=cfg,
            before_emb=before_emb,
            after_emb=after_emb,
            sample_ids=sample_ids,
            base_snapshot=base_snapshot,
            candidate_backbone=candidate_backbone,
            train_result=train_result,
            seed_indices=seed_indices,
            seed_labels=seed_labels,
        )
        self._backbone = active_backbone
        return payload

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
        """Run BloomEngine label expansion on extracted text embeddings."""
        return self._run_bloom_propose(
            embeddings=embeddings,
            sample_ids=sample_ids,
            seed_labels=seed_labels,
            auditor=auditor,
            bloom_cfg=bloom_cfg,
            session=session,
        )

    def export(
        self,
        samples: Sequence[SampleRecord],
        assignments: Mapping[str, LabelAssignment] | Sequence[LabelAssignment],
        output_dir: str | Path,
        fmt: Literal["csv", "jsonl", "folder"] = "csv",
        **kwargs: Any,
    ) -> Path:
        """Export text label assignments via Data.exporters."""
        return self._export_task_predictions(
            samples=samples,
            assignments=assignments,
            output_dir=output_dir,
            fmt=fmt,
            **kwargs,
        )
