"""Image classification task plugin (single-label and multi-label)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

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
from Sproutly.Data.collators import VisionCollator
from Sproutly.Data.datasets import ImageClassificationDataset
from Sproutly.Engine.adapt_trainer import LoRAAdaptTrainer
from Sproutly.Engine.oracle import BaseAuditor
from Sproutly.Models.lora_adapter import LoRAManager, VisionAdaptWrapper
from Sproutly.Models.vision_backbone import BaseVisionBackbone
from Sproutly.Modules.bloom_ops import l2_normalize_fp32
from Sproutly.Tasks.base import TaskPlugin


def _build_vision_backbone(
    backbone_name: str,
    image_size: tuple[int, int] | int,
    pretrained: bool = True,
) -> BaseVisionBackbone:
    """Instantiate a registered vision backbone by name."""
    if backbone_name == "TinySyntheticViT":
        cls = REGISTRY.get("vision_backbone", "TinySyntheticViT")
        img_sz = image_size[0] if isinstance(image_size, tuple) else int(image_size)
        return cls(image_size=img_sz)
    if REGISTRY.has("vision_backbone", backbone_name):
        cls = REGISTRY.get("vision_backbone", backbone_name)
        return cls()
    timm_cls = REGISTRY.get("vision_backbone", "TimmVisionBackbone")
    return timm_cls(model_name=backbone_name, pretrained=pretrained)


@register_component("task", "image_cls", overwrite=True)
class ImageClassificationTask(TaskPlugin):
    """Task plugin for single-label and multi-label image classification."""

    task_type = TaskType.IMAGE_CLS
    name = "image_cls"

    def __init__(
        self,
        label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
        backbone: BaseVisionBackbone | None = None,
        backbone_name: str = "TinySyntheticViT",
        image_size: tuple[int, int] | int = (32, 32),
        batch_size: int = 16,
        device: str = "cpu",
        amp_dtype: str = "auto",
        pretrained: bool = True,
        synthetic_images: Mapping[str, torch.Tensor] | None = None,
        allow_synthetic_fallback: bool = True,
        cache: EmbeddingCache | None = None,
    ) -> None:
        super().__init__(label_mode=label_mode)
        self.backbone_name = backbone_name
        self.image_size = (
            (int(image_size), int(image_size))
            if isinstance(image_size, int)
            else (int(image_size[0]), int(image_size[1]))
        )
        self.batch_size = max(1, int(batch_size))
        self.device = device
        self.amp_dtype = amp_dtype
        self.pretrained = pretrained
        self.synthetic_images = synthetic_images
        self.allow_synthetic_fallback = allow_synthetic_fallback
        self.cache = cache
        self._backbone = backbone

    @property
    def backbone(self) -> BaseVisionBackbone:
        """Lazily construct and return the vision backbone."""
        if self._backbone is None:
            self._backbone = _build_vision_backbone(
                backbone_name=self.backbone_name,
                image_size=self.image_size,
                pretrained=self.pretrained,
            )
        return self._backbone

    @backbone.setter
    def backbone(self, model: BaseVisionBackbone) -> None:
        self._backbone = model

    def schema_info(self) -> dict[str, Any]:
        """Return task schema metadata for image classification."""
        return {
            "name": self.name,
            "task_type": self.task_type.value,
            "modality": "image",
            "label_mode": self.label_mode.value,
            "supported_label_modes": [
                LabelMode.SINGLE_LABEL.value,
                LabelMode.MULTI_LABEL.value,
            ],
            "supported_exports": ["csv", "jsonl", "folder"],
            "backbone_name": self.backbone_name,
            "image_size": self.image_size,
        }

    @torch.inference_mode()
    def featurize(
        self,
        samples: Sequence[SampleRecord],
        *,
        backbone: BaseVisionBackbone | None = None,
        cache_key: str | None = None,
        use_cache: bool = True,
        batch_size: int | None = None,
        device: str | None = None,
        synthetic_images: Mapping[str, torch.Tensor] | None = None,
        allow_synthetic_fallback: bool | None = None,
    ) -> tuple[torch.Tensor, list[str]]:
        """Extract FP32 L2-normalized image embeddings [N, D] and sample IDs."""
        if use_cache and cache_key is not None and self.cache is not None and self.cache.has(cache_key):
            cached_emb, meta = self.cache.load(cache_key, as_torch=True)
            cached_ids = list(meta.get("sample_ids", [s.id for s in samples]))
            return l2_normalize_fp32(cached_emb), cached_ids

        model = backbone if backbone is not None else self.backbone
        if len(samples) == 0:
            return torch.empty((0, model.embed_dim), dtype=torch.float32), []

        target_device = device or self.device
        resolved_amp = resolve_amp_dtype(self.amp_dtype, target_device)
        model = model.to(target_device)
        model.eval()

        dataset = ImageClassificationDataset(
            samples=samples,
            label_mode=self.label_mode,
            image_size=self.image_size,
            synthetic_images=synthetic_images if synthetic_images is not None else self.synthetic_images,
            allow_synthetic_fallback=(
                self.allow_synthetic_fallback
                if allow_synthetic_fallback is None
                else allow_synthetic_fallback
            ),
        )
        collator = VisionCollator(image_size=self.image_size)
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
            pixel_values = batch["pixel_values"].to(target_device)
            if use_autocast:
                with torch.amp.autocast(device_type="cuda", dtype=resolved_amp):
                    feats = model(pixel_values)
            else:
                feats = model(pixel_values)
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
        synthetic_images: Mapping[str, torch.Tensor] | None = None,
        allow_synthetic_fallback: bool | None = None,
    ) -> dict[str, Any]:
        """Run self-supervised vision adaptation with AdaptGuard rollback protection."""
        cfg = adapt_cfg or AdaptConfig()
        before_emb, sample_ids = self.featurize(
            samples,
            use_cache=False,
            synthetic_images=synthetic_images,
            allow_synthetic_fallback=allow_synthetic_fallback,
        )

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

        base_snapshot = copy.deepcopy(self.backbone)
        candidate_backbone = copy.deepcopy(self.backbone)

        if use_lora:
            if not getattr(candidate_backbone, "supports_lora", True):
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
            candidate_backbone = LoRAManager.apply_lora(
                candidate_backbone,
                rank=cfg.lora.rank,
                alpha=cfg.lora.alpha,
                dropout=cfg.lora.dropout,
                target_modules=cfg.lora.target_modules,
            )

        patch_size = getattr(self.backbone, "patch_size", cfg.vision.patch_size)
        wrapper = VisionAdaptWrapper(
            backbone=candidate_backbone,
            objective=cfg.vision.objective,
            mask_ratio_start=cfg.vision.mask_ratio_start,
            mask_ratio_end=cfg.vision.mask_ratio_end,
            decoder_dim=cfg.vision.mae_decoder_dim,
            decoder_depth=cfg.vision.mae_decoder_depth,
            decoder_heads=cfg.vision.mae_decoder_heads,
        )
        # Ensure SimMIM/MAE patch grid aligns with backbone patch size if needed
        _ = patch_size

        dataset = ImageClassificationDataset(
            samples=samples,
            label_mode=self.label_mode,
            image_size=self.image_size,
            synthetic_images=synthetic_images if synthetic_images is not None else self.synthetic_images,
            allow_synthetic_fallback=(
                self.allow_synthetic_fallback
                if allow_synthetic_fallback is None
                else allow_synthetic_fallback
            ),
        )
        collator = VisionCollator(image_size=self.image_size)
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
            synthetic_images=synthetic_images,
            allow_synthetic_fallback=allow_synthetic_fallback,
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
        """Run BloomEngine label expansion on extracted image embeddings."""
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
        """Export image label assignments via Data.exporters."""
        return self._export_task_predictions(
            samples=samples,
            assignments=assignments,
            output_dir=output_dir,
            fmt=fmt,
            **kwargs,
        )
