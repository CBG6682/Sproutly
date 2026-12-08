"""Image classification task plugin (single-label and multi-label)."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import torch
from torch.utils.data import DataLoader

from Sproutly.Core.cache import (
    EmbeddingCache,
    compute_adapter_fingerprint,
    compute_dataset_hash,
)
from Sproutly.Core.hardware import HardwareProfile, resolve_amp_dtype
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
from Sproutly.Models.vision_backbone import BaseVisionBackbone, TimmVisionBackbone
from Sproutly.Modules.bloom_ops import l2_normalize_fp32
from Sproutly.Tasks.base import TaskPlugin


def _is_timm_backbone(model: Any) -> bool:
    """Check whether model or its unwrapped PEFT base is a TimmVisionBackbone."""
    if isinstance(model, TimmVisionBackbone):
        return True
    if hasattr(model, "get_base_model"):
        try:
            if isinstance(model.get_base_model(), TimmVisionBackbone):
                return True
        except Exception:
            pass
    base = getattr(model, "base_model", None)
    return isinstance(base, TimmVisionBackbone) or isinstance(
        getattr(base, "model", None), TimmVisionBackbone
    )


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
        device: str | None = None,
        amp_dtype: str = "auto",
        pretrained: bool = True,
        synthetic_images: Mapping[str, torch.Tensor] | None = None,
        allow_synthetic_fallback: bool = True,
        cache: EmbeddingCache | None = None,
        hardware: HardwareProfile | None = None,
    ) -> None:
        super().__init__(label_mode=label_mode, hardware=hardware)
        self.backbone_name = backbone_name
        self.image_size = (
            (int(image_size), int(image_size))
            if isinstance(image_size, int)
            else (int(image_size[0]), int(image_size[1]))
        )
        self.batch_size = max(1, int(batch_size))
        self._explicit_device = device
        self.device = (
            device
            if device is not None
            else (hardware.device if hardware is not None else "cpu")
        )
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
            # Ensure parameters are never created as inference tensors inside inference_mode.
            with torch.inference_mode(False):
                self._backbone = _build_vision_backbone(
                    backbone_name=self.backbone_name,
                    image_size=self.image_size,
                    pretrained=self.pretrained,
                )
        return self._backbone

    @backbone.setter
    def backbone(self, model: BaseVisionBackbone) -> None:
        self._backbone = model
        self._adapter_fingerprint = None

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

    def featurize(
        self,
        samples: Sequence[SampleRecord],
        *,
        backbone: BaseVisionBackbone | None = None,
        cache_key: str | None = None,
        use_cache: bool = True,
        batch_size: int | None = None,
        device: str | None = None,
        hardware: HardwareProfile | None = None,
        synthetic_images: Mapping[str, torch.Tensor] | None = None,
        allow_synthetic_fallback: bool | None = None,
    ) -> tuple[torch.Tensor, list[str]]:
        """Extract FP32 L2-normalized image embeddings [N, D] and sample IDs."""
        cached = self._try_load_cached_embeddings(
            self.cache,
            cache_key,
            samples,
            self.backbone_name,
            use_cache=use_cache,
            backbone_override=backbone,
        )
        if cached is not None:
            return cached

        model = backbone if backbone is not None else self.backbone
        if len(samples) == 0:
            return torch.empty((0, model.embed_dim), dtype=torch.float32), []

        target_device = self._resolve_target_device(device=device, hardware=hardware)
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
            imagenet_norm=_is_timm_backbone(model),
        )
        collator = VisionCollator(image_size=self.image_size)
        dl_kwargs = self._resolve_dataloader_kwargs(hardware, device=target_device)
        loader = DataLoader(
            dataset,
            batch_size=batch_size or self.batch_size,
            shuffle=False,
            collate_fn=collator,
            **dl_kwargs,
        )

        emb_chunks: list[torch.Tensor] = []
        sample_ids: list[str] = []
        use_autocast = resolved_amp is not None and str(target_device).startswith("cuda")

        with torch.inference_mode():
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
        self._save_cached_embeddings(
            self.cache,
            cache_key,
            embeddings,
            samples,
            sample_ids,
            self.backbone_name,
            backbone_override=backbone,
        )
        return embeddings, sample_ids

    def adapt(
        self,
        samples: Sequence[SampleRecord],
        adapt_cfg: AdaptConfig | Mapping[str, Sequence[str]] | Sequence[Any] | None = None,
        seed_labels: Mapping[str, Sequence[str]] | Sequence[Any] | AdaptConfig | None = None,
        hardware: HardwareProfile | None = None,
        checkpoint_dir: Path | str | None = None,
        *,
        seed_indices: Sequence[int] | None = None,
        use_lora: bool = True,
        resume_from: Path | str | None = None,
        smoke_test: bool = False,
        synthetic_images: Mapping[str, torch.Tensor] | None = None,
        allow_synthetic_fallback: bool | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run self-supervised vision adaptation with AdaptGuard rollback protection."""
        cfg, active_hw, guard_indices, guard_labels = self._resolve_adapt_inputs(
            samples=samples,
            adapt_cfg=adapt_cfg,
            seed_labels=seed_labels,
            seed_indices=seed_indices,
            hardware=hardware,
        )
        target_device = self._resolve_target_device(hardware=hardware)

        if (
            cfg.enabled
            and len(samples) > 0
            and self._backbone is not None
            and self._is_peft_wrapped(self._backbone)
        ):
            # Unwrap previous PEFT adapter before re-adapting to avoid double-wrapping.
            self._backbone = self._unwrap_peft_backbone(self._backbone)
            self._adapter_fingerprint = None

        before_emb, sample_ids = self.featurize(
            samples,
            use_cache=False,
            device=target_device,
            hardware=active_hw,
            synthetic_images=synthetic_images,
            allow_synthetic_fallback=allow_synthetic_fallback,
        )

        if not cfg.enabled or len(samples) == 0:
            return self._adapt_noop_result(
                before_emb,
                sample_ids,
                "Adaptation disabled or empty dataset.",
            )

        if not getattr(self.backbone, "supports_lora", True):
            return self._adapt_noop_result(
                before_emb,
                sample_ids,
                "Backbone does not support LoRA adaptation; using frozen embeddings.",
            )

        fp_id = compute_adapter_fingerprint(
            compute_dataset_hash(samples),
            self.backbone_name,
            cfg,
        ).fingerprint_id

        cpu_state_snapshot: dict[str, torch.Tensor] | None = None
        if use_lora:
            candidate_backbone: Any = LoRAManager.apply_lora(
                self.backbone,
                rank=cfg.lora.rank,
                alpha=cfg.lora.alpha,
                dropout=cfg.lora.dropout,
                target_modules=cfg.lora.target_modules,
            )
        else:
            # Snapshot only CPU state_dict to avoid 3x model memory overhead.
            cpu_state_snapshot = {
                k: v.detach().cpu().clone() for k, v in self.backbone.state_dict().items()
            }
            candidate_backbone = self.backbone

        patch_size = int(getattr(self.backbone, "patch_size", cfg.vision.patch_size))
        if getattr(candidate_backbone, "patch_size", None) is None:
            candidate_backbone.patch_size = patch_size

        wrapper_kwargs: dict[str, Any] = {
            "backbone": candidate_backbone,
            "objective": cfg.vision.objective,
            "mask_ratio_start": cfg.vision.mask_ratio_start,
            "mask_ratio_end": cfg.vision.mask_ratio_end,
            "decoder_dim": cfg.vision.mae_decoder_dim,
            "decoder_depth": cfg.vision.mae_decoder_depth,
            "decoder_heads": cfg.vision.mae_decoder_heads,
        }
        if "patch_size" in inspect.signature(VisionAdaptWrapper.__init__).parameters:
            wrapper_kwargs["patch_size"] = patch_size
        wrapper = VisionAdaptWrapper(**wrapper_kwargs)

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
            imagenet_norm=_is_timm_backbone(self.backbone),
        )
        collator = VisionCollator(image_size=self.image_size)
        dl_kwargs = self._resolve_dataloader_kwargs(
            active_hw,
            smoke_test=smoke_test,
            device=target_device,
        )
        dataloader = DataLoader(
            dataset,
            batch_size=max(1, min(cfg.training.batch_size, len(dataset))),
            shuffle=True,
            collate_fn=collator,
            **dl_kwargs,
        )

        trainer = LoRAAdaptTrainer()
        try:
            train_result = trainer.train(
                wrapper=wrapper,
                dataloader=dataloader,
                adapt_cfg=cfg,
                device=target_device,
                amp_dtype=cfg.training.amp_dtype,
                checkpoint_dir=checkpoint_dir,
                resume_from=resume_from,
                smoke_test=smoke_test,
            )
            after_emb, _ = self.featurize(
                samples,
                backbone=candidate_backbone,
                use_cache=False,
                device=target_device,
                hardware=active_hw,
                synthetic_images=synthetic_images,
                allow_synthetic_fallback=allow_synthetic_fallback,
            )
        except Exception:
            self._backbone = self._rollback_backbone(
                candidate_backbone,
                cpu_state_snapshot,
                target_device=target_device,
            )
            self._adapter_fingerprint = None
            raise

        active_backbone, payload = self._finalize_adaptation(
            adapt_cfg=cfg,
            before_emb=before_emb,
            after_emb=after_emb,
            sample_ids=sample_ids,
            base_snapshot=None,
            candidate_backbone=candidate_backbone,
            train_result=train_result,
            seed_indices=guard_indices,
            seed_labels=guard_labels,
            cpu_state_snapshot=cpu_state_snapshot,
            target_device=target_device,
            checkpoint_dir=checkpoint_dir,
            fingerprint=fp_id,
            use_lora=use_lora,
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
