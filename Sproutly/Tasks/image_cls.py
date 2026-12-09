"""Image classification task plugin (single-label and multi-label)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import torch
from torch.utils.data import DataLoader

from Sproutly.Core.cache import EmbeddingCache, compute_dataset_hash
from Sproutly.Core.hardware import HardwareProfile, resolve_amp_dtype
from Sproutly.Core.registry import REGISTRY, register_component
from Sproutly.Core.schemas import (
    BloomConfig,
    LabelAssignment,
    LabelMode,
    SampleRecord,
    TaskType,
)
from Sproutly.Core.session import SessionStore
from Sproutly.Data.collators import VisionCollator
from Sproutly.Data.datasets import ImageClassificationDataset
from Sproutly.Engine.oracle import BaseAuditor
from Sproutly.Models.vision_backbone import BaseVisionBackbone, TimmVisionBackbone
from Sproutly.Modules.bloom_ops import l2_normalize_fp32
from Sproutly.Tasks.base import TaskPlugin


def _is_timm_backbone(model: Any) -> bool:
    """Check whether model is a TimmVisionBackbone."""
    return isinstance(model, TimmVisionBackbone)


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
        backbone_names: Sequence[str] | None = None,
        backbones: Sequence[BaseVisionBackbone] | None = None,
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
        if backbone_names is not None:
            resolved_names = [str(n).strip() for n in backbone_names if str(n).strip()]
            if not resolved_names:
                raise ValueError("backbone_names must contain at least one non-empty backbone name.")
            self.backbone_names = resolved_names
            self.backbone_name = resolved_names[0]
        elif backbones is not None and len(backbones) > 0:
            self.backbone_names = [
                str(getattr(b, "model_name", f"vision_backbone_{idx}"))
                for idx, b in enumerate(backbones)
            ]
            self.backbone_name = self.backbone_names[0]
        else:
            self.backbone_names = [str(backbone_name)]
            self.backbone_name = str(backbone_name)

        self._backbones: list[BaseVisionBackbone] | None = (
            list(backbones) if backbones is not None else None
        )
        if backbone is None and self._backbones:
            backbone = self._backbones[0]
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
            "backbone_names": list(self.backbone_names),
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

    def featurize_ensemble(
        self,
        samples: Sequence[SampleRecord],
        *,
        backbone_names: Sequence[str] | None = None,
        batch_size: int | None = None,
        use_cache: bool = True,
        device: str | None = None,
        hardware: HardwareProfile | None = None,
        cache_key: str | None = None,
        synthetic_images: Mapping[str, torch.Tensor] | None = None,
        allow_synthetic_fallback: bool | None = None,
        **kwargs: Any,
    ) -> tuple[list[torch.Tensor], list[str]]:
        """Extract FP32 L2-normalized embeddings [N, D_m] sequentially for each vision backbone."""
        names = (
            [str(n).strip() for n in backbone_names if str(n).strip()]
            if backbone_names is not None
            else list(self.backbone_names)
        )
        if not names:
            raise ValueError("backbone_names must contain at least one backbone name.")

        dataset_hash = (
            compute_dataset_hash(samples)
            if (len(samples) > 0 and self.cache is not None and use_cache)
            else ""
        )
        embeddings_list: list[torch.Tensor] = []
        aligned_ids: list[str] = []

        for idx, name in enumerate(names):
            if self._backbones is not None and idx < len(self._backbones):
                emb, ids = self.featurize(
                    samples,
                    backbone=self._backbones[idx],
                    use_cache=False,
                    batch_size=batch_size,
                    device=device,
                    hardware=hardware,
                    synthetic_images=synthetic_images,
                    allow_synthetic_fallback=allow_synthetic_fallback,
                )
            else:
                per_key = (
                    (f"{cache_key}:{name}" if cache_key else f"{self.name}:{name}:{dataset_hash}")
                    if (self.cache is not None and use_cache and len(samples) > 0)
                    else None
                )
                if idx == 0 and name == self.backbone_name:
                    emb, ids = self.featurize(
                        samples,
                        cache_key=per_key,
                        use_cache=use_cache,
                        batch_size=batch_size,
                        device=device,
                        hardware=hardware,
                        synthetic_images=synthetic_images,
                        allow_synthetic_fallback=allow_synthetic_fallback,
                    )
                else:
                    cached = self._try_load_cached_embeddings(
                        self.cache,
                        per_key,
                        samples,
                        name,
                        use_cache=use_cache,
                    )
                    if cached is not None:
                        emb, ids = cached
                    else:
                        with torch.inference_mode(False):
                            sec_model = _build_vision_backbone(
                                backbone_name=name,
                                image_size=self.image_size,
                                pretrained=self.pretrained,
                            )
                        try:
                            emb, ids = self.featurize(
                                samples,
                                backbone=sec_model,
                                use_cache=False,
                                batch_size=batch_size,
                                device=device,
                                hardware=hardware,
                                synthetic_images=synthetic_images,
                                allow_synthetic_fallback=allow_synthetic_fallback,
                            )
                            if len(samples) > 0:
                                self._save_cached_embeddings(
                                    self.cache,
                                    per_key,
                                    emb,
                                    samples,
                                    ids,
                                    name,
                                )
                        finally:
                            try:
                                sec_model.to("cpu")
                            except Exception:
                                pass
                            del sec_model
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()

            if idx == 0:
                aligned_ids = ids
            elif ids != aligned_ids:
                raise RuntimeError("Sample ID alignment mismatch across ensemble vision backbones.")
            embeddings_list.append(emb)

        return embeddings_list, aligned_ids

    def propose(
        self,
        embeddings: torch.Tensor | Sequence[torch.Tensor] | None,
        sample_ids: Sequence[str] | None,
        seed_labels: Mapping[str, Sequence[str]],
        auditor: BaseAuditor | None = None,
        bloom_cfg: BloomConfig | None = None,
        session: SessionStore | None = None,
        *,
        samples: Sequence[SampleRecord] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run BloomEngine label expansion on extracted image embeddings."""
        resolved_emb = embeddings
        resolved_ids = sample_ids
        if resolved_emb is None:
            if samples is None:
                raise ValueError("samples must be provided when embeddings is None.")
            if len(self.backbone_names) > 1:
                resolved_emb, resolved_ids = self.featurize_ensemble(samples, **kwargs)
            else:
                resolved_emb, resolved_ids = self.featurize(samples, **kwargs)
        if resolved_ids is None:
            raise ValueError("sample_ids must be provided when embeddings are supplied.")
        return self._run_bloom_propose(
            embeddings=resolved_emb,
            sample_ids=resolved_ids,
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
