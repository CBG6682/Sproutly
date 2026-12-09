"""Text classification task plugin (single-label and multi-label)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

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
from Sproutly.Data.collators import TextCollator
from Sproutly.Data.datasets import TextClassificationDataset
from Sproutly.Engine.oracle import BaseAuditor
from Sproutly.Models.text_backbone import BaseTextBackbone, TfidfSvdTextBackbone
from Sproutly.Modules.bloom_ops import cosine_prototype_scores, l2_normalize_fp32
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
        backbone_names: Sequence[str] | None = None,
        backbones: Sequence[BaseTextBackbone | TfidfSvdTextBackbone] | None = None,
        max_length: int = 64,
        batch_size: int = 16,
        device: str | None = None,
        amp_dtype: str = "auto",
        trust_remote_code: bool = False,
        tokenizer: Callable[..., Any] | None = None,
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
                str(getattr(b, "model_name", f"text_backbone_{idx}"))
                for idx, b in enumerate(backbones)
            ]
            self.backbone_name = self.backbone_names[0]
        else:
            self.backbone_names = [str(backbone_name)]
            self.backbone_name = str(backbone_name)

        self._backbones: list[BaseTextBackbone | TfidfSvdTextBackbone] | None = (
            list(backbones) if backbones is not None else None
        )
        if backbone is None and self._backbones:
            backbone = self._backbones[0]
        self.max_length = max(1, int(max_length))
        self.batch_size = max(1, int(batch_size))
        self._explicit_device = device
        self.device = (
            device
            if device is not None
            else (hardware.device if hardware is not None else "cpu")
        )
        self.amp_dtype = amp_dtype
        self.trust_remote_code = trust_remote_code
        self.tokenizer = tokenizer
        self.cache = cache
        self._backbone = backbone

    @property
    def backbone(self) -> BaseTextBackbone | TfidfSvdTextBackbone:
        """Lazily construct and return the text backbone."""
        if self._backbone is None:
            # Ensure parameters are never created as inference tensors inside inference_mode.
            with torch.inference_mode(False):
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
            "backbone_names": list(self.backbone_names),
            "max_length": self.max_length,
        }

    def _resolve_word_segmenter(self, model: Any) -> Callable[[str], str] | None:
        """Resolve optional word segmenter hook attached to text backbone."""
        return getattr(model, "word_segmenter", None)

    def featurize(
        self,
        samples: Sequence[SampleRecord],
        *,
        backbone: BaseTextBackbone | TfidfSvdTextBackbone | None = None,
        cache_key: str | None = None,
        use_cache: bool = True,
        batch_size: int | None = None,
        device: str | None = None,
        hardware: HardwareProfile | None = None,
    ) -> tuple[torch.Tensor, list[str]]:
        """Extract FP32 L2-normalized text embeddings [N, D] and sample IDs."""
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
            embed_dim = getattr(model, "embed_dim", getattr(model, "n_components", 64))
            return torch.empty((0, int(embed_dim)), dtype=torch.float32), []

        if isinstance(model, TfidfSvdTextBackbone):
            texts = [s.uri_or_text for s in samples]
            sample_ids = [s.id for s in samples]
            if not getattr(model, "_is_fitted", False):
                model.fit(texts)
            embeddings = l2_normalize_fp32(model.encode(texts).detach().cpu())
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

        target_device = self._resolve_target_device(device=device, hardware=hardware)
        resolved_amp = resolve_amp_dtype(self.amp_dtype, target_device)
        model = model.to(target_device)
        model.eval()

        dataset = TextClassificationDataset(samples=samples, label_mode=self.label_mode)
        vocab_size = int(getattr(model, "vocab_size", 256))
        tok = self._resolve_tokenizer(model)
        if tok is not None:
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        collator = TextCollator(
            tokenizer=tok,
            max_length=self.max_length,
            vocab_size=vocab_size,
            word_segmenter=self._resolve_word_segmenter(model),
        )
        dl_kwargs = self._resolve_dataloader_kwargs(hardware, device=target_device)
        if getattr(tok, "is_fast", False):
            # Avoid Rust fast-tokenizer fork deadlocks on Linux/Colab.
            dl_kwargs["num_workers"] = 0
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
        **kwargs: Any,
    ) -> tuple[list[torch.Tensor], list[str]]:
        """Extract FP32 L2-normalized embeddings [N, D_m] sequentially for each text backbone."""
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
                            sec_model = _build_text_backbone(
                                backbone_name=name,
                                max_length=self.max_length,
                                trust_remote_code=self.trust_remote_code,
                            )
                        try:
                            emb, ids = self.featurize(
                                samples,
                                backbone=sec_model,
                                use_cache=False,
                                batch_size=batch_size,
                                device=device,
                                hardware=hardware,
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
                            if hasattr(sec_model, "to"):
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
                raise RuntimeError("Sample ID alignment mismatch across ensemble text backbones.")
            embeddings_list.append(emb)

        return embeddings_list, aligned_ids

    def encode_text(
        self,
        texts: Sequence[str],
        batch_size: int | None = None,
    ) -> torch.Tensor | None:
        """Encode text strings into L2-normalized FP32 embeddings [N, D] via primary backbone."""
        model = self._backbones[0] if (self._backbones is not None and len(self._backbones) > 0) else self.backbone
        if isinstance(model, TfidfSvdTextBackbone) and not getattr(model, "_is_fitted", False):
            return None
        if len(texts) == 0:
            embed_dim = int(getattr(model, "embed_dim", getattr(model, "n_components", 64)))
            return torch.empty((0, embed_dim), dtype=torch.float32)
        records = [
            SampleRecord(
                id=f"_zs_txt_{idx}",
                uri_or_text=str(text),
                modality="text",
                split="prompt",
            )
            for idx, text in enumerate(texts)
        ]
        embs, _ = self.featurize(
            records,
            backbone=model,
            use_cache=False,
            batch_size=batch_size,
        )
        return l2_normalize_fp32(embs.detach().cpu())

    def compute_zero_shot_scores(
        self,
        embeddings: torch.Tensor | Sequence[torch.Tensor],
        classes: Sequence[str],
        *,
        backbone_names: Sequence[str] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Compute zero-shot class scores [N, C] and class embeddings [C, D] using primary text backbone."""
        del backbone_names
        if len(classes) == 0:
            return None, None
        emb_list = [embeddings] if isinstance(embeddings, torch.Tensor) else list(embeddings)
        if not emb_list:
            return None, None

        prompts = [f"Category: {str(c).replace('_', ' ').strip()}" for c in classes]
        class_embs = self.encode_text(prompts)
        if class_embs is None:
            return None, None

        primary_emb = emb_list[0]
        if primary_emb.ndim != 2 or primary_emb.shape[1] != class_embs.shape[1]:
            return None, None
        if primary_emb.shape[0] == 0:
            return torch.empty((0, len(classes)), dtype=torch.float32), class_embs

        cos = cosine_prototype_scores(primary_emb.detach().cpu(), class_embs)
        if self.label_mode == LabelMode.SINGLE_LABEL and len(classes) >= 2:
            scores = torch.softmax(cos / 0.10, dim=-1).to(dtype=torch.float32)
        else:
            scores = cos.clamp(0.0, 1.0).to(dtype=torch.float32)
        return scores, class_embs

    def propose(
        self,
        embeddings: torch.Tensor | Sequence[torch.Tensor] | None,
        sample_ids: Sequence[str] | None,
        seed_labels: Mapping[str, Sequence[str]],
        auditor: BaseAuditor | None = None,
        bloom_cfg: BloomConfig | None = None,
        session: SessionStore | None = None,
        zero_shot_scores: torch.Tensor | None = None,
        *,
        samples: Sequence[SampleRecord] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run BloomEngine label expansion on extracted text embeddings."""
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
            zero_shot_scores=zero_shot_scores,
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
