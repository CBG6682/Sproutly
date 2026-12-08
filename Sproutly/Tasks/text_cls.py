"""Text classification task plugin (single-label and multi-label)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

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
from Sproutly.Data.collators import MLMCollator, TSDAECollator, TextCollator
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
        device: str | None = None,
        amp_dtype: str = "auto",
        trust_remote_code: bool = False,
        tokenizer: Callable[..., Any] | None = None,
        cache: EmbeddingCache | None = None,
        hardware: HardwareProfile | None = None,
    ) -> None:
        super().__init__(label_mode=label_mode, hardware=hardware)
        self.backbone_name = backbone_name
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
        self._adapter_fingerprint = None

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
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run self-supervised NLP adaptation with AdaptGuard rollback protection."""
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
        )

        if not cfg.enabled or len(samples) == 0:
            return self._adapt_noop_result(
                before_emb,
                sample_ids,
                "Adaptation disabled or empty dataset.",
            )

        if isinstance(self.backbone, TfidfSvdTextBackbone) or (
            use_lora and not getattr(self.backbone, "supports_lora", True)
        ):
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

        vocab_size = int(getattr(self.backbone, "vocab_size", 256))
        wrapper = TextAdaptWrapper(
            backbone=candidate_backbone,
            objective=cfg.nlp.objective,
            vocab_size=vocab_size,
            temperature=cfg.nlp.simcse_temperature,
        )

        dataset = TextClassificationDataset(samples=samples, label_mode=self.label_mode)
        tok = self._resolve_tokenizer(self.backbone)
        if tok is not None:
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        word_seg = self._resolve_word_segmenter(self.backbone)
        objective = cfg.nlp.objective.lower()
        if objective == "mlm":
            collator: Any = MLMCollator(
                tokenizer=tok,
                max_length=self.max_length,
                vocab_size=vocab_size,
                mlm_probability=cfg.nlp.mlm_probability,
                seed=cfg.training.seed,
                word_segmenter=word_seg,
            )
        elif objective == "tsdae":
            collator = TSDAECollator(
                tokenizer=tok,
                max_length=self.max_length,
                delete_prob=cfg.nlp.tsdae_delete_prob,
                vocab_size=vocab_size,
                word_segmenter=word_seg,
                seed=cfg.training.seed,
            )
        else:
            simcse_dropout_prob = float(getattr(cfg.nlp, "simcse_dropout_prob", 0.0))
            if simcse_dropout_prob > 0.0:
                collator = TSDAECollator(
                    tokenizer=tok,
                    max_length=self.max_length,
                    delete_prob=simcse_dropout_prob,
                    vocab_size=vocab_size,
                    word_segmenter=word_seg,
                    seed=cfg.training.seed,
                )
            else:
                collator = TextCollator(
                    tokenizer=tok,
                    max_length=self.max_length,
                    vocab_size=vocab_size,
                    word_segmenter=word_seg,
                )

        dl_kwargs = self._resolve_dataloader_kwargs(
            active_hw,
            smoke_test=smoke_test,
            device=target_device,
        )
        if getattr(tok, "is_fast", False):
            # Avoid Rust fast-tokenizer fork deadlocks after featurize() in the parent process.
            dl_kwargs["num_workers"] = 0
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
