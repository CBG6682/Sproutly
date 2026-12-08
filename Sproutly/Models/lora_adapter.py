"""LoRA management and self-supervised domain adaptation wrappers."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from Sproutly.Models.text_backbone import BaseTextBackbone, _pool_text_tokens
from Sproutly.Models.vision_backbone import BaseVisionBackbone
from Sproutly.Modules.mae import MAELightDecoder
from Sproutly.Modules.nlp_objectives import MLMHead, SimCSELoss, TSDAELoss
from Sproutly.Modules.simmim import PatchMaskGenerator, SimMIMHead

_TARGET_MODULE_CANDIDATES: tuple[tuple[str, ...], ...] = (
    ("q_proj", "k_proj", "v_proj", "out_proj"),
    ("qkv", "proj"),
    ("query", "key", "value"),
    ("query_proj", "key_proj", "value_proj"),
    ("q_lin", "k_lin", "v_lin", "out_lin"),
    ("out_proj", "linear1", "linear2"),
)


def _resolve_tied_embedding_weight(
    backbone: nn.Module,
    vocab_size: int,
    embed_dim: int,
) -> torch.Tensor | None:
    """Extract input word embedding weight ``[V, D]`` from backbone or PEFT wrapper."""
    candidates: list[Any] = [backbone]
    base = getattr(backbone, "base_model", None)
    if base is not None:
        candidates.append(base)
        inner = getattr(base, "model", None)
        if inner is not None:
            candidates.append(inner)
    inner_direct = getattr(backbone, "model", None)
    if inner_direct is not None:
        candidates.append(inner_direct)

    for cand in candidates:
        get_emb = getattr(cand, "get_input_embedding_weight", None)
        if callable(get_emb):
            weight = get_emb()
            if (
                isinstance(weight, torch.Tensor)
                and weight.ndim == 2
                and tuple(weight.shape) == (vocab_size, embed_dim)
            ):
                return weight
    return None


def _check_lora_support(model: nn.Module) -> None:
    """Raise ValueError if the model or wrapped backbone explicitly disables LoRA."""
    if hasattr(model, "supports_lora") and not getattr(model, "supports_lora"):
        raise ValueError("Backbone does not support LoRA adaptation; use frozen embeddings.")
    backbone = getattr(model, "backbone", None)
    if (
        backbone is not None
        and hasattr(backbone, "supports_lora")
        and not getattr(backbone, "supports_lora")
    ):
        raise ValueError("Backbone does not support LoRA adaptation; use frozen embeddings.")


def _disambiguate_target_modules(
    targets: list[str],
    linear_paths: list[str],
    non_linear_paths: list[str],
) -> list[str]:
    """Expand target suffixes when a leaf name collides with a non-Linear module (e.g., Conv2d)."""
    resolved: list[str] = []
    seen: set[str] = set()

    for leaf in targets:
        collides = any(p == leaf or p.endswith(f".{leaf}") for p in non_linear_paths)
        if not collides:
            if leaf not in seen:
                resolved.append(leaf)
                seen.add(leaf)
            continue

        matching_linear = [p for p in linear_paths if p == leaf or p.endswith(f".{leaf}")]
        for path in matching_linear:
            parts = path.split(".")
            chosen: str | None = None
            for depth in range(2, len(parts) + 1):
                candidate = ".".join(parts[-depth:])
                if not any(p == candidate or p.endswith(f".{candidate}") for p in non_linear_paths):
                    chosen = candidate
                    break
            if chosen is not None and chosen not in seen:
                resolved.append(chosen)
                seen.add(chosen)

    return resolved


def _infer_target_modules(model: nn.Module) -> list[str]:
    """Infer suitable nn.Linear module suffixes for PEFT LoRA injection."""
    linear_paths = [
        name for name, module in model.named_modules() if name and isinstance(module, nn.Linear)
    ]
    non_linear_paths = [
        name for name, module in model.named_modules() if name and not isinstance(module, nn.Linear)
    ]
    linear_names = {path.split(".")[-1] for path in linear_paths}
    if not linear_names:
        raise ValueError("No nn.Linear modules found in model for LoRA adaptation.")

    for group in _TARGET_MODULE_CANDIDATES:
        matched = [name for name in group if name in linear_names]
        # Require the primary projection(s) of a group so out_proj alone does not mask FFN layers.
        if matched and (group[0] in linear_names or len(matched) >= 2):
            resolved = _disambiguate_target_modules(matched, linear_paths, non_linear_paths)
            if resolved:
                return resolved

    excluded = {"head", "classifier", "lm_head", "cls"}
    fallback = sorted(name for name in linear_names if name not in excluded)
    candidates = fallback if fallback else sorted(linear_names)
    resolved_fallback = _disambiguate_target_modules(candidates, linear_paths, non_linear_paths)
    return resolved_fallback if resolved_fallback else candidates


def _ensure_peft_torchao_compat() -> None:
    """Disable peft's optional torchao dispatch when an incompatible torchao version is installed."""
    try:
        import peft.import_utils as peft_import_utils
    except Exception:
        return

    is_torchao_fn = getattr(peft_import_utils, "is_torchao_available", None)
    if not callable(is_torchao_fn):
        return

    try:
        is_torchao_fn()
    except ImportError as exc:
        if "torchao" not in str(exc).lower():
            raise
        warnings.warn(
            "Incompatible torchao version detected by peft; disabling optional peft torchao dispatch.",
            UserWarning,
            stacklevel=3,
        )

        def _disabled_torchao() -> bool:
            return False

        peft_import_utils.is_torchao_available = _disabled_torchao
        for module in list(sys.modules.values()):
            mod_name = getattr(module, "__name__", "")
            if module is not None and (mod_name == "peft" or mod_name.startswith("peft.")):
                if hasattr(module, "is_torchao_available"):
                    setattr(module, "is_torchao_available", _disabled_torchao)


class LoRAManager:
    """Stateless utility wrapper around ``peft`` for LoRA injection and I/O."""

    @staticmethod
    def apply_lora(
        model: nn.Module,
        rank: int = 8,
        alpha: int = 16,
        dropout: float = 0.05,
        target_modules: list[str] | None = None,
    ) -> nn.Module:
        """Attach LoRA adapters to a compatible vision or text backbone.

        Args:
            model: Backbone module to adapt.
            rank: LoRA rank ``r``.
            alpha: LoRA scaling factor ``lora_alpha``.
            dropout: LoRA dropout probability.
            target_modules: Optional list of linear layer names; inferred automatically if None.

        Returns:
            PEFT-wrapped module with trainable LoRA parameters.
        """
        _check_lora_support(model)
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            raise ImportError(
                "peft is required for LoRAManager. Install with `pip install peft`."
            ) from exc
        _ensure_peft_torchao_compat()

        resolved_targets = (
            list(target_modules) if target_modules is not None else _infer_target_modules(model)
        )
        lora_cfg = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=dropout,
            bias="none",
            target_modules=resolved_targets,
        )
        return get_peft_model(model, lora_cfg)

    @staticmethod
    def save_adapter(model: nn.Module, save_dir: Path) -> Path:
        """Persist PEFT adapter weights and config to ``save_dir``."""
        target_dir = Path(save_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        if hasattr(model, "save_pretrained"):
            model.save_pretrained(str(target_dir))
            return target_dir
        backbone = getattr(model, "backbone", None)
        if backbone is not None and hasattr(backbone, "save_pretrained"):
            backbone.save_pretrained(str(target_dir))
            return target_dir

        raise ValueError("Model does not contain a PEFT adapter with `save_pretrained`.")

    @staticmethod
    def load_adapter(base_model: nn.Module, adapter_dir: Path) -> nn.Module:
        """Load saved PEFT adapter weights onto ``base_model``."""
        _check_lora_support(base_model)
        src_dir = Path(adapter_dir)
        if not src_dir.exists():
            raise FileNotFoundError(f"Adapter directory does not exist: {src_dir}")
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise ImportError(
                "peft is required for LoRAManager. Install with `pip install peft`."
            ) from exc
        _ensure_peft_torchao_compat()

        return PeftModel.from_pretrained(base_model, str(src_dir))


class VisionAdaptWrapper(nn.Module):
    """Self-supervised vision domain adaptation wrapper (SimMIM or MAE)."""

    def __init__(
        self,
        backbone: BaseVisionBackbone,
        objective: str = "simmim",
        mask_ratio_start: float = 0.4,
        mask_ratio_end: float = 0.75,
        decoder_dim: int = 192,
        decoder_depth: int = 2,
        decoder_heads: int = 3,
    ) -> None:
        super().__init__()
        obj = objective.lower()
        if obj not in {"simmim", "mae"}:
            raise ValueError(f"Unsupported vision objective '{objective}'. Expected 'simmim' or 'mae'.")

        self.backbone = backbone
        self.objective = obj
        self.patch_size = int(getattr(backbone, "patch_size", 16))
        self.embed_dim = int(backbone.embed_dim)
        in_chans = int(getattr(backbone, "in_chans", 3))

        self.mask_generator = PatchMaskGenerator(
            patch_size=self.patch_size,
            mask_ratio_start=mask_ratio_start,
            mask_ratio_end=mask_ratio_end,
        )
        if obj == "simmim":
            self.head: nn.Module = SimMIMHead(
                embed_dim=self.embed_dim,
                patch_size=self.patch_size,
                in_chans=in_chans,
            )
        else:
            self.head = MAELightDecoder(
                encoder_dim=self.embed_dim,
                decoder_dim=decoder_dim,
                depth=decoder_depth,
                num_heads=decoder_heads,
                patch_size=self.patch_size,
                in_chans=in_chans,
            )

    def forward(
        self,
        pixel_values: torch.Tensor,
        progress: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Run masked image reconstruction and return loss and embeddings.

        Args:
            pixel_values: Input image batch of shape ``[B, C, H, W]``.
            progress: Curriculum progress in ``[0.0, 1.0]`` for mask ratio scaling.

        Returns:
            Dictionary with keys ``loss`` (scalar float32), ``embeddings`` ``[B, D]``,
            ``pred``, and ``patch_mask`` ``[B, H_p, W_p]``.
        """
        bsz, _, height, width = pixel_values.shape
        # Pad spatial dimensions to multiples of patch_size before patch masking and head loss.
        pad_h = (self.patch_size - height % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - width % self.patch_size) % self.patch_size
        if pad_h > 0 or pad_w > 0:
            aligned_pixels = F.pad(pixel_values, (0, pad_w, 0, pad_h))
        else:
            aligned_pixels = pixel_values

        _, _, aligned_h, aligned_w = aligned_pixels.shape
        patch_mask = self.mask_generator(
            bsz,
            aligned_h,
            aligned_w,
            progress=progress,
            device=aligned_pixels.device,
        )

        px_mask = (
            patch_mask.unsqueeze(1)
            .repeat_interleave(self.patch_size, dim=2)
            .repeat_interleave(self.patch_size, dim=3)
        )

        masked_pixels = aligned_pixels * (~px_mask).to(dtype=aligned_pixels.dtype)
        embeddings, patch_tokens = self.backbone.forward_features(masked_pixels)
        loss, pred = self.head(patch_tokens, aligned_pixels, patch_mask)
        return {
            "loss": loss,
            "embeddings": embeddings,
            "pred": pred,
            "patch_mask": patch_mask,
        }


class TextAdaptWrapper(nn.Module):
    """Self-supervised NLP domain adaptation wrapper (MLM, SimCSE, or TSDAE)."""

    def __init__(
        self,
        backbone: BaseTextBackbone,
        objective: str = "mlm",
        vocab_size: int = 256,
        temperature: float = 0.05,
    ) -> None:
        super().__init__()
        obj = objective.lower()
        if obj not in {"mlm", "simcse", "tsdae"}:
            raise ValueError(
                f"Unsupported text objective '{objective}'. Expected 'mlm', 'simcse', or 'tsdae'."
            )

        self.backbone = backbone
        self.objective = obj
        self.vocab_size = int(getattr(backbone, "vocab_size", vocab_size))
        embed_dim = int(backbone.embed_dim)

        if obj == "mlm":
            tied_weight = _resolve_tied_embedding_weight(backbone, self.vocab_size, embed_dim)
            self.head: nn.Module = MLMHead(
                hidden_dim=embed_dim,
                vocab_size=self.vocab_size,
                tied_weight=tied_weight,
            )
        elif obj == "simcse":
            self.head = SimCSELoss(temperature=temperature)
        else:
            self.head = TSDAELoss(hidden_dim=embed_dim, vocab_size=self.vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        noisy_input_ids: torch.Tensor | None = None,
        noisy_attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute unsupervised text adaptation loss and sentence embeddings.

        Args:
            input_ids: Input token IDs of shape ``[B, T]`` (int64).
            attention_mask: Attention mask of shape ``[B, T]``.
            labels: Optional MLM labels of shape ``[B, T]`` (``-100`` for ignored tokens).
            noisy_input_ids: Optional corrupted token IDs ``[B, T]`` for SimCSE/TSDAE.
            noisy_attention_mask: Optional mask ``[B, T]`` for ``noisy_input_ids``.

        Returns:
            Dictionary with keys ``loss`` (scalar float32) and ``embeddings`` ``[B, D]``.
        """
        if self.objective == "mlm":
            hidden_states = self.backbone.forward_tokens(input_ids, attention_mask)
            pooling = getattr(self.backbone, "pooling", "mean")
            embeddings = _pool_text_tokens(hidden_states, attention_mask, pooling)
            target_labels = labels if labels is not None else torch.full_like(input_ids, -100)
            loss = self.head(hidden_states, target_labels)
            return {"loss": loss, "embeddings": embeddings}

        if self.objective == "simcse":
            emb_view1 = self.backbone(input_ids, attention_mask)
            v2_ids = noisy_input_ids if noisy_input_ids is not None else input_ids
            v2_mask = noisy_attention_mask if noisy_attention_mask is not None else attention_mask
            emb_view2 = self.backbone(v2_ids, v2_mask)
            loss = self.head(emb_view1, emb_view2)
            return {"loss": loss, "embeddings": emb_view1}

        noisy_ids = noisy_input_ids if noisy_input_ids is not None else input_ids
        noisy_mask = noisy_attention_mask if noisy_attention_mask is not None else attention_mask
        pooled_noisy = self.backbone(noisy_ids, noisy_mask)
        loss = self.head(pooled_noisy, input_ids, attention_mask)
        return {"loss": loss, "embeddings": pooled_noisy}
