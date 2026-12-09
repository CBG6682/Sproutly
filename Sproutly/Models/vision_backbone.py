"""Vision backbone implementations for Sproutly."""

from __future__ import annotations

from collections.abc import Sequence
import math
import os
from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from Sproutly.Core.registry import register_component
from Sproutly.Modules.bloom_ops import l2_normalize_fp32


class BaseVisionBackbone(nn.Module, ABC):
    """Abstract base class for vision feature extractors."""

    embed_dim: int
    patch_size: int
    in_chans: int

    @abstractmethod
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Extract image-level embeddings.

        Args:
            pixel_values: Input image batch of shape ``[B, C, H, W]`` (float).

        Returns:
            Pooled embeddings of shape ``[B, D]``.
        """

    @abstractmethod
    def forward_features(
        self,
        pixel_values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract both pooled embeddings and spatial/patch tokens.

        Args:
            pixel_values: Input image batch of shape ``[B, C, H, W]`` (float).

        Returns:
            Tuple ``(cls_or_pooled, patch_tokens)`` with shapes ``[B, D]`` and ``[B, N_p, D]``.
        """


@register_component("vision_backbone", "TimmVisionBackbone")
class TimmVisionBackbone(BaseVisionBackbone):
    """Wrapper around ``timm`` vision backbones (ViT, DINOv2, CLIP, ResNet, MobileNet)."""

    def __init__(
        self,
        model_name: str,
        pretrained: bool = True,
        pool_mode: str = "token",
        in_chans: int = 3,
    ) -> None:
        super().__init__()
        if pool_mode not in {"token", "avg", "head"}:
            raise ValueError(
                f"Unsupported pool_mode '{pool_mode}'. Expected one of 'token', 'avg', 'head'."
            )
        try:
            import timm
        except ImportError as exc:
            raise ImportError(
                "timm is required for TimmVisionBackbone. Install with `pip install timm`."
            ) from exc

        self.model_name = model_name
        self.pool_mode = pool_mode
        create_kwargs: dict[str, Any] = {
            "pretrained": pretrained,
            "num_classes": 0,
        }
        if in_chans != 3:
            create_kwargs["in_chans"] = int(in_chans)

        try:
            self.model: Any = timm.create_model(
                model_name,
                dynamic_img_size=True,
                **create_kwargs,
            )
        except TypeError:
            self.model = timm.create_model(model_name, **create_kwargs)

        embed_dim = getattr(self.model, "num_features", None) or getattr(
            self.model, "embed_dim", None
        )
        if embed_dim is None:
            raise ValueError(f"Could not infer embedding dimension for timm model '{model_name}'.")
        self.embed_dim = int(embed_dim)

        patch_size = 16
        patch_embed = getattr(self.model, "patch_embed", None)
        if patch_embed is not None and hasattr(patch_embed, "patch_size"):
            raw_ps = patch_embed.patch_size
            patch_size = int(raw_ps[0] if isinstance(raw_ps, (tuple, list)) else raw_ps)
        self.patch_size = patch_size

        inferred_chans = getattr(self.model, "in_chans", None)
        if inferred_chans is None and patch_embed is not None:
            proj = getattr(patch_embed, "proj", None)
            inferred_chans = getattr(proj, "in_channels", None)
        if inferred_chans is None:
            cfg = getattr(self.model, "default_cfg", None) or getattr(
                self.model, "pretrained_cfg", None
            )
            if isinstance(cfg, dict):
                input_size = cfg.get("input_size")
                if isinstance(input_size, (tuple, list)) and len(input_size) == 3:
                    inferred_chans = input_size[0]
        self.in_chans = int(inferred_chans if inferred_chans is not None else in_chans)

    def forward_features(
        self,
        pixel_values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract pooled image embeddings and patch tokens from a timm backbone.

        Args:
            pixel_values: Input images of shape ``[B, C, H, W]``.

        Returns:
            Tuple ``(cls_or_pooled [B, D], patch_tokens [B, N_p, D])``.
        """
        feats = self.model.forward_features(pixel_values)

        if feats.ndim == 4:
            output_fmt = str(getattr(self.model, "output_fmt", "")).upper()
            is_nhwc = output_fmt == "NHWC" or (
                output_fmt != "NCHW"
                and feats.shape[-1] == self.embed_dim
                and feats.shape[1] != self.embed_dim
            )
            if hasattr(self.model, "forward_head"):
                pooled = self.model.forward_head(feats, pre_logits=True)
            elif is_nhwc:
                pooled = feats.float().mean(dim=(1, 2)).to(feats.dtype)
            else:
                pooled = feats.float().mean(dim=(-2, -1)).to(feats.dtype)

            if is_nhwc:
                patch_tokens = feats.flatten(1, 2)
            else:
                patch_tokens = feats.flatten(2).transpose(1, 2)
            return pooled, patch_tokens

        if feats.ndim == 2:
            return feats, feats.unsqueeze(1)

        if feats.ndim != 3:
            raise ValueError(f"Unexpected timm feature tensor rank: {feats.ndim}")

        num_prefix = int(getattr(self.model, "num_prefix_tokens", 1))
        has_patches = feats.shape[1] > num_prefix and num_prefix > 0
        patch_tokens = feats[:, num_prefix:, :] if has_patches else feats

        if self.pool_mode == "head" and hasattr(self.model, "forward_head"):
            pooled = self.model.forward_head(feats, pre_logits=True)
        elif self.pool_mode == "avg" or num_prefix == 0:
            pooled = patch_tokens.float().mean(dim=1).to(feats.dtype)
        else:
            pooled = feats[:, 0, :]

        return pooled, patch_tokens

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Compute pooled image embeddings of shape ``[B, D]``."""
        pooled, _ = self.forward_features(pixel_values)
        return pooled


class _ViTBlock(nn.Module):
    """Minimal ViT encoder block using explicit Linear projections."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})."
            )
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.norm1 = nn.LayerNorm(embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform token sequence ``[B, N, D]`` -> ``[B, N, D]``."""
        bsz, seq_len, dim = x.shape
        residual = x
        h = self.norm1(x)

        q = self.q_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Compute attention probabilities in FP32 for numerical stability under AMP.
        scale = 1.0 / math.sqrt(self.head_dim)
        attn_logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        attn_probs = F.softmax(attn_logits, dim=-1).to(v.dtype)
        attn_out = torch.matmul(attn_probs, v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = residual + self.out_proj(attn_out)

        x = x + self.fc2(self.act(self.fc1(self.norm2(x))))
        return x


@register_component("vision_backbone", "TinySyntheticViT")
class TinySyntheticViT(BaseVisionBackbone):
    """Lightweight Vision Transformer for CPU unit tests and smoke pipelines."""

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 8,
        in_chans: int = 3,
        embed_dim: int = 64,
        depth: int = 2,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        if image_size < patch_size or image_size % patch_size != 0:
            raise ValueError(
                f"image_size ({image_size}) must be a positive multiple of patch_size ({patch_size})."
            )
        self.image_size = image_size
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size * self.grid_size

        self.patch_embed = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.num_patches, embed_dim))
        self.blocks = nn.ModuleList(
            [_ViTBlock(embed_dim=embed_dim, num_heads=num_heads) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def _interpolate_pos_embed(self, h_p: int, w_p: int) -> torch.Tensor:
        """Interpolate spatial positional embeddings when input resolution differs from default."""
        cls_pos = self.pos_embed[:, :1, :]
        if h_p == self.grid_size and w_p == self.grid_size:
            return self.pos_embed
        patch_pos = (
            self.pos_embed[:, 1:, :]
            .reshape(1, self.grid_size, self.grid_size, self.embed_dim)
            .permute(0, 3, 1, 2)
        )
        patch_pos = F.interpolate(
            patch_pos.float(),
            size=(h_p, w_p),
            mode="bicubic",
            align_corners=False,
        ).to(self.pos_embed.dtype)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, h_p * w_p, self.embed_dim)
        return torch.cat([cls_pos, patch_pos], dim=1)

    def forward_features(
        self,
        pixel_values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode images into CLS and patch token representations.

        Args:
            pixel_values: Input tensor of shape ``[B, C, H, W]``.

        Returns:
            Tuple ``(cls_token [B, D], patch_tokens [B, N_p, D])``.
        """
        bsz = pixel_values.shape[0]
        patches = self.patch_embed(pixel_values)
        h_p, w_p = patches.shape[2], patches.shape[3]
        patch_tokens = patches.flatten(2).transpose(1, 2)

        cls_tokens = self.cls_token.expand(bsz, -1, -1)
        x = torch.cat([cls_tokens, patch_tokens], dim=1)
        pos_embed = self._interpolate_pos_embed(h_p, w_p)
        x = x + pos_embed.to(dtype=x.dtype, device=x.device)

        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return x[:, 0, :], x[:, 1:, :]

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Extract CLS embeddings of shape ``[B, D]`` from ``[B, C, H, W]`` images."""
        cls_token, _ = self.forward_features(pixel_values)
        return cls_token


_DEFAULT_CLIP_PROMPT_TEMPLATES: tuple[str, ...] = (
    "a photo of a {}.",
    "a centered photo of a {}.",
    "a clear image of a {}.",
    "a close-up photo of a {}.",
)


@register_component("vision_backbone", "HFClipVisionBackbone")
class HFClipVisionBackbone(BaseVisionBackbone):
    """HuggingFace CLIP vision-language backbone supporting image and text zero-shot encoding."""

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch16",
        pretrained: bool = True,
        clip_model: nn.Module | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        super().__init__()
        self.model_name = model_name

        if clip_model is not None:
            self.clip_model: Any = clip_model
            self.tokenizer: Any = tokenizer
        else:
            try:
                from transformers import AutoTokenizer, CLIPConfig, CLIPModel
            except ImportError as exc:
                raise ImportError(
                    "transformers is required for HFClipVisionBackbone. "
                    "Install with `pip install transformers`."
                ) from exc

            if pretrained:
                self.clip_model = CLIPModel.from_pretrained(model_name)
            else:
                self.clip_model = CLIPModel(CLIPConfig())
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            self.tokenizer = (
                tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(model_name)
            )

        config = getattr(self.clip_model, "config", None)
        vision_cfg = getattr(config, "vision_config", None)

        embed_dim = getattr(config, "projection_dim", None)
        if embed_dim is None:
            visual_proj = getattr(self.clip_model, "visual_projection", None)
            embed_dim = getattr(visual_proj, "out_features", None)
        if embed_dim is None:
            embed_dim = getattr(vision_cfg, "hidden_size", None)
        if embed_dim is None:
            raise ValueError(f"Could not infer embedding dimension for CLIP model '{model_name}'.")
        self.embed_dim = int(embed_dim)

        raw_patch = getattr(vision_cfg, "patch_size", 16)
        self.patch_size = int(raw_patch[0] if isinstance(raw_patch, (tuple, list)) else raw_patch)
        self.in_chans = int(getattr(vision_cfg, "num_channels", 3))

        self.register_buffer(
            "clip_mean",
            torch.tensor((0.48145466, 0.4578275, 0.40821073), dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "clip_std",
            torch.tensor((0.26862954, 0.26130258, 0.27577711), dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    def _get_model_device(self) -> torch.device:
        """Resolve current device of model parameters or normalization buffers."""
        for param in self.parameters():
            return param.device
        return self.clip_mean.device

    def _normalize_pixels(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Normalize input images ``[B, C, H, W]`` in FP32 and cast back to input dtype."""
        if pixel_values.ndim != 4:
            raise ValueError(
                f"Expected 4D pixel_values [B, C, H, W], got shape {tuple(pixel_values.shape)}."
            )
        if pixel_values.shape[1] == 3:
            mean = self.clip_mean.to(device=pixel_values.device, dtype=torch.float32)
            std = self.clip_std.to(device=pixel_values.device, dtype=torch.float32)
            normed = (pixel_values.float() - mean) / std
            return normed.to(dtype=pixel_values.dtype)
        return pixel_values

    def forward_features(
        self,
        pixel_values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract projected CLIP pooled and patch embeddings.

        Args:
            pixel_values: Input images of shape ``[B, C, H, W]``.

        Returns:
            Tuple ``(pooled [B, D], patch_tokens [B, N_p, D])``.
        """
        normed = self._normalize_pixels(pixel_values)
        vision_outputs = self.clip_model.vision_model(pixel_values=normed)
        last_hidden = getattr(vision_outputs, "last_hidden_state", None)
        pooler_out = getattr(vision_outputs, "pooler_output", None)
        if pooler_out is None and last_hidden is not None:
            pooler_out = last_hidden[:, 0, :]
        if pooler_out is None:
            raise ValueError(
                "CLIP vision_model output must provide pooler_output or last_hidden_state."
            )

        visual_proj = getattr(self.clip_model, "visual_projection", None)
        pooled = visual_proj(pooler_out) if visual_proj is not None else pooler_out

        if last_hidden is None or last_hidden.ndim != 3:
            patch_tokens = pooled.unsqueeze(1)
        elif last_hidden.shape[1] <= 1:
            patch_tokens = visual_proj(last_hidden) if visual_proj is not None else last_hidden
        else:
            raw_patches = last_hidden[:, 1:, :]
            patch_tokens = visual_proj(raw_patches) if visual_proj is not None else raw_patches

        return pooled, patch_tokens

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Extract projected CLIP image embeddings of shape ``[B, D]``."""
        pooled, _ = self.forward_features(pixel_values)
        return pooled

    @torch.inference_mode()
    def encode_text(self, texts: Sequence[str], batch_size: int = 64) -> torch.Tensor:
        """Encode text strings into L2-normalized FP32 embeddings ``[N, D]``."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        device = self._get_model_device()
        if len(texts) == 0:
            return torch.empty((0, self.embed_dim), dtype=torch.float32, device=device)
        if self.tokenizer is None:
            raise RuntimeError(
                "Tokenizer is not initialized for HFClipVisionBackbone.encode_text."
            )

        chunks: list[torch.Tensor] = []
        for start in range(0, len(texts), batch_size):
            batch_texts = [str(t) for t in texts[start : start + batch_size]]
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            model_inputs = {
                k: v.to(device) for k, v in encoded.items() if isinstance(v, torch.Tensor)
            }
            if hasattr(self.clip_model, "get_text_features"):
                feats = self.clip_model.get_text_features(**model_inputs)
            else:
                text_out = self.clip_model.text_model(**model_inputs)
                pooled = getattr(text_out, "pooler_output", None)
                if pooled is None:
                    pooled = text_out.last_hidden_state[:, 0, :]
                text_proj = getattr(self.clip_model, "text_projection", None)
                feats = text_proj(pooled) if text_proj is not None else pooled

            if not isinstance(feats, torch.Tensor):
                feats = getattr(feats, "text_embeds", getattr(feats, "pooler_output", feats))
            chunks.append(l2_normalize_fp32(feats))

        return torch.cat(chunks, dim=0)

    @torch.inference_mode()
    def encode_class_prompts(
        self,
        classes: Sequence[str],
        templates: Sequence[str] | None = None,
    ) -> torch.Tensor:
        """Encode class names with prompt templates into L2-normalized FP32 ``[C, D]``."""
        device = self._get_model_device()
        if len(classes) == 0:
            return torch.empty((0, self.embed_dim), dtype=torch.float32, device=device)

        active_templates = _DEFAULT_CLIP_PROMPT_TEMPLATES if templates is None else tuple(templates)
        if len(active_templates) == 0:
            raise ValueError("templates must not be empty.")

        prompts: list[str] = []
        for cls_name in classes:
            clean_name = str(cls_name).replace("_", " ").strip()
            for tmpl in active_templates:
                prompts.append(tmpl.format(clean_name))

        prompt_embs = self.encode_text(prompts)
        grouped = prompt_embs.view(len(classes), len(active_templates), self.embed_dim)
        averaged = grouped.float().mean(dim=1)
        return l2_normalize_fp32(averaged)
