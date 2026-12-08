from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MAELightDecoder(nn.Module):
    """Lightweight Transformer decoder for Masked Autoencoder (MAE) patch reconstruction."""

    def __init__(
        self,
        encoder_dim: int,
        decoder_dim: int = 192,
        depth: int = 2,
        num_heads: int = 3,
        patch_size: int = 16,
        in_chans: int = 3,
        max_patches: int = 1024,
        allow_dynamic_pos_embed: bool = True,
    ) -> None:
        super().__init__()
        if (
            encoder_dim <= 0
            or decoder_dim <= 0
            or depth <= 0
            or num_heads <= 0
            or patch_size <= 0
            or in_chans <= 0
            or max_patches <= 0
        ):
            raise ValueError("All MAELightDecoder dimension arguments must be positive.")
        if decoder_dim % num_heads != 0:
            raise ValueError(
                f"decoder_dim ({decoder_dim}) must be divisible by num_heads ({num_heads})."
            )

        self.encoder_dim = encoder_dim
        self.decoder_dim = decoder_dim
        self.depth = depth
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.max_patches = max_patches
        self.allow_dynamic_pos_embed = allow_dynamic_pos_embed

        self.enc_to_dec = nn.Linear(encoder_dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, max_patches, decoder_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=decoder_dim,
            nhead=num_heads,
            dim_feedforward=decoder_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            encoder_layer,
            num_layers=depth,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(decoder_dim)
        self.pred_head = nn.Linear(decoder_dim, in_chans * patch_size * patch_size)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize decoder parameters."""
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def _patchify(self, images: torch.Tensor) -> torch.Tensor:
        """Convert images [B, C, H, W] into flattened patches [B, N_p, C * P^2]."""
        batch_size, chans, height, width = images.shape
        p = self.patch_size
        h_p = height // p
        w_p = width // p
        x = images.view(batch_size, chans, h_p, p, w_p, p)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        return x.view(batch_size, h_p * w_p, chans * p * p)

    def _get_pos_embed(
        self,
        h_p: int,
        w_p: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return positional embeddings of shape [1, h_p * w_p, decoder_dim]."""
        num_patches = h_p * w_p
        if num_patches <= self.max_patches:
            return self.pos_embed[:, :num_patches, :].to(dtype=dtype)

        if not self.allow_dynamic_pos_embed:
            raise ValueError(
                f"Number of patches ({num_patches}) exceeds max_patches={self.max_patches}."
            )

        # Interpolate 2D positional grid in FP32 when N_p exceeds max_patches.
        base_side = math.isqrt(self.max_patches)
        if base_side >= 2:
            pos_2d = (
                self.pos_embed[:, : base_side * base_side, :]
                .float()
                .transpose(1, 2)
                .reshape(1, self.decoder_dim, base_side, base_side)
            )
            interp = F.interpolate(pos_2d, size=(h_p, w_p), mode="bilinear", align_corners=False)
            return interp.flatten(2).transpose(1, 2).to(dtype=dtype)

        if self.max_patches >= 2:
            pos_1d = self.pos_embed.float().transpose(1, 2)
            interp = F.interpolate(pos_1d, size=num_patches, mode="linear", align_corners=False)
            return interp.transpose(1, 2).to(dtype=dtype)

        # Fallback for max_patches == 1: sinusoidal offset plus learnable base token.
        half_dim = (self.decoder_dim + 1) // 2
        positions = torch.arange(
            num_patches, device=self.pos_embed.device, dtype=torch.float32
        ).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(half_dim, device=self.pos_embed.device, dtype=torch.float32)
            * (-math.log(10000.0) / max(1, half_dim))
        )
        angles = positions * div_term.unsqueeze(0)
        sin_pe = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)[
            :, : self.decoder_dim
        ].unsqueeze(0)
        return (self.pos_embed.float().expand(1, num_patches, -1) + sin_pe).to(dtype=dtype)

    def forward(
        self,
        patch_tokens: torch.Tensor,
        images: torch.Tensor,
        patch_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode masked tokens and compute normalized patch MSE loss in FP32.

        Args:
            patch_tokens: Encoder tokens of shape [B, N_p, D_enc] or
                [B, 1 + N_p, D_enc] (any floating dtype).
            images: Input images of shape [B, C, H, W] (float32/fp16/bf16).
            patch_mask: Boolean mask of shape [B, H_p, W_p], True for masked patches.

        Returns:
            Tuple (loss, pred_patches):
                loss: Scalar tensor of dtype torch.float32.
                pred_patches: Predicted patch vectors of shape [B, N_p, C * P^2]
                    with dtype matching patch_tokens.dtype.
        """
        if patch_tokens.ndim != 3:
            raise ValueError(
                f"patch_tokens must be 3D [B, N_tok, D_enc], got shape {tuple(patch_tokens.shape)}."
            )
        if images.ndim != 4:
            raise ValueError(
                f"images must be 4D [B, C, H, W], got shape {tuple(images.shape)}."
            )
        if patch_mask.ndim != 3:
            raise ValueError(
                f"patch_mask must be 3D [B, H_p, W_p], got shape {tuple(patch_mask.shape)}."
            )

        batch_size, chans, height, width = images.shape
        mask_b, h_p, w_p = patch_mask.shape
        if mask_b != batch_size:
            raise ValueError(
                f"Batch mismatch between images ({batch_size}) and patch_mask ({mask_b})."
            )
        if chans != self.in_chans:
            raise ValueError(
                f"Expected {self.in_chans} channels in images, got {chans}."
            )
        if h_p * self.patch_size != height or w_p * self.patch_size != width:
            raise ValueError(
                f"patch_mask {(h_p, w_p)} with patch_size={self.patch_size} does not match image {(height, width)}."
            )

        num_patches = h_p * w_p
        pos_embed = self._get_pos_embed(h_p, w_p, dtype=patch_tokens.dtype)

        if patch_tokens.shape[1] == num_patches + 1:
            patch_tokens = patch_tokens[:, 1:, :]
        elif patch_tokens.shape[1] != num_patches:
            raise ValueError(
                f"Expected {num_patches} (or {num_patches + 1} with CLS) tokens, got {patch_tokens.shape[1]}."
            )
        if patch_tokens.shape[2] != self.encoder_dim:
            raise ValueError(
                f"Expected encoder_dim={self.encoder_dim}, got {patch_tokens.shape[2]}."
            )

        # Project encoder tokens and insert learnable mask_token at masked positions.
        dec_tokens = self.enc_to_dec(patch_tokens)
        mask_flat = patch_mask.reshape(batch_size, num_patches, 1).to(dtype=torch.bool)
        mask_tokens = self.mask_token.to(dtype=dec_tokens.dtype).expand(
            batch_size, num_patches, -1
        )
        dec_tokens = torch.where(mask_flat, mask_tokens, dec_tokens)
        dec_tokens = dec_tokens + pos_embed.to(dtype=dec_tokens.dtype)

        dec_tokens = self.blocks(dec_tokens)
        dec_tokens = self.norm(dec_tokens)
        pred_patches = self.pred_head(dec_tokens)

        # Compute per-patch normalized MSE loss in FP32 over masked patches only.
        target = self._patchify(images).float()
        mean = target.mean(dim=-1, keepdim=True)
        var = target.var(dim=-1, unbiased=False, keepdim=True)
        target_norm = (target - mean) / (var + 1e-6).sqrt()

        loss_per_patch = ((pred_patches.float() - target_norm) ** 2).mean(dim=-1)
        mask_f = patch_mask.reshape(batch_size, num_patches).to(dtype=torch.float32)
        loss = (loss_per_patch * mask_f).sum() / mask_f.sum().clamp_min(1.0)
        return loss, pred_patches
