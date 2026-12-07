from __future__ import annotations

import torch
import torch.nn as nn


class PatchMaskGenerator(nn.Module):
    """Generates random patch-level masks with a linear curriculum ratio."""

    def __init__(
        self,
        patch_size: int = 16,
        mask_ratio_start: float = 0.4,
        mask_ratio_end: float = 0.75,
    ) -> None:
        super().__init__()
        if patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {patch_size}.")
        if not (0.0 <= mask_ratio_start <= 1.0) or not (0.0 <= mask_ratio_end <= 1.0):
            raise ValueError(
                "mask_ratio_start and mask_ratio_end must be within [0.0, 1.0]."
            )
        self.patch_size = patch_size
        self.mask_ratio_start = mask_ratio_start
        self.mask_ratio_end = mask_ratio_end

    def forward(
        self,
        batch_size: int,
        height: int,
        width: int,
        progress: float = 0.0,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Sample boolean patch masks per image.

        Args:
            batch_size: Batch dimension B (>= 1).
            height: Image height H, divisible by patch_size.
            width: Image width W, divisible by patch_size.
            progress: Training progress in [0.0, 1.0] for curriculum scheduling.
            device: Target device for the generated mask tensor.

        Returns:
            Boolean tensor of shape [B, H_p, W_p] with dtype torch.bool,
            where H_p = height // patch_size and W_p = width // patch_size.
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        if height <= 0 or width <= 0:
            raise ValueError(f"height and width must be positive, got {(height, width)}.")
        if height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(
                f"Image dimensions {(height, width)} must be divisible by patch_size={self.patch_size}."
            )

        h_p = height // self.patch_size
        w_p = width // self.patch_size
        num_patches = h_p * w_p

        clamped_progress = max(0.0, min(1.0, float(progress)))
        ratio = self.mask_ratio_start + clamped_progress * (
            self.mask_ratio_end - self.mask_ratio_start
        )
        # Keep at least 1 masked patch and at least 1 visible patch when N_p >= 2.
        k_mask = max(1, min(num_patches - 1, round(ratio * num_patches)))

        noise = torch.rand((batch_size, num_patches), device=device, dtype=torch.float32)
        topk_idx = torch.topk(noise, k=k_mask, dim=1, largest=False).indices
        mask_flat = torch.zeros((batch_size, num_patches), device=device, dtype=torch.bool)
        mask_flat.scatter_(1, topk_idx, True)
        return mask_flat.view(batch_size, h_p, w_p)


class SimMIMHead(nn.Module):
    """Lightweight pixel-reconstruction head for SimMIM masked image modeling."""

    def __init__(
        self,
        embed_dim: int,
        patch_size: int = 16,
        in_chans: int = 3,
    ) -> None:
        super().__init__()
        if embed_dim <= 0 or patch_size <= 0 or in_chans <= 0:
            raise ValueError("embed_dim, patch_size, and in_chans must be positive.")
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.in_chans = in_chans

        self.proj = nn.Conv2d(
            embed_dim,
            in_chans * patch_size * patch_size,
            kernel_size=1,
        )
        self.pixel_shuffle = nn.PixelShuffle(patch_size)
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize projection weights."""
        nn.init.xavier_uniform_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        patch_tokens: torch.Tensor,
        images: torch.Tensor,
        patch_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct masked pixels and compute masked FP32 L1 loss.

        Args:
            patch_tokens: Encoder tokens of shape [B, N_p, D] or [B, 1 + N_p, D]
                (any floating dtype).
            images: Input images of shape [B, C, H, W] (float32/fp16/bf16).
            patch_mask: Boolean patch mask of shape [B, H_p, W_p].

        Returns:
            Tuple (loss, pred_pixels):
                loss: Scalar tensor of dtype torch.float32.
                pred_pixels: Reconstructed pixels of shape [B, C, H, W] with
                    dtype matching patch_tokens.dtype.
        """
        if patch_tokens.ndim != 3:
            raise ValueError(
                f"patch_tokens must be 3D [B, N_tok, D], got shape {tuple(patch_tokens.shape)}."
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
        if patch_tokens.shape[1] == num_patches + 1:
            patch_tokens = patch_tokens[:, 1:, :]
        elif patch_tokens.shape[1] != num_patches:
            raise ValueError(
                f"Expected {num_patches} (or {num_patches + 1} with CLS) tokens, got {patch_tokens.shape[1]}."
            )
        if patch_tokens.shape[2] != self.embed_dim:
            raise ValueError(
                f"Expected embed_dim={self.embed_dim}, got {patch_tokens.shape[2]}."
            )

        # Reshape [B, N_p, D] -> [B, D, H_p, W_p] -> PixelShuffle [B, C, H, W].
        spatial_tokens = (
            patch_tokens.transpose(1, 2)
            .contiguous()
            .view(batch_size, self.embed_dim, h_p, w_p)
        )
        pred_pixels = self.pixel_shuffle(self.proj(spatial_tokens))

        # Upsample patch mask to pixel grid and compute masked L1 loss in FP32.
        mask_px = (
            patch_mask.to(dtype=torch.float32)
            .unsqueeze(1)
            .repeat_interleave(self.patch_size, dim=2)
            .repeat_interleave(self.patch_size, dim=3)
            .expand(batch_size, chans, height, width)
        )
        abs_diff = (pred_pixels.float() - images.float()).abs() * mask_px
        loss = abs_diff.sum() / mask_px.sum().clamp_min(1.0)
        return loss, pred_pixels
