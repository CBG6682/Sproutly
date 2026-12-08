from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sinusoidal_position_encoding(
    seq_len: int,
    hidden_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Create sinusoidal positional encoding of shape [1, T, D]."""
    half_dim = (hidden_dim + 1) // 2
    positions = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(half_dim, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / max(1, half_dim))
    )
    angles = positions * div_term.unsqueeze(0)
    pe = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)[:, :hidden_dim]
    return pe.unsqueeze(0).to(dtype=dtype)


class MLMHead(nn.Module):
    """Masked Language Modeling prediction head with FP32 cross-entropy loss."""

    def __init__(
        self,
        hidden_dim: int,
        vocab_size: int,
        tied_weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0 or vocab_size <= 0:
            raise ValueError("hidden_dim and vocab_size must be positive.")
        if tied_weight is not None and (
            tied_weight.ndim != 2 or tuple(tied_weight.shape) != (vocab_size, hidden_dim)
        ):
            raise ValueError(
                f"tied_weight must have shape ({vocab_size}, {hidden_dim}), got {tuple(tied_weight.shape)}."
            )

        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size

        self.dense = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(hidden_dim)

        if tied_weight is None:
            self.decoder: nn.Linear | None = nn.Linear(hidden_dim, vocab_size)
            self.bias: nn.Parameter | None = None
            self.register_buffer("tied_weight", None, persistent=False)
        else:
            self.decoder = None
            self.bias = nn.Parameter(torch.zeros(vocab_size))
            if isinstance(tied_weight, nn.Parameter):
                self.tied_weight = tied_weight
            else:
                self.register_buffer("tied_weight", tied_weight, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize projection and decoder weights."""
        nn.init.xavier_uniform_(self.dense.weight)
        if self.dense.bias is not None:
            nn.init.zeros_(self.dense.bias)
        if self.decoder is not None:
            nn.init.xavier_uniform_(self.decoder.weight)
            if self.decoder.bias is not None:
                nn.init.zeros_(self.decoder.bias)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
        nn.init.ones_(self.norm.weight)
        nn.init.zeros_(self.norm.bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked LM cross-entropy loss in FP32.

        Args:
            hidden_states: Token representations of shape [B, T, D].
            labels: Target token IDs of shape [B, T] (torch.int64), with -100
                marking unmasked/ignored positions.

        Returns:
            Scalar loss tensor of dtype torch.float32. Returns 0.0 if all labels are -100.
        """
        if hidden_states.ndim != 3:
            raise ValueError(
                f"hidden_states must be 3D [B, T, D], got shape {tuple(hidden_states.shape)}."
            )
        if labels.ndim != 2:
            raise ValueError(
                f"labels must be 2D [B, T], got shape {tuple(labels.shape)}."
            )
        if hidden_states.shape[:2] != labels.shape:
            raise ValueError(
                f"Shape mismatch between hidden_states {tuple(hidden_states.shape[:2])} and labels {tuple(labels.shape)}."
            )
        if hidden_states.shape[2] != self.hidden_dim:
            raise ValueError(
                f"Expected hidden_dim={self.hidden_dim}, got {hidden_states.shape[2]}."
            )

        projected = self.norm(self.act(self.dense(hidden_states)))
        if self.decoder is not None:
            logits = self.decoder(projected)
        else:
            assert self.tied_weight is not None
            weight = self.tied_weight.to(device=projected.device, dtype=projected.dtype)
            bias = (
                self.bias.to(device=projected.device, dtype=projected.dtype)
                if self.bias is not None
                else None
            )
            logits = F.linear(projected, weight, bias)
        flat_labels = labels.reshape(-1).to(dtype=torch.long)
        valid_mask = flat_labels != -100
        safe_labels = torch.where(valid_mask, flat_labels, torch.zeros_like(flat_labels))

        per_token_loss = F.cross_entropy(
            logits.float().reshape(-1, self.vocab_size),
            safe_labels,
            reduction="none",
        )
        valid_f = valid_mask.to(dtype=torch.float32)
        return (per_token_loss * valid_f).sum() / valid_f.sum().clamp_min(1.0)


class SimCSELoss(nn.Module):
    """Unsupervised SimCSE bidirectional InfoNCE contrastive loss in FP32."""

    def __init__(self, temperature: float = 0.05) -> None:
        super().__init__()
        if temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {temperature}.")
        self.temperature = temperature

    def forward(
        self,
        emb_view1: torch.Tensor,
        emb_view2: torch.Tensor,
    ) -> torch.Tensor:
        """Compute bidirectional cosine InfoNCE loss between two dropout views.

        Args:
            emb_view1: First view embeddings of shape [B, D].
            emb_view2: Second view embeddings of shape [B, D].

        Returns:
            Scalar loss tensor of dtype torch.float32. Returns 0.0 when B <= 1.
        """
        if emb_view1.ndim != 2 or emb_view2.ndim != 2:
            raise ValueError(
                f"emb_view1 and emb_view2 must be 2D [B, D], got {tuple(emb_view1.shape)} and {tuple(emb_view2.shape)}."
            )
        if emb_view1.shape != emb_view2.shape:
            raise ValueError(
                f"Shape mismatch between emb_view1 {tuple(emb_view1.shape)} and emb_view2 {tuple(emb_view2.shape)}."
            )

        batch_size = emb_view1.shape[0]
        if batch_size <= 1:
            return (emb_view1.float().sum() + emb_view2.float().sum()) * 0.0

        z1 = F.normalize(emb_view1.float(), p=2, dim=-1, eps=1e-8)
        z2 = F.normalize(emb_view2.float(), p=2, dim=-1, eps=1e-8)

        sim_matrix = (z1 @ z2.transpose(0, 1)) / self.temperature
        targets = torch.arange(batch_size, device=emb_view1.device, dtype=torch.long)
        loss_12 = F.cross_entropy(sim_matrix, targets)
        loss_21 = F.cross_entropy(sim_matrix.transpose(0, 1), targets)
        return 0.5 * (loss_12 + loss_21)


class TSDAELoss(nn.Module):
    """TSDAE bottleneck denoising autoencoder reconstruction loss in FP32."""

    def __init__(self, hidden_dim: int, vocab_size: int, memory_tokens: int = 4) -> None:
        super().__init__()
        if hidden_dim <= 0 or vocab_size <= 0 or memory_tokens <= 0:
            raise ValueError("hidden_dim, vocab_size, and memory_tokens must be positive.")
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.memory_tokens = memory_tokens

        num_heads = max(1, math.gcd(hidden_dim, 4))
        self.ctx_proj = nn.Linear(hidden_dim, hidden_dim * memory_tokens)
        self.memory_pos = nn.Parameter(torch.zeros(1, memory_tokens, hidden_dim))
        self.pos_proj = nn.Linear(hidden_dim, hidden_dim)
        self.decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size)
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize decoder and language modeling head weights."""
        nn.init.trunc_normal_(self.memory_pos, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        pooled_noisy: torch.Tensor,
        target_ids: torch.Tensor,
        target_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Reconstruct clean target tokens from noisy pooled sentence embedding.

        Args:
            pooled_noisy: Sentence embeddings from corrupted input of shape [B, D].
            target_ids: Clean target token IDs of shape [B, T] (torch.int64).
            target_mask: Active token mask of shape [B, T] (bool or 0/1 numeric).

        Returns:
            Scalar cross-entropy loss tensor of dtype torch.float32.
        """
        if pooled_noisy.ndim != 2:
            raise ValueError(
                f"pooled_noisy must be 2D [B, D], got shape {tuple(pooled_noisy.shape)}."
            )
        if target_ids.ndim != 2 or target_mask.ndim != 2:
            raise ValueError(
                f"target_ids and target_mask must be 2D [B, T], got {tuple(target_ids.shape)} and {tuple(target_mask.shape)}."
            )
        if target_ids.shape != target_mask.shape:
            raise ValueError(
                f"Shape mismatch between target_ids {tuple(target_ids.shape)} and target_mask {tuple(target_mask.shape)}."
            )
        if pooled_noisy.shape[0] != target_ids.shape[0]:
            raise ValueError(
                f"Batch mismatch between pooled_noisy ({pooled_noisy.shape[0]}) and target_ids ({target_ids.shape[0]})."
            )
        if pooled_noisy.shape[1] != self.hidden_dim:
            raise ValueError(
                f"Expected hidden_dim={self.hidden_dim}, got {pooled_noisy.shape[1]}."
            )

        batch_size, seq_len = target_ids.shape
        # Project pooled embedding into K memory tokens [B, K, D] so cross-attention is non-degenerate.
        memory = self.ctx_proj(pooled_noisy).view(batch_size, self.memory_tokens, self.hidden_dim)
        memory = memory + self.memory_pos.to(dtype=memory.dtype)
        pos = _sinusoidal_position_encoding(
            seq_len=seq_len,
            hidden_dim=self.hidden_dim,
            device=pooled_noisy.device,
            dtype=pooled_noisy.dtype,
        )
        queries = self.pos_proj(pos).expand(batch_size, seq_len, self.hidden_dim)

        decoded = self.decoder_layer(tgt=queries, memory=memory)
        logits = self.lm_head(self.norm(decoded))

        mask_flat = target_mask.reshape(-1).to(dtype=torch.bool)
        flat_targets = target_ids.reshape(-1).to(dtype=torch.long)
        safe_targets = torch.where(mask_flat, flat_targets, torch.zeros_like(flat_targets))

        per_token_loss = F.cross_entropy(
            logits.float().reshape(-1, self.vocab_size),
            safe_targets,
            reduction="none",
        )
        mask_f = mask_flat.to(dtype=torch.float32)
        return (per_token_loss * mask_f).sum() / mask_f.sum().clamp_min(1.0)
