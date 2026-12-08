"""Text backbone implementations for Sproutly."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from Sproutly.Core.registry import register_component


def _pool_text_tokens(
    token_embs: torch.Tensor,
    attention_mask: torch.Tensor,
    pooling: str,
) -> torch.Tensor:
    """Pool token embeddings ``[B, T, D]`` into sentence embeddings ``[B, D]`` in FP32."""
    if pooling == "cls":
        has_tokens = (attention_mask.sum(dim=1, keepdim=True) > 0).to(token_embs.dtype)
        return token_embs[:, 0, :] * has_tokens

    mask_fp32 = attention_mask.to(dtype=torch.float32).unsqueeze(-1)
    summed = (token_embs.float() * mask_fp32).sum(dim=1)
    denom = mask_fp32.sum(dim=1).clamp_min(1.0)
    return (summed / denom).to(token_embs.dtype)


def _build_safe_attention_mask(
    attention_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ensure every sequence has at least one unmasked position to avoid attention NaNs.

    Args:
        attention_mask: Binary or boolean mask of shape ``[B, T]``.

    Returns:
        Tuple ``(safe_mask_bool [B, T], row_has_token [B, 1])``.
    """
    mask_bool = attention_mask.bool()
    row_has_token = mask_bool.any(dim=1, keepdim=True)
    seq_len = attention_mask.shape[1]
    first_col = torch.arange(seq_len, device=attention_mask.device).unsqueeze(0) == 0
    safe_mask_bool = mask_bool | ((~row_has_token) & first_col)
    return safe_mask_bool, row_has_token


def _whitespace_segmenter(text: str) -> str:
    """Normalize whitespace safely when Vietnamese word segmenters are unavailable."""
    return " ".join((text or "").split())


def _underthesea_segmenter(text: str) -> str:
    """Segment Vietnamese words using underthesea in a top-level picklable function."""
    from underthesea import word_tokenize

    return word_tokenize(text or "", format="text")


def _resolve_word_segmenter(
    model_name: str,
    word_segmenter: Callable[[str], str] | None,
) -> Callable[[str], str] | None:
    """Resolve an explicit or model-appropriate word segmentation hook (e.g., PhoBERT)."""
    if word_segmenter is not None:
        return word_segmenter
    if "phobert" not in model_name.lower():
        return None

    try:
        from pyvi import ViTokenizer

        return ViTokenizer.tokenize
    except ImportError:
        pass

    try:
        from underthesea import word_tokenize  # noqa: F401

        return _underthesea_segmenter
    except ImportError:
        pass

    warnings.warn(
        f"PhoBERT model '{model_name}' expects Vietnamese word segmentation (pyvi or underthesea), "
        "neither of which is installed. Falling back to whitespace normalization.",
        UserWarning,
        stacklevel=3,
    )
    return _whitespace_segmenter


class BaseTextBackbone(nn.Module, ABC):
    """Abstract base class for token-based text encoders."""

    embed_dim: int
    supports_lora: bool

    def get_input_embedding_weight(self) -> torch.Tensor | None:
        """Return input embedding matrix ``[V, D]`` for weight tying, or None."""
        return None

    @abstractmethod
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode token batches into pooled text embeddings.

        Args:
            input_ids: Token indices of shape ``[B, T]`` (int64).
            attention_mask: Attention mask of shape ``[B, T]`` (int64 or bool).

        Returns:
            Pooled embeddings of shape ``[B, D]``.
        """

    @abstractmethod
    def forward_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode token batches into contextual token representations.

        Args:
            input_ids: Token indices of shape ``[B, T]`` (int64).
            attention_mask: Attention mask of shape ``[B, T]`` (int64 or bool).

        Returns:
            Token hidden states of shape ``[B, T, D]``.
        """


@register_component("text_backbone", "HFTextBackbone")
class HFTextBackbone(BaseTextBackbone):
    """HuggingFace Transformer wrapper with FP32 pooling, tokenizer, and word-segmenter hooks."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        pooling: str = "mean",
        normalize: bool = True,
        max_length: int = 256,
        load_tokenizer: bool = True,
        word_segmenter: Callable[[str], str] | None = None,
        trust_remote_code: bool = False,
    ) -> None:
        super().__init__()
        if pooling not in {"mean", "cls"}:
            raise ValueError(f"Unsupported pooling '{pooling}'. Expected 'mean' or 'cls'.")
        try:
            from transformers import AutoModel
        except ImportError as exc:
            raise ImportError(
                "transformers is required for HFTextBackbone. Install with `pip install transformers`."
            ) from exc

        self.model_name = model_name
        self.pooling = pooling
        self.normalize = bool(normalize)
        self.max_length = max_length
        self.model: Any = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
        )
        self.tokenizer: Any = None
        if load_tokenizer:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=trust_remote_code,
            )
        self.word_segmenter = _resolve_word_segmenter(model_name, word_segmenter)
        self.embed_dim = int(self.model.config.hidden_size)
        self.vocab_size = int(getattr(self.model.config, "vocab_size", 30522))
        self.supports_lora = True

    def get_input_embedding_weight(self) -> torch.Tensor | None:
        """Return input word embedding weight ``[V, D]`` for tied MLM heads if available."""
        get_emb = getattr(self.model, "get_input_embeddings", None)
        if callable(get_emb):
            emb = get_emb()
            weight = getattr(emb, "weight", None)
            if isinstance(weight, torch.Tensor):
                return weight
        embeddings = getattr(self.model, "embeddings", None)
        word_emb = getattr(embeddings, "word_embeddings", None)
        weight = getattr(word_emb, "weight", None)
        if isinstance(weight, torch.Tensor):
            return weight
        return None

    def forward_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Extract last hidden states ``[B, T, D]`` safely even for all-zero masks."""
        safe_mask_bool, row_has_token = _build_safe_attention_mask(attention_mask)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=safe_mask_bool.to(dtype=attention_mask.dtype),
        )
        hidden = outputs.last_hidden_state
        return hidden * row_has_token.unsqueeze(-1).to(hidden.dtype)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute pooled sentence embeddings ``[B, D]`` in FP32 (optionally L2-normalized)."""
        token_embs = self.forward_tokens(input_ids, attention_mask)
        pooled = _pool_text_tokens(token_embs, attention_mask, self.pooling)
        if self.normalize:
            pooled = F.normalize(pooled.float(), p=2, dim=-1).to(pooled.dtype)
        return pooled


@register_component("text_backbone", "TfidfSvdTextBackbone")
class TfidfSvdTextBackbone(nn.Module):
    """Lightweight TF-IDF + TruncatedSVD CPU baseline text encoder."""

    def __init__(self, max_features: int = 5000, n_components: int = 128) -> None:
        super().__init__()
        self.max_features = max_features
        self.n_components = n_components
        self.embed_dim = n_components
        self.supports_lora = False
        self._vectorizer: Any = None
        self._svd: Any = None
        self._is_fitted = False

    def fit(self, texts: list[str]) -> "TfidfSvdTextBackbone":
        """Fit TF-IDF vectorizer and TruncatedSVD projection on input texts."""
        if not texts:
            raise ValueError("Cannot fit TfidfSvdTextBackbone on an empty text list.")
        try:
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer
        except ImportError as exc:
            raise ImportError(
                "scikit-learn is required for TfidfSvdTextBackbone. "
                "Install with `pip install scikit-learn`."
            ) from exc

        self._vectorizer = TfidfVectorizer(max_features=self.max_features)
        tfidf_mat = self._vectorizer.fit_transform(texts)
        n_samples, n_features = tfidf_mat.shape

        if n_features > 1 and n_samples > 1:
            n_comp = min(self.n_components, n_features - 1, n_samples)
            self._svd = TruncatedSVD(n_components=max(1, n_comp), random_state=42)
            self._svd.fit(tfidf_mat)
            self.embed_dim = int(self._svd.n_components)
        else:
            self._svd = None
            self.embed_dim = int(max(1, min(self.n_components, n_features)))

        self._is_fitted = True
        return self

    def encode(self, texts: list[str]) -> torch.Tensor:
        """Encode texts into dense FP32 embeddings of shape ``[N, D]``."""
        if not self._is_fitted or self._vectorizer is None:
            raise RuntimeError("TfidfSvdTextBackbone must be fitted with `fit()` before `encode()`.")
        if not texts:
            return torch.empty((0, self.embed_dim), dtype=torch.float32)

        tfidf_mat = self._vectorizer.transform(texts)
        if self._svd is not None:
            projected = self._svd.transform(tfidf_mat)
            return torch.as_tensor(projected, dtype=torch.float32)

        dense = tfidf_mat.toarray()[:, : self.embed_dim]
        return torch.as_tensor(dense, dtype=torch.float32)

    def forward(self, texts: list[str]) -> torch.Tensor:
        """Alias to :meth:`encode` returning ``[N, D]`` float32 tensor."""
        return self.encode(texts)


@register_component("text_backbone", "TinySyntheticTextEncoder")
class TinySyntheticTextEncoder(BaseTextBackbone):
    """Lightweight Transformer text encoder for CPU unit tests and smoke runs."""

    def __init__(
        self,
        vocab_size: int = 256,
        embed_dim: int = 64,
        depth: int = 2,
        num_heads: int = 4,
        max_length: int = 64,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})."
            )
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.max_length = max_length
        self.pooling = "mean"
        self.supports_lora = True

        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_length, embed_dim)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=embed_dim,
                    nhead=num_heads,
                    dim_feedforward=embed_dim * 4,
                    dropout=0.1,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self._init_weights()

    def get_input_embedding_weight(self) -> torch.Tensor | None:
        """Return token embedding weight ``[V, D]`` for tied MLM heads."""
        return self.token_emb.weight

    def _init_weights(self) -> None:
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode token IDs ``[B, T]`` into contextual token embeddings ``[B, T, D]``."""
        seq_len = input_ids.shape[1]
        safe_ids = input_ids.clamp(min=0, max=self.vocab_size - 1)
        positions = torch.arange(seq_len, device=input_ids.device).clamp_max(self.max_length - 1)
        x = self.token_emb(safe_ids) + self.pos_emb(positions).unsqueeze(0)

        safe_mask_bool, row_has_token = _build_safe_attention_mask(attention_mask)
        src_key_padding_mask = ~safe_mask_bool

        for layer in self.layers:
            x = layer(x, src_key_padding_mask=src_key_padding_mask)

        x = self.norm(x)
        return x * row_has_token.unsqueeze(-1).to(x.dtype)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute FP32 mean-pooled embeddings ``[B, D]``."""
        token_embs = self.forward_tokens(input_ids, attention_mask)
        return _pool_text_tokens(token_embs, attention_mask, self.pooling)
