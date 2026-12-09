from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def _normalize_image_size(image_size: tuple[int, int] | int | None) -> tuple[int, int] | None:
    """Normalize optional image size into `(height, width)`."""
    if image_size is None:
        return None
    if isinstance(image_size, int):
        return (image_size, image_size)
    return (int(image_size[0]), int(image_size[1]))


def _extract_pixel_tensor(
    item: dict[str, Any] | torch.Tensor | Image.Image,
    target_size: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Extract or convert a sample item into a `[3, H, W]` float32 tensor."""
    if isinstance(item, dict):
        raw = item.get("pixel_values", item.get("image"))
    else:
        raw = item

    if isinstance(raw, Image.Image):
        rgb = raw.convert("RGB")
        if target_size is not None and rgb.size != (target_size[1], target_size[0]):
            rgb = rgb.resize((target_size[1], target_size[0]), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    if raw is None:
        raise KeyError("Batch item does not contain 'pixel_values' or 'image'.")

    tensor = torch.as_tensor(raw, dtype=torch.float32)
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0).repeat(3, 1, 1)
    elif tensor.ndim == 3 and tensor.shape[0] == 1:
        tensor = tensor.repeat(3, 1, 1)

    if target_size is not None and tensor.shape[-2:] != target_size:
        tensor = F.interpolate(
            tensor.unsqueeze(0), size=target_size, mode="bilinear", align_corners=False
        ).squeeze(0)
    return tensor.contiguous()


def _collate_targets_and_flags(
    batch: Sequence[dict[str, Any]],
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Collate `targets` and `is_labeled` fields when present in batch dicts."""
    if "targets" not in batch[0]:
        return None, None
    targets = torch.stack([torch.as_tensor(item["targets"]) for item in batch], dim=0)
    is_labeled = torch.tensor(
        [bool(item.get("is_labeled", False)) for item in batch],
        dtype=torch.bool,
    )
    return targets, is_labeled


def _simple_byte_tokenize(
    texts: Sequence[str],
    max_length: int,
    pad_token_id: int,
    vocab_size: int,
    reserved_offset: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministically tokenize raw strings into dynamically padded byte IDs.

    Guarantees output sequence length `T >= 1` even when all strings are empty.
    """
    usable_span = max(1, vocab_size - reserved_offset)
    encoded_list: list[list[int]] = []

    for text in texts:
        raw_bytes = (text or "").encode("utf-8", errors="replace")[:max_length]
        if not raw_bytes:
            encoded_list.append([])
        else:
            ids = [reserved_offset + (b % usable_span) for b in raw_bytes]
            encoded_list.append(ids)

    seq_len = max(1, max(len(seq) for seq in encoded_list))
    batch_size = len(encoded_list)

    input_ids = torch.full((batch_size, seq_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, seq_len), dtype=torch.long)

    for row_idx, seq in enumerate(encoded_list):
        if seq:
            length = len(seq)
            input_ids[row_idx, :length] = torch.tensor(seq, dtype=torch.long)
            attention_mask[row_idx, :length] = 1

    return input_ids, attention_mask


def _tokenize_batch(
    texts: Sequence[str],
    tokenizer: Callable[..., Any] | None,
    max_length: int,
    pad_token_id: int,
    vocab_size: int,
    word_segmenter: Callable[[str], str] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize texts with optional word segmentation and HF-compatible tokenizer or byte fallback."""
    processed_texts = (
        [word_segmenter(text or "") for text in texts]
        if word_segmenter is not None
        else list(texts)
    )
    if tokenizer is None:
        return _simple_byte_tokenize(
            processed_texts,
            max_length=max_length,
            pad_token_id=pad_token_id,
            vocab_size=vocab_size,
        )

    encoded = tokenizer(
        processed_texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = torch.as_tensor(encoded["input_ids"], dtype=torch.long)
    if "attention_mask" in encoded:
        attention_mask = torch.as_tensor(encoded["attention_mask"], dtype=torch.long)
    else:
        attention_mask = (input_ids != pad_token_id).to(dtype=torch.long)

    if input_ids.shape[1] == 0:
        batch_size = input_ids.shape[0]
        input_ids = torch.full((batch_size, 1), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, 1), dtype=torch.long)

    return input_ids, attention_mask


# Vision Collator


class VisionCollator:
    """Collate image samples into batched `[B, 3, H, W]` float32 tensors."""

    def __init__(self, image_size: tuple[int, int] | int | None = None) -> None:
        self.image_size = _normalize_image_size(image_size)

    def __call__(self, batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not batch:
            raise ValueError("Cannot collate an empty vision batch.")

        pixel_list = [_extract_pixel_tensor(item, self.image_size) for item in batch]
        pixel_values = torch.stack(pixel_list, dim=0).to(dtype=torch.float32)
        sample_ids = [
            str(item.get("sample_id", idx)) if isinstance(item, dict) else str(idx)
            for idx, item in enumerate(batch)
        ]

        output: dict[str, Any] = {
            "sample_ids": sample_ids,
            "pixel_values": pixel_values,
        }
        if isinstance(batch[0], dict):
            targets, is_labeled = _collate_targets_and_flags(batch)
            if targets is not None:
                output["targets"] = targets
                output["is_labeled"] = is_labeled
        return output


# Text Collator


class TextCollator:
    """Dynamic-padding collator for text classification batches."""

    def __init__(
        self,
        tokenizer: Callable[..., Any] | None = None,
        max_length: int = 256,
        pad_token_id: int = 0,
        vocab_size: int = 256,
        word_segmenter: Callable[[str], str] | None = None,
    ) -> None:
        if max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_token_id = (
            getattr(tokenizer, "pad_token_id", pad_token_id)
            if tokenizer is not None and getattr(tokenizer, "pad_token_id", None) is not None
            else pad_token_id
        )
        self.vocab_size = vocab_size
        self.word_segmenter = word_segmenter

    def __call__(self, batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not batch:
            raise ValueError("Cannot collate an empty text batch.")

        texts = [
            str(item.get("text", "") or "") if isinstance(item, dict) else str(item or "")
            for item in batch
        ]
        sample_ids = [
            str(item.get("sample_id", idx)) if isinstance(item, dict) else str(idx)
            for idx, item in enumerate(batch)
        ]

        input_ids, attention_mask = _tokenize_batch(
            texts,
            tokenizer=self.tokenizer,
            max_length=self.max_length,
            pad_token_id=self.pad_token_id,
            vocab_size=self.vocab_size,
            word_segmenter=self.word_segmenter,
        )

        output: dict[str, Any] = {
            "sample_ids": sample_ids,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if isinstance(batch[0], dict):
            targets, is_labeled = _collate_targets_and_flags(batch)
            if targets is not None:
                output["targets"] = targets
                output["is_labeled"] = is_labeled
        return output
