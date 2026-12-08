from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import get_worker_info


class _WorkerSeededCollator:
    """Provide picklable, lazy per-worker torch.Generator management."""

    def _init_worker_seed(self, seed: int | None) -> None:
        self._seed: int | None = int(seed) if seed is not None else None
        self._worker_generators: dict[tuple[int, int], torch.Generator] = {}

    def _get_worker_generator(self) -> torch.Generator | None:
        if self._seed is None:
            return None
        worker_info = get_worker_info()
        worker_id = 0 if worker_info is None else int(worker_info.id)
        key = (os.getpid(), worker_id)
        generator = self._worker_generators.get(key)
        if generator is None:
            generator = torch.Generator()
            generator.manual_seed(self._seed + worker_id)
            self._worker_generators[key] = generator
        return generator

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_worker_generators"] = {}
        return state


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


# Vision & SimMIM Collators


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


class SimMIMCollator(_WorkerSeededCollator):
    """Collate image batches and generate `[B, H_p, W_p]` boolean patch masks."""

    def __init__(
        self,
        patch_size: int = 16,
        mask_ratio: float = 0.6,
        image_size: tuple[int, int] | int | None = None,
        seed: int | None = None,
    ) -> None:
        if patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {patch_size}")
        self.patch_size = patch_size
        self.mask_ratio = float(min(1.0, max(0.0, mask_ratio)))
        self.image_size = _normalize_image_size(image_size)
        self._init_worker_seed(seed)

    def __call__(self, batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not batch:
            raise ValueError("Cannot collate an empty SimMIM batch.")

        pixel_list = [_extract_pixel_tensor(item, self.image_size) for item in batch]
        pixel_values = torch.stack(pixel_list, dim=0).to(dtype=torch.float32)
        batch_size, _, height, width = pixel_values.shape

        if height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(
                f"Image spatial size ({height}, {width}) must be divisible by patch_size={self.patch_size}."
            )

        h_patches = height // self.patch_size
        w_patches = width // self.patch_size
        num_patches = h_patches * w_patches

        if num_patches == 1:
            patch_mask = torch.ones((batch_size, 1, 1), dtype=torch.bool)
        else:
            generator = self._get_worker_generator()
            k_mask = max(1, min(num_patches - 1, round(self.mask_ratio * num_patches)))
            noise = torch.rand((batch_size, num_patches), generator=generator)
            topk_indices = torch.topk(noise, k=k_mask, dim=1).indices
            flat_mask = torch.zeros((batch_size, num_patches), dtype=torch.bool)
            flat_mask.scatter_(1, topk_indices, True)
            patch_mask = flat_mask.view(batch_size, h_patches, w_patches)

        sample_ids = [
            str(item.get("sample_id", idx)) if isinstance(item, dict) else str(idx)
            for idx, item in enumerate(batch)
        ]
        output: dict[str, Any] = {
            "sample_ids": sample_ids,
            "pixel_values": pixel_values,
            "patch_mask": patch_mask,
        }
        if isinstance(batch[0], dict):
            targets, is_labeled = _collate_targets_and_flags(batch)
            if targets is not None:
                output["targets"] = targets
                output["is_labeled"] = is_labeled
        return output


# Text & MLM Collators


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


class MLMCollator(_WorkerSeededCollator):
    """Dynamic-padding collator applying BERT-style 15% MLM masking with `-100` labels."""

    def __init__(
        self,
        tokenizer: Callable[..., Any] | None = None,
        max_length: int = 256,
        pad_token_id: int = 0,
        mask_token_id: int = 4,
        vocab_size: int = 256,
        mlm_probability: float = 0.15,
        special_token_ids: Sequence[int] | None = None,
        seed: int | None = None,
        word_segmenter: Callable[[str], str] | None = None,
    ) -> None:
        if max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")
        if not 0.0 <= mlm_probability <= 1.0:
            raise ValueError(f"mlm_probability must be in [0, 1], got {mlm_probability}")

        self.tokenizer = tokenizer
        self.max_length = max_length
        self.word_segmenter = word_segmenter
        self.pad_token_id = (
            getattr(tokenizer, "pad_token_id", pad_token_id)
            if tokenizer is not None and getattr(tokenizer, "pad_token_id", None) is not None
            else pad_token_id
        )
        self.mask_token_id = (
            getattr(tokenizer, "mask_token_id", mask_token_id)
            if tokenizer is not None and getattr(tokenizer, "mask_token_id", None) is not None
            else mask_token_id
        )
        self.vocab_size = (
            len(tokenizer)
            if tokenizer is not None and hasattr(tokenizer, "__len__")
            else vocab_size
        )
        self.mlm_probability = mlm_probability

        inferred_specials: set[int] = {self.pad_token_id, self.mask_token_id}
        if tokenizer is not None and hasattr(tokenizer, "all_special_ids"):
            inferred_specials.update(int(tid) for tid in tokenizer.all_special_ids)
        if special_token_ids is not None:
            inferred_specials.update(int(tid) for tid in special_token_ids)
        self.special_token_ids = frozenset(inferred_specials)

        self._init_worker_seed(seed)

    def __call__(self, batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not batch:
            raise ValueError("Cannot collate an empty MLM batch.")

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

        labels = torch.full_like(input_ids, fill_value=-100)
        masked_input_ids = input_ids.clone()

        eligible = attention_mask.bool()
        for special_id in self.special_token_ids:
            eligible = eligible & (input_ids != special_id)

        prob_matrix = torch.full(
            input_ids.shape,
            fill_value=self.mlm_probability,
            dtype=torch.float32,
        )
        prob_matrix.masked_fill_(~eligible, 0.0)
        generator = self._get_worker_generator()
        masked_positions = torch.bernoulli(prob_matrix, generator=generator).bool()

        labels[masked_positions] = input_ids[masked_positions]

        # Standard MLM 80/10/10 corruption: 80% [MASK], 10% random token, 10% original.
        if masked_positions.any():
            rand_draw = torch.rand(input_ids.shape, generator=generator)
            replace_mask = masked_positions & (rand_draw < 0.8)
            masked_input_ids[replace_mask] = self.mask_token_id

            random_mask = masked_positions & (rand_draw >= 0.8) & (rand_draw < 0.9)
            if random_mask.any():
                low = 1 if self.pad_token_id == 0 and self.vocab_size > 1 else 0
                random_tokens = torch.randint(
                    low=low,
                    high=max(low + 1, self.vocab_size),
                    size=input_ids.shape,
                    generator=generator,
                    dtype=torch.long,
                )
                masked_input_ids[random_mask] = random_tokens[random_mask]

        return {
            "sample_ids": sample_ids,
            "input_ids": masked_input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


class TSDAECollator(_WorkerSeededCollator):
    """Dynamic-padding collator creating clean and token-deleted noisy pairs for TSDAE."""

    def __init__(
        self,
        tokenizer: Any = None,
        max_length: int = 256,
        delete_prob: float = 0.6,
        pad_token_id: int = 0,
        word_segmenter: Callable[[str], str] | None = None,
        vocab_size: int = 256,
        special_token_ids: Sequence[int] | None = None,
        seed: int | None = None,
    ) -> None:
        if max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")
        if not 0.0 <= delete_prob <= 1.0:
            raise ValueError(f"delete_prob must be in [0, 1], got {delete_prob}")

        self.tokenizer = tokenizer
        self.max_length = max_length
        self.delete_prob = float(delete_prob)
        self.word_segmenter = word_segmenter
        self.pad_token_id = (
            getattr(tokenizer, "pad_token_id", pad_token_id)
            if tokenizer is not None and getattr(tokenizer, "pad_token_id", None) is not None
            else pad_token_id
        )
        self.vocab_size = (
            len(tokenizer)
            if tokenizer is not None and hasattr(tokenizer, "__len__")
            else vocab_size
        )

        inferred_specials: set[int] = {self.pad_token_id}
        if tokenizer is not None:
            if hasattr(tokenizer, "all_special_ids"):
                inferred_specials.update(int(tid) for tid in tokenizer.all_special_ids)
            for attr in (
                "cls_token_id",
                "sep_token_id",
                "bos_token_id",
                "eos_token_id",
                "mask_token_id",
                "unk_token_id",
            ):
                val = getattr(tokenizer, attr, None)
                if val is not None:
                    inferred_specials.add(int(val))
        if special_token_ids is not None:
            inferred_specials.update(int(tid) for tid in special_token_ids)
        self.special_token_ids = frozenset(inferred_specials)

        self._init_worker_seed(seed)

    def __call__(self, batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """Tokenize clean inputs and randomly delete content tokens for noisy views.

        Returns:
            Dictionary containing:
            - ``input_ids``: ``[B, T_clean]`` (int64)
            - ``attention_mask``: ``[B, T_clean]`` (int64)
            - ``noisy_input_ids``: ``[B, T_noisy]`` (int64)
            - ``noisy_attention_mask``: ``[B, T_noisy]`` (int64)
            - ``sample_ids``: list of sample IDs
            - ``labels``: ``[B, T_clean]`` (int64, ``-100`` at padding)
        """
        if not batch:
            raise ValueError("Cannot collate an empty TSDAE batch.")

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

        batch_size = input_ids.shape[0]
        keep_prob = 1.0 - self.delete_prob
        generator = self._get_worker_generator()
        noisy_seqs: list[list[int]] = []

        for row_idx in range(batch_size):
            active_mask = attention_mask[row_idx].bool()
            active_tokens = input_ids[row_idx][active_mask].tolist()
            content_positions = [
                pos for pos, tid in enumerate(active_tokens) if tid not in self.special_token_ids
            ]

            if not content_positions:
                noisy_seqs.append(active_tokens)
                continue

            probs = torch.rand(len(content_positions), generator=generator).tolist()
            kept_positions = {
                pos for pos, prob in zip(content_positions, probs) if prob < keep_prob
            }
            # Guarantee at least one content token survives if the input has any content tokens.
            if not kept_positions:
                fallback_idx = int(
                    torch.randint(
                        0, len(content_positions), (1,), generator=generator
                    ).item()
                )
                kept_positions.add(content_positions[fallback_idx])

            content_set = set(content_positions)
            noisy_seqs.append(
                [
                    tid
                    for pos, tid in enumerate(active_tokens)
                    if pos not in content_set or pos in kept_positions
                ]
            )

        max_noisy_len = max(1, max(len(seq) for seq in noisy_seqs))
        noisy_input_ids = torch.full(
            (batch_size, max_noisy_len), self.pad_token_id, dtype=torch.long
        )
        noisy_attention_mask = torch.zeros((batch_size, max_noisy_len), dtype=torch.long)

        for row_idx, seq in enumerate(noisy_seqs):
            if seq:
                seq_len = len(seq)
                noisy_input_ids[row_idx, :seq_len] = torch.tensor(seq, dtype=torch.long)
                noisy_attention_mask[row_idx, :seq_len] = 1

        labels = torch.where(
            attention_mask.bool(),
            input_ids,
            torch.full_like(input_ids, -100),
        )
        output: dict[str, Any] = {
            "sample_ids": sample_ids,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "noisy_input_ids": noisy_input_ids,
            "noisy_attention_mask": noisy_attention_mask,
            "labels": labels,
        }
        if isinstance(batch[0], dict):
            targets, is_labeled = _collate_targets_and_flags(batch)
            if targets is not None:
                output["targets"] = targets
                output["is_labeled"] = is_labeled
        return output
