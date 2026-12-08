from __future__ import annotations

import hashlib
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset

from Sproutly.Core import LabelMode, SampleRecord

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _normalize_label_mode(label_mode: LabelMode | str) -> LabelMode:
    """Convert string or Enum label_mode into LabelMode."""
    if isinstance(label_mode, LabelMode):
        return label_mode
    return LabelMode(str(label_mode).lower())


def _normalize_image_size(image_size: tuple[int, int] | int) -> tuple[int, int]:
    """Normalize square or rectangular image size into `(height, width)`."""
    if isinstance(image_size, int):
        if image_size <= 0:
            raise ValueError(f"image_size must be positive, got {image_size}")
        return (image_size, image_size)
    if len(image_size) != 2 or image_size[0] <= 0 or image_size[1] <= 0:
        raise ValueError(f"image_size must be positive (H, W), got {image_size}")
    return (int(image_size[0]), int(image_size[1]))


def _infer_class_names(
    samples: Sequence[SampleRecord],
    labels: Mapping[str, Sequence[str]] | None,
    class_names: Sequence[str] | None,
) -> list[str]:
    """Build deterministic class vocabulary excluding empty/unknown labels."""
    if class_names is not None:
        return [c for c in class_names if c and c.lower() != "unknown"]
    if not labels:
        return []
    sample_ids = {s.id for s in samples}
    vocab: set[str] = set()
    for sample_id, lbls in labels.items():
        if sample_id not in sample_ids:
            continue
        for lbl in lbls:
            cleaned = lbl.strip()
            if cleaned and cleaned.lower() != "unknown":
                vocab.add(cleaned)
    return sorted(vocab)


def _clean_sample_labels(raw_labels: Sequence[str] | None) -> list[str]:
    """Filter empty or 'unknown' markers from a sample's label list."""
    if not raw_labels:
        return []
    cleaned: list[str] = []
    for lbl in raw_labels:
        val = str(lbl).strip()
        if val and val.lower() != "unknown" and val not in cleaned:
            cleaned.append(val)
    return cleaned


def _encode_target(
    sample_labels: Sequence[str],
    label_to_idx: Mapping[str, int],
    label_mode: LabelMode,
    num_classes: int,
) -> tuple[torch.Tensor, bool]:
    """Encode string labels into single-label index or multi-label binary vector."""
    if label_mode == LabelMode.SINGLE_LABEL:
        if sample_labels:
            first = sample_labels[0]
            if first in label_to_idx:
                return torch.tensor(label_to_idx[first], dtype=torch.long), True
        return torch.tensor(-1, dtype=torch.long), False

    target = torch.zeros(num_classes, dtype=torch.float32)
    matched = False
    for lbl in sample_labels:
        idx = label_to_idx.get(lbl)
        if idx is not None:
            target[idx] = 1.0
            matched = True
    return target, matched


def _synthetic_tensor_for_id(sample_id: str, height: int, width: int) -> torch.Tensor:
    """Create a deterministic `[3, H, W]` float32 image tensor in `[0, 1]` for tests."""
    digest = hashlib.sha256(sample_id.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)
    arr = rng.random((3, height, width), dtype=np.float32)
    return torch.from_numpy(arr)


def _apply_imagenet_norm(tensor: torch.Tensor) -> torch.Tensor:
    """Apply channel-wise ImageNet mean/std normalization to a `[3, H, W]` float32 tensor."""
    mean = torch.tensor(_IMAGENET_MEAN, dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
    std = torch.tensor(_IMAGENET_STD, dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
    return (tensor - mean) / std


def _pil_to_rgb_tensor(
    img: Image.Image,
    height: int,
    width: int,
    imagenet_norm: bool = False,
) -> torch.Tensor:
    """Convert any PIL image (including 1-channel grayscale) to RGB `[3, H, W]` float32."""
    rgb_img = img.convert("RGB")
    if rgb_img.size != (width, height):
        rgb_img = rgb_img.resize((width, height), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb_img, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    if imagenet_norm:
        tensor = _apply_imagenet_norm(tensor)
    return tensor


class ImageClassificationDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset for image classification (single-label and multi-label).

    Safely converts grayscale/palette/alpha PIL images to 3-channel RGB `[3, H, W]`
    float32 tensors and supports in-memory synthetic tensors for offline testing.
    """

    def __init__(
        self,
        samples: Sequence[SampleRecord],
        labels: Mapping[str, Sequence[str]] | None = None,
        label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
        class_names: Sequence[str] | None = None,
        image_size: tuple[int, int] | int = (32, 32),
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
        synthetic_images: Mapping[str, torch.Tensor] | None = None,
        allow_synthetic_fallback: bool = False,
        imagenet_norm: bool = False,
    ) -> None:
        self.samples = list(samples)
        self.labels = dict(labels) if labels is not None else {}
        self.label_mode = _normalize_label_mode(label_mode)
        self.class_names = _infer_class_names(self.samples, self.labels, class_names)
        self.label_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.image_size = _normalize_image_size(image_size)
        self.transform = transform
        self.synthetic_images = dict(synthetic_images) if synthetic_images is not None else {}
        self.allow_synthetic_fallback = allow_synthetic_fallback
        self.imagenet_norm = bool(imagenet_norm)

    def __len__(self) -> int:
        return len(self.samples)

    def _fallback_placeholder_tensor(self) -> torch.Tensor:
        """Create a fallback placeholder tensor matching `transform` or `(3, H, W)` shape."""
        height, width = self.image_size
        if self.transform is not None:
            with Image.new("RGB", (width, height), color=(0, 0, 0)) as placeholder:
                return self.transform(placeholder)
        return torch.zeros((3, height, width), dtype=torch.float32)

    def _load_pixel_values(self, sample: SampleRecord) -> torch.Tensor:
        height, width = self.image_size

        if sample.id in self.synthetic_images:
            tensor = self.synthetic_images[sample.id].to(dtype=torch.float32)
            if tensor.ndim == 2:
                tensor = tensor.unsqueeze(0).repeat(3, 1, 1)
            elif tensor.ndim == 3 and tensor.shape[0] == 1:
                tensor = tensor.repeat(3, 1, 1)
            return tensor.contiguous()

        if "pixel_values" in sample.metadata:
            tensor = torch.as_tensor(sample.metadata["pixel_values"], dtype=torch.float32)
            if tensor.ndim == 2:
                tensor = tensor.unsqueeze(0).repeat(3, 1, 1)
            elif tensor.ndim == 3 and tensor.shape[0] == 1:
                tensor = tensor.repeat(3, 1, 1)
            return tensor.contiguous()

        if "pil_image" in sample.metadata and isinstance(sample.metadata["pil_image"], Image.Image):
            try:
                pil_img = sample.metadata["pil_image"].convert("RGB")
                if self.transform is not None:
                    return self.transform(pil_img)
                return _pil_to_rgb_tensor(
                    pil_img, height, width, imagenet_norm=self.imagenet_norm
                )
            except (UnidentifiedImageError, OSError) as exc:
                warnings.warn(
                    f"Failed to decode in-memory PIL image for sample '{sample.id}': {exc}. "
                    "Returning fallback placeholder tensor.",
                    UserWarning,
                    stacklevel=2,
                )
                return self._fallback_placeholder_tensor()

        img_path = Path(sample.uri_or_text)
        if img_path.is_file():
            try:
                with Image.open(img_path) as img:
                    rgb_img = img.convert("RGB")
                    if self.transform is not None:
                        return self.transform(rgb_img)
                    return _pil_to_rgb_tensor(
                        rgb_img, height, width, imagenet_norm=self.imagenet_norm
                    )
            except (UnidentifiedImageError, OSError) as exc:
                warnings.warn(
                    f"Failed to load image for sample '{sample.id}' at '{img_path}': {exc}. "
                    "Returning fallback placeholder tensor.",
                    UserWarning,
                    stacklevel=2,
                )
                return self._fallback_placeholder_tensor()

        if self.allow_synthetic_fallback or sample.uri_or_text.startswith("synthetic://"):
            tensor = _synthetic_tensor_for_id(sample.id, height, width)
            if self.imagenet_norm:
                tensor = _apply_imagenet_norm(tensor)
            return tensor

        raise FileNotFoundError(
            f"Image file not found for sample '{sample.id}': {sample.uri_or_text}"
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        pixel_values = self._load_pixel_values(sample)
        cleaned_labels = _clean_sample_labels(self.labels.get(sample.id))
        target, is_labeled = _encode_target(
            cleaned_labels,
            self.label_to_idx,
            self.label_mode,
            len(self.class_names),
        )
        return {
            "sample_id": sample.id,
            "pixel_values": pixel_values,
            "targets": target,
            "is_labeled": is_labeled,
            "labels": cleaned_labels,
        }


class TextClassificationDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset for text classification (single-label and multi-label)."""

    def __init__(
        self,
        samples: Sequence[SampleRecord],
        labels: Mapping[str, Sequence[str]] | None = None,
        label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
        class_names: Sequence[str] | None = None,
    ) -> None:
        self.samples = list(samples)
        self.labels = dict(labels) if labels is not None else {}
        self.label_mode = _normalize_label_mode(label_mode)
        self.class_names = _infer_class_names(self.samples, self.labels, class_names)
        self.label_to_idx = {name: idx for idx, name in enumerate(self.class_names)}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        text = "" if sample.uri_or_text is None else str(sample.uri_or_text)
        cleaned_labels = _clean_sample_labels(self.labels.get(sample.id))
        target, is_labeled = _encode_target(
            cleaned_labels,
            self.label_to_idx,
            self.label_mode,
            len(self.class_names),
        )
        return {
            "sample_id": sample.id,
            "text": text,
            "targets": target,
            "is_labeled": is_labeled,
            "labels": cleaned_labels,
        }
