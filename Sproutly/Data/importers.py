from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from Sproutly.Core import LabelMode, REGISTRY, SampleRecord

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
)


def _normalize_label_mode(label_mode: LabelMode | str) -> LabelMode:
    """Convert string or Enum label_mode into LabelMode."""
    if isinstance(label_mode, LabelMode):
        return label_mode
    return LabelMode(str(label_mode).lower())


def _is_missing_or_unknown(value: Any) -> bool:
    """Check whether a raw label value represents empty or unknown."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned == "" or cleaned.lower() == "unknown"
    return False


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    """Deduplicate non-empty labels while preserving order."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def parse_labels(
    raw_label: Any,
    label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
    delimiter: str = ";",
    class_names: Sequence[str] | None = None,
) -> list[str]:
    """Parse raw label values into normalized class name lists.

    Args:
        raw_label: Raw scalar, string, or sequence label value.
        label_mode: Single-label or multi-label parsing mode.
        delimiter: Separator used for multi-label strings.
        class_names: Optional integer-to-class-name mapping sequence.

    Returns:
        Normalized list of non-empty class labels; empty list when unlabeled/unknown.
    """
    mode = _normalize_label_mode(label_mode)
    if _is_missing_or_unknown(raw_label):
        return []

    def _map_atom(atom: Any) -> str | None:
        if _is_missing_or_unknown(atom):
            return None
        if isinstance(atom, int) and not isinstance(atom, bool):
            if atom < 0:
                return None
            if class_names is not None and atom < len(class_names):
                mapped = str(class_names[atom]).strip()
                return None if _is_missing_or_unknown(mapped) else mapped
        text = str(atom).strip()
        if _is_missing_or_unknown(text):
            return None
        return text

    if isinstance(raw_label, (list, tuple, set)):
        parsed = [m for item in raw_label if (m := _map_atom(item)) is not None]
        deduped = _dedupe_preserve_order(parsed)
        return deduped[:1] if mode == LabelMode.SINGLE_LABEL else deduped

    if isinstance(raw_label, str):
        if mode == LabelMode.MULTI_LABEL:
            parts = [part.strip() for part in raw_label.split(delimiter)]
            parsed = [p for p in parts if not _is_missing_or_unknown(p)]
            return _dedupe_preserve_order(parsed)
        mapped = _map_atom(raw_label)
        return [mapped] if mapped is not None else []

    mapped = _map_atom(raw_label)
    return [mapped] if mapped is not None else []


# ImageFolder Importer


def import_image_folder(
    root: str | Path,
    extensions: Sequence[str] | None = None,
    unlabeled_dirs: Sequence[str] = ("unlabeled", "unknown"),
    recursive: bool = True,
) -> tuple[list[SampleRecord], dict[str, list[str]]]:
    """Import images from a directory tree where subdirectories represent class labels.

    Files placed directly in `root` or inside `unlabeled_dirs` are treated as unlabeled.

    Args:
        root: Root directory containing class folders or image files.
        extensions: Allowed lowercase file suffixes (defaults to common image types).
        unlabeled_dirs: Directory names treated as unlabeled/unknown.
        recursive: Whether to traverse nested subdirectories under class folders.

    Returns:
        Tuple of `(samples, labels_map)` where `labels_map` maps labeled `sample.id`
        to `[class_name]`.
    """
    root_path = Path(root)
    if not root_path.exists() or not root_path.is_dir():
        raise FileNotFoundError(f"Image folder does not exist or is not a directory: {root_path}")

    allowed_exts = (
        frozenset(ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in extensions)
        if extensions is not None
        else IMAGE_EXTENSIONS
    )
    unlabeled_set = {name.lower() for name in unlabeled_dirs}

    iterator = root_path.rglob("*") if recursive else root_path.glob("*")
    image_paths = sorted(
        p for p in iterator if p.is_file() and p.suffix.lower() in allowed_exts
    )

    samples: list[SampleRecord] = []
    labels_map: dict[str, list[str]] = {}

    for img_path in image_paths:
        rel_path = img_path.relative_to(root_path)
        sample_id = rel_path.as_posix()
        parts = rel_path.parts

        if len(parts) == 1 or parts[0].lower() in unlabeled_set:
            split = "unlabeled"
            class_labels: list[str] = []
        else:
            split = "labeled"
            class_labels = [parts[0]]

        record = SampleRecord(
            id=sample_id,
            uri_or_text=str(img_path.resolve()),
            modality="image",
            split=split,
            metadata={"relative_path": sample_id},
        )
        samples.append(record)
        if class_labels:
            labels_map[sample_id] = class_labels

    return samples, labels_map


# Tabular (CSV / JSONL / JSON) Importer


def _read_tabular_rows(file_path: Path) -> list[dict[str, Any]]:
    """Read rows from CSV, JSONL, or JSON list files."""
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        with file_path.open("r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    if suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        with file_path.open("r", encoding="utf-8") as handle:
            for line_num, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                parsed = json.loads(stripped)
                if not isinstance(parsed, dict):
                    raise ValueError(
                        f"Expected JSON object on line {line_num} in {file_path}, got {type(parsed).__name__}"
                    )
                rows.append(parsed)
        return rows
    if suffix == ".json":
        with file_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON array in {file_path}, got {type(data).__name__}")
        return [dict(row) for row in data]
    raise ValueError(f"Unsupported tabular format '{suffix}' for file: {file_path}")


def import_tabular(
    path: str | Path,
    text_col: str = "text",
    label_col: str | None = None,
    id_col: str | None = None,
    modality: Literal["image", "text"] = "text",
    label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
    delimiter: str = ";",
    split_col: str | None = None,
    default_split: str = "unlabeled",
) -> tuple[list[SampleRecord], dict[str, list[str]]]:
    """Import image or text samples from CSV, JSONL, or JSON files.

    Args:
        path: Path to the input `.csv`, `.jsonl`, or `.json` file.
        text_col: Column/key holding text content or image URI/path.
        label_col: Optional column/key containing labels.
        id_col: Optional column/key for unique sample IDs; defaults to row index.
        modality: Modality of imported records (`"text"` or `"image"`).
        label_mode: Single-label or multi-label parsing mode.
        delimiter: Delimiter separating multi-label string values.
        split_col: Optional column/key specifying sample split.
        default_split: Fallback split for unlabeled samples without `split_col`.

    Returns:
        Tuple of `(samples, labels_map)`.
    """
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"Tabular file does not exist: {file_path}")

    rows = _read_tabular_rows(file_path)
    samples: list[SampleRecord] = []
    labels_map: dict[str, list[str]] = {}

    for idx, row in enumerate(rows):
        if text_col not in row:
            raise KeyError(f"Missing required column '{text_col}' in row {idx} of {file_path}")

        raw_id = row.get(id_col) if id_col else None
        sample_id = str(raw_id) if raw_id is not None and str(raw_id) != "" else f"row_{idx}"

        raw_content = row.get(text_col)
        content = "" if raw_content is None else str(raw_content)

        parsed_labels = (
            parse_labels(row.get(label_col), label_mode=label_mode, delimiter=delimiter)
            if label_col and label_col in row
            else []
        )

        if split_col and row.get(split_col):
            split = str(row[split_col])
        else:
            split = "labeled" if parsed_labels else default_split

        extra_meta = {
            k: v
            for k, v in row.items()
            if k not in {text_col, label_col, id_col, split_col}
        }
        record = SampleRecord(
            id=sample_id,
            uri_or_text=content,
            modality=modality,
            split=split,
            metadata=extra_meta,
        )
        samples.append(record)
        if parsed_labels:
            labels_map[sample_id] = parsed_labels

    return samples, labels_map


# HuggingFace Dataset Importer


def import_hf_dataset(
    dataset_or_name: str | Iterable[Mapping[str, Any]],
    split: str = "train",
    text_col: str | None = "text",
    image_col: str | None = None,
    label_col: str | None = "label",
    id_col: str | None = None,
    modality: Literal["image", "text"] | None = None,
    label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
    delimiter: str = ";",
    max_samples: int | None = None,
    cache_dir: str | Path | None = None,
    **load_kwargs: Any,
) -> tuple[list[SampleRecord], dict[str, list[str]]]:
    """Import a HuggingFace dataset object or load one by hub name.

    Args:
        dataset_or_name: Dataset name string or already-loaded iterable of mappings.
        split: Dataset split when loading by name.
        text_col: Column containing text content (used when modality is `"text"`).
        image_col: Column containing PIL images or image paths (used for `"image"`).
        label_col: Optional column containing class IDs, strings, or label lists.
        id_col: Optional column for unique sample IDs.
        modality: Explicit modality; inferred from `image_col`/`text_col` when `None`.
        label_mode: Single-label or multi-label parsing mode.
        delimiter: Delimiter for multi-label strings.
        max_samples: Optional cap on imported rows.
        cache_dir: Optional directory for HF cache or saving PIL images when needed.
        **load_kwargs: Extra keyword arguments forwarded to `datasets.load_dataset`.

    Returns:
        Tuple of `(samples, labels_map)`.
    """
    dataset: Any
    if isinstance(dataset_or_name, str):
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "The `datasets` package is required to load HuggingFace datasets by name. "
                "Install it with `pip install datasets`."
            ) from exc
        dataset = load_dataset(
            dataset_or_name,
            split=split,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            **load_kwargs,
        )
    else:
        dataset = dataset_or_name

    resolved_modality: Literal["image", "text"]
    if modality is not None:
        resolved_modality = modality
    elif image_col is not None:
        resolved_modality = "image"
    else:
        resolved_modality = "text"

    class_names: Sequence[str] | None = None
    features = getattr(dataset, "features", None)
    if features is not None and label_col and label_col in features:
        label_feature = features[label_col]
        if hasattr(label_feature, "names"):
            class_names = label_feature.names
        elif hasattr(label_feature, "feature") and hasattr(label_feature.feature, "names"):
            class_names = label_feature.feature.names

    image_out_dir: Path | None = None
    if resolved_modality == "image" and cache_dir is not None:
        image_out_dir = Path(cache_dir) / "hf_images"
        image_out_dir.mkdir(parents=True, exist_ok=True)

    samples: list[SampleRecord] = []
    labels_map: dict[str, list[str]] = {}

    for idx, row in enumerate(dataset):
        if max_samples is not None and idx >= max_samples:
            break

        raw_id = row.get(id_col) if id_col else None
        sample_id = str(raw_id) if raw_id is not None and str(raw_id) != "" else f"hf_{idx}"

        metadata: dict[str, Any] = {}
        if resolved_modality == "image":
            col = image_col or "image"
            if col not in row:
                raise KeyError(f"Missing image column '{col}' at index {idx}")
            img_val = row[col]
            if isinstance(img_val, (str, Path)):
                uri_or_text = str(img_val)
            else:
                if image_out_dir is not None and hasattr(img_val, "save"):
                    img_file = image_out_dir / f"{sample_id}.png"
                    img_val.convert("RGB").save(img_file)
                    uri_or_text = str(img_file)
                else:
                    uri_or_text = f"hf://{sample_id}"
                    metadata["pil_image"] = img_val
        else:
            col = text_col or "text"
            if col not in row:
                raise KeyError(f"Missing text column '{col}' at index {idx}")
            raw_text = row[col]
            uri_or_text = "" if raw_text is None else str(raw_text)

        parsed_labels = (
            parse_labels(
                row.get(label_col),
                label_mode=label_mode,
                delimiter=delimiter,
                class_names=class_names,
            )
            if label_col and label_col in row
            else []
        )

        record = SampleRecord(
            id=sample_id,
            uri_or_text=uri_or_text,
            modality=resolved_modality,
            split="labeled" if parsed_labels else split,
            metadata=metadata,
        )
        samples.append(record)
        if parsed_labels:
            labels_map[sample_id] = parsed_labels

    return samples, labels_map


REGISTRY.register("importer", "image_folder", import_image_folder, overwrite=True)
REGISTRY.register("importer", "tabular", import_tabular, overwrite=True)
REGISTRY.register("importer", "hf_dataset", import_hf_dataset, overwrite=True)
