from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import math
import os
import random
import re
import warnings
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

    if recursive:
        candidate_paths: Iterable[Path] = root_path.rglob("*")
    else:
        candidate_paths = itertools.chain(root_path.glob("*"), root_path.glob("*/*"))
    image_paths = sorted(
        {p for p in candidate_paths if p.is_file() and p.suffix.lower() in allowed_exts}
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
    seen_ids: set[str] = set()

    for idx, row in enumerate(rows):
        if text_col not in row:
            raise KeyError(f"Missing required column '{text_col}' in row {idx} of {file_path}")

        raw_id = row.get(id_col) if id_col else None
        sample_id = str(raw_id) if raw_id is not None and str(raw_id) != "" else f"row_{idx}"
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id '{sample_id}' found at row {idx} in {file_path}.")
        seen_ids.add(sample_id)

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


def default_hf_cache_dir(subdir: str = "hf_datasets") -> Path:
    """Return and create the out-of-repo cache directory for HuggingFace datasets."""
    env_root = os.environ.get("SPROUTLY_CACHE_DIR", "").strip()
    root = Path(env_root).expanduser() if env_root else Path.home() / ".cache" / "sproutly"
    target = root / subdir if subdir else root
    target.mkdir(parents=True, exist_ok=True)
    return target


def _stratify_key(raw_val: Any) -> str:
    """Convert a raw label value into a deterministic stratum key."""
    if _is_missing_or_unknown(raw_val):
        return "__unlabeled__"
    if isinstance(raw_val, int) and not isinstance(raw_val, bool):
        return "__unlabeled__" if raw_val < 0 else f"int:{raw_val}"
    if isinstance(raw_val, (list, tuple, set)):
        items = sorted(
            str(item).strip()
            for item in raw_val
            if not _is_missing_or_unknown(item)
            and not (isinstance(item, int) and not isinstance(item, bool) and item < 0)
        )
        return "multi:" + "|".join(items) if items else "__unlabeled__"
    return f"str:{str(raw_val).strip()}"


def _select_sample_indices(
    total: int,
    max_samples: int,
    raw_labels: Sequence[Any] | None,
    seed: int | None,
    stratified: bool,
) -> list[int]:
    """Select `max_samples` indices using stratified or uniform seeded sampling."""
    rng = random.Random(seed) if seed is not None else random.Random()
    if not stratified or raw_labels is None:
        indices = list(range(total))
        rng.shuffle(indices)
        return indices[:max_samples]

    groups: dict[str, list[int]] = {}
    for idx in range(total):
        key = _stratify_key(raw_labels[idx])
        groups.setdefault(key, []).append(idx)

    keys = sorted(groups)
    rng.shuffle(keys)
    for key in keys:
        rng.shuffle(groups[key])

    num_strata = len(keys)
    if max_samples <= num_strata:
        selected = [groups[key][0] for key in keys[:max_samples]]
        rng.shuffle(selected)
        return selected

    # Guarantee at least 1 sample per stratum, then allocate remainder proportionally.
    alloc: dict[str, int] = {key: 1 for key in keys}
    remaining = max_samples - num_strata
    rem_capacities = {key: len(groups[key]) - 1 for key in keys}
    total_rem_cap = sum(rem_capacities.values())

    if remaining > 0 and total_rem_cap > 0:
        exact_shares = {
            key: (remaining * rem_capacities[key]) / total_rem_cap for key in keys
        }
        for key in keys:
            extra = min(rem_capacities[key], int(math.floor(exact_shares[key])))
            alloc[key] += extra

        leftover = max_samples - sum(alloc.values())
        if leftover > 0:
            by_remainder = sorted(
                keys,
                key=lambda k: exact_shares[k] - math.floor(exact_shares[k]),
                reverse=True,
            )
            while leftover > 0:
                progressed = False
                for key in by_remainder:
                    if leftover <= 0:
                        break
                    if alloc[key] < len(groups[key]):
                        alloc[key] += 1
                        leftover -= 1
                        progressed = True
                if not progressed:
                    break

    selected = []
    for key in keys:
        selected.extend(groups[key][: alloc[key]])
    rng.shuffle(selected)
    return selected


def _build_hf_image_dir(
    cache_dir: str | Path,
    dataset_or_name: Any,
    subset: str | None,
    split: str,
) -> Path:
    """Build an isolated image cache directory scoped by `(dataset, subset, split)`."""
    if isinstance(dataset_or_name, str):
        ds_id = dataset_or_name
    else:
        info_name = getattr(getattr(dataset_or_name, "info", None), "dataset_name", None)
        fingerprint = getattr(dataset_or_name, "_fingerprint", None)
        ds_id = str(info_name or fingerprint or type(dataset_or_name).__name__)
    scope_payload = f"{ds_id}\x00{subset or ''}\x00{split}"
    scope_hash = hashlib.sha256(scope_payload.encode("utf-8")).hexdigest()[:12]
    out_dir = Path(cache_dir) / "hf_images" / scope_hash
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def import_hf_dataset(
    dataset_or_name: str | Iterable[Mapping[str, Any]],
    split: str = "train",
    subset: str | None = None,
    text_col: str | None = "text",
    image_col: str | None = None,
    label_col: str | None = "label",
    id_col: str | None = None,
    modality: Literal["image", "text"] | None = None,
    label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
    delimiter: str = ";",
    max_samples: int | None = None,
    sample_fraction: float | None = None,
    cache_dir: str | Path | None = None,
    seed: int | None = 42,
    stratified: bool = True,
    **load_kwargs: Any,
) -> tuple[list[SampleRecord], dict[str, list[str]]]:
    """Import a HuggingFace dataset object or load one by hub name.

    Args:
        dataset_or_name: Dataset name string or already-loaded iterable of mappings.
        split: Dataset split when loading by name.
        subset: Optional dataset subset/config name passed to `datasets.load_dataset`.
        text_col: Column containing text content (used when modality is `"text"`).
        image_col: Column containing PIL images or image paths (used for `"image"`).
        label_col: Optional column containing class IDs, strings, or label lists.
        id_col: Optional column for unique sample IDs.
        modality: Explicit modality; inferred from `image_col`/`text_col` when `None`.
        label_mode: Single-label or multi-label parsing mode.
        delimiter: Delimiter for multi-label strings.
        max_samples: Optional cap on imported rows; uses stratified/seeded sampling when smaller than dataset size.
        sample_fraction: Optional fraction in `(0.0, 1.0]` of dataset rows to import (combined with `max_samples` via `min`).
        cache_dir: Optional directory for HF cache or saving PIL images when needed.
        seed: Random seed for stratified/shuffled sampling when `max_samples` or `sample_fraction` is applied.
        stratified: Whether to preserve class proportions when subsampling.
        **load_kwargs: Extra keyword arguments forwarded to `datasets.load_dataset`.

    Returns:
        Tuple of `(samples, labels_map)`.
    """
    if max_samples is not None:
        max_samples = int(max_samples)
        if max_samples < 0:
            raise ValueError(f"max_samples must be non-negative or None, got {max_samples}")
        if max_samples == 0:
            return [], {}

    if sample_fraction is not None:
        sample_fraction = float(sample_fraction)
        if not (0.0 < sample_fraction <= 1.0):
            raise ValueError(
                f"sample_fraction must be in (0.0, 1.0] or None, got {sample_fraction}"
            )

    hf_kwargs = dict(load_kwargs)
    resolved_subset = subset if subset is not None else hf_kwargs.get("name")
    if subset is not None and "name" not in hf_kwargs:
        hf_kwargs["name"] = subset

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
            **hf_kwargs,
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
        elif isinstance(label_feature, (list, tuple)) and label_feature and hasattr(label_feature[0], "names"):
            class_names = list(label_feature[0].names)

    image_out_dir: Path | None = None
    if resolved_modality == "image" and cache_dir is not None:
        image_out_dir = _build_hf_image_dir(cache_dir, dataset_or_name, resolved_subset, split)

    indexed_rows: Iterable[tuple[int, Mapping[str, Any]]]
    has_len = hasattr(dataset, "__len__") and hasattr(dataset, "__getitem__")
    if has_len:
        total = len(dataset)
        effective_max = max_samples
        if sample_fraction is not None and total > 0:
            frac_samples = max(1, int(round(total * sample_fraction)))
            effective_max = min(max_samples, frac_samples) if max_samples is not None else frac_samples

        if effective_max is not None and total > effective_max:
            raw_labels: Sequence[Any] | None = None
            if stratified and label_col:
                if hasattr(dataset, "column_names"):
                    if label_col in dataset.column_names:
                        raw_labels = list(dataset[label_col])
                else:
                    raw_labels = [row.get(label_col) for row in dataset]
            selected_indices = _select_sample_indices(
                total=total,
                max_samples=effective_max,
                raw_labels=raw_labels,
                seed=seed,
                stratified=stratified,
            )
            if hasattr(dataset, "select"):
                indexed_rows = zip(selected_indices, dataset.select(selected_indices))
            else:
                indexed_rows = ((orig_idx, dataset[orig_idx]) for orig_idx in selected_indices)
        else:
            indexed_rows = enumerate(dataset)
    else:
        if sample_fraction is not None and max_samples is None:
            warnings.warn(
                "sample_fraction is ignored for streaming datasets without __len__ when max_samples is not set.",
                UserWarning,
                stacklevel=2,
            )
        if max_samples is not None:
            if hasattr(dataset, "shuffle") and seed is not None:
                dataset = dataset.shuffle(seed=seed, buffer_size=max(1000, max_samples * 5))
            indexed_rows = itertools.islice(enumerate(dataset), max_samples)
        else:
            indexed_rows = enumerate(dataset)

    samples: list[SampleRecord] = []
    labels_map: dict[str, list[str]] = {}
    seen_ids: set[str] = set()

    for orig_idx, row in indexed_rows:
        raw_id = row.get(id_col) if id_col else None
        sample_id = str(raw_id) if raw_id is not None and str(raw_id) != "" else f"hf_{orig_idx}"
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id '{sample_id}' found at index {orig_idx}.")
        seen_ids.add(sample_id)

        metadata: dict[str, Any] = {}
        if resolved_modality == "image":
            col = image_col or "image"
            if col not in row:
                raise KeyError(f"Missing image column '{col}' at index {orig_idx}")
            img_val = row[col]
            if isinstance(img_val, (str, Path)):
                uri_or_text = str(img_val)
            elif image_out_dir is not None:
                safe_id = (
                    re.sub(r"[^A-Za-z0-9._-]+", "_", sample_id).strip("._")[:80]
                    or f"hf_{orig_idx}"
                )
                id_hash = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:10]
                img_file = image_out_dir / f"{safe_id}_{id_hash}.png"
                if isinstance(img_val, Mapping):
                    img_path = img_val.get("path")
                    img_bytes = img_val.get("bytes")
                    if img_path and Path(str(img_path)).is_file():
                        uri_or_text = str(img_path)
                    elif img_bytes is not None:
                        if not img_file.exists():
                            from PIL import Image

                            with Image.open(io.BytesIO(img_bytes)) as raw_pil:
                                rgb_img = raw_pil.convert("RGB")
                                try:
                                    rgb_img.save(img_file)
                                finally:
                                    rgb_img.close()
                        uri_or_text = str(img_file)
                    else:
                        uri_or_text = f"hf://{sample_id}"
                elif hasattr(img_val, "save"):
                    if not img_file.exists():
                        rgb_img = img_val.convert("RGB")
                        try:
                            rgb_img.save(img_file)
                        finally:
                            rgb_img.close()
                    if hasattr(img_val, "close"):
                        img_val.close()
                    uri_or_text = str(img_file)
                else:
                    uri_or_text = f"hf://{sample_id}"
            else:
                uri_or_text = f"hf://{sample_id}"
                metadata["pil_image"] = img_val
        else:
            col = text_col or "text"
            if col not in row:
                raise KeyError(f"Missing text column '{col}' at index {orig_idx}")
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
