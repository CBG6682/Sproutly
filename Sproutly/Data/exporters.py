from __future__ import annotations

import csv
import json
import os
import re
import shutil
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from Sproutly.Core import LabelAssignment, LabelMode, REGISTRY, SampleRecord


def _normalize_assignment_map(
    assignments: Mapping[str, LabelAssignment] | Sequence[LabelAssignment],
) -> dict[str, LabelAssignment]:
    """Normalize a mapping or sequence of LabelAssignment into `{sample_id: LabelAssignment}`."""
    if isinstance(assignments, Mapping):
        return dict(assignments)
    return {item.sample_id: item for item in assignments}


def _sanitize_dirname(name: str) -> str:
    """Sanitize a class label into a safe single directory component."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("._")
    return cleaned or "unknown"


def _build_export_rows(
    samples: Sequence[SampleRecord],
    assignment_map: Mapping[str, LabelAssignment],
) -> list[dict[str, Any]]:
    """Merge sample records with label assignments and provenance metadata."""
    rows: list[dict[str, Any]] = []
    for sample in samples:
        assignment = assignment_map.get(sample.id)
        if assignment is None:
            labels: list[str] = []
            source = "unassigned"
            round_idx = -1
            confidence = 0.0
            status = "unknown"
        else:
            labels = list(assignment.labels)
            source = assignment.source
            round_idx = int(assignment.round_idx)
            confidence = float(assignment.confidence)
            status = assignment.status

        rows.append(
            {
                "sample_id": sample.id,
                "uri_or_text": sample.uri_or_text,
                "modality": sample.modality,
                "split": sample.split,
                "labels": labels,
                "source": source,
                "round_idx": round_idx,
                "confidence": confidence,
                "status": status,
            }
        )
    return rows


def export_predictions(
    samples: Sequence[SampleRecord],
    assignments: Mapping[str, LabelAssignment] | Sequence[LabelAssignment],
    output_dir: str | Path,
    fmt: Literal["csv", "jsonl", "folder"] = "csv",
    label_delimiter: str = ";",
    copy_files: bool = True,
) -> Path:
    """Export Sproutly label predictions and provenance in CSV, JSONL, or class-folder format.

    Args:
        samples: Sequence of dataset sample records.
        assignments: Mapping or sequence of `LabelAssignment` predictions.
        output_dir: Destination directory path.
        fmt: Output format (`"csv"`, `"jsonl"`, or `"folder"`).
        label_delimiter: Delimiter for multi-label serialization in CSV output.
        copy_files: For `"folder"` format, copy image files instead of symlinking.

    Returns:
        Path to the exported file (`predictions.csv` / `predictions.jsonl`) or root folder.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assignment_map = _normalize_assignment_map(assignments)
    rows = _build_export_rows(samples, assignment_map)

    if fmt == "csv":
        csv_path = out_dir / "predictions.csv"
        fieldnames = [
            "sample_id",
            "uri_or_text",
            "modality",
            "split",
            "labels",
            "source",
            "round_idx",
            "confidence",
            "status",
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                serial_row = dict(row)
                serial_row["labels"] = label_delimiter.join(row["labels"])
                writer.writerow(serial_row)
        return csv_path

    if fmt == "jsonl":
        jsonl_path = out_dir / "predictions.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return jsonl_path

    if fmt == "folder":
        manifest_path = out_dir / "manifest.jsonl"
        sample_by_id = {s.id: s for s in samples}
        with manifest_path.open("w", encoding="utf-8") as manifest_handle:
            for row in rows:
                target_labels = row["labels"] if row["labels"] else ["unknown"]
                sample = sample_by_id[row["sample_id"]]
                safe_id = _sanitize_dirname(sample.id)

                for class_name in target_labels:
                    class_dir = out_dir / _sanitize_dirname(class_name)
                    class_dir.mkdir(parents=True, exist_ok=True)

                    src_path = Path(sample.uri_or_text)
                    if sample.modality == "image":
                        if src_path.is_file():
                            dest_path = class_dir / f"{safe_id}_{src_path.name}"
                            if copy_files:
                                shutil.copy2(src_path, dest_path)
                            else:
                                if dest_path.exists() or dest_path.is_symlink():
                                    dest_path.unlink()
                                os.symlink(src_path.resolve(), dest_path)
                        else:
                            warnings.warn(
                                f"Image source file does not exist for sample '{sample.id}': "
                                f"{sample.uri_or_text}; skipping folder file export.",
                                UserWarning,
                                stacklevel=2,
                            )
                    else:
                        text_path = class_dir / f"{safe_id}.txt"
                        text_path.write_text(sample.uri_or_text, encoding="utf-8")

                manifest_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return out_dir

    raise ValueError(f"Unsupported export format: {fmt!r}. Expected 'csv', 'jsonl', or 'folder'.")


def export_filtered_dataset(
    samples: Sequence[SampleRecord],
    assignments: Mapping[str, LabelAssignment] | Sequence[LabelAssignment],
    output_dir: str | Path,
    *,
    allowed_statuses: Sequence[str] = ("seed", "reviewed", "auto"),
    min_confidence: float = 0.0,
    label_delimiter: str = ";",
    label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
) -> dict[str, Any]:
    """Filter high-confidence assigned samples and export `filtered_dataset.jsonl` + `filtered_meta.json`.

    Args:
        samples: Sequence of dataset sample records.
        assignments: Mapping or sequence of `LabelAssignment` predictions.
        output_dir: Destination directory path.
        allowed_statuses: Assignment statuses eligible for export.
        min_confidence: Minimum assignment confidence score in `[0.0, 1.0]`.
        label_delimiter: Delimiter used to serialize `label` in multi-label mode.
        label_mode: Single-label or multi-label normalization mode.

    Returns:
        Summary dictionary containing exported paths, counts, modality, and sorted classes.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = label_mode if isinstance(label_mode, LabelMode) else LabelMode(str(label_mode))
    allowed_set = {str(status) for status in allowed_statuses}
    min_conf = float(min_confidence)
    assignment_map = _normalize_assignment_map(assignments)

    rows: list[dict[str, Any]] = []
    class_set: set[str] = set()

    for sample in samples:
        assignment = assignment_map.get(sample.id)
        if assignment is None:
            continue
        if assignment.status not in allowed_set:
            continue
        raw_labels = [str(lbl) for lbl in assignment.labels if str(lbl).strip()]
        if not raw_labels:
            continue
        conf = float(assignment.confidence)
        if conf < min_conf:
            continue

        if mode == LabelMode.SINGLE_LABEL:
            labels = [raw_labels[0]]
            label_val = raw_labels[0]
        else:
            labels = list(raw_labels)
            label_val = label_delimiter.join(labels)

        class_set.update(labels)
        row: dict[str, Any] = {
            "id": sample.id,
            "modality": sample.modality,
            "uri_or_text": sample.uri_or_text,
            "labels": labels,
            "label": label_val,
            "status": assignment.status,
            "confidence": conf,
            "source": assignment.source,
            "round_idx": int(assignment.round_idx),
        }
        if sample.modality == "image":
            row["image"] = sample.uri_or_text
        else:
            row["text"] = sample.uri_or_text
        rows.append(row)

    kept_modalities = {str(row["modality"]) for row in rows}
    if len(kept_modalities) == 1:
        resolved_modality = next(iter(kept_modalities))
    elif len(kept_modalities) > 1:
        resolved_modality = "mixed"
    else:
        sample_modalities = {sample.modality for sample in samples}
        if len(sample_modalities) == 1:
            resolved_modality = next(iter(sample_modalities))
        elif len(sample_modalities) > 1:
            resolved_modality = "mixed"
        else:
            resolved_modality = "unknown"

    classes = sorted(class_set)
    jsonl_path = out_dir / "filtered_dataset.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    meta_path = out_dir / "filtered_meta.json"
    meta_payload = {
        "total_samples": len(samples),
        "filtered_count": len(rows),
        "skipped_count": len(samples) - len(rows),
        "modality": resolved_modality,
        "label_mode": mode.value,
        "label_delimiter": label_delimiter,
        "allowed_statuses": list(allowed_statuses),
        "min_confidence": min_conf,
        "classes": classes,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "jsonl_path": jsonl_path,
        "meta_path": meta_path,
        "total_samples": len(samples),
        "filtered_count": len(rows),
        "skipped_count": len(samples) - len(rows),
        "modality": resolved_modality,
        "classes": classes,
    }


REGISTRY.register(
    "exporter",
    "csv",
    lambda samples, assignments, output_dir, **kw: export_predictions(
        samples, assignments, output_dir, fmt="csv", **kw
    ),
    overwrite=True,
)
REGISTRY.register(
    "exporter",
    "jsonl",
    lambda samples, assignments, output_dir, **kw: export_predictions(
        samples, assignments, output_dir, fmt="jsonl", **kw
    ),
    overwrite=True,
)
REGISTRY.register(
    "exporter",
    "folder",
    lambda samples, assignments, output_dir, **kw: export_predictions(
        samples, assignments, output_dir, fmt="folder", **kw
    ),
    overwrite=True,
)
