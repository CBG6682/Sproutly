"""Standalone batch inference script for Sproutly."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from Sproutly.cli import DEFAULT_DB_NAME, run_infer_pipeline


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for batch inference."""
    parser = argparse.ArgumentParser(description="Run Sproutly batch inference from saved prototypes.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML or JSON config file.")
    parser.add_argument("--state-path", type=str, default=None, help="Path to saved infer_state.pt or directory.")
    parser.add_argument(
        "--db-name",
        type=str,
        default=DEFAULT_DB_NAME,
        help="SQLite session database filename for pipeline consistency.",
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=["image_cls", "text_cls"],
        default=None,
        help="Override task modality plugin.",
    )
    parser.add_argument(
        "--label-mode",
        type=str,
        choices=["single_label", "multi_label"],
        default=None,
        help="Override classification label mode.",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Input dataset path (ImageFolder, CSV, JSONL, or hf://<repo_id>).",
    )
    parser.add_argument("--output-dir", type=str, default="Outputs/infer", help="Directory for exported predictions.")
    parser.add_argument("--assets-dir", type=str, default="Assets", help="Directory for optional inference plots.")
    parser.add_argument(
        "--export-format",
        type=str,
        choices=["csv", "jsonl", "folder"],
        default="csv",
        help="Prediction export format.",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Inference batch size.")
    parser.add_argument("--device", type=str, default="auto", help="Execution device (auto, cpu, cuda).")
    parser.add_argument("--visualize", action="store_true", help="Plot embedding projection of inferred samples.")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast synthetic CPU inference smoke test.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--text-col", type=str, default="text", help="Text/URI column for tabular inputs.")
    parser.add_argument("--id-col", type=str, default="id", help="Sample ID column for tabular inputs.")
    parser.add_argument("--image-size", type=int, default=None, help="Override vision input image size (square).")
    parser.add_argument("--max-length", type=int, default=None, help="Override text tokenizer max_length.")
    parser.add_argument("--amp-dtype", type=str, default=None, help="Override inference AMP dtype (fp32, bf16, fp16).")
    parser.add_argument("--hf-split", type=str, default=None, help="Hugging Face dataset split when using hf://.")
    parser.add_argument("--hf-subset", type=str, default=None, help="Hugging Face dataset config/subset when using hf://.")
    parser.add_argument("--image-col", type=str, default=None, help="Image column name for Hugging Face datasets.")
    parser.add_argument("--max-samples", type=int, default=None, help="Maximum samples to load from hf:// dataset.")
    parser.add_argument(
        "--sample-fraction",
        type=float,
        default=None,
        help="Stratified fraction (0.0, 1.0] to sample from hf:// dataset.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Parse arguments and execute Sproutly batch inference."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    result = run_infer_pipeline(
        config_path=args.config,
        state_path=args.state_path,
        db_name=args.db_name,
        task_name=args.task,
        label_mode=args.label_mode,
        data_path=args.data,
        output_dir=args.output_dir,
        assets_dir=args.assets_dir,
        export_format=args.export_format,
        batch_size=args.batch_size,
        device=args.device,
        visualize=args.visualize,
        smoke_test=args.smoke_test,
        seed=args.seed,
        text_col=args.text_col,
        id_col=args.id_col,
        image_size=args.image_size,
        max_length=args.max_length,
        amp_dtype=args.amp_dtype,
        hf_split=args.hf_split,
        hf_subset=args.hf_subset,
        image_col=args.image_col,
        max_samples=args.max_samples,
        sample_fraction=args.sample_fraction,
    )
    print(
        f"[infer] task={result['task']} samples={result['num_samples']} "
        f"accepted={result['accepted_count']} unknown={result['unknown_count']} "
        f"coverage={result.get('coverage', 0.0):.3f} "
        f"exported={result['exported_path']}"
    )
    return result


if __name__ == "__main__":
    main()
