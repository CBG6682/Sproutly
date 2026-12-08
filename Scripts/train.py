"""Standalone training, adaptation, and Bloom expansion script for Sproutly."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from Sproutly.cli import DEFAULT_DB_NAME, run_train_pipeline


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for training and Bloom expansion."""
    parser = argparse.ArgumentParser(description="Run Sproutly LoRA adaptation and Bloom loop.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML or JSON config file.")
    parser.add_argument(
        "--adapt-config",
        type=str,
        default=None,
        help="Optional separate YAML/JSON config file for LoRA domain adaptation.",
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=["image_cls", "text_cls"],
        default="image_cls",
        help="Task modality plugin.",
    )
    parser.add_argument(
        "--label-mode",
        type=str,
        choices=["single_label", "multi_label"],
        default="single_label",
        help="Classification label mode.",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Dataset path (ImageFolder, CSV, JSONL, or hf://<repo_id>).",
    )
    parser.add_argument("--seeds", type=str, default=None, help="Optional seed labels JSON/CSV/JSONL file.")
    parser.add_argument(
        "--seeds-per-class",
        type=int,
        default=None,
        help="Sample up to K seeds per class from file labels when --seeds is omitted.",
    )
    parser.add_argument("--backbone", type=str, default=None, help="Backbone model name.")
    parser.add_argument(
        "--adapt",
        dest="adapt",
        action="store_true",
        default=None,
        help="Enable unsupervised domain adaptation before Bloom loop.",
    )
    parser.add_argument(
        "--no-adapt",
        dest="adapt",
        action="store_false",
        help="Disable domain adaptation.",
    )
    parser.add_argument("--no-lora", action="store_true", help="Adapt full/head without LoRA adapters.")
    parser.add_argument("--no-bloom", action="store_true", help="Skip Bloom expansion after adaptation.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for session, checkpoints, and exports.")
    parser.add_argument(
        "--db-name",
        type=str,
        default=DEFAULT_DB_NAME,
        help="SQLite session database filename inside --output-dir.",
    )
    parser.add_argument("--assets-dir", type=str, default="Assets", help="Directory for visualization plots.")
    parser.add_argument(
        "--export-format",
        type=str,
        choices=["csv", "jsonl", "folder"],
        default="csv",
        help="Prediction export format.",
    )
    parser.add_argument("--smoke-test", action="store_true", help="Run fast synthetic CPU end-to-end smoke test.")
    parser.add_argument("--visualize", action="store_true", help="Generate matplotlib summary plots in Assets/.")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed.")
    parser.add_argument("--device", type=str, default="auto", help="Execution device (auto, cpu, cuda).")
    parser.add_argument("--max-rounds", type=int, default=None, help="Override Bloom max_rounds.")
    parser.add_argument("--text-col", type=str, default="text", help="Text/URI column for tabular datasets.")
    parser.add_argument("--label-col", type=str, default="label", help="Label column for tabular datasets.")
    parser.add_argument("--id-col", type=str, default="id", help="Sample ID column for tabular datasets.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override training/featurize batch size.")
    parser.add_argument("--image-size", type=int, default=None, help="Override vision input image size (square).")
    parser.add_argument("--max-length", type=int, default=None, help="Override text tokenizer max_length.")
    parser.add_argument("--adapt-epochs", type=int, default=None, help="Override adaptation epochs.")
    parser.add_argument("--lora-rank", type=int, default=None, help="Override LoRA rank r.")
    parser.add_argument("--lora-alpha", type=int, default=None, help="Override LoRA alpha.")
    parser.add_argument("--lr", type=float, default=None, help="Override adaptation learning rate.")
    parser.add_argument(
        "--amp-dtype",
        type=str,
        default=None,
        help="Override mixed-precision dtype (auto, fp32, fp16, bf16).",
    )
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
    parser.add_argument(
        "--hf-repo-id",
        type=str,
        default=None,
        help="Hugging Face model repo ID for loading pretrained LoRA weights.",
    )
    parser.add_argument(
        "--hf-path-in-repo",
        type=str,
        default=None,
        help="Subpath inside the Hugging Face model repo hosting adapter artifacts.",
    )
    parser.add_argument(
        "--hf-secret-name",
        type=str,
        default="HF_TOKEN",
        help="Environment/secret variable name containing the Hugging Face token.",
    )
    parser.add_argument(
        "--use-pretrained-lora",
        action="store_true",
        help="Reuse pretrained LoRA adapter from Hugging Face Hub instead of fine-tuning when available.",
    )
    parser.add_argument(
        "--hf-dataset-repo-id",
        type=str,
        default=None,
        help="Hugging Face dataset repo ID hosting the filtered dataset.",
    )
    parser.add_argument(
        "--hf-dataset-subset",
        type=str,
        default=None,
        help="Subset/config name for the filtered dataset on Hugging Face Hub.",
    )
    parser.add_argument(
        "--hf-dataset-split",
        type=str,
        default="train",
        help="Split name for the filtered dataset on Hugging Face Hub.",
    )
    parser.add_argument(
        "--use-filtered-dataset",
        action="store_true",
        help="Load filtered dataset from Hugging Face Hub instead of --data when available.",
    )
    parser.add_argument(
        "--filtered-min-confidence",
        type=float,
        default=0.0,
        help="Minimum confidence threshold when exporting filtered_dataset.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Parse arguments and execute the Sproutly training pipeline."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    run_adapt = bool(args.smoke_test) if args.adapt is None else bool(args.adapt)
    out_dir = args.output_dir or (f"Outputs/smoke_{args.task}" if args.smoke_test else f"Outputs/train_{args.task}")

    result = run_train_pipeline(
        task_name=args.task,
        label_mode=args.label_mode,
        config_path=args.config,
        adapt_config_path=args.adapt_config,
        data_path=args.data,
        seeds_path=args.seeds,
        seeds_per_class=args.seeds_per_class,
        backbone_name=args.backbone,
        adapt=run_adapt,
        use_lora=not args.no_lora,
        run_bloom=not args.no_bloom,
        output_dir=out_dir,
        assets_dir=args.assets_dir,
        db_name=args.db_name,
        export_format=args.export_format,
        smoke_test=args.smoke_test,
        visualize=args.visualize,
        seed=args.seed,
        device=args.device,
        max_rounds=args.max_rounds,
        text_col=args.text_col,
        label_col=args.label_col,
        id_col=args.id_col,
        batch_size=args.batch_size,
        image_size=args.image_size,
        max_length=args.max_length,
        adapt_epochs=args.adapt_epochs,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lr=args.lr,
        amp_dtype=args.amp_dtype,
        hf_split=args.hf_split,
        hf_subset=args.hf_subset,
        image_col=args.image_col,
        max_samples=args.max_samples,
        sample_fraction=args.sample_fraction,
        hf_repo_id=args.hf_repo_id,
        hf_path_in_repo=args.hf_path_in_repo,
        hf_secret_name=args.hf_secret_name,
        use_pretrained_lora=args.use_pretrained_lora,
        hf_dataset_repo_id=args.hf_dataset_repo_id,
        hf_dataset_subset=args.hf_dataset_subset,
        hf_dataset_split=args.hf_dataset_split,
        use_filtered_dataset=args.use_filtered_dataset,
        filtered_min_confidence=args.filtered_min_confidence,
    )

    if args.smoke_test:
        adapt_res = result.get("adapt_result") or {}
        train_res = adapt_res.get("train_result") or {}
        final_loss = train_res.get("final_loss")
        if final_loss is not None and not math.isfinite(float(final_loss)):
            raise RuntimeError(f"Smoke test failed: non-finite loss {final_loss}")

    bloom_res = result.get("bloom_result") or {}
    print(
        f"[train] task={result['task']} device={result['device']} "
        f"samples={result['num_samples']} emb={result['embeddings_shape']} "
        f"coverage={bloom_res.get('coverage', 0.0):.3f} exported={result.get('exported_path')}"
    )
    return result


if __name__ == "__main__":
    main()
