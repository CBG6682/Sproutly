"""Standalone evaluation and visualization script for Sproutly."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from Sproutly.cli import DEFAULT_DB_NAME, run_eval_pipeline


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for evaluation and chart generation."""
    parser = argparse.ArgumentParser(description="Evaluate Sproutly predictions and generate plots.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML or JSON config file.")
    parser.add_argument("--session-db", type=str, default=None, help="Path to SQLite SessionStore file or directory.")
    parser.add_argument("--session-id", type=str, default=None, help="Session ID inside SessionStore.")
    parser.add_argument(
        "--db-name",
        type=str,
        default=DEFAULT_DB_NAME,
        help="SQLite session database filename when --session-db is a directory.",
    )
    parser.add_argument("--predictions", type=str, default=None, help="Exported predictions CSV or JSONL path.")
    parser.add_argument("--ground-truth", type=str, default=None, help="Ground-truth JSON/CSV/JSONL path.")
    parser.add_argument(
        "--label-mode",
        type=str,
        choices=["single_label", "multi_label"],
        default="single_label",
        help="Classification label mode.",
    )
    parser.add_argument("--embeddings", type=str, default=None, help="Optional .pt/.npy embeddings path.")
    parser.add_argument("--history", type=str, default=None, help="Optional JSON training history path.")
    parser.add_argument("--output-dir", type=str, default="Outputs/eval", help="Directory to save eval_metrics.json.")
    parser.add_argument("--assets-dir", type=str, default="Assets", help="Directory to save matplotlib plots.")
    parser.add_argument("--visualize", action="store_true", help="Generate plots in Assets/.")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast synthetic CPU evaluation smoke test.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Parse arguments and execute Sproutly evaluation."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    result = run_eval_pipeline(
        config_path=args.config,
        session_db=args.session_db,
        session_id=args.session_id,
        db_name=args.db_name,
        predictions_path=args.predictions,
        ground_truth_path=args.ground_truth,
        label_mode=args.label_mode,
        embeddings_path=args.embeddings,
        history_path=args.history,
        output_dir=args.output_dir,
        assets_dir=args.assets_dir,
        visualize=args.visualize,
        smoke_test=args.smoke_test,
        seed=args.seed,
    )
    print(
        f"[eval] evaluated={result['num_evaluated']} "
        f"metrics={result['metrics']} saved={result['metrics_file']}"
    )
    return result


if __name__ == "__main__":
    main()
