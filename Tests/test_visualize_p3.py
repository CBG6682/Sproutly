"""Unit tests for P3 benchmark and ablation visualization helpers."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import pandas as pd

from Sproutly.Utils import plot_ablation_summary, plot_benchmark_comparison
from Sproutly.Utils.visualize import _select_diverse_cases, plot_prediction_cases


class TestVisualizeP3(unittest.TestCase):
    def test_plot_benchmark_comparison_2x2_with_k_seeds_and_selective(self) -> None:
        df = pd.DataFrame(
            [
                {"method": "B0", "k_seeds": 1, "human_cost": 10, "accuracy": 0.20, "auto_accuracy": 0.00, "coverage": 0.02, "latency_ms": 0.5, "peak_vram_mb": 0.0},
                {"method": "B0", "k_seeds": 1, "human_cost": 10, "accuracy": 0.24, "auto_accuracy": 0.00, "coverage": 0.02, "latency_ms": 0.6, "peak_vram_mb": 0.0},
                {"method": "B0", "k_seeds": 5, "human_cost": 50, "accuracy": 0.50, "auto_accuracy": 0.00, "coverage": 0.10, "latency_ms": 0.5, "peak_vram_mb": 0.0},
                {"method": "B8", "k_seeds": 1, "human_cost": 14, "accuracy": 0.72, "auto_accuracy": 0.90, "coverage": 0.75, "latency_ms": 4.2, "peak_vram_mb": 210.0},
                {"method": "B8", "k_seeds": 1, "human_cost": 16, "accuracy": 0.78, "auto_accuracy": 0.92, "coverage": 0.80, "latency_ms": 4.5, "peak_vram_mb": 215.0},
                {"method": "B8", "k_seeds": 5, "human_cost": 58, "accuracy": 0.90, "auto_accuracy": 0.95, "coverage": 0.94, "latency_ms": 4.8, "peak_vram_mb": 220.0},
                {"method": "B8", "k_seeds": 5, "human_cost": 60, "accuracy": 0.92, "auto_accuracy": 0.96, "coverage": 0.96, "latency_ms": 5.0, "peak_vram_mb": 225.0},
            ]
        )

        captured_figs: list[plt.Figure] = []
        orig_subplots = plt.subplots

        def _spy_subplots(*args, **kwargs):
            fig, axes = orig_subplots(*args, **kwargs)
            captured_figs.append(fig)
            return fig, axes

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "bench_2x2.png"
            with patch("Sproutly.Utils.visualize.plt.subplots", side_effect=_spy_subplots):
                saved = plot_benchmark_comparison(df, out_path)

            self.assertEqual(saved, out_path)
            self.assertTrue(out_path.is_file() and out_path.stat().st_size > 0)
            self.assertEqual(len(captured_figs), 1)
            axes = captured_figs[0].get_axes()
            titles = [ax.get_title() for ax in axes if ax.get_title()]
            self.assertIn("Accuracy vs Human Cost", titles)
            self.assertIn("Selective Auto-Accuracy vs Coverage", titles)
            self.assertIn("Step Latency & Peak VRAM", titles)
            self.assertIn("Coverage Comparison", titles)
            # Verify mean +/- std fill_between PolyCollection was created on cost axis.
            cost_ax = next(ax for ax in axes if ax.get_title() == "Accuracy vs Human Cost")
            self.assertGreater(len(cost_ax.collections), 0)

    def test_plot_benchmark_comparison_1x3_fallback_and_empty(self) -> None:
        df_min = pd.DataFrame(
            [
                {"method": "B0", "human_cost": 10, "accuracy": 0.50, "latency_ms": 1.0, "peak_vram_mb": 0.0, "coverage": 1.0},
                {"method": "B7", "human_cost": 12, "accuracy": 0.80, "latency_ms": 3.0, "peak_vram_mb": 100.0, "coverage": 0.9},
            ]
        )

        captured_figs: list[plt.Figure] = []
        orig_subplots = plt.subplots

        def _spy_subplots(*args, **kwargs):
            fig, axes = orig_subplots(*args, **kwargs)
            captured_figs.append(fig)
            return fig, axes

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            with patch("Sproutly.Utils.visualize.plt.subplots", side_effect=_spy_subplots):
                p_min = plot_benchmark_comparison(df_min, tmp_path / "bench_1x3.png")
                p_empty = plot_benchmark_comparison(pd.DataFrame(), tmp_path / "bench_empty.png")

            self.assertTrue(p_min.is_file() and p_min.stat().st_size > 0)
            self.assertTrue(p_empty.is_file() and p_empty.stat().st_size > 0)
            self.assertEqual(len(captured_figs), 2)
            min_titles = [ax.get_title() for ax in captured_figs[0].get_axes() if ax.get_title()]
            self.assertNotIn("Selective Auto-Accuracy vs Coverage", min_titles)
            self.assertEqual(len(min_titles), 3)
            empty_titles = [ax.get_title() for ax in captured_figs[1].get_axes() if ax.get_title()]
            self.assertEqual(len(empty_titles), 3)

    def test_plot_ablation_summary_multi_factor_and_empty(self) -> None:
        ablation_df = pd.DataFrame(
            [
                {"dataset": "d1", "factor": "tau_sim", "value": "0.6", "accuracy": 0.80, "coverage": 0.90, "auto_accuracy": 0.88},
                {"dataset": "d2", "factor": "tau_sim", "value": "0.6", "accuracy": 0.82, "coverage": 0.92, "auto_accuracy": 0.90},
                {"dataset": "d1", "factor": "tau_sim", "value": "0.75", "accuracy": 0.85, "coverage": 0.86, "auto_accuracy": 0.94},
                {"dataset": "d1", "factor": "rho", "value": "0.5", "accuracy": 0.83, "coverage": 0.91, "auto_accuracy": 0.89},
                {"dataset": "d1", "factor": "rho", "value": "0.7", "accuracy": 0.81, "coverage": 0.82, "auto_accuracy": 0.92},
                {"dataset": "d1", "factor": "ensemble_mode", "value": "softmax", "accuracy": 0.84, "coverage": 0.89, "auto_accuracy": 0.91},
                {"dataset": "d1", "factor": "ensemble_mode", "value": "vote", "accuracy": 0.79, "coverage": 0.85, "auto_accuracy": 0.87},
                {"dataset": "d1", "factor": "rollback_mode", "value": "cluster_soft", "accuracy": 0.85, "coverage": 0.90, "auto_accuracy": 0.93},
                {"dataset": "d1", "factor": "rollback_mode", "value": "round", "accuracy": 0.80, "coverage": 0.78, "auto_accuracy": 0.90},
                {"dataset": "d1", "factor": "zero_shot_prior_weight", "value": "0.0", "accuracy": 0.76, "coverage": 0.84, "auto_accuracy": 0.86},
                {"dataset": "d1", "factor": "zero_shot_prior_weight", "value": "0.25", "accuracy": 0.85, "coverage": 0.90, "auto_accuracy": 0.92},
            ]
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            p_full = plot_ablation_summary(ablation_df, tmp_path / "ablation_summary.png")
            p_empty = plot_ablation_summary(pd.DataFrame(), tmp_path / "ablation_empty.png")
            p_missing = plot_ablation_summary(
                pd.DataFrame([{"factor": "tau_sim", "value": "0.6"}]),
                tmp_path / "ablation_missing_cols.png",
            )

            self.assertTrue(p_full.is_file() and p_full.stat().st_size > 0)
            self.assertTrue(p_empty.is_file() and p_empty.stat().st_size > 0)
            self.assertTrue(p_missing.is_file() and p_missing.stat().st_size > 0)

    def test_select_diverse_cases_and_plot_prediction_cases(self) -> None:
        classes = ["bird", "cat", "dog", "frog"]
        records: list[dict[str, object]] = []
        idx = 0
        for cls_name in classes:
            for j in range(3):
                records.append(
                    {
                        "sample_id": f"s_{idx}",
                        "ground_truth": cls_name,
                        "prediction": cls_name,
                        "is_correct": True,
                        "confidence": 1.0,
                        "input_text": f"success sample {cls_name} {j}",
                    }
                )
                idx += 1
        for cls_name in classes:
            for j in range(2):
                records.append(
                    {
                        "sample_id": f"f_{idx}",
                        "ground_truth": cls_name,
                        "prediction": "other",
                        "is_correct": False,
                        "confidence": 1.0,
                        "input_text": f"failure sample {cls_name} {j}",
                    }
                )
                idx += 1

        success_sorted = [r for r in records if r["is_correct"]]
        picked = _select_diverse_cases(success_sorted, k=4)
        self.assertEqual(len(picked), 4)
        self.assertEqual(len({r["ground_truth"] for r in picked}), 4)

        # Verify round-robin fallback when fewer classes than k.
        two_cls = [r for r in success_sorted if r["ground_truth"] in {"bird", "cat"}]
        picked_two = _select_diverse_cases(two_cls, k=4)
        self.assertEqual([r["ground_truth"] for r in picked_two], ["bird", "cat", "bird", "cat"])
        self.assertEqual(_select_diverse_cases([], k=4), [])

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "prediction_cases.png"
            saved = plot_prediction_cases(records, out_path, top_k=4)
            self.assertEqual(saved, out_path)
            self.assertTrue(out_path.is_file() and out_path.stat().st_size > 0)


if __name__ == "__main__":
    unittest.main()
