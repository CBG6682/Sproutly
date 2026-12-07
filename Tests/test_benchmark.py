"""Unit and smoke tests for Benchmark (B0-B8 baselines, timing/VRAM, ablation)."""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from Benchmark.ablation import run_ablation
from Benchmark.baselines import SUPPORTED_BASELINES, BaselineRunner, sample_k_seeds
from Benchmark.run_benchmark import measure_step_latency_and_vram, run_benchmark
from Sproutly.Core.schemas import AdaptConfig, BloomConfig, LabelMode
from Sproutly.Models.text_backbone import TinySyntheticTextEncoder
from Sproutly.Models.vision_backbone import TinySyntheticViT
from Sproutly.Tasks.image_cls import ImageClassificationTask
from Sproutly.Tasks.text_cls import TextClassificationTask
from Sproutly.cli import build_synthetic_smoke_dataset


class BenchmarkSuiteTests(unittest.TestCase):
    """Verify B0-B8 baselines, latency/VRAM profiler, ablation, and CLI runner."""

    def test_sample_k_seeds_standard_and_small_dataset(self) -> None:
        samples, _, gt, _ = build_synthetic_smoke_dataset(
            task_name="text_cls",
            label_mode=LabelMode.SINGLE_LABEL,
            num_samples=9,
            seed=42,
        )
        sample_ids = [s.id for s in samples]

        seeds_k2 = sample_k_seeds(sample_ids, gt, k=2, seed=42)
        self.assertGreaterEqual(len(seeds_k2), 2)
        for sid, lbls in seeds_k2.items():
            self.assertEqual(lbls, gt[sid])

        # Edge case: k larger than total dataset size per class must not raise.
        seeds_k50 = sample_k_seeds(sample_ids, gt, k=50, seed=42)
        self.assertEqual(set(seeds_k50.keys()), set(sample_ids))

    def test_all_baselines_b0_to_b8_single_and_multi_label(self) -> None:
        for task_name, label_mode in (
            ("image_cls", LabelMode.SINGLE_LABEL),
            ("text_cls", LabelMode.MULTI_LABEL),
        ):
            samples, _, gt, synth_imgs = build_synthetic_smoke_dataset(
                task_name=task_name,
                label_mode=label_mode,
                num_samples=18,
                seed=42,
            )
            if task_name == "image_cls":
                backbone = TinySyntheticViT(image_size=32, patch_size=8, embed_dim=64)
                task = ImageClassificationTask(
                    label_mode=label_mode,
                    backbone=backbone,
                    backbone_name="TinySyntheticViT",
                    image_size=(32, 32),
                    batch_size=8,
                    device="cpu",
                    amp_dtype="fp32",
                    synthetic_images=synth_imgs,
                    allow_synthetic_fallback=True,
                )
                emb, sample_ids = task.featurize(samples, synthetic_images=synth_imgs)
            else:
                backbone = TinySyntheticTextEncoder(vocab_size=256, embed_dim=64, max_length=64)
                task = TextClassificationTask(
                    label_mode=label_mode,
                    backbone=backbone,
                    backbone_name="TinySyntheticTextEncoder",
                    max_length=64,
                    batch_size=8,
                    device="cpu",
                    amp_dtype="fp32",
                )
                emb, sample_ids = task.featurize(samples)

            seed_labels = sample_k_seeds(sample_ids, gt, k=2, seed=42, label_mode=label_mode)
            bloom_cfg = BloomConfig(min_cluster_size=3, audit_sample_size=4, max_rounds=3)
            adapt_cfg = AdaptConfig()
            adapt_cfg.vision.patch_size = 8
            adapt_cfg.training.epochs = 1

            runner = BaselineRunner(
                label_mode=label_mode,
                bloom_cfg=bloom_cfg,
                adapt_cfg=adapt_cfg,
            )
            results = runner.run_all(
                embeddings=emb,
                sample_ids=sample_ids,
                ground_truth=gt,
                seed_labels=seed_labels,
                baselines=SUPPORTED_BASELINES,
                task=task,
                samples=samples,
                synthetic_images=synth_imgs,
                seed=42,
                smoke_test=True,
            )

            self.assertEqual([r["method"] for r in results], list(SUPPORTED_BASELINES))
            for res in results:
                self.assertEqual(set(res["assignments"].keys()), set(sample_ids))
                self.assertGreaterEqual(res["human_cost"], len(seed_labels))
                self.assertFalse(math.isnan(res["cost_curve_auc"]))
                for k_name, v_val in res["metrics"].items():
                    self.assertFalse(math.isnan(float(v_val)), msg=f"NaN metric {k_name} in {res['method']}")

    def test_measure_step_latency_and_vram_cpu(self) -> None:
        vit = TinySyntheticViT(image_size=32, patch_size=8, embed_dim=64)
        vit_stats = measure_step_latency_and_vram(
            vit,
            torch.randn(2, 3, 32, 32),
            device="cpu",
            amp_dtype="fp32",
            warmup_steps=1,
            num_iters=2,
        )
        self.assertGreater(vit_stats["train_latency_ms"], 0.0)
        self.assertGreater(vit_stats["infer_latency_ms"], 0.0)
        self.assertGreater(vit_stats["train_throughput_samples_per_sec"], 0.0)
        self.assertGreater(vit_stats["infer_throughput_samples_per_sec"], 0.0)
        self.assertEqual(vit_stats["peak_vram_mb"], 0.0)

        txt = TinySyntheticTextEncoder(vocab_size=256, embed_dim=64, max_length=32)
        txt_stats = measure_step_latency_and_vram(
            txt,
            {
                "input_ids": torch.randint(0, 256, (2, 16), dtype=torch.long),
                "attention_mask": torch.ones((2, 16), dtype=torch.long),
            },
            device="cpu",
            amp_dtype="fp32",
            warmup_steps=1,
            num_iters=2,
        )
        self.assertGreater(txt_stats["train_latency_ms"], 0.0)
        self.assertEqual(txt_stats["infer_peak_vram_mb"], 0.0)

    def test_run_ablation_smoke(self) -> None:
        samples, _, gt, synth_imgs = build_synthetic_smoke_dataset(
            task_name="image_cls",
            label_mode=LabelMode.SINGLE_LABEL,
            num_samples=16,
            seed=42,
        )
        backbone = TinySyntheticViT(image_size=32, patch_size=8, embed_dim=64)
        task = ImageClassificationTask(
            label_mode=LabelMode.SINGLE_LABEL,
            backbone=backbone,
            backbone_name="TinySyntheticViT",
            image_size=(32, 32),
            batch_size=8,
            device="cpu",
            amp_dtype="fp32",
            synthetic_images=synth_imgs,
            allow_synthetic_fallback=True,
        )
        emb, sample_ids = task.featurize(samples, synthetic_images=synth_imgs)
        seed_labels = sample_k_seeds(sample_ids, gt, k=2, seed=42)

        adapt_cfg = AdaptConfig()
        adapt_cfg.vision.patch_size = 8
        df = run_ablation(
            embeddings=emb,
            sample_ids=sample_ids,
            ground_truth=gt,
            seed_labels=seed_labels,
            task_name="image_cls",
            label_mode=LabelMode.SINGLE_LABEL,
            bloom_cfg=BloomConfig(min_cluster_size=3, audit_sample_size=4, max_rounds=3),
            adapt_cfg=adapt_cfg,
            task=task,
            samples=samples,
            synthetic_images=synth_imgs,
            seed=42,
            k_seeds=2,
            smoke_test=True,
        )

        expected_factors = {
            "tau_sim",
            "tau_margin",
            "rho",
            "max_prototypes_per_class",
            "anchor_seeds",
            "allow_unknown",
            "lora_enabled",
            "vision_objective",
            "mask_schedule",
            "lora_rank",
        }
        self.assertFalse(df.empty)
        self.assertTrue(expected_factors.issubset(set(df["factor"].unique())))
        for col in ("accuracy", "macro_f1", "coverage", "human_cost", "cost_curve_auc"):
            self.assertIn(col, df.columns)

    def test_run_benchmark_smoke_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            out_dir = tmp_path / "Results"
            assets_dir = tmp_path / "Assets"

            res = run_benchmark(
                task_name="image_cls",
                label_mode=LabelMode.SINGLE_LABEL,
                output_dir=out_dir,
                assets_dir=assets_dir,
                smoke_test=True,
            )
            self.assertEqual(len(res["raw_df"]), len(SUPPORTED_BASELINES))
            self.assertTrue((out_dir / "benchmark_raw.csv").exists())
            self.assertTrue((out_dir / "benchmark_summary.csv").exists())
            self.assertTrue((out_dir / "benchmark_summary.json").exists())
            self.assertTrue((out_dir / "timing_vram.json").exists())
            self.assertTrue((out_dir / "ablation_results.csv").exists())
            self.assertTrue((assets_dir / "benchmark_comparison.png").exists())

            cli_out = tmp_path / "CliResults"
            cli_assets = tmp_path / "CliAssets"
            proc = subprocess.run(
                [
                    sys.executable,
                    "Benchmark/run_benchmark.py",
                    "--smoke-test",
                    "--task",
                    "text_cls",
                    "--no-ablation",
                    "--output-dir",
                    str(cli_out),
                    "--assets-dir",
                    str(cli_assets),
                ],
                cwd=str(Path(__file__).resolve().parent.parent),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
            self.assertTrue((cli_out / "benchmark_summary.csv").exists())
            self.assertTrue((cli_assets / "benchmark_comparison.png").exists())


if __name__ == "__main__":
    unittest.main()
