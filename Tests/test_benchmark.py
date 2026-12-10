"""Unit and smoke tests for Benchmark (B0-B8 baselines, timing/VRAM, ablation)."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from Benchmark.ablation import _force_assign_unknowns, run_ablation
from Benchmark.baselines import (
    SUPPORTED_BASELINES,
    BaselineRunner,
    _label_spreading_probs,
    sample_k_seeds,
    select_multilabel_from_scores,
)
from Benchmark.run_benchmark import (
    REAL_DATASET_SPECS,
    _aggregate_summary,
    _infer_dataset_label_mode,
    _infer_vision_image_size,
    _load_benchmark_dataset,
    _load_benchmark_datasets,
    _load_optional_yaml,
    _measure_probe_train_step,
    _resolve_target_datasets,
    build_parser,
    main as benchmark_main,
    measure_step_latency_and_vram,
    run_benchmark,
)
from Sproutly.Core.hardware import HardwareProfile
from Sproutly.Core.schemas import (
    BloomConfig,
    LabelAssignment,
    LabelMode,
    SampleRecord,
    TaskType,
)
from Sproutly.Models.text_backbone import TfidfSvdTextBackbone, TinySyntheticTextEncoder
from Sproutly.Models.vision_backbone import TinySyntheticViT
from Sproutly.Tasks.image_cls import ImageClassificationTask
from Sproutly.Tasks.text_cls import TextClassificationTask
from Sproutly.cli import build_synthetic_smoke_dataset

HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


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
                bb2 = TinySyntheticViT(image_size=32, patch_size=8, embed_dim=32)
                emb2, _ = task.featurize(samples, backbone=bb2, use_cache=False, synthetic_images=synth_imgs)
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
                bb2 = TinySyntheticTextEncoder(vocab_size=256, embed_dim=32, max_length=64)
                emb2, _ = task.featurize(samples, backbone=bb2, use_cache=False)

            seed_labels = sample_k_seeds(sample_ids, gt, k=2, seed=42, label_mode=label_mode)
            bloom_cfg = BloomConfig(min_cluster_size=3, audit_sample_size=4, max_rounds=3)

            runner = BaselineRunner(
                label_mode=label_mode,
                bloom_cfg=bloom_cfg,
            )
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                results = runner.run_all(
                    embeddings=emb,
                    sample_ids=sample_ids,
                    ground_truth=gt,
                    seed_labels=seed_labels,
                    baselines=SUPPORTED_BASELINES,
                    task=task,
                    samples=samples,
                    synthetic_images=synth_imgs,
                    ensemble_embeddings=[emb, emb2],
                    ensemble_backbone_names=[task.backbone_name, f"{task.backbone_name}_32"],
                    seed=42,
                    smoke_test=True,
                )

            self.assertEqual([r["method"] for r in results], list(SUPPORTED_BASELINES))
            for res in results:
                self.assertEqual(set(res["assignments"].keys()), set(sample_ids))
                if res["method"] == "B4":
                    self.assertEqual(res["human_cost"], 0)
                    expected_na = task_name == "image_cls"
                    self.assertEqual(bool(res["extra"].get("not_applicable")), expected_na)
                else:
                    self.assertGreaterEqual(res["human_cost"], len(seed_labels))
                if res["method"] == "B1" and label_mode == LabelMode.MULTI_LABEL:
                    # Verify B1 supports multi-label clusters without crashing and can assign multiple labels.
                    all_b1_labels = [len(a.labels) for a in res["assignments"].values()]
                    self.assertTrue(all(cnt >= 1 for cnt in all_b1_labels))
                    self.assertTrue(any(cnt >= 2 for cnt in all_b1_labels))
                if res["method"] == "B8":
                    self.assertEqual(res["extra"]["n_backbones"], 2)
                    self.assertEqual(res["extra"]["ensemble_mode"], bloom_cfg.ensemble_mode)
                    self.assertFalse(res["extra"]["not_applicable"])
                self.assertIn("selective_risk", res["metrics"])
                self.assertIn("effective_auto_yield", res["metrics"])
                self.assertFalse(math.isnan(res["cost_curve_auc"]))
                for k_name, v_val in res["metrics"].items():
                    self.assertFalse(math.isnan(float(v_val)), msg=f"NaN metric {k_name} in {res['method']}")

    def test_b4_zero_shot_vision_with_class_embeddings_and_encode_text(self) -> None:
        samples, _, gt, synth_imgs = build_synthetic_smoke_dataset(
            task_name="image_cls",
            label_mode=LabelMode.SINGLE_LABEL,
            num_samples=12,
            seed=42,
        )
        backbone = TinySyntheticViT(image_size=32, patch_size=8, embed_dim=64)
        task = ImageClassificationTask(
            label_mode=LabelMode.SINGLE_LABEL,
            backbone=backbone,
            backbone_name="TinySyntheticViT",
            image_size=(32, 32),
            batch_size=6,
            device="cpu",
            amp_dtype="fp32",
            synthetic_images=synth_imgs,
            allow_synthetic_fallback=True,
        )
        emb, sample_ids = task.featurize(samples, synthetic_images=synth_imgs)
        seed_labels = sample_k_seeds(sample_ids, gt, k=2, seed=42)

        runner = BaselineRunner(label_mode=LabelMode.SINGLE_LABEL)
        # 1. Explicit class_embeddings enable zero-shot B4 for vision.
        cls_emb = torch.randn(2, emb.shape[1])
        res_ce = runner.run_baseline(
            "B4",
            embeddings=emb,
            sample_ids=sample_ids,
            ground_truth=gt,
            seed_labels=seed_labels,
            class_embeddings=cls_emb,
            seed=42,
        )
        self.assertEqual(res_ce["human_cost"], 0)
        self.assertFalse(res_ce["extra"]["not_applicable"])

        # 2. Task with encode_text enables zero-shot B4 without explicit class_embeddings.
        class ZeroShotVisionTask:
            task_type = TaskType.IMAGE_CLS

            def encode_text(self, texts: list[str]) -> torch.Tensor:
                return torch.randn(len(texts), emb.shape[1])

        res_et = runner.run_baseline(
            "B4",
            embeddings=emb,
            sample_ids=sample_ids,
            ground_truth=gt,
            seed_labels=seed_labels,
            task=ZeroShotVisionTask(),
            seed=42,
        )
        self.assertEqual(res_et["human_cost"], 0)
        self.assertFalse(res_et["extra"]["not_applicable"])

    def test_b8_ensemble_modes_and_single_backbone_fallback(self) -> None:
        samples, _, gt, synth_imgs = build_synthetic_smoke_dataset(
            task_name="image_cls",
            label_mode=LabelMode.SINGLE_LABEL,
            num_samples=12,
            seed=42,
        )
        bb1 = TinySyntheticViT(image_size=32, patch_size=8, embed_dim=64)
        bb2 = TinySyntheticViT(image_size=32, patch_size=8, embed_dim=32)
        task = ImageClassificationTask(
            label_mode=LabelMode.SINGLE_LABEL,
            backbone=bb1,
            backbone_name="TinySyntheticViT",
            image_size=(32, 32),
            batch_size=6,
            device="cpu",
            amp_dtype="fp32",
            synthetic_images=synth_imgs,
            allow_synthetic_fallback=True,
        )
        emb1, sample_ids = task.featurize(samples, synthetic_images=synth_imgs)
        emb2, _ = task.featurize(samples, backbone=bb2, use_cache=False, synthetic_images=synth_imgs)
        seed_labels = sample_k_seeds(sample_ids, gt, k=2, seed=42)

        for mode in ("softmax", "vote", "concat"):
            runner = BaselineRunner(
                label_mode=LabelMode.SINGLE_LABEL,
                bloom_cfg=BloomConfig(
                    min_cluster_size=3,
                    audit_sample_size=4,
                    max_rounds=3,
                    ensemble_mode=mode,  # type: ignore[arg-type]
                ),
            )
            res = runner.run_baseline(
                "B8",
                embeddings=emb1,
                sample_ids=sample_ids,
                ground_truth=gt,
                seed_labels=seed_labels,
                ensemble_embeddings=[emb1, emb2],
                ensemble_backbone_names=["TinySyntheticViT_64", "TinySyntheticViT_32"],
                seed=42,
            )
            self.assertEqual(res["extra"]["n_backbones"], 2)
            self.assertEqual(res["extra"]["ensemble_mode"], mode)
            self.assertFalse(res["extra"]["not_applicable"])
            self.assertEqual(set(res["assignments"].keys()), set(sample_ids))

        # Single-backbone fallback when ensemble_embeddings is omitted.
        runner_fb = BaselineRunner(
            label_mode=LabelMode.SINGLE_LABEL,
            bloom_cfg=BloomConfig(min_cluster_size=3, audit_sample_size=4, max_rounds=3),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res_fb = runner_fb.run_baseline(
                "B8",
                embeddings=emb1,
                sample_ids=sample_ids,
                ground_truth=gt,
                seed_labels=seed_labels,
                seed=42,
            )
        self.assertEqual(res_fb["extra"]["n_backbones"], 1)
        self.assertTrue(res_fb["extra"]["not_applicable"])
        self.assertTrue(any("requires >= 2 backbones" in str(w.message) for w in caught))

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
        bb2 = TinySyntheticViT(image_size=32, patch_size=8, embed_dim=32)
        emb2, _ = task.featurize(samples, backbone=bb2, use_cache=False, synthetic_images=synth_imgs)
        seed_labels = sample_k_seeds(sample_ids, gt, k=2, seed=42)

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            df = run_ablation(
                embeddings=emb,
                sample_ids=sample_ids,
                ground_truth=gt,
                seed_labels=seed_labels,
                task_name="image_cls",
                label_mode=LabelMode.SINGLE_LABEL,
                bloom_cfg=BloomConfig(min_cluster_size=3, audit_sample_size=4, max_rounds=3),
                ensemble_embeddings=[emb, emb2],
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
            "ensemble_mode",
            "ensemble_temperature",
            "rollback_mode",
            "adaptive_cluster_size",
            "probe_weight_max",
        }
        self.assertFalse(df.empty)
        self.assertTrue(expected_factors.issubset(set(df["factor"].unique())))
        for col in (
            "accuracy",
            "macro_f1",
            "coverage",
            "selective_risk",
            "effective_auto_yield",
            "human_cost",
            "cost_curve_auc",
        ):
            self.assertIn(col, df.columns)
        ens_rows = df[df["factor"] == "ensemble_mode"]
        self.assertTrue((ens_rows["n_backbones"] == 2).all())

    def test_run_benchmark_smoke_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            out_dir = tmp_path / "Results"
            assets_dir = tmp_path / "Assets"

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = run_benchmark(
                    task_name="image_cls",
                    label_mode=LabelMode.SINGLE_LABEL,
                    output_dir=out_dir,
                    assets_dir=assets_dir,
                    smoke_test=True,
                )
            self.assertTrue(res["is_synthetic_smoke"])
            self.assertEqual(res["mode"], "synthetic_smoke")
            self.assertEqual(res["dataset"], "synthetic")
            self.assertIn("cifar10", res["configured_datasets"]["vision"])
            self.assertIn("ag_news", res["configured_datasets"]["text"])
            self.assertTrue(any("SYNTHETIC SMOKE-TEST" in str(w.message) for w in caught))
            self.assertEqual(len(res["raw_df"]), len(SUPPORTED_BASELINES))
            self.assertIn("dataset", res["raw_df"].columns)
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
            self.assertIn("SYNTHETIC SMOKE-TEST", proc.stderr)
            cli_payload = json.loads(proc.stdout)
            self.assertTrue(cli_payload["is_synthetic_smoke"])
            self.assertEqual(cli_payload["mode"], "synthetic_smoke")
            self.assertTrue((cli_out / "benchmark_summary.csv").exists())
            self.assertTrue((cli_assets / "benchmark_comparison.png").exists())

    def test_run_benchmark_real_dataset_spec_and_backbone_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            img_dir = tmp_path / "fake_cifar"
            img_dir.mkdir(parents=True, exist_ok=True)
            samples: list[SampleRecord] = []
            gt: dict[str, list[str]] = {}
            rng = np.random.default_rng(42)
            for idx in range(12):
                cls_name = "airplane" if idx < 6 else "ship"
                val = 220 if idx < 6 else 35
                arr = np.clip(val + rng.integers(-15, 16, size=(32, 32, 3)), 0, 255).astype(np.uint8)
                p = img_dir / f"img_{idx:02d}.png"
                Image.fromarray(arr).save(p)
                sid = f"cifar_{idx:02d}"
                samples.append(SampleRecord(id=sid, uri_or_text=str(p), modality="image", split="test"))
                gt[sid] = [cls_name]

            with patch("Benchmark.run_benchmark.import_hf_dataset", return_value=(samples, gt)) as mock_hf:
                res = run_benchmark(
                    task_name="image_cls",
                    label_mode=LabelMode.SINGLE_LABEL,
                    dataset="cifar10",
                    backbone_name="TinySyntheticViT",
                    k_seeds_list=[2],
                    random_seeds=[42],
                    baselines=["B0", "B1", "B7"],
                    run_ablation_study=False,
                    output_dir=tmp_path / "RealResults",
                    assets_dir=tmp_path / "RealAssets",
                    smoke_test=False,
                    num_samples=12,
                )

            mock_hf.assert_called_once()
            call_kwargs = mock_hf.call_args.kwargs
            self.assertEqual(call_kwargs["image_col"], "img")
            self.assertEqual(call_kwargs["label_col"], "label")
            self.assertFalse(res["is_synthetic_smoke"])
            self.assertEqual(res["mode"], "real_benchmark")
            self.assertEqual(res["dataset"], "cifar10")
            self.assertEqual(res["backbone"], "TinySyntheticViT")
            self.assertEqual(list(res["raw_df"]["dataset"].unique()), ["cifar10"])
            self.assertEqual(list(res["raw_df"]["backbone"].unique()), ["TinySyntheticViT"])

    def test_load_benchmark_dataset_tabular_and_banking77_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            csv_path = tmp_path / "local_text.csv"
            csv_path.write_text(
                "sentence,target\n"
                "hello world,pos\n"
                "bad service,neg\n"
                "great app,pos\n"
                "broken flow,neg\n",
                encoding="utf-8",
            )
            samples, gt, synth, ds_label = _load_benchmark_dataset(
                str(csv_path),
                task_name="text_cls",
                label_mode=LabelMode.SINGLE_LABEL,
                max_samples=None,
                seed=42,
            )
            self.assertIsNone(synth)
            self.assertEqual(ds_label, str(csv_path))
            self.assertEqual(len(samples), 4)
            self.assertEqual(gt["row_0"], ["pos"])
            self.assertEqual(gt["row_1"], ["neg"])

            fake_samples = [
                SampleRecord(id=f"b_{i}", uri_or_text=f"txt {i}", modality="text", split="test")
                for i in range(4)
            ]
            fake_gt = {f"b_{i}": ["card_arrival" if i < 2 else "lost_or_stolen_card"] for i in range(4)}

            seen_calls: list[tuple[str, dict[str, Any]]] = []

            def _fake_import_hf(hf_id: str, **kwargs: Any) -> tuple[list[SampleRecord], dict[str, list[str]]]:
                seen_calls.append((hf_id, kwargs))
                if hf_id == "PolyAI/banking77":
                    raise RuntimeError("dataset script unsupported")
                return fake_samples, fake_gt

            with patch("Benchmark.run_benchmark.import_hf_dataset", side_effect=_fake_import_hf):
                loaded_samples, loaded_gt, _, _ = _load_benchmark_dataset(
                    "banking77",
                    task_name="text_cls",
                    label_mode=LabelMode.SINGLE_LABEL,
                    max_samples=4,
                    seed=77,
                    cache_dir=tmp_path / "hf_cache" / "banking77",
                )

            self.assertEqual(len(loaded_samples), 4)
            self.assertEqual(len(loaded_gt), 4)
            self.assertEqual(len(seen_calls), 2)
            self.assertEqual(seen_calls[0][0], "PolyAI/banking77")
            self.assertEqual(seen_calls[0][1]["label_col"], "label")
            self.assertEqual(seen_calls[1][0], "mteb/banking77")
            self.assertEqual(seen_calls[1][1]["label_col"], "label_text")
            self.assertEqual(seen_calls[1][1]["seed"], 77)
            self.assertTrue(str(seen_calls[1][1]["cache_dir"]).endswith("mteb__banking77__test"))

    def test_infer_vision_image_size_prefers_224_for_dynamic_dinov2(self) -> None:
        class _FakePatchEmbed:
            def __init__(self, patch_size: int, dynamic_img_size: bool) -> None:
                self.patch_size = (patch_size, patch_size)
                self.dynamic_img_size = dynamic_img_size

        class _FakeTimmInner:
            def __init__(self, patch_size: int, dynamic_img_size: bool, input_hw: int) -> None:
                self.patch_embed = _FakePatchEmbed(patch_size, dynamic_img_size)
                self.default_cfg = {"input_size": (3, input_hw, input_hw)}

        class _FakeBackbone:
            def __init__(self, patch_size: int, dynamic_img_size: bool, input_hw: int) -> None:
                self.patch_size = patch_size
                self.model = _FakeTimmInner(patch_size, dynamic_img_size, input_hw)

        dino_dynamic = _FakeBackbone(patch_size=14, dynamic_img_size=True, input_hw=518)
        self.assertEqual(_infer_vision_image_size(dino_dynamic, preferred_size=224), (224, 224))

        fixed_vit = _FakeBackbone(patch_size=16, dynamic_img_size=False, input_hw=384)
        self.assertEqual(_infer_vision_image_size(fixed_vit, preferred_size=224), (384, 384))

    def test_ablation_anchor_seeds_false_uses_bloom_engine_and_multilabel_force_assign(self) -> None:
        samples, _, gt, synth_imgs = build_synthetic_smoke_dataset(
            task_name="image_cls",
            label_mode=LabelMode.SINGLE_LABEL,
            num_samples=12,
            seed=42,
        )
        backbone = TinySyntheticViT(image_size=32, patch_size=8, embed_dim=64)
        task = ImageClassificationTask(
            label_mode=LabelMode.SINGLE_LABEL,
            backbone=backbone,
            backbone_name="TinySyntheticViT",
            image_size=(32, 32),
            batch_size=6,
            device="cpu",
            amp_dtype="fp32",
            synthetic_images=synth_imgs,
            allow_synthetic_fallback=True,
        )
        emb, sample_ids = task.featurize(samples, synthetic_images=synth_imgs)
        seed_labels = sample_k_seeds(sample_ids, gt, k=2, seed=42)

        seen_anchor_flags: list[bool] = []
        from Sproutly.Engine.bloom_loop import BloomEngine as RealBloomEngine

        class _SpyBloomEngine(RealBloomEngine):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                seen_anchor_flags.append(bool(self.config.anchor_seeds))

        with patch("Benchmark.ablation.BloomEngine", _SpyBloomEngine):
            df = run_ablation(
                embeddings=emb,
                sample_ids=sample_ids,
                ground_truth=gt,
                seed_labels=seed_labels,
                task_name="image_cls",
                label_mode=LabelMode.SINGLE_LABEL,
                bloom_cfg=BloomConfig(min_cluster_size=3, audit_sample_size=4, max_rounds=2),
                ablation_grid={"anchor_seeds": [True, False]},
                smoke_test=False,
            )

        self.assertEqual(seen_anchor_flags, [True, False])
        self.assertEqual(len(df), 2)

        # _force_assign_unknowns in MULTI_LABEL mode must not select all >= 0.0 classes.
        classes = ["c0", "c1", "c2", "c3"]
        forced_emb = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.95, 0.20, 0.15, 0.10],
            ],
            dtype=torch.float32,
        )
        forced_ids = ["s0", "s1", "s2", "s3", "u0"]
        forced_seeds = {"s0": ["c0"], "s1": ["c1"], "s2": ["c2"], "s3": ["c3"]}
        init_assign = {
            sid: LabelAssignment(
                sample_id=sid,
                labels=list(forced_seeds.get(sid, [])),
                source="seed" if sid in forced_seeds else "unknown",
                round_idx=0,
                confidence=1.0 if sid in forced_seeds else 0.0,
                status="seed" if sid in forced_seeds else "unknown",
            )
            for sid in forced_ids
        }
        forced_out = _force_assign_unknowns(
            init_assign,
            forced_emb,
            forced_ids,
            forced_seeds,
            classes,
            LabelMode.MULTI_LABEL,
        )
        self.assertEqual(forced_out["u0"].labels, ["c0"])

    def test_b3_b4_multilabel_and_clone_detaches_tokenizer(self) -> None:
        classes = ["c0", "c1", "c2", "c3"]
        emb = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.7071, 0.7071, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.7071, 0.7071, 0.05, 0.05],
            ],
            dtype=torch.float32,
        )
        sids = ["s0", "s1", "s2", "s3", "q0"]
        seeds = {
            "s0": ["c0", "c1"],
            "s1": ["c0", "c1"],
            "s2": ["c2"],
            "s3": ["c3"],
        }
        gt = {**seeds, "q0": ["c0", "c1"]}

        probs_ml = _label_spreading_probs(
            emb, sids, seeds, classes, label_mode=LabelMode.MULTI_LABEL
        )
        # One-vs-rest probabilities for q0 should allow both c0 and c1 > 0.5 (row sum > 1.0).
        self.assertGreater(float(probs_ml[4, 0].item()), 0.5)
        self.assertGreater(float(probs_ml[4, 1].item()), 0.5)
        self.assertLess(float(probs_ml[4, 2].item()), 0.5)

        runner_ml = BaselineRunner(label_mode=LabelMode.MULTI_LABEL)
        res_b3 = runner_ml.run_baseline(
            "B3",
            embeddings=emb,
            sample_ids=sids,
            ground_truth=gt,
            seed_labels=seeds,
            seed=42,
        )
        self.assertEqual(set(res_b3["assignments"]["q0"].labels), {"c0", "c1"})

        # B4 multi-label: x0 has positive cosine on c1/c2/c3 too, must only pick c0.
        cls_emb = torch.eye(4, dtype=torch.float32)
        b4_emb = torch.tensor(
            [
                [0.95, 0.20, 0.15, 0.10],
                [0.10, 0.90, 0.05, 0.05],
                [0.05, 0.05, 0.90, 0.05],
                [0.05, 0.05, 0.05, 0.90],
            ],
            dtype=torch.float32,
        )
        b4_gt = {"x0": ["c0"], "x1": ["c1"], "x2": ["c2"], "x3": ["c3"]}
        res_b4 = runner_ml.run_baseline(
            "B4",
            embeddings=b4_emb,
            sample_ids=["x0", "x1", "x2", "x3"],
            ground_truth=b4_gt,
            seed_labels={},
            class_embeddings=cls_emb,
            seed=42,
        )
        self.assertEqual(res_b4["assignments"]["x0"].labels, ["c0"])

    def test_tfidf_timing_explicit_config_error_and_cost_curve_auc(self) -> None:
        if HAS_SKLEARN:
            tfidf_model: torch.nn.Module = TfidfSvdTextBackbone(max_features=100, n_components=8)
        else:
            class _StubTextListBackbone(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.embed_dim = 8
                    self._is_fitted = False

                def fit(self, texts: list[str]) -> "_StubTextListBackbone":
                    self._is_fitted = True
                    return self

                def forward(self, texts: list[str]) -> torch.Tensor:
                    if not self._is_fitted:
                        raise RuntimeError("must fit first")
                    return torch.ones((len(texts), self.embed_dim), dtype=torch.float32)

            tfidf_model = _StubTextListBackbone()

        stats = measure_step_latency_and_vram(
            tfidf_model,
            ["apple banana orange", "car truck bus", "apple fruit", "highway truck"],
            device="cpu",
            amp_dtype="fp32",
            warmup_steps=1,
            num_iters=2,
        )
        self.assertGreater(stats["infer_latency_ms"], 0.0)
        self.assertEqual(stats["peak_vram_mb"], 0.0)

        with self.assertRaises(FileNotFoundError):
            _load_optional_yaml("/tmp/nonexistent_sproutly_config_12345.yaml", required=True)

        # Common cost domain: B1 (0 extra queries) must use final accuracy at seed cost, not 0.5*(seed+final).
        samples, _, gt, synth_imgs = build_synthetic_smoke_dataset(
            task_name="image_cls",
            label_mode=LabelMode.SINGLE_LABEL,
            num_samples=12,
            seed=42,
        )
        backbone = TinySyntheticViT(image_size=32, patch_size=8, embed_dim=64)
        task = ImageClassificationTask(
            label_mode=LabelMode.SINGLE_LABEL,
            backbone=backbone,
            backbone_name="TinySyntheticViT",
            image_size=(32, 32),
            batch_size=6,
            device="cpu",
            amp_dtype="fp32",
            synthetic_images=synth_imgs,
            allow_synthetic_fallback=True,
        )
        emb, sample_ids = task.featurize(samples, synthetic_images=synth_imgs)
        seed_labels = sample_k_seeds(sample_ids, gt, k=2, seed=42)
        runner = BaselineRunner(
            label_mode=LabelMode.SINGLE_LABEL,
            bloom_cfg=BloomConfig(min_cluster_size=3, audit_sample_size=4, max_rounds=2),
        )
        b1_solo = runner.run_baseline(
            "B1",
            embeddings=emb,
            sample_ids=sample_ids,
            ground_truth=gt,
            seed_labels=seed_labels,
            seed=42,
        )
        self.assertAlmostEqual(b1_solo["cost_curve_auc"], float(b1_solo["metrics"]["accuracy"]), places=6)

        all_res = runner.run_all(
            embeddings=emb,
            sample_ids=sample_ids,
            ground_truth=gt,
            seed_labels=seed_labels,
            baselines=["B1", "B7"],
            seed=42,
        )
        b7_res = next(r for r in all_res if r["method"] == "B7")
        self.assertGreaterEqual(len(b7_res["extra"]["cost_curve_costs"]), len(b7_res["rounds"]) + 1)

    def test_run_benchmark_sample_fraction_cli_flags_and_out_of_repo_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            out_dir = tmp_path / "OutResults"
            assets_dir = tmp_path / "OutAssets"
            external_cache = tmp_path / "external_cache" / "hf_datasets"

            img_dir = tmp_path / "fake_cifar_imgs"
            img_dir.mkdir(parents=True, exist_ok=True)
            samples: list[SampleRecord] = []
            gt: dict[str, list[str]] = {}
            rng = np.random.default_rng(123)
            for idx in range(12):
                cls_name = "airplane" if idx < 6 else "ship"
                val = 210 if idx < 6 else 40
                arr = np.clip(val + rng.integers(-10, 11, size=(32, 32, 3)), 0, 255).astype(np.uint8)
                p = img_dir / f"img_{idx:02d}.png"
                Image.fromarray(arr).save(p)
                sid = f"c_{idx:02d}"
                samples.append(SampleRecord(id=sid, uri_or_text=str(p), modality="image", split="test"))
                gt[sid] = [cls_name]

            with (
                patch("Benchmark.run_benchmark.default_hf_cache_dir", return_value=external_cache) as mock_cache_dir,
                patch("Benchmark.run_benchmark.import_hf_dataset", return_value=(samples, gt)) as mock_hf,
            ):
                res = run_benchmark(
                    task_name="image_cls",
                    label_mode=LabelMode.SINGLE_LABEL,
                    dataset="cifar10",
                    backbone_name="TinySyntheticViT",
                    k_seeds_list=[2],
                    random_seeds=[42],
                    baselines=["B0", "B1"],
                    run_ablation_study=False,
                    output_dir=out_dir,
                    assets_dir=assets_dir,
                    smoke_test=False,
                    sample_fraction=0.55,
                    batch_size=4,
                    image_size=32,
                    ensemble_mode="vote",
                    ensemble_temperature=0.15,
                )

            mock_cache_dir.assert_called_with("hf_datasets")
            mock_hf.assert_called_once()
            hf_kwargs = mock_hf.call_args.kwargs
            self.assertAlmostEqual(float(hf_kwargs["sample_fraction"]), 0.55, places=6)
            self.assertTrue(bool(hf_kwargs["stratified"]))
            self.assertTrue(str(hf_kwargs["cache_dir"]).startswith(str(external_cache)))
            self.assertFalse((out_dir / "hf_cache").exists())
            self.assertEqual(len(res["raw_df"]), 2)

            # Verify local tabular stratified sampling with sample_fraction.
            csv_path = tmp_path / "local_frac.csv"
            rows = ["sentence,target"]
            for i in range(20):
                rows.append(f"sample text {i},{'pos' if i % 2 == 0 else 'neg'}")
            csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
            frac_samples, frac_gt, _, _ = _load_benchmark_dataset(
                str(csv_path),
                task_name="text_cls",
                label_mode=LabelMode.SINGLE_LABEL,
                max_samples=None,
                seed=42,
                sample_fraction=0.55,
            )
            self.assertEqual(len(frac_samples), 11)
            self.assertEqual({v[0] for v in frac_gt.values()}, {"pos", "neg"})

            # Verify CLI parser and main() forward new flags properly.
            cli_out = tmp_path / "CliOut"
            cli_assets = tmp_path / "CliAssets"
            parsed = build_parser().parse_args(
                [
                    "--smoke-test",
                    "--sample-fraction",
                    "0.55",
                    "--random-seeds",
                    "42",
                    "--k-seeds",
                    "2",
                    "--baselines",
                    "B0,B1",
                    "--batch-size",
                    "4",
                    "--image-size",
                    "32",
                    "--max-length",
                    "64",
                    "--ensemble-backbones",
                    "TinySyntheticViT,TinySyntheticViT_32",
                    "--ensemble-mode",
                    "vote",
                    "--ensemble-temperature",
                    "0.15",
                    "--no-ablation",
                    "--output-dir",
                    str(cli_out),
                    "--assets-dir",
                    str(cli_assets),
                ]
            )
            self.assertAlmostEqual(parsed.sample_fraction, 0.55, places=6)
            self.assertEqual(parsed.random_seeds, "42")
            self.assertEqual(parsed.k_seeds, "2")
            self.assertEqual(parsed.baselines, "B0,B1")
            self.assertEqual(parsed.batch_size, 4)
            self.assertEqual(parsed.image_size, 32)
            self.assertEqual(parsed.max_length, 64)
            self.assertEqual(parsed.ensemble_backbones, "TinySyntheticViT,TinySyntheticViT_32")
            self.assertEqual(parsed.ensemble_mode, "vote")
            self.assertAlmostEqual(parsed.ensemble_temperature, 0.15, places=6)

            cli_res = benchmark_main(
                [
                    "--smoke-test",
                    "--random-seeds",
                    "42",
                    "--k-seeds",
                    "2",
                    "--baselines",
                    "B0,B1,B8",
                    "--batch-size",
                    "4",
                    "--image-size",
                    "32",
                    "--ensemble-mode",
                    "vote",
                    "--ensemble-temperature",
                    "0.15",
                    "--no-ablation",
                    "--output-dir",
                    str(cli_out),
                    "--assets-dir",
                    str(cli_assets),
                ]
            )
            self.assertFalse((cli_out / "hf_cache").exists())
            self.assertEqual(len(cli_res["raw_df"]), 3)

    def test_run_benchmark_filtered_dataset_fallback_amp_dtype_and_sanitized_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            external_cache = tmp_path / "external_cache" / "hf_datasets"

            img_dir = tmp_path / "filtered_imgs"
            img_dir.mkdir(parents=True, exist_ok=True)
            samples: list[SampleRecord] = []
            gt: dict[str, list[str]] = {}
            rng = np.random.default_rng(7)
            for idx in range(10):
                cls_name = "cat" if idx < 5 else "dog"
                val = 200 if idx < 5 else 50
                arr = np.clip(val + rng.integers(-8, 9, size=(32, 32, 3)), 0, 255).astype(np.uint8)
                p = img_dir / f"f_{idx:02d}.png"
                Image.fromarray(arr).save(p)
                sid = f"flt_{idx:02d}"
                samples.append(SampleRecord(id=sid, uri_or_text=str(p), modality="image", split="train"))
                gt[sid] = [cls_name]

            # 1. Filtered dataset exists on HF -> loads directly from HF Dataset repo and applies amp_dtype="fp32".
            out_hit = tmp_path / "OutHit"
            assets_hit = tmp_path / "AssetsHit"
            captured_hub_inits: list[dict[str, Any]] = []
            captured_timing_amp: list[str] = []

            class _FakeHubHit:
                def __init__(self, **kwargs: Any) -> None:
                    captured_hub_inits.append(kwargs)

                def has_filtered_dataset(self, subset: str = "default", split: str = "train") -> bool:
                    return subset == "image_cls" and split == "train"

            real_measure = measure_step_latency_and_vram

            def _spy_measure(*args: Any, **kwargs: Any) -> dict[str, float]:
                captured_timing_amp.append(str(kwargs.get("amp_dtype")))
                return real_measure(*args, **kwargs)

            fake_hw = HardwareProfile(
                device="cpu",
                gpu_name=None,
                vram_gb=0.0,
                ram_gb=16.0,
                cpu_count=4,
                recommended_preset="cpu_only",
                batch_size=16,
                num_workers=0,
                amp_dtype="bf16",
            )
            with (
                patch("Benchmark.run_benchmark.detect_hardware", return_value=fake_hw),
                patch("Benchmark.run_benchmark.HFHubManager", side_effect=lambda **kw: _FakeHubHit(**kw)),
                patch("Benchmark.run_benchmark.get_hf_token", return_value="hf_test_secret_token"),
                patch("Benchmark.run_benchmark.default_hf_cache_dir", return_value=external_cache),
                patch("Benchmark.run_benchmark.import_hf_dataset", return_value=(samples, gt)) as mock_hf_hit,
                patch("Benchmark.run_benchmark.measure_step_latency_and_vram", side_effect=_spy_measure),
            ):
                res_hit = run_benchmark(
                    task_name="image_cls",
                    label_mode=LabelMode.SINGLE_LABEL,
                    dataset="cifar10",
                    backbone_name="TinySyntheticViT",
                    k_seeds_list=[2],
                    random_seeds=[42],
                    baselines=["B0"],
                    run_ablation_study=False,
                    output_dir=out_hit,
                    assets_dir=assets_hit,
                    smoke_test=False,
                    batch_size=4,
                    image_size=32,
                    amp_dtype="fp32",
                    hf_dataset_repo_id="org/filtered-ds",
                    hf_dataset_split="train",
                    hf_secret_name="MY_HF_SECRET",
                    use_filtered_dataset=True,
                )

            self.assertEqual(len(captured_hub_inits), 1)
            self.assertEqual(captured_hub_inits[0]["repo_id"], "org/filtered-ds")
            self.assertEqual(captured_hub_inits[0]["secret_name"], "MY_HF_SECRET")
            self.assertEqual(captured_hub_inits[0]["repo_type"], "dataset")
            mock_hf_hit.assert_called_once()
            self.assertEqual(mock_hf_hit.call_args.args[0], "org/filtered-ds")
            self.assertEqual(mock_hf_hit.call_args.kwargs["subset"], "image_cls")
            self.assertEqual(mock_hf_hit.call_args.kwargs["split"], "train")
            self.assertEqual(mock_hf_hit.call_args.kwargs["token"], "hf_test_secret_token")
            self.assertIsNone(mock_hf_hit.call_args.kwargs["sample_fraction"])
            self.assertEqual(captured_timing_amp, ["fp32"])
            self.assertEqual(res_hit["raw_df"]["dataset"].tolist(), ["org/filtered-ds:image_cls"])

            # 2. Filtered dataset absent on HF -> warns, falls back to original ds_item, and sanitizes slash in ds_item.
            out_miss = tmp_path / "OutMiss"
            assets_miss = tmp_path / "AssetsMiss"

            class _FakeHubMiss:
                def __init__(self, **kwargs: Any) -> None:
                    self.kwargs = kwargs

                def has_filtered_dataset(self, subset: str = "default", split: str = "train") -> bool:
                    return False

            with (
                patch("Benchmark.run_benchmark.HFHubManager", side_effect=lambda **kw: _FakeHubMiss(**kw)),
                patch("Benchmark.run_benchmark.default_hf_cache_dir", return_value=external_cache),
                patch("Benchmark.run_benchmark.import_hf_dataset", return_value=(samples, gt)) as mock_hf_miss,
                warnings.catch_warnings(record=True) as caught_warnings,
            ):
                warnings.simplefilter("always")
                res_miss = run_benchmark(
                    task_name="image_cls",
                    label_mode=LabelMode.SINGLE_LABEL,
                    dataset="org/raw-dataset",
                    backbone_name="TinySyntheticViT",
                    k_seeds_list=[2],
                    random_seeds=[42],
                    baselines=["B0"],
                    run_ablation_study=False,
                    output_dir=out_miss,
                    assets_dir=assets_miss,
                    smoke_test=False,
                    batch_size=4,
                    image_size=32,
                    amp_dtype="fp32",
                    hf_dataset_repo_id="org/filtered-ds",
                    hf_dataset_subset="custom_sub",
                    hf_dataset_split="validation",
                    use_filtered_dataset=True,
                )

            self.assertTrue(
                any("falling back to 'org/raw-dataset'" in str(w.message) for w in caught_warnings)
            )
            mock_hf_miss.assert_called_once()
            self.assertEqual(mock_hf_miss.call_args.args[0], "org/raw-dataset")
            miss_cache_dir = Path(mock_hf_miss.call_args.kwargs["cache_dir"])
            self.assertEqual(miss_cache_dir.parent.name, "org_raw-dataset")
            self.assertEqual(res_miss["raw_df"]["dataset"].tolist(), ["org/raw-dataset"])

            # 3. Verify CLI parser and main() forward the new flags.
            parsed = build_parser().parse_args(
                [
                    "--smoke-test",
                    "--amp-dtype",
                    "fp32",
                    "--hf-dataset-repo-id",
                    "org/filtered-ds",
                    "--hf-dataset-subset",
                    "image_cls",
                    "--hf-dataset-split",
                    "train",
                    "--hf-secret-name",
                    "CUSTOM_HF_TOKEN",
                    "--use-filtered-dataset",
                ]
            )
            self.assertEqual(parsed.amp_dtype, "fp32")
            self.assertEqual(parsed.hf_dataset_repo_id, "org/filtered-ds")
            self.assertEqual(parsed.hf_dataset_subset, "image_cls")
            self.assertEqual(parsed.hf_dataset_split, "train")
            self.assertEqual(parsed.hf_secret_name, "CUSTOM_HF_TOKEN")
            self.assertTrue(parsed.use_filtered_dataset)

            cli_out = tmp_path / "CliFilteredOut"
            cli_assets = tmp_path / "CliFilteredAssets"
            with patch("Benchmark.run_benchmark.run_benchmark", return_value=res_hit) as mock_run_bench:
                benchmark_main(
                    [
                        "--task",
                        "image_cls",
                        "--dataset",
                        "cifar10",
                        "--amp-dtype",
                        "fp32",
                        "--hf-dataset-repo-id",
                        "org/filtered-ds",
                        "--hf-dataset-subset",
                        "image_cls",
                        "--hf-dataset-split",
                        "train",
                        "--hf-secret-name",
                        "CUSTOM_HF_TOKEN",
                        "--use-filtered-dataset",
                        "--no-ablation",
                        "--output-dir",
                        str(cli_out),
                        "--assets-dir",
                        str(cli_assets),
                    ]
                )
            mock_run_bench.assert_called_once()
            rb_kwargs = mock_run_bench.call_args.kwargs
            self.assertEqual(rb_kwargs["amp_dtype"], "fp32")
            self.assertEqual(rb_kwargs["hf_dataset_repo_id"], "org/filtered-ds")
            self.assertEqual(rb_kwargs["hf_dataset_subset"], "image_cls")
            self.assertEqual(rb_kwargs["hf_dataset_split"], "train")
            self.assertEqual(rb_kwargs["hf_secret_name"], "CUSTOM_HF_TOKEN")
            self.assertTrue(rb_kwargs["use_filtered_dataset"])

    def test_run_all_excludes_not_applicable_b4_from_auc_domain(self) -> None:
        samples, _, gt, synth_imgs = build_synthetic_smoke_dataset(
            task_name="image_cls",
            label_mode=LabelMode.SINGLE_LABEL,
            num_samples=12,
            seed=42,
        )
        backbone = TinySyntheticViT(image_size=32, patch_size=8, embed_dim=64)
        task = ImageClassificationTask(
            label_mode=LabelMode.SINGLE_LABEL,
            backbone=backbone,
            backbone_name="TinySyntheticViT",
            image_size=(32, 32),
            batch_size=6,
            device="cpu",
            amp_dtype="fp32",
            synthetic_images=synth_imgs,
            allow_synthetic_fallback=True,
        )
        emb, sample_ids = task.featurize(samples, synthetic_images=synth_imgs)
        seed_labels = sample_k_seeds(sample_ids, gt, k=2, seed=42)
        runner = BaselineRunner(
            label_mode=LabelMode.SINGLE_LABEL,
            bloom_cfg=BloomConfig(min_cluster_size=3, audit_sample_size=4, max_rounds=2),
        )

        # Case 1: Only static methods + not_applicable B4 -> domain_min must stay at len(seed_labels), not 0.
        res_static = runner.run_all(
            embeddings=emb,
            sample_ids=sample_ids,
            ground_truth=gt,
            seed_labels=seed_labels,
            baselines=["B1", "B2", "B4"],
            task=task,
            seed=42,
        )
        by_method_static = {r["method"]: r for r in res_static}
        self.assertTrue(by_method_static["B4"]["extra"]["not_applicable"])
        self.assertEqual(by_method_static["B4"]["cost_curve_auc"], 0.0)
        self.assertTrue(math.isfinite(by_method_static["B4"]["cost_curve_auc"]))
        self.assertAlmostEqual(
            by_method_static["B1"]["cost_curve_auc"],
            float(by_method_static["B1"]["metrics"]["accuracy"]),
            places=6,
        )

        # Case 2: Adding not_applicable B4 must not alter B1/B7 normalized Cost-Curve AUC.
        res_without_b4 = runner.run_all(
            embeddings=emb,
            sample_ids=sample_ids,
            ground_truth=gt,
            seed_labels=seed_labels,
            baselines=["B1", "B7"],
            task=task,
            seed=42,
        )
        res_with_b4 = runner.run_all(
            embeddings=emb,
            sample_ids=sample_ids,
            ground_truth=gt,
            seed_labels=seed_labels,
            baselines=["B1", "B4", "B7"],
            task=task,
            seed=42,
        )
        map_no_b4 = {r["method"]: r for r in res_without_b4}
        map_with_b4 = {r["method"]: r for r in res_with_b4}
        self.assertTrue(map_with_b4["B4"]["extra"]["not_applicable"])
        self.assertEqual(map_with_b4["B4"]["cost_curve_auc"], 0.0)
        for m in ("B1", "B7"):
            self.assertAlmostEqual(
                map_with_b4[m]["cost_curve_auc"],
                map_no_b4[m]["cost_curve_auc"],
                places=6,
            )

        # Case 3: When all baselines are not_applicable, fallback avoids empty domain error.
        res_only_b4 = runner.run_all(
            embeddings=emb,
            sample_ids=sample_ids,
            ground_truth=gt,
            seed_labels=seed_labels,
            baselines=["B4"],
            task=task,
            seed=42,
        )
        self.assertEqual(res_only_b4[0]["cost_curve_auc"], 0.0)

    def test_baseline_runner_b7_anisotropic_distribution_with_bloom_yaml(self) -> None:
        # Simulate DINOv2 / MiniLM anisotropic cone with shared offset across 4 classes.
        gen = torch.Generator().manual_seed(42)
        num_classes = 4
        samples_per_class = 25
        dim = 128

        shared_offset = torch.zeros(dim, dtype=torch.float32)
        shared_offset[:8] = 0.55
        class_dirs = torch.zeros((num_classes, dim), dtype=torch.float32)
        for c in range(num_classes):
            class_dirs[c, 8 + c * 8 : 8 + (c + 1) * 8] = 0.55

        vecs: list[torch.Tensor] = []
        sample_ids: list[str] = []
        gt: dict[str, list[str]] = {}
        for c in range(num_classes):
            cls_name = f"cls_{c}"
            for j in range(samples_per_class):
                sid = f"c{c}_{j}"
                vecs.append(shared_offset + class_dirs[c] + 0.22 * torch.randn(dim, generator=gen))
                sample_ids.append(sid)
                gt[sid] = [cls_name]
        emb = torch.stack(vecs, dim=0)
        seed_labels = sample_k_seeds(sample_ids, gt, k=3, seed=42)

        old_cfg = BloomConfig(
            tau_sim=0.78,
            tau_min=0.55,
            tau_max=0.92,
            tau_margin=0.08,
            rho=0.80,
            eps=0.15,
            max_rounds=8,
            min_cluster_size=5,
            center_embeddings=False,
            auto_calibrate_tau=False,
            probe_mode="blend",
            probe_min_samples_per_class=1,
            audit_sample_size=16,
            audit_ratio=1.0,
            seed=42,
        )
        old_res = BaselineRunner(
            label_mode=LabelMode.SINGLE_LABEL,
            bloom_cfg=old_cfg,
        ).run_baseline(
            "B7",
            embeddings=emb,
            sample_ids=sample_ids,
            ground_truth=gt,
            seed_labels=seed_labels,
            seed=42,
        )

        yaml_cfg = BloomConfig.from_yaml("Configs/bloom.yaml")
        yaml_res = BaselineRunner(
            label_mode=LabelMode.SINGLE_LABEL,
            bloom_cfg=yaml_cfg,
        ).run_baseline(
            "B7",
            embeddings=emb,
            sample_ids=sample_ids,
            ground_truth=gt,
            seed_labels=seed_labels,
            seed=42,
        )

        self.assertGreaterEqual(float(yaml_res["metrics"]["coverage"]), 0.70)
        self.assertGreaterEqual(float(yaml_res["metrics"]["accuracy"]), 0.80)
        self.assertGreater(
            float(yaml_res["metrics"]["coverage"]),
            float(old_res["metrics"]["coverage"]) + 0.30,
        )

    def test_ensemble_flags_eurosat_split_and_config_propagation(self) -> None:
        self.assertEqual(REAL_DATASET_SPECS["eurosat"]["split"], "test")
        self.assertEqual(REAL_DATASET_SPECS["banking77"]["hf_name"], "PolyAI/banking77")
        self.assertIn("mteb/banking77", REAL_DATASET_SPECS["banking77"]["fallback_hf_names"])

        parsed_default = build_parser().parse_args([])
        self.assertIsNone(parsed_default.ensemble_backbones)
        self.assertIsNone(parsed_default.ensemble_mode)
        parsed_ens = build_parser().parse_args(
            ["--ensemble-backbones", "bb1,bb2", "--ensemble-mode", "vote", "--ensemble-temperature", "0.2"]
        )
        self.assertEqual(parsed_ens.ensemble_backbones, "bb1,bb2")
        self.assertEqual(parsed_ens.ensemble_mode, "vote")
        self.assertAlmostEqual(parsed_ens.ensemble_temperature, 0.2, places=6)

        with patch("Benchmark.run_benchmark.run_benchmark") as mock_rb:
            mock_rb.return_value = {
                "hardware": "cpu",
                "mode": "synthetic_smoke",
                "is_synthetic_smoke": True,
                "dataset": "synthetic",
                "backbone": "TinySyntheticViT",
                "raw_df": [],
                "ablation_df": [],
                "timing_vram": {},
                "artifacts": {},
            }
            benchmark_main(["--smoke-test", "--no-ablation", "--ensemble-mode", "concat"])
            self.assertEqual(mock_rb.call_args.kwargs["ensemble_mode"], "concat")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            res = run_benchmark(
                task_name="image_cls",
                baselines=["B0", "B7", "B8"],
                run_ablation_study=False,
                output_dir=tmp_path / "results",
                assets_dir=tmp_path / "assets",
                smoke_test=True,
                num_samples=12,
                k_seeds_list=[2],
                random_seeds=[42],
                ensemble_mode="vote",
            )
            raw_df = res["raw_df"]
            methods = set(raw_df["method"].tolist())
            self.assertEqual(methods, {"B0", "B7", "B8"})
            b8_row = raw_df[raw_df["method"] == "B8"].iloc[0]
            self.assertEqual(int(b8_row["n_backbones"]), 2)
            self.assertEqual(str(b8_row["ensemble_mode"]), "vote")
            self.assertIn("selective_risk", raw_df.columns)
            self.assertIn("effective_auto_yield", raw_df.columns)

        # Verify BaselineRunner propagates audit_error_mode, scoring_mode, and centroid_weight.
        samples, _, gt, synth_imgs = build_synthetic_smoke_dataset(
            task_name="image_cls",
            label_mode=LabelMode.SINGLE_LABEL,
            num_samples=12,
            seed=42,
        )
        backbone = TinySyntheticViT(image_size=32, patch_size=8, embed_dim=64)
        task = ImageClassificationTask(
            label_mode=LabelMode.SINGLE_LABEL,
            backbone=backbone,
            backbone_name="TinySyntheticViT",
            image_size=(32, 32),
            batch_size=6,
            device="cpu",
            amp_dtype="fp32",
            synthetic_images=synth_imgs,
            allow_synthetic_fallback=True,
        )
        emb, sample_ids = task.featurize(samples, synthetic_images=synth_imgs)
        seed_labels = sample_k_seeds(sample_ids, gt, k=2, seed=42)
        cfg = BloomConfig(
            min_cluster_size=3,
            audit_sample_size=4,
            max_rounds=2,
            audit_error_mode="random_only",
            scoring_mode="centroid_max",
            centroid_weight=0.35,
        )

        from Sproutly.Engine.bloom_loop import PrototypeBank as _RealBank
        from Sproutly.Engine.oracle import OracleAuditor as _RealAuditor

        auditor_modes: list[str] = []
        bank_configs: list[tuple[str, float]] = []

        def _spy_auditor(*args: Any, **kwargs: Any) -> _RealAuditor:
            auditor_modes.append(str(kwargs.get("rollback_error_mode")))
            return _RealAuditor(*args, **kwargs)

        class _SpyBank(_RealBank):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                bank_configs.append(
                    (str(kwargs.get("scoring_mode")), float(kwargs.get("centroid_weight")))
                )
                super().__init__(*args, **kwargs)

        with (
            patch("Benchmark.baselines.OracleAuditor", side_effect=_spy_auditor),
            patch("Sproutly.Engine.bloom_loop.PrototypeBank", _SpyBank),
        ):
            BaselineRunner(label_mode=LabelMode.SINGLE_LABEL, bloom_cfg=cfg).run_baseline(
                "B7",
                embeddings=emb,
                sample_ids=sample_ids,
                ground_truth=gt,
                seed_labels=seed_labels,
                seed=42,
            )

        self.assertEqual(auditor_modes, ["random_only"])
        self.assertEqual(bank_configs, [("centroid_max", 0.35)])

    def test_ablation_tau_sweeps_disable_calibration_and_propagate_error_mode(
        self,
    ) -> None:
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

        bloom_cfg = BloomConfig(
            tau_sim=0.78,
            tau_min=0.60,
            tau_max=0.90,
            tau_margin=0.08,
            min_cluster_size=3,
            audit_sample_size=4,
            max_rounds=2,
            auto_calibrate_tau=True,
            calibrate_quantile=0.70,
            audit_error_mode="random_only",
        )

        from Sproutly.Engine.bloom_loop import BloomEngine as _RealBloomEngine
        from Sproutly.Engine.oracle import OracleAuditor as _RealOracleAuditor

        seen_engine_cfgs: list[dict[str, Any]] = []
        seen_round1_params: list[tuple[float, float]] = []
        seen_auditor_modes: list[str] = []

        class _SpyBloomEngine(_RealBloomEngine):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                seen_engine_cfgs.append(
                    {
                        "tau_sim": float(self.config.tau_sim),
                        "tau_min": float(self.config.tau_min),
                        "tau_max": float(self.config.tau_max),
                        "tau_margin": float(self.config.tau_margin),
                        "auto_calibrate_tau": bool(self.config.auto_calibrate_tau),
                    }
                )

            def step_round(self, *args: Any, **kwargs: Any) -> Any:
                round_idx = kwargs.get("round_idx", args[0] if args else None)
                if round_idx == 1:
                    eff_margin = kwargs.get("effective_tau_margin")
                    seen_round1_params.append(
                        (
                            float(kwargs["current_tau_sim"]),
                            float(self.config.tau_margin if eff_margin is None else eff_margin),
                        )
                    )
                return super().step_round(*args, **kwargs)

        def _spy_auditor(*args: Any, **kwargs: Any) -> _RealOracleAuditor:
            seen_auditor_modes.append(str(kwargs.get("rollback_error_mode")))
            return _RealOracleAuditor(*args, **kwargs)

        with (
            patch("Benchmark.ablation.BloomEngine", _SpyBloomEngine),
            patch("Benchmark.ablation.OracleAuditor", side_effect=_spy_auditor),
            patch(
                "Sproutly.Engine.bloom_loop.calibrate_tau_thresholds",
                return_value=(0.7777, 0.0123),
            ) as mock_calibrate,
        ):
            df = run_ablation(
                embeddings=emb,
                sample_ids=sample_ids,
                ground_truth=gt,
                seed_labels=seed_labels,
                task_name="image_cls",
                label_mode=LabelMode.SINGLE_LABEL,
                bloom_cfg=bloom_cfg,
                ablation_grid={
                    "tau_sim": [0.50, 0.96],
                    "tau_margin": [0.02, 0.15],
                    "rho": [0.75],
                },
                seed=42,
                k_seeds=2,
                smoke_test=False,
            )

        # Verify tau_sim and tau_margin sweeps disabled auto_calibrate_tau and kept exact values.
        self.assertEqual(len(seen_engine_cfgs), 5)
        tau_sim_runs = seen_engine_cfgs[:2]
        self.assertEqual([c["tau_sim"] for c in tau_sim_runs], [0.50, 0.96])
        self.assertEqual(tau_sim_runs[0]["tau_min"], 0.50)
        self.assertEqual(tau_sim_runs[1]["tau_max"], 0.96)
        self.assertTrue(all(c["auto_calibrate_tau"] is False for c in tau_sim_runs))

        tau_margin_runs = seen_engine_cfgs[2:4]
        self.assertEqual([c["tau_margin"] for c in tau_margin_runs], [0.02, 0.15])
        self.assertTrue(all(c["auto_calibrate_tau"] is False for c in tau_margin_runs))

        # Only the rho sweep (which kept base_bloom.auto_calibrate_tau=True) called calibrate_tau_thresholds.
        self.assertEqual(mock_calibrate.call_count, 1)
        self.assertTrue(seen_engine_cfgs[4]["auto_calibrate_tau"])
        self.assertEqual(
            seen_round1_params,
            [
                (0.50, 0.08),
                (0.96, 0.08),
                (0.78, 0.02),
                (0.78, 0.15),
                (0.7777, 0.0123),
            ],
        )

        # Verify OracleAuditor received rollback_error_mode=cfg.audit_error_mode.
        self.assertEqual(seen_auditor_modes, ["random_only"] * 5)
        self.assertEqual(set(df["factor"].tolist()), {"tau_sim", "tau_margin", "rho"})

    def test_b4_b7_b8_zero_shot_scores_and_new_ablation_sweeps(self) -> None:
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
        sec_emb = torch.randn_like(emb)
        all_classes = sorted({lbl for lbls in gt.values() for lbl in lbls})
        zs_scores = torch.zeros((len(sample_ids), len(all_classes)), dtype=torch.float32)
        for i, sid in enumerate(sample_ids):
            c_idx = all_classes.index(gt[sid][0])
            zs_scores[i, c_idx] = 0.95
        seed_labels = sample_k_seeds(sample_ids, gt, k=1, seed=42)

        seen_zs_by_method: dict[str, bool] = {}
        from Sproutly.Engine.bloom_loop import BloomEngine as _RealBloomEngine

        class _CaptureZSEngine(_RealBloomEngine):
            def run(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
                n_bb = 1 if isinstance(kwargs.get("embeddings"), torch.Tensor) else len(kwargs.get("embeddings", []))
                method_tag = "B8" if n_bb >= 2 else "B7"
                seen_zs_by_method[method_tag] = kwargs.get("zero_shot_scores") is not None
                return super().run(*args, **kwargs)

        cfg = BloomConfig(min_cluster_size=3, audit_sample_size=4, max_rounds=2)
        runner = BaselineRunner(label_mode=LabelMode.SINGLE_LABEL, bloom_cfg=cfg)
        with patch("Benchmark.baselines.BloomEngine", _CaptureZSEngine):
            res_list = runner.run_all(
                embeddings=emb,
                sample_ids=sample_ids,
                ground_truth=gt,
                seed_labels=seed_labels,
                baselines=("B4", "B7", "B8"),
                zero_shot_embeddings=sec_emb,
                zero_shot_scores=zs_scores,
                ensemble_embeddings=[emb, sec_emb],
                ensemble_backbone_names=["TinySyntheticViT", "TinySyntheticViT_32"],
                seed=42,
            )

        res_map = {r["method"]: r for r in res_list}
        self.assertFalse(res_map["B4"]["extra"]["not_applicable"])
        self.assertGreater(res_map["B4"]["metrics"]["accuracy"], 0.9)
        self.assertFalse(seen_zs_by_method["B7"])
        self.assertTrue(seen_zs_by_method["B8"])

        ablation_df = run_ablation(
            embeddings=emb,
            sample_ids=sample_ids,
            ground_truth=gt,
            seed_labels=seed_labels,
            task_name="image_cls",
            label_mode=LabelMode.SINGLE_LABEL,
            bloom_cfg=cfg,
            ablation_grid={
                "adaptive_ensemble_weights": [False, True],
                "zero_shot_prior_weight": [0.0, 0.35],
            },
            ensemble_embeddings=[emb, sec_emb],
            zero_shot_scores=zs_scores,
            seed=42,
            k_seeds=1,
            smoke_test=False,
        )
        self.assertEqual(
            set(ablation_df["factor"].tolist()),
            {"adaptive_ensemble_weights", "zero_shot_prior_weight"},
        )

    def test_per_method_vram_clip_default_and_plot_legend(self) -> None:
        import pandas as pd
        from Benchmark.run_benchmark import _DEFAULT_ENSEMBLE_BACKBONES
        from Sproutly.Utils.visualize import plot_benchmark_comparison

        self.assertIn("openai/clip-vit-base-patch16", _DEFAULT_ENSEMBLE_BACKBONES["image_cls"])

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            df = pd.DataFrame(
                [
                    {"method": "B0", "human_cost": 10, "accuracy": 0.5, "latency_ms": 1.0, "peak_vram_mb": 0.0, "coverage": 1.0},
                    {"method": "B4", "human_cost": 0, "accuracy": 0.7, "latency_ms": 2.0, "peak_vram_mb": 350.0, "coverage": 1.0},
                    {"method": "B7", "human_cost": 12, "accuracy": 0.8, "latency_ms": 5.0, "peak_vram_mb": 200.0, "coverage": 0.9},
                    {"method": "B8", "human_cost": 12, "accuracy": 0.85, "latency_ms": 8.0, "peak_vram_mb": 350.0, "coverage": 0.95},
                ]
            )
            plot_file = plot_benchmark_comparison(df, save_path=tmp_path / "bench_comp.png")
            self.assertTrue(plot_file.exists())

            with (
                patch(
                    "Benchmark.run_benchmark.measure_step_latency_and_vram",
                    return_value={
                        "train_latency_ms": 1.0,
                        "infer_latency_ms": 1.0,
                        "train_peak_vram_mb": 250.0,
                        "infer_peak_vram_mb": 120.0,
                        "peak_vram_mb": 250.0,
                    },
                ),
                patch(
                    "Benchmark.run_benchmark._measure_backbone_infer_vram",
                    return_value=340.0,
                ),
            ):
                res = run_benchmark(
                    task_name="image_cls",
                    baselines=("B0", "B4", "B7", "B8"),
                    run_ablation_study=False,
                    output_dir=tmp_path / "out",
                    assets_dir=tmp_path / "assets",
                    smoke_test=True,
                    num_samples=16,
                )
            raw_df = res["raw_df"]
            vram_by_method = dict(zip(raw_df["method"], raw_df["peak_vram_mb"]))
            self.assertEqual(vram_by_method["B0"], 0.0)
            self.assertEqual(vram_by_method["B4"], 0.0)
            self.assertEqual(vram_by_method["B7"], 120.0)
            self.assertEqual(vram_by_method["B8"], 340.0)

    def test_multilabel_specs_yaml_and_cli_label_mode_inference(self) -> None:
        cfg_dict = _load_optional_yaml(Path("Configs/benchmark.yaml"))
        self.assertEqual(cfg_dict.get("multilabel_datasets"), ["amazon_planet", "go_emotions"])
        ds_cfg = _load_benchmark_datasets(cfg_dict)
        self.assertEqual(ds_cfg["multilabel"], ["amazon_planet", "go_emotions"])

        amazon = REAL_DATASET_SPECS["amazon_planet"]
        self.assertEqual(amazon["hf_name"], "timm/amazon-from-space")
        self.assertEqual(amazon["subset"], "default")
        self.assertEqual(amazon["split"], "validation")
        self.assertEqual(amazon["task_name"], "image_cls")
        self.assertEqual(amazon["label_mode"], "multi_label")
        self.assertEqual(amazon["image_col"], "image")
        self.assertEqual(amazon["label_col"], "labels")

        go_emo = REAL_DATASET_SPECS["go_emotions"]
        self.assertEqual(go_emo["hf_name"], "google-research-datasets/go_emotions")
        self.assertEqual(go_emo["subset"], "simplified")
        self.assertEqual(go_emo["split"], "test")
        self.assertEqual(go_emo["task_name"], "text_cls")
        self.assertEqual(go_emo["label_mode"], "multi_label")
        self.assertEqual(go_emo["text_col"], "text")
        self.assertEqual(go_emo["label_col"], "labels")

        parser = build_parser()
        args = parser.parse_args([])
        self.assertIsNone(args.label_mode)
        self.assertIsNone(args.dataset_subset)

        self.assertEqual(_infer_dataset_label_mode("amazon_planet", None), LabelMode.MULTI_LABEL)
        self.assertEqual(_infer_dataset_label_mode("go_emotions", None), LabelMode.MULTI_LABEL)
        self.assertEqual(_infer_dataset_label_mode("cifar10", None), LabelMode.SINGLE_LABEL)
        self.assertEqual(_infer_dataset_label_mode("go_emotions", "single_label"), LabelMode.SINGLE_LABEL)

        self.assertEqual(
            _resolve_target_datasets(
                task_name="image_cls",
                dataset="all",
                dataset_subset="cifar10,dtd",
                configured_datasets=ds_cfg,
            ),
            ["cifar10", "dtd"],
        )
        self.assertEqual(
            _resolve_target_datasets(
                task_name="image_cls",
                dataset=None,
                dataset_subset="multilabel",
                configured_datasets=ds_cfg,
            ),
            ["amazon_planet"],
        )
        self.assertEqual(
            _resolve_target_datasets(
                task_name="text_cls",
                dataset=None,
                dataset_subset="multilabel",
                configured_datasets=ds_cfg,
            ),
            ["go_emotions"],
        )

    def test_go_emotions_auto_multilabel_and_zero_shot_classes_propagation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            classes = ["admiration", "joy", "gratitude"]
            samples = [
                SampleRecord(
                    id=f"ge_{i}",
                    uri_or_text=f"Sample emotion text {i} {classes[i % 3]}",
                    modality="text",
                    split="test",
                )
                for i in range(18)
            ]
            gt = {
                s.id: [classes[i % 3], classes[(i + 1) % 3]] if i % 2 == 0 else [classes[i % 3]]
                for i, s in enumerate(samples)
            }

            class _FakeTextTask:
                task_type = TaskType.TEXT_CLS

                def featurize(self, recs: list[SampleRecord], use_cache: bool = True):
                    torch.manual_seed(7)
                    embs = torch.randn(len(recs), 16)
                    return embs, [r.id for r in recs]

                def compute_zero_shot_scores(self, embs, target_classes, backbone_names=None):
                    torch.manual_seed(11)
                    n = len(embs[0]) if isinstance(embs, list) else embs.shape[0]
                    return torch.randn(n, len(target_classes)), torch.randn(len(target_classes), 16)

            fake_hw = HardwareProfile(
                device="cpu",
                gpu_name=None,
                vram_gb=0.0,
                ram_gb=8.0,
                cpu_count=2,
                recommended_preset="cpu_only",
                batch_size=8,
                num_workers=0,
                amp_dtype="fp32",
            )

            with (
                patch("Benchmark.run_benchmark.detect_hardware", return_value=fake_hw),
                patch("Benchmark.run_benchmark.import_hf_dataset", return_value=(samples, gt)) as mock_hf,
                patch(
                    "Benchmark.run_benchmark._build_task_and_timing_inputs",
                    return_value=(_FakeTextTask(), torch.nn.Linear(4, 4), torch.randn(2, 4)),
                ),
                patch(
                    "Benchmark.run_benchmark.measure_step_latency_and_vram",
                    return_value={
                        "train_latency_ms": 1.0,
                        "infer_latency_ms": 1.0,
                        "train_peak_vram_mb": 0.0,
                        "infer_peak_vram_mb": 0.0,
                        "peak_vram_mb": 0.0,
                    },
                ),
            ):
                res = benchmark_main(
                    [
                        "--task",
                        "text_cls",
                        "--dataset-subset",
                        "go_emotions",
                        "--baselines",
                        "B0,B4,B7",
                        "--k-seeds",
                        "1",
                        "--random-seeds",
                        "42",
                        "--no-ablation",
                        "--output-dir",
                        str(tmp_path / "out"),
                        "--assets-dir",
                        str(tmp_path / "assets"),
                    ]
                )

            mock_hf.assert_called_once()
            hf_kwargs = mock_hf.call_args.kwargs
            self.assertEqual(hf_kwargs["subset"], "simplified")
            self.assertEqual(hf_kwargs["split"], "test")
            self.assertEqual(hf_kwargs["text_col"], "text")
            self.assertEqual(hf_kwargs["label_col"], "labels")
            self.assertEqual(hf_kwargs["label_mode"], LabelMode.MULTI_LABEL)
            self.assertTrue((res["raw_df"]["label_mode"] == "multi_label").all())

            # Verify BaselineRunner.run_all handles zero_shot_classes in reordered order.
            runner = BaselineRunner(label_mode=LabelMode.MULTI_LABEL)
            embs = torch.randn(len(samples), 16)
            sids = [s.id for s in samples]
            seeds = sample_k_seeds(sids, gt, k=1, seed=42, label_mode=LabelMode.MULTI_LABEL)
            zs_reordered = ["gratitude", "admiration", "joy"]
            zs_scores = torch.randn(len(samples), len(zs_reordered))
            out = runner.run_all(
                embeddings=embs,
                sample_ids=sids,
                ground_truth=gt,
                seed_labels=seeds,
                baselines=("B4", "B7"),
                zero_shot_scores=zs_scores,
                zero_shot_classes=zs_reordered,
                seed=42,
            )
            self.assertEqual(len(out), 2)

    def test_amazon_planet_data_files_and_fallback(self) -> None:
        self.assertEqual(
            REAL_DATASET_SPECS["amazon_planet"].get("data_files"),
            {"validation": "data/validation-*.parquet"},
        )
        samples = [
            SampleRecord(id="img_0", uri_or_text="img_0.png", modality="image"),
            SampleRecord(id="img_1", uri_or_text="img_1.png", modality="image"),
        ]
        gt = {"img_0": ["primary", "clear"], "img_1": ["agriculture"]}

        with patch("Benchmark.run_benchmark.import_hf_dataset", return_value=(samples, gt)) as mock_hf:
            loaded_samples, loaded_gt, _, _ = _load_benchmark_dataset(
                "amazon_planet",
                task_name="image_cls",
                label_mode=LabelMode.MULTI_LABEL,
                max_samples=2,
                seed=42,
            )
        self.assertEqual(len(loaded_samples), 2)
        self.assertEqual(loaded_gt, gt)
        mock_hf.assert_called_once()
        self.assertIsNone(mock_hf.call_args.kwargs["subset"])
        self.assertEqual(mock_hf.call_args.kwargs["verification_mode"], "no_checks")
        self.assertEqual(
            mock_hf.call_args.kwargs["data_files"],
            {"validation": "data/validation-*.parquet"},
        )

        # Fallback to subset="default" when data_files loading fails (and emit UserWarning).
        with (
            warnings.catch_warnings(record=True) as caught_warnings,
            patch(
                "Benchmark.run_benchmark.import_hf_dataset",
                side_effect=[RuntimeError("parquet glob unavailable"), (samples, gt)],
            ) as mock_hf_fallback,
        ):
            warnings.simplefilter("always")
            loaded_samples_fb, loaded_gt_fb, _, _ = _load_benchmark_dataset(
                "amazon_planet",
                task_name="image_cls",
                label_mode=LabelMode.MULTI_LABEL,
                max_samples=2,
                seed=42,
            )
        self.assertTrue(
            any("data_files fast-load failed" in str(w.message) for w in caught_warnings),
            "Expected UserWarning when data_files fast-load falls back to full subset",
        )
        self.assertEqual(len(loaded_samples_fb), 2)
        self.assertEqual(loaded_gt_fb, gt)
        self.assertEqual(mock_hf_fallback.call_count, 2)
        self.assertEqual(mock_hf_fallback.call_args_list[0].kwargs["subset"], None)
        self.assertEqual(mock_hf_fallback.call_args_list[0].kwargs["verification_mode"], "no_checks")
        self.assertEqual(mock_hf_fallback.call_args_list[1].kwargs["subset"], "default")
        self.assertNotIn("data_files", mock_hf_fallback.call_args_list[1].kwargs)
        self.assertNotIn("verification_mode", mock_hf_fallback.call_args_list[1].kwargs)

    def test_num_workers_cli_override_and_probe_max_iter(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            fake_hw = HardwareProfile(
                device="cpu",
                gpu_name=None,
                vram_gb=0.0,
                ram_gb=8.0,
                cpu_count=4,
                recommended_preset="cpu_only",
                batch_size=8,
                num_workers=4,
                amp_dtype="fp32",
            )
            captured_hw: list[HardwareProfile] = []
            samples, _, gt, synth_imgs = build_synthetic_smoke_dataset(
                task_name="image_cls",
                label_mode=LabelMode.SINGLE_LABEL,
                num_samples=12,
                seed=42,
            )

            class _FakeVisionTask:
                def featurize(self, items: list[SampleRecord], synthetic_images: Any = None) -> tuple[torch.Tensor, list[str]]:
                    return torch.randn(len(items), 16), [s.id for s in items]

            def _fake_builder(**kwargs: Any) -> tuple[Any, Any, Any]:
                captured_hw.append(kwargs["hardware"])
                return _FakeVisionTask(), torch.nn.Linear(4, 4), torch.randn(2, 4)

            with (
                patch("Benchmark.run_benchmark.detect_hardware", return_value=fake_hw),
                patch("Benchmark.run_benchmark.import_hf_dataset", return_value=(samples, gt)),
                patch("Benchmark.run_benchmark._build_task_and_timing_inputs", side_effect=_fake_builder),
                patch(
                    "Benchmark.run_benchmark.measure_step_latency_and_vram",
                    return_value={
                        "train_latency_ms": 1.0,
                        "infer_latency_ms": 1.0,
                        "train_peak_vram_mb": 0.0,
                        "infer_peak_vram_mb": 0.0,
                        "peak_vram_mb": 0.0,
                    },
                ),
            ):
                benchmark_main(
                    [
                        "--task",
                        "image_cls",
                        "--dataset-subset",
                        "cifar10",
                        "--baselines",
                        "B0",
                        "--k-seeds",
                        "1",
                        "--random-seeds",
                        "42",
                        "--num-workers",
                        "0",
                        "--no-ablation",
                        "--output-dir",
                        str(tmp_path / "out"),
                        "--assets-dir",
                        str(tmp_path / "assets"),
                    ]
                )

            self.assertEqual(len(captured_hw), 1)
            self.assertEqual(captured_hw[0].num_workers, 0)

        # Verify _measure_probe_train_step constructs SecondaryLinearProbe with max_iter=100.
        embs = torch.randn(8, 12)
        sids = [f"s{i}" for i in range(8)]
        probe_gt = {sid: ["c0" if i % 2 == 0 else "c1"] for i, sid in enumerate(sids)}
        with patch("Benchmark.run_benchmark.SecondaryLinearProbe") as mock_probe_cls:
            mock_probe_cls.return_value.fit.return_value = None
            latency = _measure_probe_train_step(embs, probe_gt, sids, LabelMode.SINGLE_LABEL)
        self.assertGreaterEqual(latency, 0.0)
        mock_probe_cls.assert_called_once_with(
            label_mode=LabelMode.SINGLE_LABEL,
            seed=42,
            max_iter=100,
        )

    def test_budget_curve_auc_zero_shot_vram_and_ablation_plot(self) -> None:
        import pandas as pd

        raw_df = pd.DataFrame(
            [
                {"dataset": "ds1", "method": "B1", "k_seeds": 1, "human_cost": 10, "accuracy": 0.40},
                {"dataset": "ds1", "method": "B1", "k_seeds": 5, "human_cost": 50, "accuracy": 0.60},
                {"dataset": "ds1", "method": "B7", "k_seeds": 1, "human_cost": 10, "accuracy": 0.70},
                {"dataset": "ds1", "method": "B7", "k_seeds": 5, "human_cost": 50, "accuracy": 0.90},
            ]
        )
        summary_df = _aggregate_summary(raw_df)
        self.assertIn("budget_curve_auc", summary_df.columns)
        b1_aucs = summary_df.loc[summary_df["method"] == "B1", "budget_curve_auc"].tolist()
        b7_aucs = summary_df.loc[summary_df["method"] == "B7", "budget_curve_auc"].tolist()
        self.assertEqual(len(b1_aucs), 2)
        self.assertAlmostEqual(b1_aucs[0], b1_aucs[1], places=6)
        self.assertAlmostEqual(b7_aucs[0], b7_aucs[1], places=6)
        self.assertAlmostEqual(b1_aucs[0], 0.50, places=6)
        self.assertAlmostEqual(b7_aucs[0], 0.80, places=6)

        # Also verify _aggregate_summary when 'dataset' column is absent.
        summary_no_ds = _aggregate_summary(raw_df.drop(columns=["dataset"]))
        self.assertIn("budget_curve_auc", summary_no_ds.columns)
        self.assertAlmostEqual(
            float(summary_no_ds.loc[summary_no_ds["method"] == "B7", "budget_curve_auc"].iloc[0]),
            0.80,
            places=6,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            with (
                patch(
                    "Benchmark.run_benchmark.measure_step_latency_and_vram",
                    return_value={
                        "train_latency_ms": 1.0,
                        "infer_latency_ms": 1.0,
                        "train_peak_vram_mb": 200.0,
                        "infer_peak_vram_mb": 120.0,
                        "peak_vram_mb": 200.0,
                    },
                ),
                patch(
                    "Benchmark.run_benchmark._measure_backbone_infer_vram",
                    return_value=310.0,
                ),
            ):
                res = run_benchmark(
                    task_name="image_cls",
                    baselines=("B0", "B4", "B7"),
                    k_seeds_list=(1,),
                    random_seeds=(42,),
                    run_ablation_study=True,
                    output_dir=tmp_path / "out",
                    assets_dir=tmp_path / "assets",
                    smoke_test=True,
                    num_samples=16,
                )
            self.assertIn("zero_shot_infer_peak_vram_mb", res["timing_vram"])
            self.assertEqual(
                res["timing_vram"]["zero_shot_infer_peak_vram_mb"],
                res["timing_vram"]["clip_infer_peak_vram_mb"],
            )
            self.assertIn("budget_curve_auc", res["summary_df"].columns)
            ablation_plot = res["artifacts"].get("ablation_plot")
            self.assertIsNotNone(ablation_plot)
            self.assertTrue(Path(str(ablation_plot)).exists())
            self.assertEqual(Path(str(ablation_plot)).name, "ablation_summary.png")

    def test_select_multilabel_from_scores_compressed_clip_span(self) -> None:
        # Compressed CLIP cosine range [0.19..0.29] must only select top-span labels.
        classes = [f"c{i}" for i in range(10)]
        compressed_row = torch.tensor(
            [0.19, 0.20, 0.21, 0.22, 0.23, 0.24, 0.25, 0.27, 0.28, 0.29],
            dtype=torch.float32,
        )
        chosen, conf = select_multilabel_from_scores(compressed_row, classes)
        self.assertLessEqual(len(chosen), 4)
        self.assertEqual(chosen, ["c7", "c8", "c9"])
        self.assertAlmostEqual(conf, 0.29, places=5)

        # Orthogonal scores must preserve single dominant label selection.
        ortho_classes = ["c0", "c1", "c2", "c3"]
        ortho_row = torch.tensor([0.95, 0.20, 0.15, 0.10], dtype=torch.float32)
        ortho_chosen, ortho_conf = select_multilabel_from_scores(ortho_row, ortho_classes)
        self.assertEqual(ortho_chosen, ["c0"])
        self.assertAlmostEqual(ortho_conf, 0.95, places=5)

    def test_select_multilabel_from_scores_skewed_peak_and_flat_row(self) -> None:
        # 17-class skewed CLIP scores must select 3-5 top classes rather than collapsing to 1.
        classes_17 = [f"c{i}" for i in range(17)]
        skewed_row = torch.tensor(
            [0.19] * 12 + [0.23, 0.24, 0.245, 0.25, 0.29],
            dtype=torch.float32,
        )
        chosen, conf = select_multilabel_from_scores(skewed_row, classes_17)
        self.assertGreaterEqual(len(chosen), 3)
        self.assertLessEqual(len(chosen), 5)
        self.assertEqual(chosen, ["c13", "c14", "c15", "c16"])
        self.assertAlmostEqual(conf, 0.29, places=5)

        # Flat equal-score row must safely fall back to single argmax class.
        flat_classes = [f"c{i}" for i in range(10)]
        flat_row = torch.full((10,), 0.25, dtype=torch.float32)
        flat_chosen, flat_conf = select_multilabel_from_scores(flat_row, flat_classes)
        self.assertEqual(flat_chosen, ["c0"])
        self.assertAlmostEqual(flat_conf, 0.25, places=5)


if __name__ == "__main__":
    unittest.main()
