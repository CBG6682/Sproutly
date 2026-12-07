"""Unit tests for TaskPlugins, AdapterHub, Visualization, and package exports."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import torch

import Sproutly.Engine as EnginePkg
import Sproutly.Tasks as TasksPkg
import Sproutly.Utils as UtilsPkg
from Sproutly.Core.cache import EmbeddingCache, compute_adapter_fingerprint, compute_dataset_hash
from Sproutly.Core.registry import REGISTRY
from Sproutly.Core.schemas import AdaptConfig, BloomConfig, LabelMode, SampleRecord
from Sproutly.Engine import OracleAuditor
from Sproutly.Tasks import ImageClassificationTask, TaskPlugin, TextClassificationTask
from Sproutly.Utils import (
    AdapterHub,
    plot_benchmark_comparison,
    plot_embedding_projection,
    plot_prediction_cases,
    plot_training_curves,
)


def _make_synthetic_image_samples(n_per_class: int = 4) -> tuple[list[SampleRecord], dict[str, torch.Tensor], dict[str, list[str]]]:
    samples: list[SampleRecord] = []
    images: dict[str, torch.Tensor] = {}
    gt: dict[str, list[str]] = {}
    for cls_idx, cls_name in enumerate(["cat", "dog"]):
        for i in range(n_per_class):
            sid = f"img_{cls_name}_{i}"
            samples.append(SampleRecord(id=sid, uri_or_text=f"{sid}.png", modality="image"))
            base = torch.full((3, 32, 32), 0.15 if cls_idx == 0 else 0.85, dtype=torch.float32)
            noise = torch.randn((3, 32, 32), generator=torch.Generator().manual_seed(100 + cls_idx * 20 + i)) * 0.05
            images[sid] = (base + noise).clamp(0.0, 1.0)
            gt[sid] = [cls_name]
    return samples, images, gt


def _make_synthetic_text_samples(n_per_class: int = 4) -> tuple[list[SampleRecord], dict[str, list[str]]]:
    samples: list[SampleRecord] = []
    gt: dict[str, list[str]] = {}
    templates = {
        "tech": "neural network gpu transformer model compiler",
        "sports": "football stadium match goal tournament team",
    }
    for cls_name, text in templates.items():
        for i in range(n_per_class):
            sid = f"txt_{cls_name}_{i}"
            samples.append(SampleRecord(id=sid, uri_or_text=f"{text} sample {i}", modality="text"))
            gt[sid] = [cls_name]
    return samples, gt


class TestExportsAndRegistry(unittest.TestCase):
    def test_package_exports_and_registry(self) -> None:
        self.assertTrue(hasattr(EnginePkg, "BloomEngine"))
        self.assertTrue(hasattr(EnginePkg, "AdaptGuard"))
        self.assertTrue(hasattr(EnginePkg, "LoRAAdaptTrainer"))
        self.assertTrue(hasattr(EnginePkg, "evaluate_predictions"))
        self.assertTrue(hasattr(UtilsPkg, "AdapterHub"))
        self.assertTrue(hasattr(UtilsPkg, "plot_training_curves"))
        self.assertTrue(hasattr(TasksPkg, "TaskPlugin"))
        self.assertIs(REGISTRY.get("task", "image_cls"), ImageClassificationTask)
        self.assertIs(REGISTRY.get("task", "text_cls"), TextClassificationTask)

    def test_task_plugin_is_abstract(self) -> None:
        with self.assertRaises(TypeError):
            TaskPlugin()  # type: ignore[abstract]


class TestTaskPlugins(unittest.TestCase):
    def test_image_classification_task_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cache = EmbeddingCache(tmp_path / "cache")
            samples, images, gt = _make_synthetic_image_samples(n_per_class=4)
            task = ImageClassificationTask(
                label_mode=LabelMode.SINGLE_LABEL,
                backbone_name="TinySyntheticViT",
                image_size=(32, 32),
                batch_size=4,
                synthetic_images=images,
                cache=cache,
            )

            info = task.schema_info()
            self.assertEqual(info["modality"], "image")
            self.assertEqual(info["task_type"], "image_cls")

            empty_emb, empty_ids = task.featurize([])
            self.assertEqual(empty_emb.shape, (0, 64))
            self.assertEqual(empty_ids, [])

            emb, ids = task.featurize(samples, cache_key="img_test_key")
            self.assertEqual(emb.shape, (len(samples), 64))
            self.assertEqual(emb.dtype, torch.float32)
            self.assertEqual(ids, [s.id for s in samples])
            norms = torch.linalg.norm(emb, dim=-1)
            self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))

            # Verify cache hit returns identical embeddings
            emb_cached, ids_cached = task.featurize(samples, cache_key="img_test_key")
            self.assertEqual(ids_cached, ids)
            self.assertTrue(torch.allclose(emb_cached, emb, atol=1e-6))

            # Smoke adaptation without peft dependency
            adapt_cfg = AdaptConfig()
            adapt_cfg.training.epochs = 1
            adapt_cfg.training.batch_size = 4
            adapt_res = task.adapt(
                samples,
                adapt_cfg=adapt_cfg,
                use_lora=False,
                smoke_test=True,
            )
            self.assertIn("guard", adapt_res)
            self.assertIn("train_result", adapt_res)

            # Propose via BloomEngine and export
            seeds = {"img_cat_0": ["cat"], "img_dog_0": ["dog"]}
            bloom_cfg = BloomConfig(
                max_rounds=2,
                min_cluster_size=2,
                tau_min=0.3,
                tau_sim=0.55,
                tau_margin=0.01,
            )
            auditor = OracleAuditor(ground_truth=gt, sample_size=2, seed=42)
            propose_res = task.propose(emb, ids, seeds, auditor=auditor, bloom_cfg=bloom_cfg)
            self.assertIn("assignments", propose_res)
            self.assertGreater(len(propose_res["assignments"]), 0)

            csv_path = task.export(samples, propose_res["assignments"], tmp_path / "out_csv", fmt="csv")
            jsonl_path = task.export(samples, propose_res["assignments"], tmp_path / "out_jsonl", fmt="jsonl")
            self.assertTrue(csv_path.is_file())
            self.assertTrue(jsonl_path.is_file())

    def test_text_classification_task_flow_and_multilabel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            samples, gt = _make_synthetic_text_samples(n_per_class=4)
            task = TextClassificationTask(
                label_mode=LabelMode.SINGLE_LABEL,
                backbone_name="TinySyntheticTextEncoder",
                max_length=32,
                batch_size=4,
            )
            info = task.schema_info()
            self.assertEqual(info["modality"], "text")
            self.assertEqual(info["task_type"], "text_cls")

            emb, ids = task.featurize(samples)
            self.assertEqual(emb.shape, (len(samples), 64))
            self.assertEqual(emb.dtype, torch.float32)
            self.assertEqual(ids, [s.id for s in samples])

            adapt_cfg = AdaptConfig()
            adapt_cfg.training.epochs = 1
            adapt_cfg.training.batch_size = 4
            adapt_res = task.adapt(
                samples,
                adapt_cfg=adapt_cfg,
                use_lora=False,
                smoke_test=True,
            )
            self.assertIsNotNone(adapt_res["guard"])

            # Multi-label propose & export
            ml_task = TextClassificationTask(label_mode=LabelMode.MULTI_LABEL, max_length=32)
            ml_gt = {s.id: gt[s.id] for s in samples}
            ml_seeds = {"txt_tech_0": ["tech"], "txt_sports_0": ["sports"]}
            bloom_cfg = BloomConfig(
                max_rounds=2,
                min_cluster_size=2,
                tau_min=0.3,
                tau_sim=0.55,
                tau_margin=0.01,
            )
            auditor = OracleAuditor(ground_truth=ml_gt, sample_size=2, seed=7)
            res = ml_task.propose(emb, ids, ml_seeds, auditor=auditor, bloom_cfg=bloom_cfg)
            self.assertIn("assignments", res)
            out_csv = ml_task.export(samples, res["assignments"], tmp_path / "ml_out", fmt="csv")
            self.assertTrue(out_csv.is_file())

    def test_adapt_guard_rollback_and_non_lora_fallback(self) -> None:
        from Sproutly.Models import TinySyntheticTextEncoder

        samples, _ = _make_synthetic_text_samples(3)
        non_lora_backbone = TinySyntheticTextEncoder(max_length=32)
        non_lora_backbone.supports_lora = False
        text_task = TextClassificationTask(backbone=non_lora_backbone, max_length=32)
        emb, ids = text_task.featurize(samples)
        self.assertEqual(len(ids), len(samples))
        self.assertEqual(emb.dtype, torch.float32)
        adapt_res = text_task.adapt(samples, smoke_test=True)
        self.assertFalse(adapt_res["adapted"])
        self.assertFalse(adapt_res["rolled_back"])
        self.assertIn("does not support LoRA", adapt_res["reason"])

        # Force AdaptGuard failure to verify TaskPlugin rollback restores backbone
        img_samples, images, _ = _make_synthetic_image_samples(3)
        img_task = ImageClassificationTask(
            backbone_name="TinySyntheticViT",
            image_size=(32, 32),
            synthetic_images=images,
        )
        orig_backbone = img_task.backbone
        cfg = AdaptConfig()
        cfg.training.epochs = 1
        cfg.training.batch_size = 3
        cfg.guard.min_knn_stability = 1.1  # Impossible threshold to trigger guard rollback
        res = img_task.adapt(img_samples, adapt_cfg=cfg, use_lora=False, smoke_test=True)
        self.assertFalse(res["adapted"])
        self.assertTrue(res["rolled_back"])
        self.assertTrue(torch.allclose(res["after_embeddings"], res["before_embeddings"]))
        for p_before, p_after in zip(orig_backbone.parameters(), img_task.backbone.parameters()):
            self.assertTrue(torch.allclose(p_before, p_after))


class TestAdapterHub(unittest.TestCase):
    def test_local_cache_push_pull_and_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_adapter = tmp_path / "adapter_src"
            src_adapter.mkdir()
            (src_adapter / "adapter_config.json").write_text('{"r": 8}', encoding="utf-8")
            (src_adapter / "adapter_model.bin").write_bytes(b"weights")

            samples, _ = _make_synthetic_text_samples(2)
            ds_hash = compute_dataset_hash(samples)
            fp = compute_adapter_fingerprint(ds_hash, "TinySyntheticTextEncoder", AdaptConfig())

            secret_tok = "hf_secret_token_987654321"
            hub = AdapterHub(
                repo_id="org/sproutly-test",
                token=secret_tok,
                cache_dir=tmp_path / "hub_cache",
                offline=True,
            )

            self.assertFalse(hub.exists_by_fingerprint(fp))
            with self.assertRaises(FileNotFoundError):
                hub.pull(fp)
            self.assertIsNone(hub.pull(fp, missing_ok=True))

            push_res = hub.push(
                adapter_dir=src_adapter,
                fingerprint=fp,
                metrics_before={"knn_stability": 1.0, "accuracy": 0.62},
                metrics_after={"knn_stability": 0.91, "accuracy": 0.78},
                extra_info={"note": f"trained with {secret_tok}"},
            )
            self.assertFalse(push_res["pushed_remote"])
            self.assertTrue(hub.exists_by_fingerprint(fp, check_remote=True))

            card_text = Path(push_res["model_card_path"]).read_text(encoding="utf-8")
            meta_text = (hub.local_adapter_dir(fp) / "adapter_meta.json").read_text(encoding="utf-8")
            self.assertIn(fp.fingerprint_id, card_text)
            self.assertIn("0.78", card_text)
            self.assertNotIn(secret_tok, card_text)
            self.assertNotIn(secret_tok, meta_text)

            pulled_dir = hub.pull(fp, target_dir=tmp_path / "pulled")
            self.assertIsNotNone(pulled_dir)
            self.assertTrue((pulled_dir / "adapter_config.json").is_file())
            self.assertTrue((pulled_dir / "README.md").is_file())

    def test_missing_token_remote_push_handled_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_adapter = tmp_path / "adapter_src"
            src_adapter.mkdir()
            (src_adapter / "adapter_config.json").write_text('{"r": 4}', encoding="utf-8")

            samples, _ = _make_synthetic_text_samples(1)
            fp = compute_adapter_fingerprint(compute_dataset_hash(samples), "TinySyntheticViT", AdaptConfig())

            with patch.dict("os.environ", {"HF_TOKEN": ""}, clear=False):
                hub = AdapterHub(repo_id="org/sproutly-test", token=None, cache_dir=tmp_path / "cache", offline=False)
                # Force token None in case local hf-cli login exists on host
                hub._token = None
                res = hub.push(src_adapter, fp)
                self.assertFalse(res["pushed_remote"])
                self.assertIn("Missing HF token", res["reason"])
                meta = json.loads((hub.local_adapter_dir(fp) / "adapter_meta.json").read_text(encoding="utf-8"))
                self.assertEqual(meta["fingerprint"]["fingerprint_id"], fp.fingerprint_id)

    def test_mocked_remote_hub_push_and_pull(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_adapter = tmp_path / "adapter_src"
            src_adapter.mkdir()
            (src_adapter / "adapter_config.json").write_text('{"r": 8}', encoding="utf-8")

            samples, _ = _make_synthetic_text_samples(1)
            fp = compute_adapter_fingerprint(compute_dataset_hash(samples), "TinySyntheticViT", AdaptConfig())

            fake_api_instance = MagicMock()
            fake_api_instance.list_repo_files.return_value = [f"adapters/{fp.fingerprint_id}/adapter_config.json"]

            remote_dl_root = tmp_path / "remote_dl"
            remote_sub = remote_dl_root / "adapters" / fp.fingerprint_id
            remote_sub.mkdir(parents=True)
            (remote_sub / "adapter_config.json").write_text('{"r": 8}', encoding="utf-8")

            fake_hf_mod = types.SimpleNamespace(
                HfApi=MagicMock(return_value=fake_api_instance),
                snapshot_download=MagicMock(return_value=str(remote_dl_root)),
            )

            with patch.dict(sys.modules, {"huggingface_hub": fake_hf_mod}):
                hub = AdapterHub(
                    repo_id="org/sproutly-test",
                    token="hf_mocktoken_123456",
                    cache_dir=tmp_path / "cache_remote",
                    offline=False,
                )
                self.assertTrue(hub.exists_by_fingerprint(fp, check_remote=True))
                pulled = hub.pull(fp)
                self.assertIsNotNone(pulled)
                self.assertTrue((pulled / "adapter_config.json").is_file())

                res = hub.push(src_adapter, fp)
                self.assertTrue(res["pushed_remote"])
                fake_api_instance.upload_folder.assert_called_once()


class TestVisualization(unittest.TestCase):
    def test_all_four_plots_and_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. Training curves (normal and empty)
            p_train = plot_training_curves(
                {
                    "step_losses": [1.2, 0.9, 0.6],
                    "train_loss": [1.0, 0.6],
                    "grad_norms": [0.8, 0.5, 0.3],
                    "knn_stability": [0.95, 0.92],
                },
                tmp_path / "training_curves.png",
            )
            p_train_empty = plot_training_curves({}, tmp_path / "training_empty.png")
            self.assertTrue(p_train.is_file() and p_train.stat().st_size > 0)
            self.assertTrue(p_train_empty.is_file())

            # 2. Embedding projection (PCA fallback when N < 5, plus normal and empty)
            emb_small = torch.randn(3, 8)
            p_proj_small = plot_embedding_projection(
                emb_small,
                ["a", "b", "a"],
                method="umap",
                save_path=tmp_path / "proj_small.png",
                anchor_mask=[True, False, False],
            )
            p_proj_empty = plot_embedding_projection(
                torch.empty((0, 8)),
                [],
                save_path=tmp_path / "proj_empty.png",
            )
            self.assertTrue(p_proj_small.is_file() and p_proj_small.stat().st_size > 0)
            self.assertTrue(p_proj_empty.is_file())

            # 3. Benchmark comparison
            df = pd.DataFrame([
                {"method": "B0", "human_cost": 50, "accuracy": 0.90, "latency_ms": 1.2, "peak_vram_mb": 0.0, "coverage": 1.0},
                {"method": "B7", "human_cost": 12, "accuracy": 0.85, "latency_ms": 3.4, "peak_vram_mb": 0.0, "coverage": 0.92},
                {"method": "B8", "human_cost": 12, "accuracy": 0.91, "latency_ms": 4.1, "peak_vram_mb": 0.0, "coverage": 0.95},
            ])
            p_bench = plot_benchmark_comparison(df, tmp_path / "bench.png")
            p_bench_empty = plot_benchmark_comparison(pd.DataFrame(), tmp_path / "bench_empty.png")
            self.assertTrue(p_bench.is_file() and p_bench.stat().st_size > 0)
            self.assertTrue(p_bench_empty.is_file())

            # 4. Prediction cases (mixed success/failure + image path + all-success fallback)
            from PIL import Image

            img_file = tmp_path / "sample.png"
            Image.new("RGB", (24, 24), color=(40, 180, 90)).save(img_file)
            records = [
                {"sample_id": "s1", "content": "neural transformer text", "ground_truth": "tech", "prediction": "tech", "confidence": 0.96, "is_correct": True},
                {"sample_id": "s2", "content": str(img_file), "ground_truth": "cat", "prediction": "cat", "confidence": 0.88, "is_correct": True},
                {"sample_id": "s3", "content": "ambiguous stadium gpu", "ground_truth": "tech", "prediction": "sports", "confidence": 0.91, "is_correct": False},
            ]
            p_cases = plot_prediction_cases(records, tmp_path / "cases.png", top_k=2)
            self.assertTrue(p_cases.is_file() and p_cases.stat().st_size > 0)

            records_all_ok = [r for r in records if r["is_correct"]]
            p_cases_no_fail = plot_prediction_cases(records_all_ok, tmp_path / "cases_ok.png", top_k=2)
            self.assertTrue(p_cases_no_fail.is_file() and p_cases_no_fail.stat().st_size > 0)


if __name__ == "__main__":
    unittest.main()
