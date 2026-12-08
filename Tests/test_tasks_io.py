"""Unit tests for TaskPlugins, AdapterHub, Visualization, and package exports."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import types
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import torch

import Sproutly.Engine as EnginePkg
import Sproutly.Tasks as TasksPkg
import Sproutly.Utils as UtilsPkg
from Sproutly.Core.cache import EmbeddingCache, compute_adapter_fingerprint, compute_dataset_hash
from Sproutly.Core.hardware import HardwareProfile
from Sproutly.Core.registry import REGISTRY
from Sproutly.Core.schemas import AdaptConfig, BloomConfig, LabelAssignment, LabelMode, SampleRecord
from Sproutly.Data import export_predictions, import_hf_dataset, import_tabular
from Sproutly.Data.exporters import export_filtered_dataset
from Sproutly.Engine import InteractiveCallbackAuditor, OracleAuditor
from Sproutly.Models.vision_backbone import TimmVisionBackbone
from Sproutly.Tasks import ImageClassificationTask, TaskPlugin, TextClassificationTask
from Sproutly.Utils import (
    AdapterHub,
    plot_benchmark_comparison,
    plot_embedding_projection,
    plot_prediction_cases,
    plot_training_curves,
)
from Sproutly.Utils.secrets import get_hf_token, redact_secrets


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
        self.assertIn("guard", res)
        self.assertIn("train_history", res)
        self.assertIsNone(res["fingerprint"])
        self.assertTrue(torch.allclose(res["after_embeddings"], res["before_embeddings"]))
        for p_before, p_after in zip(orig_backbone.parameters(), img_task.backbone.parameters()):
            self.assertTrue(torch.allclose(p_before, p_after))

    def test_tsdae_adapt_smoke_and_normalized_payload(self) -> None:
        samples, gt = _make_synthetic_text_samples(n_per_class=4)
        task = TextClassificationTask(
            backbone_name="TinySyntheticTextEncoder",
            max_length=32,
            batch_size=4,
        )
        cfg = AdaptConfig()
        cfg.nlp.objective = "tsdae"
        cfg.nlp.tsdae_delete_prob = 0.4
        cfg.training.epochs = 1
        cfg.training.batch_size = 4

        seeds = {"txt_tech_0": ["tech"], "txt_sports_0": ["sports"], "txt_tech_1": ["tech"], "txt_sports_1": ["sports"]}
        with patch("Sproutly.Tasks.text_cls.TSDAECollator", wraps=__import__("Sproutly.Data.collators", fromlist=["TSDAECollator"]).TSDAECollator) as spy_tsdae:
            res = task.adapt(samples, seeds, cfg, None, None, use_lora=False, smoke_test=True)

        spy_tsdae.assert_called_once()
        self.assertEqual(spy_tsdae.call_args.kwargs["delete_prob"], 0.4)
        self.assertIn("guard", res)
        self.assertIsNotNone(res["guard"])
        self.assertIn("train_history", res)
        self.assertGreaterEqual(len(res["train_history"]), 1)
        self.assertIn("adapter_path", res)
        self.assertIn("fingerprint", res)
        if res["adapted"]:
            self.assertIsNotNone(res["fingerprint"])

    def test_simcse_adapt_uses_tsdae_collator_and_produces_finite_positive_loss(self) -> None:
        from Sproutly.Data.collators import TSDAECollator, TextCollator

        samples, _ = _make_synthetic_text_samples(n_per_class=4)
        task = TextClassificationTask(
            backbone_name="TinySyntheticTextEncoder",
            max_length=32,
            batch_size=4,
        )
        cfg = AdaptConfig()
        cfg.nlp.objective = "simcse"
        cfg.nlp.simcse_dropout_prob = 0.20
        cfg.nlp.simcse_temperature = 0.10
        cfg.training.epochs = 1
        cfg.training.batch_size = 4
        cfg.training.seed = 42

        captured_batches: list[dict[str, object]] = []

        def _capture_tsdae(*args: object, **kwargs: object) -> TSDAECollator:
            real_collator = TSDAECollator(*args, **kwargs)

            def _wrapped_collator(batch: list[dict[str, object]]) -> dict[str, object]:
                out = real_collator(batch)
                captured_batches.append(out)
                return out

            return _wrapped_collator  # type: ignore[return-value]

        with patch("Sproutly.Tasks.text_cls.TSDAECollator", side_effect=_capture_tsdae) as spy_tsdae:
            res = task.adapt(samples, adapt_cfg=cfg, use_lora=False, smoke_test=True)

        spy_tsdae.assert_called_once()
        self.assertEqual(spy_tsdae.call_args.kwargs["delete_prob"], 0.20)
        self.assertGreaterEqual(len(captured_batches), 1)
        first_batch = captured_batches[0]
        self.assertIn("noisy_input_ids", first_batch)
        clean_ids = first_batch["input_ids"]
        noisy_ids = first_batch["noisy_input_ids"]
        assert isinstance(clean_ids, torch.Tensor) and isinstance(noisy_ids, torch.Tensor)
        self.assertTrue(
            clean_ids.shape != noisy_ids.shape or not torch.equal(clean_ids, noisy_ids),
            "Expected noisy_input_ids from TSDAECollator to differ from input_ids",
        )

        train_result = res["train_result"]
        self.assertTrue(math.isfinite(train_result["final_loss"]))
        self.assertGreater(train_result["final_loss"], 0.0)
        self.assertTrue(len(train_result["grad_norms"]) >= 1)
        self.assertTrue(all(math.isfinite(g) for g in train_result["grad_norms"]))
        self.assertTrue(any(g > 0.0 for g in train_result["grad_norms"]))

        # When simcse_dropout_prob <= 0.0, fallback to TextCollator.
        cfg_no_drop = AdaptConfig()
        cfg_no_drop.nlp.objective = "simcse"
        cfg_no_drop.nlp.simcse_dropout_prob = 0.0
        cfg_no_drop.training.epochs = 1
        cfg_no_drop.training.batch_size = 4
        with (
            patch("Sproutly.Tasks.text_cls.TSDAECollator") as mock_tsdae,
            patch("Sproutly.Tasks.text_cls.TextCollator", wraps=TextCollator) as spy_text,
        ):
            task.adapt(samples, adapt_cfg=cfg_no_drop, use_lora=False, smoke_test=True)
        mock_tsdae.assert_not_called()
        # 2 calls from featurize (before/after) + 1 call from simcse fallback collator.
        self.assertEqual(spy_text.call_count, 3)

    def test_dataloader_workers_pin_memory_and_imagenet_norm(self) -> None:
        samples, images, _ = _make_synthetic_image_samples(n_per_class=2)
        hw = HardwareProfile(
            device="cuda",
            gpu_name="MockGPU",
            vram_gb=8.0,
            ram_gb=16.0,
            cpu_count=8,
            recommended_preset="small",
            batch_size=4,
            num_workers=2,
            amp_dtype="fp16",
        )

        class FakeTimmBackbone(TimmVisionBackbone):
            def __init__(self) -> None:
                torch.nn.Module.__init__(self)
                self.model_name = "mock_vit"
                self.pool_mode = "token"
                self.embed_dim = 16
                self.patch_size = 8
                self.in_chans = 3
                self.supports_lora = True
                self.proj = torch.nn.Linear(3, 16)

            def forward_features(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                pooled = self.proj(pixel_values.mean(dim=(-2, -1)))
                patches = pooled.unsqueeze(1).repeat(1, 16, 1)
                return pooled, patches

            def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
                return self.forward_features(pixel_values)[0]

        img_task = ImageClassificationTask(
            backbone=FakeTimmBackbone(),
            image_size=(32, 32),
            synthetic_images=images,
            hardware=hw,
        )

        captured_dl_kwargs: list[dict[str, object]] = []
        orig_dl = torch.utils.data.DataLoader

        def _dl_spy(*args: object, **kwargs: object) -> object:
            captured_dl_kwargs.append({"num_workers": kwargs.get("num_workers"), "pin_memory": kwargs.get("pin_memory")})
            kwargs["num_workers"] = 0
            kwargs["pin_memory"] = False
            return orig_dl(*args, **kwargs)

        orig_module_to = torch.nn.Module.to
        orig_tensor_to = torch.Tensor.to

        def _is_cuda_arg(arg: object) -> bool:
            return (isinstance(arg, str) and arg.startswith("cuda")) or (
                isinstance(arg, torch.device) and arg.type == "cuda"
            )

        def _cpu_safe_args_kwargs(
            args: tuple[object, ...], kwargs: dict[str, object]
        ) -> tuple[tuple[object, ...], dict[str, object]]:
            new_args = tuple("cpu" if _is_cuda_arg(a) else a for a in args)
            new_kwargs = {k: ("cpu" if k == "device" and _is_cuda_arg(v) else v) for k, v in kwargs.items()}
            return new_args, new_kwargs

        def _module_to_cpu(mod: torch.nn.Module, *args: object, **kwargs: object) -> torch.nn.Module:
            new_args, new_kwargs = _cpu_safe_args_kwargs(args, kwargs)
            return orig_module_to(mod, *new_args, **new_kwargs)

        def _tensor_to_cpu(tensor: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            new_args, new_kwargs = _cpu_safe_args_kwargs(args, kwargs)
            return orig_tensor_to(tensor, *new_args, **new_kwargs)

        def _enter_cpu_cuda_mocks(stack: ExitStack) -> None:
            if not torch.cuda.is_available():
                stack.enter_context(patch.object(torch.nn.Module, "to", new=_module_to_cpu))
                stack.enter_context(patch.object(torch.Tensor, "to", new=_tensor_to_cpu))
                stack.enter_context(patch("torch.amp.autocast", side_effect=lambda *a, **kw: nullcontext()))

        with ExitStack() as stack:
            _enter_cpu_cuda_mocks(stack)
            stack.enter_context(patch("Sproutly.Tasks.image_cls.DataLoader", side_effect=_dl_spy))
            spy_ds = stack.enter_context(
                patch(
                    "Sproutly.Tasks.image_cls.ImageClassificationDataset",
                    wraps=__import__("Sproutly.Data.datasets", fromlist=["ImageClassificationDataset"]).ImageClassificationDataset,
                )
            )
            img_task.featurize(samples, use_cache=False)

        self.assertEqual(captured_dl_kwargs[0], {"num_workers": 2, "pin_memory": True})
        self.assertTrue(spy_ds.call_args.kwargs["imagenet_norm"])

        text_samples, _ = _make_synthetic_text_samples(n_per_class=2)
        txt_task = TextClassificationTask(max_length=32, hardware=hw)
        captured_txt_dl: list[dict[str, object]] = []

        def _txt_dl_spy(*args: object, **kwargs: object) -> object:
            captured_txt_dl.append({"num_workers": kwargs.get("num_workers"), "pin_memory": kwargs.get("pin_memory")})
            kwargs["num_workers"] = 0
            kwargs["pin_memory"] = False
            return orig_dl(*args, **kwargs)

        with ExitStack() as stack:
            _enter_cpu_cuda_mocks(stack)
            stack.enter_context(patch("Sproutly.Tasks.text_cls.DataLoader", side_effect=_txt_dl_spy))
            txt_task.featurize(text_samples, use_cache=False)
        self.assertEqual(captured_txt_dl[0], {"num_workers": 2, "pin_memory": True})

    def test_cache_invalidation_on_dataset_hash_and_adapt_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = EmbeddingCache(Path(tmp) / "cache")
            samples_v1, _ = _make_synthetic_text_samples(n_per_class=3)
            task = TextClassificationTask(max_length=32, cache=cache)

            emb_v1, _ = task.featurize(samples_v1, cache_key="shared_key")
            emb_v1_hit, _ = task.featurize(samples_v1, cache_key="shared_key")
            self.assertTrue(torch.allclose(emb_v1, emb_v1_hit))

            # Modify sample text while keeping identical cache_key and sample IDs
            samples_v2 = [
                SampleRecord(
                    id=s.id,
                    uri_or_text=f"completely different financial economics text {idx}",
                    modality="text",
                )
                for idx, s in enumerate(samples_v1)
            ]
            emb_v2, _ = task.featurize(samples_v2, cache_key="shared_key")
            self.assertFalse(torch.allclose(emb_v1, emb_v2))

            # Successful adaptation must update fingerprint and invalidate cached pre-adapt embeddings
            cfg = AdaptConfig()
            cfg.training.epochs = 1
            cfg.training.batch_size = 3
            cfg.guard.min_knn_stability = 0.0
            cfg.guard.min_effective_rank_ratio = 0.0
            cfg.guard.max_silhouette_drop = 1.0
            cfg.guard.max_loso_drop = 1.0
            res = task.adapt(samples_v2, adapt_cfg=cfg, use_lora=False, smoke_test=True)
            self.assertTrue(res["adapted"])
            emb_after_adapt, _ = task.featurize(samples_v2, cache_key="shared_key")
            self.assertTrue(torch.allclose(emb_after_adapt, res["after_embeddings"], atol=1e-5))

    def test_lora_rollback_via_unload_without_deepcopy_and_auditor_warning(self) -> None:
        samples, _ = _make_synthetic_text_samples(n_per_class=3)
        task = TextClassificationTask(max_length=32)
        base_backbone = task.backbone

        class FakePeftWrapper(torch.nn.Module):
            def __init__(self, inner: torch.nn.Module) -> None:
                super().__init__()
                self.inner = inner
                self.vocab_size = getattr(inner, "vocab_size", 256)
                self.embed_dim = getattr(inner, "embed_dim", 64)
                self.delta = torch.nn.Parameter(torch.ones(self.embed_dim))
                self.unloaded = False

            def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
                return self.inner(input_ids, attention_mask) + self.delta

            def forward_tokens(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
                return self.inner.forward_tokens(input_ids, attention_mask)

            def unload(self) -> torch.nn.Module:
                self.unloaded = True
                return self.inner

        fake_peft = FakePeftWrapper(base_backbone)
        cfg = AdaptConfig()
        cfg.training.epochs = 1
        cfg.training.batch_size = 3
        cfg.guard.min_knn_stability = 1.1  # Force rollback

        with patch("Sproutly.Tasks.text_cls.LoRAManager.apply_lora", return_value=fake_peft):
            res = task.adapt(samples, adapt_cfg=cfg, use_lora=True, smoke_test=True)

        self.assertFalse(res["adapted"])
        self.assertTrue(res["rolled_back"])
        self.assertTrue(fake_peft.unloaded)
        self.assertIs(task.backbone, base_backbone)

        # Calling propose without auditor must emit warning instead of silently auto-approving
        emb, ids = task.featurize(samples)
        with self.assertWarns(UserWarning):
            task.propose(
                emb,
                ids,
                {"txt_tech_0": ["tech"], "txt_sports_0": ["sports"]},
                bloom_cfg=BloomConfig(max_rounds=1, min_cluster_size=2, tau_sim=0.5, tau_min=0.3, tau_margin=0.01),
            )

    def test_device_inherits_hardware_and_pin_memory_follows_target_device(self) -> None:
        cuda_hw = HardwareProfile(
            device="cuda",
            gpu_name="MockGPU",
            vram_gb=8.0,
            ram_gb=16.0,
            cpu_count=4,
            recommended_preset="small",
            batch_size=8,
            num_workers=2,
            amp_dtype="fp16",
        )
        img_task = ImageClassificationTask(hardware=cuda_hw)
        txt_task = TextClassificationTask(hardware=cuda_hw)
        self.assertEqual(img_task.device, "cuda")
        self.assertEqual(txt_task.device, "cuda")

        explicit_cpu = ImageClassificationTask(device="cpu", hardware=cuda_hw)
        self.assertEqual(explicit_cpu.device, "cpu")
        dl_kwargs_cpu = explicit_cpu._resolve_dataloader_kwargs(cuda_hw, device="cpu")
        self.assertFalse(dl_kwargs_cpu["pin_memory"])
        dl_kwargs_cuda = img_task._resolve_dataloader_kwargs(cuda_hw, device="cuda")
        self.assertTrue(dl_kwargs_cuda["pin_memory"])

    def test_consecutive_lora_adapt_and_rollback_preserves_requires_grad(self) -> None:
        samples, images, _ = _make_synthetic_image_samples(n_per_class=3)
        img_task = ImageClassificationTask(
            backbone_name="TinySyntheticViT",
            image_size=(32, 32),
            synthetic_images=images,
        )
        base_backbone = img_task.backbone

        class FakeVisionPeft(torch.nn.Module):
            def __init__(self, inner: torch.nn.Module) -> None:
                super().__init__()
                self.inner = inner
                self.embed_dim = getattr(inner, "embed_dim", 64)
                self.patch_size = getattr(inner, "patch_size", 8)
                self.in_chans = getattr(inner, "in_chans", 3)
                self.supports_lora = True
                self.peft_config = {"default": object()}
                self.delta = torch.nn.Parameter(torch.zeros(self.embed_dim))
                self.unloaded = False
                for p in self.inner.parameters():
                    p.requires_grad_(False)

            def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
                return self.inner(pixel_values) + self.delta

            def forward_features(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                pooled, patches = self.inner.forward_features(pixel_values)
                return pooled + self.delta, patches

            def unload(self) -> torch.nn.Module:
                self.unloaded = True
                return self.inner

        wrappers: list[FakeVisionPeft] = []

        def _fake_apply_lora(model: torch.nn.Module, **kwargs: object) -> FakeVisionPeft:
            # Ensure second adapt() does not receive a still-wrapped PEFT model.
            self.assertIs(model, base_backbone)
            w = FakeVisionPeft(model)
            wrappers.append(w)
            return w

        pass_cfg = AdaptConfig()
        pass_cfg.training.epochs = 1
        pass_cfg.training.batch_size = 3
        pass_cfg.guard.min_knn_stability = 0.0
        pass_cfg.guard.min_effective_rank_ratio = 0.0
        pass_cfg.guard.max_silhouette_drop = 1.0
        pass_cfg.guard.max_loso_drop = 1.0

        fail_cfg = AdaptConfig()
        fail_cfg.training.epochs = 1
        fail_cfg.training.batch_size = 3
        fail_cfg.guard.min_knn_stability = 1.1

        with patch("Sproutly.Tasks.image_cls.LoRAManager.apply_lora", side_effect=_fake_apply_lora):
            res1 = img_task.adapt(samples, adapt_cfg=pass_cfg, use_lora=True, smoke_test=True)
            self.assertTrue(res1["adapted"])
            self.assertIsNotNone(img_task._adapter_fingerprint)

            res2 = img_task.adapt(samples, adapt_cfg=fail_cfg, use_lora=True, smoke_test=True)

        self.assertTrue(wrappers[0].unloaded)
        self.assertTrue(wrappers[1].unloaded)
        self.assertFalse(res2["adapted"])
        self.assertTrue(res2["rolled_back"])
        self.assertIs(img_task.backbone, base_backbone)
        self.assertIsNone(img_task._adapter_fingerprint)
        self.assertTrue(all(p.requires_grad for p in base_backbone.parameters()))

        # Assigning a new backbone via setter must also reset _adapter_fingerprint.
        img_task._adapter_fingerprint = "stale_fp"
        img_task.backbone = base_backbone
        self.assertIsNone(img_task._adapter_fingerprint)

    def test_rollback_backbone_uses_disable_adapter_layers_and_restores_grad(self) -> None:
        from Sproutly.Models import TinySyntheticTextEncoder

        base = TinySyntheticTextEncoder(max_length=16)
        base.requires_grad_(False)

        class FakeAdapterLayersPeft:
            def __init__(self, inner: torch.nn.Module) -> None:
                self._inner = inner
                self.disabled = False

            def disable_adapter_layers(self) -> None:
                self.disabled = True

            def disable_adapter(self) -> None:
                raise AssertionError("Context manager disable_adapter() must not be called as a method.")

            def get_base_model(self) -> torch.nn.Module:
                return self._inner

        wrapper = FakeAdapterLayersPeft(base)
        restored = TaskPlugin._rollback_backbone(wrapper, cpu_state_snapshot=None)
        self.assertTrue(wrapper.disabled)
        self.assertIs(restored, base)
        self.assertTrue(all(p.requires_grad for p in base.parameters()))

    def test_multilabel_seed_labels_not_truncated_and_sequence_disambiguation(self) -> None:
        samples, _ = _make_synthetic_text_samples(n_per_class=3)
        ml_task = TextClassificationTask(label_mode=LabelMode.MULTI_LABEL, max_length=32)

        ml_map = {
            samples[0].id: ["tech", "ai"],
            samples[1].id: ["sports", "live"],
        }
        _, _, guard_idx, guard_lbls = ml_task._resolve_adapt_inputs(
            samples=samples,
            adapt_cfg=None,
            seed_labels=ml_map,
            seed_indices=None,
            hardware=None,
        )
        self.assertEqual(list(guard_idx or []), [0, 1])
        self.assertEqual(guard_lbls, [["tech", "ai"], ["sports", "live"]])

        # Passing seed_indices + Mapping must resolve mapped labels instead of dropping them.
        _, _, idx_mapped, lbls_mapped = ml_task._resolve_adapt_inputs(
            samples=samples,
            adapt_cfg=AdaptConfig(),
            seed_labels=ml_map,
            seed_indices=[0, 1],
            hardware=None,
        )
        self.assertEqual(list(idx_mapped or []), [0, 1])
        self.assertEqual(lbls_mapped, [["tech", "ai"], ["sports", "live"]])

        # Passing Sequence seed_labels in position 2 (base signature order) must also work.
        cfg = AdaptConfig()
        resolved_cfg, _, seq_idx, seq_lbls = ml_task._resolve_adapt_inputs(
            samples=samples,
            adapt_cfg=[["tech", "ai"], ["sports", "live"]],
            seed_labels=cfg,
            seed_indices=[0, 1],
            hardware=None,
        )
        self.assertIs(resolved_cfg, cfg)
        self.assertEqual(list(seq_idx or []), [0, 1])
        self.assertEqual(seq_lbls, [["tech", "ai"], ["sports", "live"]])

    def test_image_adapt_blocks_non_lora_backbone_even_when_use_lora_false(self) -> None:
        from Sproutly.Models import TinySyntheticViT

        samples, images, _ = _make_synthetic_image_samples(n_per_class=2)
        cnn_like = TinySyntheticViT(image_size=32)
        cnn_like.supports_lora = False
        img_task = ImageClassificationTask(
            backbone=cnn_like,
            image_size=(32, 32),
            synthetic_images=images,
        )
        res = img_task.adapt(samples, use_lora=False, smoke_test=True)
        self.assertFalse(res["adapted"])
        self.assertFalse(res["rolled_back"])
        self.assertIn("does not support", res["reason"])

    def test_run_bloom_propose_forwards_cfg_audit_params_and_fast_tokenizer_workers(self) -> None:
        samples, _ = _make_synthetic_text_samples(n_per_class=2)
        txt_task = TextClassificationTask(max_length=32)
        emb = torch.nn.functional.normalize(torch.randn(len(samples), 8), dim=-1)
        ids = [s.id for s in samples]
        bloom_cfg = BloomConfig(
            max_rounds=1,
            min_cluster_size=2,
            tau_sim=0.5,
            tau_min=0.3,
            tau_margin=0.01,
            audit_sample_size=7,
            audit_boundary_ratio=0.25,
            seed=123,
        )
        with patch("Sproutly.Tasks.base.InteractiveCallbackAuditor") as mock_auditor_cls, patch(
            "Sproutly.Tasks.base.BloomEngine"
        ) as mock_engine_cls:
            mock_engine_cls.return_value.run.return_value = {"assignments": {}}
            with self.assertWarns(UserWarning):
                txt_task.propose(emb, ids, {ids[0]: ["tech"], ids[2]: ["sports"]}, bloom_cfg=bloom_cfg)
        mock_auditor_cls.assert_called_once_with(
            sample_size=7,
            boundary_ratio=0.25,
            seed=123,
            rollback_error_mode="all",
        )

        # Fast HF tokenizer must force num_workers=0 and set TOKENIZERS_PARALLELISM=false.
        class FakeFastTok:
            is_fast = True

            def __call__(self, texts: list[str], **kwargs: object) -> dict[str, torch.Tensor]:
                n = len(texts)
                return {
                    "input_ids": torch.ones((n, 8), dtype=torch.long),
                    "attention_mask": torch.ones((n, 8), dtype=torch.long),
                }

        hw = HardwareProfile(
            device="cpu",
            gpu_name="None",
            vram_gb=0.0,
            ram_gb=8.0,
            cpu_count=4,
            recommended_preset="tiny",
            batch_size=4,
            num_workers=2,
            amp_dtype="fp32",
        )
        fast_task = TextClassificationTask(max_length=8, tokenizer=FakeFastTok(), hardware=hw)
        captured_workers: list[object] = []
        orig_dl = torch.utils.data.DataLoader

        def _spy_dl(*args: object, **kwargs: object) -> object:
            captured_workers.append(kwargs.get("num_workers"))
            kwargs["num_workers"] = 0
            return orig_dl(*args, **kwargs)

        with patch("Sproutly.Tasks.text_cls.DataLoader", side_effect=_spy_dl):
            fast_task.featurize(samples, use_cache=False)
        self.assertEqual(captured_workers[0], 0)

    def test_run_bloom_propose_fallback_auditor_syncs_rollback_error_mode(self) -> None:
        samples, _ = _make_synthetic_text_samples(n_per_class=2)
        txt_task = TextClassificationTask(max_length=32)
        emb = torch.nn.functional.normalize(torch.randn(len(samples), 8), dim=-1)
        ids = [s.id for s in samples]
        bloom_cfg = BloomConfig(
            max_rounds=1,
            min_cluster_size=2,
            tau_sim=0.5,
            tau_min=0.3,
            tau_margin=0.01,
            audit_error_mode="random_only",
        )
        with patch("Sproutly.Tasks.base.BloomEngine") as mock_engine_cls:
            mock_engine_cls.return_value.run.return_value = {"assignments": {}}
            with self.assertWarns(UserWarning):
                txt_task._run_bloom_propose(
                    embeddings=emb,
                    sample_ids=ids,
                    seed_labels={ids[0]: ["tech"], ids[2]: ["sports"]},
                    bloom_cfg=bloom_cfg,
                )
        passed_auditor = mock_engine_cls.return_value.run.call_args.kwargs["auditor"]
        self.assertIsInstance(passed_auditor, InteractiveCallbackAuditor)
        self.assertEqual(passed_auditor.rollback_error_mode, "random_only")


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

    def test_custom_secret_name_lookup_and_redaction(self) -> None:
        custom_env_tok = "tok_custom_env_xyz789"
        with patch.dict("os.environ", {"MY_CUSTOM_HF_TOKEN": custom_env_tok, "HF_TOKEN": ""}, clear=False):
            resolved = get_hf_token(secret_name="MY_CUSTOM_HF_TOKEN")
            self.assertEqual(resolved, custom_env_tok)
            redacted = redact_secrets(
                f"Bearer {custom_env_tok} failed",
                secret_names=("MY_CUSTOM_HF_TOKEN", "HF_TOKEN"),
            )
            self.assertEqual(redacted, "Bearer [REDACTED] failed")

        fake_userdata = types.SimpleNamespace(
            get=MagicMock(side_effect=lambda k: "hf_colab_custom_123" if k == "MY_CUSTOM_HF_TOKEN" else None)
        )
        fake_google = types.SimpleNamespace(colab=types.SimpleNamespace(userdata=fake_userdata))
        fake_colab_pkg = types.SimpleNamespace(userdata=fake_userdata)
        with (
            patch.dict("os.environ", {"MY_CUSTOM_HF_TOKEN": "", "HF_TOKEN": ""}, clear=False),
            patch.dict(sys.modules, {"google": fake_google, "google.colab": fake_colab_pkg}),
        ):
            self.assertEqual(get_hf_token(secret_name="MY_CUSTOM_HF_TOKEN"), "hf_colab_custom_123")
            fake_userdata.get.assert_called_once_with("MY_CUSTOM_HF_TOKEN")

        fake_client = MagicMock()
        fake_client.get_secret.side_effect = lambda k: "hf_kaggle_custom_456" if k == "MY_CUSTOM_HF_TOKEN" else None
        fake_kaggle_mod = types.SimpleNamespace(UserSecretsClient=MagicMock(return_value=fake_client))
        with (
            patch.dict("os.environ", {"MY_CUSTOM_HF_TOKEN": "", "HF_TOKEN": ""}, clear=False),
            patch.dict(sys.modules, {"google": None, "google.colab": None, "kaggle_secrets": fake_kaggle_mod}),
        ):
            self.assertEqual(get_hf_token(secret_name="MY_CUSTOM_HF_TOKEN"), "hf_kaggle_custom_456")
            fake_client.get_secret.assert_called_once_with("MY_CUSTOM_HF_TOKEN")

    def test_upload_artifacts_custom_secret_filters_and_traversal_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            artifacts_dir = tmp_path / "run_out"
            artifacts_dir.mkdir()
            (artifacts_dir / "infer_state.pt").write_bytes(b"pt")
            (artifacts_dir / "metrics.json").write_text("{}", encoding="utf-8")

            custom_secret = "custom_secret_abc987"
            fake_api_instance = MagicMock()
            fake_hf_mod = types.SimpleNamespace(HfApi=MagicMock(return_value=fake_api_instance))

            with (
                patch.dict("os.environ", {"CUSTOM_TOKEN": custom_secret, "HF_TOKEN": ""}, clear=False),
                patch.dict(sys.modules, {"huggingface_hub": fake_hf_mod}),
            ):
                hub = AdapterHub(
                    repo_id="org/sproutly-weights",
                    cache_dir=tmp_path / "cache",
                    offline=False,
                    secret_name="CUSTOM_TOKEN",
                )

                with self.assertRaises(ValueError):
                    hub.upload_artifacts(artifacts_dir, path_in_repo="../escape")
                with self.assertRaises(ValueError):
                    hub.upload_artifacts(artifacts_dir, path_in_repo="/abs/path")
                with self.assertRaises(ValueError):
                    hub.upload_artifacts(artifacts_dir, path_in_repo="bad\\path")

                res = hub.upload_artifacts(
                    artifacts_dir,
                    path_in_repo="runs/demo/image_cls/",
                    commit_message="Upload demo weights",
                    private=True,
                    ignore_patterns=["checkpoints/*"],
                )
                self.assertTrue(res["pushed_remote"])
                self.assertEqual(res["path_in_repo"], "runs/demo/image_cls")
                self.assertEqual(
                    res["remote_url"],
                    "https://huggingface.co/org/sproutly-weights/tree/main/runs/demo/image_cls",
                )
                fake_api_instance.create_repo.assert_called_once_with(
                    repo_id="org/sproutly-weights",
                    repo_type="model",
                    exist_ok=True,
                    private=True,
                    token=custom_secret,
                )
                upload_call = fake_api_instance.upload_folder.call_args.kwargs
                self.assertEqual(upload_call["path_in_repo"], "runs/demo/image_cls")
                self.assertEqual(upload_call["commit_message"], "Upload demo weights")
                self.assertIn("*.db", upload_call["ignore_patterns"])
                self.assertIn(".env*", upload_call["ignore_patterns"])
                self.assertIn("checkpoints/*", upload_call["ignore_patterns"])

                fake_api_instance.upload_folder.side_effect = RuntimeError(
                    f"Auth error with {custom_secret}"
                )
                fail_res = hub.upload_artifacts(artifacts_dir, path_in_repo="weights", strict=False)
                self.assertFalse(fail_res["pushed_remote"])
                self.assertNotIn(custom_secret, fail_res["reason"])
                self.assertIn("[REDACTED]", fail_res["reason"])

    def test_has_remote_path_and_download_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            secret_tok = "hf_dl_secret_xyz123"

            offline_hub = AdapterHub(
                repo_id="org/sproutly-weights",
                token=secret_tok,
                cache_dir=tmp_path / "offline_cache",
                offline=True,
            )
            with self.assertRaises(ValueError):
                offline_hub.has_remote_path("../escape")
            with self.assertRaises(ValueError):
                offline_hub.download_artifacts("../escape", tmp_path / "out")
            with self.assertRaises(ValueError):
                offline_hub.download_artifacts("runs/demo/adapter", tmp_path / "out", required_files=["../bad"])
            self.assertFalse(offline_hub.has_remote_path("runs/demo/adapter"))
            self.assertIsNone(offline_hub.download_artifacts("runs/demo/adapter", tmp_path / "out", missing_ok=True))
            with self.assertRaises(FileNotFoundError):
                offline_hub.download_artifacts("runs/demo/adapter", tmp_path / "out", missing_ok=False)

            fake_api_instance = MagicMock()
            fake_api_instance.list_repo_files.return_value = [
                "runs/demo/image_cls/adapter/adapter_config.json",
                "runs/demo/image_cls/adapter/adapter_model.safetensors",
            ]

            def _fake_snapshot_download(
                repo_id: str,
                repo_type: str,
                token: str | None,
                allow_patterns: list[str],
                local_dir: str,
            ) -> str:
                self.assertEqual(repo_id, "org/sproutly-weights")
                self.assertEqual(repo_type, "model")
                self.assertEqual(token, secret_tok)
                self.assertEqual(allow_patterns, ["runs/demo/image_cls/adapter/adapter_config.json"])
                adapter_sub = Path(local_dir) / "runs" / "demo" / "image_cls" / "adapter"
                adapter_sub.mkdir(parents=True, exist_ok=True)
                (adapter_sub / "adapter_config.json").write_text('{"r": 8}', encoding="utf-8")
                return local_dir

            fake_hf_mod = types.SimpleNamespace(
                HfApi=MagicMock(return_value=fake_api_instance),
                snapshot_download=MagicMock(side_effect=_fake_snapshot_download),
            )

            with patch.dict(sys.modules, {"huggingface_hub": fake_hf_mod}):
                hub = AdapterHub(
                    repo_id="org/sproutly-weights",
                    token=secret_tok,
                    cache_dir=tmp_path / "cache",
                    offline=False,
                )
                self.assertTrue(
                    hub.has_remote_path(
                        "runs/demo/image_cls/adapter",
                        required_files=["adapter_config.json"],
                    )
                )
                self.assertFalse(
                    hub.has_remote_path(
                        "runs/demo/image_cls/adapter",
                        required_files=["missing.bin"],
                    )
                )

                target_dir = tmp_path / "downloaded_adapter"
                res_dir = hub.download_artifacts(
                    "runs/demo/image_cls/adapter",
                    target_dir,
                    required_files=["adapter_config.json"],
                    allow_patterns=["adapter_config.json"],
                )
                self.assertEqual(res_dir, target_dir)
                self.assertTrue((target_dir / "adapter_config.json").is_file())
                self.assertFalse((tmp_path / "cache" / "hub_tmp").exists())

                # Missing required file on remote snapshot should honor missing_ok
                self.assertIsNone(
                    hub.download_artifacts(
                        "runs/demo/image_cls/adapter",
                        tmp_path / "missing_req",
                        required_files=["not_present.safetensors"],
                        allow_patterns=["adapter_config.json"],
                        missing_ok=True,
                    )
                )

                # Remote exception must redact token
                fake_hf_mod.snapshot_download.side_effect = RuntimeError(f"Bearer {secret_tok} rejected")
                with self.assertRaises(FileNotFoundError) as ctx:
                    hub.download_artifacts("runs/demo/image_cls/adapter", tmp_path / "fail_out")
                self.assertNotIn(secret_tok, str(ctx.exception))
                self.assertIn("[REDACTED]", str(ctx.exception))
                self.assertFalse((tmp_path / "cache" / "hub_tmp").exists())

    def test_push_and_has_filtered_dataset(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            secret_tok = "hf_ds_secret_456"

            # Offline checks & missing source error
            offline_hub = AdapterHub(
                repo_id="org/sproutly-ds",
                token=secret_tok,
                cache_dir=tmp_path / "cache",
                offline=True,
                repo_type="dataset",
            )
            self.assertFalse(offline_hub.has_filtered_dataset(subset="text_cls", split="train"))
            with self.assertRaises(ValueError):
                offline_hub.has_filtered_dataset(subset="../bad", split="train")
            with self.assertRaises(FileNotFoundError):
                offline_hub.push_filtered_dataset(tmp_path / "does_not_exist")

            # Empty jsonl skips gracefully
            empty_dir = tmp_path / "empty_filtered"
            empty_dir.mkdir()
            (empty_dir / "filtered_dataset.jsonl").write_text("", encoding="utf-8")
            empty_res = offline_hub.push_filtered_dataset(empty_dir, subset="text_cls", split="train")
            self.assertFalse(empty_res["pushed_remote"])
            self.assertEqual(empty_res["num_rows"], 0)

            # Text filtered dataset push + has_filtered_dataset
            text_dir = tmp_path / "text_filtered"
            text_dir.mkdir()
            text_rows = [
                {
                    "id": "t1",
                    "modality": "text",
                    "uri_or_text": "hello gpu transformer",
                    "text": "hello gpu transformer",
                    "labels": ["tech"],
                    "label": "tech",
                    "status": "auto",
                    "confidence": 0.92,
                    "source": "bloom",
                    "round_idx": 1,
                }
            ]
            (text_dir / "filtered_dataset.jsonl").write_text(
                "\n".join(json.dumps(r) for r in text_rows) + "\n",
                encoding="utf-8",
            )
            off_res = offline_hub.push_filtered_dataset(text_dir, subset="text_cls", split="train")
            self.assertFalse(off_res["pushed_remote"])
            self.assertEqual(off_res["num_rows"], 1)

            # Image filtered dataset with real image file to test cast_column("image", Image())
            img_file = tmp_path / "cat.png"
            Image.new("RGB", (12, 12), color=(20, 40, 60)).save(img_file)
            img_jsonl = tmp_path / "img_filtered.jsonl"
            img_row = {
                "id": "i1",
                "modality": "image",
                "uri_or_text": str(img_file),
                "image": str(img_file),
                "labels": ["cat"],
                "label": "cat",
                "status": "seed",
                "confidence": 1.0,
                "source": "seed",
                "round_idx": 0,
            }
            img_jsonl.write_text(json.dumps(img_row) + "\n", encoding="utf-8")

            fake_ds = MagicMock()
            fake_ds.cast_column.return_value = fake_ds
            fake_dataset_cls = MagicMock()
            fake_dataset_cls.from_list.return_value = fake_ds
            fake_image_cls = MagicMock(return_value="IMAGE_FEATURE")

            fake_api_instance = MagicMock()
            fake_api_instance.list_repo_files.return_value = [
                "text_cls/train-00000-of-00001.parquet",
            ]
            fake_hf_mod = types.SimpleNamespace(HfApi=MagicMock(return_value=fake_api_instance))
            fake_datasets_mod = types.SimpleNamespace(
                Dataset=fake_dataset_cls,
                Image=fake_image_cls,
                get_dataset_config_names=MagicMock(return_value=["image_cls"]),
                get_dataset_split_names=MagicMock(return_value=["train"]),
            )

            with patch.dict(sys.modules, {"huggingface_hub": fake_hf_mod, "datasets": fake_datasets_mod}):
                hub = AdapterHub(
                    repo_id="org/sproutly-ds",
                    token=secret_tok,
                    cache_dir=tmp_path / "online_cache",
                    offline=False,
                    repo_type="model",
                )
                self.assertTrue(hub.has_filtered_dataset(subset="text_cls", split="train"))
                self.assertFalse(hub.has_filtered_dataset(subset="missing_cls", split="train"))

                # Fallback to datasets.get_dataset_config_names when file listing is empty
                fake_api_instance.list_repo_files.return_value = []
                self.assertTrue(hub.has_filtered_dataset(subset="image_cls", split="train"))
                self.assertFalse(hub.has_filtered_dataset(subset="image_cls", split="validation"))

                push_text_res = hub.push_filtered_dataset(
                    text_dir,
                    subset="text_cls",
                    split="train",
                    private=True,
                    commit_message="Push text filtered",
                )
                self.assertTrue(push_text_res["pushed_remote"])
                self.assertEqual(push_text_res["num_rows"], 1)
                self.assertEqual(push_text_res["remote_url"], "https://huggingface.co/datasets/org/sproutly-ds/tree/main")
                fake_api_instance.create_repo.assert_called_with(
                    repo_id="org/sproutly-ds",
                    repo_type="dataset",
                    exist_ok=True,
                    private=True,
                    token=secret_tok,
                )
                fake_ds.cast_column.assert_not_called()
                fake_ds.push_to_hub.assert_called_once_with(
                    repo_id="org/sproutly-ds",
                    config_name="text_cls",
                    split="train",
                    token=secret_tok,
                    private=True,
                    commit_message="Push text filtered",
                )

                fake_ds.push_to_hub.reset_mock()
                push_img_res = hub.push_filtered_dataset(img_jsonl, subset="image_cls", split="train")
                self.assertTrue(push_img_res["pushed_remote"])
                fake_ds.cast_column.assert_called_once_with("image", "IMAGE_FEATURE")
                fake_ds.push_to_hub.assert_called_once()

                # Error redaction on push failure
                fake_ds.push_to_hub.side_effect = RuntimeError(f"Upload failed with {secret_tok}")
                fail_res = hub.push_filtered_dataset(text_dir, subset="text_cls", split="train", strict=False)
                self.assertFalse(fail_res["pushed_remote"])
                self.assertNotIn(secret_tok, fail_res["reason"])
                self.assertIn("[REDACTED]", fail_res["reason"])
                with self.assertRaises(RuntimeError):
                    hub.push_filtered_dataset(text_dir, subset="text_cls", split="train", strict=True)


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


class TestIOEdgeCases(unittest.TestCase):
    def test_import_tabular_rejects_duplicate_sample_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "dup.csv"
            csv_path.write_text("id,text,label\ns1,hello,a\ns1,world,b\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                import_tabular(csv_path, text_col="text", label_col="label", id_col="id")

    def test_import_hf_dataset_cache_dir_avoids_ram_pil_images(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "hf_cache"
            fake_rows = [
                {"id": "img/0", "image": Image.new("RGB", (8, 8), color=(10, 20, 30)), "label": "cat"},
                {"id": "img/1", "image": Image.new("RGB", (8, 8), color=(40, 50, 60)), "label": "dog"},
            ]
            samples, labels = import_hf_dataset(
                fake_rows,
                image_col="image",
                label_col="label",
                id_col="id",
                modality="image",
                cache_dir=cache_dir,
            )
            self.assertEqual(len(samples), 2)
            self.assertEqual(labels["img/0"], ["cat"])
            for sample in samples:
                self.assertNotIn("pil_image", sample.metadata)
                self.assertTrue(Path(sample.uri_or_text).is_file())

    def test_export_predictions_folder_skips_txt_for_missing_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "folder_out"
            samples = [
                SampleRecord(id="missing_img", uri_or_text=str(Path(tmp) / "does_not_exist.png"), modality="image"),
                SampleRecord(id="valid_txt", uri_or_text="actual text content", modality="text"),
            ]
            assignments = {
                "missing_img": LabelAssignment("missing_img", ["cat"], "bloom", 1, 0.9, "auto"),
                "valid_txt": LabelAssignment("valid_txt", ["dog"], "bloom", 1, 0.9, "auto"),
            }
            with self.assertWarns(UserWarning):
                export_predictions(samples, assignments, out_dir, fmt="folder")

            self.assertFalse((out_dir / "cat" / "missing_img.txt").exists())
            self.assertTrue((out_dir / "dog" / "valid_txt.txt").is_file())
            self.assertTrue((out_dir / "manifest.jsonl").is_file())

    def test_export_filtered_dataset_single_and_multi_label(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            text_samples = [
                SampleRecord(id="s_seed", uri_or_text="seed sample text", modality="text"),
                SampleRecord(id="s_rev", uri_or_text="reviewed sample text", modality="text"),
                SampleRecord(id="s_auto_hi", uri_or_text="auto high conf text", modality="text"),
                SampleRecord(id="s_auto_lo", uri_or_text="auto low conf text", modality="text"),
                SampleRecord(id="s_unk", uri_or_text="unknown status text", modality="text"),
                SampleRecord(id="s_rq", uri_or_text="review queue text", modality="text"),
                SampleRecord(id="s_empty", uri_or_text="empty label text", modality="text"),
                SampleRecord(id="s_missing", uri_or_text="unassigned text", modality="text"),
            ]
            assignments = {
                "s_seed": LabelAssignment("s_seed", ["tech", "ai"], "seed", 0, 1.0, "seed"),
                "s_rev": LabelAssignment("s_rev", ["sports"], "human", 1, 0.95, "reviewed"),
                "s_auto_hi": LabelAssignment("s_auto_hi", ["tech"], "bloom", 1, 0.85, "auto"),
                "s_auto_lo": LabelAssignment("s_auto_lo", ["sports"], "bloom", 1, 0.45, "auto"),
                "s_unk": LabelAssignment("s_unk", ["tech"], "bloom", 1, 0.90, "unknown"),
                "s_rq": LabelAssignment("s_rq", ["sports"], "bloom", 1, 0.90, "review_queue"),
                "s_empty": LabelAssignment("s_empty", [], "bloom", 1, 0.99, "auto"),
            }

            sl_dir = tmp_path / "single_out"
            sl_res = export_filtered_dataset(
                text_samples,
                assignments,
                sl_dir,
                min_confidence=0.70,
                label_mode=LabelMode.SINGLE_LABEL,
            )
            self.assertEqual(sl_res["total_samples"], 8)
            self.assertEqual(sl_res["filtered_count"], 3)
            self.assertEqual(sl_res["skipped_count"], 5)
            self.assertEqual(sl_res["modality"], "text")
            self.assertEqual(sl_res["classes"], ["sports", "tech"])
            self.assertTrue(sl_res["jsonl_path"].is_file())
            self.assertTrue(sl_res["meta_path"].is_file())

            sl_rows = [
                json.loads(line)
                for line in sl_res["jsonl_path"].read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual([r["id"] for r in sl_rows], ["s_seed", "s_rev", "s_auto_hi"])
            self.assertEqual(sl_rows[0]["labels"], ["tech"])
            self.assertEqual(sl_rows[0]["label"], "tech")
            self.assertEqual(sl_rows[0]["text"], "seed sample text")
            self.assertNotIn("image", sl_rows[0])

            meta = json.loads(sl_res["meta_path"].read_text(encoding="utf-8"))
            self.assertEqual(meta["filtered_count"], 3)
            self.assertEqual(meta["classes"], ["sports", "tech"])

            # Multi-label mode preserves all labels and joins with label_delimiter
            ml_dir = tmp_path / "multi_out"
            ml_res = export_filtered_dataset(
                [text_samples[0], text_samples[2]],
                [assignments["s_seed"], assignments["s_auto_hi"]],
                ml_dir,
                label_delimiter=";",
                label_mode=LabelMode.MULTI_LABEL,
            )
            self.assertEqual(ml_res["classes"], ["ai", "tech"])
            ml_rows = [
                json.loads(line)
                for line in ml_res["jsonl_path"].read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(ml_rows[0]["labels"], ["tech", "ai"])
            self.assertEqual(ml_rows[0]["label"], "tech;ai")

            # Image modality populates `image` instead of `text`
            img_samples = [
                SampleRecord(id="img_0", uri_or_text="/tmp/cat.png", modality="image"),
            ]
            img_assign = [LabelAssignment("img_0", ["cat"], "bloom", 1, 0.9, "auto")]
            img_res = export_filtered_dataset(img_samples, img_assign, tmp_path / "img_out")
            self.assertEqual(img_res["modality"], "image")
            img_row = json.loads(img_res["jsonl_path"].read_text(encoding="utf-8").strip())
            self.assertEqual(img_row["image"], "/tmp/cat.png")
            self.assertNotIn("text", img_row)


if __name__ == "__main__":
    unittest.main()
