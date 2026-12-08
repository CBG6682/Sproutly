from __future__ import annotations

import copy
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
from torch.utils.data import DataLoader

from Sproutly.Core.schemas import AdaptConfig, LabelAssignment, LabelMode, SampleRecord
from Sproutly.Data.collators import MLMCollator, TSDAECollator, VisionCollator
from Sproutly.Data.datasets import ImageClassificationDataset, TextClassificationDataset
from Sproutly.Engine.adapt_guard import AdaptGuard, GuardMetrics
from Sproutly.Engine.adapt_trainer import LoRAAdaptTrainer
from Sproutly.Engine.evaluator import compute_cost_curve_auc, evaluate_predictions
from Sproutly.Models.lora_adapter import TextAdaptWrapper, VisionAdaptWrapper
from Sproutly.Models.text_backbone import TinySyntheticTextEncoder
from Sproutly.Models.vision_backbone import TinySyntheticViT
from Sproutly.Utils.repro import seed_everything


def _make_clustered_embeddings(
    num_classes: int = 3,
    per_class: int = 12,
    dim: int = 16,
    seed: int = 42,
) -> tuple[torch.Tensor, list[int]]:
    """Create well-separated synthetic embeddings with cluster labels."""
    gen = torch.Generator().manual_seed(seed)
    centers = torch.eye(num_classes, dim)
    embs = []
    labels = []
    for c in range(num_classes):
        noise = 0.08 * torch.randn(per_class, dim, generator=gen)
        pts = centers[c].unsqueeze(0) + noise
        embs.append(pts)
        labels.extend([c] * per_class)
    return torch.cat(embs, dim=0), labels


class TestAdaptGuard(unittest.TestCase):
    def test_healthy_adaptation_passes_both_tiers(self) -> None:
        before, labels = _make_clustered_embeddings(num_classes=3, per_class=10, dim=16, seed=11)
        gen = torch.Generator().manual_seed(12)
        after = before + 0.02 * torch.randn_like(before, generator=gen)

        seed_indices = [0, 1, 10, 11, 20, 21]
        seed_labels = [labels[i] for i in seed_indices]

        guard = AdaptGuard(AdaptConfig())
        metrics = guard.evaluate(before, after, seed_indices=seed_indices, seed_labels=seed_labels)

        self.assertIsInstance(metrics, GuardMetrics)
        self.assertTrue(metrics.passed, f"Expected guard to pass, reasons={metrics.reasons}")
        self.assertGreaterEqual(metrics.knn_stability, 0.45)
        self.assertGreater(metrics.effective_rank, 1.5)
        self.assertEqual(metrics.loso_accuracy, 1.0)
        self.assertEqual(metrics.reasons, [])

    def test_collapsed_embeddings_fail_guard(self) -> None:
        before, labels = _make_clustered_embeddings(num_classes=3, per_class=10, dim=16, seed=21)
        # Collapse all vectors onto a single direction
        collapsed = torch.zeros_like(before)
        collapsed[:, 0] = 1.0
        collapsed[:, 1] = 1e-4 * torch.arange(before.shape[0], dtype=torch.float32)

        guard = AdaptGuard(AdaptConfig())
        metrics = guard.evaluate(before, collapsed)

        self.assertFalse(metrics.passed)
        self.assertLess(metrics.effective_rank, 1.2)
        self.assertTrue(len(metrics.reasons) >= 1)

    def test_scrambled_embeddings_fail_knn_stability(self) -> None:
        before, _ = _make_clustered_embeddings(num_classes=3, per_class=12, dim=16, seed=31)
        gen = torch.Generator().manual_seed(99)
        scrambled = torch.randn(before.shape, generator=gen)

        guard = AdaptGuard(AdaptConfig())
        metrics = guard.evaluate(before, scrambled)

        self.assertFalse(metrics.passed)
        self.assertLess(metrics.knn_stability, 0.45)

    def test_loso_degradation_triggers_failure(self) -> None:
        before, labels = _make_clustered_embeddings(num_classes=3, per_class=10, dim=16, seed=41)
        after = before.clone()
        seed_indices = [0, 1, 10, 11, 20, 21]
        seed_labels = [labels[i] for i in seed_indices]

        # Corrupt only seed embeddings by shifting by 1 so each seed's 1-NN has another class
        after[seed_indices] = torch.roll(before[seed_indices], shifts=1, dims=0)

        guard = AdaptGuard(AdaptConfig())
        metrics = guard.evaluate(before, after, seed_indices=seed_indices, seed_labels=seed_labels)

        self.assertFalse(metrics.passed)
        self.assertIsNotNone(metrics.loso_accuracy)
        self.assertLess(metrics.loso_accuracy, 1.0)
        self.assertTrue(any("LOSO" in r for r in metrics.reasons))

    def test_edge_cases_small_n_subsampling_and_nan(self) -> None:
        guard = AdaptGuard(max_silhouette_samples=20, knn_k=10, seed=42)

        # N < knn_k
        small_b = torch.eye(4, 8)
        small_a = small_b + 0.01
        res_small = guard.evaluate(small_b, small_a)
        self.assertTrue(res_small.passed)

        # N = 1 and N = 0
        self.assertTrue(guard.evaluate(torch.ones(1, 4), torch.ones(1, 4)).passed)
        self.assertTrue(guard.evaluate(torch.empty(0, 4), torch.empty(0, 4)).passed)

        # N > max_silhouette_samples (subsampling path)
        big_b, _ = _make_clustered_embeddings(num_classes=4, per_class=10, dim=12, seed=5)
        res_big = guard.evaluate(big_b, big_b.clone())
        self.assertTrue(res_big.passed)

        # NaN in adapted embeddings
        nan_a = small_b.clone()
        nan_a[0, 0] = float("nan")
        res_nan = guard.evaluate(small_b, nan_a)
        self.assertFalse(res_nan.passed)

    def test_one_shot_loso_returns_none_and_respects_max_samples(self) -> None:
        before, labels = _make_clustered_embeddings(num_classes=3, per_class=8, dim=12, seed=7)
        # Exactly 1 seed per class -> no class has >= 2 seeds -> loso_accuracy must be None.
        one_shot_indices = [0, 8, 16]
        one_shot_labels = [labels[i] for i in one_shot_indices]
        guard = AdaptGuard(max_silhouette_samples=12, knn_k=5, seed=42)
        with patch("Sproutly.Engine.adapt_guard._compute_knn_stability", return_value=1.0) as mock_knn:
            metrics = guard.evaluate(
                before,
                before.clone(),
                seed_indices=one_shot_indices,
                seed_labels=one_shot_labels,
            )
            self.assertEqual(mock_knn.call_args.kwargs["max_samples"], 12)
        self.assertIsNone(metrics.loso_accuracy)
        self.assertTrue(metrics.passed)


class TestLoRAAdaptTrainer(unittest.TestCase):
    def _build_vision_setup(
        self,
        num_samples: int = 8,
        batch_size: int = 4,
    ) -> tuple[VisionAdaptWrapper, DataLoader]:
        seed_everything(42)
        samples = [
            SampleRecord(id=f"img_{i}", uri_or_text=f"img_{i}", modality="image")
            for i in range(num_samples)
        ]
        synth = {f"img_{i}": torch.rand(3, 32, 32) for i in range(num_samples)}
        ds = ImageClassificationDataset(
            samples,
            synthetic_images=synth,
            allow_synthetic_fallback=True,
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=VisionCollator())
        backbone = TinySyntheticViT(
            image_size=32,
            patch_size=8,
            in_chans=3,
            embed_dim=32,
            depth=2,
            num_heads=4,
        )
        wrapper = VisionAdaptWrapper(backbone, objective="simmim")
        return wrapper, loader

    def test_smoke_test_vision_and_text_wrappers(self) -> None:
        cfg = AdaptConfig()
        cfg.training.epochs = 3
        cfg.training.grad_accum_steps = 2

        trainer = LoRAAdaptTrainer()

        # Vision smoke test
        v_wrapper, v_loader = self._build_vision_setup(num_samples=8, batch_size=2)
        v_res = trainer.train(v_wrapper, v_loader, cfg, device="cpu", smoke_test=True)
        self.assertEqual(v_res["epochs_completed"], 1)
        self.assertEqual(v_res["steps_completed"], 1)
        self.assertTrue(torch.isfinite(torch.tensor(v_res["final_loss"])))

        # Text smoke test with MLMCollator
        txt_samples = [
            SampleRecord(id=f"txt_{i}", uri_or_text=f"sample sentence number {i}", modality="text")
            for i in range(6)
        ]
        txt_ds = TextClassificationDataset(txt_samples)
        txt_loader = DataLoader(
            txt_ds,
            batch_size=2,
            shuffle=False,
            collate_fn=MLMCollator(max_length=16, vocab_size=256, seed=42),
        )
        t_backbone = TinySyntheticTextEncoder(
            vocab_size=256,
            embed_dim=32,
            depth=2,
            num_heads=4,
            max_length=16,
        )
        t_wrapper = TextAdaptWrapper(t_backbone, objective="mlm", vocab_size=256)
        t_res = trainer.train(t_wrapper, txt_loader, cfg, device="cpu", smoke_test=True)
        self.assertEqual(t_res["epochs_completed"], 1)
        self.assertTrue(torch.isfinite(torch.tensor(t_res["final_loss"])))

    def test_checkpoint_save_and_resume_exact_match(self) -> None:
        cfg_full = AdaptConfig()
        cfg_full.training.epochs = 2
        cfg_full.training.grad_accum_steps = 1
        cfg_full.training.lr = 1e-3
        cfg_full.training.seed = 123

        trainer = LoRAAdaptTrainer()

        # Baseline uninterrupted 2-epoch run saving per-epoch checkpoints
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir)
            wrapper_full, loader_full = self._build_vision_setup(num_samples=8, batch_size=4)
            initial_state = copy.deepcopy(wrapper_full.state_dict())
            res_full = trainer.train(
                wrapper_full,
                loader_full,
                cfg_full,
                device="cpu",
                checkpoint_dir=ckpt_dir,
            )

            epoch0_ckpt = ckpt_dir / "checkpoint_epoch_0.pt"
            self.assertTrue(epoch0_ckpt.exists())

            # Confirm training actually updated weights from initial_state
            self.assertTrue(
                any(
                    not torch.equal(wrapper_full.state_dict()[k], initial_state[k])
                    for k in initial_state
                )
            )
            # Fresh wrapper and loader instances simulating process resume from epoch 0 -> 2
            wrapper_resumed, loader_resumed = self._build_vision_setup(num_samples=8, batch_size=4)
            res_resumed = trainer.train(
                wrapper_resumed,
                loader_resumed,
                cfg_full,
                device="cpu",
                resume_from=epoch0_ckpt,
            )

            self.assertEqual(res_resumed["epochs_completed"], res_full["epochs_completed"])
            self.assertEqual(res_resumed["steps_completed"], res_full["steps_completed"])
            for l_full, l_res in zip(res_full["step_losses"], res_resumed["step_losses"]):
                self.assertAlmostEqual(l_full, l_res, places=6)
            for name, p_full in wrapper_full.state_dict().items():
                p_res = wrapper_resumed.state_dict()[name]
                self.assertTrue(
                    torch.allclose(p_full, p_res, atol=1e-6),
                    f"Parameter mismatch after resume at {name}",
                )

    def test_resume_fp16_checkpoint_on_cpu(self) -> None:
        cfg = AdaptConfig()
        cfg.training.epochs = 2
        cfg.training.amp_dtype = "fp16"
        cfg.training.seed = 7

        trainer = LoRAAdaptTrainer()
        wrapper, loader = self._build_vision_setup(num_samples=4, batch_size=2)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "fp16_ckpt.pt"
            cfg_e1 = copy.deepcopy(cfg)
            cfg_e1.training.epochs = 1
            trainer.train(
                wrapper,
                loader,
                cfg_e1,
                device="cpu",
                amp_dtype="fp16",
                checkpoint_dir=tmpdir,
            )
            saved_path = Path(tmpdir) / "last_checkpoint.pt"
            payload = torch.load(saved_path, map_location="cpu", weights_only=False)
            # Simulate a checkpoint captured with CUDA fp16 GradScaler state
            payload["scaler"] = {
                "scale": 65536.0,
                "growth_factor": 2.0,
                "backoff_factor": 0.5,
                "growth_interval": 2000,
                "_growth_tracker": 0,
            }
            torch.save(payload, ckpt_path)

            resumed_wrapper, resumed_loader = self._build_vision_setup(num_samples=4, batch_size=2)
            res = trainer.train(
                resumed_wrapper,
                resumed_loader,
                cfg,
                device="cpu",
                amp_dtype="fp16",
                resume_from=ckpt_path,
            )
            self.assertEqual(res["epochs_completed"], 2)
            self.assertTrue(torch.isfinite(torch.tensor(res["final_loss"])))

    def test_trainable_only_checkpoint_size_and_fp16_overflow_skips_scheduler(self) -> None:
        cfg = AdaptConfig()
        cfg.training.epochs = 1
        cfg.training.grad_accum_steps = 1
        cfg.training.lr = 1e-3

        trainer = LoRAAdaptTrainer()
        wrapper, loader = self._build_vision_setup(num_samples=4, batch_size=2)
        # Freeze backbone parameters so checkpoint saves only trainable head/adapter weights.
        for param in wrapper.backbone.parameters():
            param.requires_grad = False

        with tempfile.TemporaryDirectory() as tmpdir:
            res = trainer.train(wrapper, loader, cfg, device="cpu", checkpoint_dir=tmpdir)
            self.assertEqual(res["steps_completed"], 2)
            payload = torch.load(Path(tmpdir) / "last_checkpoint.pt", map_location="cpu", weights_only=False)
            self.assertTrue(payload.get("trainable_only"))
            self.assertTrue(all(not k.startswith("backbone.") for k in payload["model"]))

        # Simulate CUDA FP16 GradScaler overflow on step 1 (scale drops) -> scheduler.step() skipped,
        # and normal step on step 2 (scale unchanged) -> optimizer & scheduler step applied.
        wrapper2, loader2 = self._build_vision_setup(num_samples=4, batch_size=2)
        fake_scaler = MagicMock()
        fake_scaler.scale.side_effect = lambda loss: loss
        fake_scaler.get_scale.side_effect = [65536.0, 32768.0, 32768.0, 32768.0]
        step_calls = {"count": 0}

        def _fake_scaler_step(opt: torch.optim.Optimizer) -> None:
            step_calls["count"] += 1
            if step_calls["count"] > 1:
                opt.step()

        fake_scaler.step.side_effect = _fake_scaler_step

        with (
            patch("Sproutly.Engine.adapt_trainer.resolve_amp_dtype", return_value=torch.float16),
            patch("torch.amp.GradScaler", return_value=fake_scaler),
            patch.object(torch.Tensor, "to", new=lambda self, *a, **kw: self),
            patch.object(torch.nn.Module, "to", new=lambda self, *a, **kw: self),
        ):
            res_ovf = trainer.train(wrapper2, loader2, cfg, device="cuda", amp_dtype="fp16")
        # First step overflowed (skipped), second step succeeded -> steps_completed == 1.
        self.assertEqual(res_ovf["steps_completed"], 1)
        self.assertEqual(len(res_ovf["lrs"]), 2)

    def test_load_checkpoint_keeps_adamw_step_on_cpu_for_cuda_resume(self) -> None:
        cfg = AdaptConfig()
        cfg.training.epochs = 1
        cfg.training.grad_accum_steps = 1
        cfg.training.lr = 1e-3

        trainer = LoRAAdaptTrainer()
        wrapper, loader = self._build_vision_setup(num_samples=4, batch_size=2)

        with tempfile.TemporaryDirectory() as tmpdir:
            trainer.train(wrapper, loader, cfg, device="cpu", checkpoint_dir=tmpdir)
            ckpt_path = Path(tmpdir) / "last_checkpoint.pt"

            fresh_wrapper, _ = self._build_vision_setup(num_samples=4, batch_size=2)
            opt = torch.optim.AdamW(
                [p for p in fresh_wrapper.parameters() if p.requires_grad],
                lr=1e-3,
            )

            real_torch_load = torch.load
            seen_map_locations: list[object] = []

            def _spy_load(*args: object, **kwargs: object) -> object:
                seen_map_locations.append(kwargs.get("map_location"))
                return real_torch_load(*args, **kwargs)

            with patch("Sproutly.Engine.adapt_trainer.torch.load", side_effect=_spy_load):
                LoRAAdaptTrainer.load_checkpoint(
                    ckpt_path,
                    fresh_wrapper,
                    optimizer=opt,
                    device="cuda",
                    restore_rng=False,
                )

            self.assertEqual(seen_map_locations, ["cpu"])
            self.assertGreater(len(opt.state), 0)
            for state in opt.state.values():
                if "step" in state and isinstance(state["step"], torch.Tensor):
                    self.assertEqual(state["step"].device.type, "cpu")

    def test_differential_backbone_lr_scale_and_resume_exact_match(self) -> None:
        cfg = AdaptConfig()
        cfg.training.epochs = 2
        cfg.training.grad_accum_steps = 1
        cfg.training.lr = 1e-3
        cfg.training.backbone_lr_scale = 0.25
        cfg.training.warmup_ratio = 0.0
        cfg.training.seed = 77

        trainer = LoRAAdaptTrainer()
        created_optimizers: list[torch.optim.Optimizer] = []
        orig_adamw = torch.optim.AdamW

        def _spy_adamw(*args: object, **kwargs: object) -> torch.optim.Optimizer:
            opt = orig_adamw(*args, **kwargs)
            created_optimizers.append(opt)
            return opt

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir)
            wrapper_full, loader_full = self._build_vision_setup(num_samples=8, batch_size=4)
            initial_state = copy.deepcopy(wrapper_full.state_dict())

            with patch("Sproutly.Engine.adapt_trainer.torch.optim.AdamW", side_effect=_spy_adamw):
                res_full = trainer.train(
                    wrapper_full,
                    loader_full,
                    cfg,
                    device="cpu",
                    checkpoint_dir=ckpt_dir,
                )

            self.assertEqual(len(created_optimizers), 1)
            opt_full = created_optimizers[0]
            self.assertEqual(len(opt_full.param_groups), 2)
            head_ids = {id(p) for p in wrapper_full.head.parameters() if p.requires_grad}
            backbone_ids = {id(p) for p in wrapper_full.backbone.parameters() if p.requires_grad}
            self.assertEqual({id(p) for p in opt_full.param_groups[0]["params"]}, head_ids)
            self.assertEqual({id(p) for p in opt_full.param_groups[1]["params"]}, backbone_ids)
            self.assertAlmostEqual(opt_full.param_groups[0]["initial_lr"], 1e-3, places=8)
            self.assertAlmostEqual(opt_full.param_groups[1]["initial_lr"], 0.25 * 1e-3, places=8)

            self.assertTrue(all(math.isfinite(g) and g > 0.0 for g in res_full["grad_norms"]))
            self.assertTrue(
                any(
                    not torch.equal(wrapper_full.state_dict()[k], initial_state[k])
                    for k in initial_state
                    if k.startswith("head.")
                )
            )
            self.assertTrue(
                any(
                    not torch.equal(wrapper_full.state_dict()[k], initial_state[k])
                    for k in initial_state
                    if k.startswith("backbone.")
                )
            )

            epoch0_ckpt = ckpt_dir / "checkpoint_epoch_0.pt"
            self.assertTrue(epoch0_ckpt.exists())
            wrapper_resumed, loader_resumed = self._build_vision_setup(num_samples=8, batch_size=4)
            with patch("Sproutly.Engine.adapt_trainer.torch.optim.AdamW", side_effect=_spy_adamw):
                res_resumed = trainer.train(
                    wrapper_resumed,
                    loader_resumed,
                    cfg,
                    device="cpu",
                    resume_from=epoch0_ckpt,
                )

            self.assertEqual(len(created_optimizers), 2)
            self.assertEqual(len(created_optimizers[1].param_groups), 2)
            self.assertEqual(res_resumed["epochs_completed"], res_full["epochs_completed"])
            self.assertEqual(res_resumed["steps_completed"], res_full["steps_completed"])
            for l_full, l_res in zip(res_full["step_losses"], res_resumed["step_losses"]):
                self.assertAlmostEqual(l_full, l_res, places=6)
            for lr_full, lr_res in zip(res_full["lrs"], res_resumed["lrs"]):
                self.assertAlmostEqual(lr_full, lr_res, places=8)
            for name, p_full in wrapper_full.state_dict().items():
                p_res = wrapper_resumed.state_dict()[name]
                self.assertTrue(
                    torch.allclose(p_full, p_res, atol=1e-6),
                    f"Parameter mismatch after 2-group resume at {name}",
                )

        # Verify backbone-only wrapper (e.g., SimCSE) uses 1 param group scaled by backbone_lr_scale.
        txt_samples = [
            SampleRecord(id=f"txt_{i}", uri_or_text=f"sample sentence number {i}", modality="text")
            for i in range(4)
        ]
        txt_ds = TextClassificationDataset(txt_samples)
        txt_loader = DataLoader(
            txt_ds,
            batch_size=2,
            shuffle=False,
            collate_fn=TSDAECollator(max_length=16, delete_prob=0.20, vocab_size=256, seed=42),
        )
        t_backbone = TinySyntheticTextEncoder(
            vocab_size=256,
            embed_dim=32,
            depth=2,
            num_heads=4,
            max_length=16,
        )
        t_wrapper = TextAdaptWrapper(t_backbone, objective="simcse", vocab_size=256, temperature=0.10)
        simcse_optimizers: list[torch.optim.Optimizer] = []

        def _spy_simcse_adamw(*args: object, **kwargs: object) -> torch.optim.Optimizer:
            opt = orig_adamw(*args, **kwargs)
            simcse_optimizers.append(opt)
            return opt

        with patch("Sproutly.Engine.adapt_trainer.torch.optim.AdamW", side_effect=_spy_simcse_adamw):
            t_res = trainer.train(t_wrapper, txt_loader, cfg, device="cpu", smoke_test=True)
        self.assertEqual(len(simcse_optimizers), 1)
        self.assertEqual(len(simcse_optimizers[0].param_groups), 1)
        self.assertAlmostEqual(simcse_optimizers[0].param_groups[0]["initial_lr"], 0.25 * 1e-3, places=8)
        self.assertTrue(math.isfinite(t_res["final_loss"]))


class TestEvaluator(unittest.TestCase):
    def test_evaluate_predictions_single_label(self) -> None:
        gt = {
            "s0": ["cat"],
            "s1": ["cat"],
            "s2": ["dog"],
            "s3": ["dog"],
            "s4": ["bird"],
        }
        assigns = {
            "s0": LabelAssignment("s0", ["cat"], "seed", 0, 1.0, "seed"),
            "s1": LabelAssignment("s1", ["cat"], "auto", 1, 0.9, "auto"),
            "s2": LabelAssignment("s2", ["cat"], "auto", 1, 0.7, "auto"),
            "s3": LabelAssignment("s3", ["dog"], "reviewed", 1, 1.0, "reviewed"),
            "s4": LabelAssignment("s4", [], "unknown", 1, 0.0, "unknown"),
        }
        metrics = evaluate_predictions(assigns, gt, LabelMode.SINGLE_LABEL)
        self.assertAlmostEqual(metrics["accuracy"], 3.0 / 5.0)
        self.assertAlmostEqual(metrics["coverage"], 4.0 / 5.0)
        self.assertAlmostEqual(metrics["auto_count"], 2.0)
        self.assertAlmostEqual(metrics["unknown_count"], 1.0)
        self.assertAlmostEqual(metrics["auto_accuracy"], 0.5)
        self.assertGreater(metrics["macro_f1"], 0.0)
        self.assertGreater(metrics["micro_f1"], 0.0)

    def test_evaluate_predictions_multi_label_and_all_unknown(self) -> None:
        gt = {
            "m0": ["a", "b"],
            "m1": ["b", "c"],
            "m2": ["a"],
        }
        assigns = [
            LabelAssignment("m0", ["a", "b"], "auto", 1, 0.9, "auto"),
            LabelAssignment("m1", ["b"], "auto", 1, 0.8, "auto"),
            LabelAssignment("m2", ["unknown"], "unknown", 1, 0.0, "unknown"),
        ]
        metrics = evaluate_predictions(assigns, gt, LabelMode.MULTI_LABEL)
        self.assertAlmostEqual(metrics["accuracy"], 1.0 / 3.0)
        self.assertAlmostEqual(metrics["coverage"], 2.0 / 3.0)
        self.assertAlmostEqual(metrics["auto_count"], 2.0)
        self.assertAlmostEqual(metrics["unknown_count"], 1.0)

        all_unknown = [
            LabelAssignment("m0", [], "unknown", 1, 0.0, "unknown"),
            LabelAssignment("m1", [], "review_queue", 1, 0.2, "review_queue"),
        ]
        res_unk = evaluate_predictions(all_unknown, gt, LabelMode.MULTI_LABEL)
        self.assertEqual(res_unk["accuracy"], 0.0)
        self.assertEqual(res_unk["macro_f1"], 0.0)
        self.assertEqual(res_unk["micro_f1"], 0.0)
        self.assertEqual(res_unk["coverage"], 0.0)
        self.assertEqual(res_unk["unknown_count"], 3.0)

        empty_res = evaluate_predictions({}, {}, LabelMode.SINGLE_LABEL)
        self.assertEqual(empty_res["accuracy"], 0.0)

    def test_evaluator_hallucinated_class_and_empty_gt_unknown_multilabel(self) -> None:
        # Hallucinated class 'zebra' must penalize macro_f1 and micro_f1.
        gt = {"s0": ["cat"], "s1": ["cat"]}
        assigns = {
            "s0": LabelAssignment("s0", ["cat"], "auto", 1, 0.9, "auto"),
            "s1": LabelAssignment("s1", ["zebra"], "auto", 1, 0.8, "auto"),
        }
        metrics = evaluate_predictions(assigns, gt, LabelMode.SINGLE_LABEL)
        self.assertAlmostEqual(metrics["micro_f1"], 0.5, places=5)
        self.assertAlmostEqual(metrics["macro_f1"], 1.0 / 3.0, places=5)

        # In MULTI_LABEL, an unknown sample with empty GT must NOT count as correct_total.
        gt_ml = {"m0": ["a"], "m1": []}
        assigns_ml = {
            "m0": LabelAssignment("m0", ["a"], "auto", 1, 0.9, "auto"),
            "m1": LabelAssignment("m1", [], "unknown", 1, 0.0, "unknown"),
        }
        metrics_ml = evaluate_predictions(assigns_ml, gt_ml, LabelMode.MULTI_LABEL)
        self.assertAlmostEqual(metrics_ml["accuracy"], 0.5, places=5)
        self.assertAlmostEqual(metrics_ml["unknown_count"], 1.0, places=5)

    def test_compute_cost_curve_auc(self) -> None:
        self.assertAlmostEqual(compute_cost_curve_auc([0, 10, 20], [0.0, 0.5, 1.0]), 0.5)
        # Unsorted input produces identical normalized AUC
        self.assertAlmostEqual(compute_cost_curve_auc([20, 0, 10], [1.0, 0.0, 0.5]), 0.5)
        self.assertAlmostEqual(compute_cost_curve_auc([5], [0.8]), 0.8)
        self.assertEqual(compute_cost_curve_auc([], []), 0.0)
        with self.assertRaises(ValueError):
            compute_cost_curve_auc([1, 2], [0.5])


if __name__ == "__main__":
    unittest.main()
