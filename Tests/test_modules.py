from __future__ import annotations

import unittest
from pathlib import Path

import torch

from Sproutly.Core import AdaptConfig, BloomConfig
from Sproutly.Modules import (
    MAELightDecoder,
    MLMHead,
    PatchMaskGenerator,
    SimCSELoss,
    SimMIMHead,
    TSDAELoss,
    compute_medoid,
    cosine_prototype_scores,
    effective_rank_fp32,
    ema_update_prototype,
    l2_normalize_fp32,
    select_candidates_multi_label,
    select_candidates_single_label,
)
from Sproutly.Modules.bloom_ops import (
    calibrate_tau_thresholds,
    center_and_normalize_fp32,
)


def _assert_finite_grads(
    test_case: unittest.TestCase,
    module: torch.nn.Module,
    extra_tensors: list[torch.Tensor] | None = None,
) -> None:
    """Verify all trainable parameters and optional input tensors have finite grads."""
    for name, param in module.named_parameters():
        if param.requires_grad:
            test_case.assertIsNotNone(param.grad, f"Missing gradient for {name}")
            test_case.assertTrue(
                torch.isfinite(param.grad).all().item(),
                f"Non-finite gradient for {name}",
            )
    if extra_tensors:
        for idx, tensor in enumerate(extra_tensors):
            test_case.assertIsNotNone(
                tensor.grad, f"Missing gradient for extra tensor {idx}"
            )
            test_case.assertTrue(
                torch.isfinite(tensor.grad).all().item(),
                f"Non-finite gradient for extra tensor {idx}",
            )


class TestVisionModules(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_patch_mask_generator_curriculum_and_edges(self) -> None:
        gen = PatchMaskGenerator(patch_size=8, mask_ratio_start=0.25, mask_ratio_end=0.75)
        mask_start = gen(batch_size=3, height=32, width=32, progress=0.0)
        mask_end = gen(batch_size=3, height=32, width=32, progress=1.0)

        self.assertEqual(mask_start.shape, (3, 4, 4))
        self.assertEqual(mask_start.dtype, torch.bool)
        self.assertTrue((mask_start.sum(dim=(1, 2)) == 4).all().item())
        self.assertTrue((mask_end.sum(dim=(1, 2)) == 12).all().item())

        # B=1 and N_p=1 edge case.
        single_gen = PatchMaskGenerator(patch_size=16, mask_ratio_start=0.4, mask_ratio_end=0.75)
        mask_single = single_gen(batch_size=1, height=16, width=16, progress=0.5)
        self.assertEqual(mask_single.shape, (1, 1, 1))
        self.assertTrue(mask_single.all().item())

        with self.assertRaises(ValueError):
            gen(batch_size=2, height=30, width=32)

    def test_simmim_head_shape_dtype_grads_and_edges(self) -> None:
        head = SimMIMHead(embed_dim=32, patch_size=8, in_chans=3)
        images = torch.randn(2, 3, 32, 32)
        tokens = torch.randn(2, 16, 32, requires_grad=True)
        mask = PatchMaskGenerator(patch_size=8)(2, 32, 32, progress=0.5)

        loss, pred = head(tokens, images, mask)
        self.assertEqual(loss.ndim, 0)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertEqual(pred.shape, (2, 3, 32, 32))
        self.assertEqual(pred.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss).item())

        loss.backward()
        _assert_finite_grads(self, head, [tokens])

        # With CLS token + bfloat16 input + B=1.
        head_bf16 = SimMIMHead(embed_dim=32, patch_size=8, in_chans=3).to(torch.bfloat16)
        tokens_cls = torch.randn(1, 17, 32, dtype=torch.bfloat16, requires_grad=True)
        images_bf16 = torch.randn(1, 3, 32, 32, dtype=torch.bfloat16)
        mask_one = torch.ones(1, 4, 4, dtype=torch.bool)
        loss_bf16, pred_bf16 = head_bf16(tokens_cls, images_bf16, mask_one)
        self.assertEqual(loss_bf16.dtype, torch.float32)
        self.assertEqual(pred_bf16.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(loss_bf16).item())

        # Empty mask and N_p=1 edge cases.
        empty_mask = torch.zeros(1, 4, 4, dtype=torch.bool)
        loss_empty, _ = head_bf16(tokens_cls, images_bf16, empty_mask)
        self.assertEqual(loss_empty.item(), 0.0)

        head_1p = SimMIMHead(embed_dim=16, patch_size=16, in_chans=3)
        loss_1p, pred_1p = head_1p(
            torch.randn(1, 1, 16),
            torch.randn(1, 3, 16, 16),
            torch.ones(1, 1, 1, dtype=torch.bool),
        )
        self.assertEqual(pred_1p.shape, (1, 3, 16, 16))
        self.assertTrue(torch.isfinite(loss_1p).item())

    def test_mae_light_decoder_shape_dtype_grads_and_edges(self) -> None:
        decoder = MAELightDecoder(
            encoder_dim=32,
            decoder_dim=24,
            depth=2,
            num_heads=3,
            patch_size=8,
            in_chans=3,
            max_patches=64,
        )
        images = torch.randn(2, 3, 32, 32)
        tokens = torch.randn(2, 17, 32, requires_grad=True)  # Includes CLS token.
        mask = PatchMaskGenerator(patch_size=8)(2, 32, 32, progress=0.5)

        loss, pred_patches = decoder(tokens, images, mask)
        self.assertEqual(loss.ndim, 0)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertEqual(pred_patches.shape, (2, 16, 3 * 8 * 8))
        self.assertTrue(torch.isfinite(loss).item())

        loss.backward()
        _assert_finite_grads(self, decoder, [tokens])

        # Empty mask and B=1, N_p=1 edge cases.
        decoder_bf16 = MAELightDecoder(
            encoder_dim=16,
            decoder_dim=12,
            depth=1,
            num_heads=3,
            patch_size=16,
            in_chans=3,
            max_patches=16,
        ).to(torch.bfloat16)
        tokens_1p = torch.randn(1, 1, 16, dtype=torch.bfloat16)
        images_1p = torch.randn(1, 3, 16, 16, dtype=torch.bfloat16)
        loss_empty, pred_empty = decoder_bf16(
            tokens_1p, images_1p, torch.zeros(1, 1, 1, dtype=torch.bool)
        )
        self.assertEqual(loss_empty.dtype, torch.float32)
        self.assertEqual(pred_empty.dtype, torch.bfloat16)
        self.assertEqual(loss_empty.item(), 0.0)

    def test_mae_light_decoder_dynamic_pos_embed_over_max_patches(self) -> None:
        # Simulate DINOv2 518x518 with patch_size=14 -> 37x37 = 1369 patches > max_patches=1024.
        decoder = MAELightDecoder(
            encoder_dim=32,
            decoder_dim=24,
            depth=1,
            num_heads=3,
            patch_size=14,
            in_chans=3,
            max_patches=1024,
            allow_dynamic_pos_embed=True,
        )
        images = torch.randn(1, 3, 518, 518)
        tokens = torch.randn(1, 1370, 32, requires_grad=True)  # 1369 patches + CLS.
        mask = torch.zeros(1, 37, 37, dtype=torch.bool)
        mask[:, ::2, ::2] = True

        loss, pred_patches = decoder(tokens, images, mask)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertEqual(pred_patches.shape, (1, 1369, 3 * 14 * 14))
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        _assert_finite_grads(self, decoder, [tokens])

        # Fallback path when max_patches=1 and N_p=4.
        tiny_decoder = MAELightDecoder(
            encoder_dim=16,
            decoder_dim=12,
            depth=1,
            num_heads=3,
            patch_size=8,
            in_chans=3,
            max_patches=1,
            allow_dynamic_pos_embed=True,
        )
        loss_tiny, pred_tiny = tiny_decoder(
            torch.randn(1, 4, 16),
            torch.randn(1, 3, 16, 16),
            torch.ones(1, 2, 2, dtype=torch.bool),
        )
        self.assertEqual(pred_tiny.shape, (1, 4, 3 * 8 * 8))
        loss_tiny.backward()
        _assert_finite_grads(self, tiny_decoder)

        # Strict mode rejects N_p > max_patches.
        strict_decoder = MAELightDecoder(
            encoder_dim=16,
            decoder_dim=12,
            depth=1,
            num_heads=3,
            patch_size=14,
            in_chans=3,
            max_patches=1024,
            allow_dynamic_pos_embed=False,
        )
        with self.assertRaises(ValueError):
            strict_decoder(tokens.detach(), images, mask)


class TestNLPObjectives(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_mlm_head_grads_and_all_ignored_labels(self) -> None:
        head = MLMHead(hidden_dim=32, vocab_size=50)
        hidden = torch.randn(2, 6, 32, requires_grad=True)
        labels = torch.tensor(
            [[1, -100, 4, -100, -100, 10], [-100, 7, -100, -100, 2, -100]],
            dtype=torch.long,
        )
        loss = head(hidden, labels)
        self.assertEqual(loss.ndim, 0)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        _assert_finite_grads(self, head, [hidden])

        # All labels == -100 and B=1, T=1 with bfloat16.
        head_bf16 = MLMHead(hidden_dim=16, vocab_size=20).to(torch.bfloat16)
        hidden_1 = torch.randn(1, 1, 16, dtype=torch.bfloat16, requires_grad=True)
        labels_ignored = torch.tensor([[-100]], dtype=torch.long)
        loss_ignored = head_bf16(hidden_1, labels_ignored)
        self.assertEqual(loss_ignored.dtype, torch.float32)
        self.assertEqual(loss_ignored.item(), 0.0)
        loss_ignored.backward()
        _assert_finite_grads(self, head_bf16, [hidden_1])

    def test_mlm_head_with_tied_weight(self) -> None:
        vocab_size, hidden_dim = 500, 32
        frozen_emb = torch.nn.Parameter(torch.randn(vocab_size, hidden_dim), requires_grad=False)
        head = MLMHead(hidden_dim=hidden_dim, vocab_size=vocab_size, tied_weight=frozen_emb)
        self.assertIsNone(head.decoder)

        trainable_params = sum(p.numel() for p in head.parameters() if p.requires_grad)
        expected_trainable = (hidden_dim * hidden_dim + hidden_dim) + (2 * hidden_dim) + vocab_size
        self.assertEqual(trainable_params, expected_trainable)

        hidden = torch.randn(2, 5, hidden_dim, requires_grad=True)
        labels = torch.tensor(
            [[10, -100, 42, -100, 7], [-100, 99, -100, 0, -100]],
            dtype=torch.long,
        )
        loss = head(hidden, labels)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        _assert_finite_grads(self, head, [hidden])
        self.assertIsNone(frozen_emb.grad)

        # Trainable tied_weight in bfloat16 also receives finite gradients.
        emb_bf16 = torch.nn.Parameter(
            torch.randn(30, 16, dtype=torch.bfloat16), requires_grad=True
        )
        head_bf16 = MLMHead(hidden_dim=16, vocab_size=30, tied_weight=emb_bf16).to(
            torch.bfloat16
        )
        h_bf16 = torch.randn(1, 3, 16, dtype=torch.bfloat16, requires_grad=True)
        lbl_bf16 = torch.tensor([[1, -100, 5]], dtype=torch.long)
        loss_bf16 = head_bf16(h_bf16, lbl_bf16)
        self.assertEqual(loss_bf16.dtype, torch.float32)
        loss_bf16.backward()
        _assert_finite_grads(self, head_bf16, [h_bf16])

        with self.assertRaises(ValueError):
            MLMHead(hidden_dim=16, vocab_size=30, tied_weight=torch.randn(16, 30))

    def test_simcse_loss_behavior_and_batch_one(self) -> None:
        criterion = SimCSELoss(temperature=0.05)

        v1 = torch.randn(4, 16, requires_grad=True)
        v2 = v1.detach().clone() + 0.01 * torch.randn(4, 16)
        v2.requires_grad_(True)
        loss_aligned = criterion(v1, v2)
        self.assertEqual(loss_aligned.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss_aligned).item())
        loss_aligned.backward()
        self.assertTrue(torch.isfinite(v1.grad).all().item())
        self.assertTrue(torch.isfinite(v2.grad).all().item())

        # B=1 edge case returns 0.0 without NaN and produces finite grads.
        b1_v1 = torch.randn(1, 16, dtype=torch.bfloat16, requires_grad=True)
        b1_v2 = torch.randn(1, 16, dtype=torch.bfloat16, requires_grad=True)
        loss_b1 = criterion(b1_v1, b1_v2)
        self.assertEqual(loss_b1.dtype, torch.float32)
        self.assertEqual(loss_b1.item(), 0.0)
        loss_b1.backward()
        self.assertTrue(torch.isfinite(b1_v1.grad).all().item())
        self.assertTrue(torch.isfinite(b1_v2.grad).all().item())

    def test_tsdae_loss_grads_and_edges(self) -> None:
        criterion = TSDAELoss(hidden_dim=17, vocab_size=40)
        self.assertGreaterEqual(criterion.memory_tokens, 4)
        self.assertEqual(criterion.ctx_proj.out_features, 17 * criterion.memory_tokens)
        pooled = torch.randn(2, 17, requires_grad=True)
        target_ids = torch.randint(0, 40, (2, 5))
        target_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.long)

        loss = criterion(pooled, target_ids, target_mask)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        _assert_finite_grads(self, criterion, [pooled])
        self.assertIsNotNone(criterion.memory_pos.grad)
        self.assertGreater(float(criterion.memory_pos.grad.abs().sum().item()), 0.0)

        # B=1, T=1 and all-zero mask with bfloat16.
        criterion_bf16 = TSDAELoss(hidden_dim=16, vocab_size=30).to(torch.bfloat16)
        pooled_1 = torch.randn(1, 16, dtype=torch.bfloat16, requires_grad=True)
        loss_empty = criterion_bf16(
            pooled_1,
            torch.tensor([[3]], dtype=torch.long),
            torch.tensor([[False]], dtype=torch.bool),
        )
        self.assertEqual(loss_empty.dtype, torch.float32)
        self.assertEqual(loss_empty.item(), 0.0)
        loss_empty.backward()
        _assert_finite_grads(self, criterion_bf16, [pooled_1])


class TestBloomOps(unittest.TestCase):
    def test_l2_normalize_and_zero_vector(self) -> None:
        x = torch.tensor([[3.0, 4.0], [0.0, 0.0]], dtype=torch.float16)
        normed = l2_normalize_fp32(x)
        self.assertEqual(normed.dtype, torch.float32)
        self.assertTrue(torch.allclose(normed[0], torch.tensor([0.6, 0.8]), atol=1e-3))
        self.assertTrue(torch.equal(normed[1], torch.tensor([0.0, 0.0])))

    def test_cosine_scores_and_single_label_selection(self) -> None:
        emb = torch.tensor([[1.0, 0.0], [0.6, 0.8], [0.71, 0.70]])
        protos = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        scores = cosine_prototype_scores(emb, protos)
        self.assertEqual(scores.shape, (3, 2))
        self.assertEqual(scores.dtype, torch.float32)

        accepted, pred, conf = select_candidates_single_label(
            scores, tau_sim=0.75, tau_margin=0.15
        )
        self.assertEqual(accepted.tolist(), [True, True, False])
        self.assertEqual(pred.tolist(), [0, 1, 0])
        self.assertEqual(pred.dtype, torch.long)
        self.assertEqual(conf.dtype, torch.float32)

        # C=1 edge case.
        acc_c1, pred_c1, _ = select_candidates_single_label(
            scores[:, :1], tau_sim=0.8, tau_margin=0.5
        )
        self.assertEqual(acc_c1.tolist(), [True, False, False])
        self.assertEqual(pred_c1.tolist(), [0, 0, 0])

    def test_multi_label_selection_with_and_without_neg_prototypes(self) -> None:
        scores = torch.tensor([[0.90, 0.85, 0.10], [0.75, 0.70, 0.65]])
        acc, pred, conf = select_candidates_multi_label(
            scores, tau_sim=0.80, tau_margin=0.20
        )
        self.assertEqual(acc.dtype, torch.bool)
        self.assertEqual(pred.dtype, torch.bool)
        self.assertEqual(conf.dtype, torch.float32)
        self.assertEqual(acc[0].tolist(), [True, True, False])
        self.assertEqual(acc[1].tolist(), [False, False, False])

        # With explicit negative prototypes.
        emb = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        pos = torch.eye(3)
        neg = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        pos_scores = cosine_prototype_scores(emb, pos)
        acc_neg, _, _ = select_candidates_multi_label(
            pos_scores,
            tau_sim=0.8,
            tau_margin=0.5,
            neg_prototypes=neg,
            embeddings=emb,
        )
        self.assertEqual(acc_neg[0].tolist(), [True, False, False])
        self.assertEqual(acc_neg[1].tolist(), [False, True, False])

    def test_medoid_ema_and_effective_rank(self) -> None:
        cluster = torch.tensor([[0.8, 0.6], [0.8, -0.6], [1.0, 0.0]])
        medoid = compute_medoid(cluster)
        self.assertEqual(medoid.shape, (2,))
        self.assertEqual(medoid.dtype, torch.float32)
        self.assertTrue(torch.allclose(medoid, l2_normalize_fp32(cluster[2])))

        updated = ema_update_prototype(
            torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]), momentum=0.7
        )
        self.assertAlmostEqual(float(torch.linalg.vector_norm(updated).item()), 1.0, places=5)

        torch.manual_seed(0)
        isotropic = torch.randn(128, 16)
        collapsed = torch.ones(64, 16)
        rank_full = effective_rank_fp32(isotropic)
        rank_collapsed = effective_rank_fp32(collapsed)
        self.assertGreater(rank_full, 10.0)
        self.assertEqual(rank_collapsed, 0.0)
        self.assertEqual(effective_rank_fp32(torch.empty(0, 8)), 0.0)

    def test_compute_medoid_chunked_matches_exact(self) -> None:
        torch.manual_seed(7)
        cluster = torch.randn(23, 12, dtype=torch.float16)
        emb_norm = l2_normalize_fp32(cluster)
        sim = emb_norm @ emb_norm.transpose(0, 1)
        exact_medoid = emb_norm[torch.argmax(sim.sum(dim=-1) - sim.diagonal())]

        for chunk_size in (1, 3, 8, 64):
            chunked_medoid = compute_medoid(cluster, chunk_size=chunk_size)
            self.assertEqual(chunked_medoid.dtype, torch.float32)
            self.assertTrue(torch.allclose(chunked_medoid, exact_medoid, atol=1e-6))

        with self.assertRaises(ValueError):
            compute_medoid(cluster, chunk_size=0)

    def test_multi_label_selection_many_classes_exact(self) -> None:
        torch.manual_seed(11)
        scores = torch.randint(-2, 5, (8, 32)).float() / 4.0
        acc, pred, conf = select_candidates_multi_label(
            scores, tau_sim=0.5, tau_margin=0.25
        )
        eye_mask = ~torch.eye(32, dtype=torch.bool)
        other = scores.unsqueeze(1).expand(8, 32, 32)[:, eye_mask].view(8, 32, 31)
        exact_acc = (scores >= 0.5) & ((scores - other.median(dim=-1).values) >= 0.25)
        self.assertTrue(torch.equal(acc, exact_acc))
        self.assertTrue(torch.equal(pred, exact_acc))
        self.assertTrue(torch.equal(conf, scores))

    def test_effective_rank_subsampling_large_n(self) -> None:
        torch.manual_seed(19)
        large_isotropic = torch.randn(3000, 16)
        rank_a = effective_rank_fp32(large_isotropic, max_samples=512)
        rank_b = effective_rank_fp32(large_isotropic, max_samples=512)
        rank_full = effective_rank_fp32(large_isotropic, max_samples=None)
        self.assertEqual(rank_a, rank_b)
        self.assertGreater(rank_a, 12.0)
        self.assertLess(abs(rank_a - rank_full), 1.0)

        collapsed = torch.ones(3000, 16)
        self.assertEqual(effective_rank_fp32(collapsed, max_samples=512), 0.0)
        with self.assertRaises(ValueError):
            effective_rank_fp32(large_isotropic, max_samples=0)

    def test_center_and_normalize_fp32_anisotropic_and_edges(self) -> None:
        # Anisotropic cone: large shared offset collapses raw cosine separation.
        offset = torch.tensor([10.0, 10.0, 10.0, 10.0], dtype=torch.float16)
        emb = torch.stack(
            [
                offset + torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float16),
                offset + torch.tensor([0.9, 0.1, 0.0, 0.0], dtype=torch.float16),
                offset + torch.tensor([-1.0, 0.0, 0.0, 0.0], dtype=torch.float16),
                offset + torch.tensor([-0.9, -0.1, 0.0, 0.0], dtype=torch.float16),
            ],
            dim=0,
        )
        raw_norm = l2_normalize_fp32(emb)
        raw_cross = float((raw_norm[0] @ raw_norm[2]).item())

        centered, used_center = center_and_normalize_fp32(emb)
        self.assertEqual(centered.shape, (4, 4))
        self.assertEqual(centered.dtype, torch.float32)
        self.assertEqual(used_center.shape, (1, 4))
        self.assertEqual(used_center.dtype, torch.float32)

        centered_same = float((centered[0] @ centered[1]).item())
        centered_cross = float((centered[0] @ centered[2]).item())
        self.assertGreater(raw_cross, 0.90)
        self.assertGreater(centered_same, 0.95)
        self.assertLess(centered_cross, -0.95)

        # Explicit center ([D] and [1, D]), including row equal to center.
        explicit_center = used_center.squeeze(0)
        with_exact = torch.cat([emb.float(), used_center], dim=0)
        centered_exp, returned_center = center_and_normalize_fp32(
            with_exact, center=explicit_center
        )
        self.assertTrue(torch.allclose(returned_center, used_center))
        self.assertTrue(torch.allclose(centered_exp[:4], centered, atol=1e-6))
        self.assertTrue(
            torch.allclose(centered_exp[4], l2_normalize_fp32(used_center)[0], atol=1e-6)
        )

        # Boundary cases: N=0, N=1, N=2, and constant/degenerate batch (>50% identical).
        norm_0, center_0 = center_and_normalize_fp32(torch.empty((0, 4), dtype=torch.float16))
        self.assertEqual(norm_0.shape, (0, 4))
        self.assertEqual(norm_0.dtype, torch.float32)
        self.assertEqual(center_0.shape, (1, 4))
        self.assertTrue(torch.equal(center_0, torch.zeros((1, 4))))

        for n in (1, 2):
            small = torch.randn(n, 4, dtype=torch.bfloat16)
            norm_s, center_s = center_and_normalize_fp32(small)
            self.assertEqual(norm_s.dtype, torch.float32)
            self.assertTrue(torch.equal(center_s, torch.zeros((1, 4))))
            self.assertTrue(torch.allclose(norm_s, l2_normalize_fp32(small), atol=1e-5))

        constant = torch.ones((5, 4), dtype=torch.float32) * 3.0
        norm_const, center_const = center_and_normalize_fp32(constant)
        self.assertTrue(torch.equal(center_const, torch.zeros((1, 4))))
        self.assertTrue(torch.allclose(norm_const, l2_normalize_fp32(constant), atol=1e-6))

        with self.assertRaises(ValueError):
            center_and_normalize_fp32(torch.randn(4))
        with self.assertRaises(ValueError):
            center_and_normalize_fp32(emb.float(), center=torch.zeros(3))

    def test_calibrate_tau_thresholds_modes_and_edges(self) -> None:
        # Single-label with C >= 2.
        scores = torch.tensor(
            [
                [0.40, 0.36, 0.20],
                [0.45, 0.41, 0.15],
                [0.50, 0.47, 0.10],
                [0.55, 0.51, 0.10],
                [0.62, 0.52, 0.05],
            ],
            dtype=torch.float16,
        )
        tau_sim, tau_margin = calibrate_tau_thresholds(
            scores,
            tau_min=0.25,
            tau_max=0.92,
            target_quantile=0.80,
            tau_margin=0.08,
            label_mode="single_label",
        )
        self.assertGreaterEqual(tau_sim, 0.25)
        self.assertLessEqual(tau_sim, 0.92)
        self.assertAlmostEqual(tau_sim, 0.564, places=2)
        self.assertGreaterEqual(tau_margin, 0.02)
        self.assertLessEqual(tau_margin, 0.08)
        self.assertAlmostEqual(tau_margin, 0.04, places=2)

        # Single-label with C == 1.
        tau_c1, margin_c1 = calibrate_tau_thresholds(
            scores[:, :1],
            tau_min=0.25,
            tau_max=0.92,
            target_quantile=0.80,
            tau_margin=0.05,
            label_mode="single_label",
        )
        self.assertAlmostEqual(tau_c1, 0.564, places=2)
        self.assertEqual(margin_c1, 0.05)

        # Clamping to [tau_min, tau_max].
        tau_low, _ = calibrate_tau_thresholds(
            torch.full((4, 2), 0.10),
            tau_min=0.30,
            tau_max=0.90,
            target_quantile=0.50,
            tau_margin=0.05,
        )
        self.assertEqual(tau_low, 0.30)

        tau_high, _ = calibrate_tau_thresholds(
            torch.full((4, 2), 0.98),
            tau_min=0.30,
            tau_max=0.90,
            target_quantile=0.50,
            tau_margin=0.05,
        )
        self.assertEqual(tau_high, 0.90)

        # Multi-label mode.
        tau_ml, margin_ml = calibrate_tau_thresholds(
            scores,
            tau_min=0.25,
            tau_max=0.92,
            target_quantile=0.80,
            tau_margin=0.06,
            label_mode="multi_label",
        )
        self.assertAlmostEqual(tau_ml, 0.564, places=2)
        self.assertEqual(margin_ml, 0.06)

        # Boundary cases: N=0, N=1, non-finite.
        for edge_scores in (
            torch.empty((0, 3), dtype=torch.float32),
            torch.tensor([[0.4, 0.2, 0.1]], dtype=torch.float32),
            torch.full((3, 2), float("nan"), dtype=torch.float32),
        ):
            t_edge, m_edge = calibrate_tau_thresholds(
                edge_scores,
                tau_min=0.25,
                tau_max=0.92,
                target_quantile=0.80,
                tau_margin=0.05,
            )
            self.assertEqual(t_edge, 0.92)
            self.assertEqual(m_edge, 0.05)

    def test_yaml_configs_load_new_calibrated_fields(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        bloom_cfg = BloomConfig.from_yaml(repo_root / "Configs" / "bloom.yaml")
        self.assertAlmostEqual(bloom_cfg.tau_sim, 0.55)
        self.assertAlmostEqual(bloom_cfg.tau_min, 0.15)
        self.assertAlmostEqual(bloom_cfg.tau_step_down, 0.06)
        self.assertAlmostEqual(bloom_cfg.tau_margin, 0.03)
        self.assertAlmostEqual(bloom_cfg.rho, 0.70)
        self.assertEqual(bloom_cfg.probe_mode, "calibrated_blend")
        self.assertEqual(bloom_cfg.probe_min_samples_per_class, 3)
        self.assertTrue(bloom_cfg.center_embeddings)
        self.assertTrue(bloom_cfg.auto_calibrate_tau)
        self.assertAlmostEqual(bloom_cfg.calibrate_quantile, 0.70)
        self.assertAlmostEqual(bloom_cfg.audit_ratio, 0.10)
        self.assertEqual(bloom_cfg.audit_sample_size, 10)
        self.assertAlmostEqual(bloom_cfg.audit_boundary_ratio, 0.30)
        self.assertEqual(bloom_cfg.audit_error_mode, "random_only")
        self.assertEqual(bloom_cfg.scoring_mode, "centroid_max")
        self.assertAlmostEqual(bloom_cfg.centroid_weight, 0.5)
        self.assertEqual(bloom_cfg.cluster_backend, "auto")
        self.assertEqual(bloom_cfg.hdbscan_max_dim, 64)
        self.assertEqual(bloom_cfg.hdbscan_max_samples, 1000)

        adapt_cfg = AdaptConfig.from_yaml(repo_root / "Configs" / "adapt.yaml")
        self.assertAlmostEqual(adapt_cfg.vision.mask_ratio_start, 0.30)
        self.assertAlmostEqual(adapt_cfg.vision.mask_ratio_end, 0.55)
        self.assertAlmostEqual(adapt_cfg.nlp.simcse_temperature, 0.10)
        self.assertAlmostEqual(adapt_cfg.nlp.simcse_dropout_prob, 0.20)
        self.assertAlmostEqual(adapt_cfg.nlp.tsdae_delete_prob, 0.60)
        self.assertAlmostEqual(adapt_cfg.training.lr, 5e-5)
        self.assertAlmostEqual(adapt_cfg.training.backbone_lr_scale, 0.2)
        self.assertAlmostEqual(adapt_cfg.guard.min_knn_stability, 0.55)
        self.assertAlmostEqual(adapt_cfg.guard.max_silhouette_drop, 0.02)
        self.assertAlmostEqual(adapt_cfg.guard.max_loso_drop, 0.03)

        # Backward-compatible dataclass defaults and validation guards.
        self._assert_schema_defaults_and_validation()

    def test_schemas_calibrated_fields_and_validation(self) -> None:
        self._assert_schema_defaults_and_validation()

    def _assert_schema_defaults_and_validation(self) -> None:
        default_bloom = BloomConfig()
        self.assertFalse(default_bloom.center_embeddings)
        self.assertFalse(default_bloom.auto_calibrate_tau)
        self.assertEqual(default_bloom.probe_mode, "blend")
        self.assertEqual(default_bloom.probe_min_samples_per_class, 1)
        self.assertEqual(default_bloom.audit_ratio, 1.0)

        calibrated = BloomConfig.from_dict(
            {
                "tau_sim": 0.55,
                "tau_min": 0.25,
                "probe_mode": "calibrated_blend",
                "probe_min_samples_per_class": 3,
                "center_embeddings": True,
                "auto_calibrate_tau": True,
                "calibrate_quantile": 0.80,
                "audit_ratio": 0.15,
            }
        )
        self.assertTrue(calibrated.center_embeddings)
        self.assertTrue(calibrated.auto_calibrate_tau)
        self.assertEqual(calibrated.probe_mode, "calibrated_blend")
        self.assertEqual(calibrated.probe_min_samples_per_class, 3)
        self.assertAlmostEqual(calibrated.audit_ratio, 0.15)

        adapt_cfg = AdaptConfig.from_dict(
            {
                "vision": {"mask_ratio_start": 0.30, "mask_ratio_end": 0.55},
                "nlp": {
                    "simcse_temperature": 0.10,
                    "simcse_dropout_prob": 0.20,
                    "tsdae_delete_prob": 0.60,
                },
                "training": {"backbone_lr_scale": 0.3},
            }
        )
        self.assertAlmostEqual(adapt_cfg.vision.mask_ratio_start, 0.30)
        self.assertAlmostEqual(adapt_cfg.nlp.simcse_dropout_prob, 0.20)
        self.assertAlmostEqual(adapt_cfg.training.backbone_lr_scale, 0.3)

        with self.assertRaises(ValueError):
            BloomConfig(calibrate_quantile=1.0)
        with self.assertRaises(ValueError):
            BloomConfig(probe_min_samples_per_class=0)
        with self.assertRaises(ValueError):
            BloomConfig(probe_mode="invalid")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            BloomConfig(audit_ratio=0.0)
        with self.assertRaises(ValueError):
            AdaptConfig.from_dict({"nlp": {"simcse_dropout_prob": 1.0}})
        with self.assertRaises(ValueError):
            AdaptConfig.from_dict({"training": {"backbone_lr_scale": 0.0}})


if __name__ == "__main__":
    unittest.main()
