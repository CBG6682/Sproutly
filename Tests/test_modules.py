from __future__ import annotations

import unittest

import torch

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


if __name__ == "__main__":
    unittest.main()
