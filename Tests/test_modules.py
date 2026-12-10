from __future__ import annotations

import unittest
from pathlib import Path

import torch

from Sproutly.Core import BloomConfig
from Sproutly.Modules import (
    blend_proto_and_probe_scores,
    calibrate_multiclass_probs_fp32,
    calibrate_tau_thresholds,
    center_and_normalize_fp32,
    compute_medoid,
    concat_ensemble_embeddings,
    cosine_prototype_scores,
    effective_rank_fp32,
    ema_update_prototype,
    estimate_backbone_weights,
    fuse_ensemble_scores,
    l2_normalize_fp32,
    select_candidates_multi_label,
    select_candidates_single_label,
)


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

    def test_fuse_ensemble_scores_softmax_and_vote_single_label(self) -> None:
        # 2 samples: sample 0 agrees on class 0; sample 1 disagrees (backbone 0 -> class 0, backbone 1 -> class 2).
        s1 = torch.tensor([[0.90, 0.10, 0.05], [0.80, 0.20, 0.10]], dtype=torch.float16)
        s2 = torch.tensor([[0.85, 0.15, 0.00], [0.10, 0.20, 0.90]], dtype=torch.bfloat16)

        fused_sm, agree_sm = fuse_ensemble_scores(
            [s1, s2], mode="softmax", temperature=0.10, label_mode="single_label"
        )
        self.assertEqual(fused_sm.shape, (2, 3))
        self.assertEqual(fused_sm.dtype, torch.float32)
        self.assertEqual(agree_sm.shape, (2,))
        self.assertEqual(agree_sm.dtype, torch.float32)
        self.assertTrue(torch.all((fused_sm >= 0.0) & (fused_sm <= 1.0)).item())
        self.assertAlmostEqual(float(agree_sm[0].item()), 1.0, places=5)
        self.assertAlmostEqual(float(agree_sm[1].item()), 0.5, places=5)

        # Weighted softmax: backbone 1 has 3x weight of backbone 0 -> wins sample 1, agreement = 0.75.
        fused_w, agree_w = fuse_ensemble_scores(
            [s1, s2],
            mode="softmax",
            weights=[1.0, 3.0],
            temperature=0.10,
            label_mode="single_label",
        )
        self.assertEqual(int(fused_w[1].argmax().item()), 2)
        self.assertAlmostEqual(float(agree_w[1].item()), 0.75, places=5)

        # Vote mode (M=3): two backbones agree on class 1 for sample 1.
        s3 = torch.tensor([[0.80, 0.10, 0.10], [0.05, 0.85, 0.10]], dtype=torch.float32)
        s2_alt = torch.tensor([[0.85, 0.15, 0.00], [0.05, 0.80, 0.10]], dtype=torch.float32)
        fused_vote, agree_vote = fuse_ensemble_scores(
            [s1, s2_alt, s3], mode="vote", label_mode="single_label"
        )
        self.assertEqual(fused_vote.dtype, torch.float32)
        self.assertEqual(int(fused_vote[0].argmax().item()), 0)
        self.assertEqual(int(fused_vote[1].argmax().item()), 1)
        self.assertAlmostEqual(float(agree_vote[0].item()), 1.0, places=5)
        self.assertAlmostEqual(float(agree_vote[1].item()), 2.0 / 3.0, places=4)

    def test_fuse_ensemble_scores_multi_label_and_edges(self) -> None:
        s1 = torch.tensor([[0.9, 0.8, 0.1], [0.1, 0.9, 0.2]], dtype=torch.float16)
        s2 = torch.tensor([[0.85, 0.75, 0.2], [0.9, 0.1, 0.2]], dtype=torch.float32)

        fused_ml, agree_ml = fuse_ensemble_scores(
            [s1, s2], mode="softmax", temperature=0.10, label_mode="multi_label"
        )
        self.assertEqual(fused_ml.shape, (2, 3))
        self.assertEqual(fused_ml.dtype, torch.float32)
        self.assertEqual(agree_ml.shape, (2,))
        self.assertEqual(agree_ml.dtype, torch.float32)
        self.assertGreater(float(agree_ml[0].item()), float(agree_ml[1].item()))

        fused_vote_ml, agree_vote_ml = fuse_ensemble_scores(
            [s1, s2], mode="vote", label_mode="multi_label"
        )
        self.assertEqual(fused_vote_ml.shape, (2, 3))
        self.assertEqual(fused_vote_ml.dtype, torch.float32)
        self.assertTrue(torch.all((agree_vote_ml >= 0.0) & (agree_vote_ml <= 1.0)).item())

        # Boundary M=1: preserves clamped scores and returns ones agreement.
        fused_m1, agree_m1 = fuse_ensemble_scores([s1])
        self.assertEqual(fused_m1.dtype, torch.float32)
        self.assertTrue(torch.allclose(fused_m1, s1.float().clamp(0.0, 1.0)))
        self.assertTrue(torch.equal(agree_m1, torch.ones(2, dtype=torch.float32)))

        # Boundary C=1 and N=0.
        fused_c1, agree_c1 = fuse_ensemble_scores(
            [torch.tensor([[0.7], [0.2]]), torch.tensor([[0.9], [0.4]])],
            mode="softmax",
        )
        self.assertEqual(fused_c1.shape, (2, 1))
        self.assertTrue(torch.equal(agree_c1, torch.ones(2, dtype=torch.float32)))

        fused_n0, agree_n0 = fuse_ensemble_scores(
            [torch.empty((0, 3), dtype=torch.float16), torch.empty((0, 3), dtype=torch.float32)]
        )
        self.assertEqual(fused_n0.shape, (0, 3))
        self.assertEqual(fused_n0.dtype, torch.float32)
        self.assertEqual(agree_n0.shape, (0,))
        self.assertEqual(agree_n0.dtype, torch.float32)

        with self.assertRaises(ValueError):
            fuse_ensemble_scores([])
        with self.assertRaises(ValueError):
            fuse_ensemble_scores([s1, s2], mode="invalid")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            fuse_ensemble_scores([s1, s2], temperature=0.0)
        with self.assertRaises(ValueError):
            fuse_ensemble_scores([s1, s2], weights=[1.0])

    def test_concat_ensemble_embeddings(self) -> None:
        e1 = torch.randn(5, 16, dtype=torch.float16)
        e2 = torch.randn(5, 24, dtype=torch.bfloat16)

        cat = concat_ensemble_embeddings([e1, e2])
        self.assertEqual(cat.shape, (5, 40))
        self.assertEqual(cat.dtype, torch.float32)
        norms = torch.linalg.vector_norm(cat, ord=2, dim=-1)
        self.assertTrue(torch.allclose(norms, torch.ones(5), atol=1e-5))

        # Unequal weights: weight_1=0.9, weight_2=0.1 -> first block carries larger norm share.
        cat_w = concat_ensemble_embeddings([e1, e2], weights=[9.0, 1.0])
        block1_norm = torch.linalg.vector_norm(cat_w[:, :16], ord=2, dim=-1).mean()
        block2_norm = torch.linalg.vector_norm(cat_w[:, 16:], ord=2, dim=-1).mean()
        self.assertGreater(float(block1_norm.item()), float(block2_norm.item()))

        # Boundary N=0.
        cat_n0 = concat_ensemble_embeddings(
            [torch.empty((0, 8), dtype=torch.float16), torch.empty((0, 12), dtype=torch.float32)]
        )
        self.assertEqual(cat_n0.shape, (0, 20))
        self.assertEqual(cat_n0.dtype, torch.float32)

        with self.assertRaises(ValueError):
            concat_ensemble_embeddings([e1, torch.randn(4, 24)])
        with self.assertRaises(ValueError):
            concat_ensemble_embeddings([e1, e2], weights=[1.0, 0.0])

    def test_yaml_configs_load_new_calibrated_fields(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        bloom_cfg = BloomConfig.from_yaml(repo_root / "Configs" / "bloom.yaml")
        self.assertAlmostEqual(bloom_cfg.tau_sim, 0.55)
        self.assertAlmostEqual(bloom_cfg.tau_min, 0.15)
        self.assertAlmostEqual(bloom_cfg.tau_step_down, 0.05)
        self.assertAlmostEqual(bloom_cfg.tau_margin, 0.03)
        self.assertAlmostEqual(bloom_cfg.rho, 0.70)
        self.assertEqual(bloom_cfg.probe_mode, "calibrated_blend")
        self.assertEqual(bloom_cfg.probe_min_samples_per_class, 1)
        self.assertTrue(bloom_cfg.center_embeddings)
        self.assertTrue(bloom_cfg.auto_calibrate_tau)
        self.assertAlmostEqual(bloom_cfg.calibrate_quantile, 0.70)
        self.assertAlmostEqual(bloom_cfg.audit_ratio, 0.05)
        self.assertEqual(bloom_cfg.audit_sample_size, 8)
        self.assertAlmostEqual(bloom_cfg.audit_boundary_ratio, 0.25)
        self.assertEqual(bloom_cfg.audit_error_mode, "random_only")
        self.assertEqual(bloom_cfg.rollback_mode, "cluster_soft")
        self.assertEqual(bloom_cfg.ensemble_mode, "softmax")
        self.assertEqual(bloom_cfg.scoring_mode, "centroid_max")
        self.assertAlmostEqual(bloom_cfg.centroid_weight, 0.5)
        self.assertEqual(bloom_cfg.cluster_backend, "auto")
        self.assertEqual(bloom_cfg.hdbscan_max_dim, 64)
        self.assertEqual(bloom_cfg.hdbscan_max_samples, 1000)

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

        with self.assertRaises(ValueError):
            BloomConfig(calibrate_quantile=1.0)
        with self.assertRaises(ValueError):
            BloomConfig(probe_min_samples_per_class=0)
        with self.assertRaises(ValueError):
            BloomConfig(probe_mode="invalid")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            BloomConfig(audit_ratio=0.0)

    def test_blend_proto_and_probe_scores_modes_and_edges(self) -> None:
        proto = torch.tensor([[0.80, 0.20, 0.10], [0.55, 0.45, 0.10]], dtype=torch.float16)
        probe = torch.tensor([[0.90, 0.05, 0.05], [0.20, 0.70, 0.10]], dtype=torch.bfloat16)

        cal = blend_proto_and_probe_scores(
            proto, probe, weight=0.5, probe_mode="calibrated_blend", label_mode="single_label"
        )
        self.assertEqual(cal.shape, (2, 3))
        self.assertEqual(cal.dtype, torch.float32)
        self.assertTrue(torch.all((cal >= 0.0) & (cal <= 1.0)).item())

        gated = blend_proto_and_probe_scores(
            proto, probe, weight=0.6, probe_mode="gate", label_mode="single_label"
        )
        self.assertEqual(gated.dtype, torch.float32)
        # Sample 0 agrees on class 0 (unchanged proto), sample 1 disagrees (scaled by 1 - weight = 0.4).
        self.assertTrue(torch.allclose(gated[0], proto[0].float(), atol=1e-3))
        self.assertTrue(torch.allclose(gated[1], proto[1].float() * 0.4, atol=1e-3))

        plain = blend_proto_and_probe_scores(
            proto, probe, weight=0.4, probe_mode="blend", label_mode="single_label"
        )
        expected_plain = 0.6 * proto.float() + 0.4 * probe.float()
        self.assertTrue(torch.allclose(plain, expected_plain, atol=1e-2))

        # Multi-label calibrated_blend & gate.
        ml_cal = blend_proto_and_probe_scores(
            proto, probe, weight=0.5, probe_mode="calibrated_blend", label_mode="multi_label"
        )
        self.assertTrue(torch.allclose(ml_cal, 0.5 * proto.float() + 0.5 * probe.float(), atol=1e-2))

        ml_gate = blend_proto_and_probe_scores(
            proto, probe, weight=0.5, probe_mode="gate", label_mode="multi_label"
        )
        self.assertEqual(ml_gate.dtype, torch.float32)
        self.assertTrue(torch.all((ml_gate >= 0.0) & (ml_gate <= 1.0)).item())

        # Boundary C=1 and N=0.
        c1 = blend_proto_and_probe_scores(
            torch.tensor([[0.7]]), torch.tensor([[0.9]]), weight=0.5, probe_mode="calibrated_blend"
        )
        self.assertEqual(c1.shape, (1, 1))
        self.assertAlmostEqual(float(c1[0, 0].item()), 0.8, places=5)

        n0 = blend_proto_and_probe_scores(
            torch.empty((0, 3), dtype=torch.float16),
            torch.empty((0, 3), dtype=torch.float32),
            weight=0.5,
        )
        self.assertEqual(n0.shape, (0, 3))
        self.assertEqual(n0.dtype, torch.float32)

        with self.assertRaises(ValueError):
            blend_proto_and_probe_scores(proto, probe[:, :2], weight=0.5)
        with self.assertRaises(ValueError):
            blend_proto_and_probe_scores(proto, probe, weight=1.5)
        with self.assertRaises(ValueError):
            blend_proto_and_probe_scores(proto, probe, weight=0.5, probe_mode="unknown")  # type: ignore[arg-type]

    def test_estimate_backbone_weights_loo_k1_and_edges(self) -> None:
        # M=1 returns [1.0].
        single = estimate_backbone_weights([torch.randn(6, 8)], [0, 1], [0, 1], num_classes=2)
        self.assertEqual(single, [1.0])

        # Branch 1: k >= 2 (LOO). Backbone 0 is cleanly separated; backbone 1 is noisy/overlapping.
        good_emb = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.98, 0.2, 0.0],
                [0.0, 1.0, 0.0],
                [0.2, 0.98, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.2, 0.98],
            ],
            dtype=torch.float16,
        )
        bad_emb = torch.tensor(
            [
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=torch.bfloat16,
        )
        w_loo = estimate_backbone_weights(
            [good_emb, bad_emb],
            labeled_indices=[0, 1, 2, 3, 4, 5],
            labeled_targets=[0, 0, 1, 1, 2, 2],
            num_classes=3,
            temperature=0.15,
            min_weight_floor=0.20,
        )
        self.assertEqual(len(w_loo), 2)
        self.assertAlmostEqual(sum(w_loo), 1.0, places=5)
        self.assertGreater(w_loo[0], w_loo[1])
        self.assertGreaterEqual(w_loo[1], 0.10 - 1e-6)

        # Branch 2: k=1 with unlabeled pool (>512 samples for deterministic subsampling).
        torch.manual_seed(42)
        pool_good = torch.cat(
            [
                torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
                torch.cat([torch.ones(300, 1), torch.zeros(300, 1)], dim=-1) + 0.05 * torch.randn(300, 2),
                torch.cat([torch.zeros(300, 1), torch.ones(300, 1)], dim=-1) + 0.05 * torch.randn(300, 2),
            ],
            dim=0,
        )
        pool_collapsed = torch.ones(602, 2) + 0.01 * torch.randn(602, 2)
        unlabeled = list(range(2, 602))
        w_k1_a = estimate_backbone_weights(
            [pool_good, pool_collapsed],
            labeled_indices=[0, 1],
            labeled_targets=[0, 1],
            num_classes=2,
            unlabeled_indices=unlabeled,
        )
        w_k1_b = estimate_backbone_weights(
            [pool_good, pool_collapsed],
            labeled_indices=[0, 1],
            labeled_targets=[0, 1],
            num_classes=2,
            unlabeled_indices=unlabeled,
        )
        self.assertEqual(w_k1_a, w_k1_b)
        self.assertAlmostEqual(sum(w_k1_a), 1.0, places=5)
        self.assertGreater(w_k1_a[0], w_k1_a[1])

        # k=1 without unlabeled_indices (falls back to centroids).
        w_k1_no_pool = estimate_backbone_weights(
            [pool_good[:2], pool_collapsed[:2]],
            labeled_indices=[0, 1],
            labeled_targets=[0, 1],
            num_classes=2,
        )
        self.assertAlmostEqual(sum(w_k1_no_pool), 1.0, places=5)
        self.assertGreater(w_k1_no_pool[0], w_k1_no_pool[1])

        # Edge cases: empty labeled or single present class -> uniform.
        self.assertEqual(
            estimate_backbone_weights([good_emb, bad_emb], [], [], num_classes=3),
            [0.5, 0.5],
        )
        self.assertEqual(
            estimate_backbone_weights([good_emb, bad_emb], [0, 1], [0, 0], num_classes=3),
            [0.5, 0.5],
        )

    def test_fuse_ensemble_scores_default_temp_and_calibrate_confidence(self) -> None:
        s1 = torch.tensor([[0.90, 0.10, 0.05], [0.85, 0.10, 0.05]], dtype=torch.float16)
        s2 = torch.tensor([[0.85, 0.15, 0.00], [0.05, 0.10, 0.85]], dtype=torch.float32)

        fused_uncal, agree_uncal = fuse_ensemble_scores([s1, s2])
        fused_cal, agree_cal = fuse_ensemble_scores([s1, s2], calibrate_confidence=True)

        self.assertTrue(torch.equal(agree_uncal, agree_cal))
        self.assertEqual(fused_cal.dtype, torch.float32)
        self.assertTrue(torch.all((fused_cal >= 0.0) & (fused_cal <= 1.0)).item())
        # Disagreeing sample (index 1, agreement=0.5) should have strictly lower top confidence when calibrated.
        self.assertLess(
            float(fused_cal[1].max().item()),
            float(fused_uncal[1].max().item()),
        )
        # Agreeing sample (index 0) retains higher confidence than disagreeing sample (index 1).
        self.assertGreater(
            float(fused_cal[0].max().item()),
            float(fused_cal[1].max().item()),
        )

    def test_calibrate_multiclass_probs_fp32_edges_and_many_class(self) -> None:
        # C=1 and N=0 boundaries preserve FP32 and clamp to [0, 1].
        c1 = calibrate_multiclass_probs_fp32(torch.tensor([[1.2], [-0.1]], dtype=torch.float16))
        self.assertEqual(c1.shape, (2, 1))
        self.assertEqual(c1.dtype, torch.float32)
        self.assertTrue(torch.allclose(c1, torch.tensor([[1.0], [0.0]]), atol=1e-6))

        n0 = calibrate_multiclass_probs_fp32(torch.empty((0, 77), dtype=torch.bfloat16))
        self.assertEqual(n0.shape, (0, 77))
        self.assertEqual(n0.dtype, torch.float32)

        with self.assertRaises(ValueError):
            calibrate_multiclass_probs_fp32(torch.tensor([0.5, 0.5]))

        # C=77: prevents 1/C compression while keeping uniform distribution at 0.
        uniform_77 = torch.full((1, 77), 1.0 / 77.0, dtype=torch.float32)
        cal_uniform = calibrate_multiclass_probs_fp32(uniform_77)
        self.assertTrue(torch.allclose(cal_uniform, torch.zeros_like(uniform_77), atol=1e-6))

        peaked_77 = torch.full((1, 77), 0.01, dtype=torch.float16)
        peaked_77[0, 3] = 0.05
        cal_peaked = calibrate_multiclass_probs_fp32(peaked_77)
        self.assertEqual(cal_peaked.dtype, torch.float32)
        self.assertGreater(float(cal_peaked[0, 3].item()), 0.50)

    def test_fuse_ensemble_scores_many_class_77_and_multilabel_low_scores(self) -> None:
        # C=77 single-label: calibrated confidence avoids softmax compression below 0.15.
        s1 = torch.full((2, 77), 0.25, dtype=torch.float16)
        s2 = torch.full((2, 77), 0.25, dtype=torch.bfloat16)
        s1[0, 5] = 0.85
        s2[0, 5] = 0.82
        s1[1, 10] = 0.80
        s2[1, 20] = 0.78

        fused_uncal, _ = fuse_ensemble_scores(
            [s1, s2], mode="softmax", temperature=0.25, label_mode="single_label", calibrate_confidence=False
        )
        fused_cal, agree_cal = fuse_ensemble_scores(
            [s1, s2], mode="softmax", temperature=0.25, label_mode="single_label", calibrate_confidence=True
        )
        self.assertLess(float(fused_uncal[0].max().item()), 0.15)
        self.assertGreater(float(fused_cal[0].max().item()), 0.15)
        self.assertAlmostEqual(float(agree_cal[0].item()), 1.0, places=5)
        self.assertAlmostEqual(float(agree_cal[1].item()), 0.5, places=5)

        # Multi-label softmax: low scores [0.05..0.10] must NOT be pushed above 0.5 by median centering.
        low1 = torch.tensor([[0.05, 0.06, 0.08, 0.09, 0.10, 0.07]], dtype=torch.float32)
        low2 = torch.tensor([[0.06, 0.05, 0.09, 0.08, 0.10, 0.07]], dtype=torch.float16)
        fused_low, agree_low = fuse_ensemble_scores(
            [low1, low2], mode="softmax", temperature=0.10, label_mode="multi_label"
        )
        self.assertEqual(int((fused_low > 0.5).sum().item()), 0)
        self.assertTrue(torch.all((fused_low >= 0.04) & (fused_low <= 0.11)).item())
        self.assertGreater(float(agree_low[0].item()), 0.95)

        # Multi-label vote: when all scores < 0.5, fallback top-1 activates only the top class instead of 50%.
        fused_vote_low, agree_vote_low = fuse_ensemble_scores(
            [low1, low2], mode="vote", label_mode="multi_label"
        )
        self.assertGreater(float(fused_vote_low[0, 4].item()), 0.5)
        self.assertEqual(int((fused_vote_low > 0.0).sum().item()), 1)
        self.assertAlmostEqual(float(agree_vote_low[0].item()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
