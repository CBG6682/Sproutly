from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import warnings

import numpy as np
import torch

from Sproutly.Core.schemas import BloomConfig, LabelAssignment, LabelMode, TaskType
from Sproutly.Core.session import SessionStore
from Sproutly.Engine.bloom_loop import (
    BloomClusterer,
    BloomEngine,
    PrototypeBank,
    SecondaryLinearProbe,
)
from Sproutly.Engine.evaluator import evaluate_predictions
from Sproutly.Engine.oracle import InteractiveCallbackAuditor, OracleAuditor
from Sproutly.Modules.bloom_ops import l2_normalize_fp32


def _make_clustered_embeddings(
    num_classes: int = 3,
    samples_per_class: int = 12,
    dim: int = 16,
    noise: float = 0.05,
    seed: int = 42,
) -> tuple[torch.Tensor, list[str], dict[str, list[str]], dict[str, list[str]]]:
    """Generate clean L2-normalized clustered embeddings with 2 seeds per class."""
    gen = torch.Generator().manual_seed(seed)
    centers = torch.eye(num_classes, dim, dtype=torch.float32)

    emb_list: list[torch.Tensor] = []
    sample_ids: list[str] = []
    ground_truth: dict[str, list[str]] = {}
    seed_labels: dict[str, list[str]] = {}

    for c in range(num_classes):
        cls_name = f"class_{c}"
        for j in range(samples_per_class):
            sid = f"c{c}_s{j}"
            vec = centers[c] + noise * torch.randn(dim, generator=gen)
            emb_list.append(vec)
            sample_ids.append(sid)
            ground_truth[sid] = [cls_name]
            if j < 2:
                seed_labels[sid] = [cls_name]

    embeddings = l2_normalize_fp32(torch.stack(emb_list, dim=0))
    return embeddings, sample_ids, ground_truth, seed_labels


class TestOracleAndInteractiveAuditors(unittest.TestCase):
    def test_oracle_auditor_boundary_sampling_and_cost(self) -> None:
        gt = {f"s{i}": ["cat"] if i < 6 else ["dog"] for i in range(10)}
        candidates = [
            LabelAssignment(
                sample_id=f"s{i}",
                labels=["cat"],  # Wrong for s6..s9
                source="auto",
                round_idx=1,
                confidence=0.55 + 0.04 * i,
                status="auto",
            )
            for i in range(10)
        ]
        # Lowest confidence candidates are s0..s3 (all cat -> correct),
        # while random draw from s4..s9 may include dog samples.
        auditor = OracleAuditor(ground_truth=gt, sample_size=6, boundary_ratio=0.5, seed=7)
        reviewed, err_rate = auditor.audit(candidates, round_idx=1)

        self.assertEqual(len(reviewed), 6)
        self.assertEqual(auditor.total_human_queries, 6)
        self.assertGreaterEqual(err_rate, 0.0)
        self.assertLessEqual(err_rate, 1.0)
        # Boundary samples s0, s1, s2 must be included first.
        reviewed_ids = [r.sample_id for r in reviewed]
        self.assertEqual(reviewed_ids[:3], ["s0", "s1", "s2"])
        for r in reviewed:
            self.assertEqual(r.labels, gt[r.sample_id])
            self.assertEqual(r.status, "reviewed")

    def test_oracle_empty_candidates(self) -> None:
        auditor = OracleAuditor(ground_truth={"s0": ["cat"]}, sample_size=4)
        reviewed, err_rate = auditor.audit([], round_idx=1)
        self.assertEqual(reviewed, [])
        self.assertEqual(err_rate, 0.0)
        self.assertEqual(auditor.total_human_queries, 0)

    def test_interactive_callback_auditor(self) -> None:
        candidates = [
            LabelAssignment("a", ["cat"], "auto", 1, 0.9, "auto"),
            LabelAssignment("b", ["cat"], "auto", 1, 0.6, "auto"),
        ]

        def cb(batch: list[LabelAssignment], r_idx: int) -> list[LabelAssignment]:
            out = []
            for item in batch:
                if item.sample_id == "b":
                    out.append(LabelAssignment("b", ["dog"], "interactive", r_idx, 1.0, "reviewed"))
                else:
                    out.append(LabelAssignment("a", ["cat"], "interactive", r_idx, 1.0, "reviewed"))
            return out

        auditor = InteractiveCallbackAuditor(callback=cb, sample_size=2, boundary_ratio=0.5, seed=42)
        reviewed, err_rate = auditor.audit(candidates, round_idx=1)
        self.assertEqual(len(reviewed), 2)
        self.assertAlmostEqual(err_rate, 0.5, places=5)
        self.assertEqual(auditor.total_human_queries, 2)

    def test_interactive_callback_none_emits_warning(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            auditor = InteractiveCallbackAuditor(callback=None, sample_size=2)
            self.assertTrue(
                any("callback=None" in str(w.message) for w in caught),
                "Expected UserWarning when InteractiveCallbackAuditor(callback=None) is initialized.",
            )
        candidates = [LabelAssignment("a", ["cat"], "auto", 1, 0.9, "auto")]
        reviewed, err_rate = auditor.audit(candidates, round_idx=1)
        self.assertEqual(len(reviewed), 1)
        self.assertEqual(err_rate, 0.0)

    def test_oracle_skips_missing_ground_truth_from_reviewed_and_denominator(self) -> None:
        gt = {"s0": ["cat"], "s1": ["dog"]}
        candidates = [
            LabelAssignment("s0", ["cat"], "auto", 1, 0.9, "auto"),
            LabelAssignment("s1", ["cat"], "auto", 1, 0.8, "auto"),  # 1 verified error
            LabelAssignment("s_missing", ["cat"], "auto", 1, 0.7, "auto"),
        ]
        auditor = OracleAuditor(ground_truth=gt, sample_size=3, boundary_ratio=0.5, seed=42)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            reviewed, err_rate = auditor.audit(candidates, round_idx=1)
            self.assertTrue(any("missing from OracleAuditor ground_truth" in str(w.message) for w in caught))

        self.assertEqual(len(reviewed), 2)
        self.assertNotIn("s_missing", [r.sample_id for r in reviewed])
        self.assertEqual(auditor.total_human_queries, 2)
        self.assertAlmostEqual(err_rate, 0.5, places=5)

        # When every selected candidate lacks GT, error_rate is 0.0 and reviewed is empty.
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            empty_rev, empty_err = auditor.audit(
                [LabelAssignment("only_missing", ["cat"], "auto", 2, 0.7, "auto")],
                round_idx=2,
            )
        self.assertEqual(empty_rev, [])
        self.assertEqual(empty_err, 0.0)
        self.assertEqual(auditor.total_human_queries, 2)

    def test_interactive_callback_counts_unknown_rejection_and_partial_review(self) -> None:
        candidates = [
            LabelAssignment("a", ["cat"], "auto", 1, 0.9, "auto"),
            LabelAssignment("b", ["cat"], "auto", 1, 0.6, "auto"),
            LabelAssignment("c", ["dog"], "auto", 1, 0.7, "auto"),
        ]

        def cb(batch: list[LabelAssignment], r_idx: int) -> list[LabelAssignment]:
            return [
                LabelAssignment("a", ["cat"], "interactive", r_idx, 1.0, "reviewed"),
                LabelAssignment("b", ["cat"], "interactive", r_idx, 0.0, "unknown"),
                LabelAssignment("c", ["dog"], "interactive_queue", r_idx, 0.7, "review_queue"),
            ]

        auditor = InteractiveCallbackAuditor(callback=cb, sample_size=3, boundary_ratio=0.5, seed=42)
        reviewed, err_rate = auditor.audit(candidates, round_idx=1)
        self.assertEqual(len(reviewed), 3)
        self.assertEqual(auditor.total_human_queries, 2)
        self.assertAlmostEqual(err_rate, 0.5, places=5)


class TestPrototypeBankAndClusterer(unittest.TestCase):
    def test_prototype_bank_immutability_bound_and_rollback(self) -> None:
        embs, sids, _, seeds = _make_clustered_embeddings(num_classes=2, samples_per_class=8, dim=8)
        for mode in ("medoid", "ema"):
            bank = PrototypeBank(max_prototypes_per_class=2, update_mode=mode, ema_momentum=0.7)
            bank.init_anchors(embs, sids, seeds)
            initial_anchors = bank.anchor_prototypes["class_0"].clone()

            snap0 = bank.snapshot()
            for step in range(4):
                noise_batch = l2_normalize_fp32(
                    torch.tensor([[1.0, 0.1 * step, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 3)
                )
                bank.update_dynamic("class_0", noise_batch)

            self.assertLessEqual(bank.dynamic_prototypes["class_0"].shape[0], 2)
            self.assertTrue(torch.allclose(bank.anchor_prototypes["class_0"], initial_anchors))

            bank.restore(snap0)
            self.assertEqual(bank.dynamic_prototypes["class_0"].shape[0], 0)
            self.assertTrue(torch.allclose(bank.anchor_prototypes["class_0"], initial_anchors))

        index, proto_labels = bank.build_index()
        scores, hit_ids = index.search_ids(embs[:2], k=2)
        self.assertEqual(len(proto_labels), 4)
        self.assertEqual(len(hit_ids), 2)
        self.assertEqual(scores.shape, (2, 2))

    def test_secondary_linear_probe_single_multi_and_fallback(self) -> None:
        embs, _, gt, _ = _make_clustered_embeddings(num_classes=3, samples_per_class=6, dim=12)
        labels = [gt[f"c{c}_s{j}"] for c in range(3) for j in range(6)]
        probe = SecondaryLinearProbe(label_mode=LabelMode.SINGLE_LABEL, seed=42)
        self.assertTrue(probe.fit(embs, labels, ["class_0", "class_1", "class_2"]))
        probs = probe.predict_proba(embs[:4])
        self.assertIsNotNone(probs)
        assert probs is not None
        self.assertEqual(probs.shape, (4, 3))
        self.assertEqual(probs.dtype, torch.float32)

        # Fallback when < 2 classes exist.
        single_cls_probe = SecondaryLinearProbe(label_mode=LabelMode.SINGLE_LABEL, seed=42)
        self.assertFalse(single_cls_probe.fit(embs[:4], [["class_0"]] * 4, ["class_0"]))
        self.assertIsNone(single_cls_probe.predict_proba(embs[:2]))

        # Multi-label probe.
        ml_labels = [["class_0", "class_1"] if i % 2 == 0 else ["class_2"] for i in range(embs.shape[0])]
        ml_probe = SecondaryLinearProbe(label_mode=LabelMode.MULTI_LABEL, seed=42)
        self.assertTrue(ml_probe.fit(embs, ml_labels, ["class_0", "class_1", "class_2"]))
        ml_probs = ml_probe.predict_proba(embs[:3])
        self.assertIsNotNone(ml_probs)
        assert ml_probs is not None
        self.assertEqual(ml_probs.shape, (3, 3))

    def test_secondary_linear_probe_many_classes_low_spread_converges(self) -> None:
        torch.manual_seed(77)
        num_classes = 77
        samples_per_class = 2
        dim = 128
        centers = torch.nn.functional.normalize(torch.randn(num_classes, dim), p=2, dim=-1)
        emb_list: list[torch.Tensor] = []
        labels: list[list[str]] = []
        classes = [f"intent_{c}" for c in range(num_classes)]
        for c in range(num_classes):
            noise = torch.randn(samples_per_class, dim) * 0.02
            pts = torch.nn.functional.normalize(centers[c].unsqueeze(0) + noise, p=2, dim=-1)
            emb_list.append(pts)
            labels.extend([[classes[c]]] * samples_per_class)
        embs = torch.cat(emb_list, dim=0)

        probe = SecondaryLinearProbe(label_mode=LabelMode.SINGLE_LABEL, seed=42)
        self.assertEqual(probe.max_iter, 200)
        self.assertAlmostEqual(probe.tol, 1e-4)
        self.assertTrue(probe.fit(embs, labels, classes))
        if probe._backend == "sklearn" and probe._sklearn_models is not None:
            n_iter = getattr(probe._sklearn_models, "n_iter_", None)
            if n_iter is not None:
                self.assertGreater(int(max(n_iter)), 0)
        probs = probe.predict_proba(embs)
        self.assertIsNotNone(probs)
        assert probs is not None
        preds = probs.argmax(dim=-1)
        targets = torch.tensor([c for c in range(num_classes) for _ in range(samples_per_class)])
        acc = float((preds == targets).float().mean().item())
        self.assertGreaterEqual(acc, 0.90)

    def test_bloom_clusterer_purity_and_small_n_cand(self) -> None:
        clusterer = BloomClusterer(min_cluster_size=5, rho=0.8, seed=42)

        # N_cand == 0
        empty_res = clusterer.filter_candidates(
            torch.empty((0, 8)),
            torch.empty(0, dtype=torch.int64),
            torch.empty(0, dtype=torch.float32),
            num_classes=2,
            high_conf_threshold=0.85,
        )
        self.assertEqual(empty_res.accepted_mask.numel(), 0)

        # 0 < N_cand < min_cluster_size
        small_emb = l2_normalize_fp32(torch.randn(3, 8))
        small_preds = torch.tensor([0, 0, 1], dtype=torch.int64)
        small_confs = torch.tensor([0.92, 0.70, 0.88], dtype=torch.float32)
        small_res = clusterer.filter_candidates(
            small_emb, small_preds, small_confs, num_classes=2, high_conf_threshold=0.85
        )
        self.assertEqual(small_res.accepted_mask.tolist(), [True, False, True])
        self.assertEqual(small_res.review_mask.tolist(), [False, True, False])

        # Pure cluster vs mixed cluster when N_cand >= min_cluster_size
        c0 = l2_normalize_fp32(torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 6))
        c1 = l2_normalize_fp32(torch.tensor([[0.0, 1.0, 0.0, 0.0]] * 6))
        cand_emb = torch.cat([c0, c1], dim=0)
        # Cluster 0 all pred=0 (purity=1.0 >= 0.8); Cluster 1 half pred=0, half pred=1 (purity=0.5 < 0.8)
        cand_preds = torch.tensor([0] * 6 + [0, 0, 0, 1, 1, 1], dtype=torch.int64)
        cand_confs = torch.full((12,), 0.85, dtype=torch.float32)
        res = clusterer.filter_candidates(
            cand_emb, cand_preds, cand_confs, num_classes=2, high_conf_threshold=0.85
        )
        self.assertEqual(int(res.accepted_mask.sum().item()), 6)
        self.assertEqual(int(res.review_mask.sum().item()), 6)

    def test_clusterer_min_size_clamp_kmeans_and_multilabel_jaccard(self) -> None:
        # min_cluster_size=1 must clamp to >= 2 for HDBSCAN compatibility.
        c_min = BloomClusterer(min_cluster_size=1, rho=0.8, seed=42)
        self.assertEqual(c_min.min_cluster_size, 2)

        # K-Means fallback must avoid n_clusters == 1 when num_classes >= 2 and n_cand >= 2.
        clusterer = BloomClusterer(min_cluster_size=5, rho=0.8, seed=7)
        emb_two = l2_normalize_fp32(
            torch.tensor([[1.0, 0.0, 0.0]] * 4 + [[0.0, 1.0, 0.0]] * 3)
        )
        with patch("Sproutly.Engine.bloom_loop._has_hdbscan", return_value=False):
            cids = clusterer._cluster_embeddings(emb_two, num_classes=2)
        self.assertGreaterEqual(len(set(cids.tolist())), 2)

        # Multi-label Jaccard purity: 5 samples with {0,1} and 1 sample with {0,1,2} (Jaccard=2/3=0.667)
        # Cluster mean Jaccard = (5 + 2/3) / 6 = 0.944 >= 0.80 -> 5 accepted, 1 review.
        ml_emb = l2_normalize_fp32(torch.tensor([[1.0, 1.0, 0.0, 0.0]] * 6))
        ml_preds = torch.tensor(
            [[True, True, False]] * 5 + [[True, True, True]],
            dtype=torch.bool,
        )
        ml_confs = torch.full((6,), 0.85, dtype=torch.float32)
        ml_res = clusterer.filter_candidates(
            ml_emb,
            ml_preds,
            ml_confs,
            num_classes=3,
            high_conf_threshold=0.90,
            label_mode=LabelMode.MULTI_LABEL,
        )
        self.assertEqual(int(ml_res.accepted_mask.sum().item()), 5)
        self.assertEqual(int(ml_res.review_mask.sum().item()), 1)

    def test_secondary_probe_l2_reg_and_sample_weights(self) -> None:
        embs, _, gt, _ = _make_clustered_embeddings(num_classes=2, samples_per_class=6, dim=8)
        labels = [gt[f"c{c}_s{j}"] for c in range(2) for j in range(6)]
        weights = [1.0 if j < 2 else 0.25 for _ in range(2) for j in range(6)]
        probe = SecondaryLinearProbe(label_mode=LabelMode.SINGLE_LABEL, l2_reg=0.5, seed=42)
        self.assertTrue(probe.fit(embs, labels, ["class_0", "class_1"], sample_weights=weights))
        if probe._backend == "sklearn_single":
            self.assertAlmostEqual(probe._sklearn_models.C, 2.0, places=5)

    def test_prototype_bank_anchor_seeds_false_allows_drift(self) -> None:
        embs, sids, _, seeds = _make_clustered_embeddings(num_classes=2, samples_per_class=6, dim=8)
        bank = PrototypeBank(max_prototypes_per_class=2, update_mode="medoid", anchor_seeds=False)
        bank.init_anchors(embs, sids, seeds)

        self.assertEqual(bank.anchor_prototypes["class_0"].shape[0], 0)
        initial_dyn = bank.dynamic_prototypes["class_0"].clone()
        self.assertEqual(initial_dyn.shape[0], 2)
        self.assertEqual(bank.get_class_prototypes("class_0").shape[0], 2)

        snap0 = bank.snapshot()
        drifted_batch = l2_normalize_fp32(torch.tensor([[0.8, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 3))
        bank.update_dynamic("class_0", drifted_batch)
        self.assertEqual(bank.dynamic_prototypes["class_0"].shape[0], 2)
        self.assertFalse(torch.allclose(bank.dynamic_prototypes["class_0"], initial_dyn))

        bank.restore(snap0)
        self.assertTrue(torch.allclose(bank.dynamic_prototypes["class_0"], initial_dyn))

    def test_clusterer_hdbscan_receives_float64(self) -> None:
        recorded_dtypes: list[np.dtype] = []

        class _FakeHDBSCAN:
            def __init__(self, min_cluster_size: int, metric: str) -> None:
                self.min_cluster_size = min_cluster_size
                self.metric = metric

            def fit_predict(self, data: np.ndarray) -> np.ndarray:
                recorded_dtypes.append(data.dtype)
                return np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)

        fake_mod = types.SimpleNamespace(HDBSCAN=_FakeHDBSCAN)
        clusterer = BloomClusterer(min_cluster_size=3, rho=0.8, seed=42)
        emb = l2_normalize_fp32(torch.randn(6, 4))
        with (
            patch("Sproutly.Engine.bloom_loop._has_hdbscan", return_value=True),
            patch.dict(sys.modules, {"hdbscan": fake_mod}),
        ):
            cids = clusterer._cluster_embeddings(emb, num_classes=2)

        self.assertEqual(recorded_dtypes, [np.float64])
        self.assertEqual(cids.tolist(), [0, 0, 0, 1, 1, 1])


class TestBloomEngine(unittest.TestCase):
    def test_single_label_bloom_loop_with_session_store(self) -> None:
        embs, sids, gt, seeds = _make_clustered_embeddings(
            num_classes=3, samples_per_class=10, dim=16, noise=0.04, seed=42
        )
        cfg = BloomConfig(
            tau_sim=0.75,
            tau_min=0.55,
            tau_max=0.92,
            tau_step_down=0.05,
            tau_step_up=0.05,
            tau_margin=0.05,
            rho=0.80,
            eps=0.15,
            delta=0.01,
            max_prototypes_per_class=3,
            max_rounds=5,
            max_consecutive_rollbacks=2,
            min_cluster_size=4,
            use_secondary_probe=True,
            probe_weight=0.3,
            audit_sample_size=6,
            audit_boundary_ratio=0.5,
            seed=42,
        )
        auditor = OracleAuditor(gt, sample_size=cfg.audit_sample_size, boundary_ratio=cfg.audit_boundary_ratio)
        engine = BloomEngine(cfg, label_mode=LabelMode.SINGLE_LABEL)

        with tempfile.TemporaryDirectory() as tmpdir:
            store = SessionStore(Path(tmpdir) / "bloom.db")
            store.create_session(TaskType.IMAGE_CLS, LabelMode.SINGLE_LABEL, config=cfg)
            result = engine.run(embs, sids, seeds, auditor=auditor, session=store)

            self.assertGreaterEqual(result["coverage"], 0.9)
            self.assertGreater(len(result["rounds"]), 0)
            self.assertEqual(result["human_cost"], auditor.total_human_queries)

            correct = sum(
                1
                for sid, item in result["assignments"].items()
                if item.labels == gt[sid]
            )
            self.assertEqual(correct, len(sids))
            self.assertEqual(len(store.get_round_summaries()), len(result["rounds"]))
            store.close()

    def test_multi_label_with_unknown_samples(self) -> None:
        dim = 12
        # 3 classes + samples belonging to (alpha, beta) + orthogonal unknown samples
        c0 = torch.tensor([1.0, 0.0, 0.0] + [0.0] * (dim - 3))
        c1 = torch.tensor([0.0, 1.0, 0.0] + [0.0] * (dim - 3))
        c2 = torch.tensor([0.0, 0.0, 1.0] + [0.0] * (dim - 3))
        c_both = l2_normalize_fp32((c0 + c1).unsqueeze(0)).squeeze(0)
        c_unk = torch.tensor([0.0, 0.0, 0.0, 1.0] + [0.0] * (dim - 4))

        vectors = []
        sids = []
        gt: dict[str, list[str]] = {}
        seeds: dict[str, list[str]] = {}

        for i in range(5):
            vectors.append(c0)
            sid = f"a_{i}"
            sids.append(sid)
            gt[sid] = ["alpha"]
            if i == 0:
                seeds[sid] = ["alpha"]

        for i in range(5):
            vectors.append(c1)
            sid = f"b_{i}"
            sids.append(sid)
            gt[sid] = ["beta"]
            if i == 0:
                seeds[sid] = ["beta"]

        for i in range(5):
            vectors.append(c2)
            sid = f"g_{i}"
            sids.append(sid)
            gt[sid] = ["gamma"]
            if i == 0:
                seeds[sid] = ["gamma"]

        for i in range(5):
            vectors.append(c_both)
            sid = f"ab_{i}"
            sids.append(sid)
            gt[sid] = ["alpha", "beta"]

        for i in range(4):
            vectors.append(c_unk)
            sid = f"unk_{i}"
            sids.append(sid)
            gt[sid] = []

        embs = l2_normalize_fp32(torch.stack(vectors, dim=0))
        cfg = BloomConfig(
            tau_sim=0.65,
            tau_min=0.60,
            tau_margin=0.05,
            min_cluster_size=4,
            max_rounds=3,
            use_secondary_probe=False,
            audit_sample_size=6,
        )
        auditor = OracleAuditor(gt, sample_size=6, boundary_ratio=0.5, seed=42)
        engine = BloomEngine(cfg, label_mode=LabelMode.MULTI_LABEL)
        result = engine.run(embs, sids, seeds, auditor=auditor)

        # Dual-label samples should receive both alpha and beta; unknown samples stay unknown.
        for i in range(5):
            self.assertEqual(set(result["assignments"][f"ab_{i}"].labels), {"alpha", "beta"})
        for i in range(4):
            self.assertEqual(result["assignments"][f"unk_{i}"].status, "unknown")
            self.assertEqual(result["assignments"][f"unk_{i}"].labels, [])

    def test_n_cand_zero_stops_cleanly(self) -> None:
        embs, sids, gt, seeds = _make_clustered_embeddings(num_classes=2, samples_per_class=6, dim=8)
        # Set orthogonal unlabeled vectors so no candidate reaches tau_sim.
        for idx in range(len(sids)):
            if sids[idx] not in seeds:
                embs[idx] = l2_normalize_fp32(
                    torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
                ).squeeze(0)

        # When tau_sim > tau_min, N_cand == 0 lowers tau_sim across rounds instead of stopping at round 1.
        cfg_step_down = BloomConfig(
            tau_sim=0.75,
            tau_min=0.65,
            tau_step_down=0.05,
            tau_margin=0.05,
            max_rounds=5,
            use_secondary_probe=False,
        )
        auditor = OracleAuditor(gt, sample_size=4)
        res_step = BloomEngine(cfg_step_down).run(embs, sids, seeds, auditor=auditor)
        self.assertEqual(len(res_step["rounds"]), 3)
        self.assertAlmostEqual(res_step["rounds"][0].tau_sim_used, 0.75, places=5)
        self.assertAlmostEqual(res_step["rounds"][1].tau_sim_used, 0.70, places=5)
        self.assertAlmostEqual(res_step["rounds"][2].tau_sim_used, 0.65, places=5)

        # When already at tau_min, N_cand == 0 stops in 1 round cleanly.
        cfg_at_min = BloomConfig(
            tau_sim=0.55,
            tau_min=0.55,
            tau_margin=0.05,
            max_rounds=4,
            use_secondary_probe=False,
        )
        res_min = BloomEngine(cfg_at_min).run(embs, sids, seeds, auditor=auditor)
        self.assertEqual(len(res_min["rounds"]), 1)
        self.assertEqual(res_min["rounds"][0].accepted_count, 0)
        self.assertFalse(res_min["rounds"][0].rolled_back)

    def test_accepted_zero_lowers_tau_and_revisits_review_queue(self) -> None:
        # Round 1: small candidate pool (< min_cluster_size) with conf < high_conf -> all go to review_queue.
        # Because tau_sim (0.80) > tau_min (0.60), round 2 lowers tau_sim to 0.70, pulling in more samples
        # and resolving the earlier review_queue items as auto.
        dim = 8
        c0 = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        c0_med = l2_normalize_fp32(torch.tensor([[0.82, 0.57, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])).squeeze(0)
        c0_low = l2_normalize_fp32(torch.tensor([[0.72, 0.69, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])).squeeze(0)

        vecs = [c0, c0_med, c0_med, c0_low, c0_low]
        sids = ["s0", "u_med_0", "u_med_1", "u_low_0", "u_low_1"]
        seeds = {"s0": ["only"]}
        gt = {sid: ["only"] for sid in sids}

        embs = torch.stack(vecs, dim=0)
        cfg = BloomConfig(
            tau_sim=0.80,
            tau_min=0.60,
            tau_step_down=0.10,
            tau_margin=0.05,
            min_cluster_size=4,
            max_rounds=3,
            use_secondary_probe=False,
            audit_sample_size=2,
        )
        auditor = OracleAuditor(gt, sample_size=2)
        res = BloomEngine(cfg).run(embs, sids, seeds, auditor=auditor)
        self.assertGreaterEqual(len(res["rounds"]), 2)
        self.assertEqual(res["rounds"][0].accepted_count, 0)
        self.assertEqual(res["rounds"][0].review_count, 2)
        self.assertGreater(res["rounds"][1].accepted_count, 0)
        self.assertEqual(res["coverage"], 1.0)

    def test_consecutive_rollback_guard_and_sqlite_revert(self) -> None:
        embs, sids, _, seeds = _make_clustered_embeddings(num_classes=2, samples_per_class=8, dim=8)
        # Adversarial ground truth: all unlabeled samples have flipped labels -> audit_error_rate = 1.0 > eps.
        bad_gt = {}
        for sid in sids:
            if sid in seeds:
                bad_gt[sid] = seeds[sid]
            else:
                bad_gt[sid] = ["class_1"] if sid.startswith("c0") else ["class_0"]

        cfg = BloomConfig(
            tau_sim=0.75,
            tau_step_up=0.08,
            tau_max=0.90,
            eps=0.10,
            max_rounds=5,
            max_consecutive_rollbacks=2,
            min_cluster_size=4,
            use_secondary_probe=False,
            audit_sample_size=4,
            scoring_mode="centroid_max",
            centroid_weight=0.5,
        )
        auditor = OracleAuditor(bad_gt, sample_size=4, boundary_ratio=0.5, seed=42)
        engine = BloomEngine(cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            store = SessionStore(Path(tmpdir) / "rollback.db")
            store.create_session(TaskType.TEXT_CLS, LabelMode.SINGLE_LABEL, config=cfg)
            result = engine.run(embs, sids, seeds, auditor=auditor, session=store)

            self.assertEqual(len(result["rounds"]), 2)
            self.assertTrue(all(r.rolled_back for r in result["rounds"]))
            self.assertAlmostEqual(result["rounds"][0].tau_sim_used, 0.75, places=5)
            self.assertAlmostEqual(result["rounds"][1].tau_sim_used, 0.83, places=5)

            # Seeds remain seed, audited samples retain their reviewed labels, and un-audited revert to unknown.
            reviewed_count = 0
            unknown_count = 0
            for sid, item in result["assignments"].items():
                if sid in seeds:
                    self.assertEqual(item.status, "seed")
                elif item.status == "reviewed":
                    reviewed_count += 1
                    self.assertEqual(item.labels, bad_gt[sid])
                else:
                    unknown_count += 1
                    self.assertEqual(item.status, "unknown")
            self.assertGreater(reviewed_count, 0)
            self.assertGreater(unknown_count, 0)

            persisted = store.get_current_assignments()
            self.assertEqual(
                sum(1 for x in persisted.values() if x.status == "reviewed"),
                reviewed_count,
            )
            store.close()

    def test_step_round_confidence_clamp_and_per_cluster_prototype_update(self) -> None:
        # Two distinct sub-clusters for class_0 plus class_1 to verify per-cluster update_dynamic.
        dim = 8
        c0_sub_a = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        c0_sub_b = l2_normalize_fp32(torch.tensor([[0.82, 0.57, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])).squeeze(0)
        c1_vec = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        vecs = [c0_sub_a, c0_sub_b, c1_vec]
        sids = ["seed_0a", "seed_0b", "seed_1"]
        seeds = {"seed_0a": ["class_0"], "seed_0b": ["class_0"], "seed_1": ["class_1"]}
        gt = dict(seeds)

        for i in range(4):
            vecs.append(c0_sub_a)
            sid = f"p0a_{i}"
            sids.append(sid)
            gt[sid] = ["class_0"]
        for i in range(4):
            vecs.append(c0_sub_b)
            sid = f"p0b_{i}"
            sids.append(sid)
            gt[sid] = ["class_0"]
        for i in range(4):
            vecs.append(c1_vec)
            sid = f"p1_{i}"
            sids.append(sid)
            gt[sid] = ["class_1"]

        embs = torch.stack(vecs, dim=0)
        cfg = BloomConfig(
            tau_sim=0.80,
            tau_min=0.55,
            tau_margin=0.05,
            min_cluster_size=3,
            max_prototypes_per_class=4,
            use_secondary_probe=False,
            audit_sample_size=2,
        )
        engine = BloomEngine(cfg, label_mode=LabelMode.SINGLE_LABEL)
        bank = PrototypeBank(max_prototypes_per_class=4, update_mode="medoid")
        bank.init_anchors(embs, sids, seeds)
        assignments = {
            sid: LabelAssignment(
                sid,
                list(seeds[sid]) if sid in seeds else [],
                "seed" if sid in seeds else "init",
                0,
                1.0 if sid in seeds else 0.0,
                "seed" if sid in seeds else "unknown",
            )
            for sid in sids
        }

        auditor = OracleAuditor(gt, sample_size=2)
        step_res = engine.step_round(
            round_idx=1,
            embeddings=embs,
            sample_ids=sids,
            bank=bank,
            assignments=assignments,
            current_tau_sim=cfg.tau_sim,
            auditor=auditor,
        )
        self.assertFalse(step_res["rolled_back"])
        self.assertEqual(step_res["new_accepted"], 12)
        # Expect 2 dynamic prototypes for class_0 (one per sub-cluster).
        self.assertEqual(bank.dynamic_prototypes["class_0"].shape[0], 2)

        # Confidence clamping check for out-of-range scores (negative and > 1.0).
        raw_scores = torch.tensor([[1.0005], [-0.25]], dtype=torch.float32)
        with patch.object(engine, "_score_pool", return_value=raw_scores):
            tiny_embs = torch.tensor([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]], dtype=torch.float32)
            tiny_sids = ["s0", "u0", "u1"]
            tiny_bank = PrototypeBank()
            tiny_bank.init_anchors(tiny_embs, tiny_sids, {"s0": ["only"]})
            tiny_assign = {
                "s0": LabelAssignment("s0", ["only"], "seed", 0, 1.0, "seed"),
                "u0": LabelAssignment("u0", [], "init", 0, 0.0, "unknown"),
                "u1": LabelAssignment("u1", [], "init", 0, 0.0, "unknown"),
            }
            clamp_res = engine.step_round(
                round_idx=1,
                embeddings=tiny_embs,
                sample_ids=tiny_sids,
                bank=tiny_bank,
                assignments=tiny_assign,
                current_tau_sim=-0.5,
                auditor=OracleAuditor({"u0": ["only"], "u1": ["only"]}, sample_size=0),
            )
            self.assertEqual(clamp_res["assignments"]["u0"].confidence, 1.0)
            self.assertEqual(clamp_res["assignments"]["u1"].confidence, 0.0)

    def test_single_class_seed_and_small_candidate_count(self) -> None:
        embs, sids, _, _ = _make_clustered_embeddings(num_classes=1, samples_per_class=5, dim=8, noise=0.02)
        gt = {sid: ["only_class"] for sid in sids}
        seeds = {sids[0]: ["only_class"]}
        cfg = BloomConfig(
            tau_sim=0.70,
            tau_margin=0.05,
            min_cluster_size=6,  # N_cand (4) < min_cluster_size (6)
            max_rounds=2,
            use_secondary_probe=True,
            audit_sample_size=4,
        )
        auditor = OracleAuditor(gt, sample_size=4)
        engine = BloomEngine(cfg)
        result = engine.run(embs, sids, seeds, auditor=auditor)

        self.assertGreaterEqual(len(result["rounds"]), 1)
        self.assertGreater(result["coverage"], 0.5)

    def test_score_pool_scale_consistency_and_probe_regularization(self) -> None:
        self.assertGreaterEqual(SecondaryLinearProbe().l2_reg, 0.5)

        embs = l2_normalize_fp32(
            torch.tensor(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.98, 0.1, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.1, 0.98, 0.0, 0.0],
                    [-1.0, 0.0, 0.0, 0.0],  # negative cosine to class_0, 0 to class_1
                    [0.0, 0.0, 1.0, 0.0],   # orthogonal to both classes
                    [0.8, 0.6, 0.0, 0.0],
                ],
                dtype=torch.float32,
            )
        )
        sids = ["s0a", "s0b", "s1a", "s1b", "neg", "orth", "near"]
        seeds = {"s0a": ["c0"], "s0b": ["c0"], "s1a": ["c1"], "s1b": ["c1"]}
        assignments = {
            sid: LabelAssignment(
                sid,
                list(seeds[sid]) if sid in seeds else [],
                "seed" if sid in seeds else "init",
                0,
                1.0 if sid in seeds else 0.0,
                "seed" if sid in seeds else "unknown",
            )
            for sid in sids
        }
        bank = PrototypeBank()
        bank.init_anchors(embs, sids, seeds)

        engine_no_probe = BloomEngine(BloomConfig(use_secondary_probe=False))
        engine_zero_w = BloomEngine(BloomConfig(use_secondary_probe=True, probe_weight=0.0))
        engine_tiny_w = BloomEngine(BloomConfig(use_secondary_probe=True, probe_weight=1e-4))

        scores_no_probe = engine_no_probe._score_pool(bank, embs, [4, 5, 6], [0, 1, 2, 3], sids, assignments)
        scores_zero_w = engine_zero_w._score_pool(bank, embs, [4, 5, 6], [0, 1, 2, 3], sids, assignments)
        scores_tiny_w = engine_tiny_w._score_pool(bank, embs, [4, 5, 6], [0, 1, 2, 3], sids, assignments)

        # Clamped to [0, 1] without (x + 1) * 0.5 shift, so orthogonal/negative remain near 0.
        self.assertTrue(torch.all(scores_no_probe >= 0.0))
        self.assertTrue(torch.all(scores_no_probe <= 1.0))
        self.assertAlmostEqual(float(scores_no_probe[0, 0].item()), 0.0, places=5)
        self.assertAlmostEqual(float(scores_no_probe[1, 0].item()), 0.0, places=5)
        self.assertTrue(torch.allclose(scores_no_probe, scores_zero_w, atol=1e-6))
        self.assertLess(float((scores_no_probe - scores_tiny_w).abs().max().item()), 1e-3)

    def test_bloom_engine_anchor_seeds_false_runs_cleanly(self) -> None:
        embs, sids, gt, seeds = _make_clustered_embeddings(
            num_classes=3, samples_per_class=8, dim=12, noise=0.04, seed=11
        )
        cfg = BloomConfig(
            tau_sim=0.75,
            tau_min=0.55,
            tau_margin=0.05,
            min_cluster_size=3,
            max_prototypes_per_class=2,
            max_rounds=4,
            anchor_seeds=False,
            audit_sample_size=4,
        )
        auditor = OracleAuditor(gt, sample_size=4, seed=11)
        res = BloomEngine(cfg).run(embs, sids, seeds, auditor=auditor)
        self.assertGreaterEqual(res["coverage"], 0.9)
        self.assertGreater(len(res["rounds"]), 0)

    def test_clusterer_hdbscan_high_noise_fallbacks_to_kmeans(self) -> None:
        # Case 1: HDBSCAN marks > 50% as noise (-1) -> must fall back to K-Means and preserve purity.
        class _HighNoiseHDBSCAN:
            def __init__(self, min_cluster_size: int, metric: str) -> None:
                self.min_cluster_size = min_cluster_size
                self.metric = metric

            def fit_predict(self, data: np.ndarray) -> np.ndarray:
                out = np.full((data.shape[0],), -1, dtype=np.int64)
                out[:3] = 0
                return out

        gen = torch.Generator().manual_seed(7)
        c0 = l2_normalize_fp32(torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 5) + 0.02 * torch.randn(5, 4, generator=gen))
        c1 = l2_normalize_fp32(torch.tensor([[0.0, 1.0, 0.0, 0.0]] * 5) + 0.02 * torch.randn(5, 4, generator=gen))
        cand_emb = torch.cat([c0, c1], dim=0)
        cand_preds = torch.tensor([0] * 5 + [1] * 5, dtype=torch.int64)
        cand_confs = torch.full((10,), 0.70, dtype=torch.float32)

        clusterer = BloomClusterer(min_cluster_size=3, rho=0.80, seed=42)
        fake_noise_mod = types.SimpleNamespace(HDBSCAN=_HighNoiseHDBSCAN)
        with (
            patch("Sproutly.Engine.bloom_loop._has_hdbscan", return_value=True),
            patch.dict(sys.modules, {"hdbscan": fake_noise_mod}),
        ):
            cids = clusterer._cluster_embeddings(cand_emb, num_classes=2)
            res = clusterer.filter_candidates(
                cand_emb,
                cand_preds,
                cand_confs,
                num_classes=2,
                high_conf_threshold=0.95,
            )

        self.assertFalse(torch.any(cids < 0).item())
        self.assertGreaterEqual(len(set(cids.tolist())), 2)
        self.assertEqual(int(res.accepted_mask.sum().item()), 10)
        self.assertEqual(int(res.review_mask.sum().item()), 0)

        # Case 2: HDBSCAN finds only 1 cluster when >= 2 expected -> fallback to K-Means.
        class _SingleClusterHDBSCAN:
            def __init__(self, min_cluster_size: int, metric: str) -> None:
                pass

            def fit_predict(self, data: np.ndarray) -> np.ndarray:
                return np.zeros((data.shape[0],), dtype=np.int64)

        fake_single_mod = types.SimpleNamespace(HDBSCAN=_SingleClusterHDBSCAN)
        with (
            patch("Sproutly.Engine.bloom_loop._has_hdbscan", return_value=True),
            patch.dict(sys.modules, {"hdbscan": fake_single_mod}),
        ):
            cids_single = clusterer._cluster_embeddings(cand_emb, num_classes=2)
        self.assertGreaterEqual(len(set(cids_single.tolist())), 2)

    def test_calibrated_probe_and_min_samples_per_class_c10(self) -> None:
        num_classes = 10
        dim = 32
        gen = torch.Generator().manual_seed(123)
        centers = torch.eye(num_classes, dim, dtype=torch.float32)

        # Part 1: When each class has 2 seeds (< probe_min_samples_per_class=3), probe stays inactive.
        emb_list: list[torch.Tensor] = []
        sids: list[str] = []
        seeds_2: dict[str, list[str]] = {}
        for c in range(num_classes):
            for j in range(4):
                sid = f"c{c}_s{j}"
                vec = centers[c] + 0.08 * torch.randn(dim, generator=gen)
                emb_list.append(vec)
                sids.append(sid)
                if j < 2:
                    seeds_2[sid] = [f"cls_{c}"]
        embs_2 = l2_normalize_fp32(torch.stack(emb_list, dim=0))
        assign_2 = {
            sid: LabelAssignment(
                sid,
                list(seeds_2[sid]) if sid in seeds_2 else [],
                "seed" if sid in seeds_2 else "init",
                0,
                1.0 if sid in seeds_2 else 0.0,
                "seed" if sid in seeds_2 else "unknown",
            )
            for sid in sids
        }
        bank_2 = PrototypeBank()
        bank_2.init_anchors(embs_2, sids, seeds_2)
        labeled_2 = [i for i, sid in enumerate(sids) if sid in seeds_2]
        pool_2 = [i for i, sid in enumerate(sids) if sid not in seeds_2]

        eng_no_probe = BloomEngine(BloomConfig(use_secondary_probe=False))
        eng_min3 = BloomEngine(
            BloomConfig(
                use_secondary_probe=True,
                probe_weight=0.3,
                probe_mode="calibrated_blend",
                probe_min_samples_per_class=3,
            )
        )
        s_no = eng_no_probe._score_pool(bank_2, embs_2, pool_2, labeled_2, sids, assign_2)
        s_min3 = eng_min3._score_pool(bank_2, embs_2, pool_2, labeled_2, sids, assign_2)
        self.assertTrue(torch.allclose(s_no, s_min3, atol=1e-6))

        # Part 2: With 4 seeds per class (>= 3) and C=10, calibrated_blend improves top-1 score and margin vs blend.
        emb_c10: list[torch.Tensor] = []
        sids_c10: list[str] = []
        seeds_4: dict[str, list[str]] = {}
        for c in range(num_classes):
            for j in range(4):
                sid = f"tr_{c}_{j}"
                emb_c10.append(centers[c] + 0.05 * torch.randn(dim, generator=gen))
                sids_c10.append(sid)
                seeds_4[sid] = [f"cls_{c}"]
        # Add test pool items aligned with class 0 + mild class 1 overlap.
        for j in range(6):
            sid = f"te_{j}"
            emb_c10.append(0.8 * centers[0] + 0.35 * centers[1] + 0.05 * torch.randn(dim, generator=gen))
            sids_c10.append(sid)
        embs_c10 = l2_normalize_fp32(torch.stack(emb_c10, dim=0))
        assign_4 = {
            sid: LabelAssignment(
                sid,
                list(seeds_4[sid]) if sid in seeds_4 else [],
                "seed" if sid in seeds_4 else "init",
                0,
                1.0 if sid in seeds_4 else 0.0,
                "seed" if sid in seeds_4 else "unknown",
            )
            for sid in sids_c10
        }
        bank_4 = PrototypeBank()
        bank_4.init_anchors(embs_c10, sids_c10, seeds_4)
        labeled_4 = [i for i, sid in enumerate(sids_c10) if sid in seeds_4]
        pool_4 = [i for i, sid in enumerate(sids_c10) if sid not in seeds_4]

        eng_blend = BloomEngine(
            BloomConfig(
                use_secondary_probe=True,
                probe_weight=0.3,
                probe_mode="blend",
                probe_min_samples_per_class=3,
            )
        )
        eng_cal = BloomEngine(
            BloomConfig(
                use_secondary_probe=True,
                probe_weight=0.3,
                probe_mode="calibrated_blend",
                probe_min_samples_per_class=3,
            )
        )
        eng_gate = BloomEngine(
            BloomConfig(
                use_secondary_probe=True,
                probe_weight=0.3,
                probe_mode="gate",
                probe_min_samples_per_class=3,
            )
        )
        sc_raw = eng_no_probe._score_pool(bank_4, embs_c10, pool_4, labeled_4, sids_c10, assign_4)
        sc_blend = eng_blend._score_pool(bank_4, embs_c10, pool_4, labeled_4, sids_c10, assign_4)
        sc_cal = eng_cal._score_pool(bank_4, embs_c10, pool_4, labeled_4, sids_c10, assign_4)
        sc_gate = eng_gate._score_pool(bank_4, embs_c10, pool_4, labeled_4, sids_c10, assign_4)

        top2_blend = torch.topk(sc_blend, k=2, dim=-1).values
        top2_cal = torch.topk(sc_cal, k=2, dim=-1).values
        margin_blend = (top2_blend[:, 0] - top2_blend[:, 1]).mean()
        margin_cal = (top2_cal[:, 0] - top2_cal[:, 1]).mean()

        self.assertGreater(float(sc_cal[:, 0].mean().item()), float(sc_blend[:, 0].mean().item()))
        self.assertGreater(float(margin_cal.item()), float(margin_blend.item()))
        # Gate mode preserves cosine magnitude when probe agrees with prototype argmax.
        self.assertTrue(torch.allclose(sc_gate, sc_raw, atol=1e-6))

    def test_anisotropic_low_cosine_distribution_with_bloom_config(self) -> None:
        # Simulate DINOv2 / MiniLM anisotropic cone (same-class raw cosine ~0.35-0.60) + high intra-class variance.
        gen = torch.Generator().manual_seed(42)
        num_classes = 4
        samples_per_class = 25
        dim = 128

        shared_offset = torch.zeros(dim, dtype=torch.float32)
        shared_offset[:8] = 0.55  # Shared anisotropic offset (norm ~1.56)
        class_dirs = torch.zeros((num_classes, dim), dtype=torch.float32)
        for c in range(num_classes):
            class_dirs[c, 8 + c * 8 : 8 + (c + 1) * 8] = 0.55  # Class signal (norm ~1.56)

        vecs: list[torch.Tensor] = []
        sids: list[str] = []
        gt: dict[str, list[str]] = {}
        seeds: dict[str, list[str]] = {}
        for c in range(num_classes):
            cls_name = f"cls_{c}"
            for j in range(samples_per_class):
                sid = f"c{c}_{j}"
                vec = shared_offset + class_dirs[c] + 0.22 * torch.randn(dim, generator=gen)
                vecs.append(vec)
                sids.append(sid)
                gt[sid] = [cls_name]
                if j < 3:
                    seeds[sid] = [cls_name]
        embs = l2_normalize_fp32(torch.stack(vecs, dim=0))

        # Old static configuration fails because raw cosine is ~0.35-0.60 (< tau_min=0.55) and margin is tight.
        old_cfg = BloomConfig(
            tau_sim=0.78,
            tau_min=0.55,
            tau_max=0.92,
            tau_margin=0.08,
            rho=0.80,
            eps=0.15,
            max_rounds=8,
            min_cluster_size=5,
            use_secondary_probe=True,
            probe_mode="blend",
            probe_min_samples_per_class=1,
            center_embeddings=False,
            auto_calibrate_tau=False,
            audit_sample_size=16,
            audit_ratio=1.0,
            seed=42,
        )
        old_auditor = OracleAuditor(gt, sample_size=old_cfg.audit_sample_size, seed=42)
        old_res = BloomEngine(old_cfg).run(embs, sids, seeds, auditor=old_auditor)
        self.assertLess(old_res["coverage"], 0.35)

        # New calibrated configuration recovers high coverage and high accuracy with low human cost.
        new_cfg = BloomConfig(
            tau_sim=0.55,
            tau_min=0.25,
            tau_max=0.92,
            tau_step_down=0.05,
            tau_step_up=0.05,
            tau_margin=0.04,
            rho=0.75,
            eps=0.15,
            max_rounds=8,
            min_cluster_size=5,
            use_secondary_probe=True,
            probe_weight=0.3,
            probe_mode="calibrated_blend",
            probe_min_samples_per_class=3,
            center_embeddings=True,
            auto_calibrate_tau=True,
            calibrate_quantile=0.80,
            audit_sample_size=16,
            audit_ratio=0.15,
            seed=42,
        )
        new_auditor = OracleAuditor(gt, sample_size=new_cfg.audit_sample_size, seed=42)
        new_res = BloomEngine(new_cfg).run(embs, sids, seeds, auditor=new_auditor)

        self.assertIn("calibrated_tau_sim", new_res)
        self.assertIn("calibrated_tau_margin", new_res)
        self.assertGreaterEqual(new_res["coverage"], 0.75)

        labeled = [
            item
            for item in new_res["assignments"].values()
            if item.status in ("seed", "auto", "reviewed") and len(item.labels) > 0
        ]
        correct = sum(1 for item in labeled if item.labels == gt[item.sample_id])
        accuracy = correct / max(1, len(labeled))
        self.assertGreaterEqual(accuracy, 0.85)
        self.assertLess(new_res["human_cost"], old_res["human_cost"] + 25)

    def test_audit_ratio_limits_queries_and_restores_sample_size(self) -> None:
        embs, sids, gt, seeds = _make_clustered_embeddings(
            num_classes=2, samples_per_class=16, dim=16, noise=0.03, seed=9
        )
        cfg = BloomConfig(
            tau_sim=0.75,
            tau_min=0.55,
            tau_margin=0.05,
            min_cluster_size=4,
            max_rounds=3,
            use_secondary_probe=False,
            audit_sample_size=16,
            audit_ratio=0.15,
            seed=9,
        )
        auditor = OracleAuditor(gt, sample_size=cfg.audit_sample_size, seed=9)
        res = BloomEngine(cfg).run(embs, sids, seeds, auditor=auditor)

        # 28 unlabeled samples -> ceil(28 * 0.15) = 5 human queries instead of 16.
        self.assertEqual(auditor.sample_size, 16)
        self.assertLessEqual(res["human_cost"], 6)
        self.assertGreaterEqual(res["coverage"], 0.9)

        # Verify auditor.sample_size is restored even if audit raises an exception.
        engine = BloomEngine(cfg)
        bank = PrototypeBank()
        bank.init_anchors(embs, sids, seeds)
        assign = {
            sid: LabelAssignment(
                sid,
                list(seeds[sid]) if sid in seeds else [],
                "seed" if sid in seeds else "init",
                0,
                1.0 if sid in seeds else 0.0,
                "seed" if sid in seeds else "unknown",
            )
            for sid in sids
        }
        with patch.object(auditor, "audit", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                engine.step_round(
                    round_idx=1,
                    embeddings=embs,
                    sample_ids=sids,
                    bank=bank,
                    assignments=assign,
                    current_tau_sim=0.75,
                    auditor=auditor,
                )
        self.assertEqual(auditor.sample_size, 16)

    def test_prototype_bank_centroid_max_scoring(self) -> None:
        with self.assertRaises(ValueError):
            PrototypeBank(scoring_mode="invalid")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            PrototypeBank(scoring_mode="centroid_max", centroid_weight=1.5)

        embs = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=torch.float32,
        )
        sids = ["s0a", "s0b", "s1"]
        seeds = {"s0a": ["c0"], "s0b": ["c0"], "s1": ["c1"]}

        bank_max = PrototypeBank(scoring_mode="max")
        bank_cm = PrototypeBank(scoring_mode="centroid_max", centroid_weight=0.5)
        bank_max.init_anchors(embs, sids, seeds)
        bank_cm.init_anchors(embs, sids, seeds)

        query = l2_normalize_fp32(torch.tensor([[0.9, 0.1, 0.0, 0.0]], dtype=torch.float32))
        scores_max = bank_max.compute_class_scores(query)
        scores_cm = bank_cm.compute_class_scores(query)
        self.assertEqual(scores_cm.shape, (1, 2))
        self.assertEqual(scores_cm.dtype, torch.float32)

        # Single prototype class (c1) has identical score in both modes.
        self.assertAlmostEqual(float(scores_cm[0, 1].item()), float(scores_max[0, 1].item()), places=6)

        # Multi-prototype class (c0) blends max_sim and centroid_sim: 0.5 * max_sim + 0.5 * cent_sim.
        c0_protos = bank_cm.get_class_prototypes("c0")
        c0_centroid = l2_normalize_fp32(c0_protos.mean(dim=0, keepdim=True))
        expected_cent = float((query @ c0_centroid.T).item())
        expected_blend = 0.5 * float(scores_max[0, 0].item()) + 0.5 * expected_cent
        self.assertAlmostEqual(float(scores_cm[0, 0].item()), expected_blend, places=5)

    def test_clusterer_skips_hdbscan_high_dim_and_uses_minibatch_kmeans_large_n(self) -> None:
        hdbscan_calls = 0

        class _SpyHDBSCAN:
            def __init__(self, min_cluster_size: int, metric: str) -> None:
                pass

            def fit_predict(self, data: np.ndarray) -> np.ndarray:
                nonlocal hdbscan_calls
                hdbscan_calls += 1
                return np.zeros((data.shape[0],), dtype=np.int64)

        fake_mod = types.SimpleNamespace(HDBSCAN=_SpyHDBSCAN)
        high_dim_emb = l2_normalize_fp32(torch.randn(16, 128))
        auto_clusterer = BloomClusterer(
            min_cluster_size=3,
            backend="auto",
            hdbscan_max_dim=64,
            hdbscan_max_samples=1000,
        )
        with (
            patch("Sproutly.Engine.bloom_loop._has_hdbscan", return_value=True),
            patch.dict(sys.modules, {"hdbscan": fake_mod}),
        ):
            cids_auto = auto_clusterer._cluster_embeddings(high_dim_emb, num_classes=2)
            self.assertEqual(hdbscan_calls, 0)
            self.assertEqual(cids_auto.shape, (16,))
            self.assertEqual(cids_auto.dtype, torch.int64)

            # Sample-count threshold also skips HDBSCAN in auto mode.
            many_low_dim = l2_normalize_fp32(torch.randn(12, 4))
            small_cap_clusterer = BloomClusterer(
                min_cluster_size=3,
                backend="auto",
                hdbscan_max_dim=64,
                hdbscan_max_samples=10,
            )
            small_cap_clusterer._cluster_embeddings(many_low_dim, num_classes=2)
            self.assertEqual(hdbscan_calls, 0)

            # Explicit backend="hdbscan" forces HDBSCAN even when D > hdbscan_max_dim.
            forced_clusterer = BloomClusterer(min_cluster_size=3, backend="hdbscan")
            forced_clusterer._cluster_embeddings(high_dim_emb, num_classes=2)
            self.assertEqual(hdbscan_calls, 1)

        # MiniBatchKMeans is used when N_cand > 2000 and sklearn is available.
        from sklearn.cluster import MiniBatchKMeans as RealMiniBatchKMeans

        mb_kwargs_seen: list[dict[str, object]] = []

        def _spy_minibatch(*args: object, **kwargs: object) -> RealMiniBatchKMeans:
            mb_kwargs_seen.append(dict(kwargs))
            return RealMiniBatchKMeans(*args, **kwargs)  # type: ignore[arg-type]

        large_emb = l2_normalize_fp32(torch.randn(2005, 8))
        kmeans_clusterer = BloomClusterer(min_cluster_size=5, backend="kmeans", seed=17)
        with patch("sklearn.cluster.MiniBatchKMeans", side_effect=_spy_minibatch):
            large_cids = kmeans_clusterer._cluster_embeddings(large_emb, num_classes=3)

        self.assertEqual(len(mb_kwargs_seen), 1)
        self.assertEqual(mb_kwargs_seen[0]["n_init"], 3)
        self.assertEqual(mb_kwargs_seen[0]["batch_size"], 1024)
        self.assertEqual(mb_kwargs_seen[0]["random_state"], 17)
        self.assertEqual(large_cids.shape, (2005,))
        self.assertEqual(large_cids.dtype, torch.int64)

    def test_step_round_rollback_updates_dynamic_prototypes_from_kept_reviewed(self) -> None:
        embs = l2_normalize_fp32(
            torch.tensor(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.98, 0.2, 0.0, 0.0],
                    [0.2, 0.98, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                ],
                dtype=torch.float32,
            )
        )
        sids = ["s0", "s1", "u0", "u1", "u_sub"]
        seeds = {"s0": ["c0"], "s1": ["c1"]}
        bank = PrototypeBank(max_prototypes_per_class=3, update_mode="medoid", anchor_seeds=True)
        bank.init_anchors(embs, sids, seeds)
        initial_anchor_c0 = bank.anchor_prototypes["c0"].clone()

        assignments = {
            sid: LabelAssignment(
                sid,
                list(seeds[sid]) if sid in seeds else [],
                "seed" if sid in seeds else "init",
                0,
                1.0 if sid in seeds else 0.0,
                "seed" if sid in seeds else "unknown",
            )
            for sid in sids
        }

        def _cb(batch: list[LabelAssignment], r_idx: int) -> tuple[list[LabelAssignment], float]:
            reviewed = [
                LabelAssignment("u_sub", ["c0"], "interactive", r_idx, 1.0, "reviewed"),
                LabelAssignment("u1", ["nonexistent_cls"], "interactive", r_idx, 1.0, "reviewed"),
            ]
            return reviewed, 0.90  # Force rollback (> eps)

        auditor = InteractiveCallbackAuditor(callback=_cb, sample_size=2)
        cfg = BloomConfig(
            tau_sim=0.70,
            tau_min=0.50,
            tau_margin=0.05,
            eps=0.15,
            min_cluster_size=2,
            use_secondary_probe=False,
            audit_min_samples=1,
            rollback_mode="round",
        )
        engine = BloomEngine(cfg)
        step_res = engine.step_round(
            round_idx=1,
            embeddings=embs,
            sample_ids=sids,
            bank=bank,
            assignments=assignments,
            current_tau_sim=0.70,
            auditor=auditor,
        )

        self.assertTrue(step_res["rolled_back"])
        self.assertTrue(torch.allclose(bank.anchor_prototypes["c0"], initial_anchor_c0))
        self.assertEqual(bank.dynamic_prototypes["c0"].shape, (1, 4))
        self.assertTrue(torch.allclose(bank.dynamic_prototypes["c0"][0], embs[4], atol=1e-5))
        self.assertEqual(bank.dynamic_prototypes["c1"].shape[0], 0)

    def test_bloom_engine_run_returns_embedding_center_and_final_tau_sim(self) -> None:
        embs, sids, gt, seeds = _make_clustered_embeddings(
            num_classes=3, samples_per_class=8, dim=16, noise=0.04, seed=21
        )
        # Shift embeddings so mean-centering produces a non-zero center.
        shifted_embs = embs + 0.5
        auditor = OracleAuditor(gt, sample_size=4, seed=21)

        cfg_centered = BloomConfig(
            tau_sim=0.75,
            tau_min=0.45,
            tau_step_down=0.05,
            tau_margin=0.05,
            min_cluster_size=3,
            max_rounds=4,
            center_embeddings=True,
            auto_calibrate_tau=True,
            scoring_mode="centroid_max",
            centroid_weight=0.5,
            use_secondary_probe=False,
            audit_sample_size=4,
        )
        res_centered = BloomEngine(cfg_centered).run(shifted_embs, sids, seeds, auditor=auditor)
        self.assertIn("embedding_center", res_centered)
        self.assertIn("final_tau_sim", res_centered)
        center = res_centered["embedding_center"]
        self.assertIsNotNone(center)
        assert center is not None
        self.assertEqual(center.shape, (1, 16))
        self.assertEqual(center.dtype, torch.float32)
        self.assertIsInstance(res_centered["final_tau_sim"], float)
        self.assertGreaterEqual(res_centered["final_tau_sim"], cfg_centered.tau_min)
        self.assertLessEqual(res_centered["final_tau_sim"], cfg_centered.tau_max)

        cfg_uncentered = BloomConfig(
            tau_sim=0.75,
            tau_min=0.45,
            tau_margin=0.05,
            min_cluster_size=3,
            max_rounds=2,
            center_embeddings=False,
            use_secondary_probe=False,
            audit_sample_size=4,
        )
        res_uncentered = BloomEngine(cfg_uncentered).run(embs, sids, seeds, auditor=auditor)
        self.assertIsNone(res_uncentered["embedding_center"])
        self.assertIsInstance(res_uncentered["final_tau_sim"], float)

        res_empty = BloomEngine(cfg_centered).run(
            torch.empty((0, 16), dtype=torch.float32), [], {}, auditor=auditor
        )
        self.assertIsNone(res_empty["embedding_center"])
        self.assertAlmostEqual(res_empty["final_tau_sim"], cfg_centered.tau_sim, places=6)

    def test_multi_backbone_ensemble_modes_and_noise_rescue(self) -> None:
        emb_clean_1, sids, gt, seeds = _make_clustered_embeddings(
            num_classes=3, samples_per_class=10, dim=32, noise=0.04, seed=101
        )
        emb_clean_2, _, _, _ = _make_clustered_embeddings(
            num_classes=3, samples_per_class=10, dim=64, noise=0.04, seed=102
        )
        emb_clean_3, _, _, _ = _make_clustered_embeddings(
            num_classes=3, samples_per_class=10, dim=24, noise=0.04, seed=103
        )

        # Single-label across M=2 and M=3 for softmax, vote, and concat.
        for mode in ("softmax", "vote", "concat"):
            emb_inputs = (
                [emb_clean_1, emb_clean_2]
                if mode != "vote"
                else [emb_clean_1, emb_clean_2, emb_clean_3]
            )
            cfg = BloomConfig(
                tau_sim=0.35 if mode == "softmax" else 0.45,
                tau_min=0.20,
                tau_step_down=0.05,
                tau_margin=0.02,
                min_cluster_size=3,
                max_rounds=5,
                ensemble_mode=mode,
                ensemble_temperature=0.10,
                use_secondary_probe=False,
                audit_sample_size=4,
            )
            res = BloomEngine(cfg).run(
                emb_inputs, sids, seeds, auditor=OracleAuditor(gt, sample_size=4, seed=7)
            )
            self.assertEqual(res["n_backbones"], len(emb_inputs))
            self.assertEqual(res["ensemble_mode"], mode)
            expected_banks = 1 if mode == "concat" else len(emb_inputs)
            self.assertEqual(len(res["per_backbone_banks"]), expected_banks)
            self.assertGreater(res["coverage"], 0.70)
            metrics = evaluate_predictions(res["assignments"], gt)
            self.assertGreater(metrics["accuracy"], 0.70)

        # Multi-label M=2 ensemble check (construct c0 samples with both class_0 & class_1 features).
        ml_emb_1 = emb_clean_1.clone()
        ml_emb_2 = emb_clean_2.clone()
        c0_indices = [i for i, sid in enumerate(sids) if sid.startswith("c0_")]
        c1_dir_1 = emb_clean_1[[i for i, sid in enumerate(sids) if sid.startswith("c1_")][0]]
        c1_dir_2 = emb_clean_2[[i for i, sid in enumerate(sids) if sid.startswith("c1_")][0]]
        ml_emb_1[c0_indices] = l2_normalize_fp32(ml_emb_1[c0_indices] + c1_dir_1.unsqueeze(0))
        ml_emb_2[c0_indices] = l2_normalize_fp32(ml_emb_2[c0_indices] + c1_dir_2.unsqueeze(0))
        ml_gt = {sid: (["class_0", "class_1"] if sid.startswith("c0_") else gt[sid]) for sid in sids}
        ml_seeds = {sid: ml_gt[sid] for sid in seeds}
        cfg_ml = BloomConfig(
            tau_sim=0.35,
            tau_min=0.20,
            tau_margin=0.02,
            min_cluster_size=3,
            max_rounds=4,
            ensemble_mode="softmax",
            use_secondary_probe=False,
        )
        res_ml = BloomEngine(cfg_ml, label_mode=LabelMode.MULTI_LABEL).run(
            [ml_emb_1, ml_emb_2],
            sids,
            ml_seeds,
            auditor=OracleAuditor(ml_gt, sample_size=4, seed=7),
        )
        self.assertGreater(res_ml["coverage"], 0.60)

        # Noise rescue: backbone 1 is corrupted on unlabeled samples, backbones 2 & 3 rescue it.
        gen = torch.Generator().manual_seed(99)
        noisy_emb_1 = emb_clean_1.clone()
        for idx, sid in enumerate(sids):
            if sid not in seeds:
                noisy_emb_1[idx] = torch.randn(32, generator=gen)
        noisy_emb_1 = l2_normalize_fp32(noisy_emb_1)

        cfg_single_noisy = BloomConfig(
            tau_sim=0.65,
            tau_min=0.45,
            tau_margin=0.05,
            min_cluster_size=3,
            max_rounds=4,
            use_secondary_probe=False,
        )
        res_noisy = BloomEngine(cfg_single_noisy).run(
            noisy_emb_1, sids, seeds, auditor=OracleAuditor(gt, sample_size=4, seed=8)
        )
        cfg_rescue = BloomConfig(
            tau_sim=0.40,
            tau_min=0.25,
            tau_margin=0.02,
            min_cluster_size=3,
            max_rounds=4,
            ensemble_mode="softmax",
            use_secondary_probe=False,
        )
        res_rescue = BloomEngine(cfg_rescue).run(
            [noisy_emb_1, emb_clean_2, emb_clean_3],
            sids,
            seeds,
            auditor=OracleAuditor(gt, sample_size=4, seed=8),
        )
        acc_noisy = evaluate_predictions(res_noisy["assignments"], gt)["accuracy"]
        acc_rescue = evaluate_predictions(res_rescue["assignments"], gt)["accuracy"]
        self.assertGreater(acc_rescue, acc_noisy + 0.25)

    def test_cluster_soft_rollback_preserves_clean_clusters_and_anchors(self) -> None:
        # Two well-separated clusters: c0 (7 clean samples) and c1 (5 samples, 2 flagged).
        c0_vecs = [[0.98, 0.05 + 0.005 * i, 0.0, 0.0] for i in range(7)]
        c1_vecs = [[0.05 + 0.005 * i, 0.98, 0.0, 0.0] for i in range(5)]
        emb_1 = l2_normalize_fp32(
            torch.tensor(
                [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], *c0_vecs, *c1_vecs],
                dtype=torch.float32,
            )
        )
        emb_2 = l2_normalize_fp32(torch.cat([emb_1, emb_1], dim=-1))
        c0_sids = [f"u_c0_{i}" for i in range(7)]
        c1_sids = [f"u_c1_{i}" for i in range(5)]
        sids = ["s0", "s1", *c0_sids, *c1_sids]
        seeds = {"s0": ["c0"], "s1": ["c1"]}
        bank_1 = PrototypeBank(max_prototypes_per_class=3, anchor_seeds=True)
        bank_2 = PrototypeBank(max_prototypes_per_class=3, anchor_seeds=True)
        bank_1.init_anchors(emb_1, sids, seeds)
        bank_2.init_anchors(emb_2, sids, seeds)
        anchor_1_c0 = bank_1.anchor_prototypes["c0"].clone()
        anchor_2_c1 = bank_2.anchor_prototypes["c1"].clone()

        assignments = {
            sid: LabelAssignment(
                sid,
                list(seeds[sid]) if sid in seeds else [],
                "seed" if sid in seeds else "init",
                0,
                1.0 if sid in seeds else 0.0,
                "seed" if sid in seeds else "unknown",
            )
            for sid in sids
        }

        def _cb(batch: list[LabelAssignment], r_idx: int) -> tuple[list[LabelAssignment], float]:
            # Audit 10 samples; flag 2 in c1 cluster (error_rate = 0.20 > eps=0.15, <= 2*eps=0.30).
            reviewed = [
                LabelAssignment(sid, ["c0"], "interactive", r_idx, 1.0, "reviewed")
                for sid in c0_sids
            ] + [
                LabelAssignment("u_c1_0", ["c0"], "interactive", r_idx, 1.0, "reviewed"),
                LabelAssignment("u_c1_1", ["c0"], "interactive", r_idx, 1.0, "reviewed"),
                LabelAssignment("u_c1_2", ["c1"], "interactive", r_idx, 1.0, "reviewed"),
            ]
            return reviewed, 0.20

        cfg = BloomConfig(
            tau_sim=0.40,
            tau_min=0.25,
            tau_margin=0.05,
            eps=0.15,
            min_cluster_size=5,
            adaptive_cluster_size=False,
            rollback_mode="cluster_soft",
            ensemble_mode="softmax",
            use_secondary_probe=False,
            audit_min_samples=1,
        )
        step_res = BloomEngine(cfg).step_round(
            round_idx=1,
            embeddings=[emb_1, emb_2],
            sample_ids=sids,
            bank=[bank_1, bank_2],
            assignments=assignments,
            current_tau_sim=0.40,
            auditor=InteractiveCallbackAuditor(callback=_cb, sample_size=10),
        )
        self.assertFalse(step_res["rolled_back"])
        out_assign = step_res["assignments"]
        # Clean c0 cluster stays auto/reviewed; un-audited c1 samples are demoted to review_queue.
        self.assertIn(out_assign["u_c0_0"].status, ("auto", "reviewed"))
        self.assertEqual(out_assign["u_c1_0"].status, "reviewed")
        self.assertEqual(out_assign["u_c1_3"].status, "review_queue")
        self.assertEqual(out_assign["u_c1_4"].status, "review_queue")
        self.assertTrue(torch.allclose(bank_1.anchor_prototypes["c0"], anchor_1_c0))
        self.assertTrue(torch.allclose(bank_2.anchor_prototypes["c1"], anchor_2_c1))

    def test_adaptive_cluster_size_and_high_conf_bypass_many_classes(self) -> None:
        # Simulate C=30 classes with ~10 samples/class (Banking77-like regime).
        embs, sids, gt, seeds = _make_clustered_embeddings(
            num_classes=30, samples_per_class=10, dim=64, noise=0.03, seed=55
        )
        cfg = BloomConfig(
            tau_sim=0.72,
            tau_min=0.45,
            tau_margin=0.05,
            min_cluster_size=5,
            max_rounds=4,
            adaptive_cluster_size=True,
            high_conf_bypass=True,
            use_secondary_probe=False,
            audit_sample_size=6,
        )
        res = BloomEngine(cfg).run(
            embs, sids, seeds, auditor=OracleAuditor(gt, sample_size=6, seed=55)
        )
        self.assertGreater(res["coverage"], 0.60)

        # Direct test of high_conf_bypass rescuing a confident sample inside a mixed cluster.
        clusterer = BloomClusterer(min_cluster_size=5, rho=0.8, seed=42)
        c0 = l2_normalize_fp32(torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 6))
        cand_preds = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64)
        cand_confs = torch.tensor([0.96, 0.72, 0.72, 0.72, 0.72, 0.72], dtype=torch.float32)
        cand_margins = torch.tensor([0.30, 0.05, 0.05, 0.05, 0.05, 0.05], dtype=torch.float32)
        cand_agreements = torch.tensor([1.0, 0.5, 0.5, 0.5, 0.5, 0.5], dtype=torch.float32)
        bypass_res = clusterer.filter_candidates(
            c0,
            cand_preds,
            cand_confs,
            num_classes=2,
            high_conf_threshold=0.85,
            candidate_margins=cand_margins,
            candidate_agreements=cand_agreements,
            bypass_conf_threshold=0.90,
            bypass_margin_threshold=0.10,
            agreement_threshold=0.75,
            high_conf_bypass=True,
        )
        self.assertTrue(bool(bypass_res.accepted_mask[0].item()))
        self.assertEqual(int(bypass_res.accepted_mask.sum().item()), 1)

    def test_adaptive_probe_weight_and_evaluator_selective_metrics(self) -> None:
        embs, sids, gt, seeds = _make_clustered_embeddings(
            num_classes=3, samples_per_class=8, dim=16, noise=0.05, seed=77
        )
        # Provide 5 seeds per class so adaptive_probe_weight reaches probe_weight_max.
        rich_seeds = {
            f"c{c}_s{j}": [f"class_{c}"] for c in range(3) for j in range(5)
        }
        bank = PrototypeBank(anchor_seeds=True)
        bank.init_anchors(embs, sids, rich_seeds)
        assignments = {
            sid: LabelAssignment(
                sid,
                list(rich_seeds[sid]) if sid in rich_seeds else [],
                "seed" if sid in rich_seeds else "init",
                0,
                1.0 if sid in rich_seeds else 0.0,
                "seed" if sid in rich_seeds else "unknown",
            )
            for sid in sids
        }
        pool_idx = [i for i, sid in enumerate(sids) if sid not in rich_seeds]
        labeled_idx = [i for i, sid in enumerate(sids) if sid in rich_seeds]

        cfg_fixed = BloomConfig(
            use_secondary_probe=True,
            probe_weight=0.20,
            probe_weight_max=0.65,
            adaptive_probe_weight=False,
        )
        cfg_adaptive = BloomConfig(
            use_secondary_probe=True,
            probe_weight=0.20,
            probe_weight_max=0.65,
            adaptive_probe_weight=True,
        )
        scores_fixed = BloomEngine(cfg_fixed)._score_pool(
            bank, embs, pool_idx, labeled_idx, sids, assignments
        )
        scores_adaptive = BloomEngine(cfg_adaptive)._score_pool(
            bank, embs, pool_idx, labeled_idx, sids, assignments
        )
        self.assertGreater(float((scores_fixed - scores_adaptive).abs().max().item()), 1e-3)

        # Evaluator selective_risk & effective_auto_yield checks.
        eval_assigns = {
            "s0": LabelAssignment("s0", ["a"], "auto", 1, 0.9, "auto"),
            "s1": LabelAssignment("s1", ["b"], "auto", 1, 0.9, "auto"),  # wrong
            "s2": LabelAssignment("s2", ["b"], "seed", 0, 1.0, "seed"),
            "s3": LabelAssignment("s3", [], "init", 0, 0.0, "unknown"),
        }
        eval_gt = {"s0": ["a"], "s1": ["a"], "s2": ["b"], "s3": ["b"]}
        metrics = evaluate_predictions(eval_assigns, eval_gt)
        self.assertAlmostEqual(metrics["auto_accuracy"], 0.5, places=6)
        self.assertAlmostEqual(metrics["selective_risk"], 0.5, places=6)
        self.assertAlmostEqual(metrics["effective_auto_yield"], 0.25, places=6)

    def test_secondary_probe_export_import_and_subsampling(self) -> None:
        torch.manual_seed(11)
        # C=2 single-label (sklearn binary LogisticRegression).
        x2 = torch.cat(
            [
                l2_normalize_fp32(torch.randn(10, 8) + torch.tensor([2.0, 0.0, 0, 0, 0, 0, 0, 0])),
                l2_normalize_fp32(torch.randn(10, 8) + torch.tensor([-2.0, 0.0, 0, 0, 0, 0, 0, 0])),
            ],
            dim=0,
        )
        y2 = [["a"]] * 10 + [["b"]] * 10
        probe2 = SecondaryLinearProbe(label_mode=LabelMode.SINGLE_LABEL, seed=42)
        self.assertTrue(probe2.fit(x2, y2, ["a", "b"]))
        params2 = probe2.export_linear_params()
        self.assertIsNotNone(params2)
        w2, b2 = params2
        self.assertEqual(tuple(w2.shape), (2, 8))
        self.assertEqual(tuple(b2.shape), (2,))
        self.assertEqual(w2.dtype, torch.float32)
        rebuilt2 = SecondaryLinearProbe.from_linear_params(w2, b2, ["a", "b"], LabelMode.SINGLE_LABEL)
        self.assertTrue(torch.allclose(probe2.predict_proba(x2), rebuilt2.predict_proba(x2), atol=1e-4))

        # C=3 single-label.
        x3, _, _, _ = _make_clustered_embeddings(num_classes=3, samples_per_class=6, dim=12, seed=13)
        y3 = [[f"class_{c}"] for c in range(3) for _ in range(6)]
        probe3 = SecondaryLinearProbe(label_mode=LabelMode.SINGLE_LABEL, seed=42)
        self.assertTrue(probe3.fit(x3, y3, ["class_0", "class_1", "class_2"]))
        w3, b3 = probe3.export_linear_params()  # type: ignore[misc]
        self.assertEqual(tuple(w3.shape), (3, 12))
        rebuilt3 = SecondaryLinearProbe.from_linear_params(
            w3, b3, ["class_0", "class_1", "class_2"], LabelMode.SINGLE_LABEL
        )
        self.assertTrue(torch.allclose(probe3.predict_proba(x3), rebuilt3.predict_proba(x3), atol=1e-4))

        # Multi-label export/import.
        ym = [["a"], ["b"], ["a", "b"], ["c"], ["a", "c"], ["b", "c"]] * 3
        xm = l2_normalize_fp32(torch.randn(len(ym), 10))
        probem = SecondaryLinearProbe(label_mode=LabelMode.MULTI_LABEL, seed=42)
        self.assertTrue(probem.fit(xm, ym, ["a", "b", "c"]))
        wm, bm = probem.export_linear_params()  # type: ignore[misc]
        rebuiltm = SecondaryLinearProbe.from_linear_params(wm, bm, ["a", "b", "c"], LabelMode.MULTI_LABEL)
        self.assertTrue(torch.allclose(probem.predict_proba(xm), rebuiltm.predict_proba(xm), atol=1e-4))

        # Stratified subsampling preserves priority samples (weight >= 0.9) and fits cleanly.
        x_sub = l2_normalize_fp32(torch.randn(30, 8))
        y_sub = [[f"c{i % 3}"] for i in range(30)]
        w_sub = [1.0 if i < 6 else 0.5 for i in range(30)]
        probe_sub = SecondaryLinearProbe(
            label_mode=LabelMode.SINGLE_LABEL, seed=42, max_train_samples=12
        )
        self.assertTrue(probe_sub.fit(x_sub, y_sub, ["c0", "c1", "c2"], sample_weights=w_sub))
        self.assertEqual(probe_sub.predict_proba(x_sub[:4]).shape, (4, 3))

    def test_probe_caching_and_final_probes_returned(self) -> None:
        embs, sids, gt, seeds = _make_clustered_embeddings(
            num_classes=3, samples_per_class=8, dim=12, noise=0.05, seed=21
        )
        cfg = BloomConfig(
            tau_sim=0.72,
            tau_min=0.55,
            max_rounds=3,
            min_cluster_size=3,
            use_secondary_probe=True,
            probe_weight=0.3,
        )
        engine = BloomEngine(cfg)
        bank = PrototypeBank(anchor_seeds=True)
        bank.init_anchors(embs, sids, seeds)
        assignments = {
            sid: LabelAssignment(
                sid,
                list(seeds[sid]) if sid in seeds else [],
                "seed" if sid in seeds else "init",
                0,
                1.0 if sid in seeds else 0.0,
                "seed" if sid in seeds else "unknown",
            )
            for sid in sids
        }
        labeled_idx = [i for i, sid in enumerate(sids) if sid in seeds]
        cache: dict[Any, SecondaryLinearProbe | None] = {}
        p1, w1 = engine._fit_or_get_probe(
            bank, embs, labeled_idx, sids, assignments, probe_cache=cache, backbone_idx=0
        )
        p2, w2 = engine._fit_or_get_probe(
            bank, embs, labeled_idx, sids, assignments, probe_cache=cache, backbone_idx=0
        )
        self.assertIsNotNone(p1)
        self.assertIs(p1, p2)
        self.assertAlmostEqual(w1, w2, places=6)

        auditor = OracleAuditor(gt, sample_size=4, seed=21)
        res = engine.run(embs, sids, seeds, auditor=auditor)
        self.assertIn("final_probes", res)
        self.assertIn("final_probe_weights", res)
        self.assertEqual(len(res["final_probes"]), 1)
        self.assertIsNotNone(res["final_probes"][0])
        self.assertGreater(res["final_probe_weights"][0], 0.0)

    def test_k1_cold_start_anti_collapse_and_recovery(self) -> None:
        embs, sids, gt, seeds = _make_clustered_embeddings(
            num_classes=2, samples_per_class=10, dim=12, noise=0.06, seed=33
        )
        # Start with tau_sim high enough that round 1 has 0 candidates and steps down,
        # then verify recovery & on_round_end callback work cleanly.
        cfg = BloomConfig(
            tau_sim=0.90,
            tau_min=0.60,
            tau_step_down=0.05,
            tau_margin=0.05,
            max_rounds=2,
            min_cluster_size=3,
            use_secondary_probe=True,
            cold_start_soft_rollback_max_err=0.60,
        )
        seen_rounds: list[int] = []
        auditor = OracleAuditor(gt, sample_size=4, seed=33)
        res = BloomEngine(cfg).run(
            embs,
            sids,
            seeds,
            auditor=auditor,
            on_round_end=lambda step_res: seen_rounds.append(step_res["summary"].round_idx),
        )
        self.assertEqual(seen_rounds, [1, 2])
        auto_count = sum(1 for item in res["assignments"].values() if item.status == "auto")
        self.assertGreater(auto_count, 0)
        self.assertIn("infer_tau_sim", res)
        self.assertLessEqual(res["infer_tau_sim"], cfg.tau_sim)

    def test_k1_rollback_collapse_triggers_recovery_and_strict_zero_cand_skips_recovery(self) -> None:
        embs, sids, gt, seeds = _make_clustered_embeddings(
            num_classes=2, samples_per_class=10, dim=12, noise=0.06, seed=33
        )
        # (a) Rollback-collapsed k=1 run (0 < audit_error_rate < 1.0) triggers recovery pass.
        non_seeds = [sid for sid in sids if sid not in seeds]
        # Flip 3 non-seeds in each class so both clusters fail audit (0 < err < 1.0) while leaving clean pool items.
        partial_bad_gt = dict(gt)
        c0_non_seeds = [sid for sid in non_seeds if sid.startswith("c0_")]
        c1_non_seeds = [sid for sid in non_seeds if sid.startswith("c1_")]
        for sid in c0_non_seeds[:3] + c1_non_seeds[:3]:
            partial_bad_gt[sid] = ["class_1"] if gt[sid][0] == "class_0" else ["class_0"]

        cfg_collapse = BloomConfig(
            tau_sim=0.75,
            tau_min=0.55,
            tau_step_up=0.05,
            tau_step_down=0.05,
            tau_margin=0.05,
            eps=0.10,
            max_rounds=1,
            max_consecutive_rollbacks=1,
            min_cluster_size=3,
            use_secondary_probe=False,
            audit_sample_size=6,
            cold_start_soft_rollback_max_err=0.25,
        )
        auditor_collapse = OracleAuditor(partial_bad_gt, sample_size=6, seed=33)
        res_collapse = BloomEngine(cfg_collapse).run(embs, sids, seeds, auditor=auditor_collapse)

        self.assertEqual(len(res_collapse["rounds"]), 2)
        self.assertTrue(res_collapse["rounds"][0].rolled_back)
        self.assertFalse(res_collapse["rounds"][1].rolled_back)
        self.assertGreater(res_collapse["rounds"][1].accepted_count, 0)
        self.assertAlmostEqual(res_collapse["rounds"][1].tau_sim_used, cfg_collapse.tau_sim, places=5)
        self.assertGreater(
            sum(1 for item in res_collapse["assignments"].values() if item.status == "auto"),
            0,
        )

        # (b) Strict non-rollback 0-candidate run with max_rounds=1 must NOT trigger recovery.
        cfg_strict = BloomConfig(
            tau_sim=0.9999,
            tau_min=0.55,
            tau_max=1.0,
            tau_margin=0.9,
            max_rounds=1,
            min_cluster_size=2,
            use_secondary_probe=False,
        )
        res_strict = BloomEngine(cfg_strict).run(
            embs, sids, seeds, auditor=OracleAuditor(gt, sample_size=4, seed=33)
        )
        self.assertEqual(len(res_strict["rounds"]), 1)
        self.assertEqual(res_strict["rounds"][0].accepted_count, 0)
        self.assertFalse(res_strict["rounds"][0].rolled_back)
        self.assertEqual(
            sum(1 for item in res_strict["assignments"].values() if item.status == "auto"),
            0,
        )

    def test_adaptive_audit_budget_and_max_total_queries(self) -> None:
        embs, sids, gt, seeds = _make_clustered_embeddings(
            num_classes=2, samples_per_class=12, dim=12, noise=0.05, seed=44
        )
        cfg = BloomConfig(
            tau_sim=0.72,
            tau_min=0.55,
            max_rounds=4,
            min_cluster_size=3,
            adaptive_audit_budget=True,
            audit_max_total_queries=3,
            audit_sample_size=12,
        )
        auditor = OracleAuditor(gt, sample_size=12, seed=44)
        res = BloomEngine(cfg).run(embs, sids, seeds, auditor=auditor)
        self.assertLessEqual(res["human_cost"], 3)
        self.assertEqual(auditor.sample_size, 12)

    def test_infer_tau_sim_and_zero_shot_warm_start(self) -> None:
        embs, sids, gt, seeds = _make_clustered_embeddings(
            num_classes=3, samples_per_class=8, dim=12, noise=0.05, seed=55
        )
        classes = ["class_0", "class_1", "class_2"]
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        zs_scores = torch.full((len(sids), 3), 0.1, dtype=torch.float32)
        for i, sid in enumerate(sids):
            zs_scores[i, cls_to_idx[gt[sid][0]]] = 0.95

        cfg = BloomConfig(
            tau_sim=0.75,
            tau_min=0.55,
            max_rounds=3,
            min_cluster_size=3,
            zero_shot_prior_weight=0.35,
        )
        auditor = OracleAuditor(gt, sample_size=4, seed=55)
        res = BloomEngine(cfg).run(embs, sids, seeds, auditor=auditor, zero_shot_scores=zs_scores)
        self.assertGreater(res["coverage"], 0.8)
        self.assertAlmostEqual(res["infer_tau_sim"], 0.75, places=5)

        # Verify zero-shot warm-start decays to zero once min_clean_per_class >= 5.
        engine_zs = BloomEngine(cfg)
        base_scores = torch.full((4, 3), 0.4, dtype=torch.float32)
        zs_four = torch.tensor([[0.9, 0.05, 0.05]] * 4, dtype=torch.float32)
        assigns_k1 = {f"s{i}": LabelAssignment(f"s{i}", [classes[i % 3]], "seed", 0, 1.0, "seed") for i in range(3)}
        boosted = engine_zs._apply_zero_shot_prior(base_scores, zs_four, [0, 1, 2, 3], assigns_k1, classes)
        self.assertGreater(float(boosted[0, 0].item()), 0.4)
        assigns_k5 = {
            f"s{c}_{j}": LabelAssignment(f"s{c}_{j}", [classes[c]], "seed", 0, 1.0, "seed")
            for c in range(3)
            for j in range(5)
        }
        no_boost = engine_zs._apply_zero_shot_prior(base_scores, zs_four, [0, 1, 2, 3], assigns_k5, classes)
        self.assertTrue(torch.allclose(no_boost, base_scores))

    def test_apply_zero_shot_prior_fp32_alignment_single_and_multilabel(self) -> None:
        cfg = BloomConfig(tau_sim=0.75, tau_min=0.55, max_rounds=2, min_cluster_size=2, zero_shot_prior_weight=0.35)
        classes = ["a", "b", "c"]
        assigns_k1 = {
            "s0": LabelAssignment("s0", ["a"], "seed", 0, 1.0, "seed"),
            "s1": LabelAssignment("s1", ["b"], "seed", 0, 1.0, "seed"),
            "s2": LabelAssignment("s2", ["c"], "seed", 0, 1.0, "seed"),
        }

        # Single-label with reordered subset zero_shot_classes (missing "b") and fp16 scores.
        engine_sl = BloomEngine(cfg, label_mode=LabelMode.SINGLE_LABEL)
        scores_fp16 = torch.full((2, 3), 0.4, dtype=torch.float16)
        zs_logits_sub = torch.tensor([[3.0, -1.0], [-1.0, 3.0]], dtype=torch.float32)
        out_sl = engine_sl._apply_zero_shot_prior(
            scores_fp16,
            zs_logits_sub,
            [0, 1],
            assigns_k1,
            classes,
            zero_shot_classes=["c", "a"],
        )
        self.assertEqual(out_sl.dtype, torch.float32)
        # "b" (col 1) is absent from zero_shot_classes -> neutral fallback keeps ~0.4.
        self.assertAlmostEqual(float(out_sl[0, 1].item()), 0.4, places=3)
        self.assertAlmostEqual(float(out_sl[1, 1].item()), 0.4, places=3)
        # Row 0 favors "c" (col 2); row 1 favors "a" (col 0).
        self.assertGreater(float(out_sl[0, 2].item()), float(out_sl[0, 0].item()))
        self.assertGreater(float(out_sl[1, 0].item()), float(out_sl[1, 2].item()))

        # Multi-label with permuted zero_shot_classes uses FP32 sigmoid(logits / 0.10).
        engine_ml = BloomEngine(cfg, label_mode=LabelMode.MULTI_LABEL)
        scores_ml = torch.full((1, 3), 0.5, dtype=torch.float32)
        zs_logits_ml = torch.tensor([[2.0, -2.0, 0.0]], dtype=torch.float32)
        out_ml = engine_ml._apply_zero_shot_prior(
            scores_ml,
            zs_logits_ml,
            [0],
            assigns_k1,
            classes,
            zero_shot_classes=["b", "c", "a"],
        )
        self.assertEqual(out_ml.dtype, torch.float32)
        expected_b = 0.65 * 0.5 + 0.35 * float(torch.sigmoid(torch.tensor(2.0 / 0.10)).item())
        expected_c = 0.65 * 0.5 + 0.35 * float(torch.sigmoid(torch.tensor(-2.0 / 0.10)).item())
        expected_a = 0.65 * 0.5 + 0.35 * float(torch.sigmoid(torch.tensor(0.0 / 0.10)).item())
        self.assertAlmostEqual(float(out_ml[0, 1].item()), expected_b, places=5)
        self.assertAlmostEqual(float(out_ml[0, 2].item()), expected_c, places=5)
        self.assertAlmostEqual(float(out_ml[0, 0].item()), expected_a, places=5)

        # End-to-end BloomEngine.run accepts zero_shot_classes whose length differs from classes.
        embs, sids, gt, seeds = _make_clustered_embeddings(num_classes=3, samples_per_class=6, dim=12)
        zs_all = torch.zeros((len(sids), 2), dtype=torch.float32)
        for i, sid in enumerate(sids):
            if gt[sid][0] == "class_0":
                zs_all[i, 1] = 2.0
            elif gt[sid][0] == "class_2":
                zs_all[i, 0] = 2.0
        res = BloomEngine(cfg, label_mode=LabelMode.SINGLE_LABEL).run(
            embs,
            sids,
            seeds,
            auditor=OracleAuditor(gt, sample_size=2, seed=11),
            zero_shot_scores=zs_all,
            zero_shot_classes=["class_2", "class_0"],
        )
        self.assertIn("assignments", res)

    def test_multilabel_jaccard_auditor_and_median_probe_weight_prevent_collapse(self) -> None:
        dim = 12
        classes = ["c0", "c1", "c2", "c3"]
        embs_list: list[torch.Tensor] = []
        sids: list[str] = []
        gt: dict[str, list[str]] = {}
        seeds: dict[str, list[str]] = {}

        # c0, c1, c2 have 5 seeds each; c3 is rare with 1 seed so min=1 while median=5.
        for cls_idx, cls_name in enumerate(classes):
            n_seeds = 1 if cls_name == "c3" else 5
            base = torch.zeros(dim, dtype=torch.float32)
            base[cls_idx] = 1.0
            for i in range(n_seeds):
                embs_list.append(l2_normalize_fp32((base + 0.02 * torch.randn(dim)).unsqueeze(0)).squeeze(0))
                sid = f"seed_{cls_name}_{i}"
                sids.append(sid)
                gt[sid] = [cls_name]
                seeds[sid] = [cls_name]

        # Add unlabeled multi-label samples combining c0 and c1.
        c01 = torch.zeros(dim, dtype=torch.float32)
        c01[0] = 1.0
        c01[1] = 1.0
        c01 = l2_normalize_fp32(c01.unsqueeze(0)).squeeze(0)
        for i in range(8):
            embs_list.append(c01)
            sid = f"unlab_{i}"
            sids.append(sid)
            gt[sid] = ["c0", "c1"]

        embs = torch.stack(embs_list, dim=0)
        cfg = BloomConfig(
            tau_sim=0.50,
            tau_min=0.35,
            max_rounds=3,
            min_cluster_size=3,
            use_secondary_probe=True,
            probe_weight=0.20,
            probe_weight_max=0.60,
            multilabel_probe_weight_max=0.80,
            multilabel_rho=0.50,
            multilabel_audit_metric="jaccard",
        )
        engine = BloomEngine(cfg, label_mode=LabelMode.MULTI_LABEL)
        bank = PrototypeBank(anchor_seeds=True)
        bank.init_anchors(embs, sids, seeds)
        assigns = {
            sid: LabelAssignment(
                sid,
                list(seeds[sid]) if sid in seeds else [],
                "seed" if sid in seeds else "init",
                0,
                1.0 if sid in seeds else 0.0,
                "seed" if sid in seeds else "unknown",
            )
            for sid in sids
        }
        labeled_idx = [i for i, sid in enumerate(sids) if sid in seeds]
        _, weight = engine._fit_or_get_probe(bank, embs, labeled_idx, sids, assigns)
        self.assertGreater(weight, 0.60)
        self.assertAlmostEqual(weight, 0.80, places=5)

        auditor = OracleAuditor(
            gt,
            sample_size=4,
            seed=7,
            label_mode=LabelMode.MULTI_LABEL,
            multilabel_error_metric="jaccard",
        )
        res = engine.run(embs, sids, seeds, auditor=auditor)
        self.assertGreater(res["coverage"], len(seeds) / len(sids))

    def test_zero_shot_reliability_suppresses_weak_and_boosts_strong_many_class(self) -> None:
        cfg = BloomConfig(
            tau_sim=0.50,
            tau_min=0.15,
            zero_shot_prior_weight=0.35,
            adaptive_zero_shot_prior=True,
        )
        classes = [f"cls_{i}" for i in range(30)]
        sids = [f"s_{i}" for i in range(30)]
        assigns = {
            sid: LabelAssignment(sid, [classes[i]], "seed", 0, 1.0, "seed")
            for i, sid in enumerate(sids)
        }
        engine_sl = BloomEngine(cfg, label_mode=LabelMode.SINGLE_LABEL)

        # Weak zero-shot (only 3/30 = 10% correct on seeds) -> squared suppression.
        zs_weak = torch.zeros((30, 30), dtype=torch.float32)
        for i in range(30):
            target = i if i < 3 else (i + 1) % 30
            zs_weak[i, target] = 2.0
        rel_weak = engine_sl._estimate_zero_shot_reliability(zs_weak, sids, assigns, classes)
        self.assertLess(rel_weak, 0.05)

        # Strong zero-shot on C=30 (27/30 = 90% correct) -> boosted > 1.0 up to 1.5.
        zs_strong = torch.zeros((30, 30), dtype=torch.float32)
        for i in range(30):
            target = i if i < 27 else (i + 1) % 30
            zs_strong[i, target] = 2.0
        rel_strong = engine_sl._estimate_zero_shot_reliability(zs_strong, sids, assigns, classes)
        self.assertGreater(rel_strong, 1.0)
        self.assertLessEqual(rel_strong, 1.5)

        # Zero reliability leaves scores untouched; strong C=30 keeps top-1 above tau_min=0.15.
        base_scores = torch.full((2, 30), 1.0 / 30.0, dtype=torch.float32)
        untouched = engine_sl._apply_zero_shot_prior(
            base_scores, zs_weak, [0, 1], assigns, classes, zero_shot_reliability=0.0
        )
        self.assertTrue(torch.allclose(untouched, base_scores))
        boosted = engine_sl._apply_zero_shot_prior(
            base_scores, zs_strong, [0, 1], assigns, classes, zero_shot_reliability=rel_strong
        )
        self.assertGreater(float(boosted[0].max().item()), 0.15)

        # Multi-label noisy zero-shot (< 0.25 Jaccard) returns 0.0.
        engine_ml = BloomEngine(cfg, label_mode=LabelMode.MULTI_LABEL)
        ml_classes = ["a", "b", "c", "d"]
        ml_sids = ["m0", "m1"]
        ml_assigns = {
            "m0": LabelAssignment("m0", ["a", "b"], "seed", 0, 1.0, "seed"),
            "m1": LabelAssignment("m1", ["c", "d"], "seed", 0, 1.0, "seed"),
        }
        zs_ml_bad = torch.tensor([[0.0, 0.0, 2.0, 2.0], [2.0, 2.0, 0.0, 0.0]], dtype=torch.float32)
        self.assertEqual(
            engine_ml._estimate_zero_shot_reliability(zs_ml_bad, ml_sids, ml_assigns, ml_classes),
            0.0,
        )

    def test_early_stop_low_yield_convergence_and_tail_noise_guard(self) -> None:
        embs, sids, gt, seeds = _make_clustered_embeddings(
            num_classes=2, samples_per_class=10, dim=8, noise=0.02, seed=31
        )
        cfg = BloomConfig(
            tau_sim=0.70,
            tau_min=0.30,
            tau_step_down=0.05,
            delta=0.20,
            max_low_yield_rounds=2,
            min_cluster_size=2,
            use_secondary_probe=False,
            audit_min_samples=2,
        )
        engine = BloomEngine(cfg)
        bank = PrototypeBank(anchor_seeds=True)
        bank.init_anchors(embs, sids, seeds)
        # Mark 13 samples as already auto-labeled (coverage = 17/20 = 0.85 >= 0.50),
        # leaving 2 high-sim unknown samples + 1 orthogonal low-sim unknown sample so remaining_pool stays True.
        assigns: dict[str, LabelAssignment] = {}
        unknown_budget = {"class_0": 1, "class_1": 1}
        orth_sid: str | None = None
        for idx_s, sid in enumerate(sids):
            cls_name = gt[sid][0]
            if sid in seeds:
                assigns[sid] = LabelAssignment(sid, [cls_name], "seed", 0, 1.0, "seed")
            elif unknown_budget[cls_name] > 0:
                unknown_budget[cls_name] -= 1
                assigns[sid] = LabelAssignment(sid, [], "init", 0, 0.0, "unknown")
            elif orth_sid is None:
                orth_sid = sid
                embs[idx_s] = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                assigns[sid] = LabelAssignment(sid, [], "init", 0, 0.0, "unknown")
            else:
                assigns[sid] = LabelAssignment(sid, [cls_name], "auto", 1, 0.9, "auto")

        auditor = OracleAuditor(gt, sample_size=4, seed=31)
        res_low = engine.step_round(
            round_idx=2,
            embeddings=embs,
            sample_ids=sids,
            bank=bank,
            assignments=assigns,
            current_tau_sim=0.70,
            auditor=auditor,
            total_auto_accepted=12,
            consecutive_low_yield_rounds=1,
        )
        self.assertTrue(res_low["should_stop"])
        self.assertEqual(res_low["stop_reason"], "low_yield_convergence")
        self.assertEqual(res_low["consecutive_low_yield_rounds"], 2)

        # Tail noise guard: coverage >= 0.85, last_audit_error_rate > eps, proposed < audit_min.
        assigns_tail = {
            sid: (
                LabelAssignment(sid, gt[sid], "seed", 0, 1.0, "seed")
                if sid in seeds
                else (
                    LabelAssignment(sid, [], "init", 0, 0.0, "unknown")
                    if sid == sids[-1]
                    else LabelAssignment(sid, gt[sid], "auto", 1, 0.9, "auto")
                )
            )
            for sid in sids
        }
        queries_before = auditor.total_human_queries
        res_tail = engine.step_round(
            round_idx=3,
            embeddings=embs,
            sample_ids=sids,
            bank=bank,
            assignments=assigns_tail,
            current_tau_sim=0.50,
            auditor=auditor,
            total_auto_accepted=15,
            last_audit_error_rate=cfg.eps + 0.10,
        )
        self.assertTrue(res_tail["should_stop"])
        self.assertEqual(res_tail["stop_reason"], "tail_noise_guard")
        self.assertEqual(auditor.total_human_queries, queries_before)

    def test_probe_cadence_cache_skips_small_growth_and_refits_on_reviewed(self) -> None:
        embs, sids, gt, seeds = _make_clustered_embeddings(
            num_classes=3, samples_per_class=6, dim=10, noise=0.05, seed=41
        )
        cfg = BloomConfig(
            use_secondary_probe=True,
            probe_weight=0.30,
            probe_refit_min_growth=0.20,
        )
        engine = BloomEngine(cfg)
        bank = PrototypeBank(anchor_seeds=True)
        bank.init_anchors(embs, sids, seeds)
        assigns = {
            sid: LabelAssignment(
                sid,
                list(seeds[sid]) if sid in seeds else [],
                "seed" if sid in seeds else "init",
                0,
                1.0 if sid in seeds else 0.0,
                "seed" if sid in seeds else "unknown",
            )
            for sid in sids
        }
        # Start with 10 labeled samples (6 seeds + 4 auto).
        unlabeled = [i for i, sid in enumerate(sids) if sid not in seeds]
        for idx in unlabeled[:4]:
            sid = sids[idx]
            assigns[sid] = LabelAssignment(sid, gt[sid], "auto", 1, 0.9, "auto")
        labeled_10 = [i for i, sid in enumerate(sids) if assigns[sid].status in ("seed", "auto", "reviewed")]

        cache: dict[object, object] = {}
        fit_calls = 0
        orig_fit = SecondaryLinearProbe.fit

        def _spy_fit(self_probe: SecondaryLinearProbe, *args: object, **kwargs: object) -> bool:
            nonlocal fit_calls
            fit_calls += 1
            return orig_fit(self_probe, *args, **kwargs)  # type: ignore[arg-type]

        with patch.object(SecondaryLinearProbe, "fit", _spy_fit):
            p1, _ = engine._fit_or_get_probe(bank, embs, labeled_10, sids, assigns, probe_cache=cache)
            self.assertEqual(fit_calls, 1)

            # Add 1 auto sample (11 total: growth 1 < ceil(10 * 0.20) = 2) -> cache hit via cadence.
            sid_auto = sids[unlabeled[4]]
            assigns[sid_auto] = LabelAssignment(sid_auto, gt[sid_auto], "auto", 2, 0.9, "auto")
            labeled_11 = [
                i for i, sid in enumerate(sids) if assigns[sid].status in ("seed", "auto", "reviewed")
            ]
            p2, _ = engine._fit_or_get_probe(bank, embs, labeled_11, sids, assigns, probe_cache=cache)
            self.assertIs(p2, p1)
            self.assertEqual(fit_calls, 1)

            # Add 1 reviewed sample -> clean count changed -> immediate refit.
            sid_rev = sids[unlabeled[5]]
            assigns[sid_rev] = LabelAssignment(sid_rev, gt[sid_rev], "oracle_review", 2, 1.0, "reviewed")
            labeled_12 = [
                i for i, sid in enumerate(sids) if assigns[sid].status in ("seed", "auto", "reviewed")
            ]
            p3, _ = engine._fit_or_get_probe(bank, embs, labeled_12, sids, assigns, probe_cache=cache)
            self.assertIsNotNone(p3)
            self.assertIsNot(p3, p1)
            self.assertEqual(fit_calls, 2)

    def test_clusterer_uses_minibatch_kmeans_for_many_clusters(self) -> None:
        from sklearn.cluster import MiniBatchKMeans as RealMiniBatchKMeans

        mb_kwargs_seen: list[dict[str, object]] = []

        def _spy_minibatch(*args: object, **kwargs: object) -> RealMiniBatchKMeans:
            mb_kwargs_seen.append(dict(kwargs))
            return RealMiniBatchKMeans(*args, **kwargs)  # type: ignore[arg-type]

        # n_cand=120 <= 500, num_classes=12 -> n_clusters = 24 > 20 triggers MiniBatchKMeans.
        emb = l2_normalize_fp32(torch.randn(120, 8))
        clusterer = BloomClusterer(min_cluster_size=2, backend="kmeans", seed=19)
        with patch("sklearn.cluster.MiniBatchKMeans", side_effect=_spy_minibatch):
            cids = clusterer._cluster_embeddings(emb, num_classes=12)

        self.assertEqual(len(mb_kwargs_seen), 1)
        self.assertEqual(mb_kwargs_seen[0]["n_clusters"], 24)
        self.assertEqual(cids.shape, (120,))

    def test_tail_early_stop_after_hard_rollback_and_zero_candidates(self) -> None:
        embs, sids, gt, seeds = _make_clustered_embeddings(
            num_classes=2, samples_per_class=10, dim=8, noise=0.02, seed=51
        )
        cfg = BloomConfig(
            tau_sim=0.70,
            tau_min=0.30,
            tau_step_down=0.05,
            delta=0.10,
            max_low_yield_rounds=2,
            max_consecutive_rollbacks=3,
            min_cluster_size=2,
            use_secondary_probe=False,
            rollback_mode="round",
        )
        engine = BloomEngine(cfg)
        bank = PrototypeBank(anchor_seeds=True)
        bank.init_anchors(embs, sids, seeds)

        # Case 1: len(cand_local) == 0 at tail (coverage = 16/20 = 0.80 >= 0.50).
        assigns_zero: dict[str, LabelAssignment] = {}
        unknown_left = 4
        for idx_s, sid in enumerate(sids):
            if sid in seeds:
                assigns_zero[sid] = LabelAssignment(sid, gt[sid], "seed", 0, 1.0, "seed")
            elif unknown_left > 0:
                unknown_left -= 1
                embs[idx_s] = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                assigns_zero[sid] = LabelAssignment(sid, [], "init", 0, 0.0, "unknown")
            else:
                assigns_zero[sid] = LabelAssignment(sid, gt[sid], "auto", 1, 0.9, "auto")

        auditor = OracleAuditor(gt, sample_size=4, seed=51)
        res_zero = engine.step_round(
            round_idx=2,
            embeddings=embs,
            sample_ids=sids,
            bank=bank,
            assignments=assigns_zero,
            current_tau_sim=0.70,
            auditor=auditor,
            total_auto_accepted=14,
            consecutive_low_yield_rounds=1,
        )
        self.assertEqual(res_zero["new_accepted"], 0)
        self.assertEqual(res_zero["consecutive_low_yield_rounds"], 2)
        self.assertTrue(res_zero["should_stop"])
        self.assertEqual(res_zero["stop_reason"], "low_yield_convergence")

        # Case 2: hard-rollback at tail (coverage = 16/20 = 0.80 >= 0.50).
        embs_rb, sids_rb, gt_rb, seeds_rb = _make_clustered_embeddings(
            num_classes=2, samples_per_class=10, dim=8, noise=0.02, seed=52
        )
        bank_rb = PrototypeBank(anchor_seeds=True)
        bank_rb.init_anchors(embs_rb, sids_rb, seeds_rb)
        assigns_rb: dict[str, LabelAssignment] = {}
        bad_gt = dict(gt_rb)
        unknown_rb = 4
        for sid in sids_rb:
            if sid in seeds_rb:
                assigns_rb[sid] = LabelAssignment(sid, gt_rb[sid], "seed", 0, 1.0, "seed")
            elif unknown_rb > 0:
                unknown_rb -= 1
                assigns_rb[sid] = LabelAssignment(sid, [], "init", 0, 0.0, "unknown")
                other_cls = "class_1" if gt_rb[sid][0] == "class_0" else "class_0"
                bad_gt[sid] = [other_cls]
            else:
                assigns_rb[sid] = LabelAssignment(sid, gt_rb[sid], "auto", 1, 0.9, "auto")

        auditor_rb = OracleAuditor(bad_gt, sample_size=4, seed=52)
        res_rb = engine.step_round(
            round_idx=2,
            embeddings=embs_rb,
            sample_ids=sids_rb,
            bank=bank_rb,
            assignments=assigns_rb,
            current_tau_sim=0.70,
            auditor=auditor_rb,
            total_auto_accepted=14,
            consecutive_rollbacks=0,
            consecutive_low_yield_rounds=1,
        )
        self.assertTrue(res_rb["rolled_back"])
        self.assertEqual(res_rb["consecutive_low_yield_rounds"], 1)
        self.assertFalse(res_rb["should_stop"])
        self.assertIsNone(res_rb["stop_reason"])

    def test_probe_cadence_cache_skips_small_clean_growth_on_large_pool(self) -> None:
        embs, sids, gt, seeds = _make_clustered_embeddings(
            num_classes=3, samples_per_class=20, dim=10, noise=0.05, seed=53
        )
        cfg = BloomConfig(
            use_secondary_probe=True,
            probe_weight=0.30,
            probe_refit_min_growth=0.20,
        )
        engine = BloomEngine(cfg)
        bank = PrototypeBank(anchor_seeds=True)
        bank.init_anchors(embs, sids, seeds)
        assigns = {
            sid: LabelAssignment(
                sid,
                list(seeds[sid]) if sid in seeds else [],
                "seed" if sid in seeds else "init",
                0,
                1.0 if sid in seeds else 0.0,
                "seed" if sid in seeds else "unknown",
            )
            for sid in sids
        }
        unlabeled = [i for i, sid in enumerate(sids) if sid not in seeds]
        # Mark 24 samples as reviewed so n_clean = 6 seeds + 24 reviewed = 30.
        for idx in unlabeled[:24]:
            sid = sids[idx]
            assigns[sid] = LabelAssignment(sid, gt[sid], "oracle_review", 1, 1.0, "reviewed")
        labeled_30 = [
            i for i, sid in enumerate(sids) if assigns[sid].status in ("seed", "auto", "reviewed")
        ]

        cache: dict[object, object] = {}
        fit_calls = 0
        orig_fit = SecondaryLinearProbe.fit

        def _spy_fit(self_probe: SecondaryLinearProbe, *args: object, **kwargs: object) -> bool:
            nonlocal fit_calls
            fit_calls += 1
            return orig_fit(self_probe, *args, **kwargs)  # type: ignore[arg-type]

        with patch.object(SecondaryLinearProbe, "fit", _spy_fit):
            p1, _ = engine._fit_or_get_probe(bank, embs, labeled_30, sids, assigns, probe_cache=cache)
            self.assertEqual(fit_calls, 1)

            # Add 2 reviewed samples -> abs(32 - 30) = 2 < floor(30 * 0.20) = 6 -> cache hit.
            for idx in unlabeled[24:26]:
                sid = sids[idx]
                assigns[sid] = LabelAssignment(sid, gt[sid], "oracle_review", 2, 1.0, "reviewed")
            labeled_32 = [
                i for i, sid in enumerate(sids) if assigns[sid].status in ("seed", "auto", "reviewed")
            ]
            p2, _ = engine._fit_or_get_probe(bank, embs, labeled_32, sids, assigns, probe_cache=cache)
            self.assertIs(p2, p1)
            self.assertEqual(fit_calls, 1)

            # Add 4 more reviewed samples -> abs(36 - 30) = 6 >= 6 -> refits.
            for idx in unlabeled[26:30]:
                sid = sids[idx]
                assigns[sid] = LabelAssignment(sid, gt[sid], "oracle_review", 3, 1.0, "reviewed")
            labeled_36 = [
                i for i, sid in enumerate(sids) if assigns[sid].status in ("seed", "auto", "reviewed")
            ]
            p3, _ = engine._fit_or_get_probe(bank, embs, labeled_36, sids, assigns, probe_cache=cache)
            self.assertIsNotNone(p3)
            self.assertIsNot(p3, p1)
            self.assertEqual(fit_calls, 2)

    def test_filter_candidates_multilabel_sparse_dominant_label_fallback(self) -> None:
        torch.manual_seed(54)
        n_cand = 10
        num_classes = 6
        base = l2_normalize_fp32(torch.randn(1, 16))
        embs = l2_normalize_fp32(base.repeat(n_cand, 1) + 0.01 * torch.randn(n_cand, 16))

        # Sparse multi-label predictions: 4 samples have class 0 (0.40 < 0.50),
        # 3 samples have class 1 (0.30), 3 samples have class 2 (0.30).
        preds = torch.zeros((n_cand, num_classes), dtype=torch.bool)
        preds[:4, 0] = True
        preds[4:7, 1] = True
        preds[7:, 2] = True
        confs = torch.full((n_cand,), 0.80, dtype=torch.float32)

        clusterer = BloomClusterer(min_cluster_size=10, rho=0.50, seed=54, backend="kmeans")
        # Force single cluster via n_cand=10, min_cluster_size=10 -> n_cand >= min_cluster_size,
        # and with _cluster_embeddings mocked to 1 cluster id=0.
        with patch.object(clusterer, "_cluster_embeddings", return_value=torch.zeros(n_cand, dtype=torch.int64)):
            res = clusterer.filter_candidates(
                candidate_embeddings=embs,
                candidate_preds=preds,
                candidate_confidences=confs,
                num_classes=num_classes,
                high_conf_threshold=0.90,
                label_mode=LabelMode.MULTI_LABEL,
                high_conf_bypass=False,
                multilabel_rho=0.35,
            )

        self.assertGreaterEqual(res.cluster_purities[0], 0.35)
        self.assertEqual(int(res.accepted_mask.sum().item()), 4)
        self.assertTrue(bool(res.accepted_mask[:4].all().item()))
        self.assertTrue(bool(res.review_mask[4:].all().item()))

    def test_clusterer_minibatch_kmeans_n_init_one_for_high_dim(self) -> None:
        from sklearn.cluster import MiniBatchKMeans as RealMiniBatchKMeans

        mb_kwargs_seen: list[dict[str, object]] = []

        def _spy_minibatch(*args: object, **kwargs: object) -> RealMiniBatchKMeans:
            mb_kwargs_seen.append(dict(kwargs))
            return RealMiniBatchKMeans(*args, **kwargs)  # type: ignore[arg-type]

        emb = l2_normalize_fp32(torch.randn(120, 128))
        clusterer = BloomClusterer(min_cluster_size=2, backend="kmeans", seed=55)
        with patch("sklearn.cluster.MiniBatchKMeans", side_effect=_spy_minibatch):
            cids = clusterer._cluster_embeddings(emb, num_classes=12)

        self.assertEqual(len(mb_kwargs_seen), 1)
        self.assertEqual(mb_kwargs_seen[0]["n_init"], 1)
        self.assertEqual(mb_kwargs_seen[0]["max_no_improvement"], 5)
        self.assertEqual(cids.shape, (120,))

    def test_cold_start_soft_rollback_preserved_below_half_coverage(self) -> None:
        embs, sids, gt, seeds = _make_clustered_embeddings(
            num_classes=2, samples_per_class=10, dim=8, noise=0.02, seed=56
        )
        cfg = BloomConfig(
            tau_sim=0.60,
            eps=0.15,
            cold_start_soft_rollback_max_err=0.60,
            rollback_mode="cluster_soft",
            min_cluster_size=2,
            use_secondary_probe=False,
            adaptive_audit_budget=False,
        )
        engine = BloomEngine(cfg)
        bank = PrototypeBank(anchor_seeds=True)
        bank.init_anchors(embs, sids, seeds)

        # Mark 2 seeds + 2 auto samples -> cur_cov = 4/20 = 0.20 < 0.50, total_auto_accepted = 2 > 0.
        assigns: dict[str, LabelAssignment] = {}
        auto_left = 2
        gt_mixed = dict(gt)
        for sid in sids:
            if sid in seeds:
                assigns[sid] = LabelAssignment(sid, gt[sid], "seed", 0, 1.0, "seed")
            elif auto_left > 0:
                auto_left -= 1
                assigns[sid] = LabelAssignment(sid, gt[sid], "auto", 1, 0.9, "auto")
            else:
                assigns[sid] = LabelAssignment(sid, [], "init", 0, 0.0, "unknown")
                # Flip ground truth on class_1 unknown samples so class_1 cluster is bad (~50% error <= 0.60).
                if gt[sid][0] == "class_1":
                    gt_mixed[sid] = ["class_0"]

        auditor = OracleAuditor(gt_mixed, sample_size=16, seed=56)
        res = engine.step_round(
            round_idx=2,
            embeddings=embs,
            sample_ids=sids,
            bank=bank,
            assignments=assigns,
            current_tau_sim=0.60,
            auditor=auditor,
            total_auto_accepted=2,
        )
        self.assertFalse(res["rolled_back"])
        self.assertGreater(res["new_accepted"], 0)

    def test_secondary_linear_probe_77_classes_anisotropic_converges(self) -> None:
        torch.manual_seed(77)
        n_classes = 77
        per_class = 3
        dim = 384
        common_dir = torch.ones((1, dim), dtype=torch.float32) * 0.5
        class_centers = torch.randn(n_classes, dim) * 0.15 + common_dir

        emb_list: list[torch.Tensor] = []
        sample_labels: list[list[str]] = []
        classes = [f"intent_{i}" for i in range(n_classes)]
        for c_idx, cls_name in enumerate(classes):
            for _ in range(per_class):
                vec = class_centers[c_idx] + torch.randn(dim) * 0.02
                emb_list.append(vec)
                sample_labels.append([cls_name])

        embs = l2_normalize_fp32(torch.stack(emb_list, dim=0))
        probe = SecondaryLinearProbe(label_mode=LabelMode.SINGLE_LABEL, seed=42)
        fitted = probe.fit(embs, sample_labels, classes)
        self.assertTrue(fitted)
        self.assertEqual(probe._backend, "sklearn_single")
        self.assertGreater(int(np.max(probe._sklearn_models.n_iter_)), 0)

        probs = probe.predict_proba(embs)
        self.assertIsNotNone(probs)
        assert probs is not None
        preds = probs.argmax(dim=1)
        targets = torch.tensor([i for i in range(n_classes) for _ in range(per_class)], dtype=torch.int64)
        acc = float((preds == targets).float().mean().item())
        self.assertGreaterEqual(acc, 0.90)

    def test_clusterer_minibatch_kmeans_n_init_by_cluster_count(self) -> None:
        from sklearn.cluster import MiniBatchKMeans as RealMiniBatchKMeans

        mb_kwargs_seen: list[dict[str, object]] = []

        def _spy_minibatch(*args: object, **kwargs: object) -> RealMiniBatchKMeans:
            mb_kwargs_seen.append(dict(kwargs))
            return RealMiniBatchKMeans(*args, **kwargs)  # type: ignore[arg-type]

        emb = l2_normalize_fp32(torch.randn(600, 128))
        clusterer = BloomClusterer(min_cluster_size=2, backend="kmeans", seed=55)
        with patch("sklearn.cluster.MiniBatchKMeans", side_effect=_spy_minibatch):
            clusterer._cluster_embeddings(emb, num_classes=8)
            clusterer._cluster_embeddings(emb, num_classes=12)

        self.assertEqual(len(mb_kwargs_seen), 2)
        self.assertEqual(mb_kwargs_seen[0]["n_clusters"], 16)
        self.assertEqual(mb_kwargs_seen[0]["n_init"], 3)
        self.assertEqual(mb_kwargs_seen[1]["n_clusters"], 24)
        self.assertEqual(mb_kwargs_seen[1]["n_init"], 1)

    def test_clusterer_adaptive_cluster_size_false_caps_at_num_classes(self) -> None:
        torch.manual_seed(11)
        emb = l2_normalize_fp32(torch.randn(60, 16))
        clusterer = BloomClusterer(min_cluster_size=2, backend="kmeans", seed=11)
        cids_false = clusterer._cluster_embeddings(emb, num_classes=6, adaptive_cluster_size=False)
        cids_true = clusterer._cluster_embeddings(emb, num_classes=6, adaptive_cluster_size=True)
        self.assertLessEqual(int(torch.unique(cids_false).numel()), 6)
        self.assertGreater(int(torch.unique(cids_true).numel()), 6)

    def test_large_high_err_soft_rollback_blocked_without_audited_clean_cluster(self) -> None:
        embs, sids, gt, seeds = _make_clustered_embeddings(
            num_classes=2, samples_per_class=20, dim=8, noise=0.02, seed=61
        )
        cfg = BloomConfig(
            tau_sim=0.60,
            eps=0.15,
            cold_start_soft_rollback_max_err=0.40,
            rollback_mode="cluster_soft",
            min_cluster_size=2,
            use_secondary_probe=False,
            adaptive_audit_budget=False,
        )
        engine = BloomEngine(cfg)
        bank = PrototypeBank(anchor_seeds=True)
        bank.init_anchors(embs, sids, seeds)

        assigns: dict[str, LabelAssignment] = {
            sid: (
                LabelAssignment(sid, gt[sid], "seed", 0, 1.0, "seed")
                if sid in seeds
                else LabelAssignment(sid, [], "init", 0, 0.0, "unknown")
            )
            for sid in sids
        }

        class _SingleClusterFaultAuditor:
            sample_size = 5

            def audit(
                self, proposed: list[LabelAssignment], round_idx: int = 1
            ) -> tuple[list[LabelAssignment], float]:
                # Audit only samples from class_1: 2 wrong, 3 right -> err = 0.40,
                # so audited_clean_cids is empty while class_0 remains un-audited.
                c1_items = [item for item in proposed if item.labels == ["class_1"]][:5]
                reviewed: list[LabelAssignment] = []
                for idx, item in enumerate(c1_items):
                    lbl = ["class_0"] if idx < 2 else ["class_1"]
                    reviewed.append(LabelAssignment(item.sample_id, lbl, "human", round_idx, 1.0, "reviewed"))
                return reviewed, 0.40

        res = engine.step_round(
            round_idx=1,
            embeddings=embs,
            sample_ids=sids,
            bank=bank,
            assignments=assigns,
            current_tau_sim=0.60,
            auditor=_SingleClusterFaultAuditor(),  # type: ignore[arg-type]
            total_auto_accepted=0,
        )
        self.assertTrue(res["rolled_back"])
        self.assertEqual(res["new_accepted"], 0)

    def test_post_cold_start_cluster_soft_rollback_unlocks_two_of_six(self) -> None:
        embs, sids, gt, seeds = _make_clustered_embeddings(
            num_classes=2, samples_per_class=20, dim=8, noise=0.02, seed=62
        )
        cfg = BloomConfig(
            tau_sim=0.60,
            eps=0.15,
            rollback_mode="cluster_soft",
            min_cluster_size=2,
            use_secondary_probe=False,
            adaptive_audit_budget=False,
        )
        engine = BloomEngine(cfg)
        bank = PrototypeBank(anchor_seeds=True)
        bank.init_anchors(embs, sids, seeds)

        # Mark 4 seeds + 18 auto samples -> cur_cov = 22/40 = 0.55 >= 0.50 (post-cold-start).
        assigns: dict[str, LabelAssignment] = {}
        auto_left = {"class_0": 9, "class_1": 9}
        for sid in sids:
            if sid in seeds:
                assigns[sid] = LabelAssignment(sid, gt[sid], "seed", 0, 1.0, "seed")
            elif auto_left[gt[sid][0]] > 0:
                auto_left[gt[sid][0]] -= 1
                assigns[sid] = LabelAssignment(sid, gt[sid], "auto", 1, 0.9, "auto")
            else:
                assigns[sid] = LabelAssignment(sid, [], "init", 0, 0.0, "unknown")

        class _TwoOfSixAuditor:
            sample_size = 6

            def audit(
                self, proposed: list[LabelAssignment], round_idx: int = 1
            ) -> tuple[list[LabelAssignment], float]:
                c0_items = [item for item in proposed if item.labels == ["class_0"]][:4]
                c1_items = [item for item in proposed if item.labels == ["class_1"]][:2]
                reviewed: list[LabelAssignment] = []
                for item in c0_items:
                    reviewed.append(LabelAssignment(item.sample_id, ["class_0"], "human", round_idx, 1.0, "reviewed"))
                for item in c1_items:
                    reviewed.append(LabelAssignment(item.sample_id, ["class_0"], "human", round_idx, 1.0, "reviewed"))
                return reviewed, 2.0 / 6.0

        res = engine.step_round(
            round_idx=2,
            embeddings=embs,
            sample_ids=sids,
            bank=bank,
            assignments=assigns,
            current_tau_sim=0.60,
            auditor=_TwoOfSixAuditor(),  # type: ignore[arg-type]
            total_auto_accepted=18,
        )
        self.assertFalse(res["rolled_back"])
        self.assertGreater(res["new_accepted"], 0)

    def test_multilabel_cold_start_soft_rollback_allows_half_error(self) -> None:
        embs, sids, gt, seeds = _make_clustered_embeddings(
            num_classes=2, samples_per_class=12, dim=8, noise=0.02, seed=63
        )
        cfg = BloomConfig(
            tau_sim=0.60,
            eps=0.15,
            cold_start_soft_rollback_max_err=0.40,
            multilabel_cold_start_soft_rollback_max_err=0.60,
            rollback_mode="cluster_soft",
            min_cluster_size=2,
            use_secondary_probe=False,
            adaptive_audit_budget=False,
        )
        engine = BloomEngine(cfg, label_mode=LabelMode.MULTI_LABEL)
        bank = PrototypeBank(anchor_seeds=True)
        bank.init_anchors(embs, sids, seeds)

        assigns: dict[str, LabelAssignment] = {
            sid: (
                LabelAssignment(sid, gt[sid], "seed", 0, 1.0, "seed")
                if sid in seeds
                else LabelAssignment(sid, [], "init", 0, 0.0, "unknown")
            )
            for sid in sids
        }

        class _HalfErrorAuditor:
            sample_size = 4

            def audit(
                self, proposed: list[LabelAssignment], round_idx: int = 1
            ) -> tuple[list[LabelAssignment], float]:
                c0_items = [item for item in proposed if item.labels == ["class_0"]][:2]
                c1_items = [item for item in proposed if item.labels == ["class_1"]][:2]
                reviewed: list[LabelAssignment] = []
                for item in c0_items:
                    reviewed.append(LabelAssignment(item.sample_id, ["class_0"], "human", round_idx, 1.0, "reviewed"))
                for item in c1_items:
                    reviewed.append(LabelAssignment(item.sample_id, ["class_0"], "human", round_idx, 1.0, "reviewed"))
                return reviewed, 0.50

        res = engine.step_round(
            round_idx=1,
            embeddings=embs,
            sample_ids=sids,
            bank=bank,
            assignments=assigns,
            current_tau_sim=0.60,
            auditor=_HalfErrorAuditor(),  # type: ignore[arg-type]
            total_auto_accepted=0,
        )
        self.assertFalse(res["rolled_back"])
        self.assertGreater(res["new_accepted"], 0)

    def test_hard_rollback_at_mid_coverage_does_not_increment_low_yield(self) -> None:
        embs, sids, gt, seeds = _make_clustered_embeddings(
            num_classes=2, samples_per_class=10, dim=8, noise=0.02, seed=64
        )
        cfg = BloomConfig(
            tau_sim=0.70,
            tau_min=0.30,
            tau_step_down=0.05,
            delta=0.10,
            max_low_yield_rounds=2,
            max_consecutive_rollbacks=3,
            min_cluster_size=2,
            use_secondary_probe=False,
            rollback_mode="round",
        )
        engine = BloomEngine(cfg)
        bank = PrototypeBank(anchor_seeds=True)
        bank.init_anchors(embs, sids, seeds)

        # Mark 4 seeds + 8 auto samples -> cur_cov = 12/20 = 0.60 < 0.75.
        assigns: dict[str, LabelAssignment] = {}
        bad_gt = dict(gt)
        auto_left = 8
        for sid in sids:
            if sid in seeds:
                assigns[sid] = LabelAssignment(sid, gt[sid], "seed", 0, 1.0, "seed")
            elif auto_left > 0:
                auto_left -= 1
                assigns[sid] = LabelAssignment(sid, gt[sid], "auto", 1, 0.9, "auto")
            else:
                assigns[sid] = LabelAssignment(sid, [], "init", 0, 0.0, "unknown")
                other_cls = "class_1" if gt[sid][0] == "class_0" else "class_0"
                bad_gt[sid] = [other_cls]

        auditor = OracleAuditor(bad_gt, sample_size=4, seed=64)
        res = engine.step_round(
            round_idx=2,
            embeddings=embs,
            sample_ids=sids,
            bank=bank,
            assignments=assigns,
            current_tau_sim=0.70,
            auditor=auditor,
            total_auto_accepted=8,
            consecutive_rollbacks=0,
            consecutive_low_yield_rounds=1,
        )
        self.assertTrue(res["rolled_back"])
        self.assertEqual(res["consecutive_low_yield_rounds"], 1)
        self.assertFalse(res["should_stop"])
        self.assertIsNone(res["stop_reason"])


if __name__ == "__main__":
    unittest.main()
