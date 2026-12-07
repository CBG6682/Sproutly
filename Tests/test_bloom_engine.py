from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from Sproutly.Core.schemas import BloomConfig, LabelAssignment, LabelMode, TaskType
from Sproutly.Core.session import SessionStore
from Sproutly.Engine.bloom_loop import (
    BloomClusterer,
    BloomEngine,
    PrototypeBank,
    SecondaryLinearProbe,
)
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
        # Set orthogonal unlabeled vectors so no candidate reaches tau_sim=0.90.
        for idx in range(len(sids)):
            if sids[idx] not in seeds:
                embs[idx] = l2_normalize_fp32(torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]])).squeeze(0)

        cfg = BloomConfig(tau_sim=0.90, tau_margin=0.05, max_rounds=4, use_secondary_probe=False)
        auditor = OracleAuditor(gt, sample_size=4)
        engine = BloomEngine(cfg)
        result = engine.run(embs, sids, seeds, auditor=auditor)

        self.assertEqual(len(result["rounds"]), 1)
        self.assertEqual(result["rounds"][0].accepted_count, 0)
        self.assertFalse(result["rounds"][0].rolled_back)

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
            audit_sample_size=6,
        )
        auditor = OracleAuditor(bad_gt, sample_size=6, boundary_ratio=0.5, seed=42)
        engine = BloomEngine(cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            store = SessionStore(Path(tmpdir) / "rollback.db")
            store.create_session(TaskType.TEXT_CLS, LabelMode.SINGLE_LABEL, config=cfg)
            result = engine.run(embs, sids, seeds, auditor=auditor, session=store)

            self.assertEqual(len(result["rounds"]), 2)
            self.assertTrue(all(r.rolled_back for r in result["rounds"]))
            self.assertAlmostEqual(result["rounds"][0].tau_sim_used, 0.75, places=5)
            self.assertAlmostEqual(result["rounds"][1].tau_sim_used, 0.83, places=5)

            # After rollback, only seed assignments remain labeled; all non-seeds are unknown.
            for sid, item in result["assignments"].items():
                if sid in seeds:
                    self.assertEqual(item.status, "seed")
                else:
                    self.assertEqual(item.status, "unknown")
            store.close()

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


if __name__ == "__main__":
    unittest.main()
