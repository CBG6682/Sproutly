from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from Sproutly.Core.cache import VectorIndex
from Sproutly.Core.schemas import BloomConfig, LabelAssignment, LabelMode, RoundSummary
from Sproutly.Core.session import SessionStore
from Sproutly.Engine.oracle import BaseAuditor
from Sproutly.Modules.bloom_ops import (
    compute_medoid,
    cosine_prototype_scores,
    ema_update_prototype,
    l2_normalize_fp32,
    select_candidates_multi_label,
    select_candidates_single_label,
)


def _has_sklearn() -> bool:
    try:
        import sklearn  # noqa: F401
        return True
    except ImportError:
        return False


def _has_hdbscan() -> bool:
    try:
        import hdbscan  # noqa: F401
        return True
    except ImportError:
        return False


def _kmeans_torch(embeddings: torch.Tensor, n_clusters: int, seed: int = 42, max_iters: int = 25) -> torch.Tensor:
    """Deterministic pure-PyTorch K-Means clustering on L2-normalized embeddings."""
    n_samples = embeddings.shape[0]
    k = max(1, min(n_clusters, n_samples))
    if k == 1:
        return torch.zeros(n_samples, dtype=torch.int64, device=embeddings.device)

    x = l2_normalize_fp32(embeddings)
    # Deterministic farthest-first initialization prevents duplicate centroids on tight clusters.
    chosen = [0]
    for _ in range(1, k):
        chosen_tensor = x[chosen]  # [m, D]
        max_sim_to_chosen = (x @ chosen_tensor.T).max(dim=1).values
        next_idx = int(torch.argmin(max_sim_to_chosen).item())
        chosen.append(next_idx)
    centroids = x[chosen].clone()

    labels = torch.zeros(n_samples, dtype=torch.int64, device=x.device)
    for _ in range(max_iters):
        sims = x @ centroids.T
        new_labels = torch.argmax(sims, dim=1)
        if torch.equal(new_labels, labels):
            break
        labels = new_labels
        for cid in range(k):
            mask = labels == cid
            if mask.any():
                centroids[cid] = l2_normalize_fp32(x[mask].mean(dim=0, keepdim=True)).squeeze(0)
    return labels


class PrototypeBank:
    """Stores immutable seed anchor prototypes alongside bounded per-round dynamic prototypes."""

    def __init__(
        self,
        max_prototypes_per_class: int = 5,
        update_mode: Literal["medoid", "ema"] = "medoid",
        ema_momentum: float = 0.7,
    ) -> None:
        if max_prototypes_per_class < 0:
            raise ValueError("max_prototypes_per_class must be non-negative.")
        if update_mode not in ("medoid", "ema"):
            raise ValueError(f"Unsupported prototype update_mode: {update_mode}")

        self.max_prototypes_per_class = max_prototypes_per_class
        self.update_mode = update_mode
        self.ema_momentum = ema_momentum

        self._classes: list[str] = []
        self._anchor_prototypes: dict[str, torch.Tensor] = {}
        self._dynamic_prototypes: dict[str, torch.Tensor] = {}

    @property
    def classes(self) -> list[str]:
        return list(self._classes)

    @property
    def anchor_prototypes(self) -> dict[str, torch.Tensor]:
        return {cls_name: tensor.clone() for cls_name, tensor in self._anchor_prototypes.items()}

    @property
    def dynamic_prototypes(self) -> dict[str, torch.Tensor]:
        return {cls_name: tensor.clone() for cls_name, tensor in self._dynamic_prototypes.items()}

    def init_anchors(
        self,
        embeddings: torch.Tensor,
        sample_ids: Sequence[str],
        seed_labels: Mapping[str, Sequence[str]],
    ) -> None:
        """Initialize immutable anchor prototypes from human seed samples."""
        if embeddings.ndim != 2:
            raise ValueError("embeddings must be a 2D tensor [N, D].")
        if embeddings.shape[0] != len(sample_ids):
            raise ValueError("embeddings row count must match len(sample_ids).")

        norm_emb = l2_normalize_fp32(embeddings)
        id_to_idx = {sid: idx for idx, sid in enumerate(sample_ids)}

        grouped: dict[str, list[torch.Tensor]] = {}
        for sid, labels in seed_labels.items():
            if sid not in id_to_idx or not labels:
                continue
            vec = norm_emb[id_to_idx[sid]]
            for label in labels:
                grouped.setdefault(str(label), []).append(vec)

        if not grouped:
            raise ValueError("At least one valid seed sample with a non-empty label is required.")

        self._classes = sorted(grouped.keys())
        dim = norm_emb.shape[1]
        self._anchor_prototypes = {
            cls_name: torch.stack(vecs, dim=0).clone() for cls_name, vecs in grouped.items()
        }
        self._dynamic_prototypes = {
            cls_name: torch.empty((0, dim), dtype=torch.float32, device=norm_emb.device)
            for cls_name in self._classes
        }

    def update_dynamic(self, class_name: str, cluster_embeddings: torch.Tensor) -> None:
        """Update bounded dynamic prototypes for a class using medoid or EMA."""
        if (
            self.max_prototypes_per_class <= 0
            or class_name not in self._anchor_prototypes
            or cluster_embeddings.numel() == 0
        ):
            return

        norm_cluster = l2_normalize_fp32(cluster_embeddings)
        existing = self._dynamic_prototypes[class_name]

        if self.update_mode == "medoid":
            candidate = compute_medoid(norm_cluster).to(existing.device)
        else:
            candidate = l2_normalize_fp32(norm_cluster.mean(dim=0, keepdim=True)).squeeze(0).to(existing.device)

        if existing.shape[0] == 0:
            self._dynamic_prototypes[class_name] = candidate.unsqueeze(0)
            return

        sims = cosine_prototype_scores(candidate.unsqueeze(0), existing).squeeze(0)
        best_idx = int(torch.argmax(sims).item())

        if self.update_mode == "ema":
            if existing.shape[0] < self.max_prototypes_per_class and float(sims[best_idx].item()) < 0.95:
                self._dynamic_prototypes[class_name] = torch.cat([existing, candidate.unsqueeze(0)], dim=0)
            else:
                updated = existing.clone()
                updated[best_idx] = ema_update_prototype(
                    existing[best_idx], candidate, momentum=self.ema_momentum
                )
                self._dynamic_prototypes[class_name] = updated
        else:
            if existing.shape[0] < self.max_prototypes_per_class:
                self._dynamic_prototypes[class_name] = torch.cat([existing, candidate.unsqueeze(0)], dim=0)
            else:
                # Replace the closest existing dynamic prototype to preserve intra-class diversity.
                updated = existing.clone()
                updated[best_idx] = candidate
                self._dynamic_prototypes[class_name] = updated

    def get_class_prototypes(self, class_name: str) -> torch.Tensor:
        """Return concatenated [K_c + M_c, D] FP32 prototypes for one class."""
        if class_name not in self._anchor_prototypes:
            raise KeyError(f"Unknown class '{class_name}' in PrototypeBank.")
        anchors = self._anchor_prototypes[class_name]
        dynamic = self._dynamic_prototypes[class_name]
        if dynamic.shape[0] == 0:
            return anchors
        return torch.cat([anchors, dynamic], dim=0)

    def compute_class_scores(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Compute max cosine similarity per class [N, C] in FP32."""
        if not self._classes:
            raise RuntimeError("PrototypeBank has not been initialized with anchor seeds.")
        if embeddings.shape[0] == 0:
            return torch.empty((0, len(self._classes)), dtype=torch.float32, device=embeddings.device)

        per_class_scores: list[torch.Tensor] = []
        for cls_name in self._classes:
            protos = self.get_class_prototypes(cls_name).to(embeddings.device)
            sims = cosine_prototype_scores(embeddings, protos)  # [N, P_c]
            per_class_scores.append(sims.max(dim=1).values)
        return torch.stack(per_class_scores, dim=1)  # [N, C]

    def build_index(self) -> tuple[VectorIndex, list[str]]:
        """Build a VectorIndex across all anchor and dynamic prototypes for fast lookup."""
        if not self._classes:
            raise RuntimeError("PrototypeBank has not been initialized with anchor seeds.")
        all_vecs: list[torch.Tensor] = []
        proto_labels: list[str] = []
        for cls_name in self._classes:
            protos = self.get_class_prototypes(cls_name)
            all_vecs.append(protos)
            proto_labels.extend([cls_name] * protos.shape[0])

        stacked = torch.cat(all_vecs, dim=0)
        index = VectorIndex(dim=stacked.shape[1], metric="cosine")
        ids = [f"{cls_name}::{i}" for i, cls_name in enumerate(proto_labels)]
        index.add(stacked, ids=ids)
        return index, proto_labels

    def snapshot(self) -> dict[str, torch.Tensor]:
        """Snapshot mutable dynamic prototypes for round rollback."""
        return {cls_name: tensor.clone() for cls_name, tensor in self._dynamic_prototypes.items()}

    def restore(self, snap: Mapping[str, torch.Tensor]) -> None:
        """Restore dynamic prototypes from a snapshot without touching immutable anchors."""
        self._dynamic_prototypes = {
            cls_name: snap[cls_name].clone()
            for cls_name in self._classes
            if cls_name in snap
        }


class SecondaryLinearProbe:
    """Optional linear classifier trained on accepted samples to complement cosine prototypes."""

    def __init__(
        self,
        label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
        seed: int = 42,
        max_iter: int = 200,
        l2_reg: float = 1e-2,
    ) -> None:
        self.label_mode = LabelMode(label_mode)
        self.seed = seed
        self.max_iter = max_iter
        self.l2_reg = l2_reg

        self._classes: list[str] = []
        self._is_fitted: bool = False
        self._backend: str = "none"
        self._sklearn_models: Any = None
        self._torch_linear: nn.Linear | None = None
        self._constant_probs: dict[int, float] = {}

    def fit(
        self,
        embeddings: torch.Tensor,
        sample_labels: Sequence[Sequence[str]],
        classes: Sequence[str],
    ) -> bool:
        """Fit linear probe on labeled embeddings; returns False if data is insufficient (< 2 classes)."""
        self._classes = list(classes)
        self._is_fitted = False
        self._sklearn_models = None
        self._torch_linear = None
        self._constant_probs = {}

        n_classes = len(self._classes)
        if n_classes < 2 or embeddings.shape[0] < 2:
            return False

        cls_to_idx = {c: i for i, c in enumerate(self._classes)}
        norm_emb = l2_normalize_fp32(embeddings)

        if self.label_mode == LabelMode.SINGLE_LABEL:
            valid_indices: list[int] = []
            targets: list[int] = []
            for idx, labels in enumerate(sample_labels):
                if labels and labels[0] in cls_to_idx:
                    valid_indices.append(idx)
                    targets.append(cls_to_idx[labels[0]])

            if len(set(targets)) < 2:
                return False

            x_train = norm_emb[valid_indices]
            y_train = torch.tensor(targets, dtype=torch.int64, device=norm_emb.device)
            return self._fit_single_label(x_train, y_train, n_classes)

        # Multi-label mode: build [N_valid, C] binary target matrix.
        valid_indices = [idx for idx, labels in enumerate(sample_labels) if any(lb in cls_to_idx for lb in labels)]
        if len(valid_indices) < 2:
            return False

        x_train = norm_emb[valid_indices]
        y_mat = torch.zeros((len(valid_indices), n_classes), dtype=torch.float32, device=norm_emb.device)
        for row_i, orig_idx in enumerate(valid_indices):
            for lb in sample_labels[orig_idx]:
                if lb in cls_to_idx:
                    y_mat[row_i, cls_to_idx[lb]] = 1.0

        has_variation = any(
            0.0 < float(y_mat[:, c].sum().item()) < float(y_mat.shape[0]) for c in range(n_classes)
        )
        if not has_variation:
            return False
        return self._fit_multi_label(x_train, y_mat, n_classes)

    def _fit_single_label(self, x_train: torch.Tensor, y_train: torch.Tensor, n_classes: int) -> bool:
        if _has_sklearn():
            from sklearn.linear_model import LogisticRegression

            clf = LogisticRegression(max_iter=self.max_iter, random_state=self.seed)
            clf.fit(x_train.detach().cpu().numpy(), y_train.detach().cpu().numpy())
            self._sklearn_models = clf
            self._backend = "sklearn_single"
            self._is_fitted = True
            return True

        torch.manual_seed(self.seed)
        linear = nn.Linear(x_train.shape[1], n_classes).to(x_train.device)
        opt = torch.optim.AdamW(linear.parameters(), lr=0.1, weight_decay=self.l2_reg)
        linear.train()
        for _ in range(min(self.max_iter, 100)):
            opt.zero_grad()
            logits = linear(x_train)
            loss = F.cross_entropy(logits, y_train)
            loss.backward()
            opt.step()
        linear.eval()
        self._torch_linear = linear
        self._backend = "torch_single"
        self._is_fitted = True
        return True

    def _fit_multi_label(self, x_train: torch.Tensor, y_mat: torch.Tensor, n_classes: int) -> bool:
        if _has_sklearn():
            from sklearn.linear_model import LogisticRegression

            x_np = x_train.detach().cpu().numpy()
            y_np = y_mat.detach().cpu().numpy()
            models: dict[int, Any] = {}
            for c in range(n_classes):
                col = y_np[:, c]
                uniq = np.unique(col)
                if len(uniq) < 2:
                    self._constant_probs[c] = float(uniq[0])
                else:
                    clf = LogisticRegression(max_iter=self.max_iter, random_state=self.seed)
                    clf.fit(x_np, col)
                    models[c] = clf
            self._sklearn_models = models
            self._backend = "sklearn_multi"
            self._is_fitted = True
            return True

        torch.manual_seed(self.seed)
        linear = nn.Linear(x_train.shape[1], n_classes).to(x_train.device)
        opt = torch.optim.AdamW(linear.parameters(), lr=0.1, weight_decay=self.l2_reg)
        linear.train()
        for _ in range(min(self.max_iter, 100)):
            opt.zero_grad()
            logits = linear(x_train)
            loss = F.binary_cross_entropy_with_logits(logits, y_mat)
            loss.backward()
            opt.step()
        linear.eval()
        self._torch_linear = linear
        self._backend = "torch_multi"
        self._is_fitted = True
        return True

    @torch.inference_mode()
    def predict_proba(self, embeddings: torch.Tensor) -> torch.Tensor | None:
        """Predict [N, C] FP32 class probabilities or return None if not fitted."""
        if not self._is_fitted:
            return None
        n_classes = len(self._classes)
        if embeddings.shape[0] == 0:
            return torch.empty((0, n_classes), dtype=torch.float32, device=embeddings.device)

        norm_emb = l2_normalize_fp32(embeddings)
        if self._backend == "sklearn_single":
            x_np = norm_emb.detach().cpu().numpy()
            raw_probs = self._sklearn_models.predict_proba(x_np)
            full_probs = np.zeros((norm_emb.shape[0], n_classes), dtype=np.float32)
            for col_i, cls_idx in enumerate(self._sklearn_models.classes_):
                full_probs[:, int(cls_idx)] = raw_probs[:, col_i]
            return torch.from_numpy(full_probs).to(embeddings.device)

        if self._backend == "sklearn_multi":
            x_np = norm_emb.detach().cpu().numpy()
            full_probs = np.zeros((norm_emb.shape[0], n_classes), dtype=np.float32)
            for c in range(n_classes):
                if c in self._constant_probs:
                    full_probs[:, c] = self._constant_probs[c]
                else:
                    clf = self._sklearn_models[c]
                    pos_idx = list(clf.classes_).index(1.0) if 1.0 in clf.classes_ else -1
                    full_probs[:, c] = clf.predict_proba(x_np)[:, pos_idx] if pos_idx >= 0 else 0.0
            return torch.from_numpy(full_probs).to(embeddings.device)

        assert self._torch_linear is not None
        logits = self._torch_linear(norm_emb.to(self._torch_linear.weight.device)).float()
        if self._backend == "torch_single":
            return F.softmax(logits, dim=-1).to(embeddings.device)
        return torch.sigmoid(logits).to(embeddings.device)


@dataclass
class ClusterFilterResult:
    """Output of BloomClusterer candidate purity filtering."""

    accepted_mask: torch.Tensor
    review_mask: torch.Tensor
    cluster_ids: torch.Tensor
    cluster_purities: dict[int, float]


class BloomClusterer:
    """Clusters round candidates (HDBSCAN with K-Means fallback) and filters by label purity rho."""

    def __init__(
        self,
        min_cluster_size: int = 5,
        rho: float = 0.80,
        seed: int = 42,
    ) -> None:
        if min_cluster_size < 1:
            raise ValueError("min_cluster_size must be >= 1.")
        if not 0.0 <= rho <= 1.0:
            raise ValueError("rho must be within [0.0, 1.0].")

        self.min_cluster_size = min_cluster_size
        self.rho = rho
        self.seed = seed

    def _cluster_embeddings(self, embeddings: torch.Tensor, num_classes: int) -> torch.Tensor:
        n_cand = embeddings.shape[0]
        norm_emb = l2_normalize_fp32(embeddings)

        if _has_hdbscan():
            import hdbscan

            clusterer = hdbscan.HDBSCAN(min_cluster_size=self.min_cluster_size, metric="euclidean")
            raw_ids = clusterer.fit_predict(norm_emb.detach().cpu().numpy())
            if np.any(raw_ids >= 0):
                return torch.tensor(raw_ids, dtype=torch.int64, device=embeddings.device)

        n_clusters = max(1, min(n_cand // self.min_cluster_size, max(2, num_classes * 2)))
        if _has_sklearn():
            from sklearn.cluster import KMeans

            km = KMeans(n_clusters=n_clusters, n_init="auto", random_state=self.seed)
            raw_ids = km.fit_predict(norm_emb.detach().cpu().numpy())
            return torch.tensor(raw_ids, dtype=torch.int64, device=embeddings.device)

        return _kmeans_torch(norm_emb, n_clusters=n_clusters, seed=self.seed)

    def filter_candidates(
        self,
        candidate_embeddings: torch.Tensor,
        candidate_preds: torch.Tensor,
        candidate_confidences: torch.Tensor,
        num_classes: int,
        high_conf_threshold: float,
        label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
    ) -> ClusterFilterResult:
        """Group candidates into clusters and accept pure clusters (>= rho) or route mixed ones to review."""
        n_cand = candidate_embeddings.shape[0]
        device = candidate_embeddings.device
        mode = LabelMode(label_mode)

        if n_cand == 0:
            return ClusterFilterResult(
                accepted_mask=torch.zeros(0, dtype=torch.bool, device=device),
                review_mask=torch.zeros(0, dtype=torch.bool, device=device),
                cluster_ids=torch.zeros(0, dtype=torch.int64, device=device),
                cluster_purities={},
            )

        # Bypass clustering when too few candidates exist; keep only high-confidence samples.
        if n_cand < self.min_cluster_size:
            accepted = candidate_confidences.float() >= float(high_conf_threshold)
            review = ~accepted
            return ClusterFilterResult(
                accepted_mask=accepted,
                review_mask=review,
                cluster_ids=torch.full((n_cand,), -1, dtype=torch.int64, device=device),
                cluster_purities={},
            )

        cluster_ids = self._cluster_embeddings(candidate_embeddings, num_classes=num_classes)
        accepted = torch.zeros(n_cand, dtype=torch.bool, device=device)
        review = torch.zeros(n_cand, dtype=torch.bool, device=device)
        purities: dict[int, float] = {}

        unique_cids = sorted(set(int(c) for c in cluster_ids.tolist()))
        for cid in unique_cids:
            in_cluster = cluster_ids == cid
            if cid < 0:
                # HDBSCAN noise points: accept only if above high threshold, else review queue.
                high_noise = in_cluster & (candidate_confidences.float() >= float(high_conf_threshold))
                accepted |= high_noise
                review |= in_cluster & (~high_noise)
                continue

            if mode == LabelMode.SINGLE_LABEL:
                preds_c = candidate_preds[in_cluster]
                uniq_lbls, counts = torch.unique(preds_c, return_counts=True)
                maj_idx = int(torch.argmax(counts).item())
                maj_label = uniq_lbls[maj_idx]
                purity = float(counts[maj_idx].item() / preds_c.shape[0])
                purities[cid] = purity

                if purity >= self.rho:
                    agree = in_cluster & (candidate_preds == maj_label)
                    accepted |= agree
                    review |= in_cluster & (~agree)
                else:
                    review |= in_cluster
            else:
                preds_mat = candidate_preds[in_cluster].bool()  # [M, C]
                mode_vec = preds_mat.float().mean(dim=0) >= 0.5
                if not mode_vec.any():
                    purities[cid] = 0.0
                    review |= in_cluster
                    continue

                exact_match = (preds_mat == mode_vec.unsqueeze(0)).all(dim=1)
                purity = float(exact_match.float().mean().item())
                purities[cid] = purity

                if purity >= self.rho:
                    local_indices = torch.nonzero(in_cluster, as_tuple=False).squeeze(-1)
                    accepted[local_indices[exact_match]] = True
                    review[local_indices[~exact_match]] = True
                else:
                    review |= in_cluster

        return ClusterFilterResult(
            accepted_mask=accepted,
            review_mask=review,
            cluster_ids=cluster_ids,
            cluster_purities=purities,
        )


class BloomEngine:
    """Iterative semi-supervised label expansion loop with prototype bank, purity filter, and audit rollback."""

    def __init__(
        self,
        config: BloomConfig,
        label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
    ) -> None:
        self.config = config
        self.label_mode = LabelMode(label_mode)

    def _compute_coverage(self, assignments: Mapping[str, LabelAssignment], total_samples: int) -> float:
        if total_samples == 0:
            return 0.0
        covered = sum(
            1
            for item in assignments.values()
            if item.status in ("seed", "auto", "reviewed") and len(item.labels) > 0
        )
        return float(covered / total_samples)

    def _count_status(self, assignments: Mapping[str, LabelAssignment], status: str) -> int:
        return sum(1 for item in assignments.values() if item.status == status)

    def _ensure_session_round0(
        self,
        session: SessionStore | None,
        assignments: Mapping[str, LabelAssignment],
    ) -> None:
        if session is None:
            return
        try:
            session.get_current_assignments()
        except ValueError:
            session.create_session(label_mode=self.label_mode, config=self.config)
        session.save_assignments(0, list(assignments.values()))

    def _score_pool(
        self,
        bank: PrototypeBank,
        emb_norm: torch.Tensor,
        pool_indices: list[int],
        labeled_indices: list[int],
        sample_ids: Sequence[str],
        assignments: Mapping[str, LabelAssignment],
    ) -> torch.Tensor:
        pool_emb = emb_norm[pool_indices]
        proto_scores = bank.compute_class_scores(pool_emb)

        if self.config.use_secondary_probe and len(labeled_indices) >= 2 and len(bank.classes) >= 2:
            probe = SecondaryLinearProbe(label_mode=self.label_mode, seed=self.config.seed)
            train_labels = [assignments[sample_ids[idx]].labels for idx in labeled_indices]
            if probe.fit(emb_norm[labeled_indices], train_labels, bank.classes):
                probe_probs = probe.predict_proba(pool_emb)
                if probe_probs is not None:
                    weight = min(1.0, max(0.0, float(self.config.probe_weight)))
                    return (1.0 - weight) * proto_scores + weight * probe_probs
        return proto_scores

    def _select_round_candidates(
        self,
        scores: torch.Tensor,
        pool_emb: torch.Tensor,
        tau_sim: float,
        classes: Sequence[str],
    ) -> tuple[list[int], torch.Tensor, torch.Tensor]:
        """Return (local_pool_indices, preds_for_clusterer, confidences_for_candidates)."""
        if self.label_mode == LabelMode.SINGLE_LABEL:
            accepted_mask, pred_class, confidence = select_candidates_single_label(
                scores, tau_sim=tau_sim, tau_margin=self.config.tau_margin
            )
            cand_local = torch.nonzero(accepted_mask, as_tuple=False).squeeze(-1)
            if cand_local.numel() == 0:
                return [], torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.float32)
            return (
                cand_local.tolist(),
                pred_class[cand_local],
                confidence[cand_local],
            )

        accepted_mask, pred_matrix, confidence = select_candidates_multi_label(
            scores,
            tau_sim=tau_sim,
            tau_margin=self.config.tau_margin,
            embeddings=pool_emb,
        )
        pos_mask = accepted_mask & pred_matrix
        has_pos = pos_mask.any(dim=1)
        cand_local = torch.nonzero(has_pos, as_tuple=False).squeeze(-1)
        if cand_local.numel() == 0:
            return [], torch.empty((0, len(classes)), dtype=torch.bool), torch.empty(0, dtype=torch.float32)

        cand_pos = pos_mask[cand_local]
        cand_confs = torch.stack(
            [confidence[idx][pos_mask[idx]].min() for idx in cand_local],
            dim=0,
        )
        return cand_local.tolist(), cand_pos, cand_confs

    def run(
        self,
        embeddings: torch.Tensor,
        sample_ids: list[str],
        seed_labels: dict[str, list[str]],
        auditor: BaseAuditor,
        session: SessionStore | None = None,
    ) -> dict[str, Any]:
        """Run iterative Bloom expansion with prototype updates, purity filtering, and audit rollback."""
        n_total = len(sample_ids)
        if n_total == 0:
            return {
                "assignments": {},
                "rounds": [],
                "human_cost": int(auditor.total_human_queries),
                "coverage": 0.0,
            }

        emb_norm = l2_normalize_fp32(embeddings)
        bank = PrototypeBank(
            max_prototypes_per_class=self.config.max_prototypes_per_class,
            update_mode=self.config.prototype_update_mode,
            ema_momentum=self.config.ema_momentum,
        )
        bank.init_anchors(emb_norm, sample_ids, seed_labels)

        assignments: dict[str, LabelAssignment] = {}
        for sid in sample_ids:
            if sid in seed_labels and len(seed_labels[sid]) > 0:
                assignments[sid] = LabelAssignment(
                    sample_id=sid,
                    labels=list(seed_labels[sid]),
                    source="seed",
                    round_idx=0,
                    confidence=1.0,
                    status="seed",
                )
            else:
                assignments[sid] = LabelAssignment(
                    sample_id=sid,
                    labels=[],
                    source="init",
                    round_idx=0,
                    confidence=0.0,
                    status="unknown",
                )

        self._ensure_session_round0(session, assignments)

        rounds: list[RoundSummary] = []
        tau_sim = float(self.config.tau_sim)
        consecutive_rollbacks = 0
        classes = bank.classes

        for round_idx in range(1, self.config.max_rounds + 1):
            pool_indices = [i for i, sid in enumerate(sample_ids) if assignments[sid].status == "unknown"]
            if not pool_indices:
                break

            labeled_indices = [
                i
                for i, sid in enumerate(sample_ids)
                if assignments[sid].status in ("seed", "auto", "reviewed") and len(assignments[sid].labels) > 0
            ]

            bank_snapshot = bank.snapshot()
            assignments_snapshot = {
                sid: LabelAssignment(
                    sample_id=item.sample_id,
                    labels=list(item.labels),
                    source=item.source,
                    round_idx=item.round_idx,
                    confidence=item.confidence,
                    status=item.status,
                )
                for sid, item in assignments.items()
            }

            scores = self._score_pool(
                bank=bank,
                emb_norm=emb_norm,
                pool_indices=pool_indices,
                labeled_indices=labeled_indices,
                sample_ids=sample_ids,
                assignments=assignments,
            )
            cand_local, cand_preds, cand_confs = self._select_round_candidates(
                scores=scores,
                pool_emb=emb_norm[pool_indices],
                tau_sim=tau_sim,
                classes=classes,
            )

            if len(cand_local) == 0:
                summary = RoundSummary(
                    round_idx=round_idx,
                    accepted_count=0,
                    unknown_count=self._count_status(assignments, "unknown"),
                    review_count=self._count_status(assignments, "review_queue"),
                    audit_error_rate=0.0,
                    rolled_back=False,
                    tau_sim_used=tau_sim,
                    coverage=self._compute_coverage(assignments, n_total),
                )
                rounds.append(summary)
                if session is not None:
                    session.log_round(summary)
                break

            cand_global_indices = [pool_indices[loc] for loc in cand_local]
            clusterer = BloomClusterer(
                min_cluster_size=self.config.min_cluster_size,
                rho=self.config.rho,
                seed=self.config.seed + round_idx,
            )
            high_conf_threshold = min(self.config.tau_max, tau_sim + 0.05)
            filter_res = clusterer.filter_candidates(
                candidate_embeddings=emb_norm[cand_global_indices],
                candidate_preds=cand_preds,
                candidate_confidences=cand_confs,
                num_classes=len(classes),
                high_conf_threshold=high_conf_threshold,
                label_mode=self.label_mode,
            )

            proposed_assignments: list[LabelAssignment] = []
            review_assignments: list[LabelAssignment] = []

            for k, global_idx in enumerate(cand_global_indices):
                sid = sample_ids[global_idx]
                conf = float(cand_confs[k].item())
                if self.label_mode == LabelMode.SINGLE_LABEL:
                    pred_lbls = [classes[int(cand_preds[k].item())]]
                else:
                    pred_lbls = [classes[c_i] for c_i, flag in enumerate(cand_preds[k].tolist()) if flag]

                if bool(filter_res.accepted_mask[k].item()) and pred_lbls:
                    proposed_assignments.append(
                        LabelAssignment(
                            sample_id=sid,
                            labels=pred_lbls,
                            source="auto",
                            round_idx=round_idx,
                            confidence=conf,
                            status="auto",
                        )
                    )
                elif bool(filter_res.review_mask[k].item()):
                    review_assignments.append(
                        LabelAssignment(
                            sample_id=sid,
                            labels=pred_lbls,
                            source="bloom_review",
                            round_idx=round_idx,
                            confidence=conf,
                            status="review_queue",
                        )
                    )

            round_updates = proposed_assignments + review_assignments
            if session is not None and round_updates:
                session.save_assignments(round_idx, round_updates)

            reviewed_list, audit_error_rate = auditor.audit(proposed_assignments, round_idx=round_idx)

            if audit_error_rate > self.config.eps:
                bank.restore(bank_snapshot)
                if session is not None:
                    assignments = session.rollback_to_round(round_idx - 1)
                else:
                    assignments = assignments_snapshot

                consecutive_rollbacks += 1
                summary = RoundSummary(
                    round_idx=round_idx,
                    accepted_count=0,
                    unknown_count=self._count_status(assignments, "unknown"),
                    review_count=self._count_status(assignments, "review_queue"),
                    audit_error_rate=float(audit_error_rate),
                    rolled_back=True,
                    tau_sim_used=tau_sim,
                    coverage=self._compute_coverage(assignments, n_total),
                )
                rounds.append(summary)
                if session is not None:
                    session.log_round(summary)

                tau_sim = min(float(self.config.tau_max), tau_sim + float(self.config.tau_step_up))
                if consecutive_rollbacks >= self.config.max_consecutive_rollbacks:
                    break
                continue

            # Commit accepted, review_queue, and audited assignments.
            consecutive_rollbacks = 0
            for item in round_updates:
                assignments[item.sample_id] = item
            for item in reviewed_list:
                assignments[item.sample_id] = item

            if session is not None and reviewed_list:
                session.save_assignments(round_idx, reviewed_list)

            # Update dynamic prototypes per class from newly committed auto/reviewed samples.
            id_to_global = {sid: idx for idx, sid in enumerate(sample_ids)}
            class_new_indices: dict[str, list[int]] = {c: [] for c in classes}
            committed_map = {item.sample_id: item for item in proposed_assignments}
            for item in reviewed_list:
                committed_map[item.sample_id] = item

            for sid, item in committed_map.items():
                if item.status in ("auto", "reviewed") and item.labels:
                    g_idx = id_to_global[sid]
                    for lbl in item.labels:
                        if lbl in class_new_indices:
                            class_new_indices[lbl].append(g_idx)

            for cls_name, idx_list in class_new_indices.items():
                if idx_list:
                    bank.update_dynamic(cls_name, emb_norm[idx_list])

            accepted_count = sum(
                1 for item in committed_map.values() if item.status in ("auto", "reviewed") and len(item.labels) > 0
            )
            summary = RoundSummary(
                round_idx=round_idx,
                accepted_count=accepted_count,
                unknown_count=self._count_status(assignments, "unknown"),
                review_count=self._count_status(assignments, "review_queue"),
                audit_error_rate=float(audit_error_rate),
                rolled_back=False,
                tau_sim_used=tau_sim,
                coverage=self._compute_coverage(assignments, n_total),
            )
            rounds.append(summary)
            if session is not None:
                session.log_round(summary)

            tau_sim = max(float(self.config.tau_min), tau_sim - float(self.config.tau_step_down))
            new_ratio = accepted_count / max(1, n_total)
            if new_ratio < self.config.delta:
                break

        return {
            "assignments": assignments,
            "rounds": rounds,
            "human_cost": int(auditor.total_human_queries),
            "coverage": self._compute_coverage(assignments, n_total),
        }
