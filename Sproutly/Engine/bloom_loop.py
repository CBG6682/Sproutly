from __future__ import annotations

import math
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
    calibrate_tau_thresholds,
    center_and_normalize_fp32,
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
    # Seeded initial centroid followed by farthest-first prevents duplicate centroids on tight clusters.
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    first_idx = int(torch.randint(0, n_samples, (1,), generator=gen).item())
    chosen = [first_idx]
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
        anchor_seeds: bool = True,
        scoring_mode: Literal["max", "centroid_max"] = "max",
        centroid_weight: float = 0.5,
    ) -> None:
        if max_prototypes_per_class < 0:
            raise ValueError("max_prototypes_per_class must be non-negative.")
        if update_mode not in ("medoid", "ema"):
            raise ValueError(f"Unsupported prototype update_mode: {update_mode}")
        if scoring_mode not in ("max", "centroid_max"):
            raise ValueError(f"Unsupported prototype scoring_mode: {scoring_mode}")
        if not (0.0 <= float(centroid_weight) <= 1.0):
            raise ValueError("centroid_weight must be within [0.0, 1.0].")

        self.max_prototypes_per_class = max_prototypes_per_class
        self.update_mode = update_mode
        self.ema_momentum = ema_momentum
        self.anchor_seeds = bool(anchor_seeds)
        self.scoring_mode = scoring_mode
        self.centroid_weight = float(centroid_weight)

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
        if self.anchor_seeds:
            self._anchor_prototypes = {
                cls_name: torch.stack(vecs, dim=0).clone() for cls_name, vecs in grouped.items()
            }
            self._dynamic_prototypes = {
                cls_name: torch.empty((0, dim), dtype=torch.float32, device=norm_emb.device)
                for cls_name in self._classes
            }
        else:
            self._anchor_prototypes = {
                cls_name: torch.empty((0, dim), dtype=torch.float32, device=norm_emb.device)
                for cls_name in self._classes
            }
            self._dynamic_prototypes = {
                cls_name: torch.stack(vecs, dim=0).clone() for cls_name, vecs in grouped.items()
            }

    def update_dynamic(self, class_name: str, cluster_embeddings: torch.Tensor) -> None:
        """Update bounded dynamic prototypes for a class using medoid or EMA."""
        if (
            self.max_prototypes_per_class <= 0
            or class_name not in self._dynamic_prototypes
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
            if existing.shape[0] < self.max_prototypes_per_class and (
                self.anchor_seeds or float(sims[best_idx].item()) < 0.95
            ):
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
        if anchors.shape[0] == 0:
            return dynamic
        if dynamic.shape[0] == 0:
            return anchors
        return torch.cat([anchors, dynamic], dim=0)

    def compute_class_scores(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Compute per-class prototype similarity scores [N, C] in FP32."""
        if not self._classes:
            raise RuntimeError("PrototypeBank has not been initialized with anchor seeds.")
        if embeddings.shape[0] == 0:
            return torch.empty((0, len(self._classes)), dtype=torch.float32, device=embeddings.device)

        w = min(1.0, max(0.0, float(self.centroid_weight)))
        per_class_scores: list[torch.Tensor] = []
        for cls_name in self._classes:
            protos = self.get_class_prototypes(cls_name).to(embeddings.device)
            sims = cosine_prototype_scores(embeddings, protos)  # [N, P_c]
            max_sim = sims.max(dim=1).values
            if self.scoring_mode == "centroid_max" and protos.shape[0] > 1:
                centroid = l2_normalize_fp32(protos.mean(dim=0, keepdim=True))  # [1, D]
                cent_sim = cosine_prototype_scores(embeddings, centroid).squeeze(1)  # [N]
                per_class_scores.append((1.0 - w) * max_sim + w * cent_sim)
            else:
                per_class_scores.append(max_sim)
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
        l2_reg: float = 0.5,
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
        sample_weights: Sequence[float] | torch.Tensor | None = None,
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

        weights_tensor: torch.Tensor | None = None
        if sample_weights is not None:
            weights_tensor = torch.as_tensor(sample_weights, dtype=torch.float32, device=embeddings.device)
            if weights_tensor.ndim != 1 or weights_tensor.shape[0] != embeddings.shape[0]:
                raise ValueError(
                    f"sample_weights must have shape [{embeddings.shape[0]}], got {tuple(weights_tensor.shape)}."
                )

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
            w_train = weights_tensor[valid_indices] if weights_tensor is not None else None
            return self._fit_single_label(x_train, y_train, n_classes, sample_weights=w_train)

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
        w_train = weights_tensor[valid_indices] if weights_tensor is not None else None
        return self._fit_multi_label(x_train, y_mat, n_classes, sample_weights=w_train)

    def _fit_single_label(
        self,
        x_train: torch.Tensor,
        y_train: torch.Tensor,
        n_classes: int,
        sample_weights: torch.Tensor | None = None,
    ) -> bool:
        if _has_sklearn():
            from sklearn.linear_model import LogisticRegression

            c_val = 1.0 / max(float(self.l2_reg), 1e-6)
            clf = LogisticRegression(C=c_val, max_iter=self.max_iter, random_state=self.seed)
            w_np = sample_weights.detach().cpu().numpy() if sample_weights is not None else None
            clf.fit(x_train.detach().cpu().numpy(), y_train.detach().cpu().numpy(), sample_weight=w_np)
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
            if sample_weights is not None:
                losses = F.cross_entropy(logits, y_train, reduction="none")
                loss = (losses * sample_weights).sum() / sample_weights.sum().clamp_min(1e-8)
            else:
                loss = F.cross_entropy(logits, y_train)
            loss.backward()
            opt.step()
        linear.eval()
        self._torch_linear = linear
        self._backend = "torch_single"
        self._is_fitted = True
        return True

    def _fit_multi_label(
        self,
        x_train: torch.Tensor,
        y_mat: torch.Tensor,
        n_classes: int,
        sample_weights: torch.Tensor | None = None,
    ) -> bool:
        if _has_sklearn():
            from sklearn.linear_model import LogisticRegression

            c_val = 1.0 / max(float(self.l2_reg), 1e-6)
            x_np = x_train.detach().cpu().numpy()
            y_np = y_mat.detach().cpu().numpy()
            w_np = sample_weights.detach().cpu().numpy() if sample_weights is not None else None
            models: dict[int, Any] = {}
            for c in range(n_classes):
                col = y_np[:, c]
                uniq = np.unique(col)
                if len(uniq) < 2:
                    self._constant_probs[c] = float(uniq[0])
                else:
                    clf = LogisticRegression(C=c_val, max_iter=self.max_iter, random_state=self.seed)
                    clf.fit(x_np, col, sample_weight=w_np)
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
            if sample_weights is not None:
                losses = F.binary_cross_entropy_with_logits(logits, y_mat, reduction="none").mean(dim=1)
                loss = (losses * sample_weights).sum() / sample_weights.sum().clamp_min(1e-8)
            else:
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
        backend: Literal["auto", "hdbscan", "kmeans"] = "auto",
        hdbscan_max_dim: int = 64,
        hdbscan_max_samples: int = 1000,
    ) -> None:
        if min_cluster_size < 1:
            raise ValueError("min_cluster_size must be >= 1.")
        if not 0.0 <= rho <= 1.0:
            raise ValueError("rho must be within [0.0, 1.0].")
        if backend not in ("auto", "hdbscan", "kmeans"):
            raise ValueError(f"Unsupported cluster backend: {backend}")
        if int(hdbscan_max_dim) < 1:
            raise ValueError("hdbscan_max_dim must be >= 1.")
        if int(hdbscan_max_samples) < 2:
            raise ValueError("hdbscan_max_samples must be >= 2.")

        # HDBSCAN requires min_cluster_size >= 2.
        self.min_cluster_size = max(2, int(min_cluster_size))
        self.rho = rho
        self.seed = seed
        self.backend = backend
        self.hdbscan_max_dim = int(hdbscan_max_dim)
        self.hdbscan_max_samples = int(hdbscan_max_samples)

    def _cluster_embeddings(self, embeddings: torch.Tensor, num_classes: int) -> torch.Tensor:
        """Cluster candidate embeddings [N_cand, D] into cluster IDs [N_cand] (torch.int64)."""
        n_cand = embeddings.shape[0]
        if n_cand == 0:
            return torch.empty(0, dtype=torch.int64, device=embeddings.device)
        dim = embeddings.shape[1]
        norm_emb = l2_normalize_fp32(embeddings)

        use_hdbscan = _has_hdbscan() and (
            self.backend == "hdbscan"
            or (
                self.backend == "auto"
                and dim <= self.hdbscan_max_dim
                and n_cand <= self.hdbscan_max_samples
            )
        )
        if use_hdbscan:
            import hdbscan

            clusterer = hdbscan.HDBSCAN(min_cluster_size=self.min_cluster_size, metric="euclidean")
            # Cython HDBSCAN expects float64 input buffers on several Colab/platform builds.
            emb_f64 = norm_emb.detach().cpu().numpy().astype(np.float64, copy=False)
            raw_ids = clusterer.fit_predict(emb_f64)
            noise_ratio = float(np.mean(raw_ids < 0))
            n_found_clusters = len({int(c) for c in raw_ids if c >= 0})
            min_expected = 2 if (num_classes >= 2 and n_cand >= 2 * self.min_cluster_size) else 1
            if np.any(raw_ids >= 0) and noise_ratio <= 0.50 and n_found_clusters >= min_expected:
                return torch.tensor(raw_ids, dtype=torch.int64, device=embeddings.device)

        min_k = 2 if (num_classes >= 2 and n_cand >= 2) else 1
        n_clusters = min(
            n_cand,
            max(min_k, min(n_cand // self.min_cluster_size, max(2, num_classes * 2))),
        )
        if _has_sklearn():
            emb_np = norm_emb.detach().cpu().numpy()
            if n_cand > 2000:
                from sklearn.cluster import MiniBatchKMeans

                km = MiniBatchKMeans(
                    n_clusters=n_clusters,
                    n_init=3,
                    batch_size=1024,
                    random_state=self.seed,
                )
            else:
                from sklearn.cluster import KMeans

                km = KMeans(n_clusters=n_clusters, n_init="auto", random_state=self.seed)
            raw_ids = km.fit_predict(emb_np)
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

                inter = (preds_mat & mode_vec.unsqueeze(0)).sum(dim=1).float()
                union = (preds_mat | mode_vec.unsqueeze(0)).sum(dim=1).float()
                jaccard = torch.where(
                    union > 0.0,
                    inter / union.clamp_min(1.0),
                    torch.zeros_like(union),
                )
                purity = float(jaccard.mean().item())
                purities[cid] = purity

                if purity >= self.rho:
                    agree_mask = jaccard >= self.rho
                    local_indices = torch.nonzero(in_cluster, as_tuple=False).squeeze(-1)
                    accepted[local_indices[agree_mask]] = True
                    review[local_indices[~agree_mask]] = True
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
        proto_scores = bank.compute_class_scores(pool_emb).clamp(0.0, 1.0)

        weight = min(1.0, max(0.0, float(self.config.probe_weight)))
        if (
            self.config.use_secondary_probe
            and weight > 0.0
            and len(labeled_indices) >= 2
            and len(bank.classes) >= 2
        ):
            min_samples = max(1, int(getattr(self.config, "probe_min_samples_per_class", 1)))
            cls_counts: dict[str, int] = {c: 0 for c in bank.classes}
            for idx in labeled_indices:
                lbls = assignments[sample_ids[idx]].labels
                if self.label_mode == LabelMode.SINGLE_LABEL:
                    if lbls and lbls[0] in cls_counts:
                        cls_counts[lbls[0]] += 1
                else:
                    for lb in set(lbls):
                        if lb in cls_counts:
                            cls_counts[lb] += 1

            if sum(1 for cnt in cls_counts.values() if cnt >= min_samples) < 2:
                return proto_scores

            probe = SecondaryLinearProbe(label_mode=self.label_mode, seed=self.config.seed)
            train_labels = [assignments[sample_ids[idx]].labels for idx in labeled_indices]
            sample_weights = [
                1.0 if assignments[sample_ids[idx]].status in ("seed", "reviewed") else 0.5
                for idx in labeled_indices
            ]
            if probe.fit(
                emb_norm[labeled_indices],
                train_labels,
                bank.classes,
                sample_weights=sample_weights,
            ):
                probe_probs = probe.predict_proba(pool_emb)
                if probe_probs is not None:
                    probe_mode = str(getattr(self.config, "probe_mode", "blend"))
                    if probe_mode == "calibrated_blend":
                        num_classes = len(bank.classes)
                        if self.label_mode == LabelMode.SINGLE_LABEL and num_classes >= 2:
                            inv_c = 1.0 / float(num_classes)
                            cal_p = torch.sqrt(
                                ((probe_probs.float() - inv_c) / max(1.0 - inv_c, 1e-6)).clamp(0.0, 1.0)
                            )
                        else:
                            cal_p = probe_probs.float().clamp(0.0, 1.0)
                        return (1.0 - weight) * proto_scores + weight * cal_p
                    if probe_mode == "gate":
                        if self.label_mode == LabelMode.SINGLE_LABEL:
                            probe_argmax = torch.argmax(probe_probs, dim=-1, keepdim=True)
                            proto_argmax = torch.argmax(proto_scores, dim=-1, keepdim=True)
                            agree = (probe_argmax == proto_argmax).float()
                            return proto_scores * ((1.0 - weight) + weight * agree)
                        cal_p = probe_probs.float().clamp(0.0, 1.0)
                        return proto_scores * ((1.0 - weight) + weight * cal_p)
                    return (1.0 - weight) * proto_scores + weight * probe_probs.clamp(0.0, 1.0)
        return proto_scores

    def _select_round_candidates(
        self,
        scores: torch.Tensor,
        pool_emb: torch.Tensor,
        tau_sim: float,
        classes: Sequence[str],
        tau_margin: float | None = None,
    ) -> tuple[list[int], torch.Tensor, torch.Tensor]:
        """Return (local_pool_indices, preds_for_clusterer, confidences_for_candidates)."""
        eff_margin = float(self.config.tau_margin if tau_margin is None else tau_margin)
        if self.label_mode == LabelMode.SINGLE_LABEL:
            accepted_mask, pred_class, confidence = select_candidates_single_label(
                scores, tau_sim=tau_sim, tau_margin=eff_margin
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
            tau_margin=eff_margin,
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

    def step_round(
        self,
        round_idx: int,
        embeddings: torch.Tensor,
        sample_ids: Sequence[str],
        bank: PrototypeBank,
        assignments: dict[str, LabelAssignment],
        current_tau_sim: float,
        auditor: BaseAuditor,
        consecutive_rollbacks: int = 0,
        session_store: SessionStore | None = None,
        session_id: str | None = None,
        effective_tau_margin: float | None = None,
    ) -> dict[str, Any]:
        """Execute one Bloom round (score, cluster/filter, audit, rollback/commit, prototype update)."""
        n_total = len(sample_ids)
        if embeddings.ndim != 2 or embeddings.shape[0] != n_total:
            raise ValueError(
                f"embeddings must have shape [{n_total}, D], got {tuple(embeddings.shape)}."
            )

        emb_norm = l2_normalize_fp32(embeddings)
        work_assignments = dict(assignments)
        classes = bank.classes
        tau_sim = float(current_tau_sim)

        pool_indices = [
            i
            for i, sid in enumerate(sample_ids)
            if work_assignments[sid].status in ("unknown", "review_queue")
        ]
        if not pool_indices:
            summary = RoundSummary(
                round_idx=round_idx,
                accepted_count=0,
                unknown_count=self._count_status(work_assignments, "unknown"),
                review_count=self._count_status(work_assignments, "review_queue"),
                audit_error_rate=0.0,
                rolled_back=False,
                tau_sim_used=tau_sim,
                coverage=self._compute_coverage(work_assignments, n_total),
            )
            return {
                "summary": summary,
                "assignments": work_assignments,
                "next_tau_sim": tau_sim,
                "consecutive_rollbacks": consecutive_rollbacks,
                "rolled_back": False,
                "new_accepted": 0,
                "audit_reviewed": 0,
                "should_stop": True,
                "stop_reason": "pool_exhausted",
            }

        labeled_indices = [
            i
            for i, sid in enumerate(sample_ids)
            if work_assignments[sid].status in ("seed", "auto", "reviewed")
            and len(work_assignments[sid].labels) > 0
        ]

        bank_snapshot = bank.snapshot()
        assignments_snapshot = {
            sid: LabelAssignment(
                sample_id=item.sample_id,
                labels=list(item.labels),
                source=item.source,
                round_idx=item.round_idx,
                confidence=max(0.0, min(1.0, float(item.confidence))),
                status=item.status,
            )
            for sid, item in work_assignments.items()
        }

        scores = self._score_pool(
            bank=bank,
            emb_norm=emb_norm,
            pool_indices=pool_indices,
            labeled_indices=labeled_indices,
            sample_ids=sample_ids,
            assignments=work_assignments,
        )
        cand_local, cand_preds, cand_confs = self._select_round_candidates(
            scores=scores,
            pool_emb=emb_norm[pool_indices],
            tau_sim=tau_sim,
            classes=classes,
            tau_margin=effective_tau_margin,
        )

        if len(cand_local) == 0:
            next_tau_sim = max(
                float(self.config.tau_min),
                tau_sim - float(self.config.tau_step_down),
            )
            can_lower = tau_sim > float(self.config.tau_min) and next_tau_sim < tau_sim
            summary = RoundSummary(
                round_idx=round_idx,
                accepted_count=0,
                unknown_count=self._count_status(work_assignments, "unknown"),
                review_count=self._count_status(work_assignments, "review_queue"),
                audit_error_rate=0.0,
                rolled_back=False,
                tau_sim_used=tau_sim,
                coverage=self._compute_coverage(work_assignments, n_total),
            )
            if session_store is not None:
                session_store.log_round(summary, session_id=session_id)
            return {
                "summary": summary,
                "assignments": work_assignments,
                "next_tau_sim": next_tau_sim,
                "consecutive_rollbacks": consecutive_rollbacks,
                "rolled_back": False,
                "new_accepted": 0,
                "audit_reviewed": 0,
                "should_stop": not can_lower,
                "stop_reason": None if can_lower else "no_candidates_at_tau_min",
            }

        cand_global_indices = [pool_indices[loc] for loc in cand_local]
        clusterer = BloomClusterer(
            min_cluster_size=self.config.min_cluster_size,
            rho=self.config.rho,
            seed=self.config.seed + round_idx,
            backend=self.config.cluster_backend,
            hdbscan_max_dim=self.config.hdbscan_max_dim,
            hdbscan_max_samples=self.config.hdbscan_max_samples,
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
            conf = max(0.0, min(1.0, float(cand_confs[k].item())))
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
        if session_store is not None:
            session_store.save_assignments(round_idx, round_updates, session_id=session_id)

        audit_ratio = float(getattr(self.config, "audit_ratio", 1.0))
        if proposed_assignments and 0.0 < audit_ratio < 1.0 and hasattr(auditor, "sample_size"):
            orig_sample_size = auditor.sample_size
            try:
                auditor.sample_size = min(
                    int(orig_sample_size),
                    max(1, math.ceil(len(proposed_assignments) * audit_ratio)),
                )
                reviewed_list, raw_error_rate = auditor.audit(proposed_assignments, round_idx=round_idx)
            finally:
                auditor.sample_size = orig_sample_size
        else:
            reviewed_list, raw_error_rate = auditor.audit(proposed_assignments, round_idx=round_idx)
        audit_error_rate = max(0.0, min(1.0, float(raw_error_rate)))

        if audit_error_rate > self.config.eps:
            bank.restore(bank_snapshot)
            if session_store is not None:
                work_assignments = session_store.rollback_to_round(
                    round_idx - 1,
                    session_id=session_id,
                )
            else:
                work_assignments = assignments_snapshot

            # Preserve human/oracle-reviewed labels even when auto-proposals are rolled back.
            kept_reviewed = [
                LabelAssignment(
                    sample_id=item.sample_id,
                    labels=list(item.labels),
                    source=item.source,
                    round_idx=round_idx,
                    confidence=max(0.0, min(1.0, float(item.confidence))),
                    status=item.status,
                )
                for item in reviewed_list
                if item.status == "reviewed" and len(item.labels) > 0
            ]
            for item in kept_reviewed:
                work_assignments[item.sample_id] = item
            if session_store is not None and kept_reviewed:
                session_store.save_assignments(round_idx, kept_reviewed, session_id=session_id)
            if kept_reviewed:
                id_to_global = {sid: idx for idx, sid in enumerate(sample_ids)}
                classes_set = set(classes)
                reviewed_class_indices: dict[str, list[int]] = {}
                for item in kept_reviewed:
                    g_idx = id_to_global.get(item.sample_id)
                    if g_idx is None:
                        continue
                    for lbl in item.labels:
                        if lbl in classes_set:
                            reviewed_class_indices.setdefault(lbl, []).append(g_idx)
                for cls_name, idx_list in sorted(reviewed_class_indices.items()):
                    if idx_list:
                        bank.update_dynamic(cls_name, emb_norm[idx_list])

            new_rollbacks = consecutive_rollbacks + 1
            next_tau_sim = min(
                float(self.config.tau_max),
                tau_sim + float(self.config.tau_step_up),
            )
            should_stop = new_rollbacks >= self.config.max_consecutive_rollbacks
            summary = RoundSummary(
                round_idx=round_idx,
                accepted_count=0,
                unknown_count=self._count_status(work_assignments, "unknown"),
                review_count=self._count_status(work_assignments, "review_queue"),
                audit_error_rate=audit_error_rate,
                rolled_back=True,
                tau_sim_used=tau_sim,
                coverage=self._compute_coverage(work_assignments, n_total),
            )
            if session_store is not None:
                session_store.log_round(summary, session_id=session_id)
            return {
                "summary": summary,
                "assignments": work_assignments,
                "next_tau_sim": next_tau_sim,
                "consecutive_rollbacks": new_rollbacks,
                "rolled_back": True,
                "new_accepted": 0,
                "audit_reviewed": len(kept_reviewed),
                "should_stop": should_stop,
                "stop_reason": "max_consecutive_rollbacks" if should_stop else None,
            }

        # Commit accepted, review_queue, and audited assignments.
        for item in round_updates:
            work_assignments[item.sample_id] = item
        sanitized_reviewed = [
            LabelAssignment(
                sample_id=item.sample_id,
                labels=list(item.labels),
                source=item.source,
                round_idx=item.round_idx,
                confidence=max(0.0, min(1.0, float(item.confidence))),
                status=item.status,
            )
            for item in reviewed_list
        ]
        for item in sanitized_reviewed:
            work_assignments[item.sample_id] = item

        if session_store is not None and sanitized_reviewed:
            session_store.save_assignments(round_idx, sanitized_reviewed, session_id=session_id)

        # Update dynamic prototypes per (class, cluster_id) to preserve intra-class sub-clusters.
        id_to_global = {sid: idx for idx, sid in enumerate(sample_ids)}
        sid_to_cid = {
            sample_ids[cand_global_indices[k]]: int(filter_res.cluster_ids[k].item())
            for k in range(len(cand_global_indices))
        }
        committed_map = {item.sample_id: item for item in proposed_assignments}
        for item in sanitized_reviewed:
            committed_map[item.sample_id] = item

        classes_set = set(classes)
        cluster_class_indices: dict[tuple[str, int], list[int]] = {}
        for sid, item in committed_map.items():
            if item.status in ("auto", "reviewed") and item.labels:
                g_idx = id_to_global[sid]
                cid = sid_to_cid.get(sid, -1)
                for lbl in item.labels:
                    if lbl in classes_set:
                        cluster_class_indices.setdefault((lbl, cid), []).append(g_idx)

        for (cls_name, _cid), idx_list in sorted(cluster_class_indices.items()):
            if idx_list:
                bank.update_dynamic(cls_name, emb_norm[idx_list])

        accepted_count = sum(
            1
            for item in committed_map.values()
            if item.status in ("auto", "reviewed") and len(item.labels) > 0
        )
        audit_reviewed_count = sum(
            1
            for item in sanitized_reviewed
            if item.status == "reviewed" and len(item.labels) > 0
        )
        summary = RoundSummary(
            round_idx=round_idx,
            accepted_count=accepted_count,
            unknown_count=self._count_status(work_assignments, "unknown"),
            review_count=self._count_status(work_assignments, "review_queue"),
            audit_error_rate=audit_error_rate,
            rolled_back=False,
            tau_sim_used=tau_sim,
            coverage=self._compute_coverage(work_assignments, n_total),
        )
        if session_store is not None:
            session_store.log_round(summary, session_id=session_id)

        next_tau_sim = max(
            float(self.config.tau_min),
            tau_sim - float(self.config.tau_step_down),
        )
        remaining_pool = any(
            work_assignments[sid].status in ("unknown", "review_queue")
            for sid in sample_ids
        )
        new_ratio = accepted_count / max(1, n_total)
        can_lower_more = tau_sim > float(self.config.tau_min) and next_tau_sim < tau_sim
        if not remaining_pool:
            should_stop = True
            stop_reason: str | None = "pool_exhausted"
        elif new_ratio < self.config.delta and not can_lower_more:
            should_stop = True
            stop_reason = "delta_convergence"
        else:
            should_stop = False
            stop_reason = None

        return {
            "summary": summary,
            "assignments": work_assignments,
            "next_tau_sim": next_tau_sim,
            "consecutive_rollbacks": 0,
            "rolled_back": False,
            "new_accepted": accepted_count,
            "audit_reviewed": audit_reviewed_count,
            "should_stop": should_stop,
            "stop_reason": stop_reason,
        }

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
                "calibrated_tau_sim": float(self.config.tau_sim),
                "calibrated_tau_margin": float(self.config.tau_margin),
                "embedding_center": None,
                "final_tau_sim": float(self.config.tau_sim),
            }

        used_center: torch.Tensor | None = None
        if getattr(self.config, "center_embeddings", False):
            emb_norm, used_center = center_and_normalize_fp32(embeddings)
        else:
            emb_norm = l2_normalize_fp32(embeddings)

        bank = PrototypeBank(
            max_prototypes_per_class=self.config.max_prototypes_per_class,
            update_mode=self.config.prototype_update_mode,
            ema_momentum=self.config.ema_momentum,
            anchor_seeds=self.config.anchor_seeds,
            scoring_mode=self.config.scoring_mode,
            centroid_weight=self.config.centroid_weight,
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

        init_tau_sim = float(self.config.tau_sim)
        eff_tau_margin = float(self.config.tau_margin)
        if getattr(self.config, "auto_calibrate_tau", False):
            unlabeled_indices = [
                i
                for i, sid in enumerate(sample_ids)
                if assignments[sid].status in ("unknown", "review_queue")
            ]
            if unlabeled_indices:
                init_scores = bank.compute_class_scores(emb_norm[unlabeled_indices]).clamp(0.0, 1.0)
                init_tau_sim, eff_tau_margin = calibrate_tau_thresholds(
                    init_scores,
                    tau_min=float(self.config.tau_min),
                    tau_max=float(self.config.tau_max),
                    target_quantile=float(self.config.calibrate_quantile),
                    tau_margin=float(self.config.tau_margin),
                    label_mode=self.label_mode.value,
                )

        rounds: list[RoundSummary] = []
        tau_sim = float(init_tau_sim)
        consecutive_rollbacks = 0

        for round_idx in range(1, self.config.max_rounds + 1):
            has_pool = any(
                assignments[sid].status in ("unknown", "review_queue")
                for sid in sample_ids
            )
            if not has_pool:
                break

            step_res = self.step_round(
                round_idx=round_idx,
                embeddings=emb_norm,
                sample_ids=sample_ids,
                bank=bank,
                assignments=assignments,
                current_tau_sim=tau_sim,
                auditor=auditor,
                consecutive_rollbacks=consecutive_rollbacks,
                session_store=session,
                effective_tau_margin=eff_tau_margin,
            )
            assignments = step_res["assignments"]
            rounds.append(step_res["summary"])
            tau_sim = float(step_res["next_tau_sim"])
            consecutive_rollbacks = int(step_res["consecutive_rollbacks"])
            if step_res["should_stop"]:
                break

        return {
            "assignments": assignments,
            "rounds": rounds,
            "human_cost": int(auditor.total_human_queries),
            "coverage": self._compute_coverage(assignments, n_total),
            "calibrated_tau_sim": float(init_tau_sim),
            "calibrated_tau_margin": float(eff_tau_margin),
            "embedding_center": used_center,
            "final_tau_sim": float(tau_sim),
        }
