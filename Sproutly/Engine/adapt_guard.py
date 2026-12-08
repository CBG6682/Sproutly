from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import torch

from Sproutly.Core.schemas import AdaptConfig, AdaptGuardConfig
from Sproutly.Modules.bloom_ops import effective_rank_fp32, l2_normalize_fp32


@dataclass
class GuardMetrics:
    """Diagnostic metrics and pass/fail decision returned by AdaptGuard."""

    knn_stability: float
    silhouette_score: float
    effective_rank: float
    loso_accuracy: float | None
    passed: bool
    reasons: list[str] = field(default_factory=list)


def _to_fp32_2d(embeddings: torch.Tensor, name: str) -> torch.Tensor:
    """Validate 2D embedding tensor and detach as CPU float32."""
    if embeddings.ndim != 2:
        raise ValueError(f"{name} must be a 2D tensor [N, D], got shape {tuple(embeddings.shape)}.")
    return embeddings.detach().to(device="cpu", dtype=torch.float32)


def _subsample_indices(n_samples: int, max_samples: int, seed: int) -> torch.Tensor:
    """Return deterministic subsampled row indices in [0, n_samples)."""
    if n_samples <= max_samples:
        return torch.arange(n_samples, dtype=torch.long)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    perm = torch.randperm(n_samples, generator=generator)
    return perm[:max_samples].sort().values


def _kmeans_labels_fp32(
    embeddings: torch.Tensor,
    n_clusters: int,
    seed: int,
    max_iter: int = 20,
    n_init: int = 5,
) -> torch.Tensor:
    """Cluster normalized [M, D] FP32 embeddings deterministically with multi-init K-Means."""
    n_samples = embeddings.shape[0]
    if n_samples == 0 or n_clusters <= 1:
        return torch.zeros(n_samples, dtype=torch.long)

    k = min(n_clusters, n_samples)
    best_labels = torch.zeros(n_samples, dtype=torch.long)
    best_inertia = float("inf")

    for restart in range(max(1, n_init)):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed + restart)
        init_idx = torch.randperm(n_samples, generator=generator)[:k]
        centroids = embeddings[init_idx].clone()

        labels = torch.zeros(n_samples, dtype=torch.long)
        for _ in range(max_iter):
            dists = torch.cdist(embeddings, centroids, p=2)
            new_labels = dists.argmin(dim=1)
            if torch.equal(new_labels, labels):
                break
            labels = new_labels

            for cid in range(k):
                mask = labels == cid
                if mask.any():
                    centroids[cid] = l2_normalize_fp32(
                        embeddings[mask].mean(dim=0, keepdim=True)
                    ).squeeze(0)

        inertia = float(((embeddings - centroids[labels]) ** 2).sum().item())
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.clone()

    return best_labels


def _silhouette_score_fp32(embeddings: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute mean silhouette score on [M, D] FP32 embeddings without external deps."""
    n_samples = embeddings.shape[0]
    unique_labels = torch.unique(labels)
    n_clusters = int(unique_labels.numel())
    if n_samples < 3 or n_clusters < 2 or n_clusters >= n_samples:
        return 0.0

    dist = torch.cdist(embeddings, embeddings, p=2)

    # Map arbitrary label values to contiguous 0..K-1 cluster indices
    cluster_ids = torch.empty_like(labels)
    for idx, val in enumerate(unique_labels):
        cluster_ids[labels == val] = idx

    counts = torch.bincount(cluster_ids, minlength=n_clusters).to(torch.float32)
    one_hot = torch.nn.functional.one_hot(cluster_ids, num_classes=n_clusters).to(torch.float32)

    # dist_to_cluster[i, c] = sum of distances from sample i to members of cluster c
    dist_to_cluster = dist @ one_hot
    own_counts = counts[cluster_ids]
    own_sum = dist_to_cluster[torch.arange(n_samples), cluster_ids]
    intra = torch.where(
        own_counts > 1.0,
        own_sum / (own_counts - 1.0).clamp_min(1.0),
        torch.zeros(n_samples, dtype=torch.float32),
    )

    mean_to_cluster = dist_to_cluster / counts.unsqueeze(0).clamp_min(1.0)
    own_mask = one_hot.bool()
    empty_mask = (counts == 0).unsqueeze(0).expand_as(mean_to_cluster)
    mean_to_cluster = mean_to_cluster.masked_fill(own_mask | empty_mask, float("inf"))
    nearest_inter = mean_to_cluster.min(dim=1).values

    denom = torch.maximum(intra, nearest_inter)
    scores = torch.where(
        (denom > 1e-12) & (own_counts > 1.0),
        (nearest_inter - intra) / denom.clamp_min(1e-12),
        torch.zeros(n_samples, dtype=torch.float32),
    )
    return float(scores.mean().item())


def _compute_knn_stability(
    before_norm: torch.Tensor,
    after_norm: torch.Tensor,
    knn_k: int,
    max_samples: int,
    seed: int,
) -> float:
    """Compute average top-k neighbor Jaccard overlap between two [N, D] spaces."""
    n_samples = before_norm.shape[0]
    if n_samples <= 1 or knn_k <= 0:
        return 1.0

    idx = _subsample_indices(n_samples, max_samples, seed)
    b_sub = before_norm[idx]
    a_sub = after_norm[idx]
    m_samples = b_sub.shape[0]
    k_eff = min(knn_k, m_samples - 1)
    if k_eff <= 0:
        return 1.0

    sim_b = b_sub @ b_sub.T
    sim_a = a_sub @ a_sub.T
    diag = torch.arange(m_samples)
    sim_b[diag, diag] = -float("inf")
    sim_a[diag, diag] = -float("inf")

    nbrs_b = sim_b.topk(k_eff, dim=1).indices
    nbrs_a = sim_a.topk(k_eff, dim=1).indices

    # Vectorized overlap check across [M, k_eff, 1] == [M, 1, k_eff]
    inter = (nbrs_b.unsqueeze(2) == nbrs_a.unsqueeze(1)).any(dim=2).sum(dim=1).to(torch.float32)
    union = (2.0 * float(k_eff)) - inter
    jaccard = inter / union.clamp_min(1.0)
    return float(jaccard.mean().item())


def _normalize_label_key(label: Any) -> Any:
    """Convert single or multi-label targets to a hashable comparison key."""
    if isinstance(label, (list, tuple, set, frozenset)):
        return tuple(sorted(str(item) for item in label))
    return str(label)


def _compute_loso_accuracy(seed_emb: torch.Tensor, seed_labels: Sequence[Any]) -> float | None:
    """Evaluate leave-one-seed-out 1-NN cosine accuracy on [M, D] seed embeddings."""
    m_seeds = seed_emb.shape[0]
    if m_seeds < 2:
        return None

    keys = [_normalize_label_key(lbl) for lbl in seed_labels]
    counts = Counter(keys)
    # Require at least 2 classes and at least 1 class with >= 2 seeds so LOSO is well-defined.
    if len(counts) < 2 or max(counts.values()) < 2:
        return None

    sim = seed_emb @ seed_emb.T
    diag = torch.arange(m_seeds)
    sim[diag, diag] = -float("inf")
    nn_indices = sim.argmax(dim=1).tolist()

    correct = sum(1 for i, j in enumerate(nn_indices) if keys[i] == keys[j])
    return float(correct) / float(m_seeds)


class AdaptGuard:
    """Two-tier quality guard to detect representation collapse after LoRA adaptation."""

    def __init__(
        self,
        adapt_cfg: AdaptConfig | AdaptGuardConfig | None = None,
        *,
        max_silhouette_samples: int = 2048,
        knn_k: int = 10,
        min_knn_stability: float = 0.45,
        max_silhouette_drop: float = 0.05,
        min_effective_rank_ratio: float = 0.50,
        max_loso_drop: float = 0.05,
        seed: int = 42,
    ) -> None:
        if isinstance(adapt_cfg, AdaptConfig):
            guard_cfg = adapt_cfg.guard
            self.seed = adapt_cfg.training.seed
        elif isinstance(adapt_cfg, AdaptGuardConfig):
            guard_cfg = adapt_cfg
            self.seed = seed
        else:
            guard_cfg = None
            self.seed = seed

        if guard_cfg is not None:
            self.max_silhouette_samples = guard_cfg.max_silhouette_samples
            self.knn_k = guard_cfg.knn_k
            self.min_knn_stability = guard_cfg.min_knn_stability
            self.max_silhouette_drop = guard_cfg.max_silhouette_drop
            self.min_effective_rank_ratio = guard_cfg.min_effective_rank_ratio
            self.max_loso_drop = guard_cfg.max_loso_drop
        else:
            self.max_silhouette_samples = max_silhouette_samples
            self.knn_k = knn_k
            self.min_knn_stability = min_knn_stability
            self.max_silhouette_drop = max_silhouette_drop
            self.min_effective_rank_ratio = min_effective_rank_ratio
            self.max_loso_drop = max_loso_drop

    def evaluate(
        self,
        before_emb: torch.Tensor,
        after_emb: torch.Tensor,
        seed_indices: Sequence[int] | None = None,
        seed_labels: Sequence[Any] | None = None,
    ) -> GuardMetrics:
        """Compare [N, D] embeddings before and after adaptation and return GuardMetrics."""
        before_fp32 = _to_fp32_2d(before_emb, "before_emb")
        after_fp32 = _to_fp32_2d(after_emb, "after_emb")

        if before_fp32.shape[0] != after_fp32.shape[0]:
            raise ValueError(
                f"Sample count mismatch: before_emb has {before_fp32.shape[0]}, "
                f"after_emb has {after_fp32.shape[0]}."
            )

        n_samples = before_fp32.shape[0]
        reasons: list[str] = []

        if not torch.isfinite(before_fp32).all():
            raise ValueError("before_emb contains NaN or Inf values.")
        if not torch.isfinite(after_fp32).all():
            return GuardMetrics(
                knn_stability=0.0,
                silhouette_score=0.0,
                effective_rank=0.0,
                loso_accuracy=None,
                passed=False,
                reasons=["Adapted embeddings contain NaN or Inf values."],
            )

        if n_samples == 0:
            return GuardMetrics(
                knn_stability=1.0,
                silhouette_score=0.0,
                effective_rank=0.0,
                loso_accuracy=None,
                passed=True,
                reasons=[],
            )

        before_norm = l2_normalize_fp32(before_fp32)
        after_norm = l2_normalize_fp32(after_fp32)

        # Tier 1a: Effective rank collapse check
        rank_before = effective_rank_fp32(before_norm)
        rank_after = effective_rank_fp32(after_norm)
        if rank_before > 1e-6:
            rank_ratio = rank_after / rank_before
            if rank_ratio < self.min_effective_rank_ratio:
                reasons.append(
                    f"Effective rank dropped below threshold: {rank_after:.3f} vs "
                    f"baseline {rank_before:.3f} (ratio={rank_ratio:.3f} < {self.min_effective_rank_ratio:.3f})."
                )
        if n_samples >= 2 and rank_before > 1.5 and rank_after <= 1.05:
            reasons.append(
                f"Severe representation collapse detected: effective_rank={rank_after:.3f}."
            )

        # Tier 1b: kNN neighborhood stability
        knn_stability = _compute_knn_stability(
            before_norm,
            after_norm,
            knn_k=self.knn_k,
            max_samples=self.max_silhouette_samples,
            seed=self.seed,
        )
        if n_samples > 1 and knn_stability < self.min_knn_stability:
            reasons.append(
                f"kNN neighborhood stability {knn_stability:.3f} is below "
                f"minimum {self.min_knn_stability:.3f}."
            )

        # Tier 1c: Subsampled unsupervised silhouette score
        sub_idx = _subsample_indices(n_samples, self.max_silhouette_samples, self.seed)
        b_sub = before_norm[sub_idx]
        a_sub = after_norm[sub_idx]
        m_sub = b_sub.shape[0]
        if m_sub >= 3:
            n_clusters = min(max(2, int(round(math.sqrt(m_sub)))), 10, m_sub - 1)
            b_clusters = _kmeans_labels_fp32(b_sub, n_clusters=n_clusters, seed=self.seed)
            a_clusters = _kmeans_labels_fp32(a_sub, n_clusters=n_clusters, seed=self.seed)
            sil_before = _silhouette_score_fp32(b_sub, b_clusters)
            sil_after = _silhouette_score_fp32(a_sub, a_clusters)
            if (sil_before - sil_after) > self.max_silhouette_drop:
                reasons.append(
                    f"Subsampled silhouette dropped by {sil_before - sil_after:.3f} "
                    f"(before={sil_before:.3f}, after={sil_after:.3f}, max_drop={self.max_silhouette_drop:.3f})."
                )
        else:
            sil_after = 0.0

        # Tier 2: Seed Leave-One-Seed-Out (LOSO) accuracy
        loso_after: float | None = None
        if seed_indices is not None and seed_labels is not None:
            if len(seed_indices) != len(seed_labels):
                raise ValueError(
                    f"seed_indices length ({len(seed_indices)}) must match "
                    f"seed_labels length ({len(seed_labels)})."
                )
            if len(seed_indices) >= 2:
                idx_tensor = torch.as_tensor(list(seed_indices), dtype=torch.long)
                loso_before = _compute_loso_accuracy(before_norm[idx_tensor], seed_labels)
                loso_after = _compute_loso_accuracy(after_norm[idx_tensor], seed_labels)
                if loso_before is not None and loso_after is not None:
                    if (loso_before - loso_after) > self.max_loso_drop:
                        reasons.append(
                            f"Seed LOSO accuracy dropped by {loso_before - loso_after:.3f} "
                            f"(before={loso_before:.3f}, after={loso_after:.3f}, max_drop={self.max_loso_drop:.3f})."
                        )

        # Deduplicate reasons while preserving order
        unique_reasons = list(dict.fromkeys(reasons))
        return GuardMetrics(
            knn_stability=knn_stability,
            silhouette_score=sil_after,
            effective_rank=rank_after,
            loso_accuracy=loso_after,
            passed=len(unique_reasons) == 0,
            reasons=unique_reasons,
        )
