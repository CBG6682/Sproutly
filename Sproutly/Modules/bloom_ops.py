from __future__ import annotations

import torch


def l2_normalize_fp32(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """L2-normalize tensor along the last dimension in FP32.

    Args:
        x: Input tensor of shape [..., D] in any floating dtype.
        eps: Minimum norm floor to prevent division by zero on zero vectors.

    Returns:
        Normalized tensor of shape [..., D] with dtype torch.float32.
    """
    if x.ndim == 0 or x.shape[-1] == 0:
        raise ValueError(f"Expected tensor with non-empty last dim, got shape {tuple(x.shape)}.")
    x_f = x.float()
    norm = torch.linalg.vector_norm(x_f, ord=2, dim=-1, keepdim=True).clamp_min(eps)
    return x_f / norm


def cosine_prototype_scores(
    embeddings: torch.Tensor,
    prototypes: torch.Tensor,
) -> torch.Tensor:
    """Compute pairwise cosine similarity between embeddings and prototypes in FP32.

    Args:
        embeddings: Sample embeddings of shape [N, D].
        prototypes: Prototype embeddings of shape [P, D].

    Returns:
        Similarity matrix of shape [N, P] with dtype torch.float32.
    """
    if embeddings.ndim != 2 or prototypes.ndim != 2:
        raise ValueError(
            f"embeddings and prototypes must be 2D, got {tuple(embeddings.shape)} and {tuple(prototypes.shape)}."
        )
    if embeddings.shape[1] != prototypes.shape[1]:
        raise ValueError(
            f"Embedding dim mismatch: {embeddings.shape[1]} vs {prototypes.shape[1]}."
        )
    if embeddings.shape[0] == 0 or prototypes.shape[0] == 0:
        return torch.empty(
            (embeddings.shape[0], prototypes.shape[0]),
            device=embeddings.device,
            dtype=torch.float32,
        )

    emb_norm = l2_normalize_fp32(embeddings)
    proto_norm = l2_normalize_fp32(prototypes)
    return emb_norm @ proto_norm.transpose(0, 1)


def select_candidates_single_label(
    scores: torch.Tensor,
    tau_sim: float,
    tau_margin: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select single-label Bloom candidates using similarity and top-2 margin thresholds.

    Args:
        scores: Per-class similarity matrix of shape [N, C].
        tau_sim: Minimum top-1 similarity threshold.
        tau_margin: Minimum (top-1 - top-2) margin threshold when C >= 2.

    Returns:
        Tuple (accepted_mask, pred_class, confidence):
            accepted_mask: Boolean tensor of shape [N].
            pred_class: Predicted class indices of shape [N] (torch.int64).
            confidence: Top-1 similarity scores of shape [N] (torch.float32).
    """
    if scores.ndim != 2:
        raise ValueError(f"scores must be 2D [N, C], got shape {tuple(scores.shape)}.")
    num_samples, num_classes = scores.shape
    if num_classes <= 0:
        raise ValueError("scores must have at least one class column (C >= 1).")

    if num_samples == 0:
        return (
            torch.zeros(0, device=scores.device, dtype=torch.bool),
            torch.zeros(0, device=scores.device, dtype=torch.long),
            torch.zeros(0, device=scores.device, dtype=torch.float32),
        )

    scores_f = scores.float()
    if num_classes == 1:
        top1_val = scores_f[:, 0]
        pred_class = torch.zeros(num_samples, device=scores.device, dtype=torch.long)
        accepted = top1_val >= tau_sim
        return accepted, pred_class, top1_val

    top2_vals, top2_idx = torch.topk(scores_f, k=2, dim=-1)
    top1_val = top2_vals[:, 0]
    margin = top1_val - top2_vals[:, 1]
    accepted = (top1_val >= tau_sim) & (margin >= tau_margin)
    pred_class = top2_idx[:, 0].to(dtype=torch.long)
    return accepted, pred_class, top1_val


def select_candidates_multi_label(
    scores: torch.Tensor,
    tau_sim: float,
    tau_margin: float,
    neg_prototypes: torch.Tensor | None = None,
    embeddings: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select multi-label Bloom candidates independently per class.

    Uses explicit negative prototypes when provided; otherwise compares each class
    score against the median of the remaining classes' scores.

    Args:
        scores: Per-class positive similarity matrix of shape [N, C].
        tau_sim: Minimum positive class similarity threshold.
        tau_margin: Minimum margin over negative reference score.
        neg_prototypes: Optional negative prototypes of shape [C, D].
        embeddings: Sample embeddings of shape [N, D], required when
            neg_prototypes is provided.

    Returns:
        Tuple (accepted_mask, pred_matrix, confidence):
            accepted_mask: Boolean tensor of shape [N, C].
            pred_matrix: Boolean label assignment matrix of shape [N, C].
            confidence: Positive similarity scores of shape [N, C] (torch.float32).
    """
    if scores.ndim != 2:
        raise ValueError(f"scores must be 2D [N, C], got shape {tuple(scores.shape)}.")
    num_samples, num_classes = scores.shape
    if num_classes <= 0:
        raise ValueError("scores must have at least one class column (C >= 1).")

    if num_samples == 0:
        return (
            torch.zeros((0, num_classes), device=scores.device, dtype=torch.bool),
            torch.zeros((0, num_classes), device=scores.device, dtype=torch.bool),
            torch.zeros((0, num_classes), device=scores.device, dtype=torch.float32),
        )

    scores_f = scores.float()
    if neg_prototypes is not None:
        if embeddings is None:
            raise ValueError(
                "embeddings must be provided when neg_prototypes is specified."
            )
        if neg_prototypes.ndim != 2 or neg_prototypes.shape[0] != num_classes:
            raise ValueError(
                f"neg_prototypes must have shape [{num_classes}, D], got {tuple(neg_prototypes.shape)}."
            )
        if embeddings.ndim != 2 or embeddings.shape[0] != num_samples:
            raise ValueError(
                f"embeddings must have shape [{num_samples}, D], got {tuple(embeddings.shape)}."
            )
        neg_scores = cosine_prototype_scores(embeddings, neg_prototypes)
        accepted = (scores_f >= tau_sim) & ((scores_f - neg_scores) >= tau_margin)
    elif num_classes == 1:
        accepted = scores_f >= tau_sim
    else:
        # Leave-one-out median across non-target classes as a negative reference.
        eye_mask = ~torch.eye(num_classes, device=scores.device, dtype=torch.bool)
        other_scores = (
            scores_f.unsqueeze(1)
            .expand(num_samples, num_classes, num_classes)[:, eye_mask]
            .view(num_samples, num_classes, num_classes - 1)
        )
        neg_ref = other_scores.median(dim=-1).values
        accepted = (scores_f >= tau_sim) & ((scores_f - neg_ref) >= tau_margin)

    pred_matrix = accepted.clone()
    return accepted, pred_matrix, scores_f


def compute_medoid(embeddings: torch.Tensor) -> torch.Tensor:
    """Compute the L2-normalized cosine medoid from a set of embeddings in FP32.

    Args:
        embeddings: Cluster embeddings of shape [M, D] with M >= 1.

    Returns:
        Medoid embedding of shape [D] with dtype torch.float32.
    """
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError(
            f"embeddings must be 2D [M, D] with M >= 1, got shape {tuple(embeddings.shape)}."
        )
    emb_norm = l2_normalize_fp32(embeddings)
    if emb_norm.shape[0] == 1:
        return emb_norm[0]

    sim = emb_norm @ emb_norm.transpose(0, 1)
    total_sim = sim.sum(dim=-1) - sim.diagonal()
    best_idx = torch.argmax(total_sim)
    return emb_norm[best_idx]


def ema_update_prototype(
    old_proto: torch.Tensor,
    new_centroid: torch.Tensor,
    momentum: float = 0.7,
) -> torch.Tensor:
    """Update a prototype vector using normalized exponential moving average in FP32.

    Args:
        old_proto: Existing prototype of shape [D].
        new_centroid: New cluster centroid of shape [D].
        momentum: Weight assigned to old_proto in [0.0, 1.0].

    Returns:
        Updated unit-norm prototype of shape [D] with dtype torch.float32.
    """
    if not (0.0 <= momentum <= 1.0):
        raise ValueError(f"momentum must be in [0.0, 1.0], got {momentum}.")
    if old_proto.shape != new_centroid.shape:
        raise ValueError(
            f"Prototype shape mismatch: {tuple(old_proto.shape)} vs {tuple(new_centroid.shape)}."
        )
    old_f = l2_normalize_fp32(old_proto)
    new_f = l2_normalize_fp32(new_centroid)
    blended = momentum * old_f + (1.0 - momentum) * new_f
    return l2_normalize_fp32(blended)


def effective_rank_fp32(embeddings: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute effective rank exp(H(p)) of centered embeddings in FP32.

    Detects representation collapse when effective rank drops sharply.

    Args:
        embeddings: Sample embeddings of shape [N, D].
        eps: Numerical floor for singular values and log stability.

    Returns:
        Effective rank as a Python float (>= 0.0). Returns 0.0 for empty or
        completely collapsed representations.
    """
    if embeddings.ndim != 2:
        raise ValueError(
            f"embeddings must be 2D [N, D], got shape {tuple(embeddings.shape)}."
        )
    if embeddings.shape[0] == 0 or embeddings.shape[1] == 0:
        return 0.0

    x = embeddings.float()
    x_centered = x - x.mean(dim=0, keepdim=True)
    singular_vals = torch.linalg.svdvals(x_centered)
    total = singular_vals.sum()
    if float(total.item()) <= eps:
        return 0.0

    probs = singular_vals / total
    entropy = -(probs * torch.log(probs.clamp_min(eps))).sum()
    return float(torch.exp(entropy).item())
