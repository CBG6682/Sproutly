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
        # Compute leave-one-out median in O(N * C) memory without [N, C, C-1] allocation.
        sorted_scores, _ = torch.sort(scores_f, dim=-1)
        mid = (num_classes - 2) // 2
        mid_low = sorted_scores[:, mid : mid + 1]
        mid_high = sorted_scores[:, mid + 1 : mid + 2]
        neg_ref = torch.where(scores_f <= mid_low, mid_high, mid_low)
        accepted = (scores_f >= tau_sim) & ((scores_f - neg_ref) >= tau_margin)

    pred_matrix = accepted.clone()
    return accepted, pred_matrix, scores_f


def compute_medoid(embeddings: torch.Tensor, chunk_size: int = 1024) -> torch.Tensor:
    """Compute the L2-normalized cosine medoid from a set of embeddings in FP32.

    Args:
        embeddings: Cluster embeddings of shape [M, D] with M >= 1.
        chunk_size: Row block size for similarity accumulation (O(M * chunk_size) memory).

    Returns:
        Medoid embedding of shape [D] with dtype torch.float32.
    """
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError(
            f"embeddings must be 2D [M, D] with M >= 1, got shape {tuple(embeddings.shape)}."
        )
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")

    emb_norm = l2_normalize_fp32(embeddings)
    num_samples = emb_norm.shape[0]
    if num_samples == 1:
        return emb_norm[0]

    # Accumulate row-wise similarity sums in blocks to avoid materializing [M, M].
    total_sim = torch.empty(num_samples, device=emb_norm.device, dtype=torch.float32)
    emb_t = emb_norm.transpose(0, 1)
    for start in range(0, num_samples, chunk_size):
        end = min(start + chunk_size, num_samples)
        block_sim = emb_norm[start:end] @ emb_t
        local_idx = torch.arange(end - start, device=emb_norm.device)
        self_sim = block_sim[local_idx, start + local_idx]
        total_sim[start:end] = block_sim.sum(dim=-1) - self_sim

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


def effective_rank_fp32(
    embeddings: torch.Tensor,
    eps: float = 1e-12,
    max_samples: int | None = 2048,
) -> float:
    """Compute effective rank exp(H(p)) of centered embeddings in FP32.

    Detects representation collapse when effective rank drops sharply.

    Args:
        embeddings: Sample embeddings of shape [N, D].
        eps: Numerical floor for singular values and log stability.
        max_samples: Optional maximum row count before deterministic subsampling.

    Returns:
        Effective rank as a Python float (>= 0.0). Returns 0.0 for empty or
        completely collapsed representations.
    """
    if embeddings.ndim != 2:
        raise ValueError(
            f"embeddings must be 2D [N, D], got shape {tuple(embeddings.shape)}."
        )
    if max_samples is not None and max_samples <= 0:
        raise ValueError(f"max_samples must be positive or None, got {max_samples}.")
    if embeddings.shape[0] == 0 or embeddings.shape[1] == 0:
        return 0.0

    # Subsample deterministically to bound SVD memory/time on large datasets.
    if max_samples is not None and embeddings.shape[0] > max_samples:
        gen = torch.Generator(device="cpu").manual_seed(0)
        indices = torch.randperm(embeddings.shape[0], generator=gen)[:max_samples]
        if embeddings.device.type != "cpu":
            indices = indices.to(device=embeddings.device)
        embeddings = embeddings.index_select(0, indices)

    x = embeddings.float()
    x_centered = x - x.mean(dim=0, keepdim=True)
    singular_vals = torch.linalg.svdvals(x_centered)
    total = singular_vals.sum()
    if float(total.item()) <= eps:
        return 0.0

    probs = singular_vals / total
    entropy = -(probs * torch.log(probs.clamp_min(eps))).sum()
    return float(torch.exp(entropy).item())


def center_and_normalize_fp32(
    embeddings: torch.Tensor,
    center: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean-center and L2-normalize 2D embeddings in FP32 with degenerate guards.

    Args:
        embeddings: Input embeddings of shape [N, D] in any floating dtype.
        center: Optional centering vector of shape [1, D] or [D]. When None,
            computes the batch mean if N > 2 and the shifted set is non-degenerate.
        eps: Minimum vector norm floor for degenerate detection and normalization.

    Returns:
        Tuple (normalized, used_center):
            normalized: Unit-norm embeddings of shape [N, D] in torch.float32.
            used_center: Center vector actually subtracted of shape [1, D] in torch.float32.
    """
    if embeddings.ndim != 2 or embeddings.shape[1] == 0:
        raise ValueError(
            f"embeddings must be 2D [N, D] with D >= 1, got shape {tuple(embeddings.shape)}."
        )

    x_f = embeddings.float()
    num_samples, dim = x_f.shape
    zero_center = torch.zeros((1, dim), device=x_f.device, dtype=torch.float32)

    if num_samples == 0:
        return (
            torch.empty((0, dim), device=x_f.device, dtype=torch.float32),
            zero_center,
        )

    if center is None:
        if num_samples <= 2:
            return l2_normalize_fp32(x_f, eps=eps), zero_center

        mu = x_f.mean(dim=0, keepdim=True)
        shifted = x_f - mu
        shifted_norms = torch.linalg.vector_norm(shifted, ord=2, dim=-1)
        degenerate_ratio = float((shifted_norms <= eps).float().mean().item())
        if degenerate_ratio > 0.5:
            return l2_normalize_fp32(x_f, eps=eps), zero_center
        return l2_normalize_fp32(shifted, eps=eps), mu

    if center.ndim == 1:
        if center.shape[0] != dim:
            raise ValueError(
                f"center dim mismatch: expected {dim}, got {center.shape[0]}."
            )
        used_center = center.to(device=x_f.device, dtype=torch.float32).unsqueeze(0)
    elif center.ndim == 2 and center.shape == (1, dim):
        used_center = center.to(device=x_f.device, dtype=torch.float32)
    else:
        raise ValueError(
            f"center must have shape [1, {dim}] or [{dim}], got {tuple(center.shape)}."
        )

    shifted = x_f - used_center
    shifted_norms = torch.linalg.vector_norm(shifted, ord=2, dim=-1, keepdim=True)
    degenerate_mask = shifted_norms <= eps
    normalized_shifted = l2_normalize_fp32(shifted, eps=eps)
    normalized_raw = l2_normalize_fp32(x_f, eps=eps)
    normalized = torch.where(degenerate_mask, normalized_raw, normalized_shifted)
    return normalized, used_center


def calibrate_tau_thresholds(
    scores: torch.Tensor,
    *,
    tau_min: float,
    tau_max: float,
    target_quantile: float = 0.80,
    tau_margin: float = 0.05,
    label_mode: str = "single_label",
) -> tuple[float, float]:
    """Estimate initial (tau_sim, tau_margin) from empirical pool score quantiles in FP32.

    Args:
        scores: Candidate score matrix of shape [N, C] with C >= 1.
        tau_min: Lower clamp bound for calibrated tau_sim.
        tau_max: Upper clamp bound for calibrated tau_sim.
        target_quantile: Quantile in [0.0, 1.0] used to set initial tau_sim.
        tau_margin: Upper bound for calibrated margin threshold.
        label_mode: Either "single_label" or "multi_label".

    Returns:
        Tuple (calibrated_tau_sim, calibrated_tau_margin) satisfying
        tau_min <= calibrated_tau_sim <= tau_max and 0.0 <= calibrated_tau_margin <= tau_margin.
    """
    if scores.ndim != 2:
        raise ValueError(f"scores must be 2D [N, C], got shape {tuple(scores.shape)}.")
    num_samples, num_classes = scores.shape
    if num_classes <= 0:
        raise ValueError("scores must have at least one class column (C >= 1).")
    if float(tau_min) > float(tau_max):
        raise ValueError(f"tau_min ({tau_min}) must be <= tau_max ({tau_max}).")
    if not (0.0 <= float(target_quantile) <= 1.0):
        raise ValueError(
            f"target_quantile must be in [0.0, 1.0], got {target_quantile}."
        )
    if label_mode not in ("single_label", "multi_label"):
        raise ValueError(
            f"Invalid label_mode '{label_mode}'. Expected 'single_label' or 'multi_label'."
        )

    tau_min_f = float(tau_min)
    tau_max_f = float(tau_max)
    tau_margin_f = float(max(0.0, tau_margin))

    scores_f = scores.detach().float()
    if num_samples < 2:
        return tau_max_f, tau_margin_f

    finite_rows = torch.isfinite(scores_f).all(dim=-1)
    if int(finite_rows.sum().item()) < 2:
        return tau_max_f, tau_margin_f
    if not bool(finite_rows.all().item()):
        scores_f = scores_f[finite_rows]

    q_val = float(target_quantile)
    if label_mode == "single_label":
        if num_classes == 1:
            top1 = scores_f[:, 0]
            margins = None
        else:
            top2_vals = torch.topk(scores_f, k=2, dim=-1).values
            top1 = top2_vals[:, 0]
            margins = top2_vals[:, 0] - top2_vals[:, 1]

        q_tau = float(torch.quantile(top1, q=q_val).item())
        cal_tau = min(tau_max_f, max(tau_min_f, q_tau))

        if margins is not None and tau_margin_f > 0.0:
            med_margin = float(torch.quantile(margins.clamp_min(0.0), q=0.50).item())
            margin_floor = min(tau_margin_f, 0.02)
            cal_margin = (
                margin_floor
                if med_margin <= 0.0
                else min(tau_margin_f, max(margin_floor, med_margin))
            )
        else:
            cal_margin = tau_margin_f
        return float(cal_tau), float(cal_margin)

    row_max = scores_f.max(dim=-1).values
    q_tau = float(torch.quantile(row_max, q=q_val).item())
    cal_tau = min(tau_max_f, max(tau_min_f, q_tau))
    return float(cal_tau), float(tau_margin_f)
