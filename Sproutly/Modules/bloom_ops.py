from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn.functional as F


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


def _normalize_ensemble_weights(
    num_backbones: int,
    weights: Sequence[float] | None,
) -> list[float]:
    """Validate and normalize positive backbone weights so they sum to 1.0."""
    if num_backbones <= 0:
        raise ValueError("Expected at least one backbone tensor.")
    if weights is None:
        return [1.0 / float(num_backbones)] * num_backbones
    if len(weights) != num_backbones:
        raise ValueError(
            f"weights length ({len(weights)}) must match number of backbones ({num_backbones})."
        )
    w_list = [float(w) for w in weights]
    if any(w <= 0.0 or not math.isfinite(w) for w in w_list):
        raise ValueError("All ensemble weights must be finite and > 0.0.")
    total = sum(w_list)
    return [w / total for w in w_list]


def calibrate_multiclass_probs_fp32(probs: torch.Tensor) -> torch.Tensor:
    """Calibrate multiclass probabilities in FP32 to prevent 1/C compression at large C.

    Args:
        probs: Probability tensor of shape [N, C] in any floating dtype.

    Returns:
        Calibrated probability tensor of shape [N, C] with dtype torch.float32 in [0.0, 1.0].
    """
    if probs.ndim != 2:
        raise ValueError(f"Expected 2D tensor [N, C], got shape {tuple(probs.shape)}.")
    num_samples, num_classes = probs.shape
    if num_samples == 0 or num_classes < 2:
        return probs.float().clamp(0.0, 1.0)
    inv_c = 1.0 / float(num_classes)
    excess = ((probs.float() - inv_c) / max(1.0 - inv_c, 1e-6)).clamp(0.0, 1.0)
    gamma = 1.0 / (1.0 + math.log2(float(num_classes)))
    return torch.pow(excess, gamma)


def blend_proto_and_probe_scores(
    proto_scores: torch.Tensor,
    probe_probs: torch.Tensor,
    weight: float,
    probe_mode: Literal["blend", "calibrated_blend", "gate"] = "calibrated_blend",
    label_mode: str = "single_label",
) -> torch.Tensor:
    """Blend prototype similarity scores and linear probe probabilities in FP32.

    Args:
        proto_scores: Prototype similarity matrix of shape [N, C].
        probe_probs: Probe probability matrix of shape [N, C].
        weight: Blending weight in [0.0, 1.0] assigned to probe_probs.
        probe_mode: Blending strategy ("blend", "calibrated_blend", or "gate").
        label_mode: Either "single_label" or "multi_label".

    Returns:
        Blended score matrix of shape [N, C] with dtype torch.float32 in [0.0, 1.0].
    """
    if proto_scores.ndim != 2 or probe_probs.ndim != 2:
        raise ValueError(
            f"proto_scores and probe_probs must be 2D [N, C], got {tuple(proto_scores.shape)} and {tuple(probe_probs.shape)}."
        )
    if proto_scores.shape != probe_probs.shape:
        raise ValueError(
            f"Shape mismatch between proto_scores {tuple(proto_scores.shape)} and probe_probs {tuple(probe_probs.shape)}."
        )
    num_samples, num_classes = proto_scores.shape
    if num_classes <= 0:
        raise ValueError("Scores must have at least one class column (C >= 1).")
    if probe_mode not in ("blend", "calibrated_blend", "gate"):
        raise ValueError(
            f"Invalid probe_mode '{probe_mode}'. Expected 'blend', 'calibrated_blend', or 'gate'."
        )
    if label_mode not in ("single_label", "multi_label"):
        raise ValueError(
            f"Invalid label_mode '{label_mode}'. Expected 'single_label' or 'multi_label'."
        )
    w = float(weight)
    if not math.isfinite(w) or not (0.0 <= w <= 1.0):
        raise ValueError(f"weight must be finite and in [0.0, 1.0], got {weight}.")

    if num_samples == 0:
        return torch.empty(
            (0, num_classes), device=proto_scores.device, dtype=torch.float32
        )

    proto_f = proto_scores.float()
    probe_f = probe_probs.to(device=proto_scores.device, dtype=torch.float32)

    if probe_mode == "calibrated_blend":
        if label_mode == "single_label" and num_classes >= 2:
            cal_p = calibrate_multiclass_probs_fp32(probe_f)
        else:
            cal_p = probe_f.clamp(0.0, 1.0)
        return ((1.0 - w) * proto_f + w * cal_p).clamp(0.0, 1.0)

    if probe_mode == "gate":
        if label_mode == "single_label":
            probe_argmax = torch.argmax(probe_f, dim=-1, keepdim=True)
            proto_argmax = torch.argmax(proto_f, dim=-1, keepdim=True)
            agree = (probe_argmax == proto_argmax).to(dtype=torch.float32)
            return (proto_f * ((1.0 - w) + w * agree)).clamp(0.0, 1.0)
        cal_p = probe_f.clamp(0.0, 1.0)
        return (proto_f * ((1.0 - w) + w * cal_p)).clamp(0.0, 1.0)

    return ((1.0 - w) * proto_f + w * probe_f.clamp(0.0, 1.0)).clamp(0.0, 1.0)


def estimate_backbone_weights(
    embeddings_list: Sequence[torch.Tensor],
    labeled_indices: Sequence[int],
    labeled_targets: Sequence[int],
    num_classes: int,
    *,
    unlabeled_indices: Sequence[int] | None = None,
    temperature: float = 0.15,
    min_weight_floor: float = 0.20,
) -> list[float]:
    """Estimate per-backbone reliability weights in FP32 using LOO accuracy or spatial separation.

    Args:
        embeddings_list: Sequence of M >= 1 embedding tensors of shape [N, D_m].
        labeled_indices: Clean labeled sample indices into dim 0 of embeddings_list.
        labeled_targets: Integer class targets in [0, num_classes) matching labeled_indices.
        num_classes: Total number of classes (C >= 1).
        unlabeled_indices: Optional pool indices used for margin estimation when k=1.
        temperature: Positive softmax temperature for converting qualities to weights.
        min_weight_floor: Total minimum weight mass distributed uniformly in [0.0, 1.0].

    Returns:
        List of M positive floats summing to 1.0.
    """
    num_backbones = len(embeddings_list)
    if num_backbones == 0:
        raise ValueError("Expected at least one backbone embedding tensor.")
    if num_classes <= 0:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}.")
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be finite and > 0.0, got {temperature}.")
    floor = float(min_weight_floor)
    if not math.isfinite(floor) or not (0.0 <= floor <= 1.0):
        raise ValueError(
            f"min_weight_floor must be finite and in [0.0, 1.0], got {min_weight_floor}."
        )
    if len(labeled_indices) != len(labeled_targets):
        raise ValueError(
            f"labeled_indices ({len(labeled_indices)}) and labeled_targets ({len(labeled_targets)}) must have the same length."
        )

    first = embeddings_list[0]
    if first.ndim != 2 or first.shape[1] <= 0:
        raise ValueError(
            f"Each embedding tensor must be 2D [N, D_m] with D_m >= 1, got {tuple(first.shape)}."
        )
    num_samples = first.shape[0]
    for idx, emb in enumerate(embeddings_list[1:], start=1):
        if emb.ndim != 2 or emb.shape[0] != num_samples or emb.shape[1] <= 0:
            raise ValueError(
                f"Embedding tensor {idx} must have shape [{num_samples}, D_m] with D_m >= 1, got {tuple(emb.shape)}."
            )

    if num_backbones == 1:
        return [1.0]

    if len(labeled_indices) == 0 or num_samples == 0 or num_classes == 1:
        return [1.0 / float(num_backbones)] * num_backbones

    lab_idx_list = [int(i) for i in labeled_indices]
    lab_tgt_list = [int(t) for t in labeled_targets]
    if any(i < 0 or i >= num_samples for i in lab_idx_list):
        raise ValueError("labeled_indices contains out-of-range index.")
    if any(t < 0 or t >= num_classes for t in lab_tgt_list):
        raise ValueError("labeled_targets contains out-of-range class index.")

    class_counts_map: dict[int, int] = {}
    for t in lab_tgt_list:
        class_counts_map[t] = class_counts_map.get(t, 0) + 1

    present_classes = sorted(class_counts_map.keys())
    num_present = len(present_classes)
    if num_present < 2:
        return [1.0 / float(num_backbones)] * num_backbones

    min_count_per_present = min(class_counts_map[c] for c in present_classes)
    local_map = {c: idx for idx, c in enumerate(present_classes)}
    local_targets_list = [local_map[t] for t in lab_tgt_list]

    eval_unlabeled_list: list[int] | None = None
    if min_count_per_present < 2 and unlabeled_indices is not None and len(unlabeled_indices) > 0:
        valid_unlabeled = [int(i) for i in unlabeled_indices if 0 <= int(i) < num_samples]
        if len(valid_unlabeled) > 512:
            gen = torch.Generator(device="cpu").manual_seed(0)
            perm = torch.randperm(len(valid_unlabeled), generator=gen)[:512].tolist()
            eval_unlabeled_list = [valid_unlabeled[p] for p in perm]
        elif len(valid_unlabeled) > 0:
            eval_unlabeled_list = valid_unlabeled

    qualities: list[float] = []
    for emb in embeddings_list:
        device = emb.device
        emb_norm = l2_normalize_fp32(emb)
        lab_idx_t = torch.tensor(lab_idx_list, device=device, dtype=torch.long)
        lab_tgt_t = torch.tensor(local_targets_list, device=device, dtype=torch.long)
        lab_emb = emb_norm.index_select(0, lab_idx_t)

        class_sums = torch.zeros(
            (num_present, emb_norm.shape[1]), device=device, dtype=torch.float32
        )
        class_sums.index_add_(0, lab_tgt_t, lab_emb)
        centroids = l2_normalize_fp32(class_sums)

        if min_count_per_present >= 2:
            sims = lab_emb @ centroids.transpose(0, 1)
            loo_sums = class_sums.index_select(0, lab_tgt_t) - lab_emb
            loo_centroids = l2_normalize_fp32(loo_sums)
            loo_self_sim = (lab_emb * loo_centroids).sum(dim=-1)
            row_idx = torch.arange(lab_emb.shape[0], device=device, dtype=torch.long)
            sims[row_idx, lab_tgt_t] = loo_self_sim

            top2_vals, top2_idx = torch.topk(sims, k=2, dim=-1)
            acc_m = float((top2_idx[:, 0] == lab_tgt_t).float().mean().item())
            margin_m = float(
                (top2_vals[:, 0] - top2_vals[:, 1]).clamp(0.0, 1.0).mean().item()
            )
            quality_m = 0.75 * acc_m + 0.25 * margin_m
        else:
            centroid_sim = centroids @ centroids.transpose(0, 1)
            off_diag = ~torch.eye(num_present, device=device, dtype=torch.bool)
            mean_off_diag = float(centroid_sim[off_diag].mean().item())
            inter_sep = min(1.0, max(0.0, 1.0 - mean_off_diag))

            if eval_unlabeled_list is not None:
                eval_idx_t = torch.tensor(eval_unlabeled_list, device=device, dtype=torch.long)
                eval_emb = emb_norm.index_select(0, eval_idx_t)
            else:
                eval_emb = centroids
            eval_sims = eval_emb @ centroids.transpose(0, 1)
            top2_vals = torch.topk(eval_sims, k=2, dim=-1).values
            pool_margin = float(
                (top2_vals[:, 0] - top2_vals[:, 1]).clamp_min(0.0).mean().item()
            )
            quality_m = 0.5 * inter_sep + 0.5 * min(1.0, max(0.0, pool_margin * 2.0))

        qualities.append(quality_m)

    q_tensor = torch.tensor(qualities, dtype=torch.float32)
    soft_weights = F.softmax(q_tensor / temp, dim=0)
    floor_each = floor / float(num_backbones)
    weights_t = floor_each + (1.0 - floor) * soft_weights
    weights_t = weights_t / weights_t.sum()
    return [float(w) for w in weights_t.tolist()]


def fuse_ensemble_scores(
    per_backbone_scores: Sequence[torch.Tensor],
    mode: Literal["softmax", "vote"] = "softmax",
    weights: Sequence[float] | None = None,
    temperature: float = 0.25,
    label_mode: str = "single_label",
    calibrate_confidence: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse per-backbone class scores into unified FP32 confidence scores and agreement.

    Args:
        per_backbone_scores: Sequence of M >= 1 score tensors, each of shape [N, C]
            in any floating dtype with matching N and C >= 1.
        mode: Fusion strategy, either "softmax" (temperature-scaled probability average)
            or "vote" (confidence-weighted majority voting).
        weights: Optional positive weights of length M (normalized to sum to 1.0).
            Defaults to uniform 1/M weights.
        temperature: Positive temperature for softmax/sigmoid scaling (> 0.0).
        label_mode: Either "single_label" or "multi_label".
        calibrate_confidence: When True in single-label softmax mode with M >= 2,
            blends with weighted raw scores and scales by backbone agreement.

    Returns:
        Tuple (fused_scores, agreement):
            fused_scores: Fused scores of shape [N, C] (torch.float32) in [0.0, 1.0].
            agreement: Per-sample backbone consensus in [0.0, 1.0] of shape [N]
                (torch.float32).
    """
    num_backbones = len(per_backbone_scores)
    norm_weights = _normalize_ensemble_weights(num_backbones, weights)
    if mode not in ("softmax", "vote"):
        raise ValueError(f"Invalid mode '{mode}'. Expected 'softmax' or 'vote'.")
    if float(temperature) <= 0.0 or not math.isfinite(float(temperature)):
        raise ValueError(f"temperature must be finite and > 0.0, got {temperature}.")
    if label_mode not in ("single_label", "multi_label"):
        raise ValueError(
            f"Invalid label_mode '{label_mode}'. Expected 'single_label' or 'multi_label'."
        )

    first = per_backbone_scores[0]
    if first.ndim != 2 or first.shape[1] <= 0:
        raise ValueError(
            f"Each score tensor must be 2D [N, C] with C >= 1, got {tuple(first.shape)}."
        )
    num_samples, num_classes = first.shape
    device = first.device
    for idx, scores in enumerate(per_backbone_scores[1:], start=1):
        if scores.ndim != 2 or scores.shape != (num_samples, num_classes):
            raise ValueError(
                f"Score tensor {idx} shape {tuple(scores.shape)} does not match expected {(num_samples, num_classes)}."
            )

    if num_samples == 0:
        return (
            torch.empty((0, num_classes), device=device, dtype=torch.float32),
            torch.empty((0,), device=device, dtype=torch.float32),
        )

    if num_backbones == 1:
        return (
            first.float().clamp(0.0, 1.0),
            torch.ones(num_samples, device=device, dtype=torch.float32),
        )

    temp = float(temperature)
    scores_f_list = [s.to(device=device, dtype=torch.float32) for s in per_backbone_scores]

    if mode == "softmax":
        probs_list: list[torch.Tensor] = []
        fused = torch.zeros((num_samples, num_classes), device=device, dtype=torch.float32)
        for s_f, w_m in zip(scores_f_list, norm_weights):
            if label_mode == "single_label":
                p_m = (
                    s_f.clamp(0.0, 1.0)
                    if num_classes == 1
                    else F.softmax(s_f / temp, dim=-1)
                )
                if calibrate_confidence and num_classes >= 2:
                    p_m = calibrate_multiclass_probs_fp32(p_m)
            else:
                p_m = s_f.clamp(0.0, 1.0)
            probs_list.append(p_m)
            fused = fused + w_m * p_m

        fused = fused.clamp(0.0, 1.0)
        agreement = torch.zeros(num_samples, device=device, dtype=torch.float32)
        if label_mode == "single_label":
            top_pred = fused.argmax(dim=-1)
            for s_f, w_m in zip(scores_f_list, norm_weights):
                pred_m = s_f.argmax(dim=-1)
                agreement = agreement + w_m * (pred_m == top_pred).to(torch.float32)
            agreement = agreement.clamp(0.0, 1.0)
            if calibrate_confidence:
                weighted_raw = torch.zeros(
                    (num_samples, num_classes), device=device, dtype=torch.float32
                )
                for s_f, w_m in zip(scores_f_list, norm_weights):
                    weighted_raw = weighted_raw + w_m * s_f.clamp(0.0, 1.0)
                calibrated_scale = 0.65 + 0.35 * agreement.unsqueeze(-1)
                fused = ((0.85 * fused + 0.15 * weighted_raw) * calibrated_scale).clamp(
                    0.0, 1.0
                )
            return fused, agreement
        else:
            for p_m, w_m in zip(probs_list, norm_weights):
                match_m = (1.0 - (p_m - fused).abs().mean(dim=-1)).clamp(0.0, 1.0)
                agreement = agreement + w_m * match_m
        return fused, agreement.clamp(0.0, 1.0)

    # Weighted majority voting mode.
    vote_scores = torch.zeros((num_samples, num_classes), device=device, dtype=torch.float32)
    if label_mode == "single_label":
        preds_m: list[torch.Tensor] = []
        for s_f, w_m in zip(scores_f_list, norm_weights):
            top_vals, pred_m = s_f.max(dim=-1)
            preds_m.append(pred_m)
            vote_strength = w_m * (0.5 + 0.5 * top_vals.clamp(0.0, 1.0))
            vote_scores.scatter_add_(1, pred_m.unsqueeze(-1), vote_strength.unsqueeze(-1))

        vote_scores = vote_scores.clamp(0.0, 1.0)
        top_pred = vote_scores.argmax(dim=-1)
        agreement = torch.zeros(num_samples, device=device, dtype=torch.float32)
        for pred_m, w_m in zip(preds_m, norm_weights):
            agreement = agreement + w_m * (pred_m == top_pred).to(torch.float32)
        return vote_scores, agreement.clamp(0.0, 1.0)

    vote_masks_m: list[torch.Tensor] = []
    for s_f, w_m in zip(scores_f_list, norm_weights):
        clamped_s = s_f.clamp(0.0, 1.0)
        vote_mask = clamped_s >= 0.5
        has_any = vote_mask.any(dim=-1, keepdim=True)
        top_idx = clamped_s.argmax(dim=-1, keepdim=True)
        top_mask = torch.zeros_like(vote_mask).scatter_(1, top_idx, True)
        vote_mask = torch.where(has_any, vote_mask, top_mask)
        vote_masks_m.append(vote_mask)
        vote_weight = w_m * (0.5 + 0.5 * clamped_s)
        vote_scores = vote_scores + vote_weight * vote_mask.to(torch.float32)

    vote_scores = vote_scores.clamp(0.0, 1.0)
    fused_bin = vote_scores >= 0.5
    agreement = torch.zeros(num_samples, device=device, dtype=torch.float32)
    for vote_mask, w_m in zip(vote_masks_m, norm_weights):
        match_m = (vote_mask == fused_bin).to(torch.float32).mean(dim=-1)
        agreement = agreement + w_m * match_m
    return vote_scores, agreement.clamp(0.0, 1.0)


def concat_ensemble_embeddings(
    embeddings_list: Sequence[torch.Tensor],
    weights: Sequence[float] | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """L2-normalize per-backbone embeddings, scale by sqrt(weight), concatenate, and re-normalize in FP32.

    Args:
        embeddings_list: Sequence of M >= 1 tensors, each of shape [N, D_m] with matching N
            and D_m >= 1.
        weights: Optional positive weights of length M (normalized to sum to 1.0).
        eps: Minimum norm floor for L2 normalization.

    Returns:
        Concatenated unit-norm embeddings of shape [N, sum(D_m)] with dtype torch.float32.
    """
    num_backbones = len(embeddings_list)
    norm_weights = _normalize_ensemble_weights(num_backbones, weights)

    first = embeddings_list[0]
    if first.ndim != 2 or first.shape[1] <= 0:
        raise ValueError(
            f"Each embedding tensor must be 2D [N, D_m] with D_m >= 1, got {tuple(first.shape)}."
        )
    num_samples = first.shape[0]
    device = first.device
    total_dim = 0
    for idx, emb in enumerate(embeddings_list):
        if emb.ndim != 2 or emb.shape[0] != num_samples or emb.shape[1] <= 0:
            raise ValueError(
                f"Embedding tensor {idx} must have shape [{num_samples}, D_m] with D_m >= 1, got {tuple(emb.shape)}."
            )
        total_dim += emb.shape[1]

    if num_samples == 0:
        return torch.empty((0, total_dim), device=device, dtype=torch.float32)

    scaled = [
        l2_normalize_fp32(emb.to(device=device), eps=eps) * math.sqrt(w_m)
        for emb, w_m in zip(embeddings_list, norm_weights)
    ]
    return l2_normalize_fp32(torch.cat(scaled, dim=-1), eps=eps)
