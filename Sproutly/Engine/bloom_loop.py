from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from Sproutly.Core.cache import VectorIndex
from Sproutly.Core.schemas import BloomConfig, LabelAssignment, LabelMode, RoundSummary
from Sproutly.Core.session import SessionStore
from Sproutly.Engine.oracle import BaseAuditor, compute_label_set_error
from Sproutly.Modules.bloom_ops import (
    blend_proto_and_probe_scores,
    calibrate_multiclass_probs_fp32,
    calibrate_tau_thresholds,
    center_and_normalize_fp32,
    compute_medoid,
    concat_ensemble_embeddings,
    cosine_prototype_scores,
    ema_update_prototype,
    estimate_backbone_weights,
    fuse_ensemble_scores,
    l2_normalize_fp32,
    select_candidates_multi_label,
    select_candidates_single_label,
)


def _wilson_lower_bound(errors: int, total: int, z: float = 1.0) -> float:
    """Compute Wilson score lower bound for audit error rate on small samples."""
    if total <= 0:
        return 0.0
    p = max(0.0, min(1.0, float(errors) / float(total)))
    z_sq = float(z) * float(z)
    n_f = float(total)
    denom = 1.0 + z_sq / n_f
    center = p + z_sq / (2.0 * n_f)
    margin = float(z) * math.sqrt((p * (1.0 - p) + z_sq / (4.0 * n_f)) / n_f)
    return max(0.0, float((center - margin) / denom))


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
        emb_norm = l2_normalize_fp32(embeddings)  # [N, D]
        per_class_scores: list[torch.Tensor] = []
        for cls_name in self._classes:
            protos = l2_normalize_fp32(
                self.get_class_prototypes(cls_name).to(device=emb_norm.device)
            )
            sims = emb_norm @ protos.transpose(0, 1)  # [N, P_c]
            max_sim = sims.max(dim=1).values
            if self.scoring_mode == "centroid_max" and protos.shape[0] > 1:
                centroid = l2_normalize_fp32(protos.mean(dim=0, keepdim=True))  # [1, D]
                cent_sim = (emb_norm @ centroid.transpose(0, 1)).squeeze(1)  # [N]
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
        tol: float = 1e-4,
        max_train_samples: int = 4000,
    ) -> None:
        self.label_mode = LabelMode(label_mode)
        self.seed = seed
        self.max_iter = max_iter
        self.l2_reg = l2_reg
        self.tol = float(tol)
        self.max_train_samples = int(max_train_samples)

        self._classes: list[str] = []
        self._input_dim: int = 0
        self._is_fitted: bool = False
        self._backend: str = "none"
        self._sklearn_models: Any = None
        self._torch_linear: nn.Linear | None = None
        self._constant_probs: dict[int, float] = {}

    def _subsample_positions(
        self,
        valid_indices: list[int],
        weights_tensor: torch.Tensor | None,
        strata_labels: list[int],
    ) -> list[int]:
        """Deterministically cap training samples while preserving all high-weight clean samples."""
        if self.max_train_samples <= 0 or len(valid_indices) <= self.max_train_samples:
            return list(range(len(valid_indices)))

        priority_pos: list[int] = []
        remaining_pos: list[int] = []
        for pos, orig_idx in enumerate(valid_indices):
            is_priority = weights_tensor is not None and float(weights_tensor[orig_idx].item()) >= 0.9
            if is_priority:
                priority_pos.append(pos)
            else:
                remaining_pos.append(pos)

        budget_rem = self.max_train_samples - len(priority_pos)
        if budget_rem <= 0:
            return priority_pos

        groups: dict[int, list[int]] = {}
        for pos in remaining_pos:
            groups.setdefault(strata_labels[pos], []).append(pos)

        rng = np.random.default_rng(self.seed)
        total_rem = len(remaining_pos)
        selected_rem: list[int] = []
        leftover: list[int] = []
        for cls_key in sorted(groups.keys()):
            grp = groups[cls_key]
            quota = min(len(grp), max(1, int(round(budget_rem * (len(grp) / total_rem)))))
            perm = rng.permutation(len(grp))
            chosen = [grp[int(i)] for i in perm[:quota]]
            rest = [grp[int(i)] for i in perm[quota:]]
            selected_rem.extend(chosen)
            leftover.extend(rest)

        if len(selected_rem) > budget_rem:
            perm = rng.permutation(len(selected_rem))
            selected_rem = [selected_rem[int(i)] for i in perm[:budget_rem]]
        elif len(selected_rem) < budget_rem and leftover:
            need = budget_rem - len(selected_rem)
            perm = rng.permutation(len(leftover))
            selected_rem.extend(leftover[int(i)] for i in perm[:need])

        return sorted(priority_pos + selected_rem)

    def fit(
        self,
        embeddings: torch.Tensor,
        sample_labels: Sequence[Sequence[str]],
        classes: Sequence[str],
        sample_weights: Sequence[float] | torch.Tensor | None = None,
    ) -> bool:
        """Fit linear probe on labeled embeddings; returns False if data is insufficient (< 2 classes)."""
        self._classes = list(classes)
        self._input_dim = int(embeddings.shape[1]) if embeddings.ndim == 2 else 0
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

            keep_pos = self._subsample_positions(valid_indices, weights_tensor, targets)
            sel_indices = [valid_indices[p] for p in keep_pos]
            sel_targets = [targets[p] for p in keep_pos]
            if len(set(sel_targets)) < 2:
                return False

            x_train = norm_emb[sel_indices]
            y_train = torch.tensor(sel_targets, dtype=torch.int64, device=norm_emb.device)
            w_train = weights_tensor[sel_indices] if weights_tensor is not None else None
            return self._fit_single_label(x_train, y_train, n_classes, sample_weights=w_train)

        # Multi-label mode: build [N_valid, C] binary target matrix.
        valid_indices = [idx for idx, labels in enumerate(sample_labels) if any(lb in cls_to_idx for lb in labels)]
        if len(valid_indices) < 2:
            return False

        primary_strata = [
            next((cls_to_idx[lb] for lb in sample_labels[orig_idx] if lb in cls_to_idx), 0)
            for orig_idx in valid_indices
        ]
        keep_pos = self._subsample_positions(valid_indices, weights_tensor, primary_strata)
        sel_indices = [valid_indices[p] for p in keep_pos]

        x_train = norm_emb[sel_indices]
        y_mat = torch.zeros((len(sel_indices), n_classes), dtype=torch.float32, device=norm_emb.device)
        for row_i, orig_idx in enumerate(sel_indices):
            for lb in sample_labels[orig_idx]:
                if lb in cls_to_idx:
                    y_mat[row_i, cls_to_idx[lb]] = 1.0

        has_variation = any(
            0.0 < float(y_mat[:, c].sum().item()) < float(y_mat.shape[0]) for c in range(n_classes)
        )
        if not has_variation:
            return False
        w_train = weights_tensor[sel_indices] if weights_tensor is not None else None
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
            eff_tol = min(float(self.tol), 1e-4)
            if n_classes > 20:
                eff_tol = max(1e-5, min(eff_tol, 1e-4 / (float(n_classes) / 20.0)))
            x_np = x_train.detach().cpu().numpy()
            y_np = y_train.detach().cpu().numpy()
            w_np = sample_weights.detach().cpu().numpy() if sample_weights is not None else None
            clf = LogisticRegression(C=c_val, max_iter=self.max_iter, tol=eff_tol, random_state=self.seed)
            clf.fit(x_np, y_np, sample_weight=w_np)
            if hasattr(clf, "n_iter_") and int(np.max(clf.n_iter_)) == 0:
                clf = LogisticRegression(
                    C=c_val,
                    max_iter=self.max_iter,
                    tol=min(eff_tol * 0.1, 1e-5),
                    random_state=self.seed,
                )
                clf.fit(x_np, y_np, sample_weight=w_np)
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
                    eff_tol = min(float(self.tol), 1e-4)
                    clf = LogisticRegression(C=c_val, max_iter=self.max_iter, tol=eff_tol, random_state=self.seed)
                    clf.fit(x_np, col, sample_weight=w_np)
                    if hasattr(clf, "n_iter_") and int(np.max(clf.n_iter_)) == 0:
                        clf = LogisticRegression(
                            C=c_val,
                            max_iter=self.max_iter,
                            tol=min(eff_tol * 0.1, 1e-5),
                            random_state=self.seed,
                        )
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

    def export_linear_params(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Export fitted linear parameters as FP32 CPU (weight [C, D], bias [C]) or None."""
        if not self._is_fitted:
            return None
        n_classes = len(self._classes)
        if self._backend == "sklearn_single":
            clf = self._sklearn_models
            coef = np.asarray(clf.coef_, dtype=np.float32)
            intercept = np.asarray(clf.intercept_, dtype=np.float32)
            dim = int(coef.shape[1])
            weight = torch.zeros((n_classes, dim), dtype=torch.float32)
            bias = torch.full((n_classes,), -1e4, dtype=torch.float32)
            if len(clf.classes_) == 2 and coef.shape[0] == 1:
                c0, c1 = int(clf.classes_[0]), int(clf.classes_[1])
                half_w = torch.from_numpy(coef[0] * 0.5).to(dtype=torch.float32)
                half_b = float(intercept[0] * 0.5)
                weight[c0] = -half_w
                bias[c0] = -half_b
                weight[c1] = half_w
                bias[c1] = half_b
            else:
                for row_i, cls_idx in enumerate(clf.classes_):
                    c_i = int(cls_idx)
                    weight[c_i] = torch.from_numpy(coef[row_i]).to(dtype=torch.float32)
                    bias[c_i] = float(intercept[row_i])
            return weight, bias

        if self._backend == "sklearn_multi":
            models = self._sklearn_models
            dim = self._input_dim
            if dim <= 0 and models:
                first_clf = next(iter(models.values()))
                dim = int(np.asarray(first_clf.coef_).shape[1])
            weight = torch.zeros((n_classes, dim), dtype=torch.float32)
            bias = torch.zeros((n_classes,), dtype=torch.float32)
            for c in range(n_classes):
                if c in self._constant_probs:
                    p = min(max(float(self._constant_probs[c]), 1e-6), 1.0 - 1e-6)
                    bias[c] = math.log(p / (1.0 - p))
                else:
                    clf = models[c]
                    c_coef = np.asarray(clf.coef_, dtype=np.float32)[0]
                    c_int = float(np.asarray(clf.intercept_, dtype=np.float32)[0])
                    cls_list = list(clf.classes_)
                    if 1.0 in cls_list:
                        pos_idx = cls_list.index(1.0)
                        sign = 1.0 if pos_idx == 1 else -1.0
                        weight[c] = torch.from_numpy(c_coef * sign).to(dtype=torch.float32)
                        bias[c] = c_int * sign
                    else:
                        bias[c] = -20.0
            return weight, bias

        assert self._torch_linear is not None
        weight = self._torch_linear.weight.detach().to(device="cpu", dtype=torch.float32).clone()
        bias = self._torch_linear.bias.detach().to(device="cpu", dtype=torch.float32).clone()
        return weight, bias

    @classmethod
    def from_linear_params(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor,
        classes: Sequence[str],
        label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
    ) -> SecondaryLinearProbe:
        """Reconstruct a ready-to-predict probe from exported FP32 weight [C, D] and bias [C]."""
        if weight.ndim != 2 or bias.ndim != 1:
            raise ValueError(
                f"Expected weight [C, D] and bias [C], got {tuple(weight.shape)} and {tuple(bias.shape)}."
            )
        if weight.shape[0] != len(classes) or bias.shape[0] != len(classes):
            raise ValueError(
                f"Class count mismatch: weight={weight.shape[0]}, bias={bias.shape[0]}, classes={len(classes)}."
            )
        probe = cls(label_mode=label_mode)
        probe._classes = list(classes)
        probe._input_dim = int(weight.shape[1])
        linear = nn.Linear(int(weight.shape[1]), int(weight.shape[0]))
        with torch.no_grad():
            linear.weight.copy_(weight.detach().to(dtype=torch.float32))
            linear.bias.copy_(bias.detach().to(dtype=torch.float32))
        linear.eval()
        probe._torch_linear = linear
        probe._backend = (
            "torch_single" if probe.label_mode == LabelMode.SINGLE_LABEL else "torch_multi"
        )
        probe._is_fitted = True
        return probe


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

    def _cluster_embeddings(
        self,
        embeddings: torch.Tensor,
        num_classes: int,
        eff_min_size: int | None = None,
        adaptive_cluster_size: bool = True,
    ) -> torch.Tensor:
        """Cluster candidate embeddings [N_cand, D] into cluster IDs [N_cand] (torch.int64)."""
        n_cand = embeddings.shape[0]
        if n_cand == 0:
            return torch.empty(0, dtype=torch.int64, device=embeddings.device)
        dim = embeddings.shape[1]
        norm_emb = l2_normalize_fp32(embeddings)
        min_size = self.min_cluster_size if eff_min_size is None else max(2, int(eff_min_size))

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

            clusterer = hdbscan.HDBSCAN(min_cluster_size=min_size, metric="euclidean")
            # Cython HDBSCAN expects float64 input buffers on several Colab/platform builds.
            emb_f64 = norm_emb.detach().cpu().numpy().astype(np.float64, copy=False)
            raw_ids = clusterer.fit_predict(emb_f64)
            noise_ratio = float(np.mean(raw_ids < 0))
            n_found_clusters = len({int(c) for c in raw_ids if c >= 0})
            min_expected = 2 if (num_classes >= 2 and n_cand >= 2 * min_size) else 1
            if np.any(raw_ids >= 0) and noise_ratio <= 0.50 and n_found_clusters >= min_expected:
                return torch.tensor(raw_ids, dtype=torch.int64, device=embeddings.device)

        min_k = 2 if (num_classes >= 2 and n_cand >= 2) else 1
        max_k = max(2, num_classes * 2) if adaptive_cluster_size else max(2, num_classes)
        n_clusters = min(
            n_cand,
            max(min_k, min(n_cand // min_size, max_k)),
        )
        if _has_sklearn():
            emb_np = norm_emb.detach().cpu().numpy()
            if n_cand > 500 or n_clusters > 20:
                from sklearn.cluster import MiniBatchKMeans

                eff_n_init = 1 if (dim > 64 and n_clusters > 20) else 3
                km = MiniBatchKMeans(
                    n_clusters=n_clusters,
                    n_init=eff_n_init,
                    max_no_improvement=5,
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
        candidate_margins: torch.Tensor | None = None,
        candidate_agreements: torch.Tensor | None = None,
        bypass_conf_threshold: float | None = None,
        bypass_margin_threshold: float | None = None,
        agreement_threshold: float = 0.75,
        adaptive_cluster_size: bool = True,
        high_conf_bypass: bool = True,
        multilabel_rho: float | None = None,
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

        bypass_mask = torch.zeros(n_cand, dtype=torch.bool, device=device)
        if high_conf_bypass:
            eff_bypass_conf = (
                float(bypass_conf_threshold)
                if bypass_conf_threshold is not None
                else min(1.0, float(high_conf_threshold) + 0.05)
            )
            bypass_mask = candidate_confidences.float().to(device) >= eff_bypass_conf
            if candidate_margins is not None and bypass_margin_threshold is not None:
                bypass_mask = bypass_mask & (
                    candidate_margins.float().to(device) >= float(bypass_margin_threshold)
                )
            if candidate_agreements is not None:
                bypass_mask = bypass_mask & (
                    candidate_agreements.float().to(device) >= float(agreement_threshold)
                )

        # Bypass clustering when too few candidates exist; keep only high-confidence samples.
        if n_cand < self.min_cluster_size:
            accepted = (candidate_confidences.float().to(device) >= float(high_conf_threshold)) | bypass_mask
            review = ~accepted
            return ClusterFilterResult(
                accepted_mask=accepted,
                review_mask=review,
                cluster_ids=torch.full((n_cand,), -1, dtype=torch.int64, device=device),
                cluster_purities={},
            )

        if adaptive_cluster_size and num_classes > 0:
            eff_min_size = max(
                2,
                min(self.min_cluster_size, max(2, n_cand // max(1, num_classes * 2))),
            )
        else:
            eff_min_size = self.min_cluster_size

        cluster_ids = self._cluster_embeddings(
            candidate_embeddings,
            num_classes=num_classes,
            eff_min_size=eff_min_size,
            adaptive_cluster_size=adaptive_cluster_size,
        )
        accepted = torch.zeros(n_cand, dtype=torch.bool, device=device)
        review = torch.zeros(n_cand, dtype=torch.bool, device=device)
        purities: dict[int, float] = {}

        unique_cids = sorted(set(int(c) for c in cluster_ids.tolist()))
        for cid in unique_cids:
            in_cluster = cluster_ids == cid
            if cid < 0:
                # HDBSCAN noise points: accept only if above high threshold, else review queue.
                high_noise = in_cluster & (candidate_confidences.float().to(device) >= float(high_conf_threshold))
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
                col_freq = preds_mat.float().mean(dim=0)
                eff_rho = min(self.rho, float(multilabel_rho)) if multilabel_rho is not None else self.rho
                mode_vec = col_freq >= 0.5
                if not mode_vec.any():
                    if float(col_freq.max().item()) >= eff_rho:
                        mode_vec = torch.zeros_like(col_freq, dtype=torch.bool)
                        mode_vec[int(col_freq.argmax().item())] = True
                    else:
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

                if purity >= eff_rho:
                    agree_mask = jaccard >= eff_rho
                    local_indices = torch.nonzero(in_cluster, as_tuple=False).squeeze(-1)
                    accepted[local_indices[agree_mask]] = True
                    review[local_indices[~agree_mask]] = True
                else:
                    review |= in_cluster

        if high_conf_bypass and bypass_mask.any():
            accepted |= bypass_mask
            review &= ~accepted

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

    def _fit_or_get_probe(
        self,
        bank: PrototypeBank,
        emb_norm: torch.Tensor,
        labeled_indices: list[int],
        sample_ids: Sequence[str],
        assignments: Mapping[str, LabelAssignment],
        *,
        probe_cache: dict[Any, Any] | None = None,
        backbone_idx: int = 0,
    ) -> tuple[SecondaryLinearProbe | None, float]:
        """Fit or retrieve cached SecondaryLinearProbe and its adaptive blend weight."""
        weight_min = min(1.0, max(0.0, float(self.config.probe_weight)))
        if (
            not self.config.use_secondary_probe
            or weight_min <= 0.0
            or len(labeled_indices) < 2
            or len(bank.classes) < 2
        ):
            return None, 0.0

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
            return None, 0.0

        if getattr(self.config, "adaptive_probe_weight", True) and weight_min >= 0.05:
            if self.label_mode == LabelMode.MULTI_LABEL:
                raw_max = float(getattr(self.config, "multilabel_probe_weight_max", 0.80))
                eff_cnt = float(np.median(list(cls_counts.values()))) if cls_counts else 0.0
            else:
                raw_max = float(getattr(self.config, "probe_weight_max", 0.60))
                eff_cnt = float(min(cls_counts.values())) if cls_counts else 0.0
            weight_max = min(1.0, max(weight_min, raw_max))
            alpha = min(1.0, max(0.0, (eff_cnt - 1.0) / 4.0))
            weight = weight_min + alpha * (weight_max - weight_min)
        else:
            weight = weight_min

        cache_key = (
            tuple(
                (idx, tuple(assignments[sample_ids[idx]].labels), assignments[sample_ids[idx]].status)
                for idx in labeled_indices
            ),
            int(backbone_idx),
        )
        if probe_cache is not None and cache_key in probe_cache:
            cached = probe_cache[cache_key]
            return cached, (weight if cached is not None else 0.0)

        min_growth = float(getattr(self.config, "probe_refit_min_growth", 0.10))
        n_clean = sum(
            1
            for idx in labeled_indices
            if assignments[sample_ids[idx]].status in ("seed", "reviewed")
        )
        cadence_key = ("__cadence__", int(backbone_idx))
        if probe_cache is not None and min_growth > 0.0 and cadence_key in probe_cache:
            cadence_entry = probe_cache[cadence_key]
            if isinstance(cadence_entry, tuple) and len(cadence_entry) == 4:
                prev_probe, prev_total, prev_clean, prev_classes = cadence_entry
                growth_thresh = max(1, int(math.ceil(float(prev_total) * min_growth)))
                clean_growth_thresh = max(1, int(math.floor(float(prev_clean) * min_growth)))
                if (
                    prev_probe is not None
                    and prev_classes == tuple(bank.classes)
                    and abs(n_clean - prev_clean) < clean_growth_thresh
                    and abs(len(labeled_indices) - prev_total) < growth_thresh
                ):
                    return prev_probe, weight

        max_samples = int(getattr(self.config, "max_probe_train_samples", 4000))
        probe = SecondaryLinearProbe(
            label_mode=self.label_mode,
            seed=self.config.seed,
            max_train_samples=max_samples,
        )
        train_labels = [assignments[sample_ids[idx]].labels for idx in labeled_indices]
        sample_weights = [
            1.0 if assignments[sample_ids[idx]].status in ("seed", "reviewed") else 0.5
            for idx in labeled_indices
        ]
        fitted = probe.fit(
            emb_norm[labeled_indices],
            train_labels,
            bank.classes,
            sample_weights=sample_weights,
        )
        result_probe = probe if fitted else None
        if probe_cache is not None:
            probe_cache[cache_key] = result_probe
            probe_cache[cadence_key] = (
                result_probe,
                len(labeled_indices),
                n_clean,
                tuple(bank.classes),
            )
        return result_probe, (weight if result_probe is not None else 0.0)

    def _score_pool(
        self,
        bank: PrototypeBank,
        emb_norm: torch.Tensor,
        pool_indices: list[int],
        labeled_indices: list[int],
        sample_ids: Sequence[str],
        assignments: Mapping[str, LabelAssignment],
        *,
        probe_cache: dict[Any, SecondaryLinearProbe | None] | None = None,
        backbone_idx: int = 0,
    ) -> torch.Tensor:
        pool_emb = emb_norm[pool_indices]
        proto_scores = bank.compute_class_scores(pool_emb).clamp(0.0, 1.0)

        probe, weight = self._fit_or_get_probe(
            bank=bank,
            emb_norm=emb_norm,
            labeled_indices=labeled_indices,
            sample_ids=sample_ids,
            assignments=assignments,
            probe_cache=probe_cache,
            backbone_idx=backbone_idx,
        )
        if probe is not None and weight > 0.0:
            probe_probs = probe.predict_proba(pool_emb)
            if probe_probs is not None:
                probe_mode = str(getattr(self.config, "probe_mode", "blend"))
                return blend_proto_and_probe_scores(
                    proto_scores=proto_scores,
                    probe_probs=probe_probs,
                    weight=weight,
                    probe_mode=probe_mode,  # type: ignore[arg-type]
                    label_mode=self.label_mode.value,
                )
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
            [confidence[idx][pos_mask[idx]].mean() for idx in cand_local],
            dim=0,
        )
        return cand_local.tolist(), cand_pos, cand_confs

    def _resolve_ensemble_weights(
        self,
        emb_norms: Sequence[torch.Tensor],
        labeled_indices: list[int],
        pool_indices: list[int],
        sample_ids: Sequence[str],
        assignments: Mapping[str, LabelAssignment],
        classes: Sequence[str],
        ensemble_weights_override: Sequence[float] | None = None,
    ) -> list[float] | None:
        """Resolve static or adaptive per-backbone reliability weights for M >= 2."""
        if len(emb_norms) < 2:
            return None
        if ensemble_weights_override is not None:
            return [float(w) for w in ensemble_weights_override]
        if self.config.ensemble_weights is not None:
            return [float(w) for w in self.config.ensemble_weights]
        if (
            not bool(getattr(self.config, "adaptive_ensemble_weights", True))
            or self.label_mode != LabelMode.SINGLE_LABEL
            or len(labeled_indices) < 2
        ):
            return None

        cls_to_idx = {c: i for i, c in enumerate(classes)}
        clean_idx: list[int] = []
        clean_tgt: list[int] = []
        for idx in labeled_indices:
            item = assignments[sample_ids[idx]]
            if item.status in ("seed", "reviewed") and item.labels and item.labels[0] in cls_to_idx:
                clean_idx.append(idx)
                clean_tgt.append(cls_to_idx[item.labels[0]])

        if len(set(clean_tgt)) < 2:
            clean_idx = []
            clean_tgt = []
            for idx in labeled_indices:
                item = assignments[sample_ids[idx]]
                if item.labels and item.labels[0] in cls_to_idx:
                    clean_idx.append(idx)
                    clean_tgt.append(cls_to_idx[item.labels[0]])

        if len(set(clean_tgt)) < 2:
            return None

        return estimate_backbone_weights(
            embeddings_list=emb_norms,
            labeled_indices=clean_idx,
            labeled_targets=clean_tgt,
            num_classes=len(classes),
            unlabeled_indices=pool_indices,
            temperature=float(getattr(self.config, "ensemble_weight_temperature", 0.15)),
            min_weight_floor=float(getattr(self.config, "ensemble_weight_floor", 0.20)),
        )

    def _estimate_zero_shot_reliability(
        self,
        zero_shot_scores: torch.Tensor | None,
        sample_ids: Sequence[str],
        assignments: Mapping[str, LabelAssignment],
        classes: Sequence[str],
        zero_shot_classes: Sequence[str] | None = None,
    ) -> float:
        """Estimate zero-shot reliability on clean seeds in [0.0, 1.5] to suppress domain-shift noise."""
        if zero_shot_scores is None or not bool(getattr(self.config, "adaptive_zero_shot_prior", True)):
            return 1.0
        if zero_shot_scores.ndim != 2 or zero_shot_scores.shape[0] != len(sample_ids):
            return 1.0
        src_classes = list(classes) if zero_shot_classes is None else [str(c) for c in zero_shot_classes]
        if not src_classes or zero_shot_scores.shape[1] != len(src_classes):
            return 1.0

        seed_indices = [
            idx
            for idx, sid in enumerate(sample_ids)
            if assignments.get(sid) is not None
            and assignments[sid].status in ("seed", "reviewed")
            and len(assignments[sid].labels) > 0
        ]
        if not seed_indices:
            return 1.0

        zs_seeds = zero_shot_scores[seed_indices].to(dtype=torch.float32)
        if self.label_mode == LabelMode.SINGLE_LABEL:
            top_cols = torch.argmax(zs_seeds, dim=-1).tolist()
            correct = 0
            for row_i, global_idx in enumerate(seed_indices):
                pred_lbl = src_classes[int(top_cols[row_i])]
                gt_lbls = assignments[sample_ids[global_idx]].labels
                if gt_lbls and pred_lbl == str(gt_lbls[0]):
                    correct += 1
            zs_seed_acc = float(correct) / float(len(seed_indices))
            chance = 1.0 / float(max(2, len(classes)))
            rel = max(0.0, min(1.0, (zs_seed_acc - chance) / max(1.0 - chance, 1e-6)))
            if zs_seed_acc < max(0.45, 2.0 * chance):
                return float(rel * rel)
            if len(classes) >= 20 and zs_seed_acc >= 0.45:
                return float(min(1.5, 1.0 + 0.5 * rel))
            return float(rel)

        row_medians = zs_seeds.median(dim=-1, keepdim=True).values
        pred_mask = zs_seeds > (row_medians + 0.05)
        jaccards: list[float] = []
        for row_i, global_idx in enumerate(seed_indices):
            pred_top = [src_classes[c_i] for c_i, flag in enumerate(pred_mask[row_i].tolist()) if flag]
            gt_lbls = assignments[sample_ids[global_idx]].labels
            err = compute_label_set_error(
                pred_top,
                gt_lbls,
                label_mode=LabelMode.MULTI_LABEL,
                multilabel_error_metric="jaccard",
            )
            jaccards.append(1.0 - err)
        mean_jaccard = float(sum(jaccards) / len(jaccards))
        if mean_jaccard < 0.25:
            return 0.0
        return max(0.0, min(1.0, mean_jaccard))

    def _apply_zero_shot_prior(
        self,
        scores: torch.Tensor,
        zero_shot_scores: torch.Tensor | None,
        pool_indices: list[int],
        assignments: Mapping[str, LabelAssignment],
        classes: Sequence[str],
        zero_shot_classes: Sequence[str] | None = None,
        zero_shot_reliability: float = 1.0,
    ) -> torch.Tensor:
        """Warm-start pool scores with FP32 temperature-scaled zero-shot prior aligned to classes."""
        if zero_shot_scores is None or not pool_indices:
            return scores
        prior_w = float(getattr(self.config, "zero_shot_prior_weight", 0.35))
        prior_w_eff = min(0.65, prior_w * max(0.0, float(zero_shot_reliability)))
        if prior_w_eff <= 0.0:
            return scores

        clean_counts: dict[str, int] = {c: 0 for c in classes}
        for item in assignments.values():
            if item.status in ("seed", "reviewed"):
                for lbl in item.labels:
                    if lbl in clean_counts:
                        clean_counts[lbl] += 1
        min_clean_per_class = min(clean_counts.values()) if clean_counts else 0
        if min_clean_per_class >= 5:
            return scores

        scores_fp32 = scores.to(dtype=torch.float32)
        src_classes = list(classes) if zero_shot_classes is None else [str(c) for c in zero_shot_classes]
        if zero_shot_scores.ndim != 2 or zero_shot_scores.shape[1] != len(src_classes):
            raise ValueError(
                f"zero_shot_scores column count ({zero_shot_scores.shape[1] if zero_shot_scores.ndim == 2 else 'invalid'}) "
                f"must match zero_shot_classes ({len(src_classes)})."
            )
        if not src_classes:
            return scores_fp32.clamp(0.0, 1.0)

        w_zs = min(1.0, prior_w_eff / float(max(1, min_clean_per_class)))
        zs_raw = zero_shot_scores[pool_indices].to(device=scores.device, dtype=torch.float32)
        temperature = 0.10
        if self.label_mode == LabelMode.MULTI_LABEL:
            zs_centered = zs_raw - zs_raw.median(dim=-1, keepdim=True).values
            zs_norm = torch.sigmoid(zs_centered / temperature)
        else:
            zs_probs = torch.softmax(zs_raw / temperature, dim=-1)
            zs_norm = calibrate_multiclass_probs_fp32(zs_probs) if len(src_classes) >= 2 else zs_probs

        if src_classes == [str(c) for c in classes]:
            zs_aligned = zs_norm
        else:
            zs_to_idx = {name: idx for idx, name in enumerate(src_classes)}
            # Keep model scores as neutral fallback for classes absent from zero_shot_classes.
            zs_aligned = scores_fp32.clone()
            for cls_idx, cls_name in enumerate(classes):
                src_idx = zs_to_idx.get(str(cls_name))
                if src_idx is not None:
                    zs_aligned[:, cls_idx] = zs_norm[:, src_idx]

        return ((1.0 - w_zs) * scores_fp32 + w_zs * zs_aligned).clamp(0.0, 1.0)

    def _score_ensemble_pool(
        self,
        banks: Sequence[PrototypeBank],
        emb_norms: Sequence[torch.Tensor],
        pool_indices: list[int],
        labeled_indices: list[int],
        sample_ids: Sequence[str],
        assignments: Mapping[str, LabelAssignment],
        *,
        ensemble_weights: Sequence[float] | None = None,
        probe_cache: dict[Any, SecondaryLinearProbe | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute per-backbone pool scores and fuse them when M >= 2."""
        per_backbone_scores = [
            self._score_pool(
                bank=b_m,
                emb_norm=e_m,
                pool_indices=pool_indices,
                labeled_indices=labeled_indices,
                sample_ids=sample_ids,
                assignments=assignments,
                probe_cache=probe_cache,
                backbone_idx=b_idx,
            )
            for b_idx, (b_m, e_m) in enumerate(zip(banks, emb_norms))
        ]
        if len(per_backbone_scores) == 1:
            return per_backbone_scores[0], None
        fuse_mode: Literal["softmax", "vote"] = (
            "vote" if self.config.ensemble_mode == "vote" else "softmax"
        )
        eff_weights = ensemble_weights if ensemble_weights is not None else self.config.ensemble_weights
        return fuse_ensemble_scores(
            per_backbone_scores=per_backbone_scores,
            mode=fuse_mode,
            weights=eff_weights,
            temperature=float(self.config.ensemble_temperature),
            label_mode=self.label_mode.value,
            calibrate_confidence=bool(getattr(self.config, "ensemble_calibrate_confidence", True)),
        )

    def _update_banks_dynamic(
        self,
        banks: Sequence[PrototypeBank],
        emb_norms: Sequence[torch.Tensor],
        cluster_class_indices: Mapping[tuple[str, int], list[int]],
    ) -> None:
        """Update dynamic prototypes across all backbone banks."""
        for b_m, e_m in zip(banks, emb_norms):
            for (cls_name, _cid), idx_list in sorted(cluster_class_indices.items()):
                if idx_list:
                    b_m.update_dynamic(cls_name, e_m[idx_list])

    def step_round(
        self,
        round_idx: int,
        embeddings: torch.Tensor | Sequence[torch.Tensor],
        sample_ids: Sequence[str],
        bank: PrototypeBank | Sequence[PrototypeBank],
        assignments: dict[str, LabelAssignment],
        current_tau_sim: float,
        auditor: BaseAuditor,
        consecutive_rollbacks: int = 0,
        session_store: SessionStore | None = None,
        session_id: str | None = None,
        effective_tau_margin: float | None = None,
        zero_shot_scores: torch.Tensor | None = None,
        zero_shot_classes: Sequence[str] | None = None,
        ensemble_weights_override: Sequence[float] | None = None,
        total_auto_accepted: int = 0,
        last_audit_error_rate: float | None = None,
        remaining_audit_budget: int | None = None,
        probe_cache: dict[Any, Any] | None = None,
        consecutive_low_yield_rounds: int = 0,
    ) -> dict[str, Any]:
        """Execute one Bloom round (score, cluster/filter, audit, rollback/commit, prototype update)."""
        n_total = len(sample_ids)
        raw_emb_list = [embeddings] if isinstance(embeddings, torch.Tensor) else list(embeddings)
        bank_list = [bank] if isinstance(bank, PrototypeBank) else list(bank)
        if not raw_emb_list or len(raw_emb_list) != len(bank_list):
            raise ValueError(
                f"Expected matching non-empty embeddings ({len(raw_emb_list)}) and banks ({len(bank_list)})."
            )
        emb_norms: list[torch.Tensor] = []
        for idx, emb in enumerate(raw_emb_list):
            if emb.ndim != 2 or emb.shape[0] != n_total:
                raise ValueError(
                    f"embeddings[{idx}] must have shape [{n_total}, D], got {tuple(emb.shape)}."
                )
            emb_norms.append(l2_normalize_fp32(emb))

        work_assignments = dict(assignments)
        classes = bank_list[0].classes
        tau_sim = float(current_tau_sim)
        if zero_shot_scores is not None:
            expected_zs_cols = len(zero_shot_classes) if zero_shot_classes is not None else len(classes)
            if zero_shot_scores.ndim != 2 or zero_shot_scores.shape != (n_total, expected_zs_cols):
                raise ValueError(
                    f"zero_shot_scores must have shape [{n_total}, {expected_zs_cols}], "
                    f"got {tuple(zero_shot_scores.shape)}."
                )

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
                "consecutive_low_yield_rounds": consecutive_low_yield_rounds,
                "rolled_back": False,
                "new_accepted": 0,
                "audit_reviewed": 0,
                "should_stop": True,
                "stop_reason": "pool_exhausted",
                "ensemble_weights": ensemble_weights_override,
            }

        labeled_indices = [
            i
            for i, sid in enumerate(sample_ids)
            if work_assignments[sid].status in ("seed", "auto", "reviewed")
            and len(work_assignments[sid].labels) > 0
        ]
        eff_ensemble_weights = self._resolve_ensemble_weights(
            emb_norms=emb_norms,
            labeled_indices=labeled_indices,
            pool_indices=pool_indices,
            sample_ids=sample_ids,
            assignments=work_assignments,
            classes=classes,
            ensemble_weights_override=ensemble_weights_override,
        )
        cluster_emb_all = (
            emb_norms[0]
            if len(emb_norms) == 1
            else concat_ensemble_embeddings(emb_norms, weights=eff_ensemble_weights)
        )

        bank_snapshots = [b_m.snapshot() for b_m in bank_list]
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

        scores, agreement = self._score_ensemble_pool(
            banks=bank_list,
            emb_norms=emb_norms,
            pool_indices=pool_indices,
            labeled_indices=labeled_indices,
            sample_ids=sample_ids,
            assignments=work_assignments,
            ensemble_weights=eff_ensemble_weights,
            probe_cache=probe_cache,
        )
        zs_rel = (
            self._estimate_zero_shot_reliability(
                zero_shot_scores=zero_shot_scores,
                sample_ids=sample_ids,
                assignments=work_assignments,
                classes=classes,
                zero_shot_classes=zero_shot_classes,
            )
            if zero_shot_scores is not None
            else 1.0
        )
        scores = self._apply_zero_shot_prior(
            scores=scores,
            zero_shot_scores=zero_shot_scores,
            pool_indices=pool_indices,
            assignments=work_assignments,
            classes=classes,
            zero_shot_classes=zero_shot_classes,
            zero_shot_reliability=zs_rel,
        )
        cand_local, cand_preds, cand_confs = self._select_round_candidates(
            scores=scores,
            pool_emb=cluster_emb_all[pool_indices],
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
            next_low_yield = (
                consecutive_low_yield_rounds + 1
                if (total_auto_accepted > 0 and summary.coverage >= 0.75)
                else consecutive_low_yield_rounds
            )
            should_stop = not can_lower
            stop_reason_zero: str | None = None if can_lower else "no_candidates_at_tau_min"
            max_low_yield = int(getattr(self.config, "max_low_yield_rounds", 2))
            if not should_stop and max_low_yield > 0 and next_low_yield >= max_low_yield:
                should_stop = True
                stop_reason_zero = "low_yield_convergence"
            return {
                "summary": summary,
                "assignments": work_assignments,
                "next_tau_sim": next_tau_sim,
                "consecutive_rollbacks": consecutive_rollbacks,
                "consecutive_low_yield_rounds": next_low_yield,
                "rolled_back": False,
                "new_accepted": 0,
                "audit_reviewed": 0,
                "should_stop": should_stop,
                "stop_reason": stop_reason_zero,
                "ensemble_weights": eff_ensemble_weights,
            }

        cand_global_indices = [pool_indices[loc] for loc in cand_local]
        cand_margins: torch.Tensor | None = None
        if self.label_mode == LabelMode.SINGLE_LABEL and scores.shape[1] >= 2:
            top2_vals = torch.topk(scores[cand_local], k=2, dim=-1).values
            cand_margins = top2_vals[:, 0] - top2_vals[:, 1]
        cand_agreements = agreement[cand_local] if agreement is not None else None

        clusterer = BloomClusterer(
            min_cluster_size=self.config.min_cluster_size,
            rho=self.config.rho,
            seed=self.config.seed + round_idx,
            backend=self.config.cluster_backend,
            hdbscan_max_dim=self.config.hdbscan_max_dim,
            hdbscan_max_samples=self.config.hdbscan_max_samples,
        )
        high_conf_threshold = min(self.config.tau_max, tau_sim + 0.05)
        eff_margin_val = float(self.config.tau_margin if effective_tau_margin is None else effective_tau_margin)
        filter_res = clusterer.filter_candidates(
            candidate_embeddings=cluster_emb_all[cand_global_indices],
            candidate_preds=cand_preds,
            candidate_confidences=cand_confs,
            num_classes=len(classes),
            high_conf_threshold=high_conf_threshold,
            label_mode=self.label_mode,
            candidate_margins=cand_margins,
            candidate_agreements=cand_agreements,
            bypass_conf_threshold=high_conf_threshold,
            bypass_margin_threshold=eff_margin_val,
            agreement_threshold=float(getattr(self.config, "ensemble_agreement_threshold", 0.75)),
            adaptive_cluster_size=bool(getattr(self.config, "adaptive_cluster_size", True)),
            high_conf_bypass=bool(getattr(self.config, "high_conf_bypass", True)),
            multilabel_rho=float(getattr(self.config, "multilabel_rho", 0.50)),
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

        audit_min = max(0, int(getattr(self.config, "audit_min_samples", 3)))
        cur_cov = self._compute_coverage(work_assignments, n_total)
        if (
            total_auto_accepted > 0
            and cur_cov >= 0.85
            and last_audit_error_rate is not None
            and float(last_audit_error_rate) > self.config.eps
            and len(proposed_assignments) < max(audit_min, int(n_total * max(0.005, float(self.config.delta))))
        ):
            summary = RoundSummary(
                round_idx=round_idx,
                accepted_count=0,
                unknown_count=self._count_status(work_assignments, "unknown"),
                review_count=self._count_status(work_assignments, "review_queue"),
                audit_error_rate=float(last_audit_error_rate),
                rolled_back=False,
                tau_sim_used=tau_sim,
                coverage=cur_cov,
            )
            if session_store is not None:
                session_store.log_round(summary, session_id=session_id)
            return {
                "summary": summary,
                "assignments": work_assignments,
                "next_tau_sim": tau_sim,
                "consecutive_rollbacks": consecutive_rollbacks,
                "consecutive_low_yield_rounds": consecutive_low_yield_rounds,
                "rolled_back": False,
                "new_accepted": 0,
                "audit_reviewed": 0,
                "should_stop": True,
                "stop_reason": "tail_noise_guard",
                "ensemble_weights": eff_ensemble_weights,
            }

        round_updates = proposed_assignments + review_assignments
        if session_store is not None:
            session_store.save_assignments(round_idx, round_updates, session_id=session_id)

        audit_ratio = float(getattr(self.config, "audit_ratio", 1.0))
        budget_exhausted = remaining_audit_budget is not None and int(remaining_audit_budget) <= 0
        if (
            not proposed_assignments
            or budget_exhausted
            or (audit_min > 0 and len(proposed_assignments) < audit_min)
        ):
            reviewed_list: list[LabelAssignment] = []
            audit_error_rate = 0.0
        elif hasattr(auditor, "sample_size"):
            orig_sample_size = auditor.sample_size
            target_size = int(orig_sample_size)
            if 0.0 < audit_ratio < 1.0:
                target_size = min(
                    target_size,
                    max(max(1, audit_min), math.ceil(len(proposed_assignments) * audit_ratio)),
                )
            if bool(getattr(self.config, "adaptive_audit_budget", True)):
                class_cap = max(max(4, audit_min), min(target_size, len(classes) * 2))
                if (
                    last_audit_error_rate is not None
                    and float(last_audit_error_rate) <= self.config.eps * 0.5
                ):
                    target_size = min(
                        target_size,
                        max(audit_min, min(class_cap, max(4, len(classes)))),
                    )
                elif last_audit_error_rate is None or float(last_audit_error_rate) <= self.config.eps:
                    target_size = min(target_size, class_cap)
            if remaining_audit_budget is not None:
                target_size = min(target_size, max(1, int(remaining_audit_budget)))
            try:
                auditor.sample_size = target_size
                reviewed_list, raw_error_rate = auditor.audit(proposed_assignments, round_idx=round_idx)
            finally:
                auditor.sample_size = orig_sample_size
            audit_error_rate = max(0.0, min(1.0, float(raw_error_rate)))
        else:
            reviewed_list, raw_error_rate = auditor.audit(proposed_assignments, round_idx=round_idx)
            audit_error_rate = max(0.0, min(1.0, float(raw_error_rate)))

        id_to_global = {sid: idx for idx, sid in enumerate(sample_ids)}
        sid_to_cid = {
            sample_ids[cand_global_indices[k]]: int(filter_res.cluster_ids[k].item())
            for k in range(len(cand_global_indices))
        }
        classes_set = set(classes)
        rollback_mode = str(getattr(self.config, "rollback_mode", "cluster_soft"))
        n_audited = len(reviewed_list)
        est_errors = int(round(audit_error_rate * n_audited))
        small_audit_ok = (
            rollback_mode == "cluster_soft"
            and 0 < n_audited < 10
            and _wilson_lower_bound(est_errors, n_audited, z=1.0) <= self.config.eps
        )

        if audit_error_rate > self.config.eps and not small_audit_ok:
            proposed_map = {item.sample_id: item for item in proposed_assignments}
            audit_metric = getattr(self.config, "multilabel_audit_metric", "jaccard")
            bad_cids = {
                sid_to_cid.get(item.sample_id, -1)
                for item in reviewed_list
                if item.sample_id in proposed_map
                and compute_label_set_error(
                    proposed_map[item.sample_id].labels,
                    item.labels,
                    label_mode=self.label_mode,
                    multilabel_error_metric=audit_metric,
                )
                >= 0.5
            }
            all_cids = {sid_to_cid.get(item.sample_id, -1) for item in proposed_assignments}
            clean_cids = all_cids - bad_cids
            audited_cids = {
                sid_to_cid.get(item.sample_id, -1)
                for item in reviewed_list
                if item.sample_id in proposed_map
            }
            audited_clean_cids = audited_cids - bad_cids
            is_cold_start = total_auto_accepted == 0 or cur_cov < 0.50
            if is_cold_start:
                max_soft_err = (
                    float(getattr(self.config, "multilabel_cold_start_soft_rollback_max_err", 0.60))
                    if self.label_mode == LabelMode.MULTI_LABEL
                    else float(getattr(self.config, "cold_start_soft_rollback_max_err", 0.40))
                )
            else:
                max_soft_err = min(0.5, max(0.40, float(self.config.eps) * 2.5))

            if self.label_mode == LabelMode.MULTI_LABEL and is_cold_start:
                high_err_guard_thr = min(
                    0.55,
                    float(getattr(self.config, "multilabel_cold_start_soft_rollback_max_err", 0.60)) - 0.05,
                )
            else:
                high_err_guard_thr = min(0.5, max(0.35, float(self.config.eps) * 2.5))

            large_high_err_commit = (
                len(proposed_assignments) / max(1, n_total) >= 0.30
                and audit_error_rate > high_err_guard_thr
            )
            if (
                rollback_mode == "cluster_soft"
                and audit_error_rate <= max_soft_err
                and len(all_cids) >= 2
                and len(bad_cids) >= 1
                and len(clean_cids) >= 1
                and (not large_high_err_commit or len(audited_clean_cids) >= 1)
            ):
                # Soft rollback: demote only offending clusters to review_queue and keep clean clusters.
                kept_clean: list[LabelAssignment] = []
                demoted_review: list[LabelAssignment] = []
                for item in proposed_assignments:
                    if sid_to_cid.get(item.sample_id, -1) in bad_cids:
                        demoted_review.append(
                            LabelAssignment(
                                sample_id=item.sample_id,
                                labels=list(item.labels),
                                source="bloom_review",
                                round_idx=round_idx,
                                confidence=item.confidence,
                                status="review_queue",
                            )
                        )
                    else:
                        kept_clean.append(item)

                soft_updates = kept_clean + demoted_review + review_assignments
                for item in soft_updates:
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
                if session_store is not None:
                    session_store.save_assignments(
                        round_idx, soft_updates + sanitized_reviewed, session_id=session_id
                    )

                committed_map = {item.sample_id: item for item in kept_clean}
                for item in sanitized_reviewed:
                    committed_map[item.sample_id] = item

                cluster_class_indices: dict[tuple[str, int], list[int]] = {}
                for sid, item in committed_map.items():
                    if item.status in ("auto", "reviewed") and item.labels:
                        g_idx = id_to_global[sid]
                        cid = sid_to_cid.get(sid, -1)
                        for lbl in item.labels:
                            if lbl in classes_set:
                                cluster_class_indices.setdefault((lbl, cid), []).append(g_idx)
                self._update_banks_dynamic(bank_list, emb_norms, cluster_class_indices)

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
                next_rollbacks = 0 if accepted_count > 0 else consecutive_rollbacks + 1
                next_tau_sim = min(
                    float(self.config.tau_max),
                    tau_sim + float(self.config.tau_step_up) * 0.5,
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
                remaining_pool = any(
                    work_assignments[sid].status in ("unknown", "review_queue")
                    for sid in sample_ids
                )
                new_ratio = accepted_count / max(1, n_total)
                next_low_yield = (
                    consecutive_low_yield_rounds + 1
                    if (total_auto_accepted > 0 and summary.coverage >= 0.75 and new_ratio < self.config.delta)
                    else 0
                )
                should_stop = not remaining_pool
                stop_reason_soft: str | None = "pool_exhausted" if not remaining_pool else None
                max_low_yield = int(getattr(self.config, "max_low_yield_rounds", 2))
                if remaining_pool and max_low_yield > 0 and next_low_yield >= max_low_yield:
                    should_stop = True
                    stop_reason_soft = "low_yield_convergence"
                return {
                    "summary": summary,
                    "assignments": work_assignments,
                    "next_tau_sim": next_tau_sim,
                    "consecutive_rollbacks": next_rollbacks,
                    "consecutive_low_yield_rounds": next_low_yield,
                    "rolled_back": False,
                    "new_accepted": accepted_count,
                    "audit_reviewed": audit_reviewed_count,
                    "should_stop": should_stop,
                    "stop_reason": stop_reason_soft,
                    "ensemble_weights": eff_ensemble_weights,
                }

            for b_m, snap_m in zip(bank_list, bank_snapshots):
                b_m.restore(snap_m)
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
                reviewed_class_indices: dict[tuple[str, int], list[int]] = {}
                for item in kept_reviewed:
                    g_idx = id_to_global.get(item.sample_id)
                    if g_idx is None:
                        continue
                    for lbl in item.labels:
                        if lbl in classes_set:
                            reviewed_class_indices.setdefault((lbl, -1), []).append(g_idx)
                self._update_banks_dynamic(bank_list, emb_norms, reviewed_class_indices)

            if total_auto_accepted == 0 and len(kept_reviewed) > 0 and audit_error_rate < 1.0:
                new_rollbacks = consecutive_rollbacks
            else:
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
            next_low_yield = consecutive_low_yield_rounds
            stop_reason_hard: str | None = "max_consecutive_rollbacks" if should_stop else None
            return {
                "summary": summary,
                "assignments": work_assignments,
                "next_tau_sim": next_tau_sim,
                "consecutive_rollbacks": new_rollbacks,
                "consecutive_low_yield_rounds": next_low_yield,
                "rolled_back": True,
                "new_accepted": 0,
                "audit_reviewed": len(kept_reviewed),
                "should_stop": should_stop,
                "stop_reason": stop_reason_hard,
                "ensemble_weights": eff_ensemble_weights,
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
        committed_map = {item.sample_id: item for item in proposed_assignments}
        for item in sanitized_reviewed:
            committed_map[item.sample_id] = item

        cluster_class_indices = {}
        for sid, item in committed_map.items():
            if item.status in ("auto", "reviewed") and item.labels:
                g_idx = id_to_global[sid]
                cid = sid_to_cid.get(sid, -1)
                for lbl in item.labels:
                    if lbl in classes_set:
                        cluster_class_indices.setdefault((lbl, cid), []).append(g_idx)

        self._update_banks_dynamic(bank_list, emb_norms, cluster_class_indices)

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
        max_low_yield = int(getattr(self.config, "max_low_yield_rounds", 2))
        if total_auto_accepted > 0 and summary.coverage >= 0.75 and new_ratio < self.config.delta:
            next_low_yield = consecutive_low_yield_rounds + 1
        else:
            next_low_yield = 0

        if not remaining_pool:
            should_stop = True
            stop_reason: str | None = "pool_exhausted"
        elif new_ratio < self.config.delta and not can_lower_more:
            should_stop = True
            stop_reason = "delta_convergence"
        elif max_low_yield > 0 and next_low_yield >= max_low_yield:
            should_stop = True
            stop_reason = "low_yield_convergence"
        else:
            should_stop = False
            stop_reason = None

        return {
            "summary": summary,
            "assignments": work_assignments,
            "next_tau_sim": next_tau_sim,
            "consecutive_rollbacks": 0,
            "consecutive_low_yield_rounds": next_low_yield,
            "rolled_back": False,
            "new_accepted": accepted_count,
            "audit_reviewed": audit_reviewed_count,
            "should_stop": should_stop,
            "stop_reason": stop_reason,
            "ensemble_weights": eff_ensemble_weights,
        }

    def run(
        self,
        embeddings: torch.Tensor | Sequence[torch.Tensor],
        sample_ids: list[str],
        seed_labels: dict[str, list[str]],
        auditor: BaseAuditor,
        session: SessionStore | None = None,
        zero_shot_scores: torch.Tensor | None = None,
        zero_shot_classes: Sequence[str] | None = None,
        on_round_end: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Run iterative Bloom expansion with prototype updates, purity filtering, and audit rollback."""
        raw_emb_list = [embeddings] if isinstance(embeddings, torch.Tensor) else list(embeddings)
        if not raw_emb_list:
            raise ValueError("embeddings must contain at least one backbone tensor.")
        n_backbones = len(raw_emb_list)
        ensemble_mode = str(getattr(self.config, "ensemble_mode", "softmax"))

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
                "infer_tau_sim": float(self.config.tau_sim),
                "n_backbones": n_backbones,
                "ensemble_mode": ensemble_mode,
                "per_backbone_centers": [],
                "per_backbone_banks": [],
                "learned_ensemble_weights": None,
                "final_probes": [],
                "final_probe_weights": [],
            }

        per_backbone_norms: list[torch.Tensor] = []
        per_backbone_centers: list[torch.Tensor | None] = []
        center_flag = bool(getattr(self.config, "center_embeddings", False))
        for emb in raw_emb_list:
            if center_flag:
                e_norm, c_vec = center_and_normalize_fp32(emb)
            else:
                e_norm, c_vec = l2_normalize_fp32(emb), None
            per_backbone_norms.append(e_norm)
            per_backbone_centers.append(c_vec)

        if n_backbones >= 2 and ensemble_mode == "concat":
            fused_emb = concat_ensemble_embeddings(
                per_backbone_norms,
                weights=self.config.ensemble_weights,
            )
            model_embs: list[torch.Tensor] = [fused_emb]
        else:
            model_embs = per_backbone_norms

        banks: list[PrototypeBank] = []
        for e_norm in model_embs:
            bank_m = PrototypeBank(
                max_prototypes_per_class=self.config.max_prototypes_per_class,
                update_mode=self.config.prototype_update_mode,
                ema_momentum=self.config.ema_momentum,
                anchor_seeds=self.config.anchor_seeds,
                scoring_mode=self.config.scoring_mode,
                centroid_weight=self.config.centroid_weight,
            )
            bank_m.init_anchors(e_norm, sample_ids, seed_labels)
            banks.append(bank_m)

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
        learned_ensemble_weights: list[float] | None = None
        if getattr(self.config, "auto_calibrate_tau", False):
            unlabeled_indices = [
                i
                for i, sid in enumerate(sample_ids)
                if assignments[sid].status in ("unknown", "review_queue")
            ]
            labeled_init = [
                i
                for i, sid in enumerate(sample_ids)
                if assignments[sid].status in ("seed", "auto", "reviewed")
                and len(assignments[sid].labels) > 0
            ]
            if unlabeled_indices:
                per_scores = [
                    b_m.compute_class_scores(e_m[unlabeled_indices]).clamp(0.0, 1.0)
                    for b_m, e_m in zip(banks, model_embs)
                ]
                if len(per_scores) == 1:
                    init_scores = per_scores[0]
                else:
                    fuse_mode: Literal["softmax", "vote"] = (
                        "vote" if ensemble_mode == "vote" else "softmax"
                    )
                    init_weights = self._resolve_ensemble_weights(
                        emb_norms=model_embs,
                        labeled_indices=labeled_init,
                        pool_indices=unlabeled_indices,
                        sample_ids=sample_ids,
                        assignments=assignments,
                        classes=banks[0].classes,
                    )
                    learned_ensemble_weights = init_weights
                    init_scores, _ = fuse_ensemble_scores(
                        per_backbone_scores=per_scores,
                        mode=fuse_mode,
                        weights=init_weights,
                        temperature=float(self.config.ensemble_temperature),
                        label_mode=self.label_mode.value,
                        calibrate_confidence=bool(
                            getattr(self.config, "ensemble_calibrate_confidence", True)
                        ),
                    )
                if zero_shot_scores is not None:
                    zs_rel_init = self._estimate_zero_shot_reliability(
                        zero_shot_scores=zero_shot_scores,
                        sample_ids=sample_ids,
                        assignments=assignments,
                        classes=banks[0].classes,
                        zero_shot_classes=zero_shot_classes,
                    )
                    init_scores = self._apply_zero_shot_prior(
                        scores=init_scores,
                        zero_shot_scores=zero_shot_scores,
                        pool_indices=unlabeled_indices,
                        assignments=assignments,
                        classes=banks[0].classes,
                        zero_shot_classes=zero_shot_classes,
                        zero_shot_reliability=zs_rel_init,
                    )
                eff_cal_quantile = (
                    min(float(self.config.calibrate_quantile), 0.50)
                    if self.label_mode == LabelMode.MULTI_LABEL
                    else float(self.config.calibrate_quantile)
                )
                init_tau_sim, eff_tau_margin = calibrate_tau_thresholds(
                    init_scores,
                    tau_min=float(self.config.tau_min),
                    tau_max=float(self.config.tau_max),
                    target_quantile=eff_cal_quantile,
                    tau_margin=float(self.config.tau_margin),
                    label_mode=self.label_mode.value,
                )
                if self.label_mode == LabelMode.MULTI_LABEL:
                    init_tau_sim = min(init_tau_sim, max(float(self.config.tau_min), 0.55))

        rounds: list[RoundSummary] = []
        tau_sim = float(init_tau_sim)
        consecutive_rollbacks = 0
        consecutive_low_yield_rounds = 0
        probe_cache: dict[Any, Any] = {}
        min_accepted_tau_sim: float | None = None
        total_auto_accepted = 0
        last_audit_error_rate: float | None = None
        last_stop_reason: str | None = None
        max_total_queries = getattr(self.config, "audit_max_total_queries", None)
        initial_human_queries = int(auditor.total_human_queries)

        step_embs: torch.Tensor | Sequence[torch.Tensor] = (
            model_embs[0] if len(model_embs) == 1 else model_embs
        )
        step_banks: PrototypeBank | Sequence[PrototypeBank] = (
            banks[0] if len(banks) == 1 else banks
        )

        for round_idx in range(1, self.config.max_rounds + 1):
            has_pool = any(
                assignments[sid].status in ("unknown", "review_queue")
                for sid in sample_ids
            )
            if not has_pool:
                break

            used_queries = int(auditor.total_human_queries) - initial_human_queries
            remaining_budget = (
                None if max_total_queries is None else max(0, int(max_total_queries) - used_queries)
            )
            step_res = self.step_round(
                round_idx=round_idx,
                embeddings=step_embs,
                sample_ids=sample_ids,
                bank=step_banks,
                assignments=assignments,
                current_tau_sim=tau_sim,
                auditor=auditor,
                consecutive_rollbacks=consecutive_rollbacks,
                session_store=session,
                effective_tau_margin=eff_tau_margin,
                zero_shot_scores=zero_shot_scores,
                zero_shot_classes=zero_shot_classes,
                total_auto_accepted=total_auto_accepted,
                last_audit_error_rate=last_audit_error_rate,
                remaining_audit_budget=remaining_budget,
                probe_cache=probe_cache,
                consecutive_low_yield_rounds=consecutive_low_yield_rounds,
            )
            assignments = step_res["assignments"]
            rounds.append(step_res["summary"])
            tau_sim = float(step_res["next_tau_sim"])
            consecutive_rollbacks = int(step_res["consecutive_rollbacks"])
            consecutive_low_yield_rounds = int(step_res.get("consecutive_low_yield_rounds", 0))
            last_stop_reason = step_res.get("stop_reason")
            if step_res.get("ensemble_weights") is not None:
                learned_ensemble_weights = list(step_res["ensemble_weights"])
            if not step_res["rolled_back"] and int(step_res["new_accepted"]) > 0:
                total_auto_accepted += int(step_res["new_accepted"])
                used_tau = float(step_res["summary"].tau_sim_used)
                min_accepted_tau_sim = (
                    used_tau if min_accepted_tau_sim is None else min(min_accepted_tau_sim, used_tau)
                )
            if int(step_res["audit_reviewed"]) > 0 or step_res["rolled_back"]:
                last_audit_error_rate = float(step_res["summary"].audit_error_rate)
            if on_round_end is not None:
                on_round_end(step_res)
            if step_res["should_stop"]:
                break

        # Conservative cold-start recovery pass when the loop ends with zero auto-labels after rollback collapse.
        had_rollback = any(r.rolled_back for r in rounds)
        all_hard_failed = (
            last_stop_reason == "max_consecutive_rollbacks"
            and len(rounds) > 0
            and all(r.rolled_back and r.audit_error_rate >= 1.0 for r in rounds)
        )
        if self._count_status(assignments, "auto") == 0 and had_rollback and not all_hard_failed:
            pool_indices = [
                i
                for i, sid in enumerate(sample_ids)
                if assignments[sid].status in ("unknown", "review_queue")
            ]
            if pool_indices:
                labeled_indices = [
                    i
                    for i, sid in enumerate(sample_ids)
                    if assignments[sid].status in ("seed", "auto", "reviewed")
                    and len(assignments[sid].labels) > 0
                ]
                classes = banks[0].classes
                eff_w = self._resolve_ensemble_weights(
                    emb_norms=model_embs,
                    labeled_indices=labeled_indices,
                    pool_indices=pool_indices,
                    sample_ids=sample_ids,
                    assignments=assignments,
                    classes=classes,
                )
                if eff_w is not None:
                    learned_ensemble_weights = eff_w
                rec_scores, rec_agreement = self._score_ensemble_pool(
                    banks=banks,
                    emb_norms=model_embs,
                    pool_indices=pool_indices,
                    labeled_indices=labeled_indices,
                    sample_ids=sample_ids,
                    assignments=assignments,
                    ensemble_weights=eff_w,
                    probe_cache=probe_cache,
                )
                rec_zs_rel = (
                    self._estimate_zero_shot_reliability(
                        zero_shot_scores=zero_shot_scores,
                        sample_ids=sample_ids,
                        assignments=assignments,
                        classes=classes,
                        zero_shot_classes=zero_shot_classes,
                    )
                    if zero_shot_scores is not None
                    else 1.0
                )
                rec_scores = self._apply_zero_shot_prior(
                    scores=rec_scores,
                    zero_shot_scores=zero_shot_scores,
                    pool_indices=pool_indices,
                    assignments=assignments,
                    classes=classes,
                    zero_shot_classes=zero_shot_classes,
                    zero_shot_reliability=rec_zs_rel,
                )
                rec_tau = max(
                    float(self.config.tau_min),
                    min(float(tau_sim), float(init_tau_sim)),
                )
                rec_margin = max(float(eff_tau_margin), 0.10)
                rec_cluster_emb = (
                    model_embs[0]
                    if len(model_embs) == 1
                    else concat_ensemble_embeddings(model_embs, weights=eff_w)
                )
                cand_local, cand_preds, cand_confs = self._select_round_candidates(
                    scores=rec_scores,
                    pool_emb=rec_cluster_emb[pool_indices],
                    tau_sim=rec_tau,
                    classes=classes,
                    tau_margin=rec_margin,
                )
                if cand_local:
                    agree_thresh = float(getattr(self.config, "ensemble_agreement_threshold", 0.75))
                    rec_round_idx = len(rounds) + 1
                    rec_updates: list[LabelAssignment] = []
                    rec_class_indices: dict[tuple[str, int], list[int]] = {}
                    for k, loc in enumerate(cand_local):
                        if rec_agreement is not None and float(rec_agreement[loc].item()) < agree_thresh:
                            continue
                        g_idx = pool_indices[loc]
                        sid = sample_ids[g_idx]
                        conf = max(0.0, min(1.0, float(cand_confs[k].item())))
                        if self.label_mode == LabelMode.SINGLE_LABEL:
                            pred_lbls = [classes[int(cand_preds[k].item())]]
                        else:
                            pred_lbls = [
                                classes[c_i] for c_i, flag in enumerate(cand_preds[k].tolist()) if flag
                            ]
                        if not pred_lbls:
                            continue
                        item = LabelAssignment(
                            sample_id=sid,
                            labels=pred_lbls,
                            source="auto",
                            round_idx=rec_round_idx,
                            confidence=conf,
                            status="auto",
                        )
                        assignments[sid] = item
                        rec_updates.append(item)
                        for lbl in pred_lbls:
                            rec_class_indices.setdefault((lbl, -1), []).append(g_idx)

                    if rec_updates:
                        self._update_banks_dynamic(banks, model_embs, rec_class_indices)
                        if session is not None:
                            session.save_assignments(rec_round_idx, rec_updates)
                        min_accepted_tau_sim = (
                            rec_tau
                            if min_accepted_tau_sim is None
                            else min(min_accepted_tau_sim, rec_tau)
                        )
                        rec_summary = RoundSummary(
                            round_idx=rec_round_idx,
                            accepted_count=len(rec_updates),
                            unknown_count=self._count_status(assignments, "unknown"),
                            review_count=self._count_status(assignments, "review_queue"),
                            audit_error_rate=0.0,
                            rolled_back=False,
                            tau_sim_used=rec_tau,
                            coverage=self._compute_coverage(assignments, n_total),
                        )
                        rounds.append(rec_summary)
                        if session is not None:
                            session.log_round(rec_summary)

        final_labeled = [
            i
            for i, sid in enumerate(sample_ids)
            if assignments[sid].status in ("seed", "auto", "reviewed")
            and len(assignments[sid].labels) > 0
        ]
        final_probes: list[SecondaryLinearProbe | None] = []
        final_probe_weights: list[float] = []
        for b_idx, (b_m, e_m) in enumerate(zip(banks, model_embs)):
            probe_m, weight_m = self._fit_or_get_probe(
                bank=b_m,
                emb_norm=e_m,
                labeled_indices=final_labeled,
                sample_ids=sample_ids,
                assignments=assignments,
                probe_cache=probe_cache,
                backbone_idx=b_idx,
            )
            final_probes.append(probe_m)
            final_probe_weights.append(float(weight_m))

        infer_tau_sim = (
            float(min_accepted_tau_sim) if min_accepted_tau_sim is not None else float(init_tau_sim)
        )
        return {
            "assignments": assignments,
            "rounds": rounds,
            "human_cost": int(auditor.total_human_queries),
            "coverage": self._compute_coverage(assignments, n_total),
            "calibrated_tau_sim": float(init_tau_sim),
            "calibrated_tau_margin": float(eff_tau_margin),
            "embedding_center": per_backbone_centers[0] if per_backbone_centers else None,
            "final_tau_sim": float(tau_sim),
            "infer_tau_sim": infer_tau_sim,
            "n_backbones": n_backbones,
            "ensemble_mode": ensemble_mode,
            "per_backbone_centers": per_backbone_centers,
            "per_backbone_banks": banks,
            "learned_ensemble_weights": learned_ensemble_weights,
            "final_probes": final_probes,
            "final_probe_weights": final_probe_weights,
        }
