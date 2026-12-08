"""Baselines B0-B8 runner under the unified OracleAuditor protocol."""

from __future__ import annotations

import copy
import gc
import time
import warnings
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from Sproutly.Core.schemas import (
    AdaptConfig,
    BloomConfig,
    LabelAssignment,
    LabelMode,
    SampleRecord,
)
from Sproutly.Engine.bloom_loop import BloomEngine, PrototypeBank, SecondaryLinearProbe
from Sproutly.Engine.evaluator import compute_cost_curve_auc, evaluate_predictions
from Sproutly.Engine.oracle import OracleAuditor
from Sproutly.Modules.bloom_ops import (
    calibrate_tau_thresholds,
    center_and_normalize_fp32,
    cosine_prototype_scores,
    l2_normalize_fp32,
    select_candidates_multi_label,
    select_candidates_single_label,
)

try:
    from sklearn.cluster import KMeans as _SklearnKMeans
    from sklearn.semi_supervised import LabelSpreading as _SklearnLabelSpreading

    HAS_SKLEARN = True
except ImportError:  # pragma: no cover - optional fallback
    _SklearnKMeans = None
    _SklearnLabelSpreading = None
    HAS_SKLEARN = False

SUPPORTED_BASELINES: tuple[str, ...] = (
    "B0",
    "B1",
    "B2",
    "B3",
    "B4",
    "B5",
    "B6",
    "B7",
    "B8",
)


def _normalize_label_mode(label_mode: LabelMode | str) -> LabelMode:
    if isinstance(label_mode, LabelMode):
        return label_mode
    return LabelMode(str(label_mode))


def sample_k_seeds(
    sample_ids: Sequence[str],
    ground_truth: Mapping[str, Sequence[str]],
    k: int,
    seed: int = 42,
    label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
) -> dict[str, list[str]]:
    """Sample up to k anchor seeds per class deterministically.

    Handles small datasets where available samples for a class are fewer than k.
    """
    _ = _normalize_label_mode(label_mode)
    rng = np.random.default_rng(seed)

    class_to_ids: dict[str, list[str]] = {}
    for sid in sample_ids:
        labels = list(ground_truth.get(sid, []))
        for lbl in labels:
            class_to_ids.setdefault(str(lbl), []).append(sid)

    selected_ids: list[str] = []
    seen: set[str] = set()
    for cls_name in sorted(class_to_ids.keys()):
        pool = class_to_ids[cls_name]
        if not pool or k <= 0:
            continue
        take = min(int(k), len(pool))
        chosen_idx = rng.choice(len(pool), size=take, replace=False)
        for idx in chosen_idx:
            sid = pool[int(idx)]
            if sid not in seen:
                seen.add(sid)
                selected_ids.append(sid)

    return {sid: list(ground_truth[sid]) for sid in selected_ids if sid in ground_truth}


def _build_seed_assignments(
    sample_ids: Sequence[str],
    seed_labels: Mapping[str, Sequence[str]],
) -> dict[str, LabelAssignment]:
    assignments: dict[str, LabelAssignment] = {}
    for sid in sample_ids:
        if sid in seed_labels and seed_labels[sid]:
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
                source="unknown",
                round_idx=0,
                confidence=0.0,
                status="unknown",
            )
    return assignments


def _collect_classes(
    seed_labels: Mapping[str, Sequence[str]],
    ground_truth: Mapping[str, Sequence[str]] | None = None,
) -> list[str]:
    classes: set[str] = set()
    for lbls in seed_labels.values():
        classes.update(str(lbl) for lbl in lbls if str(lbl))
    if not classes and ground_truth is not None:
        for lbls in ground_truth.values():
            classes.update(str(lbl) for lbl in lbls if str(lbl))
    return sorted(classes)


def _clone_task_for_adapt(task: Any) -> Any:
    """Create an isolated task clone so LoRA adaptation does not mutate the caller's backbone."""
    if task is None:
        return None

    # Temporarily detach non-deepcopyable handles (HF fast tokenizer, word segmenter, cache).
    task_tok = getattr(task, "tokenizer", None)
    task_cache = getattr(task, "cache", None)
    backbone = getattr(task, "_backbone", None)
    bb_tok = getattr(backbone, "tokenizer", None) if backbone is not None else None
    bb_seg = getattr(backbone, "word_segmenter", None) if backbone is not None else None

    def _detach() -> None:
        if hasattr(task, "tokenizer"):
            task.tokenizer = None
        if hasattr(task, "cache"):
            task.cache = None
        if backbone is not None:
            if hasattr(backbone, "tokenizer"):
                backbone.tokenizer = None
            if hasattr(backbone, "word_segmenter"):
                backbone.word_segmenter = None

    def _restore(target_task: Any, *, restore_cache: bool) -> None:
        if hasattr(target_task, "tokenizer"):
            target_task.tokenizer = task_tok
        if restore_cache and hasattr(target_task, "cache"):
            target_task.cache = task_cache
        target_bb = getattr(target_task, "_backbone", None)
        if target_bb is not None:
            if hasattr(target_bb, "tokenizer"):
                target_bb.tokenizer = bb_tok
            if hasattr(target_bb, "word_segmenter"):
                target_bb.word_segmenter = bb_seg

    _detach()
    try:
        cloned = copy.deepcopy(task)
        _restore(cloned, restore_cache=False)
        return cloned
    except Exception:
        cloned = copy.copy(task)
        if hasattr(cloned, "cache"):
            cloned.cache = None
        if backbone is not None:
            try:
                cloned._backbone = copy.deepcopy(backbone)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to isolate backbone clone for {type(task).__name__}: {exc}"
                ) from exc
        _restore(cloned, restore_cache=False)
        return cloned
    finally:
        _restore(task, restore_cache=True)


def _kmeans_cluster_ids(
    embeddings_np: np.ndarray,
    n_clusters: int,
    seed: int,
) -> np.ndarray:
    """Cluster normalized embeddings [N, D] into n_clusters IDs."""
    n_samples = embeddings_np.shape[0]
    k = max(1, min(int(n_clusters), n_samples))
    if k == 1 or n_samples == 1:
        return np.zeros(n_samples, dtype=np.int64)

    if HAS_SKLEARN and _SklearnKMeans is not None:
        km = _SklearnKMeans(n_clusters=k, n_init=10, random_state=seed)
        return km.fit_predict(embeddings_np).astype(np.int64)

    # Pure PyTorch spherical K-Means fallback when scikit-learn is absent.
    rng = np.random.default_rng(seed)
    emb_t = l2_normalize_fp32(torch.from_numpy(embeddings_np).float())
    init_idx = rng.choice(n_samples, size=k, replace=False)
    centroids = emb_t[torch.as_tensor(init_idx, dtype=torch.long)].clone()
    labels = torch.zeros(n_samples, dtype=torch.long)

    for _ in range(25):
        sims = emb_t @ centroids.T
        new_labels = sims.argmax(dim=1)
        if torch.equal(new_labels, labels):
            break
        labels = new_labels
        for cid in range(k):
            mask = labels == cid
            if bool(mask.any()):
                centroids[cid] = l2_normalize_fp32(emb_t[mask].mean(dim=0, keepdim=True))[0]
    return labels.cpu().numpy()


def select_multilabel_from_scores(
    row: torch.Tensor,
    classes: Sequence[str],
    *,
    floor: float = 0.20,
    peak_ratio: float = 0.75,
) -> tuple[list[str], float]:
    """Select multi-label classes from cosine similarity row using a calibrated threshold."""
    if not classes:
        return [], 0.0
    row_max = float(row.max().item())
    threshold = max(float(floor), float(peak_ratio) * row_max)
    chosen = [classes[c] for c in range(len(classes)) if float(row[c].item()) >= threshold]
    if not chosen:
        chosen = [classes[int(row.argmax().item())]]
    conf = max(0.0, min(1.0, row_max))
    return chosen, conf


def _label_spreading_probs(
    embeddings: torch.Tensor,
    sample_ids: Sequence[str],
    seed_labels: Mapping[str, Sequence[str]],
    classes: Sequence[str],
    alpha: float = 0.2,
    n_neighbors: int = 7,
    max_iter: int = 30,
    label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
) -> torch.Tensor:
    """Run Label Spreading over normalized embeddings [N, D] -> probs [N, C]."""
    mode = _normalize_label_mode(label_mode)
    n_samples = len(sample_ids)
    num_classes = len(classes)
    emb_norm = l2_normalize_fp32(embeddings.detach().cpu())
    class_to_idx = {c: i for i, c in enumerate(classes)}

    if mode == LabelMode.MULTI_LABEL:
        # One-vs-rest per-class propagation so class probabilities remain independent (no row-sum=1).
        y_pos = torch.zeros((n_samples, num_classes), dtype=torch.float32)
        seed_mask = torch.zeros(n_samples, dtype=torch.bool)
        for i, sid in enumerate(sample_ids):
            lbls = [lbl for lbl in seed_labels.get(sid, []) if lbl in class_to_idx]
            if lbls:
                seed_mask[i] = True
                for lbl in lbls:
                    y_pos[i, class_to_idx[lbl]] = 1.0

        # Precompute symmetric normalized graph affinity fallback for any class lacking binary sklearn fit.
        sims = (emb_norm @ emb_norm.T).clamp(min=0.0)
        sims.fill_diagonal_(0.0)
        deg = sims.sum(dim=1).clamp_min(1e-8)
        deg_inv_sqrt = deg.rsqrt()
        norm_adj = deg_inv_sqrt.unsqueeze(1) * sims * deg_inv_sqrt.unsqueeze(0)

        y0_neg = seed_mask.float().unsqueeze(1) - y_pos
        cur_pos = y_pos.clone()
        cur_neg = y0_neg.clone()
        for _ in range(max_iter):
            cur_pos = alpha * (norm_adj @ cur_pos) + (1.0 - alpha) * y_pos
            cur_neg = alpha * (norm_adj @ cur_neg) + (1.0 - alpha) * y0_neg
            if bool(seed_mask.any()):
                cur_pos[seed_mask] = y_pos[seed_mask]
                cur_neg[seed_mask] = y0_neg[seed_mask]
        denom = (cur_pos + cur_neg).clamp_min(1e-8)
        probs_out = (cur_pos / denom).clamp(0.0, 1.0)
        isolated = (cur_pos + cur_neg) <= 1e-8
        if bool(isolated.any()):
            probs_out[isolated] = y_pos[isolated]

        if HAS_SKLEARN and _SklearnLabelSpreading is not None and num_classes >= 1:
            k_nn = max(1, min(n_neighbors, n_samples - 1))
            emb_np = emb_norm.numpy()
            seed_np = seed_mask.numpy()
            for c_idx in range(num_classes):
                y_bin = np.full(n_samples, -1, dtype=np.int64)
                y_bin[seed_np] = y_pos[seed_np, c_idx].numpy().astype(np.int64)
                if int((y_bin == 1).sum()) >= 1 and int((y_bin == 0).sum()) >= 1:
                    try:
                        ls = _SklearnLabelSpreading(
                            kernel="knn",
                            n_neighbors=k_nn,
                            alpha=alpha,
                            max_iter=max_iter,
                        )
                        ls.fit(emb_np, y_bin)
                        pos_cols = [idx for idx, val in enumerate(ls.classes_) if int(val) == 1]
                        if pos_cols:
                            col_i = pos_cols[0]
                            dist_sum = np.clip(ls.label_distributions_.sum(axis=1), 1e-8, None)
                            probs_out[:, c_idx] = torch.from_numpy(
                                (ls.label_distributions_[:, col_i] / dist_sum).astype(np.float32)
                            )
                    except Exception:
                        pass
        return probs_out

    if HAS_SKLEARN and _SklearnLabelSpreading is not None and num_classes >= 2:
        y = np.full(n_samples, -1, dtype=np.int64)
        for i, sid in enumerate(sample_ids):
            lbls = seed_labels.get(sid, [])
            if lbls and lbls[0] in class_to_idx:
                y[i] = class_to_idx[lbls[0]]
        if int((y >= 0).sum()) >= 2 and len(np.unique(y[y >= 0])) >= 2:
            k_nn = max(1, min(n_neighbors, n_samples - 1))
            try:
                ls = _SklearnLabelSpreading(
                    kernel="knn",
                    n_neighbors=k_nn,
                    alpha=alpha,
                    max_iter=max_iter,
                )
                ls.fit(emb_norm.numpy(), y)
                probs = np.zeros((n_samples, num_classes), dtype=np.float32)
                for col_idx, cls_id in enumerate(ls.classes_):
                    if 0 <= int(cls_id) < num_classes:
                        probs[:, int(cls_id)] = ls.label_distributions_[:, col_idx]
                row_sums = np.clip(probs.sum(axis=1, keepdims=True), 1e-8, None)
                return torch.from_numpy(probs / row_sums)
            except Exception:
                pass

    # Pure PyTorch normalized graph affinity propagation fallback.
    y0 = torch.zeros((n_samples, num_classes), dtype=torch.float32)
    seed_mask = torch.zeros(n_samples, dtype=torch.bool)
    for i, sid in enumerate(sample_ids):
        for lbl in seed_labels.get(sid, []):
            if lbl in class_to_idx:
                y0[i, class_to_idx[lbl]] = 1.0
                seed_mask[i] = True
        if y0[i].sum() > 0:
            y0[i] = y0[i] / y0[i].sum()

    sims = (emb_norm @ emb_norm.T).clamp(min=0.0)
    sims.fill_diagonal_(0.0)
    deg = sims.sum(dim=1).clamp_min(1e-8)
    deg_inv_sqrt = deg.rsqrt()
    norm_adj = deg_inv_sqrt.unsqueeze(1) * sims * deg_inv_sqrt.unsqueeze(0)

    y_cur = y0.clone()
    for _ in range(max_iter):
        y_cur = alpha * (norm_adj @ y_cur) + (1.0 - alpha) * y0
        if bool(seed_mask.any()):
            y_cur[seed_mask] = y0[seed_mask]

    row_sums = y_cur.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return y_cur / row_sums


def _compute_class_centroids(
    embeddings: torch.Tensor,
    sample_ids: Sequence[str],
    seed_labels: Mapping[str, Sequence[str]],
    classes: Sequence[str],
) -> torch.Tensor:
    """Compute normalized class centroids [C, D] in FP32 from seed labels."""
    emb_norm = l2_normalize_fp32(embeddings.detach().cpu())
    id_to_idx = {sid: i for i, sid in enumerate(sample_ids)}
    dim = emb_norm.shape[1]
    centroids: list[torch.Tensor] = []

    for cls_name in classes:
        idxs = [
            id_to_idx[sid]
            for sid, lbls in seed_labels.items()
            if sid in id_to_idx and cls_name in lbls
        ]
        if idxs:
            proto = emb_norm[torch.as_tensor(idxs, dtype=torch.long)].mean(dim=0, keepdim=True)
            centroids.append(l2_normalize_fp32(proto)[0])
        else:
            centroids.append(torch.zeros(dim, dtype=torch.float32))
    return torch.stack(centroids, dim=0)


def _predict_with_probe_or_centroids(
    embeddings: torch.Tensor,
    train_ids: Sequence[str],
    train_labels: Mapping[str, Sequence[str]],
    sample_ids: Sequence[str],
    classes: Sequence[str],
    label_mode: LabelMode,
    seed: int,
) -> torch.Tensor:
    """Return class probabilities/scores [N, C] from linear probe or cosine centroids."""
    emb_norm = l2_normalize_fp32(embeddings.detach().cpu())
    id_to_idx = {sid: i for i, sid in enumerate(sample_ids)}
    train_indices = [id_to_idx[sid] for sid in train_ids if sid in id_to_idx]

    if len(train_indices) >= 2 and len(classes) >= 2:
        probe = SecondaryLinearProbe(label_mode=label_mode, seed=seed)
        train_emb = emb_norm[torch.as_tensor(train_indices, dtype=torch.long)]
        train_y = [list(train_labels[sid]) for sid in train_ids if sid in id_to_idx]
        if probe.fit(train_emb, train_y, classes):
            probs = probe.predict_proba(emb_norm)
            if probs is not None:
                return probs

    centroids = _compute_class_centroids(emb_norm, sample_ids, train_labels, classes)
    scores = cosine_prototype_scores(emb_norm, centroids)
    return torch.softmax(scores * 5.0, dim=1) if label_mode == LabelMode.SINGLE_LABEL else torch.sigmoid(scores * 3.0)


def _probs_to_assignments(
    probs: torch.Tensor,
    sample_ids: Sequence[str],
    seed_labels: Mapping[str, Sequence[str]],
    classes: Sequence[str],
    label_mode: LabelMode,
    source: str,
    round_idx: int = 1,
    multi_threshold: float = 0.5,
) -> dict[str, LabelAssignment]:
    assignments = _build_seed_assignments(sample_ids, seed_labels)
    if not classes:
        return assignments

    for i, sid in enumerate(sample_ids):
        if sid in seed_labels and seed_labels[sid]:
            continue
        row = probs[i]
        if label_mode == LabelMode.SINGLE_LABEL:
            best_idx = int(row.argmax().item())
            conf = float(row[best_idx].item())
            assignments[sid] = LabelAssignment(
                sample_id=sid,
                labels=[classes[best_idx]],
                source=source,
                round_idx=round_idx,
                confidence=conf,
                status="auto",
            )
        else:
            chosen = [classes[c] for c in range(len(classes)) if float(row[c].item()) >= multi_threshold]
            if not chosen:
                best_idx = int(row.argmax().item())
                chosen = [classes[best_idx]]
            conf = float(row.max().item())
            assignments[sid] = LabelAssignment(
                sample_id=sid,
                labels=chosen,
                source=source,
                round_idx=round_idx,
                confidence=conf,
                status="auto",
            )
    return assignments


def _collapse_cost_curve(
    costs: Sequence[int | float],
    accs: Sequence[float],
) -> tuple[list[float], list[float]]:
    """Sort cost-accuracy points and keep the latest accuracy at each unique cost."""
    if not costs or not accs:
        return [], []
    by_cost: dict[float, float] = {}
    for c, a in zip(costs, accs):
        by_cost[float(c)] = float(a)
    sorted_costs = sorted(by_cost.keys())
    return sorted_costs, [by_cost[c] for c in sorted_costs]


def _normalize_cost_curve_on_domain(
    costs: Sequence[int | float],
    accs: Sequence[float],
    domain_min: float,
    domain_max: float,
) -> tuple[list[float], list[float]]:
    """Project a cost-accuracy trajectory onto a shared [domain_min, domain_max] budget domain."""
    c_list, a_list = _collapse_cost_curve(costs, accs)
    if not c_list:
        return [float(domain_min), float(domain_max)], [0.0, 0.0]
    if c_list[0] > float(domain_min):
        c_list = [float(domain_min)] + c_list
        a_list = [0.0] + a_list
    if c_list[-1] < float(domain_max):
        c_list = c_list + [float(domain_max)]
        a_list = a_list + [a_list[-1]]
    return c_list, a_list


def _run_bloom_with_trajectory(
    engine: BloomEngine,
    *,
    embeddings: torch.Tensor,
    sample_ids: Sequence[str],
    seed_labels: Mapping[str, Sequence[str]],
    ground_truth: Mapping[str, Sequence[str]],
    auditor: OracleAuditor,
    label_mode: LabelMode,
) -> tuple[dict[str, LabelAssignment], list[Any], list[int], list[float]]:
    """Run BloomEngine round-by-round to record per-round (human_cost, accuracy) trajectory."""
    sample_id_list = list(sample_ids)
    n_total = len(sample_id_list)
    if n_total == 0:
        return {}, [], [], []

    if getattr(engine.config, "center_embeddings", False):
        emb_norm, _ = center_and_normalize_fp32(embeddings)
    else:
        emb_norm = l2_normalize_fp32(embeddings)
    bank = PrototypeBank(
        max_prototypes_per_class=engine.config.max_prototypes_per_class,
        update_mode=engine.config.prototype_update_mode,
        ema_momentum=engine.config.ema_momentum,
        anchor_seeds=engine.config.anchor_seeds,
        scoring_mode=engine.config.scoring_mode,
        centroid_weight=engine.config.centroid_weight,
    )
    bank.init_anchors(emb_norm, sample_id_list, seed_labels)

    assignments: dict[str, LabelAssignment] = {}
    for sid in sample_id_list:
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

    rounds: list[Any] = []
    step_costs: list[int] = []
    step_accs: list[float] = []
    tau_sim = float(engine.config.tau_sim)
    eff_tau_margin = float(engine.config.tau_margin)
    if getattr(engine.config, "auto_calibrate_tau", False):
        unlabeled_indices = [
            i
            for i, sid in enumerate(sample_id_list)
            if assignments[sid].status in ("unknown", "review_queue")
        ]
        if unlabeled_indices:
            init_scores = bank.compute_class_scores(emb_norm[unlabeled_indices]).clamp(0.0, 1.0)
            tau_sim, eff_tau_margin = calibrate_tau_thresholds(
                init_scores,
                tau_min=float(engine.config.tau_min),
                tau_max=float(engine.config.tau_max),
                target_quantile=float(engine.config.calibrate_quantile),
                tau_margin=float(engine.config.tau_margin),
                label_mode=label_mode.value,
            )
    consecutive_rollbacks = 0

    for round_idx in range(1, engine.config.max_rounds + 1):
        has_pool = any(
            assignments[sid].status in ("unknown", "review_queue")
            for sid in sample_id_list
        )
        if not has_pool:
            break

        step_res = engine.step_round(
            round_idx=round_idx,
            embeddings=emb_norm,
            sample_ids=sample_id_list,
            bank=bank,
            assignments=assignments,
            current_tau_sim=tau_sim,
            auditor=auditor,
            consecutive_rollbacks=consecutive_rollbacks,
            session_store=None,
            effective_tau_margin=eff_tau_margin,
        )
        assignments = step_res["assignments"]
        rounds.append(step_res["summary"])
        cur_metrics = evaluate_predictions(assignments, ground_truth, label_mode)
        step_costs.append(len(seed_labels) + int(auditor.total_human_queries))
        step_accs.append(float(cur_metrics["accuracy"]))
        tau_sim = float(step_res["next_tau_sim"])
        consecutive_rollbacks = int(step_res["consecutive_rollbacks"])
        if step_res["should_stop"]:
            break

    return assignments, rounds, step_costs, step_accs


class BaselineRunner:
    """Unified runner comparing B0-B8 baselines under the OracleAuditor protocol."""

    def __init__(
        self,
        label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
        bloom_cfg: BloomConfig | None = None,
        adapt_cfg: AdaptConfig | None = None,
    ) -> None:
        self.label_mode = _normalize_label_mode(label_mode)
        self.bloom_cfg = copy.deepcopy(bloom_cfg) if bloom_cfg is not None else BloomConfig()
        self.adapt_cfg = copy.deepcopy(adapt_cfg) if adapt_cfg is not None else AdaptConfig()

    def run_baseline(
        self,
        method: str,
        *,
        embeddings: torch.Tensor,
        sample_ids: Sequence[str],
        ground_truth: Mapping[str, Sequence[str]],
        seed_labels: Mapping[str, Sequence[str]],
        task: Any | None = None,
        samples: Sequence[SampleRecord] | None = None,
        synthetic_images: Mapping[str, torch.Tensor] | None = None,
        class_embeddings: torch.Tensor | None = None,
        seed: int = 42,
        smoke_test: bool = False,
    ) -> dict[str, Any]:
        """Run one baseline method (B0..B8) and return metrics, cost, and timing."""
        method_key = method.strip().upper()
        if method_key not in SUPPORTED_BASELINES:
            raise ValueError(f"Unsupported baseline '{method}'. Expected one of {SUPPORTED_BASELINES}.")

        sample_id_list = list(sample_ids)
        emb_fp32 = l2_normalize_fp32(embeddings.detach().cpu())
        classes = _collect_classes(seed_labels, ground_truth)
        cfg = copy.deepcopy(self.bloom_cfg)
        cfg.seed = int(seed)

        auditor = OracleAuditor(
            ground_truth=ground_truth,
            sample_size=cfg.audit_sample_size,
            boundary_ratio=cfg.audit_boundary_ratio,
            seed=seed,
            rollback_error_mode=cfg.audit_error_mode,
        )

        start_time = time.perf_counter()
        if method_key == "B4":
            cost_curve_costs: list[int] = [0]
            cost_curve_accs: list[float] = [0.0]
        elif method_key in {"B1", "B2", "B3", "B6"}:
            cost_curve_costs = []
            cost_curve_accs = []
        else:
            cost_curve_costs = [len(seed_labels)]
            cost_curve_accs = [
                float(
                    evaluate_predictions(
                        _build_seed_assignments(sample_id_list, seed_labels),
                        ground_truth,
                        self.label_mode,
                    )["accuracy"]
                )
            ]
        rounds: list[Any] = []
        extra: dict[str, Any] = {}

        if method_key == "B0":
            assignments = self._run_b0_random_manual(
                sample_id_list, ground_truth, seed_labels, auditor, seed
            )
        elif method_key == "B1":
            assignments = self._run_b1_kmeans(emb_fp32, sample_id_list, seed_labels, classes, seed)
        elif method_key == "B2":
            assignments = self._run_b2_seed_classifier(emb_fp32, sample_id_list, seed_labels, classes, seed)
        elif method_key == "B3":
            assignments = self._run_b3_label_spreading(emb_fp32, sample_id_list, seed_labels, classes)
        elif method_key == "B4":
            all_classes = sorted(
                set(classes)
                | {str(lbl) for lbls in ground_truth.values() for lbl in lbls if str(lbl)}
            )
            assignments, extra = self._run_b4_zero_shot(
                emb_fp32, sample_id_list, all_classes, task=task, class_embeddings=class_embeddings
            )
        elif method_key == "B5":
            assignments, step_costs, step_accs = self._run_b5_active_learning(
                emb_fp32, sample_id_list, seed_labels, ground_truth, classes, auditor, cfg, seed
            )
            cost_curve_costs.extend(step_costs)
            cost_curve_accs.extend(step_accs)
        elif method_key == "B6":
            assignments, rounds = self._run_b6_simple_bloom(
                emb_fp32, sample_id_list, seed_labels, classes, cfg
            )
        elif method_key == "B7":
            engine = BloomEngine(config=cfg, label_mode=self.label_mode)
            assignments, rounds, step_costs, step_accs = _run_bloom_with_trajectory(
                engine,
                embeddings=emb_fp32,
                sample_ids=sample_id_list,
                seed_labels=seed_labels,
                ground_truth=ground_truth,
                auditor=auditor,
                label_mode=self.label_mode,
            )
            cost_curve_costs.extend(step_costs)
            cost_curve_accs.extend(step_accs)
        else:  # B8
            assignments, rounds, extra, step_costs, step_accs = self._run_b8_sproutly_lora(
                emb_fp32=emb_fp32,
                sample_ids=sample_id_list,
                ground_truth=ground_truth,
                seed_labels=seed_labels,
                auditor=auditor,
                cfg=cfg,
                task=task,
                samples=samples,
                synthetic_images=synthetic_images,
                smoke_test=smoke_test,
            )
            cost_curve_costs.extend(step_costs)
            cost_curve_accs.extend(step_accs)

        elapsed_ms = max((time.perf_counter() - start_time) * 1000.0, 1e-6)
        metrics = evaluate_predictions(assignments, ground_truth, self.label_mode)
        if method_key == "B4":
            human_cost = 0
            cost_curve_costs = [0]
            cost_curve_accs = [float(metrics["accuracy"])]
        elif method_key in {"B1", "B2", "B3", "B6"}:
            human_cost = len(seed_labels)
            cost_curve_costs = [human_cost]
            cost_curve_accs = [float(metrics["accuracy"])]
        else:
            human_cost = len(seed_labels) + int(auditor.total_human_queries)
            if not cost_curve_costs or cost_curve_costs[-1] != human_cost:
                cost_curve_costs.append(human_cost)
                cost_curve_accs.append(float(metrics["accuracy"]))
            else:
                cost_curve_accs[-1] = float(metrics["accuracy"])

        collapsed_costs, collapsed_accs = _collapse_cost_curve(cost_curve_costs, cost_curve_accs)
        extra["cost_curve_costs"] = collapsed_costs
        extra["cost_curve_accs"] = collapsed_accs
        auc = compute_cost_curve_auc(collapsed_costs, collapsed_accs)
        throughput = len(sample_id_list) / max(elapsed_ms / 1000.0, 1e-9)

        return {
            "method": method_key,
            "assignments": assignments,
            "metrics": metrics,
            "human_cost": int(human_cost),
            "cost_curve_auc": float(auc),
            "rounds": rounds,
            "latency_ms": float(elapsed_ms),
            "throughput_samples_per_sec": float(throughput),
            "peak_vram_mb": float(extra.get("peak_vram_mb", 0.0)),
            "extra": extra,
        }

    def run_all(
        self,
        *,
        embeddings: torch.Tensor,
        sample_ids: Sequence[str],
        ground_truth: Mapping[str, Sequence[str]],
        seed_labels: Mapping[str, Sequence[str]],
        baselines: Sequence[str] = SUPPORTED_BASELINES,
        task: Any | None = None,
        samples: Sequence[SampleRecord] | None = None,
        synthetic_images: Mapping[str, torch.Tensor] | None = None,
        class_embeddings: torch.Tensor | None = None,
        seed: int = 42,
        smoke_test: bool = False,
    ) -> list[dict[str, Any]]:
        """Run all requested baselines on the same dataset split and seed pool."""
        results: list[dict[str, Any]] = []
        for method in baselines:
            results.append(
                self.run_baseline(
                    method,
                    embeddings=embeddings,
                    sample_ids=sample_ids,
                    ground_truth=ground_truth,
                    seed_labels=seed_labels,
                    task=task,
                    samples=samples,
                    synthetic_images=synthetic_images,
                    class_embeddings=class_embeddings,
                    seed=seed,
                    smoke_test=smoke_test,
                )
            )

        if results:
            # Exclude not_applicable baselines (e.g., B4 without text encoder) from AUC domain bounds.
            applicable_results = [
                res
                for res in results
                if not bool(res.get("extra", {}).get("not_applicable", False))
            ]
            domain_source = applicable_results if applicable_results else results
            all_costs = [
                float(c)
                for res in domain_source
                for c in res.get("extra", {}).get("cost_curve_costs", [res["human_cost"]])
            ]
            domain_min = min(all_costs)
            domain_max = max(all_costs)
            for res in results:
                extra_info = res.get("extra", {})
                if bool(extra_info.get("not_applicable", False)):
                    res["cost_curve_auc"] = 0.0
                    continue
                raw_c = extra_info.get("cost_curve_costs", [res["human_cost"]])
                raw_a = extra_info.get("cost_curve_accs", [float(res["metrics"]["accuracy"])])
                norm_c, norm_a = _normalize_cost_curve_on_domain(raw_c, raw_a, domain_min, domain_max)
                res["cost_curve_auc"] = float(compute_cost_curve_auc(norm_c, norm_a))
        return results

    def _run_b0_random_manual(
        self,
        sample_ids: Sequence[str],
        ground_truth: Mapping[str, Sequence[str]],
        seed_labels: Mapping[str, Sequence[str]],
        auditor: OracleAuditor,
        seed: int,
    ) -> dict[str, LabelAssignment]:
        assignments = _build_seed_assignments(sample_ids, seed_labels)
        rng = np.random.default_rng(seed)
        unlabeled = [sid for sid in sample_ids if sid not in seed_labels or not seed_labels[sid]]
        if unlabeled and auditor.sample_size > 0:
            n_pick = min(len(unlabeled), auditor.sample_size)
            picked = rng.choice(len(unlabeled), size=n_pick, replace=False)
            candidates = [
                LabelAssignment(
                    sample_id=unlabeled[int(idx)],
                    labels=list(ground_truth.get(unlabeled[int(idx)], [])),
                    source="manual_random",
                    round_idx=1,
                    confidence=1.0,
                    status="reviewed",
                )
                for idx in picked
            ]
            audited, _ = auditor.audit(candidates, round_idx=1)
            for item in audited:
                assignments[item.sample_id] = item
        return assignments

    def _run_b1_kmeans(
        self,
        emb_fp32: torch.Tensor,
        sample_ids: Sequence[str],
        seed_labels: Mapping[str, Sequence[str]],
        classes: Sequence[str],
        seed: int,
    ) -> dict[str, LabelAssignment]:
        assignments = _build_seed_assignments(sample_ids, seed_labels)
        if not classes:
            return assignments

        emb_np = emb_fp32.numpy()
        n_clusters = max(len(classes), min(len(sample_ids), len(classes) * 2))
        cluster_ids = _kmeans_cluster_ids(emb_np, n_clusters=n_clusters, seed=seed)
        centroids = _compute_class_centroids(emb_fp32, sample_ids, seed_labels, classes)

        cluster_label: dict[int, tuple[list[str], float]] = {}
        for cid in np.unique(cluster_ids):
            member_indices = np.where(cluster_ids == cid)[0]
            counts: dict[str, int] = {}
            num_seeded = 0
            for idx in member_indices:
                sid = sample_ids[int(idx)]
                lbls = seed_labels.get(sid, [])
                if lbls:
                    num_seeded += 1
                    for lbl in lbls:
                        counts[lbl] = counts.get(lbl, 0) + 1
            if counts:
                best_lbl = max(counts.items(), key=lambda item: (item[1], item[0]))[0]
                if self.label_mode == LabelMode.SINGLE_LABEL:
                    purity = float(counts[best_lbl]) / float(sum(counts.values()))
                    cluster_label[int(cid)] = ([best_lbl], purity)
                else:
                    chosen = [c for c in classes if counts.get(c, 0) / float(max(1, num_seeded)) >= 0.5]
                    if not chosen:
                        chosen = [best_lbl]
                    conf = float(counts[best_lbl]) / float(max(1, num_seeded))
                    cluster_label[int(cid)] = (chosen, conf)
            else:
                cluster_vec = l2_normalize_fp32(
                    emb_fp32[torch.as_tensor(member_indices, dtype=torch.long)].mean(dim=0, keepdim=True)
                )
                scores = cosine_prototype_scores(cluster_vec, centroids)[0]
                best_idx = int(scores.argmax().item())
                if self.label_mode == LabelMode.SINGLE_LABEL:
                    cluster_label[int(cid)] = ([classes[best_idx]], float(scores[best_idx].item()))
                else:
                    probs = torch.sigmoid(scores * 3.0)
                    chosen = [classes[c] for c in range(len(classes)) if float(probs[c].item()) >= 0.5]
                    if not chosen:
                        chosen = [classes[best_idx]]
                    cluster_label[int(cid)] = (chosen, float(probs.max().item()))

        for i, sid in enumerate(sample_ids):
            if sid in seed_labels and seed_labels[sid]:
                continue
            lbls, conf = cluster_label[int(cluster_ids[i])]
            assignments[sid] = LabelAssignment(
                sample_id=sid,
                labels=list(lbls),
                source="b1_kmeans",
                round_idx=1,
                confidence=max(0.0, min(1.0, conf)),
                status="auto",
            )
        return assignments

    def _run_b2_seed_classifier(
        self,
        emb_fp32: torch.Tensor,
        sample_ids: Sequence[str],
        seed_labels: Mapping[str, Sequence[str]],
        classes: Sequence[str],
        seed: int,
    ) -> dict[str, LabelAssignment]:
        train_ids = [sid for sid in sample_ids if sid in seed_labels and seed_labels[sid]]
        probs = _predict_with_probe_or_centroids(
            emb_fp32, train_ids, seed_labels, sample_ids, classes, self.label_mode, seed
        )
        return _probs_to_assignments(
            probs, sample_ids, seed_labels, classes, self.label_mode, source="b2_seed_probe"
        )

    def _run_b3_label_spreading(
        self,
        emb_fp32: torch.Tensor,
        sample_ids: Sequence[str],
        seed_labels: Mapping[str, Sequence[str]],
        classes: Sequence[str],
    ) -> dict[str, LabelAssignment]:
        if not classes:
            return _build_seed_assignments(sample_ids, seed_labels)
        probs = _label_spreading_probs(
            emb_fp32,
            sample_ids,
            seed_labels,
            classes,
            label_mode=self.label_mode,
        )
        return _probs_to_assignments(
            probs, sample_ids, seed_labels, classes, self.label_mode, source="b3_label_spreading"
        )

    def _run_b4_zero_shot(
        self,
        emb_fp32: torch.Tensor,
        sample_ids: Sequence[str],
        classes: Sequence[str],
        *,
        task: Any | None = None,
        class_embeddings: torch.Tensor | None = None,
    ) -> tuple[dict[str, LabelAssignment], dict[str, Any]]:
        if not classes:
            return {
                sid: LabelAssignment(
                    sample_id=sid,
                    labels=[],
                    source="b4_not_applicable",
                    round_idx=0,
                    confidence=0.0,
                    status="unknown",
                )
                for sid in sample_ids
            }, {"not_applicable": True, "reason": "No target classes available for zero-shot."}

        proto_emb: torch.Tensor | None = None
        if class_embeddings is not None and class_embeddings.shape[0] == len(classes):
            proto_emb = l2_normalize_fp32(class_embeddings.detach().cpu())
        elif task is not None:
            backbone = getattr(task, "_backbone", None) or getattr(task, "backbone", None)
            encode_text = getattr(task, "encode_text", None) or getattr(backbone, "encode_text", None)
            if callable(encode_text):
                prompts = [f"Category: {cls_name}" for cls_name in classes]
                prompt_emb = encode_text(prompts)
                if isinstance(prompt_emb, torch.Tensor) and prompt_emb.shape == (len(classes), emb_fp32.shape[1]):
                    proto_emb = l2_normalize_fp32(prompt_emb.detach().cpu())

            if proto_emb is None and hasattr(task, "featurize"):
                modality = (
                    "text"
                    if getattr(task, "task_type", None) and "text" in str(task.task_type).lower()
                    else None
                )
                if modality == "text":
                    prompt_records = [
                        SampleRecord(
                            id=f"cls_{idx}",
                            uri_or_text=f"Category: {cls_name}",
                            modality="text",
                            split="prompt",
                        )
                        for idx, cls_name in enumerate(classes)
                    ]
                    try:
                        prompt_emb, _ = task.featurize(prompt_records, use_cache=False)
                    except TypeError:
                        prompt_emb, _ = task.featurize(prompt_records)
                    if prompt_emb.shape == (len(classes), emb_fp32.shape[1]):
                        proto_emb = l2_normalize_fp32(prompt_emb.detach().cpu())

        if proto_emb is None:
            reason = (
                "Zero-shot B4 is not applicable for this vision encoder without "
                "class_embeddings or a text-capable encoder."
            )
            assignments = {
                sid: LabelAssignment(
                    sample_id=sid,
                    labels=[],
                    source="b4_not_applicable",
                    round_idx=0,
                    confidence=0.0,
                    status="unknown",
                )
                for sid in sample_ids
            }
            return assignments, {"not_applicable": True, "reason": reason}

        scores = cosine_prototype_scores(emb_fp32, proto_emb)
        assignments: dict[str, LabelAssignment] = {}
        for i, sid in enumerate(sample_ids):
            row = scores[i]
            if self.label_mode == LabelMode.SINGLE_LABEL:
                best_idx = int(row.argmax().item())
                assignments[sid] = LabelAssignment(
                    sample_id=sid,
                    labels=[classes[best_idx]],
                    source="b4_zero_shot",
                    round_idx=1,
                    confidence=max(0.0, min(1.0, float(row[best_idx].item()))),
                    status="auto",
                )
            else:
                chosen, conf = select_multilabel_from_scores(row, classes)
                assignments[sid] = LabelAssignment(
                    sample_id=sid,
                    labels=chosen,
                    source="b4_zero_shot",
                    round_idx=1,
                    confidence=conf,
                    status="auto",
                )
        return assignments, {"not_applicable": False}

    def _run_b5_active_learning(
        self,
        emb_fp32: torch.Tensor,
        sample_ids: Sequence[str],
        seed_labels: Mapping[str, Sequence[str]],
        ground_truth: Mapping[str, Sequence[str]],
        classes: Sequence[str],
        auditor: OracleAuditor,
        cfg: BloomConfig,
        seed: int,
    ) -> tuple[dict[str, LabelAssignment], list[int], list[float]]:
        labeled: dict[str, list[str]] = {k: list(v) for k, v in seed_labels.items() if v}
        step_costs: list[int] = []
        step_accs: list[float] = []
        if not classes:
            return _build_seed_assignments(sample_ids, labeled), step_costs, step_accs

        max_al_rounds = max(1, min(cfg.max_rounds, 4))
        batch_query = max(1, min(cfg.audit_sample_size, 8))

        for r in range(1, max_al_rounds + 1):
            unlabeled = [sid for sid in sample_ids if sid not in labeled]
            if not unlabeled:
                break

            train_ids = list(labeled.keys())
            probs = _predict_with_probe_or_centroids(
                emb_fp32, train_ids, labeled, sample_ids, classes, self.label_mode, seed + r
            )

            id_to_idx = {sid: i for i, sid in enumerate(sample_ids)}
            uncertainties: list[tuple[float, str, list[str], float]] = []
            for sid in unlabeled:
                row = probs[id_to_idx[sid]]
                if self.label_mode == LabelMode.SINGLE_LABEL and len(classes) >= 2:
                    top2 = torch.topk(row, k=2).values
                    margin = float((top2[0] - top2[1]).item())
                    pred_lbls = [classes[int(row.argmax().item())]]
                    conf = float(top2[0].item())
                else:
                    margin = float((row.max() - 0.5).abs().item())
                    chosen = [classes[c] for c in range(len(classes)) if float(row[c].item()) >= 0.5]
                    pred_lbls = chosen if chosen else [classes[int(row.argmax().item())]]
                    conf = float(row.max().item())
                uncertainties.append((margin, sid, pred_lbls, conf))

            uncertainties.sort(key=lambda item: item[0])
            query_items = uncertainties[: min(batch_query, len(uncertainties))]
            candidates = [
                LabelAssignment(
                    sample_id=sid,
                    labels=pred_lbls,
                    source="b5_active_query",
                    round_idx=r,
                    confidence=conf,
                    status="auto",
                )
                for _, sid, pred_lbls, conf in query_items
            ]
            audited, _ = auditor.audit(candidates, round_idx=r)
            for item in audited:
                if item.labels:
                    labeled[item.sample_id] = list(item.labels)
                elif item.sample_id in ground_truth:
                    labeled[item.sample_id] = list(ground_truth[item.sample_id])

            cur_probs = _predict_with_probe_or_centroids(
                emb_fp32, list(labeled.keys()), labeled, sample_ids, classes, self.label_mode, seed + r
            )
            cur_assign = _probs_to_assignments(
                cur_probs, sample_ids, labeled, classes, self.label_mode, source="b5_active_learning", round_idx=r
            )
            cur_metrics = evaluate_predictions(cur_assign, ground_truth, self.label_mode)
            step_costs.append(len(seed_labels) + int(auditor.total_human_queries))
            step_accs.append(float(cur_metrics["accuracy"]))

        final_probs = _predict_with_probe_or_centroids(
            emb_fp32, list(labeled.keys()), labeled, sample_ids, classes, self.label_mode, seed
        )
        final_assignments = _probs_to_assignments(
            final_probs, sample_ids, labeled, classes, self.label_mode, source="b5_active_learning"
        )
        return final_assignments, step_costs, step_accs

    def _run_b6_simple_bloom(
        self,
        emb_fp32: torch.Tensor,
        sample_ids: Sequence[str],
        seed_labels: Mapping[str, Sequence[str]],
        classes: Sequence[str],
        cfg: BloomConfig,
    ) -> tuple[dict[str, LabelAssignment], list[dict[str, Any]]]:
        assignments = _build_seed_assignments(sample_ids, seed_labels)
        if not classes:
            return assignments, []

        id_to_idx = {sid: i for i, sid in enumerate(sample_ids)}
        class_to_idx = {c: i for i, c in enumerate(classes)}
        prototypes = _compute_class_centroids(emb_fp32, sample_ids, seed_labels, classes)
        tau_sim = float(cfg.tau_sim)
        round_logs: list[dict[str, Any]] = []

        for r in range(1, cfg.max_rounds + 1):
            unlabeled_indices = [
                id_to_idx[sid]
                for sid in sample_ids
                if assignments[sid].status == "unknown"
            ]
            if not unlabeled_indices:
                break

            unlabeled_t = emb_fp32[torch.as_tensor(unlabeled_indices, dtype=torch.long)]
            scores = cosine_prototype_scores(unlabeled_t, prototypes)

            newly_accepted = 0
            if self.label_mode == LabelMode.SINGLE_LABEL:
                accepted, pred_cls, conf = select_candidates_single_label(
                    scores, tau_sim=tau_sim, tau_margin=cfg.tau_margin
                )
                for local_i, global_i in enumerate(unlabeled_indices):
                    if bool(accepted[local_i].item()):
                        sid = sample_ids[global_i]
                        lbl = classes[int(pred_cls[local_i].item())]
                        assignments[sid] = LabelAssignment(
                            sample_id=sid,
                            labels=[lbl],
                            source="b6_simple_bloom",
                            round_idx=r,
                            confidence=max(0.0, min(1.0, float(conf[local_i].item()))),
                            status="auto",
                        )
                        newly_accepted += 1
            else:
                accepted_mat, pred_mat, conf_mat = select_candidates_multi_label(
                    scores, tau_sim=tau_sim, tau_margin=cfg.tau_margin
                )
                for local_i, global_i in enumerate(unlabeled_indices):
                    row_acc = accepted_mat[local_i] & pred_mat[local_i]
                    if bool(row_acc.any().item()):
                        sid = sample_ids[global_i]
                        lbls = [classes[c] for c in range(len(classes)) if bool(row_acc[c].item())]
                        assignments[sid] = LabelAssignment(
                            sample_id=sid,
                            labels=lbls,
                            source="b6_simple_bloom",
                            round_idx=r,
                            confidence=max(0.0, min(1.0, float(conf_mat[local_i][row_acc].max().item()))),
                            status="auto",
                        )
                        newly_accepted += 1

            # Simple prototype drift without immutable anchor separation or audit rollback.
            for cls_name, c_idx in class_to_idx.items():
                cls_indices = [
                    id_to_idx[sid]
                    for sid, item in assignments.items()
                    if cls_name in item.labels and item.status in ("seed", "auto", "reviewed")
                ]
                if cls_indices:
                    new_proto = l2_normalize_fp32(
                        emb_fp32[torch.as_tensor(cls_indices, dtype=torch.long)].mean(dim=0, keepdim=True)
                    )[0]
                    prototypes[c_idx] = new_proto

            round_logs.append({"round_idx": r, "accepted_count": newly_accepted, "tau_sim": tau_sim})
            tau_sim = max(cfg.tau_min, tau_sim - cfg.tau_step_down)
            if newly_accepted == 0 and tau_sim <= cfg.tau_min:
                break

        return assignments, round_logs

    def _run_b8_sproutly_lora(
        self,
        *,
        emb_fp32: torch.Tensor,
        sample_ids: Sequence[str],
        ground_truth: Mapping[str, Sequence[str]],
        seed_labels: Mapping[str, Sequence[str]],
        auditor: OracleAuditor,
        cfg: BloomConfig,
        task: Any | None,
        samples: Sequence[SampleRecord] | None,
        synthetic_images: Mapping[str, torch.Tensor] | None,
        smoke_test: bool,
    ) -> tuple[dict[str, LabelAssignment], list[Any], dict[str, Any], list[int], list[float]]:
        adapted_embeddings = emb_fp32
        extra: dict[str, Any] = {
            "adapted": False,
            "guard_passed": False,
            "error": None,
            "fallback_reason": "",
            "peak_vram_mb": 0.0,
        }

        if task is not None and samples is not None and hasattr(task, "adapt") and hasattr(task, "featurize"):
            variant_task = _clone_task_for_adapt(task)
            adapt_cfg = copy.deepcopy(self.adapt_cfg)
            adapt_cfg.training.seed = int(cfg.seed)
            if smoke_test:
                adapt_cfg.training.epochs = 1
                adapt_cfg.training.batch_size = min(adapt_cfg.training.batch_size, max(2, len(samples)))

            id_to_idx = {sid: i for i, sid in enumerate(sample_ids)}
            seed_indices: list[int] = []
            filtered_seed_labels: dict[str, list[str]] = {}
            for sid, lbls in seed_labels.items():
                if sid in id_to_idx and lbls:
                    seed_indices.append(id_to_idx[sid])
                    filtered_seed_labels[sid] = [str(x) for x in lbls if str(x)]

            adapt_kwargs: dict[str, Any] = {
                "samples": samples,
                "adapt_cfg": adapt_cfg,
                "seed_indices": seed_indices if len(seed_indices) >= 2 else None,
                "seed_labels": filtered_seed_labels if len(seed_indices) >= 2 else None,
                "use_lora": True,
                "smoke_test": smoke_test,
            }
            if synthetic_images is not None:
                adapt_kwargs["synthetic_images"] = synthetic_images

            task_device = getattr(variant_task, "device", None)
            measure_cuda = torch.cuda.is_available() and (
                task_device is None or str(task_device).startswith("cuda")
            )
            if measure_cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

            try:
                adapt_out = variant_task.adapt(**adapt_kwargs)
                guard_metrics = adapt_out.get("guard")
                extra["adapted"] = bool(adapt_out.get("adapted", False))
                extra["rolled_back_adapt"] = bool(adapt_out.get("rolled_back", False))
                extra["guard_passed"] = (
                    bool(getattr(guard_metrics, "passed", False))
                    if guard_metrics is not None
                    else bool(extra["adapted"])
                )
                if not extra["adapted"]:
                    extra["fallback_reason"] = str(adapt_out.get("reason", ""))
                if bool(adapt_out.get("adapted", False)) and not bool(adapt_out.get("rolled_back", False)):
                    featurize_kwargs: dict[str, Any] = {}
                    if synthetic_images is not None:
                        featurize_kwargs["synthetic_images"] = synthetic_images
                    new_emb, _ = variant_task.featurize(samples, **featurize_kwargs)
                    adapted_embeddings = l2_normalize_fp32(new_emb.detach().cpu())
            except (ImportError, FloatingPointError, RuntimeError) as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                extra["adapted"] = False
                extra["guard_passed"] = False
                extra["error"] = err_msg
                extra["fallback_reason"] = str(exc)
                warnings.warn(
                    f"B8 LoRA adaptation fell back to frozen embeddings ({err_msg}).",
                    RuntimeWarning,
                    stacklevel=2,
                )
            finally:
                if measure_cuda:
                    torch.cuda.synchronize()
                    extra["peak_vram_mb"] = float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2)
                del variant_task
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        else:
            err_msg = "B8 LoRA adaptation requires a TaskPlugin (adapt/featurize) and samples."
            extra["error"] = err_msg
            extra["fallback_reason"] = err_msg
            warnings.warn(err_msg, RuntimeWarning, stacklevel=2)

        engine = BloomEngine(config=cfg, label_mode=self.label_mode)
        assignments, rounds, step_costs, step_accs = _run_bloom_with_trajectory(
            engine,
            embeddings=adapted_embeddings,
            sample_ids=sample_ids,
            seed_labels=seed_labels,
            ground_truth=ground_truth,
            auditor=auditor,
            label_mode=self.label_mode,
        )
        return assignments, rounds, extra, step_costs, step_accs
