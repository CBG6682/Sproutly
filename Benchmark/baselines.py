"""Baselines B0-B8 runner under the unified OracleAuditor protocol."""

from __future__ import annotations

import copy
import time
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
from Sproutly.Engine.bloom_loop import BloomEngine, SecondaryLinearProbe
from Sproutly.Engine.evaluator import compute_cost_curve_auc, evaluate_predictions
from Sproutly.Engine.oracle import OracleAuditor
from Sproutly.Modules.bloom_ops import (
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


def _label_spreading_probs(
    embeddings: torch.Tensor,
    sample_ids: Sequence[str],
    seed_labels: Mapping[str, Sequence[str]],
    classes: Sequence[str],
    alpha: float = 0.2,
    n_neighbors: int = 7,
    max_iter: int = 30,
) -> torch.Tensor:
    """Run Label Spreading over normalized embeddings [N, D] -> probs [N, C]."""
    n_samples = len(sample_ids)
    num_classes = len(classes)
    emb_norm = l2_normalize_fp32(embeddings.detach().cpu())

    if HAS_SKLEARN and _SklearnLabelSpreading is not None and num_classes >= 2:
        class_to_idx = {c: i for i, c in enumerate(classes)}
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
    class_to_idx = {c: i for i, c in enumerate(classes)}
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
        )

        start_time = time.perf_counter()
        cost_curve_costs: list[int] = [len(seed_labels)]
        cost_curve_accs: list[float] = [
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
            assignments = self._run_b4_zero_shot(
                emb_fp32, sample_id_list, seed_labels, classes, task=task, class_embeddings=class_embeddings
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
            out = engine.run(
                embeddings=emb_fp32,
                sample_ids=sample_id_list,
                seed_labels={k: list(v) for k, v in seed_labels.items()},
                auditor=auditor,
            )
            assignments = out["assignments"]
            rounds = out["rounds"]
        else:  # B8
            assignments, rounds, extra = self._run_b8_sproutly_lora(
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

        elapsed_ms = max((time.perf_counter() - start_time) * 1000.0, 1e-6)
        metrics = evaluate_predictions(assignments, ground_truth, self.label_mode)
        human_cost = len(seed_labels) + int(auditor.total_human_queries)

        if len(cost_curve_costs) == 1 or cost_curve_costs[-1] != human_cost:
            cost_curve_costs.append(human_cost)
            cost_curve_accs.append(float(metrics["accuracy"]))

        # Track intermediate round trajectory when round history is available.
        auc = compute_cost_curve_auc(cost_curve_costs, cost_curve_accs)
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

        cluster_label: dict[int, tuple[str, float]] = {}
        for cid in np.unique(cluster_ids):
            member_indices = np.where(cluster_ids == cid)[0]
            counts: dict[str, int] = {}
            for idx in member_indices:
                sid = sample_ids[int(idx)]
                for lbl in seed_labels.get(sid, []):
                    counts[lbl] = counts.get(lbl, 0) + 1
            if counts:
                best_lbl = max(counts.items(), key=lambda item: (item[1], item[0]))[0]
                purity = float(counts[best_lbl]) / float(sum(counts.values()))
                cluster_label[int(cid)] = (best_lbl, purity)
            else:
                cluster_vec = l2_normalize_fp32(
                    emb_fp32[torch.as_tensor(member_indices, dtype=torch.long)].mean(dim=0, keepdim=True)
                )
                scores = cosine_prototype_scores(cluster_vec, centroids)[0]
                best_idx = int(scores.argmax().item())
                cluster_label[int(cid)] = (classes[best_idx], float(scores[best_idx].item()))

        for i, sid in enumerate(sample_ids):
            if sid in seed_labels and seed_labels[sid]:
                continue
            lbl, conf = cluster_label[int(cluster_ids[i])]
            assignments[sid] = LabelAssignment(
                sample_id=sid,
                labels=[lbl],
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
        probs = _label_spreading_probs(emb_fp32, sample_ids, seed_labels, classes)
        return _probs_to_assignments(
            probs, sample_ids, seed_labels, classes, self.label_mode, source="b3_label_spreading"
        )

    def _run_b4_zero_shot(
        self,
        emb_fp32: torch.Tensor,
        sample_ids: Sequence[str],
        seed_labels: Mapping[str, Sequence[str]],
        classes: Sequence[str],
        *,
        task: Any | None = None,
        class_embeddings: torch.Tensor | None = None,
    ) -> dict[str, LabelAssignment]:
        assignments = _build_seed_assignments(sample_ids, seed_labels)
        if not classes:
            return assignments

        proto_emb: torch.Tensor | None = None
        if class_embeddings is not None and class_embeddings.shape[0] == len(classes):
            proto_emb = l2_normalize_fp32(class_embeddings.detach().cpu())
        elif task is not None and hasattr(task, "featurize"):
            try:
                modality = "text" if getattr(task, "task_type", None) and "text" in str(task.task_type).lower() else None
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
                    prompt_emb, _ = task.featurize(prompt_records)
                    if prompt_emb.shape == (len(classes), emb_fp32.shape[1]):
                        proto_emb = l2_normalize_fp32(prompt_emb.detach().cpu())
            except Exception:
                proto_emb = None

        if proto_emb is None:
            proto_emb = _compute_class_centroids(emb_fp32, sample_ids, seed_labels, classes)

        scores = cosine_prototype_scores(emb_fp32, proto_emb)
        for i, sid in enumerate(sample_ids):
            if sid in seed_labels and seed_labels[sid]:
                continue
            row = scores[i]
            if self.label_mode == LabelMode.SINGLE_LABEL:
                best_idx = int(row.argmax().item())
                assignments[sid] = LabelAssignment(
                    sample_id=sid,
                    labels=[classes[best_idx]],
                    source="b4_zero_shot",
                    round_idx=1,
                    confidence=float(row[best_idx].item()),
                    status="auto",
                )
            else:
                chosen = [classes[c] for c in range(len(classes)) if float(row[c].item()) >= 0.0]
                if not chosen:
                    chosen = [classes[int(row.argmax().item())]]
                assignments[sid] = LabelAssignment(
                    sample_id=sid,
                    labels=chosen,
                    source="b4_zero_shot",
                    round_idx=1,
                    confidence=float(row.max().item()),
                    status="auto",
                )
        return assignments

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
                            confidence=float(conf[local_i].item()),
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
                            confidence=float(conf_mat[local_i][row_acc].max().item()),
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
    ) -> tuple[dict[str, LabelAssignment], list[Any], dict[str, Any]]:
        adapted_embeddings = emb_fp32
        extra: dict[str, Any] = {"adapted": False, "guard_passed": True, "fallback_reason": ""}

        if task is not None and samples is not None and hasattr(task, "adapt") and hasattr(task, "featurize"):
            adapt_cfg = copy.deepcopy(self.adapt_cfg)
            adapt_cfg.training.seed = int(cfg.seed)
            if smoke_test:
                adapt_cfg.training.epochs = 1
                adapt_cfg.training.batch_size = min(adapt_cfg.training.batch_size, max(2, len(samples)))

            id_to_idx = {sid: i for i, sid in enumerate(sample_ids)}
            classes = _collect_classes(seed_labels, ground_truth)
            class_to_idx = {c: i for i, c in enumerate(classes)}
            seed_indices: list[int] = []
            seed_targets: list[int] = []
            for sid, lbls in seed_labels.items():
                if sid in id_to_idx and lbls and lbls[0] in class_to_idx:
                    seed_indices.append(id_to_idx[sid])
                    seed_targets.append(class_to_idx[lbls[0]])

            adapt_kwargs: dict[str, Any] = {
                "samples": samples,
                "adapt_cfg": adapt_cfg,
                "seed_indices": seed_indices if len(seed_indices) >= 2 else None,
                "seed_labels": seed_targets if len(seed_targets) >= 2 else None,
                "use_lora": True,
                "smoke_test": smoke_test,
            }
            if synthetic_images is not None:
                adapt_kwargs["synthetic_images"] = synthetic_images

            try:
                adapt_out = task.adapt(**adapt_kwargs)
                guard_metrics = adapt_out.get("guard_metrics")
                extra["adapted"] = bool(adapt_out.get("adapted", False))
                extra["rolled_back_adapt"] = bool(adapt_out.get("rolled_back", False))
                if guard_metrics is not None:
                    extra["guard_passed"] = bool(getattr(guard_metrics, "passed", True))
                if bool(adapt_out.get("adapted", False)) and not bool(adapt_out.get("rolled_back", False)):
                    featurize_kwargs: dict[str, Any] = {}
                    if synthetic_images is not None:
                        featurize_kwargs["synthetic_images"] = synthetic_images
                    new_emb, _ = task.featurize(samples, **featurize_kwargs)
                    adapted_embeddings = l2_normalize_fp32(new_emb.detach().cpu())
            except Exception as exc:
                extra["fallback_reason"] = str(exc)

        engine = BloomEngine(config=cfg, label_mode=self.label_mode)
        out = engine.run(
            embeddings=adapted_embeddings,
            sample_ids=list(sample_ids),
            seed_labels={k: list(v) for k, v in seed_labels.items()},
            auditor=auditor,
        )
        return out["assignments"], out["rounds"], extra
