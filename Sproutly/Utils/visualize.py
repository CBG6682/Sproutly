"""Matplotlib visualization helpers for training, embeddings, benchmarks, and cases."""

from __future__ import annotations

import math
import os
import sys
import textwrap
from collections import deque
from pathlib import Path
from typing import Any, Sequence

import matplotlib

if "ipykernel" not in sys.modules and not os.environ.get("MPLBACKEND"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


def _prepare_save_path(save_path: str | Path | None, default_name: str) -> Path:
    """Resolve and create parent directory for output figure path."""
    target = Path(save_path) if save_path is not None else Path("Assets") / default_name
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _to_numpy_2d(embeddings: torch.Tensor | np.ndarray) -> np.ndarray:
    """Convert embeddings tensor/array to contiguous FP32 2D numpy array."""
    if isinstance(embeddings, torch.Tensor):
        arr = embeddings.detach().cpu().to(dtype=torch.float32).numpy()
    else:
        arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr


def _project_2d(
    arr: np.ndarray,
    method: str,
    seed: int,
) -> tuple[np.ndarray, str]:
    """Project [N, D] embeddings to [N, 2] using UMAP or PCA/SVD fallback."""
    n_samples, n_dims = arr.shape
    if n_samples == 0:
        return np.zeros((0, 2), dtype=np.float32), "Empty"
    if n_dims == 0:
        return np.zeros((n_samples, 2), dtype=np.float32), "Zero-Dim"
    if n_dims == 1:
        zeros = np.zeros((n_samples, 1), dtype=np.float32)
        return np.concatenate([arr, zeros], axis=1), "1D Pad"
    if n_samples == 1:
        return arr[:, :2].astype(np.float32), "Single-Sample Slice"

    req_method = method.strip().lower()
    if req_method == "umap" and n_samples >= 5:
        try:
            import umap  # type: ignore[import-untyped]

            n_neighbors = max(2, min(15, n_samples - 1))
            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=n_neighbors,
                random_state=seed,
            )
            proj = reducer.fit_transform(arr)
            return np.asarray(proj, dtype=np.float32), "UMAP 2D"
        except Exception:
            pass

    try:
        from sklearn.decomposition import PCA  # type: ignore[import-untyped]

        pca = PCA(n_components=2, random_state=seed)
        proj = pca.fit_transform(arr)
        label = "PCA 2D (Fallback)" if req_method == "umap" else "PCA 2D"
        return np.asarray(proj, dtype=np.float32), label
    except Exception:
        centered = arr - arr.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        comps = vt[:2].T
        if comps.shape[1] < 2:
            pad = np.zeros((comps.shape[0], 2 - comps.shape[1]), dtype=np.float32)
            comps = np.concatenate([comps, pad], axis=1)
        proj = centered @ comps
        label = "SVD-PCA 2D (Fallback)" if req_method == "umap" else "SVD-PCA 2D"
        return np.asarray(proj, dtype=np.float32), label


def plot_training_curves(
    history: dict[str, list[float]],
    save_path: str | Path,
) -> Path:
    """Plot 2x1 Bloom Loop expansion curves or generic training progress."""
    out_path = _prepare_save_path(save_path, "training_curves.png")
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), dpi=150)

    bloom_keys = ("coverage", "accepted_count", "audit_error_rate", "tau_sim")
    is_bloom_history = any(bool(history.get(k)) for k in bloom_keys)

    if is_bloom_history:
        # Subplot 1: Bloom Coverage & Accepted Count per Round
        ax_cov = axes[0]
        cov_vals = history.get("coverage") or []
        acc_vals = history.get("accepted_count") or []
        handles: list[Any] = []
        labels: list[str] = []

        if len(cov_vals) > 0:
            line_cov = ax_cov.plot(
                range(1, len(cov_vals) + 1),
                cov_vals,
                marker="o",
                color="tab:blue",
                linewidth=2.0,
                label="Coverage",
            )
            handles.extend(line_cov)
            labels.append("Coverage")
            ax_cov.set_ylabel("Coverage", color="tab:blue")

        if len(acc_vals) > 0:
            ax_cnt = ax_cov.twinx() if len(cov_vals) > 0 else ax_cov
            line_cnt = ax_cnt.plot(
                range(1, len(acc_vals) + 1),
                acc_vals,
                marker="s",
                linestyle="--",
                color="tab:green",
                linewidth=1.8,
                label="Accepted Count",
            )
            handles.extend(line_cnt)
            labels.append("Accepted Count")
            ax_cnt.set_ylabel("Accepted Count", color="tab:green")

        ax_cov.set_title("Bloom Coverage & Accepted Count per Round")
        ax_cov.set_xlabel("Round")
        ax_cov.grid(True, linestyle="--", alpha=0.4)
        if handles:
            ax_cov.legend(handles, labels, loc="best")
        else:
            ax_cov.text(0.5, 0.5, "No Bloom coverage data", ha="center", va="center", transform=ax_cov.transAxes)

        # Subplot 2: Audit Error Rate & Tau Threshold Schedule
        ax_sched = axes[1]
        err_vals = history.get("audit_error_rate") or []
        tau_vals = history.get("tau_sim") or []
        has_sched = False
        if len(err_vals) > 0:
            ax_sched.plot(
                range(1, len(err_vals) + 1),
                err_vals,
                marker="o",
                color="tab:red",
                linewidth=1.8,
                label="Audit Error Rate",
            )
            has_sched = True
        if len(tau_vals) > 0:
            ax_sched.plot(
                range(1, len(tau_vals) + 1),
                tau_vals,
                marker="^",
                color="tab:purple",
                linewidth=1.8,
                label="Tau Sim",
            )
            has_sched = True

        ax_sched.set_title("Audit Error Rate & Tau Threshold Schedule")
        ax_sched.set_xlabel("Round")
        ax_sched.set_ylabel("Rate / Threshold")
        ax_sched.grid(True, linestyle="--", alpha=0.4)
        if has_sched:
            ax_sched.legend(loc="best")
        else:
            ax_sched.text(0.5, 0.5, "No audit/tau metrics recorded", ha="center", va="center", transform=ax_sched.transAxes)
    else:
        # Subplot 1: Generic loss / progress
        ax_loss = axes[0]
        step_losses = history.get("step_losses") or []
        epoch_losses = history.get("train_loss") or []
        has_loss = False
        if len(step_losses) > 0:
            ax_loss.plot(range(1, len(step_losses) + 1), step_losses, label="Step Loss", linewidth=1.8)
            has_loss = True
        if len(epoch_losses) > 0:
            x_ep = (
                np.linspace(1, len(step_losses), len(epoch_losses))
                if len(step_losses) > 0
                else range(1, len(epoch_losses) + 1)
            )
            ax_loss.plot(x_ep, epoch_losses, marker="o", label="Epoch Loss", linewidth=2.0)
            has_loss = True

        ax_loss.set_title("Training / Expansion Progress")
        ax_loss.set_xlabel("Step / Epoch")
        ax_loss.set_ylabel("Loss")
        ax_loss.grid(True, linestyle="--", alpha=0.4)
        if has_loss:
            ax_loss.legend(loc="best")
        else:
            ax_loss.text(0.5, 0.5, "No loss values recorded", ha="center", va="center", transform=ax_loss.transAxes)

        # Subplot 2: Auxiliary metrics
        ax_aux = axes[1]
        grad_norms = history.get("grad_norms") or []
        aux_keys = [
            k for k in ("knn_stability", "silhouette_score", "effective_rank", "loso_accuracy")
            if history.get(k)
        ]
        has_aux = False
        if len(grad_norms) > 0:
            ax_aux.plot(range(1, len(grad_norms) + 1), grad_norms, color="tab:orange", label="Grad Norm", linewidth=1.6)
            has_aux = True
        for a_key in aux_keys:
            vals = history[a_key]
            ax_aux.plot(range(1, len(vals) + 1), vals, marker="s", label=a_key, linewidth=1.5)
            has_aux = True

        lrs = history.get("lrs") or []
        if len(lrs) > 0 and not aux_keys:
            ax_lr = ax_aux.twinx()
            ax_lr.plot(range(1, len(lrs) + 1), lrs, color="tab:green", linestyle=":", label="Learning Rate")
            ax_lr.set_ylabel("LR", color="tab:green")
            has_aux = True

        ax_aux.set_title("Auxiliary Metrics")
        ax_aux.set_xlabel("Step / Checkpoint")
        ax_aux.set_ylabel("Value")
        ax_aux.grid(True, linestyle="--", alpha=0.4)
        if has_aux:
            ax_aux.legend(loc="best")
        else:
            ax_aux.text(0.5, 0.5, "No auxiliary metrics recorded", ha="center", va="center", transform=ax_aux.transAxes)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


plot_bloom_curves = plot_training_curves


def plot_embedding_projection(
    embeddings: torch.Tensor | np.ndarray,
    labels: list[str],
    method: str = "umap",
    save_path: str | Path | None = None,
    seed: int = 42,
    anchor_mask: Sequence[bool] | None = None,
) -> Path:
    """Plot 2D embedding scatter using UMAP with automatic PCA fallback."""
    out_path = _prepare_save_path(save_path, "embedding_projection.png")
    arr = _to_numpy_2d(embeddings)
    proj, method_label = _project_2d(arr, method=method, seed=seed)

    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=150)
    if len(proj) == 0:
        ax.text(0.5, 0.5, "No embeddings to visualize", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Embedding Projection (Empty)")
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        return out_path

    aligned_labels = list(labels[: len(proj)])
    while len(aligned_labels) < len(proj):
        aligned_labels.append("unknown")

    unique_labels = list(dict.fromkeys(aligned_labels))
    cmap = plt.get_cmap("tab10" if len(unique_labels) <= 10 else "tab20")
    anchor_arr = np.asarray(list(anchor_mask), dtype=bool) if anchor_mask is not None else None

    for idx, cls_name in enumerate(unique_labels):
        cls_mask = np.asarray([lbl == cls_name for lbl in aligned_labels], dtype=bool)
        color = "#9ca3af" if cls_name.lower() == "unknown" else cmap(idx % cmap.N)
        ax.scatter(
            proj[cls_mask, 0],
            proj[cls_mask, 1],
            s=28,
            alpha=0.8,
            color=color,
            label=cls_name,
            edgecolors="none",
        )
        if anchor_arr is not None and len(anchor_arr) == len(proj):
            seed_cls_mask = cls_mask & anchor_arr
            if np.any(seed_cls_mask):
                ax.scatter(
                    proj[seed_cls_mask, 0],
                    proj[seed_cls_mask, 1],
                    s=95,
                    marker="*",
                    color=color,
                    edgecolors="black",
                    linewidths=0.9,
                    zorder=5,
                )

    if anchor_arr is not None and np.any(anchor_arr):
        ax.scatter([], [], s=95, marker="*", color="white", edgecolors="black", label="Anchor Seed")

    ax.set_title(f"Embedding Space Projection ({method_label})")
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")
    ax.grid(True, linestyle="--", alpha=0.35)
    if len(unique_labels) <= 15:
        ax.legend(loc="best", fontsize=8, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_cost_accuracy_panel(
    ax_cost: plt.Axes,
    df: pd.DataFrame,
    method_col: str,
) -> None:
    """Plot Accuracy vs Human Cost with mean +/- std shading across seeds."""
    cost_col = "human_cost" if "human_cost" in df.columns else ("cost" if "cost" in df.columns else None)
    acc_col = "accuracy" if "accuracy" in df.columns else ("macro_f1" if "macro_f1" in df.columns else None)
    if cost_col and acc_col:
        has_k_seeds = "k_seeds" in df.columns
        has_multi_per_cost = (not has_k_seeds) and bool(
            len(df) > 0 and df.groupby([method_col, cost_col], sort=False).size().max() > 1
        )
        group_key = "k_seeds" if has_k_seeds else (cost_col if has_multi_per_cost else None)

        for name, grp in df.groupby(method_col, sort=False):
            if group_key is not None:
                agg_grp = (
                    grp.groupby(group_key, sort=True)
                    .agg(
                        cost_mean=(cost_col, "mean"),
                        acc_mean=(acc_col, "mean"),
                        acc_std=(acc_col, "std"),
                    )
                    .reset_index()
                )
                x_vals = agg_grp["cost_mean"].to_numpy(dtype=float)
                y_mean = agg_grp["acc_mean"].to_numpy(dtype=float)
                y_std = np.nan_to_num(agg_grp["acc_std"].to_numpy(dtype=float), nan=0.0)
                (line,) = ax_cost.plot(
                    x_vals,
                    y_mean,
                    marker="o",
                    linewidth=1.8,
                    label=str(name),
                )
                if np.any(y_std > 0.0):
                    ax_cost.fill_between(
                        x_vals,
                        np.clip(y_mean - y_std, 0.0, 1.0),
                        np.clip(y_mean + y_std, 0.0, 1.0),
                        color=line.get_color(),
                        alpha=0.15,
                    )
            else:
                grp_sorted = grp.sort_values(cost_col)
                ax_cost.plot(
                    grp_sorted[cost_col],
                    grp_sorted[acc_col],
                    marker="o",
                    linewidth=1.8,
                    label=str(name),
                )
        ax_cost.set_xlabel("Human Label Cost (queries)")
        ax_cost.set_ylabel(acc_col.replace("_", " ").title())
        ax_cost.legend(loc="best", fontsize=7)
    else:
        ax_cost.text(0.5, 0.5, "Missing cost/accuracy columns", ha="center", va="center", transform=ax_cost.transAxes)
    ax_cost.set_title("Accuracy vs Human Cost")
    ax_cost.grid(True, linestyle="--", alpha=0.4)


def _plot_selective_accuracy_panel(
    ax_sel: plt.Axes,
    df: pd.DataFrame,
    method_col: str,
) -> None:
    """Plot Selective Auto-Accuracy vs Coverage per method."""
    agg = df.groupby(method_col, sort=False).mean(numeric_only=True)
    plotted = False
    for method, row in agg.iterrows():
        cov_val = float(row.get("coverage", float("nan")))
        auto_val = float(row.get("auto_accuracy", float("nan")))
        if not (np.isfinite(cov_val) and np.isfinite(auto_val)):
            continue
        plotted = True
        ax_sel.scatter([cov_val], [auto_val], s=65, zorder=4, label=str(method))
        ax_sel.annotate(
            str(method),
            (cov_val, auto_val),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=8,
        )
    if not plotted:
        ax_sel.text(0.5, 0.5, "No selective accuracy data", ha="center", va="center", transform=ax_sel.transAxes)
    ax_sel.set_xlim(0.0, 1.05)
    ax_sel.set_ylim(0.0, 1.05)
    ax_sel.set_xlabel("Coverage")
    ax_sel.set_ylabel("Auto-Accuracy")
    ax_sel.set_title("Selective Auto-Accuracy vs Coverage")
    ax_sel.grid(True, linestyle="--", alpha=0.4)


def plot_benchmark_comparison(
    results_df: pd.DataFrame,
    save_path: str | Path,
) -> Path:
    """Plot benchmark comparison (2x2 with Selective Auto-Accuracy or 1x3 fallback)."""
    out_path = _prepare_save_path(save_path, "benchmark_comparison.png")

    if results_df is None or results_df.empty:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150)
        for ax, title in zip(axes, ["Accuracy vs Human Cost", "Latency & Peak VRAM", "Label Coverage"]):
            ax.text(0.5, 0.5, "No benchmark records", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
        fig.tight_layout()
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        return out_path

    df = results_df.copy()
    method_col = "method" if "method" in df.columns else ("baseline" if "baseline" in df.columns else None)
    if method_col is None:
        df["_method"] = [f"M{i}" for i in range(len(df))]
        method_col = "_method"

    has_selective = ("auto_accuracy" in df.columns) and ("coverage" in df.columns)
    if has_selective:
        fig, axes_2d = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=150)
        ax_cost = axes_2d[0, 0]
        ax_sel = axes_2d[0, 1]
        ax_lat = axes_2d[1, 0]
        ax_cov = axes_2d[1, 1]
    else:
        fig, axes_1d = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150)
        ax_cost = axes_1d[0]
        ax_sel = None
        ax_lat = axes_1d[1]
        ax_cov = axes_1d[2]

    # Subplot 1: Accuracy vs Human Cost
    _plot_cost_accuracy_panel(ax_cost, df, method_col)

    # Subplot 2 (2x2 only): Selective Auto-Accuracy vs Coverage
    if ax_sel is not None:
        _plot_selective_accuracy_panel(ax_sel, df, method_col)

    # Subplot 3: Latency & Peak VRAM
    agg = df.groupby(method_col, sort=False).mean(numeric_only=True)
    methods = [str(m) for m in agg.index]
    x = np.arange(len(methods))
    lat_col = next(
        (c for c in ("latency_ms", "infer_latency_ms", "train_latency_ms") if c in agg.columns),
        None,
    )
    vram_col = "peak_vram_mb" if "peak_vram_mb" in agg.columns else None
    acc_col = "accuracy" if "accuracy" in agg.columns else ("macro_f1" if "macro_f1" in agg.columns else None)

    ax_vram = None
    if lat_col is not None:
        ax_lat.bar(x - 0.18 if vram_col else x, agg[lat_col].to_numpy(), width=0.35 if vram_col else 0.55, label="Latency (ms)", color="tab:blue")
        ax_lat.set_ylabel("Latency (ms)")
    if vram_col is not None and float(agg[vram_col].max()) > 0.0:
        ax_vram = ax_lat.twinx()
        ax_vram.bar(x + 0.18, agg[vram_col].to_numpy(), width=0.35, label="Peak VRAM (MB)", color="tab:red", alpha=0.75)
        ax_vram.set_ylabel("Peak VRAM (MB)", color="tab:red")
    if lat_col is None and vram_col is None:
        ax_lat.text(0.5, 0.5, "No latency/VRAM data", ha="center", va="center", transform=ax_lat.transAxes)
    else:
        handles, labels = ax_lat.get_legend_handles_labels()
        if ax_vram is not None:
            v_handles, v_labels = ax_vram.get_legend_handles_labels()
            handles.extend(v_handles)
            labels.extend(v_labels)
        if handles:
            ax_lat.legend(handles, labels, loc="upper left", fontsize=7)
    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels(methods, rotation=30, ha="right", fontsize=8)
    ax_lat.set_title("Step Latency & Peak VRAM")
    ax_lat.grid(True, axis="y", linestyle="--", alpha=0.4)

    # Subplot 4: Coverage comparison
    cov_col = "coverage" if "coverage" in agg.columns else acc_col
    if cov_col is not None:
        ax_cov.bar(x, agg[cov_col].to_numpy(), width=0.55, color="tab:green", alpha=0.85)
        ax_cov.set_ylim(0.0, max(1.05, float(agg[cov_col].max()) * 1.1))
        ax_cov.set_ylabel(cov_col.replace("_", " ").title())
    else:
        ax_cov.text(0.5, 0.5, "No coverage data", ha="center", va="center", transform=ax_cov.transAxes)
    ax_cov.set_xticks(x)
    ax_cov.set_xticklabels(methods, rotation=30, ha="right", fontsize=8)
    ax_cov.set_title("Coverage Comparison")
    ax_cov.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_ablation_summary(
    ablation_df: pd.DataFrame,
    save_path: str | Path,
) -> Path:
    """Plot grouped bar charts summarizing ablation factors across accuracy, coverage, and auto-accuracy."""
    out_path = _prepare_save_path(save_path, "ablation_summary.png")
    required_cols = {"factor", "value", "accuracy"}
    if ablation_df is None or ablation_df.empty or not required_cols.issubset(set(ablation_df.columns)):
        fig, ax = plt.subplots(1, 1, figsize=(8.0, 4.5), dpi=150)
        ax.text(0.5, 0.5, "No ablation records", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Ablation Summary")
        fig.tight_layout()
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        return out_path

    df = ablation_df.copy()
    factors = [str(f) for f in df["factor"].astype(str).unique()]
    n_factors = len(factors)
    n_cols = min(4, max(1, n_factors))
    n_rows = int(math.ceil(n_factors / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.6 * n_rows), dpi=150)
    axes_flat = list(np.atleast_1d(axes).ravel())

    metrics = ["accuracy"]
    if "coverage" in df.columns:
        metrics.append("coverage")
    if "auto_accuracy" in df.columns:
        metrics.append("auto_accuracy")
    metric_colors = {
        "accuracy": "tab:blue",
        "coverage": "tab:green",
        "auto_accuracy": "tab:orange",
    }

    bar_width = 0.8 / max(1, len(metrics))
    for idx, factor_name in enumerate(factors):
        ax = axes_flat[idx]
        sub = df[df["factor"].astype(str) == factor_name].copy()
        sub["_val_str"] = sub["value"].astype(str)
        agg = sub.groupby("_val_str", sort=False).mean(numeric_only=True)
        vals = [str(v) for v in agg.index]
        x = np.arange(len(vals), dtype=float)
        offsets = (np.arange(len(metrics), dtype=float) - 0.5 * (len(metrics) - 1)) * bar_width

        for m_idx, metric in enumerate(metrics):
            y_vals = np.nan_to_num(agg[metric].to_numpy(dtype=float), nan=0.0)
            ax.bar(
                x + offsets[m_idx],
                y_vals,
                width=bar_width,
                label=metric.replace("_", " ").title(),
                color=metric_colors.get(metric, None),
                alpha=0.88,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(vals, rotation=20, ha="right", fontsize=8)
        ax.set_ylim(0.0, 1.08)
        ax.set_title(factor_name, fontsize=10)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        if idx == 0:
            ax.legend(loc="best", fontsize=7)

    for ax in axes_flat[n_factors:]:
        ax.axis("off")

    fig.suptitle("Ablation Study Summary", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _render_case_cell(
    ax: plt.Axes,
    record: dict[str, Any] | None,
    row_kind: str,
) -> None:
    """Render one image or text prediction case inside a subplot cell."""
    ax.set_xticks([])
    ax.set_yticks([])
    if record is None:
        ax.axis("off")
        ax.text(0.5, 0.5, f"No {row_kind} case", ha="center", va="center", fontsize=9, color="#6b7280")
        return

    sid = str(record.get("sample_id", "unknown"))
    gt = str(record.get("ground_truth", "?"))
    pred = str(record.get("prediction", "?"))
    conf = float(record.get("confidence", 0.0))
    content = record.get("content", "")
    is_correct = bool(record.get("is_correct", False))

    rendered_image = False
    if isinstance(content, torch.Tensor):
        img_tensor = content.detach().cpu()
        if img_tensor.is_floating_point():
            img_tensor = img_tensor.float()
        img = img_tensor.numpy()
        if img.ndim == 3 and img.shape[0] in (1, 3, 4):
            img = np.transpose(img, (1, 2, 0))
        if img.ndim == 3 and img.shape[2] == 1:
            img = img[:, :, 0]
        img = np.clip(img, 0.0, 1.0) if img.dtype.kind == "f" else img
        ax.imshow(img)
        rendered_image = True
    elif isinstance(content, np.ndarray) and content.ndim in (2, 3):
        ax.imshow(content)
        rendered_image = True
    elif isinstance(content, (str, Path)):
        raw_str = str(content)
        has_bad_chars = "\n" in raw_str or "\r" in raw_str or "\x00" in raw_str
        if isinstance(content, Path) or (0 < len(raw_str) <= 4096 and not has_bad_chars):
            try:
                candidate_path = Path(content)
                if (
                    candidate_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"}
                    and all(len(part.encode("utf-8", errors="ignore")) <= 255 for part in candidate_path.parts)
                    and candidate_path.is_file()
                ):
                    from PIL import Image

                    with Image.open(candidate_path) as im:
                        ax.imshow(im.convert("RGB"))
                    rendered_image = True
            except (OSError, ValueError):
                rendered_image = False

    if not rendered_image:
        wrapped = textwrap.fill(str(content)[:180], width=26) or "<empty>"
        bg_color = "#f0fdf4" if is_correct else "#fef2f2"
        ax.set_facecolor(bg_color)
        ax.text(
            0.5,
            0.5,
            wrapped,
            ha="center",
            va="center",
            fontsize=8,
            wrap=True,
            transform=ax.transAxes,
        )

    border_color = "#16a34a" if is_correct else "#dc2626"
    for spine in ax.spines.values():
        spine.set_edgecolor(border_color)
        spine.set_linewidth(1.8)

    ax.set_title(
        f"ID: {sid} | GT: {gt}\nPred: {pred} | Conf: {conf:.2f}",
        fontsize=8,
        color=border_color,
        pad=4,
    )


def _select_diverse_cases(
    sorted_records: list[dict[str, Any]],
    k: int,
) -> list[dict[str, Any]]:
    """Select up to k records round-robin across ground_truth classes."""
    if k <= 0 or not sorted_records:
        return []
    buckets: dict[str, deque[dict[str, Any]]] = {}
    for rec in sorted_records:
        cls_key = str(rec.get("ground_truth", "?"))
        if cls_key not in buckets:
            buckets[cls_key] = deque()
        buckets[cls_key].append(rec)

    selected: list[dict[str, Any]] = []
    keys = list(buckets.keys())
    while len(selected) < k and keys:
        next_keys: list[str] = []
        for cls_key in keys:
            queue = buckets[cls_key]
            if queue:
                selected.append(queue.popleft())
                if len(selected) >= k:
                    break
            if queue:
                next_keys.append(cls_key)
        keys = next_keys
    return selected


def plot_prediction_cases(
    records: list[dict[str, Any]],
    save_path: str | Path,
    top_k: int = 4,
) -> Path:
    """Plot 2xK grid separating top Success Cases and Failure / High-Error Cases."""
    out_path = _prepare_save_path(save_path, "prediction_cases.png")
    k = max(1, int(top_k))
    fig, axes = plt.subplots(2, k, figsize=(3.4 * k, 6.2), dpi=150)
    if k == 1:
        axes = np.asarray(axes).reshape(2, 1)

    success_pool = _select_diverse_cases(
        sorted(
            [r for r in records if bool(r.get("is_correct", False))],
            key=lambda r: float(r.get("confidence", 0.0)),
            reverse=True,
        ),
        k,
    )

    failure_pool = _select_diverse_cases(
        sorted(
            [r for r in records if not bool(r.get("is_correct", False))],
            key=lambda r: float(r.get("confidence", 0.0)),
            reverse=True,
        ),
        k,
    )

    row2_label = "Failure / High-Error Cases"
    if not failure_pool and records:
        failure_pool = _select_diverse_cases(
            sorted(
                records,
                key=lambda r: float(r.get("confidence", 0.0)),
            ),
            k,
        )
        row2_label = "Lowest-Confidence Cases (No Failures)"

    for col in range(k):
        rec_s = success_pool[col] if col < len(success_pool) else None
        _render_case_cell(axes[0, col], rec_s, row_kind="success")

        rec_f = failure_pool[col] if col < len(failure_pool) else None
        _render_case_cell(axes[1, col], rec_f, row_kind="failure")

    axes[0, 0].set_ylabel("Success Cases", fontsize=10, fontweight="bold", color="#16a34a")
    axes[1, 0].set_ylabel(row2_label, fontsize=10, fontweight="bold", color="#dc2626")

    fig.suptitle("Prediction Inspection: Success vs Failure Cases", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0.02, 0.0, 1.0, 0.95])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
