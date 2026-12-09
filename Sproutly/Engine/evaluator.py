from __future__ import annotations

from typing import Mapping, Sequence

from Sproutly.Core.schemas import LabelAssignment, LabelMode


def _normalize_mode(label_mode: LabelMode | str) -> LabelMode:
    """Convert string or enum label mode into LabelMode."""
    if isinstance(label_mode, LabelMode):
        return label_mode
    return LabelMode(str(label_mode))


def _normalize_assignments(
    assignments: Mapping[str, LabelAssignment] | Sequence[LabelAssignment],
) -> dict[str, LabelAssignment]:
    """Normalize sequence or mapping of LabelAssignment into a sample_id dict."""
    if isinstance(assignments, Mapping):
        return dict(assignments)
    return {item.sample_id: item for item in assignments}


def _normalize_gt_labels(raw: Sequence[str] | str) -> list[str]:
    """Normalize ground-truth label value into a list of non-empty strings."""
    if isinstance(raw, str):
        stripped = raw.strip()
        return [stripped] if stripped else []
    return [str(lbl).strip() for lbl in raw if str(lbl).strip()]


def _is_covered(assignment: LabelAssignment | None) -> bool:
    """Return True if an assignment holds a valid non-unknown prediction."""
    if assignment is None:
        return False
    if assignment.status in ("unknown", "review_queue"):
        return False
    clean_labels = [lbl for lbl in assignment.labels if lbl and lbl != "unknown"]
    return len(clean_labels) > 0


def _compute_f1(tp: int, fp: int, fn: int) -> float:
    """Compute F1 score safely with zero-division guard."""
    denom = 2 * tp + fp + fn
    if denom == 0:
        return 0.0
    return float(2 * tp) / float(denom)


def evaluate_predictions(
    assignments: Mapping[str, LabelAssignment] | Sequence[LabelAssignment],
    ground_truth: Mapping[str, Sequence[str] | str],
    label_mode: LabelMode | str = LabelMode.SINGLE_LABEL,
) -> dict[str, float]:
    """Evaluate single-label or multi-label predictions against ground truth."""
    mode = _normalize_mode(label_mode)
    assign_map = _normalize_assignments(assignments)

    if not ground_truth:
        return {
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "micro_f1": 0.0,
            "coverage": 0.0,
            "auto_accuracy": 0.0,
            "auto_count": 0.0,
            "unknown_count": 0.0,
            "selective_risk": 0.0,
            "effective_auto_yield": 0.0,
        }

    gt_clean: dict[str, list[str]] = {
        sid: _normalize_gt_labels(labels) for sid, labels in ground_truth.items()
    }
    pred_classes = {
        lbl
        for sid in gt_clean
        for lbl in (
            [x for x in assign_map[sid].labels if x and x != "unknown"]
            if _is_covered(assign_map.get(sid)) and assign_map.get(sid) is not None
            else []
        )
    }
    all_classes = sorted({lbl for labels in gt_clean.values() for lbl in labels} | pred_classes)

    total = len(gt_clean)
    correct_total = 0
    covered_count = 0
    unknown_count = 0
    auto_count = 0
    auto_correct = 0

    tp_by_class: dict[str, int] = {c: 0 for c in all_classes}
    fp_by_class: dict[str, int] = {c: 0 for c in all_classes}
    fn_by_class: dict[str, int] = {c: 0 for c in all_classes}

    for sid, gt_labels in gt_clean.items():
        assign = assign_map.get(sid)
        covered = _is_covered(assign)
        if not covered:
            unknown_count += 1
            pred_labels: list[str] = []
        else:
            covered_count += 1
            assert assign is not None
            pred_labels = [lbl for lbl in assign.labels if lbl and lbl != "unknown"]

        if mode == LabelMode.SINGLE_LABEL:
            gt_top = gt_labels[0] if gt_labels else None
            pred_top = pred_labels[0] if pred_labels else None
            is_match = covered and (gt_top is not None) and (pred_top == gt_top)
            if is_match:
                correct_total += 1

            for cls_name in all_classes:
                in_gt = gt_top == cls_name
                in_pred = covered and (pred_top == cls_name)
                if in_gt and in_pred:
                    tp_by_class[cls_name] += 1
                elif (not in_gt) and in_pred:
                    fp_by_class[cls_name] += 1
                elif in_gt and (not in_pred):
                    fn_by_class[cls_name] += 1
        else:
            gt_set = set(gt_labels)
            pred_set = set(pred_labels)
            is_match = covered and (pred_set == gt_set)
            if is_match:
                correct_total += 1

            for cls_name in all_classes:
                in_gt = cls_name in gt_set
                in_pred = cls_name in pred_set
                if in_gt and in_pred:
                    tp_by_class[cls_name] += 1
                elif (not in_gt) and in_pred:
                    fp_by_class[cls_name] += 1
                elif in_gt and (not in_pred):
                    fn_by_class[cls_name] += 1

        if covered and assign is not None and assign.status == "auto":
            auto_count += 1
            if is_match:
                auto_correct += 1

    if all_classes:
        per_class_f1 = [
            _compute_f1(tp_by_class[c], fp_by_class[c], fn_by_class[c])
            for c in all_classes
        ]
        macro_f1 = sum(per_class_f1) / float(len(all_classes))
    else:
        macro_f1 = 0.0

    total_tp = sum(tp_by_class.values())
    total_fp = sum(fp_by_class.values())
    total_fn = sum(fn_by_class.values())
    micro_f1 = _compute_f1(total_tp, total_fp, total_fn)

    auto_acc = (float(auto_correct) / float(auto_count)) if auto_count > 0 else 0.0
    return {
        "accuracy": float(correct_total) / float(total),
        "macro_f1": float(macro_f1),
        "micro_f1": float(micro_f1),
        "coverage": float(covered_count) / float(total),
        "auto_accuracy": auto_acc,
        "auto_count": float(auto_count),
        "unknown_count": float(unknown_count),
        "selective_risk": float(1.0 - auto_acc) if auto_count > 0 else 0.0,
        "effective_auto_yield": float(auto_correct) / float(total),
    }


def compute_cost_curve_auc(
    costs: Sequence[int | float],
    accuracies: Sequence[float],
) -> float:
    """Compute normalized trapezoidal AUC across sorted (cost, accuracy) points."""
    if len(costs) != len(accuracies):
        raise ValueError(
            f"costs ({len(costs)}) and accuracies ({len(accuracies)}) must have the same length."
        )
    n_points = len(costs)
    if n_points == 0:
        return 0.0

    paired = sorted(zip((float(c) for c in costs), (float(a) for a in accuracies)), key=lambda x: x[0])
    c_min = paired[0][0]
    c_max = paired[-1][0]
    if c_max <= c_min:
        return sum(a for _, a in paired) / float(n_points)

    span = c_max - c_min
    auc = 0.0
    for idx in range(n_points - 1):
        c0, a0 = paired[idx]
        c1, a1 = paired[idx + 1]
        dx = (c1 - c0) / span
        auc += 0.5 * (a0 + a1) * dx
    return float(auc)
