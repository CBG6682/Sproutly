from __future__ import annotations

from abc import ABC, abstractmethod
import logging
import random
from typing import Any, Callable, Literal, Mapping, Sequence
import warnings

from Sproutly.Core.schemas import LabelAssignment

_LOGGER = logging.getLogger(__name__)


def _select_audit_batch_split(
    candidates: Sequence[LabelAssignment],
    sample_size: int,
    boundary_ratio: float,
    rng: random.Random,
) -> tuple[list[LabelAssignment], list[LabelAssignment]]:
    """Select boundary-closest and random candidates as disjoint (boundary_batch, random_batch)."""
    if not candidates or sample_size <= 0:
        return [], []

    n_total = min(sample_size, len(candidates))
    n_boundary = min(n_total, max(0, round(n_total * boundary_ratio)))

    # Sort ascending by confidence so lowest-margin candidates are audited first.
    ranked_indices = sorted(
        range(len(candidates)),
        key=lambda idx: (float(candidates[idx].confidence), candidates[idx].sample_id),
    )
    boundary_indices = ranked_indices[:n_boundary]
    remaining_indices = ranked_indices[n_boundary:]

    n_random = n_total - len(boundary_indices)
    random_indices = rng.sample(remaining_indices, k=n_random) if n_random > 0 and remaining_indices else []

    return (
        [candidates[idx] for idx in boundary_indices],
        [candidates[idx] for idx in random_indices],
    )


def _select_audit_batch(
    candidates: Sequence[LabelAssignment],
    sample_size: int,
    boundary_ratio: float,
    rng: random.Random,
) -> list[LabelAssignment]:
    """Select boundary-closest and random candidates for round auditing."""
    boundary_batch, random_batch = _select_audit_batch_split(
        candidates=candidates,
        sample_size=sample_size,
        boundary_ratio=boundary_ratio,
        rng=rng,
    )
    return boundary_batch + random_batch


class BaseAuditor(ABC):
    """Abstract base class for round auditors in the Bloom loop."""

    def __init__(self) -> None:
        self.total_human_queries: int = 0
        self.audit_history: list[dict[str, Any]] = []

    @abstractmethod
    def audit(
        self,
        candidates: Sequence[LabelAssignment],
        round_idx: int,
    ) -> tuple[list[LabelAssignment], float]:
        """Audit a batch of candidate assignments and return (reviewed_assignments, error_rate)."""


class OracleAuditor(BaseAuditor):
    """Automated auditor backed by ground-truth labels for simulation and benchmarking."""

    def __init__(
        self,
        ground_truth: Mapping[str, Sequence[str]],
        sample_size: int = 16,
        boundary_ratio: float = 0.5,
        seed: int = 42,
        rollback_error_mode: Literal["all", "random_only"] = "all",
    ) -> None:
        super().__init__()
        if sample_size < 0:
            raise ValueError("sample_size must be non-negative.")
        if not 0.0 <= boundary_ratio <= 1.0:
            raise ValueError("boundary_ratio must be within [0.0, 1.0].")
        if rollback_error_mode not in ("all", "random_only"):
            raise ValueError(
                f"Invalid rollback_error_mode '{rollback_error_mode}'. "
                "Expected 'all' or 'random_only'."
            )

        self.ground_truth: dict[str, list[str]] = {
            sid: list(labels) for sid, labels in ground_truth.items()
        }
        self.sample_size = sample_size
        self.boundary_ratio = boundary_ratio
        self.seed = seed
        self.rollback_error_mode = rollback_error_mode
        self._rng = random.Random(seed)

    def audit(
        self,
        candidates: Sequence[LabelAssignment],
        round_idx: int,
    ) -> tuple[list[LabelAssignment], float]:
        """Sample boundary and random candidates, verify against ground truth, and track query cost."""
        boundary_batch, random_batch = _select_audit_batch_split(
            candidates, self.sample_size, self.boundary_ratio, self._rng
        )
        selected = boundary_batch + random_batch
        if not selected:
            return [], 0.0

        boundary_count = len(boundary_batch)
        reviewed: list[LabelAssignment] = []
        errors = 0
        verified_count = 0
        random_errors = 0
        random_verified_count = 0
        for idx, cand in enumerate(selected):
            is_random = idx >= boundary_count
            if cand.sample_id in self.ground_truth:
                verified_count += 1
                gt_labels = list(self.ground_truth[cand.sample_id])
                is_error = set(cand.labels) != set(gt_labels)
                if is_error:
                    errors += 1
                if is_random:
                    random_verified_count += 1
                    if is_error:
                        random_errors += 1
                reviewed.append(
                    LabelAssignment(
                        sample_id=cand.sample_id,
                        labels=gt_labels,
                        source="oracle",
                        round_idx=round_idx,
                        confidence=1.0,
                        status="reviewed" if gt_labels else "unknown",
                    )
                )
            else:
                warnings.warn(
                    f"Sample '{cand.sample_id}' is missing from OracleAuditor ground_truth; "
                    "skipping verification.",
                    UserWarning,
                    stacklevel=2,
                )

        self.total_human_queries += verified_count
        if self.rollback_error_mode == "random_only" and random_verified_count > 0:
            error_rate = float(random_errors / random_verified_count)
        else:
            error_rate = float(errors / verified_count) if verified_count > 0 else 0.0
        self.audit_history.append(
            {
                "round_idx": round_idx,
                "audited_count": verified_count,
                "errors": errors,
                "error_rate": error_rate,
                "total_human_queries": self.total_human_queries,
            }
        )
        return reviewed, error_rate


class InteractiveCallbackAuditor(BaseAuditor):
    """Auditor delegating candidate verification to an interactive UI or user callback."""

    def __init__(
        self,
        callback: Callable[
            [list[LabelAssignment], int],
            tuple[list[LabelAssignment], float] | list[LabelAssignment],
        ]
        | None = None,
        sample_size: int = 16,
        boundary_ratio: float = 0.5,
        seed: int = 42,
        rollback_error_mode: Literal["all", "random_only"] = "all",
    ) -> None:
        super().__init__()
        if sample_size < 0:
            raise ValueError("sample_size must be non-negative.")
        if not 0.0 <= boundary_ratio <= 1.0:
            raise ValueError("boundary_ratio must be within [0.0, 1.0].")
        if rollback_error_mode not in ("all", "random_only"):
            raise ValueError(
                f"Invalid rollback_error_mode '{rollback_error_mode}'. "
                "Expected 'all' or 'random_only'."
            )

        self.callback = callback
        self.sample_size = sample_size
        self.boundary_ratio = boundary_ratio
        self.seed = seed
        self.rollback_error_mode = rollback_error_mode
        self._rng = random.Random(seed)
        if self.callback is None:
            warnings.warn(
                "InteractiveCallbackAuditor initialized with callback=None; "
                "audit() will auto-approve candidates with error_rate=0.0.",
                UserWarning,
                stacklevel=2,
            )

    def audit(
        self,
        candidates: Sequence[LabelAssignment],
        round_idx: int,
    ) -> tuple[list[LabelAssignment], float]:
        """Select an audit batch and pass it to the interactive callback."""
        boundary_batch, random_batch = _select_audit_batch_split(
            candidates, self.sample_size, self.boundary_ratio, self._rng
        )
        selected = boundary_batch + random_batch
        if not selected:
            return [], 0.0

        if self.callback is None:
            _LOGGER.warning(
                "InteractiveCallbackAuditor.audit called with callback=None at round %d; "
                "auto-approving %d candidates with error_rate=0.0.",
                round_idx,
                len(selected),
            )
            reviewed = [
                LabelAssignment(
                    sample_id=cand.sample_id,
                    labels=list(cand.labels),
                    source="interactive",
                    round_idx=round_idx,
                    confidence=1.0 if cand.labels else 0.0,
                    status="reviewed" if cand.labels else "unknown",
                )
                for cand in selected
            ]
            audited_count = len(selected)
            error_rate = 0.0
        else:
            result = self.callback(selected, round_idx)
            if isinstance(result, tuple):
                reviewed_seq, raw_err = result
                reviewed = list(reviewed_seq)
                audited_count = len(selected)
                error_rate = float(raw_err)
            else:
                reviewed = list(result)
                reviewed_map = {item.sample_id: item for item in reviewed}
                audited_items = [
                    (cand, reviewed_map[cand.sample_id])
                    for cand in selected
                    if cand.sample_id in reviewed_map
                    and reviewed_map[cand.sample_id].status != "review_queue"
                ]
                audited_count = len(audited_items)
                mismatches = sum(
                    1
                    for cand, item in audited_items
                    if item.status == "unknown" or set(item.labels) != set(cand.labels)
                )
                if self.rollback_error_mode == "random_only" and random_batch:
                    random_audited_items = [
                        (cand, reviewed_map[cand.sample_id])
                        for cand in random_batch
                        if cand.sample_id in reviewed_map
                        and reviewed_map[cand.sample_id].status != "review_queue"
                    ]
                    if random_audited_items:
                        random_mismatches = sum(
                            1
                            for cand, item in random_audited_items
                            if item.status == "unknown" or set(item.labels) != set(cand.labels)
                        )
                        error_rate = float(random_mismatches / len(random_audited_items))
                    else:
                        error_rate = float(mismatches / audited_count) if audited_count > 0 else 0.0
                else:
                    error_rate = float(mismatches / audited_count) if audited_count > 0 else 0.0

        self.total_human_queries += audited_count
        self.audit_history.append(
            {
                "round_idx": round_idx,
                "audited_count": audited_count,
                "error_rate": error_rate,
                "total_human_queries": self.total_human_queries,
            }
        )
        return list(reviewed), error_rate
