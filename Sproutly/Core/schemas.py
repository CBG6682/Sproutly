"""Core data schemas, enums, and configuration dataclasses for Sproutly."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Mapping

from Sproutly.Utils.repro import load_yaml_config


class TaskType(str, Enum):
    """Supported and reserved annotation task types."""

    IMAGE_CLS = "image_cls"
    TEXT_CLS = "text_cls"
    OBJECT_DET = "object_det"
    SEGMENTATION = "segmentation"
    NER = "ner"
    POS = "pos"
    SENTENCE_PAIR = "sentence_pair"


class LabelMode(str, Enum):
    """Label cardinality modes."""

    SINGLE_LABEL = "single_label"
    MULTI_LABEL = "multi_label"


_VALID_MODALITIES = ("image", "text")
_VALID_STATUSES = ("seed", "auto", "reviewed", "unknown", "review_queue")
_VALID_PROTOTYPE_MODES = ("medoid", "ema")
_VALID_PROBE_MODES = ("blend", "calibrated_blend", "gate")
_VALID_AUDIT_ERROR_MODES = ("all", "random_only")
_VALID_SCORING_MODES = ("max", "centroid_max")
_VALID_CLUSTER_BACKENDS = ("auto", "hdbscan", "kmeans")
_VALID_ENSEMBLE_MODES = ("softmax", "vote", "concat")
_VALID_ROLLBACK_MODES = ("round", "cluster_soft")
_VALID_MULTILABEL_AUDIT_METRICS = ("exact", "jaccard", "f1")


@dataclass
class SampleRecord:
    """Single unlabeled or seed data item."""

    id: str
    uri_or_text: str
    modality: Literal["image", "text"]
    split: str = "unlabeled"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id or not isinstance(self.id, str):
            raise ValueError("SampleRecord.id must be a non-empty string.")
        if self.modality not in _VALID_MODALITIES:
            raise ValueError(
                f"Invalid modality '{self.modality}'. Expected one of {_VALID_MODALITIES}."
            )
        self.metadata = dict(self.metadata)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SampleRecord":
        return cls(
            id=str(data["id"]),
            uri_or_text=str(data["uri_or_text"]),
            modality=data["modality"],
            split=str(data.get("split", "unlabeled")),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class LabelAssignment:
    """Label assignment for a sample produced by seed, auto-bloom, or human review."""

    sample_id: str
    labels: list[str]
    source: str
    round_idx: int
    confidence: float
    status: Literal["seed", "auto", "reviewed", "unknown", "review_queue"]

    def __post_init__(self) -> None:
        if not self.sample_id or not isinstance(self.sample_id, str):
            raise ValueError("LabelAssignment.sample_id must be a non-empty string.")
        if self.round_idx < 0:
            raise ValueError("LabelAssignment.round_idx must be >= 0.")
        if not (0.0 <= float(self.confidence) <= 1.0):
            raise ValueError("LabelAssignment.confidence must be in [0.0, 1.0].")
        if self.status not in _VALID_STATUSES:
            raise ValueError(
                f"Invalid status '{self.status}'. Expected one of {_VALID_STATUSES}."
            )
        self.labels = [str(label) for label in self.labels]
        self.confidence = float(self.confidence)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LabelAssignment":
        return cls(
            sample_id=str(data["sample_id"]),
            labels=list(data.get("labels", [])),
            source=str(data["source"]),
            round_idx=int(data["round_idx"]),
            confidence=float(data["confidence"]),
            status=data["status"],
        )


@dataclass
class RoundSummary:
    """Execution summary and quality metrics for a single Bloom round."""

    round_idx: int
    accepted_count: int
    unknown_count: int
    review_count: int
    audit_error_rate: float
    rolled_back: bool
    tau_sim_used: float
    coverage: float

    def __post_init__(self) -> None:
        if self.round_idx < 0:
            raise ValueError("RoundSummary.round_idx must be >= 0.")
        if not (0.0 <= float(self.audit_error_rate) <= 1.0):
            raise ValueError("RoundSummary.audit_error_rate must be in [0.0, 1.0].")
        if not (0.0 <= float(self.coverage) <= 1.0):
            raise ValueError("RoundSummary.coverage must be in [0.0, 1.0].")
        self.audit_error_rate = float(self.audit_error_rate)
        self.tau_sim_used = float(self.tau_sim_used)
        self.coverage = float(self.coverage)
        self.rolled_back = bool(self.rolled_back)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RoundSummary":
        return cls(
            round_idx=int(data["round_idx"]),
            accepted_count=int(data["accepted_count"]),
            unknown_count=int(data["unknown_count"]),
            review_count=int(data["review_count"]),
            audit_error_rate=float(data["audit_error_rate"]),
            rolled_back=bool(data["rolled_back"]),
            tau_sim_used=float(data["tau_sim_used"]),
            coverage=float(data["coverage"]),
        )


@dataclass
class BloomConfig:
    """Configuration for the Bloom iterative annotation loop."""

    tau_sim: float = 0.78
    tau_min: float = 0.55
    tau_max: float = 0.92
    tau_step_down: float = 0.04
    tau_step_up: float = 0.05
    tau_margin: float = 0.08
    rho: float = 0.80
    eps: float = 0.15
    delta: float = 0.01
    max_prototypes_per_class: int = 5
    max_rounds: int = 8
    max_consecutive_rollbacks: int = 2
    min_cluster_size: int = 5
    prototype_update_mode: Literal["medoid", "ema"] = "medoid"
    ema_momentum: float = 0.7
    use_secondary_probe: bool = True
    probe_weight: float = 0.3
    probe_min_samples_per_class: int = 1
    probe_mode: Literal["blend", "calibrated_blend", "gate"] = "blend"
    center_embeddings: bool = False
    auto_calibrate_tau: bool = False
    calibrate_quantile: float = 0.80
    audit_sample_size: int = 16
    audit_ratio: float = 1.0
    audit_boundary_ratio: float = 0.5
    seed: int = 42
    anchor_seeds: bool = True
    audit_error_mode: Literal["all", "random_only"] = "all"
    scoring_mode: Literal["max", "centroid_max"] = "max"
    centroid_weight: float = 0.5
    cluster_backend: Literal["auto", "hdbscan", "kmeans"] = "auto"
    hdbscan_max_dim: int = 64
    hdbscan_max_samples: int = 1000
    ensemble_mode: Literal["softmax", "vote", "concat"] = "softmax"
    ensemble_temperature: float = 0.25
    ensemble_weights: list[float] | None = None
    ensemble_agreement_threshold: float = 0.75
    adaptive_ensemble_weights: bool = True
    ensemble_weight_floor: float = 0.20
    ensemble_weight_temperature: float = 0.15
    ensemble_calibrate_confidence: bool = True
    zero_shot_prior_weight: float = 0.35
    adaptive_audit_budget: bool = True
    audit_max_total_queries: int | None = None
    max_probe_train_samples: int = 4000
    cold_start_soft_rollback_max_err: float = 0.40
    rollback_mode: Literal["round", "cluster_soft"] = "cluster_soft"
    adaptive_cluster_size: bool = True
    high_conf_bypass: bool = True
    adaptive_probe_weight: bool = True
    probe_weight_max: float = 0.60
    audit_min_samples: int = 3
    multilabel_audit_metric: Literal["exact", "jaccard", "f1"] = "jaccard"
    multilabel_rho: float = 0.50
    multilabel_probe_weight_max: float = 0.80
    max_low_yield_rounds: int = 2
    probe_refit_min_growth: float = 0.10
    adaptive_zero_shot_prior: bool = True
    multilabel_cold_start_soft_rollback_max_err: float = 0.60

    def __post_init__(self) -> None:
        if not (0.0 <= self.tau_min <= self.tau_sim <= self.tau_max <= 1.0):
            raise ValueError(
                "Thresholds must satisfy 0.0 <= tau_min <= tau_sim <= tau_max <= 1.0."
            )
        if not (0.0 <= self.rho <= 1.0) or not (0.0 <= self.eps <= 1.0):
            raise ValueError("rho and eps must be in [0.0, 1.0].")
        if self.max_prototypes_per_class < 1 or self.max_rounds < 1 or self.min_cluster_size < 1:
            raise ValueError(
                "max_prototypes_per_class, max_rounds, and min_cluster_size must be >= 1."
            )
        if self.prototype_update_mode not in _VALID_PROTOTYPE_MODES:
            raise ValueError(
                f"Invalid prototype_update_mode '{self.prototype_update_mode}'. "
                f"Expected one of {_VALID_PROTOTYPE_MODES}."
            )
        if not (0.0 < float(self.calibrate_quantile) < 1.0):
            raise ValueError("calibrate_quantile must be in (0.0, 1.0).")
        if int(self.probe_min_samples_per_class) < 1:
            raise ValueError("probe_min_samples_per_class must be >= 1.")
        if self.probe_mode not in _VALID_PROBE_MODES:
            raise ValueError(
                f"Invalid probe_mode '{self.probe_mode}'. "
                f"Expected one of {_VALID_PROBE_MODES}."
            )
        if not (0.0 < float(self.audit_ratio) <= 1.0):
            raise ValueError("audit_ratio must be in (0.0, 1.0].")
        if self.audit_error_mode not in _VALID_AUDIT_ERROR_MODES:
            raise ValueError(
                f"Invalid audit_error_mode '{self.audit_error_mode}'. "
                f"Expected one of {_VALID_AUDIT_ERROR_MODES}."
            )
        if self.scoring_mode not in _VALID_SCORING_MODES:
            raise ValueError(
                f"Invalid scoring_mode '{self.scoring_mode}'. "
                f"Expected one of {_VALID_SCORING_MODES}."
            )
        if not (0.0 <= float(self.centroid_weight) <= 1.0):
            raise ValueError("centroid_weight must be in [0.0, 1.0].")
        if self.cluster_backend not in _VALID_CLUSTER_BACKENDS:
            raise ValueError(
                f"Invalid cluster_backend '{self.cluster_backend}'. "
                f"Expected one of {_VALID_CLUSTER_BACKENDS}."
            )
        if int(self.hdbscan_max_dim) < 1:
            raise ValueError("hdbscan_max_dim must be >= 1.")
        if int(self.hdbscan_max_samples) < 2:
            raise ValueError("hdbscan_max_samples must be >= 2.")
        if self.ensemble_mode not in _VALID_ENSEMBLE_MODES:
            raise ValueError(
                f"Invalid ensemble_mode '{self.ensemble_mode}'. "
                f"Expected one of {_VALID_ENSEMBLE_MODES}."
            )
        if float(self.ensemble_temperature) <= 0.0:
            raise ValueError("ensemble_temperature must be > 0.0.")
        if self.ensemble_weights is not None:
            weights = [float(w) for w in self.ensemble_weights]
            if not weights or any(w <= 0.0 for w in weights):
                raise ValueError("ensemble_weights must be a non-empty list of positive floats.")
            self.ensemble_weights = weights
        if not (0.0 <= float(self.ensemble_agreement_threshold) <= 1.0):
            raise ValueError("ensemble_agreement_threshold must be in [0.0, 1.0].")
        if self.rollback_mode not in _VALID_ROLLBACK_MODES:
            raise ValueError(
                f"Invalid rollback_mode '{self.rollback_mode}'. "
                f"Expected one of {_VALID_ROLLBACK_MODES}."
            )
        if not (0.0 <= float(self.probe_weight) <= float(self.probe_weight_max) <= 1.0):
            raise ValueError("probe_weight and probe_weight_max must satisfy 0.0 <= probe_weight <= probe_weight_max <= 1.0.")
        if int(self.audit_min_samples) < 0:
            raise ValueError("audit_min_samples must be >= 0.")
        if not (0.0 <= float(self.ensemble_weight_floor) <= 1.0):
            raise ValueError("ensemble_weight_floor must be in [0.0, 1.0].")
        if float(self.ensemble_weight_temperature) <= 0.0:
            raise ValueError("ensemble_weight_temperature must be > 0.0.")
        if not (0.0 <= float(self.zero_shot_prior_weight) <= 1.0):
            raise ValueError("zero_shot_prior_weight must be in [0.0, 1.0].")
        if self.audit_max_total_queries is not None and int(self.audit_max_total_queries) < 0:
            raise ValueError("audit_max_total_queries must be >= 0 when provided.")
        if int(self.max_probe_train_samples) < 10:
            raise ValueError("max_probe_train_samples must be >= 10.")
        if not (0.0 <= float(self.cold_start_soft_rollback_max_err) <= 1.0):
            raise ValueError("cold_start_soft_rollback_max_err must be in [0.0, 1.0].")
        if self.multilabel_audit_metric not in _VALID_MULTILABEL_AUDIT_METRICS:
            raise ValueError(
                f"Invalid multilabel_audit_metric '{self.multilabel_audit_metric}'. "
                f"Expected one of {_VALID_MULTILABEL_AUDIT_METRICS}."
            )
        if not (0.0 <= float(self.multilabel_rho) <= 1.0):
            raise ValueError("multilabel_rho must be in [0.0, 1.0].")
        if not (0.0 <= float(self.probe_weight) <= float(self.multilabel_probe_weight_max) <= 1.0):
            raise ValueError(
                "probe_weight and multilabel_probe_weight_max must satisfy "
                "0.0 <= probe_weight <= multilabel_probe_weight_max <= 1.0."
            )
        if int(self.max_low_yield_rounds) < 0:
            raise ValueError("max_low_yield_rounds must be >= 0.")
        if not (0.0 <= float(self.probe_refit_min_growth) <= 1.0):
            raise ValueError("probe_refit_min_growth must be in [0.0, 1.0].")
        if not (0.0 <= float(self.multilabel_cold_start_soft_rollback_max_err) <= 1.0):
            raise ValueError("multilabel_cold_start_soft_rollback_max_err must be in [0.0, 1.0].")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BloomConfig":
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "BloomConfig":
        raw = load_yaml_config(path)
        return cls.from_dict(raw)
