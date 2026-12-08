"""Core data schemas, enums, and configuration dataclasses for Sproutly."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Mapping

from Sproutly.Core.hardware import HardwareProfile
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


@dataclass
class VisionAdaptConfig:
    """Vision self-supervised LoRA adaptation settings."""

    objective: Literal["simmim", "mae"] = "simmim"
    patch_size: int = 16
    mask_ratio_start: float = 0.40
    mask_ratio_end: float = 0.75
    mae_decoder_dim: int = 192
    mae_decoder_depth: int = 2
    mae_decoder_heads: int = 3


@dataclass
class NLPAdaptConfig:
    """NLP self-supervised LoRA adaptation settings."""

    objective: Literal["mlm", "simcse", "tsdae"] = "mlm"
    mlm_probability: float = 0.15
    simcse_temperature: float = 0.05
    simcse_dropout_prob: float = 0.20
    tsdae_delete_prob: float = 0.30

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.simcse_dropout_prob) < 1.0):
            raise ValueError("simcse_dropout_prob must be in [0.0, 1.0).")


@dataclass
class LoRAConfig:
    """PEFT LoRA adapter hyperparameters."""

    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: list[str] | None = None


@dataclass
class AdaptTrainingConfig:
    """Optimization and mixed-precision training parameters for LoRA adaptation."""

    epochs: int = 3
    batch_size: int = 16
    lr: float = 1e-4
    backbone_lr_scale: float = 1.0
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    amp_dtype: str = "auto"
    seed: int = 42

    def __post_init__(self) -> None:
        if float(self.backbone_lr_scale) <= 0.0:
            raise ValueError("backbone_lr_scale must be > 0.0.")


@dataclass
class AdaptGuardConfig:
    """Two-tier quality guard thresholds against representation collapse."""

    max_silhouette_samples: int = 2048
    knn_k: int = 10
    min_knn_stability: float = 0.45
    max_silhouette_drop: float = 0.05
    min_effective_rank_ratio: float = 0.50
    max_loso_drop: float = 0.05


@dataclass
class AdaptConfig:
    """Full LoRA domain adaptation configuration."""

    enabled: bool = True
    vision: VisionAdaptConfig = field(default_factory=VisionAdaptConfig)
    nlp: NLPAdaptConfig = field(default_factory=NLPAdaptConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    training: AdaptTrainingConfig = field(default_factory=AdaptTrainingConfig)
    guard: AdaptGuardConfig = field(default_factory=AdaptGuardConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AdaptConfig":
        def _coerce(sub_cls: type[Any], value: Any) -> Any:
            if value is None:
                return sub_cls()
            if isinstance(value, sub_cls):
                return value
            if isinstance(value, Mapping):
                valid = set(sub_cls.__dataclass_fields__)
                return sub_cls(**{k: v for k, v in value.items() if k in valid})
            raise TypeError(f"Expected mapping or {sub_cls.__name__}, got {type(value).__name__}.")

        return cls(
            enabled=bool(data.get("enabled", True)),
            vision=_coerce(VisionAdaptConfig, data.get("vision")),
            nlp=_coerce(NLPAdaptConfig, data.get("nlp")),
            lora=_coerce(LoRAConfig, data.get("lora")),
            training=_coerce(AdaptTrainingConfig, data.get("training")),
            guard=_coerce(AdaptGuardConfig, data.get("guard")),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AdaptConfig":
        raw = load_yaml_config(path)
        return cls.from_dict(raw)

    def resolve_with_hardware(self, profile: HardwareProfile) -> "AdaptConfig":
        """Return a copy tuned to the detected HardwareProfile."""
        resolved_amp = (
            profile.amp_dtype if self.training.amp_dtype == "auto" else self.training.amp_dtype
        )
        resolved_bs = min(self.training.batch_size, profile.batch_size)
        return replace(
            self,
            training=replace(
                self.training,
                batch_size=max(1, resolved_bs),
                amp_dtype=resolved_amp,
            ),
        )


@dataclass
class AdapterFingerprint:
    """Deterministic cache and hub identity for an adapted LoRA module."""

    fingerprint_id: str
    dataset_hash: str
    backbone_name: str
    adapt_config_hash: str
    version: str = "0.1.0"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.fingerprint_id or not self.dataset_hash or not self.backbone_name:
            raise ValueError("AdapterFingerprint requires non-empty fingerprint_id, dataset_hash, and backbone_name.")
        self.metadata = dict(self.metadata)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AdapterFingerprint":
        return cls(
            fingerprint_id=str(data["fingerprint_id"]),
            dataset_hash=str(data["dataset_hash"]),
            backbone_name=str(data["backbone_name"]),
            adapt_config_hash=str(data["adapt_config_hash"]),
            version=str(data.get("version", "0.1.0")),
            metadata=dict(data.get("metadata", {})),
        )
