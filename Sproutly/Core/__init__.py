"""Core schemas, registry, hardware detection, session persistence, and caching."""

from Sproutly.Core.cache import (
    EmbeddingCache,
    VectorIndex,
    compute_adapter_fingerprint,
    compute_dataset_hash,
)
from Sproutly.Core.hardware import HardwareProfile, detect_hardware, resolve_amp_dtype
from Sproutly.Core.registry import REGISTRY, Registry, register_component
from Sproutly.Core.schemas import (
    AdaptConfig,
    AdapterFingerprint,
    AdaptGuardConfig,
    AdaptTrainingConfig,
    BloomConfig,
    LabelAssignment,
    LabelMode,
    LoRAConfig,
    NLPAdaptConfig,
    RoundSummary,
    SampleRecord,
    TaskType,
    VisionAdaptConfig,
)
from Sproutly.Core.session import SessionStore

__all__ = [
    "AdaptConfig",
    "AdaptGuardConfig",
    "AdaptTrainingConfig",
    "AdapterFingerprint",
    "BloomConfig",
    "EmbeddingCache",
    "HardwareProfile",
    "LabelAssignment",
    "LabelMode",
    "LoRAConfig",
    "NLPAdaptConfig",
    "REGISTRY",
    "Registry",
    "RoundSummary",
    "SampleRecord",
    "SessionStore",
    "TaskType",
    "VectorIndex",
    "VisionAdaptConfig",
    "compute_adapter_fingerprint",
    "compute_dataset_hash",
    "detect_hardware",
    "register_component",
    "resolve_amp_dtype",
]
