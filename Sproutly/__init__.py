"""Sproutly: Local-first seed-to-bloom annotation toolkit for CV and NLP."""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.1.0"

_LAZY_EXPORTS: dict[str, str] = {
    # Sproutly.Core
    "BloomConfig": "Sproutly.Core",
    "EmbeddingCache": "Sproutly.Core",
    "HardwareProfile": "Sproutly.Core",
    "LabelAssignment": "Sproutly.Core",
    "LabelMode": "Sproutly.Core",
    "REGISTRY": "Sproutly.Core",
    "RoundSummary": "Sproutly.Core",
    "SampleRecord": "Sproutly.Core",
    "SessionStore": "Sproutly.Core",
    "TaskType": "Sproutly.Core",
    "VectorIndex": "Sproutly.Core",
    "compute_dataset_hash": "Sproutly.Core",
    "detect_hardware": "Sproutly.Core",
    "register_component": "Sproutly.Core",
    "resolve_amp_dtype": "Sproutly.Core",
    # Sproutly.Engine
    "BaseAuditor": "Sproutly.Engine",
    "BloomClusterer": "Sproutly.Engine",
    "BloomEngine": "Sproutly.Engine",
    "ClusterFilterResult": "Sproutly.Engine",
    "InteractiveCallbackAuditor": "Sproutly.Engine",
    "OracleAuditor": "Sproutly.Engine",
    "PrototypeBank": "Sproutly.Engine",
    "SecondaryLinearProbe": "Sproutly.Engine",
    "compute_cost_curve_auc": "Sproutly.Engine",
    "evaluate_predictions": "Sproutly.Engine",
    # Sproutly.Tasks
    "ImageClassificationTask": "Sproutly.Tasks",
    "TaskPlugin": "Sproutly.Tasks",
    "TextClassificationTask": "Sproutly.Tasks",
    # Sproutly.Utils
    "HFHubManager": "Sproutly.Utils",
    "get_hf_token": "Sproutly.Utils",
    "get_rng_state": "Sproutly.Utils",
    "load_yaml_config": "Sproutly.Utils",
    "redact_secrets": "Sproutly.Utils",
    "seed_everything": "Sproutly.Utils",
    "set_rng_state": "Sproutly.Utils",
}

__all__ = ["__version__", *sorted(_LAZY_EXPORTS.keys())]


def __getattr__(name: str) -> Any:
    """Resolve top-level Sproutly exports lazily via PEP 562."""
    module_path = _LAZY_EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_path)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return sorted list of public attributes including lazy exports."""
    return sorted(set(globals().keys()) | set(__all__))
