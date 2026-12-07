"""Public exports for Sproutly.Engine."""

from __future__ import annotations

from Sproutly.Engine.adapt_guard import AdaptGuard, GuardMetrics
from Sproutly.Engine.adapt_trainer import LoRAAdaptTrainer
from Sproutly.Engine.bloom_loop import (
    BloomClusterer,
    BloomEngine,
    ClusterFilterResult,
    PrototypeBank,
    SecondaryLinearProbe,
)
from Sproutly.Engine.evaluator import compute_cost_curve_auc, evaluate_predictions
from Sproutly.Engine.oracle import BaseAuditor, InteractiveCallbackAuditor, OracleAuditor

__all__ = [
    "AdaptGuard",
    "BaseAuditor",
    "BloomClusterer",
    "BloomEngine",
    "ClusterFilterResult",
    "GuardMetrics",
    "InteractiveCallbackAuditor",
    "LoRAAdaptTrainer",
    "OracleAuditor",
    "PrototypeBank",
    "SecondaryLinearProbe",
    "compute_cost_curve_auc",
    "evaluate_predictions",
]
