from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore[assignment]


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible execution."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    if np is not None:
        np.random.seed(seed)

    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        cudnn = getattr(getattr(torch, "backends", None), "cudnn", None)
        if cudnn is not None and cudnn.is_available():
            cudnn.deterministic = True
            cudnn.benchmark = False


def get_rng_state() -> dict[str, Any]:
    """Capture current RNG states across Python, NumPy, and PyTorch."""
    state: dict[str, Any] = {"python": random.getstate()}

    if np is not None:
        state["numpy"] = np.random.get_state()

    if torch is not None:
        state["torch"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()

    return state


def set_rng_state(state: dict[str, Any]) -> None:
    """Restore RNG states captured by `get_rng_state`."""
    if "python" in state:
        random.setstate(state["python"])

    if np is not None and "numpy" in state:
        np.random.set_state(state["numpy"])

    if torch is not None:
        if "torch" in state:
            torch_state = state["torch"]
            if not isinstance(torch_state, torch.Tensor):
                torch_state = torch.tensor(torch_state, dtype=torch.uint8)
            torch.set_rng_state(torch_state.cpu())
        if "cuda" in state and torch.cuda.is_available():
            cuda_states = [
                s if isinstance(s, torch.Tensor) else torch.tensor(s, dtype=torch.uint8)
                for s in state["cuda"]
            ]
            torch.cuda.set_rng_state_all([s.cpu() for s in cuda_states])


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file into a Python dictionary."""
    if yaml is None:
        raise ImportError("PyYAML is required to load YAML files. Install with `pip install pyyaml`.")

    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML root to be a mapping in {config_path}, got {type(data).__name__}.")
    return data
