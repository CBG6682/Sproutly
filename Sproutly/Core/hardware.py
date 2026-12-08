from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

try:
    import psutil
except ImportError:
    psutil = None  # type: ignore[assignment]

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore[assignment]

if TYPE_CHECKING:
    import torch as torch_typing


_DEFAULT_PRESETS: dict[str, dict[str, Any]] = {
    "tiny": {"batch_size": 8, "num_workers": 0, "amp_dtype": "fp32"},
    "small": {"batch_size": 16, "num_workers": 2, "amp_dtype": "fp16"},
    "base": {"batch_size": 32, "num_workers": 4, "amp_dtype": "fp16"},
    "large": {"batch_size": 64, "num_workers": 4, "amp_dtype": "bf16"},
}

_DEFAULT_THRESHOLDS: dict[str, float] = {
    "small_vram_gb": 4.0,
    "base_vram_gb": 10.0,
    "large_vram_gb": 20.0,
    "small_cpu_ram_gb": 16.0,
    "small_cpu_cores": 8.0,
}


@dataclass
class HardwareProfile:
    """Detected compute capabilities and recommended execution defaults."""

    device: str
    gpu_name: str | None
    vram_gb: float
    ram_gb: float
    cpu_count: int
    recommended_preset: str
    batch_size: int
    num_workers: int
    amp_dtype: str


def _detect_ram_gb() -> float:
    if psutil is not None:
        return round(psutil.virtual_memory().total / (1024**3), 2)

    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    kb = float(line.split()[1])
                    return round(kb / (1024**2), 2)
    except OSError:
        pass

    if hasattr(os, "sysconf"):
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            if page_size > 0 and phys_pages > 0:
                return round((page_size * phys_pages) / (1024**3), 2)
        except (ValueError, OSError):
            pass

    return 0.0


def _select_preset(
    device: str,
    vram_gb: float,
    ram_gb: float,
    cpu_count: int,
    thresholds: dict[str, float],
) -> str:
    if device.startswith("cuda"):
        if vram_gb >= thresholds["large_vram_gb"]:
            return "large"
        if vram_gb >= thresholds["base_vram_gb"]:
            return "base"
        if vram_gb >= thresholds["small_vram_gb"]:
            return "small"
        return "tiny"

    if ram_gb >= thresholds["small_cpu_ram_gb"] and cpu_count >= thresholds["small_cpu_cores"]:
        return "small"
    return "tiny"


def _load_default_presets_cfg() -> dict[str, Any] | None:
    """Load Configs/presets.yaml from cwd or package root when available."""
    if yaml is None:
        return None
    candidates = (
        Path.cwd() / "Configs" / "presets.yaml",
        Path(__file__).resolve().parents[2] / "Configs" / "presets.yaml",
    )
    for path in candidates:
        if path.is_file():
            try:
                with path.open("r", encoding="utf-8") as handle:
                    data = yaml.safe_load(handle)
                if isinstance(data, dict):
                    return data
            except (OSError, yaml.YAMLError):
                return None
    return None


def detect_hardware(presets_cfg: dict[str, Any] | None = None) -> HardwareProfile:
    """Inspect CPU/RAM/GPU resources and recommend a hardware preset."""
    if presets_cfg is None:
        presets_cfg = _load_default_presets_cfg()

    cpu_count = os.cpu_count() or 1
    ram_gb = _detect_ram_gb()

    device = "cpu"
    gpu_name: str | None = None
    vram_gb = 0.0
    bf16_supported = False

    if torch is not None and torch.cuda.is_available():
        device = "cuda"
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        vram_gb = round(props.total_memory / (1024**3), 2)
        bf16_supported = bool(torch.cuda.is_bf16_supported())

    thresholds = dict(_DEFAULT_THRESHOLDS)
    preset_table = dict(_DEFAULT_PRESETS)

    if presets_cfg:
        if isinstance(presets_cfg.get("thresholds"), dict):
            thresholds.update({k: float(v) for k, v in presets_cfg["thresholds"].items()})
        raw_presets = presets_cfg.get("presets", presets_cfg)
        if isinstance(raw_presets, dict):
            for name in ("tiny", "small", "base", "large"):
                if isinstance(raw_presets.get(name), dict):
                    merged = dict(preset_table[name])
                    merged.update(raw_presets[name])
                    preset_table[name] = merged

    recommended_preset = _select_preset(device, vram_gb, ram_gb, cpu_count, thresholds)
    chosen = preset_table.get(recommended_preset, _DEFAULT_PRESETS["tiny"])

    batch_size = int(chosen.get("batch_size", 8))
    num_workers = int(chosen.get("num_workers", 0))
    amp_dtype = str(chosen.get("amp_dtype", "fp32"))

    if device == "cpu":
        amp_dtype = "fp32"
        num_workers = min(num_workers, max(0, cpu_count - 1))
    else:
        num_workers = min(num_workers, max(0, cpu_count))
        if amp_dtype.lower() in ("bf16", "bfloat16") and not bf16_supported:
            amp_dtype = "fp16"

    return HardwareProfile(
        device=device,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        ram_gb=ram_gb,
        cpu_count=cpu_count,
        recommended_preset=recommended_preset,
        batch_size=batch_size,
        num_workers=num_workers,
        amp_dtype=amp_dtype,
    )


def resolve_amp_dtype(amp_dtype: str, device: str) -> "torch_typing.dtype | None":
    """Map an AMP dtype string and target device to a PyTorch dtype or None for FP32."""
    if not device.lower().startswith("cuda"):
        return None

    if torch is None:
        raise ImportError("PyTorch is required to resolve CUDA AMP dtypes.")

    normalized = amp_dtype.strip().lower()
    if normalized in ("fp32", "float32", "none", ""):
        return None
    if normalized in ("bf16", "bfloat16"):
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        warnings.warn(
            "CUDA BF16 is not supported on this device; falling back to fp16.",
            UserWarning,
            stacklevel=2,
        )
        return torch.float16
    if normalized in ("fp16", "float16"):
        return torch.float16
    if normalized == "auto":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16

    raise ValueError(f"Unsupported amp_dtype '{amp_dtype}'. Expected 'fp32', 'fp16', 'bf16', or 'auto'.")
