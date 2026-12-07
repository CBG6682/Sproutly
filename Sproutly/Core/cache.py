"""Dataset/adapter fingerprinting, embedding cache, and vector similarity index."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import struct
from array import array
from pathlib import Path
from typing import Any, Literal, Sequence

from Sproutly.Core.schemas import AdaptConfig, AdapterFingerprint, SampleRecord

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional in bare CPU environments
    np = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - optional in bare CPU environments
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

try:
    import faiss  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional extra
    faiss = None  # type: ignore[assignment]


_NPY_MAGIC = b"\x93NUMPY"


def _sanitize_key(key: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", key).strip("_")
    if not cleaned:
        raise ValueError("Cache key must contain at least one alphanumeric character.")
    return cleaned


def _to_2d_float32_list(data: Any) -> list[list[float]]:
    """Convert Tensor, ndarray, or nested sequence into a validated 2D float list."""
    if torch is not None and isinstance(data, torch.Tensor):
        tensor = data.detach().cpu().to(dtype=torch.float32)
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim != 2:
            raise ValueError(f"Expected 2D embeddings tensor, got shape {tuple(tensor.shape)}.")
        return tensor.tolist()

    if np is not None and isinstance(data, np.ndarray):
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D embeddings array, got shape {arr.shape}.")
        return arr.tolist()

    if isinstance(data, (list, tuple)):
        if len(data) == 0:
            return []
        if isinstance(data[0], (int, float)):
            return [[float(v) for v in data]]
        rows: list[list[float]] = []
        width: int | None = None
        for row in data:
            if not isinstance(row, (list, tuple)):
                raise TypeError("Expected 2D sequence of floats.")
            float_row = [float(v) for v in row]
            if width is None:
                width = len(float_row)
            elif len(float_row) != width:
                raise ValueError("All rows in 2D embeddings must have identical dimension.")
            rows.append(float_row)
        return rows

    raise TypeError(f"Unsupported embeddings type: {type(data).__name__}.")


def _save_npy_float32(path: Path, data: Any) -> tuple[int, int]:
    """Save 2D float32 matrix in standard NumPy .npy format (v1.0)."""
    if np is not None:
        if torch is not None and isinstance(data, torch.Tensor):
            arr = data.detach().cpu().to(dtype=torch.float32).numpy()
        else:
            arr = np.asarray(data, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D embeddings array, got shape {arr.shape}.")
        np.save(path, arr, allow_pickle=False)
        return int(arr.shape[0]), int(arr.shape[1])

    rows = _to_2d_float32_list(data)
    n_rows = len(rows)
    n_cols = len(rows[0]) if n_rows > 0 else 0
    header_dict = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({n_rows}, {n_cols}), }}"
    header_bytes = header_dict.encode("latin1") + b"\n"
    pad_len = (16 - ((10 + len(header_bytes)) % 16)) % 16
    header_bytes = header_bytes[:-1] + (b" " * pad_len) + b"\n"

    buf = array("f")
    for row in rows:
        buf.extend(row)

    with path.open("wb") as f:
        f.write(_NPY_MAGIC)
        f.write(struct.pack("<BBH", 1, 0, len(header_bytes)))
        f.write(header_bytes)
        if buf.itemsize == 4:
            f.write(buf.tobytes())
        else:  # pragma: no cover - defensive on exotic architectures
            f.write(struct.pack(f"<{len(buf)}f", *buf))
    return n_rows, n_cols


def _load_npy_float32(path: Path) -> Any:
    """Load 2D float32 matrix from a standard .npy file."""
    if np is not None:
        return np.load(path, allow_pickle=False).astype(np.float32, copy=False)

    with path.open("rb") as f:
        magic = f.read(6)
        if magic != _NPY_MAGIC:
            raise ValueError(f"Invalid .npy file header in {path}.")
        major, minor = struct.unpack("<BB", f.read(2))
        if major == 1:
            (header_len,) = struct.unpack("<H", f.read(2))
        elif major in (2, 3):
            (header_len,) = struct.unpack("<I", f.read(4))
        else:
            raise ValueError(f"Unsupported .npy version {major}.{minor}.")
        header_str = f.read(header_len).decode("latin1").strip()
        header = ast.literal_eval(header_str)
        shape = header["shape"]
        if len(shape) != 2:
            raise ValueError(f"Expected 2D .npy array, got shape {shape}.")
        n_rows, n_cols = int(shape[0]), int(shape[1])
        count = n_rows * n_cols
        raw = f.read(count * 4)
        if len(raw) != count * 4:
            raise ValueError(f"Corrupted .npy payload in {path}.")
        values = struct.unpack(f"<{count}f", raw) if count > 0 else ()
        return [list(values[i * n_cols : (i + 1) * n_cols]) for i in range(n_rows)]


def compute_dataset_hash(samples: Sequence[SampleRecord]) -> str:
    """Compute a deterministic SHA256 digest representing a dataset's samples."""
    canonical_rows = [
        [s.id, s.uri_or_text, s.modality, s.split]
        for s in sorted(samples, key=lambda item: item.id)
    ]
    payload = json.dumps(canonical_rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_adapter_fingerprint(
    dataset_hash: str,
    backbone_name: str,
    adapt_cfg: AdaptConfig,
    version: str = "0.1.0",
) -> AdapterFingerprint:
    """Compute a deterministic AdapterFingerprint from dataset, backbone, and AdaptConfig."""
    cfg_json = json.dumps(adapt_cfg.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    adapt_config_hash = hashlib.sha256(cfg_json).hexdigest()

    fp_payload = json.dumps(
        {
            "dataset_hash": dataset_hash,
            "backbone_name": backbone_name,
            "adapt_config_hash": adapt_config_hash,
            "version": version,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    fingerprint_id = hashlib.sha256(fp_payload).hexdigest()[:24]

    return AdapterFingerprint(
        fingerprint_id=fingerprint_id,
        dataset_hash=dataset_hash,
        backbone_name=backbone_name,
        adapt_config_hash=adapt_config_hash,
        version=version,
        metadata={
            "vision_objective": adapt_cfg.vision.objective,
            "nlp_objective": adapt_cfg.nlp.objective,
            "lora_rank": adapt_cfg.lora.rank,
        },
    )


class EmbeddingCache:
    """Disk-backed embedding cache storing FP32 .npy arrays alongside .meta.json manifests."""

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        if cache_dir is None:
            env_dir = os.environ.get("SPROUTLY_CACHE_DIR", "").strip()
            base_dir = Path(env_dir) if env_dir else (Path.home() / ".cache" / "sproutly")
        else:
            base_dir = Path(cache_dir)
        self.cache_dir = base_dir
        self.embeddings_dir = self.cache_dir / "embeddings"

    def _entry_paths(self, key: str) -> tuple[Path, Path]:
        safe_key = _sanitize_key(key)
        return (
            self.embeddings_dir / f"{safe_key}.npy",
            self.embeddings_dir / f"{safe_key}.meta.json",
        )

    def has(self, key: str) -> bool:
        """Return True if both embedding array and metadata manifest exist for key."""
        npy_path, meta_path = self._entry_paths(key)
        return npy_path.is_file() and meta_path.is_file()

    def save(
        self,
        key: str,
        embeddings: Any,
        sample_ids: Sequence[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Save FP32 embeddings and metadata manifest atomically under key."""
        self.embeddings_dir.mkdir(parents=True, exist_ok=True)
        npy_path, meta_path = self._entry_paths(key)

        n_rows, n_cols = _save_npy_float32(npy_path, embeddings)
        if sample_ids is not None and len(sample_ids) != n_rows:
            raise ValueError(
                f"Length of sample_ids ({len(sample_ids)}) does not match embeddings rows ({n_rows})."
            )

        manifest = {
            "key": key,
            "shape": [n_rows, n_cols],
            "dtype": "float32",
            "sample_ids": list(sample_ids) if sample_ids is not None else [],
            "metadata": dict(metadata) if metadata is not None else {},
        }
        meta_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        return npy_path

    def load(self, key: str, as_torch: bool = False) -> tuple[Any, dict[str, Any]]:
        """Load cached FP32 embeddings and metadata manifest for key."""
        npy_path, meta_path = self._entry_paths(key)
        if not npy_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(
                f"EmbeddingCache miss for key '{key}' under '{self.embeddings_dir}'."
            )

        matrix = _load_npy_float32(npy_path)
        manifest = json.loads(meta_path.read_text(encoding="utf-8"))

        if as_torch:
            if torch is None:
                raise ImportError("PyTorch is required when as_torch=True.")
            if np is not None and isinstance(matrix, np.ndarray):
                return torch.from_numpy(matrix).to(dtype=torch.float32), manifest
            return torch.tensor(matrix, dtype=torch.float32), manifest

        return matrix, manifest


def _l2_normalize_rows_py(rows: list[list[float]], eps: float = 1e-8) -> list[list[float]]:
    out: list[list[float]] = []
    for row in rows:
        norm = math.sqrt(sum(v * v for v in row))
        if norm <= eps:
            out.append([0.0 for _ in row])
        else:
            inv = 1.0 / norm
            out.append([v * inv for v in row])
    return out


class VectorIndex:
    """Cosine similarity index preferring FAISS IndexFlatIP with exact PyTorch FP32 fallback."""

    def __init__(
        self,
        dim: int | None = None,
        metric: Literal["cosine"] = "cosine",
        use_faiss: bool = True,
    ) -> None:
        if metric != "cosine":
            raise ValueError(f"Unsupported metric '{metric}'. Only 'cosine' is supported.")
        if dim is not None and dim < 1:
            raise ValueError("VectorIndex dim must be >= 1.")

        self.dim = dim
        self.metric = metric
        self._use_faiss = bool(use_faiss and faiss is not None and np is not None)
        self._faiss_index: Any = None
        self._torch_vectors: Any = None
        self._np_vectors: Any = None
        self._py_vectors: list[list[float]] = []
        self._ids: list[str] = []

        if self._use_faiss:
            self._backend = "faiss"
        elif torch is not None:
            self._backend = "torch"
        elif np is not None:
            self._backend = "numpy"
        else:
            self._backend = "python"

    @property
    def backend(self) -> str:
        """Active vector search backend ('faiss', 'torch', 'numpy', or 'python')."""
        return self._backend

    @property
    def ntotal(self) -> int:
        """Total number of indexed vectors."""
        return len(self._ids)

    def __len__(self) -> int:
        return self.ntotal

    def reset(self) -> None:
        """Clear all indexed vectors and IDs."""
        self._faiss_index = None
        self._torch_vectors = None
        self._np_vectors = None
        self._py_vectors = []
        self._ids = []

    def add(self, embeddings: Any, ids: Sequence[str] | None = None) -> None:
        """Add L2-normalized FP32 vectors [N, D] to the index."""
        start_idx = self.ntotal
        if self._backend == "faiss":
            arr = self._as_np_fp32(embeddings)
            n, d = arr.shape
            if n == 0:
                return
            self._validate_and_set_dim(d)
            normed = self._l2_norm_np(arr)
            if self._faiss_index is None:
                self._faiss_index = faiss.IndexFlatIP(d)
            self._faiss_index.add(normed)
        elif self._backend == "torch":
            tensor = self._as_torch_fp32(embeddings)
            n, d = tensor.shape
            if n == 0:
                return
            self._validate_and_set_dim(d)
            normed = F.normalize(tensor, p=2, dim=-1, eps=1e-8)
            self._torch_vectors = (
                normed if self._torch_vectors is None else torch.cat([self._torch_vectors, normed], dim=0)
            )
        elif self._backend == "numpy":
            arr = self._as_np_fp32(embeddings)
            n, d = arr.shape
            if n == 0:
                return
            self._validate_and_set_dim(d)
            normed = self._l2_norm_np(arr)
            self._np_vectors = (
                normed if self._np_vectors is None else np.concatenate([self._np_vectors, normed], axis=0)
            )
        else:
            rows = _to_2d_float32_list(embeddings)
            n = len(rows)
            if n == 0:
                return
            d = len(rows[0])
            self._validate_and_set_dim(d)
            self._py_vectors.extend(_l2_normalize_rows_py(rows))

        if ids is not None:
            if len(ids) != n:
                raise ValueError(f"Expected {n} ids, got {len(ids)}.")
            self._ids.extend(str(item) for item in ids)
        else:
            self._ids.extend(str(start_idx + i) for i in range(n))

    def search(self, queries: Any, k: int = 5) -> tuple[Any, Any]:
        """Search top-k nearest vectors by FP32 cosine similarity, clamping k <= ntotal."""
        want_torch = torch is not None and isinstance(queries, torch.Tensor)

        if self._backend == "torch" or want_torch:
            q_tensor = self._as_torch_fp32(queries)
            q_count, d = q_tensor.shape
            if self.ntotal == 0 or k <= 0:
                return self._empty_result(q_count, want_torch)
            self._validate_dim(d)
            k_eff = min(int(k), self.ntotal)

            if self._backend == "faiss":
                q_np = self._l2_norm_np(q_tensor.numpy())
                scores_np, idx_np = self._faiss_index.search(q_np, k_eff)
                return self._format_result(scores_np, idx_np, want_torch)

            q_norm = F.normalize(q_tensor, p=2, dim=-1, eps=1e-8)
            db = (
                self._torch_vectors
                if self._torch_vectors is not None
                else torch.tensor(self._py_vectors, dtype=torch.float32)
            )
            sims = q_norm @ db.to(device=q_norm.device, dtype=torch.float32).T
            top_scores, top_idx = torch.topk(sims, k=k_eff, dim=-1, largest=True, sorted=True)
            return self._format_result(top_scores, top_idx, want_torch)

        if self._backend == "faiss":
            q_np = self._as_np_fp32(queries)
            q_count, d = q_np.shape
            if self.ntotal == 0 or k <= 0:
                return self._empty_result(q_count, False)
            self._validate_dim(d)
            k_eff = min(int(k), self.ntotal)
            scores_np, idx_np = self._faiss_index.search(self._l2_norm_np(q_np), k_eff)
            return self._format_result(scores_np, idx_np, False)

        if self._backend == "numpy":
            q_np = self._as_np_fp32(queries)
            q_count, d = q_np.shape
            if self.ntotal == 0 or k <= 0:
                return self._empty_result(q_count, False)
            self._validate_dim(d)
            k_eff = min(int(k), self.ntotal)
            sims = self._l2_norm_np(q_np) @ self._np_vectors.T
            order = np.argsort(-sims, axis=-1, kind="stable")[:, :k_eff]
            top_scores = np.take_along_axis(sims, order, axis=-1).astype(np.float32)
            return top_scores, order.astype(np.int64)

        q_rows = _to_2d_float32_list(queries)
        q_count = len(q_rows)
        if self.ntotal == 0 or k <= 0 or q_count == 0:
            return self._empty_result(q_count, False)
        self._validate_dim(len(q_rows[0]))
        k_eff = min(int(k), self.ntotal)
        q_norm = _l2_normalize_rows_py(q_rows)

        all_scores: list[list[float]] = []
        all_indices: list[list[int]] = []
        for q_vec in q_norm:
            scored = [
                (sum(a * b for a, b in zip(q_vec, db_vec)), idx)
                for idx, db_vec in enumerate(self._py_vectors)
            ]
            scored.sort(key=lambda pair: (-pair[0], pair[1]))
            top_k = scored[:k_eff]
            all_scores.append([float(s) for s, _ in top_k])
            all_indices.append([int(i) for _, i in top_k])
        return all_scores, all_indices

    def search_ids(self, queries: Any, k: int = 5) -> tuple[Any, list[list[str]]]:
        """Search top-k nearest vectors and map returned indices to stored string IDs."""
        scores, indices = self.search(queries, k=k)
        idx_rows = indices.tolist() if hasattr(indices, "tolist") else indices
        mapped = [
            [self._ids[idx] for idx in row if 0 <= int(idx) < len(self._ids)]
            for row in idx_rows
        ]
        return scores, mapped

    def _validate_and_set_dim(self, d: int) -> None:
        if d < 1:
            raise ValueError("Embedding dimension must be >= 1.")
        if self.dim is None:
            self.dim = d
        elif self.dim != d:
            raise ValueError(f"Embedding dimension mismatch: expected {self.dim}, got {d}.")

    def _validate_dim(self, d: int) -> None:
        if self.dim is not None and d != self.dim:
            raise ValueError(f"Query dimension mismatch: expected {self.dim}, got {d}.")

    @staticmethod
    def _as_np_fp32(data: Any) -> Any:
        if torch is not None and isinstance(data, torch.Tensor):
            arr = data.detach().cpu().to(dtype=torch.float32).numpy()
        else:
            arr = np.asarray(data, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D matrix, got shape {arr.shape}.")
        return np.ascontiguousarray(arr, dtype=np.float32)

    @staticmethod
    def _as_torch_fp32(data: Any) -> Any:
        if isinstance(data, torch.Tensor):
            tensor = data.detach().cpu().to(dtype=torch.float32)
        else:
            tensor = torch.as_tensor(data, dtype=torch.float32)
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim != 2:
            raise ValueError(f"Expected 2D tensor, got shape {tuple(tensor.shape)}.")
        return tensor

    @staticmethod
    def _l2_norm_np(arr: Any, eps: float = 1e-8) -> Any:
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        safe_norms = np.where(norms > eps, norms, 1.0)
        normed = np.where(norms > eps, arr / safe_norms, 0.0)
        return np.ascontiguousarray(normed, dtype=np.float32)

    @staticmethod
    def _empty_result(q_count: int, want_torch: bool) -> tuple[Any, Any]:
        if want_torch and torch is not None:
            return torch.empty((q_count, 0), dtype=torch.float32), torch.empty((q_count, 0), dtype=torch.int64)
        if np is not None:
            return np.empty((q_count, 0), dtype=np.float32), np.empty((q_count, 0), dtype=np.int64)
        return [[] for _ in range(q_count)], [[] for _ in range(q_count)]

    @staticmethod
    def _format_result(scores: Any, indices: Any, want_torch: bool) -> tuple[Any, Any]:
        if want_torch and torch is not None:
            s_t = scores if isinstance(scores, torch.Tensor) else torch.as_tensor(scores, dtype=torch.float32)
            i_t = indices if isinstance(indices, torch.Tensor) else torch.as_tensor(indices, dtype=torch.int64)
            return s_t.to(dtype=torch.float32), i_t.to(dtype=torch.int64)
        if np is not None:
            s_np = scores.detach().cpu().numpy() if (torch is not None and isinstance(scores, torch.Tensor)) else np.asarray(scores, dtype=np.float32)
            i_np = indices.detach().cpu().numpy() if (torch is not None and isinstance(indices, torch.Tensor)) else np.asarray(indices, dtype=np.int64)
            return s_np.astype(np.float32, copy=False), i_np.astype(np.int64, copy=False)
        return scores, indices
