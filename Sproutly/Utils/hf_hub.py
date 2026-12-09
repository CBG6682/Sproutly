"""Hugging Face Hub management for filtered datasets and run artifacts."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

from Sproutly.Utils.secrets import get_hf_token, redact_secrets

LOGGER = logging.getLogger(__name__)

_SAFE_UPLOAD_IGNORE_PATTERNS: tuple[str, ...] = (
    "*.db",
    "*.db-wal",
    "*.db-shm",
    "*.sqlite*",
    "*.tmp",
    "*secret*",
    ".env*",
    "__pycache__/*",
)


def _normalize_repo_subpath(path_in_repo: str) -> str:
    """Validate and normalize a repository subpath, rejecting traversal attempts."""
    raw = path_in_repo.strip() if isinstance(path_in_repo, str) else ""
    if raw.startswith("/") or "\\" in raw or "\x00" in raw:
        raise ValueError(
            f"Invalid path_in_repo '{path_in_repo}': absolute paths, backslashes, and null bytes are not allowed."
        )
    clean_path = raw.strip("/") or "."
    if any(part == ".." for part in clean_path.split("/")):
        raise ValueError(
            f"Invalid path_in_repo '{path_in_repo}': path traversal ('..') is not allowed."
        )
    return clean_path


def _normalize_dataset_identifier(value: str, *, default: str, field_name: str) -> str:
    """Validate and normalize a Hugging Face dataset subset or split identifier."""
    clean = value.strip() if isinstance(value, str) else ""
    clean = clean or default
    if "/" in clean or "\\" in clean or ".." in clean or "\x00" in clean:
        raise ValueError(
            f"Invalid {field_name} '{value}': path separators and traversal segments are not allowed."
        )
    return clean


def _build_remote_url(repo_id: str, repo_type: str, clean_path: str) -> str:
    """Construct a Hugging Face Hub web URL for a pushed directory."""
    prefix = ""
    if repo_type == "dataset":
        prefix = "datasets/"
    elif repo_type == "space":
        prefix = "spaces/"
    base = f"https://huggingface.co/{prefix}{repo_id}/tree/main"
    return base if clean_path == "." else f"{base}/{clean_path}"


def _resolve_cache_dir(cache_dir: str | Path | None) -> Path:
    """Resolve Sproutly cache root honoring SPROUTLY_CACHE_DIR."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    env_dir = os.environ.get("SPROUTLY_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".cache" / "sproutly"


class HFHubManager:
    """Manage filtered dataset and artifact uploads/downloads with Hugging Face Hub."""

    def __init__(
        self,
        repo_id: str | None = None,
        token: str | None = None,
        cache_dir: str | Path | None = None,
        offline: bool = False,
        secret_name: str = "HF_TOKEN",
        repo_type: str = "dataset",
    ) -> None:
        self.repo_id = repo_id.strip() if isinstance(repo_id, str) and repo_id.strip() else None
        self.offline = offline
        self.secret_name = secret_name.strip() if isinstance(secret_name, str) and secret_name.strip() else "HF_TOKEN"
        self.repo_type = repo_type.strip() if isinstance(repo_type, str) and repo_type.strip() else "dataset"
        self._token = (
            None
            if offline
            else get_hf_token(explicit_token=token, interactive=False, secret_name=self.secret_name)
        )
        self.cache_dir = _resolve_cache_dir(cache_dir)

    def _redact(self, text: str) -> str:
        secrets = (self._token,) if self._token else ()
        return redact_secrets(text, extra_secrets=secrets, secret_names=(self.secret_name, "HF_TOKEN"))

    def _resolve_repo_type(self, repo_type: str | None) -> str:
        if isinstance(repo_type, str) and repo_type.strip():
            return repo_type.strip()
        return self.repo_type

    def upload_artifacts(
        self,
        source_dir: str | Path,
        *,
        path_in_repo: str = ".",
        commit_message: str | None = None,
        private: bool = False,
        allow_patterns: Sequence[str] | None = None,
        ignore_patterns: Sequence[str] | None = None,
        strict: bool = False,
        repo_type: str | None = None,
    ) -> dict[str, Any]:
        """Upload generated weights and artifact files from source_dir to Hugging Face Hub."""
        src = Path(source_dir)
        if not src.is_dir():
            raise FileNotFoundError(f"Artifact directory does not exist: {src}")

        clean_path = _normalize_repo_subpath(path_in_repo)
        effective_repo_type = self._resolve_repo_type(repo_type)

        if self.offline or not self.repo_id:
            reason = "Offline mode or no repo_id configured; remote upload skipped."
            if strict:
                raise RuntimeError(reason)
            return {
                "pushed_remote": False,
                "repo_id": self.repo_id,
                "path_in_repo": clean_path,
                "source_dir": src,
                "remote_url": None,
                "reason": reason,
            }

        if not self._token:
            reason = f"Missing HF token (secret '{self.secret_name}'); remote upload skipped."
            if strict:
                raise RuntimeError(reason)
            return {
                "pushed_remote": False,
                "repo_id": self.repo_id,
                "path_in_repo": clean_path,
                "source_dir": src,
                "remote_url": None,
                "reason": reason,
            }

        merged_ignore = list(_SAFE_UPLOAD_IGNORE_PATTERNS)
        if ignore_patterns:
            for pat in ignore_patterns:
                if pat not in merged_ignore:
                    merged_ignore.append(pat)

        try:
            from huggingface_hub import HfApi  # type: ignore[import-untyped]

            api = HfApi(token=self._token)
            api.create_repo(
                repo_id=self.repo_id,
                repo_type=effective_repo_type,
                exist_ok=True,
                private=private,
                token=self._token,
            )
            upload_kwargs: dict[str, Any] = {
                "folder_path": str(src),
                "path_in_repo": clean_path,
                "repo_id": self.repo_id,
                "repo_type": effective_repo_type,
                "token": self._token,
                "commit_message": commit_message or f"Upload Sproutly artifacts ({src.name})",
                "ignore_patterns": merged_ignore,
            }
            if allow_patterns is not None:
                upload_kwargs["allow_patterns"] = list(allow_patterns)

            api.upload_folder(**upload_kwargs)
            return {
                "pushed_remote": True,
                "repo_id": self.repo_id,
                "path_in_repo": clean_path,
                "source_dir": src,
                "remote_url": _build_remote_url(self.repo_id, effective_repo_type, clean_path),
                "reason": None,
            }
        except Exception as exc:
            reason = self._redact(f"Artifact upload failed: {exc}")
            LOGGER.warning(reason)
            if strict:
                raise RuntimeError(reason) from exc
            return {
                "pushed_remote": False,
                "repo_id": self.repo_id,
                "path_in_repo": clean_path,
                "source_dir": src,
                "remote_url": None,
                "reason": reason,
            }

    def has_remote_path(
        self,
        path_in_repo: str,
        *,
        required_files: Sequence[str] = (),
        repo_type: str | None = None,
    ) -> bool:
        """Return True if a remote repository subpath (and optional required files) exists."""
        clean_path = _normalize_repo_subpath(path_in_repo)
        clean_required = [_normalize_repo_subpath(req) for req in required_files]
        effective_repo_type = self._resolve_repo_type(repo_type)

        if self.offline or not self.repo_id:
            return False

        try:
            from huggingface_hub import HfApi  # type: ignore[import-untyped]

            api = HfApi(token=self._token)
            files = api.list_repo_files(
                repo_id=self.repo_id,
                repo_type=effective_repo_type,
                token=self._token,
            )
            files_set = {str(f).lstrip("/") for f in files}
            if clean_required:
                targets = [
                    req if clean_path == "." else (clean_path if req == "." else f"{clean_path}/{req}")
                    for req in clean_required
                ]
                return all(target in files_set for target in targets)

            if clean_path == ".":
                return len(files_set) > 0
            prefix = f"{clean_path}/"
            return any(f.startswith(prefix) or f == clean_path for f in files_set)
        except Exception as exc:
            LOGGER.warning(
                "Remote path lookup failed for '%s': %s",
                clean_path,
                self._redact(str(exc)),
            )
            return False

    def download_artifacts(
        self,
        path_in_repo: str,
        target_dir: str | Path,
        *,
        required_files: Sequence[str] = (),
        allow_patterns: Sequence[str] | None = None,
        missing_ok: bool = False,
        repo_type: str | None = None,
    ) -> Path | None:
        """Download artifacts from a remote subpath into target_dir via a cleaned temp stage."""
        clean_path = _normalize_repo_subpath(path_in_repo)
        clean_required = [_normalize_repo_subpath(req) for req in required_files]
        effective_repo_type = self._resolve_repo_type(repo_type)

        if self.offline or not self.repo_id:
            if missing_ok:
                return None
            raise FileNotFoundError(
                f"Cannot download '{clean_path}': Hub is offline or repo_id is not configured."
            )

        safe_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", clean_path).strip("._") or "root"
        tmp_dir = self.cache_dir / "hub_tmp" / f"{safe_slug}_{uuid4().hex[:8]}"

        if allow_patterns is not None:
            if clean_path == ".":
                patterns = [str(p) for p in allow_patterns]
            else:
                prefix = f"{clean_path}/"
                patterns = [
                    str(p) if str(p).startswith(prefix) else f"{prefix}{str(p).lstrip('/')}"
                    for p in allow_patterns
                ]
        else:
            patterns = ["*"] if clean_path == "." else [f"{clean_path}/*"]

        try:
            from huggingface_hub import snapshot_download  # type: ignore[import-untyped]

            downloaded_root = Path(
                snapshot_download(
                    repo_id=self.repo_id,
                    repo_type=effective_repo_type,
                    token=self._token,
                    allow_patterns=patterns,
                    local_dir=str(tmp_dir),
                )
            )
            remote_sub = downloaded_root if clean_path == "." else (downloaded_root / clean_path)
            if not remote_sub.is_dir() or not any(remote_sub.iterdir()):
                if missing_ok:
                    return None
                raise FileNotFoundError(
                    f"Remote path '{clean_path}' not found in HuggingFace repo '{self.repo_id}'."
                )

            missing_req = [req for req in clean_required if not (remote_sub / req).is_file()]
            if missing_req:
                if missing_ok:
                    return None
                raise FileNotFoundError(
                    f"Remote path '{clean_path}' in '{self.repo_id}' is missing required files: {missing_req}."
                )

            out_dir = Path(target_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            shutil.copytree(remote_sub, out_dir, dirs_exist_ok=True)
            return out_dir
        except FileNotFoundError:
            raise
        except Exception as exc:
            msg = self._redact(f"Failed to download artifacts from '{clean_path}': {exc}")
            if missing_ok:
                LOGGER.warning(msg)
                return None
            raise FileNotFoundError(msg) from exc
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            hub_tmp_root = self.cache_dir / "hub_tmp"
            if hub_tmp_root.is_dir() and not any(hub_tmp_root.iterdir()):
                hub_tmp_root.rmdir()

    def has_filtered_dataset(
        self,
        subset: str = "default",
        split: str = "train",
    ) -> bool:
        """Check whether a filtered dataset subset and split exist on the HF Dataset repo."""
        clean_subset = _normalize_dataset_identifier(subset, default="default", field_name="subset")
        clean_split = _normalize_dataset_identifier(split, default="train", field_name="split")

        if self.offline or not self.repo_id:
            return False

        # Prefer checking Hub file listing first to match pushed Parquet shards without extra metadata fetches.
        try:
            from huggingface_hub import HfApi  # type: ignore[import-untyped]

            api = HfApi(token=self._token)
            files = list(
                api.list_repo_files(
                    repo_id=self.repo_id,
                    repo_type="dataset",
                    token=self._token,
                )
            )
            if files:
                prefixes = [
                    f"{clean_subset}/{clean_split}-",
                    f"{clean_subset}/{clean_split}.",
                    f"{clean_subset}/{clean_split}/",
                ]
                if clean_subset == "default":
                    prefixes.extend([
                        f"data/{clean_split}-",
                        f"data/{clean_split}.",
                        f"data/{clean_split}/",
                    ])
                return any(
                    str(f).endswith(".parquet") and any(str(f).startswith(p) for p in prefixes)
                    for f in files
                )
        except Exception as exc:
            LOGGER.debug(
                "Dataset file listing check failed for '%s/%s': %s",
                clean_subset,
                clean_split,
                self._redact(str(exc)),
            )

        try:
            import datasets as hf_datasets  # type: ignore[import-untyped]

            get_configs = getattr(hf_datasets, "get_dataset_config_names", None)
            if callable(get_configs):
                configs = list(get_configs(self.repo_id, token=self._token))
                if clean_subset not in configs:
                    return False
                get_splits = getattr(hf_datasets, "get_dataset_split_names", None)
                if callable(get_splits):
                    try:
                        splits = list(
                            get_splits(
                                self.repo_id,
                                config_name=clean_subset,
                                token=self._token,
                            )
                        )
                        if splits and clean_split not in splits:
                            return False
                    except Exception:
                        pass
                return True
        except Exception as exc:
            LOGGER.warning(
                "Filtered dataset lookup failed for '%s/%s': %s",
                clean_subset,
                clean_split,
                self._redact(str(exc)),
            )
        return False

    def push_filtered_dataset(
        self,
        filtered_dir_or_jsonl: str | Path,
        *,
        subset: str = "default",
        split: str = "train",
        commit_message: str | None = None,
        private: bool = False,
        strict: bool = False,
    ) -> dict[str, Any]:
        """Load filtered JSONL records and push them as a Hugging Face Dataset split."""
        clean_subset = _normalize_dataset_identifier(subset, default="default", field_name="subset")
        clean_split = _normalize_dataset_identifier(split, default="train", field_name="split")

        src = Path(filtered_dir_or_jsonl)
        jsonl_path = src / "filtered_dataset.jsonl" if src.is_dir() else src
        if not jsonl_path.is_file():
            raise FileNotFoundError(f"Filtered dataset JSONL file does not exist: {jsonl_path}")

        rows: list[dict[str, Any]] = []
        with jsonl_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                raw_line = line.strip()
                if raw_line:
                    rows.append(json.loads(raw_line))

        if not rows:
            reason = "Filtered dataset is empty (0 rows); remote push skipped."
            if strict:
                raise RuntimeError(reason)
            return {
                "pushed_remote": False,
                "repo_id": self.repo_id,
                "subset": clean_subset,
                "split": clean_split,
                "num_rows": 0,
                "remote_url": None,
                "reason": reason,
            }

        if self.offline or not self.repo_id:
            reason = "Offline mode or no repo_id configured; filtered dataset push skipped."
            if strict:
                raise RuntimeError(reason)
            return {
                "pushed_remote": False,
                "repo_id": self.repo_id,
                "subset": clean_subset,
                "split": clean_split,
                "num_rows": len(rows),
                "remote_url": None,
                "reason": reason,
            }

        if not self._token:
            reason = f"Missing HF token (secret '{self.secret_name}'); filtered dataset push skipped."
            if strict:
                raise RuntimeError(reason)
            return {
                "pushed_remote": False,
                "repo_id": self.repo_id,
                "subset": clean_subset,
                "split": clean_split,
                "num_rows": len(rows),
                "remote_url": None,
                "reason": reason,
            }

        try:
            from datasets import Dataset, Image  # type: ignore[import-untyped]
            from huggingface_hub import HfApi  # type: ignore[import-untyped]

            ds = Dataset.from_list(rows)
            image_rows = [r for r in rows if r.get("modality") == "image"]
            if (
                image_rows
                and all("image" in r and r["image"] for r in image_rows)
                and all(Path(str(r["image"])).is_file() for r in image_rows)
            ):
                ds = ds.cast_column("image", Image())

            api = HfApi(token=self._token)
            api.create_repo(
                repo_id=self.repo_id,
                repo_type="dataset",
                exist_ok=True,
                private=private,
                token=self._token,
            )
            ds.push_to_hub(
                repo_id=self.repo_id,
                config_name=clean_subset,
                split=clean_split,
                token=self._token,
                private=private,
                commit_message=commit_message
                or f"Upload Sproutly filtered dataset ({clean_subset}/{clean_split})",
            )
            return {
                "pushed_remote": True,
                "repo_id": self.repo_id,
                "subset": clean_subset,
                "split": clean_split,
                "num_rows": len(rows),
                "remote_url": _build_remote_url(self.repo_id, "dataset", "."),
                "reason": None,
            }
        except Exception as exc:
            reason = self._redact(f"Filtered dataset push failed: {exc}")
            LOGGER.warning(reason)
            if strict:
                raise RuntimeError(reason) from exc
            return {
                "pushed_remote": False,
                "repo_id": self.repo_id,
                "subset": clean_subset,
                "split": clean_split,
                "num_rows": len(rows),
                "remote_url": None,
                "reason": reason,
            }
