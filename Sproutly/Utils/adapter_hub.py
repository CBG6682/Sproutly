"""Adapter Hub management with fingerprint local cache and optional HF Hub sync."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from Sproutly.Utils.secrets import get_hf_token, redact_secrets

if TYPE_CHECKING:
    from Sproutly.Core.schemas import AdapterFingerprint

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


def _fingerprint_id(fingerprint: AdapterFingerprint | str) -> str:
    """Extract normalized string fingerprint ID."""
    if hasattr(fingerprint, "fingerprint_id"):
        return str(fingerprint.fingerprint_id)
    return str(fingerprint)


class AdapterHub:
    """Manage LoRA adapters by fingerprint across local cache and HuggingFace Hub."""

    def __init__(
        self,
        repo_id: str | None = None,
        token: str | None = None,
        cache_dir: str | Path | None = None,
        offline: bool = False,
        secret_name: str = "HF_TOKEN",
        repo_type: str = "model",
    ) -> None:
        self.repo_id = repo_id.strip() if isinstance(repo_id, str) and repo_id.strip() else None
        self.offline = offline
        self.secret_name = secret_name.strip() if isinstance(secret_name, str) and secret_name.strip() else "HF_TOKEN"
        self.repo_type = repo_type.strip() if isinstance(repo_type, str) and repo_type.strip() else "model"
        self._token = (
            None
            if offline
            else get_hf_token(explicit_token=token, interactive=False, secret_name=self.secret_name)
        )
        self.cache_dir = _resolve_cache_dir(cache_dir)
        self.adapters_dir = self.cache_dir / "adapters"
        self.adapters_dir.mkdir(parents=True, exist_ok=True)

    def _redact(self, text: str) -> str:
        secrets = (self._token,) if self._token else ()
        return redact_secrets(text, extra_secrets=secrets, secret_names=(self.secret_name, "HF_TOKEN"))

    def local_adapter_dir(self, fingerprint: AdapterFingerprint | str) -> Path:
        """Return the local cache directory path for a given fingerprint."""
        fp_id = _fingerprint_id(fingerprint).strip()
        if (
            not fp_id
            or fp_id in (".", "..")
            or "/" in fp_id
            or "\\" in fp_id
            or ".." in fp_id
            or "\x00" in fp_id
        ):
            raise ValueError(
                f"Invalid adapter fingerprint '{fp_id}': path separators and traversal segments are not allowed."
            )
        base_dir = self.adapters_dir.resolve()
        candidate = self.adapters_dir / fp_id
        if candidate.resolve().parent != base_dir:
            raise ValueError(
                f"Invalid adapter fingerprint '{fp_id}': escapes local adapter cache directory."
            )
        return candidate

    def exists_locally(self, fingerprint: AdapterFingerprint | str) -> bool:
        """Return True when a valid cached adapter exists locally."""
        local_dir = self.local_adapter_dir(fingerprint)
        if not local_dir.is_dir():
            return False
        if (local_dir / "adapter_meta.json").is_file():
            return True
        if (local_dir / "adapter_config.json").is_file():
            return True
        return any(p.is_file() for p in local_dir.iterdir())

    def exists_by_fingerprint(
        self,
        fingerprint: AdapterFingerprint | str,
        check_remote: bool = True,
    ) -> bool:
        """Check local cache first, then HF Hub (if configured and online)."""
        if self.exists_locally(fingerprint):
            return True
        if not check_remote or self.offline or not self.repo_id:
            return False

        fp_id = self.local_adapter_dir(fingerprint).name
        prefix = f"adapters/{fp_id}/"
        try:
            from huggingface_hub import HfApi  # type: ignore[import-untyped]

            api = HfApi(token=self._token)
            files = api.list_repo_files(repo_id=self.repo_id, repo_type=self.repo_type, token=self._token)
            return any(f.startswith(prefix) for f in files)
        except Exception as exc:
            LOGGER.warning("Remote fingerprint lookup failed: %s", self._redact(str(exc)))
            return False

    def generate_model_card(
        self,
        fingerprint: AdapterFingerprint,
        metrics_before: Mapping[str, Any] | None = None,
        metrics_after: Mapping[str, Any] | None = None,
        extra_info: Mapping[str, Any] | None = None,
    ) -> str:
        """Build a Markdown model card without embedding any credentials."""
        lines = [
            "---",
            "library_name: sproutly",
            "tags:",
            "  - sproutly",
            "  - lora",
            "  - domain-adaptation",
            "---",
            "",
            f"# Sproutly LoRA Adapter (`{fingerprint.fingerprint_id}`)",
            "",
            "## Fingerprint",
            f"- **Fingerprint ID:** `{fingerprint.fingerprint_id}`",
            f"- **Dataset Hash:** `{fingerprint.dataset_hash}`",
            f"- **Backbone:** `{fingerprint.backbone_name}`",
            f"- **Adapt Config Hash:** `{fingerprint.adapt_config_hash}`",
            f"- **Version:** `{fingerprint.version}`",
            "",
        ]

        if metrics_before or metrics_after:
            lines.extend([
                "## Evaluation & Guard Metrics",
                "| Metric | Before Adaptation | After Adaptation |",
                "| --- | --- | --- |",
            ])
            keys = sorted(set((metrics_before or {}).keys()) | set((metrics_after or {}).keys()))
            for key in keys:
                val_b = (metrics_before or {}).get(key, "N/A")
                val_a = (metrics_after or {}).get(key, "N/A")
                lines.append(f"| {key} | {val_b} | {val_a} |")
            lines.append("")

        if extra_info:
            lines.append("## Additional Metadata")
            for k, v in sorted(extra_info.items()):
                lines.append(f"- **{k}:** {v}")
            lines.append("")

        return self._redact("\n".join(lines))

    def save_local(
        self,
        adapter_dir: str | Path,
        fingerprint: AdapterFingerprint,
        metrics_before: Mapping[str, Any] | None = None,
        metrics_after: Mapping[str, Any] | None = None,
        extra_info: Mapping[str, Any] | None = None,
    ) -> Path:
        """Store adapter files, metadata JSON, and model card into local cache."""
        src = Path(adapter_dir)
        if not src.exists():
            raise FileNotFoundError(f"Adapter directory does not exist: {src}")

        dst = self.local_adapter_dir(fingerprint)
        dst.mkdir(parents=True, exist_ok=True)
        if src.resolve() != dst.resolve():
            for item in src.iterdir():
                target = dst / item.name
                if item.is_dir():
                    shutil.copytree(item, target, dirs_exist_ok=True)
                else:
                    shutil.copy2(item, target)

        card_text = self.generate_model_card(
            fingerprint=fingerprint,
            metrics_before=metrics_before,
            metrics_after=metrics_after,
            extra_info=extra_info,
        )
        (dst / "README.md").write_text(card_text, encoding="utf-8")

        meta_payload = {
            "fingerprint": asdict(fingerprint),
            "metrics_before": dict(metrics_before or {}),
            "metrics_after": dict(metrics_after or {}),
            "extra_info": dict(extra_info or {}),
        }
        serialized = self._redact(json.dumps(meta_payload, indent=2, default=str))
        (dst / "adapter_meta.json").write_text(serialized, encoding="utf-8")
        return dst

    def pull(
        self,
        fingerprint: AdapterFingerprint | str,
        target_dir: str | Path | None = None,
        force_remote: bool = False,
        missing_ok: bool = False,
    ) -> Path | None:
        """Fetch adapter from local cache or HuggingFace Hub."""
        local_dir = self.local_adapter_dir(fingerprint)
        fp_id = local_dir.name

        if not force_remote and self.exists_locally(fp_id):
            if target_dir is not None:
                out_dir = Path(target_dir)
                if out_dir.resolve() != local_dir.resolve():
                    out_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(local_dir, out_dir, dirs_exist_ok=True)
                return out_dir
            return local_dir

        if self.offline or not self.repo_id:
            if missing_ok:
                return None
            raise FileNotFoundError(
                f"Adapter '{fp_id}' not found in local cache ({local_dir}) and remote lookup is disabled."
            )

        tmp_dir = self.cache_dir / "hub_tmp" / fp_id
        try:
            from huggingface_hub import snapshot_download  # type: ignore[import-untyped]

            local_dir.mkdir(parents=True, exist_ok=True)
            allow_pattern = f"adapters/{fp_id}/*"
            downloaded_root = Path(
                snapshot_download(
                    repo_id=self.repo_id,
                    repo_type=self.repo_type,
                    token=self._token,
                    allow_patterns=[allow_pattern],
                    local_dir=str(tmp_dir),
                )
            )
            remote_sub = downloaded_root / "adapters" / fp_id
            if not remote_sub.exists() or not any(remote_sub.iterdir()):
                if missing_ok:
                    return None
                raise FileNotFoundError(
                    f"Adapter '{fp_id}' not found in HuggingFace repo '{self.repo_id}'."
                )
            shutil.copytree(remote_sub, local_dir, dirs_exist_ok=True)
            if target_dir is not None:
                out_dir = Path(target_dir)
                if out_dir.resolve() != local_dir.resolve():
                    out_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(local_dir, out_dir, dirs_exist_ok=True)
                return out_dir
            return local_dir
        except FileNotFoundError:
            raise
        except Exception as exc:
            msg = self._redact(f"Failed to pull adapter '{fp_id}': {exc}")
            if missing_ok:
                LOGGER.warning(msg)
                return None
            raise FileNotFoundError(msg) from exc
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            hub_tmp_root = self.cache_dir / "hub_tmp"
            if hub_tmp_root.is_dir() and not any(hub_tmp_root.iterdir()):
                hub_tmp_root.rmdir()

    def push(
        self,
        adapter_dir: str | Path,
        fingerprint: AdapterFingerprint,
        metrics_before: Mapping[str, Any] | None = None,
        metrics_after: Mapping[str, Any] | None = None,
        extra_info: Mapping[str, Any] | None = None,
        commit_message: str | None = None,
        private: bool = False,
        strict: bool = False,
    ) -> dict[str, Any]:
        """Save adapter locally and optionally upload to HuggingFace Hub."""
        local_dir = self.save_local(
            adapter_dir=adapter_dir,
            fingerprint=fingerprint,
            metrics_before=metrics_before,
            metrics_after=metrics_after,
            extra_info=extra_info,
        )
        fp_id = fingerprint.fingerprint_id
        card_path = local_dir / "README.md"

        if self.offline or not self.repo_id:
            reason = "Offline mode or no repo_id configured; saved to local cache only."
            if strict:
                raise RuntimeError(reason)
            return {
                "fingerprint_id": fp_id,
                "local_path": local_dir,
                "model_card_path": card_path,
                "pushed_remote": False,
                "remote_url": None,
                "reason": reason,
            }

        if not self._token:
            reason = "Missing HF token; saved to local cache only."
            if strict:
                raise RuntimeError(reason)
            return {
                "fingerprint_id": fp_id,
                "local_path": local_dir,
                "model_card_path": card_path,
                "pushed_remote": False,
                "remote_url": None,
                "reason": reason,
            }

        try:
            from huggingface_hub import HfApi  # type: ignore[import-untyped]

            api = HfApi(token=self._token)
            api.create_repo(
                repo_id=self.repo_id,
                repo_type=self.repo_type,
                exist_ok=True,
                private=private,
                token=self._token,
            )
            api.upload_folder(
                folder_path=str(local_dir),
                path_in_repo=f"adapters/{fp_id}",
                repo_id=self.repo_id,
                repo_type=self.repo_type,
                token=self._token,
                commit_message=commit_message or f"Add Sproutly adapter {fp_id}",
            )
            return {
                "fingerprint_id": fp_id,
                "local_path": local_dir,
                "model_card_path": card_path,
                "pushed_remote": True,
                "remote_url": _build_remote_url(self.repo_id, self.repo_type, f"adapters/{fp_id}"),
                "reason": None,
            }
        except Exception as exc:
            reason = self._redact(f"Remote push failed; saved locally: {exc}")
            LOGGER.warning(reason)
            if strict:
                raise RuntimeError(reason) from exc
            return {
                "fingerprint_id": fp_id,
                "local_path": local_dir,
                "model_card_path": card_path,
                "pushed_remote": False,
                "remote_url": None,
                "reason": reason,
            }

    def upload_artifacts(
        self,
        source_dir: str | Path,
        *,
        path_in_repo: str = "weights",
        commit_message: str | None = None,
        private: bool = False,
        allow_patterns: Sequence[str] | None = None,
        ignore_patterns: Sequence[str] | None = None,
        strict: bool = False,
    ) -> dict[str, Any]:
        """Upload generated weights and artifact files from source_dir to Hugging Face Hub."""
        src = Path(source_dir)
        if not src.is_dir():
            raise FileNotFoundError(f"Artifact directory does not exist: {src}")

        clean_path = _normalize_repo_subpath(path_in_repo)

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
                repo_type=self.repo_type,
                exist_ok=True,
                private=private,
                token=self._token,
            )
            upload_kwargs: dict[str, Any] = {
                "folder_path": str(src),
                "path_in_repo": clean_path,
                "repo_id": self.repo_id,
                "repo_type": self.repo_type,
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
                "remote_url": _build_remote_url(self.repo_id, self.repo_type, clean_path),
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
    ) -> bool:
        """Return True if a remote repository subpath (and optional required files) exists."""
        clean_path = _normalize_repo_subpath(path_in_repo)
        clean_required = [_normalize_repo_subpath(req) for req in required_files]

        if self.offline or not self.repo_id:
            return False

        try:
            from huggingface_hub import HfApi  # type: ignore[import-untyped]

            api = HfApi(token=self._token)
            files = api.list_repo_files(
                repo_id=self.repo_id,
                repo_type=self.repo_type,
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
    ) -> Path | None:
        """Download artifacts from a remote subpath into target_dir via a cleaned temp stage."""
        clean_path = _normalize_repo_subpath(path_in_repo)
        clean_required = [_normalize_repo_subpath(req) for req in required_files]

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
                    repo_type=self.repo_type,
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
