"""Adapter Hub management with fingerprint local cache and optional HF Hub sync."""

from __future__ import annotations

import json
import logging
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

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
