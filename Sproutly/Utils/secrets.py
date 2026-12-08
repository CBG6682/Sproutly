from __future__ import annotations

import getpass
import os
import re
from collections.abc import Sequence

_HF_TOKEN_PATTERN = re.compile(r"(?<![A-Za-z0-9_])hf_[A-Za-z0-9_-]{6,}")


def _clean_token(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


def get_hf_token(
    explicit_token: str | None = None,
    interactive: bool = False,
    secret_name: str = "HF_TOKEN",
) -> str | None:
    """Resolve a Hugging Face token without logging or persisting it."""
    token = _clean_token(explicit_token)
    if token is not None:
        return token

    resolved_name = secret_name.strip() if isinstance(secret_name, str) and secret_name.strip() else "HF_TOKEN"

    token = _clean_token(os.environ.get(resolved_name))
    if token is not None:
        return token

    if resolved_name != "HF_TOKEN":
        token = _clean_token(os.environ.get("HF_TOKEN"))
        if token is not None:
            return token

    # Colab secrets lookup
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        token = _clean_token(userdata.get(resolved_name))
        if token is not None:
            return token
    except Exception:
        pass

    # Kaggle secrets lookup
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        token = _clean_token(UserSecretsClient().get_secret(resolved_name))
        if token is not None:
            return token
    except Exception:
        pass

    # Local Hugging Face CLI/cache token lookup
    try:
        import huggingface_hub

        if hasattr(huggingface_hub, "get_token"):
            token = _clean_token(huggingface_hub.get_token())
        else:
            from huggingface_hub import HfFolder

            token = _clean_token(HfFolder.get_token())
        if token is not None:
            return token
    except Exception:
        pass

    if interactive:
        try:
            token = _clean_token(getpass.getpass("Enter Hugging Face token: "))
            if token is not None:
                return token
        except Exception:
            pass

    return None


def redact_secrets(
    text: str,
    extra_secrets: Sequence[str] = (),
    secret_names: Sequence[str] = ("HF_TOKEN",),
) -> str:
    """Mask Hugging Face tokens and explicit secret strings in loggable text."""
    if not text:
        return text

    redacted = _HF_TOKEN_PATTERN.sub("[REDACTED]", text)

    candidates: list[str] = []
    for name in secret_names:
        clean_name = name.strip() if isinstance(name, str) else ""
        if clean_name:
            env_token = _clean_token(os.environ.get(clean_name))
            if env_token is not None:
                candidates.append(env_token)

    for secret in extra_secrets:
        cleaned = _clean_token(secret)
        if cleaned is not None:
            candidates.append(cleaned)

    # Replace longest secrets first so overlapping substrings cannot leak
    for secret in sorted(set(candidates), key=len, reverse=True):
        redacted = redacted.replace(secret, "[REDACTED]")

    return redacted
