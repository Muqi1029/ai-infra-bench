"""Secret redaction, JSON safety, and allowlisted snapshot utilities for Studio."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Mapping, Sequence

_SENSITIVE_KEY_MARKERS = (
    "api_key",
    "apikey",
    "authorization",
    "secret",
    "password",
    "passwd",
    "cookie",
    "bearer",
    "credential",
    "access_token",
    "refresh_token",
    "auth_token",
    "private_key",
)

_EXACT_SENSITIVE_KEYS = frozenset({"token", "auth", "x-api-key", "x_api_key"})

_BEARER_PATTERN = re.compile(
    r"(?i)(authorization\s*[:=]\s*bearer\s+|bearer\s+)([A-Za-z0-9._\-+/=]{6,})"
)
_KV_SECRET_PATTERN = re.compile(
    r"(?i)((?:api[_-]?key|token|secret|password|authorization)\s*[:=]\s*['\"]?)([^\s'\",;}]{4,})"
)
_CLI_SECRET_FLAG_PATTERN = re.compile(
    r"(?i)(--(?:api-key|token|password|secret)(?:\s+|=))([^\s'\",;]+)"
)


def is_sensitive_key(key: str) -> bool:
    lowered = str(key).strip().lower()
    if lowered in _EXACT_SENSITIVE_KEYS:
        return True
    return any(marker in lowered for marker in _SENSITIVE_KEY_MARKERS)


def sanitize_json_value(value: Any) -> Any:
    """Recursively convert non-finite floats (NaN/Inf) to None for strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_json_value(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_json_value(item) for item in value]
    return value


def _redact_override_payload_str(raw: str) -> str:
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return redact_log_text(raw)
    if not isinstance(parsed, Mapping):
        return raw
    cleaned = redact_secrets(parsed)
    return json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))


def redact_secrets(value: Any) -> Any:
    """Recursively strip/redact secret fields from mappings, lists, and nested suites.

    Sensitive keys (such as ``api_key``, ``authorization``, ``headers.Authorization``)
    are removed rather than persisted in SQLite, SSE events, or API responses.
    """
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if is_sensitive_key(key_str):
                continue
            if key_str.lower() == "headers" and isinstance(v, Mapping):
                safe_headers = {
                    str(hk): hv for hk, hv in v.items() if not is_sensitive_key(str(hk))
                }
                if safe_headers:
                    cleaned[key_str] = redact_secrets(safe_headers)
                continue
            if key_str == "override_payload" and isinstance(v, str) and v.strip():
                cleaned[key_str] = _redact_override_payload_str(v)
                continue
            if key_str == "launch_command" and isinstance(v, str):
                cleaned[key_str] = redact_log_text(v)
                continue
            cleaned[key_str] = redact_secrets(v)
        return cleaned
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    if isinstance(value, tuple):
        return [redact_secrets(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def extract_job_secrets(
    job_type: str, params: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split a job's params into ``(safe_params_for_storage, in_memory_secrets)``.

    Credentials needed for model invocation (top-level ``api_key`` and per-step
    ``steps[i].params.api_key``) are kept solely in the returned secret bundle and
    never written to SQLite, logs, or SSE frames.
    """
    secrets: dict[str, Any] = {}
    if isinstance(params.get("api_key"), str) and params["api_key"] not in (
        "",
        "EMPTY",
    ):
        secrets["api_key"] = params["api_key"]

    if job_type == "suite" and isinstance(params.get("steps"), list):
        step_secrets: dict[int, str] = {}
        for idx, step in enumerate(params["steps"]):
            if not isinstance(step, Mapping):
                continue
            sp = step.get("params")
            if isinstance(sp, Mapping):
                sk = sp.get("api_key")
                if isinstance(sk, str) and sk not in ("", "EMPTY"):
                    step_secrets[idx] = sk
        if step_secrets:
            secrets["step_api_keys"] = step_secrets

    safe_params = redact_secrets(dict(params))
    return safe_params, secrets


def inject_job_secrets(
    job_type: str,
    safe_params: Mapping[str, Any],
    secrets: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Produce a transient execution-only copy with runtime credentials restored."""
    runtime_params = json.loads(json.dumps(safe_params, ensure_ascii=False))
    if not secrets:
        return runtime_params

    top_key = secrets.get("api_key")
    if isinstance(top_key, str) and top_key:
        runtime_params["api_key"] = top_key

    if job_type == "suite" and isinstance(runtime_params.get("steps"), list):
        step_keys = secrets.get("step_api_keys") or {}
        for idx, step in enumerate(runtime_params["steps"]):
            if not isinstance(step, dict):
                continue
            sp = step.setdefault("params", {})
            if not isinstance(sp, dict):
                continue
            if idx in step_keys:
                sp["api_key"] = step_keys[idx]
            elif isinstance(top_key, str) and top_key and "api_key" not in sp:
                sp["api_key"] = top_key
    return runtime_params


def collect_secret_strings(secrets: Mapping[str, Any] | None) -> list[str]:
    if not secrets:
        return []
    found: list[str] = []
    top_key = secrets.get("api_key")
    if isinstance(top_key, str) and len(top_key) >= 4 and top_key != "EMPTY":
        found.append(top_key)
    step_keys = secrets.get("step_api_keys") or {}
    if isinstance(step_keys, Mapping):
        for val in step_keys.values():
            if isinstance(val, str) and len(val) >= 4 and val != "EMPTY":
                found.append(val)
    return list(dict.fromkeys(found))


def redact_log_text(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Scrub Bearer tokens, key=value secrets, and explicit runtime secret values."""
    if not text:
        return text
    cleaned = text
    for secret in extra_secrets:
        if secret and len(secret) >= 4 and secret != "EMPTY":
            cleaned = cleaned.replace(secret, "***")
    cleaned = _BEARER_PATTERN.sub(r"\1***", cleaned)
    cleaned = _CLI_SECRET_FLAG_PATTERN.sub(r"\1***", cleaned)
    cleaned = _KV_SECRET_PATTERN.sub(r"\1***", cleaned)
    return cleaned


def sanitize_server_info(server_info: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(server_info, Mapping):
        return {}
    return redact_secrets(dict(server_info))
