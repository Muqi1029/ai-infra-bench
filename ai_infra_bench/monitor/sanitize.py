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


_HEADER_SENSITIVE_MARKERS = (
    "api-key",
    "api_key",
    "apikey",
    "auth",
    "token",
    "secret",
    "key",
    "pass",
    "cookie",
    "cred",
    "sig",
    "bearer",
)


def is_sensitive_key(key: str) -> bool:
    lowered = str(key).strip().lower()
    if lowered in _EXACT_SENSITIVE_KEYS:
        return True
    return any(marker in lowered for marker in _SENSITIVE_KEY_MARKERS)


def is_sensitive_header_name(name: str) -> bool:
    """Return True if an HTTP header name may carry credentials or signing material."""
    if is_sensitive_key(name):
        return True
    lowered = str(name).strip().lower()
    return any(marker in lowered for marker in _HEADER_SENSITIVE_MARKERS)


def _merge_headers_ci(
    base: Mapping[str, Any] | None,
    override: Mapping[str, Any] | None,
) -> dict[str, str]:
    merged: dict[str, str] = {}
    ci_map: dict[str, str] = {}
    for src in (base, override):
        if not isinstance(src, Mapping):
            continue
        for raw_k, raw_v in src.items():
            k = str(raw_k).strip()
            if not k:
                continue
            lk = k.lower()
            if lk in ci_map:
                merged.pop(ci_map[lk], None)
            ci_map[lk] = k
            merged[k] = str(raw_v)
    return merged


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
                    str(hk): hv
                    for hk, hv in v.items()
                    if not is_sensitive_header_name(str(hk))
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

    Credentials needed for model invocation (top-level ``api_key``, custom ``headers``,
    and per-step ``steps[i].params.{api_key,headers}``) are kept solely in the returned
    secret bundle and never written to SQLite, logs, or SSE frames.
    """
    secrets: dict[str, Any] = {}
    if isinstance(params.get("api_key"), str) and params["api_key"] not in (
        "",
        "EMPTY",
    ):
        secrets["api_key"] = params["api_key"]

    top_headers = params.get("headers")
    if isinstance(top_headers, Mapping) and top_headers:
        secrets["headers"] = {str(k): str(v) for k, v in top_headers.items()}

    if job_type == "suite" and isinstance(params.get("steps"), list):
        step_secrets: dict[int, str] = {}
        step_headers: dict[int, dict[str, str]] = {}
        for idx, step in enumerate(params["steps"]):
            if not isinstance(step, Mapping):
                continue
            sp = step.get("params")
            if isinstance(sp, Mapping):
                sk = sp.get("api_key")
                if isinstance(sk, str) and sk not in ("", "EMPTY"):
                    step_secrets[idx] = sk
                sh = sp.get("headers")
                if isinstance(sh, Mapping) and sh:
                    step_headers[idx] = {str(k): str(v) for k, v in sh.items()}
        if step_secrets:
            secrets["step_api_keys"] = step_secrets
        if step_headers:
            secrets["step_headers"] = step_headers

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

    top_headers = secrets.get("headers")
    if isinstance(top_headers, Mapping) and top_headers:
        merged_top = _merge_headers_ci(runtime_params.get("headers"), top_headers)
        if merged_top:
            runtime_params["headers"] = merged_top

    if job_type == "suite" and isinstance(runtime_params.get("steps"), list):
        step_keys = secrets.get("step_api_keys") or {}
        step_headers_map = secrets.get("step_headers") or {}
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
            merged_step_hdrs = _merge_headers_ci(
                _merge_headers_ci(top_headers, sp.get("headers")),
                step_headers_map.get(idx),
            )
            if merged_step_hdrs:
                sp["headers"] = merged_step_hdrs
    return runtime_params


def collect_secret_strings(secrets: Mapping[str, Any] | None) -> list[str]:
    if not secrets:
        return []
    found: list[str] = []

    def _add_secret_val(val: Any) -> None:
        if not isinstance(val, str):
            return
        if len(val) >= 4 and val != "EMPTY":
            found.append(val)
        if val.lower().startswith("bearer "):
            tok = val[7:].strip()
            if len(tok) >= 4 and tok != "EMPTY":
                found.append(tok)

    _add_secret_val(secrets.get("api_key"))
    step_keys = secrets.get("step_api_keys") or {}
    if isinstance(step_keys, Mapping):
        for val in step_keys.values():
            _add_secret_val(val)

    def _collect_headers_mapping(hdrs: Any) -> None:
        if not isinstance(hdrs, Mapping):
            return
        for hk, hv in hdrs.items():
            if is_sensitive_header_name(str(hk)):
                _add_secret_val(hv)

    _collect_headers_mapping(secrets.get("headers"))
    step_hdrs = secrets.get("step_headers") or {}
    if isinstance(step_hdrs, Mapping):
        for hdrs in step_hdrs.values():
            _collect_headers_mapping(hdrs)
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
