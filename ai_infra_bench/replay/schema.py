"""Trace schema validation, filtering, session-preserving sampling, and redaction."""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from ai_infra_bench.monitor.sanitize import is_sensitive_key, redact_secrets

INTERNAL_TRACE_KEYS = frozenset(
    {
        "ts_ms",
        "session_id",
        "line_no",
        "request_type",
        "type",
        "request_id",
        "run_id",
        "headers",
    }
)

REDACTION_IMPACT_WARNING = (
    "Field redaction/pseudonymization replaces original field values with fixed-format "
    "tokens, which changes prompt token lengths and tokenization boundaries and can "
    "alter prefill latency and prefix cache hit rates relative to raw traffic."
)


class ReplayConfigError(ValueError):
    """Raised when replay CLI or scheduler configuration is invalid."""


class TraceValidationError(ValueError):
    """Raised when a trace JSONL file fails pre-flight validation."""

    def __init__(self, message: str, *, line_no: int | None = None) -> None:
        self.line_no = line_no
        full = f"line {line_no}: {message}" if line_no is not None else message
        super().__init__(full)


@dataclass(frozen=True)
class TraceRecord:
    """Validated, sanitized single trace entry ready for replay scheduling."""

    line_no: int
    ts_ms: float
    session_id: str | None
    request_type: str
    payload: Dict[str, Any]
    planned_offset_ms: float = 0.0


@dataclass
class TracePreparationResult:
    """Prepared replay workload plus input summary, sampling, and redaction metadata."""

    records: List[TraceRecord]
    summary: Dict[str, Any]
    warnings: List[str] = field(default_factory=list)


def validate_replay_params(
    *,
    speed: float = 1.0,
    max_concurrency: int | None = 32,
    start_ms: float | None = None,
    end_ms: float | None = None,
    sample_count: int | None = None,
    sample_ratio: float | None = None,
    seed: int = 42,
    request_timeout: float | None = None,
    max_failure_rate: float | None = None,
) -> None:
    """Validate replay scheduling, filtering, and sampling parameters pre-flight."""
    if isinstance(speed, bool) or not isinstance(speed, (int, float)):
        raise ReplayConfigError("speed must be a finite number > 0")
    if not math.isfinite(float(speed)) or float(speed) <= 0.0:
        raise ReplayConfigError(f"speed must be a finite number > 0, got {speed!r}")

    if max_concurrency is not None:
        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int):
            raise ReplayConfigError("max_concurrency must be an integer >= 1")
        if max_concurrency < 1:
            raise ReplayConfigError(
                f"max_concurrency must be >= 1, got {max_concurrency!r}"
            )

    if start_ms is not None:
        if (
            isinstance(start_ms, bool)
            or not isinstance(start_ms, (int, float))
            or not math.isfinite(float(start_ms))
            or float(start_ms) < 0.0
        ):
            raise ReplayConfigError(
                f"start_ms must be a finite number >= 0, got {start_ms!r}"
            )

    if end_ms is not None:
        if (
            isinstance(end_ms, bool)
            or not isinstance(end_ms, (int, float))
            or not math.isfinite(float(end_ms))
            or float(end_ms) < 0.0
        ):
            raise ReplayConfigError(
                f"end_ms must be a finite number >= 0, got {end_ms!r}"
            )

    if start_ms is not None and end_ms is not None and float(start_ms) > float(end_ms):
        raise ReplayConfigError(f"start_ms ({start_ms}) must be <= end_ms ({end_ms})")

    if sample_count is not None and sample_ratio is not None:
        raise ReplayConfigError("cannot specify both sample_count and sample_ratio")

    if sample_count is not None:
        if isinstance(sample_count, bool) or not isinstance(sample_count, int):
            raise ReplayConfigError("sample_count must be an integer >= 1")
        if sample_count < 1:
            raise ReplayConfigError(f"sample_count must be >= 1, got {sample_count!r}")

    if sample_ratio is not None:
        if isinstance(sample_ratio, bool) or not isinstance(sample_ratio, (int, float)):
            raise ReplayConfigError("sample_ratio must be in (0.0, 1.0]")
        ratio_f = float(sample_ratio)
        if not math.isfinite(ratio_f) or ratio_f <= 0.0 or ratio_f > 1.0:
            raise ReplayConfigError(
                f"sample_ratio must be in (0.0, 1.0], got {sample_ratio!r}"
            )

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ReplayConfigError("seed must be an integer")

    if request_timeout is not None:
        if (
            isinstance(request_timeout, bool)
            or not isinstance(request_timeout, (int, float))
            or not math.isfinite(float(request_timeout))
            or float(request_timeout) <= 0.0
        ):
            raise ReplayConfigError(
                f"request_timeout must be a finite number > 0, got {request_timeout!r}"
            )

    if max_failure_rate is not None:
        if (
            isinstance(max_failure_rate, bool)
            or not isinstance(max_failure_rate, (int, float))
            or not math.isfinite(float(max_failure_rate))
            or float(max_failure_rate) < 0.0
            or float(max_failure_rate) > 1.0
        ):
            raise ReplayConfigError(
                f"max_failure_rate must be in [0.0, 1.0], got {max_failure_rate!r}"
            )


def _infer_request_type(raw_type: Any, payload: Mapping[str, Any], line_no: int) -> str:
    if raw_type is not None:
        if not isinstance(raw_type, str):
            raise TraceValidationError(
                "request_type/type must be a string", line_no=line_no
            )
        cleaned = raw_type.strip()
        if cleaned:
            return cleaned
    if "prompt" in payload and "messages" not in payload:
        return "completions"
    return "chat"


def _validate_payload(payload: Any, line_no: int) -> Dict[str, Any]:
    if not isinstance(payload, Mapping) or len(payload) == 0:
        raise TraceValidationError(
            "payload must be a non-empty JSON object", line_no=line_no
        )

    has_messages = "messages" in payload
    has_prompt = "prompt" in payload
    if not has_messages and not has_prompt:
        raise TraceValidationError(
            "payload must contain 'messages' or 'prompt'", line_no=line_no
        )

    if has_messages:
        messages = payload["messages"]
        if not isinstance(messages, list) or len(messages) == 0:
            raise TraceValidationError(
                "payload.messages must be a non-empty array", line_no=line_no
            )
        for idx, msg in enumerate(messages):
            if not isinstance(msg, Mapping):
                raise TraceValidationError(
                    f"payload.messages[{idx}] must be a JSON object", line_no=line_no
                )

    if has_prompt:
        prompt = payload["prompt"]
        if prompt is None or prompt == "" or prompt == []:
            raise TraceValidationError(
                "payload.prompt must be non-empty", line_no=line_no
            )
        if not isinstance(prompt, (str, list)):
            raise TraceValidationError(
                "payload.prompt must be a string or token-ID array", line_no=line_no
            )

    if "stream" in payload and payload["stream"] is not None:
        if not isinstance(payload["stream"], bool):
            raise TraceValidationError(
                "payload.stream must be a boolean", line_no=line_no
            )

    return dict(payload)


def _count_stripped_credentials(mapping: Mapping[str, Any]) -> int:
    count = 0
    for key, val in mapping.items():
        key_str = str(key)
        if is_sensitive_key(key_str):
            count += 1
            continue
        if key_str.lower() == "headers" and isinstance(val, Mapping):
            count += sum(1 for hk in val if is_sensitive_key(str(hk)))
            continue
        if isinstance(val, Mapping):
            count += _count_stripped_credentials(val)
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, Mapping):
                    count += _count_stripped_credentials(item)
    return count


def _sanitize_payload(payload: Mapping[str, Any]) -> Tuple[Dict[str, Any], int]:
    """Strip credentials and internal scheduling keys from a request payload."""
    stripped_count = _count_stripped_credentials(payload)
    # Remove any top-level internal or headers keys before passing to redact_secrets.
    filtered = {
        str(k): v for k, v in payload.items() if str(k) not in INTERNAL_TRACE_KEYS
    }
    if "headers" in payload:
        # Ensure headers itself is not sent on the JSON body even if non-sensitive.
        stripped_count += 0
    cleaned = redact_secrets(filtered)
    if not isinstance(cleaned, dict):
        cleaned = {}
    return cleaned, stripped_count


def _pseudonym_token(value: Any, *, field_path: str, salt: str) -> str:
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    digest = hashlib.sha256(
        f"{salt}\x00{field_path}\x00{canonical}".encode("utf-8")
    ).hexdigest()[:10]
    return f"<redacted:{digest}>"


def _apply_field_redaction(
    payload: Dict[str, Any],
    redact_fields: Sequence[str],
    *,
    salt: str,
) -> Tuple[Dict[str, Any], int]:
    """Consistently pseudonymize specified field names or dotted paths in ``payload``."""
    if not redact_fields:
        return payload, 0

    simple_keys = {f for f in redact_fields if "." not in f and not f.endswith("[]")}
    dotted_paths = [
        [part[:-2] if part.endswith("[]") else part for part in f.split(".")]
        for f in redact_fields
        if "." in f or f.endswith("[]")
    ]
    replacements = 0

    def _walk_simple(node: Any, path_prefix: str) -> Any:
        nonlocal replacements
        if isinstance(node, dict):
            out: Dict[str, Any] = {}
            for k, v in node.items():
                cur_path = f"{path_prefix}.{k}" if path_prefix else k
                if k in simple_keys:
                    replacements += 1
                    out[k] = _pseudonym_token(v, field_path=cur_path, salt=salt)
                else:
                    out[k] = _walk_simple(v, cur_path)
            return out
        if isinstance(node, list):
            return [_walk_simple(item, f"{path_prefix}[]") for item in node]
        return node

    def _walk_dotted(node: Any, parts: List[str], depth: int, full_path: str) -> Any:
        nonlocal replacements
        if isinstance(node, list):
            return [_walk_dotted(item, parts, depth, full_path) for item in node]
        if not isinstance(node, dict) or depth >= len(parts):
            return node
        target = parts[depth]
        if target not in node:
            return node
        out = dict(node)
        if depth == len(parts) - 1:
            replacements += 1
            out[target] = _pseudonym_token(out[target], field_path=full_path, salt=salt)
        else:
            out[target] = _walk_dotted(out[target], parts, depth + 1, full_path)
        return out

    result = _walk_simple(payload, "")
    for raw_spec, parts in zip(
        [f for f in redact_fields if "." in f or f.endswith("[]")], dotted_paths
    ):
        result = _walk_dotted(result, parts, 0, raw_spec)
    return result, replacements


def _normalize_redact_fields(redact_fields: Sequence[str] | str | None) -> List[str]:
    if not redact_fields:
        return []
    if isinstance(redact_fields, str):
        items = [redact_fields]
    else:
        items = list(redact_fields)
    normalized: List[str] = []
    for item in items:
        for part in str(item).split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in normalized:
                normalized.append(cleaned)
    return normalized


def _normalize_request_types(request_types: Sequence[str] | str | None) -> List[str]:
    if not request_types:
        return []
    if isinstance(request_types, str):
        items = [request_types]
    else:
        items = list(request_types)
    normalized: List[str] = []
    for item in items:
        for part in str(item).split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in normalized:
                normalized.append(cleaned)
    return normalized


def _digest_records(records: Sequence[TraceRecord]) -> str:
    h = hashlib.sha256()
    for rec in records:
        row = {
            "line_no": rec.line_no,
            "ts_ms": rec.ts_ms,
            "session_id": rec.session_id,
            "request_type": rec.request_type,
            "payload": rec.payload,
        }
        h.update(
            json.dumps(
                row, sort_keys=True, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
        )
        h.update(b"\n")
    return "sha256:" + h.hexdigest()[:16]


def load_trace_lines(
    lines: Iterable[str],
    *,
    source_name: str = "<memory>",
    redact_fields: Sequence[str] | str | None = None,
    seed: int = 42,
) -> Tuple[List[TraceRecord], Dict[str, Any]]:
    """Parse and pre-flight validate JSONL trace lines.

    Raises ``TraceValidationError`` with exact 1-based ``line N: ...`` on any
    malformed line, non-finite/negative/decreasing ``ts_ms``, or invalid payload.
    """
    norm_redact = _normalize_redact_fields(redact_fields)
    salt = f"aib-replay-{seed}"
    records: List[TraceRecord] = []
    prev_ts_ms: float | None = None
    stripped_credentials = 0
    pseudonymized_occurrences = 0
    raw_hasher = hashlib.sha256()

    for line_no, raw_line in enumerate(lines, start=1):
        raw_hasher.update(raw_line.encode("utf-8"))
        if not raw_line.strip():
            continue

        try:
            obj = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise TraceValidationError(
                f"invalid JSON ({exc.msg})", line_no=line_no
            ) from exc

        if not isinstance(obj, Mapping):
            raise TraceValidationError(
                "trace record must be a JSON object", line_no=line_no
            )

        if "ts_ms" not in obj or obj["ts_ms"] is None:
            raise TraceValidationError(
                "missing required field 'ts_ms'", line_no=line_no
            )
        ts_raw = obj["ts_ms"]
        if isinstance(ts_raw, bool) or not isinstance(ts_raw, (int, float)):
            raise TraceValidationError(
                f"ts_ms must be a finite non-negative number, got {ts_raw!r}",
                line_no=line_no,
            )
        ts_ms = float(ts_raw)
        if not math.isfinite(ts_ms) or ts_ms < 0.0:
            raise TraceValidationError(
                f"ts_ms must be a finite non-negative number, got {ts_raw!r}",
                line_no=line_no,
            )
        if prev_ts_ms is not None and ts_ms < prev_ts_ms:
            raise TraceValidationError(
                f"ts_ms ({ts_ms:g}) must be non-decreasing across lines (previous {prev_ts_ms:g})",
                line_no=line_no,
            )
        prev_ts_ms = ts_ms

        session_raw = obj.get("session_id")
        if session_raw is not None and not isinstance(session_raw, str):
            raise TraceValidationError(
                "session_id must be a string or null", line_no=line_no
            )
        session_id = session_raw.strip() if isinstance(session_raw, str) else None
        if session_id == "":
            session_id = None
        if session_id is not None and "session_id" in norm_redact:
            session_id = _pseudonym_token(
                session_id, field_path="session_id", salt=salt
            )
            pseudonymized_occurrences += 1

        # Count top-level credential keys (outside payload) before discarding them.
        top_non_payload = {str(k): v for k, v in obj.items() if str(k) != "payload"}
        stripped_credentials += _count_stripped_credentials(top_non_payload)

        raw_type = obj.get("request_type") if "request_type" in obj else obj.get("type")
        validated_payload = _validate_payload(obj.get("payload"), line_no=line_no)
        request_type = _infer_request_type(raw_type, validated_payload, line_no)

        clean_payload, payload_stripped = _sanitize_payload(validated_payload)
        stripped_credentials += payload_stripped
        if not clean_payload:
            raise TraceValidationError(
                "payload became empty after credential sanitization", line_no=line_no
            )

        clean_payload, field_replacements = _apply_field_redaction(
            clean_payload, norm_redact, salt=salt
        )
        pseudonymized_occurrences += field_replacements

        records.append(
            TraceRecord(
                line_no=line_no,
                ts_ms=ts_ms,
                session_id=session_id,
                request_type=request_type,
                payload=clean_payload,
            )
        )

    # Stable sort when equal ts_ms (preserving original line_no order).
    records.sort(key=lambda r: (r.ts_ms, r.line_no))

    redaction_warning: str | None = None
    if norm_redact or stripped_credentials > 0:
        redaction_warning = REDACTION_IMPACT_WARNING

    meta = {
        "source_path": source_name,
        "trace_digest": "sha256:" + raw_hasher.hexdigest()[:16],
        "total_lines": len(records),
        "redaction": {
            "redact_fields": norm_redact,
            "pseudonymized_occurrences": pseudonymized_occurrences,
            "stripped_credentials": stripped_credentials,
            "warning": redaction_warning,
        },
    }
    return records, meta


def _session_preserving_sample(
    records: Sequence[TraceRecord],
    *,
    sample_count: int | None,
    sample_ratio: float | None,
    seed: int,
) -> List[TraceRecord]:
    if not records or (sample_count is None and sample_ratio is None):
        return list(records)

    # Group into atomic units: complete multi-turn sessions for non-null
    # session_id, or single-turn units for independent requests.
    units_by_key: Dict[Tuple[str, Any], List[TraceRecord]] = {}
    for rec in records:
        unit_key: Tuple[str, Any] = (
            ("session", rec.session_id)
            if rec.session_id is not None
            else ("standalone", rec.line_no)
        )
        units_by_key.setdefault(unit_key, []).append(rec)

    units = list(units_by_key.values())
    rng = random.Random(seed)
    shuffled = list(units)
    rng.shuffle(shuffled)

    selected_records: List[TraceRecord] = []
    if sample_ratio is not None:
        target_units = max(1, int(round(len(units) * float(sample_ratio))))
        target_units = min(target_units, len(units))
        for unit in shuffled[:target_units]:
            selected_records.extend(unit)
    elif sample_count is not None:
        for unit in shuffled:
            if len(selected_records) + len(unit) <= sample_count:
                selected_records.extend(unit)
            if len(selected_records) >= sample_count:
                break
        if not selected_records and shuffled:
            # Never return 0 requests when sample_count >= 1 and a single session
            # is larger than sample_count; preserve at least one complete session.
            selected_records.extend(min(shuffled, key=len))

    selected_records.sort(key=lambda r: (r.ts_ms, r.line_no))
    return selected_records


def load_and_prepare_trace(
    trace_path: str | Path | None = None,
    *,
    lines: Iterable[str] | None = None,
    speed: float = 1.0,
    max_concurrency: int | None = 32,
    start_ms: float | None = None,
    end_ms: float | None = None,
    request_types: Sequence[str] | str | None = None,
    sample_count: int | None = None,
    sample_ratio: float | None = None,
    seed: int = 42,
    redact_fields: Sequence[str] | str | None = None,
    request_timeout: float | None = None,
    max_failure_rate: float | None = None,
) -> TracePreparationResult:
    """Load, validate, filter, sample (session-preserving), and annotate a trace."""
    validate_replay_params(
        speed=speed,
        max_concurrency=max_concurrency,
        start_ms=start_ms,
        end_ms=end_ms,
        sample_count=sample_count,
        sample_ratio=sample_ratio,
        seed=seed,
        request_timeout=request_timeout,
        max_failure_rate=max_failure_rate,
    )

    if lines is not None:
        raw_records, base_meta = load_trace_lines(
            lines,
            source_name=str(trace_path or "<memory>"),
            redact_fields=redact_fields,
            seed=seed,
        )
    else:
        if not trace_path:
            raise ReplayConfigError("traffic_jsonl path is required")
        path = Path(trace_path)
        if not path.is_file():
            raise FileNotFoundError(f"Trace file not found: {trace_path}")
        with path.open("r", encoding="utf-8") as handle:
            raw_records, base_meta = load_trace_lines(
                handle,
                source_name=str(path),
                redact_fields=redact_fields,
                seed=seed,
            )

    norm_types = _normalize_request_types(request_types)
    type_set = set(norm_types)
    filtered = [
        rec
        for rec in raw_records
        if (start_ms is None or rec.ts_ms >= float(start_ms))
        and (end_ms is None or rec.ts_ms <= float(end_ms))
        and (not type_set or rec.request_type in type_set)
    ]

    sampled = _session_preserving_sample(
        filtered,
        sample_count=sample_count,
        sample_ratio=sample_ratio,
        seed=seed,
    )

    first_ts_ms = sampled[0].ts_ms if sampled else None
    last_ts_ms = sampled[-1].ts_ms if sampled else None
    speed_f = float(speed)
    prepared: List[TraceRecord] = []
    for rec in sampled:
        offset_ms = (
            (rec.ts_ms - first_ts_ms) / speed_f if first_ts_ms is not None else 0.0
        )
        prepared.append(
            TraceRecord(
                line_no=rec.line_no,
                ts_ms=rec.ts_ms,
                session_id=rec.session_id,
                request_type=rec.request_type,
                payload=rec.payload,
                planned_offset_ms=offset_ms,
            )
        )

    session_ids = {rec.session_id for rec in prepared if rec.session_id is not None}
    standalone_count = sum(1 for rec in prepared if rec.session_id is None)
    type_counts: Dict[str, int] = {}
    for rec in prepared:
        type_counts[rec.request_type] = type_counts.get(rec.request_type, 0) + 1

    if sample_ratio is not None:
        sampling_strategy = "ratio"
    elif sample_count is not None:
        sampling_strategy = "count"
    else:
        sampling_strategy = "none"

    trace_span_ms = (
        round(last_ts_ms - first_ts_ms, 3)
        if first_ts_ms is not None and last_ts_ms is not None
        else 0.0
    )

    summary: Dict[str, Any] = {
        "source_path": base_meta["source_path"],
        "trace_digest": base_meta["trace_digest"],
        "selected_digest": _digest_records(prepared),
        "total_lines": base_meta["total_lines"],
        "filtered_lines": len(filtered),
        "selected_count": len(prepared),
        "session_count": len(session_ids),
        "standalone_count": standalone_count,
        "first_ts_ms": first_ts_ms,
        "last_ts_ms": last_ts_ms,
        "trace_span_ms": trace_span_ms,
        "planned_span_ms": round(trace_span_ms / speed_f, 3),
        "request_type_counts": type_counts,
        "filters": {
            "start_ms": float(start_ms) if start_ms is not None else None,
            "end_ms": float(end_ms) if end_ms is not None else None,
            "request_types": norm_types,
        },
        "sampling": {
            "strategy": sampling_strategy,
            "sample_ratio": float(sample_ratio) if sample_ratio is not None else None,
            "sample_count": sample_count,
            "seed": seed,
            "session_preserving": True,
        },
        "redaction": base_meta["redaction"],
    }

    warnings: List[str] = []
    if redaction_warn := base_meta["redaction"].get("warning"):
        warnings.append(redaction_warn)

    return TracePreparationResult(
        records=prepared,
        summary=summary,
        warnings=warnings,
    )
