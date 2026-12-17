"""Request-level performance drilldown event schema, collector, query, and telemetry alignment (A08)."""

from __future__ import annotations

import collections
import json
import math
import re
import threading
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from ai_infra_bench.monitor.sanitize import (
    redact_log_text,
    redact_secrets,
    sanitize_json_value,
)
from ai_infra_bench.performance.struct import OutputMetric
from ai_infra_bench.utils.table import percentiles_value, summarize_series

SCHEMA_VERSION = 1

CACHE_STATUSES = frozenset({"hit", "miss", "unknown"})
ERROR_CATEGORIES = frozenset(
    {"none", "timeout", "http_error", "stream_abort", "network_error"}
)
SORT_FIELDS = frozenset(
    {
        "e2e_ms",
        "ttft_ms",
        "max_chunk_gap_ms",
        "queue_wait_ms",
        "sent_offset_ms",
    }
)

_QUOTED_KV_SECRET_RE = re.compile(
    r"(?i)([\"']?(?:api[_-]?key|token|secret|password|authorization)[\"']?\s*[:=]\s*[\"']?)([^\s\"',;}]{4,})"
)


def _round_ms(value: float | None) -> float | None:
    if value is None:
        return None
    fval = float(value)
    if not math.isfinite(fval):
        return None
    return round(fval, 3)


def _round_unix(value: float | None) -> float | None:
    if value is None:
        return None
    fval = float(value)
    if not math.isfinite(fval):
        return None
    return round(fval, 6)


def _sanitize_error_message(raw_message: str | None) -> str | None:
    if not raw_message:
        return None
    cleaned = redact_log_text(str(raw_message).strip())
    cleaned = _QUOTED_KV_SECRET_RE.sub(r"\1***", cleaned)
    if len(cleaned) > 512:
        cleaned = f"{cleaned[:509]}..."
    return cleaned or None


def classify_error_category(output: OutputMetric) -> str:
    """Classify failed OutputMetric into a deterministic error_category."""
    if getattr(output, "success", False):
        return "none"

    http_status = getattr(output, "_http_status", None)
    msg = str(getattr(output, "error_message", None) or "")
    lower = msg.lower()
    finish_reason = str(getattr(output, "finish_reason", None) or "").strip().lower()

    if "timeout" in lower or "timed out" in lower or "timeouterror" in lower:
        return "timeout"

    if http_status is not None and int(http_status) != 200:
        return "http_error"

    if (
        http_status == 200
        or finish_reason in {"abort", "error"}
        or "generation aborted" in lower
        or "streaming response" in lower
        or "sse" in lower
        or "stream error" in lower
        or "ended prematurely" in lower
    ):
        return "stream_abort"

    return "network_error"


def _build_timeline_note(
    *,
    success: bool,
    error_category: str,
    is_streaming: bool,
    capture_chunks: bool,
    chunks_truncated: bool,
    max_chunks_retained: int,
    total_chunks: int,
    has_ttft: bool,
) -> str:
    if not success:
        if is_streaming and has_ttft:
            return (
                f"Request failed ({error_category}) after receiving the first chunk; "
                "SSE chunks may contain multiple tokens, and the trace ends at failure."
            )
        return (
            f"Request failed ({error_category}) before streaming completed; "
            "per-chunk timeline is unavailable or partial."
        )
    if not is_streaming:
        return (
            "Non-streaming response (is_streaming=False): only end-to-end latency is "
            "observable; streaming inter-chunk intervals are unavailable."
        )
    if not capture_chunks:
        return (
            "Detailed chunk timeline not retained (capture_chunks=False); "
            "summary ITL/max_chunk_gap_ms reflect SSE chunk arrival intervals, and "
            "each SSE chunk may contain multiple tokens rather than strict single-token timing."
        )
    if chunks_truncated:
        return (
            f"Chunk timeline truncated to {max_chunks_retained} of {total_chunks} chunks. "
            "SSE chunks may contain multiple tokens, so chunk gaps reflect chunk arrival "
            "rather than strict single-token timing."
        )
    return (
        "SSE chunks may contain multiple tokens, so chunk offsets and chunk gaps "
        "reflect SSE chunk arrival rather than strict single-token timing."
    )


def _compute_readonly_tpot_ms(output: OutputMetric) -> float | None:
    completion_tokens = int(getattr(output, "completion_tokens", 0) or 0)
    ttft_ms = float(getattr(output, "ttft_ms", 0.0) or 0.0)
    latency_ms = float(getattr(output, "latency_ms", 0.0) or 0.0)
    if completion_tokens <= 1 or ttft_ms <= 0.0:
        return None
    generation_time_ms = latency_ms - ttft_ms
    if generation_time_ms < 0.0:
        return None
    return round(generation_time_ms / (completion_tokens - 1), 3)


def build_request_event_from_metric(
    output: OutputMetric,
    *,
    run_id: str,
    request_id: str,
    load_point: str | None = None,
    round_num: int = 1,
    attempt: int = 1,
    case_id: str | None = None,
    role: str = "background",
    planned_at_mono: float | None = None,
    sent_at_mono: float | None = None,
    first_chunk_at_mono: float | None = None,
    finished_at_mono: float | None = None,
    ts_sent_unix: float | None = None,
    ts_finished_unix: float | None = None,
    capture_chunks: bool = False,
    max_chunks_retained: int = 256,
    seq: int | None = None,
    run_t0_mono: float | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Build a redacted request-level drilldown event dict without mutating ``output``."""
    meta = getattr(output, "_event_meta", None)
    meta_map = meta if isinstance(meta, Mapping) else {}

    eff_request_id = str(
        request_id
        or getattr(output, "_request_id", None)
        or meta_map.get("request_id")
        or ""
    )
    eff_load_point = (
        load_point if load_point is not None else meta_map.get("load_point")
    )
    eff_case_id = case_id if case_id is not None else meta_map.get("case_id")
    eff_session_id = (
        session_id if session_id is not None else meta_map.get("session_id")
    )
    eff_seq = seq if seq is not None else meta_map.get("seq")
    eff_t0_mono = (
        run_t0_mono if run_t0_mono is not None else meta_map.get("run_t0_mono")
    )

    planned_mono = (
        planned_at_mono
        if planned_at_mono is not None
        else meta_map.get("planned_at_mono")
    )
    sent_mono = (
        sent_at_mono
        if sent_at_mono is not None
        else getattr(output, "_t_sent_mono", None)
    )
    first_chunk_mono = (
        first_chunk_at_mono
        if first_chunk_at_mono is not None
        else getattr(output, "_t_first_chunk_mono", None)
    )
    finished_mono = (
        finished_at_mono
        if finished_at_mono is not None
        else getattr(output, "_t_end_mono", None)
    )
    sent_unix = (
        ts_sent_unix
        if ts_sent_unix is not None
        else getattr(output, "_ts_sent_unix", None)
    )
    finished_unix = (
        ts_finished_unix
        if ts_finished_unix is not None
        else getattr(output, "_ts_end_unix", None)
    )

    is_streaming = bool(getattr(output, "_is_streaming", True))
    success = bool(getattr(output, "success", False))
    http_status_raw = getattr(output, "_http_status", None)
    http_status = int(http_status_raw) if http_status_raw is not None else None

    queue_wait_ms: float | None = None
    if planned_mono is not None and sent_mono is not None:
        queue_wait_ms = _round_ms(
            max(0.0, (float(sent_mono) - float(planned_mono)) * 1000.0)
        )

    raw_latency_ms = float(getattr(output, "latency_ms", 0.0) or 0.0)
    if raw_latency_ms > 0.0 or success:
        e2e_ms: float | None = _round_ms(max(0.0, raw_latency_ms))
    elif sent_mono is not None and finished_mono is not None:
        e2e_ms = _round_ms(max(0.0, (float(finished_mono) - float(sent_mono)) * 1000.0))
    else:
        e2e_ms = None

    raw_ttft_ms = float(getattr(output, "ttft_ms", 0.0) or 0.0)
    if raw_ttft_ms > 0.0:
        ttft_ms: float | None = _round_ms(raw_ttft_ms)
    elif first_chunk_mono is not None and sent_mono is not None:
        ttft_ms = _round_ms(
            max(0.0, (float(first_chunk_mono) - float(sent_mono)) * 1000.0)
        )
    elif not is_streaming and success and e2e_ms is not None:
        ttft_ms = e2e_ms
    else:
        ttft_ms = None

    tpot_ms = _compute_readonly_tpot_ms(output) if success else None

    total_client_ms: float | None = None
    if planned_mono is not None and finished_mono is not None:
        total_client_ms = _round_ms(
            max(0.0, (float(finished_mono) - float(planned_mono)) * 1000.0)
        )
    elif queue_wait_ms is not None and e2e_ms is not None:
        total_client_ms = _round_ms(queue_wait_ms + e2e_ms)

    anchor_mono = eff_t0_mono
    if anchor_mono is None:
        anchor_mono = planned_mono if planned_mono is not None else sent_mono

    def _rel_offset(ts_mono: float | None) -> float | None:
        if ts_mono is None or anchor_mono is None:
            return None
        return _round_ms((float(ts_mono) - float(anchor_mono)) * 1000.0)

    planned_offset_ms = _rel_offset(planned_mono)
    sent_offset_ms = _rel_offset(sent_mono)
    first_chunk_offset_ms = _rel_offset(first_chunk_mono)
    finished_offset_ms = _rel_offset(finished_mono)

    raw_itl = [
        float(x)
        for x in (getattr(output, "itl_ms", None) or [])
        if math.isfinite(float(x))
    ]
    raw_offsets = [
        float(x)
        for x in (getattr(output, "_chunk_offsets_ms", None) or [])
        if math.isfinite(float(x))
    ]
    if not raw_offsets and is_streaming and ttft_ms is not None:
        # Reconstruct synthetic offsets when caller constructed OutputMetric directly.
        acc = ttft_ms
        raw_offsets = [round(acc, 3)]
        for gap in raw_itl:
            acc += max(0.0, gap)
            raw_offsets.append(round(acc, 3))

    if is_streaming:
        if raw_itl:
            max_chunk_gap_ms: float | None = _round_ms(max(raw_itl))
            mean_gap, (p95_gap,) = summarize_series(raw_itl, (95,))
            mean_chunk_gap_ms = _round_ms(mean_gap)
            p95_chunk_gap_ms = _round_ms(p95_gap)
        elif success and ttft_ms is not None:
            max_chunk_gap_ms = 0.0
            mean_chunk_gap_ms = 0.0
            p95_chunk_gap_ms = 0.0
        else:
            max_chunk_gap_ms = None
            mean_chunk_gap_ms = None
            p95_chunk_gap_ms = None
    else:
        max_chunk_gap_ms = None
        mean_chunk_gap_ms = None
        p95_chunk_gap_ms = None

    total_chunks = (
        len(raw_offsets)
        if raw_offsets
        else (1 + len(raw_itl) if (is_streaming and ttft_ms is not None) else 0)
    )
    retain_cap = max(0, int(max_chunks_retained))
    chunks_truncated = False
    retained_offsets: list[float] = []
    retained_gaps: list[float] = []
    if capture_chunks and is_streaming:
        if len(raw_offsets) > retain_cap:
            chunks_truncated = True
            retained_offsets = [_round_ms(v) or 0.0 for v in raw_offsets[:retain_cap]]
        else:
            retained_offsets = [_round_ms(v) or 0.0 for v in raw_offsets]

        gap_cap = max(0, retain_cap - 1) if retain_cap > 0 else 0
        if len(raw_itl) > gap_cap:
            chunks_truncated = True
            retained_gaps = [_round_ms(v) or 0.0 for v in raw_itl[:gap_cap]]
        else:
            retained_gaps = [_round_ms(v) or 0.0 for v in raw_itl]

    cached_tokens = int(getattr(output, "cached_tokens", 0) or 0)
    cache_tokens_known = bool(getattr(output, "_cache_tokens_known", False)) or (
        cached_tokens > 0
    )
    if cached_tokens > 0:
        cache_status = "hit"
    elif cache_tokens_known:
        cache_status = "miss"
    else:
        cache_status = "unknown"

    error_category = classify_error_category(output)
    error_message = (
        None
        if success
        else _sanitize_error_message(getattr(output, "error_message", None))
    )

    timeline_note = _build_timeline_note(
        success=success,
        error_category=error_category,
        is_streaming=is_streaming,
        capture_chunks=bool(capture_chunks),
        chunks_truncated=chunks_truncated,
        max_chunks_retained=retain_cap,
        total_chunks=total_chunks,
        has_ttft=ttft_ms is not None,
    )

    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": str(run_id),
        "request_id": eff_request_id,
        "seq": int(eff_seq) if eff_seq is not None else None,
        "load_point": str(eff_load_point) if eff_load_point is not None else None,
        "round_num": int(round_num),
        "attempt": int(attempt),
        "case_id": str(eff_case_id) if eff_case_id is not None else None,
        "session_id": str(eff_session_id) if eff_session_id is not None else None,
        "role": str(role or "background"),
        "is_streaming": is_streaming,
        "success": success,
        "http_status": http_status,
        "finish_reason": (
            str(output.finish_reason)
            if getattr(output, "finish_reason", None)
            else None
        ),
        "error_category": error_category,
        "error_message": error_message,
        "ts_sent_unix": _round_unix(sent_unix),
        "ts_finished_unix": _round_unix(finished_unix),
        "planned_offset_ms": planned_offset_ms,
        "sent_offset_ms": sent_offset_ms,
        "first_chunk_offset_ms": first_chunk_offset_ms,
        "finished_offset_ms": finished_offset_ms,
        "queue_wait_ms": queue_wait_ms,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "e2e_ms": e2e_ms,
        "total_client_ms": total_client_ms,
        "max_chunk_gap_ms": max_chunk_gap_ms,
        "p95_chunk_gap_ms": p95_chunk_gap_ms,
        "mean_chunk_gap_ms": mean_chunk_gap_ms,
        "prompt_tokens": int(getattr(output, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(output, "completion_tokens", 0) or 0),
        "reasoning_tokens": int(getattr(output, "reasoning_tokens", 0) or 0),
        "cached_tokens": cached_tokens,
        "cache_tokens_known": cache_tokens_known,
        "cache_status": cache_status,
        "cached_tokens_device": int(getattr(output, "cached_tokens_device", 0) or 0),
        "cached_tokens_host": int(getattr(output, "cached_tokens_host", 0) or 0),
        "cached_tokens_storage": int(getattr(output, "cached_tokens_storage", 0) or 0),
        "cached_tokens_storage_backend": (
            str(output.cached_tokens_storage_backend)
            if getattr(output, "cached_tokens_storage_backend", None)
            else None
        ),
        "chunk_count": total_chunks,
        "itl_count": len(raw_itl),
        "chunks_captured": bool(capture_chunks and is_streaming),
        "chunks_truncated": chunks_truncated,
        "chunk_offsets_ms": retained_offsets,
        "chunk_gaps_ms": retained_gaps,
        "timeline_note": timeline_note,
    }
    return sanitize_json_value(record)


class RequestEventCollector:
    """Thread-safe bounded in-memory + incremental JSONL request event collector."""

    def __init__(
        self,
        jsonl_path: Path | str | None = None,
        *,
        run_id: str,
        max_in_memory: int = 5000,
        capture_chunks: bool = False,
        max_chunks_retained: int = 256,
        max_file_bytes: int | None = None,
        run_t0_mono: float | None = None,
    ) -> None:
        if max_in_memory < 0:
            raise ValueError("max_in_memory must be >= 0")
        if max_file_bytes is not None and max_file_bytes < 0:
            raise ValueError("max_file_bytes must be >= 0")

        self.run_id = str(run_id)
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        self.max_in_memory = int(max_in_memory)
        self.capture_chunks = bool(capture_chunks)
        self.max_chunks_retained = max(0, int(max_chunks_retained))
        self.max_file_bytes = (
            int(max_file_bytes) if max_file_bytes is not None else None
        )

        self._lock = threading.Lock()
        self._events: collections.deque[dict[str, Any]] = collections.deque(
            maxlen=self.max_in_memory
        )
        self._seq = 0
        self._run_t0_mono = run_t0_mono
        self._total_recorded = 0
        self._in_memory_dropped = 0
        self._persisted_count = 0
        self._disk_dropped = 0
        self._bytes_written = 0
        self._success_count = 0
        self._failure_count = 0
        self._cache_status_counts: dict[str, int] = {
            "hit": 0,
            "miss": 0,
            "unknown": 0,
        }
        self._role_counts: dict[str, int] = {}
        self._error_category_counts: dict[str, int] = {}
        self._closed = False
        self._fh: Any = None

        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            if self.jsonl_path.exists():
                self._bytes_written = self.jsonl_path.stat().st_size
            self._fh = self.jsonl_path.open("a", encoding="utf-8")

    def __enter__(self) -> "RequestEventCollector":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def record(
        self,
        output_or_event: OutputMetric | Mapping[str, Any],
        *,
        request_id: str | None = None,
        load_point: str | None = None,
        round_num: int | None = None,
        attempt: int | None = None,
        case_id: str | None = None,
        role: str | None = None,
        planned_at_mono: float | None = None,
        sent_at_mono: float | None = None,
        first_chunk_at_mono: float | None = None,
        finished_at_mono: float | None = None,
        ts_sent_unix: float | None = None,
        ts_finished_unix: float | None = None,
        capture_chunks: bool | None = None,
        max_chunks_retained: int | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Record a request outcome or pre-built event into memory and JSONL."""
        with self._lock:
            self._seq += 1
            seq = self._seq

            if isinstance(output_or_event, Mapping):
                event = redact_secrets(dict(output_or_event))
                event.setdefault("schema_version", SCHEMA_VERSION)
                event.setdefault("run_id", self.run_id)
                if request_id is not None:
                    event["request_id"] = str(request_id)
                elif not event.get("request_id"):
                    event["request_id"] = f"{self.run_id}-req-{seq:06d}"
                if event.get("seq") is None:
                    event["seq"] = seq
                if not self.capture_chunks:
                    event["chunks_captured"] = False
                    event["chunk_offsets_ms"] = []
                    event["chunk_gaps_ms"] = []
                event = sanitize_json_value(event)
            else:
                meta = getattr(output_or_event, "_event_meta", None)
                meta_map = meta if isinstance(meta, Mapping) else {}
                eff_request_id = str(
                    request_id
                    or getattr(output_or_event, "_request_id", None)
                    or meta_map.get("request_id")
                    or f"req-{seq:06d}"
                )
                eff_planned = (
                    planned_at_mono
                    if planned_at_mono is not None
                    else meta_map.get("planned_at_mono")
                )
                eff_sent = (
                    sent_at_mono
                    if sent_at_mono is not None
                    else getattr(output_or_event, "_t_sent_mono", None)
                )
                if self._run_t0_mono is None:
                    candidate_t0 = meta_map.get("run_t0_mono")
                    if candidate_t0 is None:
                        candidate_t0 = (
                            eff_planned if eff_planned is not None else eff_sent
                        )
                    if candidate_t0 is not None:
                        self._run_t0_mono = float(candidate_t0)

                eff_round = (
                    round_num
                    if round_num is not None
                    else int(meta_map.get("round_num", meta_map.get("round", 1)) or 1)
                )
                eff_attempt = (
                    attempt
                    if attempt is not None
                    else int(meta_map.get("attempt", 1) or 1)
                )
                eff_role = (
                    role
                    if role is not None
                    else str(meta_map.get("role") or "background")
                )
                eff_load_point = (
                    load_point if load_point is not None else meta_map.get("load_point")
                )
                eff_case_id = (
                    case_id if case_id is not None else meta_map.get("case_id")
                )
                eff_session_id = (
                    session_id if session_id is not None else meta_map.get("session_id")
                )

                event = build_request_event_from_metric(
                    output_or_event,
                    run_id=self.run_id,
                    request_id=eff_request_id,
                    load_point=eff_load_point,
                    round_num=eff_round,
                    attempt=eff_attempt,
                    case_id=eff_case_id,
                    role=eff_role,
                    planned_at_mono=eff_planned,
                    sent_at_mono=eff_sent,
                    first_chunk_at_mono=first_chunk_at_mono,
                    finished_at_mono=finished_at_mono,
                    ts_sent_unix=ts_sent_unix,
                    ts_finished_unix=ts_finished_unix,
                    capture_chunks=(
                        self.capture_chunks
                        if capture_chunks is None
                        else bool(capture_chunks)
                    ),
                    max_chunks_retained=(
                        self.max_chunks_retained
                        if max_chunks_retained is None
                        else max(0, int(max_chunks_retained))
                    ),
                    seq=seq,
                    run_t0_mono=self._run_t0_mono,
                    session_id=eff_session_id,
                )

            self._total_recorded += 1
            if event.get("success"):
                self._success_count += 1
            else:
                self._failure_count += 1

            c_status = str(event.get("cache_status") or "unknown")
            self._cache_status_counts[c_status] = (
                self._cache_status_counts.get(c_status, 0) + 1
            )
            ev_role = str(event.get("role") or "background")
            self._role_counts[ev_role] = self._role_counts.get(ev_role, 0) + 1
            err_cat = str(event.get("error_category") or "none")
            self._error_category_counts[err_cat] = (
                self._error_category_counts.get(err_cat, 0) + 1
            )

            if self.max_in_memory > 0:
                if len(self._events) >= self.max_in_memory:
                    self._in_memory_dropped += 1
                self._events.append(event)
            else:
                self._in_memory_dropped += 1

            if self._fh is not None and not self._closed:
                line = (
                    json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
                line_bytes_len = len(line.encode("utf-8"))
                if (
                    self.max_file_bytes is not None
                    and self._bytes_written + line_bytes_len > self.max_file_bytes
                ):
                    self._disk_dropped += 1
                else:
                    self._fh.write(line)
                    self._fh.flush()
                    self._bytes_written += line_bytes_len
                    self._persisted_count += 1

            return event

    def make_core_callback(
        self,
        *,
        load_point: str | None = None,
        round_num: int | None = None,
        attempt: int | None = None,
        case_id: str | None = None,
        role: str | None = None,
    ) -> Callable[[OutputMetric], dict[str, Any]]:
        """Create an ``on_request_event(output)`` callback for ``performance.core.request_func``."""

        def _callback(output: OutputMetric) -> dict[str, Any]:
            meta = getattr(output, "_event_meta", None)
            meta_map = meta if isinstance(meta, Mapping) else {}
            return self.record(
                output,
                request_id=getattr(output, "_request_id", None)
                or meta_map.get("request_id"),
                load_point=meta_map.get("load_point", load_point),
                round_num=meta_map.get("round_num", meta_map.get("round", round_num)),
                attempt=meta_map.get("attempt", attempt),
                case_id=meta_map.get("case_id", case_id),
                role=meta_map.get("role", role),
                planned_at_mono=meta_map.get("planned_at_mono"),
                session_id=meta_map.get("session_id"),
            )

        return _callback

    def get_events(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._events)

    def flush(self) -> None:
        with self._lock:
            if self._fh is not None and not self._closed:
                self._fh.flush()

    def close(self) -> None:
        with self._lock:
            if self._fh is not None and not self._closed:
                try:
                    self._fh.flush()
                finally:
                    self._fh.close()
                    self._closed = True
            else:
                self._closed = True

    def stats_summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "run_id": self.run_id,
                "jsonl_path": str(self.jsonl_path) if self.jsonl_path else None,
                "capture_chunks": self.capture_chunks,
                "max_in_memory": self.max_in_memory,
                "max_file_bytes": self.max_file_bytes,
                "total_recorded": self._total_recorded,
                "in_memory_count": len(self._events),
                "in_memory_dropped": self._in_memory_dropped,
                "persisted_count": self._persisted_count,
                "disk_dropped": self._disk_dropped,
                "bytes_written": self._bytes_written,
                "success_count": self._success_count,
                "failure_count": self._failure_count,
                "cache_status_counts": dict(self._cache_status_counts),
                "role_counts": dict(self._role_counts),
                "error_category_counts": dict(self._error_category_counts),
            }


def load_request_events(
    source: Path | str | Sequence[Mapping[str, Any]] | RequestEventCollector,
) -> list[dict[str, Any]]:
    """Load request events from a JSONL path, a collector, or an in-memory sequence."""
    if isinstance(source, RequestEventCollector):
        summary = source.stats_summary()
        if (
            source.jsonl_path is not None
            and source.jsonl_path.exists()
            and summary["in_memory_dropped"] > 0
        ):
            source.flush()
            return load_request_events(source.jsonl_path)
        return source.get_events()

    if isinstance(source, (Path, str)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Request event file not found: {path}")
        events: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    events.append(parsed)
        return events

    return [dict(item) for item in source if isinstance(item, Mapping)]


def _summarize_metric_series(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    avg, (p50, p95) = summarize_series(values, (50, 95))
    if avg is None or p50 is None or p95 is None:
        return None
    return {
        "count": len(values),
        "mean": round(avg, 3),
        "p50": round(p50, 3),
        "p95": round(p95, 3),
        "max": round(max(values), 3),
    }


def _summarize_event_group(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    e2e_vals: list[float] = []
    ttft_vals: list[float] = []
    gap_vals: list[float] = []
    queue_vals: list[float] = []

    for ev in events:
        if (v := ev.get("e2e_ms")) is not None and math.isfinite(float(v)):
            e2e_vals.append(float(v))
        if (v := ev.get("ttft_ms")) is not None and math.isfinite(float(v)):
            ttft_vals.append(float(v))
        if (v := ev.get("max_chunk_gap_ms")) is not None and math.isfinite(float(v)):
            gap_vals.append(float(v))
        if (v := ev.get("queue_wait_ms")) is not None and math.isfinite(float(v)):
            queue_vals.append(float(v))

    def _p50_p95(vals: list[float]) -> tuple[float | None, float | None]:
        if not vals:
            return None, None
        p50, p95 = percentiles_value(vals, (50, 95))
        return (
            round(p50, 3) if p50 is not None else None,
            round(p95, 3) if p95 is not None else None,
        )

    e2e_p50, e2e_p95 = _p50_p95(e2e_vals)
    ttft_p50, ttft_p95 = _p50_p95(ttft_vals)
    gap_p50, gap_p95 = _p50_p95(gap_vals)
    queue_p50, queue_p95 = _p50_p95(queue_vals)

    return {
        "count": len(events),
        "e2e_ms_p50": e2e_p50,
        "e2e_ms_p95": e2e_p95,
        "ttft_ms_p50": ttft_p50,
        "ttft_ms_p95": ttft_p95,
        "max_chunk_gap_ms_p50": gap_p50,
        "max_chunk_gap_ms_p95": gap_p95,
        "queue_wait_ms_p50": queue_p50,
        "queue_wait_ms_p95": queue_p95,
        "e2e_ms": _summarize_metric_series(e2e_vals),
        "ttft_ms": _summarize_metric_series(ttft_vals),
        "max_chunk_gap_ms": _summarize_metric_series(gap_vals),
        "queue_wait_ms": _summarize_metric_series(queue_vals),
    }


def query_request_events(
    source: Path | str | Sequence[Mapping[str, Any]] | RequestEventCollector,
    *,
    sort_by: str = "e2e_ms",
    order: str = "desc",
    offset: int = 0,
    limit: int = 50,
    min_input_tokens: int | None = None,
    max_input_tokens: int | None = None,
    cache_status: str | None = None,
    success: bool | None = None,
    role: str | None = None,
    load_point: str | None = None,
    request_id: str | None = None,
    round_num: int | None = None,
    error_category: str | None = None,
) -> dict[str, Any]:
    """Filter, globally sort with deterministic tie-breaking, paginate, and summarize events."""
    if sort_by not in SORT_FIELDS:
        raise ValueError(
            f"Unsupported sort_by={sort_by!r}; expected one of {sorted(SORT_FIELDS)}"
        )
    normalized_order = str(order or "desc").strip().lower()
    if normalized_order not in {"desc", "asc"}:
        raise ValueError(f"Unsupported order={order!r}; expected 'desc' or 'asc'")
    if cache_status is not None and cache_status not in CACHE_STATUSES:
        raise ValueError(
            f"Unsupported cache_status={cache_status!r}; expected one of {sorted(CACHE_STATUSES)}"
        )

    eff_offset = max(0, int(offset))
    eff_limit = max(0, int(limit))
    events = load_request_events(source)

    matched: list[dict[str, Any]] = []
    for ev in events:
        if min_input_tokens is not None and int(ev.get("prompt_tokens") or 0) < int(
            min_input_tokens
        ):
            continue
        if max_input_tokens is not None and int(ev.get("prompt_tokens") or 0) > int(
            max_input_tokens
        ):
            continue
        if cache_status is not None and ev.get("cache_status") != cache_status:
            continue
        if success is not None and bool(ev.get("success")) is not bool(success):
            continue
        if role is not None and ev.get("role") != role:
            continue
        if load_point is not None and ev.get("load_point") != load_point:
            continue
        if request_id is not None and str(ev.get("request_id") or "") != str(
            request_id
        ):
            continue
        if round_num is not None and int(ev.get("round_num") or 0) != int(round_num):
            continue
        if error_category is not None and ev.get("error_category") != error_category:
            continue
        matched.append(ev)

    is_desc = normalized_order == "desc"

    def _sort_key(ev: Mapping[str, Any]) -> tuple[int, float, str, int]:
        raw_val = ev.get(sort_by)
        req_id_key = str(ev.get("request_id") or "")
        seq_key = int(ev.get("seq") or 0)
        if raw_val is None:
            return (1, 0.0, req_id_key, seq_key)
        fval = float(raw_val)
        if not math.isfinite(fval):
            return (1, 0.0, req_id_key, seq_key)
        return (0, -fval if is_desc else fval, req_id_key, seq_key)

    matched.sort(key=_sort_key)
    page_items = matched[eff_offset : eff_offset + eff_limit] if eff_limit > 0 else []

    by_cache: dict[str, list[dict[str, Any]]] = {
        "hit": [],
        "miss": [],
        "unknown": [],
    }
    by_success: dict[str, list[dict[str, Any]]] = {"true": [], "false": []}
    for ev in matched:
        c_key = str(ev.get("cache_status") or "unknown")
        if c_key not in by_cache:
            c_key = "unknown"
        by_cache[c_key].append(ev)
        s_key = "true" if ev.get("success") else "false"
        by_success[s_key].append(ev)

    return {
        "total_events": len(events),
        "total_matched": len(matched),
        "offset": eff_offset,
        "limit": eff_limit,
        "has_more": (eff_offset + len(page_items)) < len(matched),
        "sort_by": sort_by,
        "order": normalized_order,
        "items": page_items,
        "summary": _summarize_event_group(matched),
        "groups": {
            "cache_status": {
                key: _summarize_event_group(group_items)
                for key, group_items in by_cache.items()
            },
            "success": {
                key: _summarize_event_group(group_items)
                for key, group_items in by_success.items()
            },
        },
    }


def _extract_telemetry_ts(point: Mapping[str, Any]) -> float | None:
    for key in ("ts", "ts_unix", "timestamp"):
        raw = point.get(key)
        if raw is None:
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(val):
            return val
    return None


def align_telemetry_window(
    event: Mapping[str, Any],
    telemetry_points: Sequence[Mapping[str, Any]] | Iterable[Mapping[str, Any]] | None,
    *,
    max_clock_skew_s: float = 5.0,
    pad_s: float = 2.0,
    clock_skew_s: float | None = None,
) -> dict[str, Any]:
    """Align server telemetry samples to an event's ``[ts_sent_unix - pad_s, ts_finished_unix + pad_s]`` window."""
    raw_points = list(telemetry_points or [])
    ts_sent = event.get("ts_sent_unix")
    ts_finished = event.get("ts_finished_unix")

    if ts_sent is None or ts_finished is None:
        return {
            "alignment_status": "missing_telemetry",
            "message": (
                "Request event lacks Unix wall-clock anchors "
                "(ts_sent_unix / ts_finished_unix); telemetry alignment is unavailable."
            ),
            "window_start_unix": None,
            "window_end_unix": None,
            "pad_s": float(pad_s),
            "max_clock_skew_s": float(max_clock_skew_s),
            "sample_count": 0,
            "points": [],
            "summary": {},
        }

    t_sent = float(ts_sent)
    t_finished = max(t_sent, float(ts_finished))
    eff_pad = max(0.0, float(pad_s))
    win_start = t_sent - eff_pad
    win_end = t_finished + eff_pad

    timestamped: list[tuple[float, Mapping[str, Any]]] = []
    for pt in raw_points:
        if not isinstance(pt, Mapping):
            continue
        pt_ts = _extract_telemetry_ts(pt)
        if pt_ts is not None:
            timestamped.append((pt_ts, pt))

    if not timestamped:
        return {
            "alignment_status": "missing_telemetry",
            "message": (
                "No server telemetry samples with valid Unix timestamps were found "
                "for this run."
            ),
            "window_start_unix": round(win_start, 6),
            "window_end_unix": round(win_end, 6),
            "pad_s": eff_pad,
            "max_clock_skew_s": float(max_clock_skew_s),
            "sample_count": 0,
            "points": [],
            "summary": {},
        }

    timestamped.sort(key=lambda pair: pair[0])
    tel_min = timestamped[0][0]
    tel_max = timestamped[-1][0]

    matched_points: list[dict[str, Any]] = []
    explicit_skew: float | None = (
        float(clock_skew_s)
        if clock_skew_s is not None
        else (
            float(event["clock_skew_s"])
            if event.get("clock_skew_s") is not None
            else None
        )
    )
    for pt_ts, pt in timestamped:
        if explicit_skew is None and pt.get("clock_skew_s") is not None:
            try:
                explicit_skew = float(pt["clock_skew_s"])
            except (TypeError, ValueError):
                pass
        if win_start <= pt_ts <= win_end:
            copied = dict(pt)
            copied["ts"] = round(pt_ts, 6)
            copied["t_rel_ms"] = round((pt_ts - t_sent) * 1000.0, 3)
            matched_points.append(sanitize_json_value(copied))

    if explicit_skew is not None and abs(explicit_skew) > max_clock_skew_s:
        return {
            "alignment_status": "clock_skew_warning",
            "message": (
                f"Detected wall-clock skew of {explicit_skew:+.2f}s between client and "
                f"telemetry clocks (exceeds threshold {max_clock_skew_s:.2f}s); "
                "aligned telemetry samples may be shifted."
            ),
            "window_start_unix": round(win_start, 6),
            "window_end_unix": round(win_end, 6),
            "pad_s": eff_pad,
            "max_clock_skew_s": float(max_clock_skew_s),
            "observed_offset_s": round(explicit_skew, 3),
            "sample_count": len(matched_points),
            "points": matched_points,
            "summary": _summarize_aligned_telemetry(matched_points),
        }

    if matched_points:
        return {
            "alignment_status": "aligned",
            "message": (
                f"Aligned {len(matched_points)} server telemetry sample(s) within "
                f"[{win_start:.3f}, {win_end:.3f}]."
            ),
            "window_start_unix": round(win_start, 6),
            "window_end_unix": round(win_end, 6),
            "pad_s": eff_pad,
            "max_clock_skew_s": float(max_clock_skew_s),
            "sample_count": len(matched_points),
            "points": matched_points,
            "summary": _summarize_aligned_telemetry(matched_points),
        }

    gap_s = max(0.0, win_start - tel_max, tel_min - win_end)
    if gap_s > float(max_clock_skew_s):
        direction = "after" if win_start > tel_max else "before"
        return {
            "alignment_status": "clock_skew_warning",
            "message": (
                f"Request window is {gap_s:.2f}s {direction} available telemetry range "
                f"[{tel_min:.3f}, {tel_max:.3f}] (exceeds max_clock_skew_s={max_clock_skew_s:.2f}s); "
                "check client/server wall-clock synchronization or telemetry coverage."
            ),
            "window_start_unix": round(win_start, 6),
            "window_end_unix": round(win_end, 6),
            "pad_s": eff_pad,
            "max_clock_skew_s": float(max_clock_skew_s),
            "observed_offset_s": round(gap_s, 3),
            "sample_count": 0,
            "points": [],
            "summary": {},
        }

    return {
        "alignment_status": "missing_telemetry",
        "message": (
            f"No telemetry samples fell within [{win_start:.3f}, {win_end:.3f}] "
            f"(telemetry span [{tel_min:.3f}, {tel_max:.3f}]); server scrape may have lagged or dropped."
        ),
        "window_start_unix": round(win_start, 6),
        "window_end_unix": round(win_end, 6),
        "pad_s": eff_pad,
        "max_clock_skew_s": float(max_clock_skew_s),
        "sample_count": 0,
        "points": [],
        "summary": {},
    }


def _summarize_aligned_telemetry(points: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not points:
        return {}
    summary: dict[str, Any] = {}
    kv_vals = [
        float(p["kv_cache_pct"])
        for p in points
        if isinstance(p.get("kv_cache_pct"), (int, float))
    ]
    run_vals = [
        int(p["running_reqs"])
        for p in points
        if isinstance(p.get("running_reqs"), (int, float))
    ]
    wait_vals = [
        int(p["waiting_reqs"])
        for p in points
        if isinstance(p.get("waiting_reqs"), (int, float))
    ]
    tps_vals = [
        float(p["gen_throughput_tps"])
        for p in points
        if isinstance(p.get("gen_throughput_tps"), (int, float))
    ]
    if kv_vals:
        summary["kv_cache_pct_peak"] = round(max(kv_vals), 2)
        summary["kv_cache_pct_mean"] = round(sum(kv_vals) / len(kv_vals), 2)
    if run_vals:
        summary["running_reqs_max"] = max(run_vals)
    if wait_vals:
        summary["waiting_reqs_max"] = max(wait_vals)
    if tps_vals:
        summary["gen_throughput_tps_mean"] = round(sum(tps_vals) / len(tps_vals), 2)
    return summary


def get_request_event_detail(
    source: Path | str | Sequence[Mapping[str, Any]] | RequestEventCollector,
    request_id: str,
    *,
    telemetry_points: Sequence[Mapping[str, Any]] | None = None,
    max_clock_skew_s: float = 5.0,
    pad_s: float = 2.0,
) -> dict[str, Any] | None:
    """Return full drilldown detail, phase breakdown, chunk timeline, and aligned telemetry for one request."""
    events = load_request_events(source)
    target: dict[str, Any] | None = None
    for ev in events:
        if str(ev.get("request_id") or "") == str(request_id):
            target = dict(ev)
            break
    if target is None:
        return None

    is_streaming = bool(target.get("is_streaming", True))
    success = bool(target.get("success", False))
    chunks_captured = bool(target.get("chunks_captured", False))
    chunks_truncated = bool(target.get("chunks_truncated", False))
    offsets = list(target.get("chunk_offsets_ms") or [])
    gaps = list(target.get("chunk_gaps_ms") or [])

    if not target.get("timeline_note"):
        target["timeline_note"] = _build_timeline_note(
            success=success,
            error_category=str(target.get("error_category") or "none"),
            is_streaming=is_streaming,
            capture_chunks=chunks_captured,
            chunks_truncated=chunks_truncated,
            max_chunks_retained=len(offsets),
            total_chunks=int(target.get("chunk_count") or len(offsets)),
            has_ttft=target.get("ttft_ms") is not None,
        )

    e2e_ms = target.get("e2e_ms")
    ttft_ms = target.get("ttft_ms")
    decode_ms: float | None = None
    if is_streaming and e2e_ms is not None and ttft_ms is not None:
        decode_ms = _round_ms(max(0.0, float(e2e_ms) - float(ttft_ms)))

    telemetry = align_telemetry_window(
        target,
        telemetry_points,
        max_clock_skew_s=max_clock_skew_s,
        pad_s=pad_s,
    )

    detail = dict(target)
    detail["phases"] = {
        "queue_wait_ms": target.get("queue_wait_ms"),
        "ttft_ms": ttft_ms,
        "decode_ms": decode_ms,
        "e2e_ms": e2e_ms,
        "total_client_ms": target.get("total_client_ms"),
        "max_chunk_gap_ms": target.get("max_chunk_gap_ms"),
        "p95_chunk_gap_ms": target.get("p95_chunk_gap_ms"),
        "mean_chunk_gap_ms": target.get("mean_chunk_gap_ms"),
    }
    detail["chunk_timeline"] = {
        "captured": chunks_captured,
        "truncated": chunks_truncated,
        "chunk_count": int(target.get("chunk_count") or len(offsets)),
        "offsets_ms": offsets,
        "gaps_ms": gaps,
        "note": target["timeline_note"],
    }
    detail["telemetry"] = telemetry
    return detail
