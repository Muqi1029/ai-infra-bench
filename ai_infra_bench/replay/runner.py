"""Monotonic-clock trace replay scheduler, timing capture, and summary metrics."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import time
import uuid
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence

from ai_infra_bench.monitor.sanitize import (
    redact_log_text,
    redact_secrets,
    sanitize_json_value,
)
from ai_infra_bench.performance.stats import compute_stat_summary
from ai_infra_bench.performance.struct import OutputMetric
from ai_infra_bench.replay.schema import (
    INTERNAL_TRACE_KEYS,
    ReplayConfigError,
    TracePreparationResult,
    TraceRecord,
    load_and_prepare_trace,
    validate_replay_params,
)
from ai_infra_bench.utils.client import BENCH_AIOHTTP_TIMEOUT_SECONDS
from ai_infra_bench.utils.req import (
    api_url,
    compute_execution_status,
    parse_override_payload,
    prepare_payload,
    sanitize_url,
)
from ai_infra_bench.utils.table import summarize_series

logger = logging.getLogger(__name__)

_TRANSPORT_ERROR_PREFIXES = (
    "ClientError",
    "ClientConnectorError",
    "ClientConnectionError",
    "ClientOSError",
    "ClientPayloadError",
    "ServerDisconnectedError",
    "ServerTimeoutError",
    "ConnectionError",
    "ConnectionRefusedError",
    "ConnectionResetError",
    "BrokenPipeError",
    "TimeoutError",
    "OSError",
)


def _create_bench_client_session(*args: Any, **kwargs: Any):
    from ai_infra_bench.utils.client import (
        _create_bench_client_session as _create_session,
    )

    return _create_session(*args, **kwargs)


async def request_func(*args: Any, **kwargs: Any) -> OutputMetric:
    from ai_infra_bench.performance.core import request_func as _request_func

    return await _request_func(*args, **kwargs)


def _filter_request_kwargs(
    fn: Any, candidate_kwargs: Mapping[str, Any]
) -> Dict[str, Any]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(candidate_kwargs)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(candidate_kwargs)
    return {k: v for k, v in candidate_kwargs.items() if k in params}


def _build_wire_payload(
    payload: Mapping[str, Any],
    *,
    model: str | None,
    override_payload: Mapping[str, Any] | str | None,
    preserve_stream_mode: bool,
) -> Dict[str, Any]:
    cleaned = redact_secrets(
        {str(k): v for k, v in payload.items() if str(k) not in INTERNAL_TRACE_KEYS}
    )
    if not isinstance(cleaned, dict):
        cleaned = {}
    stream_arg: bool | None = True if not preserve_stream_mode else None
    prepared = prepare_payload(
        cleaned,
        model=model,
        override_payload=override_payload,
        stream=stream_arg,
    )
    # Strip any internal/secret keys that might have come from override_payload.
    sanitized = redact_secrets(
        {str(k): v for k, v in prepared.items() if str(k) not in INTERNAL_TRACE_KEYS}
    )
    return sanitized if isinstance(sanitized, dict) else {}


def _endpoint_for_payload(base_url: str, payload: Mapping[str, Any]) -> str:
    if "prompt" in payload and "messages" not in payload:
        return api_url(base_url, "/v1/completions")
    return api_url(base_url, "/v1/chat/completions")


def _is_transport_error(output: OutputMetric) -> bool:
    if output.success:
        return False
    if getattr(output, "_http_status", None) is None:
        return True
    err = (output.error_message or "").strip()
    return any(err.startswith(prefix) for prefix in _TRANSPORT_ERROR_PREFIXES)


def _extract_cache_info(output: OutputMetric) -> tuple[int | None, str]:
    if not output.success:
        return None, "unknown"
    known = bool(getattr(output, "_cache_tokens_known", False)) or (
        output.cached_tokens > 0
        or output.cached_tokens_device > 0
        or output.cached_tokens_host > 0
        or output.cached_tokens_storage > 0
    )
    if not known:
        return None, "unknown"
    cached = int(output.cached_tokens)
    return cached, ("hit" if cached > 0 else "miss")


def _round_series_summary(
    values: Sequence[float | int], *, digits: int = 3
) -> Dict[str, float] | None:
    if not values:
        return None
    avg, (p50, p95, p99) = summarize_series(values, (50, 95, 99))
    if avg is None or p50 is None or p95 is None or p99 is None:
        return None
    return {
        "count": len(values),
        "mean": round(avg, digits),
        "p50": round(p50, digits),
        "p95": round(p95, digits),
        "p99": round(p99, digits),
        "min": round(float(min(values)), digits),
        "max": round(float(max(values)), digits),
    }


@dataclass
class ReplayResult:
    """Complete result of a timestamped trace replay run."""

    run_id: str
    status: str
    passed: bool | None
    exit_code: int
    events: List[Dict[str, Any]]
    summary: Dict[str, Any]
    warnings: List[str] = field(default_factory=list)
    artifacts: Dict[str, Any] = field(default_factory=dict)


def summarize_replay(
    *,
    run_id: str,
    prep: TracePreparationResult,
    events: Sequence[Dict[str, Any]],
    outputs: Sequence[OutputMetric],
    peak_inflight: int,
    t0_mono: float,
    t_end_mono: float,
    speed: float,
    max_concurrency: int | None,
    preserve_stream_mode: bool,
    base_url: str,
    model: str | None,
    label: str | None = None,
    max_failure_rate: float | None = None,
) -> tuple[Dict[str, Any], str, bool | None, int]:
    """Compute replay summary metrics, execution status, tri-state passed, and exit code."""
    total = len(events)
    succeeded = sum(1 for ev in events if ev["success"])
    failed = total - succeeded
    transport_failures = sum(1 for out in outputs if _is_transport_error(out))
    http_failures = failed - transport_failures

    status = compute_execution_status(total, succeeded, failed)

    failure_rate = (failed / total) if total > 0 else 1.0
    passed: bool | None = None
    if total <= 0 or succeeded <= 0 or transport_failures > 0:
        exit_code = 2
        passed = None
    elif failed > 0:
        if max_failure_rate is not None:
            if failure_rate > max_failure_rate:
                passed = False
                exit_code = 1
            else:
                passed = None
                exit_code = 0
        else:
            passed = None
            exit_code = 2
    else:
        passed = True if max_failure_rate is not None else None
        exit_code = 0

    planned_offsets = [float(ev["planned_offset_ms"]) for ev in events]
    sent_offsets = [float(ev["sent_offset_ms"]) for ev in events]
    lags = [float(ev["queue_wait_ms"]) for ev in events]
    drifts = [
        float(ev["sent_offset_ms"]) - float(ev["planned_offset_ms"]) for ev in events
    ]

    planned_span_s = (
        (max(planned_offsets) - min(planned_offsets)) / 1000.0
        if len(planned_offsets) >= 2
        else 0.0
    )
    actual_arrival_span_s = (
        (max(sent_offsets) - min(sent_offsets)) / 1000.0
        if len(sent_offsets) >= 2
        else 0.0
    )
    total_elapsed_s = max(0.0, t_end_mono - t0_mono)

    target_arrival_rate_rps = (
        round((total - 1) / planned_span_s, 4)
        if planned_span_s > 0.0 and total >= 2
        else None
    )
    actual_arrival_rate_rps = (
        round((total - 1) / actual_arrival_span_s, 4)
        if actual_arrival_span_s > 0.0 and total >= 2
        else None
    )
    completed_throughput_rps = (
        round(succeeded / total_elapsed_s, 4) if total_elapsed_s > 0.0 else None
    )

    request_type_breakdown: Dict[str, Dict[str, int]] = {}
    for ev in events:
        rtype = str(ev.get("request_type") or "chat")
        bucket = request_type_breakdown.setdefault(
            rtype, {"total": 0, "succeeded": 0, "failed": 0}
        )
        bucket["total"] += 1
        if ev["success"]:
            bucket["succeeded"] += 1
        else:
            bucket["failed"] += 1

    succ_events = [ev for ev in events if ev["success"]]
    prompt_tokens = [
        int(ev["prompt_tokens"])
        for ev in succ_events
        if ev.get("prompt_tokens") is not None
    ]
    completion_tokens = [
        int(ev["completion_tokens"])
        for ev in succ_events
        if ev.get("completion_tokens") is not None
    ]
    ttft_values = [
        float(ev["ttft_ms"]) for ev in succ_events if ev.get("ttft_ms") is not None
    ]
    e2e_values = [float(ev["e2e_ms"]) for ev in succ_events]
    itl_values = [
        float(x) for ev in succ_events for x in (ev.get("itl_chunk_ms") or [])
    ]

    cache_hit = sum(1 for ev in events if ev.get("cache_status") == "hit")
    cache_miss = sum(1 for ev in events if ev.get("cache_status") == "miss")
    cache_unknown = sum(1 for ev in events if ev.get("cache_status") == "unknown")
    known_cache_count = cache_hit + cache_miss
    known_cached_tokens = [
        int(ev["cached_tokens"]) for ev in events if ev.get("cached_tokens") is not None
    ]

    summary: Dict[str, Any] = {
        "run_id": run_id,
        "label": label,
        "status": status,
        "passed": passed,
        "exit_code": exit_code,
        "total_requests": total,
        "successful_requests": succeeded,
        "failed_requests": failed,
        "transport_failures": transport_failures,
        "http_failures": http_failures,
        "failure_rate": round(failure_rate, 6),
        "max_failure_rate": max_failure_rate,
        "peak_inflight_concurrency": peak_inflight,
        "duration_s": round(total_elapsed_s, 6),
        "planned_span_s": round(planned_span_s, 6),
        "actual_arrival_span_s": round(actual_arrival_span_s, 6),
        "target_arrival_rate_rps": target_arrival_rate_rps,
        "actual_arrival_rate_rps": actual_arrival_rate_rps,
        "completed_throughput_rps": completed_throughput_rps,
        "schedule_lag_ms": _round_series_summary(lags)
        or {
            "count": 0,
            "mean": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "min": 0.0,
            "max": 0.0,
        },
        "schedule_drift_ms": _round_series_summary(drifts)
        or {
            "count": 0,
            "mean": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "min": 0.0,
            "max": 0.0,
        },
        "request_type_breakdown": request_type_breakdown,
        "token_distributions": {
            "prompt_tokens": _round_series_summary(prompt_tokens, digits=2),
            "completion_tokens": _round_series_summary(completion_tokens, digits=2),
            "total_prompt_tokens": sum(prompt_tokens),
            "total_completion_tokens": sum(completion_tokens),
        },
        "latency_distributions": {
            "ttft_ms": compute_stat_summary(ttft_values) if ttft_values else None,
            "e2e_ms": compute_stat_summary(e2e_values) if e2e_values else None,
            "itl_chunk_ms": compute_stat_summary(itl_values) if itl_values else None,
        },
        "cache_distribution": {
            "hit": cache_hit,
            "miss": cache_miss,
            "unknown": cache_unknown,
            "known_count": known_cache_count,
            "hit_rate_known_pct": (
                round(100.0 * cache_hit / known_cache_count, 2)
                if known_cache_count > 0
                else None
            ),
            "total_cached_tokens": (
                sum(known_cached_tokens) if known_cache_count > 0 else None
            ),
        },
        "metadata": {
            **prep.summary,
            "speed": float(speed),
            "max_concurrency": max_concurrency,
            "preserve_stream_mode": bool(preserve_stream_mode),
            "base_url": sanitize_url(base_url),
            "model": model,
        },
    }
    return sanitize_json_value(summary), status, passed, exit_code


def _write_replay_artifacts(
    result_dir: str | Path,
    *,
    run_id: str,
    events: Sequence[Dict[str, Any]],
    summary: Dict[str, Any],
) -> Dict[str, Any]:
    root = Path(result_dir)
    details_dir = root / "details"
    details_dir.mkdir(parents=True, exist_ok=True)

    events_relpath = Path("details") / f"replay-{run_id}.events.jsonl"
    events_path = root / events_relpath
    hasher = hashlib.sha256()
    with events_path.open("w", encoding="utf-8") as handle:
        for ev in events:
            line = json.dumps(sanitize_json_value(ev), ensure_ascii=False) + "\n"
            handle.write(line)
            hasher.update(line.encode("utf-8"))

    details_digest = "sha256:" + hasher.hexdigest()[:16]
    summary_with_refs = dict(summary)
    summary_with_refs["details"] = {
        "events_path": events_relpath.as_posix(),
        "events_digest": details_digest,
        "event_count": len(events),
    }

    summary_path = root / "replay_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(
            sanitize_json_value(summary_with_refs),
            handle,
            ensure_ascii=False,
            indent=2,
        )

    return {
        "result_dir": str(root),
        "summary_path": str(summary_path),
        "events_path": str(events_path),
        "events_relpath": events_relpath.as_posix(),
        "events_digest": details_digest,
    }


async def run_replay(
    *,
    trace_path: str | Path | None = None,
    prepared: TracePreparationResult | None = None,
    lines: Sequence[str] | None = None,
    base_url: str = "http://127.0.0.1:30000",
    model: str | None = None,
    api_key: str | None = None,
    override_payload: str | Mapping[str, Any] | None = None,
    speed: float = 1.0,
    max_concurrency: int | None = 32,
    start_ms: float | None = None,
    end_ms: float | None = None,
    request_types: Sequence[str] | str | None = None,
    sample_count: int | None = None,
    sample_ratio: float | None = None,
    seed: int = 42,
    redact_fields: Sequence[str] | str | None = None,
    preserve_stream_mode: bool = True,
    request_timeout: float = BENCH_AIOHTTP_TIMEOUT_SECONDS,
    max_failure_rate: float | None = None,
    result_dir: str | Path | None = None,
    label: str | None = None,
    run_id: str | None = None,
    event_callback: Callable[[Dict[str, Any]], Any] | None = None,
    on_request_event: Callable[[OutputMetric], Any] | None = None,
    client_session: Any = None,
    _monotonic: Callable[[], float] | None = None,
    _sleep: Callable[[float], Awaitable[None]] | None = None,
) -> ReplayResult:
    """Replay a validated timestamped trace using a monotonic-clock scheduler."""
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

    parsed_override: Mapping[str, Any] | None = None
    if isinstance(override_payload, str):
        parsed_override = parse_override_payload(override_payload)
    elif isinstance(override_payload, Mapping):
        parsed_override = dict(override_payload)

    prep = prepared
    if prep is None:
        prep = load_and_prepare_trace(
            trace_path=trace_path,
            lines=lines,
            speed=speed,
            max_concurrency=max_concurrency,
            start_ms=start_ms,
            end_ms=end_ms,
            request_types=request_types,
            sample_count=sample_count,
            sample_ratio=sample_ratio,
            seed=seed,
            redact_fields=redact_fields,
            request_timeout=request_timeout,
            max_failure_rate=max_failure_rate,
        )

    active_run_id = run_id or uuid.uuid4().hex[:12]
    monotonic_fn = _monotonic or time.monotonic
    sleep_fn = _sleep or asyncio.sleep
    extra_secrets = [api_key] if api_key else []
    records = prep.records

    if not records:
        t_now = monotonic_fn()
        summary, status, passed, exit_code = summarize_replay(
            run_id=active_run_id,
            prep=prep,
            events=[],
            outputs=[],
            peak_inflight=0,
            t0_mono=t_now,
            t_end_mono=t_now,
            speed=speed,
            max_concurrency=max_concurrency,
            preserve_stream_mode=preserve_stream_mode,
            base_url=base_url,
            model=model,
            label=label,
            max_failure_rate=max_failure_rate,
        )
        warnings = list(prep.warnings)
        warnings.append("No trace records matched the configured filters/trace file.")
        artifacts: Dict[str, Any] = {}
        if result_dir is not None:
            artifacts = _write_replay_artifacts(
                result_dir, run_id=active_run_id, events=[], summary=summary
            )
        return ReplayResult(
            run_id=active_run_id,
            status=status,
            passed=passed,
            exit_code=exit_code,
            events=[],
            summary=summary,
            warnings=warnings,
            artifacts=artifacts,
        )

    global_sem = (
        asyncio.Semaphore(max_concurrency) if max_concurrency is not None else None
    )
    session_last_event: Dict[str, asyncio.Event] = {}
    events: List[Optional[Dict[str, Any]]] = [None] * len(records)
    outputs: List[Optional[OutputMetric]] = [None] * len(records)
    inflight = 0
    peak_inflight = 0
    t0_mono = monotonic_fn()

    async def _execute_record(
        idx: int,
        rec: TraceRecord,
        session: Any,
        planned_at_mono: float,
        prev_done: asyncio.Event | None,
        my_done: asyncio.Event | None,
    ) -> None:
        nonlocal inflight, peak_inflight
        request_id = f"{active_run_id}-{idx:06d}"
        sent_at_mono = planned_at_mono
        finished_at_mono = planned_at_mono
        wire_payload: Dict[str, Any] = {}
        output: OutputMetric | None = None

        try:
            if prev_done is not None:
                await prev_done.wait()

            async with global_sem or nullcontext():
                sent_at_mono = monotonic_fn()
                inflight += 1
                if inflight > peak_inflight:
                    peak_inflight = inflight
                try:
                    wire_payload = _build_wire_payload(
                        rec.payload,
                        model=model,
                        override_payload=parsed_override,
                        preserve_stream_mode=preserve_stream_mode,
                    )
                    req_url = _endpoint_for_payload(base_url, wire_payload)
                    event_meta = {
                        "run_id": active_run_id,
                        "request_id": request_id,
                        "session_id": rec.session_id,
                        "line_no": rec.line_no,
                        "ts_ms": rec.ts_ms,
                        "role": "replay",
                        "request_type": rec.request_type,
                        "planned_at_mono": planned_at_mono,
                        "planned_offset_ms": rec.planned_offset_ms,
                    }
                    call_kwargs = _filter_request_kwargs(
                        request_func,
                        {
                            "preserve_stream_mode": preserve_stream_mode,
                            "on_request_event": on_request_event,
                            "event_meta": event_meta,
                        },
                    )
                    output = await request_func(
                        session, req_url, wire_payload, **call_kwargs
                    )
                except Exception as exc:
                    detail = (
                        f"{type(exc).__name__}: {exc}"
                        if str(exc)
                        else type(exc).__name__
                    )
                    output = OutputMetric(
                        payload=wire_payload or dict(rec.payload),
                        success=False,
                        error_message=detail,
                    )
                    output._is_streaming = bool(
                        wire_payload.get("stream", True) is not False
                    )
                finally:
                    inflight -= 1
                    finished_at_mono = monotonic_fn()
        finally:
            if my_done is not None:
                my_done.set()

        if output is None:
            output = OutputMetric(
                payload=wire_payload or dict(rec.payload),
                success=False,
                error_message="Replay task aborted before execution",
            )

        outputs[idx] = output
        sent_offset_ms = (sent_at_mono - t0_mono) * 1000.0
        queue_wait_ms = max(0.0, (sent_at_mono - planned_at_mono) * 1000.0)
        mono_e2e_ms = max(0.0, (finished_at_mono - sent_at_mono) * 1000.0)
        e2e_ms = (
            mono_e2e_ms
            if mono_e2e_ms > 0.0 or output.latency_ms <= 0.0
            else float(output.latency_ms)
        )
        is_streaming = bool(
            getattr(
                output, "_is_streaming", wire_payload.get("stream", True) is not False
            )
        )
        if output.success:
            if output.ttft_ms > 0.0:
                ttft_ms: float | None = round(float(output.ttft_ms), 3)
            elif not is_streaming:
                ttft_ms = round(e2e_ms, 3)
            else:
                ttft_ms = None
        else:
            ttft_ms = None

        cached_tokens, cache_status = _extract_cache_info(output)
        safe_error = (
            redact_log_text(str(output.error_message), extra_secrets)
            if output.error_message
            else None
        )

        event_dict: Dict[str, Any] = {
            "run_id": active_run_id,
            "request_id": request_id,
            "session_id": rec.session_id,
            "line_no": rec.line_no,
            "ts_ms": rec.ts_ms,
            "role": "replay",
            "request_type": rec.request_type,
            "planned_at_mono": round(planned_at_mono, 6),
            "sent_at_mono": round(sent_at_mono, 6),
            "finished_at_mono": round(finished_at_mono, 6),
            "planned_offset_ms": round(rec.planned_offset_ms, 3),
            "sent_offset_ms": round(sent_offset_ms, 3),
            "queue_wait_ms": round(queue_wait_ms, 3),
            "ttft_ms": ttft_ms,
            "e2e_ms": round(e2e_ms, 3),
            "itl_chunk_ms": [round(float(x), 3) for x in output.itl_ms],
            "is_streaming": is_streaming,
            "prompt_tokens": (
                int(output.prompt_tokens)
                if output.success or output.prompt_tokens > 0
                else None
            ),
            "completion_tokens": (
                int(output.completion_tokens)
                if output.success or output.completion_tokens > 0
                else None
            ),
            "cached_tokens": cached_tokens,
            "cache_status": cache_status,
            "success": bool(output.success),
            "error_message": safe_error,
        }
        events[idx] = event_dict
        if callable(event_callback):
            try:
                maybe_coro = event_callback(event_dict)
                if inspect.isawaitable(maybe_coro):
                    await maybe_coro
            except Exception:
                logger.debug("replay event_callback failed", exc_info=True)

    async def _run_with_session(session: Any) -> None:
        tasks: List[asyncio.Task[Any]] = []
        try:
            for idx, rec in enumerate(records):
                planned_at_mono = t0_mono + rec.planned_offset_ms / 1000.0
                delay_s = planned_at_mono - monotonic_fn()
                if delay_s > 0.0:
                    await sleep_fn(delay_s)

                if rec.session_id is not None:
                    prev_done = session_last_event.get(rec.session_id)
                    my_done = asyncio.Event()
                    session_last_event[rec.session_id] = my_done
                else:
                    prev_done = None
                    my_done = None

                task = asyncio.create_task(
                    _execute_record(
                        idx, rec, session, planned_at_mono, prev_done, my_done
                    )
                )
                tasks.append(task)

            if tasks:
                await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

    if client_session is not None:
        await _run_with_session(client_session)
    else:
        async with _create_bench_client_session(
            max_concurrency, api_key, request_timeout
        ) as session:
            await _run_with_session(session)

    t_end_mono = monotonic_fn()
    final_events = [ev for ev in events if ev is not None]
    final_outputs = [out for out in outputs if out is not None]

    summary, status, passed, exit_code = summarize_replay(
        run_id=active_run_id,
        prep=prep,
        events=final_events,
        outputs=final_outputs,
        peak_inflight=peak_inflight,
        t0_mono=t0_mono,
        t_end_mono=t_end_mono,
        speed=speed,
        max_concurrency=max_concurrency,
        preserve_stream_mode=preserve_stream_mode,
        base_url=base_url,
        model=model,
        label=label,
        max_failure_rate=max_failure_rate,
    )

    artifacts: Dict[str, Any] = {}
    if result_dir is not None:
        artifacts = _write_replay_artifacts(
            result_dir, run_id=active_run_id, events=final_events, summary=summary
        )

    return ReplayResult(
        run_id=active_run_id,
        status=status,
        passed=passed,
        exit_code=exit_code,
        events=final_events,
        summary=summary,
        warnings=list(prep.warnings),
        artifacts=artifacts,
    )
