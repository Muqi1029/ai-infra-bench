"""Async soak execution engine supporting fixed QPS and A05 replay modes (Task A06)."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import time
import urllib.error
import urllib.request
import uuid
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence

from ai_infra_bench.monitor.sanitize import (
    redact_log_text,
    redact_secrets,
    sanitize_json_value,
)
from ai_infra_bench.monitor.telemetry import opener_for_url
from ai_infra_bench.performance.request_events import RequestEventCollector
from ai_infra_bench.performance.struct import OutputMetric
from ai_infra_bench.replay.schema import (
    INTERNAL_TRACE_KEYS,
    ReplayConfigError,
    TracePreparationResult,
    TraceRecord,
    TraceValidationError,
    load_and_prepare_trace,
    validate_replay_params,
)
from ai_infra_bench.soak.windowing import (
    UNKNOWN,
    SoakConfigError,
    WindowAggregator,
    evaluate_soak_windows,
    normalize_telemetry_sample,
    parse_duration_seconds,
    parse_soak_prometheus_text,
)
from ai_infra_bench.utils.client import _create_bench_client_session
from ai_infra_bench.utils.io import read_requests, resolve_payload_files
from ai_infra_bench.utils.req import (
    api_url,
    parse_override_payload,
    prepare_payload,
    sanitize_sampling_params,
    sanitize_url,
)
from ai_infra_bench.version import __version__


@dataclass
class SoakConfig:
    """Configuration for a long-duration soak and recovery run."""

    # Workload mode: QPS (--payload-path + --qps) OR A05 replay (--replay-trace + --speed)
    payload_path: str | Path | None = None
    payload_requests: Sequence[Mapping[str, Any]] | None = None
    qps: float | None = None

    replay_trace: str | Path | None = None
    replay_lines: Sequence[str] | None = None
    speed: float | None = None
    loop_trace: bool = False
    start_ms: float | None = None
    end_ms: float | None = None
    request_types: Sequence[str] | str | None = None
    sample_count: int | None = None
    sample_ratio: float | None = None
    redact_fields: Sequence[str] | str | None = None
    preserve_stream_mode: bool = True

    # Timing & bounds
    duration: str | float | None = None
    window: str | float = 60.0
    warmup: str | float = 0.0
    warmup_requests: int = 0
    request_timeout: str | float = 60.0
    drain_timeout: str | float = 30.0
    max_concurrency: int | None = None
    max_retained_events: int = 5000
    max_events_file_bytes: int | None = None
    capture_chunks: bool = False
    stall_threshold_ms: float = 2000.0

    # Target endpoint
    base_url: str = "http://127.0.0.1:30000"
    model: str | None = None
    api_key: str = "EMPTY"
    override_payload: str | Mapping[str, Any] | None = None
    seed: int = 42

    # Telemetry
    metrics_url: str | None = None
    telemetry_interval: str | float = 10.0
    require_telemetry: bool = False
    min_telemetry_coverage: float | None = None

    # Evaluation & recovery gates
    steady_windows: int = 3
    latency_stat: str = "p95"
    ttft_degradation_pct: float | None = 50.0
    tpot_degradation_pct: float | None = 50.0
    throughput_drop_pct: float | None = 30.0
    max_error_rate_pct: float | None = 5.0
    consecutive_windows: int = 2
    recovery_timeout: str | float = 300.0
    allow_process_restart: bool = False

    # Artifacts & metadata
    result_dir: str | Path | None = None
    record_requests: str | Path | None = None
    label: str = "default"
    service_version: str | None = None
    run_id: str | None = None


@dataclass
class SoakResult:
    """Complete result of a soak stability and recovery run."""

    run_id: str
    status: str
    passed: bool | None
    exit_code: int
    summary: Dict[str, Any]
    windows: List[Dict[str, Any]] = field(default_factory=list)
    artifacts: Dict[str, Any] = field(default_factory=dict)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_sha256_short(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()[:16]


def _text_sha256_short(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _validate_pct(
    value: float | None,
    *,
    field_name: str,
    upper: float | None = None,
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SoakConfigError(f"{field_name} must be a finite number or None")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise SoakConfigError(f"{field_name} must be >= 0, got {value!r}")
    if upper is not None and fval > upper:
        raise SoakConfigError(f"{field_name} must be <= {upper}, got {value!r}")
    return fval


def _is_cancel_set(cancel_event: Any) -> bool:
    if cancel_event is None:
        return False
    if callable(cancel_event):
        return bool(cancel_event())
    is_set = getattr(cancel_event, "is_set", None)
    if callable(is_set):
        return bool(is_set())
    return bool(cancel_event)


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


def _endpoint_for_payload(base_url: str, payload: Mapping[str, Any]) -> str:
    if "prompt" in payload and "messages" not in payload:
        return api_url(base_url, "/v1/completions")
    return api_url(base_url, "/v1/chat/completions")


def _build_wire_payload(
    raw_payload: Mapping[str, Any],
    *,
    model: str | None,
    parsed_override: Mapping[str, Any] | None,
    preserve_stream_mode: bool,
) -> Dict[str, Any]:
    cleaned = redact_secrets(
        {str(k): v for k, v in raw_payload.items() if str(k) not in INTERNAL_TRACE_KEYS}
    )
    if not isinstance(cleaned, dict):
        cleaned = {}
    stream_arg: bool | None = None if preserve_stream_mode else True
    if preserve_stream_mode and "stream" not in cleaned:
        stream_arg = True
    prepared = prepare_payload(
        cleaned,
        model=model,
        override_payload=parsed_override,
        stream=stream_arg,
    )
    sanitized = redact_secrets(
        {str(k): v for k, v in prepared.items() if str(k) not in INTERNAL_TRACE_KEYS}
    )
    return sanitized if isinstance(sanitized, dict) else {}


def _load_qps_payloads(
    payload_path: str | Path | None,
    payload_requests: Sequence[Mapping[str, Any]] | None,
) -> List[Dict[str, Any]]:
    if payload_requests is not None:
        raw_list = [dict(item) for item in payload_requests]
    elif payload_path is not None:
        path_str = str(payload_path)
        if path_str != "-" and not resolve_payload_files(path_str):
            raise SoakConfigError(f"--payload-path not found: {path_str!r}")
        raw_list = read_requests(path_str)
    else:
        raise SoakConfigError(
            "Either --payload-path or --replay-trace must be provided"
        )

    if not raw_list:
        raise SoakConfigError("Workload contains 0 requests")

    cleaned: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_list, start=1):
        if not isinstance(item, Mapping):
            raise SoakConfigError(f"Payload #{idx} must be a JSON object")
        # Support A05-like wrapper {"payload": {...}} as well as flat OpenAI payload dicts.
        inner = (
            item.get("payload") if isinstance(item.get("payload"), Mapping) else item
        )
        sanitized = redact_secrets(dict(inner))
        if not isinstance(sanitized, dict) or (
            "messages" not in sanitized and "prompt" not in sanitized
        ):
            raise SoakConfigError(f"Payload #{idx} must contain 'messages' or 'prompt'")
        cleaned.append(sanitized)
    return cleaned


@dataclass
class _ValidatedSoakParams:
    mode: str  # "qps" | "replay"
    duration_s: float | None
    window_s: float
    warmup_s: float
    warmup_requests: int
    request_timeout_s: float
    drain_timeout_s: float
    telemetry_interval_s: float
    recovery_timeout_s: float
    qps: float | None
    speed: float
    max_concurrency: int | None
    max_retained_events: int
    steady_windows: int
    consecutive_windows: int
    latency_stat: str
    ttft_degradation_pct: float | None
    tpot_degradation_pct: float | None
    throughput_drop_pct: float | None
    max_error_rate_pct: float | None
    min_telemetry_coverage: float
    telemetry_enabled: bool
    parsed_override: Dict[str, Any] | None
    base_url: str
    preserve_stream_mode: bool
    qps_payloads: List[Dict[str, Any]]
    replay_prep: TracePreparationResult | None


def validate_soak_config(
    config: SoakConfig,
    *,
    has_telemetry_hook: bool = False,
) -> _ValidatedSoakParams:
    """Validate soak configuration, mutual exclusivity, durations, and thresholds pre-flight."""
    has_replay = config.replay_trace is not None or config.replay_lines is not None
    has_payload = config.payload_path is not None or config.payload_requests is not None

    if has_replay and (has_payload or config.qps is not None):
        raise SoakConfigError(
            "--replay-trace is mutually exclusive with --qps and --payload-path"
        )
    if not has_replay and config.speed is not None:
        raise SoakConfigError("--speed is only valid with --replay-trace")
    if not has_replay and not has_payload:
        raise SoakConfigError(
            "Must specify either (--payload-path and --qps) or --replay-trace"
        )

    mode = "replay" if has_replay else "qps"

    window_s = parse_duration_seconds(config.window, field_name="window")
    warmup_s = parse_duration_seconds(
        config.warmup, field_name="warmup", allow_zero=True
    )
    request_timeout_s = parse_duration_seconds(
        config.request_timeout, field_name="request_timeout"
    )
    drain_timeout_s = parse_duration_seconds(
        config.drain_timeout, field_name="drain_timeout", allow_zero=True
    )
    telemetry_interval_s = parse_duration_seconds(
        config.telemetry_interval, field_name="telemetry_interval"
    )
    recovery_timeout_s = parse_duration_seconds(
        config.recovery_timeout, field_name="recovery_timeout", allow_zero=True
    )

    duration_s: float | None = None
    if config.duration is not None:
        duration_s = parse_duration_seconds(config.duration, field_name="duration")
    elif mode == "qps":
        duration_s = 3600.0

    if (
        isinstance(config.warmup_requests, bool)
        or not isinstance(config.warmup_requests, int)
        or config.warmup_requests < 0
    ):
        raise SoakConfigError("warmup_requests must be an integer >= 0")

    if config.max_concurrency is not None:
        if (
            isinstance(config.max_concurrency, bool)
            or not isinstance(config.max_concurrency, int)
            or config.max_concurrency < 1
        ):
            raise SoakConfigError("max_concurrency must be an integer >= 1")

    if (
        isinstance(config.max_retained_events, bool)
        or not isinstance(config.max_retained_events, int)
        or config.max_retained_events < 0
    ):
        raise SoakConfigError("max_retained_events must be an integer >= 0")

    if (
        isinstance(config.steady_windows, bool)
        or not isinstance(config.steady_windows, int)
        or config.steady_windows < 1
    ):
        raise SoakConfigError("steady_windows must be an integer >= 1")

    if (
        isinstance(config.consecutive_windows, bool)
        or not isinstance(config.consecutive_windows, int)
        or config.consecutive_windows < 1
    ):
        raise SoakConfigError("consecutive_windows must be an integer >= 1")

    if config.latency_stat not in {"mean", "p50", "p95", "p99"}:
        raise SoakConfigError(
            f"latency_stat must be one of mean/p50/p95/p99, got {config.latency_stat!r}"
        )

    ttft_pct = _validate_pct(
        config.ttft_degradation_pct, field_name="ttft_degradation_pct"
    )
    tpot_pct = _validate_pct(
        config.tpot_degradation_pct, field_name="tpot_degradation_pct"
    )
    tps_drop_pct = _validate_pct(
        config.throughput_drop_pct, field_name="throughput_drop_pct", upper=100.0
    )
    err_pct = _validate_pct(
        config.max_error_rate_pct, field_name="max_error_rate_pct", upper=100.0
    )

    telemetry_enabled = bool(config.metrics_url) or bool(has_telemetry_hook)
    if config.min_telemetry_coverage is not None:
        if (
            isinstance(config.min_telemetry_coverage, bool)
            or not isinstance(config.min_telemetry_coverage, (int, float))
            or not math.isfinite(float(config.min_telemetry_coverage))
            or float(config.min_telemetry_coverage) < 0.0
            or float(config.min_telemetry_coverage) > 1.0
        ):
            raise SoakConfigError("min_telemetry_coverage must be in [0.0, 1.0]")
        min_tel_cov = float(config.min_telemetry_coverage)
    elif config.require_telemetry:
        min_tel_cov = 0.8
        telemetry_enabled = True
    elif telemetry_enabled:
        min_tel_cov = 0.8
    else:
        min_tel_cov = 0.0

    parsed_override: Dict[str, Any] | None = None
    if isinstance(config.override_payload, str) and config.override_payload.strip():
        parsed_override = parse_override_payload(config.override_payload)
    elif isinstance(config.override_payload, Mapping):
        parsed_override = dict(config.override_payload)

    qps_val: float | None = None
    speed_val = 1.0
    qps_payloads: List[Dict[str, Any]] = []
    replay_prep: TracePreparationResult | None = None

    if mode == "qps":
        if isinstance(config.qps, bool):
            raise SoakConfigError(
                f"qps must be a finite number > 0, got {config.qps!r}"
            )
        try:
            qps_val = 1.0 if config.qps is None else float(config.qps)
        except (TypeError, ValueError) as exc:
            raise SoakConfigError(
                f"qps must be a finite number > 0, got {config.qps!r}"
            ) from exc
        if not math.isfinite(qps_val) or qps_val <= 0.0:
            raise SoakConfigError(
                f"qps must be a finite number > 0, got {config.qps!r}"
            )
        qps_payloads = _load_qps_payloads(config.payload_path, config.payload_requests)
    else:
        speed_val = 1.0 if config.speed is None else float(config.speed)
        try:
            validate_replay_params(
                speed=speed_val,
                max_concurrency=config.max_concurrency,
                start_ms=config.start_ms,
                end_ms=config.end_ms,
                sample_count=config.sample_count,
                sample_ratio=config.sample_ratio,
                seed=config.seed,
                request_timeout=request_timeout_s,
            )
            replay_prep = load_and_prepare_trace(
                trace_path=config.replay_trace,
                lines=config.replay_lines,
                speed=speed_val,
                max_concurrency=config.max_concurrency,
                start_ms=config.start_ms,
                end_ms=config.end_ms,
                request_types=config.request_types,
                sample_count=config.sample_count,
                sample_ratio=config.sample_ratio,
                seed=config.seed,
                redact_fields=config.redact_fields,
                request_timeout=request_timeout_s,
            )
        except (ReplayConfigError, TraceValidationError, FileNotFoundError) as exc:
            raise SoakConfigError(str(exc)) from exc
        if not replay_prep.records:
            raise SoakConfigError(
                "Replay trace selected 0 records after filtering/sampling"
            )

    return _ValidatedSoakParams(
        mode=mode,
        duration_s=duration_s,
        window_s=window_s,
        warmup_s=warmup_s,
        warmup_requests=config.warmup_requests,
        request_timeout_s=request_timeout_s,
        drain_timeout_s=drain_timeout_s,
        telemetry_interval_s=telemetry_interval_s,
        recovery_timeout_s=recovery_timeout_s,
        qps=qps_val,
        speed=speed_val,
        max_concurrency=config.max_concurrency,
        max_retained_events=config.max_retained_events,
        steady_windows=config.steady_windows,
        consecutive_windows=config.consecutive_windows,
        latency_stat=config.latency_stat,
        ttft_degradation_pct=ttft_pct,
        tpot_degradation_pct=tpot_pct,
        throughput_drop_pct=tps_drop_pct,
        max_error_rate_pct=err_pct,
        min_telemetry_coverage=min_tel_cov,
        telemetry_enabled=telemetry_enabled,
        parsed_override=parsed_override,
        base_url=sanitize_url(config.base_url),
        preserve_stream_mode=bool(config.preserve_stream_mode),
        qps_payloads=qps_payloads,
        replay_prep=replay_prep,
    )


def _scrape_soak_prometheus(
    metrics_url: str, timeout: float = 2.0
) -> Dict[str, Any] | None:
    req = urllib.request.Request(
        metrics_url, headers={"User-Agent": "ai-infra-bench-soak"}
    )
    try:
        with opener_for_url(metrics_url).open(req, timeout=timeout) as resp:
            if not 200 <= resp.status < 300:
                return None
            text = resp.read(8 * 1024 * 1024).decode("utf-8", errors="replace")
    except (OSError, urllib.error.URLError):
        return None
    if not text.strip() or text.lstrip()[:15].lower().startswith(
        ("<!doctype", "<html")
    ):
        return None
    return parse_soak_prometheus_text(text)


def _render_markdown_report(summary: Mapping[str, Any]) -> str:
    verdict = summary.get("verdict") or {}
    counts = summary.get("reconciliation") or {}
    baseline = summary.get("baseline") or {}
    tel = summary.get("telemetry_coverage") or {}
    restart = summary.get("process_restart") or {}
    leak = summary.get("leak_assessment") or {}
    timeline = summary.get("phase_timeline") or {}
    anomalies = summary.get("anomalies") or []
    violations = summary.get("violations") or []

    lines = [
        f"# Soak Stability & Recovery Report ({summary.get('run_id')})",
        "",
        f"- **Status**: `{summary.get('status')}` | **Passed**: `{summary.get('passed')}` | **Exit Code**: `{summary.get('exit_code')}`",
        f"- **Label**: `{summary.get('label')}` | **Mode**: `{timeline.get('mode')}` | **Model**: `{summary.get('model')}`",
        f"- **Interrupt Reason**: `{summary.get('interrupt_reason')}`",
        f"- **Configured Soak Duration (s)**: `{timeline.get('configured_duration_s')}` | **Observed Measurement Span (s)**: `{timeline.get('actual_measurement_duration_s')}`",
        "",
        "## Request Reconciliation",
        "",
        "| Arrived | Completed Success | Completed Failed | Incomplete | Timeouts | Stalls | Peak Inflight |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| {counts.get('arrived_requests', 0)} "
            f"| {counts.get('completed_success', 0)} "
            f"| {counts.get('completed_failed', 0)} "
            f"| {counts.get('incomplete_requests', 0)} "
            f"| {counts.get('timeout_count', 0)} "
            f"| {counts.get('stall_count', 0)} "
            f"| {counts.get('peak_inflight', 0)} |"
        ),
        "",
        "## Steady-State Baseline",
        "",
        f"- **Steady Windows**: `{baseline.get('steady_windows')}` | **Stat**: `{baseline.get('latency_stat')}`",
        f"- **TTFT (ms)**: `{baseline.get('ttft_ms')}` | **TPOT (ms)**: `{baseline.get('tpot_ms')}` | **Output Throughput (tok/s)**: `{baseline.get('output_throughput_tps')}` | **Error Rate (%)**: `{baseline.get('error_rate_pct')}`",
        "",
        "## Telemetry, Restart & Leak Assessment",
        "",
        f"- **Telemetry Overall Coverage**: `{tel.get('overall_coverage')}`",
        f"- **Process Restart Status**: `{restart.get('status')}` (count: `{restart.get('restart_count')}`)",
        f"- **Observed Sustained Growth**: `{leak.get('observed_sustained_growth')}` (signals: `{leak.get('growing_signals')}`)",
        f"- **Proven Resource Leak**: `{leak.get('proven_resource_leak')}` (`{leak.get('evidence_status')}`)",
        f"- **Explanation**: {leak.get('explanation')}",
        "",
    ]

    if anomalies:
        lines.extend(
            [
                "## Degradation & Recovery Episodes",
                "",
                "| # | Start Window | End Window | Peak Window | Recovered | Recovery Time (s) | Within Timeout | Reasons |",
                "|---:|---:|---:|---:|:---:|---:|:---:|---|",
            ]
        )
        for anom in anomalies:
            lines.append(
                f"| {anom.get('anomaly_id')} | {anom.get('start_window')} | {anom.get('end_window')} "
                f"| {anom.get('peak_window')} | {anom.get('recovered')} | {anom.get('recovery_time_s')} "
                f"| {anom.get('within_recovery_timeout')} | {', '.join(anom.get('reasons') or [])} |"
            )
        lines.append("")

    if violations:
        lines.extend(["## Violations", ""])
        for v in violations:
            lines.append(f"- `{v.get('type')}`: {v.get('message')}")
        lines.append("")

    if verdict.get("incomplete_reasons"):
        lines.extend(["## Incomplete Reasons", ""])
        for r in verdict["incomplete_reasons"]:
            lines.append(f"- `{r}`")
        lines.append("")

    return "\n".join(lines)


async def run_soak(
    config: SoakConfig,
    *,
    request_fn: Callable[..., Awaitable[OutputMetric]] | None = None,
    telemetry_fn: Callable[[], Any] | None = None,
    client_session: Any = None,
    cancel_event: Any = None,
    _monotonic: Callable[[], float] | None = None,
    _sleep: Callable[[float], Awaitable[None]] | None = None,
    _time: Callable[[], float] | None = None,
) -> SoakResult:
    """Execute a long-duration soak stability & post-burst recovery run."""
    params = validate_soak_config(config, has_telemetry_hook=telemetry_fn is not None)
    active_run_id = config.run_id or f"soak-{uuid.uuid4().hex[:12]}"

    monotonic_fn = _monotonic or time.monotonic
    sleep_fn = _sleep or asyncio.sleep
    if _time is not None:
        unix_time_fn = _time
    elif _monotonic is not None:
        base_unix = time.time()
        base_mono = monotonic_fn()
        unix_time_fn = lambda: base_unix + (monotonic_fn() - base_mono)
    else:
        unix_time_fn = time.time

    # Lazy import of performance.core so CLI --help never triggers aiohttp/heavy imports.
    if request_fn is None:
        from ai_infra_bench.performance.core import request_func as _core_request_func

        eff_request_fn = _core_request_func
    else:
        eff_request_fn = request_fn

    eff_kwargs_keys: set[str] | None = None
    try:
        sig = inspect.signature(eff_request_fn)
        if not any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            eff_kwargs_keys = set(sig.parameters)
    except (TypeError, ValueError):
        eff_kwargs_keys = None

    extra_secrets = [config.api_key] if config.api_key else []

    result_dir_path = Path(config.result_dir) if config.result_dir is not None else None
    windows_jsonl_path: Path | None = None
    summary_json_path: Path | None = None
    report_md_path: Path | None = None
    events_jsonl_path: Path | None = None
    telemetry_jsonl_path: Path | None = None

    if result_dir_path is not None:
        result_dir_path.mkdir(parents=True, exist_ok=True)
        (result_dir_path / "details").mkdir(parents=True, exist_ok=True)
        windows_jsonl_path = result_dir_path / "windows.jsonl"
        summary_json_path = result_dir_path / "soak_summary.json"
        report_md_path = result_dir_path / "soak_report.md"
        events_jsonl_path = result_dir_path / "details" / "request_events.jsonl"
        telemetry_jsonl_path = result_dir_path / "details" / "telemetry.jsonl"

    if config.record_requests is not None:
        events_jsonl_path = Path(config.record_requests)

    # Precompute sanitized wire payloads & endpoints for QPS mode to keep 12h loop fast.
    precomputed_qps_items: List[tuple[str, Dict[str, Any]]] = []
    if params.mode == "qps":
        for raw_p in params.qps_payloads:
            wp = _build_wire_payload(
                raw_p,
                model=config.model,
                parsed_override=params.parsed_override,
                preserve_stream_mode=params.preserve_stream_mode,
            )
            precomputed_qps_items.append(
                (_endpoint_for_payload(params.base_url, wp), wp)
            )

    collector = RequestEventCollector(
        events_jsonl_path,
        run_id=active_run_id,
        max_in_memory=params.max_retained_events,
        capture_chunks=bool(config.capture_chunks),
        max_file_bytes=config.max_events_file_bytes,
    )

    telemetry_fh: Any = None
    if telemetry_jsonl_path is not None and params.telemetry_enabled:
        telemetry_fh = telemetry_jsonl_path.open("w", encoding="utf-8")

    # Shared stop event across scheduler, poller, and window ticker.
    stop_dispatch = asyncio.Event()
    interrupt_reason: str | None = None

    def _check_cancel_reason() -> str | None:
        if interrupt_reason is not None:
            return interrupt_reason
        if _is_cancel_set(cancel_event):
            return "cancelled"
        return None

    async def _sleep_interruptible(delay_s: float) -> None:
        if delay_s <= 0.0:
            return
        if _check_cancel_reason() is not None or stop_dispatch.is_set():
            return
        sleep_task = asyncio.create_task(sleep_fn(delay_s))
        stop_task = asyncio.create_task(stop_dispatch.wait())
        try:
            done, pending = await asyncio.wait(
                {sleep_task, stop_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
                try:
                    await p
                except asyncio.CancelledError:
                    pass
                except Exception:
                    pass
        except asyncio.CancelledError:
            sleep_task.cancel()
            stop_task.cancel()
            raise

    async def _invoke_with_timeout(
        session: Any,
        req_url: str,
        wire_payload: Dict[str, Any],
        event_meta: Dict[str, Any],
    ) -> OutputMetric:
        candidate = {
            "preserve_stream_mode": params.preserve_stream_mode,
            "event_meta": event_meta,
        }
        call_kwargs = (
            candidate
            if eff_kwargs_keys is None
            else {k: v for k, v in candidate.items() if k in eff_kwargs_keys}
        )

        async def _call() -> OutputMetric:
            try:
                return await eff_request_fn(
                    session, req_url, wire_payload, **call_kwargs
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                detail = (
                    f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                )
                out = OutputMetric(
                    payload=wire_payload,
                    success=False,
                    error_message=redact_log_text(detail, extra_secrets),
                )
                out._is_streaming = bool(wire_payload.get("stream", True) is not False)
                return out

        req_task = asyncio.create_task(_call())
        timer_task = asyncio.create_task(sleep_fn(params.request_timeout_s))
        try:
            done, _ = await asyncio.wait(
                {req_task, timer_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if req_task in done:
                timer_task.cancel()
                try:
                    await timer_task
                except asyncio.CancelledError:
                    pass
                return req_task.result()

            req_task.cancel()
            try:
                await req_task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
            out = OutputMetric(
                payload=wire_payload,
                success=False,
                error_message=(
                    f"TimeoutError: request exceeded request_timeout={params.request_timeout_s}s"
                ),
            )
            out._is_streaming = bool(wire_payload.get("stream", True) is not False)
            return out
        except asyncio.CancelledError:
            req_task.cancel()
            timer_task.cancel()
            await asyncio.gather(req_task, timer_task, return_exceptions=True)
            raise

    # Warmup summary tracking
    warmup_issued = 0
    warmup_succeeded = 0
    warmup_failed = 0
    warmup_start_mono = monotonic_fn()
    warmup_end_mono = warmup_start_mono

    aggregator: WindowAggregator | None = None
    active_tasks: set[asyncio.Task[Any]] = set()
    incomplete_requests = 0
    drain_actual_s = 0.0
    drained_completed = 0
    t0_mono = warmup_start_mono
    t0_unix = unix_time_fn()
    measurement_end_mono = t0_mono

    async def _run_warmup(session: Any) -> None:
        nonlocal warmup_issued, warmup_succeeded, warmup_failed, warmup_end_mono
        if params.warmup_s <= 0.0 and params.warmup_requests <= 0:
            return
        w_start = monotonic_fn()
        w_stop_at = w_start + params.warmup_s if params.warmup_s > 0.0 else None
        sem = (
            asyncio.Semaphore(params.max_concurrency)
            if params.max_concurrency is not None
            else None
        )
        warmup_tasks: set[asyncio.Task[Any]] = set()

        # Select warmup payloads from QPS payloads or replay records.
        if params.mode == "qps":
            w_items = precomputed_qps_items
        else:
            assert params.replay_prep is not None
            w_items = []
            for rec in params.replay_prep.records:
                wp = _build_wire_payload(
                    rec.payload,
                    model=config.model,
                    parsed_override=params.parsed_override,
                    preserve_stream_mode=params.preserve_stream_mode,
                )
                w_items.append((_endpoint_for_payload(params.base_url, wp), wp))

        async def _do_warmup(idx: int, req_url: str, wp: Dict[str, Any]) -> None:
            nonlocal warmup_succeeded, warmup_failed
            async with sem or nullcontext():
                out = await _invoke_with_timeout(
                    session,
                    req_url,
                    wp,
                    {
                        "run_id": active_run_id,
                        "request_id": f"{active_run_id}-warmup-{idx}",
                        "role": "warmup",
                    },
                )
            if out.success:
                warmup_succeeded += 1
            else:
                warmup_failed += 1

        idx = 0
        interval = (1.0 / params.qps) if (params.mode == "qps" and params.qps) else 0.05
        while True:
            if _check_cancel_reason() is not None or stop_dispatch.is_set():
                break
            if params.warmup_requests > 0 and idx >= params.warmup_requests:
                break
            if w_stop_at is not None and monotonic_fn() >= w_stop_at:
                break
            if params.warmup_requests == 0 and w_stop_at is None:
                break
            req_url, wp = w_items[idx % len(w_items)]
            warmup_issued += 1
            t = asyncio.create_task(_do_warmup(idx, req_url, wp))
            warmup_tasks.add(t)
            t.add_done_callback(warmup_tasks.discard)
            idx += 1
            if params.warmup_requests > 0 and idx >= params.warmup_requests:
                break
            await _sleep_interruptible(interval)

        try:
            if warmup_tasks:
                await asyncio.wait(list(warmup_tasks), timeout=None)
        finally:
            pending_w = [wt for wt in warmup_tasks if not wt.done()]
            for wt in pending_w:
                wt.cancel()
            if pending_w:
                await asyncio.gather(*pending_w, return_exceptions=True)
            warmup_end_mono = monotonic_fn()

    async def _run_soak_body(session: Any) -> None:
        nonlocal t0_mono, t0_unix, measurement_end_mono
        nonlocal interrupt_reason, incomplete_requests, drain_actual_s, drained_completed

        await _run_warmup(session)
        if _check_cancel_reason() is not None:
            interrupt_reason = _check_cancel_reason()
            t0_mono = monotonic_fn()
            t0_unix = unix_time_fn()
            aggregator_local = WindowAggregator(
                t0_mono=t0_mono,
                t0_unix=t0_unix,
                window_s=params.window_s,
                windows_jsonl_path=windows_jsonl_path,
                max_window_request_ids=min(200, params.max_retained_events),
                stall_threshold_ms=config.stall_threshold_ms,
            )
            nonlocal aggregator
            aggregator = aggregator_local
            measurement_end_mono = t0_mono
            return

        t0_mono = monotonic_fn()
        t0_unix = unix_time_fn()
        collector._run_t0_mono = t0_mono
        aggregator = WindowAggregator(
            t0_mono=t0_mono,
            t0_unix=t0_unix,
            window_s=params.window_s,
            windows_jsonl_path=windows_jsonl_path,
            max_window_request_ids=min(200, params.max_retained_events),
            stall_threshold_ms=config.stall_threshold_ms,
        )

        sem = (
            asyncio.Semaphore(params.max_concurrency)
            if params.max_concurrency is not None
            else None
        )
        req_seq = 0

        async def _dispatch_one(
            seq_idx: int,
            req_url: str,
            wire_payload: Dict[str, Any],
            planned_at_mono: float,
            *,
            session_id: str | None = None,
            prev_done: asyncio.Event | None = None,
            my_done: asyncio.Event | None = None,
        ) -> None:
            request_id = f"{active_run_id}-r{seq_idx:06d}"
            output: OutputMetric | None = None
            sent_at_mono = planned_at_mono
            finished_at_mono = planned_at_mono
            ts_sent_unix = t0_unix + (planned_at_mono - t0_mono)
            ts_finished_unix = ts_sent_unix
            arrived_recorded = False

            try:
                if prev_done is not None:
                    await prev_done.wait()

                if stop_dispatch.is_set() and prev_done is not None:
                    return

                async with sem or nullcontext():
                    if stop_dispatch.is_set() or _check_cancel_reason() is not None:
                        return
                    sent_at_mono = monotonic_fn()
                    ts_sent_unix = t0_unix + (sent_at_mono - t0_mono)
                    assert aggregator is not None
                    aggregator.record_arrival(sent_at_mono, request_id=request_id)
                    arrived_recorded = True

                    event_meta = {
                        "run_id": active_run_id,
                        "request_id": request_id,
                        "seq": seq_idx,
                        "role": "soak",
                        "session_id": session_id,
                        "planned_at_mono": planned_at_mono,
                        "run_t0_mono": t0_mono,
                    }
                    output = await _invoke_with_timeout(
                        session, req_url, wire_payload, event_meta
                    )
                    finished_at_mono = monotonic_fn()
                    ts_finished_unix = t0_unix + (finished_at_mono - t0_mono)
            except asyncio.CancelledError:
                raise
            finally:
                if my_done is not None:
                    my_done.set()

            if output is not None and arrived_recorded:
                assert aggregator is not None
                comp_win_idx = aggregator.record_completion(
                    output, finished_at_mono, request_id=request_id
                )
                collector.record(
                    output,
                    request_id=request_id,
                    load_point=f"win_{comp_win_idx}",
                    round_num=comp_win_idx + 1,
                    role="soak",
                    planned_at_mono=planned_at_mono,
                    sent_at_mono=sent_at_mono,
                    finished_at_mono=finished_at_mono,
                    ts_sent_unix=ts_sent_unix,
                    ts_finished_unix=ts_finished_unix,
                    session_id=session_id,
                )

        # Background window closer task (flushes idle/empty windows on schedule)
        async def _window_ticker() -> None:
            assert aggregator is not None
            next_idx = 1
            while not stop_dispatch.is_set():
                target_mono = t0_mono + next_idx * params.window_s
                delay = target_mono - monotonic_fn()
                if delay > 0.0:
                    await _sleep_interruptible(delay)
                if stop_dispatch.is_set():
                    break
                aggregator.advance_to(monotonic_fn())
                next_idx += 1

        # Background telemetry poller task
        async def _telemetry_poller() -> None:
            assert aggregator is not None
            if not params.telemetry_enabled:
                return
            next_poll_mono = t0_mono
            while not stop_dispatch.is_set():
                now_m = monotonic_fn()
                if now_m < next_poll_mono:
                    await _sleep_interruptible(next_poll_mono - now_m)
                if stop_dispatch.is_set():
                    break

                poll_mono = monotonic_fn()
                poll_unix = t0_unix + (poll_mono - t0_mono)
                raw_sample: Any = None
                try:
                    if telemetry_fn is not None:
                        res = telemetry_fn()
                        if inspect.isawaitable(res):
                            res = await res
                        raw_sample = res
                    elif config.metrics_url:
                        raw_sample = await asyncio.to_thread(
                            _scrape_soak_prometheus,
                            config.metrics_url,
                            min(2.0, params.telemetry_interval_s),
                        )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    raw_sample = None

                parsed_sample: Dict[str, Any] | None = None
                if isinstance(raw_sample, str):
                    parsed_sample = parse_soak_prometheus_text(raw_sample)
                elif isinstance(raw_sample, Mapping):
                    parsed_sample = dict(raw_sample)

                if parsed_sample is not None:
                    norm = normalize_telemetry_sample(
                        parsed_sample, t_mono=poll_mono, ts_unix=poll_unix
                    )
                    aggregator.record_telemetry(norm)
                    if telemetry_fh is not None:
                        telemetry_fh.write(
                            json.dumps(
                                sanitize_json_value(norm),
                                ensure_ascii=False,
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
                        telemetry_fh.flush()

                next_poll_mono += params.telemetry_interval_s

        # External cancel_event watcher
        async def _cancel_watcher() -> None:
            nonlocal interrupt_reason
            if cancel_event is None:
                return
            if isinstance(cancel_event, asyncio.Event):
                await cancel_event.wait()
                if not stop_dispatch.is_set():
                    interrupt_reason = "cancel_event"
                    stop_dispatch.set()
            else:
                while not stop_dispatch.is_set():
                    if _is_cancel_set(cancel_event):
                        interrupt_reason = "cancel_event"
                        stop_dispatch.set()
                        return
                    await sleep_fn(0.05)

        ticker_task = asyncio.create_task(_window_ticker())
        poller_task = (
            asyncio.create_task(_telemetry_poller())
            if params.telemetry_enabled
            else None
        )
        watcher_task = (
            asyncio.create_task(_cancel_watcher()) if cancel_event is not None else None
        )

        try:
            if params.mode == "qps":
                assert params.qps is not None and params.duration_s is not None
                interval_s = 1.0 / params.qps
                stop_at_mono = t0_mono + params.duration_s
                i = 0
                n_items = len(precomputed_qps_items)
                while True:
                    if _check_cancel_reason() is not None:
                        interrupt_reason = _check_cancel_reason()
                        stop_dispatch.set()
                        break
                    planned_mono = t0_mono + i * interval_s
                    if planned_mono >= stop_at_mono:
                        break
                    delay = planned_mono - monotonic_fn()
                    if delay > 0.0:
                        await _sleep_interruptible(delay)
                    if _check_cancel_reason() is not None or stop_dispatch.is_set():
                        interrupt_reason = _check_cancel_reason() or interrupt_reason
                        stop_dispatch.set()
                        break
                    req_url, wp = precomputed_qps_items[i % n_items]
                    t = asyncio.create_task(
                        _dispatch_one(req_seq, req_url, wp, planned_mono)
                    )
                    active_tasks.add(t)
                    t.add_done_callback(active_tasks.discard)
                    req_seq += 1
                    i += 1
                # Wait until soak end if last arrival occurred before stop_at_mono.
                rem = stop_at_mono - monotonic_fn()
                if rem > 0.0 and not stop_dispatch.is_set():
                    await _sleep_interruptible(rem)
            else:
                # A05 replay mode inside soak
                assert params.replay_prep is not None
                records: Sequence[TraceRecord] = params.replay_prep.records
                max_offset_s = (
                    max((r.planned_offset_ms for r in records), default=0.0) / 1000.0
                )
                cycle_span_s = max(max_offset_s + 0.001, 0.001)
                stop_at_mono = (
                    t0_mono + params.duration_s
                    if params.duration_s is not None
                    else None
                )
                session_last_event: Dict[str, asyncio.Event] = {}
                cycle = 0
                keep_looping = True
                while keep_looping:
                    cycle_base_s = cycle * cycle_span_s
                    for rec in records:
                        if _check_cancel_reason() is not None:
                            interrupt_reason = _check_cancel_reason()
                            stop_dispatch.set()
                            keep_looping = False
                            break
                        planned_mono = (
                            t0_mono + cycle_base_s + (rec.planned_offset_ms / 1000.0)
                        )
                        if stop_at_mono is not None and planned_mono >= stop_at_mono:
                            keep_looping = False
                            break
                        delay = planned_mono - monotonic_fn()
                        if delay > 0.0:
                            await _sleep_interruptible(delay)
                        if _check_cancel_reason() is not None or stop_dispatch.is_set():
                            interrupt_reason = (
                                _check_cancel_reason() or interrupt_reason
                            )
                            stop_dispatch.set()
                            keep_looping = False
                            break

                        wp = _build_wire_payload(
                            rec.payload,
                            model=config.model,
                            parsed_override=params.parsed_override,
                            preserve_stream_mode=params.preserve_stream_mode,
                        )
                        req_url = _endpoint_for_payload(params.base_url, wp)
                        if rec.session_id is not None:
                            prev_done = session_last_event.get(rec.session_id)
                            my_done = asyncio.Event()
                            session_last_event[rec.session_id] = my_done
                        else:
                            prev_done = None
                            my_done = None

                        t = asyncio.create_task(
                            _dispatch_one(
                                req_seq,
                                req_url,
                                wp,
                                planned_mono,
                                session_id=rec.session_id,
                                prev_done=prev_done,
                                my_done=my_done,
                            )
                        )
                        active_tasks.add(t)
                        t.add_done_callback(active_tasks.discard)
                        req_seq += 1

                    if not config.loop_trace or stop_at_mono is None:
                        break
                    cycle += 1

                if stop_at_mono is not None and config.loop_trace:
                    rem = stop_at_mono - monotonic_fn()
                    if rem > 0.0 and not stop_dispatch.is_set():
                        await _sleep_interruptible(rem)
        except asyncio.CancelledError:
            interrupt_reason = interrupt_reason or "cancelled"
            stop_dispatch.set()
        finally:
            # Stop dispatch, ticker, poller, watcher before bounded drain.
            stop_dispatch.set()
            bg_tasks = [
                t for t in (ticker_task, poller_task, watcher_task) if t is not None
            ]
            for bt in bg_tasks:
                if not bt.done():
                    bt.cancel()
            if bg_tasks:
                await asyncio.gather(*bg_tasks, return_exceptions=True)

            # Bounded drain of inflight requests (works with both real clock and fake clock!).
            drain_start_mono = monotonic_fn()
            pending_snapshot = [t for t in active_tasks if not t.done()]
            if pending_snapshot:
                if params.drain_timeout_s > 0.0:
                    drain_waiter = asyncio.gather(
                        *pending_snapshot, return_exceptions=True
                    )
                    drain_timer = asyncio.create_task(sleep_fn(params.drain_timeout_s))
                    done_d, _ = await asyncio.wait(
                        {drain_waiter, drain_timer},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if drain_waiter in done_d:
                        drain_timer.cancel()
                        try:
                            await drain_timer
                        except asyncio.CancelledError:
                            pass
                    else:
                        drain_waiter.cancel()
                        try:
                            await drain_waiter
                        except asyncio.CancelledError:
                            pass
                else:
                    for pt in pending_snapshot:
                        pt.cancel()
                    await asyncio.gather(*pending_snapshot, return_exceptions=True)

            stragglers = [t for t in active_tasks if not t.done()]
            for st_task in stragglers:
                st_task.cancel()
            if stragglers:
                await asyncio.gather(*stragglers, return_exceptions=True)

            assert aggregator is not None
            drained_completed = len(pending_snapshot) - len(stragglers)
            incomplete_requests = max(
                0,
                aggregator.total_arrived
                - (
                    aggregator.total_completed_success
                    + aggregator.total_completed_failed
                ),
            )
            drain_end_mono = monotonic_fn()
            drain_actual_s = max(0.0, drain_end_mono - drain_start_mono)
            measurement_end_mono = drain_end_mono

    try:
        if client_session is not None:
            await _run_soak_body(client_session)
        else:
            async with _create_bench_client_session(
                params.max_concurrency, config.api_key, params.request_timeout_s
            ) as session:
                await _run_soak_body(session)
    except asyncio.CancelledError:
        interrupt_reason = interrupt_reason or "cancelled"
        measurement_end_mono = monotonic_fn()
    finally:
        if aggregator is None:
            aggregator = WindowAggregator(
                t0_mono=t0_mono,
                t0_unix=t0_unix,
                window_s=params.window_s,
                windows_jsonl_path=windows_jsonl_path,
                max_window_request_ids=min(200, params.max_retained_events),
                stall_threshold_ms=config.stall_threshold_ms,
            )
        aggregator.finalize(
            measurement_end_mono,
            incomplete_requests=incomplete_requests,
            interrupt_reason=interrupt_reason,
        )
        aggregator.close()
        collector.close()
        if telemetry_fh is not None:
            telemetry_fh.close()

    windows_list = aggregator.closed_windows
    reconciled_incomplete = max(
        incomplete_requests,
        aggregator.total_arrived
        - (aggregator.total_completed_success + aggregator.total_completed_failed),
    )

    verdict = evaluate_soak_windows(
        windows_list,
        steady_windows=params.steady_windows,
        latency_stat=params.latency_stat,
        ttft_degradation_pct=params.ttft_degradation_pct,
        tpot_degradation_pct=params.tpot_degradation_pct,
        throughput_drop_pct=params.throughput_drop_pct,
        max_error_rate_pct=params.max_error_rate_pct,
        consecutive_windows=params.consecutive_windows,
        recovery_timeout_s=params.recovery_timeout_s,
        telemetry_enabled=params.telemetry_enabled,
        min_telemetry_coverage=params.min_telemetry_coverage,
        allow_process_restart=bool(config.allow_process_restart),
        interrupt_reason=interrupt_reason,
        incomplete_requests=reconciled_incomplete,
        total_arrived=aggregator.total_arrived,
        total_success=aggregator.total_completed_success,
        total_failed=aggregator.total_completed_failed,
    )

    # Build phase timeline metadata explaining payload cycling, warmup, steady, burst, recovery, drain, total duration.
    cycle_period_s: float | None = None
    if params.mode == "qps" and params.qps:
        cycle_period_s = round(len(params.qps_payloads) / params.qps, 6)
    elif params.mode == "replay" and params.replay_prep is not None:
        offsets = [r.planned_offset_ms for r in params.replay_prep.records]
        span_ms = (max(offsets) - min(offsets)) if len(offsets) >= 2 else 0.0
        cycle_period_s = round(span_ms / 1000.0, 6)

    phase_timeline = {
        "mode": params.mode,
        "clock_source": (
            "virtual_or_injected" if _monotonic is not None else "wall_monotonic"
        ),
        "payload_cycle_items": (
            len(params.qps_payloads)
            if params.mode == "qps"
            else (len(params.replay_prep.records) if params.replay_prep else 0)
        ),
        "cycle_period_s": cycle_period_s,
        "warmup": {
            "configured_duration_s": params.warmup_s,
            "configured_requests": params.warmup_requests,
            "actual_duration_s": round(
                max(0.0, warmup_end_mono - warmup_start_mono), 6
            ),
            "issued": warmup_issued,
            "succeeded": warmup_succeeded,
            "failed": warmup_failed,
            "excluded_from_steady_baseline": True,
        },
        "steady_reference": {
            "steady_windows": params.steady_windows,
            "window_s": params.window_s,
            "start_s": 0.0,
            "end_s": round(params.steady_windows * params.window_s, 6),
        },
        "evaluation": {
            "start_s": round(params.steady_windows * params.window_s, 6),
            "configured_duration_s": params.duration_s,
        },
        "burst_and_recovery": [
            {
                "anomaly_id": a.get("anomaly_id"),
                "start_s": a.get("start_s"),
                "end_s": a.get("end_s"),
                "recovered": a.get("recovered"),
                "recovery_time_s": a.get("recovery_time_s"),
                "within_recovery_timeout": a.get("within_recovery_timeout"),
            }
            for a in (verdict.get("anomalies") or [])
        ],
        "drain": {
            "drain_timeout_s": params.drain_timeout_s,
            "actual_drain_s": round(drain_actual_s, 6),
            "drained_completed": drained_completed,
            "incomplete_cancelled": reconciled_incomplete,
        },
        "configured_duration_s": params.duration_s,
        "actual_measurement_duration_s": round(
            max(0.0, measurement_end_mono - t0_mono), 6
        ),
        "total_duration_including_warmup_s": round(
            max(0.0, measurement_end_mono - warmup_start_mono), 6
        ),
    }

    reconciliation = {
        "arrived_requests": aggregator.total_arrived,
        "completed_success": aggregator.total_completed_success,
        "completed_failed": aggregator.total_completed_failed,
        "incomplete_requests": reconciled_incomplete,
        "reconciled": (
            aggregator.total_arrived
            == aggregator.total_completed_success
            + aggregator.total_completed_failed
            + reconciled_incomplete
        ),
        "timeout_count": aggregator.total_timeouts,
        "stall_count": aggregator.total_stalls,
        "peak_inflight": aggregator._peak_inflight,
    }

    payload_digest = (
        _file_sha256_short(Path(config.payload_path))
        if config.payload_path and str(config.payload_path) != "-"
        else None
    )
    if params.mode == "replay" and params.replay_prep is not None:
        workload_meta = dict(params.replay_prep.summary)
        workload_meta.update(
            {
                "mode": "replay",
                "speed": params.speed,
                "loop_trace": bool(config.loop_trace),
                "preserve_stream_mode": bool(params.preserve_stream_mode),
            }
        )
    else:
        workload_meta = {
            "mode": "qps",
            "qps": params.qps,
            "payload_path": str(config.payload_path) if config.payload_path else None,
            "payload_digest": payload_digest,
            "payload_count": len(params.qps_payloads),
        }

    sampling_overrides = sanitize_sampling_params(params.parsed_override)
    collector_stats = collector.stats_summary()

    clean_windows_public = [
        {k: v for k, v in w.items() if not k.startswith("_")} for w in windows_list
    ]

    artifacts: Dict[str, Any] = {}
    if result_dir_path is not None:
        artifacts = {
            "result_dir": str(result_dir_path),
            "windows_path": str(windows_jsonl_path),
            "windows_relpath": "windows.jsonl",
            "windows_digest": (
                _file_sha256_short(windows_jsonl_path) if windows_jsonl_path else None
            ),
            "summary_path": str(summary_json_path),
            "report_path": str(report_md_path),
            "request_events_path": (
                str(events_jsonl_path)
                if events_jsonl_path and events_jsonl_path.exists()
                else None
            ),
            "request_events_relpath": (
                "details/request_events.jsonl"
                if events_jsonl_path and events_jsonl_path.exists()
                else None
            ),
            "telemetry_path": (
                str(telemetry_jsonl_path)
                if telemetry_jsonl_path and telemetry_jsonl_path.exists()
                else None
            ),
        }

    summary: Dict[str, Any] = sanitize_json_value(
        {
            "schema_version": 1,
            "aib_version": __version__,
            "kind": "soak",
            "run_id": active_run_id,
            "timestamp": _utc_now_iso(),
            "label": str(config.label or "default"),
            "service_version": config.service_version,
            "model": config.model,
            "base_url": params.base_url,
            "status": verdict["status"],
            "passed": verdict["passed"],
            "exit_code": verdict["exit_code"],
            "interrupt_reason": interrupt_reason,
            "config": {
                "window_s": params.window_s,
                "duration_s": params.duration_s,
                "warmup_s": params.warmup_s,
                "warmup_requests": params.warmup_requests,
                "request_timeout_s": params.request_timeout_s,
                "drain_timeout_s": params.drain_timeout_s,
                "max_concurrency": params.max_concurrency,
                "max_retained_events": params.max_retained_events,
                "steady_windows": params.steady_windows,
                "latency_stat": params.latency_stat,
                "ttft_degradation_pct": params.ttft_degradation_pct,
                "tpot_degradation_pct": params.tpot_degradation_pct,
                "throughput_drop_pct": params.throughput_drop_pct,
                "max_error_rate_pct": params.max_error_rate_pct,
                "consecutive_windows": params.consecutive_windows,
                "recovery_timeout_s": params.recovery_timeout_s,
                "telemetry_enabled": params.telemetry_enabled,
                "telemetry_interval_s": params.telemetry_interval_s,
                "min_telemetry_coverage": params.min_telemetry_coverage,
                "sampling": sampling_overrides,
                "seed": config.seed,
            },
            "workload": workload_meta,
            "phase_timeline": phase_timeline,
            "reconciliation": reconciliation,
            "window_count": len(clean_windows_public),
            "baseline": verdict["baseline"],
            "anomalies": verdict["anomalies"],
            "transient_breaches": verdict["transient_breaches"],
            "violations": verdict["violations"],
            "verdict": {
                "status": verdict["status"],
                "passed": verdict["passed"],
                "exit_code": verdict["exit_code"],
                "incomplete_reasons": verdict["incomplete_reasons"],
            },
            "telemetry_coverage": verdict["telemetry_coverage"],
            "process_restart": verdict["process_restart"],
            "leak_assessment": verdict["leak_assessment"],
            "window_timeline": verdict["window_timeline"],
            "request_event_stats": collector_stats,
            "artifacts": artifacts,
            "warnings": (
                list(params.replay_prep.warnings) if params.replay_prep else []
            ),
        }
    )

    if summary_json_path is not None:
        summary_json_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if report_md_path is not None:
        report_md_path.write_text(
            _render_markdown_report(summary) + "\n",
            encoding="utf-8",
        )

    return SoakResult(
        run_id=active_run_id,
        status=verdict["status"],
        passed=verdict["passed"],
        exit_code=int(verdict["exit_code"]),
        summary=summary,
        windows=clean_windows_public,
        artifacts=artifacts,
    )
