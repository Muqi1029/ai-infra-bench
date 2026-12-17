"""CLI entry point for long-duration soak stability & post-burst recovery (``aib soak``)."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import signal
import sys
from pathlib import Path
from typing import Any, Sequence

from ai_infra_bench.monitor.sanitize import sanitize_json_value
from ai_infra_bench.soak.runner import SoakConfig, SoakConfigError, SoakResult, run_soak
from ai_infra_bench.soak.windowing import parse_duration_seconds
from ai_infra_bench.utils.req import parse_override_payload, sanitize_url


def _flatten(nested: Sequence[Sequence[str]] | None) -> list[str] | None:
    if not nested:
        return None
    out: list[str] = []
    for group in nested:
        for item in group:
            for part in str(item).split(","):
                cleaned = part.strip()
                if cleaned and cleaned not in out:
                    out.append(cleaned)
    return out or None


def _override_payload_arg(value: str) -> str:
    try:
        parse_override_payload(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return value


def _optional_threshold_pct(value: str) -> float | None:
    lowered = str(value).strip().lower()
    if lowered in {"none", "off", "disable", "disabled"}:
        return None
    try:
        num = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected non-negative percentage or 'none', got {value!r}"
        ) from exc
    if not math.isfinite(num) or num < 0.0:
        raise argparse.ArgumentTypeError(
            f"expected finite number >= 0 or 'none', got {value!r}"
        )
    return num


def _positive_duration(value: str) -> str:
    try:
        parse_duration_seconds(value, field_name="duration")
    except SoakConfigError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return value


def _nonneg_duration(value: str) -> str:
    try:
        parse_duration_seconds(value, field_name="duration", allow_zero=True)
    except SoakConfigError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return value


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="aib soak",
        description=(
            "Run long-duration soak stability & post-burst recovery tests using fixed QPS "
            "or A05 timestamped trace replay."
        ),
    )

    # Workload mode (QPS vs A05 replay)
    parser.add_argument(
        "--duration",
        type=_positive_duration,
        default=None,
        help="Total soak measurement duration (e.g. 12h, 30m, 60s; default: 1h in QPS mode, trace span in replay mode)",
    )
    parser.add_argument(
        "--qps",
        type=float,
        default=None,
        help="Fixed arrival rate in requests/sec (mutually exclusive with --replay-trace)",
    )
    parser.add_argument(
        "--payload-path",
        type=str,
        default=None,
        help="Path/glob to OpenAI-compatible JSON/JSONL request payloads (mutually exclusive with --replay-trace)",
    )
    parser.add_argument(
        "--window",
        type=_positive_duration,
        default="60s",
        help="Half-open aggregation window duration (e.g. 60s, 5m; default: 60s)",
    )

    # A05 replay integration
    parser.add_argument(
        "--replay-trace",
        type=str,
        default=None,
        help="Path to A05 timestamped JSONL trace (mutually exclusive with --qps and --payload-path)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=None,
        help="Replay speed multiplier (> 0; valid only with --replay-trace)",
    )
    parser.add_argument(
        "--loop-trace",
        action="store_true",
        help="Loop the replay trace continuously until --duration elapses",
    )
    parser.add_argument(
        "--start-ms",
        type=float,
        default=None,
        help="Optional inclusive replay trace timestamp lower bound in ms",
    )
    parser.add_argument(
        "--end-ms",
        type=float,
        default=None,
        help="Optional inclusive replay trace timestamp upper bound in ms",
    )
    parser.add_argument(
        "--request-type",
        nargs="+",
        action="append",
        default=None,
        help="Filter replay trace to one or more request types",
    )
    parser.add_argument(
        "--sample-count",
        type=int,
        default=None,
        help="Deterministic session-preserving replay sample count",
    )
    parser.add_argument(
        "--sample-ratio",
        type=float,
        default=None,
        help="Deterministic session-preserving replay sample ratio in (0, 1]",
    )
    parser.add_argument(
        "--redact-fields",
        nargs="+",
        action="append",
        default=None,
        help="Replay field names or dotted paths to pseudonymize consistently",
    )
    stream_group = parser.add_mutually_exclusive_group()
    stream_group.add_argument(
        "--preserve-stream-mode",
        dest="preserve_stream_mode",
        action="store_true",
        default=True,
        help="Preserve explicit stream: false in payloads/traces (default)",
    )
    stream_group.add_argument(
        "--force-stream",
        dest="preserve_stream_mode",
        action="store_false",
        help="Force streaming mode across all requests",
    )

    # Target endpoint & request options
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:30000",
        type=sanitize_url,
        help="Target OpenAI-compatible server base URL (default: http://127.0.0.1:30000)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model name overriding payload.model",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", "EMPTY"),
        help="Bearer API key (default: $OPENAI_API_KEY or EMPTY)",
    )
    parser.add_argument(
        "--override-payload",
        type=_override_payload_arg,
        default=None,
        help="Optional JSON object overriding top-level request fields",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )

    # Telemetry & lifecycle
    parser.add_argument(
        "--metrics-url",
        type=str,
        default=None,
        help="Optional Prometheus /metrics URL for server telemetry alignment",
    )
    parser.add_argument(
        "--telemetry-interval",
        type=_positive_duration,
        default="10s",
        help="Prometheus telemetry polling interval (default: 10s)",
    )
    parser.add_argument(
        "--require-telemetry",
        action="store_true",
        help="Mark run incomplete (exit 2) if telemetry coverage is missing",
    )
    parser.add_argument(
        "--min-telemetry-coverage",
        type=float,
        default=None,
        help="Minimum required telemetry window coverage in [0.0, 1.0]",
    )

    # Bounds, warmup & timeouts
    parser.add_argument(
        "--warmup",
        type=_nonneg_duration,
        default="0s",
        help="Pre-soak warmup duration excluded from steady baseline (default: 0s)",
    )
    parser.add_argument(
        "--warmup-requests",
        type=int,
        default=0,
        help="Optional warmup request count cap (default: 0)",
    )
    parser.add_argument(
        "--request-timeout",
        type=_positive_duration,
        default="60s",
        help="Per-request timeout duration (default: 60s)",
    )
    parser.add_argument(
        "--drain-timeout",
        type=_nonneg_duration,
        default="30s",
        help="Bounded drain timeout after soak end or interruption (default: 30s)",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=None,
        help="Optional maximum inflight request concurrency (>= 1)",
    )
    parser.add_argument(
        "--max-retained-events",
        type=int,
        default=5000,
        help="Maximum bounded in-memory request events retained (default: 5000)",
    )
    parser.add_argument(
        "--max-events-file-bytes",
        type=int,
        default=None,
        help="Optional byte cap for details/request_events.jsonl",
    )
    parser.add_argument(
        "--capture-chunks",
        action="store_true",
        help="Capture bounded SSE chunk arrival offsets in request events",
    )
    parser.add_argument(
        "--stall-threshold-ms",
        type=float,
        default=2000.0,
        help="Inter-chunk gap threshold in ms counted as a stream stall (default: 2000.0)",
    )

    # Steady-state & degradation/recovery rules
    parser.add_argument(
        "--steady-windows",
        type=int,
        default=3,
        help="Number of initial post-warmup windows used as steady baseline (default: 3)",
    )
    parser.add_argument(
        "--latency-stat",
        choices=["mean", "p50", "p95", "p99"],
        default="p95",
        help="Latency summary statistic used for degradation checks (default: p95)",
    )
    parser.add_argument(
        "--ttft-degradation-pct",
        type=_optional_threshold_pct,
        default=50.0,
        help="TTFT percentage increase threshold (>=) or 'none' (default: 50.0)",
    )
    parser.add_argument(
        "--tpot-degradation-pct",
        type=_optional_threshold_pct,
        default=50.0,
        help="TPOT percentage increase threshold (>=) or 'none' (default: 50.0)",
    )
    parser.add_argument(
        "--throughput-drop-pct",
        type=_optional_threshold_pct,
        default=30.0,
        help="Output throughput drop percentage threshold (>=) or 'none' (default: 30.0)",
    )
    parser.add_argument(
        "--max-error-rate-pct",
        type=_optional_threshold_pct,
        default=5.0,
        help="Maximum error rate percentage threshold (>=) or 'none' (default: 5.0)",
    )
    parser.add_argument(
        "--consecutive-windows",
        type=int,
        default=2,
        help="Consecutive breached windows required to confirm degradation (default: 2)",
    )
    parser.add_argument(
        "--recovery-timeout",
        type=_nonneg_duration,
        default="300s",
        help="Maximum allowed duration from anomaly start to recovery (default: 300s)",
    )
    parser.add_argument(
        "--allow-process-restart",
        action="store_true",
        help="Do not fail soak gate when a server process restart is detected",
    )

    # Outputs
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=None,
        help="Directory to write windows.jsonl, soak_summary.json, soak_report.md, and details/",
    )
    parser.add_argument(
        "--record-requests",
        type=str,
        default=None,
        help="Optional explicit JSONL path for A08 request drilldown events",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="default",
        help="Optional run label recorded in summary metadata",
    )
    parser.add_argument(
        "--service-version",
        type=str,
        default=None,
        help="Optional service version metadata",
    )
    parser.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="CLI output format (default: text)",
    )
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> SoakConfig:
    return SoakConfig(
        payload_path=args.payload_path,
        qps=args.qps,
        replay_trace=args.replay_trace,
        speed=args.speed,
        loop_trace=bool(args.loop_trace),
        start_ms=args.start_ms,
        end_ms=args.end_ms,
        request_types=_flatten(args.request_type),
        sample_count=args.sample_count,
        sample_ratio=args.sample_ratio,
        redact_fields=_flatten(args.redact_fields),
        preserve_stream_mode=bool(args.preserve_stream_mode),
        duration=args.duration,
        window=args.window,
        warmup=args.warmup,
        warmup_requests=args.warmup_requests,
        request_timeout=args.request_timeout,
        drain_timeout=args.drain_timeout,
        max_concurrency=args.max_concurrency,
        max_retained_events=args.max_retained_events,
        max_events_file_bytes=args.max_events_file_bytes,
        capture_chunks=bool(args.capture_chunks),
        stall_threshold_ms=float(args.stall_threshold_ms),
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        override_payload=args.override_payload,
        seed=args.seed,
        metrics_url=args.metrics_url,
        telemetry_interval=args.telemetry_interval,
        require_telemetry=bool(args.require_telemetry),
        min_telemetry_coverage=args.min_telemetry_coverage,
        steady_windows=args.steady_windows,
        latency_stat=args.latency_stat,
        ttft_degradation_pct=args.ttft_degradation_pct,
        tpot_degradation_pct=args.tpot_degradation_pct,
        throughput_drop_pct=args.throughput_drop_pct,
        max_error_rate_pct=args.max_error_rate_pct,
        consecutive_windows=args.consecutive_windows,
        recovery_timeout=args.recovery_timeout,
        allow_process_restart=bool(args.allow_process_restart),
        result_dir=args.result_dir,
        record_requests=args.record_requests,
        label=args.label,
        service_version=args.service_version,
    )


def render_text_summary(result: SoakResult) -> str:
    s = result.summary
    rec = s.get("reconciliation") or {}
    base = s.get("baseline") or {}
    tl = s.get("phase_timeline") or {}
    tel = s.get("telemetry_coverage") or {}
    rst = s.get("process_restart") or {}
    leak = s.get("leak_assessment") or {}
    anomalies = s.get("anomalies") or []
    violations = s.get("violations") or []
    inc_reasons = (s.get("verdict") or {}).get("incomplete_reasons") or []

    lines = [
        (
            f"Soak Run {result.run_id}: status={result.status} "
            f"passed={result.passed} exit_code={result.exit_code}"
        ),
        (
            f"Mode: {tl.get('mode')} windows={s.get('window_count')} "
            f"duration_s={tl.get('actual_measurement_duration_s')} "
            f"(configured={tl.get('configured_duration_s')}) "
            f"interrupt={s.get('interrupt_reason')}"
        ),
        (
            f"Reconciliation: arrived={rec.get('arrived_requests')} "
            f"success={rec.get('completed_success')} "
            f"failed={rec.get('completed_failed')} "
            f"incomplete={rec.get('incomplete_requests')} "
            f"timeouts={rec.get('timeout_count')} stalls={rec.get('stall_count')} "
            f"peak_inflight={rec.get('peak_inflight')} reconciled={rec.get('reconciled')}"
        ),
        (
            f"Steady Baseline ({base.get('steady_windows')} win, {base.get('latency_stat')}): "
            f"ttft_ms={base.get('ttft_ms')} tpot_ms={base.get('tpot_ms')} "
            f"output_tps={base.get('output_throughput_tps')} err_pct={base.get('error_rate_pct')}"
        ),
        (
            f"Telemetry & Leak: coverage={tel.get('overall_coverage')} "
            f"restart={rst.get('status')} "
            f"observed_sustained_growth={leak.get('observed_sustained_growth')} "
            f"proven_resource_leak={leak.get('proven_resource_leak')}"
        ),
    ]
    if anomalies:
        for anom in anomalies:
            lines.append(
                f"Anomaly #{anom.get('anomaly_id')}: windows=[{anom.get('start_window')}..{anom.get('end_window')}] "
                f"peak={anom.get('peak_window')} recovered={anom.get('recovered')} "
                f"recovery_time_s={anom.get('recovery_time_s')} "
                f"within_timeout={anom.get('within_recovery_timeout')} "
                f"reasons={anom.get('reasons')}"
            )
    for v in violations:
        lines.append(f"Violation [{v.get('type')}]: {v.get('message')}")
    for r in inc_reasons:
        lines.append(f"Incomplete Reason: {r}")
    if result.artifacts:
        lines.append(
            f"Artifacts: windows={result.artifacts.get('windows_path')} "
            f"summary={result.artifacts.get('summary_path')}"
        )
    return "\n".join(lines)


async def _run_with_signal_handling(config: SoakConfig) -> SoakResult:
    cancel_ev = asyncio.Event()
    loop = asyncio.get_running_loop()
    installed = False

    def _on_sigint() -> None:
        cancel_ev.set()

    try:
        loop.add_signal_handler(signal.SIGINT, _on_sigint)
        installed = True
    except (NotImplementedError, ValueError, RuntimeError):
        installed = False

    try:
        return await run_soak(config, cancel_event=cancel_ev)
    finally:
        if installed:
            try:
                loop.remove_signal_handler(signal.SIGINT)
            except (NotImplementedError, ValueError, RuntimeError):
                pass


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    config = config_from_args(args)
    try:
        result = asyncio.run(_run_with_signal_handling(config))
    except (SoakConfigError, FileNotFoundError, OSError, ValueError) as exc:
        if args.format == "json":
            print(
                json.dumps(
                    sanitize_json_value(
                        {
                            "status": "error",
                            "passed": None,
                            "exit_code": 2,
                            "error": str(exc),
                        }
                    ),
                    ensure_ascii=False,
                    indent=2,
                )
            )
        print(f"Soak pre-flight error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Soak run interrupted.", file=sys.stderr)
        return 2

    if args.format == "json":
        print(
            json.dumps(
                sanitize_json_value(result.summary),
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(render_text_summary(result))

    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
