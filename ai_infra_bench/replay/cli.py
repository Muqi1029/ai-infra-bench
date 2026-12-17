"""CLI entry point for timestamped trace replay (``aib replay``)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from typing import Any, Sequence

from ai_infra_bench.monitor.sanitize import sanitize_json_value
from ai_infra_bench.replay.runner import ReplayResult, run_replay
from ai_infra_bench.replay.schema import ReplayConfigError, TraceValidationError
from ai_infra_bench.utils.client import BENCH_AIOHTTP_TIMEOUT_SECONDS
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


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="aib replay",
        description="Replay timestamped JSONL traffic traces against an OpenAI-compatible endpoint.",
    )
    parser.add_argument(
        "traffic_jsonl",
        help="Path to timestamped JSONL trace file",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Replay speed multiplier (> 0, default: 1.0)",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=32,
        help="Maximum inflight concurrent requests (>= 1, default: 32)",
    )
    parser.add_argument(
        "--start-ms",
        type=float,
        default=None,
        help="Optional inclusive trace timestamp lower bound in ms",
    )
    parser.add_argument(
        "--end-ms",
        type=float,
        default=None,
        help="Optional inclusive trace timestamp upper bound in ms",
    )
    parser.add_argument(
        "--sample-count",
        type=int,
        default=None,
        help="Deterministic session-preserving target request count",
    )
    parser.add_argument(
        "--sample-ratio",
        type=float,
        default=None,
        help="Deterministic session-preserving unit sampling ratio in (0, 1]",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic sampling and pseudonymization (default: 42)",
    )
    parser.add_argument(
        "--request-type",
        nargs="+",
        action="append",
        default=None,
        help="Filter to one or more request types (e.g. chat completions tool)",
    )
    parser.add_argument(
        "--redact-fields",
        nargs="+",
        action="append",
        default=None,
        help="Field names or dotted paths to consistently pseudonymize (e.g. user metadata.user_id)",
    )

    stream_group = parser.add_mutually_exclusive_group()
    stream_group.add_argument(
        "--preserve-stream-mode",
        dest="preserve_stream_mode",
        action="store_true",
        default=True,
        help="Preserve explicit stream: false in trace rows (default)",
    )
    stream_group.add_argument(
        "--force-stream",
        dest="preserve_stream_mode",
        action="store_false",
        help="Force streaming mode even for trace rows specifying stream: false",
    )

    parser.add_argument(
        "--base-url",
        default="127.0.0.1:30000",
        type=sanitize_url,
        help="Target OpenAI-compatible server base URL (default: 127.0.0.1:30000)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model name overriding payload.model",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", "JustKeepMe"),
        help="Bearer token (default: $OPENAI_API_KEY or JustKeepMe)",
    )
    parser.add_argument(
        "--override-payload",
        type=_override_payload_arg,
        default=None,
        help="Optional JSON object overriding top-level request fields",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=BENCH_AIOHTTP_TIMEOUT_SECONDS,
        help="Total timeout in seconds for each request",
    )
    parser.add_argument(
        "--max-failure-rate",
        type=float,
        default=None,
        help="Optional maximum allowed HTTP failure rate in [0, 1] (exit 1 if exceeded)",
    )
    parser.add_argument(
        "--result-dir",
        type=str,
        default=None,
        help="Optional directory to write replay_summary.json and details/*.events.jsonl",
    )
    parser.add_argument(
        "--record-requests",
        type=str,
        default=None,
        help="Optional JSONL path to record per-request A08 telemetry events",
    )
    parser.add_argument(
        "--capture-chunks",
        action="store_true",
        help="Capture bounded streaming chunk arrival offsets in --record-requests JSONL",
    )
    parser.add_argument(
        "--label",
        type=str,
        default=None,
        help="Optional run label recorded in summary metadata",
    )
    parser.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Output format (default: text)",
    )
    return parser.parse_args(argv)


def render_text_summary(result: ReplayResult) -> str:
    s = result.summary
    meta = s.get("metadata") or {}
    lag = s.get("schedule_lag_ms") or {}
    cache = s.get("cache_distribution") or {}
    tok = s.get("token_distributions") or {}
    redaction = meta.get("redaction") or {}
    lines = [
        (
            f"Replay Run {result.run_id}: status={result.status} "
            f"passed={result.passed} exit_code={result.exit_code}"
        ),
        (
            f"Trace: source={meta.get('source_path')} digest={meta.get('trace_digest')} "
            f"selected={meta.get('selected_count')}/{meta.get('total_lines')} "
            f"sessions={meta.get('session_count')} standalone={meta.get('standalone_count')} "
            f"speed={meta.get('speed')}x max_concurrency={meta.get('max_concurrency')}"
        ),
        (
            f"Requests: total={s.get('total_requests')} succeeded={s.get('successful_requests')} "
            f"failed={s.get('failed_requests')} (transport={s.get('transport_failures')}, "
            f"http={s.get('http_failures')}) peak_inflight={s.get('peak_inflight_concurrency')}"
        ),
        (
            f"Arrival Rate (rps): target={s.get('target_arrival_rate_rps')} "
            f"actual={s.get('actual_arrival_rate_rps')} "
            f"completed={s.get('completed_throughput_rps')}"
        ),
        (
            f"Schedule Lag (ms): mean={lag.get('mean')} p95={lag.get('p95')} "
            f"max={lag.get('max')}"
        ),
        (
            f"Tokens: prompt_total={tok.get('total_prompt_tokens')} "
            f"completion_total={tok.get('total_completion_tokens')}"
        ),
        (
            f"Cache: hit={cache.get('hit')} miss={cache.get('miss')} "
            f"unknown={cache.get('unknown')} hit_rate_known_pct={cache.get('hit_rate_known_pct')}"
        ),
    ]
    if redaction.get("redact_fields") or redaction.get("stripped_credentials"):
        lines.append(
            f"Redaction: fields={redaction.get('redact_fields')} "
            f"pseudonymized={redaction.get('pseudonymized_occurrences')} "
            f"stripped_credentials={redaction.get('stripped_credentials')}"
        )
    for warn in result.warnings:
        lines.append(f"Warning: {warn}")
    if result.artifacts:
        lines.append(f"Artifacts: summary={result.artifacts.get('summary_path')}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    collector = None
    event_cb = None
    if getattr(args, "record_requests", None):
        from ai_infra_bench.performance.request_events import RequestEventCollector

        if not str(args.record_requests).lower().endswith(".jsonl"):
            print(
                "Replay pre-flight error: --record-requests must end with .jsonl",
                file=sys.stderr,
            )
            return 2
        collector = RequestEventCollector(
            args.record_requests,
            run_id=f"replay_{os.getpid()}",
            capture_chunks=bool(getattr(args, "capture_chunks", False)),
        )
        event_cb = collector.make_core_callback(
            load_point="replay", round_num=1, role="replay"
        )

    try:
        result = asyncio.run(
            run_replay(
                trace_path=args.traffic_jsonl,
                base_url=args.base_url,
                model=args.model,
                api_key=args.api_key,
                override_payload=args.override_payload,
                speed=args.speed,
                max_concurrency=args.max_concurrency,
                start_ms=args.start_ms,
                end_ms=args.end_ms,
                request_types=_flatten(args.request_type),
                sample_count=args.sample_count,
                sample_ratio=args.sample_ratio,
                seed=args.seed,
                redact_fields=_flatten(args.redact_fields),
                preserve_stream_mode=args.preserve_stream_mode,
                request_timeout=args.request_timeout,
                max_failure_rate=args.max_failure_rate,
                result_dir=args.result_dir,
                label=args.label,
                on_request_event=event_cb,
            )
        )
    except (
        TraceValidationError,
        ReplayConfigError,
        FileNotFoundError,
        OSError,
        ValueError,
    ) as exc:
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
        print(f"Replay pre-flight error: {exc}", file=sys.stderr)
        return 2
    finally:
        if collector is not None:
            collector.close()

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
