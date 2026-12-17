"""CLI entry point for correctness under load (``aib stress``)."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from ai_infra_bench.specialty.generators import GROUP_ALIASES, SPECIALTY_GROUPS
from ai_infra_bench.stress.runner import (
    StressConfigError,
    StressRunConfig,
    execute_stress_run,
    parse_duration_seconds,
)
from ai_infra_bench.utils.req import sanitize_url


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {value!r}") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def _nonneg_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {value!r}") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return parsed


def _positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid number: {value!r}") from exc
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be a finite number > 0")
    return parsed


def _nonneg_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid number: {value!r}") from exc
    if not math.isfinite(parsed) or parsed < 0.0:
        raise argparse.ArgumentTypeError("must be a finite number >= 0")
    return parsed


def _unit_interval_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid number: {value!r}") from exc
    if not math.isfinite(parsed) or parsed < 0.0 or parsed > 1.0:
        raise argparse.ArgumentTypeError("must be in [0.0, 1.0]")
    return parsed


def _positive_duration(value: str) -> float:
    try:
        return parse_duration_seconds(value, field_name="duration")
    except StressConfigError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _nonneg_duration(value: str) -> float:
    try:
        return parse_duration_seconds(value, field_name="duration", allow_zero=True)
    except StressConfigError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _flatten(nested: Sequence[Sequence[str]] | None) -> list[str] | None:
    if not nested:
        return None
    out: list[str] = []
    for group in nested:
        for item in group:
            if item not in out:
                out.append(item)
    return out or None


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    valid_group_choices = sorted(set(SPECIALTY_GROUPS) | set(GROUP_ALIASES))
    parser = argparse.ArgumentParser(
        prog="aib stress",
        description=(
            "Run coordinated background load and periodic correctness probes "
            "across concurrency or QPS tiers."
        ),
    )

    # Background workload
    parser.add_argument(
        "--workload",
        default=None,
        help="Path/glob to background traffic JSON/JSONL file",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Optional synthetic background user prompt when --workload is omitted",
    )
    parser.add_argument(
        "--dataset",
        choices=["random", "gsm8k", "gpqa", "sharegpt"],
        default=None,
        help="Optional packaged/random background dataset when --workload is omitted",
    )
    parser.add_argument(
        "--input-len",
        type=_positive_int,
        default=512,
        help="Background random/ShareGPT input length (default: 512)",
    )
    parser.add_argument(
        "--output-len",
        type=_nonneg_int,
        default=64,
        help="Background random/ShareGPT output length (default: 64)",
    )
    parser.add_argument(
        "--num-requests",
        type=_positive_int,
        default=100,
        help="Background request pool size for --prompt/--dataset (default: 100)",
    )

    # Probe suite & filters
    parser.add_argument(
        "--cases",
        default=None,
        help="Path to A01 badcase YAML v1 file for periodic correctness probes",
    )
    parser.add_argument(
        "--specialty-groups",
        nargs="+",
        choices=valid_group_choices,
        default=None,
        help="Built-in A02 specialty groups compatible with A04 concurrent stress",
    )
    parser.add_argument(
        "--allow-isolated-specialty",
        action="store_true",
        help="Explicitly override A04 rejection of isolated-only specialty groups",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        nargs="+",
        dest="case_ids",
        default=None,
        help="Filter probe cases by case_id",
    )
    parser.add_argument(
        "--tag",
        action="append",
        nargs="+",
        dest="tags",
        default=None,
        help="Filter probe cases by tag",
    )
    parser.add_argument(
        "--required-priorities",
        "--required-priority",
        action="append",
        nargs="+",
        dest="required_priorities",
        default=None,
        help="Priorities treated as required gates (default: from YAML or P0)",
    )
    parser.add_argument(
        "--required-case-id",
        action="append",
        nargs="+",
        dest="required_case_ids",
        default=None,
        help="Additional case_id values treated as required gates",
    )
    parser.add_argument(
        "--allow-custom-checker",
        action="store_true",
        help="Explicitly allow executing local custom_checker Python functions",
    )

    # Load tiers & scheduling
    parser.add_argument(
        "--max-concurrency",
        "--concurrency",
        dest="max_concurrency",
        nargs="+",
        type=_positive_int,
        default=None,
        help="Background concurrency tier(s) (e.g. --max-concurrency 1 8 32 64)",
    )
    parser.add_argument(
        "--qps",
        nargs="+",
        type=_positive_float,
        default=None,
        help="Background open-loop QPS tier(s)",
    )
    parser.add_argument(
        "--burstiness",
        type=_nonneg_float,
        default=1.0,
        help="QPS arrival burstiness (1.0=Poisson, 0=constant; default: 1.0)",
    )
    parser.add_argument(
        "--duration",
        type=_positive_duration,
        default=60.0,
        help="Measured duration PER TIER (e.g. 30s, 5m, 1h, or seconds; default: 60s)",
    )
    parser.add_argument(
        "--probe-interval",
        type=_positive_duration,
        default=5.0,
        help="Interval between probe ticks (e.g. 5s, 500ms; default: 5s)",
    )
    parser.add_argument(
        "--probe-concurrency",
        type=_positive_int,
        default=1,
        help="Independent limited probe concurrency (default: 1)",
    )
    parser.add_argument(
        "--probe-mode",
        choices=["all", "round_robin"],
        default="all",
        help="Dispatch all selected cases per tick ('all') or cycle one per tick ('round_robin')",
    )
    parser.add_argument(
        "--total-inflight-cap",
        type=_positive_int,
        default=None,
        help="Explicit total inflight cap across background + probe (default: tier_concurrency + probe_concurrency)",
    )
    parser.add_argument(
        "--warmup-requests",
        type=_nonneg_int,
        default=0,
        help="Number of warmup requests before tier timing starts (default: 0)",
    )
    parser.add_argument(
        "--probe-timeout",
        type=_positive_duration,
        default=30.0,
        help="Per-probe HTTP timeout in seconds or duration string (default: 30s)",
    )
    parser.add_argument(
        "--request-timeout",
        type=_positive_duration,
        default=60.0,
        help="Per-background-request HTTP timeout in seconds or duration string (default: 60s)",
    )
    parser.add_argument(
        "--drain-timeout",
        type=_nonneg_duration,
        default=10.0,
        help="Bounded drain timeout after each tier ends (default: 10s)",
    )
    parser.add_argument(
        "--window-bucket-s",
        type=_positive_duration,
        default=10.0,
        help="Time offset bucket width for failure_windows correlation (default: 10s)",
    )

    # Gate thresholds
    parser.add_argument(
        "--min-valid-probes",
        type=_positive_int,
        default=1,
        help="Minimum valid probes required per tier (default: 1)",
    )
    parser.add_argument(
        "--min-overlap-probes",
        type=_positive_int,
        default=1,
        help="Minimum valid overlapped probes required per tier (default: 1)",
    )
    parser.add_argument(
        "--repro-rate-threshold",
        type=_unit_interval_float,
        default=None,
        help="Probe assertion failure-rate threshold (>=) to fail gate (default: any failure > 0)",
    )

    # Target & output
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:30000",
        type=sanitize_url,
        help="Target endpoint base URL (default: http://127.0.0.1:30000)",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", "EMPTY"),
        help="Bearer API key (default: OPENAI_API_KEY or EMPTY)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional model name overriding payload model",
    )
    parser.add_argument(
        "--override-payload",
        default=None,
        help="Optional JSON object overriding top-level request fields",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--label",
        default="default",
        help="Run label used in summaries and default output directory",
    )
    parser.add_argument(
        "--service-version",
        default=None,
        help="Optional tested service version string",
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=None,
        help="Directory to write summary.json and details/{expected.json,probes.jsonl,background.jsonl}",
    )
    parser.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Output format (default: text)",
    )

    return parser.parse_args(argv)


def _render_text(summary: dict[str, Any]) -> str:
    counters = summary.get("counters") or {}
    bg = summary.get("background_metrics") or {}
    pm = summary.get("probe_metrics") or {}
    ov = summary.get("overlap_proof") or {}
    artifacts = summary.get("artifacts") or {}

    lines = [
        (
            f"Stress Run ({summary.get('run_id')}): "
            f"status={summary.get('status')} passed={summary.get('passed')} "
            f"exit_code={summary.get('exit_code')}"
        ),
        f"Result Dir: {artifacts.get('result_dir')}",
        (
            "Counters: "
            f"warmup={counters.get('issued_warmup_requests', 0)}, "
            f"bg={counters.get('issued_bg_requests', 0)}, "
            f"probe_reqs={counters.get('issued_probe_requests', 0)}, "
            f"total_issued={counters.get('total_issued_requests', 0)}, "
            f"peak_bg_inflight={counters.get('observed_peak_bg_inflight', 0)}, "
            f"peak_total_inflight={counters.get('observed_peak_total_inflight', 0)}, "
            f"missed_intervals={counters.get('missed_probe_intervals', 0)}"
        ),
        (
            "Background Overall: "
            f"total={bg.get('total_requests', 0)}, "
            f"ok={bg.get('successful_requests', 0)}, "
            f"failed={bg.get('failed_requests', 0)}, "
            f"failure_rate={bg.get('failure_rate')}, "
            f"rps={bg.get('request_throughput_rps')}, "
            f"output_tps={bg.get('output_throughput_tps')}"
        ),
        (
            "Probes Overall: "
            f"sent={pm.get('sent_probes', 0)}, "
            f"valid={pm.get('valid_probes', 0)}, "
            f"passed={pm.get('passed_probes', 0)}, "
            f"failed={pm.get('assertion_failed_probes', 0)}, "
            f"req_errors={pm.get('request_errors', 0)}, "
            f"accuracy={pm.get('probe_accuracy')}, "
            f"overlap_count={ov.get('overlap_count', 0)}"
        ),
    ]

    for tier in summary.get("tiers") or []:
        t_bg = tier.get("background_metrics") or {}
        t_pm = tier.get("probe_metrics") or {}
        t_ov = tier.get("overlap_proof") or {}
        t_ct = tier.get("counters") or {}
        lines.append(
            f"  - [{tier.get('tier_label')}] status={tier.get('status')} "
            f"passed={tier.get('passed')} exit={tier.get('exit_code')} "
            f"bg_ok={t_bg.get('successful_requests', 0)}/{t_bg.get('total_requests', 0)} "
            f"peak_bg={t_ct.get('observed_peak_bg_inflight', 0)} "
            f"probes={t_pm.get('passed_probes', 0)}/{t_pm.get('judged_probes', 0)} "
            f"overlap={t_ov.get('overlap_count', 0)} "
            f"req_err={t_pm.get('request_errors', 0)}"
        )

    if pm.get("first_failure_request_id"):
        lines.append(
            f"First Failure: request_id={pm.get('first_failure_request_id')} "
            f"case_id={pm.get('first_failure_case_id')} "
            f"tier={pm.get('first_failure_tier')} "
            f"bg_inflight_at_dispatch={pm.get('first_failure_bg_inflight_at_dispatch')}"
        )

    reasons = summary.get("incomplete_reasons") or []
    if reasons:
        lines.append("Incomplete Reasons: " + "; ".join(str(r) for r in reasons))

    return "\n".join(lines)


def _config_from_args(args: argparse.Namespace) -> StressRunConfig:
    return StressRunConfig(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        override_payload=args.override_payload,
        seed=args.seed,
        label=args.label,
        service_version=args.service_version,
        workload_path=args.workload,
        prompt=args.prompt,
        dataset=args.dataset,
        input_len=args.input_len,
        output_len=args.output_len,
        num_requests=args.num_requests,
        burstiness=args.burstiness,
        cases_path=args.cases,
        specialty_groups=args.specialty_groups,
        allow_isolated_specialty=bool(args.allow_isolated_specialty),
        case_ids=_flatten(args.case_ids),
        tags=_flatten(args.tags),
        required_priorities=_flatten(args.required_priorities),
        required_case_ids=_flatten(args.required_case_ids),
        allow_custom_checker=bool(args.allow_custom_checker),
        max_concurrency=args.max_concurrency,
        qps=args.qps,
        duration_s=args.duration,
        probe_interval_s=args.probe_interval,
        probe_concurrency=args.probe_concurrency,
        probe_mode=args.probe_mode,
        total_inflight_cap=args.total_inflight_cap,
        warmup_requests=args.warmup_requests,
        probe_timeout_s=args.probe_timeout,
        request_timeout_s=args.request_timeout,
        drain_timeout_s=args.drain_timeout,
        window_bucket_s=args.window_bucket_s,
        min_valid_probes=args.min_valid_probes,
        min_overlap_probes=args.min_overlap_probes,
        repro_rate_threshold=args.repro_rate_threshold,
        result_dir=args.result_dir,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = _config_from_args(args)
    try:
        summary = asyncio.run(execute_stress_run(config))
    except StressConfigError as exc:
        print(f"Stress configuration error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Stress run interrupted by user.", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Stress execution error: {exc}", file=sys.stderr)
        return 2

    if args.format == "json":
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(_render_text(summary))
    return int(summary.get("exit_code", 2))


if __name__ == "__main__":
    raise SystemExit(main())
