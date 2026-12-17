"""CLI entry point for ``aib trend`` (A09)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence


def _nonnegative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return parsed


def _parse_case_ids(raw_values: Sequence[str]) -> list[str]:
    out: list[str] = []
    for item in raw_values:
        for part in str(item).split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in out:
                out.append(cleaned)
    return out


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="aib trend",
        description="Analyze multi-version performance and correctness trends offline.",
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="Ordered result files, directories, or label shorthands (results/<label>/)",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Base directory used to resolve label shorthands (default: results)",
    )
    parser.add_argument(
        "--baseline",
        default=None,
        help="Baseline version label, submission_id, session_id, or path (default: first version)",
    )
    parser.add_argument(
        "--sort-by",
        choices=["input_order", "time"],
        default="input_order",
        help="Order versions by user input sequence or timestamp (default: input_order)",
    )
    parser.add_argument(
        "--compare-mode",
        choices=["fixed_baseline", "adjacent", "both"],
        default="both",
        help="Comparison reference mode: fixed_baseline, adjacent, or both (default: both)",
    )
    parser.add_argument(
        "--stat",
        choices=["mean", "p50", "p95", "p99"],
        default="p95",
        help="Latency percentile/mean stat to track (default: p95)",
    )
    parser.add_argument(
        "--gpu-price-per-hour",
        type=_nonnegative_float,
        default=None,
        help="Hourly price per GPU for cost per 1M output tokens calculation",
    )
    parser.add_argument(
        "--currency",
        default=None,
        help="Currency code/symbol for GPU price (e.g. CNY, USD)",
    )
    parser.add_argument(
        "--gpu-count-override",
        type=_positive_int,
        default=None,
        help="Override GPU count across versions when computing per-GPU throughput & cost",
    )
    parser.add_argument(
        "--required-rounds",
        type=_positive_int,
        default=None,
        help="Require at least N contiguous rounds (1..N) per version in each group",
    )
    parser.add_argument(
        "--allow-different-repeat",
        action="store_true",
        help="Allow versions to have different repeat round counts when each is 1..N contiguous",
    )

    rules_group = parser.add_argument_group("Regression Threshold Rules (optional)")
    rules_group.add_argument(
        "--max-throughput-drop-pct",
        type=_nonnegative_float,
        default=None,
        help="Maximum allowed output throughput drop in %% (equality passes)",
    )
    rules_group.add_argument(
        "--max-goodput-drop-pct",
        type=_nonnegative_float,
        default=None,
        help="Maximum allowed request goodput drop in %% (equality passes)",
    )
    rules_group.add_argument(
        "--max-ttft-increase-pct",
        type=_nonnegative_float,
        default=None,
        help="Maximum allowed TTFT increase in %% (equality passes)",
    )
    rules_group.add_argument(
        "--max-tpot-increase-pct",
        type=_nonnegative_float,
        default=None,
        help="Maximum allowed TPOT increase in %% (equality passes)",
    )
    rules_group.add_argument(
        "--max-latency-increase-pct",
        "--max-e2e-increase-pct",
        dest="max_latency_increase_pct",
        type=_nonnegative_float,
        default=None,
        help="Maximum allowed E2E latency increase in %% (equality passes)",
    )
    rules_group.add_argument(
        "--max-failure-rate-increase-pp",
        type=_nonnegative_float,
        default=None,
        help="Maximum allowed failure rate increase in percentage points",
    )
    rules_group.add_argument(
        "--max-accuracy-drop-pp",
        type=_nonnegative_float,
        default=None,
        help="Maximum allowed dataset accuracy drop in percentage points",
    )
    rules_group.add_argument(
        "--require-case-id",
        action="append",
        default=[],
        help="Require specific case_id(s) to pass across candidate versions (repeatable or comma-separated)",
    )

    out_group = parser.add_argument_group("Output Options")
    out_group.add_argument(
        "--format",
        choices=["text", "json", "markdown"],
        default="text",
        help="Output format: text (default), json, or markdown",
    )
    out_group.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output file path",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    from ai_infra_bench.result import ResultFormatError
    from ai_infra_bench.trend.aggregator import (
        TrendError,
        build_trend_report,
        load_trend_version_from_path,
    )
    from ai_infra_bench.trend.report import (
        render_trend_json,
        render_trend_markdown,
        render_trend_text,
    )

    try:
        entries = [
            load_trend_version_from_path(
                p,
                input_order=idx,
                results_dir=args.results_dir,
            )
            for idx, p in enumerate(args.paths)
        ]
        rules = {
            "max_throughput_drop_pct": args.max_throughput_drop_pct,
            "max_goodput_drop_pct": args.max_goodput_drop_pct,
            "max_ttft_increase_pct": args.max_ttft_increase_pct,
            "max_tpot_increase_pct": args.max_tpot_increase_pct,
            "max_latency_increase_pct": args.max_latency_increase_pct,
            "max_failure_rate_increase_pp": args.max_failure_rate_increase_pp,
            "max_accuracy_drop_pp": args.max_accuracy_drop_pp,
        }
        report = build_trend_report(
            entries,
            baseline=args.baseline,
            sort_by=args.sort_by,
            compare_mode=args.compare_mode,
            stat=args.stat,
            rules=rules,
            required_case_ids=_parse_case_ids(args.require_case_id),
            gpu_price_per_hour=args.gpu_price_per_hour,
            currency=args.currency,
            gpu_count_override=args.gpu_count_override,
            required_rounds=args.required_rounds,
            allow_different_repeat=args.allow_different_repeat,
        )
    except (ResultFormatError, TrendError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.format == "json":
        rendered = render_trend_json(report)
    elif args.format == "markdown":
        rendered = render_trend_markdown(report)
    else:
        rendered = render_trend_text(report)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    return int(report["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
