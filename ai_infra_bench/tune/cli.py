"""CLI entry point for inference service configuration search (``aib tune``, Task A11)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from ai_infra_bench.monitor.sanitize import sanitize_json_value
from ai_infra_bench.tune.runner import (
    TuneConfigError,
    build_dry_run_summary,
    format_dry_run_text,
    format_tune_report_text,
    load_tune_config,
    run_tune,
)


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected integer >= 1, got {value!r}"
        ) from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"expected integer >= 1, got {parsed}")
    return parsed


def _positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected number > 0, got {value!r}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"expected number > 0, got {parsed}")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="aib tune",
        description=(
            "Search and compare inference server configurations under correctness, "
            "SLO latency, and budget constraints."
        ),
    )
    parser.add_argument(
        "config",
        type=Path,
        help="Path to the tune search YAML configuration file",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview deduplicated candidates, estimated requests, and skip reasons without executing requests or starting servers",
    )
    parser.add_argument(
        "--budget-requests",
        type=_positive_int,
        default=None,
        help="Maximum total HTTP inference requests allowed across the search",
    )
    parser.add_argument(
        "--budget-seconds",
        type=_positive_float,
        default=None,
        help="Maximum wall-clock seconds allowed for the search",
    )
    parser.add_argument(
        "--max-candidates",
        type=_positive_int,
        default=None,
        help="Maximum number of valid deduplicated candidates to evaluate",
    )
    parser.add_argument(
        "--max-concurrency",
        type=_positive_int,
        default=None,
        help="Hard cap on request concurrency across workloads and SLO searches",
    )
    parser.add_argument(
        "--repeats",
        type=_positive_int,
        default=None,
        help="Number of repeat rounds per candidate (median Goodput reported)",
    )
    parser.add_argument(
        "--mode",
        choices=["same_load", "capacity"],
        default=None,
        help="Comparison mode: fixed same_load or per-config capacity search",
    )
    parser.add_argument(
        "--comparison-baseline",
        type=str,
        default=None,
        help="Path to baseline results dir/file or baseline candidate ID for correctness comparison",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to store isolated trial directories, checkpoints, and tune reports",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Explicit path for checkpoint JSON (default: <output-dir>/checkpoint.json)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an existing checkpoint file",
    )
    parser.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Output format for stdout (default: text)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional file path to write JSON or text output",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", "EMPTY"),
        help="Bearer token for endpoints (default: OPENAI_API_KEY or EMPTY; never saved to disk)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model name override",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    try:
        cfg = load_tune_config(
            args.config,
            model_override=args.model,
            mode_override=args.mode,
            repeats_override=args.repeats,
            budget_requests_override=args.budget_requests,
            budget_seconds_override=args.budget_seconds,
            max_candidates_override=args.max_candidates,
            max_concurrency_override=args.max_concurrency,
            output_dir_override=args.output_dir,
            baseline_override=args.comparison_baseline,
        )
    except TuneConfigError as exc:
        print(f"ERROR: invalid tune config: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        preview = build_dry_run_summary(cfg)
        rendered = (
            json.dumps(preview, indent=2, ensure_ascii=False) + "\n"
            if args.format == "json"
            else format_dry_run_text(preview)
        )
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered, encoding="utf-8")
        print(rendered, end="")
        return 0

    try:
        result = asyncio.run(
            run_tune(
                cfg,
                api_key=args.api_key,
                checkpoint_path=args.checkpoint,
                resume=bool(args.resume),
            )
        )
    except TuneConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("ERROR: interrupted", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: tune execution failed: {exc}", file=sys.stderr)
        return 2

    payload: dict[str, Any] = sanitize_json_value(asdict(result))
    rendered = (
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        if args.format == "json"
        else format_tune_report_text(result)
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return int(result.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
