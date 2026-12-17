"""CLI entry point for automatic badcase minimization (``aib minimize``)."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from ai_infra_bench.badcase.minimizer import minimize_badcase
from ai_infra_bench.badcase.schema import BadcaseConfigError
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


def _unit_interval_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid number: {value!r}") from exc
    if not math.isfinite(parsed) or parsed < 0.0 or parsed > 1.0:
        raise argparse.ArgumentTypeError("must be in [0.0, 1.0]")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="aib minimize",
        description="Automatically minimize a failing Badcase YAML v1 test case while preserving fault signature.",
    )
    parser.add_argument(
        "cases_yaml",
        help="Path to input badcase YAML v1 file (never mutated)",
    )
    parser.add_argument(
        "--case-id",
        default=None,
        help="Target case_id to minimize (optional if file has a single case)",
    )
    parser.add_argument(
        "--max-requests",
        type=_positive_int,
        default=200,
        help="Strict upper bound on total HTTP requests across baseline + search + verify (default: 200)",
    )
    parser.add_argument(
        "--verify-attempts",
        type=_nonneg_int,
        default=2,
        help="Attempts reserved out of --max-requests for final independent re-verification (default: 2)",
    )
    parser.add_argument(
        "--attempts",
        type=_positive_int,
        default=None,
        help="Attempts per evaluation (default: case.attempts or 1)",
    )
    parser.add_argument(
        "--min-repro-rate",
        type=_unit_interval_float,
        default=None,
        help="Minimum reproduction rate in [0.0, 1.0] for flaky failures",
    )
    parser.add_argument(
        "--concurrency",
        type=_positive_int,
        default=1,
        help="Initial concurrency level for reproducing the fault (default: 1)",
    )
    parser.add_argument(
        "--min-concurrency",
        type=_positive_int,
        default=1,
        help="Minimum concurrency to probe in Stage 5 (default: 1)",
    )
    parser.add_argument(
        "--timeout-s",
        type=_positive_float,
        default=120.0,
        help="Overall wall-clock budget in seconds (default: 120.0)",
    )
    parser.add_argument(
        "--request-timeout",
        type=_positive_float,
        default=30.0,
        help="Per-request HTTP timeout in seconds (default: 30.0)",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:30000",
        type=sanitize_url,
        help="Endpoint base URL (default: http://127.0.0.1:30000)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional model name overriding payload model",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", "EMPTY"),
        help="Bearer API key (default: OPENAI_API_KEY or EMPTY)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reduced"),
        help="Output directory for minimized cases.yaml, report.json, and repro.sh (default: reduced)",
    )
    parser.add_argument(
        "--target-rule",
        default=None,
        help="Optional specific assertion rule name to match",
    )
    parser.add_argument(
        "--override-payload",
        default=None,
        help="Optional JSON object string overriding top-level request fields",
    )
    parser.add_argument(
        "--allow-custom-checker",
        action="store_true",
        help="Explicitly allow executing local custom_checker Python functions",
    )
    parser.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Stdout output format (default: text)",
    )
    return parser.parse_args(argv)


def _render_text(report: dict[str, Any]) -> str:
    stats = report.get("stats") or {}
    budget = report.get("budget") or {}
    sig = report.get("target_signature") or {}
    repro = report.get("repro_commands") or {}
    artifacts = report.get("artifacts") or {}
    lines = [
        (
            f"Minimize: status={report.get('status')} verified={report.get('verified')} "
            f"exit_code={report.get('exit_code')} stop_reason={report.get('stop_reason')}"
        ),
        (
            f"Target: case_id={(report.get('source') or {}).get('case_id')} "
            f"failure_type={sig.get('failure_type')} rules={sig.get('failed_rules')} "
            f"required_concurrency={report.get('required_concurrency')}"
        ),
        (
            f"Reduction: chars {stats.get('original_chars')} -> {stats.get('minimized_chars')} "
            f"({float(stats.get('char_reduction_ratio') or 0.0) * 100.0:.1f}%), "
            f"tokens_est {stats.get('original_tokens_est')} -> {stats.get('minimized_tokens_est')} "
            f"({float(stats.get('token_reduction_ratio') or 0.0) * 100.0:.1f}%)"
        ),
        (
            f"Budget: requests={budget.get('requests_used')}/{budget.get('max_requests')} "
            f"(baseline={budget.get('requests_baseline')}, search={budget.get('requests_search')}, "
            f"verify={budget.get('requests_verify')}), elapsed={budget.get('elapsed_s')}s"
        ),
        f"Steps accepted: {len(report.get('steps') or [])}",
        f"Artifacts: cases={artifacts.get('cases_yaml')}, report={artifacts.get('report_json')}, repro={artifacts.get('repro_sh')}",
    ]
    if repro.get("concurrent_repro"):
        lines.append(f"Concurrent Repro: {repro['concurrent_repro']}")
    elif repro.get("aib_badcase"):
        lines.append(f"Repro: {repro['aib_badcase']}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = asyncio.run(
            minimize_badcase(
                args.cases_yaml,
                case_id=args.case_id,
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.model,
                override_payload=args.override_payload,
                max_requests=args.max_requests,
                verify_attempts=args.verify_attempts,
                attempts=args.attempts,
                min_repro_rate=args.min_repro_rate,
                concurrency=args.concurrency,
                min_concurrency=args.min_concurrency,
                timeout_s=args.timeout_s,
                request_timeout_s=args.request_timeout,
                allow_custom_checker=args.allow_custom_checker,
                target_rule=args.target_rule,
                output_dir=args.output,
            )
        )
    except BadcaseConfigError as exc:
        print(f"Minimize configuration error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Minimize execution error: {exc}", file=sys.stderr)
        return 2

    if args.format == "json":
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(_render_text(report))
    return int(report.get("exit_code", 2))


if __name__ == "__main__":
    raise SystemExit(main())
