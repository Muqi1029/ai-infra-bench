"""CLI entry point for determinism and flaky fault measurement (``aib flaky``)."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from ai_infra_bench.badcase.flaky import run_flaky_matrix
from ai_infra_bench.badcase.schema import BadcaseConfigError, load_badcase_file
from ai_infra_bench.utils.req import sanitize_url


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {value!r}") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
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
    parser = argparse.ArgumentParser(
        prog="aib flaky",
        description="Run repeated badcase executions across concurrency levels to measure determinism and flaky faults.",
    )
    parser.add_argument(
        "cases_yaml",
        help="Path to badcase YAML v1 file",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        nargs="+",
        dest="case_ids",
        default=None,
        help="Filter to one or more case_id values",
    )
    parser.add_argument(
        "--tag",
        action="append",
        nargs="+",
        dest="tags",
        default=None,
        help="Filter to cases matching one or more tags",
    )
    parser.add_argument(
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
        "--repeat",
        type=_positive_int,
        default=1,
        help="Number of independent rounds per concurrency level (default: 1)",
    )
    parser.add_argument(
        "--attempts",
        type=_positive_int,
        default=None,
        help="Override per-case attempts per round",
    )
    parser.add_argument(
        "--concurrency-levels",
        "--max-concurrency",
        nargs="+",
        dest="concurrency_levels",
        type=_positive_int,
        default=[1],
        help="One or more max-concurrency levels to evaluate independently (default: 1)",
    )
    parser.add_argument(
        "--repro-rate-threshold",
        type=_unit_interval_float,
        default=None,
        help="Failure-rate threshold (>=) to trigger failure/repro gate (default: any failure > 0)",
    )
    parser.add_argument(
        "--min-valid-attempts",
        type=_positive_int,
        default=1,
        help="Minimum valid attempts required per concurrency/case bucket (default: 1)",
    )
    parser.add_argument(
        "--target-rule",
        default=None,
        help="Optional specific assertion rule name used for repro_rate_threshold gating",
    )
    parser.add_argument(
        "--logprob-atol",
        type=_nonneg_float,
        default=1e-2,
        help="Absolute tolerance for aligned logprob drift checks (default: 0.01)",
    )
    parser.add_argument(
        "--logprob-rtol",
        type=_nonneg_float,
        default=0.0,
        help="Relative tolerance for aligned logprob drift checks (default: 0.0)",
    )
    parser.add_argument(
        "--fail-on-nondeterminism",
        action="store_true",
        help="Return exit code 1 if non-stochastic attempts diverge or exceed logprob tolerance",
    )
    parser.add_argument(
        "--request-timeout",
        type=_positive_float,
        default=60.0,
        help="Per-request HTTP timeout in seconds (default: 60.0)",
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
        "--result-dir",
        type=Path,
        default=None,
        help="Output directory for summary.json and details/ (default: results/flaky/<stem>)",
    )
    parser.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Stdout output format (default: text)",
    )
    return parser.parse_args(argv)


def _fmt_pct(rate: float | None) -> str:
    if rate is None:
        return "null"
    return f"{rate * 100.0:.2f}%"


def _render_text(summary: dict[str, Any]) -> str:
    counts = summary.get("counts") or {}
    lines = [
        (
            f"Flaky Run: status={summary.get('status')} "
            f"passed={summary.get('passed')} exit_code={summary.get('exit_code')}"
        ),
        f"Result Dir: {summary.get('result_dir')}",
        (
            "Counts: "
            + ", ".join(
                f"{k}={counts.get(k, 0)}"
                for k in (
                    "planned_attempts",
                    "sent_attempts",
                    "valid_attempts",
                    "assertion_failed_attempts",
                    "request_errors",
                    "checker_errors",
                    "unverifiable_attempts",
                    "skipped_attempts",
                    "incomplete_attempts",
                )
            )
        ),
    ]
    for bucket in summary.get("buckets") or []:
        bc = bucket.get("counts") or {}
        det = bucket.get("determinism") or {}
        prov = bucket.get("provenance") or {}
        ref = prov.get("reference") or {}
        ratio = bucket.get("assertion_failure_ratio") or "N/A"
        pct = _fmt_pct(bucket.get("assertion_failure_rate"))
        lines.append(
            f"  - [c={bucket['concurrency_level']}] {bucket['case_id']} [{bucket['priority']}] "
            f"status={bucket['status']} passed={bucket['passed']} "
            f"fail={ratio} ({pct}) req_err={bc.get('request_errors', 0)} "
            f"ref={ref.get('source')}"
            + (f"({ref.get('attempt_id')})" if ref.get("attempt_id") else "")
        )
        lines.append(
            f"      exact_match={_fmt_pct(det.get('exact_match_rate'))} "
            f"token_match={_fmt_pct(det.get('token_match_rate'))} "
            f"sampling_mode={prov.get('sampling_mode')} "
            f"determinism_passed={det.get('determinism_passed')}"
        )
        if det.get("first_divergence"):
            div = det["first_divergence"]
            lines.append(
                f"      first_divergence: pos={div.get('position')} "
                f"attempt_id={div.get('attempt_id')} length_diff={div.get('length_diff')}"
            )
        lp_drift = det.get("logprob_drift") or {}
        if lp_drift.get("max_abs_logprob_diff") is not None:
            lines.append(
                f"      logprob_drift: max={lp_drift.get('max_abs_logprob_diff'):.6g} "
                f"mean={lp_drift.get('mean_abs_logprob_diff'):.6g} "
                f"within_tol={lp_drift.get('within_tolerance')}"
            )
        if prov.get("is_stochastic"):
            dist = bucket.get("distribution_observation") or {}
            lines.append(
                f"      distribution_observation: unique_responses={dist.get('unique_response_count')} "
                f"valid_responses={dist.get('valid_responses')}"
            )
    return "\n".join(lines)


async def _run_cli(args: argparse.Namespace) -> dict[str, Any]:
    suite = load_badcase_file(
        args.cases_yaml,
        case_ids=_flatten(args.case_ids),
        tags=_flatten(args.tags),
        required_priorities=_flatten(args.required_priorities),
        required_case_ids=_flatten(args.required_case_ids),
    )
    result_dir = (
        args.result_dir
        if args.result_dir is not None
        else Path("results") / "flaky" / Path(args.cases_yaml).stem
    )
    return await run_flaky_matrix(
        suite,
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        result_dir=result_dir,
        concurrency_levels=args.concurrency_levels,
        repeat=args.repeat,
        attempts_override=args.attempts,
        allow_custom_checker=args.allow_custom_checker,
        request_timeout_s=args.request_timeout,
        override_payload=args.override_payload,
        repro_rate_threshold=args.repro_rate_threshold,
        min_valid_attempts=args.min_valid_attempts,
        target_rule=args.target_rule,
        logprob_atol=args.logprob_atol,
        logprob_rtol=args.logprob_rtol,
        fail_on_nondeterminism=args.fail_on_nondeterminism,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = asyncio.run(_run_cli(args))
    except BadcaseConfigError as exc:
        print(f"Flaky configuration error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Flaky execution error: {exc}", file=sys.stderr)
        return 2

    if args.format == "json":
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(_render_text(summary))
    return int(summary.get("exit_code", 2))


if __name__ == "__main__":
    raise SystemExit(main())
