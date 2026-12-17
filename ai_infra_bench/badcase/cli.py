"""CLI entry point for ``aib badcase``."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from ai_infra_bench.badcase.runner import execute_badcases
from ai_infra_bench.badcase.schema import BadcaseConfigError, load_badcase_file
from ai_infra_bench.result import sanitize_json_value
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
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be > 0")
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
        prog="aib badcase",
        description="Run custom badcase regression assertions against an OpenAI-compatible endpoint.",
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
        help="Number of rounds to execute (default: 1)",
    )
    parser.add_argument(
        "--attempts",
        type=_positive_int,
        default=None,
        help="Override per-case attempts per round",
    )
    parser.add_argument(
        "--max-concurrency",
        type=_positive_int,
        default=1,
        help="Max concurrent badcase requests (default: 1)",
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
        help="Output directory for summary.json and details/ (default: results/badcase/<stem>)",
    )
    parser.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Stdout output format (default: text)",
    )
    return parser.parse_args(argv)


def _compute_exit_code(round_summaries: Sequence[dict[str, Any]]) -> int:
    if not round_summaries:
        return 2
    for s in round_summaries:
        counts = s.get("counts") or {}
        if s.get("status") != "ok":
            return 2
        if int(counts.get("unverifiable_attempts") or 0) > 0:
            return 2
    for s in round_summaries:
        if s.get("passed") is False or s.get("required_passed") is False:
            return 1
    return 0


def _aggregate_summary(
    round_summaries: Sequence[dict[str, Any]],
    *,
    exit_code: int,
    result_dir: Path,
) -> dict[str, Any]:
    if len(round_summaries) == 1:
        doc = dict(round_summaries[0])
        doc["exit_code"] = exit_code
        doc["result_dir"] = str(result_dir)
        return sanitize_json_value(doc)

    statuses = [s.get("status") for s in round_summaries]
    if all(st == "error" for st in statuses):
        agg_status = "error"
    elif any(st != "ok" for st in statuses):
        agg_status = "partial"
    else:
        agg_status = "ok"

    if exit_code == 2:
        agg_passed: bool | None = None
    elif exit_code == 1:
        agg_passed = False
    elif any(s.get("passed") is True for s in round_summaries):
        agg_passed = True
    else:
        agg_passed = None

    last = round_summaries[-1]
    return sanitize_json_value(
        {
            "schema_version": 1,
            "run_id": last.get("run_id"),
            "rounds": len(round_summaries),
            "status": agg_status,
            "passed": agg_passed,
            "exit_code": exit_code,
            "result_dir": str(result_dir),
            "details_path": last.get("details_path"),
            "details_digest": last.get("details_digest"),
            "expected_path": last.get("expected_path"),
            "expected_digest": last.get("expected_digest"),
            "round_summaries": list(round_summaries),
        }
    )


def _render_text(summary: dict[str, Any]) -> str:
    lines = [
        f"Badcase Run: status={summary.get('status')} passed={summary.get('passed')} exit_code={summary.get('exit_code')}",
        f"Result Dir: {summary.get('result_dir')}",
    ]
    counts = summary.get("counts")
    if isinstance(counts, dict):
        lines.append(
            "Counts: "
            + ", ".join(
                f"{k}={counts.get(k, 0)}"
                for k in (
                    "total_cases",
                    "total_attempts",
                    "passed_attempts",
                    "failed_attempts",
                    "request_errors",
                    "checker_errors",
                    "unverifiable_attempts",
                )
            )
        )
    for case in summary.get("cases") or []:
        lines.append(
            f"  - {case['case_id']} [{case['priority']}] passed={case['passed']}"
        )
    return "\n".join(lines)


async def _run_rounds(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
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
        else Path("results") / "badcase" / Path(args.cases_yaml).stem
    )
    result_dir.mkdir(parents=True, exist_ok=True)
    details_dir = result_dir / "details"

    round_summaries: list[dict[str, Any]] = []
    run_id: str | None = None
    for round_idx in range(1, args.repeat + 1):
        round_summary = await execute_badcases(
            suite,
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            details_dir=details_dir,
            run_id=run_id,
            round_index=round_idx,
            rounds=args.repeat,
            max_concurrency=args.max_concurrency,
            allow_custom_checker=args.allow_custom_checker,
            request_timeout_s=args.request_timeout,
            attempts_override=args.attempts,
            override_payload=args.override_payload,
        )
        run_id = round_summary.get("run_id")
        round_summaries.append(round_summary)

    exit_code = _compute_exit_code(round_summaries)
    summary = _aggregate_summary(
        round_summaries, exit_code=exit_code, result_dir=result_dir
    )
    summary_file = result_dir / "summary.json"
    summary_file.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary, exit_code


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary, exit_code = asyncio.run(_run_rounds(args))
    except BadcaseConfigError as exc:
        print(f"Badcase configuration error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Badcase execution error: {exc}", file=sys.stderr)
        return 2

    if args.format == "json":
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(_render_text(summary))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
