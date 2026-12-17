"""CLI entry point and terminal renderer for ``aib bisect`` (A10)."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence


def _nonnegative_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"must be a number, got {value!r}") from exc
    if not math.isfinite(parsed) or parsed < 0.0:
        raise argparse.ArgumentTypeError("must be finite and >= 0")
    return parsed


def _positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"must be a number, got {value!r}") from exc
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be finite and > 0")
    return parsed


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"must be an integer, got {value!r}") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="aib bisect",
        description="Automatically localize the regression-introducing version or Git commit.",
    )
    parser.add_argument(
        "manifest",
        nargs="?",
        type=Path,
        default=None,
        help="Path to ordered versions.yaml manifest (Manifest mode)",
    )

    git_group = parser.add_argument_group("Git Bisect Mode")
    git_group.add_argument(
        "--repo",
        type=Path,
        default=None,
        help="Path to Git repository (Git mode)",
    )
    git_group.add_argument(
        "--good",
        type=str,
        default=None,
        help="Known-good Git commit or ref",
    )
    git_group.add_argument(
        "--bad",
        type=str,
        default=None,
        help="Known-bad Git commit or ref",
    )
    git_group.add_argument(
        "--prepare-script",
        type=Path,
        default=None,
        help="Explicit local launcher/prepare script invoked with --commit/--worktree/--port",
    )
    git_group.add_argument(
        "--first-parent",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Traverse commit history along --first-parent (default: enabled)",
    )

    exec_group = parser.add_argument_group("Suite, Baseline & Budget")
    exec_group.add_argument(
        "--suite",
        type=Path,
        default=None,
        help="Suite YAML file used for live endpoint evaluation",
    )
    exec_group.add_argument(
        "--baseline-result",
        type=str,
        default=None,
        help="Fixed offline baseline result path/directory/label",
    )
    exec_group.add_argument(
        "--baseline-url",
        type=str,
        default=None,
        help="Fixed baseline service base URL",
    )
    exec_group.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model override for suite execution",
    )
    exec_group.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", "JustKeepMe"),
        help="Bearer token for live endpoint requests (never written to disk)",
    )
    exec_group.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Base directory for shorthand result labels (default: results)",
    )
    exec_group.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Fixed random seed overriding suite seed",
    )
    exec_group.add_argument(
        "--repeats",
        type=_positive_int,
        default=1,
        help="Number of independent live probe trials per candidate (default: 1)",
    )
    exec_group.add_argument(
        "--max-probes",
        type=_positive_int,
        default=None,
        help="Maximum version probes allowed before returning incomplete",
    )
    exec_group.add_argument(
        "--budget-seconds",
        type=_positive_float,
        default=None,
        help="Wall-clock budget in seconds before returning incomplete",
    )
    exec_group.add_argument(
        "--startup-timeout",
        type=_positive_float,
        default=120.0,
        help="Startup readiness timeout in seconds for local launchers (default: 120)",
    )
    exec_group.add_argument(
        "--workdir",
        type=Path,
        default=None,
        help="Working directory for probe artifacts, worktrees, and checkpoint",
    )
    exec_group.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint JSON path for saving/resuming progress",
    )
    exec_group.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint after verifying versions/suite/env/rules digests",
    )
    exec_group.add_argument(
        "--verify-mode",
        choices=["monotonic", "prefix", "auto"],
        default="auto",
        help="Search/verification mode: monotonic, prefix, or auto (default: auto)",
    )

    rules_group = parser.add_argument_group("Regression Rules (at least one required)")
    rules_group.add_argument(
        "--max-throughput-drop-pct",
        type=_nonnegative_float,
        default=None,
        help="Maximum allowed output throughput drop in %%",
    )
    rules_group.add_argument(
        "--max-goodput-drop-pct",
        type=_nonnegative_float,
        default=None,
        help="Maximum allowed request goodput drop in %%",
    )
    rules_group.add_argument(
        "--max-ttft-increase-pct",
        type=_nonnegative_float,
        default=None,
        help="Maximum allowed TTFT P95 increase in %%",
    )
    rules_group.add_argument(
        "--max-tpot-increase-pct",
        type=_nonnegative_float,
        default=None,
        help="Maximum allowed TPOT P95 increase in %%",
    )
    rules_group.add_argument(
        "--max-e2e-increase-pct",
        "--max-latency-increase-pct",
        dest="max_latency_increase_pct",
        type=_nonnegative_float,
        default=None,
        help="Maximum allowed E2E latency P95 increase in %%",
    )
    rules_group.add_argument(
        "--max-accuracy-drop-pp",
        type=_nonnegative_float,
        default=None,
        help="Maximum allowed dataset/badcase accuracy drop in percentage points",
    )
    rules_group.add_argument(
        "--max-failure-rate-increase-pp",
        type=_nonnegative_float,
        default=None,
        help="Maximum allowed failure rate increase in percentage points",
    )
    rules_group.add_argument(
        "--require-case-id",
        action="append",
        default=[],
        help="Required badcase or dataset sample_id that must pass (repeatable)",
    )
    rules_group.add_argument(
        "--logits-atol",
        type=_nonnegative_float,
        default=None,
        help="Override absolute logprob tolerance for offline logits comparisons",
    )
    rules_group.add_argument(
        "--logits-rtol",
        type=_nonnegative_float,
        default=None,
        help="Override relative logprob tolerance for offline logits comparisons",
    )

    out_group = parser.add_argument_group("Output")
    out_group.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Output format: text (default) or json",
    )
    out_group.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output file path",
    )

    return parser.parse_args(argv)


def _format_table(title: str, rows: Sequence[Sequence[str]]) -> str:
    if not rows:
        return ""
    norm_rows = [[" ".join(str(cell).splitlines()) for cell in row] for row in rows]
    widths = [max(len(row[i]) for row in norm_rows) for i in range(len(norm_rows[0]))]
    border = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    inner_w = len(border) - 4
    title_str = title if len(title) <= inner_w else title[: inner_w - 1] + "..."
    lines = [border, f"| {title_str.center(inner_w)} |", border]
    for idx, row in enumerate(norm_rows):
        lines.append(
            "| " + " | ".join(val.ljust(widths[i]) for i, val in enumerate(row)) + " |"
        )
        if idx == 0:
            lines.append(border)
    lines.append(border)
    return "\n".join(lines)


def render_text_report(result: Mapping[str, Any]) -> str:
    """Format a bisect result payload as a concise, deterministic terminal report."""
    lines: List[str] = []
    verdict = str(result.get("verdict") or "incomplete").upper()
    status = str(result.get("status") or "incomplete")
    exit_code = result.get("exit_code")
    mode = str(result.get("mode") or "manifest")
    strategy = str(result.get("search_strategy") or "binary_search")

    lines.append(
        f"AIB Bisect ({mode})  |  Verdict: {verdict}  |  Status: {status}  |  Exit Code: {exit_code}"
    )
    lines.append(
        f"Verify Mode: {result.get('verify_mode')}  |  Strategy: {strategy}  |  "
        f"Probes: {result.get('total_probes_executed')}/{result.get('total_versions')}"
    )
    if assumption := result.get("assumption"):
        lines.append(f"Assumption: {assumption}")

    if result.get("non_monotonic_detected"):
        ev = result.get("non_monotonic_evidence") or []
        lines.append(f"Non-Monotonicity Observed (fallback linear scan): {ev}")

    lkg = result.get("last_known_good")
    fcb = result.get("first_confirmed_bad")
    rem = result.get("remaining_candidate_range")
    lines.append(
        "Last Known Good: "
        + (f"[{lkg['index']}] {lkg['label']}" if isinstance(lkg, Mapping) else "none")
    )
    lines.append(
        "First Confirmed Bad: "
        + (f"[{fcb['index']}] {fcb['label']}" if isinstance(fcb, Mapping) else "none")
    )
    if isinstance(rem, Mapping):
        lines.append(
            f"Candidate Range: [{rem['start_index']}..{rem['end_index']}] "
            f"({rem['start_id']} .. {rem['end_id']})"
        )
    if result.get("unchecked_indices"):
        lines.append(f"Unchecked Indices: {result['unchecked_indices']}")
    if result.get("uncertain_indices"):
        lines.append(f"Uncertain Indices: {result['uncertain_indices']}")
    lines.append(f"Probe Order: {result.get('probe_order') or []}")

    probes = result.get("probe_history") or []
    if probes:
        rows = [
            [
                "Step",
                "Idx",
                "Version",
                "Role",
                "Outcome",
                "Trials",
                "Evidence",
                "Reason",
            ]
        ]
        for p in probes:
            ev_list = p.get("evidence_paths") or []
            ev_str = (
                ev_list[0]
                if len(ev_list) == 1
                else f"{len(ev_list)} path(s)" if ev_list else "-"
            )
            rows.append(
                [
                    str(p.get("step")),
                    str(p.get("index")),
                    str(p.get("label")),
                    str(p.get("role")),
                    str(p.get("outcome")).upper(),
                    str(p.get("independent_trials")),
                    ev_str,
                    str(p.get("reason") or ""),
                ]
            )
        lines.append("")
        lines.append(_format_table("Bisect Probe History", rows))

    cleanups = result.get("cleanup_records") or []
    if cleanups:
        c_rows = [["Idx", "Version", "PID", "Terminated", "Worktree Removed", "Detail"]]
        for c in cleanups:
            c_rows.append(
                [
                    str(c.get("index")),
                    str(c.get("id")),
                    str(c.get("pid") if c.get("pid") is not None else "-"),
                    str(c.get("process_terminated")),
                    str(c.get("worktree_removed")),
                    str(c.get("detail") or ""),
                ]
            )
        lines.append("")
        lines.append(_format_table("Resource Cleanup Records", c_rows))

    reasons = result.get("incomplete_reasons") or []
    if reasons:
        lines.append("")
        lines.append("Incomplete / Diagnostic Reasons:")
        for reason in reasons:
            lines.append(f"  - {reason}")

    if ckpt := result.get("checkpoint_path"):
        lines.append(f"\nCheckpoint: {ckpt}")

    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        args = parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    from ai_infra_bench.bisect.runner import (
        RULE_NAMES,
        BisectConfig,
        BisectConfigError,
        run_bisect,
    )

    rules: Dict[str, float] = {}
    for name in RULE_NAMES:
        val = getattr(args, name, None)
        if val is not None:
            rules[name] = float(val)

    logits_tols: Dict[str, float] = {}
    if args.logits_atol is not None:
        logits_tols["atol"] = float(args.logits_atol)
    if args.logits_rtol is not None:
        logits_tols["rtol"] = float(args.logits_rtol)

    cfg = BisectConfig(
        manifest_path=args.manifest,
        repo=args.repo,
        good_ref=args.good,
        bad_ref=args.bad,
        prepare_script=args.prepare_script,
        first_parent=bool(args.first_parent),
        suite_path=args.suite,
        baseline_result=args.baseline_result,
        baseline_url=args.baseline_url,
        model=args.model,
        api_key=args.api_key,
        results_dir=args.results_dir,
        seed=args.seed,
        repeats=args.repeats,
        max_probes=args.max_probes,
        budget_seconds=args.budget_seconds,
        startup_timeout=args.startup_timeout,
        workdir=args.workdir,
        checkpoint_path=args.checkpoint,
        resume=bool(args.resume),
        verify_mode=args.verify_mode,
        rules=rules,
        require_case_ids=list(args.require_case_id or []),
        logits_tolerances=logits_tols,
    )

    stop_flag = {"triggered": False}
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_signal(_signum: int, _frame: Any) -> None:
        stop_flag["triggered"] = True

    try:
        signal.signal(signal.SIGINT, _on_signal)
        signal.signal(signal.SIGTERM, _on_signal)
    except (ValueError, OSError):
        # signal.signal may fail in non-main threads
        pass

    try:
        result = run_bisect(cfg, stop_requested=lambda: stop_flag["triggered"])
    except BisectConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: bisect execution failed: {exc}", file=sys.stderr)
        return 2
    finally:
        try:
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)
        except (ValueError, OSError):
            pass

    if args.format == "json":
        rendered = (
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
    else:
        rendered = render_text_report(result)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        if args.format == "json":
            print(f"Wrote bisect JSON to {args.output}", file=sys.stderr)
            sys.stdout.write(rendered)
        else:
            print(f"Wrote bisect report to {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(rendered)

    return int(result["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
