"""CLI entry point and terminal renderer for ``aib compare`` (T06)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ai_infra_bench.compare import compare
from ai_infra_bench.result import ResultFormatError, load_results

_DEFAULT_PERF_KEYS = (
    "output_throughput_tps",
    "ttft_ms.p95",
    "tpot_ms.p95",
    "latency_ms.p95",
    "failed_requests",
    "failure_rate",
)

_VERBOSE_EXTRA_PERF_KEYS = (
    "ttft_ms.p50",
    "ttft_ms.p99",
    "tpot_ms.p50",
    "tpot_ms.p99",
    "latency_ms.p50",
    "latency_ms.p99",
    "request_throughput_rps",
    "global_cache_ratio",
)


def _nonnegative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return parsed


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="aib compare",
        description="Compare baseline and candidate inference results offline.",
    )
    parser.add_argument(
        "baseline",
        help="Baseline result file, directory, or label shorthand (results/<label>/)",
    )
    parser.add_argument(
        "candidate",
        help="Candidate result file, directory, or label shorthand (results/<label>/)",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Base directory used to resolve label shorthands (default: results)",
    )
    parser.add_argument(
        "--format",
        choices=["text", "json", "html"],
        default="text",
        help="Output format: text (default), json, or offline html",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output file path",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Include P50/P99 latencies, per-round values, and per-sample/case details",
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
        help="Maximum allowed TTFT P95 increase in %% (equality passes)",
    )
    rules_group.add_argument(
        "--max-tpot-increase-pct",
        type=_nonnegative_float,
        default=None,
        help="Maximum allowed TPOT P95 increase in %% (equality passes)",
    )
    rules_group.add_argument(
        "--max-latency-increase-pct",
        type=_nonnegative_float,
        default=None,
        help="Maximum allowed E2E latency P95 increase in %% (equality passes)",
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
        help="Maximum allowed dataset accuracy drop in percentage points (equality passes)",
    )

    logits_group = parser.add_argument_group("Logits Comparison Overrides (optional)")
    logits_group.add_argument(
        "--logits-atol",
        type=_nonnegative_float,
        default=None,
        help="Override absolute logprob tolerance when comparing offline logits captures",
    )
    logits_group.add_argument(
        "--logits-rtol",
        type=_nonnegative_float,
        default=None,
        help="Override relative logprob tolerance when comparing offline logits captures",
    )
    return parser.parse_args(argv)


def _format_table(title: str, rows: Sequence[Sequence[str]]) -> str:
    if not rows:
        return ""
    norm_rows = [[" ".join(str(cell).splitlines()) for cell in row] for row in rows]
    widths = [max(len(row[i]) for row in norm_rows) for i in range(len(norm_rows[0]))]
    border = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    inner_w = len(border) - 4
    title_str = title if len(title) <= inner_w else title[: inner_w - 1] + "…"
    lines = [border, f"| {title_str.center(inner_w)} |", border]
    for idx, row in enumerate(norm_rows):
        lines.append(
            "| " + " | ".join(val.ljust(widths[i]) for i, val in enumerate(row)) + " |"
        )
        if idx == 0:
            lines.append(border)
    lines.append(border)
    return "\n".join(lines)


def _fmt_metric_val(value: float | None, unit: str) -> str:
    if value is None:
        return "N/A"
    if unit == "pp":
        return f"{value * 100.0:.2f}%"
    if unit == "reqs":
        return f"{value:g}"
    return f"{value:.2f} {unit}".strip()


def _fmt_delta(metric: Mapping[str, Any]) -> str:
    direction = str(metric.get("direction") or "missing")
    if direction == "unconfigured":
        return "unconfigured"
    if direction == "incomparable":
        return "incomparable"
    if direction == "missing":
        return "N/A"
    if metric.get("diff_pp") is not None:
        return f"{float(metric['diff_pp']):+.2f} pp"
    if metric.get("pct_change") is not None:
        return f"{float(metric['pct_change']):+.2f}%"
    if metric.get("abs_diff") is not None:
        unit = str(metric.get("unit") or "")
        return f"{float(metric['abs_diff']):+.4g} {unit}".strip()
    return "N/A"


def _fmt_direction_tag(direction: str) -> str:
    return {
        "improved": "IMPROVED",
        "regressed": "REGRESSED",
        "unchanged": "UNCHANGED",
        "missing": "MISSING",
        "unconfigured": "UNCONFIGURED",
        "incomparable": "INCOMPARABLE",
    }.get(direction, direction.upper())


def _fmt_round_range(round_info: Mapping[str, Any] | None, unit: str) -> str:
    if not round_info or round_info.get("median") is None:
        return "N/A"
    vals = [v for v in (round_info.get("values") or []) if v is not None]
    if not vals:
        return "N/A"
    scale = 100.0 if unit == "pp" else 1.0
    suffix = "%" if unit == "pp" else ""
    lo = float(round_info["min"]) * scale
    hi = float(round_info["max"]) * scale
    items = ", ".join(f"{float(v) * scale:.2f}{suffix}" for v in vals)
    return f"n={round_info['rounds']} [{lo:.2f}..{hi:.2f}{suffix}] ({items})"


def render_text_report(result: Mapping[str, Any], *, verbose: bool = False) -> str:
    """Format a comparison result dict as a concise, deterministic terminal report."""
    lines: List[str] = []
    base_lbl = (result.get("baseline") or {}).get("label", "baseline")
    cand_lbl = (result.get("candidate") or {}).get("label", "candidate")
    verdict = str(result.get("verdict") or "unknown").upper()
    status = str(result.get("status") or "unknown")
    exit_code = result.get("exit_code")

    lines.append(f"AIB Comparison: {base_lbl} -> {cand_lbl}")
    lines.append(f"Verdict: {verdict}  |  Status: {status}  |  Exit Code: {exit_code}")
    if note := (result.get("methodology") or {}).get("note"):
        lines.append(f"Note: {note}")

    exp_diffs = result.get("experiment_diffs") or []
    if exp_diffs:
        diff_rows = [["Field", "Baseline", "Candidate"]]
        for d in exp_diffs:
            diff_rows.append(
                [
                    str(d.get("field")),
                    str(d.get("baseline") if d.get("baseline") is not None else "null"),
                    str(
                        d.get("candidate") if d.get("candidate") is not None else "null"
                    ),
                ]
            )
        lines.append("")
        lines.append(
            _format_table("Experiment Differences (Revision / Environment)", diff_rows)
        )

    # Performance comparison table
    perf_items = result.get("performance") or []
    if perf_items:
        rows = [["Workload", "Metric", "Baseline", "Candidate", "Change", "Direction"]]
        for item in perf_items:
            wl_label = str(item.get("workload_label") or "")
            if not item.get("comparable"):
                wl_label += " [NOT COMPARABLE]"
            elif item.get("status") != "ok":
                wl_label += f" [{str(item.get('status')).upper()}]"

            metrics = item.get("metrics") or {}
            keys = list(_DEFAULT_PERF_KEYS)
            if item.get("goodput_status") in {"configured", "incomparable"}:
                keys.insert(1, "request_goodput_rps")
            if verbose:
                keys.extend(_VERBOSE_EXTRA_PERF_KEYS)

            first = True
            for key in keys:
                m = metrics.get(key)
                if not isinstance(m, Mapping):
                    continue
                unit = str(m.get("unit") or "")
                rows.append(
                    [
                        wl_label if first else "",
                        str(m.get("label") or key),
                        _fmt_metric_val(m.get("baseline"), unit),
                        _fmt_metric_val(m.get("candidate"), unit),
                        _fmt_delta(m),
                        _fmt_direction_tag(str(m.get("direction") or "missing")),
                    ]
                )
                first = False
        lines.append("")
        lines.append(_format_table("Performance Comparison (Median of Rounds)", rows))

        if verbose:
            round_rows = [["Workload", "Metric", "Baseline Rounds", "Candidate Rounds"]]
            for item in perf_items:
                wl_label = str(item.get("workload_label") or "")
                metrics = item.get("metrics") or {}
                for key in (
                    "output_throughput_tps",
                    "ttft_ms.p50",
                    "ttft_ms.p95",
                    "ttft_ms.p99",
                    "tpot_ms.p95",
                    "latency_ms.p95",
                ):
                    m = metrics.get(key)
                    if (
                        not isinstance(m, Mapping)
                        or m.get("baseline") is None
                        and m.get("candidate") is None
                    ):
                        continue
                    unit = str(m.get("unit") or "")
                    round_rows.append(
                        [
                            wl_label,
                            str(m.get("label") or key),
                            _fmt_round_range(m.get("baseline_rounds"), unit),
                            _fmt_round_range(m.get("candidate_rounds"), unit),
                        ]
                    )
            if len(round_rows) > 1:
                lines.append("")
                lines.append(
                    _format_table("Performance Per-Round Breakdown", round_rows)
                )

    # Dataset correctness comparison table
    ds_items = result.get("eval_dataset") or []
    if ds_items:
        ds_rows = [
            [
                "Dataset",
                "Metric",
                "Baseline",
                "Candidate",
                "Change",
                "Direction",
                "Sample Diff",
            ]
        ]
        for item in ds_items:
            wl_label = str(item.get("workload_label") or "")
            if not item.get("comparable"):
                wl_label += " [NOT COMPARABLE]"
            elif item.get("status") != "ok":
                wl_label += f" [{str(item.get('status')).upper()}]"
            metrics = item.get("metrics") or {}
            sdiff = item.get("sample_diff") or {}
            sample_summary = (
                f"regressed={sdiff.get('correct_to_wrong_count', 0)}, "
                f"improved={sdiff.get('wrong_to_correct_count', 0)}, "
                f"failed={sdiff.get('failed_count', 0)}, "
                f"missing={sdiff.get('missing_count', 0)}"
            )
            first = True
            for key in ("accuracy", "failed_rate", "truncated_rate"):
                m = metrics.get(key)
                if not isinstance(m, Mapping):
                    continue
                unit = str(m.get("unit") or "")
                ds_rows.append(
                    [
                        wl_label if first else "",
                        str(m.get("label") or key),
                        _fmt_metric_val(m.get("baseline"), unit),
                        _fmt_metric_val(m.get("candidate"), unit),
                        _fmt_delta(m),
                        _fmt_direction_tag(str(m.get("direction") or "missing")),
                        sample_summary if first else "",
                    ]
                )
                first = False
        lines.append("")
        lines.append(_format_table("Dataset Accuracy Comparison", ds_rows))

        if verbose:
            for item in ds_items:
                sdiff = item.get("sample_diff") or {}
                lines.append(f"\nSample Details ({item.get('workload_label')}):")
                c2w = sdiff.get("correct_to_wrong") or []
                w2c = sdiff.get("wrong_to_correct") or []
                fl = sdiff.get("failed_samples") or []
                ms = sdiff.get("missing_samples") or []
                lines.append(
                    "  Correct -> Wrong (regressions): "
                    + (
                        ", ".join(f"r{x['round']}:{x['sample_id']}" for x in c2w)
                        if c2w
                        else "none"
                    )
                )
                lines.append(
                    "  Wrong -> Correct (improvements): "
                    + (
                        ", ".join(f"r{x['round']}:{x['sample_id']}" for x in w2c)
                        if w2c
                        else "none"
                    )
                )
                if fl:
                    lines.append(
                        "  Failed samples: "
                        + ", ".join(
                            f"r{x['round']}:{x['sample_id']}({x['baseline_status']}/{x['candidate_status']})"
                            for x in fl
                        )
                    )
                if ms:
                    lines.append(
                        "  Missing samples: "
                        + ", ".join(
                            f"r{x['round']}:{x['sample_id']}(missing on {x['missing_on']})"
                            for x in ms
                        )
                    )

    # Logits numerical comparison table
    lg_items = result.get("eval_logits") or []
    if lg_items:
        lg_rows = [
            [
                "Workload",
                "Token Match",
                "First Div",
                "Max |dLP|",
                "Tolerance (atol)",
                "Verdict",
            ]
        ]
        for item in lg_items:
            summ = item.get("summary") or {}
            tols = item.get("tolerances") or {}
            tmr = summ.get("token_match_rate")
            tmr_str = f"{tmr * 100.0:.2f}%" if tmr is not None else "N/A"
            div_pos = summ.get("first_divergence_pos")
            div_str = str(div_pos) if div_pos is not None else "none"
            max_diff = summ.get("max_abs_diff")
            diff_str = f"{max_diff:.6g}" if max_diff is not None else "N/A"
            tol_str = str(tols.get("atol")) if tols.get("atol") is not None else "N/A"
            p_val = item.get("passed")
            p_str = "PASS" if p_val is True else ("FAIL" if p_val is False else "N/A")
            lg_rows.append(
                [
                    str(item.get("workload_label") or ""),
                    tmr_str,
                    div_str,
                    diff_str,
                    tol_str,
                    p_str,
                ]
            )
        lines.append("")
        lines.append(_format_table("Logits Numerical Verification", lg_rows))

        if verbose:
            for item in lg_items:
                cases = item.get("cases") or []
                if cases:
                    case_rows = [
                        ["Case", "Match Rate", "First Div", "Max |dLP|", "Passed"]
                    ]
                    for c in cases:
                        ctmr = c.get("token_match_rate")
                        case_rows.append(
                            [
                                str(c.get("case_name") or ""),
                                f"{ctmr * 100.0:.2f}%" if ctmr is not None else "N/A",
                                (
                                    str(c.get("first_divergence_pos"))
                                    if c.get("first_divergence_pos") is not None
                                    else "none"
                                ),
                                (
                                    f"{c['max_abs_diff']:.6g}"
                                    if c.get("max_abs_diff") is not None
                                    else "N/A"
                                ),
                                "PASS" if c.get("passed") else "FAIL",
                            ]
                        )
                    lines.append("")
                    lines.append(
                        _format_table(
                            f"Logits Case Details ({item.get('workload_label')})",
                            case_rows,
                        )
                    )

    # Hidden states numerical comparison table
    hs_items = result.get("eval_hidden_states") or []
    if hs_items:
        hs_rows = [
            [
                "Workload",
                "Shape Match",
                "Cosine",
                "Max |Δ|",
                "Ref Verified",
                "Verdict",
            ]
        ]
        for item in hs_items:
            summ = item.get("summary") or {}
            sm = summ.get("shape_match")
            sm_str = "YES" if sm is True else ("NO" if sm is False else "N/A")
            cos = summ.get("cosine_similarity")
            cos_str = f"{cos:.6f}" if isinstance(cos, (int, float)) else "N/A"
            md = summ.get("max_abs_diff")
            md_str = f"{md:.6g}" if isinstance(md, (int, float)) else "N/A"
            rv_str = "YES" if item.get("reference_verified") else "NO"
            p_val = item.get("passed")
            p_str = "PASS" if p_val is True else ("FAIL" if p_val is False else "N/A")
            hs_rows.append(
                [
                    str(item.get("workload_label") or ""),
                    sm_str,
                    cos_str,
                    md_str,
                    rv_str,
                    p_str,
                ]
            )
        lines.append("")
        lines.append(_format_table("Hidden States Numerical Verification", hs_rows))

    # Badcase Regression Gate
    bc_items = result.get("badcases") or []
    if bc_items:
        bc_rows = [
            [
                "Workload",
                "Base Acc",
                "Cand Acc",
                "Required Fail",
                "Non-Req Regress",
                "Verdict",
            ]
        ]
        for item in bc_items:
            ba = item.get("baseline_accuracy")
            ca = item.get("candidate_accuracy")
            ba_str = f"{ba * 100:.1f}%" if isinstance(ba, (int, float)) else "N/A"
            ca_str = f"{ca * 100:.1f}%" if isinstance(ca, (int, float)) else "N/A"
            req_f = len(item.get("required_failures") or [])
            non_req = len(item.get("non_required_regressions") or [])
            v_str = str(item.get("verdict") or "unknown").upper()
            bc_rows.append(
                [
                    str(item.get("workload_label") or "badcases"),
                    ba_str,
                    ca_str,
                    str(req_f),
                    str(non_req),
                    v_str,
                ]
            )
        lines.append("")
        lines.append(_format_table("Badcase Regression Gate", bc_rows))

        for item in bc_items:
            cases = item.get("cases") or []
            interesting = [
                c
                for c in cases
                if verbose
                or c.get("change")
                in {"regressed", "improved", "both_wrong", "incomplete"}
                or (c.get("required") and c.get("candidate_passed") is False)
            ]
            if interesting:
                c_rows = [["Case ID", "Priority", "Required", "Base", "Cand", "Change"]]
                for c in interesting:
                    b_s = (
                        "PASS"
                        if c.get("baseline_passed") is True
                        else ("FAIL" if c.get("baseline_passed") is False else "N/A")
                    )
                    c_s = (
                        "PASS"
                        if c.get("candidate_passed") is True
                        else ("FAIL" if c.get("candidate_passed") is False else "N/A")
                    )
                    c_rows.append(
                        [
                            str(c.get("case_id") or ""),
                            str(c.get("priority") or ""),
                            "YES" if c.get("required") else "NO",
                            b_s,
                            c_s,
                            str(c.get("change") or ""),
                        ]
                    )
                lines.append("")
                lines.append(
                    _format_table(
                        f"Badcase Details: {item.get('workload_label') or 'badcases'}",
                        c_rows,
                    )
                )

    # Rules summary
    rule_results = result.get("rule_results") or []
    if rule_results:
        r_rows = [["Rule", "Workload", "Threshold", "Actual", "Result", "Detail"]]
        for r in rule_results:
            p_val = r.get("passed")
            res_str = (
                "PASS" if p_val is True else ("FAIL" if p_val is False else "MISSING")
            )
            r_rows.append(
                [
                    str(r.get("rule")),
                    str(r.get("workload") or "-"),
                    (
                        str(r.get("threshold"))
                        if r.get("threshold") is not None
                        else "N/A"
                    ),
                    str(r.get("actual")) if r.get("actual") is not None else "N/A",
                    res_str,
                    str(r.get("reason") or ""),
                ]
            )
        lines.append("")
        lines.append(_format_table("Rule Evaluation", r_rows))

    # Unmatched & Incomparable diagnostics
    unmatched = result.get("unmatched") or []
    if unmatched:
        u_rows = [["Side", "Kind", "Workload", "Rounds", "Reason"]]
        for u in unmatched:
            u_rows.append(
                [
                    str(u.get("side")),
                    str(u.get("kind")),
                    str(u.get("workload_label")),
                    str(u.get("rounds")),
                    str(u.get("reason")),
                ]
            )
        lines.append("")
        lines.append(_format_table("Unmatched Workloads", u_rows))

    reasons = result.get("incomparable_reasons") or []
    if reasons:
        lines.append("")
        lines.append("Incomplete / Comparability Diagnostics:")
        for reason in reasons:
            lines.append(f"  - {reason}")

    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        args = parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    try:
        base_records = load_results(args.baseline, results_dir=args.results_dir)
        cand_records = load_results(args.candidate, results_dir=args.results_dir)
    except (ResultFormatError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    rules: Dict[str, float | None] = {
        "max_throughput_drop_pct": args.max_throughput_drop_pct,
        "max_goodput_drop_pct": args.max_goodput_drop_pct,
        "max_ttft_increase_pct": args.max_ttft_increase_pct,
        "max_tpot_increase_pct": args.max_tpot_increase_pct,
        "max_latency_increase_pct": args.max_latency_increase_pct,
        "max_failure_rate_increase_pp": args.max_failure_rate_increase_pp,
        "max_accuracy_drop_pp": args.max_accuracy_drop_pp,
    }
    logits_tols: Dict[str, Any] = {}
    if args.logits_atol is not None:
        logits_tols["atol"] = args.logits_atol
    if args.logits_rtol is not None:
        logits_tols["rtol"] = args.logits_rtol

    result = compare(
        base_records,
        cand_records,
        rules=rules,
        logits_tolerances=logits_tols or None,
    )

    if args.format == "json":
        rendered = (
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
    elif args.format == "html":
        from ai_infra_bench.compare_html import render_comparison_html

        rendered = render_comparison_html(result)
    else:
        rendered = render_text_report(result, verbose=args.verbose)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        if args.format == "json":
            # In JSON mode, keep stdout strictly machine-readable JSON even with -o,
            # and log file path to stderr.
            print(f"Wrote comparison JSON to {args.output}", file=sys.stderr)
            sys.stdout.write(rendered)
        else:
            print(f"Wrote comparison report to {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(rendered)

    return int(result["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
