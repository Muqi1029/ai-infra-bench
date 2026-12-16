"""Terminal report formatting for token logprob comparisons (T07)."""

from __future__ import annotations

import json
import math
import unicodedata
from typing import Optional, Sequence

from ai_infra_bench.correctness.common import print_section, status_badge, style
from ai_infra_bench.correctness.logits_math import (
    ComparisonResult,
    LogProbResult,
    _safe_prob,
)

_DEFAULT_COMPACT_ROW_LIMIT = 16
_DEFAULT_DETAIL_LIMIT = 10


def _quoted(text: str, max_len: int = 18) -> str:
    rendered = json.dumps(text, ensure_ascii=False)
    if len(rendered) > max_len:
        return rendered[: max_len - 1] + "…"
    return rendered


def _number(value: Optional[float], precision: int = 6) -> str:
    if value is None:
        return "—"
    if not math.isfinite(value):
        return str(value)
    return f"{value:.{precision}f}"


def _sci(value: Optional[float]) -> str:
    if value is None:
        return "—"
    if not math.isfinite(value):
        return str(value)
    return f"{value:.3e}"


def _print_check(
    name: str, passed: bool, details: str, use_color: bool = False
) -> None:
    print(f"  {status_badge(passed, use_color)}  {name}: {details}")


def print_endpoint_summary(
    results: Sequence[LogProbResult],
    comparisons: Sequence[ComparisonResult],
    *,
    use_color: bool = False,
) -> None:
    print_section("Endpoint summary", use_color)
    for index, result in enumerate(results):
        status = (
            style("● REF", "36;1", use_color)
            if index == 0
            else status_badge(comparisons[index - 1].passed, use_color)
        )
        top_k = max((len(token.top_logprobs) for token in result.tokens), default=0)
        fr_note = (
            f", finish_reason={result.finish_reason}"
            if result.finish_reason is not None
            else ""
        )
        print(f"  {status}  #{index + 1} {result.base_url}")
        print(
            f"       mode={result.mode}, tokens={len(result.tokens)}, top-k={top_k}{fr_note}"
        )


def print_single_result(result: LogProbResult, *, use_color: bool = False) -> None:
    print_section("Token logprobs", use_color)
    for position, token in enumerate(result.tokens):
        prob = _safe_prob(token.logprob)
        prob_str = f"{prob:.4%}" if prob is not None else "NaN"
        print(f"  Position {position}")
        print(
            f"    Selected token: {json.dumps(token.token, ensure_ascii=False)}, "
            f"logprob={_number(token.logprob, 8)}, "
            f"probability={prob_str}"
        )
        if token.top_logprobs:
            print("    Top-K candidates (may include the selected token):")
            for rank, candidate in enumerate(token.top_logprobs, 1):
                c_prob = _safe_prob(candidate.logprob)
                c_prob_str = f"{c_prob:.4%}" if c_prob is not None else "NaN"
                print(
                    f"      rank={rank}: {json.dumps(candidate.token, ensure_ascii=False)}, "
                    f"logprob={_number(candidate.logprob, 8)}, prob={c_prob_str}"
                )


def _display_width(text: str) -> int:
    width = 0
    for ch in text:
        width += 2 if unicodedata.east_asian_width(ch) in {"W", "F"} else 1
    return width


def _pad_cell(text: str, target_width: int, *, right_align: bool = False) -> str:
    pad = max(0, target_width - _display_width(text))
    return (" " * pad + text) if right_align else (text + " " * pad)


def _format_aligned_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    right_align_cols: Sequence[int] = (),
) -> str:
    right_set = set(right_align_cols)
    widths = [
        (
            max(_display_width(headers[i]), *(_display_width(row[i]) for row in rows))
            if rows
            else _display_width(headers[i])
        )
        for i in range(len(headers))
    ]
    border = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    lines = [
        border,
        "| "
        + " | ".join(
            _pad_cell(h, widths[i], right_align=i in right_set)
            for i, h in enumerate(headers)
        )
        + " |",
        border,
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                _pad_cell(cell, widths[i], right_align=i in right_set)
                for i, cell in enumerate(row)
            )
            + " |"
        )
    lines.append(border)
    return "\n".join(lines)


def print_comparison(
    comparison: ComparisonResult,
    index: int,
    *,
    use_color: bool = False,
    only_diff: bool = False,
    show_all: bool = False,
) -> None:
    reference_count = len(comparison.reference.tokens)
    target_count = len(comparison.target.tokens)
    total_positions = len(comparison.token_diffs)
    matched_tokens = sum(diff.token_match for diff in comparison.token_diffs)
    div_pos = comparison.first_divergence_pos

    print_section(
        f"Comparison #{index}: reference → {comparison.target.base_url}", use_color
    )
    _print_check(
        "Token count",
        comparison.length_match,
        f"{reference_count} vs {target_count}",
        use_color,
    )
    div_note = (
        f", first divergence @ pos {div_pos}"
        if div_pos is not None and comparison.reference.mode != "teacher-forcing"
        else ""
    )
    _print_check(
        "Selected tokens",
        comparison.tokens_match,
        f"{matched_tokens}/{total_positions} positions match{div_note}",
        use_color,
    )
    pre_div_note = ""
    if (
        div_pos is not None
        and div_pos > 0
        and comparison.reference.mode != "teacher-forcing"
    ):
        pre_div_note = (
            f" (pre-div pos 0..{div_pos - 1}: "
            f"max |Δlp|={_sci(comparison.pre_divergence_max_abs_diff)}, "
            f"mean={_sci(comparison.pre_divergence_mean_abs_diff)})"
        )
    _print_check(
        "Selected logprobs",
        comparison.selected_logprobs_close,
        (
            f"max |Δlp| = {_sci(comparison.max_selected_diff)}, "
            f"mean |Δlp| = {_sci(comparison.mean_selected_diff)}, "
            f"max |Δp| = {_sci(comparison.max_prob_diff)}"
            f"{pre_div_note}"
        ),
        use_color,
    )
    if comparison.non_finite_count > 0:
        _print_check(
            "Finite values",
            False,
            f"{comparison.non_finite_count} non-finite (NaN/Inf) logprob(s) detected",
            use_color,
        )
    if comparison.has_failed_finish_reason:
        _print_check(
            "Finish reason",
            False,
            f"abnormal finish_reason detected (ref={comparison.reference.finish_reason!r}, tgt={comparison.target.finish_reason!r})",
            use_color,
        )
    if comparison.compare_top_logprobs:
        rank_mode = "strict-rank" if comparison.strict_rank else "token-aligned"
        matched_top = sum(diff.top_tokens_match for diff in comparison.token_diffs)
        overlap_str = (
            f"{comparison.top_k_overlap_rate:.2%}"
            if comparison.top_k_overlap_rate is not None
            else "—"
        )
        rank_str = (
            f"{comparison.rank_match_rate:.2%}"
            if comparison.rank_match_rate is not None
            else "—"
        )
        _print_check(
            f"Top-K tokens ({rank_mode})",
            comparison.top_tokens_match,
            f"{matched_top}/{total_positions} pass, overlap={overlap_str}, exact-rank={rank_str}",
            use_color,
        )
        _print_check(
            "Top-K distribution",
            comparison.top_logprobs_close and comparison.kl_passed,
            (
                f"max |Δlp| = {_sci(comparison.max_top_diff)}, "
                f"max |Δp| = {_sci(comparison.max_top_prob_diff)}, "
                f"max KL = {_sci(comparison.max_kl_div)}, "
                f"max JS = {_sci(comparison.max_js_div)}"
            ),
            use_color,
        )
    _print_check("Overall", comparison.passed, "all checks must pass", use_color)

    # Select rows for the compact summary table.
    diffs = list(comparison.token_diffs)
    failed_diffs = [d for d in diffs if not d.passed(comparison.compare_top_logprobs)]
    if only_diff:
        shown_diffs = failed_diffs
    elif show_all or len(diffs) <= _DEFAULT_COMPACT_ROW_LIMIT:
        shown_diffs = diffs
    else:
        shown_set = {d.position for d in failed_diffs}
        worst = sorted(
            diffs,
            key=lambda d: d.abs_diff if d.abs_diff is not None else -1.0,
            reverse=True,
        )[:5]
        shown_set.update(d.position for d in worst)
        shown_set.add(diffs[0].position)
        shown_diffs = [d for d in diffs if d.position in shown_set]

    print("\nPer-position summary")
    if not shown_diffs:
        print("  All positions passed (use --show-all to inspect every row).")
    else:
        headers = [
            "Pos",
            "Ref Token",
            "Tgt Token",
            "Ref lp",
            "Tgt lp",
            "|Δlp|",
            "|Δp|",
            "KL",
            "Top-K",
            "Status",
        ]
        table_rows: list[list[str]] = []
        for diff in shown_diffs:
            pos_passed = diff.passed(comparison.compare_top_logprobs)
            ref = diff.reference
            tgt = diff.target
            matched_k = sum(1 for c in diff.aligned_candidates if c.token_match)
            total_k = max(
                len(ref.top_logprobs) if ref else 0,
                len(tgt.top_logprobs) if tgt else 0,
            )
            status_text = "PASS" if pos_passed else "FAIL"
            if diff.post_divergence:
                status_text += " [post-div]"
            table_rows.append(
                [
                    str(diff.position),
                    _quoted(ref.token) if ref else "—",
                    _quoted(tgt.token) if tgt else "—",
                    _number(ref.logprob if ref else None),
                    _number(tgt.logprob if tgt else None),
                    _sci(diff.abs_diff),
                    _sci(diff.prob_diff),
                    _sci(diff.kl_div),
                    f"{matched_k}/{total_k}" if total_k else "—",
                    status_text,
                ]
            )
        print(
            _format_aligned_table(
                headers, table_rows, right_align_cols=(0, 3, 4, 5, 6, 7)
            )
        )
        omitted = len(diffs) - len(shown_diffs)
        if omitted > 0:
            print(
                f"  ({omitted} passing position(s) omitted; pass --show-all to display all {len(diffs)} positions)"
            )

    # Expand Top-K candidate details for failed positions (or all if --show-all / single position).
    if comparison.compare_top_logprobs:
        if show_all:
            detail_diffs = diffs
        elif failed_diffs:
            detail_diffs = failed_diffs[:_DEFAULT_DETAIL_LIMIT]
        elif len(diffs) == 1 and not only_diff:
            detail_diffs = diffs
        else:
            detail_diffs = []

        if detail_diffs:
            mode_label = "strict-rank" if comparison.strict_rank else "token-aligned"
            print(f"\nTop-K candidate details ({mode_label}):")
            for diff in detail_diffs:
                pos_passed = diff.passed(comparison.compare_top_logprobs)
                post_tag = " [post-div]" if diff.post_divergence else ""
                print(
                    f"\n  Position {diff.position}: {status_badge(pos_passed, use_color)}{post_tag} "
                    f"(KL={_sci(diff.kl_div)}, JS={_sci(diff.js_div)})"
                )
                if not diff.aligned_candidates:
                    print("    No candidates were returned.")
                    continue
                cand_headers = [
                    "Ref#→Tgt#",
                    "Ref Token",
                    "Tgt Token",
                    "Ref lp",
                    "Tgt lp",
                    "|Δlp|",
                    "|Δp|",
                    "Status",
                ]
                cand_rows: list[list[str]] = []
                for cand in diff.aligned_candidates:
                    r_str = str(cand.ref_rank) if cand.ref_rank is not None else "—"
                    t_str = str(cand.tgt_rank) if cand.tgt_rank is not None else "—"
                    rank_cell = f"{r_str}→{t_str}"
                    if cand.token_match and not cand.rank_match:
                        rank_cell += "*"
                    cand_rows.append(
                        [
                            rank_cell,
                            _quoted(cand.reference.token) if cand.reference else "—",
                            _quoted(cand.target.token) if cand.target else "—",
                            _number(cand.reference.logprob if cand.reference else None),
                            _number(cand.target.logprob if cand.target else None),
                            _sci(cand.abs_diff),
                            _sci(cand.prob_diff),
                            "PASS" if cand.passed else "FAIL",
                        ]
                    )
                print(
                    _format_aligned_table(
                        cand_headers, cand_rows, right_align_cols=(3, 4, 5, 6)
                    )
                )
            if not show_all and len(failed_diffs) > _DEFAULT_DETAIL_LIMIT:
                print(
                    f"\n  ({len(failed_diffs) - _DEFAULT_DETAIL_LIMIT} more failed position(s) omitted; pass --show-all to display all)"
                )


def print_suite_comparison(
    case_comparisons: Sequence[tuple[str, ComparisonResult]],
    index: int,
    *,
    use_color: bool = False,
    only_diff: bool = False,
    show_all: bool = False,
) -> None:
    target_url = case_comparisons[0][1].target.base_url
    passed_cases = sum(1 for _, c in case_comparisons if c.passed)
    total_cases = len(case_comparisons)
    print_section(f"Suite Comparison #{index}: reference → {target_url}", use_color)
    _print_check(
        "Cases passed",
        passed_cases == total_cases,
        f"{passed_cases}/{total_cases} prompt cases passed",
        use_color,
    )
    headers = [
        "Case",
        "Pos",
        "Match",
        "First Div",
        "Max |Δlp|",
        "Max |Δp|",
        "Max KL",
        "Status",
    ]
    rows: list[list[str]] = []
    for name, comp in case_comparisons:
        matched = sum(d.token_match for d in comp.token_diffs)
        total = len(comp.token_diffs)
        div_str = (
            str(comp.first_divergence_pos)
            if comp.first_divergence_pos is not None
            else "—"
        )
        rows.append(
            [
                name,
                str(total),
                f"{matched}/{total}",
                div_str,
                _sci(comp.max_selected_diff),
                _sci(comp.max_prob_diff),
                _sci(comp.max_kl_div),
                "PASS" if comp.passed else "FAIL",
            ]
        )
    print(_format_aligned_table(headers, rows, right_align_cols=(1, 3, 4, 5, 6)))

    detail_cases = [
        (name, comp) for name, comp in case_comparisons if show_all or not comp.passed
    ]
    for sub_idx, (name, comp) in enumerate(detail_cases, start=1):
        print(f"\n  >>> Case: {name}")
        print_comparison(
            comp,
            sub_idx,
            use_color=use_color,
            only_diff=only_diff,
            show_all=show_all,
        )
