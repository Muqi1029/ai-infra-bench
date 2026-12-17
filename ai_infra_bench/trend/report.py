"""Deterministic text, Markdown, and JSON renderers for multi-version trends (A09)."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from ai_infra_bench.monitor.sanitize import redact_secrets, sanitize_json_value


def _format_table(title: str, rows: Sequence[Sequence[str]]) -> str:
    if not rows:
        return ""
    norm_rows = [[" ".join(str(cell).splitlines()) for cell in row] for row in rows]
    col_count = len(norm_rows[0])
    widths = [max(len(row[i]) for row in norm_rows) for i in range(col_count)]
    border = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    inner_w = len(border) - 4
    title_str = title if len(title) <= inner_w else title[: max(1, inner_w - 1)] + "…"
    lines = [border, f"| {title_str.center(inner_w)} |", border]
    for idx, row in enumerate(norm_rows):
        lines.append(
            "| " + " | ".join(val.ljust(widths[i]) for i, val in enumerate(row)) + " |"
        )
        if idx == 0:
            lines.append(border)
    lines.append(border)
    return "\n".join(lines)


def _fmt_num(val: Any, suffix: str = "", digits: int = 2) -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return str(val)
    if digits == 0:
        formatted = f"{num:g}"
    else:
        formatted = f"{num:.{digits}f}"
    return f"{formatted}{suffix}"


def _fmt_pct_val(val: Any) -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    return f"{float(val) * 100.0:.2f}%"


def _fmt_cost(val: Any, currency: str | None) -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    cur = f" {currency}" if currency else ""
    return f"{float(val):.4f}{cur}".rstrip()


def _fmt_delta_short(comp_obj: Mapping[str, Any] | None, metric_key: str) -> str:
    if not isinstance(comp_obj, Mapping):
        return "-"
    ref_lbl = str(comp_obj.get("reference_label") or "ref")
    if comp_obj.get("status") == "incomplete":
        return f"vs {ref_lbl}: INCOMPLETE"
    delta = (comp_obj.get("deltas") or {}).get(metric_key)
    if not isinstance(delta, Mapping):
        return f"vs {ref_lbl}: N/A"
    if delta.get("diff_pp") is not None:
        return f"vs {ref_lbl}: {float(delta['diff_pp']):+.2f} pp"
    if delta.get("pct_change") is not None:
        return f"vs {ref_lbl}: {float(delta['pct_change']):+.2f}%"
    if delta.get("abs_diff") is not None:
        return f"vs {ref_lbl}: {float(delta['abs_diff']):+.4g}"
    return f"vs {ref_lbl}: N/A"


def _fmt_verdict_tag(verdict: Any, passed: Any, gap: bool) -> str:
    if gap:
        return "GAP/INCOMPLETE"
    v = str(verdict or "observed").upper()
    if passed is True:
        return "PASS"
    if passed is False:
        return "FAIL"
    return v


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    def _esc(val: Any) -> str:
        return " ".join(str(val).splitlines()).replace("|", "\\|")

    lines = [
        "| " + " | ".join(_esc(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_esc(cell) for cell in row) + " |")
    return "\n".join(lines)


def render_trend_json(report: Mapping[str, Any]) -> str:
    """Serialize a trend report to strictly JSON-safe, secret-redacted JSON."""
    cleaned = sanitize_json_value(redact_secrets(dict(report)))
    return json.dumps(cleaned, indent=2, ensure_ascii=False)


def render_trend_text(report: Mapping[str, Any]) -> str:
    """Render a deterministic ASCII terminal report from ``build_trend_report`` output."""
    safe = redact_secrets(dict(report))
    meth = safe.get("methodology") or {}
    base = safe.get("baseline") or {}
    verdict = str(safe.get("verdict") or "observed").upper()
    status = str(safe.get("status") or "ok")
    exit_code = safe.get("exit_code")
    stat = str(meth.get("stat") or "p95")

    lines: list[str] = []
    lines.append("AIB Multi-Version Historical Trend")
    lines.append(
        f"Verdict: {verdict}  |  Status: {status}  |  Exit Code: {exit_code}  |  "
        f"Sort: {meth.get('sort_by')}  |  Compare: {meth.get('compare_mode')}  |  Stat: {stat}"
    )
    if base.get("version_label"):
        lines.append(
            f"Baseline: {base.get('version_label')} (submission={base.get('submission_id')}, selection={base.get('selection')})"
        )
    if meth.get("note"):
        lines.append(f"Note: {meth['note']}")

    # Version inventory table
    versions = safe.get("versions") or []
    if versions:
        v_rows: list[list[str]] = [
            [
                "#",
                "Version",
                "Submission ID",
                "Session / Job / Run IDs",
                "Timestamp",
                "GPUs",
                "TP",
                "Quant",
                "Engine",
            ]
        ]
        for v in versions:
            hw = v.get("hardware") or {}
            id_bits = []
            if v.get("session_id"):
                id_bits.append(f"sess={v['session_id']}")
            if v.get("job_id"):
                id_bits.append(f"job={v['job_id']}")
            if v.get("run_ids"):
                id_bits.append(f"runs={','.join(v['run_ids'])}")
            if v.get("eval_ids"):
                id_bits.append(f"evals={','.join(v['eval_ids'])}")
            lbl = str(v.get("display_label") or v.get("version_label") or "")
            if v.get("is_baseline"):
                lbl += " [BASE]"
            v_rows.append(
                [
                    str(v.get("index")),
                    lbl,
                    str(v.get("submission_id") or ""),
                    "; ".join(id_bits) if id_bits else "-",
                    str(v.get("timestamp") or "N/A"),
                    str(
                        hw.get("effective_gpu_count")
                        if hw.get("effective_gpu_count") is not None
                        else "N/A"
                    ),
                    str(hw.get("tp_size") if hw.get("tp_size") is not None else "N/A"),
                    str(hw.get("quantization") or "N/A"),
                    str(hw.get("engine") or "N/A"),
                ]
            )
        lines.append("")
        lines.append(_format_table("Version Submissions", v_rows))

    # First regression callout
    first_reg = safe.get("first_regression")
    if isinstance(first_reg, Mapping):
        lines.append("")
        lines.append(
            "First Triggered Regression: "
            f"{first_reg.get('candidate_version_label')} ({first_reg.get('candidate_submission_id')}) "
            f"vs {first_reg.get('reference_kind')} {first_reg.get('baseline_version_label')} "
            f"on [{first_reg.get('load_key')}]"
        )
        lines.append(
            "  Jump Context: "
            f"base_session={first_reg.get('baseline_session_id')}, "
            f"cand_session={first_reg.get('candidate_session_id')}, "
            f"base_job={first_reg.get('baseline_job_id')}, "
            f"cand_job={first_reg.get('candidate_job_id')}, "
            f"load_key={first_reg.get('load_key')}"
        )
        for tr in first_reg.get("triggered_rules") or []:
            lines.append(f"  - {tr.get('rule')}: {tr.get('reason')}")

    # Incomplete / gap reasons
    incomp = safe.get("incomparable_reasons") or []
    if incomp:
        lines.append("")
        lines.append("Incomplete / Gap Reasons:")
        for reason in incomp:
            lines.append(f"  - {reason}")

    # Per-group trend tables
    for grp in safe.get("groups") or []:
        lines.append("")
        kind = grp.get("kind")
        cond = grp.get("conditions") or {}
        lines.append(
            f"Group [{kind}] model={grp.get('model') or 'N/A'} | load_key={grp.get('load_key')}"
        )
        lines.append(
            f"  Conditions: mode={cond.get('mode')}, seed={cond.get('seed')}, "
            f"max_concurrency={cond.get('max_concurrency')}, request_rate={cond.get('request_rate')}"
        )

        hw_diffs = grp.get("hardware_diffs") or []
        if hw_diffs:
            diff_rows: list[list[str]] = [
                ["Field", *[str(v.get("version_label")) for v in versions]]
            ]
            for d in hw_diffs:
                val_map = {
                    item["submission_id"]: item.get("value")
                    for item in (d.get("values") or [])
                }
                row_vals = [
                    str(
                        val_map.get(v.get("submission_id"))
                        if val_map.get(v.get("submission_id")) is not None
                        else "N/A"
                    )
                    for v in versions
                ]
                diff_rows.append([str(d.get("field")), *row_vals])
            lines.append(_format_table("Hardware / Launch Arg Diffs", diff_rows))

        points = grp.get("points") or []
        if kind == "performance":
            p_rows: list[list[str]] = [
                [
                    "Version",
                    "Status",
                    "Out TPS",
                    "TPS/GPU",
                    "Cost/1M",
                    f"TTFT {stat}",
                    f"TPOT {stat}",
                    f"E2E {stat}",
                    "Fail%",
                    "vs Baseline",
                    "vs Prev",
                    "Verdict",
                ]
            ]
            for pt in points:
                m = pt.get("metrics") or {}
                eff = pt.get("efficiency") or {}
                gap = bool(pt.get("gap"))
                p_rows.append(
                    [
                        str(pt.get("display_label") or pt.get("version_label")),
                        "GAP" if gap else str(pt.get("status") or "ok").upper(),
                        (
                            "N/A (GAP)"
                            if gap
                            else _fmt_num(m.get("output_throughput_tps"))
                        ),
                        "N/A" if gap else _fmt_num(eff.get("throughput_per_gpu_tps")),
                        (
                            "N/A"
                            if gap
                            else _fmt_cost(
                                eff.get("cost_per_1m_output_tokens"),
                                eff.get("currency"),
                            )
                        ),
                        "N/A" if gap else _fmt_num(m.get("ttft_ms")),
                        "N/A" if gap else _fmt_num(m.get("tpot_ms")),
                        "N/A" if gap else _fmt_num(m.get("latency_ms")),
                        "N/A" if gap else _fmt_pct_val(m.get("failure_rate")),
                        _fmt_delta_short(
                            pt.get("vs_baseline"), "output_throughput_tps"
                        ),
                        _fmt_delta_short(pt.get("vs_prev"), "output_throughput_tps"),
                        _fmt_verdict_tag(pt.get("verdict"), pt.get("passed"), gap),
                    ]
                )
            lines.append(
                _format_table(f"Performance Trend ({grp.get('load_key')})", p_rows)
            )
        elif kind in {"eval_dataset", "badcase"}:
            d_rows: list[list[str]] = [
                [
                    "Version",
                    "Status",
                    "Accuracy",
                    "Wrong%",
                    "Failed%",
                    "vs Baseline",
                    "vs Prev",
                    "Verdict",
                ]
            ]
            for pt in points:
                m = pt.get("metrics") or {}
                gap = bool(pt.get("gap"))
                d_rows.append(
                    [
                        str(pt.get("display_label") or pt.get("version_label")),
                        "GAP" if gap else str(pt.get("status") or "ok").upper(),
                        "N/A (GAP)" if gap else _fmt_pct_val(m.get("accuracy")),
                        "N/A" if gap else _fmt_pct_val(m.get("wrong_rate")),
                        "N/A" if gap else _fmt_pct_val(m.get("failed_rate")),
                        _fmt_delta_short(pt.get("vs_baseline"), "accuracy"),
                        _fmt_delta_short(pt.get("vs_prev"), "accuracy"),
                        _fmt_verdict_tag(pt.get("verdict"), pt.get("passed"), gap),
                    ]
                )
            lines.append(
                _format_table(f"Correctness Trend ({grp.get('load_key')})", d_rows)
            )

            case_summary = grp.get("case_summary") or {}
            swaps = case_summary.get("swapped_regressions") or []
            if swaps:
                lines.append(
                    "  Swapped Correctness Regressions (constant/offset aggregate accuracy):"
                )
                for sw in swaps:
                    lines.append(
                        f"    - [{sw.get('reference_kind')}] {sw.get('baseline_version_label')} -> {sw.get('candidate_version_label')}: "
                        f"regressed={sw.get('regressed_case_ids')}, improved={sw.get('improved_case_ids')} "
                        f"(acc: {_fmt_pct_val(sw.get('baseline_accuracy'))} -> {_fmt_pct_val(sw.get('candidate_accuracy'))})"
                    )

            cmatrix = grp.get("case_matrix") or []
            if cmatrix:
                cm_rows: list[list[str]] = [
                    [
                        "case_id",
                        *[
                            str(v.get("display_label") or v.get("version_label"))
                            for v in versions
                        ],
                        "Flags",
                    ]
                ]
                for crow in cmatrix:
                    flags = []
                    if crow.get("regressed_vs_baseline") or crow.get(
                        "regressed_vs_prev"
                    ):
                        flags.append("REGRESSED")
                    if crow.get("improved_vs_baseline") or crow.get("improved_vs_prev"):
                        flags.append("IMPROVED")
                    statuses = [
                        str(h.get("status") or "missing").upper()
                        for h in (crow.get("history") or [])
                    ]
                    cm_rows.append(
                        [str(crow.get("case_id")), *statuses, ",".join(flags) or "-"]
                    )
                lines.append(_format_table("Case-Level Correctness Matrix", cm_rows))

    return "\n".join(lines)


def render_trend_markdown(report: Mapping[str, Any]) -> str:
    """Render a GitHub-flavored Markdown report from ``build_trend_report`` output."""
    safe = redact_secrets(dict(report))
    meth = safe.get("methodology") or {}
    base = safe.get("baseline") or {}
    verdict = str(safe.get("verdict") or "observed").upper()
    status = str(safe.get("status") or "ok")
    exit_code = safe.get("exit_code")
    stat = str(meth.get("stat") or "p95")
    versions = safe.get("versions") or []

    lines: list[str] = [
        "# AIB Multi-Version Historical Trend Report",
        "",
        f"- **Verdict**: `{verdict}` | **Status**: `{status}` | **Exit Code**: `{exit_code}`",
        f"- **Sort**: `{meth.get('sort_by')}` | **Compare Mode**: `{meth.get('compare_mode')}` | **Latency Stat**: `{stat}`",
        f"- **Baseline**: `{base.get('version_label')}` (`{base.get('submission_id')}`, selection=`{base.get('selection')}`)",
    ]
    if meth.get("note"):
        lines.append(f"- **Methodology**: {meth['note']}")

    if versions:
        lines.extend(["", "## Versions", ""])
        v_rows: list[list[str]] = []
        for v in versions:
            hw = v.get("hardware") or {}
            v_rows.append(
                [
                    str(v.get("index")),
                    str(v.get("display_label") or v.get("version_label"))
                    + (" (baseline)" if v.get("is_baseline") else ""),
                    str(v.get("submission_id") or ""),
                    str(v.get("session_id") or "-"),
                    str(v.get("job_id") or "-"),
                    ",".join(v.get("run_ids") or []) or "-",
                    str(v.get("timestamp") or "N/A"),
                    str(
                        hw.get("effective_gpu_count")
                        if hw.get("effective_gpu_count") is not None
                        else "N/A"
                    ),
                    str(hw.get("tp_size") if hw.get("tp_size") is not None else "N/A"),
                    str(hw.get("quantization") or "N/A"),
                ]
            )
        lines.append(
            _markdown_table(
                [
                    "#",
                    "Version",
                    "Submission ID",
                    "Session ID",
                    "Job ID",
                    "Run IDs",
                    "Timestamp",
                    "GPUs",
                    "TP",
                    "Quant",
                ],
                v_rows,
            )
        )

    first_reg = safe.get("first_regression")
    if isinstance(first_reg, Mapping):
        lines.extend(
            [
                "",
                "## First Triggered Regression",
                "",
                f"- **Version**: `{first_reg.get('candidate_version_label')}` (`{first_reg.get('candidate_submission_id')}`)",
                f"- **Reference**: `{first_reg.get('reference_kind')}` `{first_reg.get('baseline_version_label')}`",
                f"- **Load Key**: `{first_reg.get('load_key')}`",
                f"- **Jump Metadata**: `baseline_session_id={first_reg.get('baseline_session_id')}`, "
                f"`candidate_session_id={first_reg.get('candidate_session_id')}`, "
                f"`baseline_job_id={first_reg.get('baseline_job_id')}`, "
                f"`candidate_job_id={first_reg.get('candidate_job_id')}`",
            ]
        )
        for tr in first_reg.get("triggered_rules") or []:
            lines.append(f"- **Rule `{tr.get('rule')}`**: {tr.get('reason')}")

    incomp = safe.get("incomparable_reasons") or []
    if incomp:
        lines.extend(["", "## Gaps / Incomplete Reasons", ""])
        for reason in incomp:
            lines.append(f"- {reason}")

    for grp in safe.get("groups") or []:
        kind = grp.get("kind")
        cond = grp.get("conditions") or {}
        lines.extend(
            [
                "",
                f"## Group: `{grp.get('load_key')}` ({kind})",
                "",
                f"- **Model**: `{grp.get('model')}` | **Mode**: `{cond.get('mode')}` | **Seed**: `{cond.get('seed')}` | "
                f"**Concurrency**: `{cond.get('max_concurrency')}` | **QPS**: `{cond.get('request_rate')}`",
            ]
        )

        hw_diffs = grp.get("hardware_diffs") or []
        if hw_diffs:
            diff_rows = []
            for d in hw_diffs:
                val_map = {
                    item["submission_id"]: item.get("value")
                    for item in (d.get("values") or [])
                }
                diff_rows.append(
                    [
                        str(d.get("field")),
                        *[
                            str(
                                val_map.get(v.get("submission_id"))
                                if val_map.get(v.get("submission_id")) is not None
                                else "N/A"
                            )
                            for v in versions
                        ],
                    ]
                )
            lines.extend(["", "### Hardware & Launch Arg Diffs", ""])
            lines.append(
                _markdown_table(
                    ["Field", *[str(v.get("version_label")) for v in versions]],
                    diff_rows,
                )
            )

        points = grp.get("points") or []
        if kind == "performance":
            p_rows = []
            for pt in points:
                m = pt.get("metrics") or {}
                eff = pt.get("efficiency") or {}
                gap = bool(pt.get("gap"))
                p_rows.append(
                    [
                        str(pt.get("display_label") or pt.get("version_label")),
                        "GAP" if gap else str(pt.get("status") or "ok"),
                        (
                            "N/A (GAP)"
                            if gap
                            else _fmt_num(m.get("output_throughput_tps"))
                        ),
                        "N/A" if gap else _fmt_num(eff.get("throughput_per_gpu_tps")),
                        (
                            "N/A"
                            if gap
                            else _fmt_cost(
                                eff.get("cost_per_1m_output_tokens"),
                                eff.get("currency"),
                            )
                        ),
                        "N/A" if gap else _fmt_num(m.get("ttft_ms")),
                        "N/A" if gap else _fmt_num(m.get("tpot_ms")),
                        "N/A" if gap else _fmt_num(m.get("latency_ms")),
                        "N/A" if gap else _fmt_pct_val(m.get("failure_rate")),
                        _fmt_delta_short(
                            pt.get("vs_baseline"), "output_throughput_tps"
                        ),
                        _fmt_delta_short(pt.get("vs_prev"), "output_throughput_tps"),
                        _fmt_verdict_tag(pt.get("verdict"), pt.get("passed"), gap),
                    ]
                )
            lines.extend(["", "### Performance Series", ""])
            lines.append(
                _markdown_table(
                    [
                        "Version",
                        "Status",
                        "Out TPS",
                        "TPS/GPU",
                        "Cost/1M",
                        f"TTFT {stat}",
                        f"TPOT {stat}",
                        f"E2E {stat}",
                        "Fail%",
                        "vs Baseline",
                        "vs Prev",
                        "Verdict",
                    ],
                    p_rows,
                )
            )
        elif kind in {"eval_dataset", "badcase"}:
            d_rows = []
            for pt in points:
                m = pt.get("metrics") or {}
                gap = bool(pt.get("gap"))
                d_rows.append(
                    [
                        str(pt.get("display_label") or pt.get("version_label")),
                        "GAP" if gap else str(pt.get("status") or "ok"),
                        "N/A (GAP)" if gap else _fmt_pct_val(m.get("accuracy")),
                        "N/A" if gap else _fmt_pct_val(m.get("wrong_rate")),
                        "N/A" if gap else _fmt_pct_val(m.get("failed_rate")),
                        _fmt_delta_short(pt.get("vs_baseline"), "accuracy"),
                        _fmt_delta_short(pt.get("vs_prev"), "accuracy"),
                        _fmt_verdict_tag(pt.get("verdict"), pt.get("passed"), gap),
                    ]
                )
            lines.extend(["", "### Correctness Series", ""])
            lines.append(
                _markdown_table(
                    [
                        "Version",
                        "Status",
                        "Accuracy",
                        "Wrong%",
                        "Failed%",
                        "vs Baseline",
                        "vs Prev",
                        "Verdict",
                    ],
                    d_rows,
                )
            )

            swaps = (grp.get("case_summary") or {}).get("swapped_regressions") or []
            if swaps:
                lines.extend(["", "### Swapped Correctness Regressions", ""])
                for sw in swaps:
                    lines.append(
                        f"- `{sw.get('reference_kind')}` `{sw.get('baseline_version_label')}` -> `{sw.get('candidate_version_label')}`: "
                        f"regressed={sw.get('regressed_case_ids')}, improved={sw.get('improved_case_ids')} "
                        f"(acc `{_fmt_pct_val(sw.get('baseline_accuracy'))}` -> `{_fmt_pct_val(sw.get('candidate_accuracy'))}`)"
                    )

            cmatrix = grp.get("case_matrix") or []
            if cmatrix:
                cm_rows = []
                for crow in cmatrix:
                    flags = []
                    if crow.get("regressed_vs_baseline") or crow.get(
                        "regressed_vs_prev"
                    ):
                        flags.append("REGRESSED")
                    if crow.get("improved_vs_baseline") or crow.get("improved_vs_prev"):
                        flags.append("IMPROVED")
                    statuses = [
                        str(h.get("status") or "missing")
                        for h in (crow.get("history") or [])
                    ]
                    cm_rows.append(
                        [str(crow.get("case_id")), *statuses, ",".join(flags) or "-"]
                    )
                lines.extend(["", "### Case-Level Matrix", ""])
                lines.append(
                    _markdown_table(
                        [
                            "case_id",
                            *[
                                str(v.get("display_label") or v.get("version_label"))
                                for v in versions
                            ],
                            "Flags",
                        ],
                        cm_rows,
                    )
                )

    return "\n".join(lines)
