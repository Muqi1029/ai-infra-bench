"""Self-contained offline HTML comparison report renderer (S11 / T11 aligned)."""

from __future__ import annotations

import html
import json
import time
from typing import Any, Mapping

from ai_infra_bench.compare import format_rule_threshold
from ai_infra_bench.monitor.sanitize import redact_secrets, sanitize_json_value


def sanitize_export_payload(compare_summary: Mapping[str, Any]) -> dict[str, Any]:
    """Produce a safe JSON export payload excluding credentials, raw logs, and case texts."""
    safe = redact_secrets(dict(compare_summary))
    # Strip any heavy nested round_details or accidental raw case bodies if present.
    safe_matched = []
    for pt in safe.get("matched") or []:
        if not isinstance(pt, Mapping):
            continue
        item = {k: v for k, v in pt.items() if k != "round_details"}
        safe_matched.append(item)
    safe["matched"] = safe_matched
    safe["exported_at"] = round(time.time(), 3)
    return sanitize_json_value(safe)


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _fmt_num(val: Any, suffix: str = "", digits: int = 2) -> str:
    if val is None or isinstance(val, bool):
        return "—"
    if isinstance(val, (int, float)):
        return f"{val:,.{digits}f}{suffix}"
    return _esc(val)


def _fmt_delta(
    delta_obj: Mapping[str, Any] | None, *, is_pp: bool = False
) -> tuple[str, str, str]:
    if not isinstance(delta_obj, Mapping):
        return "—", "未判定", "neutral"
    direction = str(delta_obj.get("direction") or "unknown")
    if is_pp:
        dpp = delta_obj.get("delta_pp")
        if dpp is None:
            return "—", "缺失", "neutral"
        sign = "+" if dpp > 0 else ""
        arrow = "↑" if dpp > 0 else ("↓" if dpp < 0 else "→")
        val_txt = f"{arrow} {sign}{dpp:.2f} pp"
    else:
        dp = delta_obj.get("delta_pct")
        d = delta_obj.get("delta")
        if dp is not None:
            sign = "+" if dp > 0 else ""
            arrow = "↑" if dp > 0 else ("↓" if dp < 0 else "→")
            val_txt = f"{arrow} {sign}{dp:.2f}%"
        elif d is not None:
            sign = "+" if d > 0 else ""
            arrow = "↑" if d > 0 else ("↓" if d < 0 else "→")
            val_txt = f"{arrow} {sign}{d:.2f} (基线为 0)"
        else:
            return "—", "缺失", "neutral"

    if direction == "improved":
        return val_txt, "改善", "good"
    if direction == "regressed":
        return val_txt, "退化", "bad"
    if direction == "unchanged":
        return val_txt, "不变", "neutral"
    return val_txt, "未判定", "neutral"


def render_offline_compare_html(compare_summary: Mapping[str, Any]) -> str:
    """Render an offline single-file HTML report with zero external network dependencies."""
    data = sanitize_export_payload(compare_summary)
    base_s = data.get("baseline_session") or {}
    cand_s = data.get("candidate_session") or {}
    stat = str(data.get("stat") or "p95")
    stat_label = stat.upper() if stat != "mean" else "均值"

    base_title = (
        f"{base_s.get('name') or data.get('baseline_session_id') or 'Baseline'}"
    )
    cand_title = (
        f"{cand_s.get('name') or data.get('candidate_session_id') or 'Candidate'}"
    )
    base_rev = base_s.get("revision") or "版本未知"
    cand_rev = cand_s.get("revision") or "版本未知"

    verdict_raw = str(data.get("verdict") or "")
    passed_val = data.get("passed")
    if verdict_raw == "incomplete" or data.get("status") in {
        "incomplete",
        "incomparable",
        "partial",
        "error",
    }:
        verdict_text = "数据不完整 (incomplete)"
        verdict_cls = "warn"
    elif verdict_raw == "pass" or passed_val is True:
        verdict_text = "通过 (pass)"
        verdict_cls = "good"
    elif verdict_raw == "fail" or passed_val is False:
        verdict_text = "未通过 (fail)"
        verdict_cls = "bad"
    else:
        verdict_text = "未设规则 (observed)"
        verdict_cls = "neutral"
    status_text = str(data.get("status") or "ok")
    active_rules = data.get("rules") or {}
    scope_bits = []
    if data.get("workload"):
        wl_desc = f"负载范围：{data['workload']}"
        if data.get("workload_match_mode") == "fuzzy_fallback":
            wl_desc += "（子串回退匹配）"
        scope_bits.append(wl_desc)
    if data.get("workload_q"):
        scope_bits.append(f"负载搜索：{data['workload_q']}")
    if data.get("baseline_job_id"):
        scope_bits.append(f"基线任务：{data['baseline_job_id']}")
    if data.get("candidate_job_id"):
        scope_bits.append(f"候选任务：{data['candidate_job_id']}")
    if active_rules:
        rules_str = ", ".join(
            f"{k}={format_rule_threshold(v)}" for k, v in sorted(active_rules.items())
        )
        scope_bits.append(f"规则：{rules_str}")
    scope_line = " · ".join(scope_bits)
    incomplete_reasons = data.get("incomparable_reasons") or (
        [data["incomparable_reason"]] if data.get("incomparable_reason") else []
    )

    matched = data.get("matched") or []
    unmatched = data.get("unmatched") or []
    correctness = data.get("correctness") or []
    config_diffs = data.get("config_diffs") or []
    triggered_rules = data.get("triggered_rules") or []

    workloads = sorted(
        {str(pt.get("workload") or "") for pt in matched if pt.get("workload")}
    )
    wl_options = "".join(
        f'<option value="{_esc(w)}">{_esc(w)}</option>' for w in workloads
    )

    perf_sections: list[str] = []
    for idx, pt in enumerate(matched):
        wl = str(pt.get("workload") or "")
        lk = str(pt.get("load_key") or f"Point #{idx + 1}")
        rid = str(pt.get("row_id") or f"row-{idx + 1}")
        rounds = pt.get("rounds")
        b_rounds = pt.get("baseline_rounds")
        c_rounds = pt.get("candidate_rounds")
        round_txt = (
            f"{rounds} 轮中位数"
            if b_rounds == c_rounds
            else f"基线 {b_rounds} 轮 / 候选 {c_rounds} 轮中位数"
        )

        out_tps = pt.get("output_throughput_tps") or {}
        ttft = (pt.get("ttft_ms") or {}).get(stat) or {}
        tpot = (pt.get("tpot_ms") or {}).get(stat) or {}
        e2e = (pt.get("latency_ms") or {}).get(stat) or {}
        fail = pt.get("failure_rate") or {}
        gp = pt.get("goodput_rps") or {}
        tel = pt.get("telemetry") or {}

        rows_spec = [
            (
                "输出吞吐 ↑",
                _fmt_num(out_tps.get("baseline"), " tok/s"),
                _fmt_num(out_tps.get("candidate"), " tok/s"),
                *_fmt_delta(out_tps),
            ),
            (
                f"首字延迟 TTFT {stat_label} ↓",
                _fmt_num(ttft.get("baseline"), " ms"),
                _fmt_num(ttft.get("candidate"), " ms"),
                *_fmt_delta(ttft),
            ),
            (
                f"每 token 耗时 TPOT {stat_label} ↓",
                _fmt_num(tpot.get("baseline"), " ms"),
                _fmt_num(tpot.get("candidate"), " ms"),
                *_fmt_delta(tpot),
            ),
            (
                f"端到端延迟 E2E {stat_label} ↓",
                _fmt_num(e2e.get("baseline"), " ms"),
                _fmt_num(e2e.get("candidate"), " ms"),
                *_fmt_delta(e2e),
            ),
            (
                "请求失败率 ↓",
                (
                    f"{fail['baseline'] * 100:.2f}%"
                    if fail.get("baseline") is not None
                    else "—"
                ),
                (
                    f"{fail['candidate'] * 100:.2f}%"
                    if fail.get("candidate") is not None
                    else "—"
                ),
                *_fmt_delta(fail, is_pp=True),
            ),
            (
                "Goodput ↑",
                _fmt_num(gp.get("baseline"), " req/s") if gp.get("configured") else "—",
                (
                    _fmt_num(gp.get("candidate"), " req/s")
                    if gp.get("configured")
                    else "—"
                ),
                *(
                    _fmt_delta(gp)
                    if gp.get("configured")
                    else ("—", str(gp.get("reason") or "未设 SLO"), "neutral")
                ),
            ),
        ]
        if tel.get("baseline_available") or tel.get("candidate_available"):
            kv = tel.get("kv_cache_peak_pct") or {}
            rows_spec.append(
                (
                    "服务端 KV 峰值 ↓",
                    _fmt_num(kv.get("baseline"), "%"),
                    _fmt_num(kv.get("candidate"), "%"),
                    *_fmt_delta(kv),
                )
            )
            tel_note = ""
        else:
            tel_note = '<p class="muted">该负载点未采集到服务端遥测数据，性能统计保持有效。</p>'

        row_html = "".join(
            f"<tr>"
            f"<td>{_esc(name)}</td>"
            f'<td class="num">{_esc(bv)}</td>'
            f'<td class="num">{_esc(cv)}</td>'
            f'<td class="num delta-{cls}">{_esc(dv)}</td>'
            f'<td><span class="badge {cls}">{_esc(note)}</span></td>'
            f"</tr>"
            for name, bv, cv, dv, note, cls in rows_spec
        )
        run_ids_txt = (
            f"Base runs: {', '.join(pt.get('baseline_run_ids') or [])} | "
            f"Cand runs: {', '.join(pt.get('candidate_run_ids') or [])}"
        )
        perf_sections.append(
            f'<section class="plane load-point" id="{_esc(rid)}" data-row-id="{_esc(rid)}" data-workload="{_esc(wl)}">'
            f'<div class="plane-head">'
            f'<div><h3>{_esc(lk)}</h3><p class="muted">{_esc(round_txt)} · <span class="mono">id={_esc(rid)}</span> · {_esc(run_ids_txt)}</p></div>'
            f'<span class="badge neutral">{_esc(pt.get("status") or "ok")}</span>'
            f"</div>"
            f'<div class="table-wrap"><table><thead><tr>'
            f'<th>指标</th><th class="num">基线 A</th><th class="num">候选 B</th><th class="num">变化</th><th>说明</th>'
            f"</tr></thead><tbody>{row_html}</tbody></table></div>"
            f"{tel_note}"
            f"</section>"
        )

    if not perf_sections:
        reason = data.get("incomparable_reason") or "暂无匹配的性能负载点。"
        perf_sections.append(
            f'<section class="plane"><div class="empty">{_esc(reason)}</div></section>'
        )

    corr_rows: list[str] = []
    for c in correctness:
        if c.get("eval_type") == "badcase":
            b_raw = c.get("baseline_accuracy")
            c_raw = c.get("candidate_accuracy")
            b_acc = f"{float(b_raw) * 100:.2f}%" if b_raw is not None else "—"
            c_acc = f"{float(c_raw) * 100:.2f}%" if c_raw is not None else "—"
            if b_raw is not None and c_raw is not None:
                d_pp = (float(c_raw) - float(b_raw)) * 100.0
                d_cls = "good" if d_pp >= 0 else "bad"
                dpp_txt = f"{d_pp:+.1f} pp"
            else:
                d_cls = "neutral"
                dpp_txt = "—"
            p = c.get("passed")
            p_txt = "通过" if p is True else ("未通过" if p is False else "未判定")
            p_cls = "good" if p is True else ("bad" if p is False else "neutral")
            req_f = c.get("required_failures") or []
            non_req = c.get("non_required_regressions") or []
            detail_txt = (
                f"P0失败={len(req_f)}"
                + (f" ({','.join(req_f)})" if req_f else "")
                + f", 非必测退化={len(non_req)}"
            )
            corr_rows.append(
                f"<tr><td>{_esc(c.get('suite_name'))}</td><td>badcase</td>"
                f'<td class="num">{_esc(b_acc)}</td><td class="num">{_esc(c_acc)}</td>'
                f'<td class="num delta-{d_cls}">{_esc(dpp_txt)}</td>'
                f"<td>{_esc(detail_txt)}</td>"
                f'<td><span class="badge {p_cls}">{_esc(p_txt)}</span></td></tr>'
            )
        elif c.get("eval_type") == "dataset":
            b_acc = (
                f"{c['baseline_accuracy'] * 100:.2f}%"
                if c.get("baseline_accuracy") is not None
                else "—"
            )
            c_acc = (
                f"{c['candidate_accuracy'] * 100:.2f}%"
                if c.get("candidate_accuracy") is not None
                else "—"
            )
            dpp = c.get("accuracy_delta_pp")
            dpp_txt = (
                f"{'+' if dpp > 0 else ''}{dpp:.2f} pp" if dpp is not None else "—"
            )
            d_cls = (
                "good"
                if c.get("direction") == "improved"
                else ("bad" if c.get("direction") == "regressed" else "neutral")
            )
            if c.get("coverage_scope") == "summary_only":
                detail_txt = "仅汇总（无逐题明细）"
            elif c.get("coverage_scope") == "missing_cases_artifact":
                detail_txt = "声明的逐题明细文件缺失"
            else:
                detail_txt = (
                    f"对→错: {c.get('regressed', 0)} · 错→对: {c.get('improved', 0)} · "
                    f"均错: {c.get('both_wrong', 0)} · 失败(候): {c.get('failed_candidate', 0)} · "
                    f"截断(候): {c.get('truncated_candidate', 0)}"
                )
            c_verdict = (
                "通过"
                if c.get("passed") is True
                else ("未通过" if c.get("passed") is False else "未判定")
            )
            v_cls = (
                "good"
                if c.get("passed") is True
                else ("bad" if c.get("passed") is False else "neutral")
            )
            corr_rows.append(
                f"<tr><td>{_esc(c.get('suite_name'))}</td><td>dataset</td>"
                f'<td class="num">{_esc(b_acc)}</td><td class="num">{_esc(c_acc)}</td>'
                f'<td class="num delta-{d_cls}">{_esc(dpp_txt)}</td>'
                f"<td>{_esc(detail_txt)}</td>"
                f'<td><span class="badge {v_cls}">{_esc(c_verdict)}</span></td></tr>'
            )
        else:
            p = c.get("passed")
            p_txt = "通过" if p is True else ("未通过" if p is False else "未判定")
            p_cls = "good" if p is True else ("bad" if p is False else "neutral")
            sm = c.get("summary") or {}
            if c.get("eval_type") == "logits":
                detail_txt = f"max|Δ|={sm.get('max_abs_diff', '—')}, first_div={sm.get('first_divergence_pos', '—')}, ref={c.get('ref_base_url') or '—'}"
            else:
                detail_txt = f"shape_match={sm.get('shape_match', '—')}, cos={sm.get('cosine_similarity', '—')}, max|Δ|={sm.get('max_abs_diff', '—')}"
            if c.get("reference_warning"):
                detail_txt += f" [提示: {c['reference_warning']}]"
            corr_rows.append(
                f"<tr><td>{_esc(c.get('suite_name'))}</td><td>{_esc(c.get('eval_type'))}</td>"
                f'<td class="num">—</td><td class="num">{_esc(p_txt)}</td>'
                f'<td class="num">—</td><td>{_esc(detail_txt)}</td>'
                f'<td><span class="badge {p_cls}">{_esc(p_txt)}</span></td></tr>'
            )

    corr_html = (
        '<section class="plane"><div class="plane-head"><h3>正确性对比摘要</h3></div>'
        '<div class="table-wrap"><table><thead><tr>'
        '<th>套件</th><th>类型</th><th class="num">基线 A</th><th class="num">候选 B</th>'
        '<th class="num">差值</th><th>变化明细</th><th>判定</th>'
        f"</tr></thead><tbody>{''.join(corr_rows)}</tbody></table></div></section>"
        if corr_rows
        else ""
    )

    unmatched_html = ""
    if unmatched:
        u_rows = "".join(
            f"<tr><td>{_esc('基线' if u.get('side') == 'baseline' else '候选')}</td>"
            f"<td>{_esc(u.get('load_key'))}</td>"
            f"<td>{_esc(u.get('reason'))}</td></tr>"
            for u in unmatched
        )
        unmatched_html = (
            '<section class="plane"><div class="plane-head"><h3>未匹配负载点</h3></div>'
            '<div class="table-wrap"><table><thead><tr><th>来源</th><th>负载点</th><th>原因</th></tr></thead>'
            f"<tbody>{u_rows}</tbody></table></div></section>"
        )

    diff_html = ""
    if config_diffs:
        d_rows = "".join(
            f"<tr><td class=\"mono\">{_esc(d.get('key'))}</td>"
            f"<td class=\"mono\">{_esc(d.get('baseline'))}</td>"
            f"<td class=\"mono\">{_esc(d.get('candidate'))}</td></tr>"
            for d in config_diffs
        )
        diff_html = (
            '<section class="plane"><div class="plane-head"><h3>配置差异</h3></div>'
            '<div class="table-wrap"><table><thead><tr><th>参数</th><th>基线 A</th><th>候选 B</th></tr></thead>'
            f"<tbody>{d_rows}</tbody></table></div></section>"
        )

    rules_html = ""
    if triggered_rules:

        def _fmt_rule_li(r: Mapping[str, Any]) -> str:
            msg = _esc(r.get("message"))
            rid = r.get("row_id")
            if rid:
                return f'<li><a href="#{_esc(rid)}" style="color:inherit;">{msg}</a> <span class="muted mono">({_esc(rid)})</span></li>'
            return f"<li>{msg}</li>"

        r_items = "".join(_fmt_rule_li(r) for r in triggered_rules)
        rules_html = f'<section class="plane alert-bad"><h3>触发规则</h3><ul>{r_items}</ul></section>'

    fallback_html = ""
    if (
        data.get("workload_match_note")
        and data["workload_match_note"] not in incomplete_reasons
    ):
        fallback_html = (
            '<section class="plane alert-warn">'
            f'<h3>负载筛选回退提示</h3><p>{_esc(data["workload_match_note"])}</p>'
            "</section>"
        )

    incomplete_html = ""
    if incomplete_reasons:
        inc_items = "".join(f"<li>{_esc(r)}</li>" for r in incomplete_reasons)
        incomplete_html = f'<section class="plane alert-warn"><h3>数据不完整 / 不可比原因 (exit_code={_esc(data.get("exit_code", 2))})</h3><ul>{inc_items}</ul></section>'

    # Embed compact JSON safely escaping </script>
    safe_json_str = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="color-scheme" content="light dark">
<title>AIB 版本对比报告 · {_esc(base_title)} vs {_esc(cand_title)}</title>
<style>
:root {{
  --bg: #f3f5f8; --surface: #ffffff; --subtle: #eef2f7; --border: #dce2ec;
  --text: #0f172a; --sec: #334155; --muted: #475569; --brand: #0369a1;
  --good: #047857; --good-bg: rgba(4,120,87,.10);
  --warn: #b45309; --warn-bg: rgba(180,83,9,.12);
  --bad: #dc2626; --bad-bg: rgba(220,38,38,.10);
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg: #0b0f17; --surface: #121826; --subtle: #182032; --border: #212c42;
    --text: #f1f5f9; --sec: #cbd5e1; --muted: #94a3b8; --brand: #38bdf8;
    --good: #34d399; --good-bg: rgba(52,211,153,.14);
    --warn: #fbbf24; --warn-bg: rgba(251,191,36,.15);
    --bad: #f87171; --bad-bg: rgba(248,113,113,.15);
  }}
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; padding: 24px; background: var(--bg); color: var(--text); font: 14px/1.5 -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif; }}
.wrap {{ max-width: 1180px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }}
.plane {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; }}
.plane-head {{ padding: 14px 18px; border-bottom: 1px solid var(--border); display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }}
h1 {{ margin: 0; font-size: 18px; }} h3 {{ margin: 0; font-size: 14px; }}
p {{ margin: 4px 0 0; }} .muted {{ color: var(--muted); font-size: 12px; }}
.mono, .num {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-variant-numeric: tabular-nums; }}
.num {{ text-align: right; }}
.toolbar {{ padding: 12px 18px; background: var(--subtle); display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; font-size: 12.5px; }}
select {{ background: var(--surface); color: var(--text); border: 1px solid #64748b; border-radius: 7px; padding: 5px 10px; font-size: 12.5px; }}
.table-wrap {{ overflow-x: auto; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th, td {{ padding: 10px 14px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
th {{ background: var(--subtle); color: var(--muted); font-size: 11.5px; text-transform: uppercase; letter-spacing: .04em; }}
tr:last-child td {{ border-bottom: 0; }}
.badge {{ display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 11.5px; font-weight: 600; }}
.badge.good {{ background: var(--good-bg); color: var(--good); }}
.badge.warn {{ background: var(--warn-bg); color: var(--warn); }}
.badge.bad {{ background: var(--bad-bg); color: var(--bad); }}
.badge.neutral {{ background: var(--subtle); color: var(--sec); }}
.delta-good {{ color: var(--good); font-weight: 600; }}
.delta-bad {{ color: var(--bad); font-weight: 600; }}
.delta-neutral {{ color: var(--muted); }}
.empty {{ padding: 28px; text-align: center; color: var(--muted); }}
.alert-bad {{ padding: 14px 18px; border-color: var(--bad); }}
.alert-bad ul {{ margin: 8px 0 0; padding-left: 20px; color: var(--bad); }}
.alert-warn {{ padding: 14px 18px; border-color: var(--warn); }}
.alert-warn ul {{ margin: 8px 0 0; padding-left: 20px; color: var(--warn); }}
</style>
</head>
<body>
<div class="wrap">
  <header class="plane">
    <div class="plane-head">
      <div>
        <h1>AIB 版本对比离线报告</h1>
        <p class="muted">基线 A：{_esc(base_title)} ({_esc(base_rev)}) · 候选 B：{_esc(cand_title)} ({_esc(cand_rev)})</p>
        {f'<p class="muted mono">{_esc(scope_line)}</p>' if scope_line else ''}
      </div>
      <div>
        <span class="badge {verdict_cls}">判定：{_esc(verdict_text)}</span>
        <span class="badge neutral">状态：{_esc(status_text)}</span>
      </div>
    </div>
    <div class="toolbar">
      <span>统计口径：{_esc(stat_label)} · {_esc(data.get("stats_note") or "")} · 匹配 {len(matched)} 点 / 未匹配 {len(unmatched)} 点</span>
      {f'<label>筛选工作负载：<select id="wl-filter"><option value="">全部工作负载</option>{wl_options}</select></label>' if workloads else ''}
    </div>
  </header>
  {fallback_html}
  {incomplete_html}
  {rules_html}
  {''.join(perf_sections)}
  {corr_html}
  {unmatched_html}
  {diff_html}
  <footer class="muted" style="text-align:center;">AI Infra Bench Studio Offline Report · 导出内容默认不含凭据、原始日志与逐题正文</footer>
</div>
<script id="aib-compare-data" type="application/json">{safe_json_str}</script>
<script>
(function(){{
  var sel = document.getElementById('wl-filter');
  if (!sel) return;
  sel.addEventListener('change', function(){{
    var val = sel.value;
    document.querySelectorAll('.load-point').forEach(function(el){{
      el.style.display = (!val || el.getAttribute('data-workload') === val) ? '' : 'none';
    }});
  }});
}})();
</script>
</body>
</html>
"""
