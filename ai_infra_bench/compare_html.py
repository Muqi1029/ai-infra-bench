"""Standalone zero-dependency offline HTML comparison report (T11).

Consumes the exact comparison dictionary returned by ``compare()`` (T05) so
terminal, JSON, and HTML outputs always share identical numbers, directions,
and verdicts. Produces a single self-contained HTML file with zero external
network requests and strict XSS-safe escaping.
"""

from __future__ import annotations

import html
import json
from typing import Any, Mapping


def _json_for_script(value: Any) -> str:
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def render_comparison_html(result: Mapping[str, Any]) -> str:
    """Render a T05 comparison dictionary into a self-contained offline HTML report."""
    base_label = str((result.get("baseline") or {}).get("label") or "baseline")
    cand_label = str((result.get("candidate") or {}).get("label") or "candidate")
    verdict = str(result.get("verdict") or "unknown").upper()
    status = str(result.get("status") or "unknown")
    title = f"AIB Comparison: {base_label} -> {cand_label}"

    safe_title = html.escape(title, quote=True)
    safe_base = html.escape(base_label, quote=True)
    safe_cand = html.escape(cand_label, quote=True)
    safe_verdict = html.escape(verdict, quote=True)
    safe_status = html.escape(status, quote=True)
    data_json = _json_for_script(result)

    return _HTML_TEMPLATE.format(
        title=safe_title,
        base_label=safe_base,
        cand_label=safe_cand,
        verdict=safe_verdict,
        status=safe_status,
        data_json=data_json,
    )


_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <title>{title}</title>
  <style>
    :root {{
      --bg-light: #f4f6fa;
      --bg-dark: #0c111b;
      --surface-light: #ffffff;
      --surface-dark: #141c2b;
      --subtle-light: #eef2f7;
      --subtle-dark: #1b2538;
      --border-light: #d7dfeb;
      --border-dark: #27344d;
      --text-light: #0f172a;
      --text-dark: #f1f5f9;
      --muted-light: #475569;
      --muted-dark: #94a3b8;
      --brand-light: #0369a1;
      --brand-dark: #38bdf8;
      --good-light: #047857;
      --good-dark: #34d399;
      --good-bg-light: #ecfdf5;
      --good-bg-dark: #064e3b;
      --bad-light: #b91c1c;
      --bad-dark: #fca5a5;
      --bad-bg-light: #fef2f2;
      --bad-bg-dark: #7f1d1d;
      --warn-light: #92400e;
      --warn-dark: #fcd34d;
      --warn-bg-light: #fffbeb;
      --warn-bg-dark: #78350f;

      --bg: var(--bg-light);
      --surface: var(--surface-light);
      --subtle: var(--subtle-light);
      --border: var(--border-light);
      --text: var(--text-light);
      --muted: var(--muted-light);
      --brand: var(--brand-light);
      --good: var(--good-light);
      --good-bg: var(--good-bg-light);
      --bad: var(--bad-light);
      --bad-bg: var(--bad-bg-light);
      --warn: var(--warn-light);
      --warn-bg: var(--warn-bg-light);

      color-scheme: light dark;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
    }}

    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: var(--bg-dark);
        --surface: var(--surface-dark);
        --subtle: var(--subtle-dark);
        --border: var(--border-dark);
        --text: var(--text-dark);
        --muted: var(--muted-dark);
        --brand: var(--brand-dark);
        --good: var(--good-dark);
        --good-bg: var(--good-bg-dark);
        --bad: var(--bad-dark);
        --bad-bg: var(--bad-bg-dark);
        --warn: var(--warn-dark);
        --warn-bg: var(--warn-bg-dark);
      }}
    }}

    @supports (color: light-dark(white, black)) {{
      :root {{
        --bg: light-dark(var(--bg-light), var(--bg-dark));
        --surface: light-dark(var(--surface-light), var(--surface-dark));
        --subtle: light-dark(var(--subtle-light), var(--subtle-dark));
        --border: light-dark(var(--border-light), var(--border-dark));
        --text: light-dark(var(--text-light), var(--text-dark));
        --muted: light-dark(var(--muted-light), var(--muted-dark));
        --brand: light-dark(var(--brand-light), var(--brand-dark));
        --good: light-dark(var(--good-light), var(--good-dark));
        --good-bg: light-dark(var(--good-bg-light), var(--good-bg-dark));
        --bad: light-dark(var(--bad-light), var(--bad-dark));
        --bad-bg: light-dark(var(--bad-bg-light), var(--bad-bg-dark));
        --warn: light-dark(var(--warn-light), var(--warn-dark));
        --warn-bg: light-dark(var(--warn-bg-light), var(--warn-bg-dark));
      }}
    }}

    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-size: 14px;
      line-height: 1.5;
    }}
    .mono {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-variant-numeric: tabular-nums;
    }}
    .page {{
      max-width: 1200px;
      margin: 0 auto;
      padding: 20px 16px 48px;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
    }}
    .header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }}
    .header h1 {{
      margin: 0;
      font-size: 18px;
      font-weight: 700;
    }}
    .subtitle {{
      margin: 4px 0 0;
      color: var(--muted);
      font-size: 13px;
    }}
    .badge {{
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 2px 9px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
      border: 1px solid var(--border);
      background: var(--subtle);
      color: var(--text);
      white-space: nowrap;
    }}
    .badge-good {{ background: var(--good-bg); color: var(--good); border-color: var(--good); }}
    .badge-bad {{ background: var(--bad-bg); color: var(--bad); border-color: var(--bad); }}
    .badge-warn {{ background: var(--warn-bg); color: var(--warn); border-color: var(--warn); }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 8px;
    }}
    [role="tablist"] {{
      display: flex;
      gap: 4px;
      overflow-x: auto;
      scroll-snap-type: inline proximity;
    }}
    [role="tab"] {{
      position: relative;
      flex: none;
      scroll-snap-align: start;
      background: transparent;
      border: 0;
      color: var(--muted);
      padding: 8px 12px;
      font: inherit;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
    }}
    [role="tab"]:focus-visible {{
      outline: 2px solid var(--brand);
      outline-offset: -2px;
    }}
    [role="tab"][aria-selected="true"] {{
      color: var(--brand);
    }}
    [role="tab"][aria-selected="true"]::after {{
      content: "";
      position: absolute;
      inset: auto 0 0;
      border-block-end: 3px solid var(--brand);
    }}
    .toggle-label {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 13px;
      color: var(--muted);
      cursor: pointer;
    }}
    .panel-stack {{
      display: grid;
    }}
    [role="tabpanel"] {{
      grid-area: 1 / 1;
    }}
    .panel-body {{
      padding-top: 14px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }}
    .table-wrapper {{
      overflow: auto;
      max-inline-size: 100%;
      max-block-size: min(560px, 75vh);
      container-type: inline-size;
      border: 1px solid var(--border);
      border-radius: 8px;
    }}
    table {{
      width: 100%;
      border-collapse: separate;
      border-spacing: 0;
      font-size: 13px;
    }}
    caption {{
      text-align: left;
      padding: 10px 12px;
      font-weight: 700;
      background: var(--subtle);
      border-bottom: 1px solid var(--border);
    }}
    thead {{
      position: sticky;
      inset-block-start: 0;
      z-index: 2;
    }}
    thead th {{
      background: var(--subtle);
      color: var(--muted);
      text-align: left;
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
      font-weight: 600;
      white-space: nowrap;
    }}
    tbody th, tbody td {{
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }}
    tbody th {{
      position: sticky;
      inset-inline-start: 0;
      z-index: 1;
      background: var(--surface);
      text-align: left;
      font-weight: 600;
      white-space: nowrap;
    }}
    .num {{ text-align: right; white-space: nowrap; }}
    .dir-improved {{ color: var(--good); font-weight: 700; }}
    .dir-regressed {{ color: var(--bad); font-weight: 700; }}
    .dir-unchanged {{ color: var(--muted); }}
    .dir-missing {{ color: var(--warn); font-weight: 600; }}
    .meta-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 10px;
    }}
    .meta-box {{
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      background: var(--subtle);
    }}
    .meta-box .k {{ font-size: 12px; color: var(--muted); }}
    .meta-box .v {{ font-size: 15px; font-weight: 700; margin-top: 2px; }}
    .diag-list {{ margin: 6px 0 0; padding-left: 20px; }}
    .diag-list li {{ margin: 4px 0; }}
    .empty {{ color: var(--muted); font-style: italic; padding: 8px 0; }}
    .footer-note {{ font-size: 12px; color: var(--muted); }}
  </style>
</head>
<body>
  <main class="page">
    <header class="card header">
      <div>
        <h1>AIB Offline Comparison: <span class="mono">{base_label}</span> &rarr; <span class="mono">{cand_label}</span></h1>
        <p class="subtitle" id="methodology-note">Loading comparison data...</p>
      </div>
      <div id="verdict-strip">
        <span class="badge mono">{verdict} ({status})</span>
      </div>
    </header>

    <section class="card" id="summary-section" aria-label="Overview"></section>

    <section class="card" id="workbench-section" aria-label="Workload Details">
      <div class="controls">
        <div role="tablist" id="workload-tablist" aria-label="Comparison Workloads"></div>
        <label class="toggle-label">
          <input type="checkbox" id="verbose-toggle">
          <span>Show P50/P99, per-round values &amp; sample details</span>
        </label>
      </div>
      <div class="panel-stack" id="workload-panels"></div>
    </section>

    <section class="card" id="diagnostics-section" aria-label="Rules and Diagnostics"></section>

    <footer class="footer-note">
      Generated offline by AI Infra Bench (zero external assets). All values match the companion JSON output.
    </footer>
  </main>

  <script id="comparison-data" type="application/json">{data_json}</script>
  <script>
  (function () {{
    "use strict";
    const dataEl = document.getElementById("comparison-data");
    const data = JSON.parse(dataEl.textContent || "{{}}");

    function el(tag, attrs, children) {{
      const node = document.createElement(tag);
      if (attrs) {{
        for (const [k, v] of Object.entries(attrs)) {{
          if (v === undefined || v === null) continue;
          if (k === "class") node.className = v;
          else if (k === "text") node.textContent = String(v);
          else node.setAttribute(k, String(v));
        }}
      }}
      if (Array.isArray(children)) {{
        for (const c of children) {{
          if (c !== null && c !== undefined) {{
            node.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
          }}
        }}
      }}
      return node;
    }}

    function fmtVal(val, unit) {{
      if (val === null || val === undefined) return "N/A";
      if (unit === "pp") return (Number(val) * 100).toFixed(2) + "%";
      if (unit === "reqs") return String(val);
      return Number(val).toFixed(2) + (unit ? " " + unit : "");
    }}

    function fmtDelta(m) {{
      const dir = m.direction || "missing";
      if (dir === "unconfigured") return "unconfigured";
      if (dir === "incomparable") return "incomparable";
      if (dir === "missing") return "N/A";
      if (m.diff_pp !== null && m.diff_pp !== undefined) {{
        const sign = m.diff_pp > 0 ? "+" : "";
        return sign + Number(m.diff_pp).toFixed(2) + " pp";
      }}
      if (m.pct_change !== null && m.pct_change !== undefined) {{
        const sign = m.pct_change > 0 ? "+" : "";
        return sign + Number(m.pct_change).toFixed(2) + "%";
      }}
      if (m.abs_diff !== null && m.abs_diff !== undefined) {{
        const sign = m.abs_diff > 0 ? "+" : "";
        return sign + String(m.abs_diff) + (m.unit ? " " + m.unit : "");
      }}
      return "N/A";
    }}

    function fmtDirLabel(dir) {{
      switch (dir) {{
        case "improved": return {{ text: "▲ IMPROVED", cls: "dir-improved" }};
        case "regressed": return {{ text: "▼ REGRESSED", cls: "dir-regressed" }};
        case "unchanged": return {{ text: "= UNCHANGED", cls: "dir-unchanged" }};
        case "unconfigured": return {{ text: "— UNCONFIGURED", cls: "dir-missing" }};
        case "incomparable": return {{ text: "! INCOMPARABLE", cls: "dir-missing" }};
        default: return {{ text: "? MISSING", cls: "dir-missing" }};
      }}
    }}

    function fmtRounds(info, unit) {{
      if (!info || info.median === null || info.median === undefined) return "N/A";
      const scale = unit === "pp" ? 100 : 1;
      const suf = unit === "pp" ? "%" : "";
      const vals = (info.values || []).map((v) => v === null ? "N/A" : (Number(v) * scale).toFixed(2) + suf);
      return "n=" + info.rounds + " [" + (Number(info.min) * scale).toFixed(2) + ".." + (Number(info.max) * scale).toFixed(2) + suf + "] (" + vals.join(", ") + ")";
    }}

    function verdictBadge(verdict, exitCode) {{
      const v = String(verdict || "unknown").toUpperCase();
      let sym = "●";
      let cls = "badge mono";
      if (v === "PASS") {{ sym = "✓"; cls += " badge-good"; }}
      else if (v === "FAIL") {{ sym = "✗"; cls += " badge-bad"; }}
      else if (v === "INCOMPLETE" || v === "ERROR") {{ sym = "!"; cls += " badge-warn"; }}
      return el("span", {{ class: cls, text: sym + " " + v + " (exit=" + exitCode + ")" }});
    }}

    document.getElementById("methodology-note").textContent =
      (data.methodology && data.methodology.note) || "Offline comparison report.";

    const vStrip = document.getElementById("verdict-strip");
    vStrip.textContent = "";
    vStrip.appendChild(verdictBadge(data.verdict, data.exit_code));

    // Overview metadata & experiment diffs
    const summarySec = document.getElementById("summary-section");
    const metaGrid = el("div", {{ class: "meta-grid" }}, [
      el("div", {{ class: "meta-box" }}, [
        el("div", {{ class: "k", text: "Baseline" }}),
        el("div", {{ class: "v mono", text: (data.baseline && data.baseline.label) || "baseline" }}),
        el("div", {{ class: "k mono", text: "Records: " + ((data.baseline && data.baseline.record_count) || 0) }}),
      ]),
      el("div", {{ class: "meta-box" }}, [
        el("div", {{ class: "k", text: "Candidate" }}),
        el("div", {{ class: "v mono", text: (data.candidate && data.candidate.label) || "candidate" }}),
        el("div", {{ class: "k mono", text: "Records: " + ((data.candidate && data.candidate.record_count) || 0) }}),
      ]),
      el("div", {{ class: "meta-box" }}, [
        el("div", {{ class: "k", text: "Matched Points" }}),
        el("div", {{
          class: "v mono",
          text:
            "Perf: " + (data.performance || []).length +
            " | Dataset: " + (data.eval_dataset || []).length +
            " | Logits: " + (data.eval_logits || []).length +
            " | Badcases: " + (data.badcases || []).length,
        }}),
        el("div", {{ class: "k mono", text: "Unmatched: " + (data.unmatched || []).length }}),
      ]),
    ]);
    summarySec.appendChild(metaGrid);

    const expDiffs = data.experiment_diffs || [];
    if (expDiffs.length > 0) {{
      const tbody = el("tbody", null, expDiffs.map((d) =>
        el("tr", null, [
          el("th", {{ scope: "row", class: "mono", text: d.field }}),
          el("td", {{ class: "mono", text: d.baseline === null || d.baseline === undefined ? "null" : String(d.baseline) }}),
          el("td", {{ class: "mono", text: d.candidate === null || d.candidate === undefined ? "null" : String(d.candidate) }}),
        ])
      ));
      const tblWrap = el("div", {{
        class: "table-wrapper",
        tabindex: "0",
        role: "region",
        "aria-labelledby": "exp-diff-cap",
        style: "margin-top: 12px;",
      }}, [
        el("table", null, [
          el("caption", {{ id: "exp-diff-cap", text: "Experiment Differences (Revision / Environment)" }}),
          el("thead", null, [el("tr", null, [
            el("th", {{ scope: "col", text: "Field" }}),
            el("th", {{ scope: "col", text: "Baseline" }}),
            el("th", {{ scope: "col", text: "Candidate" }}),
          ])]),
          tbody,
        ]),
      ]);
      summarySec.appendChild(tblWrap);
    }}

    // Build workload tabs
    const allItems = [];
    for (const p of data.performance || []) allItems.push({{ kind: "performance", item: p }});
    for (const d of data.eval_dataset || []) allItems.push({{ kind: "eval_dataset", item: d }});
    for (const l of data.eval_logits || []) allItems.push({{ kind: "eval_logits", item: l }});
    for (const h of data.eval_hidden_states || []) allItems.push({{ kind: "eval_hidden_states", item: h }});
    for (const b of data.badcases || []) allItems.push({{ kind: "badcase", item: b }});

    const tablist = document.getElementById("workload-tablist");
    const panelsContainer = document.getElementById("workload-panels");
    const verboseToggle = document.getElementById("verbose-toggle");

    const defaultPerfKeys = [
      "output_throughput_tps",
      "request_goodput_rps",
      "ttft_ms.p95",
      "tpot_ms.p95",
      "latency_ms.p95",
      "failed_requests",
      "failure_rate",
    ];
    const verbosePerfKeys = [
      "ttft_ms.p50",
      "ttft_ms.p99",
      "tpot_ms.p50",
      "tpot_ms.p99",
      "latency_ms.p50",
      "latency_ms.p99",
      "request_throughput_rps",
      "global_cache_ratio",
    ];

    function buildPerfPanelBody(item, verbose) {{
      const body = el("div", {{ class: "panel-body" }});
      const tags = el("div", {{ style: "display:flex;flex-wrap:wrap;gap:8px;align-items:center;" }}, [
        el("span", {{ class: "badge mono", text: "Rounds: base=" + item.baseline_rounds + ", cand=" + item.candidate_rounds }}),
        el("span", {{
          class: "badge mono " + (item.comparable ? "badge-good" : "badge-warn"),
          text: item.comparable ? "✓ COMPARABLE" : "! NOT COMPARABLE",
        }}),
        el("span", {{
          class: "badge mono " + (item.status === "ok" ? "badge-good" : "badge-warn"),
          text: "Execution: " + String(item.status || "unknown").toUpperCase(),
        }}),
      ]);
      body.appendChild(tags);

      const keys = verbose ? defaultPerfKeys.concat(verbosePerfKeys) : defaultPerfKeys;
      const metrics = item.metrics || {{}};
      const rows = [];
      for (const k of keys) {{
        const m = metrics[k];
        if (!m) continue;
        if (k === "request_goodput_rps" && item.goodput_status === "unconfigured" && !verbose) {{
          rows.push(el("tr", null, [
            el("th", {{ scope: "row", text: m.label || k }}),
            el("td", {{ class: "num mono", text: "unconfigured" }}),
            el("td", {{ class: "num mono", text: "unconfigured" }}),
            el("td", {{ class: "num mono", text: "—" }}),
            el("td", {{ class: "dir-missing", text: "— UNCONFIGURED" }}),
          ]));
          continue;
        }}
        const dirInfo = fmtDirLabel(m.direction);
        const cells = [
          el("th", {{ scope: "row", text: m.label || k }}),
          el("td", {{ class: "num mono", text: fmtVal(m.baseline, m.unit) }}),
          el("td", {{ class: "num mono", text: fmtVal(m.candidate, m.unit) }}),
          el("td", {{ class: "num mono", text: fmtDelta(m) }}),
          el("td", {{ class: dirInfo.cls, text: dirInfo.text }}),
        ];
        if (verbose) {{
          cells.push(el("td", {{ class: "mono", text: fmtRounds(m.baseline_rounds, m.unit) }}));
          cells.push(el("td", {{ class: "mono", text: fmtRounds(m.candidate_rounds, m.unit) }}));
        }}
        rows.push(el("tr", null, cells));
      }}

      const capId = "cap-perf-" + Math.random().toString(36).slice(2, 8);
      const headers = ["Metric", "Baseline", "Candidate", "Change", "Direction"];
      if (verbose) headers.push("Baseline Rounds", "Candidate Rounds");
      body.appendChild(
        el("div", {{ class: "table-wrapper", tabindex: "0", role: "region", "aria-labelledby": capId }}, [
          el("table", null, [
            el("caption", {{ id: capId, text: "Performance Metrics — " + item.workload_label }}),
            el("thead", null, [el("tr", null, headers.map((h, i) =>
              el("th", {{ scope: "col", class: i >= 1 && i <= 3 ? "num" : "", text: h }})
            ))]),
            el("tbody", null, rows),
          ]),
        ])
      );
      return body;
    }}

    function buildDatasetPanelBody(item, verbose) {{
      const body = el("div", {{ class: "panel-body" }});
      const sdiff = item.sample_diff || {{}};
      body.appendChild(
        el("div", {{ style: "display:flex;flex-wrap:wrap;gap:8px;" }}, [
          el("span", {{ class: "badge mono", text: "Paired samples: " + (sdiff.total_paired || 0) }}),
          el("span", {{
            class: "badge mono " + ((sdiff.correct_to_wrong_count || 0) > 0 ? "badge-bad" : "badge-good"),
            text: "Correct -> Wrong: " + (sdiff.correct_to_wrong_count || 0),
          }}),
          el("span", {{
            class: "badge mono " + ((sdiff.wrong_to_correct_count || 0) > 0 ? "badge-good" : ""),
            text: "Wrong -> Correct: " + (sdiff.wrong_to_correct_count || 0),
          }}),
          el("span", {{
            class: "badge mono " + ((sdiff.failed_count || 0) > 0 ? "badge-warn" : ""),
            text: "Failed: " + (sdiff.failed_count || 0),
          }}),
          el("span", {{
            class: "badge mono " + ((sdiff.missing_count || 0) > 0 ? "badge-warn" : ""),
            text: "Missing: " + (sdiff.missing_count || 0),
          }}),
        ])
      );

      const metrics = item.metrics || {{}};
      const rows = [];
      for (const k of ["accuracy", "wrong_rate", "failed_rate", "truncated_rate"]) {{
        const m = metrics[k];
        if (!m) continue;
        const dirInfo = fmtDirLabel(m.direction);
        rows.push(el("tr", null, [
          el("th", {{ scope: "row", text: m.label || k }}),
          el("td", {{ class: "num mono", text: fmtVal(m.baseline, m.unit) }}),
          el("td", {{ class: "num mono", text: fmtVal(m.candidate, m.unit) }}),
          el("td", {{ class: "num mono", text: fmtDelta(m) }}),
          el("td", {{ class: dirInfo.cls, text: dirInfo.text }}),
        ]));
      }}

      const capId = "cap-ds-" + Math.random().toString(36).slice(2, 8);
      body.appendChild(
        el("div", {{ class: "table-wrapper", tabindex: "0", role: "region", "aria-labelledby": capId }}, [
          el("table", null, [
            el("caption", {{ id: capId, text: "Dataset Accuracy — " + item.workload_label }}),
            el("thead", null, [el("tr", null, [
              el("th", {{ scope: "col", text: "Metric" }}),
              el("th", {{ scope: "col", class: "num", text: "Baseline" }}),
              el("th", {{ scope: "col", class: "num", text: "Candidate" }}),
              el("th", {{ scope: "col", class: "num", text: "Change" }}),
              el("th", {{ scope: "col", text: "Direction" }}),
            ])]),
            el("tbody", null, rows),
          ]),
        ])
      );

      if (verbose) {{
        const c2w = sdiff.correct_to_wrong || [];
        const w2c = sdiff.wrong_to_correct || [];
        const fl = sdiff.failed_samples || [];
        const ms = sdiff.missing_samples || [];
        const sampleRows = [];
        for (const x of c2w) sampleRows.push(["r" + x.round + ":" + x.sample_id, "Correct -> Wrong", "▼ REGRESSED"]);
        for (const x of w2c) sampleRows.push(["r" + x.round + ":" + x.sample_id, "Wrong -> Correct", "▲ IMPROVED"]);
        for (const x of fl) sampleRows.push(["r" + x.round + ":" + x.sample_id, x.baseline_status + " / " + x.candidate_status, "! FAILED"]);
        for (const x of ms) sampleRows.push(["r" + x.round + ":" + x.sample_id, "missing on " + x.missing_on, "? MISSING"]);
        if (sampleRows.length > 0) {{
          const scId = "cap-samp-" + Math.random().toString(36).slice(2, 8);
          body.appendChild(
            el("div", {{ class: "table-wrapper", tabindex: "0", role: "region", "aria-labelledby": scId }}, [
              el("table", null, [
                el("caption", {{ id: scId, text: "Per-Sample Transitions" }}),
                el("thead", null, [el("tr", null, [
                  el("th", {{ scope: "col", text: "Sample" }}),
                  el("th", {{ scope: "col", text: "Transition" }}),
                  el("th", {{ scope: "col", text: "Status" }}),
                ])]),
                el("tbody", null, sampleRows.map((r) => el("tr", null, [
                  el("th", {{ scope: "row", class: "mono", text: r[0] }}),
                  el("td", {{ text: r[1] }}),
                  el("td", {{ class: "mono", text: r[2] }}),
                ]))),
              ]),
            ])
          );
        }}
      }}
      return body;
    }}

    function buildLogitsPanelBody(item, verbose) {{
      const body = el("div", {{ class: "panel-body" }});
      const summ = item.summary || {{}};
      const tols = item.tolerances || {{}};
      const passed = item.passed;
      body.appendChild(
        el("div", {{ style: "display:flex;flex-wrap:wrap;gap:8px;" }}, [
          el("span", {{
            class: "badge mono " + (passed === true ? "badge-good" : passed === false ? "badge-bad" : "badge-warn"),
            text: passed === true ? "✓ PASS" : passed === false ? "✗ FAIL" : "? N/A",
          }}),
          el("span", {{
            class: "badge mono",
            text: "Token Match: " + (summ.token_match_rate !== null && summ.token_match_rate !== undefined ? (summ.token_match_rate * 100).toFixed(2) + "%" : "N/A"),
          }}),
          el("span", {{
            class: "badge mono",
            text: "Max |dLP|: " + (summ.max_abs_diff !== null && summ.max_abs_diff !== undefined ? String(summ.max_abs_diff) : "N/A"),
          }}),
          el("span", {{
            class: "badge mono",
            text: "First Div: " + (summ.first_divergence_pos !== null && summ.first_divergence_pos !== undefined ? String(summ.first_divergence_pos) : "none"),
          }}),
          el("span", {{
            class: "badge mono",
            text: "atol=" + String(tols.atol) + ", rtol=" + String(tols.rtol),
          }}),
        ])
      );

      const cases = item.cases || [];
      if (cases.length > 0 && (verbose || cases.length <= 16)) {{
        const capId = "cap-lg-" + Math.random().toString(36).slice(2, 8);
        body.appendChild(
          el("div", {{ class: "table-wrapper", tabindex: "0", role: "region", "aria-labelledby": capId }}, [
            el("table", null, [
              el("caption", {{ id: capId, text: "Logits Cases — " + item.workload_label }}),
              el("thead", null, [el("tr", null, [
                el("th", {{ scope: "col", text: "Case" }}),
                el("th", {{ scope: "col", class: "num", text: "Token Match" }}),
                el("th", {{ scope: "col", class: "num", text: "First Div" }}),
                el("th", {{ scope: "col", class: "num", text: "Max |dLP|" }}),
                el("th", {{ scope: "col", text: "Verdict" }}),
              ])]),
              el("tbody", null, cases.map((c) => el("tr", null, [
                el("th", {{ scope: "row", class: "mono", text: c.case_name || "default" }}),
                el("td", {{ class: "num mono", text: c.token_match_rate !== null && c.token_match_rate !== undefined ? (c.token_match_rate * 100).toFixed(2) + "%" : "N/A" }}),
                el("td", {{ class: "num mono", text: c.first_divergence_pos !== null && c.first_divergence_pos !== undefined ? String(c.first_divergence_pos) : "none" }}),
                el("td", {{ class: "num mono", text: c.max_abs_diff !== null && c.max_abs_diff !== undefined ? String(c.max_abs_diff) : "N/A" }}),
                el("td", {{ class: c.passed ? "dir-improved" : "dir-regressed", text: c.passed ? "✓ PASS" : "✗ FAIL" }}),
              ]))),
            ]),
          ])
        );
      }}
      return body;
    }}

    function buildHiddenStatesPanelBody(item) {{
      const body = el("div", {{ class: "panel-body" }});
      const summ = item.summary || {{}};
      const tols = item.tolerances || {{}};
      const verdictText = item.passed === true ? "✓ PASS" : item.passed === false ? "✗ FAIL" : "OBSERVED";
      const verdictCls = item.passed === true ? "badge-good" : item.passed === false ? "badge-bad" : "badge-warn";
      body.appendChild(
        el("div", {{ style: "display:flex;flex-wrap:wrap;gap:8px;align-items:center;" }}, [
          el("span", {{ class: "badge mono " + verdictCls, text: verdictText }}),
          el("span", {{
            class: "badge mono " + (item.reference_verified ? "badge-good" : "badge-warn"),
            text: item.reference_verified ? "Ref: VERIFIED" : "Ref: UNVERIFIED",
          }}),
          el("span", {{ class: "badge mono", text: "Source: " + (item.source || "unknown") }}),
        ])
      );
      if (item.reference_warning) {{
        body.appendChild(el("p", {{ class: "dir-missing", text: item.reference_warning }}));
      }}
      body.appendChild(
        el("div", {{ class: "meta-grid" }}, [
          el("div", {{ class: "meta-box" }}, [
            el("div", {{ class: "k", text: "Shape Match" }}),
            el("div", {{ class: "v mono", text: summ.shape_match === true ? "YES" : summ.shape_match === false ? "NO" : "N/A" }}),
          ]),
          el("div", {{ class: "meta-box" }}, [
            el("div", {{ class: "k", text: "Cosine Similarity" }}),
            el("div", {{ class: "v mono", text: summ.cosine_similarity !== null && summ.cosine_similarity !== undefined ? Number(summ.cosine_similarity).toFixed(6) : "N/A" }}),
          ]),
          el("div", {{ class: "meta-box" }}, [
            el("div", {{ class: "k", text: "Max |Δ|" }}),
            el("div", {{ class: "v mono", text: summ.max_abs_diff !== null && summ.max_abs_diff !== undefined ? String(summ.max_abs_diff) : "N/A" }}),
          ]),
          el("div", {{ class: "meta-box" }}, [
            el("div", {{ class: "k", text: "Tolerance (atol / rtol)" }}),
            el("div", {{ class: "v mono", text: String(tols.atol ?? "N/A") + " / " + String(tols.rtol ?? "N/A") }}),
          ]),
        ])
      );
      return body;
    }}

    function buildBadcasePanelBody(item) {{
      const body = el("div", {{ class: "panel-body" }});
      const vText = item.passed === true ? "✓ PASS" : item.passed === false ? "✗ FAIL" : "INCOMPLETE";
      const vCls = item.passed === true ? "badge-good" : item.passed === false ? "badge-bad" : "badge-warn";
      body.appendChild(
        el("div", {{ style: "display:flex;flex-wrap:wrap;gap:8px;align-items:center;" }}, [
          el("span", {{ class: "badge mono " + vCls, text: vText }}),
          el("span", {{ class: "badge mono", text: "Required fail: " + (item.required_failures || []).length }}),
          el("span", {{ class: "badge mono", text: "Non-req regress: " + (item.non_required_regressions || []).length }}),
        ])
      );
      const cases = item.cases || [];
      if (cases.length > 0) {{
        const cCap = "cap-bc-" + Math.random().toString(36).slice(2, 8);
        body.appendChild(
          el("div", {{ class: "table-wrapper", tabindex: "0", role: "region", "aria-labelledby": cCap }}, [
            el("table", null, [
              el("caption", {{ id: cCap, text: "Per-Case Regression Status" }}),
              el("thead", null, [el("tr", null, [
                el("th", {{ scope: "col", text: "Case ID" }}),
                el("th", {{ scope: "col", text: "Priority" }}),
                el("th", {{ scope: "col", text: "Baseline" }}),
                el("th", {{ scope: "col", text: "Candidate" }}),
                el("th", {{ scope: "col", text: "Change" }}),
              ])]),
              el("tbody", null, cases.map((c) => el("tr", null, [
                el("th", {{ scope: "row", class: "mono", text: c.case_id }}),
                el("td", {{ class: "mono", text: (c.priority || "") + (c.required ? " *" : "") }}),
                el("td", {{ text: c.baseline_passed === true ? "PASS" : c.baseline_passed === false ? "FAIL" : "N/A" }}),
                el("td", {{ text: c.candidate_passed === true ? "PASS" : c.candidate_passed === false ? "FAIL" : "N/A" }}),
                el("td", {{ class: c.change === "improved" ? "dir-improved" : c.change === "regressed" ? "dir-regressed" : "", text: c.change || "" }}),
              ]))),
            ]),
          ])
        );
      }}
      return body;
    }}

    let activeIndex = 0;
    function renderWorkloads() {{
      tablist.textContent = "";
      panelsContainer.textContent = "";
      if (allItems.length === 0) {{
        panelsContainer.appendChild(el("p", {{ class: "empty", text: "No matched workloads to display." }}));
        return;
      }}
      const verbose = verboseToggle.checked;
      const tabs = [];
      const panels = [];

      function selectTab(index, moveFocus) {{
        activeIndex = index;
        tabs.forEach((t, i) => {{
          const sel = i === index;
          t.setAttribute("aria-selected", sel ? "true" : "false");
          t.tabIndex = sel ? 0 : -1;
        }});
        panels.forEach((p, i) => {{
          const sel = i === index;
          if (sel) {{
            p.removeAttribute("hidden");
            p.tabIndex = 0;
          }} else {{
            p.setAttribute("hidden", "until-found");
            p.removeAttribute("tabindex");
          }}
        }});
        tabs[index].scrollIntoView({{ block: "nearest", inline: "nearest" }});
        if (moveFocus) tabs[index].focus();
      }}

      allItems.forEach((entry, idx) => {{
        const tabId = "wl-tab-" + idx;
        const prefix = entry.kind === "performance" ? "[Perf] " : entry.kind === "eval_dataset" ? "[Eval] " : entry.kind === "eval_hidden_states" ? "[Hidden] " : entry.kind === "badcase" ? "[Badcase] " : "[Logits] ";
        const tab = el("button", {{
          type: "button",
          role: "tab",
          id: tabId,
          "aria-selected": idx === activeIndex ? "true" : "false",
          tabindex: idx === activeIndex ? "0" : "-1",
          text: prefix + entry.item.workload_label,
        }});
        tab.addEventListener("click", () => selectTab(idx, false));
        tab.addEventListener("keydown", (ev) => {{
          let next = null;
          if (ev.key === "ArrowRight") next = (idx + 1) % allItems.length;
          else if (ev.key === "ArrowLeft") next = (idx - 1 + allItems.length) % allItems.length;
          else if (ev.key === "Home") next = 0;
          else if (ev.key === "End") next = allItems.length - 1;
          if (next !== null) {{
            ev.preventDefault();
            selectTab(next, true);
          }}
        }});
        tabs.push(tab);
        tablist.appendChild(tab);

        const panel = el("div", {{
          role: "tabpanel",
          "aria-labelledby": tabId,
        }});
        if (idx === activeIndex) {{
          panel.tabIndex = 0;
        }} else {{
          panel.setAttribute("hidden", "until-found");
        }}
        panel.addEventListener("beforematch", () => selectTab(idx, false));

        if (entry.kind === "performance") panel.appendChild(buildPerfPanelBody(entry.item, verbose));
        else if (entry.kind === "eval_dataset") panel.appendChild(buildDatasetPanelBody(entry.item, verbose));
        else if (entry.kind === "eval_hidden_states") panel.appendChild(buildHiddenStatesPanelBody(entry.item));
        else if (entry.kind === "badcase") panel.appendChild(buildBadcasePanelBody(entry.item));
        else panel.appendChild(buildLogitsPanelBody(entry.item, verbose));

        panels.push(panel);
        panelsContainer.appendChild(panel);
      }});
    }}

    verboseToggle.addEventListener("change", renderWorkloads);
    renderWorkloads();

    // Rules, Unmatched & Incomparable Diagnostics
    const diagSec = document.getElementById("diagnostics-section");
    const rules = data.rule_results || [];
    const unmatched = data.unmatched || [];
    const reasons = data.incomparable_reasons || [];

    if (rules.length > 0) {{
      const rCap = "cap-rules";
      diagSec.appendChild(
        el("div", {{ class: "table-wrapper", tabindex: "0", role: "region", "aria-labelledby": rCap }}, [
          el("table", null, [
            el("caption", {{ id: rCap, text: "Rule Evaluation" }}),
            el("thead", null, [el("tr", null, [
              el("th", {{ scope: "col", text: "Rule" }}),
              el("th", {{ scope: "col", text: "Workload" }}),
              el("th", {{ scope: "col", class: "num", text: "Threshold" }}),
              el("th", {{ scope: "col", class: "num", text: "Actual" }}),
              el("th", {{ scope: "col", text: "Result" }}),
              el("th", {{ scope: "col", text: "Detail" }}),
            ])]),
            el("tbody", null, rules.map((r) => el("tr", null, [
              el("th", {{ scope: "row", class: "mono", text: r.rule }}),
              el("td", {{ class: "mono", text: r.workload || "—" }}),
              el("td", {{ class: "num mono", text: r.threshold !== null && r.threshold !== undefined ? String(r.threshold) : "N/A" }}),
              el("td", {{ class: "num mono", text: r.actual !== null && r.actual !== undefined ? String(r.actual) : "N/A" }}),
              el("td", {{
                class: r.passed === true ? "dir-improved" : r.passed === false ? "dir-regressed" : "dir-missing",
                text: r.passed === true ? "✓ PASS" : r.passed === false ? "✗ FAIL" : "? MISSING",
              }}),
              el("td", {{ text: r.reason || "" }}),
            ]))),
          ]),
        ])
      );
    }}

    if (unmatched.length > 0) {{
      const uCap = "cap-unmatched";
      diagSec.appendChild(
        el("div", {{
          class: "table-wrapper",
          tabindex: "0",
          role: "region",
          "aria-labelledby": uCap,
          style: rules.length ? "margin-top: 14px;" : "",
        }}, [
          el("table", null, [
            el("caption", {{ id: uCap, text: "Unmatched / Missing Workloads" }}),
            el("thead", null, [el("tr", null, [
              el("th", {{ scope: "col", text: "Side" }}),
              el("th", {{ scope: "col", text: "Kind" }}),
              el("th", {{ scope: "col", text: "Workload" }}),
              el("th", {{ scope: "col", text: "Reason" }}),
            ])]),
            el("tbody", null, unmatched.map((u) => el("tr", null, [
              el("th", {{ scope: "row", class: "mono", text: u.side }}),
              el("td", {{ class: "mono", text: u.kind }}),
              el("td", {{ class: "mono", text: u.workload_label }}),
              el("td", {{ text: u.reason }}),
            ]))),
          ]),
        ])
      );
    }}

    if (reasons.length > 0) {{
      diagSec.appendChild(el("h2", {{ style: "font-size:14px;margin:14px 0 4px;", text: "Incomplete / Comparability Diagnostics" }}));
      diagSec.appendChild(el("ul", {{ class: "diag-list" }}, reasons.map((msg) => el("li", {{ text: msg }}))));
    }}

    if (!rules.length && !unmatched.length && !reasons.length) {{
      diagSec.appendChild(el("p", {{ class: "empty", text: "No threshold violations or comparability warnings." }}));
    }}
  }})();
  </script>
</body>
</html>
"""
