"""Standalone HTML report template for ``aib plot-metrics``."""

REPORT_HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <script>
  try {
    if (!document.documentElement.classList.contains("aib-embed")) {
      var s = localStorage.getItem("aib-color-scheme");
      if (s === "light" || s === "dark") {
        document.querySelector('meta[name="color-scheme"]').content = s;
      }
    }
  } catch (_e) {}
  </script>
  <title>__AIB_TITLE__</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {
      color-scheme: light dark;
      --bg: light-dark(#f3f5f8, #0b0f17);
      --surface: light-dark(#ffffff, #121826);
      --surface-subtle: light-dark(#eef2f7, #182032);
      --control-bg: light-dark(#ffffff, #090d16);
      --border: light-dark(#dce2ec, #212c42);
      --control-border: #64748b;
      --control-border-hover: light-dark(#334155, #94a3b8);
      --text: light-dark(#0f172a, #f1f5f9);
      --text-sec: light-dark(#334155, #cbd5e1);
      --text-muted: light-dark(#475569, #94a3b8);
      --brand: light-dark(#0369a1, #38bdf8);
      --brand-fg: light-dark(#ffffff, #06283d);
      --brand-soft: light-dark(rgb(3 105 161 / 0.10), rgb(56 189 248 / 0.14));
      --emerald: light-dark(#047857, #34d399);
      --emerald-soft: light-dark(rgb(4 120 87 / 0.10), rgb(52 211 153 / 0.14));
      --amber: light-dark(#b45309, #fbbf24);
      --amber-soft: light-dark(rgb(180 83 9 / 0.12), rgb(251 191 36 / 0.15));
      --crimson: light-dark(#dc2626, #f87171);
      --crimson-soft: light-dark(rgb(220 38 38 / 0.10), rgb(248 113 113 / 0.15));
      --rail-bg: #111622;
      --rail-surface: #1a2234;
      --rail-border: #232d42;
      --rail-text: #f1f5f9;
      --rail-muted: #94a3b8;
      --rail-accent: #38bdf8;
      --scroll-thumb: light-dark(#94a3b8, #475569);
      --scroll-track: light-dark(#eef2f7, #0f172a);
      --font-sans: "Inter", "Geist", -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
      --font-mono: "JetBrains Mono", "Geist Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      accent-color: var(--brand);
      caret-color: var(--brand);
      scrollbar-color: var(--scroll-thumb) var(--scroll-track);
    }

    :root:has(> head > meta[name="color-scheme"][content="dark"]) {
      color-scheme: dark;
    }

    :root:has(> head > meta[name="color-scheme"][content="light"]) {
      color-scheme: light;
    }

    * { box-sizing: border-box; }

    ::selection {
      background: var(--brand-soft);
      color: var(--text);
    }

    :focus-visible {
      outline: 2px solid var(--brand);
      outline-offset: 2px;
    }

    html {
      scroll-behavior: smooth;
    }

    @media (prefers-reduced-motion: reduce) {
      html { scroll-behavior: auto; }
      *, *::before, *::after { transition-duration: 0.01ms !important; animation-duration: 0.01ms !important; }
    }

    body {
      margin: 0;
      font-family: var(--font-sans);
      font-size: 14px;
      line-height: 1.5;
      color: var(--text);
      background: var(--bg);
      -webkit-font-smoothing: antialiased;
    }

    .tabular-mono {
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums slashed-zero;
      font-feature-settings: "tnum" 1, "zero" 1;
    }

    .sr-only {
      position: absolute;
      width: 1px;
      height: 1px;
      padding: 0;
      margin: -1px;
      overflow: hidden;
      clip-path: inset(50%);
      white-space: nowrap;
      border: 0;
    }

    /* Anchored Graphite-Indigo Masthead (theme-invariant instrument frame) */
    .masthead {
      position: sticky;
      top: 0;
      z-index: 30;
      background: var(--rail-bg);
      border-bottom: 1px solid var(--rail-border);
      color: var(--rail-text);
    }

    .masthead-inner {
      max-width: 1560px;
      margin: 0 auto;
      padding: 10px 24px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px 16px;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
      min-width: 0;
    }

    .brand-mark {
      width: 28px;
      height: 28px;
      border-radius: 7px;
      background: var(--rail-accent);
      color: #06283d;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
    }

    .brand-copy {
      display: flex;
      align-items: baseline;
      gap: 10px;
      min-width: 0;
      flex-wrap: wrap;
    }

    .brand h1 {
      margin: 0;
      font-size: 15px;
      font-weight: 700;
      letter-spacing: -0.02em;
      color: var(--rail-text);
      white-space: nowrap;
    }

    .brand-meta {
      font-size: 12px;
      color: var(--rail-muted);
      white-space: nowrap;
    }

    .toolbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }

    .seg-group {
      display: inline-flex;
      align-items: center;
      background: var(--rail-surface);
      border: 1px solid var(--rail-border);
      border-radius: 8px;
      padding: 2px;
      gap: 2px;
    }

    .seg-group-light {
      background: var(--surface-subtle);
      border: 1px solid var(--border);
    }

    .seg-btn {
      border: none;
      background: transparent;
      color: var(--rail-muted);
      font-family: var(--font-sans);
      font-size: 12px;
      font-weight: 600;
      line-height: 1.3;
      padding: 5px 9px;
      border-radius: 6px;
      cursor: pointer;
      transition: background-color 150ms ease, color 150ms ease;
      white-space: nowrap;
    }

    .seg-btn:hover {
      color: var(--rail-text);
    }

    .seg-btn.active {
      background: #27344f;
      color: #ffffff;
    }

    .seg-group-light .seg-btn {
      color: var(--text-muted);
    }

    .seg-group-light .seg-btn:hover {
      color: var(--text);
    }

    .seg-group-light .seg-btn.active {
      background: var(--surface);
      color: var(--text);
      outline: 1px solid var(--border);
    }

    .rail-btn {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      height: 30px;
      padding: 0 10px;
      border-radius: 7px;
      border: 1px solid var(--rail-border);
      background: var(--rail-surface);
      color: var(--rail-text);
      font-family: var(--font-sans);
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      transition: border-color 150ms ease, background-color 150ms ease, color 150ms ease;
      white-space: nowrap;
    }

    .rail-btn:hover {
      border-color: var(--rail-muted);
      background: #222d44;
    }

    .rail-btn[aria-pressed="true"] {
      border-color: var(--rail-accent);
      background: rgb(56 189 248 / 0.16);
      color: var(--rail-accent);
    }

    .rail-btn-primary {
      background: var(--rail-accent);
      border-color: var(--rail-accent);
      color: #06283d;
    }

    .rail-btn-primary:hover {
      background: #7dd3fc;
      border-color: #7dd3fc;
      color: #06283d;
    }

    /* Theme icon CSS-driven visibility (no JS needed to match OS preference) */
    .theme-opt-light { display: none; }
    .theme-opt-dark { display: inline-flex; align-items: center; gap: 5px; }

    @media (prefers-color-scheme: dark) {
      :root:not(:has(> head > meta[name="color-scheme"][content="light"])) .theme-opt-dark { display: none; }
      :root:not(:has(> head > meta[name="color-scheme"][content="light"])) .theme-opt-light { display: inline-flex; align-items: center; gap: 5px; }
    }

    :root:has(> head > meta[name="color-scheme"][content="dark"]) .theme-opt-dark { display: none; }
    :root:has(> head > meta[name="color-scheme"][content="dark"]) .theme-opt-light { display: inline-flex; align-items: center; gap: 5px; }
    :root:has(> head > meta[name="color-scheme"][content="light"]) .theme-opt-light { display: none; }
    :root:has(> head > meta[name="color-scheme"][content="light"]) .theme-opt-dark { display: inline-flex; align-items: center; gap: 5px; }

    /* Main Workspace Canvas */
    main {
      max-width: 1560px;
      margin: 0 auto;
      padding: 20px 24px 40px;
      display: flex;
      flex-direction: column;
      gap: 20px;
    }

    /* Flat Work Plane (DESIGN.md: 12px radius, 1px hairline, zero resting shadow) */
    .work-plane {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
    }

    .plane-band {
      padding: 12px 16px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px 14px;
    }

    .plane-band + .plane-band {
      border-top: 1px solid var(--border);
    }

    .plane-band-subtle {
      background: var(--surface-subtle);
    }

    .control-label {
      font-size: 12.5px;
      font-weight: 600;
      color: var(--text-sec);
      white-space: nowrap;
    }

    #label-chips {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      flex: 1;
      min-width: 220px;
    }

    .chip {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      height: 30px;
      padding: 0 10px;
      border-radius: 7px;
      border: 1px solid var(--control-border);
      background: var(--control-bg);
      color: var(--text-sec);
      font-family: var(--font-mono);
      font-size: 12px;
      font-weight: 500;
      cursor: pointer;
      transition: border-color 150ms ease, background-color 150ms ease, color 150ms ease;
    }

    .chip:hover {
      border-color: var(--control-border-hover);
      background: var(--surface-subtle);
      color: var(--text);
    }

    .chip.active {
      border-color: var(--brand);
      background: var(--brand-soft);
      color: var(--text);
      font-weight: 600;
    }

    .chip-dot {
      width: 8px;
      height: 8px;
      border-radius: 9999px;
      flex-shrink: 0;
      opacity: 0.38;
    }

    .chip.active .chip-dot {
      opacity: 1;
    }

    .chip-base-tag {
      font-family: var(--font-sans);
      font-size: 10.5px;
      font-weight: 700;
      padding: 1px 5px;
      border-radius: 4px;
      background: var(--brand);
      color: var(--brand-fg);
      margin-left: 2px;
    }

    .btn {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      height: 30px;
      padding: 0 10px;
      border-radius: 7px;
      border: 1px solid var(--control-border);
      background: var(--control-bg);
      color: var(--text);
      font-family: var(--font-sans);
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      transition: border-color 150ms ease, background-color 150ms ease, color 150ms ease;
      white-space: nowrap;
    }

    .btn:hover {
      border-color: var(--control-border-hover);
      background: var(--surface-subtle);
    }

    .field-input,
    .field-select {
      height: 30px;
      padding: 0 9px;
      border-radius: 7px;
      border: 1px solid var(--control-border);
      background: var(--control-bg);
      color: var(--text);
      font-family: var(--font-sans);
      font-size: 12.5px;
      transition: border-color 150ms ease;
    }

    .field-input:hover,
    .field-select:hover {
      border-color: var(--control-border-hover);
    }

    .field-input::placeholder {
      color: var(--text-muted);
    }

    .field-input-num {
      width: 78px;
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums slashed-zero;
    }

    .compare-group {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      flex-wrap: wrap;
    }

    .band-divider {
      width: 1px;
      height: 18px;
      background: var(--border);
    }

    /* Unified 4-Column Telemetry Readout Plane (zero nested cards) */
    .kpi-plane {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      overflow: hidden;
    }

    .kpi-plane:empty {
      display: none;
    }

    .kpi-cell {
      padding: 16px 18px;
      min-width: 0;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }

    .kpi-cell + .kpi-cell {
      border-left: 1px solid var(--border);
    }

    .kpi-label {
      font-size: 12px;
      font-weight: 600;
      color: var(--text-muted);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
    }

    .kpi-value {
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums slashed-zero;
      font-size: 21px;
      font-weight: 700;
      letter-spacing: -0.02em;
      color: var(--text);
      line-height: 1.25;
      margin-top: 2px;
    }

    .kpi-unit {
      font-size: 12.5px;
      font-weight: 500;
      color: var(--text-muted);
      margin-left: 3px;
    }

    .kpi-foot {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      flex-wrap: wrap;
      margin-top: 2px;
      font-size: 12px;
    }

    .kpi-winner {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      color: var(--text-sec);
      font-weight: 600;
      min-width: 0;
    }

    .kpi-winner-name {
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      max-width: 170px;
    }

    .kpi-load {
      color: var(--text-muted);
      font-size: 11.5px;
    }

    .delta-pill {
      display: inline-flex;
      align-items: center;
      gap: 2px;
      padding: 1px 6px;
      border-radius: 6px;
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums slashed-zero;
      font-size: 11.5px;
      font-weight: 600;
      white-space: nowrap;
    }

    .delta-good {
      background: var(--emerald-soft);
      color: var(--emerald);
    }

    .delta-bad {
      background: var(--crimson-soft);
      color: var(--crimson);
    }

    .delta-neutral {
      background: var(--surface-subtle);
      color: var(--text-muted);
    }

    /* Quick Section Jump Bar */
    .section-nav {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
    }

    .section-nav:empty {
      display: none;
    }

    .nav-pill {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 5px 10px;
      border-radius: 7px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text-sec);
      text-decoration: none;
      font-size: 12px;
      font-weight: 600;
      transition: border-color 150ms ease, color 150ms ease, background-color 150ms ease;
    }

    .nav-pill:hover {
      border-color: var(--brand);
      color: var(--brand);
      background: var(--brand-soft);
    }

    /* Dashboard Sections */
    #dashboard {
      display: flex;
      flex-direction: column;
      gap: 24px;
    }

    .dashboard-section {
      display: flex;
      flex-direction: column;
      gap: 10px;
      scroll-margin-top: 72px;
    }

    .section-head {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
      padding: 0 2px;
    }

    .section-title {
      margin: 0;
      font-size: 15.5px;
      font-weight: 700;
      letter-spacing: -0.015em;
      color: var(--text);
    }

    .section-desc {
      margin: 0;
      font-size: 12.5px;
      color: var(--text-muted);
    }

    /* Hairline-divided Chart Grid inside a single flat Work Plane */
    .chart-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
    }

    .chart-grid.single-col {
      grid-template-columns: minmax(0, 1fr);
    }

    .metric-panel {
      min-width: 0;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }

    .metric-panel.span-full {
      grid-column: 1 / -1;
    }

    .metric-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 12px 16px;
      border-bottom: 1px solid var(--border);
      flex-wrap: wrap;
    }

    .metric-title-wrap {
      display: flex;
      flex-direction: column;
      gap: 2px;
      min-width: 0;
    }

    .metric-title {
      font-size: 13.5px;
      font-weight: 700;
      color: var(--text);
      letter-spacing: -0.01em;
    }

    .metric-subtitle {
      font-size: 11.5px;
      color: var(--text-muted);
    }

    .metric-head-right {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-shrink: 0;
    }

    .unit-badge {
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 600;
      color: var(--text-muted);
      background: var(--surface-subtle);
      padding: 2px 7px;
      border-radius: 6px;
    }

    .opt-tag {
      font-size: 11px;
      font-weight: 600;
      color: var(--brand);
      background: var(--brand-soft);
      padding: 2px 7px;
      border-radius: 6px;
      white-space: nowrap;
    }

    .metric-plot {
      min-width: 0;
      min-height: 320px;
      padding: 4px 6px 6px;
    }

    .metric-plot.hero-plot {
      min-height: 388px;
    }

    .plot-offline-msg {
      padding: 42px 20px;
      text-align: center;
      color: var(--text-muted);
      font-size: 13px;
    }

    /* Sortable Responsive Ledger Table (modern-web-guidance compliant) */
    .ledger-plane {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
    }

    .ledger-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 12px 16px;
      border-bottom: 1px solid var(--border);
      flex-wrap: wrap;
    }

    .table-wrap {
      overflow: auto;
      max-inline-size: 100%;
      max-block-size: min(560px, 75vh);
      container-type: inline-size;
    }

    table {
      width: 100%;
      min-inline-size: 860px;
      border-collapse: separate;
      border-spacing: 0;
      font-size: 12.5px;
    }

    thead {
      position: sticky;
      inset-block-start: 0;
      z-index: 2;
    }

    thead th {
      background: var(--surface-subtle);
      color: var(--text-muted);
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      text-align: left;
      border-bottom: 1px solid var(--border);
      padding: 9px 12px;
      white-space: nowrap;
    }

    thead th:has(> button.sort-btn) {
      padding: 0;
    }

    thead th:first-child {
      position: sticky;
      inset-inline-start: 0;
      z-index: 3;
      box-shadow: 1px 0 0 var(--border);
    }

    button.sort-btn {
      width: 100%;
      min-height: 34px;
      padding: 8px 12px;
      border: none;
      background: transparent;
      color: inherit;
      font: inherit;
      letter-spacing: inherit;
      text-transform: inherit;
      display: inline-flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      cursor: pointer;
      white-space: nowrap;
      transition: color 150ms ease, background-color 150ms ease;
    }

    button.sort-btn:hover {
      color: var(--text);
      background: var(--brand-soft);
    }

    .sort-icon {
      width: 12px;
      height: 12px;
      flex-shrink: 0;
      opacity: 0.35;
      transition: transform 150ms ease, opacity 150ms ease;
    }

    th[aria-sort] button.sort-btn {
      color: var(--brand);
    }

    th[aria-sort] .sort-icon {
      opacity: 1;
      color: var(--brand);
    }

    th[aria-sort="descending"] .sort-icon {
      transform: rotate(180deg);
    }

    tbody tr {
      view-transition-name: match-element;
    }

    @media (prefers-reduced-motion: reduce) {
      ::view-transition-group(*),
      ::view-transition-old(*),
      ::view-transition-new(*) {
        animation: none;
      }
    }

    tbody th,
    tbody td {
      padding: 9px 12px;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
      vertical-align: middle;
    }

    tbody th {
      position: sticky;
      inset-inline-start: 0;
      z-index: 1;
      background: var(--surface);
      text-align: left;
      font-weight: 600;
      color: var(--text);
      box-shadow: 1px 0 0 var(--border);
    }

    tbody tr:hover th,
    tbody tr:hover td {
      background: var(--surface-subtle);
    }

    tbody tr:last-child th,
    tbody tr:last-child td {
      border-bottom: none;
    }

    .cell-num {
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums slashed-zero;
      color: var(--text);
    }

    .cell-sub {
      color: var(--text-muted);
      font-size: 11.5px;
      margin-left: 4px;
    }

    .tps-cell {
      display: flex;
      flex-direction: column;
      gap: 4px;
      min-width: 132px;
    }

    .tps-cell-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
    }

    .tps-bar-track {
      height: 5px;
      border-radius: 9999px;
      background: var(--surface-subtle);
      overflow: hidden;
    }

    .tps-bar-fill {
      height: 100%;
      border-radius: 9999px;
    }

    .more-metrics {
      border: 1px solid var(--border);
      border-radius: 10px;
      background: var(--surface);
      overflow: hidden;
    }

    .more-metrics > summary {
      list-style: none;
      cursor: pointer;
      padding: 10px 14px;
      font-size: 12.5px;
      font-weight: 600;
      color: var(--text-sec);
      background: var(--surface-subtle);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      transition: color 150ms ease;
    }

    .more-metrics > summary::-webkit-details-marker {
      display: none;
    }

    .more-metrics > summary:hover {
      color: var(--text);
    }

    .more-metrics[open] > summary {
      border-bottom: 1px solid var(--border);
    }

    .more-metrics-body {
      padding: 14px;
      background: var(--bg);
    }

    .empty-plane {
      background: var(--surface);
      border: 1px dashed var(--control-border);
      border-radius: 12px;
      padding: 40px 24px;
      text-align: center;
      color: var(--text-muted);
      font-size: 13.5px;
    }

    footer {
      color: var(--text-muted);
      font-size: 12px;
      padding-top: 8px;
      text-align: center;
    }

    @media (max-width: 1180px) {
      .kpi-plane {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
      .kpi-cell:nth-child(3) {
        border-left: none;
        border-top: 1px solid var(--border);
      }
      .kpi-cell:nth-child(4) {
        border-top: 1px solid var(--border);
      }
    }

    @media (max-width: 960px) {
      .chart-grid {
        grid-template-columns: minmax(0, 1fr);
      }
    }

    @media (max-width: 640px) {
      .masthead-inner, main {
        padding-left: 14px;
        padding-right: 14px;
      }
      .kpi-plane {
        grid-template-columns: minmax(0, 1fr);
      }
      .kpi-cell + .kpi-cell {
        border-left: none;
        border-top: 1px solid var(--border);
      }
      .band-divider {
        display: none;
      }
    }

    /* Studio iframe embed mode */
    html.aib-embed body {
      background: var(--surface);
      overflow-x: hidden;
    }
    html.aib-embed .brand,
    html.aib-embed #theme-toggle,
    html.aib-embed footer {
      display: none !important;
    }
    html.aib-embed .masthead {
      position: static;
      background: var(--surface-subtle);
      border-bottom: 1px solid var(--border);
      color: var(--text);
    }
    html.aib-embed .masthead-inner {
      max-width: none;
      padding: 8px 14px;
      justify-content: flex-start;
    }
    html.aib-embed .masthead .seg-group {
      background: var(--control-bg);
      border: 1px solid var(--border);
    }
    html.aib-embed .masthead .seg-btn {
      color: var(--text-muted);
    }
    html.aib-embed .masthead .seg-btn:hover {
      color: var(--text);
    }
    html.aib-embed .masthead .seg-btn.active {
      background: var(--brand);
      color: var(--brand-fg);
    }
    html.aib-embed .masthead .rail-btn {
      background: var(--control-bg);
      border: 1px solid var(--control-border);
      color: var(--text);
    }
    html.aib-embed .masthead .rail-btn:hover {
      border-color: var(--control-border-hover);
      background: var(--surface-subtle);
    }
    html.aib-embed .masthead .rail-btn[aria-pressed="true"] {
      border-color: var(--brand);
      background: var(--brand-soft);
      color: var(--brand);
    }
    html.aib-embed .masthead .rail-btn-primary {
      background: var(--brand);
      border-color: var(--brand);
      color: var(--brand-fg);
    }
    html.aib-embed main {
      max-width: none;
      padding: 14px 16px 20px;
      gap: 14px;
    }
  </style>
</head>
<body>
<header class="masthead">
  <div class="masthead-inner">
    <div class="brand">
      <span class="brand-mark" aria-hidden="true">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
          <path d="M12 14l4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/>
        </svg>
      </span>
      <div class="brand-copy">
        <h1>__AIB_TITLE__</h1>
        <span id="brand-meta" class="brand-meta tabular-mono"></span>
      </div>
    </div>
    <div class="toolbar">
      <div class="seg-group" id="xaxis-tabs" role="group" aria-label="X-axis load dimension">
        <button type="button" class="seg-btn active" data-xmode="auto">Auto X</button>
        <button type="button" class="seg-btn" data-xmode="concurrency">Concurrency</button>
        <button type="button" class="seg-btn" data-xmode="qps">QPS</button>
      </div>
      <div class="seg-group" id="stat-tabs" role="group" aria-label="Latency and token percentiles">
        <button type="button" class="seg-btn active" data-stat="Mean,P99">Mean + P99</button>
        <button type="button" class="seg-btn" data-stat="Mean">Mean</button>
        <button type="button" class="seg-btn" data-stat="P50">P50</button>
        <button type="button" class="seg-btn" data-stat="P95">P95</button>
        <button type="button" class="seg-btn" data-stat="P99">P99</button>
        <button type="button" class="seg-btn" data-stat="ALL">All</button>
      </div>
      <button id="log-y-toggle" class="rail-btn" type="button" aria-pressed="false" title="Toggle logarithmic Y-axis on latency charts">Log Y</button>
      <button id="export" class="rail-btn rail-btn-primary" type="button">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/>
        </svg>
        <span>Export selected HTML</span>
      </button>
      <button id="theme-toggle" class="rail-btn" type="button">
        <span class="theme-opt-dark">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>
          </svg>
          <span class="sr-only">Switch to dark theme</span>
        </span>
        <span class="theme-opt-light">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/>
          </svg>
          <span class="sr-only">Switch to light theme</span>
        </span>
      </button>
    </div>
  </div>
</header>

<main>
  <section class="work-plane" aria-label="Experiment scope and comparison controls">
    <div class="plane-band">
      <span class="control-label">Runs</span>
      <input id="chip-search" class="field-input" type="search" placeholder="Filter labels..." hidden aria-label="Filter run labels">
      <div id="label-chips"></div>
      <select id="label-select" multiple hidden></select>
      <div class="compare-group">
        <button id="select-all" class="btn" type="button">Select all</button>
        <button id="clear-all" class="btn" type="button">Clear</button>
        <button id="randomize" class="btn" type="button">Randomize</button>
      </div>
    </div>
    <div class="plane-band plane-band-subtle">
      <div class="compare-group">
        <label class="control-label" for="baseline-select">Baseline</label>
        <select id="baseline-select" class="field-select tabular-mono"></select>
      </div>
      <span class="band-divider" aria-hidden="true"></span>
      <div class="compare-group">
        <span class="control-label">SLO target</span>
        <label class="control-label" for="slo-ttft" style="font-weight:500;">TTFT &le;</label>
        <input id="slo-ttft" class="field-input field-input-num" type="number" min="1" step="any" placeholder="ms" aria-label="TTFT SLO threshold in milliseconds">
        <label class="control-label" for="slo-tpot" style="font-weight:500;">TPOT &le;</label>
        <input id="slo-tpot" class="field-input field-input-num" type="number" min="1" step="any" placeholder="ms" aria-label="TPOT SLO threshold in milliseconds">
      </div>
      <span class="band-divider" aria-hidden="true"></span>
      <div class="compare-group">
        <span class="control-label">Chart view</span>
        <div class="seg-group seg-group-light" id="chart-style-tabs" role="group" aria-label="Chart view style">
          <button type="button" class="seg-btn active" data-style="auto">Auto</button>
          <button type="button" class="seg-btn" data-style="line">Lines</button>
          <button type="button" class="seg-btn" data-style="bar">Bars</button>
        </div>
      </div>
    </div>
  </section>

  <div id="kpi-strip" class="kpi-plane" aria-label="Peak telemetry summary"></div>
  <nav id="section-nav" class="section-nav" aria-label="Report sections"></nav>
  <div id="dashboard"></div>
  <footer>AI Infra Bench &copy; 2026</footer>
</main>

<script id="metrics-data" type="application/json">__AIB_DATA_JSON__</script>
<script>
const DATA = JSON.parse(document.getElementById("metrics-data").textContent);
const PALETTE_LIGHT = ["#0369a1", "#d95f02", "#047857", "#7c3aed", "#be185d", "#b45309", "#0f766e", "#4338ca", "#b91c1c", "#475569"];
const PALETTE_DARK  = ["#38bdf8", "#fb923c", "#34d399", "#a78bfa", "#f472b6", "#fbbf24", "#2dd4bf", "#818cf8", "#f87171", "#cbd5e1"];
const MARKER_SYMBOLS = ["circle", "diamond", "square", "triangle-up", "cross", "hexagon", "triangle-down", "star"];
const SECTION_ORDER = ["Overview", "Latency", "Cache", "Spec", "Token Usage", "Finish Reason", "Other"];
const STAT_SUFFIX = new RegExp(" / (Mean|P50|P95|P99)$");
const BIN_SUFFIX = new RegExp(" / bin (\\d+)$");
const STAT_DASH = { Mean: "solid", P50: "dot", P95: "dash", P99: "dashdot" };

const DISPLAY_NAMES = {
  "Output throughput": "Output Throughput",
  "Total token throughput": "Total Token Throughput",
  "Input throughput": "Input Throughput",
  "Request Throughput": "Request Throughput",
  "Request goodput": "Request Goodput",
  "Request goodput / Ratio": "Goodput Compliance",
  "Mean finished requests per second": "Request Throughput",
  "TPOT(ecl the ttft)": "TPOT (excl. TTFT)",
  "Latency": "End-to-End Latency",
  "Prompt tokens": "Prompt Tokens",
  "Completion tokens": "Completion Tokens",
  "Reasoning tokens": "Reasoning Tokens",
  "Cached tokens": "Cached Tokens (Per Request)",
  "Total prompt tokens": "Total Prompt Tokens",
  "Total completion tokens": "Total Completion Tokens",
  "Total reasoning tokens": "Total Reasoning Tokens",
  "Total cached tokens": "Total Cached Tokens",
  "Total cached tokens device": "Cached Tokens — L1 Device",
  "Total cached tokens host": "Cached Tokens — L2 Host",
  "Total cached tokens storage": "Cached Tokens — L3 Storage",
  "Global cache ratio": "Global Cache Hit Ratio",
  "Cached token ratio": "Per-Request Cache Ratio",
  "Avg Spec Accept Rate(All Verify)": "Spec Accept Rate",
  "Avg Spec Accept Length(All Verify)": "Spec Accept Length",
  "Agg Spec Correct Drafts Histogram": "Draft Acceptance Length Distribution",
  "Total Spec Correct Drafts Histogram": "Draft Acceptance Length Distribution"
};

const SECONDARY_METRICS_BY_SECTION = {
  Overview: new Set(["Duration", "Request goodput / Ratio"]),
  Cache: new Set(["Total cached tokens", "Cached tokens"]),
  Spec: new Set(["Total Proposed Drafts", "Total Correct Drafts", "Total Verify Count"]),
  "Token Usage": new Set(["Total prompt tokens", "Total completion tokens", "Total reasoning tokens"])
};

const ZERO_SKIP_METRICS = new Set([
  "Total reasoning tokens",
  "Reasoning tokens",
  "Total cached tokens"
]);

const LOWER_IS_BETTER_TOKENS = ["ttft", "tpot", "itl", "latency", "duration"];
const OVERVIEW_PRIORITY = [
  "Output throughput",
  "Total token throughput",
  "Request Throughput",
  "Mean finished requests per second",
  "Request goodput",
  "Input throughput",
  "Duration"
];

let xAxisMode = "auto";
let activeStats = new Set(["Mean", "P99"]);
let chartStyle = "auto";
let paretoLatencyKey = "TTFT";
let logYLatency = false;
let baselineLabel = "";
let sloTtftMs = null;
let sloTpotMs = null;
let chipQuery = "";

const colorSchemeMeta = document.querySelector('meta[name="color-scheme"]');
const brandMeta = document.getElementById("brand-meta");
const labelSelect = document.getElementById("label-select");
const labelChips = document.getElementById("label-chips");
const chipSearch = document.getElementById("chip-search");
const baselineSelect = document.getElementById("baseline-select");
const sloTtftInput = document.getElementById("slo-ttft");
const sloTpotInput = document.getElementById("slo-tpot");
const logYBtn = document.getElementById("log-y-toggle");
const kpiStrip = document.getElementById("kpi-strip");
const sectionNav = document.getElementById("section-nav");
const dashboard = document.getElementById("dashboard");

const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });

function isDarkMode() {
  const content = colorSchemeMeta ? colorSchemeMeta.content : "light dark";
  if (content === "dark") return true;
  if (content === "light") return false;
  return Boolean(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
}

function activePalette() {
  return isDarkMode() ? PALETTE_DARK : PALETTE_LIGHT;
}

function labelColor(label) {
  const idx = DATA.labels.indexOf(label);
  const pal = activePalette();
  return pal[(idx >= 0 ? idx : 0) % pal.length];
}

function labelSymbol(label) {
  const idx = DATA.labels.indexOf(label);
  return MARKER_SYMBOLS[(idx >= 0 ? idx : 0) % MARKER_SYMBOLS.length];
}

function hexToRgba(hex, alpha) {
  const clean = hex.replace("#", "");
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch]);
}

function displayMetricName(name) {
  return DISPLAY_NAMES[name] || name;
}

function isLowerBetter(metricName) {
  const lower = String(metricName || "").toLowerCase();
  return LOWER_IS_BETTER_TOKENS.some((tok) => lower.includes(tok));
}

function fmtNum(v, decimals = 2) {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  return v.toLocaleString(undefined, { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
}

function fmtCompact(v) {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  if (Math.abs(v) >= 1000) return v.toLocaleString(undefined, { maximumFractionDigits: 1 });
  if (Math.abs(v) >= 100) return v.toFixed(1);
  return v.toFixed(2);
}

function selectedLabels() {
  return DATA.selected_labels.filter((label) => DATA.labels.includes(label));
}

function effectiveBaseline(labels) {
  return baselineLabel && labels.includes(baselineLabel) ? baselineLabel : "";
}

function effectiveXMode() {
  return xAxisMode === "auto" ? (DATA.default_x_mode || "concurrency") : xAxisMode;
}

function pointX(point) {
  const mode = effectiveXMode();
  if (mode === "qps" && point.qps != null) return point.qps;
  if (mode === "concurrency" && point.concurrency != null) return point.concurrency;
  return point.x;
}

function runLoadValue(run) {
  const mode = effectiveXMode();
  if (mode === "qps" && run.qps != null) return run.qps;
  if (mode === "concurrency" && run.concurrency != null) return run.concurrency;
  return run.x;
}

function formatLoadTag(conc, qps) {
  const mode = effectiveXMode();
  if (mode === "qps" && qps != null) return `q=${Number(qps)}`;
  if (conc != null) return `c=${Number(conc)}`;
  if (qps != null) return `q=${Number(qps)}`;
  return "";
}

function xAxisTitle() {
  return effectiveXMode() === "qps" ? "Request Rate (QPS)" : "Concurrency";
}

function primaryStatKey() {
  if (activeStats.size === 1) {
    const only = [...activeStats][0];
    if (only !== "ALL") return only;
  }
  return "Mean";
}

function themeColors() {
  const dark = isDarkMode();
  return dark
    ? {
        paper: "#121826",
        plot: "#121826",
        text: "#f1f5f9",
        sec: "#cbd5e1",
        muted: "#94a3b8",
        grid: "rgba(148, 163, 184, 0.14)",
        line: "#2b3954",
        hoverBg: "#0b0f17",
        hoverBorder: "#334155",
        brand: "#38bdf8",
        emerald: "#34d399",
        amber: "#fbbf24",
        crimson: "#f87171",
        frontier: "#94a3b8"
      }
    : {
        paper: "#ffffff",
        plot: "#ffffff",
        text: "#0f172a",
        sec: "#334155",
        muted: "#475569",
        grid: "rgba(15, 23, 42, 0.08)",
        line: "#cbd5e1",
        hoverBg: "#0f172a",
        hoverBorder: "#1e293b",
        brand: "#0369a1",
        emerald: "#047857",
        amber: "#b45309",
        crimson: "#dc2626",
        frontier: "#475569"
      };
}

function basePlotlyLayout(xTitle, yTitle, opts = {}) {
  const c = themeColors();
  const showLegend = opts.showLegend !== false;
  const height = opts.height || 320;
  const topMargin = showLegend ? 44 : 18;
  return {
    height,
    margin: { l: opts.marginLeft ?? 62, r: opts.marginRight ?? 22, t: topMargin, b: opts.marginBottom ?? 48 },
    xaxis: {
      title: { text: xTitle, font: { family: "Inter, -apple-system, sans-serif", color: c.muted, size: 11.5 }, standoff: 10 },
      showgrid: Boolean(opts.xGrid),
      gridcolor: c.grid,
      griddash: "dot",
      zeroline: false,
      showline: true,
      linecolor: c.line,
      linewidth: 1,
      ticks: "outside",
      ticklen: 4,
      tickcolor: c.line,
      tickfont: { family: "JetBrains Mono, ui-monospace, monospace", color: c.muted, size: 11 },
      automargin: true
    },
    yaxis: {
      title: { text: yTitle, font: { family: "Inter, -apple-system, sans-serif", color: c.muted, size: 11.5 }, standoff: 8 },
      showgrid: opts.yGrid !== false,
      gridcolor: c.grid,
      griddash: "dot",
      zeroline: Boolean(opts.yZeroLine),
      zerolinecolor: c.line,
      zerolinewidth: 1,
      showline: true,
      linecolor: c.line,
      linewidth: 1,
      ticks: "outside",
      ticklen: 4,
      tickcolor: c.line,
      tickfont: { family: "JetBrains Mono, ui-monospace, monospace", color: c.muted, size: 11 },
      type: opts.logY ? "log" : "linear",
      automargin: true
    },
    hovermode: opts.hovermode || "closest",
    showlegend: showLegend,
    legend: {
      orientation: "h",
      y: 1.04,
      yanchor: "bottom",
      x: 0,
      xanchor: "left",
      bgcolor: "rgba(0,0,0,0)",
      font: { family: "Inter, -apple-system, sans-serif", color: c.sec, size: 11.5 },
      itemclick: "toggle",
      itemdoubleclick: "toggleothers"
    },
    paper_bgcolor: c.paper,
    plot_bgcolor: c.plot,
    font: { family: "Inter, -apple-system, sans-serif", color: c.text, size: 12 },
    hoverlabel: {
      bgcolor: c.hoverBg,
      bordercolor: c.hoverBorder,
      font: { family: "JetBrains Mono, ui-monospace, monospace", color: "#f8fafc", size: 11.5 },
      align: "left"
    },
    shapes: [],
    annotations: []
  };
}

function safePlot(el, traces, layout, config = {}) {
  if (typeof Plotly === "undefined") {
    el.innerHTML = '<div class="plot-offline-msg">Interactive chart requires Plotly.js (CDN unavailable offline). All KPI readouts, filters, and the sortable Run Comparison Ledger below remain available.</div>';
    return;
  }
  Plotly.newPlot(el, traces, layout, {
    responsive: true,
    displaylogo: false,
    modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
    toImageButtonOptions: { format: "png", scale: 2, filename: "ai-infra-bench-chart" },
    ...config
  });
}

function deltaBadgeHtml(candidateVal, baseVal, lowerBetter = false, prefix = "") {
  if (typeof candidateVal !== "number" || typeof baseVal !== "number" || baseVal === 0) return "";
  const pct = ((candidateVal - baseVal) / Math.abs(baseVal)) * 100;
  const good = lowerBetter ? pct <= 0 : pct >= 0;
  const cls = Math.abs(pct) < 0.05 ? "delta-neutral" : (good ? "delta-good" : "delta-bad");
  const sign = pct > 0 ? "+" : "";
  return `<span class="delta-pill ${cls}">${prefix}${sign}${pct.toFixed(1)}%</span>`;
}

function medianValue(values) {
  if (!values || !values.length) return undefined;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function runMatchKey(run) {
  if (run.match_key) return run.match_key;
  return `${run.workload_group || ""}::${run.axis_mode || run.mode || ""}::${run.concurrency ?? ""}::${run.qps ?? ""}`;
}

function aggregateRunsByLabelLoad(runs) {
  const buckets = new Map();
  runs.forEach((run) => {
    const load = runLoadValue(run);
    const matchKey = runMatchKey(run);
    const key = `${run.label}::${matchKey}::${load}`;
    if (!buckets.has(key)) {
      buckets.set(key, {
        label: run.label,
        load,
        matchKey,
        workload_group: run.workload_group || "",
        axis_mode: run.axis_mode || run.mode || "",
        conc: run.concurrency,
        qps: run.qps,
        storage_backend: run.storage_backend || "",
        rounds: 0,
        lists: {}
      });
    }
    const bucket = buckets.get(key);
    bucket.rounds += 1;
    if (!bucket.storage_backend && run.storage_backend) bucket.storage_backend = run.storage_backend;
    Object.entries(run).forEach(([k, v]) => {
      if (k === "concurrency" || k === "qps" || k === "x" || k === "load" || k === "rounds") return;
      if (typeof v === "number" && Number.isFinite(v)) {
        if (!bucket.lists[k]) bucket.lists[k] = [];
        bucket.lists[k].push(v);
      }
    });
  });
  return [...buckets.values()].map((b) => {
    const med = {
      label: b.label,
      load: b.load,
      matchKey: b.matchKey,
      workload_group: b.workload_group,
      axis_mode: b.axis_mode,
      concurrency: b.conc,
      qps: b.qps,
      rounds: b.rounds,
      storage_backend: b.storage_backend
    };
    Object.keys(b.lists).forEach((k) => { med[k] = medianValue(b.lists[k]); });
    return med;
  });
}

function computeParetoHull(points, maximizeY) {
  // points: [{x, y, ...}] where larger x is always better
  if (!points.length) return [];
  const sorted = [...points].sort((a, b) => (b.x - a.x) || (maximizeY ? (b.y - a.y) : (a.y - b.y)));
  const hull = [];
  let bestY = maximizeY ? -Infinity : Infinity;
  for (const pt of sorted) {
    const dominates = maximizeY ? pt.y > bestY : pt.y < bestY;
    if (dominates) {
      hull.push(pt);
      bestY = pt.y;
    }
  }
  return hull.sort((a, b) => a.x - b.x);
}

function syncBaselineSelect(labels) {
  if (baselineLabel && !labels.includes(baselineLabel)) {
    baselineLabel = "";
  }
  baselineSelect.replaceChildren();
  const noneOpt = document.createElement("option");
  noneOpt.value = "";
  noneOpt.textContent = "None (absolute values)";
  baselineSelect.append(noneOpt);
  labels.forEach((label) => {
    const opt = document.createElement("option");
    opt.value = label;
    opt.textContent = label;
    baselineSelect.append(opt);
  });
  baselineSelect.value = baselineLabel;
}

function syncControls() {
  const selected = new Set(selectedLabels());
  const base = effectiveBaseline([...selected]);
  [...labelSelect.options].forEach((opt) => { opt.selected = selected.has(opt.value); });
  syncBaselineSelect([...selected]);

  const totalRuns = (DATA.runs || []).filter((r) => selected.has(r.label)).length;
  brandMeta.textContent = `${selected.size}/${DATA.labels.length} labels · ${totalRuns} runs`;

  labelChips.replaceChildren(...DATA.labels
    .filter((l) => !chipQuery || l.toLowerCase().includes(chipQuery))
    .map((label) => {
      const active = selected.has(label);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip" + (active ? " active" : "");
      btn.setAttribute("aria-pressed", String(active));
      const dot = document.createElement("span");
      dot.className = "chip-dot";
      dot.style.background = labelColor(label);
      btn.append(dot, document.createTextNode(label));
      if (label === base) {
        const tag = document.createElement("span");
        tag.className = "chip-base-tag";
        tag.textContent = "BASE";
        btn.append(tag);
      }
      btn.addEventListener("click", () => {
        if (selected.has(label)) {
          DATA.selected_labels = DATA.selected_labels.filter((item) => item !== label);
        } else {
          DATA.selected_labels = [...DATA.selected_labels, label];
        }
        syncControls();
        render();
      });
      return btn;
    }));
}

function groupMetrics(metrics) {
  const groups = [];
  const percentileGroups = new Map();
  const histogramGroups = new Map();
  metrics.forEach((metric) => {
    const binMatch = metric.name.match(BIN_SUFFIX);
    if (binMatch) {
      const baseName = metric.name.slice(0, -binMatch[0].length);
      let hGroup = histogramGroups.get(baseName);
      if (!hGroup) {
        hGroup = { name: baseName, unit: metric.unit, isHistogram: true, bins: [], variants: [] };
        groups.push(hGroup);
        histogramGroups.set(baseName, hGroup);
      }
      hGroup.bins.push({ bin: Number(binMatch[1]), metric });
      hGroup.variants.push({ stat: "", metric });
      return;
    }
    const match = metric.name.match(STAT_SUFFIX);
    const baseName = match ? metric.name.slice(0, -match[0].length) : metric.name;
    let group = match ? percentileGroups.get(baseName) : null;
    if (!group) {
      group = { name: baseName, unit: metric.unit, variants: [] };
      groups.push(group);
      if (match) percentileGroups.set(baseName, group);
    }
    group.variants.push({ stat: match ? match[1] : "", metric });
  });
  histogramGroups.forEach((g) => g.bins.sort((a, b) => a.bin - b.bin));
  return groups;
}

function dashboardCategories() {
  const sections = new Map();
  DATA.categories.forEach((category) => {
    category.metrics.forEach((metric) => {
      (metric.sections || [metric.section || category.name]).forEach((sectionName) => {
        if (!sections.has(sectionName)) sections.set(sectionName, { name: sectionName, metrics: [] });
        sections.get(sectionName).metrics.push(metric);
      });
    });
  });
  return [...sections.values()]
    .sort((a, b) => {
      const ai = SECTION_ORDER.indexOf(a.name);
      const bi = SECTION_ORDER.indexOf(b.name);
      return (ai < 0 ? 99 : ai) - (bi < 0 ? 99 : bi);
    })
    .map((s) => {
      const grouped = groupMetrics(s.metrics);
      if (s.name === "Overview") {
        grouped.sort((a, b) => {
          const ai = OVERVIEW_PRIORITY.indexOf(a.name);
          const bi = OVERVIEW_PRIORITY.indexOf(b.name);
          return (ai < 0 ? 99 : ai) - (bi < 0 ? 99 : bi);
        });
      }
      return { ...s, metrics: grouped };
    });
}

function renderKpis(labels) {
  kpiStrip.replaceChildren();
  const runs = aggregateRunsByLabelLoad((DATA.runs || []).filter((r) => labels.includes(r.label)));
  if (!runs.length) return;

  const base = effectiveBaseline(labels);
  const baseRuns = base ? runs.filter((r) => r.label === base) : [];
  const statKey = primaryStatKey();

  const pickBest = (key, unit, title, lowerBetter, extraFormatter = null) => {
    const valid = runs.filter((r) => typeof r[key] === "number" && (!lowerBetter || r[key] > 0));
    if (!valid.length) return null;
    const winner = valid.reduce((a, b) => (lowerBetter ? (b[key] < a[key] ? b : a) : (b[key] > a[key] ? b : a)));
    let baseVal = null;
    if (base && winner.label !== base && baseRuns.length) {
      const bValid = baseRuns.filter((r) => typeof r[key] === "number" && (!lowerBetter || r[key] > 0));
      if (bValid.length) {
        const bBest = bValid.reduce((a, b) => (lowerBetter ? (b[key] < a[key] ? b : a) : (b[key] > a[key] ? b : a)));
        baseVal = bBest[key];
      }
    }
    return {
      title,
      value: fmtCompact(winner[key]),
      unit,
      extra: extraFormatter ? extraFormatter(winner[key]) : "",
      winner: winner.label,
      load: formatLoadTag(winner.concurrency, winner.qps),
      deltaHtml: baseVal != null ? deltaBadgeHtml(winner[key], baseVal, lowerBetter) : ""
    };
  };

  const ttftKey = runs.some((r) => typeof r[`TTFT / ${statKey}`] === "number") ? `TTFT / ${statKey}` : "TTFT / Mean";
  const tpotKey = runs.some((r) => typeof r[`TPOT(ecl the ttft) / ${statKey}`] === "number")
    ? `TPOT(ecl the ttft) / ${statKey}`
    : "TPOT(ecl the ttft) / Mean";
  const ttftTag = ttftKey.split(" / ")[1] || "Mean";
  const tpotTag = tpotKey.split(" / ")[1] || "Mean";

  [
    pickBest("Output throughput", "tok/s", "Peak Output Throughput", false),
    pickBest("Total token throughput", "tok/s", "Peak Total Throughput", false),
    pickBest(ttftKey, "ms", `Lowest TTFT (${ttftTag})`, true),
    pickBest(tpotKey, "ms", `Lowest TPOT (${tpotTag})`, true, (ms) => `${(1000 / ms).toFixed(1)} tok/s/u`)
  ].filter(Boolean).forEach((item) => {
    const cell = document.createElement("div");
    cell.className = "kpi-cell";
    cell.innerHTML =
      `<div class="kpi-label"><span>${escapeHtml(item.title)}</span>${item.extra ? `<span class="tabular-mono" style="font-weight:500;">${escapeHtml(item.extra)}</span>` : ""}</div>` +
      `<div class="kpi-value">${escapeHtml(item.value)}<span class="kpi-unit">${escapeHtml(item.unit)}</span></div>` +
      `<div class="kpi-foot">` +
        `<span class="kpi-winner"><span style="width:8px;height:8px;border-radius:9999px;background:${labelColor(item.winner)};flex-shrink:0;"></span><span class="kpi-winner-name" title="${escapeHtml(item.winner)}">${escapeHtml(item.winner)}</span>${item.load ? `<span class="kpi-load tabular-mono">${escapeHtml(item.load)}</span>` : ""}</span>` +
        `${item.deltaHtml}` +
      `</div>`;
    kpiStrip.append(cell);
  });
}

function shouldAnnotatePoint(index, total) {
  if (total <= 5) return true;
  if (index === 0 || index === total - 1) return true;
  return index === Math.floor(total / 2);
}

function renderParetoSection(labels, navItems) {
  const runs = aggregateRunsByLabelLoad((DATA.runs || []).filter((r) => labels.includes(r.label)));
  if (runs.length < 2) return;

  const statKey = primaryStatKey();
  const c = themeColors();

  const latencyChoices = [
    { key: "TTFT", label: "TTFT", field: `TTFT / ${statKey}`, fallback: "TTFT / Mean" },
    { key: "TPOT", label: "TPOT", field: `TPOT(ecl the ttft) / ${statKey}`, fallback: "TPOT(ecl the ttft) / Mean" },
    { key: "ITL", label: "ITL", field: `ITL / ${statKey}`, fallback: "ITL / Mean" },
    { key: "E2E", label: "E2E", field: `Latency / ${statKey}`, fallback: "Latency / Mean" }
  ].filter((ch) => runs.some((r) => typeof (r[ch.field] ?? r[ch.fallback]) === "number"));

  if (latencyChoices.length && !latencyChoices.some((ch) => ch.key === paretoLatencyKey)) {
    paretoLatencyKey = latencyChoices[0].key;
  }
  const activeLatChoice = latencyChoices.find((ch) => ch.key === paretoLatencyKey) || latencyChoices[0];

  const specs = [
    {
      id: "pareto-interactivity",
      title: "Output Throughput vs. User Speed",
      subtitle: `Interactivity derived from ${statKey} TPOT · trajectories ordered by load`,
      optText: "Higher & right is better",
      unit: "tok/s",
      xTitle: `Interactivity (1000 / ${statKey} TPOT, tok/s/user)`,
      yTitle: "Output Throughput (tokens/s)",
      maximizeY: true,
      sloType: "tpot_x",
      extract: (r) => {
        const tpot = r[`TPOT(ecl the ttft) / ${statKey}`] ?? r["TPOT(ecl the ttft) / Mean"];
        const outTps = r["Output throughput"];
        return (tpot > 0 && typeof outTps === "number") ? { x: 1000.0 / tpot, y: outTps } : null;
      }
    }
  ];

  if (activeLatChoice) {
    specs.push({
      id: "pareto-latency",
      title: `Throughput vs. ${activeLatChoice.label} (${statKey})`,
      subtitle: "System capacity against request latency · dashed hull marks Pareto frontier",
      optText: "Lower & right is better",
      unit: "ms",
      xTitle: "Output Throughput (tokens/s)",
      yTitle: `${activeLatChoice.label} ${statKey} (ms)`,
      maximizeY: false,
      sloType: activeLatChoice.key === "TTFT" ? "ttft_y" : (activeLatChoice.key === "TPOT" ? "tpot_y" : null),
      hasLatencySwitcher: latencyChoices.length > 1,
      extract: (r) => {
        const lat = r[activeLatChoice.field] ?? r[activeLatChoice.fallback];
        const outTps = r["Output throughput"];
        return (typeof lat === "number" && typeof outTps === "number") ? { x: outTps, y: lat } : null;
      }
    });
  }

  const validSpecs = specs.filter((spec) => runs.some((r) => spec.extract(r) !== null));
  if (!validSpecs.length) return;

  navItems.push({ id: "sec-pareto", label: "Trade-off & Pareto" });

  const section = document.createElement("section");
  section.className = "dashboard-section";
  section.id = "sec-pareto";
  const head = document.createElement("div");
  head.className = "section-head";
  const heading = document.createElement("h2");
  heading.className = "section-title";
  heading.textContent = "Trade-off & Pareto Frontier";
  const desc = document.createElement("p");
  desc.className = "section-desc";
  desc.textContent = "Operating curves ordered by load with computed global Pareto frontier envelope";
  head.append(heading, desc);
  const grid = document.createElement("div");
  grid.className = validSpecs.length === 1 ? "chart-grid single-col" : "chart-grid";
  section.append(head, grid);
  dashboard.append(section);

  validSpecs.forEach((spec, idx) => {
    const panel = document.createElement("div");
    panel.className = "metric-panel";

    const header = document.createElement("div");
    header.className = "metric-header";
    const titleWrap = document.createElement("div");
    titleWrap.className = "metric-title-wrap";
    const titleEl = document.createElement("div");
    titleEl.className = "metric-title";
    titleEl.textContent = spec.title;
    const subEl = document.createElement("div");
    subEl.className = "metric-subtitle";
    subEl.textContent = spec.subtitle;
    titleWrap.append(titleEl, subEl);

    const right = document.createElement("div");
    right.className = "metric-head-right";
    if (spec.hasLatencySwitcher) {
      const switcher = document.createElement("div");
      switcher.className = "seg-group seg-group-light";
      switcher.setAttribute("role", "group");
      switcher.setAttribute("aria-label", "Pareto latency axis");
      latencyChoices.forEach((ch) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "seg-btn" + (ch.key === paretoLatencyKey ? " active" : "");
        b.textContent = ch.label;
        b.addEventListener("click", () => {
          paretoLatencyKey = ch.key;
          render();
        });
        switcher.append(b);
      });
      right.append(switcher);
    }
    const optTag = document.createElement("span");
    optTag.className = "opt-tag";
    optTag.textContent = spec.optText;
    const badge = document.createElement("span");
    badge.className = "unit-badge";
    badge.textContent = spec.unit;
    right.append(optTag, badge);
    header.append(titleWrap, right);

    const plot = document.createElement("div");
    plot.className = "metric-plot hero-plot";
    plot.id = `pareto-${idx}`;
    panel.append(header, plot);
    grid.append(panel);

    const allPts = [];
    const traces = [];

    labels.forEach((label) => {
      const pts = runs
        .filter((r) => r.label === label)
        .map((r) => {
          const xy = spec.extract(r);
          return xy ? { ...xy, label, load: r.load, conc: r.concurrency, qps: r.qps, tag: formatLoadTag(r.concurrency, r.qps) } : null;
        })
        .filter(Boolean)
        .sort((a, b) => a.load - b.load);
      if (!pts.length) return;
      allPts.push(...pts);

      const color = labelColor(label);
      const showPointText = labels.length <= 5;
      const pointLabels = pts.map((p, i) => (showPointText && p.tag && shouldAnnotatePoint(i, pts.length) ? p.tag : ""));

      traces.push({
        type: "scatter",
        mode: showPointText ? "lines+markers+text" : "lines+markers",
        name: label,
        x: pts.map((p) => p.x),
        y: pts.map((p) => p.y),
        text: pointLabels,
        textposition: spec.maximizeY ? "top center" : "bottom center",
        textfont: { family: "JetBrains Mono, ui-monospace, monospace", size: 10, color: c.muted },
        customdata: pts.map((p) => [p.tag || `load=${p.load}`, p.conc ?? "unlimited", p.qps ?? "inf"]),
        line: { color, width: 2.5 },
        marker: {
          color,
          symbol: labelSymbol(label),
          size: 8,
          line: { color: c.paper, width: 1.5 }
        },
        hovertemplate: `<b>${escapeHtml(label)}</b>  (%{customdata[0]})<br>${escapeHtml(spec.xTitle)}: <b>%{x:,.2f}</b><br>${escapeHtml(spec.yTitle)}: <b>%{y:,.2f}</b><extra></extra>`
      });
    });

    const hull = computeParetoHull(allPts, spec.maximizeY);
    if (hull.length >= 2) {
      traces.unshift({
        type: "scatter",
        mode: "lines+markers",
        name: "Pareto frontier",
        x: hull.map((p) => p.x),
        y: hull.map((p) => p.y),
        line: { color: c.frontier, width: 1.4, dash: "dash" },
        marker: {
          color: "rgba(0,0,0,0)",
          size: 13,
          line: { color: c.frontier, width: 1.5 }
        },
        hoverinfo: "skip"
      });
    }

    const layout = basePlotlyLayout(spec.xTitle, spec.yTitle, {
      height: 388,
      xGrid: true,
      yGrid: true,
      logY: !spec.maximizeY && logYLatency,
      showLegend: traces.length <= 12
    });

    if (spec.sloType === "tpot_x" && sloTpotMs > 0) {
      const minSpeed = 1000.0 / sloTpotMs;
      layout.shapes.push({
        type: "line", x0: minSpeed, x1: minSpeed, y0: 0, y1: 1, yref: "paper",
        line: { color: c.crimson, width: 1.5, dash: "dash" }
      });
      layout.annotations.push({
        x: minSpeed, y: 0.98, yref: "paper", xanchor: "left", xshift: 6,
        text: `SLO TPOT ≤ ${sloTpotMs}ms (${minSpeed.toFixed(1)} tok/s/u)`,
        showarrow: false,
        font: { family: "JetBrains Mono, ui-monospace, monospace", size: 10.5, color: c.crimson }
      });
    } else if (spec.sloType === "ttft_y" && sloTtftMs > 0) {
      layout.shapes.push({
        type: "line", x0: 0, x1: 1, xref: "paper", y0: sloTtftMs, y1: sloTtftMs,
        line: { color: c.crimson, width: 1.5, dash: "dash" }
      });
      layout.annotations.push({
        x: 0.99, xref: "paper", y: sloTtftMs, xanchor: "right", yanchor: "bottom", yshift: 4,
        text: `SLO TTFT ≤ ${sloTtftMs}ms`,
        showarrow: false,
        font: { family: "JetBrains Mono, ui-monospace, monospace", size: 10.5, color: c.crimson }
      });
    } else if (spec.sloType === "tpot_y" && sloTpotMs > 0) {
      layout.shapes.push({
        type: "line", x0: 0, x1: 1, xref: "paper", y0: sloTpotMs, y1: sloTpotMs,
        line: { color: c.crimson, width: 1.5, dash: "dash" }
      });
      layout.annotations.push({
        x: 0.99, xref: "paper", y: sloTpotMs, xanchor: "right", yanchor: "bottom", yshift: 4,
        text: `SLO TPOT ≤ ${sloTpotMs}ms`,
        showarrow: false,
        font: { family: "JetBrains Mono, ui-monospace, monospace", size: 10.5, color: c.crimson }
      });
    }

    safePlot(plot, traces, layout);
  });
}

function renderBaselineDeltaSection(labels, navItems) {
  const base = effectiveBaseline(labels);
  const candidates = labels.filter((l) => l !== base);
  if (!base || !candidates.length) return;

  const runs = aggregateRunsByLabelLoad((DATA.runs || []).filter((r) => labels.includes(r.label)));
  const baseByKey = new Map(runs.filter((r) => r.label === base).map((r) => [r.matchKey, r]));
  if (!baseByKey.size) return;

  const statKey = primaryStatKey();
  const c = themeColors();
  const ttftField = runs.some((r) => typeof r[`TTFT / ${statKey}`] === "number") ? `TTFT / ${statKey}` : "TTFT / Mean";
  const tpotField = runs.some((r) => typeof r[`TPOT(ecl the ttft) / ${statKey}`] === "number")
    ? `TPOT(ecl the ttft) / ${statKey}`
    : "TPOT(ecl the ttft) / Mean";

  const matchedKeys = [...new Set(runs.filter((r) => r.label !== base && baseByKey.has(r.matchKey)).map((r) => r.matchKey))]
    .sort((a, b) => (baseByKey.get(a)?.load ?? 0) - (baseByKey.get(b)?.load ?? 0));
  if (!matchedKeys.length) return;

  navItems.push({ id: "sec-delta", label: "Baseline Delta" });

  const section = document.createElement("section");
  section.className = "dashboard-section";
  section.id = "sec-delta";
  section.innerHTML = `<div class="section-head"><h2 class="section-title">Relative Comparison vs. ${escapeHtml(base)}</h2><p class="section-desc">Percentage gain or regression at matched operating loads (median across rounds; 0% = baseline parity)</p></div>`;
  const grid = document.createElement("div");
  grid.className = "chart-grid";
  section.append(grid);
  dashboard.append(section);

  const loadLabels = matchedKeys.map((mk) => {
    const sample = baseByKey.get(mk);
    const loadTag = formatLoadTag(sample?.concurrency, sample?.qps) || String(sample?.load ?? mk);
    return sample?.workload_group ? `${sample.workload_group} (${loadTag})` : loadTag;
  });

  const buildDeltaPanel = (panelId, title, subtitle, fieldKey, lowerBetter) => {
    const traces = candidates.map((cand) => {
      const xs = [];
      const ys = [];
      const texts = [];
      const custom = [];
      matchedKeys.forEach((mk, idx) => {
        const bRun = baseByKey.get(mk);
        const cRun = runs.find((r) => r.label === cand && r.matchKey === mk);
        if (!bRun || !cRun) return;
        const bv = bRun[fieldKey];
        const cv = cRun[fieldKey];
        if (typeof bv !== "number" || typeof cv !== "number" || bv === 0) return;
        const pct = ((cv - bv) / Math.abs(bv)) * 100;
        xs.push(loadLabels[idx]);
        ys.push(Number(pct.toFixed(2)));
        texts.push(`${pct >= 0 ? "+" : ""}${pct.toFixed(1)}%`);
        custom.push([fmtCompact(cv), fmtCompact(bv)]);
      });
      if (!xs.length) return null;
      return {
        type: "bar",
        name: cand,
        x: xs,
        y: ys,
        text: texts,
        textposition: "outside",
        textfont: { family: "JetBrains Mono, ui-monospace, monospace", size: 10.5, color: c.sec },
        customdata: custom,
        marker: {
          color: labelColor(cand),
          line: { width: 0 }
        },
        hovertemplate: `<b>${escapeHtml(cand)}</b> @ %{x}<br>Delta vs ${escapeHtml(base)}: <b>%{y:+.2f}%</b><br>Candidate: %{customdata[0]} · Base: %{customdata[1]}<extra></extra>`
      };
    }).filter(Boolean);

    if (!traces.length) return;

    const panel = document.createElement("div");
    panel.className = "metric-panel";
    panel.innerHTML =
      `<div class="metric-header">` +
        `<div class="metric-title-wrap"><div class="metric-title">${escapeHtml(title)}</div><div class="metric-subtitle">${escapeHtml(subtitle)}</div></div>` +
        `<div class="metric-head-right"><span class="opt-tag">${lowerBetter ? "Negative is faster" : "Positive is faster"}</span><span class="unit-badge">%</span></div>` +
      `</div>`;
    const plot = document.createElement("div");
    plot.className = "metric-plot";
    plot.id = panelId;
    panel.append(plot);
    grid.append(panel);

    const layout = basePlotlyLayout(xAxisTitle(), "Change vs. Baseline (%)", {
      height: 320,
      yZeroLine: true,
      showLegend: traces.length <= 10
    });
    layout.barmode = "group";
    layout.bargap = 0.28;
    layout.bargroupgap = 0.1;
    layout.xaxis.type = "category";
    layout.shapes.push({
      type: "line", x0: 0, x1: 1, xref: "paper", y0: 0, y1: 0,
      line: { color: c.line, width: 1.5 }
    });
    safePlot(plot, traces, layout);
  };

  buildDeltaPanel(
    "delta-output-tps",
    "Output Throughput Delta",
    "Higher positive percentage means greater serving throughput",
    "Output throughput",
    false
  );
  buildDeltaPanel(
    "delta-tpot",
    `TPOT Latency Delta (${statKey})`,
    "Negative percentage indicates faster per-token generation",
    tpotField,
    true
  );
  if (!grid.children.length) {
    buildDeltaPanel(
      "delta-ttft",
      `TTFT Latency Delta (${statKey})`,
      "Negative percentage indicates lower time-to-first-token",
      ttftField,
      true
    );
  }
  if (!grid.children.length) {
    section.remove();
    navItems.pop();
  }
}

function renderCacheHierarchyPanel(grid, labels) {
  const runs = aggregateRunsByLabelLoad((DATA.runs || []).filter((r) => labels.includes(r.label)));
  const hasTiers = runs.some((r) =>
    (r["Total cached tokens device"] || 0) > 0
    || (r["Total cached tokens host"] || 0) > 0
    || (r["Total cached tokens storage"] || 0) > 0
  );
  if (!hasTiers) return false;

  const c = themeColors();
  const ordered = [...runs].sort((a, b) => collator.compare(a.label, b.label) || (a.load - b.load));
  const xLabels = ordered.map((r) => {
    const tag = formatLoadTag(r.concurrency, r.qps);
    return tag ? `${r.label} (${tag})` : r.label;
  });
  const backends = ordered.map((r) => r.storage_backend || "—");

  const panel = document.createElement("div");
  panel.className = "metric-panel span-full";
  panel.innerHTML =
    `<div class="metric-header">` +
      `<div class="metric-title-wrap"><div class="metric-title">Cache Tier Composition (L1 Device / L2 Host / L3 Storage)</div><div class="metric-subtitle">Stacked cached prompt tokens across GPU HBM, CPU DRAM, and external L3 storage</div></div>` +
      `<div class="metric-head-right"><span class="unit-badge">tokens</span></div>` +
    `</div>`;
  const plot = document.createElement("div");
  plot.className = "metric-plot";
  plot.id = "plot-cache-tiers";
  panel.append(plot);
  grid.append(panel);

  const tierColors = isDarkMode()
    ? { device: "#38bdf8", host: "#2dd4bf", storage: "#fbbf24" }
    : { device: "#0369a1", host: "#0f766e", storage: "#b45309" };

  const traces = [
    {
      type: "bar",
      name: "L1 Device (GPU)",
      x: xLabels,
      y: ordered.map((r) => r["Total cached tokens device"] || 0),
      marker: { color: tierColors.device },
      hovertemplate: "<b>%{x}</b><br>L1 Device: <b>%{y:,.0f}</b> tokens<extra></extra>"
    },
    {
      type: "bar",
      name: "L2 Host (CPU)",
      x: xLabels,
      y: ordered.map((r) => r["Total cached tokens host"] || 0),
      marker: { color: tierColors.host },
      hovertemplate: "<b>%{x}</b><br>L2 Host: <b>%{y:,.0f}</b> tokens<extra></extra>"
    },
    {
      type: "bar",
      name: "L3 Storage",
      x: xLabels,
      y: ordered.map((r) => r["Total cached tokens storage"] || 0),
      customdata: backends,
      marker: { color: tierColors.storage },
      hovertemplate: "<b>%{x}</b><br>L3 Storage: <b>%{y:,.0f}</b> tokens<br>Backend: %{customdata}<extra></extra>"
    }
  ];

  const layout = basePlotlyLayout("Run / Operating Load", "Cached Tokens", {
    height: 320,
    hovermode: "x unified",
    showLegend: true
  });
  layout.barmode = "stack";
  layout.bargap = 0.34;
  layout.xaxis.type = "category";
  safePlot(plot, traces, layout);
  return true;
}

function renderHistogramPanel(grid, metricGroup, labels, panelId) {
  const c = themeColors();
  const panel = document.createElement("div");
  panel.className = "metric-panel span-full";
  const header = document.createElement("div");
  header.className = "metric-header";
  const titleWrap = document.createElement("div");
  titleWrap.className = "metric-title-wrap";
  const titleEl = document.createElement("div");
  titleEl.className = "metric-title";
  titleEl.textContent = displayMetricName(metricGroup.name);
  const subEl = document.createElement("div");
  subEl.className = "metric-subtitle";
  subEl.textContent = "Aggregated draft verification counts by accepted token count";
  titleWrap.append(titleEl, subEl);
  const right = document.createElement("div");
  right.className = "metric-head-right";
  const badge = document.createElement("span");
  badge.className = "unit-badge";
  badge.textContent = "count";
  right.append(badge);
  header.append(titleWrap, right);

  const plot = document.createElement("div");
  plot.className = "metric-plot";
  plot.id = panelId;
  panel.append(header, plot);
  grid.append(panel);

  const binLabels = metricGroup.bins.map((b) => `Accept ${b.bin}`);
  const traces = labels.map((label) => {
    const counts = metricGroup.bins.map((b) => {
      const pts = b.metric.series[label] || [];
      return pts.reduce((acc, p) => acc + p.y, 0);
    });
    const total = counts.reduce((a, b) => a + b, 0);
    if (!total) return null;
    const pcts = counts.map((v) => ((v / total) * 100).toFixed(1));
    return {
      type: "bar",
      name: label,
      x: binLabels,
      y: counts,
      customdata: pcts,
      marker: { color: labelColor(label) },
      hovertemplate: `<b>${escapeHtml(label)}</b> · %{x}<br>Count: <b>%{y:,.0f}</b> (%{customdata}%)<extra></extra>`
    };
  }).filter(Boolean);

  const layout = basePlotlyLayout("Accepted Draft Tokens", "Verify Count", {
    height: 310,
    hovermode: "x unified",
    showLegend: traces.length <= 10
  });
  layout.barmode = "group";
  layout.bargap = 0.24;
  layout.xaxis.type = "category";
  safePlot(plot, traces, layout);
}

function shouldUseRankedBar(metricGroup, labels, filteredVariants) {
  if (chartStyle === "bar") return true;
  if (chartStyle === "line") return false;
  if (labels.length < 2 || filteredVariants.length > 1) return false;
  const variant = filteredVariants[0];
  return labels.every((label) => (variant.metric.series[label] || []).length <= 1);
}

function renderFinishReasonPanel(grid, category, labels) {
  const pctMetrics = category.metrics.filter((m) => m.name.endsWith(" / Percentage"));
  if (!pctMetrics.length) return false;

  const runs = aggregateRunsByLabelLoad((DATA.runs || []).filter((r) => labels.includes(r.label)));
  const ordered = [...runs].sort((a, b) => collator.compare(a.label, b.label) || (a.load - b.load));
  if (!ordered.length) return false;

  const xLabels = ordered.map((r) => {
    const tag = formatLoadTag(r.concurrency, r.qps);
    return tag ? `${r.label} (${tag})` : r.label;
  });

  const c = themeColors();
  const reasonColor = (reason) => {
    const r = reason.toLowerCase();
    if (r === "stop") return c.emerald;
    if (r === "length") return c.amber;
    if (r === "abort" || r === "error") return c.crimson;
    if (r === "tool_calls") return c.brand;
    return c.muted;
  };

  const traces = pctMetrics.map((m) => {
    const reason = m.name.replace(/ \/ Percentage$/, "");
    const ys = ordered.map((r) => (typeof r[m.name] === "number" ? r[m.name] : 0));
    if (!ys.some((v) => v > 0)) return null;
    return {
      type: "bar",
      name: reason,
      x: xLabels,
      y: ys,
      marker: { color: reasonColor(reason) },
      hovertemplate: `<b>%{x}</b><br>${escapeHtml(reason)}: <b>%{y:.2f}%</b><extra></extra>`
    };
  }).filter(Boolean);

  if (!traces.length) return false;

  const panel = document.createElement("div");
  panel.className = "metric-panel span-full";
  panel.innerHTML =
    `<div class="metric-header">` +
      `<div class="metric-title-wrap"><div class="metric-title">Finish Reason Mix</div><div class="metric-subtitle">Share of completed requests by termination reason across runs</div></div>` +
      `<div class="metric-head-right"><span class="unit-badge">%</span></div>` +
    `</div>`;
  const plot = document.createElement("div");
  plot.className = "metric-plot";
  plot.id = "plot-finish-reason-mix";
  panel.append(plot);
  grid.append(panel);

  const layout = basePlotlyLayout("Run / Operating Load", "Share (%)", {
    height: 290,
    hovermode: "x unified",
    showLegend: true
  });
  layout.barmode = "stack";
  layout.bargap = 0.34;
  layout.xaxis.type = "category";
  layout.yaxis.range = [0, 105];
  safePlot(plot, traces, layout);
  return true;
}

function renderMetricCategory(category, labels, categoryIndex, navItems) {
  const isCacheSection = category.name === "Cache";
  const isLatencySection = category.name === "Latency";
  const isFinishSection = category.name === "Finish Reason";

  let visibleMetrics = category.metrics.filter((metricGroup) => {
    const hasPoints = labels.some((label) => metricGroup.variants.some((variant) =>
      (!variant.stat || activeStats.has("ALL") || activeStats.has(variant.stat))
      && (variant.metric.series[label] || []).length
    ));
    if (!hasPoints) return false;
    if (ZERO_SKIP_METRICS.has(metricGroup.name)) {
      const anyNonZero = labels.some((label) => metricGroup.variants.some((variant) =>
        (variant.metric.series[label] || []).some((p) => p.y !== 0)
      ));
      if (!anyNonZero) return false;
    }
    return true;
  });
  if (!visibleMetrics.length) return;

  const sectionId = `sec-${category.name.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`;
  navItems.push({ id: sectionId, label: category.name });

  const section = document.createElement("section");
  section.className = "dashboard-section";
  section.id = sectionId;
  const descMap = {
    Overview: "Throughput scaling and serving capacity across operating loads",
    Latency: activeStats.has("Mean") && activeStats.has("P99") && activeStats.size === 2
      ? "Solid Mean trajectory with shaded P99 tail-latency envelope"
      : "Request latency distribution across selected percentiles",
    Cache: "Prefix-cache hit efficiency and L1/L2/L3 tier composition",
    Spec: "Speculative decoding acceptance rate, length, and draft distribution",
    "Token Usage": "Per-request prompt, completion, and reasoning token distributions",
    "Finish Reason": "Completion termination mix across benchmark requests"
  };
  section.innerHTML = `<div class="section-head"><h2 class="section-title">${escapeHtml(category.name)}</h2>${descMap[category.name] ? `<p class="section-desc">${escapeHtml(descMap[category.name])}</p>` : ""}</div>`;
  const grid = document.createElement("div");
  grid.className = "chart-grid";
  section.append(grid);
  dashboard.append(section);

  if (isFinishSection && renderFinishReasonPanel(grid, category, labels)) {
    return;
  }

  let renderedCacheTiers = false;
  if (isCacheSection) {
    renderedCacheTiers = renderCacheHierarchyPanel(grid, labels);
    if (renderedCacheTiers) {
      const suppressed = new Set([
        "Total cached tokens device",
        "Total cached tokens host",
        "Total cached tokens storage",
        "Total cached tokens device / Ratio",
        "Total cached tokens host / Ratio",
        "Total cached tokens storage / Ratio"
      ]);
      visibleMetrics = visibleMetrics.filter((m) => !suppressed.has(m.name));
    }
  }

  const secondarySet = new Set(SECONDARY_METRICS_BY_SECTION[category.name] || []);
  if (category.name === "Overview" && visibleMetrics.some((m) => m.name === "Request goodput")) {
    secondarySet.add("Input throughput");
  }
  const primaryMetrics = visibleMetrics.filter((m) => !secondarySet.has(m.name));
  const secondaryMetrics = visibleMetrics.filter((m) => secondarySet.has(m.name));
  const leadMetrics = primaryMetrics.length || renderedCacheTiers ? primaryMetrics : visibleMetrics;
  const extraMetrics = primaryMetrics.length || renderedCacheTiers ? secondaryMetrics : [];

  const base = effectiveBaseline(labels);
  const c = themeColors();

  const renderMetricInto = (targetGrid, metricGroup, metricIndex, suffix = "") => {
    const plotId = `plot-${categoryIndex}-${metricIndex}${suffix}`;
    if (metricGroup.isHistogram) {
      renderHistogramPanel(targetGrid, metricGroup, labels, plotId);
      return;
    }

    const filteredVariants = metricGroup.variants.filter(
      (v) => !v.stat || activeStats.has("ALL") || activeStats.has(v.stat)
    );
    const useBar = shouldUseRankedBar(metricGroup, labels, filteredVariants);
    const lowerBetter = isLowerBetter(metricGroup.name);

    const panel = document.createElement("div");
    panel.className = "metric-panel";
    const header = document.createElement("div");
    header.className = "metric-header";
    const titleWrap = document.createElement("div");
    titleWrap.className = "metric-title-wrap";
    const title = document.createElement("div");
    title.className = "metric-title";
    title.textContent = displayMetricName(metricGroup.name);
    titleWrap.append(title);
    header.append(titleWrap);

    const right = document.createElement("div");
    right.className = "metric-head-right";
    if (metricGroup.unit) {
      const badge = document.createElement("span");
      badge.className = "unit-badge";
      badge.textContent = metricGroup.unit;
      right.append(badge);
    }
    header.append(right);

    const plot = document.createElement("div");
    plot.className = "metric-plot";
    plot.id = plotId;
    panel.append(header, plot);
    targetGrid.append(panel);

    if (useBar) {
      const variant = filteredVariants[0];
      const items = labels.map((label) => {
        const pts = variant.metric.series[label] || [];
        if (!pts.length) return null;
        const val = pts.reduce((a, p) => a + p.y, 0) / pts.length;
        return { label, val };
      }).filter(Boolean);

      items.sort((a, b) => lowerBetter ? (b.val - a.val) : (a.val - b.val));
      const baseItem = base ? items.find((i) => i.label === base) : null;
      const barTexts = items.map((item) => {
        const core = `${fmtCompact(item.val)}${metricGroup.unit ? ` ${metricGroup.unit}` : ""}`;
        if (!baseItem || item.label === base || baseItem.val === 0) return core;
        const pct = ((item.val - baseItem.val) / Math.abs(baseItem.val)) * 100;
        return `${core} (${pct >= 0 ? "+" : ""}${pct.toFixed(1)}%)`;
      });

      const trace = {
        type: "bar",
        orientation: "h",
        y: items.map((i) => i.label),
        x: items.map((i) => i.val),
        text: barTexts,
        textposition: "outside",
        cliponaxis: false,
        textfont: { family: "JetBrains Mono, ui-monospace, monospace", size: 11, color: c.sec },
        marker: { color: items.map((i) => labelColor(i.label)) },
        hovertemplate: `<b>%{y}</b><br>${escapeHtml(displayMetricName(metricGroup.name))}: <b>%{x:,.2f}</b> ${escapeHtml(metricGroup.unit || "")}<extra></extra>`
      };

      const layout = basePlotlyLayout(metricGroup.unit || "Value", "", {
        height: Math.max(240, Math.min(420, items.length * 46 + 100)),
        showLegend: false,
        xGrid: true,
        yGrid: false,
        marginLeft: 130,
        marginRight: 95
      });
      layout.bargap = 0.34;
      safePlot(plot, [trace], layout);
      return;
    }

    const meanVar = filteredVariants.find((v) => v.stat === "Mean");
    const p99Var = filteredVariants.find((v) => v.stat === "P99");
    const useTailRibbon = isLatencySection && meanVar && p99Var && filteredVariants.length === 2;

    const traces = [];
    if (useTailRibbon) {
      labels.forEach((label) => {
        const meanPts = [...(meanVar.metric.series[label] || [])].sort((a, b) => pointX(a) - pointX(b));
        const p99Pts = [...(p99Var.metric.series[label] || [])].sort((a, b) => pointX(a) - pointX(b));
        if (!meanPts.length && !p99Pts.length) return;
        const color = labelColor(label);
        if (meanPts.length) {
          traces.push({
            type: "scatter",
            mode: "lines+markers",
            name: `${label} (Mean)`,
            legendgroup: label,
            x: meanPts.map((p) => pointX(p)),
            y: meanPts.map((p) => p.y),
            line: { color, width: 2.5 },
            marker: { color, symbol: labelSymbol(label), size: 7, line: { color: c.paper, width: 1.4 } },
            hovertemplate: `<b>${escapeHtml(label)} Mean</b>: %{y:,.2f} ${escapeHtml(metricGroup.unit || "")}<extra></extra>`
          });
        }
        if (p99Pts.length) {
          traces.push({
            type: "scatter",
            mode: "lines+markers",
            name: `${label} (P99)`,
            legendgroup: label,
            x: p99Pts.map((p) => pointX(p)),
            y: p99Pts.map((p) => p.y),
            fill: meanPts.length ? "tonexty" : "none",
            fillcolor: hexToRgba(color, isDarkMode() ? 0.12 : 0.08),
            line: { color, width: 1.5, dash: "dash" },
            marker: { color, symbol: labelSymbol(label), size: 4.5, opacity: 0.8 },
            hovertemplate: `<b>${escapeHtml(label)} P99</b>: %{y:,.2f} ${escapeHtml(metricGroup.unit || "")}<extra></extra>`
          });
        }
      });
    } else {
      labels.forEach((label) => {
        filteredVariants.forEach((variant) => {
          const rawPoints = variant.metric.series[label] || [];
          if (!rawPoints.length) return;
          const sorted = [...rawPoints].sort((a, b) => pointX(a) - pointX(b));
          const color = labelColor(label);
          const traceName = variant.stat && filteredVariants.length > 1 ? `${label} (${variant.stat})` : label;
          traces.push({
            type: "scatter",
            mode: "lines+markers",
            name: traceName,
            x: sorted.map((p) => pointX(p)),
            y: sorted.map((p) => p.y),
            fill: labels.length <= 2 && filteredVariants.length === 1 && !logYLatency ? "tozeroy" : "none",
            fillcolor: hexToRgba(color, isDarkMode() ? 0.08 : 0.05),
            line: { color, width: variant.stat && variant.stat !== "Mean" ? 1.8 : 2.4, dash: STAT_DASH[variant.stat] || "solid" },
            marker: { color, symbol: labelSymbol(label), size: 6.5, line: { color: c.paper, width: 1.3 } },
            hovertemplate: `<b>${escapeHtml(traceName)}</b>: %{y:,.2f} ${escapeHtml(metricGroup.unit || "")}<extra></extra>`
          });
        });
      });
    }

    const layout = basePlotlyLayout(xAxisTitle(), metricGroup.unit || "Value", {
      height: 320,
      hovermode: "x unified",
      logY: isLatencySection && logYLatency,
      showLegend: traces.length <= 12
    });

    if (metricGroup.name === "TTFT" && sloTtftMs > 0) {
      layout.shapes.push({
        type: "line", x0: 0, x1: 1, xref: "paper", y0: sloTtftMs, y1: sloTtftMs,
        line: { color: c.crimson, width: 1.5, dash: "dash" }
      });
      layout.annotations.push({
        x: 0.99, xref: "paper", y: sloTtftMs, xanchor: "right", yanchor: "bottom", yshift: 4,
        text: `SLO ≤ ${sloTtftMs}ms`,
        showarrow: false,
        font: { family: "JetBrains Mono, ui-monospace, monospace", size: 10.5, color: c.crimson }
      });
    } else if (metricGroup.name === "TPOT(ecl the ttft)" && sloTpotMs > 0) {
      layout.shapes.push({
        type: "line", x0: 0, x1: 1, xref: "paper", y0: sloTpotMs, y1: sloTpotMs,
        line: { color: c.crimson, width: 1.5, dash: "dash" }
      });
      layout.annotations.push({
        x: 0.99, xref: "paper", y: sloTpotMs, xanchor: "right", yanchor: "bottom", yshift: 4,
        text: `SLO ≤ ${sloTpotMs}ms`,
        showarrow: false,
        font: { family: "JetBrains Mono, ui-monospace, monospace", size: 10.5, color: c.crimson }
      });
    }

    safePlot(plot, traces, layout);
  };

  leadMetrics.forEach((metricGroup, metricIndex) => renderMetricInto(grid, metricGroup, metricIndex));

  if (extraMetrics.length) {
    const details = document.createElement("details");
    details.className = "more-metrics";
    const summary = document.createElement("summary");
    const namesPreview = extraMetrics.map((m) => displayMetricName(m.name)).join(", ");
    summary.innerHTML = `<span>Show ${extraMetrics.length} supplementary ${category.name.toLowerCase()} chart${extraMetrics.length === 1 ? "" : "s"} (${escapeHtml(namesPreview)})</span>`
      + `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>`;
    const body = document.createElement("div");
    body.className = "more-metrics-body";
    const subGrid = document.createElement("div");
    subGrid.className = "chart-grid";
    body.append(subGrid);
    details.append(summary, body);
    details.addEventListener("toggle", () => {
      if (details.open && !details.dataset.rendered) {
        details.dataset.rendered = "1";
        extraMetrics.forEach((m, idx) => renderMetricInto(subGrid, m, idx, "-extra"));
      }
    });
    section.append(details);
  }
}

function wireSortableTable(table, statusEl) {
  const tbody = table.tBodies[0];
  if (!tbody) return;

  function reorder(rows) {
    for (const row of rows) {
      if (typeof tbody.moveBefore === "function") tbody.moveBefore(row, null);
      else tbody.append(row);
    }
  }

  function sortBy(button) {
    const th = button.closest("th");
    if (!th) return;
    const direction = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
    for (const header of table.tHead.rows[0].cells) header.removeAttribute("aria-sort");
    th.setAttribute("aria-sort", direction);

    const index = th.cellIndex;
    const type = th.dataset.type || "text";
    const factor = direction === "ascending" ? 1 : -1;
    const keyed = [...tbody.rows].map((row) => {
      const cell = row.cells[index];
      const raw = cell.dataset.value ?? cell.textContent.trim();
      const num = type === "number" ? Number(raw) : NaN;
      return { row, raw, num };
    });

    keyed.sort((a, b) => {
      if (type === "number") {
        const aMissing = !Number.isFinite(a.num);
        const bMissing = !Number.isFinite(b.num);
        if (aMissing && bMissing) return 0;
        if (aMissing) return 1;
        if (bMissing) return -1;
        return factor * (a.num - b.num);
      }
      return factor * collator.compare(a.raw, b.raw);
    });

    const orderedRows = keyed.map((k) => k.row);
    const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!reduceMotion && orderedRows.length <= 60 && typeof table.startViewTransition === "function") {
      table.startViewTransition(() => reorder(orderedRows));
    } else {
      reorder(orderedRows);
    }
    if (statusEl) {
      statusEl.textContent = `Sorted by ${button.textContent.trim()}, ${direction}, ${orderedRows.length} rows`;
    }
  }

  table.addEventListener("command", (event) => {
    if (event.command === "--sort" && event.source) sortBy(event.source);
  });

  if (!("commandForElement" in HTMLButtonElement.prototype)) {
    for (const button of table.tHead.querySelectorAll('button[command="--sort"]')) {
      button.addEventListener("click", () => sortBy(button));
    }
  }
}

function exportLedgerCsv(runs) {
  const cols = [
    ["label", (r) => r.label],
    ["concurrency", (r) => r.concurrency ?? "unlimited"],
    ["qps", (r) => r.qps ?? "inf"],
    ["output_throughput_tps", (r) => r["Output throughput"] ?? ""],
    ["total_throughput_tps", (r) => r["Total token throughput"] ?? ""],
    ["request_throughput_rps", (r) => r["Request Throughput"] ?? r["Mean finished requests per second"] ?? ""],
    ["ttft_mean_ms", (r) => r["TTFT / Mean"] ?? ""],
    ["ttft_p99_ms", (r) => r["TTFT / P99"] ?? ""],
    ["tpot_mean_ms", (r) => r["TPOT(ecl the ttft) / Mean"] ?? ""],
    ["tpot_p99_ms", (r) => r["TPOT(ecl the ttft) / P99"] ?? ""],
    ["latency_mean_ms", (r) => r["Latency / Mean"] ?? ""],
    ["latency_p99_ms", (r) => r["Latency / P99"] ?? ""],
    ["global_cache_ratio_pct", (r) => r["Global cache ratio"] ?? ""],
    ["cached_device_tokens", (r) => r["Total cached tokens device"] ?? ""],
    ["cached_host_tokens", (r) => r["Total cached tokens host"] ?? ""],
    ["cached_storage_tokens", (r) => r["Total cached tokens storage"] ?? ""],
    ["storage_backend", (r) => r.storage_backend ?? ""]
  ];
  const esc = (v) => {
    const s = String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const csv = [
    cols.map((c) => c[0]).join(","),
    ...runs.map((r) => cols.map((c) => esc(c[1](r))).join(","))
  ].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "ai-infra-bench-runs.csv";
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function renderSummaryTable(labels, navItems) {
  const runs = (DATA.runs || []).filter((r) => labels.includes(r.label));
  if (!runs.length) return;

  navItems.push({ id: "sec-ledger", label: "Run Ledger" });

  const base = effectiveBaseline(labels);
  const aggBase = base
    ? new Map(aggregateRunsByLabelLoad(runs.filter((r) => r.label === base)).map((r) => [r.matchKey, r]))
    : new Map();
  const maxOutTps = Math.max(...runs.map((r) => (typeof r["Output throughput"] === "number" ? r["Output throughput"] : 0)), 1);
  const hasCache = runs.some((r) => typeof r["Global cache ratio"] === "number" || typeof r["Total cached tokens storage"] === "number");
  const hasGoodput = runs.some((r) => typeof r["Request goodput"] === "number");

  const section = document.createElement("section");
  section.className = "dashboard-section";
  section.id = "sec-ledger";

  const plane = document.createElement("div");
  plane.className = "ledger-plane";

  const head = document.createElement("div");
  head.className = "ledger-head";
  head.innerHTML = `<div class="metric-title-wrap"><div class="metric-title">Run Summary Table</div><div class="metric-subtitle">Click any column header to sort · ${runs.length} recorded run${runs.length === 1 ? "" : "s"}</div></div>`;
  const csvBtn = document.createElement("button");
  csvBtn.type = "button";
  csvBtn.className = "btn";
  csvBtn.textContent = "Export CSV";
  csvBtn.addEventListener("click", () => exportLedgerCsv(runs));
  head.append(csvBtn);

  const statusEl = document.createElement("div");
  statusEl.id = "run-ledger-status";
  statusEl.setAttribute("role", "status");
  statusEl.className = "sr-only";

  const wrap = document.createElement("div");
  wrap.className = "table-wrap";
  wrap.tabIndex = 0;
  wrap.setAttribute("role", "region");
  wrap.setAttribute("aria-labelledby", "run-ledger-caption");

  const sortChevron = `<svg class="sort-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m18 15-6-6-6 6"/></svg>`;
  const sortHeader = (labelText, type) =>
    `<th scope="col" data-type="${type}"><button type="button" class="sort-btn" commandfor="run-ledger-table" command="--sort" aria-description="Sortable"><span>${escapeHtml(labelText)}</span>${sortChevron}</button></th>`;

  const rowsHtml = runs.map((r) => {
    const bRun = base && r.label !== base ? aggBase.get(runMatchKey(r)) : null;
    const outTps = r["Output throughput"];
    const totTps = r["Total token throughput"];
    const reqS = r["Request Throughput"] ?? r["Mean finished requests per second"];
    const goodput = r["Request goodput"];
    const ttftM = r["TTFT / Mean"];
    const ttft99 = r["TTFT / P99"];
    const tpotM = r["TPOT(ecl the ttft) / Mean"];
    const tpot99 = r["TPOT(ecl the ttft) / P99"];
    const latM = r["Latency / Mean"];
    const lat99 = r["Latency / P99"];
    const cachePct = r["Global cache ratio"];
    const pctFill = typeof outTps === "number" ? Math.max(2, Math.min(100, (outTps / maxOutTps) * 100)) : 0;
    const outDelta = bRun ? deltaBadgeHtml(outTps, bRun["Output throughput"], false) : "";
    const tpotDelta = bRun ? deltaBadgeHtml(tpotM, bRun["TPOT(ecl the ttft) / Mean"], true) : "";

    const cacheDetail = [
      r["Total cached tokens device"] != null ? `L1:${Math.round(r["Total cached tokens device"])}` : "",
      r["Total cached tokens host"] != null ? `L2:${Math.round(r["Total cached tokens host"])}` : "",
      r["Total cached tokens storage"] != null ? `L3:${Math.round(r["Total cached tokens storage"])}` : "",
      r.storage_backend ? `(${r.storage_backend})` : ""
    ].filter(Boolean).join(" ");

    return `<tr>
      <th scope="row" data-value="${escapeHtml(r.label)}"><span style="display:inline-block;width:8px;height:8px;border-radius:9999px;background:${labelColor(r.label)};margin-right:7px;"></span>${escapeHtml(r.label)}${r.label === base ? '<span class="chip-base-tag" style="margin-left:6px;">BASE</span>' : ""}</th>
      <td class="cell-num" data-value="${r.concurrency ?? ""}">${r.concurrency ?? "unlimited"}</td>
      <td class="cell-num" data-value="${r.qps ?? ""}">${r.qps ?? "inf"}</td>
      <td class="cell-num" data-value="${typeof outTps === "number" ? outTps : ""}">
        <div class="tps-cell">
          <div class="tps-cell-top"><span>${fmtNum(outTps)}</span>${outDelta}</div>
          <div class="tps-bar-track"><div class="tps-bar-fill" style="width:${pctFill}%;background:${labelColor(r.label)};"></div></div>
        </div>
      </td>
      <td class="cell-num" data-value="${typeof totTps === "number" ? totTps : ""}">${fmtNum(totTps)}</td>
      <td class="cell-num" data-value="${typeof reqS === "number" ? reqS : ""}">${fmtNum(reqS)}</td>
      ${hasGoodput ? `<td class="cell-num" data-value="${typeof goodput === "number" ? goodput : ""}">${typeof goodput === "number" ? fmtNum(goodput) : "未配置"}</td>` : ""}
      <td class="cell-num" data-value="${typeof ttftM === "number" ? ttftM : ""}">${fmtNum(ttftM)}<span class="cell-sub">/ ${fmtNum(ttft99)}</span></td>
      <td class="cell-num" data-value="${typeof tpotM === "number" ? tpotM : ""}">${fmtNum(tpotM)}<span class="cell-sub">/ ${fmtNum(tpot99)}</span> ${tpotDelta}</td>
      <td class="cell-num" data-value="${typeof latM === "number" ? latM : ""}">${fmtNum(latM)}<span class="cell-sub">/ ${fmtNum(lat99)}</span></td>
      ${hasCache ? `<td class="cell-num" data-value="${typeof cachePct === "number" ? cachePct : ""}" title="${escapeHtml(cacheDetail)}">${typeof cachePct === "number" ? `${cachePct.toFixed(1)}%` : "—"}${cacheDetail ? `<span class="cell-sub">${escapeHtml(cacheDetail)}</span>` : ""}</td>` : ""}
    </tr>`;
  }).join("");

  wrap.innerHTML = `<table id="run-ledger-table">
    <caption id="run-ledger-caption" class="sr-only">Benchmark run summary comparison ledger</caption>
    <thead><tr>
      ${sortHeader("Label", "text")}
      ${sortHeader("Conc", "number")}
      ${sortHeader("QPS", "number")}
      ${sortHeader("Output tok/s", "number")}
      ${sortHeader("Total tok/s", "number")}
      ${sortHeader("Req/s", "number")}
      ${hasGoodput ? sortHeader("Goodput (req/s)", "number") : ""}
      ${sortHeader("TTFT Mean / P99 (ms)", "number")}
      ${sortHeader("TPOT Mean / P99 (ms)", "number")}
      ${sortHeader("E2E Mean / P99 (ms)", "number")}
      ${hasCache ? sortHeader("Cache Hit", "number") : ""}
    </tr></thead>
    <tbody>${rowsHtml}</tbody>
  </table>`;

  plane.append(head, wrap, statusEl);
  section.append(plane);
  dashboard.append(section);
  wireSortableTable(wrap.querySelector("#run-ledger-table"), statusEl);
}

function renderSectionNav(navItems) {
  sectionNav.replaceChildren();
  if (navItems.length < 2) return;
  navItems.forEach((item) => {
    const a = document.createElement("a");
    a.className = "nav-pill";
    a.href = `#${item.id}`;
    a.textContent = item.label;
    sectionNav.append(a);
  });
}

function render() {
  const labels = selectedLabels();
  if (typeof Plotly !== "undefined") {
    dashboard.querySelectorAll(".metric-plot").forEach((plot) => Plotly.purge(plot));
  }
  dashboard.replaceChildren();
  const navItems = [];
  renderKpis(labels);
  renderParetoSection(labels, navItems);
  renderBaselineDeltaSection(labels, navItems);
  dashboardCategories().forEach((category, idx) => renderMetricCategory(category, labels, idx, navItems));
  renderSummaryTable(labels, navItems);
  renderSectionNav(navItems);

  if (!dashboard.children.length) {
    const empty = document.createElement("div");
    empty.className = "empty-plane";
    empty.textContent = labels.length
      ? "No numeric metrics available for the current selection."
      : "Select one or more run labels above to compare performance curves and telemetry.";
    dashboard.append(empty);
  }
  postEmbedHeight();
}

function randomizeLabels() {
  const pool = [...DATA.labels];
  for (let i = pool.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [pool[i], pool[j]] = [pool[j], pool[i]];
  }
  DATA.selected_labels = pool.slice(0, Math.min(2, pool.length));
  syncControls();
  render();
}

function exportSelectedHtml() {
  const selected = selectedLabels();
  const { embed: _embed, frame_id: _frameId, ...baseData } = DATA;
  const exportedData = {
    ...baseData,
    labels: selected,
    selected_labels: selected,
    runs: (DATA.runs || []).filter((r) => selected.includes(r.label)),
    categories: DATA.categories.map((category) => ({
      ...category,
      metrics: category.metrics.map((metric) => ({
        ...metric,
        series: Object.fromEntries(selected.map((label) => [label, metric.series[label] || []]))
      }))
    }))
  };
  const serialized = JSON.stringify(exportedData).replace(/</g, "\\u003c").replace(/>/g, "\\u003e").replace(/&/g, "\\u0026");
  const clone = document.documentElement.cloneNode(true);
  clone.classList.remove("aib-embed");
  ["#dashboard", "#kpi-strip", "#label-chips", "#label-select", "#baseline-select", "#section-nav"].forEach((sel) => {
    const node = clone.querySelector(sel);
    if (node) node.replaceChildren();
  });
  let source = clone.outerHTML;
  source = source.replace(
    'src="/assets/plotly.min.js"',
    'src="https://cdn.plot.ly/plotly-2.35.2.min.js"'
  );
  const marker = /(<script id="metrics-data" type="application\/json">)[\s\S]*?(<\/script>)/;
  const exported = source.replace(marker, (_m, prefix, suffix) => prefix + serialized + suffix);
  const blob = new Blob(["<!doctype html>\n" + exported], { type: "text/html;charset=utf-8" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "ai-infra-bench-selected.html";
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function toggleTheme() {
  const systemDark = Boolean(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
  const target = isDarkMode() ? "light" : "dark";
  const targetMatchesSystem = (target === "dark") === systemDark;
  try {
    if (targetMatchesSystem) localStorage.removeItem("aib-color-scheme");
    else localStorage.setItem("aib-color-scheme", target);
  } catch (_e) {}
  if (colorSchemeMeta) {
    colorSchemeMeta.content = targetMatchesSystem ? "light dark" : target;
  }
  syncControls();
  render();
}

// Initialize hidden select & search filter
DATA.labels.forEach((label) => {
  const opt = document.createElement("option");
  opt.value = label;
  opt.textContent = label;
  labelSelect.append(opt);
});
if (DATA.labels.length > 6) {
  chipSearch.hidden = false;
  chipSearch.addEventListener("input", () => {
    chipQuery = chipSearch.value.trim().toLowerCase();
    syncControls();
  });
}

document.querySelectorAll("#xaxis-tabs .seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#xaxis-tabs .seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    xAxisMode = btn.dataset.xmode;
    render();
  });
});

document.querySelectorAll("#stat-tabs .seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#stat-tabs .seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeStats = new Set(btn.dataset.stat.split(","));
    render();
  });
});

document.querySelectorAll("#chart-style-tabs .seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#chart-style-tabs .seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    chartStyle = btn.dataset.style;
    render();
  });
});

baselineSelect.addEventListener("change", () => {
  baselineLabel = baselineSelect.value;
  syncControls();
  render();
});

const parsePositiveInput = (inputEl) => {
  const n = Number(inputEl.value);
  return Number.isFinite(n) && n > 0 ? n : null;
};

sloTtftInput.addEventListener("input", () => {
  sloTtftMs = parsePositiveInput(sloTtftInput);
  render();
});

sloTpotInput.addEventListener("input", () => {
  sloTpotMs = parsePositiveInput(sloTpotInput);
  render();
});

logYBtn.addEventListener("click", () => {
  logYLatency = !logYLatency;
  logYBtn.setAttribute("aria-pressed", String(logYLatency));
  render();
});

document.getElementById("select-all").addEventListener("click", () => {
  DATA.selected_labels = [...DATA.labels];
  syncControls();
  render();
});

document.getElementById("clear-all").addEventListener("click", () => {
  DATA.selected_labels = [];
  syncControls();
  render();
});

document.getElementById("randomize").addEventListener("click", randomizeLabels);
document.getElementById("export").addEventListener("click", exportSelectedHtml);
document.getElementById("theme-toggle").addEventListener("click", toggleTheme);

if (window.matchMedia) {
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    syncControls();
    render();
  });
}

window.addEventListener("storage", (event) => {
  if (event.key === "aib-color-scheme" && colorSchemeMeta) {
    colorSchemeMeta.content = (event.newValue === "light" || event.newValue === "dark") ? event.newValue : "light dark";
    syncControls();
    render();
  }
});

let embedHeightRaf = 0;
function postEmbedHeight() {
  if (!DATA.embed || !window.parent || window.parent === window) return;
  if (embedHeightRaf) cancelAnimationFrame(embedHeightRaf);
  embedHeightRaf = requestAnimationFrame(() => {
    embedHeightRaf = 0;
    const h = Math.ceil(
      Math.max(
        document.documentElement ? document.documentElement.scrollHeight : 0,
        document.body ? document.body.scrollHeight : 0
      )
    );
    window.parent.postMessage(
      { type: "aib-plot-metrics-height", height: h, frameId: DATA.frame_id || "" },
      window.location.origin
    );
  });
}

if (DATA.default_baseline && DATA.labels.includes(DATA.default_baseline)) {
  baselineLabel = DATA.default_baseline;
}

if (DATA.default_stat) {
  const statBtns = [...document.querySelectorAll("#stat-tabs .seg-btn")];
  const targetBtn = statBtns.find((b) => b.dataset.stat === DATA.default_stat);
  if (targetBtn) {
    statBtns.forEach((b) => b.classList.remove("active"));
    targetBtn.classList.add("active");
    activeStats = new Set(targetBtn.dataset.stat.split(","));
  }
}

if (DATA.embed && window.parent && window.parent !== window) {
  window.addEventListener("message", (event) => {
    if (event.origin !== window.location.origin || !event.data) return;
    if (event.data.type === "aib-studio-theme") {
      const nextTheme = event.data.theme;
      if ((nextTheme === "light" || nextTheme === "dark") && colorSchemeMeta) {
        colorSchemeMeta.content = nextTheme;
        syncControls();
        render();
      }
    }
  });
  if (typeof ResizeObserver !== "undefined" && document.body) {
    new ResizeObserver(() => postEmbedHeight()).observe(document.body);
  }
}

syncControls();
render();
</script>
</body>
</html>
"""
