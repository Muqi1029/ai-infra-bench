import type {
  CompareResponse,
  CompareStat,
  MatchedLoadPoint,
  MetricDelta,
} from "../types";

export type LatencyMetricKey = "ttft" | "tpot" | "itl" | "e2e";
export type ThroughputMetricKey = "output" | "total" | "request";

export const LATENCY_METRIC_META: Record<
  LatencyMetricKey,
  {
    shortLabel: string;
    label: string;
    cliName: string;
    unit: string;
    digits: number;
    description: string;
  }
> = {
  ttft: {
    shortLabel: "TTFT",
    label: "首字延迟 TTFT",
    cliName: "TTFT",
    unit: "ms",
    digits: 1,
    description: "Time to First Token (ms) · 越低越好",
  },
  tpot: {
    shortLabel: "TPOT",
    label: "单 Token 生成耗时 TPOT",
    cliName: "TPOT(ecl the ttft)",
    unit: "ms",
    digits: 2,
    description: "Time Per Output Token excluding TTFT (ms) · 越低越好",
  },
  itl: {
    shortLabel: "ITL",
    label: "Token 间延迟 ITL",
    cliName: "ITL",
    unit: "ms",
    digits: 2,
    description: "Inter-Token / Chunk Arrival Latency (ms) · 越低越好",
  },
  e2e: {
    shortLabel: "E2E",
    label: "端到端延迟 Latency",
    cliName: "Latency",
    unit: "ms",
    digits: 0,
    description: "End-to-End Request Latency (ms) · 越低越好",
  },
};

export const THROUGHPUT_METRIC_META: Record<
  ThroughputMetricKey,
  { title: string; subtitle: string; unit: string }
> = {
  output: {
    title: "阶梯负载输出吞吐对比",
    subtitle: "Output Throughput (tok/s) · 越高越好",
    unit: "tok/s",
  },
  total: {
    title: "阶梯负载总 Token 吞吐对比",
    subtitle: "Input + Output Total Token Throughput (tok/s) · 越高越好",
    unit: "tok/s",
  },
  request: {
    title: "阶梯负载请求吞吐对比",
    subtitle: "Request Throughput (req/s) · 越高越好",
    unit: "req/s",
  },
};

export function getMatchedLatencyValue(
  point: MatchedLoadPoint,
  metric: LatencyMetricKey,
  stat: CompareStat,
  side: "baseline" | "candidate"
): number | null {
  switch (metric) {
    case "ttft":
      return point.ttft_ms?.[stat]?.[side] ?? (stat === "p95" ? point.ttft_p95_ms?.[side] : null) ?? null;
    case "tpot":
      return point.tpot_ms?.[stat]?.[side] ?? (stat === "p95" ? point.tpot_p95_ms?.[side] : null) ?? null;
    case "itl":
      return point.itl_ms?.[stat]?.[side] ?? null;
    case "e2e":
      return point.latency_ms?.[stat]?.[side] ?? (stat === "p95" ? point.e2e_p95_ms?.[side] : null) ?? null;
  }
}

/**
 * Formats an ASCII table matching ai_infra_bench.utils.table.print_table
 */
export function formatAsciiTable(title: string, rows: string[][]): string {
  if (rows.length === 0) return title;
  const colCount = rows[0].length;
  const widths = Array.from({ length: colCount }, (_, colIdx) =>
    Math.max(...rows.map((r) => (r[colIdx] ?? "").length))
  );
  const innerWidth = Math.max(
    title.length,
    widths.reduce((sum, w) => sum + w, 0) + (colCount - 1) * 3
  );
  const colsTotal = widths.reduce((sum, w) => sum + w, 0) + (colCount - 1) * 3;
  if (innerWidth > colsTotal) {
    widths[colCount - 1] += innerWidth - colsTotal;
  }

  const hBorder = `+${"-".repeat(innerWidth + 2)}+`;
  const rowSep = `+${widths.map((w) => "-".repeat(w + 2)).join("+")}+`;

  const space = innerWidth - title.length;
  const left = Math.floor(space / 2);
  const right = space - left;
  const padTitle = `| ${" ".repeat(left)}${title}${" ".repeat(right)} |`;

  const formatRow = (row: string[], isHeader = false) => {
    const cells = row.map((cell, idx) => {
      const text = cell ?? "";
      if (isHeader || idx === 0 || idx === colCount - 1) {
        return text.padEnd(widths[idx]);
      }
      return text.padStart(widths[idx]);
    });
    return `| ${cells.join(" | ")} |`;
  };

  const lines = [hBorder, padTitle, rowSep, formatRow(rows[0], true), rowSep];
  for (let i = 1; i < rows.length; i++) {
    lines.push(formatRow(rows[i], false));
  }
  lines.push(rowSep);
  return lines.join("\n");
}

function fmtVal(val: number | null | undefined, unit: string, digits = 2): string {
  if (typeof val !== "number" || !Number.isFinite(val)) return "—";
  return unit ? `${val.toFixed(digits)} ${unit}` : val.toFixed(digits);
}

function formatDeltaCell(d: MetricDelta | undefined, isRatePp = false): { delta: string; verdict: string } {
  if (!d) return { delta: "—", verdict: "UNKNOWN" };
  let delta = "—";
  if (isRatePp && d.delta_pp != null && Number.isFinite(d.delta_pp)) {
    delta = `${d.delta_pp >= 0 ? "+" : ""}${d.delta_pp.toFixed(2)} pp`;
  } else if (d.delta_pct != null && Number.isFinite(d.delta_pct)) {
    delta = `${d.delta_pct >= 0 ? "+" : ""}${d.delta_pct.toFixed(1)}%`;
  } else if (d.delta != null && Number.isFinite(d.delta)) {
    delta = `${d.delta >= 0 ? "+" : ""}${d.delta.toFixed(2)}`;
  }
  const verdict =
    d.direction === "improved"
      ? "IMPROVED"
      : d.direction === "regressed"
      ? "REGRESSED"
      : d.direction === "unchanged"
      ? "SAME"
      : "—";
  return { delta, verdict };
}

/**
 * Generates an `aib compare` ASCII CLI report from real `/api/compare` data.
 */
export function formatCompareCliReport(
  compareData: CompareResponse,
  point: MatchedLoadPoint,
  stat: CompareStat
): string {
  const sLabel = stat === "mean" ? "MEAN" : stat.toUpperCase();
  const baseRev =
    compareData.baseline_session?.revision ||
    compareData.baseline_session?.name ||
    compareData.baseline_session_id ||
    "base";
  const candRev =
    compareData.candidate_session?.revision ||
    compareData.candidate_session?.name ||
    compareData.candidate_session_id ||
    "cand";

  const rows: string[][] = [
    ["Metric", `Base (${baseRev})`, `Cand (${candRev})`, "Delta", "Verdict"],
  ];

  const specs: Array<{
    name: string;
    metric?: MetricDelta;
    unit: string;
    digits: number;
    isRatePp?: boolean;
    scale?: number;
  }> = [
    { name: "Output throughput", metric: point.output_throughput_tps, unit: "tok/s", digits: 2 },
    { name: "Total token throughput", metric: point.total_token_throughput_tps, unit: "tok/s", digits: 2 },
    { name: "Request Throughput", metric: point.request_throughput_rps, unit: "req/s", digits: 2 },
    {
      name: "Request goodput",
      metric: point.goodput_rps?.configured ? point.goodput_rps : undefined,
      unit: "req/s",
      digits: 2,
    },
    { name: `TTFT ${sLabel}`, metric: point.ttft_ms?.[stat], unit: "ms", digits: 2 },
    { name: `TPOT ${sLabel}`, metric: point.tpot_ms?.[stat], unit: "ms", digits: 2 },
    { name: `ITL ${sLabel}`, metric: point.itl_ms?.[stat], unit: "ms", digits: 2 },
    { name: `E2E Latency ${sLabel}`, metric: point.latency_ms?.[stat], unit: "ms", digits: 2 },
    { name: "Failure rate", metric: point.failure_rate, unit: "%", digits: 2, isRatePp: true, scale: 100 },
    {
      name: "KV Cache Peak",
      metric: point.telemetry?.kv_cache_peak_pct,
      unit: "%",
      digits: 1,
      isRatePp: true,
    },
  ];

  for (const spec of specs) {
    const scale = spec.scale ?? 1;
    const baseNum = spec.metric?.baseline != null ? spec.metric.baseline * scale : null;
    const candNum = spec.metric?.candidate != null ? spec.metric.candidate * scale : null;
    const { delta, verdict } = formatDeltaCell(spec.metric, spec.isRatePp);
    rows.push([
      spec.name,
      fmtVal(baseNum, spec.unit, spec.digits),
      fmtVal(candNum, spec.unit, spec.digits),
      delta,
      verdict,
    ]);
  }

  return formatAsciiTable(
    `aib compare · ${point.display_load_key || point.load_key} · ${sLabel}`,
    rows
  );
}

/**
 * Generates `Benchmark Summary` and `Latency & Token Metrics` ASCII tables for one side
 * of a real `/api/compare` matched load point.
 */
export function formatSingleLoadPointCliReport(
  compareData: CompareResponse,
  point: MatchedLoadPoint,
  side: "baseline" | "candidate"
): string {
  const sess = side === "baseline" ? compareData.baseline_session : compareData.candidate_session;
  const rev =
    sess?.revision ||
    sess?.name ||
    (side === "baseline" ? compareData.baseline_session_id : compareData.candidate_session_id) ||
    side;
  const loadLabel = point.display_load_key || point.load_key;
  const rounds = side === "baseline" ? point.baseline_rounds : point.candidate_rounds;

  const summaryRows: string[][] = [
    ["Metric", "Value"],
    ["Model / Revision", `${sess?.model || "—"} (${rev})`],
    ["Load point", loadLabel],
    ["Mode", point.mode || "—"],
    ["Max concurrency", point.max_concurrency != null ? String(point.max_concurrency) : "—"],
    ["Request rate", point.request_rate != null ? `${point.request_rate} req/s` : "unlimited"],
    ["Rounds", String(rounds ?? point.rounds ?? 1)],
    ["Output throughput", fmtVal(point.output_throughput_tps?.[side], "tokens/s", 2)],
    ["Total token throughput", fmtVal(point.total_token_throughput_tps?.[side], "tokens/s", 2)],
    ["Request Throughput", fmtVal(point.request_throughput_rps?.[side], "req/s", 2)],
    [
      "Request goodput",
      point.goodput_rps?.configured
        ? fmtVal(point.goodput_rps?.[side], "req/s", 2)
        : point.goodput_rps?.reason || "not configured",
    ],
    [
      "Failure rate",
      point.failure_rate?.[side] != null ? `${(point.failure_rate[side]! * 100).toFixed(2)}%` : "—",
    ],
    [
      "KV Cache Peak",
      point.telemetry?.kv_cache_peak_pct?.[side] != null
        ? `${point.telemetry.kv_cache_peak_pct[side]!.toFixed(1)}%`
        : "—",
    ],
  ];

  const latRow = (
    label: string,
    dict: Record<"mean" | "p50" | "p95" | "p99", MetricDelta> | undefined
  ) => [
    label,
    fmtVal(dict?.mean?.[side], "", 2),
    fmtVal(dict?.p50?.[side], "", 2),
    fmtVal(dict?.p95?.[side], "", 2),
    fmtVal(dict?.p99?.[side], "", 2),
    "ms",
  ];

  const latencyRows: string[][] = [
    ["Metric", "Mean", "P50", "P95", "P99", "Unit"],
    latRow("TTFT", point.ttft_ms),
    latRow("TPOT(ecl the ttft)", point.tpot_ms),
    latRow("ITL", point.itl_ms),
    latRow("Latency", point.latency_ms),
  ];

  return [
    formatAsciiTable(`Benchmark Summary (${rev} · ${loadLabel})`, summaryRows),
    "",
    formatAsciiTable("Latency & Token Metrics", latencyRows),
  ].join("\n");
}

/**
 * Extracts ASCII summary table blocks (`+---+` bordered tables) from real job `logs_text`.
 */
export function extractCliTablesFromLogs(logsText: string | undefined): string {
  if (!logsText || !logsText.trim()) return "";
  const lines = logsText.split(/\r?\n/);
  const blocks: string[] = [];
  let current: string[] = [];
  let inTable = false;

  for (const line of lines) {
    const trimmed = line.trim();
    const isBorder = /^\+[-+]+\+$/.test(trimmed);
    const isRow = trimmed.startsWith("|") && trimmed.endsWith("|");
    if (isBorder) {
      inTable = true;
      current.push(line);
    } else if (inTable && isRow) {
      current.push(line);
    } else if (inTable) {
      if (current.length >= 3) blocks.push(current.join("\n"));
      current = [];
      inTable = false;
    }
  }
  if (inTable && current.length >= 3) {
    blocks.push(current.join("\n"));
  }
  return blocks.join("\n\n");
}
