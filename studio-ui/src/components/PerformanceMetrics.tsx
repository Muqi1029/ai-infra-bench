import { ArrowDown, ArrowDownRight, ArrowUp, ArrowUpRight } from "lucide-react";
import { fmtNum, fmtPct, formatDirectionLabel } from "../lib/utils";
import type { CompareResponse, CompareStat, MatchedLoadPoint, MetricDelta } from "../types";
import { Badge } from "./ui/badge";
import { Card } from "./ui/card";

interface Metric {
  label: string;
  unit: "tok/s" | "ms" | "%" | "req/s";
  data?: MetricDelta;
  note?: string;
}

function formatValue(value: number | null | undefined, unit: Metric["unit"]) {
  if (value == null) return "—";
  return unit === "%" ? fmtPct(value) : fmtNum(value, unit === "tok/s" ? 1 : 2) + " " + unit;
}

function DeltaCells({ data, unit, note }: Metric) {
  const direction = data?.direction;
  const isRate = unit === "%";
  const higher = unit === "tok/s" || unit === "req/s";
  const tone = direction === "improved" ? "success" : direction === "regressed" ? "danger" : "neutral";
  const label = isRate && direction === "regressed" ? "升高" : formatDirectionLabel(direction, higher);
  const points = data?.delta_pp ?? (data?.candidate != null && data.baseline != null
    ? (data.candidate - data.baseline) * 100 : null);
  // The percentage change from a zero baseline is undefined. Show the
  // absolute difference in its original unit instead.
  const change = isRate ? points : data?.delta_pct ?? data?.delta;
  const value = change == null ? "—" : isRate ? fmtNum(change) + " pp"
    : data?.delta_pct != null ? fmtNum(change, 1) + "%" : formatValue(change, unit);
  return (
    <>
      <td className="px-3 py-3 text-right font-semibold tabular-mono">
        <span className={"inline-flex items-center justify-end gap-0.5 " +
          (tone === "success" ? "text-[var(--emerald)]" : tone === "danger" ? "text-[var(--crimson)]" : "text-[var(--text-muted)]")}>
          {change != null && change > 0 && <ArrowUpRight aria-hidden="true" className="size-3.5" />}
          {change != null && change < 0 && <ArrowDownRight aria-hidden="true" className="size-3.5" />}
          <span>{change != null && change > 0 ? "+" : ""}{value}</span>
        </span>
      </td>
      <td className="py-3 pr-5 pl-3">
        <Badge tone={tone}>{note || (change == null ? "缺失" : label)}</Badge>
        {!isRate && data?.baseline === 0 && data.delta_pct == null && change != null && (
          <span className="ml-1 text-xs text-[var(--text-muted)]">基线为 0</span>
        )}
      </td>
    </>
  );
}

export function PerformanceMetrics({ point, stat, single }: {
  point: MatchedLoadPoint;
  stat: CompareStat;
  single: boolean;
}) {
  const suffix = stat === "mean" ? "均值" : stat.toUpperCase();
  const metrics: Metric[] = [
    { label: "输出吞吐", unit: "tok/s", data: point.output_throughput_tps },
    { label: "首字延迟 TTFT " + suffix, unit: "ms", data: point.ttft_ms?.[stat] },
    { label: "每个输出 token 耗时 TPOT " + suffix, unit: "ms", data: point.tpot_ms?.[stat] },
    { label: "端到端延迟 E2E " + suffix, unit: "ms", data: point.latency_ms?.[stat] },
    { label: "请求失败率", unit: "%", data: point.failure_rate },
    {
      label: "Goodput", unit: "req/s",
      data: point.goodput_rps?.configured ? point.goodput_rps : undefined,
      note: point.goodput_rps?.configured ? undefined : point.goodput_rps?.reason || "未设 SLO",
    },
  ];
  if (single) {
    return (
      <dl className="compare-measurements" aria-label="实测值">
        {metrics.map(({ label, unit, data, note }) => (
          <div key={label}>
            <dt className="text-xs text-[var(--text-muted)]">{label}</dt>
            <dd className="mt-1 font-semibold tabular-nums">
              {note ? <Badge>{note}</Badge> : formatValue(data?.candidate ?? data?.baseline, unit)}
            </dd>
          </div>
        ))}
      </dl>
    );
  }
  return (
    <table className="compare-metrics w-full border-collapse text-[13px] tabular-nums">
      <caption className="sr-only">同负载性能指标对比表</caption>
      <thead>
        <tr className="border-b border-[var(--border)] bg-[var(--well)]">
          <th scope="col" className="py-2.5 pl-5 pr-3 text-left">指标</th>
          <th scope="col" className="px-3 py-2.5 text-right">基线 A</th>
          <th scope="col" className="px-3 py-2.5 text-right">候选 B</th>
          <th scope="col" className="px-3 py-2.5 text-right">变化</th>
          <th scope="col" className="py-2.5 pr-5 pl-3 text-left">说明</th>
        </tr>
      </thead>
      <tbody className="divide-y divide-[var(--border)]">
        {metrics.map((metric) => {
          const { label, unit, data } = metric;
          const higher = unit === "tok/s" || unit === "req/s";
          const Direction = higher ? ArrowUp : ArrowDown;
          return (
            <tr key={label} className="hover:bg-[var(--well)]">
              <th scope="row" className="py-3 pr-3 pl-5 text-left font-semibold">
                {label}
                <span title={higher ? "越高越好" : "越低越好"}>
                  <Direction aria-hidden="true" className="ml-0.5 inline size-3.5 align-text-bottom text-[var(--text-muted)]" />
                  <span className="sr-only">{higher ? "越高越好" : "越低越好"}</span>
                </span>
              </th>
              <td className="px-3 py-3 text-right tabular-mono text-[var(--text-sec)]">{formatValue(data?.baseline, unit)}</td>
              <td className="px-3 py-3 text-right font-semibold tabular-mono">{formatValue(data?.candidate, unit)}</td>
              <DeltaCells {...metric} />
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

export function PerformancePeaks({ peaks, single, stat }: {
  peaks: NonNullable<CompareResponse["peaks"]>;
  single: boolean;
  stat: string;
}) {
  const sides = single ? [peaks.candidate || peaks.baseline] : [peaks.baseline, peaks.candidate];
  return (
    <Card className="grid grid-cols-1 divide-y divide-[var(--border)] md:grid-cols-2 md:divide-x md:divide-y-0">
      {(["peak_output_throughput", "min_tpot"] as const).map((key) => (
        <section key={key} className="flex flex-col gap-2 px-5 py-4 text-[13px]">
          <h3 className="font-semibold">{key === "min_tpot" ? "最低 TPOT " + stat : "峰值输出吞吐"}</h3>
          {sides.map((side, i) => {
            const peak = side?.[key];
            return (
              <div key={i} className="flex flex-wrap items-baseline gap-2 tabular-nums">
                {!single && <Badge tone={i ? "brand" : "neutral"}>{i ? "候选 B" : "基线 A"}</Badge>}
                <b>{formatValue(peak?.value, key === "min_tpot" ? "ms" : "tok/s")}</b>
                {peak && <span className="text-xs text-[var(--text-muted)]">{peak.load_key}</span>}
              </div>
            );
          })}
        </section>
      ))}
    </Card>
  );
}
