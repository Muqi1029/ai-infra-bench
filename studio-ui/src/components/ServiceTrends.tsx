import * as React from "react";
import { Activity, Info, Pause, Play } from "lucide-react";
import {
  Area, CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer,
  Tooltip, XAxis, YAxis,
} from "recharts";
import type { LiveTarget, TelemetryPoint } from "../types";
import { cn, fmtNum } from "../lib/utils";
import { serviceInfo, serviceStatus } from "../lib/telemetry";
import { ServiceName } from "./ServiceName";
import { Button } from "./ui/button";

function sampleTime(timestamp: number) {
  return new Date(timestamp * 1000).toTimeString().slice(0, 8);
}

const axis = {
  tick: { fill: "var(--text-muted)", fontSize: 11 },
  tickLine: false,
  axisLine: false,
  tickMargin: 8,
};

interface ChartProps {
  data: TelemetryPoint[];
  cache?: boolean;
  syncId: string;
}

function Trace({ data, cache, syncId }: ChartProps) {
  const hasData = data.some((point) => cache
    ? point.kv_cache_pct != null || point.cache_hit_pct != null
    : point.gen_throughput_tps != null);
  const fillId = React.useId();
  const percent = cache ? "%" : "";
  const single = data.length === 1;
  if (!hasData) {
    return (
      <div className="trace-empty">
        {cache ? "暂无缓存指标" : "暂无吞吐指标"}
      </div>
    );
  }

  return (
    <div className="trace-chart">
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={data} margin={{ top: 8, right: 12, bottom: 4, left: 0 }} syncId={syncId} accessibilityLayer>
          <defs>
            <linearGradient id={fillId} x1="0" x2="0" y1="0" y2="1">
              <stop offset="0%" stopColor="var(--chart-line)" stopOpacity={0.19} />
              <stop offset="100%" stopColor="var(--chart-line)" stopOpacity={0.01} />
            </linearGradient>
          </defs>
          <CartesianGrid strokeDasharray="4 4" vertical={false} stroke="var(--border)" />
          <XAxis {...axis} dataKey="ts" type="number" scale="time"
            domain={single ? [(data[0].ts ?? 0) - 1, (data[0].ts ?? 0) + 1] : ["dataMin", "dataMax"]}
            tickFormatter={sampleTime} minTickGap={24} tickCount={6} allowDecimals={false} />
          <YAxis {...axis} domain={cache ? [0, 100] : [0, "auto"]}
            tickFormatter={(v: number) => v >= 10000 ? `${+(v / 1000).toFixed(1)}k` : `${v}${percent}`}
            width={44} tickCount={5} />
          <Tooltip
            isAnimationActive={false}
            cursor={{ stroke: "var(--text-muted)", strokeDasharray: "3 3" }}
            contentStyle={{
              backgroundColor: "var(--surface)", borderColor: "var(--border)",
              borderRadius: "8px", color: "var(--text)", fontSize: 12, boxShadow: "var(--overlay-shadow)",
            }}
            itemStyle={{ color: "var(--text-sec)" }} labelFormatter={(v) => sampleTime(Number(v))}
            formatter={(v) => `${fmtNum(Number(v), 1)}${cache ? "%" : " tok/s"}`}
          />
          {cache && (
            <ReferenceLine y={85} stroke="var(--amber)" strokeOpacity={0.65} strokeDasharray="5 5"
              label={{ value: "85%", position: "insideTopRight", fontSize: 10, fill: "var(--amber)" }} />
          )}
          <Area
            type="linear" dataKey={cache ? "kv_cache_pct" : "gen_throughput_tps"}
            name={cache ? "KV Cache" : "生成吞吐"}
            stroke="var(--chart-line)" strokeWidth={2.25}
            dot={single ? { r: 3 } : false} activeDot={{ r: 4 }}
            fill={cache ? "none" : `url(#${fillId})`} isAnimationActive={false}
          />
          {cache && <Line type="linear" dataKey="cache_hit_pct" name="前缀命中"
            stroke="var(--chart-alt)" strokeWidth={2.25} dot={single ? { r: 3 } : false}
            strokeDasharray="6 3" isAnimationActive={false} />}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}

function Readout({ label, value, unit, alt = false }: {
  label: string; value?: number | null; unit: string; alt?: boolean;
}) {
  return (
    <div>
      <div className="flex items-center gap-2 text-[13px] font-medium text-[var(--text-sec)]">
        <span className={cn("chart-key", alt && "chart-key-alt")} aria-hidden="true" />{label}
      </div>
      <div className="mt-1 flex items-baseline gap-1.5 tabular-nums">
        <span className="text-[22px] sm:text-[25px] tracking-tight font-semibold leading-tight">{fmtNum(value, 1)}</span>
        {value != null && <span className="text-xs text-[var(--text-muted)]">{unit}</span>}
      </div>
    </div>
  );
}

interface ServiceTrendsProps {
  target: LiveTarget;
  status: ReturnType<typeof serviceStatus>;
  onLaunch: () => void;
  onDetails: () => void;
}

export function ServiceTrends({ target, status, onLaunch, onDetails }: ServiceTrendsProps) {
  const syncId = React.useId();
  const [snapshot, setSnapshot] = React.useState<LiveTarget | null>(null);
  const source = snapshot || target;
  const data = React.useMemo(() => (source.series?.length ? source.series : source.latest ? [source.latest] : [])
    .filter((point) => point.ts != null && Number.isFinite(point.ts)), [source.series, source.latest]);
  const last = source.latest || data.at(-1);
  const { cluster, revision } = serviceInfo(target);
  const context = [cluster, revision, target.hardware_info?.summary].filter(Boolean);
  const pausedAt = snapshot?.last_sample_at;

  return (
    <section className="service-trends" aria-label={`${target.label} 实时趋势`}>
      <div className="trend-bar">
        <div className="flex min-w-0 items-center gap-3">
          <Activity className="size-5 text-[var(--brand)]" aria-hidden="true" />
          <div className="min-w-0">
            <h2 className="truncate text-base font-semibold tracking-tight" title={target.label}><ServiceName value={target.label} /></h2>
            {context.length > 0 && <p className="mt-0.5 truncate text-xs text-[var(--text-muted)]" title={context.join(" / ")}>{context.join("  /  ")}</p>}
          </div>
        </div>
        <div className="trend-actions">
          {data.length > 0 && (
            <Button variant="ghost" size="sm" aria-pressed={!!snapshot}
              onClick={() => setSnapshot(snapshot ? null : target)}
              title={snapshot ? "显示最新数据" : "暂停趋势图，服务列表仍会实时更新"}>
              {snapshot ? <Play className="size-3.5" aria-hidden="true" /> : <Pause className="size-3.5" aria-hidden="true" />}
              {snapshot ? "恢复实时" : "暂停趋势"}
            </Button>
          )}
          <Button variant="secondary" size="sm" onClick={onDetails}>
            <Info className="size-3.5" aria-hidden="true" />服务详情
          </Button>
          <Button variant="primary" onClick={onLaunch}>
            <Play className="size-4" aria-hidden="true" />发起测试
          </Button>
        </div>
      </div>
      {(snapshot || status.stale || status.missingUrl || target.inference_reachable === false) && (
        <div role="status" className="trend-warning">
          {snapshot ? `趋势已暂停${pausedAt ? "在 " + sampleTime(pausedAt) : ""}，列表仍实时更新。`
            : status.stale ? "采样已过期，图表展示最近一次收到的指标。" : ""}
          {status.missingUrl ? "该服务仅推送指标，发起测试时需要补充推理地址。"
            : target.inference_reachable === false ? "上次探测未能连接推理接口，请先检查服务地址。" : ""}
        </div>
      )}
      {data.length > 0 ? (
        <div className="trend-grid">
          <div>
            <div className="trace-head">
              <Readout label="生成吞吐" value={last?.gen_throughput_tps} unit="tok/s" />
            </div>
            <Trace data={data} syncId={syncId} />
          </div>
          <div>
            <div className="trace-head">
              <Readout label="KV Cache 占用" value={last?.kv_cache_pct} unit="%" />
              <Readout label="前缀命中" value={last?.cache_hit_pct} unit="%" alt />
            </div>
            <Trace data={data} cache syncId={syncId} />
          </div>
        </div>
      ) : (
        <div className="px-5 py-10 text-center">
          <p className="font-medium">等待监控数据</p>
          <p className="mt-1 text-[13px] text-[var(--text-muted)]">
            {target.mode === "push" ? "请检查节点是否正在推送指标。" : "请确认服务已启用指标采集，且 Studio 可以访问 /metrics。"}
          </p>
        </div>
      )}
    </section>
  );
}
