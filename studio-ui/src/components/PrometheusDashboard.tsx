import * as React from "react";
import {
  Area,
  AreaChart,
  Bar,
  CartesianGrid,
  ComposedChart,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  ArrowLeft,
  BellOff,
  BellRing,
  Check,
  CheckCircle2,
  Cpu,
  Info,
  Maximize2,
  Minimize2,
  Pause,
  Play,
  RotateCcw,
  SlidersHorizontal,
} from "lucide-react";
import type { LiveTarget, TelemetryPoint } from "../types";
import { cn, fmtNum } from "../lib/utils";
import { serviceInfo, serviceStatus } from "../lib/telemetry";
import {
  DEFAULT_ALERT_RULES,
  evaluateTargetAlerts,
  formatSampleClock,
  getAlertFingerprint,
  partitionAlertsByState,
  type AlertRuleConfig,
  type AlertStateMap,
  type MonitorPanelId,
  type TelemetryAlert,
} from "../lib/anomalyDetection";
import { Button } from "./ui/button";
import { SegmentedControl, StatusLabel } from "./ui/primitives";

type TimeWindow = "5m" | "15m" | "1h";
type ChartLayout = "grid" | "wide";

interface PrometheusDashboardProps {
  target: LiveTarget;
  status: ReturnType<typeof serviceStatus>;
  alertRules: AlertRuleConfig;
  onAlertRulesChange: (next: AlertRuleConfig) => void;
  alertStates: AlertStateMap;
  onAckAlert: (alert: TelemetryAlert) => void;
  onSilenceAlert: (alert: TelemetryAlert, durationMin: number) => void;
  onRestoreAlert: (fingerprint: string) => void;
  chartsPaused: boolean;
  frozenSeries?: TelemetryPoint[];
  onBackToList: () => void;
  onTogglePause: () => void;
  onOpenDetail: () => void;
  onJumpToLaunch: () => void;
}

const TOOLTIP_STYLE: React.CSSProperties = {
  backgroundColor: "var(--surface)",
  borderColor: "var(--border)",
  borderRadius: "12px",
  boxShadow: "var(--shadow-float)",
  fontSize: "12px",
  color: "var(--ink)",
  padding: "10px 12px",
};

function EmptyChart({ message }: { message: string }) {
  return (
    <div className="flex h-full w-full items-center justify-center rounded-xl bg-[var(--surface-subtle)]/60 text-xs text-[var(--ink-muted)]">
      {message}
    </div>
  );
}

export function PrometheusDashboard({
  target,
  status,
  alertRules,
  onAlertRulesChange,
  alertStates,
  onAckAlert,
  onSilenceAlert,
  onRestoreAlert,
  chartsPaused,
  frozenSeries,
  onBackToList,
  onTogglePause,
  onOpenDetail,
  onJumpToLaunch,
}: PrometheusDashboardProps) {
  const [timeWindow, setTimeWindow] = React.useState<TimeWindow>("15m");
  const [layout, setLayout] = React.useState<ChartLayout>("grid");
  const [focusedPanel, setFocusedPanel] = React.useState<MonitorPanelId | null>(null);
  const [rulesOpen, setRulesOpen] = React.useState(false);
  const [showHandledAlerts, setShowHandledAlerts] = React.useState(false);

  React.useEffect(() => {
    setFocusedPanel(null);
  }, [target.label]);

  const info = serviceInfo(target);
  const engineName = target.server_info?.engine || "";
  const engineVer = target.server_info?.version || "";
  const promPrefix = engineName.toLowerCase().includes("vllm") ? "vllm:" : "sglang:";

  const rawSeries: TelemetryPoint[] = React.useMemo(() => {
    const base = chartsPaused && frozenSeries ? frozenSeries : target.series || [];
    if (base.length > 0) return base;
    return target.latest ? [target.latest] : [];
  }, [chartsPaused, frozenSeries, target.series, target.latest]);

  const chartData = React.useMemo(() => {
    const sliceCount =
      timeWindow === "5m" ? 16 : timeWindow === "15m" ? 32 : rawSeries.length;
    return rawSeries.slice(-Math.max(1, sliceCount)).map((pt, idx) => ({
      ...pt,
      timeLabel: pt.ts != null ? formatSampleClock(pt.ts) : `#${idx + 1}`,
    }));
  }, [rawSeries, timeWindow]);

  const latest = chartData[chartData.length - 1];
  const nowMs = Date.now();
  const alertEval = React.useMemo(
    () => evaluateTargetAlerts(target, alertRules, nowMs),
    [target, alertRules, nowMs]
  );
  const partitioned = React.useMemo(
    () => partitionAlertsByState(alertEval.activeAlerts, alertStates, nowMs),
    [alertEval.activeAlerts, alertStates, nowMs]
  );

  const healthTone =
    partitioned.unhandledCriticalCount > 0 || target.inference_reachable === false || status.stale
      ? "danger"
      : partitioned.unhandledWarningCount > 0 || status.attention
      ? "warning"
      : status.sampled
      ? "nominal"
      : "neutral";

  const healthLabel =
    partitioned.unhandledCriticalCount > 0
      ? `严重告警 (${partitioned.unhandledCriticalCount})`
      : partitioned.unhandledWarningCount > 0
      ? `异常告警 (${partitioned.unhandledWarningCount})`
      : partitioned.handledAlerts.length > 0
      ? `已静默/确认 (${partitioned.handledAlerts.length})`
      : status.missingUrl
      ? "缺少推理地址"
      : status.stale
      ? "采样超时"
      : status.sampled
      ? "运行健康"
      : "等待指标";

  const updateRuleNumber = (key: keyof AlertRuleConfig, raw: string) => {
    const val = Number(raw);
    if (!Number.isFinite(val) || val < 0) return;
    onAlertRulesChange({ ...alertRules, [key]: val });
  };

  const hasThroughput = chartData.some(
    (d) => d.gen_throughput_tps != null || d.prompt_throughput_tps != null
  );
  const hasPromptTps = chartData.some((d) => d.prompt_throughput_tps != null);
  const hasKvCache = chartData.some(
    (d) => d.kv_cache_pct != null || d.cache_hit_pct != null
  );
  const hasQueue = chartData.some(
    (d) => d.running_reqs != null || d.waiting_reqs != null
  );
  const hasSchedulerOrSpec = chartData.some(
    (d) =>
      d.retracted_reqs != null ||
      d.paused_reqs != null ||
      d.spec_accept_rate_pct != null ||
      d.spec_accept_length != null
  );
  const hasSpecRate = chartData.some((d) => d.spec_accept_rate_pct != null);

  const panels: Array<{
    id: MonitorPanelId;
    title: string;
    metricKey: string;
    headline: React.ReactNode;
    renderChart: (heightClass: string) => React.ReactNode;
  }> = [
    {
      id: "throughput",
      title: "Token 生成与输入吞吐",
      metricKey: `${promPrefix}gen_throughput${hasPromptTps ? ` · ${promPrefix}prompt_throughput` : ""}`,
      headline: (
        <div className="text-right font-mono tabular-nums">
          <span className="text-base font-semibold text-[var(--ink)]">
            {fmtNum(latest?.gen_throughput_tps, 1)}
          </span>
          <span className="ml-1 text-xs text-[var(--ink-muted)]">tok/s</span>
          {hasPromptTps && (
            <span className="ml-2 text-xs text-[var(--ink-muted)]">
              输入 {fmtNum(latest?.prompt_throughput_tps, 0)}
            </span>
          )}
        </div>
      ),
      renderChart: (heightClass) => (
        <div className={cn("w-full", heightClass)}>
          {!hasThroughput ? (
            <EmptyChart message="等待吞吐指标采样…" />
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={chartData} margin={{ top: 8, right: 12, left: -10, bottom: 0 }}>
                <defs>
                  <linearGradient id="promGenGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="var(--chart-primary)" stopOpacity={0.22} />
                    <stop offset="95%" stopColor="var(--chart-primary)" stopOpacity={0.01} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" vertical={false} />
                <XAxis
                  dataKey="timeLabel"
                  tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                  tickLine={false}
                  axisLine={false}
                  minTickGap={30}
                />
                <YAxis
                  yAxisId="gen"
                  tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                  tickLine={false}
                  axisLine={false}
                />
                {hasPromptTps && (
                  <YAxis
                    yAxisId="prompt"
                    orientation="right"
                    tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                    tickLine={false}
                    axisLine={false}
                  />
                )}
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Area
                  yAxisId="gen"
                  type="monotone"
                  dataKey="gen_throughput_tps"
                  name="生成吞吐 (tok/s)"
                  stroke="var(--chart-primary)"
                  strokeWidth={2}
                  fill="url(#promGenGrad)"
                  isAnimationActive={false}
                />
                {hasPromptTps && (
                  <Line
                    yAxisId="prompt"
                    type="monotone"
                    dataKey="prompt_throughput_tps"
                    name="输入 Prefill 吞吐 (tok/s)"
                    stroke="var(--chart-secondary)"
                    strokeWidth={1.75}
                    strokeDasharray="4 3"
                    dot={false}
                    isAnimationActive={false}
                  />
                )}
              </AreaChart>
            </ResponsiveContainer>
          )}
        </div>
      ),
    },
    {
      id: "kv_cache",
      title: "KV Cache 占用与前缀缓存命中率",
      metricKey: `${promPrefix}token_usage · ${promPrefix}cache_hit_rate`,
      headline: (
        <div className="text-right font-mono tabular-nums">
          <span
            className={cn(
              "text-base font-semibold",
              (latest?.kv_cache_pct ?? 0) >= alertRules.kvCacheCritPct
                ? "text-[var(--danger)]"
                : (latest?.kv_cache_pct ?? 0) >= alertRules.kvCacheWarnPct
                ? "text-[var(--warning)]"
                : "text-[var(--ink)]"
            )}
          >
            {latest?.kv_cache_pct != null ? `${fmtNum(latest.kv_cache_pct, 1)}%` : "—"}
          </span>
          <span className="ml-2 text-xs text-[var(--ink-muted)]">
            命中 {latest?.cache_hit_pct != null ? `${fmtNum(latest.cache_hit_pct, 1)}%` : "—"}
          </span>
        </div>
      ),
      renderChart: (heightClass) => (
        <div className={cn("w-full", heightClass)}>
          {!hasKvCache ? (
            <EmptyChart message="等待 KV Cache 指标采样…" />
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData} margin={{ top: 8, right: 12, left: -10, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" vertical={false} />
                <XAxis
                  dataKey="timeLabel"
                  tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                  tickLine={false}
                  axisLine={false}
                  minTickGap={30}
                />
                <YAxis
                  domain={[0, 100]}
                  unit="%"
                  tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                  tickLine={false}
                  axisLine={false}
                />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <ReferenceLine
                  y={alertRules.kvCacheWarnPct}
                  stroke="var(--warning)"
                  strokeDasharray="4 4"
                  label={{
                    value: `警戒 ${alertRules.kvCacheWarnPct}%`,
                    position: "insideTopRight",
                    fill: "var(--warning)",
                    fontSize: 10,
                  }}
                />
                <ReferenceLine
                  y={alertRules.kvCacheCritPct}
                  stroke="var(--danger)"
                  strokeDasharray="3 3"
                  label={{
                    value: `严重 ${alertRules.kvCacheCritPct}%`,
                    position: "insideBottomRight",
                    fill: "var(--danger)",
                    fontSize: 10,
                  }}
                />
                <Line
                  type="monotone"
                  dataKey="kv_cache_pct"
                  name="KV Cache 占用 (%)"
                  stroke="var(--chart-secondary)"
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="cache_hit_pct"
                  name="Prefix Cache 命中率 (%)"
                  stroke="var(--nominal)"
                  strokeWidth={1.85}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          )}
        </div>
      ),
    },
    {
      id: "queue",
      title: "调度队列：运行中与等待请求",
      metricKey: `${promPrefix}num_running_reqs · ${promPrefix}num_queue_reqs`,
      headline: (
        <div className="text-right font-mono tabular-nums">
          <span className="text-base font-semibold text-[var(--ink)]">
            {latest?.running_reqs ?? "—"}
          </span>
          <span className="ml-1 text-xs text-[var(--ink-muted)]">运行</span>
          <span
            className={cn(
              "ml-2 text-xs",
              (latest?.waiting_reqs ?? 0) >= alertRules.waitingQueueCrit
                ? "font-semibold text-[var(--danger)]"
                : (latest?.waiting_reqs ?? 0) >= alertRules.waitingQueueWarn
                ? "font-semibold text-[var(--warning)]"
                : "text-[var(--ink-muted)]"
            )}
          >
            排队 {latest?.waiting_reqs ?? "—"}
          </span>
        </div>
      ),
      renderChart: (heightClass) => (
        <div className={cn("w-full", heightClass)}>
          {!hasQueue ? (
            <EmptyChart message="等待调度队列指标采样…" />
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={chartData} margin={{ top: 8, right: 12, left: -10, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" vertical={false} />
                <XAxis
                  dataKey="timeLabel"
                  tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                  tickLine={false}
                  axisLine={false}
                  minTickGap={30}
                />
                <YAxis
                  allowDecimals={false}
                  tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                  tickLine={false}
                  axisLine={false}
                />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <ReferenceLine
                  y={alertRules.waitingQueueWarn}
                  stroke="var(--warning)"
                  strokeDasharray="4 4"
                  label={{
                    value: `排队警戒 ${alertRules.waitingQueueWarn}`,
                    position: "insideTopRight",
                    fill: "var(--warning)",
                    fontSize: 10,
                  }}
                />
                <Bar
                  dataKey="waiting_reqs"
                  name="等待排队 (Waiting)"
                  fill="var(--warning)"
                  fillOpacity={0.55}
                  barSize={10}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="running_reqs"
                  name="运行并发 (Running)"
                  stroke="var(--chart-primary)"
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
              </ComposedChart>
            </ResponsiveContainer>
          )}
        </div>
      ),
    },
    {
      id: "scheduler_spec",
      title: "驱逐 / 暂停与投机采样接收率",
      metricKey: `${promPrefix}num_retracted_reqs · ${promPrefix}num_paused_reqs${hasSpecRate ? ` · ${promPrefix}spec_accept_rate` : ""}`,
      headline: (
        <div className="text-right font-mono tabular-nums">
          <span
            className={cn(
              "text-base font-semibold",
              (latest?.retracted_reqs ?? 0) >= alertRules.retractedWarn
                ? "text-[var(--danger)]"
                : "text-[var(--ink)]"
            )}
          >
            驱逐 {latest?.retracted_reqs ?? 0}
          </span>
          <span className="ml-2 text-xs text-[var(--ink-muted)]">
            暂停 {latest?.paused_reqs ?? 0}
          </span>
          {latest?.spec_accept_rate_pct != null && (
            <span className="ml-2 text-xs text-[var(--nominal)]">
              Spec {fmtNum(latest.spec_accept_rate_pct, 1)}%
            </span>
          )}
        </div>
      ),
      renderChart: (heightClass) => (
        <div className={cn("w-full", heightClass)}>
          {!hasSchedulerOrSpec ? (
            <EmptyChart message="服务端暂未上报驱逐、暂停或投机采样指标" />
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={chartData} margin={{ top: 8, right: 12, left: -10, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" vertical={false} />
                <XAxis
                  dataKey="timeLabel"
                  tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                  tickLine={false}
                  axisLine={false}
                  minTickGap={30}
                />
                <YAxis
                  yAxisId="cnt"
                  allowDecimals={false}
                  tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                  tickLine={false}
                  axisLine={false}
                />
                {hasSpecRate && (
                  <YAxis
                    yAxisId="pct"
                    orientation="right"
                    domain={[0, 100]}
                    unit="%"
                    tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                    tickLine={false}
                    axisLine={false}
                  />
                )}
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Bar
                  yAxisId="cnt"
                  dataKey="retracted_reqs"
                  name="驱逐请求 (Retracted)"
                  fill="var(--danger)"
                  fillOpacity={0.65}
                  barSize={10}
                  isAnimationActive={false}
                />
                <Bar
                  yAxisId="cnt"
                  dataKey="paused_reqs"
                  name="暂停请求 (Paused)"
                  fill="var(--warning)"
                  fillOpacity={0.65}
                  barSize={10}
                  isAnimationActive={false}
                />
                {hasSpecRate && (
                  <Line
                    yAxisId="pct"
                    type="monotone"
                    dataKey="spec_accept_rate_pct"
                    name="Spec 接收率 (%)"
                    stroke="var(--nominal)"
                    strokeWidth={2}
                    dot={false}
                    isAnimationActive={false}
                  />
                )}
              </ComposedChart>
            </ResponsiveContainer>
          )}
        </div>
      ),
    },
  ];

  const spotlightPanel = focusedPanel ? panels.find((p) => p.id === focusedPanel) || null : null;
  const gridPanels = spotlightPanel ? panels.filter((p) => p.id !== spotlightPanel.id) : panels;

  return (
    <section
      id="embedded-prometheus-panel"
      aria-label="服务实时指标监控与异常检测详情页"
      className="rounded-2xl studio-card overflow-hidden"
    >
      {/* Top Service Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[var(--border)] px-6 py-4">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2.5">
            <Button
              variant="ghost"
              size="sm"
              onClick={onBackToList}
              className="-ml-1.5 px-2 text-[var(--ink-secondary)]"
            >
              <ArrowLeft className="w-3.5 h-3.5" aria-hidden="true" />
              <span>返回服务列表</span>
            </Button>
            <h1 className="font-mono text-base font-semibold text-[var(--ink)]">{target.label}</h1>
            <StatusLabel tone={healthTone} label={healthLabel} />
            <span className="text-xs text-[var(--ink-muted)] font-mono">
              {target.mode === "push" ? "HTTP Push" : "HTTP Pull"}
            </span>
          </div>
          <p className="mt-1 text-xs text-[var(--ink-muted)]">
            {[info.model || "模型未识别", info.revision, [engineName, engineVer].filter(Boolean).join(" "), info.cluster ? `集群 ${info.cluster}` : ""]
              .filter(Boolean)
              .join(" · ")}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <SegmentedControl
            ariaLabel="监控时间窗口"
            value={timeWindow}
            onChange={setTimeWindow}
            options={[
              { value: "5m", label: "5m" },
              { value: "15m", label: "15m" },
              { value: "1h", label: "1h" },
            ]}
          />
          <SegmentedControl
            ariaLabel="监控图表布局"
            value={layout}
            onChange={setLayout}
            options={[
              { value: "grid", label: "2列全景" },
              { value: "wide", label: "单列大图" },
            ]}
          />
          <Button
            variant={rulesOpen ? "primary" : "secondary"}
            size="sm"
            onClick={() => setRulesOpen((v) => !v)}
            aria-expanded={rulesOpen}
          >
            <SlidersHorizontal className="w-3.5 h-3.5" aria-hidden="true" />
            <span>告警规则</span>
          </Button>
          <Button variant="secondary" size="sm" onClick={onTogglePause}>
            {chartsPaused ? (
              <>
                <Play className="w-3.5 h-3.5" aria-hidden="true" />
                <span>恢复曲线</span>
              </>
            ) : (
              <>
                <Pause className="w-3.5 h-3.5" aria-hidden="true" />
                <span>暂停曲线</span>
              </>
            )}
          </Button>
          <Button variant="secondary" size="sm" onClick={onOpenDetail}>
            <Info className="w-3.5 h-3.5" aria-hidden="true" />
            <span>服务详情</span>
          </Button>
          <Button variant="primary" size="sm" onClick={onJumpToLaunch}>
            <Play className="w-3.5 h-3.5" aria-hidden="true" />
            <span>发起压测</span>
          </Button>
        </div>
      </div>

      {/* Collapsible Alert Rules Editor */}
      {rulesOpen && (
        <div
          aria-label="自定义异常检测阈值"
          className="border-b border-[var(--border)] bg-[var(--surface-subtle)]/55 px-6 py-4"
        >
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-xs font-semibold text-[var(--ink)]">
                内置实时异常检测阈值（修改后立即重算告警并更新图表警戒线）
              </h2>
              <p className="mt-0.5 text-[11px] text-[var(--ink-muted)]">
                配置自动保存在浏览器本地，覆盖 KV Cache、排队积压、驱逐请求与采样超时检测
              </p>
            </div>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => onAlertRulesChange({ ...DEFAULT_ALERT_RULES })}
            >
              <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
              <span>恢复默认</span>
            </Button>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 text-xs">
            <label className="flex flex-col gap-1">
              <span className="text-[11px] text-[var(--ink-muted)]">KV Cache 警戒 (%)</span>
              <input
                type="number"
                min={10}
                max={99}
                value={alertRules.kvCacheWarnPct}
                onChange={(e) => updateRuleNumber("kvCacheWarnPct", e.target.value)}
                className="h-8 rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] px-2.5 font-mono text-xs text-[var(--ink)]"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[11px] text-[var(--ink-muted)]">KV Cache 严重 (%)</span>
              <input
                type="number"
                min={20}
                max={100}
                value={alertRules.kvCacheCritPct}
                onChange={(e) => updateRuleNumber("kvCacheCritPct", e.target.value)}
                className="h-8 rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] px-2.5 font-mono text-xs text-[var(--ink)]"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[11px] text-[var(--ink-muted)]">排队警戒 (请求)</span>
              <input
                type="number"
                min={1}
                max={200}
                value={alertRules.waitingQueueWarn}
                onChange={(e) => updateRuleNumber("waitingQueueWarn", e.target.value)}
                className="h-8 rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] px-2.5 font-mono text-xs text-[var(--ink)]"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[11px] text-[var(--ink-muted)]">排队严重 (请求)</span>
              <input
                type="number"
                min={1}
                max={500}
                value={alertRules.waitingQueueCrit}
                onChange={(e) => updateRuleNumber("waitingQueueCrit", e.target.value)}
                className="h-8 rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] px-2.5 font-mono text-xs text-[var(--ink)]"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[11px] text-[var(--ink-muted)]">驱逐警戒 (请求)</span>
              <input
                type="number"
                min={0}
                max={100}
                value={alertRules.retractedWarn}
                onChange={(e) => updateRuleNumber("retractedWarn", e.target.value)}
                className="h-8 rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] px-2.5 font-mono text-xs text-[var(--ink)]"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[11px] text-[var(--ink-muted)]">心跳超时 (秒)</span>
              <input
                type="number"
                min={5}
                max={600}
                value={alertRules.heartbeatTimeoutSec}
                onChange={(e) => updateRuleNumber("heartbeatTimeoutSec", e.target.value)}
                className="h-8 rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] px-2.5 font-mono text-xs text-[var(--ink)]"
              />
            </label>
          </div>
        </div>
      )}

      {/* Anomaly Detection Banner */}
      <div
        aria-label="实时异常检测与报警"
        className={cn(
          "border-b border-[var(--border)] px-6 py-4 flex flex-col gap-3",
          partitioned.unhandledCriticalCount > 0
            ? "bg-[var(--danger-soft)]/35"
            : partitioned.unhandledWarningCount > 0
            ? "bg-[var(--warning-soft)]/35"
            : "bg-[var(--surface)]"
        )}
      >
        {partitioned.unhandledAlerts.length === 0 ? (
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="inline-flex items-center gap-2 text-[var(--ink-secondary)]">
              <CheckCircle2 className="w-4 h-4 text-[var(--nominal)] shrink-0" aria-hidden="true" />
              <span>
                <strong className="font-medium text-[var(--ink)]">实时异常检测正常</strong>
                {" · "}已开启 KV Cache、排队积压、驱逐请求、探活与心跳超时检测，当前无未处理越线告警
              </span>
            </span>
            <div className="flex flex-wrap items-center gap-3">
              {partitioned.handledAlerts.length > 0 && (
                <button
                  type="button"
                  onClick={() => setShowHandledAlerts((v) => !v)}
                  className="text-xs font-medium text-[var(--ink-secondary)] hover:text-[var(--ink)] hover:underline cursor-pointer"
                >
                  {showHandledAlerts ? "收起" : "查看"}已确认/静默 ({partitioned.handledAlerts.length})
                </button>
              )}
              <button
                type="button"
                onClick={() => setRulesOpen(true)}
                className="text-xs font-medium text-[var(--accent)] hover:underline cursor-pointer"
              >
                调整告警阈值
              </button>
            </div>
          </div>
        ) : (
          <div className="flex flex-col gap-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="inline-flex items-center gap-2 text-xs font-semibold text-[var(--ink)]">
                <BellRing
                  className={cn(
                    "w-4 h-4 shrink-0",
                    partitioned.unhandledCriticalCount > 0
                      ? "text-[var(--danger)]"
                      : "text-[var(--warning)]"
                  )}
                  aria-hidden="true"
                />
                <span>检测到 {partitioned.unhandledAlerts.length} 项活跃异常告警</span>
              </div>
              <div className="flex flex-wrap items-center gap-3 text-[11px]">
                {partitioned.handledAlerts.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setShowHandledAlerts((v) => !v)}
                    className="font-medium text-[var(--ink-secondary)] hover:text-[var(--ink)] hover:underline cursor-pointer"
                  >
                    已处理 ({partitioned.handledAlerts.length})
                  </button>
                )}
                <span className="text-[var(--ink-muted)] hidden md:inline">
                  点击告警主体聚焦曲线，右侧可确认或静默 15 分钟
                </span>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-2">
              {partitioned.unhandledAlerts.slice(0, 4).map((alert) => {
                const isCrit = alert.severity === "critical";
                return (
                  <div
                    key={alert.id}
                    className={cn(
                      "flex flex-col justify-between gap-2 rounded-xl border px-3.5 py-2.5 bg-[var(--surface)]",
                      isCrit ? "border-[var(--danger)]/40" : "border-[var(--warning)]/40"
                    )}
                  >
                    <button
                      type="button"
                      onClick={() => setFocusedPanel(alert.panelId)}
                      className="flex items-start justify-between gap-3 text-left cursor-pointer group"
                    >
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-2 text-xs">
                          <StatusLabel
                            tone={isCrit ? "danger" : "warning"}
                            label={isCrit ? "严重" : "告警"}
                          />
                          <span className="font-semibold text-[var(--ink)] group-hover:text-[var(--accent)] transition-colors">
                            {alert.title}
                          </span>
                        </div>
                        <p className="mt-1 text-[11px] leading-relaxed text-[var(--ink-secondary)]">
                          {alert.suggestion}
                        </p>
                      </div>
                      <div className="text-right shrink-0 font-mono tabular-nums">
                        <div
                          className={cn(
                            "text-xs font-semibold",
                            isCrit ? "text-[var(--danger)]" : "text-[var(--warning)]"
                          )}
                        >
                          {alert.metricValueText}
                        </div>
                        <div className="mt-0.5 text-[11px] text-[var(--ink-muted)]">
                          阈值 {alert.thresholdText}
                        </div>
                      </div>
                    </button>

                    <div className="flex items-center justify-end gap-2 border-t border-[var(--border)]/70 pt-2">
                      <button
                        type="button"
                        onClick={() => onAckAlert(alert)}
                        className="inline-flex items-center gap-1 rounded-md border border-[var(--border)] bg-[var(--surface-subtle)]/70 px-2 py-0.5 text-[11px] font-medium text-[var(--ink-secondary)] hover:bg-[var(--surface-subtle)] hover:text-[var(--ink)] cursor-pointer"
                      >
                        <Check className="w-3 h-3" aria-hidden="true" />
                        <span>确认</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => onSilenceAlert(alert, 15)}
                        className="inline-flex items-center gap-1 rounded-md border border-[var(--border)] bg-[var(--surface-subtle)]/70 px-2 py-0.5 text-[11px] font-medium text-[var(--ink-secondary)] hover:bg-[var(--surface-subtle)] hover:text-[var(--ink)] cursor-pointer"
                      >
                        <BellOff className="w-3 h-3" aria-hidden="true" />
                        <span>静默 15m</span>
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {showHandledAlerts && partitioned.handledAlerts.length > 0 && (
          <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] px-3.5 py-2.5 flex flex-col gap-2">
            <div className="text-[11px] font-semibold text-[var(--ink-muted)]">
              已确认 / 已静默告警（恢复后重新参与活跃计数）
            </div>
            <div className="flex flex-col gap-1.5">
              {partitioned.handledAlerts.map(({ alert, state }) => {
                const fp = getAlertFingerprint(alert);
                const remainMin =
                  state.status === "silenced" && state.silencedUntil
                    ? Math.max(1, Math.ceil((state.silencedUntil - nowMs) / 60000))
                    : null;
                return (
                  <div
                    key={fp}
                    className="flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--ink-secondary)]"
                  >
                    <div className="flex flex-wrap items-center gap-2 min-w-0">
                      <StatusLabel
                        tone="neutral"
                        label={state.status === "silenced" ? `静默中 (${remainMin}m)` : "已确认"}
                      />
                      <span className="font-medium text-[var(--ink)]">{alert.title}</span>
                      <span className="font-mono text-[11px] text-[var(--ink-muted)]">
                        {alert.metricValueText}
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() => onRestoreAlert(fp)}
                      className="text-[11px] font-medium text-[var(--accent)] hover:underline cursor-pointer"
                    >
                      恢复告警
                    </button>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* Hardware / Engine Summary Strip */}
      {(target.hardware_info?.summary || target.base_url) && (
        <div className="border-b border-[var(--border)] px-6 py-3 bg-[var(--surface)]">
          <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
            <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5">
              <span className="inline-flex items-center gap-1.5 font-medium text-[var(--ink)]">
                <Cpu className="w-3.5 h-3.5 text-[var(--accent)]" aria-hidden="true" />
                <span>运行实例信息</span>
              </span>
              {target.hardware_info?.summary && (
                <span className="font-mono text-[var(--ink-secondary)]">
                  {target.hardware_info.summary}
                </span>
              )}
              <span className="font-mono text-[var(--ink-muted)] break-all">
                {target.base_url}
              </span>
            </div>
            {chartsPaused && (
              <span className="text-[11px] font-medium text-[var(--warning)]">
                曲线已暂停刷新（服务列表仍保持实时）
              </span>
            )}
          </div>
        </div>
      )}

      {/* Spotlight Full-Width Panel */}
      {spotlightPanel && (
        <div className="border-b border-[var(--border)] bg-[var(--surface-subtle)]/25 p-6">
          <div className="mb-3 flex flex-wrap items-start justify-between gap-3">
            <div>
              <div className="flex items-center gap-2">
                <h3 className="text-sm font-semibold text-[var(--ink)]">{spotlightPanel.title}</h3>
                {alertEval.panelSeverity[spotlightPanel.id] && (
                  <StatusLabel
                    tone={
                      alertEval.panelSeverity[spotlightPanel.id] === "critical"
                        ? "danger"
                        : "warning"
                    }
                    label={
                      alertEval.panelSeverity[spotlightPanel.id] === "critical"
                        ? "严重越线"
                        : "告警越线"
                    }
                  />
                )}
                <span className="text-xs font-medium text-[var(--accent)]">· 大图聚焦</span>
              </div>
              <p className="mt-0.5 font-mono text-[11px] text-[var(--ink-muted)]">
                {spotlightPanel.metricKey}
              </p>
            </div>
            <div className="flex items-center gap-3">
              {spotlightPanel.headline}
              <Button
                variant="secondary"
                size="sm"
                onClick={() => setFocusedPanel(null)}
                aria-label={`退出 ${spotlightPanel.title} 大图聚焦`}
              >
                <Minimize2 className="w-3.5 h-3.5" aria-hidden="true" />
                <span>还原视图</span>
              </Button>
            </div>
          </div>
          {spotlightPanel.renderChart("h-80")}
        </div>
      )}

      {/* 4-Panel Real-Time Chart Grid */}
      <div
        className={cn(
          "grid divide-y divide-[var(--border)]",
          layout === "grid" ? "grid-cols-1 lg:grid-cols-2 lg:divide-x" : "grid-cols-1"
        )}
      >
        {gridPanels.map((panel) => {
          const panelSev = alertEval.panelSeverity[panel.id];
          return (
            <div
              key={panel.id}
              className={cn(
                "p-5",
                panelSev === "critical"
                  ? "bg-[var(--danger-soft)]/15"
                  : panelSev === "warning"
                  ? "bg-[var(--warning-soft)]/15"
                  : ""
              )}
            >
              <div className="mb-3 flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <h3 className="text-xs font-semibold text-[var(--ink)]">{panel.title}</h3>
                    {panelSev && (
                      <StatusLabel
                        tone={panelSev === "critical" ? "danger" : "warning"}
                        label={panelSev === "critical" ? "严重" : "告警"}
                      />
                    )}
                  </div>
                  <p className="mt-0.5 truncate font-mono text-[11px] text-[var(--ink-muted)]">
                    {panel.metricKey}
                  </p>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  {panel.headline}
                  <Button
                    variant="ghost"
                    size="icon"
                    onClick={() => setFocusedPanel(panel.id)}
                    aria-label={`放大查看 ${panel.title}`}
                    title="放大为全宽大图"
                    className="min-h-7 min-w-7 p-1"
                  >
                    <Maximize2 className="w-3.5 h-3.5" aria-hidden="true" />
                  </Button>
                </div>
              </div>
              {panel.renderChart(layout === "wide" ? "h-72" : "h-56")}
            </div>
          );
        })}
      </div>

      {/* Recent Anomaly Events Timeline */}
      {alertEval.timeline.length > 0 && (
        <div className="border-t border-[var(--border)]">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] bg-[var(--surface-subtle)]/40 px-6 py-3">
            <div className="flex items-center gap-2">
              <BellRing className="w-3.5 h-3.5 text-[var(--warning)]" aria-hidden="true" />
              <h3 className="text-xs font-semibold text-[var(--ink)]">
                近期异常检测记录（最近 {alertEval.timeline.length} 条）
              </h3>
            </div>
            <span className="text-[11px] text-[var(--ink-muted)]">
              基于当前时序缓存实时检测
            </span>
          </div>
          <div className="divide-y divide-[var(--border)]">
            {alertEval.timeline.slice(0, 5).map((ev) => (
              <button
                key={ev.id}
                type="button"
                onClick={() => setFocusedPanel(ev.panelId)}
                className="w-full flex flex-wrap items-center justify-between gap-3 px-6 py-2.5 text-left text-xs transition-colors hover:bg-[var(--surface-subtle)]/60 cursor-pointer"
              >
                <div className="flex items-center gap-3 min-w-0">
                  <span className="font-mono text-[11px] text-[var(--ink-muted)] tabular-nums shrink-0">
                    {ev.timeLabel}
                  </span>
                  <StatusLabel
                    tone={ev.severity === "critical" ? "danger" : "warning"}
                    label={
                      ev.active
                        ? ev.severity === "critical"
                          ? "活跃·严重"
                          : "活跃·告警"
                        : "历史越线"
                    }
                  />
                  <span className="text-[var(--ink)] truncate">{ev.summary}</span>
                </div>
                <span className="text-[11px] font-medium text-[var(--accent)] shrink-0">
                  查看对应图表 →
                </span>
              </button>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
