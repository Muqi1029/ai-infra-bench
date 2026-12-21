import * as React from "react";
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  GitCompareArrows,
  Play,
  RefreshCw,
  TrendingUp,
  Upload,
  XCircle,
} from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { CompareStat, ServiceSession, TrendGroup, TrendResponse } from "../types";
import { fetchTrend } from "../lib/api";
import { LATENCY_METRIC_META, type LatencyMetricKey } from "../lib/cliReport";
import { cn, fmtNum, fmtTimestamp, shortId } from "../lib/utils";
import { Button } from "../components/ui/button";
import { Card, CardDescription, CardHeader, CardTitle } from "../components/ui/card";
import { EmptyState } from "../components/ui/empty-state";
import { Input, Label } from "../components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "../components/ui/select";
import { Badge } from "../components/ui/badge";
import { SegmentedControl } from "../components/ui/primitives";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "../components/ui/sheet";
import { PlotMetricsFrame } from "../components/PlotMetricsFrame";

interface TrendViewProps {
  sessions: ServiceSession[];
  sessionsLoading: boolean;
  onJumpToComparePair: (
    baseSessionId: string,
    candSessionId: string,
    baseJobId?: string | null,
    candJobId?: string | null
  ) => void;
  onJumpToLaunch: () => void;
  onOpenImportResults: () => void;
}

const ALL_MODELS = "__all_models__";

function computeServerArgsDiffLabels(
  prevSess: ServiceSession | undefined,
  curSess: ServiceSession | undefined
): string[] {
  if (!prevSess || !curSess) return [];
  const prevArgs: Record<string, unknown> = {
    ...((prevSess.server_info?.server_args as Record<string, unknown>) || {}),
  };
  const curArgs: Record<string, unknown> = {
    ...((curSess.server_info?.server_args as Record<string, unknown>) || {}),
  };
  const ignore = new Set(["model_path", "served_model_name", "enable_metrics", "enable_cache_report"]);
  const keys = Array.from(new Set([...Object.keys(prevArgs), ...Object.keys(curArgs)])).sort();
  const diffs: string[] = [];
  for (const k of keys) {
    if (ignore.has(k)) continue;
    const pv = prevArgs[k];
    const cv = curArgs[k];
    if (JSON.stringify(pv) !== JSON.stringify(cv)) {
      diffs.push(`${k}: ${pv ?? "—"} → ${cv ?? "—"}`);
    }
  }
  return diffs;
}

export function TrendView({
  sessions,
  sessionsLoading,
  onJumpToComparePair,
  onJumpToLaunch,
  onOpenImportResults,
}: TrendViewProps) {
  const sessionsWithData = React.useMemo(
    () => sessions.filter((s) => (s.bench_count || 0) > 0 || (s.eval_count || 0) > 0),
    [sessions]
  );

  // Group sessions by model to auto-build optimization timelines
  const modelGroups = React.useMemo(() => {
    const map = new Map<string, ServiceSession[]>();
    for (const s of sessionsWithData) {
      const key = (s.model || "未命名模型").trim();
      const arr = map.get(key) || [];
      arr.push(s);
      map.set(key, arr);
    }
    return Array.from(map.entries())
      .map(([model, list]) => ({
        model,
        sessions: [...list].sort((a, b) => (a.started_at || 0) - (b.started_at || 0)),
      }))
      .sort((a, b) => b.sessions.length - a.sessions.length);
  }, [sessionsWithData]);

  const [selectedModel, setSelectedModel] = React.useState<string>("");
  const [selectedIds, setSelectedIds] = React.useState<string[]>([]);
  const [baselineId, setBaselineId] = React.useState<string>("");
  const [statKey, setStatKey] = React.useState<CompareStat>("p95");
  const [latencyMetric, setLatencyMetric] = React.useState<LatencyMetricKey>("ttft");
  const [maxDropPct, setMaxDropPct] = React.useState<string>("5");
  const [maxTtftPct, setMaxTtftPct] = React.useState<string>("15");
  const [maxAccDropPp, setMaxAccDropPp] = React.useState<string>("1");
  const [gpuPrice, setGpuPrice] = React.useState<string>("");
  const [currency, setCurrency] = React.useState<string>("CNY");
  const [debouncedParams, setDebouncedParams] = React.useState({
    maxDropPct: "5",
    maxTtftPct: "15",
    maxAccDropPp: "1",
    gpuPrice: "",
    currency: "CNY",
  });
  const [activeGroupId, setActiveGroupId] = React.useState<string>("");

  React.useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebouncedParams({
        maxDropPct,
        maxTtftPct,
        maxAccDropPp,
        gpuPrice,
        currency,
      });
    }, 260);
    return () => window.clearTimeout(timer);
  }, [maxDropPct, maxTtftPct, maxAccDropPp, gpuPrice, currency]);

  const [trendData, setTrendData] = React.useState<TrendResponse | null>(null);
  const [loading, setLoading] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);
  const [plotOpen, setPlotOpen] = React.useState(false);

  // Auto-pick the model with the most recorded sessions on initial arrival
  React.useEffect(() => {
    if (selectedModel) return;
    if (modelGroups.length > 0) {
      const defaultGroup = modelGroups[0];
      setSelectedModel(defaultGroup.model);
      const ids = defaultGroup.sessions.slice(-10).map((s) => s.session_id);
      setSelectedIds(ids);
      const pinned = defaultGroup.sessions.find((s) => s.is_baseline && ids.includes(s.session_id));
      setBaselineId(pinned?.session_id || ids[0] || "");
    }
  }, [modelGroups, selectedModel]);

  const visibleSessions = React.useMemo(() => {
    if (!selectedModel || selectedModel === ALL_MODELS) {
      return [...sessionsWithData].sort((a, b) => (a.started_at || 0) - (b.started_at || 0));
    }
    return modelGroups.find((g) => g.model === selectedModel)?.sessions || [];
  }, [selectedModel, sessionsWithData, modelGroups]);

  const sessionById = React.useMemo(() => {
    const m = new Map<string, ServiceSession>();
    for (const s of sessions) m.set(s.session_id, s);
    return m;
  }, [sessions]);

  const handleSelectModel = (modelKey: string) => {
    setSelectedModel(modelKey);
    const list =
      modelKey === ALL_MODELS
        ? [...sessionsWithData].sort((a, b) => (a.started_at || 0) - (b.started_at || 0))
        : modelGroups.find((g) => g.model === modelKey)?.sessions || [];
    const ids = list.slice(-10).map((s) => s.session_id);
    setSelectedIds(ids);
    const pinned = list.find((s) => s.is_baseline && ids.includes(s.session_id));
    setBaselineId(pinned?.session_id || ids[0] || "");
    setActiveGroupId("");
  };

  const toggleSession = (sid: string) => {
    setSelectedIds((prev) => {
      const next = prev.includes(sid) ? prev.filter((id) => id !== sid) : [...prev, sid];
      if (baselineId && !next.includes(baselineId)) {
        setBaselineId(next[0] || "");
      } else if (!baselineId && next.length > 0) {
        setBaselineId(next[0]);
      }
      return next;
    });
  };

  const loadTrend = React.useCallback(
    async (signal?: AbortSignal) => {
      if (selectedIds.length < 2) {
        setTrendData(null);
        setError(null);
        return;
      }
      setLoading(true);
      setError(null);
      try {
        const parseOpt = (raw: string) => {
          const t = raw.trim();
          if (!t) return null;
          const n = Number(t);
          return Number.isFinite(n) && n >= 0 ? n : null;
        };
        const res = await fetchTrend(
          {
            sessions: selectedIds,
            baseline: baselineId || selectedIds[0],
            sort_by: "time",
            compare_mode: "both",
            stat: statKey,
            max_throughput_drop_pct: parseOpt(debouncedParams.maxDropPct),
            max_ttft_increase_pct: parseOpt(debouncedParams.maxTtftPct),
            max_accuracy_drop_pp: parseOpt(debouncedParams.maxAccDropPp),
            gpu_price_per_hour: parseOpt(debouncedParams.gpuPrice),
            currency: debouncedParams.currency.trim() || "CNY",
          },
          signal
        );
        setTrendData(res);
        setActiveGroupId((prev) => {
          if (prev && res.groups.some((g) => g.group_id === prev)) return prev;
          const firstPerf = res.groups.find((g) => g.kind === "performance");
          return firstPerf?.group_id || res.groups[0]?.group_id || "";
        });
      } catch (err: any) {
        if (err?.name === "AbortError") return;
        setError(err?.message || "加载多版本趋势失败");
      } finally {
        setLoading(false);
      }
    },
    [selectedIds, baselineId, statKey, debouncedParams]
  );

  React.useEffect(() => {
    const ctrl = new AbortController();
    void loadTrend(ctrl.signal);
    return () => ctrl.abort();
  }, [loadTrend]);

  const activeGroup: TrendGroup | null = React.useMemo(() => {
    if (!trendData?.groups?.length) return null;
    return (
      trendData.groups.find((g) => g.group_id === activeGroupId) ||
      trendData.groups.find((g) => g.kind === "performance") ||
      trendData.groups[0]
    );
  }, [trendData, activeGroupId]);

  const accuracyGroup: TrendGroup | null = React.useMemo(() => {
    if (!trendData?.groups?.length) return null;
    return trendData.groups.find((g) => g.kind !== "performance") || null;
  }, [trendData]);

  const chartPoints = React.useMemo(() => {
    if (!activeGroup) return [];
    const accBySession = new Map<string, number>();
    if (accuracyGroup) {
      for (const p of accuracyGroup.points || []) {
        if (p.session_id && typeof p.metrics?.accuracy === "number") {
          accBySession.set(p.session_id, Number((p.metrics.accuracy * 100).toFixed(2)));
        }
      }
    }
    return (activeGroup.points || []).map((pt) => {
      const activeLatency =
        latencyMetric === "ttft"
          ? pt.metrics?.ttft_ms ?? null
          : latencyMetric === "tpot"
          ? pt.metrics?.tpot_ms ?? null
          : latencyMetric === "itl"
          ? pt.metrics?.itl_ms ?? null
          : pt.metrics?.latency_ms ?? null;
      return {
        label: pt.display_label || pt.version_label,
        sessionId: pt.session_id || "",
        tps: pt.metrics?.output_throughput_tps ?? null,
        tpsPerGpu: pt.efficiency?.throughput_per_gpu_tps ?? null,
        activeLatency,
        accuracy:
          typeof pt.metrics?.accuracy === "number"
            ? Number((pt.metrics.accuracy * 100).toFixed(2))
            : pt.session_id
            ? accBySession.get(pt.session_id) ?? null
            : null,
      };
    });
  }, [activeGroup, accuracyGroup, latencyMetric]);

  // Empty state
  if (!sessionsLoading && sessionsWithData.length === 0) {
    return (
      <EmptyState
        icon={TrendingUp}
        title="暂无可追踪的优化版本记录"
        description="发起至少 2 个不同版本的压测/评测，或导入离线 aib run 结果目录后，即可在此一屏查看吞吐、延迟与正确性的多版本演进曲线。"
        className="rounded-[12px] border border-dashed border-[var(--control-border)] bg-[var(--surface)]"
      >
        <div className="flex flex-wrap items-center gap-2">
          <Button type="button" variant="primary" size="sm" onClick={onJumpToLaunch}>
            <Play className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
            <span>发起测试</span>
          </Button>
          <Button type="button" variant="secondary" size="sm" onClick={onOpenImportResults}>
            <Upload className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
            <span>导入离线结果</span>
          </Button>
        </div>
      </EmptyState>
    );
  }

  const firstPt = activeGroup?.points?.find((p) => p.present);
  const lastPt = activeGroup?.points
    ? [...activeGroup.points].reverse().find((p) => p.present)
    : undefined;
  const totalTpsGainPct =
    firstPt?.metrics?.output_throughput_tps &&
    lastPt?.metrics?.output_throughput_tps &&
    firstPt.metrics.output_throughput_tps > 0
      ? ((lastPt.metrics.output_throughput_tps - firstPt.metrics.output_throughput_tps) /
          firstPt.metrics.output_throughput_tps) *
        100
      : null;

  return (
    <div className="flex flex-col gap-5">
      {/* Header & Model / Version Selection Strip */}
      <Card className="divide-y divide-[var(--border)]">
        <CardHeader>
          <div>
            <CardTitle className="inline-flex items-center gap-2">
              <TrendingUp className="w-4 h-4 text-[var(--brand)]" strokeWidth={1.75} aria-hidden="true" />
              <span>优化进度与多版本趋势</span>
            </CardTitle>
            <CardDescription>
              按模型自动聚合历史版本，追踪 SGLang 调优过程中的吞吐、延迟、准确率变化与相邻配置 Diff
            </CardDescription>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Button type="button" variant="secondary" size="sm" onClick={onOpenImportResults}>
              <Upload className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
              <span>导入离线结果</span>
            </Button>
            <Button
              type="button"
              variant="secondary"
              size="sm"
              disabled={selectedIds.length < 2}
              onClick={() => setPlotOpen(true)}
            >
              <BarChart3 className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
              <span>plot-metrics 多版本对比</span>
            </Button>
            <Button
              type="button"
              variant="primary"
              size="sm"
              loading={loading}
              disabled={selectedIds.length < 2}
              onClick={() => void loadTrend()}
            >
              <RefreshCw className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
              <span>刷新趋势</span>
            </Button>
          </div>
        </CardHeader>

        {/* Model Selector Pills */}
        <div className="px-5 py-3 flex flex-wrap items-center gap-2 text-xs">
          <span className="font-semibold text-[var(--text-sec)]">模型实验线：</span>
          {modelGroups.map((g) => {
            const active = selectedModel === g.model;
            return (
              <button
                key={g.model}
                type="button"
                aria-pressed={active}
                onClick={() => handleSelectModel(g.model)}
                className={cn(
                  "px-2.5 py-1 rounded-[7px] border text-xs font-semibold tabular-mono cursor-pointer transition-colors",
                  active
                    ? "border-[var(--brand)] bg-[var(--brand-soft)] text-[var(--brand)]"
                    : "border-[var(--control-border)] bg-[var(--control-bg)] text-[var(--text-sec)] hover:border-[var(--control-border-hover)]"
                )}
              >
                {g.model} ({g.sessions.length})
              </button>
            );
          })}
          {modelGroups.length > 1 && (
            <button
              type="button"
              aria-pressed={selectedModel === ALL_MODELS}
              onClick={() => handleSelectModel(ALL_MODELS)}
              className={cn(
                "px-2.5 py-1 rounded-[7px] border text-xs font-semibold cursor-pointer transition-colors",
                selectedModel === ALL_MODELS
                  ? "border-[var(--brand)] bg-[var(--brand-soft)] text-[var(--brand)]"
                  : "border-[var(--control-border)] bg-[var(--control-bg)] text-[var(--text-sec)]"
              )}
            >
              全部模型 ({sessionsWithData.length})
            </button>
          )}
        </div>

        {/* Version Inclusion Chips + Controls */}
        <div className="px-5 py-3 flex flex-col gap-3 bg-[var(--surface-subtle)]/45">
          <div className="flex flex-wrap items-center gap-1.5 text-xs">
            <span className="font-semibold text-[var(--text-sec)] mr-1">
              纳入版本 ({selectedIds.length}/{visibleSessions.length})：
            </span>
            {visibleSessions.map((s) => {
              const checked = selectedIds.includes(s.session_id);
              const label = s.revision || s.name || shortId(s.session_id, 10);
              return (
                <button
                  key={s.session_id}
                  type="button"
                  aria-pressed={checked}
                  onClick={() => toggleSession(s.session_id)}
                  className={cn(
                    "inline-flex items-center gap-1 px-2 py-1 rounded-[6px] border text-[11px] tabular-mono cursor-pointer transition-colors",
                    checked
                      ? "border-[var(--brand)] bg-[var(--surface)] text-[var(--text)] font-semibold"
                      : "border-[var(--border)] bg-transparent text-[var(--text-muted)] opacity-75 hover:opacity-100"
                  )}
                >
                  <span>{label}</span>
                  {s.is_baseline && (
                    <span className="text-[10px] text-[var(--brand)]">★</span>
                  )}
                </button>
              );
            })}
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 items-end text-xs">
            <div className="flex flex-col gap-1">
              <Label htmlFor="trend-base-sel" className="text-[11px]">对比基线</Label>
              <Select value={baselineId || selectedIds[0] || ""} onValueChange={setBaselineId}>
                <SelectTrigger id="trend-base-sel" className="h-8 text-xs tabular-mono">
                  <SelectValue placeholder="选择基线" />
                </SelectTrigger>
                <SelectContent>
                  {selectedIds.map((sid) => {
                    const s = sessionById.get(sid);
                    return (
                      <SelectItem key={sid} value={sid} className="text-xs tabular-mono">
                        {s?.revision || s?.name || shortId(sid, 12)}
                      </SelectItem>
                    );
                  })}
                </SelectContent>
              </Select>
            </div>

            <div className="flex flex-col gap-1">
              <Label htmlFor="trend-stat-sel" className="text-[11px]">延迟口径</Label>
              <Select value={statKey} onValueChange={(v) => setStatKey(v as CompareStat)}>
                <SelectTrigger id="trend-stat-sel" className="h-8 text-xs tabular-mono">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="p95">P95</SelectItem>
                  <SelectItem value="p50">P50</SelectItem>
                  <SelectItem value="p99">P99</SelectItem>
                  <SelectItem value="mean">Mean</SelectItem>
                </SelectContent>
              </Select>
            </div>

            <div className="flex flex-col gap-1">
              <Label htmlFor="trend-drop-pct" className="text-[11px]">吞吐降幅门禁 (%)</Label>
              <Input
                id="trend-drop-pct"
                value={maxDropPct}
                onChange={(e) => setMaxDropPct(e.target.value)}
                placeholder="如 5"
                className="h-8 text-xs tabular-mono"
              />
            </div>

            <div className="flex flex-col gap-1">
              <Label htmlFor="trend-ttft-pct" className="text-[11px]">TTFT 升高门禁 (%)</Label>
              <Input
                id="trend-ttft-pct"
                value={maxTtftPct}
                onChange={(e) => setMaxTtftPct(e.target.value)}
                placeholder="如 15"
                className="h-8 text-xs tabular-mono"
              />
            </div>

            <div className="flex flex-col gap-1">
              <Label htmlFor="trend-acc-pp" className="text-[11px]">准确率降幅门禁 (pp)</Label>
              <Input
                id="trend-acc-pp"
                value={maxAccDropPp}
                onChange={(e) => setMaxAccDropPp(e.target.value)}
                placeholder="如 1"
                className="h-8 text-xs tabular-mono"
              />
            </div>

            <div className="flex flex-col gap-1">
              <Label htmlFor="trend-gpu-price" className="text-[11px]">单卡小时价 ({currency})</Label>
              <div className="flex gap-1">
                <Input
                  id="trend-gpu-price"
                  value={gpuPrice}
                  onChange={(e) => setGpuPrice(e.target.value)}
                  placeholder="可选"
                  className="h-8 text-xs tabular-mono flex-1"
                />
                <Input
                  aria-label="币种"
                  value={currency}
                  onChange={(e) => setCurrency(e.target.value)}
                  className="h-8 w-14 text-xs tabular-mono"
                />
              </div>
            </div>
          </div>
        </div>
      </Card>

      {selectedIds.length < 2 && (
        <div className="rounded-[12px] border border-dashed border-[var(--control-border)] bg-[var(--surface)] px-5 py-8 text-center text-xs text-[var(--text-muted)]">
          当前仅选中 {selectedIds.length} 个会话，请至少勾选 2 个版本会话以查看优化趋势。
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="rounded-[10px] border border-[var(--crimson)]/40 bg-[var(--crimson-soft)] px-4 py-3 text-xs text-[var(--crimson)]"
        >
          {error}
        </div>
      )}

      {trendData && activeGroup && (
        <>
          {/* KPI Evolution Summary + First Regression Alert */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            <Card className="p-4 flex flex-col gap-1">
              <span className="text-[11px] font-semibold text-[var(--text-muted)]">趋势判定</span>
              <div className="flex items-center gap-2">
                {trendData.verdict === "pass" ? (
                  <Badge tone="success">
                    <CheckCircle2 className="w-3.5 h-3.5" strokeWidth={2} aria-hidden="true" />
                    <span>全部达标</span>
                  </Badge>
                ) : trendData.verdict === "fail" ? (
                  <Badge tone="danger">
                    <XCircle className="w-3.5 h-3.5" strokeWidth={2} aria-hidden="true" />
                    <span>检出退化</span>
                  </Badge>
                ) : (
                  <Badge tone="warning">
                    <AlertTriangle className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                    <span>{trendData.verdict === "incomplete" ? "存在缺项/不可比" : "仅观察"}</span>
                  </Badge>
                )}
                <span className="text-xs tabular-mono text-[var(--text-sec)]">
                  {trendData.versions.length} 版本 · {trendData.groups.length} 负载组
                </span>
              </div>
            </Card>

            <Card className="p-4 flex flex-col gap-1">
              <span className="text-[11px] font-semibold text-[var(--text-muted)]">
                累计吞吐优化（首版 → 最新）
              </span>
              <div className="flex items-baseline gap-2 tabular-mono">
                <span className="text-lg font-bold text-[var(--text)]">
                  {lastPt?.metrics?.output_throughput_tps != null
                    ? `${fmtNum(lastPt.metrics.output_throughput_tps, 1)} tok/s`
                    : "—"}
                </span>
                {totalTpsGainPct != null && (
                  <span
                    className={cn(
                      "text-xs font-semibold",
                      totalTpsGainPct >= 0 ? "text-[var(--emerald)]" : "text-[var(--crimson)]"
                    )}
                  >
                    {totalTpsGainPct > 0 ? "+" : ""}
                    {totalTpsGainPct.toFixed(1)}%
                  </span>
                )}
              </div>
            </Card>

            <Card className="p-4 flex flex-col gap-1">
              <span className="text-[11px] font-semibold text-[var(--text-muted)]">
                最新延迟（{statKey.toUpperCase()}）
              </span>
              <div className="tabular-mono text-sm font-bold text-[var(--text)]">
                TTFT {lastPt?.metrics?.ttft_ms != null ? `${fmtNum(lastPt.metrics.ttft_ms, 1)} ms` : "—"} · TPOT{" "}
                {lastPt?.metrics?.tpot_ms != null ? `${fmtNum(lastPt.metrics.tpot_ms, 2)} ms` : "—"}
              </div>
            </Card>

            <Card className="p-4 flex flex-col gap-1">
              <span className="text-[11px] font-semibold text-[var(--text-muted)]">首次触发退化定位</span>
              {trendData.first_regression ? (
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-bold text-[var(--crimson)] tabular-mono">
                    {trendData.first_regression.candidate_version_label}
                  </span>
                  {trendData.first_regression.baseline_session_id &&
                    trendData.first_regression.candidate_session_id && (
                      <Button
                        type="button"
                        variant="secondary"
                        size="sm"
                        onClick={() =>
                          onJumpToComparePair(
                            trendData.first_regression!.baseline_session_id!,
                            trendData.first_regression!.candidate_session_id!,
                            trendData.first_regression!.baseline_job_id,
                            trendData.first_regression!.candidate_job_id
                          )
                        }
                      >
                        <GitCompareArrows className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
                        <span>定位 A/B</span>
                      </Button>
                    )}
                </div>
              ) : (
                <span className="text-xs font-semibold text-[var(--emerald)]">未发现退化拐点</span>
              )}
            </Card>
          </div>

          {/* Workload Group Tabs when multiple workloads exist */}
          {trendData.groups.length > 1 && (
            <div className="flex flex-wrap items-center gap-1.5 text-xs">
              <span className="font-semibold text-[var(--text-sec)]">切换负载组：</span>
              {trendData.groups.map((g) => (
                <button
                  key={g.group_id}
                  type="button"
                  aria-pressed={activeGroup.group_id === g.group_id}
                  onClick={() => setActiveGroupId(g.group_id)}
                  className={cn(
                    "px-2.5 py-1 rounded-[7px] border tabular-mono text-xs cursor-pointer transition-colors",
                    activeGroup.group_id === g.group_id
                      ? "border-[var(--brand)] bg-[var(--brand-soft)] text-[var(--brand)] font-semibold"
                      : "border-[var(--control-border)] bg-[var(--control-bg)] text-[var(--text-sec)]"
                  )}
                >
                  {g.workload_label || g.load_key} ({g.kind})
                </button>
              ))}
            </div>
          )}

          {/* Dual Widescreen Recharts */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <Card className="p-4 flex flex-col gap-2">
              <div className="flex items-center justify-between">
                <h3 className="text-[13px] font-bold m-0 text-[var(--text)]">
                  吞吐与每卡效率演进（{activeGroup.workload_label || activeGroup.load_key}）
                </h3>
                <span className="text-[11px] text-[var(--text-muted)] tabular-mono">tok/s</span>
              </div>
              <div className="h-[250px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={chartPoints} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                    <XAxis dataKey="label" tick={{ fontSize: 11, fill: "var(--text-muted)" }} />
                    <YAxis tick={{ fontSize: 11, fill: "var(--text-muted)" }} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "var(--surface)",
                        border: "1px solid var(--border)",
                        borderRadius: "8px",
                        fontSize: "12px",
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    <Line
                      type="monotone"
                      dataKey="tps"
                      name="总输出吞吐 (tok/s)"
                      stroke="var(--brand)"
                      strokeWidth={2.2}
                      dot={{ r: 4 }}
                      connectNulls
                    />
                    <Line
                      type="monotone"
                      dataKey="tpsPerGpu"
                      name="每卡吞吐 (tok/s/GPU)"
                      stroke="var(--emerald)"
                      strokeWidth={1.8}
                      strokeDasharray="4 3"
                      dot={{ r: 3 }}
                      connectNulls
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card className="p-5 flex flex-col gap-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="font-display text-sm font-semibold m-0 text-[var(--ink)]">
                  {LATENCY_METRIC_META[latencyMetric].label} ({statKey.toUpperCase()}) 与准确率演进
                </h3>
                <SegmentedControl
                  ariaLabel="趋势延迟指标"
                  value={latencyMetric}
                  onChange={setLatencyMetric}
                  options={[
                    { value: "ttft", label: "TTFT" },
                    { value: "tpot", label: "TPOT" },
                    { value: "itl", label: "ITL" },
                    { value: "e2e", label: "E2E" },
                  ]}
                />
              </div>
              <div className="h-[250px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={chartPoints} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" vertical={false} />
                    <XAxis dataKey="label" tick={{ fontSize: 11, fill: "var(--ink-muted)" }} tickLine={false} axisLine={false} />
                    <YAxis yAxisId="ms" tick={{ fontSize: 11, fill: "var(--ink-muted)" }} tickLine={false} axisLine={false} unit="ms" />
                    <YAxis
                      yAxisId="pct"
                      orientation="right"
                      domain={[0, 100]}
                      tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                      tickLine={false}
                      axisLine={false}
                      unit="%"
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "var(--surface)",
                        border: "1px solid var(--border)",
                        borderRadius: "10px",
                        fontSize: "12px",
                        color: "var(--ink)",
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    <Line
                      yAxisId="ms"
                      type="monotone"
                      dataKey="activeLatency"
                      name={`${LATENCY_METRIC_META[latencyMetric].shortLabel} ${statKey.toUpperCase()} (ms)`}
                      stroke="var(--chart-secondary)"
                      strokeWidth={2.2}
                      dot={{ r: 3.5 }}
                      connectNulls
                    />
                    <Line
                      yAxisId="pct"
                      type="monotone"
                      dataKey="accuracy"
                      name="准确率 (%)"
                      stroke="var(--warning)"
                      strokeWidth={2}
                      strokeDasharray="4 4"
                      dot={{ r: 3 }}
                      connectNulls
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Card>
          </div>

          {/* Version Timeline + SGLang Config Diff Table */}
          <Card className="overflow-hidden">
            <CardHeader>
              <div>
                <CardTitle className="text-[14px]">版本优化台账与 SGLang 参数变更</CardTitle>
                <CardDescription>
                  展示每一版相对上一版的 SGLang 参数变化，点击右侧可直接进入精确 A/B 对比
                </CardDescription>
              </div>
            </CardHeader>
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-xs tabular-nums">
                <thead className="bg-[var(--surface-subtle)] text-[var(--text-muted)] text-[11px] uppercase border-y border-[var(--border)]">
                  <tr>
                    <th scope="col" className="py-2.5 px-4 text-left font-semibold">版本 / 时间</th>
                    <th scope="col" className="py-2.5 px-3 text-right font-semibold">输出吞吐</th>
                    <th scope="col" className="py-2.5 px-3 text-right font-semibold">TTFT / TPOT</th>
                    <th scope="col" className="py-2.5 px-3 text-right font-semibold">准确率</th>
                    <th scope="col" className="py-2.5 px-3 text-left font-semibold">相对上一版 SGLang 参数变更</th>
                    <th scope="col" className="py-2.5 px-3 text-center font-semibold">门禁</th>
                    <th scope="col" className="py-2.5 px-4 text-right font-semibold">操作</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border)]">
                  {activeGroup.points.map((pt, idx) => {
                    const curSess = pt.session_id ? sessionById.get(pt.session_id) : undefined;
                    const prevPt = idx > 0 ? activeGroup.points[idx - 1] : undefined;
                    const prevSess = prevPt?.session_id ? sessionById.get(prevPt.session_id) : undefined;
                    const argDiffs = computeServerArgsDiffLabels(prevSess, curSess);
                    const baseSid =
                      pt.vs_baseline?.jump?.baseline_session_id ||
                      baselineId ||
                      activeGroup.points[0]?.session_id ||
                      null;

                    return (
                      <tr key={`${pt.version_id}-${idx}`} className="hover:bg-[var(--surface-subtle)]/50">
                        <td className="py-2.5 px-4">
                          <div className="flex items-center gap-1.5">
                            <span className="font-semibold text-[var(--text)] tabular-mono">
                              {pt.display_label || pt.version_label}
                            </span>
                            {pt.is_baseline && <Badge tone="brand">基线</Badge>}
                          </div>
                          <div className="text-[11px] text-[var(--text-muted)] tabular-mono">
                            {curSess?.started_at ? fmtTimestamp(curSess.started_at) : "—"}
                            {curSess?.notes ? ` · ${curSess.notes}` : ""}
                          </div>
                        </td>
                        <td className="py-2.5 px-3 text-right tabular-mono font-semibold">
                          {pt.metrics?.output_throughput_tps != null
                            ? `${fmtNum(pt.metrics.output_throughput_tps, 1)} tok/s`
                            : "—"}
                          {pt.efficiency?.cost_per_1m_output_tokens != null && (
                            <div className="text-[10.5px] font-normal text-[var(--text-muted)]">
                              {fmtNum(pt.efficiency.cost_per_1m_output_tokens, 3)} {pt.efficiency.currency}/1M
                            </div>
                          )}
                        </td>
                        <td className="py-2.5 px-3 text-right tabular-mono">
                          {pt.metrics?.ttft_ms != null ? `${fmtNum(pt.metrics.ttft_ms, 1)} ms` : "—"} /{" "}
                          {pt.metrics?.tpot_ms != null ? `${fmtNum(pt.metrics.tpot_ms, 2)} ms` : "—"}
                        </td>
                        <td className="py-2.5 px-3 text-right tabular-mono">
                          {pt.metrics?.accuracy != null ? `${(pt.metrics.accuracy * 100).toFixed(2)}%` : "—"}
                        </td>
                        <td className="py-2.5 px-3">
                          {idx === 0 ? (
                            <span className="text-[var(--text-muted)]">起点版本</span>
                          ) : argDiffs.length > 0 ? (
                            <div className="flex flex-wrap gap-1">
                              {argDiffs.slice(0, 4).map((d) => (
                                <Badge key={d} tone="neutral" className="tabular-mono text-[10.5px] font-normal">
                                  {d}
                                </Badge>
                              ))}
                              {argDiffs.length > 4 && (
                                <span className="text-[10.5px] text-[var(--text-muted)]">
                                  +{argDiffs.length - 4} 项
                                </span>
                              )}
                            </div>
                          ) : (
                            <span className="text-[var(--text-muted)]">参数无变化或未采集</span>
                          )}
                        </td>
                        <td className="py-2.5 px-3 text-center">
                          {pt.gap ? (
                            <Badge tone="warning">缺项</Badge>
                          ) : pt.passed === false || pt.verdict === "fail" ? (
                            <Badge tone="danger">未通过</Badge>
                          ) : pt.passed === true || pt.verdict === "pass" ? (
                            <Badge tone="success">通过</Badge>
                          ) : (
                            <Badge tone="neutral">观察</Badge>
                          )}
                        </td>
                        <td className="py-2.5 px-4 text-right">
                          <div className="inline-flex items-center gap-1">
                            {baseSid && pt.session_id && baseSid !== pt.session_id && (
                              <Button
                                type="button"
                                variant="secondary"
                                size="sm"
                                className="min-h-[26px] px-2 text-[11px]"
                                onClick={() =>
                                  onJumpToComparePair(
                                    baseSid,
                                    pt.session_id!,
                                    pt.vs_baseline?.jump?.baseline_job_id,
                                    pt.vs_baseline?.jump?.candidate_job_id
                                  )
                                }
                              >
                                对比基线
                              </Button>
                            )}
                            {prevPt?.session_id && pt.session_id && prevPt.session_id !== pt.session_id && (
                              <Button
                                type="button"
                                variant="ghost"
                                size="sm"
                                className="min-h-[26px] px-2 text-[11px]"
                                onClick={() => onJumpToComparePair(prevPt.session_id!, pt.session_id!)}
                              >
                                对比上版
                              </Button>
                            )}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </Card>
        </>
      )}

      {/* Multi-session PlotMetrics Drawer */}
      <Sheet open={plotOpen} onOpenChange={setPlotOpen}>
        <SheetContent className="sm:max-w-[92vw]">
          <SheetHeader>
            <SheetTitle>多版本 plot-metrics 交互对比</SheetTitle>
            <SheetDescription>已选 {selectedIds.length} 个会话的吞吐-延迟 Pareto 曲线与负载扫频</SheetDescription>
          </SheetHeader>
          <div className="p-4">
            {plotOpen && selectedIds.length >= 2 && (
              <PlotMetricsFrame
                sessionIds={selectedIds}
                baselineSessionId={baselineId || selectedIds[0]}
                stat={statKey}
              />
            )}
          </div>
        </SheetContent>
      </Sheet>
    </div>
  );
}
