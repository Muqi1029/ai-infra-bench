import * as React from "react";
import {
  Activity,
  AlertCircle,
  BellRing,
  CheckCircle2,
  ExternalLink,
  Play,
  Search,
  Server,
  Trash2,
  X,
} from "lucide-react";
import type { LiveTarget, TelemetryPoint } from "../types";
import { serviceInfo, serviceStatus } from "../lib/telemetry";
import { cn, fmtAgeSeconds, fmtNum, fmtTimestamp } from "../lib/utils";
import {
  evaluateTargetAlerts,
  partitionAlertsByState,
  type AlertRuleConfig,
  type AlertStateMap,
  type TelemetryAlert,
} from "../lib/anomalyDetection";
import {
  buildMonitorCommand,
  buildRegisterCurlCommand,
} from "../lib/podRegisterCmd";
import { ServiceConnection, type RegisterService } from "../components/ServiceConnection";
import { PrometheusDashboard } from "../components/PrometheusDashboard";
import { Button } from "../components/ui/button";
import { Card } from "../components/ui/card";
import { CopyButton } from "../components/ui/copy-button";
import { Input, Label } from "../components/ui/input";
import { SegmentedControl, StatusLabel } from "../components/ui/primitives";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "../components/ui/sheet";

interface MonitorViewProps {
  targets: LiveTarget[];
  loading: boolean;
  error: string | null;
  onRetry: () => void;
  selectedLabel: string | null;
  onSelectLabel: (label: string | null) => void;
  onJumpToBench: (label: string) => void;
  onRequestDeregister: (label: string) => void;
  onRegisterManual: RegisterService;
  onOpenCliSheet: () => void;
  registerSheetOpen: boolean;
  onRegisterSheetChange: (open: boolean) => void;
  alertRules: AlertRuleConfig;
  onAlertRulesChange: (next: AlertRuleConfig) => void;
  alertStates: AlertStateMap;
  onAckAlert: (alert: TelemetryAlert) => void;
  onSilenceAlert: (alert: TelemetryAlert, durationMin: number) => void;
  onRestoreAlert: (fingerprint: string) => void;
  studioDomain: string;
  onStudioDomainChange: (next: string) => void;
  grafanaBaseUrl: string | null;
}

export function MonitorView({
  targets,
  loading,
  error,
  onRetry,
  selectedLabel,
  onSelectLabel,
  onJumpToBench,
  onRequestDeregister,
  onRegisterManual,
  onOpenCliSheet,
  registerSheetOpen,
  onRegisterSheetChange,
  alertRules,
  onAlertRulesChange,
  alertStates,
  onAckAlert,
  onSilenceAlert,
  onRestoreAlert,
  studioDomain,
  onStudioDomainChange,
  grafanaBaseUrl,
}: MonitorViewProps) {
  const [search, setSearch] = React.useState("");
  const [filterMode, setFilterMode] = React.useState<"all" | "attention">("all");
  const [clusterFilter, setClusterFilter] = React.useState<string>("__all__");
  const [detailLabel, setDetailLabel] = React.useState<string | null>(null);
  const [addedMsg, setAddedMsg] = React.useState("");
  const [chartsPaused, setChartsPaused] = React.useState(false);
  const [cliEngine, setCliEngine] = React.useState<"SGLang" | "vLLM">("SGLang");
  const [now, setNow] = React.useState(Date.now);

  const frozenSeriesRef = React.useRef<Record<string, TelemetryPoint[]>>({});

  React.useEffect(() => {
    if (targets.length === 0) return;
    const timer = window.setInterval(() => setNow(Date.now()), 5000);
    return () => window.clearInterval(timer);
  }, [targets.length]);

  React.useEffect(() => {
    if (chartsPaused) {
      const snap: Record<string, TelemetryPoint[]> = {};
      for (const t of targets) {
        snap[t.label] = t.series ? [...t.series] : t.latest ? [t.latest] : [];
      }
      frozenSeriesRef.current = snap;
    }
  }, [chartsPaused]); // Snapshot only when pausing toggles on

  const enriched = React.useMemo(
    () =>
      targets.map((target) => {
        const info = serviceInfo(target);
        const status = serviceStatus(target, now);
        const alerts = evaluateTargetAlerts(target, alertRules, now);
        const partitioned = partitionAlertsByState(alerts.activeAlerts, alertStates, now);
        const latest = status.sampled ? target.latest || target.series?.at(-1) : undefined;
        return { target, info, status, alerts, partitioned, latest };
      }),
    [targets, alertRules, alertStates, now]
  );

  const clusters = React.useMemo(
    () => Array.from(new Set(enriched.map((r) => r.info.cluster).filter(Boolean))).sort(),
    [enriched]
  );

  const allActiveAlerts = React.useMemo(
    () => enriched.flatMap((r) => r.partitioned.unhandledAlerts),
    [enriched]
  );

  const attentionCount = enriched.filter(
    (r) => r.status.attention || r.partitioned.unhandledAlerts.length > 0
  ).length;
  const totalTps = enriched.reduce(
    (sum, r) => sum + (r.latest?.gen_throughput_tps || 0),
    0
  );
  const kvEntries = enriched.filter((r) => r.latest?.kv_cache_pct != null);
  const avgKvCache =
    kvEntries.length > 0
      ? kvEntries.reduce((sum, r) => sum + (r.latest?.kv_cache_pct || 0), 0) / kvEntries.length
      : 0;
  const totalRunningReqs = enriched.reduce(
    (sum, r) => sum + (r.latest?.running_reqs || 0),
    0
  );

  const filtered = React.useMemo(() => {
    const q = search.trim().toLowerCase();
    return enriched.filter(({ target, info, status, partitioned }) => {
      if (
        filterMode === "attention" &&
        !status.attention &&
        partitioned.unhandledAlerts.length === 0
      ) {
        return false;
      }
      if (clusterFilter !== "__all__" && info.cluster !== clusterFilter) return false;
      if (!q) return true;
      return [target.label, target.base_url, target.session_name, info.model, info.revision, info.cluster]
        .some((v) => v?.toLowerCase().includes(q));
    });
  }, [enriched, search, filterMode, clusterFilter]);

  const activeRecord = selectedLabel
    ? enriched.find((r) => r.target.label === selectedLabel) || null
    : null;
  const detailRecord = detailLabel
    ? enriched.find((r) => r.target.label === detailLabel) || null
    : null;

  const openMonitorDetail = (label: string) => {
    onSelectLabel(label);
    if (typeof window !== "undefined") window.scrollTo(0, 0);
  };

  const handleRowKey = (event: React.KeyboardEvent<HTMLButtonElement>, index: number) => {
    const next =
      event.key === "ArrowDown" ? index + 1 : event.key === "ArrowUp" ? index - 1 : null;
    if (next == null || !filtered[next]) return;
    event.preventDefault();
    const table = event.currentTarget.closest("table");
    table?.querySelectorAll<HTMLButtonElement>(".service-pick")[next]?.focus();
  };

  const handleConnected = (url: string) => {
    onRegisterSheetChange(false);
    setAddedMsg(url);
    setFilterMode("all");
    setSearch("");
    setClusterFilter("__all__");
  };

  const wrapCmd = buildMonitorCommand({
    studioUrl: studioDomain,
    engine: cliEngine,
    cluster: "gpu",
  });
  const curlCmd = buildRegisterCurlCommand({
    studioUrl: studioDomain,
    cluster: "gpu",
  });

  return (
    <div className="flex flex-col gap-6">
      {error && (
        <div
          role="alert"
          className="flex flex-wrap items-center gap-3 rounded-xl border border-[var(--danger)]/30 bg-[var(--danger-soft)] px-4 py-3 text-xs text-[var(--danger)]"
        >
          <AlertCircle className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span className="min-w-0 flex-1">未能更新服务列表：{error}</span>
          <Button size="sm" onClick={onRetry} loading={loading}>
            重试
          </Button>
        </div>
      )}

      {addedMsg && (
        <div
          role="status"
          className="flex items-center gap-3 rounded-xl border border-[var(--nominal)]/30 bg-[var(--nominal-soft)] px-4 py-2.5 text-xs text-[var(--nominal)]"
        >
          <CheckCircle2 className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span className="min-w-0 flex-1">已接入服务 {addedMsg}</span>
          <Button
            size="icon"
            variant="ghost"
            aria-label="关闭接入提示"
            onClick={() => setAddedMsg("")}
            className="min-h-7 min-w-7 p-1"
          >
            <X className="w-3.5 h-3.5" aria-hidden="true" />
          </Button>
        </div>
      )}

      {activeRecord ? (
        <PrometheusDashboard
          target={activeRecord.target}
          status={activeRecord.status}
          alertRules={alertRules}
          onAlertRulesChange={onAlertRulesChange}
          alertStates={alertStates}
          onAckAlert={onAckAlert}
          onSilenceAlert={onSilenceAlert}
          onRestoreAlert={onRestoreAlert}
          chartsPaused={chartsPaused}
          frozenSeries={frozenSeriesRef.current[activeRecord.target.label]}
          onBackToList={() => {
            onSelectLabel(null);
            if (typeof window !== "undefined") window.scrollTo(0, 0);
          }}
          onTogglePause={() => setChartsPaused((v) => !v)}
          onOpenDetail={() => setDetailLabel(activeRecord.target.label)}
          onJumpToLaunch={() => onJumpToBench(activeRecord.target.label)}
        />
      ) : targets.length === 0 && !error ? (
        loading ? (
          <Card className="p-6" aria-busy="true" role="status">
            <span className="sr-only">正在加载服务</span>
            <div className="flex flex-col gap-4 motion-safe:animate-pulse" aria-hidden="true">
              <div className="h-6 w-40 rounded bg-[var(--surface-subtle)]" />
              {[1, 2, 3].map((i) => (
                <div key={i} className="h-12 rounded-xl bg-[var(--surface-subtle)]" />
              ))}
            </div>
          </Card>
        ) : (
          <ServiceConnection
            first
            onRegister={onRegisterManual}
            onOpenCli={() => onRegisterSheetChange(true)}
            onConnected={handleConnected}
          />
        )
      ) : (
        <>
          {/* 4-Column KPI Strip */}
          <section
            aria-label="集群实时概览"
            className="grid grid-cols-2 lg:grid-cols-4 divide-y lg:divide-y-0 lg:divide-x divide-[var(--border)] rounded-2xl studio-card overflow-hidden"
          >
            <div className="px-6 py-5">
              <div className="text-xs font-medium text-[var(--ink-muted)]">在线服务</div>
              <div className="mt-2 flex items-baseline gap-2.5">
                <span className="font-mono text-2xl font-semibold tracking-tight tabular-nums text-[var(--ink)]">
                  {targets.length}
                </span>
                <span className="text-xs text-[var(--ink-muted)] tabular-nums">
                  {clusters.length > 0 ? `${clusters.length} 集群` : "已注册目标"}
                </span>
              </div>
            </div>
            <div className="px-6 py-5">
              <div className="text-xs font-medium text-[var(--ink-muted)]">聚合生成吞吐</div>
              <div className="mt-2 flex items-baseline gap-1.5">
                <span className="font-mono text-2xl font-semibold tracking-tight tabular-nums text-[var(--ink)]">
                  {fmtNum(totalTps, 0)}
                </span>
                <span className="text-xs text-[var(--ink-muted)]">tok/s</span>
              </div>
            </div>
            <div className="px-6 py-5">
              <div className="text-xs font-medium text-[var(--ink-muted)]">平均 KV Cache 占用</div>
              <div className="mt-2 flex items-baseline gap-2.5">
                <span className="font-mono text-2xl font-semibold tracking-tight tabular-nums text-[var(--ink)]">
                  {kvEntries.length > 0 ? `${fmtNum(avgKvCache, 1)}%` : "—"}
                </span>
                <span className="text-xs text-[var(--ink-muted)] tabular-nums">
                  {totalRunningReqs} 运行并发
                </span>
              </div>
            </div>
            <div className="px-6 py-5">
              <div className="text-xs font-medium text-[var(--ink-muted)]">活跃异常告警</div>
              <div className="mt-2 flex items-baseline gap-2.5">
                <span
                  className={cn(
                    "font-mono text-2xl font-semibold tracking-tight tabular-nums",
                    allActiveAlerts.some((a) => a.severity === "critical")
                      ? "text-[var(--danger)]"
                      : allActiveAlerts.length > 0
                      ? "text-[var(--warning)]"
                      : "text-[var(--nominal)]"
                  )}
                >
                  {allActiveAlerts.length}
                </span>
                <span className="text-xs text-[var(--ink-muted)]">
                  {allActiveAlerts.length > 0
                    ? `${attentionCount} 个服务需关注`
                    : "全部指标正常"}
                </span>
              </div>
            </div>
          </section>

          {/* Active Alerts Strip */}
          {allActiveAlerts.length > 0 && (
            <section aria-label="活跃异常告警" className="rounded-2xl studio-card px-6 py-4">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                <div className="inline-flex items-center gap-2 text-xs font-semibold text-[var(--ink)]">
                  <BellRing className="w-4 h-4 text-[var(--warning)]" aria-hidden="true" />
                  <span>实时异常告警（{allActiveAlerts.length} 项）</span>
                </div>
                <span className="text-[11px] text-[var(--ink-muted)]">
                  点击告警直接进入该服务的实时监控与异常检测详情
                </span>
              </div>
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-2">
                {allActiveAlerts.slice(0, 4).map((alert) => {
                  const isCrit = alert.severity === "critical";
                  return (
                    <button
                      key={alert.id}
                      type="button"
                      onClick={() => openMonitorDetail(alert.serviceLabel)}
                      className="flex items-center justify-between gap-3 rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)]/55 px-4 py-2.5 text-left text-xs transition-colors hover:bg-[var(--surface-subtle)] cursor-pointer"
                    >
                      <div className="min-w-0 flex items-center gap-2">
                        <StatusLabel
                          tone={isCrit ? "danger" : "warning"}
                          label={isCrit ? "严重" : "告警"}
                        />
                        <span className="font-mono font-semibold text-[var(--ink)] truncate">
                          {alert.serviceLabel}
                        </span>
                        <span className="text-[var(--ink-secondary)] truncate">{alert.title}</span>
                      </div>
                      <span
                        className={cn(
                          "font-mono font-semibold tabular-nums shrink-0",
                          isCrit ? "text-[var(--danger)]" : "text-[var(--warning)]"
                        )}
                      >
                        {alert.metricValueText}
                      </span>
                    </button>
                  );
                })}
              </div>
            </section>
          )}

          {/* Services Table */}
          <section className="rounded-2xl studio-card overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border)] px-6 py-4">
              <div className="flex items-center gap-3">
                <h1 className="font-display text-sm font-semibold text-[var(--ink)]">推理服务列表</h1>
                <span className="text-xs text-[var(--ink-muted)] hidden md:inline">
                  点击服务进入实时曲线与异常检测
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-2.5">
                <div className="relative">
                  <Search
                    className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--ink-muted)]"
                    aria-hidden="true"
                  />
                  <input
                    type="search"
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    placeholder="搜索服务、模型、集群或地址..."
                    aria-label="搜索监控服务"
                    className="h-8 w-56 rounded-[10px] border border-[var(--border-strong)] bg-[var(--surface)] pl-8 pr-3 text-xs text-[var(--ink)] placeholder:text-[var(--ink-muted)] focus:border-[var(--accent)] focus:outline-none"
                  />
                </div>
                {clusters.length > 0 && (
                  <select
                    aria-label="按集群筛选服务"
                    value={clusterFilter}
                    onChange={(e) => setClusterFilter(e.target.value)}
                    className="h-8 rounded-[10px] border border-[var(--border-strong)] bg-[var(--surface)] px-2.5 text-xs text-[var(--ink)] focus:border-[var(--accent)] focus:outline-none cursor-pointer"
                  >
                    <option value="__all__">全部集群 ({clusters.length})</option>
                    {clusters.map((c) => (
                      <option key={c} value={c}>
                        集群: {c}
                      </option>
                    ))}
                  </select>
                )}
                <SegmentedControl
                  ariaLabel="服务健康筛选"
                  value={filterMode}
                  onChange={setFilterMode}
                  options={[
                    { value: "all", label: "全部", count: targets.length },
                    { value: "attention", label: "需关注", count: attentionCount },
                  ]}
                />
              </div>
            </div>

            {filtered.length === 0 ? (
              <div className="flex flex-col items-center justify-center px-6 py-12 text-center">
                <Server
                  className="h-8 w-8 text-[var(--ink-muted)]/60"
                  strokeWidth={1.5}
                  aria-hidden="true"
                />
                <p className="mt-3 text-sm font-medium text-[var(--ink)]">
                  没有符合当前筛选条件的服务
                </p>
                <Button
                  variant="secondary"
                  size="sm"
                  className="mt-4"
                  onClick={() => {
                    setSearch("");
                    setFilterMode("all");
                    setClusterFilter("__all__");
                  }}
                >
                  重置筛选
                </Button>
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-sm">
                  <thead>
                    <tr className="border-b border-[var(--border)] bg-[var(--surface-subtle)]/45 text-xs font-medium text-[var(--ink-muted)]">
                      <th scope="col" className="py-3 pl-6 pr-3 whitespace-nowrap">服务名称 / 地址</th>
                      <th scope="col" className="py-3 px-3 whitespace-nowrap">模型 / 版本</th>
                      <th scope="col" className="py-3 px-3 whitespace-nowrap">状态 / 采样</th>
                      <th scope="col" className="py-3 px-3 text-right whitespace-nowrap">生成吞吐</th>
                      <th scope="col" className="py-3 px-3 text-right whitespace-nowrap">KV Cache</th>
                      <th scope="col" className="py-3 px-3 text-right whitespace-nowrap">运行 / 排队</th>
                      <th scope="col" className="py-3 pl-3 pr-6 text-right whitespace-nowrap">操作</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border)]">
                    {filtered.map(({ target, info, status, latest, partitioned }, idx) => {
                      const tone =
                        partitioned.unhandledCriticalCount > 0 ||
                        target.inference_reachable === false ||
                        status.stale
                          ? "danger"
                          : partitioned.unhandledWarningCount > 0 || status.attention
                          ? "warning"
                          : status.sampled
                          ? "nominal"
                          : "neutral";
                      const kv = latest?.kv_cache_pct;
                      return (
                        <tr
                          key={target.label}
                          onClick={() => openMonitorDetail(target.label)}
                          className="transition-colors cursor-pointer hover:bg-[var(--surface-subtle)]/65"
                        >
                          <td className="py-3.5 pl-6 pr-3">
                            <button
                              type="button"
                              onKeyDown={(e) => handleRowKey(e, idx)}
                              onClick={(e) => {
                                e.stopPropagation();
                                openMonitorDetail(target.label);
                              }}
                              className="service-pick text-left cursor-pointer focus-visible:outline-none"
                            >
                              <div className="font-mono text-xs font-semibold text-[var(--ink)] hover:text-[var(--accent)] transition-colors whitespace-nowrap">
                                {target.label}
                              </div>
                            </button>
                            <div className="mt-0.5 font-mono text-[11px] text-[var(--ink-muted)] max-w-[220px] truncate">
                              {target.base_url}
                            </div>
                          </td>
                          <td className="py-3.5 px-3 text-xs text-[var(--ink-secondary)]">
                            <div className="font-medium text-[var(--ink)] max-w-[200px] truncate">
                              {info.model || "模型未识别"}
                            </div>
                            <div className="mt-0.5 text-[11px] text-[var(--ink-muted)] max-w-[200px] truncate">
                              {[info.revision, info.cluster].filter(Boolean).join(" · ") || "—"}
                            </div>
                          </td>
                          <td className="py-3.5 px-3 whitespace-nowrap">
                            <StatusLabel tone={tone} label={status.inference} />
                            <div className="mt-0.5 font-mono text-[11px] text-[var(--ink-muted)]">
                              {target.mode === "push" ? "Push" : "Pull"} · {status.sample}
                            </div>
                          </td>
                          <td className="py-3.5 px-3 text-right font-mono text-xs font-semibold tabular-nums text-[var(--ink)] whitespace-nowrap">
                            {latest?.gen_throughput_tps != null ? (
                              <>
                                {fmtNum(latest.gen_throughput_tps, 1)}{" "}
                                <span className="font-normal text-[var(--ink-muted)]">tok/s</span>
                              </>
                            ) : (
                              "—"
                            )}
                          </td>
                          <td
                            className={cn(
                              "py-3.5 px-3 text-right font-mono text-xs font-medium tabular-nums whitespace-nowrap",
                              kv != null && kv >= alertRules.kvCacheCritPct
                                ? "text-[var(--danger)]"
                                : kv != null && kv >= alertRules.kvCacheWarnPct
                                ? "text-[var(--warning)]"
                                : "text-[var(--ink)]"
                            )}
                          >
                            {kv != null ? `${fmtNum(kv, 1)}%` : "—"}
                          </td>
                          <td className="py-3.5 px-3 text-right font-mono text-xs tabular-nums text-[var(--ink-secondary)] whitespace-nowrap">
                            {latest?.running_reqs ?? "—"} /{" "}
                            <span
                              className={
                                (latest?.waiting_reqs ?? 0) >= alertRules.waitingQueueWarn
                                  ? "text-[var(--warning)] font-semibold"
                                  : ""
                              }
                            >
                              {latest?.waiting_reqs ?? "—"}
                            </span>
                            {(latest?.retracted_reqs ?? 0) > 0 && (
                              <div className="mt-0.5 text-[10.5px] font-semibold text-[var(--danger)]">
                                驱逐 {latest?.retracted_reqs}
                              </div>
                            )}
                          </td>
                          <td
                            className="py-3.5 pl-3 pr-6 text-right whitespace-nowrap"
                            onClick={(e) => e.stopPropagation()}
                          >
                            <div className="inline-flex items-center gap-1">
                              <Button
                                variant="ghost"
                                size="sm"
                                onClick={() => openMonitorDetail(target.label)}
                                aria-label={`进入 ${target.label} 实时监控`}
                              >
                                <Activity className="w-3.5 h-3.5" aria-hidden="true" />
                                <span>监控</span>
                              </Button>
                              <Button
                                variant="ghost"
                                size="sm"
                                onClick={() => onJumpToBench(target.label)}
                                aria-label={`对 ${target.label} 发起压测`}
                              >
                                <span>测试</span>
                              </Button>
                              <Button
                                variant="ghost"
                                size="sm"
                                onClick={() => setDetailLabel(target.label)}
                                aria-label={`查看 ${target.label} 详情`}
                              >
                                <span>详情</span>
                              </Button>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </>
      )}

      {/* Service Detail SlideOver */}
      <Sheet open={Boolean(detailRecord)} onOpenChange={(open) => { if (!open) setDetailLabel(null); }}>
        {detailRecord && (
          <SheetContent className="max-w-xl">
            <SheetHeader>
              <SheetTitle>服务详情与启动参数</SheetTitle>
              <SheetDescription>{detailRecord.target.label}</SheetDescription>
            </SheetHeader>
            <div className="min-h-0 flex-1 overflow-y-auto px-7 py-6 flex flex-col gap-6">
              <dl className="grid grid-cols-[110px_1fr] gap-y-3 text-sm">
                <dt className="text-[var(--ink-muted)]">推理接口</dt>
                <dd>
                  <StatusLabel
                    tone={
                      detailRecord.target.inference_reachable === false || detailRecord.status.stale
                        ? "danger"
                        : detailRecord.status.attention
                        ? "warning"
                        : "nominal"
                    }
                    label={detailRecord.status.inference}
                  />
                </dd>
                <dt className="text-[var(--ink-muted)]">服务地址</dt>
                <dd className="font-mono text-xs break-all text-[var(--ink)]">
                  {detailRecord.target.base_url}
                </dd>
                <dt className="text-[var(--ink-muted)]">接入方式</dt>
                <dd>{detailRecord.target.mode === "push" ? "Push 推送" : "Pull 拉取"}</dd>
                <dt className="text-[var(--ink-muted)]">模型与版本</dt>
                <dd>
                  {[detailRecord.info.model || "未识别", detailRecord.info.revision]
                    .filter(Boolean)
                    .join(" · ")}
                </dd>
                <dt className="text-[var(--ink-muted)]">引擎</dt>
                <dd>
                  {[
                    detailRecord.target.server_info?.engine,
                    detailRecord.target.server_info?.version,
                  ]
                    .filter(Boolean)
                    .join(" ") || "—"}
                </dd>
                <dt className="text-[var(--ink-muted)]">硬件</dt>
                <dd>{detailRecord.target.hardware_info?.summary || "—"}</dd>
                <dt className="text-[var(--ink-muted)]">最近采样</dt>
                <dd className="tabular-nums">
                  {detailRecord.status.sampled
                    ? `${fmtTimestamp(detailRecord.target.last_sample_at)}（${fmtAgeSeconds(detailRecord.status.age)}）`
                    : "暂无指标"}
                </dd>
              </dl>

              {detailRecord.target.server_info?.launch_command && (
                <div>
                  <div className="mb-2 flex items-center justify-between">
                    <h3 className="text-xs font-semibold text-[var(--ink)]">启动命令</h3>
                    <CopyButton
                      label="复制命令"
                      getText={() => detailRecord.target.server_info?.launch_command || ""}
                    />
                  </div>
                  <pre className="rounded-xl border border-[var(--border)] bg-[var(--code-bg)] p-3.5 font-mono text-xs leading-relaxed whitespace-pre-wrap break-all text-[var(--code-ink)]">
                    {detailRecord.target.server_info.launch_command}
                  </pre>
                </div>
              )}

              {Object.keys(detailRecord.target.server_info?.server_args || {}).length > 0 && (
                <div>
                  <h3 className="mb-2 text-xs font-semibold text-[var(--ink)]">
                    引擎启动参数 (server_args)
                  </h3>
                  <pre className="rounded-xl border border-[var(--border)] bg-[var(--code-bg)] p-3.5 font-mono text-xs leading-relaxed overflow-x-auto text-[var(--code-ink)]">
                    {JSON.stringify(detailRecord.target.server_info?.server_args, null, 2)}
                  </pre>
                </div>
              )}

              {grafanaBaseUrl && (
                <Button asChild variant="secondary" size="sm" className="self-start">
                  <a
                    target="_blank"
                    rel="noopener noreferrer"
                    href={`${grafanaBaseUrl}/d/sglang-dashboard/sglang-overview?orgId=1&var-aib_target=${encodeURIComponent(
                      detailRecord.target.label
                    )}&refresh=5s`}
                  >
                    在 Grafana 中查看
                    <ExternalLink className="w-3.5 h-3.5" aria-hidden="true" />
                  </a>
                </Button>
              )}
            </div>
            <div className="flex items-center justify-between gap-2 border-t border-[var(--border)] px-7 py-4">
              <Button
                variant="danger"
                onClick={() => {
                  const lbl = detailRecord.target.label;
                  setDetailLabel(null);
                  onRequestDeregister(lbl);
                }}
              >
                <Trash2 className="w-4 h-4" aria-hidden="true" />
                注销监控
              </Button>
              <Button
                variant="primary"
                onClick={() => {
                  const lbl = detailRecord.target.label;
                  setDetailLabel(null);
                  onJumpToBench(lbl);
                }}
              >
                <Play className="w-4 h-4" aria-hidden="true" />
                发起测试
              </Button>
            </div>
          </SheetContent>
        )}
      </Sheet>

      {/* Register Service Sheet (real POST /api/register + CLI helper) */}
      <Sheet open={registerSheetOpen} onOpenChange={onRegisterSheetChange}>
        <SheetContent className="max-w-xl">
          <SheetHeader>
            <SheetTitle>接入推理服务</SheetTitle>
            <SheetDescription>
              填写 Studio 可访问的 HTTP(S) 服务地址进行注册，或复制 Pod 自动注册命令在 GPU 节点启动。
            </SheetDescription>
          </SheetHeader>
          <div className="min-h-0 flex-1 overflow-y-auto px-7 py-6 flex flex-col gap-6">
            <ServiceConnection
              onRegister={onRegisterManual}
              onOpenCli={() => {
                onRegisterSheetChange(false);
                onOpenCliSheet();
              }}
              onConnected={handleConnected}
            />

            <div className="border-t border-[var(--border)] pt-5 flex flex-col gap-4">
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="reg-studio-domain">AIB Studio 服务地址（用于生成启动命令）</Label>
                <Input
                  id="reg-studio-domain"
                  value={studioDomain}
                  onChange={(e) => onStudioDomainChange(e.target.value)}
                  placeholder="http://127.0.0.1:9091"
                  className="font-mono text-xs"
                />
              </div>

              <div>
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-[var(--ink)]">
                    Pod 自动注册命令（推荐）
                  </span>
                  <div className="flex items-center gap-2">
                    <SegmentedControl
                      ariaLabel="推理引擎模板"
                      value={cliEngine}
                      onChange={setCliEngine}
                      options={[
                        { value: "SGLang", label: "SGLang" },
                        { value: "vLLM", label: "vLLM" },
                      ]}
                    />
                    <CopyButton label="复制" getText={() => wrapCmd} />
                  </div>
                </div>
                <pre className="rounded-xl border border-[var(--border)] bg-[var(--code-bg)] p-3.5 font-mono text-[11.5px] leading-relaxed overflow-x-auto whitespace-pre-wrap break-all text-[var(--code-ink)]">
                  {wrapCmd}
                </pre>
              </div>

              <div>
                <div className="mb-2 flex items-center justify-between">
                  <span className="text-xs font-semibold text-[var(--ink)]">
                    HTTP 注册接口示例 (POST /api/register)
                  </span>
                  <CopyButton label="复制 curl" getText={() => curlCmd} />
                </div>
                <pre className="rounded-xl border border-[var(--border)] bg-[var(--code-bg)] p-3.5 font-mono text-[11.5px] leading-relaxed overflow-x-auto text-[var(--code-ink)]">
                  {curlCmd}
                </pre>
              </div>
            </div>
          </div>
        </SheetContent>
      </Sheet>
    </div>
  );
}
