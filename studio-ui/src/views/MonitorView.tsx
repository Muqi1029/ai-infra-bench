import * as React from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  Cpu,
  ExternalLink,
  Play,
  Plus,
  Radio,
  Search,
  Server,
  Terminal,
  Trash2,
  UploadCloud,
  WifiOff,
  XCircle,
} from "lucide-react";
import type { LiveTarget } from "../types";
import { parseCustomHeaders, type CustomHeaderRow } from "../lib/launchForm";
import { cn, fmtAgeSeconds, fmtNum } from "../lib/utils";
import { BackendAuthHeadersEditor } from "../components/BackendAuthHeadersEditor";
import { Button } from "../components/ui/button";
import { Card, CardDescription, CardHeader, CardTitle } from "../components/ui/card";
import { EmptyState } from "../components/ui/empty-state";
import { Input, Label } from "../components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "../components/ui/select";
import { Badge } from "../components/ui/badge";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

interface MonitorViewProps {
  targets: LiveTarget[];
  loading: boolean;
  error: string | null;
  onRetry: () => void;
  focusedTarget: string | null;
  onSelectTarget: (label: string) => void;
  onJumpToBench: (label: string) => void;
  onRequestDeregister: (label: string) => void;
  onRegisterManual: (
    url: string,
    labels: string[],
    revision?: string,
    apiKey?: string,
    headers?: Record<string, string>
  ) => Promise<void>;
  onOpenCliSheet: () => void;
  grafanaBaseUrl: string | null;
}

const ALL_FILTER = "__all__";

export function MonitorView({
  targets,
  loading,
  error,
  onRetry,
  focusedTarget,
  onSelectTarget,
  onJumpToBench,
  onRequestDeregister,
  onRegisterManual,
  onOpenCliSheet,
  grafanaBaseUrl,
}: MonitorViewProps) {
  const [regExpanded, setRegExpanded] = React.useState(false);
  const [regUrl, setRegUrl] = React.useState("");
  const [regRevision, setRegRevision] = React.useState("");
  const [regLabels, setRegLabels] = React.useState("");
  const [regApiKey, setRegApiKey] = React.useState("");
  const [regHeaders, setRegHeaders] = React.useState<CustomHeaderRow[]>([]);
  const [regHeaderError, setRegHeaderError] = React.useState<string | undefined>(undefined);
  const [regBusy, setRegBusy] = React.useState(false);
  const [regFeedback, setRegFeedback] = React.useState<{ ok: boolean; msg: string } | null>(null);
  const urlInputRef = React.useRef<HTMLInputElement>(null);

  // Filters (S07)
  const [searchQ, setSearchQ] = React.useState("");
  const [modelFilter, setModelFilter] = React.useState(ALL_FILTER);
  const [revFilter, setRevFilter] = React.useState(ALL_FILTER);
  const [clusterFilter, setClusterFilter] = React.useState(ALL_FILTER);

  // Collapse registration form by default when services exist; expand when DB has 0 online services.
  const showRegisterForm = targets.length === 0 || regExpanded;

  const filterOptions = React.useMemo(() => {
    const models = new Set<string>();
    const revs = new Set<string>();
    const clusters = new Set<string>();
    for (const t of targets) {
      const m = t.model || t.labels?.model || t.server_info?.model;
      if (m) models.add(m);
      const r = t.revision || t.labels?.revision;
      if (r) revs.add(r);
      const c = t.labels?.cluster || t.labels?.env;
      if (c) clusters.add(c);
    }
    return {
      models: [...models].sort(),
      revs: [...revs].sort(),
      clusters: [...clusters].sort(),
    };
  }, [targets]);

  const filteredTargets = React.useMemo(() => {
    const ql = searchQ.trim().toLowerCase();
    return targets.filter((t) => {
      const m = t.model || t.labels?.model || t.server_info?.model || "";
      const r = t.revision || t.labels?.revision || "";
      const c = t.labels?.cluster || t.labels?.env || "";
      if (modelFilter !== ALL_FILTER && m !== modelFilter) return false;
      if (revFilter !== ALL_FILTER && r !== revFilter) return false;
      if (clusterFilter !== ALL_FILTER && c !== clusterFilter) return false;
      if (ql) {
        const hay = `${t.label} ${t.session_name || ""} ${t.base_url} ${m} ${r} ${c}`.toLowerCase();
        if (!hay.includes(ql)) return false;
      }
      return true;
    });
  }, [targets, modelFilter, revFilter, clusterFilter, searchQ]);

  const activeTarget = React.useMemo(() => {
    if (!filteredTargets.length) return null;
    return filteredTargets.find((t) => t.label === focusedTarget) || filteredTargets[0];
  }, [filteredTargets, focusedTarget]);

  const chartData = React.useMemo(() => {
    if (!activeTarget?.series?.length) return [];
    const pts = activeTarget.series;
    const tLast = pts[pts.length - 1]?.ts || 0;
    return pts.map((p) => ({
      relSec: Math.round((p.ts || 0) - tLast),
      tps: p.gen_throughput_tps != null ? Number(p.gen_throughput_tps) : null,
      kvPct: p.kv_cache_pct != null ? Number(p.kv_cache_pct) : null,
      hitPct: p.cache_hit_pct != null ? Number(p.cache_hit_pct) : null,
      runWait: `${p.running_reqs ?? 0} / ${p.waiting_reqs ?? 0}`,
    }));
  }, [activeTarget]);

  const srvArgsInfo = React.useMemo(() => {
    if (!activeTarget) return { text: "", isCode: false };
    const args = activeTarget.server_info?.server_args || {};
    const pairs = Object.entries(args)
      .slice(0, 6)
      .map(([k, v]) => `${k}=${String(v)}`);
    if (pairs.length > 0) return { text: pairs.join(" · "), isCode: true };
    if (activeTarget.server_info?.launch_command) {
      return { text: activeTarget.server_info.launch_command, isCode: true };
    }
    return { text: "等待服务端启动参数信息", isCode: false };
  }, [activeTarget]);

  const handleManualSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = regUrl.trim();
    if (!trimmed) {
      setRegFeedback({ ok: false, msg: "请填写推理服务 Backend URL" });
      urlInputRef.current?.focus();
      return;
    }
    const parsedHdrs = parseCustomHeaders(regHeaders);
    if (!parsedHdrs.ok) {
      setRegHeaderError(parsedHdrs.error);
      setRegFeedback({ ok: false, msg: parsedHdrs.error });
      return;
    }
    setRegHeaderError(undefined);
    setRegBusy(true);
    setRegFeedback(null);
    try {
      const parsedLabels = regLabels
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const hdrs = Object.keys(parsedHdrs.headers).length ? parsedHdrs.headers : undefined;
      await onRegisterManual(
        trimmed,
        parsedLabels,
        regRevision.trim() || undefined,
        regApiKey.trim() || undefined,
        hdrs
      );
      setRegUrl("");
      setRegRevision("");
      setRegApiKey("");
      setRegHeaders([]);
      setRegFeedback({ ok: true, msg: `已接入服务 ${trimmed}` });
    } catch (err: any) {
      setRegFeedback({ ok: false, msg: `注册失败: ${err?.message || "请求异常"}` });
    } finally {
      setRegBusy(false);
    }
  };

  const hasActiveFilters =
    searchQ.trim() !== "" ||
    modelFilter !== ALL_FILTER ||
    revFilter !== ALL_FILTER ||
    clusterFilter !== ALL_FILTER;

  return (
    <div className="flex flex-col gap-5">
      {/* Workspace Header + Collapsible Registration Bar */}
      <Card className="divide-y divide-[var(--border)]">
        <CardHeader>
          <div>
            <CardTitle>服务监控与可用性</CardTitle>
            <CardDescription>
              区分连接模式、遥测新鲜度与推理接口可达性；注销监控不会删除已归档历史记录
            </CardDescription>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {targets.length > 0 && (
              <Button
                variant="secondary"
                size="sm"
                onClick={() => setRegExpanded((prev) => !prev)}
                aria-expanded={showRegisterForm}
              >
                <Plus className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                <span>手动接入服务</span>
                {showRegisterForm ? (
                  <ChevronUp className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                ) : (
                  <ChevronDown className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                )}
              </Button>
            )}
            <Button variant="secondary" size="sm" onClick={onOpenCliSheet}>
              <Terminal className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
              <span>自动注册命令</span>
            </Button>
          </div>
        </CardHeader>

        {showRegisterForm && (
          <form onSubmit={handleManualSubmit} aria-label="手动注册推理后端" className="px-5 py-3.5">
            <div className="grid grid-cols-1 md:grid-cols-[minmax(220px,1.25fr)_minmax(140px,0.7fr)_minmax(180px,0.9fr)_auto] gap-3 items-end">
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="reg-url-input">推理服务 Backend URL</Label>
                <Input
                  ref={urlInputRef}
                  id="reg-url-input"
                  name="url"
                  type="url"
                  placeholder="http://10.x.x.x:30000"
                  value={regUrl}
                  onChange={(e) => setRegUrl(e.target.value)}
                  autoCorrect="off"
                  autoCapitalize="none"
                  spellCheck={false}
                  className="tabular-mono"
                />
              </div>
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="reg-rev-input">版本标识 (可选)</Label>
                <Input
                  id="reg-rev-input"
                  name="revision"
                  type="text"
                  placeholder="rev-a / v0.4.6"
                  value={regRevision}
                  onChange={(e) => setRegRevision(e.target.value)}
                  autoCorrect="off"
                  autoCapitalize="none"
                  spellCheck={false}
                  className="tabular-mono"
                />
              </div>
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="reg-labels-input">标签 (可选，逗号分隔)</Label>
                <Input
                  id="reg-labels-input"
                  name="labels"
                  type="text"
                  placeholder="cluster=bj,model=qwen3"
                  value={regLabels}
                  onChange={(e) => setRegLabels(e.target.value)}
                  autoCorrect="off"
                  autoCapitalize="none"
                  spellCheck={false}
                  className="tabular-mono"
                />
              </div>
              <Button type="submit" variant="primary" loading={regBusy}>
                <Plus className="w-4 h-4" strokeWidth={1.75} aria-hidden="true" />
                <span>接入服务</span>
              </Button>
            </div>
            <div className="mt-3">
              <BackendAuthHeadersEditor
                apiKey={regApiKey}
                onApiKeyChange={setRegApiKey}
                headers={regHeaders}
                onHeadersChange={(rows) => {
                  setRegHeaders(rows);
                  if (regHeaderError) setRegHeaderError(undefined);
                }}
                error={regHeaderError}
                apiKeyInputId="reg-api-key"
                heading="首次探测鉴权 / 请求 Header (可选，不入库)"
                hint="仅用于首次接入探测模型元数据，不持久化保存"
              />
            </div>
            {regFeedback && (
              <div
                role="status"
                className={cn(
                  "mt-2.5 inline-flex items-center gap-1.5 text-xs font-medium",
                  regFeedback.ok ? "text-[var(--emerald)]" : "text-[var(--crimson)]"
                )}
              >
                {regFeedback.ok ? (
                  <CheckCircle2 className="w-3.5 h-3.5 shrink-0" strokeWidth={1.75} aria-hidden="true" />
                ) : (
                  <XCircle className="w-3.5 h-3.5 shrink-0" strokeWidth={1.75} aria-hidden="true" />
                )}
                <span>{regFeedback.msg}</span>
              </div>
            )}
          </form>
        )}
      </Card>

      {/* Explicit Request Error Banner (distinct from empty DB) */}
      {error && (
        <div
          role="alert"
          className="rounded-[12px] border border-[var(--crimson)] bg-[var(--crimson-soft)] px-4 py-3 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--crimson)]"
        >
          <span className="inline-flex items-center gap-2 font-semibold">
            <XCircle className="w-4 h-4 shrink-0" strokeWidth={1.75} aria-hidden="true" />
            <span>获取在线服务失败：{error}</span>
          </span>
          <Button variant="secondary" size="sm" onClick={onRetry}>
            重试加载
          </Button>
        </div>
      )}

      {/* Fleet Matrix or Empty State */}
      {!error && targets.length === 0 ? (
        <EmptyState
          icon={Server}
          title={loading ? "正在加载在线服务..." : "当前暂无在线注册的推理服务"}
          description="在 GPU 节点启动 SGLang / vLLM 时包裹下方命令即可自动上线，或在上方表单手动填入服务地址："
          className="rounded-[12px] border border-dashed border-[var(--control-border)] bg-[var(--surface)]"
        >
          <div className="mb-4">
            <code className="inline-block max-w-full overflow-x-auto whitespace-nowrap tabular-mono text-xs px-2.5 py-1 rounded-[6px] border border-[var(--border)] bg-[var(--surface-subtle)] text-[var(--text-sec)]">
              aib monitor --server {window.location.origin} -- python3 -m sglang.launch_server ...
            </code>
          </div>
          <div className="flex flex-wrap justify-center gap-2.5">
            <Button variant="primary" size="sm" onClick={onOpenCliSheet}>
              <Terminal className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
              <span>查看自动注册命令</span>
            </Button>
            <Button variant="secondary" size="sm" onClick={() => urlInputRef.current?.focus()}>
              <Plus className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
              <span>手动填写地址</span>
            </Button>
          </div>
        </EmptyState>
      ) : targets.length > 0 ? (
        <>
          <Card className="overflow-hidden">
            {/* Filter Toolbar */}
            <div className="px-5 py-3 border-b border-[var(--border)] flex flex-wrap items-center justify-between gap-3">
              <h3 id="fleet-ledger-heading" className="text-sm font-bold m-0 text-[var(--text)]">
                在线推理服务 ({filteredTargets.length}/{targets.length})
              </h3>
              <div className="flex flex-wrap items-center gap-2">
                <div className="relative min-w-[180px]">
                  <Search
                    className="w-3.5 h-3.5 text-[var(--text-muted)] absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none"
                    strokeWidth={1.75}
                    aria-hidden="true"
                  />
                  <Input
                    aria-label="搜索服务、模型或地址"
                    placeholder="搜索服务 / 模型 / 版本"
                    value={searchQ}
                    onChange={(e) => setSearchQ(e.target.value)}
                    className="min-h-[32px] pl-8 text-xs"
                  />
                </div>
                {filterOptions.models.length > 0 && (
                  <div className="w-36">
                    <Select value={modelFilter} onValueChange={setModelFilter}>
                      <SelectTrigger aria-label="按模型筛选" className="min-h-[32px] text-xs py-1">
                        <SelectValue placeholder="全部模型" />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value={ALL_FILTER}>全部模型</SelectItem>
                        {filterOptions.models.map((m) => (
                          <SelectItem key={m} value={m} className="tabular-mono text-xs">
                            {m}
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  </div>
                )}
                {filterOptions.revs.length > 0 && (
                  <div className="w-32">
                    <Select value={revFilter} onValueChange={setRevFilter}>
                      <SelectTrigger aria-label="按版本筛选" className="min-h-[32px] text-xs py-1">
                        <SelectValue placeholder="全部版本" />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value={ALL_FILTER}>全部版本</SelectItem>
                        {filterOptions.revs.map((r) => (
                          <SelectItem key={r} value={r} className="tabular-mono text-xs">
                            {r}
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  </div>
                )}
                {filterOptions.clusters.length > 0 && (
                  <div className="w-32">
                    <Select value={clusterFilter} onValueChange={setClusterFilter}>
                      <SelectTrigger aria-label="按集群筛选" className="min-h-[32px] text-xs py-1">
                        <SelectValue placeholder="全部集群" />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value={ALL_FILTER}>全部集群</SelectItem>
                        {filterOptions.clusters.map((c) => (
                          <SelectItem key={c} value={c} className="tabular-mono text-xs">
                            {c}
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  </div>
                )}
                {hasActiveFilters && (
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => {
                      setSearchQ("");
                      setModelFilter(ALL_FILTER);
                      setRevFilter(ALL_FILTER);
                      setClusterFilter(ALL_FILTER);
                    }}
                  >
                    清空筛选
                  </Button>
                )}
              </div>
            </div>

            {filteredTargets.length === 0 ? (
              <div className="px-5 py-10 text-center text-xs text-[var(--text-muted)]">
                无匹配筛选条件的在线服务，请放宽筛选条件。
              </div>
            ) : (
              <div
                tabIndex={0}
                role="region"
                aria-labelledby="fleet-ledger-heading"
                className="overflow-x-auto"
              >
                <table className="w-full border-collapse text-[12.5px] tabular-nums whitespace-nowrap">
                  <thead>
                    <tr className="bg-[var(--surface-subtle)] text-[var(--text-muted)] text-[11px] uppercase tracking-wider border-b border-[var(--border)]">
                      <th scope="col" className="py-2.5 pl-4 pr-3 text-left font-semibold">服务与地址</th>
                      <th scope="col" className="py-2.5 px-2.5 text-left font-semibold">模型 / 版本</th>
                      <th scope="col" className="py-2.5 px-2.5 text-left font-semibold">连接 / 遥测 / 可达性</th>
                      <th scope="col" className="py-2.5 px-2.5 text-right font-semibold">生成吞吐</th>
                      <th scope="col" className="py-2.5 px-3 text-left font-semibold min-w-[122px]">KV Cache</th>
                      <th scope="col" className="py-2.5 px-2.5 text-right font-semibold">Run / Wait</th>
                      <th scope="col" className="md:sticky md:right-0 md:z-10 bg-[var(--surface-subtle)] md:shadow-[-1px_0_0_var(--border)] py-2.5 pl-2.5 pr-4 text-right font-semibold">
                        操作
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border)]">
                    {filteredTargets.map((t) => {
                      const lt = t.latest || {};
                      const modelName = t.model || t.labels?.model || t.server_info?.model || "模型未知";
                      const rev = t.revision || t.labels?.revision;
                      const cluster = t.labels?.cluster || t.labels?.env;
                      const freshness = t.telemetry_freshness || (t.last_sample_at ? "fresh" : "none");
                      const hasSample = freshness !== "none";
                      const isStale = freshness === "stale";
                      const kvVal = hasSample && lt.kv_cache_pct != null ? Number(lt.kv_cache_pct) : null;
                      const kvClamped = kvVal != null ? Math.min(100, Math.max(0, kvVal)) : 0;
                      const kvBarColor =
                        kvVal == null
                          ? "bg-[var(--text-muted)]"
                          : kvVal > 85
                          ? "bg-[var(--crimson)]"
                          : kvVal > 68
                          ? "bg-[var(--amber)]"
                          : "bg-[var(--brand)]";
                      const isSelected = activeTarget?.label === t.label;
                      const isPushOnly = t.base_url.startsWith("push://");
                      const infReach = t.inference_reachable;
                      const gLink = grafanaBaseUrl
                        ? `${grafanaBaseUrl}/d/sglang-dashboard/sglang-overview?orgId=1&var-aib_target=${encodeURIComponent(t.label)}&refresh=5s`
                        : null;

                      return (
                        <tr
                          key={t.label}
                          onClick={(e) => {
                            if ((e.target as HTMLElement).closest("button, a")) return;
                            onSelectTarget(t.label);
                          }}
                          className={cn(
                            "group cursor-pointer transition-colors",
                            isSelected
                              ? "bg-[var(--brand-soft)] shadow-[inset_3px_0_0_var(--brand)]"
                              : "hover:bg-[var(--surface-subtle)]"
                          )}
                        >
                          <td className="py-2.5 pl-4 pr-3">
                            <div className="flex items-center gap-1.5">
                              <button
                                type="button"
                                aria-pressed={isSelected}
                                onClick={() => onSelectTarget(t.label)}
                                className="font-bold text-[13px] text-[var(--text)] hover:text-[var(--brand)] tabular-mono cursor-pointer bg-transparent border-0 p-0 text-left max-w-[200px] truncate"
                                title={t.label}
                              >
                                {t.label}
                              </button>
                              {cluster && (
                                <Badge tone="neutral" className="tabular-mono">
                                  {cluster}
                                </Badge>
                              )}
                            </div>
                            <div
                              className="text-[11.5px] text-[var(--text-muted)] tabular-mono mt-0.5 max-w-[240px] truncate"
                              title={t.base_url}
                            >
                              {t.base_url}
                            </div>
                          </td>

                          <td className="py-2.5 px-2.5">
                            <div className="flex items-center gap-1.5">
                              <span className="font-semibold text-[var(--text)] tabular-mono max-w-[180px] truncate" title={modelName}>
                                {modelName}
                              </span>
                              <Badge tone={rev ? "brand" : "neutral"} className="tabular-mono">
                                {rev || "版本未知"}
                              </Badge>
                            </div>
                            {t.hardware_info?.summary && (
                              <div className="inline-flex items-center gap-1 text-[11.5px] text-[var(--text-muted)] tabular-mono mt-0.5">
                                <Cpu className="w-3 h-3 shrink-0" strokeWidth={1.75} aria-hidden="true" />
                                <span>{t.hardware_info.summary}</span>
                              </div>
                            )}
                          </td>

                          <td className="py-2.5 px-2.5">
                            <div className="flex flex-wrap items-center gap-1.5">
                              {t.mode === "pull" ? (
                                <Badge tone="success">
                                  <Radio className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
                                  <span>Pull</span>
                                </Badge>
                              ) : (
                                <Badge tone="warning">
                                  <UploadCloud className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
                                  <span>Push</span>
                                </Badge>
                              )}

                              {freshness === "fresh" ? (
                                <Badge tone="success" className="tabular-mono">
                                  <Clock className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
                                  <span>{fmtAgeSeconds(t.telemetry_age_s)}</span>
                                </Badge>
                              ) : freshness === "stale" ? (
                                <Badge tone="warning" className="tabular-mono">
                                  <AlertTriangle className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
                                  <span>过期 {fmtAgeSeconds(t.telemetry_age_s)}</span>
                                </Badge>
                              ) : (
                                <Badge tone="neutral">无指标</Badge>
                              )}

                              {isPushOnly || infReach === "missing_url" ? (
                                <Badge tone="warning">缺推理地址</Badge>
                              ) : infReach === true ? (
                                <Badge tone="success">推理可达</Badge>
                              ) : infReach === false ? (
                                <Badge tone="danger">
                                  <WifiOff className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
                                  <span>推理不可达</span>
                                </Badge>
                              ) : (
                                <Badge tone="neutral">未探测</Badge>
                              )}
                            </div>
                          </td>

                          <td className="py-2.5 px-2.5 text-right font-bold text-[13px] tabular-mono">
                            {hasSample && lt.gen_throughput_tps != null ? (
                              <span className={cn(isStale && "text-[var(--amber)]")}>
                                {fmtNum(lt.gen_throughput_tps, 1)} tok/s
                              </span>
                            ) : (
                              <span className="text-[var(--text-muted)] font-normal">—</span>
                            )}
                          </td>

                          <td className="py-2.5 px-3">
                            <div className="flex items-center gap-2">
                              <div className="w-14 h-2 rounded-full bg-[var(--surface-subtle)] overflow-hidden shrink-0">
                                <div
                                  className={cn("h-full rounded-full transition-all duration-200", kvBarColor)}
                                  style={{ width: `${kvClamped}%` }}
                                />
                              </div>
                              <span className={cn("text-xs font-semibold tabular-mono", isStale && "text-[var(--amber)]")}>
                                {kvVal != null ? `${kvVal.toFixed(1)}%` : "—"}
                              </span>
                            </div>
                          </td>

                          <td className="py-2.5 px-2.5 text-right tabular-mono">
                            {hasSample && (lt.running_reqs != null || lt.waiting_reqs != null) ? (
                              <div className="flex flex-col items-end gap-1">
                                <span className={cn(isStale && "text-[var(--amber)]")}>
                                  {lt.running_reqs ?? 0} / {lt.waiting_reqs ?? 0}
                                </span>
                                {((lt.retracted_reqs ?? 0) > 0 || (lt.paused_reqs ?? 0) > 0) && (
                                  <div className="flex items-center justify-end gap-1 flex-wrap">
                                    {(lt.retracted_reqs ?? 0) > 0 && (
                                      <Badge
                                        tone="danger"
                                        className="text-[10px] px-1.5 py-0"
                                        title="SGLang KV Cache 发生请求驱逐 (sglang:num_retracted_reqs)"
                                      >
                                        驱逐 {lt.retracted_reqs}
                                      </Badge>
                                    )}
                                    {(lt.paused_reqs ?? 0) > 0 && (
                                      <Badge
                                        tone="warning"
                                        className="text-[10px] px-1.5 py-0"
                                        title="SGLang 队列请求暂停 (sglang:num_paused_reqs)"
                                      >
                                        暂停 {lt.paused_reqs}
                                      </Badge>
                                    )}
                                  </div>
                                )}
                              </div>
                            ) : (
                              <span className="text-[var(--text-muted)]">—</span>
                            )}
                          </td>

                          <td
                            className={cn(
                              "md:sticky md:right-0 md:z-10 md:shadow-[-1px_0_0_var(--border)] py-2.5 pl-2.5 pr-4 text-right transition-colors",
                              isSelected
                                ? "md:bg-[color-mix(in_oklab,var(--surface)_90%,var(--brand))]"
                                : "md:bg-[var(--surface)] group-hover:md:bg-[var(--surface-subtle)]"
                            )}
                          >
                            <div className="inline-flex items-center justify-end gap-1.5">
                              {gLink && (
                                <Button asChild variant="secondary" size="sm" className="min-h-[30px] px-2">
                                  <a href={gLink} target="_blank" rel="noopener noreferrer">
                                    <span>Grafana</span>
                                    <ExternalLink className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
                                  </a>
                                </Button>
                              )}
                              <Button
                                variant="primary"
                                size="sm"
                                className="min-h-[30px] px-2.5"
                                onClick={() => onJumpToBench(t.label)}
                              >
                                <Play className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
                                <span>发起测试</span>
                              </Button>
                              <Button
                                variant="danger"
                                size="sm"
                                className="min-h-[30px] px-2"
                                onClick={() => onRequestDeregister(t.label)}
                              >
                                <Trash2 className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
                                <span>注销监控</span>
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
          </Card>

          {/* Dual Live Telemetry Charts for Selected Target */}
          {activeTarget && (
            <Card className="overflow-hidden">
              <div className="px-5 py-3.5 border-b border-[var(--border)] flex flex-wrap items-center justify-between gap-3">
                <div className="min-w-0">
                  <h3 className="text-sm font-bold m-0 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[var(--text)]">
                    <Activity className="w-4 h-4 text-[var(--brand)] shrink-0" strokeWidth={1.75} aria-hidden="true" />
                    <span>实时趋势：</span>
                    <span className="tabular-mono">{activeTarget.label}</span>
                    {activeTarget.revision && (
                      <Badge tone="brand" className="tabular-mono">
                        {activeTarget.revision}
                      </Badge>
                    )}
                    <span className="text-xs font-normal text-[var(--text-muted)] tabular-mono">
                      ({activeTarget.base_url})
                    </span>
                  </h3>
                  <p
                    className={cn(
                      "text-xs text-[var(--text-muted)] m-0 mt-0.5 break-all",
                      srvArgsInfo.isCode && "tabular-mono"
                    )}
                  >
                    {srvArgsInfo.text}
                  </p>
                </div>
                <Button variant="primary" size="sm" onClick={() => onJumpToBench(activeTarget.label)}>
                  <Play className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                  <span>对此服务发起测试</span>
                </Button>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 divide-y lg:divide-y-0 lg:divide-x divide-[var(--border)]">
                <div className="p-4 min-w-0">
                  <div className="text-xs font-semibold text-[var(--text-sec)] mb-2.5">
                    实时生成吞吐 (tok/s)
                  </div>
                  <div className="h-[220px] w-full min-w-0">
                    {chartData.some((d) => d.tps != null) ? (
                      <ResponsiveContainer width="100%" height="100%">
                        <AreaChart data={chartData} margin={{ top: 8, right: 14, left: 0, bottom: 0 }}>
                          <defs>
                            <linearGradient id="tpsFill" x1="0" y1="0" x2="0" y2="1">
                              <stop offset="5%" stopColor="var(--brand)" stopOpacity={0.24} />
                              <stop offset="95%" stopColor="var(--brand)" stopOpacity={0.0} />
                            </linearGradient>
                          </defs>
                          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                          <XAxis
                            dataKey="relSec"
                            tick={{ fontSize: 11, fill: "var(--text-muted)" }}
                            tickFormatter={(v) => `${v}s`}
                          />
                          <YAxis tick={{ fontSize: 11, fill: "var(--text-muted)" }} width={46} />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: "var(--surface)",
                              borderColor: "var(--border)",
                              borderRadius: "8px",
                              color: "var(--text)",
                              fontSize: "12px",
                            }}
                            labelFormatter={(v) => `相对最近采样 ${v}s`}
                          />
                          <Area
                            type="monotone"
                            dataKey="tps"
                            name="吞吐 (tok/s)"
                            stroke="var(--brand)"
                            strokeWidth={2}
                            fill="url(#tpsFill)"
                            isAnimationActive={false}
                          />
                        </AreaChart>
                      </ResponsiveContainer>
                    ) : (
                      <div className="h-full flex items-center justify-center text-xs text-[var(--text-muted)]">
                        {activeTarget.telemetry_freshness === "none"
                          ? "该目标暂无 /metrics 遥测采样（不影响发起推理测试）"
                          : "等待实时吞吐采样数据..."}
                      </div>
                    )}
                  </div>
                </div>

                <div className="p-4 min-w-0">
                  <div className="text-xs font-semibold text-[var(--text-sec)] mb-2.5">
                    KV Cache 占用率 (%) 与 Prefix Cache 命中率 (%)
                  </div>
                  <div className="h-[220px] w-full min-w-0">
                    {chartData.some((d) => d.kvPct != null || d.hitPct != null) ? (
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={chartData} margin={{ top: 8, right: 14, left: 0, bottom: 0 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                          <XAxis
                            dataKey="relSec"
                            tick={{ fontSize: 11, fill: "var(--text-muted)" }}
                            tickFormatter={(v) => `${v}s`}
                          />
                          <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: "var(--text-muted)" }} width={42} />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: "var(--surface)",
                              borderColor: "var(--border)",
                              borderRadius: "8px",
                              color: "var(--text)",
                              fontSize: "12px",
                            }}
                            labelFormatter={(v) => `相对最近采样 ${v}s`}
                          />
                          <ReferenceLine
                            y={85}
                            stroke="var(--amber)"
                            strokeDasharray="3 3"
                            label={{ value: "85% 饱和警戒", position: "insideTopRight", fontSize: 10, fill: "var(--amber)" }}
                          />
                          <Legend wrapperStyle={{ fontSize: "12px" }} />
                          <Line
                            type="monotone"
                            dataKey="kvPct"
                            name="KV Cache (%)"
                            stroke="var(--brand)"
                            strokeWidth={2}
                            dot={false}
                            isAnimationActive={false}
                          />
                          <Line
                            type="monotone"
                            dataKey="hitPct"
                            name="Prefix Hit (%)"
                            stroke="var(--emerald)"
                            strokeWidth={2}
                            strokeDasharray="4 3"
                            dot={false}
                            isAnimationActive={false}
                          />
                        </LineChart>
                      </ResponsiveContainer>
                    ) : (
                      <div className="h-full flex items-center justify-center text-xs text-[var(--text-muted)]">
                        暂无 KV Cache 采样数据
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </Card>
          )}
        </>
      ) : null}
    </div>
  );
}
