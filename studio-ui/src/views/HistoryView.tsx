import * as React from "react";
import {
  Archive,
  ArchiveRestore,
  BarChart3,
  Check,
  ChevronDown,
  ChevronUp,
  Edit3,
  GitCompareArrows,
  History,
  Layers,
  MoreHorizontal,
  Pin,
  Play,
  RotateCcw,
  Search,
  SlidersHorizontal,
  StopCircle,
  Terminal,
  Trash2,
  TrendingUp,
  Upload,
  X,
  XCircle,
  Zap,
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
import type { JobRecord, ServiceSession, TrendResponse } from "../types";
import { fetchTrend, type JobQueryFilters, type SessionQueryFilters } from "../lib/api";
import type { HistoryTabId } from "../lib/urlState";
import { formatSessionShortLabel, formatTargetIdentity } from "../lib/historyDisplay";
import { cn, fmtNum, fmtTimestamp, shortId } from "../lib/utils";
import { Button } from "../components/ui/button";
import { Card, CardDescription, CardHeader, CardTitle } from "../components/ui/card";
import { EmptyState } from "../components/ui/empty-state";
import { Input, Label } from "../components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "../components/ui/select";
import { Tabs, TabsList, TabsTrigger } from "../components/ui/tabs";
import { Badge } from "../components/ui/badge";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "../components/ui/sheet";
import { PlotMetricsFrame } from "../components/PlotMetricsFrame";

interface HistoryViewProps {
  activeTab: HistoryTabId;
  onTabChange: (tab: HistoryTabId) => void;
  jobs: JobRecord[];
  jobFilters: JobQueryFilters;
  onJobFiltersChange: (next: JobQueryFilters) => void;
  jobsHasMore: boolean;
  jobsLoading: boolean;
  jobsError: string | null;
  onLoadMoreJobs: () => void;
  onRetryJobs: () => void;
  sessions: ServiceSession[];
  sessionFilters: SessionQueryFilters;
  onSessionFiltersChange: (next: SessionQueryFilters) => void;
  sessionsHasMore: boolean;
  sessionsLoading: boolean;
  sessionsError: string | null;
  onLoadMoreSessions: () => void;
  onRetrySessions: () => void;
  baseSessionId: string | null;
  candSessionId: string | null;
  baselineJobId: string | null;
  candidateJobId: string | null;
  selectedBaseSession: ServiceSession | null;
  selectedCandSession: ServiceSession | null;
  onOpenCompare: () => void;
  onClearBase?: () => void;
  onClearCand?: () => void;
  onOpenJobConsole: (jobId: string) => void;
  onCancelJob: (jobId: string) => Promise<void>;
  onSelectJobAsBase: (job: JobRecord) => void;
  onSelectJobAsCand: (job: JobRecord) => void;
  onReuseJobConfig: (jobId: string) => Promise<void>;
  onUpdateJobMeta: (
    jobId: string,
    patch: {
      name?: string;
      notes?: string;
      model?: string | null;
      revision?: string | null;
      archived?: boolean;
    }
  ) => Promise<void>;
  onDeleteJob: (job: JobRecord) => void;
  onSelectAsBase: (sessionId: string, session?: ServiceSession) => void;
  onSelectAsCand: (sessionId: string, session?: ServiceSession) => void;
  onPinBaseline: (sessionId: string) => Promise<void>;
  onUpdateSessionMeta: (
    sessionId: string,
    patch: {
      name?: string;
      notes?: string;
      model?: string | null;
      revision?: string | null;
      archived?: boolean;
    }
  ) => Promise<void>;
  onDeleteSession: (session: ServiceSession) => void;
  onJumpToComparePair: (
    baseSessionId: string,
    candSessionId: string,
    baseJobId?: string | null,
    candJobId?: string | null
  ) => void;
  onJumpToLaunch: () => void;
  onOpenImportResults?: () => void;
}

const ALL_VAL = "__all__";

function cleanFilters<T extends object>(obj: T): T {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(obj)) {
    const trimmed = typeof v === "string" ? v.trim() : "";
    if (!trimmed || trimmed === ALL_VAL) continue;
    if (k === "archived" && trimmed === "active") continue;
    out[k] = trimmed;
  }
  return out as T;
}

export function HistoryView({
  activeTab,
  onTabChange,
  jobs,
  jobFilters,
  onJobFiltersChange,
  jobsHasMore,
  jobsLoading,
  jobsError,
  onLoadMoreJobs,
  onRetryJobs,
  sessions,
  sessionFilters,
  onSessionFiltersChange,
  sessionsHasMore,
  sessionsLoading,
  sessionsError,
  onLoadMoreSessions,
  onRetrySessions,
  baseSessionId,
  candSessionId,
  baselineJobId,
  candidateJobId,
  selectedBaseSession,
  selectedCandSession,
  onOpenCompare,
  onClearBase,
  onClearCand,
  onOpenJobConsole,
  onCancelJob,
  onSelectJobAsBase,
  onSelectJobAsCand,
  onReuseJobConfig,
  onUpdateJobMeta,
  onDeleteJob,
  onSelectAsBase,
  onSelectAsCand,
  onPinBaseline,
  onUpdateSessionMeta,
  onDeleteSession,
  onJumpToComparePair,
  onJumpToLaunch,
  onOpenImportResults,
}: HistoryViewProps) {
  const activeFilters = activeTab === "jobs" ? jobFilters : sessionFilters;
  const [searchDraft, setSearchDraft] = React.useState(activeFilters.q || "");
  const [modelDraft, setModelDraft] = React.useState(activeFilters.model || "");
  const [revDraft, setRevDraft] = React.useState(activeFilters.revision || "");
  const statusFilter = activeFilters.status || ALL_VAL;
  const typeFilter = activeTab === "jobs" ? jobFilters.job_type || ALL_VAL : ALL_VAL;
  const archivedFilter = activeFilters.archived || "active";
  // Secondary filters (archived / model / revision) stay folded away until needed.
  const [moreOpen, setMoreOpen] = React.useState(
    () =>
      archivedFilter !== "active" || Boolean(modelDraft.trim()) || Boolean(revDraft.trim())
  );
  const extraFilterCount =
    (archivedFilter !== "active" ? 1 : 0) +
    (modelDraft.trim() ? 1 : 0) +
    (revDraft.trim() ? 1 : 0);

  const [reusingJobId, setReusingJobId] = React.useState<string | null>(null);
  const [cancellingJobId, setCancellingJobId] = React.useState<string | null>(null);
  const [actionError, setActionError] = React.useState<string | null>(null);

  // Sync draft text inputs when switching tabs
  React.useEffect(() => {
    const f = activeTab === "jobs" ? jobFilters : sessionFilters;
    setSearchDraft(f.q || "");
    setModelDraft(f.model || "");
    setRevDraft(f.revision || "");
  }, [activeTab]);

  // Debounced server-side query whenever text filter inputs change (R11)
  const applyFiltersNow = React.useCallback(
    (overrides?: {
      q?: string;
      model?: string;
      revision?: string;
      status?: string;
      job_type?: string;
      archived?: "active" | "archived" | "all";
    }) => {
      const qVal = overrides && "q" in overrides ? overrides.q : searchDraft;
      const mVal = overrides && "model" in overrides ? overrides.model : modelDraft;
      const rVal = overrides && "revision" in overrides ? overrides.revision : revDraft;
      const sVal = overrides && "status" in overrides ? overrides.status : statusFilter;
      const tVal = overrides && "job_type" in overrides ? overrides.job_type : typeFilter;
      const aVal = overrides && "archived" in overrides ? overrides.archived : archivedFilter;

      if (activeTab === "jobs") {
        const next = cleanFilters<JobQueryFilters>({
          q: qVal,
          model: mVal,
          revision: rVal,
          status: sVal,
          job_type: tVal,
          archived: aVal,
        });
        if (JSON.stringify(next) !== JSON.stringify(jobFilters)) {
          onJobFiltersChange(next);
        }
      } else {
        const next = cleanFilters<SessionQueryFilters>({
          q: qVal,
          model: mVal,
          revision: rVal,
          status: sVal,
          archived: aVal,
        });
        if (JSON.stringify(next) !== JSON.stringify(sessionFilters)) {
          onSessionFiltersChange(next);
        }
      }
    },
    [
      activeTab,
      searchDraft,
      modelDraft,
      revDraft,
      statusFilter,
      typeFilter,
      archivedFilter,
      jobFilters,
      sessionFilters,
      onJobFiltersChange,
      onSessionFiltersChange,
    ]
  );

  React.useEffect(() => {
    const timer = window.setTimeout(() => {
      applyFiltersNow();
    }, 250);
    return () => window.clearTimeout(timer);
  }, [searchDraft, modelDraft, revDraft, applyFiltersNow]);

  const hasActiveFilters = Boolean(
    activeFilters.q ||
      activeFilters.model ||
      activeFilters.revision ||
      activeFilters.status ||
      (activeFilters.archived && activeFilters.archived !== "active") ||
      (activeTab === "jobs" && jobFilters.job_type) ||
      searchDraft.trim() ||
      modelDraft.trim() ||
      revDraft.trim()
  );

  const handleClearFilters = () => {
    setSearchDraft("");
    setModelDraft("");
    setRevDraft("");
    if (activeTab === "jobs") {
      onJobFiltersChange({});
    } else {
      onSessionFiltersChange({});
    }
  };

  // Inline job edit state
  const [editingJobId, setEditingJobId] = React.useState<string | null>(null);
  const [editJobName, setEditJobName] = React.useState("");
  const [editJobNotes, setEditJobNotes] = React.useState("");
  const [editJobModel, setEditJobModel] = React.useState("");
  const [editJobRev, setEditJobRev] = React.useState("");
  const [editJobBusy, setEditJobBusy] = React.useState(false);

  // Fallback popover state only for legacy browsers lacking native HTML Popover API
  const supportsNativePopover =
    typeof HTMLElement === "undefined" || "popover" in HTMLElement.prototype;
  const [fallbackPopoverId, setFallbackPopoverId] = React.useState<string | null>(null);

  const closeRowPopover = React.useCallback((popoverId: string) => {
    setFallbackPopoverId((prev) => (prev === popoverId ? null : prev));
    if (typeof document !== "undefined") {
      const el = document.getElementById(popoverId) as (HTMLElement & { hidePopover?: () => void }) | null;
      el?.hidePopover?.();
    }
  }, []);

  React.useEffect(() => {
    if (!fallbackPopoverId) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setFallbackPopoverId(null);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [fallbackPopoverId]);

  // Inline session edit state
  const [editingSid, setEditingSid] = React.useState<string | null>(null);
  const [editName, setEditName] = React.useState("");
  const [editModel, setEditModel] = React.useState("");
  const [editRev, setEditRev] = React.useState("");
  const [editNotes, setEditNotes] = React.useState("");
  const [editBusy, setEditBusy] = React.useState(false);

  // A09 Multi-session trend state
  const [trendSelectedIds, setTrendSelectedIds] = React.useState<string[]>([]);
  const [trendBaselineId, setTrendBaselineId] = React.useState<string>("");
  const [trendSortBy, setTrendSortBy] = React.useState<"input_order" | "time">("input_order");
  const [trendMaxDropPct, setTrendMaxDropPct] = React.useState<string>("");
  const [trendGpuPrice, setTrendGpuPrice] = React.useState<string>("");
  const [trendCurrency, setTrendCurrency] = React.useState<string>("CNY");
  const [trendOpen, setTrendOpen] = React.useState(false);
  const [plotCompareOpen, setPlotCompareOpen] = React.useState(false);
  const [trendLoading, setTrendLoading] = React.useState(false);
  const [trendError, setTrendError] = React.useState<string | null>(null);
  const [trendData, setTrendData] = React.useState<TrendResponse | null>(null);

  const toggleTrendSession = React.useCallback((sessionId: string) => {
    setTrendSelectedIds((prev) =>
      prev.includes(sessionId) ? prev.filter((id) => id !== sessionId) : [...prev, sessionId]
    );
  }, []);

  const loadTrendReport = React.useCallback(async () => {
    if (trendSelectedIds.length < 2) return;
    setTrendLoading(true);
    setTrendError(null);
    setTrendOpen(true);
    const parsedDrop = Number(trendMaxDropPct);
    const parsedPrice = Number(trendGpuPrice);
    try {
      const res = await fetchTrend({
        sessions: trendSelectedIds,
        baseline: trendBaselineId || trendSelectedIds[0],
        sort_by: trendSortBy,
        compare_mode: "both",
        max_throughput_drop_pct:
          trendMaxDropPct.trim() && Number.isFinite(parsedDrop) && parsedDrop >= 0
            ? parsedDrop
            : null,
        gpu_price_per_hour:
          trendGpuPrice.trim() && Number.isFinite(parsedPrice) && parsedPrice >= 0
            ? parsedPrice
            : null,
        currency: trendCurrency.trim() || "CNY",
      });
      setTrendData(res);
    } catch (e: any) {
      setTrendError(e?.message || "加载多版本趋势失败");
      setTrendData(null);
    } finally {
      setTrendLoading(false);
    }
  }, [
    trendSelectedIds,
    trendBaselineId,
    trendSortBy,
    trendMaxDropPct,
    trendGpuPrice,
    trendCurrency,
  ]);

  const filterChoices = React.useMemo(() => {
    const models = new Set<string>();
    const revs = new Set<string>();
    for (const s of sessions) {
      if (s.model) models.add(s.model);
      if (s.revision) revs.add(s.revision);
    }
    for (const j of jobs) {
      if (j.model) models.add(j.model);
      if (j.revision) revs.add(j.revision);
    }
    if (selectedBaseSession?.model) models.add(selectedBaseSession.model);
    if (selectedBaseSession?.revision) revs.add(selectedBaseSession.revision);
    if (selectedCandSession?.model) models.add(selectedCandSession.model);
    if (selectedCandSession?.revision) revs.add(selectedCandSession.revision);
    return { models: [...models].sort(), revs: [...revs].sort() };
  }, [sessions, jobs, selectedBaseSession, selectedCandSession]);

  const filteredJobs = jobs;
  const filteredSessions = sessions;

  const handleReuse = async (jobId: string) => {
    setActionError(null);
    setReusingJobId(jobId);
    try {
      await onReuseJobConfig(jobId);
    } catch (err: any) {
      setActionError(`复用配置失败: ${err?.message || "请求异常"}`);
    } finally {
      setReusingJobId(null);
    }
  };

  const handleCancel = async (jobId: string) => {
    setActionError(null);
    setCancellingJobId(jobId);
    try {
      await onCancelJob(jobId);
    } catch (err: any) {
      setActionError(`取消任务失败: ${err?.message || "请求异常"}`);
    } finally {
      setCancellingJobId(null);
    }
  };

  const saveJobEdit = async (jobId: string) => {
    setEditJobBusy(true);
    setActionError(null);
    try {
      await onUpdateJobMeta(jobId, {
        name: editJobName.trim(),
        notes: editJobNotes,
        model: editJobModel.trim() ? editJobModel.trim() : null,
        revision: editJobRev.trim() ? editJobRev.trim() : null,
      });
      setEditingJobId(null);
    } catch (err: any) {
      setActionError(`更新任务失败: ${err?.message || "请求异常"}`);
    } finally {
      setEditJobBusy(false);
    }
  };

  const handleToggleJobArchive = async (j: JobRecord) => {
    setActionError(null);
    try {
      await onUpdateJobMeta(j.job_id, { archived: !j.archived });
    } catch (err: any) {
      setActionError(`${j.archived ? "取消归档" : "归档"}失败: ${err?.message || "请求异常"}`);
    }
  };

  const saveEdit = async (sid: string) => {
    setEditBusy(true);
    setActionError(null);
    try {
      await onUpdateSessionMeta(sid, {
        name: editName.trim() || undefined,
        notes: editNotes,
        model: editModel.trim() ? editModel.trim() : null,
        revision: editRev.trim() ? editRev.trim() : null,
      });
      setEditingSid(null);
    } catch (err: any) {
      setActionError(`更新记录失败: ${err?.message || "请求异常"}`);
    } finally {
      setEditBusy(false);
    }
  };

  const handleToggleSessionArchive = async (s: ServiceSession) => {
    setActionError(null);
    try {
      await onUpdateSessionMeta(s.session_id, { archived: !s.archived });
    } catch (err: any) {
      setActionError(`${s.archived ? "取消归档" : "归档"}失败: ${err?.message || "请求异常"}`);
    }
  };

  const renderJobOutcomeBadge = (j: JobRecord) => {
    if (j.status === "running") return <Badge tone="brand">运行中</Badge>;
    if (j.status === "queued") return <Badge tone="neutral">排队中</Badge>;
    if (j.status === "cancelled") return <Badge tone="neutral">已取消</Badge>;
    if (j.status === "failed") return <Badge tone="danger">执行失败</Badge>;
    if (j.status === "succeeded") {
      if (j.result_passed === false) return <Badge tone="danger">执行完成，校验未通过</Badge>;
      if (j.result_status === "partial") return <Badge tone="warning">部分完成</Badge>;
      if (j.result_passed === true) return <Badge tone="success">通过</Badge>;
      return <Badge tone="success">已完成</Badge>;
    }
    return <Badge tone="neutral">{j.status}</Badge>;
  };

  return (
    <div className="flex flex-col gap-5">
      {/* Header & Filters Plane */}
      <Card className="divide-y divide-[var(--border)]">
        <CardHeader>
          <div>
            <CardTitle>任务与历史</CardTitle>
            <CardDescription>
              管理测试任务与模型版本记录
            </CardDescription>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Tabs
              value={activeTab}
              onValueChange={(v) => {
                onTabChange(v as HistoryTabId);
              }}
            >
              <TabsList aria-label="任务与历史视图切换">
                <TabsTrigger value="jobs">
                  任务 ({jobs.length}{jobsHasMore ? "+" : ""})
                </TabsTrigger>
                <TabsTrigger value="sessions">
                  模型版本 ({sessions.length}{sessionsHasMore ? "+" : ""})
                </TabsTrigger>
              </TabsList>
            </Tabs>
            {onOpenImportResults && (
              <Button variant="secondary" size="sm" onClick={onOpenImportResults}>
                <Upload className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                <span>导入离线结果</span>
              </Button>
            )}
            <Button variant="primary" size="sm" onClick={onJumpToLaunch}>
              <Play className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
              <span>发起测试</span>
            </Button>
          </div>
        </CardHeader>

        <search aria-label="服务端筛选任务或会话">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              applyFiltersNow();
            }}
            className="px-5 py-3 flex flex-wrap items-center gap-2.5 bg-[var(--surface-subtle)]/40"
          >
            <div className="relative min-w-[200px] flex-1 max-w-xs">
              <Search
                className="w-3.5 h-3.5 text-[var(--text-muted)] absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none"
                strokeWidth={1.75}
                aria-hidden="true"
              />
              <Input
                type="search"
                aria-label="服务端全文搜索任务或会话"
                placeholder="全库搜索 ID / 名称 / 模型 / 版本"
                value={searchDraft}
                onChange={(e) => setSearchDraft(e.target.value)}
                className="min-h-[32px] pl-8 text-xs"
              />
            </div>

            {activeTab === "jobs" ? (
              <>
                <div className="w-32">
                  <Select
                    value={statusFilter}
                    onValueChange={(v) => applyFiltersNow({ status: v })}
                  >
                    <SelectTrigger aria-label="按任务状态筛选" className="min-h-[32px] text-xs py-1">
                      <SelectValue placeholder="全部状态" />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value={ALL_VAL}>全部状态</SelectItem>
                      <SelectItem value="queued">排队中</SelectItem>
                      <SelectItem value="running">运行中</SelectItem>
                      <SelectItem value="succeeded">已完成</SelectItem>
                      <SelectItem value="failed">失败</SelectItem>
                      <SelectItem value="cancelled">已取消</SelectItem>
                    </SelectContent>
                  </Select>
                </div>
                <div className="w-36">
                  <Select
                    value={typeFilter}
                    onValueChange={(v) => applyFiltersNow({ job_type: v })}
                  >
                    <SelectTrigger aria-label="按任务类型筛选" className="min-h-[32px] text-xs py-1">
                      <SelectValue placeholder="全部类型" />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value={ALL_VAL}>全部类型</SelectItem>
                      <SelectItem value="bench">bench</SelectItem>
                      <SelectItem value="eval_dataset">eval_dataset</SelectItem>
                      <SelectItem value="eval_logits">eval_logits</SelectItem>
                      <SelectItem value="eval_hidden_states">eval_hidden_states</SelectItem>
                      <SelectItem value="badcase">badcase</SelectItem>
                      <SelectItem value="stress">stress</SelectItem>
                      <SelectItem value="slo">slo</SelectItem>
                      <SelectItem value="suite">suite</SelectItem>
                    </SelectContent>
                  </Select>
                </div>
              </>
            ) : (
              <div className="w-32">
                <Select
                  value={statusFilter}
                  onValueChange={(v) => applyFiltersNow({ status: v })}
                >
                  <SelectTrigger aria-label="按会话状态筛选" className="min-h-[32px] text-xs py-1">
                    <SelectValue placeholder="全部状态" />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value={ALL_VAL}>全部状态</SelectItem>
                    <SelectItem value="online">在线 (online)</SelectItem>
                    <SelectItem value="offline">离线归档 (offline)</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            )}

            <Button
              type="button"
              variant="ghost"
              size="sm"
              aria-expanded={moreOpen}
              onClick={() => setMoreOpen((v) => !v)}
              className="text-xs"
            >
              <SlidersHorizontal className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
              <span>更多筛选</span>
              {extraFilterCount > 0 && <Badge tone="brand">{extraFilterCount}</Badge>}
              {moreOpen ? (
                <ChevronUp className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
              ) : (
                <ChevronDown className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
              )}
            </Button>

            {moreOpen && (
              <>
                <div className="w-28">
                  <Select
                    value={archivedFilter}
                    onValueChange={(v) =>
                      applyFiltersNow({ archived: v as "active" | "archived" | "all" })
                    }
                  >
                    <SelectTrigger aria-label="按归档状态筛选" className="min-h-[32px] text-xs py-1">
                      <SelectValue placeholder="未归档" />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="active">未归档</SelectItem>
                      <SelectItem value="archived">已归档</SelectItem>
                      <SelectItem value="all">全部记录</SelectItem>
                    </SelectContent>
                  </Select>
                </div>

                <div className="w-40">
                  <Input
                    list="history-model-options"
                    aria-label="按精确模型名筛选"
                    placeholder="精确模型名 (可选)"
                    value={modelDraft}
                    onChange={(e) => setModelDraft(e.target.value)}
                    className="min-h-[32px] text-xs tabular-mono"
                  />
                  <datalist id="history-model-options">
                    {filterChoices.models.map((m) => (
                      <option key={m} value={m} />
                    ))}
                  </datalist>
                </div>

                <div className="w-44">
                  <Input
                    list="history-rev-options"
                    aria-label="按精确版本号筛选"
                    placeholder="精确版本号 (支持全库)"
                    value={revDraft}
                    onChange={(e) => setRevDraft(e.target.value)}
                    className="min-h-[32px] text-xs tabular-mono"
                  />
                  <datalist id="history-rev-options">
                    {filterChoices.revs.map((r) => (
                      <option key={r} value={r} />
                    ))}
                  </datalist>
                </div>
              </>
            )}

            {hasActiveFilters && (
              <Button
                type="button"
                variant="ghost"
                size="sm"
                onClick={handleClearFilters}
                className="text-xs"
              >
                <X className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                <span>清空筛选</span>
              </Button>
            )}
          </form>
        </search>

        {/* Pinned Current Baseline A & Candidate B Strip */}
        {(baseSessionId || candSessionId || baselineJobId || candidateJobId) && (
          <div className="px-5 py-2.5 flex flex-wrap items-center justify-between gap-2 bg-[var(--brand-soft)]/30 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-semibold text-[var(--text-sec)]">当前对比：</span>
              {(baseSessionId || baselineJobId) && (
                <Badge tone="neutral" className="tabular-mono gap-1 pr-1">
                  <span>
                    基线 A：{selectedBaseSession ? formatSessionShortLabel(selectedBaseSession) : baseSessionId ? shortId(baseSessionId, 20) : "未选"}
                    {baselineJobId ? ` · ${shortId(baselineJobId, 12)}` : ""}
                  </span>
                  {onClearBase && (
                    <button
                      type="button"
                      aria-label="取消基线 A"
                      title="取消基线 A"
                      onClick={onClearBase}
                      className="inline-flex h-4 w-4 items-center justify-center rounded hover:bg-black/10 dark:hover:bg-white/10 border-0 bg-transparent cursor-pointer p-0 text-current"
                    >
                      <X className="w-3 h-3" strokeWidth={2} aria-hidden="true" />
                    </button>
                  )}
                </Badge>
              )}
              {(candSessionId || candidateJobId) && (
                <Badge tone="brand" className="tabular-mono gap-1 pr-1">
                  <span>
                    候选 B：{selectedCandSession ? formatSessionShortLabel(selectedCandSession) : candSessionId ? shortId(candSessionId, 20) : "未选"}
                    {candidateJobId ? ` · ${shortId(candidateJobId, 12)}` : ""}
                  </span>
                  {onClearCand && (
                    <button
                      type="button"
                      aria-label="取消候选 B"
                      title="取消候选 B"
                      onClick={onClearCand}
                      className="inline-flex h-4 w-4 items-center justify-center rounded hover:bg-black/10 dark:hover:bg-white/10 border-0 bg-transparent cursor-pointer p-0 text-current"
                    >
                      <X className="w-3 h-3" strokeWidth={2} aria-hidden="true" />
                    </button>
                  )}
                </Badge>
              )}
            </div>
            <Button type="button" variant="secondary" size="sm" onClick={onOpenCompare}>
              <GitCompareArrows className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
              <span>打开版本对比</span>
            </Button>
          </div>
        )}
      </Card>

      {actionError && (
        <div
          role="alert"
          className="rounded-[10px] border border-[var(--crimson)] bg-[var(--crimson-soft)] px-4 py-2.5 flex items-center justify-between text-xs text-[var(--crimson)]"
        >
          <span>{actionError}</span>
          <Button variant="ghost" size="sm" onClick={() => setActionError(null)}>
            关闭
          </Button>
        </div>
      )}

      {/* TAB 1: JOBS */}
      {activeTab === "jobs" && (
        <Card className="overflow-hidden">
          {jobsError ? (
            <div className="p-6 text-center text-xs text-[var(--crimson)] flex flex-col items-center gap-2">
              <XCircle className="w-5 h-5" strokeWidth={1.75} aria-hidden="true" />
              <span>加载任务列表失败：{jobsError}</span>
              <Button variant="secondary" size="sm" onClick={onRetryJobs}>
                重试加载
              </Button>
            </div>
          ) : jobs.length === 0 ? (
            <EmptyState
              icon={History}
              title={
                jobsLoading
                  ? "正在向服务端查询任务记录..."
                  : hasActiveFilters
                  ? "服务端未找到匹配的任务"
                  : "暂无测试任务记录"
              }
              description={
                hasActiveFilters
                  ? "当前搜索或筛选条件在历史库中无匹配项，可放宽条件或清空筛选。"
                  : "前往「发起测试」提交压测或正确性校验后，所有进度、日志与产出结果将持久保存在此。"
              }
            >
              {hasActiveFilters ? (
                <Button type="button" variant="secondary" size="sm" onClick={handleClearFilters}>
                  <span>清空筛选</span>
                </Button>
              ) : (
                <Button type="button" variant="primary" size="sm" onClick={onJumpToLaunch}>
                  <Play className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                  <span>去发起测试</span>
                </Button>
              )}
            </EmptyState>
          ) : (
            <>
              <div tabIndex={0} role="region" aria-label="任务历史列表" className="history-table-wrap">
                <table
                  className="history-table history-table-jobs text-[12.5px] tabular-nums"
                  style={{
                    ["--label-1" as any]: '"任务"',
                    ["--label-2" as any]: '"目标模型 / 版本"',
                    ["--label-3" as any]: '"状态与产出"',
                    ["--label-4" as any]: '"操作"',
                  }}
                >
                  <colgroup>
                    <col className="w-[22%]" />
                    <col />
                    <col className="w-[24%]" />
                    <col className="w-[248px]" />
                  </colgroup>
                  <thead className="bg-[var(--surface-subtle)] text-[var(--text-muted)] text-[11px] uppercase tracking-wider border-b border-[var(--border)]">
                    <tr>
                      <th scope="col" className="py-2.5 pl-4 pr-2.5 text-left font-semibold">任务</th>
                      <th scope="col" className="py-2.5 px-2.5 text-left font-semibold">目标模型 / 版本</th>
                      <th scope="col" className="py-2.5 px-2.5 text-left font-semibold">状态与产出</th>
                      <th scope="col" className="py-2.5 pl-2.5 pr-4 text-right font-semibold">操作</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border)]">
                    {filteredJobs.map((j) => {
                      const pct = j.status === "succeeded" ? 100 : j.progress?.pct ?? 0;
                      const isActive = j.status === "queued" || j.status === "running";
                      const isEditingJob = editingJobId === j.job_id;
                      const isCompareSelected =
                        baselineJobId === j.job_id || candidateJobId === j.job_id;
                      const runCount = j.run_ids?.length ?? 0;
                      const evalCount = j.eval_ids?.length ?? 0;
                      const canAssignCompare =
                        runCount > 0 || evalCount > 0 || j.status === "succeeded";
                      const stepInfo =
                        j.progress?.total_steps && j.progress.total_steps > 0
                          ? `步骤 ${j.progress.completed_steps ?? 0}/${j.progress.total_steps}`
                          : null;
                      const target = formatTargetIdentity(j);
                      const outputSummary = `${stepInfo ? `${stepInfo} · ` : ""}${
                        runCount > 0 || evalCount > 0
                          ? `${runCount}B / ${evalCount}E`
                          : j.progress?.stage || "—"
                      }`;
                      const popoverId = `job-actions-${j.job_id.replace(/[^a-zA-Z0-9_-]/g, "_")}`;

                      return (
                        <tr
                          key={j.job_id}
                          className={cn(
                            "hover:bg-[var(--surface-subtle)]",
                            isCompareSelected && "bg-[var(--brand-soft)]/35"
                          )}
                        >
                          <td className="py-2.5 pl-4 pr-2.5 min-w-0">
                            {isEditingJob ? (
                              <div className="flex flex-col gap-1.5 min-w-0">
                                <Input
                                  aria-label="编辑任务名称"
                                  placeholder="任务名称 (可选)"
                                  value={editJobName}
                                  onChange={(e) => setEditJobName(e.target.value)}
                                  onKeyDown={(e) => {
                                    if (e.key === "Enter") {
                                      e.preventDefault();
                                      void saveJobEdit(j.job_id);
                                    } else if (e.key === "Escape") {
                                      setEditingJobId(null);
                                    }
                                  }}
                                  className="min-h-[30px] text-xs w-full min-w-0"
                                />
                                <Input
                                  aria-label="编辑任务备注"
                                  placeholder="备注 (可选)"
                                  value={editJobNotes}
                                  onChange={(e) => setEditJobNotes(e.target.value)}
                                  onKeyDown={(e) => {
                                    if (e.key === "Enter") {
                                      e.preventDefault();
                                      void saveJobEdit(j.job_id);
                                    } else if (e.key === "Escape") {
                                      setEditingJobId(null);
                                    }
                                  }}
                                  className="min-h-[28px] text-xs w-full min-w-0"
                                />
                              </div>
                            ) : (
                              <>
                                <div className="flex items-center gap-1.5 min-w-0">
                                  <Badge
                                    tone="neutral"
                                    className="shrink-0 tabular-mono px-1.5 py-0.5 text-[11px]"
                                  >
                                    {j.job_type}
                                  </Badge>
                                  {j.name ? (
                                    <span
                                      className="font-bold text-[var(--text)] min-w-0 truncate"
                                      title={j.name}
                                    >
                                      {j.name}
                                    </span>
                                  ) : (
                                    <button
                                      type="button"
                                      onClick={() => onOpenJobConsole(j.job_id)}
                                      className="font-semibold tabular-mono text-[var(--text)] hover:text-[var(--brand)] min-w-0 truncate text-left bg-transparent border-0 p-0 cursor-pointer"
                                      title={j.job_id}
                                    >
                                      {shortId(j.job_id, 14)}
                                    </button>
                                  )}
                                </div>
                                <div
                                  className="text-[11px] text-[var(--text-muted)] tabular-mono truncate mt-0.5"
                                  title={j.job_id}
                                >
                                  {j.name
                                    ? `${shortId(j.job_id, 14)} · ${fmtTimestamp(j.created_at)}`
                                    : fmtTimestamp(j.created_at)}
                                </div>
                                {j.notes && (
                                  <div
                                    className="text-[11px] text-[var(--text-sec)] truncate mt-0.5"
                                    title={j.notes}
                                  >
                                    {j.notes}
                                  </div>
                                )}
                              </>
                            )}
                          </td>
                          <td className="py-2.5 px-2.5 min-w-0">
                            {isEditingJob ? (
                              <div className="flex flex-col gap-1.5 min-w-0">
                                <Input
                                  aria-label="编辑目标模型"
                                  placeholder="目标模型 (可选)"
                                  value={editJobModel}
                                  onChange={(e) => setEditJobModel(e.target.value)}
                                  onKeyDown={(e) => {
                                    if (e.key === "Enter") {
                                      e.preventDefault();
                                      void saveJobEdit(j.job_id);
                                    } else if (e.key === "Escape") {
                                      setEditingJobId(null);
                                    }
                                  }}
                                  className="min-h-[30px] text-xs w-full min-w-0"
                                />
                                <Input
                                  aria-label="编辑版本标识"
                                  placeholder="版本标识 (可选)"
                                  value={editJobRev}
                                  onChange={(e) => setEditJobRev(e.target.value)}
                                  onKeyDown={(e) => {
                                    if (e.key === "Enter") {
                                      e.preventDefault();
                                      void saveJobEdit(j.job_id);
                                    } else if (e.key === "Escape") {
                                      setEditingJobId(null);
                                    }
                                  }}
                                  className="min-h-[28px] text-xs tabular-mono w-full min-w-0"
                                />
                              </div>
                            ) : (
                              <>
                                <div className="flex items-center gap-1.5 min-w-0">
                                  <span
                                    className="font-semibold text-[var(--text)] min-w-0 truncate"
                                    title={target.fullTitle}
                                  >
                                    {target.primary}
                                  </span>
                                  {target.revisionBadge && (
                                    <Badge
                                      tone="brand"
                                      className="shrink-0 tabular-mono px-1.5 py-0.5 text-[11px]"
                                    >
                                      {target.revisionBadge}
                                    </Badge>
                                  )}
                                </div>
                                {target.metaParts.length > 0 && (
                                  <div
                                    className="text-[11px] text-[var(--text-muted)] tabular-mono truncate mt-0.5"
                                    title={target.metaParts.join(" · ")}
                                  >
                                    {target.metaParts.join(" · ")}
                                  </div>
                                )}
                              </>
                            )}
                          </td>
                          <td className="py-2.5 px-2.5 min-w-0">
                            <div className="flex items-center gap-1.5 flex-wrap">
                              {renderJobOutcomeBadge(j)}
                              {j.archived && (
                                <Badge tone="neutral" className="text-[10.5px] px-1.5 py-0.5">
                                  已归档
                                </Badge>
                              )}
                              {baselineJobId === j.job_id && (
                                <Badge tone="neutral" className="text-[10.5px] px-1.5 py-0.5">
                                  基线 A
                                </Badge>
                              )}
                              {candidateJobId === j.job_id && (
                                <Badge tone="brand" className="text-[10.5px] px-1.5 py-0.5">
                                  候选 B
                                </Badge>
                              )}
                              {(j.progress?.live_tps ?? j.peak_output_tps) != null && (
                                <Badge
                                  tone="brand"
                                  className="tabular-mono font-bold text-[11px] px-1.5 py-0.5"
                                >
                                  <Zap className="w-3 h-3" strokeWidth={2} aria-hidden="true" />
                                  <span>{fmtNum(j.progress?.live_tps ?? j.peak_output_tps, 1)} tok/s</span>
                                </Badge>
                              )}
                              {(isActive || (pct > 0 && pct < 100)) && (
                                <div className="inline-flex items-center gap-1.5">
                                  <progress
                                    className="studio-progress w-14"
                                    max={100}
                                    value={pct}
                                    aria-label={`任务 ${j.name || j.job_id} 进度 ${pct}%`}
                                  />
                                  <span className="text-[11px] tabular-mono text-[var(--text-sec)]">
                                    {j.progress?.total_steps && j.progress.total_steps > 1
                                      ? `Step ${j.progress.completed_steps ?? 0}/${j.progress.total_steps} · ${pct}%`
                                      : `${pct}%`}
                                  </span>
                                </div>
                              )}
                              {j.eval_summary?.slice(0, 2).map((ev) => (
                                <Badge
                                  key={ev.eval_id}
                                  tone={ev.passed === false ? "danger" : "success"}
                                  className="tabular-mono font-semibold text-[11px] px-1.5 py-0.5"
                                  title={`${ev.suite_name}${ev.cases_count != null ? ` · ${ev.cases_count} 题` : ""}`}
                                >
                                  {ev.suite_name}{" "}
                                  {ev.correct_rate != null ? `${fmtNum(ev.correct_rate * 100, 1)}%` : ev.status || "—"}
                                </Badge>
                              ))}
                            </div>
                            {j.error_message ? (
                              <div
                                className="text-[11px] text-[var(--crimson)] truncate mt-0.5"
                                title={j.error_message}
                              >
                                {j.error_message}
                              </div>
                            ) : (
                              <div
                                className="text-[11px] text-[var(--text-muted)] tabular-mono truncate mt-0.5"
                                title={outputSummary}
                              >
                                {outputSummary}
                              </div>
                            )}
                          </td>
                          <td className="py-2.5 pl-2.5 pr-4 text-right">
                            <div className="inline-flex items-center justify-end gap-1">
                              {isEditingJob ? (
                                <>
                                  <Button
                                    type="button"
                                    variant="primary"
                                    size="sm"
                                    className="min-h-[28px] px-2 gap-1"
                                    loading={editJobBusy}
                                    onClick={() => void saveJobEdit(j.job_id)}
                                  >
                                    <Check className="w-3.5 h-3.5" strokeWidth={2} aria-hidden="true" />
                                    <span>保存</span>
                                  </Button>
                                  <Button
                                    type="button"
                                    variant="ghost"
                                    size="sm"
                                    className="min-h-[28px] px-2 gap-1"
                                    onClick={() => setEditingJobId(null)}
                                  >
                                    <X className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                                    <span>取消</span>
                                  </Button>
                                </>
                              ) : (
                                <>
                                  <Button
                                    variant="secondary"
                                    size="sm"
                                    className="min-h-[28px] px-2 gap-1"
                                    onClick={() => onOpenJobConsole(j.job_id)}
                                  >
                                    <Terminal className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                                    <span>日志</span>
                                  </Button>
                                  <Button
                                    type="button"
                                    variant="secondary"
                                    size="sm"
                                    className="min-h-[28px] px-2 gap-1"
                                    aria-label={`编辑任务 ${j.name || j.job_id}`}
                                    onClick={() => {
                                      setEditingJobId(j.job_id);
                                      setEditJobName(j.name || "");
                                      setEditJobNotes(j.notes || "");
                                      setEditJobModel(j.model || "");
                                      setEditJobRev(j.revision || "");
                                    }}
                                  >
                                    <Edit3 className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                                    <span>编辑</span>
                                  </Button>
                                  {isActive ? (
                                    <Button
                                      variant="danger"
                                      size="sm"
                                      className="min-h-[28px] px-2 gap-1"
                                      loading={cancellingJobId === j.job_id}
                                      onClick={() => handleCancel(j.job_id)}
                                    >
                                      <StopCircle className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                                      <span>取消</span>
                                    </Button>
                                  ) : (
                                    <Button
                                      type="button"
                                      variant="danger"
                                      size="sm"
                                      className="min-h-[28px] px-2 gap-1"
                                      aria-label={`删除任务 ${j.name || j.job_id}`}
                                      title="永久删除任务及其产出记录"
                                      onClick={() => onDeleteJob(j)}
                                    >
                                      <Trash2 className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                                      <span>删除</span>
                                    </Button>
                                  )}
                                  <Button
                                    type="button"
                                    variant="secondary"
                                    size="sm"
                                    className="min-h-[28px] w-7 px-0"
                                    aria-label="更多任务操作"
                                    title="更多操作（版本对比 / 复用配置）"
                                    {...(supportsNativePopover
                                      ? ({ popoverTarget: popoverId } as any)
                                      : {
                                          "aria-expanded": fallbackPopoverId === popoverId,
                                          onClick: () =>
                                            setFallbackPopoverId((prev) =>
                                              prev === popoverId ? null : popoverId
                                            ),
                                        })}
                                  >
                                    <MoreHorizontal className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                                  </Button>
                                  {(supportsNativePopover || fallbackPopoverId === popoverId) && (
                                    <div
                                      id={popoverId}
                                      {...(supportsNativePopover
                                        ? ({ popover: "auto" } as any)
                                        : { role: "region" })}
                                      aria-label="更多任务操作"
                                      className={cn(
                                        supportsNativePopover
                                          ? "row-action-popover"
                                          : "row-action-popover-fallback",
                                        "text-left"
                                      )}
                                    >
                                      <div className="flex flex-col gap-0.5 text-xs">
                                        {canAssignCompare && (
                                          <>
                                            <button
                                              type="button"
                                              className={cn(
                                                "w-full flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-[6px] border-0 cursor-pointer text-left transition-colors",
                                                baselineJobId === j.job_id
                                                  ? "bg-[var(--brand-soft)] text-[var(--brand)] font-semibold"
                                                  : "bg-transparent text-[var(--text)] hover:bg-[var(--surface-subtle)]"
                                              )}
                                              onClick={() => {
                                                if (baselineJobId === j.job_id) onClearBase?.();
                                                else onSelectJobAsBase(j);
                                                closeRowPopover(popoverId);
                                              }}
                                            >
                                              <span>{baselineJobId === j.job_id ? "取消基线 A" : "设为基线 A"}</span>
                                              {baselineJobId === j.job_id && (
                                                <Check className="w-3.5 h-3.5 shrink-0" strokeWidth={2} aria-hidden="true" />
                                              )}
                                            </button>
                                            <button
                                              type="button"
                                              className={cn(
                                                "w-full flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-[6px] border-0 cursor-pointer text-left transition-colors",
                                                candidateJobId === j.job_id
                                                  ? "bg-[var(--brand-soft)] text-[var(--brand)] font-semibold"
                                                  : "bg-transparent text-[var(--text)] hover:bg-[var(--surface-subtle)]"
                                              )}
                                              onClick={() => {
                                                if (candidateJobId === j.job_id) onClearCand?.();
                                                else onSelectJobAsCand(j);
                                                closeRowPopover(popoverId);
                                              }}
                                            >
                                              <span>{candidateJobId === j.job_id ? "取消候选 B" : "设为候选 B"}</span>
                                              {candidateJobId === j.job_id && (
                                                <Check className="w-3.5 h-3.5 shrink-0" strokeWidth={2} aria-hidden="true" />
                                              )}
                                            </button>
                                            <div className="my-1 border-t border-[var(--border)]" />
                                          </>
                                        )}
                                        <button
                                          type="button"
                                          disabled={reusingJobId === j.job_id}
                                          className="w-full flex items-center gap-2 px-2.5 py-1.5 rounded-[6px] border-0 bg-transparent text-[var(--text)] hover:bg-[var(--surface-subtle)] disabled:opacity-50 cursor-pointer text-left transition-colors"
                                          onClick={() => {
                                            closeRowPopover(popoverId);
                                            void handleReuse(j.job_id);
                                          }}
                                        >
                                          <RotateCcw className="w-3.5 h-3.5 shrink-0" strokeWidth={1.75} aria-hidden="true" />
                                          <span>复用配置复跑</span>
                                        </button>
                                        {!isActive && (
                                          <button
                                            type="button"
                                            className="w-full flex items-center gap-2 px-2.5 py-1.5 rounded-[6px] border-0 bg-transparent text-[var(--text)] hover:bg-[var(--surface-subtle)] cursor-pointer text-left transition-colors"
                                            onClick={() => {
                                              closeRowPopover(popoverId);
                                              void handleToggleJobArchive(j);
                                            }}
                                          >
                                            {j.archived ? (
                                              <>
                                                <ArchiveRestore className="w-3.5 h-3.5 shrink-0" strokeWidth={1.75} aria-hidden="true" />
                                                <span>取消归档</span>
                                              </>
                                            ) : (
                                              <>
                                                <Archive className="w-3.5 h-3.5 shrink-0" strokeWidth={1.75} aria-hidden="true" />
                                                <span>归档</span>
                                              </>
                                            )}
                                          </button>
                                        )}
                                      </div>
                                    </div>
                                  )}
                                </>
                              )}
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <div className="px-5 py-3 border-t border-[var(--border)] flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--text-muted)]">
                <span>
                  {jobsHasMore
                    ? `已加载 ${filteredJobs.length} 条任务 · 服务端尚有下一页匹配记录`
                    : `已显示全部 ${filteredJobs.length} 条匹配任务`}
                </span>
                {jobsHasMore && (
                  <Button
                    type="button"
                    variant="secondary"
                    size="sm"
                    loading={jobsLoading}
                    onClick={onLoadMoreJobs}
                  >
                    加载更多任务
                  </Button>
                )}
              </div>
            </>
          )}
        </Card>
      )}

      {/* TAB 2: SESSIONS */}
      {activeTab === "sessions" && (
        <Card className="overflow-hidden">
          {sessionsError ? (
            <div className="p-6 text-center text-xs text-[var(--crimson)] flex flex-col items-center gap-2">
              <XCircle className="w-5 h-5" strokeWidth={1.75} aria-hidden="true" />
              <span>加载会话历史失败：{sessionsError}</span>
              <Button variant="secondary" size="sm" onClick={onRetrySessions}>
                重试加载
              </Button>
            </div>
          ) : sessions.length === 0 ? (
            <EmptyState
              icon={Layers}
              title={
                sessionsLoading
                  ? "正在向服务端查询历史会话..."
                  : hasActiveFilters
                  ? "当前筛选条件下服务端无匹配会话。"
                  : "暂无服务会话记录"
              }
              description="每次推理服务上线会自动建立一个会话，压测与正确性校验结果都会归档到对应会话。"
            >
              {hasActiveFilters && !sessionsLoading && (
                <Button type="button" variant="secondary" size="sm" onClick={handleClearFilters}>
                  清空筛选
                </Button>
              )}
            </EmptyState>
          ) : (
            <>
              {/* A09 Multi-Session Trend Selection Strip */}
              <div className="px-4 py-2.5 border-b border-[var(--border)] bg-[var(--surface-subtle)]/60 flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-semibold text-[var(--text-sec)]">
                    多版本趋势选择：已勾选 {trendSelectedIds.length} 个会话
                  </span>
                  {trendSelectedIds.length > 0 && (
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      onClick={() => {
                        setTrendSelectedIds([]);
                        setTrendBaselineId("");
                      }}
                    >
                      清空勾选
                    </Button>
                  )}
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <Select
                    value={trendSortBy}
                    onValueChange={(v) => setTrendSortBy(v as "input_order" | "time")}
                  >
                    <SelectTrigger className="h-8 w-28 text-xs">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="input_order">按勾选顺序</SelectItem>
                      <SelectItem value="time">按时间排序</SelectItem>
                    </SelectContent>
                  </Select>
                  <Input
                    aria-label="吞吐下降阈值百分比"
                    placeholder="吞吐降幅%"
                    value={trendMaxDropPct}
                    onChange={(e) => setTrendMaxDropPct(e.target.value)}
                    className="h-8 w-24 text-xs tabular-mono"
                  />
                  <Input
                    aria-label="单卡小时价"
                    placeholder="单卡/h价格"
                    value={trendGpuPrice}
                    onChange={(e) => setTrendGpuPrice(e.target.value)}
                    className="h-8 w-24 text-xs tabular-mono"
                  />
                  <Button
                    type="button"
                    variant="secondary"
                    size="sm"
                    disabled={trendSelectedIds.length < 2}
                    onClick={() => setPlotCompareOpen(true)}
                  >
                    <BarChart3 className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                    <span>plot-metrics 对比 ({trendSelectedIds.length})</span>
                  </Button>
                  <Button
                    type="button"
                    variant="primary"
                    size="sm"
                    disabled={trendSelectedIds.length < 2}
                    loading={trendLoading}
                    onClick={() => void loadTrendReport()}
                  >
                    <TrendingUp className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                    <span>查看版本趋势 ({trendSelectedIds.length})</span>
                  </Button>
                </div>
              </div>

              <div tabIndex={0} role="region" aria-label="历史服务会话列表" className="history-table-wrap">
                <table
                  className="history-table history-table-sessions text-[12.5px] tabular-nums"
                  style={{
                    ["--label-1" as any]: '"趋势"',
                    ["--label-2" as any]: '"会话 / 模型与版本"',
                    ["--label-3" as any]: '"状态 / 时间"',
                    ["--label-4" as any]: '"产出 / 峰值"',
                    ["--label-5" as any]: '"操作"',
                  }}
                >
                  <colgroup>
                    <col className="w-[44px]" />
                    <col />
                    <col className="w-[132px]" />
                    <col className="w-[144px]" />
                    <col className="w-[300px]" />
                  </colgroup>
                  <thead className="bg-[var(--surface-subtle)] text-[var(--text-muted)] text-[11px] uppercase tracking-wider border-b border-[var(--border)]">
                    <tr>
                      <th scope="col" className="py-2.5 pl-3 pr-1.5 text-center font-semibold">趋势</th>
                      <th scope="col" className="py-2.5 px-2.5 text-left font-semibold">模型与版本</th>
                      <th scope="col" className="py-2.5 px-2.5 text-left font-semibold">状态 / 时间</th>
                      <th scope="col" className="py-2.5 px-2.5 text-right font-semibold">吞吐 / 评测</th>
                      <th scope="col" className="py-2.5 pl-2.5 pr-4 text-right font-semibold">操作</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border)]">
                    {filteredSessions.map((s) => {
                      const isEditing = editingSid === s.session_id;
                      const isBase = s.session_id === baseSessionId;
                      const isCand = s.session_id === candSessionId;
                      const trendOrderIdx = trendSelectedIds.indexOf(s.session_id);
                      const isTrendChecked = trendOrderIdx >= 0;
                      const sessPopoverId = `session-actions-${s.session_id.replace(/[^a-zA-Z0-9_-]/g, "_")}`;
                      const target = formatTargetIdentity(
                        {
                          name: s.name,
                          model: s.model,
                          revision: s.revision,
                          session_id: s.session_id,
                          target_label: s.target_label,
                          base_url: s.base_url,
                        },
                        { includeHost: true }
                      );

                      return (
                        <tr
                          key={s.session_id}
                          className={cn(
                            "hover:bg-[var(--surface-subtle)]",
                            (isBase || isCand || isTrendChecked) && "bg-[var(--brand-soft)]/50"
                          )}
                        >
                          <td className="py-2.5 pl-3 pr-1.5 text-center">
                            <input
                              type="checkbox"
                              aria-label={`选择会话 ${s.name} 加入版本趋势`}
                              checked={isTrendChecked}
                              onChange={() => toggleTrendSession(s.session_id)}
                              className="h-4 w-4 cursor-pointer accent-[var(--brand)]"
                            />
                            {isTrendChecked && (
                              <div className="text-[10px] font-bold text-[var(--brand)] tabular-mono">
                                #{trendOrderIdx + 1}
                              </div>
                            )}
                          </td>
                          <td className="py-2.5 px-2.5 min-w-0">
                            {isEditing ? (
                              <div className="flex flex-col gap-1.5 min-w-0">
                                <div className="grid grid-cols-2 gap-1.5">
                                  <Input
                                    aria-label="编辑目标模型"
                                    placeholder="模型名 (可选)"
                                    value={editModel}
                                    onChange={(e) => setEditModel(e.target.value)}
                                    onKeyDown={(e) => {
                                      if (e.key === "Enter") {
                                        e.preventDefault();
                                        void saveEdit(s.session_id);
                                      } else if (e.key === "Escape") {
                                        setEditingSid(null);
                                      }
                                    }}
                                    className="min-h-[30px] text-xs w-full min-w-0"
                                  />
                                  <Input
                                    aria-label="编辑版本标识"
                                    value={editRev}
                                    onChange={(e) => setEditRev(e.target.value)}
                                    onKeyDown={(e) => {
                                      if (e.key === "Enter") {
                                        e.preventDefault();
                                        void saveEdit(s.session_id);
                                      } else if (e.key === "Escape") {
                                        setEditingSid(null);
                                      }
                                    }}
                                    placeholder="版本标识 (可选)"
                                    className="min-h-[30px] text-xs tabular-mono w-full min-w-0"
                                  />
                                </div>
                                <div className="grid grid-cols-2 gap-1.5">
                                  <Input
                                    aria-label="编辑记录名称"
                                    placeholder="显示名称"
                                    value={editName}
                                    onChange={(e) => setEditName(e.target.value)}
                                    onKeyDown={(e) => {
                                      if (e.key === "Enter") {
                                        e.preventDefault();
                                        void saveEdit(s.session_id);
                                      } else if (e.key === "Escape") {
                                        setEditingSid(null);
                                      }
                                    }}
                                    className="min-h-[28px] text-xs w-full min-w-0"
                                  />
                                  <Input
                                    aria-label="编辑备注"
                                    placeholder="备注 (可选)"
                                    value={editNotes}
                                    onChange={(e) => setEditNotes(e.target.value)}
                                    onKeyDown={(e) => {
                                      if (e.key === "Enter") {
                                        e.preventDefault();
                                        void saveEdit(s.session_id);
                                      } else if (e.key === "Escape") {
                                        setEditingSid(null);
                                      }
                                    }}
                                    className="min-h-[28px] text-xs w-full min-w-0"
                                  />
                                </div>
                              </div>
                            ) : (
                              <>
                                <div className="flex items-center gap-1.5 min-w-0">
                                  {s.is_baseline && (
                                    <Badge
                                      tone="brand"
                                      className="shrink-0 tabular-mono px-1.5 py-0.5 text-[11px]"
                                    >
                                      <Pin className="w-3 h-3" strokeWidth={2} aria-hidden="true" />
                                      <span>默认基线</span>
                                    </Badge>
                                  )}
                                  {s.archived && (
                                    <Badge tone="neutral" className="shrink-0 px-1.5 py-0.5 text-[11px]">
                                      已归档
                                    </Badge>
                                  )}
                                  {isBase && (
                                    <Badge tone="neutral" className="shrink-0 px-1.5 py-0.5 text-[11px]">
                                      A
                                    </Badge>
                                  )}
                                  {isCand && (
                                    <Badge tone="brand" className="shrink-0 px-1.5 py-0.5 text-[11px]">
                                      B
                                    </Badge>
                                  )}
                                  <span
                                    className="font-bold text-[var(--text)] min-w-0 truncate"
                                    title={target.fullTitle}
                                  >
                                    {target.primary}
                                  </span>
                                  {target.revisionBadge && (
                                    <Badge
                                      tone="brand"
                                      className="shrink-0 tabular-mono px-1.5 py-0.5 text-[11px]"
                                    >
                                      {target.revisionBadge}
                                    </Badge>
                                  )}
                                </div>
                                <div
                                  className="text-[11px] text-[var(--text-muted)] tabular-mono truncate mt-0.5"
                                  title={`${s.session_id} · ${s.base_url}`}
                                >
                                  {target.metaParts.join(" · ") || shortId(s.session_id, 18)}
                                </div>
                                {s.notes && (
                                  <div
                                    className="text-[11px] text-[var(--text-sec)] truncate mt-0.5"
                                    title={s.notes}
                                  >
                                    {s.notes}
                                  </div>
                                )}
                              </>
                            )}
                          </td>

                          <td className="py-2.5 px-2.5">
                            <Badge
                              tone={s.status === "online" ? "success" : "neutral"}
                              className="tabular-mono px-1.5 py-0.5 text-[11px]"
                            >
                              {s.status === "online" ? "在线" : "离线"} · {s.mode}
                            </Badge>
                            <div className="text-[11px] text-[var(--text-muted)] tabular-mono mt-0.5 truncate">
                              {fmtTimestamp(s.started_at)}
                            </div>
                          </td>

                          <td className="py-2.5 px-2.5 text-right">
                            <div className="font-bold tabular-mono text-[var(--text)] truncate">
                              {s.peak_output_tps != null ? `${fmtNum(s.peak_output_tps, 1)} tok/s` : "—"}
                            </div>
                            {s.eval_brief && Object.keys(s.eval_brief).length > 0 && (
                              <div className="mt-0.5 flex flex-col items-end gap-0.5">
                                {Object.entries(s.eval_brief)
                                  .slice(0, 2)
                                  .map(([suiteName, ev]) => (
                                    <span
                                      key={ev.eval_id || suiteName}
                                      className={cn(
                                        "text-[11px] font-semibold tabular-mono truncate max-w-full",
                                        ev.passed === false
                                          ? "text-[var(--crimson)]"
                                          : "text-[var(--emerald)]"
                                      )}
                                    >
                                      {suiteName}{" "}
                                      {ev.correct_rate != null
                                        ? `${fmtNum(ev.correct_rate * 100, 1)}%`
                                        : ev.status || "—"}
                                    </span>
                                  ))}
                              </div>
                            )}
                            <div className="text-[11px] text-[var(--text-muted)] tabular-mono mt-0.5">
                              {s.bench_count}B / {s.eval_count}E
                            </div>
                          </td>

                          <td className="py-2.5 pl-2.5 pr-4 text-right">
                            <div className="inline-flex items-center justify-end gap-1">
                              {isEditing ? (
                                <>
                                  <Button
                                    variant="primary"
                                    size="sm"
                                    className="min-h-[28px] px-2 gap-1"
                                    loading={editBusy}
                                    onClick={() => saveEdit(s.session_id)}
                                  >
                                    <Check className="w-3.5 h-3.5" strokeWidth={2} aria-hidden="true" />
                                    <span>保存</span>
                                  </Button>
                                  <Button
                                    variant="ghost"
                                    size="sm"
                                    className="min-h-[28px] px-2 gap-1"
                                    onClick={() => setEditingSid(null)}
                                  >
                                    <X className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                                    <span>取消</span>
                                  </Button>
                                </>
                              ) : (
                                <>
                                  <Button
                                    type="button"
                                    variant={isBase ? "primary" : "secondary"}
                                    size="sm"
                                    className="min-h-[28px] px-2"
                                    aria-label={isBase ? `取消基线 A (${s.name})` : `设为基线 A (${s.name})`}
                                    title={isBase ? "点击取消基线 A" : "设为基线 A"}
                                    onClick={() => (isBase ? onClearBase?.() : onSelectAsBase(s.session_id, s))}
                                  >
                                    {isBase ? "取消 A" : "基线 A"}
                                  </Button>
                                  <Button
                                    type="button"
                                    variant={isCand ? "primary" : "secondary"}
                                    size="sm"
                                    className="min-h-[28px] px-2"
                                    aria-label={isCand ? `取消候选 B (${s.name})` : `设为候选 B (${s.name})`}
                                    title={isCand ? "点击取消候选 B" : "设为候选 B"}
                                    onClick={() => (isCand ? onClearCand?.() : onSelectAsCand(s.session_id, s))}
                                  >
                                    {isCand ? "取消 B" : "候选 B"}
                                  </Button>
                                  <Button
                                    type="button"
                                    variant="secondary"
                                    size="sm"
                                    className="min-h-[28px] px-2 gap-1"
                                    aria-label={`编辑记录 ${s.name}`}
                                    onClick={() => {
                                      setEditingSid(s.session_id);
                                      setEditName(s.name);
                                      setEditModel(s.model || "");
                                      setEditRev(s.revision || "");
                                      setEditNotes(s.notes || "");
                                    }}
                                  >
                                    <Edit3 className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                                    <span>编辑</span>
                                  </Button>
                                  <Button
                                    type="button"
                                    variant="danger"
                                    size="sm"
                                    className="min-h-[28px] px-2 gap-1"
                                    aria-label={`删除记录 ${s.name}`}
                                    title="永久删除记录"
                                    onClick={() => onDeleteSession(s)}
                                  >
                                    <Trash2 className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                                    <span>删除</span>
                                  </Button>
                                  <Button
                                    type="button"
                                    variant="secondary"
                                    size="sm"
                                    className="min-h-[28px] w-7 px-0"
                                    aria-label="更多操作"
                                    title="更多操作（设为默认基线 / 归档）"
                                    {...(supportsNativePopover
                                      ? ({ popoverTarget: sessPopoverId } as any)
                                      : {
                                          "aria-expanded": fallbackPopoverId === sessPopoverId,
                                          onClick: () =>
                                            setFallbackPopoverId((prev) =>
                                              prev === sessPopoverId ? null : sessPopoverId
                                            ),
                                        })}
                                  >
                                    <MoreHorizontal className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                                  </Button>
                                  {(supportsNativePopover || fallbackPopoverId === sessPopoverId) && (
                                    <div
                                      id={sessPopoverId}
                                      {...(supportsNativePopover
                                        ? ({ popover: "auto" } as any)
                                        : { role: "region" })}
                                      aria-label="更多版本记录操作"
                                      className={cn(
                                        supportsNativePopover
                                          ? "row-action-popover"
                                          : "row-action-popover-fallback",
                                        "text-left"
                                      )}
                                    >
                                      <div className="flex flex-col gap-0.5 text-xs">
                                        {!s.is_baseline && (
                                          <button
                                            type="button"
                                            className="w-full flex items-center gap-2 px-2.5 py-1.5 rounded-[6px] border-0 bg-transparent text-[var(--text)] hover:bg-[var(--surface-subtle)] cursor-pointer text-left transition-colors"
                                            onClick={() => {
                                              closeRowPopover(sessPopoverId);
                                              void onPinBaseline(s.session_id);
                                            }}
                                          >
                                            <Pin className="w-3.5 h-3.5 shrink-0" strokeWidth={1.75} aria-hidden="true" />
                                            <span>设为默认基线</span>
                                          </button>
                                        )}
                                        <button
                                          type="button"
                                          className="w-full flex items-center gap-2 px-2.5 py-1.5 rounded-[6px] border-0 bg-transparent text-[var(--text)] hover:bg-[var(--surface-subtle)] cursor-pointer text-left transition-colors"
                                          onClick={() => {
                                            closeRowPopover(sessPopoverId);
                                            void handleToggleSessionArchive(s);
                                          }}
                                        >
                                          {s.archived ? (
                                            <>
                                              <ArchiveRestore className="w-3.5 h-3.5 shrink-0" strokeWidth={1.75} aria-hidden="true" />
                                              <span>取消归档</span>
                                            </>
                                          ) : (
                                            <>
                                              <Archive className="w-3.5 h-3.5 shrink-0" strokeWidth={1.75} aria-hidden="true" />
                                              <span>归档</span>
                                            </>
                                          )}
                                        </button>
                                      </div>
                                    </div>
                                  )}
                                </>
                              )}
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <div className="px-5 py-3 border-t border-[var(--border)] flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--text-muted)]">
                <span>
                  {sessionsHasMore
                    ? `已加载 ${filteredSessions.length} 条会话 · 服务端尚有下一页匹配记录`
                    : `已显示全部 ${filteredSessions.length} 条匹配会话`}
                </span>
                {sessionsHasMore && (
                  <Button
                    type="button"
                    variant="secondary"
                    size="sm"
                    loading={sessionsLoading}
                    onClick={onLoadMoreSessions}
                  >
                    加载更多会话
                  </Button>
                )}
              </div>
            </>
          )}
        </Card>
      )}
      {/* A09 MULTI-VERSION TREND SHEET */}
      <Sheet open={trendOpen} onOpenChange={setTrendOpen}>
        <SheetContent className="max-w-4xl">
          <SheetHeader>
            <SheetTitle>多版本历史趋势分析</SheetTitle>
            <SheetDescription>
              按模型与归一化负载分组对比吞吐、延迟、准确率及每卡成本；支持一键跳转首次退化 A/B 任务对。
            </SheetDescription>
          </SheetHeader>
          <div className="flex-1 overflow-y-auto px-5 py-4 space-y-4 text-xs">
            <div className="grid grid-cols-1 sm:grid-cols-4 gap-2 items-end">
              <div className="sm:col-span-2">
                <Label className="mb-1 block">固定对比基线</Label>
                <Select
                  value={trendBaselineId || trendSelectedIds[0] || ""}
                  onValueChange={(v) => setTrendBaselineId(v)}
                >
                  <SelectTrigger>
                    <SelectValue placeholder="选择基线版本" />
                  </SelectTrigger>
                  <SelectContent>
                    {trendSelectedIds.map((sid, idx) => {
                      const found = sessions.find((s) => s.session_id === sid);
                      return (
                        <SelectItem key={sid} value={sid}>
                          #{idx + 1} · {found?.revision || found?.name || shortId(sid, 16)}
                        </SelectItem>
                      );
                    })}
                  </SelectContent>
                </Select>
              </div>
              <div>
                <Label className="mb-1 block">币种</Label>
                <Input
                  value={trendCurrency}
                  onChange={(e) => setTrendCurrency(e.target.value)}
                  className="h-9 text-xs tabular-mono"
                />
              </div>
              <div>
                <Button
                  type="button"
                  variant="primary"
                  size="sm"
                  className="w-full"
                  loading={trendLoading}
                  onClick={() => void loadTrendReport()}
                >
                  刷新趋势
                </Button>
              </div>
            </div>

            {trendLoading && (
              <div className="py-8 text-center text-[var(--text-muted)]">正在计算多版本趋势…</div>
            )}
            {trendError && (
              <div className="rounded-[8px] border border-[var(--crimson)]/30 bg-[var(--crimson-soft)] px-3 py-2 text-[var(--crimson)]">
                {trendError}
              </div>
            )}

            {!trendLoading && !trendError && trendData && (
              <>
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-[10px] border border-[var(--border)] bg-[var(--surface-subtle)]/50 p-3">
                  <div className="flex flex-wrap items-center gap-2">
                    <Badge
                      tone={
                        trendData.verdict === "pass"
                          ? "success"
                          : trendData.verdict === "fail"
                          ? "danger"
                          : trendData.verdict === "incomplete"
                          ? "warning"
                          : "neutral"
                      }
                    >
                      verdict={trendData.verdict} (exit {trendData.exit_code})
                    </Badge>
                    <span className="text-[var(--text-muted)]">
                      {trendData.methodology?.note || "多轮指标取中位数；不同负载模式与种子严格分组"}
                    </span>
                  </div>
                </div>

                {trendData.first_regression && (
                  <div className="rounded-[10px] border border-[var(--crimson)]/40 bg-[var(--crimson-soft)] p-3 flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <div className="font-bold text-[var(--crimson)]">
                        首次触发退化：{trendData.first_regression.candidate_version_label || `#${trendData.first_regression.version_index + 1}`} · {trendData.first_regression.load_key}
                      </div>
                      <div className="text-[11px] text-[var(--text-secondary)]">
                        触发规则：{(trendData.first_regression.triggered_rules || []).join(", ") || "threshold"}
                      </div>
                    </div>
                    {trendData.first_regression.baseline_session_id &&
                      trendData.first_regression.candidate_session_id && (
                        <Button
                          type="button"
                          variant="primary"
                          size="sm"
                          onClick={() => {
                            const fr = trendData.first_regression!;
                            setTrendOpen(false);
                            onJumpToComparePair(
                              fr.baseline_session_id!,
                              fr.candidate_session_id!,
                              fr.baseline_job_id,
                              fr.candidate_job_id
                            );
                          }}
                        >
                          <GitCompareArrows className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                          <span>跳转精确 A/B 对比</span>
                        </Button>
                      )}
                  </div>
                )}

                {(trendData.swapped_regressions?.length ?? 0) > 0 && (
                  <div className="rounded-[10px] border border-[var(--amber)] bg-[var(--amber-soft)] p-3 text-[var(--amber)]">
                    <div className="font-semibold">检测到同准确率互换退化题目</div>
                    <div className="text-[11px] mt-0.5">
                      部分版本总准确率持平但存在个例 Pass→Fail 退化，请在下方各组与 A/B 对比中逐题核查。
                    </div>
                  </div>
                )}

                {trendData.groups.map((grp) => {
                  const isPerf = grp.kind === "performance";
                  const chartData = grp.points.map((pt) => ({
                    name: pt.display_label || pt.version_label,
                    output_tps: pt.gap ? null : pt.metrics?.output_throughput_tps ?? null,
                    ttft_ms: pt.gap ? null : pt.metrics?.ttft_ms ?? null,
                    accuracy_pct:
                      pt.gap || pt.metrics?.accuracy == null ? null : Number((pt.metrics.accuracy * 100).toFixed(2)),
                  }));
                  return (
                    <div
                      key={grp.group_id}
                      className="rounded-[10px] border border-[var(--border)] bg-[var(--surface)] overflow-hidden"
                    >
                      <div className="px-4 py-2.5 border-b border-[var(--border)] bg-[var(--surface-subtle)] flex flex-wrap items-center justify-between gap-2">
                        <div>
                          <span className="font-bold text-[var(--text)]">
                            {grp.model || "未知模型"} · {grp.workload_label || grp.load_key}
                          </span>
                          <Badge tone="neutral" className="ml-2 tabular-mono">
                            {grp.kind}
                          </Badge>
                        </div>
                        {grp.first_regression?.baseline_session_id &&
                          grp.first_regression?.candidate_session_id && (
                            <Button
                              type="button"
                              variant="secondary"
                              size="sm"
                              onClick={() => {
                                const fr = grp.first_regression!;
                                setTrendOpen(false);
                                onJumpToComparePair(
                                  fr.baseline_session_id!,
                                  fr.candidate_session_id!,
                                  fr.baseline_job_id,
                                  fr.candidate_job_id
                                );
                              }}
                            >
                              跳转该组退化对比
                            </Button>
                          )}
                      </div>

                      {grp.hardware_diffs && grp.hardware_diffs.length > 0 && (
                        <div className="px-4 py-2 border-b border-[var(--border)] text-[11px] text-[var(--text-muted)]">
                          硬件/参数差异：
                          {grp.hardware_diffs.map((d) => d.field).join(", ")}
                        </div>
                      )}

                      <div className="h-44 px-3 pt-3">
                        <ResponsiveContainer width="100%" height="100%">
                          <LineChart data={chartData}>
                            <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                            <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                            <YAxis tick={{ fontSize: 11 }} />
                            <Tooltip />
                            <Legend wrapperStyle={{ fontSize: 11 }} />
                            {isPerf ? (
                              <Line
                                type="monotone"
                                dataKey="output_tps"
                                name="输出吞吐 (tok/s)"
                                stroke="var(--brand)"
                                strokeWidth={2}
                                connectNulls={false}
                                isAnimationActive={false}
                              />
                            ) : (
                              <Line
                                type="monotone"
                                dataKey="accuracy_pct"
                                name="准确率 (%)"
                                stroke="var(--brand)"
                                strokeWidth={2}
                                connectNulls={false}
                                isAnimationActive={false}
                              />
                            )}
                          </LineChart>
                        </ResponsiveContainer>
                      </div>

                      <div className="overflow-x-auto border-t border-[var(--border)]">
                        <table className="w-full border-collapse text-xs tabular-nums whitespace-nowrap">
                          <thead className="bg-[var(--surface-subtle)] text-[var(--text-muted)] border-b border-[var(--border)]">
                            <tr>
                              <th scope="col" className="py-2 px-3 text-left">版本 / 提交</th>
                              {isPerf ? (
                                <>
                                  <th scope="col" className="py-2 px-2 text-right">输出 tok/s</th>
                                  <th scope="col" className="py-2 px-2 text-right">TTFT ms</th>
                                  <th scope="col" className="py-2 px-2 text-right">TPOT ms</th>
                                  <th scope="col" className="py-2 px-2 text-right">每卡 tok/s</th>
                                  <th scope="col" className="py-2 px-2 text-right">百万 token 成本</th>
                                </>
                              ) : (
                                <th scope="col" className="py-2 px-2 text-right">准确率</th>
                              )}
                              <th scope="col" className="py-2 px-3 text-center">状态 / 操作</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[var(--border)]">
                            {grp.points.map((pt) => (
                              <tr key={`${grp.group_id}-${pt.submission_id}`}>
                                <td className="py-2 px-3 font-medium">
                                  {pt.display_label}
                                  {pt.is_baseline && (
                                    <Badge tone="brand" className="ml-1.5">基线</Badge>
                                  )}
                                  {pt.gap && (
                                    <div className="text-[10px] text-[var(--amber)]">
                                      缺测断点：{(pt.gap_reasons || []).join("; ") || "missing_rounds"}
                                    </div>
                                  )}
                                </td>
                                {isPerf ? (
                                  <>
                                    <td className="py-2 px-2 text-right tabular-mono">
                                      {pt.gap || pt.metrics?.output_throughput_tps == null
                                        ? "—"
                                        : fmtNum(pt.metrics.output_throughput_tps, 1)}
                                    </td>
                                    <td className="py-2 px-2 text-right tabular-mono">
                                      {pt.gap || pt.metrics?.ttft_ms == null ? "—" : fmtNum(pt.metrics.ttft_ms, 2)}
                                    </td>
                                    <td className="py-2 px-2 text-right tabular-mono">
                                      {pt.gap || pt.metrics?.tpot_ms == null ? "—" : fmtNum(pt.metrics.tpot_ms, 2)}
                                    </td>
                                    <td className="py-2 px-2 text-right tabular-mono">
                                      {pt.gap || pt.efficiency?.throughput_per_gpu_tps == null
                                        ? "—"
                                        : fmtNum(pt.efficiency.throughput_per_gpu_tps, 1)}
                                    </td>
                                    <td className="py-2 px-2 text-right tabular-mono">
                                      {pt.gap || pt.efficiency?.cost_per_1m_output_tokens == null
                                        ? "—"
                                        : `${fmtNum(pt.efficiency.cost_per_1m_output_tokens, 2)} ${
                                            pt.efficiency.currency || ""
                                          }`}
                                    </td>
                                  </>
                                ) : (
                                  <td className="py-2 px-2 text-right tabular-mono">
                                    {pt.gap || pt.metrics?.accuracy == null
                                      ? "—"
                                      : `${fmtNum(pt.metrics.accuracy * 100, 1)}%`}
                                  </td>
                                )}
                                <td className="py-2 px-3 text-center">
                                  <div className="inline-flex items-center gap-1.5">
                                    <Badge
                                      tone={
                                        pt.gap
                                          ? "warning"
                                          : pt.verdict === "fail"
                                          ? "danger"
                                          : pt.verdict === "pass"
                                          ? "success"
                                          : "neutral"
                                      }
                                    >
                                      {pt.gap ? "gap" : pt.verdict || pt.status}
                                    </Badge>
                                    {!pt.is_baseline && pt.vs_baseline?.jump?.baseline_session_id && pt.vs_baseline?.jump?.candidate_session_id && (
                                      <button
                                        type="button"
                                        onClick={() => {
                                          const jp = pt.vs_baseline!.jump!;
                                          setTrendOpen(false);
                                          onJumpToComparePair(
                                            jp.baseline_session_id!,
                                            jp.candidate_session_id!,
                                            jp.baseline_job_id,
                                            jp.candidate_job_id
                                          );
                                        }}
                                        className="text-[11px] font-semibold text-[var(--brand)] bg-transparent border-0 cursor-pointer p-0 hover:underline"
                                      >
                                        对比 A/B
                                      </button>
                                    )}
                                  </div>
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  );
                })}
              </>
            )}
          </div>
        </SheetContent>
      </Sheet>

      {/* MULTI-SESSION PLOT-METRICS SHEET */}
      <Sheet open={plotCompareOpen} onOpenChange={setPlotCompareOpen}>
        <SheetContent className="max-w-6xl">
          <SheetHeader>
            <SheetTitle>多会话 plot-metrics 性能对比</SheetTitle>
            <SheetDescription>
              复用 aib plot-metrics 交互引擎对比已勾选的多个服务会话，支持基线切换、Pareto 前沿、SLO 阈值线及独立 HTML 导出。
            </SheetDescription>
          </SheetHeader>
          <div className="flex-1 overflow-y-auto px-5 py-4 space-y-4 text-xs">
            {trendSelectedIds.length >= 2 && (
              <>
                <div className="max-w-sm">
                  <Label className="mb-1 block">基线参考会话 (Baseline)</Label>
                  <Select
                    value={trendBaselineId || trendSelectedIds[0] || ""}
                    onValueChange={(v) => setTrendBaselineId(v)}
                  >
                    <SelectTrigger>
                      <SelectValue placeholder="选择基线会话" />
                    </SelectTrigger>
                    <SelectContent>
                      {trendSelectedIds.map((sid, idx) => {
                        const found = sessions.find((s) => s.session_id === sid);
                        return (
                          <SelectItem key={sid} value={sid}>
                            #{idx + 1} · {found ? formatSessionShortLabel(found) : shortId(sid, 16)}
                          </SelectItem>
                        );
                      })}
                    </SelectContent>
                  </Select>
                </div>

                <PlotMetricsFrame
                  sessionIds={trendSelectedIds}
                  baselineSessionId={trendBaselineId || trendSelectedIds[0]}
                  title="多会话 plot-metrics 性能对比"
                  subtitle="复用 aib plot-metrics 交互引擎对比已勾选的多个服务会话"
                />
              </>
            )}
          </div>
        </SheetContent>
      </Sheet>
    </div>
  );
}
