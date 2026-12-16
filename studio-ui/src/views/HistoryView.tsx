import * as React from "react";
import {
  Check,
  Copy,
  Edit3,
  GitCompareArrows,
  History,
  Pin,
  Play,
  RotateCcw,
  Search,
  StopCircle,
  Terminal,
  Trash2,
  X,
  XCircle,
} from "lucide-react";
import type { JobRecord, ServiceSession } from "../types";
import type { JobQueryFilters, SessionQueryFilters } from "../lib/api";
import type { HistoryTabId } from "../lib/urlState";
import { cn, fmtNum, fmtTimestamp, shortId } from "../lib/utils";
import { Button } from "../components/ui/button";
import { Input } from "../components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "../components/ui/select";
import { Tabs, TabsList, TabsTrigger } from "../components/ui/tabs";
import { Badge } from "../components/ui/sheet";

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
  onOpenJobConsole: (jobId: string) => void;
  onCancelJob: (jobId: string) => Promise<void>;
  onSelectJobAsBase: (job: JobRecord) => void;
  onSelectJobAsCand: (job: JobRecord) => void;
  onReuseJobConfig: (jobId: string) => Promise<void>;
  onSelectAsBase: (sessionId: string, session?: ServiceSession) => void;
  onSelectAsCand: (sessionId: string, session?: ServiceSession) => void;
  onPinBaseline: (sessionId: string) => Promise<void>;
  onUpdateSessionMeta: (
    sessionId: string,
    patch: { name?: string; revision?: string | null }
  ) => Promise<void>;
  onDeleteSession: (session: ServiceSession) => void;
  onJumpToLaunch: () => void;
}

const ALL_VAL = "__all__";

function cleanFilters<T extends object>(obj: T): T {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(obj)) {
    const trimmed = typeof v === "string" ? v.trim() : "";
    if (trimmed && trimmed !== ALL_VAL) {
      out[k] = trimmed;
    }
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
  onOpenJobConsole,
  onCancelJob,
  onSelectJobAsBase,
  onSelectJobAsCand,
  onReuseJobConfig,
  onSelectAsBase,
  onSelectAsCand,
  onPinBaseline,
  onUpdateSessionMeta,
  onDeleteSession,
  onJumpToLaunch,
}: HistoryViewProps) {
  const activeFilters = activeTab === "jobs" ? jobFilters : sessionFilters;
  const [searchDraft, setSearchDraft] = React.useState(activeFilters.q || "");
  const [modelDraft, setModelDraft] = React.useState(activeFilters.model || "");
  const [revDraft, setRevDraft] = React.useState(activeFilters.revision || "");
  const statusFilter = activeFilters.status || ALL_VAL;
  const typeFilter = activeTab === "jobs" ? jobFilters.job_type || ALL_VAL : ALL_VAL;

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
    }) => {
      const qVal = overrides && "q" in overrides ? overrides.q : searchDraft;
      const mVal = overrides && "model" in overrides ? overrides.model : modelDraft;
      const rVal = overrides && "revision" in overrides ? overrides.revision : revDraft;
      const sVal = overrides && "status" in overrides ? overrides.status : statusFilter;
      const tVal = overrides && "job_type" in overrides ? overrides.job_type : typeFilter;

      if (activeTab === "jobs") {
        const next = cleanFilters<JobQueryFilters>({
          q: qVal,
          model: mVal,
          revision: rVal,
          status: sVal,
          job_type: tVal,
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

  // Inline session edit state
  const [editingSid, setEditingSid] = React.useState<string | null>(null);
  const [editName, setEditName] = React.useState("");
  const [editRev, setEditRev] = React.useState("");
  const [editBusy, setEditBusy] = React.useState(false);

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

  const saveEdit = async (sid: string) => {
    setEditBusy(true);
    setActionError(null);
    try {
      await onUpdateSessionMeta(sid, {
        name: editName.trim() || undefined,
        revision: editRev.trim() ? editRev.trim() : null,
      });
      setEditingSid(null);
    } catch (err: any) {
      setActionError(`更新会话失败: ${err?.message || "请求异常"}`);
    } finally {
      setEditBusy(false);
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
      <div className="rounded-[12px] border border-[var(--border)] bg-[var(--surface)] divide-y divide-[var(--border)]">
        <div className="px-5 py-3.5 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold m-0 text-[var(--text)]">任务与历史</h2>
            <p className="text-xs text-[var(--text-muted)] m-0 mt-0.5">
              查看排队与历史任务、复用配置复跑、管理离线/在线服务会话并直达版本对比
            </p>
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
                  任务队列与历史 ({jobs.length}{jobsHasMore ? "+" : ""})
                </TabsTrigger>
                <TabsTrigger value="sessions">
                  服务会话账本 ({sessions.length}{sessionsHasMore ? "+" : ""})
                </TabsTrigger>
              </TabsList>
            </Tabs>
            <Button variant="primary" size="sm" onClick={onJumpToLaunch}>
              <Play className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
              <span>发起测试</span>
            </Button>
          </div>
        </div>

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

        {/* Pinned Current Baseline A & Candidate B Strip (visible on BOTH jobs and sessions tabs, R11 + F08) */}
        {(baseSessionId || candSessionId || baselineJobId || candidateJobId) && (
          <div className="px-5 py-2.5 flex flex-wrap items-center justify-between gap-2 bg-[var(--brand-soft)]/30 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-semibold text-[var(--text-sec)]">当前对比选择：</span>
              <Badge tone="neutral" className="tabular-mono">
                基线 A：{selectedBaseSession ? `${selectedBaseSession.name} (${selectedBaseSession.revision || "版本未知"})` : baseSessionId ? shortId(baseSessionId, 20) : "未选"}
                {baselineJobId ? ` · 任务 ${shortId(baselineJobId, 14)}` : ""}
              </Badge>
              <Badge tone="brand" className="tabular-mono">
                候选 B：{selectedCandSession ? `${selectedCandSession.name} (${selectedCandSession.revision || "版本未知"})` : candSessionId ? shortId(candSessionId, 20) : "未选"}
                {candidateJobId ? ` · 任务 ${shortId(candidateJobId, 14)}` : ""}
              </Badge>
            </div>
            <Button type="button" variant="secondary" size="sm" onClick={onOpenCompare}>
              <GitCompareArrows className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
              <span>打开版本对比</span>
            </Button>
          </div>
        )}
      </div>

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
        <div className="rounded-[12px] border border-[var(--border)] bg-[var(--surface)] overflow-hidden">
          {jobsError ? (
            <div className="p-6 text-center text-xs text-[var(--crimson)] flex flex-col items-center gap-2">
              <XCircle className="w-5 h-5" strokeWidth={1.75} aria-hidden="true" />
              <span>加载任务列表失败：{jobsError}</span>
              <Button variant="secondary" size="sm" onClick={onRetryJobs}>
                重试加载
              </Button>
            </div>
          ) : jobs.length === 0 ? (
            <div className="px-6 py-12 text-center">
              <div className="mx-auto mb-3 flex h-10 w-10 items-center justify-center rounded-[10px] bg-[var(--surface-subtle)] text-[var(--brand)]">
                <History className="w-5 h-5" strokeWidth={1.75} aria-hidden="true" />
              </div>
              <h3 className="text-[15px] font-bold text-[var(--text)] m-0">
                {jobsLoading
                  ? "正在向服务端查询任务记录..."
                  : hasActiveFilters
                  ? "服务端未找到匹配的任务"
                  : "暂无测试任务记录"}
              </h3>
              <p className="text-[13px] text-[var(--text-muted)] max-w-md mx-auto mt-1.5 mb-4">
                {hasActiveFilters
                  ? "当前搜索或筛选条件在历史库中无匹配项，可放宽条件或清空筛选。"
                  : "前往「发起测试」提交压测或正确性校验后，所有进度、日志与产出结果将持久保存在此。"}
              </p>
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
            </div>
          ) : (
            <>
              <div tabIndex={0} role="region" aria-label="任务历史列表" className="overflow-x-auto">
                <table className="w-full border-collapse text-[12.5px] tabular-nums whitespace-nowrap">
                  <thead className="bg-[var(--surface-subtle)] text-[var(--text-muted)] text-[11px] uppercase tracking-wider border-b border-[var(--border)]">
                    <tr>
                      <th scope="col" className="py-2.5 pl-4 pr-3 text-left font-semibold">任务 ID / 时间</th>
                      <th scope="col" className="py-2.5 px-2.5 text-left font-semibold">目标会话 / 版本</th>
                      <th scope="col" className="py-2.5 px-2.5 text-left font-semibold">类型</th>
                      <th scope="col" className="py-2.5 px-2.5 text-left font-semibold">状态与结论</th>
                      <th scope="col" className="py-2.5 px-2.5 text-left font-semibold">进度 / 产出</th>
                      <th scope="col" className="py-2.5 pl-2.5 pr-4 text-right font-semibold">操作</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border)]">
                    {filteredJobs.map((j) => {
                      const pct = j.status === "succeeded" ? 100 : j.progress?.pct ?? 0;
                      const isActive = j.status === "queued" || j.status === "running";
                      const runCount = j.run_ids?.length ?? 0;
                      const evalCount = j.eval_ids?.length ?? 0;
                      const stepInfo =
                        j.progress?.total_steps && j.progress.total_steps > 0
                          ? `步骤 ${j.progress.completed_steps ?? 0}/${j.progress.total_steps}`
                          : null;

                      return (
                        <tr key={j.job_id} className="hover:bg-[var(--surface-subtle)]">
                          <td className="py-2.5 pl-4 pr-3">
                            <div className="font-semibold tabular-mono text-[var(--text)]" title={j.job_id}>
                              {shortId(j.job_id, 22)}
                            </div>
                            <div className="text-[11px] text-[var(--text-muted)] tabular-mono">
                              {fmtTimestamp(j.created_at)}
                            </div>
                          </td>
                          <td className="py-2.5 px-2.5">
                            <div className="font-medium text-[var(--text)] max-w-[200px] truncate" title={j.session_name || j.session_id}>
                              {j.session_name || shortId(j.session_id)}
                            </div>
                            <div className="flex items-center gap-1.5 mt-0.5 text-[11px] text-[var(--text-muted)] tabular-mono">
                              <span>{j.model || "模型未知"}</span>
                              <span>·</span>
                              <span>{j.revision || "版本未知"}</span>
                            </div>
                          </td>
                          <td className="py-2.5 px-2.5">
                            <Badge tone="neutral" className="tabular-mono">
                              {j.job_type}
                            </Badge>
                          </td>
                          <td className="py-2.5 px-2.5">
                            {renderJobOutcomeBadge(j)}
                            {j.error_message && (
                              <div
                                className="text-[11px] text-[var(--crimson)] max-w-[220px] truncate mt-0.5"
                                title={j.error_message}
                              >
                                {j.error_message}
                              </div>
                            )}
                          </td>
                          <td className="py-2.5 px-2.5">
                            <div className="flex items-center gap-2">
                              <div className="w-16 h-1.5 rounded-full bg-[var(--surface-subtle)] overflow-hidden">
                                <div
                                  className={cn(
                                    "h-full rounded-full",
                                    j.status === "failed"
                                      ? "bg-[var(--crimson)]"
                                      : j.status === "succeeded"
                                      ? "bg-[var(--emerald)]"
                                      : "bg-[var(--brand)]"
                                  )}
                                  style={{ width: `${pct}%` }}
                                />
                              </div>
                              <span className="text-xs tabular-mono">{pct}%</span>
                            </div>
                            <div className="text-[11px] text-[var(--text-muted)] tabular-mono mt-0.5">
                              {stepInfo ? `${stepInfo} · ` : ""}
                              {runCount > 0 || evalCount > 0
                                ? `${runCount}B / ${evalCount}E`
                                : j.progress?.stage || "—"}
                            </div>
                          </td>
                          <td className="py-2.5 pl-2.5 pr-4 text-right">
                            <div className="inline-flex items-center gap-1.5">
                              <Button variant="secondary" size="sm" onClick={() => onOpenJobConsole(j.job_id)}>
                                <Terminal className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                                <span>日志</span>
                              </Button>
                              {(runCount > 0 || evalCount > 0 || j.status === "succeeded") && (
                                <>
                                  <Button
                                    type="button"
                                    variant={baselineJobId === j.job_id ? "primary" : "secondary"}
                                    size="sm"
                                    aria-pressed={baselineJobId === j.job_id}
                                    aria-label={`设为基线 A (${j.job_id})`}
                                    onClick={() => onSelectJobAsBase(j)}
                                  >
                                    <span>{baselineJobId === j.job_id ? "已选基线 A" : "设为基线 A"}</span>
                                  </Button>
                                  <Button
                                    type="button"
                                    variant={candidateJobId === j.job_id ? "primary" : "secondary"}
                                    size="sm"
                                    aria-pressed={candidateJobId === j.job_id}
                                    aria-label={`设为候选 B (${j.job_id})`}
                                    onClick={() => onSelectJobAsCand(j)}
                                  >
                                    <GitCompareArrows className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                                    <span>{candidateJobId === j.job_id ? "已选候选 B" : "设为候选 B"}</span>
                                  </Button>
                                </>
                              )}
                              <Button
                                variant="secondary"
                                size="sm"
                                loading={reusingJobId === j.job_id}
                                onClick={() => handleReuse(j.job_id)}
                              >
                                <RotateCcw className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                                <span>复用配置</span>
                              </Button>
                              {isActive && (
                                <Button
                                  variant="danger"
                                  size="sm"
                                  loading={cancellingJobId === j.job_id}
                                  onClick={() => handleCancel(j.job_id)}
                                >
                                  <StopCircle className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                                  <span>取消</span>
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
        </div>
      )}

      {/* TAB 2: SESSIONS */}
      {activeTab === "sessions" && (
        <div className="rounded-[12px] border border-[var(--border)] bg-[var(--surface)] overflow-hidden">
          {sessionsError ? (
            <div className="p-6 text-center text-xs text-[var(--crimson)] flex flex-col items-center gap-2">
              <XCircle className="w-5 h-5" strokeWidth={1.75} aria-hidden="true" />
              <span>加载会话历史失败：{sessionsError}</span>
              <Button variant="secondary" size="sm" onClick={onRetrySessions}>
                重试加载
              </Button>
            </div>
          ) : sessions.length === 0 ? (
            <div className="px-6 py-12 text-center text-xs text-[var(--text-muted)] flex flex-col items-center gap-2.5">
              <span>
                {sessionsLoading
                  ? "正在向服务端查询历史会话..."
                  : hasActiveFilters
                  ? "当前筛选条件下服务端无匹配会话。"
                  : "暂无服务会话记录"}
              </span>
              {hasActiveFilters && !sessionsLoading && (
                <Button type="button" variant="secondary" size="sm" onClick={handleClearFilters}>
                  清空筛选
                </Button>
              )}
            </div>
          ) : (
            <>
              <div tabIndex={0} role="region" aria-label="历史服务会话列表" className="overflow-x-auto">
                <table className="w-full border-collapse text-[12.5px] tabular-nums whitespace-nowrap">
                  <thead className="bg-[var(--surface-subtle)] text-[var(--text-muted)] text-[11px] uppercase tracking-wider border-b border-[var(--border)]">
                    <tr>
                      <th scope="col" className="py-2.5 pl-4 pr-3 text-left font-semibold">会话名称 / ID</th>
                      <th scope="col" className="py-2.5 px-2.5 text-left font-semibold">模型 / 版本</th>
                      <th scope="col" className="py-2.5 px-2.5 text-left font-semibold">状态 / 时间</th>
                      <th scope="col" className="py-2.5 px-2.5 text-right font-semibold">记录数</th>
                      <th scope="col" className="py-2.5 px-2.5 text-right font-semibold">峰值输出吞吐</th>
                      <th scope="col" className="py-2.5 pl-2.5 pr-4 text-right font-semibold">操作</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border)]">
                    {filteredSessions.map((s) => {
                      const isEditing = editingSid === s.session_id;
                      const isBase = s.session_id === baseSessionId;
                      const isCand = s.session_id === candSessionId;
                      return (
                        <tr
                          key={s.session_id}
                          className={cn(
                            "hover:bg-[var(--surface-subtle)]",
                            (isBase || isCand) && "bg-[var(--brand-soft)]/50"
                          )}
                        >
                          <td className="py-2.5 pl-4 pr-3">
                            {isEditing ? (
                              <div className="flex items-center gap-1.5">
                                <Input
                                  aria-label="编辑会话名称"
                                  value={editName}
                                  onChange={(e) => setEditName(e.target.value)}
                                  className="min-h-[30px] text-xs w-44"
                                />
                              </div>
                            ) : (
                              <>
                                <div className="font-bold text-[var(--text)] flex items-center gap-1.5">
                                  {s.is_baseline && (
                                    <Badge tone="brand" className="tabular-mono">
                                      <Pin className="w-3 h-3" strokeWidth={2} aria-hidden="true" />
                                      <span>默认基线</span>
                                    </Badge>
                                  )}
                                  {isBase && <Badge tone="neutral">当前 A</Badge>}
                                  {isCand && <Badge tone="brand">当前 B</Badge>}
                                  <span className="max-w-[200px] truncate" title={s.name}>
                                    {s.name}
                                  </span>
                                </div>
                                <div className="text-[11px] text-[var(--text-muted)] tabular-mono mt-0.5">
                                  {shortId(s.session_id, 22)} · {s.base_url}
                                </div>
                              </>
                            )}
                          </td>

                          <td className="py-2.5 px-2.5">
                            {isEditing ? (
                              <Input
                                aria-label="编辑版本标识"
                                value={editRev}
                                onChange={(e) => setEditRev(e.target.value)}
                                placeholder="版本标识 (可留空)"
                                className="min-h-[30px] text-xs tabular-mono w-32"
                              />
                            ) : (
                              <div className="flex items-center gap-1.5">
                                <span className="tabular-mono font-medium">{s.model || "模型未知"}</span>
                                <Badge tone={s.revision ? "brand" : "neutral"} className="tabular-mono">
                                  {s.revision || "版本未知"}
                                </Badge>
                              </div>
                            )}
                          </td>

                          <td className="py-2.5 px-2.5">
                            <Badge tone={s.status === "online" ? "success" : "neutral"} className="tabular-mono">
                              {s.status === "online" ? "在线" : "离线归档"} · {s.mode}
                            </Badge>
                            <div className="text-[11px] text-[var(--text-muted)] tabular-mono mt-0.5">
                              {fmtTimestamp(s.started_at)}
                            </div>
                          </td>

                          <td className="py-2.5 px-2.5 text-right tabular-mono">
                            {s.bench_count}B / {s.eval_count}E
                          </td>

                          <td className="py-2.5 px-2.5 text-right font-bold tabular-mono">
                            {s.peak_output_tps != null ? `${fmtNum(s.peak_output_tps, 1)} tok/s` : "—"}
                          </td>

                          <td className="py-2.5 pl-2.5 pr-4 text-right">
                            <div className="inline-flex items-center gap-1.5">
                              {isEditing ? (
                                <>
                                  <Button
                                    variant="primary"
                                    size="sm"
                                    loading={editBusy}
                                    onClick={() => saveEdit(s.session_id)}
                                  >
                                    <Check className="w-3.5 h-3.5" strokeWidth={2} aria-hidden="true" />
                                    <span>保存</span>
                                  </Button>
                                  <Button variant="ghost" size="sm" onClick={() => setEditingSid(null)}>
                                    <X className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                                  </Button>
                                </>
                              ) : (
                                <>
                                  <Button
                                    type="button"
                                    variant="secondary"
                                    size="sm"
                                    onClick={() => onSelectAsBase(s.session_id, s)}
                                  >
                                    设为基线 A
                                  </Button>
                                  <Button
                                    type="button"
                                    variant="primary"
                                    size="sm"
                                    onClick={() => onSelectAsCand(s.session_id, s)}
                                  >
                                    设为候选 B
                                  </Button>
                                  <Button
                                    variant="secondary"
                                    size="icon"
                                    aria-label={`编辑会话 ${s.name}`}
                                    onClick={() => {
                                      setEditingSid(s.session_id);
                                      setEditName(s.name);
                                      setEditRev(s.revision || "");
                                    }}
                                  >
                                    <Edit3 className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                                  </Button>
                                  {!s.is_baseline && (
                                    <Button
                                      variant="secondary"
                                      size="icon"
                                      aria-label={`将 ${s.name} 设为平台默认基线`}
                                      title="设为平台默认基线"
                                      onClick={() => onPinBaseline(s.session_id)}
                                    >
                                      <Pin className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                                    </Button>
                                  )}
                                  <Button
                                    variant="danger"
                                    size="icon"
                                    aria-label={`删除历史会话 ${s.name}`}
                                    title="永久删除历史会话"
                                    onClick={() => onDeleteSession(s)}
                                  >
                                    <Trash2 className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                                  </Button>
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
        </div>
      )}
    </div>
  );
}
