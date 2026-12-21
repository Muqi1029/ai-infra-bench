import * as React from "react";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Download,
  GitCompareArrows,
  Link2,
  Play,
  Search,
  XCircle,
} from "lucide-react";
import {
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
import {
  COMPARE_RULE_KEYS,
  type CompareResponse,
  type CompareRuleKey,
  type CompareRules,
  type CompareStat,
  type MatchedLoadPoint,
  type PlatformInfo,
  type RunRequestDetailResponse,
  type RunRequestEvent,
  type RunRequestsResponse,
  type ServiceSession,
} from "../types";
import { formatRuleNumber, type CompareTabId } from "../lib/urlState";
import {
  buildCompareExportUrl,
  fetchRunRequestDetail,
  fetchRunRequests,
  fetchSessions,
} from "../lib/api";
import { PagedListController } from "../lib/pagedQuery";
import { cn, fmtNum, fmtPct, shortId } from "../lib/utils";
import {
  formatCompareCliReport,
  formatSingleLoadPointCliReport,
  getMatchedLatencyValue,
  LATENCY_METRIC_META,
  THROUGHPUT_METRIC_META,
  type LatencyMetricKey,
  type ThroughputMetricKey,
} from "../lib/cliReport";
import { PerformanceMetrics, PerformancePeaks } from "../components/PerformanceMetrics";
import { VersionPicker } from "../components/VersionPicker";
import { ViewToggle } from "../components/ui/view-toggle";
import { CopyButton } from "../components/ui/copy-button";
import { RowActions } from "../components/ui/row-actions";
import { SegmentedControl } from "../components/ui/primitives";
import { Button } from "../components/ui/button";
import { Card } from "../components/ui/card";
import { PageHeader } from "../components/ui/page-header";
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
import { CorrectnessTab } from "./CorrectnessTab";
import { PlotMetricsFrame } from "../components/PlotMetricsFrame";
import { ReleaseReadinessCard } from "../components/ReleaseReadinessCard";

const ALL_SCOPES_VALUE = "__all__";

const RULE_EDITOR_FIELDS: Array<{
  key: CompareRuleKey;
  label: string;
  unit: string;
  placeholder: string;
}> = [
  { key: "max_throughput_drop_pct", label: "最大吞吐下降", unit: "%", placeholder: "如 5" },
  { key: "max_goodput_drop_pct", label: "最大 Goodput 下降", unit: "%", placeholder: "如 5" },
  { key: "max_ttft_increase_pct", label: "最大 TTFT 升高", unit: "%", placeholder: "如 15" },
  { key: "max_tpot_increase_pct", label: "最大 TPOT 升高", unit: "%", placeholder: "如 10" },
  { key: "max_e2e_increase_pct", label: "最大 E2E 升高", unit: "%", placeholder: "如 15" },
  { key: "max_latency_increase_pct", label: "最大 Latency 升高 (CLI 别名)", unit: "%", placeholder: "如 15" },
  { key: "max_failure_rate_increase_pp", label: "最大失败率升高", unit: "pp", placeholder: "如 1" },
  { key: "max_accuracy_drop_pp", label: "最大准确率下降", unit: "pp", placeholder: "如 2" },
];

interface CompareViewProps {
  sessions: ServiceSession[];
  sessionsHasMore: boolean;
  sessionsLoading?: boolean;
  sessionsError?: string | null;
  onReloadSessions?: () => void;
  selectedBaseSession: ServiceSession | null;
  selectedCandSession: ServiceSession | null;
  onRememberSession: (session: ServiceSession) => void;
  platformInfo: PlatformInfo;
  activeTab: CompareTabId;
  onTabChange: (tab: CompareTabId) => void;
  baseSessionId: string | null;
  candSessionId: string | null;
  baselineJobId: string | null;
  candidateJobId: string | null;
  statKey: CompareStat;
  onStatKeyChange: (stat: CompareStat) => void;
  workloadScope: string | null;
  onWorkloadScopeChange: (wl: string | null) => void;
  highlightedLoadKey: string | null;
  onHighlightedLoadKeyChange: (lk: string | null) => void;
  rules: CompareRules;
  onRulesChange: (next: CompareRules) => void;
  onClearRules: () => void;
  compareData: CompareResponse | null;
  compareLoading: boolean;
  compareError: string | null;
  missingRecordNotice: string | null;
  onRetryCompare: () => void;
  onSelectBase: (id: string) => void;
  onSelectCand: (id: string) => void;
  onClearCand?: () => void;
  onSwapSessions: () => void;
  onSelectJobs: (baseJob: string | null, candJob: string | null) => void;
  onPinBaseline: () => Promise<void>;
  onSyncUrlEval: (evalId: string | null, change: string | null) => void;
  initialEvalInspect: {
    evalId: string;
    baseEvalId?: string | null;
    change?: string;
    key: number;
  } | null;
  onJumpToLaunch: (preset?: "correctness") => void;
}

export function CompareView({
  sessions,
  sessionsHasMore,
  sessionsLoading,
  sessionsError,
  onReloadSessions,
  selectedBaseSession,
  selectedCandSession,
  onRememberSession,
  platformInfo,
  activeTab,
  onTabChange,
  baseSessionId,
  candSessionId,
  baselineJobId,
  candidateJobId,
  statKey,
  onStatKeyChange,
  workloadScope,
  onWorkloadScopeChange,
  highlightedLoadKey,
  onHighlightedLoadKeyChange,
  rules,
  onRulesChange,
  onClearRules,
  compareData,
  compareLoading,
  compareError,
  missingRecordNotice,
  onRetryCompare,
  onSelectBase,
  onSelectCand,
  onClearCand,
  onSwapSessions,
  onSelectJobs,
  onPinBaseline,
  onSyncUrlEval,
  initialEvalInspect,
  onJumpToLaunch,
}: CompareViewProps) {
  // ALL hooks declared unconditionally at top (fixes S04 conditional useMemo bug!)
  const [sessionSearch, setSessionSearch] = React.useState("");
  const [showConfigDiffs, setShowConfigDiffs] = React.useState(false);
  const [showRulesPanel, setShowRulesPanel] = React.useState(false);
  const [ruleDraft, setRuleDraft] = React.useState<Record<string, string>>({});
  const [ruleFormError, setRuleFormError] = React.useState<string | null>(null);
  const [showRoundsDetail, setShowRoundsDetail] = React.useState(false);
  const [latencyMetric, setLatencyMetric] = React.useState<LatencyMetricKey>("ttft");
  const [throughputMetric, setThroughputMetric] = React.useState<ThroughputMetricKey>("output");
  const [cliMode, setCliMode] = React.useState<"compare" | "cand" | "base">("compare");
  const [localEvalInspect, setLocalEvalInspect] = React.useState<{
    evalId: string;
    baseEvalId?: string | null;
    change?: string;
    key: number;
  } | null>(null);

  React.useEffect(() => {
    const nextDraft: Record<string, string> = {};
    for (const k of COMPARE_RULE_KEYS) {
      const val = rules[k];
      nextDraft[k] = val !== undefined ? formatRuleNumber(val) : "";
    }
    setRuleDraft(nextDraft);
    setRuleFormError(null);
  }, [rules]);

  const activeRuleEntries = React.useMemo(
    () =>
      COMPARE_RULE_KEYS.filter((k) => rules[k] !== undefined).map((k) => {
        const spec = RULE_EDITOR_FIELDS.find((f) => f.key === k);
        return {
          key: k,
          label: spec?.label || k,
          unit: spec?.unit || "",
          value: rules[k]!,
        };
      }),
    [rules]
  );

  const handleApplyRules = (e: React.FormEvent) => {
    e.preventDefault();
    const next: CompareRules = {};
    for (const field of RULE_EDITOR_FIELDS) {
      const raw = (ruleDraft[field.key] || "").trim();
      if (!raw) continue;
      const parsed = Number(raw);
      if (!Number.isFinite(parsed) || parsed < 0) {
        setRuleFormError(`${field.label} 必须为 >= 0 的有效数字`);
        return;
      }
      next[field.key] = parsed;
    }
    setRuleFormError(null);
    onRulesChange(next);
  };

  // R11 + F09: Race-condition-safe server-side session search so stale append responses never pollute new queries
  const [remoteSessions, setRemoteSessions] = React.useState<ServiceSession[]>([]);
  const [remoteSearchLoading, setRemoteSearchLoading] = React.useState(false);
  const [remoteSearchError, setRemoteSearchError] = React.useState<string | null>(null);
  const [remoteSearchHasMore, setRemoteSearchHasMore] = React.useState(false);
  const [remoteSearchCursor, setRemoteSearchCursor] = React.useState<string | null>(null);
  const remoteSearchCtrlRef = React.useRef<PagedListController<ServiceSession, { q: string }> | null>(
    null
  );
  if (!remoteSearchCtrlRef.current) {
    remoteSearchCtrlRef.current = new PagedListController<ServiceSession, { q: string }>({
      getId: (s) => s.session_id,
      onStateChange: (st) => {
        setRemoteSessions(st.items);
        setRemoteSearchLoading(st.loading);
        setRemoteSearchError(st.error);
        setRemoteSearchHasMore(st.hasMore);
        setRemoteSearchCursor(st.cursor);
      },
    });
  }

  const runServerSessionSearch = React.useCallback(
    async (queryText: string, append = false, cursor?: string | null) => {
      const q = queryText.trim();
      if (!q) {
        remoteSearchCtrlRef.current?.clear();
        return;
      }
      try {
        await remoteSearchCtrlRef.current!.load({
          mode: append ? "append" : "replace",
          filters: { q },
          cursor,
          defaultError: "搜索会话失败",
          fetcher: async (signal, reqCursor) => {
            const res = await fetchSessions(
              { q, limit: 50, cursor: reqCursor, view: "summary" },
              signal
            );
            return {
              items: res.sessions || [],
              nextCursor: res.next_cursor ?? null,
              hasMore: Boolean(res.has_more),
            };
          },
        });
      } catch {
        // Error state already stored by PagedListController for the active query
      }
    },
    []
  );

  React.useEffect(() => {
    const q = sessionSearch.trim();
    if (!q) {
      runServerSessionSearch("");
      return;
    }
    const timer = window.setTimeout(() => {
      runServerSessionSearch(q, false, null);
    }, 220);
    return () => window.clearTimeout(timer);
  }, [sessionSearch, runServerSessionSearch]);

  const isSearchingSessions = sessionSearch.trim().length > 0;

  const filteredSessions = React.useMemo(() => {
    const out: ServiceSession[] = [];
    const seen = new Set<string>();
    const pushUnique = (s: ServiceSession | null | undefined) => {
      if (!s || !s.session_id || seen.has(s.session_id)) return;
      seen.add(s.session_id);
      out.push(s);
    };
    // Always keep currently selected baseline A & candidate B visible even outside search/page (R11)!
    pushUnique(selectedBaseSession);
    pushUnique(selectedCandSession);
    const pool = isSearchingSessions ? remoteSessions : sessions;
    for (const s of pool) {
      pushUnique(s);
    }
    return out;
  }, [
    isSearchingSessions,
    remoteSessions,
    sessions,
    selectedBaseSession,
    selectedCandSession,
  ]);

  const handleSelectBaseWithRemember = (sid: string) => {
    const found = filteredSessions.find((s) => s.session_id === sid);
    if (found) onRememberSession(found);
    onSelectBase(sid);
  };

  const handleSelectCandWithRemember = (sid: string) => {
    const found = filteredSessions.find((s) => s.session_id === sid);
    if (found) onRememberSession(found);
    onSelectCand(sid);
  };

  const matchedPoints = compareData?.matched || [];
  const unmatchedPoints = compareData?.unmatched || [];
  const correctnessItems = compareData?.correctness || [];
  const configDiffs = compareData?.config_diffs || [];
  const ambiguities = compareData?.ambiguities || [];

  const availableWorkloadScopes = React.useMemo(() => {
    const set = new Set<string>();
    for (const pt of matchedPoints) {
      const name = pt.workload_name || pt.workload;
      if (name) set.add(name);
    }
    for (const u of unmatchedPoints) {
      const name = u.workload_name || u.workload;
      if (u.kind !== "eval_dataset" && name) set.add(name);
    }
    if (workloadScope) set.add(workloadScope);
    return Array.from(set).sort();
  }, [matchedPoints, unmatchedPoints, workloadScope]);

  // Stable unique row identifier (row_id with fallback to load_key) (F05)
  const getRowId = React.useCallback(
    (p: Pick<MatchedLoadPoint, "row_id" | "load_key">) => p.row_id || p.load_key,
    []
  );

  // Row highlight (row_id / load_key) NEVER changes workload scope or overall verdict (R07 + F05)
  const activePoint: MatchedLoadPoint | null = React.useMemo(() => {
    if (!matchedPoints.length) return null;
    if (highlightedLoadKey) {
      const exact = matchedPoints.find(
        (p) =>
          p.row_id === highlightedLoadKey ||
          p.load_key === highlightedLoadKey ||
          p.display_load_key === highlightedLoadKey ||
          p.workload === highlightedLoadKey
      );
      if (exact) return exact;
    }
    return matchedPoints[0];
  }, [matchedPoints, highlightedLoadKey]);

  // A08 Request-level slow-request drilldown state
  const [drillOpen, setDrillOpen] = React.useState(false);
  const [drillRunId, setDrillRunId] = React.useState<string>("");
  const [drillSortBy, setDrillSortBy] = React.useState<"e2e_ms" | "ttft_ms" | "max_chunk_gap_ms">("e2e_ms");
  const [drillCacheFilter, setDrillCacheFilter] = React.useState<string>("all");
  const [drillSuccessFilter, setDrillSuccessFilter] = React.useState<string>("all");
  const [drillOffset, setDrillOffset] = React.useState<number>(0);
  const [drillLoading, setDrillLoading] = React.useState<boolean>(false);
  const [drillError, setDrillError] = React.useState<string | null>(null);
  const [drillListData, setDrillListData] = React.useState<RunRequestsResponse | null>(null);
  const [selectedReqId, setSelectedReqId] = React.useState<string | null>(null);
  const [detailLoading, setDetailLoading] = React.useState<boolean>(false);
  const [detailError, setDetailError] = React.useState<string | null>(null);
  const [selectedReqDetail, setSelectedReqDetail] = React.useState<RunRequestDetailResponse | null>(null);
  const drillLimit = 25;

  const sameSession = Boolean(baseSessionId && baseSessionId === candSessionId);
  const singleExecution = Boolean(
    !baseSessionId || !candSessionId ||
    (compareData
      ? compareData.single_execution ?? compareData.comparison_mode === "single"
      : sameSession && (!baselineJobId || !candidateJobId || baselineJobId === candidateJobId))
  );

  const availableDrillRuns = React.useMemo(() => {
    if (!activePoint) return [] as Array<{ runId: string; label: string }>;
    const out: Array<{ runId: string; label: string }> = [];
    if (singleExecution) {
      const ids = activePoint.candidate_run_ids?.length ? activePoint.candidate_run_ids : activePoint.baseline_run_ids;
      return (ids || []).map((runId, i) => ({ runId, label: `R${i + 1} (${shortId(runId)})` }));
    }
    (activePoint.candidate_run_ids || []).forEach((id, idx) => {
      if (id) out.push({ runId: id, label: `候选 B · R${idx + 1} (${shortId(id, 14)})` });
    });
    (activePoint.baseline_run_ids || []).forEach((id, idx) => {
      if (id) out.push({ runId: id, label: `基线 A · R${idx + 1} (${shortId(id, 14)})` });
    });
    return out;
  }, [activePoint, singleExecution]);

  const requestsController = React.useRef<AbortController | null>(null);
  const detailController = React.useRef<AbortController | null>(null);
  React.useEffect(() => {
    if (!drillOpen) return;
    return () => {
      requestsController.current?.abort();
      detailController.current?.abort();
    };
  }, [drillOpen]);

  const loadDrillList = React.useCallback(
    async (
      runId: string,
      opts?: {
        sortBy?: "e2e_ms" | "ttft_ms" | "max_chunk_gap_ms";
        cacheStatus?: string;
        success?: string;
        offset?: number;
      }
    ) => {
      if (!runId) return;
      const effSort = opts?.sortBy ?? drillSortBy;
      const effCache = opts?.cacheStatus ?? drillCacheFilter;
      const effSucc = opts?.success ?? drillSuccessFilter;
      const effOff = opts?.offset ?? drillOffset;
      requestsController.current?.abort();
      detailController.current?.abort();
      const controller = new AbortController();
      requestsController.current = controller;
      setDetailLoading(false);
      setDrillLoading(true);
      setDrillError(null);
      try {
        const res = await fetchRunRequests(runId, {
          sort_by: effSort,
          order: "desc",
          offset: effOff,
          limit: drillLimit,
          cache_status: effCache,
          success: effSucc,
        }, controller.signal);
        if (!controller.signal.aborted) setDrillListData(res);
      } catch (e: any) {
        if (controller.signal.aborted) return;
        setDrillError(e?.message || "加载慢请求明细失败");
        setDrillListData(null);
      } finally {
        if (!controller.signal.aborted) setDrillLoading(false);
      }
    },
    [drillSortBy, drillCacheFilter, drillSuccessFilter, drillOffset]
  );

  const openRequestDrilldown = React.useCallback(
    (runId?: string) => {
      const targetId =
        runId ||
        activePoint?.candidate_run_ids?.[0] ||
        activePoint?.baseline_run_ids?.[0] ||
        "";
      if (!targetId) return;
      setDrillRunId(targetId);
      setDrillOffset(0);
      setSelectedReqId(null);
      setSelectedReqDetail(null);
      setDetailError(null);
      setDrillOpen(true);
      void loadDrillList(targetId, { offset: 0 });
    },
    [activePoint, loadDrillList]
  );

  const openRequestDetail = React.useCallback(async (runId: string, reqId: string) => {
    detailController.current?.abort();
    const controller = new AbortController();
    detailController.current = controller;
    setSelectedReqId(reqId);
    setSelectedReqDetail(null);
    setDetailLoading(true);
    setDetailError(null);
    try {
      const detail = await fetchRunRequestDetail(runId, reqId, controller.signal);
      if (!controller.signal.aborted) setSelectedReqDetail(detail);
    } catch (e: any) {
      if (controller.signal.aborted) return;
      setDetailError(e?.message || "加载单请求时间线失败");
      setSelectedReqDetail(null);
    } finally {
      if (!controller.signal.aborted) setDetailLoading(false);
    }
  }, []);

  const kvSweepData = React.useMemo(() => {
    const sameWl = activePoint
      ? matchedPoints.filter((p) => p.workload === activePoint.workload)
      : matchedPoints;

    return sameWl
      .filter((p) => p.telemetry?.baseline_available || p.telemetry?.candidate_available)
      .map((p) => ({
        x: p.mode === "concurrency" ? `c=${p.max_concurrency}` : `qps=${p.request_rate}`,
        rowId: getRowId(p),
        loadKey: p.load_key,
        baseKv: p.telemetry?.kv_cache_peak_pct?.baseline ?? null,
        candKv: p.telemetry?.kv_cache_peak_pct?.candidate ?? null,
        baseWait: p.telemetry?.baseline_max_waiting_reqs ?? null,
        candWait: p.telemetry?.candidate_max_waiting_reqs ?? null,
      }));
  }, [matchedPoints, activePoint, getRowId]);

  const primaryDatasetCorr = React.useMemo(
    () => correctnessItems.find((c) => c.eval_type === "dataset") || null,
    [correctnessItems]
  );

  const sweepChartData = React.useMemo(() => {
    const sameWl = activePoint
      ? matchedPoints.filter((p) => p.workload === activePoint.workload)
      : matchedPoints;
    return sameWl.map((m) => ({
      loadLabel:
        m.mode === "concurrency"
          ? `c=${m.max_concurrency}`
          : m.request_rate != null
          ? `qps=${m.request_rate}`
          : m.display_load_key || m.load_key,
      baseThroughput:
        throughputMetric === "output"
          ? m.output_throughput_tps?.baseline ?? null
          : throughputMetric === "total"
          ? m.total_token_throughput_tps?.baseline ?? null
          : m.request_throughput_rps?.baseline ?? null,
      candThroughput:
        throughputMetric === "output"
          ? m.output_throughput_tps?.candidate ?? null
          : throughputMetric === "total"
          ? m.total_token_throughput_tps?.candidate ?? null
          : m.request_throughput_rps?.candidate ?? null,
      baseLatency: getMatchedLatencyValue(m, latencyMetric, statKey, "baseline"),
      candLatency: getMatchedLatencyValue(m, latencyMetric, statKey, "candidate"),
    }));
  }, [matchedPoints, activePoint, throughputMetric, latencyMetric, statKey]);

  const cliOutputText = React.useMemo(() => {
    if (!compareData || !activePoint) return "";
    const effMode = singleExecution && cliMode === "compare" ? "base" : cliMode;
    if (effMode === "compare" && !singleExecution) {
      return [
        formatCompareCliReport(compareData, activePoint, statKey),
        "",
        formatSingleLoadPointCliReport(compareData, activePoint, "candidate"),
      ].join("\n");
    }
    if (effMode === "base") {
      return formatSingleLoadPointCliReport(compareData, activePoint, "baseline");
    }
    return formatSingleLoadPointCliReport(compareData, activePoint, "candidate");
  }, [compareData, activePoint, statKey, cliMode, singleExecution]);

  if (!sessions.length && !baseSessionId && !candSessionId && !isSearchingSessions && !sessionsHasMore) {
    return (
      <div className="compare-view">
        <PageHeader title="版本对比" />
        <Card>
          {sessionsLoading ? (
            <p role="status" className="p-10 text-center text-sm text-[var(--text-muted)]">正在加载模型版本…</p>
          ) : (
            <EmptyState icon={GitCompareArrows} title={sessionsError ? "未能加载模型版本" : "暂无可对比的版本"}
              description={sessionsError || "完成一次测试即可查看指标。选择两个版本，可以对比相同负载下的性能和评测结果。"}>
              {sessionsError ? (
                <Button onClick={onReloadSessions}>重试</Button>
              ) : (
                <Button variant="primary" onClick={() => onJumpToLaunch()}>
                  <Play className="size-4" aria-hidden="true" />发起测试
                </Button>
              )}
            </EmptyState>
          )}
        </Card>
      </div>
    );
  }

  const statDisplay = statKey === "mean" ? "均值" : statKey.toUpperCase();

  return (
    <div className="compare-view">
      <PageHeader title="版本对比">
        <CopyButton icon={Link2} label="复制链接" getText={() => window.location.href} />
        {baseSessionId && candSessionId && (
          <RowActions label="导出对比结果" actions={([ "html", "json" ] as const).map((format) => ({
            label: "导出 " + format.toUpperCase(),
            icon: Download,
            href: buildCompareExportUrl({
              baseId: baseSessionId, candId: candSessionId, format,
              baselineJobId, candidateJobId, workload: workloadScope, stat: statKey, rules,
            }),
          }))}>
            <Download className="size-4" aria-hidden="true" />导出
            <ChevronDown className="size-3.5" aria-hidden="true" />
          </RowActions>
        )}
      </PageHeader>
      {missingRecordNotice && (
        <div role="alert" className="flex flex-col gap-1 rounded-lg bg-[var(--crimson-soft)] px-4 py-3 text-[13px] text-[var(--crimson)]">
          <strong>链接中的记录不存在或已删除，请重新选择版本或任务。</strong>
          <span>{missingRecordNotice}</span>
        </div>
      )}
      {sessionsError && (
        <div role="alert" className="flex flex-wrap items-center justify-between gap-2 text-[13px] text-[var(--crimson)]">
          <span>版本列表更新失败。{sessionsError}</span>
          <Button size="sm" onClick={onReloadSessions}>重试</Button>
        </div>
      )}
      <Card className="divide-y divide-[var(--border)]">
        <div className="compare-toolbar">
          <ViewToggle<CompareTabId> label="对比维度切换" value={activeTab} onChange={onTabChange}
            options={[
              { id: "perf", label: "性能对比", count: compareData ? matchedPoints.length : undefined },
              { id: "cli", label: "CLI 完整输出" },
              { id: "correctness", label: "正确性对比", count: compareData ? correctnessItems.length : undefined },
            ]} />
          {(sessions.length > 1 || sessionsHasMore || isSearchingSessions || missingRecordNotice) && (
            <search aria-label="全库搜索可选对比会话" className="compare-search">
              <div className="relative min-w-0 flex-1">
                <Search
                  className="w-3.5 h-3.5 text-[var(--text-muted)] absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none"
                  strokeWidth={1.75}
                  aria-hidden="true"
                />
                <Input
                  type="search"
                  aria-label="全库搜索会话（支持按版本号、模型、名称或 ID）"
                  placeholder="搜索模型、版本或 ID"
                  value={sessionSearch}
                  onChange={(e) => setSessionSearch(e.target.value)}
                  className="min-h-9 pl-8 text-[13px]"
                />
              </div>
              {isSearchingSessions && (
                <div className="flex flex-wrap items-center gap-2 text-xs text-[var(--text-muted)]">
                  {remoteSearchLoading ? (
                    <span>正在搜索…</span>
                  ) : remoteSearchError ? (
                    <span className="text-[var(--crimson)] flex items-center gap-1.5">
                      <span>搜索失败：{remoteSearchError}</span>
                      <Button
                        type="button"
                        variant="secondary"
                        size="sm"
                        onClick={() => runServerSessionSearch(sessionSearch, false, null)}
                      >
                        重试
                      </Button>
                    </span>
                  ) : remoteSessions.length === 0 ? (
                    <span>未找到匹配的版本，已保留当前选择</span>
                  ) : (
                    <>
                      <span>
                        找到 {remoteSessions.length} 条匹配
                        {remoteSearchHasMore ? " · 尚有更多" : ""}
                      </span>
                      {remoteSearchHasMore && (
                        <Button
                          type="button"
                          variant="secondary"
                          size="sm"
                          onClick={() =>
                            runServerSessionSearch(sessionSearch, true, remoteSearchCursor)
                          }
                        >
                          加载更多
                        </Button>
                      )}
                    </>
                  )}
                </div>
              )}
            </search>
          )}
        </div>
        <VersionPicker sessions={filteredSessions} base={baseSessionId} candidate={candSessionId}
          baseJob={baselineJobId} candidateJob={candidateJobId} single={singleExecution}
          onBase={handleSelectBaseWithRemember} onCandidate={handleSelectCandWithRemember}
          onClearCand={onClearCand} onSwap={onSwapSessions} onPin={onPinBaseline} onJobs={onSelectJobs} />

        {/* Summary Bar: identity + verdict, compact scope/coverage meta, rules & config-diff toggles */}
        {compareData && (() => {
          const effVerdict =
            compareData.verdict ||
            (compareData.passed === true
              ? "pass"
              : compareData.passed === false
              ? "fail"
              : compareData.status && compareData.status !== "ok"
              ? "incomplete"
              : "observed");
          const triggered = compareData.triggered_rules || [];
          const incReasons =
            compareData.incomparable_reasons && compareData.incomparable_reasons.length > 0
              ? compareData.incomparable_reasons
              : compareData.incomparable_reason
              ? [compareData.incomparable_reason]
              : [];
          const jobScoped = Boolean(baselineJobId || candidateJobId);
          const scopeLabel = workloadScope || compareData.workload || "全部负载";
          const hasScopeChoices = availableWorkloadScopes.length > 1 || Boolean(workloadScope);

          return (
            <div className="compare-summary flex flex-col gap-2 bg-[var(--surface-subtle)]/55 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  {singleExecution && <span className="font-semibold text-[var(--text)]">单版本查看</span>}
                  {effVerdict === "pass" && (
                    <Badge tone="success">
                      <CheckCircle2 className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
                      <span>规则通过</span>
                    </Badge>
                  )}
                  {effVerdict === "fail" && (
                    <Badge tone="danger">
                      <XCircle className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
                      <span>触发退化 / 未通过</span>
                    </Badge>
                  )}
                  {effVerdict === "incomplete" && (
                    <Badge tone="warning">
                      <AlertTriangle className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
                      <span>数据不完整</span>
                    </Badge>
                  )}
                  {effVerdict === "observed" && (
                    <Badge tone="neutral">未设判定规则</Badge>
                  )}
                  {activeTab === "perf" && <span className="text-[var(--text-muted)] tabular-nums">
                    {scopeLabel}
                    {compareData.workload_match_mode === "fuzzy_fallback" ? "（子串回退）" : ""} · 口径{" "}
                    {statDisplay} · 匹配 {matchedPoints.length} 点
                    {unmatchedPoints.length > 0 ? ` · 未匹配 ${unmatchedPoints.length} 点` : ""}
                  </span>}
                </div>

                <div className="flex flex-wrap items-center gap-3">
                  <button
                    type="button"
                    onClick={() => setShowRulesPanel((p) => !p)}
                    aria-expanded={showRulesPanel}
                    aria-controls="compare-rules-panel"
                    className="inline-flex items-center gap-1 text-xs font-semibold text-[var(--brand)] bg-transparent border-0 cursor-pointer p-0"
                  >
                    <span>
                      判定规则{activeRuleEntries.length ? ` (${activeRuleEntries.length})` : ""}
                    </span>
                    {showRulesPanel ? (
                      <ChevronUp className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                    ) : (
                      <ChevronDown className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                    )}
                  </button>

                  {!singleExecution && <button
                    type="button"
                    onClick={() => setShowConfigDiffs((p) => !p)}
                    aria-expanded={showConfigDiffs}
                    aria-controls="compare-config-diffs"
                    className="inline-flex items-center gap-1 text-xs font-semibold text-[var(--brand)] bg-transparent border-0 cursor-pointer p-0"
                  >
                    <span>
                      配置差异 ({sameSession ? "同会话" : configDiffs.length > 0 ? `${configDiffs.length} 项` : "一致"})
                    </span>
                    {showConfigDiffs ? (
                      <ChevronUp className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                    ) : (
                      <ChevronDown className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                    )}
                  </button>}
                </div>
              </div>

              {/* Triggered rule failures / fallback / incomplete reasons directly visible in first header strip */}
              {compareData.workload_match_mode === "fuzzy_fallback" &&
                compareData.workload_match_note &&
                !(effVerdict === "incomplete" && incReasons.includes(compareData.workload_match_note)) && (
                  <div
                    role="status"
                    className="rounded-[8px] border border-[var(--amber)]/40 bg-[var(--amber-soft)] px-3 py-2 text-[var(--amber)] flex items-center gap-1.5"
                  >
                    <AlertTriangle className="w-3.5 h-3.5 shrink-0" strokeWidth={1.75} aria-hidden="true" />
                    <span>{compareData.workload_match_note}</span>
                  </div>
                )}

              {triggered.length > 0 && (
                <div
                  role="status"
                  className="rounded-[8px] border border-[var(--crimson)]/35 bg-[var(--crimson-soft)] px-3 py-2 text-[var(--crimson)] flex flex-col gap-1"
                >
                  <div className="font-semibold">未通过项（{triggered.length}）：</div>
                  <ul className="m-0 pl-4 flex flex-col gap-0.5">
                    {triggered.map((tr, i) => {
                      const targetId = tr.row_id || tr.load_key;
                      return (
                        <li key={i} className="tabular-mono flex flex-wrap items-center gap-2">
                          <span>{tr.message}</span>
                          {targetId && (
                            <button
                              type="button"
                              onClick={() => onHighlightedLoadKeyChange(targetId)}
                              aria-label={`高亮定位 ${tr.load_key || targetId}`}
                              className="px-1.5 py-0.5 rounded-[5px] border border-[var(--crimson)]/40 bg-[var(--surface)] text-[11px] font-semibold text-[var(--crimson)] cursor-pointer"
                            >
                              高亮定位
                            </button>
                          )}
                        </li>
                      );
                    })}
                  </ul>
                </div>
              )}

              {effVerdict === "incomplete" && incReasons.length > 0 && (
                <div
                  role="status"
                  className="rounded-[8px] border border-[var(--amber)]/40 bg-[var(--amber-soft)] px-3 py-2 text-[var(--amber)] flex flex-col gap-1"
                >
                  <div className="font-semibold">数据不完整原因：</div>
                  <ul className="m-0 pl-4 flex flex-col gap-0.5">
                    {incReasons.slice(0, 6).map((reason, i) => (
                      <li key={i}>{reason}</li>
                    ))}
                  </ul>
                </div>
              )}

              {/* Explicit workload scope (limits what verdict is computed over) + job scope clear */}
              {(hasScopeChoices || jobScoped) && (
                <div className="flex flex-wrap items-center gap-2">
                  {hasScopeChoices && (
                    <>
                      <span className="text-[var(--text-muted)]">限定比较范围：</span>
                      <Select
                        value={workloadScope || ALL_SCOPES_VALUE}
                        onValueChange={(v) =>
                          onWorkloadScopeChange(v === ALL_SCOPES_VALUE ? null : v)
                        }
                      >
                        <SelectTrigger
                          aria-label="限定比较范围"
                          className="min-h-[28px] w-auto min-w-[150px] text-xs py-0.5"
                        >
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value={ALL_SCOPES_VALUE}>全部负载</SelectItem>
                          {availableWorkloadScopes.map((wl) => (
                            <SelectItem key={wl} value={wl} className="tabular-mono text-xs">
                              {wl}
                            </SelectItem>
                          ))}
                        </SelectContent>
                      </Select>
                    </>
                  )}
                  {jobScoped && (
                    <Button
                      variant="ghost"
                      size="sm"
                      className="min-h-[24px] py-0 px-2 text-xs"
                      onClick={() => onSelectJobs(null, null)}
                    >
                      清除任务限定 ({baselineJobId ? `A:${shortId(baselineJobId, 10)}` : ""}
                      {candidateJobId ? ` B:${shortId(candidateJobId, 10)}` : ""})
                    </Button>
                  )}
                </div>
              )}
            </div>
          );
        })()}

        {/* Pre-release Readiness Summary, Gate Presets & Markdown Export */}
        {compareData && (
          <ReleaseReadinessCard
            compareData={compareData}
            statKey={statKey}
            rules={rules}
            singleExecution={singleExecution}
            onApplyRules={onRulesChange}
            onSwitchTab={onTabChange}
            onToggleConfigDiffs={() => setShowConfigDiffs((p) => !p)}
            onToggleRulesEditor={() => setShowRulesPanel((p) => !p)}
          />
        )}

        {/* Collapsible Regression Rules Editor (collapsed by default — R07) */}
        {showRulesPanel && (
          <form
            id="compare-rules-panel"
            onSubmit={handleApplyRules}
            className="px-4 py-3.5 bg-[var(--surface)] flex flex-col gap-3 text-xs"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="font-semibold text-[var(--text)]">退化判定阈值（留空表示不启用该规则；0 为有效阈值）</div>
                <div className="text-[11px] text-[var(--text-muted)]">
                  规则参数同步写入地址栏、摘要查询和 HTML/JSON 导出，确保分享链接复现同一结论。
                </div>
              </div>
              <div className="flex items-center gap-2">
                <Button type="submit" variant="primary" size="sm">
                  应用规则
                </Button>
                <Button
                  type="button"
                  variant="secondary"
                  size="sm"
                  onClick={() => {
                    setRuleFormError(null);
                    onClearRules();
                  }}
                >
                  清除全部规则
                </Button>
              </div>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
              {RULE_EDITOR_FIELDS.map((field) => (
                <div key={field.key} className="flex flex-col gap-1">
                  <Label htmlFor={`rule-${field.key}`} className="text-[11.5px]">
                    {field.label} ({field.unit})
                  </Label>
                  <Input
                    id={`rule-${field.key}`}
                    name={field.key}
                    type="number"
                    min="0"
                    step="any"
                    inputMode="decimal"
                    placeholder={field.placeholder}
                    value={ruleDraft[field.key] ?? ""}
                    onChange={(e) => {
                      setRuleFormError(null);
                      setRuleDraft((prev) => ({ ...prev, [field.key]: e.target.value }));
                    }}
                    className="min-h-[30px] text-xs tabular-mono"
                  />
                </div>
              ))}
            </div>
            {ruleFormError && (
              <div role="alert" className="text-xs font-semibold text-[var(--crimson)]">
                {ruleFormError}
              </div>
            )}
          </form>
        )}

        {!singleExecution && showConfigDiffs && compareData && (
          <div id="compare-config-diffs" className="px-4 py-3 flex flex-wrap gap-2 text-xs">
            {sameSession ? (
              <span className="text-[var(--text-muted)]">当前选择同一会话，切换不同会话可查看启动参数差异。</span>
            ) : configDiffs.length === 0 ? (
              <Badge tone="success">
                <CheckCircle2 className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
                <span>启动参数与标签完全一致</span>
              </Badge>
            ) : (
              configDiffs.map((d) => (
                <Badge key={d.key} tone="brand" className="tabular-mono">
                  <span>{d.key}:</span>
                  <span>{String(d.baseline ?? "none")}</span>
                  <ArrowRight className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
                  <span>{String(d.candidate ?? "none")}</span>
                </Badge>
              ))
            )}
          </div>
        )}
      </Card>

      {/* Request Error or Loading */}
      {compareError && (
        <div
          role="alert"
          className="rounded-[12px] border border-[var(--crimson)] bg-[var(--crimson-soft)] px-4 py-3 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--crimson)]"
        >
          <span className="inline-flex items-center gap-2 font-semibold">
            <XCircle className="w-4 h-4 shrink-0" strokeWidth={1.75} aria-hidden="true" />
            <span>获取对比结果失败：{compareError}</span>
          </span>
          <Button variant="secondary" size="sm" onClick={onRetryCompare}>
            重试
          </Button>
        </div>
      )}

      {compareLoading && !compareData && (
        <Card className="p-10 text-center text-xs text-[var(--text-muted)]">
          正在计算对比结果…
        </Card>
      )}

      {/* Multi-submission Ambiguity Notice (S03) */}
      {compareData && ambiguities.length > 0 && (
        <div className="rounded-[10px] border border-[var(--amber)] bg-[var(--amber-soft)] px-4 py-2.5 text-xs text-[var(--amber)] flex flex-col gap-1.5">
          <div className="font-semibold flex items-center gap-1.5">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0" strokeWidth={1.75} aria-hidden="true" />
            <span>检测到同一会话存在多次独立提交（默认取最新提交，点击可限定具体任务）：</span>
          </div>
          <div className="flex flex-wrap gap-2">
            {ambiguities.slice(0, 4).map((amb, idx) => (
              <div key={idx} className="inline-flex flex-wrap items-center gap-1">
                <span className="tabular-mono">
                  {amb.load_key || amb.suite_name}:
                </span>
                {(amb.submissions || []).map((sub, si) =>
                  sub.job_id ? (
                    sameSession ? (
                      <span
                        key={sub.job_id}
                        className="inline-flex items-center gap-1 rounded-[6px] border border-[var(--amber)]/50 bg-[var(--surface)] px-1.5 py-0.5 text-[11px] tabular-mono text-[var(--text)]"
                      >
                        <span>
                          {shortId(sub.job_id, 12)} ({sub.rounds}轮)
                        </span>
                        <button
                          type="button"
                          aria-label={`将 ${sub.job_id} 设为基线任务 A`}
                          onClick={() => onSelectJobs(sub.job_id, candidateJobId)}
                          className="px-1.5 py-0.5 rounded-[4px] border border-[var(--control-border)] bg-[var(--control-bg)] text-[var(--text)] text-[10.5px] font-semibold cursor-pointer hover:border-[var(--brand)]"
                        >
                          设为基线 A
                        </button>
                        <button
                          type="button"
                          aria-label={`将 ${sub.job_id} 设为候选任务 B`}
                          onClick={() => onSelectJobs(baselineJobId, sub.job_id)}
                          className="px-1.5 py-0.5 rounded-[4px] border border-[var(--brand)] bg-[var(--brand-soft)] text-[var(--brand)] text-[10.5px] font-semibold cursor-pointer"
                        >
                          设为候选 B
                        </button>
                      </span>
                    ) : (
                      <button
                        key={sub.job_id}
                        type="button"
                        aria-label={`将 ${sub.job_id} 设为${
                          amb.session_id === compareData.baseline_session_id ? "基线任务 A" : "候选任务 B"
                        }`}
                        onClick={() => {
                          if (amb.session_id === compareData.baseline_session_id) {
                            onSelectJobs(sub.job_id, candidateJobId);
                          } else {
                            onSelectJobs(baselineJobId, sub.job_id);
                          }
                        }}
                        className="px-2 py-0.5 rounded-[5px] border border-[var(--amber)]/50 bg-[var(--surface)] text-[var(--text)] text-[11px] tabular-mono cursor-pointer hover:border-[var(--brand)]"
                      >
                        {amb.session_id === compareData.baseline_session_id ? "A: " : "B: "}
                        {shortId(sub.job_id, 12)} ({sub.rounds}轮)
                      </button>
                    )
                  ) : (
                    <span key={si} className="tabular-mono text-[11px]">
                      CLI上报({sub.rounds}轮)
                    </span>
                  )
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* TAB 1: PERFORMANCE COMPARISON */}
      {compareData && activeTab === "perf" && (
        <>
          {matchedPoints.length === 0 ? (
            <EmptyState
              icon={GitCompareArrows}
              title={
                compareData.status === "incomparable"
                  ? "两侧会话暂无同负载可比性能点"
                  : "暂无性能压测对比记录"
              }
              description={
                compareData.incomparable_reason ||
                "相同并发但不同输入/输出长度、或相同 QPS 但不同并发上限的数据不会被混合比较。"
              }
              className="rounded-2xl border border-dashed border-[var(--border-strong)] bg-[var(--surface)]"
            />
          ) : (
            activePoint && (
              <>
                {/* 4-Column Headline Metric Delta Strip */}
                <section
                  aria-label="核心性能对比指标"
                  className="grid grid-cols-2 lg:grid-cols-4 divide-y lg:divide-y-0 lg:divide-x divide-[var(--border)] rounded-2xl studio-card overflow-hidden"
                >
                  {[
                    {
                      label: `输出吞吐 (${activePoint.display_load_key || activePoint.load_key})`,
                      unit: "tok/s",
                      digits: 1,
                      delta: activePoint.output_throughput_tps,
                    },
                    {
                      label: `TTFT ${statDisplay}`,
                      unit: "ms",
                      digits: 1,
                      delta: activePoint.ttft_ms?.[statKey],
                    },
                    {
                      label: `TPOT ${statDisplay}`,
                      unit: "ms",
                      digits: 2,
                      delta: activePoint.tpot_ms?.[statKey],
                    },
                    {
                      label: `端到端 E2E ${statDisplay}`,
                      unit: "ms",
                      digits: 0,
                      delta: activePoint.latency_ms?.[statKey],
                    },
                  ].map((item) => {
                    const mainVal = singleExecution
                      ? item.delta?.candidate ?? item.delta?.baseline
                      : item.delta?.candidate;
                    const baseVal = item.delta?.baseline;
                    const pct = item.delta?.delta_pct;
                    const dir = item.delta?.direction;
                    return (
                      <div key={item.label} className="px-5 py-4">
                        <div className="text-xs font-medium text-[var(--ink-muted)] truncate">
                          {item.label}
                        </div>
                        <div className="mt-1.5 flex items-baseline gap-1.5">
                          <span className="font-mono text-2xl font-semibold tabular-nums text-[var(--ink)]">
                            {mainVal != null ? fmtNum(mainVal, item.digits) : "—"}
                          </span>
                          <span className="text-xs text-[var(--ink-muted)]">{item.unit}</span>
                        </div>
                        {!singleExecution && (
                          <div className="mt-1 flex items-center justify-between gap-2 text-xs tabular-nums">
                            <span className="text-[var(--ink-muted)]">
                              基线 {baseVal != null ? fmtNum(baseVal, item.digits) : "—"}
                            </span>
                            {pct != null && (
                              <span
                                className={cn(
                                  "font-mono font-semibold",
                                  dir === "improved" && "text-[var(--nominal)]",
                                  dir === "regressed" && "text-[var(--danger)]",
                                  dir !== "improved" && dir !== "regressed" && "text-[var(--ink-muted)]"
                                )}
                              >
                                {pct >= 0 ? "+" : ""}
                                {pct.toFixed(1)}%
                              </span>
                            )}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </section>

                {/* Dual Recharts Load-Sweep Comparison Charts */}
                {sweepChartData.length > 0 && (
                  <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                    <div className="rounded-2xl studio-card p-5">
                      <div className="mb-4 flex flex-wrap items-start justify-between gap-2">
                        <div>
                          <h3 className="font-display text-sm font-semibold text-[var(--ink)]">
                            {THROUGHPUT_METRIC_META[throughputMetric].title}
                          </h3>
                          <p className="mt-0.5 text-xs text-[var(--ink-muted)]">
                            {THROUGHPUT_METRIC_META[throughputMetric].subtitle}
                          </p>
                        </div>
                        <SegmentedControl
                          ariaLabel="吞吐指标切换"
                          value={throughputMetric}
                          onChange={setThroughputMetric}
                          options={[
                            { value: "output", label: "输出" },
                            { value: "total", label: "总吞吐" },
                            { value: "request", label: "Req/s" },
                          ]}
                        />
                      </div>
                      <div className="h-60 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                          <LineChart data={sweepChartData} margin={{ top: 6, right: 12, left: -10, bottom: 0 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" vertical={false} />
                            <XAxis dataKey="loadLabel" tick={{ fontSize: 11, fill: "var(--ink-muted)" }} tickLine={false} axisLine={false} />
                            <YAxis tick={{ fontSize: 11, fill: "var(--ink-muted)" }} tickLine={false} axisLine={false} />
                            <Tooltip
                              contentStyle={{
                                backgroundColor: "var(--surface)",
                                borderColor: "var(--border)",
                                borderRadius: "10px",
                                fontSize: "12px",
                                color: "var(--ink)",
                              }}
                            />
                            <Legend wrapperStyle={{ fontSize: "12px" }} />
                            {!singleExecution && (
                              <Line
                                type="monotone"
                                dataKey="baseThroughput"
                                name={`基线 A (${compareData.baseline_session?.revision || "A"})`}
                                stroke="var(--chart-baseline)"
                                strokeWidth={2}
                                strokeDasharray="5 4"
                                dot={{ r: 3 }}
                                isAnimationActive={false}
                                connectNulls
                              />
                            )}
                            <Line
                              type="monotone"
                              dataKey="candThroughput"
                              name={
                                singleExecution
                                  ? `实测 (${compareData.baseline_session?.revision || "当前"})`
                                  : `候选 B (${compareData.candidate_session?.revision || "B"})`
                              }
                              stroke="var(--chart-primary)"
                              strokeWidth={2.5}
                              dot={{ r: 4 }}
                              isAnimationActive={false}
                              connectNulls
                            />
                          </LineChart>
                        </ResponsiveContainer>
                      </div>
                    </div>

                    <div className="rounded-2xl studio-card p-5">
                      <div className="mb-4 flex flex-wrap items-start justify-between gap-2">
                        <div>
                          <h3 className="font-display text-sm font-semibold text-[var(--ink)]">
                            {LATENCY_METRIC_META[latencyMetric].label} ({statDisplay}) 对比
                          </h3>
                          <p className="mt-0.5 text-xs text-[var(--ink-muted)]">
                            {LATENCY_METRIC_META[latencyMetric].description}
                          </p>
                        </div>
                        <SegmentedControl
                          ariaLabel="延迟指标切换"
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
                      <div className="h-60 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                          <LineChart data={sweepChartData} margin={{ top: 6, right: 12, left: -6, bottom: 0 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" vertical={false} />
                            <XAxis dataKey="loadLabel" tick={{ fontSize: 11, fill: "var(--ink-muted)" }} tickLine={false} axisLine={false} />
                            <YAxis tick={{ fontSize: 11, fill: "var(--ink-muted)" }} tickLine={false} axisLine={false} unit="ms" />
                            <Tooltip
                              contentStyle={{
                                backgroundColor: "var(--surface)",
                                borderColor: "var(--border)",
                                borderRadius: "10px",
                                fontSize: "12px",
                                color: "var(--ink)",
                              }}
                            />
                            <Legend wrapperStyle={{ fontSize: "12px" }} />
                            {!singleExecution && (
                              <Line
                                type="monotone"
                                dataKey="baseLatency"
                                name={`基线 A (${compareData.baseline_session?.revision || "A"})`}
                                stroke="var(--chart-baseline)"
                                strokeWidth={2}
                                strokeDasharray="5 4"
                                dot={{ r: 3 }}
                                isAnimationActive={false}
                                connectNulls
                              />
                            )}
                            <Line
                              type="monotone"
                              dataKey="candLatency"
                              name={
                                singleExecution
                                  ? `实测 (${compareData.baseline_session?.revision || "当前"})`
                                  : `候选 B (${compareData.candidate_session?.revision || "B"})`
                              }
                              stroke="var(--chart-secondary)"
                              strokeWidth={2.5}
                              dot={{ r: 4 }}
                              isAnimationActive={false}
                              connectNulls
                            />
                          </LineChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  </section>
                )}

                <Card className="overflow-hidden">
                {/* First-Viewport Workload + Stat Header */}
                <div className="metric-toolbar flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border)]">
                  <div className="flex min-w-0 flex-wrap items-center gap-2.5">
                    <div className="w-60 max-w-full">
                      <Label htmlFor="cmp-wl-trigger" className="sr-only">
                        选择匹配负载点
                      </Label>
                      <Select
                        value={getRowId(activePoint)}
                        onValueChange={(v) => onHighlightedLoadKeyChange(v)}
                      >
                        <SelectTrigger id="cmp-wl-trigger" className="min-h-[34px] text-xs font-bold tabular-mono py-1">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          {matchedPoints.map((pt) => {
                            const rk = getRowId(pt);
                            return (
                              <SelectItem key={rk} value={rk} className="tabular-mono text-xs">
                                {pt.display_load_key || pt.load_key} ({pt.rounds}轮)
                              </SelectItem>
                            );
                          })}
                        </SelectContent>
                      </Select>
                    </div>
                    <span className="text-xs text-[var(--text-muted)]">
                      {singleExecution || activePoint.baseline_rounds === activePoint.candidate_rounds
                        ? activePoint.rounds === 1 ? "单轮实测" : activePoint.rounds + " 轮的中位数"
                        : `基线 ${activePoint.baseline_rounds} 轮 / 候选 ${activePoint.candidate_rounds} 轮中位数`}
                    </span>
                    {activePoint.status !== "ok" && (
                      <Badge tone="warning">
                        {activePoint.status}
                        {activePoint.incomplete_reasons?.length
                          ? `: ${activePoint.incomplete_reasons[0]}`
                          : ""}
                      </Badge>
                    )}
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <Button
                      type="button"
                      variant="secondary"
                      size="sm"
                      onClick={() => openRequestDrilldown()}
                      disabled={!availableDrillRuns.length}
                      title="按 TTFT、E2E、chunk 间隔检索该负载点的慢请求与同时段服务遥测"
                    >
                      <Search className="w-3.5 h-3.5 mr-1" strokeWidth={1.75} aria-hidden="true" />
                      请求下钻
                    </Button>
                    <Tabs value={statKey} onValueChange={(v) => onStatKeyChange(v as CompareStat)}>
                      <TabsList aria-label="延迟分位数口径">
                        <TabsTrigger value="p95">P95</TabsTrigger>
                        <TabsTrigger value="p50">P50</TabsTrigger>
                        <TabsTrigger value="p99">P99</TabsTrigger>
                        <TabsTrigger value="mean">均值</TabsTrigger>
                      </TabsList>
                    </Tabs>
                  </div>
                </div>

                <PerformanceMetrics point={activePoint} stat={statKey} single={singleExecution} />

                {/* Footer: Aggregation Note + Expandable Per-Round & Telemetry Detail */}
                <div className="px-5 py-2.5 border-t border-[var(--border)] bg-[var(--surface-subtle)]/40 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--text-muted)]">
                  <span>{compareData.stats_note || "各轮分位数的中位数"}</span>
                  {activePoint.round_details && <button
                    type="button"
                    onClick={() => setShowRoundsDetail((p) => !p)}
                    aria-expanded={showRoundsDetail}
                    className="inline-flex items-center gap-1 font-semibold text-[var(--brand)] bg-transparent border-0 cursor-pointer p-0"
                  >
                    <span>{showRoundsDetail ? "收起" : "展开"}每轮明细与关联遥测 ({availableDrillRuns.length} 条记录)</span>
                    {showRoundsDetail ? (
                      <ChevronUp className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                    ) : (
                      <ChevronDown className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                    )}
                  </button>}
                </div>

                {showRoundsDetail && activePoint.round_details && (
                  <div className="border-t border-[var(--border)] overflow-x-auto">
                    <table className="w-full border-collapse text-xs tabular-nums whitespace-nowrap">
                      <thead className="bg-[var(--surface-subtle)] text-[var(--text-muted)] border-b border-[var(--border)]">
                        <tr>
                          <th scope="col" className="py-2 px-4 text-left">侧别 / 轮次</th>
                          <th scope="col" className="py-2 px-3 text-left">Run ID</th>
                          <th scope="col" className="py-2 px-3 text-right">输出吞吐</th>
                          <th scope="col" className="py-2 px-3 text-right">TTFT {statDisplay}</th>
                          <th scope="col" className="py-2 px-3 text-right">TPOT {statDisplay}</th>
                          <th scope="col" className="py-2 px-3 text-right">成功/总数</th>
                          <th scope="col" className="py-2 px-4 text-right">KV 峰值 / 排队</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[var(--border)]">
                        {[
                          ...(singleExecution ? [] : activePoint.round_details.baseline.map((r) => ({ side: "基线 A", ...r }))),
                          ...activePoint.round_details.candidate.map((r) => ({ side: singleExecution ? "实测" : "候选 B", ...r })),
                        ].map((r, i) => (
                          <tr key={`${r.run_id || i}-${r.side}`}>
                            <td className="py-2 px-4 font-semibold">
                              <Badge tone={r.side === "基线 A" ? "neutral" : "brand"} className="mr-1.5">
                                {r.side}
                              </Badge>
                              R{r.round}
                            </td>
                            <td className="py-2 px-3 tabular-mono text-[var(--text-muted)]">
                              {shortId(r.run_id, 18)}
                            </td>
                            <td className="py-2 px-3 text-right tabular-mono">
                              {r.output_throughput_tps != null ? `${fmtNum(r.output_throughput_tps, 1)} tok/s` : "—"}
                            </td>
                            <td className="py-2 px-3 text-right tabular-mono">
                              {r.ttft_ms?.[statKey] != null ? `${fmtNum(r.ttft_ms[statKey], 2)} ms` : "—"}
                            </td>
                            <td className="py-2 px-3 text-right tabular-mono">
                              {r.tpot_ms?.[statKey] != null ? `${fmtNum(r.tpot_ms[statKey], 2)} ms` : "—"}
                            </td>
                            <td className="py-2 px-3 text-right tabular-mono">
                              {r.successful_requests ?? "—"} / {r.total_requests ?? "—"}
                            </td>
                            <td className="py-2 px-4 text-right tabular-mono">
                              <span className="inline-flex items-center gap-2">
                                <span>
                                  {r.kv_cache_peak_pct != null ? `${r.kv_cache_peak_pct}%` : "无遥测"}
                                  {r.max_waiting_reqs != null ? ` · wait=${r.max_waiting_reqs}` : ""}
                                </span>
                                {r.run_id && (
                                  <button
                                    type="button"
                                    onClick={() => openRequestDrilldown(r.run_id)}
                                    className="text-[11px] font-semibold text-[var(--brand)] bg-transparent border-0 cursor-pointer p-0 underline-offset-2 hover:underline"
                                  >
                                    请求明细
                                  </button>
                                )}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </Card>
              </>
            )
          )}

          {/* Section 3 Correctness Summary Strip (click numbers -> jumps to filtered Correctness cases!) */}
          {primaryDatasetCorr && (
            <Card className="px-5 py-3.5 flex flex-wrap items-center justify-between gap-3 text-[13px]">
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
                <strong className="text-[var(--text)]">
                  独立正确性评测 · {primaryDatasetCorr.suite_name}
                  {!singleExecution && primaryDatasetCorr.paired_count
                    ? `（同一组 ${primaryDatasetCorr.paired_count} 题）`
                    : ""}
                </strong>
                <span className="tabular-mono">
                  准确率 {!singleExecution && <>{fmtPct(primaryDatasetCorr.baseline_accuracy)} →{" "}</>}
                  <b>{fmtPct(primaryDatasetCorr.candidate_accuracy)}</b>
                  {!singleExecution && primaryDatasetCorr.accuracy_delta_pp != null && (
                    <span
                      className={cn(
                        "ml-1.5 font-semibold",
                        primaryDatasetCorr.accuracy_delta_pp < 0
                          ? "text-[var(--crimson)]"
                          : primaryDatasetCorr.accuracy_delta_pp > 0
                          ? "text-[var(--emerald)]"
                          : "text-[var(--text-muted)]"
                      )}
                    >
                      ({primaryDatasetCorr.accuracy_delta_pp > 0 ? "+" : ""}
                      {primaryDatasetCorr.accuracy_delta_pp.toFixed(2)} pp)
                    </span>
                  )}
                </span>
                {primaryDatasetCorr.coverage_scope === "summary_only" ? (
                  <Badge tone="neutral">仅汇总（无逐题明细）</Badge>
                ) : primaryDatasetCorr.coverage_scope === "missing_cases_artifact" ? (
                  <Badge tone="warning">明细文件缺失</Badge>
                ) : !singleExecution && primaryDatasetCorr.candidate_eval_id && (
                  <div className="inline-flex flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => {
                        onTabChange("correctness");
                        setLocalEvalInspect({
                          evalId: primaryDatasetCorr.candidate_eval_id!,
                          baseEvalId: primaryDatasetCorr.baseline_eval_id,
                          change: "regressed",
                          key: Date.now(),
                        });
                      }}
                      className="px-2 py-0.5 rounded-[6px] border border-[var(--crimson)]/40 bg-[var(--crimson-soft)] text-[var(--crimson)] text-xs font-semibold tabular-mono cursor-pointer hover:border-[var(--crimson)]"
                    >
                      {primaryDatasetCorr.regressed ?? 0} 题由对变错
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        onTabChange("correctness");
                        setLocalEvalInspect({
                          evalId: primaryDatasetCorr.candidate_eval_id!,
                          baseEvalId: primaryDatasetCorr.baseline_eval_id,
                          change: "improved",
                          key: Date.now(),
                        });
                      }}
                      className="px-2 py-0.5 rounded-[6px] border border-[var(--emerald)]/40 bg-[var(--emerald-soft)] text-[var(--emerald)] text-xs font-semibold tabular-mono cursor-pointer hover:border-[var(--emerald)]"
                    >
                      {primaryDatasetCorr.improved ?? 0} 题由错变对
                    </button>
                  </div>
                )}
              </div>
              <Button variant="secondary" size="sm" onClick={() => onTabChange("correctness")}>
                查看全部正确性评测
              </Button>
            </Card>
          )}

          {/* Peak & Minimum Summary (explicitly bound to their exact load points — S04!) */}
          {(compareData.peaks?.baseline?.peak_output_throughput ||
            compareData.peaks?.candidate?.peak_output_throughput) && (
            <PerformancePeaks single={singleExecution} stat={statDisplay} peaks={compareData.peaks} />
          )}

          {/* Unmatched Points Explanation Table */}
          {unmatchedPoints.length > 0 && (
            <Card className="overflow-hidden">
              <div className="px-5 py-3 border-b border-[var(--border)] flex items-center justify-between">
                <h3 className="text-sm font-bold m-0 text-[var(--text)]">
                  未匹配负载点 ({unmatchedPoints.length})
                </h3>
                <span className="text-xs text-[var(--text-muted)]">条件不一致的数据不会混合计算</span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-xs tabular-nums whitespace-nowrap">
                  <thead className="bg-[var(--surface-subtle)] text-[var(--text-muted)] border-b border-[var(--border)]">
                    <tr>
                      <th scope="col" className="py-2 px-4 text-left">来源</th>
                      <th scope="col" className="py-2 px-3 text-left">负载点</th>
                      <th scope="col" className="py-2 px-3 text-right">轮数</th>
                      <th scope="col" className="py-2 px-4 text-left">未匹配原因</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border)]">
                    {unmatchedPoints.map((u, i) => (
                      <tr key={`${u.side}-${u.load_key}-${i}`}>
                        <td className="py-2 px-4">
                          <Badge tone={u.side === "baseline" ? "neutral" : "brand"}>
                            {u.side === "baseline" ? "基线 A" : "候选 B"}
                          </Badge>
                        </td>
                        <td className="py-2 px-3 tabular-mono font-semibold">{u.load_key}</td>
                        <td className="py-2 px-3 text-right tabular-mono">{u.rounds}</td>
                        <td className="py-2 px-4 text-[var(--text-sec)]">{u.reason}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}

          {/* Reused aib plot-metrics Interactive Charts (expanded by default) */}
          {(baseSessionId || candSessionId) &&
            (matchedPoints.length > 0 ||
              unmatchedPoints.length > 0 ||
              Boolean(
                compareData.peaks?.baseline?.peak_output_throughput ||
                  compareData.peaks?.candidate?.peak_output_throughput
              )) && (
              <PlotMetricsFrame
                sessionIds={
                  !candSessionId || !baseSessionId || baseSessionId === candSessionId
                    ? [baseSessionId || candSessionId!]
                    : [baseSessionId, candSessionId]
                }
                baselineJobId={baseSessionId ? baselineJobId : candidateJobId}
                candidateJobId={candSessionId && baseSessionId ? candidateJobId : null}
                baselineSessionId={baseSessionId || candSessionId}
                workload={workloadScope}
                stat={statKey}
              />
            )}

          {/* Windowed Prometheus KV Cache Peak (%) Telemetry */}
          {kvSweepData.length > 0 && (
            <Card className="overflow-hidden">
              <div className="px-5 py-3 border-b border-[var(--border)] flex items-center justify-between gap-2">
                <h3 className="text-sm font-bold m-0 text-[var(--text)]">
                  测试时间窗服务端 KV Cache 峰值 (%)
                </h3>
                <Badge tone="neutral" className="tabular-mono">
                  Windowed /metrics
                </Badge>
              </div>
              <div className="p-4">
                <div className="h-[220px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={kvSweepData} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                      <XAxis dataKey="x" tick={{ fontSize: 11, fill: "var(--text-muted)" }} />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: "var(--text-muted)" }} width={42} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "var(--surface)",
                          borderColor: "var(--border)",
                          borderRadius: "8px",
                          color: "var(--text)",
                          fontSize: "12px",
                        }}
                      />
                      <ReferenceLine y={85} stroke="var(--crimson)" strokeDasharray="3 3" />
                      <Legend wrapperStyle={{ fontSize: "12px" }} />
                      {!singleExecution && (
                        <Line
                          type="monotone"
                          dataKey="baseKv"
                          name="基线 KV 峰值 %"
                          stroke="var(--amber)"
                          strokeWidth={2}
                          strokeDasharray="5 4"
                          isAnimationActive={false}
                        />
                      )}
                      <Line
                        type="monotone"
                        dataKey="candKv"
                        name={singleExecution ? "KV 峰值 %" : "候选 KV 峰值 %"}
                        stroke="var(--brand)"
                        strokeWidth={2.4}
                        isAnimationActive={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </Card>
          )}
        </>
      )}

      {/* TAB 2: FULL CLI OUTPUT REPORT */}
      {compareData && activeTab === "cli" && (
        !activePoint ? (
          <EmptyState
            icon={GitCompareArrows}
            title="暂无可渲染的 CLI 性能报表"
            description="请先完成一次性能压测或选择包含匹配负载点的版本组合。"
            className="rounded-2xl border border-dashed border-[var(--border-strong)] bg-[var(--surface)]"
          />
        ) : (
          <Card className="overflow-hidden" aria-label="完整 CLI 终端输出报告">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border)] px-6 py-4">
              <div>
                <h2 className="font-display text-sm font-semibold text-[var(--ink)]">
                  完整 CLI 输出模式（Benchmark Summary &amp; Latency / Token Metrics）
                </h2>
                <p className="mt-0.5 text-xs text-[var(--ink-muted)]">
                  与终端执行 <code className="font-mono">aib bench</code> /{" "}
                  <code className="font-mono">aib compare</code> 输出格式一致，包含 Mean / P50 / P95 / P99 分位表
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2.5">
                <Select
                  value={getRowId(activePoint)}
                  onValueChange={(v) => onHighlightedLoadKeyChange(v)}
                >
                  <SelectTrigger aria-label="选择负载点" className="min-h-[32px] w-48 text-xs font-mono py-1">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {matchedPoints.map((pt) => {
                      const rk = getRowId(pt);
                      return (
                        <SelectItem key={rk} value={rk} className="font-mono text-xs">
                          {pt.display_load_key || pt.load_key}
                        </SelectItem>
                      );
                    })}
                  </SelectContent>
                </Select>
                <SegmentedControl
                  ariaLabel="CLI 输出视角"
                  value={singleExecution && cliMode === "compare" ? "base" : cliMode}
                  onChange={setCliMode}
                  options={[
                    ...(!singleExecution ? [{ value: "compare" as const, label: "A/B 对比 + 候选表" }] : []),
                    ...(!singleExecution ? [{ value: "cand" as const, label: "候选 B" }] : []),
                    { value: "base" as const, label: singleExecution ? "实测汇总" : "基线 A" },
                  ]}
                />
                <CopyButton label="复制完整 CLI 表格" getText={() => cliOutputText} />
              </div>
            </div>
            <div className="p-6">
              <pre
                tabIndex={0}
                className="m-0 overflow-x-auto rounded-xl border border-[var(--border)] bg-[var(--code-bg)] p-5 font-mono text-xs leading-relaxed text-[var(--code-ink)] select-text"
              >
                {cliOutputText}
              </pre>
            </div>
          </Card>
        )
      )}

      {/* TAB 3: CORRECTNESS COMPARISON */}
      {compareData && activeTab === "correctness" && (
        <CorrectnessTab
          compareData={compareData}
          singleExecution={singleExecution}
          platformInfo={platformInfo}
          initialInspect={localEvalInspect || initialEvalInspect}
          onSyncUrlEval={onSyncUrlEval}
          onJumpToLaunch={() => onJumpToLaunch("correctness")}
        />
      )}

      {/* A08 SLOW-REQUEST DRILLDOWN SHEET */}
      <Sheet open={drillOpen} onOpenChange={setDrillOpen}>
        <SheetContent className="max-w-3xl">
          <SheetHeader>
            <SheetTitle>请求级性能下钻 · {activePoint?.display_load_key || activePoint?.load_key || "当前负载点"}</SheetTitle>
            <SheetDescription>
              区分客户端排队等待、请求发出后 TTFT 与后续流式片段间隔，并叠加同时段服务端遥测窗口。
            </SheetDescription>
          </SheetHeader>
          <div className="flex-1 overflow-y-auto px-5 py-4 space-y-4 text-xs">
            {/* Run & Filter Controls */}
            <div className="grid grid-cols-1 sm:grid-cols-4 gap-2">
              <div className="sm:col-span-2">
                <Label className="mb-1 block">选择 Run</Label>
                <Select
                  value={drillRunId}
                  onValueChange={(nextId) => {
                    setDrillRunId(nextId);
                    setDrillOffset(0);
                    setSelectedReqId(null);
                    setSelectedReqDetail(null);
                    void loadDrillList(nextId, { offset: 0 });
                  }}
                >
                  <SelectTrigger>
                    <SelectValue placeholder="选择一次运行" />
                  </SelectTrigger>
                  <SelectContent>
                    {availableDrillRuns.map((item) => (
                      <SelectItem key={item.runId} value={item.runId}>
                        {item.label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <div>
                <Label className="mb-1 block">排序指标</Label>
                <Select
                  value={drillSortBy}
                  onValueChange={(val) => {
                    const next = val as "e2e_ms" | "ttft_ms" | "max_chunk_gap_ms";
                    setDrillSortBy(next);
                    setDrillOffset(0);
                    void loadDrillList(drillRunId, { sortBy: next, offset: 0 });
                  }}
                >
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="e2e_ms">E2E 耗时</SelectItem>
                    <SelectItem value="ttft_ms">TTFT</SelectItem>
                    <SelectItem value="max_chunk_gap_ms">最大 Chunk 间隔</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <div>
                <Label className="mb-1 block">缓存 / 成功筛选</Label>
                <div className="flex gap-1.5">
                  <Select
                    value={drillCacheFilter}
                    onValueChange={(val) => {
                      setDrillCacheFilter(val);
                      setDrillOffset(0);
                      void loadDrillList(drillRunId, { cacheStatus: val, offset: 0 });
                    }}
                  >
                    <SelectTrigger className="flex-1">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="all">缓存:全部</SelectItem>
                      <SelectItem value="hit">命中</SelectItem>
                      <SelectItem value="miss">未命中</SelectItem>
                      <SelectItem value="unknown">未知</SelectItem>
                    </SelectContent>
                  </Select>
                  <Select
                    value={drillSuccessFilter}
                    onValueChange={(val) => {
                      setDrillSuccessFilter(val);
                      setDrillOffset(0);
                      void loadDrillList(drillRunId, { success: val, offset: 0 });
                    }}
                  >
                    <SelectTrigger className="flex-1">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="all">状态:全部</SelectItem>
                      <SelectItem value="true">仅成功</SelectItem>
                      <SelectItem value="false">仅失败</SelectItem>
                    </SelectContent>
                  </Select>
                </div>
              </div>
            </div>

            {drillLoading && (
              <div className="py-8 text-center text-[var(--text-muted)]">正在加载请求明细…</div>
            )}

            {drillError && (
              <div className="rounded-[8px] border border-[var(--crimson)]/30 bg-[var(--crimson-soft)] px-3 py-2 text-[var(--crimson)]">
                {drillError}
              </div>
            )}

            {!drillLoading && !drillError && drillListData?.historical_no_details && (
              <div className="rounded-[10px] border border-[var(--border)] bg-[var(--surface-subtle)] p-4 text-[var(--text-secondary)] space-y-1">
                <div className="font-semibold text-[var(--text)]">历史运行无逐请求明细</div>
                <div>{drillListData.message || "该运行未保存逐请求明细（历史运行或未开启明细采集），汇总指标仍保持有效。"}</div>
              </div>
            )}

            {!drillLoading && !drillError && drillListData && !drillListData.historical_no_details && (
              <>
                {/* Group Summary Strip */}
                <div className="rounded-[10px] border border-[var(--border)] bg-[var(--surface-subtle)]/60 p-3 grid grid-cols-2 sm:grid-cols-4 gap-2 tabular-nums">
                  <div>
                    <div className="text-[11px] text-[var(--text-muted)]">匹配样本量</div>
                    <div className="font-semibold">
                      {drillListData.total_matched ?? 0} / {drillListData.total_events ?? drillListData.total_matched ?? 0}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-[var(--text-muted)]">E2E P50 / P95</div>
                    <div className="font-semibold tabular-mono">
                      {fmtNum(drillListData.summary?.e2e_ms_p50, 1)} / {fmtNum(drillListData.summary?.e2e_ms_p95, 1)} ms
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-[var(--text-muted)]">缓存分布 (H / M / U)</div>
                    <div className="font-semibold tabular-mono">
                      {drillListData.groups?.cache_status?.hit?.count ?? 0} /{" "}
                      {drillListData.groups?.cache_status?.miss?.count ?? 0} /{" "}
                      {drillListData.groups?.cache_status?.unknown?.count ?? 0}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-[var(--text-muted)]">成功 / 失败</div>
                    <div className="font-semibold tabular-mono">
                      {drillListData.groups?.success?.true?.count ?? 0} /{" "}
                      {drillListData.groups?.success?.false?.count ?? 0}
                    </div>
                  </div>
                </div>

                {/* Paginated Request List */}
                {(() => {
                  const rows: RunRequestEvent[] = drillListData.items || drillListData.events || [];
                  const totalMatched = drillListData.total_matched ?? drillListData.total ?? rows.length;
                  return (
                    <div className="rounded-[10px] border border-[var(--border)] overflow-x-auto">
                      <table className="w-full border-collapse text-xs tabular-nums whitespace-nowrap">
                        <thead className="bg-[var(--surface-subtle)] text-[var(--text-muted)] border-b border-[var(--border)]">
                          <tr>
                            <th scope="col" className="py-2 px-3 text-left">Request ID / 角色</th>
                            <th scope="col" className="py-2 px-2 text-right">输入/输出</th>
                            <th scope="col" className="py-2 px-2 text-center">缓存</th>
                            <th scope="col" className="py-2 px-2 text-right">排队</th>
                            <th scope="col" className="py-2 px-2 text-right">TTFT</th>
                            <th scope="col" className="py-2 px-2 text-right">E2E</th>
                            <th scope="col" className="py-2 px-2 text-right">最大间隔</th>
                            <th scope="col" className="py-2 px-3 text-center">状态</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[var(--border)]">
                          {rows.map((ev) => {
                            const isSel = selectedReqId === ev.request_id;
                            return (
                              <tr
                                key={ev.request_id}
                                onClick={() => void openRequestDetail(drillRunId, ev.request_id)}
                                className={cn(
                                  "cursor-pointer transition-colors hover:bg-[var(--surface-subtle)]",
                                  isSel && "bg-[var(--brand-soft)]/50"
                                )}
                              >
                                <td className="py-2 px-3 font-medium">
                                  <span className="tabular-mono">{shortId(ev.request_id, 18)}</span>
                                  {ev.role && ev.role !== "background" && (
                                    <Badge tone="neutral" className="ml-1.5">{ev.role}</Badge>
                                  )}
                                </td>
                                <td className="py-2 px-2 text-right tabular-mono">
                                  {ev.prompt_tokens ?? "—"} / {ev.completion_tokens ?? "—"}
                                </td>
                                <td className="py-2 px-2 text-center">
                                  <Badge
                                    tone={
                                      ev.cache_status === "hit"
                                        ? "success"
                                        : ev.cache_status === "miss"
                                        ? "warning"
                                        : "neutral"
                                    }
                                  >
                                    {ev.cache_status || "unknown"}
                                  </Badge>
                                </td>
                                <td className="py-2 px-2 text-right tabular-mono">
                                  {ev.queue_wait_ms != null ? `${fmtNum(ev.queue_wait_ms, 1)} ms` : "—"}
                                </td>
                                <td className="py-2 px-2 text-right tabular-mono">
                                  {ev.ttft_ms != null ? `${fmtNum(ev.ttft_ms, 1)} ms` : "—"}
                                </td>
                                <td className="py-2 px-2 text-right tabular-mono font-semibold">
                                  {ev.e2e_ms != null ? `${fmtNum(ev.e2e_ms, 1)} ms` : "—"}
                                </td>
                                <td className="py-2 px-2 text-right tabular-mono">
                                  {ev.max_chunk_gap_ms != null ? `${fmtNum(ev.max_chunk_gap_ms, 1)} ms` : "—"}
                                </td>
                                <td className="py-2 px-3 text-center">
                                  <Badge tone={ev.success ? "success" : "danger"}>
                                    {ev.success ? "OK" : ev.error_category || "ERR"}
                                  </Badge>
                                </td>
                              </tr>
                            );
                          })}
                          {rows.length === 0 && (
                            <tr>
                              <td colSpan={8} className="py-6 text-center text-[var(--text-muted)]">
                                当前筛选条件下无匹配请求
                              </td>
                            </tr>
                          )}
                        </tbody>
                      </table>
                      <div className="px-3 py-2 border-t border-[var(--border)] bg-[var(--surface-subtle)]/40 flex items-center justify-between">
                        <span className="text-[var(--text-muted)] tabular-mono">
                          第 {drillOffset + 1}–{drillOffset + rows.length} 条 / 共 {totalMatched} 条
                        </span>
                        <div className="flex gap-1.5">
                          <Button
                            type="button"
                            variant="secondary"
                            size="sm"
                            disabled={drillOffset <= 0 || drillLoading}
                            onClick={() => {
                              const nextOff = Math.max(0, drillOffset - drillLimit);
                              setDrillOffset(nextOff);
                              void loadDrillList(drillRunId, { offset: nextOff });
                            }}
                          >
                            上一页
                          </Button>
                          <Button
                            type="button"
                            variant="secondary"
                            size="sm"
                            disabled={!drillListData.has_more || drillLoading}
                            onClick={() => {
                              const nextOff = drillOffset + drillLimit;
                              setDrillOffset(nextOff);
                              void loadDrillList(drillRunId, { offset: nextOff });
                            }}
                          >
                            下一页
                          </Button>
                        </div>
                      </div>
                    </div>
                  );
                })()}

                {/* Single Request Phase Timeline & Server Telemetry Alignment */}
                {selectedReqId && (
                  <div className="rounded-[10px] border border-[var(--border)] bg-[var(--surface)] p-4 space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="font-semibold text-[var(--text)]">
                        单请求时间线 · <span className="tabular-mono">{selectedReqId}</span>
                      </div>
                      {selectedReqDetail && (
                        <Badge tone={selectedReqDetail.success ? "success" : "danger"}>
                          {selectedReqDetail.success ? "成功" : `失败 (${selectedReqDetail.error_category || "error"})`}
                        </Badge>
                      )}
                    </div>

                    {detailLoading && <div className="text-[var(--text-muted)]">加载时间线细节…</div>}
                    {detailError && <div className="text-[var(--crimson)]">{detailError}</div>}

                    {selectedReqDetail && !detailLoading && (
                      <>
                        {/* Split Client Scheduling Wait vs In-Flight TTFT vs Streaming Decode */}
                        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                          <div className="rounded-[8px] border border-[var(--border)] p-2.5">
                            <div className="text-[11px] text-[var(--text-muted)]">客户端调度等待</div>
                            <div className="font-bold tabular-mono mt-0.5">
                              {selectedReqDetail.phases?.queue_wait_ms != null
                                ? `${fmtNum(selectedReqDetail.phases.queue_wait_ms, 2)} ms`
                                : "—"}
                            </div>
                          </div>
                          <div className="rounded-[8px] border border-[var(--border)] p-2.5">
                            <div className="text-[11px] text-[var(--text-muted)]">发出后 TTFT</div>
                            <div className="font-bold tabular-mono mt-0.5">
                              {selectedReqDetail.phases?.ttft_ms != null
                                ? `${fmtNum(selectedReqDetail.phases.ttft_ms, 2)} ms`
                                : "—"}
                            </div>
                          </div>
                          <div className="rounded-[8px] border border-[var(--border)] p-2.5">
                            <div className="text-[11px] text-[var(--text-muted)]">后续流式解码</div>
                            <div className="font-bold tabular-mono mt-0.5">
                              {selectedReqDetail.phases?.decode_ms != null
                                ? `${fmtNum(selectedReqDetail.phases.decode_ms, 2)} ms`
                                : "—"}
                            </div>
                          </div>
                          <div className="rounded-[8px] border border-[var(--border)] p-2.5">
                            <div className="text-[11px] text-[var(--text-muted)]">最大片段间隔</div>
                            <div className="font-bold tabular-mono mt-0.5">
                              {selectedReqDetail.phases?.max_chunk_gap_ms != null
                                ? `${fmtNum(selectedReqDetail.phases.max_chunk_gap_ms, 2)} ms`
                                : "—"}
                            </div>
                          </div>
                        </div>

                        {/* Timeline / Non-Streaming / Failed Note & SSE Multi-Token Disclaimer */}
                        <div className="rounded-[8px] bg-[var(--surface-subtle)] px-3 py-2 text-[var(--text-secondary)] space-y-1">
                          <div>{selectedReqDetail.chunk_timeline?.note || selectedReqDetail.timeline_note}</div>
                          <div className="text-[11px] text-[var(--text-muted)]">
                            注：SSE 单个片段可能包含多个 token；未开启逐片段捕获或缺少逐 token 数据时仅展示整体指标或片段间隔。
                          </div>
                          {selectedReqDetail.chunk_timeline?.captured &&
                            selectedReqDetail.chunk_timeline.gaps_ms.length > 0 && (
                              <div className="text-[11px] tabular-mono pt-1 overflow-x-auto">
                                Chunk 间隔序列 (ms):{" "}
                                {selectedReqDetail.chunk_timeline.gaps_ms
                                  .slice(0, 30)
                                  .map((g) => fmtNum(g, 1))
                                  .join(", ")}
                                {selectedReqDetail.chunk_timeline.gaps_ms.length > 30
                                  ? ` … (+${selectedReqDetail.chunk_timeline.gaps_ms.length - 30} more)`
                                  : ""}
                              </div>
                            )}
                        </div>

                        {/* Aligned Server Telemetry */}
                        <div className="rounded-[8px] border border-[var(--border)] p-3 space-y-1.5">
                          <div className="flex items-center justify-between">
                            <span className="font-semibold">同时段服务端遥测对齐</span>
                            <Badge
                              tone={
                                selectedReqDetail.telemetry?.alignment_status === "aligned"
                                  ? "success"
                                  : "warning"
                              }
                            >
                              {selectedReqDetail.telemetry?.alignment_status || "unknown"}
                            </Badge>
                          </div>
                          <div className="text-[var(--text-secondary)]">
                            {selectedReqDetail.telemetry?.message ||
                              `窗口内采样点数: ${selectedReqDetail.telemetry?.sample_count ?? 0}`}
                          </div>
                          {(selectedReqDetail.telemetry?.sample_count ?? 0) > 0 && (
                            <div className="text-[11px] tabular-mono text-[var(--text-muted)]">
                              KV 峰值: {fmtNum(selectedReqDetail.telemetry?.summary?.kv_cache_peak_pct, 1)}% · 最大等待队列:{" "}
                              {selectedReqDetail.telemetry?.summary?.max_waiting_reqs ?? "—"} · 采样点:{" "}
                              {selectedReqDetail.telemetry?.sample_count}
                            </div>
                          )}
                        </div>
                      </>
                    )}
                  </div>
                )}
              </>
            )}
          </div>
        </SheetContent>
      </Sheet>
    </div>
  );
}
