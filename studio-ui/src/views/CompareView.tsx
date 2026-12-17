import * as React from "react";
import {
  AlertTriangle,
  ArrowDownRight,
  ArrowLeftRight,
  ArrowRight,
  ArrowUpRight,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Download,
  GitCompareArrows,
  Link2,
  Pin,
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
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import {
  COMPARE_RULE_KEYS,
  type CompareResponse,
  type CompareRuleKey,
  type CompareRules,
  type CompareStat,
  type JobRecord,
  type MatchedLoadPoint,
  type MetricDelta,
  type PlatformInfo,
  type RunRequestDetailResponse,
  type RunRequestEvent,
  type RunRequestsResponse,
  type ServiceSession,
} from "../types";
import { formatRuleNumber, type CompareTabId } from "../lib/urlState";
import {
  buildCompareExportUrl,
  fetchJobs,
  fetchRunRequestDetail,
  fetchRunRequests,
  fetchSessions,
} from "../lib/api";
import { PagedListController } from "../lib/pagedQuery";
import { cn, fmtNum, fmtPct, fmtTimestamp, formatDirectionLabel, shortId } from "../lib/utils";
import { Button } from "../components/ui/button";
import { Input, Label } from "../components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "../components/ui/select";
import { Tabs, TabsList, TabsTrigger } from "../components/ui/tabs";
import {
  Badge,
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "../components/ui/sheet";
import { CorrectnessTab } from "./CorrectnessTab";

const AUTO_JOB_VALUE = "__auto__";

function formatJobOption(j: JobRecord): string {
  const runs = j.run_ids?.length ?? 0;
  const evals = j.eval_ids?.length ?? 0;
  const out = runs > 0 || evals > 0 ? `${runs}B/${evals}E` : j.status;
  return `${shortId(j.job_id, 18)} · ${j.job_type} · ${out} · ${fmtTimestamp(j.created_at)}`;
}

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
  onJumpToLaunch: () => void;
}

export function CompareView({
  sessions,
  sessionsHasMore,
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
  onSwapSessions,
  onSelectJobs,
  onPinBaseline,
  onSyncUrlEval,
  initialEvalInspect,
  onJumpToLaunch,
}: CompareViewProps) {
  // ALL hooks declared unconditionally at top (fixes S04 conditional useMemo bug!)
  const [sessionSearch, setSessionSearch] = React.useState("");
  const [pinBusy, setPinBusy] = React.useState(false);
  const [copiedLink, setCopiedLink] = React.useState(false);
  const [showConfigDiffs, setShowConfigDiffs] = React.useState(false);
  const [showRulesPanel, setShowRulesPanel] = React.useState(false);
  const [ruleDraft, setRuleDraft] = React.useState<Record<string, string>>({});
  const [ruleFormError, setRuleFormError] = React.useState<string | null>(null);
  const [showRoundsDetail, setShowRoundsDetail] = React.useState(false);
  const [showDiagnostics, setShowDiagnostics] = React.useState(false);
  const [diagMetric, setDiagMetric] = React.useState<"output_tps" | "ttft_ms" | "tpot_ms" | "latency_ms">("output_tps");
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

  // F08: Load selectable jobs for baseline & candidate sessions so same-session A/B job comparison works directly in UI!
  const [baseSessionJobs, setBaseSessionJobs] = React.useState<JobRecord[]>([]);
  const [candSessionJobs, setCandSessionJobs] = React.useState<JobRecord[]>([]);

  React.useEffect(() => {
    if (!baseSessionId) {
      setBaseSessionJobs([]);
      return;
    }
    const ctrl = new AbortController();
    fetchJobs({ session_id: baseSessionId, limit: 100 }, ctrl.signal)
      .then((res) => {
        if (!ctrl.signal.aborted) setBaseSessionJobs(res.jobs || []);
      })
      .catch(() => {
        if (!ctrl.signal.aborted) setBaseSessionJobs([]);
      });
    return () => ctrl.abort();
  }, [baseSessionId]);

  React.useEffect(() => {
    if (!candSessionId) {
      setCandSessionJobs([]);
      return;
    }
    if (candSessionId === baseSessionId) {
      setCandSessionJobs(baseSessionJobs);
      return;
    }
    const ctrl = new AbortController();
    fetchJobs({ session_id: candSessionId, limit: 100 }, ctrl.signal)
      .then((res) => {
        if (!ctrl.signal.aborted) setCandSessionJobs(res.jobs || []);
      })
      .catch(() => {
        if (!ctrl.signal.aborted) setCandSessionJobs([]);
      });
    return () => ctrl.abort();
  }, [candSessionId, baseSessionId, baseSessionJobs]);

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

  const availableDrillRuns = React.useMemo(() => {
    if (!activePoint) return [] as Array<{ runId: string; label: string }>;
    const out: Array<{ runId: string; label: string }> = [];
    (activePoint.candidate_run_ids || []).forEach((id, idx) => {
      if (id) out.push({ runId: id, label: `候选 B · R${idx + 1} (${shortId(id, 14)})` });
    });
    (activePoint.baseline_run_ids || []).forEach((id, idx) => {
      if (id) out.push({ runId: id, label: `基线 A · R${idx + 1} (${shortId(id, 14)})` });
    });
    return out;
  }, [activePoint]);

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
        });
        setDrillListData(res);
      } catch (e: any) {
        setDrillError(e?.message || "加载慢请求明细失败");
        setDrillListData(null);
      } finally {
        setDrillLoading(false);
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
    setSelectedReqId(reqId);
    setDetailLoading(true);
    setDetailError(null);
    try {
      const detail = await fetchRunRequestDetail(runId, reqId);
      setSelectedReqDetail(detail);
    } catch (e: any) {
      setDetailError(e?.message || "加载单请求时间线失败");
      setSelectedReqDetail(null);
    } finally {
      setDetailLoading(false);
    }
  }, []);

  // Separate Concurrency vs QPS chart data (NEVER merge different modes or workloads onto one axis!)
  const { concSweepData, qpsSweepData, kvSweepData } = React.useMemo(() => {
    const sameWl = activePoint
      ? matchedPoints.filter((p) => p.workload === activePoint.workload)
      : matchedPoints;

    const getVal = (pt: MatchedLoadPoint, side: "baseline" | "candidate") => {
      if (diagMetric === "output_tps") return pt.output_throughput_tps?.[side];
      if (diagMetric === "ttft_ms") return pt.ttft_ms?.[statKey]?.[side];
      if (diagMetric === "tpot_ms") return pt.tpot_ms?.[statKey]?.[side];
      return pt.latency_ms?.[statKey]?.[side];
    };

    const concPts = sameWl
      .filter((p) => p.mode === "concurrency" && p.max_concurrency != null)
      .map((p) => ({
        x: p.max_concurrency as number,
        rowId: getRowId(p),
        loadKey: p.load_key,
        base: getVal(p, "baseline"),
        cand: getVal(p, "candidate"),
      }))
      .sort((a, b) => a.x - b.x);

    const qpsPts = sameWl
      .filter((p) => (p.mode === "qps" || p.mode === "qps+concurrency") && p.request_rate != null)
      .map((p) => ({
        x: p.request_rate as number,
        rowId: getRowId(p),
        loadKey: p.load_key,
        base: getVal(p, "baseline"),
        cand: getVal(p, "candidate"),
      }))
      .sort((a, b) => a.x - b.x);

    const kvPts = sameWl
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

    return { concSweepData: concPts, qpsSweepData: qpsPts, kvSweepData: kvPts };
  }, [matchedPoints, activePoint, diagMetric, statKey, getRowId]);

  const paretoSeries = React.useMemo(() => {
    const bAll = compareData?.pareto?.baseline || [];
    const cAll = compareData?.pareto?.candidate || [];
    return {
      baseFrontier: bAll.filter((p) => p.is_pareto),
      baseDominated: bAll.filter((p) => !p.is_pareto),
      candFrontier: cAll.filter((p) => p.is_pareto),
      candDominated: cAll.filter((p) => !p.is_pareto),
    };
  }, [compareData?.pareto]);

  const primaryDatasetCorr = React.useMemo(
    () => correctnessItems.find((c) => c.eval_type === "dataset") || null,
    [correctnessItems]
  );

  const handlePin = async () => {
    setPinBusy(true);
    try {
      await onPinBaseline();
    } finally {
      setPinBusy(false);
    }
  };

  const handleCopyShareLink = () => {
    navigator.clipboard?.writeText(window.location.href);
    setCopiedLink(true);
    setTimeout(() => setCopiedLink(false), 1500);
  };

  const formatSessionOption = (s: ServiceSession) => {
    const rev = s.revision || "版本未知";
    const model = s.model || "模型未知";
    const prefix = s.is_baseline ? "[平台默认基线] " : "";
    return `${prefix}${model} · ${rev} · ${fmtTimestamp(s.started_at)} · ${shortId(s.session_id, 12)} (${s.bench_count}B/${s.eval_count}E)`;
  };

  const renderDeltaCell = (
    delta: MetricDelta | undefined,
    opts: { isPp?: boolean; higherIsBetter?: boolean; singleExecution?: boolean } = {}
  ) => {
    if (!delta || opts.singleExecution) {
      return { changeTxt: "—", noteTxt: opts.singleExecution ? "单次查看" : "缺失", tone: "neutral" as const };
    }
    const hib = opts.higherIsBetter ?? delta.higher_is_better ?? true;
    const dir = delta.direction;
    const noteTxt = formatDirectionLabel(dir, hib);
    const tone =
      dir === "improved"
        ? ("success" as const)
        : dir === "regressed"
        ? ("danger" as const)
        : ("neutral" as const);

    if (opts.isPp) {
      const dpp = delta.delta_pp;
      if (dpp == null) return { changeTxt: "—", noteTxt: "缺失", tone: "neutral" as const };
      return {
        changeTxt: `${dpp > 0 ? "+" : ""}${dpp.toFixed(2)} pp`,
        noteTxt,
        tone,
        up: dpp > 0,
        down: dpp < 0,
      };
    }

    if (delta.delta_pct != null) {
      const dp = delta.delta_pct;
      return {
        changeTxt: `${dp > 0 ? "+" : ""}${dp.toFixed(1)}%`,
        noteTxt,
        tone,
        up: dp > 0,
        down: dp < 0,
      };
    }
    if (delta.delta != null) {
      const d = delta.delta;
      return {
        changeTxt: `${d > 0 ? "+" : ""}${fmtNum(d, 2)} (基线 0)`,
        noteTxt,
        tone,
        up: d > 0,
        down: d < 0,
      };
    }
    return { changeTxt: "—", noteTxt: "缺失", tone: "neutral" as const };
  };

  // Explicit deleted/missing record banner (S08: never silently auto-reselect!)
  if (missingRecordNotice) {
    return (
      <div className="rounded-[12px] border border-[var(--crimson)] bg-[var(--surface)] p-6 flex flex-col gap-3">
        <div className="flex items-center gap-2 text-sm font-bold text-[var(--crimson)]">
          <XCircle className="w-5 h-5 shrink-0" strokeWidth={1.75} aria-hidden="true" />
          <span>链接指向的记录不存在或已被删除</span>
        </div>
        <p className="text-xs text-[var(--text-sec)] m-0">{missingRecordNotice}</p>
        <p className="text-xs text-[var(--text-muted)] m-0">
          为避免误读对比结论，平台不会自动改选其他会话。请手动从下方重新选择会话。
        </p>
        {sessions.length > 0 && (
          <div className="flex flex-wrap items-center gap-2 pt-1">
            <Button
              variant="primary"
              size="sm"
              onClick={() => {
                const pinned = sessions.find((s) => s.is_baseline) || sessions[sessions.length - 1];
                const cand = sessions.find((s) => s.session_id !== pinned.session_id) || pinned;
                onSelectBase(pinned.session_id);
                onSelectCand(cand.session_id);
              }}
            >
              重新选择可用会话
            </Button>
          </div>
        )}
      </div>
    );
  }

  // Empty DB state
  if (!sessions.length && !compareLoading) {
    return (
      <div className="rounded-[12px] border border-dashed border-[var(--control-border)] bg-[var(--surface)] px-6 py-12 text-center">
        <div className="mx-auto mb-3 flex h-10 w-10 items-center justify-center rounded-[10px] bg-[var(--surface-subtle)] text-[var(--brand)]">
          <GitCompareArrows className="w-5 h-5" strokeWidth={1.75} aria-hidden="true" />
        </div>
        <h2 className="text-[15px] font-bold text-[var(--text)] m-0">暂无可对比的服务会话</h2>
        <p className="text-[13px] text-[var(--text-muted)] max-w-lg mx-auto mt-1.5 mb-4">
          前往「发起测试」执行性能压测或正确性评测，或通过 CLI <code className="tabular-mono px-1.5 py-0.5 rounded bg-[var(--surface-subtle)]">--report-to {window.location.origin}</code> 上报结果。基线服务下线后历史记录仍可对比。
        </p>
        <Button variant="primary" size="sm" onClick={onJumpToLaunch}>
          <Play className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
          <span>前往发起测试</span>
        </Button>
      </div>
    );
  }

  const sameSession = Boolean(compareData?.same_session || (baseSessionId && baseSessionId === candSessionId));
  const singleExecution = Boolean(
    compareData
      ? compareData.single_execution ?? compareData.comparison_mode === "single"
      : sameSession && (!baselineJobId || !candidateJobId || baselineJobId === candidateJobId)
  );
  const canSwap = Boolean(baseSessionId && candSessionId && !singleExecution);
  const baseLabel = compareData?.baseline_session?.name || baseSessionId || "基线 A";
  const candLabel = compareData?.candidate_session?.name || candSessionId || "候选 B";
  const baseRev = compareData?.baseline_session?.revision || "版本未知";
  const candRev = compareData?.candidate_session?.revision || "版本未知";
  const statDisplay = statKey === "mean" ? "均值" : statKey.toUpperCase();

  return (
    <div className="flex flex-col gap-5">
      {/* Top Bar: Session A/B Selectors, Swap, Pin Global Baseline, Sub-Tabs, Share & Export */}
      <div className="rounded-[12px] border border-[var(--border)] bg-[var(--surface)] divide-y divide-[var(--border)]">
        <div className="px-5 py-3.5 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3">
            <h2 className="text-base font-bold m-0 text-[var(--text)]">版本对比</h2>
            <Tabs value={activeTab} onValueChange={(v) => onTabChange(v as CompareTabId)}>
              <TabsList aria-label="对比维度切换">
                <TabsTrigger value="perf">性能对比 ({matchedPoints.length})</TabsTrigger>
                <TabsTrigger value="correctness">正确性对比 ({correctnessItems.length})</TabsTrigger>
              </TabsList>
            </Tabs>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Button variant="secondary" size="sm" onClick={handleCopyShareLink}>
              {copiedLink ? (
                <Check className="w-3.5 h-3.5 text-[var(--emerald)]" strokeWidth={2} aria-hidden="true" />
              ) : (
                <Link2 className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
              )}
              <span>{copiedLink ? "已复制链接" : "复制链接"}</span>
            </Button>

            {baseSessionId && candSessionId && (
              <>
                <a
                  href={buildCompareExportUrl({
                    baseId: baseSessionId,
                    candId: candSessionId,
                    format: "html",
                    baselineJobId,
                    candidateJobId,
                    workload: workloadScope,
                    stat: statKey,
                    rules,
                  })}
                  className="inline-flex items-center gap-1.5 min-h-[32px] px-2.5 py-1 text-xs font-semibold rounded-[7px] border border-[var(--control-border)] bg-[var(--control-bg)] text-[var(--text)] hover:border-[var(--control-border-hover)] no-underline"
                >
                  <Download className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                  <span>导出 HTML</span>
                </a>
                <a
                  href={buildCompareExportUrl({
                    baseId: baseSessionId,
                    candId: candSessionId,
                    format: "json",
                    baselineJobId,
                    candidateJobId,
                    workload: workloadScope,
                    stat: statKey,
                    rules,
                  })}
                  className="inline-flex items-center gap-1.5 min-h-[32px] px-2.5 py-1 text-xs font-semibold rounded-[7px] border border-[var(--control-border)] bg-[var(--control-bg)] text-[var(--text)] hover:border-[var(--control-border-hover)] no-underline"
                >
                  <Download className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                  <span>JSON</span>
                </a>
              </>
            )}
          </div>
        </div>

        {/* Selector Row */}
        <div className="p-4 flex flex-col gap-3">
          {(sessions.length > 1 || sessionsHasMore || isSearchingSessions) && (
            <search aria-label="全库搜索可选对比会话" className="flex flex-wrap items-center gap-2">
              <div className="relative min-w-[240px] flex-1 max-w-md">
                <Search
                  className="w-3.5 h-3.5 text-[var(--text-muted)] absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none"
                  strokeWidth={1.75}
                  aria-hidden="true"
                />
                <Input
                  type="search"
                  aria-label="全库搜索会话（支持按版本号、模型、名称或 ID）"
                  placeholder="全库搜索会话名称 / 模型 / 版本号 / ID"
                  value={sessionSearch}
                  onChange={(e) => setSessionSearch(e.target.value)}
                  className="min-h-[32px] pl-8 text-xs"
                />
              </div>
              {isSearchingSessions && (
                <div className="flex flex-wrap items-center gap-2 text-xs text-[var(--text-muted)]">
                  {remoteSearchLoading ? (
                    <span>正在服务端搜索...</span>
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
                    <span>服务端无匹配会话（已保留当前已选基线/候选）</span>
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
                          加载更多匹配
                        </Button>
                      )}
                    </>
                  )}
                </div>
              )}
              {!isSearchingSessions && sessionsHasMore && (
                <span className="text-[11px] text-[var(--text-muted)]">
                  下拉默认展示最近 {sessions.length} 条；输入版本号可直接检索全库
                </span>
              )}
            </search>
          )}

          <div className="flex flex-wrap items-end gap-2.5">
            <div className="flex flex-col gap-1.5 flex-1 min-w-[240px]">
              <Label htmlFor="cmp-base-trigger">基线 A（本次选择，不影响平台默认设置）</Label>
              <Select value={baseSessionId || ""} onValueChange={handleSelectBaseWithRemember}>
                <SelectTrigger id="cmp-base-trigger" className="tabular-mono text-xs">
                  <SelectValue placeholder="选择基线会话" />
                </SelectTrigger>
                <SelectContent>
                  {filteredSessions.map((s) => (
                    <SelectItem key={s.session_id} value={s.session_id} className="tabular-mono text-xs">
                      {formatSessionOption(s)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            <Button
              type="button"
              variant="secondary"
              size="icon"
              aria-label="交换基线 A 与候选 B"
              title="交换 A / B"
              onClick={onSwapSessions}
              disabled={!canSwap}
            >
              <ArrowLeftRight className="w-4 h-4" strokeWidth={1.75} aria-hidden="true" />
            </Button>

            <div className="flex flex-col gap-1.5 flex-1 min-w-[240px]">
              <Label htmlFor="cmp-cand-trigger">候选 B</Label>
              <Select value={candSessionId || ""} onValueChange={handleSelectCandWithRemember}>
                <SelectTrigger id="cmp-cand-trigger" className="tabular-mono text-xs">
                  <SelectValue placeholder="选择候选会话" />
                </SelectTrigger>
                <SelectContent>
                  {filteredSessions.map((s) => (
                    <SelectItem key={s.session_id} value={s.session_id} className="tabular-mono text-xs">
                      {formatSessionOption(s)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            <Button
              type="button"
              variant="secondary"
              size="md"
              loading={pinBusy}
              disabled={!baseSessionId}
              onClick={handlePin}
              title="将当前基线 A 设为全平台默认基线"
            >
              <Pin className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
              <span>设为平台默认基线</span>
            </Button>
          </div>

          {/* F08: Per-side Job A / Job B selectors (always available for same-session or multi-job comparison!) */}
          {(baseSessionJobs.length > 0 || candSessionJobs.length > 0 || baselineJobId || candidateJobId) && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 pt-2 border-t border-[var(--border)]">
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="cmp-base-job-trigger" className="text-xs text-[var(--text-sec)]">
                  基线任务 A（{sameSession ? "同会话对比请指定任务 A" : "可选，默认最新提交"}）
                </Label>
                <Select
                  value={baselineJobId || AUTO_JOB_VALUE}
                  onValueChange={(v) => onSelectJobs(v === AUTO_JOB_VALUE ? null : v, candidateJobId)}
                >
                  <SelectTrigger id="cmp-base-job-trigger" className="tabular-mono text-xs min-h-[34px] py-1">
                    <SelectValue placeholder="最新提交（自动）" />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value={AUTO_JOB_VALUE} className="text-xs">
                      最新提交（自动）
                    </SelectItem>
                    {baselineJobId && !baseSessionJobs.some((j) => j.job_id === baselineJobId) && (
                      <SelectItem value={baselineJobId} className="tabular-mono text-xs">
                        {shortId(baselineJobId, 24)} (当前已选)
                      </SelectItem>
                    )}
                    {baseSessionJobs.map((j) => (
                      <SelectItem key={j.job_id} value={j.job_id} className="tabular-mono text-xs">
                        {formatJobOption(j)}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>

              <div className="flex flex-col gap-1.5">
                <Label htmlFor="cmp-cand-job-trigger" className="text-xs text-[var(--text-sec)]">
                  候选任务 B（{sameSession ? "同会话对比请指定任务 B" : "可选，默认最新提交"}）
                </Label>
                <Select
                  value={candidateJobId || AUTO_JOB_VALUE}
                  onValueChange={(v) => onSelectJobs(baselineJobId, v === AUTO_JOB_VALUE ? null : v)}
                >
                  <SelectTrigger id="cmp-cand-job-trigger" className="tabular-mono text-xs min-h-[34px] py-1">
                    <SelectValue placeholder="最新提交（自动）" />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value={AUTO_JOB_VALUE} className="text-xs">
                      最新提交（自动）
                    </SelectItem>
                    {candidateJobId && !candSessionJobs.some((j) => j.job_id === candidateJobId) && (
                      <SelectItem value={candidateJobId} className="tabular-mono text-xs">
                        {shortId(candidateJobId, 24)} (当前已选)
                      </SelectItem>
                    )}
                    {candSessionJobs.map((j) => (
                      <SelectItem key={j.job_id} value={j.job_id} className="tabular-mono text-xs">
                        {formatJobOption(j)}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            </div>
          )}
          {sameSession && singleExecution && baseSessionJobs.length >= 2 && (
            <div className="text-xs text-[var(--amber)] flex items-center gap-1.5">
              <AlertTriangle className="w-3.5 h-3.5 shrink-0" strokeWidth={1.75} aria-hidden="true" />
              <span>当前基线 A 与候选 B 指向同一会话且未选出两个不同任务；请在上方分别选择基线任务 A 与候选任务 B。</span>
            </div>
          )}
        </div>

        {/* First-row Summary Metadata Bar: Versions, Scope, Stat, Verdict (by verdict!) & Reasons */}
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

          return (
            <div className="px-4 py-2.5 bg-[var(--surface-subtle)]/55 flex flex-col gap-2 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-semibold text-[var(--text)]">
                    {baseLabel} ({baseRev}) vs {candLabel} ({candRev})
                  </span>
                  <Badge
                    tone={compareData.workload_match_mode === "fuzzy_fallback" ? "warning" : "neutral"}
                    className="tabular-mono"
                  >
                    范围: {workloadScope || compareData.workload || "全部负载"}
                    {compareData.workload_match_mode === "fuzzy_fallback" ? " (子串回退匹配)" : ""}
                  </Badge>
                  <Badge tone="neutral" className="tabular-mono">
                    口径: {statDisplay}
                  </Badge>
                  <Badge tone="neutral" className="tabular-mono">
                    匹配 {matchedPoints.length} 点
                  </Badge>
                  {unmatchedPoints.length > 0 && (
                    <Badge tone="warning" className="tabular-mono">
                      未匹配 {unmatchedPoints.length} 点
                    </Badge>
                  )}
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
                    <Badge tone="neutral">未设规则 · 仅观察</Badge>
                  )}
                  {workloadScope && (
                    <Button
                      variant="ghost"
                      size="sm"
                      className="min-h-[24px] py-0 px-2 text-xs"
                      onClick={() => onWorkloadScopeChange(null)}
                    >
                      清除范围限定 ({workloadScope})
                    </Button>
                  )}
                  {(baselineJobId || candidateJobId) && (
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

                <div className="flex flex-wrap items-center gap-3">
                  <button
                    type="button"
                    onClick={() => setShowRulesPanel((p) => !p)}
                    aria-expanded={showRulesPanel}
                    aria-controls="compare-rules-panel"
                    className="inline-flex items-center gap-1 text-xs font-semibold text-[var(--brand)] bg-transparent border-0 cursor-pointer p-0"
                  >
                    <span>
                      判定规则 ({activeRuleEntries.length > 0 ? `${activeRuleEntries.length} 条` : "未设"})
                    </span>
                    {showRulesPanel ? (
                      <ChevronUp className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                    ) : (
                      <ChevronDown className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                    )}
                  </button>

                  {activeRuleEntries.length > 0 && (
                    <Button
                      variant="ghost"
                      size="sm"
                      className="min-h-[24px] py-0 px-2 text-xs text-[var(--text-sec)]"
                      onClick={onClearRules}
                    >
                      清除规则
                    </Button>
                  )}

                  <button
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
                  </button>
                </div>
              </div>

              {/* Active rule chips (visible even while rule editor is collapsed) */}
              {activeRuleEntries.length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-[var(--text-muted)]">当前阈值：</span>
                  {activeRuleEntries.map((r) => (
                    <Badge key={r.key} tone="brand" className="tabular-mono">
                      {r.label} ≤ {formatRuleNumber(r.value)}
                      {r.unit}
                    </Badge>
                  ))}
                </div>
              )}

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

              {/* Scope filter selector (explicit workload scope vs highlighted row load_key) */}
              {(availableWorkloadScopes.length > 1 || workloadScope) && (
                <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                  <span className="text-[var(--text-muted)]">限定比较范围：</span>
                  <button
                    type="button"
                    aria-pressed={!workloadScope}
                    onClick={() => onWorkloadScopeChange(null)}
                    className={cn(
                      "px-2 py-0.5 rounded-[5px] border text-[11px] font-semibold cursor-pointer",
                      !workloadScope
                        ? "border-[var(--brand)] bg-[var(--brand-soft)] text-[var(--brand)]"
                        : "border-[var(--control-border)] bg-[var(--control-bg)] text-[var(--text-sec)]"
                    )}
                  >
                    全部负载
                  </button>
                  {availableWorkloadScopes.map((wl) => {
                    const active = workloadScope === wl;
                    return (
                      <button
                        key={wl}
                        type="button"
                        aria-pressed={active}
                        onClick={() => onWorkloadScopeChange(active ? null : wl)}
                        className={cn(
                          "px-2 py-0.5 rounded-[5px] border text-[11px] font-semibold tabular-mono cursor-pointer",
                          active
                            ? "border-[var(--brand)] bg-[var(--brand-soft)] text-[var(--brand)]"
                            : "border-[var(--control-border)] bg-[var(--control-bg)] text-[var(--text-sec)]"
                        )}
                      >
                        {wl}
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          );
        })()}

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

        {showConfigDiffs && compareData && (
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
      </div>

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
        <div className="rounded-[12px] border border-[var(--border)] bg-[var(--surface)] p-10 text-center text-xs text-[var(--text-muted)]">
          正在计算同负载版本对比结果...
        </div>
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

      {/* TAB 1: PERFORMANCE COMPARISON (Section 3 First-Viewport Layout!) */}
      {compareData && activeTab === "perf" && (
        <>
          {matchedPoints.length === 0 ? (
            <div className="rounded-[12px] border border-dashed border-[var(--control-border)] bg-[var(--surface)] px-6 py-10 text-center">
              <h3 className="text-[15px] font-bold text-[var(--text)] m-0">
                {compareData.status === "incomparable"
                  ? "两侧会话暂无同负载可比性能点"
                  : "暂无性能压测对比记录"}
              </h3>
              <p className="text-xs text-[var(--text-muted)] max-w-lg mx-auto mt-1.5">
                {compareData.incomparable_reason ||
                  "相同并发但不同输入/输出长度、或相同 QPS 但不同并发上限的数据不会被混合比较。"}
              </p>
            </div>
          ) : (
            activePoint && (
              <div className="rounded-[12px] border border-[var(--border)] bg-[var(--surface)] overflow-hidden">
                {/* First-Viewport Workload + Stat Header */}
                <div className="px-5 py-3.5 border-b border-[var(--border)] flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap items-center gap-2.5 min-w-0">
                    <div className="min-w-[220px]">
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
                                {pt.load_key} ({pt.rounds}轮)
                              </SelectItem>
                            );
                          })}
                        </SelectContent>
                      </Select>
                    </div>
                    <span className="text-xs text-[var(--text-muted)]">
                      {activePoint.baseline_rounds === activePoint.candidate_rounds
                        ? `${activePoint.rounds} 轮的中位数`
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
                    <Tabs value={statKey} onValueChange={(v) => onStatKeyChange(v as any)}>
                      <TabsList aria-label="延迟分位数口径">
                        <TabsTrigger value="p95">P95</TabsTrigger>
                        <TabsTrigger value="p50">P50</TabsTrigger>
                        <TabsTrigger value="p99">P99</TabsTrigger>
                        <TabsTrigger value="mean">均值</TabsTrigger>
                      </TabsList>
                    </Tabs>
                  </div>
                </div>

                {/* Quick Load-Point Pills when multiple matched points exist */}
                {matchedPoints.length > 1 && (
                  <div className="px-5 py-2.5 border-b border-[var(--border)] bg-[var(--surface-subtle)]/40 flex flex-wrap gap-1.5">
                    {matchedPoints.map((pt) => {
                      const rk = getRowId(pt);
                      const active = rk === getRowId(activePoint);
                      return (
                        <button
                          key={rk}
                          type="button"
                          aria-pressed={active}
                          onClick={() => onHighlightedLoadKeyChange(rk)}
                          className={cn(
                            "px-2.5 py-1 rounded-[6px] border text-xs font-semibold tabular-mono cursor-pointer transition-colors",
                            active
                              ? "border-[var(--brand)] bg-[var(--brand-soft)] text-[var(--brand)]"
                              : "border-[var(--control-border)] bg-[var(--control-bg)] text-[var(--text-sec)]"
                          )}
                        >
                          {pt.load_key}
                        </button>
                      );
                    })}
                  </div>
                )}

                {/* Section 3 Same-Workload Comparison Table */}
                <div tabIndex={0} role="region" aria-label="同负载性能指标对比表" className="overflow-x-auto">
                  <table className="w-full border-collapse text-[13px] tabular-nums whitespace-nowrap">
                    <thead>
                      <tr className="bg-[var(--surface-subtle)] text-[var(--text-muted)] text-[11px] uppercase tracking-wider border-b border-[var(--border)]">
                        <th scope="col" className="py-2.5 pl-5 pr-3 text-left font-semibold">指标</th>
                        <th scope="col" className="py-2.5 px-3 text-right font-semibold">基线 A</th>
                        <th scope="col" className="py-2.5 px-3 text-right font-semibold">候选 B</th>
                        <th scope="col" className="py-2.5 px-3 text-right font-semibold">变化</th>
                        <th scope="col" className="py-2.5 pl-3 pr-5 text-left font-semibold">说明</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--border)]">
                      {[
                        {
                          label: "输出吞吐 ↑",
                          bVal:
                            activePoint.output_throughput_tps.baseline != null
                              ? `${fmtNum(activePoint.output_throughput_tps.baseline, 1)} tok/s`
                              : "—",
                          cVal:
                            activePoint.output_throughput_tps.candidate != null
                              ? `${fmtNum(activePoint.output_throughput_tps.candidate, 1)} tok/s`
                              : "—",
                          delta: renderDeltaCell(activePoint.output_throughput_tps, {
                            higherIsBetter: true,
                            singleExecution,
                          }),
                        },
                        {
                          label: `首字延迟 TTFT ${statDisplay} ↓`,
                          bVal:
                            activePoint.ttft_ms?.[statKey]?.baseline != null
                              ? `${fmtNum(activePoint.ttft_ms[statKey].baseline, 2)} ms`
                              : "—",
                          cVal:
                            activePoint.ttft_ms?.[statKey]?.candidate != null
                              ? `${fmtNum(activePoint.ttft_ms[statKey].candidate, 2)} ms`
                              : "—",
                          delta: renderDeltaCell(activePoint.ttft_ms?.[statKey], {
                            higherIsBetter: false,
                            singleExecution,
                          }),
                        },
                        {
                          label: `每个输出 token 耗时 TPOT ${statDisplay} ↓`,
                          bVal:
                            activePoint.tpot_ms?.[statKey]?.baseline != null
                              ? `${fmtNum(activePoint.tpot_ms[statKey].baseline, 2)} ms`
                              : "—",
                          cVal:
                            activePoint.tpot_ms?.[statKey]?.candidate != null
                              ? `${fmtNum(activePoint.tpot_ms[statKey].candidate, 2)} ms`
                              : "—",
                          delta: renderDeltaCell(activePoint.tpot_ms?.[statKey], {
                            higherIsBetter: false,
                            singleExecution,
                          }),
                        },
                        {
                          label: `端到端延迟 E2E ${statDisplay} ↓`,
                          bVal:
                            activePoint.latency_ms?.[statKey]?.baseline != null
                              ? `${fmtNum(activePoint.latency_ms[statKey].baseline, 2)} ms`
                              : "—",
                          cVal:
                            activePoint.latency_ms?.[statKey]?.candidate != null
                              ? `${fmtNum(activePoint.latency_ms[statKey].candidate, 2)} ms`
                              : "—",
                          delta: renderDeltaCell(activePoint.latency_ms?.[statKey], {
                            higherIsBetter: false,
                            singleExecution,
                          }),
                        },
                        {
                          label: "请求失败率 ↓",
                          bVal: fmtPct(activePoint.failure_rate?.baseline),
                          cVal: fmtPct(activePoint.failure_rate?.candidate),
                          delta: renderDeltaCell(activePoint.failure_rate, {
                            isPp: true,
                            higherIsBetter: false,
                            singleExecution,
                          }),
                        },
                        {
                          label: "Goodput ↑",
                          bVal: activePoint.goodput_rps?.configured
                            ? `${fmtNum(activePoint.goodput_rps.baseline, 2)} req/s`
                            : "—",
                          cVal: activePoint.goodput_rps?.configured
                            ? `${fmtNum(activePoint.goodput_rps.candidate, 2)} req/s`
                            : "—",
                          delta: activePoint.goodput_rps?.configured
                            ? renderDeltaCell(activePoint.goodput_rps, {
                                higherIsBetter: true,
                                singleExecution,
                              })
                            : {
                                changeTxt: "—",
                                noteTxt: activePoint.goodput_rps?.reason || "未设 SLO",
                                tone: "neutral" as const,
                              },
                        },
                      ].map((row) => (
                        <tr key={row.label} className="hover:bg-[var(--surface-subtle)]">
                          <td className="py-3 pl-5 pr-3 font-semibold text-[var(--text)]">{row.label}</td>
                          <td className="py-3 px-3 text-right tabular-mono text-[var(--text-sec)]">{row.bVal}</td>
                          <td className="py-3 px-3 text-right tabular-mono font-bold text-[var(--text)]">{row.cVal}</td>
                          <td className="py-3 px-3 text-right tabular-mono font-semibold">
                            <span
                              className={cn(
                                "inline-flex items-center justify-end gap-0.5",
                                row.delta.tone === "success"
                                  ? "text-[var(--emerald)]"
                                  : row.delta.tone === "danger"
                                  ? "text-[var(--crimson)]"
                                  : "text-[var(--text-muted)]"
                              )}
                            >
                              {row.delta.up && <ArrowUpRight className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />}
                              {row.delta.down && <ArrowDownRight className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />}
                              <span>{row.delta.changeTxt}</span>
                            </span>
                          </td>
                          <td className="py-3 pl-3 pr-5">
                            <Badge tone={row.delta.tone}>{row.delta.noteTxt}</Badge>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                {/* Footer: Aggregation Note + Expandable Per-Round & Telemetry Detail */}
                <div className="px-5 py-2.5 border-t border-[var(--border)] bg-[var(--surface-subtle)]/40 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--text-muted)]">
                  <span>{compareData.stats_note || "各轮分位数的中位数"}</span>
                  <button
                    type="button"
                    onClick={() => setShowRoundsDetail((p) => !p)}
                    aria-expanded={showRoundsDetail}
                    className="inline-flex items-center gap-1 font-semibold text-[var(--brand)] bg-transparent border-0 cursor-pointer p-0"
                  >
                    <span>展开每轮明细与关联遥测 ({activePoint.baseline_run_ids.length + activePoint.candidate_run_ids.length} 条记录)</span>
                    {showRoundsDetail ? (
                      <ChevronUp className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                    ) : (
                      <ChevronDown className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                    )}
                  </button>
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
                          ...activePoint.round_details.baseline.map((r) => ({ side: "基线 A", ...r })),
                          ...activePoint.round_details.candidate.map((r) => ({ side: "候选 B", ...r })),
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
              </div>
            )
          )}

          {/* Section 3 Correctness Summary Strip (click numbers -> jumps to filtered Correctness cases!) */}
          {primaryDatasetCorr && (
            <div className="rounded-[12px] border border-[var(--border)] bg-[var(--surface)] px-5 py-3.5 flex flex-wrap items-center justify-between gap-3 text-[13px]">
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
                <strong className="text-[var(--text)]">
                  独立正确性评测 · {primaryDatasetCorr.suite_name}
                  {primaryDatasetCorr.paired_count
                    ? `（同一组 ${primaryDatasetCorr.paired_count} 题）`
                    : ""}
                </strong>
                <span className="tabular-mono">
                  准确率 {fmtPct(primaryDatasetCorr.baseline_accuracy)} →{" "}
                  <b>{fmtPct(primaryDatasetCorr.candidate_accuracy)}</b>
                  {primaryDatasetCorr.accuracy_delta_pp != null && (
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
                ) : primaryDatasetCorr.candidate_eval_id && (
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
            </div>
          )}

          {/* Peak & Minimum Summary (explicitly bound to their exact load points — S04!) */}
          {(compareData.peaks?.baseline?.peak_output_throughput ||
            compareData.peaks?.candidate?.peak_output_throughput) && (
            <div className="rounded-[12px] border border-[var(--border)] bg-[var(--surface)] grid grid-cols-1 md:grid-cols-2 divide-y md:divide-y-0 md:divide-x divide-[var(--border)]">
              <div className="p-4">
                <div className="text-xs font-semibold text-[var(--text-muted)]">
                  各侧峰值输出吞吐（注明对应负载）
                </div>
                <div className="mt-1.5 flex flex-col gap-1 text-xs tabular-mono">
                  <div>
                    <Badge tone="neutral" className="mr-1.5">基线 A</Badge>
                    <b>
                      {compareData.peaks?.baseline?.peak_output_throughput
                        ? `${fmtNum(compareData.peaks.baseline.peak_output_throughput.value, 1)} tok/s`
                        : "—"}
                    </b>
                    {compareData.peaks?.baseline?.peak_output_throughput && (
                      <span className="text-[var(--text-muted)] ml-1.5">
                        @ {compareData.peaks.baseline.peak_output_throughput.load_key}
                      </span>
                    )}
                  </div>
                  <div>
                    <Badge tone="brand" className="mr-1.5">候选 B</Badge>
                    <b>
                      {compareData.peaks?.candidate?.peak_output_throughput
                        ? `${fmtNum(compareData.peaks.candidate.peak_output_throughput.value, 1)} tok/s`
                        : "—"}
                    </b>
                    {compareData.peaks?.candidate?.peak_output_throughput && (
                      <span className="text-[var(--text-muted)] ml-1.5">
                        @ {compareData.peaks.candidate.peak_output_throughput.load_key}
                      </span>
                    )}
                  </div>
                </div>
              </div>

              <div className="p-4">
                <div className="text-xs font-semibold text-[var(--text-muted)]">
                  各侧最低 TPOT ({statDisplay}，注明对应负载)
                </div>
                <div className="mt-1.5 flex flex-col gap-1 text-xs tabular-mono">
                  <div>
                    <Badge tone="neutral" className="mr-1.5">基线 A</Badge>
                    <b>
                      {compareData.peaks?.baseline?.min_tpot
                        ? `${fmtNum(compareData.peaks.baseline.min_tpot.value, 2)} ms`
                        : "—"}
                    </b>
                    {compareData.peaks?.baseline?.min_tpot && (
                      <span className="text-[var(--text-muted)] ml-1.5">
                        @ {compareData.peaks.baseline.min_tpot.load_key}
                      </span>
                    )}
                  </div>
                  <div>
                    <Badge tone="brand" className="mr-1.5">候选 B</Badge>
                    <b>
                      {compareData.peaks?.candidate?.min_tpot
                        ? `${fmtNum(compareData.peaks.candidate.min_tpot.value, 2)} ms`
                        : "—"}
                    </b>
                    {compareData.peaks?.candidate?.min_tpot && (
                      <span className="text-[var(--text-muted)] ml-1.5">
                        @ {compareData.peaks.candidate.min_tpot.load_key}
                      </span>
                    )}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Unmatched Points Explanation Table */}
          {unmatchedPoints.length > 0 && (
            <div className="rounded-[12px] border border-[var(--border)] bg-[var(--surface)] overflow-hidden">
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
            </div>
          )}

          {/* Collapsible Advanced Diagnostics Charts (S04 + S11) */}
          <div className="rounded-[12px] border border-[var(--border)] bg-[var(--surface)] overflow-hidden">
            <button
              type="button"
              onClick={() => setShowDiagnostics((p) => !p)}
              aria-expanded={showDiagnostics}
              className="w-full px-5 py-3.5 bg-transparent border-0 flex items-center justify-between gap-2 cursor-pointer text-left hover:bg-[var(--surface-subtle)]/50 transition-colors"
            >
              <div>
                <div className="text-sm font-bold text-[var(--text)]">
                  进阶诊断图表（负载曲线、非支配 Pareto 前沿与窗口 KV 峰值）
                </div>
                <div className="text-xs text-[var(--text-muted)] mt-0.5">
                  按并发与 QPS 分开绘制，仅对数学非支配点标注 Pareto 前沿
                </div>
              </div>
              {showDiagnostics ? (
                <ChevronUp className="w-4 h-4 text-[var(--text-muted)]" strokeWidth={1.75} aria-hidden="true" />
              ) : (
                <ChevronDown className="w-4 h-4 text-[var(--text-muted)]" strokeWidth={1.75} aria-hidden="true" />
              )}
            </button>

            {showDiagnostics && (
              <div className="border-t border-[var(--border)] divide-y divide-[var(--border)]">
                {/* Metric Sweep Charts (Concurrency vs QPS separated!) */}
                <div className="p-4 flex flex-col gap-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h4 className="text-xs font-bold m-0 text-[var(--text-sec)]">
                      负载扫描曲线（当前工作负载：{activePoint?.workload || "全部"}）
                    </h4>
                    <div className="w-52">
                      <Select value={diagMetric} onValueChange={(v) => setDiagMetric(v as any)}>
                        <SelectTrigger aria-label="选择诊断图表指标" className="min-h-[30px] text-xs py-1">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="output_tps">输出吞吐 (tok/s)</SelectItem>
                          <SelectItem value="ttft_ms">TTFT ({statDisplay}, ms)</SelectItem>
                          <SelectItem value="tpot_ms">TPOT ({statDisplay}, ms)</SelectItem>
                          <SelectItem value="latency_ms">E2E 延迟 ({statDisplay}, ms)</SelectItem>
                        </SelectContent>
                      </Select>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                    <div className="min-w-0">
                      <div className="text-xs text-[var(--text-muted)] mb-2">闭环并发扫描 (Concurrency)</div>
                      <div className="h-[220px] w-full">
                        {concSweepData.length > 0 ? (
                          <ResponsiveContainer width="100%" height="100%">
                            <LineChart
                              data={concSweepData}
                              onClick={(state: any) => {
                                const rk = state?.activePayload?.[0]?.payload?.rowId || state?.activePayload?.[0]?.payload?.loadKey;
                                if (rk) onHighlightedLoadKeyChange(rk);
                              }}
                              margin={{ top: 8, right: 16, left: 0, bottom: 4 }}
                            >
                              <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                              <XAxis dataKey="x" tick={{ fontSize: 11, fill: "var(--text-muted)" }} />
                              <YAxis tick={{ fontSize: 11, fill: "var(--text-muted)" }} width={52} />
                              <Tooltip
                                contentStyle={{
                                  backgroundColor: "#0f172a",
                                  borderColor: "#334155",
                                  borderRadius: "8px",
                                  color: "#f8fafc",
                                  fontSize: "12px",
                                }}
                              />
                              <Legend wrapperStyle={{ fontSize: "12px" }} />
                              {!singleExecution && (
                                <Line
                                  type="monotone"
                                  dataKey="base"
                                  name="基线 A"
                                  stroke="var(--text-muted)"
                                  strokeWidth={2}
                                  strokeDasharray="5 4"
                                  isAnimationActive={false}
                                />
                              )}
                              <Line
                                type="monotone"
                                dataKey="cand"
                                name="候选 B"
                                stroke="var(--brand)"
                                strokeWidth={2.4}
                                isAnimationActive={false}
                              />
                            </LineChart>
                          </ResponsiveContainer>
                        ) : (
                          <div className="h-full flex items-center justify-center text-xs text-[var(--text-muted)]">
                            当前工作负载无闭环并发扫描点
                          </div>
                        )}
                      </div>
                    </div>

                    <div className="min-w-0">
                      <div className="text-xs text-[var(--text-muted)] mb-2">开环速率扫描 (QPS, req/s)</div>
                      <div className="h-[220px] w-full">
                        {qpsSweepData.length > 0 ? (
                          <ResponsiveContainer width="100%" height="100%">
                            <LineChart
                              data={qpsSweepData}
                              onClick={(state: any) => {
                                const rk = state?.activePayload?.[0]?.payload?.rowId || state?.activePayload?.[0]?.payload?.loadKey;
                                if (rk) onHighlightedLoadKeyChange(rk);
                              }}
                              margin={{ top: 8, right: 16, left: 0, bottom: 4 }}
                            >
                              <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                              <XAxis dataKey="x" tick={{ fontSize: 11, fill: "var(--text-muted)" }} />
                              <YAxis tick={{ fontSize: 11, fill: "var(--text-muted)" }} width={52} />
                              <Tooltip
                                contentStyle={{
                                  backgroundColor: "#0f172a",
                                  borderColor: "#334155",
                                  borderRadius: "8px",
                                  color: "#f8fafc",
                                  fontSize: "12px",
                                }}
                              />
                              <Legend wrapperStyle={{ fontSize: "12px" }} />
                              {!singleExecution && (
                                <Line
                                  type="monotone"
                                  dataKey="base"
                                  name="基线 A"
                                  stroke="var(--text-muted)"
                                  strokeWidth={2}
                                  strokeDasharray="5 4"
                                  isAnimationActive={false}
                                />
                              )}
                              <Line
                                type="monotone"
                                dataKey="cand"
                                name="候选 B"
                                stroke="var(--emerald)"
                                strokeWidth={2.4}
                                isAnimationActive={false}
                              />
                            </LineChart>
                          </ResponsiveContainer>
                        ) : (
                          <div className="h-full flex items-center justify-center text-xs text-[var(--text-muted)]">
                            当前工作负载无开环 QPS 扫描点
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                </div>

                {/* True Non-Dominated Pareto Frontier + Windowed KV Peak */}
                <div className="grid grid-cols-1 lg:grid-cols-2 divide-y lg:divide-y-0 lg:divide-x divide-[var(--border)]">
                  <div className="p-4 min-w-0">
                    <div className="flex items-center justify-between mb-2">
                      <h4 className="text-xs font-bold m-0 text-[var(--text-sec)]">
                        吞吐 vs 单用户速度（Pareto 前沿仅标注非支配点）
                      </h4>
                      <span className="text-[11px] text-[var(--text-muted)] tabular-mono">
                        tok/s vs 1000/TPOT({statDisplay})
                      </span>
                    </div>
                    <div className="h-[220px] w-full">
                      {paretoSeries.candFrontier.length > 0 || paretoSeries.baseFrontier.length > 0 ? (
                        <ResponsiveContainer width="100%" height="100%">
                          <ScatterChart margin={{ top: 8, right: 20, left: 0, bottom: 4 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                            <XAxis
                              type="number"
                              dataKey="single_user_tps"
                              name="单用户速度"
                              unit=" tok/s"
                              tick={{ fontSize: 11, fill: "var(--text-muted)" }}
                            />
                            <YAxis
                              type="number"
                              dataKey="output_throughput_tps"
                              name="总输出吞吐"
                              tick={{ fontSize: 11, fill: "var(--text-muted)" }}
                              width={52}
                            />
                            <ZAxis range={[45, 45]} />
                            <Tooltip
                              cursor={{ strokeDasharray: "3 3" }}
                              contentStyle={{
                                backgroundColor: "#0f172a",
                                borderColor: "#334155",
                                borderRadius: "8px",
                                color: "#f8fafc",
                                fontSize: "12px",
                              }}
                            />
                            <Legend wrapperStyle={{ fontSize: "11.5px" }} />
                            {!singleExecution && paretoSeries.baseFrontier.length > 0 && (
                              <Scatter
                                name="基线 Pareto 前沿"
                                data={paretoSeries.baseFrontier}
                                fill="var(--amber)"
                                line={{ stroke: "var(--amber)", strokeDasharray: "5 4", strokeWidth: 2 }}
                                isAnimationActive={false}
                              />
                            )}
                            {paretoSeries.candFrontier.length > 0 && (
                              <Scatter
                                name="候选 Pareto 前沿"
                                data={paretoSeries.candFrontier}
                                fill="var(--brand)"
                                line={{ stroke: "var(--brand)", strokeWidth: 2.2 }}
                                isAnimationActive={false}
                              />
                            )}
                            {paretoSeries.candDominated.length > 0 && (
                              <Scatter
                                name="候选被支配点"
                                data={paretoSeries.candDominated}
                                fill="var(--text-muted)"
                                isAnimationActive={false}
                              />
                            )}
                          </ScatterChart>
                        </ResponsiveContainer>
                      ) : (
                        <div className="h-full flex items-center justify-center text-xs text-[var(--text-muted)]">
                          暂无可计算 Pareto 前沿的吞吐与 TPOT 数据
                        </div>
                      )}
                    </div>
                  </div>

                  <div className="p-4 min-w-0">
                    <div className="flex items-center justify-between mb-2">
                      <h4 className="text-xs font-bold m-0 text-[var(--text-sec)]">
                        测试时间窗服务端 KV Cache 峰值 (%)
                      </h4>
                      <Badge tone="neutral" className="tabular-mono">
                        Windowed /metrics
                      </Badge>
                    </div>
                    <div className="h-[220px] w-full">
                      {kvSweepData.length > 0 ? (
                        <ResponsiveContainer width="100%" height="100%">
                          <LineChart data={kvSweepData} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                            <XAxis dataKey="x" tick={{ fontSize: 11, fill: "var(--text-muted)" }} />
                            <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: "var(--text-muted)" }} width={42} />
                            <Tooltip
                              contentStyle={{
                                backgroundColor: "#0f172a",
                                borderColor: "#334155",
                                borderRadius: "8px",
                                color: "#f8fafc",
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
                              name="候选 KV 峰值 %"
                              stroke="var(--brand)"
                              strokeWidth={2.4}
                              isAnimationActive={false}
                            />
                          </LineChart>
                        </ResponsiveContainer>
                      ) : (
                        <div className="h-full flex items-center justify-center text-xs text-[var(--text-muted)]">
                          本次测试未采集到服务端遥测数据（性能对比结果仍完整有效）
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        </>
      )}

      {/* TAB 2: CORRECTNESS COMPARISON (S05) */}
      {compareData && activeTab === "correctness" && (
        <CorrectnessTab
          compareData={compareData}
          platformInfo={platformInfo}
          initialInspect={localEvalInspect || initialEvalInspect}
          onSyncUrlEval={onSyncUrlEval}
          onJumpToLaunch={onJumpToLaunch}
        />
      )}

      {/* A08 SLOW-REQUEST DRILLDOWN SHEET */}
      <Sheet open={drillOpen} onOpenChange={setDrillOpen}>
        <SheetContent side="right" className="max-w-3xl">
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
