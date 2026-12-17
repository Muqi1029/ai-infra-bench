import * as React from "react";
import {
  Activity,
  Check,
  Copy,
  ExternalLink,
  Gauge,
  GitCompareArrows,
  History,
  Menu,
  Moon,
  Play,
  RefreshCw,
  StopCircle,
  Sun,
  Terminal,
  Zap,
} from "lucide-react";
import type {
  JobRecord,
  LiveTarget,
  PlatformInfo,
  ServiceSession,
} from "./types";
import {
  cancelJobById,
  deleteJobById,
  deleteSessionById,
  deregisterTarget,
  fetchJobDetail,
  fetchJobs,
  fetchLiveTargets,
  fetchPlatformInfo,
  fetchSessionDetail,
  fetchSessions,
  patchJob,
  patchSession,
  registerTarget,
  type JobQueryFilters,
  type SessionQueryFilters,
} from "./lib/api";
import {
  createDefaultLaunchForm,
  hydrateFormFromJob,
  MANUAL_TARGET_VALUE,
  type LaunchFormState,
  type LaunchTargetPreset,
} from "./lib/launchForm";
import {
  parseStudioUrl,
  type CompareTabId,
  type HistoryTabId,
  type ViewId,
} from "./lib/urlState";
import {
  canonicalQueryKey,
  PagedListController,
  type PagedLoadMode,
} from "./lib/pagedQuery";
import { useCompareState } from "./lib/useCompareState";
import { cn, fmtNum } from "./lib/utils";
import { Button } from "./components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "./components/ui/select";
import {
  Badge,
  ConfirmDialog,
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "./components/ui/sheet";
import { MonitorView } from "./views/MonitorView";
import { LaunchView } from "./views/LaunchView";
import { HistoryView } from "./views/HistoryView";
import { CompareView } from "./views/CompareView";

export function App() {
  const initialUrl = React.useMemo(() => parseStudioUrl(), []);

  const [view, setView] = React.useState<ViewId>(initialUrl.view);
  const [compareTab, setCompareTab] = React.useState<CompareTabId>(initialUrl.compareTab);
  const [historyTab, setHistoryTab] = React.useState<HistoryTabId>(initialUrl.historyTab);
  const [mobileNavOpen, setMobileNavOpen] = React.useState(false);

  // Platform & SSE state
  const [info, setInfo] = React.useState<PlatformInfo>({});
  const [sseState, setSseState] = React.useState<"connected" | "reconnecting" | "disconnected">(
    "connected"
  );

  // Targets state
  const [targets, setTargets] = React.useState<LiveTarget[]>([]);
  const [targetsLoading, setTargetsLoading] = React.useState(true);
  const [targetsError, setTargetsError] = React.useState<string | null>(null);
  const [focusedTarget, setFocusedTarget] = React.useState<string | null>(null);

  // Sessions state (server-side filtered & cursor-paginated, R11)
  const [sessions, setSessions] = React.useState<ServiceSession[]>([]);
  const [sessionFilters, setSessionFiltersState] = React.useState<SessionQueryFilters>({});
  const sessionFiltersRef = React.useRef<SessionQueryFilters>({});
  const [sessionsCursor, setSessionsCursor] = React.useState<string | null>(null);
  const [sessionsHasMore, setSessionsHasMore] = React.useState(false);
  const [sessionsLoading, setSessionsLoading] = React.useState(true);
  const [sessionsError, setSessionsError] = React.useState<string | null>(null);
  const [pinnedSessionsById, setPinnedSessionsById] = React.useState<
    Record<string, ServiceSession>
  >({});

  // Jobs state (server-side filtered & cursor-paginated; logs loaded on demand in console drawer!)
  const [jobs, setJobs] = React.useState<JobRecord[]>([]);
  const [jobFilters, setJobFiltersState] = React.useState<JobQueryFilters>({});
  const jobFiltersRef = React.useRef<JobQueryFilters>({});
  const [jobsCursor, setJobsCursor] = React.useState<string | null>(null);
  const [jobsHasMore, setJobsHasMore] = React.useState(false);
  const [jobsLoading, setJobsLoading] = React.useState(true);
  const [jobsError, setJobsError] = React.useState<string | null>(null);

  // Eval deep-link state
  const [urlEvalId, setUrlEvalId] = React.useState<string | null>(initialUrl.evalId);
  const [urlEvalChange, setUrlEvalChange] = React.useState<string | null>(initialUrl.change);
  const [initialEvalInspect, setInitialEvalInspect] = React.useState<{
    evalId: string;
    baseEvalId?: string | null;
    change?: string;
    key: number;
  } | null>(
    initialUrl.evalId
      ? { evalId: initialUrl.evalId, change: initialUrl.change || "all", key: 1 }
      : null
  );

  // Launch form state (shared so HistoryView "复用配置" hydrates cleanly)
  const [launchPreset, setLaunchPreset] = React.useState<LaunchTargetPreset>({
    onlineTarget: MANUAL_TARGET_VALUE,
    baseUrl: "",
    sessionName: "",
    model: "",
    revision: "",
  });
  const [launchForm, setLaunchForm] = React.useState<LaunchFormState>(() =>
    createDefaultLaunchForm()
  );
  const [reusedFromJob, setReusedFromJob] = React.useState<JobRecord | null>(null);

  // Drawers & Dialogs
  const [cliSheetOpen, setCliSheetOpen] = React.useState(false);
  const [copiedCmd, setCopiedCmd] = React.useState(false);
  const [copiedLogs, setCopiedLogs] = React.useState(false);
  const [jobConsoleOpen, setJobConsoleOpen] = React.useState(Boolean(initialUrl.job));
  const [selectedJobId, setSelectedJobId] = React.useState<string | null>(initialUrl.job);
  const [inspectedJobDetail, setInspectedJobDetail] = React.useState<JobRecord | null>(null);
  const [inspectedJobError, setInspectedJobError] = React.useState<string | null>(null);
  const logPreRef = React.useRef<HTMLPreElement>(null);

  const [confirmState, setConfirmState] = React.useState<{
    open: boolean;
    title: string;
    description: string;
    confirmLabel: string;
    action: () => Promise<void>;
  }>({
    open: false,
    title: "",
    description: "",
    confirmLabel: "确认",
    action: async () => {},
  });

  // Theme synced with <meta name="color-scheme">
  const [renderedDark, setRenderedDark] = React.useState<boolean>(() => {
    const metaVal = document.querySelector('meta[name="color-scheme"]')?.getAttribute("content");
    if (metaVal === "dark") return true;
    if (metaVal === "light") return false;
    return window.matchMedia("(prefers-color-scheme: dark)").matches;
  });

  React.useEffect(() => {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const syncTheme = () => {
      const metaVal = document.querySelector('meta[name="color-scheme"]')?.getAttribute("content");
      if (metaVal === "dark") setRenderedDark(true);
      else if (metaVal === "light") setRenderedDark(false);
      else setRenderedDark(mq.matches);
    };
    mq.addEventListener("change", syncTheme);
    const onStorage = (e: StorageEvent) => {
      if (e.key === "color-scheme") {
        const meta = document.querySelector('meta[name="color-scheme"]');
        if (meta) {
          meta.setAttribute(
            "content",
            e.newValue === "light" || e.newValue === "dark" ? e.newValue : "light dark"
          );
        }
        syncTheme();
      }
    };
    window.addEventListener("storage", onStorage);
    return () => {
      mq.removeEventListener("change", syncTheme);
      window.removeEventListener("storage", onStorage);
    };
  }, []);

  const toggleTheme = () => {
    const sysDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    const sysScheme = sysDark ? "dark" : "light";
    const target = renderedDark ? "light" : "dark";
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (target === sysScheme) {
      try {
        localStorage.removeItem("color-scheme");
      } catch (_) {}
      meta?.setAttribute("content", "light dark");
    } else {
      try {
        localStorage.setItem("color-scheme", target);
      } catch (_) {}
      meta?.setAttribute("content", target);
    }
    setRenderedDark(target === "dark");
  };

  const handlePopNavigation = React.useCallback((parsed: ReturnType<typeof parseStudioUrl>) => {
    setView(parsed.view);
    setCompareTab(parsed.compareTab);
    setHistoryTab(parsed.historyTab);
    if (parsed.job) {
      setSelectedJobId(parsed.job);
      setJobConsoleOpen(true);
    }
    if (parsed.evalId) {
      setInitialEvalInspect({
        evalId: parsed.evalId,
        change: parsed.change || "all",
        key: Date.now(),
      });
    }
  }, []);

  // Centralized Compare state, `/api/compare` fetching, and URL bar sync (R07 + R12)
  const {
    baseSessionId,
    setBaseSessionId,
    candSessionId,
    setCandSessionId,
    baselineJobId,
    setBaselineJobId,
    candidateJobId,
    setCandidateJobId,
    workloadScope,
    setWorkloadScope,
    highlightedLoadKey,
    setHighlightedLoadKey,
    compareStat,
    setCompareStat,
    compareRules,
    setCompareRules,
    clearCompareRules,
    compareData,
    compareLoading,
    compareError,
    missingRecordNotice,
    setMissingRecordNotice,
    refreshCompare,
    selectBase,
    selectCand,
    selectBaseWithJob,
    selectCandWithJob,
    swapSessions,
    selectJobs,
  } = useCompareState({
    initialUrl,
    sessions,
    view,
    compareTab,
    historyTab,
    jobConsoleOpen,
    selectedJobId,
    urlEvalId,
    urlEvalChange,
    onPopNavigation: handlePopNavigation,
  });

  const grafanaBaseUrl = React.useMemo(() => {
    if (!info.grafana_enabled || !info.grafana_port) return null;
    return `${window.location.protocol}//${window.location.hostname}:${info.grafana_port}`;
  }, [info]);

  const promBaseUrl = React.useMemo(() => {
    if (!info.prometheus_enabled || !info.prometheus_port) return null;
    return `${window.location.protocol}//${window.location.hostname}:${info.prometheus_port}`;
  }, [info]);

  const autoRegCommand = `aib monitor --server ${window.location.origin} --labels cluster=gpu -- python3 -m sglang.launch_server --model-path /path/to/model --port 30000 --enable-metrics`;

  // Data loaders with explicit error tracking
  const loadPlatformInfo = React.useCallback(async () => {
    const res = await fetchPlatformInfo();
    setInfo(res);
  }, []);

  const loadLiveTargets = React.useCallback(async () => {
    setTargetsLoading(true);
    try {
      const res = await fetchLiveTargets();
      const list = res.targets || [];
      setTargets(list);
      setTargetsError(null);
      setFocusedTarget((prev) =>
        prev && list.some((t) => t.label === prev) ? prev : list[0]?.label || null
      );
      setLaunchPreset((prev) => {
        if (prev.baseUrl || prev.onlineTarget !== MANUAL_TARGET_VALUE || !list.length) return prev;
        const first = list[0];
        return {
          onlineTarget: first.label,
          baseUrl: first.base_url.startsWith("push://") ? "" : first.base_url,
          sessionName: first.session_name || "",
          model: first.model || first.labels?.model || first.server_info?.model || "",
          revision: first.revision || first.labels?.revision || "",
        };
      });
    } catch (err: any) {
      setTargetsError(err?.message || "无法连接 Studio 服务");
    } finally {
      setTargetsLoading(false);
    }
  }, []);

  const sessionsCtrlRef = React.useRef<PagedListController<ServiceSession, SessionQueryFilters> | null>(
    null
  );
  if (!sessionsCtrlRef.current) {
    sessionsCtrlRef.current = new PagedListController<ServiceSession, SessionQueryFilters>({
      getId: (s) => s.session_id,
      onStateChange: (st) => {
        setSessions(st.items);
        setSessionsCursor(st.cursor);
        setSessionsHasMore(st.hasMore);
        setSessionsLoading(st.loading);
        setSessionsError(st.error);
      },
      onItemsReceived: (list) => {
        setPinnedSessionsById((prev) => {
          let changed = false;
          const next = { ...prev };
          for (const s of list) {
            if (next[s.session_id]) {
              next[s.session_id] = s;
              changed = true;
            }
          }
          return changed ? next : prev;
        });
      },
    });
  }

  const rememberSession = React.useCallback((s: ServiceSession | null | undefined) => {
    if (!s || !s.session_id) return;
    setPinnedSessionsById((prev) => ({ ...prev, [s.session_id]: s }));
  }, []);

  const loadSessions = React.useCallback(
    (
      mode: PagedLoadMode = "replace",
      cursor?: string | null,
      filtersOverride?: SessionQueryFilters
    ) => {
      const effFilters = filtersOverride ?? sessionFiltersRef.current;
      return sessionsCtrlRef.current!.load({
        mode,
        filters: effFilters,
        cursor,
        defaultError: "加载会话失败",
        fetcher: async (signal, reqCursor) => {
          const res = await fetchSessions(
            {
              ...effFilters,
              limit: 100,
              cursor: reqCursor,
              view: "summary",
            },
            signal
          );
          return {
            items: res.sessions || [],
            nextCursor: res.next_cursor ?? null,
            hasMore: Boolean(res.has_more),
          };
        },
      });
    },
    []
  );

  const jobsCtrlRef = React.useRef<PagedListController<JobRecord, JobQueryFilters> | null>(null);
  if (!jobsCtrlRef.current) {
    jobsCtrlRef.current = new PagedListController<JobRecord, JobQueryFilters>({
      getId: (j) => j.job_id,
      onStateChange: (st) => {
        setJobs(st.items);
        setJobsCursor(st.cursor);
        setJobsHasMore(st.hasMore);
        setJobsLoading(st.loading);
        setJobsError(st.error);
      },
      onItemsReceived: (list) => {
        setSelectedJobId((prev) => prev || list[0]?.job_id || null);
      },
    });
  }

  const loadJobs = React.useCallback(
    (
      mode: PagedLoadMode = "replace",
      cursor?: string | null,
      filtersOverride?: JobQueryFilters
    ) => {
      const effFilters = filtersOverride ?? jobFiltersRef.current;
      return jobsCtrlRef.current!.load({
        mode,
        filters: effFilters,
        cursor,
        defaultError: "加载任务失败",
        fetcher: async (signal, reqCursor) => {
          const res = await fetchJobs(
            {
              ...effFilters,
              limit: 50,
              cursor: reqCursor,
              include_logs: false,
            },
            signal
          );
          return {
            items: res.jobs || [],
            nextCursor: res.next_cursor ?? null,
            hasMore: Boolean(res.has_more),
          };
        },
      });
    },
    []
  );

  const handleSessionFiltersChange = React.useCallback(
    (next: SessionQueryFilters) => {
      sessionFiltersRef.current = next;
      setSessionFiltersState(next);
      setSessionsCursor(null);
      loadSessions("replace", null, next).catch(() => {});
    },
    [loadSessions]
  );

  const handleJobFiltersChange = React.useCallback(
    (next: JobQueryFilters) => {
      jobFiltersRef.current = next;
      setJobFiltersState(next);
      setJobsCursor(null);
      loadJobs("replace", null, next).catch(() => {});
    },
    [loadJobs]
  );

  // R11: Independently fetch selected baseline/candidate session details by ID whenever missing from loaded page!
  React.useEffect(() => {
    const ids = [baseSessionId, candSessionId].filter((id): id is string => Boolean(id));
    const missing = ids.filter(
      (id) => !sessions.some((s) => s.session_id === id) && !pinnedSessionsById[id]
    );
    if (!missing.length) return;
    let cancelled = false;
    for (const sid of missing) {
      fetchSessionDetail(sid, "summary")
        .then((detail) => {
          if (!cancelled && detail?.session_id) {
            setPinnedSessionsById((prev) => ({ ...prev, [detail.session_id]: detail }));
          }
        })
        .catch(() => {});
    }
    return () => {
      cancelled = true;
    };
  }, [baseSessionId, candSessionId, sessions, pinnedSessionsById]);

  const selectedBaseSession = React.useMemo<ServiceSession | null>(() => {
    if (!baseSessionId) return null;
    return (
      sessions.find((s) => s.session_id === baseSessionId) ||
      pinnedSessionsById[baseSessionId] ||
      null
    );
  }, [baseSessionId, sessions, pinnedSessionsById]);

  const selectedCandSession = React.useMemo<ServiceSession | null>(() => {
    if (!candSessionId) return null;
    return (
      sessions.find((s) => s.session_id === candSessionId) ||
      pinnedSessionsById[candSessionId] ||
      null
    );
  }, [candSessionId, sessions, pinnedSessionsById]);

  // Fetch full job details & logs ONLY when console drawer is open (S02/S12 data minimization!)
  const loadInspectedJobDetail = React.useCallback(async (jobId: string | null) => {
    if (!jobId) {
      setInspectedJobDetail(null);
      setInspectedJobError(null);
      return;
    }
    setInspectedJobError(null);
    try {
      const detail = await fetchJobDetail(jobId);
      setInspectedJobDetail(detail);
    } catch (err: any) {
      setInspectedJobDetail(null);
      setInspectedJobError(err?.message || "无法加载任务详情");
    }
  }, []);

  React.useEffect(() => {
    if (jobConsoleOpen && selectedJobId) {
      loadInspectedJobDetail(selectedJobId);
    }
  }, [jobConsoleOpen, selectedJobId, loadInspectedJobDetail]);

  // Coalesced refresh helper (S08/S12: merges bursts of SSE events)
  const latestCompareRef = React.useRef({
    base: baseSessionId,
    cand: candSessionId,
    refresh: refreshCompare,
  });
  latestCompareRef.current = {
    base: baseSessionId,
    cand: candSessionId,
    refresh: refreshCompare,
  };
  const inspectedRef = React.useRef({ open: jobConsoleOpen, id: selectedJobId });
  inspectedRef.current = { open: jobConsoleOpen, id: selectedJobId };

  const sessionRefreshTimerRef = React.useRef<number | null>(null);
  const scheduleCoalescedSessionRefresh = React.useCallback(() => {
    if (sessionRefreshTimerRef.current !== null) return;
    sessionRefreshTimerRef.current = window.setTimeout(() => {
      sessionRefreshTimerRef.current = null;
      loadSessions("refresh_head").catch(() => {});
      const cur = latestCompareRef.current;
      if (cur.base || cur.cand) {
        cur.refresh();
      }
    }, 300);
  }, [loadSessions]);

  // Boot & SSE live stream with reconnect snapshot recovery (S08, S12)
  React.useEffect(() => {
    loadPlatformInfo().catch(() => {});
    loadLiveTargets().catch(() => {});
    loadSessions("replace").catch(() => {});
    loadJobs("replace").catch(() => {});

    let hadError = false;
    const es = new EventSource("/api/events");

    es.onopen = () => {
      setSseState("connected");
      if (hadError) {
        // S08: recover exact latest snapshots automatically after SSE reconnect!
        hadError = false;
        loadLiveTargets().catch(() => {});
        loadJobs("refresh_head").catch(() => {});
        scheduleCoalescedSessionRefresh();
        if (inspectedRef.current.open && inspectedRef.current.id) {
          loadInspectedJobDetail(inspectedRef.current.id);
        }
      }
    };

    es.onerror = () => {
      hadError = true;
      setSseState(es.readyState === EventSource.CLOSED ? "disconnected" : "reconnecting");
    };

    // S12: monitor_tick ONLY updates that single target in memory — NEVER reloads sessions/compare!
    es.addEventListener("monitor_tick", (e: MessageEvent) => {
      try {
        const msg = JSON.parse(e.data);
        const d = msg.data || {};
        if (!d.target || !d.point) return;
        setTargets((prev) => {
          const idx = prev.findIndex((x) => x.label === d.target);
          if (idx < 0) {
            loadLiveTargets().catch(() => {});
            return prev;
          }
          const next = [...prev];
          const cur = next[idx];
          next[idx] = {
            ...cur,
            latest: d.point,
            last_sample_at: d.point.ts ?? cur.last_sample_at,
            telemetry_age_s: 0,
            telemetry_freshness: "fresh",
            series: [...(cur.series || []).slice(-59), d.point],
          };
          return next;
        });
      } catch (_) {}
    });

    es.addEventListener("target_changed", () => {
      loadLiveTargets().catch(() => {});
      scheduleCoalescedSessionRefresh();
    });

    // S08: handle session_updated SSE event!
    es.addEventListener("session_updated", () => {
      scheduleCoalescedSessionRefresh();
    });

    es.addEventListener("job_updated", (e: MessageEvent) => {
      try {
        const job: JobRecord = JSON.parse(e.data).data;
        if (!job) return;
        jobsCtrlRef.current?.updateItems((prev) => {
          const idx = prev.findIndex((j) => j.job_id === job.job_id);
          if (idx >= 0) {
            const copy = [...prev];
            copy[idx] = { ...copy[idx], ...job };
            return copy;
          }
          // Only prepend unseen SSE jobs when no active job filter is applied (F09)
          if (canonicalQueryKey(jobFiltersRef.current) === "{}") {
            return [job, ...prev];
          }
          return prev;
        });
        if (inspectedRef.current.open && inspectedRef.current.id === job.job_id) {
          setInspectedJobDetail((prev) => (prev ? { ...prev, ...job } : job));
        }
        if (job.status === "succeeded" || job.status === "failed" || job.status === "cancelled") {
          scheduleCoalescedSessionRefresh();
          if (inspectedRef.current.open && inspectedRef.current.id === job.job_id) {
            loadInspectedJobDetail(job.job_id);
          }
        }
      } catch (_) {}
    });

    es.addEventListener("bench_run_added", scheduleCoalescedSessionRefresh);
    es.addEventListener("correctness_run_added", scheduleCoalescedSessionRefresh);
    es.addEventListener("job_deleted", (e: MessageEvent) => {
      try {
        const d = JSON.parse(e.data).data || {};
        if (!d.job_id) return;
        jobsCtrlRef.current?.updateItems((prev) => prev.filter((j) => j.job_id !== d.job_id));
        setSelectedJobId((prev) => (prev === d.job_id ? null : prev));
        setBaselineJobId((prev) => (prev === d.job_id ? null : prev));
        setCandidateJobId((prev) => (prev === d.job_id ? null : prev));
        scheduleCoalescedSessionRefresh();
      } catch (_) {}
    });

    return () => {
      if (sessionRefreshTimerRef.current !== null) {
        window.clearTimeout(sessionRefreshTimerRef.current);
      }
      es.close();
    };
  }, [
    loadPlatformInfo,
    loadLiveTargets,
    loadSessions,
    loadJobs,
    loadInspectedJobDetail,
    scheduleCoalescedSessionRefresh,
  ]);

  const activeJob = React.useMemo(
    () => jobs.find((j) => j.status === "running" || j.status === "queued") || null,
    [jobs]
  );

  const inspectedJob = inspectedJobDetail || jobs.find((j) => j.job_id === selectedJobId) || jobs[0] || null;

  React.useEffect(() => {
    if (jobConsoleOpen && logPreRef.current) {
      logPreRef.current.scrollTop = logPreRef.current.scrollHeight;
    }
  }, [jobConsoleOpen, inspectedJob?.logs_text]);

  const handleRefreshAll = async () => {
    await Promise.allSettled([
      loadPlatformInfo(),
      loadLiveTargets(),
      loadSessions("refresh_head"),
      loadJobs("refresh_head"),
      refreshCompare(),
    ]);
    if (jobConsoleOpen && selectedJobId) {
      await loadInspectedJobDetail(selectedJobId);
    }
  };

  const handleJumpToBench = (label: string) => {
    const found = targets.find((t) => t.label === label);
    if (found) {
      setFocusedTarget(label);
      // S07: Push-only target clears baseUrl instead of reusing prior target URL!
      const isPushOnly = found.base_url.startsWith("push://");
      setLaunchPreset({
        onlineTarget: label,
        baseUrl: isPushOnly ? "" : found.base_url,
        sessionName: found.session_name || "",
        model: found.model || found.labels?.model || found.server_info?.model || "",
        revision: found.revision || found.labels?.revision || "",
      });
    }
    setView("launch");
  };

  const handleRequestDeregister = (label: string) => {
    setConfirmState({
      open: true,
      title: `注销监控目标 ${label}？`,
      description: "注销后仅停止采集实时指标并将当前会话归档为离线，历史压测与正确性记录不会被删除。",
      confirmLabel: "确认注销监控",
      action: async () => {
        await deregisterTarget(label);
        await loadLiveTargets();
        await loadSessions("refresh_head");
      },
    });
  };

  const handleRequestDeleteSession = (s: ServiceSession) => {
    setConfirmState({
      open: true,
      title: `永久删除历史会话「${s.name}」？`,
      description: "此操作将永久删除该会话及其所有压测与正确性校验记录，且不可撤销。",
      confirmLabel: "永久删除历史",
      action: async () => {
        await deleteSessionById(s.session_id);
        setPinnedSessionsById((prev) => {
          if (!prev[s.session_id]) return prev;
          const next = { ...prev };
          delete next[s.session_id];
          return next;
        });
        jobsCtrlRef.current?.updateItems((prev) =>
          prev.filter((j) => j.session_id !== s.session_id)
        );
        await Promise.all([loadSessions("replace"), loadJobs("refresh_head")]);
        if (s.session_id === baseSessionId || s.session_id === candSessionId) {
          refreshCompare();
        }
      },
    });
  };

  const handleRequestDeleteJob = (j: JobRecord) => {
    const runCnt = j.run_ids?.length ?? 0;
    const evalCnt = j.eval_ids?.length ?? 0;
    const displayLabel = j.name ? `「${j.name}」(${j.job_id})` : j.job_id;
    setConfirmState({
      open: true,
      title: `永久删除任务记录 ${j.name || j.job_id}？`,
      description: `此操作将永久删除任务 ${displayLabel}${
        runCnt > 0 || evalCnt > 0 ? ` 及其关联的 ${runCnt} 条性能记录与 ${evalCnt} 条正确性记录` : ""
      }，且不可撤销。`,
      confirmLabel: "永久删除任务",
      action: async () => {
        await deleteJobById(j.job_id);
        jobsCtrlRef.current?.updateItems((prev) => prev.filter((item) => item.job_id !== j.job_id));
        if (selectedJobId === j.job_id) {
          setSelectedJobId(null);
          setInspectedJobDetail(null);
          setJobConsoleOpen(false);
        }
        const matchedCompareJob = j.job_id === baselineJobId || j.job_id === candidateJobId;
        if (j.job_id === baselineJobId) setBaselineJobId(null);
        if (j.job_id === candidateJobId) setCandidateJobId(null);
        await Promise.all([loadJobs("refresh_head"), loadSessions("refresh_head")]);
        if (matchedCompareJob || j.session_id === baseSessionId || j.session_id === candSessionId) {
          refreshCompare();
        }
      },
    });
  };

  const handleCancelJob = async (jobId: string) => {
    const updated = await cancelJobById(jobId);
    jobsCtrlRef.current?.updateItems((prev) =>
      prev.map((j) => (j.job_id === jobId ? { ...j, ...updated } : j))
    );
    if (selectedJobId === jobId) {
      setInspectedJobDetail(updated);
    }
  };

  const handleReuseJobConfig = async (jobId: string) => {
    const detail = await fetchJobDetail(jobId);
    const hydrated = hydrateFormFromJob(detail.job_type, detail.effective_params || detail.params);
    setLaunchForm(hydrated);
    setLaunchPreset((prev) => ({
      ...prev,
      onlineTarget: MANUAL_TARGET_VALUE,
      baseUrl: detail.base_url && !detail.base_url.startsWith("push://") ? detail.base_url : prev.baseUrl,
      model: detail.model || prev.model,
      revision: detail.revision || prev.revision,
    }));
    setReusedFromJob(detail);
    setView("launch");
  };

  const navItems: Array<{
    id: ViewId;
    label: string;
    icon: React.ComponentType<any>;
    count?: number;
  }> = [
    { id: "monitor", label: "服务监控", icon: Activity, count: targets.length },
    { id: "launch", label: "发起测试", icon: Play },
    { id: "history", label: "任务与历史", icon: History, count: jobs.length },
    { id: "compare", label: "版本对比", icon: GitCompareArrows, count: sessions.length },
  ];

  const sseLabel =
    sseState === "connected" ? "实时在线" : sseState === "reconnecting" ? "断线重连中" : "已断开";

  const renderRailContent = (inSheet = false) => (
    <div className="flex h-full flex-col justify-between bg-[var(--rail-bg)] text-[var(--rail-text)] select-none">
      <div>
        <div className="px-4 pt-4 pb-3.5 border-b border-[var(--rail-border)]">
          <div className="flex items-center gap-2.5">
            <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-[7px] bg-[var(--rail-accent)] text-[#06283d]">
              <Gauge className="w-4 h-4" strokeWidth={2.2} aria-hidden="true" />
            </div>
            <div className="min-w-0">
              {inSheet ? (
                <div className="text-[13.5px] font-bold tracking-tight truncate">
                  AI Infra Bench Studio
                </div>
              ) : (
                <h1 className="text-[13.5px] font-bold tracking-tight m-0 truncate">
                  AI Infra Bench Studio
                </h1>
              )}
              <div className="flex items-center gap-1.5 mt-0.5 text-[11px] text-[var(--rail-muted)] whitespace-nowrap">
                <span className="truncate max-w-[90px] tabular-mono">v{info.version || "aib"}</span>
                <span>·</span>
                <span className="inline-flex items-center gap-1.5 shrink-0 whitespace-nowrap">
                  <span
                    className={cn(
                      "inline-block w-1.5 h-1.5 rounded-full shrink-0",
                      sseState === "connected"
                        ? "bg-[#34d399] sse-live-dot"
                        : sseState === "reconnecting"
                        ? "bg-[#fbbf24]"
                        : "bg-[#f87171]"
                    )}
                    aria-hidden="true"
                  />
                  <span>{sseLabel}</span>
                </span>
              </div>
            </div>
          </div>
        </div>

        <nav aria-label="主工作区导航" className="p-2.5 flex flex-col gap-1">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = view === item.id;
            return (
              <button
                key={item.id}
                type="button"
                aria-current={active ? "page" : undefined}
                onClick={() => {
                  setView(item.id);
                  if (inSheet) setMobileNavOpen(false);
                }}
                className={cn(
                  "relative flex w-full items-center justify-between gap-2 rounded-[8px] px-3 py-2.5 text-[13px] font-semibold cursor-pointer transition-colors text-left border-0",
                  active
                    ? "bg-[var(--rail-surface)] text-white"
                    : "bg-transparent text-[var(--rail-muted)] hover:bg-[var(--rail-surface)]/60 hover:text-white"
                )}
              >
                {active && (
                  <span
                    aria-hidden="true"
                    className="absolute left-0 top-2 bottom-2 w-[3px] rounded-r bg-[var(--rail-accent)]"
                  />
                )}
                <span className="inline-flex items-center gap-2.5">
                  <Icon
                    className={cn("w-4 h-4 shrink-0", active ? "text-[var(--rail-accent)]" : "")}
                    strokeWidth={1.75}
                    aria-hidden="true"
                  />
                  <span>{item.label}</span>
                </span>
                {item.count != null && (
                  <span
                    className={cn(
                      "rounded-full px-2 py-0.5 text-[11px] tabular-mono",
                      active
                        ? "bg-[#38bdf8]/20 text-[var(--rail-accent)]"
                        : "bg-white/8 text-[var(--rail-muted)]"
                    )}
                  >
                    {item.count}
                  </span>
                )}
              </button>
            );
          })}
        </nav>
      </div>

      {/* Rail Footer: Active Job Status Trigger + Theme/Refresh Controls */}
      <div className="p-3 border-t border-[var(--rail-border)] flex flex-col gap-2.5">
        {activeJob ? (
          <button
            type="button"
            onClick={() => {
              setSelectedJobId(activeJob.job_id);
              setJobConsoleOpen(true);
              if (inSheet) setMobileNavOpen(false);
            }}
            className="w-full rounded-[8px] border border-[#38bdf8]/40 bg-[#38bdf8]/10 px-3 py-2 text-left cursor-pointer hover:bg-[#38bdf8]/16 transition-colors"
          >
            <div className="flex items-center justify-between text-[11.5px] font-semibold text-[#e0f2fe]">
              <span className="inline-flex items-center gap-1.5">
                <Terminal className="w-3.5 h-3.5 text-[#38bdf8]" strokeWidth={1.75} aria-hidden="true" />
                <span>任务运行中</span>
              </span>
              <span className="tabular-mono">{activeJob.progress?.pct ?? 0}%</span>
            </div>
            {activeJob.progress?.live_tps != null && (
              <div className="mt-1.5 flex items-center justify-between rounded-[6px] bg-[#0ea5e9]/15 px-2 py-1 text-[#7dd3fc]">
                <span className="inline-flex items-center gap-1 text-[10.5px] font-semibold uppercase tracking-wide">
                  <Zap className="w-3 h-3 text-[#38bdf8]" strokeWidth={2} aria-hidden="true" />
                  <span>实时 TPS</span>
                </span>
                <span className="text-sm font-extrabold tabular-mono text-[#e0f2fe]">
                  {fmtNum(activeJob.progress.live_tps, 1)}{" "}
                  <span className="text-[10.5px] font-medium text-[#7dd3fc]">tok/s</span>
                </span>
              </div>
            )}
            <div className="mt-1.5 h-1.5 w-full rounded-full bg-white/10 overflow-hidden">
              <div
                className="h-full bg-[#38bdf8] transition-all duration-200"
                style={{ width: `${activeJob.progress?.pct ?? 0}%` }}
              />
            </div>
            <div className="mt-1 text-[11px] text-[var(--rail-muted)] tabular-mono truncate">
              {activeJob.progress?.stage || activeJob.job_type}
            </div>
          </button>
        ) : jobs.length > 0 ? (
          <button
            type="button"
            onClick={() => {
              setSelectedJobId(jobs[0].job_id);
              setJobConsoleOpen(true);
              if (inSheet) setMobileNavOpen(false);
            }}
            className="flex w-full items-center justify-between rounded-[8px] border border-[var(--rail-border)] bg-[var(--rail-surface)]/50 px-3 py-2 text-xs text-[var(--rail-muted)] hover:text-white cursor-pointer transition-colors"
          >
            <span className="inline-flex items-center gap-1.5">
              <Terminal className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
              <span>最近任务日志</span>
            </span>
            <span className="tabular-mono text-[11px]">{jobs[0].status}</span>
          </button>
        ) : null}

        {grafanaBaseUrl && (
          <a
            href={`${grafanaBaseUrl}/d/sglang-dashboard/sglang-overview?orgId=1&refresh=5s`}
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center justify-between rounded-[8px] border border-[var(--rail-border)] px-3 py-1.5 text-xs font-medium text-[var(--rail-muted)] hover:text-white hover:bg-[var(--rail-surface)] no-underline transition-colors"
          >
            <span>Grafana 监控大盘</span>
            <ExternalLink className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
          </a>
        )}

        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            onClick={handleRefreshAll}
            className="inline-flex items-center justify-center gap-1.5 min-h-[34px] rounded-[7px] border border-[var(--rail-border)] bg-transparent text-xs font-semibold text-[var(--rail-muted)] hover:text-white hover:bg-[var(--rail-surface)] cursor-pointer transition-colors"
          >
            <RefreshCw className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
            <span>刷新</span>
          </button>

          <button
            type="button"
            onClick={toggleTheme}
            className="inline-flex items-center justify-center gap-1.5 min-h-[34px] rounded-[7px] border border-[var(--rail-border)] bg-transparent text-xs font-semibold text-[var(--rail-muted)] hover:text-white hover:bg-[var(--rail-surface)] cursor-pointer transition-colors"
          >
            {renderedDark ? (
              <>
                <Sun className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                <span>浅色</span>
              </>
            ) : (
              <>
                <Moon className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                <span>深色</span>
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen flex flex-col lg:flex-row bg-[var(--bg)] text-[var(--text)]">
      {/* Desktop Fixed Rail */}
      <aside className="hidden lg:block lg:w-[228px] lg:shrink-0 lg:sticky lg:top-0 lg:h-screen border-r border-[var(--rail-border)]">
        {renderRailContent(false)}
      </aside>

      {/* Mobile Compact Header */}
      <header className="lg:hidden sticky top-0 z-30 flex items-center justify-between gap-2 px-3.5 h-13 bg-[var(--rail-bg)] text-[var(--rail-text)] border-b border-[var(--rail-border)]">
        <div className="flex items-center gap-2 min-w-0">
          <button
            type="button"
            aria-label="打开工作区导航"
            onClick={() => setMobileNavOpen(true)}
            className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-[7px] text-[var(--rail-text)] hover:bg-[var(--rail-surface)] cursor-pointer border-0 bg-transparent"
          >
            <Menu className="w-4.5 h-4.5" strokeWidth={1.75} aria-hidden="true" />
          </button>
          <span className="text-sm font-bold truncate">AI Infra Bench Studio</span>
          <span className="inline-flex items-center gap-1 text-[11px] text-[var(--rail-muted)] shrink-0">
            <span
              className={cn(
                "inline-block w-1.5 h-1.5 rounded-full shrink-0",
                sseState === "connected" ? "bg-[#34d399] sse-live-dot" : "bg-[#fbbf24]"
              )}
              aria-hidden="true"
            />
            <span>{sseState === "connected" ? "在线" : "重连"}</span>
          </span>
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          {jobs.length > 0 && (
            <button
              type="button"
              aria-label="打开任务实时控制台"
              onClick={() => {
                setSelectedJobId((activeJob || jobs[0]).job_id);
                setJobConsoleOpen(true);
              }}
              className="inline-flex h-8 w-8 items-center justify-center rounded-[7px] text-[var(--rail-muted)] hover:text-white border border-[var(--rail-border)] bg-transparent cursor-pointer"
            >
              <Terminal className="w-4 h-4" strokeWidth={1.75} aria-hidden="true" />
            </button>
          )}
          <button
            type="button"
            aria-label="切换明暗主题"
            onClick={toggleTheme}
            className="inline-flex h-8 w-8 items-center justify-center rounded-[7px] text-[var(--rail-muted)] hover:text-white border border-[var(--rail-border)] bg-transparent cursor-pointer"
          >
            {renderedDark ? (
              <Sun className="w-4 h-4" strokeWidth={1.75} aria-hidden="true" />
            ) : (
              <Moon className="w-4 h-4" strokeWidth={1.75} aria-hidden="true" />
            )}
          </button>
        </div>
      </header>

      {/* Mobile Navigation Drawer */}
      <Sheet open={mobileNavOpen} onOpenChange={setMobileNavOpen}>
        <SheetContent side="left" className="p-0 w-[250px]">
          <SheetTitle className="sr-only">工作台导航菜单</SheetTitle>
          <SheetDescription className="sr-only">
            切换服务监控、发起测试、任务与历史和版本对比视图
          </SheetDescription>
          {renderRailContent(true)}
        </SheetContent>
      </Sheet>

      {/* Main Work Canvas */}
      <main className="flex-1 min-w-0 p-4 sm:p-6 max-w-[1480px]">
        {sseState !== "connected" && (
          <div
            role="status"
            className="mb-4 rounded-[10px] border border-[var(--amber)] bg-[var(--amber-soft)] px-4 py-2 text-xs text-[var(--amber)] flex flex-wrap items-center justify-between gap-2"
          >
            <span>实时事件流连接中断（{sseLabel}），恢复后将自动同步最新任务与对比快照。</span>
            <Button variant="secondary" size="sm" onClick={handleRefreshAll}>
              立即手动同步
            </Button>
          </div>
        )}

        {view === "monitor" && (
          <MonitorView
            targets={targets}
            loading={targetsLoading}
            error={targetsError}
            onRetry={() => loadLiveTargets().catch(() => {})}
            focusedTarget={focusedTarget}
            onSelectTarget={setFocusedTarget}
            onJumpToBench={handleJumpToBench}
            onRequestDeregister={handleRequestDeregister}
            onRegisterManual={async (url, labels, revision, apiKey, headers) => {
              await registerTarget(url, labels, revision, apiKey, headers);
              await loadLiveTargets();
              await loadSessions("refresh_head");
            }}
            onOpenCliSheet={() => setCliSheetOpen(true)}
            grafanaBaseUrl={grafanaBaseUrl}
          />
        )}

        {view === "launch" && (
          <LaunchView
            targets={targets}
            sessions={sessions}
            jobs={jobs}
            platformInfo={info}
            preset={launchPreset}
            onPresetChange={setLaunchPreset}
            form={launchForm}
            onFormChange={setLaunchForm}
            reusedFromJob={reusedFromJob}
            onClearReusedBanner={() => setReusedFromJob(null)}
            onJobCreated={async (job) => {
              setSelectedJobId(job.job_id);
              if (canonicalQueryKey(jobFiltersRef.current) === "{}") {
                jobsCtrlRef.current?.updateItems((prev) => [
                  job,
                  ...prev.filter((j) => j.job_id !== job.job_id),
                ]);
              }
              try {
                await Promise.all([loadJobs("refresh_head"), loadSessions("refresh_head")]);
                return {};
              } catch (err: any) {
                return { refreshError: err?.message || "刷新列表失败" };
              }
            }}
            onRetryRefreshAfterSubmit={async () => {
              try {
                await Promise.all([loadJobs("refresh_head"), loadSessions("refresh_head")]);
                return {};
              } catch (err: any) {
                return { refreshError: err?.message || "刷新列表失败" };
              }
            }}
            onOpenJobConsole={(jobId) => {
              setSelectedJobId(jobId);
              setJobConsoleOpen(true);
            }}
            onOpenHistory={() => setView("history")}
            onOpenSessionInCompare={(sid, jid, tab) => {
              selectCandWithJob(sid, jid || null);
              if (tab) setCompareTab(tab);
              setView("compare");
            }}
          />
        )}

        {view === "history" && (
          <HistoryView
            activeTab={historyTab}
            onTabChange={setHistoryTab}
            jobs={jobs}
            jobFilters={jobFilters}
            onJobFiltersChange={handleJobFiltersChange}
            jobsHasMore={jobsHasMore}
            jobsLoading={jobsLoading}
            jobsError={jobsError}
            onLoadMoreJobs={() => loadJobs("append", jobsCursor).catch(() => {})}
            onRetryJobs={() => loadJobs("replace").catch(() => {})}
            sessions={sessions}
            sessionFilters={sessionFilters}
            onSessionFiltersChange={handleSessionFiltersChange}
            sessionsHasMore={sessionsHasMore}
            sessionsLoading={sessionsLoading}
            sessionsError={sessionsError}
            onLoadMoreSessions={() => loadSessions("append", sessionsCursor).catch(() => {})}
            onRetrySessions={() => loadSessions("replace").catch(() => {})}
            baseSessionId={baseSessionId}
            candSessionId={candSessionId}
            baselineJobId={baselineJobId}
            candidateJobId={candidateJobId}
            selectedBaseSession={selectedBaseSession}
            selectedCandSession={selectedCandSession}
            onOpenCompare={() => setView("compare")}
            onOpenJobConsole={(jobId) => {
              setSelectedJobId(jobId);
              setJobConsoleOpen(true);
            }}
            onCancelJob={handleCancelJob}
            onSelectJobAsBase={(job) => {
              selectBaseWithJob(job.session_id, job.job_id);
              const isEvalOnly =
                (job.eval_ids?.length || 0) > 0 && (job.run_ids?.length || 0) === 0;
              setCompareTab(isEvalOnly ? "correctness" : "perf");
            }}
            onSelectJobAsCand={(job) => {
              selectCandWithJob(job.session_id, job.job_id);
              const isEvalOnly =
                (job.eval_ids?.length || 0) > 0 && (job.run_ids?.length || 0) === 0;
              setCompareTab(isEvalOnly ? "correctness" : "perf");
              setView("compare");
            }}
            onReuseJobConfig={handleReuseJobConfig}
            onUpdateJobMeta={async (jobId, patch) => {
              const updated = await patchJob(jobId, patch);
              jobsCtrlRef.current?.updateItems((prev) =>
                prev.map((item) => (item.job_id === jobId ? { ...item, ...updated } : item))
              );
              if (selectedJobId === jobId) {
                setInspectedJobDetail((prev) => (prev ? { ...prev, ...updated } : updated));
              }
              await loadJobs("refresh_head");
            }}
            onDeleteJob={handleRequestDeleteJob}
            onSelectAsBase={(sid, sessObj) => {
              rememberSession(sessObj);
              setBaseSessionId(sid);
              setBaselineJobId(null);
              setMissingRecordNotice(null);
              setView("compare");
            }}
            onSelectAsCand={(sid, sessObj) => {
              rememberSession(sessObj);
              setCandSessionId(sid);
              setCandidateJobId(null);
              setMissingRecordNotice(null);
              setView("compare");
            }}
            onPinBaseline={async (sid) => {
              const updated = await patchSession(sid, { is_baseline: true });
              rememberSession(updated);
              await loadSessions("refresh_head");
            }}
            onUpdateSessionMeta={async (sid, patch) => {
              const updated = await patchSession(sid, patch);
              rememberSession(updated);
              await loadSessions("refresh_head");
              if (sid === baseSessionId || sid === candSessionId) {
                refreshCompare();
              }
            }}
            onDeleteSession={handleRequestDeleteSession}
            onJumpToComparePair={(baseSid, candSid, baseJobId, candJobId) => {
              setBaseSessionId(baseSid);
              setCandSessionId(candSid);
              setBaselineJobId(baseJobId ?? null);
              setCandidateJobId(candJobId ?? null);
              setMissingRecordNotice(null);
              setView("compare");
            }}
            onJumpToLaunch={() => setView("launch")}
          />
        )}

        {view === "compare" && (
          <CompareView
            sessions={sessions}
            sessionsHasMore={sessionsHasMore}
            selectedBaseSession={selectedBaseSession}
            selectedCandSession={selectedCandSession}
            onRememberSession={rememberSession}
            platformInfo={info}
            activeTab={compareTab}
            onTabChange={setCompareTab}
            baseSessionId={baseSessionId}
            candSessionId={candSessionId}
            baselineJobId={baselineJobId}
            candidateJobId={candidateJobId}
            statKey={compareStat}
            onStatKeyChange={setCompareStat}
            workloadScope={workloadScope}
            onWorkloadScopeChange={setWorkloadScope}
            highlightedLoadKey={highlightedLoadKey}
            onHighlightedLoadKeyChange={setHighlightedLoadKey}
            rules={compareRules}
            onRulesChange={setCompareRules}
            onClearRules={clearCompareRules}
            compareData={compareData}
            compareLoading={compareLoading}
            compareError={compareError}
            missingRecordNotice={missingRecordNotice}
            onRetryCompare={() => refreshCompare()}
            onSelectBase={selectBase}
            onSelectCand={selectCand}
            onSwapSessions={swapSessions}
            onSelectJobs={selectJobs}
            onPinBaseline={async () => {
              if (!baseSessionId) return;
              const updated = await patchSession(baseSessionId, { is_baseline: true });
              rememberSession(updated);
              await loadSessions("refresh_head");
              await refreshCompare();
            }}
            onSyncUrlEval={(eid, chg) => {
              setUrlEvalId(eid);
              setUrlEvalChange(chg);
            }}
            initialEvalInspect={initialEvalInspect}
            onJumpToLaunch={() => setView("launch")}
          />
        )}
      </main>

      {/* Right Slide-Over Sheet: CLI Auto-Registration & Monitoring Stack Status */}
      <Sheet open={cliSheetOpen} onOpenChange={setCliSheetOpen}>
        <SheetContent side="right" className="max-w-lg">
          <SheetHeader>
            <SheetTitle>GPU 服务自动注册命令与平台能力</SheetTitle>
            <SheetDescription>
              在推理节点启动命令前包裹此命令即可自动注册上线，进程退出自动下线归档
            </SheetDescription>
          </SheetHeader>
          <div className="p-5 flex-1 overflow-y-auto flex flex-col gap-4">
            <div>
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-semibold text-[var(--text-sec)]">启动包裹命令</span>
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => {
                    navigator.clipboard?.writeText(autoRegCommand);
                    setCopiedCmd(true);
                    setTimeout(() => setCopiedCmd(false), 1500);
                  }}
                >
                  {copiedCmd ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-[var(--emerald)]" strokeWidth={2} aria-hidden="true" />
                      <span>已复制</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                      <span>复制命令</span>
                    </>
                  )}
                </Button>
              </div>
              <pre
                tabIndex={0}
                role="region"
                aria-label="GPU 服务启动自动注册命令"
                className="m-0 rounded-[8px] border border-[#1e293b] bg-[#0b1120] p-3.5 text-xs text-[#e2e8f0] overflow-x-auto whitespace-pre-wrap break-all tabular-mono"
              >
                <code>{autoRegCommand}</code>
              </pre>
            </div>

            <div className="border-t border-[var(--border)] pt-4 flex flex-col gap-2 text-xs">
              <div className="font-semibold text-[var(--text-sec)]">平台组件与 API 能力</div>
              <div className="flex items-center justify-between py-1">
                <span className="text-[var(--text-muted)]">Studio API 版本</span>
                <Badge tone="brand" className="tabular-mono">
                  v{info.api_version || "1.0"}
                </Badge>
              </div>
              <div className="flex items-center justify-between py-1">
                <span className="text-[var(--text-muted)]">Hidden States (numpy)</span>
                <Badge tone={info.capabilities?.eval_hidden_states === false ? "warning" : "success"}>
                  {info.capabilities?.eval_hidden_states === false ? "未安装可选依赖" : "可用"}
                </Badge>
              </div>
              <div className="flex items-center justify-between py-1">
                <span className="text-[var(--text-muted)]">Prometheus 时序采集</span>
                {promBaseUrl ? (
                  <a
                    href={promBaseUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 font-semibold text-[var(--brand)] tabular-mono"
                  >
                    <span>{promBaseUrl}</span>
                    <ExternalLink className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
                  </a>
                ) : (
                  <Badge tone="neutral" className="tabular-mono">
                    按需关闭 (--no-prometheus)
                  </Badge>
                )}
              </div>
              <div className="flex items-center justify-between py-1">
                <span className="text-[var(--text-muted)]">Grafana 看板</span>
                {grafanaBaseUrl ? (
                  <a
                    href={`${grafanaBaseUrl}/d/sglang-dashboard/sglang-overview?orgId=1&refresh=5s`}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 font-semibold text-[var(--brand)] tabular-mono"
                  >
                    <span>{grafanaBaseUrl}</span>
                    <ExternalLink className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
                  </a>
                ) : (
                  <Badge tone="neutral" className="tabular-mono">
                    未启用
                  </Badge>
                )}
              </div>
            </div>
          </div>
        </SheetContent>
      </Sheet>

      {/* Right Slide-Over Sheet: Live Job Console Drawer */}
      <Sheet open={jobConsoleOpen} onOpenChange={setJobConsoleOpen}>
        <SheetContent side="right" className="max-w-3xl">
          <SheetHeader>
            <SheetTitle>任务实时控制台</SheetTitle>
            <SheetDescription>
              按需加载完整阶段进度与脱敏执行日志，支持中断排队或运行中的任务
            </SheetDescription>
          </SheetHeader>
          <div className="p-5 flex-1 overflow-y-auto flex flex-col gap-4">
            {jobs.length > 0 && (
              <div className="flex items-center gap-2">
                <div className="flex-1">
                  <Select value={inspectedJob?.job_id || ""} onValueChange={setSelectedJobId}>
                    <SelectTrigger aria-label="选择任务查看日志" className="tabular-mono text-xs">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {jobs.map((j) => (
                        <SelectItem key={j.job_id} value={j.job_id} className="tabular-mono text-xs">
                          {j.job_id} · {j.job_type} ({j.status})
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
                {inspectedJob &&
                  (inspectedJob.status === "queued" || inspectedJob.status === "running") && (
                    <Button
                      variant="danger"
                      size="sm"
                      onClick={() => handleCancelJob(inspectedJob.job_id)}
                    >
                      <StopCircle className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                      <span>取消任务</span>
                    </Button>
                  )}
              </div>
            )}

            {inspectedJobError ? (
              <div role="alert" className="rounded-[8px] border border-[var(--crimson)] bg-[var(--crimson-soft)] p-3 text-xs text-[var(--crimson)]">
                {inspectedJobError}
              </div>
            ) : inspectedJob ? (
              <>
                <div className="rounded-[8px] bg-[var(--surface-subtle)] p-3 flex flex-col gap-2 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-col min-w-0">
                      {inspectedJob.name && (
                        <span className="font-bold text-[var(--text)] truncate" title={inspectedJob.name}>
                          {inspectedJob.name}
                        </span>
                      )}
                      <span className="font-bold tabular-mono">{inspectedJob.job_id}</span>
                      {(inspectedJob.model || inspectedJob.revision || inspectedJob.session_name) && (
                        <span className="text-[11px] text-[var(--text-sec)] tabular-mono break-all">
                          {[inspectedJob.session_name, inspectedJob.model, inspectedJob.revision]
                            .filter(Boolean)
                            .join(" · ")}
                        </span>
                      )}
                      {inspectedJob.notes && (
                        <span className="text-[11px] text-[var(--text-muted)] break-all">
                          {inspectedJob.notes}
                        </span>
                      )}
                    </div>
                    <div className="inline-flex items-center gap-1.5">
                      <Badge
                        tone={
                          inspectedJob.status === "succeeded"
                            ? inspectedJob.result_passed === false
                              ? "danger"
                              : inspectedJob.result_status === "partial"
                              ? "warning"
                              : "success"
                            : inspectedJob.status === "failed"
                            ? "danger"
                            : inspectedJob.status === "running"
                            ? "brand"
                            : "neutral"
                        }
                      >
                        {inspectedJob.status === "succeeded" && inspectedJob.result_passed === false
                          ? "执行完成，校验未通过"
                          : inspectedJob.status}
                      </Badge>
                      <span className="tabular-mono font-semibold">
                        {inspectedJob.status === "succeeded" ? 100 : inspectedJob.progress?.pct ?? 0}%
                      </span>
                    </div>
                  </div>
                  {(inspectedJob.progress?.live_tps != null || inspectedJob.status === "running") && (
                    <div className="rounded-[8px] border border-[var(--brand)]/35 bg-[var(--brand-soft)]/70 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-3">
                      <div className="flex items-center gap-2.5">
                        <span
                          className={cn(
                            "inline-flex h-8 w-8 items-center justify-center rounded-[8px] bg-[var(--brand)]/15 text-[var(--brand)]",
                            inspectedJob.status === "running" && "ring-2 ring-[var(--brand)]/25"
                          )}
                        >
                          <Zap className="w-4 h-4" strokeWidth={2} aria-hidden="true" />
                        </span>
                        <div className="flex flex-col">
                          <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-[var(--text-sec)]">
                            {inspectedJob.status === "running" && (
                              <span
                                className="inline-block w-1.5 h-1.5 rounded-full bg-[var(--emerald)] sse-live-dot"
                                aria-hidden="true"
                              />
                            )}
                            <span>
                              {inspectedJob.status === "running"
                                ? "实时生成速度 (Live TPS)"
                                : "实测输出吞吐 (Output TPS)"}
                            </span>
                          </span>
                          <div className="text-xl font-extrabold tabular-mono leading-tight text-[var(--brand)]">
                            {inspectedJob.progress?.live_tps != null ? (
                              <>
                                {fmtNum(inspectedJob.progress.live_tps, 2)}{" "}
                                <span className="text-xs font-semibold text-[var(--text-sec)]">tok/s</span>
                              </>
                            ) : (
                              <span className="text-sm font-semibold text-[var(--text-muted)]">测算中...</span>
                            )}
                          </div>
                        </div>
                      </div>
                      <div className="flex flex-col items-end gap-1 min-w-[140px]">
                        <span className="text-[11px] text-[var(--text-sec)] tabular-mono">
                          {inspectedJob.progress?.stage || "—"}
                        </span>
                        {inspectedJob.progress?.completed != null && inspectedJob.progress?.total != null && (
                          <span className="text-[11px] font-semibold text-[var(--text-muted)] tabular-mono">
                            {inspectedJob.progress.completed} / {inspectedJob.progress.total} reqs
                          </span>
                        )}
                      </div>
                    </div>
                  )}
                  {inspectedJob.progress?.live_tps == null && inspectedJob.status !== "running" && (
                    <div className="text-[var(--text-sec)] tabular-mono">
                      阶段：{inspectedJob.progress?.stage || "—"}
                    </div>
                  )}
                  {inspectedJob.error_message && (
                    <div className="text-[var(--crimson)] font-medium">
                      错误：{inspectedJob.error_message}
                    </div>
                  )}

                  {/* Suite Step Progress */}
                  {Array.isArray(inspectedJob.progress?.steps) &&
                    inspectedJob.progress!.steps!.length > 0 && (
                      <div className="border-t border-[var(--border)] pt-2 flex flex-col gap-1">
                        <div className="font-semibold text-[var(--text-sec)]">
                          套件步骤 ({inspectedJob.progress?.completed_steps ?? 0}/
                          {inspectedJob.progress?.total_steps ?? inspectedJob.progress!.steps!.length})
                        </div>
                        {inspectedJob.progress!.steps!.map((st) => (
                          <div
                            key={st.index}
                            className="flex items-center justify-between gap-2 tabular-mono text-[11px]"
                          >
                            <span>
                              #{st.index} {st.type}
                            </span>
                            <Badge
                              tone={
                                st.status === "succeeded"
                                  ? st.result_passed === false
                                    ? "danger"
                                    : "success"
                                  : st.status === "failed"
                                  ? "danger"
                                  : st.status === "running"
                                  ? "brand"
                                  : "neutral"
                              }
                            >
                              {st.status}
                            </Badge>
                          </div>
                        ))}
                      </div>
                    )}

                  {((inspectedJob.run_ids?.length || 0) > 0 ||
                    (inspectedJob.eval_ids?.length || 0) > 0) && (
                    <div className="border-t border-[var(--border)] pt-2 flex flex-wrap items-center justify-between gap-2">
                      <span className="tabular-mono text-[11px] text-[var(--text-muted)]">
                        产出：{inspectedJob.run_ids?.length || 0} 条性能记录 ·{" "}
                        {inspectedJob.eval_ids?.length || 0} 条正确性记录
                      </span>
                      <div className="inline-flex flex-wrap items-center gap-1.5">
                        <Button
                          type="button"
                          variant="secondary"
                          size="sm"
                          aria-label={`将任务 ${inspectedJob.job_id} 设为基线 A`}
                          onClick={() => {
                            selectBaseWithJob(inspectedJob.session_id, inspectedJob.job_id);
                            const isEvalOnly =
                              (inspectedJob.eval_ids?.length || 0) > 0 &&
                              (inspectedJob.run_ids?.length || 0) === 0;
                            setCompareTab(isEvalOnly ? "correctness" : "perf");
                            setJobConsoleOpen(false);
                            setView("compare");
                          }}
                        >
                          <span>设为基线 A</span>
                        </Button>
                        <Button
                          type="button"
                          variant="primary"
                          size="sm"
                          aria-label={`将任务 ${inspectedJob.job_id} 设为候选 B 并对比`}
                          onClick={() => {
                            selectCandWithJob(inspectedJob.session_id, inspectedJob.job_id);
                            const isEvalOnly =
                              (inspectedJob.eval_ids?.length || 0) > 0 &&
                              (inspectedJob.run_ids?.length || 0) === 0;
                            setCompareTab(isEvalOnly ? "correctness" : "perf");
                            setJobConsoleOpen(false);
                            setView("compare");
                          }}
                        >
                          <GitCompareArrows className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                          <span>设为候选 B</span>
                        </Button>
                      </div>
                    </div>
                  )}
                </div>

                <div className="flex items-center justify-between gap-2 text-xs">
                  <span className="font-semibold text-[var(--text-sec)]">
                    完整执行日志（含 aib bench 汇总表格）
                  </span>
                  <Button
                    type="button"
                    variant="secondary"
                    size="sm"
                    disabled={!inspectedJob.logs_text}
                    onClick={() => {
                      if (!inspectedJob.logs_text) return;
                      navigator.clipboard?.writeText(inspectedJob.logs_text);
                      setCopiedLogs(true);
                      window.setTimeout(() => setCopiedLogs(false), 1500);
                    }}
                  >
                    {copiedLogs ? (
                      <>
                        <Check className="w-3.5 h-3.5 text-[var(--emerald)]" strokeWidth={2} aria-hidden="true" />
                        <span>已复制日志</span>
                      </>
                    ) : (
                      <>
                        <Copy className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                        <span>复制完整日志</span>
                      </>
                    )}
                  </Button>
                </div>

                <pre
                  ref={logPreRef}
                  tabIndex={0}
                  role="region"
                  aria-label="任务执行日志输出"
                  className="m-0 flex-1 min-h-[260px] max-h-[55vh] rounded-[10px] border border-[#1e293b] bg-[#0b1120] p-3.5 text-xs text-[#e2e8f0] overflow-auto whitespace-pre tabular-mono leading-relaxed"
                >
                  {inspectedJob.logs_text || "等待任务输出日志..."}
                </pre>
              </>
            ) : (
              <div className="py-12 text-center text-xs text-[var(--text-muted)]">暂无可检视的任务</div>
            )}
          </div>
        </SheetContent>
      </Sheet>

      {/* Centered Destructive Confirm Dialog */}
      <ConfirmDialog
        open={confirmState.open}
        onOpenChange={(open) => setConfirmState((prev) => ({ ...prev, open }))}
        title={confirmState.title}
        description={confirmState.description}
        confirmLabel={confirmState.confirmLabel}
        onConfirm={confirmState.action}
      />
    </div>
  );
}
