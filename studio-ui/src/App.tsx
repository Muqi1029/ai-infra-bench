import * as React from "react";
import {
  Activity,
  GitCompareArrows,
  History,
  Play,
  TrendingUp,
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
import { Button } from "./components/ui/button";
import { ConfirmDialog } from "./components/ui/sheet";
import { AppHeader } from "./components/AppHeader";
import { CliSheet } from "./components/CliSheet";
import { ImportResultsSheet } from "./components/ImportResultsSheet";
import { JobConsoleSheet } from "./components/JobConsoleSheet";
import { GATE_PRESETS, loadSavedDefaultGatePreset } from "./components/ReleaseReadinessCard";
import { StudioAuthSheet } from "./components/StudioAuthSheet";
import { MonitorView } from "./views/MonitorView";
import { LaunchView } from "./views/LaunchView";
import { HistoryView } from "./views/HistoryView";
import { CompareView } from "./views/CompareView";
import { TrendView } from "./views/TrendView";

export function App() {
  const initialUrl = React.useMemo(() => {
    const parsed = parseStudioUrl();
    if (Object.keys(parsed.rules || {}).length === 0) {
      const savedPreset = loadSavedDefaultGatePreset();
      if (savedPreset && savedPreset !== "observe") {
        return { ...parsed, rules: { ...GATE_PRESETS[savedPreset].rules } };
      }
    }
    return parsed;
  }, []);

  const [view, setView] = React.useState<ViewId>(initialUrl.view);
  const [compareTab, setCompareTab] = React.useState<CompareTabId>(initialUrl.compareTab);
  const [historyTab, setHistoryTab] = React.useState<HistoryTabId>(initialUrl.historyTab);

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
  const [authSheetOpen, setAuthSheetOpen] = React.useState(false);
  const [importSheetOpen, setImportSheetOpen] = React.useState(false);
  const [authRev, setAuthRev] = React.useState(0);
  const [jobConsoleOpen, setJobConsoleOpen] = React.useState(Boolean(initialUrl.job));
  const [selectedJobId, setSelectedJobId] = React.useState<string | null>(initialUrl.job);
  const [inspectedJobDetail, setInspectedJobDetail] = React.useState<JobRecord | null>(null);
  const [inspectedJobError, setInspectedJobError] = React.useState<string | null>(null);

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
    } else {
      setJobConsoleOpen(false);
    }
    setUrlEvalId(parsed.evalId);
    setUrlEvalChange(parsed.change);
    if (parsed.evalId) {
      setInitialEvalInspect({
        evalId: parsed.evalId,
        change: parsed.change || "all",
        key: Date.now(),
      });
    } else {
      setInitialEvalInspect(null);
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
    clearBase,
    clearCand,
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

  // Open StudioAuthSheet automatically whenever an API call reports 401 Unauthorized
  React.useEffect(() => {
    const onUnauthorized = () => {
      setAuthSheetOpen(true);
    };
    window.addEventListener("aib:unauthorized", onUnauthorized);
    return () => window.removeEventListener("aib:unauthorized", onUnauthorized);
  }, []);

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
    authRev,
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
    { id: "trend", label: "优化进度", icon: TrendingUp },
  ];

  const sseLabel =
    sseState === "connected" ? "实时在线" : sseState === "reconnecting" ? "断线重连中" : "已断开";

  return (
    <div className="min-h-screen flex flex-col bg-[var(--bg)] text-[var(--text)]">
      <AppHeader
        view={view}
        items={navItems}
        sseState={sseState}
        activeJob={activeJob}
        jobs={jobs}
        grafanaBaseUrl={grafanaBaseUrl}
        renderedDark={renderedDark}
        authEnabled={Boolean(info.capabilities?.auth_enabled)}
        authScope={info.auth_scope ?? null}
        onOpenAuth={() => setAuthSheetOpen(true)}
        onNavigate={(id) => setView(id)}
        onOpenJob={(jobId) => {
          setSelectedJobId(jobId);
          setJobConsoleOpen(true);
        }}
        onRefresh={handleRefreshAll}
        onToggleTheme={toggleTheme}
      />

      {/* Main Work Canvas */}
      <main className="w-full flex-1 mx-auto max-w-[1480px] px-4 py-5 sm:px-6">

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
            onOpenImportResults={() => setImportSheetOpen(true)}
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
            onClearBase={clearBase}
            onClearCand={clearCand}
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
              await Promise.all([
                loadJobs("refresh_head"),
                patch.model !== undefined || patch.revision !== undefined
                  ? loadSessions("refresh_head")
                  : Promise.resolve(),
              ]);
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
              await Promise.all([loadSessions("refresh_head"), loadJobs("refresh_head")]);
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
            onOpenImportResults={() => setImportSheetOpen(true)}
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
            onClearCand={clearCand}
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

        {view === "trend" && (
          <TrendView
            sessions={sessions}
            sessionsLoading={sessionsLoading}
            onJumpToComparePair={(baseSid, candSid, baseJobId, candJobId) => {
              setBaseSessionId(baseSid);
              setCandSessionId(candSid);
              setBaselineJobId(baseJobId ?? null);
              setCandidateJobId(candJobId ?? null);
              setMissingRecordNotice(null);
              setView("compare");
            }}
            onJumpToLaunch={() => setView("launch")}
            onOpenImportResults={() => setImportSheetOpen(true)}
          />
        )}
      </main>

      <StudioAuthSheet
        open={authSheetOpen}
        onOpenChange={setAuthSheetOpen}
        authEnabled={Boolean(info.capabilities?.auth_enabled)}
        authScope={info.auth_scope ?? null}
        onAuthenticated={async () => {
          setAuthRev((n) => n + 1);
          await handleRefreshAll();
        }}
      />

      <ImportResultsSheet
        open={importSheetOpen}
        onOpenChange={setImportSheetOpen}
        onImported={async ({ sessionId }) => {
          await Promise.allSettled([
            loadSessions("refresh_head"),
            loadJobs("refresh_head"),
          ]);
          if (sessionId) {
            fetchSessionDetail(sessionId, "summary")
              .then((detail) => rememberSession(detail))
              .catch(() => {});
          }
        }}
        onJumpToCompare={(sid, jid) => {
          selectCandWithJob(sid, jid || null);
          setImportSheetOpen(false);
          setView("compare");
        }}
      />

      <CliSheet
        open={cliSheetOpen}
        onOpenChange={setCliSheetOpen}
        command={autoRegCommand}
        apiVersion={info.api_version || "1.0"}
        hiddenStatesAvailable={info.capabilities?.eval_hidden_states !== false}
        promBaseUrl={promBaseUrl}
        grafanaBaseUrl={grafanaBaseUrl}
      />

      <JobConsoleSheet
        open={jobConsoleOpen}
        onOpenChange={setJobConsoleOpen}
        jobs={jobs}
        inspectedJob={inspectedJob}
        inspectedJobError={inspectedJobError}
        onSelectJob={setSelectedJobId}
        onCancelJob={handleCancelJob}
        onSelectAsBase={(job) => {
          selectBaseWithJob(job.session_id, job.job_id);
          const isEvalOnly =
            (job.eval_ids?.length || 0) > 0 && (job.run_ids?.length || 0) === 0;
          setCompareTab(isEvalOnly ? "correctness" : "perf");
          setJobConsoleOpen(false);
          setView("compare");
        }}
        onSelectAsCand={(job) => {
          selectCandWithJob(job.session_id, job.job_id);
          const isEvalOnly =
            (job.eval_ids?.length || 0) > 0 && (job.run_ids?.length || 0) === 0;
          setCompareTab(isEvalOnly ? "correctness" : "perf");
          setJobConsoleOpen(false);
          setView("compare");
        }}
      />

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
