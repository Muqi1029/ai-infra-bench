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
  chooseLaunchPreset,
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
import { appendPoint, applySession, launchTarget, LiveSnapshot } from "./lib/telemetry";
import { useCompareState } from "./lib/useCompareState";
import { Button } from "./components/ui/button";
import { ConfirmDialog } from "./components/ui/sheet";
import { AppHeader, type NavItem } from "./components/AppHeader";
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

function updateRecentJob(jobs: JobRecord[], next: JobRecord) {
  return jobs.some((job) => job.job_id === next.job_id)
    ? jobs.map((job) => job.job_id === next.job_id ? { ...job, ...next } : job)
    : [next, ...jobs];
}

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
  const [sseState, setSseState] = React.useState<"connected" | "reconnecting" | "disconnected" | "connecting">(
    "connecting"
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
  // Keep global progress and the launch queue independent of history filters.
  const [recentJobs, setRecentJobs] = React.useState<JobRecord[]>([]);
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
  const detailRequest = React.useRef<AbortController | null>(null);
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

  const presetTouched = React.useRef(false);
  const liveRequest = React.useRef<{
    controller: AbortController;
    promise: Promise<LiveTarget[] | undefined>;
    updates: LiveSnapshot;
    refreshAgain: boolean;
  } | null>(null);
  const loadedTargets = React.useRef<LiveTarget[]>([]);
  const loadLiveTargets = React.useCallback((changed = false) => {
    // A successful /register and its target_changed event normally arrive
    // together. Share their snapshot and queue at most one subsequent fetch.
    const pending = liveRequest.current;
    if (pending && !pending.controller.signal.aborted) {
      if (changed) pending.refreshAgain = true;
      return pending.promise;
    }
    const controller = new AbortController();
    const updates = new LiveSnapshot();
    const refresh = async () => {
      setTargetsLoading(true);
      try {
        let list: LiveTarget[];
        do {
          if (liveRequest.current) liveRequest.current.refreshAgain = false;
          updates.sessions.clear();
          updates.points.clear();
          const res = await fetchLiveTargets({}, controller.signal);
          if (controller.signal.aborted) return;
          const receivedAt = Date.now();
          list = (res.targets || []).map((target) => updates.merge(target, receivedAt));
        } while (liveRequest.current?.refreshAgain);
        loadedTargets.current = list;
        setTargets(list);
        setTargetsError(null);
        const first = list.find((target) => target.inference_reachable === true) || list[0];
        setFocusedTarget((prev) =>
          prev && list.some((t) => t.label === prev) ? prev : first?.label || null
        );
        if (first && !presetTouched.current) {
          setLaunchPreset((prev) => launchTarget(list.find((t) => t.label === prev.onlineTarget) || first));
        }
        return list;
      } catch (err) {
        if (!controller.signal.aborted) {
          setTargetsError(err instanceof Error ? err.message : "无法连接 Studio 服务");
        }
      } finally {
        if (!controller.signal.aborted) {
          liveRequest.current = null;
          setTargetsLoading(false);
        }
      }
    };
    const promise = refresh();
    liveRequest.current = { controller, updates, promise, refreshAgain: false };
    return promise;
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
        if (st.queryKey === "{}" && !st.loading && !st.error) setRecentJobs(st.items);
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
    detailRequest.current?.abort();
    if (!jobId) {
      setInspectedJobDetail(null);
      setInspectedJobError(null);
      return;
    }
    const controller = new AbortController();
    detailRequest.current = controller;
    setInspectedJobError(null);
    try {
      const detail = await fetchJobDetail(jobId, controller.signal);
      if (!controller.signal.aborted) setInspectedJobDetail(detail);
    } catch (err: any) {
      if (controller.signal.aborted) return;
      setInspectedJobDetail(null);
      setInspectedJobError(err?.message || "无法加载任务详情");
    }
  }, []);

  React.useEffect(() => {
    loadInspectedJobDetail(jobConsoleOpen ? selectedJobId : null);
    return () => detailRequest.current?.abort();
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
        const now = Date.now();
        if (!loadedTargets.current.some((target) => target.label === d.target)) {
          loadLiveTargets();
        }
        liveRequest.current?.updates.points.set(d.target, { point: d.point, receivedAt: now });
        setTargets((prev) => prev.map((target) =>
          target.label === d.target ? appendPoint(target, d.point, now) : target
        ));
      } catch (_) {}
    });

    es.addEventListener("target_changed", () => {
      loadLiveTargets(true);
      scheduleCoalescedSessionRefresh();
    });

    // S08: handle session_updated SSE event!
    es.addEventListener("session_updated", (event: MessageEvent) => {
      // Registration probes finish asynchronously. Reflect their result in
      // the same row without waiting for a page reload or resetting the chart.
      try {
        const session: ServiceSession = JSON.parse(event.data).data;
        if (session?.server_info && session.session_id) {
          liveRequest.current?.updates.sessions.set(session.session_id, session);
          setTargets((prev) => prev.map((target) => applySession(target, session)));
          // Fill in asynchronously discovered metadata without replacing a draft.
          const target = loadedTargets.current.find((item) => item.session_id === session.session_id);
          if (target) {
            const next = launchTarget(applySession(target, session));
            setLaunchPreset((prev) => {
              if (prev.onlineTarget !== next.onlineTarget || prev.baseUrl !== next.baseUrl) return prev;
              if ((prev.model || !next.model) && (prev.revision || !next.revision)) return prev;
              return { ...prev, model: prev.model || next.model, revision: prev.revision || next.revision };
            });
          }
        }
      } catch { /* Summary-only events still refresh the session list. */ }
      scheduleCoalescedSessionRefresh();
    });

    es.addEventListener("job_updated", (e: MessageEvent) => {
      try {
        const job: JobRecord = JSON.parse(e.data).data;
        if (!job?.job_id) return;
        if (canonicalQueryKey(jobFiltersRef.current) !== "{}") {
          setRecentJobs((prev) => updateRecentJob(prev, job));
        }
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
          setInspectedJobDetail((prev) => prev?.job_id === job.job_id ? { ...prev, ...job } : job);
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
        setRecentJobs((prev) => prev.filter((job) => job.job_id !== d.job_id));
        if (inspectedRef.current.id === d.job_id) {
          setJobConsoleOpen(false);
          setSelectedJobId(null);
        }
        setBaselineJobId((prev) => (prev === d.job_id ? null : prev));
        setCandidateJobId((prev) => (prev === d.job_id ? null : prev));
        scheduleCoalescedSessionRefresh();
      } catch (_) {}
    });

    return () => {
      if (sessionRefreshTimerRef.current !== null) {
        window.clearTimeout(sessionRefreshTimerRef.current);
      }
      liveRequest.current?.controller.abort();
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
    () => recentJobs.find((j) => j.status === "running") || recentJobs.find((j) => j.status === "queued") || null,
    [recentJobs]
  );

  const inspectedJob = inspectedJobDetail?.job_id === selectedJobId
    ? inspectedJobDetail
    : jobs.find((job) => job.job_id === selectedJobId) ||
      recentJobs.find((job) => job.job_id === selectedJobId) || null;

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

  const choosePreset = (next: LaunchTargetPreset) => {
    presetTouched.current = true;
    if (next.baseUrl.trim().replace(/\/+$/, "") !== launchPreset.baseUrl.trim().replace(/\/+$/, "")) {
      setLaunchForm((prev) => prev.apiKey || prev.customHeaders.length
        ? { ...prev, apiKey: "", customHeaders: [] } : prev);
    }
    if (next.onlineTarget !== MANUAL_TARGET_VALUE) setFocusedTarget(next.onlineTarget);
    setLaunchPreset(next);
  };

  const selectTarget = (label: string) => {
    const target = targets.find((item) => item.label === label);
    if (target) choosePreset(launchTarget(target));
  };

  const handleJumpToBench = (label: string) => {
    selectTarget(label);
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
        setRecentJobs((prev) => prev.filter((job) => job.session_id !== s.session_id));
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
        setRecentJobs((prev) => prev.filter((job) => job.job_id !== j.job_id));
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

  const requestCancelJob = (jobId: string) => {
    const job = jobs.find((item) => item.job_id === jobId) || inspectedJob;
    setConfirmState({
      open: true,
      title: `取消任务「${job?.name || jobId}」？`,
      description: "取消后将停止排队或中断执行，无法继续本次测试。",
      confirmLabel: "确认取消任务",
      action: async () => {
        const updated = await cancelJobById(jobId);
        const update = (prev: JobRecord[]) =>
          prev.map((j) => j.job_id === jobId ? { ...j, ...updated } : j);
        jobsCtrlRef.current?.updateItems(update);
        setRecentJobs(update);
        if (inspectedRef.current.open && inspectedRef.current.id === jobId) {
          setInspectedJobDetail(updated);
        }
      },
    });
  };

  const handleReuseJobConfig = async (jobId: string) => {
    const detail = await fetchJobDetail(jobId);
    const hydrated = hydrateFormFromJob(detail.job_type, detail.effective_params || detail.params);
    presetTouched.current = true;
    setLaunchForm(hydrated);
    setLaunchPreset({
      onlineTarget: MANUAL_TARGET_VALUE,
      baseUrl: detail.base_url && !detail.base_url.startsWith("push://") ? detail.base_url : "",
      model: detail.model || "",
      revision: detail.revision || "",
      sessionName: detail.session_name || "",
    });
    setReusedFromJob(detail);
    setView("launch");
  };

  const navItems: NavItem[] = [
    { id: "monitor", label: "服务监控", icon: Activity, count: targets.length || undefined },
    { id: "launch", label: "发起测试", icon: Play },
    { id: "history", label: "任务与历史", icon: History },
    { id: "compare", label: "版本对比", icon: GitCompareArrows },
    { id: "trend", label: "优化进度", icon: TrendingUp },
  ];

  const workspaceRef = React.useRef<HTMLElement>(null);
  const previousView = React.useRef(view);
  React.useLayoutEffect(() => {
    const title = navItems.find((item) => item.id === view)?.label;
    document.title = `${title} · AI Infra Bench Studio`;
    if (previousView.current !== view) {
      previousView.current = view;
      window.scrollTo({ top: 0, behavior: "instant" });
      workspaceRef.current?.focus({ preventScroll: true });
    }
  }, [view]);

  return (
    <div className="studio-shell">
      <AppHeader
        view={view}
        items={navItems}
        sseState={sseState}
        activeJob={activeJob}
        jobs={recentJobs}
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
        onOpenCliSheet={() => setCliSheetOpen(true)}
      />

      {/* Main Work Canvas */}
      <main id="workspace" className="studio-workspace" tabIndex={-1} ref={workspaceRef}>

        {(sseState === "reconnecting" || sseState === "disconnected") && (
          <div
            role="status"
            className="mb-4 rounded-[10px] border border-[var(--amber)] bg-[var(--amber-soft)] px-4 py-2 text-xs text-[var(--amber)] flex flex-wrap items-center justify-between gap-2"
          >
            <span>{sseState === "reconnecting" ? "正在重新连接，恢复后会自动更新数据。" : "实时连接已断开，可手动同步数据。"}</span>
            <Button variant="secondary" size="sm" onClick={handleRefreshAll}>
              同步数据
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
            onSelectTarget={selectTarget}
            onJumpToBench={handleJumpToBench}
            onRequestDeregister={handleRequestDeregister}
            onRegisterManual={async (url, labels, revision, apiKey, headers) => {
              const result = await registerTarget(url, labels, revision, apiKey, headers);
              const label = result.added?.[0]?.label || result.existing?.[0]?.label;
              const [list] = await Promise.all([loadLiveTargets(), loadSessions("refresh_head").catch(() => {})]);
              const registered = list?.find((item) => item.label === label);
              if (registered) choosePreset(launchTarget(registered));
            }}
            onOpenCliSheet={() => setCliSheetOpen(true)}
            grafanaBaseUrl={grafanaBaseUrl}
          />
        )}

        {view === "launch" && (
          <LaunchView
            targets={targets}
            sessions={sessions}
            jobs={recentJobs}
            platformInfo={info}
            preset={launchPreset}
            onPresetChange={choosePreset}
            form={launchForm}
            onFormChange={setLaunchForm}
            reusedFromJob={reusedFromJob}
            onClearReusedBanner={() => setReusedFromJob(null)}
            onJobCreated={async (job) => {
              setSelectedJobId(job.job_id);
              setRecentJobs((prev) => updateRecentJob(prev, job));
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
            onCancelJob={requestCancelJob}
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
              selectBaseWithJob(sid, null);
            }}
            onSelectAsCand={(sid, sessObj) => {
              rememberSession(sessObj);
              selectCandWithJob(sid, null);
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
            sessionsHasMore={sessionsHasMore || canonicalQueryKey(sessionFilters) !== "{}"}
            sessionsLoading={sessionsLoading}
            sessionsError={sessionsError}
            onReloadSessions={() => loadSessions("replace").catch(() => {})}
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
            onJumpToLaunch={(preset) => {
              if (preset) {
                const session = selectedCandSession || selectedBaseSession;
                const target = targets.find((item) => item.session_id === session?.session_id);
                if (session && target) selectTarget(target.label);
                setLaunchForm((prev) => chooseLaunchPreset(prev, preset));
              }
              setView("launch");
            }}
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
        onRetry={() => loadInspectedJobDetail(selectedJobId)}
        onSelectJob={setSelectedJobId}
        onCancelJob={requestCancelJob}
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
