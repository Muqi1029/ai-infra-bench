import * as React from "react";
import type { CompareResponse, CompareRules, CompareStat, ServiceSession } from "../types";
import { fetchCompare } from "./api";
import {
  normalizeCompareRules,
  parseStudioUrl,
  serializeStudioUrl,
  type CompareTabId,
  type HistoryTabId,
  type StudioUrlState,
  type ViewId,
} from "./urlState";
import { ApiError } from "./utils";

interface UseCompareStateOptions {
  initialUrl: StudioUrlState;
  sessions: ServiceSession[];
  view: ViewId;
  compareTab: CompareTabId;
  historyTab: HistoryTabId;
  jobConsoleOpen: boolean;
  selectedJobId: string | null;
  urlEvalId: string | null;
  urlEvalChange: string | null;
  onPopNavigation: (parsed: StudioUrlState) => void;
  onHistoryPush?: (nextUrl: string) => void;
}

/**
 * Centralized Compare state, race-condition-safe `/api/compare` fetching, and URL sync (R07 + R12).
 *
 * Separates:
 * - `workloadScope` (`workload` URL param): sent to `/api/compare` and `/api/compare/export` to scope the comparison & verdict.
 * - `highlightedLoadKey` (`load_key` URL param): purely highlights one row in the UI without changing overall verdict.
 */
export function useCompareState({
  initialUrl,
  sessions,
  view,
  compareTab,
  historyTab,
  jobConsoleOpen,
  selectedJobId,
  urlEvalId,
  urlEvalChange,
  onPopNavigation,
  onHistoryPush,
}: UseCompareStateOptions) {
  const [baseSessionId, setBaseSessionId] = React.useState<string | null>(initialUrl.base);
  const [candSessionId, setCandSessionId] = React.useState<string | null>(initialUrl.candidate);
  const [baselineJobId, setBaselineJobId] = React.useState<string | null>(initialUrl.baseJob);
  const [candidateJobId, setCandidateJobId] = React.useState<string | null>(initialUrl.candJob);
  const [workloadScope, setWorkloadScope] = React.useState<string | null>(initialUrl.workload);
  const [highlightedLoadKey, setHighlightedLoadKey] = React.useState<string | null>(
    initialUrl.loadKey
  );
  const [compareStat, setCompareStat] = React.useState<CompareStat>(initialUrl.stat);
  const [compareRules, setCompareRulesState] = React.useState<CompareRules>(() =>
    normalizeCompareRules(initialUrl.rules)
  );

  const [compareData, setCompareData] = React.useState<CompareResponse | null>(null);
  const [compareLoading, setCompareLoading] = React.useState(false);
  const [compareError, setCompareError] = React.useState<string | null>(null);
  const [missingRecordNotice, setMissingRecordNotice] = React.useState<string | null>(null);

  const baseSessionIdRef = React.useRef(baseSessionId);
  baseSessionIdRef.current = baseSessionId;
  const candSessionIdRef = React.useRef(candSessionId);
  candSessionIdRef.current = candSessionId;

  const urlSpecifiedIdsRef = React.useRef({
    base: Boolean(initialUrl.base),
    cand: Boolean(initialUrl.candidate),
  });
  const hasAutoInitializedRef = React.useRef(false);
  const isHandlingPopRef = React.useRef(false);
  const hasSyncedOnceRef = React.useRef(false);
  const prevNavKeyRef = React.useRef<string>("");
  const onHistoryPushRef = React.useRef(onHistoryPush);
  onHistoryPushRef.current = onHistoryPush;

  const setCompareRules = React.useCallback((next: CompareRules) => {
    setCompareRulesState(normalizeCompareRules(next));
  }, []);

  const clearCompareRules = React.useCallback(() => {
    setCompareRulesState({});
  }, []);

  // Reconcile default A/B selection ONLY once on initial sessions load when not pinned by URL or cancelled by user!
  React.useEffect(() => {
    if (!sessions.length || hasAutoInitializedRef.current) {
      return;
    }
    hasAutoInitializedRef.current = true;
    const pinned = sessions.find((s) => s.is_baseline);
    const defaultBase = (pinned || sessions[sessions.length - 1]).session_id;

    if (!urlSpecifiedIdsRef.current.base) {
      setBaseSessionId((prev) => prev || defaultBase);
    }
    if (!urlSpecifiedIdsRef.current.cand) {
      setCandSessionId((prev) => {
        if (prev) return prev;
        const withDataDiff = sessions.find(
          (s) => (s.bench_count > 0 || s.eval_count > 0) && s.session_id !== defaultBase
        );
        const withDataAny = sessions.find((s) => s.bench_count > 0 || s.eval_count > 0);
        return (withDataDiff || withDataAny || sessions[0]).session_id;
      });
    }
  }, [sessions]);

  // Race-condition-safe `/api/compare` loader
  const compareSeqRef = React.useRef(0);
  const compareAbortRef = React.useRef<AbortController | null>(null);

  const rulesKey = React.useMemo(() => JSON.stringify(compareRules), [compareRules]);

  const refreshCompare = React.useCallback(
    async (overrides?: {
      baseId?: string | null;
      candId?: string | null;
      baseJob?: string | null;
      candJob?: string | null;
      workload?: string | null;
      stat?: CompareStat;
      rules?: CompareRules;
    }) => {
      const bId = overrides && "baseId" in overrides ? overrides.baseId ?? null : baseSessionId;
      const cId = overrides && "candId" in overrides ? overrides.candId ?? null : candSessionId;
      const bJob = overrides && "baseJob" in overrides ? overrides.baseJob ?? null : baselineJobId;
      const cJob = overrides && "candJob" in overrides ? overrides.candJob ?? null : candidateJobId;
      const wl = overrides && "workload" in overrides ? overrides.workload ?? null : workloadScope;
      const st = overrides?.stat ?? compareStat;
      const rl = overrides?.rules ?? compareRules;

      if (!bId && !cId) {
        setCompareData(null);
        setCompareError(null);
        setMissingRecordNotice(null);
        return;
      }
      const effBase = bId || cId!;
      const effCand = cId || bId!;
      const effBaseJob = bId ? bJob : cJob;
      const effCandJob = cId ? cJob : null;

      compareAbortRef.current?.abort();
      const ctrl = new AbortController();
      compareAbortRef.current = ctrl;
      const seq = ++compareSeqRef.current;

      setCompareLoading(true);
      setCompareError(null);
      setMissingRecordNotice(null);
      try {
        const data = await fetchCompare(
          {
            baseId: effBase,
            candId: effCand,
            baselineJobId: effBaseJob,
            candidateJobId: effCandJob,
            workload: wl,
            stat: st,
            rules: rl,
            view: "summary",
          },
          ctrl.signal
        );
        if (seq !== compareSeqRef.current) return;
        setCompareData(data);
      } catch (err: any) {
        if (err?.name === "AbortError") return;
        if (seq !== compareSeqRef.current) return;
        if (err instanceof ApiError && err.status === 404) {
          setCompareData(null);
          setMissingRecordNotice(err.message);
        } else {
          setCompareError(err?.message || "加载版本对比失败");
        }
      } finally {
        if (seq === compareSeqRef.current) {
          setCompareLoading(false);
        }
      }
    },
    [baseSessionId, candSessionId, baselineJobId, candidateJobId, workloadScope, compareStat, rulesKey]
  );

  React.useEffect(() => {
    refreshCompare();
  }, [refreshCompare]);

  const navKey = React.useMemo(
    () =>
      JSON.stringify([
        view,
        compareTab,
        historyTab,
        jobConsoleOpen ? selectedJobId : null,
        baseSessionId,
        candSessionId,
        baselineJobId,
        candidateJobId,
        urlEvalId,
      ]),
    [
      view,
      compareTab,
      historyTab,
      jobConsoleOpen,
      selectedJobId,
      baseSessionId,
      candSessionId,
      baselineJobId,
      candidateJobId,
      urlEvalId,
    ]
  );

  // Keep browser URL bar in 100% sync & push history entries on real navigation transitions (R07)
  React.useEffect(() => {
    const nextUrl = serializeStudioUrl({
      view,
      compareTab,
      historyTab,
      base: baseSessionId,
      candidate: candSessionId,
      baseJob: baselineJobId,
      candJob: candidateJobId,
      workload: workloadScope,
      loadKey: highlightedLoadKey,
      stat: compareStat,
      rules: compareRules,
      job: jobConsoleOpen ? selectedJobId : null,
      evalId: urlEvalId,
      change: urlEvalChange,
    });
    const currentUrl = window.location.pathname + window.location.search;
    if (!hasSyncedOnceRef.current) {
      hasSyncedOnceRef.current = true;
      prevNavKeyRef.current = navKey;
      if (currentUrl !== nextUrl) {
        window.history.replaceState(null, "", nextUrl);
      }
      return;
    }
    if (isHandlingPopRef.current) {
      isHandlingPopRef.current = false;
      prevNavKeyRef.current = navKey;
      return;
    }
    const structuralChanged = prevNavKeyRef.current !== navKey;
    prevNavKeyRef.current = navKey;
    if (currentUrl !== nextUrl) {
      if (structuralChanged) {
        window.history.pushState(null, "", nextUrl);
        onHistoryPushRef.current?.(nextUrl);
      } else {
        window.history.replaceState(null, "", nextUrl);
      }
    }
  }, [
    view,
    compareTab,
    historyTab,
    baseSessionId,
    candSessionId,
    baselineJobId,
    candidateJobId,
    workloadScope,
    highlightedLoadKey,
    compareStat,
    rulesKey,
    jobConsoleOpen,
    selectedJobId,
    urlEvalId,
    urlEvalChange,
    navKey,
  ]);

  // Handle browser back/forward navigation cleanly
  const onPopRef = React.useRef(onPopNavigation);
  onPopRef.current = onPopNavigation;
  React.useEffect(() => {
    const onPop = () => {
      isHandlingPopRef.current = true;
      hasAutoInitializedRef.current = true;
      const parsed = parseStudioUrl();
      setBaseSessionId(parsed.base);
      setCandSessionId(parsed.candidate);
      setBaselineJobId(parsed.baseJob);
      setCandidateJobId(parsed.candJob);
      setWorkloadScope(parsed.workload);
      setHighlightedLoadKey(parsed.loadKey);
      setCompareStat(parsed.stat);
      setCompareRulesState(normalizeCompareRules(parsed.rules));
      onPopRef.current(parsed);
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const selectBase = React.useCallback((id: string | null) => {
    hasAutoInitializedRef.current = true;
    urlSpecifiedIdsRef.current.base = false;
    if (baseSessionIdRef.current !== id) {
      setBaselineJobId(null);
    }
    setBaseSessionId(id);
    setMissingRecordNotice(null);
  }, []);

  const selectCand = React.useCallback((id: string | null) => {
    hasAutoInitializedRef.current = true;
    urlSpecifiedIdsRef.current.cand = false;
    if (candSessionIdRef.current !== id) {
      setCandidateJobId(null);
    }
    setCandSessionId(id);
    setMissingRecordNotice(null);
  }, []);

  const clearBase = React.useCallback(() => {
    hasAutoInitializedRef.current = true;
    urlSpecifiedIdsRef.current.base = true;
    setBaseSessionId(null);
    setBaselineJobId(null);
    setMissingRecordNotice(null);
  }, []);

  const clearCand = React.useCallback(() => {
    hasAutoInitializedRef.current = true;
    urlSpecifiedIdsRef.current.cand = true;
    setCandSessionId(null);
    setCandidateJobId(null);
    setMissingRecordNotice(null);
  }, []);

  const clearComparePair = React.useCallback(() => {
    hasAutoInitializedRef.current = true;
    urlSpecifiedIdsRef.current.base = true;
    urlSpecifiedIdsRef.current.cand = true;
    setBaseSessionId(null);
    setCandSessionId(null);
    setBaselineJobId(null);
    setCandidateJobId(null);
    setMissingRecordNotice(null);
  }, []);

  const selectBaseWithJob = React.useCallback((sid: string, jid: string | null) => {
    hasAutoInitializedRef.current = true;
    urlSpecifiedIdsRef.current.base = false;
    setBaseSessionId(sid);
    setBaselineJobId(jid);
    setMissingRecordNotice(null);
  }, []);

  const selectCandWithJob = React.useCallback((sid: string, jid: string | null) => {
    hasAutoInitializedRef.current = true;
    urlSpecifiedIdsRef.current.cand = false;
    setCandSessionId(sid);
    setCandidateJobId(jid);
    setMissingRecordNotice(null);
  }, []);

  const swapSessions = React.useCallback(() => {
    if (!baseSessionId || !candSessionId) return;
    hasAutoInitializedRef.current = true;
    setBaseSessionId(candSessionId);
    setCandSessionId(baseSessionId);
    setBaselineJobId(candidateJobId);
    setCandidateJobId(baselineJobId);
  }, [baseSessionId, candSessionId, baselineJobId, candidateJobId]);

  const selectJobs = React.useCallback((bJob: string | null, cJob: string | null) => {
    hasAutoInitializedRef.current = true;
    setBaselineJobId(bJob);
    setCandidateJobId(cJob);
  }, []);

  return {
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
    clearComparePair,
    selectBaseWithJob,
    selectCandWithJob,
    swapSessions,
    selectJobs,
  };
}
