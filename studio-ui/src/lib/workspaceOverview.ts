import type { JobRecord, LiveTarget, ServiceSession } from "../types";
import { serviceInfo, serviceStatus } from "./telemetry";

export interface WorkspaceOverviewStats {
  onlineServices: number;
  clusterCount: number;
  attentionCount: number;
  totalThroughputTps: number;
  avgKvCachePct: number;
  totalRunningReqs: number;
  runningJobs: number;
  totalJobs: number;
  activeSessions: number;
  baselineRevision: string | null;
  latestRevision: string | null;
  peakThroughputTps: number | null;
  throughputGainPct: number | null;
}

/**
 * Computes cross-workspace summary metrics for HomeView from real backend records.
 */
export function computeWorkspaceOverview(
  targets: LiveTarget[],
  sessions: ServiceSession[],
  jobs: JobRecord[],
  nowMs: number = Date.now()
): WorkspaceOverviewStats {
  const clusterSet = new Set<string>();
  let attentionCount = 0;
  let totalThroughputTps = 0;
  let kvCacheSum = 0;
  let kvSamples = 0;
  let totalRunningReqs = 0;

  for (const target of targets) {
    const info = serviceInfo(target);
    if (info.cluster) clusterSet.add(info.cluster);
    const status = serviceStatus(target, nowMs);
    if (status.attention) {
      attentionCount += 1;
    }
    const latest = target.latest || target.series?.[target.series.length - 1];
    if (latest) {
      if (typeof latest.gen_throughput_tps === "number" && Number.isFinite(latest.gen_throughput_tps)) {
        totalThroughputTps += latest.gen_throughput_tps;
      }
      if (typeof latest.kv_cache_pct === "number" && Number.isFinite(latest.kv_cache_pct)) {
        kvCacheSum += latest.kv_cache_pct;
        kvSamples += 1;
      }
      if (typeof latest.running_reqs === "number" && Number.isFinite(latest.running_reqs)) {
        totalRunningReqs += latest.running_reqs;
      }
    }
  }

  const avgKvCachePct = kvSamples > 0 ? kvCacheSum / kvSamples : 0;
  const runningJobs = jobs.filter(
    (j) => j.status === "running" || j.status === "queued"
  ).length;

  const activeSessions = sessions
    .filter((s) => !s.archived)
    .sort((a, b) => (a.started_at || 0) - (b.started_at || 0));

  const baselineSession =
    activeSessions.find((s) => s.is_baseline) ||
    activeSessions.find((s) => (s.peak_output_tps ?? 0) > 0) ||
    activeSessions[0] ||
    null;

  const sameModelWithPeak = baselineSession?.model
    ? activeSessions.filter(
        (s) => s.model === baselineSession.model && (s.peak_output_tps ?? 0) > 0
      )
    : activeSessions.filter((s) => (s.peak_output_tps ?? 0) > 0);

  const latestSession =
    sameModelWithPeak[sameModelWithPeak.length - 1] ||
    activeSessions[activeSessions.length - 1] ||
    null;

  const peakThroughputTps =
    typeof latestSession?.peak_output_tps === "number" &&
    Number.isFinite(latestSession.peak_output_tps)
      ? latestSession.peak_output_tps
      : null;

  let throughputGainPct: number | null = null;
  if (
    baselineSession &&
    latestSession &&
    baselineSession.session_id !== latestSession.session_id &&
    typeof baselineSession.peak_output_tps === "number" &&
    baselineSession.peak_output_tps > 0 &&
    typeof latestSession.peak_output_tps === "number" &&
    Number.isFinite(latestSession.peak_output_tps)
  ) {
    throughputGainPct =
      ((latestSession.peak_output_tps - baselineSession.peak_output_tps) /
        baselineSession.peak_output_tps) *
      100;
  }

  return {
    onlineServices: targets.length,
    clusterCount: clusterSet.size,
    attentionCount,
    totalThroughputTps,
    avgKvCachePct,
    totalRunningReqs,
    runningJobs,
    totalJobs: jobs.length,
    activeSessions: activeSessions.length,
    baselineRevision: baselineSession?.revision || baselineSession?.name || null,
    latestRevision: latestSession?.revision || latestSession?.name || null,
    peakThroughputTps,
    throughputGainPct,
  };
}
