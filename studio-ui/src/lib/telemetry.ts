import type { LiveTarget, ServiceSession, TelemetryPoint } from "../types";
import type { LaunchTargetPreset } from "./launchForm";
import { fmtAgeSeconds } from "./utils";

export function serviceInfo(target: LiveTarget) {
  const model = target.model || target.labels?.model || target.server_info?.model || "";
  const revision = target.revision || target.labels?.revision || "";
  const cluster = target.labels?.cluster || target.labels?.env || "";
  return { model, revision, cluster };
}

export function launchTarget(target: LiveTarget): LaunchTargetPreset {
  const { model, revision } = serviceInfo(target);
  return {
    onlineTarget: target.label,
    baseUrl: target.base_url.startsWith("push://") ? "" : target.base_url,
    model,
    revision,
    sessionName: target.session_name || "",
  };
}

export function serviceStatus(target: LiveTarget, now: number) {
  const missingUrl = target.inference_reachable === "missing_url" || target.base_url.startsWith("push://");
  const reachable = target.inference_reachable;
  const inference = missingUrl ? "缺少地址" : reachable === true ? "可达" : reachable === false ? "不可达" : "未探测";
  const tone = missingUrl ? "amber" : reachable === true ? "emerald" : reachable === false ? "crimson" : "text-muted";
  // Measure elapsed time locally, relative to the server-provided age. Client
  // clocks on SSH tunnels can differ from the node clock.
  const elapsed = target.receivedAt != null ? Math.max(0, now - target.receivedAt) / 1000 : 0;
  const age = target.telemetry_age_s != null ? target.telemetry_age_s + elapsed : null;
  const sampled = target.telemetry_freshness !== "none" && Boolean(
    target.last_sample_at || target.telemetry_freshness || target.series?.length ||
    (target.latest && Object.keys(target.latest).length)
  );
  // Kept in sync with TELEMETRY_STALE_SECONDS in registry_server.py.
  const stale = sampled && (target.telemetry_freshness === "stale" || (age != null && age > 30));
  const sample = !sampled ? "无指标" : stale ? "已过期" : age == null ? "已采样" : fmtAgeSeconds(age);
  const attention = missingUrl || reachable === false || stale || !sampled || (target.latest?.kv_cache_pct ?? 0) > 85;
  return { missingUrl, tone, inference, sampled, stale, sample, age, attention };
}

export function appendPoint(target: LiveTarget, point: TelemetryPoint, receivedAt: number): LiveTarget {
  const previous = target.series || [];
  if (point.ts != null && target.last_sample_at != null && point.ts < target.last_sample_at) return target;
  const replaceLast = point.ts != null && previous.at(-1)?.ts === point.ts;
  return {
    ...target,
    latest: point,
    last_sample_at: point.ts ?? target.last_sample_at,
    receivedAt,
    telemetry_age_s: 0,
    telemetry_freshness: "fresh",
    series: [...(replaceLast ? previous.slice(-60, -1) : previous.slice(-59)), point],
  };
}

/** Registration probes can finish while the first live snapshot is still loading. */
export function applySession(target: LiveTarget, session: ServiceSession): LiveTarget {
  if (session.session_id !== target.session_id) return target;
  const server = session.server_info;
  return {
    ...target,
    model: session.model || target.model,
    revision: session.revision || target.revision,
    session_name: session.name || target.session_name,
    hardware_info: session.hardware_info || target.hardware_info,
    server_info: server ? { ...target.server_info, ...server } : target.server_info,
    inference_reachable: target.base_url.startsWith("push://")
      ? "missing_url" : server?.reachable ?? target.inference_reachable,
  };
}

/** Overlay only events received during this HTTP request, never a previous session. */
export class LiveSnapshot {
  readonly sessions = new Map<string, ServiceSession>();
  readonly points = new Map<string, { point: TelemetryPoint; receivedAt: number }>();

  merge(target: LiveTarget, receivedAt: number): LiveTarget {
    const session = target.session_id && this.sessions.get(target.session_id);
    const updated = { ...(session ? applySession(target, session) : target), receivedAt };
    const tick = this.points.get(target.label);
    return tick ? appendPoint(updated, tick.point, tick.receivedAt) : updated;
  }
}
