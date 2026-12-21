import type { LiveTarget, TelemetryPoint } from "../types";
import { serviceStatus } from "./telemetry";

export type MonitorPanelId = "throughput" | "kv_cache" | "queue" | "scheduler_spec";
export type AlertSeverity = "critical" | "warning";

export interface AlertRuleConfig {
  kvCacheWarnPct: number;
  kvCacheCritPct: number;
  waitingQueueWarn: number;
  waitingQueueCrit: number;
  retractedWarn: number;
  heartbeatTimeoutSec: number;
}

export const DEFAULT_ALERT_RULES: AlertRuleConfig = {
  kvCacheWarnPct: 85,
  kvCacheCritPct: 92,
  waitingQueueWarn: 8,
  waitingQueueCrit: 16,
  retractedWarn: 1,
  heartbeatTimeoutSec: 30,
};

export interface TelemetryAlert {
  id: string;
  ruleKey:
    | "unreachable"
    | "heartbeat_timeout"
    | "kv_cache_saturation"
    | "queue_backlog"
    | "retracted_requests";
  severity: AlertSeverity;
  serviceLabel: string;
  panelId: MonitorPanelId;
  title: string;
  metricValueText: string;
  thresholdText: string;
  suggestion: string;
  detectedAtLabel: string;
}

export interface AlertTimelineEvent {
  id: string;
  timeLabel: string;
  severity: AlertSeverity;
  panelId: MonitorPanelId;
  summary: string;
  active: boolean;
}

export interface TargetAlertEvaluation {
  activeAlerts: TelemetryAlert[];
  panelSeverity: Partial<Record<MonitorPanelId, AlertSeverity>>;
  timeline: AlertTimelineEvent[];
  criticalCount: number;
  warningCount: number;
}

export interface AlertAckState {
  status: "acknowledged" | "silenced";
  updatedAt: number;
  silencedUntil?: number;
}

export type AlertStateMap = Record<string, AlertAckState>;

function severityRank(s: AlertSeverity): number {
  return s === "critical" ? 2 : 1;
}

function mergePanelSeverity(
  map: Partial<Record<MonitorPanelId, AlertSeverity>>,
  panelId: MonitorPanelId,
  severity: AlertSeverity
) {
  const prev = map[panelId];
  if (!prev || severityRank(severity) > severityRank(prev)) {
    map[panelId] = severity;
  }
}

export function formatSampleClock(tsSec: number | null | undefined): string {
  if (typeof tsSec !== "number" || !Number.isFinite(tsSec)) return "—";
  const d = new Date(tsSec * 1000);
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

export function evaluateTargetAlerts(
  target: LiveTarget,
  rules: AlertRuleConfig = DEFAULT_ALERT_RULES,
  nowMs: number = Date.now()
): TargetAlertEvaluation {
  const activeAlerts: TelemetryAlert[] = [];
  const panelSeverity: Partial<Record<MonitorPanelId, AlertSeverity>> = {};
  const status = serviceStatus(target, nowMs);
  const series: TelemetryPoint[] = target.series || [];
  const latest: TelemetryPoint | undefined = target.latest || series[series.length - 1];
  const label = target.label;
  const detectedAtLabel = formatSampleClock(latest?.ts ?? target.last_sample_at);

  // 1. Connectivity check
  if (target.inference_reachable === false) {
    activeAlerts.push({
      id: `${label}:unreachable`,
      ruleKey: "unreachable",
      severity: "critical",
      serviceLabel: label,
      panelId: "throughput",
      title: "推理服务入口探活失败",
      metricValueText: "HTTP /health 不可达",
      thresholdText: "期望 200 OK",
      suggestion: "请检查推理进程是否退出、OOM 重启或网络路由是否中断。",
      detectedAtLabel,
    });
  }

  // 2. Heartbeat / telemetry freshness check
  if (status.sampled && status.age != null && status.age > rules.heartbeatTimeoutSec) {
    activeAlerts.push({
      id: `${label}:heartbeat`,
      ruleKey: "heartbeat_timeout",
      severity: "critical",
      serviceLabel: label,
      panelId: "throughput",
      title: "指标采样超时",
      metricValueText: `已静默 ${Math.round(status.age)}s`,
      thresholdText: `> ${rules.heartbeatTimeoutSec}s`,
      suggestion: "请排查 /metrics 抓取连通性或上报进程是否仍在运行。",
      detectedAtLabel,
    });
  }

  if (latest) {
    // 3. KV Cache saturation
    if (latest.kv_cache_pct != null) {
      if (latest.kv_cache_pct >= rules.kvCacheCritPct) {
        activeAlerts.push({
          id: `${label}:kv:crit`,
          ruleKey: "kv_cache_saturation",
          severity: "critical",
          serviceLabel: label,
          panelId: "kv_cache",
          title: "KV Cache 严重饱和（高驱逐风险）",
          metricValueText: `${latest.kv_cache_pct.toFixed(1)}%`,
          thresholdText: `≥ ${rules.kvCacheCritPct}%`,
          suggestion: "可能触发请求抢占与 Prefill 重算，建议限流、启用 FP8 KV Cache 或扩容副本。",
          detectedAtLabel,
        });
      } else if (latest.kv_cache_pct >= rules.kvCacheWarnPct) {
        activeAlerts.push({
          id: `${label}:kv:warn`,
          ruleKey: "kv_cache_saturation",
          severity: "warning",
          serviceLabel: label,
          panelId: "kv_cache",
          title: "KV Cache 占用偏高",
          metricValueText: `${latest.kv_cache_pct.toFixed(1)}%`,
          thresholdText: `≥ ${rules.kvCacheWarnPct}%`,
          suggestion: "关注长上下文请求与前缀缓存命中率，预留显存缓冲防止队列抖动。",
          detectedAtLabel,
        });
      }
    }

    // 4. Waiting queue backlog
    if (latest.waiting_reqs != null) {
      if (latest.waiting_reqs >= rules.waitingQueueCrit) {
        activeAlerts.push({
          id: `${label}:queue:crit`,
          ruleKey: "queue_backlog",
          severity: "critical",
          serviceLabel: label,
          panelId: "queue",
          title: "调度排队严重积压",
          metricValueText: `${latest.waiting_reqs} 请求等待`,
          thresholdText: `≥ ${rules.waitingQueueCrit}`,
          suggestion: "入口并发已超单实例吞吐上限，建议检查路由均衡或扩容副本。",
          detectedAtLabel,
        });
      } else if (latest.waiting_reqs >= rules.waitingQueueWarn) {
        activeAlerts.push({
          id: `${label}:queue:warn`,
          ruleKey: "queue_backlog",
          severity: "warning",
          serviceLabel: label,
          panelId: "queue",
          title: "请求队列出现积压",
          metricValueText: `${latest.waiting_reqs} 请求等待`,
          thresholdText: `≥ ${rules.waitingQueueWarn}`,
          suggestion: "建议核查 Chunked Prefill 步长与 max_running_requests 配置。",
          detectedAtLabel,
        });
      }
    }

    // 5. Retracted / preempted requests
    const retracted = latest.retracted_reqs ?? 0;
    if (rules.retractedWarn > 0 && retracted >= rules.retractedWarn) {
      activeAlerts.push({
        id: `${label}:retracted:warn`,
        ruleKey: "retracted_requests",
        severity: retracted >= rules.retractedWarn * 3 ? "critical" : "warning",
        serviceLabel: label,
        panelId: "scheduler_spec",
        title: "检测到请求被驱逐 (Retracted)",
        metricValueText: `${retracted} 个请求`,
        thresholdText: `≥ ${rules.retractedWarn}`,
        suggestion: "KV Cache 压力已引发驱逐重算，建议降低并发上限或增加显存预算。",
        detectedAtLabel,
      });
    }
  }

  activeAlerts.sort((a, b) => severityRank(b.severity) - severityRank(a.severity));
  for (const alert of activeAlerts) {
    mergePanelSeverity(panelSeverity, alert.panelId, alert.severity);
  }

  // Chronological recent anomaly timeline from current series buffer
  const timeline: AlertTimelineEvent[] = [];
  const lastIdx = series.length - 1;
  for (let i = series.length - 1; i >= 0 && timeline.length < 8; i--) {
    const pt = series[i];
    const timeLabel = formatSampleClock(pt.ts);
    const isLatest = i === lastIdx;
    if (pt.kv_cache_pct != null && pt.kv_cache_pct >= rules.kvCacheWarnPct) {
      const sev: AlertSeverity = pt.kv_cache_pct >= rules.kvCacheCritPct ? "critical" : "warning";
      timeline.push({
        id: `tl-kv-${pt.ts ?? i}`,
        timeLabel,
        severity: sev,
        panelId: "kv_cache",
        summary: `KV Cache 达到 ${pt.kv_cache_pct.toFixed(1)}%（阈值 ${
          sev === "critical" ? rules.kvCacheCritPct : rules.kvCacheWarnPct
        }%）`,
        active: isLatest,
      });
    }
    if (pt.waiting_reqs != null && pt.waiting_reqs >= rules.waitingQueueWarn && timeline.length < 8) {
      const sev: AlertSeverity = pt.waiting_reqs >= rules.waitingQueueCrit ? "critical" : "warning";
      timeline.push({
        id: `tl-q-${pt.ts ?? i}`,
        timeLabel,
        severity: sev,
        panelId: "queue",
        summary: `等待队列增至 ${pt.waiting_reqs} 个（阈值 ${
          sev === "critical" ? rules.waitingQueueCrit : rules.waitingQueueWarn
        }）`,
        active: isLatest,
      });
    }
    if (
      rules.retractedWarn > 0 &&
      pt.retracted_reqs != null &&
      pt.retracted_reqs >= rules.retractedWarn &&
      timeline.length < 8
    ) {
      timeline.push({
        id: `tl-ret-${pt.ts ?? i}`,
        timeLabel,
        severity: pt.retracted_reqs >= rules.retractedWarn * 3 ? "critical" : "warning",
        panelId: "scheduler_spec",
        summary: `出现 ${pt.retracted_reqs} 个被驱逐请求 (retracted_reqs)`,
        active: isLatest,
      });
    }
  }

  return {
    activeAlerts,
    panelSeverity,
    timeline,
    criticalCount: activeAlerts.filter((a) => a.severity === "critical").length,
    warningCount: activeAlerts.filter((a) => a.severity === "warning").length,
  };
}

export function getAlertFingerprint(
  alert: Pick<TelemetryAlert, "serviceLabel" | "ruleKey">
): string {
  return `${alert.serviceLabel}::${alert.ruleKey}`;
}

export function isAlertSilenced(state: AlertAckState | undefined, nowMs: number): boolean {
  if (!state || state.status !== "silenced") return false;
  if (state.silencedUntil !== undefined && nowMs >= state.silencedUntil) return false;
  return true;
}

export function isAlertHandled(state: AlertAckState | undefined, nowMs: number): boolean {
  if (!state) return false;
  if (state.status === "acknowledged") return true;
  return isAlertSilenced(state, nowMs);
}

export interface PartitionedAlerts {
  unhandledAlerts: TelemetryAlert[];
  handledAlerts: Array<{ alert: TelemetryAlert; state: AlertAckState }>;
  unhandledCriticalCount: number;
  unhandledWarningCount: number;
  silencedCount: number;
  acknowledgedCount: number;
}

export function partitionAlertsByState(
  alerts: TelemetryAlert[],
  stateMap: AlertStateMap,
  nowMs: number = Date.now()
): PartitionedAlerts {
  const unhandledAlerts: TelemetryAlert[] = [];
  const handledAlerts: Array<{ alert: TelemetryAlert; state: AlertAckState }> = [];
  let silencedCount = 0;
  let acknowledgedCount = 0;

  for (const alert of alerts) {
    const fp = getAlertFingerprint(alert);
    const st = stateMap[fp];
    if (isAlertHandled(st, nowMs) && st) {
      handledAlerts.push({ alert, state: st });
      if (st.status === "silenced") silencedCount += 1;
      else acknowledgedCount += 1;
    } else {
      unhandledAlerts.push(alert);
    }
  }

  return {
    unhandledAlerts,
    handledAlerts,
    unhandledCriticalCount: unhandledAlerts.filter((a) => a.severity === "critical").length,
    unhandledWarningCount: unhandledAlerts.filter((a) => a.severity === "warning").length,
    silencedCount,
    acknowledgedCount,
  };
}
