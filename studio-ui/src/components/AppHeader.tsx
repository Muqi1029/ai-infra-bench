import * as React from "react";
import {
  ExternalLink, KeyRound, Moon, RefreshCw, ShieldCheck, SquareTerminal, Sun, Terminal, type LucideIcon,
} from "lucide-react";
import type { JobRecord } from "../types";
import type { ViewId } from "../lib/urlState";
import { cn, fmtNum } from "../lib/utils";

export interface NavItem {
  id: ViewId;
  label: string;
  icon: LucideIcon;
  count?: number;
}

interface AppHeaderProps {
  view: ViewId;
  items: NavItem[];
  sseState: "connected" | "reconnecting" | "disconnected" | "connecting";
  activeJob: JobRecord | null;
  jobs: JobRecord[];
  grafanaBaseUrl: string | null;
  renderedDark: boolean;
  authEnabled?: boolean;
  authScope?: "read" | "execute" | "admin" | null;
  onOpenAuth?: () => void;
  onNavigate: (id: ViewId) => void;
  onOpenJob: (jobId: string) => void;
  onRefresh: () => Promise<void>;
  onToggleTheme: () => void;
  onOpenCliSheet: () => void;
}

const connectionLabels = {
  connected: "实时连接",
  connecting: "正在连接",
  reconnecting: "重新连接中",
  disconnected: "连接已断开",
};

export function StudioMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 36 36" aria-hidden="true" className={className} fill="none">
      <path d="M2 25 18 34 34 25v-5L18 29 2 20Z" fill="#4698fa" />
      <path d="M2 17 18 26 34 17v-5L18 21 2 12Z" fill="#72caff" />
      <path d="M3.5 9 18 1l14.5 8L18 17Z" fill="#caeeff" />
      <path d="M10 9h5l2-3 2.5 6L22 9h4" stroke="#16477d" strokeWidth="1.65" strokeLinejoin="round" strokeLinecap="round" />
    </svg>
  );
}

export function AppHeader({
  view, items, sseState, activeJob, jobs, grafanaBaseUrl, renderedDark,
  authEnabled, authScope, onOpenAuth,
  onNavigate, onOpenJob, onRefresh, onToggleTheme, onOpenCliSheet,
}: AppHeaderProps) {
  const [refreshing, setRefreshing] = React.useState(false);
  const refresh = async () => {
    if (refreshing) return;
    setRefreshing(true);
    try {
      await onRefresh();
    } finally {
      setRefreshing(false);
    }
  };
  const job = activeJob || jobs[0];
  const pct = Math.min(100, Math.max(0, activeJob?.progress?.pct ?? 0));
  const status = connectionLabels[sseState];
  const themeLabel = renderedDark ? "切换到浅色" : "切换到深色";
  return (
    <header className="studio-rail">
      <a className="skip-link" href="#workspace">跳到工作区</a>
      <div className="studio-brand" title="AI Infra Bench Studio">
        <StudioMark className="size-8 shrink-0" />
        <span aria-hidden="true">AIB Studio</span>
        <span className="sr-only">AI Infra Bench Studio</span>
      </div>
      <nav aria-label="主工作区导航" className="studio-nav">
        {items.map(({ id, label, icon: Icon, count }) => (
          <button
            key={id}
            type="button"
            aria-current={view === id ? "page" : undefined}
            onClick={() => onNavigate(id)}
          >
            <Icon aria-hidden="true" />
            <span>{label}</span>
            {count != null && <span className="nav-count tabular-nums">{count}</span>}
          </button>
        ))}
      </nav>

      <div className="studio-tools">
        {job && (
          <button
            type="button"
            className={cn("rail-job", activeJob && "rail-job-active")}
            onClick={() => onOpenJob(job.job_id)}
            title={activeJob ? "打开当前任务日志" : "打开最近任务日志"}
            aria-label={activeJob ? "打开当前任务日志，进度 " + pct + "%" : "打开最近任务日志"}
          >
            <span className="flex items-center gap-2">
              <SquareTerminal aria-hidden="true" />
              <span className="hidden lg:inline">
                {activeJob ? (job.status === "queued" ? "任务排队中" : "任务运行中") : "最近任务日志"}
              </span>
              {activeJob && <span className="tabular-nums lg:ml-auto">{pct}%</span>}
            </span>
            {activeJob && (
              <span className="hidden lg:block">
                <span className="job-track"><span style={{ width: pct + "%" }} /></span>
                <span className="flex gap-1.5 text-xs text-[var(--rail-muted)]">
                  <span className="min-w-0 truncate">{job.name || job.job_type}</span>
                  {job.progress?.live_tps != null && (
                    <span className="ml-auto shrink-0 tabular-nums">{fmtNum(job.progress.live_tps, 1)} tok/s</span>
                  )}
                </span>
              </span>
            )}
          </button>
        )}
        {authEnabled && onOpenAuth && (
          <button
            type="button"
            onClick={onOpenAuth}
            title={authScope ? `已解锁权限 (${authScope})，点击管理令牌` : "输入 Studio 访问令牌以解锁操作"}
            aria-label={authScope ? `已解锁权限 (${authScope})，管理令牌` : "输入访问令牌"}
            className={authScope ? "!text-[#49d8ac]" : "!text-[#f6bc5d]"}
          >
            {authScope ? <ShieldCheck aria-hidden="true" /> : <KeyRound aria-hidden="true" />}
            <span className="hidden lg:inline">
              {authScope ? `已解锁 (${authScope})` : "令牌解锁"}
            </span>
          </button>
        )}
        <button type="button" onClick={onOpenCliSheet} title="自动注册命令与平台信息" className="rail-link">
          <Terminal aria-hidden="true" /><span>接入命令</span>
        </button>
        {grafanaBaseUrl && (
          <a href={`${grafanaBaseUrl}/d/sglang-dashboard/sglang-overview?orgId=1&refresh=5s`}
            target="_blank" rel="noopener noreferrer" className="rail-link" title="Grafana 监控大盘">
            <ExternalLink aria-hidden="true" /><span>Grafana</span>
          </a>
        )}
        <div className="rail-footer">
          <span className="rail-connection" title={status} role="status">
            <span className="connection-dot" data-connection={sseState} aria-hidden="true" />
            <span className="max-lg:sr-only">{status}</span>
          </span>
          <button type="button" onClick={refresh} title="刷新数据" aria-label="刷新数据"
            disabled={refreshing} aria-busy={refreshing}>
            <RefreshCw className={refreshing ? "motion-safe:animate-spin" : ""} aria-hidden="true" />
          </button>
          <button type="button" onClick={onToggleTheme} title={themeLabel} aria-label={themeLabel}>
            {renderedDark ? <Sun aria-hidden="true" /> : <Moon aria-hidden="true" />}
          </button>
        </div>
      </div>
    </header>
  );
}
