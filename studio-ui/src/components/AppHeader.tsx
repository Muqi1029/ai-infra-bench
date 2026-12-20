import * as React from "react";
import { ExternalLink, Gauge, KeyRound, Moon, RefreshCw, ShieldCheck, Sun, Terminal } from "lucide-react";
import type { JobRecord } from "../types";
import type { ViewId } from "../lib/urlState";
import { cn, fmtNum } from "../lib/utils";

export interface NavItem {
  id: ViewId;
  label: string;
  icon: React.ComponentType<any>;
  count?: number;
}

interface AppHeaderProps {
  view: ViewId;
  items: NavItem[];
  sseState: "connected" | "reconnecting" | "disconnected";
  activeJob: JobRecord | null;
  jobs: JobRecord[];
  grafanaBaseUrl: string | null;
  renderedDark: boolean;
  authEnabled?: boolean;
  authScope?: "read" | "execute" | "admin" | null;
  onOpenAuth?: () => void;
  onNavigate: (id: ViewId) => void;
  onOpenJob: (jobId: string) => void;
  onRefresh: () => void;
  onToggleTheme: () => void;
}

const iconButton =
  "inline-flex h-8 w-8 items-center justify-center rounded-[8px] border-0 bg-transparent text-[var(--text-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--text)] cursor-pointer transition-colors";

export function AppHeader({
  view,
  items,
  sseState,
  activeJob,
  jobs,
  grafanaBaseUrl,
  renderedDark,
  authEnabled,
  authScope,
  onOpenAuth,
  onNavigate,
  onOpenJob,
  onRefresh,
  onToggleTheme,
}: AppHeaderProps) {
  const sseLabel =
    sseState === "connected" ? "实时在线" : sseState === "reconnecting" ? "断线重连中" : "已断开";
  const sseColor =
    sseState === "connected"
      ? "bg-[var(--emerald)]"
      : sseState === "reconnecting"
      ? "bg-[var(--amber)]"
      : "bg-[var(--crimson)]";

  return (
    <header className="sticky top-0 z-30 border-b border-[var(--border)] bg-[var(--surface)]/90 backdrop-blur">
      <div className="mx-auto flex h-14 w-full max-w-[1480px] items-center gap-3 px-4 sm:px-6">
        {/* Brand */}
        <div className="flex shrink-0 items-center gap-2">
          <span className="flex h-7 w-7 items-center justify-center rounded-[8px] bg-[var(--brand)] text-[var(--brand-fg)]">
            <Gauge className="h-4 w-4" strokeWidth={2.2} aria-hidden="true" />
          </span>
          <span className="hidden text-sm font-bold tracking-tight md:block">
            AI Infra Bench Studio
          </span>
        </div>

        {/* Primary tabs */}
        <nav aria-label="主工作区导航" className="flex min-w-0 flex-1 items-stretch gap-0.5 overflow-x-auto">
          {items.map((item) => {
            const Icon = item.icon;
            const active = view === item.id;
            return (
              <button
                key={item.id}
                type="button"
                aria-current={active ? "page" : undefined}
                onClick={() => onNavigate(item.id)}
                className={cn(
                  "relative inline-flex shrink-0 cursor-pointer items-center gap-1.5 border-0 bg-transparent px-3 text-[13px] font-medium transition-colors",
                  active
                    ? "text-[var(--text)]"
                    : "text-[var(--text-muted)] hover:text-[var(--text)]"
                )}
              >
                <Icon
                  className={cn(
                    "h-3.5 w-3.5",
                    active ? "text-[var(--brand)]" : ""
                  )}
                  strokeWidth={1.75}
                  aria-hidden="true"
                />
                <span>{item.label}</span>
                {item.count != null && (
                  <span
                    className={cn(
                      "tabular-mono text-[11px]",
                      active ? "text-[var(--brand)]" : "text-[var(--text-muted)]"
                    )}
                  >
                    {item.count}
                  </span>
                )}
                {active && (
                  <span
                    aria-hidden="true"
                    className="absolute inset-x-2 bottom-0 h-[2px] rounded-t-full bg-[var(--brand)]"
                  />
                )}
              </button>
            );
          })}
        </nav>

        {/* Status, active job & utility controls */}
        <div className="flex shrink-0 items-center gap-1.5">
          <span className="inline-flex items-center gap-1.5 text-xs text-[var(--text-muted)]">
            <span
              className={cn(
                "inline-block h-1.5 w-1.5 rounded-full",
                sseColor,
                sseState === "connected" && "sse-live-dot"
              )}
              aria-hidden="true"
            />
            <span className="hidden lg:inline">{sseLabel}</span>
          </span>

          {activeJob ? (
            <button
              type="button"
              onClick={() => onOpenJob(activeJob.job_id)}
              title="打开任务实时控制台"
              className="inline-flex cursor-pointer items-center gap-2 rounded-[8px] border border-[var(--brand)]/30 bg-[var(--brand-soft)] px-2.5 py-1 text-xs font-semibold text-[var(--brand)] transition-opacity hover:opacity-90"
            >
              <span className="inline-flex items-center gap-1">
                <Terminal className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />
                <span className="tabular-mono">{activeJob.progress?.pct ?? 0}%</span>
              </span>
              {activeJob.progress?.live_tps != null && (
                <span className="hidden tabular-mono sm:inline">
                  {fmtNum(activeJob.progress.live_tps, 1)} tok/s
                </span>
              )}
            </button>
          ) : jobs.length > 0 ? (
            <button
              type="button"
              onClick={() => onOpenJob(jobs[0].job_id)}
              title="最近任务日志"
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-[8px] border-0 bg-transparent px-2 py-1 text-xs text-[var(--text-muted)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--text)]"
            >
              <Terminal className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />
              <span className="hidden md:inline">最近任务</span>
            </button>
          ) : null}

          {authEnabled && onOpenAuth && (
            <button
              type="button"
              onClick={onOpenAuth}
              title={authScope ? `已解锁权限 (${authScope})，点击管理令牌` : "输入 Studio 访问令牌以解锁操作"}
              className={cn(
                "inline-flex cursor-pointer items-center gap-1.5 rounded-[8px] border px-2 py-1 text-xs font-medium transition-colors",
                authScope
                  ? "border-[var(--emerald)]/35 bg-[var(--emerald-soft)] text-[var(--emerald)]"
                  : "border-[var(--amber)]/50 bg-[var(--amber-soft)] text-[var(--amber)]"
              )}
            >
              {authScope ? (
                <ShieldCheck className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />
              ) : (
                <KeyRound className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />
              )}
              <span className="hidden sm:inline">
                {authScope ? `已解锁 (${authScope})` : "令牌解锁"}
              </span>
            </button>
          )}

          {grafanaBaseUrl && (
            <a
              href={`${grafanaBaseUrl}/d/sglang-dashboard/sglang-overview?orgId=1&refresh=5s`}
              target="_blank"
              rel="noopener noreferrer"
              title="Grafana 监控大盘"
              aria-label="Grafana 监控大盘"
              className={iconButton}
            >
              <ExternalLink className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />
            </a>
          )}

          <button
            type="button"
            onClick={onRefresh}
            title="刷新数据"
            aria-label="刷新数据"
            className={iconButton}
          >
            <RefreshCw className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />
          </button>

          <button
            type="button"
            onClick={onToggleTheme}
            title={renderedDark ? "切换到浅色" : "切换到深色"}
            aria-label="切换明暗主题"
            className={iconButton}
          >
            {renderedDark ? (
              <Sun className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />
            ) : (
              <Moon className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />
            )}
          </button>
        </div>
      </div>
    </header>
  );
}
