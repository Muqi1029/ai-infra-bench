import * as React from "react";
import {
  Activity,
  ArrowLeft,
  ExternalLink,
  GitCompareArrows,
  History,
  KeyRound,
  Menu,
  Moon,
  Play,
  RefreshCw,
  ShieldCheck,
  SquareTerminal,
  Sun,
  Terminal,
  TrendingUp,
  X,
} from "lucide-react";
import type { JobRecord } from "../types";
import type { ViewId } from "../lib/urlState";
import { cn, fmtNum } from "../lib/utils";
import { Button } from "./ui/button";

export type AuthScope = "read" | "execute" | "admin" | null;
export type SseConnectionState = "connected" | "reconnecting" | "disconnected" | "connecting";

interface NavItemDef {
  id: ViewId;
  label: string;
  icon: React.ComponentType<{ className?: string; strokeWidth?: number }>;
}

const NAV_ITEMS: NavItemDef[] = [
  { id: "monitor", label: "服务监控", icon: Activity },
  { id: "launch", label: "发起测试", icon: Play },
  { id: "history", label: "任务与历史", icon: History },
  { id: "compare", label: "版本对比", icon: GitCompareArrows },
  { id: "trend", label: "优化进度", icon: TrendingUp },
];

export const VIEW_TITLES: Record<ViewId, string> = {
  home: "工作台概览",
  monitor: "服务监控",
  launch: "发起测试",
  history: "任务与历史",
  compare: "版本对比",
  trend: "优化进度",
};

const CONNECTION_LABELS: Record<SseConnectionState, string> = {
  connected: "实时连接",
  connecting: "正在连接",
  reconnecting: "重连中",
  disconnected: "已断开",
};

export function StudioMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" aria-hidden="true" className={className} fill="none">
      <rect width="32" height="32" rx="9" fill="#1D5FD9" fillOpacity="0.11" />
      <path d="M7.5 21 16 25.5 24.5 21v-3L16 22.5 7.5 18v3Z" fill="#1D5FD9" />
      <path d="M7.5 15.8 16 20.3l8.5-4.5v-3L16 17.3l-8.5-4.5v3Z" fill="#3B82F6" />
      <path d="M7.5 10.8 16 6.3l8.5 4.5L16 15.3l-8.5-4.5Z" fill="#60A5FA" />
    </svg>
  );
}

interface AppShellProps {
  view: ViewId;
  breadcrumbSub?: string;
  canGoBack: boolean;
  backLabel?: string;
  topAction?: React.ReactNode;
  targetsCount: number;
  sseState: SseConnectionState;
  activeJob: JobRecord | null;
  latestJob: JobRecord | null;
  grafanaBaseUrl: string | null;
  authEnabled: boolean;
  authScope: AuthScope;
  dark: boolean;
  workspaceRef?: React.RefObject<HTMLElement | null>;
  onNavigate: (view: ViewId) => void;
  onGoHome: () => void;
  onGoBack: () => void;
  onResetCurrentView: () => void;
  onOpenJobConsole: (jobId: string) => void;
  onOpenCliSheet: () => void;
  onOpenAuthSheet: () => void;
  onToggleTheme: () => void;
  onRefresh: () => Promise<void> | void;
  children: React.ReactNode;
}

export function AppShell({
  view,
  breadcrumbSub,
  canGoBack,
  backLabel,
  topAction,
  targetsCount,
  sseState,
  activeJob,
  latestJob,
  grafanaBaseUrl,
  authEnabled,
  authScope,
  dark,
  workspaceRef,
  onNavigate,
  onGoHome,
  onGoBack,
  onResetCurrentView,
  onOpenJobConsole,
  onOpenCliSheet,
  onOpenAuthSheet,
  onToggleTheme,
  onRefresh,
  children,
}: AppShellProps) {
  const [mobileMenuOpen, setMobileMenuOpen] = React.useState(false);
  const [refreshing, setRefreshing] = React.useState(false);

  const handleRefresh = async () => {
    if (refreshing) return;
    setRefreshing(true);
    try {
      await onRefresh();
    } finally {
      window.setTimeout(() => setRefreshing(false), 320);
    }
  };

  const handleBrandClick = () => {
    onGoHome();
    setMobileMenuOpen(false);
  };

  const featuredJob = activeJob || latestJob;
  const activePct = Math.min(100, Math.max(0, activeJob?.progress?.pct ?? 0));
  const statusLabel =
    sseState === "connected"
      ? `${targetsCount} 节点在线`
      : CONNECTION_LABELS[sseState];

  const navContent = (
    <div className="flex h-full flex-col bg-[var(--sidebar)]">
      {/* Top-Left Brand Lockup -> Returns Home */}
      <div className="flex h-16 items-center justify-between px-4">
        <button
          type="button"
          onClick={handleBrandClick}
          title="返回 AIB Studio 主页"
          aria-label="返回 AIB Studio 主页"
          aria-current={view === "home" ? "page" : undefined}
          className="flex items-center gap-2.5 rounded-[10px] px-2 py-1.5 text-left transition-colors hover:bg-[var(--surface-subtle)] cursor-pointer"
        >
          <StudioMark className="h-7 w-7 shrink-0 rounded-[9px] shadow-[var(--shadow-xs)]" />
          <span className="font-display text-[15px] font-semibold tracking-tight text-[var(--ink)] whitespace-nowrap">
            AIB Studio
          </span>
        </button>
        <button
          type="button"
          onClick={() => setMobileMenuOpen(false)}
          className="lg:hidden rounded-lg p-1.5 text-[var(--ink-muted)] hover:bg-[var(--surface-subtle)] cursor-pointer"
          aria-label="关闭导航菜单"
        >
          <X className="w-5 h-5" aria-hidden="true" />
        </button>
      </div>

      {/* Primary Workspace Navigation */}
      <nav aria-label="主工作区导航" className="flex flex-col gap-1 px-3 py-3">
        {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
          const isActive = view === id;
          const count = id === "monitor" && targetsCount > 0 ? targetsCount : undefined;
          return (
            <button
              key={id}
              type="button"
              aria-current={isActive ? "page" : undefined}
              onClick={() => {
                if (isActive) {
                  onResetCurrentView();
                } else {
                  onNavigate(id);
                }
                setMobileMenuOpen(false);
              }}
              className={cn(
                "flex h-10 items-center gap-3 rounded-[10px] px-3 text-[13.5px] whitespace-nowrap transition-all duration-150 cursor-pointer",
                isActive
                  ? "bg-[var(--surface)] text-[var(--accent)] font-semibold shadow-[var(--shadow-xs)] border border-[var(--accent)]/20"
                  : "border border-transparent text-[var(--ink-secondary)] font-medium hover:bg-[var(--surface-subtle)]/80 hover:text-[var(--ink)]"
              )}
            >
              <Icon
                className={cn(
                  "w-[17px] h-[17px] shrink-0 transition-colors",
                  isActive ? "text-[var(--accent)]" : "text-[var(--ink-muted)]"
                )}
                strokeWidth={isActive ? 2 : 1.75}
                aria-hidden="true"
              />
              <span className="truncate">{label}</span>
              {count !== undefined && (
                <span
                  className={cn(
                    "ml-auto rounded-md px-1.5 py-0.5 font-mono text-[11px] tabular-nums leading-none",
                    isActive
                      ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                      : "bg-[var(--surface-subtle)] text-[var(--ink-muted)]"
                  )}
                >
                  {count}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* Bottom Rail */}
      <div className="mt-auto flex flex-col gap-3 p-3">
        {featuredJob && (
          <button
            type="button"
            onClick={() => {
              onOpenJobConsole(featuredJob.job_id);
              setMobileMenuOpen(false);
            }}
            aria-label={
              activeJob
                ? `打开当前任务日志，进度 ${activePct}%`
                : "打开最近任务日志"
            }
            className="w-full rounded-xl border border-[var(--border)] bg-[var(--surface)] p-3.5 text-left shadow-[var(--shadow-xs)] transition-all hover:shadow-[var(--shadow-card)] cursor-pointer"
          >
            <div className="flex items-center justify-between gap-2 text-xs">
              <span className="inline-flex items-center gap-1.5 font-medium text-[var(--ink)]">
                <SquareTerminal
                  className={cn(
                    "w-3.5 h-3.5",
                    activeJob ? "text-[var(--accent)]" : "text-[var(--ink-muted)]"
                  )}
                  strokeWidth={1.85}
                  aria-hidden="true"
                />
                <span>
                  {activeJob
                    ? activeJob.status === "queued"
                      ? "任务排队中"
                      : "任务运行中"
                    : "最近任务日志"}
                </span>
              </span>
              {activeJob && (
                <span className="font-mono tabular-nums text-[11px] font-medium text-[var(--accent)]">
                  {activePct}%
                </span>
              )}
            </div>
            <p className="mt-1 truncate text-xs text-[var(--ink-muted)]">
              {featuredJob.name || featuredJob.job_type}
            </p>
            {activeJob && (
              <>
                <div className="mt-2.5 h-1 w-full overflow-hidden rounded-full bg-[var(--surface-subtle)]">
                  <div
                    className="h-full rounded-full bg-[var(--accent)] transition-all duration-300"
                    style={{ width: `${activePct}%` }}
                  />
                </div>
                {(activeJob.progress?.stage || activeJob.progress?.live_tps != null) && (
                  <div className="mt-1.5 flex items-center justify-between gap-2 text-[11px] text-[var(--ink-muted)] font-mono tabular-nums">
                    <span className="truncate">{activeJob.progress?.stage || activeJob.job_type}</span>
                    {activeJob.progress?.live_tps != null && (
                      <span className="shrink-0">
                        {fmtNum(activeJob.progress.live_tps, 0)} tok/s
                      </span>
                    )}
                  </div>
                )}
              </>
            )}
          </button>
        )}

        <div className="flex flex-col gap-0.5">
          <button
            type="button"
            onClick={() => {
              onOpenCliSheet();
              setMobileMenuOpen(false);
            }}
            className="flex h-9 items-center gap-2.5 rounded-[10px] px-3 text-xs font-medium text-[var(--ink-secondary)] hover:bg-[var(--surface-subtle)] hover:text-[var(--ink)] transition-colors cursor-pointer"
          >
            <Terminal className="w-4 h-4 text-[var(--ink-muted)]" strokeWidth={1.75} aria-hidden="true" />
            <span>内网接入与 CLI</span>
          </button>
          {grafanaBaseUrl && (
            <a
              href={`${grafanaBaseUrl}/d/sglang-dashboard/sglang-overview?orgId=1&refresh=5s`}
              target="_blank"
              rel="noopener noreferrer"
              className="flex h-9 items-center gap-2.5 rounded-[10px] px-3 text-xs font-medium text-[var(--ink-secondary)] hover:bg-[var(--surface-subtle)] hover:text-[var(--ink)] transition-colors no-underline"
            >
              <ExternalLink className="w-4 h-4 text-[var(--ink-muted)]" strokeWidth={1.75} aria-hidden="true" />
              <span>Grafana 大盘</span>
            </a>
          )}
          <button
            type="button"
            onClick={() => {
              onOpenAuthSheet();
              setMobileMenuOpen(false);
            }}
            className="flex h-9 items-center justify-between rounded-[10px] px-3 text-xs font-medium text-[var(--ink-secondary)] hover:bg-[var(--surface-subtle)] hover:text-[var(--ink)] transition-colors cursor-pointer"
          >
            <span className="inline-flex items-center gap-2.5">
              {!authEnabled || authScope ? (
                <ShieldCheck
                  className={cn(
                    "w-4 h-4",
                    authEnabled ? "text-[var(--nominal)]" : "text-[var(--ink-muted)]"
                  )}
                  strokeWidth={1.75}
                  aria-hidden="true"
                />
              ) : (
                <KeyRound className="w-4 h-4 text-[var(--warning)]" strokeWidth={1.75} aria-hidden="true" />
              )}
              <span>访问鉴权</span>
            </span>
            <span className="font-mono text-[11px] text-[var(--ink-muted)]">
              {!authEnabled ? "免鉴权" : authScope || "未解锁"}
            </span>
          </button>
        </div>

        <div className="border-t border-[var(--border)] pt-3 px-2 flex items-center justify-between gap-2">
          <div
            className="flex items-center gap-2 text-xs text-[var(--ink-muted)] min-w-0"
            role="status"
            title={CONNECTION_LABELS[sseState]}
          >
            <span
              className={cn(
                "inline-block h-1.5 w-1.5 rounded-full shrink-0",
                sseState === "connected"
                  ? "bg-[var(--nominal)]"
                  : sseState === "disconnected"
                  ? "bg-[var(--danger)]"
                  : "bg-[var(--warning)]"
              )}
              aria-hidden="true"
            />
            <span className="truncate">{statusLabel}</span>
          </div>
          <div className="flex items-center gap-1 shrink-0">
            <button
              type="button"
              onClick={() => void handleRefresh()}
              aria-label="立即刷新数据"
              title="立即刷新"
              disabled={refreshing}
              className="flex h-7 w-7 items-center justify-center rounded-lg text-[var(--ink-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--ink)] transition-colors cursor-pointer disabled:opacity-50"
            >
              <RefreshCw
                className={cn("w-3.5 h-3.5", refreshing && "motion-safe:animate-spin")}
                strokeWidth={1.75}
                aria-hidden="true"
              />
            </button>
            <button
              type="button"
              onClick={onToggleTheme}
              title={dark ? "切换到浅色模式" : "切换到深色模式"}
              aria-label={dark ? "切换到浅色模式" : "切换到深色模式"}
              className="flex h-7 w-7 items-center justify-center rounded-lg text-[var(--ink-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--ink)] transition-colors cursor-pointer"
            >
              {dark ? (
                <Sun className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
              ) : (
                <Moon className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
              )}
            </button>
          </div>
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-dvh bg-[var(--canvas)] text-[var(--ink)]">
      <a className="skip-link" href="#workspace">
        跳到工作区
      </a>

      {/* Desktop 248px Porcelain Sidebar */}
      <aside className="hidden lg:block lg:w-[248px] lg:shrink-0 border-r border-[var(--border)] sticky top-0 h-dvh">
        {navContent}
      </aside>

      {/* Mobile Slide-out Drawer */}
      {mobileMenuOpen && (
        <div
          className="fixed inset-0 z-50 flex lg:hidden"
          role="dialog"
          aria-modal="true"
          aria-label="导航菜单"
        >
          <div
            className="fixed inset-0 bg-zinc-950/30 backdrop-blur-[2px]"
            onClick={() => setMobileMenuOpen(false)}
            aria-hidden="true"
          />
          <div className="relative z-10 w-[264px] max-w-[82vw] h-full border-r border-[var(--border)] shadow-[var(--shadow-float)]">
            {navContent}
          </div>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-16 items-center justify-between gap-4 border-b border-[var(--border)] bg-[var(--canvas)]/85 px-5 sm:px-8 lg:px-10 backdrop-blur-md">
          <div className="flex min-w-0 items-center gap-2.5">
            <Button
              variant="ghost"
              size="icon"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="打开导航菜单"
              className="lg:hidden -ml-1.5"
            >
              <Menu className="w-5 h-5" strokeWidth={1.75} aria-hidden="true" />
            </Button>

            <button
              type="button"
              onClick={handleBrandClick}
              aria-label="返回 AIB Studio 主页"
              className="lg:hidden flex items-center rounded-md p-1 hover:bg-[var(--surface-subtle)] cursor-pointer"
            >
              <StudioMark className="h-6 w-6 shrink-0" />
            </button>

            {canGoBack && (
              <Button
                variant="ghost"
                size="sm"
                onClick={onGoBack}
                aria-label={backLabel ? `返回${backLabel}` : "返回上一页"}
                className="min-h-8 px-2 text-xs text-[var(--ink-secondary)] hover:text-[var(--ink)]"
              >
                <ArrowLeft className="w-3.5 h-3.5" aria-hidden="true" />
                <span className="hidden sm:inline">
                  {backLabel ? `返回${backLabel}` : "返回"}
                </span>
              </Button>
            )}

            <nav aria-label="当前位置" className="flex min-w-0 items-center gap-1.5 text-sm">
              <button
                type="button"
                onClick={handleBrandClick}
                title="返回 AIB Studio 主页"
                className="hidden sm:inline-flex items-center rounded-md px-1.5 py-1 text-[var(--ink-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--ink)] transition-colors whitespace-nowrap cursor-pointer"
              >
                AIB Studio
              </button>
              <span className="hidden sm:inline text-[var(--border-strong)]" aria-hidden="true">
                /
              </span>
              <button
                type="button"
                onClick={onResetCurrentView}
                title={`回到「${VIEW_TITLES[view]}」默认视图`}
                className="inline-flex items-center rounded-md px-1.5 py-1 font-display font-semibold text-[var(--ink)] hover:bg-[var(--surface-subtle)] transition-colors whitespace-nowrap cursor-pointer"
              >
                {VIEW_TITLES[view]}
              </button>
              {breadcrumbSub && (
                <>
                  <span className="hidden md:inline text-[var(--border-strong)]" aria-hidden="true">
                    /
                  </span>
                  <span className="hidden md:inline truncate text-xs text-[var(--ink-muted)] max-w-[260px]">
                    {breadcrumbSub}
                  </span>
                </>
              )}
            </nav>
          </div>

          <div className="flex items-center gap-2 shrink-0">{topAction}</div>
        </header>

        <main
          id="workspace"
          tabIndex={-1}
          ref={workspaceRef}
          className="mx-auto w-full max-w-[1360px] flex-1 px-5 py-7 sm:px-8 lg:px-10 lg:py-8 outline-none"
        >
          {children}
        </main>
      </div>
    </div>
  );
}
