import * as React from "react";
import {
  Activity,
  ArrowUpRight,
  GitCompareArrows,
  History,
  Play,
  TrendingUp,
} from "lucide-react";
import type { JobRecord, LiveTarget, ServiceSession } from "../types";
import type { ViewId } from "../lib/urlState";
import { cn, fmtNum } from "../lib/utils";
import { computeWorkspaceOverview } from "../lib/workspaceOverview";

interface HomeViewProps {
  targets: LiveTarget[];
  sessions: ServiceSession[];
  jobs: JobRecord[];
  baseSessionId: string | null;
  candSessionId: string | null;
  onNavigate: (view: ViewId) => void;
}

interface ModuleCardConfig {
  id: ViewId;
  title: string;
  description: string;
  statText: string;
  icon: React.ComponentType<{ className?: string; strokeWidth?: number }>;
}

export function HomeView({
  targets,
  sessions,
  jobs,
  baseSessionId,
  candSessionId,
  onNavigate,
}: HomeViewProps) {
  const overview = React.useMemo(
    () => computeWorkspaceOverview(targets, sessions, jobs),
    [targets, sessions, jobs]
  );

  const baseSess = baseSessionId
    ? sessions.find((s) => s.session_id === baseSessionId)
    : undefined;
  const candSess = candSessionId
    ? sessions.find((s) => s.session_id === candSessionId)
    : undefined;

  const baseRev = baseSess?.revision || baseSess?.name;
  const candRev = candSess?.revision || candSess?.name;

  const moduleCards: ModuleCardConfig[] = [
    {
      id: "launch",
      title: "发起测试",
      description: "编排阶梯并发压测、SLO 探索、数据集准确率与 Badcase 回归验证。",
      statText:
        overview.onlineServices > 0
          ? `${overview.onlineServices} 个在线节点就绪`
          : "支持手动输入端点或导入 YAML",
      icon: Play,
    },
    {
      id: "compare",
      title: "版本对比",
      description: "双版本对照完整性能指标、CLI 汇总表、样本级 Diff 与发布门禁裁决。",
      statText:
        baseRev && candRev
          ? `${baseRev} vs ${candRev}`
          : `${overview.activeSessions} 个可选版本`,
      icon: GitCompareArrows,
    },
    {
      id: "monitor",
      title: "服务监控",
      description: "接入 SGLang / vLLM 推理服务，实时遥测曲线、异常检测与告警静默。",
      statText:
        overview.attentionCount > 0
          ? `${overview.onlineServices} 服务 · ${overview.attentionCount} 需关注`
          : `${overview.onlineServices} 服务在线${overview.clusterCount > 0 ? ` · ${overview.clusterCount} 集群` : ""}`,
      icon: Activity,
    },
    {
      id: "history",
      title: "任务与历史",
      description: "查看实时压测日志、CLI 表格与模型版本台账，支持一键复用与导入 JSONL。",
      statText:
        overview.runningJobs > 0
          ? `${overview.runningJobs} 运行中 · 共 ${overview.totalJobs} 任务`
          : `${overview.totalJobs} 任务 · ${overview.activeSessions} 版本`,
      icon: History,
    },
    {
      id: "trend",
      title: "优化进度",
      description: "沿版本演进时间线追踪吞吐提升、延迟下降与百万 Token 推理成本。",
      statText:
        overview.throughputGainPct !== null
          ? `相对基线吞吐 ${overview.throughputGainPct >= 0 ? "+" : ""}${fmtNum(overview.throughputGainPct, 1)}%`
          : `${overview.activeSessions} 个版本记录`,
      icon: TrendingUp,
    },
  ];

  return (
    <div className="flex flex-col gap-9">
      {/* Unboxed Architectural Header */}
      <header className="pt-1">
        <p className="text-xs font-medium tracking-wide text-[var(--accent)]">
          AIB Studio · 大模型推理评测工作台
        </p>
        <h1 className="mt-2 font-display text-[26px] sm:text-[30px] font-semibold tracking-[-0.025em] text-[var(--ink)] leading-tight">
          性能压测、实时监控与版本验证
        </h1>
        <p className="mt-2.5 max-w-2xl text-[14.5px] leading-relaxed text-[var(--ink-secondary)]">
          统一管理推理服务监控、阶梯并发性能压测、样本级回归 Diff 与多版本优化趋势复盘。
        </p>
      </header>

      {/* Elevated 4-Column KPI Strip */}
      <section
        aria-label="集群实时概览"
        className="grid grid-cols-2 lg:grid-cols-4 divide-y lg:divide-y-0 lg:divide-x divide-[var(--border)] rounded-2xl studio-card overflow-hidden"
      >
        <button
          type="button"
          onClick={() => onNavigate("monitor")}
          className="px-6 py-5 text-left transition-colors hover:bg-[var(--surface-subtle)]/55 cursor-pointer"
        >
          <div className="text-xs font-medium text-[var(--ink-muted)]">在线服务</div>
          <div className="mt-2 flex items-baseline gap-2.5">
            <span className="font-mono text-[26px] font-semibold tracking-tight tabular-nums text-[var(--ink)]">
              {overview.onlineServices}
            </span>
            <span className="text-xs text-[var(--ink-muted)] tabular-nums truncate">
              {overview.attentionCount > 0
                ? `${overview.attentionCount} 需关注`
                : overview.clusterCount > 0
                ? `${overview.clusterCount} 集群`
                : "等待接入"}
            </span>
          </div>
        </button>

        <button
          type="button"
          onClick={() => onNavigate("monitor")}
          className="px-6 py-5 text-left transition-colors hover:bg-[var(--surface-subtle)]/55 cursor-pointer"
        >
          <div className="text-xs font-medium text-[var(--ink-muted)]">实时聚合吞吐</div>
          <div className="mt-2 flex items-baseline gap-1.5">
            <span className="font-mono text-[26px] font-semibold tracking-tight tabular-nums text-[var(--ink)]">
              {fmtNum(overview.totalThroughputTps, 0)}
            </span>
            <span className="text-xs text-[var(--ink-muted)]">tok/s</span>
          </div>
        </button>

        <button
          type="button"
          onClick={() => onNavigate("history")}
          className="px-6 py-5 text-left transition-colors hover:bg-[var(--surface-subtle)]/55 cursor-pointer"
        >
          <div className="text-xs font-medium text-[var(--ink-muted)]">评测任务</div>
          <div className="mt-2 flex items-baseline gap-2.5">
            <span className="font-mono text-[26px] font-semibold tracking-tight tabular-nums text-[var(--ink)]">
              {overview.totalJobs}
            </span>
            <span className="text-xs text-[var(--ink-muted)] tabular-nums truncate">
              {overview.runningJobs > 0
                ? `${overview.runningJobs} 运行中`
                : `${overview.activeSessions} 版本记录`}
            </span>
          </div>
        </button>

        <button
          type="button"
          onClick={() => onNavigate("trend")}
          className="px-6 py-5 text-left transition-colors hover:bg-[var(--surface-subtle)]/55 cursor-pointer"
        >
          <div className="text-xs font-medium text-[var(--ink-muted)]">
            {overview.throughputGainPct !== null ? "最新吞吐增益" : "峰值输出吞吐"}
          </div>
          <div className="mt-2 flex items-baseline gap-2.5">
            <span
              className={cn(
                "font-mono text-[26px] font-semibold tracking-tight tabular-nums",
                overview.throughputGainPct !== null && overview.throughputGainPct > 0
                  ? "text-[var(--nominal)]"
                  : overview.throughputGainPct !== null && overview.throughputGainPct < 0
                  ? "text-[var(--danger)]"
                  : "text-[var(--ink)]"
              )}
            >
              {overview.throughputGainPct !== null
                ? `${overview.throughputGainPct >= 0 ? "+" : ""}${fmtNum(overview.throughputGainPct, 1)}%`
                : overview.peakThroughputTps !== null
                ? fmtNum(overview.peakThroughputTps, 0)
                : "—"}
            </span>
            <span className="text-xs text-[var(--ink-muted)] truncate">
              {overview.throughputGainPct !== null
                ? overview.latestRevision || "相对基线"
                : overview.peakThroughputTps !== null
                ? "tok/s"
                : "暂无压测"}
            </span>
          </div>
        </button>
      </section>

      {/* Clean 5-Module Workspace Cards */}
      <section aria-label="功能导航">
        <div className="mb-4 flex items-baseline justify-between">
          <h2 className="font-display text-sm font-semibold text-[var(--ink)]">工作区</h2>
          <span className="text-xs text-[var(--ink-muted)]">选择模块开始作业</span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
          {moduleCards.map((mod) => {
            const Icon = mod.icon;
            return (
              <button
                key={mod.id}
                type="button"
                onClick={() => onNavigate(mod.id)}
                className="group flex flex-col justify-between rounded-2xl studio-card p-6 text-left transition-all duration-200 hover:-translate-y-0.5 hover:shadow-[var(--shadow-card-hover)] hover:border-[var(--accent)]/35 cursor-pointer"
              >
                <div>
                  <div className="flex items-center justify-between gap-3">
                    <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-[var(--accent-soft)] text-[var(--accent)] transition-colors duration-200 group-hover:bg-[var(--accent)] group-hover:text-[var(--accent-fg)]">
                      <Icon className="w-[18px] h-[18px]" strokeWidth={1.8} aria-hidden="true" />
                    </span>
                    <ArrowUpRight
                      className="w-4 h-4 text-[var(--ink-muted)]/70 transition-all duration-200 group-hover:text-[var(--accent)] group-hover:translate-x-0.5 group-hover:-translate-y-0.5 shrink-0"
                      aria-hidden="true"
                    />
                  </div>

                  <h3 className="mt-5 font-display text-[16px] font-semibold tracking-tight text-[var(--ink)] group-hover:text-[var(--accent)] transition-colors">
                    {mod.title}
                  </h3>
                  <p className="mt-1.5 text-[13px] leading-relaxed text-[var(--ink-secondary)]">
                    {mod.description}
                  </p>
                </div>

                <div className="mt-6 font-mono text-xs tabular-nums text-[var(--ink-muted)] truncate">
                  {mod.statText}
                </div>
              </button>
            );
          })}
        </div>
      </section>
    </div>
  );
}
