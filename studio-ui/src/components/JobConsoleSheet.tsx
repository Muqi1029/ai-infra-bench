import * as React from "react";
import { Check, Copy, GitCompareArrows, StopCircle, Zap } from "lucide-react";
import type { JobRecord } from "../types";
import { cn, fmtNum } from "../lib/utils";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "./ui/select";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "./ui/sheet";

interface JobConsoleSheetProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  jobs: JobRecord[];
  inspectedJob: JobRecord | null;
  inspectedJobError: string | null;
  onSelectJob: (jobId: string) => void;
  onCancelJob: (jobId: string) => void;
  onSelectAsBase: (job: JobRecord) => void;
  onSelectAsCand: (job: JobRecord) => void;
}

export function JobConsoleSheet({
  open,
  onOpenChange,
  jobs,
  inspectedJob,
  inspectedJobError,
  onSelectJob,
  onCancelJob,
  onSelectAsBase,
  onSelectAsCand,
}: JobConsoleSheetProps) {
  const [copiedLogs, setCopiedLogs] = React.useState(false);
  const logPreRef = React.useRef<HTMLPreElement>(null);

  React.useEffect(() => {
    if (open && logPreRef.current) {
      logPreRef.current.scrollTop = logPreRef.current.scrollHeight;
    }
  }, [open, inspectedJob?.logs_text]);

  return (
      <Sheet open={open} onOpenChange={onOpenChange}>
        <SheetContent className="max-w-3xl">
          <SheetHeader>
            <SheetTitle>任务实时控制台</SheetTitle>
            <SheetDescription>
              按需加载完整阶段进度与脱敏执行日志，支持中断排队或运行中的任务
            </SheetDescription>
          </SheetHeader>
          <div className="p-5 flex-1 overflow-y-auto flex flex-col gap-4">
            {jobs.length > 0 && (
              <div className="flex items-center gap-2">
                <div className="flex-1">
                  <Select value={inspectedJob?.job_id || ""} onValueChange={onSelectJob}>
                    <SelectTrigger aria-label="选择任务查看日志" className="tabular-mono text-xs">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {jobs.map((j) => (
                        <SelectItem key={j.job_id} value={j.job_id} className="tabular-mono text-xs">
                          {j.job_id} · {j.job_type} ({j.status})
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
                {inspectedJob &&
                  (inspectedJob.status === "queued" || inspectedJob.status === "running") && (
                    <Button
                      variant="danger"
                      size="sm"
                      onClick={() => onCancelJob(inspectedJob.job_id)}
                    >
                      <StopCircle className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                      <span>取消任务</span>
                    </Button>
                  )}
              </div>
            )}

            {inspectedJobError ? (
              <div role="alert" className="rounded-[8px] border border-[var(--crimson)] bg-[var(--crimson-soft)] p-3 text-xs text-[var(--crimson)]">
                {inspectedJobError}
              </div>
            ) : inspectedJob ? (
              <>
                <div className="rounded-[8px] bg-[var(--surface-subtle)] p-3 flex flex-col gap-2 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-col min-w-0">
                      {inspectedJob.name && (
                        <span className="font-bold text-[var(--text)] truncate" title={inspectedJob.name}>
                          {inspectedJob.name}
                        </span>
                      )}
                      <span className="font-bold tabular-mono">{inspectedJob.job_id}</span>
                      {(inspectedJob.model || inspectedJob.revision || inspectedJob.session_name) && (
                        <span className="text-[11px] text-[var(--text-sec)] tabular-mono break-all">
                          {[inspectedJob.session_name, inspectedJob.model, inspectedJob.revision]
                            .filter(Boolean)
                            .join(" · ")}
                        </span>
                      )}
                      {inspectedJob.notes && (
                        <span className="text-[11px] text-[var(--text-muted)] break-all">
                          {inspectedJob.notes}
                        </span>
                      )}
                    </div>
                    <div className="inline-flex items-center gap-1.5">
                      <Badge
                        tone={
                          inspectedJob.status === "succeeded"
                            ? inspectedJob.result_passed === false
                              ? "danger"
                              : inspectedJob.result_status === "partial"
                              ? "warning"
                              : "success"
                            : inspectedJob.status === "failed"
                            ? "danger"
                            : inspectedJob.status === "running"
                            ? "brand"
                            : "neutral"
                        }
                      >
                        {inspectedJob.status === "succeeded" && inspectedJob.result_passed === false
                          ? "执行完成，校验未通过"
                          : inspectedJob.status}
                      </Badge>
                      <span className="tabular-mono font-semibold">
                        {inspectedJob.status === "succeeded" ? 100 : inspectedJob.progress?.pct ?? 0}%
                      </span>
                    </div>
                  </div>
                  {(inspectedJob.progress?.live_tps != null || inspectedJob.status === "running") && (
                    <div className="rounded-[8px] border border-[var(--brand)]/35 bg-[var(--brand-soft)]/70 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-3">
                      <div className="flex items-center gap-2.5">
                        <span
                          className={cn(
                            "inline-flex h-8 w-8 items-center justify-center rounded-[8px] bg-[var(--brand)]/15 text-[var(--brand)]",
                            inspectedJob.status === "running" && "ring-2 ring-[var(--brand)]/25"
                          )}
                        >
                          <Zap className="w-4 h-4" strokeWidth={2} aria-hidden="true" />
                        </span>
                        <div className="flex flex-col">
                          <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-[var(--text-sec)]">
                            {inspectedJob.status === "running" && (
                              <span
                                className="inline-block w-1.5 h-1.5 rounded-full bg-[var(--emerald)] sse-live-dot"
                                aria-hidden="true"
                              />
                            )}
                            <span>
                              {inspectedJob.status === "running"
                                ? "实时生成速度 (Live TPS)"
                                : "实测输出吞吐 (Output TPS)"}
                            </span>
                          </span>
                          <div className="text-xl font-extrabold tabular-mono leading-tight text-[var(--brand)]">
                            {inspectedJob.progress?.live_tps != null ? (
                              <>
                                {fmtNum(inspectedJob.progress.live_tps, 2)}{" "}
                                <span className="text-xs font-semibold text-[var(--text-sec)]">tok/s</span>
                              </>
                            ) : (
                              <span className="text-sm font-semibold text-[var(--text-muted)]">测算中...</span>
                            )}
                          </div>
                        </div>
                      </div>
                      <div className="flex flex-col items-end gap-1 min-w-[140px]">
                        <span className="text-[11px] text-[var(--text-sec)] tabular-mono">
                          {inspectedJob.progress?.stage || "—"}
                        </span>
                        {inspectedJob.progress?.completed != null && inspectedJob.progress?.total != null && (
                          <span className="text-[11px] font-semibold text-[var(--text-muted)] tabular-mono">
                            {inspectedJob.progress.completed} / {inspectedJob.progress.total} reqs
                          </span>
                        )}
                      </div>
                    </div>
                  )}
                  {inspectedJob.progress?.live_tps == null && inspectedJob.status !== "running" && (
                    <div className="text-[var(--text-sec)] tabular-mono">
                      阶段：{inspectedJob.progress?.stage || "—"}
                    </div>
                  )}
                  {Array.isArray(inspectedJob.eval_summary) && inspectedJob.eval_summary.length > 0 && (
                    <div className="rounded-[8px] border border-[var(--emerald)]/35 bg-[var(--emerald-soft)]/50 px-3.5 py-2 flex flex-col gap-1">
                      <div className="text-[11px] font-semibold text-[var(--text-sec)]">评测分数</div>
                      <div className="flex flex-wrap items-center gap-3">
                        {inspectedJob.eval_summary.map((ev) => (
                          <div key={ev.eval_id} className="flex items-baseline gap-2">
                            <span className="font-bold text-[var(--text)] tabular-mono">
                              {ev.suite_name}
                            </span>
                            {ev.correct_rate != null ? (
                              <span
                                className={cn(
                                  "text-lg font-extrabold tabular-mono",
                                  ev.passed === false ? "text-[var(--crimson)]" : "text-[var(--emerald)]"
                                )}
                              >
                                {fmtNum(ev.correct_rate * 100, 2)}%
                              </span>
                            ) : (
                              <Badge tone="neutral">{ev.status || "—"}</Badge>
                            )}
                            {ev.cases_count != null && (
                              <span className="text-[11px] text-[var(--text-muted)] tabular-mono">
                                ({ev.cases_count} 题)
                              </span>
                            )}
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                  {inspectedJob.error_message && (
                    <div className="text-[var(--crimson)] font-medium">
                      错误：{inspectedJob.error_message}
                    </div>
                  )}

                  {/* Suite Step Progress */}
                  {Array.isArray(inspectedJob.progress?.steps) &&
                    inspectedJob.progress!.steps!.length > 0 && (
                      <div className="border-t border-[var(--border)] pt-2 flex flex-col gap-1">
                        <div className="font-semibold text-[var(--text-sec)]">
                          套件步骤 ({inspectedJob.progress?.completed_steps ?? 0}/
                          {inspectedJob.progress?.total_steps ?? inspectedJob.progress!.steps!.length})
                        </div>
                        {inspectedJob.progress!.steps!.map((st) => (
                          <div
                            key={st.index}
                            className="flex items-center justify-between gap-2 tabular-mono text-[11px]"
                          >
                            <span>
                              #{st.index} {st.type}
                            </span>
                            <Badge
                              tone={
                                st.status === "succeeded"
                                  ? st.result_passed === false
                                    ? "danger"
                                    : "success"
                                  : st.status === "failed"
                                  ? "danger"
                                  : st.status === "running"
                                  ? "brand"
                                  : "neutral"
                              }
                            >
                              {st.status}
                            </Badge>
                          </div>
                        ))}
                      </div>
                    )}

                  {((inspectedJob.run_ids?.length || 0) > 0 ||
                    (inspectedJob.eval_ids?.length || 0) > 0) && (
                    <div className="border-t border-[var(--border)] pt-2 flex flex-wrap items-center justify-between gap-2">
                      <span className="tabular-mono text-[11px] text-[var(--text-muted)]">
                        产出：{inspectedJob.run_ids?.length || 0} 条性能记录 ·{" "}
                        {inspectedJob.eval_ids?.length || 0} 条正确性记录
                      </span>
                      <div className="inline-flex flex-wrap items-center gap-1.5">
                        <Button
                          type="button"
                          variant="secondary"
                          size="sm"
                          aria-label={`将任务 ${inspectedJob.job_id} 设为基线 A`}
                          onClick={() => onSelectAsBase(inspectedJob)}
                        >
                          <span>设为基线 A</span>
                        </Button>
                        <Button
                          type="button"
                          variant="primary"
                          size="sm"
                          aria-label={`将任务 ${inspectedJob.job_id} 设为候选 B 并对比`}
                          onClick={() => onSelectAsCand(inspectedJob)}
                        >
                          <GitCompareArrows className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                          <span>设为候选 B</span>
                        </Button>
                      </div>
                    </div>
                  )}
                </div>

                <div className="flex items-center justify-between gap-2 text-xs">
                  <span className="font-semibold text-[var(--text-sec)]">
                    完整执行日志（含 aib bench 汇总表格）
                  </span>
                  <Button
                    type="button"
                    variant="secondary"
                    size="sm"
                    disabled={!inspectedJob.logs_text}
                    onClick={() => {
                      if (!inspectedJob.logs_text) return;
                      navigator.clipboard?.writeText(inspectedJob.logs_text);
                      setCopiedLogs(true);
                      window.setTimeout(() => setCopiedLogs(false), 1500);
                    }}
                  >
                    {copiedLogs ? (
                      <>
                        <Check className="w-3.5 h-3.5 text-[var(--emerald)]" strokeWidth={2} aria-hidden="true" />
                        <span>已复制日志</span>
                      </>
                    ) : (
                      <>
                        <Copy className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                        <span>复制完整日志</span>
                      </>
                    )}
                  </Button>
                </div>

                <pre
                  ref={logPreRef}
                  tabIndex={0}
                  role="region"
                  aria-label="任务执行日志输出"
                  className="m-0 flex-1 min-h-[260px] max-h-[55vh] rounded-[10px] border border-[var(--border)] bg-[#0c0c14] p-3.5 text-xs text-[#e6e6f0] overflow-auto whitespace-pre tabular-mono leading-relaxed"
                >
                  {inspectedJob.logs_text || "等待任务输出日志..."}
                </pre>
              </>
            ) : (
              <div className="py-12 text-center text-xs text-[var(--text-muted)]">暂无可检视的任务</div>
            )}
          </div>
        </SheetContent>
      </Sheet>
  );
}
