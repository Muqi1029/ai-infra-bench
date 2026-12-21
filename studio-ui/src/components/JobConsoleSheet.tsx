import * as React from "react";
import { ArrowDownToLine, GitCompareArrows, StopCircle } from "lucide-react";
import type { JobRecord } from "../types";
import { cn, fmtNum, fmtPct } from "../lib/utils";
import { JobStatus } from "./JobStatus";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import { CopyButton } from "./ui/copy-button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "./ui/select";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "./ui/sheet";

interface JobConsoleSheetProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  jobs: JobRecord[];
  inspectedJob: JobRecord | null;
  inspectedJobError: string | null;
  onRetry: () => void;
  onSelectJob: (jobId: string) => void;
  onCancelJob: (jobId: string) => void;
  onSelectAsBase: (job: JobRecord) => void;
  onSelectAsCand: (job: JobRecord) => void;
}

export function JobConsoleSheet({
  open, onOpenChange, jobs, inspectedJob: job, inspectedJobError, onRetry,
  onSelectJob, onCancelJob, onSelectAsBase, onSelectAsCand,
}: JobConsoleSheetProps) {
  const choices = job && !jobs.some((item) => item.job_id === job.job_id) ? [job, ...jobs] : jobs;
  const active = job?.status === "queued" || job?.status === "running";
  const runs = job?.run_ids?.length || 0;
  const evals = job?.eval_ids?.length || 0;
  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent className="max-w-[44rem]">
        <SheetHeader>
          <SheetTitle>任务日志</SheetTitle>
          <SheetDescription className="sr-only">切换任务，查看执行进度、结果和日志。</SheetDescription>
        </SheetHeader>
        <div className="flex min-h-0 flex-1 flex-col gap-5 overflow-y-auto p-4 text-[13px] [overflow-wrap:anywhere] sm:p-5">
          {choices.length > 0 && (
            <div className="flex items-center gap-2">
              <Select value={job?.job_id || ""} onValueChange={onSelectJob}>
                <SelectTrigger aria-label="选择任务查看日志" className="min-w-0 flex-1">
                  <SelectValue placeholder="选择任务" />
                </SelectTrigger>
                <SelectContent>
                  {choices.map((item) => (
                    <SelectItem key={item.job_id} value={item.job_id}>
                      {item.name || item.job_type} · {item.job_id}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              {active && job && (
                <Button variant="danger" size="sm" className="min-h-10" onClick={() => onCancelJob(job.job_id)}>
                  <StopCircle className="size-4" aria-hidden="true" />取消任务
                </Button>
              )}
            </div>
          )}
          {inspectedJobError ? (
            <div role="alert" className="flex flex-wrap items-center justify-between gap-3 rounded-lg bg-[var(--crimson-soft)] p-4 text-[var(--crimson)]">
              <span>{inspectedJobError}</span>
              <Button onClick={onRetry} size="sm">重试</Button>
            </div>
          ) : job ? (
            <>
              <ProgressSummary job={job} />
              {(runs > 0 || evals > 0) && (
                <div className="flex flex-wrap items-center justify-between gap-2 border-y border-[var(--border)] py-3">
                  <span className="text-xs text-[var(--text-sec)]">{runs} 条性能记录 · {evals} 条正确性记录</span>
                  <div className="flex gap-2">
                    <Button size="sm" onClick={() => onSelectAsBase(job)}>设为基线 A</Button>
                    <Button size="sm" variant="primary" onClick={() => onSelectAsCand(job)}>
                      <GitCompareArrows className="size-4" aria-hidden="true" />设为候选 B
                    </Button>
                  </div>
                </div>
              )}
              <LogViewer key={job.job_id} job={job} active={active} />
            </>
          ) : (
            <div role="status" className="py-12 text-center text-[var(--text-muted)]">正在加载任务详情…</div>
          )}
        </div>
      </SheetContent>
    </Sheet>
  );
}

function ProgressSummary({ job }: { job: JobRecord }) {
  const progress = job.progress;
  const pct = job.status === "succeeded" ? 100 : Math.max(0, Math.min(100, progress?.pct ?? 0));
  const name = job.session_name || job.base_url || "";
  const target = [name, job.model, job.revision].filter((value, index) =>
    value && (index === 0 || !name.includes(value))).join(" · ");
  return (
    <section aria-label="任务进度" className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <JobStatus job={job} />
        <span className="text-[var(--text-sec)]">{progress?.stage || job.job_type}</span>
        <b className="ml-auto text-base font-semibold tabular-nums">{pct}%</b>
      </div>
      <div role="progressbar" aria-label="任务完成度" aria-valuenow={pct}
        className="h-1.5 overflow-hidden rounded-full bg-[var(--border)]">
        <div style={{ width: pct + "%" }} className={cn("h-full motion-safe:transition-[width]",
          job.status === "failed" ? "bg-[var(--crimson)]" : job.status === "cancelled" ? "bg-[var(--text-muted)]" : "bg-[var(--brand)]")} />
      </div>
      <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1 text-[var(--text-sec)]">
        {progress?.live_tps != null && (
          <span>
            {job.status === "running" ? "实时吞吐" : "输出吞吐"}{" "}
            <b className="text-lg font-semibold tabular-nums text-[var(--text)]">{fmtNum(progress.live_tps, 1)}</b> tok/s
          </span>
        )}
        {progress?.completed != null && progress.total != null && (
          <span className="tabular-nums">{progress.completed} / {progress.total} 请求</span>
        )}
        {target && <span className="text-xs">{target}</span>}
      </div>
      {job.notes && <p className="whitespace-pre-wrap text-[var(--text-sec)]">{job.notes}</p>}
      {job.eval_summary?.map((item) => (
        <div key={item.eval_id} className="flex flex-wrap items-center gap-2">
          <span>{item.suite_name || item.eval_type}</span>
          {item.correct_rate != null
            ? <Badge tone={item.passed === false ? "danger" : "success"}>{fmtPct(item.correct_rate)}</Badge>
            : <Badge>{item.status || "—"}</Badge>}
          {item.cases_count != null && <span className="text-xs text-[var(--text-muted)]">{item.cases_count} 题</span>}
        </div>
      ))}
      {progress?.steps && progress.steps.length > 0 && (
        <details>
          <summary className="cursor-pointer py-1 font-medium">
            套件步骤 ({progress.completed_steps ?? 0} / {progress.total_steps ?? progress.steps.length})
          </summary>
          {progress.steps.map((step) => (
            <div key={step.index} className="flex items-center justify-between gap-2 py-1.5 text-xs">
              <span>#{step.index} {step.type}</span>
              {step.error && <span className="text-[var(--crimson)]">{step.error}</span>}
              <JobStatus job={step} />
            </div>
          ))}
        </details>
      )}
      {job.error_message && <p role="alert" className="text-[var(--crimson)]">{job.error_message}</p>}
    </section>
  );
}

function LogViewer({ job, active }: { job: JobRecord; active: boolean }) {
  const output = React.useRef<HTMLPreElement>(null);
  // Live events can replace the log with just its tail. Keep the reader's
  // snapshot stable until they return to the bottom.
  const [snapshot, setSnapshot] = React.useState<string | null>(null);
  const logs = snapshot ?? job.logs_text;
  const toBottom = () => {
    setSnapshot(null);
    if (output.current) output.current.scrollTop = output.current.scrollHeight;
  };

  React.useLayoutEffect(() => {
    if (snapshot === null && output.current) output.current.scrollTop = output.current.scrollHeight;
  }, [logs, snapshot]);

  return (
    <section aria-label="执行日志" className="flex min-h-[17rem] flex-1 flex-col gap-2">
      <div className="flex flex-wrap items-center justify-between gap-1">
        <h3 className="font-semibold">{job.logs_truncated_in_event ? "最近日志" : "执行日志"}</h3>
        <div className="flex flex-wrap gap-1">
          {snapshot !== null && (
            <Button size="sm" variant="ghost" onClick={toBottom}>
              <ArrowDownToLine className="size-4" aria-hidden="true" />回到底部
            </Button>
          )}
          <CopyButton label="复制日志" getText={() => logs || ""} disabled={!logs} />
        </div>
      </div>
      <pre ref={output} tabIndex={0} role="region" aria-label="任务执行日志输出"
        className="tabular-mono m-0 min-h-0 flex-1 overflow-auto rounded-[10px] bg-[#0c192c] p-4 text-xs leading-relaxed whitespace-pre text-[#e0edfc] select-text"
        onScroll={({ currentTarget: el }) => {
          const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 14;
          if (atBottom) setSnapshot(null);
          else if (logs && snapshot === null) setSnapshot(logs);
        }}>
        {logs || (active ? "等待任务输出日志…" : "暂无日志")}
      </pre>
    </section>
  );
}
