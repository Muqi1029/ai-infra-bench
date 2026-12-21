import * as React from "react";
import { ArrowDownToLine, GitCompareArrows, StopCircle } from "lucide-react";
import type { JobRecord } from "../types";
import { extractCliTablesFromLogs } from "../lib/cliReport";
import { cn, fmtNum, fmtPct } from "../lib/utils";
import { JobStatus } from "./JobStatus";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import { CopyButton } from "./ui/copy-button";
import { SegmentedControl } from "./ui/primitives";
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
  open,
  onOpenChange,
  jobs,
  inspectedJob: job,
  inspectedJobError,
  onRetry,
  onSelectJob,
  onCancelJob,
  onSelectAsBase,
  onSelectAsCand,
}: JobConsoleSheetProps) {
  const choices =
    job && !jobs.some((item) => item.job_id === job.job_id) ? [job, ...jobs] : jobs;
  const active = job?.status === "queued" || job?.status === "running";
  const runs = job?.run_ids?.length || 0;
  const evals = job?.eval_ids?.length || 0;

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent className="max-w-2xl">
        <SheetHeader>
          <SheetTitle>任务执行控制台</SheetTitle>
          <SheetDescription>
            实时查看压测日志或提取出的完整 CLI 汇总表，向上滚动日志可自动暂停跟随。
          </SheetDescription>
        </SheetHeader>
        <div className="flex min-h-0 flex-1 flex-col gap-5 overflow-y-auto px-7 py-6 text-[13px] [overflow-wrap:anywhere]">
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
                <Button
                  variant="danger"
                  size="sm"
                  className="min-h-10"
                  onClick={() => onCancelJob(job.job_id)}
                >
                  <StopCircle className="size-4" aria-hidden="true" />
                  取消任务
                </Button>
              )}
            </div>
          )}
          {inspectedJobError ? (
            <div
              role="alert"
              className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[var(--danger)]/30 bg-[var(--danger-soft)] p-4 text-[var(--danger)]"
            >
              <span>{inspectedJobError}</span>
              <Button onClick={onRetry} size="sm">
                重试
              </Button>
            </div>
          ) : job ? (
            <>
              <ProgressSummary job={job} />
              {(runs > 0 || evals > 0) && (
                <div className="flex flex-wrap items-center justify-between gap-2 border-y border-[var(--border)] py-3">
                  <span className="text-xs text-[var(--ink-muted)]">
                    已采集 {runs} 条性能记录 · {evals} 条正确性记录
                  </span>
                  <div className="flex gap-2">
                    <Button size="sm" variant="secondary" onClick={() => onSelectAsBase(job)}>
                      设为基线 A
                    </Button>
                    <Button size="sm" variant="primary" onClick={() => onSelectAsCand(job)}>
                      <GitCompareArrows className="size-3.5" aria-hidden="true" />
                      设为候选 B
                    </Button>
                  </div>
                </div>
              )}
              <LogViewer key={job.job_id} job={job} active={active} />
            </>
          ) : (
            <div role="status" className="py-12 text-center text-[var(--ink-muted)]">
              正在加载任务详情…
            </div>
          )}
        </div>
      </SheetContent>
    </Sheet>
  );
}

function ProgressSummary({ job }: { job: JobRecord }) {
  const progress = job.progress;
  const pct =
    job.status === "succeeded" ? 100 : Math.max(0, Math.min(100, progress?.pct ?? 0));
  const name = job.session_name || job.base_url || "";
  const target = [name, job.model, job.revision]
    .filter((value, index) => value && (index === 0 || !name.includes(value)))
    .join(" · ");

  return (
    <section
      aria-label="任务进度"
      className="rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)]/50 p-4 flex flex-col gap-2.5"
    >
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <JobStatus job={job} />
        <span className="text-xs text-[var(--ink-secondary)]">
          {progress?.stage || job.job_type}
        </span>
        <b className="ml-auto font-mono text-base font-semibold tabular-nums text-[var(--ink)]">
          {pct}%
        </b>
      </div>
      <div
        role="progressbar"
        aria-label="任务完成度"
        aria-valuenow={pct}
        className="h-1.5 overflow-hidden rounded-full bg-[var(--border)]"
      >
        <div
          style={{ width: pct + "%" }}
          className={cn(
            "h-full rounded-full motion-safe:transition-[width]",
            job.status === "failed"
              ? "bg-[var(--danger)]"
              : job.status === "cancelled"
              ? "bg-[var(--ink-muted)]"
              : "bg-[var(--accent)]"
          )}
        />
      </div>
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 text-xs text-[var(--ink-muted)]">
        <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
          {progress?.completed != null && progress.total != null && (
            <span className="font-mono tabular-nums">
              {progress.completed} / {progress.total} 请求
            </span>
          )}
          {target && <span>{target}</span>}
        </div>
        {progress?.live_tps != null && (
          <span className="font-mono font-semibold tabular-nums text-[var(--ink)]">
            {fmtNum(progress.live_tps, 1)} tok/s
          </span>
        )}
      </div>
      {job.notes && (
        <p className="whitespace-pre-wrap text-xs text-[var(--ink-secondary)]">{job.notes}</p>
      )}
      {job.eval_summary?.map((item) => (
        <div key={item.eval_id} className="flex flex-wrap items-center gap-2 text-xs">
          <span>{item.suite_name || item.eval_type}</span>
          {item.correct_rate != null ? (
            <Badge tone={item.passed === false ? "danger" : "success"}>
              {fmtPct(item.correct_rate)}
            </Badge>
          ) : (
            <Badge>{item.status || "—"}</Badge>
          )}
          {item.cases_count != null && (
            <span className="text-[var(--ink-muted)]">{item.cases_count} 题</span>
          )}
        </div>
      ))}
      {progress?.steps && progress.steps.length > 0 && (
        <details className="text-xs">
          <summary className="cursor-pointer py-1 font-medium text-[var(--ink-secondary)]">
            套件步骤 ({progress.completed_steps ?? 0} /{" "}
            {progress.total_steps ?? progress.steps.length})
          </summary>
          {progress.steps.map((step) => (
            <div key={step.index} className="flex items-center justify-between gap-2 py-1.5">
              <span className="font-mono">
                #{step.index} {step.type}
              </span>
              {step.error && <span className="text-[var(--danger)]">{step.error}</span>}
              <JobStatus job={step} />
            </div>
          ))}
        </details>
      )}
      {job.error_message && (
        <p role="alert" className="text-xs text-[var(--danger)]">
          {job.error_message}
        </p>
      )}
    </section>
  );
}

function LogViewer({ job, active }: { job: JobRecord; active: boolean }) {
  const output = React.useRef<HTMLPreElement>(null);
  const [snapshot, setSnapshot] = React.useState<string | null>(null);
  const [consoleTab, setConsoleTab] = React.useState<"logs" | "cli">("logs");
  const logs = snapshot ?? job.logs_text;
  const cliTables = React.useMemo(() => extractCliTablesFromLogs(job.logs_text), [job.logs_text]);

  const toBottom = () => {
    setSnapshot(null);
    if (output.current) output.current.scrollTop = output.current.scrollHeight;
  };

  React.useLayoutEffect(() => {
    if (consoleTab === "logs" && snapshot === null && output.current) {
      output.current.scrollTop = output.current.scrollHeight;
    }
  }, [logs, snapshot, consoleTab]);

  return (
    <section aria-label="执行日志" className="flex min-h-[17rem] flex-1 flex-col gap-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <SegmentedControl
          ariaLabel="控制台输出模式"
          value={consoleTab}
          onChange={setConsoleTab}
          options={[
            {
              value: "logs",
              label: job.logs_truncated_in_event ? "最近日志" : "实时日志",
            },
            { value: "cli", label: "CLI 汇总表" },
          ]}
        />
        <div className="flex flex-wrap items-center gap-1">
          {consoleTab === "logs" && snapshot !== null && (
            <Button size="sm" variant="ghost" onClick={toBottom}>
              <ArrowDownToLine className="size-3.5" aria-hidden="true" />
              回到底部
            </Button>
          )}
          <CopyButton
            variant="ghost"
            label={consoleTab === "logs" ? "复制日志" : "复制 CLI 表格"}
            getText={() => (consoleTab === "logs" ? logs || "" : cliTables || "")}
            disabled={consoleTab === "logs" ? !logs : !cliTables}
          />
        </div>
      </div>

      {consoleTab === "logs" ? (
        <pre
          ref={output}
          tabIndex={0}
          role="region"
          aria-label="任务执行日志输出"
          className="font-mono m-0 min-h-0 flex-1 overflow-auto rounded-xl border border-[var(--border)] bg-[var(--code-bg)] p-4 text-xs leading-relaxed whitespace-pre text-[var(--code-ink)] select-text"
          onScroll={({ currentTarget: el }) => {
            const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 14;
            if (atBottom) setSnapshot(null);
            else if (logs && snapshot === null) setSnapshot(logs);
          }}
        >
          {logs || (active ? "等待任务输出日志…" : "暂无日志")}
        </pre>
      ) : (
        <pre
          tabIndex={0}
          role="region"
          aria-label="CLI 汇总表输出"
          className="font-mono m-0 min-h-0 flex-1 overflow-auto rounded-xl border border-[var(--border)] bg-[var(--code-bg)] p-4 text-xs leading-relaxed whitespace-pre text-[var(--code-ink)] select-text"
        >
          {cliTables || "暂无可提取的 CLI 汇总表（压测完成后自动呈现 Benchmark Summary 与延迟分位表）"}
        </pre>
      )}
    </section>
  );
}
