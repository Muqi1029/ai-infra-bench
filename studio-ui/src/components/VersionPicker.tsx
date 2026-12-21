import * as React from "react";
import { ArrowLeftRight, ChevronDown, Pin, X } from "lucide-react";
import { fetchJobs } from "../lib/api";
import { fmtNum, fmtTimestamp, shortId } from "../lib/utils";
import type { JobRecord, ServiceSession } from "../types";
import { Button } from "./ui/button";
import { Label } from "./ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "./ui/select";

const AUTO_JOB_VALUE = "__auto__";
const NO_CAND_VALUE = "__none__";

interface VersionPickerProps {
  sessions: ServiceSession[];
  base: string | null;
  candidate: string | null;
  baseJob: string | null;
  candidateJob: string | null;
  single: boolean;
  onBase: (id: string) => void;
  onCandidate: (id: string) => void;
  onClearCand?: () => void;
  onSwap: () => void;
  onPin: () => Promise<void>;
  onJobs: (base: string | null, candidate: string | null) => void;
}

function sessionTitle(session: ServiceSession) {
  const name = session.model || session.name || shortId(session.session_id);
  return [name, session.revision, session.target_label || fmtTimestamp(session.started_at)]
    .filter(Boolean).join(" · ");
}

function VersionField({ id, value, sessions, onChange, candidate = false }: {
  id: string;
  value: string | null;
  sessions: ServiceSession[];
  onChange: (id: string) => void;
  candidate?: boolean;
}) {
  const current = sessions.find((item) => item.session_id === value);
  const label = current ? sessionTitle(current) : value;
  return (
    <Select value={value || (candidate ? NO_CAND_VALUE : "")} onValueChange={onChange}>
      <SelectTrigger id={id} title={label || undefined}>
        <SelectValue placeholder="选择基线版本">{label || (candidate ? "单版本查看" : undefined)}</SelectValue>
      </SelectTrigger>
      <SelectContent>
        {candidate && <SelectItem value={NO_CAND_VALUE}>无候选（仅查看单版本）</SelectItem>}
        {sessions.map((item) => (
          <SelectItem key={item.session_id} value={item.session_id}>
            <span className="block font-medium">{sessionTitle(item)}{item.is_baseline && " · 默认基线"}</span>
            <span className="block text-xs text-[var(--text-muted)]">
              {shortId(item.session_id)} · {fmtTimestamp(item.started_at)} · 压测 {item.bench_count} 次 · 评测 {item.eval_count} 次
            </span>
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

function useVersionJobs(session: string | null) {
  const [jobs, setJobs] = React.useState<JobRecord[]>([]);
  const [error, setError] = React.useState(false);
  const [refresh, setRefresh] = React.useState(0);
  React.useEffect(() => {
    setError(false);
    setJobs([]);
    if (!session) return;
    const controller = new AbortController();
    fetchJobs({ session_id: session, limit: 100, include_logs: false }, controller.signal)
      .then((res) => { if (!controller.signal.aborted) setJobs(res.jobs || []); })
      .catch(() => { if (!controller.signal.aborted) setError(true); });
    return () => controller.abort();
  }, [session, refresh]);
  return { jobs, error, retry: () => setRefresh((n) => n + 1) };
}

function jobLabel(job: JobRecord) {
  const score = job.eval_summary?.[0];
  const result = score?.correct_rate != null
    ? score.suite_name + " " + fmtNum(score.correct_rate * 100, 1) + "%"
    : job.peak_output_tps != null ? fmtNum(job.peak_output_tps, 1) + " tok/s" : job.status;
  return [job.name || job.job_type, result, shortId(job.job_id, 18), fmtTimestamp(job.created_at)].join(" · ");
}

function JobField({ side, id, onChange, data }: {
  side: "base" | "cand";
  id: string | null;
  onChange: (id: string | null) => void;
  data: ReturnType<typeof useVersionJobs>;
}) {
  const trigger = "cmp-" + side + "-job-trigger";
  return (
    <div className="flex min-w-0 flex-col gap-1.5">
      <Label htmlFor={trigger}>{side === "base" ? "基线任务 A" : "候选任务 B"}</Label>
      <Select value={id || AUTO_JOB_VALUE} onValueChange={(v) => onChange(v === AUTO_JOB_VALUE ? null : v)}>
        <SelectTrigger id={trigger} className="min-h-9 text-[13px]"><SelectValue /></SelectTrigger>
        <SelectContent>
          <SelectItem value={AUTO_JOB_VALUE}>最新提交（自动）</SelectItem>
          {id && !data.jobs.some((item) => item.job_id === id) && (
            <SelectItem value={id}>{shortId(id, 24)} (当前已选)</SelectItem>
          )}
          {data.jobs.map((item) => (
            <SelectItem key={item.job_id} value={item.job_id}>{jobLabel(item)}</SelectItem>
          ))}
        </SelectContent>
      </Select>
      {data.error && (
        <div role="alert" className="flex items-center justify-between text-xs text-[var(--crimson)]">
          <span>任务列表加载失败</span>
          <Button size="sm" onClick={data.retry}>重试</Button>
        </div>
      )}
    </div>
  );
}

export function VersionPicker({
  sessions, base, candidate, baseJob, candidateJob, single,
  onBase, onCandidate, onClearCand, onSwap, onPin, onJobs,
}: VersionPickerProps) {
  const same = !!base && base === candidate;
  const selected = sessions.find((item) => item.session_id === base);
  const [showJobs, setShowJobs] = React.useState<boolean | null>(null);
  const [pinBusy, setPinBusy] = React.useState(false);
  const [pinError, setPinError] = React.useState("");
  const jobsOpen = showJobs ?? (same || !!baseJob || !!candidateJob);
  const pin = async () => {
    setPinBusy(true);
    setPinError("");
    try {
      await onPin();
    } catch (err) {
      setPinError(err instanceof Error ? err.message : "未能更新默认基线，请重试。");
    } finally {
      setPinBusy(false);
    }
  };
  React.useEffect(() => {
    setShowJobs(null);
    setPinError("");
  }, [base, candidate]);

  return (
    <div className="version-picker">
      <div className="version-pair">
        <div className="min-w-0">
          <div className="version-caption">
            <Label htmlFor="cmp-base-trigger">基线 A</Label>
            {base && (
              <Button variant="ghost" size="sm" loading={pinBusy} onClick={pin}
                title="将本次选择设为平台默认基线" disabled={selected?.is_baseline}>
                <Pin className="size-3.5" aria-hidden="true" />
                {selected?.is_baseline ? "平台默认" : "设为平台默认基线"}
              </Button>
            )}
          </div>
          <VersionField id="cmp-base-trigger" value={base} sessions={sessions} onChange={onBase} />
        </div>
        <Button size="icon" className="version-swap" aria-label="交换基线 A 与候选 B"
          title="交换 A / B" onClick={onSwap} disabled={!base || !candidate || single}>
          <ArrowLeftRight className="size-4" aria-hidden="true" />
        </Button>
        <div className="min-w-0">
          <div className="version-caption">
            <Label htmlFor="cmp-cand-trigger">候选 B</Label>
            {candidate && onClearCand && (
              <Button size="sm" variant="ghost" onClick={onClearCand} aria-label="取消候选 B">
                <X className="size-3.5" aria-hidden="true" />取消候选
              </Button>
            )}
          </div>
          <VersionField id="cmp-cand-trigger" value={candidate} candidate sessions={sessions}
            onChange={(id) => id === NO_CAND_VALUE ? onClearCand?.() : onCandidate(id)} />
        </div>
      </div>
      {pinError && <p role="alert" className="mt-2 text-xs text-[var(--crimson)]">{pinError}</p>}
      {(base || candidate) && (
        <div className="mt-2 flex flex-wrap items-center gap-x-3 text-xs text-[var(--text-muted)]">
          <Button size="sm" variant="ghost" className="-ml-2.5" aria-expanded={jobsOpen}
            onClick={() => setShowJobs(!jobsOpen)}>
            指定任务
            <ChevronDown className={jobsOpen ? "size-4 rotate-180" : "size-4"} aria-hidden="true" />
          </Button>
          {same && single && candidate && <span className="text-[var(--amber)]">同一版本可选择两个不同任务进行对比。</span>}
          {!jobsOpen && !same && (
            <span>{baseJob || candidateJob ? "已指定任务" : "默认使用最新提交"}</span>
          )}
        </div>
      )}
      {jobsOpen && (
        <JobPair key={JSON.stringify([base, candidate])} base={base} candidate={candidate}
          baseJob={baseJob} candidateJob={candidateJob} onJobs={onJobs} />
      )}
    </div>
  );
}

function JobPair({ base, candidate, baseJob, candidateJob, onJobs }:
  Pick<VersionPickerProps, "base" | "candidate" | "baseJob" | "candidateJob" | "onJobs">) {
  const baseData = useVersionJobs(base);
  const candidateData = useVersionJobs(candidate !== base ? candidate : null);
  return (
    <div className="version-jobs">
      {base && <JobField side="base" id={baseJob} data={baseData} onChange={(id) => onJobs(id, candidateJob)} />}
      {candidate && (
        <JobField side="cand" id={candidateJob} data={candidate === base ? baseData : candidateData}
          onChange={(id) => onJobs(baseJob, id)} />
      )}
    </div>
  );
}
