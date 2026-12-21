import * as React from "react";
import {
  AlertTriangle,
  ChevronDown,
  CheckCircle2,
  ListChecks,
  FileCode2,
  GitCompareArrows,
  History,
  Radar,
  RefreshCw,
  ShieldCheck,
  SlidersHorizontal,
  Terminal,
  Upload,
  Zap,
} from "lucide-react";
import type { BadcaseSuite, JobRecord, LiveTarget, PlatformInfo, ServiceSession } from "../types";
import { listBadcaseSuites, probeBackend, submitJobPayload, validateJobPayload } from "../lib/api";
import {
  chooseLaunchPreset,
  buildLaunchPlan,
  detectActivePreset,
  formatPreservedStepSummary,
  MANUAL_TARGET_VALUE,
  parseCustomHeaders,
  type LaunchFormState,
  type LaunchTargetPreset,
  type PreservedSuiteStep,
  type QuickPresetId,
  type ThinkingMode,
} from "../lib/launchForm";
import { JobStatus } from "../components/JobStatus";
import { ExecutionPlan } from "../components/ExecutionPlan";
import { launchTarget } from "../lib/telemetry";
import { BackendAuthHeadersEditor } from "../components/BackendAuthHeadersEditor";
import { ApiError, cn, copyTextWithFallback, fmtNum } from "../lib/utils";
import { Button } from "../components/ui/button";
import { cardClass } from "../components/ui/card";
import { Input, Label } from "../components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "../components/ui/select";
import { Switch } from "../components/ui/switch";
import { Tabs, TabsList, TabsTrigger } from "../components/ui/tabs";
import { Badge } from "../components/ui/badge";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "../components/ui/sheet";

const advancedIds = new Set(["b-seed", "b-burstiness", "b-cache-ratio", "b-range-ratio", "b-override"]);
export { MANUAL_TARGET_VALUE };
export type { LaunchTargetPreset };

interface LaunchViewProps {
  targets: LiveTarget[];
  sessions: ServiceSession[];
  jobs?: JobRecord[];
  platformInfo: PlatformInfo;
  preset: LaunchTargetPreset;
  onPresetChange: (next: LaunchTargetPreset) => void;
  form: LaunchFormState;
  onFormChange: React.Dispatch<React.SetStateAction<LaunchFormState>>;
  reusedFromJob: JobRecord | null;
  onClearReusedBanner: () => void;
  onJobCreated: (job: JobRecord) => Promise<{ refreshError?: string }>;
  onRetryRefreshAfterSubmit: () => Promise<{ refreshError?: string }>;
  onOpenJobConsole: (jobId: string) => void;
  onOpenHistory: () => void;
  onOpenImportResults?: () => void;
  onOpenSessionInCompare: (sessionId: string, jobId?: string, tab?: "perf" | "correctness") => void;
}

export function LaunchView({
  targets,
  sessions,
  jobs,
  platformInfo,
  preset,
  onPresetChange,
  form,
  onFormChange,
  reusedFromJob,
  onClearReusedBanner,
  onJobCreated,
  onRetryRefreshAfterSubmit,
  onOpenJobConsole,
  onOpenHistory,
  onOpenImportResults,
  onOpenSessionInCompare,
}: LaunchViewProps) {
  const yamlFileInputId = React.useId();
  const bcFileInputId = React.useId();
  const [badcaseSuites, setBadcaseSuites] = React.useState<BadcaseSuite[]>([]);
  const [badcaseSuitesLoading, setBadcaseSuitesLoading] = React.useState(false);

  const loadSavedBadcaseSuites = React.useCallback(async () => {
    setBadcaseSuitesLoading(true);
    try {
      const res = await listBadcaseSuites();
      setBadcaseSuites(res.suites || []);
    } catch {
      // Optional; ignore when unauthorized before unlock
    } finally {
      setBadcaseSuitesLoading(false);
    }
  }, []);

  React.useEffect(() => {
    void loadSavedBadcaseSuites();
  }, [loadSavedBadcaseSuites]);

  const handleLoadYamlFile = (
    fileList: FileList | null,
    targetField: "yamlText" | "bcYaml"
  ) => {
    const file = fileList?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      setField(targetField, String(reader.result || ""));
    };
    reader.readAsText(file, "utf-8");
  };
  const [probeBusy, setProbeBusy] = React.useState(false);
  const [probeInfo, setProbeInfo] = React.useState<any | null>(null);
  const [probeError, setProbeError] = React.useState<string | null>(null);
  const [advOpen, setAdvOpen] = React.useState(false);
  const [sessionOpen, setSessionOpen] = React.useState(form.forceNew || !!reusedFromJob);
  const [customOpen, setCustomOpen] = React.useState(detectActivePreset(form) === "custom");
  const [advanceFocus, setAdvanceFocus] = React.useState<string>();
  const successRef = React.useRef<HTMLDivElement>(null);
  const latestPreset = React.useRef(preset);
  latestPreset.current = preset;
  const probeSeq = React.useRef(0);
  const validationSeq = React.useRef(0);
  React.useEffect(() => () => {
    probeSeq.current++;
    validationSeq.current++;
  }, []);
  const [showStepsJson, setShowStepsJson] = React.useState(false);
  const [stepsJsonText, setStepsJsonText] = React.useState("");
  const [stepsJsonError, setStepsJsonError] = React.useState<string | null>(null);
  const [confirmSimpleLoss, setConfirmSimpleLoss] = React.useState(false);

  React.useEffect(() => {
    if (form.preservedSteps) {
      setStepsJsonText(JSON.stringify(form.preservedSteps, null, 2));
      setStepsJsonError(null);
    }
  }, [form.preservedSteps]);

  React.useEffect(() => {
    setConfirmSimpleLoss(false);
    setFieldErrors((prev) => {
      if (!prev["confirm-simple-loss"]) return prev;
      const next = { ...prev };
      delete next["confirm-simple-loss"];
      return next;
    });
  }, [form.preservedStepMode, form.yamlMode, form.simpleFormLossWarnings, reusedFromJob]);

  const [fieldErrors, setFieldErrors] = React.useState<Record<string, string>>({});
  const [submitBusy, setSubmitBusy] = React.useState(false);
  const [validateBusy, setValidateBusy] = React.useState(false);
  const [validateMsg, setValidateMsg] = React.useState<{ ok: boolean; msg: string } | null>(null);
  const [submitError, setSubmitError] = React.useState<string | null>(null);
  const [submittedJob, setSubmittedJob] = React.useState<JobRecord | null>(null);
  const liveSubmittedJob = React.useMemo(() => {
    if (!submittedJob) return null;
    return jobs?.find((j) => j.job_id === submittedJob.job_id) || submittedJob;
  }, [submittedJob, jobs]);
  const [refreshWarning, setRefreshWarning] = React.useState<string | null>(null);
  const [retryingRefresh, setRetryingRefresh] = React.useState(false);


  const selectedOnlineTarget = React.useMemo(
    () => targets.find((t) => t.label === preset.onlineTarget) || null,
    [targets, preset.onlineTarget]
  );

  // Detect whether current revision/model differs from existing online session on same URL (S01)
  const matchingOnlineSession = React.useMemo(() => {
    if (selectedOnlineTarget?.session_id) {
      return sessions.find((s) => s.session_id === selectedOnlineTarget.session_id) || null;
    }
    const cleanUrl = preset.baseUrl.trim().replace(/\/+$/, "");
    if (!cleanUrl) return null;
    return sessions.find((s) => s.status === "online" && s.base_url === cleanUrl) || null;
  }, [selectedOnlineTarget, sessions, preset.baseUrl]);

  const versionMismatchHint = React.useMemo(() => {
    if (!matchingOnlineSession) return null;
    const curRev = matchingOnlineSession.revision || "";
    const nextRev = preset.revision.trim();
    if (nextRev && curRev && nextRev !== curRev) {
      return `当前在线会话版本为 ${curRev}，新版本 ${nextRev} 将自动创建独立会话，不会混入旧版本结果`;
    }
    const curModel = matchingOnlineSession.model || "";
    const nextModel = preset.model.trim();
    if (nextModel && curModel && nextModel !== curModel) {
      return `当前在线会话模型为 ${curModel}，新模型 ${nextModel} 将自动创建独立会话`;
    }
    return null;
  }, [matchingOnlineSession, preset.revision, preset.model]);

  const activePreset = React.useMemo(() => detectActivePreset(form), [form]);
  const liveBuild = React.useMemo(
    () => buildLaunchPlan(preset, form, selectedOnlineTarget?.base_url),
    [preset, form, selectedOnlineTarget?.base_url]
  );
  const targetChanged = Boolean(liveBuild.errors["job-online-trigger"]);
  const queueLength = (jobs || []).filter((job) =>
    (job.status === "running" || job.status === "queued") &&
    job.base_url && job.base_url.replace(/\/+$/, "") === preset.baseUrl.trim().replace(/\/+$/, "")
  ).length;

  React.useEffect(() => {
    validationSeq.current++;
    setValidateMsg(null);
    setSubmitError(null);
    // Refresh existing error messages as the user corrects fields, without
    // flagging untouched fields before they try to submit.
    setFieldErrors((prev) => {
      if (!Object.keys(prev).length) return prev;
      return Object.fromEntries(Object.keys(prev).flatMap((key) =>
        liveBuild.errors[key] ? [[key, liveBuild.errors[key]]] : []
      ));
    });
  }, [liveBuild]);

  React.useEffect(() => {
    probeSeq.current++;
    setProbeBusy(false);
    setProbeInfo(null);
    setProbeError(null);
  }, [preset.baseUrl, form.apiKey, form.customHeaders]);

  React.useEffect(() => {
    if (submittedJob) successRef.current?.scrollIntoView({ block: "nearest" });
  }, [submittedJob]);

  const advCustomizedCount = React.useMemo(() => {
    let n = 0;
    if (Number(form.bCacheRatio) > 0) n++;
    if (Number(form.bRangeRatio) !== 1) n++;
    if (Number(form.bBurstiness) !== 1) n++;
    if (form.bGoodput.trim()) n++;
    if (form.bNoFlush) n++;
    if (form.bOverridePayload.trim()) n++;
    if (form.yamlMode) n++;
    return n;
  }, [form]);

  const hiddenStatesSupported = platformInfo.capabilities?.eval_hidden_states !== false;

  const setField = <K extends keyof LaunchFormState>(key: K, val: LaunchFormState[K]) => {
    onFormChange((prev) => ({ ...prev, [key]: val }));
    setValidateMsg(null);
  };

  const handleBenchDatasetChange = (nextDataset: string) => {
    onFormChange((prev) => {
      const next = { ...prev, bDataset: nextDataset };
      if (prev.bDataset === "random" && nextDataset !== "random" && prev.bNumReq.trim() === "64") {
        next.bNumReq = "";
      } else if (prev.bDataset !== "random" && nextDataset === "random" && !prev.bNumReq.trim()) {
        next.bNumReq = "64";
      }
      return next;
    });
    setValidateMsg(null);
  };

  const handleSelectOnline = (val: string) => {
    setFieldErrors((prev) => {
      const next = { ...prev };
      delete next["job-base-url"];
      return next;
    });
    if (val === MANUAL_TARGET_VALUE) {
      onPresetChange({ ...preset, onlineTarget: MANUAL_TARGET_VALUE });
      return;
    }
    const found = targets.find((t) => t.label === val);
    if (found) onPresetChange(launchTarget(found));
  };

  const handleProbe = async () => {
    const url = preset.baseUrl.trim();
    if (!url) {
      setFieldErrors({ "job-base-url": "请先填写服务地址。" });
      focusField("job-base-url");
      return;
    }
    const request = ++probeSeq.current;
    const parsedHdrs = parseCustomHeaders(form.customHeaders);
    if (!parsedHdrs.ok) {
      setFieldErrors((prev) => ({ ...prev, "job-headers": parsedHdrs.error }));
      setProbeError(parsedHdrs.error);
      return;
    }
    setProbeBusy(true);
    setProbeError(null);
    setProbeInfo(null);
    try {
      const hdrs = Object.keys(parsedHdrs.headers).length ? parsedHdrs.headers : undefined;
      const res = await probeBackend(url, form.apiKey.trim() || undefined, hdrs);
      if (request !== probeSeq.current) return;
      setProbeInfo(res);
      if (res.server_info?.model && !latestPreset.current.model) {
        onPresetChange({ ...latestPreset.current, model: res.server_info.model });
      }
    } catch (err: any) {
      if (request === probeSeq.current) setProbeError(err?.message || "探测失败");
    } finally {
      if (request === probeSeq.current) setProbeBusy(false);
    }
  };

  const toggleDataset = (name: string) => {
    onFormChange((prev) => ({
      ...prev,
      dsSelected: prev.dsSelected.includes(name)
        ? prev.dsSelected.filter((x) => x !== name)
        : [...prev.dsSelected, name],
    }));
  };

  const focusField = (fieldId?: string) => {
    if (!fieldId) return;
    if (advancedIds.has(fieldId)) {
      setAdvanceFocus(fieldId);
      setAdvOpen(true);
      return;
    }
    if (fieldId === "suite-switches") setCustomOpen(true);
    window.requestAnimationFrame(() => {
      const field = document.getElementById(fieldId === "job-headers" ? "job-api-key" : fieldId);
      const focusable = field?.matches("button,input,textarea,[tabindex]") ? field : field?.querySelector<HTMLElement>("input,button");
      focusable?.focus();
      field?.scrollIntoView({ block: "nearest" });
    });
  };

  const handleServerValidate = async () => {
    setValidateMsg(null);
    const built = liveBuild;
    if (!built.ok || !built.payload) {
      setFieldErrors(built.errors);
      focusField(built.firstErrorField);
      return;
    }
    setFieldErrors({});
    const request = ++validationSeq.current;
    setValidateBusy(true);
    try {
      const res = await validateJobPayload(built.payload);
      if (request !== validationSeq.current) return;
      setValidateMsg({
        ok: true,
        msg: `参数校验通过：${res.preview.step_count} 个步骤，共 ${res.preview.total_load_points} 个性能负载点`,
      });
    } catch (err: any) {
      if (request !== validationSeq.current) return;
      setValidateMsg({
        ok: false,
        msg: err instanceof ApiError && err.field ? `[${err.field}] ${err.message}` : err?.message || "校验失败",
      });
    } finally {
      setValidateBusy(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (submitBusy || validateBusy) return;
    setSubmitError(null);
    setValidateMsg(null);
    setRefreshWarning(null);

    const built = liveBuild;
    if (!built.ok || !built.payload) {
      setFieldErrors(built.errors);
      focusField(built.firstErrorField);
      return;
    }
    if (
      !form.yamlMode &&
      !form.preservedStepMode &&
      form.simpleFormLossWarnings.length > 0 &&
      !confirmSimpleLoss
    ) {
      setFieldErrors((prev) => ({
        ...prev,
        "confirm-simple-loss": "请先勾选确认丢弃原任务步骤/字段，或恢复完整复用步骤",
      }));
      focusField("confirm-simple-loss");
      return;
    }
    setFieldErrors({});
    setSubmitBusy(true);

    let createdJob: JobRecord;
    try {
      createdJob = await submitJobPayload(built.payload);
    } catch (err: any) {
      if (err instanceof ApiError && err.field) {
        setSubmitError(`[${err.field}] ${err.message}`);
      } else {
        setSubmitError(err?.message || "提交任务失败");
      }
      setSubmitBusy(false);
      return;
    }

    // S06 critical rule: immediately lock in job_id once POST /api/jobs succeeds!
    // If subsequent list refresh fails, NEVER report submit failure or trigger resubmission.
    setSubmittedJob(createdJob);
    setSubmitBusy(false);

    try {
      const res = await onJobCreated(createdJob);
      if (res.refreshError) {
        setRefreshWarning(res.refreshError);
      }
    } catch (err: any) {
      setRefreshWarning(err?.message || "任务列表刷新失败");
    }
  };

  const handleRetryRefresh = async () => {
    setRetryingRefresh(true);
    try {
      const res = await onRetryRefreshAfterSubmit();
      setRefreshWarning(res.refreshError || null);
    } catch (err: any) {
      setRefreshWarning(err?.message || "刷新仍失败");
    } finally {
      setRetryingRefresh(false);
    }
  };

  const errId = (id: string) => `${id}-error`;

  return (
    <div className="launch-view flex flex-col gap-5">
      <div className="flex flex-wrap items-center justify-end gap-2">
        <span id="launch-form-heading" className="sr-only">发起测试</span>
        <Button size="sm" className="jump-plan" onClick={() => {
          document.getElementById("execution-plan")?.focus();
          document.getElementById("execution-plan")?.scrollIntoView({ block: "nearest" });
        }}>
          <ListChecks className="size-4" aria-hidden="true" />查看计划
        </Button>
        {onOpenImportResults && (
          <Button type="button" variant="secondary" size="sm" onClick={onOpenImportResults}>
            <Upload className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
            <span>导入离线结果</span>
          </Button>
        )}
        <Button variant="secondary" size="sm" onClick={() => setAdvOpen(true)}>
          <SlidersHorizontal className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
          <span>高级参数</span>
          {advCustomizedCount > 0 && <Badge tone="brand">{advCustomizedCount}</Badge>}
        </Button>
      </div>

      {/* Reused Config Banner (S09: never auto-submits, never carries old credentials) */}
      {reusedFromJob && (
        <div
          role="status"
          className="rounded-[12px] border border-[var(--brand)] bg-[var(--brand-soft)] px-4 py-3 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--text)]"
        >
          <div className="flex flex-col gap-0.5">
            <span className="font-semibold">
              已从历史任务 <code className="tabular-mono">{reusedFromJob.job_id}</code> 复用脱敏配置（未携带旧凭据，未自动提交）
            </span>
            <span className="text-[var(--text-sec)]">
              原目标：{reusedFromJob.session_name || reusedFromJob.session_id}
              {reusedFromJob.revision ? ` · 版本 ${reusedFromJob.revision}` : ""}
              {preset.baseUrl && reusedFromJob.base_url && preset.baseUrl !== reusedFromJob.base_url
                ? ` → 已切换目标 ${preset.baseUrl}`
                : " · 可更换目标服务或版本标识后提交复跑"}
            </span>
          </div>
          <Button variant="ghost" size="sm" onClick={onClearReusedBanner}>
            知道了
          </Button>
        </div>
      )}

      {/* Post-Submit Success & Isolated Refresh Warning Banner (S06) */}
      {liveSubmittedJob && (
        <div ref={successRef}
          role="status"
          className="rounded-[12px] border border-[var(--emerald)] bg-[var(--emerald-soft)] px-4 py-3.5 flex flex-col gap-2.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2 text-sm font-bold text-[var(--emerald)]">
              <CheckCircle2 className="w-4 h-4 shrink-0" strokeWidth={1.75} aria-hidden="true" />
              <span>
                已提交 <code className="tabular-mono [overflow-wrap:anywhere]">{liveSubmittedJob.job_id}</code>
              </span>
              <JobStatus job={liveSubmittedJob} />
              {liveSubmittedJob.status === "running" && (
                <span className="tabular-nums">{liveSubmittedJob.progress?.pct ?? 0}%</span>
              )}
              {liveSubmittedJob.progress?.live_tps != null && (
                <Badge tone="brand" className="tabular-mono text-xs font-extrabold px-2 py-0.5">
                  <Zap className="w-3.5 h-3.5" strokeWidth={2} aria-hidden="true" />
                  <span>{liveSubmittedJob.status === "running" ? "实时吞吐" : "输出吞吐"} {fmtNum(liveSubmittedJob.progress.live_tps, 1)} tok/s</span>
                </Badge>
              )}
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <Button variant="primary" size="sm" onClick={() => onOpenJobConsole(liveSubmittedJob.job_id)}>
                <Terminal className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                <span>打开任务日志</span>
              </Button>
              <Button variant="secondary" size="sm" onClick={onOpenHistory}>
                <History className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                <span>查看任务历史</span>
              </Button>
              <Button
                variant="secondary"
                size="sm"
                onClick={() =>
                  onOpenSessionInCompare(
                    liveSubmittedJob.session_id,
                    liveSubmittedJob.job_id,
                    liveSubmittedJob.job_type === "eval_dataset" ||
                      liveSubmittedJob.job_type === "eval_logits" ||
                      liveSubmittedJob.job_type === "eval_hidden_states" ||
                      liveSubmittedJob.job_type === "badcase"
                      ? "correctness"
                      : "perf"
                  )
                }
              >
                <GitCompareArrows className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                <span>进入对比页</span>
              </Button>
            </div>
          </div>

          <div className="flex flex-col gap-1.5">
            <progress
              className="studio-progress"
              aria-label="当前任务执行进度"
              max={100}
              value={
                liveSubmittedJob.status === "succeeded"
                  ? 100
                  : liveSubmittedJob.progress?.pct ?? 0
              }
              data-tone={
                liveSubmittedJob.status === "failed"
                  ? "danger"
                  : liveSubmittedJob.status === "succeeded"
                  ? "success"
                  : "brand"
              }
            />
            {Array.isArray(liveSubmittedJob.progress?.steps) &&
              liveSubmittedJob.progress.steps.length > 0 && (
                <ol className="m-0 p-0 list-none flex flex-wrap items-center gap-1.5 text-[11px]">
                  {liveSubmittedJob.progress.steps.map((st: any, idx: number) => (
                    <li
                      key={`${st.type || "step"}-${idx}`}
                      aria-current={st.status === "running" ? "step" : undefined}
                      className={cn(
                        "inline-flex items-center gap-1 rounded-[6px] border px-2 py-0.5 tabular-mono font-medium",
                        st.status === "succeeded"
                          ? "border-[var(--emerald)]/40 bg-[var(--surface)] text-[var(--emerald)]"
                          : st.status === "failed"
                          ? "border-[var(--crimson)]/40 bg-[var(--crimson-soft)] text-[var(--crimson)]"
                          : st.status === "running"
                          ? "border-[var(--brand)] bg-[var(--brand-soft)] text-[var(--brand)] font-semibold"
                          : "border-[var(--border)] bg-[var(--surface)]/70 text-[var(--text-muted)]"
                      )}
                    >
                      <span>
                        {idx + 1}. {st.type}
                      </span>
                      <span>
                        {st.status === "succeeded"
                          ? "✓"
                          : st.status === "failed"
                          ? "✕"
                          : st.status === "running"
                          ? "…"
                          : "待执行"}
                      </span>
                    </li>
                  ))}
                </ol>
              )}
          </div>

          {refreshWarning && (
            <div className="rounded-[8px] border border-[var(--amber)] bg-[var(--amber-soft)] px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--amber)]">
              <span className="inline-flex items-center gap-1.5 font-medium">
                <AlertTriangle className="w-3.5 h-3.5 shrink-0" strokeWidth={1.75} aria-hidden="true" />
                <span>任务已成功入队，但刷新列表失败（{refreshWarning}）。请勿重复提交。</span>
              </span>
              <Button variant="secondary" size="sm" loading={retryingRefresh} onClick={handleRetryRefresh}>
                <RefreshCw className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
                <span>重试刷新</span>
              </Button>
            </div>
          )}
        </div>
      )}

      {/* Main Flat Workbench Form */}
      <form
        noValidate
        onSubmit={handleSubmit}
        aria-labelledby="launch-form-heading"
        className="launch-layout"
      >
        <div className={cn(cardClass, "launch-fields divide-y divide-[var(--border)]")}>
        {/* Zone 1: Service, Model, Version & Session Ownership */}
        <div className="p-5 flex flex-col gap-4">
          <h2>测试目标</h2>
          <div className="target-grid">
            <div className="flex flex-col gap-1.5">
              <Label htmlFor="job-online-trigger">在线服务</Label>
              <Select value={targetChanged ? "" : preset.onlineTarget} onValueChange={handleSelectOnline}>
                <SelectTrigger id="job-online-trigger" className="tabular-mono" aria-invalid={targetChanged}
                  aria-describedby={targetChanged ? "service-change" : undefined}>
                  <SelectValue placeholder="选择在线服务或手动填写" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value={MANUAL_TARGET_VALUE}>手动输入地址</SelectItem>
                  {targets.map((t) => (
                    <SelectItem key={t.label} value={t.label} className="tabular-mono">
                      {t.label} · {t.model || t.session_name || t.base_url}
                      {t.revision ? ` (${t.revision})` : ""}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              {targetChanged && (
                <p id="service-change" className="text-xs text-[var(--crimson)]" role="alert">
                  {liveBuild.errors["job-online-trigger"]}
                </p>
              )}
            </div>
            <div className="flex flex-col gap-1.5">
              <Label htmlFor="job-base-url">服务地址</Label>
              <div className="flex gap-2">
                <Input
                  id="job-base-url"
                  type="url"
                  placeholder="http://127.0.0.1:30000"
                  value={preset.baseUrl}
                  onChange={(e) => {
                    const baseUrl = e.target.value;
                    const keepTarget = selectedOnlineTarget?.base_url.startsWith("push://") ||
                      selectedOnlineTarget?.base_url.replace(/\/+$/, "") === baseUrl.trim().replace(/\/+$/, "");
                    onPresetChange({
                      ...preset, baseUrl, onlineTarget: keepTarget ? preset.onlineTarget : MANUAL_TARGET_VALUE,
                    });
                    if (fieldErrors["job-base-url"]) {
                      setFieldErrors((p) => {
                        const n = { ...p };
                        delete n["job-base-url"];
                        return n;
                      });
                    }
                  }}
                  aria-invalid={fieldErrors["job-base-url"] ? "true" : "false"}
                  aria-describedby={fieldErrors["job-base-url"] ? errId("job-base-url") : undefined}
                  autoCorrect="off"
                  autoCapitalize="none"
                  spellCheck={false}
                  className={cn("tabular-mono flex-1", fieldErrors["job-base-url"] && "border-[var(--crimson)]")}
                />
                <Button variant="secondary" loading={probeBusy} onClick={handleProbe}>
                  <Radar className="w-4 h-4" strokeWidth={1.75} aria-hidden="true" />
                  <span>探测</span>
                </Button>
              </div>
              {fieldErrors["job-base-url"] && (
                <span id={errId("job-base-url")} className="text-xs text-[var(--crimson)]">
                  {fieldErrors["job-base-url"]}
                </span>
              )}
              {selectedOnlineTarget?.base_url.startsWith("push://") && !preset.baseUrl.trim() && !fieldErrors["job-base-url"] && (
                <span className="text-xs text-[var(--amber)]">
                  该服务仅推送指标，请填写可直接访问的推理地址。
                </span>
              )}
            </div>

            <div className="flex flex-col gap-1.5">
              <Label htmlFor="job-model">模型名称</Label>
              <Input
                id="job-model"
                placeholder="留空时自动探测"
                value={preset.model}
                onChange={(e) => onPresetChange({ ...preset, model: e.target.value })}
                autoCorrect="off"
                autoCapitalize="none"
                spellCheck={false}
                className="tabular-mono"
              />
            </div>

            <div className="flex flex-col gap-1.5">
              <Label htmlFor="job-revision">版本标识</Label>
              <Input
                id="job-revision"
                placeholder="例如 fp8-tp4"
                value={preset.revision}
                onChange={(e) => onPresetChange({ ...preset, revision: e.target.value })}
                autoCorrect="off"
                autoCapitalize="none"
                spellCheck={false}
                className="tabular-mono"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-start gap-x-6 gap-y-2">
          <button type="button" className="disclosure" aria-expanded={sessionOpen}
            aria-controls="launch-session-options" onClick={() => setSessionOpen(!sessionOpen)}>
            {form.forceNew ? "新建独立会话" : "会话设置"}<ChevronDown aria-hidden="true" />
          </button>
          <div id="launch-session-options" hidden={!sessionOpen} className="w-full">
          <div className="target-grid items-center">
            <div className="flex flex-col gap-1.5">
              <Label htmlFor="job-session-name">归档会话名称</Label>
              <Input
                id="job-session-name"
                placeholder="留空按模型、版本与目标自动命名"
                value={preset.sessionName}
                onChange={(e) => onPresetChange({ ...preset, sessionName: e.target.value })}
                autoCorrect="off"
                autoCapitalize="none"
                spellCheck={false}
                className="tabular-mono"
              />
            </div>

            <div className="flex flex-col gap-1.5 pt-2 md:pt-5">
              <div className="flex items-center gap-2.5">
                <Switch
                  id="job-force-new"
                  checked={form.forceNew}
                  onCheckedChange={(v) => setField("forceNew", v)}
                />
                <Label htmlFor="job-force-new" className="cursor-pointer font-medium">
                  新建独立会话
                </Label>
              </div>
              <div className="text-xs text-[var(--text-muted)]">
                {form.forceNew
                  ? "本次提交将创建新的会话归档。"
                  : matchingOnlineSession
                  ? `将复用会话「${matchingOnlineSession.name}」`
                  : "提交时将为此服务创建新会话。"}
              </div>
            </div>
          </div>

          </div>
          <BackendAuthHeadersEditor
            apiKey={form.apiKey}
            onApiKeyChange={(val) => setField("apiKey", val)}
            headers={form.customHeaders}
            onHeadersChange={(rows) => {
              setField("customHeaders", rows);
              if (fieldErrors["job-headers"]) {
                setFieldErrors((prev) => {
                  const next = { ...prev };
                  delete next["job-headers"];
                  return next;
                });
              }
            }}
            error={fieldErrors["job-headers"]}
          />
          </div>

          {versionMismatchHint && (
            <div className="rounded-[8px] border border-[var(--amber)] bg-[var(--amber-soft)] px-3 py-2 text-xs text-[var(--amber)] flex items-center gap-2">
              <AlertTriangle className="w-3.5 h-3.5 shrink-0" strokeWidth={1.75} aria-hidden="true" />
              <span>{versionMismatchHint}</span>
            </div>
          )}

          {(probeInfo || probeError) && (
            <div
              role="status"
              className="rounded-[8px] bg-[var(--surface-subtle)] px-3.5 py-2.5 text-xs tabular-mono text-[var(--text-sec)]"
            >
              {probeError ? (
                <span className="text-[var(--crimson)]">探测失败: {probeError}</span>
              ) : (
                <div className="flex flex-col gap-2">
                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                    <Badge tone={probeInfo.server_info?.reachable ? "success" : "danger"}>
                      {probeInfo.server_info?.reachable ? "推理接口可达" : "推理接口不可达"}
                    </Badge>
                    {probeInfo.server_info?.engine && <span>{probeInfo.server_info.engine}</span>}
                    {probeInfo.server_info?.model && <span>{probeInfo.server_info.model}</span>}
                    <span>监控指标{probeInfo.metrics_available ? "可用" : "不可用"}</span>
                  </div>
                  {probeInfo.server_info?.server_args && Object.keys(probeInfo.server_info.server_args).length > 0 && (
                    <details>
                      <summary className="cursor-pointer text-[var(--brand)]">查看服务启动参数</summary>
                      <pre className="mt-2 max-h-52 overflow-auto whitespace-pre-wrap [overflow-wrap:anywhere]">
                        {JSON.stringify(probeInfo.server_info.server_args, null, 2)}
                      </pre>
                    </details>
                  )}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Presets and optional step selection */}
        <div className="p-5 flex flex-col gap-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2>测试类型</h2>
            {!form.yamlMode && !form.preservedStepMode && (
              <button type="button" className="disclosure" aria-expanded={customOpen}
                aria-controls="suite-switches" onClick={() => setCustomOpen(!customOpen)}>
                自定义组合<ChevronDown aria-hidden="true" />
              </button>
            )}
          </div>
          <div className="preset-options" role="group" aria-label="测试预设">
            {([
              { id: "perf", label: "性能压测" },
              { id: "correctness", label: "正确性评测" },
              { id: "combined", label: "性能 + 正确性" },
              { id: "release", label: "上线前全量校验" },
              { id: "stress", label: "带压评测" },
            ] as const).map((item) => (
              <button key={item.id} type="button" aria-pressed={activePreset === item.id}
                onClick={() => {
                  setCustomOpen(false);
                  onFormChange((prev) => chooseLaunchPreset(prev, item.id));
                }}>
                {item.label}
              </button>
            ))}
            <button type="button" aria-pressed={form.yamlMode} onClick={() =>
              onFormChange((prev) => ({
                ...prev, yamlMode: !prev.yamlMode,
                preservedStepMode: !prev.yamlMode ? false : prev.preservedStepMode,
              }))}>
              <FileCode2 className="size-4" aria-hidden="true" />YAML
            </button>
              {form.preservedSteps && form.preservedSteps.length > 0 && (
                <button
                  type="button"
                  aria-pressed={form.preservedStepMode}
                  onClick={() =>
                    onFormChange((prev) => ({
                      ...prev,
                      yamlMode: false,
                      preservedStepMode: !prev.preservedStepMode,
                    }))
                  }
                  className={cn(
                    "inline-flex items-center gap-1.5 px-3 py-1.5 rounded-[7px] border text-xs font-semibold cursor-pointer transition-colors",
                    form.preservedStepMode
                      ? "border-[var(--brand)] bg-[var(--brand-soft)] text-[var(--brand)]"
                      : "border-[var(--amber)] bg-[var(--amber-soft)] text-[var(--amber)]"
                  )}
                >
                  <span>完整复用步骤 ({form.preservedSteps.length} 步)</span>
                </button>
              )}
          </div>
          {!form.yamlMode && !form.preservedStepMode && customOpen && (
            <div id="suite-switches" className="suite-switches">
              {[
                { id: "sw-bench", label: "性能压测", checked: form.enableBench, key: "enableBench" as const, disabled: false },
                { id: "sw-eval-ds", label: "数据集评测", checked: form.enableEvalDs, key: "enableEvalDs" as const, disabled: false },
                { id: "sw-logits", label: "Logits 数值对齐", checked: form.enableLogits, key: "enableLogits" as const, disabled: false },
                { id: "sw-badcase", label: "Badcase 回归集", checked: form.enableBadcase, key: "enableBadcase" as const, disabled: false },
                {
                  id: "sw-hidden",
                  label: hiddenStatesSupported ? "Hidden States 对齐" : "Hidden States (缺 numpy)",
                  checked: form.enableHidden,
                  key: "enableHidden" as const,
                  disabled: !hiddenStatesSupported,
                },
                { id: "sw-slo", label: "SLO 容量搜索", checked: form.enableSlo, key: "enableSlo" as const, disabled: false },
                { id: "sw-stress", label: "带压正确性", checked: form.enableStress, key: "enableStress" as const, disabled: false },
              ].map((item) => (
                <label
                  key={item.id}
                  htmlFor={item.id}
                  className={cn(
                    "flex items-center justify-between gap-2 rounded-[8px] border px-3 py-2.5 transition-colors",
                    item.disabled ? "opacity-55 cursor-not-allowed" : "cursor-pointer",
                    item.checked
                      ? "border-[var(--brand)] bg-[var(--brand-soft)] text-[var(--text)]"
                      : "border-[var(--control-border)] bg-[var(--control-bg)] text-[var(--text-sec)] hover:border-[var(--control-border-hover)]"
                  )}
                >
                  <span className="text-xs font-semibold">{item.label}</span>
                  <Switch
                    id={item.id}
                    disabled={item.disabled}
                    checked={item.checked}
                    onCheckedChange={(v) => setField(item.key, v)}
                  />
                </label>
              ))}
            </div>
          )}
          {fieldErrors["suite-switches"] && (
            <span className="text-xs text-[var(--crimson)]">{fieldErrors["suite-switches"]}</span>
          )}
        </div>

        {/* YAML Suite Editor Mode (S09) */}
        {form.yamlMode && (
          <div className="p-5 flex flex-col gap-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <Label htmlFor="job-yaml-config">YAML 测试套件配置（与 aib run 共享格式）</Label>
              <div>
                <input
                  id={yamlFileInputId}
                  type="file"
                  accept=".yaml,.yml"
                  className="sr-only"
                  onChange={(e) => handleLoadYamlFile(e.target.files, "yamlText")}
                />
                <label
                  htmlFor={yamlFileInputId}
                  className="inline-flex items-center gap-1.5 rounded-[7px] border border-[var(--control-border)] bg-[var(--control-bg)] px-2.5 py-1 text-xs font-semibold text-[var(--text-sec)] hover:border-[var(--brand)] cursor-pointer transition-colors"
                >
                  <Upload className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                  <span>上传本地 suite.yaml</span>
                </label>
              </div>
            </div>
            <textarea
              id="job-yaml-config"
              rows={11}
              value={form.yamlText}
              onChange={(e) => setField("yamlText", e.target.value)}
              aria-invalid={fieldErrors["job-yaml-config"] ? "true" : "false"}
              aria-describedby={fieldErrors["job-yaml-config"] ? errId("job-yaml-config") : undefined}
              placeholder={`model: demo-model\nseed: 42\nrepeat: 3\nperformance:\n  - name: short\n    input_len: 1024\n    output_len: 256\n    num_requests: 24\n    concurrency: [1, 8]\ncorrectness:\n  - dataset: gsm8k\n    num_shots: 0\n    num_questions: 10`}
              className="w-full rounded-[8px] border border-[var(--control-border)] bg-[var(--control-bg)] p-3 text-xs tabular-mono text-[var(--text)]"
            />
            {fieldErrors["job-yaml-config"] && (
              <span id={errId("job-yaml-config")} className="text-xs text-[var(--crimson)]">
                {fieldErrors["job-yaml-config"]}
              </span>
            )}
          </div>
        )}

        {/* Preserved Full-Step Reuse Mode (F07) */}
        {!form.yamlMode && form.preservedStepMode && form.preservedSteps && (
          <div id="preserved-steps" className="p-5 flex flex-col gap-3">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h3 className="text-[13.5px] font-bold m-0 text-[var(--text)]">
                  完整复用步骤计划（共 {form.preservedSteps.length} 步，严格保留原顺序与全部非敏感参数）
                </h3>
                <p className="text-xs text-[var(--text-muted)] m-0 mt-1">
                  因以下原因自动启用完整步骤模式，避免普通表单悄悄删减测试内容：
                  {form.preservedReasons.join("；")}
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <Button
                  type="button"
                  variant="secondary"
                  size="sm"
                  onClick={() => setShowStepsJson((v) => !v)}
                >
                  {showStepsJson ? "收起步骤 JSON" : "查看 / 编辑步骤 JSON"}
                </Button>
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  onClick={() => setField("preservedStepMode", false)}
                >
                  改为普通表单编辑（有字段丢失提示）
                </Button>
              </div>
            </div>

            <ol className="m-0 pl-5 flex flex-col gap-1.5 text-xs tabular-mono text-[var(--text)]">
              {form.preservedSteps.map((step, i) => (
                <li
                  key={i}
                  className="rounded-[7px] border border-[var(--border)] bg-[var(--surface-subtle)]/55 px-3 py-2"
                >
                  {formatPreservedStepSummary(step, i)}
                </li>
              ))}
            </ol>

            {showStepsJson && (
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="preserved-steps-json">步骤列表 JSON（修改后点击“应用 JSON”）</Label>
                <textarea
                  id="preserved-steps-json"
                  rows={10}
                  value={stepsJsonText}
                  onChange={(e) => {
                    setStepsJsonText(e.target.value);
                    setStepsJsonError(null);
                  }}
                  aria-invalid={stepsJsonError ? "true" : "false"}
                  aria-describedby={stepsJsonError ? "preserved-steps-json-err" : undefined}
                  className="w-full rounded-[8px] border border-[var(--control-border)] bg-[var(--control-bg)] p-3 text-xs tabular-mono text-[var(--text)]"
                />
                {stepsJsonError && (
                  <span id="preserved-steps-json-err" role="alert" className="text-xs text-[var(--crimson)]">
                    {stepsJsonError}
                  </span>
                )}
                <div>
                  <Button
                    type="button"
                    variant="secondary"
                    size="sm"
                    onClick={() => {
                      try {
                        const parsed = JSON.parse(stepsJsonText);
                        if (
                          !Array.isArray(parsed) ||
                          parsed.length === 0 ||
                          parsed.some((s: any) => !s || typeof s.type !== "string" || typeof s.params !== "object")
                        ) {
                          setStepsJsonError("必须为非空步骤数组，每项包含 type (string) 与 params (object)");
                          return;
                        }
                        setField("preservedSteps", parsed as PreservedSuiteStep[]);
                        setStepsJsonError(null);
                      } catch {
                        setStepsJsonError("JSON 解析失败，请检查语法");
                      }
                    }}
                  >
                    应用步骤 JSON
                  </Button>
                </div>
              </div>
            )}

            {fieldErrors["preserved-steps"] && (
              <span role="alert" className="text-xs text-[var(--crimson)]">
                {fieldErrors["preserved-steps"]}
              </span>
            )}
          </div>
        )}

        {/* Persistent screen-reader live region so switching to lossy simple-form mode always announces reliably */}
        <div role="status" aria-live="polite" className="sr-only">
          {!form.yamlMode && !form.preservedStepMode && form.simpleFormLossWarnings.length > 0
            ? `已切回普通表单模式，存在 ${form.simpleFormLossWarnings.length} 项步骤或字段丢失提示，提交前需勾选确认或恢复完整步骤。`
            : ""}
        </div>

        {/* Explicit Warning Before Submit if User Switched from Full-Step Mode to Simple Form (F07) */}
        {!form.yamlMode && !form.preservedStepMode && form.simpleFormLossWarnings.length > 0 && (
          <div className="mx-5 my-3 rounded-[10px] border border-[var(--amber)] bg-[var(--amber-soft)] px-4 py-3 text-xs text-[var(--amber)] flex flex-col gap-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-col gap-1.5">
                <span className="inline-flex items-center gap-1.5 font-bold">
                  <AlertTriangle className="w-4 h-4 shrink-0" strokeWidth={1.75} aria-hidden="true" />
                  <span>注意：当前已切回普通表单模式，直接提交会丢失原历史任务中的以下步骤或字段：</span>
                </span>
                <ul className="m-0 pl-5 flex flex-col gap-0.5">
                  {form.simpleFormLossWarnings.map((w, i) => (
                    <li key={i}>{w}</li>
                  ))}
                </ul>
              </div>
              {form.preservedSteps && form.preservedSteps.length > 0 && (
                <Button
                  type="button"
                  variant="secondary"
                  size="sm"
                  onClick={() => setField("preservedStepMode", true)}
                >
                  恢复完整复用步骤 ({form.preservedSteps.length} 步)
                </Button>
              )}
            </div>
            <div className="pt-1 border-t border-[var(--amber)]/30 flex flex-col gap-1">
              <div className="flex items-center gap-2">
                <input
                  id="confirm-simple-loss"
                  type="checkbox"
                  checked={confirmSimpleLoss}
                  onChange={(e) => {
                    const checked = e.target.checked;
                    setConfirmSimpleLoss(checked);
                    if (checked && fieldErrors["confirm-simple-loss"]) {
                      setFieldErrors((prev) => {
                        const next = { ...prev };
                        delete next["confirm-simple-loss"];
                        return next;
                      });
                    }
                  }}
                  aria-invalid={fieldErrors["confirm-simple-loss"] ? "true" : "false"}
                  aria-describedby={fieldErrors["confirm-simple-loss"] ? errId("confirm-simple-loss") : undefined}
                  className="h-4 w-4 cursor-pointer accent-[var(--amber)]"
                />
                <label htmlFor="confirm-simple-loss" className="font-semibold cursor-pointer">
                  我已确认上述步骤/字段会被丢弃，仍按普通表单提交
                </label>
              </div>
              {fieldErrors["confirm-simple-loss"] && (
                <span
                  id={errId("confirm-simple-loss")}
                  role="alert"
                  className="text-xs font-semibold text-[var(--crimson)]"
                >
                  {fieldErrors["confirm-simple-loss"]}
                </span>
              )}
            </div>
          </div>
        )}

        {/* Zone 3: Performance Bench Parameters (Explicit Concurrency vs QPS) */}
        {!form.yamlMode && !form.preservedStepMode && form.enableBench && (
          <div className="p-5 flex flex-col gap-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h3 className="text-[13.5px] font-bold m-0 text-[var(--text)]">负载设置</h3>
              <Tabs
                value={form.loadMode}
                onValueChange={(v) => setField("loadMode", v as "concurrency" | "qps")}
              >
                <TabsList aria-label="负载施压模式">
                  <TabsTrigger value="concurrency">闭环并发</TabsTrigger>
                  <TabsTrigger value="qps">开环 QPS</TabsTrigger>
                </TabsList>
              </Tabs>
            </div>

            <div className="workload-grid">
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="b-dataset-trigger">负载数据集</Label>
                <Select value={form.bDataset} onValueChange={handleBenchDatasetChange}>
                  <SelectTrigger id="b-dataset-trigger">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="random">随机合成 (random)</SelectItem>
                    <SelectItem value="gsm8k">gsm8k</SelectItem>
                    <SelectItem value="gpqa">gpqa</SelectItem>
                    <SelectItem value="sharegpt">sharegpt</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              {form.loadMode === "concurrency" ? (
                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="b-conc">并发度（空格或逗号分隔）</Label>
                  <Input
                    id="b-conc"
                    value={form.bConc}
                    onChange={(e) => setField("bConc", e.target.value)}
                    aria-invalid={fieldErrors["b-conc"] ? "true" : "false"}
                    aria-describedby={fieldErrors["b-conc"] ? errId("b-conc") : undefined}
                    placeholder="1 8 32"
                    className={cn("tabular-mono", fieldErrors["b-conc"] && "border-[var(--crimson)]")}
                  />
                  {fieldErrors["b-conc"] && (
                    <span id={errId("b-conc")} className="text-xs text-[var(--crimson)]">
                      {fieldErrors["b-conc"]}
                    </span>
                  )}
                </div>
              ) : (
                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="b-qps">目标 QPS（请求/秒）</Label>
                  <Input
                    id="b-qps"
                    value={form.bQps}
                    onChange={(e) => setField("bQps", e.target.value)}
                    aria-invalid={fieldErrors["b-qps"] ? "true" : "false"}
                    aria-describedby={fieldErrors["b-qps"] ? errId("b-qps") : undefined}
                    placeholder="2 4 8"
                    className={cn("tabular-mono", fieldErrors["b-qps"] && "border-[var(--crimson)]")}
                  />
                  {fieldErrors["b-qps"] && (
                    <span id={errId("b-qps")} className="text-xs text-[var(--crimson)]">
                      {fieldErrors["b-qps"]}
                    </span>
                  )}
                  <div className="flex items-center gap-2 mt-1">
                    <Switch
                      id="b-qps-cap-sw"
                      checked={form.bQpsCapEnabled}
                      onCheckedChange={(v) => setField("bQpsCapEnabled", v)}
                    />
                    <Label htmlFor="b-qps-cap-sw" className="text-xs cursor-pointer">
                      同时限制最大并发上限
                    </Label>
                  </div>
                  {form.bQpsCapEnabled && (
                    <>
                      <Input
                        id="b-qps-cap"
                        aria-label="最大并发上限"
                        value={form.bQpsConcCap}
                        onChange={(e) => setField("bQpsConcCap", e.target.value)}
                        aria-invalid={fieldErrors["b-qps-cap"] ? "true" : "false"}
                        aria-describedby={fieldErrors["b-qps-cap"] ? errId("b-qps-cap") : undefined}
                        placeholder="例如: 16"
                        className={cn("tabular-mono", fieldErrors["b-qps-cap"] && "border-[var(--crimson)]")}
                      />
                      {fieldErrors["b-qps-cap"] && (
                        <span id={errId("b-qps-cap")} className="text-xs text-[var(--crimson)]">
                          {fieldErrors["b-qps-cap"]}
                        </span>
                      )}
                    </>
                  )}
                </div>
              )}

              <div className="flex flex-col gap-1.5">
                <Label htmlFor="b-num-req">
                  {form.bDataset === "random" ? "每轮请求数" : "每轮请求数 (留空全量)"}
                </Label>
                <Input
                  id="b-num-req"
                  type="number"
                  min={1}
                  value={form.bNumReq}
                  onChange={(e) => setField("bNumReq", e.target.value)}
                  placeholder={form.bDataset === "random" ? "64" : "留空表示全部数据集"}
                  aria-invalid={fieldErrors["b-num-req"] ? "true" : "false"}
                  aria-describedby={fieldErrors["b-num-req"] ? errId("b-num-req") : undefined}
                  className={cn("tabular-mono", fieldErrors["b-num-req"] && "border-[var(--crimson)]")}
                />
                {form.bDataset !== "random" && !fieldErrors["b-num-req"] && (
                  <span className="text-[11px] text-[var(--text-muted)]">
                    不设置（留空）表示使用 {form.bDataset} 全部数据集
                  </span>
                )}
                {fieldErrors["b-num-req"] && (
                  <span id={errId("b-num-req")} className="text-xs text-[var(--crimson)]">
                    {fieldErrors["b-num-req"]}
                  </span>
                )}
              </div>

              {form.bDataset === "random" && (
                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="b-in-len">输入长度 (tokens)</Label>
                  <Input
                    id="b-in-len"
                    type="number"
                    min={1}
                    value={form.bInLen}
                    onChange={(e) => setField("bInLen", e.target.value)}
                    aria-invalid={fieldErrors["b-in-len"] ? "true" : "false"}
                    aria-describedby={fieldErrors["b-in-len"] ? errId("b-in-len") : undefined}
                    className={cn("tabular-mono", fieldErrors["b-in-len"] && "border-[var(--crimson)]")}
                  />
                  {fieldErrors["b-in-len"] && (
                    <span id={errId("b-in-len")} className="text-xs text-[var(--crimson)]">
                      {fieldErrors["b-in-len"]}
                    </span>
                  )}
                </div>
              )}

              <div className="flex flex-col gap-1.5">
                <Label htmlFor="b-out-len">
                  {form.bDataset === "random" ? "输出长度 (tokens)" : "最大输出长度 (tokens)"}
                </Label>
                <Input
                  id="b-out-len"
                  type="number"
                  min={form.bDataset === "random" ? 0 : 1}
                  value={form.bOutLen}
                  onChange={(e) => setField("bOutLen", e.target.value)}
                  aria-invalid={fieldErrors["b-out-len"] ? "true" : "false"}
                  aria-describedby={fieldErrors["b-out-len"] ? errId("b-out-len") : undefined}
                  className={cn("tabular-mono", fieldErrors["b-out-len"] && "border-[var(--crimson)]")}
                />
                {form.bDataset !== "random" && !fieldErrors["b-out-len"] && (
                  <span className="text-[11px] text-[var(--text-muted)]">
                    输入长度由 {form.bDataset} 数据集决定，仅限制最大生成 token 数
                  </span>
                )}
                {fieldErrors["b-out-len"] && (
                  <span id={errId("b-out-len")} className="text-xs text-[var(--crimson)]">
                    {fieldErrors["b-out-len"]}
                  </span>
                )}
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="b-repeat">重复轮数</Label>
                  <Input
                    id="b-repeat"
                    type="number"
                    min={1}
                    value={form.bRepeat}
                    onChange={(e) => setField("bRepeat", e.target.value)}
                    aria-invalid={fieldErrors["b-repeat"] ? "true" : "false"}
                    aria-describedby={fieldErrors["b-repeat"] ? errId("b-repeat") : undefined}
                    className={cn("tabular-mono", fieldErrors["b-repeat"] && "border-[var(--crimson)]")}
                  />
                  {fieldErrors["b-repeat"] && (
                    <span id={errId("b-repeat")} className="text-xs text-[var(--crimson)]">
                      {fieldErrors["b-repeat"]}
                    </span>
                  )}
                </div>

                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="b-warmup">预热请求数</Label>
                  <Input
                    id="b-warmup"
                    title="设置为 0 可关闭预热"
                    type="number"
                    min={0}
                    value={form.bWarmup}
                    onChange={(e) => setField("bWarmup", e.target.value)}
                    aria-invalid={fieldErrors["b-warmup"] ? "true" : "false"}
                    aria-describedby={fieldErrors["b-warmup"] ? errId("b-warmup") : undefined}
                    className={cn("tabular-mono", fieldErrors["b-warmup"] && "border-[var(--crimson)]")}
                  />
                  {fieldErrors["b-warmup"] && (
                    <span id={errId("b-warmup")} className="text-xs text-[var(--crimson)]">
                      {fieldErrors["b-warmup"]}
                    </span>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Zone 4: Eval Dataset */}
        {!form.yamlMode && !form.preservedStepMode && form.enableEvalDs && (
          <div className="p-5 flex flex-col gap-3.5">
            <h3 className="text-[13.5px] font-bold m-0 text-[var(--text)]">数据集正确性评测</h3>
            <div id="ed-datasets" className="flex flex-wrap gap-2">
              {["gsm8k", "gpqa", "aime25", "constrained_decoding"].map((ds) => {
                const active = form.dsSelected.includes(ds);
                return (
                  <button
                    key={ds}
                    type="button"
                    aria-pressed={active}
                    onClick={() => toggleDataset(ds)}
                    className={cn(
                      "px-3 py-1.5 rounded-[7px] border text-xs font-semibold tabular-mono cursor-pointer transition-colors",
                      active
                        ? "border-[var(--brand)] bg-[var(--brand-soft)] text-[var(--brand)]"
                        : "border-[var(--control-border)] bg-[var(--control-bg)] text-[var(--text-sec)]"
                    )}
                  >
                    {ds}
                  </button>
                );
              })}
            </div>
            {fieldErrors["ed-datasets"] && (
              <span className="text-xs text-[var(--crimson)]">{fieldErrors["ed-datasets"]}</span>
            )}
            <div className="grid grid-cols-1 sm:grid-cols-4 gap-4">
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="ed-num-q">抽样题数 (留空全量)</Label>
                <Input
                  id="ed-num-q"
                  type="number"
                  min={1}
                  value={form.edNumQ}
                  onChange={(e) => setField("edNumQ", e.target.value)}
                  aria-invalid={fieldErrors["ed-num-q"] ? "true" : "false"}
                  aria-describedby={fieldErrors["ed-num-q"] ? errId("ed-num-q") : undefined}
                  className="tabular-mono"
                />
                {fieldErrors["ed-num-q"] && (
                  <span id={errId("ed-num-q")} className="text-xs text-[var(--crimson)]">
                    {fieldErrors["ed-num-q"]}
                  </span>
                )}
              </div>
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="ed-num-shots">Few-shot 数 (0 允许)</Label>
                <Input
                  id="ed-num-shots"
                  type="number"
                  min={0}
                  value={form.edNumShots}
                  onChange={(e) => setField("edNumShots", e.target.value)}
                  aria-invalid={fieldErrors["ed-num-shots"] ? "true" : "false"}
                  aria-describedby={fieldErrors["ed-num-shots"] ? errId("ed-num-shots") : undefined}
                  className="tabular-mono"
                />
                {fieldErrors["ed-num-shots"] && (
                  <span id={errId("ed-num-shots")} className="text-xs text-[var(--crimson)]">
                    {fieldErrors["ed-num-shots"]}
                  </span>
                )}
              </div>
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="ed-conc">评测并发度</Label>
                <Input
                  id="ed-conc"
                  type="number"
                  min={1}
                  value={form.edConc}
                  onChange={(e) => setField("edConc", e.target.value)}
                  aria-invalid={fieldErrors["ed-conc"] ? "true" : "false"}
                  aria-describedby={fieldErrors["ed-conc"] ? errId("ed-conc") : undefined}
                  className="tabular-mono"
                />
                {fieldErrors["ed-conc"] && (
                  <span id={errId("ed-conc")} className="text-xs text-[var(--crimson)]">
                    {fieldErrors["ed-conc"]}
                  </span>
                )}
              </div>
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="ed-repeat">重复轮数</Label>
                <Input
                  id="ed-repeat"
                  type="number"
                  min={1}
                  value={form.edRepeat}
                  onChange={(e) => setField("edRepeat", e.target.value)}
                  aria-invalid={fieldErrors["ed-repeat"] ? "true" : "false"}
                  aria-describedby={fieldErrors["ed-repeat"] ? errId("ed-repeat") : undefined}
                  className="tabular-mono"
                />
                {fieldErrors["ed-repeat"] && (
                  <span id={errId("ed-repeat")} className="text-xs text-[var(--crimson)]">
                    {fieldErrors["ed-repeat"]}
                  </span>
                )}
              </div>
            </div>
          </div>
        )}

        {/* Zone 5: Logits / Hidden States */}
        {!form.yamlMode && !form.preservedStepMode && (form.enableLogits || form.enableHidden) && (
          <div className="p-5 flex flex-col gap-4">
            <h3 className="text-[13.5px] font-bold m-0 text-[var(--text)]">
              数值采集与对齐参数 ({form.enableHidden ? "Reference vs Target" : "支持无参考采集或在线对照"})
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="el-ref-url">
                  {form.enableHidden
                    ? "Reference 参考服务 URL (Hidden States 必填)"
                    : "Reference 参考服务 URL (可选，留空为仅采集 Logits)"}
                </Label>
                <Input
                  id="el-ref-url"
                  type="url"
                  placeholder={form.enableHidden ? "http://10.x.x.x:30001" : "留空表示仅采集；填写则实时对照"}
                  value={form.elRefUrl}
                  onChange={(e) => setField("elRefUrl", e.target.value)}
                  required={form.enableHidden}
                  aria-invalid={fieldErrors["el-ref-url"] ? "true" : "false"}
                  aria-describedby={
                    fieldErrors["el-ref-url"]
                      ? `${errId("el-ref-url")} el-ref-url-hint`
                      : "el-ref-url-hint"
                  }
                  className={cn("tabular-mono", fieldErrors["el-ref-url"] && "border-[var(--crimson)]")}
                />
                <span id="el-ref-url-hint" className="text-[11.5px] text-[var(--text-muted)]">
                  {form.enableHidden
                    ? "Hidden States 校验必须提供在线参考端点；Logits 留空时仅采集当前端点供后续离线对比。"
                    : "留空将执行无参考 Logits 采集 (capture)，可在版本对比页与基线会话的采集结果离线比对。"}
                </span>
                {fieldErrors["el-ref-url"] && (
                  <span id={errId("el-ref-url")} className="text-xs text-[var(--crimson)]">
                    {fieldErrors["el-ref-url"]}
                  </span>
                )}
              </div>
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="el-prompt">测试 Prompt</Label>
                <Input
                  id="el-prompt"
                  value={form.elPrompt}
                  onChange={(e) => setField("elPrompt", e.target.value)}
                  className="tabular-mono"
                />
              </div>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="el-atol">绝对容差 atol (0 允许)</Label>
                <Input
                  id="el-atol"
                  value={form.elAtol}
                  onChange={(e) => setField("elAtol", e.target.value)}
                  aria-invalid={fieldErrors["el-atol"] ? "true" : "false"}
                  aria-describedby={fieldErrors["el-atol"] ? errId("el-atol") : undefined}
                  inputMode="decimal"
                  className={cn("tabular-mono", fieldErrors["el-atol"] && "border-[var(--crimson)]")}
                />
                {fieldErrors["el-atol"] && (
                  <span id={errId("el-atol")} className="text-xs text-[var(--crimson)]">
                    {fieldErrors["el-atol"]}
                  </span>
                )}
              </div>
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="el-rtol">相对容差 rtol (0 允许)</Label>
                <Input
                  id="el-rtol"
                  value={form.elRtol}
                  onChange={(e) => setField("elRtol", e.target.value)}
                  aria-invalid={fieldErrors["el-rtol"] ? "true" : "false"}
                  aria-describedby={fieldErrors["el-rtol"] ? errId("el-rtol") : undefined}
                  inputMode="decimal"
                  className={cn("tabular-mono", fieldErrors["el-rtol"] && "border-[var(--crimson)]")}
                />
                {fieldErrors["el-rtol"] && (
                  <span id={errId("el-rtol")} className="text-xs text-[var(--crimson)]">
                    {fieldErrors["el-rtol"]}
                  </span>
                )}
              </div>
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="el-max-tok">Max Tokens</Label>
                <Input
                  id="el-max-tok"
                  type="number"
                  min={1}
                  value={form.elMaxTok}
                  onChange={(e) => setField("elMaxTok", e.target.value)}
                  aria-invalid={fieldErrors["el-max-tok"] ? "true" : "false"}
                  aria-describedby={fieldErrors["el-max-tok"] ? errId("el-max-tok") : undefined}
                  className="tabular-mono"
                />
                {fieldErrors["el-max-tok"] && (
                  <span id={errId("el-max-tok")} className="text-xs text-[var(--crimson)]">
                    {fieldErrors["el-max-tok"]}
                  </span>
                )}
              </div>
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="el-topk">Top-K Logprobs</Label>
                <Input
                  id="el-topk"
                  type="number"
                  min={1}
                  max={20}
                  value={form.elTopk}
                  onChange={(e) => setField("elTopk", e.target.value)}
                  aria-invalid={fieldErrors["el-topk"] ? "true" : "false"}
                  aria-describedby={fieldErrors["el-topk"] ? errId("el-topk") : undefined}
                  className="tabular-mono"
                />
                {fieldErrors["el-topk"] && (
                  <span id={errId("el-topk")} className="text-xs text-[var(--crimson)]">
                    {fieldErrors["el-topk"]}
                  </span>
                )}
              </div>
            </div>
            {form.enableLogits && (
              <fieldset className="m-0 border-0 p-0 flex flex-wrap items-center gap-2 text-xs">
                <legend className="text-xs font-semibold text-[var(--text-sec)] mb-1.5">
                  SGLang Thinking 模式（针对推理模型如 Qwen3 / DeepSeek-R1）
                </legend>
                {(
                  [
                    { val: "default", label: "跟随模型默认" },
                    { val: "enable", label: "强制开启 (enable_thinking)" },
                    { val: "disable", label: "强制关闭 (disable_thinking)" },
                  ] as Array<{ val: ThinkingMode; label: string }>
                ).map((opt) => (
                  <label
                    key={opt.val}
                    className={cn(
                      "inline-flex items-center gap-1.5 rounded-[7px] border px-2.5 py-1.5 cursor-pointer transition-colors",
                      form.elThinkingMode === opt.val
                        ? "border-[var(--brand)] bg-[var(--brand-soft)] text-[var(--brand)] font-semibold"
                        : "border-[var(--control-border)] bg-[var(--control-bg)] text-[var(--text-sec)]"
                    )}
                  >
                    <input
                      type="radio"
                      name="el-thinking-mode"
                      value={opt.val}
                      checked={form.elThinkingMode === opt.val}
                      onChange={() => setField("elThinkingMode", opt.val)}
                      className="accent-[var(--brand)]"
                    />
                    <span>{opt.label}</span>
                  </label>
                ))}
              </fieldset>
            )}
          </div>
        )}

        {/* Zone 5b: Badcase Regression Suite */}
        {!form.yamlMode && !form.preservedStepMode && form.enableBadcase && (
          <div className="p-5 flex flex-col gap-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-[13.5px] font-bold m-0 text-[var(--text)] inline-flex items-center gap-1.5">
                <ShieldCheck className="w-4 h-4 text-[var(--brand)]" strokeWidth={1.75} aria-hidden="true" />
                <span>Badcase 回归集门禁（A01）</span>
              </h3>
              <Button
                type="button"
                variant="ghost"
                size="sm"
                loading={badcaseSuitesLoading}
                onClick={() => void loadSavedBadcaseSuites()}
              >
                <RefreshCw className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                <span>刷新回归集</span>
              </Button>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="bc-suite-trigger">回归集来源</Label>
                <Select value={form.bcSuiteId} onValueChange={(v) => setField("bcSuiteId", v)}>
                  <SelectTrigger id="bc-suite-trigger" className="tabular-mono">
                    <SelectValue placeholder="选择已保存回归集或使用 YAML" />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="__yaml__">直接粘贴 / 上传 Badcase YAML</SelectItem>
                    {badcaseSuites.map((s) => (
                      <SelectItem key={s.suite_id} value={s.suite_id} className="tabular-mono">
                        {s.name} ({s.cases_count} 题 · {s.suite_id.slice(0, 10)})
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="bc-conc">并发度</Label>
                <Input
                  id="bc-conc"
                  type="number"
                  min={1}
                  value={form.bcConc}
                  onChange={(e) => setField("bcConc", e.target.value)}
                  className="tabular-mono"
                />
              </div>
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="bc-repeat">重复轮数</Label>
                <Input
                  id="bc-repeat"
                  type="number"
                  min={1}
                  value={form.bcRepeat}
                  onChange={(e) => setField("bcRepeat", e.target.value)}
                  className="tabular-mono"
                />
              </div>
            </div>
            {form.bcSuiteId === "__yaml__" && (
              <div className="flex flex-col gap-1.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <Label htmlFor="bc-yaml">Badcase YAML v1（禁止 custom_checker）</Label>
                  <div>
                    <input
                      id={bcFileInputId}
                      type="file"
                      accept=".yaml,.yml"
                      className="sr-only"
                      onChange={(e) => handleLoadYamlFile(e.target.files, "bcYaml")}
                    />
                    <label
                      htmlFor={bcFileInputId}
                      className="inline-flex items-center gap-1.5 rounded-[7px] border border-[var(--control-border)] bg-[var(--control-bg)] px-2.5 py-1 text-xs font-semibold text-[var(--text-sec)] hover:border-[var(--brand)] cursor-pointer transition-colors"
                    >
                      <Upload className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                      <span>上传 badcases.yaml</span>
                    </label>
                  </div>
                </div>
                <textarea
                  id="bc-yaml"
                  rows={6}
                  value={form.bcYaml}
                  onChange={(e) => setField("bcYaml", e.target.value)}
                  placeholder={`version: 1\nrequired_priorities: [P0]\ncases:\n  - case_id: math-01\n    priority: P0\n    payload:\n      messages: [{ role: user, content: "Reply 42" }]\n      temperature: 0\n    assert:\n      exact: "42"`}
                  className="w-full rounded-[8px] border border-[var(--control-border)] bg-[var(--control-bg)] p-2.5 text-xs tabular-mono text-[var(--text)]"
                />
                {fieldErrors["bc-yaml"] && (
                  <span className="text-xs text-[var(--crimson)]">{fieldErrors["bc-yaml"]}</span>
                )}
              </div>
            )}
          </div>
        )}

        {/* Zone 6: SLO Capacity Search */}
        {!form.yamlMode && !form.preservedStepMode && form.enableSlo && (
          <div className="p-5">
            <h3 className="text-[13.5px] font-bold m-0 mb-3.5 text-[var(--text)]">SLO 二分容量搜索参数</h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="slo-param-trigger">搜索维度</Label>
                <Select value={form.sloParam} onValueChange={(v) => setField("sloParam", v)}>
                  <SelectTrigger id="slo-param-trigger" className="tabular-mono">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="qps">qps</SelectItem>
                    <SelectItem value="max_concurrency">max_concurrency</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="slo-min">搜索下界</Label>
                <Input
                  id="slo-min"
                  type="number"
                  min={1}
                  value={form.sloMin}
                  onChange={(e) => setField("sloMin", e.target.value)}
                  aria-invalid={fieldErrors["slo-min"] ? "true" : "false"}
                  aria-describedby={fieldErrors["slo-min"] ? errId("slo-min") : undefined}
                  className="tabular-mono"
                />
                {fieldErrors["slo-min"] && (
                  <span id={errId("slo-min")} className="text-xs text-[var(--crimson)]">
                    {fieldErrors["slo-min"]}
                  </span>
                )}
              </div>
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="slo-max">搜索上界</Label>
                <Input
                  id="slo-max"
                  type="number"
                  min={1}
                  value={form.sloMax}
                  onChange={(e) => setField("sloMax", e.target.value)}
                  aria-invalid={fieldErrors["slo-max"] ? "true" : "false"}
                  aria-describedby={fieldErrors["slo-max"] ? errId("slo-max") : undefined}
                  className="tabular-mono"
                />
              </div>
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="slo-ttft">P99 TTFT 上限 (ms)</Label>
                <Input
                  id="slo-ttft"
                  type="number"
                  min={1}
                  value={form.sloTtft}
                  onChange={(e) => setField("sloTtft", e.target.value)}
                  className="tabular-mono"
                />
              </div>
            </div>
          </div>
        )}

        {/* Stress Coordinated Probes Card */}
        {!form.yamlMode && !form.preservedStepMode && form.enableStress && (
          <div className="p-5 flex flex-col gap-3">
            <div>
              <h3 className="text-[13.5px] font-bold m-0 text-[var(--text)]">
                带压正确性探测配置 (stress · A04)
              </h3>
              <p className="text-xs text-[var(--text-muted)] m-0 mt-0.5">
                在同一任务中协调背景压测与周期性正确性探测（自动拒绝需隔离清缓存的探测组）。
              </p>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="stress-concurrency">并发档位（空格分隔）</Label>
                <Input
                  id="stress-concurrency"
                  value={form.stressConcurrency}
                  onChange={(e) => setField("stressConcurrency", e.target.value)}
                  className="tabular-mono"
                />
                {fieldErrors["stress-concurrency"] && (
                  <span className="text-xs text-[var(--crimson)]">{fieldErrors["stress-concurrency"]}</span>
                )}
              </div>
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="stress-duration">单档持续时长</Label>
                <Input
                  id="stress-duration"
                  value={form.stressDuration}
                  onChange={(e) => setField("stressDuration", e.target.value)}
                  className="tabular-mono"
                />
              </div>
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="stress-probe-interval">探测间隔</Label>
                <Input
                  id="stress-probe-interval"
                  value={form.stressProbeInterval}
                  onChange={(e) => setField("stressProbeInterval", e.target.value)}
                  className="tabular-mono"
                />
              </div>
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="stress-probe-conc">探测并发上限</Label>
                <Input
                  id="stress-probe-conc"
                  type="number"
                  min={1}
                  value={form.stressProbeConcurrency}
                  onChange={(e) => setField("stressProbeConcurrency", e.target.value)}
                  className="tabular-mono"
                />
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="font-semibold text-[var(--text-sec)]">安全可插拨探测组:</span>
              {["long_context_boundary", "streaming_thinking_tools", "tokenizer"].map((grp) => {
                const active = form.stressSpecialtyGroups.includes(grp);
                return (
                  <button
                    key={grp}
                    type="button"
                    aria-pressed={active}
                    onClick={() =>
                      onFormChange((prev) => ({
                        ...prev,
                        stressSpecialtyGroups: active
                          ? prev.stressSpecialtyGroups.filter((g) => g !== grp)
                          : [...prev.stressSpecialtyGroups, grp],
                      }))
                    }
                    className={cn(
                      "px-2.5 py-1 rounded-[7px] border tabular-mono cursor-pointer",
                      active
                        ? "border-[var(--brand)] bg-[var(--brand-soft)] text-[var(--brand)] font-semibold"
                        : "border-[var(--control-border)] bg-[var(--control-bg)] text-[var(--text-sec)]"
                    )}
                  >
                    {grp}
                  </button>
                );
              })}
            </div>
            <div className="flex flex-col gap-1.5">
              <Label htmlFor="stress-cases-yaml">可选：自定义 Badcase YAML（脱敏规则，禁止 custom_checker）</Label>
              <textarea
                id="stress-cases-yaml"
                rows={4}
                value={form.stressCasesYaml}
                onChange={(e) => setField("stressCasesYaml", e.target.value)}
                placeholder="留空则使用所选内置探测组..."
                className="w-full rounded-[8px] border border-[var(--control-border)] bg-[var(--control-bg)] p-2.5 text-xs tabular-mono text-[var(--text)]"
              />
              {fieldErrors["stress-cases-yaml"] && (
                <span className="text-xs text-[var(--crimson)]">{fieldErrors["stress-cases-yaml"]}</span>
              )}
            </div>
          </div>
        )}

        </div>
        <ExecutionPlan target={preset} plan={liveBuild} queueLength={queueLength}
          submitting={submitBusy} validating={validateBusy} onValidate={handleServerValidate}
          validation={validateMsg} submitError={submitError} onOpenImportResults={onOpenImportResults} />
      </form>

      {/* Right Slide-Over Drawer: Advanced Parameters */}
      <Sheet open={advOpen} onOpenChange={(open) => {
        setAdvOpen(open);
        if (!open) setAdvanceFocus(undefined);
      }}>
        <SheetContent className="max-w-md" onOpenAutoFocus={(event) => {
          if (!advanceFocus) return;
          event.preventDefault();
          document.getElementById(advanceFocus)?.focus();
        }}>
          <SheetHeader>
            <SheetTitle>高级测试参数</SheetTitle>
            <SheetDescription>
              更改即时生效。压测参数仅用于性能压测步骤。
            </SheetDescription>
          </SheetHeader>
          <div className="p-5 flex-1 overflow-y-auto flex flex-col gap-4">
            <div className="flex flex-col gap-1.5">
              <Label htmlFor="b-workload-name">工作负载别名 (可选)</Label>
              <Input
                id="b-workload-name"
                value={form.bWorkloadName}
                onChange={(e) => setField("bWorkloadName", e.target.value)}
                placeholder="例如: short / long-prefill"
                className="tabular-mono"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="b-seed">随机种子 (Seed)</Label>
                <Input
                  id="b-seed"
                  aria-invalid={!!fieldErrors["b-seed"]}
                  type="number"
                  value={form.bSeed}
                  onChange={(e) => setField("bSeed", e.target.value)}
                  className="tabular-mono"
                />
                {fieldErrors["b-seed"] && <span role="alert" className="text-xs text-[var(--crimson)]">{fieldErrors["b-seed"]}</span>}
              </div>
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="b-burstiness">Burstiness (0=定长, 1=泊松)</Label>
                <Input
                  id="b-burstiness"
                  aria-invalid={!!fieldErrors["b-burstiness"]}
                  value={form.bBurstiness}
                  onChange={(e) => setField("bBurstiness", e.target.value)}
                  className="tabular-mono"
                />
                {fieldErrors["b-burstiness"] && <span role="alert" className="text-xs text-[var(--crimson)]">{fieldErrors["b-burstiness"]}</span>}
              </div>
            </div>

            {form.bDataset === "random" ? (
              <div className="grid grid-cols-2 gap-3">
                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="b-cache-ratio">前缀缓存比例 (0~1)</Label>
                  <Input
                    id="b-cache-ratio"
                  aria-invalid={!!fieldErrors["b-cache-ratio"]}
                    value={form.bCacheRatio}
                    onChange={(e) => setField("bCacheRatio", e.target.value)}
                    className="tabular-mono"
                  />
                {fieldErrors["b-cache-ratio"] && <span role="alert" className="text-xs text-[var(--crimson)]">{fieldErrors["b-cache-ratio"]}</span>}
                </div>
                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="b-range-ratio">长度随机范围比例 (0~1)</Label>
                  <Input
                    id="b-range-ratio"
                  aria-invalid={!!fieldErrors["b-range-ratio"]}
                    value={form.bRangeRatio}
                    onChange={(e) => setField("bRangeRatio", e.target.value)}
                    className="tabular-mono"
                  />
                {fieldErrors["b-range-ratio"] && <span role="alert" className="text-xs text-[var(--crimson)]">{fieldErrors["b-range-ratio"]}</span>}
                </div>
              </div>
            ) : (
              <div className="rounded-[8px] border border-[var(--border)] bg-[var(--surface-subtle)]/45 px-3 py-2 text-xs text-[var(--text-muted)]">
                前缀缓存比例与长度随机范围比例仅适用于 <span className="tabular-mono">random</span> 数据集。
              </div>
            )}

            <div className="flex flex-col gap-1.5">
              <Label htmlFor="b-goodput">Goodput SLO 阈值 (留空表示不设 SLO)</Label>
              <Input
                id="b-goodput"
                value={form.bGoodput}
                onChange={(e) => setField("bGoodput", e.target.value)}
                placeholder="例如: ttft:500 tpot:50"
                className="tabular-mono"
              />
            </div>

            <div className="flex items-center gap-2.5 pt-1">
              <Switch
                id="b-no-flush"
                checked={form.bNoFlush}
                onCheckedChange={(v) => setField("bNoFlush", v)}
              />
              <Label htmlFor="b-no-flush" className="cursor-pointer font-medium">
                禁用每轮前 /flush_cache（兼容通用 OpenAI 服务）
              </Label>
            </div>

            <div className="flex flex-col gap-1.5">
              <Label htmlFor="b-override">采样与覆盖参数 JSON (override_payload)</Label>
              <Input
                id="b-override"
                  aria-invalid={!!fieldErrors["b-override"]}
                value={form.bOverridePayload}
                onChange={(e) => setField("bOverridePayload", e.target.value)}
                placeholder='{"temperature": 0.0}'
                className="tabular-mono"
              />
              {fieldErrors["b-override"] && (
                <span className="text-xs text-[var(--crimson)]">{fieldErrors["b-override"]}</span>
              )}
            </div>

            <div className="flex flex-col gap-1.5">
              <Label htmlFor="ed-dataset-path">本地评测集路径 (可选)</Label>
              <Input
                id="ed-dataset-path"
                value={form.edDatasetPath}
                onChange={(e) => setField("edDatasetPath", e.target.value)}
                placeholder="/path/to/local-eval.jsonl"
                className="tabular-mono"
              />
            </div>
          </div>
          <div className="flex justify-end border-t border-[var(--border)] px-5 py-4">
            <Button variant="primary" onClick={() => { setAdvOpen(false); setAdvanceFocus(undefined); }}>完成</Button>
          </div>
        </SheetContent>
      </Sheet>
    </div>
  );
}
