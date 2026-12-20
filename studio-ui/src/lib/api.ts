import {
  COMPARE_RULE_KEYS,
  type BadcaseDraftResponse,
  type BadcaseSuite,
  type CompareResponse,
  type CompareRules,
  type CompareStat,
  type EvalCasesDoc,
  type JobRecord,
  type LiveTarget,
  type PagedJobsResponse,
  type PagedSessionsResponse,
  type PlatformInfo,
  type RunRequestDetailResponse,
  type RunRequestsResponse,
  type ServiceSession,
  type TrendResponse,
} from "../types";
import { formatRuleNumber, normalizeCompareRules } from "./urlState";
import { api } from "./utils";

function buildQuery(params: object): string {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v === undefined || v === null || v === "") continue;
    sp.set(k, String(v));
  }
  const qs = sp.toString();
  return qs ? `?${qs}` : "";
}

export function fetchPlatformInfo(signal?: AbortSignal): Promise<PlatformInfo> {
  return api<PlatformInfo>("/api/platform/info", { signal });
}

export function fetchLiveTargets(
  filters: { model?: string; revision?: string; cluster?: string; q?: string } = {},
  signal?: AbortSignal
): Promise<{ targets: LiveTarget[]; server_time?: number }> {
  return api(`/api/monitor/live${buildQuery(filters)}`, { signal });
}

export interface SessionQueryFilters {
  status?: string;
  archived?: "active" | "archived" | "all";
  model?: string;
  revision?: string;
  cluster?: string;
  q?: string;
}

export interface JobQueryFilters {
  session_id?: string;
  status?: string;
  archived?: "active" | "archived" | "all";
  job_type?: string;
  model?: string;
  revision?: string;
  q?: string;
}

export function fetchSessions(
  params: SessionQueryFilters & {
    limit?: number;
    cursor?: string | null;
    view?: "full" | "summary";
  } = {},
  signal?: AbortSignal
): Promise<PagedSessionsResponse> {
  return api<PagedSessionsResponse>(`/api/sessions${buildQuery(params)}`, { signal });
}

export function fetchSessionDetail(
  sessionId: string,
  view: "full" | "summary" = "summary",
  signal?: AbortSignal
): Promise<ServiceSession> {
  return api<ServiceSession>(
    `/api/sessions/${encodeURIComponent(sessionId)}${buildQuery({ view })}`,
    { signal }
  );
}

export function fetchJobs(
  params: JobQueryFilters & {
    limit?: number;
    cursor?: string | null;
    include_logs?: boolean;
    include_params?: boolean;
  } = {},
  signal?: AbortSignal
): Promise<PagedJobsResponse> {
  return api<PagedJobsResponse>(`/api/jobs${buildQuery(params)}`, { signal });
}

export function fetchJobDetail(jobId: string, signal?: AbortSignal): Promise<JobRecord> {
  return api<JobRecord>(`/api/jobs/${encodeURIComponent(jobId)}`, { signal });
}

export function validateJobPayload(payload: Record<string, unknown>): Promise<{
  valid: boolean;
  job_type: string;
  effective_params: Record<string, any>;
  preview: Record<string, any>;
}> {
  return api("/api/jobs/validate", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function submitJobPayload(
  payload: Record<string, unknown>,
  idempotencyKey?: string
): Promise<JobRecord> {
  const headers: Record<string, string> = {};
  if (idempotencyKey) {
    headers["Idempotency-Key"] = idempotencyKey;
  }
  return api<JobRecord>("/api/jobs", {
    method: "POST",
    headers,
    body: JSON.stringify(payload),
  });
}

export function cancelJobById(jobId: string): Promise<JobRecord> {
  return api<JobRecord>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: "POST",
    body: "{}",
  });
}

export function patchJob(
  jobId: string,
  body: {
    name?: string;
    notes?: string;
    archived?: boolean;
    model?: string | null;
    revision?: string | null;
  }
): Promise<JobRecord> {
  return api<JobRecord>(`/api/jobs/${encodeURIComponent(jobId)}`, {
    method: "PATCH",
    body: JSON.stringify(body),
  });
}

export function deleteJobById(jobId: string): Promise<{
  status: string;
  deleted: string;
  session_id?: string;
  deleted_bench_runs?: number;
  deleted_eval_runs?: number;
}> {
  return api(`/api/jobs/${encodeURIComponent(jobId)}`, { method: "DELETE" });
}

export interface CompareRequestParams {
  baseId: string;
  candId: string;
  baselineJobId?: string | null;
  candidateJobId?: string | null;
  workload?: string | null;
  stat?: CompareStat;
  rules?: CompareRules | null;
  view?: "full" | "summary";
}

export function buildCompareQueryRecord(
  params: CompareRequestParams,
  extra: Record<string, string | number | boolean | null | undefined> = {}
): Record<string, string | number | boolean | null | undefined> {
  const sessions =
    params.baseId === params.candId
      ? params.baseId
      : `${params.baseId},${params.candId}`;
  const out: Record<string, string | number | boolean | null | undefined> = {
    sessions,
    ...extra,
    baseline_job_id: params.baselineJobId,
    candidate_job_id: params.candidateJobId,
    workload: params.workload,
    stat: params.stat || "p95",
  };
  const cleanRules = normalizeCompareRules(params.rules);
  for (const key of [...COMPARE_RULE_KEYS].sort()) {
    if (cleanRules[key] !== undefined) {
      out[key] = formatRuleNumber(cleanRules[key]!);
    }
  }
  return out;
}

export function fetchCompare(
  params: CompareRequestParams,
  signal?: AbortSignal
): Promise<CompareResponse> {
  const qs = buildQuery(
    buildCompareQueryRecord(params, { view: params.view || "full" })
  );
  return api<CompareResponse>(`/api/compare${qs}`, { signal });
}

export function buildCompareExportUrl(
  params: Omit<CompareRequestParams, "view"> & { format: "html" | "json" }
): string {
  return `/api/compare/export${buildQuery(
    buildCompareQueryRecord(params, { format: params.format })
  )}`;
}

export interface PlotMetricsUrlParams {
  sessionIds: string[];
  baselineJobId?: string | null;
  candidateJobId?: string | null;
  baselineSessionId?: string | null;
  workload?: string | null;
  stat?: CompareStat;
  embed?: boolean;
  theme?: "light" | "dark";
  download?: boolean;
  frameId?: string | null;
}

export function buildPlotMetricsUrl(params: PlotMetricsUrlParams): string {
  const cleanIds = params.sessionIds.map((s) => s.trim()).filter(Boolean);
  return `/api/compare/plot-metrics${buildQuery({
    sessions: cleanIds.join(","),
    baseline_job_id: params.baselineJobId,
    candidate_job_id: params.candidateJobId,
    baseline: params.baselineSessionId,
    workload: params.workload,
    stat: params.stat || "p95",
    embed: params.embed ? "1" : null,
    theme: params.theme || null,
    download: params.download ? "1" : null,
    frame_id: params.frameId || null,
  })}`;
}

export function fetchEvalCases(
  evalId: string,
  params: {
    eval_ids?: string[] | null;
    baseline_eval_id?: string | null;
    baseline_eval_ids?: string[] | null;
    change?: string;
    round?: number | null;
    case_name?: string | null;
    limit?: number;
    cursor?: string | null;
  } = {},
  signal?: AbortSignal
): Promise<EvalCasesDoc> {
  const { eval_ids, baseline_eval_ids, ...rest } = params;
  return api<EvalCasesDoc>(
    `/api/evals/${encodeURIComponent(evalId)}/cases${buildQuery({
      ...rest,
      eval_ids: eval_ids && eval_ids.length > 0 ? eval_ids.join(",") : null,
      baseline_eval_ids:
        baseline_eval_ids && baseline_eval_ids.length > 0
          ? baseline_eval_ids.join(",")
          : null,
    })}`,
    { signal }
  );
}

export function patchSession(
  sessionId: string,
  body: {
    name?: string;
    notes?: string;
    revision?: string | null;
    model?: string | null;
    labels?: Record<string, string>;
    is_baseline?: boolean;
    archived?: boolean;
  }
): Promise<ServiceSession> {
  return api<ServiceSession>(`/api/sessions/${encodeURIComponent(sessionId)}`, {
    method: "PATCH",
    body: JSON.stringify(body),
  });
}

export function deleteSessionById(sessionId: string): Promise<{ status: string; deleted: string }> {
  return api(`/api/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
}

export function registerTarget(
  url: string,
  labels: string[],
  revision?: string,
  apiKey?: string,
  headers?: Record<string, string>
): Promise<any> {
  return api("/api/register", {
    method: "POST",
    body: JSON.stringify({
      url,
      labels,
      ...(revision ? { revision } : {}),
      ...(apiKey ? { api_key: apiKey } : {}),
      ...(headers && Object.keys(headers).length ? { headers } : {}),
    }),
  });
}

export function deregisterTarget(target: string): Promise<any> {
  return api("/api/deregister", {
    method: "POST",
    body: JSON.stringify({ target }),
  });
}

export function probeBackend(
  baseUrl: string,
  apiKey?: string,
  headers?: Record<string, string>
): Promise<any> {
  return api("/api/probe", {
    method: "POST",
    body: JSON.stringify({
      base_url: baseUrl,
      ...(apiKey ? { api_key: apiKey } : {}),
      ...(headers && Object.keys(headers).length ? { headers } : {}),
    }),
  });
}

export function listBadcaseSuites(): Promise<{ suites: BadcaseSuite[] }> {
  return api<{ suites: BadcaseSuite[] }>("/api/badcases");
}

export function createBadcaseSuite(body: {
  name: string;
  description?: string;
  cases?: Array<Record<string, unknown>>;
  badcase_yaml?: string;
  required_priorities?: string[];
  required_case_ids?: string[];
}): Promise<BadcaseSuite> {
  return api<BadcaseSuite>("/api/badcases", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function addCasesToBadcaseSuite(
  suiteId: string,
  cases: Array<Record<string, unknown>>
): Promise<{ suite: BadcaseSuite; added_case_ids: string[]; updated_case_ids: string[] }> {
  return api(`/api/badcases/${encodeURIComponent(suiteId)}/cases`, {
    method: "POST",
    body: JSON.stringify({ cases }),
  });
}

export function deleteBadcaseSuite(suiteId: string): Promise<{ status: string; deleted: string }> {
  return api(`/api/badcases/${encodeURIComponent(suiteId)}`, { method: "DELETE" });
}

export function buildBadcaseSuiteExportUrl(suiteId: string): string {
  return `/api/badcases/${encodeURIComponent(suiteId)}?format=yaml`;
}

export function buildBadcaseDraftFromCase(body: {
  eval_id?: string | null;
  case_id?: string | null;
  raw_case?: Record<string, unknown> | null;
}): Promise<BadcaseDraftResponse> {
  return api<BadcaseDraftResponse>("/api/badcases/draft-from-case", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function fetchRunRequests(
  runId: string,
  params: {
    sort_by?: "e2e_ms" | "ttft_ms" | "max_chunk_gap_ms" | string;
    order?: "asc" | "desc";
    offset?: number;
    limit?: number;
    cache_status?: string;
    success?: string;
    min_input_tokens?: number;
    max_input_tokens?: number;
    role?: string;
    load_point?: string;
  } = {},
  signal?: AbortSignal
): Promise<RunRequestsResponse> {
  const sp = new URLSearchParams();
  if (params.sort_by) sp.set("sort_by", params.sort_by);
  if (params.order) sp.set("order", params.order);
  if (params.offset != null) sp.set("offset", String(params.offset));
  if (params.limit != null) sp.set("limit", String(params.limit));
  if (params.cache_status && params.cache_status !== "all") sp.set("cache_status", params.cache_status);
  if (params.success && params.success !== "all") sp.set("success", params.success);
  if (params.min_input_tokens != null) sp.set("min_input_tokens", String(params.min_input_tokens));
  if (params.max_input_tokens != null) sp.set("max_input_tokens", String(params.max_input_tokens));
  if (params.role && params.role !== "all") sp.set("role", params.role);
  if (params.load_point) sp.set("load_point", params.load_point);
  const qs = sp.toString();
  return api<RunRequestsResponse>(
    `/api/runs/${encodeURIComponent(runId)}/requests${qs ? `?${qs}` : ""}`,
    { signal }
  );
}

export function fetchRunRequestDetail(
  runId: string,
  requestId: string,
  signal?: AbortSignal
): Promise<RunRequestDetailResponse> {
  return api<RunRequestDetailResponse>(
    `/api/runs/${encodeURIComponent(runId)}/requests/${encodeURIComponent(requestId)}`,
    { signal }
  );
}

export function fetchTrend(
  params: {
    sessions: string[];
    baseline?: string | null;
    sort_by?: "input_order" | "time";
    compare_mode?: "both" | "fixed_baseline" | "adjacent";
    stat?: CompareStat;
    max_throughput_drop_pct?: number | null;
    max_ttft_increase_pct?: number | null;
    max_tpot_increase_pct?: number | null;
    max_failure_rate_increase_pp?: number | null;
    max_accuracy_drop_pp?: number | null;
    gpu_price_per_hour?: number | null;
    currency?: string | null;
  },
  signal?: AbortSignal
): Promise<TrendResponse> {
  const sp = new URLSearchParams();
  sp.set("sessions", params.sessions.join(","));
  if (params.baseline) sp.set("baseline", params.baseline);
  if (params.sort_by) sp.set("sort_by", params.sort_by);
  if (params.compare_mode) sp.set("compare_mode", params.compare_mode);
  if (params.stat) sp.set("stat", params.stat);
  if (params.max_throughput_drop_pct != null) {
    sp.set("max_throughput_drop_pct", String(params.max_throughput_drop_pct));
  }
  if (params.max_ttft_increase_pct != null) {
    sp.set("max_ttft_increase_pct", String(params.max_ttft_increase_pct));
  }
  if (params.max_tpot_increase_pct != null) {
    sp.set("max_tpot_increase_pct", String(params.max_tpot_increase_pct));
  }
  if (params.max_failure_rate_increase_pp != null) {
    sp.set("max_failure_rate_increase_pp", String(params.max_failure_rate_increase_pp));
  }
  if (params.max_accuracy_drop_pp != null) {
    sp.set("max_accuracy_drop_pp", String(params.max_accuracy_drop_pp));
  }
  if (params.gpu_price_per_hour != null) {
    sp.set("gpu_price_per_hour", String(params.gpu_price_per_hour));
  }
  if (params.currency) sp.set("currency", params.currency);
  return api<TrendResponse>(`/api/trend?${sp.toString()}`, { signal });
}

export function setStudioAuthSession(token: string): Promise<{
  status: string;
  auth_enabled: boolean;
  auth_scope: "read" | "execute" | "admin" | null;
}> {
  return api("/api/auth/session", {
    method: "POST",
    body: JSON.stringify({ token }),
  });
}

export function clearStudioAuthSession(): Promise<{
  status: string;
  auth_enabled: boolean;
  auth_scope: "read" | "execute" | "admin" | null;
}> {
  return api("/api/auth/session", { method: "DELETE" });
}

export function ingestSuitePayload(body: {
  base_url?: string;
  session_id?: string;
  session_name?: string;
  job_name?: string;
  model?: string;
  revision?: string;
  notes?: string;
  force_new_session?: boolean;
  records?: Array<Record<string, unknown>>;
}): Promise<{
  status: string;
  session_id: string;
  job_id?: string;
  job?: JobRecord;
  runs?: Array<Record<string, unknown>>;
  evals?: Array<Record<string, unknown>>;
}> {
  return api("/api/ingest", {
    method: "POST",
    body: JSON.stringify({ kind: "suite", ...body }),
  });
}
