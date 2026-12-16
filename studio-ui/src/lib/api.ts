import {
  COMPARE_RULE_KEYS,
  type CompareResponse,
  type CompareRules,
  type CompareStat,
  type EvalCasesDoc,
  type JobRecord,
  type LiveTarget,
  type PagedJobsResponse,
  type PagedSessionsResponse,
  type PlatformInfo,
  type ServiceSession,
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
  model?: string;
  revision?: string;
  cluster?: string;
  q?: string;
}

export interface JobQueryFilters {
  session_id?: string;
  status?: string;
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
    model?: string;
    labels?: Record<string, string>;
    is_baseline?: boolean;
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
  revision?: string
): Promise<any> {
  return api("/api/register", {
    method: "POST",
    body: JSON.stringify({
      url,
      labels,
      ...(revision ? { revision } : {}),
    }),
  });
}

export function deregisterTarget(target: string): Promise<any> {
  return api("/api/deregister", {
    method: "POST",
    body: JSON.stringify({ target }),
  });
}

export function probeBackend(baseUrl: string, apiKey?: string): Promise<any> {
  return api("/api/probe", {
    method: "POST",
    body: JSON.stringify({
      base_url: baseUrl,
      ...(apiKey ? { api_key: apiKey } : {}),
    }),
  });
}
