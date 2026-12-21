export interface PlatformCapabilities {
  compare_summary?: boolean;
  case_pagination?: boolean;
  idempotent_jobs?: boolean;
  yaml_suite?: boolean;
  offline_export?: boolean;
  eval_logits?: boolean;
  eval_hidden_states?: boolean;
  badcase?: boolean;
  stress?: boolean;
  request_drilldown?: boolean;
  trend?: boolean;
  suite_ingest?: boolean;
  prometheus?: boolean;
  grafana?: boolean;
  auth_enabled?: boolean;
  auth_scopes?: string[];
}

export interface PlatformInfo {
  status?: string;
  version?: string;
  api_version?: string;
  registry_port?: number;
  prometheus_enabled?: boolean;
  prometheus_port?: number | null;
  grafana_enabled?: boolean;
  grafana_port?: number | null;
  supported_job_types?: string[];
  capabilities?: PlatformCapabilities;
  auth_scope?: "read" | "execute" | "admin" | null;
}

export interface TelemetryPoint {
  ts?: number;
  gen_throughput_tps?: number | null;
  prompt_throughput_tps?: number | null;
  kv_cache_pct?: number | null;
  cache_hit_pct?: number | null;
  running_reqs?: number | null;
  waiting_reqs?: number | null;
  retracted_reqs?: number | null;
  paused_reqs?: number | null;
  spec_accept_length?: number | null;
  spec_accept_rate_pct?: number | null;
  gen_tokens_total?: number | null;
}

export interface LiveTarget {
  /** Local snapshot receipt time in ms, never sent to the server. */
  receivedAt?: number;
  label: string;
  base_url: string;
  metrics_url?: string;
  mode: "pull" | "push" | string;
  session_id?: string;
  session_name?: string;
  model?: string | null;
  revision?: string | null;
  labels?: Record<string, string>;
  server_info?: {
    reachable?: boolean;
    engine?: string;
    model?: string;
    version?: string;
    launch_command?: string;
    server_args?: Record<string, unknown>;
  };
  hardware_info?: {
    summary?: string;
  };
  latest?: TelemetryPoint;
  series?: TelemetryPoint[];
  last_sample_at?: number | null;
  telemetry_age_s?: number | null;
  telemetry_freshness?: "fresh" | "stale" | "none" | string;
  inference_reachable?: boolean | "missing_url" | "unknown" | string;
}

export interface BenchRun {
  run_id: string;
  job_id?: string | null;
  session_id?: string;
  subcommand: string;
  label?: string;
  workload?: string;
  mode?: string;
  max_concurrency?: number | null;
  peak_concurrency?: number | null;
  request_rate?: number | null;
  status?: "ok" | "partial" | "error" | string;
  incomplete_reason?: string | null;
  round?: number;
  config_snapshot?: Record<string, unknown>;
  summary?: {
    total_requests?: number;
    successful_requests?: number;
    failed_requests?: number;
    output_throughput_tps?: number;
    total_token_throughput_tps?: number;
    request_goodput_rps?: number;
    request_goodput_pct?: number;
    request_throughput_rps?: number;
    global_cache_ratio_pct?: number;
  };
  metrics?: Record<string, Record<string, number>>;
  telemetry?: {
    sample_count?: number;
    summary?: {
      kv_cache_peak_pct?: number;
      max_waiting_reqs?: number;
      max_running_reqs?: number;
      max_retracted_reqs?: number;
      max_paused_reqs?: number;
    };
  };
  created_at?: number;
}

export interface CorrectnessRun {
  eval_id: string;
  job_id?: string | null;
  session_id?: string;
  eval_type: "dataset" | "logits" | "hidden_states" | "badcase" | string;
  suite_name: string;
  status?: "ok" | "partial" | "error" | string;
  passed?: boolean | null;
  incomplete_reason?: string | null;
  round?: number;
  dataset_version?: string | null;
  cases_count?: number | null;
  correct_rate?: number | null;
  wrong_rate?: number | null;
  failed_rate?: number | null;
  truncated_rate?: number | null;
  ref_base_url?: string | null;
  summary?: Record<string, any>;
  has_cases?: boolean;
  created_at?: number;
}

export interface ServiceSession {
  session_id: string;
  target_label?: string | null;
  name: string;
  base_url: string;
  status: "online" | "offline" | string;
  mode: string;
  model?: string | null;
  revision?: string | null;
  is_baseline?: boolean;
  archived?: boolean;
  labels?: Record<string, string>;
  server_info?: Record<string, any>;
  hardware_info?: Record<string, any>;
  notes?: string;
  started_at?: number;
  last_seen_at?: number;
  stopped_at?: number | null;
  bench_count: number;
  eval_count: number;
  job_count?: number;
  peak_output_tps?: number | null;
  eval_brief?: Record<
    string,
    {
      eval_id?: string;
      eval_type?: string;
      status?: string;
      passed?: boolean | null;
      correct_rate?: number | null;
    }
  >;
  bench_run_ids?: string[];
  eval_ids?: string[];
  job_ids?: string[];
  bench_runs?: BenchRun[];
  correctness_runs?: CorrectnessRun[];
}

export interface MetricDelta {
  baseline: number | null;
  candidate: number | null;
  delta: number | null;
  delta_pct?: number | null;
  delta_pp?: number | null;
  direction: "improved" | "regressed" | "unchanged" | "unknown" | string;
  higher_is_better?: boolean;
  unit?: string;
}

export interface GoodputDelta extends MetricDelta {
  configured: boolean;
  slo?: string[] | null;
  reason?: string;
}

export interface RoundMetricDetail {
  run_id?: string;
  job_id?: string | null;
  round: number;
  status: string;
  incomplete_reason?: string | null;
  total_requests?: number | null;
  successful_requests?: number | null;
  failed_requests?: number | null;
  failure_rate?: number | null;
  output_throughput_tps?: number | null;
  request_goodput_rps?: number | null;
  ttft_ms?: Record<string, number | null>;
  tpot_ms?: Record<string, number | null>;
  latency_ms?: Record<string, number | null>;
  kv_cache_peak_pct?: number | null;
  max_waiting_reqs?: number | null;
}

export interface MatchedLoadPoint {
  row_id?: string;
  load_key: string;
  display_load_key?: string;
  workload: string;
  workload_name?: string | null;
  dataset?: string | null;
  input_len?: number | null;
  output_len?: number | null;
  cache_ratio?: number | null;
  num_requests?: number | null;
  mode: "concurrency" | "qps" | "qps+concurrency" | string;
  max_concurrency: number | null;
  request_rate: number | null;
  burstiness?: number | null;
  seed?: number | null;
  comparable?: boolean;
  unknown_conditions?: string[];
  comparability_reasons?: string[];
  rounds: number;
  baseline_rounds: number;
  candidate_rounds: number;
  baseline_run_ids: string[];
  candidate_run_ids: string[];
  baseline_job_id?: string | null;
  candidate_job_id?: string | null;
  status: "ok" | "partial" | "error" | string;
  incomplete_reasons?: string[];
  output_throughput_tps: MetricDelta;
  total_token_throughput_tps: MetricDelta;
  request_throughput_rps: MetricDelta;
  ttft_p95_ms: MetricDelta;
  tpot_p95_ms: MetricDelta;
  e2e_p95_ms: MetricDelta;
  ttft_ms: Record<"mean" | "p50" | "p95" | "p99", MetricDelta>;
  tpot_ms: Record<"mean" | "p50" | "p95" | "p99", MetricDelta>;
  itl_ms: Record<"mean" | "p50" | "p95" | "p99", MetricDelta>;
  latency_ms: Record<"mean" | "p50" | "p95" | "p99", MetricDelta>;
  failure_rate: MetricDelta;
  goodput_rps: GoodputDelta;
  telemetry?: {
    kv_cache_peak_pct?: MetricDelta;
    baseline_max_waiting_reqs?: number | null;
    candidate_max_waiting_reqs?: number | null;
    baseline_max_running_reqs?: number | null;
    candidate_max_running_reqs?: number | null;
    baseline_available?: boolean;
    candidate_available?: boolean;
  };
  round_details?: {
    baseline: RoundMetricDetail[];
    candidate: RoundMetricDetail[];
  };
}

export interface UnmatchedLoadPoint {
  side: "baseline" | "candidate";
  kind?: string;
  row_id?: string;
  load_key: string;
  display_load_key?: string;
  workload: string;
  workload_name?: string;
  mode: string;
  max_concurrency: number | null;
  request_rate: number | null;
  input_len?: number | null;
  output_len?: number | null;
  comparable?: boolean;
  unknown_conditions?: string[];
  comparability_reasons?: string[];
  rounds: number;
  run_ids: string[];
  reason_code: string;
  reason: string;
}

export interface CompareAmbiguity {
  kind: "performance" | "correctness" | string;
  session_id: string;
  row_id?: string;
  load_key?: string;
  suite_name?: string;
  eval_type?: string;
  selected_job_id?: string | null;
  selected_eval_id?: string | null;
  reason: string;
  submissions?: Array<{
    job_id: string | null;
    comparable?: boolean;
  unknown_conditions?: string[];
  comparability_reasons?: string[];
  rounds: number;
    run_ids: string[];
    latest_at: number;
  }>;
  eval_ids?: string[];
}

export interface CorrectnessComparisonItem {
  eval_type: "dataset" | "logits" | "hidden_states" | "badcase" | string;
  suite_name: string;
  baseline_eval_id?: string | null;
  candidate_eval_id?: string | null;
  baseline_eval_ids?: string[];
  candidate_eval_ids?: string[];
  baseline_job_id?: string | null;
  candidate_job_id?: string | null;
  dataset_version?: string | null;
  status: string;
  passed: boolean | null;
  comparable?: boolean;
  unknown_conditions?: string[];
  comparability_reasons?: string[];
  coverage_scope?: "per_case" | "summary_only" | "missing_cases_artifact" | "asymmetric_cases" | string;
  incomplete_reason?: string | null;
  baseline_accuracy?: number | null;
  candidate_accuracy?: number | null;
  pooled_baseline_accuracy?: number | null;
  pooled_candidate_accuracy?: number | null;
  accuracy_delta_pp?: number | null;
  direction?: string;
  baseline_total?: number | null;
  candidate_total?: number | null;
  paired_count?: number | null;
  regressed?: number | null;
  improved?: number | null;
  both_wrong?: number | null;
  both_right?: number | null;
  failed_baseline?: number | null;
  failed_candidate?: number | null;
  truncated_baseline?: number | null;
  truncated_candidate?: number | null;
  baseline_truncated_rate?: number | null;
  candidate_truncated_rate?: number | null;
  baseline_failed_rate?: number | null;
  candidate_failed_rate?: number | null;
  missing?: number | null;
  pairing_mode?: string;
  pairing_warning?: string | null;
  rounds?: number[];
  baseline_rounds?: number;
  candidate_rounds?: number;
  duplicate_rounds?: { baseline?: number[]; candidate?: number[] };
  missing_rounds?: { baseline?: number[]; candidate?: number[] };
  ref_base_url?: string | null;
  reference_matches_baseline?: boolean | null;
  reference_warning?: string | null;
  baseline_passed?: boolean | null;
  candidate_passed?: boolean | null;
  required_failures?: string[];
  non_required_regressions?: string[];
  is_multi_case?: boolean;
  cases_count?: number | null;
  summary?: Record<string, any>;
  all_baseline_evals?: Array<{ eval_id: string; job_id?: string | null; created_at?: number }>;
  all_candidate_evals?: Array<{ eval_id: string; job_id?: string | null; created_at?: number }>;
}

export interface ParetoPoint {
  row_id?: string;
  load_key: string;
  display_load_key?: string;
  workload: string;
  mode: string;
  max_concurrency: number | null;
  request_rate: number | null;
  tpot_ms: number;
  single_user_tps: number;
  output_throughput_tps: number;
  is_pareto: boolean;
}

export interface PeakSummaryItem {
  value: number;
  stat?: string;
  unit: string;
  workload: string;
  row_id?: string;
  load_key: string;
  max_concurrency: number | null;
  request_rate: number | null;
  comparable?: boolean;
  unknown_conditions?: string[];
  comparability_reasons?: string[];
  rounds: number;
  run_ids: string[];
}

export type CompareStat = "mean" | "p50" | "p95" | "p99";

export const COMPARE_RULE_KEYS = [
  "max_throughput_drop_pct",
  "max_goodput_drop_pct",
  "max_ttft_increase_pct",
  "max_tpot_increase_pct",
  "max_e2e_increase_pct",
  "max_latency_increase_pct",
  "max_failure_rate_increase_pp",
  "max_accuracy_drop_pp",
] as const;

export type CompareRuleKey = (typeof COMPARE_RULE_KEYS)[number];
export type CompareRules = Partial<Record<CompareRuleKey, number>>;

export interface ConfigDiff {
  key: string;
  baseline: unknown;
  candidate: unknown;
}

export interface CompareResponse {
  baseline_session_id: string;
  candidate_session_id: string;
  baseline_session?: Partial<ServiceSession>;
  candidate_session?: Partial<ServiceSession>;
  same_session?: boolean;
  single_execution?: boolean;
  comparison_mode?: "cross_session" | "same_session_jobs" | "single" | string;
  baseline_job_id?: string | null;
  candidate_job_id?: string | null;
  workload?: string | null;
  workload_q?: string | null;
  workload_match_mode?: "exact" | "fuzzy" | "fuzzy_fallback" | "unmatched" | null;
  workload_match_note?: string | null;
  stat?: CompareStat;
  stats_note?: string;
  status?: "ok" | "partial" | "incomplete" | "incomparable" | "error" | string;
  verdict?: "observed" | "pass" | "fail" | "incomplete" | string;
  exit_code?: number;
  passed?: boolean | null;
  incomparable_reason?: string | null;
  incomparable_reasons?: string[];
  rules?: Record<string, number>;
  triggered_rules?: Array<{
    rule: string;
    message: string;
    row_id?: string;
    load_key?: string;
    display_load_key?: string;
    suite_name?: string;
    limit?: number;
    actual?: number;
  }>;
  matched_count?: number;
  unmatched_count?: number;
  matched?: MatchedLoadPoint[];
  unmatched?: UnmatchedLoadPoint[];
  ambiguities?: CompareAmbiguity[];
  correctness?: CorrectnessComparisonItem[];
  peaks?: {
    stat: string;
    baseline?: {
      peak_output_throughput?: PeakSummaryItem | null;
      min_tpot?: PeakSummaryItem | null;
    };
    candidate?: {
      peak_output_throughput?: PeakSummaryItem | null;
      min_tpot?: PeakSummaryItem | null;
    };
  };
  pareto?: {
    stat: string;
    baseline: ParetoPoint[];
    candidate: ParetoPoint[];
  };
  sessions?: ServiceSession[];
  config_diffs: ConfigDiff[];
  ui_path?: string;
}

export interface JobStepReport {
  index: number;
  type: string;
  status: string;
  result_status?: string | null;
  result_passed?: boolean | null;
  run_ids?: string[];
  eval_ids?: string[];
  error?: string | null;
}

export interface JobEvalSummaryItem {
  eval_id: string;
  eval_type: string;
  suite_name: string;
  status?: string;
  passed?: boolean | null;
  correct_rate?: number | null;
  cases_count?: number | null;
}

export interface JobRecord {
  job_id: string;
  session_id: string;
  name?: string;
  notes?: string;
  session_name?: string | null;
  model?: string | null;
  revision?: string | null;
  base_url?: string | null;
  job_type: string;
  status: "queued" | "running" | "succeeded" | "failed" | "cancelled" | string;
  result_status?: "ok" | "partial" | "error" | null | string;
  result_passed?: boolean | null;
  archived?: boolean;
  progress?: {
    stage?: string;
    pct?: number;
    completed?: number;
    total?: number;
    live_tps?: number | null;
    step_index?: number;
    total_steps?: number;
    completed_steps?: number;
    steps?: JobStepReport[];
  };
  params?: Record<string, any>;
  effective_params?: Record<string, any>;
  params_summary?: Record<string, any>;
  run_ids?: string[];
  eval_ids?: string[];
  eval_summary?: JobEvalSummaryItem[];
  peak_output_tps?: number | null;
  logs_text?: string;
  logs_truncated_in_event?: boolean;
  has_logs?: boolean;
  error_message?: string | null;
  created_at?: number;
  started_at?: number | null;
  finished_at?: number | null;
  idempotent_replay?: boolean;
}

export interface EvalCasesDoc {
  eval_id: string;
  baseline_eval_id?: string | null;
  eval_type: "dataset" | "logits" | "hidden_states" | string;
  suite_name?: string;
  status?: string;
  passed?: boolean | null;
  ref_base_url?: string | null;
  summary?: Record<string, any>;
  cases?: any[];
  total?: number;
  total_cases?: number;
  has_more?: boolean;
  next_cursor?: string | null;
  counts?: Record<string, number>;
  pairing_mode?: string;
  pairing_warning?: string | null;
  available_rounds?: number[];
  case_names?: string[];
  selected_case?: Record<string, any>;
  change?: string;
}

export interface PagedSessionsResponse {
  sessions: ServiceSession[];
  next_cursor: string | null;
  has_more: boolean;
}

export interface PagedJobsResponse {
  jobs: JobRecord[];
  next_cursor: string | null;
  has_more: boolean;
}

export interface BadcaseSuite {
  suite_id: string;
  name: string;
  description?: string;
  required_priorities: string[];
  required_case_ids: string[];
  cases_count: number;
  cases: Array<Record<string, any>>;
  created_at: number;
  updated_at: number;
}

export interface BadcaseDraftResponse {
  draft: Record<string, any>;
  missing_request_body: boolean;
  missing_request_warning?: string | null;
  baseline_output_preview?: string | null;
  auto_ground_truth_applied: boolean;
  notice?: string;
  source_eval_id?: string | null;
  source_suite_name?: string | null;
}

export interface RunRequestGroupSummary {
  count: number;
  e2e_ms_p50?: number | null;
  e2e_ms_p95?: number | null;
  ttft_ms_p50?: number | null;
  ttft_ms_p95?: number | null;
  max_chunk_gap_ms_p50?: number | null;
  max_chunk_gap_ms_p95?: number | null;
  queue_wait_ms_p50?: number | null;
  queue_wait_ms_p95?: number | null;
}

export interface RunRequestEvent {
  run_id: string;
  request_id: string;
  load_point?: string | null;
  round_num?: number;
  attempt?: number;
  case_id?: string | null;
  role?: string;
  seq?: number | null;
  is_streaming?: boolean;
  success: boolean;
  http_status?: number | null;
  error_category?: string;
  error?: string | null;
  prompt_tokens?: number | null;
  completion_tokens?: number | null;
  cached_tokens?: number | null;
  cache_tokens_known?: boolean;
  cache_status?: "hit" | "miss" | "unknown" | string;
  queue_wait_ms?: number | null;
  ttft_ms?: number | null;
  decode_ms?: number | null;
  e2e_ms?: number | null;
  total_client_ms?: number | null;
  max_chunk_gap_ms?: number | null;
  p95_chunk_gap_ms?: number | null;
  mean_chunk_gap_ms?: number | null;
  chunk_count?: number;
  chunks_captured?: boolean;
  chunks_truncated?: boolean;
  timeline_note?: string;
  ts_sent_unix?: number | null;
  ts_finished_unix?: number | null;
}

export interface RunRequestsResponse {
  run_id: string;
  has_details?: boolean;
  historical_no_details?: boolean;
  message?: string;
  total?: number;
  total_events?: number;
  total_matched?: number;
  offset: number;
  limit: number;
  has_more: boolean;
  sort_by?: string;
  order?: string;
  items?: RunRequestEvent[];
  events?: RunRequestEvent[];
  summary?: RunRequestGroupSummary;
  groups?: {
    cache_status?: Record<string, RunRequestGroupSummary>;
    success?: Record<string, RunRequestGroupSummary>;
  };
}

export interface RunRequestDetailResponse extends RunRequestEvent {
  phases?: {
    queue_wait_ms?: number | null;
    ttft_ms?: number | null;
    decode_ms?: number | null;
    e2e_ms?: number | null;
    total_client_ms?: number | null;
    max_chunk_gap_ms?: number | null;
    p95_chunk_gap_ms?: number | null;
    mean_chunk_gap_ms?: number | null;
  };
  chunk_timeline?: {
    captured: boolean;
    truncated: boolean;
    chunk_count: number;
    offsets_ms: number[];
    gaps_ms: number[];
    note?: string;
  };
  telemetry?: {
    alignment_status: string;
    message?: string;
    window_start_unix?: number | null;
    window_end_unix?: number | null;
    sample_count?: number;
    clock_skew_s?: number | null;
    max_clock_skew_s?: number;
    points?: Array<Record<string, any>>;
    summary?: Record<string, any>;
  };
}

export interface TrendPoint {
  version_index: number;
  version_id: string;
  submission_id: string;
  version_label: string;
  display_label: string;
  timestamp?: number | string | null;
  session_id?: string | null;
  job_id?: string | null;
  run_ids?: string[];
  eval_ids?: string[];
  is_baseline?: boolean;
  present: boolean;
  gap: boolean;
  gap_reasons?: string[];
  status: string;
  rounds_present?: number;
  expected_rounds?: number | null;
  metrics: {
    output_throughput_tps?: number | null;
    ttft_ms?: number | null;
    tpot_ms?: number | null;
    itl_ms?: number | null;
    latency_ms?: number | null;
    failure_rate?: number | null;
    request_goodput_rps?: number | null;
    accuracy?: number | null;
  };
  efficiency?: {
    gpu_count?: number | null;
    throughput_per_gpu_tps?: number | null;
    cost_per_1m_output_tokens?: number | null;
    currency?: string | null;
  };
  vs_baseline?: {
    triggered_rules?: string[];
    passed?: boolean | null;
    jump?: {
      baseline_session_id?: string | null;
      candidate_session_id?: string | null;
      baseline_job_id?: string | null;
      candidate_job_id?: string | null;
      load_key?: string;
    };
  } | null;
  vs_prev?: {
    triggered_rules?: string[];
    passed?: boolean | null;
  } | null;
  verdict?: string;
  passed?: boolean | null;
}

export interface TrendGroup {
  group_id: string;
  kind: string;
  model?: string | null;
  load_key: string;
  workload_label?: string;
  comparable_group?: boolean;
  hardware_diffs?: Array<{
    field: string;
    values: Array<{ version_label: string; value: unknown }>;
  }>;
  series?: Record<string, Array<number | null>>;
  points: TrendPoint[];
  gaps?: Array<Record<string, any>>;
  first_regression?: {
    group_id: string;
    version_index: number;
    candidate_version_label?: string;
    baseline_version_label?: string;
    baseline_session_id?: string | null;
    candidate_session_id?: string | null;
    baseline_job_id?: string | null;
    candidate_job_id?: string | null;
    load_key?: string;
    triggered_rules?: string[];
  } | null;
  case_summary?: {
    regressed_cases?: string[];
    swapped_regressions?: Array<Record<string, any>>;
  };
}

export interface TrendResponse {
  schema_version: number;
  methodology?: Record<string, any>;
  baseline?: Record<string, any>;
  rules?: Record<string, number>;
  cost_config?: {
    gpu_price_per_hour?: number | null;
    currency?: string | null;
  };
  versions: Array<Record<string, any>>;
  groups: TrendGroup[];
  gaps?: Array<Record<string, any>>;
  first_regression?: {
    group_id: string;
    version_index: number;
    candidate_version_label?: string;
    baseline_version_label?: string;
    baseline_session_id?: string | null;
    candidate_session_id?: string | null;
    baseline_job_id?: string | null;
    candidate_job_id?: string | null;
    load_key?: string;
    triggered_rules?: string[];
  } | null;
  regressed_cases?: Array<Record<string, any>>;
  swapped_regressions?: Array<Record<string, any>>;
  incomparable_reasons?: string[];
  status: string;
  verdict: string;
  passed: boolean | null;
  exit_code: number;
}
