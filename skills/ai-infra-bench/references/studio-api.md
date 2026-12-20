# AIB Studio HTTP & Agent API Reference

AIB Studio (`aib studio --no-prometheus --headless --port 9091`) exposes a single-process SQLite + JSONL + SSE control plane. UI and external agents share the exact same IDs (`session_id`, `job_id`, `run_id`, `eval_id`) and JSON contracts.

---

## 1. Discovery, Auth & Conventions

### First Step: Discover Capabilities
```bash
curl -sS "$STUDIO/api/platform/info"
```
Check:
- `api_version` (`"1.0"`)
- `supported_job_types`: `["bench", "slo", "eval_dataset", "eval_logits", "eval_hidden_states", "badcase", "stress", "suite"]`
- `capabilities`: `compare_summary`, `case_pagination`, `idempotent_jobs`, `yaml_suite`, `offline_export`, `eval_logits`, `eval_hidden_states` (`false` if NumPy is absent), `badcase`, `stress`, `request_drilldown`, `trend`, `suite_ingest`, `prometheus`, `grafana`, `auth_enabled`, `auth_scopes`. Also returns current `auth_scope` (`"read"` | `"execute"` | `"admin"` | `null`).

### Optional Auth Scopes (`admin` > `execute` > `read`)
When enabled on the server via `AIB_STUDIO_READ_TOKEN`, `AIB_STUDIO_EXEC_TOKEN`, or `AIB_STUDIO_ADMIN_TOKEN`, pass:
- `Authorization: Bearer <token>` or `X-AIB-Token: <token>` (or `POST /api/auth/session` / `DELETE /api/auth/session` for browser `HttpOnly; SameSite=Strict` cookie sessions; CLI flags also read `$AIB_STUDIO_TOKEN` / scope env vars)

### Units & Pagination
- Timestamps (`*_ts`, `*_at`): Unix seconds (`float`)
- Latencies (`ttft_*_ms`, `tpot_*_ms`, `e2e_*_ms`): milliseconds (`ms`)
- Throughput: `tokens/s` or `req/s`; accuracy: `0.0`–`1.0` (delta in `pp`); percent change (`delta_pct`): `%` (`null` if baseline is `0`)
- Cursor pagination (`limit` + `cursor`) returns `next_cursor` and `has_more`. On `/api/evals/{eval_id}/cases`, `total` is the full filtered match count across all pages.

### Structured Error Responses
All 4xx/5xx responses return JSON `{ "error": "...", "code": "...", "field": "..." }`. Branch on `code`:
- `400`: `missing_field`, `invalid_param`, `invalid_limit`, `invalid_cursor`, `invalid_job_type`, `invalid_yaml`, `unknown_field`, `missing_inference_url`, `custom_checker_forbidden`
- `401`: `unauthorized`
- `404`: `session_not_found`, `job_not_found`, `run_not_found`, `eval_not_found`, `target_not_found`, `not_found`
- `409`: `job_already_terminal`, `job_active`, `idempotency_conflict`

---

## 2. Endpoint Reference

### Platform & Live Telemetry
- `GET /health` — liveness probe
- `GET /api/platform/info` — version, `supported_job_types`, `capabilities`
- `GET /api/targets` — online registered targets (`model`, `revision`, `cluster`, `q`)
- `GET /api/monitor/live` — live telemetry snapshot (`telemetry_freshness`, `inference_reachable`)
- `GET /api/monitor/timeseries?target=<t>&minutes=30` — scraped `/metrics` time series (`1–180` min)
- `POST /api/probe` — probe an endpoint (`base_url`, optional ephemeral `api_key`/`headers`; never stored)
- `POST /api/register` — register pull target and probe metadata

### Sessions, Jobs & Drilldown
- `GET /api/sessions` — filter by `status`, `model`, `revision`, `cluster`, `q`, `since`, `until`, `limit` (`1–500`), `cursor`, `view` (`summary` | `full`)
- `GET /api/sessions/{session_id}?view=summary|full`
- `PATCH /api/sessions/{session_id}` — update `name`, `revision`, `model`, `notes`, `labels`, `is_baseline`
- `DELETE /api/sessions/{session_id}`
- `GET /api/jobs` — filter by `session_id`, `status`, `job_type`, `model`, `revision`, `q`, `since`, `until`, `limit`, `cursor`, `include_logs=false`, `include_params`
- `GET /api/jobs/{job_id}?include_logs=false` — returns `status`, `result_status`, `result_passed`, `run_ids`, `eval_ids`, `progress.steps`, redacted `effective_params`
- `PATCH /api/jobs/{job_id}` — edit `name` / `notes`
- `DELETE /api/jobs/{job_id}` — delete terminal job (`409 job_active` if queued/running)
- `GET /api/runs/{run_id}` — single benchmark run summary
- `GET /api/runs/{run_id}/requests` — slow/failed request drilldown (`sort_by=e2e_ms|ttft_ms|max_chunk_gap_ms`, `order=desc|asc`, `offset`, `limit`, `cache_status=hit|miss|unknown`, `success=true|false`, `min_input_tokens`, `max_input_tokens`, `role`, `load_point`)
- `GET /api/runs/{run_id}/requests/{request_id}` — phased timing breakdown + aligned server telemetry window
- `GET /api/evals/{eval_id}` — correctness eval summary
- `GET /api/evals/{eval_id}/cases` — per-case or paired diff drilldown (`baseline_eval_id`, `eval_ids`, `baseline_eval_ids`, `change=all|regressed|improved|changed|both_wrong|both_correct|unpaired`, `round`, `case_name`, `limit`, `cursor`)

### Badcase Suites
- `GET /api/badcases`, `POST /api/badcases`, `GET /api/badcases/{suite_id}?format=json|yaml`, `POST /api/badcases/{suite_id}/cases`, `DELETE /api/badcases/{suite_id}`
- `POST /api/badcases/draft-from-case` — generate an editable badcase draft from a failed eval case (`eval_id`, `case_id`, `raw_case`)
- Any nested `custom_checker` or `allow_custom_checker=true` returns `400 custom_checker_forbidden`.

### Comparison, Trend & Export
- `GET /api/compare` — `sessions=A,B`, `view=summary|full`, `stat=p95|p50|p99|mean`, optional `baseline_job_id`, `candidate_job_id`, `workload`, plus threshold rules (`max_throughput_drop_pct`, `max_goodput_drop_pct`, `max_ttft_increase_pct`, `max_tpot_increase_pct`, `max_e2e_increase_pct`, `max_latency_increase_pct`, `max_failure_rate_increase_pp`, `max_accuracy_drop_pp`)
- `GET /api/trend` — `sessions=A,B,C`, `baseline`, `sort_by=input_order|time`, `compare_mode=both|fixed_baseline|adjacent`, `stat`, `job_ids`, `required_rounds`, `gpu_price_per_hour`, `currency`, `gpu_count_override`, `require_case_id`, plus threshold rules
- `GET /api/compare/export` — same query params as `/api/compare`, plus `format=html|json` (offline, secret-free)

### Job Validation, Idempotent Submission, Cancel & Ingest
- `POST /api/jobs/validate` — validate params and preview load points without queueing
- `POST /api/jobs` — submit async job; pass header `Idempotency-Key` (same key + same payload replays original job with `idempotent_replay: true`; same key + different payload returns `409 idempotency_conflict`). Optional `params.headers` are forwarded in memory only and never persisted or logged.
- `POST /api/jobs/{job_id}/cancel` — cancel queued/running job (`200` idempotent if already `cancelled`; `409 job_already_terminal` if `succeeded`/`failed`)
- `POST /api/ingest` — ingest offline CLI results (`bench`, `slo`, `eval_dataset`, `eval_logits`, `eval_hidden_states`, `badcase`, `suite`); `kind="suite"` accepts `bench_runs`, `correctness_runs`, or raw schema v1 `records` and creates a linked `jobs` row (CLI: `aib run ... --report-to <studio_url>` and `aib monitor --import-dir <dir> --server <studio_url>`)

### SSE Event Stream
- `GET /api/events` pushes wake-up notifications (`job_updated`, `job_deleted`, `job_log`, `session_updated`, `target_changed`, `telemetry`). Always read authoritative state via `GET` endpoints.

---

## 3. Agent Polling Protocol

1. Call `POST /api/jobs/validate` first to confirm effective parameters and load-point count.
2. Submit with `POST /api/jobs` and a deterministic `Idempotency-Key`; save `job_id`.
3. Poll `GET /api/jobs/{job_id}?include_logs=false` every 1–5s.
4. On transient 5xx or network error, retry `GET` — never re-`POST` without the same `Idempotency-Key`.
5. Stop when `status` reaches a terminal state (`succeeded`, `failed`, or `cancelled`). If exceeding time budget, call `POST /api/jobs/{job_id}/cancel`.
6. Inspect both `status` and `result_passed` (`null` means no gate threshold configured / capture-only, not pass).

Reference stdlib-only scripts in the repository: `examples/studio_agent/query_compare.py` and `examples/studio_agent/submit_and_poll.py`.
