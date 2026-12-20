# Verdicts, Comparability, Safety & Troubleshooting

## 1. Tri-State Verdict & Exit Code Contract

Across `compare`, `badcase`, `flaky`, `specialty`, `stress`, `replay`, `soak`, `trend`, `bisect`, `tune`, and Studio `/api/compare`, `aib` strictly separates **execution completion** from **gate verdict** with priority **`2 > 1 > 0`**:

| `verdict` | `passed` | `exit_code` | Meaning & Agent Action |
| --- | --- | ---: | --- |
| `pass` | `true` | `0` | Complete evidence; all configured rules, required gates (`P0`), and verified numerical checks passed. |
| `observed` | `null` | `0` | Complete evidence, but no gate threshold or reference check was configured. Report observed deltas; do **not** claim "passed". |
| `fail` | `false` | `1` | Complete evidence with at least one triggered regression rule, required badcase failure, or numerical tolerance breach. Block release and drill down. |
| `incomplete` | `null` | `2` | Execution/HTTP error, invalid config, missing rounds/cases, unmatched load points, missing comparability fields, or unverified reference. Never downgrade to `pass` — fix data collection and rerun. |

Key edge cases enforced by `aib`:
- Exact equality at a threshold boundary passes (`delta == limit` → pass).
- A swapped regression (candidate fixes one P1 case while breaking a P0 case at the same aggregate accuracy) still triggers `fail` (`1`).
- Deleting or missing detail artifacts/rounds degrades a comparison from `1` or `0` to `incomplete` (`2`).
- In `flaky`, HTTP/transport errors are tracked separately (`request_errors`) and excluded from the valid-attempt denominator rather than counted as wrong answers.
- `eval-logits` without `--ref-file` and with a single URL runs in capture-only mode (`passed: null`). `eval-hidden-states` always requires an explicit reference URL.

---

## 2. Comparability & Metric Aggregation Rules

- **Performance pairing key**: `model`, `dataset`, `input_len`, `output_len`, `num_requests`, `max_concurrency` / `qps`, `burstiness`, `seed`, warmup policy, cache-flush policy, and payload/override digests (Goodput also requires identical SLO specs).
- **Non-pairing metadata** (displayed separately as experiment diffs): `service_version`, `revision`, quantization, parallelism (`tp`/`dp`/`ep`), hardware, and endpoint URL.
- **Multi-round aggregation**: Reports the **median across rounds** (e.g., median of per-round P95 latencies), not pooled percentiles across concatenated requests.
- **Per-backend serialization in Studio**: Concurrent jobs targeting the same backend URL queue automatically to prevent benchmark cross-talk.

---

## 3. Security, Redaction & Side-Effect Discipline

- **Secrets**: `api_key`, `authorization`, `token`, `password`, and `secret` fields are redacted to `***` in persisted records, logs, SSE, and exports. Still, never write live credentials into YAML files, CLI shell history shared in reports, or git commits.
- **No arbitrary code in shared Studio**: `custom_checker` is blocked by default in local CLI (`--allow-custom-checker` required) and unconditionally rejected in Studio (`400 custom_checker_forbidden`, checked recursively across cases and turns).
- **Scoped lifecycle & budgets**:
  - `aib tune` and `aib bisect` only manage processes/worktrees spawned by the current run and clean them up on exit/cancel.
  - Always set explicit caps (`--max-requests`, `--max-candidates`, `--budget-seconds`, `--max-probes`, `--total-inflight-cap`) when running autonomously.
- **Isolated specialty tests**: `prefix_cache`, `batch_invariance`, `speculative_decoding`, and `cancel_recovery` flush caches or disrupt server state — never mix them into production traffic or `aib stress` unless intentionally isolated.

---

## 4. Common Pitfalls & Quick Fixes

| Symptom | Likely Cause | Fix |
| --- | --- | --- |
| `compare` returns exit code `2` (`incomplete`) | Mismatched seed/length/warmup/flush_cache, missing round, or legacy `--metric-path` lacking full conditions | Run both versions with the same `suite.yaml` via `aib run`, or inspect `incomplete_reasons` in `--format json` output. |
| `eval-hidden-states` unavailable (`capabilities.eval_hidden_states: false`) | Optional `numpy` extra not installed | Install `pip install 'ai-infra-bench[numerical]'`. |
| `sharegpt` resizing or `aib token` fails with import error | Optional `transformers`/`datasets` extra not installed | Install `pip install 'ai-infra-bench[data]'`. |
| `aib check-weight` fails on safetensors | Optional `safetensors`/`ml-dtypes` extra not installed | Install `pip install 'ai-infra-bench[weight]'`. |
| `aib stress` returns `exit_code=2` immediately | `total_inflight_cap` prevented background and probe requests from overlapping (`min_overlap_probes` unmet) | Increase `--total-inflight-cap` or background concurrency/duration so probes execute concurrently with background load. |
| `aib comm-bench nccl` crashes across NUMA nodes | CUmem host enable conflict in container/driver | Keep default `--cumem 0` (or test `--backend torch` if `libnccl.so.2` is missing). |
| `POST /api/jobs` returns `409 idempotency_conflict` | Reused an `Idempotency-Key` with modified request body | Use a new `Idempotency-Key` for new parameters, or reuse the exact original payload to replay. |
| `aib monitor` warns metrics endpoint returned HTML | Serving engine started without Prometheus metrics enabled | Pass `--enable-metrics` (SGLang) or verify `--metric-path` (default `/metrics`). |
