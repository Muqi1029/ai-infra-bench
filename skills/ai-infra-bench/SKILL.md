---
name: ai-infra-bench
description: >-
  Benchmark, verify, monitor, and tune OpenAI-compatible LLM inference services
  (SGLang, vLLM, TRT-LLM) and inspect GPU/NCCL hardware using the `aib` CLI and
  AIB Studio HTTP API. Use when running LLM throughput/TTFT/TPOT/SLO benchmarks,
  comparing inference versions offline, evaluating datasets/logits/hidden-states,
  reproducing or minimizing badcases, testing flaky/stress/replay/soak/specialty
  behaviors, bisecting regressions, tuning server configs, inspecting GPU/NCCL
  communication, or querying AIB Studio — including Chinese requests such as
  推理压测、SLO 探测、版本对比、精度评测、logits 对齐、badcase 回归、偶现复现、
  长稳测试、回归定位、配置调优、GPU/NCCL 通信诊断或操作 AIB Studio.
---

# AI Infra Bench (`aib`)

Use `ai-infra-bench` (`aib`) to benchmark, verify correctness, diagnose regressions, tune server configurations, monitor services, and inspect GPU/NCCL hardware for OpenAI-compatible LLM inference stacks.

## Preflight

1. Check CLI availability:
   ```bash
   aib --version
   ```
   If `aib` is missing, install it:
   ```bash
   pip install ai-infra-bench
   # Optional extras only when needed:
   pip install 'ai-infra-bench[numerical]'    # NumPy for eval-hidden-states
   pip install 'ai-infra-bench[data,weight]'  # packaged datasets, tokenizer, safetensors
   ```
2. Default inference endpoint is `http://127.0.0.1:30000`. Verify reachability with `aib req` before running long jobs.
3. For CPU-only workflow dry runs without a real GPU server, `python examples/mock_server.py --port 30000 --profile baseline` can simulate endpoints — always label synthetic runs explicitly and never report mock numbers as real engine capacity.

## Task Router

Pick the workflow matching the user's goal and read the linked reference only when needed:

| User Goal | Primary Command / Surface | Reference |
| --- | --- | --- |
| Single request smoke test / raw SSE / stdin JSON | `aib req` | [cli-workflows.md](references/cli-workflows.md) |
| Throughput, TTFT/TPOT/ITL, Goodput, Pareto chart | `aib bench`, `aib session-bench`, `aib plot-metrics` | [cli-workflows.md](references/cli-workflows.md) |
| Max concurrency or QPS under latency SLO | `aib slo` | [yaml-schemas.md](references/yaml-schemas.md) |
| Offline A/B release comparison & CI gate | `aib run` → `aib compare` | [cli-workflows.md](references/cli-workflows.md), [verdicts-and-safety.md](references/verdicts-and-safety.md) |
| Accuracy or numerical parity check | `aib eval-dataset`, `aib eval-logits`, `aib eval-hidden-states`, `aib verify-weights` | [cli-workflows.md](references/cli-workflows.md) |
| Badcase regression, flaky rate, minimization | `aib badcase`, `aib flaky`, `aib minimize` | [yaml-schemas.md](references/yaml-schemas.md) |
| Engine edge cases & correctness under load | `aib specialty`, `aib stress` | [cli-workflows.md](references/cli-workflows.md) |
| Timestamped traffic replay & soak stability | `aib replay`, `aib soak` | [cli-workflows.md](references/cli-workflows.md), [yaml-schemas.md](references/yaml-schemas.md) |
| Multi-version trend, regression bisect, tuning | `aib trend`, `aib bisect`, `aib tune` | [cli-workflows.md](references/cli-workflows.md), [yaml-schemas.md](references/yaml-schemas.md) |
| Centralized monitoring, jobs & A/B control plane | `aib studio` / `aib monitor` + HTTP API | [studio-api.md](references/studio-api.md) |
| GPU specs, P2P/NCCL comm, weights, tokenizer, profiling | `aib check-device`, `aib comm-bench`, `aib check-weight`, `aib token`, `aib profile-sgl` | [cli-workflows.md](references/cli-workflows.md) |

## Non-Negotiable Agent Rules

1. **Separate execution status from release verdict (`2 > 1 > 0`)**:
   - `0` (`pass` or `observed`): Complete evidence and no configured rule/tolerance failure. Note: `observed` has `passed: null` — report "no gate configured", not "passed".
   - `1` (`fail`): Complete evidence with an explicit threshold, required gate (e.g., `P0` badcase), or numerical tolerance failure.
   - `2` (`incomplete` / error): Invalid config, HTTP/runtime error, missing rounds/cases, unmatched load points, or unverifiable reference. **Never treat `2` or `passed: null` as `pass`.**
   - On Studio HTTP APIs, HTTP `200` only means the API call succeeded; always inspect `comparison.verdict` / `comparison.exit_code` or `job.status` + `job.result_passed`.
2. **Use the right machine-readable output flag per command**:
   - `--format json`: `compare`, `badcase`, `flaky`, `specialty`, `stress`, `replay`, `soak`, `trend`, `bisect`, `tune`, `minimize`.
   - `--json`: `check-device`, `comm-bench` (`info`, `p2p`, `nccl`, `suite`), `verify-weights`.
   - File artifacts (`--result-path`, `--metric-path`, `-o`): `bench`, `session-bench`, `run`, `slo`, `eval-dataset`, `eval-logits`, `eval-hidden-states`.
3. **Preview and bound expensive or stateful operations**:
   - Always run `aib tune <config> --dry-run` before executing a search, and enforce explicit budgets (`--max-candidates`, `--budget-requests`, `--budget-seconds`, `--max-probes`, `--max-requests`).
   - Before submitting a Studio job, call `POST /api/jobs/validate` and pass `Idempotency-Key` on `POST /api/jobs` so retries are safe.
4. **Protect credentials and untrusted code boundaries**:
   - Never embed API keys in YAML configs, logs, or exported reports; pass `--api-key` or `OPENAI_API_KEY` (or request-only `headers` in Studio).
   - Keep `custom_checker` disabled unless the user explicitly asks to run a local checker with `--allow-custom-checker`. Shared Studio strictly rejects `custom_checker` (`400 custom_checker_forbidden`).
5. **Preserve comparability**:
   - Keep `model`, `dataset`, lengths, `num_requests`, concurrency/QPS, `seed`, warmup, and cache-flush settings identical across baseline and candidate. Multi-round comparisons take the **median across rounds**, not pooled percentiles.

## Core Playbooks

### 1. Offline A/B Version Comparison & CI Gate

Use when upgrading serving engine versions, quantization, parallelism, or flags (baseline can be stopped after capture):

```bash
aib run suite.yaml --base-url http://127.0.0.1:30000 --label baseline
aib run suite.yaml --base-url http://127.0.0.1:30001 --label candidate

aib compare baseline candidate \
  --max-throughput-drop-pct 5 \
  --max-ttft-increase-pct 10 \
  --max-accuracy-drop-pp 1 \
  --format json -o comparison.json
```

Optionally export a self-contained offline report with `--format html -o comparison.html`.

### 2. Badcase Reproduction, Minimization & Stress Verification

Use when an engineer hands over a failing request or production bug:

```bash
# 1. Verify reproduction with badcase YAML v1 (P0 failure returns exit code 1)
aib badcase cases.yaml --base-url http://127.0.0.1:30000 --result-dir results/bc --format json

# 2. If intermittent, measure flaky failure rate and token drift across concurrency
aib flaky cases.yaml --base-url http://127.0.0.1:30000 --attempts 5 --concurrency-levels 1 8 --format json

# 3. Shrink a long multi-turn/tool payload to a minimal reproducible YAML
aib minimize cases.yaml --base-url http://127.0.0.1:30000 --max-requests 100 -o minimal.yaml --format json

# 4. Check whether the bug only appears under concurrent load
aib stress --cases minimal.yaml --base-url http://127.0.0.1:30000 \
  --dataset random --input-len 512 --output-len 64 --max-concurrency 1 8 --duration 60s --format json
```

### 3. AIB Studio Control Plane (Read, Submit, Poll, Drill Down)

Use when a shared `aib studio` server is running (e.g., `aib studio --no-prometheus --headless --port 9091`):

1. **Discover**: `GET /api/platform/info` (verify `api_version`, `supported_job_types`, `capabilities`).
2. **Locate sessions**: `GET /api/sessions?model=<m>&revision=<rev>&view=summary&limit=20`.
3. **Compare**: `GET /api/compare?sessions=<base_id>,<cand_id>&view=summary&stat=p95&max_ttft_increase_pct=15`.
4. **Drill down**:
   - Regressed eval cases: `GET /api/evals/<cand_eval_id>/cases?baseline_eval_id=<base_eval_id>&change=regressed&limit=20`
   - Slow/failed requests: `GET /api/runs/<run_id>/requests?sort_by=e2e_ms&order=desc&limit=20`
   - Single request timeline + aligned server telemetry: `GET /api/runs/<run_id>/requests/<request_id>`
5. **Submit jobs safely**: `POST /api/jobs/validate` → `POST /api/jobs` (with `Idempotency-Key`) → poll `GET /api/jobs/<job_id>?include_logs=false` every 1–5s until `succeeded`, `failed`, or `cancelled` → call `POST /api/jobs/<job_id>/cancel` on timeout.

See [studio-api.md](references/studio-api.md) for auth headers, pagination cursors, and all error codes.

### 4. Multi-Version Trend, Regression Bisect & Config Tuning

```bash
# Multi-version trend & GPU cost efficiency
aib trend v1 v2 v3 v4 --baseline v1 --max-throughput-drop-pct 5 \
  --gpu-price-per-hour 1.8 --currency USD --format json

# Locate first regressing version from a manifest (or use --repo/--good/--bad/--prepare-script for Git)
aib bisect versions.yaml --max-probes 8 --format json

# Preview search space first (zero side effects), then run within explicit budgets
aib tune search.yaml --dry-run --format json
aib tune search.yaml --max-candidates 8 --budget-requests 500 --budget-seconds 1800 \
  --output-dir results/tune-run --format json
```

### 5. Zero-PyTorch GPU & Inter-GPU Diagnostics

```bash
aib check-device --json
aib comm-bench info --json
aib comm-bench suite --sizes 64K,2M,128M --json -o comm-report.json
```

## Reference Files

- [references/cli-workflows.md](references/cli-workflows.md): Complete flag and usage reference for all 27 `aib` subcommands.
- [references/yaml-schemas.md](references/yaml-schemas.md): Validated YAML and JSONL templates (`suite`, `badcase`, `slo`, `specialty`, `bisect`, `tune`, `replay`).
- [references/studio-api.md](references/studio-api.md): AIB Studio HTTP/SSE endpoints, auth scopes, pagination, idempotency, and error codes.
- [references/verdicts-and-safety.md](references/verdicts-and-safety.md): Exit codes, comparability rules, secret handling, `custom_checker` constraints, and common pitfalls.
