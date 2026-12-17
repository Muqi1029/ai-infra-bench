# `aib tune` · Inference Service Configuration Search

`aib tune` searches server configurations (either pre-deployed `endpoints` or an enumerable `parameter_grid` bound to an explicit `launcher`) under correctness, latency SLO, and request/time/concurrency budgets.

## Quick Start

### 1. Dry-Run Preview (Zero Side Effects)

Preview deduplicated combinations, skip reasons (`duplicate`, `invalid`, `over_budget`), estimated request counts, and budget caps without sending any HTTP requests or spawning servers:

```bash
python -m ai_infra_bench.tune.cli examples/tune/search.yaml --dry-run
python -m ai_infra_bench.tune.cli examples/tune/search.yaml --dry-run --format json
```

### 2. Run Against Deployed Endpoints or Local Launcher

```bash
python -m ai_infra_bench.tune.cli examples/tune/search.yaml \
  --comparison-baseline results/baseline \
  --budget-requests 200 \
  --budget-seconds 300 \
  --repeats 3 \
  --output-dir results/tune_run
```

### 3. Resume After Budget Interruption

```bash
python -m ai_infra_bench.tune.cli examples/tune/search.yaml \
  --output-dir results/tune_run \
  --resume \
  --budget-requests 400
```

## Key Behaviors

- **Effective config verification**: Probes `/get_server_info` and `/v1/models`. Any candidate whose effective runtime args mismatch or cannot be verified is isolated in `unverified_candidates` and never selected as a verified winner.
- **Correctness gating**: Uses `ai_infra_bench.compare` against the fixed baseline to reject accuracy regressions (`max_accuracy_drop_pp`) and critical badcase (`P0` / `required_case_ids`) failures.
- **SLO gating & Goodput ranking**: Uses `ai_infra_bench.slo.evaluate_conditions` for latency/reliability thresholds and ranks feasible candidates by median `request_goodput_rps` descending with deterministic `tie_break_order`.
- **Same-load vs Capacity mode**: `--mode same_load` compares all candidates at the same load; `--mode capacity` calls `slo.run_slo` per candidate to locate its max feasible concurrency/QPS operating point and records all probe points.
- **Exit codes (`2 > 1 > 0`)**:
  - `0`: Full search finished cleanly and a feasible verified winner was found.
  - `1`: Full search finished cleanly with zero incomplete errors, and all candidates violated constraints (`no_feasible_config`).
  - `2`: Partial/budget-cut search, startup failure, missing Goodput/metrics, or unverified effective config blocking completeness.
