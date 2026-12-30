# `aib` CLI Workflow & Command Reference

All 27 subcommands are lazily loaded behind `aib <subcommand>` (or `python -m ai_infra_bench.cli <subcommand>`). Common flags across HTTP commands: `--base-url` (default `http://127.0.0.1:30000`), `--api-key` (default `$OPENAI_API_KEY` or `JustKeepMe` / `EMPTY`), `--model`, `--override-payload '<json>'`, `--seed`.

---

## 1. Requests & Performance Benchmarking

### `aib req` — Single Request Smoke Test & Debug
- Stdin JSON payload: `cat request.json | aib req --base-url ... --model ...` (or `--payload-path -`)
- Plain text prompt: `aib req --prompt "Explain prefix caching." --output-len 128` (or `--prompt -`)
- Reasoning & raw SSE: `--enable-thinking` | `--disable-thinking`, `--raw`, `--disable-stream`, `--no-print`, `-v`
- Synthetic/structured modes: `--dataset {gsm8k,gpqa}`, `--input-len N --output-len M`, `--ebnf`, `--response-format-json-schema`, `--tools`

### `aib bench` — Closed-Loop & Open-Loop Load Benchmark
- Datasets: `--dataset {random,gsm8k,gpqa,sharegpt}` (or `--payload-path` / `--prompt`)
- Synthetic random lengths: `--input-len 1024 --output-len 256 --random-range-ratio 1.0 --cache-ratio 0.5`
- Load sweeps:
  - Closed-loop concurrency: `--max-concurrency 1 8 32`
  - Open-loop arrival rate: `--qps 2 4 8` (optional `--burstiness`, default `1.0` = Poisson)
- Stability & isolation: `--num-requests 100`, `--num-warmup-requests 2`, `--repeat 3`, `--disable-warmup`, `--disable-flush-cache`
- Goodput SLOs: `--goodput ttft:500 tpot:50` (supports `ttft`, `tpot`, `itl`, `e2e` in ms)
- Machine-readable outputs: `--result-path baseline.jsonl` (schema v1 JSONL for `compare`/`trend`), `--metric-path metrics.yaml` (for `plot-metrics`), `--record-requests details/req.jsonl` (request drilldown), `--capture-chunks`, `--label baseline`, `--service-version v1`, `--report-to http://studio:9091`

### `aib session-bench` (alias `session-reply-bench`) — Multi-Turn Session Replay
- Each matching JSONL file is one ordered session; `--max-concurrency` controls active sessions.
- Example:
  ```bash
  aib session-bench 'sessions/**/*.jsonl' --base-url http://127.0.0.1:30000 \
    --max-concurrency 16 --num-warmup-sessions 0 --result-path sessions.jsonl
  ```

### `aib slo` — YAML-Driven Capacity Binary Search
- Searches max `max_concurrency` or `request_rate` satisfying all `conditions` in a YAML spec.
- Example: `aib slo slo.yaml -o slo-result.yaml`

### `aib plot-metrics` — Offline Interactive Pareto & Telemetry HTML
- Renders `.yaml`/`.yml`/`.json`/`.jsonl` outputs from `aib bench` into a standalone HTML chart.
- Example: `aib plot-metrics base.yaml cand.yaml --labels baseline candidate -o compare-charts.html`

---

## 2. Offline Suites, Comparison & Trends

### `aib run` — Reproducible YAML Performance + Correctness Suite
- Runs all `performance` and `correctness` entries from a YAML suite into `results/<label>/` (or `--output-dir`).
- Key flags: `--base-url`, `--label`, `--model`, `--service-version`, `--results-dir`, `--overwrite`, `--no-probe`.
- Example: `aib run suite.yaml --base-url http://127.0.0.1:30000 --label baseline`

### `aib compare` — Offline A/B Comparison & CI Gate
- Positional args: `baseline` and `candidate` (file, directory, or label shorthand under `--results-dir`, default `results`).
- Formats: `--format {text,json,html}`, `-o <path>`, `-v` (adds P50/P99 and per-round/case details).
- Gate flags (equality passes):
  - `--max-throughput-drop-pct`
  - `--max-goodput-drop-pct`
  - `--max-ttft-increase-pct`
  - `--max-tpot-increase-pct`
  - `--max-latency-increase-pct`
  - `--max-failure-rate-increase-pp`
  - `--max-accuracy-drop-pp`
  - `--logits-atol`, `--logits-rtol`
- Exit codes: `0` (pass/observed), `1` (rule/tolerance failed), `2` (incomplete/uncomparable/error).

### `aib trend` — Multi-Version History & Cost Efficiency
- Positional args: ordered result paths or labels (`v1 v2 v3 v4`).
- Key flags: `--baseline`, `--sort-by {input_order,time}`, `--compare-mode {fixed_baseline,adjacent,both}`, `--stat {mean,p50,p95,p99}`, `--gpu-price-per-hour`, `--currency`, `--gpu-count-override`, `--required-rounds`, `--require-case-id`, regression threshold flags, `--format {text,json,markdown}`, `-o`.

---

## 3. Correctness, Numerical Parity & Bug Diagnostics

### `aib eval-dataset` — Dataset Accuracy Evaluation
- Datasets: `--evals {all,gsm8k,aime25,gpqa,hle,constrained_decoding,deepswe}` (`all` covers HTTP datasets, excluding `deepswe`).
- Key flags: `--num-questions`, `--num-shots`, `--max-concurrency`, `--repeat`, `--dataset-path`, `--config`, `--result-path`, `--metric-path`, `--label`, `--report-to`.
- DeepSWE (optional `ai-infra-bench[deepswe]`, Python 3.12+): `--deepswe-agent`, `--deepswe-environment {docker,modal}`, `--deepswe-jobs-dir`, `--deepswe-sample-seed`, `--deepswe-yes`.

### `aib eval-logits` — Top-K Logprobs Parity & Self-Checks
- Live multi-endpoint diff (first URL is reference):
  ```bash
  aib eval-logits --base-urls http://127.0.0.1:30000 http://127.0.0.1:30001 \
    --model your-model --max-tokens 16 --top-logprobs 5 --atol 0.01 --rtol 0.0
  ```
- Offline golden capture & replay: `--save-ref golden.json` on baseline, then `--ref-file golden.json` on candidate.
- Distribution & long-context modes: `--probe-suite`, `--input-len 8192 --num-prompts 4`, `--teacher-forcing`, `--prob-atol`, `--kl-tol`, `--strict-rank`, `--enable-thinking` / `--disable-thinking`.
- Single-endpoint invariants: `--check-cache-consistency` or `--check-batch-invariance --batch-size 4`.

### `aib eval-hidden-states` — Hidden-State Numerical Diff
- Requires `pip install 'ai-infra-bench[numerical]'` (NumPy) and at least two `--base-urls` (first is reference).
- Key flags: `--rtol` (default `0.01`), `--atol` (default `0.01`), `--prompt`, `--max-tokens`, `--result-path`.

### `aib badcase` — Custom Badcase Regression Assertions
- Runs Badcase YAML v1 with built-in assertions (exact, contains, regex, json_schema, tool_calls, golden_logits, no_repetition, etc.).
- Key flags: `--case-id`, `--tag`, `--required-priority` (default `P0`), `--required-case-id`, `--repeat`, `--attempts`, `--max-concurrency`, `--result-dir`, `--format {text,json}`, `--allow-custom-checker` (local CLI opt-in only).

### `aib flaky` — Determinism & Intermittent Fault Measurement
- Runs repeated attempts across concurrency levels to separate HTTP/request errors from assertion failures and compute exact-match / token-drift metrics.
- Key flags: `--attempts`, `--repeat`, `--concurrency-levels 1 4 8`, `--repro-rate-threshold`, `--min-valid-attempts`, `--target-rule`, `--logprob-atol`, `--fail-on-nondeterminism`, `--result-dir`, `--format {text,json}`.

### `aib specialty` — Built-In Engine Edge-Case Suite
- List groups and concurrency safety first: `aib specialty --list-groups`
- 7 built-in groups:
  - **Load-safe (A04-compatible)**: `long_context_boundary`, `streaming_thinking_tools`, `tokenizer`
  - **Isolated-only (stateful/disruptive)**: `prefix_cache`, `batch_invariance`, `speculative_decoding`, `cancel_recovery`
- Export generated cases as Badcase YAML without calling an endpoint:
  ```bash
  aib specialty --groups streaming_thinking_tools --export-badcases probes.yaml --offline-export
  ```
- Key flags: `[config]`, `--groups`, `--metrics-url`, `--require-telemetry`, `--boundary-thresholds 128 256 4096`, `--spec-disabled-url` / `--spec-enabled-url`, `--reference-tokenizer`, `--result-dir`, `--format {text,json}`.

### `aib stress` — Coordinated Background Load + Correctness Probes
- Injects periodic badcases or A04-compatible specialty probes while driving background traffic; reports probe metrics separately from background load.
- Key flags: `--cases <badcases.yaml>` and/or `--specialty-groups ...`, `--dataset` / `--workload`, `--max-concurrency` / `--qps`, `--duration`, `--probe-interval`, `--probe-concurrency`, `--probe-mode {all,round_robin}`, `--total-inflight-cap`, `--min-valid-probes`, `--min-overlap-probes`, `--result-dir`, `--format {text,json}`.
- Guardrail: isolated specialty groups are rejected unless `--allow-isolated-specialty` is passed locally (always rejected in Studio).

### `aib minimize` — Automatic Failing Badcase Minimization
- Delta-debugs turns, text spans, tools, and sampling knobs while preserving the original fault signature and independently re-verifying the reduced case. Never mutates input YAML.
- Key flags: `--case-id`, `--max-requests` (default `200`), `--verify-attempts` (default `2`), `--attempts`, `--min-repro-rate`, `--concurrency`, `--min-concurrency`, `--timeout-s`, `--target-rule`, `-o minimal.yaml`, `--format {text,json}`.

---

## 4. Traffic Replay, Soak, Bisect & Tuning

### `aib replay` — Timestamped Trace Replay
- Replays JSONL traces preserving relative timestamps, session ordering, and stream modes (`--preserve-stream-mode` vs `--force-stream`).
- Key flags: `--speed` (default `1.0`), `--max-concurrency` (default `32`), `--start-ms`, `--end-ms`, `--sample-count` / `--sample-ratio`, `--request-type`, `--redact-fields`, `--max-failure-rate`, `--record-requests`, `--capture-chunks`, `--result-dir`, `--format {text,json}`.

### `aib soak` — Long-Duration Stability & Post-Burst Recovery
- Drives sustained traffic (fixed `--qps` + `--payload-path`, or `--replay-trace` + `--loop-trace`) across half-open time windows, tracks degradation/recovery and server telemetry/restarts.
- Key flags: `--duration` (e.g., `2h`), `--window` (e.g., `5m`), `--warmup`, `--metrics-url`, `--require-telemetry`, `--steady-windows`, `--latency-stat {mean,p50,p95,p99}`, `--ttft-degradation-pct`, `--tpot-degradation-pct`, `--throughput-drop-pct`, `--max-error-rate-pct`, `--consecutive-windows`, `--recovery-timeout`, `--stall-threshold-ms`, `--allow-process-restart`, `--result-dir`, `--format {text,json}`.

### `aib bisect` — Automated Regression Localization
- **Manifest mode**: `aib bisect versions.yaml [--suite suite.yaml] [--max-probes 8] [--format json]`
- **Git mode**: `aib bisect --repo /path/to/repo --good <ref> --bad <ref> --prepare-script ./prep.sh --suite suite.yaml --max-probes 8 --format json`
- Key flags: `--baseline-result` / `--baseline-url`, `--repeats`, `--budget-seconds`, `--startup-timeout`, `--checkpoint` + `--resume`, `--verify-mode {monotonic,prefix,auto}`, plus all compare regression threshold flags.

### `aib tune` — Constrained Inference Config Search
- Evaluates explicit endpoints or a `parameter_grid` with local launcher isolation, effective server-arg verification, fixed-baseline correctness gating, Goodput/SLO constraints, and checkpoint/resume.
- Always preview first: `aib tune search.yaml --dry-run --format json`
- Key flags: `--budget-requests`, `--budget-seconds`, `--max-candidates`, `--max-concurrency`, `--repeats`, `--mode {same_load,capacity}`, `--comparison-baseline`, `--output-dir`, `--checkpoint`, `--resume`, `--format {text,json}`.

---

## 5. Monitoring, Hardware & Utility Commands

### `aib monitor` (aliases `aib studio`, `aib platform`)
- Headless Studio without Prometheus/Grafana:
  ```bash
  aib studio --no-prometheus --headless --port 9091
  ```
- Zero-intrusion service wrapper (auto-registers on startup, archives session on exit):
  ```bash
  aib monitor --server http://<studio-ip>:9091 --labels cluster=prod rev=v2 -- \
    python -m sglang.launch_server --model-path ... --port 30000 --enable-metrics
  ```
- Push/register modes: `--register <studio-url> --base-urls ...`, `--push-to <studio-url> --base-urls ...` (for NAT environments), `--allow-remote` for non-loopback `--listen-address`.

### `aib check-device` — Zero-PyTorch NVIDIA GPU Inspector
- Uses `libcuda.so.1` via ctypes (no `torch` or CUDA Toolkit required): `aib check-device --json` (optional repeatable `--device INDEX`).

### `aib comm-bench` (alias `aib gpu-comm`) — Zero-PyTorch Topology, P2P & NCCL
- Subcommands: `info`, `p2p`, `nccl`, `suite`.
- Examples:
  ```bash
  aib comm-bench info --json
  aib comm-bench p2p --gpus 0-7 --matrix --h2d --json
  aib comm-bench nccl --gpus 0-7 --op all_reduce,all_to_all --dtype bf16 --sizes 64K,2M,128M --json
  aib comm-bench suite --h2d --json -o comm.json
  ```

### `aib verify-weights` (alias `aib verify-sgl-weights`) — SGLang Loaded Weights Verification
- Auto-detects live URLs vs saved JSON dumps (uses `/weights_checker`, `selector=all` by default):
  ```bash
  aib verify-weights http://127.0.0.1:30000 -o baseline.json -k "$SGLANG_ADMIN_API_KEY"
  aib verify-weights baseline.json http://127.0.0.1:30000 -k "$SGLANG_ADMIN_API_KEY" --require-engram --require-draft
  aib verify-weights http://10.0.0.1:30000 http://10.0.0.2:30000 -k "$SGLANG_ADMIN_API_KEY"
  aib verify-weights baseline.json candidate.json --json
  ```
- Pass `--only-diff` to show only failing ranks, `--show-all` for full diff tensors, and `--json` for structured output (exit codes: `0=pass`, `1=fail`, `2=error`).

### `aib check-weight`, `aib token`, `aib profile-sgl`, `aib reply`
- `aib check-weight /path/to/model [-s 1,3-5,last] [-l] [--name-filter layer.0]` — inspect safetensors/PyTorch tensors and parameter counts (positional or `--path`/`-p` accepts a directory, a single `.safetensors`/`.bin` file, or an HF repo ID; `-s`/`--safetensors`/`--shards`/`--files` selects shards by number, range, step `1-10:2`, `first`/`last`, filename, or glob; `-l`/`--list-files` lists shard numbers; needs `[weight]`).
- `aib token --tokenizer <hf-id-or-path> "text"` (add `--decode` for token IDs; needs `[data]`).
- `aib profile-sgl --base-url ... --output-dir /tmp/profiles --start-step 5 --num-steps 5 --activities CPU GPU` (stop via `--stop`).
- `aib reply --payload-path data.jsonl --output-file token-ids.jsonl` — replay payloads and export input/output token IDs.
