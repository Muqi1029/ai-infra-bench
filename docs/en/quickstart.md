# Quickstart

Requires Python 3.10+ and an OpenAI-compatible inference server (default `http://127.0.0.1:30000`). Core benchmarking, local dataset evaluation, logprob comparison, and offline version comparison run on CPU with only `aiohttp`, `PyYAML`, and `tqdm` (no PyTorch, NumPy, or internet access required).

## 1. Install

::: code-group

```bash [pip]
pip install ai-infra-bench
# Optional: NumPy for eval-hidden-states
pip install 'ai-infra-bench[numerical]'
# Optional: packaged datasets, tokenizers & safetensors audit
pip install 'ai-infra-bench[data,weight]'
```

```bash [uv]
uv tool install ai-infra-bench
uv pip install 'ai-infra-bench[numerical,data,weight]'
```

```bash [Agent Skill]
# Install the Agent Skill for Claude Code, Codex, Cursor, Antigravity, etc.
npx skills add Muqi1029/ai-infra-bench --skill ai-infra-bench
```

:::

> The skill source lives at [`skills/ai-infra-bench/`](https://github.com/Muqi1029/ai-infra-bench/tree/main/skills/ai-infra-bench) and can also be copied directly into `.agents/skills/` (or `~/.agents/skills/`) for air-gapped environments.

## 2. Compare Two Inference Versions with One YAML Suite

Even after the baseline server is shut down, you can compare throughput, latency, accuracy, per-sample regressions, and logprobs from local files:

```bash
# Optional CPU-only local demo using synthetic mock servers (workflow verification only, not real engine numbers):
# python examples/mock_server.py --port 30000 --profile baseline &
# python examples/mock_server.py --port 30001 --profile candidate &

aib run examples/suite.yaml --base-url http://127.0.0.1:30000 --label baseline
aib run examples/suite.yaml --base-url http://127.0.0.1:30001 --label candidate

# Terminal summary, machine-readable JSON, or offline single-file HTML
aib compare baseline candidate
aib compare baseline candidate --format json -o comparison.json
aib compare baseline candidate --format html -o comparison.html
```

## 3. Metric Units, Comparability & Exit Codes

- **Units & Aggregation**: Throughput uses `tokens/s` (`output_throughput_tps`) and `req/s` (`request_throughput_rps`, `request_goodput_rps`); latencies use `ms` (default table shows `P95`, `--verbose` adds `P50`/`P99` and per-round values); accuracy and failure rates are stored as `0..1` ratios and compared in percentage points (`pp`). Multi-round points report the **median across rounds** (median of per-round P95, distinct from pooled P95 across merged requests).
- **Comparability**: Performance pairing matches model, dataset, input/output lengths, request count, concurrency/QPS, burstiness, seed, warmup policy, and cache-flush policy (Goodput also requires identical SLOs). Service version, quantization, hardware, and parallelism are reported separately as experiment differences. Legacy YAML/JSON/JSONL files from `--metric-path` can still be inspected with `aib compare`, with missing conditions marked `unknown` and an `incomplete` verdict (exit code `2`).
- **Exit Codes**:
  - `0`: Completed cleanly with no configured rule or numerical check failure.
  - `1`: One or more configured regression thresholds (e.g., `--max-throughput-drop-pct`, `--max-accuracy-drop-pp`) or logits tolerances failed. Exact equality at the limit passes.
  - `2`: Invalid arguments/config, parse errors, empty/all-failed runs, partial failures, unilateral missing workloads, or insufficient comparability metadata (`2` takes precedence over `1`).

## 4. Standalone Commands

```bash
# Smoke test
aib req --base-url http://127.0.0.1:30000 --model your-model --prompt "Explain prefix caching in one sentence."

# Benchmark with both legacy YAML metrics and schema v1 JSONL results
aib bench \
  --base-url http://127.0.0.1:30000 \
  --model your-model \
  --dataset random --input-len 1024 --output-len 256 \
  --num-requests 100 --max-concurrency 1 8 32 \
  --goodput ttft:500 tpot:50 \
  --disable-flush-cache \
  --metric-path metrics.yaml \
  --result-path baseline.jsonl

aib plot-metrics metrics.yaml -o metrics.html
```

## Next Steps

- [Benchmark & SLO](/en/benchmark): random loads, prefix caching, session replay, and SLO search
- [Evaluation](/en/evaluation): dataset accuracy, Top-K logits diff, and hidden-states checks
- [Requests & Tools](/en/tools): stdin debugging, monitoring stack, inter-GPU comm benchmarks, GPU & weight checks
- [CLI & Metrics](/en/reference): all subcommands, metric formulas, and FAQ
