# Long-Duration Soak & Post-Burst Recovery Examples (A06)

Run fixed-QPS soak tests or A05 timestamped trace replay soak tests with half-open completion windowing, Prometheus telemetry alignment, degradation/recovery tracking, and bounded memory retention.

## Files

- `soak_requests.jsonl`: Synthetic sanitized chat & completion payloads cycled at the configured `--qps` rate.

## Quickstart against the local mock server

Start the CPU-only mock server in one terminal:

```bash
/data/muqi/projects/ai-infra-bench/.venv/bin/python examples/mock_server.py --port 30000 --profile baseline
```

Run a short 10-second QPS soak test with 2-second windows (`steady_windows=2`) in another terminal:

```bash
/data/muqi/projects/ai-infra-bench/.venv/bin/python -m ai_infra_bench.soak.cli \
  --duration 10s \
  --qps 4 \
  --payload-path examples/soak/soak_requests.jsonl \
  --window 2s \
  --warmup 2s \
  --steady-windows 2 \
  --consecutive-windows 2 \
  --recovery-timeout 6s \
  --base-url http://127.0.0.1:30000 \
  --model demo-model \
  --result-dir results/soak/demo
```

Or run a 12-hour soak test (production/staging target):

```bash
aib soak --duration 12h --qps 10 --payload-path examples/soak/soak_requests.jsonl --window 60s \
  --warmup 5m --steady-windows 3 --recovery-timeout 300s --metrics-url http://127.0.0.1:30000/metrics \
  --result-dir results/soak/12h-run
```

Or run using A05 timestamped trace replay mode (mutually exclusive with `--qps` and `--payload-path`):

```bash
/data/muqi/projects/ai-infra-bench/.venv/bin/python -m ai_infra_bench.soak.cli \
  --replay-trace examples/replay/traffic.jsonl \
  --speed 5 \
  --loop-trace \
  --duration 6s \
  --window 1s \
  --steady-windows 2 \
  --base-url http://127.0.0.1:30000 \
  --model demo-model \
  --result-dir results/soak/replay-demo
```

## Phase Timeline & Relationship

- **Payload cycling (`cycle_period_s`)**: In QPS mode, `soak_requests.jsonl` is cycled round-robin every `len(payloads) / qps` seconds (`3 / 4 = 0.75s` above). In replay mode with `--loop-trace`, the selected trace span is repeated every `trace_span / speed` seconds.
- **Warmup (`--warmup`, `--warmup-requests`)**: Executed before `t0_mono` and excluded from `windows.jsonl` and steady-state baseline calculations.
- **Steady reference (`--steady-windows`)**: The initial `steady_windows` post-warmup half-open windows `[0, steady_windows * window)` establish baseline `ttft_ms`, `tpot_ms`, `output_throughput_tps`, and `error_rate_pct`.
- **Burst & recovery (`--consecutive-windows`, `--recovery-timeout`)**: Evaluation windows `[steady_windows * window, duration)` are checked with boundary-inclusive `>=` rules. Confirmed anomalies record `start_window`, `end_window`, `peak_window`, `recovery_time_s`, and fail with exit code `1` on `non_recovery` or `recovery_timeout_exceeded`.
- **Drain (`--drain-timeout`)**: After `duration` or `SIGINT`, new arrivals stop immediately, inflight requests drain up to `--drain-timeout`, stragglers are cancelled as `incomplete_requests`, and the final partial window is flushed to `windows.jsonl`.
