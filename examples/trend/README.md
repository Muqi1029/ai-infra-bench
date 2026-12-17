# Multi-Version Historical Trend Example (`aib trend` / A09)

This directory contains four synthetic offline schema v1 result directories (`v1`, `v2`, `v3`, `v4`) for demonstrating multi-version historical trend analysis.

## Included Synthetic Versions

Each version directory contains:
- `performance.jsonl` (2 rounds per version, `demo-model`, `random 1024/256`, `concurrency=8`, `seed=42`, `2x H100`, `tp_size=2`):
  - `v1`: `output_throughput_tps = 100.0` (baseline, `fp16`, `cuda_graph=True`)
  - `v2`: `output_throughput_tps = 98.0` (`-2.0%` vs `v1`, `fp16`, `cuda_graph=True`)
  - `v3`: `output_throughput_tps = 91.0` (`-9.0%` vs `v1`, first triggered regression at `--max-throughput-drop-pct 5`, `fp8`, `cuda_graph=False`)
  - `v4`: `output_throughput_tps = 101.0` (`+1.0%` vs `v1`, recovered, `fp8`, `cuda_graph=True`)
- `correctness.jsonl` (`gsm8k`, 2 cases: `case-1`, `case-2`):
  - `v1`: `accuracy = 50%` (`case-1=correct`, `case-2=wrong`)
  - `v2`: `accuracy = 50%` (`case-1=correct`, `case-2=wrong`)
  - `v3`: `accuracy = 50%` (`case-1=wrong`, `case-2=correct` — constant aggregate accuracy with swapped case pass/fail!)
  - `v4`: `accuracy = 100%` (`case-1=correct`, `case-2=correct`)

## Example Commands

1. **Threshold-gated trend with per-GPU throughput & cost (exits `1` because `v3` drops `9% > 5%`)**:

```bash
python -m ai_infra_bench.trend.cli \
  examples/trend/v1 examples/trend/v2 examples/trend/v3 examples/trend/v4 \
  --baseline v1 \
  --max-throughput-drop-pct 5 \
  --gpu-price-per-hour 1.8 \
  --currency CNY
```

2. **Observation-only mode sorted by timestamp (exits `0`, `passed=null`)**:

```bash
python -m ai_infra_bench.trend.cli \
  examples/trend/v3 examples/trend/v1 examples/trend/v4 examples/trend/v2 \
  --sort-by time \
  --format markdown
```

3. **JSON output + required case gate (`case-1` regresses on `v3`)**:

```bash
python -m ai_infra_bench.trend.cli \
  examples/trend/v1 examples/trend/v2 examples/trend/v3 examples/trend/v4 \
  --baseline v1 \
  --require-case-id case-1 \
  --format json
```
