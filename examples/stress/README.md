# Stress-Coordinated Accuracy Examples (A04)

Run background load and periodic A01/A02 correctness probes in the same task, reporting isolated background performance metrics, probe accuracy, overlap proof, and failure windows.

## Files

- `traffic.jsonl`: Synthetic background chat workload cycled during each load tier.
- `cases.yaml`: A01 badcase probes (`P0` and `P1`) injected on `--probe-interval`.

## Quick Demo (against local mock server)

From the repository root:

```bash
# Terminal 1: start the CPU-only mock OpenAI server
/data/muqi/projects/ai-infra-bench/.venv/bin/python examples/mock_server.py --port 30000

# Terminal 2: run stress across concurrency tiers 1 and 8 (5s per tier, probe every 1s)
/data/muqi/projects/ai-infra-bench/.venv/bin/python -m ai_infra_bench.stress.cli \
  --workload examples/stress/traffic.jsonl \
  --cases examples/stress/cases.yaml \
  --max-concurrency 1 8 \
  --duration 5s \
  --probe-interval 1s \
  --warmup-requests 2 \
  --base-url http://127.0.0.1:30000 \
  --model demo-model \
  --result-dir results/stress/demo \
  --format json
```

You can also combine or replace `--cases` with A04-compatible specialty groups (`long_context_boundary`, `streaming_thinking_tools`):

```bash
/data/muqi/projects/ai-infra-bench/.venv/bin/python -m ai_infra_bench.stress.cli \
  --workload examples/stress/traffic.jsonl \
  --specialty-groups streaming_thinking_tools \
  --max-concurrency 1 8 \
  --duration 5s \
  --probe-interval 2s \
  --base-url http://127.0.0.1:30000
```

Isolated-only specialty groups (`prefix_cache`, `batch_invariance`, `speculative_decoding`, `cancel_recovery`) are rejected in pre-flight unless `--allow-isolated-specialty` is passed explicitly.
