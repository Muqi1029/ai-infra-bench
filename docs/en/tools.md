# Requests & Tools

Single-request stdin debugging, local Prometheus + Grafana telemetry, zero-PyTorch inter-GPU comm benchmarks, GPU detection, and weight inspection.

## Request Debugging (`aib req`)

::: code-group

```bash [Prompt]
aib req \
  --base-url http://127.0.0.1:30000 \
  --model your-model \
  --prompt "What is prefix caching?"
```

```bash [File & Stdin (-)]
# Send JSON from file
aib req --payload-path request.json

# Read JSON payload from stdin (equivalent forms)
cat request.json | aib req --payload-path - --model your-model
cat request.json | aib req

# Read plain-text prompt from stdin
cat prompt.txt | aib req --prompt - --max-tokens 128
```

```bash [Override & Thinking]
aib req \
  --prompt "Solve x + 2 = 5" \
  --disable-thinking \
  --override-payload '{"temperature":0,"seed":42}'
```

:::

- Streams by default; pass `--disable-stream` for single JSON, `--raw` for raw SSE frames, or `--no-print` for metrics only. Payloads with `prompt` and no `messages` route to `/v1/completions`.
- Process exit code reflects request health: `0` on a complete valid response, `1` on connection/HTTP/stream/abort failure (suitable for health probes), and `2` on invalid CLI arguments or input files.

## Real-Time Monitoring & Benchmark Studio (`aib monitor` / `aib studio`)

Launches Prometheus (`:9090`), Grafana (`:3000`), and the unified Registry & Benchmark Studio Web UI (`:9091`). Inference backends auto-register on startup for continuous monitoring, while the Web UI runs `bench` / `slo` / `eval-dataset` / `eval-logits` / `eval-hidden-states` and persists windowed server telemetry into SQLite for side-by-side comparison:

::: code-group

```bash [1. Start Platform Server]
# Deploy on a fixed-IP CPU host (open http://<ip>:9091 for Studio Web UI)
aib monitor --listen-address 0.0.0.0 --allow-remote
# Alias: aib studio --listen-address 0.0.0.0 --allow-remote
```

```bash [2. Zero-Intrusion Wrapper (Recommended)]
# Wrap any serving command: auto-detects port/model/GPUs, waits for /metrics readiness,
# auto-negotiates direct Pull vs NAT Push, and deregisters cleanly on SIGTERM
aib monitor --server http://<monitor-ip>:9091 --labels cluster=bj -- \
  python3 -m sglang.launch_server --model-path /models/Qwen3-8B --port 30000 --enable-metrics

# Or pre-configure the monitor URL via env var
export AIB_MONITOR_URL=http://<monitor-ip>:9091
aib monitor -- vllm serve /models/Qwen3-8B --port 8000
```

```bash [3. CLI Ingestion / Manual Hook]
# Upload CLI benchmark or correctness runs directly to the central Studio ledger
aib bench --base-url http://127.0.0.1:30000 --dataset random --report-to http://<monitor-ip>:9091
aib eval-dataset --evals gsm8k --base-url http://127.0.0.1:30000 --report-to http://<monitor-ip>:9091

# Python hook or manual registration
python3 -c 'from ai_infra_bench.monitor import auto_register; auto_register("http://<monitor-ip>:9091", port=30000)'
curl -X POST http://<monitor-ip>:9091/api/register -d '{"url":"http://10.12.8.5:30000","labels":{"cluster":"bj"}}'
```

:::

| Option | Description |
| --- | --- |
| `--server URL -- <cmd>` | Wrap a service command for automatic readiness wait, metadata collection, Pull/Push registration, and shutdown deregistration (or `$AIB_MONITOR_URL`) |
| `--registry-port` / `--port 9091` | HTTP port serving Studio Web UI, `/api/register`, `/api/push`, and comparison APIs |
| `--labels KEY=VALUE ...` | Attach labels (`cluster`, `model`, etc.; also reads `$AIB_MONITOR_LABELS`) mapped to Grafana filters |
| `--dashboard PATH` | Provision a custom Grafana `.json` file or folder; UI edits persist across restarts |
| `--runtime auto\|system\|download` | Use system binaries or download SHA256-verified Prometheus / Grafana |
| `--no-prometheus` / `--no-grafana` | Run Studio Web UI + SQLite + Registry without Prometheus/Grafana binaries / disable Grafana only |

## Inter-GPU Communication Benchmark (`aib comm-bench` / `aib gpu-comm`)

Stdlib-only multi-GPU communication diagnostics over CUDA Driver (`libcuda.so.1`) and native `libnccl.so.2` (zero PyTorch required by default, optional `--backend torch` fallback), covering topology health checks, direct P2P copies, NCCL collectives, and NUMA-aware TP deployment advice:

::: code-group

```bash [1. One-Click Suite (Recommended)]
# Inspects GPU load, PCIe width, /dev/shm, topology, P2P, and compares intra-NUMA vs cross-NUMA vs all-GPU NCCL
aib comm-bench suite
aib comm-bench suite --op all_reduce,all_to_all --sizes 64K,2M,128M --h2d -o comm-report.json
```

```bash [2. Read-Only Topology Check]
# Zero VRAM allocation; safe on busy production hosts
aib comm-bench info
aib comm-bench info --json
```

```bash [3. Direct P2P & H2D/D2H]
# Unidirectional & bidirectional P2P, P2P on/off comparison, plus pinned H2D/D2H PCIe DMA
aib comm-bench p2p --pairs 0:1,0:2,0:4 --p2p compare --h2d

# Full directed N x N bandwidth matrix
aib comm-bench p2p --gpus 0-3 --matrix --sizes 128M

# H2D/D2H on one GPU at each requested size
aib comm-bench p2p --gpus 0 --h2d --sizes 64K,2M --iters 30
```

```bash [4. NCCL Collectives]
# Benchmark TP (all_reduce) and MoE EP (all_to_all) with Min/P50/P95/Avg latency + AlgBW/BusBW
aib comm-bench nccl --gpus 0-3 --op all_reduce,all_to_all --dtype bf16 --sizes 64K,2M,128M

# Pass custom NCCL tuning/debug env vars (defaults to NCCL_CUMEM_HOST_ENABLE=0 for cross-NUMA stability)
aib comm-bench nccl --gpus all --cumem 0 --env NCCL_DEBUG=WARN
```

:::

- Supported collectives: `all_reduce`, `all_gather`, `reduce_scatter`, `all_to_all`, `broadcast`, `reduce`, `send_recv`. Bandwidth uses decimal `GB/s = 10^9 bytes/s` and official `nccl-tests` BusBW factors.
- `--backend auto` discovers native `libnccl.so.2` without importing PyTorch and falls back to `torch.distributed` only when needed.
- `--gpus` uses visible CUDA ordinals. Both endpoints of each `--pairs` entry must be in the selection. Set `CUDA_VISIBLE_DEVICES` and `CUDA_DEVICE_ORDER` before launching the command.
- `--matrix` defaults to unidirectional copies and shows P50 bandwidth at the largest size. Unmeasured directions display `N/A`. `--p2p compare` shows separate grids for each setting. Bidirectional bandwidth counts bytes in both directions over the time taken to complete both copies.
- NCCL JSON records include `requested_size_bytes` and the measured `size_bytes`. Only `all_gather`, `reduce_scatter`, and `all_to_all` require an element count divisible by the GPU count.
- `suite --h2d` also works on a single GPU. If P2P or an NCCL group fails, the suite retains the other results and exits with code 1.

| Subcommand / Option | Description |
| --- | --- |
| `info` | Read-only health check: GPU load/VRAM/PCIe width, `/dev/shm`, topology matrix, NUMA islands, and CUDA P2P access matrix |
| `p2p` | Direct `libcuda` P2P latency & bandwidth; supports `--pairs`, `--mode unidir\|bidir\|both`, `--p2p enable\|disable\|compare`, `--matrix`, and `--h2d` |
| `nccl` | Multi-process NCCL collective benchmark; supports `--gpus 0-3\|all`, comma-separated `--op`, `--dtype fp16\|bf16\|fp32\|int8`, `--cumem 0\|1\|auto`, `--env KEY=VALUE`, `--timeout` |
| `suite` | One-click `info` + representative `p2p` + intra-NUMA vs cross-NUMA vs all-GPU `nccl` comparison with TP placement advice |
| `--sizes` / `--iters` / `--warmup` | Transfer size list (e.g. `64K,2M,128M` or bare MiB ints `2,128`), measured iterations, and warmup rounds |
| `--json` / `-o PATH` | Print or write the full structured JSON diagnostic report |

## Hardware, Weights & Utilities

::: code-group

```bash [GPU & Weights]
# Stdlib-only GPU spec & NVML driver query
aib check-device --json

# Lightweight safetensors / .bin parameter counter
aib check-weight /path/to/model

# List shard numbers or inspect selected safetensors by shard number/range/keyword
aib check-weight /path/to/model -l
aib check-weight /path/to/model -s 1
aib check-weight /path/to/model -s 1-3,16
aib check-weight /path/to/model -s first,last
```

```bash [Tokenizer]
aib token --tokenizer /path/to/tokenizer "Hello world"
echo '[1, 2, 3]' | aib token --tokenizer /path/to/tokenizer --decode -
```

```bash [SGLang Loaded Weights Verification]
# 1. Dump baseline weights (includes target, Engram, and Draft by default)
aib verify-weights http://127.0.0.1:30000 -o baseline.json -k check123

# 2. Compare file vs live server, two files offline, or two live servers
aib verify-weights baseline.json http://127.0.0.1:30000 -k check123 --require-engram --require-draft
aib verify-weights baseline.json candidate.json
aib verify-weights http://10.0.0.1:30000 http://10.0.0.2:30000 -k check123
```

```bash [SGLang Profile & Reply]
aib profile-sgl --base-url http://127.0.0.1:30000 --num-steps 5
aib reply --base-url http://127.0.0.1:30000 --payload-path requests.jsonl -o reply.jsonl
```

:::
