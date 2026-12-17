# Engine Specialty Test Suite Examples (A02)

This directory contains sample configurations for running the built-in engine specialty test suite (`ai_infra_bench.specialty.cli`).

## Scenario Groups & A04 Compatibility

| Group | A04 Concurrent Stress Safe? | Required Backend Capabilities |
|---|---|---|
| `prefix_cache` | No (`ISOLATED_ONLY_GROUPS`) | `/v1/chat/completions` (or `/v1/completions`) with `logprobs`; optional `/flush_cache` or `/reset_prefix_cache`, `usage.prompt_tokens_details.cached_tokens`, `/metrics` |
| `batch_invariance` | No (`ISOLATED_ONLY_GROUPS`) | `/v1/chat/completions` (or `/v1/completions`) with `logprobs`; optional server `batch_size` / Prometheus `running_reqs` |
| `long_context_boundary` | Yes (`A04_COMPATIBLE_GROUPS`) | Completion endpoint; optional `/tokenize`, `/v1/models` (`max_model_len`), `usage.prompt_tokens` |
| `speculative_decoding` | No (`ISOLATED_ONLY_GROUPS`) | Two explicitly labeled endpoints (`--spec-disabled-url` & `--spec-enabled-url`) or offline artifacts |
| `streaming_thinking_tools` | Yes (`A04_COMPATIBLE_GROUPS`) | Chat completions with SSE streaming, tool calling, `response_format` JSON schema, and thinking toggle |
| `cancel_recovery` | No (`ISOLATED_ONLY_GROUPS`) | SSE streaming + follow-up health/inference + Prometheus `/metrics` (`running_reqs`, KV cache gauge) |
| `tokenizer` | Yes (`A04_COMPATIBLE_GROUPS`) | `/tokenize` and `/detokenize` endpoints |

`prefix_cache_batch_invariance` is supported as a convenience alias expanding to both `prefix_cache` and `batch_invariance`.

## Copyable Commands (Run from Repository Root)

List groups and A04 compatibility:

```bash
.venv/bin/python -m ai_infra_bench.specialty.cli --list-groups
```

Run A04-compatible stateless probes from YAML:

```bash
.venv/bin/python -m ai_infra_bench.specialty.cli examples/specialty/a04_probes.yaml \
  --base-url http://127.0.0.1:30000 \
  --result-dir results/specialty-a04
```

Run `prefix_cache` and `batch_invariance` individually or combined:

```bash
.venv/bin/python -m ai_infra_bench.specialty.cli \
  --groups prefix_cache_batch_invariance \
  --base-url http://127.0.0.1:30000 \
  --result-dir results/specialty-pc-batch
```

Run `speculative_decoding` comparing two explicitly labeled endpoints:

```bash
.venv/bin/python -m ai_infra_bench.specialty.cli \
  --groups speculative_decoding \
  --spec-disabled-url http://127.0.0.1:30000 \
  --spec-enabled-url http://127.0.0.1:30001 \
  --spec-mode deterministic \
  --result-dir results/specialty-spec
```

Export A04-compatible specialty cases to an A01 badcase YAML file:

```bash
.venv/bin/python -m ai_infra_bench.specialty.cli \
  --groups long_context_boundary streaming_thinking_tools \
  --export-badcases results/exported_specialty_badcases.yaml \
  --offline-export
```

## Exit Codes (`2 > 1 > 0`)

- `0`: All executed checks passed (or observed-only when non-required telemetry is absent; `passed=null` in that case).
- `1`: One or more correctness/invariance/recovery assertions failed.
- `2`: Configuration error, HTTP/transport error, missing required endpoint capability (e.g. missing `/tokenize`, missing `/metrics` in `cancel_recovery`, missing logprobs, or missing dual speculative endpoints), or unverifiable check.
