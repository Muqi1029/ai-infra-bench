# Validated YAML & JSONL Configuration Schemas

All templates below use verified keys accepted by `ai-infra-bench` pre-flight validators. Never embed real API keys or bearer tokens in config files.

---

## 1. Reproducible Suite (`aib run suite.yaml`)

```yaml
model: your-model
seed: 42
repeat: 2
service_version: v1.0.0
disable_flush_cache: true
num_warmup_requests: 2

performance:
  - name: short_chat
    dataset: random            # random | gsm8k | gpqa | sharegpt
    input_len: 1024
    output_len: 256
    cache_ratio: 0.0
    num_requests: 24
    concurrency: [1, 8]        # or qps: [2, 4]
    goodput: ["ttft:500", "tpot:50"]

correctness:
  - dataset: gsm8k             # gsm8k | aime25 | gpqa | hle | constrained_decoding
    num_shots: 5
    num_questions: 50
    max_concurrency: 8
  - logits:
      name: default_probe
      top_k: 5
      max_tokens: 4
      atol: 0.01
      rtol: 0.0
  - badcases:
      path: ./badcases.yaml
      required_priorities: [P0]
```

---

## 2. Badcase YAML v1 (`aib badcase`, `aib flaky`, `aib minimize`, `aib stress`)

```yaml
version: 1
name: release-badcases
required_priorities: [P0]      # P0 | P1 | P2
required_case_ids: []

cases:
  - case_id: tool-call-01
    priority: P0
    tags: [tool, streaming]
    endpoint: /v1/chat/completions   # or /v1/completions
    stream: true
    attempts: 1
    payload:
      temperature: 0
      max_tokens: 128
      messages:
        - role: user
          content: "Check weather in Shanghai."
      tools:
        - type: function
          function:
            name: get_weather
            parameters:
              type: object
              properties:
                city: { type: string }
              required: [city]
    assert:
      tool_name: get_weather
      tool_arguments:
        city: Shanghai
      finish_reason: tool_calls

  - case_id: exact-math-01
    priority: P1
    tags: [arithmetic]
    payload:
      temperature: 0
      seed: 42
      messages:
        - role: user
          content: "Reply with only the result of 6 * 7."
    assert:
      exact: "42"
      non_empty: true
      no_repetition: true
      no_garbled: true
      no_truncation: true
```

**Supported built-in `assert` keys**:
- Text/format: `exact`, `normalize_whitespace`, `contains`, `not_contains`, `regex`, `not_regex`, `numeric_tolerance` (`{expected, atol, rtol}`), `non_empty`, `allow_empty`
- Generation health: `no_repetition` (bool or `{window_tokens, ngram_size, max_repeats}`), `no_garbled`, `finish_reason`, `no_truncation`
- Structured/tools: `json_schema`, `require_jsonschema`, `tool_name`, `tool_arguments`, `tool_arguments_exact`, `tool_calls` (`[{name, arguments, id, exact_arguments}]`)
- Numerical/tokens: `token_ids`, `golden_logits` (`{reference_tokens, rtol, atol, prob_atol, kl_tol, compare_top_logprobs, strict_rank, mode, endpoint}`)
- Local-only opt-in: `custom_checker` (requires `--allow-custom-checker` locally; strictly forbidden in Studio).
- Multi-turn cases can use `turns: [{user: "...", assert: {...}}]` or `payload_path: ./req.json`.

---

## 3. SLO Binary Search (`aib slo slo.yaml -o slo-result.yaml`)

```yaml
endpoint:
  base_url: http://127.0.0.1:30000
  api_key: EMPTY
  model: null

request:
  payload:
    messages:
      - role: user
        content: "Summarize KV cache management."
    max_tokens: 128

benchmark:
  num_requests: 100
  warmup_requests: 5
  max_concurrency: 32
  request_rate: inf
  seed: 42

search:
  parameter: max_concurrency   # max_concurrency | request_rate
  min: 1
  max: 64

conditions:
  - metric: success_rate
    operator: ">="
    value: 0.99
  - metric: p99_latency_ms
    operator: "<"
    value: 3000
```

---

## 4. Engine Specialty Suite (`aib specialty specialty.yaml`)

```yaml
base_url: http://127.0.0.1:30000
groups:
  - prefix_cache
  - batch_invariance
  - long_context_boundary
  - streaming_thinking_tools
  - cancel_recovery
  - tokenizer
  # Optional: speculative_decoding (requires --spec-disabled-url/--spec-enabled-url or artifacts)

seed: 42
batch_size: 4
top_logprobs: 3
rtol: 0.0
atol: 0.01

boundary:
  thresholds: [128, 256, 4096]
  mode: prompt                 # prompt | total
  output_budget: 16
  template_overhead_tokens: 0
```

---

## 5. Timestamped Replay Trace JSONL (`aib replay`, `aib soak --replay-trace`)

One JSON object per line, ordered or sortable by `ts_ms`:

```json
{"ts_ms": 1000, "session_id": "sess-1", "request_type": "chat", "payload": {"messages": [{"role": "user", "content": "Turn 1"}], "max_tokens": 32, "temperature": 0.0}}
{"ts_ms": 1250, "session_id": "sess-1", "request_type": "chat", "payload": {"messages": [{"role": "user", "content": "Turn 1"}, {"role": "assistant", "content": "Ok"}, {"role": "user", "content": "Turn 2"}], "max_tokens": 32, "temperature": 0.0}}
{"ts_ms": 1400, "session_id": null, "request_type": "completions", "payload": {"prompt": "Hello:", "max_tokens": 16, "stream": false}}
```

---

## 6. Version Bisect Manifest (`aib bisect versions.yaml`)

```yaml
verify_mode: auto              # monotonic | prefix | auto
rules:
  max_throughput_drop_pct: 5.0
  max_ttft_increase_pct: 15.0

versions:
  - id: v1.0.0                 # index 0 = known-good
    label: v1.0.0
    result_path: ./results/v1.0.0.jsonl
    metadata: { commit: "1000001" }
  - id: v1.1.0
    result_path: ./results/v1.1.0.jsonl
  - id: v1.2.0                 # last = known-bad
    result_path: ./results/v1.2.0.jsonl
```

Each version entry can alternatively define `base_url` or `service_cmd` + `prepare_cmd` paired with `--suite suite.yaml`.

---

## 7. Constrained Config Search (`aib tune search.yaml --dry-run`)

```yaml
model: your-model
seed: 42
repeats: 1
mode: same_load                # same_load | capacity
verify_config: true

parameter_grid:
  tp_size: [1, 2]
  chunked_prefill_size: [2048, 4096]
  max_running_requests: [64, 128]

invalid_combinations:
  - tp_size: 1
    max_running_requests: 128

launcher:
  host: "127.0.0.1"
  startup_timeout_s: 60
  health_paths: ["/health", "/v1/models", "/get_server_info"]
  cmd:
    - python
    - -m
    - sglang.launch_server
    - --host
    - "{host}"
    - --port
    - "{port}"
    - --tp-size
    - "{tp_size}"
    - --chunked-prefill-size
    - "{chunked_prefill_size}"
    - --max-running-requests
    - "{max_running_requests}"

performance:
  name: short_load
  dataset: random
  input_len: 512
  output_len: 64
  num_requests: 20
  num_warmup_requests: 2
  disable_flush_cache: true
  concurrency: [4]
  goodput: { ttft: 200, tpot: 50 }

correctness:
  - badcases:
      path: ./badcases.yaml
      required_priorities: [P0]

constraints:
  max_p99_ttft_ms: 250
  max_failure_rate: 0.01
  required_priorities: [P0]

budget:
  max_candidates: 8
  max_requests: 500
  max_seconds: 1800
```

Alternatively, replace `parameter_grid` + `launcher` with explicit deployed `endpoints` (each with `candidate_id`, `base_url`, `params`).
