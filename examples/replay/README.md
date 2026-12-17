# Timestamped Trace Replay Example (A05)

This directory contains a synthetic, sanitized JSONL trace (`traffic.jsonl`) for testing timestamped traffic replay.

## Quickstart against the local mock server

Start the mock server in one terminal:

```bash
python examples/mock_server.py --port 30000 --profile baseline
```

Replay the trace at `2x` speed with concurrency capped at `32`:

```bash
python -m ai_infra_bench.replay.cli examples/replay/traffic.jsonl \
  --speed 2 \
  --max-concurrency 32 \
  --base-url http://127.0.0.1:30000 \
  --model demo-model \
  --result-dir /tmp/aib-replay-demo
```

## Key Features Demonstrated

- **Monotonic offset scheduling**: requests are scheduled at `(ts_ms - first_selected_ts_ms) / speed`.
- **Per-session ordering**: turns with the same `session_id` (`sess-alpha`, `sess-beta`) wait for their prior turn to complete before dispatching, while independent requests (`session_id: null`) or other sessions are not head-of-line blocked.
- **Stream mode preservation**: row 2 specifies `"stream": false`, which is preserved by default (`--preserve-stream-mode`). Pass `--force-stream` to override all rows to SSE streaming.
- **Session-preserving sampling**: `--sample-ratio` or `--sample-count` with `--seed` selects whole sessions rather than dropping mid-conversation turns.
- **Credential stripping & field pseudonymization**: trace-level credentials (`api_key`, `Authorization`, `headers`) are never sent on the wire, and `--redact-fields` consistently pseudonymizes specified fields while recording a warning that redaction changes token lengths and prefix cache hit rates.
