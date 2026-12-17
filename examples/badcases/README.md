# Badcase Regression Examples (A01)

This directory contains synthetic badcase regression examples for verifying tool calls, streaming deltas, exact answers, repetition detection, and P0 release gating.

## Files

- `cases.yaml`: Badcase YAML v1 specification (`tool-01` P0 + `answer-01` P1).
- `tool.json`: Sanitized OpenAI-compatible tool-calling request payload referenced relatively from `cases.yaml`.
- `suite.yaml`: Suite configuration referencing `./cases.yaml` with `required_priorities: [P0]`.

## Copyable Commands (Run from Repository Root)

Run a single badcase (`tool-01`):

```bash
.venv/bin/python -m ai_infra_bench.badcase.cli examples/badcases/cases.yaml \
  --case-id tool-01 \
  --base-url http://127.0.0.1:30000 \
  --result-dir results/badcase-tool01
```

Run all cases with 2 repeats and JSON summary output:

```bash
.venv/bin/python -m ai_infra_bench.badcase.cli examples/badcases/cases.yaml \
  --base-url http://127.0.0.1:30000 \
  --repeat 2 \
  --result-dir results/badcase-demo \
  --format json
```

Once `aib badcase` / `aib run` integration is wired by the Coordinator:

```bash
aib badcase examples/badcases/cases.yaml --case-id tool-01 --base-url http://127.0.0.1:30000
aib run examples/badcases/suite.yaml --base-url http://127.0.0.1:30000 --label candidate
```

Exit codes follow `2 > 1 > 0`:
- `0`: Execution complete and all assertions / required gates passed (or observed-only).
- `1`: Execution complete, but one or more assertions or required (e.g. `P0`) gates failed.
- `2`: Configuration/pre-flight validation failed, request/checker error occurred, or required evidence is missing/unverifiable.

## Output Artifacts

Under `--result-dir`:
- `summary.json`: Aggregate status, tri-state `passed`, `required_passed`, counts, and digests (never contains raw bodies or secrets).
- `details/expected.json`: Pre-flight manifest written **before** any HTTP request (`case_ids`, priorities, `request_digest`, `rule_digest`, `expected_rounds`, `expected_attempts`).
- `details/cases.jsonl`: Per-case, per-round, per-attempt assertion results and digests.

## Custom Python Checker (Local CLI Only)

Custom Python checkers are **disabled by default** (`checker_forbidden` -> `failure_type="checker_error"`). They are only executed in local CLI when `--allow-custom-checker` is explicitly passed. Shared Studio never executes arbitrary uploaded Python code.

### Function Signature

```python
from ai_infra_bench.badcase.assertions import AssertionResult, NormalizedResponse

def check_my_case(
    response: NormalizedResponse,
    context: dict | None = None,
) -> bool | dict | AssertionResult:
    """Return bool, result dict, or AssertionResult."""
    if "42" in response.content:
        return {
            "passed": True,
            "expected_summary": "contains 42",
            "actual_summary": response.content[:80],
        }
    return {
        "passed": False,
        "failure_type": "assertion_failed",
        "expected_summary": "contains 42",
        "actual_summary": response.content[:80],
        "detail": "expected answer 42 not found",
    }
```

Reference it in `cases.yaml`:

```yaml
  - case_id: custom-01
    priority: P0
    custom_checker: my_pkg.checkers:check_my_case
    checker_timeout_s: 5.0
    payload:
      messages: [{role: user, content: "What is 6 * 7?"}]
```

Run with explicit opt-in:

```bash
.venv/bin/python -m ai_infra_bench.badcase.cli path/to/cases.yaml \
  --allow-custom-checker \
  --base-url http://127.0.0.1:30000
```

### Checker Error & Timeout Handling

- Unhandled exceptions inside a custom checker are caught and recorded with `passed=None`, `failure_type="checker_error"` — never misclassified as `assertion_failed` (model wrong answer).
- Execution exceeding `checker_timeout_s` (default `5.0`s) is aborted and recorded with `passed=None`, `failure_type="checker_error"`, `actual_summary="timeout"`.
- Calling a case with `custom_checker` when `allow_custom_checker=False` rejects execution with `failure_type="checker_error"`, `actual_summary="checker_forbidden"`.
