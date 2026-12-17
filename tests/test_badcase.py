"""Comprehensive unit and integration tests for Task A01 (custom badcases & assertions)."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import pytest

from ai_infra_bench.badcase import (
    AssertionResult,
    BadcaseConfigError,
    NormalizedResponse,
    build_expected_manifest,
    compare_badcase_runs,
    evaluate_assertions,
    execute_badcases,
    load_badcase_file,
    merge_streaming_tool_calls,
    normalize_chat_or_completion_response,
    redact_case_for_export,
    validate_badcase_spec,
)
from ai_infra_bench.badcase.assertions import _validate_json_schema_py
from ai_infra_bench.badcase.cli import main as badcase_cli_main


class _RecordingMockServer:
    """Lightweight local HTTP server recording received requests for deterministic tests."""

    def __init__(
        self, handler_fn: Callable[[str, dict[str, Any]], tuple[int, Any]]
    ) -> None:
        self.handler_fn = handler_fn
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "_RecordingMockServer":
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length).decode("utf-8") if length else "{}"
                body = json.loads(raw) if raw else {}
                with parent._lock:
                    parent.requests.append((self.path, body))
                status_code, resp = parent.handler_fn(self.path, body)
                if isinstance(resp, list):
                    self.send_response(status_code)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for line in resp:
                        self.wfile.write((line + "\n").encode("utf-8"))
                    self.wfile.flush()
                else:
                    payload = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                    self.send_response(status_code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address
        return f"http://{host}:{port}"


def _chat_resp(
    content: str = "",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str = "stop",
    token_ids: list[int] | None = None,
    logprobs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    choice: dict[str, Any] = {
        "index": 0,
        "message": msg,
        "finish_reason": finish_reason,
    }
    if logprobs is not None:
        choice["logprobs"] = logprobs
    if token_ids is not None:
        choice["token_ids"] = token_ids
    return {"id": "chatcmpl-test", "choices": [choice]}


# ---------------------------------------------------------------------------
# 1. Pre-flight validation & CWD independence
# ---------------------------------------------------------------------------


def test_preflight_errors_before_http(tmp_path: Path) -> None:
    payload_file = tmp_path / "req.json"
    payload_file.write_text(
        '{"messages": [{"role": "user", "content": "hi"}]}', encoding="utf-8"
    )

    # Duplicate case_id
    with pytest.raises(BadcaseConfigError, match="Duplicate case_id"):
        validate_badcase_spec(
            {
                "version": 1,
                "cases": [
                    {
                        "case_id": "c1",
                        "payload": {"messages": [{"role": "user", "content": "a"}]},
                    },
                    {
                        "case_id": "c1",
                        "payload": {"messages": [{"role": "user", "content": "b"}]},
                    },
                ],
            }
        )

    # Unknown field rejected
    with pytest.raises(BadcaseConfigError, match="unknown field"):
        validate_badcase_spec(
            {
                "version": 1,
                "cases": [
                    {
                        "case_id": "c1",
                        "unknown_extra": 123,
                        "payload": {"messages": [{"role": "user", "content": "a"}]},
                    }
                ],
            }
        )

    # Missing payload_path rejected
    with pytest.raises(BadcaseConfigError, match="payload file not found"):
        validate_badcase_spec(
            {
                "version": 1,
                "cases": [{"case_id": "c1", "payload_path": "./does_not_exist.json"}],
            },
            base_dir=tmp_path,
        )

    # Mutual exclusivity: 0 or >1 of payload/payload_path/turns
    with pytest.raises(BadcaseConfigError, match="exactly one"):
        validate_badcase_spec({"version": 1, "cases": [{"case_id": "c1"}]})
    with pytest.raises(BadcaseConfigError, match="exactly one"):
        validate_badcase_spec(
            {
                "version": 1,
                "cases": [
                    {
                        "case_id": "c1",
                        "payload": {"messages": [{"role": "user", "content": "a"}]},
                        "payload_path": str(payload_file),
                    }
                ],
            }
        )

    # Empty selection after filter rejected
    with pytest.raises(BadcaseConfigError, match="No badcases matched"):
        validate_badcase_spec(
            {
                "version": 1,
                "cases": [
                    {
                        "case_id": "c1",
                        "tags": ["math"],
                        "payload": {"messages": [{"role": "user", "content": "a"}]},
                    }
                ],
            },
            tags=["nonexistent-tag"],
        )

    # Contradictory assertions rejected
    with pytest.raises(BadcaseConfigError, match="contradictory"):
        validate_badcase_spec(
            {
                "version": 1,
                "cases": [
                    {
                        "case_id": "c1",
                        "payload": {"messages": [{"role": "user", "content": "a"}]},
                        "assert": {"contains": ["hello"], "not_contains": ["hello"]},
                    }
                ],
            }
        )
    with pytest.raises(BadcaseConfigError, match="contradictory"):
        validate_badcase_spec(
            {
                "version": 1,
                "cases": [
                    {
                        "case_id": "c1",
                        "payload": {"messages": [{"role": "user", "content": "a"}]},
                        "assert": {"exact": "abc", "regex": r"^\d+$"},
                    }
                ],
            }
        )
    with pytest.raises(BadcaseConfigError, match="contradictory"):
        validate_badcase_spec(
            {
                "version": 1,
                "cases": [
                    {
                        "case_id": "c1",
                        "payload": {"messages": [{"role": "user", "content": "a"}]},
                        "assert": {"exact": "", "allow_empty": False},
                    }
                ],
            }
        )
    with pytest.raises(BadcaseConfigError, match="window_tokens"):
        validate_badcase_spec(
            {
                "version": 1,
                "cases": [
                    {
                        "case_id": "c1",
                        "payload": {"messages": [{"role": "user", "content": "a"}]},
                        "assert": {"no_repetition": {"window_tokens": -5}},
                    }
                ],
            }
        )
    with pytest.raises(BadcaseConfigError, match="invalid regex"):
        validate_badcase_spec(
            {
                "version": 1,
                "cases": [
                    {
                        "case_id": "c1",
                        "payload": {"messages": [{"role": "user", "content": "a"}]},
                        "assert": {"regex": "[unclosed"},
                    }
                ],
            }
        )

    # CLI pre-flight failure must NOT send any HTTP request
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        "version: 1\ncases:\n"
        "  - case_id: dup\n    payload: {messages: [{role: user, content: hi}]}\n"
        "  - case_id: dup\n    payload: {messages: [{role: user, content: hi}]}\n",
        encoding="utf-8",
    )
    with _RecordingMockServer(lambda p, b: (200, _chat_resp("ok"))) as srv:
        rc = badcase_cli_main(
            [
                str(bad_yaml),
                "--base-url",
                srv.base_url,
                "--result-dir",
                str(tmp_path / "out"),
            ]
        )
        assert rc == 2
        assert len(srv.requests) == 0


def test_cwd_independence_relative_payload_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cases_abs = repo_root / "examples" / "badcases" / "cases.yaml"

    monkeypatch.chdir(repo_root)
    suite_from_root = load_badcase_file("examples/badcases/cases.yaml")

    monkeypatch.chdir(tmp_path)
    suite_from_tmp = load_badcase_file(cases_abs)

    assert [c.case_id for c in suite_from_root.cases] == [
        c.case_id for c in suite_from_tmp.cases
    ]
    assert [c.request_digest for c in suite_from_root.cases] == [
        c.request_digest for c in suite_from_tmp.cases
    ]
    assert [c.rule_digest for c in suite_from_root.cases] == [
        c.rule_digest for c in suite_from_tmp.cases
    ]
    assert build_expected_manifest(suite_from_root) == build_expected_manifest(
        suite_from_tmp
    )


# ---------------------------------------------------------------------------
# 2. Normalization, streaming parallel tool_calls, and built-in assertions
# ---------------------------------------------------------------------------


def test_tool_call_valid_and_wrong_args_and_key_order() -> None:
    valid_resp = normalize_chat_or_completion_response(
        _chat_resp(
            "",
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '  { "unit" : "celsius" ,  "city" : "上海" } ',
                    },
                }
            ],
            finish_reason="tool_calls",
        )
    )
    ok_res = evaluate_assertions(
        valid_resp,
        {
            "tool_name": "get_weather",
            "tool_arguments": {"city": "上海", "unit": "celsius"},
            "finish_reason": "tool_calls",
        },
    )
    assert all(r.passed is True and r.failure_type == "ok" for r in ok_res)

    wrong_args_resp = normalize_chat_or_completion_response(
        _chat_resp(
            "",
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "北京"}',
                    },
                }
            ],
            finish_reason="tool_calls",
        )
    )
    bad_res = evaluate_assertions(
        wrong_args_resp,
        {"tool_name": "get_weather", "tool_arguments": {"city": "上海"}},
    )
    by_rule = {r.rule: r for r in bad_res}
    assert by_rule["tool_name"].passed is True
    assert by_rule["tool_arguments"].passed is False
    assert by_rule["tool_arguments"].failure_type == "assertion_failed"


def test_out_of_order_parallel_streaming_tool_calls() -> None:
    # Interleaved & out-of-order index=1 arriving before index=0
    chunks = [
        {
            "id": "chatcmpl-stream",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 1,
                                "id": "call_b",
                                "type": "function",
                                "function": {"name": "get_time", "arguments": '{"tz":'},
                            }
                        ],
                    },
                }
            ],
        },
        {
            "id": "chatcmpl-stream",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_a",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city":',
                                },
                            }
                        ]
                    },
                }
            ],
        },
        {
            "id": "chatcmpl-stream",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 1,
                                "function": {"arguments": ' "Asia/Shanghai"}'},
                            },
                            {"index": 0, "function": {"arguments": ' "上海"}'}},
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        },
    ]

    merged = merge_streaming_tool_calls(chunks)
    assert len(merged) == 2
    assert merged[0]["id"] == "call_a"
    assert merged[0]["function"]["name"] == "get_weather"
    assert json.loads(merged[0]["function"]["arguments"]) == {"city": "上海"}
    assert merged[1]["id"] == "call_b"
    assert merged[1]["function"]["name"] == "get_time"
    assert json.loads(merged[1]["function"]["arguments"]) == {"tz": "Asia/Shanghai"}

    norm = normalize_chat_or_completion_response(chunks)
    assert norm.finish_reason == "tool_calls"
    res = evaluate_assertions(
        norm,
        {
            "tool_calls": [
                {"id": "call_a", "name": "get_weather", "arguments": {"city": "上海"}},
                {
                    "id": "call_b",
                    "name": "get_time",
                    "arguments": {"tz": "Asia/Shanghai"},
                },
            ]
        },
    )
    assert all(r.passed is True for r in res)


def test_empty_repetition_garbled_and_truncation_assertions() -> None:
    empty_resp = normalize_chat_or_completion_response(_chat_resp("   "))
    r_empty = evaluate_assertions(empty_resp, {"non_empty": True})
    assert r_empty[0].passed is False
    assert r_empty[0].failure_type == "assertion_failed"
    assert r_empty[0].detail == "empty_output"

    rep_text = ("the quick brown fox " * 6).strip()
    rep_resp = normalize_chat_or_completion_response(_chat_resp(rep_text))
    r_rep = evaluate_assertions(
        rep_resp,
        {"no_repetition": {"window_tokens": 32, "ngram_size": 4, "max_repeats": 3}},
    )
    assert r_rep[0].passed is False
    assert r_rep[0].expected_summary["window_tokens"] == 32
    assert r_rep[0].actual_summary["max_ngram_count"] > 3

    garbled_resp = normalize_chat_or_completion_response(
        _chat_resp("hello \ufffd world")
    )
    r_garb = evaluate_assertions(garbled_resp, {"no_garbled": True})
    assert r_garb[0].passed is False

    trunc_resp = normalize_chat_or_completion_response(
        _chat_resp("partial", finish_reason="length")
    )
    r_trunc = evaluate_assertions(trunc_resp, {"no_truncation": True})
    assert r_trunc[0].passed is False


def test_json_schema_malformed_and_pure_python_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    schema = {
        "type": "object",
        "required": ["status", "count"],
        "properties": {
            "status": {"type": "string", "enum": ["ok", "fail"]},
            "count": {"type": "integer", "minimum": 1, "maximum": 10},
            "tags": {"type": "array", "items": {"type": "string", "minLength": 2}},
        },
        "additionalProperties": False,
    }

    # Direct pure-Python fallback unit check
    assert (
        _validate_json_schema_py({"status": "ok", "count": 3, "tags": ["ab"]}, schema)
        is None
    )
    assert _validate_json_schema_py({"status": "ok", "count": True}, schema) is not None
    assert (
        _validate_json_schema_py({"status": "ok", "count": 3, "extra": 1}, schema)
        is not None
    )

    # Force fallback inside evaluate_assertions even if jsonschema is installed
    monkeypatch.setitem(sys.modules, "jsonschema", None)

    malformed = normalize_chat_or_completion_response(_chat_resp("{not valid json"))
    res_bad_json = evaluate_assertions(malformed, {"json_schema": schema})
    assert res_bad_json[0].passed is False
    assert "invalid JSON" in res_bad_json[0].detail

    wrong_field = normalize_chat_or_completion_response(
        _chat_resp('{"status": "ok", "count": 99}')
    )
    res_wrong = evaluate_assertions(wrong_field, {"json_schema": schema})
    assert res_wrong[0].passed is False

    valid = normalize_chat_or_completion_response(
        _chat_resp('{"status": "ok", "count": 5, "tags": ["p0"]}')
    )
    res_ok = evaluate_assertions(valid, {"json_schema": schema})
    assert res_ok[0].passed is True


def test_numeric_tolerance_boundaries_and_whitespace() -> None:
    rule = {"numeric_tolerance": {"expected": 1.0, "atol": 0.1, "rtol": 0.0}}
    in_bound = normalize_chat_or_completion_response(_chat_resp("Answer: 1.1"))
    out_bound = normalize_chat_or_completion_response(_chat_resp("Answer: 1.1001"))

    assert evaluate_assertions(in_bound, rule)[0].passed is True
    assert evaluate_assertions(out_bound, rule)[0].passed is False

    ws_resp = normalize_chat_or_completion_response(_chat_resp("  42\n"))
    assert evaluate_assertions(ws_resp, {"exact": "42"})[0].passed is False
    assert (
        evaluate_assertions(ws_resp, {"exact": "42", "normalize_whitespace": True})[
            0
        ].passed
        is True
    )


def test_unverifiable_missing_token_ids_and_golden_logits() -> None:
    no_extras = normalize_chat_or_completion_response(_chat_resp("hello"))
    res_tids = evaluate_assertions(no_extras, {"token_ids": [1, 2, 3]})
    assert res_tids[0].passed is None
    assert res_tids[0].failure_type == "unverifiable"

    golden_cfg = {
        "reference_tokens": [
            {
                "token": "42",
                "logprob": -0.1,
                "top_logprobs": [{"token": "42", "logprob": -0.1}],
            }
        ],
        "atol": 0.01,
        "rtol": 0.0,
    }
    res_gl = evaluate_assertions(no_extras, {"golden_logits": golden_cfg})
    assert res_gl[0].passed is None
    assert res_gl[0].failure_type == "unverifiable"

    with_extras = normalize_chat_or_completion_response(
        _chat_resp(
            "42",
            token_ids=[42],
            logprobs={
                "content": [
                    {
                        "token": "42",
                        "logprob": -0.105,
                        "top_logprobs": [{"token": "42", "logprob": -0.105}],
                    }
                ]
            },
        )
    )
    ok_res = evaluate_assertions(
        with_extras, {"token_ids": [42], "golden_logits": golden_cfg}
    )
    assert all(r.passed is True for r in ok_res)


# ---------------------------------------------------------------------------
# 3. Custom Python checker: pass / fail / exception / timeout / forbidden
# ---------------------------------------------------------------------------


def _sample_pass(resp: NormalizedResponse) -> bool:
    return "42" in resp.content


def _sample_fail(resp: NormalizedResponse) -> dict[str, Any]:
    return {"passed": False, "detail": "missing magic"}


def _sample_crash(resp: NormalizedResponse) -> bool:
    raise RuntimeError("boom inside checker")


def _sample_slow(resp: NormalizedResponse) -> bool:
    time.sleep(0.5)
    return True


def test_custom_checker_modes() -> None:
    resp = normalize_chat_or_completion_response(_chat_resp("42"))
    mod = __name__

    # Forbidden when allow_custom_checker=False
    r_forbid = evaluate_assertions(
        resp, {}, allow_custom_checker=False, custom_checker=f"{mod}:_sample_pass"
    )
    assert r_forbid[0].passed is None
    assert r_forbid[0].failure_type == "checker_error"
    assert r_forbid[0].actual_summary == "checker_forbidden"

    # Pass
    r_pass = evaluate_assertions(
        resp, {}, allow_custom_checker=True, custom_checker=f"{mod}:_sample_pass"
    )
    assert r_pass[0].passed is True
    assert r_pass[0].failure_type == "ok"

    # Fail (model wrong, NOT checker_error)
    r_fail = evaluate_assertions(
        resp, {}, allow_custom_checker=True, custom_checker=f"{mod}:_sample_fail"
    )
    assert r_fail[0].passed is False
    assert r_fail[0].failure_type == "assertion_failed"

    # Exception -> checker_error
    r_err = evaluate_assertions(
        resp, {}, allow_custom_checker=True, custom_checker=f"{mod}:_sample_crash"
    )
    assert r_err[0].passed is None
    assert r_err[0].failure_type == "checker_error"
    assert "RuntimeError" in r_err[0].detail

    # Timeout -> checker_error
    r_to = evaluate_assertions(
        resp,
        {},
        allow_custom_checker=True,
        custom_checker=f"{mod}:_sample_slow",
        checker_timeout_s=0.05,
    )
    assert r_to[0].passed is None
    assert r_to[0].failure_type == "checker_error"
    assert r_to[0].actual_summary == "timeout"


# ---------------------------------------------------------------------------
# 4. Multi-turn execution, early abort, HTTP error separation, and CLI
# ---------------------------------------------------------------------------


def test_multiturn_message_preservation_and_early_abort(tmp_path: Path) -> None:
    suite_pass = validate_badcase_spec(
        {
            "version": 1,
            "cases": [
                {
                    "case_id": "mt-pass",
                    "priority": "P0",
                    "turns": [
                        {
                            "payload": {
                                "messages": [
                                    {"role": "user", "content": "check weather"}
                                ]
                            },
                            "assert": {"tool_name": "get_weather"},
                        },
                        {
                            "payload": {
                                "messages": [
                                    {
                                        "role": "tool",
                                        "tool_call_id": "call_weather_1",
                                        "content": "25C",
                                    }
                                ]
                            },
                            "assert": {"contains": "25C"},
                        },
                    ],
                },
                {
                    "case_id": "mt-abort",
                    "priority": "P1",
                    "turns": [
                        {"user": "step 1", "assert": {"exact": "expected-step-1"}},
                        {"user": "step 2", "assert": {"exact": "step 2 ok"}},
                        {"user": "step 3", "assert": {"exact": "step 3 ok"}},
                    ],
                },
            ],
        }
    )

    def handler(path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs = body.get("messages") or []
        last = msgs[-1]
        if last.get("content") == "check weather":
            return 200, _chat_resp(
                "",
                tool_calls=[
                    {
                        "id": "call_weather_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city":"上海"}',
                        },
                    }
                ],
                finish_reason="tool_calls",
            )
        if last.get("role") == "tool":
            # Verify assistant message with tool_calls AND tool_call_id were preserved
            assert msgs[-2]["role"] == "assistant"
            assert msgs[-2]["tool_calls"][0]["id"] == "call_weather_1"
            assert last["tool_call_id"] == "call_weather_1"
            return 200, _chat_resp("上海今天25C")
        if last.get("content") == "step 1":
            return 200, _chat_resp("wrong-step-1")
        return 200, _chat_resp("should-not-be-called")

    with _RecordingMockServer(handler) as srv:
        summary = asyncio.run(
            execute_badcases(
                suite_pass,
                base_url=srv.base_url,
                details_dir=tmp_path / "details",
                run_id="run-mt",
            )
        )
        # Only 3 HTTP requests total: 2 for mt-pass + 1 for mt-abort turn 0 (turns 1 & 2 skipped)
        assert len(srv.requests) == 3

    expected_manifest = json.loads((tmp_path / "details" / "expected.json").read_text())
    assert expected_manifest["case_ids"] == ["mt-pass", "mt-abort"]
    assert summary["counts"]["skipped_turns"] == 2
    assert summary["required_passed"] is True
    assert summary["passed"] is False  # mt-abort failed

    rows = [
        json.loads(line)
        for line in (tmp_path / "details" / "cases.jsonl").read_text().splitlines()
    ]
    abort_row = next(r for r in rows if r["case_id"] == "mt-abort")
    assert abort_row["turns"][0]["failure_type"] == "assertion_failed"
    assert abort_row["turns"][1]["status"] == "skipped"
    assert abort_row["turns"][1]["skip_reason"] == "prior_turn_failed"
    assert abort_row["turns"][2]["status"] == "skipped"
    assert abort_row["turns"][2]["skip_reason"] == "prior_turn_failed"


def test_http_error_never_counted_as_wrong_answer_and_examples_run(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    examples_yaml = repo_root / "examples" / "badcases" / "cases.yaml"

    # 1. Server returns 503 -> exit code 2, request_errors counted, failed_attempts == 0
    with _RecordingMockServer(
        lambda p, b: (503, {"error": {"message": "backend down"}})
    ) as srv:
        rc = badcase_cli_main(
            [
                str(examples_yaml),
                "--base-url",
                srv.base_url,
                "--api-key",
                "sk-secret-value-12345",
                "--result-dir",
                str(tmp_path / "err503"),
            ]
        )
        assert rc == 2
    err_summary = json.loads((tmp_path / "err503" / "summary.json").read_text())
    assert err_summary["status"] == "error"
    assert err_summary["passed"] is None
    assert err_summary["counts"]["request_errors"] == 2
    assert err_summary["counts"]["failed_attempts"] == 0
    assert (
        "sk-secret-value-12345"
        not in (tmp_path / "err503" / "summary.json").read_text()
    )

    # 2. Healthy streaming + non-streaming mock for examples/badcases/cases.yaml -> exit 0
    def healthy_handler(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        if body.get("stream"):
            c1 = {
                "id": "s1",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_w",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": '{"city":',
                                    },
                                }
                            ],
                        },
                    }
                ],
            }
            c2 = {
                "id": "s1",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "function": {"arguments": '"上海"}'}}
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            }
            return 200, [
                f"data: {json.dumps(c1, ensure_ascii=False)}",
                f"data: {json.dumps(c2, ensure_ascii=False)}",
                "data: [DONE]",
            ]
        return 200, _chat_resp("42")

    with _RecordingMockServer(healthy_handler) as srv:
        rc = badcase_cli_main(
            [
                str(examples_yaml),
                "--base-url",
                srv.base_url,
                "--result-dir",
                str(tmp_path / "ok_run"),
            ]
        )
        assert rc == 0
    ok_summary = json.loads((tmp_path / "ok_run" / "summary.json").read_text())
    assert ok_summary["status"] == "ok"
    assert ok_summary["passed"] is True
    assert ok_summary["required_passed"] is True


# ---------------------------------------------------------------------------
# 5. Offline comparison gate (exit codes 0 / 1 / 2) & redaction
# ---------------------------------------------------------------------------


def _make_run_dir(
    root: Path,
    *,
    manifest: dict[str, Any],
    rows: list[dict[str, Any]],
) -> Path:
    details = root / "details"
    details.mkdir(parents=True, exist_ok=True)
    (details / "expected.json").write_text(json.dumps(manifest), encoding="utf-8")
    (details / "cases.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    return root


def test_compare_badcase_runs_gates_and_completeness(tmp_path: Path) -> None:
    manifest = {
        "schema_version": 1,
        "required_priorities": ["P0"],
        "required_case_ids": ["p0-case"],
        "case_ids": ["p0-case", "p1-case"],
        "expected_rounds": 1,
        "expected_attempts": {"p0-case": 1, "p1-case": 1},
        "cases": [
            {"case_id": "p0-case", "priority": "P0", "required": True, "attempts": 1},
            {"case_id": "p1-case", "priority": "P1", "required": False, "attempts": 1},
        ],
    }

    def row(cid: str, prio: str, passed: bool) -> dict[str, Any]:
        return {
            "case_id": cid,
            "priority": prio,
            "required": prio == "P0",
            "round": 1,
            "attempt": 1,
            "request_digest": f"sha256:req-{cid}",
            "rule_digest": f"sha256:rule-{cid}",
            "status": "ok",
            "passed": passed,
            "failure_type": "ok" if passed else "assertion_failed",
        }

    # Gate 1: Both 50% accuracy, candidate broke P0 and fixed P1 -> exit 1
    b1 = _make_run_dir(
        tmp_path / "b1",
        manifest=manifest,
        rows=[row("p0-case", "P0", True), row("p1-case", "P1", False)],
    )
    c1 = _make_run_dir(
        tmp_path / "c1",
        manifest=manifest,
        rows=[row("p0-case", "P0", False), row("p1-case", "P1", True)],
    )
    cmp_fail = compare_badcase_runs(None, None, base_dir=b1, cand_dir=c1)
    assert cmp_fail["exit_code"] == 1
    assert cmp_fail["verdict"] == "fail"
    assert cmp_fail["passed"] is False
    assert cmp_fail["baseline_accuracy"] == 0.5
    assert cmp_fail["candidate_accuracy"] == 0.5
    assert cmp_fail["required_failures"] == ["p0-case"]

    # Gate 2: Both missing required P0 case_id from cases.jsonl -> exit 2 (NEVER drops and passes!)
    b2 = _make_run_dir(
        tmp_path / "b2", manifest=manifest, rows=[row("p1-case", "P1", True)]
    )
    c2 = _make_run_dir(
        tmp_path / "c2", manifest=manifest, rows=[row("p1-case", "P1", True)]
    )
    cmp_inc = compare_badcase_runs(None, None, base_dir=b2, cand_dir=c2)
    assert cmp_inc["exit_code"] == 2
    assert cmp_inc["verdict"] == "incomplete"
    assert cmp_inc["status"] == "incomplete"
    assert cmp_inc["passed"] is None
    assert any(
        m["case_id"] == "p0-case" and m["missing_in"] == "both"
        for m in cmp_inc["missing_cases"]
    )

    # Gate 0: All pass -> exit 0
    b3 = _make_run_dir(
        tmp_path / "b3",
        manifest=manifest,
        rows=[row("p0-case", "P0", True), row("p1-case", "P1", True)],
    )
    c3 = _make_run_dir(
        tmp_path / "c3",
        manifest=manifest,
        rows=[row("p0-case", "P0", True), row("p1-case", "P1", True)],
    )
    cmp_ok = compare_badcase_runs(None, None, base_dir=b3, cand_dir=c3)
    assert cmp_ok["exit_code"] == 0
    assert cmp_ok["verdict"] == "pass"
    assert cmp_ok["passed"] is True


def test_redact_case_for_export_strips_secrets() -> None:
    raw = {
        "case_id": "sec-01",
        "api_key": "sk-secret-top",
        "payload": {
            "headers": {"Authorization": "Bearer sk-1234567890", "X-Trace": "ok"},
            "messages": [{"role": "user", "content": "hi"}],
        },
        "assert": {"exact": "hi", "token_ids": [1, 2]},
    }
    redacted = redact_case_for_export(raw)
    serialized = json.dumps(redacted)
    assert "sk-secret-top" not in serialized
    assert "sk-1234567890" not in serialized
    assert redacted["payload"]["headers"] == {"X-Trace": "ok"}
    assert redacted["assert"]["token_ids"] == [1, 2]


def test_compare_both_fail_p0_both_wrong_p1_duplicates_and_missing_files(
    tmp_path: Path,
) -> None:
    manifest = {
        "schema_version": 1,
        "required_priorities": ["P0"],
        "required_case_ids": ["p0-case"],
        "case_ids": ["p0-case", "p1-case"],
        "expected_rounds": 1,
        "expected_attempts": {"p0-case": 1, "p1-case": 1},
        "cases": [
            {"case_id": "p0-case", "priority": "P0", "required": True, "attempts": 1},
            {"case_id": "p1-case", "priority": "P1", "required": False, "attempts": 1},
        ],
    }

    def row(
        cid: str, prio: str, passed: bool, req_d: str = "sha256:r"
    ) -> dict[str, Any]:
        return {
            "case_id": cid,
            "priority": prio,
            "required": prio == "P0",
            "round": 1,
            "attempt": 1,
            "request_digest": f"{req_d}-{cid}",
            "rule_digest": f"sha256:rule-{cid}",
            "status": "ok",
            "passed": passed,
            "failure_type": "ok" if passed else "assertion_failed",
        }

    # Both fail P0 -> candidate still fails P0 gate (exit 1)
    b_both_p0 = _make_run_dir(
        tmp_path / "b_p0f",
        manifest=manifest,
        rows=[row("p0-case", "P0", False), row("p1-case", "P1", True)],
    )
    c_both_p0 = _make_run_dir(
        tmp_path / "c_p0f",
        manifest=manifest,
        rows=[row("p0-case", "P0", False), row("p1-case", "P1", True)],
    )
    res_p0f = compare_badcase_runs(None, None, base_dir=b_both_p0, cand_dir=c_both_p0)
    assert res_p0f["exit_code"] == 1
    assert res_p0f["verdict"] == "fail"

    # P0 passes, P1 both_wrong -> no regression, exit 0
    b_bw = _make_run_dir(
        tmp_path / "b_bw",
        manifest=manifest,
        rows=[row("p0-case", "P0", True), row("p1-case", "P1", False)],
    )
    c_bw = _make_run_dir(
        tmp_path / "c_bw",
        manifest=manifest,
        rows=[row("p0-case", "P0", True), row("p1-case", "P1", False)],
    )
    res_bw = compare_badcase_runs(None, None, base_dir=b_bw, cand_dir=c_bw)
    assert res_bw["exit_code"] == 0
    assert res_bw["verdict"] == "pass"
    p1_entry = next(c for c in res_bw["cases"] if c["case_id"] == "p1-case")
    assert p1_entry["change"] == "both_wrong"

    # Duplicate non-attempt rows -> incomplete (exit 2)
    c_dup = _make_run_dir(
        tmp_path / "c_dup",
        manifest=manifest,
        rows=[
            row("p0-case", "P0", True),
            row("p0-case", "P0", True),
            row("p1-case", "P1", True),
        ],
    )
    res_dup = compare_badcase_runs(None, None, base_dir=b_bw, cand_dir=c_dup)
    assert res_dup["exit_code"] == 2
    assert res_dup["verdict"] == "incomplete"
    assert len(res_dup["duplicate_records"]) == 1

    # Missing cases.jsonl -> incomplete (exit 2)
    missing_dir = tmp_path / "missing_details"
    (missing_dir / "details").mkdir(parents=True)
    (missing_dir / "details" / "expected.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    res_miss = compare_badcase_runs(None, None, base_dir=b_bw, cand_dir=missing_dir)
    assert res_miss["exit_code"] == 2
    assert res_miss["verdict"] == "incomplete"


def test_legacy_completions_contains_regex_and_cli_repeat(tmp_path: Path) -> None:
    cases_yaml = tmp_path / "legacy.yaml"
    cases_yaml.write_text(
        """version: 1
cases:
  - case_id: comp-01
    priority: P0
    endpoint: /v1/completions
    payload:
      prompt: "Say hello"
      max_tokens: 8
    assert:
      contains: "hello"
      not_contains: "forbidden"
      regex: "^hello\\\\s+world$"
      not_regex: "\\\\d{4}"
      finish_reason: stop
""",
        encoding="utf-8",
    )

    with _RecordingMockServer(
        lambda p, b: (
            200,
            {
                "id": "cmpl-1",
                "choices": [{"text": "hello world", "finish_reason": "stop"}],
            },
        )
    ) as srv:
        rc = badcase_cli_main(
            [
                str(cases_yaml),
                "--base-url",
                srv.base_url,
                "--repeat",
                "2",
                "--result-dir",
                str(tmp_path / "rep_out"),
                "--format",
                "json",
            ]
        )
        assert rc == 0
        assert len(srv.requests) == 2
        assert all(path == "/v1/completions" for path, _ in srv.requests)

    expected = json.loads(
        (tmp_path / "rep_out" / "details" / "expected.json").read_text()
    )
    assert expected["expected_rounds"] == 2
    lines = (tmp_path / "rep_out" / "details" / "cases.jsonl").read_text().splitlines()
    assert len(lines) == 2
    assert [json.loads(line)["round"] for line in lines] == [1, 2]


def test_suite_execute_and_offline_compare_end_to_end(tmp_path: Path) -> None:
    from ai_infra_bench.compare import compare
    from ai_infra_bench.compare_cli import render_text_report
    from ai_infra_bench.compare_html import render_comparison_html
    from ai_infra_bench.result import load_results
    from ai_infra_bench.suite import execute_suite, load_and_validate_suite

    cases_yaml = tmp_path / "cases.yaml"
    cases_yaml.write_text(
        """version: 1
cases:
  - case_id: p0-gate
    priority: P0
    payload:
      messages: [{role: user, content: "p0"}]
      temperature: 0
    assert:
      exact: "YES"
  - case_id: p1-opt
    priority: P1
    payload:
      messages: [{role: user, content: "p1"}]
      temperature: 0
    assert:
      exact: "OK"
""",
        encoding="utf-8",
    )
    suite_yaml = tmp_path / "suite.yaml"
    suite_yaml.write_text(
        """model: demo-model
correctness:
  - badcases:
      name: core-badcases
      path: ./cases.yaml
      required_priorities: [P0]
""",
        encoding="utf-8",
    )

    def make_handler(mode_ref: list[str]):
        def _handler(path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            msg = str(body["messages"][0]["content"])
            mode = mode_ref[0]
            if msg == "p0":
                ans = (
                    "YES" if mode in {"base_mix", "all_pass", "cand_p1_fail"} else "NO"
                )
            else:
                if mode == "base_mix":
                    ans = "BAD"
                elif mode in {"cand_p0_fail", "all_pass", "cand_p1_fail"}:
                    ans = "NOPE" if mode == "cand_p1_fail" else "OK"
                else:
                    ans = "BAD"
            return (
                200,
                {
                    "id": f"chat-{msg}",
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": ans},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

        return _handler

    mode_ref = ["base_mix"]
    suite = load_and_validate_suite(suite_yaml)
    with _RecordingMockServer(make_handler(mode_ref)) as srv:
        # Scenario A: 50% -> 50% (baseline P0 pass/P1 fail; candidate P0 fail/P1 pass) -> exit 1
        base_dir = tmp_path / "res_base_mix"
        asyncio.run(
            execute_suite(
                suite, base_url=srv.base_url, label="baseline", output_dir=base_dir
            )
        )
        mode_ref[0] = "cand_p0_fail"
        cand_fail_dir = tmp_path / "res_cand_p0_fail"
        asyncio.run(
            execute_suite(
                suite,
                base_url=srv.base_url,
                label="candidate",
                output_dir=cand_fail_dir,
            )
        )

        base_recs = load_results(base_dir)
        cand_recs = load_results(cand_fail_dir)
        cmp_fail = compare(
            base_recs, cand_recs, baseline_label="baseline", candidate_label="candidate"
        )
        assert cmp_fail["exit_code"] == 1
        assert cmp_fail["verdict"] == "fail"
        assert cmp_fail["passed"] is False
        assert cmp_fail["badcases"][0]["baseline_accuracy"] == 0.5
        assert cmp_fail["badcases"][0]["candidate_accuracy"] == 0.5
        assert cmp_fail["badcases"][0]["required_failures"] == ["p0-gate"]
        text_out = render_text_report(cmp_fail, verbose=True)
        assert "Badcase Regression Gate" in text_out
        assert "p0-gate" in text_out
        html_out = render_comparison_html(cmp_fail)
        assert '"badcases":[' in html_out
        assert "buildBadcasePanelBody" in html_out
        assert "p0-gate" in html_out

        # Scenario B: All pass -> exit 0
        mode_ref[0] = "all_pass"
        base_ok_dir = tmp_path / "res_base_ok"
        cand_ok_dir = tmp_path / "res_cand_ok"
        asyncio.run(
            execute_suite(
                suite, base_url=srv.base_url, label="baseline", output_dir=base_ok_dir
            )
        )
        asyncio.run(
            execute_suite(
                suite, base_url=srv.base_url, label="candidate", output_dir=cand_ok_dir
            )
        )
        cmp_ok = compare(load_results(base_ok_dir), load_results(cand_ok_dir))
        assert cmp_ok["exit_code"] == 0
        assert cmp_ok["verdict"] == "pass"
        assert cmp_ok["passed"] is True

        # Scenario C: P0 passes, P1 regresses -> no accuracy rule => exit 0 (reported), with max_accuracy_drop_pp=10 => exit 1
        mode_ref[0] = "cand_p1_fail"
        cand_p1_dir = tmp_path / "res_cand_p1_fail"
        asyncio.run(
            execute_suite(
                suite, base_url=srv.base_url, label="candidate", output_dir=cand_p1_dir
            )
        )
        cmp_p1_warn = compare(load_results(base_ok_dir), load_results(cand_p1_dir))
        assert cmp_p1_warn["exit_code"] == 0
        assert cmp_p1_warn["badcases"][0]["non_required_regressions"] == ["p1-opt"]
        cmp_p1_rule = compare(
            load_results(base_ok_dir),
            load_results(cand_p1_dir),
            rules={"max_accuracy_drop_pp": 10.0},
        )
        assert cmp_p1_rule["exit_code"] == 1
        assert cmp_p1_rule["verdict"] == "fail"

        # Scenario D: Missing required P0 row in cases.jsonl -> exit 2 incomplete
        cand_missing_dir = tmp_path / "res_cand_missing"
        asyncio.run(
            execute_suite(
                suite,
                base_url=srv.base_url,
                label="candidate",
                output_dir=cand_missing_dir,
            )
        )
        cases_file = next((cand_missing_dir / "details").rglob("cases.jsonl"))
        kept = [
            line
            for line in cases_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and json.loads(line)["case_id"] != "p0-gate"
        ]
        cases_file.write_text("\n".join(kept) + "\n", encoding="utf-8")
        cmp_inc = compare(load_results(base_ok_dir), load_results(cand_missing_dir))
        assert cmp_inc["exit_code"] == 2
        assert cmp_inc["verdict"] == "incomplete"
        assert cmp_inc["passed"] is None


def test_studio_badcase_api_security_and_parity(tmp_path: Path) -> None:
    import time
    import urllib.error
    import urllib.request

    from ai_infra_bench.monitor.config import (
        create_runtime_layout,
        write_runtime_config,
    )
    from ai_infra_bench.monitor.registry_server import RegistryServer, _opener_for_url
    from ai_infra_bench.monitor.shell import TargetRegistry
    from ai_infra_bench.monitor.storage import PlatformStore
    from ai_infra_bench.monitor.suite_config import yaml_suite_to_steps

    layout = create_runtime_layout(tmp_path / "runtime")
    write_runtime_config(layout, [], "127.0.0.1", 19090, 13000, "5s")
    registry = TargetRegistry(
        [],
        layout.prometheus_config,
        "5s",
        "/metrics",
        "http://127.0.0.1:19090",
        sd_file_path=layout.targets_sd_path,
    )
    store = PlatformStore(tmp_path / "studio.db", artifacts_dir=tmp_path / "artifacts")
    server = RegistryServer(registry, "127.0.0.1", 0, store=store)
    server.start()
    base = f"http://127.0.0.1:{server.port}"
    opener = _opener_for_url(base)

    def req(
        method: str, path: str, body: dict[str, Any] | None = None
    ) -> tuple[int, Any]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        r = urllib.request.Request(
            f"{base}{path}", data=data, headers=headers, method=method
        )
        try:
            with opener.open(r, timeout=5) as resp:
                raw = resp.read().decode("utf-8")
                return resp.status, json.loads(raw) if raw.startswith("{") else raw
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    mode_ref = ["all_pass"]

    def srv_handler(path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if path in {"/v1/models", "/get_server_info"}:
            return 200, {
                "data": [{"id": "demo-model"}],
                "version": "0.4.6",
                "server_args": {},
            }
        msg = str(body["messages"][0]["content"])
        mode = mode_ref[0]
        if msg == "p0":
            ans = "YES" if mode != "cand_p0_fail" else "NO"
        else:
            ans = "OK" if mode != "base_p1_fail" else "BAD"
        return 200, {
            "id": "c1",
            "choices": [
                {
                    "message": {"role": "assistant", "content": ans},
                    "finish_reason": "stop",
                }
            ],
        }

    try:
        # 1. Capabilities check
        st, info = req("GET", "/api/platform/info")
        assert st == 200
        assert "badcase" in info["supported_job_types"]
        assert info["capabilities"]["badcase"] is True

        # 2. Reject custom_checker with HTTP 400 custom_checker_forbidden (both /api/badcases and /api/jobs)
        st, err = req(
            "POST",
            "/api/badcases",
            {
                "name": "bad-sec",
                "cases": [
                    {
                        "case_id": "c1",
                        "priority": "P0",
                        "payload": {"messages": [{"role": "user", "content": "hi"}]},
                        "custom_checker": "pkg.mod:fn",
                    }
                ],
            },
        )
        assert st == 400
        assert err["code"] == "custom_checker_forbidden"

        # Nested assert.custom_checker, turns[*].custom_checker, and turns[*].assert.custom_checker must also be blocked
        for nested_case in (
            {
                "case_id": "c-assert",
                "priority": "P0",
                "payload": {"messages": [{"role": "user", "content": "hi"}]},
                "assert": {"custom_checker": "os:system"},
            },
            {
                "case_id": "c-turn",
                "priority": "P0",
                "turns": [
                    {"user": "hi", "custom_checker": "os:system"},
                ],
            },
            {
                "case_id": "c-turn-assert",
                "priority": "P0",
                "turns": [
                    {"user": "hi", "assert": {"custom_checker": "os:system"}},
                ],
            },
        ):
            st_n, err_n = req(
                "POST", "/api/badcases", {"name": "bad-nested", "cases": [nested_case]}
            )
            assert st_n == 400
            assert err_n["code"] == "custom_checker_forbidden"

        st, err2 = req(
            "POST",
            "/api/jobs",
            {
                "job_type": "badcase",
                "validate_only": True,
                "params": {
                    "cases": [
                        {
                            "case_id": "c1",
                            "priority": "P0",
                            "payload": {
                                "messages": [{"role": "user", "content": "hi"}]
                            },
                            "custom_checker": "pkg.mod:fn",
                        }
                    ]
                },
            },
        )
        assert st == 400
        assert err2["code"] == "custom_checker_forbidden"

        # 3. Draft from case: missing request body warning, never auto ground truth, secret redaction
        st, draft_res = req(
            "POST",
            "/api/badcases/draft-from-case",
            {
                "case_id": "regressed-42",
                "raw_case": {
                    "case_id": "regressed-42",
                    "baseline_prediction": "baseline says 42",
                    "prediction": "candidate failed",
                },
            },
        )
        assert st == 200
        assert draft_res["missing_request_body"] is True
        assert draft_res["auto_ground_truth_applied"] is False
        assert draft_res["baseline_output_preview"] == "baseline says 42"
        assert "exact" not in draft_res["draft"]["assert"]

        # 4. CRUD + secret redaction + dedup + YAML export roundtrip to CLI loader
        st, suite_created = req(
            "POST",
            "/api/badcases",
            {
                "name": "studio-core",
                "required_priorities": ["P0"],
                "cases": [
                    {
                        "case_id": "p0-case",
                        "priority": "P0",
                        "payload": {
                            "messages": [{"role": "user", "content": "p0"}],
                            "headers": {"Authorization": "Bearer sk-studio-secret"},
                            "temperature": 0,
                        },
                        "assert": {"exact": "YES"},
                    }
                ],
            },
        )
        assert st == 201
        suite_id = suite_created["suite_id"]
        assert "sk-studio-secret" not in json.dumps(suite_created)

        st, added = req(
            "POST",
            f"/api/badcases/{suite_id}/cases",
            {
                "cases": [
                    {
                        "case_id": "p0-case",
                        "priority": "P0",
                        "payload": {
                            "messages": [{"role": "user", "content": "p0"}],
                            "temperature": 0,
                        },
                        "assert": {"exact": "YES"},
                    },
                    {
                        "case_id": "p1-case",
                        "priority": "P1",
                        "payload": {
                            "messages": [{"role": "user", "content": "p1"}],
                            "temperature": 0,
                        },
                        "assert": {"exact": "OK"},
                    },
                ]
            },
        )
        assert st == 200
        assert added["updated_case_ids"] == ["p0-case"]
        assert added["added_case_ids"] == ["p1-case"]
        assert added["suite"]["cases_count"] == 2

        st, exported_yaml = req("GET", f"/api/badcases/{suite_id}?format=yaml")
        assert st == 200
        assert "sk-studio-secret" not in exported_yaml
        exp_path = tmp_path / "exported_from_studio.yaml"
        exp_path.write_text(exported_yaml, encoding="utf-8")
        cli_loaded = load_badcase_file(exp_path)
        assert [c.case_id for c in cli_loaded.cases] == ["p0-case", "p1-case"]

        # 5. Execute Studio badcase jobs and assert compare parity with CLI
        with _RecordingMockServer(srv_handler) as inf_srv:
            # Create baseline session (50% acc: p0=YES, p1=BAD) and distinct candidate session
            mode_ref[0] = "base_p1_fail"
            st, s_base = req(
                "POST",
                "/api/sessions",
                {
                    "name": "base",
                    "base_url": inf_srv.base_url,
                    "model": "demo-model",
                    "revision": "v1",
                },
            )
            assert st in {200, 201}
            st, s_cand = req(
                "POST",
                "/api/sessions",
                {
                    "name": "cand",
                    "base_url": inf_srv.base_url,
                    "model": "demo-model",
                    "revision": "v2",
                    "force_new": True,
                },
            )
            assert st in {200, 201}
            assert s_base["session_id"] != s_cand["session_id"]

            def run_badcase_job(session_id: str) -> dict[str, Any]:
                st_j, job = req(
                    "POST",
                    "/api/jobs",
                    {
                        "job_type": "badcase",
                        "session_id": session_id,
                        "params": {"suite_id": suite_id},
                    },
                )
                assert st_j in {200, 201, 202}
                deadline = time.time() + 10.0
                while time.time() < deadline:
                    _, cur = req("GET", f"/api/jobs/{job['job_id']}")
                    if cur["status"] in {"succeeded", "failed", "canceled"}:
                        return cur
                    time.sleep(0.05)
                raise AssertionError("badcase job timed out")

            jb = run_badcase_job(s_base["session_id"])
            assert jb["status"] == "succeeded"

            mode_ref[0] = "cand_p0_fail"
            jc = run_badcase_job(s_cand["session_id"])
            assert jc["status"] == "succeeded"
            assert jc["result_passed"] is False

            st, cmp_fail = req(
                "GET",
                f"/api/compare?sessions={s_base['session_id']},{s_cand['session_id']}",
            )
            assert st == 200
            assert cmp_fail["exit_code"] == 1
            assert cmp_fail["verdict"] == "fail"
            assert cmp_fail["passed"] is False

            st, cmp_html = req(
                "GET",
                f"/api/compare/export?sessions={s_base['session_id']},{s_cand['session_id']}&format=html",
            )
            assert st == 200
            assert "studio-core" in cmp_html

            # All-pass Studio session -> exit_code 0
            mode_ref[0] = "all_pass"
            st, s_ok_base = req(
                "POST",
                "/api/sessions",
                {
                    "name": "ok-b",
                    "base_url": inf_srv.base_url,
                    "model": "demo-model",
                    "revision": "v3",
                    "force_new": True,
                },
            )
            assert st in {200, 201}
            st, s_ok_cand = req(
                "POST",
                "/api/sessions",
                {
                    "name": "ok-c",
                    "base_url": inf_srv.base_url,
                    "model": "demo-model",
                    "revision": "v4",
                    "force_new": True,
                },
            )
            assert st in {200, 201}
            assert run_badcase_job(s_ok_base["session_id"])["status"] == "succeeded"
            assert run_badcase_job(s_ok_cand["session_id"])["status"] == "succeeded"
            st, cmp_ok = req(
                "GET",
                f"/api/compare?sessions={s_ok_base['session_id']},{s_ok_cand['session_id']}",
            )
            assert st == 200
            assert cmp_ok["exit_code"] == 0
            assert cmp_ok["verdict"] == "pass"
            assert cmp_ok["passed"] is True

            # Delete candidate cases artifact -> exit_code 2 incomplete
            cand_eval_id = jc["eval_ids"][0]
            eval_artifact = server.store.artifacts_dir / f"{cand_eval_id}.jsonl"
            if eval_artifact.exists():
                eval_artifact.unlink()
            st, cmp_inc = req(
                "GET",
                f"/api/compare?sessions={s_base['session_id']},{s_cand['session_id']}",
            )
            assert st == 200
            assert cmp_inc["exit_code"] == 2
            assert cmp_inc["verdict"] == "incomplete"

            # Verify yaml_suite_to_steps handles examples/badcases/suite.yaml
            ex_suite = (
                Path(__file__).resolve().parent.parent
                / "examples"
                / "badcases"
                / "suite.yaml"
            )
            steps = yaml_suite_to_steps(
                ex_suite.read_text(encoding="utf-8"), config_path=str(ex_suite)
            )
            assert len(steps) == 1 and steps[0]["type"] == "badcase"
    finally:
        server.stop()
