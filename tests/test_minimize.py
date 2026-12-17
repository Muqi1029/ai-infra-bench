"""Comprehensive tests for Task A07 (Automatic Badcase Minimizer)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import pytest
import yaml

from ai_infra_bench.badcase.cli import main as badcase_cli_main
from ai_infra_bench.badcase.minimize_cli import main as minimize_cli_main
from ai_infra_bench.badcase.minimizer import minimize_badcase
from ai_infra_bench.badcase.schema import load_badcase_file


class _MinimizeMockServer:
    """Thread-safe local HTTP server tracking request count, inflight concurrency, and custom handlers."""

    def __init__(
        self,
        handler_fn: Callable[
            [str, dict[str, Any], dict[str, str], int, int], tuple[int, Any]
        ],
    ) -> None:
        self.handler_fn = handler_fn
        self._lock = threading.Lock()
        self.requests: list[tuple[str, dict[str, Any], str | None]] = []
        self.in_flight = 0
        self.peak_in_flight = 0
        self._counter = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "_MinimizeMockServer":
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length).decode("utf-8") if length else "{}"
                try:
                    body = json.loads(raw) if raw else {}
                except json.JSONDecodeError:
                    err = json.dumps({"error": {"message": "malformed json"}}).encode(
                        "utf-8"
                    )
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                req_id = self.headers.get("X-Request-ID")
                headers_lower = {k.lower(): v for k, v in self.headers.items()}
                with parent._lock:
                    parent._counter += 1
                    seq = parent._counter
                    parent.in_flight += 1
                    if parent.in_flight > parent.peak_in_flight:
                        parent.peak_in_flight = parent.in_flight
                    cur_inflight = parent.in_flight
                    parent.requests.append((self.path, body, req_id))

                try:
                    status_code, resp = parent.handler_fn(
                        self.path, body, headers_lower, seq, cur_inflight
                    )
                finally:
                    with parent._lock:
                        parent.in_flight -= 1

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


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _chat_text_resp(content: str, finish_reason: str = "stop") -> dict[str, Any]:
    return {
        "id": "chatcmpl-min",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
    }


def _chat_tool_resp(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "chatcmpl-tool",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(arguments, ensure_ascii=False),
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }


def _has_valid_tool_pairing(messages: list[dict[str, Any]]) -> bool:
    pending_ids: set[str] = set()
    for msg in messages:
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            pending_ids = {
                str(tc.get("id"))
                for tc in msg["tool_calls"]
                if isinstance(tc, dict) and tc.get("id")
            }
        elif role == "tool":
            tc_id = str(msg.get("tool_call_id") or "")
            if not pending_ids or tc_id not in pending_ids:
                return False
            pending_ids.discard(tc_id)
        else:
            if pending_ids:
                return False
    return not pending_ids


def _messages_text(body: dict[str, Any]) -> str:
    return "\n".join(
        str(m.get("content") or "")
        for m in (body.get("messages") or [])
        if isinstance(m, dict)
    )


def _tool_names(body: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for tool in body.get("tools") or []:
        if isinstance(tool, dict):
            fn = tool.get("function") or {}
            if fn.get("name"):
                names.add(str(fn["name"]))
    return names


def test_minimize_tool_and_keyword_fault_with_noise_400_timeout_and_secrets(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Core A07 acceptance: isolate tool + keyword, ignore 400/timeouts, preserve original SHA256, redact secrets."""
    example_src = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "badcases"
        / "minimize_example.yaml"
    )
    input_yaml = tmp_path / "cases.yaml"
    raw_doc = yaml.safe_load(example_src.read_text(encoding="utf-8"))
    # Inject a secret header inside payload to verify redaction on export
    raw_doc["cases"][0]["payload"]["headers"] = {
        "Authorization": "Bearer sk-embedded-secret-999"
    }
    input_yaml.write_text(yaml.safe_dump(raw_doc, sort_keys=False), encoding="utf-8")
    before_sha = _sha256_file(input_yaml)

    def handler(
        _path: str,
        body: dict[str, Any],
        _hdrs: dict[str, str],
        _seq: int,
        _inflight: int,
    ) -> tuple[int, Any]:
        msgs = body.get("messages") or []
        if not msgs or not _has_valid_tool_pairing(msgs):
            return 400, {"error": {"message": "invalid message pairing"}}

        full_text = _messages_text(body)
        # Simulate occasional timeout when unrelated filler is still present with search_docs
        if "search_docs" in _tool_names(body) and "TIMED_OUT_TRIGGER" in full_text:
            time.sleep(0.5)

        if "get_weather" in _tool_names(body) and "SHANGHAI_TRIGGER" in full_text:
            # Target failure: returns plain text instead of calling get_weather
            return 200, _chat_text_resp(
                "I refuse to call the weather tool.", finish_reason="stop"
            )

        # Otherwise model succeeds
        return 200, _chat_tool_resp("get_weather", {"city": "上海"})

    out_dir = tmp_path / "reduced"
    secret_key = "sk-cli-secret-abcdef12345"

    with _MinimizeMockServer(handler) as srv:
        rc = minimize_cli_main(
            [
                str(input_yaml),
                "--case-id",
                "tool-min-01",
                "--base-url",
                srv.base_url,
                "--api-key",
                secret_key,
                "--max-requests",
                "120",
                "--verify-attempts",
                "2",
                "--output",
                str(out_dir),
                "--format",
                "json",
            ]
        )

    assert rc == 0
    captured = capsys.readouterr()
    cli_report = json.loads(captured.out)

    assert _sha256_file(input_yaml) == before_sha
    assert cli_report["source"]["original_sha256"] == before_sha
    assert cli_report["verified"] is True
    assert cli_report["status"] == "minimized"
    assert cli_report["budget"]["requests_used"] <= 120
    assert cli_report["budget"]["requests_verify"] == 2
    assert (
        cli_report["stats"]["minimized_chars"] < cli_report["stats"]["original_chars"]
    )
    assert cli_report["stats"]["char_reduction_ratio"] > 0.3

    # Verify exported artifacts exist and contain zero secrets
    cases_out = out_dir / "cases.yaml"
    report_out = out_dir / "report.json"
    repro_out = out_dir / "repro.sh"
    assert cases_out.is_file()
    assert report_out.is_file()
    assert repro_out.is_file()

    for artifact in (cases_out, report_out, repro_out):
        txt = artifact.read_text(encoding="utf-8")
        assert secret_key not in txt
        assert "sk-embedded-secret-999" not in txt

    assert "OPENAI_API_KEY" in cli_report["repro_commands"]["curl"]
    assert "OPENAI_API_KEY" in repro_out.read_text(encoding="utf-8")
    assert repro_out.stat().st_mode & 0o111

    # Also verify --format text output and config error exit code 2
    with _MinimizeMockServer(handler) as srv_txt:
        rc_txt = minimize_cli_main(
            [
                str(input_yaml),
                "--case-id",
                "tool-min-01",
                "--base-url",
                srv_txt.base_url,
                "--max-requests",
                "40",
                "--verify-attempts",
                "2",
                "--output",
                str(tmp_path / "reduced_text"),
                "--format",
                "text",
            ]
        )
    assert rc_txt == 0
    txt_out = capsys.readouterr().out
    assert "Minimize: status=minimized verified=True exit_code=0" in txt_out
    assert minimize_cli_main([str(tmp_path / "missing.yaml")]) == 2

    # Exported YAML passes load_badcase_file and only retains get_weather + SHANGHAI_TRIGGER
    loaded_suite = load_badcase_file(cases_out)
    assert len(loaded_suite.cases) == 1
    min_case = loaded_suite.cases[0]
    assert min_case.payload is not None
    assert _tool_names(min_case.payload) == {"get_weather"}
    assert len(min_case.payload["messages"]) == 1
    assert "SHANGHAI_TRIGGER" in min_case.payload["messages"][0]["content"]
    # Optional top-level parameters stripped
    for opt_key in ("top_p", "max_tokens", "presence_penalty", "stop"):
        assert opt_key not in min_case.payload

    # Step trace integrity
    assert len(cli_report["steps"]) >= 3
    for step in cli_report["steps"]:
        assert {
            "step_idx",
            "action",
            "size_before",
            "size_after",
            "requests_used",
        }.issubset(step.keys())
        assert step["size_after"] <= step["size_before"]

    # Re-run exported YAML through aib badcase CLI to confirm exact reproduction
    with _MinimizeMockServer(handler) as srv2:
        badcase_rc = badcase_cli_main(
            [
                str(cases_out),
                "--base-url",
                srv2.base_url,
                "--result-dir",
                str(tmp_path / "repro_run"),
            ]
        )
    assert badcase_rc == 1


def test_minimize_timeout_never_false_matches_assertion_failure(tmp_path: Path) -> None:
    """Timeout on shrinking candidates must not false-match an assertion_failed target."""
    input_yaml = tmp_path / "timeout_case.yaml"
    input_yaml.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "cases": [
                    {
                        "case_id": "timeout-guard",
                        "priority": "P0",
                        "payload": {
                            "model": "m",
                            "temperature": 0,
                            "messages": [
                                {"role": "user", "content": "KEEP_ME"},
                                {"role": "user", "content": "FILLER_TEXT"},
                            ],
                        },
                        "assert": {"exact": "EXPECTED_OK"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    def handler(
        _path: str,
        body: dict[str, Any],
        _hdrs: dict[str, str],
        _seq: int,
        _inflight: int,
    ) -> tuple[int, Any]:
        txt = _messages_text(body)
        if "KEEP_ME" not in txt:
            # Removing KEEP_ME causes timeout (request_error) instead of passing or failing exact!
            time.sleep(0.35)
            return 200, _chat_text_resp("EXPECTED_OK")
        return 200, _chat_text_resp("WRONG_OUTPUT")

    with _MinimizeMockServer(handler) as srv:
        report = asyncio.run(
            minimize_badcase(
                input_yaml,
                base_url=srv.base_url,
                max_requests=30,
                verify_attempts=2,
                request_timeout_s=0.12,
                timeout_s=5.0,
                output_dir=tmp_path / "out",
            )
        )

    assert report["verified"] is True
    assert report["exit_code"] == 0
    msgs = report["minimal_case"]["payload"]["messages"]
    assert any("KEEP_ME" in m["content"] for m in msgs)
    assert all("FILLER_TEXT" not in m["content"] for m in msgs)


def test_minimize_preserves_assistant_tool_call_pairing(tmp_path: Path) -> None:
    """Dropping messages preserves assistant(tool_calls) + tool(tool_call_id) pairing."""
    input_yaml = tmp_path / "pairing.yaml"
    input_yaml.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "cases": [
                    {
                        "case_id": "pair-01",
                        "priority": "P0",
                        "payload": {
                            "model": "m",
                            "temperature": 0,
                            "messages": [
                                {"role": "user", "content": "irrelevant intro message"},
                                {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call_keep",
                                            "type": "function",
                                            "function": {
                                                "name": "lookup",
                                                "arguments": "{}",
                                            },
                                        }
                                    ],
                                },
                                {
                                    "role": "tool",
                                    "tool_call_id": "call_keep",
                                    "content": "KEY_RESULT",
                                },
                                {"role": "user", "content": "irrelevant outro message"},
                            ],
                            "tools": [
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "lookup",
                                        "parameters": {"type": "object"},
                                    },
                                },
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "unused",
                                        "parameters": {"type": "object"},
                                    },
                                },
                            ],
                        },
                        "assert": {"exact": "OK"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    bad_pairing_seen = False

    def handler(
        _path: str,
        body: dict[str, Any],
        _hdrs: dict[str, str],
        _seq: int,
        _inflight: int,
    ) -> tuple[int, Any]:
        nonlocal bad_pairing_seen
        msgs = body.get("messages") or []
        if not _has_valid_tool_pairing(msgs):
            bad_pairing_seen = True
            return 400, {"error": {"message": "broken tool pairing"}}
        if "KEY_RESULT" in _messages_text(body) and "lookup" in _tool_names(body):
            return 200, _chat_text_resp("FAIL")
        return 200, _chat_text_resp("OK")

    with _MinimizeMockServer(handler) as srv:
        report = asyncio.run(
            minimize_badcase(
                input_yaml,
                base_url=srv.base_url,
                max_requests=60,
                verify_attempts=2,
                output_dir=tmp_path / "out",
            )
        )

    assert not bad_pairing_seen
    assert report["verified"] is True
    assert report["exit_code"] == 0
    msgs = report["minimal_case"]["payload"]["messages"]
    assert len(msgs) == 2
    assert msgs[0]["role"] == "assistant"
    assert msgs[1]["role"] == "tool"
    assert msgs[1]["tool_call_id"] == "call_keep"
    assert _tool_names(report["minimal_case"]["payload"]) == {"lookup"}


def test_minimize_multiturn_example_turns(tmp_path: Path) -> None:
    """Minimize multi-turn case.turns from examples/badcases/minimize_example.yaml."""
    example_src = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "badcases"
        / "minimize_example.yaml"
    )

    def handler(
        _path: str,
        body: dict[str, Any],
        _hdrs: dict[str, str],
        _seq: int,
        _inflight: int,
    ) -> tuple[int, Any]:
        if "SHANGHAI_TRIGGER" in _messages_text(body):
            return 200, _chat_text_resp("rainy")
        return 200, _chat_text_resp("sunny")

    out_dir = tmp_path / "reduced_mt"
    with _MinimizeMockServer(handler) as srv:
        report = asyncio.run(
            minimize_badcase(
                example_src,
                case_id="multiturn-min-01",
                base_url=srv.base_url,
                max_requests=60,
                verify_attempts=2,
                output_dir=out_dir,
            )
        )

    assert report["verified"] is True
    assert report["exit_code"] == 0
    assert report["stats"]["original_turns"] == 3
    assert report["stats"]["minimized_turns"] == 1
    turns = report["minimal_case"]["turns"]
    assert len(turns) == 1
    assert "SHANGHAI_TRIGGER" in turns[0]["user"]
    assert (
        load_badcase_file(out_dir / "cases.yaml").cases[0].case_id == "multiturn-min-01"
    )


def test_minimize_flaky_repro_rate_threshold(tmp_path: Path) -> None:
    """Flaky fault minimization using attempts=5 and min_repro_rate=0.4 (A03 count_faults_by_type)."""
    input_yaml = tmp_path / "flaky.yaml"
    input_yaml.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "cases": [
                    {
                        "case_id": "flaky-01",
                        "priority": "P0",
                        "attempts": 5,
                        "payload": {
                            "model": "m",
                            "temperature": 0.7,
                            "top_p": 0.9,
                            "messages": [
                                {
                                    "role": "user",
                                    "content": "Unrelated filler paragraph.\n\nPlease trigger FLAKY_KEY now.",
                                }
                            ],
                        },
                        "assert": {"exact": "OK"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    counter_lock = threading.Lock()
    key_seq = 0

    def handler(
        _path: str,
        body: dict[str, Any],
        _hdrs: dict[str, str],
        _seq: int,
        _inflight: int,
    ) -> tuple[int, Any]:
        nonlocal key_seq
        txt = _messages_text(body)
        if "FLAKY_KEY" not in txt:
            return 200, _chat_text_resp("OK")
        with counter_lock:
            key_seq += 1
            n = key_seq
        # Deterministic 2/5 failure rate (40%) across every 5 requests
        if (n - 1) % 5 < 2:
            return 200, _chat_text_resp("FLAKY_FAIL")
        return 200, _chat_text_resp("OK")

    with _MinimizeMockServer(handler) as srv:
        report = asyncio.run(
            minimize_badcase(
                input_yaml,
                base_url=srv.base_url,
                attempts=5,
                min_repro_rate=0.4,
                verify_attempts=5,
                max_requests=100,
                output_dir=tmp_path / "out",
            )
        )

    assert report["verified"] is True
    assert report["exit_code"] == 0
    assert report["target_signature"]["baseline_repro_rate"] == pytest.approx(0.4)
    assert report["verification"]["repro_rate"] == pytest.approx(0.4)
    content = report["minimal_case"]["payload"]["messages"][0]["content"]
    assert "FLAKY_KEY" in content
    assert len(content) < len(
        "Unrelated filler paragraph.\n\nPlease trigger FLAKY_KEY now."
    )


def test_minimize_concurrency_dependent_and_background_load(tmp_path: Path) -> None:
    """Concurrency >= 4 fault preserves concurrency metadata and concurrent repro command."""
    input_yaml = tmp_path / "conc.yaml"
    input_yaml.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "cases": [
                    {
                        "case_id": "race-01",
                        "priority": "P0",
                        "payload": {
                            "model": "m",
                            "temperature": 0,
                            "top_p": 0.9,
                            "messages": [
                                {
                                    "role": "user",
                                    "content": "Long filler prefix. RACE_TRIGGER must remain.",
                                }
                            ],
                        },
                        "assert": {"exact": "OK"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    def handler(
        _path: str,
        body: dict[str, Any],
        _hdrs: dict[str, str],
        _seq: int,
        inflight: int,
    ) -> tuple[int, Any]:
        time.sleep(0.06)
        if inflight >= 4 and "RACE_TRIGGER" in _messages_text(body):
            return 200, _chat_text_resp("RACE_CORRUPTED")
        return 200, _chat_text_resp("OK")

    out_dir = tmp_path / "reduced_conc"
    with _MinimizeMockServer(handler) as srv:
        report = asyncio.run(
            minimize_badcase(
                input_yaml,
                base_url=srv.base_url,
                concurrency=4,
                verify_attempts=2,
                max_requests=100,
                output_dir=out_dir,
            )
        )

    assert report["verified"] is True
    assert report["exit_code"] == 0
    assert report["required_concurrency"] == 4
    assert "--max-concurrency 4" in report["repro_commands"]["concurrent_repro"]
    assert "RACE_TRIGGER" in report["minimal_case"]["payload"]["messages"][0]["content"]
    assert "filler" not in report["minimal_case"]["payload"]["messages"][0]["content"]
    loaded = load_badcase_file(out_dir / "cases.yaml")
    assert loaded.cases[0].attempts >= 4

    # Also test optional background_load_fn stripping when not required
    bg_state = {"active": False, "entered": 0}

    class _DummyBg:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "_DummyBg":
            bg_state["active"] = True
            bg_state["entered"] += 1
            return self

        async def __aexit__(self, *args: Any) -> None:
            bg_state["active"] = False

    def handler_no_bg_needed(
        _path: str,
        body: dict[str, Any],
        _hdrs: dict[str, str],
        _seq: int,
        _inflight: int,
    ) -> tuple[int, Any]:
        if "RACE_TRIGGER" in _messages_text(body):
            return 200, _chat_text_resp("FAIL")
        return 200, _chat_text_resp("OK")

    with _MinimizeMockServer(handler_no_bg_needed) as srv2:
        report2 = asyncio.run(
            minimize_badcase(
                input_yaml,
                base_url=srv2.base_url,
                concurrency=2,
                verify_attempts=2,
                max_requests=80,
                background_load_fn=_DummyBg,
            )
        )

    assert bg_state["entered"] >= 1
    assert report2["requires_background_load"] is False
    assert report2["required_concurrency"] == 1
    assert report2["verified"] is True


def test_minimize_budget_exhaustion_respects_max_requests_and_verify_reserve(
    tmp_path: Path,
) -> None:
    """Tight --max-requests guarantees total requests <= max_requests and reserves final verification."""
    input_yaml = tmp_path / "budget.yaml"
    input_yaml.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "cases": [
                    {
                        "case_id": "budget-01",
                        "priority": "P0",
                        "payload": {
                            "model": "m",
                            "temperature": 0,
                            "top_p": 0.9,
                            "stop": ["X"],
                            "max_tokens": 64,
                            "messages": [
                                {"role": "user", "content": f"msg_{i}"}
                                for i in range(6)
                            ]
                            + [
                                {
                                    "role": "user",
                                    "content": "MUST_KEEP word1 word2 word3 word4",
                                }
                            ],
                        },
                        "assert": {"exact": "OK"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    def handler(
        _path: str,
        body: dict[str, Any],
        _hdrs: dict[str, str],
        _seq: int,
        _inflight: int,
    ) -> tuple[int, Any]:
        if "MUST_KEEP" in _messages_text(body):
            return 200, _chat_text_resp("FAIL")
        return 200, _chat_text_resp("OK")

    with _MinimizeMockServer(handler) as srv:
        report = asyncio.run(
            minimize_badcase(
                input_yaml,
                base_url=srv.base_url,
                max_requests=6,
                verify_attempts=2,
                output_dir=tmp_path / "out",
            )
        )
        total_srv_requests = len(srv.requests)

    assert report["budget_exhausted"] is True
    assert report["budget"]["requests_used"] <= 6
    assert total_srv_requests <= 6
    assert report["budget"]["requests_verify"] == 2
    assert report["verified"] is True
    assert report["exit_code"] == 0


def test_minimize_final_verification_failure_returns_unverified_exit_2(
    tmp_path: Path,
) -> None:
    """If final re-verification fails to reproduce, verified=False and exit_code=2."""
    input_yaml = tmp_path / "verify_fail.yaml"
    input_yaml.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "cases": [
                    {
                        "case_id": "vfail-01",
                        "priority": "P0",
                        "payload": {
                            "model": "m",
                            "temperature": 0,
                            "messages": [
                                {"role": "user", "content": "filler sentence. KEEP_BUG"}
                            ],
                        },
                        "assert": {"exact": "OK"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    def handler(
        _path: str,
        body: dict[str, Any],
        _hdrs: dict[str, str],
        seq: int,
        _inflight: int,
    ) -> tuple[int, Any]:
        # Fail only on baseline (seq 1) and search reduction (seq 2), then heal on final verify
        if seq <= 2 and "KEEP_BUG" in _messages_text(body):
            return 200, _chat_text_resp("FAIL")
        return 200, _chat_text_resp("OK")

    with _MinimizeMockServer(handler) as srv:
        report = asyncio.run(
            minimize_badcase(
                input_yaml,
                base_url=srv.base_url,
                max_requests=20,
                verify_attempts=2,
                output_dir=tmp_path / "out",
            )
        )

    assert report["verified"] is False
    assert report["status"] == "unverified"
    assert report["stop_reason"] == "final_verification_failed"
    assert report["exit_code"] == 2
    assert report["last_verified_candidate"] is not None


def test_minimize_baseline_not_reproduced_and_irreducible_and_http500(
    tmp_path: Path,
) -> None:
    """Handle baseline pass (not_reproduced), irreducible 1-token input, and HTTP 500 vs 400 isolation."""
    # 1. Baseline passes -> not_reproduced, exit_code=2
    pass_yaml = tmp_path / "pass.yaml"
    pass_yaml.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "cases": [
                    {
                        "case_id": "pass-01",
                        "payload": {
                            "model": "m",
                            "messages": [{"role": "user", "content": "hi"}],
                        },
                        "assert": {"exact": "OK"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    def ok_handler(
        _path: str,
        _body: dict[str, Any],
        _hdrs: dict[str, str],
        _seq: int,
        _inflight: int,
    ) -> tuple[int, Any]:
        return 200, _chat_text_resp("OK")

    with _MinimizeMockServer(ok_handler) as srv:
        rep_pass = asyncio.run(
            minimize_badcase(
                pass_yaml, base_url=srv.base_url, max_requests=10, verify_attempts=2
            )
        )
    assert rep_pass["status"] == "not_reproduced"
    assert rep_pass["verified"] is False
    assert rep_pass["exit_code"] == 2

    # 2. Irreducible minimal case -> status="irreducible", verified=True, exit_code=0
    def fail_handler(
        _path: str,
        _body: dict[str, Any],
        _hdrs: dict[str, str],
        _seq: int,
        _inflight: int,
    ) -> tuple[int, Any]:
        return 200, _chat_text_resp("WRONG")

    with _MinimizeMockServer(fail_handler) as srv2:
        rep_irred = asyncio.run(
            minimize_badcase(
                pass_yaml, base_url=srv2.base_url, max_requests=10, verify_attempts=2
            )
        )
    assert rep_irred["status"] == "irreducible"
    assert rep_irred["irreducible"] is True
    assert rep_irred["verified"] is True
    assert rep_irred["exit_code"] == 0

    # 3. HTTP 500 server crash signature must NOT match HTTP 400
    crash_yaml = tmp_path / "crash.yaml"
    crash_yaml.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "cases": [
                    {
                        "case_id": "crash-01",
                        "payload": {
                            "model": "m",
                            "messages": [
                                {"role": "user", "content": "unrelated words CRASH_KEY"}
                            ],
                        },
                        "assert": {"non_empty": True},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    def crash_handler(
        _path: str,
        body: dict[str, Any],
        _hdrs: dict[str, str],
        _seq: int,
        _inflight: int,
    ) -> tuple[int, Any]:
        txt = _messages_text(body)
        if "CRASH_KEY" in txt:
            return 500, {"error": {"message": "internal crash"}}
        return 400, {"error": {"message": "bad request"}}

    with _MinimizeMockServer(crash_handler) as srv3:
        rep_crash = asyncio.run(
            minimize_badcase(
                crash_yaml, base_url=srv3.base_url, max_requests=20, verify_attempts=2
            )
        )
    assert rep_crash["verified"] is True
    assert rep_crash["exit_code"] == 0
    assert rep_crash["target_signature"]["failure_type"] == "request_error"
    assert rep_crash["target_signature"]["http_status"] == 500
    assert rep_crash["minimal_case"]["payload"]["messages"][0]["content"] == "CRASH_KEY"
