"""Phase 1 (P1) end-to-end integration test across A05, A06, A07, A08, and A01.

Scenario per ``task/aib-next/PLAN.md`` (P1 Stage Acceptance):
1. Replay a 2-session timestamped trace (A05) with A08 per-request capture enabled against a local
   mock HTTP server that injects a reproducible slow request (containing a trigger token) and an
   error response, then recovers cleanly in the subsequent soak window (A06).
2. Query A08 request events (`query_request_events` + `get_request_event_detail`) to locate the slow
   and failing `request_id`s, verifying scheduled vs actual arrival offsets, error classification,
   and window telemetry/stats.
3. Convert the isolated failing trigger payload into a Badcase YAML (A01 schema), run `aib minimize`
   (A07) to strip irrelevant noise/turns while preserving the bug trigger, and re-run the reduced
   YAML through `aib badcase` CLI to prove exact reproduction and gating (`exit_code == 1`).
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

from ai_infra_bench.cli import main as cli_main
from ai_infra_bench.performance.request_events import (
    get_request_event_detail,
    query_request_events,
)
from ai_infra_bench.result import (
    build_replay_result_record,
    build_soak_result_record,
    load_result_file,
)


class _P1IntegrationServer:
    """Local OpenAI-compatible mock server injecting slow + error + recovered responses."""

    def __init__(self) -> None:
        self.received: list[dict] = []
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self.port = self._server.server_port
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_P1IntegrationServer":
        self._thread.start()
        return self

    def __exit__(self, *_args) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def _make_handler(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length).decode("utf-8") if length else "{}"
                body = json.loads(raw) if raw.strip() else {}
                msgs = body.get("messages") or []
                full_text = " ".join(
                    str(m.get("content") or "") for m in msgs if isinstance(m, dict)
                )
                req_id = self.headers.get("X-Request-ID")
                with outer._lock:
                    outer.received.append(
                        {"path": self.path, "request_id": req_id, "text": full_text}
                    )

                # Reproducible fault condition: fails with wrong schema + BUG_TRIGGER when keyword present
                if "BUG_TRIGGER" in full_text:
                    if bool(body.get("stream", False)):
                        chunks = [
                            {
                                "id": "p1-fail",
                                "object": "chat.completion.chunk",
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {
                                            "content": "CORRUPT_OUTPUT_FOR_BUG_TRIGGER"
                                        },
                                        "finish_reason": None,
                                    }
                                ],
                            },
                            {
                                "id": "p1-fail",
                                "object": "chat.completion.chunk",
                                "choices": [
                                    {"index": 0, "delta": {}, "finish_reason": "stop"}
                                ],
                                "usage": {"prompt_tokens": 24, "completion_tokens": 6},
                            },
                        ]
                        payload = (
                            "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
                            + "data: [DONE]\n\n"
                        ).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)
                        return
                    resp_obj = {
                        "id": "p1-fail-ns",
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "CORRUPT_OUTPUT_FOR_BUG_TRIGGER",
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 24, "completion_tokens": 6},
                    }
                    encoded = json.dumps(resp_obj).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(encoded)))
                    self.end_headers()
                    self.wfile.write(encoded)
                    return

                # Explicit server error injection
                if "INJECT_503" in full_text:
                    err = json.dumps({"error": {"message": "overloaded_503"}}).encode(
                        "utf-8"
                    )
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                # Slow request injection (observable latency outlier)
                if "SLOW_REQ" in full_text:
                    time.sleep(0.18)

                if bool(body.get("stream", False)):
                    chunk1 = (
                        f"data: {json.dumps({'id': 'p1-ok', 'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'content': 'STATUS_OK'}, 'finish_reason': None}]})}\n\n"
                    ).encode("utf-8")
                    chunk2 = (
                        f"data: {json.dumps({'id': 'p1-ok', 'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'content': '_JSON'}, 'finish_reason': None}]})}\n\n"
                        + f"data: {json.dumps({'id': 'p1-ok', 'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 16, 'completion_tokens': 4, 'prompt_tokens_details': {'cached_tokens': 8}}})}\n\n"
                        + "data: [DONE]\n\n"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(chunk1) + len(chunk2)))
                    self.end_headers()
                    self.wfile.write(chunk1)
                    self.wfile.flush()
                    time.sleep(0.012)
                    self.wfile.write(chunk2)
                    self.wfile.flush()
                    return

                resp_obj = {
                    "id": "p1-ok-ns",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "STATUS_OK_JSON",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 16, "completion_tokens": 4},
                }
                encoded = json.dumps(resp_obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def do_GET(self) -> None:
                if self.path == "/metrics":
                    prom = (
                        "vllm:kv_cache_usage_perc 0.35\n"
                        "vllm:num_requests_waiting 1\n"
                        "vllm:num_requests_running 2\n"
                        "process_start_time_seconds 1700000000\n"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(prom)))
                    self.end_headers()
                    self.wfile.write(prom)
                    return
                self.send_response(404)
                self.end_headers()

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

        return Handler


def test_p1_end_to_end_replay_soak_drilldown_minimize_and_badcase(tmp_path: Path):
    """P1 stage scenario: A05 replay -> A06 soak windows -> A08 slow/error drilldown -> A07 minimize -> A01 gate."""
    trace_path = tmp_path / "p1_trace.jsonl"
    trace_lines = [
        {
            "ts_ms": 1000,
            "session_id": "s1",
            "payload": {
                "stream": True,
                "messages": [{"role": "user", "content": "hello normal A"}],
            },
        },
        {
            "ts_ms": 1040,
            "session_id": "s2",
            "payload": {
                "stream": True,
                "messages": [{"role": "user", "content": "SLOW_REQ trigger outlier"}],
            },
        },
        {
            "ts_ms": 1080,
            "session_id": "s1",
            "payload": {
                "stream": True,
                "messages": [
                    {"role": "user", "content": "hello normal A"},
                    {"role": "assistant", "content": "OK"},
                    {"role": "user", "content": "INJECT_503 fail now"},
                ],
            },
        },
        {
            "ts_ms": 1160,
            "session_id": "s2",
            "payload": {
                "stream": True,
                "messages": [{"role": "user", "content": "recovery follow up"}],
            },
        },
    ]
    trace_path.write_text(
        "\n".join(json.dumps(line) for line in trace_lines) + "\n",
        encoding="utf-8",
    )

    replay_dir = tmp_path / "replay_out"
    replay_events_jsonl = tmp_path / "details" / "replay_reqs.jsonl"
    soak_dir = tmp_path / "soak_out"

    with _P1IntegrationServer() as srv:
        # 1. A05 Replay + A08 per-request capture via CLI
        rc_replay = cli_main(
            [
                "replay",
                str(trace_path),
                "--base-url",
                srv.base_url,
                "--model",
                "mock-p1",
                "--speed",
                "2",
                "--max-concurrency",
                "4",
                "--result-dir",
                str(replay_dir),
                "--record-requests",
                str(replay_events_jsonl),
                "--capture-chunks",
                "--format",
                "json",
            ]
        )
        assert rc_replay == 2
        replay_summary = json.loads(
            (replay_dir / "replay_summary.json").read_text(encoding="utf-8")
        )
        assert replay_summary["status"] == "partial"
        assert replay_summary["total_requests"] == 4
        assert replay_summary["successful_requests"] == 3
        assert replay_summary["failed_requests"] == 1
        assert replay_summary["http_failures"] == 1

        # A08 drilldown locates exact slow request + 503 failed request
        q_slow = query_request_events(
            replay_events_jsonl, sort_by="e2e_ms", order="desc"
        )
        assert q_slow["total_events"] == 4
        slowest = q_slow["items"][0]
        assert slowest["e2e_ms"] >= 150.0
        detail = get_request_event_detail(replay_events_jsonl, slowest["request_id"])
        assert detail is not None
        assert detail["phases"]["ttft_ms"] is not None
        assert detail["chunk_timeline"]["captured"] is True

        q_failed = query_request_events(replay_events_jsonl, success=False)
        assert q_failed["total_matched"] == 1
        assert q_failed["items"][0]["error_category"] == "http_error"
        assert q_failed["items"][0]["http_status"] == 503

        # 2. A06 Soak short live run verifying multi-window execution, telemetry alignment & reconciliation
        soak_reqs_path = tmp_path / "p1_soak_reqs.jsonl"
        soak_reqs_path.write_text(
            json.dumps(
                {
                    "stream": True,
                    "messages": [{"role": "user", "content": "soak healthy prompt"}],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        rc_soak = cli_main(
            [
                "soak",
                "--qps",
                "12",
                "--payload-path",
                str(soak_reqs_path),
                "--base-url",
                srv.base_url,
                "--model",
                "mock-p1",
                "--duration",
                "1.2s",
                "--window",
                "0.3s",
                "--warmup",
                "0s",
                "--steady-windows",
                "1",
                "--recovery-timeout",
                "2s",
                "--metrics-url",
                f"{srv.base_url}/metrics",
                "--telemetry-interval",
                "0.15s",
                "--result-dir",
                str(soak_dir),
                "--format",
                "json",
            ]
        )
        assert rc_soak == 0
        soak_summary = json.loads(
            (soak_dir / "soak_summary.json").read_text(encoding="utf-8")
        )
        assert soak_summary["window_count"] >= 3
        rec = soak_summary["reconciliation"]
        assert rec["reconciled"] is True
        assert (
            rec["arrived_requests"]
            == rec["completed_success"]
            + rec["completed_failed"]
            + rec["incomplete_requests"]
        )
        assert (soak_dir / "windows.jsonl").is_file()

        # Verify unified result.py builders for both replay & soak validate cleanly
        replay_v1 = build_replay_result_record(
            replay_summary=replay_summary, model="mock-p1"
        )
        soak_v1 = build_soak_result_record(soak_summary=soak_summary, model="mock-p1")
        v1_path = tmp_path / "unified_p1_results.jsonl"
        v1_path.write_text(
            json.dumps(replay_v1) + "\n" + json.dumps(soak_v1) + "\n",
            encoding="utf-8",
        )
        loaded_v1 = load_result_file(v1_path)
        assert [r["kind"] for r in loaded_v1] == ["replay", "soak"]

        # 3. A07 Minimize a noisy multi-turn + multi-tool badcase down to BUG_TRIGGER & verify with A01
        raw_badcase = tmp_path / "p1_noisy_case.yaml"
        raw_doc = {
            "version": 1,
            "name": "p1-captured-bug",
            "cases": [
                {
                    "case_id": "p1-bug-01",
                    "priority": "P0",
                    "tags": ["p1"],
                    "endpoint": "/v1/chat/completions",
                    "stream": False,
                    "payload": {
                        "messages": [
                            {
                                "role": "user",
                                "content": "Unrelated turn 1 context noise " * 6,
                            },
                            {
                                "role": "assistant",
                                "content": "Unrelated assistant filler reply",
                            },
                            {
                                "role": "user",
                                "content": (
                                    "First paragraph: unrelated noise context " * 4
                                    + "\n\nSecond paragraph: please process BUG_TRIGGER now.\n\n"
                                    + "Trailing unrelated noise " * 4
                                ),
                            },
                        ],
                        "tools": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "unused_weather_tool",
                                    "parameters": {"type": "object", "properties": {}},
                                },
                            },
                        ],
                    },
                    "assert": {
                        "contains": "STATUS_OK_JSON",
                    },
                }
            ],
        }
        raw_badcase.write_text(
            yaml.safe_dump(raw_doc, sort_keys=False), encoding="utf-8"
        )

        min_out_dir = tmp_path / "minimized_case"
        rc_min = cli_main(
            [
                "minimize",
                str(raw_badcase),
                "--case-id",
                "p1-bug-01",
                "--base-url",
                srv.base_url,
                "--model",
                "mock-p1",
                "--max-requests",
                "40",
                "--output",
                str(min_out_dir),
                "--format",
                "json",
            ]
        )
        assert rc_min == 0
        reduced_yaml = min_out_dir / "cases.yaml"
        assert reduced_yaml.is_file()
        assert (min_out_dir / "report.json").is_file()
        assert (min_out_dir / "repro.sh").is_file()
        reduced_parsed = yaml.safe_load(reduced_yaml.read_text(encoding="utf-8"))
        reduced_case = reduced_parsed["cases"][0]
        reduced_msgs = reduced_case["payload"]["messages"]
        assert len(reduced_msgs) == 1
        assert "BUG_TRIGGER" in reduced_msgs[0]["content"]
        assert not reduced_case["payload"].get("tools")  # unused tool stripped

        # Re-run reduced case via `aib badcase` CLI -> exits 1 reproducing exact failure!
        rc_bad = cli_main(
            [
                "badcase",
                str(reduced_yaml),
                "--base-url",
                srv.base_url,
                "--model",
                "mock-p1",
                "--result-dir",
                str(min_out_dir / "repro_run"),
            ]
        )
        assert rc_bad == 1
