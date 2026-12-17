"""Tests for A05 timestamped trace replay (schema, scheduler, wire format, CLI)."""

from __future__ import annotations

import asyncio
import heapq
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any, Dict, List

import pytest

from ai_infra_bench.performance.struct import OutputMetric
from ai_infra_bench.replay import cli as replay_cli
from ai_infra_bench.replay import runner as replay_runner
from ai_infra_bench.replay.runner import run_replay
from ai_infra_bench.replay.schema import (
    ReplayConfigError,
    TraceValidationError,
    load_and_prepare_trace,
)


class DiscreteFakeClock:
    """Deterministic virtual monotonic clock + priority-queue asyncio sleep."""

    def __init__(self, start: float = 100.0) -> None:
        self._now = float(start)
        self._seq = 0
        self._waiters: list[tuple[float, int, asyncio.Future[None]]] = []

    def monotonic(self) -> float:
        return self._now

    async def sleep(self, seconds: float) -> None:
        delay = max(0.0, float(seconds))
        if delay == 0.0:
            await asyncio.sleep(0)
            return
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        self._seq += 1
        heapq.heappush(self._waiters, (self._now + delay, self._seq, fut))
        await fut

    async def drive(self, coro) -> Any:
        task = asyncio.create_task(coro)
        while not task.done():
            # Let all immediately runnable coroutines run to their next await.
            for _ in range(16):
                await asyncio.sleep(0)
                if task.done():
                    break
            if task.done():
                break
            while self._waiters:
                wake_at, _, fut = heapq.heappop(self._waiters)
                if fut.cancelled():
                    continue
                if wake_at > self._now:
                    self._now = wake_at
                if not fut.done():
                    fut.set_result(None)
                break
            else:
                await asyncio.sleep(0)
        return await task


P1_EXAMPLE_LINES = [
    json.dumps(
        {
            "ts_ms": 1000,
            "session_id": "s1",
            "payload": {"messages": [{"role": "user", "content": "A"}]},
        }
    ),
    json.dumps(
        {
            "ts_ms": 1100,
            "session_id": "s2",
            "payload": {"messages": [{"role": "user", "content": "B"}]},
        }
    ),
    json.dumps(
        {
            "ts_ms": 1300,
            "session_id": "s1",
            "payload": {
                "messages": [
                    {"role": "user", "content": "A"},
                    {"role": "assistant", "content": "OK"},
                    {"role": "user", "content": "C"},
                ]
            },
        }
    ),
]


def _make_fake_request_func(
    clock: DiscreteFakeClock,
    durations_by_content: Dict[str, float],
    recorded_calls: List[Dict[str, Any]] | None = None,
    cached_by_content: Dict[str, int | None] | None = None,
):
    async def _fake_request_func(
        session: Any,
        request_url: str,
        payload: Dict[str, Any],
        **kwargs: Any,
    ) -> OutputMetric:
        last_content = ""
        if "messages" in payload and payload["messages"]:
            last_content = str(payload["messages"][-1].get("content", ""))
        elif "prompt" in payload:
            last_content = str(payload["prompt"])

        if recorded_calls is not None:
            recorded_calls.append(
                {
                    "url": request_url,
                    "payload": payload,
                    "kwargs": kwargs,
                    "sent_at_mono": clock.monotonic(),
                }
            )

        dur_s = durations_by_content.get(last_content, 0.010)
        await clock.sleep(dur_s)

        out = OutputMetric(
            payload=payload,
            ttft_ms=dur_s * 1000.0,
            latency_ms=dur_s * 1000.0,
            success=True,
            prompt_tokens=12,
            completion_tokens=4,
        )
        out._is_streaming = payload.get("stream", True) is not False
        if cached_by_content is not None and last_content in cached_by_content:
            cval = cached_by_content[last_content]
            if cval is not None:
                out._cache_tokens_known = True
                out.cached_tokens = cval
        return out

    return _fake_request_func


# ---------------------------------------------------------------------------
# 1. Fake clock speeds & P1 acceptance example
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("speed", "expected_offsets"),
    [
        (0.5, [0.0, 200.0, 600.0]),
        (1.0, [0.0, 100.0, 300.0]),
        (2.0, [0.0, 50.0, 150.0]),
        (5.0, [0.0, 20.0, 60.0]),
    ],
)
def test_p1_example_planned_offsets_across_speeds(
    monkeypatch: pytest.MonkeyPatch,
    speed: float,
    expected_offsets: List[float],
) -> None:
    clock = DiscreteFakeClock(start=1000.0)
    recorded: List[Dict[str, Any]] = []
    monkeypatch.setattr(
        replay_runner,
        "request_func",
        _make_fake_request_func(clock, {"A": 0.005, "B": 0.005, "C": 0.005}, recorded),
    )

    async def _run():
        return await clock.drive(
            run_replay(
                lines=P1_EXAMPLE_LINES,
                speed=speed,
                max_concurrency=2,
                client_session=object(),
                _monotonic=clock.monotonic,
                _sleep=clock.sleep,
            )
        )

    res = asyncio.run(_run())
    assert res.exit_code == 0
    assert res.status == "ok"
    assert res.passed is None  # observed-only run without failure threshold
    assert [ev["planned_offset_ms"] for ev in res.events] == pytest.approx(
        expected_offsets, abs=1e-6
    )
    assert [ev["sent_offset_ms"] for ev in res.events] == pytest.approx(
        expected_offsets, abs=1e-3
    )


def test_p1_example_session_wait_at_2x_speed(monkeypatch: pytest.MonkeyPatch) -> None:
    """At 2x with 1st req=200ms & max_concurrency=2: req2 sends at 50ms, req3 waits >=50ms."""
    clock = DiscreteFakeClock(start=500.0)
    recorded: List[Dict[str, Any]] = []
    emitted_events: List[Dict[str, Any]] = []
    monkeypatch.setattr(
        replay_runner,
        "request_func",
        _make_fake_request_func(
            clock,
            {"A": 0.200, "B": 0.020, "C": 0.010},
            recorded,
            cached_by_content={"A": 0, "B": 8},
        ),
    )

    async def _run():
        return await clock.drive(
            run_replay(
                lines=P1_EXAMPLE_LINES,
                speed=2.0,
                max_concurrency=2,
                client_session=object(),
                event_callback=emitted_events.append,
                _monotonic=clock.monotonic,
                _sleep=clock.sleep,
            )
        )

    res = asyncio.run(_run())
    assert res.exit_code == 0
    assert len(res.events) == 3
    assert len(emitted_events) == 3

    ev_a, ev_b, ev_c = res.events
    assert [
        ev_a["planned_offset_ms"],
        ev_b["planned_offset_ms"],
        ev_c["planned_offset_ms"],
    ] == pytest.approx([0.0, 50.0, 150.0])
    # 2nd request (s2) sends right on schedule at 50 ms without waiting on s1.
    assert ev_b["sent_offset_ms"] == pytest.approx(50.0, abs=1e-3)
    assert ev_b["queue_wait_ms"] == pytest.approx(0.0, abs=1e-3)
    # 3rd request (s1 turn 2) was planned for 150 ms, but s1 turn 1 finished at 200 ms.
    assert ev_c["sent_offset_ms"] >= 200.0 - 1e-6
    assert ev_c["queue_wait_ms"] >= 50.0 - 1e-6
    assert ev_c["sent_at_mono"] >= ev_a["finished_at_mono"] - 1e-9

    # Cache hit / miss / unknown distribution preserved.
    cache_dist = res.summary["cache_distribution"]
    assert cache_dist["hit"] == 1
    assert cache_dist["miss"] == 1
    assert cache_dist["unknown"] == 1
    assert cache_dist["hit_rate_known_pct"] == 50.0

    # Multi-turn history preserved cleanly.
    assert len(recorded[2]["payload"]["messages"]) == 3
    assert recorded[2]["payload"]["messages"][1]["content"] == "OK"


# ---------------------------------------------------------------------------
# 2. Cross-session max_concurrency cap without head-of-line blocking
# ---------------------------------------------------------------------------


def test_cross_session_concurrency_no_head_of_line_blocking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocked s1 turn-2 must NOT hold a semaphore slot or starve s2/s3."""
    lines = [
        json.dumps(
            {
                "ts_ms": 1000,
                "session_id": "s1",
                "payload": {"messages": [{"role": "user", "content": "s1_1"}]},
            }
        ),
        json.dumps(
            {
                "ts_ms": 1010,
                "session_id": "s1",
                "payload": {"messages": [{"role": "user", "content": "s1_2"}]},
            }
        ),
        json.dumps(
            {
                "ts_ms": 1020,
                "session_id": "s2",
                "payload": {"messages": [{"role": "user", "content": "s2_1"}]},
            }
        ),
        json.dumps(
            {
                "ts_ms": 1030,
                "session_id": "s3",
                "payload": {"messages": [{"role": "user", "content": "s3_1"}]},
            }
        ),
    ]
    clock = DiscreteFakeClock(start=100.0)
    monkeypatch.setattr(
        replay_runner,
        "request_func",
        _make_fake_request_func(
            clock,
            {"s1_1": 0.300, "s1_2": 0.010, "s2_1": 0.020, "s3_1": 0.020},
        ),
    )

    async def _run():
        return await clock.drive(
            run_replay(
                lines=lines,
                speed=1.0,
                max_concurrency=2,
                client_session=object(),
                _monotonic=clock.monotonic,
                _sleep=clock.sleep,
            )
        )

    res = asyncio.run(_run())
    assert res.exit_code == 0
    assert res.summary["peak_inflight_concurrency"] == 2
    ev_s1_1, ev_s1_2, ev_s2_1, ev_s3_1 = res.events
    # s2_1 takes slot 2 immediately at 20ms (20..40ms); s3_1 takes slot 2 as soon as s2_1
    # finishes at 40ms, without waiting for s1_1 (300ms) or blocked s1_2.
    assert ev_s2_1["sent_offset_ms"] == pytest.approx(20.0, abs=1e-3)
    assert ev_s3_1["sent_offset_ms"] == pytest.approx(40.0, abs=1e-3)
    assert ev_s1_2["sent_offset_ms"] == pytest.approx(300.0, abs=1e-3)


# ---------------------------------------------------------------------------
# 3. Pre-flight validation, stable sort, filtering, sampling, redaction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lines", "expected_line"),
    [
        (['{"ts_ms": 10, "payload": {"prompt": "ok"}}', "{not-json"], "line 2:"),
        (['{"ts_ms": 10, "payload": {"prompt": "ok"}}', "[1, 2, 3]"], "line 2:"),
        (['{"payload": {"prompt": "ok"}}'], "line 1:"),
        (['{"ts_ms": -5, "payload": {"prompt": "ok"}}'], "line 1:"),
        (['{"ts_ms": true, "payload": {"prompt": "ok"}}'], "line 1:"),
        (
            [
                '{"ts_ms": 200, "payload": {"prompt": "a"}}',
                '{"ts_ms": 100, "payload": {"prompt": "b"}}',
            ],
            "line 2:",
        ),
        (['{"ts_ms": 100, "payload": {}}'], "line 1:"),
        (['{"ts_ms": 100, "payload": {"max_tokens": 8}}'], "line 1:"),
    ],
)
def test_preflight_errors_report_exact_line_numbers(
    lines: List[str], expected_line: str
) -> None:
    with pytest.raises(TraceValidationError) as exc_info:
        load_and_prepare_trace(lines=lines)
    assert expected_line in str(exc_info.value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"speed": 0},
        {"speed": -1.5},
        {"speed": float("inf")},
        {"speed": float("nan")},
        {"max_concurrency": 0},
        {"max_concurrency": -2},
        {"sample_ratio": 0.0},
        {"sample_ratio": 1.2},
        {"sample_count": 0},
        {"sample_count": 2, "sample_ratio": 0.5},
        {"start_ms": 500, "end_ms": 100},
    ],
)
def test_preflight_rejects_invalid_params(kwargs: Dict[str, Any]) -> None:
    with pytest.raises(ReplayConfigError):
        load_and_prepare_trace(lines=P1_EXAMPLE_LINES, **kwargs)


def test_equal_ts_ms_preserves_line_order() -> None:
    lines = [
        json.dumps({"ts_ms": 1000, "session_id": "s1", "payload": {"prompt": "first"}}),
        json.dumps(
            {"ts_ms": 1000, "session_id": None, "payload": {"prompt": "second"}}
        ),
        json.dumps({"ts_ms": 1000, "session_id": "s1", "payload": {"prompt": "third"}}),
    ]
    prep = load_and_prepare_trace(lines=lines)
    assert [r.line_no for r in prep.records] == [1, 2, 3]
    assert [r.payload["prompt"] for r in prep.records] == ["first", "second", "third"]


def test_seeded_sampling_reproducible_and_session_preserving() -> None:
    lines = [
        json.dumps(
            {
                "ts_ms": 100,
                "session_id": "s1",
                "request_type": "chat",
                "payload": {"messages": [{"role": "user", "content": "s1-1"}]},
            }
        ),
        json.dumps(
            {
                "ts_ms": 200,
                "session_id": "s2",
                "request_type": "chat",
                "payload": {"messages": [{"role": "user", "content": "s2-1"}]},
            }
        ),
        json.dumps(
            {
                "ts_ms": 300,
                "session_id": "s1",
                "request_type": "chat",
                "payload": {"messages": [{"role": "user", "content": "s1-2"}]},
            }
        ),
        json.dumps(
            {
                "ts_ms": 400,
                "session_id": "s3",
                "request_type": "tool",
                "payload": {"messages": [{"role": "user", "content": "s3-1"}]},
            }
        ),
        json.dumps(
            {
                "ts_ms": 500,
                "session_id": "s2",
                "request_type": "chat",
                "payload": {"messages": [{"role": "user", "content": "s2-2"}]},
            }
        ),
        json.dumps(
            {
                "ts_ms": 600,
                "session_id": None,
                "request_type": "completions",
                "payload": {"prompt": "standalone"},
            }
        ),
    ]

    p1 = load_and_prepare_trace(lines=lines, sample_ratio=0.5, seed=123)
    p2 = load_and_prepare_trace(lines=lines, sample_ratio=0.5, seed=123)
    assert [r.line_no for r in p1.records] == [r.line_no for r in p2.records]
    assert p1.summary["selected_digest"] == p2.summary["selected_digest"]

    # Every selected session must include ALL its turns from the input trace.
    counts_by_session: Dict[str, int] = {}
    for r in p1.records:
        if r.session_id is not None:
            counts_by_session[r.session_id] = counts_by_session.get(r.session_id, 0) + 1
    for sid, count in counts_by_session.items():
        if sid in ("s1", "s2"):
            assert count == 2
        elif sid == "s3":
            assert count == 1

    # Request type + time range filtering
    filtered = load_and_prepare_trace(
        lines=lines,
        start_ms=150,
        end_ms=550,
        request_types=["chat"],
    )
    assert [r.line_no for r in filtered.records] == [2, 3, 5]


def test_secret_stripping_and_field_pseudonymization_warning() -> None:
    lines = [
        json.dumps(
            {
                "ts_ms": 1000,
                "session_id": "s1",
                "api_key": "sk-top-secret-111",
                "headers": {"Authorization": "Bearer top-secret-hdr"},
                "payload": {
                    "user": "alice@example.com",
                    "api_key": "sk-payload-secret-222",
                    "Authorization": "Bearer payload-secret-333",
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            }
        ),
        json.dumps(
            {
                "ts_ms": 1100,
                "session_id": "s2",
                "payload": {
                    "user": "alice@example.com",
                    "messages": [{"role": "user", "content": "World"}],
                },
            }
        ),
    ]
    prep = load_and_prepare_trace(lines=lines, redact_fields=["user"], seed=7)
    assert prep.records[0].payload["user"] == prep.records[1].payload["user"]
    assert prep.records[0].payload["user"].startswith("<redacted:")
    assert "alice@example.com" not in json.dumps(prep.records[0].payload)
    assert "sk-top-secret" not in json.dumps(prep.records[0].payload)
    assert "sk-payload-secret" not in json.dumps(prep.records[0].payload)
    assert "Authorization" not in prep.records[0].payload
    assert prep.summary["redaction"]["stripped_credentials"] >= 4
    assert prep.summary["redaction"]["pseudonymized_occurrences"] == 2
    assert prep.warnings
    assert "prefix cache" in prep.warnings[0].lower()


# ---------------------------------------------------------------------------
# 4. Real HTTP mock server wire inspection, stream mode, errors, and CLI
# ---------------------------------------------------------------------------


def _start_wire_capture_server(*, fail_on_nth: int | None = None):
    received: List[Dict[str, Any]] = []
    counter = {"n": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            raw_body = self.rfile.read(length).decode("utf-8") if length else "{}"
            body = json.loads(raw_body)
            counter["n"] += 1
            received.append(
                {
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body,
                }
            )

            if fail_on_nth is not None and counter["n"] == fail_on_nth:
                err = json.dumps({"error": {"message": "injected http 500"}}).encode(
                    "utf-8"
                )
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            if body.get("stream") is False:
                resp = json.dumps(
                    {
                        "id": "chatcmpl-nonstream",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "OK"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 10,
                            "completion_tokens": 2,
                            "prompt_tokens_details": {"cached_tokens": 4},
                        },
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                return

            # Streaming SSE response
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunk1 = json.dumps(
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": (
                                {"content": "Hi"}
                                if self.path == "/v1/chat/completions"
                                else None
                            ),
                            **(
                                {"text": "Hi"} if self.path == "/v1/completions" else {}
                            ),
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 1},
                }
            )
            self.wfile.write(f"data: {chunk1}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, received


def test_real_http_wire_no_leak_and_preserve_stream_mode(tmp_path: Path) -> None:
    trace_path = tmp_path / "trace.jsonl"
    trace_rows = [
        {
            "ts_ms": 1000,
            "session_id": "s1",
            "type": "chat",
            "api_key": "sk-trace-top-secret",
            "headers": {"Authorization": "Bearer trace-top-secret"},
            "payload": {
                "api_key": "sk-trace-payload-secret",
                "messages": [{"role": "user", "content": "Non-stream please"}],
                "stream": False,
                "max_tokens": 16,
            },
        },
        {
            "ts_ms": 1020,
            "session_id": None,
            "request_type": "completions",
            "payload": {
                "prompt": "Stream default please",
                "max_tokens": 16,
            },
        },
    ]
    trace_path.write_text(
        "\n".join(json.dumps(r) for r in trace_rows) + "\n", encoding="utf-8"
    )

    server, thread, received = _start_wire_capture_server()
    try:
        base_url = f"http://127.0.0.1:{server.server_port}"
        res = asyncio.run(
            run_replay(
                trace_path=trace_path,
                base_url=base_url,
                model="mock-model",
                api_key="sk-cli-runtime-key",
                speed=10.0,
                max_concurrency=4,
                preserve_stream_mode=True,
                result_dir=tmp_path / "out",
            )
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert res.exit_code == 0
    assert res.status == "ok"
    assert len(received) == 2

    first_wire = received[0]
    assert first_wire["path"] == "/v1/chat/completions"
    assert first_wire["body"]["stream"] is False
    assert first_wire["headers"]["authorization"] == "Bearer sk-cli-runtime-key"
    for forbidden in (
        "ts_ms",
        "session_id",
        "line_no",
        "request_type",
        "type",
        "api_key",
        "headers",
    ):
        assert forbidden not in first_wire["body"]
    assert "sk-trace" not in json.dumps(first_wire["body"])

    second_wire = received[1]
    assert second_wire["path"] == "/v1/completions"
    assert second_wire["body"]["stream"] is True

    ev0, ev1 = res.events
    assert ev0["is_streaming"] is False
    assert ev0["cache_status"] == "hit"
    assert ev0["cached_tokens"] == 4
    assert ev1["is_streaming"] is True
    assert ev1["cache_status"] == "unknown"
    assert ev1["cached_tokens"] is None

    # Verify artifact files written under result_dir and details/
    summary_file = Path(res.artifacts["summary_path"])
    events_file = Path(res.artifacts["events_path"])
    assert summary_file.is_file()
    assert events_file.is_file()
    assert "details/" in res.artifacts["events_relpath"]
    assert "sk-cli-runtime-key" not in summary_file.read_text(encoding="utf-8")
    assert "sk-trace" not in events_file.read_text(encoding="utf-8")


def test_force_stream_overrides_non_stream_row() -> None:
    server, thread, received = _start_wire_capture_server()
    try:
        base_url = f"http://127.0.0.1:{server.server_port}"
        lines = [
            json.dumps(
                {
                    "ts_ms": 100,
                    "payload": {
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": False,
                    },
                }
            )
        ]
        res = asyncio.run(
            run_replay(
                lines=lines,
                base_url=base_url,
                preserve_stream_mode=False,
            )
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert res.exit_code == 0
    assert received[0]["body"]["stream"] is True
    assert res.events[0]["is_streaming"] is True


def test_connection_failure_returns_exit_2_and_redacts_api_key(tmp_path: Path) -> None:
    # Bind and immediately close an ephemeral port so connection is refused quickly.
    server, thread, _ = _start_wire_capture_server()
    port = server.server_port
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)

    trace_path = tmp_path / "t.jsonl"
    trace_path.write_text(P1_EXAMPLE_LINES[0] + "\n", encoding="utf-8")

    res = asyncio.run(
        run_replay(
            trace_path=trace_path,
            base_url=f"http://127.0.0.1:{port}",
            api_key="sk-must-not-leak-999",
            request_timeout=2.0,
        )
    )
    assert res.exit_code == 2
    assert res.status == "error"
    assert res.passed is None
    assert res.summary["transport_failures"] == 1
    assert "sk-must-not-leak-999" not in json.dumps(res.summary)


def test_http_failure_threshold_exit_code_1(tmp_path: Path) -> None:
    server, thread, _ = _start_wire_capture_server(fail_on_nth=2)
    try:
        trace_path = tmp_path / "two.jsonl"
        trace_path.write_text("\n".join(P1_EXAMPLE_LINES[:2]) + "\n", encoding="utf-8")
        rc = replay_cli.main(
            [
                str(trace_path),
                "--base-url",
                f"http://127.0.0.1:{server.server_port}",
                "--speed",
                "20",
                "--max-failure-rate",
                "0.1",
                "--format",
                "json",
            ]
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert rc == 1


def test_cli_exit_codes_and_json_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Invalid trace line -> exit 2
    bad_trace = tmp_path / "bad.jsonl"
    bad_trace.write_text(
        '{"ts_ms": 10, "payload": {"prompt": "ok"}}\n{bad\n', encoding="utf-8"
    )
    assert replay_cli.main([str(bad_trace)]) == 2
    err = capsys.readouterr().err
    assert "line 2:" in err

    # 2. Empty trace -> exit 2
    empty_trace = tmp_path / "empty.jsonl"
    empty_trace.write_text("\n", encoding="utf-8")
    assert replay_cli.main([str(empty_trace), "--format", "json"]) == 2
    empty_doc = json.loads(capsys.readouterr().out)
    assert empty_doc["exit_code"] == 2
    assert empty_doc["total_requests"] == 0

    # 3. Invalid speed -> exit 2
    assert replay_cli.main([str(empty_trace), "--speed", "0"]) == 2

    # 4. Successful CLI run with --result-dir and --format json -> exit 0
    server, thread, _ = _start_wire_capture_server()
    try:
        good_trace = tmp_path / "good.jsonl"
        good_trace.write_text("\n".join(P1_EXAMPLE_LINES) + "\n", encoding="utf-8")
        out_dir = tmp_path / "res"
        rc = replay_cli.main(
            [
                str(good_trace),
                "--base-url",
                f"http://127.0.0.1:{server.server_port}",
                "--speed",
                "50",
                "--max-concurrency",
                "2",
                "--redact-fields",
                "messages[].content",
                "--result-dir",
                str(out_dir),
                "--format",
                "json",
            ]
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["status"] == "ok"
    assert parsed["passed"] is None
    assert parsed["total_requests"] == 3
    assert parsed["metadata"]["redaction"]["warning"] is not None
    assert (out_dir / "replay_summary.json").is_file()
