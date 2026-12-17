"""Tests for T01 (execution status, exit codes, secret redaction) and T02 (independent warmup/cache)."""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
import threading
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import yaml

from ai_infra_bench.cli import main as cli_main
from ai_infra_bench.correctness.eval_dataset import base as eval_base
from ai_infra_bench.performance import bench, bench_utils
from ai_infra_bench.performance.core import flush_cache
from ai_infra_bench.performance.struct import OutputMetric


class _LocalMockServer:
    """Minimal OpenAI-compatible HTTP server for T01/T02 integration tests."""

    def __init__(
        self,
        *,
        status_sequence: list[int] | None = None,
        flush_status: int = 200,
        answer_text: str = "#### 999",
        logprob: float = -0.1,
    ) -> None:
        self.status_sequence = list(status_sequence or [])
        self.flush_status = flush_status
        self.answer_text = answer_text
        self.logprob = logprob
        self.requests_seen: list[tuple[str, dict]] = []
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self.port = self._server.server_port
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def start(self) -> "_LocalMockServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> "_LocalMockServer":
        return self.start()

    def __exit__(self, *_args) -> None:
        self.stop()

    def _next_status(self) -> int:
        with self._lock:
            if self.status_sequence:
                return self.status_sequence.pop(0)
            return 200

    def _make_handler(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length).decode("utf-8") if length else "{}"
                body = json.loads(raw) if raw.strip() else {}
                with outer._lock:
                    outer.requests_seen.append((self.path, body))

                if self.path == "/flush_cache":
                    msg = (
                        b'{"status":"flushed"}'
                        if outer.flush_status == 200
                        else b"Not Found"
                    )
                    self.send_response(outer.flush_status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(msg)))
                    self.end_headers()
                    self.wfile.write(msg)
                    return

                code = outer._next_status()
                if code != 200:
                    err = json.dumps(
                        {"error": {"message": f"Injected HTTP {code}"}}
                    ).encode("utf-8")
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                if body.get("stream"):
                    if self.path == "/v1/completions":
                        chunks = [
                            {"choices": [{"text": "hello", "finish_reason": None}]},
                            {
                                "choices": [
                                    {"text": " world", "finish_reason": "stop"}
                                ],
                                "usage": {"prompt_tokens": 8, "completion_tokens": 4},
                            },
                        ]
                    else:
                        chunks = [
                            {
                                "choices": [
                                    {
                                        "delta": {"content": "hello"},
                                        "finish_reason": None,
                                    }
                                ]
                            },
                            {
                                "choices": [
                                    {
                                        "delta": {"content": " world"},
                                        "finish_reason": "stop",
                                    }
                                ],
                                "usage": {"prompt_tokens": 8, "completion_tokens": 4},
                            },
                        ]
                    sse = (
                        "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
                        + "data: [DONE]\n\n"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(sse)))
                    self.end_headers()
                    self.wfile.write(sse)
                    return

                resp = {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": outer.answer_text,
                            },
                            "logprobs": {
                                "content": [
                                    {
                                        "token": "A",
                                        "logprob": outer.logprob,
                                        "top_logprobs": [
                                            {"token": "A", "logprob": outer.logprob}
                                        ],
                                    }
                                ]
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }
                raw_resp = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw_resp)))
                self.end_headers()
                self.wfile.write(raw_resp)

            def log_message(self, *_args) -> None:
                return None

        return Handler


# ---------------------------------------------------------------------------
# T01: Execution status vs passed verdict, exit codes, multi-round & secrets
# ---------------------------------------------------------------------------


def test_bench_returns_2_on_empty_input_all_503_and_connection_failure(tmp_path):
    empty_payloads = tmp_path / "empty.jsonl"
    empty_payloads.write_text("", encoding="utf-8")
    metric_empty = tmp_path / "empty.yaml"
    rc_empty = bench.main(
        [
            "--base-url",
            "http://127.0.0.1:9",
            "--payload-path",
            str(empty_payloads),
            "--disable-flush-cache",
            "--disable-warmup",
            "--metric-path",
            str(metric_empty),
        ]
    )
    assert rc_empty == 2

    # All 3 requests return HTTP 503 -> exit code 2
    with _LocalMockServer(status_sequence=[503, 503, 503]) as srv:
        metric_503 = tmp_path / "all503.yaml"
        rc_503 = bench.main(
            [
                "--base-url",
                srv.base_url,
                "--model",
                "demo",
                "--dataset",
                "random",
                "--input-len",
                "8",
                "--output-len",
                "4",
                "--num-requests",
                "3",
                "--disable-flush-cache",
                "--disable-warmup",
                "--metric-path",
                str(metric_503),
            ]
        )
        assert rc_503 == 2
        doc = list(yaml.safe_load_all(metric_503.read_text(encoding="utf-8")))[0]
        assert doc["status"] == "error"
        assert doc["passed"] is None
        assert doc["summary"]["failed_requests"] == 3
        assert doc["summary"]["successful_requests"] == 0

    # Connection refused -> exit code 2
    metric_conn = tmp_path / "conn.yaml"
    rc_conn = bench.main(
        [
            "--base-url",
            "http://127.0.0.1:1",
            "--model",
            "demo",
            "--dataset",
            "random",
            "--input-len",
            "8",
            "--output-len",
            "4",
            "--num-requests",
            "2",
            "--request-timeout",
            "2",
            "--disable-flush-cache",
            "--disable-warmup",
            "--metric-path",
            str(metric_conn),
        ]
    )
    assert rc_conn == 2


def test_bench_partial_failure_marks_partial_and_keeps_available_metrics(tmp_path):
    with _LocalMockServer(status_sequence=[200, 503, 200]) as srv:
        metric_path = tmp_path / "partial.yaml"
        rc = bench.main(
            [
                "--base-url",
                srv.base_url,
                "--model",
                "demo",
                "--dataset",
                "random",
                "--input-len",
                "8",
                "--output-len",
                "4",
                "--num-requests",
                "3",
                "--max-concurrency",
                "1",
                "--disable-flush-cache",
                "--disable-warmup",
                "--metric-path",
                str(metric_path),
            ]
        )
        assert rc == 0
        doc = list(yaml.safe_load_all(metric_path.read_text(encoding="utf-8")))[0]
        assert doc["status"] == "partial"
        assert doc["passed"] is None
        assert doc["summary"]["total_requests"] == 3
        assert doc["summary"]["successful_requests"] == 2
        assert doc["summary"]["failed_requests"] == 1
        assert doc["summary"]["output_throughput_tps"] > 0


def test_eval_dataset_10_all_wrong_is_ok_with_null_passed(tmp_path):
    dataset = tmp_path / "gsm8k_10.jsonl"
    dataset.write_text(
        "\n".join(
            json.dumps({"question": f"What is {i} + {i}?", "answer": f"#### {i * 2}"})
            for i in range(1, 11)
        )
        + "\n",
        encoding="utf-8",
    )
    metric_path = tmp_path / "eval_wrong.json"
    with _LocalMockServer(answer_text="#### 999999") as srv:
        rc = cli_main(
            [
                "eval-dataset",
                "--evals",
                "gsm8k",
                "--dataset-path",
                str(dataset),
                "--num-shots",
                "0",
                "--num-questions",
                "10",
                "--base-url",
                srv.base_url,
                "--model",
                "demo",
                "--metric-path",
                str(metric_path),
            ]
        )
        assert rc == 0
        records = json.loads(metric_path.read_text(encoding="utf-8"))
        assert len(records) == 1
        rec = records[0]
        assert rec["correct_rate"] == 0.0
        assert rec["wrong_rate"] == 1.0
        assert rec["failed_rate"] == 0.0
        assert rec["status"] == "ok"
        assert rec["passed"] is None


def test_eval_dataset_multi_round_first_fail_last_succeed_consistent_rates(tmp_path):
    dataset = tmp_path / "gsm8k_2.jsonl"
    dataset.write_text(
        "\n".join(
            [
                json.dumps({"question": "2 + 2?", "answer": "#### 4"}),
                json.dumps({"question": "3 + 1?", "answer": "#### 4"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    metric_path = tmp_path / "multi_round.json"
    # Round 1: 2 requests return 503; Round 2: 2 requests return 200 with correct answer 4.
    with _LocalMockServer(
        status_sequence=[503, 503, 200, 200], answer_text="#### 4"
    ) as srv:
        rc = cli_main(
            [
                "eval-dataset",
                "--evals",
                "gsm8k",
                "--dataset-path",
                str(dataset),
                "--num-shots",
                "0",
                "--repeat",
                "2",
                "--max-concurrency",
                "1",
                "--base-url",
                srv.base_url,
                "--model",
                "demo",
                "--metric-path",
                str(metric_path),
            ]
        )
        assert rc == 0
        rec = json.loads(metric_path.read_text(encoding="utf-8"))[0]
        assert rec["status"] == "partial"
        assert rec["passed"] is None
        assert rec["total_requests"] == 4
        assert rec["successful_requests"] == 2
        assert rec["failed_requests"] == 2
        assert rec["correct_count"] == 2
        assert rec["wrong_count"] == 0
        # Unified scope across BOTH rounds: 2/4 correct, 2/4 failed, 0/4 wrong
        assert rec["correct_rate"] == pytest.approx(0.5)
        assert rec["failed_rate"] == pytest.approx(0.5)
        assert rec["wrong_rate"] == pytest.approx(0.0)
        assert len(rec["summary"]["rounds"]) == 2
        assert rec["summary"]["rounds"][0]["status"] == "error"
        assert rec["summary"]["rounds"][1]["status"] == "ok"


def test_eval_logits_returns_1_when_exceeding_tolerance():
    with (
        _LocalMockServer(logprob=-0.10) as ref_srv,
        _LocalMockServer(logprob=-0.50) as cand_srv,
    ):
        rc = cli_main(
            [
                "eval-logits",
                "--base-urls",
                ref_srv.base_url,
                cand_srv.base_url,
                "--model",
                "demo",
                "--atol",
                "0.01",
                "--no-color",
            ]
        )
        assert rc == 1


def test_secret_api_key_never_leaks_to_stdout_stderr_logs_or_files(tmp_path):
    secret_key = "sk-top-secret-do-not-leak-987654"
    metric_path = tmp_path / "bench.yaml"
    with _LocalMockServer() as srv:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "ai_infra_bench",
                "bench",
                "--base-url",
                srv.base_url,
                "--api-key",
                secret_key,
                "--model",
                "demo",
                "--prompt",
                "PRIVATE_PROMPT_BODY_XYZ",
                "--output-len",
                "4",
                "--num-requests",
                "2",
                "--disable-flush-cache",
                "--disable-warmup",
                "--metric-path",
                str(metric_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert secret_key not in proc.stdout
        assert secret_key not in proc.stderr
        assert "PRIVATE_PROMPT_BODY_XYZ" not in proc.stdout
        assert "PRIVATE_PROMPT_BODY_XYZ" not in proc.stderr
        written = metric_path.read_text(encoding="utf-8")
        assert secret_key not in written
        assert "PRIVATE_PROMPT_BODY_XYZ" not in written


# ---------------------------------------------------------------------------
# T02: Independent warmup & cache flush controls (all 4 combinations + 404)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("warmup_flags", "flush_flags", "expected_seq"),
    [
        (
            ["--num-warmup-requests", "2"],
            [],
            ["warmup:2", "flush", "formal:4", "flush", "formal:4"],
        ),
        (
            ["--num-warmup-requests", "2"],
            ["--disable-flush-cache"],
            ["warmup:2", "formal:4", "formal:4"],
        ),
        (["--disable-warmup"], [], ["flush", "formal:4", "flush", "formal:4"]),
        (
            ["--num-warmup-requests", "0"],
            [],
            ["flush", "formal:4", "flush", "formal:4"],
        ),
        (["--disable-warmup"], ["--disable-flush-cache"], ["formal:4", "formal:4"]),
        (
            ["--num-warmup-requests", "0"],
            ["--disable-flush-cache"],
            ["formal:4", "formal:4"],
        ),
    ],
)
def test_warmup_and_flush_cache_four_combinations_and_zero_equiv(
    monkeypatch, warmup_flags, flush_flags, expected_seq
):
    from contextlib import asynccontextmanager

    requests = [{"prompt": [i], "max_tokens": 1} for i in range(4)]
    trace: list[str] = []

    @asynccontextmanager
    async def fake_session(*_args, **_kwargs):
        yield object()

    async def fake_flush(_session, _url):
        trace.append("flush")
        return {"attempted": True, "status": "ok", "http_status": 200}

    async def fake_run(_session, _url, payloads, *pos_args, **kwargs):
        items = list(payloads)
        # Formal run passes benchmark_start_time as 6th positional arg after payloads
        # (model, override, semaphore, pbar, request_rate, benchmark_start_time)
        is_formal = len(pos_args) >= 6 and pos_args[5] is not None
        tag = "formal" if is_formal else "warmup"
        trace.append(f"{tag}:{len(items)}")
        return [OutputMetric(success=True) for _ in items]

    monkeypatch.setattr(bench, "load_requests", lambda _args: requests)
    monkeypatch.setattr(bench, "_create_bench_client_session", fake_session)
    monkeypatch.setattr(bench, "flush_cache", fake_flush)
    monkeypatch.setattr(bench, "run_requests", fake_run)
    monkeypatch.setattr(bench, "handle_outputs", lambda **_kwargs: None)

    args = bench_utils.parse_args(
        [
            "--base-url",
            "http://127.0.0.1:8000",
            "--dataset",
            "random",
            "--input-len",
            "4",
            "--output-len",
            "2",
            "--num-requests",
            "4",
            "--repeat",
            "2",
            *warmup_flags,
            *flush_flags,
        ]
    )
    bench_utils.validate_args(args)
    rc = asyncio.run(bench.run_benchmark(args))
    assert rc == 0
    assert trace == expected_seq


def test_disable_flush_cache_warmup_2_formal_24_sends_26_reports_24(tmp_path):
    metric_path = tmp_path / "m26.yaml"
    with _LocalMockServer() as srv:
        rc = bench.main(
            [
                "--base-url",
                srv.base_url,
                "--model",
                "demo",
                "--dataset",
                "random",
                "--input-len",
                "8",
                "--output-len",
                "4",
                "--num-warmup-requests",
                "2",
                "--num-requests",
                "24",
                "--max-concurrency",
                "4",
                "--disable-flush-cache",
                "--metric-path",
                str(metric_path),
            ]
        )
        assert rc == 0
        comp_reqs = [p for p, _ in srv.requests_seen if p == "/v1/completions"]
        flush_reqs = [p for p, _ in srv.requests_seen if p == "/flush_cache"]
        assert len(flush_reqs) == 0
        assert len(comp_reqs) == 26
        doc = list(yaml.safe_load_all(metric_path.read_text(encoding="utf-8")))[0]
        assert doc["summary"]["total_requests"] == 24
        assert doc["summary"]["successful_requests"] == 24
        assert doc["warmup"]["enabled"] is True
        assert doc["warmup"]["executed"] == 2
        assert doc["flush_cache"]["enabled"] is False
        assert doc["flush_cache"]["status"] == "disabled"


def test_shared_prefix_warmup_and_flush_404_across_repeat_rounds(tmp_path):
    metric_path = tmp_path / "prefix404.yaml"
    with _LocalMockServer(flush_status=404) as srv:
        rc = bench.main(
            [
                "--base-url",
                srv.base_url,
                "--model",
                "demo",
                "--dataset",
                "random",
                "--input-len",
                "8",
                "--output-len",
                "4",
                "--cache-ratio",
                "0.5",
                "--num-warmup-requests",
                "2",
                "--num-requests",
                "3",
                "--repeat",
                "2",
                "--max-concurrency",
                "1",
                "--metric-path",
                str(metric_path),
            ]
        )
        assert rc == 0
        # Each of 2 rounds: 1 flush (404 early-exit) + 2 prefix warmups + 3 formal = 10 completions + 2 flushes
        flush_reqs = [p for p, _ in srv.requests_seen if p == "/flush_cache"]
        comp_reqs = [p for p, _ in srv.requests_seen if p == "/v1/completions"]
        assert len(flush_reqs) == 2
        assert len(comp_reqs) == 10
        docs = list(yaml.safe_load_all(metric_path.read_text(encoding="utf-8")))
        assert len(docs) == 2
        for doc in docs:
            assert doc["summary"]["total_requests"] == 3
            assert doc["warmup"]["mode"] == "shared_prefix"
            assert doc["warmup"]["executed"] == 2
            assert doc["flush_cache"]["attempted"] is True
            assert doc["flush_cache"]["status"] == "unsupported"
            assert doc["flush_cache"]["http_status"] == 404
