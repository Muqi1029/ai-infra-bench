import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ai_infra_bench.cli import main as cli_main
from ai_infra_bench.monitor.config import create_runtime_layout, write_runtime_config
from ai_infra_bench.monitor.registry_server import RegistryServer, _opener_for_url
from ai_infra_bench.monitor.shell import TargetRegistry
from ai_infra_bench.monitor.telemetry import (
    parse_prometheus_text,
    summarize_telemetry_points,
)


class _MockInferenceBackend:
    """Lightweight OpenAI + SGLang mock server for end-to-end platform tests."""

    def __init__(self, *, logprob_shift: float = 0.0, tp_size: int = 8):
        self.logprob_shift = logprob_shift
        self.tp_size = tp_size
        self.recorded_posts: list[tuple[str, dict]] = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self.port = self.server.server_port
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5)

    def _make_handler(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _send_json(self, payload):
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/get_server_info":
                    self._send_json(
                        {
                            "version": "0.4.6",
                            "server_args": {
                                "model_path": "/models/GLM-5-Test",
                                "served_model_name": "glm5-test",
                                "tp_size": outer.tp_size,
                                "kv_cache_dtype": "fp8_e4m3",
                                "enable_metrics": True,
                            },
                        }
                    )
                    return
                if self.path == "/v1/models":
                    self._send_json(
                        {"data": [{"id": "glm5-test", "owned_by": "sglang"}]}
                    )
                    return
                if self.path == "/metrics":
                    text = (
                        "# TYPE sglang:token_usage gauge\n"
                        "sglang:token_usage 0.45\n"
                        "sglang:num_running_reqs 8\n"
                        "sglang:num_queue_reqs 1\n"
                        "sglang:gen_throughput 1250.5\n"
                        "sglang:cache_hit_rate 0.62\n"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(text)))
                    self.end_headers()
                    self.wfile.write(text)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = (
                    json.loads(self.rfile.read(length).decode("utf-8"))
                    if length
                    else {}
                )
                outer.recorded_posts.append((self.path, body))
                if self.path == "/flush_cache":
                    self._send_json({"status": "flushed"})
                    return

                if body.get("stream"):
                    chunks = [
                        {
                            "choices": [
                                {"delta": {"content": "Hello"}, "finish_reason": None}
                            ]
                        },
                        {
                            "choices": [
                                {
                                    "delta": {"content": " world"},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": 16,
                                "completion_tokens": 4,
                                "prompt_tokens_details": {"cached_tokens": 4},
                            },
                        },
                    ]
                    sse_bytes = (
                        "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode(
                            "utf-8"
                        )
                        + b"data: [DONE]\n\n"
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(sse_bytes)))
                    self.end_headers()
                    self.wfile.write(sse_bytes)
                    return

                lp = -0.05 + outer.logprob_shift
                resp = {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "<think>step by step</think>\n#### 72",
                            },
                            "logprobs": {
                                "content": [
                                    {
                                        "token": "Paris",
                                        "logprob": lp,
                                        "top_logprobs": [
                                            {"token": "Paris", "logprob": lp},
                                            {"token": "Lyon", "logprob": -3.2},
                                        ],
                                    }
                                ]
                            },
                            "hidden_states": [[1.0, 2.0 + outer.logprob_shift, 3.0]],
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 12,
                        "completion_tokens": 5,
                        "reasoning_tokens": 3,
                    },
                }
                self._send_json(resp)

            def log_message(self, *_args):
                return None

        return Handler


def _json_req(opener, url: str, method: str = "GET", payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    with opener.open(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_parse_prometheus_text_and_window_summary():
    sample_a = parse_prometheus_text(
        "# HELP sglang:token_usage KV usage\n"
        'sglang:token_usage{model_name="glm5"} 0.35\n'
        "sglang:num_running_reqs 12\n"
        "sglang:num_queue_reqs 0\n"
        "sglang:cache_hit_rate 0.5\n"
        "sglang:generation_tokens_total 1000\n"
    )
    sample_a["ts"] = 100.0
    assert sample_a["kv_cache_pct"] == 35.0
    assert sample_a["running_reqs"] == 12
    assert sample_a["cache_hit_pct"] == 50.0

    sample_b = parse_prometheus_text(
        'sglang:token_usage{model_name="glm5"} 0.72\n'
        "sglang:num_running_reqs 32\n"
        "sglang:num_queue_reqs 4\n"
        "sglang:generation_tokens_total 3000\n"
    )
    sample_b["ts"] = 102.0

    window = summarize_telemetry_points([sample_a, sample_b])
    assert window["sample_count"] == 2
    assert window["summary"]["kv_cache_peak_pct"] == 72.0
    assert window["summary"]["max_waiting_reqs"] == 4
    # Derived from generation_tokens_total delta (2000 tokens / 2.0s = 1000 tok/s)
    assert window["summary"]["server_gen_tps_peak"] == 1000.0


def test_service_session_lifecycle_and_config_diff(tmp_path):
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
    server = RegistryServer(
        registry, "127.0.0.1", 0, prometheus_port=19090, grafana_port=13000
    )
    server.start()
    base = f"http://127.0.0.1:{server.port}"
    opener = _opener_for_url(base)

    try:
        # 1. Studio HTML & platform info served cleanly
        with opener.open(f"{base}/", timeout=3) as resp:
            assert resp.status == 200
            assert b"AI Infra Bench Studio" in resp.read()
        _, info = _json_req(opener, f"{base}/api/platform/info")
        assert info["prometheus_port"] == 19090
        assert info["grafana_port"] == 13000

        # 2. First service startup registers -> online Session 1
        _json_req(
            opener,
            f"{base}/api/register",
            "POST",
            {
                "url": "http://10.12.8.14:30000",
                "labels": {"cluster": "bj", "quant": "bf16"},
                "server_info": {"server_args": {"tp_size": 8, "enable_cp_attn": False}},
            },
        )
        _, s_list = _json_req(opener, f"{base}/api/sessions")
        assert len(s_list["sessions"]) == 1
        sess_1_id = s_list["sessions"][0]["session_id"]
        assert s_list["sessions"][0]["status"] == "online"

        # Repeated registration while online updates same session without duplicating
        _json_req(
            opener,
            f"{base}/api/register",
            "POST",
            {
                "url": "http://10.12.8.14:30000",
                "labels": {"cluster": "bj", "quant": "bf16"},
            },
        )
        _, s_list = _json_req(opener, f"{base}/api/sessions")
        assert len(s_list["sessions"]) == 1

        # 3. Service stops -> deregisters -> Session 1 moves to 'offline', kept in DB
        _json_req(opener, f"{base}/api/deregister", "POST", {"target": "server-0"})
        _, s_list = _json_req(opener, f"{base}/api/sessions")
        assert s_list["sessions"][0]["status"] == "offline"

        # 4. New service starts on SAME host:port with new flags -> creates Session 2!
        _json_req(
            opener,
            f"{base}/api/register",
            "POST",
            {
                "url": "http://10.12.8.14:30000",
                "labels": {"cluster": "bj", "quant": "nvfp4"},
                "server_info": {"server_args": {"tp_size": 8, "enable_cp_attn": True}},
            },
        )
        _, s_list = _json_req(opener, f"{base}/api/sessions")
        assert len(s_list["sessions"]) == 2
        sess_2_id = next(
            s["session_id"] for s in s_list["sessions"] if s["status"] == "online"
        )
        assert sess_2_id != sess_1_id

        # 5. Compare Session 1 vs Session 2 highlights exact flag/label diffs
        _, cmp_doc = _json_req(
            opener, f"{base}/api/compare?sessions={sess_1_id},{sess_2_id}"
        )
        diff_map = {
            d["key"]: (d["baseline"], d["candidate"]) for d in cmp_doc["config_diffs"]
        }
        assert diff_map["enable_cp_attn"] == (False, True)
        assert diff_map["quant"] == ("bf16", "nvfp4")
    finally:
        server.stop()


def test_end_to_end_bench_slo_logits_hidden_and_ingest(tmp_path):
    ref_backend = _MockInferenceBackend(logprob_shift=0.0, tp_size=8)
    cand_backend = _MockInferenceBackend(logprob_shift=0.002, tp_size=4)
    ref_backend.start()
    cand_backend.start()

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
    server = RegistryServer(registry, "127.0.0.1", 0)
    server.start()
    platform_url = f"http://127.0.0.1:{server.port}"
    opener = _opener_for_url(platform_url)

    try:
        # Register candidate backend
        _json_req(
            opener,
            f"{platform_url}/api/register",
            "POST",
            {"url": cand_backend.base_url, "labels": {"cluster": "test-gpu"}},
        )
        _, live = _json_req(opener, f"{platform_url}/api/monitor/live")
        assert len(live["targets"]) == 1
        assert live["targets"][0]["latest"]["kv_cache_pct"] == 45.0

        # Probe endpoint
        _, probed = _json_req(
            opener,
            f"{platform_url}/api/probe",
            "POST",
            {"base_url": cand_backend.base_url},
        )
        assert probed["server_info"]["engine"] == "sglang"
        assert probed["server_info"]["tp_size"] == 4
        assert probed["metrics_available"] is True

        # Submit a combined Suite job (eval_logits + eval_hidden_states + bench + slo)
        _, job = _json_req(
            opener,
            f"{platform_url}/api/jobs",
            "POST",
            {
                "target": "server-0",
                "session_name": "glm5-cand-suite",
                "job_type": "suite",
                "params": {
                    "steps": [
                        {
                            "type": "eval_logits",
                            "params": {
                                "ref_base_url": ref_backend.base_url,
                                "atol": 0.01,
                                "max_tokens": 1,
                            },
                        },
                        {
                            "type": "eval_hidden_states",
                            "params": {
                                "ref_base_url": ref_backend.base_url,
                                "atol": 0.01,
                            },
                        },
                        {
                            "type": "bench",
                            "params": {
                                "dataset": "random",
                                "input_len": 32,
                                "output_len": 8,
                                "num_requests": 4,
                                "num_warmup_requests": 1,
                                "max_concurrency": [1, 2],
                                "goodput": "ttft:5000 tpot:5000",
                            },
                        },
                        {
                            "type": "slo",
                            "params": {
                                "parameter": "max_concurrency",
                                "min": 1,
                                "max": 2,
                                "input_len": 32,
                                "output_len": 8,
                                "num_requests": 2,
                                "warmup_requests": 0,
                            },
                        },
                    ]
                },
            },
        )

        # Wait for suite job completion
        deadline = time.monotonic() + 15.0
        final_job = job
        while time.monotonic() < deadline:
            _, final_job = _json_req(opener, f"{platform_url}/api/jobs/{job['job_id']}")
            if final_job["status"] in {"succeeded", "failed", "cancelled"}:
                break
            time.sleep(0.15)

        assert final_job["status"] == "succeeded", final_job.get("logs_text")

        # Verify persisted session detail: 3 bench runs (c=1, c=2, slo) + 2 correctness runs
        _, detail = _json_req(
            opener, f"{platform_url}/api/sessions/{final_job['session_id']}"
        )
        assert len(detail["bench_runs"]) == 3
        bench_c1 = detail["bench_runs"][0]
        assert bench_c1["summary"]["successful_requests"] == 4
        assert bench_c1["telemetry"]["summary"]["kv_cache_peak_pct"] == 45.0

        assert len(detail["correctness_runs"]) == 2
        logits_eval = next(
            e for e in detail["correctness_runs"] if e["eval_type"] == "logits"
        )
        assert logits_eval["passed"] is True
        _, cases_doc = _json_req(
            opener, f"{platform_url}/api/evals/{logits_eval['eval_id']}/cases"
        )
        assert len(cases_doc["cases"]) == 1
        assert cases_doc["cases"][0]["ref_token"] == "Paris"

        # Also test CLI --report-to ingestion & `aib studio` alias
        rc = cli_main(
            [
                "eval-logits",
                "--base-urls",
                ref_backend.base_url,
                ref_backend.base_url,
                "--report-to",
                platform_url,
                "--no-color",
            ]
        )
        assert rc == 0
        _, all_sessions = _json_req(opener, f"{platform_url}/api/sessions")
        assert any(
            s["base_url"] == ref_backend.base_url for s in all_sessions["sessions"]
        )
        assert (
            cli_main(["studio", "--runtime-dir", str(tmp_path / "r2"), "--dry-run"])
            == 0
        )
    finally:
        server.stop()
        cand_backend.stop()
        ref_backend.stop()


def test_eval_dataset_job_and_sse_stream_and_session_pin(tmp_path, monkeypatch):
    from ai_infra_bench.correctness.eval_dataset.base import Eval

    class TinyMathEval(Eval):
        name = "tiny_math"

        def __init__(self, name="tiny_math", **_kwargs):
            self.name = name
            self.results = []
            self.rows = [{"q": "36 * 2", "a": 72}, {"q": "wrong case", "a": 99}]

        def get_payload_and_answer(self, override_payload=None):
            for r in self.rows:
                yield {"messages": [{"role": "user", "content": r["q"]}]}, r["a"]

        def _eval(self, response_content, answer, payload=None):
            msg = response_content["choices"][0]["message"]["content"]
            return str(answer) in msg

    monkeypatch.setattr(
        Eval,
        "create_from_name",
        classmethod(lambda cls, name, **kw: TinyMathEval(name)),
    )

    backend = _MockInferenceBackend()
    backend.start()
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
    server = RegistryServer(registry, "127.0.0.1", 0)
    server.start()
    platform_url = f"http://127.0.0.1:{server.port}"
    opener = _opener_for_url(platform_url)

    sse_events = []

    def _read_sse():
        with opener.open(f"{platform_url}/api/events", timeout=5) as resp:
            for _ in range(6):
                line = resp.readline().decode("utf-8")
                if not line:
                    break
                if line.startswith("event:"):
                    sse_events.append(line.strip())
                    if len(sse_events) >= 2:
                        break

    sse_thread = threading.Thread(target=_read_sse, daemon=True)
    sse_thread.start()

    try:
        _, job = _json_req(
            opener,
            f"{platform_url}/api/jobs",
            "POST",
            {
                "base_url": backend.base_url,
                "session_name": "eval-ds-session",
                "job_type": "eval_dataset",
                "params": {"evals": ["tiny_math"], "max_concurrency": 2, "repeat": 1},
            },
        )
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            _, cur = _json_req(opener, f"{platform_url}/api/jobs/{job['job_id']}")
            if cur["status"] in {"succeeded", "failed"}:
                break
            time.sleep(0.1)
        assert cur["status"] == "succeeded", cur.get("logs_text")

        sse_thread.join(timeout=3)
        assert any("job_updated" in e for e in sse_events)

        _, detail = _json_req(
            opener, f"{platform_url}/api/sessions/{job['session_id']}"
        )
        assert len(detail["correctness_runs"]) == 1
        ds_eval = detail["correctness_runs"][0]
        assert ds_eval["correct_rate"] == 0.5

        _, cases_doc = _json_req(
            opener, f"{platform_url}/api/evals/{ds_eval['eval_id']}/cases"
        )
        assert len(cases_doc["cases"]) == 2
        assert cases_doc["cases"][0]["thinking_snippet"] == "step by step"
        assert cases_doc["cases"][0]["answer_text"] == "#### 72"
        assert cases_doc["cases"][0]["is_right"] is True
        assert cases_doc["cases"][1]["is_right"] is False

        # Pin baseline & delete session
        _, patched = _json_req(
            opener,
            f"{platform_url}/api/sessions/{job['session_id']}",
            "PATCH",
            {"is_baseline": True, "name": "pinned-base"},
        )
        assert patched["is_baseline"] is True
        assert patched["name"] == "pinned-base"

        status, _ = _json_req(
            opener, f"{platform_url}/api/sessions/{job['session_id']}", "DELETE"
        )
        assert status == 200
    finally:
        server.stop()
        backend.stop()


# =============================================================================
# S01 – S12 Comprehensive Acceptance & Regression Tests
# =============================================================================


class _ConfigurableMockBackend:
    """Configurable OpenAI + SGLang mock backend for failure, slow, logits & hidden-state tests."""

    def __init__(
        self,
        *,
        status_code: int = 200,
        delay_s: float = 0.0,
        logprob_shift: float = 0.0,
        hidden_vec: list[float] | None = None,
        answer_text: str = "#### 72",
    ):
        self.status_code = status_code
        self.delay_s = delay_s
        self.logprob_shift = logprob_shift
        self.hidden_vec = hidden_vec or [1.0, 2.0, 3.0]
        self.answer_text = answer_text
        self.request_count = 0
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self.port = self.server.server_port
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5)

    def _make_handler(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _send_json(self, payload, status: int = 200):
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/get_server_info":
                    self._send_json(
                        {
                            "version": "0.4.6",
                            "server_args": {
                                "served_model_name": "demo-model",
                                "tp_size": 4,
                            },
                        }
                    )
                    return
                if self.path == "/v1/models":
                    self._send_json(
                        {"data": [{"id": "demo-model", "owned_by": "sglang"}]}
                    )
                    return
                if self.path == "/metrics":
                    body = b"sglang:token_usage 0.2\nsglang:num_running_reqs 1\n"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = (
                    json.loads(self.rfile.read(length).decode("utf-8"))
                    if length
                    else {}
                )
                if self.path == "/flush_cache":
                    self._send_json({"status": "flushed"})
                    return
                outer.request_count += 1
                if outer.delay_s > 0:
                    time.sleep(outer.delay_s)
                if outer.status_code != 200:
                    self._send_json(
                        {"error": "service unavailable"}, status=outer.status_code
                    )
                    return
                if body.get("stream"):
                    chunks = [
                        {
                            "choices": [
                                {"delta": {"content": "Hi"}, "finish_reason": None}
                            ]
                        },
                        {
                            "choices": [
                                {"delta": {"content": "!"}, "finish_reason": "stop"}
                            ],
                            "usage": {"prompt_tokens": 16, "completion_tokens": 4},
                        },
                    ]
                    sse_bytes = (
                        "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode(
                            "utf-8"
                        )
                        + b"data: [DONE]\n\n"
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(sse_bytes)))
                    self.end_headers()
                    self.wfile.write(sse_bytes)
                    return

                lp = -0.05 + outer.logprob_shift
                self._send_json(
                    {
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
                                            "token": "Paris",
                                            "logprob": lp,
                                            "top_logprobs": [
                                                {"token": "Paris", "logprob": lp},
                                                {"token": "Lyon", "logprob": -3.2},
                                            ],
                                        }
                                    ]
                                },
                                "hidden_states": [outer.hidden_vec],
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 4},
                    }
                )

            def log_message(self, *_args):
                return None

        return Handler


def _make_server(tmp_path, *, auth_tokens=None):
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
    server = RegistryServer(registry, "127.0.0.1", 0, auth_tokens=auth_tokens)
    server.start()
    return server, f"http://127.0.0.1:{server.port}"


def _http_json(opener, url: str, method: str = "GET", payload=None, headers=None):
    import urllib.error

    req_headers = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
        req_headers["Content-Length"] = str(len(data))
    elif method == "POST":
        data = b""
        req_headers["Content-Length"] = "0"
    req = urllib.request.Request(url, data=data, method=method, headers=req_headers)
    try:
        with opener.open(req, timeout=8) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except ValueError:
            return exc.code, {"raw": raw}


def _wait_terminal(
    opener, base_url: str, job_id: str, timeout: float = 15.0, headers=None
):
    deadline = time.monotonic() + timeout
    cur = None
    while time.monotonic() < deadline:
        st, cur = _http_json(
            opener,
            f"{base_url}/api/jobs/{job_id}?include_logs=true",
            headers=headers,
        )
        assert st == 200
        if cur["status"] in {"succeeded", "failed", "cancelled"}:
            return cur
        time.sleep(0.08)
    raise AssertionError(f"Job {job_id} timed out in state {cur}")


def _seed_bench(
    store,
    session_id: str,
    *,
    job_id: str | None = None,
    model: str = "demo-model",
    dataset: str = "random",
    input_len: int = 1024,
    output_len: int = 256,
    max_concurrency: int | None = 8,
    qps: float | None = None,
    round_num: int = 1,
    workload_name: str = "short",
    output_throughput_tps: float = 1000.0,
    request_throughput_rps: float = 4.0,
    ttft_p95_ms: float = 100.0,
    tpot_p95_ms: float = 20.0,
    latency_p95_ms: float = 500.0,
    completed: int = 24,
    failed: int = 0,
    request_goodput_rps: float | None = None,
    seed: int = 42,
    num_warmup_requests: int = 0,
    disable_flush_cache: bool = True,
    random_range_ratio: float = 1.0,
    cache_ratio: float = 0.0,
    burstiness: float = 1.0,
    config_snapshot_override: dict | None = None,
):
    cfg_snap = (
        dict(config_snapshot_override)
        if config_snapshot_override is not None
        else {
            "model": model,
            "dataset": dataset,
            "input_len": input_len,
            "output_len": output_len,
            "workload_name": workload_name,
            "num_requests": completed + failed,
            "seed": seed,
            "num_warmup_requests": num_warmup_requests,
            "disable_flush_cache": disable_flush_cache,
            "random_range_ratio": random_range_ratio,
            "cache_ratio": cache_ratio,
            "burstiness": burstiness if qps is not None else None,
            "payload_digest": None,
            "override_payload_digest": None,
        }
    )
    return store.add_bench_run(
        session_id=session_id,
        job_id=job_id,
        workload=workload_name,
        round_num=round_num,
        config_snapshot=cfg_snap,
        yaml_record={
            "mode": "qps" if qps is not None else "concurrency",
            "max_concurrency": max_concurrency,
            "request_rate": qps,
            "summary": {
                "output_throughput_tps": output_throughput_tps,
                "request_throughput_rps": request_throughput_rps,
                "total_requests": completed + failed,
                "successful_requests": completed,
                "failed_requests": failed,
                "request_goodput_rps": request_goodput_rps,
            },
            "metrics": {
                "ttft_ms": {"p95": ttft_p95_ms},
                "tpot_ms": {"p95": tpot_p95_ms},
                "latency_ms": {"p95": latency_p95_ms},
            },
        },
    )


def test_s01_version_separation_legacy_migration_failures_cancel_and_concurrency(
    tmp_path, monkeypatch
):
    """S01: Same URL across revisions, legacy DB migration, all-503 failure, logits failed pass vs job succeeded, unruled dataset passed=None, concurrent backends, terminal cancel 409, suite step preservation."""
    import sqlite3

    from ai_infra_bench.correctness.eval_dataset import main as eval_main
    from ai_infra_bench.monitor.storage import PlatformStore

    # 1. Legacy SQLite migration: correctness_runs.passed NOT NULL -> nullable, missing revision -> None
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(legacy_db)
    conn.executescript(
        """
        CREATE TABLE service_sessions (
            session_id TEXT PRIMARY KEY,
            target_label TEXT,
            name TEXT NOT NULL,
            base_url TEXT NOT NULL,
            metrics_url TEXT,
            mode TEXT NOT NULL DEFAULT 'pull',
            status TEXT NOT NULL DEFAULT 'online',
            is_baseline INTEGER NOT NULL DEFAULT 0,
            labels_json TEXT NOT NULL DEFAULT '{}',
            server_info_json TEXT NOT NULL DEFAULT '{}',
            hardware_info_json TEXT NOT NULL DEFAULT '{}',
            notes TEXT NOT NULL DEFAULT '',
            started_at REAL NOT NULL,
            last_seen_at REAL NOT NULL,
            stopped_at REAL
        );
        CREATE TABLE correctness_runs (
            eval_id TEXT PRIMARY KEY,
            job_id TEXT,
            session_id TEXT NOT NULL,
            eval_type TEXT NOT NULL,
            suite_name TEXT NOT NULL,
            passed INTEGER NOT NULL DEFAULT 1,
            correct_rate REAL,
            wrong_rate REAL,
            failed_rate REAL,
            truncated_rate REAL,
            ref_base_url TEXT,
            summary_json TEXT NOT NULL DEFAULT '{}',
            cases_file TEXT,
            t_start REAL NOT NULL,
            t_end REAL NOT NULL,
            created_at REAL NOT NULL
        );
        INSERT INTO service_sessions (session_id, name, base_url, started_at, last_seen_at)
        VALUES ('sess_legacy', 'legacy-svc', 'http://127.0.0.1:30000', 100.0, 100.0);
        """
    )
    conn.commit()
    conn.close()

    migrated = PlatformStore(legacy_db)
    try:
        legacy_sess = migrated.get_session("sess_legacy")
        assert legacy_sess is not None
        assert legacy_sess["revision"] is None
        # Now inserting passed=None must succeed after migration!
        ev = migrated.add_correctness_run(
            session_id="sess_legacy",
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            correct_rate=0.5,
            summary={"total_cases": 2, "correct_cases": 1},
        )
        assert ev["passed"] is None
        fetched_ev = migrated.get_correctness_run(ev["eval_id"])
        assert fetched_ev is not None and fetched_ev["passed"] is None
    finally:
        migrated.close()

    # 2. Live RegistryServer tests
    server, base = _make_server(tmp_path)
    opener = _opener_for_url(base)
    ok_a = _ConfigurableMockBackend(logprob_shift=0.0)
    ok_b = _ConfigurableMockBackend(logprob_shift=0.5)
    bad_503 = _ConfigurableMockBackend(status_code=503)
    slow_backend = _ConfigurableMockBackend(delay_s=0.25)
    for b in (ok_a, ok_b, bad_503, slow_backend):
        b.start()

    # Patch tiny dataset for eval_dataset tests (same pattern as Eval.create_from_name)
    from ai_infra_bench.correctness.eval_dataset.base import Eval

    class _MiniEval(Eval):
        name = "tiny_s01"

        def __init__(self, name="tiny_s01", **_kwargs):
            self.name = name
            self.results = []
            self.rows = [{"q": "q1", "a": 72}, {"q": "q2", "a": 99}]

        def get_payload_and_answer(self, override_payload=None):
            for r in self.rows:
                yield {"messages": [{"role": "user", "content": r["q"]}]}, r["a"]

        def _eval(self, response_content, answer, payload=None):
            msg = response_content["choices"][0]["message"]["content"]
            return str(answer) in msg

    monkeypatch.setattr(
        Eval,
        "create_from_name",
        classmethod(lambda cls, name, **kw: _MiniEval(name)),
    )

    try:
        # Same URL deploying rev-a then rev-b must NOT mix sessions!
        st, r1 = _http_json(
            opener,
            f"{base}/api/register",
            "POST",
            {
                "url": ok_a.base_url,
                "target": "shared-host",
                "model": "demo-model",
                "revision": "rev-a",
            },
        )
        assert st == 200
        sess_a = r1["sessions"][0]["session_id"]

        st, r2 = _http_json(
            opener,
            f"{base}/api/register",
            "POST",
            {
                "url": ok_a.base_url,
                "target": "shared-host",
                "model": "demo-model",
                "revision": "rev-b",
            },
        )
        assert st == 200
        sess_b = r2["sessions"][0]["session_id"]
        assert sess_a != sess_b

        # All-503 bench job -> job status=failed, run status=error
        st, fail_job = _http_json(
            opener,
            f"{base}/api/jobs",
            "POST",
            {
                "base_url": bad_503.base_url,
                "job_type": "bench",
                "params": {
                    "model": "demo-model",
                    "dataset": "random",
                    "input_len": 16,
                    "output_len": 4,
                    "num_requests": 2,
                    "num_warmup_requests": 0,
                    "disable_flush_cache": True,
                    "max_concurrency": [1],
                },
            },
        )
        assert st == 200
        done_fail = _wait_terminal(opener, base, fail_job["job_id"])
        assert done_fail["status"] == "failed"
        assert done_fail["run_ids"]
        st, fail_run = _http_json(opener, f"{base}/api/runs/{done_fail['run_ids'][0]}")
        assert st == 200
        assert fail_run["status"] == "error"
        assert fail_run["summary"]["successful_requests"] == 0
        assert fail_run["summary"]["failed_requests"] == 2

        # Numerical out-of-tolerance logits -> job status=succeeded, result_passed=False!
        st, logits_job = _http_json(
            opener,
            f"{base}/api/jobs",
            "POST",
            {
                "base_url": ok_b.base_url,
                "job_type": "eval_logits",
                "params": {
                    "model": "demo-model",
                    "ref_base_url": ok_a.base_url,
                    "max_tokens": 1,
                    "top_logprobs": 2,
                    "atol": 0.01,
                    "rtol": 0.0,
                },
            },
        )
        assert st == 200
        done_logits = _wait_terminal(opener, base, logits_job["job_id"])
        assert done_logits["status"] == "succeeded", done_logits.get("logs_text")
        assert done_logits["result_status"] == "ok"
        assert done_logits["result_passed"] is False
        st, logits_ev = _http_json(
            opener, f"{base}/api/evals/{done_logits['eval_ids'][0]}"
        )
        assert st == 200 and logits_ev["passed"] is False

        # Dataset eval without rules -> passed is None (NOT True), plus two concurrent backends don't cross-talk
        st, ds_j1 = _http_json(
            opener,
            f"{base}/api/jobs",
            "POST",
            {
                "base_url": ok_a.base_url,
                "job_type": "eval_dataset",
                "params": {"evals": ["tiny_s01"], "max_concurrency": 2, "repeat": 1},
            },
        )
        st2, ds_j2 = _http_json(
            opener,
            f"{base}/api/jobs",
            "POST",
            {
                "base_url": ok_b.base_url,
                "job_type": "eval_dataset",
                "params": {"evals": ["tiny_s01"], "max_concurrency": 2, "repeat": 1},
            },
        )
        assert st == 200 and st2 == 200
        d1 = _wait_terminal(opener, base, ds_j1["job_id"])
        d2 = _wait_terminal(opener, base, ds_j2["job_id"])
        assert d1["status"] == "succeeded" and d2["status"] == "succeeded"
        assert d1["result_passed"] is None
        st, ev1 = _http_json(opener, f"{base}/api/evals/{d1['eval_ids'][0]}")
        assert st == 200 and ev1["passed"] is None

        # Cancelling a terminal job returns 409 and preserves terminal state!
        st, c_err = _http_json(opener, f"{base}/api/jobs/{d1['job_id']}/cancel", "POST")
        assert st == 409
        assert c_err["code"] == "job_already_terminal"
        st, recheck = _http_json(
            opener, f"{base}/api/jobs/{d1['job_id']}?include_logs=false"
        )
        assert recheck["status"] == "succeeded"

        # Cancelling a slow running/queued job transitions to cancelled, and repeat cancel is idempotent (200)
        st, slow_j = _http_json(
            opener,
            f"{base}/api/jobs",
            "POST",
            {
                "base_url": slow_backend.base_url,
                "job_type": "bench",
                "params": {
                    "model": "demo-model",
                    "dataset": "random",
                    "input_len": 16,
                    "output_len": 4,
                    "num_requests": 40,
                    "num_warmup_requests": 0,
                    "disable_flush_cache": True,
                    "max_concurrency": [1, 2],
                },
            },
        )
        assert st == 200
        st, c1 = _http_json(
            opener, f"{base}/api/jobs/{slow_j['job_id']}/cancel", "POST"
        )
        assert st == 200
        assert c1["status"] == "cancelled"
        done_cancel = _wait_terminal(opener, base, slow_j["job_id"])
        assert done_cancel["status"] == "cancelled"
        # Repeat cancel is idempotent 200
        st, c2 = _http_json(
            opener, f"{base}/api/jobs/{slow_j['job_id']}/cancel", "POST"
        )
        assert st == 200 and c2["status"] == "cancelled"

        # Suite job where step 1 succeeds and step 2 fails -> step 1 results preserved!
        st, suite_j = _http_json(
            opener,
            f"{base}/api/jobs",
            "POST",
            {
                "base_url": ok_a.base_url,
                "job_type": "suite",
                "params": {
                    "steps": [
                        {
                            "type": "bench",
                            "params": {
                                "model": "demo-model",
                                "dataset": "random",
                                "input_len": 16,
                                "output_len": 4,
                                "num_requests": 2,
                                "num_warmup_requests": 0,
                                "disable_flush_cache": True,
                                "max_concurrency": [1],
                            },
                        },
                        {
                            "type": "eval_logits",
                            "params": {
                                "model": "demo-model",
                                "ref_base_url": "http://127.0.0.1:1",  # unreachable
                                "max_tokens": 1,
                                "top_logprobs": 2,
                            },
                        },
                    ]
                },
            },
        )
        assert st == 200
        done_suite = _wait_terminal(opener, base, suite_j["job_id"])
        assert done_suite["status"] == "failed"
        assert len(done_suite["run_ids"]) == 1  # step 1 preserved!
        suite_steps = done_suite["progress"]["steps"]
        assert len(suite_steps) == 2
        assert suite_steps[0]["status"] == "succeeded"
        assert suite_steps[1]["status"] == "failed"
    finally:
        server.stop()
        for b in (ok_a, ok_b, bad_503, slow_backend):
            b.stop()


def test_s02_pagination_direct_reads_secret_redaction_and_scoped_auth(tmp_path):
    """S02: Cursor pagination over 201 sessions & 51 jobs, direct run/eval reads, zero secret leaks (API/DB/logs/SSE), and optional scoped auth."""
    server, base = _make_server(
        tmp_path,
        auth_tokens={"read": "tok-read", "execute": "tok-exec", "admin": "tok-admin"},
    )
    opener = _opener_for_url(base)
    backend = _ConfigurableMockBackend()
    backend.start()

    h_read = {"Authorization": "Bearer tok-read"}
    h_exec = {"Authorization": "Bearer tok-exec"}
    h_admin = {"Authorization": "Bearer tok-admin"}

    try:
        # 1. Scoped auth enforcement
        st, err = _http_json(opener, f"{base}/api/sessions")
        assert st == 401 and err["code"] == "unauthorized"

        # /api/platform/info remains discoverable without token
        st, info = _http_json(opener, f"{base}/api/platform/info")
        assert st == 200
        assert info["api_version"] == "1.0"
        assert info["capabilities"]["auth_enabled"] is True

        # Read token allows GET & validate, rejects execute/admin
        st, _ = _http_json(opener, f"{base}/api/sessions", headers=h_read)
        assert st == 200
        st, _ = _http_json(
            opener,
            f"{base}/api/jobs/validate",
            "POST",
            {
                "job_type": "bench",
                "params": {
                    "dataset": "random",
                    "num_requests": 2,
                    "max_concurrency": [1],
                },
            },
            headers=h_read,
        )
        assert st == 200
        st, _ = _http_json(
            opener,
            f"{base}/api/jobs",
            "POST",
            {
                "base_url": backend.base_url,
                "job_type": "bench",
                "params": {"dataset": "random", "num_requests": 2},
            },
            headers=h_read,
        )
        assert st == 401

        # 2. Seed 201 sessions & 51 jobs directly in store and verify cursor pagination without duplicates/omissions
        seeded_sids = []
        for idx in range(201):
            s = server.store.upsert_online_session(
                base_url=f"http://10.0.0.{idx % 200 + 1}:{30000 + idx}",
                mode="external",
                name=f"sess-{idx:03d}",
                model="m-alpha" if idx % 2 == 0 else "m-beta",
                revision="rev-1" if idx < 100 else "rev-2",
                force_new=True,
            )
            seeded_sids.append(s["session_id"])

        for idx in range(51):
            server.store.create_job(
                seeded_sids[0],
                "bench",
                {"num_requests": idx + 1, "max_concurrency": [1]},
            )

        # Paginate all 201 sessions (limit=50 -> 5 pages)
        seen_sids: list[str] = []
        cursor = None
        pages = 0
        while True:
            q = f"?limit=50&view=summary" + (f"&cursor={cursor}" if cursor else "")
            st, page = _http_json(opener, f"{base}/api/sessions{q}", headers=h_read)
            assert st == 200
            pages += 1
            seen_sids.extend(s["session_id"] for s in page["sessions"])
            if not page["has_more"]:
                break
            cursor = page["next_cursor"]
        assert pages == 5
        assert len(seen_sids) == 201
        assert len(set(seen_sids)) == 201
        assert set(seen_sids) == set(seeded_sids)

        # Filter by model + revision
        st, filt = _http_json(
            opener,
            f"{base}/api/sessions?model=m-alpha&revision=rev-1&limit=200",
            headers=h_read,
        )
        assert st == 200
        assert len(filt["sessions"]) == 50
        assert all(
            s["model"] == "m-alpha" and s["revision"] == "rev-1"
            for s in filt["sessions"]
        )

        # Paginate all 51 jobs (limit=20 -> 3 pages) and ensure logs_text omitted by default
        seen_jids: list[str] = []
        cursor = None
        while True:
            q = f"?limit=20" + (f"&cursor={cursor}" if cursor else "")
            st, page = _http_json(opener, f"{base}/api/jobs{q}", headers=h_read)
            assert st == 200
            for j in page["jobs"]:
                assert "logs_text" not in j
                seen_jids.append(j["job_id"])
            if not page["has_more"]:
                break
            cursor = page["next_cursor"]
        assert len(seen_jids) == 51 and len(set(seen_jids)) == 51

        # Unknown IDs -> 404 with code/field; invalid limit -> 400 with code/field
        for path, code in [
            ("/api/sessions/sess_missing", "session_not_found"),
            ("/api/jobs/job_missing", "job_not_found"),
            ("/api/runs/run_missing", "run_not_found"),
            ("/api/evals/eval_missing", "eval_not_found"),
        ]:
            st, err = _http_json(opener, f"{base}{path}", headers=h_read)
            assert st == 404 and err["code"] == code and err.get("field")

        st, err = _http_json(opener, f"{base}/api/sessions?limit=0", headers=h_read)
        assert st == 400 and err["code"] == "invalid_limit" and err["field"] == "limit"

        # 3. Secret redaction across nested suite params, API responses, SQLite file, logs, and SSE
        fake_secret = "sk-secret-test-9999"
        sse_chunks: list[str] = []

        def _capture_sse():
            req = urllib.request.Request(f"{base}/api/events", headers=h_read)
            try:
                with opener.open(req, timeout=8) as resp:
                    for _ in range(12):
                        line = resp.readline().decode("utf-8", errors="ignore")
                        if not line:
                            break
                        sse_chunks.append(line)
                        if '"succeeded"' in line:
                            break
            except Exception:
                pass

        sse_t = threading.Thread(target=_capture_sse, daemon=True)
        sse_t.start()
        time.sleep(0.15)

        st, sec_job = _http_json(
            opener,
            f"{base}/api/jobs",
            "POST",
            {
                "base_url": backend.base_url,
                "job_type": "suite",
                "params": {
                    "api_key": fake_secret,
                    "steps": [
                        {
                            "type": "bench",
                            "params": {
                                "model": "demo-model",
                                "dataset": "random",
                                "input_len": 16,
                                "output_len": 4,
                                "num_requests": 2,
                                "num_warmup_requests": 0,
                                "disable_flush_cache": True,
                                "max_concurrency": [1],
                                "api_key": fake_secret,
                                "override_payload": {
                                    "authorization": f"Bearer {fake_secret}"
                                },
                            },
                        }
                    ],
                },
            },
            headers=h_exec,
        )
        assert st == 200
        assert fake_secret not in json.dumps(sec_job)

        done_sec = _wait_terminal(opener, base, sec_job["job_id"], headers=h_read)
        assert done_sec["status"] == "succeeded", done_sec.get("logs_text")
        assert fake_secret not in json.dumps(done_sec)

        # Direct run read & session detail must not leak secret
        st, run_doc = _http_json(
            opener, f"{base}/api/runs/{done_sec['run_ids'][0]}", headers=h_read
        )
        assert st == 200 and fake_secret not in json.dumps(run_doc)
        st, sess_doc = _http_json(
            opener, f"{base}/api/sessions/{done_sec['session_id']}", headers=h_read
        )
        assert st == 200 and fake_secret not in json.dumps(sess_doc)

        sse_t.join(timeout=3)
        assert fake_secret not in "".join(sse_chunks)

        # Exec token cannot delete session; Admin token can
        st, _ = _http_json(
            opener, f"{base}/api/sessions/{seeded_sids[-1]}", "DELETE", headers=h_exec
        )
        assert st == 401
        st, _ = _http_json(
            opener, f"{base}/api/sessions/{seeded_sids[-1]}", "DELETE", headers=h_admin
        )
        assert st == 200

        # Raw SQLite file on disk must contain ZERO occurrences of fake_secret!
        db_bytes = server.store.db_path.read_bytes()
        assert fake_secret.encode("utf-8") not in db_bytes
    finally:
        server.stop()
        backend.stop()


def test_s03_deterministic_compare_pairing_median_and_edge_cases(tmp_path):
    """S03: Strict load-point pairing, order-independent median, +12%/-20% fixture, zero baseline, 404 missing baseline, incomparable, goodput unconfigured, multi-submission ambiguity, rules."""
    server, base = _make_server(tmp_path)
    opener = _opener_for_url(base)
    try:
        sa = server.store.upsert_online_session(
            base_url="http://10.0.1.1:30000",
            mode="external",
            name="rev-a",
            model="demo-model",
            revision="rev-a",
            force_new=True,
        )["session_id"]
        sb = server.store.upsert_online_session(
            base_url="http://10.0.1.2:30000",
            mode="external",
            name="rev-b",
            model="demo-model",
            revision="rev-b",
            force_new=True,
        )["session_id"]
        sc = server.store.upsert_online_session(
            base_url="http://10.0.1.3:30000",
            mode="external",
            name="rev-c",
            model="demo-model",
            revision="rev-c",
            force_new=True,
        )["session_id"]
        job_a1 = server.store.create_job(sa, "bench", {"max_concurrency": [8]})[
            "job_id"
        ]
        job_b1 = server.store.create_job(sb, "bench", {"max_concurrency": [8]})[
            "job_id"
        ]
        job_c1 = server.store.create_job(sc, "bench", {"max_concurrency": [1]})[
            "job_id"
        ]

        # 3 rounds with shuffled values [30, 10, 20] -> median must be 20.0!
        # Throughput: baseline 1000 -> candidate 1120 (+12%); TTFT P95: 100 -> 120 (+20%)
        for rnd, (btp, bttft, btpot) in enumerate(
            [(1050.0, 110.0, 30.0), (950.0, 90.0, 10.0), (1000.0, 100.0, 20.0)], start=1
        ):
            _seed_bench(
                server.store,
                sa,
                job_id=job_a1,
                input_len=1024,
                output_len=256,
                max_concurrency=8,
                round_num=rnd,
                workload_name="short",
                output_throughput_tps=btp,
                ttft_p95_ms=bttft,
                tpot_p95_ms=btpot,
            )
        for rnd, (ctp, cttft, ctpot) in enumerate(
            [(1120.0, 120.0, 20.0), (1180.0, 125.0, 30.0), (1060.0, 115.0, 10.0)],
            start=1,
        ):
            _seed_bench(
                server.store,
                sb,
                job_id=job_b1,
                input_len=1024,
                output_len=256,
                max_concurrency=8,
                round_num=rnd,
                workload_name="short",
                output_throughput_tps=ctp,
                ttft_p95_ms=cttft,
                tpot_p95_ms=ctpot,
            )

        # Also add mismatched points: same concurrency with different input_len, and same QPS with different max_concurrency
        _seed_bench(
            server.store,
            sa,
            job_id=job_a1,
            input_len=2048,
            output_len=256,
            max_concurrency=8,
            workload_name="long",
            output_throughput_tps=500.0,
            ttft_p95_ms=200.0,
            completed=10,
        )
        _seed_bench(
            server.store,
            sb,
            job_id=job_b1,
            input_len=4096,
            output_len=256,
            max_concurrency=8,
            workload_name="long",
            output_throughput_tps=400.0,
            ttft_p95_ms=300.0,
            completed=10,
        )
        _seed_bench(
            server.store,
            sa,
            job_id=job_a1,
            input_len=128,
            output_len=64,
            max_concurrency=4,
            qps=2.0,
            workload_name="qps_w",
            output_throughput_tps=100.0,
            ttft_p95_ms=0.0,
            completed=10,
        )
        _seed_bench(
            server.store,
            sb,
            job_id=job_b1,
            input_len=128,
            output_len=64,
            max_concurrency=8,
            qps=2.0,
            workload_name="qps_w",
            output_throughput_tps=120.0,
            ttft_p95_ms=50.0,
            completed=10,
        )

        # Zero-baseline test point (identical load key, baseline ttft=0 -> delta_pct=None, absolute delta=15)
        _seed_bench(
            server.store,
            sa,
            job_id=job_a1,
            input_len=64,
            output_len=16,
            max_concurrency=1,
            workload_name="zero_w",
            output_throughput_tps=100.0,
            ttft_p95_ms=0.0,
            completed=10,
        )
        _seed_bench(
            server.store,
            sb,
            job_id=job_b1,
            input_len=64,
            output_len=16,
            max_concurrency=1,
            workload_name="zero_w",
            output_throughput_tps=100.0,
            ttft_p95_ms=15.0,
            completed=10,
        )

        # 1. Compare summary (2 matched + 4 unmatched -> incomplete/2 even without rules, while still showing metrics!)
        st, cmp = _http_json(
            opener, f"{base}/api/compare?sessions={sa},{sb}&view=summary&stat=p95"
        )
        assert st == 200
        assert cmp["status"] == "incomplete"
        assert cmp["verdict"] == "incomplete"
        assert cmp["exit_code"] == 2
        assert cmp["passed"] is None
        assert cmp["incomparable_reason"]
        assert cmp["ui_path"] == f"/studio?view=compare&base={sa}&candidate={sb}"
        assert len(cmp["matched"]) == 2
        assert (
            len(cmp["unmatched"]) == 4
        )  # input_len mismatch (2) + qps max_concurrency mismatch (2)

        # 1b. With rules on the unscoped 2-matched + 4-unmatched pair: still incomplete/2, yet triggered_rules are reported!
        st, cmp_ruled_unscoped = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa},{sb}&view=summary&stat=p95&max_ttft_increase_pct=15",
        )
        assert st == 200
        assert cmp_ruled_unscoped["verdict"] == "incomplete"
        assert cmp_ruled_unscoped["exit_code"] == 2
        assert cmp_ruled_unscoped["passed"] is None
        assert any(
            v["rule"] == "max_ttft_increase_pct"
            for v in cmp_ruled_unscoped["triggered_rules"]
        )

        short_row = next(r for r in cmp["matched"] if r["max_concurrency"] == 8)
        assert short_row["rounds"] == 3
        assert short_row["output_throughput_tps"]["baseline"] == 1000.0
        assert short_row["output_throughput_tps"]["candidate"] == 1120.0
        assert short_row["output_throughput_tps"]["delta_pct"] == 12.0
        assert short_row["ttft_p95_ms"]["baseline"] == 100.0
        assert short_row["ttft_p95_ms"]["candidate"] == 120.0
        assert short_row["ttft_p95_ms"]["delta_pct"] == 20.0
        assert short_row["tpot_p95_ms"]["baseline"] == 20.0
        assert short_row["tpot_p95_ms"]["candidate"] == 20.0
        assert short_row["goodput_rps"]["configured"] is False
        assert short_row["goodput_rps"]["baseline"] is None

        zero_row = next(r for r in cmp["matched"] if r["max_concurrency"] == 1)
        assert zero_row["ttft_p95_ms"]["baseline"] == 0.0
        assert zero_row["ttft_p95_ms"]["candidate"] == 15.0
        assert zero_row["ttft_p95_ms"]["delta"] == 15.0
        assert zero_row["ttft_p95_ms"]["delta_pct"] is None

        # 2a. Scoped to matched workload 'short' with NO rules -> observed/0
        st, scoped_obs = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa},{sb}&view=summary&stat=p95&workload=short",
        )
        assert st == 200
        assert scoped_obs["status"] == "ok"
        assert scoped_obs["verdict"] == "observed"
        assert scoped_obs["exit_code"] == 0
        assert scoped_obs["passed"] is None
        assert len(scoped_obs["matched"]) == 1 and len(scoped_obs["unmatched"]) == 0

        # 2b. Scoped to matched workload 'short' with passing rule -> pass/0
        st, scoped_pass = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa},{sb}&view=summary&stat=p95&workload=short&max_ttft_increase_pct=20",
        )
        assert st == 200
        assert scoped_pass["status"] == "ok"
        assert scoped_pass["verdict"] == "pass"
        assert scoped_pass["exit_code"] == 0
        assert scoped_pass["passed"] is True

        # 2c. Scoped to matched workload 'short' with failing rule -> fail/1 (HTTP 200), matching JSON & HTML exports!
        st, ruled = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa},{sb}&view=summary&stat=p95&workload=short&max_ttft_increase_pct=15",
        )
        assert st == 200
        assert ruled["status"] == "ok"
        assert ruled["verdict"] == "fail"
        assert ruled["exit_code"] == 1
        assert ruled["passed"] is False
        assert any(
            v["rule"] == "max_ttft_increase_pct" for v in ruled["triggered_rules"]
        )

        st_ej, exp_j = _http_json(
            opener,
            f"{base}/api/compare/export?sessions={sa},{sb}&format=json&stat=p95&workload=short&max_ttft_increase_pct=15",
        )
        assert st_ej == 200
        assert exp_j["verdict"] == ruled["verdict"] == "fail"
        assert exp_j["exit_code"] == ruled["exit_code"] == 1
        assert exp_j["workload"] == "short"
        with opener.open(
            f"{base}/api/compare/export?sessions={sa},{sb}&format=html&stat=p95&workload=short&max_ttft_increase_pct=15",
            timeout=5,
        ) as resp_eh:
            exp_html = resp_eh.read().decode("utf-8")
        assert "未通过 (fail)" in exp_html
        assert "short" in exp_html

        # 2d. Legacy/incomplete metadata in config_snapshot -> unknown_conditions surfaced, incomplete/2
        sd_leg = server.store.upsert_online_session(
            base_url="http://10.0.1.4:30000",
            mode="external",
            name="leg-a",
            model="demo-model",
            force_new=True,
        )["session_id"]
        se_leg = server.store.upsert_online_session(
            base_url="http://10.0.1.5:30000",
            mode="external",
            name="leg-b",
            model="demo-model",
            force_new=True,
        )["session_id"]
        _seed_bench(
            server.store,
            sd_leg,
            config_snapshot_override={},
            output_throughput_tps=100.0,
        )
        _seed_bench(
            server.store,
            se_leg,
            config_snapshot_override={},
            output_throughput_tps=105.0,
        )
        st_leg, doc_leg = _http_json(
            opener,
            f"{base}/api/compare?sessions={sd_leg},{se_leg}&view=summary&max_throughput_drop_pct=5",
        )
        assert st_leg == 200
        assert doc_leg["verdict"] == "incomplete"
        assert doc_leg["exit_code"] == 2
        assert doc_leg["passed"] is None
        assert len(doc_leg["matched"]) == 1
        assert doc_leg["matched"][0]["comparable"] is False
        assert doc_leg["matched"][0]["unknown_conditions"]
        assert doc_leg["incomparable_reason"]

        # 3. Missing baseline returns 404 (never promotes candidate to baseline!)
        st, err = _http_json(
            opener, f"{base}/api/compare?sessions=sess_missing,{sb}&view=summary"
        )
        assert st == 404
        assert err["code"] == "session_not_found"
        assert err["field"] == "sessions[0]"

        # 4. Incomparable sessions (0 matched load points) -> HTTP 200, status="incomparable", passed=None
        _seed_bench(
            server.store,
            sc,
            job_id=job_c1,
            input_len=9999,
            output_len=16,
            max_concurrency=1,
            workload_name="other_w",
            output_throughput_tps=50.0,
            ttft_p95_ms=500.0,
            completed=5,
        )
        st, inc = _http_json(
            opener, f"{base}/api/compare?sessions={sa},{sc}&view=summary"
        )
        assert st == 200
        assert inc["status"] == "incomparable"
        assert inc["passed"] is None
        assert len(inc["matched"]) == 0 and len(inc["unmatched"]) >= 2

        # 5. Multi-submission ambiguity & explicit candidate_job_id selection
        job_b2 = server.store.create_job(sb, "bench", {"max_concurrency": [8]})[
            "job_id"
        ]
        _seed_bench(
            server.store,
            sb,
            job_id=job_b2,
            input_len=1024,
            output_len=256,
            max_concurrency=8,
            workload_name="short",
            output_throughput_tps=2000.0,
            ttft_p95_ms=80.0,
            completed=24,
        )
        st, amb = _http_json(
            opener, f"{base}/api/compare?sessions={sa},{sb}&view=summary"
        )
        assert st == 200
        assert len(amb["ambiguities"]) >= 1
        st, sel = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa},{sb}&view=summary&candidate_job_id={job_b2}",
        )
        assert st == 200
        row_b2 = next(r for r in sel["matched"] if r["max_concurrency"] == 8)
        assert row_b2["output_throughput_tps"]["candidate"] == 2000.0
        # Unknown candidate_job_id returns 404
        st, jerr = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa},{sb}&view=summary&candidate_job_id=job_nonexistent",
        )
        assert st == 404 and jerr["code"] == "job_not_found"
    finally:
        server.stop()


def test_s05_correctness_drilldown_600_cases_and_numerical_checks(
    tmp_path, monkeypatch
):
    """S05: 90/100->89/100 (-1.0 pp, 2 regressed, 1 improved, shuffled order), 600 cases with only #551 regressed, logits ref_base_url warning, hidden states shape mismatch & missing numpy capability."""
    import importlib.util

    server, base = _make_server(tmp_path)
    opener = _opener_for_url(base)
    try:
        sa = server.store.upsert_online_session(
            base_url="http://10.0.2.1:30000",
            mode="external",
            name="rev-a",
            model="demo-model",
            revision="rev-a",
            force_new=True,
        )["session_id"]
        sb = server.store.upsert_online_session(
            base_url="http://10.0.2.2:30000",
            mode="external",
            name="rev-b",
            model="demo-model",
            revision="rev-b",
            force_new=True,
        )["session_id"]

        # 1. 100 cases: 90/100 -> 89/100 (-1.0 pp), 2 regressed (#0, #1), 1 improved (#90), 9 both_wrong (#91..#99)
        base_100 = [
            {
                "sample_id": f"gsm_{i:03d}",
                "round": 1,
                "question": f"Q{i}",
                "answer": str(i),
                "pred_answer": str(i) if i < 90 else "wrong",
                "is_right": i < 90,
            }
            for i in range(100)
        ]
        # Shuffled order for candidate!
        cand_100 = [
            {
                "sample_id": f"gsm_{i:03d}",
                "round": 1,
                "question": f"Q{i}",
                "answer": str(i),
                "pred_answer": str(i) if (2 <= i < 91) else "wrong",
                "is_right": 2 <= i < 91,
            }
            for i in reversed(range(100))
        ]
        ev_a = server.store.add_correctness_run(
            session_id=sa,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            correct_rate=0.90,
            summary={"total_cases": 100, "correct_cases": 90},
            cases=base_100,
        )
        ev_b = server.store.add_correctness_run(
            session_id=sb,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            correct_rate=0.89,
            summary={"total_cases": 100, "correct_cases": 89},
            cases=cand_100,
        )

        # Also add logits with DIFFERENT ref_base_url -> ref mismatch warning!
        server.store.add_correctness_run(
            session_id=sa,
            eval_type="logits",
            suite_name="logits_probe",
            ref_base_url="http://ref-a:30000",
            passed=True,
            summary={
                "max_abs_diff": 0.001,
                "case_count": 2,
                "failed_cases": 0,
                "same_token_logprob_exceeded": 0,
            },
        )
        server.store.add_correctness_run(
            session_id=sb,
            eval_type="logits",
            suite_name="logits_probe",
            ref_base_url="http://ref-b:30000",
            passed=False,
            summary={
                "max_abs_diff": 0.25,
                "case_count": 2,
                "failed_cases": 1,
                "same_token_logprob_exceeded": 1,
            },
        )
        # Hidden states with shape mismatch
        server.store.add_correctness_run(
            session_id=sa,
            eval_type="hidden_states",
            suite_name="hidden_probe",
            ref_base_url="http://ref-a:30000",
            passed=True,
            summary={"max_abs_diff": 0.001, "cosine_sim": 0.9999, "shape": [1, 4096]},
        )
        server.store.add_correctness_run(
            session_id=sb,
            eval_type="hidden_states",
            suite_name="hidden_probe",
            ref_base_url="http://ref-a:30000",
            passed=False,
            summary={
                "max_abs_diff": 0.05,
                "cosine_sim": 0.95,
                "shape": [1, 2048],
                "shape_mismatch": True,
            },
        )

        st, cmp = _http_json(
            opener, f"{base}/api/compare?sessions={sa},{sb}&view=summary"
        )
        assert st == 200
        ds_cmp = next(c for c in cmp["correctness"] if c["eval_type"] == "dataset")
        assert ds_cmp["accuracy_delta_pp"] == -1.0
        assert ds_cmp["regressed"] == 2
        assert ds_cmp["improved"] == 1
        assert ds_cmp["both_wrong"] == 9
        assert ds_cmp["missing"] == 0

        lg_cmp = next(c for c in cmp["correctness"] if c["eval_type"] == "logits")
        assert lg_cmp["reference_matches_baseline"] is False
        assert lg_cmp["reference_warning"]
        hs_cmp = next(
            c for c in cmp["correctness"] if c["eval_type"] == "hidden_states"
        )
        assert hs_cmp["summary"]["shape_mismatch"] is True
        assert hs_cmp["passed"] is False

        # Backend-filtered regressed cases exclude both_wrong
        st, reg_cases = _http_json(
            opener,
            f"{base}/api/evals/{ev_b['eval_id']}/cases?baseline_eval_id={ev_a['eval_id']}&change=regressed&limit=20",
        )
        assert st == 200
        assert reg_cases["total"] == 2
        assert {c["sample_id"] for c in reg_cases["cases"]} == {"gsm_000", "gsm_001"}

        # 2. 600 cases where ONLY sample #551 regressed!
        base_600 = [
            {
                "sample_id": f"q_{i:04d}",
                "round": 1,
                "question": f"Q{i}",
                "is_right": True,
            }
            for i in range(600)
        ]
        cand_600 = [
            {
                "sample_id": f"q_{i:04d}",
                "round": 1,
                "question": f"Q{i}",
                "is_right": i != 551,
            }
            for i in range(600)
        ]
        ev_600_a = server.store.add_correctness_run(
            session_id=sa,
            eval_type="dataset",
            suite_name="gpqa",
            passed=None,
            correct_rate=1.0,
            summary={"total_cases": 600, "correct_cases": 600},
            cases=base_600,
        )
        ev_600_b = server.store.add_correctness_run(
            session_id=sb,
            eval_type="dataset",
            suite_name="gpqa",
            passed=None,
            correct_rate=599 / 600,
            summary={"total_cases": 600, "correct_cases": 599},
            cases=cand_600,
        )
        # Default page (limit=50) reports has_more=True and next_cursor
        st, p1 = _http_json(
            opener,
            f"{base}/api/evals/{ev_600_b['eval_id']}/cases?baseline_eval_id={ev_600_a['eval_id']}&limit=50",
        )
        assert (
            st == 200
            and p1["has_more"] is True
            and p1["next_cursor"] is not None
            and p1["total"] == 600
        )
        # Filtered change=regressed returns #551 directly on Page 1!
        st, p_reg = _http_json(
            opener,
            f"{base}/api/evals/{ev_600_b['eval_id']}/cases?baseline_eval_id={ev_600_a['eval_id']}&change=regressed&limit=20",
        )
        assert st == 200
        assert p_reg["total"] == 1
        assert p_reg["has_more"] is False
        assert len(p_reg["cases"]) == 1
        assert p_reg["cases"][0]["sample_id"] == "q_0551"

        # 3. Missing numpy -> capabilities.eval_hidden_states=False while other endpoints continue working
        orig_find_spec = importlib.util.find_spec
        monkeypatch.setattr(
            importlib.util,
            "find_spec",
            lambda name, *a, **kw: (
                None if name == "numpy" else orig_find_spec(name, *a, **kw)
            ),
        )
        st, info = _http_json(opener, f"{base}/api/platform/info")
        assert st == 200
        assert info["capabilities"]["eval_hidden_states"] is False
        assert info["capabilities"]["eval_logits"] is True
    finally:
        server.stop()


def test_s06_s09_zero_values_qps_yaml_suite_validate_and_idempotency(tmp_path):
    """S06 & S09: Zero-value preservation, open-loop QPS max_concurrency=[None], validate_only never enqueues, Idempotency-Key replay & 409 conflict, YAML suite parity."""
    server, base = _make_server(tmp_path)
    opener = _opener_for_url(base)
    backend = _ConfigurableMockBackend()
    backend.start()
    try:
        # 1. Zero-value preservation & QPS does NOT multiply by default max_concurrency!
        st, val_bench = _http_json(
            opener,
            f"{base}/api/jobs/validate",
            "POST",
            {
                "job_type": "bench",
                "params": {
                    "model": "demo-model",
                    "dataset": "random",
                    "input_len": 128,
                    "output_len": 16,
                    "num_requests": 10,
                    "num_warmup_requests": 0,
                    "cache_ratio": 0,
                    "qps": [2, 4],
                },
            },
        )
        assert st == 200 and val_bench["valid"] is True
        eff = val_bench["effective_params"]
        assert eff["num_warmup_requests"] == 0
        assert eff["cache_ratio"] == 0.0
        assert eff["qps"] == [2.0, 4.0]
        assert eff["max_concurrency"] == [None]
        assert val_bench["preview"]["total_load_points"] == 2

        # Zero values for eval_logits & eval_dataset
        st, val_lg = _http_json(
            opener,
            f"{base}/api/jobs/validate",
            "POST",
            {
                "job_type": "eval_logits",
                "params": {"atol": 0, "rtol": 0, "max_tokens": 4},
            },
        )
        assert st == 200
        assert val_lg["effective_params"]["atol"] == 0.0
        assert val_lg["effective_params"]["rtol"] == 0.0

        st, val_ds = _http_json(
            opener,
            f"{base}/api/jobs/validate",
            "POST",
            {
                "job_type": "eval_dataset",
                "params": {"evals": ["gsm8k"], "num_shots": 0},
            },
        )
        assert st == 200 and val_ds["effective_params"]["num_shots"] == 0

        # validate_only on POST /api/jobs does NOT enqueue
        st, vo = _http_json(
            opener,
            f"{base}/api/jobs",
            "POST",
            {
                "base_url": backend.base_url,
                "validate_only": True,
                "job_type": "bench",
                "params": {
                    "dataset": "random",
                    "num_requests": 2,
                    "max_concurrency": [1],
                },
            },
        )
        assert st == 200 and vo["valid"] is True
        st, jobs_empty = _http_json(opener, f"{base}/api/jobs")
        assert st == 200 and jobs_empty["jobs"] == []

        # 2. Idempotency-Key: same payload replays original job; different payload returns 409!
        payload = {
            "base_url": backend.base_url,
            "revision": "rev-idem",
            "job_type": "bench",
            "params": {
                "model": "demo-model",
                "dataset": "random",
                "input_len": 16,
                "output_len": 4,
                "num_requests": 2,
                "num_warmup_requests": 0,
                "disable_flush_cache": True,
                "max_concurrency": [1],
            },
        }
        st1, j1 = _http_json(
            opener,
            f"{base}/api/jobs",
            "POST",
            payload,
            headers={"Idempotency-Key": "idem-001"},
        )
        st2, j2 = _http_json(
            opener,
            f"{base}/api/jobs",
            "POST",
            payload,
            headers={"Idempotency-Key": "idem-001"},
        )
        assert st1 == 200 and st2 == 200
        assert j2["job_id"] == j1["job_id"]
        assert j2.get("idempotent_replay") is True

        conflict_payload = {
            **payload,
            "params": {**payload["params"], "num_requests": 99},
        }
        st3, err_c = _http_json(
            opener,
            f"{base}/api/jobs",
            "POST",
            conflict_payload,
            headers={"Idempotency-Key": "idem-001"},
        )
        assert st3 == 409 and err_c["code"] == "idempotency_conflict"
        _wait_terminal(opener, base, j1["job_id"])

        # 3. T09-format YAML suite via POST /api/jobs executes exact load points & order
        yaml_text = f"""
model: demo-model
seed: 42
repeat: 1
disable_flush_cache: true
num_warmup_requests: 0
performance:
  - name: short
    input_len: 16
    output_len: 4
    num_requests: 2
    concurrency: [1, 2]
correctness:
  - logits:
      name: default_probe
      ref_base_url: {backend.base_url}
      top_k: 2
      max_tokens: 1
      atol: 0.01
"""
        st, yj = _http_json(
            opener,
            f"{base}/api/jobs",
            "POST",
            {
                "base_url": backend.base_url,
                "revision": "rev-yaml",
                "job_type": "suite",
                "params": {"yaml_config": yaml_text},
            },
        )
        assert st == 200
        done_y = _wait_terminal(opener, base, yj["job_id"])
        assert done_y["status"] == "succeeded", done_y.get("logs_text")
        assert len(done_y["run_ids"]) == 2
        assert len(done_y["eval_ids"]) == 1
        runs = [
            _http_json(opener, f"{base}/api/runs/{rid}")[1] for rid in done_y["run_ids"]
        ]
        assert [r["max_concurrency"] for r in runs] == [1, 2]
        assert all(r["workload"] == "short" for r in runs)
    finally:
        server.stop()
        backend.stop()


def test_s10_agent_guide_examples_end_to_end(tmp_path, monkeypatch):
    """S10: Run stdlib-only query_compare.py & submit_and_poll.py against live Studio and verify outputs."""
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    query_script = repo_root / "examples" / "studio_agent" / "query_compare.py"
    submit_script = repo_root / "examples" / "studio_agent" / "submit_and_poll.py"

    server, base = _make_server(tmp_path)
    backend = _ConfigurableMockBackend(delay_s=0.02)
    backend.start()

    try:
        # Seed A/B fixture for query_compare.py
        sa = server.store.upsert_online_session(
            base_url="http://10.0.9.1:30000",
            mode="external",
            name="rev-a",
            model="demo-model",
            revision="rev-a",
            force_new=True,
        )["session_id"]
        sb = server.store.upsert_online_session(
            base_url="http://10.0.9.2:30000",
            mode="external",
            name="rev-b",
            model="demo-model",
            revision="rev-b",
            force_new=True,
        )["session_id"]
        _seed_bench(
            server.store,
            sa,
            input_len=1024,
            output_len=256,
            max_concurrency=8,
            workload_name="short",
            output_throughput_tps=1000.0,
            ttft_p95_ms=100.0,
            tpot_p95_ms=20.0,
        )
        _seed_bench(
            server.store,
            sb,
            input_len=1024,
            output_len=256,
            max_concurrency=8,
            workload_name="short",
            output_throughput_tps=1120.0,
            ttft_p95_ms=120.0,
            tpot_p95_ms=21.0,
        )
        server.store.add_correctness_run(
            session_id=sa,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            correct_rate=0.75,
            summary={"total_cases": 4, "correct_cases": 3},
            cases=[
                {
                    "sample_id": f"s{i}",
                    "round": 1,
                    "question": f"Q{i}",
                    "is_right": i < 3,
                }
                for i in range(4)
            ],
        )
        server.store.add_correctness_run(
            session_id=sb,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            correct_rate=0.50,
            summary={"total_cases": 4, "correct_cases": 2},
            cases=[
                {
                    "sample_id": f"s{i}",
                    "round": 1,
                    "question": f"Q{i}",
                    "is_right": i in (0, 3),
                }
                for i in range(4)
            ],
        )

        # 1. Run query_compare.py
        res_q = subprocess.run(
            [
                sys.executable,
                str(query_script),
                "--studio",
                base,
                "--model",
                "demo-model",
                "--baseline-rev",
                "rev-a",
                "--candidate-rev",
                "rev-b",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        assert res_q.returncode == 0, res_q.stderr + res_q.stdout
        doc_q = json.loads(res_q.stdout)
        assert doc_q["ok"] is True
        assert doc_q["selection"]["baseline_session_id"] == sa
        assert doc_q["selection"]["candidate_session_id"] == sb
        assert (
            doc_q["comparison"]["matched"][0]["output_throughput_tps"]["delta_pct"]
            == 12.0
        )
        assert doc_q["comparison"]["matched"][0]["ttft_p95_ms"]["delta_pct"] == 20.0
        assert doc_q["regressed_cases"][0]["total_regressed"] == 2
        assert f"/studio?view=compare&base={sa}&candidate={sb}" in doc_q["studio_url"]

        # 2. Run submit_and_poll.py with --demo-cancel
        res_s = subprocess.run(
            [
                sys.executable,
                str(submit_script),
                "--studio",
                base,
                "--base-url",
                backend.base_url,
                "--model",
                "demo-model",
                "--revision",
                "rev-submit",
                "--concurrency",
                "1",
                "--num-requests",
                "2",
                "--input-len",
                "16",
                "--output-len",
                "4",
                "--idempotency-key",
                "agent-test-key-1",
                "--demo-cancel",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=25,
        )
        assert res_s.returncode == 0, res_s.stderr + res_s.stdout
        doc_s = json.loads(res_s.stdout)
        assert doc_s["ok"] is True
        assert doc_s["idempotent_replay_verified"] is True
        assert doc_s["job"]["status"] == "succeeded"
        assert len(doc_s["runs"]) == 1
        assert doc_s["cancel_demo"]["terminal_cancel_http_status"] == 409
        assert doc_s["cancel_demo"]["terminal_cancel_code"] == "job_already_terminal"

        # 3. Missing capability detection on submit_and_poll.py when numpy unavailable
        orig_find_spec = importlib.util.find_spec
        monkeypatch.setattr(
            importlib.util,
            "find_spec",
            lambda name, *a, **kw: (
                None if name == "numpy" else orig_find_spec(name, *a, **kw)
            ),
        )
        res_hs = subprocess.run(
            [
                sys.executable,
                str(submit_script),
                "--studio",
                base,
                "--base-url",
                backend.base_url,
                "--job-type",
                "eval_hidden_states",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        assert res_hs.returncode == 1
        err_hs = json.loads(res_hs.stdout)
        assert err_hs["ok"] is False
        assert "eval_hidden_states" in err_hs["error"]
    finally:
        server.stop()
        backend.stop()


def test_s11_offline_export_and_true_pareto_frontier(tmp_path):
    """S11: Offline HTML/JSON export has zero external URLs, escapes XSS, matches API summary, omits secrets/logs/case bodies, and computes true Pareto frontier."""
    from ai_infra_bench.monitor.compare_engine import compute_pareto_frontier

    # 1. Mathematical Pareto frontier check: dominated point must be False
    pts = [
        {"id": "p1", "single_user_tps": 50.0, "output_throughput_tps": 1000.0},
        {"id": "p2_dominated", "single_user_tps": 40.0, "output_throughput_tps": 900.0},
        {"id": "p3_high_tp", "single_user_tps": 33.3, "output_throughput_tps": 1500.0},
    ]
    frontier = compute_pareto_frontier(pts)
    by_id = {p["id"]: p for p in frontier}
    assert by_id["p1"]["is_pareto"] is True
    assert by_id["p3_high_tp"]["is_pareto"] is True
    assert by_id["p2_dominated"]["is_pareto"] is False

    # 2. Export HTML & JSON via HTTP
    server, base = _make_server(tmp_path)
    opener = _opener_for_url(base)
    try:
        sa = server.store.upsert_online_session(
            base_url="http://10.0.11.1:30000",
            mode="external",
            name='rev-a <script>alert("xss")</script>',
            model="demo-model",
            revision="rev-a",
            force_new=True,
        )["session_id"]
        sb = server.store.upsert_online_session(
            base_url="http://10.0.11.2:30000",
            mode="external",
            name="rev-b-clean",
            model="demo-model",
            revision="rev-b",
            force_new=True,
        )["session_id"]
        _seed_bench(
            server.store,
            sa,
            input_len=512,
            output_len=128,
            max_concurrency=4,
            workload_name="short",
            output_throughput_tps=800.0,
            ttft_p95_ms=90.0,
            tpot_p95_ms=15.0,
            completed=16,
        )
        _seed_bench(
            server.store,
            sb,
            input_len=512,
            output_len=128,
            max_concurrency=4,
            workload_name="short",
            output_throughput_tps=960.0,
            ttft_p95_ms=95.0,
            tpot_p95_ms=14.0,
            completed=16,
        )
        # Sensitive case body must NOT appear in offline export
        server.store.add_correctness_run(
            session_id=sa,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            correct_rate=1.0,
            summary={"total_cases": 1, "correct_cases": 1},
            cases=[
                {
                    "sample_id": "secret_q",
                    "round": 1,
                    "question": "PRIVATE_PROMPT_BODY_XYZ",
                    "answer": "PRIVATE_ANSWER_XYZ",
                    "is_right": True,
                }
            ],
        )
        server.store.add_correctness_run(
            session_id=sb,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            correct_rate=0.0,
            summary={"total_cases": 1, "correct_cases": 0},
            cases=[
                {
                    "sample_id": "secret_q",
                    "round": 1,
                    "question": "PRIVATE_PROMPT_BODY_XYZ",
                    "answer": "PRIVATE_ANSWER_XYZ",
                    "is_right": False,
                }
            ],
        )

        st, summary = _http_json(
            opener, f"{base}/api/compare?sessions={sa},{sb}&view=summary"
        )
        assert st == 200

        with opener.open(
            f"{base}/api/compare/export?sessions={sa},{sb}&format=html", timeout=5
        ) as resp:
            assert resp.status == 200
            html_out = resp.read().decode("utf-8")
        assert "<!doctype html>" in html_out.lower()
        assert '<script>alert("xss")</script>' not in html_out
        assert "&lt;script&gt;alert(" in html_out
        import re

        assert "PRIVATE_PROMPT_BODY_XYZ" not in html_out
        assert "PRIVATE_ANSWER_XYZ" not in html_out
        assert not re.search(
            r'(?:src|href)\s*=\s*["\']https?://|@import\s+url\(', html_out, re.I
        )
        assert "800" in html_out and "960" in html_out

        st, exp_json = _http_json(
            opener, f"{base}/api/compare/export?sessions={sa},{sb}&format=json"
        )
        assert st == 200
        assert (
            exp_json["matched"][0]["output_throughput_tps"]["delta_pct"]
            == summary["matched"][0]["output_throughput_tps"]["delta_pct"]
        )
        assert "PRIVATE_PROMPT_BODY_XYZ" not in json.dumps(exp_json)
    finally:
        server.stop()


def test_s12_scale_100_targets_1000_sessions_10000_cases(tmp_path):
    """S12: Scale verification with 100 targets, 1,000 sessions, and 10,000 cases — latency, bytes, SQLite query count, and lossless pagination."""
    server, base = _make_server(tmp_path)
    opener = _opener_for_url(base)
    try:
        # 1. Seed 100 targets (with online sessions & live telemetry points)
        for i in range(100):
            url_i = f"http://10.12.{i // 50}.{i % 50 + 1}:{30000 + i}"
            server.registry.add(
                [url_i],
                labels={
                    "cluster": f"c{i % 4}",
                    "model": "scale-model",
                    "revision": f"rev-{i % 5}",
                },
                target_id=f"svc-{i:03d}",
            )
            server.store.upsert_online_session(
                base_url=url_i,
                target_label=f"svc-{i:03d}",
                model="scale-model",
                revision=f"rev-{i % 5}",
                labels={"cluster": f"c{i % 4}"},
            )
            server.store.record_live_point(
                f"svc-{i:03d}",
                {
                    "ts": time.time(),
                    "kv_cache_pct": float(i % 90),
                    "running_reqs": i % 16,
                    "waiting_reqs": 0,
                    "gen_throughput_tps": 100.0 + i,
                },
            )

        # Verify GET /api/monitor/live on 100 targets uses O(1) batched SQL queries (<= 5)
        live_sql = 0

        def _trace_live(_sql):
            nonlocal live_sql
            live_sql += 1

        server.store._conn.set_trace_callback(_trace_live)
        with opener.open(f"{base}/api/monitor/live", timeout=10) as resp:
            live_doc = json.loads(resp.read().decode("utf-8"))
        server.store._conn.set_trace_callback(None)
        assert len(live_doc["targets"]) == 100
        assert live_sql <= 5  # batched target lookup, NOT O(N)!

        # 2. Seed 1,000 sessions + bench runs on first 2 sessions
        all_sids = []
        for i in range(1000):
            s = server.store.upsert_online_session(
                base_url=f"http://10.99.{i // 200}.{i % 200 + 1}:30000",
                mode="external",
                name=f"scale-sess-{i:04d}",
                model="scale-model",
                revision=f"rev-{i % 10}",
                force_new=True,
            )
            all_sids.append(s["session_id"])

        sa, sb = all_sids[0], all_sids[1]
        _seed_bench(
            server.store,
            sa,
            model="scale-model",
            input_len=512,
            output_len=128,
            max_concurrency=8,
            workload_name="short",
            output_throughput_tps=1000.0,
            ttft_p95_ms=100.0,
            completed=32,
        )
        _seed_bench(
            server.store,
            sb,
            model="scale-model",
            input_len=512,
            output_len=128,
            max_concurrency=8,
            workload_name="short",
            output_throughput_tps=1150.0,
            ttft_p95_ms=110.0,
            completed=32,
        )

        # 3. Seed 10,000 dataset cases on baseline & candidate (only #9551 and #9999 regressed, with 300-char answer bodies)
        ans_body = "A" * 300
        base_10k = [
            {
                "index": i,
                "sample_id": f"c_{i:05d}",
                "round": 1,
                "question": f"Question {i}",
                "answer_text": ans_body,
                "is_right": True,
            }
            for i in range(10000)
        ]
        cand_10k = [
            {
                "index": i,
                "sample_id": f"c_{i:05d}",
                "round": 1,
                "question": f"Question {i}",
                "answer_text": ans_body,
                "is_right": i not in (9551, 9999),
            }
            for i in range(10000)
        ]
        ev_a = server.store.add_correctness_run(
            session_id=sa,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            correct_rate=1.0,
            summary={"total_cases": 10000, "correct_cases": 10000},
            cases=base_10k,
        )
        ev_b = server.store.add_correctness_run(
            session_id=sb,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            correct_rate=0.9998,
            summary={"total_cases": 10000, "correct_cases": 9998},
            cases=cand_10k,
        )

        # Measure SQLite query count on GET /api/sessions?limit=50&view=summary
        sql_count = 0

        def _trace(_sql):
            nonlocal sql_count
            sql_count += 1

        server.store._conn.set_trace_callback(_trace)
        t0 = time.perf_counter()
        with opener.open(
            f"{base}/api/sessions?limit=50&view=summary", timeout=10
        ) as resp:
            raw_sessions = resp.read()
        sessions_ms = (time.perf_counter() - t0) * 1000.0
        server.store._conn.set_trace_callback(None)
        sessions_doc = json.loads(raw_sessions.decode("utf-8"))

        assert len(sessions_doc["sessions"]) == 50
        assert sessions_doc["has_more"] is True
        assert sql_count <= 5  # bounded constant query count, NOT O(N)!
        assert len(raw_sessions) < 64 * 1024  # compact summary payload
        assert sessions_ms < 2000.0

        # Complete cursor pagination across all 1,100 sessions (100 targets + 1,000 history) -> zero omissions / duplicates
        seen = []
        cursor = None
        while True:
            q = f"?limit=200&view=summary" + (f"&cursor={cursor}" if cursor else "")
            st, pg = _http_json(opener, f"{base}/api/sessions{q}")
            assert st == 200
            seen.extend(s["session_id"] for s in pg["sessions"])
            if not pg["has_more"]:
                break
            cursor = pg["next_cursor"]
        assert len(seen) == 1100 and len(set(seen)) == 1100

        # Compare summary and filtered case paging must NOT call full-body load_all_eval_cases (R10)!
        orig_load_all = server.store.load_all_eval_cases
        full_load_calls = 0

        def _spy_load_all(eid: str):
            nonlocal full_load_calls
            full_load_calls += 1
            return orig_load_all(eid)

        server.store.load_all_eval_cases = _spy_load_all  # type: ignore[method-assign]
        try:
            # Compare summary does NOT download the 10,000 case bodies!
            t0 = time.perf_counter()
            with opener.open(
                f"{base}/api/compare?sessions={sa},{sb}&view=summary", timeout=10
            ) as resp:
                raw_cmp = resp.read()
            cmp_ms = (time.perf_counter() - t0) * 1000.0
            cmp_doc = json.loads(raw_cmp.decode("utf-8"))
            assert len(raw_cmp) < 32 * 1024  # tiny summary, zero case bodies!
            assert cmp_doc["correctness"][0]["regressed"] == 2
            assert cmp_doc["correctness"][0]["paired_count"] == 10000
            assert cmp_ms < 5000.0

            # Filtered drill-down finds both regressed samples out of 10,000 directly on Page 1
            t0 = time.perf_counter()
            with opener.open(
                f"{base}/api/evals/{ev_b['eval_id']}/cases?baseline_eval_id={ev_a['eval_id']}&change=regressed&limit=20",
                timeout=10,
            ) as resp:
                raw_cases = resp.read()
            cases_ms = (time.perf_counter() - t0) * 1000.0
            cases_doc = json.loads(raw_cases.decode("utf-8"))
            assert cases_doc["total"] == 2
            assert {c["sample_id"] for c in cases_doc["cases"]} == {
                "c_09551",
                "c_09999",
            }
            assert all(
                c["candidate"]["answer_text"] == ans_body for c in cases_doc["cases"]
            )
            assert (
                cases_doc["counts"]["regressed"]
                == cmp_doc["correctness"][0]["regressed"]
            )
            assert (
                cases_doc["counts"]["both_right"]
                == cmp_doc["correctness"][0]["both_right"]
            )
            assert (
                cases_doc["counts"]["paired"]
                == cmp_doc["correctness"][0]["paired_count"]
            )
            assert len(raw_cases) < 16 * 1024
            assert cases_ms < 5000.0

            # Lossless pagination across all 10,000 paired cases (zero duplicates, zero omissions)
            seen_cases: list[str] = []
            case_cursor = None
            while True:
                cq = f"baseline_eval_id={ev_a['eval_id']}&change=all&limit=2000" + (
                    f"&cursor={case_cursor}" if case_cursor else ""
                )
                st, cpg = _http_json(
                    opener, f"{base}/api/evals/{ev_b['eval_id']}/cases?{cq}"
                )
                assert st == 200
                seen_cases.extend(c["sample_id"] for c in cpg["cases"])
                if not cpg["has_more"]:
                    break
                case_cursor = cpg["next_cursor"]
            assert len(seen_cases) == 10000 and len(set(seen_cases)) == 10000
            assert full_load_calls == 0
        finally:
            server.store.load_all_eval_cases = orig_load_all  # type: ignore[method-assign]
    finally:
        server.stop()


def test_r01_same_session_two_jobs_swap_single_view_and_self_compare(tmp_path):
    """R01: Compare two distinct jobs in the same session S (bench + dataset), swap A/B, single execution view, and same-job-twice guard."""
    server, base = _make_server(tmp_path)
    opener = _opener_for_url(base)
    try:
        sess = server.store.upsert_online_session(
            base_url="http://10.0.20.1:30000",
            mode="external",
            name="single-sess",
            model="demo-model",
            revision="rev-s",
            force_new=True,
        )["session_id"]
        other_sess = server.store.upsert_online_session(
            base_url="http://10.0.20.2:30000",
            mode="external",
            name="other-sess",
            model="demo-model",
            revision="rev-other",
            force_new=True,
        )["session_id"]

        job_a = server.store.create_job(sess, "bench", {"max_concurrency": [8]})[
            "job_id"
        ]
        job_b = server.store.create_job(sess, "bench", {"max_concurrency": [8]})[
            "job_id"
        ]
        job_other = server.store.create_job(
            other_sess, "bench", {"max_concurrency": [8]}
        )["job_id"]

        _seed_bench(
            server.store,
            sess,
            job_id=job_a,
            input_len=1024,
            output_len=256,
            max_concurrency=8,
            workload_name="short",
            output_throughput_tps=100.0,
            ttft_p95_ms=100.0,
            completed=20,
        )
        _seed_bench(
            server.store,
            sess,
            job_id=job_b,
            input_len=1024,
            output_len=256,
            max_concurrency=8,
            workload_name="short",
            output_throughput_tps=60.0,
            ttft_p95_ms=120.0,
            completed=20,
        )

        # 1. A -> B: 100 -> 60 (-40%), fail/1
        st, doc_ab = _http_json(
            opener,
            f"{base}/api/compare?sessions={sess}&baseline_job_id={job_a}&candidate_job_id={job_b}&max_throughput_drop_pct=5&view=summary",
        )
        assert st == 200
        assert doc_ab["comparison_mode"] == "same_session_jobs"
        assert doc_ab["verdict"] == "fail"
        assert doc_ab["passed"] is False
        assert doc_ab["exit_code"] == 1
        assert len(doc_ab["matched"]) == 1
        row_ab = doc_ab["matched"][0]
        assert row_ab["baseline_job_id"] == job_a
        assert row_ab["candidate_job_id"] == job_b
        assert row_ab["baseline_run_ids"] != row_ab["candidate_run_ids"]
        assert row_ab["output_throughput_tps"]["baseline"] == 100.0
        assert row_ab["output_throughput_tps"]["candidate"] == 60.0
        assert row_ab["output_throughput_tps"]["delta_pct"] == -40.0

        # 2. Swapped B -> A: 60 -> 100 (+66.67%), pass/0
        st, doc_ba = _http_json(
            opener,
            f"{base}/api/compare?sessions={sess}&baseline_job_id={job_b}&candidate_job_id={job_a}&max_throughput_drop_pct=5&view=summary",
        )
        assert st == 200
        assert doc_ba["verdict"] == "pass"
        assert doc_ba["passed"] is True
        assert doc_ba["exit_code"] == 0
        row_ba = doc_ba["matched"][0]
        assert row_ba["baseline_job_id"] == job_b
        assert row_ba["candidate_job_id"] == job_a
        assert row_ba["output_throughput_tps"]["delta_pct"] == 66.67

        # 3. Same-session two dataset jobs pair their respective samples!
        ds_job_a = server.store.create_job(sess, "eval_dataset", {"evals": ["gsm8k"]})[
            "job_id"
        ]
        ds_job_b = server.store.create_job(sess, "eval_dataset", {"evals": ["gsm8k"]})[
            "job_id"
        ]
        ds_snap = {
            "model": "demo-model",
            "dataset": "gsm8k",
            "dataset_version": "v1",
            "num_shots": 0,
            "num_questions": 2,
            "prompt_template_digest": "sha256:tpl",
            "sampling": {"temperature": 0.0},
            "seed": 42,
        }
        ev_a = server.store.add_correctness_run(
            session_id=sess,
            job_id=ds_job_a,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            status="ok",
            dataset_version="v1",
            config_snapshot=ds_snap,
            correct_rate=1.0,
            wrong_rate=0.0,
            failed_rate=0.0,
            truncated_rate=0.0,
            summary={"total_cases": 2},
            cases=[
                {"sample_id": "q1", "round": 1, "is_right": True},
                {"sample_id": "q2", "round": 1, "is_right": True},
            ],
        )
        ev_b = server.store.add_correctness_run(
            session_id=sess,
            job_id=ds_job_b,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            status="ok",
            dataset_version="v1",
            config_snapshot=ds_snap,
            correct_rate=0.5,
            wrong_rate=0.5,
            failed_rate=0.0,
            truncated_rate=0.0,
            summary={"total_cases": 2},
            cases=[
                {"sample_id": "q1", "round": 1, "is_right": True},
                {"sample_id": "q2", "round": 1, "is_right": False},
            ],
        )
        st, doc_ds = _http_json(
            opener,
            f"{base}/api/compare?sessions={sess}&baseline_job_id={ds_job_a}&candidate_job_id={ds_job_b}&max_accuracy_drop_pp=10&view=summary",
        )
        assert st == 200
        assert doc_ds["verdict"] == "fail"
        assert doc_ds["exit_code"] == 1
        assert len(doc_ds["correctness"]) == 1
        c_row = doc_ds["correctness"][0]
        assert c_row["baseline_eval_id"] == ev_a["eval_id"]
        assert c_row["candidate_eval_id"] == ev_b["eval_id"]
        assert c_row["paired_count"] == 2
        assert c_row["regressed"] == 1
        assert c_row["accuracy_delta_pp"] == -50.0

        # 4. Single execution view without rules -> observed / 0
        st, doc_single = _http_json(
            opener,
            f"{base}/api/compare?sessions={sess}&candidate_job_id={job_b}&view=summary",
        )
        assert st == 200
        assert doc_single["comparison_mode"] == "single"
        assert doc_single["verdict"] == "observed"
        assert doc_single["passed"] is None
        assert doc_single["exit_code"] == 0
        assert doc_single["matched"][0]["candidate_job_id"] == job_b
        assert doc_single["matched"][0]["output_throughput_tps"]["candidate"] == 60.0

        # 5. Same job selected twice WITH regression rules -> incomplete / 2 (MUST NOT return pass!)
        st, doc_self_rule = _http_json(
            opener,
            f"{base}/api/compare?sessions={sess}&baseline_job_id={job_a}&candidate_job_id={job_a}&max_throughput_drop_pct=5&view=summary",
        )
        assert st == 200
        assert doc_self_rule["comparison_mode"] == "single"
        assert doc_self_rule["verdict"] == "incomplete"
        assert doc_self_rule["passed"] is None
        assert doc_self_rule["exit_code"] == 2
        assert doc_self_rule["incomparable_reason"]

        # 6. Nonexistent job -> 404; job belonging to another session -> 400
        st, err_missing = _http_json(
            opener,
            f"{base}/api/compare?sessions={sess}&baseline_job_id=job_missing&candidate_job_id={job_b}&view=summary",
        )
        assert st == 404 and err_missing["code"] == "job_not_found"

        st, err_wrong = _http_json(
            opener,
            f"{base}/api/compare?sessions={sess}&baseline_job_id={job_other}&candidate_job_id={job_b}&view=summary",
        )
        assert st == 400
    finally:
        server.stop()


def test_r03_dataset_comparability_sample_pairing_and_missing_cases_file(tmp_path):
    """R03: Disjoint samples, single missing question, missing cases artifact, condition conflicts -> incomplete/2; shuffled order & legitimate summary-only handled accurately."""
    server, base = _make_server(tmp_path)
    opener = _opener_for_url(base)
    base_snap = {
        "model": "demo-model",
        "dataset": "gsm8k",
        "dataset_version": "v1",
        "num_shots": 5,
        "num_questions": 1,
        "prompt_template_digest": "sha256:tpl1",
        "sampling": {"temperature": 0.0},
        "seed": 42,
    }
    try:
        # 1. Repro: gsm8k/v1, 1 right question each, sample IDs X vs Y, max_accuracy_drop_pp=1 -> incomplete/2 (NOT passed=True!)
        sa = server.store.upsert_online_session(
            base_url="http://10.3.1.1:30000",
            mode="external",
            name="r03-a",
            model="demo-model",
            force_new=True,
        )["session_id"]
        sb = server.store.upsert_online_session(
            base_url="http://10.3.1.2:30000",
            mode="external",
            name="r03-b",
            model="demo-model",
            force_new=True,
        )["session_id"]
        server.store.add_correctness_run(
            session_id=sa,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            status="ok",
            dataset_version="v1",
            config_snapshot=base_snap,
            correct_rate=1.0,
            wrong_rate=0.0,
            failed_rate=0.0,
            truncated_rate=0.0,
            summary={"total_cases": 1},
            cases=[{"sample_id": "X", "round": 1, "is_right": True}],
        )
        server.store.add_correctness_run(
            session_id=sb,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            status="ok",
            dataset_version="v1",
            config_snapshot=base_snap,
            correct_rate=1.0,
            wrong_rate=0.0,
            failed_rate=0.0,
            truncated_rate=0.0,
            summary={"total_cases": 1},
            cases=[{"sample_id": "Y", "round": 1, "is_right": True}],
        )
        st, doc_disjoint = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa},{sb}&max_accuracy_drop_pp=1&view=summary",
        )
        assert st == 200
        assert doc_disjoint["verdict"] == "incomplete"
        assert doc_disjoint["passed"] is None
        assert doc_disjoint["exit_code"] == 2
        ds0 = doc_disjoint["correctness"][0]
        assert ds0["paired_count"] == 0
        assert ds0["missing"] == 2
        assert ds0["baseline_accuracy"] == 1.0 and ds0["candidate_accuracy"] == 1.0
        assert ds0["passed"] is None
        assert doc_disjoint["incomparable_reason"]

        # 2. Single missing sample (2 vs 1) -> incomplete/2
        sa2 = server.store.upsert_online_session(
            base_url="http://10.3.2.1:30000",
            mode="external",
            name="r03-a2",
            model="demo-model",
            force_new=True,
        )["session_id"]
        sb2 = server.store.upsert_online_session(
            base_url="http://10.3.2.2:30000",
            mode="external",
            name="r03-b2",
            model="demo-model",
            force_new=True,
        )["session_id"]
        snap2 = {**base_snap, "num_questions": 2}
        server.store.add_correctness_run(
            session_id=sa2,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            status="ok",
            dataset_version="v1",
            config_snapshot=snap2,
            correct_rate=1.0,
            wrong_rate=0.0,
            failed_rate=0.0,
            truncated_rate=0.0,
            summary={"total_cases": 2},
            cases=[
                {"sample_id": "q1", "round": 1, "is_right": True},
                {"sample_id": "q2", "round": 1, "is_right": True},
            ],
        )
        server.store.add_correctness_run(
            session_id=sb2,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            status="ok",
            dataset_version="v1",
            config_snapshot=snap2,
            correct_rate=1.0,
            wrong_rate=0.0,
            failed_rate=0.0,
            truncated_rate=0.0,
            summary={"total_cases": 1},
            cases=[{"sample_id": "q1", "round": 1, "is_right": True}],
        )
        st, doc_miss1 = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa2},{sb2}&max_accuracy_drop_pp=1&view=summary",
        )
        assert st == 200
        assert doc_miss1["verdict"] == "incomplete" and doc_miss1["exit_code"] == 2
        assert doc_miss1["correctness"][0]["paired_count"] == 1
        assert doc_miss1["correctness"][0]["missing"] == 1

        # 3. Declared cases file missing on disk -> incomplete/2 (distinguished from summary-only!)
        sa3 = server.store.upsert_online_session(
            base_url="http://10.3.3.1:30000",
            mode="external",
            name="r03-a3",
            model="demo-model",
            force_new=True,
        )["session_id"]
        sb3 = server.store.upsert_online_session(
            base_url="http://10.3.3.2:30000",
            mode="external",
            name="r03-b3",
            model="demo-model",
            force_new=True,
        )["session_id"]
        ev_a3 = server.store.add_correctness_run(
            session_id=sa3,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            status="ok",
            dataset_version="v1",
            config_snapshot=base_snap,
            correct_rate=1.0,
            wrong_rate=0.0,
            failed_rate=0.0,
            truncated_rate=0.0,
            summary={"total_cases": 1},
            cases=[{"sample_id": "q1", "round": 1, "is_right": True}],
        )
        server.store.add_correctness_run(
            session_id=sb3,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            status="ok",
            dataset_version="v1",
            config_snapshot=base_snap,
            correct_rate=1.0,
            wrong_rate=0.0,
            failed_rate=0.0,
            truncated_rate=0.0,
            summary={"total_cases": 1},
            cases=[{"sample_id": "q1", "round": 1, "is_right": True}],
        )
        (server.store.artifacts_dir / f"{ev_a3['eval_id']}.jsonl").unlink()
        st, doc_lost = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa3},{sb3}&max_accuracy_drop_pp=1&view=summary",
        )
        assert st == 200
        assert doc_lost["verdict"] == "incomplete" and doc_lost["exit_code"] == 2
        assert doc_lost["correctness"][0]["coverage_scope"] == "missing_cases_artifact"

        # 4. Legitimate summary-only records (cases=None) -> marks summary_only, no fabricated counts, passes rule
        sa4 = server.store.upsert_online_session(
            base_url="http://10.3.4.1:30000",
            mode="external",
            name="r03-a4",
            model="demo-model",
            force_new=True,
        )["session_id"]
        sb4 = server.store.upsert_online_session(
            base_url="http://10.3.4.2:30000",
            mode="external",
            name="r03-b4",
            model="demo-model",
            force_new=True,
        )["session_id"]
        server.store.add_correctness_run(
            session_id=sa4,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            status="ok",
            dataset_version="v1",
            config_snapshot=base_snap,
            correct_rate=0.90,
            wrong_rate=0.10,
            failed_rate=0.0,
            truncated_rate=0.0,
            summary={"total_cases": 10},
            cases=None,
        )
        server.store.add_correctness_run(
            session_id=sb4,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            status="ok",
            dataset_version="v1",
            config_snapshot=base_snap,
            correct_rate=0.90,
            wrong_rate=0.10,
            failed_rate=0.0,
            truncated_rate=0.0,
            summary={"total_cases": 10},
            cases=None,
        )
        st, doc_sum = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa4},{sb4}&max_accuracy_drop_pp=1&view=summary",
        )
        assert st == 200
        assert (
            doc_sum["verdict"] == "pass"
            and doc_sum["exit_code"] == 0
            and doc_sum["passed"] is True
        )
        ds_sum = doc_sum["correctness"][0]
        assert ds_sum["coverage_scope"] == "summary_only"
        assert ds_sum["pairing_mode"] == "summary_only"
        assert ds_sum["paired_count"] is None
        assert ds_sum["regressed"] is None

        # 5. Shuffled sample order -> identical conclusion
        sa5 = server.store.upsert_online_session(
            base_url="http://10.3.5.1:30000",
            mode="external",
            name="r03-a5",
            model="demo-model",
            force_new=True,
        )["session_id"]
        sb5 = server.store.upsert_online_session(
            base_url="http://10.3.5.2:30000",
            mode="external",
            name="r03-b5",
            model="demo-model",
            force_new=True,
        )["session_id"]
        server.store.add_correctness_run(
            session_id=sa5,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            status="ok",
            dataset_version="v1",
            config_snapshot=snap2,
            correct_rate=0.5,
            wrong_rate=0.5,
            failed_rate=0.0,
            truncated_rate=0.0,
            summary={"total_cases": 2},
            cases=[
                {"sample_id": "q1", "round": 1, "is_right": True},
                {"sample_id": "q2", "round": 1, "is_right": False},
            ],
        )
        server.store.add_correctness_run(
            session_id=sb5,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            status="ok",
            dataset_version="v1",
            config_snapshot=snap2,
            correct_rate=0.5,
            wrong_rate=0.5,
            failed_rate=0.0,
            truncated_rate=0.0,
            summary={"total_cases": 2},
            cases=[
                {"sample_id": "q2", "round": 1, "is_right": False},
                {"sample_id": "q1", "round": 1, "is_right": True},
            ],
        )
        st, doc_shuf = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa5},{sb5}&max_accuracy_drop_pp=1&view=summary",
        )
        assert st == 200
        assert doc_shuf["verdict"] == "pass" and doc_shuf["exit_code"] == 0
        assert doc_shuf["correctness"][0]["paired_count"] == 2
        assert doc_shuf["correctness"][0]["regressed"] == 0

        # 6. Changing ONLY model, num_shots, override_payload, num_questions, prompt_template_digest, or seed -> never paired, incomplete/2
        conflict_mutations = [
            ("model", {"model": "other-model"}),
            ("num_shots", {"num_shots": 0}),
            ("sampling", {"sampling": {"temperature": 0.7}}),
            ("override_payload", {"override_payload": '{"temperature": 0.7}'}),
            ("num_questions", {"num_questions": 20}),
            ("prompt_template_digest", {"prompt_template_digest": "sha256:tpl2"}),
            ("seed", {"seed": 99}),
        ]
        for idx, (label, mut) in enumerate(conflict_mutations):
            s_left = server.store.upsert_online_session(
                base_url=f"http://10.3.6.{idx * 2 + 1}:30000",
                mode="external",
                name=f"c-l-{label}",
                model="demo-model",
                force_new=True,
            )["session_id"]
            s_right = server.store.upsert_online_session(
                base_url=f"http://10.3.6.{idx * 2 + 2}:30000",
                mode="external",
                name=f"c-r-{label}",
                model=mut.get("model", "demo-model"),
                force_new=True,
            )["session_id"]
            cand_snap = dict(base_snap)
            if "override_payload" in mut:
                cand_snap.pop("sampling", None)
                cand_snap["override_payload"] = mut["override_payload"]
            else:
                cand_snap.update(mut)
            server.store.add_correctness_run(
                session_id=s_left,
                eval_type="dataset",
                suite_name="gsm8k",
                passed=None,
                status="ok",
                dataset_version="v1",
                config_snapshot=base_snap,
                correct_rate=1.0,
                wrong_rate=0.0,
                failed_rate=0.0,
                truncated_rate=0.0,
                summary={"total_cases": 1},
                cases=[{"sample_id": "q1", "round": 1, "is_right": True}],
            )
            server.store.add_correctness_run(
                session_id=s_right,
                eval_type="dataset",
                suite_name="gsm8k",
                passed=None,
                status="ok",
                dataset_version="v1",
                config_snapshot=cand_snap,
                correct_rate=1.0,
                wrong_rate=0.0,
                failed_rate=0.0,
                truncated_rate=0.0,
                summary={"total_cases": 1},
                cases=[{"sample_id": "q1", "round": 1, "is_right": True}],
            )
            st, doc_conf = _http_json(
                opener,
                f"{base}/api/compare?sessions={s_left},{s_right}&max_accuracy_drop_pp=1&view=summary",
            )
            assert st == 200, label
            assert (
                doc_conf["verdict"] == "incomplete"
            ), f"{label}: expected incomplete, got {doc_conf['verdict']}"
            assert doc_conf["passed"] is None, label
            assert doc_conf["exit_code"] == 2, label
            # Both sides' scores are still preserved and NOT paired into a single comparable row
            paired_ds = [
                c
                for c in doc_conf["correctness"]
                if c["eval_type"] == "dataset"
                and c.get("baseline_eval_id")
                and c.get("candidate_eval_id")
            ]
            assert paired_ds == [], f"{label} should not pair into one group"
            assert any(
                u.get("kind") == "eval_dataset" and u.get("reason")
                for u in doc_conf["unmatched"]
            ), label
    finally:
        server.stop()


def test_r05_numerical_provenance_no_implicit_self_compare_and_offline_capture(
    tmp_path,
):
    """R05: Eliminate implicit self-comparison, enforce ref_base_url on hidden_states, verify provenance (incl. same-URL sequential deploys & offline paired logits captures)."""
    server, base = _make_server(tmp_path)
    opener = _opener_for_url(base)
    backend_a = _ConfigurableMockBackend(logprob_shift=0.0)
    backend_b_same = _ConfigurableMockBackend(logprob_shift=0.0)
    backend_b_drift = _ConfigurableMockBackend(logprob_shift=-0.25)
    for b in (backend_a, backend_b_same, backend_b_drift):
        b.start()

    try:
        # 1. eval_hidden_states WITHOUT ref_base_url MUST fail validation before enqueuing!
        st_hs_val, err_hs_val = _http_json(
            opener,
            f"{base}/api/jobs/validate",
            "POST",
            {"job_type": "eval_hidden_states", "params": {"atol": 0.01}},
        )
        assert st_hs_val == 400
        assert err_hs_val["code"] == "missing_field"
        assert "ref_base_url" in (err_hs_val.get("field") or "")

        # 2. eval_logits WITHOUT ref_base_url captures ONLY target (passed=None, reference_mode='capture', ref_base_url=None)
        st, j_cap_b = _http_json(
            opener,
            f"{base}/api/jobs",
            "POST",
            {
                "base_url": backend_b_same.base_url,
                "model": "demo-model",
                "revision": "rev-b",
                "job_type": "eval_logits",
                "params": {
                    "model": "demo-model",
                    "max_tokens": 1,
                    "top_logprobs": 2,
                    "atol": 0.01,
                },
            },
        )
        assert st == 200
        done_cap_b = _wait_terminal(opener, base, j_cap_b["job_id"])
        assert done_cap_b["status"] == "succeeded", done_cap_b.get("logs_text")
        assert done_cap_b["result_passed"] is None
        sb_cap = done_cap_b["session_id"]
        st, ev_cap_b = _http_json(
            opener, f"{base}/api/evals/{done_cap_b['eval_ids'][0]}"
        )
        assert st == 200
        assert ev_cap_b["passed"] is None
        assert ev_cap_b["ref_base_url"] is None
        assert ev_cap_b["summary"]["reference_mode"] == "capture"

        # Unreferenced capture vs another session without baseline capture -> incomplete/2 (NEVER pass!)
        sa_empty = server.store.upsert_online_session(
            base_url=backend_a.base_url,
            mode="external",
            name="base-empty",
            model="demo-model",
            revision="rev-a",
            force_new=True,
        )["session_id"]
        st, cmp_no_ref = _http_json(
            opener, f"{base}/api/compare?sessions={sa_empty},{sb_cap}&view=summary"
        )
        assert st == 200
        assert cmp_no_ref["verdict"] == "incomplete"
        assert cmp_no_ref["passed"] is None
        assert cmp_no_ref["exit_code"] == 2

        # 3. Wrong ref_base_url with passed=True -> reference_matches_baseline=False AND NEVER overall pass!
        sa_ref = server.store.upsert_online_session(
            base_url="http://10.5.1.1:30000",
            mode="external",
            name="s-ref-a",
            model="demo-model",
            revision="v1",
            force_new=True,
        )["session_id"]
        sb_wrong = server.store.upsert_online_session(
            base_url="http://10.5.1.2:30000",
            mode="external",
            name="s-wrong-b",
            model="demo-model",
            revision="v2",
            force_new=True,
        )["session_id"]
        server.store.add_correctness_run(
            session_id=sb_wrong,
            eval_type="logits",
            suite_name="eval-logits",
            passed=True,
            status="ok",
            ref_base_url="http://10.5.9.9:30000",
            summary={
                "max_abs_diff": 0.0,
                "token_match_rate": 1.0,
                "reference_mode": "live",
                "reference_url": "http://10.5.9.9:30000",
            },
        )
        st, cmp_wrong = _http_json(
            opener, f"{base}/api/compare?sessions={sa_ref},{sb_wrong}&view=summary"
        )
        assert st == 200
        assert cmp_wrong["correctness"][0]["reference_matches_baseline"] is False
        assert cmp_wrong["verdict"] == "incomplete"
        assert cmp_wrong["passed"] is None
        assert cmp_wrong["exit_code"] == 2

        # 4. Baseline-only logits record (passed=True on baseline, absent on candidate) -> incomplete/2
        sb_empty = server.store.upsert_online_session(
            base_url="http://10.5.1.3:30000",
            mode="external",
            name="s-empty-b",
            model="demo-model",
            revision="v2",
            force_new=True,
        )["session_id"]
        server.store.add_correctness_run(
            session_id=sa_ref,
            eval_type="logits",
            suite_name="eval-logits",
            passed=True,
            status="ok",
            ref_base_url="http://10.5.0.1:30000",
            summary={
                "max_abs_diff": 0.0,
                "token_match_rate": 1.0,
                "reference_mode": "live",
            },
        )
        st, cmp_base_only = _http_json(
            opener, f"{base}/api/compare?sessions={sa_ref},{sb_empty}&view=summary"
        )
        assert st == 200
        assert cmp_base_only["verdict"] == "incomplete"
        assert cmp_base_only["passed"] is None
        assert cmp_base_only["exit_code"] == 2

        # 5. Valid live reference pass & out-of-tolerance fail (distinct endpoints)
        st, j_pass = _http_json(
            opener,
            f"{base}/api/jobs",
            "POST",
            {
                "base_url": backend_b_same.base_url,
                "model": "demo-model",
                "revision": "v2-pass",
                "force_new_session": True,
                "job_type": "eval_logits",
                "params": {
                    "model": "demo-model",
                    "ref_base_url": backend_a.base_url,
                    "max_tokens": 1,
                    "top_logprobs": 2,
                    "atol": 0.01,
                },
            },
        )
        assert st == 200
        done_pass = _wait_terminal(opener, base, j_pass["job_id"])
        assert done_pass["status"] == "succeeded" and done_pass["result_passed"] is True
        st, cmp_live_pass = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa_empty},{done_pass['session_id']}&view=summary",
        )
        assert st == 200
        assert (
            cmp_live_pass["verdict"] == "pass"
            and cmp_live_pass["exit_code"] == 0
            and cmp_live_pass["passed"] is True
        )
        assert cmp_live_pass["correctness"][0]["reference_matches_baseline"] is True

        st, j_fail = _http_json(
            opener,
            f"{base}/api/jobs",
            "POST",
            {
                "base_url": backend_b_drift.base_url,
                "model": "demo-model",
                "revision": "v2-drift",
                "force_new_session": True,
                "job_type": "eval_logits",
                "params": {
                    "model": "demo-model",
                    "ref_base_url": backend_a.base_url,
                    "max_tokens": 1,
                    "top_logprobs": 2,
                    "atol": 0.01,
                },
            },
        )
        assert st == 200
        done_fail = _wait_terminal(opener, base, j_fail["job_id"])
        assert (
            done_fail["status"] == "succeeded" and done_fail["result_passed"] is False
        )
        st, cmp_live_fail = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa_empty},{done_fail['session_id']}&view=summary",
        )
        assert st == 200
        assert (
            cmp_live_fail["verdict"] == "fail"
            and cmp_live_fail["exit_code"] == 1
            and cmp_live_fail["passed"] is False
        )

        # 6. Same URL deployed sequentially (v1 then v2):
        #    (a) URL equality alone WITHOUT ref_revision/ref_session_id/ref_eval_id/ref_file_digest -> incomplete/2!
        s_same_v1 = server.store.upsert_online_session(
            base_url="http://10.5.5.1:30000",
            mode="external",
            name="same-v1",
            model="demo-model",
            revision="v1",
            force_new=True,
        )["session_id"]
        s_same_v2 = server.store.upsert_online_session(
            base_url="http://10.5.5.1:30000",
            mode="external",
            name="same-v2",
            model="demo-model",
            revision="v2",
            force_new=True,
        )["session_id"]
        server.store.add_correctness_run(
            session_id=s_same_v2,
            eval_type="logits",
            suite_name="eval-logits",
            passed=True,
            status="ok",
            ref_base_url="http://10.5.5.1:30000",
            summary={
                "max_abs_diff": 0.0,
                "token_match_rate": 1.0,
                "reference_mode": "live",
            },
        )
        st, cmp_same_ambig = _http_json(
            opener, f"{base}/api/compare?sessions={s_same_v1},{s_same_v2}&view=summary"
        )
        assert st == 200
        assert cmp_same_ambig["correctness"][0]["reference_matches_baseline"] is False
        assert (
            cmp_same_ambig["verdict"] == "incomplete"
            and cmp_same_ambig["exit_code"] == 2
        )

        #    (b) Offline paired captures on the SAME URL (v1 capture vs v2 capture): verified pass AND verified drift fail!
        st, j_cap_a = _http_json(
            opener,
            f"{base}/api/jobs",
            "POST",
            {
                "base_url": backend_a.base_url,
                "model": "demo-model",
                "revision": "seq-v1",
                "force_new_session": True,
                "job_type": "eval_logits",
                "params": {
                    "model": "demo-model",
                    "max_tokens": 1,
                    "top_logprobs": 2,
                    "atol": 0.01,
                },
            },
        )
        assert st == 200
        done_cap_a = _wait_terminal(opener, base, j_cap_a["job_id"])
        assert (
            done_cap_a["status"] == "succeeded" and done_cap_a["result_passed"] is None
        )

        # Compare capture A (logprob_shift=0.0) vs capture B (logprob_shift=0.0) -> verified PASS!
        st, cmp_off_pass = _http_json(
            opener,
            f"{base}/api/compare?sessions={done_cap_a['session_id']},{sb_cap}&view=summary",
        )
        assert st == 200
        assert (
            cmp_off_pass["verdict"] == "pass"
            and cmp_off_pass["exit_code"] == 0
            and cmp_off_pass["passed"] is True
        )
        assert cmp_off_pass["correctness"][0]["reference_matches_baseline"] is True

        # Capture on drifted backend -> compare capture A vs capture drifted -> verified FAIL!
        st, j_cap_drift = _http_json(
            opener,
            f"{base}/api/jobs",
            "POST",
            {
                "base_url": backend_b_drift.base_url,
                "model": "demo-model",
                "revision": "seq-v2-drift",
                "force_new_session": True,
                "job_type": "eval_logits",
                "params": {
                    "model": "demo-model",
                    "max_tokens": 1,
                    "top_logprobs": 2,
                    "atol": 0.01,
                },
            },
        )
        assert st == 200
        done_cap_drift = _wait_terminal(opener, base, j_cap_drift["job_id"])
        assert (
            done_cap_drift["status"] == "succeeded"
            and done_cap_drift["result_passed"] is None
        )
        st, cmp_off_fail = _http_json(
            opener,
            f"{base}/api/compare?sessions={done_cap_a['session_id']},{done_cap_drift['session_id']}&view=summary",
        )
        assert st == 200
        assert (
            cmp_off_fail["verdict"] == "fail"
            and cmp_off_fail["exit_code"] == 1
            and cmp_off_fail["passed"] is False
        )
        assert cmp_off_fail["correctness"][0]["reference_matches_baseline"] is True
    finally:
        server.stop()
        for b in (backend_a, backend_b_same, backend_b_drift):
            b.stop()


def test_r07_compare_share_link_summary_and_export_parity(tmp_path):
    """R07: API ui_path, summary, JSON export, HTML export share exact stat, workload scope, job IDs, and rules."""
    import urllib.parse

    server, base = _make_server(tmp_path)
    opener = _opener_for_url(base)
    try:
        sa = server.store.upsert_online_session(
            base_url="http://10.7.1.1:30000",
            mode="external",
            name="r07-base",
            model="demo-model",
            revision="v1",
            force_new=True,
        )["session_id"]
        sb = server.store.upsert_online_session(
            base_url="http://10.7.1.2:30000",
            mode="external",
            name="r07-cand",
            model="demo-model",
            revision="v2",
            force_new=True,
        )["session_id"]
        ja = server.store.create_job(sa, "bench", {"max_concurrency": [8]})["job_id"]
        jb = server.store.create_job(sb, "bench", {"max_concurrency": [8]})["job_id"]

        # TTFT P99: 110 -> 198 ms (+80.0%), while TTFT P95: 100 -> 105 ms (+5.0%)!
        # That guarantees P95 vs P99 produces opposite verdicts under max_ttft_increase_pct=15!
        snap = {
            "model": "demo-model",
            "workload_name": "short",
            "dataset": "random",
            "input_len": 1024,
            "output_len": 256,
            "random_range_ratio": 1.0,
            "cache_ratio": 0.0,
            "num_requests": 20,
            "burstiness": 1.0,
            "seed": 42,
            "num_warmup_requests": 2,
            "disable_flush_cache": False,
        }
        rec_a = {
            "label": "a",
            "mode": "concurrency",
            "max_concurrency": 8,
            "peak_concurrency": 8,
            "request_rate": "inf",
            "summary": {
                "total_requests": 20,
                "successful_requests": 20,
                "failed_requests": 0,
                "output_throughput_tps": 1000.0,
                "total_token_throughput_tps": 1500.0,
                "request_throughput_rps": 10.0,
            },
            "metrics": {
                "ttft_ms": {"mean": 90.0, "p50": 95.0, "p95": 100.0, "p99": 110.0},
                "tpot_ms": {"mean": 15.0, "p50": 16.0, "p95": 20.0, "p99": 25.0},
                "itl_ms": {"mean": 15.0, "p50": 16.0, "p95": 20.0, "p99": 25.0},
                "latency_ms": {"mean": 400.0, "p50": 420.0, "p95": 500.0, "p99": 600.0},
            },
        }
        rec_b = {
            "label": "b",
            "mode": "concurrency",
            "max_concurrency": 8,
            "peak_concurrency": 8,
            "request_rate": "inf",
            "summary": {
                "total_requests": 20,
                "successful_requests": 20,
                "failed_requests": 0,
                "output_throughput_tps": 1000.0,
                "total_token_throughput_tps": 1500.0,
                "request_throughput_rps": 10.0,
            },
            "metrics": {
                "ttft_ms": {"mean": 95.0, "p50": 98.0, "p95": 105.0, "p99": 198.0},
                "tpot_ms": {"mean": 15.0, "p50": 16.0, "p95": 20.0, "p99": 25.0},
                "itl_ms": {"mean": 15.0, "p50": 16.0, "p95": 20.0, "p99": 25.0},
                "latency_ms": {"mean": 400.0, "p50": 420.0, "p95": 500.0, "p99": 600.0},
            },
        }
        server.store.add_bench_run(
            session_id=sa,
            job_id=ja,
            yaml_record=rec_a,
            workload="short",
            config_snapshot=snap,
        )
        server.store.add_bench_run(
            session_id=sb,
            job_id=jb,
            yaml_record=rec_b,
            workload="short",
            config_snapshot=snap,
        )

        # Extra unilateral workload 'extra_long' on A only to test workload scope filter parity!
        snap_extra = {**snap, "workload_name": "extra_long", "input_len": 4096}
        server.store.add_bench_run(
            session_id=sa,
            job_id=ja,
            yaml_record=rec_a,
            workload="extra_long",
            config_snapshot=snap_extra,
        )

        qs = (
            f"sessions={sa},{sb}&baseline_job_id={ja}&candidate_job_id={jb}"
            "&workload=short&stat=p99&max_ttft_increase_pct=15"
        )
        st, doc = _http_json(opener, f"{base}/api/compare?{qs}&view=summary")
        assert st == 200
        assert doc["verdict"] == "fail"
        assert doc["exit_code"] == 1
        assert doc["passed"] is False
        assert doc["stat"] == "p99"
        assert doc["workload"] == "short"
        assert doc["rules"] == {"max_ttft_increase_pct": 15.0}
        assert doc["matched"][0]["ttft_ms"]["p99"]["delta_pct"] == 80.0
        assert len(doc["triggered_rules"]) == 1
        assert "80" in doc["triggered_rules"][0]["message"]
        assert "15" in doc["triggered_rules"][0]["message"]

        # ui_path carries ALL exact parameters (base, candidate, base_job, cand_job, workload, stat, rules)
        parsed_ui = urllib.parse.urlsplit(doc["ui_path"])
        ui_q = urllib.parse.parse_qs(parsed_ui.query)
        assert parsed_ui.path == "/studio"
        assert ui_q["view"] == ["compare"]
        assert ui_q["base"] == [sa]
        assert ui_q["candidate"] == [sb]
        assert ui_q["base_job"] == [ja]
        assert ui_q["cand_job"] == [jb]
        assert ui_q["workload"] == ["short"]
        assert ui_q["stat"] == ["p99"]
        assert ui_q["max_ttft_increase_pct"] == ["15"]

        # Export JSON & HTML carry the exact same scope, P99, +80%, 15% threshold, and fail verdict
        st, exp_json = _http_json(opener, f"{base}/api/compare/export?{qs}&format=json")
        assert st == 200
        assert (
            exp_json["verdict"] == "fail"
            and exp_json["stat"] == "p99"
            and exp_json["workload"] == "short"
        )
        assert exp_json["rules"] == {"max_ttft_increase_pct": 15.0}
        assert exp_json["triggered_rules"] == doc["triggered_rules"]

        with opener.open(
            f"{base}/api/compare/export?{qs}&format=html", timeout=5
        ) as resp:
            assert resp.status == 200
            exp_html = resp.read().decode("utf-8")
        assert "P99" in exp_html
        assert "+80.00%" in exp_html
        assert "max_ttft_increase_pct=15" in exp_html
        assert "fail" in exp_html.lower()

        # Clearing rules returns observed / 0
        st, doc_obs = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa},{sb}&baseline_job_id={ja}&candidate_job_id={jb}&workload=short&stat=p99&view=summary",
        )
        assert st == 200
        assert (
            doc_obs["verdict"] == "observed"
            and doc_obs["passed"] is None
            and doc_obs["exit_code"] == 0
        )
    finally:
        server.stop()


def test_r08_agent_query_compare_metrics_zero_values_and_verdict_parity(tmp_path):
    """R08: query_compare.py reads request_rate, nested stat metrics (incl. 0 & missing), regressed fields, and server verdict."""
    import importlib.util
    import io
    from contextlib import redirect_stdout
    from pathlib import Path

    script_path = (
        Path(__file__).resolve().parents[2]
        / "examples"
        / "studio_agent"
        / "query_compare.py"
    )
    spec = importlib.util.spec_from_file_location(
        "studio_agent_query_compare", script_path
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def _run_cli(argv: list[str]) -> tuple[int, str]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = mod.main(argv)
        return rc, buf.getvalue()

    server, base = _make_server(tmp_path)
    try:
        sa = server.store.upsert_online_session(
            base_url="http://10.8.1.1:30000",
            mode="external",
            name="r08-base",
            model="demo-model",
            revision="rev-a",
            force_new=True,
        )["session_id"]
        sb = server.store.upsert_online_session(
            base_url="http://10.8.1.2:30000",
            mode="external",
            name="r08-cand",
            model="demo-model",
            revision="rev-b",
            force_new=True,
        )["session_id"]

        snap_common = {
            "model": "demo-model",
            "dataset": "random",
            "input_len": 1024,
            "output_len": 256,
            "random_range_ratio": 1.0,
            "cache_ratio": 0.0,
            "num_requests": 20,
            "burstiness": 1.0,
            "seed": 42,
            "num_warmup_requests": 0,
            "disable_flush_cache": False,
        }

        # 1) Open-loop QPS point (request_rate=5.0, max_concurrency=None): TTFT P99 110 -> 198 ms (+80%), TPOT P99 20 -> 24 ms
        rec_qps_a = {
            "label": "qps-a",
            "mode": "qps",
            "max_concurrency": None,
            "peak_concurrency": 6,
            "request_rate": 5.0,
            "summary": {
                "total_requests": 20,
                "successful_requests": 20,
                "failed_requests": 0,
                "output_throughput_tps": 900.0,
                "total_token_throughput_tps": 1200.0,
                "request_throughput_rps": 5.0,
            },
            "metrics": {
                "ttft_ms": {"mean": 90.0, "p50": 95.0, "p95": 100.0, "p99": 110.0},
                "tpot_ms": {"mean": 14.0, "p50": 15.0, "p95": 18.0, "p99": 20.0},
                "itl_ms": {"mean": 14.0, "p50": 15.0, "p95": 18.0, "p99": 20.0},
                "latency_ms": {"mean": 300.0, "p50": 320.0, "p95": 350.0, "p99": 400.0},
            },
        }
        rec_qps_b = {
            **rec_qps_a,
            "label": "qps-b",
            "metrics": {
                "ttft_ms": {"mean": 92.0, "p50": 96.0, "p95": 105.0, "p99": 198.0},
                "tpot_ms": {"mean": 15.0, "p50": 16.0, "p95": 19.0, "p99": 24.0},
                "itl_ms": {"mean": 15.0, "p50": 16.0, "p95": 19.0, "p99": 24.0},
                "latency_ms": {"mean": 310.0, "p50": 330.0, "p95": 360.0, "p99": 500.0},
            },
        }
        server.store.add_bench_run(
            session_id=sa,
            yaml_record=rec_qps_a,
            workload="open_qps",
            config_snapshot={**snap_common, "workload_name": "open_qps"},
        )
        server.store.add_bench_run(
            session_id=sb,
            yaml_record=rec_qps_b,
            workload="open_qps",
            config_snapshot={**snap_common, "workload_name": "open_qps"},
        )

        # 2) Concurrency-only point with explicit numeric 0 values and missing tpot_ms
        rec_zero_a = {
            "label": "zero-a",
            "mode": "concurrency",
            "max_concurrency": 8,
            "peak_concurrency": 8,
            "request_rate": "inf",
            "summary": {
                "total_requests": 20,
                "successful_requests": 20,
                "failed_requests": 0,
                "output_throughput_tps": 0.0,
                "total_token_throughput_tps": 0.0,
                "request_throughput_rps": 10.0,
            },
            "metrics": {
                "ttft_ms": {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0},
                "latency_ms": {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0},
            },
        }
        rec_zero_b = {
            **rec_zero_a,
            "label": "zero-b",
        }
        server.store.add_bench_run(
            session_id=sa,
            yaml_record=rec_zero_a,
            workload="conc_zero",
            config_snapshot={**snap_common, "workload_name": "conc_zero"},
        )
        server.store.add_bench_run(
            session_id=sb,
            yaml_record=rec_zero_b,
            workload="conc_zero",
            config_snapshot={**snap_common, "workload_name": "conc_zero"},
        )

        # 3) Dataset eval with 1 regressed sample
        ds_snap = {
            "model": "demo-model",
            "dataset": "gsm8k",
            "dataset_version": "v1",
            "num_shots": 4,
            "num_questions": 2,
            "prompt_template_digest": "sha256:r08",
            "sampling": {"temperature": 0.0},
            "override_payload_digest": "sha256:none",
            "seed": 42,
            "max_concurrency": 4,
            "repeat": 1,
        }
        ev_a = server.store.add_correctness_run(
            session_id=sa,
            eval_type="dataset",
            suite_name="gsm8k",
            status="ok",
            passed=None,
            dataset_version="v1",
            config_snapshot=ds_snap,
            correct_rate=1.0,
            summary={"rounds": [{"round": 1, "correct_rate": 1.0, "total": 2}]},
            cases=[
                {
                    "index": 0,
                    "round": 1,
                    "sample_id": "q1",
                    "is_right": True,
                    "is_failed": False,
                },
                {
                    "index": 1,
                    "round": 1,
                    "sample_id": "q2",
                    "is_right": True,
                    "is_failed": False,
                },
            ],
        )
        ev_b = server.store.add_correctness_run(
            session_id=sb,
            eval_type="dataset",
            suite_name="gsm8k",
            status="ok",
            passed=None,
            dataset_version="v1",
            config_snapshot=ds_snap,
            correct_rate=0.5,
            summary={"rounds": [{"round": 1, "correct_rate": 0.5, "total": 2}]},
            cases=[
                {
                    "index": 0,
                    "round": 1,
                    "sample_id": "q1",
                    "is_right": True,
                    "is_failed": False,
                },
                {
                    "index": 1,
                    "round": 1,
                    "sample_id": "q2",
                    "is_right": False,
                    "is_failed": False,
                },
            ],
        )

        # Verify all 4 stats (mean, p50, p95, p99) in both text and JSON modes
        for stat_name, expected_ttft_a, expected_ttft_b in [
            ("mean", "90.0", "92.0"),
            ("p50", "95.0", "96.0"),
            ("p95", "100.0", "105.0"),
            ("p99", "110.0", "198.0"),
        ]:
            rc_txt, txt = _run_cli(
                [
                    "--studio",
                    base,
                    "--model",
                    "demo-model",
                    "--baseline-rev",
                    "rev-a",
                    "--candidate-rev",
                    "rev-b",
                    "--stat",
                    stat_name,
                    "--max-ttft-increase-pct",
                    "15",
                ]
            )
            assert rc_txt == 0
            assert "qps=5.0" in txt or "request_rate=5.0" in txt or "qps=5" in txt
            assert "qps=None" not in txt
            assert f"ttft_{stat_name}: {expected_ttft_a} -> {expected_ttft_b} ms" in txt
            assert f"ttft_{stat_name}: None -> None" not in txt
            # Zero values preserved for conc_zero (not None!)
            assert f"ttft_{stat_name}: 0.0 -> 0.0 ms" in txt
            # Missing tpot_ms handled gracefully without crashing or confusing with 0
            assert f"tpot_{stat_name}: N/A -> N/A ms" in txt
            # Regressed case shows actual True -> False (not None -> None!)
            assert "sample_id=q2" in txt
            assert "baseline=True -> candidate=False" in txt
            assert "baseline=None -> candidate=None" not in txt

            rc_json, jtxt = _run_cli(
                [
                    "--studio",
                    base,
                    "--model",
                    "demo-model",
                    "--baseline-rev",
                    "rev-a",
                    "--candidate-rev",
                    "rev-b",
                    "--stat",
                    stat_name,
                    "--max-ttft-increase-pct",
                    "15",
                    "--json",
                ]
            )
            assert rc_json == 0
            jdoc = json.loads(jtxt)
            assert jdoc["ok"] is True
            assert jdoc["selection"]["baseline_session_id"] == sa
            assert jdoc["selection"]["candidate_session_id"] == sb
            assert jdoc["regressed_cases"][0]["baseline_eval_id"] == ev_a["eval_id"]
            assert jdoc["regressed_cases"][0]["candidate_eval_id"] == ev_b["eval_id"]
            assert jdoc["regressed_cases"][0]["total_regressed"] == 1
            # F03: Unscoped query includes `conc_zero` (TTFT baseline=0.0), so max_ttft_increase_pct
            # cannot be evaluated on every matched load point -> overall verdict is incomplete/2
            # while p99 still preserves the triggered rule on `open_qps`!
            assert jdoc["comparison"]["verdict"] == "incomplete"
            assert jdoc["comparison"]["exit_code"] == 2
            if stat_name == "p99":
                assert len(jdoc["comparison"]["triggered_rules"]) == 1
            else:
                assert len(jdoc["comparison"]["triggered_rules"]) == 0

            # Scoped to `open_qps` (non-zero baseline TTFT): mean/p50/p95 -> pass/0, p99 -> fail/1!
            rc_sc_txt, sc_txt = _run_cli(
                [
                    "--studio",
                    base,
                    "--model",
                    "demo-model",
                    "--baseline-rev",
                    "rev-a",
                    "--candidate-rev",
                    "rev-b",
                    "--workload",
                    "open_qps",
                    "--stat",
                    stat_name,
                    "--max-ttft-increase-pct",
                    "15",
                ]
            )
            assert rc_sc_txt == 0
            rc_sc, sc_jtxt = _run_cli(
                [
                    "--studio",
                    base,
                    "--model",
                    "demo-model",
                    "--baseline-rev",
                    "rev-a",
                    "--candidate-rev",
                    "rev-b",
                    "--workload",
                    "open_qps",
                    "--stat",
                    stat_name,
                    "--max-ttft-increase-pct",
                    "15",
                    "--json",
                ]
            )
            assert rc_sc == 0
            sc_doc = json.loads(sc_jtxt)
            if stat_name == "p99":
                assert sc_doc["comparison"]["verdict"] == "fail"
                assert sc_doc["comparison"]["exit_code"] == 1
                assert "fail" in sc_txt.lower()
                assert "stat=p99" in (sc_doc["studio_url"] or "")
                assert "max_ttft_increase_pct=15" in (sc_doc["studio_url"] or "")
            else:
                assert sc_doc["comparison"]["verdict"] == "pass"
                assert sc_doc["comparison"]["exit_code"] == 0

        # Distinguish fail vs incomplete directly: add an unmatched workload (distinct load point) on B -> verdict='incomplete', exit_code=2
        server.store.add_bench_run(
            session_id=sb,
            yaml_record={**rec_qps_b, "request_rate": 20.0},
            workload="only_on_b",
            config_snapshot={
                **snap_common,
                "workload_name": "only_on_b",
                "input_len": 4096,
            },
        )
        rc_inc_txt, inc_txt = _run_cli(
            [
                "--studio",
                base,
                "--baseline-session",
                sa,
                "--candidate-session",
                sb,
                "--stat",
                "p99",
                "--max-ttft-increase-pct",
                "15",
            ]
        )
        assert rc_inc_txt == 0
        assert "incomplete" in inc_txt.lower()
        assert "exit_code=2" in inc_txt or "exit_code: 2" in inc_txt
        rc_inc_json, inc_jtxt = _run_cli(
            [
                "--studio",
                base,
                "--baseline-session",
                sa,
                "--candidate-session",
                sb,
                "--stat",
                "p99",
                "--max-ttft-increase-pct",
                "15",
                "--json",
            ]
        )
        assert rc_inc_json == 0
        inc_doc = json.loads(inc_jtxt)
        assert inc_doc["ok"] is True
        assert inc_doc["comparison"]["verdict"] == "incomplete"
        assert inc_doc["comparison"]["exit_code"] == 2
        assert inc_doc["comparison"]["incomparable_reason"]
    finally:
        server.stop()


def test_r10_streaming_eval_cases_shuffled_missing_and_no_full_load(tmp_path):
    """R10: Streaming/indexed pairing handles shuffled order, missing samples, duplicates, multi-round, legacy fallback, lossless paging without full-body load."""
    server, base = _make_server(tmp_path)
    try:
        sa = server.store.upsert_online_session(
            base_url="http://10.10.1.1:30000",
            mode="external",
            name="r10-base",
            model="m",
            revision="v1",
            force_new=True,
        )["session_id"]
        sb = server.store.upsert_online_session(
            base_url="http://10.10.1.2:30000",
            mode="external",
            name="r10-cand",
            model="m",
            revision="v2",
            force_new=True,
        )["session_id"]
        snap = {
            "model": "m",
            "dataset": "gsm8k",
            "dataset_version": "v1",
            "num_shots": 4,
            "num_questions": 8,
            "prompt_template_digest": "d",
            "sampling": {"temperature": 0.0},
            "override_payload_digest": "none",
            "seed": 42,
            "max_concurrency": 4,
            "repeat": 1,
        }
        # Shuffled order, missing on both sides, duplicate in candidate, failed & truncated flags
        base_cases = [
            {
                "index": 0,
                "round": 1,
                "sample_id": "s0",
                "answer_text": "base_0",
                "is_right": True,
                "is_failed": False,
            },
            {
                "index": 1,
                "round": 1,
                "sample_id": "s1",
                "answer_text": "base_1",
                "is_right": True,
                "is_failed": False,
            },
            {
                "index": 2,
                "round": 1,
                "sample_id": "s2",
                "answer_text": "base_2",
                "is_right": False,
                "is_failed": False,
            },
            {
                "index": 3,
                "round": 1,
                "sample_id": "s3",
                "answer_text": "base_3",
                "is_right": False,
                "is_failed": False,
            },
            {
                "index": 4,
                "round": 1,
                "sample_id": "s4",
                "answer_text": "base_4",
                "is_right": True,
                "is_failed": False,
                "finish_reason": "length",
            },
            {
                "index": 5,
                "round": 1,
                "sample_id": "s5_only_base",
                "answer_text": "base_5",
                "is_right": True,
                "is_failed": False,
            },
        ]
        cand_cases = [
            {
                "index": 6,
                "round": 1,
                "sample_id": "s6_only_cand",
                "answer_text": "cand_6",
                "is_right": True,
                "is_failed": False,
            },
            {
                "index": 4,
                "round": 1,
                "sample_id": "s4",
                "answer_text": "cand_4",
                "is_right": False,
                "is_failed": True,
            },
            {
                "index": 3,
                "round": 1,
                "sample_id": "s3",
                "answer_text": "cand_3",
                "is_right": False,
                "is_failed": False,
            },
            {
                "index": 2,
                "round": 1,
                "sample_id": "s2",
                "answer_text": "cand_2",
                "is_right": True,
                "is_failed": False,
            },
            {
                "index": 1,
                "round": 1,
                "sample_id": "s1",
                "answer_text": "cand_1",
                "is_right": False,
                "is_failed": False,
            },
            {
                "index": 1,
                "round": 1,
                "sample_id": "s1",
                "answer_text": "cand_1_dup",
                "is_right": True,
                "is_failed": False,
            },
            {
                "index": 0,
                "round": 1,
                "sample_id": "s0",
                "answer_text": "cand_0",
                "is_right": True,
                "is_failed": False,
            },
        ]
        ev_a = server.store.add_correctness_run(
            session_id=sa,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            dataset_version="v1",
            config_snapshot=snap,
            correct_rate=4 / 6,
            summary={"rounds": [{"round": 1, "correct_rate": 4 / 6, "total": 6}]},
            cases=base_cases,
        )
        ev_b = server.store.add_correctness_run(
            session_id=sb,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            dataset_version="v1",
            config_snapshot=snap,
            correct_rate=3 / 6,
            summary={"rounds": [{"round": 1, "correct_rate": 3 / 6, "total": 6}]},
            cases=cand_cases,
        )

        orig_load_all = server.store.load_all_eval_cases
        calls = 0

        def _spy(eid: str):
            nonlocal calls
            calls += 1
            return orig_load_all(eid)

        server.store.load_all_eval_cases = _spy  # type: ignore[method-assign]
        try:
            summary = server.store.compare_sessions([sa, sb], view="summary")
            corr = summary["correctness"][0]
            assert corr["paired_count"] == 5
            assert corr["regressed"] == 2  # s1 and s4
            assert corr["improved"] == 1  # s2
            assert corr["both_right"] == 1  # s0
            assert corr["both_wrong"] == 1  # s3
            assert corr["missing"] == 2  # s5_only_base and s6_only_cand
            assert corr["failed_candidate"] == 1  # s4 candidate failed
            assert corr["failed_baseline"] == 0
            assert corr["truncated_baseline"] == 1

            # Paginate ALL cases with limit=2 and verify exact order, bodies, counts, zero omissions/dups
            collected: list[dict] = []
            cur = None
            while True:
                pg = server.store.get_eval_cases(
                    ev_b["eval_id"],
                    baseline_eval_id=ev_a["eval_id"],
                    change="all",
                    limit=2,
                    cursor=cur,
                )
                assert pg is not None
                assert pg["counts"]["regressed"] == corr["regressed"]
                assert pg["counts"]["improved"] == corr["improved"]
                assert pg["counts"]["both_right"] == corr["both_right"]
                assert pg["counts"]["both_wrong"] == corr["both_wrong"]
                assert pg["counts"]["missing"] == corr["missing"]
                assert pg["counts"]["paired"] == corr["paired_count"]
                collected.extend(pg["cases"])
                if not pg["has_more"]:
                    break
                cur = pg["next_cursor"]
            assert [c["sample_id"] for c in collected] == [
                "s0",
                "s1",
                "s2",
                "s3",
                "s4",
                "s5_only_base",
                "s6_only_cand",
            ]
            # Check dedup kept first occurrence of s1 (cand_1, is_right=False)
            s1_row = next(c for c in collected if c["sample_id"] == "s1")
            assert s1_row["change"] == "regressed"
            assert s1_row["candidate"]["answer_text"] == "cand_1"
            assert s1_row["baseline"]["answer_text"] == "base_1"

            # Check change filters: regressed, missing, truncated, failed, changed
            pg_reg = server.store.get_eval_cases(
                ev_b["eval_id"],
                baseline_eval_id=ev_a["eval_id"],
                change="regressed",
                limit=1,
            )
            assert pg_reg["total"] == 2 and [
                c["sample_id"] for c in pg_reg["cases"]
            ] == ["s1"]
            pg_reg2 = server.store.get_eval_cases(
                ev_b["eval_id"],
                baseline_eval_id=ev_a["eval_id"],
                change="regressed",
                limit=1,
                cursor=pg_reg["next_cursor"],
            )
            assert (
                pg_reg2["total"] == 2
                and [c["sample_id"] for c in pg_reg2["cases"]] == ["s4"]
                and not pg_reg2["has_more"]
            )

            pg_miss = server.store.get_eval_cases(
                ev_b["eval_id"],
                baseline_eval_id=ev_a["eval_id"],
                change="missing",
                limit=10,
            )
            assert pg_miss["total"] == 2
            assert {c["sample_id"] for c in pg_miss["cases"]} == {
                "s5_only_base",
                "s6_only_cand",
            }

            pg_trunc = server.store.get_eval_cases(
                ev_b["eval_id"],
                baseline_eval_id=ev_a["eval_id"],
                change="truncated",
                limit=10,
            )
            assert pg_trunc["total"] == 1 and pg_trunc["cases"][0]["sample_id"] == "s4"

            assert calls == 0
        finally:
            server.store.load_all_eval_cases = orig_load_all  # type: ignore[method-assign]
    finally:
        server.stop()


def test_r11_history_server_search_1000_sessions_and_jobs_q_filter(tmp_path):
    """R11: Locate the oldest session by unique revision among 1,000 sessions and search jobs server-side without downloading the whole DB."""
    server, base = _make_server(tmp_path)
    opener = _opener_for_url(base)
    try:
        t_base = time.time() - 5000.0
        oldest_sid = None
        newest_sid = None
        oldest_job_id = None
        # Insert 1,000 sessions with deterministic increasing started_at
        with server.store._lock:
            for i in range(1000):
                sid = f"sess_hist_{i:04d}"
                rev = "rev-oldest-unique-0000" if i == 0 else f"rev-batch-{i % 25:02d}"
                name = f"history-svc-{i:04d}"
                ts = t_base + i
                server.store._conn.execute(
                    "INSERT INTO service_sessions ("
                    "session_id, target_label, name, base_url, metrics_url, mode, status, "
                    "is_baseline, model, revision, labels_json, server_info_json, hardware_info_json, "
                    "notes, started_at, last_seen_at, stopped_at"
                    ") VALUES (?, NULL, ?, ?, NULL, 'external', 'offline', 0, 'hist-model', ?, '{}', '{}', '{}', '', ?, ?, ?)",
                    (
                        sid,
                        name,
                        f"http://10.11.{i // 200}.{i % 200 + 1}:30000",
                        rev,
                        ts,
                        ts,
                        ts,
                    ),
                )
                if i == 0:
                    oldest_sid = sid
                if i == 999:
                    newest_sid = sid
            server.store._conn.commit()
        assert oldest_sid and newest_sid

        oldest_job_id = server.store.create_job(
            oldest_sid, "bench", {"max_concurrency": [4]}
        )["job_id"]
        for i in range(60):
            server.store.create_job(newest_sid, "bench", {"max_concurrency": [8]})

        # Page 1 of sessions (limit=100) does NOT contain the oldest session
        st, p1 = _http_json(opener, f"{base}/api/sessions?limit=100&view=summary")
        assert st == 200
        assert len(p1["sessions"]) == 100 and p1["has_more"] is True
        assert all(s["session_id"] != oldest_sid for s in p1["sessions"])

        # Server-side search by unique revision (exact revision param AND free-text q) finds oldest session in 1 request
        st, by_rev = _http_json(
            opener,
            f"{base}/api/sessions?revision=rev-oldest-unique-0000&view=summary&limit=50",
        )
        assert st == 200
        assert [s["session_id"] for s in by_rev["sessions"]] == [oldest_sid]
        assert by_rev["has_more"] is False

        st, by_q = _http_json(
            opener,
            f"{base}/api/sessions?q=rev-oldest-unique-0000&view=summary&limit=50",
        )
        assert st == 200
        assert [s["session_id"] for s in by_q["sessions"]] == [oldest_sid]
        assert by_q["has_more"] is False

        # Independent detail fetch by ID works even though oldest_sid is outside page 1
        st, detail = _http_json(
            opener, f"{base}/api/sessions/{oldest_sid}?view=summary"
        )
        assert st == 200
        assert detail["session_id"] == oldest_sid
        assert detail["revision"] == "rev-oldest-unique-0000"

        # Server-side compare directly accepts oldest_sid as baseline vs newest_sid
        st, cmp_doc = _http_json(
            opener,
            f"{base}/api/compare?sessions={oldest_sid},{newest_sid}&view=summary",
        )
        assert st == 200
        assert cmp_doc["baseline_session_id"] == oldest_sid
        assert cmp_doc["candidate_session_id"] == newest_sid

        # Page 1 of jobs (limit=50) does NOT contain oldest_job_id, while server-side q finds it directly!
        st, jp1 = _http_json(opener, f"{base}/api/jobs?limit=50")
        assert st == 200
        assert len(jp1["jobs"]) == 50 and jp1["has_more"] is True
        assert all(j["job_id"] != oldest_job_id for j in jp1["jobs"])

        st, jq = _http_json(
            opener, f"{base}/api/jobs?q=rev-oldest-unique-0000&limit=50"
        )
        assert st == 200
        assert [j["job_id"] for j in jq["jobs"]] == [oldest_job_id]
        assert jq["has_more"] is False

        st, jid_q = _http_json(opener, f"{base}/api/jobs?q={oldest_job_id}&limit=50")
        assert st == 200
        assert [j["job_id"] for j in jid_q["jobs"]] == [oldest_job_id]
    finally:
        server.stop()


def test_f01_studio_suite_keeps_all_numerical_evals_independent_of_order(tmp_path):
    """F01: Studio preserves all numerical eval steps within a suite job regardless of step order; strict->loose and loose->strict both fail/1."""
    backend_ref = _MockInferenceBackend(logprob_shift=0.0)
    backend_cand = _MockInferenceBackend(logprob_shift=0.05)
    backend_ref.start()
    backend_cand.start()
    server, base = _make_server(tmp_path)
    opener = _opener_for_url(base)
    try:
        ref_sess = server.store.upsert_online_session(
            base_url=backend_ref.base_url,
            mode="external",
            name="f01-ref",
            model="demo-model",
            revision="rev-a",
            force_new=True,
        )
        cand_sess = server.store.upsert_online_session(
            base_url=backend_cand.base_url,
            mode="external",
            name="f01-cand",
            model="demo-model",
            revision="rev-b",
            force_new=True,
        )
        step_strict = {
            "type": "eval_logits",
            "params": {
                "name": "strict_logits",
                "model": "demo-model",
                "prompt": "Capital of France?",
                "ref_base_url": backend_ref.base_url,
                "ref_session_id": ref_sess["session_id"],
                "max_tokens": 1,
                "top_logprobs": 2,
                "atol": 0.01,
                "rtol": 0.0,
            },
        }
        step_loose = {
            "type": "eval_logits",
            "params": {
                "name": "loose_logits",
                "model": "demo-model",
                "prompt": "Capital of Germany?",
                "ref_base_url": backend_ref.base_url,
                "ref_session_id": ref_sess["session_id"],
                "max_tokens": 1,
                "top_logprobs": 2,
                "atol": 0.1,
                "rtol": 0.0,
            },
        }

        # Submit two suites in opposite step order: (strict -> loose) and (loose -> strict)
        for steps_order in ([step_strict, step_loose], [step_loose, step_strict]):
            st, job = _http_json(
                opener,
                f"{base}/api/jobs",
                method="POST",
                payload={
                    "session_id": cand_sess["session_id"],
                    "job_type": "suite",
                    "params": {"steps": steps_order},
                },
            )
            assert st == 200
            done = _wait_terminal(opener, base, job["job_id"])
            assert done["status"] == "succeeded"
            assert done["result_passed"] is False
            assert len(done["eval_ids"]) == 2

            st, cmp_doc = _http_json(
                opener,
                f"{base}/api/compare?sessions={ref_sess['session_id']},{cand_sess['session_id']}"
                f"&candidate_job_id={done['job_id']}&view=summary",
            )
            assert st == 200
            lg_items = [c for c in cmp_doc["correctness"] if c["eval_type"] == "logits"]
            assert len(lg_items) == 2
            assert {c["candidate_eval_id"] for c in lg_items} == set(done["eval_ids"])
            assert {c["suite_name"] for c in lg_items} == {
                "strict_logits",
                "loose_logits",
            }
            assert cmp_doc["verdict"] == "fail"
            assert cmp_doc["exit_code"] == 1
            assert cmp_doc["passed"] is False

        # Even unnamed duplicate steps inside a single suite job must BOTH be kept and yield fail/1
        unnamed_strict = {
            "type": "eval_logits",
            "params": {
                "model": "demo-model",
                "prompt": "Same prompt",
                "ref_base_url": backend_ref.base_url,
                "ref_session_id": ref_sess["session_id"],
                "max_tokens": 1,
                "top_logprobs": 2,
                "atol": 0.01,
                "rtol": 0.0,
            },
        }
        unnamed_loose = {
            "type": "eval_logits",
            "params": {
                "model": "demo-model",
                "prompt": "Same prompt",
                "ref_base_url": backend_ref.base_url,
                "ref_session_id": ref_sess["session_id"],
                "max_tokens": 1,
                "top_logprobs": 2,
                "atol": 0.1,
                "rtol": 0.0,
            },
        }
        st, j_unnamed = _http_json(
            opener,
            f"{base}/api/jobs",
            method="POST",
            payload={
                "session_id": cand_sess["session_id"],
                "job_type": "suite",
                "params": {"steps": [unnamed_strict, unnamed_loose]},
            },
        )
        assert st == 200
        done_u = _wait_terminal(opener, base, j_unnamed["job_id"])
        assert done_u["result_passed"] is False
        st, cmp_u = _http_json(
            opener,
            f"{base}/api/compare?sessions={ref_sess['session_id']},{cand_sess['session_id']}"
            f"&candidate_job_id={done_u['job_id']}&view=summary",
        )
        assert st == 200
        assert len([c for c in cmp_u["correctness"] if c["eval_type"] == "logits"]) == 2
        assert cmp_u["verdict"] == "fail" and cmp_u["exit_code"] == 1
    finally:
        server.stop()
        backend_ref.stop()
        backend_cand.stop()


def test_f02_logits_capture_real_payload_seed_and_sampling_comparability(tmp_path):
    """F02: Studio sends actual seed (incl. seed=0) in logits request and verifies seed, sampling, prompt, max_tokens, top_logprobs for offline capture comparison."""
    backend_a = _MockInferenceBackend(logprob_shift=0.0)
    backend_small = _MockInferenceBackend(logprob_shift=0.002)
    backend_big = _MockInferenceBackend(logprob_shift=0.05)
    for b in (backend_a, backend_small, backend_big):
        b.start()
    server, base = _make_server(tmp_path)
    opener = _opener_for_url(base)
    try:

        def _run_capture(backend, name: str, extra_params: dict) -> str:
            sess = server.store.upsert_online_session(
                base_url=backend.base_url,
                mode="external",
                name=name,
                model="demo-model",
                revision=name,
                force_new=True,
            )
            st, job = _http_json(
                opener,
                f"{base}/api/jobs",
                method="POST",
                payload={
                    "session_id": sess["session_id"],
                    "job_type": "eval_logits",
                    "params": {
                        "model": "demo-model",
                        "prompt": "What is 2+2?",
                        "max_tokens": 1,
                        "top_logprobs": 3,
                        "atol": 0.01,
                        "rtol": 0.0,
                        **extra_params,
                    },
                },
            )
            assert st == 200
            done = _wait_terminal(opener, base, job["job_id"])
            assert done["status"] == "succeeded" and done["result_passed"] is None
            return sess["session_id"]

        # 1) Seed 42 vs Seed 43 (same temperature=0, identical mock response) -> must send real seed AND return incomplete/2!
        s_seed42 = _run_capture(backend_a, "seed42", {"seed": 42})
        s_seed43 = _run_capture(backend_a, "seed43", {"seed": 43})
        sent_bodies = [
            body
            for path, body in backend_a.recorded_posts
            if path == "/v1/chat/completions"
        ]
        assert sent_bodies[-2].get("seed") == 42
        assert sent_bodies[-1].get("seed") == 43

        st, cmp_seed = _http_json(
            opener, f"{base}/api/compare?sessions={s_seed42},{s_seed43}&view=summary"
        )
        assert st == 200
        assert cmp_seed["verdict"] == "incomplete" and cmp_seed["exit_code"] == 2
        assert "seed" in (cmp_seed["incomparable_reason"] or "").lower()

        # 2) Seed 0 vs Seed 0, temperature 0 vs 0.5 -> must send seed=0 AND return incomplete/2 naming temperature!
        s_t0 = _run_capture(
            backend_a, "t0", {"seed": 0, "override_payload": {"temperature": 0.0}}
        )
        s_t05 = _run_capture(
            backend_a, "t05", {"seed": 0, "override_payload": {"temperature": 0.5}}
        )
        sent_bodies = [
            body
            for path, body in backend_a.recorded_posts
            if path == "/v1/chat/completions"
        ]
        assert sent_bodies[-2].get("seed") == 0
        assert sent_bodies[-1].get("seed") == 0
        assert sent_bodies[-1].get("temperature") == 0.5

        st, cmp_temp = _http_json(
            opener, f"{base}/api/compare?sessions={s_t0},{s_t05}&view=summary"
        )
        assert st == 200
        assert cmp_temp["verdict"] == "incomplete" and cmp_temp["exit_code"] == 2
        assert "temperature" in (cmp_temp["incomparable_reason"] or "").lower()

        # 3) Different top_logprobs (3 vs 2) -> incomplete/2 naming top_logprobs!
        s_tk2 = _run_capture(
            backend_a,
            "tk2",
            {"seed": 0, "top_logprobs": 2, "override_payload": {"temperature": 0.0}},
        )
        st, cmp_tk = _http_json(
            opener, f"{base}/api/compare?sessions={s_t0},{s_tk2}&view=summary"
        )
        assert st == 200
        assert cmp_tk["verdict"] == "incomplete" and cmp_tk["exit_code"] == 2
        assert "top_logprobs" in (cmp_tk["incomparable_reason"] or "").lower()

        # 4) Identical effective conditions: tiny drift (0.002 <= 0.01) -> pass/0; excessive drift (0.05 > 0.01) -> fail/1!
        s_small = _run_capture(
            backend_small,
            "small",
            {"seed": 0, "override_payload": {"temperature": 0.0}},
        )
        s_big = _run_capture(
            backend_big, "big", {"seed": 0, "override_payload": {"temperature": 0.0}}
        )
        st, cmp_pass = _http_json(
            opener, f"{base}/api/compare?sessions={s_t0},{s_small}&view=summary"
        )
        assert (
            st == 200 and cmp_pass["verdict"] == "pass" and cmp_pass["exit_code"] == 0
        )
        st, cmp_fail = _http_json(
            opener, f"{base}/api/compare?sessions={s_t0},{s_big}&view=summary"
        )
        assert (
            st == 200 and cmp_fail["verdict"] == "fail" and cmp_fail["exit_code"] == 1
        )
    finally:
        server.stop()
        for b in (backend_a, backend_small, backend_big):
            b.stop()


def test_f04_dataset_case_coverage_truncation_duplicate_and_wrong_round(tmp_path):
    """F04: Truncated JSONL on both sides, duplicate sample IDs collapsing below declared total, corrupted JSONL lines, and round mismatch all yield incomplete/2 without loading full case bodies."""
    server, base = _make_server(tmp_path)
    opener = _opener_for_url(base)
    try:
        ds_snap = {
            "model": "demo-model",
            "dataset": "gsm8k",
            "dataset_version": "v1",
            "num_shots": 4,
            "num_questions": 2,
            "prompt_template_digest": "sha256:f04",
            "sampling": {"temperature": 0.0},
            "override_payload_digest": "sha256:none",
            "seed": 42,
            "max_concurrency": 4,
            "repeat": 1,
        }
        valid_cases = [
            {
                "index": 0,
                "round": 1,
                "sample_id": "q1",
                "answer_text": "A" * 200,
                "is_right": True,
                "is_failed": False,
            },
            {
                "index": 1,
                "round": 1,
                "sample_id": "q2",
                "answer_text": "B" * 200,
                "is_right": True,
                "is_failed": False,
            },
        ]

        def _seed_pair(tag: str, b_cases, c_cases, *, b_summary=None, c_summary=None):
            sa = server.store.upsert_online_session(
                base_url=f"http://10.4.1.1:30000",
                mode="external",
                name=f"f04-b-{tag}",
                model="demo-model",
                revision="v1",
                force_new=True,
            )["session_id"]
            sb = server.store.upsert_online_session(
                base_url=f"http://10.4.1.2:30000",
                mode="external",
                name=f"f04-c-{tag}",
                model="demo-model",
                revision="v2",
                force_new=True,
            )["session_id"]
            default_sum = {
                "total_requests": 2,
                "correct_count": 2,
                "rounds": [
                    {
                        "round": 1,
                        "total_requests": 2,
                        "correct_count": 2,
                        "correct_rate": 1.0,
                    }
                ],
            }
            eva = server.store.add_correctness_run(
                session_id=sa,
                eval_type="dataset",
                suite_name="gsm8k",
                status="ok",
                passed=None,
                round_num=1,
                dataset_version="v1",
                config_snapshot=ds_snap,
                correct_rate=1.0,
                summary=b_summary or default_sum,
                cases=b_cases,
            )
            evb = server.store.add_correctness_run(
                session_id=sb,
                eval_type="dataset",
                suite_name="gsm8k",
                status="ok",
                passed=None,
                round_num=1,
                dataset_version="v1",
                config_snapshot=ds_snap,
                correct_rate=1.0,
                summary=c_summary or default_sum,
                cases=c_cases,
            )
            return sa, sb, eva, evb

        orig_load_all = server.store.load_all_eval_cases
        full_load_calls = 0

        def _spy_load(eid: str):
            nonlocal full_load_calls
            full_load_calls += 1
            return orig_load_all(eid)

        server.store.load_all_eval_cases = _spy_load  # type: ignore[method-assign]
        try:

            def _cases_path(eid: str):
                with server.store._lock:
                    row = server.store._conn.execute(
                        "SELECT cases_file FROM correctness_runs WHERE eval_id=?",
                        (eid,),
                    ).fetchone()
                return server.store.artifacts_dir / row["cases_file"]

            # 1) Both JSONL files truncated to only 1 line (both missing q2!) -> incomplete/2
            sa1, sb1, eva1, evb1 = _seed_pair("trunc_both", valid_cases, valid_cases)
            for eid in (eva1["eval_id"], evb1["eval_id"]):
                p = _cases_path(eid)
                first_line = p.read_text(encoding="utf-8").splitlines()[0]
                p.write_text(first_line + "\n", encoding="utf-8")
            st, doc1 = _http_json(
                opener,
                f"{base}/api/compare?sessions={sa1},{sb1}&max_accuracy_drop_pp=5&view=summary",
            )
            assert st == 200
            assert (
                doc1["verdict"] == "incomplete"
                and doc1["exit_code"] == 2
                and doc1["passed"] is None
            )
            reason1 = doc1["incomparable_reason"] or ""
            assert "1" in reason1 and "2" in reason1
            assert doc1["correctness"][0]["declared_baseline_total"] == 2
            assert doc1["correctness"][0]["declared_candidate_total"] == 2

            # 2) Both JSONL files have 2 physical lines with DUPLICATE sample_id="q1" -> incomplete/2
            dup_cases = [valid_cases[0], {**valid_cases[0], "index": 1}]
            sa2, sb2, _, _ = _seed_pair("dup_both", dup_cases, dup_cases)
            st, doc2 = _http_json(
                opener,
                f"{base}/api/compare?sessions={sa2},{sb2}&max_accuracy_drop_pp=5&view=summary",
            )
            assert st == 200
            assert (
                doc2["verdict"] == "incomplete"
                and doc2["exit_code"] == 2
                and doc2["passed"] is None
            )
            reason2 = doc2["incomparable_reason"] or ""
            assert "1" in reason2 and "2" in reason2

            # 3) Record declares round 1, while JSONL cases are all round 2 -> incomplete/2
            wrong_round_cases = [{**c, "round": 2} for c in valid_cases]
            sa3, sb3, _, _ = _seed_pair(
                "wrong_round", wrong_round_cases, wrong_round_cases
            )
            st, doc3 = _http_json(
                opener,
                f"{base}/api/compare?sessions={sa3},{sb3}&max_accuracy_drop_pp=5&view=summary",
            )
            assert st == 200
            assert (
                doc3["verdict"] == "incomplete"
                and doc3["exit_code"] == 2
                and doc3["passed"] is None
            )
            reason3 = doc3["incomparable_reason"] or ""
            assert "1" in reason3 and "2" in reason3

            # 4) Corrupted JSON line in candidate JSONL -> incomplete/2
            sa4, sb4, _, evb4 = _seed_pair("bad_json", valid_cases, valid_cases)
            p4 = _cases_path(evb4["eval_id"])
            p4.write_text(
                p4.read_text(encoding="utf-8").splitlines()[0] + "\n{broken json\n",
                encoding="utf-8",
            )
            st, doc4 = _http_json(
                opener,
                f"{base}/api/compare?sessions={sa4},{sb4}&max_accuracy_drop_pp=5&view=summary",
            )
            assert st == 200
            assert doc4["verdict"] == "incomplete" and doc4["exit_code"] == 2

            # 5) Legitimate summary-only records (no cases written) still pass cleanly!
            sa5, sb5, _, _ = _seed_pair("summary_only", None, None)
            st, doc5 = _http_json(
                opener,
                f"{base}/api/compare?sessions={sa5},{sb5}&max_accuracy_drop_pp=5&view=summary",
            )
            assert st == 200
            assert doc5["verdict"] == "pass" and doc5["exit_code"] == 0
            assert doc5["correctness"][0]["coverage_scope"] == "summary_only"

            # 6) Complete shuffled cases still pass cleanly!
            sa6, sb6, _, _ = _seed_pair(
                "shuffled_ok", valid_cases, list(reversed(valid_cases))
            )
            st, doc6 = _http_json(
                opener,
                f"{base}/api/compare?sessions={sa6},{sb6}&max_accuracy_drop_pp=5&view=summary",
            )
            assert st == 200
            assert doc6["verdict"] == "pass" and doc6["exit_code"] == 0
            assert doc6["correctness"][0]["paired_count"] == 2

            assert full_load_calls == 0
        finally:
            server.store.load_all_eval_cases = orig_load_all  # type: ignore[method-assign]
    finally:
        server.stop()


def test_f05_exact_workload_filter_and_unique_row_id(tmp_path):
    """F05: Exact workload filter distinguishes `short` vs `short-long`; fuzzy search via `workload_q`; identical name/len/concurrency differing only in seed get unique stable row_id and disambiguated load_key across API, rules, share link, and exports."""
    server, base = _make_server(tmp_path)
    opener = _opener_for_url(base)
    try:
        # Part A: `short` (unchanged) vs `short-long` (-50% throughput)
        sa = server.store.upsert_online_session(
            base_url="http://10.5.1.1:30000",
            mode="external",
            name="f05-base-a",
            model="demo-model",
            revision="v1",
            force_new=True,
        )["session_id"]
        sb = server.store.upsert_online_session(
            base_url="http://10.5.1.2:30000",
            mode="external",
            name="f05-cand-a",
            model="demo-model",
            revision="v2",
            force_new=True,
        )["session_id"]
        _seed_bench(
            server.store,
            sa,
            workload_name="short",
            input_len=256,
            output_len=64,
            max_concurrency=4,
            output_throughput_tps=100.0,
        )
        _seed_bench(
            server.store,
            sb,
            workload_name="short",
            input_len=256,
            output_len=64,
            max_concurrency=4,
            output_throughput_tps=100.0,
        )
        _seed_bench(
            server.store,
            sa,
            workload_name="short-long",
            input_len=512,
            output_len=128,
            max_concurrency=4,
            output_throughput_tps=100.0,
        )
        _seed_bench(
            server.store,
            sb,
            workload_name="short-long",
            input_len=512,
            output_len=128,
            max_concurrency=4,
            output_throughput_tps=50.0,
        )

        # Unfiltered: matches both -> fails because short-long dropped 50%
        st, doc_all = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa},{sb}&max_throughput_drop_pct=5&view=summary",
        )
        assert st == 200 and doc_all["matched_count"] == 2
        assert doc_all["verdict"] == "fail" and doc_all["exit_code"] == 1

        # Exact workload=short: matches ONLY short -> pass/0!
        st, doc_short = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa},{sb}&workload=short&max_throughput_drop_pct=5&view=summary",
        )
        assert st == 200 and doc_short["matched_count"] == 1
        assert doc_short["matched"][0]["workload_name"] == "short"
        assert doc_short["verdict"] == "pass" and doc_short["exit_code"] == 0

        # Fuzzy workload_q=short: matches both `short` and `short-long` -> fail/1!
        st, doc_fuzzy = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa},{sb}&workload_q=short&max_throughput_drop_pct=5&view=summary",
        )
        assert st == 200 and doc_fuzzy["matched_count"] == 2
        assert doc_fuzzy["verdict"] == "fail" and doc_fuzzy["exit_code"] == 1

        # Part B: Identical name, input_len, output_len, max_concurrency, differing ONLY in seed (42 vs 43)
        sa2 = server.store.upsert_online_session(
            base_url="http://10.5.2.1:30000",
            mode="external",
            name="f05-base-seed",
            model="demo-model",
            revision="v1",
            force_new=True,
        )["session_id"]
        sb2 = server.store.upsert_online_session(
            base_url="http://10.5.2.2:30000",
            mode="external",
            name="f05-cand-seed",
            model="demo-model",
            revision="v2",
            force_new=True,
        )["session_id"]
        _seed_bench(
            server.store,
            sa2,
            workload_name="short",
            input_len=256,
            output_len=64,
            max_concurrency=8,
            seed=42,
            output_throughput_tps=100.0,
        )
        _seed_bench(
            server.store,
            sb2,
            workload_name="short",
            input_len=256,
            output_len=64,
            max_concurrency=8,
            seed=42,
            output_throughput_tps=100.0,
        )
        _seed_bench(
            server.store,
            sa2,
            workload_name="short",
            input_len=256,
            output_len=64,
            max_concurrency=8,
            seed=43,
            output_throughput_tps=100.0,
        )
        _seed_bench(
            server.store,
            sb2,
            workload_name="short",
            input_len=256,
            output_len=64,
            max_concurrency=8,
            seed=43,
            output_throughput_tps=50.0,
        )

        st, doc_seed = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa2},{sb2}&max_throughput_drop_pct=5&view=summary",
        )
        assert st == 200 and doc_seed["matched_count"] == 2
        assert doc_seed["verdict"] == "fail" and doc_seed["exit_code"] == 1
        rows = doc_seed["matched"]
        row_ids = [r["row_id"] for r in rows]
        load_keys = [r["load_key"] for r in rows]
        assert len(set(row_ids)) == 2, f"row_id must be unique: {row_ids}"
        assert (
            len(set(load_keys)) == 2
        ), f"load_key must be disambiguated when colliding: {load_keys}"

        by_seed = {r["seed"]: r for r in rows}
        assert set(by_seed.keys()) == {42, 43}
        failing_row = by_seed[43]
        passing_row = by_seed[42]

        # Triggered rule pinpoints the exact failing row via row_id & disambiguated load_key
        assert len(doc_seed["triggered_rules"]) == 1
        tr = doc_seed["triggered_rules"][0]
        assert tr["row_id"] == failing_row["row_id"]
        assert tr["load_key"] == failing_row["load_key"]
        assert "seed=43" in tr["load_key"] and "seed=43" in tr["message"]

        # Selecting exact row_id via workload=<row_id> scopes ONLY that single row (passing seed=42 -> pass/0; failing seed=43 -> fail/1)
        st, doc_only_42 = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa2},{sb2}&workload={passing_row['row_id']}&max_throughput_drop_pct=5&view=summary",
        )
        assert st == 200 and doc_only_42["matched_count"] == 1
        assert doc_only_42["matched"][0]["row_id"] == passing_row["row_id"]
        assert doc_only_42["verdict"] == "pass" and doc_only_42["exit_code"] == 0

        # JSON & HTML export preserve the same unique row_id & disambiguated load_key!
        st_j, exp_j = _http_json(
            opener,
            f"{base}/api/compare/export?sessions={sa2},{sb2}&format=json&max_throughput_drop_pct=5",
        )
        assert st_j == 200
        assert [r["row_id"] for r in exp_j["matched"]] == row_ids
        assert exp_j["triggered_rules"][0]["row_id"] == failing_row["row_id"]

        with opener.open(
            f"{base}/api/compare/export?sessions={sa2},{sb2}&format=html&max_throughput_drop_pct=5"
        ) as resp:
            exp_html = resp.read().decode("utf-8")
        assert failing_row["row_id"] in exp_html
        assert passing_row["row_id"] in exp_html
        assert "seed=43" in exp_html

        # Part C: Strict baseline vs legacy candidate -> concise load_key, row_id filter preserves baseline, legacy fallback, clear unmatched reason
        sa3 = server.store.upsert_online_session(
            base_url="http://10.5.3.1:30000",
            mode="external",
            name="f05-strict-b",
            model="demo-model",
            revision="v1",
            force_new=True,
        )["session_id"]
        sb3 = server.store.upsert_online_session(
            base_url="http://10.5.3.2:30000",
            mode="external",
            name="f05-legacy-c",
            model="demo-model",
            revision="v2",
            force_new=True,
        )["session_id"]
        _seed_bench(
            server.store,
            sa3,
            workload_name="short",
            input_len=256,
            output_len=64,
            max_concurrency=4,
            output_throughput_tps=100.0,
        )
        legacy_snap = {
            "model": "demo-model",
            "dataset": "random",
            "input_len": 256,
            "output_len": 64,
            "workload_name": "short",
        }
        _seed_bench(
            server.store,
            sb3,
            workload_name="short",
            input_len=256,
            output_len=64,
            max_concurrency=4,
            output_throughput_tps=95.0,
            config_snapshot_override=legacy_snap,
        )

        st, doc_sl = _http_json(
            opener, f"{base}/api/compare?sessions={sa3},{sb3}&view=summary"
        )
        assert (
            st == 200
            and doc_sl["matched_count"] == 1
            and doc_sl["unmatched_count"] == 0
        )
        sl_row = doc_sl["matched"][0]
        assert sl_row["row_id"].startswith("leg_")
        assert sl_row["load_key"] == "short (random 256/64) · c=4"

        # Selecting by returned row_id MUST retain both strict baseline & legacy candidate!
        st, doc_sl_id = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa3},{sb3}&workload={sl_row['row_id']}&view=summary",
        )
        assert (
            st == 200
            and doc_sl_id["matched_count"] == 1
            and doc_sl_id["unmatched_count"] == 0
        )
        assert doc_sl_id["workload_match_mode"] == "exact"

        # Legacy substring fallback when exact matches nothing (e.g., workload=256/64 or random) vs exact on short/short-long
        assert doc_short["workload_match_mode"] == "exact"
        st, doc_fb_len = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa3},{sb3}&workload=256/64&view=summary",
        )
        assert (
            st == 200
            and doc_fb_len["matched_count"] == 1
            and doc_fb_len["workload_match_mode"] == "fuzzy_fallback"
        )
        st, doc_fb_ds = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa3},{sb3}&workload=random&view=summary",
        )
        assert (
            st == 200
            and doc_fb_ds["matched_count"] == 1
            and doc_fb_ds["workload_match_mode"] == "fuzzy_fallback"
        )

        # Nonexistent workload returns incomplete with explicit filter-mismatch reason (not generic empty-session text!)
        st, doc_none = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa3},{sb3}&workload=nonexistent_wl&view=summary",
        )
        assert st == 200 and doc_none["matched_count"] == 0
        assert (
            doc_none["verdict"] == "incomplete"
            and doc_none["workload_match_mode"] == "unmatched"
        )
        assert "nonexistent_wl" in (doc_none["incomparable_reason"] or "")
        assert "所选会话暂无可比较的性能或正确性记录" not in (
            doc_none["incomparable_reason"] or ""
        )

        # Part D: Mixed strict (seed=42, seed=43) + extra legacy row on same display key MUST keep readable seed=42/43!
        sa4 = server.store.upsert_online_session(
            base_url="http://10.5.4.1:30000",
            mode="external",
            name="f05-mix-d-b",
            model="demo-model",
            revision="v1",
            force_new=True,
        )["session_id"]
        sb4 = server.store.upsert_online_session(
            base_url="http://10.5.4.2:30000",
            mode="external",
            name="f05-mix-d-c",
            model="demo-model",
            revision="v2",
            force_new=True,
        )["session_id"]
        for sx, tps_43 in ((sa4, 100.0), (sb4, 50.0)):
            _seed_bench(
                server.store,
                sx,
                workload_name="short",
                input_len=256,
                output_len=64,
                max_concurrency=4,
                seed=42,
                output_throughput_tps=100.0,
            )
            _seed_bench(
                server.store,
                sx,
                workload_name="short",
                input_len=256,
                output_len=64,
                max_concurrency=4,
                seed=43,
                output_throughput_tps=tps_43,
            )
        _seed_bench(
            server.store,
            sb4,
            workload_name="short",
            input_len=256,
            output_len=64,
            max_concurrency=4,
            output_throughput_tps=100.0,
            config_snapshot_override=legacy_snap,
        )
        st, doc_d = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa4},{sb4}&max_throughput_drop_pct=5&view=summary",
        )
        assert (
            st == 200 and doc_d["matched_count"] == 2 and doc_d["unmatched_count"] == 1
        )
        d_keys = [m["load_key"] for m in doc_d["matched"]]
        assert any("seed=42" in k for k in d_keys) and any(
            "seed=43" in k for k in d_keys
        ), f"lost readable seed suffix: {d_keys}"
        assert "[legacy]" in doc_d["unmatched"][0]["load_key"]
        assert "seed=43" in doc_d["triggered_rules"][0]["message"]

        # Part E: Same side has BOTH strict and legacy record of same point -> distinct load_keys across matched & unmatched!
        sa5 = server.store.upsert_online_session(
            base_url="http://10.5.5.1:30000",
            mode="external",
            name="f05-same-e-b",
            model="demo-model",
            revision="v1",
            force_new=True,
        )["session_id"]
        sb5 = server.store.upsert_online_session(
            base_url="http://10.5.5.2:30000",
            mode="external",
            name="f05-same-e-c",
            model="demo-model",
            revision="v2",
            force_new=True,
        )["session_id"]
        _seed_bench(
            server.store,
            sa5,
            workload_name="short",
            input_len=256,
            output_len=64,
            max_concurrency=4,
            output_throughput_tps=100.0,
        )
        _seed_bench(
            server.store,
            sa5,
            workload_name="short",
            input_len=256,
            output_len=64,
            max_concurrency=4,
            output_throughput_tps=100.0,
            config_snapshot_override=legacy_snap,
        )
        _seed_bench(
            server.store,
            sb5,
            workload_name="short",
            input_len=256,
            output_len=64,
            max_concurrency=4,
            output_throughput_tps=100.0,
        )
        st, doc_e = _http_json(
            opener, f"{base}/api/compare?sessions={sa5},{sb5}&view=summary"
        )
        assert (
            st == 200 and doc_e["matched_count"] == 1 and doc_e["unmatched_count"] == 1
        )
        assert doc_e["matched"][0]["load_key"] == "short (random 256/64) · c=4"
        assert (
            doc_e["unmatched"][0]["load_key"] == "short (random 256/64) · c=4 [legacy]"
        )

        # Part F: Fuzzy fallback returns conservative incomplete/2 while surfacing matched rows, rules, and notices everywhere
        st, doc_shor = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa},{sb}&workload=shor&max_throughput_drop_pct=5&view=summary",
        )
        assert st == 200 and doc_shor["matched_count"] == 2
        assert doc_shor["verdict"] == "incomplete" and doc_shor["exit_code"] == 2
        assert len(doc_shor["triggered_rules"]) == 1
        assert doc_shor["workload_match_mode"] == "fuzzy_fallback"
        note_shor = doc_shor.get("workload_match_note") or ""
        assert "shor" in note_shor and "回退" in note_shor
        assert note_shor in (doc_shor.get("incomparable_reasons") or [])

        with opener.open(
            f"{base}/api/compare/export?sessions={sa},{sb}&workload=shor&max_throughput_drop_pct=5&format=html"
        ) as resp:
            shor_html = resp.read().decode("utf-8")
        assert "子串回退匹配" in shor_html and "回退匹配不作为自动通过依据" in shor_html

        import importlib.util
        import io
        from contextlib import redirect_stdout
        from pathlib import Path

        qc_path = (
            Path(__file__).resolve().parents[2]
            / "examples"
            / "studio_agent"
            / "query_compare.py"
        )
        qc_spec = importlib.util.spec_from_file_location("studio_agent_qc_f05", qc_path)
        assert qc_spec and qc_spec.loader
        qc_mod = importlib.util.module_from_spec(qc_spec)
        qc_spec.loader.exec_module(qc_mod)
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = qc_mod.main(
                [
                    "--studio",
                    base,
                    "--baseline-session",
                    sa,
                    "--candidate-session",
                    sb,
                    "--workload",
                    "shor",
                    "--max-throughput-drop-pct",
                    "5",
                ]
            )
        assert rc == 0
        qc_out = buf.getvalue()
        assert (
            "fuzzy_fallback" in qc_out
            and "incomplete" in qc_out
            and "Workload match note:" in qc_out
        )

        # Part G: Multiple strict rows competing for ONE legacy row -> refuse arbitrary pairing, keep distinct row_ids & load_keys!
        sa6 = server.store.upsert_online_session(
            base_url="http://10.5.6.1:30000",
            mode="external",
            name="f05-amb-g-b",
            model="demo-model",
            revision="v1",
            force_new=True,
        )["session_id"]
        sb6 = server.store.upsert_online_session(
            base_url="http://10.5.6.2:30000",
            mode="external",
            name="f05-amb-g-c",
            model="demo-model",
            revision="v2",
            force_new=True,
        )["session_id"]
        _seed_bench(
            server.store,
            sa6,
            workload_name="short",
            input_len=256,
            output_len=64,
            max_concurrency=4,
            seed=42,
            output_throughput_tps=100.0,
        )
        _seed_bench(
            server.store,
            sa6,
            workload_name="short",
            input_len=256,
            output_len=64,
            max_concurrency=4,
            seed=43,
            output_throughput_tps=100.0,
        )
        _seed_bench(
            server.store,
            sb6,
            workload_name="short",
            input_len=256,
            output_len=64,
            max_concurrency=4,
            output_throughput_tps=95.0,
            config_snapshot_override=legacy_snap,
        )
        st, doc_g = _http_json(
            opener, f"{base}/api/compare?sessions={sa6},{sb6}&view=summary"
        )
        assert (
            st == 200 and doc_g["matched_count"] == 0 and doc_g["unmatched_count"] == 3
        )
        assert doc_g["verdict"] == "incomplete" and doc_g["exit_code"] == 2
        assert all(
            u["reason_code"] == "ambiguous_legacy_match" for u in doc_g["unmatched"]
        )
        g_lks = [u["load_key"] for u in doc_g["unmatched"]]
        g_rids = [u["row_id"] for u in doc_g["unmatched"]]
        assert len(set(g_lks)) == 3 and len(set(g_rids)) == 3
        seed42_u = next(u for u in doc_g["unmatched"] if "seed=42" in u["load_key"])
        st, doc_g_42 = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa6},{sb6}&workload={seed42_u['row_id']}&view=summary",
        )
        assert (
            st == 200
            and doc_g_42["matched_count"] == 0
            and doc_g_42["unmatched_count"] == 1
        )
        assert doc_g_42["unmatched"][0]["row_id"] == seed42_u["row_id"]
    finally:
        server.stop()


def test_f06_share_link_and_rule_message_preserve_threshold_precision(tmp_path):
    """F06: Share links (`ui_path`), replayed API calls, JSON/HTML exports, and rule messages preserve full threshold & near-boundary precision (5.000003 pass vs 5.000001 fail on 5.000002% drop)."""
    server, base = _make_server(tmp_path)
    opener = _opener_for_url(base)
    try:
        sa = server.store.upsert_online_session(
            base_url="http://10.6.1.1:30000",
            mode="external",
            name="f06-base",
            model="demo-model",
            revision="v1",
            force_new=True,
        )["session_id"]
        sb = server.store.upsert_online_session(
            base_url="http://10.6.1.2:30000",
            mode="external",
            name="f06-cand",
            model="demo-model",
            revision="v2",
            force_new=True,
        )["session_id"]
        # Exact throughput 100 -> 94.999998 (drop = 5.000002%)
        _seed_bench(
            server.store,
            sa,
            workload_name="short",
            input_len=256,
            output_len=64,
            max_concurrency=4,
            output_throughput_tps=100.0,
        )
        _seed_bench(
            server.store,
            sb,
            workload_name="short",
            input_len=256,
            output_len=64,
            max_concurrency=4,
            output_throughput_tps=94.999998,
        )

        # 1) Pass boundary: threshold 5.000003 > 5.000002
        st, doc_pass = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa},{sb}&max_throughput_drop_pct=5.000003&view=summary",
        )
        assert st == 200
        assert doc_pass["verdict"] == "pass" and doc_pass["exit_code"] == 0
        parsed_pass = urllib.parse.parse_qs(
            urllib.parse.urlparse(doc_pass["ui_path"]).query
        )
        assert parsed_pass["max_throughput_drop_pct"] == [
            "5.000003"
        ], f"ui_path truncated threshold: {doc_pass['ui_path']}"

        # Replay parsed share-link threshold to API & JSON export -> MUST stay pass/0 with identical rules!
        replayed_pass_q = f"sessions={parsed_pass['base'][0]},{parsed_pass['candidate'][0]}&max_throughput_drop_pct={parsed_pass['max_throughput_drop_pct'][0]}"
        st_rp, doc_rp = _http_json(
            opener, f"{base}/api/compare?{replayed_pass_q}&view=summary"
        )
        assert st_rp == 200 and doc_rp["verdict"] == "pass" and doc_rp["exit_code"] == 0
        assert doc_rp["rules"] == doc_pass["rules"]

        st_ej, exp_pass = _http_json(
            opener, f"{base}/api/compare/export?{replayed_pass_q}&format=json"
        )
        assert (
            st_ej == 200
            and exp_pass["verdict"] == "pass"
            and exp_pass["exit_code"] == 0
        )
        assert exp_pass["rules"] == doc_pass["rules"]

        # 2) Fail boundary: threshold 5.000001 < 5.000002
        st, doc_fail = _http_json(
            opener,
            f"{base}/api/compare?sessions={sa},{sb}&max_throughput_drop_pct=5.000001&view=summary",
        )
        assert st == 200
        assert doc_fail["verdict"] == "fail" and doc_fail["exit_code"] == 1
        parsed_fail = urllib.parse.parse_qs(
            urllib.parse.urlparse(doc_fail["ui_path"]).query
        )
        assert parsed_fail["max_throughput_drop_pct"] == [
            "5.000001"
        ], f"ui_path truncated threshold: {doc_fail['ui_path']}"

        replayed_fail_q = f"sessions={parsed_fail['base'][0]},{parsed_fail['candidate'][0]}&max_throughput_drop_pct={parsed_fail['max_throughput_drop_pct'][0]}"
        st_rf, doc_rf = _http_json(
            opener, f"{base}/api/compare?{replayed_fail_q}&view=summary"
        )
        assert st_rf == 200 and doc_rf["verdict"] == "fail" and doc_rf["exit_code"] == 1
        assert doc_rf["rules"] == doc_fail["rules"]

        st_ef, exp_fail = _http_json(
            opener, f"{base}/api/compare/export?{replayed_fail_q}&format=json"
        )
        assert (
            st_ef == 200
            and exp_fail["verdict"] == "fail"
            and exp_fail["exit_code"] == 1
        )
        assert exp_fail["rules"] == doc_fail["rules"]

        # Displayed actual and limit in triggered_rules MUST clearly explain why it failed (NOT "-5% exceeds -5%"!)
        tr = doc_fail["triggered_rules"][0]
        assert (
            tr["actual"] < -5.000001
        ), f"actual must preserve direction beyond limit: {tr}"
        assert (
            "5.000002" in tr["message"] and "5.000001" in tr["message"]
        ), f"ambiguous rule message: {tr['message']}"

        with opener.open(
            f"{base}/api/compare/export?{replayed_fail_q}&format=html"
        ) as resp:
            exp_html = resp.read().decode("utf-8")
        assert "5.000001" in exp_html and "5.000002" in exp_html

        # 3) CLI compare.py shared formatter parity on near-boundary 5.000002% drop AND float noise at 15.0 passing boundary
        from ai_infra_bench.compare import (
            evaluate_metric_rule,
            format_rule_actual,
            format_rule_actual_str,
            format_rule_threshold,
        )

        assert format_rule_threshold(5.000003) == "5.000003"
        assert format_rule_threshold(5.000001) == "5.000001"
        assert format_rule_threshold(15.0) == "15"
        assert format_rule_actual(5.000002, 5.000001) > 5.000001
        assert format_rule_actual_str(5.000002, 5.000001) == "5.000002"
        assert format_rule_actual_str(-5.000002, -5.000001, signed=True) == "-5.000002"

        ok_noise, raw_noise = evaluate_metric_rule(
            100.0, 115.00000000000001, limit=15.0, mode="pct_increase"
        )
        assert ok_noise is True and raw_noise is not None
        assert format_rule_actual(raw_noise, 15.0) == 15.0
        assert format_rule_actual_str(raw_noise, 15.0, signed=True) == "+15.00"
    finally:
        server.stop()


def test_f07_reuse_job_config_round_trip_with_server_preview(tmp_path):
    """F07: Reusing historical job configs via launchForm.ts preserves all steps, order, effective params, capture-only logits, clears secrets, and warns before simple-form loss."""
    import shutil
    import subprocess
    from pathlib import Path

    import pytest

    studio_ui_dir = Path(__file__).resolve().parents[2] / "studio-ui"

    node_bin = shutil.which("node")
    if not node_bin or not (studio_ui_dir / "node_modules" / "esbuild").exists():
        pytest.skip("node/esbuild not available for studio-ui launchForm verification")

    server, base = _make_server(tmp_path)
    opener = _opener_for_url(base)
    try:
        # Helper: validate job payload on live Studio server, run TS hydrateFormFromJob -> buildJobSubmission, then re-validate on server!
        node_driver = r"""
const esbuild = require("esbuild");
const out = esbuild.buildSync({
  entryPoints: ["src/lib/launchForm.ts"],
  bundle: true,
  write: false,
  format: "cjs",
  platform: "node",
});
const mod = { exports: {} };
new Function("exports", "module", "require", out.outputFiles[0].text)(mod.exports, mod, require);
const { hydrateFormFromJob, buildJobSubmission } = mod.exports;

const input = JSON.parse(process.argv[1]);
const hydrated = hydrateFormFromJob(input.job_type, input.effective_params);
const target = {
  onlineTarget: "__manual__",
  baseUrl: "http://127.0.0.1:30000",
  sessionName: "",
  model: input.model || "demo-model",
  revision: "rev-reused",
};
const built = buildJobSubmission(target, hydrated);
let simpleSwitchBuilt = null;
if (hydrated.preservedStepMode) {
  const switched = { ...hydrated, preservedStepMode: false };
  simpleSwitchBuilt = buildJobSubmission(target, switched);
}
process.stdout.write(JSON.stringify({ hydrated, built, simpleSwitchBuilt }));
"""

        def _round_trip(initial_body: dict):
            st1, val1 = _http_json(
                opener, f"{base}/api/jobs/validate", method="POST", payload=initial_body
            )
            assert (
                st1 == 200 and val1["valid"] is True
            ), f"initial validate failed: {val1}"

            # Inject a dummy api_key to confirm hydrateFormFromJob ALWAYS strips secrets!
            raw_ep = json.loads(json.dumps(val1["effective_params"]))
            if isinstance(raw_ep, dict):
                raw_ep["api_key"] = "sk-should-be-cleared-12345"
                if isinstance(raw_ep.get("steps"), list):
                    for s in raw_ep["steps"]:
                        if isinstance(s, dict) and isinstance(s.get("params"), dict):
                            s["params"]["api_key"] = "sk-step-secret-99999"

            proc = subprocess.run(
                [
                    node_bin,
                    "-e",
                    node_driver,
                    json.dumps(
                        {
                            "job_type": val1["job_type"],
                            "effective_params": raw_ep,
                            "model": initial_body.get("model", "demo-model"),
                        }
                    ),
                ],
                cwd=str(studio_ui_dir),
                capture_output=True,
                text=True,
                check=True,
            )
            ts_res = json.loads(proc.stdout)
            assert ts_res["hydrated"]["apiKey"] == ""
            assert ts_res["built"]["ok"] is True, f"TS build failed: {ts_res['built']}"
            rebuilt_payload = ts_res["built"]["payload"]
            assert "sk-should-be-cleared" not in json.dumps(rebuilt_payload)
            assert "sk-step-secret" not in json.dumps(rebuilt_payload)

            st2, val2 = _http_json(
                opener,
                f"{base}/api/jobs/validate",
                method="POST",
                payload=rebuilt_payload,
            )
            assert st2 == 200 and val2["valid"] is True, f"re-validate failed: {val2}"
            assert val2["job_type"] == val1["job_type"]
            assert val2["preview"] == val1["preview"]
            assert val2["effective_params"] == val1["effective_params"]
            return val1, val2, ts_res

        # 1) Two bench steps (short/128, long/512)
        v1, v2, r1 = _round_trip(
            {
                "job_type": "suite",
                "model": "demo-model",
                "params": {
                    "steps": [
                        {
                            "type": "bench",
                            "params": {
                                "workload_name": "short",
                                "dataset": "random",
                                "input_len": 128,
                                "output_len": 32,
                                "max_concurrency": [4],
                                "num_requests": 16,
                                "repeat": 1,
                                "seed": 42,
                            },
                        },
                        {
                            "type": "bench",
                            "params": {
                                "workload_name": "long",
                                "dataset": "random",
                                "input_len": 512,
                                "output_len": 128,
                                "max_concurrency": [8],
                                "num_requests": 16,
                                "repeat": 1,
                                "seed": 42,
                            },
                        },
                    ]
                },
            }
        )
        assert v2["preview"]["step_count"] == 2
        assert [
            s["params"]["workload_name"] for s in v2["effective_params"]["steps"]
        ] == ["short", "long"]
        assert r1["hydrated"]["preservedStepMode"] is True
        assert r1["simpleSwitchBuilt"][
            "warnings"
        ], "Switching from 2-bench suite to simple form must warn!"

        # 2) Two eval_logits steps with distinct prompts & tolerances
        v1, v2, r2 = _round_trip(
            {
                "job_type": "suite",
                "model": "demo-model",
                "params": {
                    "steps": [
                        {
                            "type": "eval_logits",
                            "params": {
                                "name": "strict-q",
                                "prompt": "Prompt A",
                                "max_tokens": 8,
                                "top_logprobs": 3,
                                "atol": 0.01,
                                "rtol": 0.0,
                                "seed": 7,
                            },
                        },
                        {
                            "type": "eval_logits",
                            "params": {
                                "name": "loose-q",
                                "prompt": "Prompt B",
                                "max_tokens": 12,
                                "top_logprobs": 5,
                                "atol": 0.1,
                                "rtol": 0.01,
                                "seed": 9,
                            },
                        },
                    ]
                },
            }
        )
        assert v2["preview"]["step_count"] == 2
        assert [s["params"]["prompt"] for s in v2["effective_params"]["steps"]] == [
            "Prompt A",
            "Prompt B",
        ]
        assert [s["params"]["max_tokens"] for s in v2["effective_params"]["steps"]] == [
            8,
            12,
        ]

        # 3) Capture-only eval_logits (no ref_base_url) -> works in simple form without requiring ref_base_url!
        v1, v2, r3 = _round_trip(
            {
                "job_type": "eval_logits",
                "model": "demo-model",
                "params": {
                    "model": "demo-model",
                    "prompt": "The capital of France is",
                    "max_tokens": 8,
                    "top_logprobs": 3,
                    "atol": 0.01,
                    "rtol": 0.0,
                },
            }
        )
        assert v2["effective_params"]["reference_mode"] == "capture"
        assert "ref_base_url" not in v2["effective_params"]
        assert r3["hydrated"]["preservedStepMode"] is False
        assert r3["hydrated"]["elRefUrl"] == ""

        # 4) Mixed suite: bench -> eval_dataset -> eval_logits(capture) -> eval_hidden_states(live ref)
        v1, v2, r4 = _round_trip(
            {
                "job_type": "suite",
                "model": "demo-model",
                "params": {
                    "steps": [
                        {
                            "type": "bench",
                            "params": {
                                "workload_name": "mix-b",
                                "dataset": "random",
                                "input_len": 256,
                                "output_len": 64,
                                "max_concurrency": [4],
                                "num_requests": 12,
                                "repeat": 1,
                                "seed": 42,
                            },
                        },
                        {
                            "type": "eval_dataset",
                            "params": {
                                "evals": ["gsm8k"],
                                "num_questions": 5,
                                "num_shots": 0,
                                "max_concurrency": 4,
                                "repeat": 1,
                                "seed": 42,
                            },
                        },
                        {
                            "type": "eval_logits",
                            "params": {
                                "name": "cap-logits",
                                "prompt": "Hello",
                                "max_tokens": 6,
                                "top_logprobs": 3,
                                "atol": 0.02,
                                "rtol": 0.0,
                            },
                        },
                        {
                            "type": "eval_hidden_states",
                            "params": {
                                "name": "hs-live",
                                "ref_base_url": "http://127.0.0.1:30001",
                                "prompt": "Hello HS",
                                "max_tokens": 1,
                                "atol": 0.01,
                                "rtol": 0.01,
                            },
                        },
                    ]
                },
            }
        )
        assert v2["preview"]["step_count"] == 4
        assert [s["type"] for s in v2["effective_params"]["steps"]] == [
            "bench",
            "eval_dataset",
            "eval_logits",
            "eval_hidden_states",
        ]
        assert (
            v2["effective_params"]["steps"][2]["params"]["reference_mode"] == "capture"
        )
        assert (
            v2["effective_params"]["steps"][3]["params"]["ref_base_url"]
            == "http://127.0.0.1:30001"
        )

        # 5) Hidden states WITHOUT ref_base_url STILL fails client validation!
        hs_check = subprocess.run(
            [
                node_bin,
                "-e",
                r"""
const esbuild = require("esbuild");
const out = esbuild.buildSync({ entryPoints: ["src/lib/launchForm.ts"], bundle: true, write: false, format: "cjs", platform: "node" });
const mod = { exports: {} };
new Function("exports", "module", "require", out.outputFiles[0].text)(mod.exports, mod, require);
const f = mod.exports.createDefaultLaunchForm();
f.enableBench = false; f.enableHidden = true; f.elRefUrl = "";
const res = mod.exports.buildJobSubmission({ onlineTarget: "__manual__", baseUrl: "http://127.0.0.1:30000", sessionName: "", model: "m", revision: "" }, f);
if (res.ok || !res.errors["el-ref-url"]) throw new Error("eval_hidden_states without ref_base_url must fail");
console.log("HS_REF_REQUIRED_OK");
""",
            ],
            cwd=str(studio_ui_dir),
            capture_output=True,
            text=True,
            check=True,
        )
        assert "HS_REF_REQUIRED_OK" in hs_check.stdout
    finally:
        server.stop()


def test_f08_f09_same_session_job_ui_and_stale_append_race(tmp_path):
    """F08 + F09: Same-session two-job selection/swap/share-link URL parity AND PagedListController stale-append race immunity."""
    import shutil
    import subprocess
    from pathlib import Path

    import pytest

    studio_ui_dir = Path(__file__).resolve().parents[2] / "studio-ui"

    node_bin = shutil.which("node")
    if not node_bin or not (studio_ui_dir / "node_modules" / "esbuild").exists():
        pytest.skip("node/esbuild not available for studio-ui verification")

    # Part 1 (F08): Live Studio server with one session S and two distinct jobs (100 vs 60 tok/s -> -40%)
    server, base = _make_server(tmp_path)
    opener = _opener_for_url(base)
    try:
        sess = server.store.upsert_online_session(
            base_url="http://10.8.1.1:30000",
            mode="external",
            name="f08-same-sess",
            model="demo-model",
            revision="v1",
            force_new=True,
        )["session_id"]
        j1 = server.store.create_job(
            session_id=sess, job_type="bench", params={"workload_name": "short"}
        )["job_id"]
        j2 = server.store.create_job(
            session_id=sess, job_type="bench", params={"workload_name": "short"}
        )["job_id"]
        server.store.update_job(j1, status="succeeded")
        server.store.update_job(j2, status="succeeded")
        _seed_bench(
            server.store,
            sess,
            job_id=j1,
            workload_name="short",
            input_len=256,
            output_len=64,
            max_concurrency=4,
            output_throughput_tps=100.0,
        )
        _seed_bench(
            server.store,
            sess,
            job_id=j2,
            workload_name="short",
            input_len=256,
            output_len=64,
            max_concurrency=4,
            output_throughput_tps=60.0,
        )

        # GET /api/jobs?session_id=S returns both jobs so CompareView's Job A / Job B selectors populate directly!
        st_j, jobs_doc = _http_json(
            opener, f"{base}/api/jobs?session_id={sess}&limit=100"
        )
        assert st_j == 200
        returned_jids = {j["job_id"] for j in jobs_doc["jobs"]}
        assert {j1, j2}.issubset(returned_jids)

        # Compare J1 vs J2 -> -40%, swap J2 vs J1 -> +66.67%, both preserve job IDs in ui_path!
        st_c, cmp_ab = _http_json(
            opener,
            f"{base}/api/compare?sessions={sess},{sess}&baseline_job_id={j1}&candidate_job_id={j2}&max_throughput_drop_pct=5&view=summary",
        )
        assert st_c == 200
        assert cmp_ab["same_session"] is True and cmp_ab["single_execution"] is False
        assert cmp_ab["matched"][0]["output_throughput_tps"][
            "delta_pct"
        ] == pytest.approx(-40.0, abs=0.01)
        assert cmp_ab["verdict"] == "fail" and cmp_ab["exit_code"] == 1
        assert (
            f"base_job={j1}" in cmp_ab["ui_path"]
            and f"cand_job={j2}" in cmp_ab["ui_path"]
        )

        st_sw, cmp_ba = _http_json(
            opener,
            f"{base}/api/compare?sessions={sess},{sess}&baseline_job_id={j2}&candidate_job_id={j1}&max_throughput_drop_pct=5&view=summary",
        )
        assert st_sw == 200 and cmp_ba["verdict"] == "pass" and cmp_ba["exit_code"] == 0
        assert (
            f"base_job={j2}" in cmp_ba["ui_path"]
            and f"cand_job={j1}" in cmp_ba["ui_path"]
        )
    finally:
        server.stop()

    # Part 2 (F08 URL round-trip + F09 PagedListController race simulation in Node)
    node_test = r"""
const esbuild = require("esbuild");
function loadTs(entry) {
  const out = esbuild.buildSync({ entryPoints: [entry], bundle: true, write: false, format: "cjs", platform: "node" });
  const mod = { exports: {} };
  new Function("exports", "module", "require", out.outputFiles[0].text)(mod.exports, mod, require);
  return mod.exports;
}

const urlMod = loadTs("src/lib/urlState.ts");
const apiMod = loadTs("src/lib/api.ts");
const { PagedListController } = loadTs("src/lib/pagedQuery.ts");

// F08: URL state & export URL round-trip for same-session two-job compare + swap
const [sess, j1, j2] = [process.argv[1], process.argv[2], process.argv[3]];
const parsed = urlMod.parseStudioUrl(`?view=compare&base=${sess}&candidate=${sess}&base_job=${j1}&cand_job=${j2}&max_throughput_drop_pct=5`);
if (parsed.base !== sess || parsed.candidate !== sess || parsed.baseJob !== j1 || parsed.candJob !== j2) {
  throw new Error("F08 parseStudioUrl lost same-session job IDs");
}
const ser = urlMod.serializeStudioUrl(parsed, "/studio");
if (!ser.includes(`base_job=${j1}`) || !ser.includes(`cand_job=${j2}`)) {
  throw new Error("F08 serializeStudioUrl lost job IDs: " + ser);
}
const swapped = { ...parsed, baseJob: parsed.candJob, candJob: parsed.baseJob };
const serSwap = urlMod.serializeStudioUrl(swapped, "/studio");
if (!serSwap.includes(`base_job=${j2}`) || !serSwap.includes(`cand_job=${j1}`)) {
  throw new Error("F08 swapped URL lost job IDs: " + serSwap);
}
const expUrl = apiMod.buildCompareExportUrl({ baseId: sess, candId: sess, format: "json", baselineJobId: j1, candidateJobId: j2 });
if (!expUrl.includes(`baseline_job_id=${j1}`) || !expUrl.includes(`candidate_job_id=${j2}`)) {
  throw new Error("F08 export URL lost job IDs: " + expUrl);
}

// F09: Deterministic race test — slow v1 append resolves AFTER v2 replace!
(async () => {
  const states = [];
  const ctrl = new PagedListController({
    getId: (x) => x.id,
    onStateChange: (s) => states.push({ ...s, items: [...s.items] }),
  });

  // 1) Load v1 page 1
  await ctrl.load({
    mode: "replace",
    filters: { revision: "v1" },
    defaultError: "err",
    fetcher: async () => ({ items: [{ id: "v1_1" }], nextCursor: "cur_v1_2", hasMore: true }),
  });
  if (ctrl.getState().cursor !== "cur_v1_2") throw new Error("v1 cursor missing");

  // 2) Start SLOW v1 append (hold deferred promise open!)
  let resolveSlowV1Append;
  let v1AppendSignal;
  const slowV1AppendPromise = ctrl.load({
    mode: "append",
    filters: { revision: "v1" },
    cursor: "cur_v1_2",
    defaultError: "err",
    fetcher: (signal) => {
      v1AppendSignal = signal;
      return new Promise((resolve) => { resolveSlowV1Append = resolve; });
    },
  });

  // 3) Switch filter to v2 (replace) — hold v2 promise briefly to verify loading stays true if v1 finishes first!
  let resolveV2Replace;
  const v2ReplacePromise = ctrl.load({
    mode: "replace",
    filters: { revision: "v2" },
    defaultError: "err",
    fetcher: () => new Promise((resolve) => { resolveV2Replace = resolve; }),
  });

  // Verify v1 append signal was IMMEDIATELY aborted on filter change!
  if (!v1AppendSignal || !v1AppendSignal.aborted) {
    throw new Error("F09: switching filter to v2 must abort in-flight v1 append!");
  }

  // Case A: Resolve v2 first, THEN resolve stale v1 append (even ignoring abort!)
  resolveV2Replace({ items: [{ id: "v2_1" }], nextCursor: "cur_v2_2", hasMore: true });
  await v2ReplacePromise;

  resolveSlowV1Append({ items: [{ id: "v1_2_STALE" }], nextCursor: "cur_v1_3_STALE", hasMore: false });
  await slowV1AppendPromise;

  const stAfter = ctrl.getState();
  if (JSON.stringify(stAfter.items.map((x) => x.id)) !== JSON.stringify(["v2_1"])) {
    throw new Error("F09: stale v1 append polluted v2 items: " + JSON.stringify(stAfter.items));
  }
  if (stAfter.cursor !== "cur_v2_2" || stAfter.hasMore !== true || stAfter.loading !== false || stAfter.error !== null) {
    throw new Error("F09: stale v1 append corrupted v2 metadata: " + JSON.stringify(stAfter));
  }

  // Case B: Stale v1 append rejects while v2 replace is STILL loading -> loading stays true & error stays null!
  let rejectStaleAppend;
  const pAppendV2 = ctrl.load({
    mode: "append",
    filters: { revision: "v2" },
    cursor: "cur_v2_2",
    defaultError: "err",
    fetcher: () => new Promise((_, reject) => { rejectStaleAppend = reject; }),
  });
  let resolveV3;
  const pV3 = ctrl.load({
    mode: "replace",
    filters: { revision: "v3" },
    defaultError: "err",
    fetcher: () => new Promise((resolve) => { resolveV3 = resolve; }),
  });
  rejectStaleAppend(new Error("stale network drop"));
  await pAppendV2;
  if (ctrl.getState().loading !== true || ctrl.getState().error !== null) {
    throw new Error("F09: stale append error cleared loading or polluted error of active v3 request!");
  }
  resolveV3({ items: [{ id: "v3_1" }], nextCursor: "cur_v3_2", hasMore: true });
  await pV3;

  // Case C: Same-filter append + refresh_head preserves appended pages, cursor, and hasMore!
  await ctrl.load({
    mode: "append",
    filters: { revision: "v3" },
    cursor: "cur_v3_2",
    defaultError: "err",
    fetcher: async () => ({ items: [{ id: "v3_2" }], nextCursor: "cur_v3_3", hasMore: true }),
  });
  await ctrl.load({
    mode: "refresh_head",
    filters: { revision: "v3" },
    defaultError: "err",
    fetcher: async () => ({ items: [{ id: "v3_0_new" }, { id: "v3_1", updated: true }], nextCursor: "cur_v3_2", hasMore: true }),
  });
  const stRef = ctrl.getState();
  if (JSON.stringify(stRef.items.map((x) => x.id)) !== JSON.stringify(["v3_0_new", "v3_1", "v3_2"])) {
    throw new Error("F09: same-filter refresh_head did not preserve appended page: " + JSON.stringify(stRef.items));
  }
  if (!stRef.items[1].updated || stRef.cursor !== "cur_v3_3" || stRef.hasMore !== true) {
    throw new Error("F09: same-filter refresh_head corrupted cursor/update: " + JSON.stringify(stRef));
  }
  console.log("F08_F09_OK");
})().catch((e) => { console.error(e); process.exit(1); });
"""
    proc = subprocess.run(
        [node_bin, "-e", node_test, sess, j1, j2],
        cwd=str(studio_ui_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "F08_F09_OK" in proc.stdout


def test_bench_dataset_input_output_len_contract():
    from ai_infra_bench.monitor.suite_config import validate_bench_params

    rand_params = validate_bench_params({"dataset": "random", "output_len": 256})
    assert rand_params["input_len"] == 1024
    assert rand_params["output_len"] == 256
    assert rand_params["num_requests"] == 64

    for ds in ("gsm8k", "gpqa", "sharegpt"):
        ds_params = validate_bench_params({"dataset": ds, "output_len": 512})
        assert ds_params["input_len"] is None
        assert ds_params["output_len"] == 512
        assert ds_params["num_requests"] is None

    import shutil
    import subprocess
    from pathlib import Path

    node_bin = shutil.which("node")
    studio_ui_dir = Path(__file__).resolve().parents[2] / "studio-ui"
    if node_bin and (studio_ui_dir / "node_modules" / "esbuild").exists():
        node_test = r"""
const esbuild = require("esbuild");
const out = esbuild.buildSync({
  entryPoints: ["src/lib/launchForm.ts"],
  bundle: true,
  write: false,
  format: "cjs",
  platform: "node",
});
const mod = { exports: {} };
new Function("exports", "module", "require", out.outputFiles[0].text)(mod.exports, mod, require);
const lf = mod.exports;

const target = {
  onlineTarget: lf.MANUAL_TARGET_VALUE,
  baseUrl: "http://127.0.0.1:30000",
  sessionName: "",
  model: "demo-model",
  revision: "",
};

const formGsm = {
  ...lf.createDefaultLaunchForm(),
  enableBench: true,
  bDataset: "gsm8k",
  bInLen: "", // should be ignored for non-random datasets!
  bNumReq: "", // empty => full dataset
  bOutLen: "512",
  bCacheRatio: "0.5", // should be ignored for non-random datasets!
};
const resGsm = lf.buildJobSubmission(target, formGsm);
if (!resGsm.ok) throw new Error("Expected non-random bench form to pass: " + JSON.stringify(resGsm.fieldErrors));
if ("input_len" in resGsm.payload.params) throw new Error("Expected input_len omitted for gsm8k");
if ("num_requests" in resGsm.payload.params) throw new Error("Expected num_requests omitted when blank for gsm8k");
if (resGsm.payload.params.output_len !== 512) throw new Error("Expected output_len=512");
if ("cache_ratio" in resGsm.payload.params) throw new Error("Expected cache_ratio omitted for gsm8k");
const cliGsm = lf.buildRedactedCliSnippet(resGsm.payload, "http://127.0.0.1:9091");
if (cliGsm.includes("--input-len") || cliGsm.includes("--num-requests") || !cliGsm.includes("--output-len 512")) {
  throw new Error("Unexpected CLI snippet for gsm8k: " + cliGsm);
}

const formRand = {
  ...lf.createDefaultLaunchForm(),
  enableBench: true,
  bDataset: "random",
  bInLen: "2048",
  bOutLen: "128",
};
const resRand = lf.buildJobSubmission(target, formRand);
if (!resRand.ok) throw new Error("Expected random bench form to pass");
if (resRand.payload.params.input_len !== 2048 || resRand.payload.params.output_len !== 128) {
  throw new Error("Unexpected random lengths: " + JSON.stringify(resRand.payload.params));
}
console.log("LAUNCH_DATASET_OK");
"""
        proc = subprocess.run(
            [node_bin, "-e", node_test],
            cwd=str(studio_ui_dir),
            capture_output=True,
            text=True,
            check=True,
        )
        assert "LAUNCH_DATASET_OK" in proc.stdout


def test_job_edit_delete_lifecycle_and_scopes(tmp_path):
    """Verify PATCH/DELETE /api/jobs/{id}: metadata edits, active-job 409 guard, artifact cleanup, and auth scopes."""
    from pathlib import Path

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    auth_tokens = {"read": "r-tok", "execute": "e-tok", "admin": "a-tok"}
    h_read = {"Authorization": "Bearer r-tok"}
    h_exec = {"Authorization": "Bearer e-tok"}

    server, base = _make_server(tmp_path, auth_tokens=auth_tokens)
    backend = _ConfigurableMockBackend(delay_s=0.01)
    slow_backend = _ConfigurableMockBackend(delay_s=0.35)
    backend.start()
    slow_backend.start()

    try:
        # 1. Submit a fast suite job (bench + eval_logits) with custom name, notes, and Idempotency-Key
        st, job = _http_json(
            opener,
            f"{base}/api/jobs",
            "POST",
            {
                "base_url": backend.base_url,
                "model": "demo-model",
                "revision": "rev-edit-1",
                "name": "initial-job-name",
                "notes": "initial note",
                "job_type": "suite",
                "params": {
                    "steps": [
                        {
                            "type": "bench",
                            "params": {
                                "dataset": "random",
                                "input_len": 16,
                                "output_len": 4,
                                "num_requests": 2,
                                "num_warmup_requests": 0,
                                "disable_flush_cache": True,
                                "max_concurrency": [1],
                            },
                        },
                        {
                            "type": "eval_logits",
                            "params": {
                                "ref_base_url": backend.base_url,
                                "max_tokens": 1,
                                "top_logprobs": 2,
                                "atol": 0.01,
                            },
                        },
                    ]
                },
            },
            headers={**h_exec, "Idempotency-Key": "edit-del-idem-001"},
        )
        assert st == 200
        assert job["name"] == "initial-job-name"
        assert job["notes"] == "initial note"

        done = _wait_terminal(opener, base, job["job_id"], headers=h_read)
        assert done["status"] == "succeeded", done.get("logs_text")
        assert len(done["run_ids"]) == 1
        assert len(done["eval_ids"]) == 1
        run_id = done["run_ids"][0]
        eval_id = done["eval_ids"][0]
        sid = done["session_id"]

        # Create a badcase artifact dir to confirm delete_job removes job-scoped dirs as well
        bc_dir = server.store.artifacts_dir / f"badcase_{job['job_id']}_single"
        bc_dir.mkdir(parents=True, exist_ok=True)
        (bc_dir / "cases.jsonl").write_text("{}\n", encoding="utf-8")

        req_path = server.store._bench_run_requests_path(run_id)
        assert req_path.is_file()
        eval_row = server.store._conn.execute(
            "SELECT cases_file FROM correctness_runs WHERE eval_id=?", (eval_id,)
        ).fetchone()
        assert eval_row is not None and eval_row["cases_file"]
        eval_cases_path = server.store.artifacts_dir / eval_row["cases_file"]
        assert eval_cases_path.is_file()

        # 2. Scope enforcement: read token rejected (401) on PATCH/DELETE; execute token succeeds
        st, _ = _http_json(
            opener,
            f"{base}/api/jobs/{job['job_id']}",
            "PATCH",
            {"name": "should-fail"},
            headers=h_read,
        )
        assert st == 401
        st, _ = _http_json(
            opener,
            f"{base}/api/jobs/{job['job_id']}",
            "DELETE",
            headers=h_read,
        )
        assert st == 401

        # Validation & 404 checks on PATCH
        st, err = _http_json(
            opener,
            f"{base}/api/jobs/{job['job_id']}",
            "PATCH",
            {"name": 123},
            headers=h_exec,
        )
        assert st == 400 and err["code"] == "invalid_param"
        st, err = _http_json(
            opener,
            f"{base}/api/jobs/job_missing_404",
            "PATCH",
            {"name": "x"},
            headers=h_exec,
        )
        assert st == 404 and err["code"] == "job_not_found"

        # 3. PATCH /api/jobs/{id} updates name & notes and is searchable via q=
        st, patched = _http_json(
            opener,
            f"{base}/api/jobs/{job['job_id']}",
            "PATCH",
            {"name": "edited-release-check", "notes": "verified after kernel bump"},
            headers=h_exec,
        )
        assert st == 200
        assert patched["name"] == "edited-release-check"
        assert patched["notes"] == "verified after kernel bump"

        st, got = _http_json(opener, f"{base}/api/jobs/{job['job_id']}", headers=h_read)
        assert st == 200 and got["name"] == "edited-release-check"

        st, page_name = _http_json(
            opener, f"{base}/api/jobs?q=edited-release-check", headers=h_read
        )
        assert st == 200 and [j["job_id"] for j in page_name["jobs"]] == [job["job_id"]]
        st, page_note = _http_json(
            opener, f"{base}/api/jobs?q=kernel%20bump", headers=h_read
        )
        assert st == 200 and [j["job_id"] for j in page_note["jobs"]] == [job["job_id"]]

        # 4. Active queued/running job MUST be rejected with 409 job_active on DELETE
        st, slow_job = _http_json(
            opener,
            f"{base}/api/jobs",
            "POST",
            {
                "base_url": slow_backend.base_url,
                "model": "demo-model",
                "revision": "rev-slow",
                "job_type": "bench",
                "params": {
                    "dataset": "random",
                    "input_len": 16,
                    "output_len": 4,
                    "num_requests": 8,
                    "num_warmup_requests": 0,
                    "disable_flush_cache": True,
                    "max_concurrency": [1],
                },
            },
            headers=h_exec,
        )
        assert st == 200
        st, conflict = _http_json(
            opener,
            f"{base}/api/jobs/{slow_job['job_id']}",
            "DELETE",
            headers=h_exec,
        )
        assert st == 409 and conflict["code"] == "job_active"

        # Cancel slow job and wait for terminal state, then DELETE succeeds
        st, _ = _http_json(
            opener,
            f"{base}/api/jobs/{slow_job['job_id']}/cancel",
            "POST",
            {},
            headers=h_exec,
        )
        assert st == 200
        _wait_terminal(opener, base, slow_job["job_id"], headers=h_read)
        st, del_slow = _http_json(
            opener,
            f"{base}/api/jobs/{slow_job['job_id']}",
            "DELETE",
            headers=h_exec,
        )
        assert st == 200 and del_slow["status"] == "deleted"

        # 5. Delete completed job -> cleans bench_runs, correctness_runs, job_idempotency, and files
        st, del_res = _http_json(
            opener,
            f"{base}/api/jobs/{job['job_id']}",
            "DELETE",
            headers=h_exec,
        )
        assert st == 200
        assert del_res["status"] == "deleted"
        assert del_res["deleted"] == job["job_id"]
        assert del_res["deleted_bench_runs"] == 1
        assert del_res["deleted_eval_runs"] == 1

        st, _ = _http_json(opener, f"{base}/api/jobs/{job['job_id']}", headers=h_read)
        assert st == 404
        st, _ = _http_json(opener, f"{base}/api/runs/{run_id}", headers=h_read)
        assert st == 404
        st, _ = _http_json(opener, f"{base}/api/evals/{eval_id}", headers=h_read)
        assert st == 404
        assert not req_path.exists()
        assert not eval_cases_path.exists()
        assert not bc_dir.exists()
        assert (
            server.store._conn.execute(
                "SELECT 1 FROM job_idempotency WHERE job_id=?", (job["job_id"],)
            ).fetchone()
            is None
        )

        st, sess_after = _http_json(
            opener, f"{base}/api/sessions/{sid}", headers=h_read
        )
        assert st == 200
        assert sess_after["bench_count"] == 0
        assert sess_after["eval_count"] == 0

        # Repeat DELETE returns 404
        st, err_repeat = _http_json(
            opener,
            f"{base}/api/jobs/{job['job_id']}",
            "DELETE",
            headers=h_exec,
        )
        assert st == 404 and err_repeat["code"] == "job_not_found"
    finally:
        server.stop()
        backend.stop()
        slow_backend.stop()


def test_backend_custom_headers_and_zero_secret_leakage(tmp_path):
    """Verify optional custom HTTP headers end-to-end (probe, register, bench, eval_logits) with zero DB/API/log secret leakage."""
    import shutil
    import subprocess
    from pathlib import Path

    class _AuthMockBackend:
        def __init__(self, required_auth: str, required_gw: str):
            self.required_auth = required_auth
            self.required_gw = required_gw
            self.seen_requests: list[tuple[str, dict[str, str]]] = []
            self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
            self.port = self.server.server_port
            self.base_url = f"http://127.0.0.1:{self.port}"
            self._thread = threading.Thread(
                target=self.server.serve_forever, daemon=True
            )

        def start(self):
            self._thread.start()

        def stop(self):
            self.server.shutdown()
            self.server.server_close()
            self._thread.join(timeout=5)

        def _make_handler(self):
            outer = self

            class Handler(BaseHTTPRequestHandler):
                def _check_auth(self) -> bool:
                    hdrs = {k.lower(): v for k, v in self.headers.items()}
                    outer.seen_requests.append((self.path, hdrs))
                    if (
                        hdrs.get("authorization") != outer.required_auth
                        or hdrs.get("x-gateway-key") != outer.required_gw
                    ):
                        raw = json.dumps(
                            {"error": "missing custom gateway headers"}
                        ).encode("utf-8")
                        self.send_response(401)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(raw)))
                        self.end_headers()
                        self.wfile.write(raw)
                        return False
                    return True

                def _send_json(self, payload):
                    raw = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

                def do_GET(self):
                    if not self._check_auth():
                        return
                    if self.path == "/get_server_info":
                        self._send_json(
                            {
                                "version": "0.4.6",
                                "server_args": {"served_model_name": "secure-model"},
                            }
                        )
                        return
                    if self.path == "/v1/models":
                        self._send_json(
                            {"data": [{"id": "secure-model", "owned_by": "sglang"}]}
                        )
                        return
                    if self.path == "/metrics":
                        body = b"sglang:token_usage 0.25\n"
                        self.send_response(200)
                        self.send_header("Content-Type", "text/plain")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    self.send_response(404)
                    self.end_headers()

                def do_POST(self):
                    if not self._check_auth():
                        return
                    length = int(self.headers.get("Content-Length") or 0)
                    body = (
                        json.loads(self.rfile.read(length).decode("utf-8"))
                        if length
                        else {}
                    )
                    if self.path == "/flush_cache":
                        self._send_json({"status": "flushed"})
                        return
                    if body.get("stream"):
                        chunks = [
                            {
                                "choices": [
                                    {
                                        "delta": {"content": "ok"},
                                        "finish_reason": "stop",
                                    }
                                ],
                                "usage": {"prompt_tokens": 8, "completion_tokens": 2},
                            }
                        ]
                        sse_bytes = (
                            "".join(
                                f"data: {json.dumps(c)}\n\n" for c in chunks
                            ).encode("utf-8")
                            + b"data: [DONE]\n\n"
                        )
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Content-Length", str(len(sse_bytes)))
                        self.end_headers()
                        self.wfile.write(sse_bytes)
                        return
                    self._send_json(
                        {
                            "choices": [
                                {
                                    "finish_reason": "stop",
                                    "message": {
                                        "role": "assistant",
                                        "content": "Paris",
                                    },
                                    "logprobs": {
                                        "content": [
                                            {
                                                "token": "Paris",
                                                "logprob": -0.05,
                                                "top_logprobs": [
                                                    {"token": "Paris", "logprob": -0.05}
                                                ],
                                            }
                                        ]
                                    },
                                }
                            ],
                            "usage": {"prompt_tokens": 8, "completion_tokens": 1},
                        }
                    )

                def log_message(self, *_args):
                    return None

            return Handler

    secret_auth = "CustomScheme tok-secret-654321"
    secret_gw = "gw-secret-987654"
    fallback_key = "api-key-should-be-overridden-333"
    custom_headers = {
        "Authorization": secret_auth,
        "X-Gateway-Key": secret_gw,
        "X-Tenant": "team-alpha",
    }

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    server, base = _make_server(tmp_path)
    backend = _AuthMockBackend(secret_auth, secret_gw)
    backend.start()

    try:
        # 1. Invalid / CR-LF injection headers rejected cleanly on probe, register, validate, create
        for bad_hdr in ({"X-Bad": "val\r\nevil"}, {"Bad Header": "v"}):
            for ep, payload in (
                ("/api/probe", {"base_url": backend.base_url, "headers": bad_hdr}),
                ("/api/register", {"url": backend.base_url, "headers": bad_hdr}),
                (
                    "/api/jobs/validate",
                    {"job_type": "bench", "params": {"headers": bad_hdr}},
                ),
                (
                    "/api/jobs",
                    {
                        "base_url": backend.base_url,
                        "job_type": "bench",
                        "params": {"headers": bad_hdr},
                    },
                ),
            ):
                st, err = _http_json(opener, f"{base}{ep}", "POST", payload)
                assert st == 400 and err["code"] == "invalid_param", (
                    ep,
                    bad_hdr,
                    st,
                    err,
                )

        # 2. /api/probe fails without headers and succeeds with headers
        st, probe_unauth = _http_json(
            opener, f"{base}/api/probe", "POST", {"base_url": backend.base_url}
        )
        assert st == 200 and probe_unauth["server_info"]["reachable"] is False

        st, probe_ok = _http_json(
            opener,
            f"{base}/api/probe",
            "POST",
            {
                "base_url": backend.base_url,
                "api_key": fallback_key,
                "headers": custom_headers,
            },
        )
        assert st == 200
        assert probe_ok["server_info"]["reachable"] is True
        assert probe_ok["server_info"]["model"] == "secure-model"
        assert probe_ok["metrics_available"] is True

        # 3. /api/register with optional probe headers enriches model while storing ZERO secrets
        st, reg_res = _http_json(
            opener,
            f"{base}/api/register",
            "POST",
            {
                "url": backend.base_url,
                "labels": ["env=secure"],
                "api_key": fallback_key,
                "headers": custom_headers,
            },
        )
        assert st == 200 and len(reg_res["sessions"]) == 1
        time.sleep(0.2)

        # 4. Run suite job (bench + eval_logits) verifying custom headers override api_key and reach backend
        backend.seen_requests.clear()
        st, job = _http_json(
            opener,
            f"{base}/api/jobs",
            "POST",
            {
                "base_url": backend.base_url,
                "model": "secure-model",
                "revision": "rev-hdr",
                "job_type": "suite",
                "params": {
                    "api_key": fallback_key,
                    "headers": custom_headers,
                    "steps": [
                        {
                            "type": "bench",
                            "params": {
                                "dataset": "random",
                                "input_len": 16,
                                "output_len": 4,
                                "num_requests": 2,
                                "num_warmup_requests": 1,
                                "disable_flush_cache": False,
                                "max_concurrency": [1],
                                "api_key": fallback_key,
                                "headers": custom_headers,
                            },
                        },
                        {
                            "type": "eval_logits",
                            "params": {
                                "max_tokens": 1,
                                "top_logprobs": 1,
                                "api_key": fallback_key,
                                "headers": custom_headers,
                            },
                        },
                    ],
                },
            },
        )
        assert st == 200
        done = _wait_terminal(opener, base, job["job_id"])
        assert done["status"] == "succeeded", done.get("logs_text")
        assert len(done["run_ids"]) == 1
        assert len(done["eval_ids"]) == 1

        # Confirm every backend request carried custom Authorization, X-Gateway-Key, and X-Tenant
        assert len(backend.seen_requests) >= 4
        post_paths = [p for p, _ in backend.seen_requests]
        assert any("/v1/completions" in p for p in post_paths)
        assert any("/v1/chat/completions" in p for p in post_paths)
        for _p, hdrs in backend.seen_requests:
            assert hdrs.get("authorization") == secret_auth
            assert hdrs.get("x-gateway-key") == secret_gw
            assert hdrs.get("x-tenant") == "team-alpha"

        # 5. Zero secret leakage in API responses, logs, and raw SQLite (+ WAL) bytes; non-sensitive X-Tenant kept
        st, got_job = _http_json(
            opener, f"{base}/api/jobs/{job['job_id']}?include_logs=true"
        )
        assert st == 200
        st, got_run = _http_json(opener, f"{base}/api/runs/{done['run_ids'][0]}")
        assert st == 200
        assert got_job["effective_params"]["headers"] == {"X-Tenant": "team-alpha"}

        server.store._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        raw_db_blobs = b""
        for candidate in (
            server.store.db_path,
            server.store.db_path.with_name(server.store.db_path.name + "-wal"),
        ):
            if candidate.exists():
                raw_db_blobs += candidate.read_bytes()
        serialized_api = (json.dumps(got_job) + json.dumps(got_run)).encode("utf-8")

        for leaked_needle in (
            b"tok-secret-654321",
            b"gw-secret-987654",
            b"api-key-should-be-overridden-333",
        ):
            assert leaked_needle not in raw_db_blobs
            assert leaked_needle not in serialized_api

        # 6. Verify frontend launchForm header parsing, payload attachment, redaction, and reuse safety
        node_bin = shutil.which("node")
        studio_ui_dir = Path(__file__).resolve().parents[2] / "studio-ui"
        if node_bin and (studio_ui_dir / "node_modules" / "esbuild").exists():
            node_test = r"""
const esbuild = require("esbuild");
const out = esbuild.buildSync({
  entryPoints: ["src/lib/launchForm.ts"],
  bundle: true,
  write: false,
  format: "cjs",
  platform: "node",
});
const mod = { exports: {} };
new Function("exports", "module", "require", out.outputFiles[0].text)(mod.exports, mod, require);
const lf = mod.exports;

const badHdrs = lf.parseCustomHeaders([{ id: "1", key: "X-A", value: "bad\nline" }]);
if (badHdrs.ok) throw new Error("Expected newline header to fail");

const form = {
  ...lf.createDefaultLaunchForm(),
  apiKey: "sk-secret-abc123",
  customHeaders: [
    { id: "1", key: "X-Gateway-Key", value: "gw-secret-xyz" },
    { id: "2", key: "X-Tenant", value: "team-alpha" },
  ],
};
const target = {
  onlineTarget: lf.MANUAL_TARGET_VALUE,
  baseUrl: "http://127.0.0.1:30000",
  sessionName: "",
  model: "demo-model",
  revision: "r1",
};
const sub = lf.buildJobSubmission(target, form);
if (!sub.ok) throw new Error("Expected valid custom headers submission: " + JSON.stringify(sub.errors));
if (sub.payload.params.headers["X-Gateway-Key"] !== "gw-secret-xyz" || sub.payload.params.headers["X-Tenant"] !== "team-alpha") {
  throw new Error("Expected headers attached to job payload");
}

const curl = lf.buildRedactedCurlSnippet(sub.payload, "http://127.0.0.1:9091");
if (curl.includes("sk-secret-abc123") || curl.includes("gw-secret-xyz") || !curl.includes("team-alpha")) {
  throw new Error("Redacted curl leaked secret or dropped safe header: " + curl);
}

const reused = lf.hydrateFormFromJob("bench", {
  model: "demo-model",
  headers: { "X-Gateway-Key": "stale-secret", "X-Tenant": "team-alpha" },
});
if (reused.apiKey !== "") throw new Error("Reuse must never carry apiKey");
if (reused.customHeaders.length !== 1 || reused.customHeaders[0].key !== "X-Tenant") {
  throw new Error("Reuse must strip secret headers while keeping safe headers: " + JSON.stringify(reused.customHeaders));
}
console.log("LAUNCH_HEADERS_OK");
"""
            proc = subprocess.run(
                [node_bin, "-e", node_test],
                cwd=str(studio_ui_dir),
                capture_output=True,
                text=True,
                check=True,
            )
            assert "LAUNCH_HEADERS_OK" in proc.stdout
    finally:
        server.stop()
        backend.stop()


def test_bench_job_logs_contain_full_tables_and_live_tps(tmp_path):
    """Verify completed bench job logs persist all ASCII summary tables and emit live_tps promptly."""
    from ai_infra_bench.monitor.runner import _JobProgressBar

    emitted: list[dict] = []
    bar = _JobProgressBar(4, emitted.append, "bench")
    bar.update(1)  # throttles subsequent non-forced emits
    emitted.clear()
    bar.set_postfix({"Avg TPS": "42.50 tokens/s"})
    assert emitted and emitted[-1]["live_tps"] == 42.5

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    server, base = _make_server(tmp_path)
    backend = _ConfigurableMockBackend(delay_s=0.01)
    backend.start()

    try:
        st, job = _http_json(
            opener,
            f"{base}/api/jobs",
            "POST",
            {
                "base_url": backend.base_url,
                "model": "demo-model",
                "revision": "rev-tbl",
                "job_type": "bench",
                "params": {
                    "dataset": "random",
                    "input_len": 16,
                    "output_len": 4,
                    "num_requests": 4,
                    "num_warmup_requests": 0,
                    "disable_flush_cache": True,
                    "max_concurrency": [1, 2],
                },
            },
        )
        assert st == 200
        done = _wait_terminal(opener, base, job["job_id"])
        assert done["status"] == "succeeded", done.get("logs_text")
        assert isinstance(done["progress"].get("live_tps"), (int, float))
        assert done["progress"]["live_tps"] > 0

        st, full_job = _http_json(
            opener, f"{base}/api/jobs/{job['job_id']}?include_logs=true"
        )
        assert st == 200
        logs = full_job["logs_text"]
        for expected_fragment in (
            "Benchmark Summary",
            "Latency & Token Metrics",
            "Finish Reason Statistics",
            "Output throughput",
            "Total token throughput",
            "TTFT",
            "TPOT(ecl the ttft)",
            "ITL",
            "Latency",
            "Global cache ratio",
            "+---",
        ):
            assert expected_fragment in logs, f"Missing {expected_fragment!r} in logs"
    finally:
        server.stop()
        backend.stop()


def test_history_view_target_dedup_and_responsive_layout():
    """Verify HistoryView target deduplication and responsive non-scrolling layout."""
    import shutil
    import subprocess
    from pathlib import Path

    node_bin = shutil.which("node")
    studio_ui_dir = Path(__file__).resolve().parents[2] / "studio-ui"
    if not node_bin or not (studio_ui_dir / "node_modules" / "esbuild").exists():
        pytest.skip("node/esbuild not available for studio-ui HistoryView verification")

    node_test = r"""
const esbuild = require("esbuild");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const assert = require("node:assert/strict");

function loadTsx(entryPoint) {
  const out = esbuild.buildSync({
    entryPoints: [entryPoint],
    bundle: true,
    write: false,
    format: "cjs",
    platform: "node",
    packages: "external",
    jsx: "automatic",
  });
  const mod = { exports: {} };
  new Function("exports", "module", "require", out.outputFiles[0].text)(
    mod.exports,
    mod,
    require
  );
  return mod.exports;
}

const {
  formatTargetIdentity,
  formatSessionShortLabel,
} = loadTsx("src/lib/historyDisplay.ts");
const { HistoryView } = loadTsx("src/views/HistoryView.tsx");

// 1. Verify deduplication across real user session/model/revision shapes.
const c1 = formatTargetIdentity({
  session_name: "Qwen4-35B-A3B-NVFP4 · tp2 · server-0",
  model: "Qwen4-35B-A3B-NVFP4",
  revision: "tp2",
});
assert.equal(c1.primary, "Qwen4-35B-A3B-NVFP4");
assert.equal(c1.revisionBadge, "tp2");
assert.deepEqual(c1.metaParts, ["server-0"]);

const c2 = formatTargetIdentity({
  session_name: "Qwen4-35B-A3B-NVFP4 · server-1",
  model: "Qwen4-35B-A3B-NVFP4",
  revision: "Qwen4-35B-A3B-NVFP4",
});
assert.equal(c2.primary, "Qwen4-35B-A3B-NVFP4");
assert.equal(c2.revisionBadge, null);
assert.deepEqual(c2.metaParts, ["server-1"]);

const c3 = formatTargetIdentity({
  session_name: "Qwen4-35B-A3B-NVFP4 · tp2",
  model: "Qwen4-35B-A3B-NVFP4",
  revision: "tp2",
});
assert.equal(c3.primary, "Qwen4-35B-A3B-NVFP4");
assert.equal(c3.revisionBadge, "tp2");
assert.deepEqual(c3.metaParts, []);

const c4 = formatTargetIdentity({
  session_name: "Qwen4-35B-A3B-NVFP4",
  model: "Qwen4-35B-A3B-NVFP4",
  revision: null,
});
assert.equal(c4.primary, "Qwen4-35B-A3B-NVFP4");
assert.equal(c4.revisionBadge, null);
assert.deepEqual(c4.metaParts, []);

const c5 = formatTargetIdentity({
  session_name: "H200 生产基线",
  model: "Qwen4-35B-A3B-NVFP4",
  revision: "tp2",
});
assert.equal(c5.primary, "H200 生产基线");
assert.equal(c5.revisionBadge, "tp2");
assert.deepEqual(c5.metaParts, ["Qwen4-35B-A3B-NVFP4"]);

assert.equal(
  formatSessionShortLabel({
    name: "Qwen4-35B-A3B-NVFP4 · tp2 · server-0",
    model: "Qwen4-35B-A3B-NVFP4",
    revision: "tp2",
  }),
  "Qwen4-35B-A3B-NVFP4 · tp2"
);
assert.equal(
  formatSessionShortLabel({
    name: "Qwen4-35B-A3B-NVFP4",
    model: "Qwen4-35B-A3B-NVFP4",
    revision: null,
  }),
  "Qwen4-35B-A3B-NVFP4"
);

// 2. Render HistoryView in SSR for both jobs & sessions tabs.
const sampleSessions = [
  {
    session_id: "sess_base_01",
    target_label: "server-0",
    name: "Qwen4-35B-A3B-NVFP4 · tp2 · server-0",
    base_url: "http://10.0.0.1:30000",
    status: "online",
    mode: "pull",
    model: "Qwen4-35B-A3B-NVFP4",
    revision: "tp2",
    is_baseline: true,
    started_at: 1700000000,
    bench_count: 3,
    eval_count: 0,
    peak_output_tps: 1873.4,
  },
  {
    session_id: "sess_cand_02",
    target_label: "server-1",
    name: "Qwen4-35B-A3B-NVFP4 · server-1",
    base_url: "http://10.0.0.2:30001",
    status: "offline",
    mode: "pull",
    model: "Qwen4-35B-A3B-NVFP4",
    revision: null,
    is_baseline: false,
    started_at: 1700000500,
    bench_count: 2,
    eval_count: 1,
    peak_output_tps: 1600.9,
  },
];

const sampleJobs = [
  {
    job_id: "job_20261217_4b157e",
    session_id: "sess_base_01",
    session_name: "Qwen4-35B-A3B-NVFP4 · tp2 · server-0",
    model: "Qwen4-35B-A3B-NVFP4",
    revision: "tp2",
    job_type: "bench",
    status: "succeeded",
    progress: { pct: 100, live_tps: 567.8 },
    run_ids: ["r1", "r2", "r3"],
    eval_ids: [],
    created_at: 1700000100,
  },
  {
    job_id: "job_20261217_1c3ae9",
    session_id: "sess_cand_02",
    session_name: "Qwen4-35B-A3B-NVFP4 · server-1",
    model: "Qwen4-35B-A3B-NVFP4",
    revision: "Qwen4-35B-A3B-NVFP4",
    job_type: "bench",
    status: "succeeded",
    progress: { pct: 100, live_tps: 1600.9 },
    run_ids: ["r4", "r5"],
    eval_ids: [],
    created_at: 1700000600,
  },
];

const noop = () => {};
const asyncNoop = async () => {};
const baseProps = {
  onTabChange: noop,
  jobs: sampleJobs,
  jobFilters: {},
  onJobFiltersChange: noop,
  jobsHasMore: false,
  jobsLoading: false,
  jobsError: null,
  onLoadMoreJobs: noop,
  onRetryJobs: noop,
  sessions: sampleSessions,
  sessionFilters: {},
  onSessionFiltersChange: noop,
  sessionsHasMore: false,
  sessionsLoading: false,
  sessionsError: null,
  onLoadMoreSessions: noop,
  onRetrySessions: noop,
  baseSessionId: "sess_base_01",
  candSessionId: "sess_cand_02",
  baselineJobId: "job_20261217_4b157e",
  candidateJobId: null,
  selectedBaseSession: sampleSessions[0],
  selectedCandSession: sampleSessions[1],
  onOpenCompare: noop,
  onOpenJobConsole: noop,
  onCancelJob: asyncNoop,
  onSelectJobAsBase: noop,
  onSelectJobAsCand: noop,
  onReuseJobConfig: asyncNoop,
  onUpdateJobMeta: asyncNoop,
  onDeleteJob: noop,
  onSelectAsBase: noop,
  onSelectAsCand: noop,
  onPinBaseline: asyncNoop,
  onUpdateSessionMeta: asyncNoop,
  onDeleteSession: noop,
  onJumpToComparePair: noop,
  onJumpToLaunch: noop,
};

const jobsHtml = ReactDOMServer.renderToStaticMarkup(
  React.createElement(HistoryView, { ...baseProps, activeTab: "jobs" })
);
assert(!jobsHtml.includes("版本未知"), "Unexpected 版本未知 in jobs HTML");
assert(jobsHtml.includes("history-table-jobs"), "Missing history-table-jobs class");
assert(jobsHtml.includes('popover="auto"'), "Missing native popover=auto attribute");
assert(jobsHtml.includes("日志") && jobsHtml.includes("编辑") && jobsHtml.includes("删除"));
assert(!jobsHtml.includes('role="menu"'), "Popover must not use role=menu");
assert(!jobsHtml.includes('role="menuitem"'), "Popover must not use role=menuitem");
assert(!jobsHtml.includes("aria-haspopup"), "Popover trigger must not set aria-haspopup");

const sessionsHtml = ReactDOMServer.renderToStaticMarkup(
  React.createElement(HistoryView, { ...baseProps, activeTab: "sessions" })
);
assert(!sessionsHtml.includes("版本未知"), "Unexpected 版本未知 in sessions HTML");
assert(sessionsHtml.includes("history-table-sessions"), "Missing history-table-sessions class");
assert(sessionsHtml.includes("基线 A") && sessionsHtml.includes("候选 B"));
assert(sessionsHtml.includes("编辑") && sessionsHtml.includes("删除"));

console.log("HISTORY_VIEW_UI_OK");
"""
    proc = subprocess.run(
        [node_bin, "-e", node_test],
        cwd=str(studio_ui_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "HISTORY_VIEW_UI_OK" in proc.stdout


def test_api_compare_plot_metrics_and_studio_integration(tmp_path):
    """Verify /api/compare/plot-metrics (A/B, dual-job, multi-session, embed/download) & Studio UI wiring."""
    import importlib.util
    import shutil
    import subprocess
    import urllib.error
    from pathlib import Path

    server, base = _make_server(tmp_path)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _fetch_raw(url: str):
        req = urllib.request.Request(url, method="GET")
        try:
            with opener.open(req, timeout=8) as resp:
                return resp.status, dict(resp.headers), resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            return (
                exc.code,
                dict(exc.headers),
                exc.read().decode("utf-8", errors="replace"),
            )

    def _extract_page_data(doc: str) -> dict:
        s = doc.index('<script id="metrics-data" type="application/json">')
        s = doc.index(">", s) + 1
        e = doc.index("</script>", s)
        return json.loads(doc[s:e])

    try:
        store = server.store
        s1 = store.upsert_online_session(
            base_url="http://127.0.0.1:31001",
            target_label="server-0",
            model="Qwen4-35B",
            revision="tp2",
        )["session_id"]
        s2 = store.upsert_online_session(
            base_url="http://127.0.0.1:31002",
            target_label="server-1",
            model="Qwen4-35B",
            revision="tp4",
        )["session_id"]
        s3 = store.upsert_online_session(
            base_url="http://127.0.0.1:31003",
            target_label="server-2",
            model="Qwen4-35B",
            revision="tp8",
        )["session_id"]

        j1 = store.create_job(s1, "bench", {"dataset": "random"})["job_id"]
        j2 = store.create_job(s1, "bench", {"dataset": "random"})["job_id"]

        def _make_rec(tps: float, ttft: float, tpot: float, conc: int = 8) -> dict:
            return {
                "mode": "concurrency",
                "max_concurrency": conc,
                "peak_concurrency": conc,
                "summary": {
                    "duration_s": 10.0,
                    "request_throughput_rps": tps / 50.0,
                    "output_throughput_tps": tps,
                    "total_token_throughput_tps": tps * 2.0,
                    "total_requests": 32,
                    "successful_requests": 32,
                },
                "metrics": {
                    "ttft_ms": {
                        "mean": ttft,
                        "p50": ttft,
                        "p95": ttft * 1.4,
                        "p99": ttft * 1.8,
                    },
                    "tpot_ms": {
                        "mean": tpot,
                        "p50": tpot,
                        "p95": tpot * 1.3,
                        "p99": tpot * 1.6,
                    },
                    "latency_ms": {
                        "mean": ttft + tpot * 32,
                        "p95": (ttft + tpot * 32) * 1.3,
                    },
                },
                "spec_tokens": {
                    "total_proposed_drafts": 100,
                    "total_correct_drafts": 60,
                    "total_verify_count": 40,
                    "accept_rate_pct": 60.0,
                    "accept_length": 1.5,
                },
                "finish_reasons": {"stop": {"requests": 32, "pct": 100.0}},
            }

        snap = {"dataset": "random", "input_len": 512, "output_len": 128}
        store.add_bench_run(
            session_id=s1,
            job_id=j1,
            yaml_record=_make_rec(1000.0, 20.0, 12.0, 8),
            workload="random 512/128",
            config_snapshot=snap,
        )
        store.add_bench_run(
            session_id=s1,
            job_id=j2,
            yaml_record=_make_rec(1250.0, 18.0, 10.0, 8),
            workload="random 512/128",
            config_snapshot=snap,
        )
        store.add_bench_run(
            session_id=s2,
            yaml_record=_make_rec(1400.0, 16.0, 9.0, 8),
            workload="random 512/128",
            config_snapshot=snap,
        )
        store.add_bench_run(
            session_id=s3,
            yaml_record=_make_rec(1650.0, 14.0, 8.0, 8),
            workload="random 512/128",
            config_snapshot=snap,
        )

        # 1. Two-session A/B comparison
        st, _hdrs, doc = _fetch_raw(
            f"{base}/api/compare/plot-metrics?sessions={s1},{s2}&stat=p95"
        )
        assert st == 200
        pdata = _extract_page_data(doc)
        assert len(pdata["labels"]) == 2
        assert pdata["default_baseline"] == pdata["labels"][0]
        assert pdata["default_stat"] == "P95"
        cat_names = {c["name"] for c in pdata["categories"]}
        assert {
            "Benchmark Summary",
            "Latency & Token Metrics",
            "Spec Tokens Statistics",
            "Finish Reason Statistics",
        }.issubset(cat_names)

        # 2. Same-session dual-job comparison
        st, _hdrs, job_doc = _fetch_raw(
            f"{base}/api/compare/plot-metrics?sessions={s1}&baseline_job_id={j1}&candidate_job_id={j2}"
        )
        assert st == 200
        jp = _extract_page_data(job_doc)
        assert len(jp["labels"]) == 2
        assert jp["default_baseline"] == jp["labels"][0]
        tps_vals = sorted(r["Output throughput"] for r in jp["runs"])
        assert tps_vals == [1000.0, 1250.0]

        # 3. Multi-session 3-session comparison
        st, _hdrs, multi_doc = _fetch_raw(
            f"{base}/api/compare/plot-metrics?sessions={s1},{s2},{s3}&baseline={s2}"
        )
        assert st == 200
        mp = _extract_page_data(multi_doc)
        assert len(mp["labels"]) == 3
        assert "tp4" in mp["default_baseline"]

        # 4. Embed + theme + local plotly asset
        st, _hdrs, embed_doc = _fetch_raw(
            f"{base}/api/compare/plot-metrics?sessions={s1},{s2}&embed=1&theme=dark&stat=p99&frame_id=frm-abc"
        )
        assert st == 200
        assert '<html lang="en" class="aib-embed">' in embed_doc
        assert '<meta name="color-scheme" content="dark">' in embed_doc
        ep = _extract_page_data(embed_doc)
        assert ep["embed"] is True
        assert ep["frame_id"] == "frm-abc"
        assert ep["default_stat"] == "P99"
        if importlib.util.find_spec("plotly") is not None:
            assert 'src="/assets/plotly.min.js"' in embed_doc
            ast_code, ahdrs, abody = _fetch_raw(f"{base}/assets/plotly.min.js")
            assert ast_code == 200
            assert "javascript" in ahdrs.get("Content-Type", "")
            assert len(abody) > 10000

        # 5. Standalone download uses CDN Plotly and attachment header
        st, dl_hdrs, dl_doc = _fetch_raw(
            f"{base}/api/compare/plot-metrics?sessions={s1},{s2}&download=1"
        )
        assert st == 200
        assert "attachment" in dl_hdrs.get("Content-Disposition", "")
        assert "https://cdn.plot.ly/plotly-2.35.2.min.js" in dl_doc
        assert 'class="aib-embed"' not in dl_doc

        # 6. Error handling (400 missing sessions, 404 unknown session)
        st_bad, _h, _b = _fetch_raw(f"{base}/api/compare/plot-metrics")
        assert st_bad == 400
        st_missing, _h, _b = _fetch_raw(
            f"{base}/api/compare/plot-metrics?sessions=sess_does_not_exist"
        )
        assert st_missing == 404

        # 7. Studio UI SSR checks for CompareView iframe + HistoryView plot-metrics button
        node_bin = shutil.which("node")
        studio_ui_dir = Path(__file__).resolve().parents[2] / "studio-ui"
        if node_bin and (studio_ui_dir / "node_modules" / "esbuild").exists():
            node_test = r"""
const esbuild = require("esbuild");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const assert = require("node:assert/strict");

function loadTsx(entryPoint) {
  const out = esbuild.buildSync({
    entryPoints: [entryPoint],
    bundle: true,
    write: false,
    format: "cjs",
    platform: "node",
    packages: "external",
    jsx: "automatic",
  });
  const mod = { exports: {} };
  new Function("exports", "module", "require", out.outputFiles[0].text)(
    mod.exports,
    mod,
    require
  );
  return mod.exports;
}

const { CompareView } = loadTsx("src/views/CompareView.tsx");
const { HistoryView } = loadTsx("src/views/HistoryView.tsx");

const noop = () => {};
const asyncNoop = async () => {};
const sessA = {
  session_id: "sess_a",
  name: "Qwen4-35B · tp2",
  base_url: "http://127.0.0.1:30000",
  status: "online",
  mode: "pull",
  model: "Qwen4-35B",
  revision: "tp2",
  bench_count: 1,
  eval_count: 0,
};
const sessB = {
  session_id: "sess_b",
  name: "Qwen4-35B · tp4",
  base_url: "http://127.0.0.1:30001",
  status: "online",
  mode: "pull",
  model: "Qwen4-35B",
  revision: "tp4",
  bench_count: 1,
  eval_count: 0,
};

const cmpHtml = ReactDOMServer.renderToStaticMarkup(
  React.createElement(CompareView, {
    sessions: [sessA, sessB],
    sessionsHasMore: false,
    selectedBaseSession: sessA,
    selectedCandSession: sessB,
    onRememberSession: noop,
    platformInfo: {},
    activeTab: "perf",
    onTabChange: noop,
    baseSessionId: "sess_a",
    candSessionId: "sess_b",
    baselineJobId: null,
    candidateJobId: null,
    statKey: "p95",
    onStatKeyChange: noop,
    workloadScope: null,
    onWorkloadScopeChange: noop,
    highlightedLoadKey: null,
    onHighlightedLoadKeyChange: noop,
    rules: {},
    onRulesChange: noop,
    onClearRules: noop,
    compareData: {
      baseline_session: sessA,
      candidate_session: sessB,
      matched: [
        {
          row_id: "r1",
          load_key: "c=8",
          workload: "random",
          mode: "concurrency",
          max_concurrency: 8,
          request_rate: null,
          rounds: 1,
          baseline_rounds: 1,
          candidate_rounds: 1,
          baseline_run_ids: ["ra"],
          candidate_run_ids: ["rb"],
          status: "ok",
          output_throughput_tps: { baseline: 1000, candidate: 1400, delta: 400, delta_pct: 40, direction: "improved", unit: "tok/s" },
          total_token_throughput_tps: { baseline: 2000, candidate: 2800, delta: 800, delta_pct: 40, direction: "improved", unit: "tok/s" },
          request_throughput_rps: { baseline: 10, candidate: 14, delta: 4, delta_pct: 40, direction: "improved", unit: "req/s" },
          ttft_p95_ms: { baseline: 20, candidate: 16, delta: -4, delta_pct: -20, direction: "improved", unit: "ms" },
          tpot_p95_ms: { baseline: 12, candidate: 9, delta: -3, delta_pct: -25, direction: "improved", unit: "ms" },
          e2e_p95_ms: { baseline: 200, candidate: 150, delta: -50, delta_pct: -25, direction: "improved", unit: "ms" },
          ttft_ms: { p95: { baseline: 20, candidate: 16, delta: -4, delta_pct: -20, direction: "improved", unit: "ms" } },
          tpot_ms: { p95: { baseline: 12, candidate: 9, delta: -3, delta_pct: -25, direction: "improved", unit: "ms" } },
          itl_ms: { p95: { baseline: 12, candidate: 9, delta: -3, delta_pct: -25, direction: "improved", unit: "ms" } },
          latency_ms: { p95: { baseline: 200, candidate: 150, delta: -50, delta_pct: -25, direction: "improved", unit: "ms" } },
          failure_rate: { baseline: 0, candidate: 0, delta: 0, delta_pp: 0, direction: "unchanged", unit: "%" },
          goodput_rps: { configured: false, baseline: null, candidate: null, delta: null, direction: "unknown", unit: "req/s" },
        },
      ],
      unmatched: [],
      correctness: [],
      config_diffs: [],
      ambiguities: [],
    },
    compareLoading: false,
    compareError: null,
    missingRecordNotice: null,
    onRetryCompare: noop,
    onSelectBase: noop,
    onSelectCand: noop,
    onSwapSessions: noop,
    onSelectJobs: noop,
    onPinBaseline: asyncNoop,
    onSyncUrlEval: noop,
    initialEvalInspect: null,
    onJumpToLaunch: noop,
  })
);
assert(cmpHtml.includes("/api/compare/plot-metrics"), "CompareView missing plot-metrics iframe");

const histHtml = ReactDOMServer.renderToStaticMarkup(
  React.createElement(HistoryView, {
    activeTab: "sessions",
    onTabChange: noop,
    jobs: [],
    jobFilters: {},
    onJobFiltersChange: noop,
    jobsHasMore: false,
    jobsLoading: false,
    jobsError: null,
    onLoadMoreJobs: noop,
    onRetryJobs: noop,
    sessions: [sessA, sessB],
    sessionFilters: {},
    onSessionFiltersChange: noop,
    sessionsHasMore: false,
    sessionsLoading: false,
    sessionsError: null,
    onLoadMoreSessions: noop,
    onRetrySessions: noop,
    baseSessionId: null,
    candSessionId: null,
    baselineJobId: null,
    candidateJobId: null,
    selectedBaseSession: null,
    selectedCandSession: null,
    onOpenCompare: noop,
    onOpenJobConsole: noop,
    onCancelJob: asyncNoop,
    onSelectJobAsBase: noop,
    onSelectJobAsCand: noop,
    onReuseJobConfig: asyncNoop,
    onUpdateJobMeta: asyncNoop,
    onDeleteJob: noop,
    onSelectAsBase: noop,
    onSelectAsCand: noop,
    onPinBaseline: asyncNoop,
    onUpdateSessionMeta: asyncNoop,
    onDeleteSession: noop,
    onJumpToComparePair: noop,
    onJumpToLaunch: noop,
  })
);
assert(histHtml.includes("plot-metrics 对比"), "HistoryView missing plot-metrics button");
console.log("PLOT_METRICS_UI_OK");
"""
            proc = subprocess.run(
                [node_bin, "-e", node_test],
                cwd=str(studio_ui_dir),
                capture_output=True,
                text=True,
                check=True,
            )
            assert "PLOT_METRICS_UI_OK" in proc.stdout
    finally:
        server.stop()


def test_archive_edit_model_revision_and_job_eval_summary(tmp_path):
    """Verify archive/restore, model/revision editing sync, job eval_summary, and SSR UI."""
    import shutil
    import subprocess
    from pathlib import Path

    server, base = _make_server(tmp_path)
    opener = _opener_for_url(base)
    try:
        sess = server.store.upsert_online_session(
            base_url="http://127.0.0.1:30099",
            mode="external",
            name="qwen-offline",
            model="Qwen4-Old",
            revision="tp1",
            force_new=True,
        )
        sid = sess["session_id"]
        job_done = server.store.create_job(
            sid,
            "eval_dataset",
            {"suite": "gsm8k"},
            name="initial-eval",
        )
        jid_done = job_done["job_id"]
        server.store.add_bench_run(
            session_id=sid,
            job_id=jid_done,
            workload="sharegpt",
            round_num=1,
            config_snapshot={"workload_name": "sharegpt", "num_requests": 10},
            yaml_record={
                "mode": "concurrency",
                "max_concurrency": 4,
                "request_rate": None,
                "summary": {
                    "output_throughput_tps": 567.8,
                    "request_throughput_rps": 12.0,
                    "total_requests": 10,
                    "successful_requests": 10,
                    "failed_requests": 0,
                },
                "metrics": {
                    "ttft_ms": {"p95": 45.0},
                    "tpot_ms": {"p95": 12.0},
                    "latency_ms": {"p95": 180.0},
                },
            },
        )
        server.store.add_correctness_run(
            session_id=sid,
            job_id=jid_done,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=True,
            correct_rate=0.925,
            summary={"total_cases": 40, "correct_cases": 37},
            cases=[{"idx": i, "correct": i < 37} for i in range(40)],
        )
        server.store.update_job(jid_done, status="succeeded", result_passed=True)

        job_running = server.store.create_job(
            sid,
            "bench",
            {"num_requests": 20},
        )
        jid_running = job_running["job_id"]
        server.store.update_job(jid_running, status="running")

        # 1. GET /api/jobs exposes eval_summary + peak_output_tps
        st, jobs_payload = _http_json(opener, f"{base}/api/jobs?limit=20")
        assert st == 200
        fetched_done = next(j for j in jobs_payload["jobs"] if j["job_id"] == jid_done)
        assert fetched_done["peak_output_tps"] == 567.8
        assert len(fetched_done["eval_summary"]) == 1
        assert fetched_done["eval_summary"][0]["suite_name"] == "gsm8k"
        assert fetched_done["eval_summary"][0]["correct_rate"] == 0.925
        assert fetched_done["eval_summary"][0]["cases_count"] == 40
        assert fetched_done["eval_summary"][0]["passed"] is True

        # 2. PATCH /api/jobs updates model/revision and syncs to parent session
        st, patched_job = _http_json(
            opener,
            f"{base}/api/jobs/{jid_done}",
            "PATCH",
            {
                "model": "Qwen4-35B",
                "revision": "tp4-fp8",
                "name": "gsm8k-tp4",
                "notes": "tuned",
            },
        )
        assert st == 200
        assert patched_job["model"] == "Qwen4-35B"
        assert patched_job["revision"] == "tp4-fp8"
        assert patched_job["name"] == "gsm8k-tp4"
        assert patched_job["notes"] == "tuned"

        st, sess_after = _http_json(opener, f"{base}/api/sessions/{sid}")
        assert st == 200
        assert sess_after["model"] == "Qwen4-35B"
        assert sess_after["revision"] == "tp4-fp8"

        # 3. PATCH /api/jobs rejects archiving a running job with 409
        st, err_409 = _http_json(
            opener, f"{base}/api/jobs/{jid_running}", "PATCH", {"archived": True}
        )
        assert st == 409

        # 4. Archive/restore & archived query filters on /api/jobs and /api/sessions
        st, arch_job = _http_json(
            opener, f"{base}/api/jobs/{jid_done}", "PATCH", {"archived": True}
        )
        assert st == 200 and arch_job["archived"] is True

        st, active_jobs = _http_json(opener, f"{base}/api/jobs")
        assert st == 200
        assert all(j["job_id"] != jid_done for j in active_jobs["jobs"])

        st, archived_jobs = _http_json(opener, f"{base}/api/jobs?archived=archived")
        assert st == 200
        assert [j["job_id"] for j in archived_jobs["jobs"]] == [jid_done]

        st, all_jobs = _http_json(opener, f"{base}/api/jobs?archived=all")
        assert st == 200
        assert {j["job_id"] for j in all_jobs["jobs"]} >= {jid_done, jid_running}

        st, arch_sess = _http_json(
            opener,
            f"{base}/api/sessions/{sid}",
            "PATCH",
            {"archived": True, "model": "Qwen4-Final", "revision": "rev-final"},
        )
        assert st == 200
        assert arch_sess["archived"] is True
        assert arch_sess["model"] == "Qwen4-Final"
        assert arch_sess["revision"] == "rev-final"

        st, active_sess = _http_json(opener, f"{base}/api/sessions")
        assert st == 200 and all(
            s["session_id"] != sid for s in active_sess["sessions"]
        )

        st, archived_sess = _http_json(opener, f"{base}/api/sessions?archived=archived")
        assert st == 200 and [s["session_id"] for s in archived_sess["sessions"]] == [
            sid
        ]

        st, restored_sess = _http_json(
            opener, f"{base}/api/sessions/{sid}", "PATCH", {"archived": False}
        )
        assert st == 200 and restored_sess["archived"] is False

        # 5. Studio UI SSR checks for simplified labels, eval scores, archived badge & candidate cancel
        node_bin = shutil.which("node")
        studio_ui_dir = Path(__file__).resolve().parents[2] / "studio-ui"
        if node_bin and (studio_ui_dir / "node_modules" / "esbuild").exists():
            node_test = r"""
const esbuild = require("esbuild");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const assert = require("node:assert/strict");

function loadTsx(entryPoint) {
  const out = esbuild.buildSync({
    entryPoints: [entryPoint],
    bundle: true,
    write: false,
    format: "cjs",
    platform: "node",
    packages: "external",
    jsx: "automatic",
  });
  const mod = { exports: {} };
  new Function("exports", "module", "require", out.outputFiles[0].text)(
    mod.exports,
    mod,
    require
  );
  return mod.exports;
}

const { HistoryView } = loadTsx("src/views/HistoryView.tsx");
const { CompareView } = loadTsx("src/views/CompareView.tsx");
const noop = () => {};
const asyncNoop = async () => {};

const archivedJob = {
  job_id: "job_eval_1",
  session_id: "sess_1",
  job_type: "eval_dataset",
  status: "succeeded",
  model: "Qwen4-35B",
  revision: "tp4",
  archived: true,
  peak_output_tps: 567.8,
  eval_summary: [{ eval_id: "ev_1", suite_name: "gsm8k", correct_rate: 0.925, cases_count: 40, passed: true }],
  run_ids: ["run_1"],
  eval_ids: ["ev_1"],
  created_at: 1700000000,
};

const sessItem = {
  session_id: "sess_1",
  name: "Qwen4-35B · tp4",
  base_url: "http://127.0.0.1:30000",
  status: "offline",
  mode: "offline",
  model: "Qwen4-35B",
  revision: "tp4",
  archived: true,
  bench_count: 1,
  eval_count: 1,
  peak_output_tps: 567.8,
  eval_brief: { gsm8k: { eval_id: "ev_1", eval_type: "dataset", status: "ok", passed: true, correct_rate: 0.925 } },
};

const jobsHtml = ReactDOMServer.renderToStaticMarkup(
  React.createElement(HistoryView, {
    activeTab: "jobs",
    onTabChange: noop,
    jobs: [archivedJob],
    jobFilters: {},
    onJobFiltersChange: noop,
    jobsHasMore: false,
    jobsLoading: false,
    jobsError: null,
    onLoadMoreJobs: noop,
    onRetryJobs: noop,
    sessions: [sessItem],
    sessionFilters: {},
    onSessionFiltersChange: noop,
    sessionsHasMore: false,
    sessionsLoading: false,
    sessionsError: null,
    onLoadMoreSessions: noop,
    onRetrySessions: noop,
    baseSessionId: "sess_1",
    candSessionId: "sess_1",
    baselineJobId: null,
    candidateJobId: "job_eval_1",
    selectedBaseSession: sessItem,
    selectedCandSession: sessItem,
    onOpenCompare: noop,
    onClearBase: noop,
    onClearCand: noop,
    onOpenJobConsole: noop,
    onCancelJob: asyncNoop,
    onSelectJobAsBase: noop,
    onSelectJobAsCand: noop,
    onReuseJobConfig: asyncNoop,
    onUpdateJobMeta: asyncNoop,
    onDeleteJob: noop,
    onSelectAsBase: noop,
    onSelectAsCand: noop,
    onPinBaseline: asyncNoop,
    onUpdateSessionMeta: asyncNoop,
    onDeleteSession: noop,
    onJumpToComparePair: noop,
    onJumpToLaunch: noop,
  })
);
assert(jobsHtml.includes("模型版本"), "Missing 模型版本 tab label");
assert(!jobsHtml.includes("服务会话账本"), "Unexpected 服务会话账本 label");
assert(!jobsHtml.includes("版本未知"), "Unexpected 版本未知");
assert(jobsHtml.includes("gsm8k") && jobsHtml.includes("92.5%"), "Missing eval score in jobs table");
assert(jobsHtml.includes("已归档"), "Missing 已归档 badge");
assert(jobsHtml.includes("取消候选 B"), "Missing 取消候选 B action");
assert(jobsHtml.includes('popover="auto"'), "Missing native popover");

const sessHtml = ReactDOMServer.renderToStaticMarkup(
  React.createElement(HistoryView, {
    activeTab: "sessions",
    onTabChange: noop,
    jobs: [archivedJob],
    jobFilters: {},
    onJobFiltersChange: noop,
    jobsHasMore: false,
    jobsLoading: false,
    jobsError: null,
    onLoadMoreJobs: noop,
    onRetryJobs: noop,
    sessions: [sessItem],
    sessionFilters: {},
    onSessionFiltersChange: noop,
    sessionsHasMore: false,
    sessionsLoading: false,
    sessionsError: null,
    onLoadMoreSessions: noop,
    onRetrySessions: noop,
    baseSessionId: "sess_1",
    candSessionId: "sess_1",
    baselineJobId: null,
    candidateJobId: null,
    selectedBaseSession: sessItem,
    selectedCandSession: sessItem,
    onOpenCompare: noop,
    onClearBase: noop,
    onClearCand: noop,
    onOpenJobConsole: noop,
    onCancelJob: asyncNoop,
    onSelectJobAsBase: noop,
    onSelectJobAsCand: noop,
    onReuseJobConfig: asyncNoop,
    onUpdateJobMeta: asyncNoop,
    onDeleteJob: noop,
    onSelectAsBase: noop,
    onSelectAsCand: noop,
    onPinBaseline: asyncNoop,
    onUpdateSessionMeta: asyncNoop,
    onDeleteSession: noop,
    onJumpToComparePair: noop,
    onJumpToLaunch: noop,
  })
);
assert(sessHtml.includes("gsm8k") && sessHtml.includes("92.5%"), "Missing eval score in sessions table");
assert(sessHtml.includes("取消 B") && sessHtml.includes('popover="auto"'));
assert(!sessHtml.includes("版本未知"));

const cmpSingleHtml = ReactDOMServer.renderToStaticMarkup(
  React.createElement(CompareView, {
    sessions: [sessItem],
    sessionsHasMore: false,
    selectedBaseSession: sessItem,
    selectedCandSession: null,
    onRememberSession: noop,
    platformInfo: {},
    activeTab: "perf",
    onTabChange: noop,
    baseSessionId: "sess_1",
    candSessionId: null,
    baselineJobId: null,
    candidateJobId: null,
    statKey: "p95",
    onStatKeyChange: noop,
    workloadScope: null,
    onWorkloadScopeChange: noop,
    highlightedLoadKey: null,
    onHighlightedLoadKeyChange: noop,
    rules: {},
    onRulesChange: noop,
    onClearRules: noop,
    compareData: {
      baseline_session: sessItem,
      candidate_session: null,
      comparison_mode: "single",
      single_execution: true,
      matched: [
        {
          load_key: "sharegpt:c4",
          workload: "sharegpt",
          mode: "concurrency",
          max_concurrency: 4,
          request_rate: null,
          baseline_run_ids: ["run_1"],
          candidate_run_ids: [],
          output_throughput_tps: { baseline: 567.8, candidate: null, direction: "equal" },
          ttft_ms: { baseline: 45.0, candidate: null, direction: "equal" },
          tpot_ms: { baseline: 12.0, candidate: null, direction: "equal" },
          e2e_ms: { baseline: 180.0, candidate: null, direction: "equal" },
          failure_rate: { baseline: 0, candidate: null, direction: "equal" },
          telemetry: { baseline_available: false, candidate_available: false },
        },
      ],
      unmatched: [],
      correctness: [],
    },
    compareLoading: false,
    compareError: null,
    missingRecordNotice: null,
    onRetryCompare: noop,
    onSelectBase: noop,
    onSelectCand: noop,
    onClearBase: noop,
    onClearCand: noop,
    onSwapSessions: noop,
    onSelectJobs: noop,
    onPinBaseline: asyncNoop,
    onSyncUrlEval: noop,
    initialEvalInspect: null,
    onJumpToLaunch: noop,
  })
);
assert(cmpSingleHtml.includes("单版本查看"), "Missing single-version indicator");
assert(cmpSingleHtml.includes("/api/compare/plot-metrics"), "Missing single-version plot-metrics iframe");
assert(!cmpSingleHtml.includes("版本未知"));

const cmpDualHtml = ReactDOMServer.renderToStaticMarkup(
  React.createElement(CompareView, {
    sessions: [sessItem],
    sessionsHasMore: false,
    selectedBaseSession: sessItem,
    selectedCandSession: sessItem,
    onRememberSession: noop,
    platformInfo: {},
    activeTab: "perf",
    onTabChange: noop,
    baseSessionId: "sess_1",
    candSessionId: "sess_1",
    baselineJobId: null,
    candidateJobId: null,
    statKey: "p95",
    onStatKeyChange: noop,
    workloadScope: null,
    onWorkloadScopeChange: noop,
    highlightedLoadKey: null,
    onHighlightedLoadKeyChange: noop,
    rules: {},
    onRulesChange: noop,
    onClearRules: noop,
    compareData: {
      baseline_session: sessItem,
      candidate_session: sessItem,
      comparison_mode: "dual",
      single_execution: false,
      matched: [],
      unmatched: [],
      correctness: [],
    },
    compareLoading: false,
    compareError: null,
    missingRecordNotice: null,
    onRetryCompare: noop,
    onSelectBase: noop,
    onSelectCand: noop,
    onClearBase: noop,
    onClearCand: noop,
    onSwapSessions: noop,
    onSelectJobs: noop,
    onPinBaseline: asyncNoop,
    onSyncUrlEval: noop,
    initialEvalInspect: null,
    onJumpToLaunch: noop,
  })
);
assert(cmpDualHtml.includes("取消候选 B"), "Missing 取消候选 B button");
assert(!cmpDualHtml.includes("版本未知"));
console.log("UX_UPGRADE_SSR_OK");
"""
            proc = subprocess.run(
                [node_bin, "-e", node_test],
                cwd=str(studio_ui_dir),
                capture_output=True,
                text=True,
            )
            assert (
                proc.returncode == 0
            ), f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            assert "UX_UPGRADE_SSR_OK" in proc.stdout
    finally:
        server.stop()
