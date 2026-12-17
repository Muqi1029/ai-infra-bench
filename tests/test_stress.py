"""Comprehensive unit and integration tests for Task A04 (Stress-Coordinated Accuracy)."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import pytest

from ai_infra_bench.badcase.schema import validate_badcase_spec
from ai_infra_bench.performance.struct import OutputMetric
from ai_infra_bench.stress import (
    StressConfigError,
    StressRunConfig,
    execute_stress_run,
    parse_duration_seconds,
    validate_stress_config,
)
from ai_infra_bench.stress.cli import main as stress_cli_main


class _StressMockServer:
    """Thread-safe mock OpenAI server tracking exact received & inflight counts."""

    def __init__(
        self,
        handler_fn: Callable[
            [str, dict[str, Any], dict[str, str], int, int], tuple[int, Any]
        ],
    ) -> None:
        self.handler_fn = handler_fn
        self._lock = threading.Lock()
        self.total_received = 0
        self.bg_received = 0
        self.probe_received = 0
        self.active_total = 0
        self.active_bg = 0
        self.active_probes = 0
        self.peak_bg = 0
        self.peak_total = 0
        self.probe_dispatch_bg_inflight: list[int] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "_StressMockServer":
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length).decode("utf-8") if length else "{}"
                body = json.loads(raw) if raw else {}
                headers_lower = {k.lower(): v for k, v in self.headers.items()}
                req_id = headers_lower.get("x-request-id", "")
                is_probe = bool(req_id) and "-p" in req_id

                with parent._lock:
                    parent.total_received += 1
                    seq = parent.total_received
                    parent.active_total += 1
                    parent.peak_total = max(parent.peak_total, parent.active_total)
                    if is_probe:
                        parent.probe_received += 1
                        parent.active_probes += 1
                        bg_now = parent.active_bg
                        parent.probe_dispatch_bg_inflight.append(bg_now)
                    else:
                        parent.bg_received += 1
                        parent.active_bg += 1
                        parent.peak_bg = max(parent.peak_bg, parent.active_bg)
                        bg_now = parent.active_bg

                try:
                    status_code, resp = parent.handler_fn(
                        self.path, body, headers_lower, seq, bg_now
                    )
                    if (
                        body.get("stream")
                        and status_code == 200
                        and isinstance(resp, list)
                    ):
                        chunks_bytes = (
                            b"".join(
                                f"data: {json.dumps(c, ensure_ascii=False)}\n\n".encode(
                                    "utf-8"
                                )
                                for c in resp
                            )
                            + b"data: [DONE]\n\n"
                        )
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Content-Length", str(len(chunks_bytes)))
                        self.end_headers()
                        self.wfile.write(chunks_bytes)
                        self.wfile.flush()
                    else:
                        payload = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                        self.send_response(status_code)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with parent._lock:
                        parent.active_total = max(0, parent.active_total - 1)
                        if is_probe:
                            parent.active_probes = max(0, parent.active_probes - 1)
                        else:
                            parent.active_bg = max(0, parent.active_bg - 1)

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


def _sse_ok_chunks(text: str = "ok") -> list[dict[str, Any]]:
    return [
        {"choices": [{"delta": {"content": text}, "finish_reason": None}]},
        {
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 8, "completion_tokens": 4},
        },
    ]


def _chat_ok(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-stress",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 8, "completion_tokens": 4},
    }


def _sample_suite(case_id: str = "probe-42", priority: str = "P0") -> dict[str, Any]:
    return {
        "version": 1,
        "name": "stress-test-suite",
        "required_priorities": ["P0"],
        "cases": [
            {
                "case_id": case_id,
                "priority": priority,
                "tags": ["deterministic"],
                "stream": False,
                "payload": {
                    "messages": [{"role": "user", "content": "Output 42"}],
                    "temperature": 0,
                    "max_tokens": 8,
                },
                "assert": {"exact": "42"},
            }
        ],
    }


def _sample_workload(count: int = 4) -> list[dict[str, Any]]:
    return [
        {
            "messages": [{"role": "user", "content": f"bg prompt {i}"}],
            "max_tokens": 8,
            "temperature": 0,
        }
        for i in range(count)
    ]


# ---------------------------------------------------------------------------
# 1. Duration parsing & preflight validation
# ---------------------------------------------------------------------------


def test_parse_duration_seconds_and_preflight_validation(tmp_path: Path) -> None:
    assert parse_duration_seconds("30s") == pytest.approx(30.0)
    assert parse_duration_seconds("5m") == pytest.approx(300.0)
    assert parse_duration_seconds("1h") == pytest.approx(3600.0)
    assert parse_duration_seconds("250ms") == pytest.approx(0.25)
    assert parse_duration_seconds("12.5") == pytest.approx(12.5)
    assert parse_duration_seconds(0, allow_zero=True) == 0.0

    for bad in ("0", "-5s", "abc", "", "inf", True):
        with pytest.raises(StressConfigError):
            parse_duration_seconds(bad)  # type: ignore[arg-type]

    # Reject isolated-only specialty groups in stress preflight
    for isolated_grp in (
        "cancel_recovery",
        "prefix_cache",
        "batch_invariance",
        "speculative_decoding",
    ):
        cfg = StressRunConfig(
            workload_requests=_sample_workload(1),
            specialty_groups=[isolated_grp],
            duration_s="1s",
            probe_interval_s="0.5s",
        )
        with pytest.raises(StressConfigError, match="isolated-only"):
            validate_stress_config(cfg)

    # Explicit override allows isolated group, while A04-compatible groups pass directly
    cfg_ok = StressRunConfig(
        workload_requests=_sample_workload(1),
        specialty_groups=["streaming_thinking_tools"],
        duration_s="1s",
        probe_interval_s="0.5s",
        result_dir=tmp_path / "compat",
    )
    tiers, wl, suite, groups = validate_stress_config(cfg_ok)
    assert len(tiers) == 1
    assert len(wl) == 1
    assert len(suite.cases) >= 1
    assert groups == ("streaming_thinking_tools",)

    cfg_override = StressRunConfig(
        workload_requests=_sample_workload(1),
        specialty_groups=["cancel_recovery"],
        cases_data=_sample_suite(),
        allow_isolated_specialty=True,
        duration_s="1s",
        probe_interval_s="0.5s",
    )
    _, _, merged_suite, _ = validate_stress_config(cfg_override)
    assert len(merged_suite.cases) >= 1


# ---------------------------------------------------------------------------
# 2. Core acceptance: server fails ONLY when bg_inflight >= 4 at dispatch time
# ---------------------------------------------------------------------------


def test_stress_load_dependent_failure_c1_passes_c8_fails_and_exact_counts(
    tmp_path: Path,
) -> None:
    def handler(
        path: str, body: dict[str, Any], headers: dict[str, str], seq: int, bg_now: int
    ) -> tuple[int, Any]:
        req_id = headers.get("x-request-id", "")
        if req_id and "-p" in req_id:
            time.sleep(0.01)
            answer = "WRONG_UNDER_LOAD" if bg_now >= 4 else "42"
            return 200, _chat_ok(answer)
        time.sleep(0.04)
        return 200, _sse_ok_chunks("bg")

    with _StressMockServer(handler) as srv:
        cfg = StressRunConfig(
            base_url=srv.base_url,
            api_key="sk-secret-do-not-leak-1234",
            model="demo-model",
            workload_requests=_sample_workload(4),
            cases_data=_sample_suite(),
            max_concurrency=[1, 8],
            duration_s=0.45,
            probe_interval_s=0.1,
            probe_concurrency=1,
            warmup_requests=3,
            probe_timeout_s=5.0,
            request_timeout_s=5.0,
            drain_timeout_s=3.0,
            result_dir=tmp_path / "out",
            label="load-dep",
        )
        summary = asyncio.run(execute_stress_run(cfg))

        # Overall gate: c1 passed, c8 failed -> exit_code=1, passed=False
        assert summary["exit_code"] == 1
        assert summary["passed"] is False
        assert summary["status"] == "ok"

        counters = summary["counters"]
        assert counters["issued_warmup_requests"] == 3
        assert counters["issued_bg_requests"] > 0
        assert counters["issued_probe_requests"] > 0
        assert (
            counters["total_issued_requests"]
            == counters["issued_warmup_requests"]
            + counters["issued_bg_requests"]
            + counters["issued_probe_requests"]
        )
        assert srv.total_received == counters["total_issued_requests"]
        assert srv.active_total == 0

        tiers = {t["tier_label"]: t for t in summary["tiers"]}
        assert tiers["c1"]["exit_code"] == 0
        assert tiers["c1"]["passed"] is True
        assert tiers["c1"]["overlap_proof"]["overlap_count"] >= 1
        assert tiers["c1"]["probe_metrics"]["probe_accuracy"] == pytest.approx(1.0)

        assert tiers["c8"]["exit_code"] == 1
        assert tiers["c8"]["passed"] is False
        assert tiers["c8"]["overlap_proof"]["overlap_count"] >= 1
        assert tiers["c8"]["counters"]["observed_peak_bg_inflight"] >= 4
        assert tiers["c8"]["probe_metrics"]["repro_count"] >= 1
        assert (
            tiers["c8"]["probe_metrics"]["first_failure_bg_inflight_at_dispatch"] >= 4
        )
        assert tiers["c8"]["probe_metrics"]["first_failure_request_id"]
        assert tiers["c8"]["probe_metrics"]["first_failure_payload"] is not None
        assert tiers["c8"]["probe_metrics"]["failure_windows"]

        # Verify A03 count_faults_by_type integration
        fc = summary["probe_metrics"]["fault_counts"]
        assert (
            fc["denominators"]["assertion_failed_attempts"]
            == summary["probe_metrics"]["assertion_failed_probes"]
        )
        assert (
            fc["denominators"]["passed_attempts"]
            == summary["probe_metrics"]["passed_probes"]
        )

        # Verify artifacts & no secret leak
        out_dir = tmp_path / "out"
        for rel in (
            "summary.json",
            "details/expected.json",
            "details/probes.jsonl",
            "details/background.jsonl",
        ):
            p = out_dir / rel
            assert p.is_file(), f"missing artifact {rel}"
            assert "sk-secret-do-not-leak-1234" not in p.read_text(encoding="utf-8")

        probe_rows = [
            json.loads(line)
            for line in (out_dir / "details" / "probes.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        assert len(probe_rows) == counters["issued_probe_attempts"]
        assert all("bg_inflight_at_dispatch" in r for r in probe_rows)
        assert all("bg_inflight_peak_during_probe" in r for r in probe_rows)
        assert all("window_bucket" in r for r in probe_rows)
        assert all("probe_latency_ms" in r for r in probe_rows)


# ---------------------------------------------------------------------------
# 3. Incomplete / Unverifiable gates (exit_code = 2)
# ---------------------------------------------------------------------------


def test_background_all_failed_returns_exit_code_2(tmp_path: Path) -> None:
    def handler(
        path: str, body: dict[str, Any], headers: dict[str, str], seq: int, bg_now: int
    ) -> tuple[int, Any]:
        req_id = headers.get("x-request-id", "")
        if req_id and "-p" in req_id:
            return 200, _chat_ok("42")
        time.sleep(0.02)
        return 503, {"error": {"message": "backend overloaded"}}

    with _StressMockServer(handler) as srv:
        cfg = StressRunConfig(
            base_url=srv.base_url,
            workload_requests=_sample_workload(2),
            cases_data=_sample_suite(),
            max_concurrency=[4],
            duration_s=0.3,
            probe_interval_s=0.1,
            result_dir=tmp_path / "bg_fail",
        )
        summary = asyncio.run(execute_stress_run(cfg))
        assert summary["exit_code"] == 2
        assert summary["status"] != "ok"
        assert summary["passed"] is None
        assert summary["background_metrics"]["successful_requests"] == 0
        assert summary["background_metrics"]["failure_rate"] == pytest.approx(1.0)
        assert srv.total_received == summary["counters"]["total_issued_requests"]


def test_probe_timeout_returns_exit_code_2_and_not_model_wrong(tmp_path: Path) -> None:
    def handler(
        path: str, body: dict[str, Any], headers: dict[str, str], seq: int, bg_now: int
    ) -> tuple[int, Any]:
        req_id = headers.get("x-request-id", "")
        if req_id and "-p" in req_id:
            time.sleep(0.35)
            return 200, _chat_ok("42")
        time.sleep(0.03)
        return 200, _sse_ok_chunks("ok")

    with _StressMockServer(handler) as srv:
        cfg = StressRunConfig(
            base_url=srv.base_url,
            workload_requests=_sample_workload(2),
            cases_data=_sample_suite(),
            max_concurrency=[2],
            duration_s=0.3,
            probe_interval_s=0.1,
            probe_timeout_s=0.08,
            request_timeout_s=2.0,
            drain_timeout_s=1.0,
            result_dir=tmp_path / "probe_timeout",
        )
        summary = asyncio.run(execute_stress_run(cfg))
        assert summary["exit_code"] == 2
        assert summary["passed"] is None
        assert summary["status"] == "incomplete"
        assert summary["probe_metrics"]["request_errors"] >= 1
        assert summary["probe_metrics"]["timeout_errors"] >= 1
        # Timeouts must NEVER be counted as model assertion failures
        assert summary["probe_metrics"]["assertion_failed_probes"] == 0
        assert summary["counters"]["bg_inflight"] == 0
        assert summary["counters"]["probe_inflight"] == 0
        time.sleep(0.35)
        assert srv.active_total == 0


def test_zero_overlap_guard_with_total_inflight_cap_1(tmp_path: Path) -> None:
    def handler(
        path: str, body: dict[str, Any], headers: dict[str, str], seq: int, bg_now: int
    ) -> tuple[int, Any]:
        req_id = headers.get("x-request-id", "")
        if req_id and "-p" in req_id:
            time.sleep(0.02)
            return 200, _chat_ok("42")
        time.sleep(0.03)
        return 200, _sse_ok_chunks("ok")

    with _StressMockServer(handler) as srv:
        # total_inflight_cap=1 forces background and probe to serialize -> zero overlap!
        cfg = StressRunConfig(
            base_url=srv.base_url,
            workload_requests=_sample_workload(2),
            cases_data=_sample_suite(),
            max_concurrency=[1],
            total_inflight_cap=1,
            probe_concurrency=1,
            duration_s=0.35,
            probe_interval_s=0.1,
            result_dir=tmp_path / "zero_overlap",
        )
        summary = asyncio.run(execute_stress_run(cfg))
        assert summary["exit_code"] == 2
        assert summary["status"] == "incomplete"
        assert summary["passed"] is None
        assert summary["overlap_proof"]["zero_overlap"] is True
        assert summary["overlap_proof"]["overlap_count"] == 0
        assert summary["probe_metrics"]["passed_probes"] >= 1


def test_zero_valid_probes_returns_exit_code_2(tmp_path: Path) -> None:
    def handler(
        path: str, body: dict[str, Any], headers: dict[str, str], seq: int, bg_now: int
    ) -> tuple[int, Any]:
        req_id = headers.get("x-request-id", "")
        if req_id and "-p" in req_id:
            return 500, {"error": {"message": "probe endpoint error"}}
        time.sleep(0.02)
        return 200, _sse_ok_chunks("ok")

    with _StressMockServer(handler) as srv:
        cfg = StressRunConfig(
            base_url=srv.base_url,
            workload_requests=_sample_workload(2),
            cases_data=_sample_suite(),
            max_concurrency=[2],
            duration_s=0.3,
            probe_interval_s=0.1,
            result_dir=tmp_path / "zero_valid",
        )
        summary = asyncio.run(execute_stress_run(cfg))
        assert summary["exit_code"] == 2
        assert summary["status"] == "incomplete"
        assert summary["passed"] is None
        assert summary["probe_metrics"]["valid_probes"] == 0
        assert summary["probe_metrics"]["request_errors"] >= 1


# ---------------------------------------------------------------------------
# 4. Mid-tier cancellation preserves partial evidence & leaves zero lingering
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cancel_mode", ["event", "task_cancel"])
def test_mid_tier_cancellation_preserves_evidence_and_no_lingering_requests(
    tmp_path: Path, cancel_mode: str
) -> None:
    def handler(
        path: str, body: dict[str, Any], headers: dict[str, str], seq: int, bg_now: int
    ) -> tuple[int, Any]:
        req_id = headers.get("x-request-id", "")
        if req_id and "-p" in req_id:
            time.sleep(0.02)
            return 200, _chat_ok("42")
        time.sleep(0.05)
        return 200, _sse_ok_chunks("ok")

    async def _run() -> dict[str, Any] | None:
        cancel_evt = asyncio.Event()
        cfg = StressRunConfig(
            base_url=srv.base_url,
            workload_requests=_sample_workload(3),
            cases_data=_sample_suite(),
            max_concurrency=[4],
            duration_s=5.0,
            probe_interval_s=0.08,
            drain_timeout_s=1.0,
            result_dir=tmp_path / f"cancel_{cancel_mode}",
        )
        task = asyncio.create_task(execute_stress_run(cfg, cancel_event=cancel_evt))
        await asyncio.sleep(0.25)
        if cancel_mode == "event":
            cancel_evt.set()
            return await task
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return None

    with _StressMockServer(handler) as srv:
        res = asyncio.run(_run())
        # Allow any aborted socket close in server thread to complete
        time.sleep(0.1)
        assert srv.active_total == 0

        out_dir = tmp_path / f"cancel_{cancel_mode}"
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        if res is not None:
            assert res["status"] == "cancelled"
        assert summary["status"] == "cancelled"
        assert summary["cancelled"] is True
        assert summary["passed"] is None
        assert summary["exit_code"] == 2
        assert summary["counters"]["bg_inflight"] == 0
        assert summary["counters"]["probe_inflight"] == 0
        assert (out_dir / "details" / "expected.json").is_file()
        assert (out_dir / "details" / "probes.jsonl").is_file()
        assert (out_dir / "details" / "background.jsonl").is_file()
        assert summary["counters"]["issued_bg_requests"] >= 1


# ---------------------------------------------------------------------------
# 5. Fixed-clock / isolation: warmup & probes NEVER pollute background metrics
# ---------------------------------------------------------------------------


def test_warmup_and_probes_never_pollute_background_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Probe returns giant completion_tokens/latency; warmup returns 9999 tokens;
    # background returns exact controlled OutputMetric objects.
    def handler(
        path: str, body: dict[str, Any], headers: dict[str, str], seq: int, bg_now: int
    ) -> tuple[int, Any]:
        return 200, {
            "id": "probe-huge",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "42"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5000, "completion_tokens": 8888},
        }

    bg_call_count = 0
    measured_started = asyncio.Event()
    stress_done = asyncio.Event()

    async def fake_bg_request_fn(
        session: Any, url: str, payload: dict[str, Any]
    ) -> OutputMetric:
        nonlocal bg_call_count
        bg_call_count += 1
        # Identify warmup by first 2 calls vs measured tier
        if bg_call_count <= 2:
            await asyncio.sleep(0.005)
            return OutputMetric(
                payload=payload,
                ttft_ms=999.0,
                latency_ms=9999.0,
                prompt_tokens=9999,
                completion_tokens=9999,
                success=True,
                finish_reason="stop",
            )
        measured_started.set()
        await asyncio.sleep(0.03)
        return OutputMetric(
            payload=payload,
            ttft_ms=10.0,
            latency_ms=40.0,
            prompt_tokens=5,
            completion_tokens=10,
            success=True,
            finish_reason="stop",
        )

    # Deterministic monotonic clock stepping cleanly for tier timing
    fake_now = [100.0]

    def fake_monotonic() -> float:
        return fake_now[0]

    async def advance_clock() -> None:
        # Hold clock steady during warmup, then step in 0.05s increments until tier finishes
        await asyncio.wait_for(measured_started.wait(), timeout=5.0)
        for _ in range(200):
            if stress_done.is_set():
                break
            await asyncio.sleep(0.02)
            fake_now[0] += 0.05

    monkeypatch.setattr("ai_infra_bench.stress.runner._monotonic", fake_monotonic)

    async def _run() -> dict[str, Any]:
        cfg = StressRunConfig(
            base_url=srv.base_url,
            workload_requests=_sample_workload(2),
            cases_data=_sample_suite(),
            max_concurrency=[2],
            duration_s=0.25,
            probe_interval_s=0.1,
            warmup_requests=2,
            bg_request_fn=fake_bg_request_fn,
            result_dir=tmp_path / "isolation",
        )
        adv_task = asyncio.create_task(advance_clock())
        try:
            res = await asyncio.wait_for(execute_stress_run(cfg), timeout=8.0)
            return res
        finally:
            stress_done.set()
            measured_started.set()
            await adv_task

    with _StressMockServer(handler) as srv:
        summary = asyncio.run(_run())
        assert summary["exit_code"] == 0
        assert summary["passed"] is True
        assert summary["counters"]["issued_warmup_requests"] == 2
        measured_bg_count = bg_call_count - 2
        bg_m = summary["background_metrics"]
        assert bg_m["total_requests"] == measured_bg_count
        assert bg_m["successful_requests"] == measured_bg_count
        assert bg_m["failed_requests"] == 0
        assert bg_m["total_completion_tokens"] == measured_bg_count * 10
        assert bg_m["total_prompt_tokens"] == measured_bg_count * 5
        assert bg_m["latency_ms"]["mean"] == pytest.approx(40.0)
        assert bg_m["ttft_ms"]["mean"] == pytest.approx(10.0)
        # Duration is deterministic >= 0.25s from stepped monotonic clock
        actual_dur = float(summary["tiers"][0]["actual_duration_s"])
        assert actual_dur >= 0.25
        assert bg_m["output_throughput_tps"] == pytest.approx(
            (measured_bg_count * 10) / actual_dur, rel=1e-3
        )
        assert bg_m["request_throughput_rps"] == pytest.approx(
            measured_bg_count / actual_dur, rel=1e-3
        )


# ---------------------------------------------------------------------------
# 6. Bounded queue missed intervals + QPS tier + CLI JSON integration
# ---------------------------------------------------------------------------


def test_qps_tier_missed_probe_intervals_and_cli_json(
    tmp_path: Path, capsys: Any
) -> None:
    def handler(
        path: str, body: dict[str, Any], headers: dict[str, str], seq: int, bg_now: int
    ) -> tuple[int, Any]:
        req_id = headers.get("x-request-id", "")
        if req_id and "-p" in req_id:
            time.sleep(0.12)
            return 200, _chat_ok("42")
        time.sleep(0.06)
        return 200, _sse_ok_chunks("ok")

    with _StressMockServer(handler) as srv:
        # 1. Bounded queue test (queue size 1 with probe slower than interval)
        cfg = StressRunConfig(
            base_url=srv.base_url,
            workload_requests=_sample_workload(2),
            cases_data=_sample_suite(),
            qps=[40.0],
            burstiness=0.0,
            duration_s=0.35,
            probe_interval_s=0.03,
            probe_concurrency=1,
            probe_queue_maxsize=1,
            result_dir=tmp_path / "qps_missed",
        )
        summary = asyncio.run(execute_stress_run(cfg))
        assert summary["exit_code"] == 0
        assert summary["tiers"][0]["tier_label"] == "qps40"
        assert summary["counters"]["missed_probe_intervals"] >= 1

        # 2. CLI end-to-end test
        wl_file = tmp_path / "traffic.jsonl"
        wl_file.write_text(
            "\n".join(json.dumps(item) for item in _sample_workload(2)) + "\n",
            encoding="utf-8",
        )
        cases_file = tmp_path / "cases.yaml"
        import yaml

        cases_file.write_text(yaml.safe_dump(_sample_suite()), encoding="utf-8")

        cli_dir = tmp_path / "cli_out"
        rc = stress_cli_main(
            [
                "--workload",
                str(wl_file),
                "--cases",
                str(cases_file),
                "--max-concurrency",
                "1",
                "2",
                "--duration",
                "300ms",
                "--probe-interval",
                "100ms",
                "--base-url",
                srv.base_url,
                "--result-dir",
                str(cli_dir),
                "--format",
                "json",
            ]
        )
        assert rc == 0
        captured = capsys.readouterr()
        cli_summary = json.loads(captured.out)
        assert cli_summary["exit_code"] == 0
        assert cli_summary["passed"] is True
        assert [t["tier_label"] for t in cli_summary["tiers"]] == ["c1", "c2"]

        # 3. CLI preflight error on isolated specialty group returns exit code 2
        rc_bad = stress_cli_main(
            [
                "--workload",
                str(wl_file),
                "--specialty-groups",
                "cancel_recovery",
                "--base-url",
                srv.base_url,
            ]
        )
        assert rc_bad == 2
