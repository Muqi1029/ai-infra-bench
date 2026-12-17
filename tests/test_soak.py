"""Tests for A06 long-duration soak stability, post-burst recovery, and telemetry alignment."""

from __future__ import annotations

import asyncio
import heapq
import json
import subprocess
import sys
import time
import tracemalloc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event as ThreadEvent
from threading import Thread
from typing import Any, Dict, List

import pytest

from ai_infra_bench.performance.request_events import load_request_events
from ai_infra_bench.performance.struct import OutputMetric
from ai_infra_bench.soak import cli as soak_cli
from ai_infra_bench.soak.runner import SoakConfig, SoakConfigError, run_soak
from ai_infra_bench.soak.windowing import (
    UNKNOWN,
    evaluate_soak_windows,
    parse_duration_seconds,
    parse_soak_prometheus_text,
)


class DiscreteFakeClock:
    """Deterministic virtual monotonic clock + priority-queue asyncio sleep."""

    def __init__(self, start: float = 1000.0) -> None:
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


def _make_fake_metric(
    payload: Dict[str, Any],
    *,
    ttft_ms: float = 20.0,
    tpot_ms: float = 5.0,
    completion_tokens: int = 10,
    prompt_tokens: int = 16,
    success: bool = True,
    error_message: str | None = None,
    http_status: int = 200,
    itl_ms: List[float] | None = None,
) -> OutputMetric:
    latency_ms = ttft_ms + max(0, completion_tokens - 1) * tpot_ms
    out = OutputMetric(
        payload=payload,
        ttft_ms=ttft_ms if success else 0.0,
        latency_ms=latency_ms if success else 10.0,
        itl_ms=(
            list(itl_ms)
            if itl_ms is not None
            else ([tpot_ms] * max(0, completion_tokens - 1))
        ),
        success=success,
        error_message=error_message,
        finish_reason="stop" if success else None,
        prompt_tokens=prompt_tokens if success else 0,
        completion_tokens=completion_tokens if success else 0,
    )
    out._http_status = http_status
    out._is_streaming = bool(payload.get("stream", True) is not False)
    return out


# ---------------------------------------------------------------------------
# 1. Fake-clock 12h simulations
# ---------------------------------------------------------------------------


def test_fake_clock_12h_steady_baseline(tmp_path: Path) -> None:
    clock = DiscreteFakeClock(start=100.0)
    t0 = 100.0

    async def _req(
        session: Any, url: str, payload: Dict[str, Any], **kwargs: Any
    ) -> OutputMetric:
        await clock.sleep(0.05)
        return _make_fake_metric(
            payload, ttft_ms=20.0, tpot_ms=5.0, completion_tokens=10
        )

    cfg = SoakConfig(
        payload_requests=[
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 10}
        ],
        qps=0.5,
        duration="12h",
        window="60s",
        steady_windows=3,
        consecutive_windows=2,
        recovery_timeout="300s",
        result_dir=tmp_path,
    )

    result = asyncio.run(
        clock.drive(
            run_soak(
                cfg,
                request_fn=_req,
                client_session=object(),
                _monotonic=clock.monotonic,
                _sleep=clock.sleep,
            )
        )
    )

    assert result.status == "ok"
    assert result.passed is True
    assert result.exit_code == 0
    assert result.summary["window_count"] == 720
    assert result.summary["reconciliation"]["arrived_requests"] == 21600
    assert result.summary["reconciliation"]["completed_success"] == 21600
    assert result.summary["reconciliation"]["completed_failed"] == 0
    assert result.summary["reconciliation"]["incomplete_requests"] == 0
    assert result.summary["reconciliation"]["reconciled"] is True
    assert result.summary["anomalies"] == []
    assert result.summary["phase_timeline"]["clock_source"] == "virtual_or_injected"
    assert result.summary["phase_timeline"][
        "actual_measurement_duration_s"
    ] == pytest.approx(43200.0, abs=1.0)

    win_lines = (tmp_path / "windows.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(win_lines) == 720
    saved_summary = json.loads(
        (tmp_path / "soak_summary.json").read_text(encoding="utf-8")
    )
    assert saved_summary["passed"] is True
    assert (tmp_path / "soak_report.md").is_file()
    _ = t0


def test_fake_clock_12h_sustained_degradation_non_recovery(tmp_path: Path) -> None:
    clock = DiscreteFakeClock(start=0.0)

    async def _req(
        session: Any, url: str, payload: Dict[str, Any], **kwargs: Any
    ) -> OutputMetric:
        elapsed = clock.monotonic()
        await clock.sleep(0.05)
        # Steady for first 1 hour (windows 0..59), then degraded from t >= 3600s onward.
        if elapsed >= 3600.0:
            return _make_fake_metric(
                payload, ttft_ms=80.0, tpot_ms=15.0, completion_tokens=4
            )
        return _make_fake_metric(
            payload, ttft_ms=20.0, tpot_ms=5.0, completion_tokens=10
        )

    cfg = SoakConfig(
        payload_requests=[
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 10}
        ],
        qps=0.2,
        duration="12h",
        window="60s",
        steady_windows=3,
        consecutive_windows=2,
        recovery_timeout="300s",
        ttft_degradation_pct=50.0,
        tpot_degradation_pct=50.0,
        throughput_drop_pct=30.0,
        result_dir=tmp_path,
    )

    result = asyncio.run(
        clock.drive(
            run_soak(
                cfg,
                request_fn=_req,
                client_session=object(),
                _monotonic=clock.monotonic,
                _sleep=clock.sleep,
            )
        )
    )

    assert result.passed is False
    assert result.exit_code == 1
    assert any(v["type"] == "non_recovery" for v in result.summary["violations"])
    anomalies = result.summary["anomalies"]
    assert len(anomalies) == 1
    assert anomalies[0]["start_window"] == 60
    assert anomalies[0]["end_window"] == 719
    assert anomalies[0]["recovered"] is False
    assert anomalies[0]["within_recovery_timeout"] is False


def test_fake_clock_12h_burst_and_timely_recovery(tmp_path: Path) -> None:
    clock = DiscreteFakeClock(start=0.0)

    async def _req(
        session: Any, url: str, payload: Dict[str, Any], **kwargs: Any
    ) -> OutputMetric:
        elapsed = clock.monotonic()
        await clock.sleep(0.05)
        # Burst in windows 100, 101, 102 (t in [6000, 6180)) -> 180s <= 300s recovery_timeout
        if 6000.0 <= elapsed < 6180.0:
            if int(elapsed) % 2 == 0:
                return _make_fake_metric(
                    payload, success=False, error_message="HTTP 503", http_status=503
                )
            return _make_fake_metric(
                payload, ttft_ms=100.0, tpot_ms=12.0, completion_tokens=5
            )
        return _make_fake_metric(
            payload, ttft_ms=20.0, tpot_ms=5.0, completion_tokens=10
        )

    cfg = SoakConfig(
        payload_requests=[
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 10}
        ],
        qps=0.2,
        duration="12h",
        window="60s",
        steady_windows=3,
        consecutive_windows=2,
        recovery_timeout="300s",
        result_dir=tmp_path,
    )

    result = asyncio.run(
        clock.drive(
            run_soak(
                cfg,
                request_fn=_req,
                client_session=object(),
                _monotonic=clock.monotonic,
                _sleep=clock.sleep,
            )
        )
    )

    assert (
        result.status == "partial"
    )  # burst caused some failed requests, then recovered
    assert result.passed is True
    assert result.exit_code == 0
    assert result.summary["violations"] == []
    anomalies = result.summary["anomalies"]
    assert len(anomalies) == 1
    anom = anomalies[0]
    assert anom["start_window"] == 100
    assert anom["end_window"] == 102
    assert anom["peak_window"] in {100, 101, 102}
    assert anom["recovered"] is True
    assert anom["recovery_window"] == 103
    assert anom["recovery_time_s"] == pytest.approx(180.0, abs=1e-6)
    assert anom["within_recovery_timeout"] is True
    assert len(anom["correlated_request_ids"]) > 0


def test_fake_clock_12h_degradation_exceeds_recovery_timeout(tmp_path: Path) -> None:
    clock = DiscreteFakeClock(start=0.0)

    async def _req(
        session: Any, url: str, payload: Dict[str, Any], **kwargs: Any
    ) -> OutputMetric:
        elapsed = clock.monotonic()
        await clock.sleep(0.05)
        # Degraded for 7 windows [6000, 6420) = 420s > 300s recovery_timeout, then recovers
        if 6000.0 <= elapsed < 6420.0:
            return _make_fake_metric(
                payload, ttft_ms=90.0, tpot_ms=10.0, completion_tokens=10
            )
        return _make_fake_metric(
            payload, ttft_ms=20.0, tpot_ms=5.0, completion_tokens=10
        )

    cfg = SoakConfig(
        payload_requests=[
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 10}
        ],
        qps=0.2,
        duration="12h",
        window="60s",
        steady_windows=3,
        consecutive_windows=2,
        recovery_timeout="300s",
        result_dir=tmp_path,
    )

    result = asyncio.run(
        clock.drive(
            run_soak(
                cfg,
                request_fn=_req,
                client_session=object(),
                _monotonic=clock.monotonic,
                _sleep=clock.sleep,
            )
        )
    )

    assert result.passed is False
    assert result.exit_code == 1
    assert any(
        v["type"] == "recovery_timeout_exceeded" for v in result.summary["violations"]
    )
    anom = result.summary["anomalies"][0]
    assert anom["start_window"] == 100
    assert anom["end_window"] == 106
    assert anom["recovered"] is True
    assert anom["recovery_time_s"] == pytest.approx(420.0, abs=1e-6)
    assert anom["within_recovery_timeout"] is False


# ---------------------------------------------------------------------------
# 2. Telemetry, unknown evidence, restart detection, and leak distinction
# ---------------------------------------------------------------------------


def test_unknown_memory_and_restart_and_growth_vs_leak(tmp_path: Path) -> None:
    def _make_growth_req(clk: DiscreteFakeClock):
        async def _req(
            session: Any, url: str, payload: Dict[str, Any], **kwargs: Any
        ) -> OutputMetric:
            w = int(clk.monotonic() // 60.0)
            await clk.sleep(0.05)
            # Gradual slight latency growth (<= 25%, below 50% threshold)
            ttft = 20.0 + min(w, 8) * 1.0
            return _make_fake_metric(
                payload, ttft_ms=ttft, tpot_ms=5.0, completion_tokens=10
            )

        return _req

    clock = DiscreteFakeClock(start=0.0)

    def _tel_kv_only() -> str:
        w = int(clock.monotonic() // 60.0)
        kv = min(0.95, 0.30 + w * 0.05)
        return (
            f"sglang:token_usage {kv}\n"
            f"sglang:num_queue_reqs {w}\n"
            f"sglang:num_running_reqs 2\n"
        )

    cfg = SoakConfig(
        payload_requests=[
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 10}
        ],
        qps=0.5,
        duration="600s",
        window="60s",
        telemetry_interval="20s",
        steady_windows=2,
        result_dir=tmp_path / "no_mem",
    )
    res_no_mem = asyncio.run(
        clock.drive(
            run_soak(
                cfg,
                request_fn=_make_growth_req(clock),
                telemetry_fn=_tel_kv_only,
                client_session=object(),
                _monotonic=clock.monotonic,
                _sleep=clock.sleep,
            )
        )
    )

    assert res_no_mem.passed is True
    assert res_no_mem.exit_code == 0
    assert res_no_mem.summary["process_restart"]["status"] == UNKNOWN
    assert res_no_mem.summary["process_restart"]["restart_detected"] == UNKNOWN
    assert res_no_mem.summary["process_restart"]["restart_count"] == UNKNOWN
    assert res_no_mem.windows[0]["telemetry"]["gpu_memory_used_mb"] == UNKNOWN
    assert res_no_mem.windows[0]["telemetry"]["process_start_time_seconds"] == UNKNOWN
    # Observed sustained growth in KV cache / waiting queue / TTFT, but unproven resource leak!
    leak = res_no_mem.summary["leak_assessment"]
    assert leak["observed_sustained_growth"] is True
    assert "kv_cache_pct" in leak["growing_signals"]
    assert leak["proven_resource_leak"] is False
    assert leak["evidence_status"] == "observed_growth_unproven_leak"

    # Now test process restart detection + proven memory leak check
    clock2 = DiscreteFakeClock(start=0.0)

    def _tel_with_restart() -> str:
        elapsed = clock2.monotonic()
        # Simulate process restart at t >= 300s (start time jumps from 1000 to 1300)
        start_ts = 1000.0 if elapsed < 300.0 else 1300.0
        uptime = elapsed + 10.0 if elapsed < 300.0 else (elapsed - 300.0)
        return (
            "sglang:token_usage 0.45\n"
            "sglang:num_queue_reqs 1\n"
            f"process_start_time_seconds {start_ts}\n"
            f"process_uptime_seconds {uptime}\n"
            "gpu_memory_used_bytes 4294967296\n"
        )

    cfg_restart = SoakConfig(
        payload_requests=[
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 10}
        ],
        qps=0.5,
        duration="480s",
        window="60s",
        telemetry_interval="20s",
        steady_windows=2,
        result_dir=tmp_path / "restart",
    )
    res_restart = asyncio.run(
        clock2.drive(
            run_soak(
                cfg_restart,
                request_fn=_make_growth_req(clock2),
                telemetry_fn=_tel_with_restart,
                client_session=object(),
                _monotonic=clock2.monotonic,
                _sleep=clock2.sleep,
            )
        )
    )
    assert res_restart.passed is False
    assert res_restart.exit_code == 1
    assert res_restart.summary["process_restart"]["status"] == "detected"
    assert res_restart.summary["process_restart"]["restart_detected"] is True
    assert res_restart.summary["process_restart"]["restart_count"] >= 1
    assert any(
        v["type"] == "process_restart" for v in res_restart.summary["violations"]
    )

    # Direct monotonic memory growth without restart -> proven_resource_leak=True
    clock3 = DiscreteFakeClock(start=0.0)

    def _tel_proven_leak() -> str:
        w = int(clock3.monotonic() // 60.0)
        gpu_bytes = int((4000.0 + w * 250.0) * 1024 * 1024)
        return (
            "sglang:token_usage 0.40\n"
            "sglang:num_queue_reqs 0\n"
            "process_start_time_seconds 1000.0\n"
            f"gpu_memory_used_bytes {gpu_bytes}\n"
        )

    res_leak = asyncio.run(
        clock3.drive(
            run_soak(
                cfg_restart,
                request_fn=_make_growth_req(clock3),
                telemetry_fn=_tel_proven_leak,
                client_session=object(),
                _monotonic=clock3.monotonic,
                _sleep=clock3.sleep,
            )
        )
    )
    assert res_leak.summary["process_restart"]["status"] == "not_detected"
    assert res_leak.summary["leak_assessment"]["observed_sustained_growth"] is True
    assert res_leak.summary["leak_assessment"]["proven_resource_leak"] is True
    assert res_leak.summary["leak_assessment"]["evidence_status"] == "proven_leak"


# ---------------------------------------------------------------------------
# 3. Telemetry gaps & missing required windows/metrics -> status="incomplete", exit 2
# ---------------------------------------------------------------------------


def test_incomplete_on_telemetry_gap_and_missing_windows(tmp_path: Path) -> None:
    def _make_steady_req(clk: DiscreteFakeClock):
        async def _req(
            session: Any, url: str, payload: Dict[str, Any], **kwargs: Any
        ) -> OutputMetric:
            await clk.sleep(0.05)
            return _make_fake_metric(
                payload, ttft_ms=20.0, tpot_ms=5.0, completion_tokens=10
            )

        return _req

    clock = DiscreteFakeClock(start=0.0)

    # 3a: Telemetry gap (drops out after window 1 -> coverage 2/6 = 0.3333 < 0.8)
    def _tel_with_gap() -> str | None:
        if clock.monotonic() >= 120.0:
            return None
        return "sglang:token_usage 0.4\nsglang:num_queue_reqs 1\n"

    res_gap = asyncio.run(
        clock.drive(
            run_soak(
                SoakConfig(
                    payload_requests=[
                        {
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 10,
                        }
                    ],
                    qps=0.5,
                    duration="360s",
                    window="60s",
                    telemetry_interval="20s",
                    steady_windows=2,
                    min_telemetry_coverage=0.8,
                ),
                request_fn=_make_steady_req(clock),
                telemetry_fn=_tel_with_gap,
                client_session=object(),
                _monotonic=clock.monotonic,
                _sleep=clock.sleep,
            )
        )
    )
    assert res_gap.status == "incomplete"
    assert res_gap.passed is None
    assert res_gap.exit_code == 2
    assert any(
        "telemetry_coverage" in r
        for r in res_gap.summary["verdict"]["incomplete_reasons"]
    )

    # 3b: Missing steady windows (only 2 windows when steady_windows=3)
    clock2 = DiscreteFakeClock(start=0.0)
    res_short = asyncio.run(
        clock2.drive(
            run_soak(
                SoakConfig(
                    payload_requests=[
                        {
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 10,
                        }
                    ],
                    qps=0.5,
                    duration="120s",
                    window="60s",
                    steady_windows=3,
                ),
                request_fn=_make_steady_req(clock2),
                client_session=object(),
                _monotonic=clock2.monotonic,
                _sleep=clock2.sleep,
            )
        )
    )
    assert res_short.status == "incomplete"
    assert res_short.passed is None
    assert res_short.exit_code == 2
    assert any(
        "insufficient_steady_windows" in r
        for r in res_short.summary["verdict"]["incomplete_reasons"]
    )

    # 3c: Missing required metric (tpot_ms unavailable for 1-token completions while rule is active)
    clock3 = DiscreteFakeClock(start=0.0)

    async def _req_no_tpot(
        session: Any, url: str, payload: Dict[str, Any], **kwargs: Any
    ) -> OutputMetric:
        await clock3.sleep(0.05)
        return _make_fake_metric(
            payload, ttft_ms=20.0, tpot_ms=0.0, completion_tokens=1
        )

    res_no_tpot = asyncio.run(
        clock3.drive(
            run_soak(
                SoakConfig(
                    payload_requests=[
                        {
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 1,
                        }
                    ],
                    qps=0.5,
                    duration="240s",
                    window="60s",
                    steady_windows=2,
                    tpot_degradation_pct=50.0,
                ),
                request_fn=_req_no_tpot,
                client_session=object(),
                _monotonic=clock3.monotonic,
                _sleep=clock3.sleep,
            )
        )
    )
    assert res_no_tpot.status == "incomplete"
    assert res_no_tpot.passed is None
    assert res_no_tpot.exit_code == 2
    assert (
        "missing_steady_metric:tpot_ms"
        in res_no_tpot.summary["verdict"]["incomplete_reasons"]
    )


# ---------------------------------------------------------------------------
# 4. Exact boundary equality rule triggers (>=)
# ---------------------------------------------------------------------------


def _synthetic_window(
    idx: int,
    *,
    ttft_p95: float = 100.0,
    tpot_p95: float = 10.0,
    tps: float = 100.0,
    err_pct: float = 0.0,
    window_s: float = 60.0,
) -> Dict[str, Any]:
    return {
        "window_index": idx,
        "win_start_s": idx * window_s,
        "win_end_s": (idx + 1) * window_s,
        "completed_count": 100,
        "success_count": int(round(100 - err_pct)),
        "failed_count": int(round(err_pct)),
        "error_rate_pct": err_pct,
        "output_throughput_tps": tps,
        "timeout_count": 0,
        "stall_count": 0,
        "metrics": {
            "ttft_ms": {
                "mean": ttft_p95,
                "p50": ttft_p95,
                "p95": ttft_p95,
                "p99": ttft_p95,
            },
            "tpot_ms": {
                "mean": tpot_p95,
                "p50": tpot_p95,
                "p95": tpot_p95,
                "p99": tpot_p95,
            },
        },
        "telemetry": {"coverage_present": False},
        "correlated_request_ids": [f"req-w{idx}"],
    }


def test_exact_boundary_equality_rules() -> None:
    # Steady baseline: ttft=100, tpot=10, tps=100, err=0%
    steady = [_synthetic_window(0), _synthetic_window(1)]

    # Below boundary (<) -> must NOT breach
    below = [
        _synthetic_window(2, ttft_p95=149.99, tpot_p95=14.99, tps=70.01, err_pct=4.99),
        _synthetic_window(3, ttft_p95=149.99, tpot_p95=14.99, tps=70.01, err_pct=4.99),
    ]
    v_below = evaluate_soak_windows(
        steady + below,
        steady_windows=2,
        ttft_degradation_pct=50.0,
        tpot_degradation_pct=50.0,
        throughput_drop_pct=30.0,
        max_error_rate_pct=5.0,
        consecutive_windows=2,
        recovery_timeout_s=120.0,
        total_arrived=400,
        total_success=390,
        total_failed=10,
    )
    assert v_below["passed"] is True
    assert v_below["exit_code"] == 0
    assert v_below["anomalies"] == []

    # Exact equality (== threshold) across 2 consecutive windows, then recovers at exact recovery_timeout=120s
    exact_equal = [
        _synthetic_window(2, ttft_p95=150.0, tpot_p95=15.0, tps=70.0, err_pct=5.0),
        _synthetic_window(3, ttft_p95=150.0, tpot_p95=15.0, tps=70.0, err_pct=5.0),
        _synthetic_window(4),
    ]
    v_exact = evaluate_soak_windows(
        steady + exact_equal,
        steady_windows=2,
        ttft_degradation_pct=50.0,
        tpot_degradation_pct=50.0,
        throughput_drop_pct=30.0,
        max_error_rate_pct=5.0,
        consecutive_windows=2,
        recovery_timeout_s=120.0,
        total_arrived=500,
        total_success=490,
        total_failed=10,
    )
    assert v_exact["passed"] is True
    assert v_exact["exit_code"] == 0
    assert len(v_exact["anomalies"]) == 1
    anom = v_exact["anomalies"][0]
    assert set(anom["reasons"]) == {
        "ttft_degradation",
        "tpot_degradation",
        "throughput_drop",
        "error_rate",
    }
    assert anom["start_window"] == 2
    assert anom["end_window"] == 3
    assert anom["recovery_time_s"] == 120.0
    assert anom["within_recovery_timeout"] is True

    # Single-window breach (< consecutive_windows=2) -> transient, no anomaly
    single = [
        _synthetic_window(2, ttft_p95=150.0),
        _synthetic_window(3),
    ]
    v_single = evaluate_soak_windows(
        steady + single,
        steady_windows=2,
        consecutive_windows=2,
        total_arrived=400,
        total_success=400,
        total_failed=0,
    )
    assert v_single["passed"] is True
    assert v_single["anomalies"] == []
    assert len(v_single["transient_breaches"]) == 1


# ---------------------------------------------------------------------------
# 5. Hung/stuck request timeout enforcement
# ---------------------------------------------------------------------------


def test_stuck_request_enforces_request_timeout_and_exits_cleanly(
    tmp_path: Path,
) -> None:
    clock = DiscreteFakeClock(start=0.0)
    call_idx = 0

    async def _req(
        session: Any, url: str, payload: Dict[str, Any], **kwargs: Any
    ) -> OutputMetric:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 8:
            # Hung request: sleeps far beyond request_timeout=2s
            await clock.sleep(99999.0)
            return _make_fake_metric(payload)
        await clock.sleep(0.05)
        return _make_fake_metric(
            payload, ttft_ms=20.0, tpot_ms=5.0, completion_tokens=10
        )

    cfg = SoakConfig(
        payload_requests=[
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 10}
        ],
        qps=1.0,
        duration="20s",
        window="4s",
        request_timeout="2s",
        drain_timeout="5s",
        steady_windows=1,
        max_error_rate_pct=10.0,
        consecutive_windows=2,
        result_dir=tmp_path,
    )

    result = asyncio.run(
        clock.drive(
            run_soak(
                cfg,
                request_fn=_req,
                client_session=object(),
                _monotonic=clock.monotonic,
                _sleep=clock.sleep,
            )
        )
    )

    assert result.summary["reconciliation"]["timeout_count"] == 1
    assert result.summary["reconciliation"]["completed_failed"] == 1
    assert result.summary["reconciliation"]["reconciled"] is True
    events = load_request_events(tmp_path / "details" / "request_events.jsonl")
    timeout_events = [ev for ev in events if ev.get("error_category") == "timeout"]
    assert len(timeout_events) == 1


# ---------------------------------------------------------------------------
# 6. A05 replay-mode integration & mutual exclusivity
# ---------------------------------------------------------------------------


def test_replay_mode_integration_and_mutual_exclusivity(tmp_path: Path) -> None:
    trace_path = tmp_path / "trace.jsonl"
    trace_lines = [
        json.dumps(
            {
                "ts_ms": 1000,
                "session_id": "s1",
                "payload": {
                    "messages": [{"role": "user", "content": "A"}],
                    "max_tokens": 4,
                },
            }
        ),
        json.dumps(
            {
                "ts_ms": 1200,
                "session_id": "s2",
                "payload": {
                    "messages": [{"role": "user", "content": "B"}],
                    "max_tokens": 4,
                    "stream": False,
                },
            }
        ),
        json.dumps(
            {
                "ts_ms": 1600,
                "session_id": "s1",
                "payload": {
                    "messages": [
                        {"role": "user", "content": "A"},
                        {"role": "assistant", "content": "ok"},
                        {"role": "user", "content": "C"},
                    ],
                    "max_tokens": 4,
                },
            }
        ),
    ]
    trace_path.write_text("\n".join(trace_lines) + "\n", encoding="utf-8")

    # Mutual exclusivity checks via CLI
    rc1 = soak_cli.main(["--replay-trace", str(trace_path), "--qps", "5"])
    assert rc1 == 2

    rc2 = soak_cli.main(
        ["--replay-trace", str(trace_path), "--payload-path", str(trace_path)]
    )
    assert rc2 == 2

    rc3 = soak_cli.main(
        ["--payload-path", str(trace_path), "--qps", "5", "--speed", "2"]
    )
    assert rc3 == 2

    with pytest.raises(SoakConfigError):
        asyncio.run(run_soak(SoakConfig(replay_trace=trace_path, qps=2.0)))

    # Valid A05 replay soak with --loop-trace and fake clock
    clock = DiscreteFakeClock(start=0.0)
    seen_streams: List[bool] = []

    async def _req(
        session: Any, url: str, payload: Dict[str, Any], **kwargs: Any
    ) -> OutputMetric:
        seen_streams.append(bool(payload.get("stream", True) is not False))
        await clock.sleep(0.02)
        return _make_fake_metric(
            payload, ttft_ms=15.0, tpot_ms=4.0, completion_tokens=4
        )

    cfg = SoakConfig(
        replay_trace=trace_path,
        speed=2.0,
        loop_trace=True,
        duration="2s",
        window="0.5s",
        steady_windows=2,
        consecutive_windows=2,
        preserve_stream_mode=True,
        result_dir=tmp_path / "replay_soak",
    )
    res = asyncio.run(
        clock.drive(
            run_soak(
                cfg,
                request_fn=_req,
                client_session=object(),
                _monotonic=clock.monotonic,
                _sleep=clock.sleep,
            )
        )
    )
    assert res.passed is True
    assert res.exit_code == 0
    assert res.summary["workload"]["mode"] == "replay"
    assert res.summary["workload"]["speed"] == 2.0
    assert False in seen_streams  # preserved stream: false from trace row 2
    assert True in seen_streams


# ---------------------------------------------------------------------------
# 7. Lazy import check (--help without aiohttp/numpy/requests/torch)
# ---------------------------------------------------------------------------


def test_soak_cli_help_is_lazy_without_heavy_imports() -> None:
    script = """
import sys
BLOCKED = {
    'torch', 'transformers', 'datasets', 'safetensors',
    'huggingface_hub', 'aiohttp', 'numpy', 'omegaconf', 'requests',
}
class BlockHeavy:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in BLOCKED:
            raise AssertionError('unexpected heavy import: ' + fullname)
sys.meta_path.insert(0, BlockHeavy())
from ai_infra_bench.soak.cli import main
rc = main(['--help'])
assert rc == 0
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 8. Live local mock-server run, mid-run cancellation, and bounded memory check
# ---------------------------------------------------------------------------


def _start_soak_mock_server() -> tuple[ThreadingHTTPServer, Thread, dict[str, Any]]:
    state: dict[str, Any] = {
        "delay_s": 0.01,
        "hang_next": False,
        "hang_event": ThreadEvent(),
        "post_count": 0,
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/metrics":
                body = (
                    "sglang:token_usage 0.42\n"
                    "sglang:num_queue_reqs 1\n"
                    "sglang:num_running_reqs 2\n"
                    "process_start_time_seconds 1700000000\n"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            state["post_count"] += 1
            if state["hang_next"]:
                state["hang_event"].wait(timeout=5.0)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            time.sleep(float(state["delay_s"]))
            for idx in range(4):
                is_last = idx == 3
                chunk: Dict[str, Any] = {
                    "choices": [
                        {
                            "delta": {"content": f"t{idx} "},
                            "finish_reason": "stop" if is_last else None,
                        }
                    ]
                }
                if is_last:
                    chunk["usage"] = {"prompt_tokens": 12, "completion_tokens": 4}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.002)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def log_message(self, *_args: Any) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, state


def test_live_mock_server_and_midrun_cancellation(tmp_path: Path) -> None:
    payload_file = tmp_path / "payloads.jsonl"
    payload_file.write_text(
        json.dumps(
            {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 4}
        )
        + "\n",
        encoding="utf-8",
    )

    server, thread, state = _start_soak_mock_server()
    try:
        base_url = f"http://127.0.0.1:{server.server_port}"
        metrics_url = f"{base_url}/metrics"

        # 8a: Normal short live CLI run with real asyncio timing and /metrics polling
        run1_dir = tmp_path / "live_ok"
        rc = soak_cli.main(
            [
                "--duration",
                "1.6s",
                "--qps",
                "6",
                "--payload-path",
                str(payload_file),
                "--window",
                "0.4s",
                "--telemetry-interval",
                "0.2s",
                "--metrics-url",
                metrics_url,
                "--steady-windows",
                "2",
                "--consecutive-windows",
                "2",
                "--base-url",
                base_url,
                "--model",
                "demo-model",
                "--result-dir",
                str(run1_dir),
                "--format",
                "json",
            ]
        )
        assert rc == 0
        summary1 = json.loads(
            (run1_dir / "soak_summary.json").read_text(encoding="utf-8")
        )
        assert summary1["status"] == "ok"
        assert summary1["passed"] is True
        assert summary1["reconciliation"]["reconciled"] is True
        assert summary1["reconciliation"]["arrived_requests"] >= 6
        assert summary1["telemetry_coverage"]["overall_coverage"] >= 0.8
        assert (run1_dir / "windows.jsonl").is_file()
        assert (run1_dir / "soak_report.md").is_file()
        assert (run1_dir / "details" / "request_events.jsonl").is_file()

        # 8b: Mid-run cancellation with an inflight hung request exceeding drain_timeout
        run2_dir = tmp_path / "live_cancel"
        cancel_ev = asyncio.Event()

        async def _run_and_cancel() -> Any:
            cfg = SoakConfig(
                payload_path=payload_file,
                qps=6.0,
                duration="10s",
                window="0.4s",
                request_timeout="10s",
                drain_timeout="0.15s",
                steady_windows=2,
                base_url=base_url,
                model="demo-model",
                result_dir=run2_dir,
            )
            task = asyncio.create_task(run_soak(cfg, cancel_event=cancel_ev))
            await asyncio.sleep(0.55)
            state["hang_next"] = True
            await asyncio.sleep(0.25)
            cancel_ev.set()
            return await task

        res2 = asyncio.run(_run_and_cancel())
        assert res2.status == "incomplete"
        assert res2.passed is None
        assert res2.exit_code == 2
        assert res2.summary["interrupt_reason"] == "cancel_event"
        rec2 = res2.summary["reconciliation"]
        assert rec2["reconciled"] is True
        assert (
            rec2["arrived_requests"]
            == rec2["completed_success"]
            + rec2["completed_failed"]
            + rec2["incomplete_requests"]
        )
        assert rec2["incomplete_requests"] >= 1

        win_rows = [
            json.loads(line)
            for line in (run2_dir / "windows.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        assert len(win_rows) >= 2
        assert win_rows[-1]["is_partial"] is True
        assert win_rows[-1]["interrupt_reason"] == "cancel_event"
        assert win_rows[-1]["incomplete_count"] == rec2["incomplete_requests"]
        saved2 = json.loads(
            (run2_dir / "soak_summary.json").read_text(encoding="utf-8")
        )
        assert saved2["reconciliation"]["reconciled"] is True
    finally:
        state["hang_event"].set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_bounded_retention_and_memory_over_prolonged_loop(tmp_path: Path) -> None:
    clock = DiscreteFakeClock(start=0.0)

    async def _req(
        session: Any, url: str, payload: Dict[str, Any], **kwargs: Any
    ) -> OutputMetric:
        await clock.sleep(0.01)
        return _make_fake_metric(
            payload, ttft_ms=10.0, tpot_ms=2.0, completion_tokens=5
        )

    cfg = SoakConfig(
        payload_requests=[
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5}
        ],
        qps=10.0,
        duration="400s",  # 4,000 requests across 100 windows
        window="4s",
        steady_windows=3,
        max_retained_events=120,
        result_dir=tmp_path,
    )

    tracemalloc.start()
    try:
        before_cur, _ = tracemalloc.get_traced_memory()
        result = asyncio.run(
            clock.drive(
                run_soak(
                    cfg,
                    request_fn=_req,
                    client_session=object(),
                    _monotonic=clock.monotonic,
                    _sleep=clock.sleep,
                )
            )
        )
        after_cur, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    ev_stats = result.summary["request_event_stats"]
    assert ev_stats["total_recorded"] == 4000
    assert ev_stats["in_memory_count"] == 120
    assert ev_stats["in_memory_dropped"] == 3880
    assert ev_stats["persisted_count"] == 4000
    assert all(len(w["correlated_request_ids"]) <= 120 for w in result.windows)
    # Retained heap delta after 4,000 requests stays tightly bounded (< 8 MiB)
    assert (after_cur - before_cur) < 8 * 1024 * 1024
    assert peak_bytes < 64 * 1024 * 1024


def test_parse_duration_and_prometheus_helpers() -> None:
    assert parse_duration_seconds("12h") == 43200.0
    assert parse_duration_seconds("2d") == 172800.0
    assert parse_duration_seconds("500ms") == 0.5
    parsed = parse_soak_prometheus_text(
        "sglang:token_usage 0.55\nsglang:num_queue_reqs 3\nprocess_start_time_seconds 1700000100\n"
    )
    assert parsed["kv_cache_pct"] == 55.0
    assert parsed["waiting_reqs"] == 3
    assert parsed["gpu_memory_used_mb"] is None
    assert parsed["process_start_time_seconds"] == 1700000100.0
