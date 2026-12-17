"""Tests for A08 (Request-Level Performance Drilldown Core Module)."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import aiohttp
import pytest

from ai_infra_bench.performance.core import request_func
from ai_infra_bench.performance.request_events import (
    RequestEventCollector,
    align_telemetry_window,
    build_request_event_from_metric,
    get_request_event_detail,
    load_request_events,
    query_request_events,
)
from ai_infra_bench.performance.stats import compute_round_statistics
from ai_infra_bench.performance.struct import OutputMetric, _OutputStats
from ai_infra_bench.utils.table import percentiles_value


class _DrilldownMockServer:
    """Minimal local HTTP server supporting streaming, non-streaming, 503, and SSE abort."""

    def __init__(self) -> None:
        self.mode = "stream_ok"
        self.secret_in_err = "sk-leak-check-998877"
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self.port = self._server.server_port
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_DrilldownMockServer":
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

                if outer.mode == "http_503":
                    err = json.dumps(
                        {
                            "error": {
                                "message": f"Upstream failed authorization=Bearer {outer.secret_in_err}"
                            }
                        }
                    ).encode("utf-8")
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                if outer.mode == "stream_abort":
                    chunks = [
                        {
                            "choices": [
                                {"delta": {"content": "part"}, "finish_reason": None}
                            ]
                        },
                        {
                            "choices": [
                                {"delta": {"content": ""}, "finish_reason": "abort"}
                            ]
                        },
                    ]
                    sse = (
                        "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(sse)))
                    self.end_headers()
                    self.wfile.write(sse)
                    return

                if outer.mode == "slow_timeout":
                    time.sleep(0.4)
                    self.send_response(200)
                    self.end_headers()
                    return

                if body.get("stream") is False:
                    resp = {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {
                                    "role": "assistant",
                                    "content": "non-stream ok",
                                },
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 20,
                            "completion_tokens": 6,
                            "prompt_tokens_details": {"cached_tokens": 10},
                        },
                    }
                    payload = json.dumps(resp).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                chunks = [
                    {
                        "choices": [
                            {"delta": {"content": "hello"}, "finish_reason": None}
                        ]
                    },
                    {
                        "choices": [
                            {"delta": {"content": " world"}, "finish_reason": "stop"}
                        ],
                        "usage": {
                            "prompt_tokens": 16,
                            "completion_tokens": 4,
                            "prompt_tokens_details": {"cached_tokens": 0},
                        },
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

            def log_message(self, *_args) -> None:
                return None

        return Handler


def _make_metric(
    *,
    ttft_ms: float = 15.0,
    itl_ms: list[float] | None = None,
    latency_ms: float = 50.0,
    prompt_tokens: int = 128,
    completion_tokens: int = 16,
    cached_tokens: int = 0,
    cache_known: bool = True,
    success: bool = True,
    is_streaming: bool = True,
    http_status: int | None = 200,
    error_message: str | None = None,
    finish_reason: str | None = "stop",
    t_sent_mono: float = 100.0,
    ts_sent_unix: float = 1700000000.0,
) -> OutputMetric:
    m = OutputMetric(
        ttft_ms=ttft_ms,
        latency_ms=latency_ms,
        itl_ms=list(itl_ms if itl_ms is not None else [5.0, 5.0, 5.0]),
        success=success,
        error_message=error_message,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
    )
    m._is_streaming = is_streaming
    m._cache_tokens_known = cache_known
    m._http_status = http_status
    m._t_sent_mono = t_sent_mono
    m._t_first_chunk_mono = t_sent_mono + (ttft_ms / 1000.0) if ttft_ms > 0 else None
    m._t_end_mono = t_sent_mono + (latency_ms / 1000.0)
    m._ts_sent_unix = ts_sent_unix
    m._ts_end_unix = ts_sent_unix + (latency_ms / 1000.0)
    return m


# ---------------------------------------------------------------------------
# 1. Fixed synthetic timelines distinguishing queue wait, slow TTFT, mid-stream stall
# ---------------------------------------------------------------------------


def test_distinguishes_queue_wait_slow_ttft_and_mid_stream_stall(tmp_path):
    jsonl_path = tmp_path / "events.jsonl"
    collector = RequestEventCollector(
        jsonl_path,
        run_id="run-phases",
        capture_chunks=True,
        run_t0_mono=100.0,
    )

    # Request A: Client-side queue wait dominated (420 ms wait, fast 15 ms TTFT, tiny chunk gaps)
    req_queue = _make_metric(
        ttft_ms=15.0,
        itl_ms=[4.0, 5.0, 4.0],
        latency_ms=28.0,
        t_sent_mono=100.420,
    )
    ev_queue = collector.record(
        req_queue,
        request_id="req-queue-wait",
        planned_at_mono=100.000,
        role="background",
        load_point="qps=20",
    )

    # Request B: Slow TTFT / server prefill dominated (2 ms queue wait, 600 ms TTFT, small chunk gaps)
    req_ttft = _make_metric(
        ttft_ms=600.0,
        itl_ms=[5.0, 6.0, 4.0],
        latency_ms=615.0,
        t_sent_mono=101.002,
    )
    ev_ttft = collector.record(
        req_ttft,
        request_id="req-slow-ttft",
        planned_at_mono=101.000,
        role="probe",
        case_id="case-ttft",
        load_point="qps=20",
    )

    # Request C: Mid-stream stall dominated (2 ms queue wait, fast 12 ms TTFT, 550 ms mid-stream stall)
    req_stall = _make_metric(
        ttft_ms=12.0,
        itl_ms=[4.0, 550.0, 5.0],
        latency_ms=571.0,
        t_sent_mono=102.002,
    )
    ev_stall = collector.record(
        req_stall,
        request_id="req-stream-stall",
        planned_at_mono=102.000,
        role="background",
        load_point="qps=20",
    )
    collector.close()

    assert ev_queue["queue_wait_ms"] == pytest.approx(420.0)
    assert ev_queue["ttft_ms"] == pytest.approx(15.0)
    assert ev_queue["max_chunk_gap_ms"] == pytest.approx(5.0)
    assert ev_queue["total_client_ms"] == pytest.approx(448.0)

    assert ev_ttft["queue_wait_ms"] == pytest.approx(2.0)
    assert ev_ttft["ttft_ms"] == pytest.approx(600.0)
    assert ev_ttft["max_chunk_gap_ms"] == pytest.approx(6.0)

    assert ev_stall["queue_wait_ms"] == pytest.approx(2.0)
    assert ev_stall["ttft_ms"] == pytest.approx(12.0)
    assert ev_stall["max_chunk_gap_ms"] == pytest.approx(550.0)

    by_queue = query_request_events(jsonl_path, sort_by="queue_wait_ms", order="desc")
    assert [it["request_id"] for it in by_queue["items"]] == [
        "req-queue-wait",
        "req-slow-ttft",
        "req-stream-stall",
    ]

    by_ttft = query_request_events(jsonl_path, sort_by="ttft_ms", order="desc")
    assert [it["request_id"] for it in by_ttft["items"]] == [
        "req-slow-ttft",
        "req-queue-wait",
        "req-stream-stall",
    ]

    by_gap = query_request_events(jsonl_path, sort_by="max_chunk_gap_ms", order="desc")
    assert [it["request_id"] for it in by_gap["items"]] == [
        "req-stream-stall",
        "req-slow-ttft",
        "req-queue-wait",
    ]

    detail = get_request_event_detail(jsonl_path, "req-stream-stall")
    assert detail is not None
    assert detail["phases"]["decode_ms"] == pytest.approx(559.0)
    assert detail["chunk_timeline"]["captured"] is True
    assert detail["chunk_timeline"]["gaps_ms"] == [4.0, 550.0, 5.0]
    assert "multiple tokens" in detail["chunk_timeline"]["note"].lower()


# ---------------------------------------------------------------------------
# 2. Cross-page top-100 deterministic sort with tied latencies across 250 events
# ---------------------------------------------------------------------------


def test_cross_page_top_100_stable_tie_breaking_and_filters(tmp_path):
    jsonl_path = tmp_path / "many.jsonl"
    with RequestEventCollector(jsonl_path, run_id="run-250", max_in_memory=100) as col:
        for i in range(250):
            # Create intentional ties across groups of 5 events.
            e2e = float(1000 - (i // 5) * 10)
            role = "warmup" if i < 10 else ("probe" if i % 25 == 0 else "background")
            cache_known = i % 3 != 0
            cached = 64 if (cache_known and i % 2 == 0) else 0
            m = _make_metric(
                ttft_ms=20.0 + (i % 7),
                itl_ms=[3.0, 4.0],
                latency_ms=e2e,
                prompt_tokens=100 + i,
                cached_tokens=cached,
                cache_known=cache_known,
                success=(i % 20 != 19),
                t_sent_mono=100.0 + i * 0.01,
            )
            col.record(
                m,
                request_id=f"req-{250 - i:04d}",
                role=role,
                load_point="c=16" if i < 150 else "c=32",
                planned_at_mono=100.0 + i * 0.01,
            )

    # Full top-100 in one shot
    full_top100 = query_request_events(
        jsonl_path, sort_by="e2e_ms", order="desc", offset=0, limit=100
    )
    assert full_top100["total_events"] == 250
    assert full_top100["total_matched"] == 250
    assert len(full_top100["items"]) == 100
    assert full_top100["has_more"] is True

    # Paginated across 5 pages of 20
    paged_ids: list[str] = []
    for page in range(5):
        res = query_request_events(
            jsonl_path,
            sort_by="e2e_ms",
            order="desc",
            offset=page * 20,
            limit=20,
        )
        assert len(res["items"]) == 20
        paged_ids.extend(item["request_id"] for item in res["items"])

    assert len(paged_ids) == 100
    assert len(set(paged_ids)) == 100
    assert paged_ids == [item["request_id"] for item in full_top100["items"]]

    # Verify tie-breaking order: within identical e2e_ms, sorted by (request_id, seq)
    first_five = full_top100["items"][:5]
    assert len({item["e2e_ms"] for item in first_five}) == 1
    assert [item["request_id"] for item in first_five] == sorted(
        item["request_id"] for item in first_five
    )

    # Verify filtering across roles, token ranges, load_point, request_id, sent_offset_ms
    filtered = query_request_events(
        jsonl_path,
        sort_by="sent_offset_ms",
        order="asc",
        min_input_tokens=200,
        max_input_tokens=260,
        role="background",
        load_point="c=16",
        success=True,
    )
    assert filtered["total_matched"] > 0
    for item in filtered["items"]:
        assert 200 <= item["prompt_tokens"] <= 260
        assert item["role"] == "background"
        assert item["load_point"] == "c=16"
        assert item["success"] is True

    single = query_request_events(jsonl_path, request_id="req-0123")
    assert single["total_matched"] == 1
    assert single["items"][0]["request_id"] == "req-0123"


# ---------------------------------------------------------------------------
# 3. Cache group separation (hit, miss, unknown) & exact counts/percentiles
# ---------------------------------------------------------------------------


def test_cache_status_separation_never_collapses_unknown_into_miss():
    events_in = [
        # 3 hits
        _make_metric(latency_ms=10.0, ttft_ms=5.0, cached_tokens=50, cache_known=True),
        _make_metric(latency_ms=20.0, ttft_ms=8.0, cached_tokens=80, cache_known=False),
        _make_metric(
            latency_ms=30.0, ttft_ms=12.0, cached_tokens=100, cache_known=True
        ),
        # 2 misses (explicitly reported 0 cached tokens)
        _make_metric(latency_ms=100.0, ttft_ms=60.0, cached_tokens=0, cache_known=True),
        _make_metric(
            latency_ms=200.0, ttft_ms=120.0, cached_tokens=0, cache_known=True
        ),
        # 2 unknown (backend did not report cache fields)
        _make_metric(latency_ms=50.0, ttft_ms=25.0, cached_tokens=0, cache_known=False),
        _make_metric(
            latency_ms=90.0,
            ttft_ms=0.0,
            cached_tokens=0,
            cache_known=False,
            success=False,
            http_status=503,
            error_message="HTTP 503",
        ),
    ]
    collector = RequestEventCollector(run_id="run-cache")
    for idx, m in enumerate(events_in):
        collector.record(m, request_id=f"c-{idx}")

    res = query_request_events(collector, sort_by="e2e_ms", order="desc", limit=50)
    cache_groups = res["groups"]["cache_status"]

    assert cache_groups["hit"]["count"] == 3
    assert cache_groups["miss"]["count"] == 2
    assert cache_groups["unknown"]["count"] == 2

    hit_p50, hit_p95 = percentiles_value([10.0, 20.0, 30.0], (50, 95))
    assert cache_groups["hit"]["e2e_ms_p50"] == pytest.approx(hit_p50)
    assert cache_groups["hit"]["e2e_ms_p95"] == pytest.approx(hit_p95)

    miss_p50, miss_p95 = percentiles_value([100.0, 200.0], (50, 95))
    assert cache_groups["miss"]["e2e_ms_p50"] == pytest.approx(miss_p50)
    assert cache_groups["miss"]["e2e_ms_p95"] == pytest.approx(miss_p95)

    unk_p50, unk_p95 = percentiles_value([50.0, 90.0], (50, 95))
    assert cache_groups["unknown"]["e2e_ms_p50"] == pytest.approx(unk_p50)
    assert cache_groups["unknown"]["e2e_ms_p95"] == pytest.approx(unk_p95)

    assert res["groups"]["success"]["true"]["count"] == 6
    assert res["groups"]["success"]["false"]["count"] == 1

    # Query filter by cache_status=unknown returns only the 2 unknown events
    unk_only = query_request_events(collector, cache_status="unknown")
    assert unk_only["total_matched"] == 2
    assert all(item["cache_status"] == "unknown" for item in unk_only["items"])


# ---------------------------------------------------------------------------
# 4. Collector ON vs OFF parity, non-mutation, overhead & JSONL size
# ---------------------------------------------------------------------------


def test_collector_on_vs_off_preserves_output_metric_and_stats_parity(tmp_path):
    async def _run_batch(with_collector: bool):
        collector = (
            RequestEventCollector(
                tmp_path / "bench_events.jsonl",
                run_id="run-parity",
                capture_chunks=False,
            )
            if with_collector
            else None
        )
        cb = (
            collector.make_core_callback(load_point="c=4", round_num=1)
            if collector
            else None
        )

        with _DrilldownMockServer() as srv:
            async with aiohttp.ClientSession() as session:
                payloads = [
                    {
                        "messages": [{"role": "user", "content": f"hi {i}"}],
                        "max_tokens": 4,
                    }
                    for i in range(6)
                ]
                outputs = []
                for idx, payload in enumerate(payloads):
                    out = await request_func(
                        session,
                        f"{srv.base_url}/v1/chat/completions",
                        payload,
                        on_request_event=cb,
                        event_meta={"case_id": f"case-{idx}", "role": "background"},
                    )
                    outputs.append(out)
        if collector is not None:
            collector.close()
        return outputs, collector

    outputs_off, _ = asyncio.run(_run_batch(False))
    outputs_on, collector = asyncio.run(_run_batch(True))

    assert len(outputs_off) == 6
    assert len(outputs_on) == 6
    assert all(o.success for o in outputs_off)
    assert all(o.success for o in outputs_on)

    # Verify collector does NOT mutate OutputMetric aggregate fields on identical inputs
    cloned_before = deepcopy(outputs_off)
    verify_collector = RequestEventCollector(
        tmp_path / "verify.jsonl", run_id="run-verify", capture_chunks=False
    )
    t0 = time.perf_counter()
    for idx, metric in enumerate(outputs_off):
        verify_collector.record(metric, request_id=f"verify-{idx}")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    verify_collector.close()

    for orig, after in zip(cloned_before, outputs_off):
        assert after.ttft_ms == orig.ttft_ms
        assert after.latency_ms == orig.latency_ms
        assert after.tpot_ms == orig.tpot_ms
        assert after.itl_ms == orig.itl_ms
        assert after.prompt_tokens == orig.prompt_tokens
        assert after.completion_tokens == orig.completion_tokens
        assert after.cached_tokens == orig.cached_tokens
        assert after.success == orig.success

    stats_off = _OutputStats(
        all_outputs=cloned_before,
        duration_s=1.0,
        max_concurrency=4,
        request_rate=float("inf"),
        label="test",
        ts="2026-12-17",
    ).build_yaml_record()
    stats_on = _OutputStats(
        all_outputs=outputs_off,
        duration_s=1.0,
        max_concurrency=4,
        request_rate=float("inf"),
        label="test",
        ts="2026-12-17",
    ).build_yaml_record()

    assert (
        stats_on["summary"]["total_requests"] == stats_off["summary"]["total_requests"]
    )
    assert (
        stats_on["summary"]["output_throughput_tps"]
        == stats_off["summary"]["output_throughput_tps"]
    )
    assert stats_on["metrics"]["ttft_ms"] == stats_off["metrics"]["ttft_ms"]
    assert stats_on["metrics"]["tpot_ms"] == stats_off["metrics"]["tpot_ms"]
    assert stats_on["metrics"]["latency_ms"] == stats_off["metrics"]["latency_ms"]
    assert compute_round_statistics(cloned_before, 1.0) == compute_round_statistics(
        outputs_off, 1.0
    )

    # Verify overhead & compact JSONL size on disk
    assert collector is not None
    summary = collector.stats_summary()
    assert summary["persisted_count"] == 6
    assert summary["bytes_written"] > 0
    assert summary["bytes_written"] < 6 * 2048  # compact without payload/chunk dump
    assert elapsed_ms < 250.0
    persisted = load_request_events(tmp_path / "bench_events.jsonl")
    assert len(persisted) == 6
    assert all(ev["chunks_captured"] is False for ev in persisted)
    assert all(ev["chunk_offsets_ms"] == [] for ev in persisted)
    assert all("messages" not in ev and "content" not in ev for ev in persisted)


def test_bounded_chunks_and_bounded_disk_size(tmp_path):
    jsonl_path = tmp_path / "bounded.jsonl"
    m = _make_metric(
        ttft_ms=10.0,
        itl_ms=[1.0] * 300,
        latency_ms=310.0,
    )
    ev = build_request_event_from_metric(
        m,
        run_id="run-cap",
        request_id="req-cap",
        capture_chunks=True,
        max_chunks_retained=64,
    )
    assert ev["chunks_captured"] is True
    assert ev["chunks_truncated"] is True
    assert ev["chunk_count"] == 301
    assert len(ev["chunk_offsets_ms"]) == 64
    assert len(ev["chunk_gaps_ms"]) == 63
    assert "truncated" in ev["timeline_note"].lower()

    # Enforce max_file_bytes on disk
    with RequestEventCollector(
        jsonl_path, run_id="run-disk-cap", max_in_memory=3, max_file_bytes=1800
    ) as col:
        for i in range(10):
            col.record(_make_metric(latency_ms=10.0 + i), request_id=f"d-{i}")
        s = col.stats_summary()
        assert s["total_recorded"] == 10
        assert s["in_memory_count"] == 3
        assert s["in_memory_dropped"] == 7
        assert s["persisted_count"] >= 1
        assert s["disk_dropped"] >= 1
        assert s["bytes_written"] <= 1800
    assert jsonl_path.stat().st_size <= 1800


# ---------------------------------------------------------------------------
# 5. Non-streaming, HTTP/stream/timeout/network failures & telemetry alignment
# ---------------------------------------------------------------------------


def test_non_streaming_and_failure_classifications_and_secret_redaction(tmp_path):
    async def _exercise():
        results = {}
        with _DrilldownMockServer() as srv:
            timeout = aiohttp.ClientTimeout(total=0.15)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                # 1. Non-streaming mode
                srv.mode = "stream_ok"
                out_non_stream = await request_func(
                    session,
                    f"{srv.base_url}/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "hi"}], "stream": False},
                    preserve_stream_mode=True,
                )
                results["non_stream"] = build_request_event_from_metric(
                    out_non_stream, run_id="r1", request_id="ns-1"
                )

                # 2. HTTP 503 with secret in body
                srv.mode = "http_503"
                out_503 = await request_func(
                    session,
                    f"{srv.base_url}/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "hi"}]},
                )
                results["http_503"] = build_request_event_from_metric(
                    out_503, run_id="r1", request_id="err-503"
                )

                # 3. Stream abort
                srv.mode = "stream_abort"
                out_abort = await request_func(
                    session,
                    f"{srv.base_url}/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "hi"}]},
                )
                results["stream_abort"] = build_request_event_from_metric(
                    out_abort, run_id="r1", request_id="err-abort"
                )

                # 4. Client timeout
                srv.mode = "slow_timeout"
                out_timeout = await request_func(
                    session,
                    f"{srv.base_url}/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "hi"}]},
                )
                results["timeout"] = build_request_event_from_metric(
                    out_timeout, run_id="r1", request_id="err-timeout"
                )

                # 5. Network connection error
                out_net = await request_func(
                    session,
                    "http://127.0.0.1:1/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "hi"}]},
                )
                results["network"] = build_request_event_from_metric(
                    out_net, run_id="r1", request_id="err-net"
                )
        return results

    res = asyncio.run(_exercise())

    ns = res["non_stream"]
    assert ns["success"] is True
    assert ns["is_streaming"] is False
    assert ns["max_chunk_gap_ms"] is None
    assert ns["cache_status"] == "hit"
    assert "non-streaming" in ns["timeline_note"].lower()

    err_503 = res["http_503"]
    assert err_503["success"] is False
    assert err_503["http_status"] == 503
    assert err_503["error_category"] == "http_error"
    assert "sk-leak-check-998877" not in (err_503["error_message"] or "")
    assert "***" in (err_503["error_message"] or "")

    assert res["stream_abort"]["error_category"] == "stream_abort"
    assert res["timeout"]["error_category"] == "timeout"
    assert res["network"]["error_category"] == "network_error"


def test_telemetry_alignment_aligned_skew_and_missing():
    ev = build_request_event_from_metric(
        _make_metric(
            latency_ms=500.0,
            ts_sent_unix=1700000100.0,
        ),
        run_id="r-tel",
        request_id="tel-1",
    )

    # 1. Aligned points inside [ts_sent_unix - 2, ts_finished_unix + 2]
    tel_ok = [
        {
            "ts": 1700000090.0,
            "kv_cache_pct": 10.0,
            "running_reqs": 1,
            "waiting_reqs": 0,
        },
        {
            "ts": 1700000099.5,
            "kv_cache_pct": 62.5,
            "running_reqs": 8,
            "waiting_reqs": 2,
        },
        {
            "ts": 1700000100.3,
            "kv_cache_pct": 75.0,
            "running_reqs": 10,
            "waiting_reqs": 4,
        },
        {
            "ts": 1700000120.0,
            "kv_cache_pct": 20.0,
            "running_reqs": 1,
            "waiting_reqs": 0,
        },
    ]
    aligned = align_telemetry_window(ev, tel_ok, max_clock_skew_s=5.0, pad_s=2.0)
    assert aligned["alignment_status"] == "aligned"
    assert aligned["sample_count"] == 2
    assert aligned["summary"]["kv_cache_pct_peak"] == pytest.approx(75.0)
    assert aligned["summary"]["waiting_reqs_max"] == 4

    # 2. Wall-clock skew (> 5s offset between telemetry range and request window)
    tel_skewed = [
        {"ts": 1700000400.0, "kv_cache_pct": 40.0},
        {"ts": 1700000410.0, "kv_cache_pct": 45.0},
    ]
    skewed = align_telemetry_window(ev, tel_skewed, max_clock_skew_s=5.0, pad_s=2.0)
    assert skewed["alignment_status"] == "clock_skew_warning"
    assert skewed["sample_count"] == 0
    assert (
        "skew" in skewed["message"].lower()
        or "synchronization" in skewed["message"].lower()
    )

    # 3. Missing telemetry (empty list & mid-run dropout gap)
    missing_empty = align_telemetry_window(ev, [], max_clock_skew_s=5.0)
    assert missing_empty["alignment_status"] == "missing_telemetry"
    assert "no server telemetry" in missing_empty["message"].lower()

    tel_gap = [
        {"ts": 1700000090.0, "kv_cache_pct": 10.0},
        {"ts": 1700000110.0, "kv_cache_pct": 15.0},
    ]
    missing_gap = align_telemetry_window(ev, tel_gap, max_clock_skew_s=5.0, pad_s=2.0)
    assert missing_gap["alignment_status"] == "missing_telemetry"
    assert missing_gap["sample_count"] == 0

    # 4. get_request_event_detail attaches aligned telemetry
    detail = get_request_event_detail([ev], "tel-1", telemetry_points=tel_ok)
    assert detail is not None
    assert detail["telemetry"]["alignment_status"] == "aligned"
    assert detail["telemetry"]["sample_count"] == 2


def test_studio_http_request_drilldown_and_historical_fallback(tmp_path):
    """Studio HTTP API exposes sorted/paginated requests, detail + telemetry, and historical fallback."""
    from ai_infra_bench.monitor.config import create_runtime_layout
    from ai_infra_bench.monitor.registry_server import RegistryServer, _opener_for_url
    from ai_infra_bench.monitor.shell import TargetRegistry
    from ai_infra_bench.monitor.storage import PlatformStore

    store = PlatformStore(tmp_path / "studio_a08.db")
    layout = create_runtime_layout(tmp_path / "runtime")
    registry = TargetRegistry(
        [],
        layout.prometheus_config,
        "5s",
        "/metrics",
        "http://127.0.0.1:19090",
        sd_file_path=layout.targets_sd_path,
    )
    sess = store.upsert_online_session(
        base_url="http://127.0.0.1:18000", model="test-model"
    )
    now_ts = time.time()
    rec_with_details = {
        "backend": "openai",
        "completed": 3,
        "output_throughput": 120.0,
        "total_token_throughput": 180.0,
        "request_throughput": 5.0,
        "median_ttft_ms": 40.0,
        "p95_ttft_ms": 110.0,
        "median_tpot_ms": 10.0,
        "p95_tpot_ms": 20.0,
        "median_e2el_ms": 150.0,
        "p95_e2el_ms": 300.0,
        "max_concurrency": 4,
    }
    run_row = store.add_bench_run(
        session_id=sess["session_id"],
        workload="random(128/32)",
        round_num=1,
        t_start=now_ts - 5.0,
        t_end=now_ts,
        yaml_record=rec_with_details,
        status="ok",
        telemetry={
            "points": [
                {"ts": now_ts - 2.0, "kv_cache_usage_pct": 52.0, "waiting_reqs": 3},
                {"ts": now_ts - 1.0, "kv_cache_usage_pct": 64.0, "waiting_reqs": 5},
            ]
        },
    )
    run_id = run_row["run_id"]
    hist_row = store.add_bench_run(
        session_id=sess["session_id"],
        workload="random(128/32)",
        round_num=2,
        t_start=now_ts - 10.0,
        t_end=now_ts - 6.0,
        yaml_record=rec_with_details,
        status="ok",
    )
    hist_run_id = hist_row["run_id"]

    evs = []
    for idx, (e2e, ttft, c_stat, succ) in enumerate(
        [
            (180.0, 25.0, "hit", True),
            (620.0, 140.0, "miss", True),
            (410.0, 90.0, "unknown", False),
        ],
        start=1,
    ):
        metric = OutputMetric(
            success=succ,
            ttft_ms=ttft,
            latency_ms=e2e,
            prompt_tokens=128 + idx,
            completion_tokens=32 if succ else 0,
            cached_tokens=64 if c_stat == "hit" else 0,
            itl_ms=[10.0, 80.0 if idx == 2 else 12.0],
            error_message=None if succ else "HTTP 503",
        )
        metric._request_id = f"http-req-{idx}"
        metric._http_status = 200 if succ else 503
        metric._is_streaming = True
        metric._cache_tokens_known = c_stat != "unknown"
        metric._ts_sent_unix = now_ts - 2.5
        metric._ts_end_unix = now_ts - 1.5
        metric._chunk_offsets_ms = [ttft, ttft + 25.0, e2e]
        evs.append(
            build_request_event_from_metric(
                metric,
                run_id=run_id,
                request_id=f"http-req-{idx}",
                load_point="c=4",
                round_num=1,
                capture_chunks=True,
                seq=idx,
            )
        )
    store.save_bench_run_requests(run_id, evs)

    server = RegistryServer(registry, "127.0.0.1", 0, store=store)
    server.start()
    base = f"http://127.0.0.1:{server.port}"
    opener = _opener_for_url(base)
    try:
        with opener.open(f"{base}/api/platform/info", timeout=3) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        assert info["capabilities"]["request_drilldown"] is True

        with opener.open(
            f"{base}/api/runs/{run_id}/requests?sort_by=e2e_ms&order=desc&limit=2&offset=0",
            timeout=3,
        ) as resp:
            page1 = json.loads(resp.read().decode("utf-8"))
        assert page1["has_details"] is True
        assert page1["historical_no_details"] is False
        assert page1["total_matched"] == 3
        assert [row["request_id"] for row in page1["items"]] == [
            "http-req-2",
            "http-req-3",
        ]
        assert page1["has_more"] is True
        assert page1["groups"]["cache_status"]["unknown"]["count"] == 1

        with opener.open(
            f"{base}/api/runs/{run_id}/requests/http-req-2", timeout=3
        ) as resp:
            detail = json.loads(resp.read().decode("utf-8"))
        assert detail["phases"]["ttft_ms"] == pytest.approx(140.0)
        assert detail["chunk_timeline"]["captured"] is True
        assert detail["telemetry"]["alignment_status"] == "aligned"
        assert detail["telemetry"]["sample_count"] == 2

        with opener.open(f"{base}/api/runs/{hist_run_id}/requests", timeout=3) as resp:
            hist = json.loads(resp.read().decode("utf-8"))
        assert hist["historical_no_details"] is True
        assert hist["has_details"] is False
    finally:
        server.stop()
        store.close()


def test_cli_bench_record_requests_flag_writes_jsonl(tmp_path):
    """CLI `aib bench --record-requests ... --capture-chunks` records bounded A08 JSONL without altering stats."""
    from ai_infra_bench.cli import main as cli_main

    req_out = tmp_path / "details" / "bench_reqs.jsonl"
    with _DrilldownMockServer() as mock_srv:
        rc = cli_main(
            [
                "bench",
                "--base-url",
                mock_srv.base_url,
                "--model",
                "mock-model",
                "--prompt",
                "hi",
                "--num-requests",
                "2",
                "--num-warmup-requests",
                "0",
                "--max-concurrency",
                "1",
                "--record-requests",
                str(req_out),
                "--metric-path",
                str(tmp_path / "metric.yaml"),
                "--capture-chunks",
            ]
        )
    assert rc == 0
    assert req_out.is_file()
    res = query_request_events(req_out, sort_by="e2e_ms", order="desc")
    assert res["total_events"] == 2
    assert all(ev["chunks_captured"] is True for ev in res["items"])
    assert all(ev["queue_wait_ms"] is not None for ev in res["items"])
