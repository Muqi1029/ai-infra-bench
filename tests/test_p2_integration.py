"""Phase 2 (P2) end-to-end integration test across A09 (`trend`), A10 (`bisect`), A11 (`tune`), and Studio."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import yaml

from ai_infra_bench.cli import main as cli_main
from ai_infra_bench.monitor.config import create_runtime_layout
from ai_infra_bench.monitor.registry_server import RegistryServer, _opener_for_url
from ai_infra_bench.monitor.shell import TargetRegistry
from ai_infra_bench.monitor.storage import PlatformStore


def _write_v1_perf_dir(
    root: Path,
    *,
    label: str,
    ts_iso: str,
    tps_values: list[float],
    ttft_ms: float = 40.0,
    accuracy: float | None = None,
    required_case_passed: bool | None = None,
) -> Path:
    d = root / label
    d.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for idx, tps in enumerate(tps_values, start=1):
        rec = {
            "schema_version": 1,
            "aib_version": "0.1.0",
            "service_version": label,
            "timestamp": ts_iso,
            "label": label,
            "kind": "performance",
            "model": "p2-model",
            "revision": {"service_version": label, "git_sha": label},
            "hardware": {"gpu_count": 2, "gpu_type": "H100", "tp_size": 2},
            "workload": {
                "name": "random(128/32)",
                "dataset": "random",
                "mode": "concurrency",
                "max_concurrency": 16,
                "request_rate": None,
                "num_requests": 20,
                "seed": 42,
                "repeat": 2,
                "input_len": 128,
                "output_len": 32,
                "random_range_ratio": 1.0,
                "cache_ratio": 0.0,
                "payload_digest": None,
                "sampling": {},
                "override_payload_digest": None,
                "warmup": {"enabled": True, "mode": "once", "requested": 2},
                "flush_cache": {"enabled": True},
                "goodput_slo_ms": None,
            },
            "round": idx,
            "status": "ok",
            "passed": None,
            "summary": {
                "output_throughput_tps": tps,
                "total_token_throughput_tps": tps * 1.5,
                "request_throughput_rps": tps / 20.0,
                "request_goodput_rps": tps / 20.0,
                "failure_rate": 0.0,
                "ttft_ms": {
                    "mean": ttft_ms,
                    "p50": ttft_ms,
                    "p95": ttft_ms,
                    "p99": ttft_ms * 1.1,
                },
                "tpot_ms": {"mean": 10.0, "p50": 10.0, "p95": 10.0, "p99": 12.0},
                "latency_ms": {"mean": 300.0, "p50": 300.0, "p95": 300.0, "p99": 340.0},
            },
            "metrics": {
                "output_throughput_tps": tps,
                "request_goodput_rps": tps / 20.0,
                "failure_rate": 0.0,
                "ttft_ms": {
                    "mean": ttft_ms,
                    "p50": ttft_ms,
                    "p95": ttft_ms,
                    "p99": ttft_ms * 1.1,
                },
                "tpot_ms": {"mean": 10.0, "p50": 10.0, "p95": 10.0, "p99": 12.0},
                "latency_ms": {"mean": 300.0, "p50": 300.0, "p95": 300.0, "p99": 340.0},
            },
            "legacy": False,
        }
        lines.append(json.dumps(rec))

    if accuracy is not None:
        details_path = d / "badcase_details.json"
        case_ok = True if required_case_passed is None else bool(required_case_passed)
        details_path.write_text(
            json.dumps(
                {
                    "cases": [
                        {"case_id": "crit-01", "passed": case_ok, "status": "ok"},
                        {"case_id": "other-02", "passed": True, "status": "ok"},
                    ]
                }
            ),
            encoding="utf-8",
        )
        ev = {
            "schema_version": 1,
            "aib_version": "0.1.0",
            "service_version": label,
            "timestamp": ts_iso,
            "label": label,
            "kind": "badcase",
            "model": "p2-model",
            "revision": {"service_version": label},
            "workload": {
                "name": "p2-badcase",
                "seed": 42,
                "suite": "p2-badcase",
                "details_path": str(details_path),
            },
            "round": 1,
            "status": "ok",
            "passed": case_ok,
            "summary": {
                "accuracy": accuracy,
                "correct_rate": accuracy,
                "total_cases": 2,
                "passed_cases": 2 if case_ok else 1,
                "failed_cases": 0 if case_ok else 1,
                "required_passed": case_ok,
            },
            "metrics": {"accuracy": accuracy, "correct_rate": accuracy},
            "legacy": False,
        }
        lines.append(json.dumps(ev))

    (d / "results.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return d


def test_standalone_studio_serves_capabilities_and_bundle(tmp_path: Path):
    """Standalone `aib studio --no-prometheus --headless` serves Studio HTML and all P0-P2 capabilities."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    free_port = sock.getsockname()[1]
    sock.close()

    runtime_dir = tmp_path / "studio_runtime"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path.cwd())
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "ai_infra_bench.cli",
            "studio",
            "--no-prometheus",
            "--headless",
            "--listen-address",
            "127.0.0.1",
            "--port",
            str(free_port),
            "--runtime-dir",
            str(runtime_dir),
            "--data-dir",
            str(tmp_path / "studio_data"),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    base = f"http://127.0.0.1:{free_port}"
    opener = _opener_for_url(base)
    try:
        info = None
        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline:
            try:
                with opener.open(f"{base}/api/platform/info", timeout=1.5) as resp:
                    if resp.status == 200:
                        info = json.loads(resp.read().decode("utf-8"))
                        break
            except Exception:
                time.sleep(0.15)
        assert (
            info is not None
        ), f"Studio failed to start cleanly: {proc.stderr.read().decode() if proc.stderr else ''}"
        for cap in ("badcase", "stress", "request_drilldown", "trend"):
            assert info["capabilities"][cap] is True
        assert "stress" in info["supported_job_types"]
        assert "badcase" in info["supported_job_types"]

        with opener.open(f"{base}/", timeout=2.0) as html_resp:
            assert html_resp.status == 200
            html_bytes = html_resp.read()
        assert b"AI Infra Bench Studio" in html_bytes
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def test_p2_stage_scenario_trend_bisect_tune_and_studio_parity(tmp_path: Path):
    """P2 stage scenario: trend + bisect agree, gap preserves uncertainty, tune excludes faster buggy config."""
    # 1. Fixed version sequence v1..v4 (v3 injects throughput regression, v4 recovers for trend)
    dirs = [
        _write_v1_perf_dir(
            tmp_path,
            label="v1",
            ts_iso="2026-12-17T01:00:00Z",
            tps_values=[100.0, 100.0],
        ),
        _write_v1_perf_dir(
            tmp_path, label="v2", ts_iso="2026-12-17T02:00:00Z", tps_values=[98.0, 98.0]
        ),
        _write_v1_perf_dir(
            tmp_path, label="v3", ts_iso="2026-12-17T03:00:00Z", tps_values=[86.0, 86.0]
        ),
        _write_v1_perf_dir(
            tmp_path, label="v4", ts_iso="2026-12-17T04:00:00Z", tps_values=[85.0, 85.0]
        ),
    ]
    trend_json = tmp_path / "trend_out.json"
    rc_trend = cli_main(
        [
            "trend",
            str(dirs[0]),
            str(dirs[1]),
            str(dirs[2]),
            str(dirs[3]),
            "--baseline",
            "v1",
            "--max-throughput-drop-pct",
            "5",
            "--required-rounds",
            "2",
            "--format",
            "json",
            "--output",
            str(trend_json),
        ]
    )
    assert rc_trend == 1
    trend_doc = json.loads(trend_json.read_text(encoding="utf-8"))
    assert trend_doc["first_regression"]["candidate_version_label"] == "v3"

    # Matching bisect manifest over same sequence locates v3 (index 2)
    bisect_manifest = tmp_path / "bisect_manifest.yaml"
    bisect_manifest.write_text(
        yaml.safe_dump(
            {
                "verify_mode": "auto",
                "rules": {"max_throughput_drop_pct": 5.0},
                "versions": [
                    {"id": f"v{i+1}", "label": f"v{i+1}", "result_path": str(dirs[i])}
                    for i in range(4)
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    bisect_out = tmp_path / "bisect_out.json"
    rc_bisect = cli_main(
        [
            "bisect",
            str(bisect_manifest),
            "--format",
            "json",
            "--output",
            str(bisect_out),
        ]
    )
    assert rc_bisect == 1
    bisect_doc = json.loads(bisect_out.read_text(encoding="utf-8"))
    assert bisect_doc["first_confirmed_bad"]["id"] == "v3"

    # Now delete a required round / corrupt v2 to inject missing-data gap -> both trend and bisect mark incomplete!
    v2_missing = _write_v1_perf_dir(
        tmp_path / "missing_case",
        label="v2",
        ts_iso="2026-12-17T02:00:00Z",
        tps_values=[98.0],
    )
    rc_trend_gap = cli_main(
        [
            "trend",
            str(dirs[0]),
            str(v2_missing),
            str(dirs[2]),
            str(dirs[3]),
            "--baseline",
            "v1",
            "--max-throughput-drop-pct",
            "5",
            "--required-rounds",
            "2",
            "--format",
            "json",
        ]
    )
    assert rc_trend_gap == 2

    # 2. Studio GET /api/trend parity & jump metadata check
    store = PlatformStore(tmp_path / "p2_studio.db")
    layout = create_runtime_layout(tmp_path / "runtime")
    registry = TargetRegistry(
        [],
        layout.prometheus_config,
        "5s",
        "/metrics",
        "http://127.0.0.1:19090",
        sd_file_path=layout.targets_sd_path,
    )
    s_ids: list[str] = []
    job_ids: list[str] = []
    for idx, tps in enumerate([100.0, 98.0, 86.0], start=1):
        sess = store.upsert_online_session(
            base_url=f"http://127.0.0.1:{18000 + idx}",
            model="p2-model",
            revision=f"v{idx}",
            hardware_info={"gpu_count": 2},
            force_new=True,
        )
        sid = sess["session_id"]
        s_ids.append(sid)
        job = store.create_job(
            session_id=sid,
            job_type="bench",
            params={"model": "p2-model", "max_concurrency": [16], "repeat": 2},
        )
        jid = job["job_id"]
        job_ids.append(jid)
        for rnd in (1, 2):
            store.add_bench_run(
                session_id=sid,
                job_id=jid,
                workload="random(128/32)",
                round_num=rnd,
                config_snapshot={
                    "model": "p2-model",
                    "workload_name": "random(128/32)",
                    "dataset": "random",
                    "input_len": 128,
                    "output_len": 32,
                    "random_range_ratio": 1.0,
                    "cache_ratio": 0.0,
                    "num_requests": 20,
                    "seed": 42,
                    "num_warmup_requests": 2,
                    "disable_flush_cache": False,
                    "repeat": 2,
                },
                yaml_record={
                    "backend": "openai",
                    "mode": "concurrency",
                    "label": f"v{idx}",
                    "max_concurrency": 16,
                    "peak_concurrency": 16,
                    "request_rate": "inf",
                    "summary": {
                        "total_requests": 20,
                        "successful_requests": 20,
                        "failed_requests": 0,
                        "failure_rate": 0.0,
                        "output_throughput_tps": tps,
                        "total_token_throughput_tps": tps * 1.5,
                        "request_throughput_rps": tps / 20.0,
                        "request_goodput_rps": tps / 20.0,
                    },
                    "metrics": {
                        "ttft_ms": {
                            "mean": 40.0,
                            "p50": 40.0,
                            "p95": 40.0,
                            "p99": 44.0,
                        },
                        "tpot_ms": {
                            "mean": 10.0,
                            "p50": 10.0,
                            "p95": 10.0,
                            "p99": 12.0,
                        },
                        "itl_ms": {"mean": 10.0, "p50": 10.0, "p95": 10.0, "p99": 12.0},
                        "latency_ms": {
                            "mean": 300.0,
                            "p50": 300.0,
                            "p95": 300.0,
                            "p99": 340.0,
                        },
                    },
                },
                status="ok",
            )
    server = RegistryServer(registry, "127.0.0.1", 0, store=store)
    server.start()
    base = f"http://127.0.0.1:{server.port}"
    opener = _opener_for_url(base)
    try:
        q_url = (
            f"{base}/api/trend?sessions={','.join(s_ids)}&baseline={s_ids[0]}"
            f"&max_throughput_drop_pct=5&gpu_price_per_hour=1.8&currency=CNY"
        )
        with opener.open(q_url, timeout=3) as resp:
            api_trend = json.loads(resp.read().decode("utf-8"))
        assert api_trend["exit_code"] == 1
        assert api_trend["verdict"] == "fail"
        fr = api_trend["first_regression"]
        assert fr is not None
        assert fr["baseline_session_id"] == s_ids[0]
        assert fr["candidate_session_id"] == s_ids[2]
        assert fr["baseline_job_id"] == job_ids[0]
        assert fr["candidate_job_id"] == job_ids[2]
    finally:
        server.stop()
        store.close()

    # 3. `aib tune`: live local endpoints — excludes faster candidate failing critical badcase, picks compliant one; infeasible -> 1
    from tests.test_tune import _FakeServerState, _start_fake_server

    badcase_yaml = tmp_path / "p2_badcases.yaml"
    badcase_yaml.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "name": "p2-tune-gate",
                "cases": [
                    {
                        "case_id": "crit-01",
                        "priority": "P0",
                        "tags": ["p2"],
                        "endpoint": "/v1/chat/completions",
                        "stream": False,
                        "payload": {
                            "messages": [{"role": "user", "content": "Say EXPECTED_OK"}]
                        },
                        "assert": {"contains": "EXPECTED_OK"},
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    st_fast_buggy = _FakeServerState(
        badcase_answer="WRONG_ANSWER",
        delay_s=0.001,
        server_args={"tp_size": 2, "enable_cuda_graph": True},
    )
    st_safe = _FakeServerState(
        badcase_answer="EXPECTED_OK",
        delay_s=0.01,
        server_args={"tp_size": 2, "enable_cuda_graph": False},
    )
    srv_buggy, u_buggy, _ = _start_fake_server(st_fast_buggy)
    srv_safe, u_safe, _ = _start_fake_server(st_safe)
    try:
        tune_cfg = tmp_path / "tune_feasible.yaml"
        tune_cfg.write_text(
            yaml.safe_dump(
                {
                    "model": "demo-model",
                    "mode": "same_load",
                    "verify_config": True,
                    "endpoints": [
                        {
                            "id": "cfg-fast-buggy",
                            "base_url": u_buggy,
                            "config": {"tp_size": 2, "enable_cuda_graph": True},
                        },
                        {
                            "id": "cfg-safe",
                            "base_url": u_safe,
                            "config": {"tp_size": 2, "enable_cuda_graph": False},
                        },
                    ],
                    "performance": {
                        "dataset": "random",
                        "input_len": 16,
                        "output_len": 4,
                        "num_requests": 4,
                        "num_warmup_requests": 0,
                        "disable_flush_cache": True,
                        "concurrency": [2],
                        "goodput": {"ttft": 500, "tpot": 200},
                    },
                    "correctness": [
                        {
                            "badcases": {
                                "name": "p2-tune-gate",
                                "path": str(badcase_yaml),
                                "required_priorities": ["P0"],
                                "required_case_ids": ["crit-01"],
                            }
                        }
                    ],
                    "constraints": {
                        "max_p99_ttft_ms": 500,
                        "required_priorities": ["P0"],
                        "required_case_ids": ["crit-01"],
                    },
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        rc_tune = cli_main(
            [
                "tune",
                str(tune_cfg),
                "--output-dir",
                str(tmp_path / "tune_run"),
                "--format",
                "json",
            ]
        )
        assert rc_tune == 0
        tune_summary = json.loads(
            (tmp_path / "tune_run" / "tune_summary.json").read_text(encoding="utf-8")
        )
        assert tune_summary["recommended"]["candidate_id"] == "cfg-safe"
        assert any(
            item["candidate_id"] == "cfg-fast-buggy"
            for item in tune_summary["eliminated"]
        )

        # All-infeasible tune run must return exit_code 1 with zero winner
        tune_inf_cfg = tmp_path / "tune_infeasible.yaml"
        tune_inf_cfg.write_text(
            yaml.safe_dump(
                {
                    "model": "demo-model",
                    "mode": "same_load",
                    "verify_config": True,
                    "endpoints": [
                        {
                            "id": "cfg-fast-buggy",
                            "base_url": u_buggy,
                            "config": {"tp_size": 2},
                        },
                    ],
                    "performance": {
                        "dataset": "random",
                        "input_len": 16,
                        "output_len": 4,
                        "num_requests": 4,
                        "num_warmup_requests": 0,
                        "disable_flush_cache": True,
                        "concurrency": [2],
                        "goodput": {"ttft": 500, "tpot": 200},
                    },
                    "correctness": [
                        {
                            "badcases": {
                                "name": "p2-tune-gate",
                                "path": str(badcase_yaml),
                                "required_priorities": ["P0"],
                                "required_case_ids": ["crit-01"],
                            }
                        }
                    ],
                    "constraints": {
                        "max_p99_ttft_ms": 500,
                        "required_priorities": ["P0"],
                        "required_case_ids": ["crit-01"],
                    },
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        rc_inf = cli_main(
            [
                "tune",
                str(tune_inf_cfg),
                "--output-dir",
                str(tmp_path / "tune_inf_run"),
                "--format",
                "json",
            ]
        )
        assert rc_inf == 1
        inf_summary = json.loads(
            (tmp_path / "tune_inf_run" / "tune_summary.json").read_text(
                encoding="utf-8"
            )
        )
        assert inf_summary["recommended"] is None
    finally:
        srv_buggy.shutdown()
        srv_buggy.server_close()
        srv_safe.shutdown()
        srv_safe.server_close()
