"""Tests for SGLang compatibility, Studio cookie auth, suite ingest, and CLI upload/import."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from ai_infra_bench.cli import main as cli_main
from ai_infra_bench.monitor.config import create_runtime_layout, write_runtime_config
from ai_infra_bench.monitor.ingest import (
    build_ingest_payload_from_result_dir,
    convert_schema_v1_records_to_ingest_items,
)
from ai_infra_bench.monitor.launcher import (
    _collect_local_metadata,
    _extract_command_api_key,
)
from ai_infra_bench.monitor.registry_server import RegistryServer, _opener_for_url
from ai_infra_bench.monitor.shell import TargetRegistry
from ai_infra_bench.monitor.storage import PlatformStore
from ai_infra_bench.monitor.suite_config import (
    JobValidationError,
    validate_and_normalize_job,
    validate_eval_logits_params,
)
from ai_infra_bench.monitor.telemetry import (
    parse_prometheus_text,
    probe_service_info,
    resolve_studio_auth_token,
    summarize_telemetry_points,
)


def _make_studio_server(tmp_path: Path, *, auth_tokens: dict[str, str] | None = None):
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
    store = PlatformStore(tmp_path / "studio.db")
    server = RegistryServer(
        registry,
        "127.0.0.1",
        0,
        store=store,
        auth_tokens=auth_tokens,
    )
    server.start()
    return server, f"http://127.0.0.1:{server.port}"


def _http_req(
    opener: urllib.request.OpenerDirector,
    url: str,
    method: str = "GET",
    payload: Any = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any], dict[str, str]]:
    data = (
        json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if payload is not None
        else None
    )
    req_headers = dict(headers or {})
    if data is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, method=method, headers=req_headers)
    try:
        with opener.open(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8")
            body = json.loads(raw) if raw.strip().startswith(("{", "[")) else {"raw": raw}
            return resp.status, body, dict(resp.headers.items())
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8")
        try:
            body = json.loads(raw)
        except ValueError:
            body = {"raw": raw}
        return err.code, body, dict(err.headers.items())


def test_sglang_retracted_and_paused_prometheus_metrics():
    prom_text = (
        "# TYPE sglang:token_usage gauge\n"
        "sglang:token_usage 0.88\n"
        "sglang:num_running_reqs 24\n"
        "sglang:num_queue_reqs 6\n"
        "sglang:num_retracted_reqs 3\n"
        "sglang:num_paused_reqs 2\n"
        "sglang:gen_throughput 2410.5\n"
        "sglang:cache_hit_rate 0.71\n"
    )
    pt = parse_prometheus_text(prom_text)
    assert pt["kv_cache_pct"] == pytest.approx(88.0)
    assert pt["running_reqs"] == 24
    assert pt["waiting_reqs"] == 6
    assert pt["retracted_reqs"] == 3
    assert pt["paused_reqs"] == 2

    agg = summarize_telemetry_points(
        [
            {"ts": 1.0, "retracted_reqs": 1, "paused_reqs": 0, "kv_cache_pct": 70.0},
            {"ts": 2.0, "retracted_reqs": 5, "paused_reqs": 4, "kv_cache_pct": 91.0},
        ]
    )
    assert agg["summary"]["max_retracted_reqs"] == 5
    assert agg["summary"]["max_paused_reqs"] == 4
    assert agg["summary"]["kv_cache_peak_pct"] == pytest.approx(91.0)


def test_sglang_probe_retains_modern_server_args_and_splits_sessions(tmp_path: Path):
    active_args = {
        "model_path": "/models/DeepSeek-V3",
        "served_model_name": "deepseek-v3",
        "tp_size": 8,
        "ep_size": 8,
        "dtype": "bfloat16",
        "fp8_gemm_backend": "deep_gemm",
        "mla_attention_backend": "flashmla",
        "moe_a2a_backend": "deepep",
        "enable_deepep_moe": True,
        "deepep_mode": "low_latency",
        "schedule_policy": "lpm",
        "enable_torch_compile": True,
        "torch_compile_max_bs": 32,
        "enable_hierarchical_cache": True,
        "hicache_ratio": 2.0,
        "reasoning_parser": "deepseek-r1",
        "tool_call_parser": "deepseekv3",
        "disaggregation_mode": "decode",
        "disaggregation_transfer_backend": "mooncake",
        "api_key": "super-secret-sglang-key",
    }

    class _SGLangHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get("Authorization") != "Bearer super-secret-sglang-key":
                self.send_response(401)
                self.end_headers()
                return
            if self.path == "/get_server_info":
                raw = json.dumps(
                    {
                        "sglang_version": "0.5.3",
                        "server_args": active_args,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if self.path == "/v1/models":
                raw = json.dumps({"data": [{"id": "deepseek-v3"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, *args):
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _SGLangHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base_url = f"http://127.0.0.1:{srv.server_port}"
        info = probe_service_info(base_url, api_key="super-secret-sglang-key", timeout=2.0)
        assert info["reachable"] is True
        assert info["engine"] == "sglang"
        assert info["version"] == "0.5.3"
        sa = info["server_args"]
        assert sa["fp8_gemm_backend"] == "deep_gemm"
        assert sa["mla_attention_backend"] == "flashmla"
        assert sa["moe_a2a_backend"] == "deepep"
        assert sa["enable_deepep_moe"] is True
        assert sa["schedule_policy"] == "lpm"
        assert sa["enable_torch_compile"] is True
        assert sa["reasoning_parser"] == "deepseek-r1"
        assert sa["disaggregation_mode"] == "decode"
        assert "api_key" not in sa

        # Verify changing a SGLang tuning flag automatically splits the online session
        store = PlatformStore(tmp_path / "split.db")
        s1 = store.upsert_online_session(
            base_url=base_url,
            server_info=info,
            model="deepseek-v3",
            revision="r1",
        )
        active_args["schedule_policy"] = "fcfs"
        info2 = probe_service_info(base_url, api_key="super-secret-sglang-key", timeout=2.0)
        s2 = store.upsert_online_session(
            base_url=base_url,
            server_info=info2,
            model="deepseek-v3",
            revision="r1",
        )
        assert s1["session_id"] != s2["session_id"]
        assert s2["server_info"]["server_args"]["schedule_policy"] == "fcfs"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=3)


def test_launcher_extracts_and_forwards_transient_api_key(monkeypatch):
    assert _extract_command_api_key(
        ["python3", "-m", "sglang.launch_server", "--port", "30000", "--api-key", "sk-demo-123"]
    ) == "sk-demo-123"
    assert _extract_command_api_key(
        ["python3", "-m", "sglang.launch_server", "--api-key=sk-eq-456"]
    ) == "sk-eq-456"
    assert _extract_command_api_key(
        ["python3", "-m", "sglang.launch_server", "--port", "30000"]
    ) is None

    seen: dict[str, Any] = {}

    def fake_probe(url: str, *, api_key: str | None = None, timeout: float = 2.0):
        seen["probe_api_key"] = api_key
        return {"reachable": True, "engine": "sglang", "model": "qwen3-32b"}

    monkeypatch.setattr("ai_infra_bench.monitor.telemetry.probe_service_info", fake_probe)
    monkeypatch.setattr(
        "ai_infra_bench.monitor.launcher._collect_local_hardware",
        lambda: {"summary": "8x H200"},
    )

    cmd = [
        "python3",
        "-m",
        "sglang.launch_server",
        "--port",
        "30000",
        "--api-key",
        "sk-transient-only",
    ]
    srv_info, hw_info = _collect_local_metadata(30000, command=cmd)
    assert seen["probe_api_key"] == "sk-transient-only"
    assert hw_info["summary"] == "8x H200"
    assert "sk-transient-only" not in json.dumps(srv_info)


def test_eval_logits_thinking_params_allowed_and_mutually_exclusive():
    norm_en = validate_eval_logits_params(
        {"model": "qwen3", "enable_thinking": True, "max_tokens": 16}
    )
    assert norm_en["enable_thinking"] is True
    assert "disable_thinking" not in norm_en or norm_en["disable_thinking"] is False

    norm_dis = validate_eval_logits_params(
        {"model": "qwen3", "disable_thinking": True, "max_tokens": 16}
    )
    assert norm_dis["disable_thinking"] is True

    with pytest.raises(JobValidationError, match="enable_thinking"):
        validate_eval_logits_params(
            {"model": "qwen3", "enable_thinking": True, "disable_thinking": True}
        )

    yaml_text = """
model: qwen3
correctness:
  - name: qwen3-think-logits
    logits:
      enable_thinking: true
      max_tokens: 8
      atol: 0.05
"""
    _, validated = validate_and_normalize_job("suite", {"yaml_config": yaml_text})
    assert validated["steps"][0]["params"]["enable_thinking"] is True


def test_studio_auth_cookie_session_flow(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("AIB_STUDIO_TOKEN", raising=False)
    monkeypatch.setenv("AIB_STUDIO_EXEC_TOKEN", "env-exec-tok")
    assert resolve_studio_auth_token() == "env-exec-tok"
    assert resolve_studio_auth_token("explicit-tok") == "explicit-tok"

    server, base = _make_studio_server(
        tmp_path,
        auth_tokens={"read": "tok-read", "execute": "tok-exec", "admin": "tok-admin"},
    )
    opener = _opener_for_url(base)
    try:
        # Unauthenticated /api/platform/info still returns capabilities with auth_scope=None
        st, info, _ = _http_req(opener, f"{base}/api/platform/info")
        assert st == 200
        assert info["capabilities"]["auth_enabled"] is True
        assert info["capabilities"]["suite_ingest"] is True
        assert info["auth_scope"] is None

        # Unauthenticated /api/sessions is rejected with 401
        st, _, _ = _http_req(opener, f"{base}/api/sessions")
        assert st == 401

        # Invalid token or illegal cookie chars rejected
        st, _, _ = _http_req(
            opener, f"{base}/api/auth/session", "POST", {"token": "wrong-token"}
        )
        assert st == 401
        st, _, _ = _http_req(
            opener, f"{base}/api/auth/session", "POST", {"token": "tok-exec; evil=1"}
        )
        assert st == 400

        # Valid execute token returns HttpOnly SameSite=Strict cookie
        st, body, hdrs = _http_req(
            opener, f"{base}/api/auth/session", "POST", {"token": "tok-exec"}
        )
        assert st == 200
        assert body["auth_scope"] == "execute"
        set_cookie = hdrs.get("Set-Cookie", "")
        assert "aib_studio_token=tok-exec" in set_cookie
        assert "HttpOnly" in set_cookie
        assert "SameSite=Strict" in set_cookie
        cookie_hdr = {"Cookie": "aib_studio_token=tok-exec"}

        # Cookie unlocks read & execute endpoints, reports auth_scope="execute"
        st, info2, _ = _http_req(opener, f"{base}/api/platform/info", headers=cookie_hdr)
        assert st == 200
        assert info2["auth_scope"] == "execute"

        st, sess_list, _ = _http_req(opener, f"{base}/api/sessions", headers=cookie_hdr)
        assert st == 200
        assert "sessions" in sess_list

        # Execute cookie can ingest a suite
        st, ing, _ = _http_req(
            opener,
            f"{base}/api/ingest",
            "POST",
            {
                "kind": "badcase",
                "base_url": "offline://auth-check",
                "model": "qwen3-32b",
                "revision": "rev-auth",
                "suite_name": "smoke-bc",
                "passed": True,
                "correct_rate": 1.0,
                "summary": {"total_cases": 2, "passed_cases": 2},
            },
            headers=cookie_hdr,
        )
        assert st == 200
        sid = ing["session_id"]

        # Execute cookie CANNOT delete session (requires admin scope)
        st, _, _ = _http_req(
            opener, f"{base}/api/sessions/{sid}", "DELETE", headers=cookie_hdr
        )
        assert st == 401

        # Logout clears cookie
        st, out, hdrs = _http_req(opener, f"{base}/api/auth/session", "DELETE")
        assert st == 200
        assert out["auth_scope"] is None
        assert "Max-Age=0" in hdrs.get("Set-Cookie", "")
    finally:
        server.stop()


def _sample_schema_v1_records(
    *,
    label: str,
    revision_ver: str,
    tps: float,
    ttft_p95: float,
    tpot_p95: float,
    accuracy: float,
    badcase_passed: bool,
    moe_backend: str,
) -> list[dict[str, Any]]:
    rev_block = {
        "engine": "sglang",
        "service_version": revision_ver,
        "quantization": "fp8",
        "hardware": {"summary": "8x H200", "gpu_count": 8, "gpu_name": "NVIDIA H200"},
        "parallel": {"tp_size": 8, "dp_size": 1, "ep_size": 8},
        "server_args": {
            "tp_size": 8,
            "ep_size": 8,
            "moe_a2a_backend": moe_backend,
            "schedule_policy": "lpm",
        },
    }
    return [
        {
            "schema_version": 1,
            "kind": "performance",
            "subcommand": "bench",
            "label": label,
            "model": "DeepSeek-V3",
            "service_version": revision_ver,
            "round": 1,
            "status": "ok",
            "revision": rev_block,
            "workload": {
                "name": "random-1024-512",
                "dataset": "random",
                "mode": "concurrency",
                "max_concurrency": 16,
                "input_len": 1024,
                "output_len": 512,
                "random_range_ratio": 1.0,
                "cache_ratio": 0.0,
                "num_requests": 32,
                "warmup": 2,
                "flush_cache": False,
                "seed": 42,
            },
            "summary": {
                "total_requests": 32,
                "successful_requests": 32,
                "failed_requests": 0,
                "output_throughput_tps": tps,
                "total_token_throughput_tps": tps * 2.5,
                "request_throughput_rps": tps / 512.0,
            },
            "metrics": {
                "ttft_ms": {"mean": ttft_p95 * 0.7, "p50": ttft_p95 * 0.65, "p95": ttft_p95, "p99": ttft_p95 * 1.1},
                "tpot_ms": {"mean": tpot_p95 * 0.85, "p50": tpot_p95 * 0.85, "p95": tpot_p95, "p99": tpot_p95 * 1.05},
                "itl_ms": {"mean": tpot_p95 * 0.85, "p50": tpot_p95 * 0.85, "p95": tpot_p95, "p99": tpot_p95 * 1.05},
                "e2e_latency_ms": {"mean": 9000.0, "p50": 8800.0, "p95": 11000.0, "p99": 12000.0},
            },
        },
        {
            "schema_version": 1,
            "kind": "eval_dataset",
            "label": label,
            "model": "DeepSeek-V3",
            "service_version": revision_ver,
            "round": 1,
            "status": "ok",
            "passed": True,
            "revision": rev_block,
            "workload": {
                "name": "gsm8k-50",
                "dataset": "gsm8k",
                "num_shots": 5,
                "num_questions": 50,
                "seed": 42,
                "dataset_digest": "sha256:gsm8k50",
                "prompt_template_digest": "sha256:tmpl-gsm8k",
                "sampling": {"temperature": 0.0, "max_tokens": 512},
            },
            "summary": {
                "accuracy": accuracy,
                "wrong_rate": round(1.0 - accuracy, 4),
                "failed_rate": 0.0,
                "truncated_rate": 0.0,
                "total": 50,
            },
            "metrics": {},
            "samples": [
                {"id": "q1", "correct": True, "failed": False},
                {"id": "q2", "correct": accuracy >= 0.9, "failed": False},
            ],
        },
        {
            "schema_version": 1,
            "kind": "badcase",
            "label": label,
            "model": "DeepSeek-V3",
            "service_version": revision_ver,
            "round": 1,
            "status": "ok",
            "passed": badcase_passed,
            "revision": rev_block,
            "workload": {"name": "sglang-regressions"},
            "summary": {
                "total_cases": 2,
                "passed_cases": 2 if badcase_passed else 1,
                "pass_rate": 1.0 if badcase_passed else 0.5,
            },
            "metrics": {},
            "cases": [
                {"case_id": "bc-json-tool", "passed": True, "required": True},
                {"case_id": "bc-repeat-loop", "passed": badcase_passed, "required": True},
            ],
        },
    ]


def test_suite_ingest_compare_trend_and_cli_import_dir(tmp_path: Path):
    server, base = _make_studio_server(
        tmp_path,
        auth_tokens={"execute": "tok-exec", "admin": "tok-admin"},
    )
    opener = _opener_for_url(base)
    auth_hdr = {"Authorization": "Bearer tok-exec"}
    try:
        # 1) Upload baseline via POST /api/ingest kind="suite" with raw schema v1 records
        base_records = _sample_schema_v1_records(
            label="v1-baseline",
            revision_ver="0.5.2-base",
            tps=1800.0,
            ttft_p95=120.0,
            tpot_p95=24.0,
            accuracy=0.92,
            badcase_passed=True,
            moe_backend="standard",
        )
        st, resp_base, _ = _http_req(
            opener,
            f"{base}/api/ingest",
            "POST",
            {"kind": "suite", "records": base_records},
            headers=auth_hdr,
        )
        assert st == 200, resp_base
        base_sid = resp_base["session_id"]
        assert resp_base["job"]["job_type"] == "suite"
        assert resp_base["job"]["status"] == "succeeded"
        assert len(resp_base["runs"]) == 1
        assert len(resp_base["evals"]) == 2

        st, sess_base, _ = _http_req(opener, f"{base}/api/sessions/{base_sid}")
        assert st == 200
        assert sess_base["status"] == "offline"
        assert sess_base["model"] == "DeepSeek-V3"
        assert sess_base["revision"] == "0.5.2-base"
        assert sess_base["server_info"]["server_args"]["moe_a2a_backend"] == "standard"
        assert sess_base["hardware_info"]["gpu_count"] == 8

        # 2) Write candidate results directory on disk & import via `aib monitor --import-dir`
        cand_dir = tmp_path / "results" / "v2-deepep"
        cand_dir.mkdir(parents=True)
        cand_records = _sample_schema_v1_records(
            label="v2-deepep",
            revision_ver="0.5.3-deepep",
            tps=2250.0,
            ttft_p95=98.0,
            tpot_p95=19.5,
            accuracy=0.94,
            badcase_passed=True,
            moe_backend="deepep",
        )
        # Put badcase details into sibling details/ JSONL to verify details loading
        bc_rec = cand_records[2]
        bc_cases = bc_rec.pop("cases")
        (cand_dir / "details").mkdir()
        with (cand_dir / "details" / "bc_details.jsonl").open("w", encoding="utf-8") as fh:
            for item in bc_cases:
                fh.write(json.dumps(item) + "\n")
        bc_rec["details_path"] = "details/bc_details.jsonl"

        with (cand_dir / "suite.jsonl").open("w", encoding="utf-8") as fh:
            for rec in cand_records:
                fh.write(json.dumps(rec) + "\n")

        # Verify build_ingest_payload_from_result_dir directly too
        built = build_ingest_payload_from_result_dir(cand_dir)
        assert built["kind"] == "suite"
        assert len(built["bench_runs"]) == 1
        assert len(built["correctness_runs"]) == 2
        assert len(built["correctness_runs"][1]["cases"]) == 2

        rc = cli_main(
            [
                "monitor",
                "--import-dir",
                str(cand_dir),
                "--server",
                base,
                "--studio-token",
                "tok-exec",
            ]
        )
        assert rc == 0

        st, sess_resp, _ = _http_req(opener, f"{base}/api/sessions")
        assert st == 200
        sessions = sess_resp["sessions"]
        assert len(sessions) == 2
        cand_sess = next(s for s in sessions if s["session_id"] != base_sid)
        cand_sid = cand_sess["session_id"]
        assert cand_sess["revision"] == "0.5.3-deepep"
        assert cand_sess["server_info"]["server_args"]["moe_a2a_backend"] == "deepep"

        # 3) Verify /api/compare matches perf, correctness (dataset + badcase), and SGLang config diff
        st, cmp_data, _ = _http_req(
            opener,
            f"{base}/api/compare?sessions={base_sid},{cand_sid}&max_throughput_drop_pct=5&max_accuracy_drop_pp=1",
        )
        assert st == 200, cmp_data
        assert cmp_data["verdict"] == "pass"
        assert len(cmp_data["matched"]) == 1
        assert cmp_data["matched"][0]["output_throughput_tps"]["delta_pct"] == pytest.approx(25.0, rel=1e-2)
        eval_types = {c["eval_type"] for c in cmp_data["correctness"]}
        assert {"dataset", "badcase"}.issubset(eval_types)
        diff_keys = {d["key"] for d in cmp_data["config_diffs"]}
        assert "moe_a2a_backend" in diff_keys

        # 4) Verify /api/trend returns both versions for optimization tracking
        st, trend, _ = _http_req(
            opener,
            f"{base}/api/trend?sessions={base_sid},{cand_sid}&max_throughput_drop_pct=5",
        )
        assert st == 200
        assert len(trend["versions"]) == 2
        assert trend["verdict"] == "pass"
        assert len(trend["groups"]) >= 1
        assert len(trend["groups"][0]["points"]) == 2
    finally:
        server.stop()


def test_aib_run_report_to_uploads_suite_to_studio(tmp_path: Path, monkeypatch):
    server, base = _make_studio_server(
        tmp_path,
        auth_tokens={"execute": "tok-run-exec"},
    )
    opener = _opener_for_url(base)
    try:
        suite_yaml = tmp_path / "suite.yaml"
        suite_yaml.write_text(
            "model: DeepSeek-V3\n"
            "performance:\n"
            "  - name: random-1024-512\n"
            "    dataset: random\n"
            "    input_len: 1024\n"
            "    output_len: 512\n"
            "    num_requests: 32\n"
            "    max_concurrency: [16]\n",
            encoding="utf-8",
        )
        out_dir = tmp_path / "out_run"

        async def fake_execute_suite(
            suite, *, base_url, label, output_dir, api_key=None, overwrite=False, probe_server=True
        ):
            output_dir.mkdir(parents=True, exist_ok=True)
            recs = _sample_schema_v1_records(
                label=label,
                revision_ver="0.5.3-ci",
                tps=2100.0,
                ttft_p95=105.0,
                tpot_p95=20.0,
                accuracy=0.95,
                badcase_passed=True,
                moe_backend="deepep",
            )
            with (output_dir / "bench.jsonl").open("w", encoding="utf-8") as fh:
                fh.write(json.dumps(recs[0]) + "\n")
            return 0

        monkeypatch.setattr("ai_infra_bench.suite.execute_suite", fake_execute_suite)

        rc = cli_main(
            [
                "run",
                str(suite_yaml),
                "--base-url",
                "http://127.0.0.1:30000",
                "--label",
                "sglang-ci-run",
                "--output-dir",
                str(out_dir),
                "--report-to",
                base,
                "--studio-token",
                "tok-run-exec",
            ]
        )
        assert rc == 0

        st, sess_resp, _ = _http_req(opener, f"{base}/api/sessions")
        assert st == 200
        assert len(sess_resp["sessions"]) == 1
        assert sess_resp["sessions"][0]["model"] == "DeepSeek-V3"
        assert sess_resp["sessions"][0]["bench_count"] == 1
    finally:
        server.stop()


def test_convert_schema_v1_handles_eval_logits_and_hidden_states():
    converted = convert_schema_v1_records_to_ingest_items(
        [
            {
                "kind": "eval_logits",
                "model": "Qwen3-32B",
                "service_version": "0.5.3",
                "label": "qwen3-think",
                "status": "ok",
                "passed": True,
                "workload": {"name": "logits-check", "reference_mode": "live", "atol": 0.05},
                "summary": {"token_match_rate": 1.0, "max_abs_diff": 0.004},
                "comparisons": [{"max_abs_diff": 0.004, "positions": [{"pos": 0, "match": True}]}],
            },
            {
                "kind": "eval_hidden_states",
                "model": "Qwen3-32B",
                "service_version": "0.5.3",
                "label": "qwen3-think",
                "status": "ok",
                "passed": True,
                "workload": {"name": "hs-check"},
                "summary": {"close_ratio": 1.0, "min_cosine_similarity": 0.9998},
            },
        ]
    )
    assert converted["model"] == "Qwen3-32B"
    assert converted["revision"] == "0.5.3"
    assert len(converted["correctness_runs"]) == 2
    assert converted["correctness_runs"][0]["eval_type"] == "logits"
    assert converted["correctness_runs"][0]["correct_rate"] == pytest.approx(1.0)
    assert len(converted["correctness_runs"][0]["cases"]) == 1
    assert converted["correctness_runs"][1]["eval_type"] == "hidden_states"
    assert converted["correctness_runs"][1]["correct_rate"] == pytest.approx(1.0)
