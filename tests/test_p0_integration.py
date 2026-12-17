"""P0 Stage Integration Gate tests (A01 + A02 + A03 + A04 + Studio Parity)."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ai_infra_bench.badcase.flaky import count_faults_by_type
from ai_infra_bench.compare import compare
from ai_infra_bench.compare_html import render_comparison_html
from ai_infra_bench.monitor.config import create_runtime_layout, write_runtime_config
from ai_infra_bench.monitor.registry_server import RegistryServer, _opener_for_url
from ai_infra_bench.monitor.shell import TargetRegistry
from ai_infra_bench.monitor.storage import PlatformStore
from ai_infra_bench.result import load_results
from ai_infra_bench.specialty.generators import (
    A04_COMPATIBLE_GROUPS,
    ISOLATED_ONLY_GROUPS,
)
from ai_infra_bench.stress.runner import StressRunConfig, execute_stress_run
from ai_infra_bench.suite import execute_suite, load_and_validate_suite


class _P0DualModeServer:
    """Thread-safe local mock server supporting baseline stop + load-triggered probe fault."""

    def __init__(self, *, mode: str = "baseline") -> None:
        self.mode = mode  # "baseline" | "cand_p0_break" | "cand_load_bug" | "all_pass"
        self._lock = threading.Lock()
        self.active_bg = 0
        self.total_received = 0
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "_P0DualModeServer":
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop()

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5)

    def _make_handler(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send(self, code: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/get_server_info":
                    self._send(200, {"version": "0.4.6", "server_args": {"tp_size": 4}})
                    return
                if self.path == "/v1/models":
                    self._send(200, {"data": [{"id": "demo-model"}]})
                    return
                self._send(404, {"error": "not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw.decode("utf-8"))
                msgs = body.get("messages") or []
                content = str(
                    msgs[0].get("content") if msgs else body.get("prompt") or ""
                )
                is_probe = "[PROBE-" in content

                with outer._lock:
                    outer.total_received += 1
                    if not is_probe:
                        outer.active_bg += 1
                    bg_now = outer.active_bg

                try:
                    if not is_probe:
                        time.sleep(0.05)
                    mode = outer.mode
                    if "[PROBE-P0]" in content:
                        if mode == "cand_p0_break":
                            ans = "WRONG_P0"
                        elif mode == "cand_load_bug" and bg_now >= 4:
                            ans = "LOAD_CORRUPTED"
                        else:
                            ans = "YES"
                    elif "[PROBE-P1]" in content:
                        ans = "BAD_P1" if mode == "baseline" else "OK"
                    else:
                        ans = "background completion text"
                    if body.get("stream"):
                        chunk = json.dumps(
                            {
                                "id": "cmpl-p0",
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"role": "assistant", "content": ans},
                                        "finish_reason": "stop",
                                    }
                                ],
                                "usage": {"prompt_tokens": 8, "completion_tokens": 4},
                            }
                        )
                        sse = f"data: {chunk}\n\ndata: [DONE]\n\n".encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Content-Length", str(len(sse)))
                        self.end_headers()
                        self.wfile.write(sse)
                        return
                    self._send(
                        200,
                        {
                            "id": "cmpl-p0",
                            "choices": [
                                {
                                    "message": {"role": "assistant", "content": ans},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 8, "completion_tokens": 4},
                        },
                    )
                finally:
                    if not is_probe:
                        with outer._lock:
                            outer.active_bg -= 1

        return Handler


def test_p0_end_to_end_cli_studio_parity_and_under_load_regression(
    tmp_path: Path,
) -> None:
    assert "long_context_boundary" in A04_COMPATIBLE_GROUPS
    assert "cancel_recovery" in ISOLATED_ONLY_GROUPS

    cases_yaml = tmp_path / "p0_cases.yaml"
    cases_yaml.write_text(
        """version: 1
required_priorities: [P0]
cases:
  - case_id: p0-gate
    priority: P0
    payload:
      messages: [{role: user, content: "[PROBE-P0] check"}]
      temperature: 0
    assert:
      exact: "YES"
  - case_id: p1-opt
    priority: P1
    payload:
      messages: [{role: user, content: "[PROBE-P1] check"}]
      temperature: 0
    assert:
      exact: "OK"
""",
        encoding="utf-8",
    )
    suite_yaml = tmp_path / "suite.yaml"
    suite_yaml.write_text(
        """model: demo-model
correctness:
  - badcases:
      name: p0-reg
      path: ./p0_cases.yaml
      required_priorities: [P0]
""",
        encoding="utf-8",
    )

    # 1. Start baseline server, execute CLI suite & Studio job, then STOP baseline server completely!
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
    store = PlatformStore(tmp_path / "studio.db", artifacts_dir=tmp_path / "artifacts")
    server = RegistryServer(registry, "127.0.0.1", 0, store=store)
    server.start()
    studio_base = f"http://127.0.0.1:{server.port}"
    opener = _opener_for_url(studio_base)

    def req(
        method: str, path: str, body: dict[str, Any] | None = None
    ) -> tuple[int, Any]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        r = urllib.request.Request(
            f"{studio_base}{path}", data=data, headers=headers, method=method
        )
        try:
            with opener.open(r, timeout=5) as resp:
                raw = resp.read().decode("utf-8")
                return resp.status, json.loads(raw) if raw.startswith("{") else raw
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def wait_job(job_id: str) -> dict[str, Any]:
        deadline = time.time() + 15.0
        while time.time() < deadline:
            _, j = req("GET", f"/api/jobs/{job_id}")
            if j["status"] in {"succeeded", "failed", "canceled", "cancelled"}:
                return j
            time.sleep(0.05)
        raise AssertionError(f"job {job_id} timed out")

    cli_base_dir = tmp_path / "cli_base"
    try:
        # Import YAML suite into Studio (custom_checker blocked; ISOLATED_ONLY_GROUPS inside stress blocked)
        st, imported = req(
            "POST",
            "/api/badcases",
            {"name": "p0-reg", "badcase_yaml": cases_yaml.read_text(encoding="utf-8")},
        )
        assert st == 201
        suite_id = imported["suite_id"]

        st_iso, err_iso = req(
            "POST",
            "/api/jobs",
            {
                "job_type": "stress",
                "validate_only": True,
                "params": {
                    "suite_id": suite_id,
                    "specialty_groups": ["cancel_recovery"],
                    "max_concurrency": [1],
                    "duration_s": 0.5,
                    "probe_interval_s": 0.2,
                },
            },
        )
        assert st_iso == 400
        assert err_iso["code"] == "invalid_param"

        with _P0DualModeServer(mode="baseline") as base_srv:
            suite = load_and_validate_suite(suite_yaml)
            asyncio.run(
                execute_suite(
                    suite,
                    base_url=base_srv.base_url,
                    label="baseline",
                    output_dir=cli_base_dir,
                )
            )
            _, s_base = req(
                "POST",
                "/api/sessions",
                {
                    "name": "base-v1",
                    "base_url": base_srv.base_url,
                    "model": "demo-model",
                    "revision": "v1",
                },
            )
            _, jb = req(
                "POST",
                "/api/jobs",
                {
                    "job_type": "badcase",
                    "session_id": s_base["session_id"],
                    "params": {"suite_id": suite_id},
                },
            )
            assert wait_job(jb["job_id"])["status"] == "succeeded"

        # Baseline server is now STOPPED! Offline compare & Studio compare still inspect saved evidence.
        cli_cand_fail_dir = tmp_path / "cli_cand_fail"
        cli_cand_ok_dir = tmp_path / "cli_cand_ok"
        with _P0DualModeServer(mode="cand_p0_break") as cand_srv:
            asyncio.run(
                execute_suite(
                    suite,
                    base_url=cand_srv.base_url,
                    label="candidate",
                    output_dir=cli_cand_fail_dir,
                )
            )
            _, s_cand_fail = req(
                "POST",
                "/api/sessions",
                {
                    "name": "cand-v2-fail",
                    "base_url": cand_srv.base_url,
                    "model": "demo-model",
                    "revision": "v2",
                    "force_new": True,
                },
            )
            _, jc_fail = req(
                "POST",
                "/api/jobs",
                {
                    "job_type": "badcase",
                    "session_id": s_cand_fail["session_id"],
                    "params": {"suite_id": suite_id},
                },
            )
            jc_fail_done = wait_job(jc_fail["job_id"])
            assert jc_fail_done["status"] == "succeeded"

            # Gate 1 parity: CLI vs Studio both return exit_code 1 (50% -> 50%, candidate broke P0)
            cli_cmp1 = compare(
                load_results(cli_base_dir), load_results(cli_cand_fail_dir)
            )
            _, stu_cmp1 = req(
                "GET",
                f"/api/compare?sessions={s_base['session_id']},{s_cand_fail['session_id']}",
            )
            assert cli_cmp1["exit_code"] == stu_cmp1["exit_code"] == 1
            assert cli_cmp1["passed"] is False and stu_cmp1["passed"] is False
            assert "p0-gate" in render_comparison_html(cli_cmp1)

            # Gate 2 parity: delete candidate artifact/row -> CLI & Studio both return exit_code 2
            cand_jsonl = next((cli_cand_fail_dir / "details").rglob("cases.jsonl"))
            saved_rows = cand_jsonl.read_text(encoding="utf-8")
            cand_jsonl.write_text("", encoding="utf-8")
            cli_cmp2 = compare(
                load_results(cli_base_dir), load_results(cli_cand_fail_dir)
            )
            assert cli_cmp2["exit_code"] == 2
            cand_jsonl.write_text(saved_rows, encoding="utf-8")

            jc_eval_id = jc_fail_done["eval_ids"][0]
            (server.store.artifacts_dir / f"{jc_eval_id}.jsonl").unlink()
            _, stu_cmp2 = req(
                "GET",
                f"/api/compare?sessions={s_base['session_id']},{s_cand_fail['session_id']}",
            )
            assert stu_cmp2["exit_code"] == 2

            # Gate 0: all_pass mode -> CLI & Studio both pass (exit 0)
            cand_srv.mode = "all_pass"
            asyncio.run(
                execute_suite(
                    suite,
                    base_url=cand_srv.base_url,
                    label="candidate",
                    output_dir=cli_cand_ok_dir,
                )
            )
            _, s_cand_ok = req(
                "POST",
                "/api/sessions",
                {
                    "name": "cand-v3-ok",
                    "base_url": cand_srv.base_url,
                    "model": "demo-model",
                    "revision": "v3",
                    "force_new": True,
                },
            )
            _, jc_ok = req(
                "POST",
                "/api/jobs",
                {
                    "job_type": "badcase",
                    "session_id": s_cand_ok["session_id"],
                    "params": {"suite_id": suite_id},
                },
            )
            assert wait_job(jc_ok["job_id"])["status"] == "succeeded"
            assert (
                compare(load_results(cli_base_dir), load_results(cli_cand_ok_dir))[
                    "exit_code"
                ]
                == 0
            )
            _, stu_cmp0 = req(
                "GET",
                f"/api/compare?sessions={s_base['session_id']},{s_cand_ok['session_id']}",
            )
            assert stu_cmp0["exit_code"] == 0

            # Stress under-load-only regression (`c=1` pass, `c=8` fail when `bg_inflight >= 4`)
            cand_srv.mode = "cand_load_bug"
            stress_cfg = StressRunConfig(
                base_url=cand_srv.base_url,
                workload_requests=[
                    {
                        "messages": [{"role": "user", "content": "bg load item"}],
                        "max_tokens": 4,
                        "temperature": 0,
                    }
                ],
                cases_path=cases_yaml,
                max_concurrency=[1, 8],
                duration_s=0.45,
                probe_interval_s=0.12,
                probe_concurrency=1,
                warmup_requests=1,
                result_dir=tmp_path / "p0_stress_cli",
            )
            stress_res = asyncio.run(execute_stress_run(stress_cfg))
            assert stress_res["exit_code"] == 1
            assert (
                stress_res["tiers"][0]["probe_metrics"]["fault_counts"]["denominators"][
                    "assertion_failed_attempts"
                ]
                == 0
            )
            assert (
                stress_res["tiers"][1]["probe_metrics"]["fault_counts"]["denominators"][
                    "assertion_failed_attempts"
                ]
                > 0
            )
            # Direct A03 aggregator verification over probe details
            probe_rows = [
                json.loads(line)
                for line in (tmp_path / "p0_stress_cli" / "details" / "probes.jsonl")
                .read_text()
                .splitlines()
                if line.strip()
            ]
            fault_counts = count_faults_by_type(probe_rows)
            assert fault_counts["denominators"]["assertion_failed_attempts"] > 0

            # Studio coordinated stress job runs cleanly against mock endpoint
            _, s_stress = req(
                "POST",
                "/api/sessions",
                {
                    "name": "cand-stress",
                    "base_url": cand_srv.base_url,
                    "model": "demo-model",
                    "revision": "v4",
                    "force_new": True,
                },
            )
            _, js = req(
                "POST",
                "/api/jobs",
                {
                    "job_type": "stress",
                    "session_id": s_stress["session_id"],
                    "params": {
                        "suite_id": suite_id,
                        "max_concurrency": [1, 8],
                        "duration_s": 0.4,
                        "probe_interval_s": 0.12,
                        "workload_requests": [
                            {
                                "messages": [
                                    {"role": "user", "content": "bg load item"}
                                ],
                                "max_tokens": 4,
                                "temperature": 0,
                            }
                        ],
                    },
                },
            )
            js_done = wait_job(js["job_id"])
            assert js_done["status"] == "succeeded"
            assert js_done["result_passed"] is False
    finally:
        server.stop()
