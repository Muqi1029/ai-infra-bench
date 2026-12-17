"""Tests for Task A10 (aib bisect automated regression localization)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest
import yaml

from ai_infra_bench.bisect.cli import main as bisect_main
from ai_infra_bench.bisect.runner import BisectConfig, BisectConfigError, run_bisect
from ai_infra_bench.result import SCHEMA_VERSION, write_result_records


def _perf_rec(
    *,
    label: str,
    output_tps: float = 100.0,
    ttft_p95: float = 10.0,
    tpot_p95: float = 5.0,
    latency_p95: float = 100.0,
    failed_requests: int = 0,
    num_requests: int = 24,
    status: str = "ok",
    round_num: int = 1,
) -> Dict[str, Any]:
    failure_rate = failed_requests / num_requests if num_requests else 0.0
    return {
        "schema_version": SCHEMA_VERSION,
        "aib_version": "0.1.0",
        "service_version": label,
        "timestamp": "2026-12-17T06:00:00Z",
        "label": label,
        "kind": "performance",
        "model": "demo-model",
        "revision": {
            "service_version": label,
            "engine": "sglang",
            "hardware": "H100",
            "quantization": "bf16",
            "parallel": {"tp_size": 1},
            "server_args": {},
        },
        "workload": {
            "name": "short",
            "mode": "concurrency",
            "dataset": "random",
            "input_len": 128,
            "output_len": 16,
            "random_range_ratio": 1.0,
            "cache_ratio": 0.0,
            "num_requests": num_requests,
            "max_concurrency": 4,
            "request_rate": None,
            "burstiness": None,
            "seed": 42,
            "payload_digest": None,
            "sampling": {},
            "override_payload_digest": None,
            "warmup": {"enabled": False, "mode": "once", "requested": 0},
            "flush_cache": {"enabled": False},
            "goodput_slo_ms": None,
        },
        "round": round_num,
        "status": status,
        "passed": None,
        "summary": {
            "total_requests": num_requests,
            "successful_requests": num_requests - failed_requests,
            "failed_requests": failed_requests,
            "truncated_requests": 0,
            "failure_rate": failure_rate,
            "duration_s": 1.0,
            "request_throughput_rps": float(num_requests),
            "input_throughput_tps": output_tps * 2.0,
            "output_throughput_tps": output_tps,
            "total_token_throughput_tps": output_tps * 3.0,
            "request_goodput_rps": None,
            "request_goodput_rate": None,
        },
        "metrics": {
            "ttft_ms": {
                "mean": ttft_p95 * 0.8,
                "p50": ttft_p95 * 0.7,
                "p95": ttft_p95,
                "p99": ttft_p95 * 1.1,
            },
            "tpot_ms": {
                "mean": tpot_p95 * 0.8,
                "p50": tpot_p95 * 0.7,
                "p95": tpot_p95,
                "p99": tpot_p95 * 1.1,
            },
            "itl_ms": {
                "mean": tpot_p95 * 0.8,
                "p50": tpot_p95 * 0.7,
                "p95": tpot_p95,
                "p99": tpot_p95 * 1.1,
            },
            "latency_ms": {
                "mean": latency_p95 * 0.8,
                "p50": latency_p95 * 0.7,
                "p95": latency_p95,
                "p99": latency_p95 * 1.1,
            },
        },
        "legacy": False,
    }


def _dataset_rec(
    *,
    label: str,
    wrong_sample_indices: set[int] | None = None,
    num_questions: int = 10,
) -> Dict[str, Any]:
    wrong_set = wrong_sample_indices or set()
    samples = []
    for i in range(num_questions):
        is_right = i not in wrong_set
        samples.append(
            {
                "sample_id": f"gsm8k:{i}",
                "index": i,
                "round": 1,
                "status": "correct" if is_right else "wrong",
                "is_right": is_right,
                "is_failed": False,
                "is_truncated": False,
                "finish_reason": "stop",
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "reasoning_tokens": 0,
            }
        )
    correct_cnt = num_questions - len(wrong_set)
    return {
        "schema_version": SCHEMA_VERSION,
        "aib_version": "0.1.0",
        "service_version": label,
        "timestamp": "2026-12-17T06:00:00Z",
        "label": label,
        "kind": "eval_dataset",
        "model": "demo-model",
        "revision": {"service_version": label, "parallel": {}, "server_args": {}},
        "workload": {
            "name": "gsm8k",
            "dataset": "gsm8k",
            "dataset_version": "sha256:fixed",
            "num_shots": 0,
            "num_questions": num_questions,
            "prompt_template_digest": "sha256:tpl",
            "sampling": {},
            "max_concurrency": 4,
            "seed": 42,
        },
        "round": 1,
        "status": "ok",
        "passed": None,
        "summary": {
            "total_requests": num_questions,
            "successful_requests": num_questions,
            "failed_requests": 0,
            "correct_count": correct_cnt,
            "wrong_count": len(wrong_set),
            "truncated_requests": 0,
            "accuracy": correct_cnt / num_questions,
            "wrong_rate": len(wrong_set) / num_questions,
            "failed_rate": 0.0,
            "truncated_rate": 0.0,
        },
        "metrics": {},
        "samples": samples,
        "legacy": False,
    }


def _write_offline_manifest(
    tmp_path: Path,
    tps_list: List[float | None],
    *,
    filename: str = "versions.yaml",
) -> Path:
    res_dir = tmp_path / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    versions = []
    for idx, tps in enumerate(tps_list):
        vid = f"v{idx + 1}"
        rpath = res_dir / f"{vid}.jsonl"
        if tps is not None:
            write_result_records(rpath, [_perf_rec(label=vid, output_tps=tps)])
        versions.append({"id": vid, "result_path": str(rpath)})
    manifest = tmp_path / filename
    manifest.write_text(
        yaml.safe_dump({"versions": versions}, sort_keys=False), encoding="utf-8"
    )
    return manifest


def test_bisect_cli_help_is_lazy():
    script = """
import sys
BLOCKED = {'torch', 'transformers', 'datasets', 'aiohttp', 'numpy', 'requests'}
class BlockHeavy:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in BLOCKED:
            raise AssertionError('unexpected heavy import: ' + fullname)
sys.meta_path.insert(0, BlockHeavy())
from ai_infra_bench.bisect.cli import main
rc = main(['--help'])
assert rc == 0
"""
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
    assert "aib bisect" in proc.stdout


def test_bisect_8_offline_results_isolates_index_4(tmp_path: Path, capsys):
    # First 4 pass (>= 95 tps vs 100), last 4 fail (< 95 tps) -> index 4 (v5)
    manifest = _write_offline_manifest(
        tmp_path, [100.0, 99.0, 98.0, 97.0, 85.0, 84.0, 83.0, 82.0]
    )
    out_json = tmp_path / "bisect.json"
    rc = bisect_main(
        [
            str(manifest),
            "--max-throughput-drop-pct",
            "5",
            "--format",
            "json",
            "-o",
            str(out_json),
        ]
    )
    assert rc == 1
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data == json.loads(out_json.read_text(encoding="utf-8"))
    assert data["status"] == "complete"
    assert data["verdict"] == "isolated"
    assert data["passed"] is False
    assert data["exit_code"] == 1
    assert data["last_known_good"]["index"] == 3
    assert data["last_known_good"]["id"] == "v4"
    assert data["first_confirmed_bad"]["index"] == 4
    assert data["first_confirmed_bad"]["id"] == "v5"
    assert data["probe_order"] == [0, 7, 3, 5, 4]
    assert data["total_probes_executed"] == 5
    assert (
        "Monotonic" in data["assumption"] or "monotonic" in data["assumption"].lower()
    )
    for step in data["probe_history"]:
        assert step["evidence_paths"]
        assert step["independent_trials"] == 1


def test_bisect_offline_repeats_verify_calculation_only(tmp_path: Path):
    manifest = _write_offline_manifest(
        tmp_path, [100.0, 99.0, 98.0, 97.0, 85.0, 84.0, 83.0, 82.0]
    )
    res = run_bisect(
        BisectConfig(
            manifest_path=manifest,
            repeats=4,
            rules={"max_throughput_drop_pct": 5.0},
        )
    )
    assert res["exit_code"] == 1
    for step in res["probe_history"]:
        assert step["independent_trials"] == 1
        assert step["calculation_reverified"] is True


def test_bisect_git_mode_worktree_isolation_and_dirty_repo(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()

    def _git(*args: str) -> str:
        p = subprocess.run(
            ["git", "-C", str(repo), *args],
            check=True,
            capture_output=True,
            text=True,
        )
        return p.stdout.strip()

    _git("init")
    _git("checkout", "-b", "main")
    _git("config", "user.name", "Test User")
    _git("config", "user.email", "test@example.com")

    commits: List[str] = []
    # 6 commits: indices 0..2 good, indices 3..5 regressed (accuracy drop)
    for idx in range(6):
        state = "good" if idx < 3 else "bad"
        (repo / "mode.txt").write_text(f"{state}\ncommit={idx}\n", encoding="utf-8")
        _git("add", "mode.txt")
        _git("commit", "-m", f"commit {idx} ({state})")
        commits.append(_git("rev-parse", "HEAD"))

    # Add uncommitted dirty edit AND untracked file on main branch
    (repo / "mode.txt").write_text("DIRTY_LOCAL_EDIT\n", encoding="utf-8")
    (repo / "untracked.txt").write_text("keep-me\n", encoding="utf-8")

    # Small synthetic gsm8k dataset + suite YAML (CPU-only, deterministic)
    ds_path = tmp_path / "gsm8k.jsonl"
    rows = [
        {"question": f"Q{i}: what is {i} + 1?", "answer": f"#### {i + 1}"}
        for i in range(6)
    ]
    ds_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    suite_path = tmp_path / "suite.yaml"
    suite_path.write_text(
        yaml.safe_dump(
            {
                "model": "demo-model",
                "seed": 42,
                "repeat": 1,
                "correctness": [
                    {
                        "name": "gsm8k_check",
                        "dataset": "gsm8k",
                        "dataset_path": str(ds_path),
                        "num_shots": 0,
                        "num_questions": 6,
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    # Explicit prepare script that reads mode.txt from the isolated worktree
    launcher = tmp_path / "mock_prepare.py"
    launcher.write_text(
        """
import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--commit", required=True)
parser.add_argument("--worktree", required=True)
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--host", default="127.0.0.1")
args = parser.parse_args()

mode = (Path(args.worktree) / "mode.txt").read_text(encoding="utf-8").splitlines()[0].strip()

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):
        return
    def _send(self, code, obj):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
    def do_GET(self):
        if self.path == "/v1/models":
            self._send(200, {"data": [{"id": "demo-model"}]})
        elif self.path == "/version":
            self._send(200, {"version": args.commit[:8], "mode": mode})
        else:
            self.send_response(404)
            self.end_headers()
    def do_POST(self):
        ln = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln else {}
        msgs = body.get("messages") or []
        txt = msgs[-1]["content"] if msgs else body.get("prompt", "")
        m = re.search(r"what is (\\d+) \\+ 1", str(txt))
        ans = str(int(m.group(1)) + 1) if m else "0"
        if mode == "bad":
            ans = "9999"
        content = f"#### {ans}"
        self._send(200, {
            "id": "cmpl-1",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
        })

ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
""",
        encoding="utf-8",
    )

    workdir = tmp_path / "bisect_work"
    res = run_bisect(
        BisectConfig(
            repo=repo,
            good_ref=commits[0],
            bad_ref=commits[-1],
            prepare_script=launcher,
            first_parent=True,
            suite_path=suite_path,
            seed=42,
            startup_timeout=15.0,
            workdir=workdir,
            rules={"max_accuracy_drop_pp": 10.0},
        )
    )
    assert res["exit_code"] == 1
    assert res["status"] == "complete"
    assert res["verdict"] == "isolated"
    assert res["first_confirmed_bad"]["index"] == 3
    assert res["first_confirmed_bad"]["id"] == commits[3]
    assert res["last_known_good"]["index"] == 2
    assert res["git"]["history_mode"] == "first_parent"
    assert res["git"]["commits"] == commits

    # Verify worktrees and child processes cleaned up
    assert res["cleanup_records"]
    for c in res["cleanup_records"]:
        assert c["worktree_removed"] is True
        assert c["process_terminated"] is True
    wt_list = _git("worktree", "list", "--porcelain")
    assert wt_list.count("worktree ") == 1

    # Main repo branch & dirty working tree remain untouched
    assert _git("rev-parse", "--abbrev-ref", "HEAD") == "main"
    assert (repo / "mode.txt").read_text(encoding="utf-8") == "DIRTY_LOCAL_EDIT\n"
    assert (repo / "untracked.txt").read_text(encoding="utf-8") == "keep-me\n"


def test_bisect_missing_fourth_version_preserves_candidate_interval(tmp_path: Path):
    # index 3 (4th version) has missing result file
    manifest = _write_offline_manifest(
        tmp_path, [100.0, 99.0, 98.0, None, 85.0, 84.0, 83.0, 82.0]
    )
    res = run_bisect(
        BisectConfig(
            manifest_path=manifest,
            rules={"max_throughput_drop_pct": 5.0},
        )
    )
    assert res["exit_code"] == 2
    assert res["status"] == "incomplete"
    assert res["passed"] is None
    assert res["last_known_good"]["index"] == 2
    assert res["first_confirmed_bad"]["index"] == 4
    assert res["uncertain_indices"] == [3]
    assert res["remaining_candidate_range"]["start_index"] == 3
    assert res["remaining_candidate_range"]["end_index"] == 4


def test_bisect_conflicting_repeats_marked_uncertain(tmp_path: Path):
    # Live mock server for idx=1 alternates pass/fail across trials 1 and 2
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    state_file = tmp_path / "calls.txt"

    def _start_mock(mode: str) -> tuple[ThreadingHTTPServer, str]:
        counter = {"n": 0}
        lock = threading.Lock()

        class H(BaseHTTPRequestHandler):
            def log_message(self, fmt, *a):
                return

            def _send(self, code, obj):
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/v1/models":
                    self._send(200, {"data": [{"id": "demo-model"}]})
                elif self.path == "/version":
                    self._send(200, {"version": mode})
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                ln = int(self.headers.get("Content-Length") or 0)
                if ln:
                    self.rfile.read(ln)
                with lock:
                    counter["n"] += 1
                    idx = counter["n"]
                if mode == "good":
                    ans = "#### 2"
                elif mode == "bad":
                    ans = "#### 999"
                else:
                    # 2 requests per trial (2 questions): trial 1 (calls 1..2) right, trial 2 (calls 3..4) wrong
                    ans = "#### 2" if idx <= 2 else "#### 999"
                    with state_file.open("a", encoding="utf-8") as f:
                        f.write(f"{idx}:{ans}\n")
                self._send(
                    200,
                    {
                        "id": f"c-{idx}",
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": ans},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 5,
                            "completion_tokens": 3,
                            "total_tokens": 8,
                        },
                    },
                )

        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv, f"http://127.0.0.1:{srv.server_address[1]}"

    ds_path = tmp_path / "ds.jsonl"
    ds_path.write_text(
        json.dumps({"question": "1+1?", "answer": "#### 2"})
        + "\n"
        + json.dumps({"question": "1+1?", "answer": "#### 2"})
        + "\n",
        encoding="utf-8",
    )
    suite_path = tmp_path / "suite.yaml"
    suite_path.write_text(
        yaml.safe_dump(
            {
                "model": "demo-model",
                "seed": 42,
                "repeat": 1,
                "correctness": [
                    {
                        "name": "gsm8k_flaky",
                        "dataset": "gsm8k",
                        "dataset_path": str(ds_path),
                        "num_shots": 0,
                        "num_questions": 2,
                        "max_concurrency": 1,
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    s0, u0 = _start_mock("good")
    s1, u1 = _start_mock("flaky")
    s2, u2 = _start_mock("bad")
    try:
        manifest = tmp_path / "versions.yaml"
        manifest.write_text(
            yaml.safe_dump(
                {
                    "versions": [
                        {"id": "v0", "base_url": u0},
                        {"id": "v1", "base_url": u1},
                        {"id": "v2", "base_url": u2},
                    ]
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        res = run_bisect(
            BisectConfig(
                manifest_path=manifest,
                suite_path=suite_path,
                repeats=2,
                workdir=tmp_path / "work",
                rules={"max_accuracy_drop_pp": 10.0},
            )
        )
    finally:
        s0.shutdown()
        s1.shutdown()
        s2.shutdown()

    assert res["exit_code"] == 2
    assert res["status"] == "incomplete"
    assert res["passed"] is None
    assert res["last_known_good"]["index"] == 0
    assert res["first_confirmed_bad"]["index"] == 2
    assert res["uncertain_indices"] == [1]
    p1 = [p for p in res["probe_history"] if p["index"] == 1][0]
    assert p1["outcome"] == "uncertain"
    assert [t["outcome"] for t in p1["trials"]] == ["pass", "fail"]


def test_bisect_non_monotonic_failure_then_recovery_fallback_linear_scan(
    tmp_path: Path,
):
    # Scenario A (prefix mode): [P, P, F, P, F, F, F, F] -> binary search probes 0, 7, 3(P), 5(F), 4(F);
    # prefix verification probes 1(P), 2(F) -> observes fail@2 < pass@3 ->
    # switches to fallback_linear_scan and isolates earliest failure index 2!
    manifest_a = _write_offline_manifest(
        tmp_path / "case_a",
        [100.0, 99.0, 80.0, 98.0, 80.0, 80.0, 80.0, 80.0],
    )
    res_a = run_bisect(
        BisectConfig(
            manifest_path=manifest_a,
            verify_mode="prefix",
            rules={"max_throughput_drop_pct": 5.0},
        )
    )
    assert res_a["exit_code"] == 1
    assert res_a["non_monotonic_detected"] is True
    assert res_a["search_strategy"] == "fallback_linear_scan"
    assert res_a["first_confirmed_bad"]["index"] == 2
    assert res_a["last_known_good"]["index"] == 1
    assert res_a["non_monotonic_evidence"][0]["fail_index"] == 2
    assert res_a["non_monotonic_evidence"][0]["recovered_index"] == 3

    # Scenario B (prefix mode, earliest at idx=1): [P, F, P, P, P, F, F, F] -> finds fail@1 after pass@3 ->
    # triggers fallback_linear_scan and isolates earliest failure index 1!
    manifest_b = _write_offline_manifest(
        tmp_path / "case_b",
        [100.0, 80.0, 99.0, 99.0, 99.0, 80.0, 80.0, 80.0],
    )
    res_b = run_bisect(
        BisectConfig(
            manifest_path=manifest_b,
            verify_mode="prefix",
            rules={"max_throughput_drop_pct": 5.0},
        )
    )
    assert res_b["exit_code"] == 1
    assert res_b["non_monotonic_detected"] is True
    assert res_b["search_strategy"] == "fallback_linear_scan"
    assert res_b["first_confirmed_bad"]["index"] == 1
    assert res_b["last_known_good"]["index"] == 0

    # Scenario C (auto mode): if a checkpoint/run observes fail@2 and pass@4, auto mode immediately
    # switches to fallback_linear_scan and verifies index 1 linearly.
    manifest_c = _write_offline_manifest(
        tmp_path / "case_c",
        [100.0, 99.0, 80.0, 98.0, 97.0, 80.0, 80.0, 80.0],
    )
    ckpt_c = tmp_path / "case_c" / "ckpt.json"
    # Seed checkpoint via prefix run cancelled after probing 0, 7, 3, 5, 4, 1, 2 -> test auto resume
    # Actually seed initial run via max_probes=2 then resume with pre-recorded fail@2 & pass@4
    r_init = run_bisect(
        BisectConfig(
            manifest_path=manifest_c,
            verify_mode="auto",
            checkpoint_path=ckpt_c,
            max_probes=2,
            rules={"max_throughput_drop_pct": 5.0},
        )
    )
    assert r_init["exit_code"] == 2
    ckpt_data = json.loads(ckpt_c.read_text(encoding="utf-8"))
    ckpt_data["outcomes"]["2"] = {
        "step": 3,
        "index": 2,
        "id": "v3",
        "label": "v3",
        "role": "bisect",
        "outcome": "fail",
        "exit_code": 1,
        "independent_trials": 1,
        "calculation_reverified": False,
        "evidence_paths": [],
        "failed_rules": ["max_throughput_drop_pct"],
        "reason": "seeded fail",
        "trials": [],
    }
    ckpt_data["outcomes"]["4"] = {
        "step": 4,
        "index": 4,
        "id": "v5",
        "label": "v5",
        "role": "bisect",
        "outcome": "pass",
        "exit_code": 0,
        "independent_trials": 1,
        "calculation_reverified": False,
        "evidence_paths": [],
        "failed_rules": [],
        "reason": "seeded pass",
        "trials": [],
    }
    ckpt_c.write_text(json.dumps(ckpt_data), encoding="utf-8")
    res_c = run_bisect(
        BisectConfig(
            manifest_path=manifest_c,
            verify_mode="auto",
            checkpoint_path=ckpt_c,
            resume=True,
            rules={"max_throughput_drop_pct": 5.0},
        )
    )
    assert res_c["exit_code"] == 1
    assert res_c["non_monotonic_detected"] is True
    assert res_c["search_strategy"] == "fallback_linear_scan"
    assert res_c["first_confirmed_bad"]["index"] == 2
    assert res_c["last_known_good"]["index"] == 1


def test_bisect_startup_timeout_cleans_up_and_preserves_reason(tmp_path: Path):
    res_dir = tmp_path / "res"
    res_dir.mkdir()
    v0 = res_dir / "v0.jsonl"
    v2 = res_dir / "v2.jsonl"
    write_result_records(v0, [_perf_rec(label="v0", output_tps=100.0)])
    write_result_records(v2, [_perf_rec(label="v2", output_tps=70.0)])

    hang_script = tmp_path / "hang.py"
    hang_script.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")

    suite_path = tmp_path / "suite.yaml"
    suite_path.write_text(
        yaml.safe_dump(
            {
                "model": "demo-model",
                "performance": [{"name": "short", "num_requests": 2}],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    manifest = tmp_path / "versions.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "versions": [
                    {"id": "v0", "result_path": str(v0)},
                    {"id": "v1", "service_cmd": [sys.executable, str(hang_script)]},
                    {"id": "v2", "result_path": str(v2)},
                ]
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    res = run_bisect(
        BisectConfig(
            manifest_path=manifest,
            suite_path=suite_path,
            startup_timeout=0.35,
            workdir=tmp_path / "work",
            rules={"max_throughput_drop_pct": 5.0},
        )
    )
    assert res["exit_code"] == 2
    assert res["status"] == "incomplete"
    assert res["uncertain_indices"] == [1]
    assert res["last_known_good"]["index"] == 0
    assert res["first_confirmed_bad"]["index"] == 2
    p1 = [p for p in res["probe_history"] if p["index"] == 1][0]
    assert p1["outcome"] == "timeout"
    assert "timeout" in p1["reason"].lower()
    assert len(res["cleanup_records"]) == 1
    assert res["cleanup_records"][0]["process_terminated"] is True


def test_bisect_cancel_checkpoint_resume_and_digest_mismatch(tmp_path: Path):
    manifest = _write_offline_manifest(
        tmp_path, [100.0, 99.0, 98.0, 97.0, 85.0, 84.0, 83.0, 82.0]
    )
    ckpt = tmp_path / "bisect.ckpt.json"

    # Cancel after 3 probes (0, 7, 3)
    res1 = run_bisect(
        BisectConfig(
            manifest_path=manifest,
            checkpoint_path=ckpt,
            rules={"max_throughput_drop_pct": 5.0},
        ),
        cancel_after_probes=3,
    )
    assert res1["exit_code"] == 2
    assert res1["status"] == "incomplete"
    assert res1["cancelled"] is True
    assert res1["probe_order"] == [0, 7, 3]
    assert ckpt.is_file()

    # Digest mismatch refusal when rule changes
    with pytest.raises(BisectConfigError, match="digest mismatch"):
        run_bisect(
            BisectConfig(
                manifest_path=manifest,
                checkpoint_path=ckpt,
                resume=True,
                rules={"max_throughput_drop_pct": 10.0},
            )
        )

    # CLI also returns exit code 2 on digest mismatch
    rc_mismatch = bisect_main(
        [
            str(manifest),
            "--checkpoint",
            str(ckpt),
            "--resume",
            "--max-throughput-drop-pct",
            "10",
        ]
    )
    assert rc_mismatch == 2

    # Valid resume finishes remaining probes [5, 4] and isolates index 4
    res2 = run_bisect(
        BisectConfig(
            manifest_path=manifest,
            checkpoint_path=ckpt,
            resume=True,
            rules={"max_throughput_drop_pct": 5.0},
        )
    )
    assert res2["exit_code"] == 1
    assert res2["status"] == "complete"
    assert res2["first_confirmed_bad"]["index"] == 4
    assert res2["probe_order"] == [0, 7, 3, 5, 4]


def test_bisect_invalid_boundaries_and_missing_rules(tmp_path: Path):
    # 1. Known-bad passes
    m_bad_passes = _write_offline_manifest(
        tmp_path / "bpass", [100.0, 99.0, 98.0, 97.0]
    )
    res_bp = run_bisect(
        BisectConfig(
            manifest_path=m_bad_passes,
            rules={"max_throughput_drop_pct": 5.0},
        )
    )
    assert res_bp["exit_code"] == 2
    assert res_bp["verdict"] == "invalid_boundary"
    assert res_bp["probe_order"] == [0, 3]

    # 2. Known-good already fails against fixed baseline
    base_file = tmp_path / "base.jsonl"
    write_result_records(base_file, [_perf_rec(label="base", output_tps=100.0)])
    m_good_fails = _write_offline_manifest(
        tmp_path / "gfails", [80.0, 79.0, 78.0, 77.0]
    )
    res_gf = run_bisect(
        BisectConfig(
            manifest_path=m_good_fails,
            baseline_result=str(base_file),
            rules={"max_throughput_drop_pct": 5.0},
        )
    )
    assert res_gf["exit_code"] == 2
    assert res_gf["verdict"] == "invalid_boundary"
    assert res_gf["probe_order"] == [0]

    # 3. No rules configured -> preflight exit code 2
    rc_no_rules = bisect_main([str(m_bad_passes)])
    assert rc_no_rules == 2


def test_bisect_require_case_id_and_e2e_alias(tmp_path: Path):
    res_dir = tmp_path / "ds_res"
    res_dir.mkdir()
    versions = []
    for idx in range(4):
        vid = f"v{idx}"
        p = res_dir / f"{vid}.jsonl"
        wrong = {3} if idx >= 2 else set()
        write_result_records(p, [_dataset_rec(label=vid, wrong_sample_indices=wrong)])
        versions.append({"id": vid, "result_path": str(p)})
    manifest = tmp_path / "versions.yaml"
    manifest.write_text(
        yaml.safe_dump({"versions": versions}, sort_keys=False), encoding="utf-8"
    )
    rc = bisect_main(
        [
            str(manifest),
            "--require-case-id",
            "gsm8k:3",
            "--format",
            "json",
            "-o",
            str(tmp_path / "out.json"),
        ]
    )
    assert rc == 1
    out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert out["first_confirmed_bad"]["index"] == 2
    assert "require_case_id:gsm8k:3" in out["probe_history"][-1]["failed_rules"]


def test_bisect_text_report_e2e_alias_and_resume_all_digests(tmp_path: Path, capsys):
    res_dir = tmp_path / "e2e_res"
    res_dir.mkdir()
    versions = []
    for idx in range(6):
        vid = f"v{idx + 1}"
        p = res_dir / f"{vid}.jsonl"
        lat = 100.0 if idx < 3 else 150.0
        write_result_records(p, [_perf_rec(label=vid, latency_p95=lat)])
        versions.append({"id": vid, "result_path": str(p)})
    manifest = tmp_path / "versions.yaml"
    manifest.write_text(
        yaml.safe_dump({"versions": versions}, sort_keys=False), encoding="utf-8"
    )
    ckpt = tmp_path / "ckpt.json"

    # Budget exhaustion (--max-probes 3) + text format + --max-e2e-increase-pct alias
    rc_budget = bisect_main(
        [
            str(manifest),
            "--max-e2e-increase-pct",
            "10",
            "--max-probes",
            "3",
            "--checkpoint",
            str(ckpt),
            "--format",
            "text",
        ]
    )
    assert rc_budget == 2
    txt_out = capsys.readouterr().out
    assert "Verdict: INCOMPLETE" in txt_out
    assert "Bisect Probe History" in txt_out

    # Changing env (repeats) or versions_digest must refuse resume
    with pytest.raises(BisectConfigError, match="env_digest"):
        run_bisect(
            BisectConfig(
                manifest_path=manifest,
                checkpoint_path=ckpt,
                resume=True,
                repeats=2,
                rules={"max_latency_increase_pct": 10.0},
            )
        )

    # Full completion via --resume and text output
    rc_done = bisect_main(
        [
            str(manifest),
            "--max-e2e-increase-pct",
            "10",
            "--checkpoint",
            str(ckpt),
            "--resume",
            "--format",
            "text",
        ]
    )
    assert rc_done == 1
    done_out = capsys.readouterr().out
    assert "Verdict: ISOLATED" in done_out
    assert "First Confirmed Bad: [3] v4" in done_out
