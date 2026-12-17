from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

import pytest

from ai_infra_bench.performance.struct import OutputMetric
from ai_infra_bench.result import (
    build_badcase_result_record,
    build_eval_dataset_result_records,
    build_performance_result_record,
)
from ai_infra_bench.tune.cli import main as tune_cli_main
from ai_infra_bench.tune.runner import (
    CandidateOutcome,
    ConstraintsSpec,
    build_dry_run_summary,
    evaluate_candidate_records,
    load_tune_config,
    parse_tune_config,
    run_tune,
)


def _make_perf_record(
    *,
    label: str,
    round_index: int = 1,
    goodput_rps: float | None,
    p99_ttft_ms: float = 40.0,
    p99_tpot_ms: float = 12.0,
    p99_latency_ms: float = 120.0,
    total_requests: int = 100,
    failed_requests: int = 0,
    status: str = "ok",
    request_throughput_rps: float | None = None,
) -> Dict[str, Any]:
    succ = total_requests - failed_requests
    failure_rate = (
        round(failed_requests / total_requests, 6) if total_requests > 0 else 1.0
    )
    return {
        "schema_version": 1,
        "kind": "performance",
        "label": label,
        "model": "demo-model",
        "round": round_index,
        "status": status,
        "passed": None,
        "workload": {
            "name": "short_load",
            "mode": "concurrency",
            "dataset": "random",
            "input_len": 128,
            "output_len": 16,
            "num_requests": total_requests,
            "max_concurrency": 4,
            "request_rate": None,
            "goodput_slo_ms": (
                {"ttft": 200.0, "tpot": 50.0} if goodput_rps is not None else None
            ),
        },
        "summary": {
            "total_requests": total_requests,
            "successful_requests": succ,
            "failed_requests": failed_requests,
            "failure_rate": failure_rate,
            "duration_s": 1.0,
            "request_throughput_rps": request_throughput_rps
            or (goodput_rps if goodput_rps is not None else 95.0),
            "output_throughput_tps": 1000.0,
            "request_goodput_rps": goodput_rps,
        },
        "metrics": {
            "ttft_ms": {
                "mean": p99_ttft_ms * 0.6,
                "p50": p99_ttft_ms * 0.5,
                "p95": p99_ttft_ms * 0.9,
                "p99": p99_ttft_ms,
            },
            "tpot_ms": {
                "mean": p99_tpot_ms * 0.6,
                "p50": p99_tpot_ms * 0.5,
                "p95": p99_tpot_ms * 0.9,
                "p99": p99_tpot_ms,
            },
            "latency_ms": {
                "mean": p99_latency_ms * 0.6,
                "p50": p99_latency_ms * 0.5,
                "p95": p99_latency_ms * 0.9,
                "p99": p99_latency_ms,
            },
        },
        "legacy": False,
    }


def _make_badcase_record(
    *,
    label: str,
    p0_passed: bool = True,
    p1_passed: bool = True,
    status: str = "ok",
) -> Dict[str, Any]:
    cases = [
        {
            "case_id": "bc_critical",
            "priority": "P0",
            "round": 1,
            "attempt": 1,
            "passed": p0_passed,
            "failure_type": "ok" if p0_passed else "assertion_failed",
        },
        {
            "case_id": "bc_minor",
            "priority": "P1",
            "round": 1,
            "attempt": 1,
            "passed": p1_passed,
            "failure_type": "ok" if p1_passed else "assertion_failed",
        },
    ]
    passed_cnt = sum(1 for c in cases if c["passed"])
    return build_badcase_result_record(
        badcase_outcome={
            "run_id": f"run_{label}",
            "round": 1,
            "rounds": 1,
            "status": status,
            "passed": p0_passed and p1_passed,
            "required_passed": p0_passed,
            "counts": {
                "total_cases": 2,
                "total_attempts": 2,
                "passed_attempts": passed_cnt,
                "failed_attempts": 2 - passed_cnt,
                "request_errors": 0,
                "checker_errors": 0,
            },
            "cases": cases,
        },
        workload_name="critical_badcases",
        model="demo-model",
        label=label,
        required_priorities=["P0"],
        required_case_ids=["bc_critical"],
    )


def _make_dataset_record(*, label: str, accuracy: float) -> Dict[str, Any]:
    total = 100
    correct = int(round(accuracy * total))
    return {
        "schema_version": 1,
        "kind": "eval_dataset",
        "label": label,
        "model": "demo-model",
        "round": 1,
        "status": "ok",
        "passed": None,
        "workload": {
            "name": "gsm8k",
            "dataset": "gsm8k",
            "dataset_version": "v1",
            "num_shots": 5,
            "num_questions": total,
            "prompt_template_digest": "sha256:abc",
            "sampling": {},
            "seed": 42,
        },
        "summary": {
            "total_requests": total,
            "successful_requests": total,
            "failed_requests": 0,
            "correct_count": correct,
            "wrong_count": total - correct,
            "accuracy": accuracy,
        },
        "metrics": {},
        "samples": [],
        "legacy": False,
    }


def test_four_fixed_configs_recommends_third_and_explains_eliminations():
    baseline_recs = [
        _make_badcase_record(label="baseline", p0_passed=True, p1_passed=True),
        _make_dataset_record(label="baseline", accuracy=0.90),
    ]
    outcomes = [
        # #1: Goodput 120, violates P99 TTFT (250 > 200) and P99 TPOT (65 > 50)
        CandidateOutcome(
            candidate_id="cfg_1_fast_slo_viol",
            params={"tp_size": 2, "enable_cuda_graph": True},
            perf_records=[
                _make_perf_record(
                    label="cfg_1",
                    goodput_rps=120.0,
                    p99_ttft_ms=250.0,
                    p99_tpot_ms=65.0,
                )
            ],
            corr_records=[
                _make_badcase_record(label="cfg_1", p0_passed=True, p1_passed=True),
                _make_dataset_record(label="cfg_1", accuracy=0.90),
            ],
        ),
        # #2: Goodput 110, fails critical P0 badcase
        CandidateOutcome(
            candidate_id="cfg_2_badcase_fail",
            params={"tp_size": 2, "enable_cuda_graph": False},
            perf_records=[
                _make_perf_record(
                    label="cfg_2",
                    goodput_rps=110.0,
                    p99_ttft_ms=100.0,
                    p99_tpot_ms=20.0,
                )
            ],
            corr_records=[
                _make_badcase_record(label="cfg_2", p0_passed=False, p1_passed=True),
                _make_dataset_record(label="cfg_2", accuracy=0.90),
            ],
        ),
        # #3: Goodput 100, passes all SLO & correctness -> WINNER
        CandidateOutcome(
            candidate_id="cfg_3_winner",
            params={"tp_size": 1, "enable_cuda_graph": True},
            perf_records=[
                _make_perf_record(
                    label="cfg_3",
                    goodput_rps=100.0,
                    p99_ttft_ms=120.0,
                    p99_tpot_ms=25.0,
                )
            ],
            corr_records=[
                _make_badcase_record(label="cfg_3", p0_passed=True, p1_passed=True),
                _make_dataset_record(label="cfg_3", accuracy=0.90),
            ],
        ),
        # #4: Goodput 90, passes all SLO & correctness -> rank 2
        CandidateOutcome(
            candidate_id="cfg_4_runner_up",
            params={"tp_size": 1, "enable_cuda_graph": False},
            perf_records=[
                _make_perf_record(
                    label="cfg_4", goodput_rps=90.0, p99_ttft_ms=110.0, p99_tpot_ms=22.0
                )
            ],
            corr_records=[
                _make_badcase_record(label="cfg_4", p0_passed=True, p1_passed=True),
                _make_dataset_record(label="cfg_4", accuracy=0.90),
            ],
        ),
    ]
    constraints = ConstraintsSpec(
        slo_conditions=[
            {"metric": "p99_ttft_ms", "operator": "<=", "value": 200.0},
            {"metric": "p99_tpot_ms", "operator": "<=", "value": 50.0},
            {"metric": "success_rate", "operator": ">=", "value": 0.99},
        ],
        max_accuracy_drop_pp=1.0,
        required_priorities=["P0"],
        required_case_ids=["bc_critical"],
    )

    res = evaluate_candidate_records(
        outcomes,
        baseline_records=baseline_recs,
        constraints=constraints,
    )

    assert res.status == "ok"
    assert res.passed is True
    assert res.exit_code == 0
    assert res.recommended is not None
    assert res.recommended["candidate_id"] == "cfg_3_winner"
    assert res.recommended["median_goodput_rps"] == 100.0
    assert [c["candidate_id"] for c in res.feasible_ranked] == [
        "cfg_3_winner",
        "cfg_4_runner_up",
    ]

    elim_map = {e["candidate_id"]: e for e in res.eliminated}
    assert set(elim_map) == {"cfg_1_fast_slo_viol", "cfg_2_badcase_fail"}
    assert elim_map["cfg_1_fast_slo_viol"]["reject_reason"] == "slo_constraint_failed"
    assert {
        c["metric"]
        for c in elim_map["cfg_1_fast_slo_viol"]["details"]["failed_conditions"]
    } == {
        "p99_ttft_ms",
        "p99_tpot_ms",
    }
    assert elim_map["cfg_2_badcase_fail"]["reject_reason"] == "critical_badcase_failed"
    assert "bc_critical" in elim_map["cfg_2_badcase_fail"]["details"]["failed_case_ids"]


def test_boundary_equality_slo_and_accuracy_drop():
    baseline = [_make_dataset_record(label="base", accuracy=0.90)]
    constraints = ConstraintsSpec(
        slo_conditions=[
            {"metric": "p99_ttft_ms", "operator": "<=", "value": 200.0},
            {"metric": "p99_tpot_ms", "operator": "<=", "value": 50.0},
            {"metric": "success_rate", "operator": ">=", "value": 0.99},
        ],
        max_accuracy_drop_pp=1.0,
    )

    # Exact equality on every threshold passes; accuracy drop > 1.0 pp rejects
    exact_pass = CandidateOutcome(
        candidate_id="exact_boundary_pass",
        params={"tp_size": 1},
        perf_records=[
            _make_perf_record(
                label="exact_pass",
                goodput_rps=88.0,
                p99_ttft_ms=200.0,
                p99_tpot_ms=50.0,
                total_requests=100,
                failed_requests=1,  # success_rate == 0.99
            )
        ],
        corr_records=[
            _make_dataset_record(label="exact_pass", accuracy=0.89)
        ],  # drop == 1.0 pp
    )
    acc_drop_fail = CandidateOutcome(
        candidate_id="acc_drop_exceeded",
        params={"tp_size": 2},
        perf_records=[_make_perf_record(label="acc_fail", goodput_rps=150.0)],
        corr_records=[
            _make_dataset_record(label="acc_fail", accuracy=0.88)
        ],  # drop == 2.0 pp > 1.0
    )

    res = evaluate_candidate_records(
        [exact_pass, acc_drop_fail],
        baseline_records=baseline,
        constraints=constraints,
    )
    assert res.exit_code == 0
    assert res.recommended["candidate_id"] == "exact_boundary_pass"
    assert res.eliminated[0]["candidate_id"] == "acc_drop_exceeded"
    assert res.eliminated[0]["reject_reason"] == "accuracy_drop_exceeded"

    # Strict '<' at exact boundary rejects
    strict_constraints = ConstraintsSpec(
        slo_conditions=[{"metric": "p99_ttft_ms", "operator": "<", "value": 200.0}]
    )
    res_strict = evaluate_candidate_records(
        [exact_pass], constraints=strict_constraints
    )
    assert res_strict.exit_code == 1
    assert res_strict.passed is False
    assert res_strict.recommended is None
    assert res_strict.eliminated[0]["reject_reason"] == "slo_constraint_failed"


def test_missing_goodput_excluded_cleanly():
    outcomes = [
        CandidateOutcome(
            candidate_id="missing_gp",
            params={"tp_size": 2},
            perf_records=[
                _make_perf_record(
                    label="missing_gp",
                    goodput_rps=None,
                    request_throughput_rps=500.0,
                )
            ],
        ),
        CandidateOutcome(
            candidate_id="valid_gp",
            params={"tp_size": 1},
            perf_records=[_make_perf_record(label="valid_gp", goodput_rps=75.0)],
        ),
    ]
    res = evaluate_candidate_records(outcomes, constraints=ConstraintsSpec())
    assert res.exit_code == 2
    assert res.status == "incomplete"
    assert res.passed is None
    assert res.is_partial is True
    assert res.recommended is not None
    assert res.recommended["candidate_id"] == "valid_gp"
    assert res.recommended["partial"] is True
    assert res.eliminated[0]["candidate_id"] == "missing_gp"
    assert res.eliminated[0]["reject_reason"] == "missing_goodput"


def test_all_infeasible_returns_exit_code_1():
    baseline = [_make_badcase_record(label="base", p0_passed=True)]
    outcomes = [
        CandidateOutcome(
            candidate_id="c1",
            params={"tp_size": 1},
            perf_records=[
                _make_perf_record(label="c1", goodput_rps=120.0, p99_ttft_ms=300.0)
            ],
            corr_records=[_make_badcase_record(label="c1", p0_passed=True)],
        ),
        CandidateOutcome(
            candidate_id="c2",
            params={"tp_size": 2},
            perf_records=[
                _make_perf_record(label="c2", goodput_rps=95.0, p99_ttft_ms=80.0)
            ],
            corr_records=[_make_badcase_record(label="c2", p0_passed=False)],
        ),
    ]
    constraints = ConstraintsSpec(
        slo_conditions=[{"metric": "p99_ttft_ms", "operator": "<=", "value": 200.0}],
        required_priorities=["P0"],
    )
    res = evaluate_candidate_records(
        outcomes,
        baseline_records=baseline,
        constraints=constraints,
    )
    assert res.status == "ok"
    assert res.passed is False
    assert res.exit_code == 1
    assert res.recommended is None
    assert res.feasible_ranked == []
    assert [e["reject_reason"] for e in res.eliminated] == [
        "slo_constraint_failed",
        "critical_badcase_failed",
    ]


def test_median_across_repeats_and_tie_breaking_order():
    # Both cand_b and cand_a achieve median Goodput 100.0 across 3 repeats;
    # tie-break order: p99_ttft_ms asc -> tp_size asc -> config_id asc.
    outcomes = [
        CandidateOutcome(
            candidate_id="cand_b_bigger_tp",
            params={"tp_size": 4},
            expected_repeats=3,
            perf_records=[
                _make_perf_record(
                    label="b", round_index=1, goodput_rps=90.0, p99_ttft_ms=50.0
                ),
                _make_perf_record(
                    label="b", round_index=2, goodput_rps=100.0, p99_ttft_ms=50.0
                ),
                _make_perf_record(
                    label="b", round_index=3, goodput_rps=110.0, p99_ttft_ms=50.0
                ),
            ],
        ),
        CandidateOutcome(
            candidate_id="cand_a_smaller_tp",
            params={"tp_size": 2},
            expected_repeats=3,
            perf_records=[
                _make_perf_record(
                    label="a", round_index=1, goodput_rps=105.0, p99_ttft_ms=50.0
                ),
                _make_perf_record(
                    label="a", round_index=2, goodput_rps=100.0, p99_ttft_ms=50.0
                ),
                _make_perf_record(
                    label="a", round_index=3, goodput_rps=95.0, p99_ttft_ms=50.0
                ),
            ],
        ),
        CandidateOutcome(
            candidate_id="cand_c_slower_ttft",
            params={"tp_size": 1},
            expected_repeats=3,
            perf_records=[
                _make_perf_record(
                    label="c", round_index=1, goodput_rps=100.0, p99_ttft_ms=70.0
                ),
                _make_perf_record(
                    label="c", round_index=2, goodput_rps=100.0, p99_ttft_ms=70.0
                ),
                _make_perf_record(
                    label="c", round_index=3, goodput_rps=100.0, p99_ttft_ms=70.0
                ),
            ],
        ),
    ]
    res = evaluate_candidate_records(
        outcomes,
        constraints=ConstraintsSpec(),
        tie_break_order=["p99_ttft_ms", "tp_size", "config_id"],
    )
    assert res.exit_code == 0
    assert [c["candidate_id"] for c in res.feasible_ranked] == [
        "cand_a_smaller_tp",
        "cand_b_bigger_tp",
        "cand_c_slower_ttft",
    ]
    assert res.recommended["median_goodput_rps"] == 100.0


def test_dry_run_dedup_invalid_over_budget_and_zero_side_effects(tmp_path, capsys):
    cfg_path = tmp_path / "search.yaml"
    out_dir = tmp_path / "should_not_exist"
    cfg_path.write_text(
        f"""
model: demo-model
output_dir: {out_dir}
parameter_grid:
  tp_size: [1, 1, 2]
  enable_cuda_graph: [true, false]
invalid_combinations:
  - tp_size: 1
    enable_cuda_graph: false
launcher:
  cmd: ["python", "-c", "raise RuntimeError('must never run')"]
performance:
  dataset: random
  input_len: 32
  output_len: 8
  num_requests: 10
  num_warmup_requests: 2
  goodput:
    ttft: 200
budget:
  max_candidates: 2
  max_requests: 30
  max_seconds: 60
  max_concurrency: 4
""",
        encoding="utf-8",
    )

    rc = tune_cli_main([str(cfg_path), "--dry-run", "--format", "json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["summary"]["raw_candidates"] == 6
    assert payload["summary"]["skipped_counts"]["duplicate"] == 1
    assert payload["summary"]["skipped_counts"]["invalid"] == 2
    assert payload["summary"]["skipped_counts"]["over_budget"] == 1
    assert payload["summary"]["scheduled_candidates"] == 2
    assert not out_dir.exists()


class _FakeServerState:
    def __init__(
        self,
        *,
        server_args: Dict[str, Any] | None = None,
        expose_server_info: bool = True,
        badcase_answer: str = "42",
        delay_s: float = 0.002,
    ) -> None:
        self.server_args = server_args or {}
        self.expose_server_info = expose_server_info
        self.badcase_answer = badcase_answer
        self.delay_s = delay_s
        self.inference_requests = 0
        self.inflight = 0
        self.peak_inflight = 0
        self.lock = threading.Lock()


def _start_fake_server(state: _FakeServerState, model: str = "demo-model"):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: Any) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
                return
            if self.path == "/v1/models":
                self._send_json(200, {"data": [{"id": model, "owned_by": "mock"}]})
                return
            if self.path == "/get_server_info":
                if state.expose_server_info:
                    self._send_json(
                        200,
                        {"version": "mock-1.0", "server_args": state.server_args},
                    )
                else:
                    self._send_json(404, {"error": "not found"})
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if self.path == "/flush_cache":
                self._send_json(200, {"status": "flushed"})
                return

            with state.lock:
                state.inference_requests += 1
                state.inflight += 1
                state.peak_inflight = max(state.peak_inflight, state.inflight)
            try:
                time.sleep(state.delay_s)
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    chunk = {
                        "choices": [
                            {"delta": {"content": "ok"}, "finish_reason": "stop"}
                        ],
                        "usage": {"prompt_tokens": 16, "completion_tokens": 4},
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                self._send_json(
                    200,
                    {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {
                                    "role": "assistant",
                                    "content": state.badcase_answer,
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 8, "completion_tokens": 2},
                    },
                )
            finally:
                with state.lock:
                    state.inflight -= 1

        def log_message(self, *_args) -> None:
            return None

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_port}", t


def test_live_unverified_config_mismatch_and_trial_dir_isolation(tmp_path):
    st_mismatch = _FakeServerState(
        server_args={"tp_size": 1, "enable_cuda_graph": True}
    )
    st_missing = _FakeServerState(expose_server_info=False)
    st_good = _FakeServerState(server_args={"tp_size": 1, "enable_cuda_graph": False})
    s1, u1, _ = _start_fake_server(st_mismatch)
    s2, u2, _ = _start_fake_server(st_missing)
    s3, u3, _ = _start_fake_server(st_good)
    try:
        out_dir = tmp_path / "tune_out"
        cfg = parse_tune_config(
            {
                "model": "demo-model",
                "verify_config": True,
                "output_dir": str(out_dir),
                "endpoints": [
                    {
                        "id": "ep_mismatch",
                        "base_url": u1,
                        "config": {"tp_size": 2, "enable_cuda_graph": True},
                    },
                    {
                        "id": "ep_unverifiable",
                        "base_url": u2,
                        "config": {"tp_size": 1, "chunked_prefill_size": 2048},
                    },
                    {
                        "id": "ep_verified_ok",
                        "base_url": u3,
                        "config": {"tp_size": 1, "enable_cuda_graph": False},
                    },
                ],
                "performance": {
                    "dataset": "random",
                    "input_len": 16,
                    "output_len": 4,
                    "num_requests": 4,
                    "num_warmup_requests": 1,
                    "disable_flush_cache": True,
                    "concurrency": [2],
                    "goodput": {"ttft": 500, "tpot": 200},
                },
                "constraints": {"max_p99_ttft_ms": 500},
            }
        )
        res = asyncio.run(run_tune(cfg))
        assert res.exit_code == 2
        assert res.status == "incomplete"
        assert res.passed is None
        assert res.recommended is not None
        assert res.recommended["candidate_id"] == "ep_verified_ok"
        assert res.recommended["partial"] is True

        unv_ids = {u["candidate_id"]: u for u in res.unverified_candidates}
        assert set(unv_ids) == {"ep_mismatch", "ep_unverifiable"}
        assert unv_ids["ep_mismatch"]["verification_status"] == "mismatch"
        assert unv_ids["ep_unverifiable"]["verification_status"] == "unverifiable"
        assert st_mismatch.inference_requests == 0
        assert st_missing.inference_requests == 0
        assert (out_dir / "trials" / "ep_verified_ok" / "performance.jsonl").is_file()
        assert (out_dir / "trials" / "ep_mismatch" / "config.yaml").is_file()
        assert (out_dir / "tune_summary.json").is_file()
    finally:
        s1.shutdown()
        s2.shutdown()
        s3.shutdown()


def test_live_capacity_mode_uses_slo_run_slo_and_caps_concurrency(tmp_path):
    state = _FakeServerState(server_args={"tp_size": 1}, delay_s=0.005)
    srv, url, _ = _start_fake_server(state)
    try:
        out_dir = tmp_path / "cap_out"
        cfg = parse_tune_config(
            {
                "model": "demo-model",
                "mode": "capacity",
                "repeats": 1,
                "output_dir": str(out_dir),
                "endpoints": [
                    {"id": "cap_ep", "base_url": url, "config": {"tp_size": 1}},
                ],
                "slo": {
                    "request": {"input_len": 16, "output_len": 4},
                    "search": {"parameter": "max_concurrency", "min": 1, "max": 8},
                    "benchmark": {"num_requests": 4, "warmup_requests": 0},
                },
                "goodput": {"ttft": 500, "tpot": 200},
                "constraints": {
                    "max_p99_ttft_ms": 500.0,
                    "min_success_rate": 0.99,
                },
                "budget": {"max_concurrency": 2},
            }
        )
        res = asyncio.run(run_tune(cfg))
        assert res.exit_code == 0
        assert res.recommended is not None
        assert res.recommended["operating_point"]["max_concurrency"] <= 2
        assert state.peak_inflight <= 2
        probes_file = out_dir / "trials" / "cap_ep" / "slo_probes.json"
        assert probes_file.is_file()
        probes_doc = json.loads(probes_file.read_text(encoding="utf-8"))
        assert len(probes_doc["runs"]) >= 1
    finally:
        srv.shutdown()


def test_budget_requests_interruption_and_resume(tmp_path, capsys):
    s1_state = _FakeServerState(server_args={"tp_size": 1}, delay_s=0.003)
    s2_state = _FakeServerState(server_args={"tp_size": 2}, delay_s=0.002)
    s3_state = _FakeServerState(server_args={"tp_size": 4}, delay_s=0.001)
    s1, u1, _ = _start_fake_server(s1_state)
    s2, u2, _ = _start_fake_server(s2_state)
    s3, u3, _ = _start_fake_server(s3_state)
    try:
        out_dir = tmp_path / "resume_out"
        cfg_path = tmp_path / "resume_search.yaml"
        cfg_path.write_text(
            f"""
model: demo-model
repeats: 1
verify_config: true
endpoints:
  - id: ep1
    base_url: {u1}
    config: {{tp_size: 1}}
  - id: ep2
    base_url: {u2}
    config: {{tp_size: 2}}
  - id: ep3
    base_url: {u3}
    config: {{tp_size: 4}}
performance:
  dataset: random
  input_len: 16
  output_len: 4
  num_requests: 4
  num_warmup_requests: 2
  disable_flush_cache: true
  concurrency: [2]
  goodput: {{ttft: 500, tpot: 200}}
constraints:
  max_p99_ttft_ms: 500
""",
            encoding="utf-8",
        )

        # Each candidate costs 2 warmup + 4 measured = 6 requests.
        # Budget of 13 allows ep1 (6) + ep2 (6) = 12 <= 13, and stops before ep3!
        rc1 = tune_cli_main(
            [
                str(cfg_path),
                "--budget-requests",
                "13",
                "--output-dir",
                str(out_dir),
                "--format",
                "json",
            ]
        )
        assert rc1 == 2
        res1 = json.loads(capsys.readouterr().out)
        assert res1["is_partial"] is True
        assert res1["status"] == "incomplete"
        assert res1["passed"] is None
        total_sent_1 = (
            s1_state.inference_requests
            + s2_state.inference_requests
            + s3_state.inference_requests
        )
        assert total_sent_1 == 12 <= 13
        assert s3_state.inference_requests == 0

        # Resume with higher budget -> skips ep1 & ep2, runs only ep3!
        rc2 = tune_cli_main(
            [
                str(cfg_path),
                "--resume",
                "--budget-requests",
                "20",
                "--output-dir",
                str(out_dir),
                "--format",
                "json",
            ]
        )
        assert rc2 == 0
        res2 = json.loads(capsys.readouterr().out)
        assert res2["is_partial"] is False
        assert res2["status"] == "ok"
        assert res2["passed"] is True
        assert s1_state.inference_requests == 6
        assert s2_state.inference_requests == 6
        assert s3_state.inference_requests == 6
        assert res2["budget"]["requests_used"] == 18 <= 20
        assert len(res2["feasible_ranked"]) == 3
    finally:
        s1.shutdown()
        s2.shutdown()
        s3.shutdown()


def test_launcher_startup_failure_and_preserves_preexisting_process(tmp_path):
    # Pre-existing unrelated background process MUST survive tune execution & cleanup
    preexisting = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
    )
    launcher_script = tmp_path / "launch_mock.py"
    launcher_script.write_text(
        """
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port = int(sys.argv[1])
tp_size = int(sys.argv[2])
if tp_size == 99:
    sys.stderr.write("simulated startup crash\\n")
    sys.exit(1)

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            raw = b'{"status":"ok"}'
        elif self.path == "/v1/models":
            raw = b'{"data":[{"id":"demo-model"}]}'
        elif self.path == "/get_server_info":
            raw = json.dumps({"server_args": {"tp_size": tp_size}}).encode("utf-8")
        else:
            self.send_response(404); self.end_headers(); return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunk = {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 8, "completion_tokens": 2}}
            self.wfile.write(f"data: {json.dumps(chunk)}\\n\\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\\n\\n")
            self.wfile.flush()
            return
        raw = b'{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"42"}}]}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        return None

ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
""",
        encoding="utf-8",
    )

    try:
        out_dir = tmp_path / "launch_out"
        cfg = parse_tune_config(
            {
                "model": "demo-model",
                "output_dir": str(out_dir),
                "parameter_grid": {"tp_size": [99, 1]},
                "launcher": {
                    "host": "127.0.0.1",
                    "startup_timeout_s": 10.0,
                    "ready_interval_s": 0.05,
                    "cmd": [
                        sys.executable,
                        str(launcher_script),
                        "{port}",
                        "{tp_size}",
                    ],
                },
                "performance": {
                    "dataset": "random",
                    "input_len": 16,
                    "output_len": 4,
                    "num_requests": 4,
                    "num_warmup_requests": 0,
                    "disable_warmup": True,
                    "disable_flush_cache": True,
                    "concurrency": [1],
                    "goodput": {"ttft": 500, "tpot": 200},
                },
                "constraints": {"max_p99_ttft_ms": 500},
            }
        )
        res = asyncio.run(run_tune(cfg))
        assert res.exit_code == 2
        assert res.status == "incomplete"
        assert res.recommended is not None
        assert res.recommended["params"]["tp_size"] == 1
        assert res.eliminated[0]["reject_reason"] == "startup_failed"
        assert "returncode=1" in res.eliminated[0]["details"]["error"]
        # Pre-existing unrelated process must still be running!
        assert preexisting.poll() is None
    finally:
        preexisting.terminate()
        preexisting.wait(timeout=5)


def test_live_end_to_end_badcases_and_secret_redaction(tmp_path):
    st_fast_bad = _FakeServerState(
        server_args={"tp_size": 2}, badcase_answer="wrong_answer", delay_s=0.001
    )
    st_winner = _FakeServerState(
        server_args={"tp_size": 1}, badcase_answer="42", delay_s=0.003
    )
    s_bad, u_bad, _ = _start_fake_server(st_fast_bad)
    s_win, u_win, _ = _start_fake_server(st_winner)
    try:
        out_dir = tmp_path / "e2e_badcase_out"
        secret_key = "sk-super-secret-token-12345"
        cfg = parse_tune_config(
            {
                "model": "demo-model",
                "output_dir": str(out_dir),
                "endpoints": [
                    {
                        "id": "fast_badcase_fail",
                        "base_url": u_bad,
                        "config": {"tp_size": 2},
                    },
                    {
                        "id": "verified_winner",
                        "base_url": u_win,
                        "config": {"tp_size": 1},
                        "baseline": True,
                    },
                ],
                "performance": {
                    "dataset": "random",
                    "input_len": 16,
                    "output_len": 4,
                    "num_requests": 4,
                    "num_warmup_requests": 0,
                    "disable_warmup": True,
                    "disable_flush_cache": True,
                    "concurrency": [1],
                    "goodput": {"ttft": 500, "tpot": 200},
                },
                "correctness": [
                    {
                        "badcases": {
                            "name": "e2e_bc",
                            "required_priorities": ["P0"],
                            "cases": [
                                {
                                    "case_id": "bc_math",
                                    "priority": "P0",
                                    "payload": {
                                        "messages": [
                                            {"role": "user", "content": "6*7?"}
                                        ],
                                        "temperature": 0,
                                    },
                                    "assert": {"exact": "42"},
                                }
                            ],
                        }
                    }
                ],
                "constraints": {"max_p99_ttft_ms": 500, "required_priorities": ["P0"]},
            }
        )
        res = asyncio.run(run_tune(cfg, api_key=secret_key))
        assert res.exit_code == 0
        assert res.status == "ok"
        assert res.passed is True
        assert res.recommended is not None
        assert res.recommended["candidate_id"] == "verified_winner"
        assert res.eliminated[0]["candidate_id"] == "fast_badcase_fail"
        assert res.eliminated[0]["reject_reason"] == "critical_badcase_failed"

        # Ensure API key secret never leaked to any output artifact
        for artifact in out_dir.rglob("*"):
            if artifact.is_file() and artifact.suffix in {
                ".json",
                ".jsonl",
                ".yaml",
                ".md",
            }:
                content = artifact.read_text(encoding="utf-8")
                assert secret_key not in content
    finally:
        s_bad.shutdown()
        s_win.shutdown()


def test_example_search_yaml_dry_run():
    example_yaml = (
        Path(__file__).resolve().parent.parent / "examples" / "tune" / "search.yaml"
    )
    cfg = load_tune_config(example_yaml)
    preview = build_dry_run_summary(cfg)
    assert preview["dry_run"] is True
    assert preview["summary"]["raw_candidates"] == 16
    assert preview["summary"]["skipped_counts"]["invalid"] == 4
    assert preview["summary"]["scheduled_candidates"] == 8


def test_tune_cli_help_is_lazy_without_heavy_imports():
    script = """
import sys
BLOCKED = {
    'torch', 'transformers', 'datasets', 'safetensors',
    'huggingface_hub', 'aiohttp', 'numpy', 'omegaconf', 'requests', 'tqdm',
}
class BlockHeavy:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in BLOCKED:
            raise AssertionError('unexpected heavy import: ' + fullname)
sys.meta_path.insert(0, BlockHeavy())
from ai_infra_bench.tune.cli import main
try:
    main(['--help'])
except SystemExit as exc:
    assert exc.code == 0
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
