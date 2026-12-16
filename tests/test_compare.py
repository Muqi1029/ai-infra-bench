"""Tests for T05 (pure Python compare engine) and T06 (aib compare CLI & exit codes)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from ai_infra_bench.compare import compare
from ai_infra_bench.compare_cli import render_text_report
from ai_infra_bench.performance.bench_utils import handle_outputs
from ai_infra_bench.performance.struct import OutputMetric
from ai_infra_bench.result import SCHEMA_VERSION, append_result_record, load_results
from tests.test_t01_t02_status_warmup import _LocalMockServer


def _perf_record(
    *,
    label: str = "baseline",
    model: str = "demo-model",
    round_num: int = 1,
    concurrency: int | None = 8,
    request_rate: float | None = None,
    input_len: int = 128,
    output_len: int = 16,
    num_requests: int = 24,
    seed: int = 42,
    dataset: str = "random",
    output_tps: float = 100.0,
    ttft_p95: float = 10.0,
    tpot_p95: float = 5.0,
    latency_p95: float = 100.0,
    failed_requests: int = 0,
    status: str = "ok",
    service_version: str | None = "v1.0",
    quantization: str | None = "bf16",
    goodput_slo: dict | None = None,
    goodput_rps: float | None = None,
    warmup_enabled: bool = False,
    flush_enabled: bool = False,
) -> dict:
    failure_rate = failed_requests / num_requests if num_requests else 0.0
    return {
        "schema_version": SCHEMA_VERSION,
        "aib_version": "0.1.0",
        "service_version": service_version,
        "timestamp": "2026-12-15T12:00:00Z",
        "label": label,
        "kind": "performance",
        "model": model,
        "revision": {
            "service_version": service_version,
            "engine": "sglang",
            "hardware": "H100",
            "quantization": quantization,
            "parallel": {"tp_size": 4},
            "server_args": {},
        },
        "workload": {
            "name": "short",
            "mode": (
                "qps"
                if request_rate is not None and concurrency is None
                else "concurrency"
            ),
            "dataset": dataset,
            "input_len": input_len,
            "output_len": output_len,
            "random_range_ratio": 1.0,
            "cache_ratio": 0.0,
            "num_requests": num_requests,
            "max_concurrency": concurrency,
            "request_rate": request_rate,
            "burstiness": 1.0 if request_rate is not None else None,
            "seed": seed,
            "payload_digest": None,
            "sampling": {},
            "override_payload_digest": None,
            "warmup": {
                "enabled": warmup_enabled,
                "mode": "once",
                "requested": 2 if warmup_enabled else 0,
                "executed": 2 if warmup_enabled else 0,
                "succeeded": 2 if warmup_enabled else 0,
                "failed": 0,
            },
            "flush_cache": {
                "enabled": flush_enabled,
                "attempted": flush_enabled,
                "status": "ok" if flush_enabled else "disabled",
                "http_status": 200 if flush_enabled else None,
            },
            "goodput_slo_ms": goodput_slo,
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
            "request_goodput_rps": goodput_rps,
            "request_goodput_rate": 0.9 if goodput_rps is not None else None,
        },
        "metrics": {
            "ttft_ms": {
                "mean": ttft_p95 * 0.8,
                "p50": ttft_p95 * 0.7,
                "p95": ttft_p95,
                "p99": ttft_p95 * 1.1,
            },
            "tpot_ms": {
                "mean": tpot_p95 * 0.9,
                "p50": tpot_p95 * 0.85,
                "p95": tpot_p95,
                "p99": tpot_p95 * 1.1,
            },
            "latency_ms": {
                "mean": latency_p95 * 0.85,
                "p50": latency_p95 * 0.8,
                "p95": latency_p95,
                "p99": latency_p95 * 1.15,
            },
        },
        "legacy": False,
    }


def _dataset_record(
    *,
    label: str = "baseline",
    model: str = "demo-model",
    dataset: str = "gsm8k",
    round_num: int = 1,
    accuracy: float = 0.90,
    samples: list[dict] | None = None,
    sampling: dict | None = None,
    status: str = "ok",
) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "aib_version": "0.1.0",
        "service_version": "v1",
        "timestamp": "2026-12-15T12:00:00Z",
        "label": label,
        "kind": "eval_dataset",
        "model": model,
        "revision": {"service_version": "v1", "parallel": {}, "server_args": {}},
        "workload": {
            "name": dataset,
            "dataset": dataset,
            "dataset_version": "sha256:abc",
            "num_shots": 0,
            "num_questions": 10,
            "prompt_template_digest": "sha256:tpl",
            "sampling": sampling or {"temperature": 0.0},
            "max_concurrency": 4,
            "seed": 42,
        },
        "round": round_num,
        "status": status,
        "passed": None,
        "summary": {
            "total_requests": 10,
            "successful_requests": 10 if status == "ok" else 9,
            "failed_requests": 0 if status == "ok" else 1,
            "correct_count": int(round(accuracy * 10)),
            "wrong_count": 10 - int(round(accuracy * 10)),
            "truncated_requests": 0,
            "accuracy": accuracy,
            "wrong_rate": round(1.0 - accuracy, 6),
            "failed_rate": 0.0 if status == "ok" else 0.1,
            "truncated_rate": 0.0,
        },
        "metrics": {},
        "samples": samples or [],
        "legacy": False,
    }


def _logits_capture_record(
    *,
    label: str,
    tokens: list[dict],
    atol: float = 0.01,
    rtol: float = 0.0,
) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "aib_version": "0.1.0",
        "service_version": "v1",
        "timestamp": "2026-12-15T12:00:00Z",
        "label": label,
        "kind": "eval_logits",
        "model": "demo-model",
        "revision": {"service_version": "v1", "parallel": {}, "server_args": {}},
        "workload": {
            "name": "logits_check",
            "mode": "generate",
            "endpoint": "/v1/chat/completions",
            "case_names": ["default"],
            "cases_digest": "sha256:logits1",
            "top_logprobs": 2,
            "max_tokens": len(tokens),
            "seed": 0,
            "sampling": {"temperature": 0.0},
            "reference_mode": "capture",
            "tolerances": {
                "rtol": rtol,
                "atol": atol,
                "prob_atol": None,
                "kl_tol": None,
                "strict_rank": False,
            },
        },
        "round": 1,
        "status": "ok",
        "passed": None,
        "summary": {"total_cases": 1, "total_positions": len(tokens)},
        "metrics": {},
        "cases": [
            {
                "case_name": "default",
                "mode": "generate",
                "endpoint": "/v1/chat/completions",
                "finish_reason": "stop",
                "total_positions": len(tokens),
                "compare_top_logprobs": True,
                "tokens": tokens,
            }
        ],
        "legacy": False,
    }


# ---------------------------------------------------------------------------
# T05: Pure Python comparison formulas, comparability, determinism, diffs
# ---------------------------------------------------------------------------


def test_compare_exact_delta_formulas_and_directions():
    base = [
        _perf_record(
            label="base",
            output_tps=100.0,
            ttft_p95=10.0,
            service_version="v1",
            quantization="bf16",
        ),
        _dataset_record(label="base", accuracy=0.90),
    ]
    cand = [
        _perf_record(
            label="cand",
            output_tps=110.0,
            ttft_p95=12.0,
            service_version="v2",
            quantization="fp8",
        ),
        _dataset_record(label="cand", accuracy=0.87),
    ]
    res = compare(base, cand)
    assert res["exit_code"] == 0
    assert res["verdict"] == "observed"
    assert res["passed"] is None

    # Throughput 100 -> 110: +10% improved
    tps = res["performance"][0]["metrics"]["output_throughput_tps"]
    assert tps["pct_change"] == pytest.approx(10.0)
    assert tps["direction"] == "improved"

    # Latency 10 -> 12 ms: +20% regressed
    ttft = res["performance"][0]["metrics"]["ttft_ms.p95"]
    assert ttft["pct_change"] == pytest.approx(20.0)
    assert ttft["direction"] == "regressed"

    # Accuracy 90% -> 87%: -3.0 pp regressed
    acc = res["eval_dataset"][0]["metrics"]["accuracy"]
    assert acc["diff_pp"] == pytest.approx(-3.0)
    assert acc["direction"] == "regressed"

    # Experiment differences listed separately without breaking comparability
    diff_fields = {
        d["field"]: (d["baseline"], d["candidate"]) for d in res["experiment_diffs"]
    }
    assert diff_fields["service_version"] == ("v1", "v2")
    assert diff_fields["quantization"] == ("bf16", "fp8")


def test_compare_never_mixes_mismatched_conditions_and_is_order_invariant():
    # Same concurrency=8, different input_len -> must NOT mix!
    res_inlen = compare(
        [_perf_record(label="b", concurrency=8, input_len=128)],
        [_perf_record(label="c", concurrency=8, input_len=256)],
    )
    assert res_inlen["performance"] == []
    assert len(res_inlen["unmatched"]) == 2
    assert res_inlen["exit_code"] == 2
    assert any("input_len" in r for r in res_inlen["incomparable_reasons"])

    # Different sampling params on same dataset -> must NOT mix!
    res_samp = compare(
        [_dataset_record(label="b", sampling={"temperature": 0.0})],
        [_dataset_record(label="c", sampling={"temperature": 0.7})],
    )
    assert res_samp["eval_dataset"] == []
    assert len(res_samp["unmatched"]) == 2
    assert res_samp["exit_code"] == 2

    # Order invariance & repeated rounds median (never overwritten)
    base_rounds = [
        _perf_record(label="b", round_num=1, output_tps=90.0, ttft_p95=15.0),
        _perf_record(label="b", round_num=2, output_tps=100.0, ttft_p95=10.0),
        _perf_record(label="b", round_num=3, output_tps=140.0, ttft_p95=12.0),
    ]
    cand_rounds = [
        _perf_record(label="c", round_num=1, output_tps=105.0, ttft_p95=9.0),
        _perf_record(label="c", round_num=2, output_tps=110.0, ttft_p95=11.0),
        _perf_record(label="c", round_num=3, output_tps=120.0, ttft_p95=10.0),
    ]
    res1 = compare(base_rounds, cand_rounds)
    res2 = compare(
        list(reversed(base_rounds)), [cand_rounds[2], cand_rounds[0], cand_rounds[1]]
    )
    assert res1 == res2

    tps_m = res1["performance"][0]["metrics"]["output_throughput_tps"]
    assert tps_m["baseline"] == pytest.approx(100.0)
    assert tps_m["candidate"] == pytest.approx(110.0)
    assert tps_m["baseline_rounds"]["rounds"] == 3
    assert tps_m["baseline_rounds"]["min"] == pytest.approx(90.0)
    assert tps_m["baseline_rounds"]["max"] == pytest.approx(140.0)


def test_compare_zero_baseline_and_unconfigured_goodput():
    b = _perf_record(label="b", output_tps=0.0, failed_requests=0)
    c = _perf_record(label="c", output_tps=50.0, failed_requests=2, status="partial")
    res = compare([b], [c])
    tps = res["performance"][0]["metrics"]["output_throughput_tps"]
    assert tps["pct_change"] is None
    assert tps["abs_diff"] == pytest.approx(50.0)

    gp = res["performance"][0]["metrics"]["request_goodput_rps"]
    assert gp["direction"] == "unconfigured"
    assert gp["baseline"] is None
    assert gp["candidate"] is None
    # Partial failure triggers incomplete verdict (exit_code=2)
    assert res["verdict"] == "incomplete"
    assert res["exit_code"] == 2


def test_compare_per_sample_diff_and_offline_logits_same_token_drift():
    base_samples = [
        {
            "sample_id": "q1",
            "round": 1,
            "status": "correct",
            "is_right": True,
            "is_failed": False,
        },
        {
            "sample_id": "q2",
            "round": 1,
            "status": "wrong",
            "is_right": False,
            "is_failed": False,
        },
        {
            "sample_id": "q3",
            "round": 1,
            "status": "correct",
            "is_right": True,
            "is_failed": False,
        },
        {
            "sample_id": "q4",
            "round": 1,
            "status": "correct",
            "is_right": True,
            "is_failed": False,
        },
    ]
    cand_samples = [
        {
            "sample_id": "q1",
            "round": 1,
            "status": "wrong",
            "is_right": False,
            "is_failed": False,
        },
        {
            "sample_id": "q2",
            "round": 1,
            "status": "correct",
            "is_right": True,
            "is_failed": False,
        },
        {
            "sample_id": "q3",
            "round": 1,
            "status": "failed",
            "is_right": False,
            "is_failed": True,
        },
        {
            "sample_id": "q5",
            "round": 1,
            "status": "correct",
            "is_right": True,
            "is_failed": False,
        },
    ]
    res_ds = compare(
        [_dataset_record(label="b", samples=base_samples)],
        [_dataset_record(label="c", samples=cand_samples, status="partial")],
    )
    sdiff = res_ds["eval_dataset"][0]["sample_diff"]
    assert sdiff["correct_to_wrong"] == [{"round": 1, "sample_id": "q1"}]
    assert sdiff["wrong_to_correct"] == [{"round": 1, "sample_id": "q2"}]
    assert (
        len(sdiff["failed_samples"]) == 1
        and sdiff["failed_samples"][0]["sample_id"] == "q3"
    )
    missing_ids = {(m["sample_id"], m["missing_on"]) for m in sdiff["missing_samples"]}
    assert missing_ids == {("q4", "candidate"), ("q5", "baseline")}

    # Logits: IDENTICAL tokens, but logprob delta 0.05 > atol 0.01 -> FAIL (exit code 1)!
    base_lg = _logits_capture_record(
        label="b",
        atol=0.01,
        tokens=[
            {
                "token": "Paris",
                "logprob": -0.10,
                "top_logprobs": [{"token": "Paris", "logprob": -0.10}],
            }
        ],
    )
    cand_lg = _logits_capture_record(
        label="c",
        atol=0.01,
        tokens=[
            {
                "token": "Paris",
                "logprob": -0.15,
                "top_logprobs": [{"token": "Paris", "logprob": -0.15}],
            }
        ],
    )
    res_lg = compare([base_lg], [cand_lg])
    assert res_lg["exit_code"] == 1
    assert res_lg["verdict"] == "fail"
    assert res_lg["passed"] is False
    lg = res_lg["eval_logits"][0]
    assert lg["summary"]["token_match_rate"] == pytest.approx(1.0)
    assert lg["summary"]["first_divergence_pos"] is None
    assert lg["summary"]["max_abs_diff"] == pytest.approx(0.05)
    assert lg["passed"] is False


# ---------------------------------------------------------------------------
# T06: CLI subprocess tests (exit codes 0/1/2, boundary, precedence, legacy, JSON)
# ---------------------------------------------------------------------------


def test_cli_compare_exit_codes_boundary_precedence_and_json(tmp_path):
    base_file = tmp_path / "base.jsonl"
    cand_file = tmp_path / "cand.jsonl"
    # Exactly 5% throughput drop (100 -> 95) and 1.0 pp accuracy drop (0.90 -> 0.89)
    append_result_record(base_file, _perf_record(label="base", output_tps=100.0))
    append_result_record(base_file, _dataset_record(label="base", accuracy=0.90))
    append_result_record(cand_file, _perf_record(label="cand", output_tps=95.0))
    append_result_record(cand_file, _dataset_record(label="cand", accuracy=0.89))

    # Boundary equality passes -> exit 0
    proc_pass = subprocess.run(
        [
            sys.executable,
            "-m",
            "ai_infra_bench",
            "compare",
            str(base_file),
            str(cand_file),
            "--max-throughput-drop-pct",
            "5",
            "--max-accuracy-drop-pp",
            "1",
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_pass.returncode == 0, proc_pass.stderr
    parsed_pass = json.loads(proc_pass.stdout)
    assert parsed_pass["verdict"] == "pass"
    assert parsed_pass["passed"] is True

    # Stricter threshold violated -> exit 1
    proc_fail = subprocess.run(
        [
            sys.executable,
            "-m",
            "ai_infra_bench",
            "compare",
            str(base_file),
            str(cand_file),
            "--max-throughput-drop-pct",
            "4.9",
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_fail.returncode == 1
    parsed_fail = json.loads(proc_fail.stdout)
    assert parsed_fail["verdict"] == "fail"
    assert parsed_fail["passed"] is False

    # Text rendering reflects identical numbers & verdict
    text_out = render_text_report(parsed_fail, verbose=True)
    assert "Verdict: FAIL" in text_out
    assert "-5.00%" in text_out
    assert "REGRESSED" in text_out

    # Precedence: when rule violation AND unmatched unilateral point coexist -> exit 2!
    append_result_record(
        cand_file, _perf_record(label="cand", concurrency=16, output_tps=150.0)
    )
    proc_prec = subprocess.run(
        [
            sys.executable,
            "-m",
            "ai_infra_bench",
            "compare",
            str(base_file),
            str(cand_file),
            "--max-throughput-drop-pct",
            "4.9",
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_prec.returncode == 2
    parsed_prec = json.loads(proc_prec.stdout)
    assert parsed_prec["verdict"] == "incomplete"
    assert any(r["passed"] is False for r in parsed_prec["rule_results"])
    assert len(parsed_prec["unmatched"]) == 1


def test_cli_compare_legacy_files_display_numbers_but_return_2(tmp_path):
    base_yaml = tmp_path / "base.yaml"
    cand_yaml = tmp_path / "cand.yaml"
    for path, label, tokens in (
        (base_yaml, "old-base", 100),
        (cand_yaml, "old-cand", 120),
    ):
        handle_outputs(
            [
                OutputMetric(
                    success=True,
                    ttft_ms=20.0,
                    latency_ms=100.0,
                    prompt_tokens=64,
                    completion_tokens=tokens,
                    finish_reason="stop",
                )
            ],
            duration_s=1.0,
            max_concurrency=4,
            request_rate=float("inf"),
            metric_path=str(path),
            label=label,
        )

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ai_infra_bench",
            "compare",
            str(base_yaml),
            str(cand_yaml),
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    doc = json.loads(proc.stdout)
    assert doc["verdict"] == "incomplete"
    assert len(doc["performance"]) == 1
    assert doc["performance"][0]["comparable"] is False
    assert doc["performance"][0]["metrics"]["output_throughput_tps"][
        "pct_change"
    ] == pytest.approx(20.0)


def test_p0_end_to_end_bench_and_compare_cli_flow(tmp_path):
    base_jsonl = tmp_path / "base.jsonl"
    cand_jsonl = tmp_path / "candidate.jsonl"
    out_json = tmp_path / "cmp.json"

    with _LocalMockServer() as srv_a, _LocalMockServer() as srv_b:
        for url, label, res_path in (
            (srv_a.base_url, "baseline", base_jsonl),
            (srv_b.base_url, "candidate", cand_jsonl),
        ):
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ai_infra_bench",
                    "bench",
                    "--base-url",
                    url,
                    "--model",
                    "demo-model",
                    "--seed",
                    "42",
                    "--input-len",
                    "32",
                    "--output-len",
                    "8",
                    "--num-requests",
                    "4",
                    "--max-concurrency",
                    "1",
                    "2",
                    "--repeat",
                    "2",
                    "--disable-flush-cache",
                    "--disable-warmup",
                    "--label",
                    label,
                    "--result-path",
                    str(res_path),
                    "--metric-path",
                    str(tmp_path / f"{label}.yaml"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, proc.stderr

    # Both mock servers are now STOPPED -> compare runs 100% offline!
    proc_cmp = subprocess.run(
        [
            sys.executable,
            "-m",
            "ai_infra_bench",
            "compare",
            str(base_jsonl),
            str(cand_jsonl),
            "--format",
            "json",
            "-o",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_cmp.returncode == 0, proc_cmp.stderr
    cmp_doc = json.loads(proc_cmp.stdout)
    assert cmp_doc["verdict"] == "observed"
    assert len(cmp_doc["performance"]) == 2
    assert out_json.is_file()
    assert json.loads(out_json.read_text(encoding="utf-8")) == cmp_doc


def test_r05_eval_hidden_states_offline_compare_provenance_and_no_numpy(tmp_path):
    """R05: Offline compare explicitly handles eval_hidden_states with provenance verification and zero numpy dependency."""
    import argparse

    from ai_infra_bench.compare_html import render_comparison_html
    from ai_infra_bench.result import build_eval_hidden_states_result_record

    base_perf = _perf_record(label="base", output_tps=100.0, service_version="v1")
    cand_perf = _perf_record(label="cand", output_tps=100.0, service_version="v2")
    rules = {"max_throughput_drop_pct": 5.0}

    hs_args = argparse.Namespace(
        model="demo-model",
        max_tokens=1,
        rtol=1e-2,
        atol=1e-2,
        label="cand",
        service_version="v2",
    )
    hs_fail_unverified = build_eval_hidden_states_result_record(
        args=hs_args,
        serialized_comparisons=[
            {
                "shape_match": True,
                "total_values": 100,
                "differing_values": 5,
                "close_ratio": 0.95,
                "max_abs_diff": 0.25,
                "mean_abs_diff": 0.05,
                "rmse": 0.08,
                "cosine_similarity": 0.96,
            }
        ],
        passed=False,
        status="ok",
    )

    # 1. Mixed passing perf + unverified failed hidden_states -> MUST NOT return 0; returns incomplete/2 with reason!
    res_unv = compare([base_perf], [cand_perf, hs_fail_unverified], rules=rules)
    assert res_unv["exit_code"] == 2
    assert res_unv["verdict"] == "incomplete"
    assert res_unv["passed"] is None
    assert len(res_unv["eval_hidden_states"]) == 1
    assert res_unv["eval_hidden_states"][0]["passed"] is False
    assert res_unv["eval_hidden_states"][0]["reference_verified"] is False
    assert any(
        "hidden_states" in r.lower() or "reference" in r.lower()
        for r in res_unv["incomparable_reasons"]
    )

    # 2. Verifiable reference matching baseline + passed=False -> fail/1!
    hs_fail_verified = build_eval_hidden_states_result_record(
        args=hs_args,
        serialized_comparisons=[
            {
                "shape_match": True,
                "total_values": 100,
                "differing_values": 5,
                "close_ratio": 0.95,
                "max_abs_diff": 0.25,
                "mean_abs_diff": 0.05,
                "rmse": 0.08,
                "cosine_similarity": 0.96,
            }
        ],
        passed=False,
        status="ok",
        reference_mode="live",
        reference_label="base",
        reference_version="v1",
    )
    res_fail = compare([base_perf], [cand_perf, hs_fail_verified], rules=rules)
    assert res_fail["exit_code"] == 1
    assert res_fail["verdict"] == "fail"
    assert res_fail["passed"] is False
    assert res_fail["eval_hidden_states"][0]["reference_verified"] is True

    # 3. Verifiable reference matching baseline + passed=True -> pass/0!
    hs_pass_verified = build_eval_hidden_states_result_record(
        args=hs_args,
        serialized_comparisons=[
            {
                "shape_match": True,
                "total_values": 100,
                "differing_values": 0,
                "close_ratio": 1.0,
                "max_abs_diff": 0.001,
                "mean_abs_diff": 0.0005,
                "rmse": 0.0006,
                "cosine_similarity": 0.99999,
            }
        ],
        passed=True,
        status="ok",
        reference_mode="live",
        reference_label="base",
        reference_version="v1",
    )
    res_pass = compare([base_perf], [cand_perf, hs_pass_verified], rules=rules)
    assert res_pass["exit_code"] == 0
    assert res_pass["verdict"] == "pass"
    assert res_pass["passed"] is True

    # 4. Mismatched reference + passed=True -> NEVER pass; returns incomplete/2!
    hs_wrong_ref = build_eval_hidden_states_result_record(
        args=hs_args,
        serialized_comparisons=[
            {
                "shape_match": True,
                "close_ratio": 1.0,
                "max_abs_diff": 0.0,
                "cosine_similarity": 1.0,
            }
        ],
        passed=True,
        status="ok",
        reference_mode="live",
        reference_label="unrelated-env",
        reference_version="v999",
    )
    res_wrong = compare([base_perf], [cand_perf, hs_wrong_ref], rules=rules)
    assert res_wrong["exit_code"] == 2
    assert res_wrong["verdict"] == "incomplete"
    assert res_wrong["passed"] is None

    # 5. Baseline-only hidden_states -> incomplete/2
    res_base_only = compare([base_perf, hs_pass_verified], [cand_perf], rules=rules)
    assert res_base_only["exit_code"] == 2
    assert res_base_only["verdict"] == "incomplete"

    # 6. Reading & rendering old reports containing eval_hidden_states requires ZERO numpy!
    base_file = tmp_path / "r05_base.jsonl"
    cand_file = tmp_path / "r05_cand.jsonl"
    append_result_record(base_file, base_perf)
    append_result_record(cand_file, cand_perf)
    append_result_record(cand_file, hs_fail_verified)

    no_numpy_script = (
        "import builtins, sys\n"
        "_orig = builtins.__import__\n"
        "def _block(name, *a, **kw):\n"
        "    if name == 'numpy' or name.startswith('numpy.'):\n"
        "        raise ImportError('numpy intentionally blocked')\n"
        "    return _orig(name, *a, **kw)\n"
        "builtins.__import__ = _block\n"
        "from ai_infra_bench.result import load_results\n"
        "from ai_infra_bench.compare import compare\n"
        "from ai_infra_bench.compare_cli import render_text_report\n"
        "from ai_infra_bench.compare_html import render_comparison_html\n"
        f"b = load_results({str(base_file)!r})\n"
        f"c = load_results({str(cand_file)!r})\n"
        "res = compare(b, c, rules={'max_throughput_drop_pct': 5.0})\n"
        "assert res['exit_code'] == 1, res\n"
        "txt = render_text_report(res)\n"
        "assert 'Hidden States' in txt or 'hidden_states' in txt.lower(), txt\n"
        "html = render_comparison_html(res)\n"
        "assert 'eval_hidden_states' in html\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", no_numpy_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_f01_cli_logits_duplicate_ambiguity_and_distinct_rounds_or_cases():
    """F01: CLI never silently overwrites duplicate logits captures; indistinguishable duplicates -> incomplete/2 in any order, distinct rounds/cases evaluate all."""
    base_rec = _logits_capture_record(
        label="base",
        atol=0.01,
        tokens=[
            {
                "token": "Paris",
                "logprob": -0.10,
                "top_logprobs": [{"token": "Paris", "logprob": -0.10}],
            }
        ],
    )
    cand_fail = _logits_capture_record(
        label="cand",
        atol=0.01,
        tokens=[
            {
                "token": "Paris",
                "logprob": -0.15,
                "top_logprobs": [{"token": "Paris", "logprob": -0.15}],
            }
        ],
    )
    cand_pass = _logits_capture_record(
        label="cand",
        atol=0.01,
        tokens=[
            {
                "token": "Paris",
                "logprob": -0.10,
                "top_logprobs": [{"token": "Paris", "logprob": -0.10}],
            }
        ],
    )

    # 1. Indistinguishable duplicate matching key -> incomplete/2 regardless of record order!
    res_fp = compare([base_rec], [cand_fail, cand_pass])
    res_pf = compare([base_rec], [cand_pass, cand_fail])
    for res in (res_fp, res_pf):
        assert res["verdict"] == "incomplete"
        assert res["exit_code"] == 2
        assert res["passed"] is None
        assert any(
            "ambiguous" in r.lower() or "duplicate" in r.lower()
            for r in res["incomparable_reasons"]
        )

    # 2. Distinct explicit rounds -> paired per round, both evaluated, fail/1 in any order!
    base_r1 = {**base_rec, "round": 1}
    base_r2 = {**base_rec, "round": 2}
    cand_r1_fail = {**cand_fail, "round": 1}
    cand_r2_pass = {**cand_pass, "round": 2}
    for cand_order in ([cand_r1_fail, cand_r2_pass], [cand_r2_pass, cand_r1_fail]):
        res_r = compare([base_r1, base_r2], cand_order)
        assert len(res_r["eval_logits"]) == 2
        assert res_r["verdict"] == "fail"
        assert res_r["exit_code"] == 1
        assert res_r["passed"] is False

    # 3. Distinct explicit cases -> both evaluated cleanly!
    base_c2 = {
        **base_rec,
        "workload": {
            **base_rec["workload"],
            "case_names": ["case_2"],
            "cases_digest": "sha256:logits2",
        },
    }
    cand_c2 = {
        **cand_pass,
        "workload": {
            **cand_pass["workload"],
            "case_names": ["case_2"],
            "cases_digest": "sha256:logits2",
        },
    }
    res_c = compare([base_rec, base_c2], [cand_c2, cand_fail])
    assert len(res_c["eval_logits"]) == 2
    assert res_c["verdict"] == "fail"
    assert res_c["exit_code"] == 1
