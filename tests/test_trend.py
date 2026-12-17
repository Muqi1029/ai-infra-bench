"""Tests for A09 multi-version historical trend analysis (CLI, aggregator, Studio parity)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from ai_infra_bench.monitor.storage import PlatformStore
from ai_infra_bench.result import SCHEMA_VERSION
from ai_infra_bench.trend import (
    TrendVersionInput,
    build_trend_report,
    load_trend_version_from_path,
    render_trend_json,
    render_trend_markdown,
    render_trend_text,
    summarize_trend,
    trend_versions_from_studio_sessions,
)
from ai_infra_bench.trend.cli import main as trend_cli_main


def _make_perf_record(
    *,
    label: str,
    timestamp: str,
    round_num: int = 1,
    repeat: int | None = None,
    model: str = "demo-model",
    out_tps: float = 100.0,
    ttft_p95: float = 120.0,
    tpot_p95: float = 20.0,
    e2e_p95: float = 500.0,
    ttft_p50: float | None = None,
    max_concurrency: int | None = 8,
    request_rate: float | None = None,
    seed: int = 42,
    gpu_count: int | None = 2,
    tp_size: int | None = 2,
    quantization: str | None = "fp16",
    server_args: dict | None = None,
    status: str = "ok",
    goodput_rps: float | None = None,
    goodput_slo_ms: dict[str, float] | None = None,
) -> dict:
    mode = (
        "qps+concurrency"
        if (request_rate is not None and max_concurrency is not None)
        else ("qps" if request_rate is not None else "concurrency")
    )
    workload: dict = {
        "name": "wl_1024_256",
        "mode": mode,
        "dataset": "random",
        "input_len": 1024,
        "output_len": 256,
        "random_range_ratio": 1.0,
        "cache_ratio": 0.0,
        "num_requests": 20,
        "max_concurrency": max_concurrency,
        "request_rate": request_rate,
        "burstiness": 1.0 if request_rate is not None else None,
        "seed": seed,
        "payload_digest": None,
        "sampling": {},
        "override_payload_digest": None,
        "warmup": {"enabled": True, "mode": "once", "requested": 2},
        "flush_cache": {"enabled": True},
        "goodput_slo_ms": goodput_slo_ms,
    }
    if repeat is not None:
        workload["repeat"] = repeat

    p50_ttft = ttft_p50 if ttft_p50 is not None else round(ttft_p95 * 0.85, 2)
    rev: dict = {
        "service_version": label,
        "engine": "sglang",
        "hardware": "H100",
        "quantization": quantization,
        "parallel": {"tp_size": tp_size} if tp_size is not None else {},
        "server_args": server_args or {},
    }
    if gpu_count is not None:
        rev["gpu_count"] = gpu_count

    summary: dict = {
        "total_requests": 20,
        "successful_requests": 20 if status == "ok" else 15,
        "failed_requests": 0 if status == "ok" else 5,
        "truncated_requests": 0,
        "failure_rate": 0.0 if status == "ok" else 0.25,
        "duration_s": 2.0,
        "request_throughput_rps": round(out_tps / 10.0, 4),
        "input_throughput_tps": round(out_tps * 4.0, 2),
        "output_throughput_tps": out_tps,
        "total_token_throughput_tps": round(out_tps * 5.0, 2),
    }
    if goodput_rps is not None:
        summary["request_goodput_rps"] = goodput_rps
        summary["request_goodput_rate"] = 0.9

    return {
        "schema_version": SCHEMA_VERSION,
        "aib_version": "0.1.0",
        "service_version": label,
        "timestamp": timestamp,
        "label": label,
        "kind": "performance",
        "model": model,
        "revision": rev,
        "workload": workload,
        "round": round_num,
        "status": status,
        "passed": None,
        "summary": summary,
        "metrics": {
            "ttft_ms": {
                "mean": round(ttft_p95 * 0.8, 2),
                "p50": p50_ttft,
                "p95": ttft_p95,
                "p99": round(ttft_p95 * 1.1, 2),
            },
            "tpot_ms": {
                "mean": round(tpot_p95 * 0.8, 2),
                "p50": round(tpot_p95 * 0.85, 2),
                "p95": tpot_p95,
                "p99": round(tpot_p95 * 1.1, 2),
            },
            "itl_ms": {
                "mean": round(tpot_p95 * 0.8, 2),
                "p50": round(tpot_p95 * 0.85, 2),
                "p95": tpot_p95,
                "p99": round(tpot_p95 * 1.1, 2),
            },
            "latency_ms": {
                "mean": round(e2e_p95 * 0.8, 2),
                "p50": round(e2e_p95 * 0.85, 2),
                "p95": e2e_p95,
                "p99": round(e2e_p95 * 1.1, 2),
            },
        },
        "legacy": False,
    }


def _make_dataset_record(
    *,
    label: str,
    timestamp: str,
    round_num: int = 1,
    case_states: list[tuple[str, str]],
    model: str = "demo-model",
    dataset: str = "gsm8k",
) -> dict:
    total = len(case_states)
    correct = sum(1 for _, st in case_states if st == "correct")
    wrong = sum(1 for _, st in case_states if st == "wrong")
    failed = sum(1 for _, st in case_states if st == "failed")
    acc = round(correct / total, 6) if total > 0 else 0.0
    samples = [
        {
            "sample_id": cid,
            "index": idx,
            "round": round_num,
            "status": st,
            "is_right": st == "correct",
            "is_failed": st == "failed",
            "is_truncated": False,
        }
        for idx, (cid, st) in enumerate(case_states)
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "aib_version": "0.1.0",
        "service_version": label,
        "timestamp": timestamp,
        "label": label,
        "kind": "eval_dataset",
        "model": model,
        "revision": {"service_version": label, "engine": "sglang", "gpu_count": 2},
        "workload": {
            "name": dataset,
            "dataset": dataset,
            "dataset_version": "v1",
            "num_shots": 0,
            "num_questions": total,
            "prompt_template_digest": "sha256:demo",
            "sampling": {"temperature": 0.0},
            "seed": 42,
        },
        "round": round_num,
        "status": "partial" if failed > 0 else "ok",
        "passed": None,
        "summary": {
            "total_requests": total,
            "successful_requests": total - failed,
            "failed_requests": failed,
            "correct_count": correct,
            "wrong_count": wrong,
            "truncated_requests": 0,
            "accuracy": acc,
            "wrong_rate": round(wrong / total, 6) if total > 0 else 0.0,
            "failed_rate": round(failed / total, 6) if total > 0 else 0.0,
            "truncated_rate": 0.0,
        },
        "metrics": {},
        "samples": samples,
        "legacy": False,
    }


def _write_version_dir(root: Path, name: str, records: list[dict]) -> Path:
    vdir = root / name
    vdir.mkdir(parents=True, exist_ok=True)
    perf = [r for r in records if r["kind"] == "performance"]
    corr = [r for r in records if r["kind"] != "performance"]
    if perf:
        (vdir / "performance.jsonl").write_text(
            "\n".join(json.dumps(r) for r in perf) + "\n", encoding="utf-8"
        )
    if corr:
        (vdir / "correctness.jsonl").write_text(
            "\n".join(json.dumps(r) for r in corr) + "\n", encoding="utf-8"
        )
    return vdir


def test_sequence_100_98_91_101_regression_recovery_and_gap(tmp_path: Path):
    """[100, 98, 91, 101] with --baseline v1 --max-throughput-drop-pct 5:
    v3 is FIRST triggered regression, v4 recovers; deleting a round from v3 yields gap + exit 2.
    """
    specs = [
        ("v1", "2026-12-10T10:00:00Z", 100.0),
        ("v2", "2026-12-11T10:00:00Z", 98.0),
        ("v3", "2026-12-12T10:00:00Z", 91.0),
        ("v4", "2026-12-13T10:00:00Z", 101.0),
    ]
    dirs: list[Path] = []
    for lbl, ts, tps in specs:
        recs = [
            _make_perf_record(
                label=lbl,
                timestamp=ts,
                round_num=r,
                repeat=3,
                out_tps=tps,
            )
            for r in (1, 2, 3)
        ]
        dirs.append(_write_version_dir(tmp_path, lbl, recs))

    out_json = tmp_path / "trend.json"
    code = trend_cli_main(
        [
            *(str(d) for d in dirs),
            "--baseline",
            "v1",
            "--max-throughput-drop-pct",
            "5",
            "--format",
            "json",
            "--output",
            str(out_json),
        ]
    )
    assert code == 1
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["status"] == "ok"
    assert report["verdict"] == "fail"
    assert report["passed"] is False
    assert report["exit_code"] == 1

    grp = report["groups"][0]
    assert grp["series"]["output_throughput_tps"] == [100.0, 98.0, 91.0, 101.0]

    pts = grp["points"]
    assert [p["verdict"] for p in pts] == ["observed", "pass", "fail", "pass"]
    assert (
        pts[2]["vs_baseline"]["deltas"]["output_throughput_tps"]["pct_change"] == -9.0
    )
    assert pts[3]["vs_baseline"]["deltas"]["output_throughput_tps"]["pct_change"] == 1.0

    first_reg = report["first_regression"]
    assert first_reg is not None
    assert first_reg["candidate_version_label"] == "v3"
    assert first_reg["baseline_version_label"] == "v1"
    assert first_reg["load_key"] == grp["load_key"]

    # Observation-only (no rules) returns exit 0, passed=None
    obs_code = trend_cli_main(
        [
            *(str(d) for d in dirs),
            "--baseline",
            "v1",
            "--format",
            "json",
            "--output",
            str(out_json),
        ]
    )
    assert obs_code == 0
    obs = json.loads(out_json.read_text(encoding="utf-8"))
    assert obs["status"] == "ok"
    assert obs["verdict"] == "observed"
    assert obs["passed"] is None

    # Delete round 2 from v3 -> visible gap, None break in series, status=incomplete, exit 2
    v3_lines = (dirs[2] / "performance.jsonl").read_text(encoding="utf-8").splitlines()
    (dirs[2] / "performance.jsonl").write_text(
        "\n".join([v3_lines[0], v3_lines[2]]) + "\n", encoding="utf-8"
    )
    gap_code = trend_cli_main(
        [
            *(str(d) for d in dirs),
            "--baseline",
            "v1",
            "--max-throughput-drop-pct",
            "5",
            "--required-rounds",
            "3",
            "--format",
            "json",
            "--output",
            str(out_json),
        ]
    )
    assert gap_code == 2
    gap_rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert gap_rep["status"] == "incomplete"
    assert gap_rep["verdict"] == "incomplete"
    assert gap_rep["passed"] is None
    assert gap_rep["exit_code"] == 2

    g_pts = gap_rep["groups"][0]["points"]
    assert g_pts[2]["gap"] is True
    assert g_pts[2]["status"] == "incomplete"
    assert any("missing" in r.lower() for r in g_pts[2]["gap_reasons"])
    assert gap_rep["groups"][0]["series"]["output_throughput_tps"] == [
        100.0,
        98.0,
        None,
        101.0,
    ]
    assert g_pts[3]["vs_baseline"]["status"] == "ok"
    assert g_pts[3]["vs_prev"]["status"] == "incomplete"


def test_constant_accuracy_swapped_case_regression(tmp_path: Path):
    """Equal aggregate accuracy (0.50 -> 0.50) with swapped case-1/case-2 is surfaced."""
    v1_dir = _write_version_dir(
        tmp_path,
        "v1",
        [
            _make_dataset_record(
                label="v1",
                timestamp="2026-12-10T10:00:00Z",
                case_states=[("case-1", "correct"), ("case-2", "wrong")],
            )
        ],
    )
    v2_dir = _write_version_dir(
        tmp_path,
        "v2",
        [
            _make_dataset_record(
                label="v2",
                timestamp="2026-12-11T10:00:00Z",
                case_states=[("case-1", "wrong"), ("case-2", "correct")],
            )
        ],
    )

    entries = [
        load_trend_version_from_path(v1_dir, input_order=0),
        load_trend_version_from_path(v2_dir, input_order=1),
    ]
    rep = build_trend_report(
        entries, baseline="v1", rules={"max_accuracy_drop_pp": 0.0}
    )
    assert rep["passed"] is True  # aggregate accuracy is 0.5 -> 0.5 (0 pp drop)
    grp = rep["groups"][0]
    assert grp["series"]["accuracy"] == [0.5, 0.5]
    assert grp["case_summary"]["regressed_cases"] == ["case-1"]
    assert grp["case_summary"]["improved_cases"] == ["case-2"]

    swaps = grp["case_summary"]["swapped_regressions"]
    assert len(swaps) >= 1
    assert swaps[0]["constant_accuracy"] is True
    assert swaps[0]["regressed_case_ids"] == ["case-1"]
    assert swaps[0]["improved_case_ids"] == ["case-2"]

    matrix = {row["case_id"]: row for row in grp["case_matrix"]}
    assert [h["status"] for h in matrix["case-1"]["history"]] == ["correct", "wrong"]
    assert matrix["case-1"]["regressed_vs_baseline"] is True
    assert [h["status"] for h in matrix["case-2"]["history"]] == ["wrong", "correct"]
    assert matrix["case-2"]["improved_vs_baseline"] is True

    # --require-case-id case-1 catches the regression (exit 1)
    code_req = trend_cli_main(
        [str(v1_dir), str(v2_dir), "--baseline", "v1", "--require-case-id", "case-1"]
    )
    assert code_req == 1

    # Execution error (status=failed) on required case yields exit 2 (never counted as wrong)
    v3_err = _write_version_dir(
        tmp_path,
        "v3_err",
        [
            _make_dataset_record(
                label="v3_err",
                timestamp="2026-12-12T10:00:00Z",
                case_states=[("case-1", "failed"), ("case-2", "correct")],
            )
        ],
    )
    code_err = trend_cli_main(
        [str(v1_dir), str(v3_err), "--baseline", "v1", "--require-case-id", "case-1"]
    )
    assert code_err == 2


def test_duplicate_submissions_out_of_order_seeds_and_modes_stay_distinct(
    tmp_path: Path,
):
    """Duplicate version names, out-of-order inputs, different seeds, and concurrency vs QPS vs mixed."""
    # Two separate directories both labeled "v2" (duplicate version name) + out-of-order timestamps
    d_v2_late = _write_version_dir(
        tmp_path,
        "sub_late_v2",
        [
            _make_perf_record(
                label="v2",
                timestamp="2026-12-12T12:00:00Z",
                out_tps=95.0,
                seed=42,
                max_concurrency=8,
                request_rate=None,
                quantization="fp8",
                server_args={"cuda_graph": False, "api_key": "sk-secret-value"},
            ),
            # Distinct seed
            _make_perf_record(
                label="v2",
                timestamp="2026-12-12T12:00:00Z",
                out_tps=96.0,
                seed=99,
                max_concurrency=8,
                request_rate=None,
            ),
            # QPS only
            _make_perf_record(
                label="v2",
                timestamp="2026-12-12T12:00:00Z",
                out_tps=88.0,
                seed=42,
                max_concurrency=None,
                request_rate=10.0,
            ),
            # Mixed QPS + concurrency
            _make_perf_record(
                label="v2",
                timestamp="2026-12-12T12:00:00Z",
                out_tps=84.0,
                seed=42,
                max_concurrency=8,
                request_rate=10.0,
            ),
        ],
    )
    d_v1 = _write_version_dir(
        tmp_path,
        "sub_v1",
        [
            _make_perf_record(
                label="v1",
                timestamp="2026-12-10T10:00:00Z",
                out_tps=100.0,
                seed=42,
                max_concurrency=8,
                request_rate=None,
                quantization="fp16",
                server_args={"cuda_graph": True},
            ),
        ],
    )
    d_v2_early = _write_version_dir(
        tmp_path,
        "sub_early_v2",
        [
            _make_perf_record(
                label="v2",
                timestamp="2026-12-11T10:00:00Z",
                out_tps=98.0,
                seed=42,
                max_concurrency=8,
                request_rate=None,
                quantization="fp16",
                server_args={"cuda_graph": True},
            ),
        ],
    )

    # Deliberately out-of-order inputs (simulating reverse pagination)
    entries = [
        load_trend_version_from_path(d_v2_late, input_order=0),
        load_trend_version_from_path(d_v1, input_order=1),
        load_trend_version_from_path(d_v2_early, input_order=2),
    ]
    rep = summarize_trend(entries, sort_by="time", baseline="v1")

    # Sorted chronologically: v1 (Dec 10) -> v2 early (Dec 11) -> v2 late (Dec 12)
    assert [v["version_label"] for v in rep["versions"]] == ["v1", "v2", "v2"]
    assert [v["timestamp"] for v in rep["versions"]] == [
        "2026-12-10T10:00:00Z",
        "2026-12-11T10:00:00Z",
        "2026-12-12T12:00:00Z",
    ]
    # Duplicate "v2" submissions keep distinct submission_ids and are never merged
    assert len({v["submission_id"] for v in rep["versions"]}) == 3

    # 4 distinct load groups: (seed=42 conc=8), (seed=99 conc=8), (qps=10), (qps=10+conc=8)
    assert len(rep["groups"]) == 4
    modes_and_seeds = {
        (
            g["conditions"]["mode"],
            g["conditions"]["seed"],
            g["conditions"]["max_concurrency"],
            g["conditions"]["request_rate"],
        )
        for g in rep["groups"]
    }
    assert modes_and_seeds == {
        ("concurrency", 42, 8, None),
        ("concurrency", 99, 8, None),
        ("qps", 42, None, 10.0),
        ("qps+concurrency", 42, 8, 10.0),
    }

    # Check hardware/launch_arg diffs and secret redaction
    main_grp = next(
        g
        for g in rep["groups"]
        if g["conditions"]["mode"] == "concurrency" and g["conditions"]["seed"] == 42
    )
    assert main_grp["series"]["output_throughput_tps"] == [100.0, 98.0, 95.0]
    diff_fields = {d["field"] for d in main_grp["hardware_diffs"]}
    assert "quantization" in diff_fields
    assert "launch_args.cuda_graph" in diff_fields
    rendered_json = render_trend_json(rep)
    assert "sk-secret-value" not in rendered_json

    # Ambiguous duplicate label baseline raises TrendError / CLI exit 2
    code_amb = trend_cli_main(
        [str(d_v2_late), str(d_v1), str(d_v2_early), "--baseline", "v2"]
    )
    assert code_amb == 2


def test_cli_vs_studio_parity_identical_numbers_and_verdict(tmp_path: Path):
    """Exact same multi-round dataset yields identical numbers and verdicts via offline CLI & Studio."""
    store = PlatformStore(tmp_path / "studio.db")
    try:
        version_specs = [
            (
                "v1",
                "2026-12-10T10:00:00Z",
                [(1, 140.0, 150.0), (2, 90.0, 95.0), (3, 100.0, 100.0)],
                [0.80, 0.90, 0.70],
            ),
            (
                "v2",
                "2026-12-11T10:00:00Z",
                [(1, 105.0, 110.0), (2, 98.0, 102.0), (3, 99.0, 105.0)],
                [0.80, 0.80, 0.80],
            ),
            (
                "v3",
                "2026-12-12T10:00:00Z",
                [(1, 95.0, 140.0), (2, 85.0, 120.0), (3, 91.0, 130.0)],
                [0.60, 0.70, 0.80],
            ),
        ]
        offline_entries: list[TrendVersionInput] = []
        session_ids: list[str] = []

        for idx, (lbl, ts_iso, perf_rounds, acc_rounds) in enumerate(version_specs):
            sess = store.upsert_online_session(
                base_url=f"http://127.0.0.1:{31000 + idx}",
                name=lbl,
                model="demo-model",
                revision=lbl,
                server_info={
                    "engine": "sglang",
                    "tp_size": 2,
                    "gpu_count": 2,
                    "quantization": "fp16",
                },
                hardware_info={"gpu_count": 2, "gpu_type": "H100"},
            )
            session_ids.append(sess["session_id"])
            job = store.create_job(
                session_id=sess["session_id"],
                job_type="suite",
                params={"suite": "parity"},
            )

            v1_records: list[dict] = []
            for rnum, tps, ttft in perf_rounds:
                rec = _make_perf_record(
                    label=lbl,
                    timestamp=ts_iso,
                    round_num=rnum,
                    repeat=3,
                    out_tps=tps,
                    ttft_p95=ttft,
                    tpot_p95=20.0,
                    e2e_p95=500.0,
                )
                v1_records.append(rec)
                yaml_rec = {
                    "label": lbl,
                    "timestamp": ts_iso,
                    "mode": "concurrency",
                    "max_concurrency": 8,
                    "peak_concurrency": 8,
                    "request_rate": "inf",
                    "summary": rec["summary"],
                    "metrics": rec["metrics"],
                }
                snap = {
                    "model": "demo-model",
                    "workload_name": "wl_1024_256",
                    "dataset": "random",
                    "input_len": 1024,
                    "output_len": 256,
                    "random_range_ratio": 1.0,
                    "cache_ratio": 0.0,
                    "num_requests": 20,
                    "seed": 42,
                    "num_warmup_requests": 2,
                    "disable_flush_cache": False,
                    "repeat": 3,
                }
                store.add_bench_run(
                    session_id=sess["session_id"],
                    job_id=job["job_id"],
                    yaml_record=yaml_rec,
                    workload="random 1024/256",
                    config_snapshot=snap,
                    round_num=rnum,
                )

            ds_snap = {
                "model": "demo-model",
                "dataset": "gsm8k",
                "dataset_version": "v1",
                "num_shots": 0,
                "num_questions": 2,
                "prompt_template_digest": "sha256:demo",
                "sampling": {"temperature": 0.0},
                "seed": 42,
            }
            for r_idx, acc in enumerate(acc_rounds, start=1):
                cases = [
                    {
                        "sample_id": "case-1",
                        "index": 0,
                        "round": r_idx,
                        "is_right": acc >= 0.5,
                        "is_failed": False,
                    },
                    {
                        "sample_id": "case-2",
                        "index": 1,
                        "round": r_idx,
                        "is_right": acc >= 0.8,
                        "is_failed": False,
                    },
                ]
                v1_records.append(
                    _make_dataset_record(
                        label=lbl,
                        timestamp=ts_iso,
                        round_num=r_idx,
                        case_states=[
                            ("case-1", "correct" if acc >= 0.5 else "wrong"),
                            ("case-2", "correct" if acc >= 0.8 else "wrong"),
                        ],
                    )
                )
                # Adjust summary accuracy to exact acc_rounds value for strict median parity
                v1_records[-1]["summary"]["accuracy"] = acc
                v1_records[-1]["summary"]["wrong_rate"] = round(1.0 - acc, 6)
                store.add_correctness_run(
                    session_id=sess["session_id"],
                    job_id=job["job_id"],
                    eval_type="dataset",
                    suite_name="gsm8k",
                    passed=None,
                    status="ok",
                    round_num=r_idx,
                    dataset_version="v1",
                    config_snapshot=ds_snap,
                    correct_rate=acc,
                    wrong_rate=round(1.0 - acc, 6),
                    failed_rate=0.0,
                    truncated_rate=0.0,
                    summary={"accuracy": acc, "total_requests": 2},
                    cases=cases,
                )

            vdir = _write_version_dir(tmp_path, f"off_{lbl}", v1_records)
            offline_entries.append(load_trend_version_from_path(vdir, input_order=idx))

        studio_entries = trend_versions_from_studio_sessions(store, session_ids)
        rules = {
            "max_throughput_drop_pct": 5.0,
            "max_ttft_increase_pct": 25.0,
            "max_accuracy_drop_pp": 5.0,
        }

        off_rep = build_trend_report(
            offline_entries,
            baseline="v1",
            rules=rules,
            gpu_price_per_hour=1.8,
            currency="CNY",
        )
        stu_rep = build_trend_report(
            studio_entries,
            baseline="v1",
            rules=rules,
            gpu_price_per_hour=1.8,
            currency="CNY",
        )

        assert off_rep["status"] == stu_rep["status"] == "ok"
        assert off_rep["verdict"] == stu_rep["verdict"] == "fail"
        assert off_rep["passed"] == stu_rep["passed"] is False
        assert off_rep["exit_code"] == stu_rep["exit_code"] == 1
        assert len(off_rep["groups"]) == len(stu_rep["groups"]) == 2

        for og, sg in zip(off_rep["groups"], stu_rep["groups"]):
            assert og["kind"] == sg["kind"]
            assert og["series"] == sg["series"]
            assert [p["verdict"] for p in og["points"]] == [
                p["verdict"] for p in sg["points"]
            ]
            assert [p["efficiency"] for p in og["points"]] == [
                p["efficiency"] for p in sg["points"]
            ]

        # Studio jump metadata populated on first_regression
        s_first = stu_rep["first_regression"]
        assert s_first is not None
        assert s_first["baseline_session_id"] == session_ids[0]
        assert s_first["candidate_session_id"] == session_ids[2]
        assert s_first["baseline_job_id"] is not None
        assert s_first["candidate_job_id"] is not None
        assert s_first["load_key"] is not None
        assert "/studio?view=compare" in s_first["ui_path"]
    finally:
        store.close()


def test_gpu_efficiency_and_cost_arithmetic():
    """2 GPUs, 1.8 CNY/gpu-hour, 1000 output tok/s -> 500.0 tok/s/GPU, 1.0 CNY/1M; missing/0 -> None."""
    r_valid = _make_perf_record(
        label="v1",
        timestamp="2026-12-10T10:00:00Z",
        out_tps=1000.0,
        gpu_count=2,
    )
    rep = build_trend_report(
        [TrendVersionInput(version_label="v1", records=[r_valid])],
        gpu_price_per_hour=1.8,
        currency="CNY",
    )
    eff = rep["groups"][0]["points"][0]["efficiency"]
    assert eff["throughput_per_gpu_tps"] == 500.0
    assert eff["cost_per_1m_output_tokens"] == 1.0
    assert eff["currency"] == "CNY"

    # Missing gpu_count -> None
    r_no_gpu = _make_perf_record(
        label="v_nogpu",
        timestamp="2026-12-10T10:00:00Z",
        out_tps=1000.0,
        gpu_count=None,
        tp_size=2,
    )
    rep_no_gpu = build_trend_report(
        [TrendVersionInput(version_label="v_nogpu", records=[r_no_gpu])],
        gpu_price_per_hour=1.8,
        currency="CNY",
    )
    eff_no_gpu = rep_no_gpu["groups"][0]["points"][0]["efficiency"]
    assert eff_no_gpu["throughput_per_gpu_tps"] is None
    assert eff_no_gpu["cost_per_1m_output_tokens"] is None

    # --gpu-count-override supplies gpu_count cleanly
    rep_override = build_trend_report(
        [TrendVersionInput(version_label="v_nogpu", records=[r_no_gpu])],
        gpu_price_per_hour=1.8,
        currency="CNY",
        gpu_count_override=2,
    )
    eff_override = rep_override["groups"][0]["points"][0]["efficiency"]
    assert eff_override["throughput_per_gpu_tps"] == 500.0
    assert eff_override["cost_per_1m_output_tokens"] == 1.0
    assert eff_override["gpu_count_source"] == "override"

    # Missing price -> per_gpu ok, cost is None
    rep_no_price = build_trend_report(
        [TrendVersionInput(version_label="v1", records=[r_valid])],
    )
    eff_no_price = rep_no_price["groups"][0]["points"][0]["efficiency"]
    assert eff_no_price["throughput_per_gpu_tps"] == 500.0
    assert eff_no_price["cost_per_1m_output_tokens"] is None

    # 0 tok/s -> both None (no ZeroDivisionError)
    r_zero = _make_perf_record(
        label="v_zero",
        timestamp="2026-12-10T10:00:00Z",
        out_tps=0.0,
        gpu_count=2,
    )
    rep_zero = build_trend_report(
        [TrendVersionInput(version_label="v_zero", records=[r_zero])],
        gpu_price_per_hour=1.8,
        currency="CNY",
    )
    eff_zero = rep_zero["groups"][0]["points"][0]["efficiency"]
    assert eff_zero["throughput_per_gpu_tps"] is None
    assert eff_zero["cost_per_1m_output_tokens"] is None


def test_trend_cli_help_lazy_imports():
    """ai_infra_bench.trend.cli:main(['--help']) must not import heavy optional deps."""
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
from ai_infra_bench.trend.cli import main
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
    assert "--max-throughput-drop-pct" in proc.stdout
    assert "--max-e2e-increase-pct" in proc.stdout


def test_examples_trend_and_renderers_smoke():
    """Verify bundled examples/trend/v1..v4 work across text, markdown, and json renderers."""
    example_dirs = [Path("examples/trend") / f"v{i}" for i in range(1, 5)]
    if not all(d.is_dir() for d in example_dirs):
        pytest.skip("examples/trend not present")

    entries = [
        load_trend_version_from_path(d, input_order=i)
        for i, d in enumerate(example_dirs)
    ]
    rep = build_trend_report(
        entries,
        baseline="v1",
        stat="p50",
        rules={"max_throughput_drop_pct": 5.0, "max_ttft_increase_pct": 15.0},
        gpu_price_per_hour=1.8,
        currency="CNY",
    )
    assert rep["exit_code"] == 1
    assert rep["first_regression"]["candidate_version_label"] == "v3"
    assert len(rep["swapped_regressions"]) >= 1

    txt = render_trend_text(rep)
    md = render_trend_markdown(rep)
    js = json.loads(render_trend_json(rep))
    assert "First Triggered Regression: v3" in txt
    assert "## First Triggered Regression" in md
    assert js["exit_code"] == 1
