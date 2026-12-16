"""T12 tests: unified comparison semantics across CLI, HTML, Studio, and plot-metrics."""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

from ai_infra_bench.compare import compare as cli_compare
from ai_infra_bench.compare_html import render_comparison_html
from ai_infra_bench.monitor.config import create_runtime_layout, write_runtime_config
from ai_infra_bench.monitor.registry_server import RegistryServer, _opener_for_url
from ai_infra_bench.monitor.shell import TargetRegistry
from ai_infra_bench.monitor.storage import PlatformStore
from ai_infra_bench.result import SCHEMA_VERSION
from ai_infra_bench.utils.draw import export_metric_tables_html


def _extract_embedded_json(html_text: str, script_id: str) -> dict:
    pattern = (
        rf'<script id="{re.escape(script_id)}" type="application/json">(.*?)</script>'
    )
    match = re.search(pattern, html_text, flags=re.DOTALL)
    assert match is not None, f"embedded JSON script #{script_id} not found"
    return json.loads(match.group(1))


def _make_perf_pair_inputs(
    *,
    label: str,
    model: str = "demo-model",
    input_len: int = 1024,
    output_len: int = 256,
    max_concurrency: int | None = 8,
    request_rate: float | None = None,
    round_num: int = 1,
    out_tps: float = 100.0,
    req_rps: float = 12.5,
    ttft_p95: float = 120.0,
    tpot_p95: float = 20.0,
    e2e_p95: float = 600.0,
    goodput_rps: float | None = None,
    goodput_slo: dict[str, float] | None = None,
    failed_requests: int = 0,
    total_requests: int = 20,
) -> tuple[dict, dict, dict]:
    """Build matched (schema_v1_record, studio_yaml_record, studio_config_snapshot)."""
    mode = (
        "qps+concurrency"
        if (request_rate is not None and max_concurrency is not None)
        else ("qps" if request_rate is not None else "concurrency")
    )
    successful = total_requests - failed_requests
    status = (
        "error" if successful <= 0 else ("partial" if failed_requests > 0 else "ok")
    )
    summary_yaml: dict = {
        "total_requests": total_requests,
        "successful_requests": successful,
        "failed_requests": failed_requests,
        "duration_s": 2.0,
        "output_throughput_tps": out_tps,
        "input_throughput_tps": out_tps * 4.0,
        "total_token_throughput_tps": out_tps * 5.0,
        "request_throughput_rps": req_rps,
    }
    if goodput_rps is not None:
        summary_yaml["request_goodput_rps"] = goodput_rps
        summary_yaml["request_goodput_pct"] = 90.0

    metrics = {
        "ttft_ms": {
            "mean": ttft_p95 * 0.8,
            "p50": ttft_p95 * 0.85,
            "p95": ttft_p95,
            "p99": ttft_p95 * 1.1,
        },
        "tpot_ms": {
            "mean": tpot_p95 * 0.8,
            "p50": tpot_p95 * 0.85,
            "p95": tpot_p95,
            "p99": tpot_p95 * 1.1,
        },
        "itl_ms": {
            "mean": tpot_p95 * 0.8,
            "p50": tpot_p95 * 0.85,
            "p95": tpot_p95,
            "p99": tpot_p95 * 1.1,
        },
        "latency_ms": {
            "mean": e2e_p95 * 0.8,
            "p50": e2e_p95 * 0.85,
            "p95": e2e_p95,
            "p99": e2e_p95 * 1.1,
        },
    }
    yaml_rec = {
        "label": label,
        "timestamp": "2026-12-15 10:00:00",
        "mode": mode,
        "max_concurrency": max_concurrency,
        "peak_concurrency": max_concurrency or 8,
        "request_rate": request_rate if request_rate is not None else "inf",
        "summary": summary_yaml,
        "metrics": metrics,
    }
    workload = {
        "name": f"wl_{input_len}_{output_len}",
        "dataset": "random",
        "input_len": input_len,
        "output_len": output_len,
        "random_range_ratio": 1.0,
        "cache_ratio": 0.0,
        "num_requests": total_requests,
        "mode": mode,
        "max_concurrency": max_concurrency,
        "peak_concurrency": max_concurrency or 8,
        "request_rate": request_rate,
        "burstiness": 1.0 if request_rate is not None else 1.0,
        "seed": 42,
        "payload_digest": None,
        "override_payload_digest": None,
        "warmup": {"enabled": True, "mode": "once", "requested": 2},
        "flush_cache": {"enabled": True},
        "goodput_slo_ms": goodput_slo,
    }
    v1_rec = {
        "schema_version": SCHEMA_VERSION,
        "aib_version": "0.1.0",
        "service_version": None,
        "timestamp": "2026-12-15T10:00:00Z",
        "label": label,
        "kind": "performance",
        "model": model,
        "revision": {},
        "workload": workload,
        "round": round_num,
        "status": status,
        "passed": None,
        "summary": {
            **summary_yaml,
            "failure_rate": failed_requests / total_requests,
            "request_goodput_rate": 0.9 if goodput_rps is not None else None,
        },
        "metrics": metrics,
    }
    snap = {
        "model": model,
        "workload_name": f"wl_{input_len}_{output_len}",
        "dataset": "random",
        "input_len": input_len,
        "output_len": output_len,
        "random_range_ratio": 1.0,
        "cache_ratio": 0.0,
        "num_requests": total_requests,
        "burstiness": 1.0,
        "seed": 42,
        "num_warmup_requests": 2,
        "disable_flush_cache": False,
        "goodput": (
            [f"{k}:{v:g}" for k, v in goodput_slo.items()] if goodput_slo else None
        ),
        "goodput_slo_ms": goodput_slo,
    }
    return v1_rec, yaml_rec, snap


def _make_dataset_record_v1(
    *,
    label: str,
    model: str = "demo-model",
    dataset: str = "gsm8k",
    round_num: int = 1,
    accuracy: float = 0.8,
) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "aib_version": "0.1.0",
        "service_version": None,
        "timestamp": "2026-12-15T10:00:00Z",
        "label": label,
        "kind": "eval_dataset",
        "model": model,
        "revision": {},
        "workload": {
            "dataset": dataset,
            "dataset_version": "v1",
            "num_shots": 0,
            "num_questions": 10,
            "prompt_template_digest": "abc",
            "sampling": {"temperature": 0.0},
            "seed": 42,
        },
        "round": round_num,
        "status": "ok",
        "passed": None,
        "summary": {
            "total_requests": 10,
            "successful_requests": 10,
            "failed_requests": 0,
            "accuracy": accuracy,
            "correct_rate": accuracy,
            "wrong_rate": round(1.0 - accuracy, 6),
            "failed_rate": 0.0,
            "truncated_rate": 0.0,
        },
        "metrics": {},
    }


def test_cli_html_and_studio_agree_on_pairing_rounds_medians_directions_and_verdict(
    tmp_path,
):
    """Same fixed multi-round dataset produces identical pairing, rounds, medians,
    directions, and regression verdict across CLI, HTML, and Studio API."""
    store = PlatformStore(tmp_path / "studio.db")
    try:
        s_base = store.upsert_online_session(
            base_url="http://127.0.0.1:30001",
            name="baseline",
            model="demo-model",
            revision="v1",
        )
        s_cand = store.upsert_online_session(
            base_url="http://127.0.0.1:30002",
            name="candidate",
            model="demo-model",
            revision="v2",
        )

        # Skewed 3 rounds to prove MEDIAN (not mean, not last-write overwrite):
        # Baseline throughput: [90, 100, 140] -> median 100.0 (mean would be 110.0, last would be 140.0)
        # Candidate throughput: [108, 120, 162] -> median 120.0 (+20.0%, improved)
        # Baseline TTFT P95: [95, 100, 150] -> median 100.0
        # Candidate TTFT P95: [110, 120, 180] -> median 120.0 (+20.0%, regressed)
        base_rounds_data = [(1, 140.0, 150.0), (2, 90.0, 95.0), (3, 100.0, 100.0)]
        cand_rounds_data = [(1, 162.0, 180.0), (2, 108.0, 110.0), (3, 120.0, 120.0)]

        base_v1: list[dict] = []
        cand_v1: list[dict] = []

        for rnum, tps, ttft in base_rounds_data:
            v1, yrec, snap = _make_perf_pair_inputs(
                label="baseline",
                round_num=rnum,
                out_tps=tps,
                req_rps=25.0,
                ttft_p95=ttft,
                tpot_p95=20.0,
                e2e_p95=500.0,
                goodput_rps=None,
            )
            base_v1.append(v1)
            store.add_bench_run(
                session_id=s_base["session_id"],
                yaml_record=yrec,
                workload="random 1024/256",
                config_snapshot=snap,
                round_num=rnum,
            )

        for rnum, tps, ttft in cand_rounds_data:
            v1, yrec, snap = _make_perf_pair_inputs(
                label="candidate",
                round_num=rnum,
                out_tps=tps,
                req_rps=30.0,
                ttft_p95=ttft,
                tpot_p95=18.0,
                e2e_p95=520.0,
                goodput_rps=None,
            )
            cand_v1.append(v1)
            store.add_bench_run(
                session_id=s_cand["session_id"],
                yaml_record=yrec,
                workload="random 1024/256",
                config_snapshot=snap,
                round_num=rnum,
            )

        # Dual-side dataset accuracy (3 rounds each -> median 0.80 vs 0.72 => -8.0 pp)
        ds_snap = {
            "model": "demo-model",
            "dataset": "gsm8k",
            "dataset_version": "v1",
            "num_shots": 0,
            "num_questions": 10,
            "prompt_template_digest": "abc",
            "sampling": {"temperature": 0.0},
            "seed": 42,
        }
        for rnum, acc in ((1, 0.90), (2, 0.80), (3, 0.70)):
            base_v1.append(
                _make_dataset_record_v1(label="baseline", round_num=rnum, accuracy=acc)
            )
            store.add_correctness_run(
                session_id=s_base["session_id"],
                eval_type="dataset",
                suite_name="gsm8k",
                passed=None,
                status="ok",
                round_num=rnum,
                dataset_version="v1",
                config_snapshot=ds_snap,
                correct_rate=acc,
                wrong_rate=round(1.0 - acc, 6),
                failed_rate=0.0,
                truncated_rate=0.0,
                summary={"accuracy": acc},
            )
        for rnum, acc in ((1, 0.72), (2, 0.60), (3, 0.85)):
            cand_v1.append(
                _make_dataset_record_v1(label="candidate", round_num=rnum, accuracy=acc)
            )
            store.add_correctness_run(
                session_id=s_cand["session_id"],
                eval_type="dataset",
                suite_name="gsm8k",
                passed=None,
                status="ok",
                round_num=rnum,
                dataset_version="v1",
                config_snapshot=ds_snap,
                correct_rate=acc,
                wrong_rate=round(1.0 - acc, 6),
                failed_rate=0.0,
                truncated_rate=0.0,
                summary={"accuracy": acc},
            )

        rules_fail = {
            "max_throughput_drop_pct": 5.0,
            "max_ttft_increase_pct": 10.0,
            "max_latency_increase_pct": 10.0,
            "max_accuracy_drop_pp": 5.0,
        }
        rules_pass = {
            "max_throughput_drop_pct": 5.0,
            "max_ttft_increase_pct": 20.0,  # Exact equality (20.0 <= 20.0) passes!
            "max_latency_increase_pct": 10.0,
            "max_accuracy_drop_pp": 8.0,  # Exact equality (8.0 <= 8.0) passes!
        }

        # 1. CLI compare
        cli_fail = cli_compare(base_v1, cand_v1, rules=rules_fail)
        # 2. HTML compare (embedded JSON must equal CLI JSON)
        html_doc = render_comparison_html(cli_fail)
        html_data = _extract_embedded_json(html_doc, "comparison-data")
        # 3. Studio compare
        studio_fail = store.compare_sessions(
            [s_base["session_id"], s_cand["session_id"]],
            stat="p95",
            rules=rules_fail,
        )

        # Verify pairing count & round counts match across CLI, HTML, and Studio
        assert len(cli_fail["performance"]) == 1
        assert len(html_data["performance"]) == 1
        assert len(studio_fail["matched"]) == 1

        c_perf = cli_fail["performance"][0]
        h_perf = html_data["performance"][0]
        s_perf = studio_fail["matched"][0]

        assert (
            c_perf["baseline_rounds"]
            == h_perf["baseline_rounds"]
            == s_perf["baseline_rounds"]
            == 3
        )
        assert (
            c_perf["candidate_rounds"]
            == h_perf["candidate_rounds"]
            == s_perf["candidate_rounds"]
            == 3
        )

        # Verify MEDIAN aggregation (100 -> 120 = +20%, NOT mean 110 and NOT overwrite 140)
        assert c_perf["metrics"]["output_throughput_tps"]["baseline"] == 100.0
        assert c_perf["metrics"]["output_throughput_tps"]["candidate"] == 120.0
        assert h_perf["metrics"]["output_throughput_tps"]["baseline"] == 100.0
        assert s_perf["output_throughput_tps"]["baseline"] == 100.0
        assert s_perf["output_throughput_tps"]["candidate"] == 120.0
        assert (
            c_perf["metrics"]["output_throughput_tps"]["direction"]
            == h_perf["metrics"]["output_throughput_tps"]["direction"]
            == s_perf["output_throughput_tps"]["direction"]
            == "improved"
        )
        assert c_perf["metrics"]["output_throughput_tps"]["pct_change"] == 20.0
        assert s_perf["output_throughput_tps"]["delta_pct"] == 20.0

        # TTFT P95: 100 -> 120 (+20%, regressed)
        assert (
            c_perf["metrics"]["ttft_ms.p95"]["baseline"]
            == s_perf["ttft_ms"]["p95"]["baseline"]
            == 100.0
        )
        assert (
            c_perf["metrics"]["ttft_ms.p95"]["candidate"]
            == s_perf["ttft_ms"]["p95"]["candidate"]
            == 120.0
        )
        assert (
            c_perf["metrics"]["ttft_ms.p95"]["direction"]
            == h_perf["metrics"]["ttft_ms.p95"]["direction"]
            == s_perf["ttft_ms"]["p95"]["direction"]
            == "regressed"
        )

        # Unconfigured Goodput MUST NOT fall back to request_throughput_rps (25.0 / 30.0)
        assert c_perf["goodput_status"] == "unconfigured"
        assert c_perf["metrics"]["request_goodput_rps"]["baseline"] is None
        assert c_perf["metrics"]["request_goodput_rps"]["candidate"] is None
        assert s_perf["goodput_rps"]["configured"] is False
        assert s_perf["goodput_rps"]["baseline"] is None
        assert s_perf["goodput_rps"]["candidate"] is None

        # Dual-side dataset accuracy (0.80 -> 0.72 = -8.0 pp, regressed)
        c_ds = cli_fail["eval_dataset"][0]
        s_ds = next(
            c for c in studio_fail["correctness"] if c["eval_type"] == "dataset"
        )
        assert c_ds["baseline_rounds"] == s_ds["baseline_rounds"] == 3
        assert c_ds["candidate_rounds"] == s_ds["candidate_rounds"] == 3
        assert (
            c_ds["metrics"]["accuracy"]["baseline"] == s_ds["baseline_accuracy"] == 0.8
        )
        assert (
            c_ds["metrics"]["accuracy"]["candidate"]
            == s_ds["candidate_accuracy"]
            == 0.72
        )
        assert (
            c_ds["metrics"]["accuracy"]["diff_pp"] == s_ds["accuracy_delta_pp"] == -8.0
        )
        assert (
            c_ds["metrics"]["accuracy"]["direction"] == s_ds["direction"] == "regressed"
        )

        # Identical regression verdict under failing rules
        assert (
            cli_fail["verdict"]
            == html_data["verdict"]
            == studio_fail["verdict"]
            == "fail"
        )
        assert cli_fail["passed"] is False and studio_fail["passed"] is False
        assert cli_fail["exit_code"] == studio_fail["exit_code"] == 1

        # Identical passing verdict at exact threshold equality
        cli_pass = cli_compare(base_v1, cand_v1, rules=rules_pass)
        studio_pass = store.compare_sessions(
            [s_base["session_id"], s_cand["session_id"]],
            stat="p95",
            rules=rules_pass,
        )
        assert cli_pass["verdict"] == studio_pass["verdict"] == "pass"
        assert cli_pass["passed"] is True and studio_pass["passed"] is True
        assert cli_pass["exit_code"] == studio_pass["exit_code"] == 0

        # Identical observed verdict with no rules
        cli_obs = cli_compare(base_v1, cand_v1)
        studio_obs = store.compare_sessions(
            [s_base["session_id"], s_cand["session_id"]],
            stat="p95",
        )
        assert cli_obs["verdict"] == studio_obs["verdict"] == "observed"
        assert cli_obs["passed"] is None and studio_obs["passed"] is None
        assert cli_obs["exit_code"] == studio_obs["exit_code"] == 0

        # Unconfigured Goodput + max_goodput_drop_pct => incomplete (exit_code 2) in both CLI & Studio
        cli_gp = cli_compare(base_v1, cand_v1, rules={"max_goodput_drop_pct": 5.0})
        studio_gp = store.compare_sessions(
            [s_base["session_id"], s_cand["session_id"]],
            stat="p95",
            rules={"max_goodput_drop_pct": 5.0},
        )
        assert cli_gp["verdict"] == studio_gp["verdict"] == "incomplete"
        assert cli_gp["exit_code"] == studio_gp["exit_code"] == 2
        assert cli_gp["passed"] is None and studio_gp["passed"] is None
    finally:
        store.close()


def test_mixed_concurrency_qps_different_input_lengths_and_missing_baseline(tmp_path):
    """Covers mixed concurrency+QPS, different input lengths, and missing baseline across CLI & Studio."""
    store = PlatformStore(tmp_path / "studio_edge.db")
    try:
        # --- Case 1: Mixed concurrency=8 AND qps=8.0 never mix ---
        s_b1 = store.upsert_online_session(
            base_url="http://127.0.0.1:31001", name="b1", model="m"
        )
        s_c1 = store.upsert_online_session(
            base_url="http://127.0.0.1:31002", name="c1", model="m"
        )

        b1_v1_c, b1_y_c, b1_s_c = _make_perf_pair_inputs(
            label="b1", model="m", max_concurrency=8, request_rate=None, out_tps=100.0
        )
        b1_v1_q, b1_y_q, b1_s_q = _make_perf_pair_inputs(
            label="b1", model="m", max_concurrency=None, request_rate=8.0, out_tps=200.0
        )
        c1_v1_c, c1_y_c, c1_s_c = _make_perf_pair_inputs(
            label="c1", model="m", max_concurrency=8, request_rate=None, out_tps=110.0
        )
        c1_v1_q, c1_y_q, c1_s_q = _make_perf_pair_inputs(
            label="c1", model="m", max_concurrency=None, request_rate=8.0, out_tps=220.0
        )
        for sid, y, s in (
            (s_b1["session_id"], b1_y_c, b1_s_c),
            (s_b1["session_id"], b1_y_q, b1_s_q),
            (s_c1["session_id"], c1_y_c, c1_s_c),
            (s_c1["session_id"], c1_y_q, c1_s_q),
        ):
            store.add_bench_run(
                session_id=sid,
                yaml_record=y,
                workload="random 1024/256",
                config_snapshot=s,
            )

        cli_mix = cli_compare([b1_v1_c, b1_v1_q], [c1_v1_c, c1_v1_q])
        studio_mix = store.compare_sessions([s_b1["session_id"], s_c1["session_id"]])
        assert len(cli_mix["performance"]) == 2
        assert len(studio_mix["matched"]) == 2
        assert {p["mode"] for p in studio_mix["matched"]} == {"concurrency", "qps"}
        assert sorted(
            p["output_throughput_tps"]["baseline"] for p in studio_mix["matched"]
        ) == [100.0, 200.0]

        # --- Case 2: Different input lengths (1024 vs 2048 at same c=8) NEVER pair ---
        s_b2 = store.upsert_online_session(
            base_url="http://127.0.0.1:31003", name="b2", model="m"
        )
        s_c2 = store.upsert_online_session(
            base_url="http://127.0.0.1:31004", name="c2", model="m"
        )
        b2_v1, b2_y, b2_s = _make_perf_pair_inputs(
            label="b2", model="m", input_len=1024, max_concurrency=8, out_tps=100.0
        )
        c2_v1, c2_y, c2_s = _make_perf_pair_inputs(
            label="c2", model="m", input_len=2048, max_concurrency=8, out_tps=110.0
        )
        store.add_bench_run(
            session_id=s_b2["session_id"],
            yaml_record=b2_y,
            workload="random 1024/256",
            config_snapshot=b2_s,
        )
        store.add_bench_run(
            session_id=s_c2["session_id"],
            yaml_record=c2_y,
            workload="random 2048/256",
            config_snapshot=c2_s,
        )

        cli_diff_len = cli_compare([b2_v1], [c2_v1])
        studio_diff_len = store.compare_sessions(
            [s_b2["session_id"], s_c2["session_id"]]
        )
        assert len(cli_diff_len["performance"]) == 0
        assert len(studio_diff_len["matched"]) == 0
        assert len(studio_diff_len["unmatched"]) == 2
        assert all(
            u["reason_code"] == "input_len_mismatch"
            for u in studio_diff_len["unmatched"]
        )
        assert cli_diff_len["verdict"] == studio_diff_len["verdict"] == "incomplete"
        assert cli_diff_len["exit_code"] == studio_diff_len["exit_code"] == 2
        assert cli_diff_len["passed"] is None and studio_diff_len["passed"] is None

        # --- Case 3: Missing baseline (empty baseline session, candidate has perf + accuracy) ---
        s_empty = store.upsert_online_session(
            base_url="http://127.0.0.1:31005", name="empty-base", model="m"
        )
        s_only = store.upsert_online_session(
            base_url="http://127.0.0.1:31006", name="only-cand", model="m"
        )
        store.add_bench_run(
            session_id=s_only["session_id"],
            yaml_record=c2_y,
            workload="random 2048/256",
            config_snapshot=c2_s,
        )
        store.add_correctness_run(
            session_id=s_only["session_id"],
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            correct_rate=0.85,
            summary={"accuracy": 0.85},
        )
        cli_no_base = cli_compare(
            [],
            [
                c2_v1,
                _make_dataset_record_v1(label="only-cand", model="m", accuracy=0.85),
            ],
            rules={"max_accuracy_drop_pp": 5.0},
        )
        studio_no_base = store.compare_sessions(
            [s_empty["session_id"], s_only["session_id"]],
            rules={"max_accuracy_drop_pp": 5.0},
        )
        assert cli_no_base["verdict"] == studio_no_base["verdict"] == "incomplete"
        assert cli_no_base["exit_code"] == studio_no_base["exit_code"] == 2
        assert cli_no_base["passed"] is None and studio_no_base["passed"] is None
        ds_row = next(
            c for c in studio_no_base["correctness"] if c["eval_type"] == "dataset"
        )
        assert ds_row["baseline_accuracy"] is None
        assert ds_row["candidate_accuracy"] == 0.85
        assert any(
            u.get("kind") == "eval_dataset" and u["side"] == "candidate"
            for u in studio_no_base["unmatched"]
        )
    finally:
        store.close()


def test_studio_http_api_compare_accepts_unified_rule_params(tmp_path):
    """GET /api/compare accepts max_latency_increase_pct & max_goodput_drop_pct matching CLI."""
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
    server = RegistryServer(registry, "127.0.0.1", 0)
    server.start()
    base_url = f"http://127.0.0.1:{server.port}"
    opener = _opener_for_url(base_url)

    try:
        sb = server.store.upsert_online_session(
            base_url="http://127.0.0.1:32001", name="base", model="m"
        )
        sc = server.store.upsert_online_session(
            base_url="http://127.0.0.1:32002", name="cand", model="m"
        )
        _, by, bs = _make_perf_pair_inputs(
            label="base",
            model="m",
            e2e_p95=500.0,
            goodput_rps=10.0,
            goodput_slo={"ttft": 200.0},
        )
        _, cy, cs = _make_perf_pair_inputs(
            label="cand",
            model="m",
            e2e_p95=600.0,
            goodput_rps=8.0,
            goodput_slo={"ttft": 200.0},
        )
        server.store.add_bench_run(
            session_id=sb["session_id"],
            yaml_record=by,
            workload="random 1024/256",
            config_snapshot=bs,
        )
        server.store.add_bench_run(
            session_id=sc["session_id"],
            yaml_record=cy,
            workload="random 1024/256",
            config_snapshot=cs,
        )

        url = (
            f"{base_url}/api/compare?sessions={sb['session_id']},{sc['session_id']}"
            "&stat=p95&max_latency_increase_pct=10&max_goodput_drop_pct=10"
        )
        with opener.open(urllib.request.Request(url), timeout=5) as resp:
            assert resp.status == 200
            doc = json.loads(resp.read().decode("utf-8"))

        assert doc["verdict"] == "fail"
        assert doc["exit_code"] == 1
        assert doc["passed"] is False
        triggered = {t["rule"] for t in doc["triggered_rules"]}
        assert {"max_latency_increase_pct", "max_goodput_drop_pct"} <= triggered
    finally:
        server.stop()


def test_plot_metrics_uses_median_and_separates_workloads_and_axes_and_goodput(
    tmp_path,
):
    """Legacy plot-metrics report uses median across rounds, supports schema v1 JSONL,
    never mixes different input lengths or concurrency/QPS, and never fakes Goodput."""
    jsonl_path = tmp_path / "suite_mixed.jsonl"
    records = [
        # 3 rounds at c=8, 1024/256 -> median of [90, 100, 140] = 100.0 (NOT mean 110.0)
        _make_perf_pair_inputs(
            label="v1",
            input_len=1024,
            output_len=256,
            max_concurrency=8,
            round_num=1,
            out_tps=90.0,
            req_rps=15.0,
        )[0],
        _make_perf_pair_inputs(
            label="v1",
            input_len=1024,
            output_len=256,
            max_concurrency=8,
            round_num=2,
            out_tps=100.0,
            req_rps=16.0,
        )[0],
        _make_perf_pair_inputs(
            label="v1",
            input_len=1024,
            output_len=256,
            max_concurrency=8,
            round_num=3,
            out_tps=140.0,
            req_rps=17.0,
        )[0],
        # Same label, DIFFERENT input length (2048/256) at same c=8 -> MUST NOT mix!
        _make_perf_pair_inputs(
            label="v1",
            input_len=2048,
            output_len=256,
            max_concurrency=8,
            round_num=1,
            out_tps=60.0,
            req_rps=9.0,
        )[0],
        # Same label, QPS mode (qps=8.0) on 1024/256 -> MUST NOT mix with c=8!
        _make_perf_pair_inputs(
            label="v1",
            input_len=1024,
            output_len=256,
            max_concurrency=None,
            request_rate=8.0,
            round_num=1,
            out_tps=180.0,
            req_rps=8.0,
        )[0],
        # Non-performance record in mixed JSONL should be skipped safely
        _make_dataset_record_v1(label="v1", accuracy=0.8),
    ]
    jsonl_path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )

    out_html = tmp_path / "plot.html"
    export_metric_tables_html(jsonl_path, out_html)
    doc = out_html.read_text(encoding="utf-8")
    assert "function medianValue" in doc
    assert "function runMatchKey" in doc

    page_data = _extract_embedded_json(doc, "metrics-data")
    assert page_data["aggregation_method"] == "median"
    # Three distinct disambiguated series (1024 conc, 2048 conc, 1024 qps)
    assert len(page_data["labels"]) == 3

    summary_metrics = {m["name"]: m for m in page_data["categories"][0]["metrics"]}
    out_series = summary_metrics["Output throughput"]["series"]
    lbl_1024_c = next(
        l for l in page_data["labels"] if "1024/256" in l and "concurrency" in l
    )
    lbl_2048_c = next(
        l for l in page_data["labels"] if "2048/256" in l and "concurrency" in l
    )
    lbl_1024_q = next(l for l in page_data["labels"] if "1024/256" in l and "qps" in l)

    # Exact median = 100.0 (NOT arithmetic mean 110.0)
    assert out_series[lbl_1024_c] == [{"x": 8.0, "y": 100.0, "concurrency": 8.0}]
    assert out_series[lbl_2048_c] == [{"x": 8.0, "y": 60.0, "concurrency": 8.0}]
    assert out_series[lbl_1024_q][0]["y"] == 180.0
    assert out_series[lbl_1024_q][0]["qps"] == 8.0

    # Python-aggregated runs carry round counts & unconfigured Goodput = None (NOT req_rps)
    agg_1024_c = next(
        r for r in page_data["aggregated_runs"] if r["label"] == lbl_1024_c
    )
    assert agg_1024_c["rounds"] == 3
    assert agg_1024_c["Output throughput"] == 100.0
    assert agg_1024_c["goodput_configured"] is False
    assert agg_1024_c["Request goodput"] is None


def test_r02_workload_digest_mismatch_unmatched_verdict_and_precision_parity(tmp_path):
    """R02: payload_digest, override_payload_digest, unilateral extra workload, and full-precision rule checks agree across CLI and Studio."""
    store = PlatformStore(tmp_path / "r02.db")
    try:
        rules = {"max_throughput_drop_pct": 5.0}

        # Case 1: Only payload_digest differs -> must NOT match, both CLI and Studio return incomplete/2
        sb1 = store.upsert_online_session(
            base_url="http://127.0.0.1:33001",
            name="b1",
            model="demo-model",
            force_new=True,
        )
        sc1 = store.upsert_online_session(
            base_url="http://127.0.0.1:33002",
            name="c1",
            model="demo-model",
            force_new=True,
        )
        bv1, by1, bs1 = _make_perf_pair_inputs(label="b1", out_tps=100.0)
        cv1, cy1, cs1 = _make_perf_pair_inputs(label="c1", out_tps=100.0)
        bv1["workload"]["payload_digest"] = "sha256:aaaa"
        cv1["workload"]["payload_digest"] = "sha256:bbbb"
        bs1["payload_digest"] = "sha256:aaaa"
        cs1["payload_digest"] = "sha256:bbbb"
        store.add_bench_run(
            session_id=sb1["session_id"],
            yaml_record=by1,
            workload="random 1024/256",
            config_snapshot=bs1,
        )
        store.add_bench_run(
            session_id=sc1["session_id"],
            yaml_record=cy1,
            workload="random 1024/256",
            config_snapshot=cs1,
        )

        cli_p = cli_compare([bv1], [cv1], rules=rules)
        stu_p = store.compare_sessions(
            [sb1["session_id"], sc1["session_id"]], rules=rules, view="summary"
        )
        assert len(cli_p["performance"]) == 0 and len(stu_p["matched"]) == 0
        assert cli_p["verdict"] == stu_p["verdict"] == "incomplete"
        assert cli_p["exit_code"] == stu_p["exit_code"] == 2
        assert cli_p["passed"] is None and stu_p["passed"] is None
        assert any("payload_digest" in r for r in cli_p["incomparable_reasons"])
        assert any(
            "payload_digest" in (u.get("reason_code", "") + " " + u.get("reason", ""))
            for u in stu_p["unmatched"]
        )

        # Case 2: Only override_payload_digest differs -> must NOT match, both return incomplete/2
        sb2 = store.upsert_online_session(
            base_url="http://127.0.0.1:33003",
            name="b2",
            model="demo-model",
            force_new=True,
        )
        sc2 = store.upsert_online_session(
            base_url="http://127.0.0.1:33004",
            name="c2",
            model="demo-model",
            force_new=True,
        )
        bv2, by2, bs2 = _make_perf_pair_inputs(label="b2", out_tps=100.0)
        cv2, cy2, cs2 = _make_perf_pair_inputs(label="c2", out_tps=100.0)
        bv2["workload"]["override_payload_digest"] = "sha256:1111"
        cv2["workload"]["override_payload_digest"] = "sha256:2222"
        bs2["override_payload_digest"] = "sha256:1111"
        cs2["override_payload_digest"] = "sha256:2222"
        store.add_bench_run(
            session_id=sb2["session_id"],
            yaml_record=by2,
            workload="random 1024/256",
            config_snapshot=bs2,
        )
        store.add_bench_run(
            session_id=sc2["session_id"],
            yaml_record=cy2,
            workload="random 1024/256",
            config_snapshot=cs2,
        )

        cli_o = cli_compare([bv2], [cv2], rules=rules)
        stu_o = store.compare_sessions(
            [sb2["session_id"], sc2["session_id"]], rules=rules, view="summary"
        )
        assert len(cli_o["performance"]) == 0 and len(stu_o["matched"]) == 0
        assert cli_o["verdict"] == stu_o["verdict"] == "incomplete"
        assert cli_o["exit_code"] == stu_o["exit_code"] == 2
        assert cli_o["passed"] is None and stu_o["passed"] is None
        assert any(
            "override_payload_digest" in r for r in cli_o["incomparable_reasons"]
        )
        assert any(
            "override_payload_digest"
            in (u.get("reason_code", "") + " " + u.get("reason", ""))
            for u in stu_o["unmatched"]
        )

        # Case 3: Extra unilateral baseline load point (input_len=256) -> 1 matched, 1 unmatched, incomplete/2; scoped filter -> pass/0
        sb3 = store.upsert_online_session(
            base_url="http://127.0.0.1:33005",
            name="b3",
            model="demo-model",
            force_new=True,
        )
        sc3 = store.upsert_online_session(
            base_url="http://127.0.0.1:33006",
            name="c3",
            model="demo-model",
            force_new=True,
        )
        bv3_a, by3_a, bs3_a = _make_perf_pair_inputs(
            label="b3", input_len=1024, out_tps=100.0
        )
        bv3_extra, by3_extra, bs3_extra = _make_perf_pair_inputs(
            label="b3", input_len=256, out_tps=100.0
        )
        cv3_a, cy3_a, cs3_a = _make_perf_pair_inputs(
            label="c3", input_len=1024, out_tps=100.0
        )
        store.add_bench_run(
            session_id=sb3["session_id"],
            yaml_record=by3_a,
            workload="random 1024/256",
            config_snapshot=bs3_a,
        )
        store.add_bench_run(
            session_id=sb3["session_id"],
            yaml_record=by3_extra,
            workload="random 256/256",
            config_snapshot=bs3_extra,
        )
        store.add_bench_run(
            session_id=sc3["session_id"],
            yaml_record=cy3_a,
            workload="random 1024/256",
            config_snapshot=cs3_a,
        )

        cli_u = cli_compare([bv3_a, bv3_extra], [cv3_a], rules=rules)
        stu_u = store.compare_sessions(
            [sb3["session_id"], sc3["session_id"]], rules=rules, view="summary"
        )
        assert len(cli_u["performance"]) == 1 and len(stu_u["matched"]) == 1
        assert len(cli_u["unmatched"]) == 1 and len(stu_u["unmatched"]) == 1
        assert cli_u["verdict"] == stu_u["verdict"] == "incomplete"
        assert cli_u["exit_code"] == stu_u["exit_code"] == 2
        assert cli_u["passed"] is None and stu_u["passed"] is None

        # Explicitly filter to the complete matched workload -> pass/0
        cli_scoped = cli_compare([bv3_a], [cv3_a], rules=rules)
        stu_scoped = store.compare_sessions(
            [sb3["session_id"], sc3["session_id"]],
            workload="wl_1024_256",
            rules=rules,
            view="summary",
        )
        assert cli_scoped["verdict"] == stu_scoped["verdict"] == "pass"
        assert cli_scoped["exit_code"] == stu_scoped["exit_code"] == 0
        assert cli_scoped["passed"] is True and stu_scoped["passed"] is True

        # Case 4: Precision boundary — 100 -> 95.0 passes 5%, 100 -> 94.99999 FAILS 5% in both CLI and Studio
        sb4 = store.upsert_online_session(
            base_url="http://127.0.0.1:33007",
            name="b4",
            model="demo-model",
            force_new=True,
        )
        sc4_eq = store.upsert_online_session(
            base_url="http://127.0.0.1:33008",
            name="c4-eq",
            model="demo-model",
            force_new=True,
        )
        sc4_fail = store.upsert_online_session(
            base_url="http://127.0.0.1:33009",
            name="c4-fail",
            model="demo-model",
            force_new=True,
        )
        bv4, by4, bs4 = _make_perf_pair_inputs(label="b4", out_tps=100.0)
        cv4_eq, cy4_eq, cs4_eq = _make_perf_pair_inputs(label="c4-eq", out_tps=95.0)
        cv4_fail, cy4_fail, cs4_fail = _make_perf_pair_inputs(
            label="c4-fail", out_tps=94.99999
        )
        store.add_bench_run(
            session_id=sb4["session_id"],
            yaml_record=by4,
            workload="random 1024/256",
            config_snapshot=bs4,
        )
        store.add_bench_run(
            session_id=sc4_eq["session_id"],
            yaml_record=cy4_eq,
            workload="random 1024/256",
            config_snapshot=cs4_eq,
        )
        store.add_bench_run(
            session_id=sc4_fail["session_id"],
            yaml_record=cy4_fail,
            workload="random 1024/256",
            config_snapshot=cs4_fail,
        )

        cli_eq = cli_compare([bv4], [cv4_eq], rules=rules)
        stu_eq = store.compare_sessions(
            [sb4["session_id"], sc4_eq["session_id"]], rules=rules, view="summary"
        )
        assert cli_eq["verdict"] == stu_eq["verdict"] == "pass"
        assert cli_eq["exit_code"] == stu_eq["exit_code"] == 0
        assert cli_eq["passed"] is True and stu_eq["passed"] is True

        cli_just_over = cli_compare([bv4], [cv4_fail], rules=rules)
        stu_just_over = store.compare_sessions(
            [sb4["session_id"], sc4_fail["session_id"]], rules=rules, view="summary"
        )
        assert cli_just_over["verdict"] == stu_just_over["verdict"] == "fail"
        assert cli_just_over["exit_code"] == stu_just_over["exit_code"] == 1
        assert cli_just_over["passed"] is False and stu_just_over["passed"] is False
    finally:
        store.close()


def test_r04_multi_round_accuracy_and_case_evidence_parity(tmp_path):
    """R04: 10 questions/round, baseline [8,8,8], candidate [7,7,10], max_accuracy_drop_pp=5.

    CLI per-round JSONL, Studio single-record summary.rounds, and Studio 3-record per-round job
    MUST ALL return 80% -> 70%, -10.0 pp, fail/1, 3 rounds, 30 paired, 2 regressed, 2 improved,
    invariant to write order, with drilldown tracing to the exact rounds, and flagging missing/duplicate rounds.
    """
    layout = create_runtime_layout(tmp_path / "r04_runtime")
    write_runtime_config(layout, [], "127.0.0.1", 19090, 13000, "5s")
    registry = TargetRegistry(
        [],
        layout.prometheus_config,
        "5s",
        "/metrics",
        "http://127.0.0.1:19090",
        sd_file_path=layout.targets_sd_path,
    )
    server = RegistryServer(registry, "127.0.0.1", 0)
    server.start()
    base_url = f"http://127.0.0.1:{server.port}"
    opener = _opener_for_url(base_url)

    def _round_cases(rnum: int, right_count: int) -> list[dict]:
        return [
            {
                "sample_id": f"q_{i}",
                "index": i,
                "round": rnum,
                "status": "correct" if i < right_count else "wrong",
                "is_right": i < right_count,
                "is_failed": False,
                "is_truncated": False,
                "prompt": f"Question {i}",
                "expected": str(i),
                "answer_text": str(i) if i < right_count else "wrong",
            }
            for i in range(10)
        ]

    base_counts = [8, 8, 8]
    cand_counts = [7, 7, 10]
    ds_snap = {
        "model": "demo-model",
        "dataset": "gsm8k",
        "dataset_version": "v1",
        "num_shots": 0,
        "num_questions": 10,
        "prompt_template_digest": "abc",
        "sampling": {"temperature": 0.0},
        "seed": 42,
    }
    rules = {"max_accuracy_drop_pp": 5.0}

    try:
        # 1. CLI per-round JSONL (and reversed order)
        base_v1 = [
            {
                **_make_dataset_record_v1(
                    label="base", round_num=idx + 1, accuracy=cnt / 10.0
                ),
                "samples": _round_cases(idx + 1, cnt),
            }
            for idx, cnt in enumerate(base_counts)
        ]
        cand_v1 = [
            {
                **_make_dataset_record_v1(
                    label="cand", round_num=idx + 1, accuracy=cnt / 10.0
                ),
                "samples": _round_cases(idx + 1, cnt),
            }
            for idx, cnt in enumerate(cand_counts)
        ]
        cli_res = cli_compare(base_v1, cand_v1, rules=rules)
        cli_rev = cli_compare(
            list(reversed(base_v1)), [cand_v1[2], cand_v1[0], cand_v1[1]], rules=rules
        )
        assert cli_res == cli_rev
        assert (
            cli_res["verdict"] == "fail"
            and cli_res["exit_code"] == 1
            and cli_res["passed"] is False
        )
        c_ds = cli_res["eval_dataset"][0]
        assert c_ds["metrics"]["accuracy"]["baseline"] == 0.8
        assert c_ds["metrics"]["accuracy"]["candidate"] == 0.7
        assert c_ds["metrics"]["accuracy"]["diff_pp"] == -10.0
        assert c_ds["sample_diff"]["total_paired"] == 30
        assert c_ds["sample_diff"]["correct_to_wrong_count"] == 2
        assert c_ds["sample_diff"]["wrong_to_correct_count"] == 2

        # 2. Studio runner single DB record with summary.rounds + 30 cases (out-of-order round array)
        sa1 = server.store.upsert_online_session(
            base_url="http://10.4.1.1:30000",
            name="r04-b1",
            model="demo-model",
            force_new=True,
        )["session_id"]
        sb1 = server.store.upsert_online_session(
            base_url="http://10.4.1.2:30000",
            name="r04-c1",
            model="demo-model",
            force_new=True,
        )["session_id"]
        ja1 = server.store.create_job(
            sa1, "eval_dataset", {"evals": ["gsm8k"], "repeat": 3}
        )["job_id"]
        jb1 = server.store.create_job(
            sb1, "eval_dataset", {"evals": ["gsm8k"], "repeat": 3}
        )["job_id"]

        def _build_single_row_summary(
            counts: list[int], order: list[int]
        ) -> tuple[dict, list[dict]]:
            rounds_list = []
            all_cases = []
            for r_idx in order:
                cnt = counts[r_idx]
                rnum = r_idx + 1
                rounds_list.append(
                    {
                        "round": rnum,
                        "status": "ok",
                        "total_requests": 10,
                        "successful_requests": 10,
                        "failed_requests": 0,
                        "correct_count": cnt,
                        "wrong_count": 10 - cnt,
                        "truncated_requests": 0,
                        "correct_rate": cnt / 10.0,
                        "wrong_rate": (10 - cnt) / 10.0,
                        "failed_rate": 0.0,
                        "truncated_rate": 0.0,
                    }
                )
                all_cases.extend(_round_cases(rnum, cnt))
            pooled_corr = sum(counts)
            return {
                "repeat": 3,
                "total_requests": 30,
                "successful_requests": 30,
                "failed_requests": 0,
                "correct_count": pooled_corr,
                "wrong_count": 30 - pooled_corr,
                "truncated_requests": 0,
                "rounds": rounds_list,
            }, all_cases

        sum_b1, cases_b1 = _build_single_row_summary(base_counts, [2, 0, 1])
        sum_c1, cases_c1 = _build_single_row_summary(cand_counts, [2, 0, 1])
        server.store.add_correctness_run(
            session_id=sa1,
            job_id=ja1,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            status="ok",
            dataset_version="v1",
            config_snapshot=ds_snap,
            correct_rate=sum(base_counts) / 30.0,
            wrong_rate=1 - sum(base_counts) / 30.0,
            failed_rate=0.0,
            truncated_rate=0.0,
            summary=sum_b1,
            cases=cases_b1,
        )
        server.store.add_correctness_run(
            session_id=sb1,
            job_id=jb1,
            eval_type="dataset",
            suite_name="gsm8k",
            passed=None,
            status="ok",
            dataset_version="v1",
            config_snapshot=ds_snap,
            correct_rate=sum(cand_counts) / 30.0,
            wrong_rate=1 - sum(cand_counts) / 30.0,
            failed_rate=0.0,
            truncated_rate=0.0,
            summary=sum_c1,
            cases=cases_c1,
        )

        # 3. Studio same job split into 3 per-round DB records (written out of order: 3, 1, 2)
        sa2 = server.store.upsert_online_session(
            base_url="http://10.4.2.1:30000",
            name="r04-b2",
            model="demo-model",
            force_new=True,
        )["session_id"]
        sb2 = server.store.upsert_online_session(
            base_url="http://10.4.2.2:30000",
            name="r04-c2",
            model="demo-model",
            force_new=True,
        )["session_id"]
        ja2 = server.store.create_job(
            sa2, "eval_dataset", {"evals": ["gsm8k"], "repeat": 3}
        )["job_id"]
        jb2 = server.store.create_job(
            sb2, "eval_dataset", {"evals": ["gsm8k"], "repeat": 3}
        )["job_id"]
        for r_idx in (2, 0, 1):
            rnum = r_idx + 1
            b_cnt = base_counts[r_idx]
            c_cnt = cand_counts[r_idx]
            server.store.add_correctness_run(
                session_id=sa2,
                job_id=ja2,
                eval_type="dataset",
                suite_name="gsm8k",
                passed=None,
                status="ok",
                round_num=rnum,
                dataset_version="v1",
                config_snapshot=ds_snap,
                correct_rate=b_cnt / 10.0,
                wrong_rate=(10 - b_cnt) / 10.0,
                failed_rate=0.0,
                truncated_rate=0.0,
                summary={"total_requests": 10, "correct_count": b_cnt},
                cases=_round_cases(rnum, b_cnt),
            )
            server.store.add_correctness_run(
                session_id=sb2,
                job_id=jb2,
                eval_type="dataset",
                suite_name="gsm8k",
                passed=None,
                status="ok",
                round_num=rnum,
                dataset_version="v1",
                config_snapshot=ds_snap,
                correct_rate=c_cnt / 10.0,
                wrong_rate=(10 - c_cnt) / 10.0,
                failed_rate=0.0,
                truncated_rate=0.0,
                summary={"total_requests": 10, "correct_count": c_cnt},
                cases=_round_cases(rnum, c_cnt),
            )

        for sid_a, sid_b in ((sa1, sb1), (sa2, sb2)):
            with opener.open(
                f"{base_url}/api/compare?sessions={sid_a},{sid_b}&max_accuracy_drop_pp=5&view=summary",
                timeout=5,
            ) as resp:
                assert resp.status == 200
                doc = json.loads(resp.read().decode("utf-8"))
            assert doc["verdict"] == "fail"
            assert doc["exit_code"] == 1
            assert doc["passed"] is False
            ds = doc["correctness"][0]
            assert ds["baseline_accuracy"] == 0.8
            assert ds["candidate_accuracy"] == 0.7
            assert ds["accuracy_delta_pp"] == -10.0
            assert ds["baseline_rounds"] == 3
            assert ds["candidate_rounds"] == 3
            assert ds["rounds"] == [1, 2, 3]
            assert ds["paired_count"] == 30
            assert ds["regressed"] == 2
            assert ds["improved"] == 2
            assert ds["missing"] == 0
            assert ds["pooled_baseline_accuracy"] == 0.8
            assert ds["pooled_candidate_accuracy"] == 0.8

            # Drilldown using the exact eval_id set returned by summary traces to exact rounds!
            c_eids = ds["candidate_eval_ids"]
            b_eids = ds["baseline_eval_ids"]
            reg_url = (
                f"{base_url}/api/evals/{c_eids[0]}/cases?"
                f"eval_ids={','.join(c_eids)}&baseline_eval_ids={','.join(b_eids)}&change=regressed&limit=20"
            )
            with opener.open(reg_url, timeout=5) as resp:
                reg_doc = json.loads(resp.read().decode("utf-8"))
            assert reg_doc["total"] == 2
            assert {(c["round"], c["sample_id"]) for c in reg_doc["cases"]} == {
                (1, "q_7"),
                (2, "q_7"),
            }

            imp_url = (
                f"{base_url}/api/evals/{c_eids[0]}/cases?"
                f"eval_ids={','.join(c_eids)}&baseline_eval_ids={','.join(b_eids)}&change=improved&limit=20"
            )
            with opener.open(imp_url, timeout=5) as resp:
                imp_doc = json.loads(resp.read().decode("utf-8"))
            assert imp_doc["total"] == 2
            assert {(c["round"], c["sample_id"]) for c in imp_doc["cases"]} == {
                (3, "q_8"),
                (3, "q_9"),
            }

        # 4. Missing round & duplicate round must BOTH be reported and yield incomplete/2 in CLI & Studio
        cli_miss = cli_compare(base_v1, cand_v1[:2], rules=rules)
        assert cli_miss["verdict"] == "incomplete" and cli_miss["exit_code"] == 2
        assert any(
            "round" in r.lower() or "missing" in r.lower()
            for r in cli_miss["incomparable_reasons"]
        )

        cli_dup = cli_compare(base_v1, [*cand_v1, cand_v1[1]], rules=rules)
        assert cli_dup["verdict"] == "incomplete" and cli_dup["exit_code"] == 2
        assert any("duplicate" in r.lower() for r in cli_dup["incomparable_reasons"])

        sc_dup = server.store.upsert_online_session(
            base_url="http://10.4.3.2:30000",
            name="r04-dup",
            model="demo-model",
            force_new=True,
        )["session_id"]
        jc_dup = server.store.create_job(
            sc_dup, "eval_dataset", {"evals": ["gsm8k"], "repeat": 3}
        )["job_id"]
        for rnum, cnt in ((1, 7), (2, 7), (2, 7), (3, 10)):
            server.store.add_correctness_run(
                session_id=sc_dup,
                job_id=jc_dup,
                eval_type="dataset",
                suite_name="gsm8k",
                passed=None,
                status="ok",
                round_num=rnum,
                dataset_version="v1",
                config_snapshot=ds_snap,
                correct_rate=cnt / 10.0,
                wrong_rate=(10 - cnt) / 10.0,
                failed_rate=0.0,
                truncated_rate=0.0,
                summary={"total_requests": 10, "correct_count": cnt},
                cases=_round_cases(rnum, cnt),
            )
        stu_dup = server.store.compare_sessions(
            [sa2, sc_dup], rules=rules, view="summary"
        )
        assert stu_dup["verdict"] == "incomplete" and stu_dup["exit_code"] == 2
        assert stu_dup["correctness"][0]["duplicate_rounds"]["candidate"] == [2]

        sc_miss = server.store.upsert_online_session(
            base_url="http://10.4.4.2:30000",
            name="r04-miss",
            model="demo-model",
            force_new=True,
        )["session_id"]
        jc_miss = server.store.create_job(
            sc_miss, "eval_dataset", {"evals": ["gsm8k"], "repeat": 2}
        )["job_id"]
        for rnum, cnt in ((1, 7), (2, 7)):
            server.store.add_correctness_run(
                session_id=sc_miss,
                job_id=jc_miss,
                eval_type="dataset",
                suite_name="gsm8k",
                passed=None,
                status="ok",
                round_num=rnum,
                dataset_version="v1",
                config_snapshot=ds_snap,
                correct_rate=cnt / 10.0,
                wrong_rate=(10 - cnt) / 10.0,
                failed_rate=0.0,
                truncated_rate=0.0,
                summary={"total_requests": 10, "correct_count": cnt},
                cases=_round_cases(rnum, cnt),
            )
        stu_miss = server.store.compare_sessions(
            [sa2, sc_miss], rules=rules, view="summary"
        )
        assert stu_miss["verdict"] == "incomplete" and stu_miss["exit_code"] == 2
        assert stu_miss["correctness"][0]["missing_rounds"]["candidate"] == [3]
    finally:
        server.stop()


def test_r12_shared_input_cli_and_studio_single_rule_source():
    """R12: Pure-Python core primitives and CLI vs Studio compare_sessions_summary agree on identical fixed input with zero HTTP/SQLite."""
    import pytest

    from ai_infra_bench.compare import (
        analyze_round_coverage,
        evaluate_metric_rule,
        normalize_performance_conditions,
        resolve_verdict,
        summarize_round_values,
    )
    from ai_infra_bench.monitor.compare_engine import compare_sessions_summary

    # 1) Pure core primitives work directly without HTTP or SQLite
    c1 = normalize_performance_conditions(
        {
            "model": "demo",
            "dataset": "random",
            "input_len": 1024,
            "output_len": 256,
            "max_concurrency": 8,
            "num_requests": 20,
            "seed": 42,
        }
    )
    assert c1["dataset"] == "random" and c1["max_concurrency"] == 8 and c1["seed"] == 42
    disp_med, raw_med = summarize_round_values([(1, 105.0), (2, 110.0), (3, 140.0)])
    assert disp_med["median"] == 110.0 and raw_med == 110.0
    cov = analyze_round_coverage(
        [1, 2, 3], [1, 2, 3], expected_base_rounds=3, expected_cand_rounds=3
    )
    assert cov["reasons"] == [] and cov["rounds"] == [1, 2, 3]
    passed_ok, raw_actual = evaluate_metric_rule(
        110.0, 198.0, limit=15.0, mode="pct_increase"
    )
    assert passed_ok is False and raw_actual == pytest.approx(80.0)
    assert resolve_verdict(
        incomplete_reasons=[], any_rule_failed=True, any_rule_passed=False
    ) == ("fail", False, 1)

    # 2) Identical fixed input fed into CLI compare() and Studio compare_sessions_summary() (in-memory, zero HTTP/SQLite)
    bv1, by1, bs1 = _make_perf_pair_inputs(
        label="v1", model="demo", out_tps=1000.0, ttft_p95=100.0, e2e_p95=500.0
    )
    cv1, cy1, cs1 = _make_perf_pair_inputs(
        label="v2", model="demo", out_tps=1000.0, ttft_p95=180.0, e2e_p95=500.0
    )

    base_sess = {
        "session_id": "sess_r12_a",
        "name": "base",
        "base_url": "http://127.0.0.1:30000",
        "model": "demo",
        "revision": "v1",
        "status": "offline",
        "mode": "external",
        "labels": {},
        "bench_runs": [
            {
                "run_id": "run_a1",
                "session_id": "sess_r12_a",
                "job_id": "job_a",
                "workload": "short",
                "round": 1,
                "status": "ok",
                "mode": by1["mode"],
                "max_concurrency": by1["max_concurrency"],
                "request_rate": None,
                "config_snapshot": bs1,
                "summary": by1["summary"],
                "metrics": by1["metrics"],
                "created_at": 100.0,
            }
        ],
        "correctness_runs": [],
    }
    cand_sess = {
        "session_id": "sess_r12_b",
        "name": "cand",
        "base_url": "http://127.0.0.1:30001",
        "model": "demo",
        "revision": "v2",
        "status": "offline",
        "mode": "external",
        "labels": {},
        "bench_runs": [
            {
                "run_id": "run_b1",
                "session_id": "sess_r12_b",
                "job_id": "job_b",
                "workload": "short",
                "round": 1,
                "status": "ok",
                "mode": cy1["mode"],
                "max_concurrency": cy1["max_concurrency"],
                "request_rate": None,
                "config_snapshot": cs1,
                "summary": cy1["summary"],
                "metrics": cy1["metrics"],
                "created_at": 200.0,
            }
        ],
        "correctness_runs": [],
    }

    # Same fixed input across observed / pass / fail on BOTH CLI and Studio
    for rules, expected_verdict, expected_rc in [
        (None, "observed", 0),
        ({"max_ttft_increase_pct": 100.0}, "pass", 0),
        ({"max_ttft_increase_pct": 15.0}, "fail", 1),
    ]:
        cli_res = cli_compare([bv1], [cv1], rules=rules)
        stu_res = compare_sessions_summary(
            base_sess, cand_sess, stat="p95", rules=rules
        )
        assert cli_res["verdict"] == stu_res["verdict"] == expected_verdict
        assert cli_res["exit_code"] == stu_res["exit_code"] == expected_rc
        assert cli_res["passed"] == stu_res["passed"]
        assert cli_res["performance"][0]["metrics"]["ttft_ms.p95"][
            "pct_change"
        ] == pytest.approx(80.0)
        assert stu_res["matched"][0]["ttft_ms"]["p95"]["delta_pct"] == pytest.approx(
            80.0
        )


def test_f03_per_load_missing_rule_metric_and_perf_round_coverage_parity(tmp_path):
    """F03: Per-load-point missing rule metrics never masked by another passing point; performance round gaps/duplicates yield incomplete/2 across CLI, Studio API, and export."""
    import pytest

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
    server = RegistryServer(registry, "127.0.0.1", 0)
    server.start()
    base_url = f"http://127.0.0.1:{server.port}"
    opener = _opener_for_url(base_url)
    try:
        # ---- Part A: Per-load-point uncomputable TTFT (0 -> 80) masked by passing point (120 -> 120) ----
        sa = server.store.upsert_online_session(
            base_url="http://10.3.1.1:30000",
            mode="external",
            name="f03-a",
            model="demo",
            revision="v1",
            force_new=True,
        )["session_id"]
        sb = server.store.upsert_online_session(
            base_url="http://10.3.1.2:30000",
            mode="external",
            name="f03-b",
            model="demo",
            revision="v2",
            force_new=True,
        )["session_id"]

        b1_v1, b1_y, b1_s = _make_perf_pair_inputs(
            label="v1",
            model="demo",
            input_len=512,
            output_len=128,
            max_concurrency=4,
            out_tps=100.0,
            ttft_p95=120.0,
        )
        c1_v1, c1_y, c1_s = _make_perf_pair_inputs(
            label="v2",
            model="demo",
            input_len=512,
            output_len=128,
            max_concurrency=4,
            out_tps=100.0,
            ttft_p95=120.0,
        )
        b1_s["workload_name"] = c1_s["workload_name"] = "wl_ok"
        b1_v1["workload"]["name"] = c1_v1["workload"]["name"] = "wl_ok"

        b2_v1, b2_y, b2_s = _make_perf_pair_inputs(
            label="v1",
            model="demo",
            input_len=1024,
            output_len=256,
            max_concurrency=8,
            out_tps=100.0,
            ttft_p95=0.0,
        )
        c2_v1, c2_y, c2_s = _make_perf_pair_inputs(
            label="v2",
            model="demo",
            input_len=1024,
            output_len=256,
            max_concurrency=8,
            out_tps=100.0,
            ttft_p95=80.0,
        )
        b2_s["workload_name"] = c2_s["workload_name"] = "wl_zero"
        b2_v1["workload"]["name"] = c2_v1["workload"]["name"] = "wl_zero"

        server.store.add_bench_run(
            session_id=sa, yaml_record=b1_y, workload="wl_ok", config_snapshot=b1_s
        )
        server.store.add_bench_run(
            session_id=sb, yaml_record=c1_y, workload="wl_ok", config_snapshot=c1_s
        )
        server.store.add_bench_run(
            session_id=sa, yaml_record=b2_y, workload="wl_zero", config_snapshot=b2_s
        )
        server.store.add_bench_run(
            session_id=sb, yaml_record=c2_y, workload="wl_zero", config_snapshot=c2_s
        )

        rules = {"max_ttft_increase_pct": 15.0}
        cli_all = cli_compare([b1_v1, b2_v1], [c1_v1, c2_v1], rules=rules)
        with opener.open(
            f"{base_url}/api/compare?sessions={sa},{sb}&stat=p95&max_ttft_increase_pct=15&view=summary",
            timeout=5,
        ) as resp:
            stu_all = json.loads(resp.read().decode("utf-8"))
        with opener.open(
            f"{base_url}/api/compare/export?sessions={sa},{sb}&stat=p95&max_ttft_increase_pct=15&format=json",
            timeout=5,
        ) as resp:
            exp_all = json.loads(resp.read().decode("utf-8"))

        for res in (cli_all, stu_all, exp_all):
            assert res["verdict"] == "incomplete"
            assert res["exit_code"] == 2
            assert res["passed"] is None
        assert any("wl_zero" in r for r in stu_all["incomparable_reasons"])

        # Selecting ONLY wl_ok passes cleanly!
        cli_ok = cli_compare([b1_v1], [c1_v1], rules=rules)
        with opener.open(
            f"{base_url}/api/compare?sessions={sa},{sb}&workload=wl_ok&stat=p95&max_ttft_increase_pct=15&view=summary",
            timeout=5,
        ) as resp:
            stu_ok = json.loads(resp.read().decode("utf-8"))
        assert cli_ok["verdict"] == stu_ok["verdict"] == "pass"
        assert cli_ok["exit_code"] == stu_ok["exit_code"] == 0

        # ---- Part B: Performance round gaps [1,3] and duplicates [1,1,1] ----
        for case_tag, cand_rounds, expected_token in [
            ("missing_r2", [1, 3], "2"),
            ("dup_r1", [1, 1, 1], "1"),
        ]:
            s_rb = server.store.upsert_online_session(
                base_url=f"http://10.3.2.1:30000",
                mode="external",
                name=f"rb-{case_tag}",
                model="demo",
                revision="v1",
                force_new=True,
            )["session_id"]
            s_rc = server.store.upsert_online_session(
                base_url=f"http://10.3.2.2:30000",
                mode="external",
                name=f"rc-{case_tag}",
                model="demo",
                revision="v2",
                force_new=True,
            )["session_id"]
            base_v1_list = []
            cand_v1_list = []
            for rnum in (1, 2, 3):
                v1, yrec, snap = _make_perf_pair_inputs(
                    label="v1", model="demo", round_num=rnum, out_tps=100.0
                )
                base_v1_list.append(v1)
                server.store.add_bench_run(
                    session_id=s_rb,
                    yaml_record=yrec,
                    workload="short",
                    config_snapshot=snap,
                    round_num=rnum,
                )
            for rnum in cand_rounds:
                v1, yrec, snap = _make_perf_pair_inputs(
                    label="v2", model="demo", round_num=rnum, out_tps=100.0
                )
                cand_v1_list.append(v1)
                server.store.add_bench_run(
                    session_id=s_rc,
                    yaml_record=yrec,
                    workload="short",
                    config_snapshot=snap,
                    round_num=rnum,
                )

            tp_rules = {"max_throughput_drop_pct": 5.0}
            c_res = cli_compare(base_v1_list, cand_v1_list, rules=tp_rules)
            with opener.open(
                f"{base_url}/api/compare?sessions={s_rb},{s_rc}&max_throughput_drop_pct=5&view=summary",
                timeout=5,
            ) as resp:
                s_res = json.loads(resp.read().decode("utf-8"))
            with opener.open(
                f"{base_url}/api/compare/export?sessions={s_rb},{s_rc}&max_throughput_drop_pct=5&format=json",
                timeout=5,
            ) as resp:
                e_res = json.loads(resp.read().decode("utf-8"))

            for res in (c_res, s_res, e_res):
                assert res["verdict"] == "incomplete", f"{case_tag}: {res}"
                assert res["exit_code"] == 2
                assert res["passed"] is None
            assert expected_token in (s_res["incomparable_reason"] or "")
            assert expected_token in " ".join(c_res["incomparable_reasons"])

        # ---- Part C: Explicitly allowed different repeat counts ([1,2,3] vs [1,2,3,4,5]) ----
        b3 = [
            _make_perf_pair_inputs(
                label="v1", model="demo", round_num=r, out_tps=100.0
            )[0]
            for r in (1, 2, 3)
        ]
        c5 = [
            _make_perf_pair_inputs(
                label="v2", model="demo", round_num=r, out_tps=100.0
            )[0]
            for r in (1, 2, 3, 4, 5)
        ]
        c_diff_ok = cli_compare(
            b3, c5, rules={"max_throughput_drop_pct": 5.0}, allow_different_repeat=True
        )
        assert c_diff_ok["verdict"] == "pass" and c_diff_ok["exit_code"] == 0
        assert c_diff_ok["performance"][0]["round_coverage"]["repeat_differs"] is True
        c5_gap = [
            _make_perf_pair_inputs(
                label="v2", model="demo", round_num=r, out_tps=100.0
            )[0]
            for r in (1, 3, 4, 5)
        ]
        c_diff_gap = cli_compare(
            b3,
            c5_gap,
            rules={"max_throughput_drop_pct": 5.0},
            allow_different_repeat=True,
        )
        assert c_diff_gap["verdict"] == "incomplete" and c_diff_gap["exit_code"] == 2
        assert c_diff_gap["performance"][0]["missing_rounds"]["candidate"] == [2]
    finally:
        server.stop()
