"""Tests for T04: unified JSONL result schema, roundtrip I/O, and legacy format migration."""

from __future__ import annotations

import json
import math

import pytest
import yaml

from ai_infra_bench.cli import main as cli_main
from ai_infra_bench.performance.bench_utils import handle_outputs
from ai_infra_bench.performance.struct import OutputMetric
from ai_infra_bench.result import (
    SCHEMA_VERSION,
    UNKNOWN,
    ResultFormatError,
    append_result_record,
    load_result_file,
    load_results,
    sanitize_json_value,
)
from ai_infra_bench.version import __version__
from tests.test_t01_t02_status_warmup import _LocalMockServer


def test_bench_two_concurrencies_three_rounds_writes_six_jsonl_records(tmp_path):
    result_path = tmp_path / "bench_results.jsonl"
    metric_path = tmp_path / "bench_metrics.yaml"
    with _LocalMockServer() as srv:
        rc = cli_main(
            [
                "bench",
                "--base-url",
                srv.base_url,
                "--model",
                "demo-model",
                "--seed",
                "42",
                "--dataset",
                "random",
                "--input-len",
                "16",
                "--output-len",
                "4",
                "--num-requests",
                "4",
                "--max-concurrency",
                "1",
                "2",
                "--repeat",
                "3",
                "--disable-flush-cache",
                "--disable-warmup",
                "--label",
                "baseline",
                "--service-version",
                "sglang-0.4.6",
                "--metric-path",
                str(metric_path),
                "--result-path",
                str(result_path),
            ]
        )
        assert rc == 0

    raw_lines = [
        ln for ln in result_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(raw_lines) == 6
    records = load_result_file(result_path)
    yaml_docs = list(yaml.safe_load_all(metric_path.read_text(encoding="utf-8")))
    assert len(records) == 6
    assert len(yaml_docs) == 6

    seen_pairs = [(r["workload"]["max_concurrency"], r["round"]) for r in records]
    assert seen_pairs == [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)]

    for rec, ydoc in zip(records, yaml_docs):
        assert rec["schema_version"] == SCHEMA_VERSION
        assert rec["aib_version"] == __version__
        assert rec["service_version"] == "sglang-0.4.6"
        assert rec["revision"]["service_version"] == "sglang-0.4.6"
        assert rec["label"] == "baseline"
        assert rec["kind"] == "performance"
        assert rec["model"] == "demo-model"
        assert rec["status"] == "ok"
        assert rec["passed"] is None
        assert rec["legacy"] is False
        # Values match structured YAML / terminal computation
        assert rec["summary"]["output_throughput_tps"] == pytest.approx(
            ydoc["summary"]["output_throughput_tps"]
        )
        assert rec["metrics"]["ttft_ms"]["p95"] == pytest.approx(
            ydoc["metrics"]["ttft_ms"]["p95"]
        )
        # Ensure strict numeric JSON (no strings with units, no NaN/Inf)
        assert isinstance(rec["summary"]["output_throughput_tps"], (int, float))
        assert rec["workload"]["request_rate"] is None


def test_eval_dataset_and_eval_logits_result_path_roundtrip(tmp_path):
    ds_file = tmp_path / "sample.jsonl"
    ds_file.write_text(
        "\n".join(
            [
                json.dumps({"id": "q1", "question": "1+1?", "answer": "#### 2"}),
                json.dumps({"id": "q2", "question": "2+2?", "answer": "#### 4"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    ds_res = tmp_path / "dataset.jsonl"
    logits_res = tmp_path / "logits.jsonl"

    with _LocalMockServer(answer_text="#### 2", logprob=-0.12) as srv:
        rc_ds = cli_main(
            [
                "eval-dataset",
                "--evals",
                "gsm8k",
                "--dataset-path",
                str(ds_file),
                "--num-shots",
                "0",
                "--repeat",
                "2",
                "--base-url",
                srv.base_url,
                "--model",
                "demo-model",
                "--label",
                "base",
                "--result-path",
                str(ds_res),
            ]
        )
        assert rc_ds == 0

        rc_lg = cli_main(
            [
                "eval-logits",
                "--base-urls",
                srv.base_url,
                "--model",
                "demo-model",
                "--label",
                "base",
                "--top-logprobs",
                "3",
                "--no-color",
                "--result-path",
                str(logits_res),
            ]
        )
        assert rc_lg == 0

    ds_records = load_result_file(ds_res)
    assert len(ds_records) == 2
    assert [r["round"] for r in ds_records] == [1, 2]
    for r in ds_records:
        assert r["kind"] == "eval_dataset"
        assert r["status"] == "ok"
        assert r["passed"] is None
        assert r["summary"]["accuracy"] == pytest.approx(0.5)
        assert [s["sample_id"] for s in r["samples"]] == ["q1", "q2"]
        assert [s["status"] for s in r["samples"]] == ["correct", "wrong"]
        # Raw response bodies must not be stored in default result records
        assert "answer_text" not in r["samples"][0]
        assert "prompt" not in r["samples"][0]

    lg_records = load_result_file(logits_res)
    assert len(lg_records) == 1
    assert lg_records[0]["kind"] == "eval_logits"
    assert lg_records[0]["status"] == "ok"
    assert lg_records[0]["passed"] is None
    assert lg_records[0]["workload"]["reference_mode"] == "capture"
    assert lg_records[0]["cases"][0]["tokens"][0]["token"] == "A"


def test_sanitize_json_value_blocks_nan_and_infinity(tmp_path):
    rec = {
        "schema_version": 1,
        "kind": "performance",
        "status": "ok",
        "passed": None,
        "workload": {"request_rate": float("inf")},
        "summary": {"output_throughput_tps": 100.0, "bad_nan": float("nan")},
        "metrics": {},
    }
    sanitized = sanitize_json_value(rec)
    assert sanitized["workload"]["request_rate"] is None
    assert sanitized["summary"]["bad_nan"] is None
    out = tmp_path / "safe.jsonl"
    append_result_record(out, rec)
    raw = out.read_text(encoding="utf-8")
    assert "NaN" not in raw
    assert "Infinity" not in raw
    loaded = load_result_file(out)
    assert loaded[0]["summary"]["bad_nan"] is None


def test_legacy_yaml_json_jsonl_files_load_with_unknown_conditions(tmp_path):
    legacy_yaml = tmp_path / "legacy.yaml"
    legacy_json = tmp_path / "legacy.json"
    legacy_jsonl = tmp_path / "legacy.jsonl"

    outputs = [
        OutputMetric(
            success=True,
            ttft_ms=25.0,
            latency_ms=100.0,
            itl_ms=[10.0, 12.0],
            prompt_tokens=64,
            completion_tokens=20,
            finish_reason="stop",
        )
    ]
    for path in (legacy_yaml, legacy_json, legacy_jsonl):
        handle_outputs(
            outputs,
            duration_s=0.5,
            max_concurrency=4,
            request_rate=float("inf"),
            metric_path=str(path),
            label="old-run",
        )

    for path in (legacy_yaml, legacy_json, legacy_jsonl):
        recs = load_result_file(path)
        assert len(recs) == 1
        rec = recs[0]
        assert rec["legacy"] is True
        assert rec["kind"] == "performance"
        assert rec["label"] == "old-run"
        assert rec["workload"]["max_concurrency"] == 4
        assert rec["workload"]["input_len"] == UNKNOWN
        assert rec["workload"]["seed"] == UNKNOWN
        assert rec["workload"]["warmup"] == UNKNOWN
        assert rec["summary"]["output_throughput_tps"] == pytest.approx(40.0)
        assert rec["metrics"]["ttft_ms"]["p95"] == pytest.approx(25.0)


@pytest.mark.parametrize(
    ("filename", "content", "match"),
    [
        (
            "bad.jsonl",
            '{"schema_version":1,"kind":"performance","status":"ok","workload":{},"summary":{"output_throughput_tps":10.0},"metrics":{}}\n{not json\n',
            r"bad\.jsonl:2.*invalid JSON",
        ),
        (
            "unknown_ver.jsonl",
            '{"schema_version":99,"kind":"performance","status":"ok","workload":{},"summary":{"x":1},"metrics":{}}\n',
            r"unknown_ver\.jsonl:1.*unsupported schema_version 99",
        ),
        (
            "missing_fields.jsonl",
            '{"schema_version":1,"kind":"performance","status":"ok","workload":{}}\n',
            r"missing_fields\.jsonl:1.*summary",
        ),
        (
            "no_metrics.jsonl",
            '{"schema_version":1,"kind":"performance","status":"ok","workload":{},"summary":{},"metrics":{}}\n',
            r"no_metrics\.jsonl:1.*no usable metrics",
        ),
        (
            "empty_legacy.json",
            '{"label": "empty"}\n',
            r"empty_legacy\.json.*no usable benchmark metrics",
        ),
    ],
)
def test_result_loader_errors_include_file_and_record_location(
    tmp_path, filename, content, match
):
    path = tmp_path / filename
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ResultFormatError, match=match):
        load_results(path)
