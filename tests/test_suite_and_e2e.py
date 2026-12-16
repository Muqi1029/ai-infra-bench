"""Tests for T09 (aib run YAML suite) and T10 (examples & end-to-end acceptance)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest
import yaml

from ai_infra_bench.cli import main as cli_main
from ai_infra_bench.compare import compare
from ai_infra_bench.result import load_result_file, load_results
from ai_infra_bench.suite import SuiteConfigError, load_and_validate_suite
from tests.test_compare import _perf_record

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_example_mock_server():
    spec = importlib.util.spec_from_file_location(
        "example_mock_server", REPO_ROOT / "examples" / "mock_server.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _RunningExampleMock:
    def __init__(self, profile: str = "baseline") -> None:
        mod = _load_example_mock_server()
        self.server = mod.create_mock_server("127.0.0.1", 0, profile=profile)
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "_RunningExampleMock":
        self._thread.start()
        return self

    def __exit__(self, *_args) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5)


# ---------------------------------------------------------------------------
# T09: Pre-flight validation, relative paths, overwrite guard, determinism, mid-run failure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("yaml_body", "expected_field"),
    [
        (
            "model: demo\nunknown_top_key: 1\nperformance: [{input_len: 8, output_len: 4}]\n",
            "unknown_top_key",
        ),
        (
            "model: demo\nperformance:\n  - name: bad\n    bogus_field: 1\n",
            r"performance\[0\]",
        ),
        (
            "model: demo\nperformance:\n  - concurrency: [0]\n",
            r"performance\[0\]\.concurrency\[0\]",
        ),
        (
            "model: demo\nperformance:\n  - qps: [2]\n    request_rate: 4\n",
            r"performance\[0\]",
        ),
        (
            "model: demo\ncorrectness:\n  - dataset: gsm8k\n    dataset_path: ./does_not_exist.jsonl\n",
            r"correctness\[0\]\.dataset_path",
        ),
        (
            "model: demo\ncorrectness:\n  - logits:\n      top_k: 99\n",
            r"correctness\[0\]\.logits\.top_k",
        ),
        ("model: demo\n", "at least one"),
    ],
)
def test_suite_preflight_validation_rejects_invalid_config_with_field_path(
    tmp_path, yaml_body, expected_field
):
    cfg = tmp_path / "bad_suite.yaml"
    cfg.write_text(yaml_body, encoding="utf-8")
    with pytest.raises(SuiteConfigError, match=expected_field):
        load_and_validate_suite(cfg)


def test_suite_run_generates_sanitized_config_6_perf_records_and_offline_compare(
    tmp_path,
):
    # Reproduces the exact T09 YAML shape with relative dataset_path.
    suite_dir = tmp_path / "suite_cfg"
    suite_dir.mkdir()
    sample = suite_dir / "sample.jsonl"
    sample.write_text(
        "\n".join(
            [
                json.dumps({"id": "q0", "question": "12 apples", "answer": "#### 20"}),
                json.dumps({"id": "q1", "question": "60 km", "answer": "#### 180"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    suite_yaml = suite_dir / "suite.yaml"
    suite_yaml.write_text(
        """
model: demo-model
seed: 42
repeat: 3
disable_flush_cache: true
num_warmup_requests: 0
performance:
  - name: short
    input_len: 32
    output_len: 8
    num_requests: 4
    concurrency: [1, 2]
correctness:
  - dataset: gsm8k
    dataset_path: ./sample.jsonl
    num_shots: 0
    num_questions: 2
  - logits:
      top_k: 5
      atol: 0.01
""",
        encoding="utf-8",
    )

    results_root = tmp_path / "results"
    secret = "sk-suite-secret-never-save-12345"

    # Run baseline sequentially, THEN STOP baseline server before running candidate!
    with _RunningExampleMock("baseline") as base_srv:
        rc_b = cli_main(
            [
                "run",
                str(suite_yaml),
                "--base-url",
                base_srv.base_url,
                "--label",
                "baseline",
                "--api-key",
                secret,
                "--results-dir",
                str(results_root),
            ]
        )
        assert rc_b == 0

    # Refusing silent overwrite on same label without --overwrite
    rc_dup = cli_main(
        [
            "run",
            str(suite_yaml),
            "--base-url",
            "http://127.0.0.1:9",
            "--label",
            "baseline",
            "--results-dir",
            str(results_root),
        ]
    )
    assert rc_dup == 2

    # Baseline server is now STOPPED. Run candidate!
    with _RunningExampleMock("candidate") as cand_srv:
        rc_c = cli_main(
            [
                "run",
                str(suite_yaml),
                "--base-url",
                cand_srv.base_url,
                "--label",
                "candidate",
                "--api-key",
                secret,
                "--results-dir",
                str(results_root),
            ]
        )
        assert rc_c == 0

    # Verify files & sanitization
    for lbl in ("baseline", "candidate"):
        d = results_root / lbl
        cfg_text = (d / "config.yaml").read_text(encoding="utf-8")
        assert secret not in cfg_text
        perf_recs = load_result_file(d / "performance.jsonl")
        corr_recs = load_result_file(d / "correctness.jsonl")
        assert len(perf_recs) == 6  # 2 concurrencies x 3 rounds
        assert {r["kind"] for r in corr_recs} == {"eval_dataset", "eval_logits"}
        assert secret not in (d / "performance.jsonl").read_text(encoding="utf-8")
        assert secret not in (d / "correctness.jsonl").read_text(encoding="utf-8")

    # Compare completely offline using results/<label>/ shorthand
    cmp_out = tmp_path / "comparison.json"
    rc_cmp = cli_main(
        [
            "compare",
            "baseline",
            "candidate",
            "--results-dir",
            str(results_root),
            "--format",
            "json",
            "-o",
            str(cmp_out),
        ]
    )
    assert rc_cmp == 0
    cmp_doc = json.loads(cmp_out.read_text(encoding="utf-8"))
    assert cmp_doc["verdict"] == "pass"
    assert len(cmp_doc["performance"]) == 2
    assert len(cmp_doc["eval_dataset"]) == 1
    assert len(cmp_doc["eval_logits"]) == 1
    assert cmp_doc["eval_logits"][0]["passed"] is True
    assert cmp_doc["eval_logits"][0]["summary"]["token_match_rate"] == pytest.approx(
        1.0
    )


def test_suite_supports_perf_only_correctness_only_and_same_request_order(tmp_path):
    from tests.test_t01_t02_status_warmup import _LocalMockServer

    perf_only = tmp_path / "perf_only.yaml"
    perf_only.write_text(
        """
model: demo
seed: 77
repeat: 1
disable_flush_cache: true
num_warmup_requests: 0
performance:
  - name: p1
    input_len: 12
    output_len: 4
    num_requests: 5
    concurrency: [1]
""",
        encoding="utf-8",
    )
    corr_only = tmp_path / "corr_only.yaml"
    corr_only.write_text(
        """
model: demo
correctness:
  - logits:
      top_k: 2
      atol: 0.01
""",
        encoding="utf-8",
    )

    with _LocalMockServer() as srv_a, _LocalMockServer() as srv_b:
        assert (
            cli_main(
                [
                    "run",
                    str(perf_only),
                    "--base-url",
                    srv_a.base_url,
                    "--label",
                    "a",
                    "--results-dir",
                    str(tmp_path / "r"),
                    "--no-probe",
                ]
            )
            == 0
        )
        assert (
            cli_main(
                [
                    "run",
                    str(perf_only),
                    "--base-url",
                    srv_b.base_url,
                    "--label",
                    "b",
                    "--results-dir",
                    str(tmp_path / "r"),
                    "--no-probe",
                ]
            )
            == 0
        )
        prompts_a = [
            body["prompt"]
            for path, body in srv_a.requests_seen
            if path == "/v1/completions"
        ]
        prompts_b = [
            body["prompt"]
            for path, body in srv_b.requests_seen
            if path == "/v1/completions"
        ]
        assert prompts_a == prompts_b
        assert len(prompts_a) == 5

        assert (
            cli_main(
                [
                    "run",
                    str(corr_only),
                    "--base-url",
                    srv_a.base_url,
                    "--label",
                    "c_only",
                    "--results-dir",
                    str(tmp_path / "r"),
                    "--no-probe",
                ]
            )
            == 0
        )
        assert not (tmp_path / "r" / "c_only" / "performance.jsonl").exists()
        assert (tmp_path / "r" / "c_only" / "correctness.jsonl").is_file()


def test_suite_mid_run_failure_preserves_completed_records_and_marks_error(tmp_path):
    from tests.test_t01_t02_status_warmup import _LocalMockServer

    suite_yaml = tmp_path / "mid_fail.yaml"
    suite_yaml.write_text(
        """
model: demo
seed: 42
repeat: 1
disable_flush_cache: true
num_warmup_requests: 0
performance:
  - name: step1
    input_len: 8
    output_len: 4
    num_requests: 2
    concurrency: [1]
  - name: step2
    input_len: 8
    output_len: 4
    num_requests: 2
    concurrency: [1]
""",
        encoding="utf-8",
    )
    # First 2 requests succeed (step1), next 2 return 503 (step2 fails completely)
    with _LocalMockServer(status_sequence=[200, 200, 503, 503]) as srv:
        out_dir = tmp_path / "mid_out"
        rc = cli_main(
            [
                "run",
                str(suite_yaml),
                "--base-url",
                srv.base_url,
                "--label",
                "mid",
                "--output-dir",
                str(out_dir),
                "--no-probe",
            ]
        )
        assert rc == 2
        recs = load_result_file(out_dir / "performance.jsonl")
        assert len(recs) == 2
        assert recs[0]["workload"]["name"] == "step1"
        assert recs[0]["status"] == "ok"
        assert recs[1]["workload"]["name"] == "step2"
        assert recs[1]["status"] == "error"


# ---------------------------------------------------------------------------
# T10: Examples tutorial end-to-end acceptance (normal, perf/acc/logits regressions, incomparable, 503)
# ---------------------------------------------------------------------------


def test_t10_throughput_improved_but_ttft_regressed_fixed_formula_assertion():
    base = [_perf_record(label="baseline", output_tps=100.0, ttft_p95=20.0)]
    cand = [_perf_record(label="candidate", output_tps=130.0, ttft_p95=35.0)]
    res = compare(
        base,
        cand,
        rules={"max_throughput_drop_pct": 5.0, "max_ttft_increase_pct": 25.0},
    )
    perf = res["performance"][0]["metrics"]
    assert perf["output_throughput_tps"]["pct_change"] == pytest.approx(30.0)
    assert perf["output_throughput_tps"]["direction"] == "improved"
    assert perf["ttft_ms.p95"]["pct_change"] == pytest.approx(75.0)
    assert perf["ttft_ms.p95"]["direction"] == "regressed"
    assert res["verdict"] == "fail"
    assert res["exit_code"] == 1
    by_rule = {r["rule"]: r for r in res["rule_results"]}
    assert by_rule["max_throughput_drop_pct"]["passed"] is True
    assert by_rule["max_ttft_increase_pct"]["passed"] is False


def test_t10_examples_suite_end_to_end_scenarios(tmp_path):
    suite_path = REPO_ROOT / "examples" / "suite.yaml"
    results_dir = tmp_path / "results"

    # 1. Baseline vs normal candidate (passes cleanly -> exit 0)
    with _RunningExampleMock("baseline") as srv_base:
        assert (
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ai_infra_bench",
                    "run",
                    str(suite_path),
                    "--base-url",
                    srv_base.base_url,
                    "--label",
                    "baseline",
                    "--results-dir",
                    str(results_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            ).returncode
            == 0
        )

    with _RunningExampleMock("candidate") as srv_cand:
        assert (
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ai_infra_bench",
                    "run",
                    str(suite_path),
                    "--base-url",
                    srv_cand.base_url,
                    "--label",
                    "candidate",
                    "--results-dir",
                    str(results_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            ).returncode
            == 0
        )

    cmp_ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "ai_infra_bench",
            "compare",
            "baseline",
            "candidate",
            "--results-dir",
            str(results_dir),
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cmp_ok.returncode == 0, cmp_ok.stderr
    ok_doc = json.loads(cmp_ok.stdout)
    assert ok_doc["verdict"] == "pass"
    assert ok_doc["eval_dataset"][0]["metrics"]["accuracy"][
        "baseline"
    ] == pytest.approx(1.0)
    assert ok_doc["eval_dataset"][0]["metrics"]["accuracy"][
        "candidate"
    ] == pytest.approx(1.0)

    # 2. Accuracy drop scenario -> per-sample correct->wrong regressions + exit 1
    with _RunningExampleMock("accuracy_drop") as srv_acc:
        assert (
            cli_main(
                [
                    "run",
                    str(suite_path),
                    "--base-url",
                    srv_acc.base_url,
                    "--label",
                    "cand_acc_drop",
                    "--results-dir",
                    str(results_dir),
                ]
            )
            == 0
        )
    cmp_acc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ai_infra_bench",
            "compare",
            "baseline",
            "cand_acc_drop",
            "--results-dir",
            str(results_dir),
            "--max-accuracy-drop-pp",
            "1",
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cmp_acc.returncode == 1
    acc_doc = json.loads(cmp_acc.stdout)
    assert acc_doc["eval_dataset"][0]["metrics"]["accuracy"][
        "diff_pp"
    ] == pytest.approx(-30.0)
    assert acc_doc["eval_dataset"][0]["sample_diff"]["correct_to_wrong_count"] == 3

    # 3. Logits numerical drift scenario -> same tokens, max_abs_diff > 0.01 -> exit 1
    with _RunningExampleMock("logits_drift") as srv_drift:
        assert (
            cli_main(
                [
                    "run",
                    str(suite_path),
                    "--base-url",
                    srv_drift.base_url,
                    "--label",
                    "cand_drift",
                    "--results-dir",
                    str(results_dir),
                ]
            )
            == 0
        )
    cmp_drift = subprocess.run(
        [
            sys.executable,
            "-m",
            "ai_infra_bench",
            "compare",
            "baseline",
            "cand_drift",
            "--results-dir",
            str(results_dir),
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cmp_drift.returncode == 1
    drift_doc = json.loads(cmp_drift.stdout)
    assert drift_doc["eval_logits"][0]["summary"]["token_match_rate"] == pytest.approx(
        1.0
    )
    assert drift_doc["eval_logits"][0]["summary"]["max_abs_diff"] == pytest.approx(0.08)
    assert drift_doc["eval_logits"][0]["passed"] is False

    # 4. Throughput improved + TTFT regressed mock workflow check (no timing flake assertion; verify workflow runs end-to-end)
    with _RunningExampleMock("throughput_up_ttft_down") as srv_tradeoff:
        assert (
            cli_main(
                [
                    "run",
                    str(suite_path),
                    "--base-url",
                    srv_tradeoff.base_url,
                    "--label",
                    "cand_tradeoff",
                    "--results-dir",
                    str(results_dir),
                ]
            )
            == 0
        )
    assert (
        cli_main(
            [
                "compare",
                "baseline",
                "cand_tradeoff",
                "--results-dir",
                str(results_dir),
            ]
        )
        == 0
    )

    # 5. Service 503 failure -> run exits 2, compare exits 2
    with _RunningExampleMock("error_503") as srv_err:
        rc_err = cli_main(
            [
                "run",
                str(suite_path),
                "--base-url",
                srv_err.base_url,
                "--label",
                "cand_503",
                "--results-dir",
                str(results_dir),
            ]
        )
        assert rc_err == 2
    assert (
        cli_main(
            [
                "compare",
                "baseline",
                "cand_503",
                "--results-dir",
                str(results_dir),
            ]
        )
        == 2
    )


def test_r06_cli_and_studio_yaml_suite_plan_parity(tmp_path):
    """R06: CLI load_and_validate_suite and Studio yaml_suite_to_steps generate identical execution plans."""
    from ai_infra_bench.monitor.suite_config import (
        JobValidationError,
        build_job_preview,
        validate_and_normalize_job,
        yaml_suite_to_steps,
    )

    suite_path = REPO_ROOT / "examples" / "suite.yaml"
    yaml_text = suite_path.read_text(encoding="utf-8")

    # 1. Parse examples/suite.yaml on both CLI and Studio (with file path context)
    cli_cfg = load_and_validate_suite(suite_path)
    studio_steps = yaml_suite_to_steps(yaml_text, config_path=suite_path)
    assert len(studio_steps) == 3

    # Performance step parity
    cli_perf = cli_cfg.performance[0]
    stu_perf = studio_steps[0]["params"]
    assert studio_steps[0]["type"] == "bench"
    assert stu_perf["model"] == cli_cfg.model == "demo-model"
    assert stu_perf["repeat"] == cli_perf.repeat == 2
    assert stu_perf["max_concurrency"] == cli_perf.max_concurrency == [1, 4]
    assert stu_perf["seed"] == cli_perf.seed == 42
    assert stu_perf["num_requests"] == cli_perf.num_requests == 12
    assert stu_perf["num_warmup_requests"] == cli_perf.num_warmup_requests == 2
    assert stu_perf["disable_flush_cache"] is cli_perf.disable_flush_cache is True

    # Dataset step parity (repeat=1, max_concurrency=8, seed=42, resolved dataset_path!)
    cli_ds = cli_cfg.correctness_datasets[0]
    stu_ds = studio_steps[1]["params"]
    assert studio_steps[1]["type"] == "eval_dataset"
    assert stu_ds["model"] == cli_cfg.model == "demo-model"
    assert stu_ds["evals"] == [cli_ds.dataset] == ["gsm8k"]
    assert stu_ds["repeat"] == cli_ds.repeat == 1
    assert stu_ds["max_concurrency"] == cli_ds.max_concurrency == 8
    assert stu_ds["seed"] == cli_ds.seed == 42
    assert stu_ds["num_shots"] == cli_ds.num_shots == 0
    assert stu_ds["num_questions"] == cli_ds.num_questions == 10
    assert stu_ds["dataset_path"] == cli_ds.dataset_path
    assert (
        Path(stu_ds["dataset_path"]).is_absolute()
        and Path(stu_ds["dataset_path"]).is_file()
    )

    # Logits step parity (capture mode without ref_base_url, seed=42, top_logprobs=5, max_tokens=4, atol=0.01)
    cli_lg = cli_cfg.correctness_logits[0]
    stu_lg = studio_steps[2]["params"]
    assert studio_steps[2]["type"] == "eval_logits"
    assert stu_lg["model"] == cli_cfg.model == "demo-model"
    assert stu_lg["reference_mode"] == "capture"
    assert stu_lg.get("ref_base_url") is None
    assert stu_lg["top_logprobs"] == cli_lg.top_logprobs == 5
    assert stu_lg["max_tokens"] == cli_lg.max_tokens == 4
    assert stu_lg["atol"] == cli_lg.atol == pytest.approx(0.01)
    assert stu_lg["seed"] == cli_lg.seed == 42

    # Preview includes effective model, seed, reference_mode, dataset_path
    preview = build_job_preview("suite", {"steps": studio_steps})
    assert preview["steps"][1]["repeat"] == 1
    assert preview["steps"][1]["max_concurrency"] == 8
    assert preview["steps"][2]["reference_mode"] == "capture"

    # 2. Explicit 0 and False values are NEVER overwritten by defaults!
    zero_yaml = tmp_path / "zero_suite.yaml"
    sample_f = tmp_path / "ds.jsonl"
    sample_f.write_text(
        '{"id":"1","question":"1+1","answer":"#### 2"}\n', encoding="utf-8"
    )
    zero_yaml.write_text(
        """
model: m-zero
seed: 0
repeat: 2
disable_flush_cache: false
num_warmup_requests: 0
override_payload:
  temperature: 0
performance:
  - name: p0
    input_len: 16
    output_len: 0
    cache_ratio: 0
    num_requests: 4
    num_warmup_requests: 0
    disable_flush_cache: false
    seed: 0
correctness:
  - dataset: gsm8k
    dataset_path: ./ds.jsonl
    num_shots: 0
    seed: 0
  - logits:
      atol: 0
      rtol: 0
      seed: 0
""",
        encoding="utf-8",
    )
    cli_z = load_and_validate_suite(zero_yaml)
    stu_z = yaml_suite_to_steps(
        zero_yaml.read_text(encoding="utf-8"), config_path=zero_yaml
    )
    assert cli_z.performance[0].output_len == stu_z[0]["params"]["output_len"] == 0
    assert (
        cli_z.performance[0].num_warmup_requests
        == stu_z[0]["params"]["num_warmup_requests"]
        == 0
    )
    assert (
        cli_z.performance[0].disable_flush_cache
        is stu_z[0]["params"]["disable_flush_cache"]
        is False
    )
    assert cli_z.performance[0].seed == stu_z[0]["params"]["seed"] == 0
    assert (
        cli_z.correctness_datasets[0].num_shots == stu_z[1]["params"]["num_shots"] == 0
    )
    assert cli_z.correctness_datasets[0].seed == stu_z[1]["params"]["seed"] == 0
    assert (
        json.loads(cli_z.correctness_datasets[0].override_payload)
        == json.loads(stu_z[1]["params"]["override_payload"])
        == {"temperature": 0}
    )
    assert cli_z.correctness_logits[0].atol == stu_z[2]["params"]["atol"] == 0.0
    assert cli_z.correctness_logits[0].rtol == stu_z[2]["params"]["rtol"] == 0.0
    assert cli_z.correctness_logits[0].seed == stu_z[2]["params"]["seed"] == 0

    # F02: Preview, CLI build_payload, and Studio _run_eval_logits_job all emit IDENTICAL real HTTP payload (including seed=0)!
    import argparse
    import asyncio
    from unittest.mock import patch

    from ai_infra_bench.correctness import logits as logits_mod
    from ai_infra_bench.monitor.runner import PlatformRunner
    from ai_infra_bench.monitor.storage import PlatformStore

    z_preview = build_job_preview("suite", {"steps": stu_z})
    assert z_preview["steps"][2]["seed"] == 0

    cli_lg_z = cli_z.correctness_logits[0]
    cli_ns = argparse.Namespace(
        model=cli_z.model,
        prompt=cli_lg_z.prompt,
        max_tokens=cli_lg_z.max_tokens,
        top_logprobs=cli_lg_z.top_logprobs,
        seed=cli_lg_z.seed,
        override_payload=cli_lg_z.override_payload,
    )
    cli_payload = logits_mod.build_payload(cli_ns)
    assert cli_payload["seed"] == 0 and cli_payload["temperature"] == 0

    captured_studio_payloads: list[dict] = []

    async def _fake_fetch(_urls, payload, _api_key):
        captured_studio_payloads.append(dict(payload))
        return [
            {
                "choices": [
                    {
                        "message": {"content": "Paris"},
                        "finish_reason": "stop",
                        "logprobs": {
                            "content": [
                                {
                                    "token": "Paris",
                                    "logprob": -0.1,
                                    "top_logprobs": [
                                        {"token": "Paris", "logprob": -0.1}
                                    ],
                                }
                            ]
                        },
                    }
                ]
            }
        ]

    f02_store = PlatformStore(tmp_path / "f02_parity.db")
    try:
        f02_runner = PlatformRunner(f02_store)
        f02_sess = f02_store.upsert_online_session(
            base_url="http://127.0.0.1:30000",
            mode="external",
            name="f02",
            model="m-zero",
            revision="v1",
            force_new=True,
        )
        f02_job = f02_store.create_job(
            f02_sess["session_id"], "eval_logits", stu_z[2]["params"]
        )
        with patch(
            "ai_infra_bench.correctness.common.fetch_chat_completions", _fake_fetch
        ):
            asyncio.run(
                f02_runner._run_eval_logits_job(
                    f02_job["job_id"], f02_sess, stu_z[2]["params"]
                )
            )
    finally:
        f02_store.close()
    assert len(captured_studio_payloads) == 1
    assert captured_studio_payloads[0] == cli_payload

    # 3. Pasted YAML text without base_dir referencing unresolved local relative file -> fails BEFORE any request naming step & field!
    with pytest.raises(JobValidationError) as exc_missing:
        validate_and_normalize_job("suite", {"yaml_config": yaml_text})
    assert "correctness[0]" in str(exc_missing.value)
    assert "dataset_path" in (exc_missing.value.field or "") or "dataset_path" in str(
        exc_missing.value
    )

    # 4. Studio-unsupported CLI-only field (e.g. teacher_forcing on logits) -> explicitly reports step and field BEFORE any request!
    unsupported_yaml = """
model: demo
correctness:
  - logits:
      teacher_forcing: true
      completion: "Paris"
"""
    with pytest.raises(JobValidationError) as exc_unsup:
        validate_and_normalize_job("suite", {"yaml_config": unsupported_yaml})
    assert exc_unsup.value.code == "unsupported_field"
    assert "correctness[0].logits" in (
        exc_unsup.value.field or ""
    ) or "teacher_forcing" in str(exc_unsup.value)
