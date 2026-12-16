"""Tests for T07 (CLI/Studio execution parity & pure stats/math) and T08 (minimal deps without NumPy)."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from ai_infra_bench.cli import main as cli_main
from ai_infra_bench.correctness.logits_math import (
    LogProbResult,
    TokenLogProb,
    TopLogProb,
    compare_results,
)
from ai_infra_bench.monitor.runner import PlatformRunner
from ai_infra_bench.monitor.storage import PlatformStore
from ai_infra_bench.performance.stats import compute_round_statistics
from ai_infra_bench.performance.struct import OutputMetric
from ai_infra_bench.result import load_result_file
from tests.test_t01_t02_status_warmup import _LocalMockServer

# ---------------------------------------------------------------------------
# T07: Pure offline statistics/math & CLI vs Studio execution parity
# ---------------------------------------------------------------------------


def test_pure_stats_and_logits_math_work_without_network_or_terminal():
    outputs = [
        OutputMetric(
            success=True,
            ttft_ms=20.0,
            latency_ms=100.0,
            itl_ms=[10.0, 15.0],
            prompt_tokens=32,
            completion_tokens=9,
            cached_tokens=8,
            finish_reason="stop",
        ),
        OutputMetric(
            success=True,
            ttft_ms=40.0,
            latency_ms=160.0,
            itl_ms=[20.0, 25.0],
            prompt_tokens=32,
            completion_tokens=13,
            cached_tokens=16,
            finish_reason="length",
        ),
        OutputMetric(success=False, error_message="HTTP 503"),
    ]
    stats = compute_round_statistics(
        outputs, 2.0, goodput_thresholds={"ttft": 30.0, "e2el": 150.0}
    )
    assert stats["status"] == "partial"
    assert stats["total_requests"] == 3
    assert stats["successful_requests"] == 2
    assert stats["failed_requests"] == 1
    assert stats["truncated_requests"] == 1
    assert stats["output_throughput_tps"] == pytest.approx(11.0)
    assert stats["request_goodput_rps"] == pytest.approx(0.5)
    assert stats["metrics"]["ttft_ms"]["p50"] == pytest.approx(30.0)

    ref = LogProbResult(
        base_url="ref",
        tokens=(
            TokenLogProb("hi", -0.2, (TopLogProb("hi", -0.2), TopLogProb("yo", -2.0))),
        ),
    )
    tgt = LogProbResult(
        base_url="tgt",
        tokens=(
            TokenLogProb(
                "hi", -0.205, (TopLogProb("hi", -0.205), TopLogProb("yo", -2.0))
            ),
        ),
    )
    cmp_res = compare_results(ref, tgt, rtol=0.0, atol=0.01)
    assert cmp_res.passed is True
    assert cmp_res.max_selected_diff == pytest.approx(0.005)


def test_cli_and_studio_execute_identical_requests_rounds_and_counts(tmp_path):
    cli_result_path = tmp_path / "cli.jsonl"
    cli_metric_path = tmp_path / "cli.yaml"

    with _LocalMockServer() as cli_srv, _LocalMockServer() as studio_srv:
        # 1. Run via CLI
        rc = cli_main(
            [
                "bench",
                "--base-url",
                cli_srv.base_url,
                "--model",
                "parity-model",
                "--dataset",
                "random",
                "--input-len",
                "16",
                "--output-len",
                "4",
                "--num-requests",
                "4",
                "--num-warmup-requests",
                "2",
                "--max-concurrency",
                "1",
                "2",
                "--repeat",
                "2",
                "--seed",
                "123",
                "--disable-flush-cache",
                "--label",
                "parity",
                "--metric-path",
                str(cli_metric_path),
                "--result-path",
                str(cli_result_path),
            ]
        )
        assert rc == 0

        # 2. Run identical config via Studio PlatformRunner
        store = PlatformStore(tmp_path / "studio.db")
        runner = PlatformRunner(store)
        try:
            sess = store.upsert_online_session(
                base_url=studio_srv.base_url, name="parity"
            )
            job = store.create_job(sess["session_id"], "bench", {})
            asyncio.run(
                runner._run_bench_job(
                    job["job_id"],
                    sess,
                    {
                        "model": "parity-model",
                        "dataset": "random",
                        "input_len": 16,
                        "output_len": 4,
                        "num_requests": 4,
                        "num_warmup_requests": 2,
                        "max_concurrency": [1, 2],
                        "repeat": 2,
                        "seed": 123,
                        "disable_flush_cache": True,
                        "label": "parity",
                    },
                )
            )
            studio_runs = store.list_bench_runs(session_id=sess["session_id"])
        finally:
            store.close()

        cli_records = load_result_file(cli_result_path)
        assert len(cli_records) == len(studio_runs) == 4

        # Verify identical prompt token-ID sequences per round:
        # - c=1 rounds (indices 2..9) are strictly sequential -> exact arrival order matches
        # - warmup (0..1) and c=2 rounds (10..13, 14..17) run concurrently across HTTP threads
        #   so compare exact per-round prompt multisets
        cli_prompts = [
            b["prompt"] for p, b in cli_srv.requests_seen if p == "/v1/completions"
        ]
        studio_prompts = [
            b["prompt"] for p, b in studio_srv.requests_seen if p == "/v1/completions"
        ]
        assert len(cli_prompts) == len(studio_prompts) == 2 + 4 * 4
        assert sorted(cli_prompts[0:2]) == sorted(studio_prompts[0:2])
        assert cli_prompts[2:6] == studio_prompts[2:6]
        assert cli_prompts[6:10] == studio_prompts[6:10]
        assert sorted(cli_prompts[10:14]) == sorted(studio_prompts[10:14])
        assert sorted(cli_prompts[14:18]) == sorted(studio_prompts[14:18])

        # Verify identical load points, request counts, and token counts per round
        for cli_rec, st_run in zip(cli_records, studio_runs):
            assert cli_rec["workload"]["max_concurrency"] == st_run["max_concurrency"]
            assert (
                cli_rec["summary"]["total_requests"]
                == st_run["summary"]["total_requests"]
            )
            assert (
                cli_rec["summary"]["successful_requests"]
                == st_run["summary"]["successful_requests"]
            )
            assert (
                cli_rec["summary"]["total_prompt_tokens"]
                == st_run["summary"]["total_prompt_tokens"]
            )
            assert (
                cli_rec["summary"]["total_completion_tokens"]
                == st_run["summary"]["total_completion_tokens"]
            )


# ---------------------------------------------------------------------------
# T08: Default dependencies trimmed; core works without NumPy; helpful error
# ---------------------------------------------------------------------------


def test_pyproject_default_dependencies_exclude_numpy():
    pyproject = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(
            encoding="utf-8"
        )
    )
    deps = pyproject["project"]["dependencies"]
    assert sorted(deps) == ["PyYAML", "aiohttp", "tqdm"]
    extras = pyproject["project"]["optional-dependencies"]
    assert "numerical" in extras
    assert any(pkg.startswith("numpy") for pkg in extras["numerical"])
    for preserved in ("weight", "data", "deepswe"):
        assert preserved in extras


def test_core_flows_work_without_numpy_and_hidden_states_prints_install_hint(tmp_path):
    ds_file = tmp_path / "mini.jsonl"
    ds_file.write_text(
        json.dumps({"question": "2+3?", "answer": "#### 5"}) + "\n",
        encoding="utf-8",
    )
    base_res = tmp_path / "base.jsonl"
    cand_res = tmp_path / "cand.jsonl"
    metric_a = tmp_path / "a.yaml"
    metric_b = tmp_path / "b.yaml"

    with _LocalMockServer(answer_text="#### 5", logprob=-0.1) as srv:
        script = f"""
import sys

BLOCKED = {{'numpy', 'torch', 'transformers', 'datasets'}}
class BlockOptional:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in BLOCKED:
            raise ModuleNotFoundError(f"No module named {{fullname!r}}", name=fullname)

sys.meta_path.insert(0, BlockOptional())

from ai_infra_bench.cli import main

# 1. Help
try:
    main(['--help'])
except SystemExit as exc:
    assert exc.code == 0

# 2. Random bench (baseline & candidate)
assert main([
    'bench', '--base-url', {srv.base_url!r}, '--model', 'demo', '--seed', '42',
    '--input-len', '8', '--output-len', '4', '--num-requests', '2',
    '--disable-flush-cache', '--disable-warmup', '--label', 'base',
    '--metric-path', {str(metric_a)!r}, '--result-path', {str(base_res)!r},
]) == 0
assert main([
    'bench', '--base-url', {srv.base_url!r}, '--model', 'demo', '--seed', '42',
    '--input-len', '8', '--output-len', '4', '--num-requests', '2',
    '--disable-flush-cache', '--disable-warmup', '--label', 'cand',
    '--metric-path', {str(metric_b)!r}, '--result-path', {str(cand_res)!r},
]) == 0

# 3. Local dataset eval
assert main([
    'eval-dataset', '--evals', 'gsm8k', '--dataset-path', {str(ds_file)!r},
    '--num-shots', '0', '--base-url', {srv.base_url!r}, '--model', 'demo',
    '--result-path', {str(base_res)!r}, '--label', 'base',
]) == 0
assert main([
    'eval-dataset', '--evals', 'gsm8k', '--dataset-path', {str(ds_file)!r},
    '--num-shots', '0', '--base-url', {srv.base_url!r}, '--model', 'demo',
    '--result-path', {str(cand_res)!r}, '--label', 'cand',
]) == 0

# 4. Logits compare
assert main([
    'eval-logits', '--base-urls', {srv.base_url!r}, {srv.base_url!r},
    '--model', 'demo', '--no-color',
]) == 0

# 5. Offline compare
assert main(['compare', {str(base_res)!r}, {str(cand_res)!r}, '--format', 'json']) == 0

# 6. Hidden states gives clear install hint when numpy is missing
from ai_infra_bench.correctness import hidden_states
try:
    hidden_states.extract_hidden_states('http://demo', {{'choices': [{{'hidden_states': [[1.0]]}}]}})
    raise AssertionError('expected RuntimeError')
except RuntimeError as err:
    assert "pip install 'ai-infra-bench[numerical]'" in str(err), str(err)
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
