import asyncio
import json
from argparse import Namespace
from contextlib import asynccontextmanager
from dataclasses import asdict

import pytest

from ai_infra_bench.cli import main as cli_main
from ai_infra_bench.performance import bench, bench_utils, session_reply_bench
from ai_infra_bench.performance.bench import (
    compute_random_lens,
    generate_random_requests,
    get_request_url,
    load_requests,
    read_requests_with_ts,
    run_requests,
    tool_filter_request,
    validate_args,
)
from ai_infra_bench.performance.bench_utils import handle_outputs
from ai_infra_bench.performance.struct import OutputMetric
from ai_infra_bench.utils import device
from ai_infra_bench.utils.draw import format_histogram_percentages


def test_get_first_gpu_info_uses_first_gpu(monkeypatch):
    def run(command, **kwargs):
        assert command == [
            "nvidia-smi",
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ]
        assert kwargs["timeout"] == 5
        return Namespace(stdout="GPU 0, 81920\nGPU 1, 40960\n")

    monkeypatch.setattr(device.subprocess, "run", run)

    assert device.get_first_gpu_info() == ("GPU 0", "81920 MiB")


def test_tool_filter_request_supports_openai_tool_shape():
    unconstrained = {
        "tool_choice": "auto",
        "tools": [{"type": "function", "function": {"strict": False}}],
        "response_format": None,
    }
    strict = {
        **unconstrained,
        "tools": [{"type": "function", "function": {"strict": True}}],
    }

    assert tool_filter_request(unconstrained)
    assert not tool_filter_request(strict)
    assert not tool_filter_request({**unconstrained, "tool_choice": "required"})


def test_read_requests_with_ts_preserves_duplicate_timestamps(tmp_path):
    timestamp = "2026-08-04_12-00-00.000000"
    path = tmp_path / "requests.json"
    path.write_text(
        json.dumps(
            [
                [timestamp, json.dumps({"id": 1})],
                [timestamp, json.dumps({"id": 2})],
            ]
        ),
        encoding="utf-8",
    )
    args = Namespace(filter_constrained_grammar_requests=False)

    assert read_requests_with_ts(str(path), args) == [{"id": 1}, {"id": 2}]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"max_concurrency": 0}, "--max-concurrency"),
        ({"request_rate": 0}, "--request-rate"),
        ({"num_warmup_requests": -1}, "--num-warmup-requests"),
        ({"num_requests": 0}, "--num-requests"),
    ],
)
def test_validate_args(overrides, message):
    values = {
        "max_concurrency": 1,
        "request_rate": float("inf"),
        "num_warmup_requests": 0,
        "num_requests": None,
    }
    values.update(overrides)

    with pytest.raises(ValueError, match=message):
        validate_args(Namespace(**values))


def test_random_dataset_arguments_parse_num_requests_as_integer():
    args = bench_utils.parse_args(
        [
            "--dataset",
            "random",
            "--input-len",
            "4",
            "--output-len",
            "8",
            "--num-requests",
            "3",
            "--metric-path",
            "metrics.json",
        ]
    )

    validate_args(args)

    assert args.num_requests == 3
    assert args.metric_path == "metrics.json"


def test_gpqa_dataset_arguments_parse():
    args = bench_utils.parse_args(["--dataset", "gpqa"])
    validate_args(args)
    assert args.dataset == "gpqa"


def test_parse_args_defaults_to_random():
    args = bench_utils.parse_args([])
    validate_args(args)
    assert args.dataset == "random"
    assert args.payload_regex_path is None


def test_parse_args_payload_regex_path_keeps_dataset_none():
    args = bench_utils.parse_args(["--payload-regex-path", "test.jsonl"])
    validate_args(args)
    assert args.payload_regex_path == "test.jsonl"
    assert args.dataset is None


def test_parse_args_mutually_exclusive_dataset_and_payload_path():
    with pytest.raises(SystemExit):
        bench_utils.parse_args(
            ["--dataset", "random", "--payload-regex-path", "test.jsonl"]
        )


def test_load_requests_requires_dataset_or_payload_path():
    with pytest.raises(
        ValueError, match="one of --dataset or --payload-path is required"
    ):
        load_requests(Namespace(filter_constrained_grammar_requests=False))


def test_load_requests_reads_payload_regex_path(tmp_path):
    path = tmp_path / "payloads.jsonl"
    path.write_text(
        json.dumps({"messages": [{"role": "user", "content": "hi"}]}) + "\n",
        encoding="utf-8",
    )

    assert load_requests(
        Namespace(
            payload_regex_path=str(path),
            with_ts=False,
            filter_constrained_grammar_requests=False,
        )
    ) == [{"messages": [{"role": "user", "content": "hi"}]}]


def test_generate_random_requests_uses_requested_lengths():
    bench_utils.set_seed(7)

    requests = generate_random_requests(
        input_len=4,
        output_len=8,
        num_requests=3,
    )

    assert len(requests) == 3
    for payload in requests:
        assert len(payload["prompt"]) == 4
        assert all(isinstance(token_id, int) for token_id in payload["prompt"])
        assert all(0 <= token_id < 10_000 for token_id in payload["prompt"])
        assert payload["max_tokens"] == 8
        assert payload["ignore_eos"] is True


def test_compute_random_lens_samples_sglang_style_range():
    bench_utils.set_seed(7)

    lengths = compute_random_lens(full_len=10, range_ratio=0.5, num=100)

    assert len(lengths) == 100
    assert all(5 <= length <= 10 for length in lengths)
    assert len(set(lengths)) > 1


def test_compute_random_lens_supports_zero_target():
    assert compute_random_lens(full_len=0, range_ratio=0.5, num=3) == [0, 0, 0]


def test_random_dataset_allows_zero_output_length():
    args = bench_utils.parse_args(
        [
            "--dataset",
            "random",
            "--input-len",
            "4",
            "--output-len",
            "0",
            "--num-requests",
            "2",
        ]
    )

    validate_args(args)

    assert all(
        payload["max_tokens"] == 0
        for payload in generate_random_requests(4, 0, num_requests=2)
    )


@pytest.mark.parametrize("ratio", [-0.1, 1.1])
def test_validate_args_rejects_invalid_random_range_ratio(ratio):
    values = {
        "max_concurrency": 1,
        "request_rate": float("inf"),
        "num_warmup_requests": 0,
        "num_requests": None,
        "input_len": 1,
        "output_len": 1,
        "random_range_ratio": ratio,
        "metric_path": None,
        "dump_path": None,
    }

    with pytest.raises(ValueError, match="--random-range-ratio"):
        validate_args(Namespace(**values))


def test_random_dataset_parses_cache_ratio():
    args = bench_utils.parse_args(
        [
            "--dataset",
            "random",
            "--input-len",
            "8",
            "--output-len",
            "2",
            "--num-requests",
            "4",
            "--cache-ratio",
            "0.5",
        ]
    )

    validate_args(args)

    assert args.cache_ratio == 0.5
    assert bench_utils.compute_shared_prefix_len(args.input_len, args.cache_ratio) == 3


@pytest.mark.parametrize(
    ("cli_args", "message"),
    [
        (
            ["--dataset", "gpqa", "--cache-ratio", "0.5"],
            "--dataset random",
        ),
        (
            ["--dataset", "random", "--num-requests", "2", "--cache-ratio", "-0.1"],
            "--cache-ratio",
        ),
        (
            ["--dataset", "random", "--num-requests", "2", "--cache-ratio", "1.1"],
            "--cache-ratio",
        ),
        (
            [
                "--dataset",
                "random",
                "--num-requests",
                "2",
                "--input-len",
                "1",
                "--cache-ratio",
                "1",
            ],
            "too small",
        ),
        (
            [
                "--dataset",
                "random",
                "--num-requests",
                "2",
                "--input-len",
                "10",
                "--random-range-ratio",
                "0.5",
                "--cache-ratio",
                "0.6",
            ],
            "minimum sampled input's cacheable length",
        ),
    ],
)
def test_validate_args_rejects_invalid_cache_ratio(cli_args, message):
    with pytest.raises(ValueError, match=message):
        validate_args(bench_utils.parse_args(cli_args))


@pytest.mark.parametrize(
    ("input_len", "range_ratio", "cache_ratio", "prefix_len"),
    [(8, 1.0, 0.5, 3), (6, 1.0, 1.0, 5), (10, 0.5, 0.5, 4)],
)
def test_generate_random_requests_shares_configured_prefix(
    input_len, range_ratio, cache_ratio, prefix_len
):
    bench_utils.set_seed(7)
    requests = generate_random_requests(
        input_len=input_len,
        output_len=1,
        num_requests=5,
        range_ratio=range_ratio,
        cache_ratio=cache_ratio,
    )

    prefix = requests[0]["prompt"][:prefix_len]
    for payload in requests:
        assert (
            max(int(input_len * range_ratio), 1) <= len(payload["prompt"]) <= input_len
        )
        assert payload["prompt"][:prefix_len] == prefix


def _patch_benchmark_run(monkeypatch, requests):
    events = []

    @asynccontextmanager
    async def fake_session(*_args, **_kwargs):
        yield object()

    async def fake_flush_cache(_session, _url):
        events.append(("flush", None))

    async def fake_run_requests(_session, _url, payloads, *_args, **_kwargs):
        payloads = list(payloads)
        events.append(("run", payloads))
        return [OutputMetric(success=True) for _ in payloads]

    monkeypatch.setattr(bench, "load_requests", lambda _args: requests)
    monkeypatch.setattr(bench, "_create_bench_client_session", fake_session)
    monkeypatch.setattr(bench, "flush_cache", fake_flush_cache)
    monkeypatch.setattr(bench, "run_requests", fake_run_requests)
    monkeypatch.setattr(bench, "handle_outputs", lambda **_kwargs: None)
    return events


def test_cache_ratio_flushes_then_primes_exact_prefix(monkeypatch):
    requests = [
        {"prompt": [1, 2, 3, 4, 5, 6, 7, 8], "max_tokens": 2},
    ]
    events = _patch_benchmark_run(monkeypatch, requests)
    args = bench_utils.parse_args(
        [
            "--base-url",
            "http://localhost:8888",
            "--dataset",
            "random",
            "--input-len",
            "8",
            "--num-requests",
            "1",
            "--num-warmup-requests",
            "2",
            "--cache-ratio",
            "0.5",
        ]
    )

    asyncio.run(bench.run_benchmark(args))

    assert events == [
        ("flush", None),
        (
            "run",
            [
                {"prompt": [1, 2, 3], "max_tokens": 1, "ignore_eos": True},
                {"prompt": [1, 2, 3], "max_tokens": 1, "ignore_eos": True},
            ],
        ),
        ("run", requests),
    ]


def test_regular_warmup_flushes_before_formal_run(monkeypatch):
    requests = [{"prompt": [index], "max_tokens": 1} for index in range(3)]
    events = _patch_benchmark_run(monkeypatch, requests)
    args = bench_utils.parse_args(
        [
            "--base-url",
            "http://localhost:8888",
            "--dataset",
            "random",
            "--input-len",
            "1",
            "--output-len",
            "1",
            "--num-requests",
            "3",
            "--num-warmup-requests",
            "1",
        ]
    )

    asyncio.run(bench.run_benchmark(args))

    assert events == [
        ("run", requests[:1]),
        ("flush", None),
        ("run", requests),
    ]


def test_repeat_flushes_cache_before_each_round(monkeypatch):
    requests = [{"prompt": [index], "max_tokens": 1} for index in range(3)]
    events = _patch_benchmark_run(monkeypatch, requests)
    args = bench_utils.parse_args(
        [
            "--base-url",
            "http://localhost:8888",
            "--dataset",
            "random",
            "--input-len",
            "1",
            "--output-len",
            "1",
            "--num-requests",
            "3",
            "--num-warmup-requests",
            "1",
            "--repeat",
            "2",
        ]
    )

    asyncio.run(bench.run_benchmark(args))

    assert events == [
        ("run", requests[:1]),
        ("flush", None),
        ("run", requests),
        ("flush", None),
        ("run", requests),
    ]


def test_repeat_flushes_cache_when_warmup_is_disabled(monkeypatch):
    requests = [{"prompt": [index], "max_tokens": 1} for index in range(3)]
    events = _patch_benchmark_run(monkeypatch, requests)
    args = bench_utils.parse_args(
        [
            "--base-url",
            "http://localhost:8888",
            "--dataset",
            "random",
            "--input-len",
            "1",
            "--output-len",
            "1",
            "--num-requests",
            "3",
            "--disable-warmup",
            "--repeat",
            "2",
        ]
    )
    validate_args(args)

    assert args.num_warmup_requests == 0
    asyncio.run(bench.run_benchmark(args))

    assert events == [
        ("flush", None),
        ("run", requests),
        ("flush", None),
        ("run", requests),
    ]


def test_repeat_gt_1_sleeps_before_flush_cache(monkeypatch):
    assert bench.REPEAT_FLUSH_CACHE_BUFFER_SECONDS == 0.5
    requests = [{"prompt": [index], "max_tokens": 1} for index in range(2)]
    events = _patch_benchmark_run(monkeypatch, requests)

    async def fake_sleep(delay):
        events.append(("sleep", delay))

    monkeypatch.setattr(bench.asyncio, "sleep", fake_sleep)

    args_r3 = bench_utils.parse_args(
        [
            "--base-url",
            "http://localhost:8888",
            "--dataset",
            "random",
            "--input-len",
            "1",
            "--output-len",
            "1",
            "--num-requests",
            "2",
            "--disable-warmup",
            "--repeat",
            "3",
        ]
    )
    validate_args(args_r3)
    asyncio.run(bench.run_benchmark(args_r3))
    assert events == [
        ("flush", None),
        ("run", requests),
        ("sleep", bench.REPEAT_FLUSH_CACHE_BUFFER_SECONDS),
        ("flush", None),
        ("run", requests),
        ("sleep", bench.REPEAT_FLUSH_CACHE_BUFFER_SECONDS),
        ("flush", None),
        ("run", requests),
    ]

    events.clear()
    args_r1 = bench_utils.parse_args(
        [
            "--base-url",
            "http://localhost:8888",
            "--dataset",
            "random",
            "--input-len",
            "1",
            "--output-len",
            "1",
            "--num-requests",
            "2",
            "--disable-warmup",
            "--repeat",
            "1",
        ]
    )
    validate_args(args_r1)
    asyncio.run(bench.run_benchmark(args_r1))
    assert events == [
        ("flush", None),
        ("run", requests),
    ]

    events.clear()
    args_no_flush = bench_utils.parse_args(
        [
            "--base-url",
            "http://localhost:8888",
            "--dataset",
            "random",
            "--input-len",
            "1",
            "--output-len",
            "1",
            "--num-requests",
            "2",
            "--disable-warmup",
            "--disable-flush-cache",
            "--repeat",
            "2",
        ]
    )
    validate_args(args_no_flush)
    asyncio.run(bench.run_benchmark(args_no_flush))
    assert events == [
        ("run", requests),
        ("run", requests),
    ]

    events.clear()
    args_sweep = bench_utils.parse_args(
        [
            "--base-url",
            "http://localhost:8888",
            "--dataset",
            "random",
            "--input-len",
            "1",
            "--output-len",
            "1",
            "--num-requests",
            "2",
            "--disable-warmup",
            "--max-concurrency",
            "1",
            "2",
            "--repeat",
            "2",
        ]
    )
    validate_args(args_sweep)
    asyncio.run(bench.run_benchmark(args_sweep))
    assert events == [
        ("flush", None),
        ("run", requests),
        ("sleep", bench.REPEAT_FLUSH_CACHE_BUFFER_SECONDS),
        ("flush", None),
        ("run", requests),
        ("sleep", bench.REPEAT_FLUSH_CACHE_BUFFER_SECONDS),
        ("flush", None),
        ("run", requests),
        ("sleep", bench.REPEAT_FLUSH_CACHE_BUFFER_SECONDS),
        ("flush", None),
        ("run", requests),
    ]


def test_disable_warmup_overrides_debug_mode_warmup(monkeypatch):
    requests = [{"prompt": [index], "max_tokens": 1} for index in range(3)]
    events = _patch_benchmark_run(monkeypatch, requests)
    args = bench_utils.parse_args(
        [
            "--base-url",
            "http://localhost:8888",
            "--dataset",
            "random",
            "--input-len",
            "1",
            "--output-len",
            "1",
            "--debug",
            "--disable-warmup",
        ]
    )
    validate_args(args)

    asyncio.run(bench.run_benchmark(args))

    assert args.num_warmup_requests == 0
    assert events == [
        ("flush", None),
        ("run", requests),
    ]


def test_disable_flush_cache_still_runs_independent_warmup_once(monkeypatch):
    requests = [{"prompt": [index], "max_tokens": 1} for index in range(5)]
    events = _patch_benchmark_run(monkeypatch, requests)
    args = bench_utils.parse_args(
        [
            "--base-url",
            "http://localhost:8888",
            "--dataset",
            "random",
            "--input-len",
            "1",
            "--output-len",
            "1",
            "--num-requests",
            "5",
            "--num-warmup-requests",
            "2",
            "--max-concurrency",
            "2",
            "2",
            "--disable-flush-cache",
        ]
    )

    rc = asyncio.run(bench.run_benchmark(args))

    assert rc == 0
    assert events == [
        ("run", requests[:2]),
        ("run", requests),
        ("run", requests),
    ]


def test_cache_ratio_reprimes_prefix_on_each_flushed_concurrency(monkeypatch):
    requests = [
        {"prompt": [1, 2, 3, 4, 5, 6, 7, 8], "max_tokens": 2},
    ]
    events = _patch_benchmark_run(monkeypatch, requests)
    args = bench_utils.parse_args(
        [
            "--base-url",
            "http://localhost:8888",
            "--dataset",
            "random",
            "--input-len",
            "8",
            "--num-requests",
            "1",
            "--num-warmup-requests",
            "2",
            "--cache-ratio",
            "0.5",
            "--max-concurrency",
            "1",
            "1",
        ]
    )

    asyncio.run(bench.run_benchmark(args))

    prefixes = [
        {"prompt": [1, 2, 3], "max_tokens": 1, "ignore_eos": True},
        {"prompt": [1, 2, 3], "max_tokens": 1, "ignore_eos": True},
    ]
    assert events == [
        ("flush", None),
        ("run", prefixes),
        ("run", requests),
        ("flush", None),
        ("run", prefixes),
        ("run", requests),
    ]


def test_random_dataset_uses_completions_api():
    assert (
        get_request_url("http://localhost:8888", "random")
        == "http://localhost:8888/v1/completions"
    )


def test_read_session_requests_groups_jsonl_files(tmp_path):
    (tmp_path / "b.jsonl").write_text('{"id": 2}\n', encoding="utf-8")
    (tmp_path / "a.jsonl").write_text('{"id": 1}\n\n{"id": 3}\n', encoding="utf-8")

    assert session_reply_bench.read_session_requests(str(tmp_path / "*.jsonl")) == [
        [{"id": 1}, {"id": 3}],
        [{"id": 2}],
    ]


def test_session_wrapper_holds_one_semaphore_slot_and_preserves_order(monkeypatch):
    active = 0
    max_active = 0
    completed = {"a": [], "b": []}

    async def fake_request(session, url, payload):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0)
        completed[payload["session"]].append(payload["id"])
        active -= 1
        return OutputMetric(success=True, payload=payload)

    async def no_wait(_request_rate):
        return None

    monkeypatch.setattr(session_reply_bench, "request_func", fake_request)
    monkeypatch.setattr(session_reply_bench, "wait_for_request_interval", no_wait)
    args = Namespace(
        model="session-model",
        override_payload='{"temperature": 0}',
        request_rate=float("inf"),
    )

    async def run():
        semaphore = asyncio.Semaphore(2)
        return await asyncio.gather(
            session_reply_bench.request_func_wrapper(
                args,
                None,
                "url",
                [{"session": "a", "id": 1}, {"session": "a", "id": 2}],
                semaphore,
            ),
            session_reply_bench.request_func_wrapper(
                args,
                None,
                "url",
                [{"session": "b", "id": 3}, {"session": "b", "id": 4}],
                semaphore,
            ),
        )

    outputs = asyncio.run(run())

    assert max_active == 2
    assert completed == {"a": [1, 2], "b": [3, 4]}
    assert outputs[0][0].payload == {
        "session": "a",
        "id": 1,
        "model": "session-model",
        "temperature": 0,
    }


def test_session_parse_args_accepts_positional_and_option_path():
    positional = session_reply_bench.parse_args(["sessions/*.jsonl"])
    option = session_reply_bench.parse_args(
        [
            "--payload-regex-path",
            "sessions/*.jsonl",
            "--metric-path",
            "metrics.jsonl",
            "--disable-warmup",
        ]
    )
    session_reply_bench.validate_args(option)

    assert (
        positional.payload_regex_path == option.payload_regex_path == "sessions/*.jsonl"
    )
    assert option.metric_path == "metrics.jsonl"
    assert option.disable_warmup is True
    assert option.num_warmup_sessions == 0


def test_cli_dispatches_session_bench(monkeypatch):
    calls = []

    monkeypatch.setattr(
        "ai_infra_bench.performance.session_reply_bench.main",
        lambda argv: calls.append(argv) or 0,
    )

    assert cli_main(["session-reply-bench", "sessions/*.jsonl"]) == 0
    assert calls == [["sessions/*.jsonl"]]


def test_get_request_waits_only_between_requests(monkeypatch):
    waits = []

    async def record_wait(request_rate):
        waits.append(request_rate)

    async def collect():
        return [request async for request in bench_utils.get_request([1, 2, 3], 4)]

    monkeypatch.setattr(bench_utils, "wait_for_request_interval", record_wait)

    assert asyncio.run(collect()) == [1, 2, 3]
    assert waits == [4, 4]


def test_run_requests_prepares_copied_payloads(monkeypatch):
    captured = []
    original = {"min_tokens": 0, "model": "recorded-model"}

    async def record_request(session, request_url, payload, sem=None):
        captured.append(payload)
        return OutputMetric(payload=payload)

    monkeypatch.setattr("ai_infra_bench.performance.bench.request_func", record_request)

    outputs = asyncio.run(
        run_requests(
            session=None,
            request_url="http://localhost/v1/chat/completions",
            requests=[original],
            model="benchmark-model",
            override_payload=None,
            semaphore=asyncio.Semaphore(1),
            pbar=None,
        )
    )

    assert captured == [{"model": "benchmark-model"}]
    assert outputs[0].payload == captured[0]
    assert original == {"min_tokens": 0, "model": "recorded-model"}


def test_run_requests_namespaces_rids_per_batch(monkeypatch):
    captured = []

    async def record_request(_session, _request_url, payload, sem=None):
        captured.append(payload["rid"])
        return OutputMetric(payload=payload)

    monkeypatch.setattr(bench, "request_func", record_request)

    async def run_batch():
        return await run_requests(
            None,
            "unused",
            [{"rid": "request-1"}, {"rid": "request-2"}],
            None,
            None,
            max_concurrency=1,
        )

    asyncio.run(run_batch())
    asyncio.run(run_batch())

    assert captured[0].startswith("request-1-")
    assert captured[1].startswith("request-2-")
    assert captured[0].rsplit("-", 1)[1] == captured[1].rsplit("-", 1)[1]
    assert captured[0].rsplit("-", 1)[1] != captured[2].rsplit("-", 1)[1]


def test_run_requests_updates_average_output_throughput(monkeypatch):
    class Progress:
        def __init__(self):
            self.updates = 0
            self.postfixes = []

        def update(self, count):
            self.updates += count

        def set_postfix(self, values):
            self.postfixes.append(values)

    async def return_output(session, request_url, payload, sem=None):
        assert sem is None  # run_requests holds the semaphore during preparation.
        return OutputMetric(
            success=True,
            completion_tokens=payload["completion_tokens"],
        )

    # Concurrent requests can complete in the same event-loop tick. The running
    # average must use total benchmark time, not the tiny gap between callbacks.
    times = iter([12.0, 12.0001, 20.0])
    progress = Progress()
    monkeypatch.setattr("ai_infra_bench.performance.bench.request_func", return_output)
    monkeypatch.setattr(
        "ai_infra_bench.performance.bench.time.perf_counter", lambda: next(times)
    )

    asyncio.run(
        run_requests(
            session=None,
            request_url="http://localhost/v1/chat/completions",
            requests=[
                {"completion_tokens": 10},
                {"completion_tokens": 20},
                {"completion_tokens": 1},
            ],
            model=None,
            override_payload=None,
            semaphore=asyncio.Semaphore(1),
            pbar=progress,
            benchmark_start_time=10.0,
        )
    )

    assert progress.updates == 3
    assert progress.postfixes == [
        {"Avg TPS": "5.00 tokens/s"},
        {"Avg TPS": "15.00 tokens/s"},
        {"Avg TPS": "3.10 tokens/s"},
    ]


@pytest.mark.parametrize("request_rate", [float("inf"), 10.0])
def test_run_requests_prepares_only_when_worker_is_ready(monkeypatch, request_rate):
    async def run():
        release = asyncio.Event()
        busy = asyncio.Event()
        arrivals_done = asyncio.Event()
        prepared = []
        consumed = []
        original_prepare = bench.prepare_payload

        def prepare(payload, *args):
            prepared.append(payload["id"])
            return original_prepare(payload, *args)

        def requests():
            for index in range(20):
                consumed.append(index)
                yield {"id": index}

        async def arrivals(payloads, rate):
            assert rate == request_rate
            for payload in payloads:
                yield payload
                await asyncio.sleep(0)
            arrivals_done.set()

        async def request(_session, _url, payload):
            if len(prepared) == 2:
                busy.set()
            await release.wait()
            return OutputMetric(payload=payload)

        monkeypatch.setattr(bench, "prepare_payload", prepare)
        monkeypatch.setattr(bench, "request_func", request)
        monkeypatch.setattr(bench, "get_request", arrivals)
        task = asyncio.create_task(
            run_requests(
                None,
                "unused",
                requests(),
                None,
                None,
                request_rate=request_rate,
                max_concurrency=2,
            )
        )
        try:
            await asyncio.wait_for(busy.wait(), 2)
            if request_rate != float("inf"):
                # Offered arrivals continue while workers are occupied.
                await asyncio.wait_for(arrivals_done.wait(), 2)
                assert len(consumed) == 20
            else:
                # Two active, two queued, at most one awaiting enqueue.
                assert len(consumed) <= 5
            assert prepared == [0, 1]
        finally:
            release.set()
            outputs = await asyncio.wait_for(task, 2)
        assert [output.payload["id"] for output in outputs] == list(range(20))

    asyncio.run(run())


def test_run_requests_preserves_input_order_on_out_of_order_completion(monkeypatch):
    async def run():
        second_done = asyncio.Event()
        completed = []

        async def request(_session, _url, payload):
            if payload["id"] == 0:
                await second_done.wait()
            else:
                second_done.set()
            completed.append(payload["id"])
            return OutputMetric(payload=payload)

        monkeypatch.setattr(bench, "request_func", request)
        outputs = await asyncio.wait_for(
            run_requests(
                None, "unused", [{"id": 0}, {"id": 1}], None, None, max_concurrency=2
            ),
            2,
        )
        assert completed == [1, 0]
        assert [output.payload["id"] for output in outputs] == [0, 1]

    asyncio.run(run())


def test_run_requests_cancels_workers_when_producer_fails(monkeypatch):
    async def run():
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def request(_session, _url, _payload):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        async def arrivals(_requests, _rate):
            yield {"id": 0}
            await started.wait()
            raise ValueError("broken input")

        monkeypatch.setattr(bench, "request_func", request)
        monkeypatch.setattr(bench, "get_request", arrivals)
        with pytest.raises(ValueError, match="broken input"):
            await asyncio.wait_for(
                run_requests(None, "unused", [], None, None, max_concurrency=2), 2
            )
        assert cancelled.is_set()

    asyncio.run(run())


def test_output_metric_uses_shared_response_metric_extraction():
    output = OutputMetric()

    output.update_response_metrics(
        {
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 4},
            },
            "sglext": {
                "cached_tokens_details": {"device": 3, "host": 1},
                "spec_tokens_details": {
                    "spec_num_proposed_drafts": 5,
                    "spec_correct_drafts_histogram": [1, 2],
                },
            },
        }
    )

    assert output.prompt_tokens == 10
    assert output.completion_tokens == 2
    assert output.cached_tokens == 4
    assert output.cached_tokens_device == 3
    assert output.cached_tokens_host == 1
    assert output.spec_num_proposed_drafts == 5
    assert output.spec_correct_drafts_histogram == [1, 2]
    assert output.spec_num_proposed_drafts == 5
    assert output.spec_correct_drafts_histogram == [1, 2]
    assert output.spec_num_proposed_drafts == 5
    assert output.spec_correct_drafts_histogram == [1, 2]


def test_output_metric_keeps_cached_tokens_across_zero_stream_chunks():
    output = OutputMetric()
    output.update_response_metrics(
        {
            "usage": {"prompt_tokens_details": {"cached_tokens": 8}},
            "sglext": {"cached_tokens_details": {"device": 8, "host": 0}},
        }
    )
    output.update_response_metrics(
        {
            "usage": {
                "prompt_tokens": 9,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
            "sglext": {"cached_tokens_details": {"device": 0, "host": 0}},
        }
    )

    assert output.cached_tokens == 8
    assert output.cached_tokens_device == 8
    assert output.prompt_tokens == 9
    assert output.completion_tokens == 2


def test_output_metric_counts_l3_storage_cached_tokens_and_preserves_across_chunks():
    output = OutputMetric()
    output.update_response_metrics(
        {
            "usage": {
                "prompt_tokens": 100,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
            "sglext": {
                "cached_tokens_details": {
                    "device": 10,
                    "host": 20,
                    "storage": 50,
                    "storage_backend": "HiCacheFile",
                }
            },
        }
    )
    output.update_response_metrics(
        {
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
            "sglext": {
                "cached_tokens_details": {
                    "device": 0,
                    "host": 0,
                    "storage": 0,
                    "storage_backend": None,
                }
            },
        }
    )

    assert output.cached_tokens == 80
    assert output.cached_tokens_device == 10
    assert output.cached_tokens_host == 20
    assert output.cached_tokens_storage == 50
    assert output.cached_tokens_storage_backend == "HiCacheFile"


def test_benchmark_summary_and_yaml_include_l3_storage_cached_tokens(
    monkeypatch, tmp_path
):
    import yaml

    tables = []
    monkeypatch.setattr(
        bench_utils,
        "print_table",
        lambda title, rows: tables.append((title, rows)),
    )
    output = OutputMetric(
        success=True,
        prompt_tokens=101,
        completion_tokens=10,
        cached_tokens=80,
        cached_tokens_device=10,
        cached_tokens_host=20,
        cached_tokens_storage=50,
        cached_tokens_storage_backend="3fs",
        latency_ms=25.0,
    )
    yaml_path = tmp_path / "l3_metrics.yaml"
    handle_outputs(
        [output],
        duration_s=1.0,
        max_concurrency=1,
        request_rate=float("inf"),
        metric_path=str(yaml_path),
    )

    summary_rows = next(
        rows for title, rows in tables if title.startswith("Benchmark Summary")
    )
    summary = {row[0]: row[1] for row in summary_rows[1:]}
    assert summary["Total cached tokens"] == "80 tokens"
    assert summary["Total cached tokens device"] == "10 (12.50%) tokens"
    assert summary["Total cached tokens host"] == "20 (25.00%) tokens"
    assert summary["Total cached tokens storage"] == "50 (62.50%) tokens"
    assert summary["Cache storage backend"] == "3fs"
    assert summary["Global cache ratio"] == "80.00%"

    doc = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert doc["summary"]["total_cached_tokens"] == 80
    assert doc["summary"]["cached_tokens_device"] == 10
    assert doc["summary"]["cached_tokens_host"] == 20
    assert doc["summary"]["cached_tokens_storage"] == 50
    assert doc["summary"]["cached_tokens_storage_backend"] == "3fs"


def test_handle_outputs_supports_zero_cached_tokens():
    output = OutputMetric(
        success=True,
        prompt_tokens=2,
        completion_tokens=1,
        latency_ms=10,
    )

    handle_outputs([output], duration_s=1, max_concurrency=1, request_rate=1)


def test_handle_outputs_supports_single_request_without_usage(monkeypatch):
    tables = []
    monkeypatch.setattr(
        bench_utils,
        "print_table",
        lambda title, rows: tables.append((title, rows)),
    )
    output = OutputMetric(
        success=True,
        latency_ms=12.5,
    )

    handle_outputs(
        [output],
        duration_s=0.0125,
        max_concurrency=1,
        request_rate=float("inf"),
        benchmark_mode=False,
    )

    result_rows = next(rows for title, rows in tables if title == "Request Result")
    assert ["Status", "Success"] in result_rows
    assert ["Finish reason", "N/A"] in result_rows
    assert not any(title.startswith("Benchmark Summary") for title, _ in tables)
    assert not any(title == "Finish Reason Statistics" for title, _ in tables)

    latency_rows = next(
        rows for title, rows in tables if title == "Latency & Token Metrics"
    )
    assert latency_rows[0] == ["Metric", "Value", "Unit"]
    latency_metrics = {row[0]: row[1:] for row in latency_rows[1:]}
    assert latency_metrics["TTFT"] == ["N/A", "ms"]
    assert latency_metrics["TPOT(ecl the ttft)"] == ["N/A", "ms"]
    assert latency_metrics["Latency"] == ["12.50", "ms"]


def test_handle_outputs_keeps_percentiles_for_multiple_requests(monkeypatch):
    tables = []
    monkeypatch.setattr(
        bench_utils,
        "print_table",
        lambda title, rows: tables.append((title, rows)),
    )
    outputs = [
        OutputMetric(success=True, prompt_tokens=1, latency_ms=10),
        OutputMetric(success=True, prompt_tokens=1, latency_ms=20),
    ]

    handle_outputs(outputs, duration_s=0.02, max_concurrency=2, request_rate=1)

    latency_rows = next(
        rows for title, rows in tables if title == "Latency & Token Metrics"
    )
    assert latency_rows[0] == ["Metric", "Mean", "P50", "P95", "P99", "Unit"]


def test_handle_outputs_keeps_percentiles_for_single_benchmark_request(monkeypatch):
    tables = []
    monkeypatch.setattr(
        bench_utils,
        "print_table",
        lambda title, rows: tables.append((title, rows)),
    )

    handle_outputs(
        [OutputMetric(success=True, latency_ms=10)],
        duration_s=0.01,
        max_concurrency=1,
        request_rate=1,
    )

    latency_rows = next(
        rows for title, rows in tables if title == "Latency & Token Metrics"
    )
    assert latency_rows[0] == ["Metric", "Mean", "P50", "P95", "P99", "Unit"]


def test_handle_outputs_keeps_stable_plot_metadata(monkeypatch):
    tables = []
    monkeypatch.setattr(
        bench_utils,
        "print_table",
        lambda title, rows: tables.append((title, rows)),
    )

    metric_tables = handle_outputs(
        [OutputMetric(success=True, latency_ms=10)],
        duration_s=0.01,
        max_concurrency=8,
        request_rate=1,
        label="server-a",
    )

    assert metric_tables["label"] == "server-a"
    assert metric_tables["max_concurrency"] == 8
    assert metric_tables["timestamp"]
    summary_title = f"Benchmark Summary (server-a {metric_tables['timestamp']})"
    assert any(title == summary_title for title, _ in tables)
    assert summary_title in metric_tables


def test_handle_outputs_dumps_all_outputs_before_filtering(tmp_path):
    outputs = [
        OutputMetric(
            payload={"request_id": 1},
            success=False,
            content="完整回答",
            reasoning_content="reasoning",
            tool_calls='{"name":"tool"}',
            error_message="failed",
        ),
        OutputMetric(
            payload={"request_id": 2},
            success=False,
            error_message="failed again",
        ),
    ]
    dump_path = tmp_path / "all_outputs.jsonl"
    metrics_path = tmp_path / "failed_metrics.json"

    handle_outputs(
        outputs,
        duration_s=1,
        max_concurrency=1,
        request_rate=1,
        dump_path=str(dump_path),
        metric_path=str(metrics_path),
    )

    dumped_text = dump_path.read_text(encoding="utf-8")
    dumped_outputs = [json.loads(line) for line in dumped_text.splitlines()]
    assert dumped_outputs == [asdict(output) for output in outputs]
    assert "完整回答" in dumped_text
    failed_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert failed_metrics["Benchmark Results"] == [
        {"Metric": "Total requests", "Value": "2"},
        {"Metric": "Successful requests", "Value": "0"},
        {"Metric": "Failed requests", "Value": "2"},
        {"Metric": "Status", "Value": "No successful requests"},
    ]


def test_dump_metric_tables_writes_json_and_appends_jsonl(tmp_path):
    first_metrics = {"Benchmark Summary": [{"Metric": "run", "Value": "1"}]}
    second_metrics = {"Benchmark Summary": [{"Metric": "run", "Value": "2"}]}

    json_path = tmp_path / "metrics.json"
    json_path.write_text('{"stale": true}', encoding="utf-8")
    bench_utils.maybe_dump_metric_tables(first_metrics, str(json_path))
    assert json.loads(json_path.read_text(encoding="utf-8")) == first_metrics

    jsonl_path = tmp_path / "metrics.jsonl"
    bench_utils.maybe_dump_metric_tables(first_metrics, str(jsonl_path))
    bench_utils.maybe_dump_metric_tables(second_metrics, str(jsonl_path))
    assert [
        json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()
    ] == [first_metrics, second_metrics]

    with pytest.raises(ValueError, match=r"\.json or \.jsonl"):
        bench_utils.maybe_dump_metric_tables(
            first_metrics, str(tmp_path / "metrics.txt")
        )


def test_benchmark_summary_includes_total_output_tokens(monkeypatch, tmp_path):
    tables = []
    monkeypatch.setattr(
        bench_utils,
        "print_table",
        lambda title, rows: tables.append((title, rows)),
    )
    outputs = [
        OutputMetric(
            success=True,
            prompt_tokens=2,
            completion_tokens=10,
            reasoning_tokens=3,
        ),
        OutputMetric(
            success=True,
            prompt_tokens=2,
            completion_tokens=20,
            reasoning_tokens=7,
        ),
        OutputMetric(
            success=False,
            prompt_tokens=2,
            completion_tokens=100,
            reasoning_tokens=100,
        ),
    ]

    metrics_path = tmp_path / "metrics.json"
    returned_tables = handle_outputs(
        outputs,
        duration_s=2,
        max_concurrency=1,
        request_rate=1,
        metric_path=str(metrics_path),
    )

    assert returned_tables["label"] == ""
    summary_title = f"Benchmark Summary ({returned_tables['timestamp']})"
    summary_rows = next(rows for title, rows in tables if title == summary_title)
    assert ["Total completion tokens", "30 tokens"] in summary_rows
    assert ["Total reasoning tokens", "10 tokens"] in summary_rows

    metric_tables = json.loads(metrics_path.read_text(encoding="utf-8"))
    summary_metrics = {
        row["Metric"]: row["Value"] for row in metric_tables[summary_title]
    }
    assert summary_metrics["Total completion tokens"] == "30 tokens"
    assert summary_metrics["Total reasoning tokens"] == "10 tokens"
    assert "Latency & Token Metrics" in metric_tables
    assert "Finish Reason Statistics" in metric_tables


def test_spec_accept_length_is_weighted_by_verify_ct(monkeypatch):
    tables = []
    monkeypatch.setattr(
        bench_utils,
        "print_table",
        lambda title, rows: tables.append((title, rows)),
    )
    outputs = [
        OutputMetric(
            success=True,
            prompt_tokens=2,
            completion_tokens=10,
            spec_num_proposed_drafts=10,
            spec_num_correct_drafts=0,
            spec_verify_ct=10,
            spec_accept_length=1.0,
            spec_correct_drafts_histogram=[10],
        ),
        OutputMetric(
            success=True,
            prompt_tokens=2,
            completion_tokens=100,
            spec_num_proposed_drafts=80,
            spec_num_correct_drafts=80,
            spec_verify_ct=20,
            spec_accept_length=5.0,
            spec_correct_drafts_histogram=[0, 0, 0, 0, 20],
        ),
        OutputMetric(
            success=True,
            prompt_tokens=2,
            completion_tokens=50,
        ),
    ]

    handle_outputs(outputs, duration_s=1, max_concurrency=1, request_rate=1)

    spec_rows = next(
        rows for title, rows in tables if title == "Spec Tokens Statistics"
    )
    spec_metrics = {row[0]: row[1] for row in spec_rows[1:]}
    assert spec_metrics["Avg Spec Accept Length(All Verify)"] == "3.67"
    assert "Avg Spec Accept Length" not in spec_metrics
    assert spec_metrics["Avg Spec Accept Rate(All Verify)"] == "88.89%"
    assert "Avg Spec Accept Rate" not in spec_metrics
    assert "Total Verify Count" in spec_metrics


def test_format_histogram_percentages():
    assert format_histogram_percentages([1, 2, 1]) == "[25.00%, 50.00%, 25.00%]"
    assert format_histogram_percentages([0, 0]) == "[]"


def test_maybe_dump_outputs_with_finish_reason_length(tmp_path):
    dump_path = tmp_path / "filtered_dump.jsonl"
    outputs = [
        OutputMetric(finish_reason="length", content="cut off"),
        OutputMetric(finish_reason="stop", content="complete"),
    ]
    bench_utils.maybe_dump_outputs(
        outputs=outputs,
        dump_path=str(dump_path),
        dump_content="all",
        dump_finish_reason_length=True,
    )
    lines = dump_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["finish_reason"] == "length"
    assert record["content"] == "cut off"


def test_load_requests_reads_payload_from_stdin(monkeypatch):
    import io

    monkeypatch.setattr(
        "ai_infra_bench.utils.io.sys.stdin",
        io.StringIO('{"messages": [{"role": "user", "content": "hi"}]}\n'),
    )
    args = bench_utils.parse_args(["--payload-path", "-", "--num-requests", "3"])
    validate_args(args)
    loaded = load_requests(args)
    assert len(loaded) == 3
    assert loaded[0]["messages"][0]["content"] == "hi"


def test_handle_outputs_computes_goodput_itl_and_total_throughput(monkeypatch):
    tables = []
    monkeypatch.setattr(
        bench_utils,
        "print_table",
        lambda title, rows: tables.append((title, rows)),
    )
    outputs = [
        OutputMetric(
            success=True,
            ttft_ms=100.0,
            latency_ms=400.0,
            itl_ms=[10.0, 20.0],
            prompt_tokens=20,
            completion_tokens=11,
            finish_reason="stop",
        ),
        OutputMetric(
            success=True,
            ttft_ms=600.0,
            latency_ms=900.0,
            itl_ms=[30.0, 30.0],
            prompt_tokens=20,
            completion_tokens=11,
            finish_reason="custom_stop",
        ),
    ]
    returned = handle_outputs(
        outputs,
        duration_s=2.0,
        max_concurrency=2,
        request_rate=float("inf"),
        goodput_thresholds={"ttft": 500.0, "itl": 25.0},
    )
    summary_rows = next(
        rows for title, rows in tables if title.startswith("Benchmark Summary")
    )
    summary = {row[0]: row[1] for row in summary_rows[1:]}
    assert summary["Input throughput"] == "20.00 tokens/s"
    assert summary["Output throughput"] == "11.00 tokens/s"
    assert summary["Total token throughput"] == "31.00 tokens/s"
    assert summary["Request goodput"] == "0.50 req/s (50.00%)"

    latency_rows = next(
        rows for title, rows in tables if title == "Latency & Token Metrics"
    )
    latency = {row[0]: row[1:] for row in latency_rows[1:]}
    assert latency["ITL"] == ["22.50", "25.00", "30.00", "30.00", "ms"]

    finish_rows = next(
        rows for title, rows in tables if title == "Finish Reason Statistics"
    )
    finish = {row[0]: row[1] for row in finish_rows[1:]}
    assert finish["stop"] == "1"
    assert finish["custom_stop"] == "1"
    assert returned["max_concurrency"] == 2


def test_qps_mode_defaults_to_unlimited_concurrency_and_tracks_peak(monkeypatch):
    args = bench_utils.parse_args(["--qps", "10", "20"])
    validate_args(args)
    assert args.qps == [10.0, 20.0]
    assert args.max_concurrency == [None]
    assert args.metric_path == ".aib-metric.yaml"

    with pytest.raises(
        ValueError, match="cannot specify both --qps and --request-rate"
    ):
        bad = bench_utils.parse_args(["--qps", "10", "--request-rate", "5"])
        validate_args(bad)

    # Verify unlimited open-loop run_requests dispatches >32 in-flight concurrently
    gate = asyncio.Event()
    all_dispatched = asyncio.Event()
    dispatched = 0

    async def slow_request(_session, _url, payload):
        nonlocal dispatched
        dispatched += 1
        if dispatched == 40:
            all_dispatched.set()
        await gate.wait()
        return OutputMetric(success=True, payload=payload, completion_tokens=4)

    async def instant_arrivals(payloads, _rate):
        for item in payloads:
            yield item

    monkeypatch.setattr(bench, "request_func", slow_request)
    monkeypatch.setattr(bench, "get_request", instant_arrivals)

    async def run():
        stats = {}
        task = asyncio.create_task(
            run_requests(
                None,
                "http://localhost/v1/completions",
                [{"id": i} for i in range(40)],
                None,
                None,
                request_rate=100.0,
                max_concurrency=None,
                run_stats=stats,
            )
        )
        await asyncio.wait_for(all_dispatched.wait(), 2.0)
        gate.set()
        outputs = await asyncio.wait_for(task, 2.0)
        return outputs, stats

    outputs, stats = asyncio.run(run())
    assert len(outputs) == 40
    assert stats["peak_concurrency"] == 40


def test_burstiness_constant_and_gamma_intervals(monkeypatch):
    slept = []

    async def fake_sleep(delay):
        slept.append(delay)

    monkeypatch.setattr(bench_utils.asyncio, "sleep", fake_sleep)
    asyncio.run(bench_utils.wait_for_request_interval(4.0, burstiness=0.0))
    assert slept == [0.25]

    slept.clear()
    bench_utils.set_seed(42)
    asyncio.run(bench_utils.wait_for_request_interval(4.0, burstiness=2.0))
    assert len(slept) == 1 and slept[0] > 0


def test_handle_outputs_dumps_human_readable_yaml(tmp_path):
    import yaml

    yaml_path = tmp_path / ".aib-metric.yaml"
    for qps, tps in ((8.0, 240.0), (16.0, 460.0)):
        handle_outputs(
            [
                OutputMetric(
                    success=True,
                    ttft_ms=40.0,
                    latency_ms=300.0,
                    itl_ms=[12.0, 14.0],
                    prompt_tokens=128,
                    completion_tokens=int(tps / 2),
                    finish_reason="stop",
                )
            ],
            duration_s=0.5,
            max_concurrency=None,
            request_rate=qps,
            metric_path=str(yaml_path),
            label="sglang-fp8",
            peak_concurrency=19,
        )

    raw_text = yaml_path.read_text(encoding="utf-8")
    assert "ttft_ms: {mean:" in raw_text
    docs = list(yaml.safe_load_all(raw_text))
    assert len(docs) == 2
    assert docs[0]["label"] == "sglang-fp8"
    assert docs[0]["mode"] == "qps"
    assert docs[0]["max_concurrency"] == "unlimited"
    assert docs[0]["peak_concurrency"] == 19
    assert docs[0]["request_rate"] == 8.0
    assert docs[0]["summary"]["output_throughput_tps"] == 240.0
    assert docs[0]["metrics"]["ttft_ms"]["mean"] == 40.0


def test_r09_execute_benchmark_rounds_releases_outputs_after_callback(monkeypatch):
    """R09: execute_benchmark_rounds releases per-round OutputMetric lists after after_round without mutating callback references."""
    import gc
    import weakref

    class _DummyCtx:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    weak_metrics: list[weakref.ref[OutputMetric]] = []
    callback_seen_counts: list[int] = []
    alive_at_next_round: list[int] = []

    async def fake_run_requests(*_args, **_kwargs):
        batch = [
            OutputMetric(
                success=True, ttft_ms=10.0, latency_ms=100.0, itl_ms=[5.0, 5.0]
            )
            for _ in range(16)
        ]
        weak_metrics.append(weakref.ref(batch[0]))
        return batch

    monkeypatch.setattr(bench, "run_requests", fake_run_requests)
    monkeypatch.setattr(
        bench, "_create_bench_client_session", lambda *_a, **_k: _DummyCtx()
    )

    def _make_args(repeat: int = 5) -> Namespace:
        return Namespace(
            base_url="http://127.0.0.1:30000",
            api_key="EMPTY",
            model="demo",
            override_payload=None,
            max_concurrency=[4],
            qps=None,
            request_rate=float("inf"),
            burstiness=1.0,
            repeat=repeat,
            num_requests=16,
            num_warmup_requests=0,
            disable_warmup=True,
            disable_flush_cache=True,
            cache_ratio=0.0,
            input_len=64,
            debug=False,
            request_timeout=30.0,
        )

    reqs = [{"prompt": [1, 2], "max_tokens": 8} for _ in range(16)]

    async def _before_round(_global_idx, _total, _rate, _conc):
        gc.collect()
        alive_at_next_round.append(sum(1 for w in weak_metrics if w() is not None))

    async def _after_round(round_res, _ctx):
        callback_seen_counts.append(len(round_res.outputs))

    # 1) Default path with after_round releases outputs after each round completes
    results = asyncio.run(
        bench.execute_benchmark_rounds(
            _make_args(repeat=5),
            requests=reqs,
            progress_factory=lambda *_a, **_k: _DummyCtx(),
            before_round=_before_round,
            after_round=_after_round,
        )
    )
    gc.collect()
    assert len(results) == 5
    assert callback_seen_counts == [16, 16, 16, 16, 16]
    # Before each subsequent round starts, every previous round's outputs have already been freed!
    assert alive_at_next_round == [0, 0, 0, 0, 0]
    assert all(w() is None for w in weak_metrics)
    assert all(len(r.outputs) == 0 for r in results)
    assert all(
        r.status == "ok"
        and r.total_requests == 16
        and r.successful_requests == 16
        and r.failed_requests == 0
        for r in results
    )

    # 2) Callback holding a reference to round_res.outputs is NOT mutated (no .clear()!)
    held_lists: list[list[OutputMetric]] = []

    async def _hold_after_round(round_res, _ctx):
        held_lists.append(round_res.outputs)

    results_held = asyncio.run(
        bench.execute_benchmark_rounds(
            _make_args(repeat=2),
            requests=reqs,
            progress_factory=lambda *_a, **_k: _DummyCtx(),
            after_round=_hold_after_round,
        )
    )
    assert [len(lst) for lst in held_lists] == [16, 16]
    assert [len(r.outputs) for r in results_held] == [0, 0]

    # 3) Explicit retain_outputs=True and no-callback default both preserve full outputs
    results_retained = asyncio.run(
        bench.execute_benchmark_rounds(
            _make_args(repeat=2),
            requests=reqs,
            progress_factory=lambda *_a, **_k: _DummyCtx(),
            after_round=_after_round,
            retain_outputs=True,
        )
    )
    assert [len(r.outputs) for r in results_retained] == [16, 16]

    results_no_cb = asyncio.run(
        bench.execute_benchmark_rounds(
            _make_args(repeat=2),
            requests=reqs,
            progress_factory=lambda *_a, **_k: _DummyCtx(),
        )
    )
    assert [len(r.outputs) for r in results_no_cb] == [16, 16]


@pytest.mark.parametrize("dataset", ["gsm8k", "gpqa", "sharegpt"])
def test_non_random_datasets_apply_output_len_without_input_len(monkeypatch, dataset):
    raw = [
        {"messages": [{"role": "user", "content": "hello-1"}]},
        {"messages": [{"role": "user", "content": "hello-2"}]},
        {"messages": [{"role": "user", "content": "hello-3"}]},
    ]
    monkeypatch.setattr(bench, "read_packaged_requests", lambda ds: list(raw))
    ns = Namespace(
        base_url="http://127.0.0.1:30000",
        api_key="EMPTY",
        model="demo",
        override_payload=None,
        dataset=dataset,
        input_len=None,
        output_len=128,
        num_requests=None,
        num_warmup_requests=2,
        disable_warmup=False,
        disable_flush_cache=True,
        max_concurrency=[2],
        qps=None,
        request_rate=float("inf"),
        burstiness=1.0,
        repeat=1,
        request_timeout=30.0,
        metric_path=None,
        dump_path=None,
        random_range_ratio=1.0,
        cache_ratio=0.0,
        debug=False,
        filter_constrained_grammar_requests=False,
    )
    validate_args(ns)
    assert ns.num_requests is None
    loaded = load_requests(ns)
    assert len(loaded) == 3
    assert loaded[0]["messages"] == [{"role": "user", "content": "hello-1"}]
    assert all(item["max_tokens"] == 128 for item in loaded)

    # Also verify full warmup + measured round execution does not fail with None input_len.
    class _DummyCtx:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    seen_calls = []

    async def fake_run_requests(session, request_url, reqs, *args, **kwargs):
        batch = list(reqs)
        seen_calls.append(len(batch))
        return [
            OutputMetric(success=True, ttft_ms=5.0, latency_ms=20.0, itl_ms=[5.0])
            for _ in batch
        ]

    monkeypatch.setattr(bench, "run_requests", fake_run_requests)
    monkeypatch.setattr(
        bench, "_create_bench_client_session", lambda *_a, **_k: _DummyCtx()
    )
    results = asyncio.run(
        bench.execute_benchmark_rounds(
            ns,
            requests=loaded,
            progress_factory=lambda *_a, **_k: _DummyCtx(),
        )
    )
    assert seen_calls == [2, 3]
    assert len(results) == 1
    assert results[0].total_requests == 3
