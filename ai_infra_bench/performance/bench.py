# Async benchmark runner for OpenAI-compatible endpoints.
import asyncio
import json
import logging
import random
import sys
import time
import uuid
from argparse import Namespace
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
)

from ai_infra_bench.performance.bench_utils import (
    compute_random_lens,
    compute_shared_prefix_len,
    get_request,
    handle_outputs,
    normalize_flush_cache_result,
    parse_args,
    parse_goodput,
    prepare_warmup_requests,
    set_seed,
    summarize_warmup_outputs,
    validate_args,
)
from ai_infra_bench.performance.struct import OutputMetric
from ai_infra_bench.utils.io import (
    DATE_FORMAT,
    _read_json,
    read_packaged_requests,
    read_requests,
    read_requests_with_ts,
)
from ai_infra_bench.utils.req import (
    api_url,
    compute_execution_status,
    parse_override_payload,
    prepare_payload,
    sanitize_mapping_allowlist,
    sanitize_sampling_params,
    tool_filter_request,
)

if TYPE_CHECKING:
    from tqdm import tqdm

logger = logging.getLogger(__name__)

RANDOM_TOKEN_UPPER_BOUND = 10_000

BENCH_CONFIG_ALLOWLIST = (
    "base_url",
    "model",
    "dataset",
    "input_len",
    "output_len",
    "random_range_ratio",
    "cache_ratio",
    "num_requests",
    "num_warmup_requests",
    "disable_warmup",
    "disable_flush_cache",
    "max_concurrency",
    "qps",
    "request_rate",
    "burstiness",
    "repeat",
    "seed",
    "label",
    "service_version",
    "goodput",
    "request_timeout",
    "metric_path",
    "result_path",
    "debug",
    "with_ts",
    "filter_constrained_grammar_requests",
)

REPEAT_FLUSH_CACHE_BUFFER_SECONDS = 0.5


@dataclass
class BenchRoundResult:
    """Single measured benchmark round output shared by CLI and Studio."""

    round_index: int
    global_round_index: int
    total_rounds: int
    request_rate: float
    max_concurrency: int | None
    peak_concurrency: int | None
    outputs: List[OutputMetric]
    duration_s: float
    t_start_unix: float
    t_end_unix: float
    warmup_info: Dict[str, Any]
    flush_cache_info: Dict[str, Any]
    status: str
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0


def sanitized_bench_config(args: Namespace) -> Dict[str, Any]:
    """Build a safe allowlisted benchmark config snapshot without secrets or raw bodies."""
    snapshot = sanitize_mapping_allowlist(vars(args), BENCH_CONFIG_ALLOWLIST)
    if override_raw := getattr(args, "override_payload", None):
        sampling = sanitize_sampling_params(override_raw)
        if sampling:
            snapshot["override_params"] = sampling
    return snapshot


def _create_bench_client_session(*args, **kwargs):
    from ai_infra_bench.utils.client import (
        _create_bench_client_session as _create_session,
    )

    return _create_session(*args, **kwargs)


async def request_func(*args, **kwargs):
    from ai_infra_bench.performance.core import request_func as _request_func

    return await _request_func(*args, **kwargs)


async def flush_cache(*args, **kwargs):
    from ai_infra_bench.performance.core import flush_cache as _flush_cache

    return await _flush_cache(*args, **kwargs)


def generate_random_requests(
    input_len: int,
    output_len: int,
    num_requests: int,
    range_ratio: float = 1.0,
    cache_ratio: float = 0.0,
) -> List[Dict]:
    input_lens = compute_random_lens(input_len, range_ratio, num_requests)
    output_lens = compute_random_lens(output_len, range_ratio, num_requests)
    prefix_len = compute_shared_prefix_len(input_len, cache_ratio)
    if prefix_len and input_lens and prefix_len >= min(input_lens):
        raise ValueError(
            "shared prefix length exceeds a sampled input's cacheable length; "
            "lower --cache-ratio or increase --random-range-ratio"
        )
    prefix = random.choices(range(RANDOM_TOKEN_UPPER_BOUND), k=prefix_len)
    return [
        {
            "prompt": prefix
            + random.choices(
                range(RANDOM_TOKEN_UPPER_BOUND), k=input_lens[i] - prefix_len
            ),
            "max_tokens": output_lens[i],
            "ignore_eos": True,
        }
        for i in range(num_requests)
    ]


def get_request_url(base_url: str, dataset: str | None) -> str:
    endpoint = "/v1/completions" if dataset == "random" else "/v1/chat/completions"
    return api_url(base_url, endpoint)


def request_url_for_payloads(base_url: str, requests: List[Mapping[str, Any]]) -> str:
    """Choose the OpenAI endpoint from the loaded payload shape."""
    if requests and "prompt" in requests[0] and "messages" not in requests[0]:
        return api_url(base_url, "/v1/completions")
    return api_url(base_url, "/v1/chat/completions")


def load_tokenizer(tokenizer_id: str):
    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise RuntimeError(
            "ShareGPT length settings require transformers; "
            "install ai-infra-bench[data]"
        ) from error
    return AutoTokenizer.from_pretrained(tokenizer_id)


def resize_sharegpt_requests(
    requests: List[Dict],
    input_len: int,
    output_len: int,
    tokenizer,
    num_requests: int | None = None,
) -> List[Dict]:
    requests = list(requests)
    random.shuffle(requests)

    num_special_tokens = int(tokenizer.num_special_tokens_to_add())
    target_content_len = max(1, input_len - num_special_tokens)
    resized_requests = []
    for payload in requests:
        if num_requests is not None and len(resized_requests) >= num_requests:
            break

        messages = payload.get("messages") or []
        if not messages:
            continue
        content = messages[0].get("content")
        if not isinstance(content, str):
            continue

        prompt_token_ids = tokenizer.encode(content)
        prompt_len = len(prompt_token_ids)
        if prompt_len == 0:
            continue
        if prompt_len > target_content_len:
            input_ids = prompt_token_ids[:target_content_len]
        else:
            repeat_count = (target_content_len + prompt_len - 1) // prompt_len
            input_ids = (prompt_token_ids * repeat_count)[:target_content_len]

        resized_payload = dict(payload)
        resized_payload["messages"] = [
            {"role": "user", "content": tokenizer.decode(input_ids)}
        ]
        resized_payload["max_tokens"] = output_len
        resized_payload["ignore_eos"] = True
        resized_requests.append(resized_payload)

    return resized_requests


def load_requests(args: Namespace) -> List[Dict]:
    payload_path = getattr(args, "payload_path", None) or getattr(
        args, "payload_regex_path", None
    )
    if payload_path:
        if getattr(args, "with_ts", False):
            requests = read_requests_with_ts(payload_path)
        else:
            requests = read_requests(payload_path)
            if (
                len(requests) == 1
                and getattr(args, "num_requests", None)
                and (
                    payload_path == "-"
                    or Path(payload_path).is_file()
                    and payload_path.endswith(".json")
                )
            ):
                loaded_single = (
                    isinstance(_read_json(payload_path), Mapping)
                    if payload_path != "-"
                    else True
                )
                if loaded_single:
                    requests = [dict(requests[0]) for _ in range(args.num_requests)]
        logger.info(f"Read {len(requests)} requests")
        if len(requests) == 0:
            logger.error(
                f"Read 0 requests! Please check your --payload-path ({payload_path=})"
            )
    elif getattr(args, "prompt", None) is not None:
        requests = [
            {
                "messages": [{"role": "user", "content": args.prompt}],
                "max_tokens": args.output_len,
            }
            for _ in range(args.num_requests)
        ]
    elif getattr(args, "dataset", None) == "random":
        cache_ratio = getattr(args, "cache_ratio", 0.0)
        requests = generate_random_requests(
            input_len=args.input_len,
            output_len=args.output_len,
            num_requests=args.num_requests,
            range_ratio=getattr(args, "random_range_ratio", 1.0),
            cache_ratio=cache_ratio,
        )
        prefix_len = compute_shared_prefix_len(args.input_len, cache_ratio)
        if prefix_len:
            logger.info(
                f"Generated {len(requests)} random requests with a "
                f"{prefix_len}-token shared prefix"
            )
        else:
            logger.info(f"Generated {len(requests)} random requests")
    elif getattr(args, "dataset", None) in {"gsm8k", "gpqa", "sharegpt"}:
        requests = read_packaged_requests(args.dataset)
        logger.info(f"Loaded {len(requests)} {args.dataset} payloads")
        if args.dataset == "sharegpt" and getattr(args, "input_len", None) is not None:
            tokenizer = load_tokenizer(
                getattr(args, "tokenizer", None) or getattr(args, "model", None)
            )
            requests = resize_sharegpt_requests(
                requests=requests,
                input_len=args.input_len,
                output_len=args.output_len,
                tokenizer=tokenizer,
                num_requests=args.num_requests,
            )
            logger.info(
                f"Prepared {len(requests)} ShareGPT requests with "
                f"input_len={args.input_len}, output_len={args.output_len}"
            )
        elif getattr(args, "output_len", None) is not None:
            max_out = int(args.output_len)
            updated_requests: List[Dict] = []
            for payload in requests:
                item = dict(payload)
                if "max_completion_tokens" in item:
                    item["max_completion_tokens"] = max_out
                else:
                    item["max_tokens"] = max_out
                updated_requests.append(item)
            requests = updated_requests
            logger.info(
                f"Applied max output_len={max_out} to {len(requests)} {args.dataset} requests"
            )
    else:
        raise ValueError("one of --dataset or --payload-path is required")

    if getattr(args, "filter_constrained_grammar_requests", False):
        filtered_requests = [
            request for request in requests if tool_filter_request(request)
        ]
        num_filtered_requests = len(requests) - len(filtered_requests)
        logger.info(f"Filter {num_filtered_requests} due to constrained decoding")
        requests = filtered_requests
    return requests


async def _run_warmup(
    session,
    request_url: str,
    warmup_requests: List,
    args: Namespace,
    *,
    progress_factory: Callable[[int, str], Any] | None = None,
) -> List[OutputMetric]:
    if progress_factory is None:
        from tqdm import tqdm

        cm = tqdm(total=len(warmup_requests), desc="Warmup")
    else:
        cm = progress_factory(len(warmup_requests), "Warmup")

    with cm as pbar:
        outputs = await run_requests(
            session,
            request_url,
            warmup_requests,
            args.model,
            args.override_payload,
            semaphore=None,  # not set concurrency during warmup stage
            pbar=pbar,
        )
    logger.info("Warming up done (%d requests)", len(outputs))
    return outputs


async def run_requests(
    session,
    request_url: str,
    requests: Iterable[Mapping[str, Any]],
    model: str,
    override_payload: str,
    semaphore: asyncio.Semaphore | None = None,
    pbar: "tqdm | None" = None,
    request_rate: float = float("inf"),
    benchmark_start_time: float | None = None,
    max_concurrency: int | None = 32,
    *,
    burstiness: float = 1.0,
    run_stats: Dict[str, Any] | None = None,
    on_request_event: Callable[[OutputMetric], Any] | None = None,
) -> List[OutputMetric]:
    if max_concurrency is not None and max_concurrency <= 0:
        raise ValueError("max_concurrency must be positive")

    outputs: List[Any] = []
    completion_tokens_sum = 0
    in_flight = 0
    peak_concurrency = 0
    rid_suffix = uuid.uuid4().hex
    parsed_override = (
        parse_override_payload(override_payload)
        if isinstance(override_payload, str)
        else override_payload
    )

    async def run_request(
        payload: Dict[str, Any], *, planned_at_mono: float | None = None
    ) -> OutputMetric:
        nonlocal completion_tokens_sum, in_flight, peak_concurrency

        async with semaphore or nullcontext():
            payload = prepare_payload(payload, model, parsed_override)
            if payload.get("rid") is not None:
                payload["rid"] = f"{payload['rid']}-{rid_suffix}"
            in_flight += 1
            peak_concurrency = max(peak_concurrency, in_flight)
            try:
                if on_request_event is not None:
                    event_meta = (
                        {"planned_at_mono": planned_at_mono}
                        if planned_at_mono is not None
                        else None
                    )
                    output = await request_func(
                        session,
                        request_url,
                        payload,
                        on_request_event=on_request_event,
                        event_meta=event_meta,
                    )
                else:
                    output = await request_func(session, request_url, payload)
            finally:
                in_flight -= 1
        if pbar is not None:
            pbar.update(1)
            if benchmark_start_time is not None and output.success:
                completion_tokens_sum += output.completion_tokens
                elapsed_s = max(time.perf_counter() - benchmark_start_time, 1e-9)
                average_tps = completion_tokens_sum / elapsed_s
                pbar.set_postfix({"Avg TPS": f"{average_tps:.2f} tokens/s"})
        return output

    def _arrival_stream():
        if burstiness == 1.0:
            return get_request(requests, request_rate)
        return get_request(requests, request_rate, burstiness)

    if max_concurrency is None:
        # Pure open-loop mode: dispatch every arrival immediately without a
        # client-side worker cap so server queuing is measured faithfully.
        spawned: List[asyncio.Task] = []

        async def run_indexed(
            idx: int, raw_payload: Mapping[str, Any], planned_mono: float
        ) -> None:
            outputs[idx] = await run_request(
                dict(raw_payload), planned_at_mono=planned_mono
            )

        try:
            async for payload in _arrival_stream():
                index = len(outputs)
                outputs.append(None)
                spawned.append(
                    asyncio.create_task(run_indexed(index, payload, time.monotonic()))
                )
            if spawned:
                await asyncio.gather(*spawned)
        finally:
            for task in spawned:
                task.cancel()
            if spawned:
                await asyncio.gather(*spawned, return_exceptions=True)
            if run_stats is not None:
                run_stats["peak_concurrency"] = peak_concurrency
        return outputs

    # Rate-limited arrivals may queue behind busy workers. Keep their original
    # payloads untouched until a worker is ready. Saturation mode also bounds
    # the queue so a large input iterable is consumed incrementally.
    queue: asyncio.Queue = asyncio.Queue(
        maxsize=max_concurrency if request_rate == float("inf") else 0
    )

    async def worker():
        while True:
            item = await queue.get()
            try:
                if item is None:
                    return
                index, payload, planned_mono = item
                outputs[index] = await run_request(
                    payload, planned_at_mono=planned_mono
                )
            finally:
                queue.task_done()

    async def produce():
        async for payload in _arrival_stream():
            index = len(outputs)
            outputs.append(None)
            await queue.put((index, payload, time.monotonic()))
        for _ in range(max_concurrency):
            await queue.put(None)

    tasks = [asyncio.create_task(worker()) for _ in range(max_concurrency)]
    tasks.append(asyncio.create_task(produce()))
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if run_stats is not None:
            run_stats["peak_concurrency"] = peak_concurrency
    return outputs


async def execute_benchmark_rounds(
    args: Namespace,
    *,
    requests: List[Dict[str, Any]] | None = None,
    progress_factory: Callable[[int, str], Any] | None = None,
    on_warmup_start: Callable[[int, str], None] | None = None,
    before_round: Callable[[int, int, float, int | None], Awaitable[Any]] | None = None,
    after_round: Callable[[BenchRoundResult, Any], Awaitable[None]] | None = None,
    retain_outputs: bool | None = None,
    on_request_event: Callable[[OutputMetric], Any] | None = None,
) -> List[BenchRoundResult]:
    """Execute warmup, optional cache flush, and measured rounds across load points.

    Shared by both CLI (`aib bench` / `aib run`) and Studio (`PlatformRunner`) so
    request ordering, warmup/flush semantics, and round statistics stay identical.

    When ``after_round`` is supplied and ``retain_outputs`` is omitted (the
    default for CLI, suite, and Studio paths), per-request ``OutputMetric``
    details are released right after ``after_round`` finishes (without mutating
    any list retained by the callback) while preserving round status and counts.
    Pass ``retain_outputs=True`` to explicitly collect full per-round outputs.
    """
    should_retain_outputs = (
        (after_round is None) if retain_outputs is None else bool(retain_outputs)
    )
    if args.debug:
        args.num_requests = 10
        if not getattr(args, "disable_warmup", False):
            args.num_warmup_requests = 3
        logger.info(f"Debug mode: only use {args.num_requests} benchmark requests")
        logger.info(f"Debug mode: only use {args.num_warmup_requests} warmup requests")

    loaded_requests = load_requests(args) if requests is None else list(requests)
    if args.num_requests:
        loaded_requests = loaded_requests[: args.num_requests]
        logger.info(f"Pruned to {len(loaded_requests)} requests")

    if not loaded_requests:
        logger.error("No benchmark requests available to execute.")
        return []

    request_url = request_url_for_payloads(args.base_url, loaded_requests)
    flush_cache_endpoint = api_url(args.base_url, "/flush_cache")

    cache_ratio = getattr(args, "cache_ratio", 0.0)
    prefix_len = compute_shared_prefix_len(
        getattr(args, "input_len", 0) or 0, cache_ratio
    )
    warmup_requests = prepare_warmup_requests(loaded_requests, args)
    warmup_mode = "shared_prefix" if prefix_len > 0 else "once"
    requested_warmup = (
        0
        if getattr(args, "disable_warmup", False)
        else max(0, int(getattr(args, "num_warmup_requests", 0) or 0))
    )
    flush_enabled = not getattr(args, "disable_flush_cache", False)
    session_kwargs: Dict[str, Any] = {}
    if extra_headers := getattr(args, "headers", None):
        session_kwargs["extra_headers"] = extra_headers

    # Ordinary warmup runs once ahead of measured rounds regardless of
    # --disable-flush-cache so generic OpenAI-compatible servers without
    # /flush_cache can still warm up independently.
    once_warmup_info = summarize_warmup_outputs(
        None, enabled=False, mode=warmup_mode, requested=0
    )
    if warmup_requests and prefix_len == 0:
        logger.info(f"Warming up {len(warmup_requests)} requests")
        if on_warmup_start is not None:
            on_warmup_start(len(warmup_requests), warmup_mode)
        async with _create_bench_client_session(
            args.max_concurrency[0],
            args.api_key,
            args.request_timeout,
            **session_kwargs,
        ) as session:
            warmup_outputs = await _run_warmup(
                session,
                request_url,
                warmup_requests,
                args,
                progress_factory=progress_factory,
            )
        once_warmup_info = summarize_warmup_outputs(
            warmup_outputs,
            enabled=True,
            mode="once",
            requested=requested_warmup,
        )

    qps_values = args.qps if getattr(args, "qps", None) else [args.request_rate]
    burstiness = getattr(args, "burstiness", 1.0)
    total_rounds = len(qps_values) * len(args.max_concurrency) * args.repeat
    round_results: List[BenchRoundResult] = []
    global_round_index = 0

    for request_rate in qps_values:
        for max_concurrency in args.max_concurrency:
            for rep_idx in range(args.repeat):
                global_round_index += 1
                semaphore = (
                    asyncio.Semaphore(max_concurrency)
                    if max_concurrency is not None
                    else None
                )
                run_stats: Dict[str, Any] = {}
                extra_kwargs: Dict[str, Any] = {}
                if burstiness != 1.0:
                    extra_kwargs["burstiness"] = burstiness
                if max_concurrency is None:
                    extra_kwargs["run_stats"] = run_stats
                if on_request_event is not None:
                    extra_kwargs["on_request_event"] = on_request_event

                if flush_enabled and args.repeat > 1 and global_round_index > 1:
                    logger.info(
                        "Waiting %.1fs before flushing cache for round %d/%d",
                        REPEAT_FLUSH_CACHE_BUFFER_SECONDS,
                        global_round_index,
                        total_rounds,
                    )
                    await asyncio.sleep(REPEAT_FLUSH_CACHE_BUFFER_SECONDS)

                async with _create_bench_client_session(
                    max_concurrency,
                    args.api_key,
                    args.request_timeout,
                    **session_kwargs,
                ) as session:
                    if flush_enabled:
                        raw_flush = await flush_cache(session, flush_cache_endpoint)
                        flush_info = normalize_flush_cache_result(
                            raw_flush, enabled=True
                        )
                    else:
                        flush_info = normalize_flush_cache_result(None, enabled=False)

                    # Shared-prefix warmup runs in each round after optional cache flush.
                    if prefix_len > 0 and warmup_requests:
                        logger.info(f"Warming up shared prefix of {prefix_len} tokens")
                        if on_warmup_start is not None:
                            on_warmup_start(len(warmup_requests), "shared_prefix")
                        prefix_outputs = await _run_warmup(
                            session,
                            request_url,
                            warmup_requests,
                            args,
                            progress_factory=progress_factory,
                        )
                        round_warmup_info = summarize_warmup_outputs(
                            prefix_outputs,
                            enabled=True,
                            mode="shared_prefix",
                            requested=requested_warmup,
                        )
                    elif prefix_len == 0 and warmup_requests:
                        round_warmup_info = dict(once_warmup_info)
                    else:
                        round_warmup_info = summarize_warmup_outputs(
                            None, enabled=False, mode=warmup_mode, requested=0
                        )

                    round_ctx = None
                    if before_round is not None:
                        round_ctx = await before_round(
                            global_round_index,
                            total_rounds,
                            request_rate,
                            max_concurrency,
                        )

                    t_start_unix = time.time()
                    if progress_factory is None:
                        from tqdm import tqdm

                        cm = tqdm(total=len(loaded_requests), desc="Formally Running")
                    else:
                        cm = progress_factory(len(loaded_requests), "Formally Running")

                    try:
                        with cm as pbar:
                            benchmark_start_time = time.perf_counter()
                            outputs: List[OutputMetric] = await run_requests(
                                session,
                                request_url,
                                loaded_requests,
                                args.model,
                                args.override_payload,
                                semaphore,
                                pbar,
                                request_rate,
                                benchmark_start_time,
                                max_concurrency=max_concurrency,
                                **extra_kwargs,
                            )
                            duration_s = time.perf_counter() - benchmark_start_time
                    finally:
                        t_end_unix = time.time()

                num_total = len(outputs)
                num_success = sum(1 for item in outputs if item.success)
                num_failed = num_total - num_success
                status = compute_execution_status(num_total, num_success, num_failed)
                round_result = BenchRoundResult(
                    round_index=rep_idx + 1,
                    global_round_index=global_round_index,
                    total_rounds=total_rounds,
                    request_rate=request_rate,
                    max_concurrency=max_concurrency,
                    peak_concurrency=run_stats.get("peak_concurrency"),
                    outputs=outputs,
                    duration_s=duration_s,
                    t_start_unix=t_start_unix,
                    t_end_unix=t_end_unix,
                    warmup_info=round_warmup_info,
                    flush_cache_info=flush_info,
                    status=status,
                    total_requests=num_total,
                    successful_requests=num_success,
                    failed_requests=num_failed,
                )
                stored_result = (
                    round_result
                    if should_retain_outputs
                    else replace(round_result, outputs=[])
                )
                round_results.append(stored_result)
                try:
                    if after_round is not None:
                        await after_round(round_result, round_ctx)
                finally:
                    if not should_retain_outputs:
                        outputs = []
                        round_result = None  # type: ignore[assignment]

    return round_results


async def run_benchmark(args: Namespace) -> int:
    goodput_thresholds = parse_goodput(getattr(args, "goodput", None))
    result_path = getattr(args, "result_path", None)

    async def _on_round_done(round_res: BenchRoundResult, _ctx: Any) -> None:
        handle_query_kwargs: Dict[str, Any] = {}
        if round_res.peak_concurrency is not None:
            handle_query_kwargs["peak_concurrency"] = round_res.peak_concurrency
        handle_outputs(
            outputs=round_res.outputs,
            duration_s=round_res.duration_s,
            max_concurrency=round_res.max_concurrency,
            request_rate=round_res.request_rate,
            dump_path=args.dump_path,
            dump_content=args.dump_content,
            dump_finish_reason_length=args.dump_finish_reason_length,
            metric_path=args.metric_path,
            label=args.label,
            goodput_thresholds=goodput_thresholds,
            warmup_info=round_res.warmup_info,
            flush_cache_info=round_res.flush_cache_info,
            **handle_query_kwargs,
        )
        if result_path:
            from ai_infra_bench.result import (
                append_result_record,
                build_performance_result_record,
            )

            record = build_performance_result_record(
                outputs=round_res.outputs,
                duration_s=round_res.duration_s,
                args=args,
                max_concurrency=round_res.max_concurrency,
                request_rate=round_res.request_rate,
                round_index=round_res.round_index,
                peak_concurrency=round_res.peak_concurrency,
                goodput_thresholds=goodput_thresholds,
                warmup_info=round_res.warmup_info,
                flush_cache_info=round_res.flush_cache_info,
            )
            append_result_record(result_path, record)

        if report_to := getattr(args, "report_to", None):
            from ai_infra_bench.monitor.telemetry import report_to_platform
            from ai_infra_bench.performance.struct import _OutputStats
            from ai_infra_bench.result import (
                compute_override_payload_digest,
                compute_payload_digest,
            )

            yaml_rec = _OutputStats(
                round_res.outputs,
                round_res.duration_s,
                round_res.max_concurrency,
                round_res.request_rate,
                label=args.label or "",
                ts=time.strftime("%Y-%m-%d %H:%M:%S"),
                goodput_thresholds=goodput_thresholds,
                peak_concurrency=round_res.peak_concurrency,
            ).build_yaml_record()
            yaml_rec["warmup"] = dict(round_res.warmup_info)
            yaml_rec["flush_cache"] = dict(round_res.flush_cache_info)
            ds_kind, payload_dig = compute_payload_digest(
                payload_path=getattr(args, "payload_path", None)
                or getattr(args, "payload_regex_path", None),
                prompt=getattr(args, "prompt", None),
                dataset=getattr(args, "dataset", None),
            )
            samp_ovr, ovr_dig = compute_override_payload_digest(
                getattr(args, "override_payload", None)
            )
            cfg_snap = {
                **sanitized_bench_config(args),
                "dataset": ds_kind,
                "input_len": (
                    getattr(args, "input_len", None)
                    if ds_kind in {"random", "sharegpt"}
                    else None
                ),
                "output_len": getattr(args, "output_len", None),
                "random_range_ratio": (
                    getattr(args, "random_range_ratio", 1.0)
                    if ds_kind == "random"
                    else None
                ),
                "cache_ratio": (
                    getattr(args, "cache_ratio", 0.0) if ds_kind == "random" else None
                ),
                "num_requests": len(round_res.outputs),
                "burstiness": (
                    getattr(args, "burstiness", 1.0)
                    if round_res.request_rate != float("inf")
                    else None
                ),
                "payload_digest": payload_dig,
                "sampling": samp_ovr,
                "override_payload_digest": ovr_dig,
                "warmup": dict(round_res.warmup_info),
                "flush_cache": dict(round_res.flush_cache_info),
                "goodput_slo_ms": (
                    dict(goodput_thresholds) if goodput_thresholds else None
                ),
            }
            in_len_cfg = cfg_snap["input_len"]
            out_len_cfg = cfg_snap["output_len"]
            workload_desc = (
                f"{ds_kind}({in_len_cfg}/{out_len_cfg})"
                if in_len_cfg is not None
                else f"{ds_kind}(max_out={out_len_cfg})"
            )
            report_to_platform(
                report_to,
                {
                    "kind": "bench",
                    "subcommand": "bench",
                    "base_url": args.base_url,
                    "model": args.model,
                    "service_version": getattr(args, "service_version", None),
                    "workload": workload_desc,
                    "round": round_res.round_index,
                    "status": round_res.status,
                    "t_start": round_res.t_start_unix,
                    "t_end": round_res.t_end_unix,
                    "config_snapshot": cfg_snap,
                    "record": yaml_rec,
                },
            )

    record_requests_path = getattr(args, "record_requests", None)
    collector = None
    event_cb = None
    if record_requests_path:
        from ai_infra_bench.performance.request_events import RequestEventCollector

        collector = RequestEventCollector(
            record_requests_path,
            run_id=f"bench_{uuid.uuid4().hex[:8]}",
            capture_chunks=bool(getattr(args, "capture_chunks", False)),
        )
        round_ctx_state: Dict[str, Any] = {"load_point": None, "round_num": 1}

        async def _before_round_collector(
            global_round_index: int,
            _total_rounds: int,
            request_rate: float,
            max_concurrency: int | None,
        ) -> None:
            qps_label = "inf" if request_rate == float("inf") else f"{request_rate:g}"
            c_label = "unlimited" if max_concurrency is None else str(max_concurrency)
            round_ctx_state["load_point"] = f"qps={qps_label},c={c_label}"
            round_ctx_state["round_num"] = global_round_index

        event_cb = lambda output: collector.record(  # noqa: E731
            output,
            load_point=round_ctx_state["load_point"],
            round_num=round_ctx_state["round_num"],
            role="background",
        )
    else:
        _before_round_collector = None

    try:
        round_results = await execute_benchmark_rounds(
            args,
            before_round=_before_round_collector,
            after_round=_on_round_done,
            on_request_event=event_cb,
        )
    finally:
        if collector is not None:
            collector.close()
    if not round_results:
        return 2
    if any(r.status == "error" for r in round_results):
        return 2
    return 0


def main(args=None) -> int:
    args = parse_args(args)
    try:
        validate_args(args)
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    logger.info(
        "Benchmark configuration: %s",
        json.dumps(sanitized_bench_config(args), ensure_ascii=False),
    )
    set_seed(args.seed)
    try:
        return asyncio.run(run_benchmark(args))
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        logger.debug("Benchmark execution failed", exc_info=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
