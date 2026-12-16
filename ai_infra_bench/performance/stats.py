"""Pure benchmark statistics computation detached from network and terminal I/O (T07)."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

from ai_infra_bench.utils.req import compute_execution_status
from ai_infra_bench.utils.table import summarize_series


def aggregate_histogram(histograms: Sequence[Sequence[int]]) -> List[int]:
    """Sum variable-length integer histograms bin by bin."""
    max_len = max((len(h) for h in histograms), default=0)
    return [sum(h[i] for h in histograms if i < len(h)) for i in range(max_len)]


def compute_cached_token_totals(
    outputs: Sequence[Any],
) -> Tuple[int, int, int, int, List[str]]:
    """Aggregate cached token counts across device/host/storage tiers."""
    total_cached = sum(output.cached_tokens for output in outputs)
    total_device = sum(output.cached_tokens_device for output in outputs)
    total_host = sum(output.cached_tokens_host for output in outputs)
    total_storage = sum(output.cached_tokens_storage for output in outputs)
    storage_backends = list(
        dict.fromkeys(
            output.cached_tokens_storage_backend
            for output in outputs
            if output.cached_tokens_storage_backend
        )
    )
    return (
        total_cached,
        total_device,
        total_host,
        total_storage,
        storage_backends,
    )


def output_meets_goodput(output: Any, thresholds: Mapping[str, float] | None) -> bool:
    """Return whether a single completed request satisfies all configured SLOs."""
    if not thresholds:
        return True
    for metric, limit in thresholds.items():
        if metric == "ttft":
            if output.ttft_ms <= 0 or output.ttft_ms > limit:
                return False
        elif metric == "tpot":
            tpot = output.calculate_tpot_ms()
            if output.completion_tokens > 1 and (tpot is None or tpot > limit):
                return False
            if tpot is not None and tpot > limit:
                return False
        elif metric == "itl":
            if any(val > limit for val in output.itl_ms):
                return False
        elif metric == "e2el":
            if output.latency_ms > limit:
                return False
    return True


def compute_stat_summary(
    values: Sequence[float | int], scale: float = 1.0
) -> Dict[str, float]:
    """Compute rounded mean/P50/P95/P99 for a numeric series with a single sort."""
    avg, (p50, p95, p99) = summarize_series(values, (50, 95, 99))
    if avg is None or p50 is None or p95 is None or p99 is None:
        return {}
    return {
        "mean": round(avg * scale, 2),
        "p50": round(p50 * scale, 2),
        "p95": round(p95 * scale, 2),
        "p99": round(p99 * scale, 2),
    }


def compute_round_statistics(
    all_outputs: Sequence[Any],
    duration_s: float,
    *,
    goodput_thresholds: Mapping[str, float] | None = None,
) -> Dict[str, Any]:
    """Compute pure numeric performance statistics for one benchmark round."""
    duration = max(float(duration_s), 1e-9)
    succeeded = [o for o in all_outputs if o.success]
    num_total = len(all_outputs)
    num_success = len(succeeded)
    num_failed = num_total - num_success
    num_truncated = sum(1 for o in succeeded if o.finish_reason == "length")
    status = compute_execution_status(num_total, num_success, num_failed)

    if not succeeded:
        return {
            "status": status,
            "total_requests": num_total,
            "successful_requests": 0,
            "failed_requests": num_failed,
            "truncated_requests": 0,
            "duration_s": round(duration, 4),
            "metrics": {},
            "finish_reasons": {},
        }

    total_prompt = sum(o.prompt_tokens for o in succeeded)
    total_completion = sum(o.completion_tokens for o in succeeded)
    total_reasoning = sum(o.reasoning_tokens for o in succeeded)
    (
        total_cached,
        total_cached_dev,
        total_cached_host,
        total_cached_storage,
        storage_backends,
    ) = compute_cached_token_totals(succeeded)
    cacheable_prompt = total_prompt - num_success
    global_cache_ratio = (
        total_cached / cacheable_prompt if cacheable_prompt > 0 else 0.0
    )

    good_count: int | None = None
    if goodput_thresholds:
        good_count = sum(
            1 for o in succeeded if output_meets_goodput(o, goodput_thresholds)
        )

    tpot_vals = [val for o in succeeded if (val := o.calculate_tpot_ms()) is not None]
    series_map = {
        "ttft_ms": [o.ttft_ms for o in succeeded if o.ttft_ms],
        "tpot_ms": tpot_vals,
        "itl_ms": [itl for o in succeeded for itl in o.itl_ms],
        "latency_ms": [o.latency_ms for o in succeeded],
        "prompt_tokens": [o.prompt_tokens for o in succeeded],
        "reasoning_tokens": [o.reasoning_tokens for o in succeeded],
        "cached_tokens": [o.cached_tokens for o in succeeded],
        "completion_tokens": [o.completion_tokens for o in succeeded],
    }
    metrics: Dict[str, Dict[str, float]] = {}
    for key, values in series_map.items():
        if key in {"reasoning_tokens", "cached_tokens"} and not any(values):
            continue
        stat = compute_stat_summary(values)
        if stat:
            metrics[key] = stat

    cached_ratios = [o.cached_tokens / max(o.prompt_tokens - 1, 1) for o in succeeded]
    if any(cached_ratios):
        ratio_stat = compute_stat_summary(cached_ratios, scale=100.0)
        if ratio_stat:
            metrics["cached_token_ratio_pct"] = ratio_stat

    finish_counts: Dict[str, int] = {}
    for o in succeeded:
        reason = str(o.finish_reason) if o.finish_reason else "none"
        finish_counts[reason] = finish_counts.get(reason, 0) + 1

    return {
        "status": status,
        "total_requests": num_total,
        "successful_requests": num_success,
        "failed_requests": num_failed,
        "truncated_requests": num_truncated,
        "duration_s": round(duration, 4),
        "request_throughput_rps": round(num_success / duration, 4),
        "request_goodput_rps": (
            round(good_count / duration, 4) if good_count is not None else None
        ),
        "request_goodput_pct": (
            round(100.0 * good_count / max(num_total, 1), 2)
            if good_count is not None
            else None
        ),
        "input_throughput_tps": round(total_prompt / duration, 2),
        "output_throughput_tps": round(total_completion / duration, 2),
        "total_token_throughput_tps": round(
            (total_prompt + total_completion) / duration, 2
        ),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "total_reasoning_tokens": total_reasoning,
        "total_cached_tokens": total_cached,
        "cached_tokens_device": total_cached_dev,
        "cached_tokens_host": total_cached_host,
        "cached_tokens_storage": total_cached_storage,
        "cached_tokens_storage_backend": (
            ", ".join(storage_backends) if storage_backends else None
        ),
        "global_cache_ratio_pct": round(100.0 * global_cache_ratio, 2),
        "metrics": metrics,
        "finish_reasons": {
            reason: {
                "requests": count,
                "pct": round(100.0 * count / num_success, 2),
            }
            for reason, count in finish_counts.items()
            if count > 0
        },
    }
