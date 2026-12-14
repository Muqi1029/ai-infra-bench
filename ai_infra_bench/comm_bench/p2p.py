"""Native libcuda P2P (unidir/bidir/matrix) and H2D/D2H bandwidth benchmarks."""

from __future__ import annotations

from contextlib import ExitStack
from typing import Any

from ai_infra_bench.comm_bench.cuda_driver import CommBenchError, CudaDriver
from ai_infra_bench.comm_bench.topology import format_size
from ai_infra_bench.utils.table import mean_value, percentile_value

VRAM_HEADROOM_BYTES = 128 * 1024 * 1024  # Leave 128 MiB safety margin.


def summarize_latency_bw(
    times_ms: list[float],
    size_bytes: int,
    bw_multiplier: float = 1.0,
) -> dict[str, Any]:
    """Compute Min/P50/P95/Avg latency (ms) and decimal GB/s bandwidth stats."""
    if not times_ms:
        raise ValueError("times_ms must not be empty")
    min_ms = min(times_ms)
    p50_ms = percentile_value(times_ms, 50)
    p95_ms = percentile_value(times_ms, 95)
    avg_ms = mean_value(times_ms)
    assert p50_ms is not None and p95_ms is not None and avg_ms is not None

    effective_gb = (size_bytes * bw_multiplier) / 1e9
    bw_p50 = effective_gb / (p50_ms / 1000.0) if p50_ms > 0 else 0.0
    bw_peak = effective_gb / (min_ms / 1000.0) if min_ms > 0 else 0.0
    return {
        "min_ms": min_ms,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "avg_ms": avg_ms,
        "bw_p50_gb_s": bw_p50,
        "bw_peak_gb_s": bw_peak,
    }


def _check_vram(driver: CudaDriver, gpu_idx: int, needed_bytes: int) -> None:
    free_b, total_b = driver.mem_info()
    if free_b < needed_bytes + VRAM_HEADROOM_BYTES:
        raise CommBenchError(
            f"GPU {gpu_idx} has only {free_b / (1024**2):.0f} MiB free VRAM "
            f"(total {total_b / (1024**2):.0f} MiB), need "
            f"{(needed_bytes + VRAM_HEADROOM_BYTES) / (1024**2):.0f} MiB "
            "including safety headroom. Use smaller --sizes or free GPU memory."
        )


def _configure_peer_access(
    driver: CudaDriver,
    src: int,
    dst: int,
    ctx_src,
    ctx_dst,
    enable_p2p: bool,
) -> tuple[bool, bool]:
    """Configure P2P access between src and dst.

    Returns (can_access_peer, p2p_active).
    """
    can_ab = driver.can_access_peer(src, dst)
    can_ba = driver.can_access_peer(dst, src)
    can_peer = can_ab and can_ba

    if enable_p2p and can_peer:
        driver.set_ctx(ctx_src)
        ok_ab = driver.enable_peer_access(ctx_dst)
        driver.set_ctx(ctx_dst)
        ok_ba = driver.enable_peer_access(ctx_src)
        if ok_ab and ok_ba:
            return True, True

    # Explicitly disable peer access so we measure host-staged transfer when requested.
    driver.set_ctx(ctx_src)
    driver.disable_peer_access(ctx_dst)
    driver.set_ctx(ctx_dst)
    driver.disable_peer_access(ctx_src)
    return can_peer, False


def _bench_pair(
    driver: CudaDriver,
    src: int,
    dst: int,
    ctx_src,
    ctx_dst,
    size_bytes: int,
    iters: int,
    warmup: int,
    bidir: bool,
) -> list[float]:
    """Time the whole transfer on the source GPU, including both streams for bidir."""
    needed = size_bytes * (2 if bidir else 1)
    src_a = dst_a = src_b = dst_b = None
    stream_a = stream_b = start = end = done_b = None
    try:
        driver.set_ctx(ctx_src)
        _check_vram(driver, src, needed)
        src_a = driver.alloc_device(size_bytes, fill_byte=0x3C)
        if bidir:
            dst_a = driver.alloc_device(size_bytes, fill_byte=0x00)
        stream_a = driver.create_stream()
        start = driver.create_event()
        end = driver.create_event()

        driver.set_ctx(ctx_dst)
        _check_vram(driver, dst, needed)
        dst_b = driver.alloc_device(size_bytes, fill_byte=0x00)
        if bidir:
            src_b = driver.alloc_device(size_bytes, fill_byte=0x5A)
            stream_b = driver.create_stream()
            done_b = driver.create_event()
        driver.ctx_synchronize()

        driver.set_ctx(ctx_src)
        times_ms: list[float] = []
        for i in range(warmup + iters):
            driver.record_event(start, stream_a)
            driver.memcpy_peer_async(
                dst_b, ctx_dst, src_a, ctx_src, size_bytes, stream_a
            )
            if bidir:
                # Both copies must fall inside [start, end], even with launch skew.
                driver.set_ctx(ctx_dst)
                driver.stream_wait_event(stream_b, start)
                driver.memcpy_peer_async(
                    dst_a, ctx_src, src_b, ctx_dst, size_bytes, stream_b
                )
                driver.record_event(done_b, stream_b)
                driver.set_ctx(ctx_src)
                driver.stream_wait_event(stream_a, done_b)
            driver.record_event(end, stream_a)
            driver.synchronize_event(end)
            if i >= warmup:
                times_ms.append(driver.elapsed_ms(start, end))
        return times_ms
    finally:
        driver.set_ctx(ctx_src)
        driver.destroy_event(start)
        driver.destroy_event(end)
        driver.destroy_stream(stream_a)
        driver.free_device(src_a)
        driver.free_device(dst_a)
        driver.set_ctx(ctx_dst)
        driver.destroy_event(done_b)
        driver.destroy_stream(stream_b)
        driver.free_device(src_b)
        driver.free_device(dst_b)


def run_h2d_d2h_benchmark(
    driver: CudaDriver,
    gpus: list[int],
    size_bytes: int,
    iters: int = 20,
    warmup: int = 5,
) -> list[dict[str, Any]]:
    """Measure pinned-host <-> device PCIe DMA bandwidth (H2D and D2H)."""
    results: list[dict[str, Any]] = []
    for gpu in gpus:
        ctx = driver.retain_primary_ctx(gpu)
        dev_buf = host_buf = stream = ev0 = ev1 = None
        try:
            driver.set_ctx(ctx)
            _check_vram(driver, gpu, size_bytes)
            dev_buf = driver.alloc_device(size_bytes, fill_byte=0x3C)
            host_buf = driver.alloc_pinned_host(size_bytes)
            stream = driver.create_stream()
            ev0 = driver.create_event()
            ev1 = driver.create_event()

            for direction, copy_fn in (
                (
                    "H2D",
                    lambda: driver.memcpy_htod_async(
                        dev_buf, host_buf, size_bytes, stream
                    ),
                ),
                (
                    "D2H",
                    lambda: driver.memcpy_dtoh_async(
                        host_buf, dev_buf, size_bytes, stream
                    ),
                ),
            ):
                for _ in range(warmup):
                    copy_fn()
                driver.stream_synchronize(stream)

                times_ms: list[float] = []
                for _ in range(iters):
                    driver.record_event(ev0, stream)
                    copy_fn()
                    driver.record_event(ev1, stream)
                    driver.synchronize_event(ev1)
                    times_ms.append(driver.elapsed_ms(ev0, ev1))

                stats = summarize_latency_bw(times_ms, size_bytes, bw_multiplier=1.0)
                results.append(
                    {
                        "gpu": gpu,
                        "direction": direction,
                        "size_bytes": size_bytes,
                        "size_label": format_size(size_bytes),
                        **stats,
                    }
                )
        finally:
            driver.set_ctx(ctx)
            driver.destroy_event(ev0)
            driver.destroy_event(ev1)
            driver.destroy_stream(stream)
            driver.free_device(dev_buf)
            driver.free_pinned_host(host_buf)
            driver.release_primary_ctx(gpu)
    return results


def run_p2p_benchmark(
    pairs: list[tuple[int, int]],
    sizes: list[int],
    mode: str = "both",
    p2p_mode: str = "enable",
    iters: int = 30,
    warmup: int = 5,
    links: dict[str, dict[str, str]] | None = None,
    include_h2d: bool = False,
    h2d_gpus: list[int] | None = None,
    driver: CudaDriver | None = None,
) -> dict[str, Any]:
    """Run P2P unidirectional/bidirectional and optional H2D/D2H benchmarks."""
    if mode not in {"unidir", "bidir", "both"}:
        raise ValueError(f"Unsupported P2P mode: {mode!r}")
    if p2p_mode not in {"enable", "disable", "compare"}:
        raise ValueError(f"Unsupported p2p_mode: {p2p_mode!r}")

    drv = driver if driver is not None else CudaDriver()
    count = drv.device_count()
    for src, dst in pairs:
        if not (0 <= src < count and 0 <= dst < count):
            raise CommBenchError(
                f"Invalid GPU pair ({src}, {dst}); visible CUDA indices are 0..{count - 1}."
            )
        if src == dst:
            raise CommBenchError(
                f"P2P pair requires two distinct GPUs, got ({src}, {dst})."
            )

    modes = ["unidir", "bidir"] if mode == "both" else [mode]
    p2p_flags = [True, False] if p2p_mode == "compare" else [p2p_mode == "enable"]

    involved_gpus = sorted({g for pair in pairs for g in pair})
    records: list[dict[str, Any]] = []
    with ExitStack() as stack:
        contexts = {}
        for gpu in involved_gpus:
            contexts[gpu] = drv.retain_primary_ctx(gpu)
            stack.callback(drv.release_primary_ctx, gpu)

        for enable_p2p in p2p_flags:
            for src, dst in pairs:
                ctx_src, ctx_dst = contexts[src], contexts[dst]
                can_peer, p2p_active = _configure_peer_access(
                    drv, src, dst, ctx_src, ctx_dst, enable_p2p=enable_p2p
                )
                link_type = (
                    links.get(str(src), {}).get(str(dst), "N/A") if links else "N/A"
                )
                for size_bytes in sizes:
                    for cur_mode in modes:
                        bidir = cur_mode == "bidir"
                        times_ms = _bench_pair(
                            drv,
                            src,
                            dst,
                            ctx_src,
                            ctx_dst,
                            size_bytes,
                            iters,
                            warmup,
                            bidir,
                        )
                        stats = summarize_latency_bw(
                            times_ms, size_bytes, 2.0 if bidir else 1.0
                        )
                        records.append(
                            {
                                "src": src,
                                "dst": dst,
                                "link": link_type,
                                "mode": cur_mode,
                                "p2p_requested": enable_p2p,
                                "p2p_supported": can_peer,
                                "p2p_active": p2p_active,
                                "size_bytes": size_bytes,
                                "size_label": format_size(size_bytes),
                                **stats,
                            }
                        )

    h2d_records: list[dict[str, Any]] = []
    if include_h2d:
        target_gpus = h2d_gpus if h2d_gpus is not None else involved_gpus
        for size_bytes in sizes:
            h2d_records.extend(
                run_h2d_d2h_benchmark(drv, target_gpus, size_bytes, iters, warmup)
            )

    return {
        "mode": mode,
        "p2p_mode": p2p_mode,
        "iters": iters,
        "warmup": warmup,
        "sizes": sizes,
        "records": records,
        "h2d_d2h": h2d_records,
    }
