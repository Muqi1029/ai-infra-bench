"""Multi-process NCCL collective benchmark (native libnccl ctypes + optional torch)."""

from __future__ import annotations

import argparse
import base64
import ctypes as ct
import ctypes.util
import importlib.util
import json
import os
import selectors
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from ai_infra_bench.comm_bench.cuda_driver import CommBenchError, CudaDriver
from ai_infra_bench.comm_bench.p2p import VRAM_HEADROOM_BYTES, summarize_latency_bw
from ai_infra_bench.comm_bench.topology import format_size

SUPPORTED_OPS = (
    "all_reduce",
    "all_gather",
    "reduce_scatter",
    "all_to_all",
    "broadcast",
    "reduce",
    "send_recv",
)

# ncclDataType_t values from nccl.h -> (enum_id, elem_bytes, torch_dtype_name)
DTYPE_SPECS: dict[str, tuple[int, int, str]] = {
    "fp16": (6, 2, "float16"),
    "bf16": (9, 2, "bfloat16"),
    "fp32": (7, 4, "float32"),
    "int8": (0, 1, "int8"),
}

NCCL_SUM = 0
NCCL_INT32 = 2
NCCL_UNIQUE_ID_BYTES = 128


class NcclUniqueId(ct.Structure):
    _fields_ = [("internal", ct.c_char * NCCL_UNIQUE_ID_BYTES)]


def busbw_factor(op: str, world_size: int) -> float:
    """Official nccl-tests BusBW multiplier (BusBW = AlgBW * factor)."""
    if world_size <= 1:
        return 1.0
    if op == "all_reduce":
        return 2.0 * (world_size - 1) / world_size
    if op in {"all_gather", "reduce_scatter", "all_to_all"}:
        return (world_size - 1) / world_size
    if op in {"broadcast", "reduce", "send_recv"}:
        return 1.0
    raise ValueError(f"Unsupported NCCL op: {op!r}")


def decode_nccl_version(version_code: int) -> str:
    if version_code >= 10000:
        major = version_code // 10000
        minor = (version_code % 10000) // 100
        patch = version_code % 100
    else:
        major = version_code // 1000
        minor = (version_code % 1000) // 100
        patch = version_code % 100
    return f"{major}.{minor}.{patch}"


def _candidate_nccl_paths():
    seen: set[str] = set()

    def _emit(path: str | None):
        if path and path not in seen:
            seen.add(path)
            return path
        return None

    for initial in (os.environ.get("AIB_NCCL_LIB"), "libnccl.so.2", "libnccl.so"):
        val = _emit(initial)
        if val:
            yield val

    found = _emit(ctypes.util.find_library("nccl"))
    if found:
        yield found

    # Fallback: locate libnccl inside Python wheels without importing torch or nvidia.nccl.
    for pkg_name in ("nvidia.nccl", "torch"):
        try:
            spec = importlib.util.find_spec(pkg_name)
        except (ImportError, ValueError, ModuleNotFoundError):
            spec = None
        if spec and spec.submodule_search_locations:
            for loc in spec.submodule_search_locations:
                lib_dir = Path(loc) / "lib"
                for lib_name in ("libnccl.so.2", "libnccl.so"):
                    p = lib_dir / lib_name
                    if p.is_file():
                        val = _emit(str(p))
                        if val:
                            yield val


def discover_nccl_library() -> dict[str, Any]:
    """Find a loadable libnccl shared library without importing PyTorch."""
    for candidate in _candidate_nccl_paths():
        try:
            lib = ct.CDLL(candidate)
        except OSError:
            continue
        ver_code: int | None = None
        ver_str: str | None = None
        if hasattr(lib, "ncclGetVersion"):
            lib.ncclGetVersion.argtypes = [ct.POINTER(ct.c_int)]
            lib.ncclGetVersion.restype = ct.c_int
            code = ct.c_int()
            if lib.ncclGetVersion(ct.byref(code)) == 0:
                ver_code = code.value
                ver_str = decode_nccl_version(code.value)
        return {
            "available": True,
            "path": candidate,
            "version": ver_str,
            "version_code": ver_code,
        }
    return {
        "available": False,
        "path": None,
        "version": None,
        "version_code": None,
    }


def resolve_nccl_backend(requested: str) -> tuple[str, str | None]:
    """Resolve 'auto'|'nccl'|'torch' into (backend_name, libnccl_path_or_None)."""
    if requested not in {"auto", "nccl", "torch"}:
        raise ValueError(f"Unsupported backend: {requested!r}")

    if requested in {"auto", "nccl"}:
        info = discover_nccl_library()
        if info["available"]:
            return "nccl", info["path"]
        if requested == "nccl":
            raise CommBenchError(
                "Native libnccl.so.2 was not found. Install libnccl2, set "
                "AIB_NCCL_LIB=/path/to/libnccl.so.2, or pass --backend torch."
            )

    if importlib.util.find_spec("torch") is not None:
        return "torch", None

    raise CommBenchError(
        "Neither native libnccl.so.2 nor PyTorch is available in this environment. "
        "Install libnccl2 (or nvidia-nccl-cu12) for zero-PyTorch NCCL benchmarks, "
        "or install PyTorch."
    )


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _align_counts(
    size_bytes: int, elem_bytes: int, world_size: int
) -> tuple[int, int, int]:
    """Return (total_elems, chunk_elems, actual_bytes) cleanly divisible by world_size."""
    total_elems = max(world_size, size_bytes // elem_bytes)
    chunk_elems = max(1, total_elems // world_size)
    total_elems = chunk_elems * world_size
    return total_elems, chunk_elems, total_elems * elem_bytes


def _send_json_line(sock: socket.socket, payload: dict[str, Any]) -> None:
    sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))


class _CoordClient:
    """Line-delimited JSON TCP client used by rank workers."""

    def __init__(self, port: int, rank: int):
        self.rank = rank
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=30.0)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(None)
        self._rfile = self.sock.makefile("r", encoding="utf-8")

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        _send_json_line(self.sock, payload)
        line = self._rfile.readline()
        if not line:
            raise CommBenchError("Coordinator closed connection unexpectedly")
        return json.loads(line)

    def send_only(self, payload: dict[str, Any]) -> None:
        _send_json_line(self.sock, payload)

    def close(self) -> None:
        try:
            self._rfile.close()
        finally:
            self.sock.close()


class _NativeNcclLib:
    """Minimal ctypes binding to libnccl.so.2."""

    def __init__(self, lib_path: str):
        self.lib = ct.CDLL(lib_path)
        sigs = {
            "ncclGetUniqueId": [ct.POINTER(NcclUniqueId)],
            "ncclCommInitRank": [
                ct.POINTER(ct.c_void_p),
                ct.c_int,
                NcclUniqueId,
                ct.c_int,
            ],
            "ncclCommDestroy": [ct.c_void_p],
            "ncclAllReduce": [
                ct.c_void_p,
                ct.c_void_p,
                ct.c_size_t,
                ct.c_int,
                ct.c_int,
                ct.c_void_p,
                ct.c_void_p,
            ],
            "ncclAllGather": [
                ct.c_void_p,
                ct.c_void_p,
                ct.c_size_t,
                ct.c_int,
                ct.c_void_p,
                ct.c_void_p,
            ],
            "ncclReduceScatter": [
                ct.c_void_p,
                ct.c_void_p,
                ct.c_size_t,
                ct.c_int,
                ct.c_int,
                ct.c_void_p,
                ct.c_void_p,
            ],
            "ncclBroadcast": [
                ct.c_void_p,
                ct.c_void_p,
                ct.c_size_t,
                ct.c_int,
                ct.c_int,
                ct.c_void_p,
                ct.c_void_p,
            ],
            "ncclReduce": [
                ct.c_void_p,
                ct.c_void_p,
                ct.c_size_t,
                ct.c_int,
                ct.c_int,
                ct.c_int,
                ct.c_void_p,
                ct.c_void_p,
            ],
            "ncclSend": [
                ct.c_void_p,
                ct.c_size_t,
                ct.c_int,
                ct.c_int,
                ct.c_void_p,
                ct.c_void_p,
            ],
            "ncclRecv": [
                ct.c_void_p,
                ct.c_size_t,
                ct.c_int,
                ct.c_int,
                ct.c_void_p,
                ct.c_void_p,
            ],
            "ncclGroupStart": [],
            "ncclGroupEnd": [],
        }
        for name, argtypes in sigs.items():
            fn = getattr(self.lib, name)
            fn.argtypes = argtypes
            fn.restype = ct.c_int

        self.lib.ncclGetErrorString.argtypes = [ct.c_int]
        self.lib.ncclGetErrorString.restype = ct.c_char_p

    def check(self, rc: int, op: str) -> None:
        if rc == 0:
            return
        msg = self.lib.ncclGetErrorString(rc)
        detail = msg.decode(errors="replace") if msg else f"ncclResult {rc}"
        raise CommBenchError(f"{op}: {detail} (NCCL error {rc})")


def _run_native_worker(
    rank: int,
    world_size: int,
    lib_path: str,
    ops: list[str],
    sizes: list[int],
    dtype_name: str,
    iters: int,
    warmup: int,
    coord: _CoordClient,
) -> list[dict[str, Any]]:
    dtype_id, elem_bytes, _ = DTYPE_SPECS[dtype_name]
    drv = CudaDriver()
    nccl = _NativeNcclLib(lib_path)

    ctx = drv.retain_primary_ctx(rank)
    drv.set_ctx(ctx)
    stream = drv.create_stream()
    ev0 = drv.create_event()
    ev1 = drv.create_event()
    comm = ct.c_void_p()
    barrier_buf = sendbuf = recvbuf = None

    try:
        if rank == 0:
            uid = NcclUniqueId()
            nccl.check(nccl.lib.ncclGetUniqueId(ct.byref(uid)), "ncclGetUniqueId")
            uid_b64 = base64.b64encode(
                ct.string_at(ct.byref(uid), NCCL_UNIQUE_ID_BYTES)
            ).decode()
            resp = coord.request({"type": "uid", "rank": rank, "uid": uid_b64})
        else:
            resp = coord.request({"type": "wait_uid", "rank": rank})

        uid_raw = base64.b64decode(resp["uid"])
        uid_struct = NcclUniqueId()
        ct.memmove(ct.byref(uid_struct), uid_raw, NCCL_UNIQUE_ID_BYTES)
        nccl.check(
            nccl.lib.ncclCommInitRank(ct.byref(comm), world_size, uid_struct, rank),
            "ncclCommInitRank",
        )

        max_bytes = max(_align_counts(s, elem_bytes, world_size)[2] for s in sizes)
        free_b, total_b = drv.mem_info()
        needed = max_bytes * 2 + VRAM_HEADROOM_BYTES
        if free_b < needed:
            raise CommBenchError(
                f"Rank {rank} GPU has {free_b / (1024**2):.0f} MiB free VRAM "
                f"(total {total_b / (1024**2):.0f} MiB), need {needed / (1024**2):.0f} MiB."
            )

        barrier_buf = drv.alloc_device(4, fill_byte=0x00)
        sendbuf = drv.alloc_device(max_bytes, fill_byte=0x3C)
        recvbuf = drv.alloc_device(max_bytes, fill_byte=0x00)
        drv.stream_synchronize(stream)

        def gpu_barrier() -> None:
            nccl.check(
                nccl.lib.ncclAllReduce(
                    ct.c_void_p(barrier_buf.value),
                    ct.c_void_p(barrier_buf.value),
                    1,
                    NCCL_INT32,
                    NCCL_SUM,
                    comm,
                    stream,
                ),
                "ncclAllReduce(barrier)",
            )

        records: list[dict[str, Any]] = []
        for op in ops:
            for req_size in sizes:
                total_elems, chunk_elems, actual_bytes = _align_counts(
                    req_size, elem_bytes, world_size
                )
                chunk_bytes = chunk_elems * elem_bytes

                def enqueue() -> None:
                    s_ptr = ct.c_void_p(sendbuf.value)
                    r_ptr = ct.c_void_p(recvbuf.value)
                    if op == "all_reduce":
                        nccl.check(
                            nccl.lib.ncclAllReduce(
                                s_ptr,
                                r_ptr,
                                total_elems,
                                dtype_id,
                                NCCL_SUM,
                                comm,
                                stream,
                            ),
                            "ncclAllReduce",
                        )
                    elif op == "all_gather":
                        nccl.check(
                            nccl.lib.ncclAllGather(
                                s_ptr, r_ptr, chunk_elems, dtype_id, comm, stream
                            ),
                            "ncclAllGather",
                        )
                    elif op == "reduce_scatter":
                        nccl.check(
                            nccl.lib.ncclReduceScatter(
                                s_ptr,
                                r_ptr,
                                chunk_elems,
                                dtype_id,
                                NCCL_SUM,
                                comm,
                                stream,
                            ),
                            "ncclReduceScatter",
                        )
                    elif op == "all_to_all":
                        nccl.check(nccl.lib.ncclGroupStart(), "ncclGroupStart")
                        for peer in range(world_size):
                            off = peer * chunk_bytes
                            nccl.check(
                                nccl.lib.ncclSend(
                                    ct.c_void_p(sendbuf.value + off),
                                    chunk_elems,
                                    dtype_id,
                                    peer,
                                    comm,
                                    stream,
                                ),
                                "ncclSend",
                            )
                            nccl.check(
                                nccl.lib.ncclRecv(
                                    ct.c_void_p(recvbuf.value + off),
                                    chunk_elems,
                                    dtype_id,
                                    peer,
                                    comm,
                                    stream,
                                ),
                                "ncclRecv",
                            )
                        nccl.check(nccl.lib.ncclGroupEnd(), "ncclGroupEnd")
                    elif op == "broadcast":
                        nccl.check(
                            nccl.lib.ncclBroadcast(
                                s_ptr, r_ptr, total_elems, dtype_id, 0, comm, stream
                            ),
                            "ncclBroadcast",
                        )
                    elif op == "reduce":
                        nccl.check(
                            nccl.lib.ncclReduce(
                                s_ptr,
                                r_ptr,
                                total_elems,
                                dtype_id,
                                NCCL_SUM,
                                0,
                                comm,
                                stream,
                            ),
                            "ncclReduce",
                        )
                    elif op == "send_recv":
                        peer_send = (rank + 1) % world_size
                        peer_recv = (rank - 1 + world_size) % world_size
                        nccl.check(nccl.lib.ncclGroupStart(), "ncclGroupStart")
                        nccl.check(
                            nccl.lib.ncclSend(
                                s_ptr, total_elems, dtype_id, peer_send, comm, stream
                            ),
                            "ncclSend",
                        )
                        nccl.check(
                            nccl.lib.ncclRecv(
                                r_ptr, total_elems, dtype_id, peer_recv, comm, stream
                            ),
                            "ncclRecv",
                        )
                        nccl.check(nccl.lib.ncclGroupEnd(), "ncclGroupEnd")
                    else:
                        raise CommBenchError(f"Unsupported op: {op}")

                coord.request(
                    {"type": "barrier", "rank": rank, "tag": f"pre:{op}:{req_size}"}
                )
                for _ in range(warmup):
                    enqueue()
                drv.stream_synchronize(stream)
                coord.request(
                    {"type": "barrier", "rank": rank, "tag": f"run:{op}:{req_size}"}
                )

                times_ms: list[float] = []
                for _ in range(iters):
                    gpu_barrier()
                    drv.record_event(ev0, stream)
                    enqueue()
                    drv.record_event(ev1, stream)
                    drv.synchronize_event(ev1)
                    times_ms.append(drv.elapsed_ms(ev0, ev1))

                records.append(
                    {
                        "op": op,
                        "size_bytes": actual_bytes,
                        "requested_size_bytes": req_size,
                        "dtype": dtype_name,
                        "times_ms": times_ms,
                    }
                )
        return records
    finally:
        if comm.value:
            nccl.lib.ncclCommDestroy(comm)
        drv.set_ctx(ctx)
        drv.destroy_event(ev0)
        drv.destroy_event(ev1)
        drv.destroy_stream(stream)
        drv.free_device(barrier_buf)
        drv.free_device(sendbuf)
        drv.free_device(recvbuf)
        drv.release_primary_ctx(rank)


def _run_torch_worker(
    rank: int,
    world_size: int,
    ops: list[str],
    sizes: list[int],
    dtype_name: str,
    iters: int,
    warmup: int,
    coord: _CoordClient,
) -> list[dict[str, Any]]:
    import torch
    import torch.distributed as dist

    _, elem_bytes, torch_dtype_attr = DTYPE_SPECS[dtype_name]
    torch_dtype = getattr(torch, torch_dtype_attr)
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    try:
        dist.init_process_group(
            backend="nccl", rank=rank, world_size=world_size, device_id=device
        )
    except TypeError:
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    try:
        barrier_tensor = torch.zeros(1, dtype=torch.int32, device=device)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        records: list[dict[str, Any]] = []

        for op in ops:
            for req_size in sizes:
                total_elems, chunk_elems, actual_bytes = _align_counts(
                    req_size, elem_bytes, world_size
                )
                if op in {"all_reduce", "broadcast", "reduce"}:
                    buf = torch.ones(total_elems, dtype=torch_dtype, device=device)
                    if op == "all_reduce":
                        fn = lambda: dist.all_reduce(buf)
                    elif op == "broadcast":
                        fn = lambda: dist.broadcast(buf, src=0)
                    else:
                        fn = lambda: dist.reduce(buf, dst=0)
                elif op == "all_gather":
                    inp = torch.ones(chunk_elems, dtype=torch_dtype, device=device)
                    out = torch.empty(total_elems, dtype=torch_dtype, device=device)
                    fn = lambda: dist.all_gather_into_tensor(out, inp)
                elif op == "reduce_scatter":
                    inp = torch.ones(total_elems, dtype=torch_dtype, device=device)
                    out = torch.empty(chunk_elems, dtype=torch_dtype, device=device)
                    fn = lambda: dist.reduce_scatter_tensor(out, inp)
                elif op == "all_to_all":
                    inp = torch.ones(total_elems, dtype=torch_dtype, device=device)
                    out = torch.empty(total_elems, dtype=torch_dtype, device=device)
                    fn = lambda: dist.all_to_all_single(out, inp)
                elif op == "send_recv":
                    inp = torch.ones(total_elems, dtype=torch_dtype, device=device)
                    out = torch.empty(total_elems, dtype=torch_dtype, device=device)
                    peer_send = (rank + 1) % world_size
                    peer_recv = (rank - 1 + world_size) % world_size
                    p2p_ops = [
                        dist.P2POp(dist.isend, inp, peer_send),
                        dist.P2POp(dist.irecv, out, peer_recv),
                    ]

                    def fn():
                        reqs = dist.batch_isend_irecv(p2p_ops)
                        for req in reqs:
                            req.wait()

                else:
                    raise CommBenchError(f"Unsupported op: {op}")

                coord.request(
                    {"type": "barrier", "rank": rank, "tag": f"pre:{op}:{req_size}"}
                )
                for _ in range(warmup):
                    fn()
                torch.cuda.synchronize(device)
                coord.request(
                    {"type": "barrier", "rank": rank, "tag": f"run:{op}:{req_size}"}
                )

                times_ms: list[float] = []
                for _ in range(iters):
                    dist.all_reduce(barrier_tensor)
                    ev0.record()
                    fn()
                    ev1.record()
                    torch.cuda.synchronize(device)
                    times_ms.append(float(ev0.elapsed_time(ev1)))

                records.append(
                    {
                        "op": op,
                        "size_bytes": actual_bytes,
                        "requested_size_bytes": req_size,
                        "dtype": dtype_name,
                        "times_ms": times_ms,
                    }
                )
                del fn
                torch.cuda.empty_cache()
        return records
    finally:
        dist.destroy_process_group()


def _aggregate_rank_results(
    rank_records: dict[int, list[dict[str, Any]]],
    world_size: int,
) -> list[dict[str, Any]]:
    """Aggregate per-iteration latency across ranks using max(rank_times) per iter."""
    ref_list = rank_records[0]
    aggregated: list[dict[str, Any]] = []
    for idx, ref in enumerate(ref_list):
        per_rank_times = [rank_records[r][idx]["times_ms"] for r in range(world_size)]
        num_iters = min(len(t) for t in per_rank_times)
        max_times = [
            max(per_rank_times[r][k] for r in range(world_size))
            for k in range(num_iters)
        ]
        op = ref["op"]
        size_bytes = ref["size_bytes"]
        factor = busbw_factor(op, world_size)
        alg_stats = summarize_latency_bw(max_times, size_bytes, bw_multiplier=1.0)
        aggregated.append(
            {
                "op": op,
                "size_bytes": size_bytes,
                "size_label": format_size(size_bytes),
                "dtype": ref["dtype"],
                "min_ms": alg_stats["min_ms"],
                "p50_ms": alg_stats["p50_ms"],
                "p95_ms": alg_stats["p95_ms"],
                "avg_ms": alg_stats["avg_ms"],
                "algbw_p50_gb_s": alg_stats["bw_p50_gb_s"],
                "algbw_peak_gb_s": alg_stats["bw_peak_gb_s"],
                "busbw_factor": factor,
                "busbw_p50_gb_s": alg_stats["bw_p50_gb_s"] * factor,
                "busbw_peak_gb_s": alg_stats["bw_peak_gb_s"] * factor,
            }
        )
    return aggregated


def _terminate_procs(procs: list[subprocess.Popen]) -> None:
    for p in procs:
        if p.poll() is None:
            try:
                p.terminate()
            except OSError:
                pass
    deadline = time.monotonic() + 2.0
    for p in procs:
        remaining = max(0.0, deadline - time.monotonic())
        if p.poll() is None:
            try:
                p.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                try:
                    p.kill()
                except OSError:
                    pass


def resolve_visible_gpu_tokens(
    gpus: list[int], env_visible: str | None = None
) -> list[str]:
    """Map requested CUDA ordinals through an existing CUDA_VISIBLE_DEVICES mask."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES") if env_visible is None else env_visible
    if not raw or raw.strip().lower() in {"all", "void", "none"}:
        return [str(g) for g in gpus]
    parent_visible = [tok.strip() for tok in raw.split(",") if tok.strip()]
    mapped: list[str] = []
    for g in gpus:
        if not 0 <= g < len(parent_visible):
            raise CommBenchError(
                f"Invalid GPU index {g}; CUDA_VISIBLE_DEVICES exposes "
                f"{len(parent_visible)} device(s) (0..{len(parent_visible) - 1})."
            )
        mapped.append(parent_visible[g])
    return mapped


def run_nccl_benchmark(
    gpus: list[int],
    ops: list[str],
    sizes: list[int],
    dtype: str = "fp16",
    iters: int = 30,
    warmup: int = 5,
    backend: str = "auto",
    cumem: str = "0",
    extra_envs: list[str] | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Launch isolated multi-process NCCL collective workers and aggregate metrics."""
    world_size = len(gpus)
    if world_size < 2:
        raise CommBenchError(f"NCCL benchmark requires at least 2 GPUs, got {gpus}.")
    if dtype not in DTYPE_SPECS:
        raise ValueError(
            f"Unsupported dtype {dtype!r}; choose from {list(DTYPE_SPECS)}"
        )
    for op in ops:
        if op not in SUPPORTED_OPS:
            raise ValueError(f"Unsupported op {op!r}; choose from {SUPPORTED_OPS}")

    resolved_backend, lib_path = resolve_nccl_backend(backend)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(resolve_visible_gpu_tokens(gpus))
    env["OMP_NUM_THREADS"] = "1"
    if cumem in ("0", "1"):
        env["NCCL_CUMEM_HOST_ENABLE"] = cumem
    if resolved_backend == "torch":
        env["MASTER_ADDR"] = "127.0.0.1"
        env["MASTER_PORT"] = str(_find_free_port())
    nccl_debug_requested = False
    if extra_envs:
        for kv in extra_envs:
            if "=" not in kv:
                raise ValueError(f"Invalid --env entry {kv!r}; expected KEY=VALUE")
            k, v = kv.split("=", 1)
            env[k] = v
            if k == "NCCL_DEBUG" and v.strip():
                nccl_debug_requested = True

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    server.listen(world_size * 2)
    server.setblocking(False)
    coord_port = int(server.getsockname()[1])

    sel = selectors.DefaultSelector()
    sel.register(server, selectors.EVENT_READ, data=None)

    procs: list[subprocess.Popen] = []
    log_files: list[Any] = []
    conns: dict[socket.socket, bytearray] = {}
    uid_value: str | None = None
    uid_waiters: list[socket.socket] = []
    barriers: dict[str, list[socket.socket]] = {}
    rank_results: dict[int, list[dict[str, Any]]] = {}
    worker_error: str | None = None

    def _collect_logs(max_lines: int = 12) -> str:
        snippets = []
        for idx, (p, lf) in enumerate(zip(procs, log_files)):
            try:
                lf.flush()
                lf.seek(0)
                txt = lf.read().strip()
            except OSError:
                txt = ""
            if txt:
                tail = "\n".join(txt.splitlines()[-max_lines:])
                snippets.append(f"[rank {idx} rc={p.returncode}]\n{tail}")
        return "\n".join(snippets)

    try:
        base_cmd = [
            sys.executable,
            "-m",
            "ai_infra_bench.comm_bench.nccl",
            "--backend",
            resolved_backend,
            "--world-size",
            str(world_size),
            "--coord-port",
            str(coord_port),
            "--ops",
            ",".join(ops),
            "--sizes",
            ",".join(str(s) for s in sizes),
            "--dtype",
            dtype,
            "--iters",
            str(iters),
            "--warmup",
            str(warmup),
        ]
        if lib_path:
            base_cmd.extend(["--lib-path", lib_path])

        for rank in range(world_size):
            rank_env = env.copy()
            rank_env["RANK"] = str(rank)
            rank_env["LOCAL_RANK"] = str(rank)
            rank_env["WORLD_SIZE"] = str(world_size)
            lf = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
            log_files.append(lf)
            proc = subprocess.Popen(
                [*base_cmd, "--rank", str(rank)],
                env=rank_env,
                stdout=lf,
                stderr=subprocess.STDOUT,
            )
            procs.append(proc)

        deadline = time.monotonic() + timeout
        while len(rank_results) < world_size:
            if time.monotonic() > deadline:
                _terminate_procs(procs)
                detail = _collect_logs()
                raise CommBenchError(
                    f"NCCL benchmark timed out after {timeout:.0f}s on GPUs {gpus}. "
                    "Retry with --env NCCL_DEBUG=WARN or --cumem 0."
                    + (f"\n{detail}" if detail else "")
                )

            events = sel.select(timeout=0.2)
            for key, _ in events:
                if key.fileobj is server:
                    conn, _ = server.accept()
                    conn.setblocking(False)
                    conns[conn] = bytearray()
                    sel.register(conn, selectors.EVENT_READ, data=conn)
                    continue

                conn = key.fileobj
                assert isinstance(conn, socket.socket)
                try:
                    chunk = conn.recv(65536)
                except OSError:
                    chunk = b""
                if not chunk:
                    sel.unregister(conn)
                    conns.pop(conn, None)
                    conn.close()
                    continue

                buf = conns[conn]
                buf.extend(chunk)
                while b"\n" in buf:
                    nl = buf.index(b"\n")
                    raw_line = bytes(buf[:nl])
                    del buf[: nl + 1]
                    if not raw_line.strip():
                        continue
                    msg = json.loads(raw_line.decode("utf-8"))
                    mtype = msg.get("type")
                    if mtype == "uid":
                        uid_value = msg["uid"]
                        uid_waiters.append(conn)
                        if len(uid_waiters) == world_size:
                            for w in uid_waiters:
                                _send_json_line(w, {"uid": uid_value})
                            uid_waiters.clear()
                    elif mtype == "wait_uid":
                        uid_waiters.append(conn)
                        if uid_value is not None and len(uid_waiters) == world_size:
                            for w in uid_waiters:
                                _send_json_line(w, {"uid": uid_value})
                            uid_waiters.clear()
                    elif mtype == "barrier":
                        tag = msg["tag"]
                        waiters = barriers.setdefault(tag, [])
                        waiters.append(conn)
                        if len(waiters) == world_size:
                            for w in waiters:
                                _send_json_line(w, {"ok": True})
                            barriers.pop(tag, None)
                    elif mtype == "result":
                        rank_results[int(msg["rank"])] = msg["records"]
                    elif mtype == "error":
                        worker_error = f"Rank {msg.get('rank')}: {msg.get('message')}"
                        break
                if worker_error:
                    break

            if worker_error:
                _terminate_procs(procs)
                detail = _collect_logs()
                raise CommBenchError(
                    f"NCCL worker failed: {worker_error}\n"
                    "Tip: retry with --env NCCL_DEBUG=WARN (or --cumem 0 / check /dev/shm)."
                    + (f"\n{detail}" if detail else "")
                )

            # Fail fast if any worker died without sending results.
            for idx, p in enumerate(procs):
                rc = p.poll()
                if rc is not None and rc != 0:
                    _terminate_procs(procs)
                    detail = _collect_logs()
                    raise CommBenchError(
                        f"NCCL rank {idx} exited with code {rc} on GPUs {gpus}. "
                        "Tip: retry with --env NCCL_DEBUG=WARN (or --cumem 0 / check /dev/shm)."
                        + (f"\n{detail}" if detail else "")
                    )

        for p in procs:
            p.wait(timeout=10.0)
        if nccl_debug_requested and log_files:
            log_files[0].flush()
            log_files[0].seek(0)
            dbg = log_files[0].read().strip()
            if dbg:
                print(dbg, file=sys.stderr)
    except KeyboardInterrupt:
        _terminate_procs(procs)
        raise
    finally:
        for conn in list(conns):
            try:
                sel.unregister(conn)
            except Exception:
                pass
            conn.close()
        sel.close()
        server.close()
        for lf in log_files:
            try:
                lf.close()
            except OSError:
                pass

    records = _aggregate_rank_results(rank_results, world_size)
    return {
        "backend": resolved_backend,
        "nccl_lib": lib_path,
        "gpus": list(gpus),
        "world_size": world_size,
        "ops": list(ops),
        "dtype": dtype,
        "cumem": cumem,
        "iters": iters,
        "warmup": warmup,
        "records": records,
    }


def _worker_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="comm-bench-worker")
    parser.add_argument("--backend", required=True, choices=["nccl", "torch"])
    parser.add_argument("--lib-path", default=None)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--coord-port", type=int, required=True)
    parser.add_argument("--ops", required=True)
    parser.add_argument("--sizes", required=True)
    parser.add_argument("--dtype", required=True)
    parser.add_argument("--iters", type=int, required=True)
    parser.add_argument("--warmup", type=int, required=True)
    args = parser.parse_args(argv)

    ops = [x for x in args.ops.split(",") if x]
    sizes = [int(x) for x in args.sizes.split(",") if x]

    coord = _CoordClient(args.coord_port, args.rank)
    try:
        if args.backend == "nccl":
            assert args.lib_path is not None
            records = _run_native_worker(
                rank=args.rank,
                world_size=args.world_size,
                lib_path=args.lib_path,
                ops=ops,
                sizes=sizes,
                dtype_name=args.dtype,
                iters=args.iters,
                warmup=args.warmup,
                coord=coord,
            )
        else:
            records = _run_torch_worker(
                rank=args.rank,
                world_size=args.world_size,
                ops=ops,
                sizes=sizes,
                dtype_name=args.dtype,
                iters=args.iters,
                warmup=args.warmup,
                coord=coord,
            )
        coord.send_only({"type": "result", "rank": args.rank, "records": records})
        return 0
    except Exception as exc:
        try:
            coord.send_only({"type": "error", "rank": args.rank, "message": str(exc)})
        except OSError:
            pass
        print(f"rank {args.rank} error: {exc}", file=sys.stderr)
        return 1
    finally:
        coord.close()


if __name__ == "__main__":
    raise SystemExit(_worker_main())
