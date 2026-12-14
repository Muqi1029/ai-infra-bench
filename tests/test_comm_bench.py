"""Unit tests for `aib comm-bench` (no GPU hardware or PyTorch required)."""

from __future__ import annotations

import ctypes as ct
import json
import subprocess
import sys
from unittest.mock import patch

import pytest

from ai_infra_bench.cli import main as aib_main
from ai_infra_bench.comm_bench import cli as cb_cli
from ai_infra_bench.comm_bench import cuda_driver as cd
from ai_infra_bench.comm_bench import nccl as cb_nccl
from ai_infra_bench.comm_bench import p2p as cb_p2p
from ai_infra_bench.comm_bench import report as cb_report
from ai_infra_bench.comm_bench import topology as cb_topo

DUAL_NUMA_8GPU_TOPO = (
    "\t\x1b[4mGPU0\tGPU1\tGPU2\tGPU3\tGPU4\tGPU5\tGPU6\tGPU7\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\x1b[0m\n"
    "GPU0\t X \tPIX\tPXB\tPXB\tSYS\tSYS\tSYS\tSYS\t0-31,64-95\t0\t\tN/A\n"
    "GPU1\tPIX\t X \tPXB\tPXB\tSYS\tSYS\tSYS\tSYS\t0-31,64-95\t0\t\tN/A\n"
    "GPU2\tPXB\tPXB\t X \tPXB\tSYS\tSYS\tSYS\tSYS\t0-31,64-95\t0\t\tN/A\n"
    "GPU3\tPXB\tPXB\tPXB\t X \tSYS\tSYS\tSYS\tSYS\t0-31,64-95\t0\t\tN/A\n"
    "GPU4\tSYS\tSYS\tSYS\tSYS\t X \tPIX\tPXB\tPXB\t32-63,96-127\t1\t\tN/A\n"
    "GPU5\tSYS\tSYS\tSYS\tSYS\tPIX\t X \tPXB\tPXB\t32-63,96-127\t1\t\tN/A\n"
    "GPU6\tSYS\tSYS\tSYS\tSYS\tPXB\tPXB\t X \tPXB\t32-63,96-127\t1\t\tN/A\n"
    "GPU7\tSYS\tSYS\tSYS\tSYS\tPXB\tPXB\tPXB\t X \t32-63,96-127\t1\t\tN/A\n"
    "\nLegend:\n  X = Self\n"
)

NVLINK_4GPU_WITH_NIC_TOPO = (
    "\tGPU0\tGPU1\tGPU2\tGPU3\tNIC0\tCPU Affinity\tNUMA Affinity\n"
    "GPU0\t X \tNV18\tNV18\tNV18\tPIX\t0-31\t0\n"
    "GPU1\tNV18\t X \tNV18\tNV18\tPXB\t0-31\t0\n"
    "GPU2\tNV18\tNV18\t X \tNV18\tSYS\t0-31\t0\n"
    "GPU3\tNV18\tNV18\tNV18\t X \tSYS\t0-31\t0\n"
    "NIC0\tPIX\tPXB\tSYS\tSYS\t X \n"
)


def _write_val(ptr, value):
    ptr._obj.value = value
    return 0


def _write_buf(buf, value: bytes):
    buf.value = value
    return 0


class _FakeFn:
    def __init__(self, impl):
        self._impl = impl

    def __call__(self, *args):
        return self._impl(*args)


class FakeCudaLib:
    """In-memory mock of libcuda.so.1 for deterministic P2P & info unit tests."""

    def __init__(
        self,
        count: int = 4,
        p2p_allowed: bool = True,
        free_mem_bytes: int = 40 * 1024**3,
        total_mem_bytes: int = 48 * 1024**3,
        elapsed_ms_fn=None,
    ):
        self.count = count
        self.p2p_allowed = p2p_allowed
        self.free_mem_bytes = free_mem_bytes
        self.total_mem_bytes = total_mem_bytes
        self.peer_enabled_calls = 0
        self.peer_disabled_calls = 0
        self.htod_calls = 0
        self.dtoh_calls = 0
        self._next_ptr = 0x10000
        self._elapsed_ms_fn = elapsed_ms_fn or (lambda: 5.0)

        self.cuInit = _FakeFn(lambda flags: 0)
        self.cuDriverGetVersion = _FakeFn(lambda ptr: _write_val(ptr, 12080))
        self.cuDeviceGetCount = _FakeFn(lambda ptr: _write_val(ptr, self.count))
        self.cuDeviceGet = _FakeFn(lambda ptr, idx: _write_val(ptr, idx))
        self.cuDeviceGetName = _FakeFn(
            lambda buf, sz, dev: _write_buf(buf, b"Fake L40")
        )
        self.cuDeviceGetPCIBusId = _FakeFn(
            lambda buf, sz, dev: _write_buf(buf, f"0000:{dev + 1:02x}:00.0".encode())
        )
        self.cuDeviceTotalMem_v2 = _FakeFn(
            lambda ptr, dev: _write_val(ptr, self.total_mem_bytes)
        )
        self.cuDeviceCanAccessPeer = _FakeFn(
            lambda ptr, d1, d2: _write_val(ptr, 1 if self.p2p_allowed else 0)
        )
        self.cuDeviceGetP2PAttribute = _FakeFn(
            lambda ptr, attr, d1, d2: _write_val(
                ptr, 1 if (attr == 2 and self.p2p_allowed) else 0
            )
        )
        self.cuDevicePrimaryCtxRetain = _FakeFn(
            lambda ptr, dev: _write_val(ptr, 0x100 + dev)
        )
        self.cuDevicePrimaryCtxRelease_v2 = _FakeFn(lambda dev: 0)
        self.cuCtxSetCurrent = _FakeFn(lambda ctx: 0)
        self.cuCtxSynchronize = _FakeFn(lambda: 0)
        self.cuCtxEnablePeerAccess = _FakeFn(self._enable_peer)
        self.cuCtxDisablePeerAccess = _FakeFn(self._disable_peer)
        self.cuMemGetInfo_v2 = _FakeFn(self._mem_info)
        self.cuMemAlloc_v2 = _FakeFn(self._alloc)
        self.cuMemFree_v2 = _FakeFn(lambda ptr: 0)
        self.cuMemsetD8_v2 = _FakeFn(lambda ptr, val, nbytes: 0)
        self.cuMemAllocHost_v2 = _FakeFn(self._alloc_host)
        self.cuMemFreeHost = _FakeFn(lambda ptr: 0)
        self.cuMemcpyPeerAsync = _FakeFn(lambda *args: 0)
        self.cuMemcpyHtoDAsync_v2 = _FakeFn(self._htod)
        self.cuMemcpyDtoHAsync_v2 = _FakeFn(self._dtoh)
        self.cuStreamCreate = _FakeFn(self._alloc_handle)
        self.cuStreamDestroy_v2 = _FakeFn(lambda s: 0)
        self.cuStreamSynchronize = _FakeFn(lambda s: 0)
        self.cuStreamWaitEvent = _FakeFn(lambda s, e, f: 0)
        self.cuEventCreate = _FakeFn(self._alloc_handle)
        self.cuEventDestroy_v2 = _FakeFn(lambda e: 0)
        self.cuEventRecord = _FakeFn(lambda e, s: 0)
        self.cuEventSynchronize = _FakeFn(lambda e: 0)
        self.cuEventElapsedTime = _FakeFn(
            lambda ptr, e0, e1: _write_val(ptr, self._elapsed_ms_fn())
        )
        self.cuGetErrorString = _FakeFn(
            lambda st, ptr: _write_val(ptr, b"mock cuda error")
        )

    def _enable_peer(self, ctx, flags):
        self.peer_enabled_calls += 1
        return 0 if self.p2p_allowed else cd.CUDA_ERROR_PEER_ACCESS_UNSUPPORTED

    def _disable_peer(self, ctx):
        self.peer_disabled_calls += 1
        return 0

    def _mem_info(self, free_p, total_p):
        _write_val(free_p, self.free_mem_bytes)
        _write_val(total_p, self.total_mem_bytes)
        return 0

    def _alloc(self, ptr, nbytes):
        self._next_ptr += 0x1000
        return _write_val(ptr, self._next_ptr)

    def _alloc_host(self, ptr, nbytes):
        # Allocate a real small buffer so ct.memset doesn't segfault in tests.
        self._host_buf = ct.create_string_buffer(nbytes)
        return _write_val(ptr, ct.addressof(self._host_buf))

    def _alloc_handle(self, ptr, flags):
        self._next_ptr += 8
        return _write_val(ptr, self._next_ptr)

    def _htod(self, dst, src, nbytes, stream):
        self.htod_calls += 1
        return 0

    def _dtoh(self, dst, src, nbytes, stream):
        self.dtoh_calls += 1
        return 0


# =========================
# Parsing & validation tests
# =========================
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("64K", 64 * 1024),
        ("2M", 2 * 1024**2),
        ("2MiB", 2 * 1024**2),
        ("128", 128 * 1024**2),
        ("1G", 1024**3),
        ("4096B", 4096),
    ],
)
def test_parse_size_bytes(raw, expected):
    assert cb_topo.parse_size_bytes(raw) == expected


@pytest.mark.parametrize("bad", ["", "0", "-4M", "abc", "12T"])
def test_parse_size_bytes_invalid(bad):
    with pytest.raises(ValueError):
        cb_topo.parse_size_bytes(bad)


def test_parse_gpu_list_and_pairs():
    assert cb_cli.parse_gpu_list("all", 4) == [0, 1, 2, 3]
    assert cb_cli.parse_gpu_list("0-2,2,3", 4) == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        cb_cli.parse_gpu_list("0-5", 4)
    with pytest.raises(ValueError):
        cb_cli.parse_gpu_list("3-1", 4)

    assert cb_cli.parse_pairs_spec("0:1,2:3", [0, 1, 2, 3]) == [(0, 1), (2, 3)]
    assert cb_cli.parse_pairs_spec(None, [0, 1, 2], matrix=False) == [
        (0, 1),
        (0, 2),
        (1, 2),
    ]
    assert len(cb_cli.parse_pairs_spec(None, [0, 1, 2], matrix=True)) == 6


def test_parse_ops_and_visible_gpu_mapping(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert cb_cli.parse_ops_spec("all_reduce,all_to_all,all_reduce") == [
        "all_reduce",
        "all_to_all",
    ]
    with pytest.raises(ValueError):
        cb_cli.parse_ops_spec("not_an_op")

    assert cb_nccl.resolve_visible_gpu_tokens([0, 1], env_visible=None) == ["0", "1"]
    assert cb_nccl.resolve_visible_gpu_tokens([0, 1], env_visible="all") == ["0", "1"]
    assert cb_nccl.resolve_visible_gpu_tokens([0, 2], env_visible="4,5,6,7") == [
        "4",
        "6",
    ]
    assert cb_nccl.resolve_visible_gpu_tokens([1], env_visible="GPU-a,GPU-b") == [
        "GPU-b"
    ]
    with pytest.raises(cd.CommBenchError):
        cb_nccl.resolve_visible_gpu_tokens([4], env_visible="4,5,6,7")
    with pytest.raises(cd.CommBenchError):
        cb_nccl.resolve_visible_gpu_tokens([0], env_visible="")


def test_normalize_pci_bus_id():
    assert cd.normalize_pci_bus_id("00000000:4F:00.0") == "0000:4f:00.0"
    assert cd.normalize_pci_bus_id("0000:4f:00.0") == "0000:4f:00.0"


# =========================
# Topology & auto-selection tests
# =========================
def test_parse_topo_dual_numa_8gpu():
    parsed = cb_topo.parse_topo_matrix(DUAL_NUMA_8GPU_TOPO)
    assert parsed["gpu_ids"] == list(range(8))
    assert parsed["links"][0][1] == "PIX"
    assert parsed["links"][0][2] == "PXB"
    assert parsed["links"][0][4] == "SYS"
    assert parsed["numa_affinity"][0] == 0
    assert parsed["numa_affinity"][4] == 1
    assert parsed["cpu_affinity"][0] == "0-31,64-95"

    islands = cb_topo.infer_locality_islands(
        parsed["gpu_ids"], parsed["links"], parsed["numa_affinity"]
    )
    assert islands == [
        {"id": 0, "label": "NUMA 0", "gpus": [0, 1, 2, 3]},
        {"id": 1, "label": "NUMA 1", "gpus": [4, 5, 6, 7]},
    ]

    pairs = cb_topo.select_representative_pairs(parsed["gpu_ids"], parsed["links"])
    assert [(p["src"], p["dst"], p["link"], p["role"]) for p in pairs] == [
        (0, 1, "PIX", "best_intra"),
        (0, 2, "PXB", "intra_other"),
        (0, 4, "SYS", "cross_numa"),
    ]

    groups = cb_topo.select_suite_nccl_groups(
        parsed["gpu_ids"], parsed["links"], islands
    )
    assert [(g["role"], g["gpus"]) for g in groups] == [
        ("best_pair", [0, 1]),
        ("cross_numa_pair", [0, 4]),
        ("intra_numa_group", [0, 1, 2, 3]),
        ("all_gpus", [0, 1, 2, 3, 4, 5, 6, 7]),
    ]


def test_parse_topo_nvlink_with_nic_column():
    parsed = cb_topo.parse_topo_matrix(NVLINK_4GPU_WITH_NIC_TOPO)
    assert parsed["gpu_ids"] == [0, 1, 2, 3]
    assert parsed["links"][0][3] == "NV18"
    assert parsed["numa_affinity"][2] == 0
    assert (
        cb_topo.link_rank("NV18") > cb_topo.link_rank("NV12") > cb_topo.link_rank("PIX")
    )


def test_nvlink_group_selection_respects_numa_affinity():
    topo = cb_topo.parse_topo_matrix(NVLINK_4GPU_WITH_NIC_TOPO)
    ids, links = topo["gpu_ids"], topo["links"]
    islands = cb_topo.infer_locality_islands(ids, links, {0: 0, 1: 1, 2: 0, 3: 1})
    groups = cb_topo.select_suite_nccl_groups(ids, links, islands)
    assert [(g["role"], g["gpus"]) for g in groups] == [
        ("best_pair", [0, 2]),
        ("cross_numa_pair", [0, 1]),
        ("all_gpus", [0, 1, 2, 3]),
    ]


def test_topo_space_separated_nonzero_indices():
    topo = cb_topo.parse_topo_matrix(
        " GPU2 GPU5 CPU Affinity NUMA Affinity GPU NUMA ID\n"
        "GPU2 X SYS 0-15 0 N/A\nGPU5 SYS X 16-31 1 N/A\n"
    )
    assert topo["links"][2] == {2: "X", 5: "SYS"}
    assert topo["numa_affinity"] == {2: 0, 5: 1}


def test_info_does_not_count_physical_gpus_as_cuda_devices(monkeypatch):
    monkeypatch.setattr(
        cb_topo, "CudaDriver", lambda: cd.CudaDriver(FakeCudaLib(count=0))
    )
    gpu = cb_topo.GpuStatus(
        None, 4, "L40", "0000:01:00.0", 0, 0, 4096, 35, 1, 4, 16, 16
    )
    with (
        patch.object(cb_topo, "query_nvidia_smi_gpus", return_value=[gpu]),
        patch.object(
            cb_topo, "query_topology", return_value=cb_topo.parse_topo_matrix("")
        ),
        patch.object(cb_nccl, "discover_nccl_library", return_value={}),
    ):
        env = cb_topo.collect_environment_info()
    assert env["visible_gpu_count"] == 0
    assert env["topology"]["cuda_ids"] == []
    assert env["warnings"]


def test_infer_locality_islands_without_numa_column():
    links = {
        0: {0: "X", 1: "PIX", 2: "SYS", 3: "SYS"},
        1: {0: "PIX", 1: "X", 2: "SYS", 3: "SYS"},
        2: {0: "SYS", 1: "SYS", 2: "X", 3: "PIX"},
        3: {0: "SYS", 1: "SYS", 2: "PIX", 3: "X"},
    }
    islands = cb_topo.infer_locality_islands(
        [0, 1, 2, 3], links, {0: None, 1: None, 2: None, 3: None}
    )
    assert [isl["gpus"] for isl in islands] == [[0, 1], [2, 3]]


def test_collect_environment_info_warnings():
    fake_lib = FakeCudaLib(count=2, p2p_allowed=False)
    drv = cd.CudaDriver(lib=fake_lib)
    fake_smi = [
        cb_topo.GpuStatus(
            cuda_index=None,
            physical_index=0,
            name="Fake L40",
            pci_bus_id="0000:01:00.0",
            util_pct=45,
            mem_used_mib=12000,
            mem_total_mib=46068,
            temp_c=60,
            pcie_gen_current=4,
            pcie_gen_max=4,
            pcie_width_current=8,
            pcie_width_max=16,
        ),
        cb_topo.GpuStatus(
            cuda_index=None,
            physical_index=1,
            name="Fake L40",
            pci_bus_id="0000:02:00.0",
            util_pct=0,
            mem_used_mib=0,
            mem_total_mib=46068,
            temp_c=35,
            pcie_gen_current=1,
            pcie_gen_max=4,
            pcie_width_current=16,
            pcie_width_max=16,
        ),
    ]
    fake_topo = {
        "gpu_ids": [0, 1],
        "links": {0: {0: "X", 1: "PIX"}, 1: {0: "PIX", 1: "X"}},
        "cpu_affinity": {0: "0-15", 1: "0-15"},
        "numa_affinity": {0: 0, 1: 0},
        "raw": "",
    }
    fake_shm = {
        "path": "/dev/shm",
        "available": True,
        "total_bytes": 64 * 1024**2,
        "used_bytes": 0,
        "free_bytes": 64 * 1024**2,
        "low_warning": True,
    }
    with (
        patch.object(cb_topo, "query_nvidia_smi_gpus", return_value=fake_smi),
        patch.object(cb_topo, "query_topology", return_value=fake_topo),
        patch.object(cb_topo, "query_shm_info", return_value=fake_shm),
        patch.object(
            cb_nccl,
            "discover_nccl_library",
            return_value={
                "available": True,
                "path": "libnccl.so.2",
                "version": "2.30.4",
                "version_code": 23004,
            },
        ),
    ):
        env = cb_topo.collect_environment_info(driver=drv)

    joined = "\n".join(env["warnings"])
    assert "Busy GPU(s)" in joined
    assert "/dev/shm" in joined
    assert "PCIe link width degraded" in joined
    assert "Direct CUDA P2P disabled" in joined


# =========================
# P2P & NCCL math / engine tests
# =========================
def test_p2p_benchmark_compare_and_h2d():
    fake_lib = FakeCudaLib(count=2, p2p_allowed=True, elapsed_ms_fn=lambda: 4.0)
    drv = cd.CudaDriver(lib=fake_lib)
    size_bytes = 1024 * 1024  # 1 MiB
    res = cb_p2p.run_p2p_benchmark(
        pairs=[(0, 1)],
        sizes=[size_bytes],
        mode="both",
        p2p_mode="compare",
        iters=5,
        warmup=1,
        links={"0": {"1": "PIX"}},
        include_h2d=True,
        h2d_gpus=[0],
        driver=drv,
    )
    assert len(res["records"]) == 4  # (enable, disable) x (unidir, bidir)
    assert fake_lib.peer_enabled_calls == 2
    assert fake_lib.peer_disabled_calls == 2
    assert fake_lib.htod_calls == 6  # 1 warmup + 5 iters
    assert fake_lib.dtoh_calls == 6

    uni = next(r for r in res["records"] if r["p2p_active"] and r["mode"] == "unidir")
    bi = next(r for r in res["records"] if r["p2p_active"] and r["mode"] == "bidir")
    expected_uni_gb_s = (size_bytes / 1e9) / (4.0 / 1000.0)
    assert uni["bw_p50_gb_s"] == pytest.approx(expected_uni_gb_s)
    assert bi["bw_p50_gb_s"] == pytest.approx(expected_uni_gb_s * 2.0)


def test_p2p_vram_guard():
    fake_lib = FakeCudaLib(count=2, free_mem_bytes=64 * 1024**2)
    drv = cd.CudaDriver(lib=fake_lib)
    with pytest.raises(cd.CommBenchError, match="free VRAM"):
        cb_p2p.run_p2p_benchmark(
            pairs=[(0, 1)],
            sizes=[128 * 1024**2],
            mode="unidir",
            iters=2,
            warmup=0,
            driver=drv,
        )


def test_p2p_partial_context_failure_releases_previous_gpu():
    drv = cd.CudaDriver(FakeCudaLib())
    with (
        patch.object(
            drv, "retain_primary_ctx", side_effect=[object(), cd.CommBenchError("busy")]
        ),
        patch.object(drv, "release_primary_ctx") as release,
        pytest.raises(cd.CommBenchError, match="busy"),
    ):
        cb_p2p.run_p2p_benchmark([(0, 1)], [1024], driver=drv)
    release.assert_called_once_with(0)


def test_p2p_matrix_only_shows_measured_directions(capsys):
    lib = FakeCudaLib(elapsed_ms_fn=iter([1.0, 2.0]).__next__)
    result = cb_p2p.run_p2p_benchmark(
        [(0, 1)],
        [1_000_000],
        mode="unidir",
        p2p_mode="compare",
        iters=1,
        warmup=0,
        driver=cd.CudaDriver(lib),
    )
    cb_report.print_p2p_report(result, show_matrix=True)
    output = capsys.readouterr().out
    assert output.count("P2P BW Matrix") == 2
    reverse_rows = [line for line in output.splitlines() if line.startswith("| GPU1 ")]
    assert len(reverse_rows) == 2
    assert all("N/A" in row for row in reverse_rows)


def test_suite_does_not_report_host_staged_copies_as_direct():
    result = cb_p2p.run_p2p_benchmark(
        [(0, 1)],
        [1024],
        iters=1,
        warmup=0,
        driver=cd.CudaDriver(FakeCudaLib(p2p_allowed=False)),
    )
    summary = cb_report.build_suite_summary({}, result, [])
    assert any(item["level"] == "WARN" for item in summary["findings"])
    assert not any(item["level"] == "OK" for item in summary["findings"])


def test_nccl_busbw_factors_and_version_decode():
    assert cb_nccl.busbw_factor("all_reduce", 4) == pytest.approx(1.5)
    assert cb_nccl.busbw_factor("all_reduce", 8) == pytest.approx(1.75)
    assert cb_nccl.busbw_factor("all_gather", 4) == pytest.approx(0.75)
    assert cb_nccl.busbw_factor("reduce_scatter", 4) == pytest.approx(0.75)
    assert cb_nccl.busbw_factor("all_to_all", 4) == pytest.approx(0.75)
    assert cb_nccl.busbw_factor("broadcast", 4) == pytest.approx(1.0)
    assert cb_nccl.busbw_factor("reduce", 4) == pytest.approx(1.0)
    assert cb_nccl.busbw_factor("send_recv", 4) == pytest.approx(1.0)

    assert cb_nccl.decode_nccl_version(23004) == "2.30.4"
    assert cb_nccl.decode_nccl_version(21803) == "2.18.3"
    assert cb_nccl.decode_nccl_version(2708) == "2.7.8"


@pytest.mark.parametrize("op", cb_nccl.SUPPORTED_OPS)
def test_nccl_aligns_only_partitioned_operations(op):
    elems, chunk, actual = cb_nccl._align_counts(8, 2, 3, op)
    if op in {"all_gather", "reduce_scatter", "all_to_all"}:
        assert (elems, chunk, actual) == (3, 1, 6)
    else:
        assert (elems, actual) == (4, 8)


def test_nccl_rank_aggregation_uses_per_iter_max():
    size_b = 128 * 1024**2
    rank_records = {
        0: [
            {
                "op": "all_reduce",
                "size_bytes": size_b,
                "dtype": "fp16",
                "times_ms": [8.0, 10.0, 9.0],
            }
        ],
        1: [
            {
                "op": "all_reduce",
                "size_bytes": size_b,
                "dtype": "fp16",
                "times_ms": [9.0, 9.5, 11.0],
            }
        ],
    }
    agg = cb_nccl._aggregate_rank_results(rank_records, world_size=2)
    assert len(agg) == 1
    row = agg[0]
    # Per-iteration max across ranks: [9.0, 10.0, 11.0]
    assert row["min_ms"] == pytest.approx(9.0)
    assert row["p50_ms"] == pytest.approx(10.0)
    assert row["avg_ms"] == pytest.approx(10.0)
    expected_algbw = (size_b / 1e9) / (10.0 / 1000.0)
    assert row["algbw_p50_gb_s"] == pytest.approx(expected_algbw)
    # world_size=2 -> all_reduce BusBW factor = 2*(2-1)/2 = 1.0
    assert row["busbw_p50_gb_s"] == pytest.approx(expected_algbw)


def test_nccl_partial_launch_failure_reaps_workers(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with (
        patch.object(cb_nccl, "resolve_nccl_backend", return_value=("nccl", "fake")),
        patch.object(cb_nccl.subprocess, "Popen") as launch,
        pytest.raises(cd.CommBenchError, match="launch failed"),
    ):
        worker = launch.return_value
        worker.poll.return_value = None
        launch.side_effect = [worker, OSError("launch failed")]
        cb_nccl.run_nccl_benchmark([0, 1], ["all_reduce"], [1024])
    worker.terminate.assert_called_once()
    worker.wait.assert_called_once()


@pytest.mark.parametrize(
    "entry",
    ["=empty", "INVALID", "CUDA_VISIBLE_DEVICES=2,3", "CUDA_DEVICE_ORDER=PCI_BUS_ID"],
)
def test_nccl_bad_worker_env_cannot_change_gpu_selection(entry, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with (
        patch.object(cb_nccl, "resolve_nccl_backend", return_value=("nccl", "fake")),
        patch.object(
            cb_nccl.subprocess,
            "Popen",
            side_effect=AssertionError("unexpected worker launch"),
        ),
        pytest.raises(ValueError),
    ):
        cb_nccl.run_nccl_benchmark([0, 1], ["all_reduce"], [1024], extra_envs=[entry])


def test_resolve_nccl_backend_selection():
    with patch.object(
        cb_nccl,
        "discover_nccl_library",
        return_value={
            "available": True,
            "path": "/lib64/libnccl.so.2",
            "version": "2.30.4",
            "version_code": 23004,
        },
    ):
        assert cb_nccl.resolve_nccl_backend("auto") == ("nccl", "/lib64/libnccl.so.2")

    with (
        patch.object(
            cb_nccl,
            "discover_nccl_library",
            return_value={
                "available": False,
                "path": None,
                "version": None,
                "version_code": None,
            },
        ),
        patch("importlib.util.find_spec", return_value=object()),
    ):
        assert cb_nccl.resolve_nccl_backend("auto") == ("torch", None)
        with pytest.raises(cd.CommBenchError, match="Native libnccl"):
            cb_nccl.resolve_nccl_backend("nccl")

    with (
        patch.object(
            cb_nccl,
            "discover_nccl_library",
            return_value={
                "available": False,
                "path": None,
                "version": None,
                "version_code": None,
            },
        ),
        patch("importlib.util.find_spec", return_value=None),
    ):
        with pytest.raises(cd.CommBenchError, match="Neither native libnccl"):
            cb_nccl.resolve_nccl_backend("auto")


# =========================
# Suite diagnosis & CLI tests
# =========================
@pytest.mark.parametrize("cmd", ["p2p", "suite"])
def test_cli_single_gpu_host_transfers(cmd, capsys):
    lib = FakeCudaLib(count=1)
    env = {
        "warnings": [],
        "visible_gpu_count": 1,
        "topology": {"cuda_ids": [0], "links": {}, "islands": []},
    }
    with (
        patch.object(cd, "CudaDriver", return_value=cd.CudaDriver(lib)),
        patch.object(cb_topo, "collect_environment_info", return_value=env),
    ):
        rc = aib_main(
            [
                "gpu-comm",
                cmd,
                "--h2d",
                "--sizes",
                "1K,2K",
                "--warmup",
                "1",
                "--iters",
                "21",
                "--json",
            ]
        )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)["p2p"]
    assert report["records"] == []
    assert [(r["direction"], r["size_bytes"]) for r in report["h2d_d2h"]] == [
        ("H2D", 1024),
        ("D2H", 1024),
        ("H2D", 2048),
        ("D2H", 2048),
    ]
    assert lib.htod_calls == lib.dtoh_calls == 44


@pytest.mark.parametrize(
    "args", [["--gpus", "0"], ["--pairs", ""], ["--pairs", "0:1", "--gpus", "0"]]
)
def test_cli_rejects_empty_or_conflicting_gpu_selection(args, capsys):
    with (
        patch.object(cd, "CudaDriver", return_value=cd.CudaDriver(FakeCudaLib())),
        patch.object(
            cb_topo,
            "collect_environment_info",
            return_value={"warnings": [], "topology": {"links": {}}},
        ),
    ):
        assert aib_main(["comm-bench", "p2p", *args]) == 1
    assert "comm-bench:" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["nan", "inf", "0"])
def test_cli_rejects_invalid_timeout(value):
    with (
        patch.object(
            cd, "CudaDriver", side_effect=AssertionError("unexpected CUDA init")
        ),
        pytest.raises(SystemExit) as exc,
    ):
        cb_cli.main(["nccl", "--timeout", value])
    assert exc.value.code == 2


def test_cli_output_io_error(tmp_path, capsys):
    with patch.object(cb_topo, "collect_environment_info", return_value={}):
        assert cb_cli.main(["info", "-o", str(tmp_path)]) == 1
    assert str(tmp_path) in capsys.readouterr().err


def test_suite_keeps_nccl_results_after_p2p_failure(capsys):
    env = {
        "warnings": [],
        "visible_gpu_count": 2,
        "topology": {"cuda_ids": [0, 1], "links": {}, "islands": []},
    }
    with (
        patch.object(cd, "CudaDriver"),
        patch.object(cb_topo, "collect_environment_info", return_value=env),
        patch.object(
            cb_p2p, "run_p2p_benchmark", side_effect=cd.CommBenchError("P2P error")
        ),
        patch.object(cb_nccl, "run_nccl_benchmark", return_value={"records": []}),
    ):
        assert cb_cli.main(["suite", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["p2p_error"] == "P2P error"
    assert payload["nccl_groups"][0]["result"] == {"records": []}


def test_suite_summary_dual_numa_recommendation():
    env = {
        "visible_gpu_count": 8,
        "warnings": [],
        "topology": {
            "islands": [
                {"id": 0, "label": "NUMA 0", "gpus": [0, 1, 2, 3]},
                {"id": 1, "label": "NUMA 1", "gpus": [4, 5, 6, 7]},
            ]
        },
    }

    def _run(name, role, gpus, link, small_ms, large_bw):
        return {
            "name": name,
            "role": role,
            "gpus": gpus,
            "link": link,
            "ops": ["all_reduce"],
            "result": {
                "records": [
                    {
                        "op": "all_reduce",
                        "size_bytes": 64 * 1024,
                        "size_label": "64 KiB",
                        "p50_ms": small_ms,
                        "busbw_p50_gb_s": 5.0,
                        "busbw_peak_gb_s": 5.5,
                    },
                    {
                        "op": "all_reduce",
                        "size_bytes": 128 * 1024**2,
                        "size_label": "128 MiB",
                        "p50_ms": 10.0,
                        "busbw_p50_gb_s": large_bw,
                        "busbw_peak_gb_s": large_bw + 0.5,
                    },
                ]
            },
        }

    nccl_runs = [
        _run("Best 2-GPU (PIX)", "best_pair", [0, 1], "PIX", 0.015, 22.0),
        _run("Cross-NUMA 2-GPU (SYS)", "cross_numa_pair", [0, 4], "SYS", 0.040, 12.0),
        _run(
            "Intra-NUMA 0 4-GPU", "intra_numa_group", [0, 1, 2, 3], "INTRA", 0.019, 21.5
        ),
        _run("All 8-GPU", "all_gpus", list(range(8)), "MIXED/SYS", 0.055, 13.0),
    ]
    summary = cb_report.build_suite_summary(env, None, nccl_runs)
    messages = "\n".join(f["message"] for f in summary["findings"])
    assert "Cross-NUMA" in messages
    assert "2x TP=4" in messages
    assert "[0,1,2,3] & [4,5,6,7]" in messages

    nccl_runs[2]["error"] = "timeout"
    summary = cb_report.build_suite_summary(env, None, nccl_runs)
    assert not any("TP=4" in item["message"] for item in summary["findings"])


def test_cli_info_json_and_file_output(tmp_path, capsys):
    fake_env = {
        "cuda_driver_api_version": "12.8",
        "cuda_error": None,
        "visible_gpu_count": 2,
        "gpus": [],
        "shm": {
            "path": "/dev/shm",
            "available": True,
            "total_bytes": 16 * 1024**3,
            "used_bytes": 0,
            "free_bytes": 16 * 1024**3,
            "low_warning": False,
        },
        "rdma_devices": [],
        "nccl_library": {
            "available": True,
            "path": "libnccl.so.2",
            "version": "2.30.4",
            "version_code": 23004,
        },
        "torch_available": False,
        "env": {},
        "topology": {
            "cuda_ids": [0, 1],
            "links": {"0": {"0": "X", "1": "PIX"}, "1": {"0": "PIX", "1": "X"}},
            "islands": [{"id": 0, "label": "NUMA 0", "gpus": [0, 1]}],
            "raw": "",
            "error": None,
        },
        "p2p_matrix": {"0": {"0": True, "1": True}, "1": {"0": True, "1": True}},
        "p2p_native_atomics": False,
        "warnings": [],
    }
    out_file = tmp_path / "info.json"
    with patch.object(cb_topo, "collect_environment_info", return_value=fake_env):
        rc = aib_main(["comm-bench", "info", "--json", "-o", str(out_file)])
    assert rc == 0
    stdout_data = json.loads(capsys.readouterr().out)
    assert stdout_data["visible_gpu_count"] == 2
    assert json.loads(out_file.read_text(encoding="utf-8")) == stdout_data


def test_cli_alias_and_stdlib_help():
    script = """
import sys
BLOCKED = {'torch', 'numpy', 'aiohttp', 'transformers', 'datasets'}
class BlockHeavy:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in BLOCKED:
            raise AssertionError('unexpected heavy import: ' + fullname)
sys.meta_path.insert(0, BlockHeavy())
from ai_infra_bench.cli import main
for args in (
    ['comm-bench', '--help'],
    ['gpu-comm', '--help'],
    ['comm-bench', 'info', '--help'],
    ['comm-bench', 'p2p', '--help'],
    ['comm-bench', 'nccl', '--help'],
    ['comm-bench', 'suite', '--help'],
):
    try:
        main(args)
    except SystemExit as exc:
        assert exc.code == 0, (args, exc.code)
"""
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
