"""GPU status, /dev/shm, PCIe link, and nvidia-smi topo -m parsing helpers."""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from typing import Any

from ai_infra_bench.comm_bench.cuda_driver import (
    CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED,
    CommBenchError,
    CudaDriver,
    normalize_pci_bus_id,
)

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")
SIZE_SPEC_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?)\s*(b|k|kb|kib|m|mb|mib|g|gb|gib)?\s*$", re.IGNORECASE
)

BUSY_UTIL_THRESHOLD_PCT = 5
BUSY_MEM_THRESHOLD_MIB = 2000
MIN_RECOMMENDED_SHM_BYTES = 1024**3  # 1 GiB

# Higher rank = faster physical interconnect.
LINK_RANK_BASE = {
    "X": 1000,
    "PIX": 50,
    "PXB": 40,
    "PHB": 30,
    "NODE": 20,
    "SYS": 10,
}


def link_rank(link: str) -> int:
    """Return a sortable rank where higher values mean faster interconnects."""
    token = link.strip().upper()
    if token.startswith("NV"):
        suffix = token[2:]
        return 100 + (int(suffix) if suffix.isdigit() else 1)
    return LINK_RANK_BASE.get(token, 0)


def is_intra_numa_link(link: str) -> bool:
    token = link.strip().upper()
    return token.startswith("NV") or token in {"PIX", "PXB", "PHB", "NODE"}


def parse_size_bytes(spec: str) -> int:
    """Parse human sizes ('64K', '2M', '128MiB', '1G') or bare MiB numbers ('2', '128')."""
    match = SIZE_SPEC_RE.match(spec)
    if not match:
        raise ValueError(
            f"Invalid size {spec!r}; use e.g. 64K, 2M, 128M, 1G or MiB integer like 128"
        )
    value = float(match.group(1))
    unit = (match.group(2) or "m").lower()
    multipliers = {
        "b": 1,
        "k": 1024,
        "kb": 1024,
        "kib": 1024,
        "m": 1024**2,
        "mb": 1024**2,
        "mib": 1024**2,
        "g": 1024**3,
        "gb": 1024**3,
        "gib": 1024**3,
    }
    nbytes = int(round(value * multipliers[unit]))
    if nbytes <= 0:
        raise ValueError(f"Size must be positive, got {spec!r}")
    return nbytes


def parse_sizes_list(raw: str) -> list[int]:
    items = [part.strip() for part in raw.split(",") if part.strip()]
    if not items:
        raise ValueError("Sizes list must not be empty")
    return [parse_size_bytes(part) for part in items]


def format_size(nbytes: int) -> str:
    if nbytes >= 1024**3 and nbytes % (1024**3) == 0:
        return f"{nbytes // (1024**3)} GiB"
    if nbytes >= 1024**2 and nbytes % (1024**2) == 0:
        return f"{nbytes // (1024**2)} MiB"
    if nbytes >= 1024 and nbytes % 1024 == 0:
        return f"{nbytes // 1024} KiB"
    if nbytes >= 1024**2:
        return f"{nbytes / (1024**2):.2f} MiB"
    if nbytes >= 1024:
        return f"{nbytes / 1024:.1f} KiB"
    return f"{nbytes} B"


@dataclass
class GpuStatus:
    cuda_index: int | None
    physical_index: int
    name: str
    pci_bus_id: str
    util_pct: int | None
    mem_used_mib: int | None
    mem_total_mib: int | None
    temp_c: int | None
    pcie_gen_current: int | None
    pcie_gen_max: int | None
    pcie_width_current: int | None
    pcie_width_max: int | None
    numa_node: int | None = None
    cpu_affinity: str | None = None

    @property
    def mem_free_mib(self) -> int | None:
        if self.mem_total_mib is None or self.mem_used_mib is None:
            return None
        return max(0, self.mem_total_mib - self.mem_used_mib)

    @property
    def is_busy(self) -> bool:
        return (
            self.util_pct is not None and self.util_pct > BUSY_UTIL_THRESHOLD_PCT
        ) or (
            self.mem_used_mib is not None and self.mem_used_mib > BUSY_MEM_THRESHOLD_MIB
        )

    @property
    def pcie_width_degraded(self) -> bool:
        return (
            self.pcie_width_current is not None
            and self.pcie_width_max is not None
            and self.pcie_width_current < self.pcie_width_max
        )


def _safe_int(value: str) -> int | None:
    cleaned = value.strip()
    if not cleaned or cleaned.upper() in {"N/A", "[N/A]", "[NOT SUPPORTED]"}:
        return None
    try:
        return int(float(cleaned))
    except ValueError:
        return None


def _run_cmd(cmd: list[str], timeout: float = 10.0) -> tuple[bool, str]:
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            timeout=timeout,
        )
        return True, res.stdout
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)


def query_nvidia_smi_gpus() -> list[GpuStatus]:
    ok, out = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu="
            "index,name,pci.bus_id,utilization.gpu,memory.used,memory.total,"
            "temperature.gpu,pcie.link.gen.current,pcie.link.gen.max,"
            "pcie.link.width.current,pcie.link.width.max",
            "--format=csv,noheader,nounits",
        ]
    )
    if not ok:
        return []
    gpus: list[GpuStatus] = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 11:
            continue
        phys = _safe_int(parts[0])
        if phys is None:
            continue
        gpus.append(
            GpuStatus(
                cuda_index=None,
                physical_index=phys,
                name=parts[1],
                pci_bus_id=normalize_pci_bus_id(parts[2]),
                util_pct=_safe_int(parts[3]),
                mem_used_mib=_safe_int(parts[4]),
                mem_total_mib=_safe_int(parts[5]),
                temp_c=_safe_int(parts[6]),
                pcie_gen_current=_safe_int(parts[7]),
                pcie_gen_max=_safe_int(parts[8]),
                pcie_width_current=_safe_int(parts[9]),
                pcie_width_max=_safe_int(parts[10]),
            )
        )
    return gpus


def parse_topo_matrix(raw_output: str) -> dict[str, Any]:
    """Parse `nvidia-smi topo -m` into GPU link map, NUMA affinity, and CPU affinity."""
    cleaned = ANSI_ESCAPE_RE.sub("", raw_output)
    lines = cleaned.splitlines()

    header_tokens: list[str] = []
    header_line_idx = -1
    gpu_col_indices: dict[int, int] = {}
    cpu_col_idx: int | None = None
    numa_col_idx: int | None = None

    for line_idx, line in enumerate(lines):
        if "GPU0" in line and "\t" in line:
            header_tokens = [c.strip() for c in line.split("\t") if c.strip()]
        elif re.match(r"^\s*GPU\d+\s+GPU\d+", line):
            header_tokens = re.split(r"\s{2,}|\t", line.strip())
        if header_tokens:
            header_line_idx = line_idx
            for idx, col in enumerate(header_tokens):
                m = re.fullmatch(r"GPU(\d+)", col)
                if m:
                    gpu_col_indices[int(m.group(1))] = idx
                elif col.lower() == "cpu affinity":
                    cpu_col_idx = idx
                elif col.lower() == "numa affinity":
                    numa_col_idx = idx
            break

    links: dict[int, dict[int, str]] = {}
    cpu_affinity: dict[int, str] = {}
    numa_affinity: dict[int, int | None] = {}
    gpu_ids: list[int] = []

    for line in lines[header_line_idx + 1 :]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("Legend:"):
            break
        if "\t" in line:
            cells = [c.strip() for c in line.split("\t") if c.strip()]
        else:
            cells = stripped.split()
        if not cells:
            continue
        m = re.fullmatch(r"GPU(\d+)", cells[0])
        if not m:
            continue
        row_gid = int(m.group(1))
        gpu_ids.append(row_gid)
        values = cells[1:]
        row_links: dict[int, str] = {}
        if gpu_col_indices:
            for col_gid, col_idx in gpu_col_indices.items():
                if col_idx < len(values):
                    row_links[col_gid] = values[col_idx]
        else:
            for idx, val in enumerate(values):
                row_links[idx] = val
        links[row_gid] = row_links

        if cpu_col_idx is not None and cpu_col_idx < len(values):
            val = values[cpu_col_idx]
            if val.upper() != "N/A":
                cpu_affinity[row_gid] = val
        if numa_col_idx is not None and numa_col_idx < len(values):
            numa_affinity[row_gid] = _safe_int(values[numa_col_idx])

    return {
        "gpu_ids": gpu_ids,
        "links": links,
        "cpu_affinity": cpu_affinity,
        "numa_affinity": numa_affinity,
        "raw": cleaned.strip(),
    }


def query_topology() -> dict[str, Any]:
    ok, out = _run_cmd(["nvidia-smi", "topo", "-m"])
    if not ok:
        return {
            "gpu_ids": [],
            "links": {},
            "cpu_affinity": {},
            "numa_affinity": {},
            "raw": "",
            "error": out,
        }
    return parse_topo_matrix(out)


def query_shm_info(path: str = "/dev/shm") -> dict[str, Any]:
    try:
        usage = shutil.disk_usage(path)
    except OSError as exc:
        return {"path": path, "available": False, "error": str(exc)}
    return {
        "path": path,
        "available": True,
        "total_bytes": usage.total,
        "used_bytes": usage.used,
        "free_bytes": usage.free,
        "low_warning": usage.total < MIN_RECOMMENDED_SHM_BYTES,
    }


def query_rdma_devices() -> list[str]:
    ib_dir = "/sys/class/infiniband"
    if not os.path.isdir(ib_dir):
        return []
    try:
        return sorted(os.listdir(ib_dir))
    except OSError:
        return []


def infer_locality_islands(
    cuda_ids: list[int],
    cuda_links: dict[int, dict[int, str]],
    numa_by_cuda: dict[int, int | None],
) -> list[dict[str, Any]]:
    """Group visible CUDA devices by NUMA node (or non-SYS connected components)."""
    if not cuda_ids:
        return []

    have_numa = all(numa_by_cuda.get(g) is not None for g in cuda_ids)
    if have_numa:
        groups: dict[int, list[int]] = {}
        for gid in cuda_ids:
            nid = numa_by_cuda[gid]
            assert nid is not None
            groups.setdefault(nid, []).append(gid)
        return [
            {"id": nid, "label": f"NUMA {nid}", "gpus": gids}
            for nid, gids in sorted(groups.items())
        ]

    # Fallback: connected components under intra-NUMA links (non-SYS).
    visited: set[int] = set()
    islands: list[dict[str, Any]] = []
    for start in cuda_ids:
        if start in visited:
            continue
        comp: list[int] = []
        stack = [start]
        visited.add(start)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in cuda_ids:
                if nxt in visited:
                    continue
                rel = cuda_links.get(cur, {}).get(nxt, "")
                if is_intra_numa_link(rel):
                    visited.add(nxt)
                    stack.append(nxt)
        comp.sort()
        idx = len(islands)
        islands.append({"id": idx, "label": f"Island {idx}", "gpus": comp})
    return islands


def select_representative_pairs(
    cuda_ids: list[int],
    cuda_links: dict[int, dict[int, str]],
) -> list[dict[str, Any]]:
    """Pick representative GPU pairs covering best intra-link, mid intra-link, and SYS."""
    if len(cuda_ids) < 2:
        return []

    candidates: list[tuple[int, int, str, int]] = []
    for i_idx, src in enumerate(cuda_ids):
        for dst in cuda_ids[i_idx + 1 :]:
            rel = cuda_links.get(src, {}).get(dst, "N/A")
            candidates.append((src, dst, rel, link_rank(rel)))

    if not candidates:
        return []

    selected: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, int]] = set()

    def _add(src: int, dst: int, rel: str, role: str) -> None:
        if (src, dst) in seen_pairs:
            return
        seen_pairs.add((src, dst))
        selected.append({"src": src, "dst": dst, "link": rel, "role": role})

    # 1. Fastest pair (NV# > PIX > PXB > PHB > NODE > SYS)
    best = max(candidates, key=lambda item: (item[3], -item[0], -item[1]))
    _add(best[0], best[1], best[2], "best_intra")

    # 2. Distinct slower intra-NUMA tier if present (e.g. PXB when best is PIX)
    intra_others = [
        c
        for c in candidates
        if is_intra_numa_link(c[2]) and c[2] != best[2] and c[3] < best[3]
    ]
    if intra_others:
        mid = min(intra_others, key=lambda item: (item[3], item[0], item[1]))
        _add(mid[0], mid[1], mid[2], "intra_other")

    # 3. Cross-NUMA (SYS) pair if present
    sys_pairs = [c for c in candidates if c[2].upper() == "SYS"]
    if sys_pairs:
        sp = min(sys_pairs, key=lambda item: (item[0], item[1]))
        _add(sp[0], sp[1], sp[2], "cross_numa")

    return selected


def select_suite_nccl_groups(
    cuda_ids: list[int],
    cuda_links: dict[int, dict[int, str]],
    islands: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Choose topology-aware NCCL comparison groups for `aib comm-bench suite`."""
    n = len(cuda_ids)
    if n < 2:
        return []

    pairs = select_representative_pairs(cuda_ids, cuda_links)
    groups: list[dict[str, Any]] = []
    seen_sets: set[tuple[int, ...]] = set()

    def _add(gpus: list[int], name: str, link_desc: str, role: str) -> None:
        key = tuple(gpus)
        if len(key) < 2 or key in seen_sets:
            return
        seen_sets.add(key)
        groups.append(
            {
                "name": name,
                "role": role,
                "gpus": list(gpus),
                "link": link_desc,
            }
        )

    best_pair = next((p for p in pairs if p["role"] == "best_intra"), None)
    if best_pair:
        _add(
            [best_pair["src"], best_pair["dst"]],
            f"Best 2-GPU ({best_pair['link']})",
            best_pair["link"],
            "best_pair",
        )

    sys_pair = next((p for p in pairs if p["role"] == "cross_numa"), None)
    if sys_pair:
        _add(
            [sys_pair["src"], sys_pair["dst"]],
            f"Cross-NUMA 2-GPU ({sys_pair['link']})",
            sys_pair["link"],
            "cross_numa_pair",
        )

    # Largest single-NUMA / locality island (e.g., 4 GPUs on an 8-GPU dual-NUMA host).
    if islands:
        largest = max(islands, key=lambda isl: len(isl["gpus"]))
        if 4 <= len(largest["gpus"]) < n:
            _add(
                largest["gpus"],
                f"Intra-{largest['label']} {len(largest['gpus'])}-GPU",
                "INTRA",
                "intra_numa_group",
            )

    # On single-island 8-GPU NVLink systems, add a 4-GPU midpoint for TP=2/4/8 scaling.
    if n >= 8 and not any(g["role"] == "intra_numa_group" for g in groups):
        _add(cuda_ids[:4], "Half-node 4-GPU", "INTRA", "half_node_group")

    if n > 2:
        all_link = "MIXED/SYS" if sys_pair else "INTRA"
        _add(cuda_ids, f"All {n}-GPU", all_link, "all_gpus")

    return groups


def collect_environment_info(driver: CudaDriver | None = None) -> dict[str, Any]:
    """Collect full read-only GPU status, /dev/shm, topology, P2P, and runtime info."""
    from ai_infra_bench.comm_bench.nccl import discover_nccl_library

    own_driver = driver is None
    cuda_error: str | None = None
    driver_version: str | None = None
    cuda_devices = []
    if own_driver:
        try:
            driver = CudaDriver()
        except CommBenchError as exc:
            cuda_error = str(exc)
            driver = None

    if driver is not None:
        driver_version = driver.driver_version()
        count = driver.device_count()
        cuda_devices = [driver.device_info(i) for i in range(count)]

    smi_gpus = query_nvidia_smi_gpus()
    topo = query_topology()

    smi_by_bus = {g.pci_bus_id: g for g in smi_gpus}
    visible_gpus: list[GpuStatus] = []

    if cuda_devices:
        for dev in cuda_devices:
            matched = smi_by_bus.get(dev.pci_bus_id)
            if matched is not None:
                status = GpuStatus(
                    cuda_index=dev.cuda_index,
                    physical_index=matched.physical_index,
                    name=matched.name,
                    pci_bus_id=dev.pci_bus_id,
                    util_pct=matched.util_pct,
                    mem_used_mib=matched.mem_used_mib,
                    mem_total_mib=matched.mem_total_mib,
                    temp_c=matched.temp_c,
                    pcie_gen_current=matched.pcie_gen_current,
                    pcie_gen_max=matched.pcie_gen_max,
                    pcie_width_current=matched.pcie_width_current,
                    pcie_width_max=matched.pcie_width_max,
                    numa_node=topo["numa_affinity"].get(matched.physical_index),
                    cpu_affinity=topo["cpu_affinity"].get(matched.physical_index),
                )
            else:
                status = GpuStatus(
                    cuda_index=dev.cuda_index,
                    physical_index=dev.cuda_index,
                    name=dev.name,
                    pci_bus_id=dev.pci_bus_id,
                    util_pct=None,
                    mem_used_mib=None,
                    mem_total_mib=dev.total_memory_bytes // (1024**2),
                    temp_c=None,
                    pcie_gen_current=None,
                    pcie_gen_max=None,
                    pcie_width_current=None,
                    pcie_width_max=None,
                    numa_node=topo["numa_affinity"].get(dev.cuda_index),
                    cpu_affinity=topo["cpu_affinity"].get(dev.cuda_index),
                )
            visible_gpus.append(status)
    else:
        for g in smi_gpus:
            g.numa_node = topo["numa_affinity"].get(g.physical_index)
            g.cpu_affinity = topo["cpu_affinity"].get(g.physical_index)
            visible_gpus.append(g)

    # Map topology links from physical nvidia-smi GPU IDs to visible CUDA ordinals.
    cuda_ids = [
        g.cuda_index if g.cuda_index is not None else g.physical_index
        for g in visible_gpus
    ]
    phys_by_cuda = {
        (
            g.cuda_index if g.cuda_index is not None else g.physical_index
        ): g.physical_index
        for g in visible_gpus
    }
    numa_by_cuda = {
        (g.cuda_index if g.cuda_index is not None else g.physical_index): g.numa_node
        for g in visible_gpus
    }
    cuda_links: dict[int, dict[int, str]] = {}
    for ci in cuda_ids:
        pi = phys_by_cuda[ci]
        row: dict[int, str] = {}
        for cj in cuda_ids:
            pj = phys_by_cuda[cj]
            if ci == cj:
                row[cj] = "X"
            else:
                row[cj] = topo["links"].get(pi, {}).get(pj, "N/A")
        cuda_links[ci] = row

    # Query CUDA Driver P2P access matrix without creating contexts or allocating VRAM.
    p2p_matrix: dict[int, dict[int, bool]] = {}
    p2p_atomic_any = False
    if driver is not None and cuda_devices:
        for i in range(len(cuda_devices)):
            p2p_matrix[i] = {}
            for j in range(len(cuda_devices)):
                if i == j:
                    p2p_matrix[i][j] = True
                else:
                    can = driver.can_access_peer(i, j)
                    p2p_matrix[i][j] = can
                    if can and not p2p_atomic_any:
                        atomic = driver.p2p_attribute(
                            CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED, i, j
                        )
                        if atomic:
                            p2p_atomic_any = True

    islands = infer_locality_islands(cuda_ids, cuda_links, numa_by_cuda)
    nccl_info = discover_nccl_library()
    torch_available = importlib.util.find_spec("torch") is not None

    nccl_env = {
        k: v
        for k, v in sorted(os.environ.items())
        if k.startswith("NCCL_") or k in {"CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS"}
    }

    shm = query_shm_info()
    rdma_devices = query_rdma_devices()

    warnings: list[str] = []
    busy_gpus = [g for g in visible_gpus if g.is_busy]
    if busy_gpus:
        busy_desc = ", ".join(
            f"GPU{g.cuda_index if g.cuda_index is not None else g.physical_index}"
            f"(util={g.util_pct}%, mem={g.mem_used_mib}/{g.mem_total_mib} MiB)"
            for g in busy_gpus
        )
        warnings.append(
            f"Busy GPU(s) detected: {busy_desc}. Focus on Min/P50 latency or re-test when idle."
        )
    if shm.get("low_warning"):
        warnings.append(
            f"/dev/shm is {shm['total_bytes'] / (1024**3):.2f} GiB (< 1 GiB); "
            "NCCL SHM/cross-NUMA collectives may fail. Increase container --shm-size (>= 16g)."
        )
    degraded_pcie = [g for g in visible_gpus if g.pcie_width_degraded]
    if degraded_pcie:
        desc = ", ".join(
            f"GPU{g.cuda_index if g.cuda_index is not None else g.physical_index}"
            f"(x{g.pcie_width_current} < max x{g.pcie_width_max})"
            for g in degraded_pcie
        )
        warnings.append(f"PCIe link width degraded on {desc}; inspect riser/slot/BIOS.")

    # Warn if intra-NUMA GPUs cannot access peer (common PCIe ACS issue).
    if p2p_matrix:
        blocked_intra = []
        for i_idx, ci in enumerate(cuda_ids):
            for cj in cuda_ids[i_idx + 1 :]:
                rel = cuda_links.get(ci, {}).get(cj, "")
                if is_intra_numa_link(rel) and not p2p_matrix.get(ci, {}).get(cj, True):
                    blocked_intra.append(f"GPU{ci}<->GPU{cj}({rel})")
        if blocked_intra:
            sample = ", ".join(blocked_intra[:4])
            suffix = (
                f" (+{len(blocked_intra) - 4} more)" if len(blocked_intra) > 4 else ""
            )
            warnings.append(
                f"Direct CUDA P2P disabled on intra-NUMA link(s): {sample}{suffix}. "
                "Check PCIe ACS settings in BIOS/OS."
            )

    return {
        "cuda_driver_api_version": driver_version,
        "cuda_error": cuda_error,
        "visible_gpu_count": len(visible_gpus),
        "gpus": [
            {
                **asdict(g),
                "mem_free_mib": g.mem_free_mib,
                "is_busy": g.is_busy,
                "pcie_width_degraded": g.pcie_width_degraded,
            }
            for g in visible_gpus
        ],
        "shm": shm,
        "rdma_devices": rdma_devices,
        "nccl_library": nccl_info,
        "torch_available": torch_available,
        "env": nccl_env,
        "topology": {
            "cuda_ids": cuda_ids,
            "links": {
                str(k): {str(k2): v2 for k2, v2 in v.items()}
                for k, v in cuda_links.items()
            },
            "islands": islands,
            "raw": topo.get("raw", ""),
            "error": topo.get("error"),
        },
        "p2p_matrix": {
            str(k): {str(k2): v2 for k2, v2 in v.items()} for k, v in p2p_matrix.items()
        },
        "p2p_native_atomics": p2p_atomic_any,
        "warnings": warnings,
    }
