"""Terminal tables, matrix views, and suite deployment diagnosis for comm-bench."""

from __future__ import annotations

import sys
from typing import Any

from ai_infra_bench.utils.color import Color, colorize, use_color
from ai_infra_bench.utils.table import print_table


def _heading(text: str) -> str:
    return colorize(text, Color.LIGHT_CYAN) if use_color(sys.stdout) else text


def _warn_text(text: str) -> str:
    return colorize(text, Color.LIGHT_YELLOW) if use_color(sys.stdout) else text


def _ok_text(text: str) -> str:
    return colorize(text, Color.LIGHT_GREEN) if use_color(sys.stdout) else text


def _fmt_ms(ms: float) -> str:
    if ms < 0.1:
        return f"{ms:.4f}"
    if ms < 10.0:
        return f"{ms:.3f}"
    return f"{ms:.2f}"


def _fmt_bw(gb_s: float) -> str:
    return f"{gb_s:.2f}"


def print_warnings(warnings: list[str]) -> None:
    if not warnings:
        return
    print(_warn_text("Warnings:"))
    for item in warnings:
        print(f"  - {item}")
    print()


def print_info_report(env: dict[str, Any]) -> None:
    print(_heading("GPU Communication Environment & Topology"))

    shm = env.get("shm", {})
    if shm.get("available"):
        gib = 1024**3
        shm_str = (
            f"{shm['free_bytes'] / gib:.2f} / {shm['total_bytes'] / gib:.2f} GiB free"
        )
    else:
        shm_str = "N/A"

    nccl = env.get("nccl_library", {})
    nccl_str = (
        f"{nccl.get('version') or 'unknown'} ({nccl.get('path')})"
        if nccl.get("available")
        else "not found"
    )
    torch_str = "yes" if env.get("torch_available") else "no"
    driver_str = env.get("cuda_driver_api_version") or "N/A"
    rdma = env.get("rdma_devices") or []
    rdma_str = ", ".join(rdma) if rdma else "none"

    print(
        f"  CUDA Driver API : {driver_str}  |  Visible GPUs: {env.get('visible_gpu_count', 0)}"
    )
    print(f"  /dev/shm        : {shm_str}")
    print(f"  Native libnccl  : {nccl_str}  |  PyTorch: {torch_str}")
    print(f"  RDMA / IB devs  : {rdma_str}")

    islands = env.get("topology", {}).get("islands", [])
    if islands:
        island_str = "  |  ".join(
            f"{isl['label']}: [{','.join(str(g) for g in isl['gpus'])}]"
            for isl in islands
        )
        print(f"  Locality groups : {island_str}")

    active_env = env.get("env") or {}
    if active_env:
        env_pairs = " ".join(f"{k}={v}" for k, v in active_env.items())
        print(f"  Active env      : {env_pairs}")

    gpus = env.get("gpus") or []
    if gpus:
        rows = [
            [
                "GPU",
                "Phys",
                "Name",
                "Util",
                "VRAM (Used/Total)",
                "Temp",
                "PCIe (Cur/Max)",
                "NUMA",
                "State",
            ]
        ]
        for g in gpus:
            cid = (
                g["cuda_index"] if g["cuda_index"] is not None else g["physical_index"]
            )
            util = f"{g['util_pct']}%" if g["util_pct"] is not None else "N/A"
            if g["mem_used_mib"] is not None and g["mem_total_mib"] is not None:
                vram = f"{g['mem_used_mib']}/{g['mem_total_mib']} MiB"
            elif g["mem_total_mib"] is not None:
                vram = f"N/A/{g['mem_total_mib']} MiB"
            else:
                vram = "N/A"
            temp = f"{g['temp_c']}C" if g["temp_c"] is not None else "N/A"
            if g["pcie_width_current"] is not None and g["pcie_width_max"] is not None:
                cur_gen = (
                    f"G{g['pcie_gen_current']}"
                    if g["pcie_gen_current"] is not None
                    else "?"
                )
                max_gen = (
                    f"G{g['pcie_gen_max']}" if g["pcie_gen_max"] is not None else "?"
                )
                pcie = f"{cur_gen} x{g['pcie_width_current']} / {max_gen} x{g['pcie_width_max']}"
            else:
                pcie = "N/A"
            numa = str(g["numa_node"]) if g["numa_node"] is not None else "N/A"
            state = "BUSY" if g["is_busy"] else "IDLE"
            rows.append(
                [
                    f"GPU{cid}",
                    str(g["physical_index"]),
                    g["name"],
                    util,
                    vram,
                    temp,
                    pcie,
                    numa,
                    state,
                ]
            )
        print_table("GPU Status & PCIe Link", rows)

    topo = env.get("topology", {})
    cuda_ids = topo.get("cuda_ids") or []
    links = topo.get("links") or {}
    if cuda_ids and links:
        header = ["GPU", *[f"GPU{c}" for c in cuda_ids]]
        rows = [header]
        for ci in cuda_ids:
            row = [f"GPU{ci}"]
            for cj in cuda_ids:
                row.append(links.get(str(ci), {}).get(str(cj), "N/A"))
            rows.append(row)
        print_table("Topology Matrix", rows)
        print("  Link rank: NV# > PIX > PXB > PHB > NODE > SYS")

    p2p_matrix = env.get("p2p_matrix") or {}
    if cuda_ids and p2p_matrix:
        header = ["GPU", *[f"GPU{c}" for c in cuda_ids]]
        rows = [header]
        for ci in cuda_ids:
            row = [f"GPU{ci}"]
            for cj in cuda_ids:
                if ci == cj:
                    row.append("X")
                else:
                    ok = p2p_matrix.get(str(ci), {}).get(str(cj))
                    row.append("Y" if ok else "N")
            rows.append(row)
        atomics = "supported" if env.get("p2p_native_atomics") else "not reported"
        print_table("CUDA P2P Matrix", rows)
        print(f"  CUDA Driver P2P access (Y/N); native atomics: {atomics}\n")

    print_warnings(env.get("warnings") or [])


def print_p2p_report(result: dict[str, Any], show_matrix: bool = False) -> None:
    records = result.get("records") or []
    if records:
        rows = [
            [
                "Pair",
                "Link",
                "Mode",
                "P2P",
                "Size",
                "Min (ms)",
                "P50 (ms)",
                "P95 (ms)",
                "Avg (ms)",
                "P50 BW (GB/s)",
                "Peak BW (GB/s)",
            ]
        ]
        for r in records:
            arrow = "<->" if r["mode"] == "bidir" else "->"
            p2p_flag = "ON" if r["p2p_active"] else "OFF"
            rows.append(
                [
                    f"GPU{r['src']} {arrow} GPU{r['dst']}",
                    r["link"],
                    r["mode"],
                    p2p_flag,
                    r["size_label"],
                    _fmt_ms(r["min_ms"]),
                    _fmt_ms(r["p50_ms"]),
                    _fmt_ms(r["p95_ms"]),
                    _fmt_ms(r["avg_ms"]),
                    _fmt_bw(r["bw_p50_gb_s"]),
                    _fmt_bw(r["bw_peak_gb_s"]),
                ]
            )
        title = (
            f"Direct P2P Physical Bandwidth & Latency "
            f"(iters={result['iters']}, warmup={result['warmup']})"
        )
        print_table(title, rows)

    if show_matrix and records:
        max_size = max(r["size_bytes"] for r in records)
        # Render unidirectional P50 bandwidth matrix at the largest tested size.
        uni = [
            r
            for r in records
            if r["size_bytes"] == max_size
            and r["mode"] == "unidir"
            and r["p2p_requested"]
        ]
        if not uni:
            uni = [r for r in records if r["size_bytes"] == max_size]
        gpus = sorted({r["src"] for r in uni} | {r["dst"] for r in uni})
        if len(gpus) >= 2:
            lookup = {(r["src"], r["dst"]): r["bw_p50_gb_s"] for r in uni}
            size_label = uni[0]["size_label"]
            mode_label = uni[0]["mode"]
            rows = [["Src\\Dst", *[f"GPU{g}" for g in gpus]]]
            for src in gpus:
                row = [f"GPU{src}"]
                for dst in gpus:
                    if src == dst:
                        row.append("  -  ")
                    elif (src, dst) in lookup:
                        row.append(_fmt_bw(lookup[(src, dst)]))
                    elif (dst, src) in lookup:
                        row.append(_fmt_bw(lookup[(dst, src)]))
                    else:
                        row.append("N/A")
                rows.append(row)
            print_table("P2P BW Matrix", rows)
            print(f"  Values: {mode_label} P50 GB/s at {size_label}\n")

    h2d = result.get("h2d_d2h") or []
    if h2d:
        rows = [
            [
                "GPU",
                "Dir",
                "Size",
                "Min (ms)",
                "P50 (ms)",
                "P95 (ms)",
                "P50 BW (GB/s)",
                "Peak BW (GB/s)",
            ]
        ]
        for r in h2d:
            rows.append(
                [
                    f"GPU{r['gpu']}",
                    r["direction"],
                    r["size_label"],
                    _fmt_ms(r["min_ms"]),
                    _fmt_ms(r["p50_ms"]),
                    _fmt_ms(r["p95_ms"]),
                    _fmt_bw(r["bw_p50_gb_s"]),
                    _fmt_bw(r["bw_peak_gb_s"]),
                ]
            )
        print_table("Pinned Host <-> Device PCIe DMA Bandwidth", rows)


def print_nccl_report(result: dict[str, Any], title: str | None = None) -> None:
    gpus_str = ",".join(str(g) for g in result["gpus"])
    backend_label = (
        "native libnccl" if result["backend"] == "nccl" else "torch.distributed"
    )
    heading_title = (
        title
        if title
        else (
            f"NCCL Collectives | GPUs=[{gpus_str}] (W={result['world_size']}) | "
            f"dtype={result['dtype']} | backend={backend_label} | cumem={result['cumem']}"
        )
    )
    rows = [
        [
            "Op",
            "Size",
            "Min (ms)",
            "P50 (ms)",
            "P95 (ms)",
            "Avg (ms)",
            "AlgBW P50",
            "BusBW P50",
            "BusBW Peak",
        ]
    ]
    for r in result.get("records") or []:
        rows.append(
            [
                r["op"],
                r["size_label"],
                _fmt_ms(r["min_ms"]),
                _fmt_ms(r["p50_ms"]),
                _fmt_ms(r["p95_ms"]),
                _fmt_ms(r["avg_ms"]),
                f"{_fmt_bw(r['algbw_p50_gb_s'])} GB/s",
                f"{_fmt_bw(r['busbw_p50_gb_s'])} GB/s",
                f"{_fmt_bw(r['busbw_peak_gb_s'])} GB/s",
            ]
        )
    print_table(heading_title, rows)


def build_suite_summary(
    env: dict[str, Any],
    p2p_result: dict[str, Any] | None,
    nccl_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare all suite NCCL groups and generate grounded deployment diagnostics."""
    comparison_rows: list[dict[str, Any]] = []
    # Index baseline (best_pair) BusBW & latency per op for ratio computation.
    baseline_by_op: dict[str, dict[str, float]] = {}

    for run in nccl_runs:
        if run.get("error"):
            comparison_rows.append(
                {
                    "group": run["name"],
                    "role": run["role"],
                    "gpus": run["gpus"],
                    "link": run["link"],
                    "op": ",".join(run.get("ops") or []),
                    "error": run["error"],
                }
            )
            continue

        records = run.get("result", {}).get("records") or []
        by_op: dict[str, list[dict[str, Any]]] = {}
        for rec in records:
            by_op.setdefault(rec["op"], []).append(rec)

        for op, op_recs in by_op.items():
            op_recs_sorted = sorted(op_recs, key=lambda item: item["size_bytes"])
            small = op_recs_sorted[0]
            large = op_recs_sorted[-1]
            if run["role"] == "best_pair" and op not in baseline_by_op:
                baseline_by_op[op] = {
                    "small_p50_ms": small["p50_ms"],
                    "large_busbw_p50": large["busbw_p50_gb_s"],
                    "large_busbw_peak": large["busbw_peak_gb_s"],
                }

            base = baseline_by_op.get(op)
            busbw_ratio = (
                large["busbw_p50_gb_s"] / base["large_busbw_p50"]
                if base and base["large_busbw_p50"] > 0
                else None
            )
            comparison_rows.append(
                {
                    "group": run["name"],
                    "role": run["role"],
                    "gpus": run["gpus"],
                    "link": run["link"],
                    "op": op,
                    "small_size": small["size_label"],
                    "small_p50_ms": small["p50_ms"],
                    "large_size": large["size_label"],
                    "large_p50_ms": large["p50_ms"],
                    "large_busbw_p50_gb_s": large["busbw_p50_gb_s"],
                    "large_busbw_peak_gb_s": large["busbw_peak_gb_s"],
                    "busbw_ratio_vs_best": busbw_ratio,
                }
            )

    findings: list[dict[str, str]] = []
    for warn in env.get("warnings") or []:
        findings.append({"level": "WARN", "message": warn})

    islands = env.get("topology", {}).get("islands") or []
    visible_n = env.get("visible_gpu_count", 0)

    # Analyze primary op (first op, usually all_reduce) for deployment insight.
    primary_rows = [r for r in comparison_rows if not r.get("error")]
    if primary_rows:
        primary_op = primary_rows[0]["op"]
        op_rows = [r for r in primary_rows if r["op"] == primary_op]
        best = next((r for r in op_rows if r["role"] == "best_pair"), None)
        sys_row = next((r for r in op_rows if r["role"] == "cross_numa_pair"), None)
        intra_grp = next((r for r in op_rows if r["role"] == "intra_numa_group"), None)
        all_row = next((r for r in op_rows if r["role"] == "all_gpus"), None)

        if best and sys_row and best["large_busbw_p50_gb_s"] > 0:
            ratio = sys_row["large_busbw_p50_gb_s"] / best["large_busbw_p50_gb_s"]
            drop_pct = (1.0 - ratio) * 100.0
            if drop_pct >= 25.0:
                findings.append(
                    {
                        "level": "WARN",
                        "message": (
                            f"Cross-NUMA ({sys_row['link']}) {primary_op} BusBW drops "
                            f"{drop_pct:.0f}% vs {best['group']} "
                            f"({sys_row['large_busbw_p50_gb_s']:.2f} vs "
                            f"{best['large_busbw_p50_gb_s']:.2f} GB/s at {best['large_size']})."
                        ),
                    }
                )
            else:
                findings.append(
                    {
                        "level": "OK",
                        "message": (
                            f"Cross-NUMA ({sys_row['link']}) {primary_op} BusBW holds at "
                            f"{ratio * 100:.0f}% of {best['group']} "
                            f"({sys_row['large_busbw_p50_gb_s']:.2f} vs "
                            f"{best['large_busbw_p50_gb_s']:.2f} GB/s)."
                        ),
                    }
                )

        if len(islands) >= 2 and all_row and best:
            island_sizes = [len(isl["gpus"]) for isl in islands]
            if len(set(island_sizes)) == 1 and island_sizes[0] >= 2:
                tp_intra = island_sizes[0]
                n_replicas = len(islands)
                ref = intra_grp if intra_grp else best
                if (
                    ref["large_busbw_p50_gb_s"] > 0
                    and all_row["large_busbw_p50_gb_s"]
                    < ref["large_busbw_p50_gb_s"] * 0.80
                ):
                    island_lists = " & ".join(
                        f"[{','.join(str(g) for g in isl['gpus'])}]" for isl in islands
                    )
                    findings.append(
                        {
                            "level": "TIP",
                            "message": (
                                f"For SGLang/vLLM serving: {ref['group']} achieves "
                                f"{ref['large_busbw_p50_gb_s']:.2f} GB/s vs All-{visible_n} "
                                f"{all_row['large_busbw_p50_gb_s']:.2f} GB/s "
                                f"({all_row['small_p50_ms']:.3f} ms vs {ref['small_p50_ms']:.3f} ms "
                                f"at {ref['small_size']}). Prefer {n_replicas}x TP={tp_intra} "
                                f"pinned to {island_lists} when the model fits in {tp_intra} GPUs."
                            ),
                        }
                    )
                else:
                    findings.append(
                        {
                            "level": "OK",
                            "message": (
                                f"Full-node All-{visible_n} {primary_op} BusBW "
                                f"({all_row['large_busbw_p50_gb_s']:.2f} GB/s) stays close to "
                                f"{ref['group']} ({ref['large_busbw_p50_gb_s']:.2f} GB/s); "
                                f"TP={visible_n} scales cleanly across all GPUs."
                            ),
                        }
                    )
        elif best and all_row and best["large_busbw_p50_gb_s"] > 0:
            ratio = all_row["large_busbw_p50_gb_s"] / best["large_busbw_p50_gb_s"]
            findings.append(
                {
                    "level": "OK" if ratio >= 0.75 else "WARN",
                    "message": (
                        f"All-{visible_n} {primary_op} BusBW is {all_row['large_busbw_p50_gb_s']:.2f} "
                        f"GB/s ({ratio * 100:.0f}% of {best['group']})."
                    ),
                }
            )

    # Check P2P bidir efficiency if present.
    if p2p_result:
        recs = p2p_result.get("records") or []
        if recs:
            max_sz = max(r["size_bytes"] for r in recs)
            best_uni = max(
                (
                    r
                    for r in recs
                    if r["size_bytes"] == max_sz and r["mode"] == "unidir"
                ),
                key=lambda item: item["bw_p50_gb_s"],
                default=None,
            )
            best_bi = max(
                (r for r in recs if r["size_bytes"] == max_sz and r["mode"] == "bidir"),
                key=lambda item: item["bw_p50_gb_s"],
                default=None,
            )
            if best_uni and best_bi:
                findings.append(
                    {
                        "level": "OK",
                        "message": (
                            f"Peak direct P2P ({best_uni['size_label']}): "
                            f"unidir {best_uni['bw_p50_gb_s']:.2f} GB/s "
                            f"(GPU{best_uni['src']}->GPU{best_uni['dst']}, {best_uni['link']}), "
                            f"bidir {best_bi['bw_p50_gb_s']:.2f} GB/s "
                            f"(GPU{best_bi['src']}<->GPU{best_bi['dst']}, {best_bi['link']})."
                        ),
                    }
                )

    return {
        "comparison": comparison_rows,
        "findings": findings,
    }


def print_suite_summary(summary: dict[str, Any]) -> None:
    comp = summary.get("comparison") or []
    if comp:
        valid = [r for r in comp if not r.get("error")]
        small_hdr = f"Small P50 ({valid[0]['small_size']})" if valid else "Small P50"
        large_hdr = f"Large P50 ({valid[0]['large_size']})" if valid else "Large P50"
        rows = [
            [
                "Group",
                "GPUs",
                "Op",
                small_hdr,
                large_hdr,
                "BusBW P50",
                "BusBW Peak",
                "vs Best 2-GPU",
            ]
        ]
        for r in comp:
            gpu_str = ",".join(str(g) for g in r["gpus"])
            if r.get("error"):
                rows.append(
                    [r["group"], gpu_str, r["op"], "FAILED", "-", "-", "-", "-"]
                )
            else:
                ratio = (
                    f"{r['busbw_ratio_vs_best']:.2f}x"
                    if r["busbw_ratio_vs_best"] is not None
                    else "-"
                )
                rows.append(
                    [
                        r["group"],
                        gpu_str,
                        r["op"],
                        f"{_fmt_ms(r['small_p50_ms'])} ms",
                        f"{_fmt_ms(r['large_p50_ms'])} ms",
                        f"{_fmt_bw(r['large_busbw_p50_gb_s'])} GB/s",
                        f"{_fmt_bw(r['large_busbw_peak_gb_s'])} GB/s",
                        ratio,
                    ]
                )
        print_table("Suite Comparison Summary", rows)

    findings = summary.get("findings") or []
    if findings:
        print(_heading("Diagnosis & Deployment Notes"))
        for item in findings:
            lvl = item["level"]
            tag = (
                _warn_text(f"[{lvl}]")
                if lvl == "WARN"
                else (_ok_text(f"[{lvl}]") if lvl == "OK" else _heading(f"[{lvl}]"))
            )
            print(f"  {tag} {item['message']}")
        print()


def print_units_footer() -> None:
    print(
        "Notes: GB/s = 10^9 bytes/s (matches nccl-tests & nvbandwidth); "
        "BusBW uses official nccl-tests factors; Peak BW uses Min latency."
    )
