"""Stdlib-only CLI entry point for `aib comm-bench` (lazy imports)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

DEFAULT_SIZES = "64K,2M,128M"
DEFAULT_ITERS = 30
DEFAULT_WARMUP = 5
DEFAULT_TIMEOUT = 120.0
SUPPORTED_OPS = (
    "all_reduce",
    "all_gather",
    "reduce_scatter",
    "all_to_all",
    "broadcast",
    "reduce",
    "send_recv",
)
SUPPORTED_DTYPES = ("fp16", "bf16", "fp32", "int8")


def parse_gpu_list(spec: str, available_count: int) -> list[int]:
    """Parse 'all', '0,1,2,3', or ranges like '0-3,4-7' into deduplicated GPU ordinals."""
    cleaned = spec.strip().lower()
    if cleaned == "all":
        return list(range(available_count))
    result: list[int] = []
    seen: set[int] = set()
    for part in cleaned.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ValueError(f"Invalid GPU range {part!r}: start > end")
            indices = range(lo, hi + 1)
        else:
            indices = [int(part)]
        for idx in indices:
            if not 0 <= idx < available_count:
                raise ValueError(
                    f"GPU index {idx} out of range; visible CUDA devices: 0..{available_count - 1}"
                )
            if idx not in seen:
                seen.add(idx)
                result.append(idx)
    if not result:
        raise ValueError("GPU list must not be empty")
    return result


def parse_pairs_spec(
    pairs_str: str | None,
    gpus: list[int],
    matrix: bool = False,
) -> list[tuple[int, int]]:
    if pairs_str:
        pairs: list[tuple[int, int]] = []
        for token in pairs_str.split(","):
            token = token.strip()
            if not token:
                continue
            if ":" not in token:
                raise ValueError(f"Invalid pair {token!r}; expected SRC:DST like 0:1")
            a_s, b_s = token.split(":", 1)
            pairs.append((int(a_s), int(b_s)))
        if not pairs:
            raise ValueError("--pairs must not be empty")
        return pairs
    if matrix:
        return [(a, b) for a in gpus for b in gpus if a != b]
    return [
        (gpus[i], gpus[j]) for i in range(len(gpus)) for j in range(i + 1, len(gpus))
    ]


def parse_ops_spec(raw: str) -> list[str]:
    ops = [part.strip() for part in raw.split(",") if part.strip()]
    if not ops:
        raise ValueError("--op must not be empty")
    for op in ops:
        if op not in SUPPORTED_OPS:
            raise ValueError(
                f"Unsupported op {op!r}; choose from {', '.join(SUPPORTED_OPS)}"
            )
    return list(dict.fromkeys(ops))


def _emit_output(payload: dict[str, Any], args, render_fn) -> None:
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        render_fn()
        if args.output:
            print(f"Saved JSON report to {args.output}")


def _cmd_info(args) -> int:
    from ai_infra_bench.comm_bench.report import print_info_report
    from ai_infra_bench.comm_bench.topology import collect_environment_info

    env = collect_environment_info()
    _emit_output(env, args, lambda: print_info_report(env))
    return 0


def _cmd_p2p(args) -> int:
    from ai_infra_bench.comm_bench.cuda_driver import CommBenchError, CudaDriver
    from ai_infra_bench.comm_bench.p2p import run_p2p_benchmark
    from ai_infra_bench.comm_bench.report import (
        print_p2p_report,
        print_units_footer,
        print_warnings,
    )
    from ai_infra_bench.comm_bench.topology import (
        collect_environment_info,
        parse_sizes_list,
    )

    sizes = parse_sizes_list(args.sizes)
    drv = CudaDriver()
    count = drv.device_count()
    if count < 2 and not args.h2d:
        raise CommBenchError(
            f"P2P benchmark requires at least 2 visible GPUs (found {count}). "
            "Pass --h2d to test Host<->Device PCIe bandwidth on a single GPU."
        )

    env = collect_environment_info(driver=drv)
    selected_gpus = parse_gpu_list(args.gpus, count)
    pairs = (
        parse_pairs_spec(args.pairs, selected_gpus, matrix=args.matrix)
        if count >= 2
        else []
    )
    mode = "unidir" if args.matrix and args.mode == "both" else args.mode
    result = run_p2p_benchmark(
        pairs=pairs,
        sizes=sizes,
        mode=mode,
        p2p_mode=args.p2p,
        iters=args.iters,
        warmup=args.warmup,
        links=env["topology"]["links"],
        include_h2d=args.h2d,
        h2d_gpus=selected_gpus,
        driver=drv,
    )
    payload = {"environment_warnings": env["warnings"], "p2p": result}

    def _render() -> None:
        print_warnings(env["warnings"])
        print_p2p_report(result, show_matrix=args.matrix)
        print_units_footer()

    _emit_output(payload, args, _render)
    return 0


def _cmd_nccl(args) -> int:
    from ai_infra_bench.comm_bench.cuda_driver import CommBenchError, CudaDriver
    from ai_infra_bench.comm_bench.nccl import run_nccl_benchmark
    from ai_infra_bench.comm_bench.report import (
        print_nccl_report,
        print_units_footer,
        print_warnings,
    )
    from ai_infra_bench.comm_bench.topology import (
        collect_environment_info,
        parse_sizes_list,
    )

    ops = parse_ops_spec(args.op)
    sizes = parse_sizes_list(args.sizes)
    drv = CudaDriver()
    count = drv.device_count()
    if count < 2:
        raise CommBenchError(
            f"NCCL benchmark requires at least 2 visible GPUs (found {count})."
        )
    gpus = parse_gpu_list(args.gpus, count)
    env = collect_environment_info(driver=drv)

    result = run_nccl_benchmark(
        gpus=gpus,
        ops=ops,
        sizes=sizes,
        dtype=args.dtype,
        iters=args.iters,
        warmup=args.warmup,
        backend=args.backend,
        cumem=args.cumem,
        extra_envs=args.env,
        timeout=args.timeout,
    )
    payload = {"environment_warnings": env["warnings"], "nccl": result}

    def _render() -> None:
        print_warnings(env["warnings"])
        print_nccl_report(result)
        print_units_footer()

    _emit_output(payload, args, _render)
    return 0


def _cmd_suite(args) -> int:
    from ai_infra_bench.comm_bench.cuda_driver import CommBenchError, CudaDriver
    from ai_infra_bench.comm_bench.nccl import run_nccl_benchmark
    from ai_infra_bench.comm_bench.p2p import run_p2p_benchmark
    from ai_infra_bench.comm_bench.report import (
        build_suite_summary,
        print_info_report,
        print_nccl_report,
        print_p2p_report,
        print_suite_summary,
        print_units_footer,
    )
    from ai_infra_bench.comm_bench.topology import (
        collect_environment_info,
        parse_sizes_list,
        select_representative_pairs,
        select_suite_nccl_groups,
    )

    ops = parse_ops_spec(args.op)
    sizes = parse_sizes_list(args.sizes)
    drv = CudaDriver()
    env = collect_environment_info(driver=drv)

    if not args.json:
        print_info_report(env)

    cuda_ids = env["topology"]["cuda_ids"]
    links_str = env["topology"]["links"]
    cuda_links = {
        int(k): {int(k2): v2 for k2, v2 in v.items()} for k, v in links_str.items()
    }
    islands = env["topology"]["islands"]

    if len(cuda_ids) < 2:
        payload = {
            "info": env,
            "p2p": None,
            "nccl_groups": [],
            "summary": {
                "comparison": [],
                "findings": [
                    {
                        "level": "WARN",
                        "message": f"Only {len(cuda_ids)} visible GPU(s); skipping multi-GPU benchmarks.",
                    }
                ],
            },
        }
        _emit_output(payload, args, lambda: print_suite_summary(payload["summary"]))
        return 0

    p2p_result = None
    if not args.skip_p2p:
        rep_pairs = select_representative_pairs(cuda_ids, cuda_links)
        pair_tuples = [(p["src"], p["dst"]) for p in rep_pairs] or [
            (cuda_ids[0], cuda_ids[1])
        ]
        p2p_result = run_p2p_benchmark(
            pairs=pair_tuples,
            sizes=sizes,
            mode="both",
            p2p_mode="enable",
            iters=args.iters,
            warmup=args.warmup,
            links=links_str,
            include_h2d=args.h2d,
            h2d_gpus=cuda_ids,
            driver=drv,
        )
        if not args.json:
            print_p2p_report(p2p_result)

    nccl_runs: list[dict[str, Any]] = []
    if not args.skip_nccl:
        groups = select_suite_nccl_groups(cuda_ids, cuda_links, islands)
        for idx, grp in enumerate(groups, start=1):
            entry: dict[str, Any] = {**grp, "ops": ops}
            try:
                res = run_nccl_benchmark(
                    gpus=grp["gpus"],
                    ops=ops,
                    sizes=sizes,
                    dtype=args.dtype,
                    iters=args.iters,
                    warmup=args.warmup,
                    backend=args.backend,
                    cumem=args.cumem,
                    extra_envs=args.env,
                    timeout=args.timeout,
                )
                entry["result"] = res
                if not args.json:
                    gpu_str = ",".join(str(g) for g in grp["gpus"])
                    title = (
                        f"Group {idx}: {grp['name']} | GPUs=[{gpu_str}] | "
                        f"dtype={args.dtype} | backend={res['backend']} | cumem={args.cumem}"
                    )
                    print_nccl_report(res, title=title)
            except CommBenchError as exc:
                entry["error"] = str(exc)
                if not args.json:
                    print(
                        f"[FAILED] Group {idx} ({grp['name']}): {exc}", file=sys.stderr
                    )
            nccl_runs.append(entry)

    summary = build_suite_summary(env, p2p_result, nccl_runs)
    payload = {
        "info": env,
        "p2p": p2p_result,
        "nccl_groups": nccl_runs,
        "summary": summary,
    }

    def _render_tail() -> None:
        print_suite_summary(summary)
        print_units_footer()

    _emit_output(payload, args, _render_tail)
    failed = any(run.get("error") for run in nccl_runs)
    return 1 if failed else 0


def _add_output_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON report to stdout",
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="PATH",
        help="Write structured JSON report to file",
    )


def _add_timing_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--sizes",
        default=DEFAULT_SIZES,
        help=f"Comma-separated transfer sizes (e.g. 64K,2M,128M or MiB ints 2,128; default: {DEFAULT_SIZES})",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=DEFAULT_ITERS,
        help=f"Measured iterations per size (default: {DEFAULT_ITERS})",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP,
        help=f"Warmup iterations before timing (default: {DEFAULT_WARMUP})",
    )


def _add_nccl_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--op",
        default="all_reduce",
        help=(
            "Comma-separated NCCL collective op(s): "
            f"{', '.join(SUPPORTED_OPS)} (default: all_reduce)"
        ),
    )
    parser.add_argument(
        "--dtype",
        default="fp16",
        choices=SUPPORTED_DTYPES,
        help="Element data type (default: fp16)",
    )
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "nccl", "torch"],
        help="Execution backend: auto prefers zero-PyTorch native libnccl, falls back to torch (default: auto)",
    )
    parser.add_argument(
        "--cumem",
        default="0",
        choices=["0", "1", "auto"],
        help="Set NCCL_CUMEM_HOST_ENABLE (default: 0 to avoid cross-NUMA CUmem crashes)",
    )
    parser.add_argument(
        "--env",
        action="append",
        metavar="KEY=VALUE",
        help="Extra environment variable passed to NCCL workers (repeatable, e.g. --env NCCL_DEBUG=WARN)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help=f"Per-run timeout in seconds (default: {int(DEFAULT_TIMEOUT)})",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aib comm-bench",
        description=(
            "Lightweight inter-GPU topology, direct P2P, and NCCL collective "
            "communication benchmark (zero PyTorch required by default)."
        ),
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_info = sub.add_parser(
        "info",
        help="Read-only GPU status, PCIe width, /dev/shm, topology, and CUDA P2P matrix",
    )
    _add_output_args(p_info)
    p_info.set_defaults(_handler=_cmd_info)

    p_p2p = sub.add_parser(
        "p2p",
        help="Benchmark direct GPU-to-GPU P2P memcpy (unidir/bidir/matrix) and optional H2D/D2H",
    )
    p_p2p.add_argument(
        "--gpus",
        default="all",
        help="GPU ordinals to include when --pairs is omitted (e.g. all, 0,1,2,3, 0-3; default: all)",
    )
    p_p2p.add_argument(
        "--pairs",
        default=None,
        help="Explicit SRC:DST pairs, comma-separated (e.g. 0:1,0:2,0:4)",
    )
    p_p2p.add_argument(
        "--mode",
        default="both",
        choices=["unidir", "bidir", "both"],
        help="Transfer direction mode (default: both)",
    )
    p_p2p.add_argument(
        "--p2p",
        default="enable",
        choices=["enable", "disable", "compare"],
        help="CUDA peer access mode: enable, disable (host-staged), or compare both (default: enable)",
    )
    p_p2p.add_argument(
        "--matrix",
        action="store_true",
        help="Benchmark full directed N x N pair matrix and render bandwidth grid",
    )
    p_p2p.add_argument(
        "--h2d",
        action="store_true",
        help="Also measure pinned Host <-> Device (H2D / D2H) PCIe DMA bandwidth",
    )
    _add_timing_args(p_p2p)
    _add_output_args(p_p2p)
    p_p2p.set_defaults(_handler=_cmd_p2p)

    p_nccl = sub.add_parser(
        "nccl",
        help="Benchmark multi-GPU NCCL collectives (BusBW, AlgBW, and Min/P50/P95/Avg latency)",
    )
    p_nccl.add_argument(
        "--gpus",
        default="all",
        help="Participating GPU ordinals (e.g. 0,1 or 0-3 or all; default: all)",
    )
    _add_nccl_common_args(p_nccl)
    _add_timing_args(p_nccl)
    _add_output_args(p_nccl)
    p_nccl.set_defaults(_handler=_cmd_nccl)

    p_suite = sub.add_parser(
        "suite",
        help="One-click diagnostic suite: info + representative P2P + topology-aware NCCL comparison",
    )
    p_suite.add_argument(
        "--h2d",
        action="store_true",
        help="Include pinned Host <-> Device PCIe DMA check for all visible GPUs",
    )
    p_suite.add_argument(
        "--skip-p2p",
        action="store_true",
        help="Skip direct P2P benchmark section",
    )
    p_suite.add_argument(
        "--skip-nccl",
        action="store_true",
        help="Skip NCCL collective comparison section",
    )
    _add_nccl_common_args(p_suite)
    _add_timing_args(p_suite)
    _add_output_args(p_suite)
    p_suite.set_defaults(_handler=_cmd_suite)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(args, "iters") and args.iters < 1:
        parser.error("--iters must be >= 1")
    if hasattr(args, "warmup") and args.warmup < 0:
        parser.error("--warmup must be >= 0")
    if hasattr(args, "timeout") and args.timeout <= 0:
        parser.error("--timeout must be > 0")

    from ai_infra_bench.comm_bench.cuda_driver import CommBenchError

    try:
        return args._handler(args)
    except (CommBenchError, ValueError) as exc:
        print(f"comm-bench: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ncomm-bench: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
