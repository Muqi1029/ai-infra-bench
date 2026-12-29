"""Dump and compare SGLang loaded weights byte-for-byte via POST /weights_checker.

Usage:
  aib verify-weights http://127.0.0.1:30000 -o baseline.json -k KEY  # dump
  aib verify-weights baseline.json http://127.0.0.1:30000 -k KEY     # file vs live
  aib verify-weights http://host1:30000 http://host2:30000 -k KEY    # live vs live
  aib verify-weights baseline.json candidate.json                    # offline diff
  aib verify-weights baseline.json                                   # inspect dump
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Mapping, Sequence

from ai_infra_bench.correctness.common import (
    positive_int,
    print_section,
    should_use_color,
    status_badge,
    style,
)
from ai_infra_bench.correctness.logits_report import _format_aligned_table
from ai_infra_bench.utils.req import sanitize_url

_HOST_PORT_RE = re.compile(r"^(?:[A-Za-z0-9._-]+|\[[0-9a-fA-F:]+\]):\d+(?:/.*)?$")
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def is_url(target: str) -> bool:
    if target.startswith(("http://", "https://")):
        return True
    return not os.path.exists(target) and bool(_HOST_PORT_RE.match(target))


def tensor_group(name: str) -> str:
    if name.startswith("draft."):
        return "draft"
    return "engram" if "engram" in name.lower() else "target"


def _short_sha(value: str | None, length: int = 12) -> str:
    return value[:length] if value else "—"


def _save_json(path: str, data: Mapping[str, Any]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)


def _load_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"{path!r} must contain a JSON object")
    return data


# ---------------------------------------------------------------------------
# 1. Fetch & index /weights_checker responses
# ---------------------------------------------------------------------------


def fetch_weights(
    base_url: str,
    admin_api_key: str = "",
    *,
    action: str = "raw_checksum",
    selector: str = "all",
    names: Sequence[str] | None = None,
    skip: Sequence[str] | None = None,
    timeout: int = 1800,
    no_proxy: bool = False,
) -> dict[str, Any]:
    url = sanitize_url(base_url)
    endpoint = f"{url}/weights_checker"
    payload: dict[str, Any] = {"action": action, "selector": selector}
    if names:
        payload["names"] = list(names)
    if skip:
        payload["skip_tensor_list"] = list(skip)

    headers = {"Content-Type": "application/json"}
    if admin_api_key:
        headers["Authorization"] = f"Bearer {admin_api_key}"

    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    host = urllib.parse.urlparse(url).hostname or ""
    handlers = (
        [urllib.request.ProxyHandler({})] if (no_proxy or host in _LOCAL_HOSTS) else []
    )
    opener = urllib.request.build_opener(*handlers)

    start = time.monotonic()
    try:
        with opener.open(request, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"POST {endpoint} HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"POST {endpoint} failed: {exc.reason}") from exc

    if not isinstance(data, dict) or not data.get("success") or not data.get("ranks"):
        msg = data.get("message") if isinstance(data, dict) else "invalid response"
        raise RuntimeError(f"/weights_checker failed: {msg}")

    data["_meta"] = {
        "url": url,
        "action": action,
        "selector": selector,
        "elapsed_sec": round(time.monotonic() - start, 3),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    return data


def index_ranks(
    data: Mapping[str, Any]
) -> dict[tuple[int, int, int, int], dict[str, Any]]:
    ranks: dict[tuple[int, int, int, int], dict[str, Any]] = {}
    for entry in data.get("ranks") or []:
        pinfo = entry.get("parallelism_info") or []
        if isinstance(pinfo, dict):
            pinfo = [pinfo]
        if not pinfo:
            raise ValueError("Rank entry missing parallelism_info")

        first = pinfo[0]
        key = (
            int(first.get("rank", 0)),
            int(first.get("tp_rank", 0)),
            int(first.get("dp_rank", 0)),
            int(first.get("pp_rank", 0)),
        )
        ranks[key] = {
            "roles": sorted(str(p["role"]) for p in pinfo if p.get("role")),
            "gpu_sha": entry.get("per_gpu_checksum"),
            "checksums": entry.get("checksums") or {},
        }
    return ranks


# ---------------------------------------------------------------------------
# 2. Compare two dumps
# ---------------------------------------------------------------------------


def compare_weights(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    baseline_label: str = "baseline",
    candidate_label: str = "candidate",
    require_engram: bool = False,
    require_draft: bool = False,
) -> dict[str, Any]:
    for label, payload in ((baseline_label, baseline), (candidate_label, candidate)):
        if not payload.get("success"):
            return {
                "passed": False,
                "baseline_label": baseline_label,
                "candidate_label": candidate_label,
                "error": f"{label} success=False ({payload.get('message')})",
                "ranks": [],
            }

    base_ranks = index_ranks(baseline)
    cand_ranks = index_ranks(candidate)
    rank_diffs: list[dict[str, Any]] = []

    for key in sorted(set(base_ranks) | set(cand_ranks)):
        base_r = base_ranks.get(key)
        cand_r = cand_ranks.get(key)
        base_cs = base_r["checksums"] if base_r else {}
        cand_cs = cand_r["checksums"] if cand_r else {}
        ref_cs = base_cs if base_r else cand_cs

        missing = sorted(set(base_cs) - set(cand_cs))
        extra = sorted(set(cand_cs) - set(base_cs))
        mismatched = [
            {
                "name": name,
                "group": tensor_group(name),
                "baseline_sha": str(base_cs[name]),
                "candidate_sha": str(cand_cs[name]),
            }
            for name in sorted(set(base_cs) & set(cand_cs))
            if base_cs[name] != cand_cs[name]
        ]

        base_roles = base_r["roles"] if base_r else []
        cand_roles = cand_r["roles"] if cand_r else []
        base_gpu = base_r["gpu_sha"] if base_r else None
        cand_gpu = cand_r["gpu_sha"] if cand_r else None
        only_in = (
            "baseline" if cand_r is None else ("candidate" if base_r is None else None)
        )
        rank_passed = (
            only_in is None
            and base_roles == cand_roles
            and base_gpu == cand_gpu
            and not missing
            and not extra
            and not mismatched
        )
        rank_diffs.append(
            {
                "rank": key,
                "passed": rank_passed,
                "only_in": only_in,
                "roles": (base_roles, cand_roles),
                "tensor_counts": (len(base_cs), len(cand_cs)),
                "gpu_sha": (base_gpu, cand_gpu),
                "engram": sum(tensor_group(k) == "engram" for k in ref_cs),
                "draft": sum(tensor_group(k) == "draft" for k in ref_cs),
                "missing": missing,
                "extra": extra,
                "mismatched": mismatched,
            }
        )

    base_sha = baseline.get("per_engine_checksum")
    cand_sha = candidate.get("per_engine_checksum")
    engine_match = base_sha == cand_sha
    topology_match = set(base_ranks) == set(cand_ranks)
    total_engram = sum(r["engram"] for r in rank_diffs)
    total_draft = sum(r["draft"] for r in rank_diffs)
    passed = (
        engine_match
        and topology_match
        and (not require_engram or total_engram > 0)
        and (not require_draft or total_draft > 0)
        and all(r["passed"] for r in rank_diffs)
    )
    return {
        "passed": passed,
        "baseline_label": baseline_label,
        "candidate_label": candidate_label,
        "engine_match": engine_match,
        "baseline_engine_sha": base_sha,
        "candidate_engine_sha": cand_sha,
        "topology_match": topology_match,
        "total_engram": total_engram,
        "total_draft": total_draft,
        "require_engram": require_engram,
        "require_draft": require_draft,
        "ranks": rank_diffs,
    }


# ---------------------------------------------------------------------------
# 3. Terminal formatting
# ---------------------------------------------------------------------------


def print_dump(
    data: Mapping[str, Any], label: str, *, out: str = "", color: bool = False
) -> None:
    ranks = index_ranks(data)
    meta = data.get("_meta") or {}
    rows: list[list[str]] = []
    total_tensors = total_engram = total_draft = 0

    for key in sorted(ranks):
        info = ranks[key]
        checksums = info["checksums"]
        engram = sum(tensor_group(k) == "engram" for k in checksums)
        draft = sum(tensor_group(k) == "draft" for k in checksums)
        total_tensors += len(checksums)
        total_engram += engram
        total_draft += draft
        rows.append(
            [
                *(str(v) for v in key),
                ", ".join(info["roles"]) or "—",
                f"{len(checksums):,}",
                f"{engram:,}",
                f"{draft:,}",
                _short_sha(info["gpu_sha"], 16),
            ]
        )

    print_section(f"Weight Dump: {label}", color)
    meta_parts = [
        f"{k}={meta[k]}" for k in ("action", "selector", "elapsed_sec") if k in meta
    ]
    if meta_parts:
        print(f"  Metadata: {', '.join(meta_parts)}")
    print(
        f"  Engine SHA: {_short_sha(data.get('per_engine_checksum'), 16)} "
        f"({len(rows)} rank(s), {total_tensors:,} tensors, "
        f"engram={total_engram:,}, draft={total_draft:,})"
    )
    if out:
        print(f"  Saved to: {out}")

    headers = (
        "Rank",
        "TP",
        "DP",
        "PP",
        "Roles",
        "Tensors",
        "Engram",
        "Draft",
        "GPU SHA",
    )
    print(
        "\n"
        + _format_aligned_table(headers, rows, right_align_cols=(0, 1, 2, 3, 5, 6, 7))
    )


def _print_summary(result: Mapping[str, Any], color: bool) -> None:
    ranks = result["ranks"]
    base_sha = _short_sha(result["baseline_engine_sha"], 16)
    cand_sha = _short_sha(result["candidate_engine_sha"], 16)
    engine_msg = (
        f"match ({base_sha})"
        if result["engine_match"]
        else f"mismatch ({base_sha} vs {cand_sha})"
    )
    topo_msg = (
        f"{len(ranks)} rank(s) matched"
        if result["topology_match"]
        else "rank topology mismatch"
    )

    total_base = sum(r["tensor_counts"][0] for r in ranks)
    total_cand = sum(r["tensor_counts"][1] for r in ranks)
    total_missing = sum(len(r["missing"]) for r in ranks)
    total_extra = sum(len(r["extra"]) for r in ranks)
    total_diff = sum(len(r["mismatched"]) for r in ranks)
    tensors_ok = result["topology_match"] and all(r["passed"] for r in ranks)
    tensors_msg = (
        f"{total_base:,} tensors byte-exact (engram={result['total_engram']:,}, draft={result['total_draft']:,})"
        if tensors_ok
        else f"{total_base:,} vs {total_cand:,} — missing={total_missing:,}, extra={total_extra:,}, diff={total_diff:,}"
    )

    print(f"  {status_badge(result['engine_match'], color)}  Engine SHA: {engine_msg}")
    print(f"  {status_badge(result['topology_match'], color)}  Topology  : {topo_msg}")
    print(f"  {status_badge(tensors_ok, color)}  Tensors   : {tensors_msg}")

    for label, count, required, flag in (
        (
            "Engram    ",
            result["total_engram"],
            result["require_engram"],
            "--require-engram",
        ),
        (
            "Draft     ",
            result["total_draft"],
            result["require_draft"],
            "--require-draft",
        ),
    ):
        if count > 0:
            print(
                f"  {status_badge(True, color)}  {label}: {count:,} tensor(s) present"
            )
        elif required:
            print(f"  {status_badge(False, color)}  {label}: 0 tensors found ({flag})")
        else:
            print(
                f"  {style('⚠ WARN', '33;1', color)}  {label}: 0 tensors found (pass {flag} to enforce)"
            )


def _print_rank_table(
    ranks: Sequence[Mapping[str, Any]],
    base_label: str,
    cand_label: str,
    only_diff: bool,
) -> None:
    visible = [r for r in ranks if not r["passed"]] if only_diff else list(ranks)
    print("\nPer-rank summary")
    if not visible:
        print("  All ranks passed (omit --only-diff to view every rank).")
        return

    rows: list[list[str]] = []
    for r in visible:
        base_cnt, cand_cnt = r["tensor_counts"]
        base_roles = ", ".join(r["roles"][0]) or "—"
        cand_roles = ", ".join(r["roles"][1]) or "—"
        base_gpu, cand_gpu = r["gpu_sha"]

        if r["only_in"] == "candidate":
            roles_cell, cnt_cell, gpu_cell = (
                f"+{cand_roles}",
                f"—/{cand_cnt:,}",
                f"only {cand_label}",
            )
        elif r["only_in"] == "baseline":
            roles_cell, cnt_cell, gpu_cell = (
                f"-{base_roles}",
                f"{base_cnt:,}/—",
                f"only {base_label}",
            )
        else:
            roles_cell = (
                base_roles
                if r["roles"][0] == r["roles"][1]
                else f"{base_roles} ≠ {cand_roles}"
            )
            cnt_cell = (
                f"{base_cnt:,}"
                if base_cnt == cand_cnt
                else f"{base_cnt:,} ≠ {cand_cnt:,}"
            )
            gpu_cell = (
                _short_sha(base_gpu, 12)
                if base_gpu == cand_gpu
                else f"{_short_sha(base_gpu, 8)} ≠ {_short_sha(cand_gpu, 8)}"
            )

        rows.append(
            [
                *(str(v) for v in r["rank"]),
                roles_cell,
                cnt_cell,
                f"{r['engram']:,}",
                f"{r['draft']:,}",
                f"{len(r['missing']):,}",
                f"{len(r['extra']):,}",
                f"{len(r['mismatched']):,}",
                gpu_cell,
                "PASS" if r["passed"] else "FAIL",
            ]
        )

    headers = (
        "Rank",
        "TP",
        "DP",
        "PP",
        "Roles",
        "Tensors",
        "Engram",
        "Draft",
        "Missing",
        "Extra",
        "Diff",
        "GPU SHA",
        "Status",
    )
    print(
        _format_aligned_table(
            headers, rows, right_align_cols=(0, 1, 2, 3, 6, 7, 8, 9, 10)
        )
    )
    if only_diff and len(visible) < len(ranks):
        print(f"  ({len(ranks) - len(visible)} passing rank(s) hidden by --only-diff)")


def _print_rank_diffs(
    ranks: Sequence[Mapping[str, Any]],
    base_label: str,
    cand_label: str,
    limit: int | None,
    color: bool,
) -> None:
    failed = [r for r in ranks if not r["passed"]]
    if not failed:
        return

    print("\nDifferences by rank")
    for r in failed:
        world, tp, dp, pp = r["rank"]
        print(
            f"\n  {status_badge(False, color)}  Rank {world} (tp={tp}, dp={dp}, pp={pp})"
        )

        if r["only_in"]:
            owner = base_label if r["only_in"] == "baseline" else cand_label
            print(f"    Present only in {owner}")
            continue

        if r["roles"][0] != r["roles"][1]:
            print(
                f"    Roles: {base_label}={r['roles'][0]} vs {cand_label}={r['roles'][1]}"
            )

        for heading, prefix, items in (
            (f"Only in {base_label}", "-", r["missing"]),
            (f"Only in {cand_label}", "+", r["extra"]),
        ):
            if not items:
                continue
            shown = items if limit is None else items[:limit]
            print(f"    {heading} ({len(items)}):")
            for name in shown:
                print(f"      {prefix} {name}")
            if len(shown) < len(items):
                print(f"      ... {len(items) - len(shown)} more omitted (--show-all)")

        if r["mismatched"]:
            shown = r["mismatched"] if limit is None else r["mismatched"][:limit]
            print(f"    Mismatched tensors ({len(r['mismatched'])}):")
            diff_rows = [
                [
                    m["name"],
                    _short_sha(m["baseline_sha"], 14),
                    _short_sha(m["candidate_sha"], 14),
                    m["group"],
                ]
                for m in shown
            ]
            table = _format_aligned_table(
                ["Tensor", base_label, cand_label, "Group"], diff_rows
            )
            for line in table.splitlines():
                print(f"    {line}")
            if len(shown) < len(r["mismatched"]):
                print(
                    f"      ... {len(r['mismatched']) - len(shown)} more omitted (--show-all)"
                )


def print_comparison(
    result: Mapping[str, Any],
    *,
    color: bool = False,
    max_show: int = 30,
    only_diff: bool = False,
    show_all: bool = False,
) -> None:
    base_label = result["baseline_label"]
    cand_label = result["candidate_label"]
    print_section(f"Weight Verification: {base_label} → {cand_label}", color)
    if result.get("error"):
        print(f"  {status_badge(False, color)}  Status: {result['error']}")
        return

    _print_summary(result, color)
    _print_rank_table(result["ranks"], base_label, cand_label, only_diff)
    limit = None if show_all else max(0, max_show)
    _print_rank_diffs(result["ranks"], base_label, cand_label, limit, color)

    print_section("Final result", color)
    verdict = (
        "weights match byte-for-byte."
        if result["passed"]
        else "weight differences detected."
    )
    print(f"  {status_badge(result['passed'], color)}  Overall: {verdict}")


# ---------------------------------------------------------------------------
# 4. CLI entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    examples = (
        "Examples:\n"
        "  aib verify-weights http://127.0.0.1:30000 -o baseline.json -k check123  # dump\n"
        "  aib verify-weights baseline.json http://127.0.0.1:30000 -k check123     # file vs live\n"
        "  aib verify-weights http://host1:30000 http://host2:30000 -k check123    # live vs live\n"
        "  aib verify-weights baseline.json candidate.json                         # offline diff\n"
        "  aib verify-weights baseline.json                                        # inspect dump\n"
    )
    parser = argparse.ArgumentParser(
        prog="aib verify-weights",
        description="Dump and compare SGLang loaded weights byte-for-byte via /weights_checker.",
        epilog=examples,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "targets",
        nargs="+",
        metavar="TARGET",
        help="1 or 2 targets (server URL or dump JSON)",
    )
    parser.add_argument(
        "-o", "--out", default="", help="Save fetched weight dump JSON to this path"
    )
    parser.add_argument(
        "--save-dir",
        default="",
        help="Save baseline.json & candidate.json here (live vs live)",
    )
    parser.add_argument(
        "-k",
        "--admin-api-key",
        "--admin-key",
        dest="admin_api_key",
        default=os.environ.get("SGLANG_ADMIN_API_KEY", ""),
        help="Admin API key (default: $SGLANG_ADMIN_API_KEY)",
    )
    parser.add_argument(
        "--action", choices=["raw_checksum", "checksum"], default="raw_checksum"
    )
    parser.add_argument("--selector", choices=["all", "target", "draft"], default="all")
    parser.add_argument(
        "--names", nargs="+", default=None, help="Optional subset of exact tensor names"
    )
    parser.add_argument(
        "--skip",
        nargs="+",
        default=None,
        help="Optional tensor name substrings to skip",
    )
    parser.add_argument(
        "--timeout",
        type=positive_int,
        default=1800,
        help="HTTP timeout in seconds (default: 1800)",
    )
    parser.add_argument(
        "--no-proxy", action="store_true", help="Bypass HTTP(S)_PROXY env vars"
    )
    parser.add_argument(
        "--require-engram",
        action="store_true",
        help="Fail if zero engram tensors found",
    )
    parser.add_argument(
        "--require-draft",
        action="store_true",
        help="Fail if zero draft.* tensors found",
    )
    parser.add_argument(
        "--max-show",
        type=int,
        default=30,
        help="Max diff tensor names shown per rank (default: 30)",
    )
    view = parser.add_mutually_exclusive_group()
    view.add_argument(
        "--only-diff", action="store_true", help="Only display failing ranks"
    )
    view.add_argument(
        "--show-all",
        action="store_true",
        help="Display all differing tensors without truncation",
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON to stdout"
    )
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors")

    args = parser.parse_args(argv)
    if len(args.targets) > 2:
        parser.error(f"expected 1 or 2 targets, got {len(args.targets)}")
    return args


def _load_target(target: str, args: argparse.Namespace) -> tuple[str, dict[str, Any]]:
    if not is_url(target):
        return os.path.basename(target), _load_json(target)

    url = sanitize_url(target)
    if not args.admin_api_key:
        print(
            "[WARN] --admin-api-key / $SGLANG_ADMIN_API_KEY is empty.", file=sys.stderr
        )
    print(
        f"Fetching {args.action} (selector={args.selector}) from {url} ...",
        file=sys.stderr,
    )
    data = fetch_weights(
        url,
        args.admin_api_key,
        action=args.action,
        selector=args.selector,
        names=args.names,
        skip=args.skip,
        timeout=args.timeout,
        no_proxy=args.no_proxy,
    )
    return url, data


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    color = should_use_color(args.no_color)
    try:
        if len(args.targets) == 1:
            target = args.targets[0]
            label, data = _load_target(target, args)
            if args.out and is_url(target):
                _save_json(args.out, data)
            if args.json:
                summary = {
                    "source": label,
                    "out": args.out or None,
                    "per_engine_checksum": data.get("per_engine_checksum"),
                    "ranks": len(data.get("ranks") or []),
                    "meta": data.get("_meta") or {},
                }
                print(json.dumps(summary, ensure_ascii=False, indent=2))
            else:
                print_dump(data, label, out=args.out, color=color)
            return 0

        left, right = args.targets
        left_is_url, right_is_url = is_url(left), is_url(right)
        if left_is_url and not right_is_url:
            raise ValueError(
                f"put baseline JSON first: `aib verify-weights {right} {left}`"
            )

        if left_is_url and right_is_url and sanitize_url(left) != sanitize_url(right):
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                fut_left = pool.submit(_load_target, left, args)
                fut_right = pool.submit(_load_target, right, args)
                base_label, base_data = fut_left.result()
                cand_label, cand_data = fut_right.result()
        else:
            base_label, base_data = _load_target(left, args)
            cand_label, cand_data = _load_target(right, args)

        if args.save_dir and left_is_url and right_is_url:
            _save_json(os.path.join(args.save_dir, "baseline.json"), base_data)
            _save_json(os.path.join(args.save_dir, "candidate.json"), cand_data)
        elif args.out and right_is_url:
            _save_json(args.out, cand_data)

        result = compare_weights(
            base_data,
            cand_data,
            baseline_label=base_label,
            candidate_label=cand_label,
            require_engram=args.require_engram,
            require_draft=args.require_draft,
        )
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print_comparison(
                result,
                color=color,
                max_show=args.max_show,
                only_diff=args.only_diff,
                show_all=args.show_all,
            )
        return 0 if result["passed"] else 1
    except Exception as exc:
        print(style(f"ERROR: {exc}", "31;1", color), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
