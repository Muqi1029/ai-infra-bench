"""Pure Python deterministic A/B version comparison engine for Studio & Agent APIs."""

from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.parse
from datetime import datetime
from typing import Any, Callable, Mapping, Sequence

from ai_infra_bench.compare import (
    analyze_round_coverage,
    evaluate_metric_rule,
    format_rule_actual,
    format_rule_actual_str,
    format_rule_threshold,
    normalize_dataset_conditions,
    normalize_flush_cache_policy,
    normalize_goodput_slo,
    normalize_performance_conditions,
    normalize_warmup_policy,
    resolve_verdict,
    summarize_round_values,
    unknown_condition_fields,
)
from ai_infra_bench.monitor.case_pairing import (
    deduplicate_eval_cases,
    pair_dataset_cases,
)
from ai_infra_bench.monitor.sanitize import redact_secrets, sanitize_json_value
from ai_infra_bench.result import (
    UNKNOWN,
    compute_override_payload_digest,
    compute_payload_digest,
    compute_prompt_template_digest,
)
from ai_infra_bench.utils.req import sanitize_url

_WORKLOAD_LEN_RE = re.compile(r"(?:^|\s|\()(?P<in_len>\d+)\s*/\s*(?P<out_len>\d+)")
_WORKLOAD_CACHE_RE = re.compile(r"cache=(?P<cache>[0-9.]+)")

STATS_AGGREGATION_NOTE = "各轮分位数的中位数（非合并原始请求后的分位数）"


def _finite(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    return None


def _median(values: Sequence[float]) -> float | None:
    clean = sorted(v for v in values if math.isfinite(v))
    n = len(clean)
    if n == 0:
        return None
    mid = n // 2
    if n % 2 == 1:
        return clean[mid]
    return (clean[mid - 1] + clean[mid]) / 2.0


def _round_num(val: float | None, digits: int = 4) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(val, digits)


def compute_metric_delta(
    baseline: float | None,
    candidate: float | None,
    *,
    higher_is_better: bool,
    unit: str,
    is_ratio_pp: bool = False,
    digits: int = 4,
    single_execution: bool = False,
) -> dict[str, Any]:
    """Compute baseline/candidate delta with strict zero-baseline and missing handling.

    Calculations use full input precision; rounding is applied only to displayed values.
    """
    b = _finite(baseline)
    c = _finite(candidate)
    result: dict[str, Any] = {
        "baseline": _round_num(b, digits),
        "candidate": _round_num(c, digits),
        "delta": None,
        "unit": unit,
        "higher_is_better": higher_is_better,
        "direction": "single" if single_execution else "unknown",
    }
    if is_ratio_pp:
        result["delta_pp"] = None
    else:
        result["delta_pct"] = None

    if single_execution or b is None or c is None:
        return result

    delta = c - b
    result["delta"] = _round_num(delta, digits)

    if is_ratio_pp:
        result["delta_pp"] = _round_num(delta * 100.0, 2)
    else:
        if abs(b) <= 1e-12:
            # Never emit fake percentage or Infinity when baseline is 0.
            result["delta_pct"] = None
        else:
            result["delta_pct"] = _round_num(((c - b) / abs(b)) * 100.0, 2)

    if abs(delta) <= 1e-12:
        result["direction"] = "unchanged"
    elif (delta > 0 and higher_is_better) or (delta < 0 and not higher_is_better):
        result["direction"] = "improved"
    else:
        result["direction"] = "regressed"
    return result


def _parse_workload_string(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    out: dict[str, Any] = {
        "dataset": None,
        "input_len": None,
        "output_len": None,
        "cache_ratio": None,
    }
    if not text:
        return out
    m = _WORKLOAD_LEN_RE.search(text)
    if m:
        out["input_len"] = int(m.group("in_len"))
        out["output_len"] = int(m.group("out_len"))
        prefix = text[: m.start()].strip(" ()")
        if prefix:
            out["dataset"] = prefix
    else:
        out["dataset"] = text
    cm = _WORKLOAD_CACHE_RE.search(text)
    if cm:
        try:
            out["cache_ratio"] = float(cm.group("cache"))
        except ValueError:
            pass
    return out


def _canonical_json(obj: Any) -> str:
    return json.dumps(
        sanitize_json_value(obj),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _extract_run_conditions(
    run: Mapping[str, Any], session: Mapping[str, Any]
) -> dict[str, Any]:
    snap = run.get("config_snapshot") or {}
    if not isinstance(snap, Mapping):
        snap = {}
    parsed_wl = _parse_workload_string(str(run.get("workload") or ""))
    summary = run.get("summary") or {}

    model = (
        snap.get("model")
        or session.get("model")
        or (session.get("labels") or {}).get("model")
        or (session.get("server_info") or {}).get("model")
    )
    workload_name = snap.get("workload_name") or (
        str(run.get("workload") or "").strip() or None
    )

    raw_wl: dict[str, Any] = {}
    if snap.get("dataset") is not None:
        raw_wl["dataset"] = snap["dataset"]
    elif parsed_wl["dataset"]:
        raw_wl["dataset"] = parsed_wl["dataset"]

    # Derive digests without ever persisting raw request bodies.
    if "payload_digest" in snap:
        raw_wl["payload_digest"] = snap["payload_digest"]
    elif snap.get("payload_path") or snap.get("prompt") is not None:
        ds_kind, p_dig = compute_payload_digest(
            payload_path=snap.get("payload_path"),
            prompt=snap.get("prompt"),
            dataset=raw_wl.get("dataset"),
        )
        raw_wl.setdefault("dataset", ds_kind)
        raw_wl["payload_digest"] = p_dig

    if "input_len" in snap:
        raw_wl["input_len"] = snap["input_len"]
    elif parsed_wl["input_len"] is not None:
        raw_wl["input_len"] = parsed_wl["input_len"]

    if "output_len" in snap:
        raw_wl["output_len"] = snap["output_len"]
    elif parsed_wl["output_len"] is not None:
        raw_wl["output_len"] = parsed_wl["output_len"]

    if "cache_ratio" in snap:
        raw_wl["cache_ratio"] = snap["cache_ratio"]
    elif parsed_wl["cache_ratio"] is not None:
        raw_wl["cache_ratio"] = parsed_wl["cache_ratio"]

    if "random_range_ratio" in snap:
        raw_wl["random_range_ratio"] = snap["random_range_ratio"]

    if snap.get("num_requests") is not None:
        raw_wl["num_requests"] = snap["num_requests"]
    elif isinstance(summary.get("total_requests"), int):
        raw_wl["num_requests"] = summary["total_requests"]

    raw_wl["max_concurrency"] = run.get("max_concurrency")
    raw_wl["request_rate"] = run.get("request_rate")
    if "burstiness" in snap:
        raw_wl["burstiness"] = snap["burstiness"]
    if "seed" in snap:
        raw_wl["seed"] = snap["seed"]
    if "warmup" in snap:
        raw_wl["warmup"] = snap["warmup"]
    if "num_warmup_requests" in snap:
        raw_wl["num_warmup_requests"] = snap["num_warmup_requests"]
    if "disable_warmup" in snap:
        raw_wl["disable_warmup"] = snap["disable_warmup"]
    if "flush_cache" in snap:
        raw_wl["flush_cache"] = snap["flush_cache"]
    if "disable_flush_cache" in snap:
        raw_wl["disable_flush_cache"] = snap["disable_flush_cache"]

    if "override_payload_digest" in snap:
        raw_wl["override_payload_digest"] = snap["override_payload_digest"]
    for sk in ("sampling", "override_params", "override_payload"):
        if sk in snap:
            raw_wl[sk] = snap[sk]
            break

    norm = normalize_performance_conditions(raw_wl)
    unknown_fields = unknown_condition_fields(norm)

    # Also compute readable sampling dict for display/legacy inspection.
    sampling = snap.get("sampling") or snap.get("override_params") or None
    if sampling is None and snap.get("override_payload"):
        sampling, _ = compute_override_payload_digest(snap["override_payload"])
        sampling = sampling or None

    raw_goodput = (
        snap.get("goodput_slo_ms")
        if snap.get("goodput_slo_ms") is not None
        else snap.get("goodput")
    )
    goodput_slo_map = normalize_goodput_slo(raw_goodput)
    goodput_slo_list = (
        [f"{k}:{v:g}" for k, v in goodput_slo_map.items()]
        if isinstance(goodput_slo_map, Mapping)
        else None
    )

    max_conc = norm["max_concurrency"]
    req_rate = norm["request_rate"]
    mode = "qps" if req_rate is not None else "concurrency"
    if req_rate is not None and max_conc is not None:
        mode = "qps+concurrency"

    ds_val = None if norm["dataset"] == UNKNOWN else norm["dataset"]
    in_len = norm["input_len"] if isinstance(norm["input_len"], int) else None
    out_len = norm["output_len"] if isinstance(norm["output_len"], int) else None
    cache_val = (
        norm["cache_ratio"] if isinstance(norm["cache_ratio"], (int, float)) else None
    )

    # Build canonical display workload label
    if workload_name and in_len is None and out_len is None:
        display_wl = workload_name
    elif in_len is not None and out_len is not None:
        ds_prefix = f"{ds_val} " if ds_val else ""
        cache_suffix = f" cache={cache_val:g}" if cache_val else ""
        display_wl = f"{ds_prefix}{in_len}/{out_len}{cache_suffix}".strip()
        if (
            workload_name
            and workload_name != display_wl
            and not _WORKLOAD_LEN_RE.search(workload_name)
        ):
            display_wl = f"{workload_name} ({display_wl})"
    else:
        display_wl = str(run.get("workload") or run.get("subcommand") or "default")

    warmup_val = norm["warmup"]
    warmup_req = (
        warmup_val.get("requested") if isinstance(warmup_val, Mapping) else None
    )
    flush_val = norm["flush_cache"]
    flush_enabled = flush_val.get("enabled") if isinstance(flush_val, Mapping) else None

    return {
        "subcommand": str(run.get("subcommand") or "bench"),
        "model": str(model) if model else None,
        "dataset": ds_val,
        "workload_name": workload_name,
        "display_workload": display_wl,
        "input_len": in_len,
        "output_len": out_len,
        "cache_ratio": cache_val,
        "random_range_ratio": (
            norm["random_range_ratio"]
            if isinstance(norm["random_range_ratio"], (int, float))
            else None
        ),
        "num_requests": (
            norm["num_requests"] if isinstance(norm["num_requests"], int) else None
        ),
        "mode": mode,
        "max_concurrency": max_conc,
        "request_rate": req_rate,
        "burstiness": (
            norm["burstiness"] if isinstance(norm["burstiness"], (int, float)) else None
        ),
        "seed": norm["seed"] if isinstance(norm["seed"], int) else None,
        "payload_digest": (
            None if norm["payload_digest"] == UNKNOWN else norm["payload_digest"]
        ),
        "override_payload_digest": (
            None
            if norm["override_payload_digest"] == UNKNOWN
            else norm["override_payload_digest"]
        ),
        "warmup": warmup_val,
        "flush_cache_policy": flush_val,
        "num_warmup_requests": warmup_req,
        "flush_cache": flush_enabled,
        "sampling": sampling,
        "goodput_slo": goodput_slo_list,
        "goodput_slo_map": goodput_slo_map,
        "norm_conditions": norm,
        "unknown_fields": unknown_fields,
    }


def _load_point_key(cond: Mapping[str, Any]) -> tuple[Any, ...]:
    # Strict comparability key shared with ai_infra_bench.compare!
    norm = cond["norm_conditions"]
    return (
        cond["subcommand"],
        cond["model"],
        _canonical_json(norm),
    )


def _legacy_load_point_key(cond: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        cond["subcommand"],
        cond["model"],
        cond["mode"],
        cond["workload_name"] or cond["display_workload"],
        cond["max_concurrency"],
        cond["request_rate"],
    )


def _perf_row_id(cond: Mapping[str, Any], *, is_legacy: bool = False) -> str:
    """Deterministic stable row ID derived from normalized comparison conditions (F05)."""
    use_legacy = is_legacy or bool(cond.get("unknown_fields"))
    key_tuple = _legacy_load_point_key(cond) if use_legacy else _load_point_key(cond)
    payload = json.dumps(key_tuple, ensure_ascii=False, separators=(",", ":"))
    prefix = "leg" if use_legacy else "lp"
    return f"{prefix}_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:12]}"


def _format_load_key_id(cond: Mapping[str, Any]) -> str:
    parts = [cond["display_workload"]]
    if cond["request_rate"] is not None:
        parts.append(f"qps={cond['request_rate']:g}")
    if cond["max_concurrency"] is not None:
        parts.append(f"c={cond['max_concurrency']}")
    elif cond["request_rate"] is not None:
        parts.append("c=unlimited")
    return " · ".join(parts)


_DISAMBIG_FIELD_SPECS: tuple[tuple[str, str], ...] = (
    ("seed", "seed"),
    ("num_requests", "req"),
    ("cache_ratio", "cache"),
    ("random_range_ratio", "range"),
    ("burstiness", "burst"),
    ("input_len", "in"),
    ("output_len", "out"),
    ("dataset", "ds"),
    ("num_warmup_requests", "warmup"),
    ("flush_cache", "flush"),
    ("override_payload_digest", "override"),
    ("payload_digest", "payload"),
    ("sampling", "sampling"),
    ("goodput_slo", "slo"),
    ("model", "model"),
)


def _format_disambig_value(field: str, val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return "on" if val else "off"
    if isinstance(val, float):
        return f"{val:g}"
    if isinstance(val, (list, tuple)):
        return ",".join(str(x) for x in val) if val else None
    if isinstance(val, Mapping):
        if not val:
            return None
        return ",".join(f"{k}={val[k]}" for k in sorted(val.keys()))
    s = str(val)
    if field in {"payload_digest", "override_payload_digest"} and len(s) > 15:
        s = s.split(":")[-1][:8]
    return s


def _assign_entry_identities(
    *,
    baseline_strict: Mapping[tuple[Any, ...], dict[str, Any]],
    baseline_legacy: Mapping[tuple[Any, ...], dict[str, Any]],
    candidate_strict: Mapping[tuple[Any, ...], dict[str, Any]] | None = None,
    candidate_legacy: Mapping[tuple[Any, ...], dict[str, Any]] | None = None,
) -> None:
    """Attach stable row_id, display_load_key, and side/tier-aware load_key (F05)."""
    by_display: dict[str, dict[str, dict[str, Any]]] = {}
    sides_by_disp: dict[str, dict[str, set[str]]] = {}
    all_entries: list[dict[str, Any]] = []

    side_buckets: list[tuple[str, Mapping[tuple[Any, ...], dict[str, Any]]]] = [
        ("baseline", baseline_strict),
        ("baseline", baseline_legacy),
    ]
    if candidate_strict is not None:
        side_buckets.append(("candidate", candidate_strict))
    if candidate_legacy is not None:
        side_buckets.append(("candidate", candidate_legacy))

    for side, bucket in side_buckets:
        for entry in bucket.values():
            cond = entry["cond"]
            rid = _perf_row_id(cond)
            disp = _format_load_key_id(cond)
            entry["row_id"] = rid
            entry["display_load_key"] = disp
            entry["load_key"] = disp
            all_entries.append(entry)
            by_display.setdefault(disp, {})[rid] = cond
            sides_by_disp.setdefault(disp, {}).setdefault(rid, set()).add(side)

    def _diff_fields_for(
        rids: Sequence[str],
        conds: Mapping[str, dict[str, Any]],
        ignored_unknowns: set[str],
    ) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for field, label in _DISAMBIG_FIELD_SPECS:
            if (
                field in ignored_unknowns
                or (field == "num_warmup_requests" and "warmup" in ignored_unknowns)
                or (field == "flush_cache" and "flush_cache" in ignored_unknowns)
            ):
                continue
            norm_vals = {_canonical_json(conds[r].get(field)) for r in rids}
            if len(norm_vals) > 1:
                out.append((field, label))
        return out

    def _build_suffix(
        cond: Mapping[str, Any], diff_specs: Sequence[tuple[str, str]]
    ) -> str:
        parts: list[str] = []
        for field, label in diff_specs:
            fval = _format_disambig_value(field, cond.get(field))
            parts.append(f"{label}={fval if fval is not None else 'none'}")
        return " · ".join(parts)

    for disp, conds_by_rid in by_display.items():
        if len(conds_by_rid) <= 1:
            continue
        strict_rids = [
            rid for rid, c in conds_by_rid.items() if not c.get("unknown_fields")
        ]
        legacy_rids = [
            rid for rid, c in conds_by_rid.items() if c.get("unknown_fields")
        ]
        rid_sides = sides_by_disp[disp]

        # Opposite-side single strict-vs-legacy pair merges into 1 row; keep concise display key.
        if (
            len(strict_rids) == 1
            and len(legacy_rids) == 1
            and _legacy_load_point_key(conds_by_rid[strict_rids[0]])
            == _legacy_load_point_key(conds_by_rid[legacy_rids[0]])
            and rid_sides[strict_rids[0]].isdisjoint(rid_sides[legacy_rids[0]])
        ):
            continue

        resolved_by_rid: dict[str, str] = {}
        seen_keys: dict[str, list[str]] = {}

        # Disambiguate strict entries strictly among themselves (never suppressed by legacy unknown_fields)
        if len(strict_rids) == 1:
            rid = strict_rids[0]
            resolved_by_rid[rid] = disp
            seen_keys.setdefault(disp, []).append(rid)
        elif len(strict_rids) >= 2:
            strict_diffs = _diff_fields_for(strict_rids, conds_by_rid, set())
            for rid in strict_rids:
                suffix = _build_suffix(conds_by_rid[rid], strict_diffs)
                ck = f"{disp} · {suffix}" if suffix else f"{disp} [{rid[-6:]}]"
                resolved_by_rid[rid] = ck
                seen_keys.setdefault(ck, []).append(rid)

        # Disambiguate legacy entries separately and tag them with [legacy]
        if len(legacy_rids) == 1:
            rid = legacy_rids[0]
            ck = f"{disp} [legacy]"
            resolved_by_rid[rid] = ck
            seen_keys.setdefault(ck, []).append(rid)
        elif len(legacy_rids) >= 2:
            leg_unknowns = {
                str(uf)
                for r in legacy_rids
                for uf in (conds_by_rid[r].get("unknown_fields") or ())
            }
            leg_diffs = _diff_fields_for(legacy_rids, conds_by_rid, leg_unknowns)
            for rid in legacy_rids:
                suffix = _build_suffix(conds_by_rid[rid], leg_diffs)
                ck = f"{disp} · {suffix} [legacy]" if suffix else f"{disp} [legacy]"
                resolved_by_rid[rid] = ck
                seen_keys.setdefault(ck, []).append(rid)

        for ck, rids in seen_keys.items():
            if len(rids) > 1:
                for rid in rids:
                    resolved_by_rid[rid] = f"{ck} [{rid[-6:]}]"
        for entry in all_entries:
            if entry["display_load_key"] == disp:
                entry["load_key"] = resolved_by_rid[entry["row_id"]]


def _entry_matches_exact(entry: Mapping[str, Any], workload_filter: str) -> bool:
    """Exact workload / row_id / load_key selection matcher (F05)."""
    cond = entry["cond"]
    wl_exact = workload_filter.strip().lower()
    exact_candidates = {
        str(x).strip().lower()
        for x in (
            cond.get("workload_name"),
            cond.get("display_workload"),
            entry.get("display_load_key"),
            entry.get("load_key"),
            entry.get("row_id"),
            _perf_row_id(cond, is_legacy=True),
            cond.get("dataset") if not cond.get("workload_name") else None,
        )
        if x
    }
    return wl_exact in exact_candidates


def _entry_matches_fuzzy(entry: Mapping[str, Any], workload_q: str) -> bool:
    """Case-insensitive substring matcher for fuzzy workload search or legacy fallback (F05)."""
    cond = entry["cond"]
    wl_sub = workload_q.strip().lower()
    fuzzy_candidates = (
        str(cond.get("workload_name") or "").lower(),
        str(cond.get("display_workload") or "").lower(),
        str(cond.get("dataset") or "").lower(),
        str(entry.get("display_load_key") or "").lower(),
        str(entry.get("load_key") or "").lower(),
        str(entry.get("row_id") or "").lower(),
    )
    return any(wl_sub in c for c in fuzzy_candidates if c)


def _entry_matches_workload(
    entry: Mapping[str, Any],
    *,
    workload_filter: str | None = None,
    workload_q: str | None = None,
) -> bool:
    """Separate exact workload/row selection (`workload`) from fuzzy search (`workload_q`) (F05)."""
    if workload_filter and not _entry_matches_exact(entry, workload_filter):
        return False
    if workload_q and not _entry_matches_fuzzy(entry, workload_q):
        return False
    return True


def _explain_mismatch(
    item_cond: Mapping[str, Any],
    other_conds: Sequence[Mapping[str, Any]],
    side: str,
) -> tuple[str, str]:
    """Identify the closest non-matching condition on the opposite side to explain why."""
    default_code = "only_in_baseline" if side == "baseline" else "only_in_candidate"
    default_msg = "仅存在于基线会话" if side == "baseline" else "仅存在于候选会话"
    if not other_conds:
        return default_code, default_msg

    i_norm = item_cond["norm_conditions"]
    # Look for partial overlaps (same concurrency or same QPS) to give precise reasons.
    for other in other_conds:
        if item_cond["subcommand"] != other["subcommand"]:
            continue
        o_norm = other["norm_conditions"]
        same_mc = (
            item_cond["max_concurrency"] is not None
            and item_cond["max_concurrency"] == other["max_concurrency"]
            and item_cond["request_rate"] == other["request_rate"]
        )
        same_qps = (
            item_cond["request_rate"] is not None
            and item_cond["request_rate"] == other["request_rate"]
        )
        if same_mc or same_qps:
            if item_cond["model"] != other["model"]:
                return (
                    "model_mismatch",
                    f"模型不一致（{item_cond['model'] or '未知'} vs {other['model'] or '未知'}）",
                )
            if same_qps and item_cond["max_concurrency"] != other["max_concurrency"]:
                return (
                    "max_concurrency_mismatch",
                    f"同 QPS ({item_cond['request_rate']:g}) 但并发上限不同（{item_cond['max_concurrency'] or '不限'} vs {other['max_concurrency'] or '不限'}）",
                )
            if i_norm["dataset"] != o_norm["dataset"]:
                return (
                    "dataset_mismatch",
                    f"同负载档位但数据集不同（{i_norm['dataset']} vs {o_norm['dataset']}）",
                )
            if i_norm["input_len"] != o_norm["input_len"]:
                return (
                    "input_len_mismatch",
                    f"同负载档位但输入长度不同（{i_norm['input_len']} vs {o_norm['input_len']}）",
                )
            if i_norm["output_len"] != o_norm["output_len"]:
                return (
                    "output_len_mismatch",
                    f"同负载档位但输出长度不同（{i_norm['output_len']} vs {o_norm['output_len']}）",
                )
            if i_norm["cache_ratio"] != o_norm["cache_ratio"]:
                return (
                    "cache_ratio_mismatch",
                    f"同负载档位但缓存比例不同（{i_norm['cache_ratio']} vs {o_norm['cache_ratio']}）",
                )
            if i_norm["random_range_ratio"] != o_norm["random_range_ratio"]:
                return (
                    "random_range_ratio_mismatch",
                    f"同负载档位但随机长度范围不同（{i_norm['random_range_ratio']} vs {o_norm['random_range_ratio']}）",
                )
            if i_norm["num_requests"] != o_norm["num_requests"]:
                return (
                    "num_requests_mismatch",
                    f"同负载档位但请求数不同（{i_norm['num_requests']} vs {o_norm['num_requests']}）",
                )
            if i_norm["payload_digest"] != o_norm["payload_digest"]:
                return (
                    "payload_digest_mismatch",
                    f"请求负载摘要 payload_digest 不同（{i_norm['payload_digest']} vs {o_norm['payload_digest']}）",
                )
            if i_norm["override_payload_digest"] != o_norm["override_payload_digest"]:
                return (
                    "override_payload_digest_mismatch",
                    f"覆盖参数摘要 override_payload_digest 不同（{i_norm['override_payload_digest']} vs {o_norm['override_payload_digest']}）",
                )
            if i_norm["flush_cache"] != o_norm["flush_cache"]:
                return (
                    "flush_cache_mismatch",
                    f"清缓存策略 flush_cache 不同（{i_norm['flush_cache']} vs {o_norm['flush_cache']}）",
                )
            if i_norm["warmup"] != o_norm["warmup"]:
                return (
                    "warmup_mismatch",
                    f"预热配置 warmup 不同（{i_norm['warmup']} vs {o_norm['warmup']}）",
                )
            if i_norm["seed"] != o_norm["seed"]:
                return (
                    "seed_mismatch",
                    f"随机种子 seed 不同（{i_norm['seed']} vs {o_norm['seed']}）",
                )
            if i_norm["burstiness"] != o_norm["burstiness"]:
                return (
                    "burstiness_mismatch",
                    f"到达分布 burstiness 不同（{i_norm['burstiness']} vs {o_norm['burstiness']}）",
                )
    return default_code, default_msg


def _extract_run_metrics(run: Mapping[str, Any]) -> dict[str, Any]:
    summary = run.get("summary") or {}
    metrics = run.get("metrics") or {}
    telemetry_summary = (run.get("telemetry") or {}).get("summary") or {}

    total_req = summary.get("total_requests")
    succ_req = summary.get("successful_requests")
    fail_req = summary.get("failed_requests")
    if isinstance(total_req, int) and total_req > 0 and isinstance(fail_req, int):
        failure_rate: float | None = fail_req / total_req
    elif isinstance(total_req, int) and total_req > 0 and isinstance(succ_req, int):
        failure_rate = max(0, total_req - succ_req) / total_req
    else:
        failure_rate = None

    has_goodput = summary.get("request_goodput_rps") is not None
    run_status = run.get("status")
    if not run_status:
        if isinstance(total_req, int) and isinstance(succ_req, int):
            if total_req <= 0 or succ_req <= 0:
                run_status = "error"
            elif succ_req < total_req:
                run_status = "partial"
            else:
                run_status = "ok"
        else:
            run_status = "ok"

    def _stat_map(metric_key: str) -> dict[str, float | None]:
        src = metrics.get(metric_key)
        if not isinstance(src, Mapping):
            return {"mean": None, "p50": None, "p95": None, "p99": None}
        # Never fallback missing p95 to mean!
        return {
            "mean": _finite(src.get("mean")),
            "p50": _finite(src.get("p50")),
            "p95": _finite(src.get("p95")),
            "p99": _finite(src.get("p99")),
        }

    return {
        "run_id": run.get("run_id"),
        "job_id": run.get("job_id"),
        "round": run.get("round") or 1,
        "status": run_status,
        "incomplete_reason": run.get("incomplete_reason"),
        "created_at": _finite(run.get("created_at")),
        "total_requests": total_req,
        "successful_requests": succ_req,
        "failed_requests": fail_req,
        "failure_rate": failure_rate,
        "output_throughput_tps": _finite(summary.get("output_throughput_tps")),
        "total_token_throughput_tps": _finite(
            summary.get("total_token_throughput_tps")
        ),
        "request_throughput_rps": _finite(summary.get("request_throughput_rps")),
        "has_goodput": has_goodput,
        "request_goodput_rps": (
            _finite(summary.get("request_goodput_rps")) if has_goodput else None
        ),
        "request_goodput_pct": (
            _finite(summary.get("request_goodput_pct")) if has_goodput else None
        ),
        "global_cache_ratio_pct": _finite(summary.get("global_cache_ratio_pct")),
        "ttft_ms": _stat_map("ttft_ms"),
        "tpot_ms": _stat_map("tpot_ms"),
        "itl_ms": _stat_map("itl_ms"),
        "latency_ms": _stat_map("latency_ms"),
        "kv_cache_peak_pct": _finite(telemetry_summary.get("kv_cache_peak_pct")),
        "max_waiting_reqs": _finite(telemetry_summary.get("max_waiting_reqs")),
        "max_running_reqs": _finite(telemetry_summary.get("max_running_reqs")),
    }


def _aggregate_rounds(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate repeated rounds via order-independent median."""
    extracted = [_extract_run_metrics(r) for r in runs]
    # Deterministic ordering for round details output
    extracted.sort(
        key=lambda x: (
            x.get("round") or 0,
            x.get("created_at") or 0.0,
            str(x.get("run_id") or ""),
        )
    )

    def _med_field(key: str) -> float | None:
        vals = [r[key] for r in extracted if r.get(key) is not None]
        return _median(vals)

    def _med_nested(metric_key: str, stat_key: str) -> float | None:
        vals = [
            r[metric_key][stat_key]
            for r in extracted
            if r.get(metric_key, {}).get(stat_key) is not None
        ]
        return _median(vals)

    def _range_field(key: str) -> dict[str, float | None] | None:
        vals = [r[key] for r in extracted if r.get(key) is not None]
        if not vals:
            return None
        return {"min": _round_num(min(vals), 4), "max": _round_num(max(vals), 4)}

    statuses = {r["status"] for r in extracted}
    if "error" in statuses and len(statuses) == 1:
        agg_status = "error"
    elif "error" in statuses or "partial" in statuses:
        agg_status = "partial"
    else:
        agg_status = "ok"

    reasons = [
        str(r["incomplete_reason"]) for r in extracted if r.get("incomplete_reason")
    ]
    if agg_status != "ok" and not reasons:
        total_f = sum(r.get("failed_requests") or 0 for r in extracted)
        total_t = sum(r.get("total_requests") or 0 for r in extracted)
        reasons.append(f"包含失败请求 ({total_f}/{total_t})")

    all_have_goodput = bool(extracted) and all(r["has_goodput"] for r in extracted)

    raw_out_tps = _med_field("output_throughput_tps")
    raw_tot_tps = _med_field("total_token_throughput_tps")
    raw_req_rps = _med_field("request_throughput_rps")
    raw_gp_rps = _med_field("request_goodput_rps") if all_have_goodput else None
    raw_gp_pct = _med_field("request_goodput_pct") if all_have_goodput else None
    raw_fail_rate = _med_field("failure_rate")
    raw_kv = _med_field("kv_cache_peak_pct")

    raw_latency_metrics: dict[str, dict[str, float | None]] = {}
    latency_metrics: dict[str, dict[str, float | None]] = {}
    for mkey in ("ttft_ms", "tpot_ms", "itl_ms", "latency_ms"):
        raw_latency_metrics[mkey] = {
            skey: _med_nested(mkey, skey) for skey in ("mean", "p50", "p95", "p99")
        }
        latency_metrics[mkey] = {
            skey: _round_num(raw_latency_metrics[mkey][skey], 4)
            for skey in ("mean", "p50", "p95", "p99")
        }

    raw_round_numbers = [
        int(r["round"]) if isinstance(r.get("round"), int) and r["round"] >= 1 else idx
        for idx, r in enumerate(extracted, start=1)
    ]
    declared_repeats: list[int] = []
    for raw_r in runs:
        snap = (
            raw_r.get("config_snapshot")
            if isinstance(raw_r.get("config_snapshot"), Mapping)
            else {}
        )
        rep = snap.get("repeat")
        if isinstance(rep, int) and not isinstance(rep, bool) and rep >= 1:
            declared_repeats.append(rep)
    expected_rounds = max(declared_repeats) if declared_repeats else None

    return {
        "rounds": len(extracted),
        "raw_round_numbers": raw_round_numbers,
        "expected_rounds": expected_rounds,
        "run_ids": [r["run_id"] for r in extracted if r.get("run_id")],
        "job_ids": sorted({r["job_id"] for r in extracted if r.get("job_id")}),
        "status": agg_status,
        "incomplete_reasons": reasons,
        "output_throughput_tps": _round_num(raw_out_tps, 4),
        "output_throughput_range": _range_field("output_throughput_tps"),
        "total_token_throughput_tps": _round_num(raw_tot_tps, 4),
        "request_throughput_rps": _round_num(raw_req_rps, 4),
        "has_goodput": all_have_goodput,
        "request_goodput_rps": _round_num(raw_gp_rps, 4) if all_have_goodput else None,
        "request_goodput_pct": _round_num(raw_gp_pct, 4) if all_have_goodput else None,
        "failure_rate": _round_num(raw_fail_rate, 6),
        "metrics": latency_metrics,
        "kv_cache_peak_pct": _round_num(raw_kv, 2),
        "max_waiting_reqs": _round_num(_med_field("max_waiting_reqs"), 2),
        "max_running_reqs": _round_num(_med_field("max_running_reqs"), 2),
        "round_details": extracted,
        "_raw": {
            "output_throughput_tps": raw_out_tps,
            "total_token_throughput_tps": raw_tot_tps,
            "request_throughput_rps": raw_req_rps,
            "request_goodput_rps": raw_gp_rps,
            "request_goodput_pct": raw_gp_pct,
            "failure_rate": raw_fail_rate,
            "kv_cache_peak_pct": raw_kv,
            "metrics": raw_latency_metrics,
        },
    }


def _group_side_runs(
    session: Mapping[str, Any],
    *,
    job_id_filter: str | None = None,
) -> tuple[
    dict[tuple[Any, ...], dict[str, Any]],
    dict[tuple[Any, ...], dict[str, Any]],
    list[dict[str, Any]],
]:
    """Group bench runs into strict-comparable and legacy-incomplete buckets."""
    bench_runs = [
        r
        for r in (session.get("bench_runs") or [])
        if r.get("subcommand", "bench") == "bench"
    ]
    if job_id_filter:
        bench_runs = [r for r in bench_runs if r.get("job_id") == job_id_filter]

    # Map bucket -> key -> submission_key -> list[(run, cond)]
    by_strict: dict[
        tuple[Any, ...], dict[str, list[tuple[Mapping[str, Any], dict[str, Any]]]]
    ] = {}
    by_legacy: dict[
        tuple[Any, ...], dict[str, list[tuple[Mapping[str, Any], dict[str, Any]]]]
    ] = {}
    for run in bench_runs:
        cond = _extract_run_conditions(run, session)
        sub_key = str(run.get("job_id") or "__ingested__")
        if cond["unknown_fields"]:
            lkey = _legacy_load_point_key(cond)
            by_legacy.setdefault(lkey, {}).setdefault(sub_key, []).append((run, cond))
        else:
            lkey = _load_point_key(cond)
            by_strict.setdefault(lkey, {}).setdefault(sub_key, []).append((run, cond))

    ambiguities: list[dict[str, Any]] = []

    def _collapse_bucket(
        bucket: dict[
            tuple[Any, ...], dict[str, list[tuple[Mapping[str, Any], dict[str, Any]]]]
        ]
    ) -> dict[tuple[Any, ...], dict[str, Any]]:
        selected: dict[tuple[Any, ...], dict[str, Any]] = {}
        for lkey, sub_groups in bucket.items():
            ordered_groups = sorted(
                sub_groups.items(),
                key=lambda kv: (
                    max((_finite(r.get("created_at")) or 0.0) for r, _ in kv[1]),
                    kv[0],
                ),
                reverse=True,
            )
            chosen_sub_key, chosen_pairs = ordered_groups[0]
            chosen_runs = [r for r, _ in chosen_pairs]
            chosen_cond = chosen_pairs[0][1]
            rid = _perf_row_id(chosen_cond)

            if len(ordered_groups) > 1 and not job_id_filter:
                ambiguities.append(
                    {
                        "kind": "performance",
                        "session_id": session["session_id"],
                        "row_id": rid,
                        "load_key": _format_load_key_id(chosen_cond),
                        "selected_job_id": (
                            None if chosen_sub_key == "__ingested__" else chosen_sub_key
                        ),
                        "reason": "同一会话在该负载点存在多次独立提交，默认采用最新一次，可通过 baseline_job_id / candidate_job_id 指定",
                        "submissions": [
                            {
                                "job_id": None if sk == "__ingested__" else sk,
                                "rounds": len(pairs),
                                "run_ids": [r.get("run_id") for r, _ in pairs],
                                "latest_at": max(
                                    (_finite(r.get("created_at")) or 0.0)
                                    for r, _ in pairs
                                ),
                            }
                            for sk, pairs in ordered_groups
                        ],
                    }
                )

            selected[lkey] = {
                "cond": chosen_cond,
                "agg": _aggregate_rounds(chosen_runs),
                "selected_job_id": (
                    None if chosen_sub_key == "__ingested__" else chosen_sub_key
                ),
                "row_id": rid,
                "display_load_key": _format_load_key_id(chosen_cond),
                "load_key": _format_load_key_id(chosen_cond),
            }
        return selected

    return _collapse_bucket(by_strict), _collapse_bucket(by_legacy), ambiguities


def compute_pareto_frontier(
    points: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Compute true mathematical non-dominated Pareto frontier on (speed, throughput).

    A point P is Pareto-optimal iff no other point Q has ``Q.speed >= P.speed``
    AND ``Q.throughput >= P.throughput`` with at least one strict inequality.
    """
    valid: list[dict[str, Any]] = []
    for p in points:
        sp = _finite(p.get("single_user_tps"))
        tp = _finite(p.get("output_throughput_tps"))
        if sp is not None and tp is not None and sp > 0 and tp > 0:
            valid.append(dict(p))

    out: list[dict[str, Any]] = []
    for idx, p in enumerate(valid):
        ps = float(p["single_user_tps"])
        pt = float(p["output_throughput_tps"])
        dominated = False
        for jdx, q in enumerate(valid):
            if idx == jdx:
                continue
            qs = float(q["single_user_tps"])
            qt = float(q["output_throughput_tps"])
            if qs >= ps and qt >= pt and (qs > ps or qt > pt):
                dominated = True
                break
        p["is_pareto"] = not dominated
        out.append(p)

    out.sort(key=lambda x: (x["single_user_tps"], x["output_throughput_tps"]))
    return out


def _compute_side_peaks(
    grouped: Mapping[tuple[Any, ...], Mapping[str, Any]], stat: str
) -> dict[str, Any]:
    peak_tps_item: dict[str, Any] | None = None
    min_tpot_item: dict[str, Any] | None = None
    for entry in grouped.values():
        cond = entry["cond"]
        agg = entry["agg"]
        tps = agg.get("output_throughput_tps")
        if tps is not None and (peak_tps_item is None or tps > peak_tps_item["value"]):
            peak_tps_item = {
                "value": tps,
                "unit": "tok/s",
                "workload": cond["display_workload"],
                "row_id": entry.get("row_id") or _perf_row_id(cond),
                "load_key": entry.get("load_key") or _format_load_key_id(cond),
                "max_concurrency": cond["max_concurrency"],
                "request_rate": cond["request_rate"],
                "rounds": agg["rounds"],
                "run_ids": agg["run_ids"],
            }
        tpot = (agg.get("metrics") or {}).get("tpot_ms", {}).get(stat)
        if (
            tpot is not None
            and tpot > 0
            and (min_tpot_item is None or tpot < min_tpot_item["value"])
        ):
            min_tpot_item = {
                "value": tpot,
                "stat": stat,
                "unit": "ms",
                "workload": cond["display_workload"],
                "row_id": entry.get("row_id") or _perf_row_id(cond),
                "load_key": entry.get("load_key") or _format_load_key_id(cond),
                "max_concurrency": cond["max_concurrency"],
                "request_rate": cond["request_rate"],
                "rounds": agg["rounds"],
                "run_ids": agg["run_ids"],
            }
    return {
        "peak_output_throughput": peak_tps_item,
        "min_tpot": min_tpot_item,
    }


def _compute_config_diffs(
    base_session: Mapping[str, Any], cand_session: Mapping[str, Any]
) -> list[dict[str, Any]]:
    base_args = {
        **(
            redact_secrets(
                (base_session.get("server_info") or {}).get("server_args") or {}
            )
        ),
        **(redact_secrets(base_session.get("labels") or {})),
    }
    cand_args = {
        **(
            redact_secrets(
                (cand_session.get("server_info") or {}).get("server_args") or {}
            )
        ),
        **(redact_secrets(cand_session.get("labels") or {})),
    }
    if base_session.get("model") is not None or cand_session.get("model") is not None:
        base_args.setdefault("model", base_session.get("model"))
        cand_args.setdefault("model", cand_session.get("model"))
    if (
        base_session.get("revision") is not None
        or cand_session.get("revision") is not None
    ):
        base_args.setdefault("revision", base_session.get("revision"))
        cand_args.setdefault("revision", cand_session.get("revision"))

    diffs: list[dict[str, Any]] = []
    for key in sorted(set(base_args) | set(cand_args)):
        bv = base_args.get(key)
        cv = cand_args.get(key)
        if bv != cv:
            diffs.append({"key": key, "baseline": bv, "candidate": cv})
    return diffs


def _is_logits_capture(ev: Mapping[str, Any] | None) -> bool:
    if not ev or ev.get("eval_type") != "logits":
        return False
    snap = (
        ev.get("config_snapshot")
        if isinstance(ev.get("config_snapshot"), Mapping)
        else {}
    )
    summ = ev.get("summary") if isinstance(ev.get("summary"), Mapping) else {}
    return (
        str(snap.get("reference_mode") or summ.get("reference_mode") or "") == "capture"
    )


def _compare_studio_logits_captures(
    b_eval: Mapping[str, Any],
    c_eval: Mapping[str, Any],
    cases_loader: Callable[[str], list[dict[str, Any]]] | None,
) -> dict[str, Any]:
    """Compare two capture-only logits runs offline using pure Python."""
    from ai_infra_bench.correctness.logits import (
        LogProbResult,
        TokenLogProb,
        TopLogProb,
        compare_results,
        serialize_comparison,
    )

    b_snap = (
        b_eval.get("config_snapshot")
        if isinstance(b_eval.get("config_snapshot"), Mapping)
        else {}
    )
    c_snap = (
        c_eval.get("config_snapshot")
        if isinstance(c_eval.get("config_snapshot"), Mapping)
        else {}
    )
    b_summ = b_eval.get("summary") if isinstance(b_eval.get("summary"), Mapping) else {}
    c_summ = c_eval.get("summary") if isinstance(c_eval.get("summary"), Mapping) else {}

    def _norm_val(v: Any) -> Any:
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            fv = _finite(v)
            return round(fv, 9) if fv is not None else None
        if isinstance(v, Mapping):
            return {str(k): _norm_val(val) for k, val in sorted(v.items())}
        if isinstance(v, list):
            return [_norm_val(item) for item in v]
        return v

    mismatch_parts: list[str] = []
    if b_snap.get("model") != c_snap.get("model"):
        mismatch_parts.append(f"model ({b_snap.get('model')} vs {c_snap.get('model')})")
    b_pd = b_snap.get("prompt_digest") or b_summ.get("prompt_digest")
    c_pd = c_snap.get("prompt_digest") or c_summ.get("prompt_digest")
    if (b_pd or c_pd) and b_pd != c_pd:
        mismatch_parts.append("prompt")
    b_mt = b_snap.get("max_tokens")
    c_mt = c_snap.get("max_tokens")
    if (b_mt is not None or c_mt is not None) and b_mt != c_mt:
        mismatch_parts.append(f"max_tokens ({b_mt} vs {c_mt})")
    b_tk = b_snap.get("top_logprobs")
    c_tk = c_snap.get("top_logprobs")
    if (b_tk is not None or c_tk is not None) and b_tk != c_tk:
        mismatch_parts.append(f"top_logprobs ({b_tk} vs {c_tk})")
    # Seed comparability (preserves explicit 0 vs None vs other integers, F02)
    b_seed = b_snap.get("seed")
    c_seed = c_snap.get("seed")
    if b_seed != c_seed:
        mismatch_parts.append(f"seed ({b_seed} vs {c_seed})")
    # Sampling / output-affecting request params comparability (tolerances are handled separately!)
    b_samp_raw = (
        b_snap.get("sampling") if isinstance(b_snap.get("sampling"), Mapping) else {}
    )
    c_samp_raw = (
        c_snap.get("sampling") if isinstance(c_snap.get("sampling"), Mapping) else {}
    )
    b_samp = _norm_val(b_samp_raw)
    c_samp = _norm_val(c_samp_raw)
    if b_samp != c_samp:
        all_sk = sorted(set(b_samp.keys()) | set(c_samp.keys()))
        diff_sk = [
            f"sampling.{sk} ({b_samp.get(sk)} vs {c_samp.get(sk)})"
            for sk in all_sk
            if b_samp.get(sk) != c_samp.get(sk)
        ]
        mismatch_parts.extend(diff_sk or ["sampling"])
    elif (
        b_snap.get("override_payload_digest")
        and c_snap.get("override_payload_digest")
        and b_snap.get("override_payload_digest")
        != c_snap.get("override_payload_digest")
    ):
        mismatch_parts.append("override_payload")

    if mismatch_parts:
        warn = f"两侧 Logits 采集条件不一致（{', '.join(mismatch_parts)}），无法离线配对校验"
        return {
            "passed": None,
            "reference_matches_baseline": False,
            "reference_warning": warn,
            "reference_source": "offline_capture",
            "summary": redact_secrets(dict(c_summ)),
        }

    b_tokens_raw = b_summ.get("tokens")
    if not isinstance(b_tokens_raw, list) and cases_loader is not None:
        b_tokens_raw = cases_loader(str(b_eval["eval_id"]))
    c_tokens_raw = c_summ.get("tokens")
    if not isinstance(c_tokens_raw, list) and cases_loader is not None:
        c_tokens_raw = cases_loader(str(c_eval["eval_id"]))

    if not b_tokens_raw or not c_tokens_raw:
        warn = "Logits 采集记录缺少 token logprob 明细，无法完成离线对比"
        return {
            "passed": None,
            "reference_matches_baseline": False,
            "reference_warning": warn,
            "reference_source": "offline_capture",
            "summary": redact_secrets(dict(c_summ)),
        }

    def _to_lp(
        label: str, toks_raw: Sequence[Mapping[str, Any]], summ_obj: Mapping[str, Any]
    ) -> Any:
        toks = []
        for t in toks_raw:
            if not isinstance(t, Mapping) or t.get("logprob") is None:
                continue
            tok_str = t["token_text"] if "token_text" in t else t.get("token", "")
            t_bytes = tuple(t["bytes"]) if isinstance(t.get("bytes"), list) else None
            tops = tuple(
                TopLogProb(
                    str(
                        cand["token_text"]
                        if "token_text" in cand
                        else cand.get("token", "")
                    ),
                    float(cand["logprob"]),
                    (
                        tuple(cand["bytes"])
                        if isinstance(cand.get("bytes"), list)
                        else None
                    ),
                )
                for cand in (t.get("top_logprobs") or [])
                if isinstance(cand, Mapping) and cand.get("logprob") is not None
            )
            toks.append(TokenLogProb(str(tok_str), float(t["logprob"]), tops, t_bytes))
        return LogProbResult(
            base_url=label,
            tokens=tuple(toks),
            mode=str(summ_obj.get("mode") or "generate"),
            endpoint=str(summ_obj.get("endpoint") or "/v1/chat/completions"),
            finish_reason=summ_obj.get("finish_reason"),
            case_name="default",
        )

    b_lp = _to_lp(str(b_eval["eval_id"]), b_tokens_raw, b_summ)
    c_lp = _to_lp(str(c_eval["eval_id"]), c_tokens_raw, c_summ)
    tols = (
        c_summ.get("tolerances")
        if isinstance(c_summ.get("tolerances"), Mapping)
        else {}
    )
    rtol = (
        float(c_snap["rtol"])
        if c_snap.get("rtol") is not None
        else float(tols.get("rtol") or 0.0)
    )
    atol = (
        float(c_snap["atol"])
        if c_snap.get("atol") is not None
        else float(tols.get("atol") if tols.get("atol") is not None else 1e-2)
    )
    cmp_top = bool(
        any(t.top_logprobs for t in b_lp.tokens)
        and any(t.top_logprobs for t in c_lp.tokens)
    )
    cmp_res = compare_results(
        b_lp, c_lp, rtol=rtol, atol=atol, compare_top_logprobs=cmp_top
    )
    ser = serialize_comparison(cmp_res, rtol=rtol, atol=atol)
    ser.pop("positions", None)
    ser["reference_mode"] = "offline_capture"
    ser["ref_eval_id"] = b_eval["eval_id"]
    return {
        "passed": bool(ser["passed"]),
        "reference_matches_baseline": True,
        "reference_warning": None,
        "reference_source": "offline_capture",
        "summary": redact_secrets(ser),
    }


def _verify_studio_numerical_provenance(
    cand_eval: Mapping[str, Any],
    base_session: Mapping[str, Any],
    cand_session: Mapping[str, Any],
) -> tuple[bool, str | None, dict[str, Any]]:
    """Verify whether a numerical check proves it compared selected candidate vs baseline."""
    snap = (
        cand_eval.get("config_snapshot")
        if isinstance(cand_eval.get("config_snapshot"), Mapping)
        else {}
    )
    summ = (
        cand_eval.get("summary")
        if isinstance(cand_eval.get("summary"), Mapping)
        else {}
    )
    prov_block = (
        summ.get("reference_provenance")
        if isinstance(summ.get("reference_provenance"), Mapping)
        else {}
    )

    ref_url = (
        prov_block.get("ref_base_url")
        or cand_eval.get("ref_base_url")
        or snap.get("ref_base_url")
        or summ.get("reference_url")
    )
    ref_mode = str(
        prov_block.get("reference_mode")
        or snap.get("reference_mode")
        or summ.get("reference_mode")
        or ("live" if ref_url else "unknown")
    )
    ref_sid = prov_block.get("ref_session_id") or snap.get("ref_session_id")
    ref_rev = prov_block.get("ref_revision") or snap.get("ref_revision")
    ref_eid = prov_block.get("ref_eval_id") or snap.get("ref_eval_id")
    ref_digest = prov_block.get("ref_file_digest") or snap.get("ref_file_digest")

    provenance = {
        "reference_mode": ref_mode,
        "ref_base_url": sanitize_url(str(ref_url)) if ref_url else None,
        "ref_session_id": ref_sid,
        "ref_revision": ref_rev,
        "ref_eval_id": ref_eid,
        "ref_file_digest": ref_digest,
    }

    if ref_mode == "capture":
        return (
            False,
            "仅采集目标 Logits，缺少基线参考或基线采集记录，未判定",
            provenance,
        )

    base_eval_ids = {
        str(e.get("eval_id"))
        for e in (base_session.get("correctness_runs") or [])
        if e.get("eval_id")
    }
    if ref_eid is not None:
        if str(ref_eid) in base_eval_ids:
            return True, None, provenance
        return False, f"参考采集记录 ID ({ref_eid}) 不属于当前所选基线会话", provenance

    if ref_sid is not None:
        if str(ref_sid) == str(cand_session["session_id"]) and str(
            base_session["session_id"]
        ) != str(cand_session["session_id"]):
            return False, "数值校验参考会话指向候选自身，缺少独立基线对照", provenance
        if str(ref_sid) != str(base_session["session_id"]):
            return (
                False,
                f"数值校验实际参考会话 ({ref_sid}) 与当前所选基线会话 ({base_session['session_id']}) 不一致",
                provenance,
            )

    if ref_rev is not None and base_session.get("revision") is not None:
        if str(ref_rev) != str(base_session["revision"]):
            return (
                False,
                f"数值校验实际参考版本 ({ref_rev}) 与当前所选基线版本 ({base_session['revision']}) 不一致",
                provenance,
            )

    if ref_digest is not None:
        base_digests = {
            str(
                (e.get("config_snapshot") or {}).get("ref_file_digest")
                or (e.get("summary") or {}).get("capture_digest")
            )
            for e in (base_session.get("correctness_runs") or [])
            if (e.get("config_snapshot") or {}).get("ref_file_digest")
            or (e.get("summary") or {}).get("capture_digest")
        }
        if base_digests:
            if str(ref_digest) in base_digests:
                return True, None, provenance
            return (
                False,
                f"参考文件摘要 ({ref_digest}) 与当前基线会话不匹配",
                provenance,
            )

    if ref_url:
        norm_ref = sanitize_url(str(ref_url))
        b_url = base_session.get("base_url")
        c_url = cand_session.get("base_url")
        norm_base = (
            sanitize_url(str(b_url))
            if b_url and not str(b_url).startswith("push://")
            else None
        )
        norm_cand = (
            sanitize_url(str(c_url))
            if c_url and not str(c_url).startswith("push://")
            else None
        )
        if norm_base is None:
            if ref_sid and str(ref_sid) == str(base_session["session_id"]):
                return True, None, provenance
            return (
                False,
                "基线会话缺少可核实的服务地址，无法验证数值校验参考来源",
                provenance,
            )
        if norm_ref != norm_base:
            return (
                False,
                f"数值校验实际参考端点 ({norm_ref}) 与当前所选基线会话地址 ({norm_base}) 不一致",
                provenance,
            )
        if norm_cand == norm_base:
            has_sid_proof = bool(
                ref_sid and str(ref_sid) == str(base_session["session_id"])
            )
            has_rev_proof = bool(
                ref_rev
                and base_session.get("revision")
                and str(ref_rev) == str(base_session["revision"])
                and str(base_session.get("revision"))
                != str(cand_session.get("revision"))
            )
            if has_sid_proof or has_rev_proof:
                return True, None, provenance
            return (
                False,
                f"基线与候选共用同一地址 ({norm_ref})，且缺少可区分版本的参考记录 ID / 会话 ID / 版本号 / 文件摘要，无法核实参考来源",
                provenance,
            )
        return True, None, provenance

    if ref_sid and str(ref_sid) == str(base_session["session_id"]):
        return True, None, provenance

    return False, "数值校验记录缺少参考来源信息，无法核实是否对应当前基线", provenance


def _reference_matches_session(
    ref_base_url: str | None, base_session: Mapping[str, Any] | None
) -> tuple[bool | None, str | None]:
    if not ref_base_url or not base_session:
        return None, None
    b_url = base_session.get("base_url")
    if not b_url or str(b_url).startswith("push://"):
        return None, None
    norm_ref = sanitize_url(str(ref_base_url))
    norm_base = sanitize_url(str(b_url))
    if norm_ref == norm_base:
        return True, None
    return (
        False,
        f"数值校验实际参考端点 ({norm_ref}) 与当前所选基线会话地址 ({norm_base}) 不一致",
    )


def _extract_dataset_condition_info(
    ev: Mapping[str, Any], session: Mapping[str, Any]
) -> dict[str, Any]:
    """Normalize dataset evaluation comparability conditions via shared core logic."""
    snap = (
        ev.get("config_snapshot")
        if isinstance(ev.get("config_snapshot"), Mapping)
        else {}
    )
    model_raw = snap.get("model") or ev.get("model") or session.get("model")
    model = str(model_raw).strip() if model_raw not in (None, "") else None
    suite_name = str(
        ev.get("suite_name")
        or snap.get("suite_name")
        or snap.get("dataset")
        or "dataset"
    )

    wl_in: dict[str, Any] = {
        "dataset": snap.get("dataset") or suite_name,
    }
    if ev.get("dataset_version") is not None:
        wl_in["dataset_version"] = ev.get("dataset_version")
    elif "dataset_version" in snap:
        wl_in["dataset_version"] = snap.get("dataset_version")
    if "num_shots" in snap:
        wl_in["num_shots"] = snap.get("num_shots")
    if "num_questions" in snap:
        wl_in["num_questions"] = snap.get("num_questions")
    if "prompt_template_digest" in snap:
        wl_in["prompt_template_digest"] = snap.get("prompt_template_digest")
    elif "prompt_template" in snap:
        wl_in["prompt_template_digest"] = compute_prompt_template_digest(
            snap.get("prompt_template")
        )
    if "sampling" in snap:
        wl_in["sampling"] = snap.get("sampling")
    elif "override_params" in snap:
        wl_in["override_params"] = snap.get("override_params")
    elif "override_payload" in snap:
        wl_in["override_payload"] = snap.get("override_payload")
    if "seed" in snap:
        wl_in["seed"] = snap.get("seed")

    norm = normalize_dataset_conditions(wl_in)
    unk = unknown_condition_fields(norm)
    sampling_key = (
        _canonical_json(norm["sampling"]) if norm["sampling"] != UNKNOWN else UNKNOWN
    )
    match_key = (
        "dataset",
        model,
        norm["dataset"],
        norm["dataset_version"],
        norm["num_shots"],
        norm["num_questions"],
        norm["prompt_template_digest"],
        sampling_key,
        norm["seed"],
    )
    return {
        "model": model,
        "suite_name": suite_name,
        "conditions": norm,
        "unknown_fields": unk,
        "is_legacy": bool(unk),
        "match_key": match_key,
        "sampling_key": sampling_key,
    }


def _dataset_conditions_compatible(
    left: Mapping[str, Any], right: Mapping[str, Any]
) -> bool:
    """True when no known dataset condition field conflicts between two sides."""
    if left["model"] != right["model"]:
        return False
    lc = left["conditions"]
    rc = right["conditions"]
    if lc["dataset"] != rc["dataset"]:
        return False
    for field in (
        "dataset_version",
        "num_shots",
        "num_questions",
        "prompt_template_digest",
        "sampling",
        "seed",
    ):
        lv = lc[field]
        rv = rc[field]
        if lv != UNKNOWN and rv != UNKNOWN and lv != rv:
            return False
    return True


def _explain_dataset_mismatch(
    target: Mapping[str, Any],
    others: Sequence[Mapping[str, Any]],
    side: str,
) -> tuple[str, str]:
    """Explain the most specific condition conflict for an unmatched dataset run."""
    other_label = "候选" if side == "baseline" else "基线"
    side_label = "基线" if side == "baseline" else "候选"
    ds_name = target["conditions"]["dataset"]
    same_ds = [o for o in others if o["conditions"]["dataset"] == ds_name]
    if not same_ds:
        return (
            f"only_in_{side}",
            f"数据集评测 {target['suite_name']} 仅存在于{side_label}会话，缺失{other_label}记录",
        )

    check_fields: tuple[tuple[str, str], ...] = (
        ("model", "模型"),
        ("dataset_version", "数据集版本"),
        ("num_shots", "示例数 (num_shots)"),
        ("num_questions", "题数 (num_questions)"),
        ("prompt_template_digest", "提示模板摘要"),
        ("sampling", "采样设置"),
        ("seed", "随机种子"),
    )

    def _get_val(info: Mapping[str, Any], fld: str) -> Any:
        return info["model"] if fld == "model" else info["conditions"][fld]

    best_diffs: list[tuple[str, str, Any, Any]] | None = None
    for cand_other in same_ds:
        diffs: list[tuple[str, str, Any, Any]] = []
        for fld, label in check_fields:
            v1 = _get_val(target, fld)
            v2 = _get_val(cand_other, fld)
            if v1 != v2:
                diffs.append((fld, label, v1, v2))
        if diffs and (best_diffs is None or len(diffs) < len(best_diffs)):
            best_diffs = diffs

    if best_diffs:
        primary_fld, primary_lbl, v1, v2 = best_diffs[0]
        parts = [f"{lbl}不一致（{v1} vs {v2}）" for _, lbl, v1, v2 in best_diffs]
        return (
            f"{primary_fld}_mismatch",
            f"数据集评测 {target['suite_name']} 条件冲突：{'；'.join(parts)}",
        )
    return (
        f"only_in_{side}",
        f"数据集评测 {target['suite_name']} 仅存在于{side_label}会话，缺失{other_label}记录",
    )


def _expand_dataset_submission_rounds(
    chosen_items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Expand either single-row summary.rounds or multi-row per-round DB records identically."""
    ordered_rows = sorted(
        chosen_items,
        key=lambda e: (
            int(e.get("round") or 1),
            _finite(e.get("created_at")) or 0.0,
            str(e.get("eval_id") or ""),
        ),
    )

    raw_round_entries: list[dict[str, Any]] = []
    expected_rounds: int | None = None
    for row in ordered_rows:
        summary = row.get("summary") if isinstance(row.get("summary"), Mapping) else {}
        snap = (
            row.get("config_snapshot")
            if isinstance(row.get("config_snapshot"), Mapping)
            else {}
        )
        rep_cand = (
            summary.get("repeat")
            if isinstance(summary.get("repeat"), int)
            else snap.get("repeat")
        )
        if isinstance(rep_cand, int) and rep_cand > 0:
            expected_rounds = max(expected_rounds or 0, rep_cand)

        summary_rounds = summary.get("rounds")
        if isinstance(summary_rounds, list) and summary_rounds:
            for r_idx, r_obj in enumerate(summary_rounds, start=1):
                if not isinstance(r_obj, Mapping):
                    continue
                rnum = int(r_obj.get("round") or r_idx)
                tot = r_obj.get("total_requests")
                if not isinstance(tot, int):
                    tot = r_obj.get("total")
                tot_i = int(tot) if isinstance(tot, int) else None
                corr = r_obj.get("correct_count")
                corr_i = int(corr) if isinstance(corr, int) else None
                wrong = r_obj.get("wrong_count")
                wrong_i = int(wrong) if isinstance(wrong, int) else None
                fail = r_obj.get("failed_requests")
                fail_i = int(fail) if isinstance(fail, int) else None
                trunc = r_obj.get("truncated_requests")
                trunc_i = int(trunc) if isinstance(trunc, int) else None

                c_rate = _finite(r_obj.get("correct_rate"))
                if c_rate is None and tot_i and corr_i is not None:
                    c_rate = corr_i / tot_i
                w_rate = _finite(r_obj.get("wrong_rate"))
                if w_rate is None and tot_i and wrong_i is not None:
                    w_rate = wrong_i / tot_i
                f_rate = _finite(r_obj.get("failed_rate"))
                if f_rate is None and tot_i and fail_i is not None:
                    f_rate = fail_i / tot_i
                t_rate = _finite(r_obj.get("truncated_rate"))
                if t_rate is None and tot_i and trunc_i is not None:
                    t_rate = trunc_i / tot_i

                raw_round_entries.append(
                    {
                        "round": rnum,
                        "eval_id": str(row["eval_id"]),
                        "job_id": row.get("job_id"),
                        "status": str(r_obj.get("status") or row.get("status") or "ok"),
                        "incomplete_reason": r_obj.get("incomplete_reason")
                        or row.get("incomplete_reason"),
                        "total_requests": tot_i,
                        "correct_count": corr_i,
                        "wrong_count": wrong_i,
                        "failed_requests": fail_i,
                        "truncated_requests": trunc_i,
                        "correct_rate": c_rate,
                        "wrong_rate": w_rate,
                        "failed_rate": f_rate,
                        "truncated_rate": t_rate,
                        "_row": row,
                    }
                )
        else:
            rnum = int(row.get("round") or 1)
            tot_raw = summary.get("total_requests")
            if not isinstance(tot_raw, int):
                tot_raw = summary.get("total_cases")
            tot_i = int(tot_raw) if isinstance(tot_raw, int) else None
            corr_raw = summary.get("correct_count")
            if not isinstance(corr_raw, int):
                corr_raw = summary.get("correct_cases")
            corr_i = int(corr_raw) if isinstance(corr_raw, int) else None
            c_rate = _finite(row.get("correct_rate"))
            if c_rate is None:
                c_rate = _finite(summary.get("accuracy"))
            if c_rate is None and tot_i and corr_i is not None:
                c_rate = corr_i / tot_i
            raw_round_entries.append(
                {
                    "round": rnum,
                    "eval_id": str(row["eval_id"]),
                    "job_id": row.get("job_id"),
                    "status": str(row.get("status") or "ok"),
                    "incomplete_reason": row.get("incomplete_reason"),
                    "total_requests": tot_i,
                    "correct_count": corr_i,
                    "wrong_count": (
                        summary.get("wrong_count")
                        if isinstance(summary.get("wrong_count"), int)
                        else None
                    ),
                    "failed_requests": (
                        summary.get("failed_requests")
                        if isinstance(summary.get("failed_requests"), int)
                        else None
                    ),
                    "truncated_requests": (
                        summary.get("truncated_requests")
                        if isinstance(summary.get("truncated_requests"), int)
                        else None
                    ),
                    "correct_rate": c_rate,
                    "wrong_rate": _finite(row.get("wrong_rate")),
                    "failed_rate": _finite(row.get("failed_rate")),
                    "truncated_rate": _finite(row.get("truncated_rate")),
                    "_row": row,
                }
            )

    raw_round_entries.sort(key=lambda r: (r["round"], r["eval_id"]))
    raw_round_numbers = [r["round"] for r in raw_round_entries]
    dedup_rounds: list[dict[str, Any]] = []
    seen_rounds: set[int] = set()
    selected_rows_by_id: dict[str, Mapping[str, Any]] = {}
    selected_eval_ids: list[str] = []
    for entry in raw_round_entries:
        if entry["round"] in seen_rounds:
            continue
        seen_rounds.add(entry["round"])
        dedup_rounds.append(entry)
        eid = entry["eval_id"]
        if eid not in selected_rows_by_id:
            selected_rows_by_id[eid] = entry["_row"]
            selected_eval_ids.append(eid)

    _, raw_corr_med = summarize_round_values(
        [(r["round"], r["correct_rate"]) for r in dedup_rounds]
    )
    _, raw_wrong_med = summarize_round_values(
        [(r["round"], r["wrong_rate"]) for r in dedup_rounds]
    )
    _, raw_fail_med = summarize_round_values(
        [(r["round"], r["failed_rate"]) for r in dedup_rounds]
    )
    _, raw_trunc_med = summarize_round_values(
        [(r["round"], r["truncated_rate"]) for r in dedup_rounds]
    )

    totals = [
        r["total_requests"]
        for r in dedup_rounds
        if isinstance(r["total_requests"], int)
    ]
    corrs = [
        r["correct_count"] for r in dedup_rounds if isinstance(r["correct_count"], int)
    ]
    pooled_total = sum(totals) if len(totals) == len(dedup_rounds) and totals else None
    pooled_acc = (
        round(sum(corrs) / pooled_total, 6)
        if pooled_total and len(corrs) == len(dedup_rounds)
        else None
    )

    statuses = {r["status"] for r in dedup_rounds}
    if statuses == {"error"}:
        agg_status = "error"
    elif "error" in statuses or "partial" in statuses:
        agg_status = "partial"
    else:
        agg_status = "ok"

    selected_rows = [selected_rows_by_id[eid] for eid in selected_eval_ids]
    latest_row = max(
        selected_rows,
        key=lambda e: (
            _finite(e.get("created_at")) or 0.0,
            str(e.get("eval_id") or ""),
        ),
    )
    inc_reasons = [
        str(r["incomplete_reason"]) for r in dedup_rounds if r.get("incomplete_reason")
    ]
    cases_expected = any(
        bool(r.get("cases_expected") or r.get("has_cases")) for r in selected_rows
    )
    cases_file_missing = any(bool(r.get("cases_file_missing")) for r in selected_rows)

    declared_by_round: dict[int, int | None] = {
        r["round"]: r["total_requests"] for r in dedup_rounds
    }
    return {
        "eval_id": str(latest_row["eval_id"]),
        "eval_ids": selected_eval_ids,
        "rows": selected_rows,
        "job_id": latest_row.get("job_id"),
        "eval_type": "dataset",
        "suite_name": str(latest_row.get("suite_name") or "dataset"),
        "dataset_version": latest_row.get("dataset_version"),
        "status": agg_status,
        "incomplete_reason": (
            "; ".join(dict.fromkeys(inc_reasons)) if inc_reasons else None
        ),
        "correct_rate": raw_corr_med,
        "wrong_rate": raw_wrong_med,
        "failed_rate": raw_fail_med,
        "truncated_rate": raw_trunc_med,
        "pooled_accuracy": pooled_acc,
        "pooled_total": pooled_total,
        "declared_total": pooled_total,
        "declared_by_round": declared_by_round,
        "raw_round_numbers": raw_round_numbers,
        "round_numbers": [r["round"] for r in dedup_rounds],
        "rounds_count": len(dedup_rounds),
        "expected_rounds": expected_rounds,
        "cases_expected": cases_expected,
        "cases_file_missing": cases_file_missing,
        "round_details": [
            {
                "round": r["round"],
                "eval_id": r["eval_id"],
                "status": r["status"],
                "correct_rate": _round_num(r["correct_rate"], 6),
                "total_requests": r["total_requests"],
                "correct_count": r["correct_count"],
            }
            for r in dedup_rounds
        ],
    }


def _load_side_dataset_cases(
    side_entry: Mapping[str, Any] | None,
    cases_loader: Callable[[str], list[dict[str, Any]]] | None,
) -> tuple[list[dict[str, Any]] | None, bool, bool]:
    """Load & deduplicate cases across all selected round eval_ids on one side.

    Returns ``(cases_or_none, cases_expected, cases_file_missing)``.
    """
    if side_entry is None:
        return None, False, False
    expected = bool(side_entry.get("cases_expected"))
    file_missing = bool(side_entry.get("cases_file_missing"))
    if cases_loader is None:
        return ([] if expected else None), expected, file_missing

    merged: list[dict[str, Any]] = []
    for row in side_entry.get("rows") or []:
        eid = str(row["eval_id"])
        row_expected = bool(row.get("cases_expected") or row.get("has_cases"))
        if row.get("cases_file_missing"):
            file_missing = True
        loaded = cases_loader(eid)
        if row_expected and not loaded:
            file_missing = True
        r_round = int(row.get("round") or 1)
        r_job = row.get("job_id")
        for c in loaded:
            c_copy = dict(c)
            if not isinstance(c_copy.get("round"), int) or c_copy["round"] < 1:
                c_copy["round"] = r_round
            if r_job and "job_id" not in c_copy:
                c_copy["job_id"] = r_job
            merged.append(c_copy)
    if merged:
        return deduplicate_eval_cases(merged), True, file_missing
    return ([] if expected else None), expected, file_missing


def _compare_correctness_runs(
    base_session: Mapping[str, Any],
    cand_session: Mapping[str, Any],
    *,
    same_session: bool,
    single_execution: bool,
    baseline_job_id: str | None,
    candidate_job_id: str | None,
    cases_loader: Callable[[str], list[dict[str, Any]]] | None,
    dataset_pair_summarizer: Callable[..., dict[str, Any]] | None,
    ambiguities: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compare correctness runs (dataset + numerical).

    Returns ``(correctness_items, unilateral_dataset_unmatched)``.
    """
    b_evals = list(base_session.get("correctness_runs") or [])
    c_evals = list(cand_session.get("correctness_runs") or [])
    if single_execution:
        eff_job = candidate_job_id or baseline_job_id
        if eff_job:
            b_evals = [e for e in b_evals if e.get("job_id") == eff_job]
            c_evals = list(b_evals)
    else:
        if baseline_job_id:
            b_evals = [e for e in b_evals if e.get("job_id") == baseline_job_id]
        if candidate_job_id:
            c_evals = [e for e in c_evals if e.get("job_id") == candidate_job_id]

    def _group_dataset_side(
        evals: Sequence[Mapping[str, Any]],
        session: Mapping[str, Any],
        job_filter: str | None,
    ) -> dict[tuple[Any, ...], dict[str, Any]]:
        grouped: dict[tuple[Any, ...], dict[str, list[Mapping[str, Any]]]] = {}
        cond_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
        for ev in evals:
            if ev.get("eval_type") != "dataset":
                continue
            cinfo = _extract_dataset_condition_info(ev, session)
            k = cinfo["match_key"]
            cond_by_key.setdefault(k, cinfo)
            sub_key = str(ev.get("job_id") or "__ingested__")
            grouped.setdefault(k, {}).setdefault(sub_key, []).append(ev)

        out: dict[tuple[Any, ...], dict[str, Any]] = {}
        for k, sub_map in grouped.items():
            ordered_subs = sorted(
                sub_map.items(),
                key=lambda kv: (
                    max((_finite(e.get("created_at")) or 0.0) for e in kv[1]),
                    kv[0],
                ),
                reverse=True,
            )
            _chosen_sub_key, chosen_items = ordered_subs[0]
            if len(ordered_subs) > 1 and not job_filter:
                all_ids = [
                    e.get("eval_id")
                    for _, sub_items in ordered_subs
                    for e in sorted(
                        sub_items,
                        key=lambda x: (
                            _finite(x.get("created_at")) or 0.0,
                            str(x.get("eval_id") or ""),
                        ),
                        reverse=True,
                    )
                ]
                latest_sel = max(
                    chosen_items,
                    key=lambda x: (
                        _finite(x.get("created_at")) or 0.0,
                        str(x.get("eval_id") or ""),
                    ),
                )
                ambiguities.append(
                    {
                        "kind": "correctness",
                        "session_id": session["session_id"],
                        "suite_name": cond_by_key[k]["suite_name"],
                        "eval_type": "dataset",
                        "selected_eval_id": latest_sel.get("eval_id"),
                        "reason": "同一会话存在多条同名评测记录，默认采用最新一次提交，可通过 job_id 或明细选择切换",
                        "eval_ids": all_ids,
                    }
                )
            expanded = _expand_dataset_submission_rounds(chosen_items)
            expanded["cond_info"] = cond_by_key[k]
            out[k] = expanded
        return out

    def _group_numerical_side(
        evals: Sequence[Mapping[str, Any]],
        session: Mapping[str, Any],
        job_filter: str | None,
    ) -> dict[tuple[Any, ...], dict[str, Any]]:
        grouped: dict[tuple[str, str, str], dict[str, list[Mapping[str, Any]]]] = {}
        for ev in evals:
            if ev.get("eval_type") in {"dataset", "badcase"}:
                continue
            snap = ev.get("config_snapshot") or {}
            summ = ev.get("summary") or {}
            prompt_dig = str(
                snap.get("prompt_digest") or summ.get("prompt_digest") or ""
            )
            k = (
                str(ev.get("eval_type") or ""),
                str(ev.get("suite_name") or ""),
                prompt_dig,
            )
            sub_key = str(ev.get("job_id") or "__ingested__")
            grouped.setdefault(k, {}).setdefault(sub_key, []).append(ev)
        out: dict[tuple[Any, ...], dict[str, Any]] = {}
        for k, sub_map in grouped.items():
            ordered_subs = sorted(
                sub_map.items(),
                key=lambda kv: (
                    max((_finite(e.get("created_at")) or 0.0) for e in kv[1]),
                    kv[0],
                ),
                reverse=True,
            )
            _chosen_sub_key, chosen_items = ordered_subs[0]
            # Preserve ALL evaluations within the chosen job/submission in deterministic step order (F01)!
            chosen_ordered = sorted(
                chosen_items,
                key=lambda x: (
                    (
                        int((x.get("config_snapshot") or {}).get("suite_step_index"))
                        if isinstance(
                            (x.get("config_snapshot") or {}).get("suite_step_index"),
                            int,
                        )
                        else 10**9
                    ),
                    _finite(x.get("created_at")) or 0.0,
                    str(x.get("eval_id") or ""),
                ),
            )
            if len(ordered_subs) > 1 and not job_filter:
                all_ids = [
                    e.get("eval_id")
                    for _, sub_items in ordered_subs
                    for e in sorted(
                        sub_items,
                        key=lambda x: (
                            _finite(x.get("created_at")) or 0.0,
                            str(x.get("eval_id") or ""),
                        ),
                        reverse=True,
                    )
                ]
                ambiguities.append(
                    {
                        "kind": "correctness",
                        "session_id": session["session_id"],
                        "suite_name": k[1],
                        "eval_type": k[0],
                        "selected_eval_id": chosen_ordered[-1].get("eval_id"),
                        "reason": "同一会话存在多次同名数值评测提交，默认采用最新一次任务，可通过 job_id 切换",
                        "eval_ids": all_ids,
                    }
                )
            for occ, ev_item in enumerate(chosen_ordered):
                out[(k[0], k[1], k[2], occ)] = dict(ev_item)
        return out

    b_filter = (
        (candidate_job_id or baseline_job_id) if single_execution else baseline_job_id
    )
    c_filter = (
        (candidate_job_id or baseline_job_id) if single_execution else candidate_job_id
    )

    b_ds_map = _group_dataset_side(b_evals, base_session, b_filter)
    c_ds_map = (
        b_ds_map
        if single_execution
        else _group_dataset_side(c_evals, cand_session, c_filter)
    )

    items: list[dict[str, Any]] = []
    unmatched_ds: list[dict[str, Any]] = []

    def _build_dataset_item(
        b: Mapping[str, Any] | None,
        c: Mapping[str, Any] | None,
        *,
        comparable: bool,
        unknown_conditions: Sequence[str],
        comparability_reasons: Sequence[str],
    ) -> dict[str, Any]:
        active = c or b
        assert active is not None
        suite_name = str(active["suite_name"])
        b_acc = _finite(b.get("correct_rate")) if b else None
        c_acc = _finite(c.get("correct_rate")) if c else None
        delta_pp = (
            _round_num((c_acc - b_acc) * 100.0, 2)
            if (b_acc is not None and c_acc is not None and not single_execution)
            else None
        )
        direction = "single" if single_execution else "unknown"
        if delta_pp is not None:
            raw_dpp = (c_acc - b_acc) * 100.0  # type: ignore[operator]
            if abs(raw_dpp) <= 1e-12:
                direction = "unchanged"
            elif raw_dpp > 0:
                direction = "improved"
            else:
                direction = "regressed"

        round_cov = analyze_round_coverage(
            b["raw_round_numbers"] if b else [],
            c["raw_round_numbers"] if c else [],
            expected_base_rounds=b.get("expected_rounds") if b else None,
            expected_cand_rounds=c.get("expected_rounds") if c else None,
            single_execution=single_execution or b is None or c is None,
        )

        item_incomplete_reasons: list[str] = list(comparability_reasons)
        for rr in round_cov["reasons"]:
            item_incomplete_reasons.append(f"{suite_name}: {rr}")

        declared_b_total = b.get("declared_total") if b else None
        declared_c_total = c.get("declared_total") if c else None
        b_total = declared_b_total
        c_total = declared_c_total

        def _check_side_case_integrity(
            side_label: str,
            declared_by_round: Mapping[int, int | None],
            unique_by_round: Mapping[int, int],
            dup_by_round: Mapping[int, int],
            scan_stats: Mapping[str, Any] | None = None,
        ) -> list[str]:
            issues: list[str] = []
            inv = int((scan_stats or {}).get("invalid_lines") or 0)
            if inv > 0:
                issues.append(
                    f"{suite_name}: {side_label} 明细文件包含 {inv} 条无效/损坏 JSON 行"
                )
            for rnum, exp_cnt in sorted(declared_by_round.items()):
                actual = int(unique_by_round.get(rnum, 0))
                dups = int(dup_by_round.get(rnum, 0))
                if exp_cnt is not None:
                    if actual != exp_cnt:
                        diff = exp_cnt - actual
                        dup_note = f"，含 {dups} 条重复样本 ID" if dups else ""
                        issues.append(
                            f"{suite_name}: {side_label} 第 {rnum} 轮声明 {exp_cnt} 题，"
                            f"但有效唯一明细仅 {actual} 题（差异 {diff:+d} 题{dup_note}）"
                        )
                    elif dups > 0:
                        issues.append(
                            f"{suite_name}: {side_label} 第 {rnum} 轮明细存在 {dups} 条重复样本 ID"
                        )
                elif actual == 0:
                    issues.append(
                        f"{suite_name}: {side_label} 声明第 {rnum} 轮，但明细中该轮有效样本为 0 题"
                    )
                elif dups > 0:
                    issues.append(
                        f"{suite_name}: {side_label} 第 {rnum} 轮明细存在 {dups} 条重复样本 ID"
                    )
            if declared_by_round:
                unexpected = sorted(
                    r
                    for r, cnt in unique_by_round.items()
                    if cnt > 0 and r not in declared_by_round
                )
                if unexpected:
                    issues.append(
                        f"{suite_name}: {side_label} 明细包含未声明轮次 {unexpected}"
                        f"（声明轮次 {sorted(declared_by_round.keys())}）"
                    )
            return issues

        case_coverage: dict[str, Any] | None = None

        counts: dict[str, int | None] = {
            "total": None,
            "paired": None,
            "regressed": None,
            "improved": None,
            "both_wrong": None,
            "both_right": None,
            "failed": None,
            "failed_baseline": None,
            "failed_candidate": None,
            "truncated": None,
            "truncated_baseline": None,
            "truncated_candidate": None,
            "missing": None,
        }
        pairing_warning: str | None = None
        available_rounds: list[int] = list(round_cov["rounds"])

        if dataset_pair_summarizer is not None:
            is_single_side = single_execution or b is None or c is None
            if is_single_side:
                active_side = c if c is not None else b
                stream_sum = dataset_pair_summarizer(
                    (active_side.get("rows") or []) if active_side else [],
                    None,
                )
                b_exp = False
                b_file_missing = False
                b_has_cases = False
                c_exp = bool(stream_sum["cand_expected"])
                c_file_missing = bool(stream_sum["cand_file_missing"])
                c_has_cases = bool(stream_sum["cand_has_cases"])
                stream_paired = stream_sum.get("paired")
            else:
                stream_sum = dataset_pair_summarizer(
                    c.get("rows") or [],
                    b.get("rows") or [],
                    cand_dataset_version=c.get("dataset_version"),
                    base_dataset_version=b.get("dataset_version"),
                )
                b_exp = bool(stream_sum["base_expected"])
                b_file_missing = bool(stream_sum["base_file_missing"])
                b_has_cases = bool(stream_sum["base_has_cases"])
                c_exp = bool(stream_sum["cand_expected"])
                c_file_missing = bool(stream_sum["cand_file_missing"])
                c_has_cases = bool(stream_sum["cand_has_cases"])
                stream_paired = stream_sum.get("paired")

            if b_file_missing or c_file_missing:
                coverage_scope = "missing_cases_artifact"
                pairing_mode = "missing_cases_artifact"
                pairing_warning = "声明的逐题明细文件缺失，无法校验样本配对"
                item_incomplete_reasons.append(f"{suite_name}: {pairing_warning}")
            elif is_single_side:
                if stream_paired is not None and c_has_cases:
                    coverage_scope = "per_case"
                    counts = dict(stream_paired["counts"])
                    pairing_mode = stream_paired["pairing_mode"]
                    pairing_warning = stream_paired["pairing_warning"]
                    available_rounds = (
                        stream_paired["available_rounds"] or available_rounds
                    )
                    active_declared = (c or b or {}).get("declared_by_round") or {}
                    side_issues = _check_side_case_integrity(
                        "候选" if c is not None else "基线",
                        active_declared,
                        stream_paired.get("cand_unique_by_round") or {},
                        stream_paired.get("cand_dup_by_round") or {},
                        stream_sum.get("cand_scan_stats"),
                    )
                    if side_issues:
                        item_incomplete_reasons.extend(side_issues)
                        if not pairing_warning:
                            pairing_warning = "；".join(side_issues)
                    if c is not None:
                        c_total = stream_paired.get("cand_total")
                    else:
                        b_total = stream_paired.get("cand_total")
                else:
                    coverage_scope = "summary_only"
                    pairing_mode = "summary_only"
            elif not b_exp and not c_exp and not b_has_cases and not c_has_cases:
                coverage_scope = "summary_only"
                pairing_mode = "summary_only"
            elif bool(b_exp or b_has_cases) != bool(c_exp or c_has_cases):
                coverage_scope = "asymmetric_cases"
                pairing_mode = "unpaired"
                pairing_warning = (
                    "仅单侧包含逐题明细，另一侧仅有汇总，无法完成逐题样本配对"
                )
                item_incomplete_reasons.append(f"{suite_name}: {pairing_warning}")
            else:
                assert stream_paired is not None
                coverage_scope = "per_case"
                counts = dict(stream_paired["counts"])
                pairing_mode = stream_paired["pairing_mode"]
                pairing_warning = stream_paired["pairing_warning"]
                available_rounds = stream_paired["available_rounds"] or available_rounds
                b_total = stream_paired.get("base_total")
                c_total = stream_paired.get("cand_total")

                b_unique_r = stream_paired.get("base_unique_by_round") or {}
                b_dup_r = stream_paired.get("base_dup_by_round") or {}
                c_unique_r = stream_paired.get("cand_unique_by_round") or {}
                c_dup_r = stream_paired.get("cand_dup_by_round") or {}
                case_coverage = {
                    "baseline": {
                        "declared_by_round": dict(b.get("declared_by_round") or {}),
                        "unique_by_round": dict(b_unique_r),
                        "duplicate_by_round": dict(b_dup_r),
                        **(stream_sum.get("base_scan_stats") or {}),
                    },
                    "candidate": {
                        "declared_by_round": dict(c.get("declared_by_round") or {}),
                        "unique_by_round": dict(c_unique_r),
                        "duplicate_by_round": dict(c_dup_r),
                        **(stream_sum.get("cand_scan_stats") or {}),
                    },
                }
                integrity_issues = [
                    *_check_side_case_integrity(
                        "基线",
                        b.get("declared_by_round") or {},
                        b_unique_r,
                        b_dup_r,
                        stream_sum.get("base_scan_stats"),
                    ),
                    *_check_side_case_integrity(
                        "候选",
                        c.get("declared_by_round") or {},
                        c_unique_r,
                        c_dup_r,
                        stream_sum.get("cand_scan_stats"),
                    ),
                ]
                if integrity_issues:
                    item_incomplete_reasons.extend(integrity_issues)
                    if not pairing_warning:
                        pairing_warning = "；".join(integrity_issues)

                if pairing_mode == "unpaired":
                    item_incomplete_reasons.append(
                        f"{suite_name}: {pairing_warning or '两侧样本无法可靠配对'}"
                    )
                elif (c_total and b_total) and (counts.get("paired") or 0) == 0:
                    reason = f"{suite_name}: 两侧样本完全不重合（0 题配对，缺失 {counts.get('missing', 0)} 题），无法计算同题准确率差值"
                    item_incomplete_reasons.append(reason)
                    if not pairing_warning:
                        pairing_warning = reason
                elif (counts.get("missing") or 0) > 0:
                    reason = f"{suite_name}: 样本集合不完整（配对 {counts.get('paired', 0)} 题，缺失 {counts.get('missing', 0)} 题）"
                    item_incomplete_reasons.append(reason)
                    if not pairing_warning:
                        pairing_warning = reason
        else:
            b_cases, b_exp, b_file_missing = _load_side_dataset_cases(
                None if single_execution else b, cases_loader
            )
            c_cases, c_exp, c_file_missing = _load_side_dataset_cases(c, cases_loader)

            if b_file_missing or c_file_missing:
                coverage_scope = "missing_cases_artifact"
                pairing_mode = "missing_cases_artifact"
                pairing_warning = "声明的逐题明细文件缺失，无法校验样本配对"
                item_incomplete_reasons.append(f"{suite_name}: {pairing_warning}")
            elif single_execution or b is None or c is None:
                active_cases = c_cases if c is not None else b_cases
                if active_cases:
                    coverage_scope = "per_case"
                    paired = pair_dataset_cases(active_cases, None)
                    counts = dict(paired["counts"])
                    pairing_mode = paired["pairing_mode"]
                    pairing_warning = paired["pairing_warning"]
                    available_rounds = paired["available_rounds"] or available_rounds
                    if c is not None:
                        c_total = len(active_cases)
                    else:
                        b_total = len(active_cases)
                else:
                    coverage_scope = "summary_only"
                    pairing_mode = "summary_only"
            elif not b_exp and not c_exp and not b_cases and not c_cases:
                # Legitimate summary-only records on both sides: never fabricate per-case counts!
                coverage_scope = "summary_only"
                pairing_mode = "summary_only"
            elif bool(b_exp or b_cases) != bool(c_exp or c_cases):
                coverage_scope = "asymmetric_cases"
                pairing_mode = "unpaired"
                pairing_warning = (
                    "仅单侧包含逐题明细，另一侧仅有汇总，无法完成逐题样本配对"
                )
                item_incomplete_reasons.append(f"{suite_name}: {pairing_warning}")
            else:
                coverage_scope = "per_case"
                paired = pair_dataset_cases(
                    c_cases or [],
                    b_cases or [],
                    cand_dataset_version=c.get("dataset_version"),
                    base_dataset_version=b.get("dataset_version"),
                )
                counts = dict(paired["counts"])
                pairing_mode = paired["pairing_mode"]
                pairing_warning = paired["pairing_warning"]
                available_rounds = paired["available_rounds"] or available_rounds
                b_total = len(b_cases or [])
                c_total = len(c_cases or [])

                if pairing_mode == "unpaired":
                    item_incomplete_reasons.append(
                        f"{suite_name}: {pairing_warning or '两侧样本无法可靠配对'}"
                    )
                elif (c_cases and b_cases) and (counts.get("paired") or 0) == 0:
                    reason = f"{suite_name}: 两侧样本完全不重合（0 题配对，缺失 {counts.get('missing', 0)} 题），无法计算同题准确率差值"
                    item_incomplete_reasons.append(reason)
                    if not pairing_warning:
                        pairing_warning = reason
                elif (counts.get("missing") or 0) > 0:
                    reason = f"{suite_name}: 样本集合不完整（配对 {counts.get('paired', 0)} 题，缺失 {counts.get('missing', 0)} 题）"
                    item_incomplete_reasons.append(reason)
                    if not pairing_warning:
                        pairing_warning = reason

        b_status = (b or {}).get("status") or "ok"
        c_status = (c or {}).get("status") or "ok"
        item_status = (
            "error"
            if "error" in {b_status, c_status}
            else ("partial" if "partial" in {b_status, c_status} else "ok")
        )
        inc_str_parts = [
            x
            for x in (
                (b or {}).get("incomplete_reason"),
                (c or {}).get("incomplete_reason"),
            )
            if x
        ]
        item_incomplete_reasons = list(dict.fromkeys(item_incomplete_reasons))

        return {
            "eval_type": "dataset",
            "suite_name": suite_name,
            "baseline_eval_id": b["eval_id"] if b else None,
            "candidate_eval_id": c["eval_id"] if c else None,
            "baseline_eval_ids": list(b["eval_ids"]) if b else [],
            "candidate_eval_ids": list(c["eval_ids"]) if c else [],
            "baseline_job_id": b.get("job_id") if b else None,
            "candidate_job_id": c.get("job_id") if c else None,
            "dataset_version": active.get("dataset_version"),
            "status": item_status,
            "incomplete_reason": (
                "; ".join(dict.fromkeys(inc_str_parts)) if inc_str_parts else None
            ),
            "passed": None,  # Unruled dataset accuracy is never auto-marked PASS.
            "comparable": comparable,
            "unknown_conditions": list(unknown_conditions),
            "comparability_reasons": list(comparability_reasons),
            "coverage_scope": coverage_scope,
            "_item_incomplete_reasons": item_incomplete_reasons,
            "baseline_accuracy": _round_num(b_acc, 6),
            "candidate_accuracy": _round_num(c_acc, 6),
            "pooled_baseline_accuracy": b.get("pooled_accuracy") if b else None,
            "pooled_candidate_accuracy": c.get("pooled_accuracy") if c else None,
            "_raw_baseline_accuracy": b_acc,
            "_raw_candidate_accuracy": c_acc,
            "accuracy_delta_pp": delta_pp,
            "direction": direction,
            "baseline_total": b_total,
            "candidate_total": c_total,
            "declared_baseline_total": declared_b_total,
            "declared_candidate_total": declared_c_total,
            "case_coverage": case_coverage,
            "paired_count": counts.get("paired"),
            "regressed": counts.get("regressed"),
            "improved": counts.get("improved"),
            "both_wrong": counts.get("both_wrong"),
            "both_right": counts.get("both_right"),
            "failed_baseline": counts.get("failed_baseline"),
            "failed_candidate": counts.get("failed_candidate"),
            "truncated_baseline": counts.get("truncated_baseline"),
            "truncated_candidate": counts.get("truncated_candidate"),
            "baseline_truncated_rate": (
                _round_num(_finite(b.get("truncated_rate")), 6) if b else None
            ),
            "candidate_truncated_rate": (
                _round_num(_finite(c.get("truncated_rate")), 6) if c else None
            ),
            "baseline_failed_rate": (
                _round_num(_finite(b.get("failed_rate")), 6) if b else None
            ),
            "candidate_failed_rate": (
                _round_num(_finite(c.get("failed_rate")), 6) if c else None
            ),
            "missing": counts.get("missing"),
            "pairing_mode": pairing_mode,
            "pairing_warning": pairing_warning,
            "rounds": available_rounds or [1],
            "baseline_rounds": int(b.get("rounds_count") or 0) if b else 0,
            "candidate_rounds": int(c.get("rounds_count") or 0) if c else 0,
            "duplicate_rounds": round_cov["duplicate_rounds"],
            "missing_rounds": round_cov["missing_rounds"],
            "round_details": {
                "baseline": b.get("round_details") if b else [],
                "candidate": c.get("round_details") if c else [],
            },
            "all_baseline_evals": [
                {
                    "eval_id": e["eval_id"],
                    "job_id": e.get("job_id"),
                    "created_at": e.get("created_at"),
                }
                for e in b_evals
                if e.get("eval_type") == "dataset" and e.get("suite_name") == suite_name
            ],
            "all_candidate_evals": [
                {
                    "eval_id": e["eval_id"],
                    "job_id": e.get("job_id"),
                    "created_at": e.get("created_at"),
                }
                for e in c_evals
                if e.get("eval_type") == "dataset" and e.get("suite_name") == suite_name
            ],
        }

    if single_execution:
        for k in sorted(b_ds_map.keys(), key=str):
            entry = b_ds_map[k]
            unk = list(entry["cond_info"]["unknown_fields"])
            items.append(
                _build_dataset_item(
                    entry,
                    entry,
                    comparable=not bool(unk),
                    unknown_conditions=unk,
                    comparability_reasons=(
                        [f"数据集评测历史记录缺少关键比较条件（{', '.join(unk)}）"]
                        if unk
                        else []
                    ),
                )
            )
    else:
        b_rem = dict(b_ds_map)
        c_rem = dict(c_ds_map)

        # 1. Exact key matches (strict-vs-strict -> comparable=True; legacy-vs-legacy with identical known fields -> comparable=False)
        for k in sorted(set(b_rem.keys()) & set(c_rem.keys()), key=str):
            b_ent = b_rem.pop(k)
            c_ent = c_rem.pop(k)
            unk = sorted(
                set(b_ent["cond_info"]["unknown_fields"])
                | set(c_ent["cond_info"]["unknown_fields"])
            )
            if unk:
                reason = f"数据集评测 {c_ent['suite_name']} 历史记录缺少关键比较条件（{', '.join(unk)}），无法认证可比性"
                items.append(
                    _build_dataset_item(
                        b_ent,
                        c_ent,
                        comparable=False,
                        unknown_conditions=unk,
                        comparability_reasons=[reason],
                    )
                )
            else:
                items.append(
                    _build_dataset_item(
                        b_ent,
                        c_ent,
                        comparable=True,
                        unknown_conditions=[],
                        comparability_reasons=[],
                    )
                )

        # 2. Strict vs compatible legacy (zero conflicting known fields) -> inspection pair (comparable=False)
        for bk in sorted(list(b_rem.keys()), key=str):
            b_ent = b_rem[bk]
            match_ck = None
            for ck in sorted(c_rem.keys(), key=str):
                c_ent = c_rem[ck]
                if (
                    b_ent["cond_info"]["is_legacy"] or c_ent["cond_info"]["is_legacy"]
                ) and _dataset_conditions_compatible(
                    b_ent["cond_info"], c_ent["cond_info"]
                ):
                    match_ck = ck
                    break
            if match_ck is not None:
                b_rem.pop(bk)
                c_ent = c_rem.pop(match_ck)
                unk = sorted(
                    set(b_ent["cond_info"]["unknown_fields"])
                    | set(c_ent["cond_info"]["unknown_fields"])
                )
                reason = f"数据集评测 {c_ent['suite_name']} 一侧历史记录缺少关键比较条件（{', '.join(unk)}），无法认证可比性"
                items.append(
                    _build_dataset_item(
                        b_ent,
                        c_ent,
                        comparable=False,
                        unknown_conditions=unk,
                        comparability_reasons=[reason],
                    )
                )

        # 3. Remaining unilateral / condition-conflicting dataset runs -> keep scores & emit concrete mismatch reasons!
        c_all_cinfos = [v["cond_info"] for v in c_ds_map.values()]
        b_all_cinfos = [v["cond_info"] for v in b_ds_map.values()]
        for bk in sorted(b_rem.keys(), key=str):
            b_ent = b_rem[bk]
            code, reason = _explain_dataset_mismatch(
                b_ent["cond_info"], c_all_cinfos, "baseline"
            )
            items.append(
                _build_dataset_item(
                    b_ent,
                    None,
                    comparable=False,
                    unknown_conditions=b_ent["cond_info"]["unknown_fields"],
                    comparability_reasons=[reason],
                )
            )
            unmatched_ds.append(
                {
                    "kind": "eval_dataset",
                    "side": "baseline",
                    "load_key": f"dataset:{b_ent['suite_name']}",
                    "workload": b_ent["suite_name"],
                    "mode": "eval_dataset",
                    "max_concurrency": None,
                    "request_rate": None,
                    "input_len": None,
                    "output_len": None,
                    "rounds": int(b_ent.get("rounds_count") or 1),
                    "run_ids": list(b_ent["eval_ids"]),
                    "reason_code": code,
                    "reason": reason,
                }
            )
        for ck in sorted(c_rem.keys(), key=str):
            c_ent = c_rem[ck]
            code, reason = _explain_dataset_mismatch(
                c_ent["cond_info"], b_all_cinfos, "candidate"
            )
            items.append(
                _build_dataset_item(
                    None,
                    c_ent,
                    comparable=False,
                    unknown_conditions=c_ent["cond_info"]["unknown_fields"],
                    comparability_reasons=[reason],
                )
            )
            unmatched_ds.append(
                {
                    "kind": "eval_dataset",
                    "side": "candidate",
                    "load_key": f"dataset:{c_ent['suite_name']}",
                    "workload": c_ent["suite_name"],
                    "mode": "eval_dataset",
                    "max_concurrency": None,
                    "request_rate": None,
                    "input_len": None,
                    "output_len": None,
                    "rounds": int(c_ent.get("rounds_count") or 1),
                    "run_ids": list(c_ent["eval_ids"]),
                    "reason_code": code,
                    "reason": reason,
                }
            )

    # Numerical checks (logits / hidden_states) with provenance verification & offline capture pairing
    b_num_map = _group_numerical_side(b_evals, base_session, b_filter)
    c_num_map = (
        b_num_map
        if single_execution
        else _group_numerical_side(c_evals, cand_session, c_filter)
    )
    for key in sorted(set(b_num_map.keys()) | set(c_num_map.keys())):
        b = b_num_map.get(key)
        c = b if single_execution else c_num_map.get(key)
        target_eval = c or b
        assert target_eval is not None
        eval_type = str(target_eval.get("eval_type") or "")
        suite_name = str(target_eval.get("suite_name") or "")

        if single_execution:
            ref_url = target_eval.get("ref_base_url") or (
                target_eval.get("summary") or {}
            ).get("reference_url")
            t_summary = target_eval.get("summary") or {}
            is_multi_case = (
                isinstance(t_summary.get("cases"), list) and len(t_summary["cases"]) > 0
            )
            items.append(
                {
                    "eval_type": eval_type,
                    "suite_name": suite_name,
                    "baseline_eval_id": b.get("eval_id") if b else None,
                    "candidate_eval_id": c.get("eval_id") if c else None,
                    "baseline_job_id": b.get("job_id") if b else None,
                    "candidate_job_id": c.get("job_id") if c else None,
                    "status": target_eval.get("status") or "ok",
                    "passed": target_eval.get("passed"),
                    "standalone_passed": target_eval.get("passed"),
                    "incomplete_reason": target_eval.get("incomplete_reason"),
                    "ref_base_url": ref_url,
                    "reference_mode": (target_eval.get("config_snapshot") or {}).get(
                        "reference_mode"
                    )
                    or t_summary.get("reference_mode"),
                    "reference_matches_baseline": None,
                    "reference_warning": None,
                    "baseline_passed": b.get("passed") if b else None,
                    "candidate_passed": c.get("passed") if c else None,
                    "is_multi_case": is_multi_case,
                    "cases_count": len(t_summary["cases"]) if is_multi_case else None,
                    "summary": redact_secrets(t_summary),
                }
            )
            continue

        # Offline paired logits captures (works even when baseline & candidate reused the exact same URL!)
        if eval_type == "logits" and _is_logits_capture(b) and _is_logits_capture(c):
            assert b is not None and c is not None
            off = _compare_studio_logits_captures(b, c, cases_loader)
            b_status = str(b.get("status") or "ok")
            c_status = str(c.get("status") or "ok")
            item_status = (
                "error"
                if "error" in {b_status, c_status}
                else ("partial" if "partial" in {b_status, c_status} else "ok")
            )
            items.append(
                {
                    "eval_type": eval_type,
                    "suite_name": suite_name,
                    "baseline_eval_id": b.get("eval_id"),
                    "candidate_eval_id": c.get("eval_id"),
                    "baseline_job_id": b.get("job_id"),
                    "candidate_job_id": c.get("job_id"),
                    "status": item_status,
                    "passed": off["passed"],
                    "standalone_passed": None,
                    "incomplete_reason": c.get("incomplete_reason")
                    or b.get("incomplete_reason"),
                    "ref_base_url": None,
                    "reference_mode": "offline_capture",
                    "reference_provenance": {
                        "reference_mode": "offline_capture",
                        "ref_eval_id": b.get("eval_id"),
                        "ref_session_id": base_session["session_id"],
                        "ref_revision": base_session.get("revision"),
                    },
                    "reference_matches_baseline": off["reference_matches_baseline"],
                    "reference_warning": off["reference_warning"],
                    "baseline_passed": None,
                    "candidate_passed": off["passed"],
                    "is_multi_case": False,
                    "cases_count": None,
                    "summary": off["summary"],
                }
            )
            continue

        # Baseline-only numerical check (candidate missing!) -> show baseline result, NEVER let it govern A/B pass!
        if c is None and b is not None:
            ref_url = b.get("ref_base_url") or (b.get("summary") or {}).get(
                "reference_url"
            )
            t_summary = b.get("summary") or {}
            is_multi_case = (
                isinstance(t_summary.get("cases"), list) and len(t_summary["cases"]) > 0
            )
            items.append(
                {
                    "eval_type": eval_type,
                    "suite_name": suite_name,
                    "baseline_eval_id": b.get("eval_id"),
                    "candidate_eval_id": None,
                    "baseline_job_id": b.get("job_id"),
                    "candidate_job_id": None,
                    "status": b.get("status") or "ok",
                    "passed": None,
                    "standalone_passed": b.get("passed"),
                    "incomplete_reason": b.get("incomplete_reason"),
                    "ref_base_url": ref_url,
                    "reference_mode": (b.get("config_snapshot") or {}).get(
                        "reference_mode"
                    )
                    or t_summary.get("reference_mode"),
                    "reference_matches_baseline": False,
                    "reference_warning": f"仅基线存在 {suite_name} 数值校验记录，候选会话缺少对应记录",
                    "baseline_passed": b.get("passed"),
                    "candidate_passed": None,
                    "is_multi_case": is_multi_case,
                    "cases_count": len(t_summary["cases"]) if is_multi_case else None,
                    "summary": redact_secrets(t_summary),
                }
            )
            continue

        # Candidate numerical check (pre-compared live / ref_file, or unreferenced capture)
        assert c is not None
        ref_match, ref_warn, ref_prov = _verify_studio_numerical_provenance(
            c, base_session, cand_session
        )
        t_summary = c.get("summary") or {}
        is_multi_case = (
            isinstance(t_summary.get("cases"), list) and len(t_summary["cases"]) > 0
        )
        items.append(
            {
                "eval_type": eval_type,
                "suite_name": suite_name,
                "baseline_eval_id": b.get("eval_id") if b else None,
                "candidate_eval_id": c.get("eval_id"),
                "baseline_job_id": b.get("job_id") if b else None,
                "candidate_job_id": c.get("job_id"),
                "status": c.get("status") or "ok",
                "passed": c.get("passed"),
                "standalone_passed": c.get("passed"),
                "incomplete_reason": c.get("incomplete_reason"),
                "ref_base_url": ref_prov.get("ref_base_url"),
                "reference_mode": ref_prov.get("reference_mode"),
                "reference_provenance": ref_prov,
                "reference_matches_baseline": ref_match,
                "reference_warning": ref_warn,
                "baseline_passed": b.get("passed") if b else None,
                "candidate_passed": c.get("passed"),
                "is_multi_case": is_multi_case,
                "cases_count": len(t_summary["cases"]) if is_multi_case else None,
                "summary": redact_secrets(t_summary),
            }
        )

    # Badcase regression checks (reusing ai_infra_bench.badcase.runner.compare_badcase_runs!)
    b_bc_map: dict[str, list[Mapping[str, Any]]] = {}
    c_bc_map: dict[str, list[Mapping[str, Any]]] = {}
    for ev in b_evals:
        if ev.get("eval_type") == "badcase":
            b_bc_map.setdefault(str(ev.get("suite_name") or "badcases"), []).append(ev)
    for ev in c_evals:
        if ev.get("eval_type") == "badcase":
            c_bc_map.setdefault(str(ev.get("suite_name") or "badcases"), []).append(ev)

    if b_bc_map or c_bc_map:
        from ai_infra_bench.badcase.runner import compare_badcase_runs

        def _bc_side_records(
            eval_list: Sequence[Mapping[str, Any]],
            sname: str,
        ) -> tuple[list[dict[str, Any]], list[str]]:
            recs: list[dict[str, Any]] = []
            extra_reasons: list[str] = []
            by_job: dict[str, list[Mapping[str, Any]]] = {}
            for e in eval_list:
                by_job.setdefault(str(e.get("job_id") or "__ingested__"), []).append(e)
            ordered_jobs = sorted(
                by_job.items(),
                key=lambda kv: (
                    max((_finite(x.get("created_at")) or 0.0) for x in kv[1]),
                    kv[0],
                ),
                reverse=True,
            )
            chosen_evals = ordered_jobs[0][1]
            for ev in chosen_evals:
                summ = ev.get("summary") or {}
                recs.append(
                    {
                        "workload": {"name": sname},
                        "summary": {
                            "expected_manifest": summ.get("expected_manifest"),
                        },
                        "_cases_file_missing": bool(ev.get("cases_file_missing")),
                    }
                )
                if ev.get("status") in {"partial", "error", "incomplete"}:
                    extra_reasons.append(
                        f"{sname}: status={ev.get('status')} ({ev.get('incomplete_reason') or 'incomplete'})"
                    )
                if (
                    not ev.get("cases_file_missing")
                    and cases_loader is not None
                    and ev.get("eval_id")
                ):
                    for crow in cases_loader(str(ev["eval_id"])):
                        recs.append(dict(crow))
            return recs, extra_reasons

        all_bc_names = sorted(set(b_bc_map) | set(c_bc_map))
        for sname in all_bc_names:
            b_list = b_bc_map.get(sname) or []
            c_list = c_bc_map.get(sname) or []
            if b_list and c_list:
                b_recs, b_extra = _bc_side_records(b_list, sname)
                c_recs, c_extra = _bc_side_records(c_list, sname)
                bc_res = compare_badcase_runs(b_recs, c_recs, fail_on_regression=False)
                inc_reasons = list(bc_res.get("incomplete_reasons") or [])
                for er in (*b_extra, *c_extra):
                    if er not in inc_reasons:
                        inc_reasons.append(er)
                b_ev = b_list[-1]
                c_ev = c_list[-1]
                if inc_reasons:
                    item_status = "incomplete"
                    item_passed = None
                else:
                    item_status = "ok"
                    item_passed = bc_res.get("passed")
                items.append(
                    {
                        "eval_type": "badcase",
                        "suite_name": sname,
                        "baseline_eval_id": b_ev.get("eval_id"),
                        "candidate_eval_id": c_ev.get("eval_id"),
                        "baseline_job_id": b_ev.get("job_id"),
                        "candidate_job_id": c_ev.get("job_id"),
                        "status": item_status,
                        "comparable": len(inc_reasons) == 0,
                        "passed": item_passed,
                        "standalone_passed": c_ev.get("passed"),
                        "incomplete_reason": (
                            "; ".join(inc_reasons) if inc_reasons else None
                        ),
                        "_item_incomplete_reasons": inc_reasons,
                        "baseline_accuracy": bc_res.get("baseline_accuracy"),
                        "candidate_accuracy": bc_res.get("candidate_accuracy"),
                        "required_failures": list(
                            bc_res.get("required_failures") or []
                        ),
                        "non_required_regressions": list(
                            bc_res.get("non_required_regressions") or []
                        ),
                        "baseline_passed": b_ev.get("passed"),
                        "candidate_passed": c_ev.get("passed"),
                        "summary": bc_res,
                    }
                )
            else:
                only_side = "baseline" if b_list else "candidate"
                ev_only = (b_list or c_list)[-1]
                reason = (
                    f"Badcase 回归集 {sname} 仅存在于基线会话"
                    if b_list
                    else f"Badcase 回归集 {sname} 仅存在于候选会话"
                )
                items.append(
                    {
                        "eval_type": "badcase",
                        "suite_name": sname,
                        "baseline_eval_id": ev_only.get("eval_id") if b_list else None,
                        "candidate_eval_id": ev_only.get("eval_id") if c_list else None,
                        "baseline_job_id": ev_only.get("job_id") if b_list else None,
                        "candidate_job_id": ev_only.get("job_id") if c_list else None,
                        "status": ev_only.get("status") or "ok",
                        "comparable": False,
                        "passed": (
                            None if not single_execution else ev_only.get("passed")
                        ),
                        "standalone_passed": ev_only.get("passed"),
                        "incomplete_reason": (
                            reason
                            if not single_execution
                            else ev_only.get("incomplete_reason")
                        ),
                        "_item_incomplete_reasons": (
                            [] if single_execution else [reason]
                        ),
                        "baseline_accuracy": (
                            ev_only.get("correct_rate") if b_list else None
                        ),
                        "candidate_accuracy": (
                            ev_only.get("correct_rate") if c_list else None
                        ),
                        "required_failures": [],
                        "non_required_regressions": [],
                        "baseline_passed": ev_only.get("passed") if b_list else None,
                        "candidate_passed": ev_only.get("passed") if c_list else None,
                        "summary": redact_secrets(ev_only.get("summary") or {}),
                    }
                )
                if not single_execution:
                    unmatched_ds.append(
                        {
                            "kind": "badcase",
                            "side": only_side,
                            "load_key": f"badcase:{sname}",
                            "workload": sname,
                            "mode": "badcase",
                            "max_concurrency": None,
                            "request_rate": None,
                            "input_len": None,
                            "output_len": None,
                            "rounds": int(ev_only.get("round") or 1),
                            "run_ids": [ev_only.get("eval_id")],
                            "reason_code": f"only_in_{only_side}",
                            "reason": reason,
                        }
                    )

    return items, unmatched_ds


def _extract_eval_total_cases(ev: Mapping[str, Any] | None) -> int | None:
    if not ev:
        return None
    summary = ev.get("summary") or {}
    rounds = summary.get("rounds")
    if isinstance(rounds, list) and rounds:
        totals = [
            r.get("total_requests")
            for r in rounds
            if isinstance(r, Mapping) and isinstance(r.get("total_requests"), int)
        ]
        if totals:
            return sum(totals)
    if isinstance(summary.get("total_cases"), int):
        return summary["total_cases"]
    return None


def _build_matched_perf_row(
    b_entry: Mapping[str, Any],
    c_entry: Mapping[str, Any],
    *,
    comparable: bool,
    unknown_conditions: Sequence[str],
    comparability_reasons: Sequence[str],
    single_execution: bool,
    allow_different_repeat: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build one matched performance row (public JSON + raw full-precision values for rules)."""
    cond = b_entry["cond"]
    c_cond = c_entry["cond"]
    b_agg = b_entry["agg"]
    c_agg = c_entry["agg"]
    b_raw = b_agg["_raw"]
    c_raw = c_agg["_raw"]

    same_goodput_slo = (
        b_agg["has_goodput"]
        and c_agg["has_goodput"]
        and cond["goodput_slo_map"] is not None
        and cond["goodput_slo_map"] != UNKNOWN
        and (cond["goodput_slo_map"] == c_cond["goodput_slo_map"])
    )
    goodput_delta: dict[str, Any]
    if same_goodput_slo:
        goodput_delta = {
            "configured": True,
            "slo": cond["goodput_slo"],
            **compute_metric_delta(
                b_raw["request_goodput_rps"],
                c_raw["request_goodput_rps"],
                higher_is_better=True,
                unit="req/s",
                single_execution=single_execution,
            ),
        }
    else:
        gp_reason = (
            "未设 SLO"
            if (not b_agg["has_goodput"] and not c_agg["has_goodput"])
            else (
                "仅单侧配置 Goodput SLO"
                if (b_agg["has_goodput"] != c_agg["has_goodput"])
                else "两侧 Goodput SLO 阈值不同或未知"
            )
        )
        goodput_delta = {
            "configured": False,
            "slo": cond["goodput_slo"] or c_cond["goodput_slo"],
            "reason": gp_reason,
            "baseline": None,
            "candidate": None,
            "delta": None,
            "delta_pct": None,
            "direction": "unknown",
            "unit": "req/s",
        }

    metrics_deltas: dict[str, dict[str, dict[str, Any]]] = {}
    for mkey in ("ttft_ms", "tpot_ms", "itl_ms", "latency_ms"):
        metrics_deltas[mkey] = {
            skey: compute_metric_delta(
                b_raw["metrics"][mkey][skey],
                c_raw["metrics"][mkey][skey],
                higher_is_better=False,
                unit="ms",
                digits=2,
                single_execution=single_execution,
            )
            for skey in ("mean", "p50", "p95", "p99")
        }

    out_tps_delta = compute_metric_delta(
        b_raw["output_throughput_tps"],
        c_raw["output_throughput_tps"],
        higher_is_better=True,
        unit="tok/s",
        digits=2,
        single_execution=single_execution,
    )
    tot_tps_delta = compute_metric_delta(
        b_raw["total_token_throughput_tps"],
        c_raw["total_token_throughput_tps"],
        higher_is_better=True,
        unit="tok/s",
        digits=2,
        single_execution=single_execution,
    )
    req_tps_delta = compute_metric_delta(
        b_raw["request_throughput_rps"],
        c_raw["request_throughput_rps"],
        higher_is_better=True,
        unit="req/s",
        digits=4,
        single_execution=single_execution,
    )
    fail_delta = compute_metric_delta(
        b_raw["failure_rate"],
        c_raw["failure_rate"],
        higher_is_better=False,
        unit="ratio",
        is_ratio_pp=True,
        digits=6,
        single_execution=single_execution,
    )
    kv_delta = compute_metric_delta(
        b_raw["kv_cache_peak_pct"],
        c_raw["kv_cache_peak_pct"],
        higher_is_better=False,
        unit="%",
        digits=2,
        single_execution=single_execution,
    )

    pt_statuses = {b_agg["status"], c_agg["status"]}
    if "error" in pt_statuses:
        pt_status = "error"
    elif "partial" in pt_statuses:
        pt_status = "partial"
    else:
        pt_status = "ok"

    inc_reasons = list(
        dict.fromkeys([*b_agg["incomplete_reasons"], *c_agg["incomplete_reasons"]])
    )
    round_cov = analyze_round_coverage(
        b_agg.get("raw_round_numbers") or [],
        c_agg.get("raw_round_numbers") or [],
        expected_base_rounds=b_agg.get("expected_rounds"),
        expected_cand_rounds=c_agg.get("expected_rounds"),
        single_execution=single_execution,
        allow_different_repeat=allow_different_repeat,
    )

    row_id = _perf_row_id(cond, is_legacy=not comparable)
    display_lk = str(b_entry.get("display_load_key") or _format_load_key_id(cond))
    eff_lk = str(b_entry.get("load_key") or display_lk)
    row = {
        "row_id": row_id,
        "load_key": eff_lk,
        "display_load_key": display_lk,
        "workload": cond["display_workload"],
        "workload_name": cond["workload_name"],
        "dataset": cond["dataset"],
        "input_len": cond["input_len"],
        "output_len": cond["output_len"],
        "cache_ratio": cond["cache_ratio"],
        "num_requests": cond["num_requests"],
        "mode": cond["mode"],
        "max_concurrency": cond["max_concurrency"],
        "request_rate": cond["request_rate"],
        "burstiness": cond["burstiness"],
        "seed": cond["seed"],
        "payload_digest": cond["payload_digest"],
        "override_payload_digest": cond["override_payload_digest"],
        "num_warmup_requests": cond["num_warmup_requests"],
        "flush_cache": cond["flush_cache"],
        "comparable": comparable,
        "unknown_conditions": list(unknown_conditions),
        "comparability_reasons": list(comparability_reasons),
        "rounds": min(b_agg["rounds"], c_agg["rounds"]),
        "baseline_rounds": b_agg["rounds"],
        "candidate_rounds": c_agg["rounds"],
        "duplicate_rounds": round_cov["duplicate_rounds"],
        "missing_rounds": round_cov["missing_rounds"],
        "round_coverage": round_cov,
        "_round_reasons": list(round_cov["reasons"]),
        "baseline_run_ids": b_agg["run_ids"],
        "candidate_run_ids": c_agg["run_ids"],
        "baseline_job_id": b_entry["selected_job_id"],
        "candidate_job_id": c_entry["selected_job_id"],
        "status": pt_status,
        "incomplete_reasons": inc_reasons,
        "output_throughput_tps": out_tps_delta,
        "total_token_throughput_tps": tot_tps_delta,
        "request_throughput_rps": req_tps_delta,
        "ttft_p95_ms": metrics_deltas["ttft_ms"]["p95"],
        "tpot_p95_ms": metrics_deltas["tpot_ms"]["p95"],
        "e2e_p95_ms": metrics_deltas["latency_ms"]["p95"],
        "ttft_ms": metrics_deltas["ttft_ms"],
        "tpot_ms": metrics_deltas["tpot_ms"],
        "itl_ms": metrics_deltas["itl_ms"],
        "latency_ms": metrics_deltas["latency_ms"],
        "failure_rate": fail_delta,
        "goodput_rps": goodput_delta,
        "telemetry": {
            "kv_cache_peak_pct": kv_delta,
            "baseline_max_waiting_reqs": b_agg["max_waiting_reqs"],
            "candidate_max_waiting_reqs": c_agg["max_waiting_reqs"],
            "baseline_max_running_reqs": b_agg["max_running_reqs"],
            "candidate_max_running_reqs": c_agg["max_running_reqs"],
            "baseline_available": b_agg["kv_cache_peak_pct"] is not None
            or b_agg["max_waiting_reqs"] is not None,
            "candidate_available": c_agg["kv_cache_peak_pct"] is not None
            or c_agg["max_waiting_reqs"] is not None,
        },
        "round_details": {
            "baseline": b_agg["round_details"],
            "candidate": c_agg["round_details"],
        },
    }
    raw_pair = {
        "b": b_raw,
        "c": c_raw,
        "same_goodput_slo": same_goodput_slo,
    }
    return row, raw_pair


def _make_unmatched_perf_row(
    entry: Mapping[str, Any],
    *,
    side: str,
    reason_code: str,
    reason: str,
    unknown_conditions: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build a normalized unmatched performance row with stable row_id and load_key."""
    cond = entry["cond"]
    row: dict[str, Any] = {
        "side": side,
        "row_id": entry["row_id"],
        "load_key": entry["load_key"],
        "display_load_key": entry["display_load_key"],
        "workload": cond["display_workload"],
        "workload_name": cond["workload_name"],
        "mode": cond["mode"],
        "max_concurrency": cond["max_concurrency"],
        "request_rate": cond["request_rate"],
        "input_len": cond["input_len"],
        "output_len": cond["output_len"],
        "rounds": entry["agg"]["rounds"],
        "run_ids": entry["agg"]["run_ids"],
        "reason_code": reason_code,
        "reason": reason,
    }
    if unknown_conditions:
        row["unknown_conditions"] = list(unknown_conditions)
    return row


def compare_sessions_summary(
    base_session: Mapping[str, Any],
    cand_session: Mapping[str, Any] | None = None,
    *,
    baseline_job_id: str | None = None,
    candidate_job_id: str | None = None,
    workload_filter: str | None = None,
    workload_q: str | None = None,
    stat: str = "p95",
    rules: Mapping[str, float] | None = None,
    cases_loader: Callable[[str], list[dict[str, Any]]] | None = None,
    dataset_pair_summarizer: Callable[..., dict[str, Any]] | None = None,
    allow_different_repeat: bool = False,
) -> dict[str, Any]:
    """Compute the unified A/B comparison result consumed by both UI and Agent API."""
    if stat not in {"mean", "p50", "p95", "p99"}:
        raise ValueError(f"invalid stat {stat!r}; expected one of mean, p50, p95, p99")

    cand = cand_session if cand_session is not None else base_session
    same_session = base_session["session_id"] == cand["session_id"]
    distinct_same_session_jobs = bool(
        same_session
        and baseline_job_id
        and candidate_job_id
        and baseline_job_id != candidate_job_id
    )
    same_job_selected = bool(
        same_session
        and baseline_job_id
        and candidate_job_id
        and baseline_job_id == candidate_job_id
    )
    single_execution = same_session and not distinct_same_session_jobs
    comparison_mode = (
        "cross_session"
        if not same_session
        else ("same_session_jobs" if distinct_same_session_jobs else "single")
    )

    ambiguities: list[dict[str, Any]] = []
    workload_match_mode: str | None = None

    def _apply_workload_filters(
        bg: dict[tuple[Any, ...], dict[str, Any]],
        bl: dict[tuple[Any, ...], dict[str, Any]],
        cg: dict[tuple[Any, ...], dict[str, Any]] | None,
        cl: dict[tuple[Any, ...], dict[str, Any]] | None,
    ) -> tuple[
        dict[tuple[Any, ...], dict[str, Any]],
        dict[tuple[Any, ...], dict[str, Any]],
        dict[tuple[Any, ...], dict[str, Any]] | None,
        dict[tuple[Any, ...], dict[str, Any]] | None,
        str | None,
    ]:
        if not workload_filter and not workload_q:
            return bg, bl, cg, cl, None
        had_any = bool(bg or bl or (cg or {}) or (cl or {}))

        def _flt(
            d: dict[tuple[Any, ...], dict[str, Any]] | None,
            *,
            wl_exact: str | None,
            wl_fuzzy: str | None,
        ):
            if d is None:
                return None
            return {
                k: v
                for k, v in d.items()
                if _entry_matches_workload(
                    v, workload_filter=wl_exact, workload_q=wl_fuzzy
                )
            }

        f_bg = _flt(bg, wl_exact=workload_filter, wl_fuzzy=workload_q)
        f_bl = _flt(bl, wl_exact=workload_filter, wl_fuzzy=workload_q)
        f_cg = _flt(cg, wl_exact=workload_filter, wl_fuzzy=workload_q)
        f_cl = _flt(cl, wl_exact=workload_filter, wl_fuzzy=workload_q)
        any_matched = bool(f_bg or f_bl or (f_cg or {}) or (f_cl or {}))
        if any_matched:
            mode = "fuzzy" if workload_q else "exact"
            return f_bg, f_bl, f_cg, f_cl, mode  # type: ignore[return-value]

        # Exact-first with legacy substring fallback only when exact matched nothing & workload is not an opaque row ID
        wl_norm = workload_filter.strip().lower() if workload_filter else ""
        if (
            workload_filter
            and not workload_q
            and had_any
            and not wl_norm.startswith(("lp_", "leg_"))
        ):
            fb_bg = _flt(bg, wl_exact=None, wl_fuzzy=workload_filter)
            fb_bl = _flt(bl, wl_exact=None, wl_fuzzy=workload_filter)
            fb_cg = _flt(cg, wl_exact=None, wl_fuzzy=workload_filter)
            fb_cl = _flt(cl, wl_exact=None, wl_fuzzy=workload_filter)
            if fb_bg or fb_bl or (fb_cg or {}) or (fb_cl or {}):
                return fb_bg, fb_bl, fb_cg, fb_cl, "fuzzy_fallback"  # type: ignore[return-value]

        return f_bg, f_bl, f_cg, f_cl, "unmatched"  # type: ignore[return-value]

    had_any_perf_before_filter = False
    if single_execution:
        eff_job_filter = candidate_job_id or baseline_job_id
        b_grouped, b_legacy, b_amb = _group_side_runs(
            base_session, job_id_filter=eff_job_filter
        )
        _assign_entry_identities(baseline_strict=b_grouped, baseline_legacy=b_legacy)
        had_any_perf_before_filter = bool(b_grouped or b_legacy)
        b_grouped, b_legacy, _, _, workload_match_mode = _apply_workload_filters(
            b_grouped, b_legacy, None, None
        )
        kept_rids = {v["row_id"] for v in (*b_grouped.values(), *b_legacy.values())}
        rid_to_lk = {
            v["row_id"]: v["load_key"]
            for v in (*b_grouped.values(), *b_legacy.values())
        }
        for amb in b_amb:
            if not (workload_filter or workload_q) or amb.get("row_id") in kept_rids:
                if amb.get("row_id") in rid_to_lk:
                    amb["load_key"] = rid_to_lk[amb["row_id"]]
                ambiguities.append(amb)
        c_grouped = b_grouped
        c_legacy = dict(b_legacy)
    else:
        b_grouped, b_legacy, b_amb = _group_side_runs(
            base_session, job_id_filter=baseline_job_id
        )
        c_grouped, c_legacy, c_amb = _group_side_runs(
            cand, job_id_filter=candidate_job_id
        )
        _assign_entry_identities(
            baseline_strict=b_grouped,
            baseline_legacy=b_legacy,
            candidate_strict=c_grouped,
            candidate_legacy=c_legacy,
        )
        had_any_perf_before_filter = bool(
            b_grouped or b_legacy or c_grouped or c_legacy
        )
        b_grouped, b_legacy, f_cg, f_cl, workload_match_mode = _apply_workload_filters(
            b_grouped, b_legacy, c_grouped, c_legacy
        )
        assert f_cg is not None and f_cl is not None
        c_grouped, c_legacy = f_cg, f_cl
        kept_rids = {
            v["row_id"]
            for v in (
                *b_grouped.values(),
                *b_legacy.values(),
                *c_grouped.values(),
                *c_legacy.values(),
            )
        }
        rid_to_lk = {
            v["row_id"]: v["load_key"]
            for v in (
                *b_grouped.values(),
                *b_legacy.values(),
                *c_grouped.values(),
                *c_legacy.values(),
            )
        }
        for amb in (*b_amb, *c_amb):
            if not (workload_filter or workload_q) or amb.get("row_id") in kept_rids:
                if amb.get("row_id") in rid_to_lk:
                    amb["load_key"] = rid_to_lk[amb["row_id"]]
                ambiguities.append(amb)

    b_legacy_rem = dict(b_legacy)
    c_legacy_rem = dict(c_legacy)

    matched_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    unmatched: list[dict[str, Any]] = []
    comparability_incomplete_reasons: list[str] = []

    def _entry_sort_key(entry: Mapping[str, Any]) -> tuple[Any, ...]:
        cond = entry["cond"]
        return (
            str(cond["display_workload"]),
            cond["mode"],
            cond["max_concurrency"] if cond["max_concurrency"] is not None else 10**9,
            cond["request_rate"] if cond["request_rate"] is not None else 10**9,
        )

    if single_execution:
        for k in sorted(b_grouped.keys(), key=lambda x: _entry_sort_key(b_grouped[x])):
            matched_pairs.append(
                _build_matched_perf_row(
                    b_grouped[k],
                    b_grouped[k],
                    comparable=True,
                    unknown_conditions=[],
                    comparability_reasons=[],
                    single_execution=True,
                    allow_different_repeat=allow_different_repeat,
                )
            )
        for k in sorted(b_legacy.keys(), key=lambda x: _entry_sort_key(b_legacy[x])):
            unk = list(b_legacy[k]["cond"]["unknown_fields"])
            matched_pairs.append(
                _build_matched_perf_row(
                    b_legacy[k],
                    b_legacy[k],
                    comparable=False,
                    unknown_conditions=unk,
                    comparability_reasons=[
                        f"历史记录缺少关键比较条件（{', '.join(unk)}）"
                    ],
                    single_execution=True,
                    allow_different_repeat=allow_different_repeat,
                )
            )
    else:
        matched_strict_keys = sorted(
            (set(b_grouped.keys()) & set(c_grouped.keys())),
            key=lambda k: _entry_sort_key(b_grouped[k]),
        )
        for k in matched_strict_keys:
            matched_pairs.append(
                _build_matched_perf_row(
                    b_grouped[k],
                    c_grouped[k],
                    comparable=True,
                    unknown_conditions=[],
                    comparability_reasons=[],
                    single_execution=False,
                    allow_different_repeat=allow_different_repeat,
                )
            )

        c_all_conds = [v["cond"] for v in (*c_grouped.values(), *c_legacy.values())]
        b_all_conds = [v["cond"] for v in (*b_grouped.values(), *b_legacy.values())]

        b_only_keys = sorted(set(b_grouped.keys()) - set(c_grouped.keys()), key=str)
        c_only_keys = sorted(set(c_grouped.keys()) - set(b_grouped.keys()), key=str)

        b_only_lkey_counts: dict[tuple[Any, ...], int] = {}
        for k in b_only_keys:
            lk = _legacy_load_point_key(b_grouped[k]["cond"])
            b_only_lkey_counts[lk] = b_only_lkey_counts.get(lk, 0) + 1
        c_only_lkey_counts: dict[tuple[Any, ...], int] = {}
        for k in c_only_keys:
            lk = _legacy_load_point_key(c_grouped[k]["cond"])
            c_only_lkey_counts[lk] = c_only_lkey_counts.get(lk, 0) + 1

        ambiguous_c_legacy: dict[tuple[Any, ...], int] = {}
        ambiguous_b_legacy: dict[tuple[Any, ...], int] = {}

        for k in b_only_keys:
            b_entry = b_grouped[k]
            lkey = _legacy_load_point_key(b_entry["cond"])
            if lkey in c_legacy_rem and b_only_lkey_counts.get(lkey, 0) == 1:
                c_entry = c_legacy_rem.pop(lkey)
                unk = list(c_entry["cond"]["unknown_fields"])
                reason = (
                    f"候选历史记录缺少关键比较条件（{', '.join(unk)}），无法认证可比性"
                )
                comparability_incomplete_reasons.append(reason)
                matched_pairs.append(
                    _build_matched_perf_row(
                        b_entry,
                        c_entry,
                        comparable=False,
                        unknown_conditions=unk,
                        comparability_reasons=[reason],
                        single_execution=False,
                        allow_different_repeat=allow_different_repeat,
                    )
                )
            elif lkey in c_legacy_rem:
                n_comp = b_only_lkey_counts[lkey]
                ambiguous_c_legacy[lkey] = n_comp
                unk = list(c_legacy_rem[lkey]["cond"]["unknown_fields"])
                reason = (
                    f"候选历史记录缺少关键比较条件（{', '.join(unk)}），"
                    f"与基线 {n_comp} 条完整记录冲突，无法唯一配对"
                )
                unmatched.append(
                    _make_unmatched_perf_row(
                        b_entry,
                        side="baseline",
                        reason_code="ambiguous_legacy_match",
                        reason=reason,
                    )
                )
            else:
                code, reason = _explain_mismatch(
                    b_entry["cond"], c_all_conds, "baseline"
                )
                unmatched.append(
                    _make_unmatched_perf_row(
                        b_entry, side="baseline", reason_code=code, reason=reason
                    )
                )

        for k in c_only_keys:
            c_entry = c_grouped[k]
            lkey = _legacy_load_point_key(c_entry["cond"])
            if lkey in b_legacy_rem and c_only_lkey_counts.get(lkey, 0) == 1:
                b_entry = b_legacy_rem.pop(lkey)
                unk = list(b_entry["cond"]["unknown_fields"])
                reason = (
                    f"基线历史记录缺少关键比较条件（{', '.join(unk)}），无法认证可比性"
                )
                comparability_incomplete_reasons.append(reason)
                matched_pairs.append(
                    _build_matched_perf_row(
                        b_entry,
                        c_entry,
                        comparable=False,
                        unknown_conditions=unk,
                        comparability_reasons=[reason],
                        single_execution=False,
                        allow_different_repeat=allow_different_repeat,
                    )
                )
            elif lkey in b_legacy_rem:
                n_comp = c_only_lkey_counts[lkey]
                ambiguous_b_legacy[lkey] = n_comp
                unk = list(b_legacy_rem[lkey]["cond"]["unknown_fields"])
                reason = (
                    f"基线历史记录缺少关键比较条件（{', '.join(unk)}），"
                    f"与候选 {n_comp} 条完整记录冲突，无法唯一配对"
                )
                unmatched.append(
                    _make_unmatched_perf_row(
                        c_entry,
                        side="candidate",
                        reason_code="ambiguous_legacy_match",
                        reason=reason,
                    )
                )
            else:
                code, reason = _explain_mismatch(
                    c_entry["cond"], b_all_conds, "candidate"
                )
                unmatched.append(
                    _make_unmatched_perf_row(
                        c_entry, side="candidate", reason_code=code, reason=reason
                    )
                )

        # Legacy-vs-legacy best-effort inspection pairs (skip keys already ambiguous against strict rows)
        for k in sorted(
            (set(b_legacy_rem.keys()) & set(c_legacy_rem.keys()))
            - set(ambiguous_b_legacy.keys())
            - set(ambiguous_c_legacy.keys()),
            key=str,
        ):
            b_entry = b_legacy_rem.pop(k)
            c_entry = c_legacy_rem.pop(k)
            unk = sorted(
                set(b_entry["cond"]["unknown_fields"])
                | set(c_entry["cond"]["unknown_fields"])
            )
            reason = f"历史记录缺少关键比较条件（{', '.join(unk)}），仅展示供检视，无法认证可比性"
            comparability_incomplete_reasons.append(reason)
            matched_pairs.append(
                _build_matched_perf_row(
                    b_entry,
                    c_entry,
                    comparable=False,
                    unknown_conditions=unk,
                    comparability_reasons=[reason],
                    single_execution=False,
                    allow_different_repeat=allow_different_repeat,
                )
            )
        for k, b_entry in sorted(b_legacy_rem.items(), key=lambda kv: str(kv[0])):
            unk = list(b_entry["cond"]["unknown_fields"])
            if k in ambiguous_b_legacy:
                n_comp = ambiguous_b_legacy[k]
                reason = (
                    f"基线历史记录缺少关键比较条件（{', '.join(unk)}），"
                    f"与候选 {n_comp} 条完整记录冲突，无法唯一配对"
                )
                comparability_incomplete_reasons.append(reason)
                unmatched.append(
                    _make_unmatched_perf_row(
                        b_entry,
                        side="baseline",
                        reason_code="ambiguous_legacy_match",
                        reason=reason,
                        unknown_conditions=unk,
                    )
                )
            else:
                unmatched.append(
                    _make_unmatched_perf_row(
                        b_entry,
                        side="baseline",
                        reason_code="only_in_baseline",
                        reason=f"仅存在于基线会话（缺少关键条件：{', '.join(unk)}）",
                        unknown_conditions=unk,
                    )
                )
        for k, c_entry in sorted(c_legacy_rem.items(), key=lambda kv: str(kv[0])):
            unk = list(c_entry["cond"]["unknown_fields"])
            if k in ambiguous_c_legacy:
                n_comp = ambiguous_c_legacy[k]
                reason = (
                    f"候选历史记录缺少关键比较条件（{', '.join(unk)}），"
                    f"与基线 {n_comp} 条完整记录冲突，无法唯一配对"
                )
                comparability_incomplete_reasons.append(reason)
                unmatched.append(
                    _make_unmatched_perf_row(
                        c_entry,
                        side="candidate",
                        reason_code="ambiguous_legacy_match",
                        reason=reason,
                        unknown_conditions=unk,
                    )
                )
            else:
                unmatched.append(
                    _make_unmatched_perf_row(
                        c_entry,
                        side="candidate",
                        reason_code="only_in_candidate",
                        reason=f"仅存在于候选会话（缺少关键条件：{', '.join(unk)}）",
                        unknown_conditions=unk,
                    )
                )

    matched_pairs.sort(
        key=lambda pair: (
            str(pair[0]["workload"]),
            str(pair[0]["mode"]),
            (
                pair[0]["max_concurrency"]
                if pair[0]["max_concurrency"] is not None
                else 10**9
            ),
            pair[0]["request_rate"] if pair[0]["request_rate"] is not None else 10**9,
            str(pair[0]["load_key"]),
        )
    )
    matched = [row for row, _ in matched_pairs]
    matched_raw = [raw for _, raw in matched_pairs]

    # Propagate performance round coverage gaps/duplicates (F03)
    for pt in matched:
        for rr in pt.pop("_round_reasons", []) or []:
            comparability_incomplete_reasons.append(f"{pt['load_key']}: {rr}")

    correctness, unmatched_ds = _compare_correctness_runs(
        base_session,
        cand,
        same_session=same_session,
        single_execution=single_execution,
        baseline_job_id=baseline_job_id,
        candidate_job_id=candidate_job_id,
        cases_loader=cases_loader,
        dataset_pair_summarizer=dataset_pair_summarizer,
        ambiguities=ambiguities,
    )

    # Build Pareto data & peaks across both strict and legacy entries for each side
    b_all_entries = {**b_grouped, **b_legacy}
    c_all_entries = {**c_grouped, **c_legacy}

    def _build_side_pareto(
        grouped_map: Mapping[tuple[Any, ...], Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        pts: list[dict[str, Any]] = []
        for entry in grouped_map.values():
            cond = entry["cond"]
            agg = entry["agg"]
            tpot = (agg.get("metrics") or {}).get("tpot_ms", {}).get(stat)
            tps = agg.get("output_throughput_tps")
            if tpot is not None and tpot > 0 and tps is not None:
                pts.append(
                    {
                        "row_id": entry["row_id"],
                        "load_key": entry["load_key"],
                        "display_load_key": entry["display_load_key"],
                        "workload": cond["display_workload"],
                        "mode": cond["mode"],
                        "max_concurrency": cond["max_concurrency"],
                        "request_rate": cond["request_rate"],
                        "tpot_ms": tpot,
                        "single_user_tps": round(1000.0 / tpot, 2),
                        "output_throughput_tps": round(tps, 2),
                    }
                )
        return compute_pareto_frontier(pts)

    pareto = {
        "stat": stat,
        "baseline": _build_side_pareto(b_all_entries),
        "candidate": _build_side_pareto(c_all_entries),
    }

    peaks = {
        "stat": stat,
        "baseline": _compute_side_peaks(b_all_entries, stat),
        "candidate": _compute_side_peaks(c_all_entries, stat),
    }

    # Surface unilateral / condition-conflicting dataset evaluations in unmatched
    if not single_execution:
        unmatched.extend(unmatched_ds)
        for corr in correctness:
            if corr["eval_type"] in {"dataset", "badcase"}:
                comparability_incomplete_reasons.extend(
                    corr.get("_item_incomplete_reasons") or []
                )

    # Evaluate completeness & optional rules (unified with ai_infra_bench.compare using full input precision!)
    triggered_rules: list[dict[str, Any]] = []
    missing_rule_reasons: list[str] = []
    active_rules = {
        k: float(v) for k, v in (rules or {}).items() if _finite(v) is not None
    }

    _PERF_RULE_SPECS = (
        ("max_throughput_drop_pct", "pct_drop", "输出吞吐下降", "%"),
        ("max_goodput_drop_pct", "pct_drop", "Goodput 下降", "%"),
        ("max_ttft_increase_pct", "pct_increase", f"TTFT ({stat.upper()}) 升高", "%"),
        ("max_tpot_increase_pct", "pct_increase", f"TPOT ({stat.upper()}) 升高", "%"),
        ("max_e2e_increase_pct", "pct_increase", f"E2E ({stat.upper()}) 升高", "%"),
        ("max_latency_increase_pct", "pct_increase", f"E2E ({stat.upper()}) 升高", "%"),
        ("max_failure_rate_increase_pp", "pp_increase", "失败率升高", "pp"),
    )

    def _raw_pair_for_perf_rule(
        raw_obj: Mapping[str, Any], rname: str
    ) -> tuple[float | None, float | None]:
        b_r = raw_obj["b"]
        c_r = raw_obj["c"]
        if rname == "max_throughput_drop_pct":
            return b_r["output_throughput_tps"], c_r["output_throughput_tps"]
        if rname == "max_goodput_drop_pct":
            if not raw_obj["same_goodput_slo"]:
                return None, None
            return b_r["request_goodput_rps"], c_r["request_goodput_rps"]
        if rname == "max_ttft_increase_pct":
            return b_r["metrics"]["ttft_ms"][stat], c_r["metrics"]["ttft_ms"][stat]
        if rname == "max_tpot_increase_pct":
            return b_r["metrics"]["tpot_ms"][stat], c_r["metrics"]["tpot_ms"][stat]
        if rname in {"max_e2e_increase_pct", "max_latency_increase_pct"}:
            return (
                b_r["metrics"]["latency_ms"][stat],
                c_r["metrics"]["latency_ms"][stat],
            )
        if rname == "max_failure_rate_increase_pp":
            return b_r["failure_rate"], c_r["failure_rate"]
        return None, None

    if active_rules and single_execution:
        if same_job_selected:
            missing_rule_reasons.append(
                f"基线与候选指向同一任务 ({baseline_job_id})，缺少独立对照，无法判定跨版本退化"
            )
        else:
            missing_rule_reasons.append(
                "当前为单次执行查看（缺少独立对照），无法判定跨版本退化"
            )
    elif active_rules:
        for rname, _mode, _label, _unit in _PERF_RULE_SPECS:
            if rname in active_rules and not matched:
                missing_rule_reasons.append(
                    f"已配置规则 {rname}，但缺少可配对的性能负载点"
                )

        for pt, raw_obj in zip(matched, matched_raw):
            for rname, rmode, rlabel, runit in _PERF_RULE_SPECS:
                if rname not in active_rules:
                    continue
                limit = active_rules[rname]
                b_val, c_val = _raw_pair_for_perf_rule(raw_obj, rname)
                ok, raw_actual = evaluate_metric_rule(
                    b_val, c_val, limit=limit, mode=rmode
                )
                if ok is None or raw_actual is None:
                    if rname == "max_goodput_drop_pct" and not raw_obj.get(
                        "same_goodput_slo"
                    ):
                        missing_rule_reasons.append(
                            f"{pt['load_key']} 缺少一致的 Goodput SLO，无法评估 {rname}"
                        )
                    elif (
                        rmode in {"pct_drop", "pct_increase"}
                        and b_val is not None
                        and abs(float(b_val)) <= 1e-12
                    ):
                        missing_rule_reasons.append(
                            f"{pt['load_key']} {rlabel} 基线为 0，无法计算百分比变化 ({rname})"
                        )
                    else:
                        missing_rule_reasons.append(
                            f"{pt['load_key']} 缺少必需指标 ({rlabel})，无法评估 {rname}"
                        )
                    continue
                if not ok:
                    signed_val = -raw_actual if rmode == "pct_drop" else raw_actual
                    signed_limit = -limit if rmode == "pct_drop" else limit
                    disp_actual = format_rule_actual(signed_val, signed_limit)
                    val_str = format_rule_actual_str(
                        signed_val, signed_limit, signed=True
                    )
                    lim_num_str = format_rule_threshold(limit)
                    lim_str = (
                        f"-{lim_num_str}%"
                        if rmode == "pct_drop"
                        else (
                            f"+{lim_num_str} {runit}"
                            if runit == "pp"
                            else f"+{lim_num_str}%"
                        )
                    )
                    unit_suffix = f" {runit}" if runit == "pp" else runit
                    triggered_rules.append(
                        {
                            "rule": rname,
                            "limit": limit,
                            "actual": disp_actual,
                            "row_id": pt["row_id"],
                            "load_key": pt["load_key"],
                            "display_load_key": pt["display_load_key"],
                            "message": f"{pt['load_key']} {rlabel} {val_str}{unit_suffix} 超过阈值 {lim_str}",
                        }
                    )

        if "max_accuracy_drop_pp" in active_rules:
            limit = active_rules["max_accuracy_drop_pp"]
            ds_items = [c for c in correctness if c["eval_type"] == "dataset"]
            bc_acc_items = [
                c
                for c in correctness
                if c["eval_type"] == "badcase" and c.get("comparable", True)
            ]
            if not ds_items and not bc_acc_items:
                missing_rule_reasons.append(
                    "已配置规则 max_accuracy_drop_pp，但缺少可配对的数据集或回归集评测"
                )
            for corr in (*ds_items, *bc_acc_items):
                if corr["eval_type"] == "badcase":
                    b_acc = corr.get("baseline_accuracy")
                    c_acc = corr.get("candidate_accuracy")
                else:
                    b_acc = corr.get("_raw_baseline_accuracy")
                    c_acc = corr.get("_raw_candidate_accuracy")
                ok, raw_drop_pp = evaluate_metric_rule(
                    b_acc, c_acc, limit=limit, mode="pp_drop"
                )
                if ok is None or raw_drop_pp is None:
                    missing_rule_reasons.append(
                        f"{corr['suite_name']} 缺少双侧准确率，无法评估 max_accuracy_drop_pp"
                    )
                    corr["passed"] = None
                    continue
                if not ok:
                    signed_dpp = -raw_drop_pp
                    disp_actual = format_rule_actual(signed_dpp, -limit)
                    val_str = format_rule_actual_str(signed_dpp, -limit, signed=True)
                    lim_num_str = format_rule_threshold(limit)
                    triggered_rules.append(
                        {
                            "rule": "max_accuracy_drop_pp",
                            "limit": limit,
                            "actual": disp_actual,
                            "suite_name": corr["suite_name"],
                            "message": f"{corr['suite_name']} 准确率下降 {val_str} pp 超过阈值 -{lim_num_str} pp",
                        }
                    )
                    corr["passed"] = False
                elif (
                    corr["eval_type"] == "dataset"
                    and corr.get("status") == "ok"
                    and corr.get("comparable", True)
                    and not (corr.get("_item_incomplete_reasons") or [])
                ):
                    corr["passed"] = True
                elif corr["eval_type"] == "dataset":
                    corr["passed"] = None

    # Strip internal full-precision / helper keys before serialization
    corr_item_incomplete_flags: dict[int, bool] = {}
    for idx_c, corr in enumerate(correctness):
        corr_item_incomplete_flags[idx_c] = bool(
            corr.pop("_item_incomplete_reasons", None)
        )
        corr.pop("_raw_baseline_accuracy", None)
        corr.pop("_raw_candidate_accuracy", None)

    # Numerical checks ONLY govern A/B pass/fail when reference provenance proves baseline <-> candidate!
    numerical_failures = [
        c
        for c in correctness
        if c["eval_type"] in {"logits", "hidden_states"}
        and c.get("candidate_eval_id") is not None
        and c.get("reference_matches_baseline") is True
        and c.get("passed") is False
    ]
    numerical_passes = [
        c
        for c in correctness
        if c["eval_type"] in {"logits", "hidden_states"}
        and c.get("candidate_eval_id") is not None
        and c.get("reference_matches_baseline") is True
        and c.get("passed") is True
    ]
    if not single_execution:
        for nf in numerical_failures:
            triggered_rules.append(
                {
                    "rule": f"{nf['eval_type']}_tolerance",
                    "suite_name": nf["suite_name"],
                    "message": f"{nf['suite_name']} 数值校验未通过",
                }
            )
        for nc in correctness:
            if nc["eval_type"] not in {"logits", "hidden_states"}:
                continue
            if nc.get("reference_matches_baseline") is not True:
                warn = (
                    nc.get("reference_warning")
                    or f"{nc['suite_name']} 数值校验参考来源未经核实，不能作为跨版本通过依据"
                )
                comparability_incomplete_reasons.append(warn)
            elif nc.get("passed") is None:
                comparability_incomplete_reasons.append(
                    f"{nc['suite_name']} 数值校验未产出通过/失败判定"
                )

    # Badcase P0 regression gates
    badcase_passes: list[dict[str, Any]] = []
    if not single_execution:
        for bc in correctness:
            if bc["eval_type"] != "badcase" or not bc.get("comparable"):
                continue
            req_fail = bc.get("required_failures") or []
            if req_fail:
                bc["passed"] = False
                triggered_rules.append(
                    {
                        "rule": "badcase_p0_gate",
                        "suite_name": bc["suite_name"],
                        "limit": 0,
                        "actual": len(req_fail),
                        "message": f"{bc['suite_name']} 必测 Badcase 未通过: {', '.join(req_fail)}",
                    }
                )
            elif bc.get("passed") is True:
                badcase_passes.append(bc)

    has_comparable_perf = any(pt.get("comparable", True) for pt in matched)
    has_comparable_corr = any(
        (
            c["eval_type"] in {"dataset", "badcase"}
            and c.get("comparable", True)
            and c.get("baseline_eval_id")
            and c.get("candidate_eval_id")
            and not corr_item_incomplete_flags.get(idx_c, False)
        )
        or (
            c["eval_type"] in {"logits", "hidden_states"}
            and c.get("candidate_eval_id") is not None
            and c.get("reference_matches_baseline") is True
            and c.get("passed") is not None
        )
        for idx_c, c in enumerate(correctness)
    )
    has_partial_or_error = any(
        pt["status"] in {"partial", "error"} for pt in matched
    ) or any(c.get("status") in {"partial", "error"} for c in correctness)

    workload_match_note: str | None = None
    if workload_match_mode == "fuzzy_fallback" and workload_filter:
        workload_match_note = (
            f"精确匹配 workload={workload_filter!r} 无结果，已按子串回退展示"
            f"（匹配 {len(matched)} 点 / 未匹配 {len(unmatched)} 点）；"
            "回退匹配不作为自动通过依据，请改用精确负载名/row_id 或显式模糊查询 workload_q"
        )

    incomplete_reasons: list[str] = []
    if not single_execution:
        if workload_match_note:
            incomplete_reasons.append(workload_match_note)
        if not has_comparable_perf and not has_comparable_corr:
            if unmatched:
                incomplete_reasons.append(
                    "两侧会话均存在记录，但无匹配的可比负载点或同条件评测"
                )
            elif comparability_incomplete_reasons:
                incomplete_reasons.extend(comparability_incomplete_reasons)
            elif (
                (workload_filter or workload_q)
                and had_any_perf_before_filter
                and workload_match_mode == "unmatched"
            ):
                filter_desc = (
                    f"workload={workload_filter!r}"
                    if workload_filter
                    else f"workload_q={workload_q!r}"
                )
                incomplete_reasons.append(f"未找到匹配负载条件 {filter_desc} 的记录")
            else:
                incomplete_reasons.append("所选会话暂无可比较的性能或正确性记录")
        else:
            incomplete_reasons.extend(comparability_incomplete_reasons)
            if (
                not has_comparable_perf
                and not unmatched
                and (workload_filter or workload_q)
                and had_any_perf_before_filter
                and workload_match_mode == "unmatched"
            ):
                filter_desc = (
                    f"workload={workload_filter!r}"
                    if workload_filter
                    else f"workload_q={workload_q!r}"
                )
                incomplete_reasons.append(
                    f"未找到匹配负载条件 {filter_desc} 的性能记录"
                )
        if unmatched:
            incomplete_reasons.append(
                f"存在 {len(unmatched)} 个未匹配负载点或单侧评测项"
            )
            for u in unmatched:
                r = u.get("reason")
                if r:
                    incomplete_reasons.append(f"{u.get('load_key')}: {r}")
    incomplete_reasons.extend(missing_rule_reasons)
    if has_partial_or_error:
        for pt in matched:
            if pt["status"] in {"partial", "error"}:
                detail = "; ".join(pt.get("incomplete_reasons") or []) or pt["status"]
                incomplete_reasons.append(f"{pt['load_key']} 执行不完整 ({detail})")
        for c in correctness:
            if c.get("status") in {"partial", "error"}:
                detail = c.get("incomplete_reason") or c.get("status")
                incomplete_reasons.append(
                    f"{c['suite_name']} 评测执行不完整 ({detail})"
                )

    incomplete_reasons = list(dict.fromkeys(incomplete_reasons))

    if (
        not single_execution
        and not has_comparable_perf
        and not has_comparable_corr
        and unmatched
    ):
        overall_status = "incomparable"
    elif incomplete_reasons:
        overall_status = (
            "partial"
            if (
                has_partial_or_error
                and not unmatched
                and not missing_rule_reasons
                and not comparability_incomplete_reasons
            )
            else "incomplete"
        )
    else:
        overall_status = "ok"

    incomparable_reason = "；".join(incomplete_reasons) if incomplete_reasons else None

    # Verdict & exit_code precedence (2 > 1 > 0), shared with ai_infra_bench.compare!
    any_rule_passed = (not single_execution) and (
        (bool(active_rules) and not missing_rule_reasons and not triggered_rules)
        or bool(numerical_passes)
        or bool(badcase_passes)
    )
    verdict, passed, exit_code = resolve_verdict(
        incomplete_reasons=incomplete_reasons,
        any_rule_failed=bool(triggered_rules),
        any_rule_passed=any_rule_passed,
    )

    query_parts: dict[str, Any] = {
        "view": "compare",
        "base": base_session["session_id"],
        "candidate": cand["session_id"],
    }
    if baseline_job_id:
        query_parts["base_job"] = baseline_job_id
    if candidate_job_id:
        query_parts["cand_job"] = candidate_job_id
    if workload_filter:
        query_parts["workload"] = workload_filter
    if workload_q:
        query_parts["workload_q"] = workload_q
    if stat != "p95":
        query_parts["stat"] = stat
    for rname in sorted(active_rules):
        query_parts[rname] = format_rule_threshold(active_rules[rname])
    ui_path = "/studio?" + urllib.parse.urlencode(query_parts)

    return sanitize_json_value(
        {
            "baseline_session_id": base_session["session_id"],
            "candidate_session_id": cand["session_id"],
            "baseline_session": _session_brief(base_session),
            "candidate_session": _session_brief(cand),
            "same_session": same_session,
            "single_execution": single_execution,
            "comparison_mode": comparison_mode,
            "baseline_job_id": baseline_job_id,
            "candidate_job_id": candidate_job_id,
            "workload": workload_filter,
            "workload_q": workload_q,
            "workload_match_mode": workload_match_mode,
            "workload_match_note": workload_match_note,
            "stat": stat,
            "stats_note": STATS_AGGREGATION_NOTE,
            "status": overall_status,
            "verdict": verdict,
            "exit_code": exit_code,
            "passed": passed,
            "incomparable_reason": incomparable_reason,
            "incomparable_reasons": incomplete_reasons,
            "rules": active_rules,
            "triggered_rules": triggered_rules,
            "matched_count": len(matched),
            "unmatched_count": len(unmatched),
            "matched": matched,
            "unmatched": unmatched,
            "ambiguities": ambiguities,
            "correctness": correctness,
            "peaks": peaks,
            "pareto": pareto,
            "config_diffs": _compute_config_diffs(base_session, cand),
            "ui_path": ui_path,
        }
    )


def _session_brief(session: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "session_id": session.get("session_id"),
        "name": session.get("name"),
        "base_url": session.get("base_url"),
        "status": session.get("status"),
        "mode": session.get("mode"),
        "model": session.get("model")
        or (session.get("labels") or {}).get("model")
        or (session.get("server_info") or {}).get("model"),
        "revision": session.get("revision")
        or (session.get("labels") or {}).get("revision"),
        "is_baseline": bool(session.get("is_baseline")),
        "started_at": session.get("started_at"),
        "stopped_at": session.get("stopped_at"),
        "labels": redact_secrets(session.get("labels") or {}),
    }


def _clean_session_plot_label(session: Mapping[str, Any]) -> str:
    brief = _session_brief(session)
    model = str(brief.get("model") or "").strip()
    rev = str(brief.get("revision") or "").strip()
    if rev and model and rev.lower() == model.lower():
        rev = ""
    raw_name = str(brief.get("name") or "").strip()
    if model:
        name_parts = [p.strip() for p in re.split(r"\s*·\s*", raw_name) if p.strip()]
        has_model = any(p.lower() == model.lower() for p in name_parts)
        if not raw_name or has_model:
            return f"{model} ({rev})" if rev else model
        if rev and rev.lower() not in raw_name.lower():
            return f"{raw_name} ({rev})"
        return raw_name
    if raw_name:
        if rev and rev.lower() not in raw_name.lower():
            return f"{raw_name} ({rev})"
        return raw_name
    return str(brief.get("session_id") or "session")[:16]


def bench_run_to_plot_record(run: Mapping[str, Any], label: str) -> dict[str, Any]:
    """Convert a SQLite ``bench_runs`` row into a ``plot-metrics`` structured record."""
    snap = run.get("config_snapshot")
    if not isinstance(snap, Mapping):
        snap = {}
    ts_val = _finite(run.get("created_at"))
    ts_str = (
        datetime.fromtimestamp(ts_val).strftime("%Y-%m-%d %H:%M:%S")
        if ts_val is not None and ts_val > 0
        else ""
    )

    wl_dict: dict[str, Any] = {}
    wl_name = snap.get("workload_name") or run.get("workload")
    if wl_name:
        wl_dict["name"] = str(wl_name)
    for field in ("dataset", "input_len", "output_len", "cache_ratio"):
        val = snap.get(field)
        if val is not None:
            wl_dict[field] = val

    record: dict[str, Any] = {
        "kind": "performance",
        "label": label,
        "timestamp": ts_str,
        "mode": str(run.get("mode") or snap.get("mode") or "concurrency"),
        "max_concurrency": run.get("max_concurrency"),
        "peak_concurrency": run.get("peak_concurrency"),
        "request_rate": run.get("request_rate"),
        "summary": dict(run.get("summary") or {}),
        "metrics": dict(run.get("metrics") or {}),
        "spec_tokens": dict(run.get("spec_tokens") or {}),
        "finish_reasons": dict(run.get("finish_reasons") or {}),
    }
    if wl_dict:
        record["workload"] = wl_dict
    return record


def build_sessions_plot_metrics_payload(
    sessions: Sequence[Mapping[str, Any]],
    *,
    baseline_job_id: str | None = None,
    candidate_job_id: str | None = None,
    baseline_session_id: str | None = None,
    workload_filter: str | None = None,
    workload_q: str | None = None,
) -> tuple[list[dict[str, Any]], str | None, str]:
    """Build ``plot-metrics`` input records, default baseline label, and title."""

    def _filtered_runs(
        sess: Mapping[str, Any], *, job_id_filter: str | None = None
    ) -> list[Mapping[str, Any]]:
        out: list[Mapping[str, Any]] = []
        for run in sess.get("bench_runs") or []:
            if run.get("subcommand", "bench") != "bench":
                continue
            if job_id_filter and run.get("job_id") != job_id_filter:
                continue
            if workload_filter or workload_q:
                cond = _extract_run_conditions(run, sess)
                entry = {
                    "cond": cond,
                    "row_id": _perf_row_id(
                        cond, is_legacy=bool(cond.get("unknown_fields"))
                    ),
                    "display_load_key": _format_load_key_id(cond),
                    "load_key": _format_load_key_id(cond),
                }
                if not _entry_matches_workload(
                    entry,
                    workload_filter=workload_filter,
                    workload_q=workload_q,
                ):
                    continue
            out.append(run)
        return out

    records: list[dict[str, Any]] = []
    if not sessions:
        return records, None, "AI Infra Bench Plot Metrics"

    is_same_session = len(sessions) == 1 or (
        len(sessions) == 2
        and sessions[0].get("session_id") == sessions[1].get("session_id")
    )
    if (
        is_same_session
        and baseline_job_id
        and candidate_job_id
        and baseline_job_id != candidate_job_id
    ):
        sess = sessions[0]
        clean = _clean_session_plot_label(sess)
        base_label = f"基线 A · {clean} ({baseline_job_id[-6:]})"
        cand_label = f"候选 B · {clean} ({candidate_job_id[-6:]})"
        for r in _filtered_runs(sess, job_id_filter=baseline_job_id):
            records.append(bench_run_to_plot_record(r, base_label))
        for r in _filtered_runs(sess, job_id_filter=candidate_job_id):
            records.append(bench_run_to_plot_record(r, cand_label))
        return records, base_label, f"Plot Metrics · {clean}"

    if len(sessions) == 2 and sessions[0].get("session_id") != sessions[1].get(
        "session_id"
    ):
        s0, s1 = sessions[0], sessions[1]
        c0 = _clean_session_plot_label(s0)
        c1 = _clean_session_plot_label(s1)
        l0 = f"基线 A · {c0}"
        l1 = f"候选 B · {c1}"
        for r in _filtered_runs(s0, job_id_filter=baseline_job_id):
            records.append(bench_run_to_plot_record(r, l0))
        for r in _filtered_runs(s1, job_id_filter=candidate_job_id):
            records.append(bench_run_to_plot_record(r, l1))
        default_base = (
            l1
            if baseline_session_id and baseline_session_id == s1.get("session_id")
            else l0
        )
        return records, default_base, f"{c0} vs {c1}"

    raw_labels = [_clean_session_plot_label(s) for s in sessions]
    counts: dict[str, int] = {}
    for lbl in raw_labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    seen_lbls: set[str] = set()
    assigned_labels: list[str] = []
    for idx, (sess, base_lbl) in enumerate(zip(sessions, raw_labels), start=1):
        lbl = base_lbl
        if counts.get(base_lbl, 0) > 1 or lbl in seen_lbls:
            sid_tail = str(sess.get("session_id") or idx)[-6:]
            lbl = f"{base_lbl} #{idx} ({sid_tail})"
        seen_lbls.add(lbl)
        assigned_labels.append(lbl)

    single_job = baseline_job_id or candidate_job_id if len(sessions) == 1 else None
    for sess, lbl in zip(sessions, assigned_labels):
        for r in _filtered_runs(sess, job_id_filter=single_job):
            records.append(bench_run_to_plot_record(r, lbl))

    default_base: str | None = None
    if len(sessions) >= 2:
        default_base = assigned_labels[0]
        if baseline_session_id:
            for sess, lbl in zip(sessions, assigned_labels):
                if sess.get("session_id") == baseline_session_id:
                    default_base = lbl
                    break
    title = (
        f"Plot Metrics · {assigned_labels[0]}"
        if len(sessions) == 1
        else f"Plot Metrics ({len(sessions)} sessions)"
    )
    return records, default_base, title
