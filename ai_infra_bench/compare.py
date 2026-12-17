"""Pure Python offline comparison engine for inference versions (T05).

``compare(baseline, candidate, ...)`` operates solely on already-parsed result
records and returns a deterministic, JSON-serializable comparison structure
without performing file I/O, terminal printing, or network calls.
"""

from __future__ import annotations

import json
import math
import statistics
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ai_infra_bench.result import (
    UNKNOWN,
    compute_override_payload_digest,
    sanitize_json_value,
)
from ai_infra_bench.version import __version__

COMPARE_SCHEMA_VERSION = 1

# Performance workload fields that MUST match for strict comparability.
_PERF_COMPARABILITY_FIELDS = (
    "dataset",
    "input_len",
    "output_len",
    "random_range_ratio",
    "cache_ratio",
    "num_requests",
    "max_concurrency",
    "request_rate",
    "burstiness",
    "seed",
    "payload_digest",
    "override_payload_digest",
    "warmup",
    "flush_cache",
)

_DATASET_COMPARABILITY_FIELDS = (
    "dataset",
    "dataset_version",
    "num_shots",
    "num_questions",
    "prompt_template_digest",
    "sampling",
    "seed",
)

_LOGITS_COMPARABILITY_FIELDS = (
    "mode",
    "endpoint",
    "case_names",
    "cases_digest",
    "top_logprobs",
    "max_tokens",
    "seed",
    "sampling",
)

# Metric definitions: (metric_key, display_label, unit, higher_is_better, is_rate_pp)
PERF_METRIC_SPECS: tuple[tuple[str, str, str, bool, bool], ...] = (
    ("output_throughput_tps", "Output throughput", "tokens/s", True, False),
    ("input_throughput_tps", "Input throughput", "tokens/s", True, False),
    ("total_token_throughput_tps", "Total token throughput", "tokens/s", True, False),
    ("request_throughput_rps", "Request throughput", "req/s", True, False),
    ("request_goodput_rps", "Request goodput", "req/s", True, False),
    ("request_goodput_rate", "Goodput compliance", "pp", True, True),
    ("ttft_ms.p50", "TTFT P50", "ms", False, False),
    ("ttft_ms.p95", "TTFT P95", "ms", False, False),
    ("ttft_ms.p99", "TTFT P99", "ms", False, False),
    ("ttft_ms.mean", "TTFT Mean", "ms", False, False),
    ("tpot_ms.p50", "TPOT P50", "ms", False, False),
    ("tpot_ms.p95", "TPOT P95", "ms", False, False),
    ("tpot_ms.p99", "TPOT P99", "ms", False, False),
    ("tpot_ms.mean", "TPOT Mean", "ms", False, False),
    ("itl_ms.p50", "ITL P50", "ms", False, False),
    ("itl_ms.p95", "ITL P95", "ms", False, False),
    ("itl_ms.p99", "ITL P99", "ms", False, False),
    ("latency_ms.p50", "E2E Latency P50", "ms", False, False),
    ("latency_ms.p95", "E2E Latency P95", "ms", False, False),
    ("latency_ms.p99", "E2E Latency P99", "ms", False, False),
    ("latency_ms.mean", "E2E Latency Mean", "ms", False, False),
    ("failed_requests", "Failed requests", "reqs", False, False),
    ("failure_rate", "Failure rate", "pp", False, True),
    ("global_cache_ratio", "Global cache ratio", "pp", True, True),
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _round_opt(value: float | None, digits: int = 4) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(value, digits)


def normalize_warmup_policy(
    raw: Any,
    *,
    num_warmup_requests: Any = None,
    disable_warmup: Any = None,
    cache_ratio: float | None = None,
) -> Any:
    """Normalize warmup policy into canonical dict or UNKNOWN."""
    if raw is not None and raw != UNKNOWN:
        if isinstance(raw, Mapping):
            req = int(raw.get("requested") or 0)
            enabled = bool(raw.get("enabled")) if "enabled" in raw else req > 0
            return {
                "enabled": enabled,
                "mode": str(
                    raw.get("mode")
                    or ("shared_prefix" if (cache_ratio or 0.0) > 0 else "once")
                ),
                "requested": 0 if not enabled else req,
            }
        return raw
    if disable_warmup is True:
        return {
            "enabled": False,
            "mode": "shared_prefix" if (cache_ratio or 0.0) > 0 else "once",
            "requested": 0,
        }
    if num_warmup_requests is not None and not isinstance(num_warmup_requests, bool):
        try:
            req = max(0, int(num_warmup_requests))
        except (TypeError, ValueError):
            return UNKNOWN
        enabled = req > 0 and not bool(disable_warmup)
        return {
            "enabled": enabled,
            "mode": "shared_prefix" if (cache_ratio or 0.0) > 0 else "once",
            "requested": req if enabled else 0,
        }
    return UNKNOWN


def normalize_flush_cache_policy(
    raw: Any,
    *,
    disable_flush_cache: Any = None,
) -> Any:
    """Normalize flush-cache policy into canonical dict or UNKNOWN."""
    if raw is not None and raw != UNKNOWN:
        if isinstance(raw, Mapping) and "enabled" in raw:
            return {"enabled": bool(raw.get("enabled"))}
        return raw
    if disable_flush_cache is not None:
        return {"enabled": not bool(disable_flush_cache)}
    return UNKNOWN


def normalize_goodput_slo(raw: Any) -> Dict[str, float] | None | str:
    """Normalize Goodput SLO specification into ``{metric: ms}``, ``None``, or ``UNKNOWN``."""
    if raw is None:
        return None
    if raw == UNKNOWN:
        return UNKNOWN
    if isinstance(raw, Mapping):
        out: Dict[str, float] = {}
        for k, v in raw.items():
            fv = _finite(v)
            if fv is not None:
                out[str(k).strip().lower()] = fv
        return dict(sorted(out.items())) if out else None
    tokens: List[str] = []
    if isinstance(raw, str):
        tokens = [t.strip() for t in raw.split() if t.strip()]
    elif isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        tokens = [str(t).strip() for t in raw if str(t).strip()]
    if not tokens:
        return None
    out = {}
    for tok in tokens:
        if ":" not in tok:
            continue
        k, v_str = tok.split(":", 1)
        fv = _finite(v_str.strip())
        if fv is not None:
            out[k.strip().lower()] = fv
    return dict(sorted(out.items())) if out else None


def _normalize_warmup_policy(raw: Any) -> Any:
    return normalize_warmup_policy(raw)


def _normalize_flush_policy(raw: Any) -> Any:
    return normalize_flush_cache_policy(raw)


def normalize_performance_conditions(wl: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize performance comparability conditions shared by CLI and Studio."""
    raw_ds = wl.get("dataset", UNKNOWN)
    dataset = UNKNOWN if raw_ds in (None, "", UNKNOWN) else str(raw_ds)

    req_rate = _finite(wl.get("request_rate"))
    raw_mc = wl.get("max_concurrency")
    if isinstance(raw_mc, str):
        max_conc = None if raw_mc.lower() == "unlimited" else int(raw_mc)
    elif isinstance(raw_mc, (int, float)) and not isinstance(raw_mc, bool):
        max_conc = int(raw_mc)
    else:
        max_conc = None

    raw_cache = wl.get("cache_ratio", UNKNOWN)
    if dataset == "random":
        cache_ratio: Any = (
            round(float(raw_cache), 6)
            if raw_cache not in (None, UNKNOWN) and _finite(raw_cache) is not None
            else (None if raw_cache is None else UNKNOWN)
        )
    elif dataset == UNKNOWN:
        cache_ratio = UNKNOWN
    else:
        cache_ratio = (
            round(float(raw_cache), 6)
            if raw_cache not in (None, UNKNOWN) and _finite(raw_cache) is not None
            else None
        )

    raw_range = wl.get("random_range_ratio", UNKNOWN)
    if dataset == "random":
        range_ratio: Any = (
            round(float(raw_range), 6)
            if raw_range not in (None, UNKNOWN) and _finite(raw_range) is not None
            else (None if raw_range is None else UNKNOWN)
        )
    elif dataset == UNKNOWN:
        range_ratio = UNKNOWN
    else:
        range_ratio = (
            round(float(raw_range), 6)
            if raw_range not in (None, UNKNOWN) and _finite(raw_range) is not None
            else None
        )

    raw_in = wl.get("input_len", UNKNOWN)
    if dataset in {"random", "sharegpt"}:
        input_len: Any = (
            int(raw_in)
            if raw_in not in (None, UNKNOWN) and not isinstance(raw_in, bool)
            else (None if raw_in is None else UNKNOWN)
        )
    elif dataset == UNKNOWN:
        input_len = UNKNOWN
    else:
        input_len = (
            int(raw_in)
            if raw_in not in (None, UNKNOWN) and not isinstance(raw_in, bool)
            else None
        )

    raw_out = wl.get("output_len", UNKNOWN)
    if dataset == UNKNOWN:
        output_len: Any = UNKNOWN if raw_out in (None, UNKNOWN) else int(raw_out)
    else:
        output_len = (
            int(raw_out)
            if raw_out not in (None, UNKNOWN) and not isinstance(raw_out, bool)
            else (None if "output_len" in wl and raw_out is None else UNKNOWN)
        )

    raw_num_req = wl.get("num_requests", UNKNOWN)
    num_requests: Any = (
        int(raw_num_req)
        if raw_num_req not in (None, UNKNOWN) and not isinstance(raw_num_req, bool)
        else UNKNOWN
    )

    raw_burst = wl.get("burstiness", UNKNOWN)
    if req_rate is None:
        burstiness: Any = (
            UNKNOWN if raw_burst == UNKNOWN and dataset == UNKNOWN else None
        )
    else:
        burstiness = (
            round(float(raw_burst), 6)
            if raw_burst not in (None, UNKNOWN) and _finite(raw_burst) is not None
            else UNKNOWN
        )

    raw_seed = wl.get("seed", UNKNOWN)
    seed: Any = (
        int(raw_seed)
        if raw_seed not in (None, UNKNOWN) and not isinstance(raw_seed, bool)
        else (None if "seed" in wl and raw_seed is None else UNKNOWN)
    )

    if "payload_digest" in wl:
        payload_digest: Any = wl.get("payload_digest")
    elif dataset in {"random", "gsm8k", "gpqa", "sharegpt"}:
        payload_digest = None
    else:
        payload_digest = UNKNOWN

    if "override_payload_digest" in wl:
        override_digest: Any = wl.get("override_payload_digest")
    else:
        raw_sampling = (
            wl.get("sampling")
            if "sampling" in wl
            else (
                wl.get("override_params")
                if "override_params" in wl
                else wl.get("override_payload")
            )
        )
        if raw_sampling == UNKNOWN:
            override_digest = UNKNOWN
        elif raw_sampling not in (None, "", {}):
            _, override_digest = compute_override_payload_digest(raw_sampling)
        elif dataset == UNKNOWN:
            override_digest = UNKNOWN
        else:
            override_digest = None

    cache_f = float(cache_ratio) if isinstance(cache_ratio, (int, float)) else None
    warmup = normalize_warmup_policy(
        wl.get("warmup", UNKNOWN),
        num_warmup_requests=wl.get("num_warmup_requests"),
        disable_warmup=wl.get("disable_warmup"),
        cache_ratio=cache_f,
    )
    flush_cache = normalize_flush_cache_policy(
        wl.get("flush_cache", UNKNOWN),
        disable_flush_cache=wl.get("disable_flush_cache"),
    )

    return {
        "dataset": dataset,
        "input_len": input_len,
        "output_len": output_len,
        "random_range_ratio": range_ratio,
        "cache_ratio": cache_ratio,
        "num_requests": num_requests,
        "max_concurrency": max_conc,
        "request_rate": round(req_rate, 6) if req_rate is not None else None,
        "burstiness": burstiness,
        "seed": seed,
        "payload_digest": payload_digest,
        "override_payload_digest": override_digest,
        "warmup": warmup,
        "flush_cache": flush_cache,
    }


def normalize_dataset_conditions(wl: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize eval_dataset comparability conditions shared by CLI and Studio."""
    raw_ds = wl.get("dataset", UNKNOWN)
    dataset = UNKNOWN if raw_ds in (None, "", UNKNOWN) else str(raw_ds).strip().lower()
    raw_ver = wl.get("dataset_version", UNKNOWN)
    dataset_version = (
        UNKNOWN
        if raw_ver == UNKNOWN
        else (str(raw_ver) if raw_ver is not None else None)
    )
    raw_shots = wl.get("num_shots", UNKNOWN)
    num_shots: Any = (
        int(raw_shots)
        if raw_shots not in (None, UNKNOWN) and not isinstance(raw_shots, bool)
        else (None if "num_shots" in wl and raw_shots is None else UNKNOWN)
    )
    raw_q = wl.get("num_questions", UNKNOWN)
    num_questions: Any = (
        int(raw_q)
        if raw_q not in (None, UNKNOWN) and not isinstance(raw_q, bool)
        else (None if "num_questions" in wl and raw_q is None else UNKNOWN)
    )
    raw_tpl = wl.get("prompt_template_digest", UNKNOWN)
    prompt_tpl = (
        UNKNOWN
        if raw_tpl == UNKNOWN
        else (str(raw_tpl) if raw_tpl is not None else None)
    )

    raw_sampling = (
        wl.get("sampling")
        if "sampling" in wl
        else (
            wl.get("override_params")
            if "override_params" in wl
            else wl.get("override_payload", UNKNOWN)
        )
    )
    if raw_sampling == UNKNOWN:
        sampling: Any = UNKNOWN
    elif raw_sampling in (None, ""):
        sampling = {}
    else:
        sampling, _ = compute_override_payload_digest(raw_sampling)

    raw_seed = wl.get("seed", UNKNOWN)
    seed: Any = (
        int(raw_seed)
        if raw_seed not in (None, UNKNOWN) and not isinstance(raw_seed, bool)
        else (None if "seed" in wl and raw_seed is None else UNKNOWN)
    )
    return {
        "dataset": dataset,
        "dataset_version": dataset_version,
        "num_shots": num_shots,
        "num_questions": num_questions,
        "prompt_template_digest": prompt_tpl,
        "sampling": sampling,
        "seed": seed,
    }


def unknown_condition_fields(conds: Mapping[str, Any]) -> List[str]:
    """Return sorted field names whose condition value is UNKNOWN."""
    return [key for key, val in conds.items() if val == UNKNOWN]


def _extract_workload_conditions(record: Mapping[str, Any]) -> Dict[str, Any]:
    kind = str(record.get("kind") or "")
    wl = record.get("workload") if isinstance(record.get("workload"), Mapping) else {}
    if kind == "performance":
        return normalize_performance_conditions(wl)
    if kind == "eval_dataset":
        return normalize_dataset_conditions(wl)
    if kind == "eval_logits":
        return {
            "mode": wl.get("mode", UNKNOWN),
            "endpoint": wl.get("endpoint", UNKNOWN),
            "case_names": list(wl.get("case_names") or []),
            "cases_digest": wl.get("cases_digest", UNKNOWN),
            "top_logprobs": wl.get("top_logprobs", UNKNOWN),
            "max_tokens": wl.get("max_tokens", UNKNOWN),
            "seed": wl.get("seed", UNKNOWN),
            "sampling": wl.get("sampling", UNKNOWN),
        }
    return dict(wl)


def _unknown_condition_fields(record: Mapping[str, Any]) -> List[str]:
    return unknown_condition_fields(_extract_workload_conditions(record))


def _is_legacy_or_incomplete_meta(record: Mapping[str, Any]) -> bool:
    return bool(record.get("legacy")) or bool(_unknown_condition_fields(record))


def _workload_display_label(kind: str, model: str | None, wl: Mapping[str, Any]) -> str:
    parts: List[str] = []
    if wl.get("name"):
        parts.append(str(wl["name"]))
    elif kind == "performance":
        ds = wl.get("dataset")
        in_len = wl.get("input_len")
        out_len = wl.get("output_len")
        if ds and ds != UNKNOWN:
            if in_len not in (None, UNKNOWN) and out_len not in (None, UNKNOWN):
                parts.append(f"{ds}({in_len}/{out_len})")
            else:
                parts.append(str(ds))
        else:
            parts.append("bench")
    elif kind == "eval_dataset":
        parts.append(str(wl.get("dataset") or "dataset"))
    elif kind == "eval_logits":
        parts.append(str(wl.get("mode") or "logits"))
    else:
        parts.append(kind)

    if kind == "performance":
        mc = wl.get("max_concurrency")
        rr = _finite(wl.get("request_rate"))
        load_bits: List[str] = []
        if mc is not None:
            load_bits.append(f"c={mc}")
        if rr is not None:
            load_bits.append(f"qps={rr:g}")
        if not load_bits:
            load_bits.append("c=unlimited")
        parts.append(",".join(load_bits))
    elif kind == "eval_dataset":
        nq = wl.get("num_questions")
        ns = wl.get("num_shots")
        if nq not in (None, UNKNOWN):
            parts.append(f"n={nq}")
        if ns not in (None, UNKNOWN):
            parts.append(f"shots={ns}")

    if model:
        parts.append(f"model={model}")
    return " ".join(parts)


def _perf_strict_key(record: Mapping[str, Any]) -> str:
    conds = _extract_workload_conditions(record)
    return _canonical_json(
        {
            "kind": "performance",
            "model": record.get("model"),
            "conditions": conds,
        }
    )


def _perf_legacy_key(record: Mapping[str, Any]) -> str:
    wl = record.get("workload") if isinstance(record.get("workload"), Mapping) else {}
    return _canonical_json(
        {
            "kind": "performance",
            "model": record.get("model"),
            "mode": wl.get("mode"),
            "name": wl.get("name"),
            "max_concurrency": wl.get("max_concurrency"),
            "request_rate": _finite(wl.get("request_rate")),
        }
    )


def _dataset_strict_key(record: Mapping[str, Any]) -> str:
    conds = _extract_workload_conditions(record)
    return _canonical_json(
        {
            "kind": "eval_dataset",
            "model": record.get("model"),
            "conditions": conds,
        }
    )


def _dataset_legacy_key(record: Mapping[str, Any]) -> str:
    wl = record.get("workload") if isinstance(record.get("workload"), Mapping) else {}
    return _canonical_json(
        {
            "kind": "eval_dataset",
            "model": record.get("model"),
            "dataset": wl.get("dataset"),
        }
    )


def _logits_strict_key(record: Mapping[str, Any]) -> str:
    conds = _extract_workload_conditions(record)
    wl = record.get("workload") if isinstance(record.get("workload"), Mapping) else {}
    raw_round = record.get("round")
    round_num = int(raw_round) if isinstance(raw_round, int) and raw_round >= 1 else 1
    key_obj: Dict[str, Any] = {
        "kind": "eval_logits",
        "model": record.get("model"),
        "round": round_num,
        "conditions": conds,
    }
    for id_key in ("case_id", "step_id", "step_name"):
        if wl.get(id_key) not in (None, ""):
            key_obj[id_key] = str(wl[id_key])
    return _canonical_json(key_obj)


def _extract_perf_metric_value(record: Mapping[str, Any], key: str) -> float | None:
    summary = (
        record.get("summary") if isinstance(record.get("summary"), Mapping) else {}
    )
    metrics = (
        record.get("metrics") if isinstance(record.get("metrics"), Mapping) else {}
    )
    if "." in key:
        group, stat = key.split(".", 1)
        block = metrics.get(group)
        if isinstance(block, Mapping):
            return _finite(block.get(stat))
        return None
    if key == "failed_requests":
        return _finite(summary.get("failed_requests"))
    return _finite(summary.get(key))


def summarize_round_values(
    round_pairs: Sequence[Tuple[int, float | None]],
) -> Tuple[Dict[str, Any], float | None]:
    """Aggregate per-round values via order-independent median.

    Returns ``(display_summary, raw_median)`` so rule evaluation uses the full
    precision retained in the input records before display rounding.
    """
    ordered = sorted(
        round_pairs,
        key=lambda pair: (pair[0], float("inf") if pair[1] is None else pair[1]),
    )
    finite_vals = [v for _, v in ordered if v is not None]
    if not finite_vals:
        return (
            {
                "median": None,
                "min": None,
                "max": None,
                "rounds": len(ordered),
                "valid_rounds": 0,
                "values": [None for _ in ordered],
            },
            None,
        )
    raw_med = float(statistics.median(finite_vals))
    return (
        {
            "median": _round_opt(raw_med, 6),
            "min": _round_opt(min(finite_vals), 6),
            "max": _round_opt(max(finite_vals), 6),
            "rounds": len(ordered),
            "valid_rounds": len(finite_vals),
            "values": [_round_opt(v, 6) for _, v in ordered],
        },
        raw_med,
    )


def analyze_round_coverage(
    base_rounds: Sequence[int],
    cand_rounds: Sequence[int],
    *,
    expected_base_rounds: int | None = None,
    expected_cand_rounds: int | None = None,
    single_execution: bool = False,
    allow_different_repeat: bool = False,
) -> Dict[str, Any]:
    """Detect duplicate rounds and missing rounds deterministically on both sides.

    When ``allow_different_repeat=True``, baseline and candidate validate their own
    contiguous ``1..N`` sequences independently and record ``repeat_differs``.
    """

    def _find_dups(seq: Sequence[int]) -> List[int]:
        counts: Dict[int, int] = {}
        for r in seq:
            counts[int(r)] = counts.get(int(r), 0) + 1
        return sorted(r for r, cnt in counts.items() if cnt > 1)

    b_dups = _find_dups(base_rounds)
    c_dups = _find_dups(cand_rounds)
    b_set = {int(r) for r in base_rounds if int(r) >= 1}
    c_set = {int(r) for r in cand_rounds if int(r) >= 1}

    reasons: List[str] = []
    if b_dups and not single_execution:
        reasons.append(f"baseline contains duplicate round(s): {b_dups}")
    if c_dups:
        side_label = "run" if single_execution else "candidate"
        reasons.append(f"{side_label} contains duplicate round(s): {c_dups}")

    b_missing: List[int] = []
    c_missing: List[int] = []
    b_target = max(max(b_set, default=0), int(expected_base_rounds or 0))
    c_target = max(max(c_set, default=0), int(expected_cand_rounds or 0))
    repeat_differs = False

    if single_execution:
        if c_target > 0:
            expected_set = set(range(1, c_target + 1))
            c_missing = sorted(expected_set - c_set)
            if c_missing:
                reasons.append(f"missing round(s): {c_missing}")
    elif allow_different_repeat and (b_set or c_set):
        repeat_differs = b_target != c_target
        if b_target > 0:
            b_missing = sorted(set(range(1, b_target + 1)) - b_set)
            if b_missing:
                reasons.append(f"baseline missing round(s): {b_missing}")
        if c_target > 0:
            c_missing = sorted(set(range(1, c_target + 1)) - c_set)
            if c_missing:
                reasons.append(f"candidate missing round(s): {c_missing}")
    elif b_set or c_set:
        union_set = b_set | c_set
        target_max = max(
            max(union_set, default=0),
            int(expected_base_rounds or 0),
            int(expected_cand_rounds or 0),
        )
        repeat_differs = bool(b_target and c_target and b_target != c_target)
        expected_set = set(range(1, target_max + 1)) if target_max > 0 else set()
        b_missing = sorted(expected_set - b_set)
        c_missing = sorted(expected_set - c_set)
        if b_missing:
            reasons.append(f"baseline missing round(s): {b_missing}")
        if c_missing:
            reasons.append(f"candidate missing round(s): {c_missing}")

    return {
        "duplicate_rounds": {"baseline": b_dups, "candidate": c_dups},
        "missing_rounds": {"baseline": b_missing, "candidate": c_missing},
        "rounds": sorted(c_set if single_execution else (b_set | c_set)),
        "baseline_rounds_present": sorted(b_set),
        "candidate_rounds_present": sorted(c_set),
        "baseline_expected_rounds": expected_base_rounds,
        "candidate_expected_rounds": expected_cand_rounds,
        "allow_different_repeat": bool(allow_different_repeat),
        "repeat_differs": repeat_differs,
        "reasons": reasons,
    }


def _summarize_round_values(
    round_pairs: Sequence[Tuple[int, float | None]],
) -> Dict[str, Any]:
    summary, _ = summarize_round_values(round_pairs)
    return summary


def format_rule_threshold(value: float) -> str:
    """Format a rule threshold as a clean, IEEE-754 round-trip-safe decimal string (F06)."""
    val = float(value)
    if not math.isfinite(val):
        return str(val)
    if val == 0.0:
        return "0"
    if val.is_integer() and abs(val) < 1e15:
        return str(int(val))
    return repr(val)


def _preserves_limit_order(
    value: float, rounded: float, limit: float, *, tol: float = 1e-12
) -> bool:
    if abs(value - limit) <= tol:
        return abs(rounded - limit) <= tol
    if value > limit:
        return rounded > limit
    return rounded < limit


def format_rule_actual(value: float, limit: float, *, default_digits: int = 4) -> float:
    """Round a rule actual value for display without hiding or inverting a boundary comparison (F06)."""
    if (
        abs(value - limit) <= 1e-12
        and abs(round(value, default_digits) - limit) <= 1e-12
    ):
        return float(round(limit, 14))
    for digits in (default_digits, 6, 8, 10, 12, 14):
        cand = round(value, digits)
        if _preserves_limit_order(value, cand, limit):
            return cand
    return float(value)


def format_rule_actual_str(value: float, limit: float, *, signed: bool = False) -> str:
    """Format an actual rule metric value with enough precision to explain near-boundary verdicts (F06)."""
    disp = format_rule_actual(value, limit)
    if abs(value - limit) <= 1e-12:
        if abs(round(disp, 2) - disp) <= 1e-12:
            return f"{disp:+.2f}" if signed else f"{disp:.2f}"
        if disp < 0:
            return f"-{format_rule_threshold(abs(disp))}"
        prefix = "+" if (signed and disp > 0) else ""
        return f"{prefix}{format_rule_threshold(disp)}"

    two_dp = round(value, 2)
    needs_extra = (
        not _preserves_limit_order(value, two_dp, limit)
        or f"{abs(value):.2f}" == f"{abs(limit):.2f}"
    )
    if needs_extra:
        if disp < 0:
            return f"-{format_rule_threshold(abs(disp))}"
        prefix = "+" if (signed and disp > 0) else ""
        return f"{prefix}{format_rule_threshold(disp)}"
    return f"{value:+.2f}" if signed else f"{value:.2f}"


def evaluate_metric_rule(
    base_val: float | None,
    cand_val: float | None,
    *,
    limit: float,
    mode: str,
) -> Tuple[bool | None, float | None]:
    """Evaluate a regression threshold rule using full input precision.

    Modes:
    - ``pct_drop``: ``(base - cand) / abs(base) * 100 <= limit``
    - ``pct_increase``: ``(cand - base) / abs(base) * 100 <= limit``
    - ``pp_increase``: ``(cand - base) * 100 <= limit``
    - ``pp_drop``: ``(base - cand) * 100 <= limit``

    Equality passes (within 1e-12 IEEE-754 tolerance). Returns ``(passed, raw_actual)``
    where ``passed`` is ``None`` if required metrics are missing or baseline is 0 for pct rules.
    """
    b = _finite(base_val)
    c = _finite(cand_val)
    if b is None or c is None:
        return None, None
    lim = float(limit)
    if mode == "pct_drop":
        if abs(b) <= 1e-12:
            return None, None
        actual = ((b - c) / abs(b)) * 100.0
        return actual <= lim + 1e-12, actual
    if mode == "pct_increase":
        if abs(b) <= 1e-12:
            return None, None
        actual = ((c - b) / abs(b)) * 100.0
        return actual <= lim + 1e-12, actual
    if mode == "pp_increase":
        actual = (c - b) * 100.0
        return actual <= lim + 1e-12, actual
    if mode == "pp_drop":
        actual = (b - c) * 100.0
        return actual <= lim + 1e-12, actual
    raise ValueError(f"unsupported rule mode: {mode!r}")


def resolve_verdict(
    *,
    incomplete_reasons: Sequence[str],
    any_rule_failed: bool,
    any_rule_passed: bool,
) -> Tuple[str, Optional[bool], int]:
    """Unified verdict and exit-code precedence (2 > 1 > 0) shared by CLI and Studio."""
    if incomplete_reasons:
        return "incomplete", None, 2
    if any_rule_failed:
        return "fail", False, 1
    if any_rule_passed:
        return "pass", True, 0
    return "observed", None, 0


def compute_metric_delta(
    base_val: float | None,
    cand_val: float | None,
    *,
    higher_is_better: bool,
    is_rate_pp: bool = False,
) -> Dict[str, Any]:
    """Compute relative change (%) or percentage-point delta and direction.

    - Relative change: ``(candidate - baseline) / baseline * 100%``.
    - When ``baseline == 0``: ``pct_change`` is ``None`` and only ``abs_diff`` is
      reported so zero baselines never emit infinite/fake percentages.
    - Rate metrics (accuracy, failure rate, etc.) report ``diff_pp`` in
      percentage points (``(candidate - baseline) * 100``).
    """
    if base_val is None or cand_val is None:
        return {
            "abs_diff": None,
            "pct_change": None,
            "diff_pp": None,
            "direction": "missing",
        }
    abs_diff = cand_val - base_val
    if abs(abs_diff) <= 1e-12:
        direction = "unchanged"
    else:
        improved = abs_diff > 0 if higher_is_better else abs_diff < 0
        direction = "improved" if improved else "regressed"

    if is_rate_pp:
        return {
            "abs_diff": _round_opt(abs_diff, 6),
            "pct_change": None,
            "diff_pp": _round_opt(abs_diff * 100.0, 4),
            "direction": direction,
        }

    pct_change: float | None = None
    if abs(base_val) > 1e-12:
        pct_change = _round_opt((abs_diff / base_val) * 100.0, 4)
    return {
        "abs_diff": _round_opt(abs_diff, 6),
        "pct_change": pct_change,
        "diff_pp": None,
        "direction": direction,
    }


def _aggregate_status(records: Sequence[Mapping[str, Any]]) -> str:
    if not records:
        return "error"
    statuses = [str(r.get("status") or "error") for r in records]
    if all(s == "ok" for s in statuses):
        return "ok"
    if all(s == "error" for s in statuses):
        return "error"
    return "partial"


def _collect_revision_summary(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    for rec in records:
        rev = rec.get("revision")
        if not isinstance(rev, Mapping):
            continue
        for key in ("service_version", "engine", "hardware", "quantization"):
            val = rev.get(key)
            if val is not None and key not in merged:
                merged[key] = val
        parallel = rev.get("parallel")
        if isinstance(parallel, Mapping):
            for pk, pv in sorted(parallel.items()):
                if pv is not None:
                    merged.setdefault(f"parallel.{pk}", pv)
        server_args = rev.get("server_args")
        if isinstance(server_args, Mapping):
            for sk, sv in sorted(server_args.items()):
                if sv is not None:
                    merged.setdefault(f"server_args.{sk}", sv)
    return merged


def _compute_experiment_diffs(
    baseline: Sequence[Mapping[str, Any]], candidate: Sequence[Mapping[str, Any]]
) -> List[Dict[str, Any]]:
    base_rev = _collect_revision_summary(baseline)
    cand_rev = _collect_revision_summary(candidate)
    diffs: List[Dict[str, Any]] = []
    for key in sorted(set(base_rev) | set(cand_rev)):
        bv = base_rev.get(key)
        cv = cand_rev.get(key)
        if bv != cv:
            diffs.append({"field": key, "baseline": bv, "candidate": cv})
    return diffs


def _diagnose_near_miss_perf(
    unmatched_base: Sequence[Mapping[str, Any]],
    unmatched_cand: Sequence[Mapping[str, Any]],
) -> List[str]:
    reasons: List[str] = []
    seen: set[str] = set()
    for b in unmatched_base:
        b_wl = b.get("workload") if isinstance(b.get("workload"), Mapping) else {}
        b_conds = _extract_workload_conditions(b)
        for c in unmatched_cand:
            c_wl = c.get("workload") if isinstance(c.get("workload"), Mapping) else {}
            c_conds = _extract_workload_conditions(c)
            same_conc = b_wl.get("max_concurrency") is not None and b_wl.get(
                "max_concurrency"
            ) == c_wl.get("max_concurrency")
            same_qps = _finite(b_wl.get("request_rate")) is not None and _finite(
                b_wl.get("request_rate")
            ) == _finite(c_wl.get("request_rate"))
            if not (same_conc or same_qps):
                continue
            diffs: List[str] = []
            if b.get("model") != c.get("model"):
                diffs.append(f"model ({b.get('model')} vs {c.get('model')})")
            for field in _PERF_COMPARABILITY_FIELDS:
                if b_conds.get(field) != c_conds.get(field):
                    diffs.append(
                        f"{field} ({b_conds.get(field)} vs {c_conds.get(field)})"
                    )
            if diffs:
                axis = (
                    f"concurrency={b_wl.get('max_concurrency')}"
                    if same_conc
                    else f"qps={b_wl.get('request_rate')}"
                )
                msg = (
                    f"Performance workloads at {axis} cannot be mixed because "
                    + ", ".join(diffs)
                )
                if msg not in seen:
                    seen.add(msg)
                    reasons.append(msg)
    return reasons


def _diagnose_near_miss_dataset(
    unmatched_base: Sequence[Mapping[str, Any]],
    unmatched_cand: Sequence[Mapping[str, Any]],
) -> List[str]:
    reasons: List[str] = []
    seen: set[str] = set()
    for b in unmatched_base:
        b_conds = _extract_workload_conditions(b)
        for c in unmatched_cand:
            c_conds = _extract_workload_conditions(c)
            diffs: List[str] = []
            if b.get("model") != c.get("model"):
                diffs.append(f"model ({b.get('model')} vs {c.get('model')})")
            for field in _DATASET_COMPARABILITY_FIELDS:
                if b_conds.get(field) != c_conds.get(field):
                    diffs.append(
                        f"{field} ({b_conds.get(field)} vs {c_conds.get(field)})"
                    )
            if diffs:
                msg = (
                    "Dataset evaluation conditions differ and cannot be mixed: "
                    + ", ".join(diffs)
                )
                if msg not in seen:
                    seen.add(msg)
                    reasons.append(msg)
    return reasons


# ---------------------------------------------------------------------------
# Kind-Specific Pairing & Comparison
# ---------------------------------------------------------------------------


def _compare_performance_group(
    base_records: Sequence[Mapping[str, Any]],
    cand_records: Sequence[Mapping[str, Any]],
    *,
    comparable: bool,
    comparability_reasons: List[str],
    allow_different_repeat: bool = False,
) -> Dict[str, Any]:
    ref_rec = cand_records[0] if cand_records else base_records[0]
    model = ref_rec.get("model")
    wl = dict(ref_rec.get("workload") or {})
    wl_label = _workload_display_label("performance", model, wl)

    def _side_round_info(
        recs: Sequence[Mapping[str, Any]]
    ) -> Tuple[List[int], int | None]:
        raw_r = [
            (
                int(r["round"])
                if isinstance(r.get("round"), int) and r["round"] >= 1
                else idx
            )
            for idx, r in enumerate(recs, start=1)
        ]
        exp_vals: List[int] = []
        for r in recs:
            rwl = r.get("workload") if isinstance(r.get("workload"), Mapping) else {}
            rep = (
                rwl.get("repeat") if rwl.get("repeat") is not None else r.get("repeat")
            )
            if isinstance(rep, int) and not isinstance(rep, bool) and rep >= 1:
                exp_vals.append(rep)
        return raw_r, (max(exp_vals) if exp_vals else None)

    b_raw_rounds, b_exp_rounds = _side_round_info(base_records)
    c_raw_rounds, c_exp_rounds = _side_round_info(cand_records)
    round_cov = analyze_round_coverage(
        b_raw_rounds,
        c_raw_rounds,
        expected_base_rounds=b_exp_rounds,
        expected_cand_rounds=c_exp_rounds,
        allow_different_repeat=allow_different_repeat,
    )

    # Check Goodput SLO alignment explicitly; never substitute request_throughput_rps.
    base_slos = {
        _canonical_json((r.get("workload") or {}).get("goodput_slo_ms"))
        for r in base_records
    }
    cand_slos = {
        _canonical_json((r.get("workload") or {}).get("goodput_slo_ms"))
        for r in cand_records
    }
    base_slo = (base_records[0].get("workload") or {}).get("goodput_slo_ms")
    cand_slo = (cand_records[0].get("workload") or {}).get("goodput_slo_ms")
    if base_slo is None and cand_slo is None:
        goodput_status = "unconfigured"
        goodput_comparable = False
        goodput_reason = "Goodput SLO not configured"
    elif (
        len(base_slos) == 1
        and len(cand_slos) == 1
        and base_slos == cand_slos
        and base_slo != UNKNOWN
    ):
        goodput_status = "configured"
        goodput_comparable = True
        goodput_reason = None
    else:
        goodput_status = "incomparable"
        goodput_comparable = False
        goodput_reason = f"Goodput SLO mismatch or unknown (baseline={base_slo}, candidate={cand_slo})"

    metrics_out: Dict[str, Any] = {}
    raw_metrics: Dict[str, Tuple[float | None, float | None]] = {}
    for key, display, unit, higher_is_better, is_rate_pp in PERF_METRIC_SPECS:
        if (
            key in {"request_goodput_rps", "request_goodput_rate"}
            and not goodput_comparable
        ):
            metrics_out[key] = {
                "label": display,
                "unit": unit,
                "higher_is_better": higher_is_better,
                "baseline": None,
                "candidate": None,
                "baseline_rounds": None,
                "candidate_rounds": None,
                "abs_diff": None,
                "pct_change": None,
                "diff_pp": None,
                "direction": (
                    "unconfigured"
                    if goodput_status == "unconfigured"
                    else "incomparable"
                ),
                "note": goodput_reason,
            }
            raw_metrics[key] = (None, None)
            continue

        b_pairs = [
            (int(r.get("round") or idx), _extract_perf_metric_value(r, key))
            for idx, r in enumerate(base_records, start=1)
        ]
        c_pairs = [
            (int(r.get("round") or idx), _extract_perf_metric_value(r, key))
            for idx, r in enumerate(cand_records, start=1)
        ]
        b_agg, b_raw = summarize_round_values(b_pairs)
        c_agg, c_raw = summarize_round_values(c_pairs)
        raw_metrics[key] = (b_raw, c_raw)
        delta = compute_metric_delta(
            b_raw,
            c_raw,
            higher_is_better=higher_is_better,
            is_rate_pp=is_rate_pp,
        )
        metrics_out[key] = {
            "label": display,
            "unit": unit,
            "higher_is_better": higher_is_better,
            "baseline": b_agg["median"],
            "candidate": c_agg["median"],
            "baseline_rounds": b_agg,
            "candidate_rounds": c_agg,
            **delta,
        }

    base_status = _aggregate_status(base_records)
    cand_status = _aggregate_status(cand_records)
    combined_status = (
        "ok"
        if base_status == "ok" and cand_status == "ok"
        else ("error" if "error" in {base_status, cand_status} else "partial")
    )

    return {
        "kind": "performance",
        "workload_label": wl_label,
        "model": model,
        "workload": wl,
        "comparable": comparable,
        "comparability_reasons": list(comparability_reasons),
        "goodput_status": goodput_status,
        "goodput_reason": goodput_reason,
        "baseline_rounds": len(base_records),
        "candidate_rounds": len(cand_records),
        "duplicate_rounds": round_cov["duplicate_rounds"],
        "missing_rounds": round_cov["missing_rounds"],
        "round_reasons": list(round_cov["reasons"]),
        "round_coverage": round_cov,
        "baseline_status": base_status,
        "candidate_status": cand_status,
        "status": combined_status,
        "metrics": metrics_out,
        "_raw_metrics": raw_metrics,
    }


def _dedup_dataset_round_records(
    records: Sequence[Mapping[str, Any]],
) -> Tuple[List[Mapping[str, Any]], List[int]]:
    """Order and deduplicate per-round dataset records deterministically."""
    ordered = sorted(
        records,
        key=lambda r: (
            int(r.get("round") or 1),
            str(r.get("timestamp") or ""),
            _canonical_json(r.get("summary") or {}),
        ),
    )
    raw_rounds = [int(r.get("round") or idx) for idx, r in enumerate(ordered, start=1)]
    seen: set[int] = set()
    deduped: List[Mapping[str, Any]] = []
    for r, rnum in zip(ordered, raw_rounds):
        if rnum in seen:
            continue
        seen.add(rnum)
        deduped.append(r)
    return deduped, raw_rounds


def _compare_eval_dataset_group(
    base_records: Sequence[Mapping[str, Any]],
    cand_records: Sequence[Mapping[str, Any]],
    *,
    comparable: bool,
    comparability_reasons: List[str],
    allow_different_repeat: bool = False,
) -> Dict[str, Any]:
    dedup_base, raw_base_rounds = _dedup_dataset_round_records(base_records)
    dedup_cand, raw_cand_rounds = _dedup_dataset_round_records(cand_records)
    round_cov = analyze_round_coverage(
        raw_base_rounds,
        raw_cand_rounds,
        allow_different_repeat=allow_different_repeat,
    )

    ref_rec = dedup_cand[0] if dedup_cand else dedup_base[0]
    model = ref_rec.get("model")
    wl = dict(ref_rec.get("workload") or {})
    wl_label = _workload_display_label("eval_dataset", model, wl)

    def _round_series(
        records: Sequence[Mapping[str, Any]], summary_key: str
    ) -> Tuple[Dict[str, Any], float | None]:
        pairs = [
            (
                int(r.get("round") or idx),
                _finite((r.get("summary") or {}).get(summary_key)),
            )
            for idx, r in enumerate(records, start=1)
        ]
        return summarize_round_values(pairs)

    metrics_out: Dict[str, Any] = {}
    raw_metrics: Dict[str, Tuple[float | None, float | None]] = {}
    for key, display, higher_is_better, is_rate_pp, unit in (
        ("accuracy", "Accuracy", True, True, "pp"),
        ("wrong_rate", "Wrong rate", False, True, "pp"),
        ("failed_rate", "Failure rate", False, True, "pp"),
        ("truncated_rate", "Truncated rate", False, True, "pp"),
        ("failed_requests", "Failed requests", False, False, "reqs"),
        ("output_throughput_tps", "Output throughput", True, False, "tokens/s"),
    ):
        b_agg, b_raw = _round_series(dedup_base, key)
        c_agg, c_raw = _round_series(dedup_cand, key)
        raw_metrics[key] = (b_raw, c_raw)
        delta = compute_metric_delta(
            b_raw,
            c_raw,
            higher_is_better=higher_is_better,
            is_rate_pp=is_rate_pp,
        )
        metrics_out[key] = {
            "label": display,
            "unit": unit,
            "higher_is_better": higher_is_better,
            "baseline": b_agg["median"],
            "candidate": c_agg["median"],
            "baseline_rounds": b_agg,
            "candidate_rounds": c_agg,
            **delta,
        }

    # Per-sample pairing across deduplicated rounds by (round, sample_id)
    base_samples: Dict[Tuple[int, str], Mapping[str, Any]] = {}
    cand_samples: Dict[Tuple[int, str], Mapping[str, Any]] = {}
    for r_idx, rec in enumerate(dedup_base, start=1):
        r_num = int(rec.get("round") or r_idx)
        for s in rec.get("samples") or []:
            if isinstance(s, Mapping) and s.get("sample_id") is not None:
                skey = (int(s.get("round") or r_num), str(s["sample_id"]))
                base_samples.setdefault(skey, s)
    for r_idx, rec in enumerate(dedup_cand, start=1):
        r_num = int(rec.get("round") or r_idx)
        for s in rec.get("samples") or []:
            if isinstance(s, Mapping) and s.get("sample_id") is not None:
                skey = (int(s.get("round") or r_num), str(s["sample_id"]))
                cand_samples.setdefault(skey, s)

    correct_to_wrong: List[Dict[str, Any]] = []
    wrong_to_correct: List[Dict[str, Any]] = []
    failed_samples: List[Dict[str, Any]] = []
    missing_samples: List[Dict[str, Any]] = []
    both_correct = 0
    both_wrong = 0

    for key in sorted(set(base_samples) | set(cand_samples)):
        r_num, sid = key
        bs = base_samples.get(key)
        cs = cand_samples.get(key)
        if bs is None or cs is None:
            missing_samples.append(
                {
                    "round": r_num,
                    "sample_id": sid,
                    "missing_on": "baseline" if bs is None else "candidate",
                }
            )
            continue
        b_status = str(
            bs.get("status")
            or (
                "failed"
                if bs.get("is_failed")
                else ("correct" if bs.get("is_right") else "wrong")
            )
        )
        c_status = str(
            cs.get("status")
            or (
                "failed"
                if cs.get("is_failed")
                else ("correct" if cs.get("is_right") else "wrong")
            )
        )
        if b_status == "failed" or c_status == "failed":
            failed_samples.append(
                {
                    "round": r_num,
                    "sample_id": sid,
                    "baseline_status": b_status,
                    "candidate_status": c_status,
                }
            )
        elif b_status == "correct" and c_status == "wrong":
            correct_to_wrong.append({"round": r_num, "sample_id": sid})
        elif b_status == "wrong" and c_status == "correct":
            wrong_to_correct.append({"round": r_num, "sample_id": sid})
        elif b_status == "correct" and c_status == "correct":
            both_correct += 1
        else:
            both_wrong += 1

    base_status = _aggregate_status(dedup_base)
    cand_status = _aggregate_status(dedup_cand)
    combined_status = (
        "ok"
        if base_status == "ok" and cand_status == "ok"
        else ("error" if "error" in {base_status, cand_status} else "partial")
    )

    has_any_samples = bool(base_samples or cand_samples)
    coverage_scope = "per_case" if has_any_samples else "summary_only"

    return {
        "kind": "eval_dataset",
        "workload_label": wl_label,
        "model": model,
        "workload": wl,
        "comparable": comparable,
        "comparability_reasons": list(comparability_reasons),
        "coverage_scope": coverage_scope,
        "baseline_rounds": len(dedup_base),
        "candidate_rounds": len(dedup_cand),
        "duplicate_rounds": round_cov["duplicate_rounds"],
        "missing_rounds": round_cov["missing_rounds"],
        "round_reasons": round_cov["reasons"],
        "baseline_status": base_status,
        "candidate_status": cand_status,
        "status": combined_status,
        "metrics": metrics_out,
        "_raw_metrics": raw_metrics,
        "sample_diff": {
            "total_paired": (
                both_correct
                + both_wrong
                + len(correct_to_wrong)
                + len(wrong_to_correct)
                + len(failed_samples)
                if has_any_samples
                else 0
            ),
            "both_correct": both_correct,
            "both_wrong": both_wrong,
            "correct_to_wrong_count": len(correct_to_wrong),
            "wrong_to_correct_count": len(wrong_to_correct),
            "failed_count": len(failed_samples),
            "missing_count": len(missing_samples),
            "correct_to_wrong": correct_to_wrong,
            "wrong_to_correct": wrong_to_correct,
            "failed_samples": failed_samples,
            "missing_samples": missing_samples,
        },
    }


def _reconstruct_logprob_result(label: str, case: Mapping[str, Any]) -> Any:
    from ai_infra_bench.correctness.logits import (
        LogProbResult,
        TokenLogProb,
        TopLogProb,
    )

    tokens = []
    for t in case.get("tokens") or []:
        t_bytes = tuple(t["bytes"]) if isinstance(t.get("bytes"), list) else None
        top_cands = tuple(
            TopLogProb(
                str(c["token"]),
                float(c["logprob"]),
                tuple(c["bytes"]) if isinstance(c.get("bytes"), list) else None,
            )
            for c in (t.get("top_logprobs") or [])
            if c.get("logprob") is not None
        )
        if t.get("logprob") is None:
            continue
        tokens.append(
            TokenLogProb(str(t["token"]), float(t["logprob"]), top_cands, t_bytes)
        )
    return LogProbResult(
        base_url=label,
        tokens=tuple(tokens),
        mode=str(case.get("mode") or "generate"),
        endpoint=str(case.get("endpoint") or "/v1/chat/completions"),
        finish_reason=case.get("finish_reason"),
        case_name=str(case.get("case_name") or "default"),
    )


def _compare_captured_logits_pair(
    base_rec: Mapping[str, Any],
    cand_rec: Mapping[str, Any],
    *,
    tolerances_override: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    from ai_infra_bench.correctness.logits import compare_results, serialize_comparison

    wl_b = base_rec.get("workload") or {}
    wl_c = cand_rec.get("workload") or {}
    base_tols = dict(wl_b.get("tolerances") or {})
    cand_tols = dict(wl_c.get("tolerances") or {})
    merged_tols = {**base_tols, **{k: v for k, v in cand_tols.items() if v is not None}}
    if tolerances_override:
        for k, v in tolerances_override.items():
            if v is not None:
                merged_tols[k] = v

    rtol = float(
        merged_tols.get("rtol") if merged_tols.get("rtol") is not None else 0.0
    )
    atol = float(
        merged_tols.get("atol") if merged_tols.get("atol") is not None else 1e-2
    )
    prob_atol = _finite(merged_tols.get("prob_atol"))
    kl_tol = _finite(merged_tols.get("kl_tol"))
    strict_rank = bool(merged_tols.get("strict_rank", False))

    b_cases = {
        str(c.get("case_name") or f"case_{i}"): c
        for i, c in enumerate(base_rec.get("cases") or [])
        if isinstance(c, Mapping)
    }
    c_cases = {
        str(c.get("case_name") or f"case_{i}"): c
        for i, c in enumerate(cand_rec.get("cases") or [])
        if isinstance(c, Mapping)
    }

    case_results: List[Dict[str, Any]] = []
    missing_cases: List[Dict[str, Any]] = []
    for name in sorted(set(b_cases) | set(c_cases)):
        bc = b_cases.get(name)
        cc = c_cases.get(name)
        if bc is None or cc is None:
            missing_cases.append(
                {
                    "case_name": name,
                    "missing_on": "baseline" if bc is None else "candidate",
                }
            )
            continue
        ref_res = _reconstruct_logprob_result(
            str(base_rec.get("label") or "baseline"), bc
        )
        tgt_res = _reconstruct_logprob_result(
            str(cand_rec.get("label") or "candidate"), cc
        )
        compare_top = bool(
            bc.get("compare_top_logprobs", True)
            and cc.get("compare_top_logprobs", True)
            and any(t.top_logprobs for t in ref_res.tokens)
            and any(t.top_logprobs for t in tgt_res.tokens)
        )
        cmp_res = compare_results(
            ref_res,
            tgt_res,
            rtol=rtol,
            atol=atol,
            compare_top_logprobs=compare_top,
            prob_atol=prob_atol,
            kl_tol=kl_tol,
            strict_rank=strict_rank,
        )
        ser = serialize_comparison(cmp_res, rtol=rtol, atol=atol)
        ser.pop("positions", None)
        case_results.append({"case_name": name, **ser})

    total_pos = sum(int(c.get("total_positions") or 0) for c in case_results)
    matched_pos = sum(int(c.get("matched_positions") or 0) for c in case_results)
    first_divs = [
        int(c["first_divergence_pos"])
        for c in case_results
        if c.get("first_divergence_pos") is not None
    ]
    max_abs_vals = [
        float(c["max_abs_diff"])
        for c in case_results
        if c.get("max_abs_diff") is not None
    ]
    max_prob_vals = [
        float(c["max_prob_diff"])
        for c in case_results
        if c.get("max_prob_diff") is not None
    ]
    max_kl_vals = [
        float(c["max_kl_div"]) for c in case_results if c.get("max_kl_div") is not None
    ]
    all_passed = (
        bool(case_results)
        and not missing_cases
        and all(bool(c.get("passed")) for c in case_results)
    )
    status = "ok"
    if base_rec.get("status") != "ok" or cand_rec.get("status") != "ok":
        status = "partial"
    if missing_cases or not case_results:
        status = "partial"

    wl_label = _workload_display_label("eval_logits", cand_rec.get("model"), wl_c)
    return {
        "kind": "eval_logits",
        "workload_label": wl_label,
        "model": cand_rec.get("model"),
        "workload": dict(wl_c),
        "comparable": True,
        "comparability_reasons": [],
        "source": "offline_paired_capture",
        "status": status,
        "passed": (
            all_passed
            if status == "ok"
            else False if any(c.get("passed") is False for c in case_results) else None
        ),
        "tolerances": {
            "rtol": rtol,
            "atol": atol,
            "prob_atol": prob_atol,
            "kl_tol": kl_tol,
            "strict_rank": strict_rank,
        },
        "summary": {
            "total_cases": len(case_results),
            "passed_cases": sum(1 for c in case_results if c.get("passed")),
            "total_positions": total_pos,
            "matched_positions": matched_pos,
            "token_match_rate": (
                round(matched_pos / total_pos, 6) if total_pos > 0 else None
            ),
            "first_divergence_pos": min(first_divs) if first_divs else None,
            "max_abs_diff": _round_opt(max(max_abs_vals), 8) if max_abs_vals else None,
            "max_prob_diff": (
                _round_opt(max(max_prob_vals), 8) if max_prob_vals else None
            ),
            "max_kl_div": _round_opt(max(max_kl_vals), 8) if max_kl_vals else None,
            "non_finite_count": sum(
                int(c.get("non_finite_count") or 0) for c in case_results
            ),
        },
        "cases": case_results,
        "missing_cases": missing_cases,
    }


def _verify_offline_numerical_provenance(
    rec: Mapping[str, Any],
    base_records: Sequence[Mapping[str, Any]],
    *,
    baseline_label: str,
    candidate_label: str,
) -> Tuple[bool, str | None, Dict[str, Any]]:
    """Verify whether a pre-compared offline numerical record proves it compared against baseline."""
    wl = rec.get("workload") if isinstance(rec.get("workload"), Mapping) else {}
    summ = rec.get("summary") if isinstance(rec.get("summary"), Mapping) else {}
    ref_mode = str(wl.get("reference_mode") or summ.get("reference_mode") or "unknown")
    ref_url = wl.get("reference_url") or summ.get("reference_url")
    tgt_url = wl.get("target_url") or summ.get("target_url")
    ref_ver = wl.get("reference_version") or wl.get("ref_revision")
    ref_lbl = wl.get("reference_label")
    ref_digest = wl.get("reference_file_digest")
    ref_rec_id = wl.get("reference_record_id")

    provenance = {
        "reference_mode": ref_mode,
        "reference_url": ref_url,
        "target_url": tgt_url,
        "reference_version": ref_ver,
        "reference_label": ref_lbl,
        "reference_file_digest": ref_digest,
        "reference_record_id": ref_rec_id,
    }

    if ref_mode == "capture":
        return (
            False,
            "record is capture-only without paired baseline reference",
            provenance,
        )

    base_versions = {
        str(
            r.get("service_version") or (r.get("revision") or {}).get("service_version")
        )
        for r in base_records
        if r.get("service_version")
        or (
            isinstance(r.get("revision"), Mapping)
            and (r.get("revision") or {}).get("service_version")
        )
    }
    cand_ver = rec.get("service_version") or (
        (rec.get("revision") or {}).get("service_version")
        if isinstance(rec.get("revision"), Mapping)
        else None
    )
    base_labels = {str(r.get("label")) for r in base_records if r.get("label")}
    if baseline_label:
        base_labels.add(str(baseline_label))

    base_urls = {
        str(
            (r.get("workload") or {}).get("target_url")
            or (r.get("summary") or {}).get("target_url")
        )
        for r in base_records
        if (
            isinstance(r.get("workload"), Mapping)
            and (r.get("workload") or {}).get("target_url")
        )
        or (
            isinstance(r.get("summary"), Mapping)
            and (r.get("summary") or {}).get("target_url")
        )
    }
    base_digests = {
        str(
            (r.get("workload") or {}).get("reference_file_digest")
            or (r.get("workload") or {}).get("capture_digest")
        )
        for r in base_records
        if isinstance(r.get("workload"), Mapping)
        and (
            (r.get("workload") or {}).get("reference_file_digest")
            or (r.get("workload") or {}).get("capture_digest")
        )
    }
    base_ids = {
        str(r.get("record_id") or (r.get("workload") or {}).get("record_id"))
        for r in base_records
        if r.get("record_id")
        or (
            isinstance(r.get("workload"), Mapping)
            and (r.get("workload") or {}).get("record_id")
        )
    }

    # Check explicit mismatches first
    if ref_lbl is not None:
        if str(ref_lbl) not in base_labels:
            return (
                False,
                f"reference_label ({ref_lbl}) does not match selected baseline ({baseline_label})",
                provenance,
            )
    if ref_ver is not None:
        if base_versions and str(ref_ver) not in base_versions:
            return (
                False,
                f"reference_version ({ref_ver}) does not match baseline service_version ({sorted(base_versions)})",
                provenance,
            )
    if ref_rec_id is not None and base_ids and str(ref_rec_id) not in base_ids:
        return (
            False,
            f"reference_record_id ({ref_rec_id}) does not match any baseline record",
            provenance,
        )
    if ref_digest is not None and base_digests and str(ref_digest) not in base_digests:
        return (
            False,
            f"reference_file_digest ({ref_digest}) does not match baseline digest",
            provenance,
        )

    # Check positive verification anchor
    if ref_rec_id is not None and str(ref_rec_id) in base_ids:
        return True, None, provenance
    if ref_digest is not None and str(ref_digest) in base_digests:
        return True, None, provenance
    if ref_ver is not None and str(ref_ver) in base_versions:
        if (
            cand_ver is None
            or str(ref_ver) != str(cand_ver)
            or (ref_lbl is not None and str(ref_lbl) in base_labels)
        ):
            return True, None, provenance
    if ref_lbl is not None and str(ref_lbl) in base_labels:
        if str(ref_lbl) != str(candidate_label) or (
            ref_ver is not None and str(ref_ver) in base_versions
        ):
            return True, None, provenance
    if ref_url is not None and str(ref_url) in base_urls:
        if tgt_url is None or str(ref_url) != str(tgt_url):
            return True, None, provenance
        return (
            False,
            f"reference_url ({ref_url}) equals target_url without version/record provenance",
            provenance,
        )

    return (
        False,
        "hidden_states record lacks verifiable reference provenance tying it to the selected baseline",
        provenance,
    )


def _wrap_hidden_states_record(
    rec: Mapping[str, Any],
    base_records: Sequence[Mapping[str, Any]],
    *,
    baseline_label: str,
    candidate_label: str,
) -> Dict[str, Any]:
    wl = dict(rec.get("workload") or {})
    summ = dict(rec.get("summary") or {})
    tols = wl.get("tolerances") or summ.get("tolerances") or {}
    verified, ref_reason, prov = _verify_offline_numerical_provenance(
        rec,
        base_records,
        baseline_label=baseline_label,
        candidate_label=candidate_label,
    )
    reasons: List[str] = []
    if rec.get("legacy"):
        reasons.append("legacy hidden_states record: comparison conditions unknown")
    if ref_reason:
        reasons.append(ref_reason)
    if rec.get("passed") is None:
        reasons.append("hidden_states record has no pass/fail verdict (unjudged)")

    return {
        "kind": "eval_hidden_states",
        "workload_label": _workload_display_label(
            "eval_hidden_states", rec.get("model"), wl
        ),
        "model": rec.get("model"),
        "workload": wl,
        "comparable": bool(
            verified and not rec.get("legacy") and rec.get("passed") is not None
        ),
        "comparability_reasons": reasons,
        "reference_verified": verified,
        "reference_warning": ref_reason,
        "reference_provenance": prov,
        "source": str(prov.get("reference_mode") or "unknown"),
        "status": str(rec.get("status") or "ok"),
        "passed": rec.get("passed"),
        "tolerances": tols,
        "summary": {
            "shape_match": summ.get("shape_match"),
            "total_values": summ.get("total_values"),
            "differing_values": summ.get("differing_values"),
            "close_ratio": _finite(summ.get("close_ratio")),
            "max_abs_diff": _finite(summ.get("max_abs_diff")),
            "mean_abs_diff": _finite(summ.get("mean_abs_diff")),
            "rmse": _finite(summ.get("rmse")),
            "cosine_similarity": _finite(summ.get("cosine_similarity")),
        },
    }


def _wrap_precompared_logits_record(rec: Mapping[str, Any]) -> Dict[str, Any]:
    wl = dict(rec.get("workload") or {})
    summ = dict(rec.get("summary") or {})
    tols = wl.get("tolerances") or summ.get("tolerances") or {}
    return {
        "kind": "eval_logits",
        "workload_label": _workload_display_label("eval_logits", rec.get("model"), wl),
        "model": rec.get("model"),
        "workload": wl,
        "comparable": not bool(rec.get("legacy")),
        "comparability_reasons": (
            ["legacy logits record: prompt/sampling conditions unknown"]
            if rec.get("legacy")
            else []
        ),
        "source": str(wl.get("reference_mode") or "precompared"),
        "status": str(rec.get("status") or "ok"),
        "passed": rec.get("passed"),
        "tolerances": tols,
        "summary": {
            "total_cases": summ.get("total_cases"),
            "passed_cases": summ.get("passed_cases"),
            "total_positions": summ.get("total_positions"),
            "matched_positions": summ.get("matched_positions"),
            "token_match_rate": _finite(summ.get("token_match_rate")),
            "first_divergence_pos": summ.get("first_divergence_pos"),
            "max_abs_diff": _finite(summ.get("max_abs_diff")),
            "max_prob_diff": _finite(summ.get("max_prob_diff")),
            "max_kl_div": _finite(summ.get("max_kl_div")),
            "non_finite_count": summ.get("non_finite_count", 0),
        },
        "cases": list(rec.get("cases") or []),
        "missing_cases": [],
    }


# ---------------------------------------------------------------------------
# Rule Evaluation
# ---------------------------------------------------------------------------


def _evaluate_rules(
    perf_items: Sequence[Mapping[str, Any]],
    dataset_items: Sequence[Mapping[str, Any]],
    logits_items: Sequence[Mapping[str, Any]],
    rules: Mapping[str, float | None],
    hidden_states_items: Sequence[Mapping[str, Any]] = (),
    badcase_items: Sequence[Mapping[str, Any]] = (),
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Evaluate user-configured thresholds (equality passes) and logits gates."""
    rule_results: List[Dict[str, Any]] = []
    missing_metric_reasons: List[str] = []

    perf_rule_specs: tuple[tuple[str, str, str, str], ...] = (
        ("max_throughput_drop_pct", "output_throughput_tps", "pct_drop", "%"),
        ("max_goodput_drop_pct", "request_goodput_rps", "pct_drop", "%"),
        ("max_ttft_increase_pct", "ttft_ms.p95", "pct_increase", "%"),
        ("max_tpot_increase_pct", "tpot_ms.p95", "pct_increase", "%"),
        ("max_latency_increase_pct", "latency_ms.p95", "pct_increase", "%"),
        ("max_failure_rate_increase_pp", "failure_rate", "pp_increase", "pp"),
    )

    for rule_name, metric_key, mode, unit in perf_rule_specs:
        threshold = rules.get(rule_name)
        if threshold is None:
            continue
        if not perf_items:
            missing_metric_reasons.append(
                f"rule {rule_name} configured but no comparable performance points exist"
            )
            rule_results.append(
                {
                    "rule": rule_name,
                    "workload": None,
                    "metric": metric_key,
                    "threshold": float(threshold),
                    "unit": unit,
                    "actual": None,
                    "passed": None,
                    "reason": "no matched performance workloads",
                }
            )
            continue

        for item in perf_items:
            m = (item.get("metrics") or {}).get(metric_key) or {}
            raw_pair = (item.get("_raw_metrics") or {}).get(metric_key)
            if raw_pair is not None:
                b_raw, c_raw = raw_pair
            else:
                b_raw, c_raw = m.get("baseline"), m.get("candidate")
            wl_label = item.get("workload_label")
            ok, raw_actual = evaluate_metric_rule(
                b_raw, c_raw, limit=float(threshold), mode=mode
            )
            if ok is None or raw_actual is None:
                suffix = (
                    " (or zero baseline)"
                    if mode in {"pct_drop", "pct_increase"}
                    else ""
                )
                reason = (
                    f"missing required metric {metric_key}{suffix} "
                    f"for {rule_name} on {wl_label}"
                )
                missing_metric_reasons.append(reason)
                rule_results.append(
                    {
                        "rule": rule_name,
                        "workload": wl_label,
                        "metric": metric_key,
                        "threshold": float(threshold),
                        "unit": unit,
                        "actual": None,
                        "passed": None,
                        "reason": reason,
                    }
                )
            else:
                disp_actual = format_rule_actual(raw_actual, float(threshold))
                val_str = format_rule_actual_str(
                    raw_actual, float(threshold), signed=(mode != "pct_drop")
                )
                lim_str = format_rule_threshold(float(threshold))
                if mode == "pct_drop":
                    reason = (
                        f"drop {val_str}% <= {lim_str}%"
                        if ok
                        else f"drop {val_str}% exceeds limit {lim_str}%"
                    )
                elif mode == "pct_increase":
                    reason = (
                        f"change {val_str}% <= +{lim_str}%"
                        if ok
                        else f"change {val_str}% exceeds limit +{lim_str}%"
                    )
                else:
                    reason = (
                        f"change {val_str} pp <= +{lim_str} pp"
                        if ok
                        else f"change {val_str} pp exceeds limit +{lim_str} pp"
                    )
                rule_results.append(
                    {
                        "rule": rule_name,
                        "workload": wl_label,
                        "metric": metric_key,
                        "threshold": float(threshold),
                        "unit": unit,
                        "actual": disp_actual,
                        "passed": ok,
                        "reason": reason,
                    }
                )

    # Accuracy threshold rule
    acc_threshold = rules.get("max_accuracy_drop_pp")
    if acc_threshold is not None:
        if not dataset_items and not badcase_items:
            reason = "rule max_accuracy_drop_pp configured but no matched dataset evaluations exist"
            missing_metric_reasons.append(reason)
            rule_results.append(
                {
                    "rule": "max_accuracy_drop_pp",
                    "workload": None,
                    "metric": "accuracy",
                    "threshold": float(acc_threshold),
                    "unit": "pp",
                    "actual": None,
                    "passed": None,
                    "reason": reason,
                }
            )
        else:
            for item in dataset_items:
                m = (item.get("metrics") or {}).get("accuracy") or {}
                raw_pair = (item.get("_raw_metrics") or {}).get("accuracy")
                if raw_pair is not None:
                    b_raw, c_raw = raw_pair
                else:
                    b_raw, c_raw = m.get("baseline"), m.get("candidate")
                wl_label = item.get("workload_label")
                ok, raw_drop_pp = evaluate_metric_rule(
                    b_raw, c_raw, limit=float(acc_threshold), mode="pp_drop"
                )
                if ok is None or raw_drop_pp is None:
                    reason = f"missing required metric accuracy for max_accuracy_drop_pp on {wl_label}"
                    missing_metric_reasons.append(reason)
                    rule_results.append(
                        {
                            "rule": "max_accuracy_drop_pp",
                            "workload": wl_label,
                            "metric": "accuracy",
                            "threshold": float(acc_threshold),
                            "unit": "pp",
                            "actual": None,
                            "passed": None,
                            "reason": reason,
                        }
                    )
                else:
                    disp_actual = format_rule_actual(raw_drop_pp, float(acc_threshold))
                    val_str = format_rule_actual_str(
                        raw_drop_pp, float(acc_threshold), signed=False
                    )
                    lim_str = format_rule_threshold(float(acc_threshold))
                    rule_results.append(
                        {
                            "rule": "max_accuracy_drop_pp",
                            "workload": wl_label,
                            "metric": "accuracy",
                            "threshold": float(acc_threshold),
                            "unit": "pp",
                            "actual": disp_actual,
                            "passed": ok,
                            "reason": (
                                f"accuracy drop {val_str} pp <= {lim_str} pp"
                                if ok
                                else f"accuracy drop {val_str} pp exceeds limit {lim_str} pp"
                            ),
                        }
                    )

    # Executed numerical logits checks always surface their pass/fail conclusion.
    for lg in logits_items:
        lg_passed = lg.get("passed")
        if lg_passed is not None:
            summ = lg.get("summary") or {}
            tols = lg.get("tolerances") or {}
            rule_results.append(
                {
                    "rule": "logits_tolerance",
                    "workload": lg.get("workload_label"),
                    "metric": "max_abs_diff",
                    "threshold": tols.get("atol"),
                    "unit": "logprob",
                    "actual": summ.get("max_abs_diff"),
                    "passed": bool(lg_passed),
                    "reason": (
                        f"token_match_rate={summ.get('token_match_rate')}, "
                        f"max_abs_diff={summ.get('max_abs_diff')}, atol={tols.get('atol')}"
                    ),
                }
            )

    # Executed hidden_states checks govern pass/fail ONLY when reference provenance is verified.
    for hs in hidden_states_items:
        hs_passed = hs.get("passed")
        if hs_passed is not None and hs.get("reference_verified"):
            summ = hs.get("summary") or {}
            tols = hs.get("tolerances") or {}
            rule_results.append(
                {
                    "rule": "hidden_states_tolerance",
                    "workload": hs.get("workload_label"),
                    "metric": "max_abs_diff",
                    "threshold": tols.get("atol"),
                    "unit": "tensor",
                    "actual": summ.get("max_abs_diff"),
                    "passed": bool(hs_passed),
                    "reason": (
                        f"shape_match={summ.get('shape_match')}, "
                        f"cosine={summ.get('cosine_similarity')}, "
                        f"max_abs_diff={summ.get('max_abs_diff')}, atol={tols.get('atol')}"
                    ),
                }
            )

    for bc in badcase_items:
        bc_passed = bc.get("passed")
        if bc.get("comparable") and bc_passed is not None:
            req_fail = bc.get("required_failures") or []
            non_req_reg = bc.get("non_required_regressions") or []
            p0_ok = len(req_fail) == 0
            rule_results.append(
                {
                    "rule": "badcase_p0_gate",
                    "workload": bc.get("workload_label"),
                    "metric": "required_failures",
                    "threshold": 0,
                    "unit": "cases",
                    "actual": len(req_fail),
                    "passed": p0_ok,
                    "reason": (
                        f"required_failures={list(req_fail)}, "
                        f"non_required_regressions={list(non_req_reg)}, "
                        f"baseline_accuracy={bc.get('baseline_accuracy')}, "
                        f"candidate_accuracy={bc.get('candidate_accuracy')}"
                    ),
                }
            )
            if acc_threshold is not None:
                wl_label = bc.get("workload_label")
                ok, raw_drop_pp = evaluate_metric_rule(
                    bc.get("baseline_accuracy"),
                    bc.get("candidate_accuracy"),
                    limit=float(acc_threshold),
                    mode="pp_drop",
                )
                if ok is None or raw_drop_pp is None:
                    reason = f"missing required metric accuracy for max_accuracy_drop_pp on {wl_label}"
                    missing_metric_reasons.append(reason)
                    rule_results.append(
                        {
                            "rule": "max_accuracy_drop_pp",
                            "workload": wl_label,
                            "metric": "accuracy",
                            "threshold": float(acc_threshold),
                            "unit": "pp",
                            "actual": None,
                            "passed": None,
                            "reason": reason,
                        }
                    )
                else:
                    disp_actual = format_rule_actual(raw_drop_pp, float(acc_threshold))
                    val_str = format_rule_actual_str(
                        raw_drop_pp, float(acc_threshold), signed=False
                    )
                    lim_str = format_rule_threshold(float(acc_threshold))
                    rule_results.append(
                        {
                            "rule": "max_accuracy_drop_pp",
                            "workload": wl_label,
                            "metric": "accuracy",
                            "threshold": float(acc_threshold),
                            "unit": "pp",
                            "actual": disp_actual,
                            "passed": ok,
                            "reason": (
                                f"accuracy drop {val_str} pp <= {lim_str} pp"
                                if ok
                                else f"accuracy drop {val_str} pp exceeds limit {lim_str} pp"
                            ),
                        }
                    )

    return rule_results, missing_metric_reasons


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compare(
    baseline: Sequence[Mapping[str, Any]],
    candidate: Sequence[Mapping[str, Any]],
    *,
    rules: Mapping[str, float | None] | None = None,
    logits_tolerances: Mapping[str, Any] | None = None,
    baseline_label: str | None = None,
    candidate_label: str | None = None,
    allow_different_repeat: bool = False,
) -> Dict[str, Any]:
    """Compare parsed baseline and candidate result records deterministically.

    Pure function: performs no file I/O, network access, or terminal printing.
    """
    base_list = [dict(r) for r in baseline]
    cand_list = [dict(r) for r in candidate]

    resolved_base_label = baseline_label or (
        str(base_list[0].get("label"))
        if base_list and base_list[0].get("label")
        else "baseline"
    )
    resolved_cand_label = candidate_label or (
        str(cand_list[0].get("label"))
        if cand_list and cand_list[0].get("label")
        else "candidate"
    )

    configured_rules: Dict[str, float] = {}
    if rules:
        for k, v in rules.items():
            if v is not None:
                configured_rules[str(k)] = float(v)

    incomparable_reasons: List[str] = []
    unmatched: List[Dict[str, Any]] = []
    perf_comparisons: List[Dict[str, Any]] = []
    dataset_comparisons: List[Dict[str, Any]] = []
    logits_comparisons: List[Dict[str, Any]] = []
    hidden_states_comparisons: List[Dict[str, Any]] = []
    badcase_comparisons: List[Dict[str, Any]] = []

    if not base_list:
        incomparable_reasons.append("baseline contains no records")
    if not cand_list:
        incomparable_reasons.append("candidate contains no records")

    # ---- 1. Performance records ----
    base_perf = [r for r in base_list if r.get("kind") == "performance"]
    cand_perf = [r for r in cand_list if r.get("kind") == "performance"]

    base_perf_strict: Dict[str, List[Mapping[str, Any]]] = {}
    cand_perf_strict: Dict[str, List[Mapping[str, Any]]] = {}
    base_perf_legacy: Dict[str, List[Mapping[str, Any]]] = {}
    cand_perf_legacy: Dict[str, List[Mapping[str, Any]]] = {}

    for rec in base_perf:
        if _is_legacy_or_incomplete_meta(rec):
            base_perf_legacy.setdefault(_perf_legacy_key(rec), []).append(rec)
        else:
            base_perf_strict.setdefault(_perf_strict_key(rec), []).append(rec)
    for rec in cand_perf:
        if _is_legacy_or_incomplete_meta(rec):
            cand_perf_legacy.setdefault(_perf_legacy_key(rec), []).append(rec)
        else:
            cand_perf_strict.setdefault(_perf_strict_key(rec), []).append(rec)

    matched_strict_keys = sorted(set(base_perf_strict) & set(cand_perf_strict))
    for k in matched_strict_keys:
        perf_comparisons.append(
            _compare_performance_group(
                base_perf_strict[k],
                cand_perf_strict[k],
                comparable=True,
                comparability_reasons=[],
                allow_different_repeat=allow_different_repeat,
            )
        )

    unmatched_base_perf: List[Mapping[str, Any]] = []
    unmatched_cand_perf: List[Mapping[str, Any]] = []
    for k in sorted(set(base_perf_strict) - set(cand_perf_strict)):
        recs = base_perf_strict[k]
        unmatched_base_perf.append(recs[0])
        # Check if candidate has a legacy record with matching load axes.
        lkey = _perf_legacy_key(recs[0])
        if lkey in cand_perf_legacy:
            c_recs = cand_perf_legacy.pop(lkey)
            missing_fields = _unknown_condition_fields(c_recs[0])
            reason = (
                "candidate record has insufficient workload metadata (legacy): "
                + ", ".join(missing_fields)
            )
            incomparable_reasons.append(reason)
            perf_comparisons.append(
                _compare_performance_group(
                    recs,
                    c_recs,
                    comparable=False,
                    comparability_reasons=[reason],
                    allow_different_repeat=allow_different_repeat,
                )
            )
        else:
            unmatched.append(
                {
                    "side": "baseline_only",
                    "kind": "performance",
                    "model": recs[0].get("model"),
                    "workload": dict(recs[0].get("workload") or {}),
                    "workload_label": _workload_display_label(
                        "performance",
                        recs[0].get("model"),
                        recs[0].get("workload") or {},
                    ),
                    "rounds": len(recs),
                    "reason": "present only in baseline (no matching candidate workload)",
                }
            )

    for k in sorted(set(cand_perf_strict) - set(base_perf_strict)):
        recs = cand_perf_strict[k]
        unmatched_cand_perf.append(recs[0])
        lkey = _perf_legacy_key(recs[0])
        if lkey in base_perf_legacy:
            b_recs = base_perf_legacy.pop(lkey)
            missing_fields = _unknown_condition_fields(b_recs[0])
            reason = (
                "baseline record has insufficient workload metadata (legacy): "
                + ", ".join(missing_fields)
            )
            incomparable_reasons.append(reason)
            perf_comparisons.append(
                _compare_performance_group(
                    b_recs,
                    recs,
                    comparable=False,
                    comparability_reasons=[reason],
                    allow_different_repeat=allow_different_repeat,
                )
            )
        else:
            unmatched.append(
                {
                    "side": "candidate_only",
                    "kind": "performance",
                    "model": recs[0].get("model"),
                    "workload": dict(recs[0].get("workload") or {}),
                    "workload_label": _workload_display_label(
                        "performance",
                        recs[0].get("model"),
                        recs[0].get("workload") or {},
                    ),
                    "rounds": len(recs),
                    "reason": "present only in candidate (no matching baseline workload)",
                }
            )

    # Legacy-vs-legacy best-effort pairing (displayable, but NOT certified comparable!)
    for k in sorted(set(base_perf_legacy) & set(cand_perf_legacy)):
        b_recs = base_perf_legacy[k]
        c_recs = cand_perf_legacy[k]
        missing = sorted(
            set(_unknown_condition_fields(b_recs[0]))
            | set(_unknown_condition_fields(c_recs[0]))
        )
        reason = (
            "legacy records lack full comparability conditions ("
            + ", ".join(missing)
            + "); shown for inspection only"
        )
        incomparable_reasons.append(reason)
        perf_comparisons.append(
            _compare_performance_group(
                b_recs,
                c_recs,
                comparable=False,
                comparability_reasons=[reason],
                allow_different_repeat=allow_different_repeat,
            )
        )
    for k in sorted(set(base_perf_legacy) - set(cand_perf_legacy)):
        recs = base_perf_legacy[k]
        unmatched.append(
            {
                "side": "baseline_only",
                "kind": "performance",
                "model": recs[0].get("model"),
                "workload": dict(recs[0].get("workload") or {}),
                "workload_label": _workload_display_label(
                    "performance", recs[0].get("model"), recs[0].get("workload") or {}
                ),
                "rounds": len(recs),
                "reason": "legacy record present only in baseline",
            }
        )
    for k in sorted(set(cand_perf_legacy) - set(base_perf_legacy)):
        recs = cand_perf_legacy[k]
        unmatched.append(
            {
                "side": "candidate_only",
                "kind": "performance",
                "model": recs[0].get("model"),
                "workload": dict(recs[0].get("workload") or {}),
                "workload_label": _workload_display_label(
                    "performance", recs[0].get("model"), recs[0].get("workload") or {}
                ),
                "rounds": len(recs),
                "reason": "legacy record present only in candidate",
            }
        )

    incomparable_reasons.extend(
        _diagnose_near_miss_perf(unmatched_base_perf, unmatched_cand_perf)
    )

    # Deterministic sort of performance comparisons by workload_label
    perf_comparisons.sort(
        key=lambda item: (
            str((item.get("workload") or {}).get("name") or ""),
            str((item.get("workload") or {}).get("dataset") or ""),
            (item.get("workload") or {}).get("max_concurrency") or 0,
            _finite((item.get("workload") or {}).get("request_rate")) or 0.0,
            item["workload_label"],
        )
    )

    # ---- 2. Dataset correctness records ----
    base_ds = [r for r in base_list if r.get("kind") == "eval_dataset"]
    cand_ds = [r for r in cand_list if r.get("kind") == "eval_dataset"]

    base_ds_strict: Dict[str, List[Mapping[str, Any]]] = {}
    cand_ds_strict: Dict[str, List[Mapping[str, Any]]] = {}
    base_ds_legacy: Dict[str, List[Mapping[str, Any]]] = {}
    cand_ds_legacy: Dict[str, List[Mapping[str, Any]]] = {}

    for rec in base_ds:
        if _is_legacy_or_incomplete_meta(rec):
            base_ds_legacy.setdefault(_dataset_legacy_key(rec), []).append(rec)
        else:
            base_ds_strict.setdefault(_dataset_strict_key(rec), []).append(rec)
    for rec in cand_ds:
        if _is_legacy_or_incomplete_meta(rec):
            cand_ds_legacy.setdefault(_dataset_legacy_key(rec), []).append(rec)
        else:
            cand_ds_strict.setdefault(_dataset_strict_key(rec), []).append(rec)

    for k in sorted(set(base_ds_strict) & set(cand_ds_strict)):
        dataset_comparisons.append(
            _compare_eval_dataset_group(
                base_ds_strict[k],
                cand_ds_strict[k],
                comparable=True,
                comparability_reasons=[],
                allow_different_repeat=allow_different_repeat,
            )
        )

    unmatched_base_ds: List[Mapping[str, Any]] = []
    unmatched_cand_ds: List[Mapping[str, Any]] = []
    for k in sorted(set(base_ds_strict) - set(cand_ds_strict)):
        recs = base_ds_strict[k]
        unmatched_base_ds.append(recs[0])
        unmatched.append(
            {
                "side": "baseline_only",
                "kind": "eval_dataset",
                "model": recs[0].get("model"),
                "workload": dict(recs[0].get("workload") or {}),
                "workload_label": _workload_display_label(
                    "eval_dataset", recs[0].get("model"), recs[0].get("workload") or {}
                ),
                "rounds": len(recs),
                "reason": "dataset evaluation present only in baseline",
            }
        )
    for k in sorted(set(cand_ds_strict) - set(base_ds_strict)):
        recs = cand_ds_strict[k]
        unmatched_cand_ds.append(recs[0])
        unmatched.append(
            {
                "side": "candidate_only",
                "kind": "eval_dataset",
                "model": recs[0].get("model"),
                "workload": dict(recs[0].get("workload") or {}),
                "workload_label": _workload_display_label(
                    "eval_dataset", recs[0].get("model"), recs[0].get("workload") or {}
                ),
                "rounds": len(recs),
                "reason": "dataset evaluation present only in candidate",
            }
        )
    for k in sorted(set(base_ds_legacy) & set(cand_ds_legacy)):
        b_recs = base_ds_legacy[k]
        c_recs = cand_ds_legacy[k]
        reason = "legacy dataset records lack full comparability conditions; shown for inspection only"
        incomparable_reasons.append(reason)
        dataset_comparisons.append(
            _compare_eval_dataset_group(
                b_recs,
                c_recs,
                comparable=False,
                comparability_reasons=[reason],
                allow_different_repeat=allow_different_repeat,
            )
        )
    for k in sorted(set(base_ds_legacy) - set(cand_ds_legacy)):
        recs = base_ds_legacy[k]
        unmatched.append(
            {
                "side": "baseline_only",
                "kind": "eval_dataset",
                "model": recs[0].get("model"),
                "workload": dict(recs[0].get("workload") or {}),
                "workload_label": _workload_display_label(
                    "eval_dataset", recs[0].get("model"), recs[0].get("workload") or {}
                ),
                "rounds": len(recs),
                "reason": "legacy dataset record present only in baseline",
            }
        )
    for k in sorted(set(cand_ds_legacy) - set(base_ds_legacy)):
        recs = cand_ds_legacy[k]
        unmatched.append(
            {
                "side": "candidate_only",
                "kind": "eval_dataset",
                "model": recs[0].get("model"),
                "workload": dict(recs[0].get("workload") or {}),
                "workload_label": _workload_display_label(
                    "eval_dataset", recs[0].get("model"), recs[0].get("workload") or {}
                ),
                "rounds": len(recs),
                "reason": "legacy dataset record present only in candidate",
            }
        )

    incomparable_reasons.extend(
        _diagnose_near_miss_dataset(unmatched_base_ds, unmatched_cand_ds)
    )
    dataset_comparisons.sort(key=lambda item: item["workload_label"])

    # ---- 3. Logits records (capture pairing + pre-compared records, F01 ambiguity-safe) ----
    base_lg = [r for r in base_list if r.get("kind") == "eval_logits"]
    cand_lg = [r for r in cand_list if r.get("kind") == "eval_logits"]

    base_lg_cap: Dict[str, List[Mapping[str, Any]]] = {}
    cand_lg_cap: Dict[str, List[Mapping[str, Any]]] = {}
    for rec in base_lg:
        ref_mode = (rec.get("workload") or {}).get("reference_mode")
        if ref_mode == "capture":
            base_lg_cap.setdefault(_logits_strict_key(rec), []).append(rec)
    for rec in cand_lg:
        ref_mode = (rec.get("workload") or {}).get("reference_mode")
        if ref_mode == "capture":
            cand_lg_cap.setdefault(_logits_strict_key(rec), []).append(rec)
        else:
            # Candidate already executed comparison against ref_file/live endpoint.
            logits_comparisons.append(_wrap_precompared_logits_record(rec))

    for k in sorted(set(base_lg_cap) & set(cand_lg_cap)):
        b_recs = base_lg_cap[k]
        c_recs = cand_lg_cap[k]
        if len(b_recs) > 1 or len(c_recs) > 1:
            sample_rec = c_recs[0]
            wl = dict(sample_rec.get("workload") or {})
            wl_lbl = _workload_display_label("eval_logits", sample_rec.get("model"), wl)
            reason = (
                f"ambiguous duplicate eval_logits capture records for {wl_lbl}: "
                f"baseline={len(b_recs)}, candidate={len(c_recs)}; add distinct round or case identifier"
            )
            incomparable_reasons.append(reason)
            logits_comparisons.append(
                {
                    "kind": "eval_logits",
                    "model": sample_rec.get("model"),
                    "workload": wl,
                    "workload_label": wl_lbl,
                    "comparable": False,
                    "comparability_reasons": [reason],
                    "status": "incomplete",
                    "passed": None,
                    "summary": {
                        "baseline_duplicate_count": len(b_recs),
                        "candidate_duplicate_count": len(c_recs),
                    },
                    "cases": [],
                }
            )
        else:
            logits_comparisons.append(
                _compare_captured_logits_pair(
                    b_recs[0],
                    c_recs[0],
                    tolerances_override=logits_tolerances,
                )
            )
    for k in sorted(set(base_lg_cap) - set(cand_lg_cap)):
        recs = base_lg_cap[k]
        rec = recs[0]
        wl_lbl = _workload_display_label(
            "eval_logits", rec.get("model"), rec.get("workload") or {}
        )
        if len(recs) > 1:
            incomparable_reasons.append(
                f"ambiguous duplicate baseline-only eval_logits capture records for {wl_lbl}: count={len(recs)}"
            )
        unmatched.append(
            {
                "side": "baseline_only",
                "kind": "eval_logits",
                "model": rec.get("model"),
                "workload": dict(rec.get("workload") or {}),
                "workload_label": wl_lbl,
                "rounds": len(recs),
                "reason": "logits capture present only in baseline",
            }
        )
    for k in sorted(set(cand_lg_cap) - set(base_lg_cap)):
        recs = cand_lg_cap[k]
        rec = recs[0]
        wl_lbl = _workload_display_label(
            "eval_logits", rec.get("model"), rec.get("workload") or {}
        )
        if len(recs) > 1:
            incomparable_reasons.append(
                f"ambiguous duplicate candidate-only eval_logits capture records for {wl_lbl}: count={len(recs)}"
            )
        unmatched.append(
            {
                "side": "candidate_only",
                "kind": "eval_logits",
                "model": rec.get("model"),
                "workload": dict(rec.get("workload") or {}),
                "workload_label": wl_lbl,
                "rounds": len(recs),
                "reason": "logits capture present only in candidate",
            }
        )

    # ---- 3b. Hidden states records (explicit provenance verification, zero numpy) ----
    base_hs = [r for r in base_list if r.get("kind") == "eval_hidden_states"]
    cand_hs = [r for r in cand_list if r.get("kind") == "eval_hidden_states"]
    for rec in cand_hs:
        wrapped = _wrap_hidden_states_record(
            rec,
            base_list,
            baseline_label=resolved_base_label,
            candidate_label=resolved_cand_label,
        )
        hidden_states_comparisons.append(wrapped)
        if not wrapped["reference_verified"] or wrapped["passed"] is None:
            for c_reason in wrapped["comparability_reasons"]:
                incomparable_reasons.append(f"{wrapped['workload_label']}: {c_reason}")
    if base_hs and not cand_hs:
        for rec in base_hs:
            unmatched.append(
                {
                    "side": "baseline_only",
                    "kind": "eval_hidden_states",
                    "model": rec.get("model"),
                    "workload": dict(rec.get("workload") or {}),
                    "workload_label": _workload_display_label(
                        "eval_hidden_states",
                        rec.get("model"),
                        rec.get("workload") or {},
                    ),
                    "rounds": 1,
                    "reason": "hidden_states record present only in baseline",
                }
            )

    # 3d. Badcase regression workloads
    base_bc_map: Dict[str, List[Mapping[str, Any]]] = {}
    cand_bc_map: Dict[str, List[Mapping[str, Any]]] = {}
    for rec in base_list:
        if rec.get("kind") == "badcase":
            wl = rec.get("workload") if isinstance(rec.get("workload"), Mapping) else {}
            k = str(wl.get("name") or "badcases")
            base_bc_map.setdefault(k, []).append(rec)
    for rec in cand_list:
        if rec.get("kind") == "badcase":
            wl = rec.get("workload") if isinstance(rec.get("workload"), Mapping) else {}
            k = str(wl.get("name") or "badcases")
            cand_bc_map.setdefault(k, []).append(rec)

    if base_bc_map or cand_bc_map:
        from ai_infra_bench.badcase.runner import compare_badcase_runs

        for k in sorted(set(base_bc_map) & set(cand_bc_map)):
            b_recs = base_bc_map[k]
            c_recs = cand_bc_map[k]
            bc_res = compare_badcase_runs(b_recs, c_recs, fail_on_regression=False)
            bad_statuses = [
                f"{r.get('label') or 'side'} status={r.get('status')}"
                for r in (*b_recs, *c_recs)
                if r.get("status") in {"partial", "error", "incomplete"}
            ]
            reasons = list(bc_res.get("incomplete_reasons") or [])
            for st_msg in bad_statuses:
                if st_msg not in reasons:
                    reasons.append(st_msg)
            comparable = len(reasons) == 0
            for reason in reasons:
                incomparable_reasons.append(f"{k}: {reason}")
            wrapped_bc = {
                "kind": "badcase",
                "workload_label": k,
                "comparable": comparable,
                **bc_res,
            }
            if bad_statuses and wrapped_bc.get("status") != "incomplete":
                wrapped_bc["status"] = "incomplete"
                wrapped_bc["verdict"] = "incomplete"
                wrapped_bc["passed"] = None
                wrapped_bc["exit_code"] = 2
            badcase_comparisons.append(wrapped_bc)

        for k in sorted(set(base_bc_map) - set(cand_bc_map)):
            recs = base_bc_map[k]
            unmatched.append(
                {
                    "side": "baseline_only",
                    "kind": "badcase",
                    "model": recs[0].get("model"),
                    "workload": dict(recs[0].get("workload") or {}),
                    "workload_label": k,
                    "rounds": len(recs),
                    "reason": "badcase workload present only in baseline",
                }
            )
        for k in sorted(set(cand_bc_map) - set(base_bc_map)):
            recs = cand_bc_map[k]
            unmatched.append(
                {
                    "side": "candidate_only",
                    "kind": "badcase",
                    "model": recs[0].get("model"),
                    "workload": dict(recs[0].get("workload") or {}),
                    "workload_label": k,
                    "rounds": len(recs),
                    "reason": "badcase workload present only in candidate",
                }
            )

    # ---- 4. Rule evaluation & verdict (Exit code precedence: 2 > 1 > 0) ----
    rule_results, missing_rule_reasons = _evaluate_rules(
        perf_comparisons,
        dataset_comparisons,
        logits_comparisons,
        configured_rules,
        hidden_states_items=hidden_states_comparisons,
        badcase_items=badcase_comparisons,
    )
    for item in (*perf_comparisons, *dataset_comparisons):
        item.pop("_raw_metrics", None)
    incomparable_reasons.extend(missing_rule_reasons)

    incomplete_reasons: List[str] = list(dict.fromkeys(incomparable_reasons))
    comparable_items = [
        item
        for item in (
            *perf_comparisons,
            *dataset_comparisons,
            *logits_comparisons,
            *hidden_states_comparisons,
            *badcase_comparisons,
        )
        if item.get("comparable")
    ]
    if not comparable_items:
        incomplete_reasons.append("no comparable matched test points found")

    if unmatched:
        incomplete_reasons.append(
            f"{len(unmatched)} unmatched unilateral test point(s) present on only one side"
        )

    for item in (
        *perf_comparisons,
        *dataset_comparisons,
        *logits_comparisons,
        *hidden_states_comparisons,
    ):
        if item.get("status") in {"partial", "error"}:
            incomplete_reasons.append(
                f"incomplete execution ({item['status']}) for {item['kind']} {item['workload_label']}"
            )
        if item.get("kind") in {"performance", "eval_dataset"}:
            for r_reason in item.get("round_reasons") or []:
                incomplete_reasons.append(f"{item['workload_label']}: {r_reason}")
        if item.get("kind") == "eval_dataset":
            sdiff = item.get("sample_diff") or {}
            if sdiff.get("missing_count", 0) > 0:
                incomplete_reasons.append(
                    f"{sdiff['missing_count']} sample(s) missing on one side for {item['workload_label']}"
                )

    incomplete_reasons = list(dict.fromkeys(incomplete_reasons))

    any_rule_failed = any(r.get("passed") is False for r in rule_results)
    any_rule_passed = any(r.get("passed") is True for r in rule_results)

    verdict, passed, exit_code = resolve_verdict(
        incomplete_reasons=incomplete_reasons,
        any_rule_failed=any_rule_failed,
        any_rule_passed=any_rule_passed,
    )
    status = "incomplete" if verdict == "incomplete" else "complete"

    return sanitize_json_value(
        {
            "schema_version": COMPARE_SCHEMA_VERSION,
            "aib_version": __version__,
            "methodology": {
                "aggregation": "median_of_rounds",
                "note": (
                    "Multi-round values report the median across rounds "
                    "(e.g., median of each round's P95 latency), which differs "
                    "from pooled P95 across merged requests."
                ),
            },
            "baseline": {
                "label": resolved_base_label,
                "models": sorted(
                    {str(r["model"]) for r in base_list if r.get("model")}
                ),
                "record_count": len(base_list),
                "revision": _collect_revision_summary(base_list),
            },
            "candidate": {
                "label": resolved_cand_label,
                "models": sorted(
                    {str(r["model"]) for r in cand_list if r.get("model")}
                ),
                "record_count": len(cand_list),
                "revision": _collect_revision_summary(cand_list),
            },
            "experiment_diffs": _compute_experiment_diffs(base_list, cand_list),
            "performance": perf_comparisons,
            "eval_dataset": dataset_comparisons,
            "eval_logits": logits_comparisons,
            "eval_hidden_states": hidden_states_comparisons,
            "badcases": badcase_comparisons,
            "unmatched": unmatched,
            "incomparable_reasons": incomplete_reasons,
            "rules": configured_rules,
            "rule_results": rule_results,
            "status": status,
            "verdict": verdict,
            "passed": passed,
            "exit_code": exit_code,
        }
    )
