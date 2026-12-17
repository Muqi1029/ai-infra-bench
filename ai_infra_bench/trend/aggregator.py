"""Pure-Python multi-version historical trend aggregation shared by CLI and Studio (A09).

Accepts offline ``result.load_results`` records (via ``load_trend_version_from_path``)
and Studio session/run dicts (via ``trend_version_from_studio_session``) and executes
the exact same pairing, round-completeness, rule-evaluation, per-GPU efficiency,
and case-level correctness matrix computations.
"""

from __future__ import annotations

import hashlib
import json
import math
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from ai_infra_bench.compare import (
    _extract_workload_conditions,
    _is_legacy_or_incomplete_meta,
    _workload_display_label,
    analyze_round_coverage,
    compare,
    compute_metric_delta,
    evaluate_metric_rule,
    format_rule_actual,
    format_rule_actual_str,
    format_rule_threshold,
    normalize_goodput_slo,
    resolve_verdict,
    summarize_round_values,
)
from ai_infra_bench.monitor.sanitize import redact_secrets, sanitize_json_value
from ai_infra_bench.result import (
    SCHEMA_VERSION,
    UNKNOWN,
    ResultFormatError,
    compute_prompt_template_digest,
    load_results,
    normalize_record,
    resolve_result_source,
)
from ai_infra_bench.utils.req import compute_execution_status, sanitize_sampling_params
from ai_infra_bench.version import __version__

VALID_SORT_BY = frozenset({"input_order", "time"})
VALID_COMPARE_MODES = frozenset({"fixed_baseline", "adjacent", "both"})
VALID_STATS = frozenset({"mean", "p50", "p95", "p99"})

_RULE_NAMES = (
    "max_throughput_drop_pct",
    "max_goodput_drop_pct",
    "max_ttft_increase_pct",
    "max_tpot_increase_pct",
    "max_latency_increase_pct",
    "max_failure_rate_increase_pp",
    "max_accuracy_drop_pp",
)

_PERF_LATENCY_GROUPS = ("ttft_ms", "tpot_ms", "itl_ms", "latency_ms")


class TrendError(ValueError):
    """Raised on invalid trend inputs, ambiguous baselines, or malformed options."""


@dataclass
class TrendVersionInput:
    """Normalized representation of one version/submission entering trend analysis."""

    version_label: str
    records: list[dict[str, Any]] = field(default_factory=list)
    version_id: str | None = None
    submission_id: str | None = None
    timestamp: str | None = None
    input_order: int | None = None
    source_path: str | None = None
    source_name: str | None = None
    session_id: str | None = None
    job_id: str | None = None
    run_ids: tuple[str, ...] = ()
    eval_ids: tuple[str, ...] = ()
    hardware: dict[str, Any] = field(default_factory=dict)
    expected_rounds: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _finite(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _round_opt(val: float | None, digits: int = 4) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(val, digits)


def _clean_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = int(val)
    except (TypeError, ValueError):
        return None
    return num


def _canonical_json(obj: Any) -> str:
    return json.dumps(
        sanitize_json_value(obj),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _parse_timestamp(raw: Any) -> tuple[float | None, str | None]:
    """Parse epoch seconds or ISO/space-separated datetime into ``(epoch_s, iso_utc)``."""
    if raw is None or isinstance(raw, bool):
        return None, None
    if isinstance(raw, (int, float)):
        ts = _finite(raw)
        if ts is None:
            return None, None
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        return ts, dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    text = str(raw).strip()
    if not text:
        return None, None
    # Numeric string epoch
    try:
        num = float(text)
    except ValueError:
        num = None
    if num is not None and math.isfinite(num):
        dt = datetime.fromtimestamp(num, tz=timezone.utc)
        return num, dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    iso_candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
    for candidate in (iso_candidate, iso_candidate.replace(" ", "T")):
        try:
            dt = datetime.fromisoformat(candidate)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            else:
                dt = dt.astimezone(timezone.utc)
            return dt.timestamp(), dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            continue
    return None, text


def _extract_hardware_from_records(
    records: Sequence[Mapping[str, Any]],
    *,
    explicit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract normalized, secret-redacted hardware/revision metadata."""
    hw_in = dict(explicit) if isinstance(explicit, Mapping) else {}
    gpu_count: int | None = _clean_int(
        hw_in.get("gpu_count") if "gpu_count" in hw_in else hw_in.get("num_gpus")
    )
    gpu_type: str | None = (
        str(hw_in["gpu_type"]) if hw_in.get("gpu_type") not in (None, "") else None
    )
    tp_size: int | None = _clean_int(
        hw_in.get("tp_size") if "tp_size" in hw_in else hw_in.get("tp")
    )
    pp_size: int | None = _clean_int(
        hw_in.get("pp_size") if "pp_size" in hw_in else hw_in.get("pp")
    )
    dp_size: int | None = _clean_int(
        hw_in.get("dp_size") if "dp_size" in hw_in else hw_in.get("dp")
    )
    quantization: str | None = (
        str(hw_in["quantization"])
        if hw_in.get("quantization") not in (None, "")
        else None
    )
    engine: str | None = (
        str(hw_in["engine"]) if hw_in.get("engine") not in (None, "") else None
    )
    service_version: str | None = (
        str(hw_in["service_version"])
        if hw_in.get("service_version") not in (None, "")
        else None
    )
    launch_args: dict[str, Any] = {}
    if isinstance(hw_in.get("launch_args"), Mapping):
        launch_args.update(hw_in["launch_args"])
    if isinstance(hw_in.get("server_args"), Mapping):
        for k, v in hw_in["server_args"].items():
            launch_args.setdefault(str(k), v)

    for rec in records:
        if service_version is None and rec.get("service_version") not in (None, ""):
            service_version = str(rec["service_version"])
        rev = rec.get("revision") if isinstance(rec.get("revision"), Mapping) else {}
        if not rev:
            continue
        if service_version is None and rev.get("service_version") not in (None, ""):
            service_version = str(rev["service_version"])
        if engine is None and rev.get("engine") not in (None, ""):
            engine = str(rev["engine"])
        if quantization is None and rev.get("quantization") not in (None, ""):
            quantization = str(rev["quantization"])
        if gpu_type is None and rev.get("hardware") not in (None, ""):
            gpu_type = str(rev["hardware"])
        if gpu_count is None:
            gpu_count = _clean_int(
                rev.get("gpu_count") if "gpu_count" in rev else rev.get("num_gpus")
            )
        if (
            gpu_count is None
            and isinstance(rev.get("gpus"), Sequence)
            and not isinstance(rev.get("gpus"), (str, bytes))
        ):
            if len(rev["gpus"]) > 0:
                gpu_count = len(rev["gpus"])

        parallel = (
            rev.get("parallel") if isinstance(rev.get("parallel"), Mapping) else {}
        )
        if gpu_count is None:
            gpu_count = _clean_int(
                parallel.get("gpu_count")
                if "gpu_count" in parallel
                else parallel.get("num_gpus")
            )
        if tp_size is None:
            tp_size = _clean_int(
                parallel.get("tp_size") if "tp_size" in parallel else parallel.get("tp")
            )
        if pp_size is None:
            pp_size = _clean_int(
                parallel.get("pp_size") if "pp_size" in parallel else parallel.get("pp")
            )
        if dp_size is None:
            dp_size = _clean_int(
                parallel.get("dp_size") if "dp_size" in parallel else parallel.get("dp")
            )

        sargs = rev.get("server_args")
        if isinstance(sargs, Mapping):
            for sk, sv in sargs.items():
                if sv is not None and str(sk) not in launch_args:
                    launch_args[str(sk)] = sv

    if gpu_count is not None and gpu_count <= 0:
        gpu_count = None

    return sanitize_json_value(
        redact_secrets(
            {
                "gpu_count": gpu_count,
                "gpu_type": gpu_type,
                "tp_size": tp_size,
                "pp_size": pp_size,
                "dp_size": dp_size,
                "quantization": quantization,
                "engine": engine,
                "service_version": service_version,
                "launch_args": sanitize_sampling_params(launch_args),
            }
        )
    )


def _extract_run_ids_from_records(
    records: Sequence[Mapping[str, Any]]
) -> tuple[str | None, tuple[str, ...], tuple[str, ...]]:
    job_ids: list[str] = []
    run_ids: list[str] = []
    eval_ids: list[str] = []
    for rec in records:
        rev = rec.get("revision") if isinstance(rec.get("revision"), Mapping) else {}
        jid = rec.get("job_id") or rev.get("job_id")
        if jid and str(jid) not in job_ids:
            job_ids.append(str(jid))
        rid = (
            rec.get("run_id")
            or rev.get("run_id")
            or (
                (rec.get("summary") or {}).get("run_id")
                if isinstance(rec.get("summary"), Mapping)
                else None
            )
        )
        if rid and str(rid) not in run_ids:
            run_ids.append(str(rid))
        eid = rec.get("eval_id") or rev.get("eval_id")
        if eid and str(eid) not in eval_ids:
            eval_ids.append(str(eid))
    job_id = (
        job_ids[0] if len(job_ids) == 1 else (",".join(job_ids) if job_ids else None)
    )
    return job_id, tuple(run_ids), tuple(eval_ids)


def load_trend_version_from_path(
    path: str | Path,
    *,
    label: str | None = None,
    version_id: str | None = None,
    submission_id: str | None = None,
    timestamp: str | None = None,
    input_order: int = 0,
    results_dir: str | Path = "results",
    expected_rounds: int | None = None,
) -> TrendVersionInput:
    """Load one result path/directory via ``result.load_results`` into a ``TrendVersionInput``."""
    resolved = resolve_result_source(path, results_dir=results_dir)
    records = load_results(resolved, results_dir=results_dir)

    non_default_labels = [
        str(r["label"]).strip()
        for r in records
        if r.get("label") and str(r["label"]).strip() not in {"", "default"}
    ]
    source_name = resolved.stem if resolved.is_file() else resolved.name
    resolved_label = (
        label
        or (non_default_labels[0] if non_default_labels else None)
        or source_name
        or str(path)
    )

    digest_seed = f"{input_order}:{resolved.resolve()}:{resolved_label}"
    short_digest = hashlib.sha256(digest_seed.encode("utf-8")).hexdigest()[:10]
    resolved_sub_id = submission_id or f"sub_{input_order:03d}_{short_digest}"
    resolved_ver_id = version_id or resolved_sub_id

    job_id, run_ids, eval_ids = _extract_run_ids_from_records(records)
    rec_ts = [
        parsed
        for parsed, _ in (_parse_timestamp(r.get("timestamp")) for r in records)
        if parsed is not None
    ]
    if timestamp is not None:
        _, norm_ts = _parse_timestamp(timestamp)
    elif rec_ts:
        _, norm_ts = _parse_timestamp(min(rec_ts))
    else:
        norm_ts = None

    hardware = _extract_hardware_from_records(records)
    return TrendVersionInput(
        version_label=str(resolved_label),
        version_id=str(resolved_ver_id),
        submission_id=str(resolved_sub_id),
        timestamp=norm_ts,
        input_order=int(input_order),
        source_path=str(path),
        source_name=source_name,
        job_id=job_id,
        run_ids=run_ids,
        eval_ids=eval_ids,
        hardware=hardware,
        records=[dict(r) for r in records],
        expected_rounds=expected_rounds,
    )


def _studio_bench_run_to_v1_record(
    run: Mapping[str, Any],
    session: Mapping[str, Any],
    hardware: Mapping[str, Any],
) -> dict[str, Any]:
    """Convert one Studio ``bench_runs`` row into a schema v1 ``performance`` record."""
    from ai_infra_bench.monitor.compare_engine import (
        _extract_run_conditions,
        _extract_run_metrics,
    )

    cond = _extract_run_conditions(run, session)
    extracted = _extract_run_metrics(run)
    snap = (
        run.get("config_snapshot")
        if isinstance(run.get("config_snapshot"), Mapping)
        else {}
    )
    summary_raw = run.get("summary") if isinstance(run.get("summary"), Mapping) else {}
    norm = cond["norm_conditions"]

    workload: dict[str, Any] = {
        "name": cond.get("workload_name"),
        "mode": cond.get("mode") or "concurrency",
        "dataset": norm.get("dataset", UNKNOWN),
        "input_len": norm.get("input_len", UNKNOWN),
        "output_len": norm.get("output_len", UNKNOWN),
        "random_range_ratio": norm.get("random_range_ratio", UNKNOWN),
        "cache_ratio": norm.get("cache_ratio", UNKNOWN),
        "num_requests": norm.get("num_requests", UNKNOWN),
        "max_concurrency": norm.get("max_concurrency"),
        "request_rate": norm.get("request_rate"),
        "burstiness": norm.get("burstiness", UNKNOWN),
        "seed": norm.get("seed", UNKNOWN),
        "payload_digest": norm.get("payload_digest", UNKNOWN),
        "sampling": cond.get("sampling") or {},
        "override_payload_digest": norm.get("override_payload_digest", UNKNOWN),
        "warmup": norm.get("warmup", UNKNOWN),
        "flush_cache": norm.get("flush_cache", UNKNOWN),
        "goodput_slo_ms": cond.get("goodput_slo_map"),
    }
    if isinstance(snap.get("repeat"), int) and not isinstance(snap.get("repeat"), bool):
        workload["repeat"] = int(snap["repeat"])

    total_req = extracted.get("total_requests")
    succ_req = extracted.get("successful_requests")
    fail_req = extracted.get("failed_requests")
    if fail_req is None and isinstance(total_req, int) and isinstance(succ_req, int):
        fail_req = max(0, total_req - succ_req)

    summary_out: dict[str, Any] = dict(summary_raw)
    summary_out["total_requests"] = total_req
    summary_out["successful_requests"] = succ_req
    summary_out["failed_requests"] = fail_req
    if extracted.get("failure_rate") is not None:
        summary_out["failure_rate"] = round(float(extracted["failure_rate"]), 6)
    if extracted.get("has_goodput"):
        summary_out["request_goodput_rps"] = extracted.get("request_goodput_rps")
        if (
            summary_out.get("request_goodput_rate") is None
            and extracted.get("request_goodput_pct") is not None
        ):
            summary_out["request_goodput_rate"] = round(
                float(extracted["request_goodput_pct"]) / 100.0, 6
            )
    else:
        summary_out["request_goodput_rps"] = None
        summary_out["request_goodput_rate"] = None
    if (
        summary_out.get("global_cache_ratio") is None
        and summary_raw.get("global_cache_ratio_pct") is not None
    ):
        pct = _finite(summary_raw.get("global_cache_ratio_pct"))
        if pct is not None:
            summary_out["global_cache_ratio"] = round(pct / 100.0, 6)

    metrics_out: dict[str, Any] = {}
    for mkey in _PERF_LATENCY_GROUPS:
        block = extracted.get(mkey)
        if isinstance(block, Mapping) and any(v is not None for v in block.values()):
            metrics_out[mkey] = dict(block)

    _, ts_iso = _parse_timestamp(
        run.get("created_at")
        or session.get("started_at")
        or session.get("last_seen_at")
    )
    is_legacy = bool(cond.get("unknown_fields"))
    parallel: dict[str, Any] = {}
    if hardware.get("tp_size") is not None:
        parallel["tp_size"] = hardware["tp_size"]
    if hardware.get("pp_size") is not None:
        parallel["pp_size"] = hardware["pp_size"]
    if hardware.get("dp_size") is not None:
        parallel["dp_size"] = hardware["dp_size"]

    revision = {
        "service_version": hardware.get("service_version") or session.get("revision"),
        "engine": hardware.get("engine"),
        "hardware": hardware.get("gpu_type"),
        "gpu_count": hardware.get("gpu_count"),
        "quantization": hardware.get("quantization"),
        "parallel": parallel,
        "server_args": hardware.get("launch_args") or {},
    }

    return sanitize_json_value(
        {
            "schema_version": SCHEMA_VERSION,
            "aib_version": __version__,
            "service_version": revision["service_version"],
            "timestamp": ts_iso or "1970-01-01T00:00:00Z",
            "label": str(
                session.get("name")
                or run.get("label")
                or session.get("session_id")
                or "default"
            ),
            "kind": "performance",
            "model": cond.get("model") or session.get("model"),
            "revision": revision,
            "workload": workload,
            "round": int(extracted.get("round") or 1),
            "status": str(extracted.get("status") or "ok"),
            "passed": None,
            "summary": summary_out,
            "metrics": metrics_out,
            "legacy": is_legacy,
            "session_id": session.get("session_id"),
            "job_id": run.get("job_id"),
            "run_id": run.get("run_id"),
        }
    )


def _studio_eval_run_to_v1_records(
    ev: Mapping[str, Any],
    session: Mapping[str, Any],
    hardware: Mapping[str, Any],
    *,
    cases_loader: Callable[[str], list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Convert one Studio ``correctness_runs`` row into schema v1 record(s)."""
    from ai_infra_bench.monitor.case_pairing import deduplicate_eval_cases
    from ai_infra_bench.monitor.compare_engine import _extract_dataset_condition_info

    eval_type = str(ev.get("eval_type") or "")
    _, ts_iso = _parse_timestamp(
        ev.get("created_at") or session.get("started_at") or session.get("last_seen_at")
    )
    revision = {
        "service_version": hardware.get("service_version") or session.get("revision"),
        "engine": hardware.get("engine"),
        "hardware": hardware.get("gpu_type"),
        "gpu_count": hardware.get("gpu_count"),
        "quantization": hardware.get("quantization"),
        "parallel": (
            {"tp_size": hardware["tp_size"]}
            if hardware.get("tp_size") is not None
            else {}
        ),
        "server_args": hardware.get("launch_args") or {},
    }
    label = str(session.get("name") or session.get("session_id") or "default")

    if eval_type != "dataset":
        return []

    cinfo = _extract_dataset_condition_info(ev, session)
    conds = cinfo["conditions"]
    ev_summary = ev.get("summary") if isinstance(ev.get("summary"), Mapping) else {}
    ev_snap = (
        ev.get("config_snapshot")
        if isinstance(ev.get("config_snapshot"), Mapping)
        else {}
    )
    summary_rounds = ev_summary.get("rounds")
    raw_entries: list[dict[str, Any]] = []
    if isinstance(summary_rounds, list) and summary_rounds:
        for r_idx, r_obj in enumerate(summary_rounds, start=1):
            if not isinstance(r_obj, Mapping):
                continue
            rnum = int(r_obj.get("round") or r_idx)
            tot = (
                r_obj.get("total_requests")
                if isinstance(r_obj.get("total_requests"), int)
                else r_obj.get("total")
            )
            tot_i = int(tot) if isinstance(tot, int) else None
            corr_i = (
                int(r_obj["correct_count"])
                if isinstance(r_obj.get("correct_count"), int)
                else None
            )
            wrong_i = (
                int(r_obj["wrong_count"])
                if isinstance(r_obj.get("wrong_count"), int)
                else None
            )
            fail_i = (
                int(r_obj["failed_requests"])
                if isinstance(r_obj.get("failed_requests"), int)
                else None
            )
            trunc_i = (
                int(r_obj["truncated_requests"])
                if isinstance(r_obj.get("truncated_requests"), int)
                else None
            )
            c_rate = _finite(r_obj.get("correct_rate"))
            if c_rate is None and tot_i and corr_i is not None:
                c_rate = corr_i / tot_i
            raw_entries.append(
                {
                    "round": rnum,
                    "status": str(r_obj.get("status") or ev.get("status") or "ok"),
                    "total_requests": tot_i,
                    "correct_count": corr_i,
                    "wrong_count": wrong_i,
                    "failed_requests": fail_i,
                    "truncated_requests": trunc_i,
                    "correct_rate": c_rate,
                    "wrong_rate": _finite(r_obj.get("wrong_rate")),
                    "failed_rate": _finite(r_obj.get("failed_rate")),
                    "truncated_rate": _finite(r_obj.get("truncated_rate")),
                }
            )
    else:
        tot_raw = ev_summary.get("total_requests")
        if not isinstance(tot_raw, int):
            tot_raw = ev_summary.get("total_cases")
        tot_i = int(tot_raw) if isinstance(tot_raw, int) else None
        corr_raw = ev_summary.get("correct_count")
        if not isinstance(corr_raw, int):
            corr_raw = ev_summary.get("correct_cases")
        corr_i = int(corr_raw) if isinstance(corr_raw, int) else None
        c_rate = _finite(ev.get("correct_rate"))
        if c_rate is None:
            c_rate = _finite(ev_summary.get("accuracy"))
        if c_rate is None and tot_i and corr_i is not None:
            c_rate = corr_i / tot_i
        raw_entries.append(
            {
                "round": int(ev.get("round") or 1),
                "status": str(ev.get("status") or "ok"),
                "total_requests": tot_i,
                "correct_count": corr_i,
                "wrong_count": (
                    int(ev_summary["wrong_count"])
                    if isinstance(ev_summary.get("wrong_count"), int)
                    else None
                ),
                "failed_requests": (
                    int(ev_summary["failed_requests"])
                    if isinstance(ev_summary.get("failed_requests"), int)
                    else None
                ),
                "truncated_requests": (
                    int(ev_summary["truncated_requests"])
                    if isinstance(ev_summary.get("truncated_requests"), int)
                    else None
                ),
                "correct_rate": c_rate,
                "wrong_rate": _finite(ev.get("wrong_rate")),
                "failed_rate": _finite(ev.get("failed_rate")),
                "truncated_rate": _finite(ev.get("truncated_rate")),
            }
        )

    # Load per-case details if inline or via cases_loader
    raw_cases: list[dict[str, Any]] = []
    if isinstance(ev.get("cases"), list):
        raw_cases = [dict(c) for c in ev["cases"] if isinstance(c, Mapping)]
    elif cases_loader is not None and ev.get("eval_id"):
        raw_cases = [
            dict(c) for c in cases_loader(str(ev["eval_id"])) if isinstance(c, Mapping)
        ]
    if raw_cases:
        raw_cases = deduplicate_eval_cases(raw_cases)

    cases_expected = bool(ev.get("cases_expected") or ev.get("has_cases"))
    cases_file_missing = bool(ev.get("cases_file_missing")) or (
        cases_expected and not raw_cases
    )

    cases_by_round: dict[int, list[dict[str, Any]]] = {}
    for idx, c in enumerate(raw_cases):
        r_num = int(c.get("round") or ev.get("round") or 1)
        sid = str(
            c.get("sample_id")
            or c.get("case_id")
            or c.get("id")
            or f"{cinfo['suite_name']}:{c.get('index', idx)}"
        )
        is_failed = bool(c.get("is_failed") or str(c.get("status") or "") == "failed")
        is_right = bool(
            (c.get("is_right") or str(c.get("status") or "") == "correct")
            and not is_failed
        )
        status_str = "failed" if is_failed else ("correct" if is_right else "wrong")
        cases_by_round.setdefault(r_num, []).append(
            {
                "sample_id": sid,
                "case_id": sid,
                "index": int(c.get("index", idx)),
                "round": r_num,
                "status": status_str,
                "is_right": is_right,
                "is_failed": is_failed,
                "is_truncated": bool(c.get("is_truncated")),
            }
        )

    rep_cand = (
        ev_summary.get("repeat")
        if isinstance(ev_summary.get("repeat"), int)
        else ev_snap.get("repeat")
    )
    exp_rounds = int(rep_cand) if isinstance(rep_cand, int) and rep_cand >= 1 else None
    wl_base: dict[str, Any] = {
        "name": cinfo["suite_name"],
        "dataset": conds["dataset"],
        "dataset_version": conds["dataset_version"],
        "num_shots": conds["num_shots"],
        "num_questions": conds["num_questions"],
        "prompt_template_digest": conds["prompt_template_digest"],
        "sampling": conds["sampling"],
        "seed": conds["seed"],
    }
    if isinstance(exp_rounds, int) and exp_rounds >= 1:
        wl_base["repeat"] = exp_rounds

    out_records: list[dict[str, Any]] = []
    for r_entry in raw_entries:
        r_num = int(r_entry.get("round") or 1)
        tot = r_entry.get("total_requests")
        corr = r_entry.get("correct_count")
        wrong = r_entry.get("wrong_count")
        fail = r_entry.get("failed_requests")
        trunc = r_entry.get("truncated_requests")
        acc = r_entry.get("correct_rate")
        w_rate = r_entry.get("wrong_rate")
        f_rate = r_entry.get("failed_rate")
        t_rate = r_entry.get("truncated_rate")
        if w_rate is None and acc is not None:
            w_rate = round(max(0.0, 1.0 - float(acc) - float(f_rate or 0.0)), 6)

        row_summary = (
            ev.get("summary") if isinstance(ev.get("summary"), Mapping) else {}
        )
        summary = {
            "total_requests": tot,
            "successful_requests": (
                max(0, int(tot) - int(fail or 0)) if isinstance(tot, int) else None
            ),
            "failed_requests": fail,
            "correct_count": corr,
            "wrong_count": wrong,
            "truncated_requests": trunc,
            "accuracy": acc,
            "wrong_rate": w_rate,
            "failed_rate": f_rate if f_rate is not None else 0.0,
            "truncated_rate": t_rate if t_rate is not None else 0.0,
            "output_throughput_tps": _finite(row_summary.get("output_throughput_tps")),
        }

        rec: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "aib_version": __version__,
            "service_version": revision["service_version"],
            "timestamp": ts_iso or "1970-01-01T00:00:00Z",
            "label": label,
            "kind": "eval_dataset",
            "model": cinfo.get("model") or session.get("model"),
            "revision": revision,
            "workload": dict(wl_base),
            "round": r_num,
            "status": str(r_entry.get("status") or "ok"),
            "passed": None,
            "summary": summary,
            "metrics": {},
            "samples": cases_by_round.get(r_num, []),
            "legacy": bool(cinfo.get("is_legacy")),
            "session_id": session.get("session_id"),
            "job_id": ev.get("job_id"),
            "eval_id": ev.get("eval_id"),
        }
        if cases_file_missing:
            rec["_cases_file_missing"] = True
        out_records.append(sanitize_json_value(rec))

    return out_records


def trend_version_from_studio_session(
    session: Mapping[str, Any],
    *,
    job_id: str | None = None,
    cases_loader: Callable[[str], list[dict[str, Any]]] | None = None,
    input_order: int = 0,
    expected_rounds: int | None = None,
) -> TrendVersionInput:
    """Convert a Studio session detail dict into a ``TrendVersionInput``."""
    session_id = str(session.get("session_id") or f"sess_{input_order:03d}")
    version_label = str(session.get("name") or session.get("revision") or session_id)

    srv_info = (
        session.get("server_info")
        if isinstance(session.get("server_info"), Mapping)
        else {}
    )
    hw_info = (
        session.get("hardware_info")
        if isinstance(session.get("hardware_info"), Mapping)
        else {}
    )
    gpus_list = hw_info.get("gpus") if isinstance(hw_info.get("gpus"), Sequence) else ()
    gpu_count = _clean_int(
        hw_info.get("gpu_count")
        if "gpu_count" in hw_info
        else (
            srv_info.get("gpu_count")
            if "gpu_count" in srv_info
            else (len(gpus_list) or None)
        )
    )
    gpu_type = (
        hw_info.get("gpu_type") or hw_info.get("summary") or srv_info.get("gpu_type")
    )
    if gpu_type is None and gpus_list and isinstance(gpus_list[0], Mapping):
        gpu_type = gpus_list[0].get("name")

    explicit_hw = {
        "gpu_count": gpu_count,
        "gpu_type": gpu_type,
        "tp_size": srv_info.get("tp_size") or hw_info.get("tp_size"),
        "pp_size": srv_info.get("pp_size") or hw_info.get("pp_size"),
        "dp_size": srv_info.get("dp_size") or hw_info.get("dp_size"),
        "quantization": srv_info.get("quantization"),
        "engine": srv_info.get("engine"),
        "service_version": session.get("revision") or srv_info.get("version"),
        "launch_args": (
            srv_info.get("server_args")
            if isinstance(srv_info.get("server_args"), Mapping)
            else srv_info.get("launch_args")
        ),
    }

    bench_runs = list(session.get("bench_runs") or [])
    corr_runs = list(session.get("correctness_runs") or [])
    if job_id is not None:
        bench_runs = [r for r in bench_runs if r.get("job_id") == job_id]
        corr_runs = [e for e in corr_runs if e.get("job_id") == job_id]

    run_ids = tuple(str(r["run_id"]) for r in bench_runs if r.get("run_id"))
    eval_ids = tuple(str(e["eval_id"]) for e in corr_runs if e.get("eval_id"))

    # Infer job_id if uniform across runs
    job_ids_seen = {
        str(item["job_id"]) for item in (*bench_runs, *corr_runs) if item.get("job_id")
    }
    resolved_job_id = (
        job_id
        if job_id is not None
        else (next(iter(job_ids_seen)) if len(job_ids_seen) == 1 else None)
    )

    prelim_hw = _extract_hardware_from_records([], explicit=explicit_hw)

    records: list[dict[str, Any]] = []
    for r in bench_runs:
        records.append(_studio_bench_run_to_v1_record(r, session, prelim_hw))
    for ev in corr_runs:
        records.extend(
            _studio_eval_run_to_v1_records(
                ev, session, prelim_hw, cases_loader=cases_loader
            )
        )

    hardware = _extract_hardware_from_records(records, explicit=explicit_hw)

    # Determine timestamp from session or earliest run
    run_ts = [
        parsed
        for parsed, _ in (
            _parse_timestamp(item.get("created_at"))
            for item in (*bench_runs, *corr_runs)
        )
        if parsed is not None
    ]
    sess_ts, sess_iso = _parse_timestamp(
        session.get("started_at") or session.get("last_seen_at")
    )
    if sess_ts is not None:
        ts_iso = sess_iso
    elif run_ts:
        _, ts_iso = _parse_timestamp(min(run_ts))
    else:
        ts_iso = None

    sub_id = f"{session_id}:{resolved_job_id}" if resolved_job_id else session_id

    return TrendVersionInput(
        version_label=version_label,
        version_id=sub_id,
        submission_id=sub_id,
        timestamp=ts_iso,
        input_order=int(input_order),
        session_id=session_id,
        job_id=resolved_job_id,
        run_ids=run_ids,
        eval_ids=eval_ids,
        hardware=hardware,
        records=records,
        expected_rounds=expected_rounds,
        metadata={"job_ids": sorted(job_ids_seen)},
    )


def trend_versions_from_studio_sessions(
    sessions_or_store: Any,
    session_ids: Sequence[str] | None = None,
    *,
    job_ids: Mapping[str, str] | None = None,
    cases_loader: Callable[[str], list[dict[str, Any]]] | None = None,
    expected_rounds: int | None = None,
) -> list[TrendVersionInput]:
    """Convert a sequence of Studio sessions or a ``PlatformStore`` + ``session_ids`` into inputs."""
    resolved_loader = cases_loader
    sessions: list[Mapping[str, Any]] = []

    if hasattr(sessions_or_store, "get_session_detail"):
        if not session_ids:
            raise TrendError("session_ids are required when loading from PlatformStore")
        if resolved_loader is None and hasattr(
            sessions_or_store, "load_all_eval_cases"
        ):
            resolved_loader = sessions_or_store.load_all_eval_cases
        for sid in session_ids:
            detail = sessions_or_store.get_session_detail(sid)
            if detail is None:
                raise TrendError(f"Studio session not found: {sid!r}")
            sessions.append(detail)
    else:
        sessions = list(sessions_or_store)

    out: list[TrendVersionInput] = []
    for idx, sess in enumerate(sessions):
        sid = str(sess.get("session_id") or "")
        jid = job_ids.get(sid) if job_ids else None
        out.append(
            trend_version_from_studio_session(
                sess,
                job_id=jid,
                cases_loader=resolved_loader,
                input_order=idx,
                expected_rounds=expected_rounds,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Entry Normalization & Sorting
# ---------------------------------------------------------------------------


def _coerce_version_entry(
    item: TrendVersionInput | Mapping[str, Any] | str | Path,
    *,
    index: int,
) -> TrendVersionInput:
    if isinstance(item, (str, Path)):
        return load_trend_version_from_path(item, input_order=index)

    if isinstance(item, TrendVersionInput):
        raw_records = [
            (
                dict(r)
                if "schema_version" in r and not r.get("_needs_normalize")
                else normalize_record(
                    r, location=item.source_path or item.version_label, index=r_idx
                )[0]
            )
            for r_idx, r in enumerate(item.records, start=1)
        ]
        hw = _extract_hardware_from_records(raw_records, explicit=item.hardware)
        job_id, r_ids, e_ids = _extract_run_ids_from_records(raw_records)
        rec_ts = [
            parsed
            for parsed, _ in (_parse_timestamp(r.get("timestamp")) for r in raw_records)
            if parsed is not None
        ]
        ts_iso = item.timestamp
        if ts_iso is not None:
            _, ts_iso = _parse_timestamp(ts_iso)
        elif rec_ts:
            _, ts_iso = _parse_timestamp(min(rec_ts))

        sub_id = item.submission_id or item.version_id or f"sub_{index:03d}"
        ver_id = item.version_id or sub_id
        return TrendVersionInput(
            version_label=str(item.version_label),
            version_id=str(ver_id),
            submission_id=str(sub_id),
            timestamp=ts_iso,
            input_order=item.input_order if item.input_order is not None else index,
            source_path=item.source_path,
            source_name=item.source_name,
            session_id=item.session_id,
            job_id=item.job_id or job_id,
            run_ids=tuple(item.run_ids) if item.run_ids else r_ids,
            eval_ids=tuple(item.eval_ids) if item.eval_ids else e_ids,
            hardware=hw,
            records=raw_records,
            expected_rounds=item.expected_rounds,
            metadata=dict(item.metadata),
        )

    if isinstance(item, Mapping):
        if (
            "session_id" in item
            and ("bench_runs" in item or "correctness_runs" in item)
            and "records" not in item
        ):
            return trend_version_from_studio_session(item, input_order=index)
        raw_recs = list(item.get("records") or [])
        norm_recs: list[dict[str, Any]] = []
        for r_idx, r in enumerate(raw_recs, start=1):
            if isinstance(r, Mapping) and "schema_version" in r:
                norm_recs.append(dict(r))
            else:
                norm_recs.extend(
                    normalize_record(
                        r,
                        location=str(
                            item.get("source_path")
                            or item.get("version_label")
                            or f"entry[{index}]"
                        ),
                        index=r_idx,
                    )
                )
        hw = _extract_hardware_from_records(
            norm_recs,
            explicit=(
                item.get("hardware")
                if isinstance(item.get("hardware"), Mapping)
                else None
            ),
        )
        ver_label = str(
            item.get("version_label")
            or item.get("label")
            or item.get("name")
            or item.get("version_id")
            or item.get("submission_id")
            or f"v{index + 1}"
        )
        sub_id = str(
            item.get("submission_id")
            or item.get("version_id")
            or item.get("session_id")
            or f"sub_{index:03d}"
        )
        ver_id = str(item.get("version_id") or sub_id)
        _, ts_iso = _parse_timestamp(item.get("timestamp"))
        if ts_iso is None:
            rec_ts = [
                parsed
                for parsed, _ in (
                    _parse_timestamp(r.get("timestamp")) for r in norm_recs
                )
                if parsed is not None
            ]
            if rec_ts:
                _, ts_iso = _parse_timestamp(min(rec_ts))
        j_id, r_ids, e_ids = _extract_run_ids_from_records(norm_recs)
        return TrendVersionInput(
            version_label=ver_label,
            version_id=ver_id,
            submission_id=sub_id,
            timestamp=ts_iso,
            input_order=(
                int(item["input_order"])
                if item.get("input_order") is not None
                else index
            ),
            source_path=(
                str(item["source_path"])
                if item.get("source_path") is not None
                else None
            ),
            source_name=(
                str(item["source_name"])
                if item.get("source_name") is not None
                else None
            ),
            session_id=(
                str(item["session_id"]) if item.get("session_id") is not None else None
            ),
            job_id=str(item["job_id"]) if item.get("job_id") is not None else j_id,
            run_ids=tuple(str(x) for x in (item.get("run_ids") or r_ids)),
            eval_ids=tuple(str(x) for x in (item.get("eval_ids") or e_ids)),
            hardware=hw,
            records=norm_recs,
            expected_rounds=_clean_int(item.get("expected_rounds")),
            metadata=dict(item.get("metadata") or {}),
        )

    raise TrendError(f"unsupported version entry type: {type(item).__name__}")


def _disambiguate_submissions(
    entries: Sequence[TrendVersionInput],
) -> list[TrendVersionInput]:
    """Guarantee unique ``submission_id`` / ``version_id`` without ever merging entries."""
    seen_subs: dict[str, int] = {}
    label_counts: dict[str, int] = {}
    for e in entries:
        label_counts[e.version_label] = label_counts.get(e.version_label, 0) + 1

    out: list[TrendVersionInput] = []
    for idx, e in enumerate(entries):
        base_sub = e.submission_id or f"sub_{idx:03d}"
        cnt = seen_subs.get(base_sub, 0) + 1
        seen_subs[base_sub] = cnt
        unique_sub = base_sub if cnt == 1 else f"{base_sub}#{cnt}"

        base_ver = e.version_id or unique_sub
        if cnt > 1 and base_ver == base_sub:
            unique_ver = unique_sub
        else:
            unique_ver = base_ver

        dup_label = label_counts.get(e.version_label, 0) > 1
        meta = dict(e.metadata)
        meta["duplicate_label"] = dup_label
        out.append(
            TrendVersionInput(
                version_label=e.version_label,
                version_id=unique_ver,
                submission_id=unique_sub,
                timestamp=e.timestamp,
                input_order=e.input_order if e.input_order is not None else idx,
                source_path=e.source_path,
                source_name=e.source_name,
                session_id=e.session_id,
                job_id=e.job_id,
                run_ids=e.run_ids,
                eval_ids=e.eval_ids,
                hardware=e.hardware,
                records=e.records,
                expected_rounds=e.expected_rounds,
                metadata=meta,
            )
        )
    return out


def _sort_entries(
    entries: Sequence[TrendVersionInput], sort_by: str
) -> list[TrendVersionInput]:
    if sort_by not in VALID_SORT_BY:
        raise TrendError(
            f"invalid sort_by {sort_by!r}; expected one of {sorted(VALID_SORT_BY)}"
        )
    if sort_by == "input_order":
        return sorted(
            entries,
            key=lambda e: (e.input_order if e.input_order is not None else 0),
        )

    def _time_key(e: TrendVersionInput) -> tuple[int, float, int, str]:
        ts_s, _ = _parse_timestamp(e.timestamp)
        return (
            0 if ts_s is not None else 1,
            ts_s if ts_s is not None else 0.0,
            e.input_order if e.input_order is not None else 0,
            e.submission_id or "",
        )

    return sorted(entries, key=_time_key)


def _resolve_baseline(
    entries: Sequence[TrendVersionInput],
    baseline: str | None,
) -> tuple[int | None, str]:
    """Resolve baseline version index in sorted ``entries``."""
    if not entries:
        return None, "none"
    if baseline is None:
        return 0, "first_version"

    target = str(baseline).strip()
    if not target:
        return 0, "first_version"

    # Priority 1: exact unique identifiers (submission_id, version_id, session_id, source_path)
    exact_id_matches: list[int] = []
    for idx, e in enumerate(entries):
        candidates = {
            e.submission_id,
            e.version_id,
            e.session_id,
            e.source_path,
        }
        if e.source_path:
            try:
                candidates.add(str(Path(e.source_path).resolve()))
            except OSError:
                pass
        if target in {c for c in candidates if c}:
            exact_id_matches.append(idx)

    if len(exact_id_matches) == 1:
        return exact_id_matches[0], "explicit"
    if len(exact_id_matches) > 1:
        raise TrendError(
            f"baseline {baseline!r} matched multiple submissions ({len(exact_id_matches)}); "
            "specify a unique submission_id, session_id, or source_path"
        )

    # Priority 2: source_name or version_label
    label_matches = [
        idx
        for idx, e in enumerate(entries)
        if target in {e.version_label, e.source_name}
    ]
    if len(label_matches) == 1:
        return label_matches[0], "explicit"
    if len(label_matches) > 1:
        ids = [entries[i].submission_id or str(i) for i in label_matches]
        raise TrendError(
            f"baseline {baseline!r} is ambiguous across duplicate submissions {ids}; "
            "specify a unique submission_id, session_id, or source_path"
        )

    available = [f"{e.version_label} ({e.submission_id})" for e in entries]
    raise TrendError(f"baseline {baseline!r} not found among versions: {available}")


# ---------------------------------------------------------------------------
# Grouping & Load-Key Formatting
# ---------------------------------------------------------------------------


def _perf_mode(wl: Mapping[str, Any], conds: Mapping[str, Any]) -> str:
    mc = conds.get("max_concurrency")
    rr = conds.get("request_rate")
    if rr is not None and mc is not None:
        return "qps+concurrency"
    if rr is not None:
        return "qps"
    raw_mode = str(wl.get("mode") or "").strip().lower()
    if raw_mode in {"qps", "concurrency", "qps+concurrency"}:
        return raw_mode
    return "concurrency"


def _record_group_descriptor(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Compute strict grouping key and explicit condition metadata for a schema v1 record."""
    kind = str(rec.get("kind") or "performance")
    model = str(rec["model"]) if rec.get("model") not in (None, "") else None
    wl = rec.get("workload") if isinstance(rec.get("workload"), Mapping) else {}
    is_legacy = _is_legacy_or_incomplete_meta(rec)
    conds = _extract_workload_conditions(rec)

    if kind == "performance":
        mode = _perf_mode(wl, conds)
        if is_legacy:
            key_obj = {
                "kind": "performance",
                "legacy": True,
                "model": model,
                "mode": mode,
                "name": wl.get("name"),
                "max_concurrency": wl.get("max_concurrency"),
                "request_rate": _finite(wl.get("request_rate")),
                "seed": conds.get("seed"),
            }
        else:
            key_obj = {
                "kind": "performance",
                "legacy": False,
                "model": model,
                "mode": mode,
                "conditions": conds,
            }
        load_parts = [
            str(wl.get("name") or _workload_display_label("performance", None, wl))
        ]
        load_parts.append(f"mode={mode}")
        if conds.get("max_concurrency") is not None:
            load_parts.append(f"c={conds['max_concurrency']}")
        elif mode == "qps":
            load_parts.append("c=unlimited")
        if conds.get("request_rate") is not None:
            load_parts.append(f"qps={conds['request_rate']:g}")
        if conds.get("seed") not in (None, UNKNOWN):
            load_parts.append(f"seed={conds['seed']}")
        if conds.get("cache_ratio") not in (None, UNKNOWN, 0, 0.0):
            load_parts.append(f"cache={conds['cache_ratio']:g}")
        if conds.get("num_requests") not in (None, UNKNOWN):
            load_parts.append(f"n={conds['num_requests']}")
        if is_legacy:
            load_parts.append("legacy")
        load_key = " · ".join(load_parts)
        cond_meta = {
            **conds,
            "mode": mode,
            "workload_name": wl.get("name"),
            "goodput_slo_ms": wl.get("goodput_slo_ms"),
        }
    elif kind == "eval_dataset":
        if is_legacy:
            key_obj = {
                "kind": "eval_dataset",
                "legacy": True,
                "model": model,
                "dataset": conds.get("dataset"),
                "seed": conds.get("seed"),
            }
        else:
            key_obj = {
                "kind": "eval_dataset",
                "legacy": False,
                "model": model,
                "conditions": conds,
            }
        load_parts = [str(conds.get("dataset") or wl.get("name") or "dataset")]
        if conds.get("dataset_version") not in (None, UNKNOWN):
            load_parts.append(f"ver={conds['dataset_version']}")
        if conds.get("num_questions") not in (None, UNKNOWN):
            load_parts.append(f"n={conds['num_questions']}")
        if conds.get("num_shots") not in (None, UNKNOWN):
            load_parts.append(f"shots={conds['num_shots']}")
        if conds.get("seed") not in (None, UNKNOWN):
            load_parts.append(f"seed={conds['seed']}")
        if is_legacy:
            load_parts.append("legacy")
        load_key = " · ".join(load_parts)
        cond_meta = {
            **conds,
            "mode": "dataset",
            "max_concurrency": wl.get("max_concurrency"),
            "request_rate": None,
        }
    else:
        key_obj = {
            "kind": kind,
            "legacy": is_legacy,
            "model": model,
            "workload_name": wl.get("name"),
            "conditions": conds,
        }
        load_key = str(wl.get("name") or _workload_display_label(kind, None, wl))
        cond_meta = {
            **conds,
            "mode": str(wl.get("mode") or kind),
            "max_concurrency": wl.get("max_concurrency"),
            "request_rate": _finite(wl.get("request_rate")),
        }

    canonical = _canonical_json(key_obj)
    group_id = "grp_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    wl_label = _workload_display_label(kind, model, wl)
    return {
        "group_id": group_id,
        "canonical_key": canonical,
        "kind": kind,
        "model": model,
        "load_key": load_key,
        "workload_label": wl_label,
        "comparable_group": not is_legacy,
        "conditions": sanitize_json_value(cond_meta),
    }


def _compute_group_hardware_diffs(
    entries: Sequence[TrendVersionInput],
) -> list[dict[str, Any]]:
    """Compute hardware/TP/quantization/launch-arg differences across versions."""
    hw_fields: list[tuple[str, Any]] = []
    scalar_keys = (
        "service_version",
        "engine",
        "gpu_type",
        "gpu_count",
        "tp_size",
        "pp_size",
        "dp_size",
        "quantization",
    )
    all_launch_keys: set[str] = set()
    for e in entries:
        largs = e.hardware.get("launch_args")
        if isinstance(largs, Mapping):
            all_launch_keys.update(str(k) for k in largs.keys())

    diffs: list[dict[str, Any]] = []
    for k in scalar_keys:
        vals = [e.hardware.get(k) for e in entries]
        norm_vals = {_canonical_json(v) for v in vals}
        if len(norm_vals) > 1:
            diffs.append(
                {
                    "field": k,
                    "values": [
                        {
                            "version_id": e.version_id,
                            "submission_id": e.submission_id,
                            "version_label": e.version_label,
                            "value": e.hardware.get(k),
                        }
                        for e in entries
                    ],
                }
            )
    for lk in sorted(all_launch_keys):
        vals = [(e.hardware.get("launch_args") or {}).get(lk) for e in entries]
        norm_vals = {_canonical_json(v) for v in vals}
        if len(norm_vals) > 1:
            diffs.append(
                {
                    "field": f"launch_args.{lk}",
                    "values": [
                        {
                            "version_id": e.version_id,
                            "submission_id": e.submission_id,
                            "version_label": e.version_label,
                            "value": (e.hardware.get("launch_args") or {}).get(lk),
                        }
                        for e in entries
                    ],
                }
            )
    _ = hw_fields
    return diffs


# ---------------------------------------------------------------------------
# Cost & GPU Efficiency Helpers
# ---------------------------------------------------------------------------


def compute_gpu_efficiency(
    *,
    output_throughput_tps: float | None,
    gpu_count: int | None,
    gpu_price_per_hour: float | None,
    currency: str | None,
    gpu_count_source: str | None,
) -> dict[str, Any]:
    """Compute per-GPU throughput and cost per 1M output tokens safely."""
    tps = _finite(output_throughput_tps)
    gpus = _clean_int(gpu_count)
    price = _finite(gpu_price_per_hour)

    if gpus is None or gpus <= 0:
        gpus_eff = None
    else:
        gpus_eff = gpus

    if tps is not None and tps > 0 and gpus_eff is not None:
        per_gpu_tps: float | None = _round_opt(tps / float(gpus_eff), 4)
    else:
        per_gpu_tps = None

    if (
        tps is not None
        and tps > 0
        and gpus_eff is not None
        and price is not None
        and price >= 0
    ):
        cost_1m: float | None = _round_opt(
            (float(gpus_eff) * price * 1_000_000.0) / (3600.0 * tps),
            6,
        )
    else:
        cost_1m = None

    resolved_currency = (
        str(currency).strip()
        if currency not in (None, "")
        else ("USD" if price is not None else None)
    )
    return {
        "gpu_count": gpus_eff,
        "gpu_count_source": gpu_count_source if gpus_eff is not None else None,
        "gpu_price_per_hour": price,
        "currency": resolved_currency,
        "throughput_per_gpu_tps": per_gpu_tps,
        "cost_per_1m_output_tokens": cost_1m,
    }


# ---------------------------------------------------------------------------
# Round Completeness, Metrics Extraction & Rule Evaluation
# ---------------------------------------------------------------------------


def _extract_group_point_metrics(
    kind: str,
    records: Sequence[Mapping[str, Any]],
    *,
    stat: str,
) -> tuple[dict[str, Any], dict[str, dict[str, float | None]]]:
    """Aggregate median-of-rounds metrics for one version inside one group."""
    if not records:
        return {}, {}

    if kind == "performance":
        scalar_keys = (
            "output_throughput_tps",
            "input_throughput_tps",
            "total_token_throughput_tps",
            "request_throughput_rps",
            "request_goodput_rps",
            "request_goodput_rate",
            "failure_rate",
            "failed_requests",
            "global_cache_ratio",
        )
        out: dict[str, Any] = {}
        for sk in scalar_keys:
            pairs = [
                (
                    int(r.get("round") or idx),
                    _finite((r.get("summary") or {}).get(sk)),
                )
                for idx, r in enumerate(records, start=1)
            ]
            _, raw_med = summarize_round_values(pairs)
            out[sk] = _round_opt(
                raw_med,
                (
                    6
                    if sk
                    in {"failure_rate", "request_goodput_rate", "global_cache_ratio"}
                    else 4
                ),
            )

        by_stat: dict[str, dict[str, float | None]] = {}
        for mkey in _PERF_LATENCY_GROUPS:
            stat_vals: dict[str, float | None] = {}
            for sname in ("mean", "p50", "p95", "p99"):
                pairs = [
                    (
                        int(r.get("round") or idx),
                        _finite(((r.get("metrics") or {}).get(mkey) or {}).get(sname)),
                    )
                    for idx, r in enumerate(records, start=1)
                ]
                _, raw_med = summarize_round_values(pairs)
                stat_vals[sname] = _round_opt(raw_med, 4)
            by_stat[mkey] = stat_vals
            out[mkey] = stat_vals.get(stat)
        return out, by_stat

    if kind == "eval_dataset":
        out = {}
        for sk in (
            "accuracy",
            "wrong_rate",
            "failed_rate",
            "truncated_rate",
            "failed_requests",
            "output_throughput_tps",
        ):
            pairs = [
                (
                    int(r.get("round") or idx),
                    _finite((r.get("summary") or {}).get(sk)),
                )
                for idx, r in enumerate(records, start=1)
            ]
            _, raw_med = summarize_round_values(pairs)
            out[sk] = _round_opt(raw_med, 6)
        return out, {}

    if kind == "badcase":
        out = {}
        acc_pairs: list[tuple[int, float | None]] = []
        for idx, r in enumerate(records, start=1):
            rnum = int(r.get("round") or idx)
            summ = r.get("summary") if isinstance(r.get("summary"), Mapping) else {}
            acc = _finite(summ.get("accuracy"))
            if acc is None:
                counts = (
                    summ.get("counts")
                    if isinstance(summ.get("counts"), Mapping)
                    else {}
                )
                tot = _finite(counts.get("total_cases") or summ.get("total_cases"))
                passed_c = _finite(
                    counts.get("passed_attempts") or summ.get("passed_attempts")
                )
                if tot and tot > 0 and passed_c is not None:
                    acc = passed_c / tot
            acc_pairs.append((rnum, acc))
        _, raw_acc = summarize_round_values(acc_pairs)
        out["accuracy"] = _round_opt(raw_acc, 6)
        for sk in ("total_cases", "passed_attempts", "failed_attempts"):
            pairs = [
                (
                    int(r.get("round") or idx),
                    _finite((r.get("summary") or {}).get(sk)),
                )
                for idx, r in enumerate(records, start=1)
            ]
            _, raw_med = summarize_round_values(pairs)
            out[sk] = _round_opt(raw_med, 6)
        return out, {}

    return {}, {}


def _check_version_round_completeness(
    records: Sequence[Mapping[str, Any]],
    *,
    required_rounds: int | None,
    group_expected_rounds: int | None,
    allow_different_repeat: bool,
) -> dict[str, Any]:
    """Check round completeness, duplicate rounds, execution status, and case artifacts."""
    if not records:
        return {
            "gap": True,
            "gap_reasons": ["missing records for this workload group"],
            "rounds_present": [],
            "expected_rounds": required_rounds or group_expected_rounds,
            "status": "incomplete",
        }

    raw_rounds = [
        int(r["round"]) if isinstance(r.get("round"), int) and r["round"] >= 1 else idx
        for idx, r in enumerate(records, start=1)
    ]

    declared_repeats: list[int] = []
    for r in records:
        rwl = r.get("workload") if isinstance(r.get("workload"), Mapping) else {}
        rep = rwl.get("repeat") if rwl.get("repeat") is not None else r.get("repeat")
        if isinstance(rep, int) and not isinstance(rep, bool) and rep >= 1:
            declared_repeats.append(rep)

    exp_rounds = required_rounds
    if declared_repeats:
        max_rep = max(declared_repeats)
        exp_rounds = max(exp_rounds or 0, max_rep)
    if not allow_different_repeat and group_expected_rounds is not None:
        exp_rounds = max(exp_rounds or 0, group_expected_rounds)

    cov = analyze_round_coverage(
        (),
        raw_rounds,
        expected_cand_rounds=exp_rounds,
        single_execution=True,
    )

    reasons: list[str] = list(cov.get("reasons") or [])
    for rec in records:
        st = str(rec.get("status") or "ok")
        if st in {"partial", "error", "incomplete"}:
            reasons.append(f"round {rec.get('round', '?')} status={st}")
        if rec.get("_cases_file_missing"):
            reasons.append("dataset per-case artifact missing")
        if rec.get("legacy") or _is_legacy_or_incomplete_meta(rec):
            reasons.append(
                "record lacks full comparability conditions (legacy/incomplete)"
            )

    reasons = list(dict.fromkeys(reasons))
    is_gap = bool(reasons)
    return {
        "gap": is_gap,
        "gap_reasons": reasons,
        "rounds_present": cov.get("candidate_rounds_present")
        or sorted(set(raw_rounds)),
        "expected_rounds": exp_rounds,
        "status": "incomplete" if is_gap else "ok",
    }


def _evaluate_pair_with_compare(
    *,
    kind: str,
    ref_kind: str,
    ref_entry: TrendVersionInput,
    cand_entry: TrendVersionInput,
    ref_records: Sequence[Mapping[str, Any]],
    cand_records: Sequence[Mapping[str, Any]],
    ref_gap_info: Mapping[str, Any],
    cand_gap_info: Mapping[str, Any],
    rules: Mapping[str, float],
    stat: str,
    load_key: str,
    allow_different_repeat: bool,
    required_case_ids: Sequence[str],
    case_statuses_cand: Mapping[str, str],
) -> dict[str, Any]:
    """Compare one reference version against one candidate version using ``compare.compare``."""
    jump_meta: dict[str, Any] = {
        "reference_kind": ref_kind,
        "baseline_version_id": ref_entry.version_id,
        "baseline_submission_id": ref_entry.submission_id,
        "baseline_version_label": ref_entry.version_label,
        "baseline_session_id": ref_entry.session_id,
        "baseline_job_id": ref_entry.job_id,
        "baseline_run_ids": list(ref_entry.run_ids),
        "candidate_version_id": cand_entry.version_id,
        "candidate_submission_id": cand_entry.submission_id,
        "candidate_version_label": cand_entry.version_label,
        "candidate_session_id": cand_entry.session_id,
        "candidate_job_id": cand_entry.job_id,
        "candidate_run_ids": list(cand_entry.run_ids),
        "load_key": load_key,
    }
    if ref_entry.session_id and cand_entry.session_id:
        q_params: dict[str, Any] = {
            "view": "compare",
            "base": ref_entry.session_id,
            "candidate": cand_entry.session_id,
            "workload": load_key,
        }
        if ref_entry.job_id:
            q_params["base_job"] = ref_entry.job_id
        if cand_entry.job_id:
            q_params["cand_job"] = cand_entry.job_id
        if stat != "p95":
            q_params["stat"] = stat
        jump_meta["ui_path"] = "/studio?" + urllib.parse.urlencode(q_params)
    else:
        jump_meta["ui_path"] = None

    incomplete_reasons: list[str] = []
    if ref_gap_info.get("gap"):
        for r in ref_gap_info.get("gap_reasons") or []:
            incomplete_reasons.append(f"reference ({ref_entry.version_label}): {r}")
    if cand_gap_info.get("gap"):
        for r in cand_gap_info.get("gap_reasons") or []:
            incomplete_reasons.append(f"candidate ({cand_entry.version_label}): {r}")

    if not ref_records or not cand_records:
        incomplete_reasons = list(dict.fromkeys(incomplete_reasons))
        return {
            "reference_kind": ref_kind,
            "reference_version_id": ref_entry.version_id,
            "reference_submission_id": ref_entry.submission_id,
            "reference_label": ref_entry.version_label,
            "comparable": False,
            "status": "incomplete",
            "verdict": "incomplete",
            "passed": None,
            "exit_code": 2,
            "incomplete_reasons": incomplete_reasons,
            "deltas": {},
            "rule_results": [],
            "triggered_rules": [],
            "jump": jump_meta,
        }

    # Filter rules applicable to this group's kind so a performance group doesn't
    # fail because max_accuracy_drop_pp is configured for a separate dataset group.
    if kind == "performance":
        group_rules = {k: v for k, v in rules.items() if k != "max_accuracy_drop_pp"}
    elif kind in {"eval_dataset", "badcase"}:
        group_rules = {k: v for k, v in rules.items() if k == "max_accuracy_drop_pp"}
    else:
        group_rules = {}

    # When stat == "p95", compare() evaluates all rules directly.
    # When stat != "p95", let compare() evaluate non-latency rules, and evaluate
    # latency rules at `stat` via evaluate_metric_rule().
    pass_to_compare_rules = dict(group_rules)
    stat_latency_rules: dict[str, tuple[str, float]] = {}
    if kind == "performance" and stat != "p95":
        for rname, mgroup in (
            ("max_ttft_increase_pct", "ttft_ms"),
            ("max_tpot_increase_pct", "tpot_ms"),
            ("max_latency_increase_pct", "latency_ms"),
        ):
            if rname in pass_to_compare_rules:
                stat_latency_rules[rname] = (
                    f"{mgroup}.{stat}",
                    float(pass_to_compare_rules.pop(rname)),
                )

    comp = compare(
        ref_records,
        cand_records,
        rules=pass_to_compare_rules or None,
        baseline_label=ref_entry.version_label,
        candidate_label=cand_entry.version_label,
        allow_different_repeat=allow_different_repeat,
    )

    comp_reasons = list(comp.get("incomparable_reasons") or [])
    incomplete_reasons.extend(comp_reasons)

    rule_results = list(comp.get("rule_results") or [])
    perf_items = comp.get("performance") or []
    ds_items = comp.get("eval_dataset") or []

    # Evaluate non-p95 latency rules if configured
    if stat_latency_rules and perf_items:
        item0 = perf_items[0]
        metrics_map = item0.get("metrics") or {}
        wl_label = item0.get("workload_label")
        for rname, (mkey, limit_val) in stat_latency_rules.items():
            m = metrics_map.get(mkey) or {}
            b_val = _finite(m.get("baseline"))
            c_val = _finite(m.get("candidate"))
            ok, raw_actual = evaluate_metric_rule(
                b_val, c_val, limit=limit_val, mode="pct_increase"
            )
            if ok is None or raw_actual is None:
                reason = (
                    f"missing required metric {mkey} (or zero baseline) "
                    f"for {rname} on {wl_label}"
                )
                incomplete_reasons.append(reason)
                rule_results.append(
                    {
                        "rule": rname,
                        "workload": wl_label,
                        "metric": mkey,
                        "threshold": limit_val,
                        "unit": "%",
                        "actual": None,
                        "passed": None,
                        "reason": reason,
                    }
                )
            else:
                disp_actual = format_rule_actual(raw_actual, limit_val)
                val_str = format_rule_actual_str(raw_actual, limit_val, signed=True)
                lim_str = format_rule_threshold(limit_val)
                reason = (
                    f"change {val_str}% <= +{lim_str}%"
                    if ok
                    else f"change {val_str}% exceeds limit +{lim_str}%"
                )
                rule_results.append(
                    {
                        "rule": rname,
                        "workload": wl_label,
                        "metric": mkey,
                        "threshold": limit_val,
                        "unit": "%",
                        "actual": disp_actual,
                        "passed": ok,
                        "reason": reason,
                    }
                )
    elif stat_latency_rules and not perf_items:
        for rname, (mkey, limit_val) in stat_latency_rules.items():
            reason = (
                f"rule {rname} configured but no comparable performance points exist"
            )
            incomplete_reasons.append(reason)
            rule_results.append(
                {
                    "rule": rname,
                    "workload": None,
                    "metric": mkey,
                    "threshold": limit_val,
                    "unit": "%",
                    "actual": None,
                    "passed": None,
                    "reason": reason,
                }
            )

    # Required case_id gate for eval_dataset / badcase groups
    if kind in {"eval_dataset", "badcase"} and required_case_ids:
        for cid in required_case_ids:
            cstatus = case_statuses_cand.get(cid, "missing")
            if cstatus == "missing":
                reason = (
                    f"required case_id {cid!r} missing in {cand_entry.version_label}"
                )
                incomplete_reasons.append(reason)
                rule_results.append(
                    {
                        "rule": "required_case_id",
                        "workload": load_key,
                        "metric": f"case:{cid}",
                        "threshold": "correct",
                        "unit": "status",
                        "actual": "missing",
                        "passed": None,
                        "reason": reason,
                    }
                )
            elif cstatus == "failed":
                reason = (
                    f"required case_id {cid!r} encountered execution error in "
                    f"{cand_entry.version_label} (status=failed)"
                )
                incomplete_reasons.append(reason)
                rule_results.append(
                    {
                        "rule": "required_case_id",
                        "workload": load_key,
                        "metric": f"case:{cid}",
                        "threshold": "correct",
                        "unit": "status",
                        "actual": "failed",
                        "passed": None,
                        "reason": reason,
                    }
                )
            else:
                ok = cstatus == "correct"
                rule_results.append(
                    {
                        "rule": "required_case_id",
                        "workload": load_key,
                        "metric": f"case:{cid}",
                        "threshold": "correct",
                        "unit": "status",
                        "actual": cstatus,
                        "passed": ok,
                        "reason": (
                            f"required case_id {cid!r} passed"
                            if ok
                            else f"required case_id {cid!r} regressed (status={cstatus})"
                        ),
                    }
                )

    incomplete_reasons = list(dict.fromkeys(incomplete_reasons))

    # Extract concise delta map for display/JSON
    deltas: dict[str, Any] = {}
    if kind == "performance" and perf_items:
        m_map = perf_items[0].get("metrics") or {}
        for mkey in (
            "output_throughput_tps",
            "request_goodput_rps",
            f"ttft_ms.{stat}",
            f"tpot_ms.{stat}",
            f"itl_ms.{stat}",
            f"latency_ms.{stat}",
            "failure_rate",
        ):
            m = m_map.get(mkey)
            if isinstance(m, Mapping):
                out_k = mkey.split(".", 1)[0] if "." in mkey else mkey
                deltas[out_k] = {
                    "baseline": m.get("baseline"),
                    "candidate": m.get("candidate"),
                    "abs_diff": m.get("abs_diff"),
                    "pct_change": m.get("pct_change"),
                    "diff_pp": m.get("diff_pp"),
                    "direction": m.get("direction"),
                }
    elif kind == "eval_dataset" and ds_items:
        m_map = ds_items[0].get("metrics") or {}
        for mkey in ("accuracy", "wrong_rate", "failed_rate", "output_throughput_tps"):
            m = m_map.get(mkey)
            if isinstance(m, Mapping):
                deltas[mkey] = {
                    "baseline": m.get("baseline"),
                    "candidate": m.get("candidate"),
                    "abs_diff": m.get("abs_diff"),
                    "pct_change": m.get("pct_change"),
                    "diff_pp": m.get("diff_pp"),
                    "direction": m.get("direction"),
                }

    triggered = [r for r in rule_results if r.get("passed") is False]
    any_passed = any(r.get("passed") is True for r in rule_results)
    verdict, passed, exit_code = resolve_verdict(
        incomplete_reasons=incomplete_reasons,
        any_rule_failed=bool(triggered),
        any_rule_passed=any_passed,
    )
    status = "incomplete" if verdict == "incomplete" else "ok"

    return {
        "reference_kind": ref_kind,
        "reference_version_id": ref_entry.version_id,
        "reference_submission_id": ref_entry.submission_id,
        "reference_label": ref_entry.version_label,
        "comparable": bool(
            not incomplete_reasons
            and any(
                item.get("comparable")
                for item in (
                    *perf_items,
                    *ds_items,
                    *(comp.get("eval_logits") or []),
                    *(comp.get("badcases") or []),
                )
            )
        ),
        "status": status,
        "verdict": verdict,
        "passed": passed,
        "exit_code": exit_code,
        "incomplete_reasons": incomplete_reasons,
        "deltas": deltas,
        "rule_results": rule_results,
        "triggered_rules": triggered,
        "jump": jump_meta,
    }


# ---------------------------------------------------------------------------
# Case-Level Matrix & Swapped-Regression Detection
# ---------------------------------------------------------------------------


def _extract_case_statuses_for_version(
    records: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, dict[str, Any]], bool]:
    """Extract per-case_id status across rounds for one version.

    Returns ``(case_map, has_any_samples)`` where ``case_map[case_id]`` contains:
    ``status``, ``passed``, ``round_statuses``, ``min_index``.
    """
    per_case_rounds: dict[str, dict[int, str]] = {}
    min_index: dict[str, int] = {}
    has_samples = False

    for rec_idx, rec in enumerate(records):
        r_num = int(rec.get("round") or (rec_idx + 1))
        summary_map = (
            rec.get("summary") if isinstance(rec.get("summary"), Mapping) else {}
        )
        samples = (
            rec.get("samples") or rec.get("cases") or summary_map.get("cases") or []
        )
        if not isinstance(samples, Sequence) or isinstance(samples, (str, bytes)):
            continue
        for s_idx, s in enumerate(samples):
            if not isinstance(s, Mapping):
                continue
            has_samples = True
            cid = str(
                s.get("case_id")
                or s.get("sample_id")
                or s.get("id")
                or f"case:{s.get('index', s_idx)}"
            )
            raw_status = str(s.get("status") or "").lower()
            is_failed = bool(s.get("is_failed")) or raw_status in {
                "failed",
                "error",
                "request_error",
                "checker_error",
            }
            is_right = (
                bool(s.get("is_right"))
                or s.get("passed") is True
                or raw_status in {"correct", "pass", "passed"}
            )
            if is_failed:
                st = "failed"
            elif is_right:
                st = "correct"
            else:
                st = "wrong"

            sr_num = int(s.get("round") or r_num)
            per_case_rounds.setdefault(cid, {})[sr_num] = st
            idx_val = _clean_int(s.get("index"))
            if idx_val is None:
                idx_val = s_idx
            min_index[cid] = min(min_index.get(cid, idx_val), idx_val)

    out: dict[str, dict[str, Any]] = {}
    for cid, round_map in per_case_rounds.items():
        statuses = set(round_map.values())
        if "failed" in statuses:
            agg_st = "failed"
            passed_val: bool | None = None
        elif statuses == {"correct"}:
            agg_st = "correct"
            passed_val = True
        elif statuses == {"wrong"}:
            agg_st = "wrong"
            passed_val = False
        else:
            agg_st = "flaky"
            passed_val = False
        out[cid] = {
            "status": agg_st,
            "passed": passed_val,
            "round_statuses": {str(k): v for k, v in sorted(round_map.items())},
            "min_index": min_index.get(cid, 0),
        }
    return out, has_samples


def _build_case_matrix(
    entries: Sequence[TrendVersionInput],
    records_by_version: Sequence[Sequence[Mapping[str, Any]]],
    point_accuracies: Sequence[float | None],
    *,
    baseline_idx: int | None,
    compare_mode: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build case-level correctness matrix and detect constant-accuracy swaps."""
    per_ver_cases: list[dict[str, dict[str, Any]]] = []
    any_samples = False
    all_case_ids: dict[str, int] = {}

    for recs in records_by_version:
        cmap, has_s = _extract_case_statuses_for_version(recs)
        if has_s:
            any_samples = True
        per_ver_cases.append(cmap)
        for cid, info in cmap.items():
            idx_val = int(info.get("min_index", 0))
            all_case_ids[cid] = min(all_case_ids.get(cid, idx_val), idx_val)

    if not any_samples:
        return [], {
            "coverage_scope": "summary_only",
            "total_cases": 0,
            "regressed_cases": [],
            "improved_cases": [],
            "failed_cases": [],
            "flaky_cases": [],
            "swapped_regressions": [],
        }

    ordered_cids = sorted(all_case_ids.keys(), key=lambda c: (all_case_ids[c], c))
    matrix: list[dict[str, Any]] = []
    regressed_cases_set: list[str] = []
    improved_cases_set: list[str] = []
    failed_cases_set: list[str] = []
    flaky_cases_set: list[str] = []

    for cid in ordered_cids:
        history: list[dict[str, Any]] = []
        for v_idx, e in enumerate(entries):
            info = per_ver_cases[v_idx].get(cid)
            if info is None:
                history.append(
                    {
                        "version_index": v_idx,
                        "version_id": e.version_id,
                        "submission_id": e.submission_id,
                        "version_label": e.version_label,
                        "status": "missing",
                        "passed": None,
                        "round_statuses": {},
                    }
                )
            else:
                history.append(
                    {
                        "version_index": v_idx,
                        "version_id": e.version_id,
                        "submission_id": e.submission_id,
                        "version_label": e.version_label,
                        "status": info["status"],
                        "passed": info["passed"],
                        "round_statuses": info["round_statuses"],
                    }
                )

        reg_vs_base = False
        imp_vs_base = False
        reg_vs_prev = False
        imp_vs_prev = False
        transitions: list[dict[str, Any]] = []

        if baseline_idx is not None and compare_mode in {"fixed_baseline", "both"}:
            b_st = history[baseline_idx]["status"]
            for v_idx, h in enumerate(history):
                if v_idx == baseline_idx:
                    continue
                c_st = h["status"]
                if b_st == "correct" and c_st in {"wrong", "flaky"}:
                    reg_vs_base = True
                    transitions.append(
                        {
                            "reference_kind": "fixed_baseline",
                            "from_version": entries[baseline_idx].version_label,
                            "to_version": entries[v_idx].version_label,
                            "from_status": b_st,
                            "to_status": c_st,
                            "kind": "regressed",
                        }
                    )
                elif b_st in {"wrong", "flaky"} and c_st == "correct":
                    imp_vs_base = True
                    transitions.append(
                        {
                            "reference_kind": "fixed_baseline",
                            "from_version": entries[baseline_idx].version_label,
                            "to_version": entries[v_idx].version_label,
                            "from_status": b_st,
                            "to_status": c_st,
                            "kind": "improved",
                        }
                    )

        if compare_mode in {"adjacent", "both"}:
            for v_idx in range(1, len(history)):
                p_st = history[v_idx - 1]["status"]
                c_st = history[v_idx]["status"]
                if p_st == "correct" and c_st in {"wrong", "flaky"}:
                    reg_vs_prev = True
                    transitions.append(
                        {
                            "reference_kind": "adjacent",
                            "from_version": entries[v_idx - 1].version_label,
                            "to_version": entries[v_idx].version_label,
                            "from_status": p_st,
                            "to_status": c_st,
                            "kind": "regressed",
                        }
                    )
                elif p_st in {"wrong", "flaky"} and c_st == "correct":
                    imp_vs_prev = True
                    transitions.append(
                        {
                            "reference_kind": "adjacent",
                            "from_version": entries[v_idx - 1].version_label,
                            "to_version": entries[v_idx].version_label,
                            "from_status": p_st,
                            "to_status": c_st,
                            "kind": "improved",
                        }
                    )

        if reg_vs_base or reg_vs_prev:
            regressed_cases_set.append(cid)
        if imp_vs_base or imp_vs_prev:
            improved_cases_set.append(cid)
        if any(h["status"] == "failed" for h in history):
            failed_cases_set.append(cid)
        if any(h["status"] == "flaky" for h in history):
            flaky_cases_set.append(cid)

        matrix.append(
            {
                "case_id": cid,
                "history": history,
                "regressed_vs_baseline": reg_vs_base,
                "improved_vs_baseline": imp_vs_base,
                "regressed_vs_prev": reg_vs_prev,
                "improved_vs_prev": imp_vs_prev,
                "transitions": transitions,
            }
        )

    # Detect swapped regressions (constant or non-decreasing aggregate accuracy while cases flip)
    swapped_regressions: list[dict[str, Any]] = []
    pairs_to_check: list[tuple[str, int, int]] = []
    if baseline_idx is not None and compare_mode in {"fixed_baseline", "both"}:
        for v_idx in range(len(entries)):
            if v_idx != baseline_idx:
                pairs_to_check.append(("fixed_baseline", baseline_idx, v_idx))
    if compare_mode in {"adjacent", "both"}:
        for v_idx in range(1, len(entries)):
            pairs_to_check.append(("adjacent", v_idx - 1, v_idx))

    for ref_kind, b_idx, c_idx in pairs_to_check:
        b_map = per_ver_cases[b_idx]
        c_map = per_ver_cases[c_idx]
        if not b_map or not c_map:
            continue
        c2w: list[str] = []
        w2c: list[str] = []
        for cid in ordered_cids:
            bs = b_map.get(cid, {}).get("status")
            cs = c_map.get(cid, {}).get("status")
            if bs == "correct" and cs in {"wrong", "flaky"}:
                c2w.append(cid)
            elif bs in {"wrong", "flaky"} and cs == "correct":
                w2c.append(cid)
        if c2w and w2c:
            b_acc = point_accuracies[b_idx]
            c_acc = point_accuracies[c_idx]
            constant_acc = (
                b_acc is not None and c_acc is not None and abs(c_acc - b_acc) <= 1e-9
            )
            delta_pp = (
                round((c_acc - b_acc) * 100.0, 4)
                if b_acc is not None and c_acc is not None
                else None
            )
            swapped_regressions.append(
                {
                    "reference_kind": ref_kind,
                    "baseline_version_id": entries[b_idx].version_id,
                    "baseline_submission_id": entries[b_idx].submission_id,
                    "baseline_version_label": entries[b_idx].version_label,
                    "candidate_version_id": entries[c_idx].version_id,
                    "candidate_submission_id": entries[c_idx].submission_id,
                    "candidate_version_label": entries[c_idx].version_label,
                    "baseline_accuracy": b_acc,
                    "candidate_accuracy": c_acc,
                    "accuracy_delta_pp": delta_pp,
                    "constant_accuracy": constant_acc,
                    "regressed_case_ids": c2w,
                    "improved_case_ids": w2c,
                    "swapped_count": min(len(c2w), len(w2c)),
                    "note": (
                        "Aggregate accuracy remained constant while case-level pass/fail swapped"
                        if constant_acc
                        else "Case-level pass/fail swapped across versions"
                    ),
                }
            )

    return matrix, {
        "coverage_scope": "per_case",
        "total_cases": len(ordered_cids),
        "regressed_cases": regressed_cases_set,
        "improved_cases": improved_cases_set,
        "failed_cases": failed_cases_set,
        "flaky_cases": flaky_cases_set,
        "swapped_regressions": swapped_regressions,
    }


# ---------------------------------------------------------------------------
# Main Public Aggregation Entry Points
# ---------------------------------------------------------------------------


def build_trend_report(
    versions: Sequence[TrendVersionInput | Mapping[str, Any] | str | Path],
    *,
    baseline: str | None = None,
    sort_by: str = "input_order",
    compare_mode: str = "both",
    stat: str = "p95",
    rules: Mapping[str, float | None] | None = None,
    required_case_ids: Sequence[str] | None = None,
    gpu_price_per_hour: float | None = None,
    currency: str | None = None,
    gpu_count_override: int | None = None,
    required_rounds: int | None = None,
    allow_different_repeat: bool = False,
) -> dict[str, Any]:
    """Build deterministic multi-version trend analysis report for CLI & Studio."""
    if sort_by not in VALID_SORT_BY:
        raise TrendError(
            f"invalid sort_by {sort_by!r}; expected one of {sorted(VALID_SORT_BY)}"
        )
    if compare_mode not in VALID_COMPARE_MODES:
        raise TrendError(
            f"invalid compare_mode {compare_mode!r}; expected one of {sorted(VALID_COMPARE_MODES)}"
        )
    if stat not in VALID_STATS:
        raise TrendError(
            f"invalid stat {stat!r}; expected one of {sorted(VALID_STATS)}"
        )
    if gpu_price_per_hour is not None and float(gpu_price_per_hour) < 0:
        raise TrendError("gpu_price_per_hour must be >= 0")
    if gpu_count_override is not None and int(gpu_count_override) <= 0:
        raise TrendError("gpu_count_override must be > 0")
    if required_rounds is not None and int(required_rounds) <= 0:
        raise TrendError("required_rounds must be > 0")

    if not versions:
        raise TrendError("at least one version input is required")

    coerced = [_coerce_version_entry(v, index=idx) for idx, v in enumerate(versions)]
    disambiguated = _disambiguate_submissions(coerced)
    ordered = _sort_entries(disambiguated, sort_by)

    baseline_idx, baseline_selection = _resolve_baseline(ordered, baseline)

    configured_rules: dict[str, float] = {}
    if rules:
        for k, v in rules.items():
            if v is not None:
                configured_rules[str(k)] = float(v)

    req_case_list = [
        str(c).strip() for c in (required_case_ids or ()) if str(c).strip()
    ]
    req_case_list = list(dict.fromkeys(req_case_list))

    eff_price = _finite(gpu_price_per_hour)
    eff_currency = (
        str(currency).strip()
        if currency not in (None, "")
        else ("USD" if eff_price is not None else None)
    )
    eff_gpu_override = _clean_int(gpu_count_override)

    # Group records across all versions by (kind, model, normalized_load_key)
    groups_meta: dict[str, dict[str, Any]] = {}
    group_records: dict[str, list[list[dict[str, Any]]]] = {}
    group_order: list[str] = []

    for v_idx, entry in enumerate(ordered):
        for rec in entry.records:
            desc = _record_group_descriptor(rec)
            ckey = desc["canonical_key"]
            if ckey not in groups_meta:
                groups_meta[ckey] = desc
                group_records[ckey] = [[] for _ in ordered]
                group_order.append(ckey)
            group_records[ckey][v_idx].append(rec)

    # Build version summary list
    versions_out: list[dict[str, Any]] = []
    for v_idx, entry in enumerate(ordered):
        ts_s, ts_iso = _parse_timestamp(entry.timestamp)
        hw_gpu_count = _clean_int(entry.hardware.get("gpu_count"))
        if eff_gpu_override is not None:
            eff_gpus: int | None = eff_gpu_override
            gpu_src: str | None = "override"
        elif hw_gpu_count is not None and hw_gpu_count > 0:
            eff_gpus = hw_gpu_count
            gpu_src = "hardware"
        else:
            eff_gpus = None
            gpu_src = None

        display_label = (
            f"{entry.version_label} [{entry.submission_id}]"
            if entry.metadata.get("duplicate_label")
            else entry.version_label
        )
        versions_out.append(
            {
                "index": v_idx,
                "version_id": entry.version_id,
                "submission_id": entry.submission_id,
                "version_label": entry.version_label,
                "display_label": display_label,
                "timestamp": ts_iso,
                "sort_timestamp_s": _round_opt(ts_s, 3),
                "input_order": entry.input_order,
                "source_path": entry.source_path,
                "session_id": entry.session_id,
                "job_id": entry.job_id,
                "run_ids": list(entry.run_ids),
                "eval_ids": list(entry.eval_ids),
                "hardware": {
                    **entry.hardware,
                    "effective_gpu_count": eff_gpus,
                    "gpu_count_source": gpu_src,
                },
                "is_baseline": v_idx == baseline_idx,
                "record_count": len(entry.records),
            }
        )

    all_incomplete_reasons: list[str] = []
    all_gaps: list[dict[str, Any]] = []
    all_first_regressions: list[dict[str, Any]] = []
    all_regressed_cases: list[dict[str, Any]] = []
    all_swapped_regressions: list[dict[str, Any]] = []
    any_rule_failed = False
    any_rule_passed = False

    if not group_order:
        all_incomplete_reasons.append(
            "no result records found across provided versions"
        )

    # Deterministic group sort: kind -> model -> load_key
    sorted_group_keys = sorted(
        group_order,
        key=lambda ck: (
            groups_meta[ck]["kind"],
            str(groups_meta[ck].get("model") or ""),
            groups_meta[ck]["load_key"],
        ),
    )

    groups_out: list[dict[str, Any]] = []
    for ckey in sorted_group_keys:
        meta = groups_meta[ckey]
        kind = meta["kind"]
        per_ver_recs = group_records[ckey]

        # Determine group-wide round count expectation (when allow_different_repeat=False)
        round_sets = [
            {
                (
                    int(r["round"])
                    if isinstance(r.get("round"), int) and r["round"] >= 1
                    else idx
                )
                for idx, r in enumerate(recs, start=1)
            }
            for recs in per_ver_recs
            if recs
        ]
        group_exp_rounds = (
            max((max(rs, default=0) for rs in round_sets), default=0) or None
            if (not allow_different_repeat and len(round_sets) > 1)
            else None
        )

        # Evaluate each version's completeness & raw metrics inside this group
        gap_infos: list[dict[str, Any]] = []
        raw_point_metrics: list[dict[str, Any]] = []
        raw_stats_maps: list[dict[str, dict[str, float | None]]] = []
        eff_infos: list[dict[str, Any]] = []

        for v_idx, entry in enumerate(ordered):
            recs = per_ver_recs[v_idx]
            ver_req_rounds = required_rounds or entry.expected_rounds
            ginfo = _check_version_round_completeness(
                recs,
                required_rounds=ver_req_rounds,
                group_expected_rounds=group_exp_rounds,
                allow_different_repeat=allow_different_repeat,
            )
            gap_infos.append(ginfo)
            p_metrics, p_by_stat = _extract_group_point_metrics(kind, recs, stat=stat)
            raw_point_metrics.append(p_metrics)
            raw_stats_maps.append(p_by_stat)

            hw_out = versions_out[v_idx]["hardware"]
            eff = compute_gpu_efficiency(
                output_throughput_tps=p_metrics.get("output_throughput_tps"),
                gpu_count=hw_out.get("effective_gpu_count"),
                gpu_price_per_hour=eff_price,
                currency=eff_currency,
                gpu_count_source=hw_out.get("gpu_count_source"),
            )
            eff_infos.append(eff)

        # Build case matrix for eval_dataset / badcase groups
        point_accuracies = [
            (None if gap_infos[i]["gap"] else raw_point_metrics[i].get("accuracy"))
            for i in range(len(ordered))
        ]
        case_matrix, case_summary = _build_case_matrix(
            ordered,
            per_ver_recs,
            point_accuracies,
            baseline_idx=baseline_idx,
            compare_mode=compare_mode,
        )
        per_ver_case_status: list[dict[str, str]] = [{} for _ in ordered]
        for row in case_matrix:
            cid = row["case_id"]
            for h in row["history"]:
                per_ver_case_status[h["version_index"]][cid] = h["status"]

        # Compare each version vs_baseline and vs_prev using compare.compare
        points_out: list[dict[str, Any]] = []
        group_gaps: list[dict[str, Any]] = []
        group_first_reg: dict[str, Any] | None = None

        for v_idx, entry in enumerate(ordered):
            ginfo = gap_infos[v_idx]
            is_gap = bool(ginfo["gap"])
            recs = per_ver_recs[v_idx]

            vs_baseline: dict[str, Any] | None = None
            vs_prev: dict[str, Any] | None = None

            if (
                compare_mode in {"fixed_baseline", "both"}
                and baseline_idx is not None
                and v_idx != baseline_idx
            ):
                vs_baseline = _evaluate_pair_with_compare(
                    kind=kind,
                    ref_kind="fixed_baseline",
                    ref_entry=ordered[baseline_idx],
                    cand_entry=entry,
                    ref_records=per_ver_recs[baseline_idx],
                    cand_records=recs,
                    ref_gap_info=gap_infos[baseline_idx],
                    cand_gap_info=ginfo,
                    rules=configured_rules,
                    stat=stat,
                    load_key=meta["load_key"],
                    allow_different_repeat=allow_different_repeat,
                    required_case_ids=req_case_list,
                    case_statuses_cand=per_ver_case_status[v_idx],
                )

            if compare_mode in {"adjacent", "both"} and v_idx > 0:
                vs_prev = _evaluate_pair_with_compare(
                    kind=kind,
                    ref_kind="adjacent",
                    ref_entry=ordered[v_idx - 1],
                    cand_entry=entry,
                    ref_records=per_ver_recs[v_idx - 1],
                    cand_records=recs,
                    ref_gap_info=gap_infos[v_idx - 1],
                    cand_gap_info=ginfo,
                    rules=configured_rules,
                    stat=stat,
                    load_key=meta["load_key"],
                    allow_different_repeat=allow_different_repeat,
                    required_case_ids=req_case_list,
                    case_statuses_cand=per_ver_case_status[v_idx],
                )

            # Determine point verdict & collect incomplete / regression events
            active_comps = [c for c in (vs_baseline, vs_prev) if c is not None]
            point_incomplete: list[str] = list(ginfo["gap_reasons"])
            point_triggered: list[dict[str, Any]] = []
            point_any_passed = False

            for comp_obj in active_comps:
                point_incomplete.extend(comp_obj.get("incomplete_reasons") or [])
                if comp_obj.get("triggered_rules"):
                    point_triggered.extend(comp_obj["triggered_rules"])
                if any(
                    r.get("passed") is True
                    for r in (comp_obj.get("rule_results") or [])
                ):
                    point_any_passed = True

            # Wait: for a point whose OWN data is complete while its adjacent prev had a gap,
            # point_verdict still tracks whether its comparisons completed, while `gap`
            # reflects THIS version's own missing/incomplete data so series breaks ONLY at the gap!
            point_incomplete = list(dict.fromkeys(point_incomplete))
            if is_gap:
                all_incomplete_reasons.extend(
                    f"{meta['load_key']} [{entry.version_label}]: {r}"
                    for r in ginfo["gap_reasons"]
                )
                gap_rec = {
                    "group_id": meta["group_id"],
                    "kind": kind,
                    "load_key": meta["load_key"],
                    "version_index": v_idx,
                    "version_id": entry.version_id,
                    "submission_id": entry.submission_id,
                    "version_label": entry.version_label,
                    "reasons": list(ginfo["gap_reasons"]),
                }
                group_gaps.append(
                    {
                        "version_index": v_idx,
                        "version_id": entry.version_id,
                        "submission_id": entry.submission_id,
                        "version_label": entry.version_label,
                        "reasons": list(ginfo["gap_reasons"]),
                    }
                )
                all_gaps.append(gap_rec)
            elif point_incomplete:
                for comp_obj in active_comps:
                    for r in comp_obj.get("incomplete_reasons") or []:
                        all_incomplete_reasons.append(
                            f"{meta['load_key']} [{comp_obj['reference_label']} -> {entry.version_label}]: {r}"
                        )

            if point_triggered:
                any_rule_failed = True
            if point_any_passed:
                any_rule_passed = True

            # Point-level verdict
            if is_gap or (
                not is_gap
                and active_comps
                and all(c["verdict"] == "incomplete" for c in active_comps)
            ):
                p_verdict, p_passed = "incomplete", None
            elif point_triggered:
                p_verdict, p_passed = "fail", False
            elif point_any_passed:
                p_verdict, p_passed = "pass", True
            else:
                p_verdict, p_passed = "observed", None

            # Record first triggered regression (prefer fixed_baseline if both failed at same point)
            if group_first_reg is None and point_triggered:
                chosen_comp = None
                if vs_baseline and vs_baseline.get("triggered_rules"):
                    chosen_comp = vs_baseline
                elif vs_prev and vs_prev.get("triggered_rules"):
                    chosen_comp = vs_prev
                if chosen_comp is not None:
                    group_first_reg = {
                        "group_id": meta["group_id"],
                        "kind": kind,
                        "model": meta["model"],
                        "load_key": meta["load_key"],
                        "workload_label": meta["workload_label"],
                        "version_index": v_idx,
                        **chosen_comp["jump"],
                        "triggered_rules": list(chosen_comp["triggered_rules"]),
                    }
                    all_first_regressions.append(group_first_reg)

            # Mask metrics in `series` and `metrics` when THIS point is a gap
            if is_gap:
                effective_metrics: dict[str, Any] = {
                    k: None for k in raw_point_metrics[v_idx]
                }
                effective_eff = {
                    **eff_infos[v_idx],
                    "throughput_per_gpu_tps": None,
                    "cost_per_1m_output_tokens": None,
                }
            else:
                effective_metrics = dict(raw_point_metrics[v_idx])
                effective_eff = dict(eff_infos[v_idx])

            points_out.append(
                {
                    "version_index": v_idx,
                    "version_id": entry.version_id,
                    "submission_id": entry.submission_id,
                    "version_label": entry.version_label,
                    "display_label": versions_out[v_idx]["display_label"],
                    "timestamp": versions_out[v_idx]["timestamp"],
                    "session_id": entry.session_id,
                    "job_id": entry.job_id,
                    "run_ids": list(entry.run_ids),
                    "eval_ids": list(entry.eval_ids),
                    "is_baseline": v_idx == baseline_idx,
                    "present": bool(recs),
                    "gap": is_gap,
                    "gap_reasons": list(ginfo["gap_reasons"]),
                    "status": "incomplete" if is_gap else "ok",
                    "rounds_present": ginfo["rounds_present"],
                    "expected_rounds": ginfo["expected_rounds"],
                    "metrics": effective_metrics,
                    "metrics_by_stat": {} if is_gap else raw_stats_maps[v_idx],
                    "observed_metrics": dict(raw_point_metrics[v_idx]),
                    "efficiency": effective_eff,
                    "vs_baseline": vs_baseline,
                    "vs_prev": vs_prev,
                    "verdict": p_verdict,
                    "passed": p_passed,
                }
            )

        # Build aligned series arrays (None at gap points!)
        series: dict[str, list[float | None]] = {}
        if kind == "performance":
            for sk in (
                "output_throughput_tps",
                "input_throughput_tps",
                "total_token_throughput_tps",
                "request_throughput_rps",
                "request_goodput_rps",
                "ttft_ms",
                "tpot_ms",
                "itl_ms",
                "latency_ms",
                "failure_rate",
            ):
                series[sk] = [
                    None if p["gap"] else p["metrics"].get(sk) for p in points_out
                ]
            series["throughput_per_gpu_tps"] = [
                None if p["gap"] else p["efficiency"].get("throughput_per_gpu_tps")
                for p in points_out
            ]
            series["cost_per_1m_output_tokens"] = [
                None if p["gap"] else p["efficiency"].get("cost_per_1m_output_tokens")
                for p in points_out
            ]
        elif kind == "eval_dataset":
            for sk in (
                "accuracy",
                "wrong_rate",
                "failed_rate",
                "truncated_rate",
                "output_throughput_tps",
            ):
                series[sk] = [
                    None if p["gap"] else p["metrics"].get(sk) for p in points_out
                ]
            series["throughput_per_gpu_tps"] = [
                None if p["gap"] else p["efficiency"].get("throughput_per_gpu_tps")
                for p in points_out
            ]
            series["cost_per_1m_output_tokens"] = [
                None if p["gap"] else p["efficiency"].get("cost_per_1m_output_tokens")
                for p in points_out
            ]
        else:
            for sk in ("accuracy",):
                series[sk] = [
                    None if p["gap"] else p["metrics"].get(sk) for p in points_out
                ]

        for cid in case_summary.get("regressed_cases") or []:
            all_regressed_cases.append(
                {
                    "group_id": meta["group_id"],
                    "load_key": meta["load_key"],
                    "case_id": cid,
                }
            )
        for sw in case_summary.get("swapped_regressions") or []:
            all_swapped_regressions.append(
                {
                    "group_id": meta["group_id"],
                    "load_key": meta["load_key"],
                    **sw,
                }
            )

        present_entries = [ordered[i] for i, recs in enumerate(per_ver_recs) if recs]
        hw_diffs = _compute_group_hardware_diffs(present_entries or ordered)
        groups_out.append(
            {
                "group_id": meta["group_id"],
                "kind": kind,
                "model": meta["model"],
                "load_key": meta["load_key"],
                "workload_label": meta["workload_label"],
                "comparable_group": meta["comparable_group"],
                "conditions": meta["conditions"],
                "hardware_diffs": hw_diffs,
                "series": series,
                "points": points_out,
                "gaps": group_gaps,
                "first_regression": group_first_reg,
                "case_matrix": case_matrix,
                "case_summary": case_summary,
            }
        )

    # Check if rules were configured for kinds that had NO groups at all
    present_kinds = {g["kind"] for g in groups_out}
    for rname in configured_rules:
        if rname == "max_accuracy_drop_pp":
            if not (present_kinds & {"eval_dataset", "badcase"}):
                all_incomplete_reasons.append(
                    "rule max_accuracy_drop_pp configured but no eval_dataset/badcase groups exist"
                )
        elif "performance" not in present_kinds:
            all_incomplete_reasons.append(
                f"rule {rname} configured but no performance groups exist"
            )

    if req_case_list and not (present_kinds & {"eval_dataset", "badcase"}):
        all_incomplete_reasons.append(
            "required case_id gate configured but no eval_dataset/badcase groups exist"
        )

    # Require at least one comparable comparison point if multiple versions and no rules failed?
    # Single version observation-only is valid (status="ok", verdict="observed", exit_code=0)
    # unless gaps or missing configured rules occurred.
    all_incomplete_reasons = list(dict.fromkeys(all_incomplete_reasons))

    verdict, passed, exit_code = resolve_verdict(
        incomplete_reasons=all_incomplete_reasons,
        any_rule_failed=any_rule_failed,
        any_rule_passed=any_rule_passed,
    )
    overall_status = "incomplete" if verdict == "incomplete" else "ok"

    all_first_regressions.sort(
        key=lambda r: (int(r.get("version_index", 0)), str(r.get("group_id") or ""))
    )
    earliest_reg = all_first_regressions[0] if all_first_regressions else None

    base_entry = ordered[baseline_idx] if baseline_idx is not None else None
    baseline_info = (
        {
            "version_index": baseline_idx,
            "version_id": base_entry.version_id,
            "submission_id": base_entry.submission_id,
            "version_label": base_entry.version_label,
            "session_id": base_entry.session_id,
            "job_id": base_entry.job_id,
            "source_path": base_entry.source_path,
            "selection": baseline_selection,
        }
        if base_entry is not None
        else {"selection": "none"}
    )

    return sanitize_json_value(
        {
            "schema_version": 1,
            "aib_version": __version__,
            "methodology": {
                "aggregation": "median_of_rounds",
                "stat": stat,
                "sort_by": sort_by,
                "compare_mode": compare_mode,
                "note": (
                    "Multi-round values report the median across rounds; "
                    "incompatible workloads, seeds, and concurrency/QPS modes are grouped separately."
                ),
            },
            "baseline": baseline_info,
            "rules": configured_rules,
            "required_case_ids": req_case_list,
            "required_rounds": _clean_int(required_rounds),
            "cost_config": {
                "gpu_price_per_hour": eff_price,
                "currency": eff_currency,
                "gpu_count_override": eff_gpu_override,
            },
            "versions": versions_out,
            "groups": groups_out,
            "gaps": all_gaps,
            "first_regression": earliest_reg,
            "first_regressions": all_first_regressions,
            "regressed_cases": all_regressed_cases,
            "swapped_regressions": all_swapped_regressions,
            "incomparable_reasons": all_incomplete_reasons,
            "status": overall_status,
            "verdict": verdict,
            "passed": passed,
            "exit_code": exit_code,
        }
    )


def summarize_trend(
    versions: Sequence[TrendVersionInput | Mapping[str, Any] | str | Path],
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience entry point shared by Studio and CLI delegating to ``build_trend_report``."""
    return build_trend_report(versions, **kwargs)
