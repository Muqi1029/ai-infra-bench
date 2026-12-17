"""Unified machine-readable JSONL result records and legacy format migration (T04).

Every JSONL line represents one test point for one round with a consistent
outer envelope across ``bench``, ``eval-dataset``, ``eval-logits``, and
``eval-hidden-states``:

    schema_version, aib_version, service_version, timestamp, label, kind,
    model, revision, workload, round, status, passed, summary, metrics

Values are strictly finite JSON numbers (or ``null``) with unit-suffixed keys;
``NaN``, ``Infinity``, raw secrets, and raw request/response bodies are never
written by default.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from ai_infra_bench.utils.req import compute_execution_status, sanitize_sampling_params
from ai_infra_bench.version import __version__

SCHEMA_VERSION = 1
SUPPORTED_SCHEMA_VERSIONS = frozenset({1})
KNOWN_KINDS = frozenset(
    {
        "performance",
        "eval_dataset",
        "eval_logits",
        "eval_hidden_states",
        "badcase",
        "specialty",
        "flaky",
        "stress",
        "replay",
        "soak",
    }
)
UNKNOWN = "unknown"
SUPPORTED_RESULT_SUFFIXES = frozenset({".jsonl", ".json", ".yaml", ".yml"})


class ResultFormatError(ValueError):
    """Raised when a result file or record cannot be parsed or validated."""

    def __init__(self, message: str, *, location: str | None = None) -> None:
        self.location = location
        full = f"{location}: {message}" if location else message
        super().__init__(full)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_text_digest(text: str) -> str:
    """Return a short SHA-256 digest of text without persisting raw bodies."""
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def compute_file_digest(path: str | Path | None) -> str | None:
    """Return a short SHA-256 digest of a local file, or None if unavailable."""
    if not path or str(path) == "-":
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()[:16]


def compute_payload_digest(
    *,
    payload_path: str | Path | None = None,
    prompt: str | None = None,
    dataset: str | None = None,
) -> tuple[str, str | None]:
    """Derive canonical ``(dataset_kind, payload_digest)`` without storing raw request bodies."""
    if payload_path:
        return (
            "payload",
            compute_file_digest(payload_path) or compute_text_digest(str(payload_path)),
        )
    if prompt is not None:
        return ("prompt", compute_text_digest(str(prompt)))
    return (str(dataset or "random"), None)


def compute_override_payload_digest(
    override_payload: Any,
) -> tuple[Dict[str, Any], str | None]:
    """Sanitize override/sampling parameters and return ``(sampling_dict, digest)``."""
    sampling = sanitize_sampling_params(override_payload)
    if not sampling:
        return {}, None
    return sampling, compute_text_digest(json.dumps(sampling, sort_keys=True))


def compute_prompt_template_digest(prompt_template: Any) -> str | None:
    """Return a stable digest for a dataset prompt template without raw text."""
    if not prompt_template:
        return None
    return compute_text_digest(str(prompt_template))


def _sha256_text(text: str) -> str:
    return compute_text_digest(text)


def _sha256_file(path: str | Path | None) -> str | None:
    return compute_file_digest(path)


def _finite_float(value: Any, digits: int | None = None) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return round(num, digits) if digits is not None else num


def sanitize_json_value(value: Any) -> Any:
    """Recursively ensure values are strictly JSON-safe (no NaN/Inf)."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_value(item) for item in value]
    return str(value)


def _build_revision(
    *,
    service_version: str | None = None,
    engine: str | None = None,
    hardware: str | None = None,
    quantization: str | None = None,
    parallel: Mapping[str, Any] | None = None,
    server_args: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    rev: Dict[str, Any] = {
        "service_version": str(service_version) if service_version else None,
        "engine": str(engine) if engine else None,
        "hardware": str(hardware) if hardware else None,
        "quantization": str(quantization) if quantization else None,
        "parallel": sanitize_json_value(dict(parallel or {})),
        "server_args": sanitize_sampling_params(server_args),
    }
    if extra:
        for k, v in extra.items():
            if k not in rev:
                rev[str(k)] = sanitize_json_value(v)
    return rev


def _format_rate_or_none(request_rate: Any) -> float | None:
    if request_rate is None:
        return None
    if isinstance(request_rate, str):
        if request_rate.lower() in {"inf", "infinity", "unlimited"}:
            return None
    val = _finite_float(request_rate, 6)
    return val


# ---------------------------------------------------------------------------
# Record Builders
# ---------------------------------------------------------------------------


def build_performance_result_record(
    *,
    outputs: Sequence[Any],
    duration_s: float,
    args: Any,
    max_concurrency: int | None,
    request_rate: float,
    round_index: int = 1,
    peak_concurrency: int | None = None,
    goodput_thresholds: Mapping[str, float] | None = None,
    warmup_info: Mapping[str, Any] | None = None,
    flush_cache_info: Mapping[str, Any] | None = None,
    workload_name: str | None = None,
    revision: Mapping[str, Any] | None = None,
    timestamp: str | None = None,
) -> Dict[str, Any]:
    """Build a schema v1 JSONL record for one performance benchmark round."""
    from ai_infra_bench.performance.struct import _OutputStats

    ts_iso = timestamp or _utc_now_iso()
    label = str(getattr(args, "label", None) or "default")
    service_version = getattr(args, "service_version", None)
    if not service_version and isinstance(revision, Mapping):
        service_version = revision.get("service_version")

    stats = _OutputStats(
        list(outputs),
        duration_s,
        max_concurrency,
        request_rate,
        label=label,
        ts=ts_iso,
        goodput_thresholds=goodput_thresholds,
        peak_concurrency=peak_concurrency,
    )
    yaml_rec = stats.build_yaml_record()
    yaml_summary = yaml_rec.get("summary") or {}
    yaml_metrics = yaml_rec.get("metrics") or {}

    total_reqs = stats.num_total_requests
    succ_reqs = stats.num_success_requests
    fail_reqs = stats.num_failed_requests
    trunc_reqs = stats.num_truncated_requests
    failure_rate = round(fail_reqs / total_reqs, 6) if total_reqs > 0 else 1.0

    # Derive digest of payload / prompt without storing raw request body.
    payload_path = getattr(args, "payload_path", None) or getattr(
        args, "payload_regex_path", None
    )
    prompt_val = getattr(args, "prompt", None)
    dataset_name = getattr(args, "dataset", None)
    dataset_kind, payload_digest = compute_payload_digest(
        payload_path=payload_path,
        prompt=prompt_val,
        dataset=dataset_name,
    )
    sampling_overrides, override_digest = compute_override_payload_digest(
        getattr(args, "override_payload", None)
    )

    is_qps_mode = (
        _format_rate_or_none(request_rate) is not None and max_concurrency is None
    )
    goodput_slo = (
        {str(k): float(v) for k, v in sorted(goodput_thresholds.items())}
        if goodput_thresholds
        else None
    )

    workload: Dict[str, Any] = {
        "name": workload_name,
        "mode": "qps" if is_qps_mode else "concurrency",
        "dataset": dataset_kind,
        "input_len": (
            int(getattr(args, "input_len"))
            if getattr(args, "input_len", None) is not None
            and dataset_kind in {"random", "sharegpt"}
            else None
        ),
        "output_len": (
            int(getattr(args, "output_len"))
            if getattr(args, "output_len", None) is not None
            else None
        ),
        "random_range_ratio": (
            float(getattr(args, "random_range_ratio", 1.0))
            if dataset_kind == "random"
            else None
        ),
        "cache_ratio": (
            float(getattr(args, "cache_ratio", 0.0))
            if dataset_kind == "random"
            else None
        ),
        "num_requests": int(getattr(args, "num_requests", None) or total_reqs),
        "max_concurrency": (
            int(max_concurrency) if max_concurrency is not None else None
        ),
        "request_rate": _format_rate_or_none(request_rate),
        "burstiness": (
            float(getattr(args, "burstiness", 1.0))
            if _format_rate_or_none(request_rate) is not None
            else None
        ),
        "seed": (
            int(getattr(args, "seed"))
            if getattr(args, "seed", None) is not None
            else None
        ),
        "payload_digest": payload_digest,
        "sampling": sampling_overrides,
        "override_payload_digest": override_digest,
        "warmup": dict(warmup_info) if warmup_info is not None else UNKNOWN,
        "flush_cache": (
            dict(flush_cache_info) if flush_cache_info is not None else UNKNOWN
        ),
        "goodput_slo_ms": goodput_slo,
    }

    summary: Dict[str, Any] = {
        "total_requests": total_reqs,
        "successful_requests": succ_reqs,
        "failed_requests": fail_reqs,
        "truncated_requests": trunc_reqs,
        "failure_rate": failure_rate,
        "duration_s": _finite_float(yaml_summary.get("duration_s") or duration_s, 4),
        "request_throughput_rps": _finite_float(
            yaml_summary.get("request_throughput_rps"), 4
        ),
        "input_throughput_tps": _finite_float(
            yaml_summary.get("input_throughput_tps"), 2
        ),
        "output_throughput_tps": _finite_float(
            yaml_summary.get("output_throughput_tps"), 2
        ),
        "total_token_throughput_tps": _finite_float(
            yaml_summary.get("total_token_throughput_tps"), 2
        ),
        "total_prompt_tokens": yaml_summary.get("total_prompt_tokens", 0),
        "total_completion_tokens": yaml_summary.get("total_completion_tokens", 0),
        "total_reasoning_tokens": yaml_summary.get("total_reasoning_tokens", 0),
        "total_cached_tokens": yaml_summary.get("total_cached_tokens", 0),
        "global_cache_ratio": (
            round(float(yaml_summary["global_cache_ratio_pct"]) / 100.0, 6)
            if yaml_summary.get("global_cache_ratio_pct") is not None
            else None
        ),
        "global_cache_ratio_pct": _finite_float(
            yaml_summary.get("global_cache_ratio_pct"), 2
        ),
        "peak_concurrency": peak_concurrency,
        "request_goodput_rps": (
            _finite_float(yaml_summary.get("request_goodput_rps"), 4)
            if goodput_slo
            else None
        ),
        "request_goodput_rate": (
            round(float(yaml_summary["request_goodput_pct"]) / 100.0, 6)
            if goodput_slo and yaml_summary.get("request_goodput_pct") is not None
            else None
        ),
        "finish_reasons": yaml_rec.get("finish_reasons") or {},
    }

    metrics: Dict[str, Any] = {}
    for metric_key in (
        "ttft_ms",
        "tpot_ms",
        "itl_ms",
        "latency_ms",
        "prompt_tokens",
        "completion_tokens",
        "reasoning_tokens",
        "cached_tokens",
        "cached_token_ratio_pct",
    ):
        stat_block = yaml_metrics.get(metric_key)
        if isinstance(stat_block, Mapping) and stat_block:
            metrics[metric_key] = {
                stat_name: _finite_float(stat_block.get(stat_name), 2)
                for stat_name in ("mean", "p50", "p95", "p99")
            }

    if spec_tokens := yaml_rec.get("spec_tokens"):
        metrics["spec_tokens"] = sanitize_json_value(spec_tokens)

    rev_obj = (
        _build_revision(
            service_version=service_version,
            engine=revision.get("engine"),
            hardware=revision.get("hardware"),
            quantization=revision.get("quantization"),
            parallel=revision.get("parallel"),
            server_args=revision.get("server_args"),
            extra={
                k: v
                for k, v in revision.items()
                if k
                not in {
                    "service_version",
                    "engine",
                    "hardware",
                    "quantization",
                    "parallel",
                    "server_args",
                }
            },
        )
        if isinstance(revision, Mapping)
        else _build_revision(service_version=service_version)
    )

    return sanitize_json_value(
        {
            "schema_version": SCHEMA_VERSION,
            "aib_version": __version__,
            "service_version": rev_obj["service_version"],
            "timestamp": ts_iso,
            "label": label,
            "kind": "performance",
            "model": getattr(args, "model", None),
            "revision": rev_obj,
            "workload": workload,
            "round": int(round_index),
            "status": stats.execution_status,
            "passed": None,
            "summary": summary,
            "metrics": metrics,
            "legacy": False,
        }
    )


def build_eval_dataset_result_records(
    recorded_runs: Sequence[Mapping[str, Any]],
    runtime_args: Any,
    *,
    revision: Mapping[str, Any] | None = None,
    workload_name: str | None = None,
) -> List[Dict[str, Any]]:
    """Build schema v1 JSONL records (one line per dataset × round)."""
    ts_iso = _utc_now_iso()
    label = str(getattr(runtime_args, "label", None) or "default")
    service_version = getattr(runtime_args, "service_version", None)
    if not service_version and isinstance(revision, Mapping):
        service_version = revision.get("service_version")
    rev_obj = (
        _build_revision(
            service_version=service_version,
            engine=revision.get("engine"),
            hardware=revision.get("hardware"),
            quantization=revision.get("quantization"),
            parallel=revision.get("parallel"),
            server_args=revision.get("server_args"),
        )
        if isinstance(revision, Mapping)
        else _build_revision(service_version=service_version)
    )

    dataset_path = getattr(runtime_args, "dataset_path", None)
    dataset_digest = _sha256_file(dataset_path)
    override_sampling = sanitize_sampling_params(
        getattr(runtime_args, "override_payload", None)
    )

    records: List[Dict[str, Any]] = []
    for run_doc in recorded_runs:
        eval_meta = run_doc.get("eval_meta") or {}
        dataset_name = str(
            eval_meta.get("dataset")
            or str(run_doc.get("suite_name") or "dataset").lower().replace(" ", "_")
        )
        default_sampling = sanitize_sampling_params(eval_meta.get("default_payload"))
        merged_sampling = {**default_sampling, **override_sampling}
        merged_sampling.pop("model", None)
        prompt_tpl = eval_meta.get("prompt_template")
        prompt_tpl_digest = _sha256_text(str(prompt_tpl)) if prompt_tpl else None

        round_details = run_doc.get("round_details") or (
            (run_doc.get("summary") or {}).get("rounds") or []
        )
        for r_idx, r_doc in enumerate(round_details, start=1):
            round_num = int(r_doc.get("round") or r_idx)
            total_reqs = int(r_doc.get("total_requests") or 0)
            succ_reqs = int(r_doc.get("successful_requests") or 0)
            fail_reqs = int(r_doc.get("failed_requests") or 0)
            correct_cnt = int(
                r_doc.get("correct_count")
                if r_doc.get("correct_count") is not None
                else round(float(r_doc.get("correct_rate") or 0.0) * total_reqs)
            )
            wrong_cnt = int(
                r_doc.get("wrong_count")
                if r_doc.get("wrong_count") is not None
                else max(0, total_reqs - correct_cnt - fail_reqs)
            )
            trunc_cnt = int(r_doc.get("truncated_requests") or 0)
            status = str(
                r_doc.get("status")
                or compute_execution_status(total_reqs, succ_reqs, fail_reqs)
            )
            accuracy = round(correct_cnt / total_reqs, 6) if total_reqs > 0 else None
            wrong_rate = round(wrong_cnt / total_reqs, 6) if total_reqs > 0 else None
            failed_rate = round(fail_reqs / total_reqs, 6) if total_reqs > 0 else None
            trunc_rate = round(trunc_cnt / total_reqs, 6) if total_reqs > 0 else None

            raw_cases = r_doc.get("cases") or []
            # Persist only stable sample identity & grading status (no raw response bodies).
            samples = [
                {
                    "sample_id": str(
                        c.get("sample_id") or f"{dataset_name}:{c.get('index', idx)}"
                    ),
                    "index": int(c.get("index", idx)),
                    "round": round_num,
                    "status": str(
                        c.get("status")
                        or (
                            "failed"
                            if c.get("is_failed")
                            else ("correct" if c.get("is_right") else "wrong")
                        )
                    ),
                    "is_right": bool(c.get("is_right") and not c.get("is_failed")),
                    "is_failed": bool(c.get("is_failed")),
                    "is_truncated": bool(c.get("is_truncated")),
                    "finish_reason": c.get("finish_reason"),
                    "prompt_tokens": int(c.get("prompt_tokens") or 0),
                    "completion_tokens": int(c.get("completion_tokens") or 0),
                    "reasoning_tokens": int(c.get("reasoning_tokens") or 0),
                }
                for idx, c in enumerate(raw_cases)
            ]

            tok_metrics = r_doc.get("token_usage_numeric") or {}
            workload = {
                "name": workload_name or dataset_name,
                "dataset": dataset_name,
                "dataset_version": dataset_digest,
                "num_shots": (
                    int(eval_meta["num_shots"])
                    if eval_meta.get("num_shots") is not None
                    else getattr(runtime_args, "num_shots", None)
                ),
                "num_questions": int(
                    eval_meta.get("num_questions")
                    or getattr(runtime_args, "num_questions", None)
                    or total_reqs
                ),
                "prompt_template_digest": prompt_tpl_digest,
                "sampling": merged_sampling,
                "max_concurrency": getattr(runtime_args, "max_concurrency", None),
                "seed": getattr(runtime_args, "seed", None),
            }

            summary = {
                "total_requests": total_reqs,
                "successful_requests": succ_reqs,
                "failed_requests": fail_reqs,
                "correct_count": correct_cnt,
                "wrong_count": wrong_cnt,
                "truncated_requests": trunc_cnt,
                "accuracy": accuracy,
                "wrong_rate": wrong_rate,
                "failed_rate": failed_rate,
                "truncated_rate": trunc_rate,
                "duration_s": _finite_float(r_doc.get("duration_s"), 4),
                "output_throughput_tps": _finite_float(r_doc.get("tps"), 2),
            }

            records.append(
                sanitize_json_value(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "aib_version": __version__,
                        "service_version": rev_obj["service_version"],
                        "timestamp": ts_iso,
                        "label": label,
                        "kind": "eval_dataset",
                        "model": getattr(runtime_args, "model", None),
                        "revision": rev_obj,
                        "workload": workload,
                        "round": round_num,
                        "status": status,
                        "passed": None,
                        "summary": summary,
                        "metrics": tok_metrics,
                        "samples": samples,
                        "legacy": False,
                    }
                )
            )
    return records


def build_eval_logits_result_record(
    *,
    args: Any,
    executions: Sequence[Any],
    comparisons: Sequence[Mapping[str, Any]] | None = None,
    passed: bool | None = None,
    status: str = "ok",
    reference_mode: str = "capture",
    model: str | None = None,
    label: str | None = None,
    round_index: int = 1,
    workload_name: str | None = None,
    revision: Mapping[str, Any] | None = None,
    include_captured_tokens: bool = False,
) -> Dict[str, Any]:
    """Build a schema v1 JSONL record for eval-logits (capture or comparison)."""
    ts_iso = _utc_now_iso()
    resolved_label = str(label or getattr(args, "label", None) or "default")
    service_version = getattr(args, "service_version", None)
    if not service_version and isinstance(revision, Mapping):
        service_version = revision.get("service_version")
    rev_obj = (
        _build_revision(
            service_version=service_version,
            engine=revision.get("engine"),
            hardware=revision.get("hardware"),
            quantization=revision.get("quantization"),
            parallel=revision.get("parallel"),
            server_args=revision.get("server_args"),
        )
        if isinstance(revision, Mapping)
        else _build_revision(service_version=service_version)
    )

    first_exec = executions[0] if executions else None
    case_names = [str(ex.name) for ex in executions]
    case_digest_inputs = []
    for ex in executions:
        # Digest canonical payload shape (excluding secrets) for comparability matching.
        safe_pl = dict(ex.payload) if isinstance(ex.payload, Mapping) else {}
        case_digest_inputs.append(
            {
                "name": ex.name,
                "mode": ex.results[0].mode if ex.results else "generate",
                "endpoint": (
                    ex.results[0].endpoint if ex.results else "/v1/chat/completions"
                ),
                "prompt": safe_pl.get("prompt"),
                "messages": safe_pl.get("messages"),
                "max_tokens": safe_pl.get("max_tokens"),
                "temperature": safe_pl.get("temperature"),
            }
        )
    cases_digest = (
        _sha256_text(json.dumps(case_digest_inputs, sort_keys=True, ensure_ascii=False))
        if case_digest_inputs
        else None
    )

    first_payload = (
        first_exec.payload
        if first_exec and isinstance(first_exec.payload, Mapping)
        else {}
    )
    sampling = sanitize_sampling_params(first_payload)
    sampling.pop("model", None)
    tolerances = {
        "rtol": _finite_float(getattr(args, "rtol", 0.0)),
        "atol": _finite_float(getattr(args, "atol", 1e-2)),
        "prob_atol": _finite_float(getattr(args, "prob_atol", None)),
        "kl_tol": _finite_float(getattr(args, "kl_tol", None)),
        "strict_rank": bool(getattr(args, "strict_rank", False)),
    }

    workload = {
        "name": workload_name or "eval_logits",
        "mode": (
            first_exec.results[0].mode
            if first_exec and first_exec.results
            else "generate"
        ),
        "endpoint": (
            first_exec.results[0].endpoint
            if first_exec and first_exec.results
            else "/v1/chat/completions"
        ),
        "case_names": case_names,
        "cases_digest": cases_digest,
        "top_logprobs": int(getattr(args, "top_logprobs", 3)),
        "max_tokens": int(getattr(args, "max_tokens", 1)),
        "seed": getattr(args, "seed", 0),
        "sampling": sampling,
        "reference_mode": reference_mode,
        "tolerances": tolerances,
    }

    summary: Dict[str, Any] = {"total_cases": len(executions)}
    metrics: Dict[str, Any] = {}
    cases_payload: List[Dict[str, Any]] = []

    if comparisons:
        # Aggregate serialized comparisons (single-case or suite).
        comp0 = comparisons[0]
        if "cases" in comp0 and isinstance(comp0["cases"], list):
            flat_cases = comp0["cases"]
        else:
            flat_cases = list(comparisons)
        total_pos = sum(int(c.get("total_positions") or 0) for c in flat_cases)
        matched_pos = sum(int(c.get("matched_positions") or 0) for c in flat_cases)
        passed_cases = sum(1 for c in flat_cases if c.get("passed"))
        non_finite = sum(int(c.get("non_finite_count") or 0) for c in flat_cases)
        max_abs_vals = [
            float(c["max_abs_diff"])
            for c in flat_cases
            if c.get("max_abs_diff") is not None
        ]
        mean_abs_vals = [
            float(c["mean_abs_diff"])
            for c in flat_cases
            if c.get("mean_abs_diff") is not None
        ]
        max_prob_vals = [
            float(c["max_prob_diff"])
            for c in flat_cases
            if c.get("max_prob_diff") is not None
        ]
        max_kl_vals = [
            float(c["max_kl_div"])
            for c in flat_cases
            if c.get("max_kl_div") is not None
        ]
        first_div_positions = [
            int(c["first_divergence_pos"])
            for c in flat_cases
            if c.get("first_divergence_pos") is not None
        ]
        summary.update(
            {
                "passed_cases": passed_cases,
                "total_positions": total_pos,
                "matched_positions": matched_pos,
                "token_match_rate": (
                    round(matched_pos / total_pos, 6) if total_pos > 0 else None
                ),
                "first_divergence_pos": (
                    min(first_div_positions) if first_div_positions else None
                ),
                "non_finite_count": non_finite,
                "max_abs_diff": (
                    _finite_float(max(max_abs_vals), 8) if max_abs_vals else None
                ),
                "mean_abs_diff": (
                    _finite_float(math.fsum(mean_abs_vals) / len(mean_abs_vals), 8)
                    if mean_abs_vals
                    else None
                ),
                "max_prob_diff": (
                    _finite_float(max(max_prob_vals), 8) if max_prob_vals else None
                ),
                "max_kl_div": (
                    _finite_float(max(max_kl_vals), 8) if max_kl_vals else None
                ),
                "tolerances": tolerances,
            }
        )
        metrics = {
            "token_match_rate": summary["token_match_rate"],
            "max_abs_diff": summary["max_abs_diff"],
            "mean_abs_diff": summary["mean_abs_diff"],
            "max_prob_diff": summary["max_prob_diff"],
            "max_kl_div": summary["max_kl_div"],
        }
        for idx, c in enumerate(flat_cases):
            cases_payload.append(
                {
                    "case_name": str(c.get("case_name") or f"case_{idx}"),
                    "passed": c.get("passed"),
                    "total_positions": c.get("total_positions"),
                    "matched_positions": c.get("matched_positions"),
                    "token_match_rate": _finite_float(c.get("token_match_rate"), 6),
                    "first_divergence_pos": c.get("first_divergence_pos"),
                    "max_abs_diff": _finite_float(c.get("max_abs_diff"), 8),
                    "max_prob_diff": _finite_float(c.get("max_prob_diff"), 8),
                    "max_kl_div": _finite_float(c.get("max_kl_div"), 8),
                    "non_finite_count": c.get("non_finite_count", 0),
                }
            )
    else:
        # Single-endpoint capture mode (can be compared offline by compare.py!)
        total_pos = sum(len(ex.results[0].tokens) for ex in executions if ex.results)
        summary["total_positions"] = total_pos
        for ex in executions:
            if not ex.results:
                continue
            res0 = ex.results[0]
            case_obj: Dict[str, Any] = {
                "case_name": ex.name,
                "mode": res0.mode,
                "endpoint": res0.endpoint,
                "finish_reason": res0.finish_reason,
                "total_positions": len(res0.tokens),
                "compare_top_logprobs": bool(ex.compare_top_logprobs),
            }
            if include_captured_tokens:
                case_obj["tokens"] = [
                    {
                        "token": tok.token,
                        **(
                            {"bytes": list(tok.token_bytes)}
                            if tok.token_bytes is not None
                            else {}
                        ),
                        "logprob": _finite_float(tok.logprob, 8),
                        "top_logprobs": [
                            {
                                "token": cand.token,
                                **(
                                    {"bytes": list(cand.token_bytes)}
                                    if cand.token_bytes is not None
                                    else {}
                                ),
                                "logprob": _finite_float(cand.logprob, 8),
                            }
                            for cand in tok.top_logprobs
                        ],
                    }
                    for tok in res0.tokens
                ]
            cases_payload.append(case_obj)

    return sanitize_json_value(
        {
            "schema_version": SCHEMA_VERSION,
            "aib_version": __version__,
            "service_version": rev_obj["service_version"],
            "timestamp": ts_iso,
            "label": resolved_label,
            "kind": "eval_logits",
            "model": model or getattr(args, "model", None),
            "revision": rev_obj,
            "workload": workload,
            "round": int(round_index),
            "status": status,
            "passed": passed,
            "summary": summary,
            "metrics": metrics,
            "cases": cases_payload,
            "legacy": False,
        }
    )


def build_eval_hidden_states_result_record(
    *,
    args: Any,
    serialized_comparisons: Sequence[Mapping[str, Any]] | None = None,
    passed: bool | None = None,
    status: str = "ok",
    label: str | None = None,
    revision: Mapping[str, Any] | None = None,
    reference_mode: str | None = None,
    reference_url: str | None = None,
    reference_version: str | None = None,
    reference_label: str | None = None,
    reference_file_digest: str | None = None,
    reference_record_id: str | None = None,
    target_url: str | None = None,
) -> Dict[str, Any]:
    """Build a schema v1 JSONL record for eval-hidden-states with reference provenance."""
    ts_iso = _utc_now_iso()
    resolved_label = str(label or getattr(args, "label", None) or "default")
    service_version = getattr(args, "service_version", None)
    if not service_version and isinstance(revision, Mapping):
        service_version = revision.get("service_version")
    rev_obj = (
        _build_revision(service_version=service_version, **dict(revision))
        if isinstance(revision, Mapping)
        else _build_revision(service_version=service_version)
    )
    comp = serialized_comparisons[0] if serialized_comparisons else {}
    base_urls = getattr(args, "base_urls", None) or []
    eff_ref_url = (
        reference_url
        or comp.get("reference_url")
        or (str(base_urls[0]) if len(base_urls) >= 2 else None)
    )
    eff_tgt_url = (
        target_url
        or comp.get("target_url")
        or (
            str(base_urls[1])
            if len(base_urls) >= 2
            else (str(base_urls[0]) if len(base_urls) == 1 else None)
        )
    )
    eff_ref_mode = reference_mode or (
        "live"
        if eff_ref_url
        else (
            "ref_file"
            if reference_file_digest
            else ("capture" if passed is None else "unknown")
        )
    )
    workload: Dict[str, Any] = {
        "max_tokens": getattr(args, "max_tokens", 1),
        "reference_mode": eff_ref_mode,
        "tolerances": {
            "rtol": _finite_float(getattr(args, "rtol", 1e-2)),
            "atol": _finite_float(getattr(args, "atol", 1e-2)),
        },
    }
    if eff_ref_url:
        workload["reference_url"] = str(eff_ref_url)
    if eff_tgt_url:
        workload["target_url"] = str(eff_tgt_url)
    if reference_version:
        workload["reference_version"] = str(reference_version)
    if reference_label:
        workload["reference_label"] = str(reference_label)
    if reference_file_digest:
        workload["reference_file_digest"] = str(reference_file_digest)
    if reference_record_id:
        workload["reference_record_id"] = str(reference_record_id)

    return sanitize_json_value(
        {
            "schema_version": SCHEMA_VERSION,
            "aib_version": __version__,
            "service_version": rev_obj["service_version"],
            "timestamp": ts_iso,
            "label": resolved_label,
            "kind": "eval_hidden_states",
            "model": getattr(args, "model", None),
            "revision": rev_obj,
            "workload": workload,
            "round": 1,
            "status": status,
            "passed": passed,
            "summary": {
                "reference_mode": eff_ref_mode,
                "reference_url": eff_ref_url,
                "target_url": eff_tgt_url,
                "shape_match": comp.get("shape_match"),
                "total_values": comp.get("total_values"),
                "differing_values": comp.get("differing_values"),
                "close_ratio": _finite_float(comp.get("close_ratio"), 6),
                "max_abs_diff": _finite_float(comp.get("max_abs_diff"), 8),
                "mean_abs_diff": _finite_float(comp.get("mean_abs_diff"), 8),
                "rmse": _finite_float(comp.get("rmse"), 8),
                "cosine_similarity": _finite_float(comp.get("cosine_similarity"), 8),
            },
            "metrics": {
                "max_abs_diff": _finite_float(comp.get("max_abs_diff"), 8),
                "cosine_similarity": _finite_float(comp.get("cosine_similarity"), 8),
            },
            "legacy": False,
        }
    )


# ---------------------------------------------------------------------------
# Serialization I/O
# ---------------------------------------------------------------------------


def append_result_record(path: str | Path, record: Mapping[str, Any]) -> Path:
    """Append one schema v1 JSON record line to a JSONL file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    safe = sanitize_json_value(record)
    line = json.dumps(safe, ensure_ascii=False, allow_nan=False)
    with out.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
        stream.flush()
    return out


def write_result_records(
    path: str | Path, records: Sequence[Mapping[str, Any]]
) -> Path:
    """Overwrite a JSONL file with schema v1 JSON records."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as stream:
        for record in records:
            safe = sanitize_json_value(record)
            stream.write(json.dumps(safe, ensure_ascii=False, allow_nan=False) + "\n")
    return out


# ---------------------------------------------------------------------------
# Validation & Legacy Format Reading
# ---------------------------------------------------------------------------


def _validate_v1_record(raw: Mapping[str, Any], location: str) -> Dict[str, Any]:
    version = raw.get("schema_version")
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ResultFormatError(
            f"unsupported schema_version {version!r} (supported: {sorted(SUPPORTED_SCHEMA_VERSIONS)})",
            location=location,
        )
    kind = raw.get("kind")
    if kind not in KNOWN_KINDS:
        raise ResultFormatError(
            f"missing or unsupported kind {kind!r} (expected one of {sorted(KNOWN_KINDS)})",
            location=location,
        )
    status = raw.get("status")
    if status not in {"ok", "partial", "error"}:
        raise ResultFormatError(
            f"missing or invalid status {status!r} (expected 'ok', 'partial', or 'error')",
            location=location,
        )
    summary = raw.get("summary")
    metrics = raw.get("metrics")
    if not isinstance(summary, Mapping) or not isinstance(metrics, Mapping):
        raise ResultFormatError(
            "record must contain mapping 'summary' and 'metrics' fields",
            location=location,
        )
    if not summary and not metrics and status != "error":
        raise ResultFormatError(
            "record contains no usable metrics or summary fields",
            location=location,
        )
    workload = raw.get("workload")
    if not isinstance(workload, Mapping):
        raise ResultFormatError(
            "record must contain a mapping 'workload' field",
            location=location,
        )
    revision = raw.get("revision")
    if revision is None:
        rev_obj = _build_revision(service_version=raw.get("service_version"))
    elif isinstance(revision, Mapping):
        rev_obj = _build_revision(
            service_version=revision.get("service_version")
            or raw.get("service_version"),
            engine=revision.get("engine"),
            hardware=revision.get("hardware"),
            quantization=revision.get("quantization"),
            parallel=revision.get("parallel"),
            server_args=revision.get("server_args"),
            extra={
                k: v
                for k, v in revision.items()
                if k
                not in {
                    "service_version",
                    "engine",
                    "hardware",
                    "quantization",
                    "parallel",
                    "server_args",
                }
            },
        )
    else:
        raise ResultFormatError(
            "'revision' must be a mapping or null", location=location
        )

    normalized = dict(raw)
    normalized["revision"] = rev_obj
    normalized["service_version"] = rev_obj["service_version"]
    normalized.setdefault("aib_version", None)
    normalized.setdefault("label", "default")
    normalized.setdefault("model", None)
    normalized["round"] = int(raw.get("round") or 1)
    normalized.setdefault("legacy", False)
    return sanitize_json_value(normalized)


def _convert_legacy_bench_record(
    raw: Mapping[str, Any], location: str, index: int
) -> Dict[str, Any]:
    """Migrate a legacy bench YAML / JSON / JSONL metric record into schema v1."""
    from ai_infra_bench.utils.draw import (
        _convert_structured_yaml_record,
        _normalize_label,
        _normalize_table_title,
        _parse_plot_value,
    )

    label = _normalize_label(raw.get("label") or raw.get("Label"), index)
    timestamp = str(raw.get("timestamp") or "")

    # Extract numeric summary & metrics whether structured YAML or table JSON.
    summary: Dict[str, Any] = {}
    metrics: Dict[str, Any] = {}
    max_concurrency: int | None = None
    request_rate: float | None = None
    peak_concurrency: int | None = None
    goodput_configured = False

    raw_mc = raw.get("max_concurrency")
    if isinstance(raw_mc, (int, float)) and not isinstance(raw_mc, bool):
        max_concurrency = int(raw_mc)
    elif isinstance(raw_mc, str):
        parsed_mc = _parse_plot_value(raw_mc)
        if isinstance(parsed_mc, float):
            max_concurrency = int(parsed_mc)

    raw_rr = raw.get("request_rate")
    request_rate = _format_rate_or_none(raw_rr)
    if request_rate is None and isinstance(raw_rr, str):
        parsed_rr = _parse_plot_value(raw_rr)
        if isinstance(parsed_rr, float):
            request_rate = parsed_rr

    raw_peak = raw.get("peak_concurrency")
    if isinstance(raw_peak, (int, float)) and not isinstance(raw_peak, bool):
        peak_concurrency = int(raw_peak)

    if isinstance(raw.get("summary"), Mapping):
        s_in = raw["summary"]
        for key in (
            "total_requests",
            "successful_requests",
            "failed_requests",
            "truncated_requests",
            "duration_s",
            "request_throughput_rps",
            "input_throughput_tps",
            "output_throughput_tps",
            "total_token_throughput_tps",
            "total_prompt_tokens",
            "total_completion_tokens",
            "total_reasoning_tokens",
            "total_cached_tokens",
            "global_cache_ratio_pct",
            "request_goodput_rps",
            "request_goodput_pct",
        ):
            if key in s_in and s_in[key] is not None:
                val = _finite_float(s_in[key])
                if val is not None:
                    summary[key] = (
                        int(val) if key.endswith(("requests", "tokens")) else val
                    )
        if "request_goodput_rps" in summary:
            goodput_configured = True
            if "request_goodput_pct" in summary:
                summary["request_goodput_rate"] = round(
                    float(summary["request_goodput_pct"]) / 100.0, 6
                )
        if "global_cache_ratio_pct" in summary:
            summary["global_cache_ratio"] = round(
                float(summary["global_cache_ratio_pct"]) / 100.0, 6
            )
        if isinstance(raw.get("metrics"), Mapping):
            for m_key, m_stats in raw["metrics"].items():
                if isinstance(m_stats, Mapping):
                    parsed_stats = {
                        sk: _finite_float(m_stats.get(sk))
                        for sk in ("mean", "p50", "p95", "p99")
                        if m_stats.get(sk) is not None
                    }
                    if parsed_stats:
                        metrics[str(m_key)] = parsed_stats
    else:
        # Legacy table-based JSON/JSONL emitted by handle_outputs().
        converted = _convert_structured_yaml_record(raw)
        summary_name_map = {
            "total requests": ("total_requests", True),
            "successful requests": ("successful_requests", True),
            "failed requests": ("failed_requests", True),
            "duration": ("duration_s", False),
            "request throughput": ("request_throughput_rps", False),
            "mean finished requests per second": ("request_throughput_rps", False),
            "request goodput": ("request_goodput_rps", False),
            "input throughput": ("input_throughput_tps", False),
            "output throughput": ("output_throughput_tps", False),
            "total token throughput": ("total_token_throughput_tps", False),
            "total prompt tokens": ("total_prompt_tokens", True),
            "total completion tokens": ("total_completion_tokens", True),
            "total reasoning tokens": ("total_reasoning_tokens", True),
            "total cached tokens": ("total_cached_tokens", True),
            "global cache ratio": ("global_cache_ratio_pct", False),
        }
        latency_name_map = {
            "ttft": "ttft_ms",
            "tpot(ecl the ttft)": "tpot_ms",
            "tpot": "tpot_ms",
            "itl": "itl_ms",
            "latency": "latency_ms",
            "prompt tokens": "prompt_tokens",
            "completion tokens": "completion_tokens",
            "reasoning tokens": "reasoning_tokens",
            "cached tokens": "cached_tokens",
            "cached token ratio": "cached_token_ratio_pct",
        }
        for title, rows in converted.items():
            if not isinstance(rows, list):
                continue
            norm_title = _normalize_table_title(str(title))
            if norm_title in {"Benchmark Summary", "Benchmark Results"}:
                for row in rows:
                    if not isinstance(row, Mapping):
                        continue
                    m_name = str(row.get("Metric") or "").strip().lower()
                    raw_val = row.get("Value")
                    if m_name == "max concurrency" and max_concurrency is None:
                        p = _parse_plot_value(raw_val)
                        if isinstance(p, float):
                            max_concurrency = int(p)
                        continue
                    if m_name == "request rate" and request_rate is None:
                        p = _parse_plot_value(raw_val)
                        if isinstance(p, float):
                            request_rate = p
                        continue
                    if m_name in summary_name_map:
                        out_key, is_int = summary_name_map[m_name]
                        p = _parse_plot_value(raw_val)
                        if isinstance(p, float):
                            summary[out_key] = int(p) if is_int else p
                            if out_key == "request_goodput_rps":
                                goodput_configured = True
            elif norm_title == "Latency & Token Metrics":
                for row in rows:
                    if not isinstance(row, Mapping):
                        continue
                    m_name = str(row.get("Metric") or "").strip().lower()
                    out_key = latency_name_map.get(m_name)
                    if not out_key:
                        continue
                    stat_block: Dict[str, Any] = {}
                    for col, stat_k in (
                        ("Mean", "mean"),
                        ("P50", "p50"),
                        ("P95", "p95"),
                        ("P99", "p99"),
                    ):
                        if col in row:
                            p = _parse_plot_value(row[col])
                            if isinstance(p, float):
                                stat_block[stat_k] = p
                    if stat_block:
                        metrics[out_key] = stat_block

    if not summary and not metrics:
        raise ResultFormatError(
            "record contains no usable benchmark metrics",
            location=location,
        )

    total_reqs = summary.get("total_requests")
    succ_reqs = summary.get("successful_requests")
    fail_reqs = summary.get("failed_requests")
    if (
        isinstance(total_reqs, int)
        and isinstance(succ_reqs, int)
        and isinstance(fail_reqs, int)
    ):
        status = compute_execution_status(total_reqs, succ_reqs, fail_reqs)
        summary["failure_rate"] = (
            round(fail_reqs / total_reqs, 6) if total_reqs > 0 else 1.0
        )
    elif raw.get("status") in {"ok", "partial", "error"}:
        status = str(raw["status"])
    elif summary.get("output_throughput_tps") is not None or metrics:
        status = "ok"
    else:
        status = "error"

    summary.setdefault("peak_concurrency", peak_concurrency)
    if not goodput_configured:
        summary.setdefault("request_goodput_rps", None)
        summary.setdefault("request_goodput_rate", None)

    is_qps = raw.get("mode") == "qps" or (
        request_rate is not None and max_concurrency is None
    )
    # Mark missing workload conditions explicitly as "unknown" so compare()
    # can display legacy data without falsely certifying comparability.
    workload: Dict[str, Any] = {
        "name": None,
        "mode": "qps" if is_qps else "concurrency",
        "dataset": UNKNOWN,
        "input_len": UNKNOWN,
        "output_len": UNKNOWN,
        "random_range_ratio": UNKNOWN,
        "cache_ratio": UNKNOWN,
        "num_requests": total_reqs if isinstance(total_reqs, int) else UNKNOWN,
        "max_concurrency": max_concurrency,
        "request_rate": request_rate,
        "burstiness": UNKNOWN,
        "seed": UNKNOWN,
        "payload_digest": UNKNOWN,
        "sampling": UNKNOWN,
        "override_payload_digest": UNKNOWN,
        "warmup": (
            dict(raw["warmup"]) if isinstance(raw.get("warmup"), Mapping) else UNKNOWN
        ),
        "flush_cache": (
            dict(raw["flush_cache"])
            if isinstance(raw.get("flush_cache"), Mapping)
            else UNKNOWN
        ),
        "goodput_slo_ms": UNKNOWN if goodput_configured else None,
    }

    return sanitize_json_value(
        {
            "schema_version": SCHEMA_VERSION,
            "aib_version": None,
            "service_version": None,
            "timestamp": timestamp,
            "label": label,
            "kind": "performance",
            "model": raw.get("model"),
            "revision": _build_revision(),
            "workload": workload,
            "round": int(raw.get("round") or 1),
            "status": status,
            "passed": None,
            "summary": summary,
            "metrics": metrics,
            "legacy": True,
        }
    )


def _convert_legacy_eval_dataset_record(
    raw: Mapping[str, Any], location: str
) -> List[Dict[str, Any]]:
    suite_name = str(raw.get("suite_name") or "dataset").lower().replace(" ", "_")
    label = str(raw.get("label") or "default")
    summary_in = raw.get("summary") if isinstance(raw.get("summary"), Mapping) else {}
    rounds_in = summary_in.get("rounds") if isinstance(summary_in, Mapping) else None

    if isinstance(rounds_in, list) and rounds_in:
        out: List[Dict[str, Any]] = []
        for idx, r in enumerate(rounds_in, start=1):
            if not isinstance(r, Mapping):
                continue
            total_reqs = int(r.get("total_requests") or 0)
            succ_reqs = int(r.get("successful_requests") or 0)
            fail_reqs = int(r.get("failed_requests") or 0)
            correct_rate = _finite_float(r.get("correct_rate"), 6)
            wrong_rate = _finite_float(r.get("wrong_rate"), 6)
            failed_rate = _finite_float(r.get("failed_rate"), 6)
            trunc_rate = _finite_float(r.get("truncated_rate"), 6)
            status = str(
                r.get("status")
                or compute_execution_status(total_reqs, succ_reqs, fail_reqs)
            )
            out.append(
                sanitize_json_value(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "aib_version": None,
                        "service_version": None,
                        "timestamp": "",
                        "label": label,
                        "kind": "eval_dataset",
                        "model": raw.get("model"),
                        "revision": _build_revision(),
                        "workload": {
                            "name": suite_name,
                            "dataset": suite_name,
                            "dataset_version": UNKNOWN,
                            "num_shots": UNKNOWN,
                            "num_questions": total_reqs or UNKNOWN,
                            "prompt_template_digest": UNKNOWN,
                            "sampling": UNKNOWN,
                            "max_concurrency": summary_in.get(
                                "max_concurrency", UNKNOWN
                            ),
                            "seed": UNKNOWN,
                        },
                        "round": int(r.get("round") or idx),
                        "status": status,
                        "passed": None,
                        "summary": {
                            "total_requests": total_reqs,
                            "successful_requests": succ_reqs,
                            "failed_requests": fail_reqs,
                            "correct_count": r.get("correct_count"),
                            "wrong_count": r.get("wrong_count"),
                            "truncated_requests": int(r.get("truncated_requests") or 0),
                            "accuracy": correct_rate,
                            "wrong_rate": wrong_rate,
                            "failed_rate": failed_rate,
                            "truncated_rate": trunc_rate,
                            "duration_s": _finite_float(r.get("duration_s"), 4),
                            "output_throughput_tps": _finite_float(r.get("tps"), 2),
                        },
                        "metrics": {},
                        "samples": [],
                        "legacy": True,
                    }
                )
            )
        if out:
            return out

    correct_rate = _finite_float(raw.get("correct_rate"), 6)
    failed_rate = _finite_float(raw.get("failed_rate"), 6)
    if correct_rate is None and failed_rate is None:
        raise ResultFormatError(
            "legacy eval-dataset record has no usable metrics",
            location=location,
        )
    status = str(raw.get("status") or ("partial" if (failed_rate or 0) > 0 else "ok"))
    return [
        sanitize_json_value(
            {
                "schema_version": SCHEMA_VERSION,
                "aib_version": None,
                "service_version": None,
                "timestamp": "",
                "label": label,
                "kind": "eval_dataset",
                "model": raw.get("model"),
                "revision": _build_revision(),
                "workload": {
                    "name": suite_name,
                    "dataset": suite_name,
                    "dataset_version": UNKNOWN,
                    "num_shots": UNKNOWN,
                    "num_questions": UNKNOWN,
                    "prompt_template_digest": UNKNOWN,
                    "sampling": UNKNOWN,
                    "max_concurrency": UNKNOWN,
                    "seed": UNKNOWN,
                },
                "round": 1,
                "status": status,
                "passed": None,
                "summary": {
                    "accuracy": correct_rate,
                    "wrong_rate": _finite_float(raw.get("wrong_rate"), 6),
                    "failed_rate": failed_rate,
                    "truncated_rate": _finite_float(raw.get("truncated_rate"), 6),
                },
                "metrics": {},
                "samples": [],
                "legacy": True,
            }
        )
    ]


def _convert_legacy_logits_record(
    raw: Mapping[str, Any], location: str
) -> Dict[str, Any]:
    return sanitize_json_value(
        {
            "schema_version": SCHEMA_VERSION,
            "aib_version": None,
            "service_version": None,
            "timestamp": "",
            "label": str(raw.get("label") or raw.get("target_url") or "default"),
            "kind": "eval_logits",
            "model": raw.get("model"),
            "revision": _build_revision(),
            "workload": {
                "name": str(raw.get("case_name") or "eval_logits"),
                "mode": str(raw.get("mode") or UNKNOWN),
                "endpoint": UNKNOWN,
                "case_names": (
                    [
                        str(c.get("case_name"))
                        for c in raw.get("cases", [])
                        if isinstance(c, Mapping)
                    ]
                    if isinstance(raw.get("cases"), list)
                    else [str(raw.get("case_name") or "default")]
                ),
                "cases_digest": UNKNOWN,
                "top_logprobs": UNKNOWN,
                "max_tokens": UNKNOWN,
                "seed": UNKNOWN,
                "sampling": UNKNOWN,
                "reference_mode": "legacy_comparison",
                "tolerances": {
                    "rtol": _finite_float(raw.get("rtol")),
                    "atol": _finite_float(raw.get("atol")),
                    "prob_atol": _finite_float(raw.get("prob_atol")),
                    "kl_tol": _finite_float(raw.get("kl_tol")),
                    "strict_rank": bool(raw.get("strict_rank", False)),
                },
            },
            "round": 1,
            "status": "ok",
            "passed": raw.get("passed"),
            "summary": {
                "total_positions": raw.get("total_positions"),
                "matched_positions": raw.get("matched_positions"),
                "token_match_rate": _finite_float(raw.get("token_match_rate"), 6),
                "first_divergence_pos": raw.get("first_divergence_pos"),
                "non_finite_count": raw.get("non_finite_count", 0),
                "max_abs_diff": _finite_float(raw.get("max_abs_diff"), 8),
                "mean_abs_diff": _finite_float(raw.get("mean_abs_diff"), 8),
                "max_prob_diff": _finite_float(raw.get("max_prob_diff"), 8),
                "max_kl_div": _finite_float(raw.get("max_kl_div"), 8),
                "tolerances": {
                    "rtol": _finite_float(raw.get("rtol")),
                    "atol": _finite_float(raw.get("atol")),
                    "prob_atol": _finite_float(raw.get("prob_atol")),
                    "kl_tol": _finite_float(raw.get("kl_tol")),
                },
            },
            "metrics": {
                "token_match_rate": _finite_float(raw.get("token_match_rate"), 6),
                "max_abs_diff": _finite_float(raw.get("max_abs_diff"), 8),
            },
            "cases": raw.get("cases") if isinstance(raw.get("cases"), list) else [],
            "legacy": True,
        }
    )


def build_badcase_result_record(
    *,
    badcase_outcome: Mapping[str, Any],
    workload_name: str = "badcases",
    model: str | None = None,
    label: str = "default",
    max_concurrency: int = 1,
    required_priorities: Sequence[str] = ("P0",),
    required_case_ids: Sequence[str] = (),
    suite_digest: str | None = None,
    revision: Mapping[str, Any] | None = None,
    timestamp: str | None = None,
) -> Dict[str, Any]:
    """Build a schema v1 JSONL summary record for custom badcase regression runs."""
    ts_iso = timestamp or _utc_now_iso()
    service_version = (
        revision.get("service_version") if isinstance(revision, Mapping) else None
    )
    rev_obj = (
        _build_revision(
            service_version=service_version,
            engine=revision.get("engine"),
            hardware=revision.get("hardware"),
            quantization=revision.get("quantization"),
            parallel=revision.get("parallel"),
            server_args=revision.get("server_args"),
        )
        if isinstance(revision, Mapping)
        else _build_revision(service_version=service_version)
    )
    counts = dict(badcase_outcome.get("counts") or {})
    cases = list(badcase_outcome.get("cases") or [])
    round_num = int(badcase_outcome.get("round") or 1)
    rounds = int(badcase_outcome.get("rounds") or 1)
    workload: Dict[str, Any] = {
        "name": workload_name,
        "suite_digest": suite_digest or badcase_outcome.get("expected_digest"),
        "required_priorities": list(required_priorities),
        "required_case_ids": list(required_case_ids),
        "case_ids": [str(c.get("case_id")) for c in cases if c.get("case_id")],
        "max_concurrency": int(max_concurrency),
        "repeat": rounds,
    }
    summary: Dict[str, Any] = {
        "run_id": badcase_outcome.get("run_id"),
        "total_cases": counts.get("total_cases", len(cases)),
        "total_attempts": counts.get("total_attempts", 0),
        "passed_attempts": counts.get("passed_attempts", 0),
        "failed_attempts": counts.get("failed_attempts", 0),
        "request_errors": counts.get("request_errors", 0),
        "checker_errors": counts.get("checker_errors", 0),
        "unverifiable_attempts": counts.get("unverifiable_attempts", 0),
        "observed_only_attempts": counts.get("observed_only_attempts", 0),
        "skipped_turns": counts.get("skipped_turns", 0),
        "required_passed": badcase_outcome.get("required_passed"),
        "counts": counts,
        "details_path": badcase_outcome.get("details_path"),
        "details_digest": badcase_outcome.get("details_digest"),
        "expected_path": badcase_outcome.get("expected_path"),
        "expected_digest": badcase_outcome.get("expected_digest"),
        "cases": cases,
    }
    metrics: Dict[str, Any] = {
        "total_cases": counts.get("total_cases", len(cases)),
        "passed_attempts": counts.get("passed_attempts", 0),
        "failed_attempts": counts.get("failed_attempts", 0),
    }
    return sanitize_json_value(
        {
            "schema_version": SCHEMA_VERSION,
            "aib_version": __version__,
            "service_version": rev_obj["service_version"],
            "timestamp": ts_iso,
            "label": str(label or "default"),
            "kind": "badcase",
            "model": model,
            "revision": rev_obj,
            "workload": workload,
            "round": round_num,
            "status": str(badcase_outcome.get("status") or "ok"),
            "passed": badcase_outcome.get("passed"),
            "summary": summary,
            "metrics": metrics,
            "legacy": False,
        }
    )


def build_specialty_result_record(
    *,
    specialty_outcome: Mapping[str, Any],
    workload_name: str = "specialty",
    model: str | None = None,
    label: str = "default",
    round_num: int = 1,
    revision: Optional[Mapping[str, Any]] = None,
    service_version: str | None = None,
    timestamp: str | None = None,
) -> Dict[str, Any]:
    """Build a schema v1 record for ``kind == 'specialty'``."""
    ts_iso = timestamp or _utc_now_iso()
    rev_obj = (
        dict(revision)
        if isinstance(revision, Mapping)
        else _build_revision(service_version=service_version)
    )
    groups = list(specialty_outcome.get("groups") or [])
    counts = dict(specialty_outcome.get("counts") or {})
    return sanitize_json_value(
        {
            "schema_version": SCHEMA_VERSION,
            "aib_version": __version__,
            "service_version": rev_obj["service_version"],
            "timestamp": ts_iso,
            "label": str(label or "default"),
            "kind": "specialty",
            "model": model,
            "revision": rev_obj,
            "workload": {
                "name": workload_name,
                "groups": groups,
            },
            "round": int(round_num),
            "status": str(specialty_outcome.get("status") or "ok"),
            "passed": specialty_outcome.get("passed"),
            "summary": {
                "run_id": specialty_outcome.get("run_id"),
                "groups": groups,
                "counts": counts,
                "details_path": specialty_outcome.get("details_path"),
                "expected_path": specialty_outcome.get("expected_path"),
            },
            "metrics": counts,
            "legacy": False,
        }
    )


def build_flaky_result_record(
    *,
    flaky_outcome: Mapping[str, Any],
    workload_name: str = "flaky",
    model: str | None = None,
    label: str = "default",
    round_num: int = 1,
    revision: Optional[Mapping[str, Any]] = None,
    service_version: str | None = None,
    timestamp: str | None = None,
) -> Dict[str, Any]:
    """Build a schema v1 record for ``kind == 'flaky'``."""
    ts_iso = timestamp or _utc_now_iso()
    rev_obj = (
        dict(revision)
        if isinstance(revision, Mapping)
        else _build_revision(service_version=service_version)
    )
    return sanitize_json_value(
        {
            "schema_version": SCHEMA_VERSION,
            "aib_version": __version__,
            "service_version": rev_obj["service_version"],
            "timestamp": ts_iso,
            "label": str(label or "default"),
            "kind": "flaky",
            "model": model,
            "revision": rev_obj,
            "workload": {
                "name": workload_name,
                "concurrency_levels": list(
                    flaky_outcome.get("concurrency_levels") or []
                ),
            },
            "round": int(round_num),
            "status": str(flaky_outcome.get("status") or "ok"),
            "passed": flaky_outcome.get("passed"),
            "summary": dict(flaky_outcome),
            "metrics": dict(
                flaky_outcome.get("counts") or flaky_outcome.get("denominators") or {}
            ),
            "legacy": False,
        }
    )


def build_stress_result_record(
    *,
    stress_outcome: Mapping[str, Any],
    workload_name: str = "stress",
    model: str | None = None,
    label: str = "default",
    round_num: int = 1,
    revision: Optional[Mapping[str, Any]] = None,
    service_version: str | None = None,
    timestamp: str | None = None,
) -> Dict[str, Any]:
    """Build a schema v1 record for ``kind == 'stress'``."""
    ts_iso = timestamp or _utc_now_iso()
    rev_obj = (
        dict(revision)
        if isinstance(revision, Mapping)
        else _build_revision(service_version=service_version)
    )
    counters = dict(stress_outcome.get("counters") or {})
    bg_metrics = dict(stress_outcome.get("background_metrics") or {})
    probe_metrics = dict(stress_outcome.get("probe_metrics") or {})
    fault_counts = dict(probe_metrics.get("fault_counts") or {})
    return sanitize_json_value(
        {
            "schema_version": SCHEMA_VERSION,
            "aib_version": __version__,
            "service_version": rev_obj["service_version"],
            "timestamp": ts_iso,
            "label": str(label or "default"),
            "kind": "stress",
            "model": model,
            "revision": rev_obj,
            "workload": {
                "name": workload_name,
                "tiers": [
                    t.get("tier_label")
                    for t in (stress_outcome.get("tiers") or [])
                    if isinstance(t, Mapping)
                ],
                "specialty_groups": list(stress_outcome.get("specialty_groups") or []),
            },
            "round": int(round_num),
            "status": str(stress_outcome.get("status") or "ok"),
            "passed": stress_outcome.get("passed"),
            "summary": {
                "run_id": stress_outcome.get("run_id"),
                "counters": counters,
                "overlap_proof": stress_outcome.get("overlap_proof"),
                "tiers": stress_outcome.get("tiers"),
                "probe_metrics": probe_metrics,
                "background_metrics": bg_metrics,
                "details_path": stress_outcome.get("details_path"),
                "expected_path": stress_outcome.get("expected_path"),
            },
            "metrics": {
                "background": bg_metrics,
                "probes": fault_counts.get("denominators") or {},
            },
            "legacy": False,
        }
    )


def build_replay_result_record(
    *,
    replay_summary: Mapping[str, Any],
    workload_name: str = "replay",
    model: str | None = None,
    label: str = "default",
    round_num: int = 1,
    revision: Optional[Mapping[str, Any]] = None,
    service_version: str | None = None,
    timestamp: str | None = None,
) -> Dict[str, Any]:
    """Build a schema v1 record for ``kind == 'replay'``."""
    ts_iso = timestamp or _utc_now_iso()
    rev_obj = (
        dict(revision)
        if isinstance(revision, Mapping)
        else _build_revision(service_version=service_version)
    )
    return sanitize_json_value(
        {
            "schema_version": SCHEMA_VERSION,
            "aib_version": __version__,
            "service_version": rev_obj["service_version"],
            "timestamp": ts_iso,
            "label": str(label or "default"),
            "kind": "replay",
            "model": model or replay_summary.get("model"),
            "revision": rev_obj,
            "workload": {
                "name": workload_name,
                "trace_digest": replay_summary.get("trace_digest"),
                "speed": replay_summary.get("speed"),
                "max_concurrency": replay_summary.get("max_concurrency"),
                "sampling": replay_summary.get("sampling"),
                "preserve_stream_mode": replay_summary.get("preserve_stream_mode"),
            },
            "round": int(round_num),
            "status": str(replay_summary.get("status") or "ok"),
            "passed": replay_summary.get("passed"),
            "summary": dict(replay_summary),
            "metrics": {
                "total_requests": replay_summary.get("total_requests", 0),
                "successful_requests": replay_summary.get("successful_requests", 0),
                "failed_requests": replay_summary.get("failed_requests", 0),
                "ttft_ms": replay_summary.get("ttft_ms") or {},
                "e2e_ms": replay_summary.get("e2e_ms") or {},
                "schedule_lag_ms": replay_summary.get("schedule_lag_ms") or {},
            },
            "legacy": False,
        }
    )


def build_soak_result_record(
    *,
    soak_summary: Mapping[str, Any],
    workload_name: str = "soak",
    model: str | None = None,
    label: str = "default",
    round_num: int = 1,
    revision: Optional[Mapping[str, Any]] = None,
    service_version: str | None = None,
    timestamp: str | None = None,
) -> Dict[str, Any]:
    """Build a schema v1 record for ``kind == 'soak'``."""
    ts_iso = timestamp or str(soak_summary.get("timestamp") or _utc_now_iso())
    rev_obj = (
        dict(revision)
        if isinstance(revision, Mapping)
        else _build_revision(
            service_version=service_version or soak_summary.get("service_version")
        )
    )
    reconciliation = dict(soak_summary.get("reconciliation") or {})
    return sanitize_json_value(
        {
            "schema_version": SCHEMA_VERSION,
            "aib_version": __version__,
            "service_version": rev_obj["service_version"],
            "timestamp": ts_iso,
            "label": str(label or soak_summary.get("label") or "default"),
            "kind": "soak",
            "model": model or soak_summary.get("model"),
            "revision": rev_obj,
            "workload": dict(soak_summary.get("workload") or {"name": workload_name}),
            "round": int(round_num),
            "status": str(soak_summary.get("status") or "ok"),
            "passed": soak_summary.get("passed"),
            "summary": dict(soak_summary),
            "metrics": {
                "window_count": soak_summary.get("window_count", 0),
                "arrived": reconciliation.get(
                    "arrived_requests", reconciliation.get("arrived", 0)
                ),
                "completed_success": reconciliation.get("completed_success", 0),
                "completed_failed": reconciliation.get("completed_failed", 0),
                "incomplete": reconciliation.get(
                    "incomplete_requests", reconciliation.get("incomplete", 0)
                ),
                "anomalies": list(soak_summary.get("anomalies") or []),
                "violations": list(soak_summary.get("violations") or []),
                "leak_assessment": dict(soak_summary.get("leak_assessment") or {}),
            },
            "legacy": False,
        }
    )


def normalize_record(
    raw: Any, *, location: str = "<memory>", index: int = 1
) -> List[Dict[str, Any]]:
    """Normalize one raw dict (schema v1 or legacy) into schema v1 record(s)."""
    if not isinstance(raw, Mapping):
        raise ResultFormatError(
            f"expected a JSON/YAML object, got {type(raw).__name__}",
            location=location,
        )
    if "schema_version" in raw:
        return [_validate_v1_record(raw, location)]
    if raw.get("eval_type") == "dataset" or (
        "suite_name" in raw and "correct_rate" in raw
    ):
        return _convert_legacy_eval_dataset_record(raw, location)
    if "token_match_rate" in raw and ("reference_url" in raw or "max_abs_diff" in raw):
        return [_convert_legacy_logits_record(raw, location)]
    return [_convert_legacy_bench_record(raw, location, index)]


def load_result_file(path: str | Path) -> List[Dict[str, Any]]:
    """Load unified or legacy result records from a single YAML/JSON/JSONL file."""
    source_path = Path(path)
    if not source_path.is_file():
        raise ResultFormatError(f"file not found: {source_path}")

    suffix = source_path.suffix.lower()
    if suffix not in SUPPORTED_RESULT_SUFFIXES:
        raise ResultFormatError(
            f"unsupported file extension {suffix!r} (expected .jsonl, .json, .yaml, or .yml)",
            location=str(source_path),
        )

    records: List[Dict[str, Any]] = []
    if suffix == ".jsonl":
        with source_path.open("r", encoding="utf-8") as stream:
            for line_num, raw_line in enumerate(stream, start=1):
                if not raw_line.strip():
                    continue
                loc = f"{source_path}:{line_num}"
                try:
                    parsed = json.loads(raw_line)
                except json.JSONDecodeError as exc:
                    raise ResultFormatError(
                        f"invalid JSON ({exc.msg})", location=loc
                    ) from exc
                records.extend(normalize_record(parsed, location=loc, index=line_num))
    elif suffix in {".yaml", ".yml"}:
        import yaml

        with source_path.open("r", encoding="utf-8") as stream:
            try:
                docs = list(yaml.safe_load_all(stream))
            except yaml.YAMLError as exc:
                raise ResultFormatError(
                    f"invalid YAML ({exc})", location=str(source_path)
                ) from exc
        rec_idx = 0
        for doc_idx, doc in enumerate(docs, start=1):
            if doc is None:
                continue
            if isinstance(doc, list):
                for item_idx, item in enumerate(doc, start=1):
                    rec_idx += 1
                    records.extend(
                        normalize_record(
                            item,
                            location=f"{source_path}#{doc_idx}[{item_idx}]",
                            index=rec_idx,
                        )
                    )
            else:
                rec_idx += 1
                records.extend(
                    normalize_record(
                        doc, location=f"{source_path}#{doc_idx}", index=rec_idx
                    )
                )
    else:
        with source_path.open("r", encoding="utf-8") as stream:
            try:
                loaded = json.load(stream)
            except json.JSONDecodeError as exc:
                raise ResultFormatError(
                    f"invalid JSON ({exc.msg})", location=str(source_path)
                ) from exc
        if isinstance(loaded, list):
            for idx, item in enumerate(loaded, start=1):
                records.extend(
                    normalize_record(item, location=f"{source_path}[{idx}]", index=idx)
                )
        else:
            records.extend(normalize_record(loaded, location=str(source_path), index=1))

    if not records:
        raise ResultFormatError(
            "file contains no usable result records", location=str(source_path)
        )
    source_dir = str(source_path.parent.resolve())
    for rec in records:
        if rec.get("kind") in {
            "badcase",
            "specialty",
            "flaky",
            "stress",
            "replay",
            "soak",
        }:
            rec.setdefault("_source_dir", source_dir)
    return records


def resolve_result_source(
    source: str | Path, *, results_dir: str | Path = "results"
) -> Path:
    """Resolve a file path, directory path, or ``results/<label>/`` shorthand."""
    candidate = Path(source)
    if candidate.exists():
        return candidate
    shorthand = Path(results_dir) / str(source)
    if shorthand.exists():
        return shorthand
    raise ResultFormatError(
        f"result source not found: {source!r} (also checked {shorthand})"
    )


def load_results(
    source: str | Path | Sequence[str | Path],
    *,
    results_dir: str | Path = "results",
) -> List[Dict[str, Any]]:
    """Load result records from a file, directory, label shorthand, or sequence of paths."""
    if isinstance(source, (list, tuple)):
        all_records: List[Dict[str, Any]] = []
        for item in source:
            all_records.extend(load_results(item, results_dir=results_dir))
        return all_records

    resolved = resolve_result_source(source, results_dir=results_dir)
    if resolved.is_file():
        return load_result_file(resolved)

    if resolved.is_dir():
        # Prefer standard suite outputs first, then any other metric files (skip config.yaml & logits_ref_*).
        preferred = ["performance.jsonl", "correctness.jsonl"]
        files: List[Path] = []
        seen: set[Path] = set()
        for name in preferred:
            p = resolved / name
            if p.is_file():
                files.append(p)
                seen.add(p.resolve())
        for p in sorted(resolved.iterdir()):
            if not p.is_file():
                continue
            if p.resolve() in seen:
                continue
            if p.name in {
                "config.yaml",
                "config.yml",
                "expected.json",
                "summary.json",
            } or p.name.startswith("logits_ref"):
                continue
            if p.suffix.lower() in SUPPORTED_RESULT_SUFFIXES:
                files.append(p)
                seen.add(p.resolve())

        if not files:
            raise ResultFormatError(
                f"directory contains no supported result files: {resolved}"
            )
        records: List[Dict[str, Any]] = []
        for f in files:
            records.extend(load_result_file(f))
        return records

    raise ResultFormatError(f"unsupported result source: {resolved}")
