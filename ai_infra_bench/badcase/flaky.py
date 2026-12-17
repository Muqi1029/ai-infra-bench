"""Determinism, repeatability, and flaky fault measurement for badcases (Task A03)."""

from __future__ import annotations

import asyncio
import copy
import json
import math
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from ai_infra_bench.badcase.assertions import (
    AssertionResult,
    NormalizedResponse,
    _extract_target_logprobs,
    evaluate_assertions,
)
from ai_infra_bench.badcase.runner import (
    _append_assistant_history,
    _build_turn_payload,
    _classify_assertions,
    _send_single_request,
    _serialize_assertion,
)
from ai_infra_bench.badcase.schema import (
    BadcaseConfigError,
    BadcaseSpec,
    BadcaseSuiteSpec,
    build_expected_manifest,
)
from ai_infra_bench.correctness.logits_math import (
    LogProbResult,
    TokenLogProb,
    compare_results,
)
from ai_infra_bench.monitor.sanitize import redact_log_text, redact_secrets
from ai_infra_bench.result import (
    compute_file_digest,
    compute_text_digest,
    sanitize_json_value,
)
from ai_infra_bench.utils.client import _create_bench_client_session
from ai_infra_bench.utils.req import prepare_payload, sanitize_sampling_params

_FAILURE_TYPES = (
    "ok",
    "assertion_failed",
    "request_error",
    "checker_error",
    "unverifiable",
    "skipped",
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def token_match_rate(
    seq_a: Sequence[int] | None,
    seq_b: Sequence[int] | None,
) -> float | None:
    """Compute positional token match rate ``matches / max(len(a), len(b))``.

    Missing tail elements count as mismatches. Returns ``None`` if either
    sequence is unavailable (``None``) or if both sequences are empty.
    """
    if seq_a is None or seq_b is None:
        return None
    max_len = max(len(seq_a), len(seq_b))
    if max_len == 0:
        return None
    min_len = min(len(seq_a), len(seq_b))
    matches = sum(1 for i in range(min_len) if seq_a[i] == seq_b[i])
    return matches / max_len


def first_divergence_pos(
    seq_a: Sequence[int] | None,
    seq_b: Sequence[int] | None,
) -> int | None:
    """Return the 0-based index of the first differing token, or ``None`` if identical.

    When one sequence is a strict prefix of the other, returns the length of
    the shorter sequence. Returns ``None`` if either sequence is ``None``.
    """
    if seq_a is None or seq_b is None:
        return None
    min_len = min(len(seq_a), len(seq_b))
    for idx in range(min_len):
        if seq_a[idx] != seq_b[idx]:
            return idx
    if len(seq_a) != len(seq_b):
        return min_len
    return None


def token_length_diff(
    candidate: Sequence[int] | None,
    reference: Sequence[int] | None,
) -> int | None:
    """Return ``len(candidate) - len(reference)`` when both token sequences exist."""
    if candidate is None or reference is None:
        return None
    return len(candidate) - len(reference)


def _to_logprob_result(
    raw_logprobs: Any,
    *,
    token_ids: Sequence[int] | None = None,
    content: str = "",
    finish_reason: str | None = None,
    role_label: str = "candidate",
) -> LogProbResult | None:
    """Convert OpenAI or compact logprob payloads into ``LogProbResult``."""
    if raw_logprobs is None:
        return None
    if isinstance(raw_logprobs, LogProbResult):
        return raw_logprobs

    if isinstance(raw_logprobs, Sequence) and not isinstance(
        raw_logprobs, (str, bytes, bytearray)
    ):
        tokens: list[TokenLogProb] = []
        for idx, entry in enumerate(raw_logprobs):
            if isinstance(entry, Mapping) and "logprob" in entry:
                raw_lp_val = entry["logprob"]
                if raw_lp_val is None:
                    lp_val = float("nan")
                else:
                    try:
                        lp_val = float(raw_lp_val)
                    except (TypeError, ValueError):
                        return None
                tok_str = str(
                    entry.get("token")
                    if entry.get("token") is not None
                    else (token_ids[idx] if token_ids and idx < len(token_ids) else idx)
                )
                tokens.append(
                    TokenLogProb(token=tok_str, logprob=lp_val, top_logprobs=())
                )
            elif isinstance(entry, (int, float)) and not isinstance(entry, bool):
                tok_str = str(
                    token_ids[idx] if token_ids and idx < len(token_ids) else idx
                )
                tokens.append(
                    TokenLogProb(token=tok_str, logprob=float(entry), top_logprobs=())
                )
            else:
                return None
        return LogProbResult(
            base_url=role_label,
            tokens=tuple(tokens),
            finish_reason=finish_reason,
        )

    if isinstance(raw_logprobs, Mapping):
        if isinstance(raw_logprobs.get("content"), list) or (
            isinstance(raw_logprobs.get("tokens"), list)
            and isinstance(raw_logprobs.get("token_logprobs"), list)
        ):
            synthetic = NormalizedResponse(
                content=content,
                reasoning_content="",
                tool_calls=[],
                finish_reason=finish_reason,
                token_ids=list(token_ids) if token_ids is not None else None,
                logprobs=dict(raw_logprobs),
                raw_response=None,
                http_status=200,
                error_message=None,
                latency_ms=None,
            )
            try:
                return _extract_target_logprobs(synthetic)
            except ValueError:
                return None
        if isinstance(raw_logprobs.get("token_logprobs"), list):
            return _to_logprob_result(
                raw_logprobs["token_logprobs"],
                token_ids=token_ids,
                content=content,
                finish_reason=finish_reason,
                role_label=role_label,
            )
    return None


def compare_aligned_logprobs(
    reference_logprobs: Any,
    candidate_logprobs: Any,
    *,
    ref_token_ids: Sequence[int] | None = None,
    cand_token_ids: Sequence[int] | None = None,
    atol: float = 1e-2,
    rtol: float = 0.0,
) -> dict[str, Any]:
    """Compare aligned selected logprobs using ``logits_math.compare_results``."""
    ref_lp = _to_logprob_result(
        reference_logprobs, token_ids=ref_token_ids, role_label="reference"
    )
    cand_lp = _to_logprob_result(
        candidate_logprobs, token_ids=cand_token_ids, role_label="candidate"
    )
    if ref_lp is None or cand_lp is None:
        return {
            "available": False,
            "max_abs_logprob_diff": None,
            "mean_abs_logprob_diff": None,
            "within_tolerance": None,
            "length_match": None,
        }

    if not ref_lp.tokens and not cand_lp.tokens:
        return {
            "available": False,
            "max_abs_logprob_diff": None,
            "mean_abs_logprob_diff": None,
            "within_tolerance": None,
            "length_match": True,
        }

    cmp_res = compare_results(
        ref_lp,
        cand_lp,
        rtol=rtol,
        atol=atol,
        compare_top_logprobs=False,
    )
    has_aligned = cmp_res.max_selected_diff is not None
    within_tol: bool | None
    if not has_aligned and cmp_res.non_finite_count == 0 and cmp_res.length_match:
        within_tol = None
    else:
        within_tol = cmp_res.selected_logprobs_close
        # When token_ids exist and match, allow logprobs-without-tokens comparison
        # to rely on numeric closeness + length match even if placeholder token strs match.
        if (
            ref_token_ids is not None
            and cand_token_ids is not None
            and list(ref_token_ids) != list(cand_token_ids)
        ):
            within_tol = False

    return {
        "available": has_aligned or cmp_res.non_finite_count > 0,
        "max_abs_logprob_diff": cmp_res.max_selected_diff,
        "mean_abs_logprob_diff": cmp_res.mean_selected_diff,
        "within_tolerance": within_tol,
        "length_match": cmp_res.length_match,
    }


def _extract_compact_logprobs(
    norm_resp: NormalizedResponse,
) -> list[dict[str, Any]] | None:
    lp_res = _to_logprob_result(
        norm_resp.logprobs,
        token_ids=norm_resp.token_ids,
        content=norm_resp.content,
        finish_reason=norm_resp.finish_reason,
    )
    if lp_res is None or not lp_res.tokens:
        return None
    return [
        {
            "token": tok.token,
            "logprob": tok.logprob if math.isfinite(tok.logprob) else None,
        }
        for tok in lp_res.tokens
    ]


def _extract_attempt_id(record: Mapping[str, Any], index: int) -> str:
    if record.get("attempt_id"):
        return str(record["attempt_id"])
    if record.get("request_id"):
        return str(record["request_id"])
    cid = record.get("case_id", "case")
    conc = _extract_concurrency(record)
    rnd = record.get("round", 1)
    att = record.get("attempt", index + 1)
    return f"c{conc}-r{rnd}-{cid}-a{att}"


def _extract_concurrency(
    record: Mapping[str, Any], key: str = "max_concurrency"
) -> int:
    for candidate_key in (key, "concurrency_level", "max_concurrency", "concurrency"):
        val = record.get(candidate_key)
        if val is not None and not isinstance(val, bool):
            try:
                parsed = int(val)
                if parsed >= 1:
                    return parsed
            except (TypeError, ValueError):
                pass
    return 1


def _is_timeout_error(error_message: Any) -> bool:
    if not error_message:
        return False
    lowered = str(error_message).lower()
    return "timeout" in lowered or "timed out" in lowered


def _failure_rate_stats(
    failed: int, valid: int
) -> tuple[float | None, str | None, float | None]:
    if valid <= 0:
        return None, None, None
    rate = failed / valid
    return rate, f"{failed}/{valid}", round(rate * 100.0, 4)


def _record_sort_key(
    record: Mapping[str, Any], idx: int
) -> tuple[int, int, str, int, int]:
    conc = _extract_concurrency(record)
    rnd_raw = record.get("round", 1)
    att_raw = record.get("attempt", idx + 1)
    rnd = (
        int(rnd_raw)
        if isinstance(rnd_raw, int) and not isinstance(rnd_raw, bool)
        else 1
    )
    att = (
        int(att_raw)
        if isinstance(att_raw, int) and not isinstance(att_raw, bool)
        else idx + 1
    )
    cid = str(record.get("case_id") or "")
    return (conc, rnd, cid, att, idx)


def _build_failure_sample(
    record: Mapping[str, Any],
    attempt_id: str,
    conc: int,
    *,
    rule: str | None = None,
    expected_summary: Any = None,
    actual_summary: Any = None,
    detail: str | None = None,
) -> dict[str, Any]:
    failed_rules = [
        str(a.get("rule"))
        for a in (record.get("assertions") or [])
        if isinstance(a, Mapping) and a.get("failure_type") == "assertion_failed"
    ]
    sample: dict[str, Any] = {
        "attempt_id": attempt_id,
        "request_id": record.get("request_id"),
        "case_id": record.get("case_id"),
        "round": record.get("round", 1),
        "attempt": record.get("attempt", 1),
        "concurrency_level": conc,
        "failure_type": record.get("failure_type"),
        "status": record.get("status"),
        "http_status": record.get("http_status"),
        "error_message": (
            redact_log_text(str(record["error_message"]))
            if record.get("error_message")
            else None
        ),
        "failed_rules": failed_rules,
    }
    if rule is not None:
        sample["rule"] = rule
        sample["expected_summary"] = redact_secrets(expected_summary)
        sample["actual_summary"] = redact_secrets(actual_summary)
        sample["detail"] = redact_log_text(detail) if detail else ""
    return sanitize_json_value(sample)


def _aggregate_fault_bucket(
    records: Sequence[Mapping[str, Any]],
    *,
    planned_attempts: int | None = None,
    concurrency_key: str = "max_concurrency",
) -> dict[str, Any]:
    indexed_rows = sorted(
        enumerate(records),
        key=lambda pair: _record_sort_key(pair[1], pair[0]),
    )
    ordered_records = [rec for _, rec in indexed_rows]

    seen_keys: set[tuple[int, str, int, int]] = set()
    duplicate_attempts = 0
    unique_records: list[Mapping[str, Any]] = []
    for rec in ordered_records:
        conc = _extract_concurrency(rec, concurrency_key)
        cid = str(rec.get("case_id") or "")
        rnd = int(rec.get("round", 1) or 1)
        att = int(rec.get("attempt", 1) or 1)
        k = (conc, cid, rnd, att)
        if cid and k in seen_keys:
            duplicate_attempts += 1
        else:
            if cid:
                seen_keys.add(k)
            unique_records.append(rec)

    sent_attempts = len(ordered_records)
    eff_planned = (
        planned_attempts if planned_attempts is not None else len(unique_records)
    )
    missing_attempts = max(0, eff_planned - len(unique_records))

    by_ft: dict[str, dict[str, Any]] = {
        ft: {
            "count": 0,
            "rate_of_sent": None,
            "attempt_ids": [],
            "request_ids": [],
            "first_sample": None,
        }
        for ft in _FAILURE_TYPES
    }
    by_rule: dict[str, dict[str, Any]] = {}

    passed_attempts = 0
    assertion_failed_attempts = 0
    request_errors = 0
    checker_errors = 0
    unverifiable_attempts = 0
    skipped_attempts = 0
    observed_only_attempts = 0
    timeout_errors = 0
    attempt_ids: list[str] = []
    first_assertion_failure: dict[str, Any] | None = None
    first_error_sample: dict[str, Any] | None = None
    first_failure_sample: dict[str, Any] | None = None

    for idx, rec in enumerate(ordered_records):
        conc = _extract_concurrency(rec, concurrency_key)
        aid = _extract_attempt_id(rec, idx)
        attempt_ids.append(aid)
        req_id = rec.get("request_id")
        status = str(rec.get("status") or "ok")
        passed = rec.get("passed")
        ft = str(rec.get("failure_type") or "")
        if not ft:
            if status == "skipped":
                ft = "skipped"
            elif status == "error":
                ft = "request_error"
            elif passed is False:
                ft = "assertion_failed"
            elif passed is True:
                ft = "ok"
            else:
                ft = "unverifiable"

        if ft not in by_ft:
            by_ft[ft] = {
                "count": 0,
                "rate_of_sent": None,
                "attempt_ids": [],
                "request_ids": [],
                "first_sample": None,
            }

        ft_bucket = by_ft[ft]
        ft_bucket["count"] += 1
        ft_bucket["attempt_ids"].append(aid)
        if req_id is not None:
            ft_bucket["request_ids"].append(str(req_id))
        if ft_bucket["first_sample"] is None:
            ft_bucket["first_sample"] = _build_failure_sample(rec, aid, conc)

        if ft == "request_error":
            request_errors += 1
            if _is_timeout_error(rec.get("error_message")):
                timeout_errors += 1
            if first_error_sample is None:
                first_error_sample = ft_bucket["first_sample"]
        elif ft == "checker_error":
            checker_errors += 1
            if first_error_sample is None:
                first_error_sample = ft_bucket["first_sample"]
        elif ft == "skipped" or status == "skipped":
            skipped_attempts += 1
        elif ft == "unverifiable":
            unverifiable_attempts += 1
        elif ft == "assertion_failed" or passed is False:
            assertion_failed_attempts += 1
            if first_assertion_failure is None:
                first_assertion_failure = ft_bucket["first_sample"]
        elif passed is True:
            passed_attempts += 1
        else:
            observed_only_attempts += 1

        if ft != "ok" and first_failure_sample is None:
            first_failure_sample = ft_bucket["first_sample"]

        # Do not count request-level infrastructure failures as model rule failures.
        if ft == "request_error":
            continue

        for a in rec.get("assertions") or []:
            if not isinstance(a, Mapping):
                continue
            rule = str(a.get("rule") or "unknown")
            a_ft = str(a.get("failure_type") or "ok")
            a_passed = a.get("passed")
            if a_ft == "request_error":
                continue
            r_bucket = by_rule.setdefault(
                rule,
                {
                    "rule": rule,
                    "failed_count": 0,
                    "passed_count": 0,
                    "unverifiable_count": 0,
                    "error_count": 0,
                    "valid_judge_count": 0,
                    "failure_rate": None,
                    "failure_ratio": None,
                    "failure_rate_pct": None,
                    "failed_attempt_ids": [],
                    "unverifiable_attempt_ids": [],
                    "first_failure_sample": None,
                },
            )
            if a_ft == "assertion_failed" or a_passed is False:
                r_bucket["failed_count"] += 1
                r_bucket["failed_attempt_ids"].append(aid)
                if r_bucket["first_failure_sample"] is None:
                    r_bucket["first_failure_sample"] = _build_failure_sample(
                        rec,
                        aid,
                        conc,
                        rule=rule,
                        expected_summary=a.get("expected_summary"),
                        actual_summary=a.get("actual_summary"),
                        detail=str(a.get("detail") or ""),
                    )
            elif a_ft == "ok" and a_passed is True:
                r_bucket["passed_count"] += 1
            elif a_ft == "unverifiable":
                r_bucket["unverifiable_count"] += 1
                r_bucket["unverifiable_attempt_ids"].append(aid)
            elif a_ft == "checker_error":
                r_bucket["error_count"] += 1

    for ft_bucket in by_ft.values():
        ft_bucket["rate_of_sent"] = (
            ft_bucket["count"] / sent_attempts if sent_attempts > 0 else None
        )

    for r_bucket in by_rule.values():
        valid_j = r_bucket["passed_count"] + r_bucket["failed_count"]
        r_bucket["valid_judge_count"] = valid_j
        rate, ratio, pct = _failure_rate_stats(r_bucket["failed_count"], valid_j)
        r_bucket["failure_rate"] = rate
        r_bucket["failure_ratio"] = ratio
        r_bucket["failure_rate_pct"] = pct

    judged_attempts = passed_attempts + assertion_failed_attempts
    valid_attempts = judged_attempts + observed_only_attempts
    incomplete_attempts = (
        missing_attempts
        + request_errors
        + checker_errors
        + skipped_attempts
        + unverifiable_attempts
    )
    a_rate, a_ratio, a_pct = _failure_rate_stats(
        assertion_failed_attempts, judged_attempts
    )

    return {
        "denominators": {
            "planned_attempts": eff_planned,
            "sent_attempts": sent_attempts,
            "valid_attempts": valid_attempts,
            "judged_attempts": judged_attempts,
            "passed_attempts": passed_attempts,
            "assertion_failed_attempts": assertion_failed_attempts,
            "request_errors": request_errors,
            "timeout_errors": timeout_errors,
            "checker_errors": checker_errors,
            "unverifiable_attempts": unverifiable_attempts,
            "skipped_attempts": skipped_attempts,
            "observed_only_attempts": observed_only_attempts,
            "missing_attempts": missing_attempts,
            "duplicate_attempts": duplicate_attempts,
            "incomplete_attempts": incomplete_attempts,
            "assertion_failure_rate": a_rate,
            "assertion_failure_ratio": a_ratio,
            "assertion_failure_rate_pct": a_pct,
        },
        "by_failure_type": by_ft,
        "by_rule": by_rule,
        "attempt_ids": attempt_ids,
        "first_failure_sample": first_assertion_failure or first_failure_sample,
        "first_assertion_failure_sample": first_assertion_failure,
        "first_error_sample": first_error_sample,
    }


def count_faults_by_type(
    records: Sequence[Mapping[str, Any]],
    *,
    planned_attempts: int | None = None,
    planned_by_concurrency: Mapping[int, int] | None = None,
    concurrency_key: str = "max_concurrency",
) -> dict[str, Any]:
    """Count faults by failure type, assertion rule, and concurrency bucket.

    Reusable by A04 (stress) and A07 (minimizer). Never merges samples across
    different concurrency levels inside ``by_concurrency``, never counts HTTP/
    network/checker errors as model wrong answers, and returns ``None`` for
    rates whose valid denominator is zero.
    """
    grouped: dict[int, list[Mapping[str, Any]]] = {}
    for rec in records:
        conc = _extract_concurrency(rec, concurrency_key)
        grouped.setdefault(conc, []).append(rec)

    by_concurrency: dict[int, dict[str, Any]] = {}
    for conc in sorted(grouped.keys()):
        conc_planned = (
            int(planned_by_concurrency[conc])
            if planned_by_concurrency and conc in planned_by_concurrency
            else None
        )
        bucket = _aggregate_fault_bucket(
            grouped[conc],
            planned_attempts=conc_planned,
            concurrency_key=concurrency_key,
        )
        bucket["concurrency_level"] = conc
        by_concurrency[conc] = bucket

    overall = _aggregate_fault_bucket(
        records,
        planned_attempts=planned_attempts,
        concurrency_key=concurrency_key,
    )
    overall["total_records"] = len(records)
    overall["concurrency_levels"] = sorted(grouped.keys())
    overall["by_concurrency"] = by_concurrency
    return overall


def _threshold_triggered(
    failure_rate: float | None,
    failed_count: int,
    repro_rate_threshold: float | None,
) -> bool:
    if failure_rate is None:
        return False
    if repro_rate_threshold is None or repro_rate_threshold <= 0.0:
        return failed_count > 0 and failure_rate > 0.0
    return failure_rate >= repro_rate_threshold


def _build_response_digest_from_record(rec: Mapping[str, Any]) -> str | None:
    if rec.get("response_digest"):
        return str(rec["response_digest"])
    if rec.get("token_ids") is not None:
        return compute_text_digest(_canonical_json({"token_ids": rec["token_ids"]}))
    if rec.get("content") is not None:
        return compute_text_digest(
            _canonical_json(
                {
                    "content": rec.get("content"),
                    "reasoning_content": rec.get("reasoning_content", ""),
                    "tool_calls": rec.get("tool_calls") or [],
                    "finish_reason": rec.get("finish_reason"),
                }
            )
        )
    if rec.get("content_digest"):
        return str(rec["content_digest"])
    return None


def _is_valid_response_record(rec: Mapping[str, Any]) -> bool:
    ft = str(rec.get("failure_type") or "")
    status = str(rec.get("status") or "ok")
    if status == "skipped" or ft in ("request_error", "checker_error", "skipped"):
        return False
    return True


def _extract_case_sampling_provenance(
    case: BadcaseSpec,
    *,
    model: str | None = None,
    override_payload: str | Mapping[str, Any] | None = None,
    concurrency_level: int = 1,
) -> dict[str, Any]:
    if case.turns:
        first_turn = case.turns[0]
        base_payload = (
            copy.deepcopy(first_turn.payload)
            if first_turn.payload is not None
            else {"messages": [{"role": "user", "content": first_turn.user}]}
        )
        eff_endpoint = first_turn.endpoint or case.endpoint
        eff_stream = first_turn.stream if first_turn.stream is not None else case.stream
    else:
        base_payload = copy.deepcopy(case.payload or {})
        eff_endpoint = case.endpoint
        eff_stream = case.stream

    prepared = prepare_payload(
        base_payload,
        model=model,
        override_payload=override_payload,
        stream=eff_stream,
    )
    seed_val = prepared.get("seed")
    if isinstance(seed_val, bool) or not isinstance(seed_val, int):
        seed = None
    else:
        seed = seed_val

    sampling = sanitize_sampling_params(prepared)
    sampling.pop("model", None)
    temp_raw = sampling.get("temperature")
    temp_val = (
        float(temp_raw)
        if isinstance(temp_raw, (int, float))
        and not isinstance(temp_raw, bool)
        and math.isfinite(float(temp_raw))
        else None
    )
    is_stochastic = bool(
        (temp_val is not None and temp_val > 0.0) or sampling.get("do_sample") is True
    )
    if is_stochastic:
        sampling_mode = "stochastic"
    elif temp_val is not None and temp_val == 0.0:
        sampling_mode = "deterministic"
    else:
        sampling_mode = "unspecified"

    if case.turns:
        req_basis: Any = [
            prepare_payload(
                (
                    t.payload
                    if t.payload is not None
                    else {"messages": [{"role": "user", "content": t.user}]}
                ),
                model=model,
                override_payload=override_payload,
                stream=t.stream if t.stream is not None else case.stream,
            )
            for t in case.turns
        ]
        eff_digest = compute_text_digest(
            _canonical_json(
                {"endpoint": eff_endpoint, "turns": redact_secrets(req_basis)}
            )
        )
    else:
        eff_digest = compute_text_digest(
            _canonical_json(
                {
                    "endpoint": eff_endpoint,
                    "stream": eff_stream,
                    "request": redact_secrets(prepared),
                }
            )
        )

    effective_request = sanitize_json_value(
        {
            "endpoint": eff_endpoint,
            "stream": eff_stream,
            "model": prepared.get("model"),
            "seed": seed,
            "sampling": sampling,
            "request_digest": eff_digest,
        }
    )
    return {
        "effective_request": effective_request,
        "seed": seed,
        "sampling": sanitize_json_value(sampling),
        "sampling_mode": sampling_mode,
        "is_stochastic": is_stochastic,
        "max_concurrency": concurrency_level,
    }


def analyze_flaky_bucket(
    records: Sequence[Mapping[str, Any]],
    *,
    case: BadcaseSpec | None = None,
    concurrency_level: int = 1,
    planned_attempts: int | None = None,
    repeat: int = 1,
    attempts_per_round: int | None = None,
    repro_rate_threshold: float | None = None,
    min_valid_attempts: int = 1,
    target_rule: str | None = None,
    logprob_atol: float = 1e-2,
    logprob_rtol: float = 0.0,
    fail_on_nondeterminism: bool = False,
    provenance: Mapping[str, Any] | None = None,
    golden_reference: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Analyze a single ``(concurrency_level, case_id)`` sample bucket."""
    case_id = (
        case.case_id
        if case is not None
        else (str(records[0].get("case_id")) if records else "unknown")
    )
    priority = (
        case.priority
        if case is not None
        else str((records[0].get("priority") if records else None) or "P1")
    )
    required = bool(records[0].get("required")) if records else False
    eff_attempts_per_round = (
        attempts_per_round
        if attempts_per_round is not None
        else (case.attempts if case is not None else max(1, len(records)))
    )
    eff_planned = (
        planned_attempts
        if planned_attempts is not None
        else repeat * eff_attempts_per_round
    )

    # Sort deterministically by (round, attempt, index) regardless of arrival order.
    indexed_rows = sorted(
        enumerate(records),
        key=lambda pair: _record_sort_key(pair[1], pair[0]),
    )
    ordered = [rec for _, rec in indexed_rows]

    fault_info = _aggregate_fault_bucket(
        ordered,
        planned_attempts=eff_planned,
        concurrency_key="max_concurrency",
    )
    denom = fault_info["denominators"]
    by_rule = fault_info["by_rule"]

    prov = dict(provenance or {})
    if not prov and case is not None:
        prov = _extract_case_sampling_provenance(
            case, concurrency_level=concurrency_level
        )
    if not prov and ordered:
        first_rec = ordered[0]
        sampling = dict(first_rec.get("sampling") or {})
        temp_val = sampling.get("temperature")
        is_stoch = bool(
            isinstance(temp_val, (int, float))
            and not isinstance(temp_val, bool)
            and float(temp_val) > 0.0
        )
        prov = {
            "effective_request": first_rec.get("effective_request")
            or {"request_digest": first_rec.get("request_digest")},
            "seed": first_rec.get("seed", sampling.get("seed")),
            "sampling": sampling,
            "sampling_mode": (
                "stochastic"
                if is_stoch
                else ("deterministic" if temp_val == 0 else "unspecified")
            ),
            "is_stochastic": is_stoch,
            "max_concurrency": concurrency_level,
        }
    is_stochastic = bool(prov.get("is_stochastic", False))
    sampling_mode = str(prov.get("sampling_mode") or "unspecified")

    # Determine explicit golden vs fixed reference attempt.
    assert_rules = case.assert_rules if case is not None else {}
    explicit_token_ids: list[int] | None = None
    explicit_logprobs: Any = None
    explicit_text: str | None = None
    explicit_digest: str | None = None

    if golden_reference is not None:
        if isinstance(golden_reference.get("token_ids"), list):
            explicit_token_ids = list(golden_reference["token_ids"])
        if golden_reference.get("logprobs") is not None:
            explicit_logprobs = golden_reference["logprobs"]
        elif isinstance(golden_reference.get("reference_tokens"), list):
            explicit_logprobs = {"content": list(golden_reference["reference_tokens"])}
        if golden_reference.get("text") is not None:
            explicit_text = str(golden_reference["text"])
        explicit_digest = compute_text_digest(_canonical_json(dict(golden_reference)))
    else:
        if isinstance(assert_rules.get("token_ids"), list):
            explicit_token_ids = list(assert_rules["token_ids"])
        if isinstance(assert_rules.get("golden_logits"), Mapping):
            gl = assert_rules["golden_logits"]
            explicit_logprobs = {"content": list(gl.get("reference_tokens") or [])}
            if logprob_atol == 1e-2 and gl.get("atol") is not None:
                logprob_atol = float(gl["atol"])
            if logprob_rtol == 0.0 and gl.get("rtol") is not None:
                logprob_rtol = float(gl["rtol"])
        if "exact" in assert_rules:
            ex_val = assert_rules["exact"]
            explicit_text = (
                str(ex_val["value"]) if isinstance(ex_val, Mapping) else str(ex_val)
            )
        if explicit_token_ids is not None or explicit_logprobs is not None:
            explicit_digest = (
                case.rule_digest
                if case is not None and case.rule_digest
                else compute_text_digest(
                    _canonical_json(
                        {
                            "token_ids": explicit_token_ids,
                            "logprobs": explicit_logprobs,
                        }
                    )
                )
            )

    valid_response_records: list[tuple[int, str, Mapping[str, Any]]] = []
    for idx, rec in enumerate(ordered):
        if _is_valid_response_record(rec):
            valid_response_records.append((idx, _extract_attempt_id(rec, idx), rec))

    has_explicit_seq_golden = (
        explicit_token_ids is not None or explicit_logprobs is not None
    )
    ref_attempt_id: str | None = None
    ref_record: Mapping[str, Any] | None = None
    if has_explicit_seq_golden:
        ref_source = "explicit_golden"
        ref_digest = explicit_digest
        ref_tokens = explicit_token_ids
        ref_logprobs = explicit_logprobs
        ref_resp_digest = (
            compute_text_digest(_canonical_json({"token_ids": explicit_token_ids}))
            if explicit_token_ids is not None
            else explicit_digest
        )
        candidate_entries = valid_response_records
    elif valid_response_records:
        ref_source = "fixed_reference_attempt"
        _, ref_attempt_id, ref_record = valid_response_records[0]
        ref_resp_digest = _build_response_digest_from_record(ref_record)
        ref_digest = ref_resp_digest
        ref_tokens = (
            list(ref_record["token_ids"])
            if isinstance(ref_record.get("token_ids"), list)
            else None
        )
        ref_logprobs = ref_record.get("logprobs")
        candidate_entries = valid_response_records[1:]
    else:
        ref_source = "none"
        ref_digest = None
        ref_tokens = None
        ref_logprobs = None
        ref_resp_digest = None
        candidate_entries = []

    text_ref_source = (
        "explicit_golden"
        if explicit_text is not None
        else ("fixed_reference_attempt" if ref_record is not None else "none")
    )

    # Distribution observations across all valid responses.
    dist_counts: dict[str, dict[str, Any]] = {}
    unique_token_seqs: set[tuple[int, ...]] = set()
    has_any_token_seq = False
    token_lengths: list[int] = []
    char_lengths: list[int] = []

    for _, aid, rec in valid_response_records:
        r_digest = _build_response_digest_from_record(rec) or f"attempt:{aid}"
        entry = dist_counts.setdefault(
            r_digest,
            {
                "response_digest": r_digest,
                "count": 0,
                "rate": 0.0,
                "sample_attempt_ids": [],
            },
        )
        entry["count"] += 1
        if len(entry["sample_attempt_ids"]) < 10:
            entry["sample_attempt_ids"].append(aid)

        tids = rec.get("token_ids")
        if isinstance(tids, list):
            has_any_token_seq = True
            unique_token_seqs.add(tuple(int(x) for x in tids))
            token_lengths.append(len(tids))
        if isinstance(rec.get("content"), str):
            char_lengths.append(len(rec["content"]))
        elif isinstance(rec.get("content_length"), int):
            char_lengths.append(int(rec["content_length"]))

    n_valid_resp = len(valid_response_records)
    dist_list = sorted(
        dist_counts.values(),
        key=lambda x: (-x["count"], x["response_digest"]),
    )
    for item in dist_list:
        item["rate"] = item["count"] / n_valid_resp if n_valid_resp > 0 else 0.0

    # Compare candidate attempts against reference.
    attempt_comparisons: list[dict[str, Any]] = []
    token_match_rates: list[float] = []
    token_exact_matches: list[bool] = []
    text_exact_matches: list[bool] = []
    overall_exact_matches: list[bool] = []
    length_diffs: list[int] = []
    first_div_info: dict[str, Any] | None = None

    lp_max_diffs: list[float] = []
    lp_mean_diffs: list[float] = []
    lp_within_flags: list[bool] = []
    first_lp_drift_exceeded: dict[str, Any] | None = None

    # For text comparison when explicit_text is set, compare all valid responses against it.
    text_cmp_entries = (
        valid_response_records if explicit_text is not None else candidate_entries
    )
    text_match_by_aid: dict[str, bool] = {}
    for _, aid, rec in text_cmp_entries:
        if explicit_text is not None:
            if rec.get("content") is not None:
                t_match = str(rec["content"]) == explicit_text
            else:
                # Fall back to exact rule pass/fail if raw content wasn't stored
                ex_res = [
                    a
                    for a in (rec.get("assertions") or [])
                    if isinstance(a, Mapping) and a.get("rule") == "exact"
                ]
                if ex_res:
                    t_match = ex_res[0].get("passed") is True
                else:
                    continue
        else:
            cand_rd = _build_response_digest_from_record(rec)
            if cand_rd is None or ref_resp_digest is None:
                continue
            t_match = cand_rd == ref_resp_digest
        text_match_by_aid[aid] = t_match
        text_exact_matches.append(t_match)

    for _, aid, rec in candidate_entries:
        cand_tokens = (
            list(rec["token_ids"]) if isinstance(rec.get("token_ids"), list) else None
        )
        tmr = token_match_rate(cand_tokens, ref_tokens)
        div_pos = first_divergence_pos(cand_tokens, ref_tokens)
        ldiff = token_length_diff(cand_tokens, ref_tokens)

        if tmr is not None:
            token_match_rates.append(tmr)
        if cand_tokens is not None and ref_tokens is not None:
            tok_exact = cand_tokens == ref_tokens
            token_exact_matches.append(tok_exact)
        else:
            tok_exact = None
        if ldiff is not None:
            length_diffs.append(ldiff)

        if div_pos is not None and first_div_info is None:
            ref_tok = (
                ref_tokens[div_pos]
                if ref_tokens is not None and div_pos < len(ref_tokens)
                else None
            )
            cand_tok = (
                cand_tokens[div_pos]
                if cand_tokens is not None and div_pos < len(cand_tokens)
                else None
            )
            first_div_info = {
                "attempt_id": aid,
                "round": rec.get("round", 1),
                "attempt": rec.get("attempt", 1),
                "concurrency_level": concurrency_level,
                "position": div_pos,
                "ref_token_id": ref_tok,
                "cand_token_id": cand_tok,
                "length_diff": ldiff,
            }

        lp_cmp = compare_aligned_logprobs(
            ref_logprobs,
            rec.get("logprobs"),
            ref_token_ids=ref_tokens,
            cand_token_ids=cand_tokens,
            atol=logprob_atol,
            rtol=logprob_rtol,
        )
        if lp_cmp["max_abs_logprob_diff"] is not None:
            lp_max_diffs.append(float(lp_cmp["max_abs_logprob_diff"]))
        if lp_cmp["mean_abs_logprob_diff"] is not None:
            lp_mean_diffs.append(float(lp_cmp["mean_abs_logprob_diff"]))
        if lp_cmp["within_tolerance"] is not None:
            wt = bool(lp_cmp["within_tolerance"])
            lp_within_flags.append(wt)
            if not wt and first_lp_drift_exceeded is None:
                first_lp_drift_exceeded = {
                    "attempt_id": aid,
                    "round": rec.get("round", 1),
                    "attempt": rec.get("attempt", 1),
                    "concurrency_level": concurrency_level,
                    "max_abs_logprob_diff": lp_cmp["max_abs_logprob_diff"],
                    "mean_abs_logprob_diff": lp_cmp["mean_abs_logprob_diff"],
                }

        t_match_val = text_match_by_aid.get(aid)
        if tok_exact is not None:
            overall_exact: bool | None = tok_exact
        else:
            overall_exact = t_match_val
        if overall_exact is not None:
            overall_exact_matches.append(overall_exact)

        attempt_comparisons.append(
            {
                "attempt_id": aid,
                "round": rec.get("round", 1),
                "attempt": rec.get("attempt", 1),
                "completion_seq": rec.get("completion_seq"),
                "passed": rec.get("passed"),
                "failure_type": rec.get("failure_type"),
                "response_digest": _build_response_digest_from_record(rec),
                "exact_match": overall_exact,
                "token_match_rate": tmr,
                "first_divergence_pos": div_pos,
                "length_diff": ldiff,
                "max_abs_logprob_diff": lp_cmp["max_abs_logprob_diff"],
                "mean_abs_logprob_diff": lp_cmp["mean_abs_logprob_diff"],
                "logprob_within_tolerance": lp_cmp["within_tolerance"],
            }
        )

    # When exact_match is text-based and an explicit golden text exists, include all
    # valid responses (including the first) in exact_match_rate so ref_record isn't skipped.
    if not token_exact_matches and explicit_text is not None and text_exact_matches:
        overall_exact_matches = list(text_exact_matches)
        exact_match_compared = len(text_exact_matches)
    else:
        exact_match_compared = len(candidate_entries)

    exact_match_basis: str | None = None
    if token_exact_matches:
        exact_match_basis = "token_ids"
    elif overall_exact_matches:
        exact_match_basis = "text"

    exact_match_count = sum(1 for x in overall_exact_matches if x)
    exact_match_rate = (
        exact_match_count / len(overall_exact_matches)
        if overall_exact_matches
        else None
    )
    text_exact_match_rate = (
        sum(1 for x in text_exact_matches if x) / len(text_exact_matches)
        if text_exact_matches
        else None
    )
    token_exact_match_rate = (
        sum(1 for x in token_exact_matches if x) / len(token_exact_matches)
        if token_exact_matches
        else None
    )
    mean_token_match_rate = (
        math.fsum(token_match_rates) / len(token_match_rates)
        if token_match_rates
        else None
    )
    min_token_match_rate = min(token_match_rates) if token_match_rates else None

    length_diff_summary = (
        {
            "min": min(length_diffs),
            "max": max(length_diffs),
            "mean": math.fsum(length_diffs) / len(length_diffs),
            "nonzero_count": sum(1 for d in length_diffs if d != 0),
        }
        if length_diffs
        else None
    )

    lp_out_of_tol_count = sum(1 for flag in lp_within_flags if not flag)
    lp_within_tol_overall: bool | None = (
        all(lp_within_flags) if lp_within_flags else None
    )
    logprob_drift_summary = {
        "compared_attempts": len(lp_within_flags),
        "max_abs_logprob_diff": max(lp_max_diffs) if lp_max_diffs else None,
        "mean_abs_logprob_diff": (
            math.fsum(lp_mean_diffs) / len(lp_mean_diffs) if lp_mean_diffs else None
        ),
        "within_tolerance": lp_within_tol_overall,
        "out_of_tolerance_count": lp_out_of_tol_count,
        "first_drift_exceeded": first_lp_drift_exceeded,
    }

    # Determinism verdict (separate from assertion failure gate; never true when stochastic).
    if is_stochastic:
        determinism_passed: bool | None = None
    elif not candidate_entries:
        determinism_passed = None
    elif lp_within_tol_overall is False:
        determinism_passed = False
    elif exact_match_rate is None:
        determinism_passed = None
    elif exact_match_rate < 1.0:
        determinism_passed = False
    else:
        determinism_passed = True

    # Completeness and gate evaluation.
    incomplete_reasons: list[str] = []
    if denom["planned_attempts"] <= 0:
        incomplete_reasons.append("planned_attempts is 0")
    if denom["missing_attempts"] > 0:
        incomplete_reasons.append(
            f"missing {denom['missing_attempts']} expected attempt(s) "
            f"(planned={denom['planned_attempts']}, unique_sent={denom['sent_attempts'] - denom['duplicate_attempts']})"
        )
    if denom["duplicate_attempts"] > 0:
        incomplete_reasons.append(
            f"duplicate attempt records detected: {denom['duplicate_attempts']}"
        )
    if denom["request_errors"] > 0:
        incomplete_reasons.append(f"request_errors={denom['request_errors']}")
    if denom["checker_errors"] > 0:
        incomplete_reasons.append(f"checker_errors={denom['checker_errors']}")
    if denom["skipped_attempts"] > 0:
        incomplete_reasons.append(f"skipped_attempts={denom['skipped_attempts']}")
    if denom["unverifiable_attempts"] > 0:
        incomplete_reasons.append(
            f"unverifiable_attempts={denom['unverifiable_attempts']}"
        )

    if target_rule is not None:
        rule_stats = by_rule.get(target_rule)
        if rule_stats is None:
            eff_valid_for_gate = 0
            eff_failed_for_gate = 0
            eff_failure_rate: float | None = None
            eff_failure_ratio: str | None = None
            eff_failure_pct: float | None = None
            incomplete_reasons.append(f"target_rule={target_rule!r} has 0 observations")
        else:
            eff_valid_for_gate = int(rule_stats["valid_judge_count"])
            eff_failed_for_gate = int(rule_stats["failed_count"])
            eff_failure_rate = rule_stats["failure_rate"]
            eff_failure_ratio = rule_stats["failure_ratio"]
            eff_failure_pct = rule_stats["failure_rate_pct"]
    else:
        eff_valid_for_gate = int(denom["valid_attempts"])
        eff_failed_for_gate = int(denom["assertion_failed_attempts"])
        eff_failure_rate = denom["assertion_failure_rate"]
        eff_failure_ratio = denom["assertion_failure_ratio"]
        eff_failure_pct = denom["assertion_failure_rate_pct"]

    if eff_valid_for_gate < min_valid_attempts:
        incomplete_reasons.append(
            f"valid_attempts ({eff_valid_for_gate}) < min_valid_attempts ({min_valid_attempts})"
        )

    threshold_hit = _threshold_triggered(
        eff_failure_rate, eff_failed_for_gate, repro_rate_threshold
    )
    nondet_fail = bool(fail_on_nondeterminism and determinism_passed is False)

    if incomplete_reasons:
        bucket_status = "incomplete"
        bucket_passed: bool | None = None
        bucket_exit_code = 2
    elif threshold_hit or nondet_fail:
        bucket_status = "complete"
        bucket_passed = False
        bucket_exit_code = 1
    elif denom["judged_attempts"] == 0 and not nondet_fail:
        bucket_status = "complete"
        bucket_passed = None
        bucket_exit_code = 0
    else:
        bucket_status = "complete"
        bucket_passed = True
        bucket_exit_code = 0

    distribution_observation = {
        "is_stochastic": is_stochastic,
        "sampling_mode": sampling_mode,
        "valid_responses": n_valid_resp,
        "unique_response_count": len(dist_list),
        "unique_token_sequence_count": (
            len(unique_token_seqs) if has_any_token_seq else None
        ),
        "response_distribution": dist_list,
        "token_length_stats": (
            {
                "min": min(token_lengths),
                "max": max(token_lengths),
                "mean": math.fsum(token_lengths) / len(token_lengths),
            }
            if token_lengths
            else None
        ),
        "char_length_stats": (
            {
                "min": min(char_lengths),
                "max": max(char_lengths),
                "mean": math.fsum(char_lengths) / len(char_lengths),
            }
            if char_lengths
            else None
        ),
        "note": (
            "stochastic sampling (temperature > 0): variation reported as distribution observation without deterministic pass claim"
            if is_stochastic
            else None
        ),
    }

    return {
        "case_id": case_id,
        "priority": priority,
        "required": required,
        "concurrency_level": concurrency_level,
        "repeat": repeat,
        "attempts_per_round": eff_attempts_per_round,
        "status": bucket_status,
        "passed": bucket_passed,
        "exit_code": bucket_exit_code,
        "threshold_triggered": threshold_hit,
        "repro_rate_threshold": repro_rate_threshold,
        "min_valid_attempts": min_valid_attempts,
        "target_rule": target_rule,
        "incomplete_reasons": list(dict.fromkeys(incomplete_reasons)),
        "provenance": {
            "effective_request": prov.get("effective_request"),
            "seed": prov.get("seed"),
            "sampling": prov.get("sampling") or {},
            "sampling_mode": sampling_mode,
            "is_stochastic": is_stochastic,
            "max_concurrency": concurrency_level,
            "reference": {
                "source": ref_source,
                "attempt_id": ref_attempt_id,
                "digest": ref_digest,
                "text_source": text_ref_source,
            },
        },
        "counts": denom,
        "assertion_failure_rate": eff_failure_rate,
        "assertion_failure_ratio": eff_failure_ratio,
        "assertion_failure_rate_pct": eff_failure_pct,
        "per_rule": by_rule,
        "determinism": {
            "compared_attempts": exact_match_compared,
            "token_compared_attempts": len(candidate_entries),
            "exact_match_count": exact_match_count,
            "exact_match_rate": exact_match_rate,
            "exact_match_basis": exact_match_basis,
            "text_exact_match_rate": text_exact_match_rate,
            "token_exact_match_rate": token_exact_match_rate,
            "token_match_rate": mean_token_match_rate,
            "min_token_match_rate": min_token_match_rate,
            "first_divergence": first_div_info,
            "length_diff": length_diff_summary,
            "logprob_drift": logprob_drift_summary,
            "determinism_passed": determinism_passed,
        },
        "distribution_observation": distribution_observation,
        "first_failure_sample": fault_info["first_failure_sample"],
        "attempt_comparisons": attempt_comparisons,
    }


def _aggregate_flaky_summary(
    *,
    run_id: str,
    suite: BadcaseSuiteSpec | None,
    concurrency_levels: Sequence[int],
    repeat: int,
    attempts_override: int | None,
    repro_rate_threshold: float | None,
    min_valid_attempts: int,
    target_rule: str | None,
    logprob_atol: float,
    logprob_rtol: float,
    fail_on_nondeterminism: bool,
    all_records: Sequence[Mapping[str, Any]],
    buckets: Sequence[dict[str, Any]],
    result_dir: Path | None = None,
    details_file: Path | None = None,
    expected_file: Path | None = None,
) -> dict[str, Any]:
    planned_by_conc: dict[int, int] = {}
    for b in buckets:
        c = int(b["concurrency_level"])
        planned_by_conc[c] = planned_by_conc.get(c, 0) + int(
            b["counts"]["planned_attempts"]
        )
    total_planned = sum(planned_by_conc.values()) if planned_by_conc else None

    fault_counts = count_faults_by_type(
        all_records,
        planned_attempts=total_planned,
        planned_by_concurrency=planned_by_conc if planned_by_conc else None,
    )

    by_concurrency: dict[int, dict[str, Any]] = {}
    for conc in concurrency_levels:
        conc_buckets = [b for b in buckets if int(b["concurrency_level"]) == conc]
        conc_records = [r for r in all_records if _extract_concurrency(r) == conc]
        conc_faults = fault_counts["by_concurrency"].get(
            conc
        ) or _aggregate_fault_bucket(
            conc_records, planned_attempts=planned_by_conc.get(conc)
        )
        conc_reasons: list[str] = []
        for b in conc_buckets:
            conc_reasons.extend(b["incomplete_reasons"])
        if not conc_buckets:
            conc_reasons.append(f"concurrency={conc}: no buckets executed")
        dedup_conc_reasons = list(dict.fromkeys(conc_reasons))

        if dedup_conc_reasons:
            c_status = "incomplete"
            c_passed: bool | None = None
            c_exit = 2
        elif any(b["exit_code"] == 1 for b in conc_buckets):
            c_status = "complete"
            c_passed = False
            c_exit = 1
        elif any(b["passed"] is True for b in conc_buckets):
            c_status = "complete"
            c_passed = True
            c_exit = 0
        else:
            c_status = "complete"
            c_passed = None
            c_exit = 0

        by_concurrency[conc] = {
            "concurrency_level": conc,
            "status": c_status,
            "passed": c_passed,
            "exit_code": c_exit,
            "incomplete_reasons": dedup_conc_reasons,
            "counts": conc_faults["denominators"],
            "per_rule": conc_faults["by_rule"],
            "cases": {b["case_id"]: b for b in conc_buckets},
        }

    all_reasons: list[str] = []
    for b in buckets:
        for reason in b["incomplete_reasons"]:
            all_reasons.append(f"[c={b['concurrency_level']} {b['case_id']}] {reason}")
    if not buckets:
        all_reasons.append("no flaky test buckets executed")
    dedup_reasons = list(dict.fromkeys(all_reasons))

    if dedup_reasons:
        overall_status = "incomplete"
        overall_passed: bool | None = None
        exit_code = 2
    elif any(b["exit_code"] == 1 for b in buckets):
        overall_status = "complete"
        overall_passed = False
        exit_code = 1
    elif any(b["passed"] is True for b in buckets):
        overall_status = "complete"
        overall_passed = True
        exit_code = 0
    else:
        overall_status = "complete"
        overall_passed = None
        exit_code = 0

    rel_details = (
        f"{details_file.parent.name}/{details_file.name}"
        if details_file is not None
        else None
    )
    rel_expected = (
        f"{expected_file.parent.name}/{expected_file.name}"
        if expected_file is not None
        else None
    )

    return sanitize_json_value(
        {
            "schema_version": 1,
            "kind": "flaky",
            "run_id": run_id,
            "suite_name": suite.name if suite is not None else None,
            "status": overall_status,
            "passed": overall_passed,
            "exit_code": exit_code,
            "concurrency_levels": list(concurrency_levels),
            "repeat": repeat,
            "attempts_override": attempts_override,
            "repro_rate_threshold": repro_rate_threshold,
            "min_valid_attempts": min_valid_attempts,
            "target_rule": target_rule,
            "logprob_atol": logprob_atol,
            "logprob_rtol": logprob_rtol,
            "fail_on_nondeterminism": fail_on_nondeterminism,
            "incomplete_reasons": dedup_reasons,
            "counts": fault_counts["denominators"],
            "fault_counts": fault_counts,
            "buckets": list(buckets),
            "by_concurrency": by_concurrency,
            "result_dir": str(result_dir) if result_dir is not None else None,
            "details_path": rel_details,
            "details_digest": (
                compute_file_digest(details_file)
                if details_file is not None and details_file.is_file()
                else None
            ),
            "expected_path": rel_expected,
            "expected_digest": (
                compute_file_digest(expected_file)
                if expected_file is not None and expected_file.is_file()
                else None
            ),
        }
    )


async def _execute_flaky_attempt(
    session: Any,
    sem: asyncio.Semaphore,
    case: BadcaseSpec,
    *,
    is_required: bool,
    run_id: str,
    concurrency_level: int,
    round_index: int,
    attempt: int,
    base_url: str,
    api_key: str,
    model: str | None,
    override_payload: str | Mapping[str, Any] | None,
    allow_custom_checker: bool,
    provenance: Mapping[str, Any],
    completion_counter: list[int],
) -> dict[str, Any]:
    attempt_id = (
        f"{run_id}-c{concurrency_level}-r{round_index}-{case.case_id}-a{attempt}"
    )
    request_id = attempt_id
    context = {
        "case_id": case.case_id,
        "priority": case.priority,
        "round": round_index,
        "attempt": attempt,
        "attempt_id": attempt_id,
        "concurrency_level": concurrency_level,
        "run_id": run_id,
    }

    if not case.turns:
        assert case.payload is not None
        async with sem:
            norm_resp = await _send_single_request(
                session,
                base_url=base_url,
                endpoint=case.endpoint,
                payload=case.payload,
                stream=case.stream,
                model=model,
                override_payload=override_payload,
                api_key=api_key,
                request_id=request_id,
            )
        completion_counter[0] += 1
        completion_seq = completion_counter[0]

        assertions = evaluate_assertions(
            norm_resp,
            case.assert_rules,
            allow_custom_checker=allow_custom_checker,
            custom_checker=case.custom_checker,
            checker_timeout_s=case.checker_timeout_s,
            context=context,
        )
        status, passed, failure_type = _classify_assertions(assertions)
        compact_lp = _extract_compact_logprobs(norm_resp)
        content_digest = compute_text_digest(norm_resp.content)
        response_digest = compute_text_digest(
            _canonical_json(
                {
                    "content": norm_resp.content,
                    "reasoning_content": norm_resp.reasoning_content,
                    "tool_calls": norm_resp.tool_calls,
                    "finish_reason": norm_resp.finish_reason,
                    "token_ids": norm_resp.token_ids,
                }
            )
        )
        return {
            "schema_version": 1,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "concurrency_level": concurrency_level,
            "max_concurrency": concurrency_level,
            "round": round_index,
            "attempt": attempt,
            "completion_seq": completion_seq,
            "case_id": case.case_id,
            "priority": case.priority,
            "required": is_required,
            "tags": list(case.tags),
            "endpoint": case.endpoint,
            "stream": case.stream,
            "request_id": request_id,
            "request_digest": case.request_digest,
            "rule_digest": case.rule_digest,
            "effective_request": provenance.get("effective_request"),
            "seed": provenance.get("seed"),
            "sampling": provenance.get("sampling"),
            "rules": redact_secrets(case.assert_rules),
            "status": status,
            "passed": passed,
            "failure_type": failure_type,
            "latency_ms": (
                round(norm_resp.latency_ms, 3)
                if norm_resp.latency_ms is not None
                else None
            ),
            "http_status": norm_resp.http_status,
            "error_message": (
                redact_log_text(norm_resp.error_message, (api_key,))
                if norm_resp.error_message
                else None
            ),
            "finish_reason": norm_resp.finish_reason,
            "token_ids": (
                list(norm_resp.token_ids) if norm_resp.token_ids is not None else None
            ),
            "token_count": (
                len(norm_resp.token_ids) if norm_resp.token_ids is not None else None
            ),
            "logprobs": compact_lp,
            "content_length": len(norm_resp.content),
            "content_digest": content_digest,
            "response_digest": response_digest,
            "assertions": [_serialize_assertion(a) for a in assertions],
        }

    # Multi-turn sequential execution within an attempt
    history: list[dict[str, Any]] = []
    turn_records: list[dict[str, Any]] = []
    all_assertions: list[AssertionResult] = []
    prior_failed = False
    total_latency_ms = 0.0
    last_http_status: int | None = None
    first_error_message: str | None = None
    last_norm_resp: NormalizedResponse | None = None

    for t_idx, turn in enumerate(case.turns):
        if prior_failed:
            turn_records.append(
                {
                    "turn_index": t_idx,
                    "request_id": None,
                    "status": "skipped",
                    "passed": None,
                    "failure_type": "skipped",
                    "skip_reason": "prior_turn_failed",
                    "latency_ms": None,
                    "http_status": None,
                    "assertions": [],
                }
            )
            continue

        turn_req_id = f"{request_id}-t{t_idx}"
        turn_payload = _build_turn_payload(turn, t_idx, history)
        turn_endpoint = turn.endpoint or case.endpoint
        turn_stream = turn.stream if turn.stream is not None else case.stream

        async with sem:
            norm_resp = await _send_single_request(
                session,
                base_url=base_url,
                endpoint=turn_endpoint,
                payload=turn_payload,
                stream=turn_stream,
                model=model,
                override_payload=override_payload,
                api_key=api_key,
                request_id=turn_req_id,
            )

        last_norm_resp = norm_resp
        if norm_resp.latency_ms is not None:
            total_latency_ms += norm_resp.latency_ms
        last_http_status = norm_resp.http_status
        if norm_resp.error_message and first_error_message is None:
            first_error_message = norm_resp.error_message

        _append_assistant_history(history, norm_resp)

        turn_ctx = {**context, "turn_index": t_idx}
        t_assertions = evaluate_assertions(
            norm_resp,
            turn.assert_rules,
            allow_custom_checker=allow_custom_checker,
            custom_checker=turn.custom_checker,
            checker_timeout_s=turn.checker_timeout_s or case.checker_timeout_s,
            context=turn_ctx,
        )
        if t_idx == len(case.turns) - 1 and (case.assert_rules or case.custom_checker):
            case_assertions = evaluate_assertions(
                norm_resp,
                case.assert_rules,
                allow_custom_checker=allow_custom_checker,
                custom_checker=case.custom_checker,
                checker_timeout_s=case.checker_timeout_s,
                context=turn_ctx,
            )
            t_assertions.extend(case_assertions)

        t_status, t_passed, t_ft = _classify_assertions(t_assertions)
        all_assertions.extend(t_assertions)
        turn_records.append(
            {
                "turn_index": t_idx,
                "request_id": turn_req_id,
                "status": t_status,
                "passed": t_passed,
                "failure_type": t_ft,
                "skip_reason": None,
                "latency_ms": (
                    round(norm_resp.latency_ms, 3)
                    if norm_resp.latency_ms is not None
                    else None
                ),
                "http_status": norm_resp.http_status,
                "assertions": [_serialize_assertion(a) for a in t_assertions],
            }
        )
        if t_ft in ("assertion_failed", "request_error", "checker_error"):
            prior_failed = True

    completion_counter[0] += 1
    completion_seq = completion_counter[0]
    overall_status, overall_passed, overall_ft = _classify_assertions(all_assertions)
    compact_lp = _extract_compact_logprobs(last_norm_resp) if last_norm_resp else None
    tids = (
        list(last_norm_resp.token_ids)
        if last_norm_resp and last_norm_resp.token_ids is not None
        else None
    )
    content_digest = (
        compute_text_digest(last_norm_resp.content) if last_norm_resp else None
    )
    response_digest = (
        compute_text_digest(
            _canonical_json(
                {
                    "content": last_norm_resp.content,
                    "reasoning_content": last_norm_resp.reasoning_content,
                    "tool_calls": last_norm_resp.tool_calls,
                    "finish_reason": last_norm_resp.finish_reason,
                    "token_ids": last_norm_resp.token_ids,
                }
            )
        )
        if last_norm_resp
        else None
    )

    return {
        "schema_version": 1,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "concurrency_level": concurrency_level,
        "max_concurrency": concurrency_level,
        "round": round_index,
        "attempt": attempt,
        "completion_seq": completion_seq,
        "case_id": case.case_id,
        "priority": case.priority,
        "required": is_required,
        "tags": list(case.tags),
        "endpoint": case.endpoint,
        "stream": case.stream,
        "request_id": request_id,
        "request_digest": case.request_digest,
        "rule_digest": case.rule_digest,
        "effective_request": provenance.get("effective_request"),
        "seed": provenance.get("seed"),
        "sampling": provenance.get("sampling"),
        "rules": redact_secrets(case.assert_rules),
        "status": overall_status,
        "passed": overall_passed,
        "failure_type": overall_ft,
        "latency_ms": round(total_latency_ms, 3),
        "http_status": last_http_status,
        "error_message": (
            redact_log_text(first_error_message, (api_key,))
            if first_error_message
            else None
        ),
        "finish_reason": last_norm_resp.finish_reason if last_norm_resp else None,
        "token_ids": tids,
        "token_count": len(tids) if tids is not None else None,
        "logprobs": compact_lp,
        "content_length": len(last_norm_resp.content) if last_norm_resp else 0,
        "content_digest": content_digest,
        "response_digest": response_digest,
        "assertions": [_serialize_assertion(a) for a in all_assertions],
        "turns": turn_records,
    }


async def run_flaky_matrix(
    suite: BadcaseSuiteSpec,
    *,
    base_url: str,
    api_key: str = "EMPTY",
    model: str | None = None,
    details_dir: Path | None = None,
    result_dir: Path | None = None,
    run_id: str | None = None,
    concurrency_levels: Sequence[int] = (1,),
    repeat: int = 1,
    attempts_override: int | None = None,
    allow_custom_checker: bool = False,
    request_timeout_s: float = 60.0,
    override_payload: str | Mapping[str, Any] | None = None,
    repro_rate_threshold: float | None = None,
    min_valid_attempts: int = 1,
    target_rule: str | None = None,
    logprob_atol: float = 1e-2,
    logprob_rtol: float = 0.0,
    fail_on_nondeterminism: bool = False,
    golden_reference: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute badcases across independent ``repeat`` rounds, ``attempts``, and ``concurrency_levels``."""
    if repeat < 1:
        raise BadcaseConfigError(f"repeat must be >= 1, got {repeat}")
    if attempts_override is not None and attempts_override < 1:
        raise BadcaseConfigError(
            f"attempts_override must be >= 1, got {attempts_override}"
        )
    if min_valid_attempts < 1:
        raise BadcaseConfigError(
            f"min_valid_attempts must be >= 1, got {min_valid_attempts}"
        )
    if repro_rate_threshold is not None:
        if (
            isinstance(repro_rate_threshold, bool)
            or not math.isfinite(float(repro_rate_threshold))
            or float(repro_rate_threshold) < 0.0
            or float(repro_rate_threshold) > 1.0
        ):
            raise BadcaseConfigError(
                f"repro_rate_threshold must be in [0.0, 1.0], got {repro_rate_threshold!r}"
            )
    if logprob_atol < 0.0 or not math.isfinite(logprob_atol):
        raise BadcaseConfigError(f"logprob_atol must be >= 0, got {logprob_atol!r}")
    if logprob_rtol < 0.0 or not math.isfinite(logprob_rtol):
        raise BadcaseConfigError(f"logprob_rtol must be >= 0, got {logprob_rtol!r}")

    levels: list[int] = []
    for raw_c in concurrency_levels:
        if isinstance(raw_c, bool) or int(raw_c) < 1:
            raise BadcaseConfigError(
                f"concurrency_levels values must be >= 1, got {raw_c!r}"
            )
        c_int = int(raw_c)
        if c_int not in levels:
            levels.append(c_int)
    if not levels:
        raise BadcaseConfigError("concurrency_levels must contain at least one value")

    if details_dir is None:
        eff_result_dir = (
            Path(result_dir)
            if result_dir is not None
            else Path("results") / "flaky" / (suite.name or "run")
        )
        eff_details_dir = eff_result_dir / "details"
    else:
        eff_details_dir = Path(details_dir)
        eff_result_dir = (
            Path(result_dir) if result_dir is not None else eff_details_dir.parent
        )

    eff_result_dir.mkdir(parents=True, exist_ok=True)
    eff_details_dir.mkdir(parents=True, exist_ok=True)
    expected_file = eff_details_dir / "expected.json"
    cases_file = eff_details_dir / "cases.jsonl"

    base_manifest = build_expected_manifest(
        suite, rounds=repeat, attempts_override=attempts_override
    )
    manifest = dict(base_manifest)
    manifest.update(
        {
            "kind": "flaky",
            "concurrency_levels": levels,
            "repeat": repeat,
            "total_expected_records": len(levels)
            * int(base_manifest["total_expected_records"]),
            "repro_rate_threshold": repro_rate_threshold,
            "min_valid_attempts": min_valid_attempts,
            "target_rule": target_rule,
        }
    )
    # Persist expected.json BEFORE sending any HTTP requests.
    expected_file.write_text(
        json.dumps(sanitize_json_value(manifest), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    eff_run_id = run_id or f"flaky-{uuid.uuid4().hex[:12]}"
    required_ids = set(base_manifest["required_case_ids"])
    eff_attempts_map = base_manifest["expected_attempts"]
    all_records: list[dict[str, Any]] = []
    all_buckets: list[dict[str, Any]] = []
    completion_counter = [0]

    with cases_file.open("w", encoding="utf-8") as fh:
        for conc in levels:
            sem = asyncio.Semaphore(conc)
            session = _create_bench_client_session(
                max_concurrency=conc,
                api_key=api_key,
                request_timeout=request_timeout_s,
            )
            prov_by_case = {
                case.case_id: _extract_case_sampling_provenance(
                    case,
                    model=model,
                    override_payload=override_payload,
                    concurrency_level=conc,
                )
                for case in suite.cases
            }
            conc_records: list[dict[str, Any]] = []
            async with session:
                for round_idx in range(1, repeat + 1):
                    work_items: list[tuple[int, BadcaseSpec, int]] = []
                    for c_idx, case in enumerate(suite.cases):
                        cnt = int(eff_attempts_map[case.case_id])
                        for attempt in range(1, cnt + 1):
                            work_items.append((c_idx, case, attempt))

                    tasks = [
                        asyncio.create_task(
                            _execute_flaky_attempt(
                                session,
                                sem,
                                case,
                                is_required=case.case_id in required_ids,
                                run_id=eff_run_id,
                                concurrency_level=conc,
                                round_index=round_idx,
                                attempt=attempt,
                                base_url=base_url,
                                api_key=api_key,
                                model=model,
                                override_payload=override_payload,
                                allow_custom_checker=allow_custom_checker,
                                provenance=prov_by_case[case.case_id],
                                completion_counter=completion_counter,
                            )
                        )
                        for _, case, attempt in work_items
                    ]
                    if tasks:
                        raw_results = await asyncio.gather(*tasks)
                        ordered = sorted(
                            zip(work_items, raw_results),
                            key=lambda pair: (pair[0][0], pair[0][2]),
                        )
                        for _, rec in ordered:
                            sanitized_rec = sanitize_json_value(rec)
                            conc_records.append(sanitized_rec)
                            all_records.append(sanitized_rec)
                            fh.write(
                                json.dumps(sanitized_rec, ensure_ascii=False) + "\n"
                            )

            for case in suite.cases:
                c_recs = [r for r in conc_records if r["case_id"] == case.case_id]
                eff_att = int(eff_attempts_map[case.case_id])
                bucket = analyze_flaky_bucket(
                    c_recs,
                    case=case,
                    concurrency_level=conc,
                    planned_attempts=repeat * eff_att,
                    repeat=repeat,
                    attempts_per_round=eff_att,
                    repro_rate_threshold=repro_rate_threshold,
                    min_valid_attempts=min_valid_attempts,
                    target_rule=target_rule,
                    logprob_atol=logprob_atol,
                    logprob_rtol=logprob_rtol,
                    fail_on_nondeterminism=fail_on_nondeterminism,
                    provenance=prov_by_case[case.case_id],
                    golden_reference=(
                        golden_reference.get(case.case_id) if golden_reference else None
                    ),
                )
                all_buckets.append(bucket)

    summary = _aggregate_flaky_summary(
        run_id=eff_run_id,
        suite=suite,
        concurrency_levels=levels,
        repeat=repeat,
        attempts_override=attempts_override,
        repro_rate_threshold=repro_rate_threshold,
        min_valid_attempts=min_valid_attempts,
        target_rule=target_rule,
        logprob_atol=logprob_atol,
        logprob_rtol=logprob_rtol,
        fail_on_nondeterminism=fail_on_nondeterminism,
        all_records=all_records,
        buckets=all_buckets,
        result_dir=eff_result_dir,
        details_file=cases_file,
        expected_file=expected_file,
    )
    summary_file = eff_result_dir / "summary.json"
    summary_file.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary
