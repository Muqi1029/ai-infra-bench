"""Automatic hierarchical delta minimizer for badcases (Task A07)."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import math
import os
import re
import shlex
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Sequence

import yaml

from ai_infra_bench.badcase.assertions import (
    AssertionResult,
    NormalizedResponse,
    evaluate_assertions,
)
from ai_infra_bench.badcase.flaky import count_faults_by_type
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
    BadcaseTurnSpec,
    load_badcase_file,
    redact_case_for_export,
    validate_badcase_spec,
)
from ai_infra_bench.monitor.sanitize import redact_log_text, redact_secrets
from ai_infra_bench.result import (
    compute_file_digest,
    compute_text_digest,
    sanitize_json_value,
)
from ai_infra_bench.utils.client import _create_bench_client_session
from ai_infra_bench.utils.req import api_url, prepare_payload

_PROTECTED_PAYLOAD_KEYS = frozenset(
    {"model", "messages", "prompt", "temperature", "tools", "stream"}
)
_WORD_EST_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]|[^\s\w]")


class _BudgetExhausted(Exception):
    """Internal control-flow signal when max_requests budget is reached."""


class _TimeoutReached(Exception):
    """Internal control-flow signal when wall-clock timeout_s is reached."""


@dataclass(frozen=True)
class TargetSignature:
    """Exact fault signature recorded from baseline reproduction."""

    failure_type: str  # "assertion_failed" | "request_error"
    failed_rules: frozenset[str] = frozenset()
    exact_rule_match: bool = True
    http_status: int | None = None
    target_rule: str | None = None


@dataclass
class _BudgetTracker:
    """Strict HTTP request and wall-clock budget tracker."""

    max_requests: int
    verify_attempts: int
    timeout_s: float
    start_monotonic: float = field(default_factory=time.monotonic)
    requests_used: int = 0
    requests_baseline: int = 0
    requests_search: int = 0
    requests_verify: int = 0
    budget_exhausted: bool = False
    timeout_reached: bool = False

    def elapsed_s(self) -> float:
        return max(0.0, time.monotonic() - self.start_monotonic)

    def remaining_requests(self) -> int:
        return max(0, self.max_requests - self.requests_used)

    def check_timeout(self) -> None:
        if self.elapsed_s() >= self.timeout_s:
            self.timeout_reached = True
            raise _TimeoutReached("Minimization wall-clock timeout reached")

    def verify_reserve(
        self,
        *,
        concurrency: int,
        turns_count: int,
        has_background_load: bool,
    ) -> int:
        eff_verify = (
            max(self.verify_attempts, concurrency)
            if concurrency > 1 and not has_background_load
            else self.verify_attempts
        )
        return max(0, eff_verify) * max(1, turns_count)

    def ensure_search_budget(
        self,
        worst_case_requests: int,
        *,
        concurrency: int,
        turns_count: int,
        has_background_load: bool,
    ) -> None:
        self.check_timeout()
        reserve = self.verify_reserve(
            concurrency=concurrency,
            turns_count=turns_count,
            has_background_load=has_background_load,
        )
        if self.requests_used + worst_case_requests + reserve > self.max_requests:
            self.budget_exhausted = True
            raise _BudgetExhausted("Search request budget exhausted")

    def consume_request(self, phase: str) -> None:
        if self.requests_used >= self.max_requests:
            self.budget_exhausted = True
            raise _BudgetExhausted("Total request budget exhausted")
        self.requests_used += 1
        if phase == "baseline":
            self.requests_baseline += 1
        elif phase == "search":
            self.requests_search += 1
        elif phase == "verify":
            self.requests_verify += 1


@dataclass
class _EvalOutcome:
    reproduced: bool
    matched_count: int
    valid_count: int
    repro_rate: float | None
    records: list[dict[str, Any]]
    fault_counts: dict[str, Any]
    reason: str = ""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _compute_full_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _case_spec_to_dict(case: BadcaseSpec) -> dict[str, Any]:
    """Convert a validated BadcaseSpec into a self-contained mutable dict."""
    out: dict[str, Any] = {
        "case_id": case.case_id,
        "priority": case.priority,
        "endpoint": case.endpoint,
        "stream": bool(case.stream),
    }
    if case.tags:
        out["tags"] = list(case.tags)
    if case.attempts > 1:
        out["attempts"] = int(case.attempts)
    if case.description:
        out["description"] = case.description

    if case.turns:
        turns_list: list[dict[str, Any]] = []
        for turn in case.turns:
            t_dict: dict[str, Any] = {}
            if turn.payload is not None:
                t_dict["payload"] = copy.deepcopy(turn.payload)
            elif turn.user is not None:
                t_dict["user"] = turn.user
            if turn.endpoint is not None:
                t_dict["endpoint"] = turn.endpoint
            if turn.stream is not None:
                t_dict["stream"] = bool(turn.stream)
            if turn.assert_rules:
                t_dict["assert"] = copy.deepcopy(turn.assert_rules)
            if turn.custom_checker is not None:
                t_dict["custom_checker"] = turn.custom_checker
            if turn.checker_timeout_s is not None:
                t_dict["checker_timeout_s"] = float(turn.checker_timeout_s)
            turns_list.append(t_dict)
        out["turns"] = turns_list
    elif case.payload is not None:
        out["payload"] = copy.deepcopy(case.payload)

    if case.assert_rules:
        out["assert"] = copy.deepcopy(case.assert_rules)
    if case.custom_checker is not None:
        out["custom_checker"] = case.custom_checker
    if case.checker_timeout_s != 5.0:
        out["checker_timeout_s"] = float(case.checker_timeout_s)

    return redact_case_for_export(out)


def _validate_candidate_dict(case_dict: Mapping[str, Any]) -> BadcaseSpec | None:
    """Validate candidate case dict against Badcase YAML v1 schema and JSON encoding."""
    try:
        json.dumps(case_dict, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        return None
    try:
        suite = validate_badcase_spec(
            {
                "version": 1,
                "cases": [copy.deepcopy(dict(case_dict))],
            }
        )
    except BadcaseConfigError:
        return None
    return suite.cases[0]


def _request_material(case_dict: Mapping[str, Any]) -> Any:
    if "turns" in case_dict:
        return case_dict["turns"]
    return case_dict.get("payload", {})


def _case_size_bytes(case_dict: Mapping[str, Any]) -> int:
    return len(_canonical_json(_request_material(case_dict)))


def _count_messages_in_case(case_dict: Mapping[str, Any]) -> int:
    if "turns" in case_dict:
        total = 0
        for turn in case_dict["turns"]:
            if isinstance(turn, Mapping):
                p = turn.get("payload")
                if isinstance(p, Mapping) and isinstance(p.get("messages"), list):
                    total += len(p["messages"])
                else:
                    total += 1
        return total
    payload = case_dict.get("payload")
    if isinstance(payload, Mapping) and isinstance(payload.get("messages"), list):
        return len(payload["messages"])
    return 1


def _count_tools_in_case(case_dict: Mapping[str, Any]) -> int:
    total = 0
    if "turns" in case_dict:
        for turn in case_dict["turns"]:
            if isinstance(turn, Mapping):
                p = turn.get("payload")
                if isinstance(p, Mapping) and isinstance(p.get("tools"), list):
                    total += len(p["tools"])
        return total
    payload = case_dict.get("payload")
    if isinstance(payload, Mapping) and isinstance(payload.get("tools"), list):
        total += len(payload["tools"])
    return total


def _count_payload_keys_in_case(case_dict: Mapping[str, Any]) -> int:
    if "turns" in case_dict:
        total = 0
        for turn in case_dict["turns"]:
            if isinstance(turn, Mapping) and isinstance(turn.get("payload"), Mapping):
                total += len(turn["payload"])
        return total
    payload = case_dict.get("payload")
    if isinstance(payload, Mapping):
        return len(payload)
    return 0


def _count_case_stats(case_dict: Mapping[str, Any]) -> dict[str, int]:
    mat_str = _canonical_json(_request_material(case_dict))
    return {
        "chars": len(mat_str),
        "tokens_est": len(_WORD_EST_RE.findall(mat_str)),
        "turns": len(case_dict["turns"]) if "turns" in case_dict else 1,
        "messages": _count_messages_in_case(case_dict),
        "tools": _count_tools_in_case(case_dict),
        "payload_keys": _count_payload_keys_in_case(case_dict),
    }


def _turns_per_attempt(case_dict: Mapping[str, Any]) -> int:
    if "turns" in case_dict and isinstance(case_dict["turns"], list):
        return max(1, len(case_dict["turns"]))
    return 1


async def _execute_counted_attempt(
    session: Any,
    sem: asyncio.Semaphore,
    case: BadcaseSpec,
    *,
    budget: _BudgetTracker,
    phase: str,
    run_id: str,
    concurrency_level: int,
    attempt: int,
    base_url: str,
    api_key: str,
    model: str | None,
    override_payload: str | Mapping[str, Any] | None,
    allow_custom_checker: bool,
) -> dict[str, Any]:
    request_id = f"{run_id}-{phase}-c{concurrency_level}-a{attempt}"
    context = {
        "case_id": case.case_id,
        "priority": case.priority,
        "round": 1,
        "attempt": attempt,
        "concurrency_level": concurrency_level,
        "run_id": run_id,
    }

    if not case.turns:
        assert case.payload is not None
        async with sem:
            budget.check_timeout()
            budget.consume_request(phase)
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
        assertions = evaluate_assertions(
            norm_resp,
            case.assert_rules,
            allow_custom_checker=allow_custom_checker,
            custom_checker=case.custom_checker,
            checker_timeout_s=case.checker_timeout_s,
            context=context,
        )
        status, passed, failure_type = _classify_assertions(assertions)
        return sanitize_json_value(
            {
                "schema_version": 1,
                "run_id": run_id,
                "round": 1,
                "attempt": attempt,
                "max_concurrency": concurrency_level,
                "concurrency_level": concurrency_level,
                "case_id": case.case_id,
                "priority": case.priority,
                "endpoint": case.endpoint,
                "stream": case.stream,
                "request_id": request_id,
                "status": status,
                "passed": passed,
                "failure_type": failure_type,
                "http_status": norm_resp.http_status,
                "error_message": (
                    redact_log_text(norm_resp.error_message, (api_key,))
                    if norm_resp.error_message
                    else None
                ),
                "assertions": [_serialize_assertion(a) for a in assertions],
            }
        )

    history: list[dict[str, Any]] = []
    all_assertions: list[AssertionResult] = []
    prior_failed = False
    last_http_status: int | None = None
    first_error_message: str | None = None

    for t_idx, turn in enumerate(case.turns):
        if prior_failed:
            break
        turn_req_id = f"{request_id}-t{t_idx}"
        turn_payload = _build_turn_payload(turn, t_idx, history)
        turn_endpoint = turn.endpoint or case.endpoint
        turn_stream = turn.stream if turn.stream is not None else case.stream

        async with sem:
            budget.check_timeout()
            budget.consume_request(phase)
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
            t_assertions.extend(
                evaluate_assertions(
                    norm_resp,
                    case.assert_rules,
                    allow_custom_checker=allow_custom_checker,
                    custom_checker=case.custom_checker,
                    checker_timeout_s=case.checker_timeout_s,
                    context=turn_ctx,
                )
            )
        _, _, t_ft = _classify_assertions(t_assertions)
        all_assertions.extend(t_assertions)
        if t_ft in ("assertion_failed", "request_error", "checker_error"):
            prior_failed = True

    overall_status, overall_passed, overall_ft = _classify_assertions(all_assertions)
    return sanitize_json_value(
        {
            "schema_version": 1,
            "run_id": run_id,
            "round": 1,
            "attempt": attempt,
            "max_concurrency": concurrency_level,
            "concurrency_level": concurrency_level,
            "case_id": case.case_id,
            "priority": case.priority,
            "endpoint": case.endpoint,
            "stream": case.stream,
            "request_id": request_id,
            "status": overall_status,
            "passed": overall_passed,
            "failure_type": overall_ft,
            "http_status": last_http_status,
            "error_message": (
                redact_log_text(first_error_message, (api_key,))
                if first_error_message
                else None
            ),
            "assertions": [_serialize_assertion(a) for a in all_assertions],
        }
    )


async def _run_batch(
    case: BadcaseSpec,
    *,
    budget: _BudgetTracker,
    phase: str,
    run_id: str,
    base_url: str,
    api_key: str,
    model: str | None,
    override_payload: str | Mapping[str, Any] | None,
    allow_custom_checker: bool,
    request_timeout_s: float,
    attempts: int,
    concurrency: int,
    background_load_fn: Callable[..., Any] | None = None,
) -> list[dict[str, Any]]:
    eff_conc = max(1, concurrency)
    eff_attempts = max(1, attempts)
    if eff_conc > 1 and background_load_fn is None:
        eff_attempts = max(eff_attempts, eff_conc)

    sem = asyncio.Semaphore(eff_conc)
    session = _create_bench_client_session(
        max_concurrency=eff_conc,
        api_key=api_key,
        request_timeout=request_timeout_s,
    )

    bg_ctx: Any = None
    bg_task: asyncio.Task[Any] | None = None
    stop_event: asyncio.Event | None = None

    try:
        if background_load_fn is not None:
            try:
                res = background_load_fn(
                    base_url=base_url,
                    concurrency=eff_conc,
                    api_key=api_key,
                    model=model,
                )
            except TypeError:
                stop_event = asyncio.Event()
                res = background_load_fn(stop_event)

            if hasattr(res, "__aenter__"):
                bg_ctx = res
                await bg_ctx.__aenter__()
            elif asyncio.iscoroutine(res):
                bg_task = asyncio.create_task(res)
                await asyncio.sleep(0)

        async with session:
            tasks = [
                asyncio.create_task(
                    _execute_counted_attempt(
                        session,
                        sem,
                        case,
                        budget=budget,
                        phase=phase,
                        run_id=run_id,
                        concurrency_level=eff_conc,
                        attempt=idx,
                        base_url=base_url,
                        api_key=api_key,
                        model=model,
                        override_payload=override_payload,
                        allow_custom_checker=allow_custom_checker,
                    )
                )
                for idx in range(1, eff_attempts + 1)
            ]
            raw_results = await asyncio.gather(*tasks, return_exceptions=True)

        records: list[dict[str, Any]] = []
        deferred_exc: BaseException | None = None
        for item in raw_results:
            if isinstance(item, (_BudgetExhausted, _TimeoutReached)):
                deferred_exc = item
            elif isinstance(item, BaseException):
                raise item
            else:
                records.append(item)
        if deferred_exc is not None:
            raise deferred_exc
        return records
    finally:
        if bg_ctx is not None:
            await bg_ctx.__aexit__(None, None, None)
        if stop_event is not None:
            stop_event.set()
        if bg_task is not None:
            if not bg_task.done():
                bg_task.cancel()
            try:
                await bg_task
            except (asyncio.CancelledError, Exception):
                pass


def _failed_rules_for_record(rec: Mapping[str, Any]) -> frozenset[str]:
    return frozenset(
        str(a.get("rule"))
        for a in (rec.get("assertions") or [])
        if isinstance(a, Mapping) and a.get("failure_type") == "assertion_failed"
    )


def _record_matches_signature(
    rec: Mapping[str, Any],
    sig: TargetSignature,
) -> bool:
    ft = str(rec.get("failure_type") or "")
    http_status = rec.get("http_status")

    if sig.failure_type == "assertion_failed":
        if ft != "assertion_failed":
            return False
        if http_status is None or int(http_status) < 200 or int(http_status) >= 400:
            return False
        rec_rules = _failed_rules_for_record(rec)
        if not rec_rules:
            return False
        if sig.target_rule is not None:
            return sig.target_rule in rec_rules
        if sig.exact_rule_match:
            return rec_rules == sig.failed_rules
        return sig.failed_rules.issubset(rec_rules)

    if sig.failure_type == "request_error":
        if ft != "request_error":
            return False
        return http_status == sig.http_status

    return False


def _evaluate_records_against_signature(
    records: Sequence[Mapping[str, Any]],
    sig: TargetSignature,
    *,
    min_repro_rate: float | None,
) -> _EvalOutcome:
    faults = count_faults_by_type(records, planned_attempts=len(records))
    denom = faults["denominators"]
    matched = sum(1 for r in records if _record_matches_signature(r, sig))

    if sig.failure_type == "assertion_failed":
        valid = int(denom["judged_attempts"])
        rate = (matched / valid) if valid > 0 else None
        if valid <= 0:
            return _EvalOutcome(
                reproduced=False,
                matched_count=0,
                valid_count=0,
                repro_rate=None,
                records=list(records),
                fault_counts=faults,
                reason="no valid judged attempts (HTTP/checker/unverifiable errors)",
            )
    else:
        valid = len(records)
        rate = (matched / valid) if valid > 0 else None

    if matched <= 0 or rate is None:
        return _EvalOutcome(
            reproduced=False,
            matched_count=matched,
            valid_count=valid,
            repro_rate=rate,
            records=list(records),
            fault_counts=faults,
            reason="target fault signature did not reproduce",
        )

    if min_repro_rate is not None and rate + 1e-12 < min_repro_rate:
        return _EvalOutcome(
            reproduced=False,
            matched_count=matched,
            valid_count=valid,
            repro_rate=rate,
            records=list(records),
            fault_counts=faults,
            reason=f"repro rate {rate:.4f} < min_repro_rate {min_repro_rate:.4f}",
        )

    return _EvalOutcome(
        reproduced=True,
        matched_count=matched,
        valid_count=valid,
        repro_rate=rate,
        records=list(records),
        fault_counts=faults,
        reason="",
    )


def _derive_baseline_signature(
    records: Sequence[Mapping[str, Any]],
    *,
    min_repro_rate: float | None,
    target_rule: str | None,
) -> tuple[
    bool, TargetSignature | None, str | None, _EvalOutcome | None, dict[str, Any]
]:
    faults = count_faults_by_type(records, planned_attempts=len(records))
    denom = faults["denominators"]

    # Primary: assertion_failed
    if int(denom["assertion_failed_attempts"]) > 0:
        failed_recs = [
            r for r in records if str(r.get("failure_type") or "") == "assertion_failed"
        ]
        rule_sets = [_failed_rules_for_record(r) for r in failed_recs]
        nonempty_sets = [rs for rs in rule_sets if rs]
        if not nonempty_sets:
            return (
                False,
                None,
                "baseline reported assertion_failed without failing rule names",
                None,
                faults,
            )

        if target_rule is not None:
            sig = TargetSignature(
                failure_type="assertion_failed",
                failed_rules=frozenset({target_rule}),
                exact_rule_match=False,
                http_status=None,
                target_rule=target_rule,
            )
        else:
            distinct_sets = set(nonempty_sets)
            if len(distinct_sets) == 1:
                sig = TargetSignature(
                    failure_type="assertion_failed",
                    failed_rules=nonempty_sets[0],
                    exact_rule_match=True,
                    http_status=None,
                    target_rule=None,
                )
            else:
                common = frozenset.intersection(*nonempty_sets)
                union_rules = frozenset.union(*nonempty_sets)
                sig = TargetSignature(
                    failure_type="assertion_failed",
                    failed_rules=common if common else union_rules,
                    exact_rule_match=False,
                    http_status=None,
                    target_rule=None,
                )

        outcome = _evaluate_records_against_signature(
            records, sig, min_repro_rate=min_repro_rate
        )
        if not outcome.reproduced:
            return False, sig, outcome.reason, outcome, faults
        return True, sig, None, outcome, faults

    # Secondary: server HTTP 5xx crash if no assertion_failed occurred
    http_5xx_recs = [
        r
        for r in records
        if str(r.get("failure_type") or "") == "request_error"
        and r.get("http_status") is not None
        and int(r["http_status"]) >= 500
    ]
    if http_5xx_recs:
        status_code = int(http_5xx_recs[0]["http_status"])
        sig = TargetSignature(
            failure_type="request_error",
            failed_rules=frozenset(),
            exact_rule_match=False,
            http_status=status_code,
            target_rule=None,
        )
        outcome = _evaluate_records_against_signature(
            records, sig, min_repro_rate=min_repro_rate
        )
        if not outcome.reproduced:
            return False, sig, outcome.reason, outcome, faults
        return True, sig, None, outcome, faults

    # Otherwise baseline did not reproduce target badcase
    if int(denom["checker_errors"]) > 0:
        reason = "baseline failed with checker_error (e.g. custom_checker disabled or failed)"
    elif int(denom["request_errors"]) > 0:
        first_err = faults.get("first_error_sample") or {}
        http_st = first_err.get("http_status")
        err_msg = first_err.get("error_message") or "request error"
        reason = (
            f"baseline encountered request_error (http_status={http_st}): {err_msg}"
        )
    elif int(denom["unverifiable_attempts"]) > 0:
        reason = "baseline assertions were unverifiable"
    else:
        reason = "baseline passed all assertions; target fault did not reproduce"
    return False, None, reason, None, faults


def _group_message_units(
    messages: Sequence[Mapping[str, Any]]
) -> list[list[dict[str, Any]]]:
    """Group messages into valid units keeping assistant(tool_calls) + tool responses paired."""
    units: list[list[dict[str, Any]]] = []
    idx = 0
    n = len(messages)
    while idx < n:
        msg = copy.deepcopy(dict(messages[idx]))
        role = msg.get("role")
        raw_tcs = msg.get("tool_calls")
        if role == "assistant" and isinstance(raw_tcs, list) and raw_tcs:
            tc_ids = {
                str(tc["id"])
                for tc in raw_tcs
                if isinstance(tc, Mapping) and tc.get("id") is not None
            }
            group = [msg]
            j = idx + 1
            while j < n:
                nxt = messages[j]
                if nxt.get("role") != "tool":
                    break
                nxt_tc_id = nxt.get("tool_call_id")
                if tc_ids and nxt_tc_id is not None and str(nxt_tc_id) not in tc_ids:
                    break
                group.append(copy.deepcopy(dict(nxt)))
                j += 1
            units.append(group)
            idx = j
        else:
            units.append([msg])
            idx += 1
    return units


def _flatten_message_units(
    units: Sequence[Sequence[dict[str, Any]]]
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for unit in units:
        for msg in unit:
            out.append(copy.deepcopy(msg))
    return out


def _pinned_tool_names(case_dict: Mapping[str, Any]) -> set[str]:
    pinned: set[str] = set()

    def _scan_messages(msgs: Any) -> None:
        if not isinstance(msgs, list):
            return
        for msg in msgs:
            if not isinstance(msg, Mapping):
                continue
            tcs = msg.get("tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    if not isinstance(tc, Mapping):
                        continue
                    fn = tc.get("function")
                    if isinstance(fn, Mapping) and fn.get("name"):
                        pinned.add(str(fn["name"]))

    if "turns" in case_dict:
        for turn in case_dict["turns"]:
            if isinstance(turn, Mapping) and isinstance(turn.get("payload"), Mapping):
                _scan_messages(turn["payload"].get("messages"))
    elif isinstance(case_dict.get("payload"), Mapping):
        _scan_messages(case_dict["payload"].get("messages"))
    return pinned


def _tool_name(tool_obj: Any) -> str | None:
    if not isinstance(tool_obj, Mapping):
        return None
    fn = tool_obj.get("function")
    if isinstance(fn, Mapping) and fn.get("name"):
        return str(fn["name"])
    if tool_obj.get("name"):
        return str(tool_obj["name"])
    return None


def _clean_tool_choice_for_tools(
    payload: dict[str, Any], remaining_tools: Sequence[Mapping[str, Any]]
) -> None:
    if not remaining_tools:
        payload.pop("tools", None)
        payload.pop("tool_choice", None)
        payload.pop("parallel_tool_calls", None)
        return
    tc = payload.get("tool_choice")
    if isinstance(tc, Mapping):
        fn = tc.get("function")
        target_name = fn.get("name") if isinstance(fn, Mapping) else tc.get("name")
        if target_name is not None:
            names = {_tool_name(t) for t in remaining_tools}
            if str(target_name) not in names:
                payload.pop("tool_choice", None)


async def _ddmin_sequence(
    items: Sequence[Any],
    test_fn: Callable[[list[Any]], Awaitable[bool]],
    *,
    allow_empty: bool = False,
    min_items: int = 1,
) -> list[Any]:
    """Budget-aware delta debugging over a sequence."""
    current = list(items)
    if not current:
        return current
    eff_min = 0 if allow_empty else max(1, min_items)
    if len(current) <= eff_min:
        return current

    if allow_empty and await test_fn([]):
        return []

    n = 2
    while len(current) > eff_min:
        chunk_size = math.ceil(len(current) / n)
        made_progress = False

        # Try complements (removing one chunk at a time)
        for idx in range(n):
            start = idx * chunk_size
            end = min(len(current), (idx + 1) * chunk_size)
            if start >= len(current):
                break
            complement = current[:start] + current[end:]
            if len(complement) < eff_min:
                continue
            if await test_fn(complement):
                current = complement
                n = max(n - 1, 2)
                made_progress = True
                break

        if made_progress:
            continue

        # Also try individual chunks when n > 2
        if n > 2:
            for idx in range(n):
                start = idx * chunk_size
                end = min(len(current), (idx + 1) * chunk_size)
                if start >= len(current):
                    break
                chunk = current[start:end]
                if len(chunk) < eff_min or len(chunk) >= len(current):
                    continue
                if await test_fn(chunk):
                    current = chunk
                    n = 2
                    made_progress = True
                    break

        if made_progress:
            continue

        if n >= len(current):
            break
        n = min(n * 2, len(current))

    return current


def _split_paragraphs(text: str) -> list[str]:
    parts = [p for p in re.split(r"\n\s*\n+", text) if p.strip()]
    return parts if len(parts) > 1 else [p for p in text.splitlines() if p.strip()]


def _split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in re.split(r"(?<=[.!?。！？;；])\s+", text) if s.strip()]
    return parts


def _split_words(text: str) -> list[str]:
    return [w for w in text.split() if w]


def _split_subwords(word: str) -> list[str]:
    parts = [
        p for p in re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+|[^\w\s]", word) if p
    ]
    return parts if len(parts) > 1 else [word]


def _join_paragraphs(parts: Sequence[str], original: str) -> str:
    sep = "\n\n" if "\n\n" in original else "\n"
    return sep.join(parts)


def _join_sentences(parts: Sequence[str]) -> str:
    return " ".join(parts)


def _join_words(parts: Sequence[str]) -> str:
    return " ".join(parts)


def _build_curl_snippet(
    case_dict: Mapping[str, Any],
    *,
    base_url: str,
    model: str | None,
    override_payload: str | Mapping[str, Any] | None,
) -> str:
    if "turns" in case_dict and case_dict["turns"]:
        first_turn = case_dict["turns"][0]
        raw_payload = (
            first_turn["payload"]
            if "payload" in first_turn
            else {"messages": [{"role": "user", "content": first_turn["user"]}]}
        )
        endpoint = first_turn.get("endpoint") or case_dict.get(
            "endpoint", "/v1/chat/completions"
        )
        stream = (
            first_turn["stream"]
            if "stream" in first_turn
            else bool(case_dict.get("stream", False))
        )
    else:
        raw_payload = case_dict.get("payload", {})
        endpoint = case_dict.get("endpoint", "/v1/chat/completions")
        stream = bool(case_dict.get("stream", False))

    prepared = prepare_payload(
        raw_payload,
        model=model,
        override_payload=override_payload,
        stream=stream,
    )
    sanitized_payload = redact_secrets(prepared)
    body_json = json.dumps(sanitized_payload, ensure_ascii=False, indent=2)
    target_url = api_url(base_url, str(endpoint))
    return (
        f"curl -sS -X POST {shlex.quote(target_url)} \\\n"
        f"  -H 'Content-Type: application/json' \\\n"
        f'  -H "Authorization: Bearer ${{OPENAI_API_KEY:-EMPTY}}" \\\n'
        f"  -d {shlex.quote(body_json)}"
    )


def _build_repro_commands(
    *,
    cases_yaml_path: Path,
    case_id: str,
    base_url: str,
    model: str | None,
    attempts: int,
    required_concurrency: int,
    min_repro_rate: float | None,
    allow_custom_checker: bool,
) -> dict[str, Any]:
    quoted_yaml = shlex.quote(str(cases_yaml_path))
    quoted_case = shlex.quote(case_id)
    quoted_url = shlex.quote(base_url)

    badcase_parts = [
        "aib",
        "badcase",
        quoted_yaml,
        "--case-id",
        quoted_case,
        "--base-url",
        quoted_url,
        "--api-key",
        '"${OPENAI_API_KEY:-EMPTY}"',
    ]
    if model:
        badcase_parts.extend(["--model", shlex.quote(model)])
    if required_concurrency > 1:
        badcase_parts.extend(["--max-concurrency", str(required_concurrency)])
    eff_attempts = (
        max(attempts, required_concurrency) if required_concurrency > 1 else attempts
    )
    if eff_attempts > 1:
        badcase_parts.extend(["--attempts", str(eff_attempts)])
    if allow_custom_checker:
        badcase_parts.append("--allow-custom-checker")
    aib_badcase_cmd = " ".join(badcase_parts)

    flaky_parts = [
        "aib",
        "flaky",
        quoted_yaml,
        "--case-id",
        quoted_case,
        "--base-url",
        quoted_url,
        "--api-key",
        '"${OPENAI_API_KEY:-EMPTY}"',
        "--concurrency-levels",
        str(required_concurrency),
        "--attempts",
        str(eff_attempts),
    ]
    if model:
        flaky_parts.extend(["--model", shlex.quote(model)])
    if min_repro_rate is not None:
        flaky_parts.extend(["--repro-rate-threshold", f"{min_repro_rate:g}"])
    if allow_custom_checker:
        flaky_parts.append("--allow-custom-checker")
    aib_flaky_cmd = " ".join(flaky_parts)

    concurrent_cmd = aib_badcase_cmd if required_concurrency > 1 else None
    return {
        "aib_badcase": aib_badcase_cmd,
        "aib_flaky": aib_flaky_cmd,
        "concurrent_repro": concurrent_cmd,
    }


def _render_repro_sh(
    *,
    commands: Mapping[str, Any],
    curl_snippet: str,
    required_concurrency: int,
    attempts: int,
    requires_background_load: bool,
) -> str:
    primary_cmd = (
        commands["aib_flaky"]
        if (required_concurrency > 1 or attempts > 1)
        else commands["aib_badcase"]
    )
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        "# Reproduces the minimized badcase using OPENAI_API_KEY from environment.",
    ]
    if requires_background_load:
        lines.append(
            "# NOTE: This failure also required concurrent background load during reproduction."
        )
    if required_concurrency > 1:
        lines.append(
            f"# NOTE: Requires concurrency >= {required_concurrency} to reproduce."
        )
    lines.extend(
        [
            'export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"',
            "",
            'if [ "${1:-aib}" = "curl" ]; then',
            curl_snippet,
            "else",
            f"  {primary_cmd}",
            "fi",
            "",
        ]
    )
    return "\n".join(lines)


async def minimize_badcase(
    cases_yaml: str | Path | None = None,
    *,
    case_spec: BadcaseSpec | None = None,
    case_id: str | None = None,
    base_url: str = "http://127.0.0.1:30000",
    api_key: str = "EMPTY",
    model: str | None = None,
    override_payload: str | Mapping[str, Any] | None = None,
    max_requests: int = 200,
    verify_attempts: int = 2,
    attempts: int | None = None,
    min_repro_rate: float | None = None,
    concurrency: int = 1,
    min_concurrency: int = 1,
    timeout_s: float = 120.0,
    request_timeout_s: float = 30.0,
    allow_custom_checker: bool = False,
    target_rule: str | None = None,
    output_dir: str | Path | None = None,
    background_load_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Minimize a failing Badcase YAML v1 test case while preserving fault signature."""
    if max_requests < 1:
        raise BadcaseConfigError(f"max_requests must be >= 1, got {max_requests}")
    if verify_attempts < 0:
        raise BadcaseConfigError(f"verify_attempts must be >= 0, got {verify_attempts}")
    if concurrency < 1:
        raise BadcaseConfigError(f"concurrency must be >= 1, got {concurrency}")
    if min_concurrency < 1 or min_concurrency > concurrency:
        raise BadcaseConfigError(
            f"min_concurrency must be in [1, {concurrency}], got {min_concurrency}"
        )
    if timeout_s <= 0.0 or not math.isfinite(timeout_s):
        raise BadcaseConfigError(f"timeout_s must be finite > 0, got {timeout_s}")
    if min_repro_rate is not None:
        if (
            isinstance(min_repro_rate, bool)
            or not math.isfinite(min_repro_rate)
            or min_repro_rate < 0.0
            or min_repro_rate > 1.0
        ):
            raise BadcaseConfigError(
                f"min_repro_rate must be in [0.0, 1.0], got {min_repro_rate!r}"
            )

    source_path: Path | None = None
    original_sha256: str | None = None
    original_digest: str | None = None
    suite_name: str | None = None

    if case_spec is None:
        if cases_yaml is None:
            raise BadcaseConfigError("Either cases_yaml or case_spec must be provided")
        source_path = Path(cases_yaml).expanduser().resolve()
        if not source_path.is_file():
            raise BadcaseConfigError(f"Badcase file not found: {source_path}")
        original_sha256 = _compute_full_sha256(source_path)
        original_digest = compute_file_digest(source_path)
        suite = load_badcase_file(
            source_path,
            case_ids=[case_id] if case_id else None,
        )
        suite_name = suite.name
        if len(suite.cases) > 1 and case_id is None:
            avail = ", ".join(c.case_id for c in suite.cases)
            raise BadcaseConfigError(
                f"Multiple cases found in {source_path}; specify --case-id ({avail})"
            )
        target_spec = suite.cases[0]
    else:
        target_spec = case_spec

    eff_attempts = attempts if attempts is not None else max(1, target_spec.attempts)
    if eff_attempts < 1:
        raise BadcaseConfigError(f"attempts must be >= 1, got {eff_attempts}")

    run_id = f"min-{uuid.uuid4().hex[:12]}"
    original_case_dict = _case_spec_to_dict(target_spec)
    original_stats = _count_case_stats(original_case_dict)

    budget = _BudgetTracker(
        max_requests=max_requests,
        verify_attempts=verify_attempts,
        timeout_s=timeout_s,
    )

    out_path = Path(output_dir) if output_dir is not None else None
    eff_request_timeout = min(float(request_timeout_s), float(timeout_s))

    # Helper to finalize & optionally write artifacts
    def _finalize_report(
        *,
        status: str,
        stop_reason: str,
        verified: bool,
        exit_code: int,
        minimal_case_dict: dict[str, Any],
        last_verified_candidate: dict[str, Any] | None,
        target_sig: TargetSignature | None,
        baseline_info: Mapping[str, Any],
        verify_info: Mapping[str, Any],
        steps: list[dict[str, Any]],
        required_concurrency: int,
        requires_background_load: bool,
    ) -> dict[str, Any]:
        min_stats = _count_case_stats(minimal_case_dict)
        orig_chars = original_stats["chars"]
        min_chars = min_stats["chars"]
        orig_toks = original_stats["tokens_est"]
        min_toks = min_stats["tokens_est"]

        char_ratio = round(1.0 - (min_chars / orig_chars), 4) if orig_chars > 0 else 0.0
        token_ratio = round(1.0 - (min_toks / orig_toks), 4) if orig_toks > 0 else 0.0

        eff_yaml_path = (
            (out_path / "cases.yaml")
            if out_path is not None
            else Path("reduced") / "cases.yaml"
        )
        commands = _build_repro_commands(
            cases_yaml_path=eff_yaml_path,
            case_id=minimal_case_dict["case_id"],
            base_url=base_url,
            model=model,
            attempts=eff_attempts,
            required_concurrency=required_concurrency,
            min_repro_rate=min_repro_rate,
            allow_custom_checker=allow_custom_checker,
        )
        curl_snippet = _build_curl_snippet(
            minimal_case_dict,
            base_url=base_url,
            model=model,
            override_payload=override_payload,
        )
        commands["curl"] = curl_snippet

        clean_case = redact_case_for_export(minimal_case_dict)
        if required_concurrency > 1:
            clean_case["attempts"] = max(
                int(clean_case.get("attempts") or 1), required_concurrency
            )
            note = f"Requires concurrency >= {required_concurrency} to reproduce."
            if clean_case.get("description"):
                if note not in str(clean_case["description"]):
                    clean_case["description"] = f"{clean_case['description']} ({note})"
            else:
                clean_case["description"] = note
        yaml_doc = {
            "version": 1,
            "name": f"{suite_name or clean_case['case_id']}-minimized",
            "cases": [clean_case],
        }
        repro_sh_text = _render_repro_sh(
            commands=commands,
            curl_snippet=curl_snippet,
            required_concurrency=required_concurrency,
            attempts=eff_attempts,
            requires_background_load=requires_background_load,
        )

        artifacts_info: dict[str, str | None] = {
            "cases_yaml": None,
            "report_json": None,
            "repro_sh": None,
        }
        if out_path is not None:
            out_path.mkdir(parents=True, exist_ok=True)
            cases_file = out_path / "cases.yaml"
            report_file = out_path / "report.json"
            repro_file = out_path / "repro.sh"

            cases_file.write_text(
                yaml.safe_dump(yaml_doc, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
            repro_file.write_text(repro_sh_text, encoding="utf-8")
            os.chmod(repro_file, 0o755)
            artifacts_info = {
                "cases_yaml": str(cases_file),
                "report_json": str(report_file),
                "repro_sh": str(repro_file),
            }

        report: dict[str, Any] = {
            "schema_version": 1,
            "kind": "minimize",
            "run_id": run_id,
            "status": status,
            "stop_reason": stop_reason,
            "verified": verified,
            "exit_code": exit_code,
            "budget_exhausted": budget.budget_exhausted,
            "timeout_reached": budget.timeout_reached,
            "irreducible": status == "irreducible",
            "source": {
                "cases_yaml": str(source_path) if source_path is not None else None,
                "case_id": original_case_dict["case_id"],
                "original_sha256": original_sha256,
                "original_digest": original_digest,
            },
            "target_signature": (
                {
                    "failure_type": target_sig.failure_type,
                    "failed_rules": sorted(target_sig.failed_rules),
                    "exact_rule_match": target_sig.exact_rule_match,
                    "http_status": target_sig.http_status,
                    "target_rule": target_sig.target_rule,
                    "endpoint": original_case_dict["endpoint"],
                    "stream": original_case_dict["stream"],
                    "attempts": eff_attempts,
                    "min_repro_rate": min_repro_rate,
                    "concurrency": concurrency,
                    "requires_background_load": requires_background_load,
                    **baseline_info,
                }
                if target_sig is not None
                else {
                    "failure_type": None,
                    "failed_rules": [],
                    "http_status": None,
                    "target_rule": target_rule,
                    "endpoint": original_case_dict["endpoint"],
                    "stream": original_case_dict["stream"],
                    "attempts": eff_attempts,
                    "min_repro_rate": min_repro_rate,
                    "concurrency": concurrency,
                    "requires_background_load": requires_background_load,
                    **baseline_info,
                }
            ),
            "verification": dict(verify_info),
            "stats": {
                "original_chars": orig_chars,
                "minimized_chars": min_chars,
                "char_reduction_ratio": char_ratio,
                "original_tokens_est": orig_toks,
                "minimized_tokens_est": min_toks,
                "token_reduction_ratio": token_ratio,
                "original_turns": original_stats["turns"],
                "minimized_turns": min_stats["turns"],
                "original_messages": original_stats["messages"],
                "minimized_messages": min_stats["messages"],
                "original_tools": original_stats["tools"],
                "minimized_tools": min_stats["tools"],
                "original_payload_keys": original_stats["payload_keys"],
                "minimized_payload_keys": min_stats["payload_keys"],
            },
            "budget": {
                "max_requests": budget.max_requests,
                "verify_attempts_reserved": budget.verify_attempts,
                "requests_used": budget.requests_used,
                "requests_baseline": budget.requests_baseline,
                "requests_search": budget.requests_search,
                "requests_verify": budget.requests_verify,
                "elapsed_s": round(budget.elapsed_s(), 4),
                "timeout_s": budget.timeout_s,
            },
            "required_concurrency": required_concurrency,
            "requires_background_load": requires_background_load,
            "steps": steps,
            "repro_commands": commands,
            "minimal_case": clean_case,
            "last_verified_candidate": (
                redact_case_for_export(last_verified_candidate)
                if last_verified_candidate is not None
                else None
            ),
            "artifacts": artifacts_info,
        }

        def _scrub_secrets_recursive(val: Any, extra: Sequence[str]) -> Any:
            if isinstance(val, str):
                return redact_log_text(val, extra)
            if isinstance(val, Mapping):
                return {
                    str(k): _scrub_secrets_recursive(v, extra) for k, v in val.items()
                }
            if isinstance(val, list):
                return [_scrub_secrets_recursive(item, extra) for item in val]
            return val

        sanitized = sanitize_json_value(redact_secrets(report))
        extra_secs = (api_key,) if api_key and api_key != "EMPTY" else ()
        sanitized = _scrub_secrets_recursive(sanitized, extra_secs)
        if out_path is not None:
            (out_path / "report.json").write_text(
                json.dumps(sanitized, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        return sanitized

    # 1. Baseline execution
    baseline_spec = _validate_candidate_dict(original_case_dict)
    if baseline_spec is None:
        raise BadcaseConfigError("Original case failed schema validation")

    try:
        baseline_records = await _run_batch(
            baseline_spec,
            budget=budget,
            phase="baseline",
            run_id=run_id,
            base_url=base_url,
            api_key=api_key,
            model=model,
            override_payload=override_payload,
            allow_custom_checker=allow_custom_checker,
            request_timeout_s=eff_request_timeout,
            attempts=eff_attempts,
            concurrency=concurrency,
            background_load_fn=background_load_fn,
        )
    except (_BudgetExhausted, _TimeoutReached) as exc:
        return _finalize_report(
            status="not_reproduced",
            stop_reason=(
                "budget_exhausted" if isinstance(exc, _BudgetExhausted) else "timeout"
            ),
            verified=False,
            exit_code=2,
            minimal_case_dict=original_case_dict,
            last_verified_candidate=None,
            target_sig=None,
            baseline_info={"baseline_reproduced": False, "reason": str(exc)},
            verify_info={"verified": False, "reason": "baseline did not complete"},
            steps=[],
            required_concurrency=concurrency,
            requires_background_load=background_load_fn is not None,
        )

    reproduced, target_sig, fail_reason, baseline_outcome, baseline_faults = (
        _derive_baseline_signature(
            baseline_records,
            min_repro_rate=min_repro_rate,
            target_rule=target_rule,
        )
    )
    baseline_info = {
        "baseline_reproduced": reproduced,
        "baseline_repro_count": (
            baseline_outcome.matched_count if baseline_outcome is not None else 0
        ),
        "baseline_valid_count": (
            baseline_outcome.valid_count if baseline_outcome is not None else 0
        ),
        "baseline_repro_rate": (
            baseline_outcome.repro_rate if baseline_outcome is not None else None
        ),
        "baseline_counts": baseline_faults.get("denominators"),
        "reason": fail_reason,
    }

    if not reproduced or target_sig is None:
        return _finalize_report(
            status="not_reproduced",
            stop_reason="baseline_not_reproduced",
            verified=False,
            exit_code=2,
            minimal_case_dict=original_case_dict,
            last_verified_candidate=None,
            target_sig=target_sig,
            baseline_info=baseline_info,
            verify_info={"verified": False, "reason": fail_reason},
            steps=[],
            required_concurrency=concurrency,
            requires_background_load=background_load_fn is not None,
        )

    # 2. Hierarchical Delta Minimization Search
    state: dict[str, Any] = {
        "best_case": copy.deepcopy(original_case_dict),
        "last_verified_smaller": None,
        "required_concurrency": concurrency,
        "requires_background_load": background_load_fn is not None,
        "steps": [],
    }
    eval_cache: dict[tuple[str, int, bool], bool] = {}
    orig_key = (
        compute_text_digest(_canonical_json(original_case_dict)),
        concurrency,
        background_load_fn is not None,
    )
    eval_cache[orig_key] = True

    async def _try_candidate(
        cand_dict: dict[str, Any],
        *,
        stage: str,
        action: str,
        cand_concurrency: int | None = None,
        use_bg_load: bool | None = None,
    ) -> bool:
        spec = _validate_candidate_dict(cand_dict)
        if spec is None:
            return False

        eff_c = (
            cand_concurrency
            if cand_concurrency is not None
            else state["required_concurrency"]
        )
        eff_bg = (
            use_bg_load
            if use_bg_load is not None
            else state["requires_background_load"]
        )
        cache_key = (
            compute_text_digest(_canonical_json(cand_dict)),
            eff_c,
            eff_bg,
        )
        if cache_key in eval_cache:
            return eval_cache[cache_key]

        turns_cnt = _turns_per_attempt(cand_dict)
        batch_attempts = (
            max(eff_attempts, eff_c) if (eff_c > 1 and not eff_bg) else eff_attempts
        )
        worst_cost = batch_attempts * turns_cnt
        budget.ensure_search_budget(
            worst_cost,
            concurrency=eff_c,
            turns_count=_turns_per_attempt(state["best_case"]),
            has_background_load=eff_bg,
        )

        records = await _run_batch(
            spec,
            budget=budget,
            phase="search",
            run_id=run_id,
            base_url=base_url,
            api_key=api_key,
            model=model,
            override_payload=override_payload,
            allow_custom_checker=allow_custom_checker,
            request_timeout_s=eff_request_timeout,
            attempts=eff_attempts,
            concurrency=eff_c,
            background_load_fn=background_load_fn if eff_bg else None,
        )
        outcome = _evaluate_records_against_signature(
            records, target_sig, min_repro_rate=min_repro_rate
        )
        eval_cache[cache_key] = outcome.reproduced
        if outcome.reproduced:
            size_before = _case_size_bytes(state["best_case"])
            size_after = _case_size_bytes(cand_dict)
            if (
                size_after < size_before
                or eff_c < state["required_concurrency"]
                or (state["requires_background_load"] and not eff_bg)
            ):
                if size_after < _case_size_bytes(original_case_dict):
                    state["last_verified_smaller"] = copy.deepcopy(cand_dict)
                state["best_case"] = copy.deepcopy(cand_dict)
                state["required_concurrency"] = eff_c
                state["requires_background_load"] = eff_bg
                state["steps"].append(
                    {
                        "step_idx": len(state["steps"]) + 1,
                        "stage": stage,
                        "action": action,
                        "size_before": size_before,
                        "size_after": size_after,
                        "concurrency_after": eff_c,
                        "requires_background_load": eff_bg,
                        "requests_used": budget.requests_used,
                    }
                )
        return outcome.reproduced

    async def _stage1_turns_and_messages() -> None:
        # 1a. Multi-turn case.turns
        if "turns" in state["best_case"] and len(state["best_case"]["turns"]) > 1:
            orig_turns = list(state["best_case"]["turns"])

            async def _test_turns(kept: list[Any]) -> bool:
                cand = copy.deepcopy(state["best_case"])
                cand["turns"] = copy.deepcopy(kept)
                return await _try_candidate(
                    cand,
                    stage="turns",
                    action=f"keep_turns:{len(kept)}/{len(orig_turns)}",
                )

            kept_turns = await _ddmin_sequence(orig_turns, _test_turns, min_items=1)
            if len(kept_turns) < len(orig_turns):
                cand = copy.deepcopy(state["best_case"])
                cand["turns"] = copy.deepcopy(kept_turns)
                state["best_case"] = cand

        # 1b. Messages inside payload (single-turn or per-turn)
        if "turns" in state["best_case"]:
            for t_idx in range(len(state["best_case"]["turns"])):
                turn_obj = state["best_case"]["turns"][t_idx]
                p = turn_obj.get("payload")
                if not isinstance(p, Mapping) or not isinstance(
                    p.get("messages"), list
                ):
                    continue
                units = _group_message_units(p["messages"])
                if len(units) <= 1:
                    continue

                async def _test_turn_msgs(
                    kept_units: list[Any],
                    *,
                    _t_idx: int = t_idx,
                    _total: int = len(units),
                ) -> bool:
                    cand = copy.deepcopy(state["best_case"])
                    cand["turns"][_t_idx]["payload"]["messages"] = (
                        _flatten_message_units(kept_units)
                    )
                    return await _try_candidate(
                        cand,
                        stage="messages",
                        action=f"turn[{_t_idx}].keep_message_units:{len(kept_units)}/{_total}",
                    )

                await _ddmin_sequence(units, _test_turn_msgs, min_items=1)
        else:
            p = state["best_case"].get("payload")
            if isinstance(p, Mapping) and isinstance(p.get("messages"), list):
                units = _group_message_units(p["messages"])
                if len(units) > 1:

                    async def _test_msgs(
                        kept_units: list[Any], *, _total: int = len(units)
                    ) -> bool:
                        cand = copy.deepcopy(state["best_case"])
                        cand["payload"]["messages"] = _flatten_message_units(kept_units)
                        return await _try_candidate(
                            cand,
                            stage="messages",
                            action=f"keep_message_units:{len(kept_units)}/{_total}",
                        )

                    await _ddmin_sequence(units, _test_msgs, min_items=1)

    async def _minimize_tools_on_payload(
        get_payload: Callable[[dict[str, Any]], dict[str, Any] | None],
        label_prefix: str,
    ) -> None:
        cur_payload = get_payload(state["best_case"])
        if not isinstance(cur_payload, Mapping) or not isinstance(
            cur_payload.get("tools"), list
        ):
            return
        tools_list = list(cur_payload["tools"])
        if not tools_list:
            return
        pinned = _pinned_tool_names(state["best_case"])
        pinned_tools = [t for t in tools_list if _tool_name(t) in pinned]
        droppable_tools = [t for t in tools_list if _tool_name(t) not in pinned]
        if not droppable_tools:
            return

        allow_empty = True

        async def _test_tools(kept_droppable: list[Any]) -> bool:
            cand = copy.deepcopy(state["best_case"])
            p = get_payload(cand)
            if p is None:
                return False
            combined = copy.deepcopy(pinned_tools) + copy.deepcopy(kept_droppable)
            if combined:
                p["tools"] = combined
            _clean_tool_choice_for_tools(p, combined)
            return await _try_candidate(
                cand,
                stage="tools",
                action=f"{label_prefix}keep_tools:{len(combined)}/{len(tools_list)}",
            )

        await _ddmin_sequence(
            droppable_tools, _test_tools, allow_empty=allow_empty, min_items=0
        )

    async def _stage2_tools() -> None:
        if "turns" in state["best_case"]:
            for t_idx in range(len(state["best_case"]["turns"])):
                await _minimize_tools_on_payload(
                    lambda c, idx=t_idx: c["turns"][idx].get("payload"),
                    f"turn[{t_idx}].",
                )
        else:
            await _minimize_tools_on_payload(lambda c: c.get("payload"), "")

    async def _minimize_keys_on_payload(
        get_payload: Callable[[dict[str, Any]], dict[str, Any] | None],
        label_prefix: str,
    ) -> None:
        cur_payload = get_payload(state["best_case"])
        if not isinstance(cur_payload, Mapping):
            return
        opt_keys = sorted(
            k for k in cur_payload.keys() if k not in _PROTECTED_PAYLOAD_KEYS
        )
        if not opt_keys:
            return

        async def _test_keys(kept_keys: list[Any]) -> bool:
            cand = copy.deepcopy(state["best_case"])
            p = get_payload(cand)
            if p is None:
                return False
            kept_set = set(kept_keys) | _PROTECTED_PAYLOAD_KEYS
            for k in list(p.keys()):
                if k not in kept_set:
                    p.pop(k, None)
            if not p:
                return False
            return await _try_candidate(
                cand,
                stage="payload_keys",
                action=f"{label_prefix}keep_optional_keys:{len(kept_keys)}/{len(opt_keys)}",
            )

        await _ddmin_sequence(opt_keys, _test_keys, allow_empty=True)

    async def _stage3_payload_keys() -> None:
        if "turns" in state["best_case"]:
            for t_idx in range(len(state["best_case"]["turns"])):
                await _minimize_keys_on_payload(
                    lambda c, idx=t_idx: c["turns"][idx].get("payload"),
                    f"turn[{t_idx}].",
                )
        else:
            await _minimize_keys_on_payload(lambda c: c.get("payload"), "")

    async def _shrink_text_slot(
        getter: Callable[[dict[str, Any]], str | None],
        setter: Callable[[dict[str, Any], str], None],
        label: str,
    ) -> None:
        orig_text = getter(state["best_case"])
        if not isinstance(orig_text, str) or len(orig_text.strip()) <= 1:
            return

        # Level 1: paragraphs / lines
        paras = _split_paragraphs(orig_text)
        if len(paras) > 1:

            async def _test_paras(kept: list[Any]) -> bool:
                cand = copy.deepcopy(state["best_case"])
                setter(cand, _join_paragraphs(kept, orig_text))
                return await _try_candidate(
                    cand,
                    stage="text",
                    action=f"{label}:paragraphs:{len(kept)}/{len(paras)}",
                )

            await _ddmin_sequence(paras, _test_paras, min_items=1)

        # Level 2: sentences
        cur_text = getter(state["best_case"]) or ""
        sents = _split_sentences(cur_text)
        if len(sents) > 1:

            async def _test_sents(kept: list[Any]) -> bool:
                cand = copy.deepcopy(state["best_case"])
                setter(cand, _join_sentences(kept))
                return await _try_candidate(
                    cand,
                    stage="text",
                    action=f"{label}:sentences:{len(kept)}/{len(sents)}",
                )

            await _ddmin_sequence(sents, _test_sents, min_items=1)

        # Level 3: words
        cur_text = getter(state["best_case"]) or ""
        words = _split_words(cur_text)
        if len(words) > 1:

            async def _test_words(kept: list[Any]) -> bool:
                cand = copy.deepcopy(state["best_case"])
                setter(cand, _join_words(kept))
                return await _try_candidate(
                    cand,
                    stage="text",
                    action=f"{label}:words:{len(kept)}/{len(words)}",
                )

            await _ddmin_sequence(words, _test_words, min_items=1)

        # Level 4: sub-tokens on single remaining word if punctuation/markers attached
        cur_text = getter(state["best_case"]) or ""
        words = _split_words(cur_text)
        if len(words) == 1:
            subwords = _split_subwords(words[0])
            if len(subwords) > 1:

                async def _test_subwords(kept: list[Any]) -> bool:
                    cand = copy.deepcopy(state["best_case"])
                    setter(cand, "".join(kept))
                    return await _try_candidate(
                        cand,
                        stage="text",
                        action=f"{label}:subwords:{len(kept)}/{len(subwords)}",
                    )

                await _ddmin_sequence(subwords, _test_subwords, min_items=1)

    async def _stage4_text() -> None:
        if "turns" in state["best_case"]:
            for t_idx in range(len(state["best_case"]["turns"])):
                turn_obj = state["best_case"]["turns"][t_idx]
                if "user" in turn_obj:
                    await _shrink_text_slot(
                        lambda c, idx=t_idx: c["turns"][idx].get("user"),
                        lambda c, val, idx=t_idx: c["turns"][idx].__setitem__(
                            "user", val
                        ),
                        f"turn[{t_idx}].user",
                    )
                p = turn_obj.get("payload")
                if isinstance(p, Mapping):
                    if isinstance(p.get("messages"), list):
                        for m_idx in range(len(p["messages"])):
                            await _shrink_text_slot(
                                lambda c, ti=t_idx, mi=m_idx: (
                                    c["turns"][ti]["payload"]["messages"][mi].get(
                                        "content"
                                    )
                                    if isinstance(
                                        c["turns"][ti]["payload"]["messages"][mi].get(
                                            "content"
                                        ),
                                        str,
                                    )
                                    else None
                                ),
                                lambda c, val, ti=t_idx, mi=m_idx: c["turns"][ti][
                                    "payload"
                                ]["messages"][mi].__setitem__("content", val),
                                f"turn[{t_idx}].messages[{m_idx}]",
                            )
                    if isinstance(p.get("prompt"), str):
                        await _shrink_text_slot(
                            lambda c, ti=t_idx: c["turns"][ti]["payload"].get("prompt"),
                            lambda c, val, ti=t_idx: c["turns"][ti][
                                "payload"
                            ].__setitem__("prompt", val),
                            f"turn[{t_idx}].prompt",
                        )
        else:
            p = state["best_case"].get("payload")
            if isinstance(p, Mapping):
                if isinstance(p.get("messages"), list):
                    for m_idx in range(len(p["messages"])):
                        await _shrink_text_slot(
                            lambda c, mi=m_idx: (
                                c["payload"]["messages"][mi].get("content")
                                if isinstance(
                                    c["payload"]["messages"][mi].get("content"), str
                                )
                                else None
                            ),
                            lambda c, val, mi=m_idx: c["payload"]["messages"][
                                mi
                            ].__setitem__("content", val),
                            f"messages[{m_idx}]",
                        )
                if isinstance(p.get("prompt"), str):
                    await _shrink_text_slot(
                        lambda c: c["payload"].get("prompt"),
                        lambda c, val: c["payload"].__setitem__("prompt", val),
                        "prompt",
                    )

    async def _stage5_concurrency_and_bg() -> None:
        # 5a. Strip background load if not needed
        if state["requires_background_load"]:
            if await _try_candidate(
                copy.deepcopy(state["best_case"]),
                stage="background_load",
                action="strip_background_load_and_concurrency->1",
                cand_concurrency=1,
                use_bg_load=False,
            ):
                return
            if state["required_concurrency"] > 1:
                await _try_candidate(
                    copy.deepcopy(state["best_case"]),
                    stage="background_load",
                    action="strip_background_load",
                    cand_concurrency=state["required_concurrency"],
                    use_bg_load=False,
                )

        # 5b. Reduce concurrency down toward min_concurrency
        cur_c = state["required_concurrency"]
        if cur_c <= min_concurrency:
            return
        if await _try_candidate(
            copy.deepcopy(state["best_case"]),
            stage="concurrency",
            action=f"reduce_concurrency:{cur_c}->{min_concurrency}",
            cand_concurrency=min_concurrency,
        ):
            return

        # Binary search in (min_concurrency, cur_c] for smallest reproducing concurrency
        lo = min_concurrency + 1
        hi = cur_c
        while lo < hi:
            mid = (lo + hi) // 2
            ok = await _try_candidate(
                copy.deepcopy(state["best_case"]),
                stage="concurrency",
                action=f"reduce_concurrency:{state['required_concurrency']}->{mid}",
                cand_concurrency=mid,
            )
            if ok:
                hi = mid
            else:
                lo = mid + 1

    stop_reason = "converged"
    try:
        await _stage1_turns_and_messages()
        await _stage2_tools()
        await _stage3_payload_keys()
        await _stage4_text()
        await _stage5_concurrency_and_bg()
    except _BudgetExhausted:
        stop_reason = "budget_exhausted"
    except _TimeoutReached:
        stop_reason = "timeout"

    # 3. Independent Final Re-Verification using reserved budget
    final_case_dict = copy.deepcopy(state["best_case"])
    final_spec = _validate_candidate_dict(final_case_dict)
    final_conc = state["required_concurrency"]
    final_bg = state["requires_background_load"]

    if verify_attempts == 0:
        verified = True
        verify_info: dict[str, Any] = {
            "verified": True,
            "verify_attempts": 0,
            "effective_verify_attempts": 0,
            "concurrency": final_conc,
            "matched_attempts": 0,
            "valid_attempts": 0,
            "repro_rate": None,
            "reason": "verify_attempts=0; skipped final verification",
        }
    elif final_spec is None:
        verified = False
        verify_info = {
            "verified": False,
            "verify_attempts": verify_attempts,
            "effective_verify_attempts": 0,
            "concurrency": final_conc,
            "matched_attempts": 0,
            "valid_attempts": 0,
            "repro_rate": None,
            "reason": "minimal candidate failed schema validation",
        }
    else:
        remaining = budget.remaining_requests()
        turns_cnt = _turns_per_attempt(final_case_dict)
        wanted_verify_attempts = (
            max(verify_attempts, final_conc)
            if (final_conc > 1 and not final_bg)
            else verify_attempts
        )
        # Ensure we never exceed max_requests during final verification
        affordable_attempts = remaining // max(1, turns_cnt)
        eff_verify_attempts = min(wanted_verify_attempts, affordable_attempts)

        if eff_verify_attempts <= 0:
            verified = False
            budget.budget_exhausted = True
            verify_info = {
                "verified": False,
                "verify_attempts": verify_attempts,
                "effective_verify_attempts": 0,
                "concurrency": final_conc,
                "matched_attempts": 0,
                "valid_attempts": 0,
                "repro_rate": None,
                "reason": "no remaining request budget for final verification",
            }
        else:
            # Cap concurrency to eff_verify_attempts if needed when no bg load
            verify_conc = (
                min(final_conc, eff_verify_attempts) if not final_bg else final_conc
            )
            try:
                verify_records = await _run_batch(
                    final_spec,
                    budget=budget,
                    phase="verify",
                    run_id=run_id,
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    override_payload=override_payload,
                    allow_custom_checker=allow_custom_checker,
                    request_timeout_s=eff_request_timeout,
                    attempts=eff_verify_attempts,
                    concurrency=verify_conc,
                    background_load_fn=background_load_fn if final_bg else None,
                )
            except (_BudgetExhausted, _TimeoutReached) as exc:
                verified = False
                verify_info = {
                    "verified": False,
                    "verify_attempts": verify_attempts,
                    "effective_verify_attempts": eff_verify_attempts,
                    "concurrency": verify_conc,
                    "matched_attempts": 0,
                    "valid_attempts": 0,
                    "repro_rate": None,
                    "reason": f"final verification interrupted: {exc}",
                }
            else:
                v_outcome = _evaluate_records_against_signature(
                    verify_records, target_sig, min_repro_rate=min_repro_rate
                )
                verified = v_outcome.reproduced
                verify_info = {
                    "verified": verified,
                    "verify_attempts": verify_attempts,
                    "effective_verify_attempts": eff_verify_attempts,
                    "concurrency": verify_conc,
                    "matched_attempts": v_outcome.matched_count,
                    "valid_attempts": v_outcome.valid_count,
                    "repro_rate": v_outcome.repro_rate,
                    "counts": v_outcome.fault_counts.get("denominators"),
                    "reason": (
                        None
                        if verified
                        else (v_outcome.reason or "final verification failed")
                    ),
                }

    if not verified:
        status = "unverified"
        stop_reason = "final_verification_failed"
        exit_code = 2
    elif not state["steps"]:
        status = "irreducible"
        if stop_reason == "converged":
            stop_reason = "irreducible"
        exit_code = 0
    else:
        status = "minimized"
        exit_code = 0

    return _finalize_report(
        status=status,
        stop_reason=stop_reason,
        verified=verified,
        exit_code=exit_code,
        minimal_case_dict=final_case_dict,
        last_verified_candidate=state["last_verified_smaller"],
        target_sig=target_sig,
        baseline_info=baseline_info,
        verify_info=verify_info,
        steps=state["steps"],
        required_concurrency=final_conc,
        requires_background_load=final_bg,
    )
