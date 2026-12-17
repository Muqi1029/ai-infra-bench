"""Async execution engine and offline strict comparison gate for badcases."""

from __future__ import annotations

import asyncio
import copy
import json
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    import aiohttp

from ai_infra_bench.badcase.assertions import (
    AssertionResult,
    NormalizedResponse,
    evaluate_assertions,
    normalize_chat_or_completion_response,
)
from ai_infra_bench.badcase.schema import (
    BadcaseSpec,
    BadcaseSuiteSpec,
    BadcaseTurnSpec,
    build_expected_manifest,
)
from ai_infra_bench.monitor.sanitize import (
    collect_secret_strings,
    redact_log_text,
    redact_secrets,
)
from ai_infra_bench.result import compute_file_digest, sanitize_json_value
from ai_infra_bench.utils.client import _create_bench_client_session
from ai_infra_bench.utils.req import api_url, extract_error_message, prepare_payload

_PRIORITY_ORDER = {"P0": 0, "P1": 1, "P2": 2}


def _serialize_assertion(res: AssertionResult) -> dict[str, Any]:
    return sanitize_json_value(
        {
            "rule": res.rule,
            "passed": res.passed,
            "failure_type": res.failure_type,
            "expected_summary": redact_secrets(res.expected_summary),
            "actual_summary": redact_secrets(res.actual_summary),
            "detail": redact_log_text(res.detail) if res.detail else "",
        }
    )


def _classify_assertions(
    assertions: Sequence[AssertionResult],
) -> tuple[str, bool | None, str]:
    """Return ``(status, passed, failure_type)`` from a list of AssertionResults."""
    if not assertions:
        return "ok", None, "ok"
    fts = [a.failure_type for a in assertions]
    if "request_error" in fts:
        return "error", None, "request_error"
    if "checker_error" in fts:
        return "error", None, "checker_error"
    if "assertion_failed" in fts:
        return "ok", False, "assertion_failed"
    if "unverifiable" in fts:
        return "ok", None, "unverifiable"
    if all(a.passed is True for a in assertions):
        return "ok", True, "ok"
    return "ok", None, "ok"


async def _send_single_request(
    session: aiohttp.ClientSession,
    *,
    base_url: str,
    endpoint: str,
    payload: Mapping[str, Any],
    stream: bool,
    model: str | None,
    override_payload: str | Mapping[str, Any] | None,
    api_key: str,
    request_id: str,
    extra_secrets: Sequence[str] = (),
) -> NormalizedResponse:
    req_payload = prepare_payload(
        payload,
        model=model,
        override_payload=override_payload,
        stream=stream,
    )
    url = api_url(base_url, endpoint)
    headers = {"X-Request-ID": request_id}
    redaction_secrets = list(dict.fromkeys([api_key, *extra_secrets]))
    start = time.perf_counter()
    import aiohttp

    try:
        async with session.post(url, json=req_payload, headers=headers) as response:
            status_code = int(response.status)
            if not stream:
                raw_text = await response.text()
                latency_ms = (time.perf_counter() - start) * 1000.0
                try:
                    body = json.loads(raw_text)
                except json.JSONDecodeError as exc:
                    return normalize_chat_or_completion_response(
                        None,
                        http_status=status_code,
                        error_message=redact_log_text(
                            f"Invalid JSON response (HTTP {status_code}): {exc}",
                            redaction_secrets,
                        ),
                        latency_ms=latency_ms,
                        request_id=request_id,
                    )
                if status_code != 200:
                    err = extract_error_message(body) or f"HTTP {status_code}"
                    return normalize_chat_or_completion_response(
                        None,
                        http_status=status_code,
                        error_message=redact_log_text(err, redaction_secrets),
                        latency_ms=latency_ms,
                        request_id=request_id,
                    )
                return normalize_chat_or_completion_response(
                    body,
                    http_status=status_code,
                    latency_ms=latency_ms,
                    request_id=request_id,
                )

            # Streaming SSE execution reusing _iter_sse_events
            if status_code != 200:
                raw_text = (await response.text()).strip()
                latency_ms = (time.perf_counter() - start) * 1000.0
                err_msg = f"HTTP {status_code}"
                try:
                    parsed_err = json.loads(raw_text)
                    err_msg = extract_error_message(parsed_err) or err_msg
                except json.JSONDecodeError:
                    if raw_text:
                        err_msg = f"HTTP {status_code}: {raw_text[:200]}"
                return normalize_chat_or_completion_response(
                    None,
                    http_status=status_code,
                    error_message=redact_log_text(err_msg, redaction_secrets),
                    latency_ms=latency_ms,
                    request_id=request_id,
                )

            chunks: list[dict[str, Any]] = []
            non_sse_lines: list[str] = []
            saw_sse_data = False
            stream_error: str | None = None
            from ai_infra_bench.performance.core import _iter_sse_events

            async for event_type, chunk_str in _iter_sse_events(
                response, non_sse_sample=non_sse_lines
            ):
                saw_sse_data = True
                if chunk_str == "[DONE]":
                    continue
                try:
                    parsed_chunk = json.loads(chunk_str)
                except json.JSONDecodeError as exc:
                    stream_error = f"Invalid SSE JSON chunk: {exc}"
                    break
                if not isinstance(parsed_chunk, Mapping):
                    stream_error = "Invalid SSE chunk payload (expected object)"
                    break
                if event_type == "error":
                    stream_error = (
                        extract_error_message(parsed_chunk) or "SSE error event"
                    )
                    break
                if chunk_err := extract_error_message(parsed_chunk):
                    stream_error = chunk_err
                    break
                chunks.append(dict(parsed_chunk))

            latency_ms = (time.perf_counter() - start) * 1000.0
            if stream_error is not None:
                return normalize_chat_or_completion_response(
                    None,
                    http_status=status_code,
                    error_message=redact_log_text(stream_error, redaction_secrets),
                    latency_ms=latency_ms,
                    request_id=request_id,
                )
            if not saw_sse_data:
                raw_fallback = "\n".join(non_sse_lines).strip()
                if raw_fallback:
                    try:
                        parsed_fallback = json.loads(raw_fallback)
                        if isinstance(parsed_fallback, Mapping):
                            return normalize_chat_or_completion_response(
                                parsed_fallback,
                                http_status=status_code,
                                latency_ms=latency_ms,
                                request_id=request_id,
                            )
                    except json.JSONDecodeError:
                        pass
                return normalize_chat_or_completion_response(
                    None,
                    http_status=status_code,
                    error_message="Empty streaming response (no SSE data received)",
                    latency_ms=latency_ms,
                    request_id=request_id,
                )
            return normalize_chat_or_completion_response(
                chunks,
                http_status=status_code,
                latency_ms=latency_ms,
                request_id=request_id,
            )
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
        latency_ms = (time.perf_counter() - start) * 1000.0
        err_detail = str(exc) or type(exc).__name__
        return normalize_chat_or_completion_response(
            None,
            http_status=None,
            error_message=redact_log_text(
                f"{type(exc).__name__}: {err_detail}", redaction_secrets
            ),
            latency_ms=latency_ms,
            request_id=request_id,
        )


def _append_assistant_history(
    history: list[dict[str, Any]], norm_resp: NormalizedResponse
) -> None:
    assistant_msg: dict[str, Any] = {
        "role": "assistant",
        "content": (
            norm_resp.content if norm_resp.content or not norm_resp.tool_calls else None
        ),
    }
    if norm_resp.tool_calls:
        assistant_msg["tool_calls"] = copy.deepcopy(norm_resp.tool_calls)
    if isinstance(norm_resp.raw_response, Mapping):
        choices = norm_resp.raw_response.get("choices") or []
        if choices and isinstance(choices[0], Mapping):
            raw_msg = choices[0].get("message")
            if isinstance(raw_msg, Mapping) and "tool_call_id" in raw_msg:
                assistant_msg["tool_call_id"] = raw_msg["tool_call_id"]
    history.append(assistant_msg)


def _build_turn_payload(
    turn: BadcaseTurnSpec,
    turn_idx: int,
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    if turn.user is not None:
        history.append({"role": "user", "content": turn.user})
        return {"messages": copy.deepcopy(history)}
    assert turn.payload is not None
    payload = copy.deepcopy(turn.payload)
    if "messages" in payload and isinstance(payload["messages"], list):
        if turn_idx == 0:
            history[:] = copy.deepcopy(payload["messages"])
        else:
            history.extend(copy.deepcopy(payload["messages"]))
        payload["messages"] = copy.deepcopy(history)
    return payload


async def _execute_single_attempt(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    case: BadcaseSpec,
    *,
    is_required: bool,
    run_id: str,
    round_index: int,
    attempt: int,
    base_url: str,
    api_key: str,
    model: str | None,
    override_payload: str | Mapping[str, Any] | None,
    allow_custom_checker: bool,
    extra_secrets: Sequence[str] = (),
) -> dict[str, Any]:
    request_id = f"{run_id}-r{round_index}-{case.case_id}-a{attempt}"
    redaction_secrets = list(dict.fromkeys([api_key, *extra_secrets]))
    context = {
        "case_id": case.case_id,
        "priority": case.priority,
        "round": round_index,
        "attempt": attempt,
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
                extra_secrets=redaction_secrets,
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
                "round": round_index,
                "attempt": attempt,
                "case_id": case.case_id,
                "priority": case.priority,
                "required": is_required,
                "tags": list(case.tags),
                "endpoint": case.endpoint,
                "stream": case.stream,
                "request_id": request_id,
                "request_digest": case.request_digest,
                "rule_digest": case.rule_digest,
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
                    redact_log_text(norm_resp.error_message, redaction_secrets)
                    if norm_resp.error_message
                    else None
                ),
                "assertions": [_serialize_assertion(a) for a in assertions],
            }
        )

    # Multi-turn sequential execution
    history: list[dict[str, Any]] = []
    turn_records: list[dict[str, Any]] = []
    all_assertions: list[AssertionResult] = []
    prior_failed = False
    total_latency_ms = 0.0
    last_http_status: int | None = None
    first_error_message: str | None = None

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
                extra_secrets=redaction_secrets,
            )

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
        # Apply case-level assertions on the final turn if configured.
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

    overall_status, overall_passed, overall_ft = _classify_assertions(all_assertions)
    return sanitize_json_value(
        {
            "schema_version": 1,
            "run_id": run_id,
            "round": round_index,
            "attempt": attempt,
            "case_id": case.case_id,
            "priority": case.priority,
            "required": is_required,
            "tags": list(case.tags),
            "endpoint": case.endpoint,
            "stream": case.stream,
            "request_id": request_id,
            "request_digest": case.request_digest,
            "rule_digest": case.rule_digest,
            "rules": redact_secrets(case.assert_rules),
            "status": overall_status,
            "passed": overall_passed,
            "failure_type": overall_ft,
            "latency_ms": round(total_latency_ms, 3),
            "http_status": last_http_status,
            "error_message": (
                redact_log_text(first_error_message, redaction_secrets)
                if first_error_message
                else None
            ),
            "assertions": [_serialize_assertion(a) for a in all_assertions],
            "turns": turn_records,
        }
    )


async def execute_badcases(
    suite: BadcaseSuiteSpec,
    *,
    base_url: str,
    api_key: str = "EMPTY",
    model: str | None = None,
    details_dir: Path,
    run_id: str | None = None,
    round_index: int = 1,
    rounds: int = 1,
    max_concurrency: int = 1,
    allow_custom_checker: bool = False,
    request_timeout_s: float = 60.0,
    attempts_override: int | None = None,
    override_payload: str | Mapping[str, Any] | None = None,
    extra_headers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Execute a pre-validated badcase suite and write manifest + JSONL details."""
    details_path_obj = Path(details_dir)
    details_path_obj.mkdir(parents=True, exist_ok=True)
    expected_file = details_path_obj / "expected.json"
    cases_file = details_path_obj / "cases.jsonl"

    manifest = build_expected_manifest(
        suite, rounds=rounds, attempts_override=attempts_override
    )
    # Persist expected.json BEFORE any HTTP request is sent.
    expected_file.write_text(
        json.dumps(sanitize_json_value(manifest), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    eff_run_id = run_id or f"badcase-{uuid.uuid4().hex[:12]}"
    required_ids = set(manifest["required_case_ids"])
    eff_attempts_map = manifest["expected_attempts"]

    sem = asyncio.Semaphore(max(1, max_concurrency))
    secret_strings = collect_secret_strings(
        {"api_key": api_key, "headers": extra_headers}
    )
    session_kwargs: dict[str, Any] = {}
    if extra_headers:
        session_kwargs["extra_headers"] = extra_headers
    session = _create_bench_client_session(
        max_concurrency=max(1, max_concurrency),
        api_key=api_key,
        request_timeout=request_timeout_s,
        **session_kwargs,
    )

    work_items: list[tuple[int, BadcaseSpec, int]] = []
    for c_idx, case in enumerate(suite.cases):
        cnt = int(eff_attempts_map[case.case_id])
        for attempt in range(1, cnt + 1):
            work_items.append((c_idx, case, attempt))

    records: list[dict[str, Any]] = []
    async with session:
        tasks = [
            asyncio.create_task(
                _execute_single_attempt(
                    session,
                    sem,
                    case,
                    is_required=case.case_id in required_ids,
                    run_id=eff_run_id,
                    round_index=round_index,
                    attempt=attempt,
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    override_payload=override_payload,
                    allow_custom_checker=allow_custom_checker,
                    extra_secrets=secret_strings,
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
            records = [rec for _, rec in ordered]

    write_mode = "w" if round_index == 1 else "a"
    with cases_file.open(write_mode, encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    total_attempts = len(records)
    passed_attempts = sum(1 for r in records if r.get("passed") is True)
    failed_attempts = sum(
        1 for r in records if r.get("failure_type") == "assertion_failed"
    )
    request_errors = sum(1 for r in records if r.get("failure_type") == "request_error")
    checker_errors = sum(1 for r in records if r.get("failure_type") == "checker_error")
    unverifiable_attempts = sum(
        1 for r in records if r.get("failure_type") == "unverifiable"
    )
    observed_only_attempts = sum(
        1 for r in records if r.get("failure_type") == "ok" and r.get("passed") is None
    )
    skipped_turns = sum(
        sum(1 for t in (r.get("turns") or []) if t.get("status") == "skipped")
        for r in records
    )

    infra_or_checker_errors = request_errors + checker_errors
    if total_attempts == 0 or infra_or_checker_errors >= total_attempts:
        exec_status = "error"
    elif infra_or_checker_errors > 0:
        exec_status = "partial"
    else:
        exec_status = "ok"

    req_records = [r for r in records if r.get("required")]
    if not req_records:
        required_passed: bool | None = None
    elif any(r.get("passed") is False for r in req_records):
        required_passed = False
    elif any(r.get("passed") is None for r in req_records):
        required_passed = None
    else:
        required_passed = True

    if failed_attempts > 0 or required_passed is False:
        overall_passed: bool | None = False
    elif (
        exec_status != "ok"
        or unverifiable_attempts > 0
        or passed_attempts == 0
        or (bool(req_records) and required_passed is None)
    ):
        overall_passed = None
    else:
        overall_passed = True

    rel_details = f"{details_path_obj.name}/{cases_file.name}"
    rel_expected = f"{details_path_obj.name}/{expected_file.name}"

    case_summaries: list[dict[str, Any]] = []
    for case in suite.cases:
        c_recs = [r for r in records if r["case_id"] == case.case_id]
        c_fts = [r.get("failure_type") for r in c_recs]
        if any(ft == "assertion_failed" for ft in c_fts):
            c_passed: bool | None = False
        elif c_recs and all(r.get("passed") is True for r in c_recs):
            c_passed = True
        else:
            c_passed = None
        case_summaries.append(
            {
                "case_id": case.case_id,
                "priority": case.priority,
                "required": case.case_id in required_ids,
                "attempts": len(c_recs),
                "passed": c_passed,
                "request_digest": case.request_digest,
                "rule_digest": case.rule_digest,
            }
        )

    return sanitize_json_value(
        {
            "schema_version": 1,
            "run_id": eff_run_id,
            "round": round_index,
            "rounds": rounds,
            "status": exec_status,
            "passed": overall_passed,
            "required_passed": required_passed,
            "counts": {
                "total_cases": len(suite.cases),
                "total_attempts": total_attempts,
                "passed_attempts": passed_attempts,
                "failed_attempts": failed_attempts,
                "request_errors": request_errors,
                "checker_errors": checker_errors,
                "unverifiable_attempts": unverifiable_attempts,
                "observed_only_attempts": observed_only_attempts,
                "skipped_turns": skipped_turns,
            },
            "details_path": rel_details,
            "details_digest": compute_file_digest(cases_file),
            "expected_path": rel_expected,
            "expected_digest": compute_file_digest(expected_file),
            "cases": case_summaries,
        }
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        parsed = json.loads(s)
        if isinstance(parsed, dict):
            rows.append(parsed)
    return rows


def _resolve_side_artifacts(
    records: Sequence[Mapping[str, Any]] | None,
    side_dir: str | Path | None,
    side_name: str,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    manifest: dict[str, Any] | None = None
    rows: list[dict[str, Any]] = []

    raw_list = [dict(r) for r in (records or [])]
    summary_rec = next(
        (
            r
            for r in raw_list
            if "details_path" in r
            or "expected_path" in r
            or (
                isinstance(r.get("summary"), Mapping)
                and ("details_path" in r["summary"] or "expected_path" in r["summary"])
            )
        ),
        None,
    )
    summary_paths: Mapping[str, Any] = (
        summary_rec["summary"]
        if summary_rec
        and isinstance(summary_rec.get("summary"), Mapping)
        and (
            "details_path" in summary_rec["summary"]
            or "expected_path" in summary_rec["summary"]
        )
        else (summary_rec or {})
    )
    case_rows = [r for r in raw_list if "case_id" in r and "attempt" in r]

    inferred_dir = next(
        (r.get("_source_dir") for r in raw_list if r.get("_source_dir")), None
    )
    resolved_dir = side_dir if side_dir is not None else inferred_dir
    dir_path = Path(resolved_dir) if resolved_dir is not None else None
    if dir_path is not None:
        exp_candidates = []
        if summary_paths.get("expected_path"):
            exp_candidates.append(dir_path / str(summary_paths["expected_path"]))
        exp_candidates.extend(
            [dir_path / "expected.json", dir_path / "details" / "expected.json"]
        )
        exp_file = next((p for p in exp_candidates if p.is_file()), None)
        if exp_file is None:
            errors.append(f"{side_name}: missing expected.json in {dir_path}")
        else:
            try:
                manifest = json.loads(exp_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                errors.append(f"{side_name}: unreadable expected.json: {exc}")

        if case_rows:
            rows = case_rows
        else:
            det_candidates = []
            if summary_paths.get("details_path"):
                det_candidates.append(dir_path / str(summary_paths["details_path"]))
            det_candidates.extend(
                [dir_path / "cases.jsonl", dir_path / "details" / "cases.jsonl"]
            )
            det_file = next((p for p in det_candidates if p.is_file()), None)
            if det_file is None:
                errors.append(f"{side_name}: missing cases.jsonl in {dir_path}")
            else:
                try:
                    rows = _read_jsonl(det_file)
                except (OSError, json.JSONDecodeError) as exc:
                    errors.append(f"{side_name}: unreadable cases.jsonl: {exc}")
    else:
        rows = case_rows
        inline_manifest = next(
            (
                r.get("expected_manifest")
                or (r.get("summary") or {}).get("expected_manifest")
                for r in raw_list
                if isinstance(r.get("expected_manifest"), Mapping)
                or (
                    isinstance(r.get("summary"), Mapping)
                    and isinstance(r["summary"].get("expected_manifest"), Mapping)
                )
            ),
            None,
        )
        if inline_manifest is not None:
            manifest = dict(inline_manifest)
        if any(r.get("_cases_file_missing") for r in raw_list):
            errors.append(f"{side_name}: missing cases artifact file")

    return manifest, rows, errors


def _index_and_reconcile_side(
    manifest: Mapping[str, Any] | None,
    rows: Sequence[Mapping[str, Any]],
    side_name: str,
) -> tuple[
    dict[tuple[str, int, int], Mapping[str, Any]], list[str], list[dict[str, Any]]
]:
    incomplete_reasons: list[str] = []
    duplicate_records: list[dict[str, Any]] = []
    indexed: dict[tuple[str, int, int], Mapping[str, Any]] = {}

    for row in rows:
        cid = row.get("case_id")
        rnd = row.get("round", 1)
        att = row.get("attempt", 1)
        if not cid or isinstance(rnd, bool) or isinstance(att, bool):
            incomplete_reasons.append(
                f"{side_name}: malformed record missing case_id/round/attempt"
            )
            continue
        key = (str(cid), int(rnd), int(att))
        if key in indexed:
            duplicate_records.append(
                {
                    "side": side_name,
                    "case_id": key[0],
                    "round": key[1],
                    "attempt": key[2],
                }
            )
        else:
            indexed[key] = row

    if duplicate_records:
        incomplete_reasons.append(
            f"{side_name}: duplicate non-attempt record(s) found: {len(duplicate_records)}"
        )

    if manifest is not None:
        exp_rounds = int(manifest.get("expected_rounds") or 1)
        exp_attempts_map = manifest.get("expected_attempts") or {}
        exp_cases = manifest.get("cases") or []
        for entry in exp_cases:
            cid = str(entry.get("case_id"))
            att_count = int(exp_attempts_map.get(cid, entry.get("attempts", 1)))
            for r in range(1, exp_rounds + 1):
                for a in range(1, att_count + 1):
                    if (cid, r, a) not in indexed:
                        incomplete_reasons.append(
                            f"{side_name}: missing expected record ({cid}, round={r}, attempt={a})"
                        )

    return indexed, incomplete_reasons, duplicate_records


def _aggregate_case_side(
    case_rows: Sequence[Mapping[str, Any]],
) -> tuple[bool | None, str]:
    if not case_rows:
        return None, "missing"
    fts = [str(r.get("failure_type") or "ok") for r in case_rows]
    if any(ft == "request_error" for ft in fts):
        return None, "request_error"
    if any(ft == "checker_error" for ft in fts):
        return None, "checker_error"
    if any(
        r.get("passed") is False or ft == "assertion_failed"
        for r, ft in zip(case_rows, fts)
    ):
        return False, "assertion_failed"
    if any(
        r.get("passed") is None or ft == "unverifiable" for r, ft in zip(case_rows, fts)
    ):
        return None, "unverifiable"
    return True, "ok"


def compare_badcase_runs(
    baseline_records: Sequence[Mapping[str, Any]] | None,
    candidate_records: Sequence[Mapping[str, Any]] | None,
    *,
    base_dir: str | Path | None = None,
    cand_dir: str | Path | None = None,
    required_priorities: Sequence[str] = ("P0",),
    required_case_ids: Sequence[str] | None = None,
    fail_on_regression: bool = True,
) -> dict[str, Any]:
    """Compare baseline and candidate badcase runs with strict P0 and completeness gates."""
    req_prios = set(required_priorities)
    explicit_req_ids = set(required_case_ids or ())

    base_manifest, base_rows, base_art_errs = _resolve_side_artifacts(
        baseline_records, base_dir, "baseline"
    )
    cand_manifest, cand_rows, cand_art_errs = _resolve_side_artifacts(
        candidate_records, cand_dir, "candidate"
    )

    base_idx, base_inc, base_dups = _index_and_reconcile_side(
        base_manifest, base_rows, "baseline"
    )
    cand_idx, cand_inc, cand_dups = _index_and_reconcile_side(
        cand_manifest, cand_rows, "candidate"
    )

    incomplete_reasons: list[str] = []
    incomplete_reasons.extend(base_art_errs)
    incomplete_reasons.extend(cand_art_errs)
    incomplete_reasons.extend(base_inc)
    incomplete_reasons.extend(cand_inc)
    duplicate_records = base_dups + cand_dups

    all_case_ids: set[str] = set(explicit_req_ids)
    case_meta: dict[str, dict[str, Any]] = {}

    for m in (base_manifest, cand_manifest):
        if not m:
            continue
        for cid in m.get("required_case_ids") or []:
            explicit_req_ids.add(str(cid))
        for entry in m.get("cases") or []:
            cid = str(entry["case_id"])
            all_case_ids.add(cid)
            meta = case_meta.setdefault(cid, {})
            meta.setdefault("priority", entry.get("priority", "P1"))
            if entry.get("required"):
                explicit_req_ids.add(cid)

    for r in list(base_rows) + list(cand_rows):
        cid = str(r.get("case_id") or "")
        if not cid:
            continue
        all_case_ids.add(cid)
        meta = case_meta.setdefault(cid, {})
        if "priority" in r:
            meta.setdefault("priority", r["priority"])
        if r.get("required") is True:
            explicit_req_ids.add(cid)

    missing_cases: list[dict[str, Any]] = []
    digest_mismatches: list[dict[str, Any]] = []

    if not all_case_ids:
        incomplete_reasons.append(
            "no badcase records or expected cases found on either side"
        )

    per_case_results: list[dict[str, Any]] = []
    sorted_case_ids = sorted(
        all_case_ids,
        key=lambda c: (
            _PRIORITY_ORDER.get(str(case_meta.get(c, {}).get("priority", "P1")), 9),
            c,
        ),
    )

    for cid in sorted_case_ids:
        prio = str(case_meta.get(cid, {}).get("priority") or "P1")
        is_req = prio in req_prios or cid in explicit_req_ids

        b_rows = [row for (k_cid, _, _), row in base_idx.items() if k_cid == cid]
        c_rows = [row for (k_cid, _, _), row in cand_idx.items() if k_cid == cid]

        b_missing = len(b_rows) == 0
        c_missing = len(c_rows) == 0
        if b_missing or c_missing:
            missing_cases.append(
                {
                    "case_id": cid,
                    "priority": prio,
                    "required": is_req,
                    "missing_in": (
                        "both"
                        if (b_missing and c_missing)
                        else ("baseline" if b_missing else "candidate")
                    ),
                }
            )
            incomplete_reasons.append(
                f"missing case_id={cid!r} (required={is_req}) in "
                + (
                    "both baseline and candidate"
                    if (b_missing and c_missing)
                    else ("baseline" if b_missing else "candidate")
                )
            )

        b_req_digests = {
            r.get("request_digest") for r in b_rows if r.get("request_digest")
        }
        c_req_digests = {
            r.get("request_digest") for r in c_rows if r.get("request_digest")
        }
        b_rule_digests = {r.get("rule_digest") for r in b_rows if r.get("rule_digest")}
        c_rule_digests = {r.get("rule_digest") for r in c_rows if r.get("rule_digest")}
        if b_req_digests and c_req_digests and b_req_digests != c_req_digests:
            digest_mismatches.append(
                {
                    "case_id": cid,
                    "field": "request_digest",
                    "baseline": sorted(b_req_digests),
                    "candidate": sorted(c_req_digests),
                }
            )
            incomplete_reasons.append(
                f"case_id={cid!r} request_digest mismatch between sides"
            )
        if b_rule_digests and c_rule_digests and b_rule_digests != c_rule_digests:
            digest_mismatches.append(
                {
                    "case_id": cid,
                    "field": "rule_digest",
                    "baseline": sorted(b_rule_digests),
                    "candidate": sorted(c_rule_digests),
                }
            )
            incomplete_reasons.append(
                f"case_id={cid!r} rule_digest mismatch between sides"
            )

        b_keys = {(int(r.get("round", 1)), int(r.get("attempt", 1))) for r in b_rows}
        c_keys = {(int(r.get("round", 1)), int(r.get("attempt", 1))) for r in c_rows}
        if not b_missing and not c_missing and b_keys != c_keys:
            incomplete_reasons.append(
                f"case_id={cid!r} round/attempt mismatch: baseline={sorted(b_keys)} vs candidate={sorted(c_keys)}"
            )

        b_passed, b_ft = _aggregate_case_side(b_rows)
        c_passed, c_ft = _aggregate_case_side(c_rows)

        if is_req and c_passed is None and not c_missing:
            incomplete_reasons.append(
                f"required case_id={cid!r} candidate outcome is unverifiable/errored ({c_ft})"
            )

        if b_passed is None or c_passed is None:
            change = "unverifiable"
        elif b_passed and c_passed:
            change = "unchanged"
        elif not b_passed and c_passed:
            change = "improved"
        elif b_passed and not c_passed:
            change = "regressed"
        else:
            change = "both_wrong"

        per_case_results.append(
            {
                "case_id": cid,
                "priority": prio,
                "required": is_req,
                "baseline_passed": b_passed,
                "candidate_passed": c_passed,
                "baseline_failure_type": b_ft,
                "candidate_failure_type": c_ft,
                "change": change,
            }
        )

    # Deduplicate reasons while preserving order
    dedup_reasons = list(dict.fromkeys(incomplete_reasons))

    req_failures = [
        c["case_id"]
        for c in per_case_results
        if c["required"] and c["candidate_passed"] is False
    ]
    non_req_regressions = [
        c["case_id"]
        for c in per_case_results
        if not c["required"] and c["change"] == "regressed"
    ]

    if dedup_reasons:
        status = "incomplete"
        verdict = "incomplete"
        passed: bool | None = None
        exit_code = 2
    elif req_failures:
        status = "complete"
        verdict = "fail"
        passed = False
        exit_code = 1
    elif fail_on_regression and non_req_regressions:
        status = "complete"
        verdict = "fail"
        passed = False
        exit_code = 1
    else:
        status = "complete"
        verdict = "pass"
        passed = True
        exit_code = 0

    def _acc(rows_key: str) -> float | None:
        vals = [c[rows_key] for c in per_case_results if c[rows_key] is not None]
        if not vals:
            return None
        return round(sum(1 for v in vals if v is True) / len(vals), 4)

    return sanitize_json_value(
        {
            "schema_version": 1,
            "status": status,
            "verdict": verdict,
            "passed": passed,
            "exit_code": exit_code,
            "required_priorities": list(required_priorities),
            "required_case_ids": sorted(explicit_req_ids),
            "required_failures": req_failures,
            "non_required_regressions": non_req_regressions,
            "baseline_accuracy": _acc("baseline_passed"),
            "candidate_accuracy": _acc("candidate_passed"),
            "missing_cases": missing_cases,
            "duplicate_records": duplicate_records,
            "digest_mismatches": digest_mismatches,
            "incomplete_reasons": dedup_reasons,
            "cases": per_case_results,
        }
    )
