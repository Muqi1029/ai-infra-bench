"""Response normalization and assertion evaluation for custom badcases."""

from __future__ import annotations

import asyncio
import concurrent.futures
import importlib
import inspect
import json
import math
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping, Sequence

from ai_infra_bench.correctness.logits_io import (
    _extract_chat_logprobs,
    _extract_legacy_completion_logprobs,
)
from ai_infra_bench.correctness.logits_math import (
    LogProbResult,
    TokenLogProb,
    TopLogProb,
    _parse_token_bytes,
    compare_results,
)
from ai_infra_bench.utils.req import extract_error_message

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]|[^\s\w]")
_NUMBER_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?")
_BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")
_JSON_TYPES_PY = {
    "object": dict,
    "array": list,
    "string": str,
    "boolean": bool,
    "null": type(None),
}


@dataclass
class NormalizedResponse:
    """Normalized model response across chat/completions and streaming/non-streaming."""

    content: str
    reasoning_content: str
    tool_calls: list[dict[str, Any]]
    finish_reason: str | None
    token_ids: list[int] | None
    logprobs: dict[str, Any] | None
    raw_response: dict[str, Any] | None
    http_status: int | None
    error_message: str | None
    latency_ms: float | None
    request_id: str | None = None


@dataclass
class AssertionResult:
    """Single assertion rule evaluation outcome."""

    rule: str
    passed: bool | None
    failure_type: str  # "ok"|"assertion_failed"|"unverifiable"|"checker_error"|"request_error"|"skipped"
    expected_summary: Any
    actual_summary: Any
    detail: str = ""


def _preview_text(text: str, limit: int = 160) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _is_int_list(value: Any) -> bool:
    return isinstance(value, list) and all(
        isinstance(x, int) and not isinstance(x, bool) for x in value
    )


def _extract_token_ids_from_dict(data: Mapping[str, Any]) -> list[int] | None:
    candidates: list[Any] = [data.get("token_ids"), data.get("output_ids")]
    meta = data.get("meta_info")
    if isinstance(meta, Mapping):
        candidates.append(meta.get("output_ids"))
        candidates.append(meta.get("token_ids"))
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
        c0 = choices[0]
        candidates.extend([c0.get("token_ids"), c0.get("output_ids")])
        c_meta = c0.get("meta_info")
        if isinstance(c_meta, Mapping):
            candidates.extend([c_meta.get("output_ids"), c_meta.get("token_ids")])
        lp = c0.get("logprobs")
        if isinstance(lp, Mapping):
            candidates.append(lp.get("token_ids"))
    for cand in candidates:
        if _is_int_list(cand):
            return list(cand)
    return None


def _normalize_tool_call_dict(tc: Mapping[str, Any]) -> dict[str, Any]:
    fn = tc.get("function")
    fn_dict = fn if isinstance(fn, Mapping) else {}
    args = fn_dict.get("arguments", "")
    if isinstance(args, Mapping):
        args_str = json.dumps(args, ensure_ascii=False, sort_keys=True)
    elif args is None:
        args_str = ""
    else:
        args_str = str(args)
    out: dict[str, Any] = {
        "type": str(tc.get("type") or "function"),
        "function": {
            "name": str(fn_dict.get("name") or ""),
            "arguments": args_str,
        },
    }
    if tc.get("id") is not None:
        out["id"] = str(tc["id"])
    if tc.get("index") is not None and isinstance(tc.get("index"), int):
        out["index"] = tc["index"]
    return out


def _iter_tool_call_deltas(chunks: Sequence[Any]) -> list[Mapping[str, Any]]:
    deltas: list[Mapping[str, Any]] = []
    for item in chunks:
        if isinstance(item, str):
            s = item.strip()
            if not s or s == "[DONE]":
                continue
            try:
                item = json.loads(s)
            except json.JSONDecodeError:
                continue
        if isinstance(item, list):
            for sub in item:
                if isinstance(sub, Mapping):
                    deltas.append(sub)
            continue
        if not isinstance(item, Mapping):
            continue
        if "choices" in item:
            choices = item.get("choices") or []
            if choices and isinstance(choices[0], Mapping):
                c0 = choices[0]
                delta = c0.get("delta")
                if isinstance(delta, Mapping) and isinstance(
                    delta.get("tool_calls"), list
                ):
                    for sub in delta["tool_calls"]:
                        if isinstance(sub, Mapping):
                            deltas.append(sub)
                msg = c0.get("message")
                if isinstance(msg, Mapping) and isinstance(msg.get("tool_calls"), list):
                    for sub in msg["tool_calls"]:
                        if isinstance(sub, Mapping):
                            deltas.append(sub)
        elif "function" in item or "index" in item or "id" in item:
            deltas.append(item)
    return deltas


def merge_streaming_tool_calls(chunks: Sequence[Any]) -> list[dict[str, Any]]:
    """Merge streaming tool_calls deltas cleanly by ``(index, id)``.

    Handles parallel tool calls arriving interleaved or out-of-order by index,
    while preserving argument fragment order within each logical tool call.
    """
    deltas = _iter_tool_call_deltas(chunks)
    if not deltas:
        return []

    slots: list[dict[str, Any]] = []
    key_to_slot: dict[tuple[int | None, str | None], int] = {}
    index_to_last_slot: dict[int, int] = {}
    id_to_slot: dict[str, int] = {}

    for order, delta in enumerate(deltas):
        raw_idx = delta.get("index")
        idx: int | None = (
            raw_idx
            if isinstance(raw_idx, int) and not isinstance(raw_idx, bool)
            else None
        )
        raw_id = delta.get("id")
        tc_id: str | None = str(raw_id) if isinstance(raw_id, str) and raw_id else None

        slot_idx: int | None = None
        if idx is not None and tc_id is not None:
            if (idx, tc_id) in key_to_slot:
                slot_idx = key_to_slot[(idx, tc_id)]
            elif (idx, None) in key_to_slot:
                slot_idx = key_to_slot.pop((idx, None))
                slots[slot_idx]["id"] = tc_id
                key_to_slot[(idx, tc_id)] = slot_idx
                id_to_slot[tc_id] = slot_idx
            elif tc_id in id_to_slot:
                slot_idx = id_to_slot[tc_id]
                old_idx = slots[slot_idx]["index"]
                if old_idx is None:
                    slots[slot_idx]["index"] = idx
                    key_to_slot.pop((None, tc_id), None)
                    key_to_slot[(idx, tc_id)] = slot_idx
                    index_to_last_slot[idx] = slot_idx
            else:
                slot_idx = len(slots)
                slots.append(
                    {
                        "order": order,
                        "index": idx,
                        "id": tc_id,
                        "type": "function",
                        "name": "",
                        "args_parts": [],
                    }
                )
                key_to_slot[(idx, tc_id)] = slot_idx
                index_to_last_slot[idx] = slot_idx
                id_to_slot[tc_id] = slot_idx
        elif idx is not None:
            if idx in index_to_last_slot:
                slot_idx = index_to_last_slot[idx]
            else:
                slot_idx = len(slots)
                slots.append(
                    {
                        "order": order,
                        "index": idx,
                        "id": None,
                        "type": "function",
                        "name": "",
                        "args_parts": [],
                    }
                )
                key_to_slot[(idx, None)] = slot_idx
                index_to_last_slot[idx] = slot_idx
        elif tc_id is not None:
            if tc_id in id_to_slot:
                slot_idx = id_to_slot[tc_id]
            else:
                slot_idx = len(slots)
                slots.append(
                    {
                        "order": order,
                        "index": None,
                        "id": tc_id,
                        "type": "function",
                        "name": "",
                        "args_parts": [],
                    }
                )
                key_to_slot[(None, tc_id)] = slot_idx
                id_to_slot[tc_id] = slot_idx
        else:
            if slots:
                slot_idx = len(slots) - 1
            else:
                slot_idx = 0
                slots.append(
                    {
                        "order": order,
                        "index": 0,
                        "id": None,
                        "type": "function",
                        "name": "",
                        "args_parts": [],
                    }
                )
                key_to_slot[(0, None)] = 0
                index_to_last_slot[0] = 0

        slot = slots[slot_idx]
        if delta.get("type"):
            slot["type"] = str(delta["type"])
        fn = delta.get("function")
        if isinstance(fn, Mapping):
            name = fn.get("name")
            if isinstance(name, str) and name:
                if not slot["name"]:
                    slot["name"] = name
            args = fn.get("arguments")
            if isinstance(args, Mapping):
                slot["args_parts"].append(
                    json.dumps(args, ensure_ascii=False, sort_keys=True)
                )
            elif args is not None and args != "":
                slot["args_parts"].append(str(args))

    slots.sort(
        key=lambda s: (
            s["index"] if s["index"] is not None else 10**9,
            s["order"],
        )
    )
    merged: list[dict[str, Any]] = []
    for pos, slot in enumerate(slots):
        item: dict[str, Any] = {
            "index": slot["index"] if slot["index"] is not None else pos,
            "type": slot["type"],
            "function": {
                "name": slot["name"],
                "arguments": "".join(slot["args_parts"]),
            },
        }
        if slot["id"] is not None:
            item["id"] = slot["id"]
        merged.append(item)
    return merged


def normalize_chat_or_completion_response(
    raw_resp_or_chunks: Any,
    *,
    http_status: int | None = 200,
    error_message: str | None = None,
    latency_ms: float | None = None,
    request_id: str | None = None,
) -> NormalizedResponse:
    """Normalize a non-streaming response dict or streaming SSE chunk sequence."""
    if raw_resp_or_chunks is None:
        return NormalizedResponse(
            content="",
            reasoning_content="",
            tool_calls=[],
            finish_reason=None,
            token_ids=None,
            logprobs=None,
            raw_response=None,
            http_status=http_status,
            error_message=error_message,
            latency_ms=latency_ms,
            request_id=request_id,
        )

    if isinstance(raw_resp_or_chunks, Mapping):
        raw = dict(raw_resp_or_chunks)
        err = error_message or extract_error_message(raw)
        choices = raw.get("choices") or []
        c0 = choices[0] if choices and isinstance(choices[0], Mapping) else {}
        finish_reason = c0.get("finish_reason")
        if isinstance(finish_reason, Mapping):
            finish_reason = str(finish_reason.get("type") or "") or None
        elif finish_reason is not None:
            finish_reason = str(finish_reason)

        content = ""
        reasoning_content = ""
        tool_calls: list[dict[str, Any]] = []
        if isinstance(c0.get("message"), Mapping):
            msg = c0["message"]
            if msg.get("content") is not None:
                content = str(msg["content"])
            reasoning_val = msg.get("reasoning_content") or msg.get("reasoning")
            if reasoning_val is not None:
                reasoning_content = str(reasoning_val)
            raw_tcs = msg.get("tool_calls")
            if isinstance(raw_tcs, list):
                tool_calls = [
                    _normalize_tool_call_dict(tc)
                    for tc in raw_tcs
                    if isinstance(tc, Mapping)
                ]
        elif "text" in c0 and c0.get("text") is not None:
            content = str(c0["text"])

        logprobs = c0.get("logprobs")
        if not isinstance(logprobs, Mapping):
            raw_lp = raw.get("logprobs")
            logprobs = dict(raw_lp) if isinstance(raw_lp, Mapping) else None
        else:
            logprobs = dict(logprobs)

        token_ids = _extract_token_ids_from_dict(raw)
        return NormalizedResponse(
            content=content,
            reasoning_content=reasoning_content,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            token_ids=token_ids,
            logprobs=logprobs,
            raw_response=raw,
            http_status=http_status,
            error_message=err,
            latency_ms=latency_ms,
            request_id=request_id or (str(raw["id"]) if raw.get("id") else None),
        )

    # Streaming sequence of SSE chunks or JSON lines
    parsed_chunks: list[dict[str, Any]] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason: str | None = None
    err = error_message
    chunk_token_ids: list[int] = []
    final_token_ids: list[int] | None = None
    chat_lp_content: list[dict[str, Any]] = []
    legacy_tokens: list[Any] = []
    legacy_lps: list[Any] = []
    legacy_top_lps: list[Any] = []
    legacy_offsets: list[Any] = []
    has_legacy_lp = False
    resp_id = request_id

    for item in raw_resp_or_chunks:
        if isinstance(item, str):
            s = item.strip()
            if not s or s == "[DONE]":
                continue
            try:
                chunk = json.loads(s)
            except json.JSONDecodeError:
                continue
        elif isinstance(item, Mapping):
            chunk = dict(item)
        else:
            continue
        parsed_chunks.append(chunk)
        if resp_id is None and chunk.get("id"):
            resp_id = str(chunk["id"])
        if err is None:
            err = extract_error_message(chunk)

        tids = _extract_token_ids_from_dict(chunk)
        if tids is not None:
            # meta_info.output_ids is typically cumulative on the final chunk;
            # delta/choice token_ids in incremental chunks are concatenated.
            meta = chunk.get("meta_info")
            choices = chunk.get("choices") or []
            c_meta = (
                choices[0].get("meta_info")
                if choices and isinstance(choices[0], Mapping)
                else None
            )
            if isinstance(meta, Mapping) or isinstance(c_meta, Mapping):
                final_token_ids = tids
            else:
                chunk_token_ids.extend(tids)

        choices = chunk.get("choices") or []
        if not choices or not isinstance(choices[0], Mapping):
            continue
        c0 = choices[0]
        if fr := c0.get("finish_reason"):
            if isinstance(fr, Mapping):
                finish_reason = str(fr.get("type") or "") or finish_reason
            else:
                finish_reason = str(fr)

        if "text" in c0 and c0.get("text") is not None:
            content_parts.append(str(c0["text"]))

        delta = c0.get("delta")
        if isinstance(delta, Mapping):
            if delta.get("content") is not None:
                content_parts.append(str(delta["content"]))
            r_piece = delta.get("reasoning_content") or delta.get("reasoning")
            if r_piece is not None:
                reasoning_parts.append(str(r_piece))

        lp = c0.get("logprobs")
        if isinstance(lp, Mapping):
            if isinstance(lp.get("content"), list):
                for entry in lp["content"]:
                    if isinstance(entry, Mapping):
                        chat_lp_content.append(dict(entry))
            if isinstance(lp.get("tokens"), list) and isinstance(
                lp.get("token_logprobs"), list
            ):
                has_legacy_lp = True
                legacy_tokens.extend(lp["tokens"])
                legacy_lps.extend(lp["token_logprobs"])
                if isinstance(lp.get("top_logprobs"), list):
                    legacy_top_lps.extend(lp["top_logprobs"])
                if isinstance(lp.get("text_offset"), list):
                    legacy_offsets.extend(lp["text_offset"])

    tool_calls = merge_streaming_tool_calls(parsed_chunks)
    merged_logprobs: dict[str, Any] | None = None
    if chat_lp_content:
        merged_logprobs = {"content": chat_lp_content}
    elif has_legacy_lp:
        merged_logprobs = {
            "tokens": legacy_tokens,
            "token_logprobs": legacy_lps,
        }
        if legacy_top_lps:
            merged_logprobs["top_logprobs"] = legacy_top_lps
        if legacy_offsets:
            merged_logprobs["text_offset"] = legacy_offsets

    resolved_token_ids = (
        final_token_ids
        if final_token_ids is not None
        else (chunk_token_ids if chunk_token_ids else None)
    )
    return NormalizedResponse(
        content="".join(content_parts),
        reasoning_content="".join(reasoning_parts),
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        token_ids=resolved_token_ids,
        logprobs=merged_logprobs,
        raw_response={"chunks": parsed_chunks} if parsed_chunks else None,
        http_status=http_status,
        error_message=err,
        latency_ms=latency_ms,
        request_id=resp_id,
    )


def _strict_json_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return len(a) == len(b) and all(
            k in b and _strict_json_equal(v, b[k]) for k, v in a.items()
        )
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_strict_json_equal(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def _dict_matches(
    actual: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    exact: bool = False,
) -> tuple[bool, str]:
    if exact or len(expected) == 0:
        if len(actual) != len(expected):
            return (
                False,
                f"argument keys mismatch: expected {sorted(expected.keys())}, got {sorted(actual.keys())}",
            )
    for key, exp_val in expected.items():
        if key not in actual:
            return False, f"missing argument key {key!r}"
        act_val = actual[key]
        if isinstance(exp_val, Mapping) and isinstance(act_val, Mapping):
            sub_ok, sub_detail = _dict_matches(act_val, exp_val, exact=exact)
            if not sub_ok:
                return False, f"{key}.{sub_detail}"
        elif not _strict_json_equal(act_val, exp_val):
            return False, f"argument {key!r}: expected {exp_val!r}, got {act_val!r}"
    return True, ""


def _parse_tool_call_args(tc: Mapping[str, Any]) -> tuple[str, Any, str | None]:
    fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
    name = str(fn.get("name") or "")
    raw_args = fn.get("arguments")
    if isinstance(raw_args, Mapping):
        return name, dict(raw_args), None
    if raw_args is None:
        return name, None, "tool arguments missing"
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return name, {}, None
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return name, None, f"invalid tool arguments JSON: {exc}"
        return name, parsed, None
    return name, raw_args, None


def _matches_json_type(instance: Any, expected_type: str) -> bool:
    if expected_type == "integer":
        return isinstance(instance, int) and not isinstance(instance, bool)
    if expected_type == "number":
        return (
            isinstance(instance, (int, float))
            and not isinstance(instance, bool)
            and math.isfinite(float(instance))
        )
    py_t = _JSON_TYPES_PY.get(expected_type)
    if py_t is None:
        return True
    if expected_type == "string":
        return isinstance(instance, str)
    return isinstance(instance, py_t)


def _validate_json_schema_py(
    instance: Any, schema: Mapping[str, Any], path: str = "$"
) -> str | None:
    """Deterministic pure-Python JSON Schema subset validator (returns error or None)."""
    if "const" in schema and not _strict_json_equal(instance, schema["const"]):
        return f"{path}: expected const {schema['const']!r}, got {instance!r}"

    if "enum" in schema:
        if not any(_strict_json_equal(instance, item) for item in schema["enum"]):
            return f"{path}: value {instance!r} not in enum {schema['enum']!r}"

    if "type" in schema:
        allowed_types = (
            [schema["type"]]
            if isinstance(schema["type"], str)
            else list(schema["type"])
        )
        if not any(_matches_json_type(instance, t) for t in allowed_types):
            return f"{path}: expected type {schema['type']!r}, got {type(instance).__name__}"

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < int(schema["minLength"]):
            return f"{path}: length {len(instance)} < minLength {schema['minLength']}"
        if "maxLength" in schema and len(instance) > int(schema["maxLength"]):
            return f"{path}: length {len(instance)} > maxLength {schema['maxLength']}"

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            return f"{path}: {instance} < minimum {schema['minimum']}"
        if "maximum" in schema and instance > schema["maximum"]:
            return f"{path}: {instance} > maximum {schema['maximum']}"
        if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
            return (
                f"{path}: {instance} <= exclusiveMinimum {schema['exclusiveMinimum']}"
            )
        if "exclusiveMaximum" in schema and instance >= schema["exclusiveMaximum"]:
            return (
                f"{path}: {instance} >= exclusiveMaximum {schema['exclusiveMaximum']}"
            )

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < int(schema["minItems"]):
            return f"{path}: items {len(instance)} < minItems {schema['minItems']}"
        if "maxItems" in schema and len(instance) > int(schema["maxItems"]):
            return f"{path}: items {len(instance)} > maxItems {schema['maxItems']}"
        items_schema = schema.get("items")
        if isinstance(items_schema, Mapping):
            for idx, item in enumerate(instance):
                err = _validate_json_schema_py(item, items_schema, f"{path}[{idx}]")
                if err:
                    return err
        elif isinstance(items_schema, list):
            for idx, sub in enumerate(items_schema):
                if idx < len(instance):
                    err = _validate_json_schema_py(instance[idx], sub, f"{path}[{idx}]")
                    if err:
                        return err

    if isinstance(instance, Mapping):
        for req_key in schema.get("required") or []:
            if req_key not in instance:
                return f"{path}: missing required property {req_key!r}"
        props = schema.get("properties") or {}
        add_props = schema.get("additionalProperties", True)
        for key, val in instance.items():
            if key in props:
                err = _validate_json_schema_py(val, props[key], f"{path}.{key}")
                if err:
                    return err
            elif add_props is False:
                return f"{path}: unexpected additional property {key!r}"
            elif isinstance(add_props, Mapping):
                err = _validate_json_schema_py(val, add_props, f"{path}.{key}")
                if err:
                    return err

    for sub_key in ("allOf", "anyOf", "oneOf"):
        if sub_key in schema:
            sub_list = schema[sub_key]
            errors = [_validate_json_schema_py(instance, sub, path) for sub in sub_list]
            passed_count = sum(1 for e in errors if e is None)
            if sub_key == "allOf" and passed_count != len(sub_list):
                return next(e for e in errors if e is not None)
            if sub_key == "anyOf" and passed_count == 0:
                return f"{path}: failed all branches in anyOf"
            if sub_key == "oneOf" and passed_count != 1:
                return f"{path}: matched {passed_count} branches in oneOf (expected 1)"

    return None


def _extract_numeric_token(text: str) -> str | None:
    stripped = text.strip()
    if not stripped:
        return None
    boxed = _BOXED_RE.findall(stripped)
    candidate_text = boxed[-1].strip() if boxed else stripped
    matches = _NUMBER_RE.findall(candidate_text)
    if not matches:
        return None
    return matches[-1].replace(",", "")


def _check_no_repetition(
    text: str, *, window_tokens: int, ngram_size: int, max_repeats: int
) -> tuple[bool, int, int]:
    tokens = _TOKEN_RE.findall(text)
    if len(tokens) < ngram_size:
        return True, 0, len(tokens)
    max_seen = 0
    if len(tokens) <= window_tokens:
        windows = [tokens]
    else:
        windows = [
            tokens[i : i + window_tokens]
            for i in range(0, len(tokens) - window_tokens + 1)
        ]
    for win in windows:
        counts: dict[tuple[str, ...], int] = {}
        for i in range(0, len(win) - ngram_size + 1):
            ng = tuple(win[i : i + ngram_size])
            cnt = counts.get(ng, 0) + 1
            counts[ng] = cnt
            if cnt > max_seen:
                max_seen = cnt
    return max_seen <= max_repeats, max_seen, len(tokens)


def _check_no_garbled(text: str) -> str | None:
    if "\ufffd" in text:
        return "replacement character U+FFFD detected"
    bad_ctrl = 0
    unusual_run = 0
    for ch in text:
        code = ord(ch)
        cat = unicodedata.category(ch)
        if cat == "Cc" and ch not in ("\t", "\n", "\r"):
            bad_ctrl += 1
        if cat in ("Cs", "Co", "Cn") or (code < 32 and ch not in ("\t", "\n", "\r")):
            unusual_run += 1
            if unusual_run >= 4:
                return "abnormal non-printable character run detected"
        else:
            unusual_run = 0
    if bad_ctrl > 0:
        return f"control characters detected (count={bad_ctrl})"
    return None


def _build_reference_logprobs(golden_cfg: Mapping[str, Any]) -> LogProbResult:
    tokens: list[TokenLogProb] = []
    for item in golden_cfg["reference_tokens"]:
        top_cands = tuple(
            TopLogProb(
                str(c["token"]),
                float(c["logprob"]),
                _parse_token_bytes(c.get("bytes")),
            )
            for c in (item.get("top_logprobs") or [])
        )
        tokens.append(
            TokenLogProb(
                str(item["token"]),
                float(item["logprob"]),
                top_cands,
                _parse_token_bytes(item.get("bytes")),
            )
        )
    return LogProbResult(
        base_url="golden_reference",
        tokens=tuple(tokens),
        mode=str(golden_cfg.get("mode") or "generate"),
        endpoint=str(golden_cfg.get("endpoint") or "/v1/chat/completions"),
    )


def _extract_target_logprobs(norm_resp: NormalizedResponse) -> LogProbResult | None:
    lp = norm_resp.logprobs
    if not isinstance(lp, Mapping):
        return None
    if isinstance(lp.get("content"), list) and lp["content"]:
        tokens = _extract_chat_logprobs("candidate", lp["content"])
        return LogProbResult(
            base_url="candidate",
            tokens=tokens,
            finish_reason=norm_resp.finish_reason,
        )
    if isinstance(lp.get("tokens"), list) and isinstance(
        lp.get("token_logprobs"), list
    ):
        tokens = _extract_legacy_completion_logprobs(
            "candidate",
            {"text": norm_resp.content},
            lp,
        )
        return LogProbResult(
            base_url="candidate",
            tokens=tokens,
            endpoint="/v1/completions",
            finish_reason=norm_resp.finish_reason,
        )
    return None


def _run_custom_checker(
    checker_ref: str,
    norm_resp: NormalizedResponse,
    *,
    allow_custom_checker: bool,
    checker_timeout_s: float,
    context: Mapping[str, Any] | None,
) -> AssertionResult:
    if not allow_custom_checker:
        return AssertionResult(
            rule="custom_checker",
            passed=None,
            failure_type="checker_error",
            expected_summary=checker_ref,
            actual_summary="checker_forbidden",
            detail="checker_forbidden: custom_checker is disabled; pass allow_custom_checker=True in local CLI",
        )
    try:
        mod_name, fn_name = checker_ref.split(":", 1)
        module = importlib.import_module(mod_name)
        fn = getattr(module, fn_name)
        if not callable(fn):
            raise TypeError(f"{checker_ref} is not callable")
    except Exception as exc:
        return AssertionResult(
            rule="custom_checker",
            passed=None,
            failure_type="checker_error",
            expected_summary=checker_ref,
            actual_summary=type(exc).__name__,
            detail=f"failed to load custom_checker {checker_ref}: {exc}",
        )

    def _invoke() -> Any:
        sig = inspect.signature(fn)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.VAR_POSITIONAL,
            )
        ]
        if len(params) >= 2 or any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in params
        ):
            res = fn(norm_resp, dict(context or {}))
        else:
            res = fn(norm_resp)
        if inspect.isawaitable(res):
            return asyncio.run(res)
        return res

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_invoke)
    try:
        raw_out = future.result(timeout=checker_timeout_s)
    except concurrent.futures.TimeoutError:
        future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        return AssertionResult(
            rule="custom_checker",
            passed=None,
            failure_type="checker_error",
            expected_summary=checker_ref,
            actual_summary="timeout",
            detail=f"custom_checker timed out after {checker_timeout_s}s",
        )
    except Exception as exc:
        executor.shutdown(wait=False)
        return AssertionResult(
            rule="custom_checker",
            passed=None,
            failure_type="checker_error",
            expected_summary=checker_ref,
            actual_summary=type(exc).__name__,
            detail=f"custom_checker raised {type(exc).__name__}: {exc}",
        )
    else:
        executor.shutdown(wait=True)

    if isinstance(raw_out, AssertionResult):
        return raw_out
    if isinstance(raw_out, bool):
        return AssertionResult(
            rule="custom_checker",
            passed=raw_out,
            failure_type="ok" if raw_out else "assertion_failed",
            expected_summary=checker_ref,
            actual_summary=raw_out,
            detail="" if raw_out else f"custom_checker {checker_ref} returned False",
        )
    if isinstance(raw_out, Mapping):
        passed = raw_out.get("passed")
        if passed is not None and not isinstance(passed, bool):
            return AssertionResult(
                rule="custom_checker",
                passed=None,
                failure_type="checker_error",
                expected_summary=checker_ref,
                actual_summary=repr(raw_out),
                detail="custom_checker dict 'passed' must be bool or None",
            )
        default_ft = (
            "ok"
            if passed is True
            else ("assertion_failed" if passed is False else "unverifiable")
        )
        return AssertionResult(
            rule="custom_checker",
            passed=passed,
            failure_type=str(raw_out.get("failure_type") or default_ft),
            expected_summary=raw_out.get("expected_summary", checker_ref),
            actual_summary=raw_out.get("actual_summary", passed),
            detail=str(raw_out.get("detail") or ""),
        )
    return AssertionResult(
        rule="custom_checker",
        passed=None,
        failure_type="checker_error",
        expected_summary=checker_ref,
        actual_summary=type(raw_out).__name__,
        detail=f"custom_checker returned unsupported type {type(raw_out).__name__}",
    )


def evaluate_assertions(
    norm_resp: NormalizedResponse,
    assert_cfg: Mapping[str, Any] | None,
    *,
    allow_custom_checker: bool = False,
    custom_checker: str | None = None,
    allow_normalize_whitespace: bool = False,
    checker_timeout_s: float = 5.0,
    context: Mapping[str, Any] | None = None,
) -> list[AssertionResult]:
    """Evaluate all configured assertion rules against a normalized response."""
    if norm_resp.error_message or (
        norm_resp.http_status is not None and norm_resp.http_status >= 400
    ):
        return [
            AssertionResult(
                rule="request",
                passed=None,
                failure_type="request_error",
                expected_summary="HTTP 200 without error",
                actual_summary=f"http_status={norm_resp.http_status}",
                detail=norm_resp.error_message or f"HTTP {norm_resp.http_status}",
            )
        ]

    cfg = dict(assert_cfg or {})
    results: list[AssertionResult] = []
    norm_ws = bool(cfg.get("normalize_whitespace", allow_normalize_whitespace))

    if "non_empty" in cfg or "allow_empty" in cfg:
        require_non_empty = bool(cfg.get("non_empty")) or (
            cfg.get("allow_empty") is False
        )
        if require_non_empty:
            ok = bool(norm_resp.content.strip())
            results.append(
                AssertionResult(
                    rule="non_empty",
                    passed=ok,
                    failure_type="ok" if ok else "assertion_failed",
                    expected_summary={"non_empty": True},
                    actual_summary={"length": len(norm_resp.content.strip())},
                    detail="" if ok else "empty_output",
                )
            )

    if "exact" in cfg:
        exact_val = cfg["exact"]
        local_norm_ws = norm_ws
        if isinstance(exact_val, Mapping):
            expected_str = str(exact_val["value"])
            if "normalize_whitespace" in exact_val:
                local_norm_ws = bool(exact_val["normalize_whitespace"])
        else:
            expected_str = str(exact_val)
        actual_cmp = (
            " ".join(norm_resp.content.split()) if local_norm_ws else norm_resp.content
        )
        expected_cmp = " ".join(expected_str.split()) if local_norm_ws else expected_str
        ok = actual_cmp == expected_cmp
        results.append(
            AssertionResult(
                rule="exact",
                passed=ok,
                failure_type="ok" if ok else "assertion_failed",
                expected_summary={
                    "exact": expected_str,
                    "normalize_whitespace": local_norm_ws,
                },
                actual_summary=_preview_text(norm_resp.content),
                detail="" if ok else "exact mismatch",
            )
        )

    if "contains" in cfg:
        items = (
            [cfg["contains"]]
            if isinstance(cfg["contains"], str)
            else list(cfg["contains"])
        )
        missing = [s for s in items if s not in norm_resp.content]
        ok = not missing
        results.append(
            AssertionResult(
                rule="contains",
                passed=ok,
                failure_type="ok" if ok else "assertion_failed",
                expected_summary=items,
                actual_summary=_preview_text(norm_resp.content),
                detail="" if ok else f"missing substrings: {missing!r}",
            )
        )

    if "not_contains" in cfg:
        items = (
            [cfg["not_contains"]]
            if isinstance(cfg["not_contains"], str)
            else list(cfg["not_contains"])
        )
        found = [s for s in items if s in norm_resp.content]
        ok = not found
        results.append(
            AssertionResult(
                rule="not_contains",
                passed=ok,
                failure_type="ok" if ok else "assertion_failed",
                expected_summary={"excluded": items},
                actual_summary={"found": found},
                detail="" if ok else f"forbidden substrings found: {found!r}",
            )
        )

    if "regex" in cfg:
        patterns = (
            [cfg["regex"]] if isinstance(cfg["regex"], str) else list(cfg["regex"])
        )
        unmatched = [p for p in patterns if re.search(p, norm_resp.content) is None]
        ok = not unmatched
        results.append(
            AssertionResult(
                rule="regex",
                passed=ok,
                failure_type="ok" if ok else "assertion_failed",
                expected_summary=patterns,
                actual_summary=_preview_text(norm_resp.content),
                detail="" if ok else f"regex did not match: {unmatched!r}",
            )
        )

    if "not_regex" in cfg:
        patterns = (
            [cfg["not_regex"]]
            if isinstance(cfg["not_regex"], str)
            else list(cfg["not_regex"])
        )
        matched = [p for p in patterns if re.search(p, norm_resp.content) is not None]
        ok = not matched
        results.append(
            AssertionResult(
                rule="not_regex",
                passed=ok,
                failure_type="ok" if ok else "assertion_failed",
                expected_summary={"excluded_regex": patterns},
                actual_summary={"matched": matched},
                detail="" if ok else f"forbidden regex matched: {matched!r}",
            )
        )

    if "numeric_tolerance" in cfg:
        nt = cfg["numeric_tolerance"]
        exp_val = nt["expected"]
        atol = float(nt.get("atol", 0.0))
        rtol = float(nt.get("rtol", 0.0))
        num_str = _extract_numeric_token(norm_resp.content)
        if num_str is None:
            results.append(
                AssertionResult(
                    rule="numeric_tolerance",
                    passed=False,
                    failure_type="assertion_failed",
                    expected_summary=dict(nt),
                    actual_summary=_preview_text(norm_resp.content),
                    detail="no numeric value found in response",
                )
            )
        else:
            try:
                act_dec = Decimal(num_str)
                exp_dec = Decimal(str(exp_val))
                tol_dec = Decimal(str(atol)) + Decimal(str(rtol)) * abs(exp_dec)
                diff_dec = abs(act_dec - exp_dec)
                ok = diff_dec <= tol_dec
                actual_num = float(act_dec)
            except (InvalidOperation, ValueError):
                actual_num = float(num_str)
                ok = math.isfinite(actual_num) and (
                    abs(actual_num - float(exp_val))
                    <= atol + rtol * abs(float(exp_val))
                )
            results.append(
                AssertionResult(
                    rule="numeric_tolerance",
                    passed=ok,
                    failure_type="ok" if ok else "assertion_failed",
                    expected_summary=dict(nt),
                    actual_summary={"parsed_value": actual_num},
                    detail=(
                        ""
                        if ok
                        else f"value {actual_num} outside tolerance around {exp_val} (atol={atol}, rtol={rtol})"
                    ),
                )
            )

    if cfg.get("no_repetition"):
        rep_cfg = cfg["no_repetition"]
        if isinstance(rep_cfg, Mapping):
            win = int(rep_cfg.get("window_tokens", 32))
            ngram = int(rep_cfg.get("ngram_size", 4))
            max_rep = int(rep_cfg.get("max_repeats", 3))
        else:
            win, ngram, max_rep = 32, 4, 3
        ok, max_seen, tok_count = _check_no_repetition(
            norm_resp.content,
            window_tokens=win,
            ngram_size=ngram,
            max_repeats=max_rep,
        )
        results.append(
            AssertionResult(
                rule="no_repetition",
                passed=ok,
                failure_type="ok" if ok else "assertion_failed",
                expected_summary={
                    "window_tokens": win,
                    "ngram_size": ngram,
                    "max_repeats": max_rep,
                },
                actual_summary={
                    "max_ngram_count": max_seen,
                    "token_count": tok_count,
                },
                detail=(
                    ""
                    if ok
                    else f"repetition detected: max {ngram}-gram count {max_seen} > {max_rep} in {win}-token window"
                ),
            )
        )

    if cfg.get("no_garbled"):
        garbled_err = _check_no_garbled(norm_resp.content)
        ok = garbled_err is None
        results.append(
            AssertionResult(
                rule="no_garbled",
                passed=ok,
                failure_type="ok" if ok else "assertion_failed",
                expected_summary={"no_garbled": True},
                actual_summary={"issue": garbled_err} if garbled_err else "clean",
                detail=garbled_err or "",
            )
        )

    if "finish_reason" in cfg:
        allowed_fr = (
            [cfg["finish_reason"]]
            if isinstance(cfg["finish_reason"], str)
            else list(cfg["finish_reason"])
        )
        ok = norm_resp.finish_reason in allowed_fr
        results.append(
            AssertionResult(
                rule="finish_reason",
                passed=ok,
                failure_type="ok" if ok else "assertion_failed",
                expected_summary=allowed_fr,
                actual_summary=norm_resp.finish_reason,
                detail=(
                    ""
                    if ok
                    else f"finish_reason {norm_resp.finish_reason!r} not in {allowed_fr!r}"
                ),
            )
        )

    if cfg.get("no_truncation"):
        ok = norm_resp.finish_reason != "length"
        results.append(
            AssertionResult(
                rule="no_truncation",
                passed=ok,
                failure_type="ok" if ok else "assertion_failed",
                expected_summary={"finish_reason_not": "length"},
                actual_summary=norm_resp.finish_reason,
                detail="" if ok else "output truncated (finish_reason='length')",
            )
        )

    if "json_schema" in cfg:
        schema = cfg["json_schema"]
        try:
            parsed_json = json.loads(norm_resp.content.strip())
        except json.JSONDecodeError as exc:
            results.append(
                AssertionResult(
                    rule="json_schema",
                    passed=False,
                    failure_type="assertion_failed",
                    expected_summary={"schema_type": schema.get("type")},
                    actual_summary=_preview_text(norm_resp.content),
                    detail=f"invalid JSON: {exc}",
                )
            )
        else:
            schema_err: str | None = None
            checker_err: str | None = None
            try:
                import jsonschema  # type: ignore[import-not-found]
            except ImportError:
                jsonschema = None
            if jsonschema is not None:
                try:
                    jsonschema.validate(instance=parsed_json, schema=schema)
                except jsonschema.ValidationError as exc:
                    schema_err = exc.message
                except jsonschema.SchemaError as exc:
                    checker_err = f"invalid json_schema: {exc.message}"
            else:
                schema_err = _validate_json_schema_py(parsed_json, schema)

            if checker_err is not None:
                results.append(
                    AssertionResult(
                        rule="json_schema",
                        passed=None,
                        failure_type="checker_error",
                        expected_summary={"schema_type": schema.get("type")},
                        actual_summary="schema_error",
                        detail=checker_err,
                    )
                )
            else:
                ok = schema_err is None
                results.append(
                    AssertionResult(
                        rule="json_schema",
                        passed=ok,
                        failure_type="ok" if ok else "assertion_failed",
                        expected_summary={"schema_type": schema.get("type")},
                        actual_summary="valid" if ok else schema_err,
                        detail=schema_err or "",
                    )
                )

    if "tool_name" in cfg:
        exp_name = str(cfg["tool_name"])
        if not norm_resp.tool_calls:
            results.append(
                AssertionResult(
                    rule="tool_name",
                    passed=False,
                    failure_type="assertion_failed",
                    expected_summary=exp_name,
                    actual_summary=[],
                    detail="no tool_calls returned",
                )
            )
        else:
            names = [
                str((tc.get("function") or {}).get("name") or "")
                for tc in norm_resp.tool_calls
            ]
            ok = names[0] == exp_name
            results.append(
                AssertionResult(
                    rule="tool_name",
                    passed=ok,
                    failure_type="ok" if ok else "assertion_failed",
                    expected_summary=exp_name,
                    actual_summary=names[0] if len(names) == 1 else names,
                    detail=(
                        ""
                        if ok
                        else f"expected tool_name {exp_name!r}, got {names[0]!r}"
                    ),
                )
            )

    if "tool_arguments" in cfg:
        exp_args = cfg["tool_arguments"]
        exact_args = bool(cfg.get("tool_arguments_exact", False))
        if not norm_resp.tool_calls:
            results.append(
                AssertionResult(
                    rule="tool_arguments",
                    passed=False,
                    failure_type="assertion_failed",
                    expected_summary=exp_args,
                    actual_summary=None,
                    detail="no tool_calls returned",
                )
            )
        else:
            _, parsed_args, parse_err = _parse_tool_call_args(norm_resp.tool_calls[0])
            if parse_err is not None:
                results.append(
                    AssertionResult(
                        rule="tool_arguments",
                        passed=False,
                        failure_type="assertion_failed",
                        expected_summary=exp_args,
                        actual_summary=parse_err,
                        detail=parse_err,
                    )
                )
            elif not isinstance(parsed_args, Mapping):
                results.append(
                    AssertionResult(
                        rule="tool_arguments",
                        passed=False,
                        failure_type="assertion_failed",
                        expected_summary=exp_args,
                        actual_summary=type(parsed_args).__name__,
                        detail="tool arguments did not parse to a JSON object",
                    )
                )
            else:
                ok, diff_detail = _dict_matches(parsed_args, exp_args, exact=exact_args)
                results.append(
                    AssertionResult(
                        rule="tool_arguments",
                        passed=ok,
                        failure_type="ok" if ok else "assertion_failed",
                        expected_summary=exp_args,
                        actual_summary=dict(parsed_args),
                        detail=diff_detail,
                    )
                )

    if "tool_calls" in cfg:
        exp_tcs = list(cfg["tool_calls"])
        act_tcs = norm_resp.tool_calls
        if len(act_tcs) != len(exp_tcs):
            results.append(
                AssertionResult(
                    rule="tool_calls",
                    passed=False,
                    failure_type="assertion_failed",
                    expected_summary={"count": len(exp_tcs)},
                    actual_summary={"count": len(act_tcs)},
                    detail=f"expected {len(exp_tcs)} tool_calls, got {len(act_tcs)}",
                )
            )
        else:
            tc_err: str | None = None
            for idx, (act_tc, exp_tc) in enumerate(zip(act_tcs, exp_tcs)):
                act_name, parsed_args, parse_err = _parse_tool_call_args(act_tc)
                if "id" in exp_tc and act_tc.get("id") != exp_tc["id"]:
                    tc_err = f"tool_calls[{idx}].id expected {exp_tc['id']!r}, got {act_tc.get('id')!r}"
                    break
                if "name" in exp_tc and act_name != exp_tc["name"]:
                    tc_err = f"tool_calls[{idx}].name expected {exp_tc['name']!r}, got {act_name!r}"
                    break
                if "arguments" in exp_tc:
                    if parse_err is not None:
                        tc_err = f"tool_calls[{idx}]: {parse_err}"
                        break
                    if not isinstance(parsed_args, Mapping):
                        tc_err = f"tool_calls[{idx}] arguments not a JSON object"
                        break
                    ok_args, diff_detail = _dict_matches(
                        parsed_args,
                        exp_tc["arguments"],
                        exact=bool(exp_tc.get("exact_arguments", False)),
                    )
                    if not ok_args:
                        tc_err = f"tool_calls[{idx}]: {diff_detail}"
                        break
            ok = tc_err is None
            results.append(
                AssertionResult(
                    rule="tool_calls",
                    passed=ok,
                    failure_type="ok" if ok else "assertion_failed",
                    expected_summary=exp_tcs,
                    actual_summary=[
                        {
                            "name": (tc.get("function") or {}).get("name"),
                            "id": tc.get("id"),
                        }
                        for tc in act_tcs
                    ],
                    detail=tc_err or "",
                )
            )

    if "token_ids" in cfg:
        exp_tids = list(cfg["token_ids"])
        if norm_resp.token_ids is None:
            results.append(
                AssertionResult(
                    rule="token_ids",
                    passed=None,
                    failure_type="unverifiable",
                    expected_summary={"length": len(exp_tids)},
                    actual_summary=None,
                    detail="response lacks token_ids",
                )
            )
        else:
            ok = norm_resp.token_ids == exp_tids
            results.append(
                AssertionResult(
                    rule="token_ids",
                    passed=ok,
                    failure_type="ok" if ok else "assertion_failed",
                    expected_summary=exp_tids,
                    actual_summary=norm_resp.token_ids,
                    detail=(
                        ""
                        if ok
                        else f"token_ids mismatch (expected len={len(exp_tids)}, got len={len(norm_resp.token_ids)})"
                    ),
                )
            )

    if "golden_logits" in cfg:
        gl_cfg = cfg["golden_logits"]
        try:
            target_lp = _extract_target_logprobs(norm_resp)
        except ValueError as exc:
            target_lp = None
            lp_parse_err = str(exc)
        else:
            lp_parse_err = ""
        if target_lp is None:
            results.append(
                AssertionResult(
                    rule="golden_logits",
                    passed=None,
                    failure_type="unverifiable",
                    expected_summary={
                        "reference_length": len(gl_cfg["reference_tokens"]),
                        "atol": gl_cfg.get("atol", 1e-2),
                        "rtol": gl_cfg.get("rtol", 0.0),
                    },
                    actual_summary=None,
                    detail=lp_parse_err or "response lacks logprobs",
                )
            )
        else:
            ref_lp = _build_reference_logprobs(gl_cfg)
            compare_top = bool(
                gl_cfg.get(
                    "compare_top_logprobs",
                    any(t.top_logprobs for t in ref_lp.tokens)
                    and any(t.top_logprobs for t in target_lp.tokens),
                )
            )
            cmp_res = compare_results(
                ref_lp,
                target_lp,
                rtol=float(gl_cfg.get("rtol", 0.0)),
                atol=float(gl_cfg.get("atol", 1e-2)),
                compare_top_logprobs=compare_top,
                prob_atol=gl_cfg.get("prob_atol"),
                kl_tol=gl_cfg.get("kl_tol"),
                strict_rank=bool(gl_cfg.get("strict_rank", False)),
            )
            ok = cmp_res.passed
            results.append(
                AssertionResult(
                    rule="golden_logits",
                    passed=ok,
                    failure_type="ok" if ok else "assertion_failed",
                    expected_summary={
                        "reference_length": len(ref_lp.tokens),
                        "atol": gl_cfg.get("atol", 1e-2),
                        "rtol": gl_cfg.get("rtol", 0.0),
                    },
                    actual_summary={
                        "target_length": len(target_lp.tokens),
                        "tokens_match": cmp_res.tokens_match,
                        "first_divergence_pos": cmp_res.first_divergence_pos,
                        "max_selected_diff": cmp_res.max_selected_diff,
                    },
                    detail=(
                        ""
                        if ok
                        else (
                            f"logits mismatch: tokens_match={cmp_res.tokens_match}, "
                            f"first_div={cmp_res.first_divergence_pos}, "
                            f"max_diff={cmp_res.max_selected_diff}"
                        )
                    ),
                )
            )

    effective_checker = custom_checker or cfg.get("custom_checker")
    if effective_checker:
        results.append(
            _run_custom_checker(
                str(effective_checker),
                norm_resp,
                allow_custom_checker=allow_custom_checker,
                checker_timeout_s=checker_timeout_s,
                context=context,
            )
        )

    return results
