"""Badcase YAML v1 parser, pre-flight validator, manifest builder, and redaction."""

from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from ai_infra_bench.monitor.sanitize import redact_secrets
from ai_infra_bench.result import compute_text_digest

SUPPORTED_BADCASE_VERSION = 1
VALID_PRIORITIES = frozenset({"P0", "P1", "P2"})
VALID_ENDPOINTS = frozenset({"/v1/chat/completions", "/v1/completions"})

_ALLOWED_ROOT_KEYS = frozenset(
    {
        "version",
        "cases",
        "name",
        "description",
        "required_priorities",
        "required_case_ids",
    }
)
_ALLOWED_CASE_KEYS = frozenset(
    {
        "case_id",
        "priority",
        "tags",
        "endpoint",
        "stream",
        "repeat",
        "attempts",
        "payload",
        "payload_path",
        "turns",
        "assert",
        "custom_checker",
        "checker_timeout_s",
        "name",
        "description",
    }
)
_ALLOWED_TURN_KEYS = frozenset(
    {
        "payload",
        "payload_path",
        "user",
        "assert",
        "endpoint",
        "stream",
        "custom_checker",
        "checker_timeout_s",
        "name",
    }
)
_ALLOWED_ASSERT_KEYS = frozenset(
    {
        "exact",
        "normalize_whitespace",
        "contains",
        "not_contains",
        "regex",
        "not_regex",
        "numeric_tolerance",
        "non_empty",
        "allow_empty",
        "no_repetition",
        "no_garbled",
        "finish_reason",
        "no_truncation",
        "json_schema",
        "require_jsonschema",
        "tool_name",
        "tool_arguments",
        "tool_arguments_exact",
        "tool_calls",
        "token_ids",
        "golden_logits",
        "custom_checker",
    }
)
_ALLOWED_NUMERIC_TOL_KEYS = frozenset({"expected", "atol", "rtol"})
_ALLOWED_NO_REP_KEYS = frozenset({"window_tokens", "ngram_size", "max_repeats"})
_ALLOWED_GOLDEN_LOGITS_KEYS = frozenset(
    {
        "reference_tokens",
        "rtol",
        "atol",
        "prob_atol",
        "kl_tol",
        "compare_top_logprobs",
        "strict_rank",
        "mode",
        "endpoint",
    }
)
_ALLOWED_TOOL_CALL_SPEC_KEYS = frozenset({"name", "arguments", "id", "exact_arguments"})
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class BadcaseConfigError(ValueError):
    """Raised when a badcase YAML specification fails schema or pre-flight checks."""


@dataclass(frozen=True)
class BadcaseTurnSpec:
    """Validated single turn inside a multi-turn badcase."""

    turn_index: int
    payload: dict[str, Any] | None
    payload_path: str | None
    user: str | None
    assert_rules: dict[str, Any]
    endpoint: str | None = None
    stream: bool | None = None
    custom_checker: str | None = None
    checker_timeout_s: float | None = None
    request_digest: str = ""
    rule_digest: str = ""


@dataclass(frozen=True)
class BadcaseSpec:
    """Validated single-turn or multi-turn badcase definition."""

    case_id: str
    priority: str = "P1"
    tags: tuple[str, ...] = ()
    endpoint: str = "/v1/chat/completions"
    stream: bool = False
    attempts: int = 1
    repeat: int | None = None
    payload: dict[str, Any] | None = None
    payload_path: str | None = None
    turns: tuple[BadcaseTurnSpec, ...] = ()
    assert_rules: dict[str, Any] = field(default_factory=dict)
    custom_checker: str | None = None
    checker_timeout_s: float = 5.0
    description: str | None = None
    request_digest: str = ""
    rule_digest: str = ""


@dataclass(frozen=True)
class BadcaseSuiteSpec:
    """Validated badcase suite with pre-flight checked cases and gate policy."""

    version: int
    cases: tuple[BadcaseSpec, ...]
    all_case_ids: tuple[str, ...]
    required_priorities: tuple[str, ...] = ("P0",)
    required_case_ids: tuple[str, ...] = ()
    name: str | None = None
    description: str | None = None
    source_path: str | None = None


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _check_unknown_keys(
    mapping: Mapping[str, Any], allowed: frozenset[str], location: str
) -> None:
    unknown = sorted(set(str(k) for k in mapping.keys()) - allowed)
    if unknown:
        raise BadcaseConfigError(f"{location}: unknown field(s): {', '.join(unknown)}")


def _as_nonempty_str(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BadcaseConfigError(f"{location} must be a non-empty string")
    return value.strip()


def _as_bool(value: Any, location: str) -> bool:
    if not isinstance(value, bool):
        raise BadcaseConfigError(f"{location} must be a boolean, got {value!r}")
    return value


def _as_int(value: Any, location: str, *, min_val: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BadcaseConfigError(f"{location} must be an integer, got {value!r}")
    if min_val is not None and value < min_val:
        raise BadcaseConfigError(f"{location} must be >= {min_val}, got {value}")
    return value


def _as_finite_float(
    value: Any,
    location: str,
    *,
    min_val: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BadcaseConfigError(f"{location} must be a number, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise BadcaseConfigError(f"{location} must be finite, got {value!r}")
    if strictly_positive and num <= 0.0:
        raise BadcaseConfigError(f"{location} must be > 0, got {num}")
    if min_val is not None and num < min_val:
        raise BadcaseConfigError(f"{location} must be >= {min_val}, got {num}")
    return num


def _as_str_or_str_list(
    value: Any, location: str, *, allow_empty_str: bool = False
) -> list[str]:
    if isinstance(value, str):
        if not allow_empty_str and value == "":
            raise BadcaseConfigError(f"{location} cannot be an empty string")
        return [value]
    if isinstance(value, list) and value:
        out: list[str] = []
        for idx, item in enumerate(value):
            if not isinstance(item, str):
                raise BadcaseConfigError(f"{location}[{idx}] must be a string")
            if not allow_empty_str and item == "":
                raise BadcaseConfigError(f"{location}[{idx}] cannot be empty")
            out.append(item)
        return out
    raise BadcaseConfigError(
        f"{location} must be a string or non-empty list of strings"
    )


def _validate_custom_checker_ref(value: Any, location: str) -> str:
    ref = _as_nonempty_str(value, location)
    if ":" not in ref:
        raise BadcaseConfigError(
            f"{location} must use 'module.path:func_name' format, got {ref!r}"
        )
    mod_name, fn_name = ref.split(":", 1)
    if not mod_name or not all(_IDENTIFIER_RE.match(p) for p in mod_name.split(".")):
        raise BadcaseConfigError(f"{location} has invalid module path {mod_name!r}")
    if not _IDENTIFIER_RE.match(fn_name):
        raise BadcaseConfigError(f"{location} has invalid function name {fn_name!r}")
    return ref


def _load_payload_file(
    raw_path: Any, base_dir: Path | None, location: str
) -> tuple[str, dict[str, Any]]:
    rel_or_abs = _as_nonempty_str(raw_path, location)
    p = Path(rel_or_abs).expanduser()
    if p.is_absolute():
        resolved = p.resolve()
    elif base_dir is not None:
        resolved = (base_dir / p).resolve()
    else:
        resolved = p.resolve()
    if not resolved.is_file():
        raise BadcaseConfigError(
            f"{location}: payload file not found: {resolved} (from {rel_or_abs!r})"
        )
    try:
        raw_text = resolved.read_text(encoding="utf-8")
        parsed = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BadcaseConfigError(
            f"{location}: failed to parse JSON payload {resolved}: {exc}"
        ) from exc
    if not isinstance(parsed, dict) or not parsed:
        raise BadcaseConfigError(
            f"{location}: payload file {resolved} must contain a non-empty JSON object"
        )
    return str(resolved), parsed


def _validate_json_schema_structure(schema: Any, location: str) -> None:
    if not isinstance(schema, Mapping):
        raise BadcaseConfigError(f"{location} must be a JSON Schema mapping")
    min_len = schema.get("minLength")
    max_len = schema.get("maxLength")
    if min_len is not None:
        _as_int(min_len, f"{location}.minLength", min_val=0)
    if max_len is not None:
        _as_int(max_len, f"{location}.maxLength", min_val=0)
    if min_len is not None and max_len is not None and min_len > max_len:
        raise BadcaseConfigError(
            f"{location}: minLength ({min_len}) > maxLength ({max_len})"
        )
    minimum = schema.get("minimum")
    maximum = schema.get("maximum")
    if minimum is not None:
        _as_finite_float(minimum, f"{location}.minimum")
    if maximum is not None:
        _as_finite_float(maximum, f"{location}.maximum")
    if minimum is not None and maximum is not None and float(minimum) > float(maximum):
        raise BadcaseConfigError(
            f"{location}: minimum ({minimum}) > maximum ({maximum})"
        )
    min_items = schema.get("minItems")
    max_items = schema.get("maxItems")
    if min_items is not None:
        _as_int(min_items, f"{location}.minItems", min_val=0)
    if max_items is not None:
        _as_int(max_items, f"{location}.maxItems", min_val=0)
    if min_items is not None and max_items is not None and min_items > max_items:
        raise BadcaseConfigError(
            f"{location}: minItems ({min_items}) > maxItems ({max_items})"
        )
    props = schema.get("properties")
    if props is not None:
        if not isinstance(props, Mapping):
            raise BadcaseConfigError(f"{location}.properties must be a mapping")
        for key, sub in props.items():
            _validate_json_schema_structure(sub, f"{location}.properties.{key}")
    items = schema.get("items")
    if items is not None:
        if isinstance(items, Mapping):
            _validate_json_schema_structure(items, f"{location}.items")
        elif isinstance(items, list):
            for idx, sub in enumerate(items):
                _validate_json_schema_structure(sub, f"{location}.items[{idx}]")
        else:
            raise BadcaseConfigError(
                f"{location}.items must be a schema object or list of schemas"
            )
    add_props = schema.get("additionalProperties")
    if add_props is not None and not isinstance(add_props, (bool, Mapping)):
        raise BadcaseConfigError(
            f"{location}.additionalProperties must be a boolean or schema mapping"
        )
    if isinstance(add_props, Mapping):
        _validate_json_schema_structure(add_props, f"{location}.additionalProperties")


def _validate_numeric_tolerance(raw: Any, location: str) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        raise BadcaseConfigError(f"{location} must be a mapping")
    _check_unknown_keys(raw, _ALLOWED_NUMERIC_TOL_KEYS, location)
    if "expected" not in raw:
        raise BadcaseConfigError(f"{location}.expected is required")
    expected = _as_finite_float(raw["expected"], f"{location}.expected")
    atol = _as_finite_float(raw.get("atol", 0.0), f"{location}.atol", min_val=0.0)
    rtol = _as_finite_float(raw.get("rtol", 0.0), f"{location}.rtol", min_val=0.0)
    return {"expected": expected, "atol": atol, "rtol": rtol}


def _validate_no_repetition(raw: Any, location: str) -> bool | dict[str, int]:
    if isinstance(raw, bool):
        return raw
    if not isinstance(raw, Mapping):
        raise BadcaseConfigError(f"{location} must be a boolean or mapping")
    _check_unknown_keys(raw, _ALLOWED_NO_REP_KEYS, location)
    window_tokens = _as_int(
        raw.get("window_tokens", 32), f"{location}.window_tokens", min_val=1
    )
    ngram_size = _as_int(raw.get("ngram_size", 4), f"{location}.ngram_size", min_val=1)
    max_repeats = _as_int(
        raw.get("max_repeats", 3), f"{location}.max_repeats", min_val=1
    )
    return {
        "window_tokens": window_tokens,
        "ngram_size": ngram_size,
        "max_repeats": max_repeats,
    }


def _validate_golden_logits(raw: Any, location: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise BadcaseConfigError(f"{location} must be a mapping")
    _check_unknown_keys(raw, _ALLOWED_GOLDEN_LOGITS_KEYS, location)
    ref_tokens = raw.get("reference_tokens")
    if not isinstance(ref_tokens, list) or not ref_tokens:
        raise BadcaseConfigError(
            f"{location}.reference_tokens must be a non-empty list"
        )
    for idx, entry in enumerate(ref_tokens):
        if (
            not isinstance(entry, Mapping)
            or "token" not in entry
            or "logprob" not in entry
        ):
            raise BadcaseConfigError(
                f"{location}.reference_tokens[{idx}] must contain 'token' and 'logprob'"
            )
        _as_finite_float(
            entry["logprob"], f"{location}.reference_tokens[{idx}].logprob"
        )
    out = copy.deepcopy(dict(raw))
    out["rtol"] = _as_finite_float(
        raw.get("rtol", 0.0), f"{location}.rtol", min_val=0.0
    )
    out["atol"] = _as_finite_float(
        raw.get("atol", 1e-2), f"{location}.atol", min_val=0.0
    )
    if raw.get("prob_atol") is not None:
        out["prob_atol"] = _as_finite_float(
            raw["prob_atol"], f"{location}.prob_atol", min_val=0.0
        )
    if raw.get("kl_tol") is not None:
        out["kl_tol"] = _as_finite_float(
            raw["kl_tol"], f"{location}.kl_tol", min_val=0.0
        )
    if "compare_top_logprobs" in raw:
        out["compare_top_logprobs"] = _as_bool(
            raw["compare_top_logprobs"], f"{location}.compare_top_logprobs"
        )
    if "strict_rank" in raw:
        out["strict_rank"] = _as_bool(raw["strict_rank"], f"{location}.strict_rank")
    return out


def _validate_assert_rules(raw: Any, location: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise BadcaseConfigError(f"{location} must be a mapping")
    _check_unknown_keys(raw, _ALLOWED_ASSERT_KEYS, location)
    rules: dict[str, Any] = copy.deepcopy(dict(raw))

    if "normalize_whitespace" in rules:
        rules["normalize_whitespace"] = _as_bool(
            rules["normalize_whitespace"], f"{location}.normalize_whitespace"
        )

    exact_text: str | None = None
    exact_norm_ws = bool(rules.get("normalize_whitespace", False))
    if "exact" in rules:
        exact_val = rules["exact"]
        if isinstance(exact_val, Mapping):
            unknown_exact = sorted(
                set(str(k) for k in exact_val.keys())
                - {"value", "normalize_whitespace"}
            )
            if unknown_exact or "value" not in exact_val:
                raise BadcaseConfigError(
                    f"{location}.exact mapping must have 'value' and optional 'normalize_whitespace'"
                )
            if not isinstance(exact_val["value"], str):
                raise BadcaseConfigError(f"{location}.exact.value must be a string")
            exact_text = exact_val["value"]
            if "normalize_whitespace" in exact_val:
                exact_norm_ws = _as_bool(
                    exact_val["normalize_whitespace"],
                    f"{location}.exact.normalize_whitespace",
                )
        elif isinstance(exact_val, str):
            exact_text = exact_val
        else:
            raise BadcaseConfigError(
                f"{location}.exact must be a string or {{value, normalize_whitespace}}"
            )

    if "non_empty" in rules:
        rules["non_empty"] = _as_bool(rules["non_empty"], f"{location}.non_empty")
    if "allow_empty" in rules:
        rules["allow_empty"] = _as_bool(rules["allow_empty"], f"{location}.allow_empty")

    if rules.get("non_empty") is True and rules.get("allow_empty") is True:
        raise BadcaseConfigError(
            f"{location}: contradictory assertions 'non_empty=true' and 'allow_empty=true'"
        )
    if exact_text is not None:
        effective_exact = (
            " ".join(exact_text.split()) if exact_norm_ws else exact_text.strip()
        )
        if not effective_exact and (
            rules.get("allow_empty") is False or rules.get("non_empty") is True
        ):
            raise BadcaseConfigError(
                f"{location}: contradictory assertions exact={exact_text!r} with empty output disallowed"
            )

    contains_list: list[str] = []
    if "contains" in rules:
        contains_list = _as_str_or_str_list(rules["contains"], f"{location}.contains")
    not_contains_list: list[str] = []
    if "not_contains" in rules:
        not_contains_list = _as_str_or_str_list(
            rules["not_contains"], f"{location}.not_contains"
        )
    for c_item in contains_list:
        for nc_item in not_contains_list:
            if nc_item in c_item:
                raise BadcaseConfigError(
                    f"{location}: contradictory contains ({c_item!r}) and not_contains ({nc_item!r})"
                )

    regex_patterns: list[re.Pattern[str]] = []
    if "regex" in rules:
        for pat in _as_str_or_str_list(rules["regex"], f"{location}.regex"):
            try:
                regex_patterns.append(re.compile(pat))
            except re.error as exc:
                raise BadcaseConfigError(
                    f"{location}.regex invalid regex {pat!r}: {exc}"
                ) from exc

    not_regex_patterns: list[re.Pattern[str]] = []
    if "not_regex" in rules:
        for pat in _as_str_or_str_list(rules["not_regex"], f"{location}.not_regex"):
            try:
                not_regex_patterns.append(re.compile(pat))
            except re.error as exc:
                raise BadcaseConfigError(
                    f"{location}.not_regex invalid regex {pat!r}: {exc}"
                ) from exc

    if exact_text is not None:
        for item in contains_list:
            if item not in exact_text:
                raise BadcaseConfigError(
                    f"{location}: contradictory exact ({exact_text!r}) does not contain ({item!r})"
                )
        for item in not_contains_list:
            if item in exact_text:
                raise BadcaseConfigError(
                    f"{location}: contradictory exact ({exact_text!r}) matches not_contains ({item!r})"
                )
        for compiled in regex_patterns:
            if compiled.search(exact_text) is None:
                raise BadcaseConfigError(
                    f"{location}: contradictory exact ({exact_text!r}) fails regex ({compiled.pattern!r})"
                )
        for compiled in not_regex_patterns:
            if compiled.search(exact_text) is not None:
                raise BadcaseConfigError(
                    f"{location}: contradictory exact ({exact_text!r}) matches not_regex ({compiled.pattern!r})"
                )

    if "numeric_tolerance" in rules:
        rules["numeric_tolerance"] = _validate_numeric_tolerance(
            rules["numeric_tolerance"], f"{location}.numeric_tolerance"
        )
    if "no_repetition" in rules:
        rules["no_repetition"] = _validate_no_repetition(
            rules["no_repetition"], f"{location}.no_repetition"
        )
    if "no_garbled" in rules:
        rules["no_garbled"] = _as_bool(rules["no_garbled"], f"{location}.no_garbled")

    finish_list: list[str] = []
    if "finish_reason" in rules:
        finish_list = _as_str_or_str_list(
            rules["finish_reason"], f"{location}.finish_reason"
        )
    if "no_truncation" in rules:
        rules["no_truncation"] = _as_bool(
            rules["no_truncation"], f"{location}.no_truncation"
        )
        if (
            rules["no_truncation"]
            and finish_list
            and all(fr == "length" for fr in finish_list)
        ):
            raise BadcaseConfigError(
                f"{location}: contradictory no_truncation=true with finish_reason='length'"
            )

    if "require_jsonschema" in rules:
        rules["require_jsonschema"] = _as_bool(
            rules["require_jsonschema"], f"{location}.require_jsonschema"
        )
        if rules["require_jsonschema"]:
            try:
                import jsonschema  # noqa: F401
            except ImportError as exc:
                raise BadcaseConfigError(
                    f"{location}: require_jsonschema=true requested, but 'jsonschema' is not installed"
                ) from exc

    if "json_schema" in rules:
        _validate_json_schema_structure(rules["json_schema"], f"{location}.json_schema")
        if rules.get("require_jsonschema"):
            import jsonschema

            try:
                jsonschema.Draft7Validator.check_schema(rules["json_schema"])
            except jsonschema.SchemaError as exc:
                raise BadcaseConfigError(
                    f"{location}.json_schema is invalid: {exc.message}"
                ) from exc

    if "tool_name" in rules:
        rules["tool_name"] = _as_nonempty_str(
            rules["tool_name"], f"{location}.tool_name"
        )
    if "tool_arguments" in rules:
        if not isinstance(rules["tool_arguments"], Mapping):
            raise BadcaseConfigError(f"{location}.tool_arguments must be a mapping")
        rules["tool_arguments"] = copy.deepcopy(dict(rules["tool_arguments"]))
    if "tool_arguments_exact" in rules:
        rules["tool_arguments_exact"] = _as_bool(
            rules["tool_arguments_exact"], f"{location}.tool_arguments_exact"
        )

    if "tool_calls" in rules:
        tc_specs = rules["tool_calls"]
        if not isinstance(tc_specs, list) or not tc_specs:
            raise BadcaseConfigError(
                f"{location}.tool_calls must be a non-empty list of mappings"
            )
        for idx, tc in enumerate(tc_specs):
            if not isinstance(tc, Mapping):
                raise BadcaseConfigError(
                    f"{location}.tool_calls[{idx}] must be a mapping"
                )
            _check_unknown_keys(
                tc, _ALLOWED_TOOL_CALL_SPEC_KEYS, f"{location}.tool_calls[{idx}]"
            )
            if "name" in tc:
                _as_nonempty_str(tc["name"], f"{location}.tool_calls[{idx}].name")
            if "arguments" in tc and not isinstance(tc["arguments"], Mapping):
                raise BadcaseConfigError(
                    f"{location}.tool_calls[{idx}].arguments must be a mapping"
                )
            if "exact_arguments" in tc:
                _as_bool(
                    tc["exact_arguments"],
                    f"{location}.tool_calls[{idx}].exact_arguments",
                )

    if "token_ids" in rules:
        tids = rules["token_ids"]
        if not isinstance(tids, list):
            raise BadcaseConfigError(f"{location}.token_ids must be a list of integers")
        for idx, tid in enumerate(tids):
            _as_int(tid, f"{location}.token_ids[{idx}]", min_val=0)

    if "golden_logits" in rules:
        rules["golden_logits"] = _validate_golden_logits(
            rules["golden_logits"], f"{location}.golden_logits"
        )

    if "custom_checker" in rules:
        rules["custom_checker"] = _validate_custom_checker_ref(
            rules["custom_checker"], f"{location}.custom_checker"
        )

    return rules


def _parse_turn(
    raw_turn: Any,
    turn_idx: int,
    *,
    base_dir: Path | None,
    location: str,
) -> BadcaseTurnSpec:
    if not isinstance(raw_turn, Mapping):
        raise BadcaseConfigError(f"{location} must be a mapping")
    _check_unknown_keys(raw_turn, _ALLOWED_TURN_KEYS, location)

    sources = [
        k for k in ("payload", "payload_path", "user") if raw_turn.get(k) is not None
    ]
    if len(sources) != 1:
        raise BadcaseConfigError(
            f"{location}: specify exactly one of 'payload', 'payload_path', or 'user'"
        )

    payload: dict[str, Any] | None = None
    payload_path: str | None = None
    user_text: str | None = None
    if raw_turn.get("payload") is not None:
        if not isinstance(raw_turn["payload"], Mapping) or not raw_turn["payload"]:
            raise BadcaseConfigError(f"{location}.payload must be a non-empty mapping")
        payload = copy.deepcopy(dict(raw_turn["payload"]))
    elif raw_turn.get("payload_path") is not None:
        payload_path, payload = _load_payload_file(
            raw_turn["payload_path"], base_dir, f"{location}.payload_path"
        )
    else:
        user_text = _as_nonempty_str(raw_turn["user"], f"{location}.user")

    endpoint = raw_turn.get("endpoint")
    if endpoint is not None:
        endpoint = _as_nonempty_str(endpoint, f"{location}.endpoint")
        if endpoint not in VALID_ENDPOINTS:
            raise BadcaseConfigError(
                f"{location}.endpoint must be one of {sorted(VALID_ENDPOINTS)}, got {endpoint!r}"
            )
    stream = (
        _as_bool(raw_turn["stream"], f"{location}.stream")
        if raw_turn.get("stream") is not None
        else None
    )
    assert_rules = _validate_assert_rules(raw_turn.get("assert"), f"{location}.assert")
    custom_checker = (
        _validate_custom_checker_ref(
            raw_turn["custom_checker"], f"{location}.custom_checker"
        )
        if raw_turn.get("custom_checker") is not None
        else None
    )
    if (
        custom_checker is not None
        and assert_rules.get("custom_checker") is not None
        and custom_checker != assert_rules["custom_checker"]
    ):
        raise BadcaseConfigError(
            f"{location}: conflicting custom_checker on turn and turn.assert"
        )
    effective_checker = custom_checker or assert_rules.pop("custom_checker", None)
    checker_timeout_s = (
        _as_finite_float(
            raw_turn["checker_timeout_s"],
            f"{location}.checker_timeout_s",
            strictly_positive=True,
        )
        if raw_turn.get("checker_timeout_s") is not None
        else None
    )

    req_material = payload if payload is not None else {"user": user_text}
    req_digest = compute_text_digest(
        _canonical_json(
            {
                "endpoint": endpoint,
                "stream": stream,
                "request": redact_secrets(req_material),
            }
        )
    )
    rule_digest = compute_text_digest(
        _canonical_json({"assert": assert_rules, "custom_checker": effective_checker})
    )
    return BadcaseTurnSpec(
        turn_index=turn_idx,
        payload=payload,
        payload_path=payload_path,
        user=user_text,
        assert_rules=assert_rules,
        endpoint=endpoint,
        stream=stream,
        custom_checker=effective_checker,
        checker_timeout_s=checker_timeout_s,
        request_digest=req_digest,
        rule_digest=rule_digest,
    )


def _parse_case(
    raw_case: Any,
    idx: int,
    *,
    base_dir: Path | None,
) -> BadcaseSpec:
    location = f"cases[{idx}]"
    if not isinstance(raw_case, Mapping):
        raise BadcaseConfigError(f"{location} must be a mapping")
    _check_unknown_keys(raw_case, _ALLOWED_CASE_KEYS, location)

    case_id = _as_nonempty_str(raw_case.get("case_id"), f"{location}.case_id")
    location = f"cases[{idx}]({case_id})"

    priority = raw_case.get("priority", "P1")
    if not isinstance(priority, str) or priority not in VALID_PRIORITIES:
        raise BadcaseConfigError(
            f"{location}.priority must be one of {sorted(VALID_PRIORITIES)}, got {priority!r}"
        )

    raw_tags = raw_case.get("tags", [])
    if not isinstance(raw_tags, list):
        raise BadcaseConfigError(f"{location}.tags must be a list of strings")
    tags: list[str] = []
    for t_idx, tag in enumerate(raw_tags):
        tags.append(_as_nonempty_str(tag, f"{location}.tags[{t_idx}]"))

    endpoint = raw_case.get("endpoint", "/v1/chat/completions")
    endpoint = _as_nonempty_str(endpoint, f"{location}.endpoint")
    if endpoint not in VALID_ENDPOINTS:
        raise BadcaseConfigError(
            f"{location}.endpoint must be one of {sorted(VALID_ENDPOINTS)}, got {endpoint!r}"
        )

    stream = _as_bool(raw_case.get("stream", False), f"{location}.stream")

    raw_attempts = raw_case.get("attempts")
    raw_repeat = raw_case.get("repeat")
    if raw_attempts is not None:
        attempts_val = _as_int(raw_attempts, f"{location}.attempts", min_val=1)
    else:
        attempts_val = None
    if raw_repeat is not None:
        repeat_val = _as_int(raw_repeat, f"{location}.repeat", min_val=1)
    else:
        repeat_val = None
    if (
        attempts_val is not None
        and repeat_val is not None
        and attempts_val != repeat_val
    ):
        raise BadcaseConfigError(
            f"{location}: conflicting attempts ({attempts_val}) and repeat ({repeat_val})"
        )
    effective_attempts = attempts_val if attempts_val is not None else (repeat_val or 1)

    sources = [
        k for k in ("payload", "payload_path", "turns") if raw_case.get(k) is not None
    ]
    if len(sources) != 1:
        raise BadcaseConfigError(
            f"{location}: specify exactly one of 'payload', 'payload_path', or 'turns' (got {sources})"
        )

    payload: dict[str, Any] | None = None
    payload_path: str | None = None
    turns: tuple[BadcaseTurnSpec, ...] = ()
    if raw_case.get("payload") is not None:
        if not isinstance(raw_case["payload"], Mapping) or not raw_case["payload"]:
            raise BadcaseConfigError(f"{location}.payload must be a non-empty mapping")
        payload = copy.deepcopy(dict(raw_case["payload"]))
    elif raw_case.get("payload_path") is not None:
        payload_path, payload = _load_payload_file(
            raw_case["payload_path"], base_dir, f"{location}.payload_path"
        )
    else:
        raw_turns = raw_case["turns"]
        if not isinstance(raw_turns, list) or not raw_turns:
            raise BadcaseConfigError(f"{location}.turns must be a non-empty list")
        turns = tuple(
            _parse_turn(
                item,
                t_idx,
                base_dir=base_dir,
                location=f"{location}.turns[{t_idx}]",
            )
            for t_idx, item in enumerate(raw_turns)
        )

    assert_rules = _validate_assert_rules(raw_case.get("assert"), f"{location}.assert")
    custom_checker = (
        _validate_custom_checker_ref(
            raw_case["custom_checker"], f"{location}.custom_checker"
        )
        if raw_case.get("custom_checker") is not None
        else None
    )
    if (
        custom_checker is not None
        and assert_rules.get("custom_checker") is not None
        and custom_checker != assert_rules["custom_checker"]
    ):
        raise BadcaseConfigError(
            f"{location}: conflicting custom_checker on case and case.assert"
        )
    effective_checker = custom_checker or assert_rules.pop("custom_checker", None)

    checker_timeout_s = _as_finite_float(
        raw_case.get("checker_timeout_s", 5.0),
        f"{location}.checker_timeout_s",
        strictly_positive=True,
    )

    if turns:
        req_basis: Any = [
            {
                "endpoint": t.endpoint or endpoint,
                "stream": t.stream if t.stream is not None else stream,
                "request": redact_secrets(
                    t.payload if t.payload is not None else {"user": t.user}
                ),
            }
            for t in turns
        ]
        rule_basis: Any = {
            "case_assert": assert_rules,
            "case_custom_checker": effective_checker,
            "turns": [
                {"assert": t.assert_rules, "custom_checker": t.custom_checker}
                for t in turns
            ],
        }
    else:
        req_basis = {
            "endpoint": endpoint,
            "stream": stream,
            "request": redact_secrets(payload),
        }
        rule_basis = {"assert": assert_rules, "custom_checker": effective_checker}

    request_digest = compute_text_digest(_canonical_json(req_basis))
    rule_digest = compute_text_digest(_canonical_json(rule_basis))

    description = (
        str(raw_case["description"])
        if raw_case.get("description") is not None
        else None
    )

    return BadcaseSpec(
        case_id=case_id,
        priority=priority,
        tags=tuple(tags),
        endpoint=endpoint,
        stream=stream,
        attempts=effective_attempts,
        repeat=repeat_val,
        payload=payload,
        payload_path=payload_path,
        turns=turns,
        assert_rules=assert_rules,
        custom_checker=effective_checker,
        checker_timeout_s=checker_timeout_s,
        description=description,
        request_digest=request_digest,
        rule_digest=rule_digest,
    )


def validate_badcase_spec(
    raw: Mapping[str, Any],
    *,
    base_dir: Path | None = None,
    source_path: str | Path | None = None,
    case_ids: Sequence[str] | None = None,
    tags: Sequence[str] | None = None,
    required_priorities: Sequence[str] | None = None,
    required_case_ids: Sequence[str] | None = None,
) -> BadcaseSuiteSpec:
    """Validate a parsed badcase YAML dict and apply case/tag filters pre-flight."""
    if not isinstance(raw, Mapping):
        raise BadcaseConfigError("Badcase file root must be a YAML mapping")
    _check_unknown_keys(raw, _ALLOWED_ROOT_KEYS, "root")

    version = raw.get("version")
    if isinstance(version, bool) or version != SUPPORTED_BADCASE_VERSION:
        raise BadcaseConfigError(
            f"Unsupported or missing badcase schema version: {version!r} (expected {SUPPORTED_BADCASE_VERSION})"
        )

    raw_cases = raw.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise BadcaseConfigError("cases must be a non-empty list")

    parsed_cases: list[BadcaseSpec] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_cases):
        spec = _parse_case(item, idx, base_dir=base_dir)
        if spec.case_id in seen_ids:
            raise BadcaseConfigError(f"Duplicate case_id: {spec.case_id!r}")
        seen_ids.add(spec.case_id)
        parsed_cases.append(spec)

    all_ids = tuple(c.case_id for c in parsed_cases)

    raw_req_prio = (
        list(required_priorities)
        if required_priorities is not None
        else list(raw.get("required_priorities") or ["P0"])
    )
    validated_prios: list[str] = []
    for idx, p in enumerate(raw_req_prio):
        if not isinstance(p, str) or p not in VALID_PRIORITIES:
            raise BadcaseConfigError(
                f"required_priorities[{idx}] must be one of {sorted(VALID_PRIORITIES)}, got {p!r}"
            )
        if p not in validated_prios:
            validated_prios.append(p)

    merged_req_ids: list[str] = []
    for source_list in (raw.get("required_case_ids") or [], required_case_ids or []):
        if not isinstance(source_list, (list, tuple)):
            raise BadcaseConfigError("required_case_ids must be a sequence of strings")
        for cid in source_list:
            cid_str = _as_nonempty_str(cid, "required_case_ids")
            if cid_str not in seen_ids:
                raise BadcaseConfigError(
                    f"required_case_ids references unknown case_id: {cid_str!r}"
                )
            if cid_str not in merged_req_ids:
                merged_req_ids.append(cid_str)

    selected = list(parsed_cases)
    if case_ids:
        filter_ids = [_as_nonempty_str(c, "case_ids") for c in case_ids]
        unknown_filters = [c for c in filter_ids if c not in seen_ids]
        if unknown_filters:
            raise BadcaseConfigError(
                f"Unknown case_id filter(s): {', '.join(unknown_filters)}"
            )
        filter_set = set(filter_ids)
        selected = [c for c in selected if c.case_id in filter_set]

    if tags:
        tag_set = set(_as_nonempty_str(t, "tags") for t in tags)
        selected = [c for c in selected if tag_set.intersection(c.tags)]

    if not selected:
        raise BadcaseConfigError("No badcases matched the selection filters")

    return BadcaseSuiteSpec(
        version=SUPPORTED_BADCASE_VERSION,
        cases=tuple(selected),
        all_case_ids=all_ids,
        required_priorities=tuple(validated_prios),
        required_case_ids=tuple(merged_req_ids),
        name=str(raw["name"]) if raw.get("name") is not None else None,
        description=(
            str(raw["description"]) if raw.get("description") is not None else None
        ),
        source_path=str(source_path) if source_path is not None else None,
    )


def load_badcase_file(
    path: str | Path,
    *,
    case_ids: Sequence[str] | None = None,
    tags: Sequence[str] | None = None,
    required_priorities: Sequence[str] | None = None,
    required_case_ids: Sequence[str] | None = None,
) -> BadcaseSuiteSpec:
    """Load and pre-flight validate a badcase YAML file relative to its parent dir."""
    yaml_path = Path(path).expanduser().resolve()
    if not yaml_path.is_file():
        raise BadcaseConfigError(f"Badcase file not found: {yaml_path}")
    try:
        raw_text = yaml_path.read_text(encoding="utf-8")
        parsed = yaml.safe_load(raw_text)
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise BadcaseConfigError(
            f"Failed to parse badcase YAML {yaml_path}: {exc}"
        ) from exc
    return validate_badcase_spec(
        parsed,
        base_dir=yaml_path.parent,
        source_path=yaml_path,
        case_ids=case_ids,
        tags=tags,
        required_priorities=required_priorities,
        required_case_ids=required_case_ids,
    )


def build_expected_manifest(
    suite: BadcaseSuiteSpec,
    *,
    rounds: int = 1,
    attempts_override: int | None = None,
) -> dict[str, Any]:
    """Build expected.json manifest from screened cases BEFORE sending requests."""
    if rounds < 1:
        raise BadcaseConfigError(f"rounds must be >= 1, got {rounds}")
    if attempts_override is not None and attempts_override < 1:
        raise BadcaseConfigError(
            f"attempts_override must be >= 1, got {attempts_override}"
        )

    req_prios = set(suite.required_priorities)
    explicit_req_ids = set(suite.required_case_ids)
    effective_required_ids = {
        c.case_id
        for c in suite.cases
        if c.priority in req_prios or c.case_id in explicit_req_ids
    }

    case_entries: list[dict[str, Any]] = []
    expected_attempts_per_round: dict[str, int] = {}
    total_expected = 0
    for case in suite.cases:
        eff_attempts = (
            attempts_override if attempts_override is not None else case.attempts
        )
        expected_attempts_per_round[case.case_id] = eff_attempts
        total_expected += rounds * eff_attempts
        case_entries.append(
            {
                "case_id": case.case_id,
                "priority": case.priority,
                "tags": list(case.tags),
                "required": case.case_id in effective_required_ids,
                "endpoint": case.endpoint,
                "stream": case.stream,
                "attempts": eff_attempts,
                "turns": len(case.turns) if case.turns else 1,
                "request_digest": case.request_digest,
                "rule_digest": case.rule_digest,
                "custom_checker": case.custom_checker,
            }
        )

    return {
        "schema_version": 1,
        "suite_name": suite.name,
        "required_priorities": list(suite.required_priorities),
        "required_case_ids": sorted(effective_required_ids),
        "case_ids": [c.case_id for c in suite.cases],
        "expected_rounds": rounds,
        "expected_attempts": expected_attempts_per_round,
        "total_expected_records": total_expected,
        "cases": case_entries,
    }


def redact_case_for_export(case_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Strip credentials and sensitive headers from a badcase dict before export."""
    cleaned = redact_secrets(dict(case_dict))
    return cleaned if isinstance(cleaned, dict) else {}
