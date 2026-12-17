"""Async execution runner and YAML config loader for specialty test suites (A02)."""

from __future__ import annotations

import asyncio
import copy
import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import yaml

if TYPE_CHECKING:
    import aiohttp

from ai_infra_bench.badcase.assertions import (
    AssertionResult,
    NormalizedResponse,
    evaluate_assertions,
    normalize_chat_or_completion_response,
)
from ai_infra_bench.badcase.runner import (
    _append_assistant_history,
    _build_turn_payload,
    _classify_assertions,
    _send_single_request,
    _serialize_assertion,
)
from ai_infra_bench.badcase.schema import BadcaseTurnSpec
from ai_infra_bench.correctness.common import discover_model, try_flush_cache
from ai_infra_bench.correctness.logits_io import extract_logprobs
from ai_infra_bench.correctness.logits_math import compare_results
from ai_infra_bench.monitor.sanitize import redact_log_text, redact_secrets
from ai_infra_bench.monitor.telemetry import parse_prometheus_text
from ai_infra_bench.result import (
    compute_file_digest,
    compute_text_digest,
    sanitize_json_value,
)
from ai_infra_bench.specialty.generators import (
    A04_COMPATIBLE_GROUPS,
    DEFAULT_BOUNDARY_THRESHOLDS,
    ISOLATED_ONLY_GROUPS,
    GeneratedSpecialtyCase,
    check_boundary_case_response,
    check_cancel_recovery_evidence,
    check_speculative_comparison,
    check_streaming_vs_non_streaming,
    check_tokenizer_roundtrip,
    generate_batch_invariance_cases,
    generate_cancel_recovery_cases,
    generate_long_context_boundary_cases,
    generate_prefix_cache_cases,
    generate_speculative_decoding_cases,
    generate_streaming_thinking_tools_cases,
    generate_tokenizer_cases,
    resolve_groups,
)
from ai_infra_bench.utils.client import _create_bench_client_session
from ai_infra_bench.utils.req import (
    api_url,
    extract_error_message,
    extract_response_metrics,
    prepare_payload,
    sanitize_url,
)


class SpecialtyConfigError(ValueError):
    """Raised when a specialty YAML configuration is invalid."""


@dataclass
class SpecialtyRunConfig:
    """Configuration for executing built-in specialty test groups."""

    groups: Sequence[str] | str | None = None
    base_url: str = "http://127.0.0.1:30000"
    api_key: str = "EMPTY"
    model: str | None = None
    metrics_url: str | None = None
    override_payload: str | Mapping[str, Any] | None = None
    seed: int = 42
    request_timeout_s: float = 60.0
    endpoint: str = "/v1/chat/completions"

    # Prefix cache & batch invariance options
    no_flush_cache: bool = False
    batch_size: int = 4
    top_logprobs: int = 3
    rtol: float = 0.0
    atol: float = 1e-2
    prob_atol: float | None = None
    kl_tol: float | None = None
    require_telemetry: bool = False

    # Long context & boundary options
    boundary_thresholds: tuple[int, ...] = DEFAULT_BOUNDARY_THRESHOLDS
    boundary_mode: str = "prompt"
    output_budget: int = 16
    template_overhead_tokens: int = 0
    context_limit: int | None = None
    use_token_ids: bool = False
    require_token_count: bool = False
    allow_truncation_on_overflow: bool = False

    # Speculative decoding options
    spec_disabled_url: str | None = None
    spec_enabled_url: str | None = None
    spec_disabled_api_key: str | None = None
    spec_enabled_api_key: str | None = None
    spec_disabled_model: str | None = None
    spec_enabled_model: str | None = None
    spec_disabled_artifact: str | Path | Mapping[str, Any] | None = None
    spec_enabled_artifact: str | Path | Mapping[str, Any] | None = None
    spec_mode: str = "deterministic"
    spec_samples: int = 8
    spec_length_diff_tol: float = 5.0
    spec_tvd_tol: float = 0.35
    spec_jsd_tol: float = 0.25

    # Cancel & recovery options
    cancel_settle_s: float = 0.15
    kv_tol_pct: float = 5.0

    # Tokenizer options
    tokenizer_reference_ids: Mapping[str, list[int]] = field(default_factory=dict)
    reference_tokenizer_id: str | None = None


def load_specialty_config(path: str | Path) -> SpecialtyRunConfig:
    """Load and validate a specialty YAML configuration file."""
    cfg_path = Path(path).expanduser().resolve()
    if not cfg_path.is_file():
        raise SpecialtyConfigError(f"Specialty config file not found: {cfg_path}")
    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise SpecialtyConfigError(
            f"Failed to parse specialty YAML {cfg_path}: {exc}"
        ) from exc
    if not isinstance(raw, Mapping):
        raise SpecialtyConfigError("Specialty config root must be a YAML mapping")

    groups = raw.get("groups")
    if groups is not None:
        try:
            resolve_groups(groups)
        except ValueError as exc:
            raise SpecialtyConfigError(str(exc)) from exc

    spec_cfg = (
        raw.get("speculative") if isinstance(raw.get("speculative"), Mapping) else {}
    )
    boundary_cfg = (
        raw.get("boundary") if isinstance(raw.get("boundary"), Mapping) else {}
    )

    def _resolve_artifact(val: Any) -> Any:
        if isinstance(val, str):
            p = Path(val).expanduser()
            if not p.is_absolute():
                p = (cfg_path.parent / p).resolve()
            return str(p)
        return val

    raw_thresh = boundary_cfg.get("thresholds", raw.get("boundary_thresholds"))
    thresholds = (
        tuple(int(x) for x in raw_thresh)
        if isinstance(raw_thresh, (list, tuple)) and raw_thresh
        else DEFAULT_BOUNDARY_THRESHOLDS
    )

    return SpecialtyRunConfig(
        groups=groups,
        base_url=sanitize_url(str(raw.get("base_url") or "http://127.0.0.1:30000")),
        api_key=str(raw.get("api_key") or "EMPTY"),
        model=str(raw["model"]) if raw.get("model") is not None else None,
        metrics_url=(
            str(raw["metrics_url"]) if raw.get("metrics_url") is not None else None
        ),
        override_payload=raw.get("override_payload"),
        seed=int(raw.get("seed", 42)),
        request_timeout_s=float(raw.get("request_timeout_s", 60.0)),
        endpoint=str(raw.get("endpoint") or "/v1/chat/completions"),
        no_flush_cache=bool(raw.get("no_flush_cache", False)),
        batch_size=int(raw.get("batch_size", 4)),
        top_logprobs=int(raw.get("top_logprobs", 3)),
        rtol=float(raw.get("rtol", 0.0)),
        atol=float(raw.get("atol", 1e-2)),
        prob_atol=float(raw["prob_atol"]) if raw.get("prob_atol") is not None else None,
        kl_tol=float(raw["kl_tol"]) if raw.get("kl_tol") is not None else None,
        require_telemetry=bool(raw.get("require_telemetry", False)),
        boundary_thresholds=thresholds,
        boundary_mode=str(boundary_cfg.get("mode", raw.get("boundary_mode", "prompt"))),
        output_budget=int(
            boundary_cfg.get("output_budget", raw.get("output_budget", 16))
        ),
        template_overhead_tokens=int(
            boundary_cfg.get(
                "template_overhead_tokens", raw.get("template_overhead_tokens", 0)
            )
        ),
        context_limit=(
            int(boundary_cfg["context_limit"])
            if boundary_cfg.get("context_limit") is not None
            else (
                int(raw["context_limit"])
                if raw.get("context_limit") is not None
                else None
            )
        ),
        use_token_ids=bool(
            boundary_cfg.get("use_token_ids", raw.get("use_token_ids", False))
        ),
        require_token_count=bool(
            boundary_cfg.get(
                "require_token_count", raw.get("require_token_count", False)
            )
        ),
        allow_truncation_on_overflow=bool(
            boundary_cfg.get(
                "allow_truncation_on_overflow",
                raw.get("allow_truncation_on_overflow", False),
            )
        ),
        spec_disabled_url=(
            sanitize_url(str(spec_cfg["disabled_url"]))
            if spec_cfg.get("disabled_url")
            else None
        ),
        spec_enabled_url=(
            sanitize_url(str(spec_cfg["enabled_url"]))
            if spec_cfg.get("enabled_url")
            else None
        ),
        spec_disabled_model=(
            str(spec_cfg["disabled_model"]) if spec_cfg.get("disabled_model") else None
        ),
        spec_enabled_model=(
            str(spec_cfg["enabled_model"]) if spec_cfg.get("enabled_model") else None
        ),
        spec_disabled_artifact=_resolve_artifact(spec_cfg.get("disabled_artifact")),
        spec_enabled_artifact=_resolve_artifact(spec_cfg.get("enabled_artifact")),
        spec_mode=str(spec_cfg.get("mode", raw.get("spec_mode", "deterministic"))),
        spec_samples=int(spec_cfg.get("samples", raw.get("spec_samples", 8))),
        spec_length_diff_tol=float(spec_cfg.get("length_diff_tol", 5.0)),
        spec_tvd_tol=float(spec_cfg.get("tvd_tol", 0.35)),
        spec_jsd_tol=float(spec_cfg.get("jsd_tol", 0.25)),
        cancel_settle_s=float(raw.get("cancel_settle_s", 0.15)),
        kv_tol_pct=float(raw.get("kv_tol_pct", 5.0)),
        tokenizer_reference_ids=dict(raw.get("tokenizer_reference_ids") or {}),
        reference_tokenizer_id=(
            str(raw["reference_tokenizer_id"])
            if raw.get("reference_tokenizer_id") is not None
            else None
        ),
    )


def compute_specialty_exit_code(group_results: Sequence[Mapping[str, Any]]) -> int:
    """Compute exit code with strict precedence 2 > 1 > 0."""
    if not group_results:
        return 2
    for grp in group_results:
        status = grp.get("status")
        counts = grp.get("counts") or {}
        if status != "ok":
            return 2
        if int(counts.get("unverifiable", 0)) > 0 or int(counts.get("error", 0)) > 0:
            return 2
    for grp in group_results:
        if grp.get("passed") is False:
            return 1
    return 0


# ---------------------------------------------------------------------------
# Async Transport & Telemetry Helpers
# ---------------------------------------------------------------------------


async def _fetch_prometheus_metrics(
    session: aiohttp.ClientSession,
    base_url: str,
    metrics_url: str | None = None,
) -> dict[str, Any] | None:
    import aiohttp

    url = metrics_url or api_url(base_url, "/metrics")
    try:
        async with session.get(url) as resp:
            if not 200 <= resp.status < 300:
                return None
            text = await resp.text()
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
        return None
    if not text.strip() or text.lstrip()[:15].lower().startswith(
        ("<!doctype", "<html")
    ):
        return None
    parsed = parse_prometheus_text(text)
    parsed["ts"] = round(time.time(), 3)
    return parsed


async def _probe_get_json(
    session: aiohttp.ClientSession, url: str
) -> dict[str, Any] | None:
    import aiohttp

    try:
        async with session.get(url) as resp:
            if not 200 <= resp.status < 300:
                return None
            parsed = json.loads(await resp.text())
            return dict(parsed) if isinstance(parsed, Mapping) else None
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError, json.JSONDecodeError):
        return None


async def _discover_context_limit(
    session: aiohttp.ClientSession, base_url: str
) -> int | None:
    sgl = await _probe_get_json(session, api_url(base_url, "/get_server_info"))
    if isinstance(sgl, Mapping):
        s_args = (
            sgl.get("server_args")
            if isinstance(sgl.get("server_args"), Mapping)
            else sgl
        )
        val = s_args.get("max_total_tokens")
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
    models = await _probe_get_json(session, api_url(base_url, "/v1/models"))
    if isinstance(models, Mapping) and isinstance(models.get("data"), list):
        for entry in models["data"]:
            if isinstance(entry, Mapping):
                val = entry.get("max_model_len")
                if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                    return val
    return None


def _extract_token_ids_payload(data: Mapping[str, Any]) -> list[int] | None:
    for key in ("tokens", "input_ids", "ids"):
        val = data.get(key)
        if isinstance(val, list) and all(
            isinstance(x, int) and not isinstance(x, bool) for x in val
        ):
            return list(val)
    return None


async def _post_tokenize(
    session: aiohttp.ClientSession,
    base_url: str,
    payload: Mapping[str, Any],
    *,
    model: str | None = None,
) -> tuple[list[int] | None, str | None]:
    import aiohttp

    req_body = copy.deepcopy(dict(payload))
    if model and "model" not in req_body:
        req_body["model"] = model
    url = api_url(base_url, "/tokenize")
    try:
        async with session.post(url, json=req_body) as resp:
            raw_text = await resp.text()
            if resp.status != 200:
                return None, f"/tokenize returned HTTP {resp.status}"
            parsed = json.loads(raw_text)
    except (
        aiohttp.ClientError,
        asyncio.TimeoutError,
        OSError,
        json.JSONDecodeError,
    ) as exc:
        return None, f"/tokenize failed: {exc}"
    if not isinstance(parsed, Mapping):
        return None, "/tokenize returned non-object JSON"
    tids = _extract_token_ids_payload(parsed)
    if tids is None:
        return None, "/tokenize response missing integer tokens/input_ids list"
    return tids, None


async def _post_detokenize(
    session: aiohttp.ClientSession,
    base_url: str,
    token_ids: Sequence[int],
    *,
    model: str | None = None,
) -> tuple[str | None, str | None]:
    import aiohttp

    req_body: dict[str, Any] = {"tokens": list(token_ids)}
    if model:
        req_body["model"] = model
    url = api_url(base_url, "/detokenize")
    try:
        async with session.post(url, json=req_body) as resp:
            raw_text = await resp.text()
            if resp.status != 200:
                return None, f"/detokenize returned HTTP {resp.status}"
            parsed = json.loads(raw_text)
    except (
        aiohttp.ClientError,
        asyncio.TimeoutError,
        OSError,
        json.JSONDecodeError,
    ) as exc:
        return None, f"/detokenize failed: {exc}"
    if not isinstance(parsed, Mapping):
        return None, "/detokenize returned non-object JSON"
    for key in ("prompt", "text", "decoded_text"):
        if isinstance(parsed.get(key), str):
            return str(parsed[key]), None
    return None, "/detokenize response missing prompt/text field"


def _case_record(
    *,
    case_id: str,
    group: str,
    status: str,
    passed: bool | None,
    failure_type: str,
    assertions: Sequence[AssertionResult],
    extra: Mapping[str, Any] | None = None,
    api_key: str = "EMPTY",
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "case_id": case_id,
        "group": group,
        "status": status,
        "passed": passed,
        "failure_type": failure_type,
        "assertions": [_serialize_assertion(a) for a in assertions],
    }
    if extra:
        for k, v in extra.items():
            rec[str(k)] = redact_secrets(v)
    return sanitize_json_value(rec)


def _summarize_group_cases(
    group: str,
    case_records: Sequence[Mapping[str, Any]],
    *,
    observed_conditions: Mapping[str, Any],
    telemetry: Mapping[str, Any],
    evidence_claims: Mapping[str, Any],
    notes: Sequence[str] = (),
    force_status: str | None = None,
    force_passed: bool | None = None,
    use_forced_passed: bool = False,
) -> dict[str, Any]:
    total = len(case_records)
    passed_cnt = sum(1 for c in case_records if c.get("passed") is True)
    failed_cnt = sum(
        1 for c in case_records if c.get("failure_type") == "assertion_failed"
    )
    unverifiable_cnt = sum(
        1 for c in case_records if c.get("failure_type") == "unverifiable"
    )
    err_cnt = sum(
        1
        for c in case_records
        if c.get("failure_type") in ("request_error", "checker_error")
    )
    obs_cnt = sum(
        1
        for c in case_records
        if c.get("failure_type") == "ok" and c.get("passed") is None
    )

    if force_status is not None:
        status = force_status
    elif total == 0 or err_cnt > 0 or unverifiable_cnt > 0:
        status = "incomplete"
    else:
        status = "ok"

    if use_forced_passed:
        overall_passed = force_passed
    elif failed_cnt > 0:
        overall_passed = False
    elif status != "ok" or obs_cnt > 0 or passed_cnt == 0:
        overall_passed = None
    else:
        overall_passed = True

    return sanitize_json_value(
        {
            "group": group,
            "a04_compatible": group in A04_COMPATIBLE_GROUPS,
            "isolated_only": group in ISOLATED_ONLY_GROUPS,
            "status": status,
            "passed": overall_passed,
            "counts": {
                "total": total,
                "passed": passed_cnt,
                "failed": failed_cnt,
                "unverifiable": unverifiable_cnt,
                "observed_only": obs_cnt,
                "error": err_cnt,
            },
            "observed_conditions": redact_secrets(dict(observed_conditions)),
            "telemetry": redact_secrets(dict(telemetry)),
            "evidence_claims": dict(evidence_claims),
            "notes": [str(n) for n in notes],
            "cases": list(case_records),
        }
    )


def _extract_cached_token_count(raw_response: Mapping[str, Any] | None) -> int | None:
    if not isinstance(raw_response, Mapping):
        return None
    metrics = extract_response_metrics(raw_response)
    val = metrics.get("cached_tokens")
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    details = metrics.get("cached_tokens_details")
    if isinstance(details, Mapping):
        for k in ("cached_tokens", "hit_tokens", "num_cached_tokens"):
            dv = details.get(k)
            if isinstance(dv, int) and not isinstance(dv, bool):
                return dv
    return None


def _extract_server_batch_size(raw_response: Mapping[str, Any] | None) -> int | None:
    if not isinstance(raw_response, Mapping):
        return None
    candidates: list[Any] = [raw_response.get("batch_size")]
    for container_key in ("meta_info", "sglext", "usage"):
        sub = raw_response.get(container_key)
        if isinstance(sub, Mapping):
            candidates.append(sub.get("batch_size"))
            candidates.append(sub.get("running_batch_size"))
    choices = raw_response.get("choices") or []
    if choices and isinstance(choices[0], Mapping):
        c_meta = choices[0].get("meta_info")
        if isinstance(c_meta, Mapping):
            candidates.append(c_meta.get("batch_size"))
    for cand in candidates:
        if isinstance(cand, int) and not isinstance(cand, bool):
            return cand
    return None


# ---------------------------------------------------------------------------
# Group Runners
# ---------------------------------------------------------------------------


def _compare_pair_logprobs(
    label: str,
    ref_raw: Mapping[str, Any] | None,
    tgt_raw: Mapping[str, Any] | None,
    *,
    ref_name: str,
    tgt_name: str,
    endpoint: str,
    config: SpecialtyRunConfig,
) -> tuple[AssertionResult, dict[str, Any] | None]:
    if not isinstance(ref_raw, Mapping) or not isinstance(tgt_raw, Mapping):
        return (
            AssertionResult(
                rule=f"{label}.logprobs",
                passed=None,
                failure_type="unverifiable",
                expected_summary="valid JSON responses for both runs",
                actual_summary=None,
                detail="missing raw response for logprobs comparison",
            ),
            None,
        )
    try:
        ref_lp = extract_logprobs(
            ref_name, dict(ref_raw), endpoint=endpoint, case_name=label
        )
        tgt_lp = extract_logprobs(
            tgt_name, dict(tgt_raw), endpoint=endpoint, case_name=label
        )
    except ValueError as exc:
        return (
            AssertionResult(
                rule=f"{label}.logprobs",
                passed=None,
                failure_type="unverifiable",
                expected_summary="token logprobs on both runs",
                actual_summary=None,
                detail=f"missing or invalid logprobs: {exc}",
            ),
            None,
        )

    cmp_top = any(t.top_logprobs for t in ref_lp.tokens) and any(
        t.top_logprobs for t in tgt_lp.tokens
    )
    cmp_res = compare_results(
        ref_lp,
        tgt_lp,
        rtol=config.rtol,
        atol=config.atol,
        compare_top_logprobs=cmp_top,
        prob_atol=config.prob_atol,
        kl_tol=config.kl_tol,
    )
    matched_positions = sum(1 for diff in cmp_res.token_diffs if diff.token_match)
    total_positions = len(cmp_res.token_diffs)
    stats = {
        "tokens_match": cmp_res.tokens_match,
        "matched_positions": matched_positions,
        "total_positions": total_positions,
        "first_divergence_pos": cmp_res.first_divergence_pos,
        "max_selected_diff": cmp_res.max_selected_diff,
        "max_prob_diff": cmp_res.max_prob_diff,
        "max_kl_div": cmp_res.max_kl_div,
    }
    return (
        AssertionResult(
            rule=f"{label}.logprobs_invariance",
            passed=cmp_res.passed,
            failure_type="ok" if cmp_res.passed else "assertion_failed",
            expected_summary={"rtol": config.rtol, "atol": config.atol},
            actual_summary=stats,
            detail=(
                ""
                if cmp_res.passed
                else (
                    f"invariance violation: tokens_match={cmp_res.tokens_match}, "
                    f"first_div={cmp_res.first_divergence_pos}, max_diff={cmp_res.max_selected_diff}"
                )
            ),
        ),
        stats,
    )


async def _run_prefix_cache_group(
    session: aiohttp.ClientSession,
    config: SpecialtyRunConfig,
    model: str | None,
) -> dict[str, Any]:
    cases = generate_prefix_cache_cases(
        seed=config.seed,
        max_tokens=16,
        top_logprobs=config.top_logprobs,
        endpoint=config.endpoint,
    )
    full_case, anchor_case, partial_case = cases[0], cases[1], cases[2]

    flush_attempts: list[dict[str, Any]] = []
    if not config.no_flush_cache:
        flushed1, detail1 = await try_flush_cache(config.base_url, config.api_key)
        flush_attempts.append(
            {"stage": "before_full", "flushed": flushed1, "detail": detail1}
        )
    else:
        flush_attempts.append(
            {
                "stage": "before_full",
                "flushed": False,
                "detail": "disabled (--no-flush-cache)",
            }
        )

    pre_metrics = await _fetch_prometheus_metrics(
        session, config.base_url, config.metrics_url
    )

    # Full prefix reuse: cold vs warm identical request
    assert full_case.payload is not None
    cold_full = await _send_single_request(
        session,
        base_url=config.base_url,
        endpoint=full_case.endpoint,
        payload=full_case.payload,
        stream=False,
        model=model,
        override_payload=config.override_payload,
        api_key=config.api_key,
        request_id="spec-pc-full-cold",
    )
    warm_full = await _send_single_request(
        session,
        base_url=config.base_url,
        endpoint=full_case.endpoint,
        payload=full_case.payload,
        stream=False,
        model=model,
        override_payload=config.override_payload,
        api_key=config.api_key,
        request_id="spec-pc-full-warm",
    )

    # Partial prefix reuse: cold partial -> flush -> anchor -> warm partial
    if not config.no_flush_cache:
        flushed2, detail2 = await try_flush_cache(config.base_url, config.api_key)
        flush_attempts.append(
            {"stage": "before_partial_cold", "flushed": flushed2, "detail": detail2}
        )
    assert partial_case.payload is not None and anchor_case.payload is not None
    cold_partial = await _send_single_request(
        session,
        base_url=config.base_url,
        endpoint=partial_case.endpoint,
        payload=partial_case.payload,
        stream=False,
        model=model,
        override_payload=config.override_payload,
        api_key=config.api_key,
        request_id="spec-pc-partial-cold",
    )
    if not config.no_flush_cache:
        flushed3, detail3 = await try_flush_cache(config.base_url, config.api_key)
        flush_attempts.append(
            {"stage": "before_partial_anchor", "flushed": flushed3, "detail": detail3}
        )
    anchor_resp = await _send_single_request(
        session,
        base_url=config.base_url,
        endpoint=anchor_case.endpoint,
        payload=anchor_case.payload,
        stream=False,
        model=model,
        override_payload=config.override_payload,
        api_key=config.api_key,
        request_id="spec-pc-partial-anchor",
    )
    warm_partial = await _send_single_request(
        session,
        base_url=config.base_url,
        endpoint=partial_case.endpoint,
        payload=partial_case.payload,
        stream=False,
        model=model,
        override_payload=config.override_payload,
        api_key=config.api_key,
        request_id="spec-pc-partial-warm",
    )
    post_metrics = await _fetch_prometheus_metrics(
        session, config.base_url, config.metrics_url
    )

    warm_full_cached = _extract_cached_token_count(warm_full.raw_response)
    warm_partial_cached = _extract_cached_token_count(warm_partial.raw_response)
    prom_hit_pct = (
        post_metrics.get("cache_hit_pct") if isinstance(post_metrics, Mapping) else None
    )
    cache_hit_observed = bool(
        (warm_full_cached is not None and warm_full_cached > 0)
        or (warm_partial_cached is not None and warm_partial_cached > 0)
        or (prom_hit_pct is not None and float(prom_hit_pct) > 0.0)
    )

    case_records: list[dict[str, Any]] = []
    for label, case_obj, cold_r, warm_r in (
        ("full_prefix_reuse", full_case, cold_full, warm_full),
        ("partial_prefix_reuse", partial_case, cold_partial, warm_partial),
    ):
        req_errs: list[AssertionResult] = []
        for tag, r in (("cold", cold_r), ("warm", warm_r)):
            if r.error_message or (r.http_status is not None and r.http_status >= 400):
                req_errs.append(
                    AssertionResult(
                        rule=f"{label}.{tag}_request",
                        passed=None,
                        failure_type="request_error",
                        expected_summary="HTTP 200",
                        actual_summary=f"http_status={r.http_status}",
                        detail=redact_log_text(
                            r.error_message or f"HTTP {r.http_status}",
                            (config.api_key,),
                        ),
                    )
                )
        if req_errs:
            st, ps, ft = _classify_assertions(req_errs)
            case_records.append(
                _case_record(
                    case_id=case_obj.case_id,
                    group="prefix_cache",
                    status=st,
                    passed=ps,
                    failure_type=ft,
                    assertions=req_errs,
                )
            )
            continue

        cmp_assert, cmp_stats = _compare_pair_logprobs(
            label,
            cold_r.raw_response,
            warm_r.raw_response,
            ref_name=f"{config.base_url} [cold]",
            tgt_name=f"{config.base_url} [warm]",
            endpoint=case_obj.endpoint,
            config=config,
        )
        assertions = [cmp_assert]
        # Apply non-claim rule when logprobs match but cache hit was NOT observed
        if (
            cmp_assert.failure_type == "ok"
            and cmp_assert.passed is True
            and not cache_hit_observed
        ):
            if config.require_telemetry:
                assertions.append(
                    AssertionResult(
                        rule=f"{label}.cache_hit_telemetry",
                        passed=None,
                        failure_type="unverifiable",
                        expected_summary="cached_tokens > 0 or Prometheus cache_hit_pct > 0",
                        actual_summary={
                            "warm_full_cached_tokens": warm_full_cached,
                            "warm_partial_cached_tokens": warm_partial_cached,
                            "prometheus_cache_hit_pct": prom_hit_pct,
                        },
                        detail="cache hit not observed in telemetry; required by --require-telemetry",
                    )
                )
            else:
                st, _, ft = "ok", None, "ok"
                case_records.append(
                    _case_record(
                        case_id=case_obj.case_id,
                        group="prefix_cache",
                        status=st,
                        passed=None,  # Observed conditions only; never claim cache hit passed=True
                        failure_type=ft,
                        assertions=assertions,
                        extra={"comparison": cmp_stats, "cache_hit_observed": False},
                    )
                )
                continue

        st, ps, ft = _classify_assertions(assertions)
        case_records.append(
            _case_record(
                case_id=case_obj.case_id,
                group="prefix_cache",
                status=st,
                passed=ps,
                failure_type=ft,
                assertions=assertions,
                extra={
                    "comparison": cmp_stats,
                    "cache_hit_observed": cache_hit_observed,
                },
            )
        )

    notes: list[str] = []
    if not cache_hit_observed:
        notes.append(
            "Cache hit was NOT observed in response usage or metrics telemetry; "
            "report describes observed request conditions only."
        )
    if anchor_resp.error_message:
        notes.append(f"Partial-prefix anchor warning: {anchor_resp.error_message}")

    observed_conditions = {
        "flush_attempts": flush_attempts,
        "request_sequence": [
            "full_cold",
            "full_warm",
            "partial_cold",
            "partial_anchor",
            "partial_warm",
        ],
        "shared_prefix_chars": full_case.metadata.get("shared_prefix_chars"),
        "temperature": 0.0,
        "seed": config.seed,
    }
    telemetry = {
        "warm_full_cached_tokens": warm_full_cached,
        "warm_partial_cached_tokens": warm_partial_cached,
        "pre_metrics_cache_hit_pct": (
            pre_metrics.get("cache_hit_pct") if pre_metrics else None
        ),
        "post_metrics_cache_hit_pct": prom_hit_pct,
        "cache_hit_observed": cache_hit_observed,
    }
    evidence_claims = {
        "cache_hit_claimed": cache_hit_observed,
        "evidence_level": (
            "telemetry_verified" if cache_hit_observed else "observed_conditions_only"
        ),
    }

    has_fail = any(c.get("failure_type") == "assertion_failed" for c in case_records)
    has_err_or_unv = any(
        c.get("failure_type") in ("request_error", "checker_error", "unverifiable")
        for c in case_records
    )
    if has_err_or_unv:
        return _summarize_group_cases(
            "prefix_cache",
            case_records,
            observed_conditions=observed_conditions,
            telemetry=telemetry,
            evidence_claims=evidence_claims,
            notes=notes,
            force_status="incomplete",
            force_passed=None,
            use_forced_passed=True,
        )
    if has_fail:
        return _summarize_group_cases(
            "prefix_cache",
            case_records,
            observed_conditions=observed_conditions,
            telemetry=telemetry,
            evidence_claims=evidence_claims,
            notes=notes,
            force_status="ok",
            force_passed=False,
            use_forced_passed=True,
        )
    if not cache_hit_observed:
        return _summarize_group_cases(
            "prefix_cache",
            case_records,
            observed_conditions=observed_conditions,
            telemetry=telemetry,
            evidence_claims=evidence_claims,
            notes=notes,
            force_status="ok",
            force_passed=None,
            use_forced_passed=True,
        )
    return _summarize_group_cases(
        "prefix_cache",
        case_records,
        observed_conditions=observed_conditions,
        telemetry=telemetry,
        evidence_claims=evidence_claims,
        notes=notes,
    )


async def _run_batch_invariance_group(
    session: aiohttp.ClientSession,
    config: SpecialtyRunConfig,
    model: str | None,
) -> dict[str, Any]:
    cases = generate_batch_invariance_cases(
        batch_size=config.batch_size,
        seed=config.seed,
        max_tokens=16,
        top_logprobs=config.top_logprobs,
        endpoint=config.endpoint,
    )
    target_case = cases[0]
    filler_cases = cases[1:]
    assert target_case.payload is not None

    # 1. Isolated BS=1 request
    bs1_resp = await _send_single_request(
        session,
        base_url=config.base_url,
        endpoint=target_case.endpoint,
        payload=target_case.payload,
        stream=False,
        model=model,
        override_payload=config.override_payload,
        api_key=config.api_key,
        request_id="spec-batch-bs1",
    )

    # 2. Mixed-length concurrent submission
    async def _timed_send(
        req_id: str, case_obj: GeneratedSpecialtyCase
    ) -> tuple[NormalizedResponse, float, float]:
        assert case_obj.payload is not None
        t0 = time.monotonic()
        resp = await _send_single_request(
            session,
            base_url=config.base_url,
            endpoint=case_obj.endpoint,
            payload=case_obj.payload,
            stream=False,
            model=model,
            override_payload=config.override_payload,
            api_key=config.api_key,
            request_id=req_id,
        )
        t1 = time.monotonic()
        return resp, t0, t1

    batch_tasks = [_timed_send("spec-batch-bsn-target", target_case)]
    for idx, f_case in enumerate(filler_cases):
        batch_tasks.append(_timed_send(f"spec-batch-bsn-filler-{idx}", f_case))

    # Optional mid-batch Prometheus scrape after short delay
    async def _scrape_mid_batch() -> dict[str, Any] | None:
        await asyncio.sleep(0.01)
        return await _fetch_prometheus_metrics(
            session, config.base_url, config.metrics_url
        )

    batch_results, mid_metrics = await asyncio.gather(
        asyncio.gather(*batch_tasks), _scrape_mid_batch()
    )
    bsn_resp, tgt_start, tgt_end = batch_results[0]
    filler_timings = [(s, e) for _, s, e in batch_results[1:]]
    overlap_count = sum(
        1
        for f_start, f_end in filler_timings
        if f_start <= tgt_end and tgt_start <= f_end
    )

    server_batch_size = _extract_server_batch_size(bsn_resp.raw_response)
    prom_running = (
        mid_metrics.get("running_reqs") if isinstance(mid_metrics, Mapping) else None
    )
    co_batch_observed = bool(
        (server_batch_size is not None and server_batch_size >= 2)
        or (prom_running is not None and int(prom_running) >= 2)
    )

    assertions: list[AssertionResult] = []
    for tag, r in (("bs1", bs1_resp), ("bsn", bsn_resp)):
        if r.error_message or (r.http_status is not None and r.http_status >= 400):
            assertions.append(
                AssertionResult(
                    rule=f"batch_invariance.{tag}_request",
                    passed=None,
                    failure_type="request_error",
                    expected_summary="HTTP 200",
                    actual_summary=f"http_status={r.http_status}",
                    detail=redact_log_text(
                        r.error_message or f"HTTP {r.http_status}", (config.api_key,)
                    ),
                )
            )

    cmp_stats: dict[str, Any] | None = None
    if not assertions:
        cmp_assert, cmp_stats = _compare_pair_logprobs(
            "batch_invariance",
            bs1_resp.raw_response,
            bsn_resp.raw_response,
            ref_name=f"{config.base_url} [bs=1]",
            tgt_name=f"{config.base_url} [bs={config.batch_size}]",
            endpoint=target_case.endpoint,
            config=config,
        )
        assertions.append(cmp_assert)
        if (
            cmp_assert.failure_type == "ok"
            and cmp_assert.passed is True
            and not co_batch_observed
        ):
            if config.require_telemetry:
                assertions.append(
                    AssertionResult(
                        rule="batch_invariance.co_batch_telemetry",
                        passed=None,
                        failure_type="unverifiable",
                        expected_summary="server batch_size >= 2 or Prometheus running_reqs >= 2",
                        actual_summary={
                            "server_batch_size": server_batch_size,
                            "prometheus_running_reqs": prom_running,
                            "client_overlap_count": overlap_count,
                        },
                        detail="same-batch server scheduling not observed; required by --require-telemetry",
                    )
                )

    st, ps, ft = _classify_assertions(assertions)
    if ft == "ok" and ps is True and not co_batch_observed:
        ps = None  # Non-claim: only client-side concurrent submission observed

    case_rec = _case_record(
        case_id=target_case.case_id,
        group="batch_invariance",
        status=st,
        passed=ps,
        failure_type=ft,
        assertions=assertions,
        extra={
            "comparison": cmp_stats,
            "client_concurrent_overlap_count": overlap_count,
            "co_batch_observed": co_batch_observed,
        },
    )

    notes: list[str] = []
    if not co_batch_observed:
        notes.append(
            "Same-batch server execution was NOT observed in server telemetry; "
            "report describes observed client-side concurrent submission conditions only."
        )

    observed_conditions = {
        "batch_size_requested": config.batch_size,
        "filler_count": len(filler_cases),
        "client_concurrent_overlap_count": overlap_count,
        "temperature": 0.0,
        "seed": config.seed,
    }
    telemetry = {
        "server_batch_size": server_batch_size,
        "prometheus_mid_batch_running_reqs": prom_running,
        "co_batch_observed": co_batch_observed,
    }
    evidence_claims = {
        "same_batch_claimed": co_batch_observed,
        "evidence_level": (
            "telemetry_verified" if co_batch_observed else "observed_conditions_only"
        ),
    }

    if ft in ("request_error", "checker_error", "unverifiable"):
        return _summarize_group_cases(
            "batch_invariance",
            [case_rec],
            observed_conditions=observed_conditions,
            telemetry=telemetry,
            evidence_claims=evidence_claims,
            notes=notes,
            force_status="incomplete",
            force_passed=None,
            use_forced_passed=True,
        )
    if ft == "assertion_failed":
        return _summarize_group_cases(
            "batch_invariance",
            [case_rec],
            observed_conditions=observed_conditions,
            telemetry=telemetry,
            evidence_claims=evidence_claims,
            notes=notes,
            force_status="ok",
            force_passed=False,
            use_forced_passed=True,
        )
    if not co_batch_observed:
        return _summarize_group_cases(
            "batch_invariance",
            [case_rec],
            observed_conditions=observed_conditions,
            telemetry=telemetry,
            evidence_claims=evidence_claims,
            notes=notes,
            force_status="ok",
            force_passed=None,
            use_forced_passed=True,
        )
    return _summarize_group_cases(
        "batch_invariance",
        [case_rec],
        observed_conditions=observed_conditions,
        telemetry=telemetry,
        evidence_claims=evidence_claims,
        notes=notes,
    )


async def _run_long_context_boundary_group(
    session: aiohttp.ClientSession,
    config: SpecialtyRunConfig,
    model: str | None,
) -> dict[str, Any]:
    effective_context_limit = config.context_limit
    if effective_context_limit is None:
        effective_context_limit = await _discover_context_limit(
            session, config.base_url
        )

    # Probe /tokenize capability for chat template overhead & exact length calibration
    probe_ids, _ = await _post_tokenize(
        session, config.base_url, {"prompt": "hello"}, model=model
    )
    tokenize_supported = probe_ids is not None

    template_overhead = config.template_overhead_tokens
    if (
        tokenize_supported
        and config.endpoint == "/v1/chat/completions"
        and template_overhead == 0
    ):
        empty_ids, _ = await _post_tokenize(
            session,
            config.base_url,
            {"messages": [{"role": "user", "content": ""}]},
            model=model,
        )
        if empty_ids is not None:
            template_overhead = len(empty_ids)

    cases = generate_long_context_boundary_cases(
        thresholds=config.boundary_thresholds,
        output_budget=config.output_budget,
        template_overhead_tokens=template_overhead,
        context_limit=effective_context_limit,
        boundary_mode=config.boundary_mode,
        endpoint=config.endpoint,
        use_token_ids=config.use_token_ids,
        seed=config.seed,
    )

    # If /tokenize is supported and text prompts are used, calibrate each boundary payload
    # so server tokenization hits exact expected_prompt_tokens.
    calibrated_cases: list[tuple[GeneratedSpecialtyCase, int | None]] = []
    for case_obj in cases:
        if (
            case_obj.metadata.get("subtest") == "boundary"
            and tokenize_supported
            and not case_obj.metadata.get("use_token_ids")
        ):
            target_pt = int(case_obj.metadata["expected_prompt_tokens"])
            anchor_code = str(case_obj.metadata["anchor_code"])
            adjusted_case, measured_pt = await _calibrate_case_with_remote_tokenize(
                session,
                config.base_url,
                case_obj,
                target_prompt_tokens=target_pt,
                anchor_code=anchor_code,
                model=model,
            )
            calibrated_cases.append((adjusted_case, measured_pt))
        elif case_obj.metadata.get("use_token_ids"):
            calibrated_cases.append(
                (case_obj, case_obj.metadata.get("expected_prompt_tokens"))
            )
        else:
            calibrated_cases.append((case_obj, None))

    case_records: list[dict[str, Any]] = []
    for case_obj, measured_pt in calibrated_cases:
        assert case_obj.payload is not None
        norm_resp = await _send_single_request(
            session,
            base_url=config.base_url,
            endpoint=case_obj.endpoint,
            payload=case_obj.payload,
            stream=False,
            model=model,
            override_payload=config.override_payload,
            api_key=config.api_key,
            request_id=f"spec-{case_obj.case_id}",
        )
        usage = (
            norm_resp.raw_response.get("usage")
            if isinstance(norm_resp.raw_response, Mapping)
            else None
        )
        if case_obj.metadata.get("subtest") == "boundary":
            assertions = check_boundary_case_response(
                case_obj,
                http_status=norm_resp.http_status,
                norm_resp=norm_resp,
                measured_prompt_tokens=measured_pt,
                usage=usage if isinstance(usage, Mapping) else None,
                require_token_count=config.require_token_count,
                allow_truncation_on_overflow=config.allow_truncation_on_overflow,
            )
        else:
            assertions = evaluate_assertions(norm_resp, case_obj.assert_rules)

        st, ps, ft = _classify_assertions(assertions)
        actual_pt = (
            usage.get("prompt_tokens")
            if isinstance(usage, Mapping)
            and isinstance(usage.get("prompt_tokens"), int)
            else measured_pt
        )
        case_records.append(
            _case_record(
                case_id=case_obj.case_id,
                group="long_context_boundary",
                status=st,
                passed=ps,
                failure_type=ft,
                assertions=assertions,
                extra={
                    "subtest": case_obj.metadata.get("subtest"),
                    "threshold": case_obj.metadata.get("threshold"),
                    "delta": case_obj.metadata.get("delta"),
                    "expected_prompt_tokens": case_obj.metadata.get(
                        "expected_prompt_tokens"
                    ),
                    "actual_prompt_tokens": actual_pt,
                    "output_budget": case_obj.metadata.get("output_budget"),
                    "template_overhead_tokens": template_overhead,
                    "expect_overflow": case_obj.metadata.get("expect_overflow"),
                    "http_status": norm_resp.http_status,
                    "finish_reason": norm_resp.finish_reason,
                },
            )
        )

    observed_conditions = {
        "thresholds": list(config.boundary_thresholds),
        "boundary_mode": config.boundary_mode,
        "output_budget": config.output_budget,
        "template_overhead_tokens": template_overhead,
        "context_limit": effective_context_limit,
        "endpoint": config.endpoint,
    }
    telemetry = {
        "tokenize_supported": tokenize_supported,
        "discovered_context_limit": effective_context_limit,
    }
    evidence_claims = {
        "token_count_calibrated_via_tokenize": tokenize_supported,
    }
    return _summarize_group_cases(
        "long_context_boundary",
        case_records,
        observed_conditions=observed_conditions,
        telemetry=telemetry,
        evidence_claims=evidence_claims,
    )


async def _calibrate_case_with_remote_tokenize(
    session: aiohttp.ClientSession,
    base_url: str,
    case_obj: GeneratedSpecialtyCase,
    *,
    target_prompt_tokens: int,
    anchor_code: str,
    model: str | None,
) -> tuple[GeneratedSpecialtyCase, int | None]:
    """Use remote /tokenize endpoint to dial payload to exact target_prompt_tokens."""
    assert case_obj.payload is not None
    suffix = f" Reply with only {anchor_code}."
    base_pl = copy.deepcopy(case_obj.payload)

    def _build_pl(filler_count: int) -> dict[str, Any]:
        fillers = " ".join(f"t{i % 97}" for i in range(max(0, filler_count)))
        text = (f"{fillers}{suffix}").strip()
        pl = copy.deepcopy(base_pl)
        if case_obj.endpoint == "/v1/completions":
            pl["prompt"] = text
        else:
            pl["messages"] = [{"role": "user", "content": text}]
        return pl

    low = 0
    high = max(16, target_prompt_tokens * 2 + 16)
    best_count = 0
    best_pl = _build_pl(0)
    best_len: int | None = None

    while low <= high:
        mid = (low + high) // 2
        cand = _build_pl(mid)
        tids, _ = await _post_tokenize(session, base_url, cand, model=model)
        if tids is None:
            return case_obj, None
        cur_len = len(tids)
        if best_len is None or abs(cur_len - target_prompt_tokens) < abs(
            best_len - target_prompt_tokens
        ):
            best_count = mid
            best_pl = cand
            best_len = cur_len
        if cur_len == target_prompt_tokens:
            return (
                GeneratedSpecialtyCase(**{**case_obj.__dict__, "payload": cand}),
                cur_len,
            )
        if cur_len < target_prompt_tokens:
            low = mid + 1
        else:
            high = mid - 1

    # Local neighborhood scan for BPE boundary alignment
    for offset in range(-3, 4):
        cand_n = max(0, best_count + offset)
        cand = _build_pl(cand_n)
        tids, _ = await _post_tokenize(session, base_url, cand, model=model)
        if tids is not None:
            cur_len = len(tids)
            if cur_len == target_prompt_tokens:
                return (
                    GeneratedSpecialtyCase(**{**case_obj.__dict__, "payload": cand}),
                    cur_len,
                )
            if best_len is None or abs(cur_len - target_prompt_tokens) < abs(
                best_len - target_prompt_tokens
            ):
                best_pl = cand
                best_len = cur_len

    return GeneratedSpecialtyCase(**{**case_obj.__dict__, "payload": best_pl}), best_len


def _load_spec_artifact(
    artifact: str | Path | Mapping[str, Any],
) -> list[NormalizedResponse]:
    if isinstance(artifact, Mapping):
        data: Any = dict(artifact)
    else:
        p = Path(artifact).expanduser().resolve()
        if not p.is_file():
            raise SpecialtyConfigError(f"Speculative artifact file not found: {p}")
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() in (".yaml", ".yml"):
            data = yaml.safe_load(text)
        else:
            data = json.loads(text)

    if isinstance(data, Mapping):
        items = data.get("responses") or data.get("cases") or [data]
    elif isinstance(data, list):
        items = data
    else:
        raise SpecialtyConfigError(
            "Speculative artifact must be a JSON/YAML object or list"
        )

    out: list[NormalizedResponse] = []
    for item in items:
        if isinstance(item, Mapping) and "choices" in item:
            out.append(normalize_chat_or_completion_response(dict(item)))
        elif isinstance(item, Mapping):
            # Simplified artifact format: {content, finish_reason, token_ids, logprobs}
            out.append(
                NormalizedResponse(
                    content=str(item.get("content") or ""),
                    reasoning_content=str(item.get("reasoning_content") or ""),
                    tool_calls=list(item.get("tool_calls") or []),
                    finish_reason=item.get("finish_reason"),
                    token_ids=item.get("token_ids"),
                    logprobs=item.get("logprobs"),
                    raw_response=(
                        dict(item.get("raw_response"))
                        if isinstance(item.get("raw_response"), Mapping)
                        else None
                    ),
                    http_status=int(item.get("http_status", 200)),
                    error_message=item.get("error_message"),
                    latency_ms=None,
                )
            )
    return out


async def _run_speculative_decoding_group(
    session: aiohttp.ClientSession,
    config: SpecialtyRunConfig,
    model: str | None,
) -> dict[str, Any]:
    cases = generate_speculative_decoding_cases(
        mode=config.spec_mode,
        num_samples=config.spec_samples,
        seed=config.seed,
        max_tokens=32,
        top_logprobs=config.top_logprobs,
        endpoint=config.endpoint,
    )

    has_artifacts = (
        config.spec_disabled_artifact is not None
        and config.spec_enabled_artifact is not None
    )
    has_live_pair = bool(config.spec_disabled_url and config.spec_enabled_url)

    if not has_artifacts and not has_live_pair:
        missing_assert = AssertionResult(
            rule="speculative_endpoints_or_artifacts",
            passed=None,
            failure_type="unverifiable",
            expected_summary="explicitly labeled disabled & enabled endpoints or offline artifacts",
            actual_summary={
                "spec_disabled_url": config.spec_disabled_url,
                "spec_enabled_url": config.spec_enabled_url,
                "has_artifacts": has_artifacts,
            },
            detail=(
                "speculative_decoding requires two explicitly labeled endpoints "
                "(--spec-disabled-url and --spec-enabled-url) or offline artifacts"
            ),
        )
        rec = _case_record(
            case_id="speculative-decoding-setup",
            group="speculative_decoding",
            status="incomplete",
            passed=None,
            failure_type="unverifiable",
            assertions=[missing_assert],
        )
        return _summarize_group_cases(
            "speculative_decoding",
            [rec],
            observed_conditions={"mode": config.spec_mode, "source": "missing"},
            telemetry={},
            evidence_claims={"speculative_comparison_executed": False},
            notes=[missing_assert.detail],
        )

    disabled_resps: list[NormalizedResponse] = []
    enabled_resps: list[NormalizedResponse] = []
    telemetry: dict[str, Any] = {}

    if has_artifacts:
        try:
            disabled_resps = _load_spec_artifact(config.spec_disabled_artifact)  # type: ignore[arg-type]
            enabled_resps = _load_spec_artifact(config.spec_enabled_artifact)  # type: ignore[arg-type]
        except (
            SpecialtyConfigError,
            OSError,
            json.JSONDecodeError,
            yaml.YAMLError,
        ) as exc:
            err_assert = AssertionResult(
                rule="speculative_artifacts",
                passed=None,
                failure_type="checker_error",
                expected_summary="readable offline speculative artifacts",
                actual_summary=type(exc).__name__,
                detail=str(exc),
            )
            rec = _case_record(
                case_id="speculative-artifacts",
                group="speculative_decoding",
                status="incomplete",
                passed=None,
                failure_type="checker_error",
                assertions=[err_assert],
            )
            return _summarize_group_cases(
                "speculative_decoding",
                [rec],
                observed_conditions={"mode": config.spec_mode, "source": "artifacts"},
                telemetry={},
                evidence_claims={"speculative_comparison_executed": False},
            )
        source_kind = "artifacts"
    else:
        assert config.spec_disabled_url and config.spec_enabled_url
        dis_url = config.spec_disabled_url
        en_url = config.spec_enabled_url
        dis_key = config.spec_disabled_api_key or config.api_key
        en_key = config.spec_enabled_api_key or config.api_key
        dis_model = (
            config.spec_disabled_model
            or model
            or await discover_model(session, dis_url, dis_key)
        )
        en_model = (
            config.spec_enabled_model
            or model
            or await discover_model(session, en_url, en_key)
        )

        dis_info = await _probe_get_json(session, api_url(dis_url, "/get_server_info"))
        en_info = await _probe_get_json(session, api_url(en_url, "/get_server_info"))
        telemetry["disabled_server_info"] = (
            dis_info.get("speculative_algorithm") if dis_info else None
        )
        telemetry["enabled_server_info"] = (
            en_info.get("speculative_algorithm") if en_info else None
        )

        for idx, case_obj in enumerate(cases):
            assert case_obj.payload is not None
            dis_r, en_r = await asyncio.gather(
                _send_single_request(
                    session,
                    base_url=dis_url,
                    endpoint=case_obj.endpoint,
                    payload=case_obj.payload,
                    stream=False,
                    model=dis_model,
                    override_payload=config.override_payload,
                    api_key=dis_key,
                    request_id=f"spec-dis-{idx}",
                ),
                _send_single_request(
                    session,
                    base_url=en_url,
                    endpoint=case_obj.endpoint,
                    payload=case_obj.payload,
                    stream=False,
                    model=en_model,
                    override_payload=config.override_payload,
                    api_key=en_key,
                    request_id=f"spec-en-{idx}",
                ),
            )
            disabled_resps.append(dis_r)
            enabled_resps.append(en_r)
        source_kind = "live_endpoints"

    assertions, cmp_metrics = check_speculative_comparison(
        disabled_resps,
        enabled_resps,
        mode=config.spec_mode,
        length_diff_tol=config.spec_length_diff_tol,
        tvd_tol=config.spec_tvd_tol,
        jsd_tol=config.spec_jsd_tol,
        logprob_rtol=config.rtol,
        logprob_atol=config.atol,
    )
    st, ps, ft = _classify_assertions(assertions)
    rec = _case_record(
        case_id=f"speculative-{config.spec_mode}",
        group="speculative_decoding",
        status=st,
        passed=ps,
        failure_type=ft,
        assertions=assertions,
        extra={"metrics": cmp_metrics},
    )
    return _summarize_group_cases(
        "speculative_decoding",
        [rec],
        observed_conditions={"mode": config.spec_mode, "source": source_kind},
        telemetry={**telemetry, **cmp_metrics},
        evidence_claims={"speculative_comparison_executed": True},
    )


async def _run_streaming_thinking_tools_group(
    session: aiohttp.ClientSession,
    config: SpecialtyRunConfig,
    model: str | None,
) -> dict[str, Any]:
    cases = generate_streaming_thinking_tools_cases(seed=config.seed)
    case_records: list[dict[str, Any]] = []

    for case_obj in cases:
        if not case_obj.turns:
            assert case_obj.payload is not None
            ns_resp = await _send_single_request(
                session,
                base_url=config.base_url,
                endpoint=case_obj.endpoint,
                payload=case_obj.payload,
                stream=False,
                model=model,
                override_payload=config.override_payload,
                api_key=config.api_key,
                request_id=f"spec-{case_obj.case_id}-ns",
            )
            st_resp = await _send_single_request(
                session,
                base_url=config.base_url,
                endpoint=case_obj.endpoint,
                payload=case_obj.payload,
                stream=True,
                model=model,
                override_payload=config.override_payload,
                api_key=config.api_key,
                request_id=f"spec-{case_obj.case_id}-st",
            )
            assertions = check_streaming_vs_non_streaming(
                ns_resp,
                st_resp,
                expect_thinking=case_obj.metadata.get("expect_thinking"),
                constrained_mode=case_obj.metadata.get("constrained_mode"),
                assert_rules=case_obj.assert_rules,
            )
            st, ps, ft = _classify_assertions(assertions)
            case_records.append(
                _case_record(
                    case_id=case_obj.case_id,
                    group="streaming_thinking_tools",
                    status=st,
                    passed=ps,
                    failure_type=ft,
                    assertions=assertions,
                    extra={
                        "subtest": case_obj.metadata.get("subtest"),
                        "non_stream_finish_reason": ns_resp.finish_reason,
                        "stream_finish_reason": st_resp.finish_reason,
                        "non_stream_tool_calls": len(ns_resp.tool_calls),
                        "stream_tool_calls": len(st_resp.tool_calls),
                    },
                )
            )
            continue

        # Multi-turn tool call + tool response parity (both non-streaming and streaming)
        all_assertions: list[AssertionResult] = []
        ns_history: list[dict[str, Any]] = []
        st_history: list[dict[str, Any]] = []

        for t_idx, raw_turn in enumerate(case_obj.turns):
            turn_spec = BadcaseTurnSpec(
                turn_index=t_idx,
                payload=copy.deepcopy(raw_turn.get("payload")),
                payload_path=None,
                user=raw_turn.get("user"),
                assert_rules=dict(raw_turn.get("assert") or {}),
            )
            ns_pl = _build_turn_payload(turn_spec, t_idx, ns_history)
            st_pl = _build_turn_payload(turn_spec, t_idx, st_history)

            # Align tool_call_id in tool-role message with actual assistant tool_call id
            if t_idx > 0:
                for hist_ref, pl_ref in ((ns_history, ns_pl), (st_history, st_pl)):
                    last_tc_id = None
                    for msg in reversed(hist_ref):
                        if msg.get("role") == "assistant" and msg.get("tool_calls"):
                            last_tc_id = msg["tool_calls"][0].get("id")
                            break
                    if last_tc_id and isinstance(pl_ref.get("messages"), list):
                        for msg in pl_ref["messages"]:
                            if (
                                msg.get("role") == "tool"
                                and msg.get("tool_call_id") == "call_weather_1"
                            ):
                                msg["tool_call_id"] = last_tc_id

            ns_r = await _send_single_request(
                session,
                base_url=config.base_url,
                endpoint=case_obj.endpoint,
                payload=ns_pl,
                stream=False,
                model=model,
                override_payload=config.override_payload,
                api_key=config.api_key,
                request_id=f"spec-{case_obj.case_id}-t{t_idx}-ns",
            )
            st_r = await _send_single_request(
                session,
                base_url=config.base_url,
                endpoint=case_obj.endpoint,
                payload=st_pl,
                stream=True,
                model=model,
                override_payload=config.override_payload,
                api_key=config.api_key,
                request_id=f"spec-{case_obj.case_id}-t{t_idx}-st",
            )
            _append_assistant_history(ns_history, ns_r)
            _append_assistant_history(st_history, st_r)

            turn_asserts = check_streaming_vs_non_streaming(
                ns_r, st_r, assert_rules=turn_spec.assert_rules
            )
            for a in turn_asserts:
                all_assertions.append(
                    AssertionResult(
                        rule=f"turn{t_idx}.{a.rule}",
                        passed=a.passed,
                        failure_type=a.failure_type,
                        expected_summary=a.expected_summary,
                        actual_summary=a.actual_summary,
                        detail=a.detail,
                    )
                )
            if any(
                a.failure_type in ("request_error", "assertion_failed")
                for a in turn_asserts
            ):
                break

        st, ps, ft = _classify_assertions(all_assertions)
        case_records.append(
            _case_record(
                case_id=case_obj.case_id,
                group="streaming_thinking_tools",
                status=st,
                passed=ps,
                failure_type=ft,
                assertions=all_assertions,
                extra={"subtest": case_obj.metadata.get("subtest")},
            )
        )

    return _summarize_group_cases(
        "streaming_thinking_tools",
        case_records,
        observed_conditions={"endpoint": config.endpoint, "stream_vs_non_stream": True},
        telemetry={},
        evidence_claims={"stream_parity_checked": True},
    )


async def _run_cancel_recovery_group(
    session: aiohttp.ClientSession,
    config: SpecialtyRunConfig,
    model: str | None,
) -> dict[str, Any]:
    cases = generate_cancel_recovery_cases(seed=config.seed, endpoint=config.endpoint)
    abort_case, probe_case = cases[0], cases[1]
    assert abort_case.payload is not None and probe_case.payload is not None

    pre_metrics = await _fetch_prometheus_metrics(
        session, config.base_url, config.metrics_url
    )

    # 1. Start streaming request and abort mid-stream
    abort_payload = prepare_payload(
        abort_case.payload,
        model=model,
        override_payload=config.override_payload,
        stream=True,
    )
    url = api_url(config.base_url, abort_case.endpoint)
    chunks_received_before_cancel = 0
    abort_error: str | None = None
    during_metrics: dict[str, Any] | None = None
    import aiohttp

    from ai_infra_bench.performance.core import _iter_sse_events

    try:
        async with session.post(
            url, json=abort_payload, headers={"X-Request-ID": "spec-cancel-abort"}
        ) as resp:
            if resp.status != 200:
                abort_error = f"stream abort probe returned HTTP {resp.status}"
            else:
                async for _, chunk_str in _iter_sse_events(resp):
                    if chunk_str == "[DONE]":
                        break
                    chunks_received_before_cancel += 1
                    during_metrics = await _fetch_prometheus_metrics(
                        session, config.base_url, config.metrics_url
                    )
                    # Explicitly disconnect mid-stream after first chunk
                    resp.close()
                    break
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
        abort_error = f"{type(exc).__name__}: {exc}"

    if abort_error is not None:
        err_assert = AssertionResult(
            rule="cancel_midstream_abort",
            passed=None,
            failure_type="request_error",
            expected_summary="streaming HTTP 200 aborted mid-stream",
            actual_summary=abort_error,
            detail=abort_error,
        )
        rec = _case_record(
            case_id=abort_case.case_id,
            group="cancel_recovery",
            status="error",
            passed=None,
            failure_type="request_error",
            assertions=[err_assert],
        )
        return _summarize_group_cases(
            "cancel_recovery",
            [rec],
            observed_conditions={"chunks_before_cancel": chunks_received_before_cancel},
            telemetry={"pre_metrics": pre_metrics, "during_metrics": during_metrics},
            evidence_claims={
                "kv_reclaim_claimed": False,
                "serviceability_passed": None,
            },
            force_status="incomplete",
            force_passed=None,
            use_forced_passed=True,
        )

    await asyncio.sleep(max(0.0, config.cancel_settle_s))
    post_metrics = await _fetch_prometheus_metrics(
        session, config.base_url, config.metrics_url
    )

    # 2. Follow-up health check + inference probe
    health_ok: bool | None = None
    for health_path in ("/health", "/v1/models"):
        try:
            async with session.get(api_url(config.base_url, health_path)) as h_resp:
                if h_resp.status == 200:
                    health_ok = True
                    break
                if h_resp.status >= 500:
                    health_ok = False
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
            health_ok = False

    followup_resp = await _send_single_request(
        session,
        base_url=config.base_url,
        endpoint=probe_case.endpoint,
        payload=probe_case.payload,
        stream=False,
        model=model,
        override_payload=config.override_payload,
        api_key=config.api_key,
        request_id="spec-cancel-followup",
    )
    followup_assertions = evaluate_assertions(followup_resp, probe_case.assert_rules)

    evidence = check_cancel_recovery_evidence(
        health_ok=health_ok,
        followup_assertions=followup_assertions,
        pre_metrics=pre_metrics,
        during_metrics=during_metrics,
        post_metrics=post_metrics,
        kv_tol_pct=config.kv_tol_pct,
    )

    kv_info = evidence["kv_reclaim_evidence"]
    svc_info = evidence["serviceability"]
    assertions = list(followup_assertions)
    if kv_info["telemetry_available"]:
        assertions.append(
            AssertionResult(
                rule="cancel_kv_and_running_reclaim",
                passed=bool(
                    kv_info["running_reqs_reclaimed"] and kv_info["kv_cache_reclaimed"]
                ),
                failure_type=(
                    "ok"
                    if (
                        kv_info["running_reqs_reclaimed"]
                        and kv_info["kv_cache_reclaimed"]
                    )
                    else "assertion_failed"
                ),
                expected_summary={
                    "running_reqs_le": (pre_metrics or {}).get("running_reqs"),
                    "kv_cache_pct_le": (
                        float((pre_metrics or {}).get("kv_cache_pct") or 0.0)
                        + config.kv_tol_pct
                    ),
                },
                actual_summary={
                    "post_running_reqs": (post_metrics or {}).get("running_reqs"),
                    "post_kv_cache_pct": (post_metrics or {}).get("kv_cache_pct"),
                },
                detail=(
                    ""
                    if (
                        kv_info["running_reqs_reclaimed"]
                        and kv_info["kv_cache_reclaimed"]
                    )
                    else "running_reqs or kv_cache_pct did not recover to baseline after stream cancel"
                ),
            )
        )
    else:
        assertions.append(
            AssertionResult(
                rule="cancel_kv_telemetry",
                passed=None,
                failure_type="unverifiable",
                expected_summary="Prometheus /metrics running_reqs and kv_cache_pct",
                actual_summary=None,
                detail=kv_info["note"],
            )
        )

    st, ps, ft = _classify_assertions(assertions)
    rec = _case_record(
        case_id=probe_case.case_id,
        group="cancel_recovery",
        status=st,
        passed=ps,
        failure_type=ft,
        assertions=assertions,
        extra={
            "chunks_before_cancel": chunks_received_before_cancel,
            "serviceability": svc_info,
            "kv_reclaim_evidence": kv_info,
        },
    )

    notes = [kv_info["note"]] if not kv_info["telemetry_available"] else []
    return _summarize_group_cases(
        "cancel_recovery",
        [rec],
        observed_conditions={
            "chunks_before_cancel": chunks_received_before_cancel,
            "cancel_settle_s": config.cancel_settle_s,
            "serviceability": svc_info,
        },
        telemetry=kv_info,
        evidence_claims={
            "serviceability_passed": svc_info["passed"],
            "kv_reclaim_claimed": kv_info["claimed"],
        },
        notes=notes,
        force_status=evidence["status"],
        force_passed=evidence["passed"],
        use_forced_passed=True,
    )


async def _run_tokenizer_group(
    session: aiohttp.ClientSession,
    config: SpecialtyRunConfig,
    model: str | None,
) -> dict[str, Any]:
    cases = generate_tokenizer_cases()

    ref_tokenizer = None
    if config.reference_tokenizer_id:
        try:
            from transformers import AutoTokenizer  # type: ignore[import-not-found]

            ref_tokenizer = AutoTokenizer.from_pretrained(config.reference_tokenizer_id)
        except Exception as exc:
            err_assert = AssertionResult(
                rule="reference_tokenizer_load",
                passed=None,
                failure_type="checker_error",
                expected_summary=config.reference_tokenizer_id,
                actual_summary=type(exc).__name__,
                detail=f"failed to load reference tokenizer: {exc}",
            )
            rec = _case_record(
                case_id="tokenizer-ref-load",
                group="tokenizer",
                status="error",
                passed=None,
                failure_type="checker_error",
                assertions=[err_assert],
            )
            return _summarize_group_cases(
                "tokenizer",
                [rec],
                observed_conditions={
                    "reference_tokenizer_id": config.reference_tokenizer_id
                },
                telemetry={"tokenize_supported": False},
                evidence_claims={"tokenizer_verified": False},
            )

    case_records: list[dict[str, Any]] = []
    tokenize_supported_any = False

    for case_obj in cases:
        pl = dict(case_obj.payload or {})
        base_msgs = pl.pop("baseline_messages", None)

        encode_ids, tok_err = await _post_tokenize(
            session, config.base_url, pl, model=model
        )
        if encode_ids is None:
            unv = AssertionResult(
                rule="tokenizer_capability",
                passed=None,
                failure_type="unverifiable",
                expected_summary="HTTP 200 from /tokenize",
                actual_summary=tok_err,
                detail=tok_err or "endpoint lacks /tokenize capability",
            )
            case_records.append(
                _case_record(
                    case_id=case_obj.case_id,
                    group="tokenizer",
                    status="incomplete",
                    passed=None,
                    failure_type="unverifiable",
                    assertions=[unv],
                )
            )
            continue

        tokenize_supported_any = True
        repeat_ids, _ = await _post_tokenize(session, config.base_url, pl, model=model)

        decoded_text: str | None = None
        if isinstance(pl.get("prompt"), str):
            decoded_text, _ = await _post_detokenize(
                session, config.base_url, encode_ids, model=model
            )

        base_chat_ids: list[int] | None = None
        if base_msgs is not None:
            base_chat_ids, _ = await _post_tokenize(
                session, config.base_url, {"messages": base_msgs}, model=model
            )

        ref_ids: list[int] | None = config.tokenizer_reference_ids.get(case_obj.case_id)
        if (
            ref_ids is None
            and ref_tokenizer is not None
            and isinstance(pl.get("prompt"), str)
        ):
            ref_ids = list(ref_tokenizer.encode(pl["prompt"]))

        assertions = check_tokenizer_roundtrip(
            case_obj,
            encode_ids=encode_ids,
            decoded_text=decoded_text,
            repeat_encode_ids=repeat_ids,
            base_chat_ids=base_chat_ids,
            reference_ids=ref_ids,
        )
        st, ps, ft = _classify_assertions(assertions)
        case_records.append(
            _case_record(
                case_id=case_obj.case_id,
                group="tokenizer",
                status=st,
                passed=ps,
                failure_type=ft,
                assertions=assertions,
                extra={"token_count": len(encode_ids)},
            )
        )

    return _summarize_group_cases(
        "tokenizer",
        case_records,
        observed_conditions={"endpoint": "/tokenize + /detokenize"},
        telemetry={"tokenize_supported": tokenize_supported_any},
        evidence_claims={"tokenizer_verified": tokenize_supported_any},
    )


# ---------------------------------------------------------------------------
# Suite Orchestrator
# ---------------------------------------------------------------------------


async def execute_specialty_suite(
    config: SpecialtyRunConfig,
    *,
    details_dir: Path | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Execute selected specialty groups and write pre-flight + JSONL details if requested."""
    selected_groups = resolve_groups(config.groups)
    eff_run_id = run_id or f"specialty-{uuid.uuid4().hex[:12]}"

    # Persist expected.json BEFORE any HTTP request when details_dir is provided.
    expected_path_obj: Path | None = None
    cases_path_obj: Path | None = None
    if details_dir is not None:
        details_dir_obj = Path(details_dir)
        details_dir_obj.mkdir(parents=True, exist_ok=True)
        expected_path_obj = details_dir_obj / "expected.json"
        cases_path_obj = details_dir_obj / "cases.jsonl"
        expected_manifest = {
            "schema_version": 1,
            "run_id": eff_run_id,
            "groups": list(selected_groups),
            "a04_compatible_groups": [
                g for g in selected_groups if g in A04_COMPATIBLE_GROUPS
            ],
            "isolated_only_groups": [
                g for g in selected_groups if g in ISOLATED_ONLY_GROUPS
            ],
            "request_digest": compute_text_digest(
                json.dumps(
                    {
                        "groups": list(selected_groups),
                        "seed": config.seed,
                        "boundary_thresholds": list(config.boundary_thresholds),
                        "batch_size": config.batch_size,
                        "spec_mode": config.spec_mode,
                    },
                    sort_keys=True,
                )
            ),
        }
        expected_path_obj.write_text(
            json.dumps(
                sanitize_json_value(expected_manifest), indent=2, ensure_ascii=False
            )
            + "\n",
            encoding="utf-8",
        )

    session = _create_bench_client_session(
        max_concurrency=max(4, config.batch_size + 2),
        api_key=config.api_key,
        request_timeout=config.request_timeout_s,
    )

    group_results: list[dict[str, Any]] = []
    async with session:
        resolved_model = config.model
        if resolved_model is None:
            resolved_model = await discover_model(
                session, config.base_url, config.api_key
            )

        for grp in selected_groups:
            if grp == "prefix_cache":
                res = await _run_prefix_cache_group(session, config, resolved_model)
            elif grp == "batch_invariance":
                res = await _run_batch_invariance_group(session, config, resolved_model)
            elif grp == "long_context_boundary":
                res = await _run_long_context_boundary_group(
                    session, config, resolved_model
                )
            elif grp == "speculative_decoding":
                res = await _run_speculative_decoding_group(
                    session, config, resolved_model
                )
            elif grp == "streaming_thinking_tools":
                res = await _run_streaming_thinking_tools_group(
                    session, config, resolved_model
                )
            elif grp == "cancel_recovery":
                res = await _run_cancel_recovery_group(session, config, resolved_model)
            elif grp == "tokenizer":
                res = await _run_tokenizer_group(session, config, resolved_model)
            else:
                raise ValueError(f"Unsupported specialty group {grp!r}")
            group_results.append(res)

    if cases_path_obj is not None:
        with cases_path_obj.open("w", encoding="utf-8") as fh:
            for grp_res in group_results:
                for case_rec in grp_res.get("cases") or []:
                    row = {"run_id": eff_run_id, **dict(case_rec)}
                    fh.write(
                        json.dumps(sanitize_json_value(row), ensure_ascii=False) + "\n"
                    )

    exit_code = compute_specialty_exit_code(group_results)
    if exit_code == 2:
        overall_status = "incomplete"
        overall_passed: bool | None = None
    elif exit_code == 1:
        overall_status = "ok"
        overall_passed = False
    else:
        overall_status = "ok"
        if any(g.get("passed") is True for g in group_results) and all(
            g.get("passed") is not None for g in group_results
        ):
            overall_passed = True
        else:
            overall_passed = None

    agg_counts = {
        key: sum(int((g.get("counts") or {}).get(key, 0)) for g in group_results)
        for key in (
            "total",
            "passed",
            "failed",
            "unverifiable",
            "observed_only",
            "error",
        )
    }

    summary: dict[str, Any] = {
        "schema_version": 1,
        "kind": "specialty",
        "run_id": eff_run_id,
        "model": resolved_model,
        "status": overall_status,
        "passed": overall_passed,
        "exit_code": exit_code,
        "selected_groups": list(selected_groups),
        "a04_compatible_groups": [
            g for g in selected_groups if g in A04_COMPATIBLE_GROUPS
        ],
        "isolated_only_groups": [
            g for g in selected_groups if g in ISOLATED_ONLY_GROUPS
        ],
        "counts": agg_counts,
        "groups": {g["group"]: g for g in group_results},
    }
    if (
        details_dir is not None
        and cases_path_obj is not None
        and expected_path_obj is not None
    ):
        details_dir_name = Path(details_dir).name
        summary["details_path"] = f"{details_dir_name}/{cases_path_obj.name}"
        summary["details_digest"] = compute_file_digest(cases_path_obj)
        summary["expected_path"] = f"{details_dir_name}/{expected_path_obj.name}"
        summary["expected_digest"] = compute_file_digest(expected_path_obj)

    return sanitize_json_value(summary)
