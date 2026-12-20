"""Job parameter validation, YAML suite normalization, preview, and idempotency hashing."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from ai_infra_bench.monitor.sanitize import redact_secrets
from ai_infra_bench.performance.bench_utils import (
    BENCH_AIOHTTP_TIMEOUT_SECONDS,
    compute_shared_prefix_len,
    parse_goodput,
)
from ai_infra_bench.suite import (
    SUITE_DEFAULT_DATASET_CONCURRENCY,
    SUITE_DEFAULT_DATASET_REPEAT,
    SUITE_DEFAULT_DATASET_SHOTS,
    SUITE_DEFAULT_LOGITS_ATOL,
    SUITE_DEFAULT_LOGITS_MAX_TOKENS,
    SUITE_DEFAULT_LOGITS_RTOL,
    SUITE_DEFAULT_LOGITS_TOP_K,
    SUITE_DEFAULT_PERF_CONCURRENCY,
    SUITE_DEFAULT_PERF_NUM_REQUESTS,
    SUITE_DEFAULT_PERF_WARMUP,
    SuiteConfigError,
    extract_suite_root_defaults,
    inherit_suite_value,
    resolve_suite_local_path,
)
from ai_infra_bench.utils.req import parse_override_payload

SUPPORTED_JOB_TYPES = (
    "bench",
    "slo",
    "eval_dataset",
    "eval_logits",
    "eval_hidden_states",
    "badcase",
    "stress",
    "suite",
)

SUPPORTED_BENCH_DATASETS = ("random", "gsm8k", "gpqa", "sharegpt")
SUPPORTED_EVAL_DATASETS = ("gsm8k", "aime25", "gpqa", "hle", "constrained_decoding")


class JobValidationError(ValueError):
    """Structured validation error mapped to HTTP 400 with stable ``code`` and ``field``."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "validation_failed",
        field: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.field = field


def _as_int(
    raw: Any,
    *,
    field: str,
    default: int | None = None,
    min_value: int | None = None,
    max_value: int | None = None,
    allow_none: bool = False,
) -> int | None:
    if raw is None or raw == "":
        if default is not None:
            return default
        if allow_none:
            return None
        raise JobValidationError(f"{field} 不能为空", code="missing_field", field=field)
    if isinstance(raw, bool):
        raise JobValidationError(
            f"{field} 必须是整数", code="invalid_param", field=field
        )
    try:
        if isinstance(raw, float) and not raw.is_integer():
            raise ValueError("not an integer")
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise JobValidationError(
            f"{field} 必须是整数，收到 {raw!r}", code="invalid_param", field=field
        ) from exc
    if min_value is not None and val < min_value:
        raise JobValidationError(
            f"{field} 必须 >= {min_value}，收到 {val}",
            code="invalid_param",
            field=field,
        )
    if max_value is not None and val > max_value:
        raise JobValidationError(
            f"{field} 必须 <= {max_value}，收到 {val}",
            code="invalid_param",
            field=field,
        )
    return val


def _as_float(
    raw: Any,
    *,
    field: str,
    default: float | None = None,
    min_value: float | None = None,
    max_value: float | None = None,
    exclusive_min: float | None = None,
    allow_none: bool = False,
    allow_inf: bool = False,
) -> float | None:
    if raw is None or raw == "":
        if default is not None:
            return default
        if allow_none:
            return None
        raise JobValidationError(f"{field} 不能为空", code="missing_field", field=field)
    if isinstance(raw, bool):
        raise JobValidationError(
            f"{field} 必须是数值", code="invalid_param", field=field
        )
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise JobValidationError(
            f"{field} 必须是数值，收到 {raw!r}", code="invalid_param", field=field
        ) from exc
    if math.isnan(val) or (not allow_inf and math.isinf(val)):
        raise JobValidationError(
            f"{field} 必须是有限数值，收到 {raw!r}", code="invalid_param", field=field
        )
    if min_value is not None and val < min_value:
        raise JobValidationError(
            f"{field} 必须 >= {min_value}，收到 {val}",
            code="invalid_param",
            field=field,
        )
    if exclusive_min is not None and val <= exclusive_min:
        raise JobValidationError(
            f"{field} 必须 > {exclusive_min}，收到 {val}",
            code="invalid_param",
            field=field,
        )
    if max_value is not None and val > max_value:
        raise JobValidationError(
            f"{field} 必须 <= {max_value}，收到 {val}",
            code="invalid_param",
            field=field,
        )
    return val


def _as_bool(raw: Any, *, field: str, default: bool = False) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    raise JobValidationError(
        f"{field} 必须是布尔值，收到 {raw!r}", code="invalid_param", field=field
    )


_HEADER_NAME_RE = re.compile(r"^[A-Za-z0-9!#$%&'*+\-.^_`|~]+$")


def validate_headers_opt(raw: Any, field: str = "headers") -> dict[str, str] | None:
    """Validate optional custom HTTP headers mapping without CR/LF or invalid names."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise JobValidationError(
            f"{field} 必须是对象 (Header 名称到字符串值的映射)",
            code="invalid_param",
            field=field,
        )
    if not raw:
        return None
    cleaned: dict[str, str] = {}
    seen_ci: dict[str, str] = {}
    for raw_k, raw_v in raw.items():
        if not isinstance(raw_k, str):
            raise JobValidationError(
                f"{field}: Header 名称必须是字符串",
                code="invalid_param",
                field=field,
            )
        key = raw_k.strip()
        if not key or not _HEADER_NAME_RE.fullmatch(key):
            raise JobValidationError(
                f"{field}: 非法 Header 名称 {raw_k!r}",
                code="invalid_param",
                field=f"{field}.{raw_k}",
            )
        lower_k = key.lower()
        if lower_k in seen_ci:
            raise JobValidationError(
                f"{field}: Header 名称大小写重复 ({seen_ci[lower_k]!r} 与 {key!r})",
                code="invalid_param",
                field=f"{field}.{key}",
            )
        if raw_v is None or not isinstance(raw_v, str):
            raise JobValidationError(
                f"{field}.{key}: Header 值必须是字符串",
                code="invalid_param",
                field=f"{field}.{key}",
            )
        if "\r" in raw_v or "\n" in raw_v:
            raise JobValidationError(
                f"{field}.{key}: Header 值不能包含换行符",
                code="invalid_param",
                field=f"{field}.{key}",
            )
        seen_ci[lower_k] = key
        cleaned[key] = raw_v
    return cleaned or None


def _merge_validated_headers(
    base: Mapping[str, str] | None,
    override: Mapping[str, str] | None,
) -> dict[str, str] | None:
    if not base and not override:
        return None
    merged: dict[str, str] = {}
    ci_map: dict[str, str] = {}
    for src in (base, override):
        if not src:
            continue
        for k, v in src.items():
            lk = k.lower()
            if lk in ci_map:
                merged.pop(ci_map[lk], None)
            ci_map[lk] = k
            merged[k] = v
    return merged or None


def _normalize_override_payload(raw: Any, field: str) -> str | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, Mapping):
        return json.dumps(dict(raw), ensure_ascii=False)
    if isinstance(raw, str):
        try:
            parse_override_payload(raw)
        except ValueError as exc:
            raise JobValidationError(
                f"{field} 必须是合法 JSON 对象: {exc}",
                code="invalid_param",
                field=field,
            ) from exc
        return raw
    raise JobValidationError(
        f"{field} 必须是 JSON 对象或 JSON 字符串", code="invalid_param", field=field
    )


def validate_bench_params(
    params: Mapping[str, Any], *, prefix: str = "params"
) -> dict[str, Any]:
    if not isinstance(params, Mapping):
        raise JobValidationError(
            "params 必须是对象", code="invalid_param", field=prefix
        )

    prompt = params.get("prompt")
    payload_path = params.get("payload_path")
    dataset = params.get("dataset")
    if prompt is not None and payload_path:
        raise JobValidationError(
            "不能同时设置 prompt 与 payload_path",
            code="invalid_param",
            field=f"{prefix}.payload_path",
        )
    if payload_path and dataset:
        raise JobValidationError(
            "不能同时设置 dataset 与 payload_path",
            code="invalid_param",
            field=f"{prefix}.dataset",
        )
    if dataset is None and prompt is None and not payload_path:
        dataset = "random"
    if dataset is not None and dataset not in SUPPORTED_BENCH_DATASETS:
        raise JobValidationError(
            f"不支持的压测数据集 {dataset!r}，可选: {', '.join(SUPPORTED_BENCH_DATASETS)}",
            code="invalid_param",
            field=f"{prefix}.dataset",
        )

    # Parse qps list
    raw_qps = params.get("qps")
    qps_list: list[float] | None = None
    if raw_qps is not None and raw_qps != "":
        items = raw_qps if isinstance(raw_qps, (list, tuple)) else [raw_qps]
        if not items:
            qps_list = None
        else:
            qps_list = []
            for idx, item in enumerate(items):
                val = _as_float(
                    item,
                    field=f"{prefix}.qps[{idx}]",
                    exclusive_min=0.0,
                )
                assert val is not None
                qps_list.append(val)

    # Parse request_rate (scalar legacy)
    raw_rr = params.get("request_rate")
    req_rate: float | None = None
    if raw_rr is not None and raw_rr != "" and raw_rr != "unlimited":
        req_rate = _as_float(
            raw_rr,
            field=f"{prefix}.request_rate",
            exclusive_min=0.0,
            allow_inf=True,
        )
        if req_rate is not None and math.isinf(req_rate):
            req_rate = None
    if qps_list and req_rate is not None:
        raise JobValidationError(
            "不能同时指定 qps 与 request_rate",
            code="invalid_param",
            field=f"{prefix}.qps",
        )

    # Parse max_concurrency (explicitly preserve null/unlimited when QPS is set!)
    raw_mc = params.get("max_concurrency")
    mc_list: list[int | None]
    if raw_mc is None or raw_mc == "":
        mc_list = [None] if qps_list else [32]
    elif isinstance(raw_mc, (list, tuple)):
        if not raw_mc:
            mc_list = [None] if qps_list else [32]
        else:
            mc_list = []
            for idx, item in enumerate(raw_mc):
                if item is None or item == "unlimited":
                    mc_list.append(None)
                else:
                    val = _as_int(
                        item,
                        field=f"{prefix}.max_concurrency[{idx}]",
                        min_value=1,
                    )
                    mc_list.append(val)
    elif raw_mc == "unlimited":
        mc_list = [None]
    else:
        mc_list = [_as_int(raw_mc, field=f"{prefix}.max_concurrency", min_value=1)]

    raw_in_len = params.get("input_len")
    if dataset == "random":
        input_len = _as_int(
            raw_in_len,
            field=f"{prefix}.input_len",
            default=1024,
            min_value=1,
        )
    else:
        input_len = (
            _as_int(
                raw_in_len,
                field=f"{prefix}.input_len",
                min_value=1,
            )
            if raw_in_len is not None
            else None
        )
    output_len = _as_int(
        params.get("output_len"),
        field=f"{prefix}.output_len",
        default=256,
        min_value=0,
    )
    raw_num_req = params.get("num_requests")
    if dataset == "random" or prompt is not None:
        num_requests = _as_int(
            raw_num_req,
            field=f"{prefix}.num_requests",
            default=64,
            min_value=1,
        )
    else:
        num_requests = (
            _as_int(
                raw_num_req,
                field=f"{prefix}.num_requests",
                min_value=1,
            )
            if raw_num_req is not None
            else None
        )
    disable_warmup = _as_bool(
        params.get("disable_warmup"),
        field=f"{prefix}.disable_warmup",
        default=False,
    )
    num_warmup = _as_int(
        params.get("num_warmup_requests"),
        field=f"{prefix}.num_warmup_requests",
        default=0 if disable_warmup else 5,
        min_value=0,
    )
    if disable_warmup:
        num_warmup = 0

    repeat = _as_int(
        params.get("repeat"),
        field=f"{prefix}.repeat",
        default=1,
        min_value=1,
    )
    seed = _as_int(
        params.get("seed"),
        field=f"{prefix}.seed",
        default=42,
    )
    cache_ratio = _as_float(
        params.get("cache_ratio"),
        field=f"{prefix}.cache_ratio",
        default=0.0,
        min_value=0.0,
        max_value=1.0,
    )
    range_ratio = _as_float(
        params.get("random_range_ratio"),
        field=f"{prefix}.random_range_ratio",
        default=1.0,
        min_value=0.0,
        max_value=1.0,
    )
    burstiness = _as_float(
        params.get("burstiness"),
        field=f"{prefix}.burstiness",
        default=1.0,
        min_value=0.0,
    )
    request_timeout = _as_float(
        params.get("request_timeout"),
        field=f"{prefix}.request_timeout",
        default=float(BENCH_AIOHTTP_TIMEOUT_SECONDS),
        exclusive_min=0.0,
    )
    disable_flush = _as_bool(
        params.get("disable_flush_cache"),
        field=f"{prefix}.disable_flush_cache",
        default=False,
    )

    assert cache_ratio is not None and range_ratio is not None
    if cache_ratio > 0.0:
        if dataset != "random":
            raise JobValidationError(
                "cache_ratio 仅支持 dataset=random",
                code="invalid_param",
                field=f"{prefix}.cache_ratio",
            )
        assert input_len is not None
        prefix_len = compute_shared_prefix_len(input_len, cache_ratio)
        min_cacheable = max(int(input_len * range_ratio), 1) - 1
        if prefix_len < 1:
            raise JobValidationError(
                "cache_ratio 对于当前 input_len 过小",
                code="invalid_param",
                field=f"{prefix}.cache_ratio",
            )
        if prefix_len > min_cacheable:
            raise JobValidationError(
                "cache_ratio 共享前缀长度超出最小随机输入长度",
                code="invalid_param",
                field=f"{prefix}.cache_ratio",
            )

    goodput_raw = params.get("goodput")
    goodput_items: list[str] | None = None
    if isinstance(goodput_raw, str):
        tokens = [t for t in goodput_raw.split() if t]
        goodput_items = tokens or None
    elif isinstance(goodput_raw, list):
        tokens = [str(t).strip() for t in goodput_raw if str(t).strip()]
        goodput_items = tokens or None
    elif goodput_raw is not None:
        raise JobValidationError(
            "goodput 必须是字符串或字符串数组",
            code="invalid_param",
            field=f"{prefix}.goodput",
        )
    if goodput_items:
        try:
            parse_goodput(goodput_items)
        except ValueError as exc:
            raise JobValidationError(
                str(exc), code="invalid_param", field=f"{prefix}.goodput"
            ) from exc

    override_payload = _normalize_override_payload(
        params.get("override_payload"), f"{prefix}.override_payload"
    )
    headers = validate_headers_opt(params.get("headers"), f"{prefix}.headers")

    normalized: dict[str, Any] = {
        "dataset": dataset,
        "input_len": input_len,
        "output_len": output_len,
        "num_requests": num_requests,
        "num_warmup_requests": num_warmup,
        "disable_warmup": disable_warmup or num_warmup == 0,
        "disable_flush_cache": disable_flush,
        "max_concurrency": mc_list,
        "qps": qps_list,
        "request_rate": req_rate,
        "burstiness": burstiness,
        "cache_ratio": cache_ratio,
        "random_range_ratio": range_ratio,
        "repeat": repeat,
        "seed": seed,
        "goodput": goodput_items,
        "request_timeout": request_timeout,
    }
    for opt_key in (
        "model",
        "label",
        "workload_name",
        "prompt",
        "payload_path",
        "tokenizer",
        "api_key",
    ):
        if params.get(opt_key) not in (None, ""):
            normalized[opt_key] = params[opt_key]
    if override_payload is not None:
        normalized["override_payload"] = override_payload
    if headers is not None:
        normalized["headers"] = headers
    return normalized


def validate_slo_params(
    params: Mapping[str, Any], *, prefix: str = "params"
) -> dict[str, Any]:
    if not isinstance(params, Mapping):
        raise JobValidationError(
            "params 必须是对象", code="invalid_param", field=prefix
        )
    parameter = str(params.get("parameter") or "qps")
    if parameter not in {"qps", "max_concurrency"}:
        raise JobValidationError(
            f"SLO parameter 必须为 'qps' 或 'max_concurrency'，收到 {parameter!r}",
            code="invalid_param",
            field=f"{prefix}.parameter",
        )
    min_v = _as_int(params.get("min"), field=f"{prefix}.min", default=1, min_value=1)
    max_v = _as_int(params.get("max"), field=f"{prefix}.max", default=32, min_value=1)
    assert min_v is not None and max_v is not None
    if min_v > max_v:
        raise JobValidationError(
            f"SLO min ({min_v}) 不能大于 max ({max_v})",
            code="invalid_param",
            field=f"{prefix}.min",
        )
    input_len = _as_int(
        params.get("input_len"), field=f"{prefix}.input_len", default=1024, min_value=1
    )
    output_len = _as_int(
        params.get("output_len"), field=f"{prefix}.output_len", default=256, min_value=1
    )
    num_requests = _as_int(
        params.get("num_requests"),
        field=f"{prefix}.num_requests",
        default=50,
        min_value=1,
    )
    warmup_requests = _as_int(
        params.get("warmup_requests"),
        field=f"{prefix}.warmup_requests",
        default=3,
        min_value=0,
    )
    seed = _as_int(params.get("seed"), field=f"{prefix}.seed", default=42)

    conditions = params.get("conditions")
    if conditions is None:
        conditions = [
            {"metric": "success_rate", "operator": ">=", "value": 0.99},
            {"metric": "p99_ttft_ms", "operator": "<=", "value": 800.0},
        ]
    elif not isinstance(conditions, list) or not conditions:
        raise JobValidationError(
            "conditions 必须是非空数组",
            code="invalid_param",
            field=f"{prefix}.conditions",
        )

    headers = validate_headers_opt(params.get("headers"), f"{prefix}.headers")
    out: dict[str, Any] = {
        "parameter": parameter,
        "min": min_v,
        "max": max_v,
        "input_len": input_len,
        "output_len": output_len,
        "num_requests": num_requests,
        "warmup_requests": warmup_requests,
        "seed": seed,
        "conditions": conditions,
    }
    for opt_key in ("model", "label", "api_key"):
        if params.get(opt_key) not in (None, ""):
            out[opt_key] = params[opt_key]
    if headers is not None:
        out["headers"] = headers
    return out


def validate_eval_dataset_params(
    params: Mapping[str, Any], *, prefix: str = "params"
) -> dict[str, Any]:
    if not isinstance(params, Mapping):
        raise JobValidationError(
            "params 必须是对象", code="invalid_param", field=prefix
        )
    raw_evals = params.get("evals")
    if raw_evals is None:
        evals = ["gsm8k"]
    elif isinstance(raw_evals, str):
        evals = [raw_evals.strip()] if raw_evals.strip() else []
    elif isinstance(raw_evals, list):
        evals = [str(x).strip() for x in raw_evals if str(x).strip()]
    else:
        raise JobValidationError(
            "evals 必须是字符串数组", code="invalid_param", field=f"{prefix}.evals"
        )
    if not evals:
        raise JobValidationError(
            "请至少选择一个评测数据集", code="missing_field", field=f"{prefix}.evals"
        )

    max_conc = _as_int(
        params.get("max_concurrency"),
        field=f"{prefix}.max_concurrency",
        default=32,
        min_value=1,
    )
    repeat = _as_int(
        params.get("repeat"),
        field=f"{prefix}.repeat",
        default=1,
        min_value=1,
    )
    num_shots = _as_int(
        params.get("num_shots"),
        field=f"{prefix}.num_shots",
        default=5,
        min_value=0,
    )
    num_questions = _as_int(
        params.get("num_questions"),
        field=f"{prefix}.num_questions",
        allow_none=True,
        min_value=1,
    )
    seed = _as_int(
        params.get("seed"),
        field=f"{prefix}.seed",
        allow_none=True,
    )
    override_payload = _normalize_override_payload(
        params.get("override_payload"), f"{prefix}.override_payload"
    )
    headers = validate_headers_opt(params.get("headers"), f"{prefix}.headers")
    out: dict[str, Any] = {
        "evals": evals,
        "max_concurrency": max_conc,
        "repeat": repeat,
        "num_shots": num_shots,
        "num_questions": num_questions,
    }
    if seed is not None:
        out["seed"] = seed
    for opt_key in (
        "model",
        "config",
        "dataset_path",
        "dataset_version",
        "api_key",
        "name",
    ):
        if params.get(opt_key) not in (None, ""):
            out[opt_key] = params[opt_key]
    if override_payload is not None:
        out["override_payload"] = override_payload
    if headers is not None:
        out["headers"] = headers
    return out


def validate_eval_logits_params(
    params: Mapping[str, Any], *, prefix: str = "params"
) -> dict[str, Any]:
    if not isinstance(params, Mapping):
        raise JobValidationError(
            "params 必须是对象", code="invalid_param", field=prefix
        )
    rtol = _as_float(
        params.get("rtol"), field=f"{prefix}.rtol", default=0.0, min_value=0.0
    )
    atol = _as_float(
        params.get("atol"), field=f"{prefix}.atol", default=1e-2, min_value=0.0
    )
    max_tokens = _as_int(
        params.get("max_tokens"), field=f"{prefix}.max_tokens", default=8, min_value=1
    )
    top_k = _as_int(
        (
            params.get("top_logprobs")
            if params.get("top_logprobs") is not None
            else params.get("top_k")
        ),
        field=f"{prefix}.top_logprobs",
        default=3,
        min_value=1,
        max_value=20,
    )
    seed = _as_int(
        params.get("seed"),
        field=f"{prefix}.seed",
        allow_none=True,
    )
    override_payload = _normalize_override_payload(
        params.get("override_payload"), f"{prefix}.override_payload"
    )
    enable_thinking = _as_bool(
        params.get("enable_thinking"),
        field=f"{prefix}.enable_thinking",
        default=False,
    )
    disable_thinking = _as_bool(
        params.get("disable_thinking"),
        field=f"{prefix}.disable_thinking",
        default=False,
    )
    if enable_thinking and disable_thinking:
        raise JobValidationError(
            f"{prefix}: enable_thinking 与 disable_thinking 不能同时为 true",
            code="invalid_param",
            field=f"{prefix}.enable_thinking",
        )
    raw_ref = params.get("ref_base_url")
    ref_url = (
        str(raw_ref).strip() if isinstance(raw_ref, str) and raw_ref.strip() else None
    )
    reference_mode = "live" if ref_url else "capture"
    out: dict[str, Any] = {
        "rtol": rtol,
        "atol": atol,
        "max_tokens": max_tokens,
        "top_logprobs": top_k,
        "reference_mode": reference_mode,
    }
    if enable_thinking:
        out["enable_thinking"] = True
    if disable_thinking:
        out["disable_thinking"] = True
    if seed is not None:
        out["seed"] = seed
    if ref_url is not None:
        out["ref_base_url"] = ref_url
    for opt_key in (
        "ref_session_id",
        "ref_revision",
        "ref_eval_id",
        "ref_file_digest",
        "model",
        "prompt",
        "api_key",
        "name",
    ):
        if params.get(opt_key) not in (None, ""):
            out[opt_key] = params[opt_key]
    if override_payload is not None:
        out["override_payload"] = override_payload
    headers = validate_headers_opt(params.get("headers"), f"{prefix}.headers")
    if headers is not None:
        out["headers"] = headers
    return out


def validate_eval_hidden_states_params(
    params: Mapping[str, Any], *, prefix: str = "params"
) -> dict[str, Any]:
    if not isinstance(params, Mapping):
        raise JobValidationError(
            "params 必须是对象", code="invalid_param", field=prefix
        )
    raw_ref = params.get("ref_base_url")
    if not isinstance(raw_ref, str) or not raw_ref.strip():
        raise JobValidationError(
            "eval_hidden_states 必须显式指定参考服务地址 ref_base_url（不支持无参考或隐式自身对照）",
            code="missing_field",
            field=f"{prefix}.ref_base_url",
        )
    ref_url = raw_ref.strip()
    rtol = _as_float(
        params.get("rtol"), field=f"{prefix}.rtol", default=1e-2, min_value=0.0
    )
    atol = _as_float(
        params.get("atol"), field=f"{prefix}.atol", default=1e-2, min_value=0.0
    )
    max_tokens = _as_int(
        params.get("max_tokens"), field=f"{prefix}.max_tokens", default=1, min_value=1
    )
    override_payload = _normalize_override_payload(
        params.get("override_payload"), f"{prefix}.override_payload"
    )
    out: dict[str, Any] = {
        "rtol": rtol,
        "atol": atol,
        "max_tokens": max_tokens,
        "ref_base_url": ref_url,
        "reference_mode": "live",
    }
    for opt_key in (
        "ref_session_id",
        "ref_revision",
        "ref_eval_id",
        "ref_file_digest",
        "model",
        "prompt",
        "api_key",
        "name",
    ):
        if params.get(opt_key) not in (None, ""):
            out[opt_key] = params[opt_key]
    if override_payload is not None:
        out["override_payload"] = override_payload
    headers = validate_headers_opt(params.get("headers"), f"{prefix}.headers")
    if headers is not None:
        out["headers"] = headers
    return out


def assert_no_custom_checker(
    raw_doc: Mapping[str, Any], *, prefix: str = "params"
) -> None:
    """Reject Python custom_checker usage anywhere in Studio configs (HTTP 400 custom_checker_forbidden)."""

    def _scan(node: Any, path: str) -> None:
        if isinstance(node, Mapping):
            if node.get("allow_custom_checker") not in (None, False, ""):
                raise JobValidationError(
                    f"{path}.allow_custom_checker: 共享 Studio 禁用自定义 Python custom_checker，请使用内置断言",
                    code="custom_checker_forbidden",
                    field=f"{path}.allow_custom_checker",
                )
            if node.get("custom_checker") not in (None, "", False):
                raise JobValidationError(
                    f"{path}.custom_checker: 共享 Studio 禁用自定义 Python custom_checker，请使用内置断言",
                    code="custom_checker_forbidden",
                    field=f"{path}.custom_checker",
                )
            for key, val in node.items():
                if key in {"allow_custom_checker", "custom_checker"}:
                    continue
                _scan(val, f"{path}.{key}")
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _scan(item, f"{path}[{idx}]")

    _scan(raw_doc, prefix)


def _str_list_opt(raw: Any, field: str) -> list[str] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        items = [s.strip() for s in raw.split(",") if s.strip()]
        return items or None
    if not isinstance(raw, list):
        raise JobValidationError(
            f"{field} 必须是字符串列表", code="invalid_param", field=field
        )
    out: list[str] = []
    for i, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise JobValidationError(
                f"{field}[{i}] 必须是非空字符串",
                code="invalid_param",
                field=f"{field}[{i}]",
            )
        out.append(item.strip())
    return out or None


def validate_badcase_params(
    params: Mapping[str, Any], *, prefix: str = "params"
) -> dict[str, Any]:
    """Validate Studio badcase regression job params and block custom_checker."""
    from ai_infra_bench.badcase.schema import (
        BadcaseConfigError,
        load_badcase_file,
        validate_badcase_spec,
    )

    assert_no_custom_checker(params, prefix=prefix)

    suite_id = params.get("suite_id")
    raw_yaml = params.get("badcase_yaml")
    raw_cases = params.get("cases")
    raw_path = params.get("path")

    provided = sum(
        1 for x in (suite_id, raw_yaml, raw_cases, raw_path) if x not in (None, "")
    )
    if provided == 0:
        raise JobValidationError(
            f"{prefix}: badcase 任务需要 suite_id、cases、badcase_yaml 或 path 之一",
            code="missing_field",
            field=f"{prefix}.suite_id",
        )

    case_ids = _str_list_opt(
        params.get("case_ids") or params.get("case_id"), f"{prefix}.case_ids"
    )
    tags = _str_list_opt(params.get("tags") or params.get("tag"), f"{prefix}.tags")
    req_prios = _str_list_opt(
        params.get("required_priorities"), f"{prefix}.required_priorities"
    )
    req_cids = _str_list_opt(
        params.get("required_case_ids"), f"{prefix}.required_case_ids"
    )

    repeat = _as_int(
        params.get("repeat", 1),
        field=f"{prefix}.repeat",
        min_value=1,
        default=1,
    )
    attempts = (
        _as_int(params["attempts"], field=f"{prefix}.attempts", min_value=1)
        if params.get("attempts") is not None
        else None
    )
    max_conc = _as_int(
        params.get("max_concurrency", 1),
        field=f"{prefix}.max_concurrency",
        min_value=1,
        default=1,
    )
    req_timeout = _as_float(
        params.get("request_timeout", 60.0),
        field=f"{prefix}.request_timeout",
        min_value=0.001,
        default=60.0,
    )
    override_payload = _normalize_override_payload(
        params.get("override_payload"), f"{prefix}.override_payload"
    )

    out: dict[str, Any] = {
        "name": str(
            params.get("name") or params.get("suite_name") or "badcases"
        ).strip()
        or "badcases",
        "repeat": repeat,
        "max_concurrency": max_conc,
        "request_timeout": req_timeout,
        "allow_custom_checker": False,
    }
    if suite_id not in (None, ""):
        if not isinstance(suite_id, str) or not suite_id.strip():
            raise JobValidationError(
                f"{prefix}.suite_id 必须是非空字符串",
                code="invalid_param",
                field=f"{prefix}.suite_id",
            )
        out["suite_id"] = suite_id.strip()

    parsed_doc: dict[str, Any] | None = None
    if raw_yaml not in (None, ""):
        if not isinstance(raw_yaml, str):
            raise JobValidationError(
                f"{prefix}.badcase_yaml 必须是 YAML 字符串",
                code="invalid_param",
                field=f"{prefix}.badcase_yaml",
            )
        try:
            loaded = yaml.safe_load(raw_yaml)
        except yaml.YAMLError as exc:
            raise JobValidationError(
                f"{prefix}.badcase_yaml YAML 解析失败: {exc}",
                code="invalid_yaml",
                field=f"{prefix}.badcase_yaml",
            ) from exc
        if not isinstance(loaded, Mapping):
            raise JobValidationError(
                f"{prefix}.badcase_yaml 根节点必须是映射",
                code="invalid_param",
                field=f"{prefix}.badcase_yaml",
            )
        assert_no_custom_checker(loaded, prefix=f"{prefix}.badcase_yaml")
        parsed_doc = dict(loaded)
    elif raw_cases is not None:
        if not isinstance(raw_cases, list) or not raw_cases:
            raise JobValidationError(
                f"{prefix}.cases 必须是非空数组",
                code="invalid_param",
                field=f"{prefix}.cases",
            )
        parsed_doc = {"version": 1, "cases": raw_cases}
        if req_prios is not None:
            parsed_doc["required_priorities"] = req_prios
        if req_cids is not None:
            parsed_doc["required_case_ids"] = req_cids

    if parsed_doc is not None:
        try:
            validated_spec = validate_badcase_spec(
                parsed_doc,
                case_ids=case_ids,
                tags=tags,
                required_priorities=req_prios,
                required_case_ids=req_cids,
            )
        except BadcaseConfigError as exc:
            raise JobValidationError(
                f"{prefix}: {exc}", code="invalid_param", field=prefix
            ) from exc
        out["cases"] = [dict(c) for c in (parsed_doc.get("cases") or [])]
        if req_prios is None:
            req_prios = list(validated_spec.required_priorities)
        if req_cids is None:
            req_cids = list(validated_spec.required_case_ids)
    elif raw_path not in (None, ""):
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise JobValidationError(
                f"{prefix}.path 必须是非空字符串",
                code="invalid_param",
                field=f"{prefix}.path",
            )
        try:
            spec = load_badcase_file(
                raw_path.strip(),
                case_ids=case_ids,
                tags=tags,
                required_priorities=req_prios,
                required_case_ids=req_cids,
            )
        except BadcaseConfigError as exc:
            raise JobValidationError(
                f"{prefix}.path: {exc}", code="invalid_param", field=f"{prefix}.path"
            ) from exc
        if any(c.custom_checker for c in spec.cases):
            raise JobValidationError(
                f"{prefix}.path: 共享 Studio 禁用自定义 Python custom_checker",
                code="custom_checker_forbidden",
                field=f"{prefix}.path",
            )
        out["path"] = str(Path(raw_path.strip()).resolve())
        if req_prios is None:
            req_prios = list(spec.required_priorities)
        if req_cids is None:
            req_cids = list(spec.required_case_ids)

    if case_ids is not None:
        out["case_ids"] = case_ids
    if tags is not None:
        out["tags"] = tags
    if req_prios is not None:
        out["required_priorities"] = req_prios
    if req_cids is not None:
        out["required_case_ids"] = req_cids
    if attempts is not None:
        out["attempts"] = attempts
    if override_payload is not None:
        out["override_payload"] = override_payload
    for opt_key in ("model", "api_key"):
        if params.get(opt_key) not in (None, ""):
            out[opt_key] = params[opt_key]
    headers = validate_headers_opt(params.get("headers"), f"{prefix}.headers")
    if headers is not None:
        out["headers"] = headers
    return out


def validate_stress_params(
    params: Mapping[str, Any], *, prefix: str = "params"
) -> dict[str, Any]:
    """Validate coordinated background stress + correctness probe parameters for Studio."""
    from ai_infra_bench.specialty.generators import ISOLATED_ONLY_GROUPS, resolve_groups
    from ai_infra_bench.stress.runner import StressConfigError, parse_duration_seconds

    assert_no_custom_checker(params, prefix=prefix)

    suite_id = params.get("suite_id")
    raw_yaml = params.get("badcase_yaml")
    raw_cases = params.get("cases")
    raw_path = params.get("path") or params.get("cases_path")
    spec_groups = params.get("specialty_groups")

    if not any(
        x not in (None, "", [])
        for x in (suite_id, raw_yaml, raw_cases, raw_path, spec_groups)
    ):
        raise JobValidationError(
            f"{prefix}: stress 任务至少需要 suite_id、cases、badcase_yaml、cases_path 或 specialty_groups 之一",
            code="missing_field",
            field=f"{prefix}.suite_id",
        )

    resolved_groups: list[str] = []
    if spec_groups not in (None, "", []):
        try:
            resolved_groups = list(resolve_groups(spec_groups))
        except Exception as exc:
            raise JobValidationError(
                f"{prefix}.specialty_groups: {exc}",
                code="invalid_param",
                field=f"{prefix}.specialty_groups",
            ) from exc
        allow_isolated = _as_bool(
            params.get("allow_isolated_specialty"),
            field=f"{prefix}.allow_isolated_specialty",
            default=False,
        )
        if not allow_isolated:
            bad_iso = [g for g in resolved_groups if g in set(ISOLATED_ONLY_GROUPS)]
            if bad_iso:
                raise JobValidationError(
                    f"{prefix}.specialty_groups: {', '.join(bad_iso)} 属于隔离独占场景，不能与带压探测并发混跑",
                    code="invalid_param",
                    field=f"{prefix}.specialty_groups",
                )

    raw_mc = params.get("max_concurrency")
    mc_list: list[int] | None = None
    if raw_mc not in (None, "", []):
        if isinstance(raw_mc, (int, str)):
            items = [int(x) for x in str(raw_mc).replace(",", " ").split() if x.strip()]
        elif isinstance(raw_mc, list):
            items = [int(x) for x in raw_mc]
        else:
            raise JobValidationError(
                f"{prefix}.max_concurrency 必须是整数或列表",
                code="invalid_param",
                field=f"{prefix}.max_concurrency",
            )
        if not items or any(c < 1 for c in items):
            raise JobValidationError(
                f"{prefix}.max_concurrency 每一项必须 >= 1",
                code="invalid_param",
                field=f"{prefix}.max_concurrency",
            )
        mc_list = items

    raw_qps = params.get("qps")
    qps_list: list[float] | None = None
    if raw_qps not in (None, "", []):
        try:
            if isinstance(raw_qps, (int, float, str)):
                q_items = [
                    float(x)
                    for x in str(raw_qps).replace(",", " ").split()
                    if x.strip()
                ]
            elif isinstance(raw_qps, list):
                q_items = [float(x) for x in raw_qps]
            else:
                raise ValueError("invalid qps")
        except (TypeError, ValueError) as exc:
            raise JobValidationError(
                f"{prefix}.qps 必须是正数或列表",
                code="invalid_param",
                field=f"{prefix}.qps",
            ) from exc
        if not q_items or any(q <= 0.0 for q in q_items):
            raise JobValidationError(
                f"{prefix}.qps 每一项必须 > 0",
                code="invalid_param",
                field=f"{prefix}.qps",
            )
        qps_list = q_items

    if mc_list is None and qps_list is None:
        mc_list = [1, 8]

    try:
        duration_s = parse_duration_seconds(
            params.get("duration_s", params.get("duration", 10.0)),
            field_name=f"{prefix}.duration_s",
        )
        probe_interval_s = parse_duration_seconds(
            params.get("probe_interval_s", params.get("probe_interval", 2.0)),
            field_name=f"{prefix}.probe_interval_s",
        )
    except StressConfigError as exc:
        raise JobValidationError(str(exc), code="invalid_param", field=prefix) from exc

    probe_conc = _as_int(
        params.get("probe_concurrency", 1),
        field=f"{prefix}.probe_concurrency",
        min_value=1,
        default=1,
    )
    total_cap = (
        _as_int(
            params["total_inflight_cap"],
            field=f"{prefix}.total_inflight_cap",
            min_value=1,
        )
        if params.get("total_inflight_cap") is not None
        else None
    )
    warmup_requests = _as_int(
        params.get("warmup_requests", 0),
        field=f"{prefix}.warmup_requests",
        min_value=0,
        default=0,
    )
    input_len = _as_int(
        params.get("input_len", 64),
        field=f"{prefix}.input_len",
        min_value=1,
        default=64,
    )
    output_len = _as_int(
        params.get("output_len", 16),
        field=f"{prefix}.output_len",
        min_value=1,
        default=16,
    )
    override_payload = _normalize_override_payload(
        params.get("override_payload"), f"{prefix}.override_payload"
    )

    out: dict[str, Any] = {
        "name": str(params.get("name") or "stress-check").strip() or "stress-check",
        "duration_s": float(duration_s),
        "probe_interval_s": float(probe_interval_s),
        "probe_concurrency": int(probe_conc),
        "warmup_requests": int(warmup_requests),
        "input_len": int(input_len),
        "output_len": int(output_len),
        "allow_custom_checker": False,
    }
    if mc_list is not None:
        out["max_concurrency"] = mc_list
    if qps_list is not None:
        out["qps"] = qps_list
    if total_cap is not None:
        out["total_inflight_cap"] = total_cap
    if resolved_groups:
        out["specialty_groups"] = resolved_groups

    # Reuse validate_badcase_params validation when cases/yaml/path/suite_id supplied
    if any(x not in (None, "") for x in (suite_id, raw_yaml, raw_cases, raw_path)):
        bc_sub = {
            k: params[k]
            for k in (
                "name",
                "suite_id",
                "badcase_yaml",
                "cases",
                "required_priorities",
                "required_case_ids",
                "case_ids",
                "tags",
            )
            if k in params and params[k] is not None
        }
        if raw_path not in (None, ""):
            bc_sub["path"] = raw_path
        validated_bc = validate_badcase_params(bc_sub, prefix=prefix)
        for copy_key in (
            "suite_id",
            "cases",
            "path",
            "required_priorities",
            "required_case_ids",
            "case_ids",
            "tags",
        ):
            if copy_key in validated_bc:
                out[copy_key] = validated_bc[copy_key]

    if params.get("workload_requests") is not None:
        if (
            not isinstance(params["workload_requests"], list)
            or not params["workload_requests"]
        ):
            raise JobValidationError(
                f"{prefix}.workload_requests 必须是非空列表",
                code="invalid_param",
                field=f"{prefix}.workload_requests",
            )
        out["workload_requests"] = list(params["workload_requests"])
    if params.get("workload_path") not in (None, ""):
        out["workload_path"] = str(params["workload_path"])
    if override_payload is not None:
        out["override_payload"] = override_payload
    for opt_key in ("model", "api_key"):
        if params.get(opt_key) not in (None, ""):
            out[opt_key] = params[opt_key]
    headers = validate_headers_opt(params.get("headers"), f"{prefix}.headers")
    if headers is not None:
        out["headers"] = headers
    return out


_STUDIO_UNSUPPORTED_PERF_KEYS = frozenset({"tokenizer"})
_STUDIO_ALLOWED_PERF_KEYS = frozenset(
    {
        "name",
        "workload_name",
        "model",
        "dataset",
        "payload_path",
        "prompt",
        "input_len",
        "output_len",
        "random_range_ratio",
        "cache_ratio",
        "num_requests",
        "num_warmup_requests",
        "disable_warmup",
        "disable_flush_cache",
        "concurrency",
        "max_concurrency",
        "qps",
        "request_rate",
        "burstiness",
        "repeat",
        "seed",
        "goodput",
        "override_payload",
        "request_timeout",
        "api_key",
        "headers",
    }
)
_STUDIO_ALLOWED_DATASET_KEYS = frozenset(
    {
        "name",
        "model",
        "dataset",
        "evals",
        "dataset_path",
        "dataset_version",
        "config",
        "num_shots",
        "num_questions",
        "repeat",
        "max_concurrency",
        "seed",
        "override_payload",
        "api_key",
        "headers",
    }
)
_STUDIO_UNSUPPORTED_LOGITS_KEYS = frozenset(
    {
        "raw_prompt",
        "payload_path",
        "probe_suite",
        "input_len",
        "num_prompts",
        "prob_atol",
        "kl_tol",
        "strict_rank",
        "ref_file",
        "save_ref",
        "teacher_forcing",
        "completion",
    }
)
_STUDIO_ALLOWED_LOGITS_KEYS = frozenset(
    {
        "name",
        "model",
        "prompt",
        "max_tokens",
        "top_k",
        "top_logprobs",
        "rtol",
        "atol",
        "seed",
        "enable_thinking",
        "disable_thinking",
        "ref_base_url",
        "ref_session_id",
        "ref_revision",
        "ref_eval_id",
        "ref_file_digest",
        "override_payload",
        "api_key",
        "headers",
    }
)
_STUDIO_ALLOWED_HIDDEN_KEYS = frozenset(
    {
        "name",
        "model",
        "prompt",
        "max_tokens",
        "rtol",
        "atol",
        "ref_base_url",
        "ref_session_id",
        "ref_revision",
        "ref_eval_id",
        "ref_file_digest",
        "override_payload",
        "api_key",
        "headers",
    }
)


def _check_studio_step_fields(
    item: Mapping[str, Any],
    *,
    allowed: frozenset[str],
    unsupported: frozenset[str],
    step_prefix: str,
) -> None:
    keys = {str(k) for k in item.keys()}
    bad_unsup = sorted(keys & unsupported)
    if bad_unsup:
        f = bad_unsup[0]
        raise JobValidationError(
            f"{step_prefix}.{f}: Studio 暂不支持该 CLI 套件字段 ({', '.join(bad_unsup)})",
            code="unsupported_field",
            field=f"{step_prefix}.{f}",
        )
    bad_unk = sorted(keys - allowed)
    if bad_unk:
        f = bad_unk[0]
        raise JobValidationError(
            f"{step_prefix}.{f}: 未知字段 ({', '.join(bad_unk)})",
            code="unknown_field",
            field=f"{step_prefix}.{f}",
        )


def yaml_suite_to_steps(
    raw_yaml_or_dict: str | Mapping[str, Any],
    *,
    base_dir: str | Path | None = None,
    config_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Convert a T09-format YAML suite configuration into Studio ``suite.steps``.

    Reuses the shared defaults, inheritance order, and local path resolution from
    ``ai_infra_bench.suite`` so CLI and Studio produce identical effective execution plans.
    """
    resolved_base_dir: Path | None = None
    if base_dir is not None and str(base_dir).strip():
        resolved_base_dir = Path(base_dir).expanduser().resolve()
    elif config_path is not None and str(config_path).strip():
        resolved_base_dir = Path(config_path).expanduser().resolve().parent

    if isinstance(raw_yaml_or_dict, str):
        try:
            doc = yaml.safe_load(raw_yaml_or_dict)
        except yaml.YAMLError as exc:
            raise JobValidationError(
                f"YAML 配置解析失败: {exc}",
                code="invalid_yaml",
                field="params.yaml_config",
            ) from exc
    elif isinstance(raw_yaml_or_dict, Mapping):
        doc = dict(raw_yaml_or_dict)
    else:
        raise JobValidationError(
            "suite_config 必须是 YAML 字符串或对象",
            code="invalid_param",
            field="params.suite_config",
        )

    if not isinstance(doc, Mapping):
        raise JobValidationError(
            "YAML 套件根节点必须是映射对象",
            code="invalid_yaml",
            field="params.yaml_config",
        )

    allowed_root = {
        "model",
        "seed",
        "repeat",
        "service_version",
        "revision",
        "request_timeout",
        "disable_flush_cache",
        "disable_warmup",
        "num_warmup_requests",
        "ref_base_url",
        "override_payload",
        "headers",
        "performance",
        "correctness",
        "slo",
    }
    unknown_root = sorted(set(doc.keys()) - allowed_root)
    if unknown_root:
        raise JobValidationError(
            f"YAML 套件包含未知顶层字段: {', '.join(unknown_root)}",
            code="unknown_field",
            field=unknown_root[0],
        )

    try:
        root_defaults = extract_suite_root_defaults(doc)
    except SuiteConfigError as exc:
        raise JobValidationError(
            str(exc), code="invalid_param", field="params.yaml_config"
        ) from exc

    default_model = root_defaults["model"]
    default_seed = root_defaults["seed"]
    default_repeat = root_defaults["repeat"]
    default_request_timeout = root_defaults["request_timeout"]
    default_disable_flush = root_defaults["disable_flush_cache"]
    default_disable_warmup = root_defaults["disable_warmup"]
    default_warmup = root_defaults["num_warmup_requests"]
    default_override = root_defaults["override_payload"]
    default_ref_url = doc.get("ref_base_url")
    default_headers = validate_headers_opt(doc.get("headers"), "headers")

    steps: list[dict[str, Any]] = []

    perf_items = doc.get("performance")
    if perf_items is not None:
        if not isinstance(perf_items, list):
            raise JobValidationError(
                "performance 必须是数组", code="invalid_param", field="performance"
            )
        for idx, item in enumerate(perf_items):
            fp = f"performance[{idx}]"
            if not isinstance(item, Mapping):
                raise JobValidationError(
                    f"{fp} 必须是对象",
                    code="invalid_param",
                    field=fp,
                )
            _check_studio_step_fields(
                item,
                allowed=_STUDIO_ALLOWED_PERF_KEYS,
                unsupported=_STUDIO_UNSUPPORTED_PERF_KEYS,
                step_prefix=fp,
            )
            if (
                item.get("concurrency") is not None
                and item.get("max_concurrency") is not None
            ):
                raise JobValidationError(
                    f"{fp}: 不能同时指定 concurrency 和 max_concurrency",
                    code="invalid_param",
                    field=f"{fp}.concurrency",
                )
            p: dict[str, Any] = dict(item)
            if "name" in p and "workload_name" not in p:
                p["workload_name"] = p.pop("name")
            if "concurrency" in p and "max_concurrency" not in p:
                p["max_concurrency"] = p.pop("concurrency")

            # Resolve local payload_path with base_dir context before any request
            if p.get("payload_path") is not None:
                try:
                    p["payload_path"] = resolve_suite_local_path(
                        str(p["payload_path"]),
                        resolved_base_dir,
                        f"{fp}.payload_path",
                        require_exists=True,
                    )
                except SuiteConfigError as exc:
                    raise JobValidationError(
                        str(exc), code="file_not_found", field=f"{fp}.payload_path"
                    ) from exc

            # Apply unified CLI suite defaults & inheritance (preserving 0 and False!)
            p["model"] = inherit_suite_value(p, "model", default_model)
            p["seed"] = inherit_suite_value(p, "seed", default_seed)
            p["repeat"] = inherit_suite_value(p, "repeat", default_repeat)
            p["request_timeout"] = inherit_suite_value(
                p, "request_timeout", default_request_timeout
            )
            p["disable_flush_cache"] = inherit_suite_value(
                p, "disable_flush_cache", default_disable_flush
            )
            eff_dis_warmup = inherit_suite_value(
                p, "disable_warmup", default_disable_warmup
            )
            p["disable_warmup"] = eff_dis_warmup
            p["num_warmup_requests"] = inherit_suite_value(
                p,
                "num_warmup_requests",
                0 if eff_dis_warmup else default_warmup,
            )
            if (
                p.get("qps") is None
                and p.get("request_rate") is None
                and ("max_concurrency" not in p or p["max_concurrency"] is None)
            ):
                p["max_concurrency"] = [SUITE_DEFAULT_PERF_CONCURRENCY]
            if ("num_requests" not in p or p["num_requests"] is None) and (
                p.get("dataset") in (None, "random") or p.get("prompt") is not None
            ):
                p["num_requests"] = SUITE_DEFAULT_PERF_NUM_REQUESTS
            if default_override is not None and (
                "override_payload" not in p or p["override_payload"] is None
            ):
                p["override_payload"] = default_override
            if default_headers is not None:
                step_hdrs = validate_headers_opt(p.get("headers"), f"{fp}.headers")
                p["headers"] = _merge_validated_headers(default_headers, step_hdrs)
            validated = validate_bench_params(p, prefix=fp)
            steps.append({"type": "bench", "params": validated})

    corr_items = doc.get("correctness")
    if corr_items is not None:
        if not isinstance(corr_items, list):
            raise JobValidationError(
                "correctness 必须是数组", code="invalid_param", field="correctness"
            )
        for idx, item in enumerate(corr_items):
            fp = f"correctness[{idx}]"
            if not isinstance(item, Mapping):
                raise JobValidationError(
                    f"{fp} 必须是对象",
                    code="invalid_param",
                    field=fp,
                )
            if "dataset" in item or "evals" in item:
                _check_studio_step_fields(
                    item,
                    allowed=_STUDIO_ALLOWED_DATASET_KEYS,
                    unsupported=frozenset(),
                    step_prefix=fp,
                )
                p = dict(item)
                if "dataset" in p and "evals" not in p:
                    ds = p.pop("dataset")
                    p["evals"] = [ds] if isinstance(ds, str) else ds
                if p.get("dataset_path") is not None:
                    try:
                        p["dataset_path"] = resolve_suite_local_path(
                            str(p["dataset_path"]),
                            resolved_base_dir,
                            f"{fp}.dataset_path",
                            require_exists=True,
                            is_dataset_path=True,
                        )
                    except SuiteConfigError as exc:
                        raise JobValidationError(
                            str(exc), code="file_not_found", field=f"{fp}.dataset_path"
                        ) from exc
                if p.get("config") is not None:
                    try:
                        p["config"] = resolve_suite_local_path(
                            str(p["config"]),
                            resolved_base_dir,
                            f"{fp}.config",
                            require_exists=True,
                        )
                    except SuiteConfigError as exc:
                        raise JobValidationError(
                            str(exc), code="file_not_found", field=f"{fp}.config"
                        ) from exc
                # Match CLI suite.py dataset defaults: repeat=1, max_concurrency=8, num_shots=5, inherit seed & model!
                p["model"] = inherit_suite_value(p, "model", default_model)
                p["repeat"] = inherit_suite_value(
                    p, "repeat", SUITE_DEFAULT_DATASET_REPEAT
                )
                p["max_concurrency"] = inherit_suite_value(
                    p, "max_concurrency", SUITE_DEFAULT_DATASET_CONCURRENCY
                )
                p["num_shots"] = inherit_suite_value(
                    p, "num_shots", SUITE_DEFAULT_DATASET_SHOTS
                )
                p["seed"] = inherit_suite_value(p, "seed", default_seed)
                if default_override is not None and (
                    "override_payload" not in p or p["override_payload"] is None
                ):
                    p["override_payload"] = default_override
                if default_headers is not None:
                    step_hdrs = validate_headers_opt(p.get("headers"), f"{fp}.headers")
                    p["headers"] = _merge_validated_headers(default_headers, step_hdrs)
                validated = validate_eval_dataset_params(p, prefix=fp)
                steps.append({"type": "eval_dataset", "params": validated})
            elif "logits" in item:
                extra_outer = sorted(
                    set(str(k) for k in item.keys()) - {"logits", "name"}
                )
                if extra_outer:
                    raise JobValidationError(
                        f"{fp}.{extra_outer[0]}: logits 步骤存在未知外层字段 ({', '.join(extra_outer)})",
                        code="unknown_field",
                        field=f"{fp}.{extra_outer[0]}",
                    )
                raw_cfg = item["logits"]
                if raw_cfg is True or raw_cfg is None:
                    p = {}
                elif isinstance(raw_cfg, Mapping):
                    p = dict(raw_cfg)
                else:
                    raise JobValidationError(
                        f"{fp}.logits 必须是对象或 true",
                        code="invalid_param",
                        field=f"{fp}.logits",
                    )
                sub_fp = f"{fp}.logits"
                _check_studio_step_fields(
                    p,
                    allowed=_STUDIO_ALLOWED_LOGITS_KEYS,
                    unsupported=_STUDIO_UNSUPPORTED_LOGITS_KEYS,
                    step_prefix=sub_fp,
                )
                if p.get("top_k") is not None and p.get("top_logprobs") is not None:
                    raise JobValidationError(
                        f"{sub_fp}: 不能同时指定 top_k 与 top_logprobs",
                        code="invalid_param",
                        field=f"{sub_fp}.top_k",
                    )
                if "name" not in p and item.get("name"):
                    p["name"] = item["name"]
                p["model"] = inherit_suite_value(p, "model", default_model)
                p["seed"] = inherit_suite_value(p, "seed", default_seed)
                p["max_tokens"] = inherit_suite_value(
                    p, "max_tokens", SUITE_DEFAULT_LOGITS_MAX_TOKENS
                )
                if p.get("top_k") is None and p.get("top_logprobs") is None:
                    p["top_logprobs"] = SUITE_DEFAULT_LOGITS_TOP_K
                p["rtol"] = inherit_suite_value(p, "rtol", SUITE_DEFAULT_LOGITS_RTOL)
                p["atol"] = inherit_suite_value(p, "atol", SUITE_DEFAULT_LOGITS_ATOL)
                if default_ref_url is not None and (
                    "ref_base_url" not in p or p["ref_base_url"] is None
                ):
                    p["ref_base_url"] = default_ref_url
                if default_override is not None and (
                    "override_payload" not in p or p["override_payload"] is None
                ):
                    p["override_payload"] = default_override
                if default_headers is not None:
                    step_hdrs = validate_headers_opt(
                        p.get("headers"), f"{sub_fp}.headers"
                    )
                    p["headers"] = _merge_validated_headers(default_headers, step_hdrs)
                validated = validate_eval_logits_params(p, prefix=sub_fp)
                steps.append({"type": "eval_logits", "params": validated})
            elif "hidden_states" in item:
                raw_cfg = item["hidden_states"]
                if not isinstance(raw_cfg, Mapping):
                    raise JobValidationError(
                        f"{fp}.hidden_states 必须是对象",
                        code="invalid_param",
                        field=f"{fp}.hidden_states",
                    )
                sub_fp = f"{fp}.hidden_states"
                _check_studio_step_fields(
                    raw_cfg,
                    allowed=_STUDIO_ALLOWED_HIDDEN_KEYS,
                    unsupported=frozenset(),
                    step_prefix=sub_fp,
                )
                p = dict(raw_cfg)
                p["model"] = inherit_suite_value(p, "model", default_model)
                if default_ref_url is not None and (
                    "ref_base_url" not in p or p["ref_base_url"] is None
                ):
                    p["ref_base_url"] = default_ref_url
                if default_override is not None and (
                    "override_payload" not in p or p["override_payload"] is None
                ):
                    p["override_payload"] = default_override
                if default_headers is not None:
                    step_hdrs = validate_headers_opt(
                        p.get("headers"), f"{sub_fp}.headers"
                    )
                    p["headers"] = _merge_validated_headers(default_headers, step_hdrs)
                validated = validate_eval_hidden_states_params(p, prefix=sub_fp)
                steps.append({"type": "eval_hidden_states", "params": validated})
            elif "badcases" in item:
                extra_outer = sorted(
                    set(str(k) for k in item.keys()) - {"badcases", "name"}
                )
                if extra_outer:
                    raise JobValidationError(
                        f"{fp}.{extra_outer[0]}: badcases 步骤存在未知外层字段 ({', '.join(extra_outer)})",
                        code="unknown_field",
                        field=f"{fp}.{extra_outer[0]}",
                    )
                raw_cfg = item["badcases"]
                if not isinstance(raw_cfg, Mapping):
                    raise JobValidationError(
                        f"{fp}.badcases 必须是对象",
                        code="invalid_param",
                        field=f"{fp}.badcases",
                    )
                sub_fp = f"{fp}.badcases"
                p = dict(raw_cfg)
                if "name" not in p and item.get("name"):
                    p["name"] = item["name"]
                if p.get("path") is not None:
                    try:
                        p["path"] = resolve_suite_local_path(
                            str(p["path"]),
                            resolved_base_dir,
                            f"{sub_fp}.path",
                            require_exists=True,
                        )
                    except SuiteConfigError as exc:
                        raise JobValidationError(
                            str(exc), code="file_not_found", field=f"{sub_fp}.path"
                        ) from exc
                p["model"] = inherit_suite_value(p, "model", default_model)
                if default_override is not None and (
                    "override_payload" not in p or p["override_payload"] is None
                ):
                    p["override_payload"] = default_override
                if default_headers is not None:
                    step_hdrs = validate_headers_opt(
                        p.get("headers"), f"{sub_fp}.headers"
                    )
                    p["headers"] = _merge_validated_headers(default_headers, step_hdrs)
                validated = validate_badcase_params(p, prefix=sub_fp)
                steps.append({"type": "badcase", "params": validated})
            else:
                raise JobValidationError(
                    f"{fp} 必须包含 dataset、logits、hidden_states 或 badcases",
                    code="invalid_param",
                    field=fp,
                )

    slo_items = doc.get("slo")
    if slo_items is not None:
        if isinstance(slo_items, Mapping):
            slo_items = [slo_items]
        if not isinstance(slo_items, list):
            raise JobValidationError(
                "slo 必须是对象或数组", code="invalid_param", field="slo"
            )
        for idx, item in enumerate(slo_items):
            p = dict(item) if isinstance(item, Mapping) else {}
            p["model"] = inherit_suite_value(p, "model", default_model)
            p["seed"] = inherit_suite_value(p, "seed", default_seed)
            if default_headers is not None:
                step_hdrs = validate_headers_opt(
                    p.get("headers"), f"slo[{idx}].headers"
                )
                p["headers"] = _merge_validated_headers(default_headers, step_hdrs)
            validated = validate_slo_params(p, prefix=f"slo[{idx}]")
            steps.append({"type": "slo", "params": validated})

    if not steps:
        raise JobValidationError(
            "YAML 套件至少需要包含一项 performance、correctness 或 slo 步骤",
            code="missing_field",
            field="performance",
        )
    return steps


def validate_and_normalize_job(
    job_type: str, params: Mapping[str, Any]
) -> tuple[str, dict[str, Any]]:
    """Validate and normalize any job payload, preserving valid zero values."""
    if not isinstance(job_type, str) or job_type not in SUPPORTED_JOB_TYPES:
        raise JobValidationError(
            f"不支持的任务类型 {job_type!r}，可选: {', '.join(SUPPORTED_JOB_TYPES)}",
            code="invalid_job_type",
            field="job_type",
        )
    if not isinstance(params, Mapping):
        raise JobValidationError(
            "'params' 必须是 JSON 对象", code="invalid_param", field="params"
        )

    if job_type == "bench":
        return "bench", validate_bench_params(params)
    if job_type == "slo":
        return "slo", validate_slo_params(params)
    if job_type == "eval_dataset":
        return "eval_dataset", validate_eval_dataset_params(params)
    if job_type == "eval_logits":
        return "eval_logits", validate_eval_logits_params(params)
    if job_type == "eval_hidden_states":
        return "eval_hidden_states", validate_eval_hidden_states_params(params)
    if job_type == "badcase":
        return "badcase", validate_badcase_params(params)
    if job_type == "stress":
        return "stress", validate_stress_params(params)

    top_headers = validate_headers_opt(params.get("headers"), "params.headers")

    # Suite job: either explicit steps or yaml_config / suite_config
    if params.get("yaml_config") is not None:
        steps = yaml_suite_to_steps(
            params["yaml_config"],
            base_dir=params.get("base_dir"),
            config_path=params.get("config_path"),
        )
        out: dict[str, Any] = {"steps": steps}
        if params.get("api_key"):
            out["api_key"] = params["api_key"]
        if top_headers is not None:
            out["headers"] = top_headers
        return "suite", out
    if params.get("suite_config") is not None:
        steps = yaml_suite_to_steps(
            params["suite_config"],
            base_dir=params.get("base_dir"),
            config_path=params.get("config_path"),
        )
        out = {"steps": steps}
        if params.get("api_key"):
            out["api_key"] = params["api_key"]
        if top_headers is not None:
            out["headers"] = top_headers
        return "suite", out

    raw_steps = params.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise JobValidationError(
            "suite 任务需要非空的 steps 列表或 yaml_config",
            code="missing_field",
            field="params.steps",
        )
    normalized_steps: list[dict[str, Any]] = []
    for idx, step in enumerate(raw_steps):
        if not isinstance(step, Mapping):
            raise JobValidationError(
                f"steps[{idx}] 必须是对象",
                code="invalid_param",
                field=f"params.steps[{idx}]",
            )
        stype = step.get("type")
        if stype not in {
            "bench",
            "slo",
            "eval_dataset",
            "eval_logits",
            "eval_hidden_states",
            "badcase",
            "stress",
        }:
            raise JobValidationError(
                f"不支持的套件步骤类型 {stype!r}",
                code="invalid_param",
                field=f"params.steps[{idx}].type",
            )
        sparams = step.get("params") or {}
        _, norm_sp = validate_and_normalize_job(stype, sparams)
        normalized_steps.append({"type": stype, "params": norm_sp})

    suite_out: dict[str, Any] = {"steps": normalized_steps}
    if params.get("api_key"):
        suite_out["api_key"] = params["api_key"]
    if top_headers is not None:
        suite_out["headers"] = top_headers
    return "suite", suite_out


def build_job_preview(job_type: str, safe_params: Mapping[str, Any]) -> dict[str, Any]:
    """Generate a human & Agent readable pre-submit execution preview."""
    steps = (
        safe_params.get("steps")
        if job_type == "suite"
        else [{"type": job_type, "params": safe_params}]
    )
    preview_steps: list[dict[str, Any]] = []
    total_load_points = 0
    for idx, step in enumerate(steps or [], start=1):
        stype = step["type"]
        sp = step.get("params") or {}
        item: dict[str, Any] = {"index": idx, "type": stype}
        if stype == "bench":
            qps_vals = sp.get("qps") or (
                [sp["request_rate"]] if sp.get("request_rate") else [None]
            )
            mc_vals = sp.get("max_concurrency") or [None]
            load_points = []
            for q in qps_vals:
                for c in mc_vals:
                    load_points.append(
                        {
                            "mode": "qps" if q is not None else "concurrency",
                            "qps": q,
                            "max_concurrency": c,
                        }
                    )
            total_load_points += len(load_points)
            item.update(
                {
                    "model": sp.get("model"),
                    "seed": sp.get("seed"),
                    "dataset": sp.get("dataset"),
                    "workload_name": sp.get("workload_name"),
                    "input_len": sp.get("input_len"),
                    "output_len": sp.get("output_len"),
                    "num_requests": sp.get("num_requests"),
                    "repeat": sp.get("repeat", 1),
                    "num_warmup_requests": sp.get("num_warmup_requests", 0),
                    "flush_cache": not bool(sp.get("disable_flush_cache", False)),
                    "cache_ratio": sp.get("cache_ratio", 0.0),
                    "load_points": load_points,
                    "total_rounds": len(load_points) * int(sp.get("repeat", 1)),
                }
            )
        elif stype == "eval_dataset":
            item.update(
                {
                    "model": sp.get("model"),
                    "seed": sp.get("seed"),
                    "evals": sp.get("evals") or [],
                    "dataset_path": sp.get("dataset_path"),
                    "num_questions": sp.get("num_questions"),
                    "num_shots": sp.get("num_shots"),
                    "max_concurrency": sp.get("max_concurrency"),
                    "repeat": sp.get("repeat", 1),
                }
            )
        elif stype in {"eval_logits", "eval_hidden_states"}:
            item.update(
                {
                    "model": sp.get("model"),
                    "seed": sp.get("seed"),
                    "reference_mode": sp.get("reference_mode"),
                    "ref_base_url": sp.get("ref_base_url"),
                    "atol": sp.get("atol"),
                    "rtol": sp.get("rtol"),
                    "max_tokens": sp.get("max_tokens"),
                }
            )
            if stype == "eval_logits":
                item["top_logprobs"] = sp.get("top_logprobs")
        elif stype == "badcase":
            item.update(
                {
                    "name": sp.get("name"),
                    "suite_id": sp.get("suite_id"),
                    "path": sp.get("path"),
                    "case_count": len(sp.get("cases") or []),
                    "required_priorities": sp.get("required_priorities") or ["P0"],
                    "repeat": sp.get("repeat", 1),
                    "max_concurrency": sp.get("max_concurrency", 1),
                }
            )
        elif stype == "stress":
            item.update(
                {
                    "name": sp.get("name"),
                    "suite_id": sp.get("suite_id"),
                    "max_concurrency": sp.get("max_concurrency"),
                    "qps": sp.get("qps"),
                    "duration_s": sp.get("duration_s"),
                    "probe_interval_s": sp.get("probe_interval_s"),
                    "probe_concurrency": sp.get("probe_concurrency", 1),
                    "specialty_groups": sp.get("specialty_groups") or [],
                }
            )
        elif stype == "slo":
            item.update(
                {
                    "parameter": sp.get("parameter"),
                    "min": sp.get("min"),
                    "max": sp.get("max"),
                    "num_requests": sp.get("num_requests"),
                    "warmup_requests": sp.get("warmup_requests"),
                    "conditions": sp.get("conditions"),
                }
            )
        preview_steps.append(item)

    return {
        "job_type": job_type,
        "step_count": len(preview_steps),
        "total_load_points": total_load_points,
        "steps": preview_steps,
    }


def compute_request_fingerprint(
    *,
    session_ref: Mapping[str, Any],
    job_type: str,
    safe_params: Mapping[str, Any],
) -> str:
    """Compute a stable SHA-256 fingerprint for idempotency conflict detection."""
    canonical_obj = redact_secrets(
        {
            "session_ref": dict(session_ref),
            "job_type": job_type,
            "params": dict(safe_params),
        }
    )
    encoded = json.dumps(
        canonical_obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
