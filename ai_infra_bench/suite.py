"""YAML-driven reproducible benchmark & correctness suite runner (``aib run``, T09)."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import sys
from argparse import Namespace
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ai_infra_bench.utils.req import sanitize_sampling_params, sanitize_url
from ai_infra_bench.version import __version__

logger = logging.getLogger(__name__)

_TOP_LEVEL_KEYS = frozenset(
    {
        "model",
        "seed",
        "repeat",
        "service_version",
        "revision",
        "request_timeout",
        "disable_flush_cache",
        "disable_warmup",
        "num_warmup_requests",
        "override_payload",
        "performance",
        "correctness",
    }
)

SUITE_DEFAULT_SEED = 42
SUITE_DEFAULT_REPEAT = 1
SUITE_DEFAULT_PERF_NUM_REQUESTS = 24
SUITE_DEFAULT_PERF_WARMUP = 2
SUITE_DEFAULT_PERF_CONCURRENCY = 1
SUITE_DEFAULT_DATASET_REPEAT = 1
SUITE_DEFAULT_DATASET_CONCURRENCY = 8
SUITE_DEFAULT_DATASET_SHOTS = 5
SUITE_DEFAULT_LOGITS_MAX_TOKENS = 1
SUITE_DEFAULT_LOGITS_TOP_K = 3
SUITE_DEFAULT_LOGITS_RTOL = 0.0
SUITE_DEFAULT_LOGITS_ATOL = 1e-2

_PERF_ITEM_KEYS = frozenset(
    {
        "name",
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
        "tokenizer",
        "request_timeout",
    }
)

_DATASET_ITEM_KEYS = frozenset(
    {
        "name",
        "dataset",
        "dataset_path",
        "config",
        "num_shots",
        "num_questions",
        "repeat",
        "max_concurrency",
        "seed",
        "override_payload",
    }
)

_LOGITS_ITEM_KEYS = frozenset(
    {
        "name",
        "prompt",
        "raw_prompt",
        "payload_path",
        "probe_suite",
        "input_len",
        "num_prompts",
        "max_tokens",
        "top_k",
        "top_logprobs",
        "rtol",
        "atol",
        "prob_atol",
        "kl_tol",
        "strict_rank",
        "seed",
        "ref_file",
        "save_ref",
        "teacher_forcing",
        "completion",
        "override_payload",
        "enable_thinking",
        "disable_thinking",
    }
)

_BADCASE_ITEM_KEYS = frozenset(
    {
        "name",
        "path",
        "cases",
        "case_id",
        "case_ids",
        "tag",
        "tags",
        "required_priorities",
        "required_case_ids",
        "max_concurrency",
        "repeat",
        "attempts",
        "allow_custom_checker",
        "override_payload",
    }
)

_PERF_DATASETS = frozenset({"random", "gsm8k", "gpqa", "sharegpt"})
_EVAL_DATASETS = frozenset({"gsm8k", "aime25", "gpqa", "hle", "constrained_decoding"})


class SuiteConfigError(ValueError):
    """Raised when a suite YAML configuration fails pre-flight validation."""


@dataclass
class PerfWorkloadSpec:
    name: str
    dataset: str | None
    payload_path: str | None
    prompt: str | None
    input_len: int
    output_len: int
    random_range_ratio: float
    cache_ratio: float
    num_requests: int | None
    num_warmup_requests: int
    disable_warmup: bool
    disable_flush_cache: bool
    max_concurrency: List[int | None]
    qps: List[float] | None
    request_rate: float
    burstiness: float
    repeat: int
    seed: int
    goodput: List[str] | None
    override_payload: str | None
    tokenizer: str | None
    request_timeout: float


@dataclass
class DatasetWorkloadSpec:
    name: str
    dataset: str
    dataset_path: str | None
    config: str | None
    num_shots: int
    num_questions: int | None
    repeat: int
    max_concurrency: int
    seed: int
    override_payload: str | None


@dataclass
class LogitsWorkloadSpec:
    name: str
    prompt: str | None
    raw_prompt: bool
    payload_path: str | None
    probe_suite: bool
    input_len: int | None
    num_prompts: int | None
    max_tokens: int
    top_logprobs: int
    rtol: float
    atol: float
    prob_atol: float | None
    kl_tol: float | None
    strict_rank: bool
    seed: int
    ref_file: str | None
    save_ref: str | None
    teacher_forcing: bool
    completion: str | None
    override_payload: str | None
    enable_thinking: bool
    disable_thinking: bool


@dataclass
class BadcaseWorkloadSpec:
    name: str
    path: str | None
    inline_doc: Dict[str, Any] | None
    case_ids: List[str] | None
    tags: List[str] | None
    required_priorities: List[str]
    required_case_ids: List[str]
    repeat: int
    attempts: int | None
    max_concurrency: int
    allow_custom_checker: bool
    override_payload: str | None
    validated_suite: Any = None


@dataclass
class SpecialtyWorkloadSpec:
    name: str
    groups: List[str]
    options: Dict[str, Any]
    repeat: int
    override_payload: str | None
    seed: int
    request_timeout: float


@dataclass
class SuiteConfig:
    config_path: Path
    model: str | None
    seed: int
    repeat: int
    service_version: str | None
    revision: Dict[str, Any]
    performance: List[PerfWorkloadSpec] = field(default_factory=list)
    correctness_datasets: List[DatasetWorkloadSpec] = field(default_factory=list)
    correctness_logits: List[LogitsWorkloadSpec] = field(default_factory=list)
    correctness_badcases: List[BadcaseWorkloadSpec] = field(default_factory=list)
    correctness_specialty: List[SpecialtyWorkloadSpec] = field(default_factory=list)


def _check_unknown_keys(
    mapping: Mapping[str, Any], allowed: frozenset[str], path_prefix: str
) -> None:
    unknown = sorted(set(str(k) for k in mapping.keys()) - allowed)
    if unknown:
        prefix = f"{path_prefix}." if path_prefix else ""
        raise SuiteConfigError(
            f"unknown field(s) at {prefix or 'root'}: {', '.join(unknown)}"
        )


def _as_int(value: Any, field_path: str, *, min_val: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SuiteConfigError(f"{field_path} must be an integer, got {value!r}")
    if min_val is not None and value < min_val:
        raise SuiteConfigError(f"{field_path} must be >= {min_val}, got {value}")
    return value


def _as_float(
    value: Any,
    field_path: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SuiteConfigError(f"{field_path} must be a number, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise SuiteConfigError(f"{field_path} must be finite, got {value!r}")
    if strictly_positive and num <= 0:
        raise SuiteConfigError(f"{field_path} must be > 0, got {num}")
    if min_val is not None and num < min_val:
        raise SuiteConfigError(f"{field_path} must be >= {min_val}, got {num}")
    if max_val is not None and num > max_val:
        raise SuiteConfigError(f"{field_path} must be <= {max_val}, got {num}")
    return num


def _as_bool(value: Any, field_path: str) -> bool:
    if not isinstance(value, bool):
        raise SuiteConfigError(f"{field_path} must be a boolean, got {value!r}")
    return value


def inherit_suite_value(item: Mapping[str, Any], key: str, default: Any) -> Any:
    """Return ``item[key]`` when explicitly present and non-None, preserving 0 and False."""
    if key in item and item[key] is not None:
        return item[key]
    return default


def resolve_suite_local_path(
    raw_path: str,
    base_dir: Path | None,
    field_path: str,
    *,
    require_exists: bool = True,
    is_dataset_path: bool = False,
) -> str:
    """Resolve a local path with optional base_dir context (shared by CLI and Studio)."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise SuiteConfigError(f"{field_path} must be a non-empty path string")
    if raw_path == "-":
        return "-"
    p = Path(raw_path)
    if is_dataset_path and not (
        p.is_absolute()
        or raw_path.startswith((".", "~"))
        or p.suffix.lower() in {".jsonl", ".json", ".csv", ".parquet"}
    ):
        return raw_path
    expanded = p.expanduser()
    if expanded.is_absolute():
        resolved = expanded.resolve()
    elif base_dir is not None:
        resolved = (base_dir / expanded).resolve()
    else:
        resolved = expanded.resolve()
    if require_exists:
        from ai_infra_bench.utils.io import resolve_payload_files

        if not resolved.exists() and not resolve_payload_files(str(resolved)):
            ctx_hint = (
                " (pasted YAML has no base_dir; provide an absolute path or base_dir/config_path)"
                if base_dir is None and not expanded.is_absolute()
                else ""
            )
            raise SuiteConfigError(
                f"{field_path}: local file not found: {resolved} (from {raw_path!r}){ctx_hint}"
            )
    return str(resolved)


def extract_suite_root_defaults(
    raw_doc: Mapping[str, Any],
    *,
    model_override: str | None = None,
) -> Dict[str, Any]:
    """Extract & validate shared root-level YAML suite defaults preserving 0 and False."""
    from ai_infra_bench.performance.bench_utils import BENCH_AIOHTTP_TIMEOUT_SECONDS

    model = model_override or raw_doc.get("model")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise SuiteConfigError("model must be a non-empty string")
    seed = _as_int(inherit_suite_value(raw_doc, "seed", SUITE_DEFAULT_SEED), "seed")
    repeat = _as_int(
        inherit_suite_value(raw_doc, "repeat", SUITE_DEFAULT_REPEAT),
        "repeat",
        min_val=1,
    )
    default_timeout = _as_float(
        inherit_suite_value(raw_doc, "request_timeout", BENCH_AIOHTTP_TIMEOUT_SECONDS),
        "request_timeout",
        strictly_positive=True,
    )
    default_disable_flush = _as_bool(
        inherit_suite_value(raw_doc, "disable_flush_cache", False),
        "disable_flush_cache",
    )
    default_disable_warmup = _as_bool(
        inherit_suite_value(raw_doc, "disable_warmup", False),
        "disable_warmup",
    )
    default_warmup = _as_int(
        inherit_suite_value(
            raw_doc,
            "num_warmup_requests",
            0 if default_disable_warmup else SUITE_DEFAULT_PERF_WARMUP,
        ),
        "num_warmup_requests",
        min_val=0,
    )
    if default_disable_warmup:
        default_warmup = 0
    default_override = _normalize_override(
        raw_doc.get("override_payload"), "override_payload"
    )

    return {
        "model": model,
        "seed": seed,
        "repeat": repeat,
        "request_timeout": default_timeout,
        "disable_flush_cache": default_disable_flush,
        "disable_warmup": default_disable_warmup,
        "num_warmup_requests": default_warmup,
        "override_payload": default_override,
    }


def _resolve_local_path(
    raw_path: str, base_dir: Path, field_path: str, *, require_exists: bool = True
) -> str:
    return resolve_suite_local_path(
        raw_path, base_dir, field_path, require_exists=require_exists
    )


def _normalize_override(raw: Any, field_path: str) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        return json.dumps(dict(raw), ensure_ascii=False)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise SuiteConfigError(
                f"{field_path} must be valid JSON object ({exc.msg})"
            ) from exc
        if not isinstance(parsed, Mapping):
            raise SuiteConfigError(f"{field_path} must be a JSON object")
        return raw
    raise SuiteConfigError(f"{field_path} must be a mapping or JSON object string")


def _normalize_goodput(raw: Any, field_path: str) -> List[str] | None:
    if raw is None:
        return None
    from ai_infra_bench.performance.bench_utils import parse_goodput

    if isinstance(raw, Mapping):
        items = [f"{k}:{v}" for k, v in raw.items()]
    elif isinstance(raw, list):
        items = [str(x) for x in raw]
    elif isinstance(raw, str):
        items = [tok for tok in raw.split() if tok]
    else:
        raise SuiteConfigError(
            f"{field_path} must be a list of METRIC:MS strings or a mapping"
        )
    try:
        parse_goodput(items)
    except ValueError as exc:
        raise SuiteConfigError(f"{field_path}: {exc}") from exc
    return items


def load_and_validate_suite(
    config_path: str | Path,
    *,
    model_override: str | None = None,
    service_version_override: str | None = None,
) -> SuiteConfig:
    """Parse and strictly validate a suite YAML file before any network requests."""
    import yaml

    from ai_infra_bench.performance.bench_utils import BENCH_AIOHTTP_TIMEOUT_SECONDS
    from ai_infra_bench.performance.bench_utils import (
        validate_args as validate_bench_args,
    )

    resolved_cfg = Path(config_path).expanduser().resolve()
    if not resolved_cfg.is_file():
        raise SuiteConfigError(f"suite config file not found: {resolved_cfg}")

    base_dir = resolved_cfg.parent
    try:
        raw_doc = yaml.safe_load(resolved_cfg.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SuiteConfigError(f"{resolved_cfg}: invalid YAML ({exc})") from exc

    if not isinstance(raw_doc, Mapping):
        raise SuiteConfigError(f"{resolved_cfg}: root YAML document must be a mapping")

    _check_unknown_keys(raw_doc, _TOP_LEVEL_KEYS, "")

    root_defaults = extract_suite_root_defaults(raw_doc, model_override=model_override)
    model = root_defaults["model"]
    seed = root_defaults["seed"]
    repeat = root_defaults["repeat"]
    default_timeout = root_defaults["request_timeout"]
    default_disable_flush = root_defaults["disable_flush_cache"]
    default_disable_warmup = root_defaults["disable_warmup"]
    default_warmup = root_defaults["num_warmup_requests"]
    default_override = root_defaults["override_payload"]

    service_version = service_version_override or raw_doc.get("service_version")
    if service_version is not None and not isinstance(service_version, str):
        raise SuiteConfigError("service_version must be a string")

    raw_revision = raw_doc.get("revision") or {}
    if not isinstance(raw_revision, Mapping):
        raise SuiteConfigError("revision must be a YAML mapping")
    revision = sanitize_sampling_params(raw_revision)
    if service_version:
        revision["service_version"] = service_version

    # Validate performance section
    raw_perf = raw_doc.get("performance")
    perf_specs: List[PerfWorkloadSpec] = []
    if raw_perf is not None:
        if not isinstance(raw_perf, list):
            raise SuiteConfigError("performance must be a list of workload mappings")
        for idx, item in enumerate(raw_perf):
            fp = f"performance[{idx}]"
            if not isinstance(item, Mapping):
                raise SuiteConfigError(f"{fp} must be a mapping")
            _check_unknown_keys(item, _PERF_ITEM_KEYS, fp)

            sources = [
                k
                for k in ("dataset", "payload_path", "prompt")
                if item.get(k) is not None
            ]
            if len(sources) > 1:
                raise SuiteConfigError(
                    f"{fp}: mutually exclusive input options: {', '.join(sources)}"
                )
            dataset = item.get("dataset")
            payload_path = item.get("payload_path")
            prompt = item.get("prompt")
            if dataset is not None:
                if dataset not in _PERF_DATASETS:
                    raise SuiteConfigError(
                        f"{fp}.dataset must be one of {sorted(_PERF_DATASETS)}, got {dataset!r}"
                    )
            elif payload_path is not None:
                payload_path = _resolve_local_path(
                    payload_path, base_dir, f"{fp}.payload_path", require_exists=True
                )
            elif prompt is not None:
                if not isinstance(prompt, str):
                    raise SuiteConfigError(f"{fp}.prompt must be a string")
            else:
                dataset = "random"

            input_len = _as_int(
                item.get("input_len", 1024), f"{fp}.input_len", min_val=1
            )
            output_len = _as_int(
                item.get("output_len", 256), f"{fp}.output_len", min_val=0
            )
            range_ratio = _as_float(
                item.get("random_range_ratio", 1.0),
                f"{fp}.random_range_ratio",
                min_val=0.0,
                max_val=1.0,
            )
            cache_ratio = _as_float(
                item.get("cache_ratio", 0.0),
                f"{fp}.cache_ratio",
                min_val=0.0,
                max_val=1.0,
            )
            num_requests = (
                _as_int(item["num_requests"], f"{fp}.num_requests", min_val=1)
                if item.get("num_requests") is not None
                else (24 if dataset == "random" or prompt is not None else None)
            )
            item_disable_warmup = _as_bool(
                item.get("disable_warmup", default_disable_warmup),
                f"{fp}.disable_warmup",
            )
            item_warmup = _as_int(
                item.get(
                    "num_warmup_requests", 0 if item_disable_warmup else default_warmup
                ),
                f"{fp}.num_warmup_requests",
                min_val=0,
            )
            if item_disable_warmup:
                item_warmup = 0
            item_disable_flush = _as_bool(
                item.get("disable_flush_cache", default_disable_flush),
                f"{fp}.disable_flush_cache",
            )
            item_repeat = _as_int(item.get("repeat", repeat), f"{fp}.repeat", min_val=1)
            item_seed = _as_int(item.get("seed", seed), f"{fp}.seed")
            item_timeout = _as_float(
                item.get("request_timeout", default_timeout),
                f"{fp}.request_timeout",
                strictly_positive=True,
            )

            if (
                item.get("concurrency") is not None
                and item.get("max_concurrency") is not None
            ):
                raise SuiteConfigError(
                    f"{fp}: cannot specify both concurrency and max_concurrency"
                )
            raw_conc = (
                item.get("concurrency")
                if item.get("concurrency") is not None
                else item.get("max_concurrency")
            )
            raw_qps = item.get("qps")
            raw_rate = item.get("request_rate")
            if raw_qps is not None and raw_rate is not None:
                raise SuiteConfigError(
                    f"{fp}: cannot specify both qps and request_rate"
                )

            qps_list: List[float] | None = None
            if raw_qps is not None:
                qps_seq = raw_qps if isinstance(raw_qps, list) else [raw_qps]
                if not qps_seq:
                    raise SuiteConfigError(f"{fp}.qps must not be empty")
                qps_list = [
                    _as_float(v, f"{fp}.qps[{qi}]", strictly_positive=True)
                    for qi, v in enumerate(qps_seq)
                ]

            request_rate = float("inf")
            if raw_rate is not None:
                if isinstance(raw_rate, str) and raw_rate.lower() in {
                    "inf",
                    "infinity",
                    "unlimited",
                }:
                    request_rate = float("inf")
                else:
                    request_rate = _as_float(
                        raw_rate, f"{fp}.request_rate", strictly_positive=True
                    )

            if raw_conc is None:
                mc_list: List[int | None] = [None] if qps_list is not None else [1]
            else:
                conc_seq = raw_conc if isinstance(raw_conc, list) else [raw_conc]
                if not conc_seq:
                    raise SuiteConfigError(f"{fp}.concurrency must not be empty")
                mc_list = [
                    (
                        None
                        if v is None
                        else _as_int(v, f"{fp}.concurrency[{ci}]", min_val=1)
                    )
                    for ci, v in enumerate(conc_seq)
                ]

            burstiness = _as_float(
                item.get("burstiness", 1.0), f"{fp}.burstiness", min_val=0.0
            )
            goodput = _normalize_goodput(item.get("goodput"), f"{fp}.goodput")
            override_payload = _normalize_override(
                inherit_suite_value(item, "override_payload", default_override),
                f"{fp}.override_payload",
            )
            name = str(item.get("name") or f"perf_{idx}")

            # Reuse bench's own validate_args to catch cache_ratio/sharegpt/etc. constraints.
            probe_ns = Namespace(
                base_url="http://127.0.0.1:30000",
                api_key="EMPTY",
                model=model,
                seed=item_seed,
                override_payload=override_payload,
                dump_path=None,
                dump_content="all",
                dump_finish_reason_length=False,
                metric_path=None,
                result_path=None,
                label=name,
                goodput=goodput,
                num_requests=num_requests,
                num_warmup_requests=item_warmup,
                max_concurrency=mc_list,
                qps=qps_list,
                request_rate=request_rate,
                burstiness=burstiness,
                request_timeout=item_timeout,
                prompt=prompt,
                payload_path=payload_path,
                payload_regex_path=payload_path,
                dataset=dataset,
                input_len=input_len,
                output_len=output_len,
                random_range_ratio=range_ratio,
                cache_ratio=cache_ratio,
                tokenizer=item.get("tokenizer"),
                repeat=item_repeat,
                disable_flush_cache=item_disable_flush,
                disable_warmup=item_disable_warmup,
            )
            try:
                validate_bench_args(probe_ns)
            except ValueError as exc:
                raise SuiteConfigError(f"{fp}: {exc}") from exc

            perf_specs.append(
                PerfWorkloadSpec(
                    name=name,
                    dataset=probe_ns.dataset,
                    payload_path=payload_path,
                    prompt=prompt,
                    input_len=input_len,
                    output_len=output_len,
                    random_range_ratio=range_ratio,
                    cache_ratio=cache_ratio,
                    num_requests=probe_ns.num_requests,
                    num_warmup_requests=probe_ns.num_warmup_requests,
                    disable_warmup=item_disable_warmup,
                    disable_flush_cache=item_disable_flush,
                    max_concurrency=list(probe_ns.max_concurrency),
                    qps=probe_ns.qps,
                    request_rate=probe_ns.request_rate,
                    burstiness=burstiness,
                    repeat=item_repeat,
                    seed=item_seed,
                    goodput=goodput,
                    override_payload=override_payload,
                    tokenizer=item.get("tokenizer"),
                    request_timeout=item_timeout,
                )
            )

    # Validate correctness section
    raw_corr = raw_doc.get("correctness")
    ds_specs: List[DatasetWorkloadSpec] = []
    lg_specs: List[LogitsWorkloadSpec] = []
    bc_specs: List[BadcaseWorkloadSpec] = []
    sp_specs: List[SpecialtyWorkloadSpec] = []
    if raw_corr is not None:
        if not isinstance(raw_corr, list):
            raise SuiteConfigError("correctness must be a list of check mappings")
        for idx, item in enumerate(raw_corr):
            fp = f"correctness[{idx}]"
            if not isinstance(item, Mapping):
                raise SuiteConfigError(f"{fp} must be a mapping")

            if "logits" in item or item.get("type") == "logits":
                if "logits" in item:
                    extra_outer = set(str(k) for k in item.keys()) - {"logits", "name"}
                    if extra_outer:
                        raise SuiteConfigError(
                            f"{fp}: unknown key(s) alongside 'logits': {', '.join(sorted(extra_outer))}"
                        )
                    lg_raw = item["logits"]
                    if lg_raw is True or lg_raw is None:
                        lg_map: Mapping[str, Any] = {}
                    elif isinstance(lg_raw, Mapping):
                        lg_map = lg_raw
                    else:
                        raise SuiteConfigError(f"{fp}.logits must be a mapping or true")
                    sub_fp = f"{fp}.logits"
                else:
                    lg_map = {k: v for k, v in item.items() if k != "type"}
                    sub_fp = fp

                _check_unknown_keys(lg_map, _LOGITS_ITEM_KEYS, sub_fp)
                if (
                    lg_map.get("top_k") is not None
                    and lg_map.get("top_logprobs") is not None
                ):
                    raise SuiteConfigError(
                        f"{sub_fp}: cannot specify both top_k and top_logprobs"
                    )
                raw_topk = (
                    lg_map.get("top_k")
                    if lg_map.get("top_k") is not None
                    else lg_map.get("top_logprobs", 3)
                )
                top_k = _as_int(raw_topk, f"{sub_fp}.top_k", min_val=1)
                if top_k > 20:
                    raise SuiteConfigError(f"{sub_fp}.top_k must be <= 20, got {top_k}")
                max_tokens = _as_int(
                    lg_map.get("max_tokens", 1), f"{sub_fp}.max_tokens", min_val=1
                )
                rtol = _as_float(lg_map.get("rtol", 0.0), f"{sub_fp}.rtol", min_val=0.0)
                atol = _as_float(
                    lg_map.get("atol", 1e-2), f"{sub_fp}.atol", min_val=0.0
                )
                prob_atol = (
                    _as_float(lg_map["prob_atol"], f"{sub_fp}.prob_atol", min_val=0.0)
                    if lg_map.get("prob_atol") is not None
                    else None
                )
                kl_tol = (
                    _as_float(lg_map["kl_tol"], f"{sub_fp}.kl_tol", min_val=0.0)
                    if lg_map.get("kl_tol") is not None
                    else None
                )
                lg_seed = _as_int(lg_map.get("seed", seed), f"{sub_fp}.seed")
                lg_payload = (
                    _resolve_local_path(
                        lg_map["payload_path"], base_dir, f"{sub_fp}.payload_path"
                    )
                    if lg_map.get("payload_path") is not None
                    else None
                )
                lg_ref = (
                    _resolve_local_path(
                        lg_map["ref_file"], base_dir, f"{sub_fp}.ref_file"
                    )
                    if lg_map.get("ref_file") is not None
                    else None
                )
                lg_save_ref = (
                    _resolve_local_path(
                        lg_map["save_ref"],
                        base_dir,
                        f"{sub_fp}.save_ref",
                        require_exists=False,
                    )
                    if lg_map.get("save_ref") is not None
                    else None
                )
                input_sources = [
                    k
                    for k, active in (
                        ("prompt", lg_map.get("prompt") is not None),
                        ("payload_path", lg_payload is not None),
                        ("probe_suite", bool(lg_map.get("probe_suite", False))),
                        ("input_len", lg_map.get("input_len") is not None),
                        ("ref_file", lg_ref is not None),
                    )
                    if active
                ]
                if len(input_sources) > 1:
                    raise SuiteConfigError(
                        f"{sub_fp}: mutually exclusive input options: {', '.join(input_sources)}"
                    )
                lg_input_len = (
                    _as_int(lg_map["input_len"], f"{sub_fp}.input_len", min_val=1)
                    if lg_map.get("input_len") is not None
                    else None
                )
                lg_num_prompts = (
                    _as_int(lg_map["num_prompts"], f"{sub_fp}.num_prompts", min_val=1)
                    if lg_map.get("num_prompts") is not None
                    else None
                )
                lg_name = str(
                    lg_map.get("name") or item.get("name") or f"logits_{len(lg_specs)}"
                )
                lg_specs.append(
                    LogitsWorkloadSpec(
                        name=lg_name,
                        prompt=lg_map.get("prompt"),
                        raw_prompt=_as_bool(
                            lg_map.get("raw_prompt", False), f"{sub_fp}.raw_prompt"
                        ),
                        payload_path=lg_payload,
                        probe_suite=_as_bool(
                            lg_map.get("probe_suite", False), f"{sub_fp}.probe_suite"
                        ),
                        input_len=lg_input_len,
                        num_prompts=lg_num_prompts,
                        max_tokens=max_tokens,
                        top_logprobs=top_k,
                        rtol=rtol,
                        atol=atol,
                        prob_atol=prob_atol,
                        kl_tol=kl_tol,
                        strict_rank=_as_bool(
                            lg_map.get("strict_rank", False), f"{sub_fp}.strict_rank"
                        ),
                        seed=lg_seed,
                        ref_file=lg_ref,
                        save_ref=lg_save_ref,
                        teacher_forcing=_as_bool(
                            lg_map.get("teacher_forcing", False),
                            f"{sub_fp}.teacher_forcing",
                        ),
                        completion=lg_map.get("completion"),
                        override_payload=_normalize_override(
                            inherit_suite_value(
                                lg_map, "override_payload", default_override
                            ),
                            f"{sub_fp}.override_payload",
                        ),
                        enable_thinking=_as_bool(
                            lg_map.get("enable_thinking", False),
                            f"{sub_fp}.enable_thinking",
                        ),
                        disable_thinking=_as_bool(
                            lg_map.get("disable_thinking", False),
                            f"{sub_fp}.disable_thinking",
                        ),
                    )
                )
            elif "dataset" in item:
                _check_unknown_keys(item, _DATASET_ITEM_KEYS, fp)
                ds_name = item.get("dataset")
                if ds_name not in _EVAL_DATASETS:
                    raise SuiteConfigError(
                        f"{fp}.dataset must be one of {sorted(_EVAL_DATASETS)}, got {ds_name!r}"
                    )
                raw_ds_path = item.get("dataset_path")
                resolved_ds_path: str | None = None
                if raw_ds_path is not None:
                    # Resolve relative paths against the suite config directory.
                    p_cand = Path(str(raw_ds_path))
                    if (
                        p_cand.is_absolute()
                        or str(raw_ds_path).startswith((".", "~"))
                        or p_cand.suffix
                        in {
                            ".jsonl",
                            ".json",
                            ".csv",
                            ".parquet",
                        }
                    ):
                        resolved_ds_path = _resolve_local_path(
                            str(raw_ds_path),
                            base_dir,
                            f"{fp}.dataset_path",
                            require_exists=True,
                        )
                    else:
                        resolved_ds_path = str(raw_ds_path)

                raw_ds_cfg = item.get("config")
                resolved_ds_cfg = (
                    _resolve_local_path(
                        raw_ds_cfg, base_dir, f"{fp}.config", require_exists=True
                    )
                    if raw_ds_cfg is not None
                    else None
                )
                num_shots = _as_int(
                    item.get("num_shots", 5), f"{fp}.num_shots", min_val=0
                )
                num_questions = (
                    _as_int(item["num_questions"], f"{fp}.num_questions", min_val=1)
                    if item.get("num_questions") is not None
                    else None
                )
                ds_repeat = _as_int(item.get("repeat", 1), f"{fp}.repeat", min_val=1)
                ds_conc = _as_int(
                    item.get("max_concurrency", 8), f"{fp}.max_concurrency", min_val=1
                )
                ds_seed = _as_int(item.get("seed", seed), f"{fp}.seed")
                ds_override = _normalize_override(
                    inherit_suite_value(item, "override_payload", default_override),
                    f"{fp}.override_payload",
                )
                ds_specs.append(
                    DatasetWorkloadSpec(
                        name=str(item.get("name") or ds_name),
                        dataset=str(ds_name),
                        dataset_path=resolved_ds_path,
                        config=resolved_ds_cfg,
                        num_shots=num_shots,
                        num_questions=num_questions,
                        repeat=ds_repeat,
                        max_concurrency=ds_conc,
                        seed=ds_seed,
                        override_payload=ds_override,
                    )
                )
            elif "badcases" in item or item.get("type") == "badcases":
                from ai_infra_bench.badcase.schema import (
                    BadcaseConfigError,
                    load_badcase_file,
                    validate_badcase_spec,
                )

                if "badcases" in item:
                    extra_outer = set(str(k) for k in item.keys()) - {
                        "badcases",
                        "name",
                    }
                    if extra_outer:
                        raise SuiteConfigError(
                            f"{fp}: unknown key(s) alongside 'badcases': {', '.join(sorted(extra_outer))}"
                        )
                    bc_raw = item["badcases"]
                    if not isinstance(bc_raw, Mapping):
                        raise SuiteConfigError(f"{fp}.badcases must be a mapping")
                    bc_map: Mapping[str, Any] = bc_raw
                    sub_fp = f"{fp}.badcases"
                else:
                    bc_map = {k: v for k, v in item.items() if k != "type"}
                    sub_fp = fp

                _check_unknown_keys(bc_map, _BADCASE_ITEM_KEYS, sub_fp)
                raw_bc_path = bc_map.get("path")
                raw_bc_cases = bc_map.get("cases")
                if raw_bc_path is not None and raw_bc_cases is not None:
                    raise SuiteConfigError(
                        f"{sub_fp}: cannot specify both 'path' and inline 'cases'"
                    )
                if raw_bc_path is None and raw_bc_cases is None:
                    raise SuiteConfigError(
                        f"{sub_fp}: must specify 'path' or inline 'cases'"
                    )

                def _str_list_opt(val: Any, fpath: str) -> List[str] | None:
                    if val is None:
                        return None
                    if isinstance(val, str):
                        return [val.strip()] if val.strip() else []
                    if isinstance(val, Sequence) and not isinstance(
                        val, (bytes, bytearray)
                    ):
                        return [str(x).strip() for x in val if str(x).strip()]
                    raise SuiteConfigError(f"{fpath} must be a list of strings")

                bc_case_ids = _str_list_opt(
                    bc_map.get("case_ids") or bc_map.get("case_id"),
                    f"{sub_fp}.case_ids",
                )
                bc_tags = _str_list_opt(
                    bc_map.get("tags") or bc_map.get("tag"), f"{sub_fp}.tags"
                )
                req_prios = _str_list_opt(
                    bc_map.get("required_priorities"), f"{sub_fp}.required_priorities"
                )
                req_cids = _str_list_opt(
                    bc_map.get("required_case_ids"), f"{sub_fp}.required_case_ids"
                )
                bc_repeat = _as_int(
                    bc_map.get("repeat", 1), f"{sub_fp}.repeat", min_val=1
                )
                bc_attempts = (
                    _as_int(bc_map["attempts"], f"{sub_fp}.attempts", min_val=1)
                    if bc_map.get("attempts") is not None
                    else None
                )
                bc_conc = _as_int(
                    bc_map.get("max_concurrency", 1),
                    f"{sub_fp}.max_concurrency",
                    min_val=1,
                )
                bc_allow_custom = _as_bool(
                    bc_map.get("allow_custom_checker", False),
                    f"{sub_fp}.allow_custom_checker",
                )
                bc_override = _normalize_override(
                    inherit_suite_value(bc_map, "override_payload", default_override),
                    f"{sub_fp}.override_payload",
                )
                bc_name = str(
                    bc_map.get("name")
                    or item.get("name")
                    or f"badcases_{len(bc_specs)}"
                )
                resolved_bc_path: str | None = None
                inline_doc: Dict[str, Any] | None = None
                try:
                    if raw_bc_path is not None:
                        resolved_bc_path = _resolve_local_path(
                            str(raw_bc_path),
                            base_dir,
                            f"{sub_fp}.path",
                            require_exists=True,
                        )
                        validated_bc = load_badcase_file(
                            resolved_bc_path,
                            case_ids=bc_case_ids,
                            tags=bc_tags,
                            required_priorities=req_prios,
                            required_case_ids=req_cids,
                        )
                    else:
                        inline_doc = {
                            "version": 1,
                            "cases": list(raw_bc_cases or []),
                            **(
                                {"required_priorities": req_prios}
                                if req_prios is not None
                                else {}
                            ),
                            **(
                                {"required_case_ids": req_cids}
                                if req_cids is not None
                                else {}
                            ),
                        }
                        validated_bc = validate_badcase_spec(
                            inline_doc,
                            base_dir=base_dir,
                            case_ids=bc_case_ids,
                            tags=bc_tags,
                            required_priorities=req_prios,
                            required_case_ids=req_cids,
                        )
                except BadcaseConfigError as exc:
                    raise SuiteConfigError(f"{sub_fp}: {exc}") from exc

                bc_specs.append(
                    BadcaseWorkloadSpec(
                        name=bc_name,
                        path=resolved_bc_path,
                        inline_doc=inline_doc,
                        case_ids=bc_case_ids,
                        tags=bc_tags,
                        required_priorities=list(validated_bc.required_priorities),
                        required_case_ids=list(validated_bc.required_case_ids),
                        repeat=bc_repeat,
                        attempts=bc_attempts,
                        max_concurrency=bc_conc,
                        allow_custom_checker=bc_allow_custom,
                        override_payload=bc_override,
                        validated_suite=validated_bc,
                    )
                )
            elif "specialty" in item or item.get("type") == "specialty":
                from ai_infra_bench.specialty.generators import resolve_groups
                from ai_infra_bench.specialty.runner import SpecialtyConfigError

                if "specialty" in item:
                    extra_outer = set(str(k) for k in item.keys()) - {
                        "specialty",
                        "name",
                    }
                    if extra_outer:
                        raise SuiteConfigError(
                            f"{fp}: unknown key(s) alongside 'specialty': {', '.join(sorted(extra_outer))}"
                        )
                    sp_raw = item["specialty"]
                    if not isinstance(sp_raw, Mapping):
                        raise SuiteConfigError(f"{fp}.specialty must be a mapping")
                    sub_fp = f"{fp}.specialty"
                    sp_map: Dict[str, Any] = dict(sp_raw)
                else:
                    sub_fp = fp
                    sp_map = {k: v for k, v in item.items() if k != "type"}

                raw_groups = sp_map.get("groups") or sp_map.get("group")
                try:
                    resolved_groups = list(resolve_groups(raw_groups))
                except (ValueError, SpecialtyConfigError) as exc:
                    raise SuiteConfigError(f"{sub_fp}.groups: {exc}") from exc

                sp_name = (
                    _as_optional_str(
                        item.get("name") or sp_map.get("name"), f"{sub_fp}.name"
                    )
                    or f"specialty_{len(sp_specs)}"
                )
                sp_repeat = _as_int(
                    inherit_suite_value(sp_map, "repeat", 1),
                    f"{sub_fp}.repeat",
                    min_val=1,
                )
                sp_seed = _as_int(
                    inherit_suite_value(sp_map, "seed", seed), f"{sub_fp}.seed"
                )
                sp_timeout = _as_float(
                    inherit_suite_value(sp_map, "request_timeout", default_timeout),
                    f"{sub_fp}.request_timeout",
                    strictly_positive=True,
                )
                sp_override = _normalize_override(
                    sp_map.get("override_payload", default_override),
                    f"{sub_fp}.override_payload",
                )
                opts = {
                    k: v
                    for k, v in sp_map.items()
                    if k
                    not in {
                        "name",
                        "groups",
                        "group",
                        "repeat",
                        "seed",
                        "request_timeout",
                        "override_payload",
                    }
                }
                sp_specs.append(
                    SpecialtyWorkloadSpec(
                        name=sp_name,
                        groups=resolved_groups,
                        options=opts,
                        repeat=sp_repeat,
                        override_payload=sp_override,
                        seed=sp_seed,
                        request_timeout=sp_timeout,
                    )
                )
            else:
                raise SuiteConfigError(
                    f"{fp}: correctness entry must define 'dataset', 'logits', 'badcases', or 'specialty'"
                )

    if (
        not perf_specs
        and not ds_specs
        and not lg_specs
        and not bc_specs
        and not sp_specs
    ):
        raise SuiteConfigError(
            "suite config must define at least one 'performance' or 'correctness' workload"
        )

    return SuiteConfig(
        config_path=resolved_cfg,
        model=model,
        seed=seed,
        repeat=repeat,
        service_version=service_version,
        revision=revision,
        performance=perf_specs,
        correctness_datasets=ds_specs,
        correctness_logits=lg_specs,
        correctness_badcases=bc_specs,
        correctness_specialty=sp_specs,
    )


def _sanitized_effective_config(
    suite: SuiteConfig,
    *,
    label: str,
    base_url: str,
    revision: Mapping[str, Any],
) -> Dict[str, Any]:
    """Build sanitized effective config.yaml snapshot (no secrets or raw prompts)."""
    perf_list = []
    for p in suite.performance:
        perf_list.append(
            {
                "name": p.name,
                "dataset": p.dataset,
                "payload_path": p.payload_path,
                "has_inline_prompt": p.prompt is not None,
                "input_len": p.input_len,
                "output_len": p.output_len,
                "random_range_ratio": p.random_range_ratio,
                "cache_ratio": p.cache_ratio,
                "num_requests": p.num_requests,
                "num_warmup_requests": p.num_warmup_requests,
                "disable_warmup": p.disable_warmup,
                "disable_flush_cache": p.disable_flush_cache,
                "concurrency": p.max_concurrency,
                "qps": p.qps,
                "burstiness": p.burstiness,
                "repeat": p.repeat,
                "seed": p.seed,
                "goodput": p.goodput,
                "override_params": sanitize_sampling_params(p.override_payload),
            }
        )
    corr_list: List[Dict[str, Any]] = []
    for d in suite.correctness_datasets:
        corr_list.append(
            {
                "name": d.name,
                "dataset": d.dataset,
                "dataset_path": d.dataset_path,
                "num_shots": d.num_shots,
                "num_questions": d.num_questions,
                "repeat": d.repeat,
                "max_concurrency": d.max_concurrency,
                "seed": d.seed,
                "override_params": sanitize_sampling_params(d.override_payload),
            }
        )
    for lg in suite.correctness_logits:
        corr_list.append(
            {
                "logits": {
                    "name": lg.name,
                    "has_inline_prompt": lg.prompt is not None,
                    "payload_path": lg.payload_path,
                    "probe_suite": lg.probe_suite,
                    "input_len": lg.input_len,
                    "max_tokens": lg.max_tokens,
                    "top_k": lg.top_logprobs,
                    "rtol": lg.rtol,
                    "atol": lg.atol,
                    "prob_atol": lg.prob_atol,
                    "kl_tol": lg.kl_tol,
                    "strict_rank": lg.strict_rank,
                    "seed": lg.seed,
                    "ref_file": lg.ref_file,
                    "teacher_forcing": lg.teacher_forcing,
                    "override_params": sanitize_sampling_params(lg.override_payload),
                }
            }
        )

    for bc in suite.correctness_badcases:
        corr_list.append(
            {
                "badcases": {
                    "name": bc.name,
                    "path": bc.path,
                    "case_ids": bc.case_ids,
                    "tags": bc.tags,
                    "required_priorities": bc.required_priorities,
                    "required_case_ids": bc.required_case_ids,
                    "repeat": bc.repeat,
                    "attempts": bc.attempts,
                    "max_concurrency": bc.max_concurrency,
                    "override_params": sanitize_sampling_params(bc.override_payload),
                }
            }
        )
    for sp in suite.correctness_specialty:
        corr_list.append(
            {
                "specialty": {
                    "name": sp.name,
                    "groups": list(sp.groups),
                    "repeat": sp.repeat,
                    "seed": sp.seed,
                    "override_params": sanitize_sampling_params(sp.override_payload),
                }
            }
        )

    return {
        "aib_version": __version__,
        "label": label,
        "base_url": sanitize_url(base_url),
        "model": suite.model,
        "seed": suite.seed,
        "repeat": suite.repeat,
        "revision": dict(revision),
        "performance": perf_list,
        "correctness": corr_list,
    }


def _probe_revision_best_effort(
    base_url: str,
    api_key: str | None,
    suite_revision: Mapping[str, Any],
    service_version: str | None,
) -> Dict[str, Any]:
    from ai_infra_bench.monitor.telemetry import probe_service_info

    rev: Dict[str, Any] = {
        "service_version": service_version or suite_revision.get("service_version"),
        "engine": suite_revision.get("engine"),
        "hardware": suite_revision.get("hardware"),
        "quantization": suite_revision.get("quantization"),
        "parallel": (
            dict(suite_revision.get("parallel") or {})
            if isinstance(suite_revision.get("parallel"), Mapping)
            else {}
        ),
        "server_args": {},
    }
    try:
        info = probe_service_info(base_url, api_key=api_key, timeout=1.0)
    except Exception:
        return rev

    if info.get("reachable"):
        if not rev["service_version"] and info.get("version"):
            rev["service_version"] = str(info["version"])
        if not rev["engine"] and info.get("engine"):
            rev["engine"] = str(info["engine"])
        if not rev["quantization"] and info.get("quantization"):
            rev["quantization"] = str(info["quantization"])
        for pkey in ("tp_size", "dp_size", "ep_size"):
            if info.get(pkey) is not None and pkey not in rev["parallel"]:
                rev["parallel"][pkey] = info[pkey]
        if isinstance(info.get("server_args"), Mapping):
            rev["server_args"] = sanitize_sampling_params(info["server_args"])
    return rev


def _error_record(
    *,
    kind: str,
    label: str,
    model: str | None,
    revision: Mapping[str, Any],
    workload: Mapping[str, Any],
    round_index: int,
    error_message: str,
) -> Dict[str, Any]:
    from ai_infra_bench.result import SCHEMA_VERSION, _utc_now_iso, sanitize_json_value

    return sanitize_json_value(
        {
            "schema_version": SCHEMA_VERSION,
            "aib_version": __version__,
            "service_version": revision.get("service_version"),
            "timestamp": _utc_now_iso(),
            "label": label,
            "kind": kind,
            "model": model,
            "revision": dict(revision),
            "workload": dict(workload),
            "round": round_index,
            "status": "error",
            "passed": None,
            "summary": {"error": error_message},
            "metrics": {},
            "legacy": False,
        }
    )


async def execute_suite(
    suite: SuiteConfig,
    *,
    base_url: str,
    label: str,
    output_dir: Path,
    api_key: str = "JustKeepMe",
    overwrite: bool = False,
    probe_server: bool = True,
) -> int:
    """Run all workloads in a validated SuiteConfig and persist structured results."""
    import yaml

    from ai_infra_bench.performance.bench import (
        BenchRoundResult,
        execute_benchmark_rounds,
    )
    from ai_infra_bench.performance.bench_utils import parse_goodput, set_seed
    from ai_infra_bench.result import (
        append_result_record,
        build_badcase_result_record,
        build_eval_dataset_result_records,
        build_eval_logits_result_record,
        build_performance_result_record,
        build_specialty_result_record,
    )

    normalized_url = sanitize_url(base_url)
    existing_artifacts = [
        p
        for p in (
            output_dir / "config.yaml",
            output_dir / "performance.jsonl",
            output_dir / "correctness.jsonl",
        )
        if p.exists()
    ]
    if existing_artifacts and not overwrite:
        raise SuiteConfigError(
            f"output directory already contains results ({output_dir}); "
            "choose a new --label or pass --overwrite to replace them"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    if overwrite:
        for p in existing_artifacts:
            p.unlink(missing_ok=True)

    revision = (
        _probe_revision_best_effort(
            normalized_url, api_key, suite.revision, suite.service_version
        )
        if probe_server
        else {
            "service_version": suite.service_version
            or suite.revision.get("service_version"),
            "engine": suite.revision.get("engine"),
            "hardware": suite.revision.get("hardware"),
            "quantization": suite.revision.get("quantization"),
            "parallel": dict(suite.revision.get("parallel") or {}),
            "server_args": {},
        }
    )

    eff_config = _sanitized_effective_config(
        suite, label=label, base_url=normalized_url, revision=revision
    )
    (output_dir / "config.yaml").write_text(
        yaml.safe_dump(eff_config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    perf_jsonl = output_dir / "performance.jsonl"
    corr_jsonl = output_dir / "correctness.jsonl"

    had_error = False
    had_rule_fail = False

    # 1. Execute performance workloads
    for p_spec in suite.performance:
        set_seed(p_spec.seed)
        goodput_thresholds = parse_goodput(p_spec.goodput)
        ns = Namespace(
            base_url=normalized_url,
            api_key=api_key,
            model=suite.model,
            seed=p_spec.seed,
            override_payload=p_spec.override_payload,
            dump_path=None,
            dump_content="all",
            dump_finish_reason_length=False,
            metric_path=None,
            result_path=str(perf_jsonl),
            report_to=None,
            label=label,
            service_version=revision.get("service_version"),
            goodput=p_spec.goodput,
            num_requests=p_spec.num_requests,
            num_warmup_requests=p_spec.num_warmup_requests,
            filter_constrained_grammar_requests=False,
            max_concurrency=list(p_spec.max_concurrency),
            qps=list(p_spec.qps) if p_spec.qps is not None else None,
            request_rate=p_spec.request_rate,
            burstiness=p_spec.burstiness,
            request_timeout=p_spec.request_timeout,
            prompt=p_spec.prompt,
            payload_path=p_spec.payload_path,
            payload_regex_path=p_spec.payload_path,
            dataset=p_spec.dataset,
            input_len=p_spec.input_len,
            output_len=p_spec.output_len,
            random_range_ratio=p_spec.random_range_ratio,
            cache_ratio=p_spec.cache_ratio,
            tokenizer=p_spec.tokenizer,
            repeat=p_spec.repeat,
            with_ts=False,
            debug=False,
            disable_flush_cache=p_spec.disable_flush_cache,
            disable_warmup=p_spec.disable_warmup,
        )

        async def _on_perf_round(
            round_res: BenchRoundResult,
            _ctx: Any,
            _ns: Namespace = ns,
            _spec: PerfWorkloadSpec = p_spec,
            _gp: Dict[str, float] = goodput_thresholds,
        ) -> None:
            nonlocal had_error
            rec = build_performance_result_record(
                outputs=round_res.outputs,
                duration_s=round_res.duration_s,
                args=_ns,
                max_concurrency=round_res.max_concurrency,
                request_rate=round_res.request_rate,
                round_index=round_res.round_index,
                peak_concurrency=round_res.peak_concurrency,
                goodput_thresholds=_gp,
                warmup_info=round_res.warmup_info,
                flush_cache_info=round_res.flush_cache_info,
                workload_name=_spec.name,
                revision=revision,
            )
            append_result_record(perf_jsonl, rec)
            if round_res.status == "error":
                had_error = True

        try:
            rounds = await execute_benchmark_rounds(ns, after_round=_on_perf_round)
            if not rounds:
                had_error = True
                append_result_record(
                    perf_jsonl,
                    _error_record(
                        kind="performance",
                        label=label,
                        model=suite.model,
                        revision=revision,
                        workload={"name": p_spec.name, "dataset": p_spec.dataset},
                        round_index=1,
                        error_message="no requests executed",
                    ),
                )
        except Exception as exc:
            had_error = True
            logger.error("Performance workload %s failed: %s", p_spec.name, exc)
            append_result_record(
                perf_jsonl,
                _error_record(
                    kind="performance",
                    label=label,
                    model=suite.model,
                    revision=revision,
                    workload={"name": p_spec.name, "dataset": p_spec.dataset},
                    round_index=1,
                    error_message=f"{type(exc).__name__}: {exc}",
                ),
            )

    # 2. Execute dataset correctness workloads
    for ds_spec in suite.correctness_datasets:
        from ai_infra_bench.correctness.eval_dataset.base import EvalRuntime

        ds_ns = Namespace(
            base_url=normalized_url,
            api_key=api_key,
            model=suite.model,
            override_payload=ds_spec.override_payload,
            max_concurrency=ds_spec.max_concurrency,
            repeat=ds_spec.repeat,
            evals=[ds_spec.dataset],
            config=ds_spec.config,
            dataset_path=ds_spec.dataset_path,
            num_shots=ds_spec.num_shots,
            num_questions=ds_spec.num_questions,
            seed=ds_spec.seed,
            label=label,
            service_version=revision.get("service_version"),
            metric_path=None,
            result_path=str(corr_jsonl),
            report_to=None,
        )
        try:
            runtime = EvalRuntime(ds_ns)
            rc = await runtime.run()
            recs = build_eval_dataset_result_records(
                getattr(runtime, "recorded_runs", []),
                ds_ns,
                revision=revision,
                workload_name=ds_spec.name,
            )
            if recs:
                for rec in recs:
                    append_result_record(corr_jsonl, rec)
            if rc != 0:
                had_error = True
                if not recs:
                    append_result_record(
                        corr_jsonl,
                        _error_record(
                            kind="eval_dataset",
                            label=label,
                            model=suite.model,
                            revision=revision,
                            workload={"name": ds_spec.name, "dataset": ds_spec.dataset},
                            round_index=1,
                            error_message="dataset evaluation returned error status",
                        ),
                    )
        except Exception as exc:
            had_error = True
            logger.error("Dataset workload %s failed: %s", ds_spec.name, exc)
            append_result_record(
                corr_jsonl,
                _error_record(
                    kind="eval_dataset",
                    label=label,
                    model=suite.model,
                    revision=revision,
                    workload={"name": ds_spec.name, "dataset": ds_spec.dataset},
                    round_index=1,
                    error_message=f"{type(exc).__name__}: {exc}",
                ),
            )

    # 3. Execute logits correctness workloads
    for lg_spec in suite.correctness_logits:
        from ai_infra_bench.correctness import logits

        lg_ns = Namespace(
            base_urls=[normalized_url],
            api_key=api_key,
            api_keys=None,
            model=suite.model,
            models=None,
            override_payload=lg_spec.override_payload,
            prompt=lg_spec.prompt,
            raw_prompt=lg_spec.raw_prompt,
            payload_path=lg_spec.payload_path,
            probe_suite=lg_spec.probe_suite,
            input_len=lg_spec.input_len,
            num_prompts=lg_spec.num_prompts,
            max_tokens=lg_spec.max_tokens,
            top_logprobs=lg_spec.top_logprobs,
            rtol=lg_spec.rtol,
            atol=lg_spec.atol,
            prob_atol=lg_spec.prob_atol,
            kl_tol=lg_spec.kl_tol,
            strict_rank=lg_spec.strict_rank,
            seed=lg_spec.seed,
            ref_file=lg_spec.ref_file,
            save_ref=lg_spec.save_ref,
            teacher_forcing=lg_spec.teacher_forcing,
            completion=lg_spec.completion,
            enable_thinking=lg_spec.enable_thinking,
            disable_thinking=lg_spec.disable_thinking,
            check_cache_consistency=False,
            check_batch_invariance=False,
            no_flush_cache=False,
            batch_size=4,
            only_diff=False,
            show_all=False,
            no_color=True,
            verbose=False,
            metric_path=None,
            result_path=str(corr_jsonl),
            label=label,
            service_version=revision.get("service_version"),
            report_to=None,
        )
        try:
            executions = await logits._execute_cases(lg_ns)
            if lg_spec.ref_file:
                if len(executions) == 1:
                    ex0 = executions[0]
                    comp = logits.compare_results(
                        ex0.results[0],
                        ex0.results[1],
                        lg_spec.rtol,
                        lg_spec.atol,
                        ex0.compare_top_logprobs,
                        prob_atol=lg_spec.prob_atol,
                        kl_tol=lg_spec.kl_tol,
                        strict_rank=lg_spec.strict_rank,
                    )
                    ser = [
                        logits.serialize_comparison(
                            comp, rtol=lg_spec.rtol, atol=lg_spec.atol
                        )
                    ]
                    lg_passed = comp.passed
                else:
                    case_comps = [
                        (
                            ex.name,
                            logits.compare_results(
                                ex.results[0],
                                ex.results[1],
                                lg_spec.rtol,
                                lg_spec.atol,
                                ex.compare_top_logprobs,
                                prob_atol=lg_spec.prob_atol,
                                kl_tol=lg_spec.kl_tol,
                                strict_rank=lg_spec.strict_rank,
                            ),
                        )
                        for ex in executions
                    ]
                    ser = [
                        logits.serialize_suite_comparison(
                            case_comps, rtol=lg_spec.rtol, atol=lg_spec.atol
                        )
                    ]
                    lg_passed = all(c.passed for _, c in case_comps)
                if not lg_passed:
                    had_rule_fail = True
                rec = build_eval_logits_result_record(
                    args=lg_ns,
                    executions=executions,
                    comparisons=ser,
                    passed=lg_passed,
                    status="ok",
                    reference_mode="ref_file",
                    model=suite.model,
                    label=label,
                    workload_name=lg_spec.name,
                    revision=revision,
                )
            else:
                # Capture structured token logprobs for offline comparison AND save a golden ref.
                ref_out = (
                    Path(lg_spec.save_ref)
                    if lg_spec.save_ref
                    else output_dir / f"logits_ref_{lg_spec.name}.json"
                )
                logits.save_reference_suite(
                    ref_out, [(ex.results[0], ex.payload) for ex in executions]
                )
                rec = build_eval_logits_result_record(
                    args=lg_ns,
                    executions=executions,
                    comparisons=None,
                    passed=None,
                    status="ok",
                    reference_mode="capture",
                    model=suite.model,
                    label=label,
                    workload_name=lg_spec.name,
                    revision=revision,
                    include_captured_tokens=True,
                )
            append_result_record(corr_jsonl, rec)
        except Exception as exc:
            had_error = True
            logger.error("Logits workload %s failed: %s", lg_spec.name, exc)
            append_result_record(
                corr_jsonl,
                _error_record(
                    kind="eval_logits",
                    label=label,
                    model=suite.model,
                    revision=revision,
                    workload={"name": lg_spec.name},
                    round_index=1,
                    error_message=f"{type(exc).__name__}: {exc}",
                ),
            )

    # 4. Execute badcase correctness workloads
    for bc_idx, bc_spec in enumerate(suite.correctness_badcases, start=1):
        from ai_infra_bench.badcase.runner import execute_badcases

        safe_bc_name = (
            "".join(
                ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in bc_spec.name
            ).strip("_")
            or f"bc_{bc_idx}"
        )
        bc_details_dir = output_dir / "details" / f"badcase_{bc_idx}_{safe_bc_name}"
        try:
            for r_idx in range(1, bc_spec.repeat + 1):
                bc_out = await execute_badcases(
                    bc_spec.validated_suite,
                    base_url=normalized_url,
                    api_key=api_key,
                    model=suite.model,
                    details_dir=bc_details_dir,
                    round_index=r_idx,
                    rounds=bc_spec.repeat,
                    max_concurrency=bc_spec.max_concurrency,
                    allow_custom_checker=bc_spec.allow_custom_checker,
                    attempts_override=bc_spec.attempts,
                    override_payload=bc_spec.override_payload,
                )
                # Normalize details/expected paths relative to output_dir (parent of correctness.jsonl).
                rel_base = f"details/{bc_details_dir.name}"
                bc_out["details_path"] = f"{rel_base}/cases.jsonl"
                bc_out["expected_path"] = f"{rel_base}/expected.json"
                rec = build_badcase_result_record(
                    badcase_outcome=bc_out,
                    workload_name=bc_spec.name,
                    model=suite.model,
                    label=label,
                    max_concurrency=bc_spec.max_concurrency,
                    required_priorities=bc_spec.required_priorities,
                    required_case_ids=bc_spec.required_case_ids,
                    revision=revision,
                )
                append_result_record(corr_jsonl, rec)
                if bc_out.get("status") != "ok":
                    had_error = True
                if (
                    bc_out.get("passed") is False
                    or bc_out.get("required_passed") is False
                ):
                    had_rule_fail = True
                elif bc_out.get("passed") is None and (
                    bc_spec.required_priorities or bc_spec.required_case_ids
                ):
                    had_error = True
        except Exception as exc:
            had_error = True
            logger.error("Badcase workload %s failed: %s", bc_spec.name, exc)
            append_result_record(
                corr_jsonl,
                _error_record(
                    kind="badcase",
                    label=label,
                    model=suite.model,
                    revision=revision,
                    workload={"name": bc_spec.name},
                    round_index=1,
                    error_message=f"{type(exc).__name__}: {exc}",
                ),
            )

    if had_error:
        return 2
    for sp_idx, sp_spec in enumerate(suite.correctness_specialty, start=1):
        from ai_infra_bench.specialty.runner import (
            SpecialtyRunConfig,
            compute_specialty_exit_code,
            execute_specialty_suite,
        )

        safe_sp_name = (
            "".join(
                ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in sp_spec.name
            ).strip("_")
            or f"sp_{sp_idx}"
        )
        sp_details_dir = output_dir / "details" / f"specialty_{sp_idx}_{safe_sp_name}"
        try:
            for r_idx in range(1, sp_spec.repeat + 1):
                sp_cfg = SpecialtyRunConfig(
                    groups=sp_spec.groups,
                    base_url=normalized_url,
                    api_key=api_key,
                    model=suite.model,
                    override_payload=sp_spec.override_payload,
                    seed=sp_spec.seed,
                    request_timeout_s=sp_spec.request_timeout,
                    **sp_spec.options,
                )
                sp_out = await execute_specialty_suite(
                    sp_cfg,
                    details_dir=sp_details_dir,
                )
                rel_base = f"details/{sp_details_dir.name}"
                sp_out["details_path"] = f"{rel_base}/cases.jsonl"
                sp_out["expected_path"] = f"{rel_base}/expected.json"
                rec = build_specialty_result_record(
                    specialty_outcome=sp_out,
                    workload_name=sp_spec.name,
                    model=suite.model,
                    label=label,
                    round_num=r_idx,
                    revision=revision,
                )
                append_result_record(corr_jsonl, rec)
                rc_sp = compute_specialty_exit_code(sp_out)
                if rc_sp == 2 or sp_out.get("status") != "ok":
                    had_error = True
                elif rc_sp == 1 or sp_out.get("passed") is False:
                    had_rule_fail = True
        except Exception as exc:
            had_error = True
            logger.error("Specialty workload %s failed: %s", sp_spec.name, exc)
            append_result_record(
                corr_jsonl,
                _error_record(
                    kind="specialty",
                    label=label,
                    model=suite.model,
                    revision=revision,
                    workload={"name": sp_spec.name, "groups": list(sp_spec.groups)},
                    round_index=1,
                    error_message=f"{type(exc).__name__}: {exc}",
                ),
            )

    if had_error:
        return 2
    if had_rule_fail:
        return 1
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="aib run",
        description="Run a reproducible YAML performance and correctness suite against one service version.",
    )
    parser.add_argument(
        "config",
        type=Path,
        help="Path to the YAML suite configuration file",
    )
    parser.add_argument(
        "--base-url",
        required=True,
        type=sanitize_url,
        help="Target OpenAI-compatible inference service base URL",
    )
    parser.add_argument(
        "--label",
        required=True,
        help="Label identifying this run (outputs saved under results/<label>/)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model name overriding the suite YAML model",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", "JustKeepMe"),
        help="Bearer token (default: OPENAI_API_KEY or JustKeepMe; never saved to disk)",
    )
    parser.add_argument(
        "--service-version",
        type=str,
        default=None,
        help="Optional service version tag stored in result metadata",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Parent directory for labeled outputs (default: results)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Explicit output directory (overrides --results-dir/<label>)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing results in the target output directory instead of failing",
    )
    parser.add_argument(
        "--no-probe",
        action="store_true",
        help="Skip best-effort /get_server_info and /version metadata probing",
    )
    parser.add_argument(
        "--report-to",
        default=os.environ.get("AIB_REPORT_URL"),
        help="Optional AIB Studio URL to upload the completed E2E suite results ($AIB_REPORT_URL)",
    )
    parser.add_argument(
        "--studio-token",
        default=None,
        help="Optional Studio auth token (defaults to $AIB_STUDIO_TOKEN / $AIB_STUDIO_EXEC_TOKEN)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        args = parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    try:
        suite = load_and_validate_suite(
            args.config,
            model_override=args.model,
            service_version_override=args.service_version,
        )
    except SuiteConfigError as exc:
        print(f"ERROR: invalid suite config: {exc}", file=sys.stderr)
        return 2

    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else args.results_dir / args.label
    )

    try:
        rc = asyncio.run(
            execute_suite(
                suite,
                base_url=args.base_url,
                label=args.label,
                output_dir=output_dir,
                api_key=args.api_key,
                overwrite=args.overwrite,
                probe_server=not args.no_probe,
            )
        )
    except SuiteConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: suite execution failed: {exc}", file=sys.stderr)
        logger.debug("Suite execution failed", exc_info=True)
        return 2

    print(f"Suite results written to {output_dir}", file=sys.stderr)
    if args.report_to:
        try:
            from ai_infra_bench.monitor.ingest import upload_result_dir_to_studio

            uploaded = upload_result_dir_to_studio(
                output_dir,
                args.report_to,
                base_url=args.base_url,
                model=suite.model,
                revision=args.service_version or suite.service_version or args.label,
                session_name=args.label,
                token=args.studio_token,
            )
            if uploaded and uploaded.get("session_id"):
                print(
                    f"Uploaded suite to Studio ({args.report_to}): "
                    f"session_id={uploaded['session_id']} job_id={uploaded.get('job_id')}",
                    file=sys.stderr,
                )
        except Exception as exc:
            logger.warning("Failed to upload suite results to Studio: %s", exc)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
