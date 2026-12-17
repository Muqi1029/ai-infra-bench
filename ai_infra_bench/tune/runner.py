"""Inference service configuration search runner (``aib tune``, Task A11).

Supports explicit deployed endpoints and enumerable ``parameter_grid`` spaces
with local launcher isolation, ``--dry-run`` preview, effective config
verification, serial candidate evaluation, fixed-baseline correctness gating via
``ai_infra_bench.compare``, SLO constraint gating via ``ai_infra_bench.slo``,
request/time/concurrency budgets, and checkpoint/resume.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import itertools
import json
import logging
import math
import os
import re
import shlex
import signal
import socket
import statistics
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ai_infra_bench.monitor.sanitize import (
    redact_log_text,
    redact_secrets,
    sanitize_json_value,
)
from ai_infra_bench.utils.req import api_url, sanitize_sampling_params, sanitize_url

logger = logging.getLogger(__name__)

TUNE_SCHEMA_VERSION = 1

_VALID_MODES = frozenset({"same_load", "capacity"})
_VALID_OPERATORS = frozenset({"<", "<=", ">", ">=", "=="})
_DEFAULT_TIE_BREAK_ORDER: tuple[str, ...] = (
    "p99_ttft_ms",
    "p99_tpot_ms",
    "p99_latency_ms",
    "tp_size",
    "max_running_requests",
    "config_id",
)

_CONSTRAINT_METRIC_ALIASES: dict[str, tuple[str, str]] = {
    "max_p99_ttft_ms": ("p99_ttft_ms", "<="),
    "max_p95_ttft_ms": ("p95_ttft_ms", "<="),
    "max_p50_ttft_ms": ("p50_ttft_ms", "<="),
    "max_mean_ttft_ms": ("mean_ttft_ms", "<="),
    "max_p99_tpot_ms": ("p99_tpot_ms", "<="),
    "max_p95_tpot_ms": ("p95_tpot_ms", "<="),
    "max_p50_tpot_ms": ("p50_tpot_ms", "<="),
    "max_mean_tpot_ms": ("mean_tpot_ms", "<="),
    "max_p99_itl_ms": ("p99_itl_ms", "<="),
    "max_p95_itl_ms": ("p95_itl_ms", "<="),
    "max_p99_latency_ms": ("p99_latency_ms", "<="),
    "max_p95_latency_ms": ("p95_latency_ms", "<="),
    "max_p50_latency_ms": ("p50_latency_ms", "<="),
    "max_mean_latency_ms": ("mean_latency_ms", "<="),
    "min_success_rate": ("success_rate", ">="),
    "min_output_throughput": ("output_throughput", ">="),
    "min_request_throughput": ("request_throughput", ">="),
    "max_failed_requests": ("failed_requests", "<="),
}

_HIGHER_IS_BETTER_KEYS = frozenset(
    {
        "request_goodput_rps",
        "median_goodput_rps",
        "request_throughput",
        "request_throughput_rps",
        "output_throughput",
        "output_throughput_tps",
        "input_throughput",
        "input_throughput_tps",
        "total_token_throughput",
        "total_token_throughput_tps",
        "success_rate",
        "accuracy",
        "global_cache_ratio",
    }
)

_POSITIVE_INT_PARAMS = frozenset(
    {
        "tp_size",
        "dp_size",
        "pp_size",
        "ep_size",
        "chunked_prefill_size",
        "max_running_requests",
        "max_total_tokens",
        "cuda_graph_max_bs",
    }
)
_BOOL_PARAMS = frozenset(
    {
        "enable_cuda_graph",
        "disable_cuda_graph",
        "disable_radix_cache",
        "enable_dp_attention",
    }
)


class TuneConfigError(ValueError):
    """Raised when a tune configuration or checkpoint fails validation."""


@dataclass(frozen=True)
class LauncherSpec:
    cmd: List[str]
    host: str = "127.0.0.1"
    port: int | None = None
    base_url_template: str = "http://{host}:{port}"
    health_paths: List[str] = field(
        default_factory=lambda: ["/health", "/v1/models", "/get_server_info"]
    )
    startup_timeout_s: float = 30.0
    ready_interval_s: float = 0.2
    shutdown_timeout_s: float = 5.0
    env: Dict[str, str] = field(default_factory=dict)
    cwd: str | None = None


@dataclass(frozen=True)
class TuneCandidateSpec:
    candidate_id: str
    params: Dict[str, Any] = field(default_factory=dict)
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None
    expected_server_args: Dict[str, Any] = field(default_factory=dict)
    declared_metadata: Dict[str, Any] | None = None
    verify_config: bool | None = None
    is_baseline: bool = False
    source: str = "endpoint"


@dataclass(frozen=True)
class PlannedCandidate:
    candidate: TuneCandidateSpec
    status: str  # "scheduled" | "skipped"
    skip_reason: str | None = None  # "duplicate" | "invalid" | "over_budget"
    skip_detail: str | None = None
    duplicate_of: str | None = None
    estimated_requests: int = 0


@dataclass(frozen=True)
class BudgetSpec:
    max_candidates: int | None = None
    max_requests: int | None = None
    max_seconds: float | None = None
    max_concurrency: int | None = None


@dataclass(frozen=True)
class ConstraintsSpec:
    slo_conditions: List[Dict[str, Any]] = field(default_factory=list)
    max_failure_rate: float | None = None
    max_accuracy_drop_pp: float | None = None
    required_priorities: List[str] = field(default_factory=lambda: ["P0"])
    required_case_ids: List[str] = field(default_factory=list)
    fail_on_non_required_regression: bool = False


@dataclass
class TuneConfig:
    config_path: Path | None
    base_dir: Path | None
    model: str | None
    seed: int
    repeats: int
    mode: str
    verify_config: bool
    request_timeout: float
    output_dir: Path
    candidates: List[TuneCandidateSpec]
    launcher: LauncherSpec | None
    endpoint_template: str | None
    invalid_combinations: List[Dict[str, Any]]
    baseline: Dict[str, Any]
    performance: Dict[str, Any] | None
    slo: Dict[str, Any] | None
    correctness: List[Dict[str, Any]]
    goodput: List[str] | None
    constraints: ConstraintsSpec
    tie_break_order: List[str]
    budget: BudgetSpec
    raw_config_sanitized: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CandidateOutcome:
    candidate_id: str
    params: Dict[str, Any]
    base_url: str | None = None
    trial_dir: str | None = None
    status: str = "pending"  # "ok" | "error" | "incomplete"
    startup_error: str | None = None
    verification: Dict[str, Any] = field(default_factory=dict)
    operating_point: Dict[str, Any] | None = None
    slo_result: Dict[str, Any] | None = None
    perf_records: List[Dict[str, Any]] = field(default_factory=list)
    corr_records: List[Dict[str, Any]] = field(default_factory=list)
    requests_used: int = 0
    duration_s: float = 0.0
    expected_repeats: int = 1


@dataclass
class TuneResult:
    schema_version: int
    mode: str
    status: str  # "ok" | "incomplete"
    passed: bool | None
    exit_code: int
    is_partial: bool
    recommended: Dict[str, Any] | None
    feasible_ranked: List[Dict[str, Any]]
    eliminated: List[Dict[str, Any]]
    unverified_candidates: List[Dict[str, Any]]
    incomplete_reasons: List[str]
    budget: Dict[str, Any]
    repro_command: str | None
    output_dir: str
    checkpoint_path: str | None
    config_digest: str
    timestamp: str


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _as_int(value: Any, field_path: str, *, min_val: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TuneConfigError(f"{field_path} must be an integer, got {value!r}")
    if min_val is not None and value < min_val:
        raise TuneConfigError(f"{field_path} must be >= {min_val}, got {value}")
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
        raise TuneConfigError(f"{field_path} must be a number, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise TuneConfigError(f"{field_path} must be finite, got {value!r}")
    if strictly_positive and num <= 0.0:
        raise TuneConfigError(f"{field_path} must be > 0, got {num}")
    if min_val is not None and num < min_val:
        raise TuneConfigError(f"{field_path} must be >= {min_val}, got {num}")
    if max_val is not None and num > max_val:
        raise TuneConfigError(f"{field_path} must be <= {max_val}, got {num}")
    return num


def _normalize_goodput_list(raw: Any, field_path: str) -> List[str] | None:
    if raw is None:
        return None
    items: List[str] = []
    if isinstance(raw, Mapping):
        for k, v in sorted(raw.items()):
            items.append(f"{str(k).strip().lower()}:{v}")
    elif isinstance(raw, str):
        items = [tok.strip() for tok in raw.split() if tok.strip()]
    elif isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        items = [str(x).strip() for x in raw if str(x).strip()]
    else:
        raise TuneConfigError(
            f"{field_path} must be a mapping, list of METRIC:MS, or string"
        )
    if not items:
        return None
    valid_keys = {"ttft", "tpot", "itl", "e2el", "latency"}
    for item in items:
        if ":" not in item:
            raise TuneConfigError(f"{field_path}: expected METRIC:MS, got {item!r}")
        metric_name, raw_val = item.split(":", 1)
        mkey = metric_name.strip().lower()
        if mkey not in valid_keys:
            raise TuneConfigError(
                f"{field_path}: unsupported goodput metric {metric_name!r}"
            )
        _as_float(float(raw_val), f"{field_path}.{mkey}", strictly_positive=True)
    return items


def _goodput_list_to_dict(items: Sequence[str] | None) -> Dict[str, float] | None:
    if not items:
        return None
    out: Dict[str, float] = {}
    for item in items:
        k, v = item.split(":", 1)
        norm_k = "e2el" if k.strip().lower() == "latency" else k.strip().lower()
        out[norm_k] = float(v)
    return dict(sorted(out.items())) if out else None


def _resolve_local_path(
    raw_path: str, base_dir: Path | None, field_path: str, *, must_exist: bool = True
) -> str:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise TuneConfigError(f"{field_path} must be a non-empty path string")
    p = Path(raw_path).expanduser()
    if p.is_absolute():
        resolved = p.resolve()
    elif base_dir is not None:
        resolved = (base_dir / p).resolve()
    else:
        resolved = p.resolve()
    if must_exist and not resolved.exists():
        raise TuneConfigError(
            f"{field_path}: local path not found: {resolved} (from {raw_path!r})"
        )
    return str(resolved)


def _slug_candidate_id(idx: int, params: Mapping[str, Any]) -> str:
    if not params:
        return f"cand_{idx:03d}"
    parts: List[str] = []
    for k in sorted(params):
        v = params[k]
        short_k = re.sub(r"[^a-zA-Z0-9]+", "", str(k))[:10]
        if isinstance(v, bool):
            short_v = "1" if v else "0"
        else:
            short_v = re.sub(r"[^a-zA-Z0-9._-]+", "", str(v))[:12]
        parts.append(f"{short_k}{short_v}")
    body = "_".join(parts)[:40].rstrip("_")
    return f"c{idx:02d}_{body}" if body else f"cand_{idx:03d}"


def _parse_launcher(
    raw_doc: Mapping[str, Any], base_dir: Path | None
) -> LauncherSpec | None:
    raw_launcher = raw_doc.get("launcher")
    raw_cmd = raw_doc.get("launcher_cmd")
    if raw_launcher is None and raw_cmd is None:
        return None
    if isinstance(raw_launcher, Mapping):
        cmd_val = raw_launcher.get("cmd") or raw_launcher.get("command") or raw_cmd
        host = str(raw_launcher.get("host") or "127.0.0.1")
        port = (
            _as_int(raw_launcher["port"], "launcher.port", min_val=1)
            if raw_launcher.get("port") is not None
            else None
        )
        base_url_tpl = str(raw_launcher.get("base_url") or "http://{host}:{port}")
        raw_health = raw_launcher.get("health_paths") or raw_launcher.get("health_path")
        if isinstance(raw_health, str):
            health_paths = [raw_health]
        elif isinstance(raw_health, Sequence) and not isinstance(
            raw_health, (bytes, bytearray)
        ):
            health_paths = [str(x) for x in raw_health if str(x).strip()]
        else:
            health_paths = ["/health", "/v1/models", "/get_server_info"]
        startup_timeout = _as_float(
            raw_launcher.get("startup_timeout_s", 30.0),
            "launcher.startup_timeout_s",
            strictly_positive=True,
        )
        ready_interval = _as_float(
            raw_launcher.get("ready_interval_s", 0.2),
            "launcher.ready_interval_s",
            strictly_positive=True,
        )
        shutdown_timeout = _as_float(
            raw_launcher.get("shutdown_timeout_s", 5.0),
            "launcher.shutdown_timeout_s",
            strictly_positive=True,
        )
        env = {
            str(k): str(v)
            for k, v in (raw_launcher.get("env") or {}).items()
            if isinstance(raw_launcher.get("env"), Mapping)
        }
        raw_cwd = raw_launcher.get("cwd")
        cwd = (
            _resolve_local_path(str(raw_cwd), base_dir, "launcher.cwd", must_exist=True)
            if raw_cwd is not None
            else None
        )
    else:
        cmd_val = raw_cmd
        host = "127.0.0.1"
        port = None
        base_url_tpl = "http://{host}:{port}"
        health_paths = ["/health", "/v1/models", "/get_server_info"]
        startup_timeout = 30.0
        ready_interval = 0.2
        shutdown_timeout = 5.0
        env = {}
        cwd = None

    if cmd_val is None:
        raise TuneConfigError("launcher requires 'cmd' / 'launcher_cmd'")
    if isinstance(cmd_val, str):
        cmd_list = shlex.split(cmd_val)
    elif isinstance(cmd_val, Sequence) and not isinstance(cmd_val, (bytes, bytearray)):
        cmd_list = [str(x) for x in cmd_val]
    else:
        raise TuneConfigError("launcher.cmd must be a string or list of argv tokens")
    if not cmd_list:
        raise TuneConfigError("launcher.cmd must not be empty")

    return LauncherSpec(
        cmd=cmd_list,
        host=host,
        port=port,
        base_url_template=base_url_tpl,
        health_paths=health_paths,
        startup_timeout_s=startup_timeout,
        ready_interval_s=ready_interval,
        shutdown_timeout_s=shutdown_timeout,
        env=env,
        cwd=cwd,
    )


def _parse_constraints(raw_doc: Mapping[str, Any]) -> ConstraintsSpec:
    raw_cons = raw_doc.get("constraints")
    raw_conds = raw_doc.get("conditions")
    if raw_cons is not None and not isinstance(raw_cons, Mapping):
        raise TuneConfigError("constraints must be a YAML mapping")
    if raw_conds is not None and not isinstance(raw_conds, list):
        raise TuneConfigError("conditions must be a YAML list")

    cons_map = dict(raw_cons or {})
    slo_conditions: List[Dict[str, Any]] = []

    def _add_cond(metric: Any, op: Any, val: Any, path: str) -> None:
        if not isinstance(metric, str) or not metric.strip():
            raise TuneConfigError(f"{path}.metric must be a non-empty string")
        m_name = metric.strip()
        if op not in _VALID_OPERATORS:
            raise TuneConfigError(
                f"{path}.operator must be one of {sorted(_VALID_OPERATORS)}, got {op!r}"
            )
        num_val = _as_float(val, f"{path}.value")
        slo_conditions.append({"metric": m_name, "operator": op, "value": num_val})

    for idx, item in enumerate(raw_conds or []):
        if not isinstance(item, Mapping):
            raise TuneConfigError(f"conditions[{idx}] must be a mapping")
        _add_cond(
            item.get("metric"),
            item.get("operator"),
            item.get("value"),
            f"conditions[{idx}]",
        )

    nested_conds = cons_map.get("slo_conditions") or cons_map.get("conditions") or []
    if not isinstance(nested_conds, list):
        raise TuneConfigError("constraints.slo_conditions must be a list")
    for idx, item in enumerate(nested_conds):
        if not isinstance(item, Mapping):
            raise TuneConfigError(
                f"constraints.slo_conditions[{idx}] must be a mapping"
            )
        _add_cond(
            item.get("metric"),
            item.get("operator"),
            item.get("value"),
            f"constraints.slo_conditions[{idx}]",
        )

    for alias_key, (metric_name, op) in _CONSTRAINT_METRIC_ALIASES.items():
        if cons_map.get(alias_key) is not None:
            _add_cond(
                metric_name,
                op,
                cons_map[alias_key],
                f"constraints.{alias_key}",
            )

    max_fail_rate: float | None = None
    if cons_map.get("max_failure_rate") is not None:
        max_fail_rate = _as_float(
            cons_map["max_failure_rate"],
            "constraints.max_failure_rate",
            min_val=0.0,
            max_val=1.0,
        )
        min_sr = round(1.0 - max_fail_rate, 9)
        if not any(
            c["metric"] == "success_rate" and c["operator"] in {">=", ">"}
            for c in slo_conditions
        ):
            slo_conditions.append(
                {"metric": "success_rate", "operator": ">=", "value": min_sr}
            )

    max_acc_drop: float | None = None
    if cons_map.get("max_accuracy_drop_pp") is not None:
        max_acc_drop = _as_float(
            cons_map["max_accuracy_drop_pp"],
            "constraints.max_accuracy_drop_pp",
            min_val=0.0,
        )

    raw_prios = cons_map.get("required_priorities", ["P0"])
    if isinstance(raw_prios, str):
        req_prios = [raw_prios.strip()] if raw_prios.strip() else []
    elif isinstance(raw_prios, Sequence) and not isinstance(
        raw_prios, (bytes, bytearray)
    ):
        req_prios = [str(x).strip() for x in raw_prios if str(x).strip()]
    else:
        raise TuneConfigError(
            "constraints.required_priorities must be a list of strings"
        )

    raw_cids = cons_map.get("required_case_ids", [])
    if isinstance(raw_cids, str):
        req_cids = [raw_cids.strip()] if raw_cids.strip() else []
    elif isinstance(raw_cids, Sequence) and not isinstance(
        raw_cids, (bytes, bytearray)
    ):
        req_cids = [str(x).strip() for x in raw_cids if str(x).strip()]
    else:
        raise TuneConfigError("constraints.required_case_ids must be a list of strings")

    fail_non_req = bool(cons_map.get("fail_on_non_required_regression", False))

    return ConstraintsSpec(
        slo_conditions=slo_conditions,
        max_failure_rate=max_fail_rate,
        max_accuracy_drop_pp=max_acc_drop,
        required_priorities=req_prios,
        required_case_ids=req_cids,
        fail_on_non_required_regression=fail_non_req,
    )


def _parse_candidates(
    raw_doc: Mapping[str, Any],
    *,
    default_model: str | None,
    default_verify: bool,
    endpoint_template: str | None,
) -> List[TuneCandidateSpec]:
    candidates: List[TuneCandidateSpec] = []
    raw_endpoints = raw_doc.get("endpoints")
    raw_cands = raw_doc.get("candidates")
    raw_grid = raw_doc.get("parameter_grid")
    fixed_params = dict(raw_doc.get("fixed_params") or raw_doc.get("base_params") or {})

    if raw_endpoints is not None:
        if not isinstance(raw_endpoints, list) or not raw_endpoints:
            raise TuneConfigError("endpoints must be a non-empty list")
        for idx, ep in enumerate(raw_endpoints, start=1):
            if not isinstance(ep, Mapping):
                raise TuneConfigError(f"endpoints[{idx - 1}] must be a mapping")
            raw_url = ep.get("base_url")
            if not isinstance(raw_url, str) or not raw_url.strip():
                raise TuneConfigError(
                    f"endpoints[{idx - 1}].base_url must be a non-empty string"
                )
            params = dict(fixed_params)
            ep_cfg = (
                ep.get("config") if ep.get("config") is not None else ep.get("params")
            )
            if ep_cfg is not None:
                if not isinstance(ep_cfg, Mapping):
                    raise TuneConfigError(
                        f"endpoints[{idx - 1}].config must be a mapping"
                    )
                params.update(dict(ep_cfg))
            exp_args = dict(ep.get("expected_server_args") or params)
            cid = str(ep.get("id") or ep.get("name") or _slug_candidate_id(idx, params))
            decl_meta = (
                dict(ep["declared_metadata"])
                if isinstance(ep.get("declared_metadata"), Mapping)
                else None
            )
            ep_verify = (
                bool(ep["verify_config"])
                if ep.get("verify_config") is not None
                else default_verify
            )
            candidates.append(
                TuneCandidateSpec(
                    candidate_id=cid,
                    params=params,
                    base_url=sanitize_url(raw_url),
                    api_key=(
                        str(ep["api_key"]) if ep.get("api_key") is not None else None
                    ),
                    model=(
                        str(ep["model"])
                        if ep.get("model") is not None
                        else default_model
                    ),
                    expected_server_args=exp_args,
                    declared_metadata=decl_meta,
                    verify_config=ep_verify,
                    is_baseline=bool(ep.get("baseline", False)),
                    source="endpoint",
                )
            )

    if raw_cands is not None:
        if not isinstance(raw_cands, list) or not raw_cands:
            raise TuneConfigError("candidates must be a non-empty list")
        for idx, item in enumerate(raw_cands, start=len(candidates) + 1):
            if not isinstance(item, Mapping):
                raise TuneConfigError(f"candidates[{idx - 1}] must be a mapping")
            raw_p = (
                item.get("params")
                if item.get("params") is not None
                else item.get("config")
            )
            if raw_p is None:
                raw_p = {
                    k: v
                    for k, v in item.items()
                    if k
                    not in {
                        "id",
                        "name",
                        "base_url",
                        "api_key",
                        "model",
                        "expected_server_args",
                        "declared_metadata",
                        "verify_config",
                        "baseline",
                    }
                }
            if not isinstance(raw_p, Mapping):
                raise TuneConfigError(f"candidates[{idx - 1}].params must be a mapping")
            params = {**fixed_params, **dict(raw_p)}
            raw_url = item.get("base_url")
            if raw_url is None and endpoint_template is not None:
                try:
                    raw_url = endpoint_template.format(**params)
                except KeyError:
                    raw_url = None
            cid = str(
                item.get("id") or item.get("name") or _slug_candidate_id(idx, params)
            )
            exp_args = dict(item.get("expected_server_args") or params)
            decl_meta = (
                dict(item["declared_metadata"])
                if isinstance(item.get("declared_metadata"), Mapping)
                else None
            )
            c_verify = (
                bool(item["verify_config"])
                if item.get("verify_config") is not None
                else default_verify
            )
            candidates.append(
                TuneCandidateSpec(
                    candidate_id=cid,
                    params=params,
                    base_url=sanitize_url(str(raw_url)) if raw_url else None,
                    api_key=(
                        str(item["api_key"])
                        if item.get("api_key") is not None
                        else None
                    ),
                    model=(
                        str(item["model"])
                        if item.get("model") is not None
                        else default_model
                    ),
                    expected_server_args=exp_args,
                    declared_metadata=decl_meta,
                    verify_config=c_verify,
                    is_baseline=bool(item.get("baseline", False)),
                    source="candidate",
                )
            )

    if raw_grid is not None:
        if not isinstance(raw_grid, Mapping) or not raw_grid:
            raise TuneConfigError("parameter_grid must be a non-empty mapping")
        keys = list(raw_grid.keys())
        value_lists: List[List[Any]] = []
        for k in keys:
            vals = raw_grid[k]
            if not isinstance(vals, Sequence) or isinstance(
                vals, (str, bytes, bytearray)
            ):
                raise TuneConfigError(f"parameter_grid.{k} must be a non-empty list")
            if not vals:
                raise TuneConfigError(f"parameter_grid.{k} must not be empty")
            value_lists.append(list(vals))
        for combo in itertools.product(*value_lists):
            idx = len(candidates) + 1
            params = {**fixed_params, **dict(zip(keys, combo))}
            raw_url = None
            if endpoint_template is not None:
                try:
                    raw_url = endpoint_template.format(**params)
                except KeyError:
                    raw_url = None
            cid = _slug_candidate_id(idx, params)
            candidates.append(
                TuneCandidateSpec(
                    candidate_id=cid,
                    params=params,
                    base_url=sanitize_url(str(raw_url)) if raw_url else None,
                    model=default_model,
                    expected_server_args=dict(params),
                    verify_config=default_verify,
                    source="parameter_grid",
                )
            )

    if not candidates:
        raise TuneConfigError(
            "tune config must define at least one of 'endpoints', 'parameter_grid', or 'candidates'"
        )
    return candidates


def parse_tune_config(
    raw_doc: Mapping[str, Any],
    *,
    config_path: Path | None = None,
    base_dir: Path | None = None,
    model_override: str | None = None,
    mode_override: str | None = None,
    repeats_override: int | None = None,
    budget_requests_override: int | None = None,
    budget_seconds_override: float | None = None,
    max_candidates_override: int | None = None,
    max_concurrency_override: int | None = None,
    output_dir_override: Path | None = None,
    baseline_override: str | None = None,
) -> TuneConfig:
    """Parse and validate a tune search configuration mapping."""
    if not isinstance(raw_doc, Mapping):
        raise TuneConfigError("tune config root must be a YAML/dict mapping")

    resolved_base = base_dir or (config_path.parent if config_path else None)
    model = model_override if model_override is not None else raw_doc.get("model")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise TuneConfigError("model must be a non-empty string")

    seed = _as_int(raw_doc.get("seed", 42), "seed")
    raw_repeats = (
        repeats_override
        if repeats_override is not None
        else (
            raw_doc.get("repeats")
            if raw_doc.get("repeats") is not None
            else raw_doc.get("repeat", 1)
        )
    )
    repeats = _as_int(raw_repeats, "repeats", min_val=1)

    raw_mode = (
        mode_override
        or raw_doc.get("mode")
        or raw_doc.get("comparison_mode")
        or "same_load"
    )
    mode = str(raw_mode).strip().lower()
    if mode not in _VALID_MODES:
        raise TuneConfigError(
            f"mode must be one of {sorted(_VALID_MODES)}, got {raw_mode!r}"
        )

    verify_config = bool(raw_doc.get("verify_config", True))
    request_timeout = _as_float(
        raw_doc.get("request_timeout", 60.0),
        "request_timeout",
        strictly_positive=True,
    )

    if output_dir_override is not None:
        output_dir = Path(output_dir_override)
    elif raw_doc.get("output_dir"):
        output_dir = Path(str(raw_doc["output_dir"]))
    else:
        output_dir = Path("results/tune")

    launcher = _parse_launcher(raw_doc, resolved_base)
    raw_ep_tpl = raw_doc.get("endpoint_template")
    endpoint_template: str | None = None
    if isinstance(raw_ep_tpl, str) and raw_ep_tpl.strip():
        endpoint_template = raw_ep_tpl.strip()
    elif isinstance(raw_ep_tpl, Mapping) and raw_ep_tpl.get("base_url"):
        endpoint_template = str(raw_ep_tpl["base_url"]).strip()

    candidates = _parse_candidates(
        raw_doc,
        default_model=model,
        default_verify=verify_config,
        endpoint_template=endpoint_template,
    )

    raw_invalid = raw_doc.get("invalid_combinations") or []
    if not isinstance(raw_invalid, list):
        raise TuneConfigError("invalid_combinations must be a list of mappings")
    invalid_combinations = [dict(x) for x in raw_invalid if isinstance(x, Mapping)]

    # Budget
    raw_budget = raw_doc.get("budget") or {}
    if not isinstance(raw_budget, Mapping):
        raise TuneConfigError("budget must be a mapping")
    max_candidates = (
        max_candidates_override
        if max_candidates_override is not None
        else (
            _as_int(raw_budget["max_candidates"], "budget.max_candidates", min_val=1)
            if raw_budget.get("max_candidates") is not None
            else None
        )
    )
    max_requests = (
        budget_requests_override
        if budget_requests_override is not None
        else (
            _as_int(raw_budget["max_requests"], "budget.max_requests", min_val=1)
            if raw_budget.get("max_requests") is not None
            else None
        )
    )
    max_seconds = (
        budget_seconds_override
        if budget_seconds_override is not None
        else (
            _as_float(
                raw_budget["max_seconds"], "budget.max_seconds", strictly_positive=True
            )
            if raw_budget.get("max_seconds") is not None
            else None
        )
    )
    max_concurrency = (
        max_concurrency_override
        if max_concurrency_override is not None
        else (
            _as_int(raw_budget["max_concurrency"], "budget.max_concurrency", min_val=1)
            if raw_budget.get("max_concurrency") is not None
            else None
        )
    )
    budget = BudgetSpec(
        max_candidates=max_candidates,
        max_requests=max_requests,
        max_seconds=max_seconds,
        max_concurrency=max_concurrency,
    )

    # Baseline
    raw_baseline = raw_doc.get("baseline")
    baseline: Dict[str, Any] = {}
    if isinstance(raw_baseline, str):
        baseline = {
            "results_path": _resolve_local_path(raw_baseline, resolved_base, "baseline")
        }
    elif isinstance(raw_baseline, Mapping):
        baseline = dict(raw_baseline)
        if baseline.get("results_path") or baseline.get("path"):
            p_raw = str(baseline.get("results_path") or baseline.get("path"))
            baseline["results_path"] = _resolve_local_path(
                p_raw, resolved_base, "baseline.results_path"
            )
        if baseline.get("base_url"):
            baseline["base_url"] = sanitize_url(str(baseline["base_url"]))
    if baseline_override:
        p_cand = Path(baseline_override)
        if p_cand.exists():
            baseline["results_path"] = str(p_cand.resolve())
        elif any(c.candidate_id == baseline_override for c in candidates):
            baseline["candidate_id"] = baseline_override
        else:
            baseline["results_path"] = str(baseline_override)

    # Workloads (suite, performance, slo, correctness)
    perf_cfg: Dict[str, Any] | None = None
    slo_cfg: Dict[str, Any] | None = None
    corr_list: List[Dict[str, Any]] = []

    if raw_doc.get("suite"):
        import yaml

        suite_path = Path(
            _resolve_local_path(str(raw_doc["suite"]), resolved_base, "suite")
        )
        suite_doc = yaml.safe_load(suite_path.read_text(encoding="utf-8")) or {}
        if isinstance(suite_doc, Mapping):
            if not model and suite_doc.get("model"):
                model = str(suite_doc["model"])
            if (
                isinstance(suite_doc.get("performance"), list)
                and suite_doc["performance"]
            ):
                perf_cfg = dict(suite_doc["performance"][0])
            if isinstance(suite_doc.get("correctness"), list):
                corr_list.extend(
                    dict(x) for x in suite_doc["correctness"] if isinstance(x, Mapping)
                )

    raw_perf = raw_doc.get("performance")
    if raw_perf is not None:
        if isinstance(raw_perf, list):
            if not raw_perf:
                raise TuneConfigError("performance list must not be empty")
            perf_cfg = dict(raw_perf[0])
        elif isinstance(raw_perf, Mapping):
            perf_cfg = dict(raw_perf)
        else:
            raise TuneConfigError("performance must be a mapping or list of mappings")

    if perf_cfg is not None:
        if perf_cfg.get("payload_path"):
            perf_cfg["payload_path"] = _resolve_local_path(
                str(perf_cfg["payload_path"]), resolved_base, "performance.payload_path"
            )

    raw_slo = raw_doc.get("slo")
    if raw_slo is not None:
        if not isinstance(raw_slo, Mapping):
            raise TuneConfigError("slo must be a mapping")
        slo_cfg = dict(raw_slo)

    raw_corr = raw_doc.get("correctness")
    if raw_corr is not None:
        if not isinstance(raw_corr, list):
            raise TuneConfigError("correctness must be a list")
        for item in raw_corr:
            if not isinstance(item, Mapping):
                raise TuneConfigError("correctness items must be mappings")
            corr_list.append(dict(item))
    if raw_doc.get("badcases") is not None:
        bc_val = raw_doc["badcases"]
        if isinstance(bc_val, Mapping):
            corr_list.append({"badcases": dict(bc_val)})
        elif isinstance(bc_val, str):
            corr_list.append({"badcases": {"path": bc_val}})
        else:
            raise TuneConfigError("badcases must be a mapping or file path string")

    # Resolve local paths inside correctness entries relative to config dir
    resolved_corr: List[Dict[str, Any]] = []
    for item in corr_list:
        c_copy = copy.deepcopy(item)
        if isinstance(c_copy.get("badcases"), Mapping) and c_copy["badcases"].get(
            "path"
        ):
            c_copy["badcases"]["path"] = _resolve_local_path(
                str(c_copy["badcases"]["path"]),
                resolved_base,
                "correctness.badcases.path",
            )
        elif c_copy.get("type") == "badcases" and c_copy.get("path"):
            c_copy["path"] = _resolve_local_path(
                str(c_copy["path"]), resolved_base, "correctness.path"
            )
        if c_copy.get("dataset_path"):
            ds_p = str(c_copy["dataset_path"])
            p_obj = Path(ds_p)
            if (
                p_obj.is_absolute()
                or ds_p.startswith((".", "~"))
                or p_obj.suffix.lower()
                in {
                    ".jsonl",
                    ".json",
                    ".csv",
                    ".parquet",
                }
            ):
                c_copy["dataset_path"] = _resolve_local_path(
                    ds_p, resolved_base, "correctness.dataset_path"
                )
        resolved_corr.append(c_copy)
    corr_list = resolved_corr

    goodput_raw = (
        raw_doc.get("goodput")
        if raw_doc.get("goodput") is not None
        else (
            perf_cfg.get("goodput")
            if perf_cfg and perf_cfg.get("goodput") is not None
            else (
                perf_cfg.get("goodput_slo_ms")
                if perf_cfg and perf_cfg.get("goodput_slo_ms") is not None
                else (slo_cfg.get("goodput") if slo_cfg else None)
            )
        )
    )
    goodput = _normalize_goodput_list(goodput_raw, "goodput")

    if mode == "capacity" and slo_cfg is None:
        raise TuneConfigError("mode='capacity' requires an 'slo' section in config")
    if mode == "same_load" and perf_cfg is None and slo_cfg is None:
        raise TuneConfigError("tune config requires 'performance' (or 'slo') section")

    constraints = _parse_constraints(raw_doc)
    # Also attach any constraints from slo.conditions if constraints.slo_conditions empty
    if slo_cfg and slo_cfg.get("conditions") and not constraints.slo_conditions:
        for idx, cond in enumerate(slo_cfg["conditions"]):
            if isinstance(cond, Mapping):
                constraints.slo_conditions.append(
                    {
                        "metric": str(cond["metric"]),
                        "operator": str(cond["operator"]),
                        "value": float(cond["value"]),
                    }
                )

    raw_tie = raw_doc.get("tie_break_order")
    if raw_tie is None:
        tie_break_order = list(_DEFAULT_TIE_BREAK_ORDER)
    elif isinstance(raw_tie, Sequence) and not isinstance(
        raw_tie, (str, bytes, bytearray)
    ):
        tie_break_order = [str(x).strip() for x in raw_tie if str(x).strip()]
    else:
        raise TuneConfigError("tie_break_order must be a list of field names")

    sanitized_raw = redact_secrets(dict(raw_doc))
    return TuneConfig(
        config_path=config_path,
        base_dir=resolved_base,
        model=model,
        seed=seed,
        repeats=repeats,
        mode=mode,
        verify_config=verify_config,
        request_timeout=request_timeout,
        output_dir=output_dir,
        candidates=candidates,
        launcher=launcher,
        endpoint_template=endpoint_template,
        invalid_combinations=invalid_combinations,
        baseline=redact_secrets(baseline),
        performance=perf_cfg,
        slo=slo_cfg,
        correctness=corr_list,
        goodput=goodput,
        constraints=constraints,
        tie_break_order=tie_break_order,
        budget=budget,
        raw_config_sanitized=sanitized_raw,
    )


def load_tune_config(
    config_path: str | Path,
    **overrides: Any,
) -> TuneConfig:
    """Load and validate a tune search YAML/JSON file."""
    import yaml

    resolved = Path(config_path).expanduser().resolve()
    if not resolved.is_file():
        raise TuneConfigError(f"tune config file not found: {resolved}")
    try:
        raw_doc = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise TuneConfigError(f"{resolved}: invalid YAML ({exc})") from exc
    if not isinstance(raw_doc, Mapping):
        raise TuneConfigError(f"{resolved}: root document must be a YAML mapping")
    return parse_tune_config(
        raw_doc,
        config_path=resolved,
        base_dir=resolved.parent,
        **overrides,
    )


def compute_tune_config_digest(cfg: TuneConfig) -> str:
    """Compute a deterministic digest of search space, workloads, and constraints."""
    payload = {
        "model": cfg.model,
        "seed": cfg.seed,
        "repeats": cfg.repeats,
        "mode": cfg.mode,
        "verify_config": cfg.verify_config,
        "candidates": [
            {
                "id": c.candidate_id,
                "params": c.params,
                "base_url": c.base_url,
                "expected_server_args": c.expected_server_args,
            }
            for c in cfg.candidates
        ],
        "performance": cfg.performance,
        "slo": cfg.slo,
        "correctness": cfg.correctness,
        "goodput": cfg.goodput,
        "constraints": asdict(cfg.constraints),
        "tie_break_order": cfg.tie_break_order,
    }
    return (
        "sha256:"
        + hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()[:16]
    )


def _validate_candidate_params(
    cand: TuneCandidateSpec,
    cfg: TuneConfig,
) -> str | None:
    for k, v in cand.params.items():
        if k in _POSITIVE_INT_PARAMS:
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                return f"invalid {k}={v!r} (must be integer > 0)"
        if k in _BOOL_PARAMS and not isinstance(v, bool):
            return f"invalid {k}={v!r} (must be boolean)"
        if k == "mem_fraction_static":
            fv = _finite(v)
            if fv is None or fv <= 0.0 or fv > 1.0:
                return f"invalid mem_fraction_static={v!r} (must be in (0, 1])"
    for rule in cfg.invalid_combinations:
        if rule and all(cand.params.get(rk) == rv for rk, rv in rule.items()):
            return f"matches invalid_combinations rule {rule}"
    if cand.base_url is None and cfg.launcher is None:
        return "candidate has neither base_url nor launcher configured"
    return None


def _estimate_correctness_requests(cfg: TuneConfig) -> int:
    total = 0
    for item in cfg.correctness:
        if "badcases" in item or item.get("type") == "badcases":
            bc = item.get("badcases") if "badcases" in item else item
            rep = int(bc.get("repeat", 1) or 1)
            att = int(bc.get("attempts", 1) or 1)
            n_cases = len(bc.get("cases") or [])
            if n_cases == 0 and bc.get("path"):
                try:
                    import yaml

                    doc = yaml.safe_load(
                        Path(str(bc["path"])).read_text(encoding="utf-8")
                    )
                    if isinstance(doc, Mapping) and isinstance(doc.get("cases"), list):
                        n_cases = len(doc["cases"])
                except Exception:
                    n_cases = 1
            total += max(1, n_cases) * rep * att
        elif "dataset" in item:
            nq = int(item.get("num_questions") or 10)
            rep = int(item.get("repeat", 1) or 1)
            total += nq * rep
        elif "logits" in item or item.get("type") == "logits":
            lg = item.get("logits") if "logits" in item else item
            if isinstance(lg, Mapping):
                total += int(lg.get("num_prompts") or 1)
            else:
                total += 1
        elif "specialty" in item or item.get("type") == "specialty":
            sp = item.get("specialty") if "specialty" in item else item
            rep = int(sp.get("repeat", 1) or 1) if isinstance(sp, Mapping) else 1
            total += 4 * rep
    return total


def _estimate_requests_per_candidate(cfg: TuneConfig) -> int:
    corr_reqs = _estimate_correctness_requests(cfg)
    perf_reqs = 0
    if cfg.mode == "capacity" and cfg.slo:
        s_sec = cfg.slo.get("search") or {}
        b_sec = cfg.slo.get("benchmark") or {}
        lo = int(s_sec.get("min", 1))
        hi = int(s_sec.get("max", 16))
        if (
            cfg.budget.max_concurrency is not None
            and s_sec.get("parameter", "max_concurrency") == "max_concurrency"
        ):
            hi = min(hi, cfg.budget.max_concurrency)
        steps = max(1, (max(lo, hi) - lo + 1).bit_length())
        probe_n = int(b_sec.get("num_requests", 20))
        probe_w = int(b_sec.get("warmup_requests", 0))
        perf_reqs = steps * (probe_n + probe_w)
        if cfg.performance or cfg.goodput:
            meas_n = int((cfg.performance or {}).get("num_requests", probe_n))
            meas_w = (
                0
                if (cfg.performance or {}).get("disable_warmup", False)
                else int((cfg.performance or {}).get("num_warmup_requests", 0))
            )
            perf_reqs += cfg.repeats * (meas_n + meas_w)
    elif cfg.performance:
        p = cfg.performance
        n_req = int(p.get("num_requests") or 24)
        disable_w = bool(p.get("disable_warmup", False))
        w_req = (
            0
            if disable_w
            else int(p.get("num_warmup_requests", p.get("warmup_requests", 0)))
        )
        rep = int(p.get("repeat", cfg.repeats) or cfg.repeats)
        raw_c = (
            p.get("concurrency")
            if p.get("concurrency") is not None
            else p.get("max_concurrency")
        )
        raw_q = p.get("qps")
        n_axes = (
            len(raw_c)
            if isinstance(raw_c, list)
            else (len(raw_q) if isinstance(raw_q, list) else 1)
        )
        perf_reqs = n_axes * rep * (n_req + w_req)
    return corr_reqs + perf_reqs


def plan_candidates(cfg: TuneConfig) -> Tuple[List[PlannedCandidate], Dict[str, Any]]:
    """Validate, deduplicate, and apply budget preview to configured candidates."""
    seen_keys: Dict[str, str] = {}
    est_per_cand = _estimate_requests_per_candidate(cfg)

    planned: List[PlannedCandidate] = []
    scheduled_count = 0
    cumulative_est_reqs = 0
    skip_counts = {"duplicate": 0, "invalid": 0, "over_budget": 0}

    for cand in cfg.candidates:
        invalid_reason = _validate_candidate_params(cand, cfg)
        if invalid_reason is not None:
            skip_counts["invalid"] += 1
            planned.append(
                PlannedCandidate(
                    candidate=cand,
                    status="skipped",
                    skip_reason="invalid",
                    skip_detail=invalid_reason,
                    estimated_requests=0,
                )
            )
            continue

        if cand.params:
            dedup_key = _canonical_json({"params": cand.params})
        else:
            dedup_key = _canonical_json(
                {"base_url": cand.base_url or cand.candidate_id}
            )

        if dedup_key in seen_keys:
            skip_counts["duplicate"] += 1
            planned.append(
                PlannedCandidate(
                    candidate=cand,
                    status="skipped",
                    skip_reason="duplicate",
                    skip_detail=f"duplicate of {seen_keys[dedup_key]}",
                    duplicate_of=seen_keys[dedup_key],
                    estimated_requests=0,
                )
            )
            continue

        seen_keys[dedup_key] = cand.candidate_id

        over_reason: str | None = None
        if (
            cfg.budget.max_candidates is not None
            and scheduled_count >= cfg.budget.max_candidates
        ):
            over_reason = f"exceeds budget.max_candidates ({cfg.budget.max_candidates})"
        elif (
            cfg.budget.max_requests is not None
            and est_per_cand > 0
            and cumulative_est_reqs + est_per_cand > cfg.budget.max_requests
        ):
            over_reason = (
                f"estimated cumulative requests ({cumulative_est_reqs + est_per_cand}) "
                f"exceed budget.max_requests ({cfg.budget.max_requests})"
            )

        if over_reason is not None:
            skip_counts["over_budget"] += 1
            planned.append(
                PlannedCandidate(
                    candidate=cand,
                    status="skipped",
                    skip_reason="over_budget",
                    skip_detail=over_reason,
                    estimated_requests=est_per_cand,
                )
            )
            continue

        scheduled_count += 1
        cumulative_est_reqs += est_per_cand
        planned.append(
            PlannedCandidate(
                candidate=cand,
                status="scheduled",
                estimated_requests=est_per_cand,
            )
        )

    stats = {
        "raw_candidates": len(cfg.candidates),
        "unique_valid_candidates": scheduled_count + skip_counts["over_budget"],
        "scheduled_candidates": scheduled_count,
        "skipped_counts": skip_counts,
        "estimated_requests_per_candidate": est_per_cand,
        "estimated_total_requests": cumulative_est_reqs,
        "budget": asdict(cfg.budget),
        "mode": cfg.mode,
        "repeats": cfg.repeats,
        "verify_config": cfg.verify_config,
    }
    return planned, stats


def build_dry_run_summary(cfg: TuneConfig) -> Dict[str, Any]:
    """Build a side-effect-free dry-run preview structure."""
    planned, stats = plan_candidates(cfg)
    return sanitize_json_value(
        {
            "dry_run": True,
            "mode": cfg.mode,
            "model": cfg.model,
            "output_dir": str(cfg.output_dir),
            "summary": stats,
            "candidates": [
                {
                    "candidate_id": item.candidate.candidate_id,
                    "status": item.status,
                    "skip_reason": item.skip_reason,
                    "skip_detail": item.skip_detail,
                    "duplicate_of": item.duplicate_of,
                    "params": item.candidate.params,
                    "base_url": item.candidate.base_url,
                    "estimated_requests": item.estimated_requests,
                }
                for item in planned
            ],
            "constraints": asdict(cfg.constraints),
            "tie_break_order": list(cfg.tie_break_order),
        }
    )


def format_dry_run_text(preview: Mapping[str, Any]) -> str:
    """Render dry-run preview as human-readable text."""
    summ = preview.get("summary") or {}
    budget = summ.get("budget") or {}
    skips = summ.get("skipped_counts") or {}
    lines = [
        "=== AIB Tune Dry-Run Preview ===",
        f"Mode: {preview.get('mode')} | Model: {preview.get('model') or 'auto'} | Repeats: {summ.get('repeats')}",
        (
            f"Candidates: raw={summ.get('raw_candidates')}, "
            f"unique_valid={summ.get('unique_valid_candidates')}, "
            f"scheduled={summ.get('scheduled_candidates')}, "
            f"skipped(duplicate={skips.get('duplicate', 0)}, "
            f"invalid={skips.get('invalid', 0)}, "
            f"over_budget={skips.get('over_budget', 0)})"
        ),
        (
            f"Estimated requests: {summ.get('estimated_requests_per_candidate')}/candidate, "
            f"total={summ.get('estimated_total_requests')}"
        ),
        (
            f"Budget caps: max_candidates={budget.get('max_candidates')}, "
            f"max_requests={budget.get('max_requests')}, "
            f"max_seconds={budget.get('max_seconds')}, "
            f"max_concurrency={budget.get('max_concurrency')}"
        ),
        "",
        "Planned Combinations:",
    ]
    for c in preview.get("candidates") or []:
        cid = c.get("candidate_id")
        st = c.get("status")
        params_str = json.dumps(c.get("params") or {}, sort_keys=True)
        if st == "scheduled":
            lines.append(
                f"  [RUN ] {cid} params={params_str} est_reqs={c.get('estimated_requests')}"
            )
        else:
            lines.append(
                f"  [SKIP] {cid} reason={c.get('skip_reason')} ({c.get('skip_detail')}) params={params_str}"
            )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Process Lifecycle & HTTP Probing (Zero external process interference)
# ---------------------------------------------------------------------------


def _allocate_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _opener_for_url(url: str) -> urllib.request.OpenerDirector:
    from ai_infra_bench.monitor.telemetry import opener_for_url

    return opener_for_url(url)


def _http_get_status_and_json(
    url: str,
    *,
    api_key: str | None = None,
    timeout: float = 1.5,
) -> Tuple[int | None, Any | None]:
    headers = {"User-Agent": "ai-infra-bench-tune"}
    if api_key and api_key != "EMPTY":
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with _opener_for_url(url).open(req, timeout=timeout) as resp:
            status = int(resp.status)
            raw = resp.read(2 * 1024 * 1024).decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
            except ValueError:
                parsed = None
            return status, parsed
    except urllib.error.HTTPError as exc:
        return int(exc.code), None
    except (OSError, urllib.error.URLError):
        return None, None


class _ManagedServerProcess:
    """Tracks ONLY child processes spawned by this ``aib tune`` invocation."""

    def __init__(self) -> None:
        self._owned: dict[int, subprocess.Popen[Any]] = {}

    def spawn(
        self,
        argv: Sequence[str],
        *,
        log_path: Path,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> subprocess.Popen[Any]:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        merged_env = os.environ.copy()
        if env:
            merged_env.update({str(k): str(v) for k, v in env.items()})
        log_file = log_path.open("w", encoding="utf-8")
        try:
            proc = subprocess.Popen(
                list(argv),
                cwd=cwd,
                env=merged_env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log_file.close()
        self._owned[proc.pid] = proc
        return proc

    def terminate(
        self, proc: subprocess.Popen[Any] | None, *, timeout_s: float = 5.0
    ) -> None:
        if proc is None:
            return
        pid = proc.pid
        try:
            if proc.poll() is None:
                try:
                    os.killpg(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                deadline = time.monotonic() + max(0.2, timeout_s)
                while proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.05)
                if proc.poll() is None:
                    try:
                        os.killpg(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=2.0)
        except Exception:
            pass
        finally:
            self._owned.pop(pid, None)

    def terminate_all(self, *, timeout_s: float = 5.0) -> None:
        for proc in list(self._owned.values()):
            self.terminate(proc, timeout_s=timeout_s)


def _format_launcher_cmd(
    launcher: LauncherSpec,
    *,
    host: str,
    port: int,
    trial_dir: Path,
    params: Mapping[str, Any],
) -> List[str]:
    subs: Dict[str, Any] = {
        "host": host,
        "port": port,
        "trial_dir": str(trial_dir),
        **{str(k): v for k, v in params.items()},
    }
    rendered: List[str] = []
    for tok in launcher.cmd:
        try:
            rendered.append(tok.format(**subs))
        except KeyError as exc:
            raise TuneConfigError(
                f"launcher command placeholder {exc} missing from candidate params {sorted(params)}"
            ) from exc
    return rendered


def _wait_for_server_ready(
    base_url: str,
    *,
    health_paths: Sequence[str],
    api_key: str | None,
    proc: subprocess.Popen[Any] | None,
    startup_timeout_s: float,
    ready_interval_s: float,
) -> Tuple[bool, str | None]:
    deadline = time.monotonic() + startup_timeout_s
    last_err = "no health response"
    while time.monotonic() < deadline:
        if proc is not None:
            rc = proc.poll()
            if rc is not None:
                return False, f"launcher exited prematurely with returncode={rc}"
        for path in health_paths:
            status, _ = _http_get_status_and_json(
                api_url(base_url, path), api_key=api_key, timeout=1.0
            )
            if status is not None and 200 <= status < 300:
                return True, None
            if status is not None:
                last_err = f"{path} returned HTTP {status}"
        time.sleep(min(ready_interval_s, max(0.05, deadline - time.monotonic())))
    return False, f"readiness timed out after {startup_timeout_s}s ({last_err})"


# ---------------------------------------------------------------------------
# Effective Config Verification
# ---------------------------------------------------------------------------


def probe_effective_server_config(
    base_url: str,
    *,
    api_key: str | None = None,
    timeout: float = 2.0,
) -> Dict[str, Any]:
    """Probe ``/get_server_info``, ``/v1/models``, and ``/version`` cleanly."""
    from ai_infra_bench.monitor.telemetry import probe_service_info

    normalized = sanitize_url(base_url)
    base_info = probe_service_info(normalized, api_key=api_key, timeout=timeout)
    effective_args: Dict[str, Any] = dict(base_info.get("server_args") or {})

    # Capture full non-secret /get_server_info fields beyond telemetry's subset
    code, sgl_raw = _http_get_status_and_json(
        api_url(normalized, "/get_server_info"), api_key=api_key, timeout=timeout
    )
    server_info_reachable = False
    if code is not None and 200 <= code < 300 and isinstance(sgl_raw, Mapping):
        server_info_reachable = True
        raw_args = (
            sgl_raw.get("server_args")
            if isinstance(sgl_raw.get("server_args"), Mapping)
            else sgl_raw
        )
        for k, v in redact_secrets(dict(raw_args)).items():
            if v is not None:
                effective_args[str(k)] = v

    models_list: List[str] = []
    m_code, models_raw = _http_get_status_and_json(
        api_url(normalized, "/v1/models"), api_key=api_key, timeout=timeout
    )
    if m_code is not None and 200 <= m_code < 300 and isinstance(models_raw, Mapping):
        for item in models_raw.get("data") or []:
            if isinstance(item, Mapping) and item.get("id"):
                models_list.append(str(item["id"]))
                if item.get("max_model_len") is not None:
                    effective_args.setdefault("max_model_len", item["max_model_len"])

    return sanitize_json_value(
        {
            "base_url": normalized,
            "reachable": bool(
                base_info.get("reachable") or server_info_reachable or models_list
            ),
            "server_info_reachable": server_info_reachable,
            "engine": base_info.get("engine"),
            "version": base_info.get("version"),
            "model": base_info.get("model"),
            "models": models_list,
            "effective_args": effective_args,
        }
    )


def _values_match(expected: Any, actual: Any) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return (
            isinstance(expected, bool)
            and isinstance(actual, bool)
            and expected == actual
        )
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(expected), float(actual), rel_tol=1e-9, abs_tol=1e-9)
    return str(expected) == str(actual)


def verify_effective_config(
    cand: TuneCandidateSpec,
    *,
    probed: Mapping[str, Any] | None,
    verify_enabled: bool,
) -> Dict[str, Any]:
    """Verify whether runtime server config matches requested candidate args."""
    expected = dict(cand.expected_server_args or cand.params)
    effective_args: Dict[str, Any] = {}
    models_list: List[str] = []
    source = "none"

    if probed:
        effective_args = dict(probed.get("effective_args") or {})
        models_list = [str(m) for m in (probed.get("models") or [])]
        if probed.get("model") and str(probed["model"]) not in models_list:
            models_list.append(str(probed["model"]))
        source = "live_probe"
    elif cand.declared_metadata:
        raw_dm = cand.declared_metadata
        effective_args = dict(
            raw_dm.get("server_args")
            if isinstance(raw_dm.get("server_args"), Mapping)
            else raw_dm
        )
        if raw_dm.get("model"):
            models_list = [str(raw_dm["model"])]
        source = "declared_metadata"

    if not verify_enabled or not expected:
        return sanitize_json_value(
            {
                "verified": True,
                "status": "skipped" if not verify_enabled else "verified",
                "source": source,
                "expected_args": expected,
                "effective_args": effective_args,
                "mismatch_reasons": [],
            }
        )

    mismatches: List[str] = []
    unverifiable: List[str] = []

    if cand.model and models_list and cand.model not in models_list:
        mismatches.append(f"model: expected {cand.model!r}, got {models_list}")

    for key, exp_val in sorted(expected.items()):
        if key in effective_args:
            act_val = effective_args[key]
            if not _values_match(exp_val, act_val):
                mismatches.append(f"{key}: expected {exp_val!r}, got {act_val!r}")
        elif key == "enable_cuda_graph" and "disable_cuda_graph" in effective_args:
            act_val = not bool(effective_args["disable_cuda_graph"])
            if not _values_match(bool(exp_val), act_val):
                mismatches.append(f"{key}: expected {exp_val!r}, got {act_val!r}")
        elif key == "disable_cuda_graph" and "enable_cuda_graph" in effective_args:
            act_val = not bool(effective_args["enable_cuda_graph"])
            if not _values_match(bool(exp_val), act_val):
                mismatches.append(f"{key}: expected {exp_val!r}, got {act_val!r}")
        else:
            unverifiable.append(
                f"{key}: expected {exp_val!r}, not reported by server metadata"
            )

    reasons = mismatches + unverifiable
    verified = len(reasons) == 0
    status = "verified" if verified else ("mismatch" if mismatches else "unverifiable")
    return sanitize_json_value(
        {
            "verified": verified,
            "status": status,
            "source": source,
            "expected_args": expected,
            "effective_args": effective_args,
            "mismatch_reasons": reasons,
        }
    )


# ---------------------------------------------------------------------------
# Candidate Evaluation, Filtering & Ranking (Pure offline logic)
# ---------------------------------------------------------------------------


def _build_flat_perf_metrics(
    perf_records: Sequence[Mapping[str, Any]],
) -> Tuple[Dict[str, float | None], Dict[str, Any], float | None]:
    """Aggregate valid performance rounds via median into flat SLO-compatible dict."""
    from ai_infra_bench.compare import summarize_round_values

    flat: Dict[str, float | None] = {}
    round_summaries: Dict[str, Any] = {}

    summary_keys = (
        ("request_goodput_rps", "request_goodput_rps"),
        ("request_throughput_rps", "request_throughput"),
        ("input_throughput_tps", "input_throughput"),
        ("output_throughput_tps", "output_throughput"),
        ("total_token_throughput_tps", "total_token_throughput"),
        ("total_requests", "total_requests"),
        ("successful_requests", "successful_requests"),
        ("failed_requests", "failed_requests"),
        ("failure_rate", "failure_rate"),
        ("duration_s", "duration_s"),
    )
    for rec_key, slo_key in summary_keys:
        pairs = [
            (
                int(r.get("round") or idx),
                _finite((r.get("summary") or {}).get(rec_key)),
            )
            for idx, r in enumerate(perf_records, start=1)
        ]
        disp, raw_med = summarize_round_values(pairs)
        flat[slo_key] = raw_med
        flat[rec_key] = raw_med
        round_summaries[rec_key] = disp

    # Derive success_rate directly with exact precision
    sr_pairs: List[Tuple[int, float | None]] = []
    for idx, r in enumerate(perf_records, start=1):
        summ = r.get("summary") or {}
        rnd = int(r.get("round") or idx)
        tot = _finite(summ.get("total_requests"))
        succ = _finite(summ.get("successful_requests"))
        fr = _finite(summ.get("failure_rate"))
        if tot is not None and tot > 0 and succ is not None:
            sr_pairs.append((rnd, succ / tot))
        elif fr is not None:
            sr_pairs.append((rnd, round(1.0 - fr, 9)))
        else:
            sr_pairs.append((rnd, None))
    sr_disp, sr_med = summarize_round_values(sr_pairs)
    flat["success_rate"] = sr_med
    round_summaries["success_rate"] = sr_disp

    metric_groups = (
        "ttft_ms",
        "tpot_ms",
        "itl_ms",
        "latency_ms",
        "prompt_tokens",
        "completion_tokens",
        "reasoning_tokens",
        "cached_tokens",
    )
    for group in metric_groups:
        for stat in ("mean", "p50", "p95", "p99"):
            pairs = [
                (
                    int(r.get("round") or idx),
                    _finite(((r.get("metrics") or {}).get(group) or {}).get(stat)),
                )
                for idx, r in enumerate(perf_records, start=1)
            ]
            disp, raw_med = summarize_round_values(pairs)
            flat[f"{stat}_{group}"] = raw_med
            round_summaries[f"{stat}_{group}"] = disp
            if group == "latency_ms":
                flat[f"{stat}_e2e_latency_ms"] = raw_med

    return flat, round_summaries, flat.get("request_goodput_rps")


def _extract_correctness_records(
    records: Sequence[Mapping[str, Any]]
) -> List[Dict[str, Any]]:
    corr_kinds = {
        "eval_dataset",
        "badcase",
        "eval_logits",
        "eval_hidden_states",
        "specialty",
    }
    return [dict(r) for r in records if r.get("kind") in corr_kinds]


def _expand_inmemory_badcases(
    records: Sequence[Mapping[str, Any]]
) -> List[Dict[str, Any]]:
    """Ensure in-memory badcase summary records expose case rows for ``compare.compare``."""
    out: List[Dict[str, Any]] = []
    has_top_level_case = {
        str((r.get("workload") or {}).get("name") or "badcases")
        for r in records
        if r.get("kind") == "badcase" and "case_id" in r and "attempt" in r
    }
    for rec in records:
        out.append(dict(rec))
        if rec.get("kind") != "badcase" or rec.get("_source_dir"):
            continue
        wl_name = str((rec.get("workload") or {}).get("name") or "badcases")
        if wl_name in has_top_level_case:
            continue
        summ = rec.get("summary") or {}
        for c_row in summ.get("cases") or []:
            if isinstance(c_row, Mapping) and c_row.get("case_id"):
                out.append(
                    {
                        "kind": "badcase",
                        "workload": {"name": wl_name},
                        "round": int(c_row.get("round") or rec.get("round") or 1),
                        "attempt": int(c_row.get("attempt") or 1),
                        **dict(c_row),
                    }
                )
    return out


def _evaluate_correctness_gate(
    cand_corr: Sequence[Mapping[str, Any]],
    baseline_corr: Sequence[Mapping[str, Any]],
    constraints: ConstraintsSpec,
) -> Tuple[bool, str | None, Dict[str, Any], bool]:
    """Evaluate correctness via ``compare.compare`` and required badcase rules.

    Returns ``(passed, reject_reason, details, is_incomplete)``.
    """
    from ai_infra_bench.compare import compare

    details: Dict[str, Any] = {}
    if not cand_corr and not baseline_corr:
        if (
            constraints.max_accuracy_drop_pp is not None
            or constraints.required_case_ids
        ):
            return (
                False,
                "correctness_incomplete",
                {
                    "reason": "correctness rules configured but no correctness records found"
                },
                True,
            )
        return True, None, details, False

    if not cand_corr and baseline_corr:
        return (
            False,
            "correctness_incomplete",
            {"reason": "candidate missing correctness records"},
            True,
        )

    # Check required_case_ids directly against candidate badcase rows first
    req_case_set = set(constraints.required_case_ids or ())
    if req_case_set:
        failed_req_ids: List[str] = []
        errored_req_ids: List[str] = []
        for rec in cand_corr:
            if rec.get("kind") != "badcase":
                continue
            for c_row in (rec.get("summary") or {}).get("cases") or []:
                if not isinstance(c_row, Mapping):
                    continue
                cid = str(c_row.get("case_id") or "")
                if cid in req_case_set:
                    if c_row.get("passed") is False:
                        failed_req_ids.append(cid)
                    elif c_row.get("passed") is None:
                        errored_req_ids.append(cid)
        if errored_req_ids:
            return (
                False,
                "correctness_incomplete",
                {"unverifiable_required_case_ids": sorted(set(errored_req_ids))},
                True,
            )
        if failed_req_ids:
            return (
                False,
                "critical_badcase_failed",
                {"failed_case_ids": sorted(set(failed_req_ids))},
                False,
            )

    if baseline_corr:
        compare_rules: Dict[str, float] = {}
        if constraints.max_accuracy_drop_pp is not None:
            compare_rules["max_accuracy_drop_pp"] = constraints.max_accuracy_drop_pp
        cmp_res = compare(
            _expand_inmemory_badcases(baseline_corr),
            _expand_inmemory_badcases(cand_corr),
            rules=compare_rules,
            allow_different_repeat=True,
        )
        details["compare"] = {
            "status": cmp_res.get("status"),
            "verdict": cmp_res.get("verdict"),
            "passed": cmp_res.get("passed"),
            "exit_code": cmp_res.get("exit_code"),
            "incomparable_reasons": cmp_res.get("incomparable_reasons") or [],
            "rule_results": cmp_res.get("rule_results") or [],
        }

        if cmp_res.get("exit_code") == 2:
            return (
                False,
                "correctness_incomplete",
                {
                    **details,
                    "reasons": cmp_res.get("incomparable_reasons")
                    or ["incomplete comparison"],
                },
                True,
            )
        if cmp_res.get("exit_code") == 1 or cmp_res.get("passed") is False:
            failed_rules = [
                r
                for r in (cmp_res.get("rule_results") or [])
                if r.get("passed") is False
            ]
            rule_names = {str(r.get("rule")) for r in failed_rules}
            if "badcase_p0_gate" in rule_names:
                req_failures: List[str] = []
                for bc in cmp_res.get("badcases") or []:
                    req_failures.extend(bc.get("required_failures") or [])
                return (
                    False,
                    "critical_badcase_failed",
                    {
                        **details,
                        "failed_case_ids": sorted(set(req_failures)),
                        "failed_rules": failed_rules,
                    },
                    False,
                )
            if "max_accuracy_drop_pp" in rule_names:
                return (
                    False,
                    "accuracy_drop_exceeded",
                    {**details, "failed_rules": failed_rules},
                    False,
                )
            if "logits_tolerance" in rule_names:
                return (
                    False,
                    "logits_tolerance_exceeded",
                    {**details, "failed_rules": failed_rules},
                    False,
                )
            return (
                False,
                "correctness_failed",
                {**details, "failed_rules": failed_rules},
                False,
            )
        if constraints.fail_on_non_required_regression:
            non_req = []
            for bc in cmp_res.get("badcases") or []:
                non_req.extend(bc.get("non_required_regressions") or [])
            if non_req:
                return (
                    False,
                    "badcase_regression",
                    {**details, "non_required_regressions": sorted(set(non_req))},
                    False,
                )
        return True, None, details, False

    # Standalone candidate correctness evaluation (no baseline provided)
    if constraints.max_accuracy_drop_pp is not None:
        return (
            False,
            "missing_baseline",
            {"reason": "max_accuracy_drop_pp requires a fixed baseline"},
            True,
        )

    for rec in cand_corr:
        st = str(rec.get("status") or "ok")
        if st in {"error", "partial", "incomplete"}:
            return (
                False,
                "correctness_incomplete",
                {"kind": rec.get("kind"), "status": st},
                True,
            )
        if rec.get("kind") == "badcase":
            summ = rec.get("summary") or {}
            if summ.get("required_passed") is False or rec.get("passed") is False:
                failed_cases = [
                    str(c.get("case_id"))
                    for c in (summ.get("cases") or [])
                    if isinstance(c, Mapping) and c.get("passed") is False
                ]
                return (
                    False,
                    "critical_badcase_failed",
                    {"failed_case_ids": failed_cases},
                    False,
                )
            if rec.get("passed") is None and (
                constraints.required_priorities or constraints.required_case_ids
            ):
                return (
                    False,
                    "correctness_incomplete",
                    {"reason": "badcase verdict is unverifiable (passed=None)"},
                    True,
                )
        elif rec.get("passed") is False:
            return (
                False,
                "correctness_failed",
                {"kind": rec.get("kind")},
                False,
            )
    return True, None, details, False


def _tie_break_tuple(
    cand_entry: Mapping[str, Any],
    tie_break_order: Sequence[str],
) -> Tuple[Any, ...]:
    flat = cand_entry.get("metrics") or {}
    params = cand_entry.get("params") or {}
    cid = str(cand_entry.get("candidate_id") or "")
    items: List[Any] = []
    for raw_key in tie_break_order:
        desc = raw_key.startswith("-")
        key = raw_key[1:] if raw_key[:1] in {"+", "-"} else raw_key
        if key in {"config_id", "candidate_id", "id"}:
            items.append((0, cid))
            continue
        if key in flat and flat[key] is not None:
            val = float(flat[key])
            if not desc and (raw_key[:1] != "+") and key in _HIGHER_IS_BETTER_KEYS:
                desc = True
            items.append((0, -val if desc else val))
            continue
        if key in params and params[key] is not None:
            pv = params[key]
            if isinstance(pv, bool):
                items.append((0, int(pv)))
            elif isinstance(pv, (int, float)):
                items.append((0, -float(pv) if desc else float(pv)))
            else:
                items.append((0, str(pv)))
            continue
        # Missing values always sort last deterministically
        items.append((1, 0.0))
    items.append((0, cid))
    return tuple(items)


def evaluate_candidate_records(
    outcomes: Sequence[CandidateOutcome],
    *,
    baseline_records: Sequence[Mapping[str, Any]] = (),
    constraints: ConstraintsSpec,
    tie_break_order: Sequence[str] = _DEFAULT_TIE_BREAK_ORDER,
    mode: str = "same_load",
    verify_config: bool = True,
    is_partial: bool = False,
    budget_info: Mapping[str, Any] | None = None,
    output_dir: str = "results/tune",
    checkpoint_path: str | None = None,
    config_digest: str = "",
    extra_incomplete_reasons: Sequence[str] = (),
    repro_command_builder: Callable[[Dict[str, Any]], str] | None = None,
) -> TuneResult:
    """Filter, verify, compare against fixed baseline, and rank candidate outcomes."""
    from ai_infra_bench.slo import Condition, evaluate_conditions

    baseline_corr = _extract_correctness_records(baseline_records)
    slo_conds = [
        Condition(str(c["metric"]), str(c["operator"]), float(c["value"]))
        for c in constraints.slo_conditions
    ]

    feasible: List[Dict[str, Any]] = []
    eliminated: List[Dict[str, Any]] = []
    unverified_candidates: List[Dict[str, Any]] = []
    incomplete_reasons: List[str] = list(extra_incomplete_reasons)

    for outcome in outcomes:
        cid = outcome.candidate_id
        params = dict(outcome.params)
        base_entry: Dict[str, Any] = {
            "candidate_id": cid,
            "params": params,
            "base_url": sanitize_url(outcome.base_url) if outcome.base_url else None,
            "trial_dir": outcome.trial_dir,
            "operating_point": outcome.operating_point,
            "requests_used": outcome.requests_used,
            "duration_s": round(outcome.duration_s, 4),
        }

        # 1. Startup / execution crash
        if outcome.startup_error:
            reason_msg = f"{cid}: startup_failed ({outcome.startup_error})"
            incomplete_reasons.append(reason_msg)
            eliminated.append(
                {
                    **base_entry,
                    "median_goodput_rps": None,
                    "reject_reason": "startup_failed",
                    "details": {"error": outcome.startup_error},
                }
            )
            continue

        # 2. Effective config verification
        ver = dict(outcome.verification or {})
        if verify_config and ver and not ver.get("verified", True):
            mismatches = list(
                ver.get("mismatch_reasons") or ["effective config unverified"]
            )
            rej = (
                "effective_config_mismatch"
                if ver.get("status") == "mismatch"
                else "effective_config_unverifiable"
            )
            incomplete_reasons.append(f"{cid}: {rej} ({'; '.join(mismatches)})")
            unv_entry = {
                **base_entry,
                "verification_status": ver.get("status"),
                "mismatch_reasons": mismatches,
                "expected_args": ver.get("expected_args") or {},
                "effective_args": ver.get("effective_args") or {},
            }
            unverified_candidates.append(unv_entry)
            eliminated.append(
                {
                    **base_entry,
                    "median_goodput_rps": None,
                    "reject_reason": rej,
                    "details": {"mismatch_reasons": mismatches},
                }
            )
            continue

        # 3. Completeness & performance metrics
        perf_recs = [
            dict(r) for r in outcome.perf_records if r.get("kind") == "performance"
        ]
        if (
            mode == "capacity"
            and outcome.slo_result
            and outcome.slo_result.get("status") == "unsatisfied"
            and not perf_recs
        ):
            eliminated.append(
                {
                    **base_entry,
                    "median_goodput_rps": None,
                    "reject_reason": "slo_unsatisfied",
                    "details": {
                        "slo_probes": outcome.slo_result.get("runs") or [],
                        "reason": "no load point satisfied SLO conditions",
                    },
                }
            )
            continue

        if not perf_recs:
            incomplete_reasons.append(f"{cid}: missing performance records")
            eliminated.append(
                {
                    **base_entry,
                    "median_goodput_rps": None,
                    "reject_reason": "incomplete_data",
                    "details": {"reason": "no performance records collected"},
                }
            )
            continue

        bad_perf_statuses = [
            str(r.get("status"))
            for r in perf_recs
            if str(r.get("status") or "ok") in {"error", "partial", "incomplete"}
        ]
        if bad_perf_statuses or len(perf_recs) < outcome.expected_repeats:
            reason_txt = (
                f"performance status={bad_perf_statuses}"
                if bad_perf_statuses
                else f"expected {outcome.expected_repeats} round(s), got {len(perf_recs)}"
            )
            incomplete_reasons.append(f"{cid}: incomplete_data ({reason_txt})")
            eliminated.append(
                {
                    **base_entry,
                    "median_goodput_rps": None,
                    "reject_reason": "incomplete_data",
                    "details": {"reason": reason_txt},
                }
            )
            continue

        flat_metrics, round_summaries, median_goodput = _build_flat_perf_metrics(
            perf_recs
        )
        valid_gp_rounds = (round_summaries.get("request_goodput_rps") or {}).get(
            "valid_rounds", 0
        )
        if median_goodput is None or valid_gp_rounds < len(perf_recs):
            incomplete_reasons.append(f"{cid}: missing_goodput")
            eliminated.append(
                {
                    **base_entry,
                    "median_goodput_rps": None,
                    "metrics": flat_metrics,
                    "reject_reason": "missing_goodput",
                    "details": {
                        "reason": "request_goodput_rps missing in one or more rounds",
                        "valid_goodput_rounds": valid_gp_rounds,
                        "total_rounds": len(perf_recs),
                    },
                }
            )
            continue

        # 4. Correctness gate (via compare.compare against fixed baseline)
        corr_ok, corr_reason, corr_details, corr_incomplete = (
            _evaluate_correctness_gate(
                outcome.corr_records,
                baseline_corr,
                constraints,
            )
        )
        if not corr_ok:
            if corr_incomplete:
                incomplete_reasons.append(f"{cid}: {corr_reason}")
            eliminated.append(
                {
                    **base_entry,
                    "median_goodput_rps": round(median_goodput, 6),
                    "metrics": flat_metrics,
                    "reject_reason": corr_reason or "correctness_failed",
                    "details": corr_details,
                }
            )
            continue

        # 5. SLO / latency constraint gate (via slo.evaluate_conditions)
        missing_cond_metrics = [
            c.metric for c in slo_conds if flat_metrics.get(c.metric) is None
        ]
        if missing_cond_metrics:
            incomplete_reasons.append(
                f"{cid}: missing constrained metric(s) {missing_cond_metrics}"
            )
            eliminated.append(
                {
                    **base_entry,
                    "median_goodput_rps": round(median_goodput, 6),
                    "metrics": flat_metrics,
                    "reject_reason": "incomplete_data",
                    "details": {"missing_metrics": missing_cond_metrics},
                }
            )
            continue

        if slo_conds:
            numeric_metrics = {k: v for k, v in flat_metrics.items() if v is not None}
            slo_passed, evals = evaluate_conditions(numeric_metrics, slo_conds)
            if not slo_passed:
                failed_conds = [e for e in evals if not e["passed"]]
                eliminated.append(
                    {
                        **base_entry,
                        "median_goodput_rps": round(median_goodput, 6),
                        "metrics": flat_metrics,
                        "reject_reason": "slo_constraint_failed",
                        "details": {
                            "failed_conditions": failed_conds,
                            "conditions": evals,
                        },
                    }
                )
                continue
        else:
            evals = []

        feasible.append(
            {
                **base_entry,
                "median_goodput_rps": round(median_goodput, 6),
                "metrics": flat_metrics,
                "round_summaries": round_summaries,
                "conditions": evals,
                "correctness": corr_details,
                "verification": ver,
            }
        )

    feasible.sort(
        key=lambda item: (
            -float(item["median_goodput_rps"]),
            _tie_break_tuple(item, tie_break_order),
        )
    )
    for rank_idx, item in enumerate(feasible, start=1):
        item["rank"] = rank_idx

    dedup_incomplete = list(dict.fromkeys(incomplete_reasons))
    effective_partial = bool(is_partial or dedup_incomplete)
    recommended = dict(feasible[0]) if feasible else None
    if recommended is not None and effective_partial:
        recommended["partial"] = True

    if effective_partial:
        status = "incomplete"
        passed: bool | None = None
        exit_code = 2
    elif recommended is not None:
        status = "ok"
        passed = True
        exit_code = 0
    else:
        status = "ok"
        passed = False
        exit_code = 1

    repro_cmd: str | None = None
    if recommended is not None:
        if repro_command_builder is not None:
            repro_cmd = repro_command_builder(recommended)
        else:
            params_json = json.dumps(recommended.get("params") or {}, sort_keys=True)
            repro_cmd = (
                f"# Recommended {recommended['candidate_id']} "
                f"(goodput={recommended['median_goodput_rps']} req/s): params={params_json}"
            )

    return TuneResult(
        schema_version=TUNE_SCHEMA_VERSION,
        mode=mode,
        status=status,
        passed=passed,
        exit_code=exit_code,
        is_partial=bool(is_partial or dedup_incomplete),
        recommended=recommended,
        feasible_ranked=feasible,
        eliminated=eliminated,
        unverified_candidates=unverified_candidates,
        incomplete_reasons=dedup_incomplete,
        budget=dict(budget_info or {}),
        repro_command=repro_cmd,
        output_dir=output_dir,
        checkpoint_path=checkpoint_path,
        config_digest=config_digest,
        timestamp=_utc_now_iso(),
    )


# ---------------------------------------------------------------------------
# Workload Execution (Lazy imports for heavy deps)
# ---------------------------------------------------------------------------


def _build_revision(
    cand: TuneCandidateSpec, probed: Mapping[str, Any] | None
) -> Dict[str, Any]:
    parallel: Dict[str, Any] = {}
    for pk in ("tp_size", "dp_size", "pp_size", "ep_size"):
        if pk in cand.params:
            parallel[pk] = cand.params[pk]
    return {
        "service_version": (probed or {}).get("version"),
        "engine": (probed or {}).get("engine"),
        "hardware": None,
        "quantization": cand.params.get("quantization"),
        "parallel": parallel,
        "server_args": sanitize_sampling_params(cand.params),
    }


async def _execute_correctness_for_candidate(
    cfg: TuneConfig,
    cand: TuneCandidateSpec,
    *,
    base_url: str,
    api_key: str,
    trial_dir: Path,
    revision: Mapping[str, Any],
    remaining_requests: int | None,
) -> Tuple[List[Dict[str, Any]], int, str | None]:
    """Execute configured correctness workloads and return ``(records, reqs_used, err)``."""
    if not cfg.correctness:
        return [], 0, None

    from ai_infra_bench.result import append_result_record

    corr_jsonl = trial_dir / "correctness.jsonl"
    records: List[Dict[str, Any]] = []
    reqs_used = 0
    model = cand.model or cfg.model

    for idx, raw_item in enumerate(cfg.correctness, start=1):
        if remaining_requests is not None and reqs_used >= remaining_requests:
            return records, reqs_used, "budget_exhausted_requests"

        if "badcases" in raw_item or raw_item.get("type") == "badcases":
            from ai_infra_bench.badcase.runner import execute_badcases
            from ai_infra_bench.badcase.schema import (
                load_badcase_file,
                validate_badcase_spec,
            )
            from ai_infra_bench.result import build_badcase_result_record

            bc_map = dict(
                raw_item.get("badcases") if "badcases" in raw_item else raw_item
            )
            bc_name = str(
                bc_map.get("name") or raw_item.get("name") or f"badcases_{idx}"
            )
            bc_repeat = int(bc_map.get("repeat", 1))
            bc_attempts = (
                int(bc_map["attempts"]) if bc_map.get("attempts") is not None else None
            )
            bc_conc = int(bc_map.get("max_concurrency", 1))
            if cfg.budget.max_concurrency is not None:
                bc_conc = min(bc_conc, cfg.budget.max_concurrency)
            req_prios = (
                bc_map.get("required_priorities") or cfg.constraints.required_priorities
            )
            req_cids = (
                bc_map.get("required_case_ids") or cfg.constraints.required_case_ids
            )
            if bc_map.get("path"):
                validated = load_badcase_file(
                    str(bc_map["path"]),
                    case_ids=bc_map.get("case_ids"),
                    tags=bc_map.get("tags"),
                    required_priorities=req_prios,
                    required_case_ids=req_cids,
                )
            else:
                inline_doc = {
                    "version": 1,
                    "cases": list(bc_map.get("cases") or []),
                    "required_priorities": list(req_prios),
                    "required_case_ids": list(req_cids),
                }
                validated = validate_badcase_spec(
                    inline_doc,
                    base_dir=cfg.base_dir,
                    case_ids=bc_map.get("case_ids"),
                    tags=bc_map.get("tags"),
                    required_priorities=req_prios,
                    required_case_ids=req_cids,
                )

            est_bc = len(validated.cases) * bc_repeat * (bc_attempts or 1)
            if (
                remaining_requests is not None
                and reqs_used + est_bc > remaining_requests
            ):
                return records, reqs_used, "budget_exhausted_requests"

            bc_details_dir = trial_dir / "details" / f"badcase_{idx}"
            for r_idx in range(1, bc_repeat + 1):
                bc_out = await execute_badcases(
                    validated,
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    details_dir=bc_details_dir,
                    round_index=r_idx,
                    rounds=bc_repeat,
                    max_concurrency=bc_conc,
                    allow_custom_checker=bool(
                        bc_map.get("allow_custom_checker", False)
                    ),
                    attempts_override=bc_attempts,
                    override_payload=bc_map.get("override_payload"),
                )
                rel_base = f"details/{bc_details_dir.name}"
                bc_out["details_path"] = f"{rel_base}/cases.jsonl"
                bc_out["expected_path"] = f"{rel_base}/expected.json"
                rec = build_badcase_result_record(
                    badcase_outcome=bc_out,
                    workload_name=bc_name,
                    model=model,
                    label=cand.candidate_id,
                    max_concurrency=bc_conc,
                    required_priorities=list(validated.required_priorities),
                    required_case_ids=list(validated.required_case_ids),
                    revision=revision,
                )
                rec["_source_dir"] = str(trial_dir)
                append_result_record(corr_jsonl, rec)
                records.append(rec)
                counts = bc_out.get("counts") or {}
                reqs_used += int(counts.get("total_attempts") or len(validated.cases))

        elif "dataset" in raw_item:
            from argparse import Namespace

            from ai_infra_bench.correctness.eval_dataset.base import EvalRuntime
            from ai_infra_bench.result import build_eval_dataset_result_records

            ds_repeat = int(raw_item.get("repeat", 1))
            ds_conc = int(raw_item.get("max_concurrency", 8))
            if cfg.budget.max_concurrency is not None:
                ds_conc = min(ds_conc, cfg.budget.max_concurrency)
            nq = raw_item.get("num_questions")
            est_ds = int(nq or 10) * ds_repeat
            if (
                remaining_requests is not None
                and reqs_used + est_ds > remaining_requests
            ):
                return records, reqs_used, "budget_exhausted_requests"

            ds_ns = Namespace(
                base_url=base_url,
                api_key=api_key,
                model=model,
                override_payload=raw_item.get("override_payload"),
                max_concurrency=ds_conc,
                repeat=ds_repeat,
                evals=[str(raw_item["dataset"])],
                config=raw_item.get("config"),
                dataset_path=raw_item.get("dataset_path"),
                num_shots=int(raw_item.get("num_shots", 5)),
                num_questions=nq,
                seed=int(raw_item.get("seed", cfg.seed)),
                label=cand.candidate_id,
                service_version=revision.get("service_version"),
                metric_path=None,
                result_path=str(corr_jsonl),
                report_to=None,
            )
            runtime = EvalRuntime(ds_ns)
            await runtime.run()
            recs = build_eval_dataset_result_records(
                getattr(runtime, "recorded_runs", []),
                ds_ns,
                revision=revision,
                workload_name=str(raw_item.get("name") or raw_item["dataset"]),
            )
            for rec in recs:
                append_result_record(corr_jsonl, rec)
                records.append(rec)
                reqs_used += int((rec.get("summary") or {}).get("total_requests") or 0)

        else:
            # Delegate other correctness types cleanly via suite runner if needed
            import yaml

            from ai_infra_bench.result import load_results
            from ai_infra_bench.suite import execute_suite, load_and_validate_suite

            tmp_suite_path = trial_dir / f"corr_suite_{idx}.yaml"
            tmp_doc = {
                "model": model,
                "seed": cfg.seed,
                "correctness": [raw_item],
            }
            tmp_suite_path.write_text(
                yaml.safe_dump(tmp_doc, sort_keys=False), encoding="utf-8"
            )
            suite_obj = load_and_validate_suite(tmp_suite_path)
            sub_dir = trial_dir / f"corr_sub_{idx}"
            await execute_suite(
                suite_obj,
                base_url=base_url,
                label=cand.candidate_id,
                output_dir=sub_dir,
                api_key=api_key,
                overwrite=True,
                probe_server=False,
            )
            sub_corr = sub_dir / "correctness.jsonl"
            if sub_corr.is_file():
                loaded = load_results(sub_corr)
                for rec in loaded:
                    append_result_record(corr_jsonl, rec)
                    records.append(rec)
                    reqs_used += int(
                        (rec.get("summary") or {}).get("total_requests") or 1
                    )

    return records, reqs_used, None


async def _run_same_load_rounds(
    cfg: TuneConfig,
    cand: TuneCandidateSpec,
    *,
    base_url: str,
    api_key: str,
    trial_dir: Path,
    revision: Mapping[str, Any],
    remaining_requests: int | None,
    deadline_mono: float | None,
    max_concurrency_override: int | None = None,
    request_rate_override: float | None = None,
) -> Tuple[List[Dict[str, Any]], int, str | None]:
    """Execute fixed-load performance rounds via ``bench.execute_benchmark_rounds``."""
    from argparse import Namespace

    from ai_infra_bench.performance.bench import (
        BenchRoundResult,
        execute_benchmark_rounds,
    )
    from ai_infra_bench.performance.bench_utils import parse_goodput, set_seed
    from ai_infra_bench.result import (
        append_result_record,
        build_performance_result_record,
    )

    p = dict(cfg.performance or {})
    dataset = p.get(
        "dataset", "random" if not (p.get("payload_path") or p.get("prompt")) else None
    )
    num_requests = int(p.get("num_requests") or 24)
    disable_warmup = bool(p.get("disable_warmup", False))
    num_warmup = (
        0
        if disable_warmup
        else int(p.get("num_warmup_requests", p.get("warmup_requests", 0)))
    )
    disable_flush = bool(p.get("disable_flush_cache", True))
    if p.get("flush_cache") is True:
        disable_flush = False
    repeats = int(p.get("repeat", cfg.repeats) or cfg.repeats)
    seed = int(p.get("seed", cfg.seed))

    if max_concurrency_override is not None:
        mc_list: List[int | None] = [max_concurrency_override]
    else:
        raw_mc = (
            p.get("concurrency")
            if p.get("concurrency") is not None
            else p.get("max_concurrency")
        )
        if raw_mc is None:
            mc_list = [None] if p.get("qps") is not None else [1]
        elif isinstance(raw_mc, list):
            mc_list = [int(x) if x is not None else None for x in raw_mc]
        else:
            mc_list = [int(raw_mc)]

    if cfg.budget.max_concurrency is not None:
        mc_list = [
            (
                min(mc, cfg.budget.max_concurrency)
                if mc is not None
                else cfg.budget.max_concurrency
            )
            for mc in mc_list
        ]

    qps_list: List[float] | None = None
    req_rate = float("inf")
    if request_rate_override is not None:
        req_rate = float(request_rate_override)
    elif p.get("qps") is not None:
        raw_q = p["qps"]
        qps_list = [float(x) for x in (raw_q if isinstance(raw_q, list) else [raw_q])]
    elif p.get("request_rate") is not None:
        rr = p["request_rate"]
        req_rate = (
            float("inf")
            if isinstance(rr, str) and rr.lower() in {"inf", "infinity", "unlimited"}
            else float(rr)
        )

    goodput_list = cfg.goodput
    goodput_thresholds = parse_goodput(goodput_list)
    perf_jsonl = trial_dir / "performance.jsonl"
    model = cand.model or cfg.model
    override_payload = p.get("override_payload")
    if isinstance(override_payload, Mapping):
        override_payload = json.dumps(dict(override_payload), ensure_ascii=False)

    records: List[Dict[str, Any]] = []
    reqs_used = 0
    stop_reason: str | None = None

    set_seed(seed)

    # Execute round-by-round so budget limits are checked strictly before every round
    for r_idx in range(1, repeats + 1):
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            stop_reason = "budget_exhausted_seconds"
            break
        warmup_cost = num_warmup if r_idx == 1 else 0
        round_cost = (
            len(mc_list) * (len(qps_list) if qps_list else 1) * num_requests
            + warmup_cost
        )
        if (
            remaining_requests is not None
            and reqs_used + round_cost > remaining_requests
        ):
            stop_reason = "budget_exhausted_requests"
            break

        ns = Namespace(
            base_url=base_url,
            api_key=api_key,
            model=model,
            seed=seed,
            override_payload=override_payload,
            dump_path=None,
            dump_content="all",
            dump_finish_reason_length=False,
            metric_path=None,
            result_path=str(perf_jsonl),
            report_to=None,
            label=cand.candidate_id,
            service_version=revision.get("service_version"),
            goodput=goodput_list,
            num_requests=num_requests,
            num_warmup_requests=num_warmup if r_idx == 1 else 0,
            filter_constrained_grammar_requests=False,
            max_concurrency=mc_list,
            qps=qps_list,
            request_rate=req_rate,
            burstiness=float(p.get("burstiness", 1.0)),
            request_timeout=float(p.get("request_timeout", cfg.request_timeout)),
            prompt=p.get("prompt"),
            payload_path=p.get("payload_path"),
            payload_regex_path=p.get("payload_path"),
            dataset=dataset,
            input_len=int(p.get("input_len", 128)),
            output_len=int(p.get("output_len", 16)),
            random_range_ratio=float(p.get("random_range_ratio", 1.0)),
            cache_ratio=float(p.get("cache_ratio", 0.0)),
            tokenizer=p.get("tokenizer"),
            repeat=1,
            with_ts=False,
            debug=False,
            disable_flush_cache=disable_flush,
            disable_warmup=disable_warmup or (r_idx > 1),
        )

        async def _on_round(
            round_res: BenchRoundResult,
            _ctx: Any,
            _ns: Namespace = ns,
            _round_num: int = r_idx,
        ) -> None:
            nonlocal reqs_used
            w_exec = int((round_res.warmup_info or {}).get("executed") or 0)
            reqs_used += w_exec + int(
                round_res.total_requests or len(round_res.outputs)
            )
            rec = build_performance_result_record(
                outputs=round_res.outputs,
                duration_s=round_res.duration_s,
                args=_ns,
                max_concurrency=round_res.max_concurrency,
                request_rate=round_res.request_rate,
                round_index=_round_num,
                peak_concurrency=round_res.peak_concurrency,
                goodput_thresholds=goodput_thresholds,
                warmup_info=round_res.warmup_info,
                flush_cache_info=round_res.flush_cache_info,
                workload_name=str(p.get("name") or "tune_perf"),
                revision=revision,
            )
            append_result_record(perf_jsonl, rec)
            records.append(rec)

        await execute_benchmark_rounds(ns, after_round=_on_round)

    return records, reqs_used, stop_reason


async def _run_capacity_slo_for_candidate(
    cfg: TuneConfig,
    cand: TuneCandidateSpec,
    *,
    base_url: str,
    api_key: str,
    trial_dir: Path,
    revision: Mapping[str, Any],
    remaining_requests: int | None,
    deadline_mono: float | None,
) -> Tuple[
    List[Dict[str, Any]], Dict[str, Any] | None, Dict[str, Any] | None, int, str | None
]:
    """Run ``slo.run_slo`` to find max feasible load, then measure Goodput at it."""
    from ai_infra_bench import slo as slo_mod

    s_raw = dict(cfg.slo or {})
    s_search = dict(s_raw.get("search") or {})
    s_bench = dict(s_raw.get("benchmark") or {})
    s_req = dict(s_raw.get("request") or {})

    param = str(s_search.get("parameter", "max_concurrency"))
    if param == "qps":
        param = "request_rate"
    lo = int(s_search.get("min", 1))
    hi = int(s_search.get("max", 16))
    if cfg.budget.max_concurrency is not None and param == "max_concurrency":
        hi = min(hi, cfg.budget.max_concurrency)
        if lo > hi:
            lo = hi

    raw_mc = s_bench.get("max_concurrency", hi if param == "max_concurrency" else None)
    if cfg.budget.max_concurrency is not None:
        raw_mc = (
            min(int(raw_mc), cfg.budget.max_concurrency)
            if raw_mc is not None
            else cfg.budget.max_concurrency
        )

    conds = [
        slo_mod.Condition(str(c["metric"]), str(c["operator"]), float(c["value"]))
        for c in cfg.constraints.slo_conditions
    ]
    if not conds:
        conds = [slo_mod.Condition("success_rate", ">=", 0.99)]

    slo_config = slo_mod.SLOConfig(
        endpoint=slo_mod.EndpointConfig(
            base_url=base_url,
            api_key=api_key,
            model=cand.model or cfg.model,
            path=s_raw.get("endpoint_path"),
        ),
        request=slo_mod.RequestConfig(
            payload=(
                dict(s_req["payload"])
                if isinstance(s_req.get("payload"), Mapping)
                else None
            ),
            input_len=(
                int(s_req.get("input_len", 128))
                if s_req.get("payload") is None
                else None
            ),
            output_len=(
                int(s_req.get("output_len", 16))
                if s_req.get("payload") is None
                else None
            ),
        ),
        benchmark=slo_mod.BenchmarkConfig(
            num_requests=int(s_bench.get("num_requests", 20)),
            warmup_requests=int(s_bench.get("warmup_requests", 0)),
            max_concurrency=int(raw_mc) if raw_mc is not None else None,
            request_rate=(
                float(s_bench.get("request_rate", float("inf")))
                if str(s_bench.get("request_rate", "inf")).lower()
                not in {"inf", "infinity", "unlimited"}
                else float("inf")
            ),
            seed=int(s_bench.get("seed", cfg.seed)),
        ),
        search=slo_mod.SearchConfig(parameter=param, minimum=lo, maximum=hi),
        conditions=conds,
    )

    probe_cost = (
        slo_config.benchmark.num_requests + slo_config.benchmark.warmup_requests
    )
    if remaining_requests is not None and probe_cost > remaining_requests:
        return [], None, None, 0, "budget_exhausted_requests"
    if deadline_mono is not None and time.monotonic() >= deadline_mono:
        return [], None, None, 0, "budget_exhausted_seconds"

    class _SLOBudgetStop(Exception):
        def __init__(self, reason: str) -> None:
            super().__init__(reason)
            self.reason = reason

    orig_run_probe = slo_mod._run_probe
    probe_reqs_used = 0
    partial_runs: List[Dict[str, Any]] = []

    async def _guarded_run_probe(cfg_obj: Any, candidate_val: int) -> Dict[str, Any]:
        nonlocal probe_reqs_used
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            raise _SLOBudgetStop("budget_exhausted_seconds")
        if (
            remaining_requests is not None
            and probe_reqs_used + probe_cost > remaining_requests
        ):
            raise _SLOBudgetStop("budget_exhausted_requests")
        metrics = await orig_run_probe(cfg_obj, candidate_val)
        actual_total = int(
            metrics.get("total_requests") or cfg_obj.benchmark.num_requests
        )
        probe_reqs_used += actual_total + int(cfg_obj.benchmark.warmup_requests or 0)
        partial_runs.append({"candidate": candidate_val, "metrics": metrics})
        return metrics

    slo_mod._run_probe = _guarded_run_probe
    try:
        slo_res = await slo_mod.run_slo(slo_config)
    except _SLOBudgetStop as stop_exc:
        slo_partial = {
            "status": "incomplete",
            "search_parameter": param,
            "best_value": None,
            "runs": partial_runs,
            "stop_reason": stop_exc.reason,
        }
        (trial_dir / "slo_probes.json").write_text(
            json.dumps(sanitize_json_value(slo_partial), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return [], None, slo_partial, probe_reqs_used, stop_exc.reason
    finally:
        slo_mod._run_probe = orig_run_probe

    (trial_dir / "slo_probes.json").write_text(
        json.dumps(sanitize_json_value(slo_res), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    probes = slo_res.get("runs") or []
    reqs_used = (
        probe_reqs_used
        if probe_reqs_used > 0
        else sum(
            int(
                (p.get("metrics") or {}).get("total_requests")
                or slo_config.benchmark.num_requests
            )
            + slo_config.benchmark.warmup_requests
            for p in probes
        )
    )

    best_val = slo_res.get("best_value")
    if best_val is None:
        return [], None, slo_res, reqs_used, None

    if param == "max_concurrency":
        op_point = {
            "max_concurrency": int(best_val),
            "request_rate": (
                None
                if math.isinf(slo_config.benchmark.request_rate)
                else slo_config.benchmark.request_rate
            ),
        }
        mc_ov = int(best_val)
        rr_ov = slo_config.benchmark.request_rate
    else:
        op_point = {
            "max_concurrency": slo_config.benchmark.max_concurrency,
            "request_rate": float(best_val),
        }
        mc_ov = slo_config.benchmark.max_concurrency
        rr_ov = float(best_val)

    # Measure repeats at selected operating point for Goodput + perf JSONL
    if cfg.performance is None:
        # Synthesize minimal performance settings from slo config if user omitted performance
        cfg_for_meas = copy.copy(cfg)
        cfg_for_meas.performance = {
            "name": "capacity_operating_point",
            "dataset": "random",
            "input_len": slo_config.request.input_len or 128,
            "output_len": slo_config.request.output_len or 16,
            "num_requests": slo_config.benchmark.num_requests,
            "num_warmup_requests": 0,
            "disable_warmup": True,
            "disable_flush_cache": True,
        }
    else:
        cfg_for_meas = cfg

    rem_after_slo = (
        max(0, remaining_requests - reqs_used)
        if remaining_requests is not None
        else None
    )
    perf_recs, meas_reqs, stop_reason = await _run_same_load_rounds(
        cfg_for_meas,
        cand,
        base_url=base_url,
        api_key=api_key,
        trial_dir=trial_dir,
        revision=revision,
        remaining_requests=rem_after_slo,
        deadline_mono=deadline_mono,
        max_concurrency_override=mc_ov,
        request_rate_override=rr_ov,
    )
    reqs_used += meas_reqs
    return perf_recs, op_point, slo_res, reqs_used, stop_reason


async def _evaluate_single_candidate(
    cfg: TuneConfig,
    cand: TuneCandidateSpec,
    *,
    process_mgr: _ManagedServerProcess,
    api_key_default: str,
    trial_dir: Path,
    remaining_requests: int | None,
    deadline_mono: float | None,
) -> Tuple[CandidateOutcome, str | None]:
    """Execute one candidate end-to-end inside its isolated trial directory."""
    import yaml

    trial_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    api_key = cand.api_key or api_key_default
    proc: subprocess.Popen[Any] | None = None
    base_url = cand.base_url

    # Write sanitized trial config snapshot before execution
    trial_cfg_snap = redact_secrets(
        {
            "candidate_id": cand.candidate_id,
            "params": cand.params,
            "base_url": base_url,
            "model": cand.model or cfg.model,
            "mode": cfg.mode,
            "repeats": cfg.repeats,
        }
    )
    (trial_dir / "config.yaml").write_text(
        yaml.safe_dump(trial_cfg_snap, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    try:
        if cfg.launcher is not None:
            port = cfg.launcher.port or _allocate_free_port(cfg.launcher.host)
            base_url = sanitize_url(
                cfg.launcher.base_url_template.format(host=cfg.launcher.host, port=port)
            )
            argv = _format_launcher_cmd(
                cfg.launcher,
                host=cfg.launcher.host,
                port=port,
                trial_dir=trial_dir,
                params=cand.params,
            )
            try:
                proc = process_mgr.spawn(
                    argv,
                    log_path=trial_dir / "logs" / "server.log",
                    cwd=cfg.launcher.cwd,
                    env=cfg.launcher.env,
                )
            except OSError as exc:
                return (
                    CandidateOutcome(
                        candidate_id=cand.candidate_id,
                        params=dict(cand.params),
                        base_url=base_url,
                        trial_dir=str(trial_dir),
                        status="error",
                        startup_error=redact_log_text(str(exc), (api_key,)),
                        duration_s=time.monotonic() - t_start,
                        expected_repeats=cfg.repeats,
                    ),
                    None,
                )

            ready, ready_err = _wait_for_server_ready(
                base_url,
                health_paths=cfg.launcher.health_paths,
                api_key=api_key,
                proc=proc,
                startup_timeout_s=cfg.launcher.startup_timeout_s,
                ready_interval_s=cfg.launcher.ready_interval_s,
            )
            if not ready:
                return (
                    CandidateOutcome(
                        candidate_id=cand.candidate_id,
                        params=dict(cand.params),
                        base_url=base_url,
                        trial_dir=str(trial_dir),
                        status="error",
                        startup_error=ready_err,
                        duration_s=time.monotonic() - t_start,
                        expected_repeats=cfg.repeats,
                    ),
                    None,
                )

        assert base_url is not None
        # Readiness & effective config verification
        probed = probe_effective_server_config(base_url, api_key=api_key, timeout=2.0)
        if not probed.get("reachable"):
            return (
                CandidateOutcome(
                    candidate_id=cand.candidate_id,
                    params=dict(cand.params),
                    base_url=base_url,
                    trial_dir=str(trial_dir),
                    status="error",
                    startup_error=f"endpoint unreachable at {sanitize_url(base_url)}",
                    duration_s=time.monotonic() - t_start,
                    expected_repeats=cfg.repeats,
                ),
                None,
            )

        verify_flag = (
            cfg.verify_config if cand.verify_config is None else cand.verify_config
        )
        verification = verify_effective_config(
            cand, probed=probed, verify_enabled=verify_flag
        )
        if verify_flag and not verification.get("verified", True):
            return (
                CandidateOutcome(
                    candidate_id=cand.candidate_id,
                    params=dict(cand.params),
                    base_url=base_url,
                    trial_dir=str(trial_dir),
                    status="incomplete",
                    verification=verification,
                    duration_s=time.monotonic() - t_start,
                    expected_repeats=cfg.repeats,
                ),
                None,
            )

        revision = _build_revision(cand, probed)
        reqs_used = 0
        stop_reason: str | None = None

        # Correctness evaluation
        corr_recs, corr_reqs, corr_stop = await _execute_correctness_for_candidate(
            cfg,
            cand,
            base_url=base_url,
            api_key=api_key,
            trial_dir=trial_dir,
            revision=revision,
            remaining_requests=remaining_requests,
        )
        reqs_used += corr_reqs
        if corr_stop:
            stop_reason = corr_stop
            return (
                CandidateOutcome(
                    candidate_id=cand.candidate_id,
                    params=dict(cand.params),
                    base_url=base_url,
                    trial_dir=str(trial_dir),
                    status="incomplete",
                    verification=verification,
                    corr_records=corr_recs,
                    requests_used=reqs_used,
                    duration_s=time.monotonic() - t_start,
                    expected_repeats=cfg.repeats,
                ),
                stop_reason,
            )

        rem_for_perf = (
            max(0, remaining_requests - reqs_used)
            if remaining_requests is not None
            else None
        )

        op_point: Dict[str, Any] | None = None
        slo_res: Dict[str, Any] | None = None
        if cfg.mode == "capacity":
            perf_recs, op_point, slo_res, perf_reqs, perf_stop = (
                await _run_capacity_slo_for_candidate(
                    cfg,
                    cand,
                    base_url=base_url,
                    api_key=api_key,
                    trial_dir=trial_dir,
                    revision=revision,
                    remaining_requests=rem_for_perf,
                    deadline_mono=deadline_mono,
                )
            )
            reqs_used += perf_reqs
            stop_reason = perf_stop
        else:
            perf_recs, perf_reqs, perf_stop = await _run_same_load_rounds(
                cfg,
                cand,
                base_url=base_url,
                api_key=api_key,
                trial_dir=trial_dir,
                revision=revision,
                remaining_requests=rem_for_perf,
                deadline_mono=deadline_mono,
            )
            reqs_used += perf_reqs
            stop_reason = perf_stop
            if perf_recs:
                wl0 = perf_recs[0].get("workload") or {}
                op_point = {
                    "max_concurrency": wl0.get("max_concurrency"),
                    "request_rate": wl0.get("request_rate"),
                }

        outcome = CandidateOutcome(
            candidate_id=cand.candidate_id,
            params=dict(cand.params),
            base_url=base_url,
            trial_dir=str(trial_dir),
            status="incomplete" if stop_reason else "ok",
            verification=verification,
            operating_point=op_point,
            slo_result=slo_res,
            perf_records=perf_recs,
            corr_records=corr_recs,
            requests_used=reqs_used,
            duration_s=time.monotonic() - t_start,
            expected_repeats=cfg.repeats,
        )
        (trial_dir / "trial_summary.json").write_text(
            json.dumps(
                sanitize_json_value(asdict(outcome)), indent=2, ensure_ascii=False
            ),
            encoding="utf-8",
        )
        return outcome, stop_reason
    finally:
        if proc is not None:
            shutdown_s = cfg.launcher.shutdown_timeout_s if cfg.launcher else 5.0
            process_mgr.terminate(proc, timeout_s=shutdown_s)


# ---------------------------------------------------------------------------
# Checkpoint, Resume & Orchestration
# ---------------------------------------------------------------------------


def save_checkpoint(
    checkpoint_path: Path,
    *,
    config_digest: str,
    completed_outcomes: Sequence[CandidateOutcome],
    pending_candidate_ids: Sequence[str],
    requests_used: int,
    seconds_used: float,
    baseline_records: Sequence[Mapping[str, Any]],
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = sanitize_json_value(
        {
            "schema_version": TUNE_SCHEMA_VERSION,
            "config_digest": config_digest,
            "updated_at": _utc_now_iso(),
            "budget_consumed": {
                "requests_used": requests_used,
                "seconds_used": round(seconds_used, 4),
                "completed_candidates": len(completed_outcomes),
            },
            "pending_candidate_ids": list(pending_candidate_ids),
            "baseline_records": list(baseline_records),
            "completed_outcomes": [asdict(o) for o in completed_outcomes],
        }
    )
    tmp_path = checkpoint_path.with_suffix(".tmp")
    tmp_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    os.replace(tmp_path, checkpoint_path)


def load_checkpoint(
    checkpoint_path: Path,
    *,
    expected_digest: str,
) -> Dict[str, Any]:
    if not checkpoint_path.is_file():
        raise TuneConfigError(f"checkpoint file not found: {checkpoint_path}")
    try:
        doc = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TuneConfigError(
            f"invalid checkpoint file {checkpoint_path}: {exc}"
        ) from exc
    if not isinstance(doc, Mapping):
        raise TuneConfigError(f"invalid checkpoint format in {checkpoint_path}")
    if doc.get("config_digest") and doc.get("config_digest") != expected_digest:
        raise TuneConfigError(
            f"checkpoint config_digest mismatch ({doc.get('config_digest')} != {expected_digest}); "
            "refusing to resume incompatible tune config"
        )
    return dict(doc)


def _outcome_from_dict(data: Mapping[str, Any]) -> CandidateOutcome:
    return CandidateOutcome(
        candidate_id=str(data["candidate_id"]),
        params=dict(data.get("params") or {}),
        base_url=data.get("base_url"),
        trial_dir=data.get("trial_dir"),
        status=str(data.get("status") or "ok"),
        startup_error=data.get("startup_error"),
        verification=dict(data.get("verification") or {}),
        operating_point=data.get("operating_point"),
        slo_result=data.get("slo_result"),
        perf_records=list(data.get("perf_records") or []),
        corr_records=list(data.get("corr_records") or []),
        requests_used=int(data.get("requests_used") or 0),
        duration_s=float(data.get("duration_s") or 0.0),
        expected_repeats=int(data.get("expected_repeats") or 1),
    )


async def _resolve_baseline_records(
    cfg: TuneConfig,
    *,
    api_key: str,
    output_dir: Path,
    outcomes_by_id: Mapping[str, CandidateOutcome],
) -> Tuple[List[Dict[str, Any]], int]:
    """Load or capture fixed baseline records before candidate ranking."""
    from ai_infra_bench.result import load_results

    if cfg.baseline.get("records"):
        return [dict(r) for r in cfg.baseline["records"]], 0
    if cfg.baseline.get("results_path"):
        return load_results(cfg.baseline["results_path"]), 0
    if cfg.baseline.get("candidate_id"):
        cid = str(cfg.baseline["candidate_id"])
        if cid in outcomes_by_id:
            return list(outcomes_by_id[cid].corr_records), 0
    for c in cfg.candidates:
        if c.is_baseline and c.candidate_id in outcomes_by_id:
            return list(outcomes_by_id[c.candidate_id].corr_records), 0
    if cfg.baseline.get("base_url") and cfg.correctness:
        b_url = sanitize_url(str(cfg.baseline["base_url"]))
        b_key = str(cfg.baseline.get("api_key") or api_key)
        b_dir = output_dir / "baseline"
        b_dir.mkdir(parents=True, exist_ok=True)
        b_cand = TuneCandidateSpec(
            candidate_id="baseline",
            base_url=b_url,
            api_key=b_key,
            model=cfg.model,
        )
        recs, reqs, _ = await _execute_correctness_for_candidate(
            cfg,
            b_cand,
            base_url=b_url,
            api_key=b_key,
            trial_dir=b_dir,
            revision=_build_revision(b_cand, None),
            remaining_requests=None,
        )
        return recs, reqs
    return [], 0


def format_tune_report_text(res: TuneResult) -> str:
    """Format a TuneResult into a concise human-readable terminal summary."""
    lines = [
        "=== AIB Tune Search Result ===",
        (
            f"Status: {res.status} | Passed: {res.passed} | Exit Code: {res.exit_code} "
            f"| Mode: {res.mode} | Partial: {res.is_partial}"
        ),
        (
            f"Budget: requests_used={res.budget.get('requests_used', 0)}"
            f"/{res.budget.get('max_requests')}, "
            f"seconds_used={res.budget.get('seconds_used', 0)}"
            f"/{res.budget.get('max_seconds')}"
        ),
    ]
    if res.recommended:
        rec = res.recommended
        lines.append(
            f"Recommended: {rec['candidate_id']} | median_goodput_rps={rec['median_goodput_rps']} "
            f"| params={json.dumps(rec.get('params') or {}, sort_keys=True)}"
        )
        if rec.get("operating_point"):
            lines.append(
                f"  Operating point: {json.dumps(rec['operating_point'], sort_keys=True)}"
            )
    else:
        lines.append("Recommended: NONE (no feasible configuration found)")

    if res.feasible_ranked:
        lines.append("")
        lines.append("Feasible Ranked:")
        for item in res.feasible_ranked:
            m = item.get("metrics") or {}
            lines.append(
                f"  #{item.get('rank')} {item['candidate_id']} "
                f"goodput={item['median_goodput_rps']} req/s "
                f"p99_ttft={m.get('p99_ttft_ms')}ms p99_tpot={m.get('p99_tpot_ms')}ms"
            )

    if res.eliminated:
        lines.append("")
        lines.append("Eliminated Candidates:")
        for item in res.eliminated:
            lines.append(
                f"  - {item['candidate_id']}: reason={item['reject_reason']} "
                f"goodput={item.get('median_goodput_rps')} "
                f"details={json.dumps(item.get('details') or {}, ensure_ascii=False)}"
            )

    if res.unverified_candidates:
        lines.append("")
        lines.append("Unverified Candidates:")
        for item in res.unverified_candidates:
            lines.append(
                f"  - {item['candidate_id']}: {item.get('verification_status')} "
                f"reasons={item.get('mismatch_reasons')}"
            )

    if res.incomplete_reasons:
        lines.append("")
        lines.append("Incomplete / Blocking Reasons:")
        for r in res.incomplete_reasons:
            lines.append(f"  * {r}")

    if res.repro_command:
        lines.append("")
        lines.append(f"Reproduce: {res.repro_command}")
    return "\n".join(lines) + "\n"


def format_tune_report_markdown(res: TuneResult) -> str:
    """Format a TuneResult into an offline-readable Markdown report."""
    lines = [
        "# AIB Tune Search Report",
        "",
        f"- **Status**: `{res.status}` (`passed={res.passed}`, `exit_code={res.exit_code}`, `partial={res.is_partial}`)",
        f"- **Mode**: `{res.mode}`",
        f"- **Timestamp**: `{res.timestamp}`",
        f"- **Budget Used**: `{res.budget.get('requests_used', 0)}` requests, `{res.budget.get('seconds_used', 0)}s`",
        "",
    ]
    if res.recommended:
        rec = res.recommended
        lines.extend(
            [
                "## Recommended Configuration",
                "",
                f"- **Candidate**: `{rec['candidate_id']}`",
                f"- **Median Goodput**: `{rec['median_goodput_rps']}` req/s",
                f"- **Parameters**: `{json.dumps(rec.get('params') or {}, sort_keys=True)}`",
                f"- **Operating Point**: `{json.dumps(rec.get('operating_point') or {}, sort_keys=True)}`",
                "",
            ]
        )
    else:
        lines.extend(
            ["## Recommended Configuration", "", "No feasible configuration found.", ""]
        )

    if res.feasible_ranked:
        lines.extend(
            [
                "## Feasible Ranking",
                "",
                "| Rank | Candidate | Median Goodput (req/s) | P99 TTFT (ms) | P99 TPOT (ms) | Params |",
                "|---:|---|---:|---:|---:|---|",
            ]
        )
        for item in res.feasible_ranked:
            m = item.get("metrics") or {}
            lines.append(
                f"| {item.get('rank')} | `{item['candidate_id']}` | {item['median_goodput_rps']} | "
                f"{m.get('p99_ttft_ms')} | {m.get('p99_tpot_ms')} | "
                f"`{json.dumps(item.get('params') or {}, sort_keys=True)}` |"
            )
        lines.append("")

    if res.eliminated:
        lines.extend(
            [
                "## Eliminated Candidates",
                "",
                "| Candidate | Goodput (req/s) | Reject Reason | Details |",
                "|---|---:|---|---|",
            ]
        )
        for item in res.eliminated:
            lines.append(
                f"| `{item['candidate_id']}` | {item.get('median_goodput_rps')} | "
                f"`{item['reject_reason']}` | `{json.dumps(item.get('details') or {}, ensure_ascii=False)}` |"
            )
        lines.append("")

    if res.repro_command:
        lines.extend(
            [
                "## Reproduce Recommended Config",
                "",
                f"```bash\n{res.repro_command}\n```",
                "",
            ]
        )
    return "\n".join(lines)


async def run_tune(
    cfg: TuneConfig,
    *,
    api_key: str | None = None,
    checkpoint_path: Path | None = None,
    resume: bool = False,
) -> TuneResult:
    """Execute serial candidate tuning with budget enforcement and checkpointing."""
    output_dir = cfg.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_path or (output_dir / "checkpoint.json")
    cfg_digest = compute_tune_config_digest(cfg)
    resolved_api_key = api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")

    planned, plan_stats = plan_candidates(cfg)
    scheduled_candidates = [p.candidate for p in planned if p.status == "scheduled"]
    over_budget_planned = [p for p in planned if p.skip_reason == "over_budget"]

    completed_map: Dict[str, CandidateOutcome] = {}
    prior_requests_used = 0
    prior_seconds_used = 0.0
    baseline_records: List[Dict[str, Any]] = []

    if resume and ckpt_path.is_file():
        ckpt = load_checkpoint(ckpt_path, expected_digest=cfg_digest)
        prior_budget = ckpt.get("budget_consumed") or {}
        prior_requests_used = int(prior_budget.get("requests_used") or 0)
        prior_seconds_used = float(prior_budget.get("seconds_used") or 0.0)
        baseline_records = list(ckpt.get("baseline_records") or [])
        for raw_out in ckpt.get("completed_outcomes") or []:
            out = _outcome_from_dict(raw_out)
            completed_map[out.candidate_id] = out

    # Note: budget.max_candidates / max_requests from plan_candidates might skip
    # over_budget_planned during planning; include all valid unique candidates in
    # runtime execution order so runtime enforces budget dynamically & marks partial!
    runtime_candidates = [
        p.candidate
        for p in planned
        if p.status == "scheduled" or p.skip_reason == "over_budget"
    ]

    t_run_start = time.monotonic()
    requests_used = prior_requests_used
    deadline_mono: float | None = None
    if cfg.budget.max_seconds is not None:
        rem_secs = max(0.0, cfg.budget.max_seconds - prior_seconds_used)
        deadline_mono = t_run_start + rem_secs

    process_mgr = _ManagedServerProcess()
    serial_sem = asyncio.Semaphore(1)
    partial_reasons: List[str] = []
    interrupted = False

    if not baseline_records and (
        cfg.baseline.get("results_path")
        or cfg.baseline.get("records")
        or cfg.baseline.get("base_url")
    ):
        baseline_records, b_reqs = await _resolve_baseline_records(
            cfg,
            api_key=resolved_api_key,
            output_dir=output_dir,
            outcomes_by_id=completed_map,
        )
        requests_used += b_reqs

    try:
        evaluated_count = len(completed_map)
        for idx, cand in enumerate(runtime_candidates):
            if cand.candidate_id in completed_map:
                continue

            if (
                cfg.budget.max_candidates is not None
                and evaluated_count >= cfg.budget.max_candidates
            ):
                partial_reasons.append(
                    f"budget.max_candidates={cfg.budget.max_candidates} reached; "
                    f"{len(runtime_candidates) - idx} candidate(s) remaining"
                )
                break

            if (
                cfg.budget.max_requests is not None
                and requests_used >= cfg.budget.max_requests
            ):
                partial_reasons.append(
                    f"budget.max_requests={cfg.budget.max_requests} reached ({requests_used} used); "
                    f"{len(runtime_candidates) - idx} candidate(s) remaining"
                )
                break

            if deadline_mono is not None and time.monotonic() >= deadline_mono:
                partial_reasons.append(
                    f"budget.max_seconds={cfg.budget.max_seconds} reached; "
                    f"{len(runtime_candidates) - idx} candidate(s) remaining"
                )
                break

            rem_reqs = (
                max(0, cfg.budget.max_requests - requests_used)
                if cfg.budget.max_requests is not None
                else None
            )

            async with serial_sem:
                outcome, cand_stop = await _evaluate_single_candidate(
                    cfg,
                    cand,
                    process_mgr=process_mgr,
                    api_key_default=resolved_api_key,
                    trial_dir=output_dir / "trials" / cand.candidate_id,
                    remaining_requests=rem_reqs,
                    deadline_mono=deadline_mono,
                )

            requests_used += outcome.requests_used
            if cand_stop:
                partial_reasons.append(f"{cand.candidate_id}: {cand_stop}")
                # Keep the interrupted/mid-cut candidate pending so --resume can re-run it cleanly.
                pending_ids = [
                    c.candidate_id
                    for c in runtime_candidates
                    if c.candidate_id not in completed_map
                ]
                save_checkpoint(
                    ckpt_path,
                    config_digest=cfg_digest,
                    completed_outcomes=list(completed_map.values()),
                    pending_candidate_ids=pending_ids,
                    requests_used=requests_used,
                    seconds_used=prior_seconds_used + (time.monotonic() - t_run_start),
                    baseline_records=baseline_records,
                )
                break

            completed_map[cand.candidate_id] = outcome
            evaluated_count += 1
            pending_ids = [
                c.candidate_id
                for c in runtime_candidates
                if c.candidate_id not in completed_map
            ]
            save_checkpoint(
                ckpt_path,
                config_digest=cfg_digest,
                completed_outcomes=list(completed_map.values()),
                pending_candidate_ids=pending_ids,
                requests_used=requests_used,
                seconds_used=prior_seconds_used + (time.monotonic() - t_run_start),
                baseline_records=baseline_records,
            )

    except (KeyboardInterrupt, asyncio.CancelledError):
        interrupted = True
        partial_reasons.append("interrupted_by_signal")
    finally:
        shutdown_s = cfg.launcher.shutdown_timeout_s if cfg.launcher else 5.0
        process_mgr.terminate_all(timeout_s=shutdown_s)

    total_seconds = prior_seconds_used + (time.monotonic() - t_run_start)
    ordered_outcomes = [
        completed_map[c.candidate_id]
        for c in runtime_candidates
        if c.candidate_id in completed_map
    ]
    pending_ids = [
        c.candidate_id
        for c in runtime_candidates
        if c.candidate_id not in completed_map
    ]
    save_checkpoint(
        ckpt_path,
        config_digest=cfg_digest,
        completed_outcomes=ordered_outcomes,
        pending_candidate_ids=pending_ids,
        requests_used=requests_used,
        seconds_used=total_seconds,
        baseline_records=baseline_records,
    )

    if not baseline_records:
        baseline_records, b_reqs = await _resolve_baseline_records(
            cfg,
            api_key=resolved_api_key,
            output_dir=output_dir,
            outcomes_by_id=completed_map,
        )
        requests_used += b_reqs

    is_partial = bool(interrupted or partial_reasons or pending_ids)
    budget_info = {
        "max_candidates": cfg.budget.max_candidates,
        "max_requests": cfg.budget.max_requests,
        "max_seconds": cfg.budget.max_seconds,
        "max_concurrency": cfg.budget.max_concurrency,
        "requests_used": requests_used,
        "seconds_used": round(total_seconds, 4),
        "candidates_evaluated": len(ordered_outcomes),
        "candidates_planned": len(runtime_candidates),
        "candidates_pending": len(pending_ids),
        "planned_scheduled": len(scheduled_candidates),
        "planned_over_budget": len(over_budget_planned),
    }

    def _repro_builder(rec: Dict[str, Any]) -> str:
        cfg_arg = str(cfg.config_path) if cfg.config_path else "search.yaml"
        params_json = json.dumps(rec.get("params") or {}, sort_keys=True)
        return (
            f"aib tune {cfg_arg} --mode {cfg.mode} --repeats {cfg.repeats} "
            f"# winner={rec['candidate_id']} params={params_json}"
        )

    result = evaluate_candidate_records(
        ordered_outcomes,
        baseline_records=baseline_records,
        constraints=cfg.constraints,
        tie_break_order=cfg.tie_break_order,
        mode=cfg.mode,
        verify_config=cfg.verify_config,
        is_partial=is_partial,
        budget_info=budget_info,
        output_dir=str(output_dir),
        checkpoint_path=str(ckpt_path),
        config_digest=cfg_digest,
        extra_incomplete_reasons=partial_reasons,
        repro_command_builder=_repro_builder,
    )

    summary_dict = sanitize_json_value(asdict(result))
    (output_dir / "tune_summary.json").write_text(
        json.dumps(summary_dict, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "tune_report.md").write_text(
        format_tune_report_markdown(result), encoding="utf-8"
    )
    return result
