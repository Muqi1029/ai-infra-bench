"""Coordinated stress-load + correctness probe execution engine (Task A04)."""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import math
import re
import time
import uuid
from argparse import Namespace
from contextlib import AsyncExitStack, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

if TYPE_CHECKING:
    import aiohttp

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
    BadcaseSuiteSpec,
    build_expected_manifest,
    load_badcase_file,
    validate_badcase_spec,
)
from ai_infra_bench.monitor.sanitize import (
    collect_secret_strings,
    redact_log_text,
    redact_secrets,
)
from ai_infra_bench.performance import bench as perf_bench
from ai_infra_bench.performance.bench_utils import (
    summarize_warmup_outputs,
    wait_for_request_interval,
)
from ai_infra_bench.performance.struct import OutputMetric, _OutputStats
from ai_infra_bench.result import (
    compute_file_digest,
    compute_text_digest,
    sanitize_json_value,
)
from ai_infra_bench.specialty.generators import (
    A04_COMPATIBLE_GROUPS,
    ISOLATED_ONLY_GROUPS,
    generate_specialty_cases,
    resolve_groups,
    to_badcase_suite_dict,
)
from ai_infra_bench.utils.client import _create_bench_client_session
from ai_infra_bench.utils.io import read_requests, resolve_payload_files
from ai_infra_bench.utils.req import (
    parse_override_payload,
    prepare_payload,
    sanitize_sampling_params,
)

_DURATION_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(ms|s|m|h|d)?\s*$",
    re.IGNORECASE,
)
_DURATION_MULTIPLIERS: dict[str, float] = {
    "ms": 0.001,
    "s": 1.0,
    "m": 60.0,
    "h": 3600.0,
    "d": 86400.0,
}


class StressConfigError(ValueError):
    """Raised when a stress configuration or pre-flight validation check fails."""


def parse_duration_seconds(
    value: str | int | float,
    *,
    field_name: str = "duration",
    allow_zero: bool = False,
) -> float:
    """Parse a duration string (e.g. '30s', '5m', '1h', '250ms') or number into seconds."""
    if isinstance(value, bool):
        raise StressConfigError(f"{field_name} cannot be a boolean")
    if isinstance(value, (int, float)):
        secs = float(value)
    elif isinstance(value, str):
        match = _DURATION_RE.match(value)
        if not match:
            raise StressConfigError(
                f"Invalid {field_name} {value!r}; expected seconds or suffix ms/s/m/h/d"
            )
        num_str, unit = match.groups()
        try:
            num = float(num_str)
        except ValueError as exc:
            raise StressConfigError(f"Invalid {field_name} {value!r}: {exc}") from exc
        mult = _DURATION_MULTIPLIERS[(unit or "s").lower()]
        secs = num * mult
    else:
        raise StressConfigError(
            f"{field_name} must be a duration string or number, got {type(value).__name__}"
        )

    if not math.isfinite(secs):
        raise StressConfigError(f"{field_name} must be finite, got {value!r}")
    if allow_zero:
        if secs < 0.0:
            raise StressConfigError(f"{field_name} must be >= 0, got {value!r}")
    else:
        if secs <= 0.0:
            raise StressConfigError(f"{field_name} must be > 0, got {value!r}")
    return secs


@dataclass(frozen=True)
class StressTierSpec:
    """Validated load tier specification."""

    tier_index: int
    tier_label: str
    max_concurrency: int | None
    qps: float | None
    duration_s: float
    total_inflight_cap: int | None


@dataclass
class StressRunConfig:
    """Configuration for coordinated background stress + correctness probe runs."""

    # Target endpoint & model
    base_url: str = "http://127.0.0.1:30000"
    api_key: str = "EMPTY"
    model: str | None = None
    headers: Mapping[str, str] | None = None
    override_payload: str | Mapping[str, Any] | None = None
    seed: int = 42
    label: str = "default"
    service_version: str | None = None

    # Background workload sources
    workload_path: str | Path | None = None
    workload_requests: Sequence[Mapping[str, Any]] | None = None
    prompt: str | None = None
    dataset: str | None = None
    input_len: int = 512
    output_len: int = 64
    num_requests: int = 100
    burstiness: float = 1.0

    # Probe suite sources & filters
    cases_path: str | Path | None = None
    cases_data: Mapping[str, Any] | None = None
    cases_spec: BadcaseSuiteSpec | None = None
    specialty_groups: Sequence[str] | str | None = None
    allow_isolated_specialty: bool = False
    case_ids: Sequence[str] | None = None
    tags: Sequence[str] | None = None
    required_priorities: Sequence[str] | None = None
    required_case_ids: Sequence[str] | None = None
    allow_custom_checker: bool = False

    # Load tiers, scheduling & limits
    max_concurrency: Sequence[int | None] | None = None
    qps: Sequence[float] | None = None
    duration_s: float | str = 60.0
    probe_interval_s: float | str = 5.0
    probe_concurrency: int = 1
    probe_mode: str = "all"
    total_inflight_cap: int | None = None
    warmup_requests: int = 0
    probe_timeout_s: float | str = 30.0
    request_timeout_s: float | str = 60.0
    drain_timeout_s: float | str = 10.0
    window_bucket_s: float | str = 10.0
    probe_queue_maxsize: int = 64

    # Gate & coverage thresholds
    min_valid_probes: int = 1
    min_overlap_probes: int = 1
    repro_rate_threshold: float | None = None

    # Artifact paths
    result_dir: str | Path | None = None
    details_dir: str | Path | None = None
    run_id: str | None = None

    # Optional test/hook controls
    bg_request_fn: Callable[..., Any] | None = None
    _extra: dict[str, Any] = field(default_factory=dict, repr=False)


class StressRuntimeCounters:
    """Single-event-loop live counters for background, warmup, and probe traffic."""

    def __init__(self) -> None:
        self.bg_inflight: int = 0
        self.probe_inflight: int = 0
        self.observed_peak_bg_inflight: int = 0
        self.observed_peak_total_inflight: int = 0
        self.issued_warmup_requests: int = 0
        self.issued_bg_requests: int = 0
        self.issued_probe_requests: int = 0
        self.issued_probe_attempts: int = 0

        self.tier_observed_peak_bg_inflight: int = 0
        self.tier_observed_peak_total_inflight: int = 0
        self.tier_issued_bg_requests: int = 0
        self.tier_issued_probe_requests: int = 0
        self.tier_issued_probe_attempts: int = 0
        self.tier_missed_probe_intervals: int = 0
        self.total_missed_probe_intervals: int = 0

        self._active_probe_peaks: dict[str, int] = {}

    def reset_tier_counters(self) -> None:
        self.tier_observed_peak_bg_inflight = 0
        self.tier_observed_peak_total_inflight = 0
        self.tier_issued_bg_requests = 0
        self.tier_issued_probe_requests = 0
        self.tier_issued_probe_attempts = 0
        self.tier_missed_probe_intervals = 0
        self._active_probe_peaks.clear()

    def on_warmup_dispatch(self) -> None:
        self.issued_warmup_requests += 1

    def on_bg_start(self) -> None:
        self.issued_bg_requests += 1
        self.tier_issued_bg_requests += 1
        self.bg_inflight += 1
        if self.bg_inflight > self.observed_peak_bg_inflight:
            self.observed_peak_bg_inflight = self.bg_inflight
        if self.bg_inflight > self.tier_observed_peak_bg_inflight:
            self.tier_observed_peak_bg_inflight = self.bg_inflight

        total_now = self.bg_inflight + self.probe_inflight
        if total_now > self.observed_peak_total_inflight:
            self.observed_peak_total_inflight = total_now
        if total_now > self.tier_observed_peak_total_inflight:
            self.tier_observed_peak_total_inflight = total_now

        for probe_key, peak in self._active_probe_peaks.items():
            if self.bg_inflight > peak:
                self._active_probe_peaks[probe_key] = self.bg_inflight

    def on_bg_finish(self) -> None:
        self.bg_inflight = max(0, self.bg_inflight - 1)

    def on_probe_dispatch(self, probe_key: str) -> tuple[int, int]:
        bg_at_dispatch = self.bg_inflight
        self.issued_probe_attempts += 1
        self.tier_issued_probe_attempts += 1
        self.probe_inflight += 1
        probe_at_dispatch = self.probe_inflight
        self._active_probe_peaks[probe_key] = bg_at_dispatch

        total_now = self.bg_inflight + self.probe_inflight
        if total_now > self.observed_peak_total_inflight:
            self.observed_peak_total_inflight = total_now
        if total_now > self.tier_observed_peak_total_inflight:
            self.tier_observed_peak_total_inflight = total_now

        return bg_at_dispatch, probe_at_dispatch

    def on_probe_http_dispatch(self) -> None:
        self.issued_probe_requests += 1
        self.tier_issued_probe_requests += 1

    def on_probe_finish(self, probe_key: str) -> int:
        peak_bg = self._active_probe_peaks.pop(probe_key, self.bg_inflight)
        self.probe_inflight = max(0, self.probe_inflight - 1)
        return peak_bg

    def on_missed_probe_interval(self, count: int = 1) -> None:
        if count > 0:
            self.tier_missed_probe_intervals += count
            self.total_missed_probe_intervals += count


def _monotonic() -> float:
    return time.monotonic()


def _is_cancelled(cancel_event: Any) -> bool:
    if cancel_event is None:
        return False
    is_set = getattr(cancel_event, "is_set", None)
    if callable(is_set):
        return bool(is_set())
    return bool(cancel_event)


def _merge_suites(
    suites: Sequence[BadcaseSuiteSpec],
    *,
    required_priorities: Sequence[str] | None,
    required_case_ids: Sequence[str] | None,
) -> BadcaseSuiteSpec:
    if len(suites) == 1:
        return suites[0]

    merged_cases: list[BadcaseSpec] = []
    seen_ids: set[str] = set()
    all_ids: list[str] = []
    prios: list[str] = []
    req_ids: list[str] = []

    for suite in suites:
        for case in suite.cases:
            if case.case_id in seen_ids:
                raise StressConfigError(
                    f"Duplicate probe case_id across sources: {case.case_id!r}"
                )
            seen_ids.add(case.case_id)
            merged_cases.append(case)
        for cid in suite.all_case_ids:
            if cid not in all_ids:
                all_ids.append(cid)
        for p in suite.required_priorities:
            if p not in prios:
                prios.append(p)
        for rcid in suite.required_case_ids:
            if rcid not in req_ids:
                req_ids.append(rcid)

    if required_priorities is not None:
        prios = list(dict.fromkeys(required_priorities))
    if required_case_ids is not None:
        for rcid in required_case_ids:
            if rcid not in seen_ids:
                raise StressConfigError(
                    f"required_case_ids references unknown case_id: {rcid!r}"
                )
            if rcid not in req_ids:
                req_ids.append(rcid)

    return BadcaseSuiteSpec(
        version=1,
        cases=tuple(merged_cases),
        all_case_ids=tuple(all_ids),
        required_priorities=tuple(prios or ["P0"]),
        required_case_ids=tuple(req_ids),
        name=suites[0].name or "stress-probes",
        description=suites[0].description,
        source_path=suites[0].source_path,
    )


def _load_probe_suite(
    config: StressRunConfig,
) -> tuple[BadcaseSuiteSpec, tuple[str, ...]]:
    suites: list[BadcaseSuiteSpec] = []
    resolved_groups: tuple[str, ...] = ()

    try:
        if config.cases_spec is not None:
            suites.append(config.cases_spec)
        elif config.cases_data is not None:
            suites.append(
                validate_badcase_spec(
                    config.cases_data,
                    case_ids=config.case_ids,
                    tags=config.tags,
                    required_priorities=config.required_priorities,
                    required_case_ids=config.required_case_ids,
                )
            )
        elif config.cases_path is not None:
            suites.append(
                load_badcase_file(
                    config.cases_path,
                    case_ids=config.case_ids,
                    tags=config.tags,
                    required_priorities=config.required_priorities,
                    required_case_ids=config.required_case_ids,
                )
            )

        if config.specialty_groups is not None:
            try:
                resolved_groups = resolve_groups(config.specialty_groups)
            except ValueError as exc:
                raise StressConfigError(str(exc)) from exc

            isolated = [g for g in resolved_groups if g in ISOLATED_ONLY_GROUPS]
            if isolated and not config.allow_isolated_specialty:
                raise StressConfigError(
                    "Specialty group(s) "
                    f"{', '.join(isolated)} are isolated-only ({', '.join(ISOLATED_ONLY_GROUPS)}) "
                    "and cannot run under A04 concurrent stress load; "
                    f"allowed A04-compatible groups: {', '.join(A04_COMPATIBLE_GROUPS)}"
                )

            generated = generate_specialty_cases(
                groups=resolved_groups,
                seed=config.seed,
                endpoint="/v1/chat/completions",
            )
            try:
                suite_dict = to_badcase_suite_dict(
                    generated,
                    name="stress-specialty",
                    required_priorities=tuple(config.required_priorities or ("P0",)),
                    required_case_ids=tuple(config.required_case_ids or ()),
                    include_custom_checker=bool(config.allow_custom_checker),
                )
            except ValueError as exc:
                raise StressConfigError(
                    "Selected specialty group(s) produced no A01-exportable HTTP "
                    "chat/completion probes (for example 'tokenizer' uses /tokenize "
                    "endpoints; use 'long_context_boundary' or 'streaming_thinking_tools', "
                    "or supply --cases)."
                ) from exc
            suites.append(
                validate_badcase_spec(
                    suite_dict,
                    case_ids=config.case_ids,
                    tags=config.tags,
                    required_priorities=config.required_priorities,
                    required_case_ids=config.required_case_ids,
                )
            )
    except BadcaseConfigError as exc:
        raise StressConfigError(str(exc)) from exc

    if not suites:
        raise StressConfigError(
            "Probe cases are required (--cases or --specialty-groups)"
        )

    merged = _merge_suites(
        suites,
        required_priorities=config.required_priorities,
        required_case_ids=config.required_case_ids,
    )
    return merged, resolved_groups


def _load_workload_requests(config: StressRunConfig) -> list[dict[str, Any]]:
    if config.workload_requests is not None:
        reqs = [dict(item) for item in config.workload_requests]
        if not reqs:
            raise StressConfigError("workload_requests must not be empty")
        return reqs

    if config.workload_path is not None:
        raw_path = str(config.workload_path)
        if raw_path != "-":
            matched = resolve_payload_files(raw_path)
            if not matched:
                raise StressConfigError(f"Workload file not found: {raw_path}")
        try:
            reqs = read_requests(raw_path)
        except Exception as exc:
            raise StressConfigError(
                f"Failed to load workload {raw_path!r}: {exc}"
            ) from exc
        if not reqs:
            raise StressConfigError(f"Workload file {raw_path!r} contains 0 requests")
        return reqs

    if config.prompt is not None or config.dataset is not None:
        ns = Namespace(
            payload_path=None,
            payload_regex_path=None,
            with_ts=False,
            prompt=config.prompt,
            dataset=config.dataset,
            input_len=config.input_len,
            output_len=config.output_len,
            num_requests=config.num_requests,
            random_range_ratio=1.0,
            cache_ratio=0.0,
            tokenizer=None,
            model=config.model,
            filter_constrained_grammar_requests=False,
        )
        try:
            reqs = perf_bench.load_requests(ns)
        except Exception as exc:
            raise StressConfigError(f"Failed to load workload: {exc}") from exc
        if not reqs:
            raise StressConfigError("Loaded background workload is empty")
        return reqs

    raise StressConfigError(
        "Background workload is required (--workload, --prompt, or --dataset)"
    )


def validate_stress_config(
    config: StressRunConfig,
) -> tuple[
    list[StressTierSpec], list[dict[str, Any]], BadcaseSuiteSpec, tuple[str, ...]
]:
    """Validate configuration pre-flight and return (tiers, workload, probe_suite, specialty_groups)."""
    if config.override_payload is not None and isinstance(config.override_payload, str):
        try:
            parse_override_payload(config.override_payload)
        except ValueError as exc:
            raise StressConfigError(f"Invalid override_payload: {exc}") from exc

    duration_s = parse_duration_seconds(config.duration_s, field_name="duration")
    probe_interval_s = parse_duration_seconds(
        config.probe_interval_s, field_name="probe_interval"
    )
    parse_duration_seconds(config.probe_timeout_s, field_name="probe_timeout")
    parse_duration_seconds(config.request_timeout_s, field_name="request_timeout")
    parse_duration_seconds(
        config.drain_timeout_s, field_name="drain_timeout", allow_zero=True
    )
    parse_duration_seconds(config.window_bucket_s, field_name="window_bucket_s")

    if isinstance(config.probe_concurrency, bool) or int(config.probe_concurrency) < 1:
        raise StressConfigError(
            f"probe_concurrency must be >= 1, got {config.probe_concurrency!r}"
        )
    if config.probe_mode not in ("all", "round_robin"):
        raise StressConfigError(
            f"probe_mode must be 'all' or 'round_robin', got {config.probe_mode!r}"
        )
    if config.total_inflight_cap is not None and (
        isinstance(config.total_inflight_cap, bool)
        or int(config.total_inflight_cap) < 1
    ):
        raise StressConfigError(
            f"total_inflight_cap must be >= 1, got {config.total_inflight_cap!r}"
        )
    if isinstance(config.warmup_requests, bool) or int(config.warmup_requests) < 0:
        raise StressConfigError(
            f"warmup_requests must be >= 0, got {config.warmup_requests!r}"
        )
    if isinstance(config.min_valid_probes, bool) or int(config.min_valid_probes) < 1:
        raise StressConfigError(
            f"min_valid_probes must be >= 1, got {config.min_valid_probes!r}"
        )
    if (
        isinstance(config.min_overlap_probes, bool)
        or int(config.min_overlap_probes) < 1
    ):
        raise StressConfigError(
            f"min_overlap_probes must be >= 1, got {config.min_overlap_probes!r}"
        )
    if (
        isinstance(config.probe_queue_maxsize, bool)
        or int(config.probe_queue_maxsize) < 1
    ):
        raise StressConfigError(
            f"probe_queue_maxsize must be >= 1, got {config.probe_queue_maxsize!r}"
        )
    if (
        isinstance(config.burstiness, bool)
        or not math.isfinite(float(config.burstiness))
        or float(config.burstiness) < 0.0
    ):
        raise StressConfigError(
            f"burstiness must be finite >= 0, got {config.burstiness!r}"
        )

    if config.repro_rate_threshold is not None:
        if (
            isinstance(config.repro_rate_threshold, bool)
            or not math.isfinite(float(config.repro_rate_threshold))
            or float(config.repro_rate_threshold) < 0.0
            or float(config.repro_rate_threshold) > 1.0
        ):
            raise StressConfigError(
                f"repro_rate_threshold must be in [0.0, 1.0], got {config.repro_rate_threshold!r}"
            )

    mc_values: list[int | None]
    if config.max_concurrency is None:
        mc_values = [None] if config.qps is not None else [1]
    elif isinstance(config.max_concurrency, (int, float)) and not isinstance(
        config.max_concurrency, bool
    ):
        val = int(config.max_concurrency)
        if val < 1:
            raise StressConfigError(f"max_concurrency values must be >= 1, got {val!r}")
        mc_values = [val]
    else:
        mc_values = list(config.max_concurrency)
        if not mc_values:
            raise StressConfigError("max_concurrency cannot be empty")
        for val in mc_values:
            if val is not None and (isinstance(val, bool) or int(val) < 1):
                raise StressConfigError(
                    f"max_concurrency values must be >= 1, got {val!r}"
                )

    qps_values: list[float | None]
    if config.qps is None:
        qps_values = [None]
    elif isinstance(config.qps, (int, float)) and not isinstance(config.qps, bool):
        rate = float(config.qps)
        if not math.isfinite(rate) or rate <= 0.0:
            raise StressConfigError(f"qps values must be finite > 0, got {rate!r}")
        qps_values = [rate]
    else:
        raw_qps = list(config.qps)
        if not raw_qps:
            raise StressConfigError("qps cannot be empty")
        qps_values = []
        for rate in raw_qps:
            if (
                isinstance(rate, bool)
                or not math.isfinite(float(rate))
                or float(rate) <= 0.0
            ):
                raise StressConfigError(f"qps values must be finite > 0, got {rate!r}")
            qps_values.append(float(rate))

    tiers: list[StressTierSpec] = []
    seen_pairs: set[tuple[int | None, float | None]] = set()
    probe_conc = int(config.probe_concurrency)
    tier_idx = 0
    for qps_val in qps_values:
        for mc_val in mc_values:
            norm_mc = int(mc_val) if mc_val is not None else None
            pair = (norm_mc, qps_val)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            tier_idx += 1
            if qps_val is not None and norm_mc is not None:
                label = f"qps{qps_val:g}-c{norm_mc}"
            elif qps_val is not None:
                label = f"qps{qps_val:g}"
            else:
                label = f"c{norm_mc}"
            eff_cap = (
                int(config.total_inflight_cap)
                if config.total_inflight_cap is not None
                else (norm_mc + probe_conc if norm_mc is not None else None)
            )
            tiers.append(
                StressTierSpec(
                    tier_index=tier_idx,
                    tier_label=label,
                    max_concurrency=norm_mc,
                    qps=qps_val,
                    duration_s=duration_s,
                    total_inflight_cap=eff_cap,
                )
            )

    suite, resolved_groups = _load_probe_suite(config)
    workload = _load_workload_requests(config)
    # Touch probe_interval_s to keep signature clean
    _ = probe_interval_s
    return tiers, workload, suite, resolved_groups


def _redact_strings(value: Any, secrets: Sequence[str]) -> Any:
    if isinstance(value, str):
        return redact_log_text(value, secrets)
    if isinstance(value, Mapping):
        return {str(k): _redact_strings(v, secrets) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_strings(item, secrets) for item in value]
    if isinstance(value, tuple):
        return [_redact_strings(item, secrets) for item in value]
    return value


def _build_redacted_payload_snapshot(
    case: BadcaseSpec,
    *,
    model: str | None,
    override_payload: str | Mapping[str, Any] | None,
    api_key: str,
    extra_secrets: Sequence[str] = (),
) -> dict[str, Any]:
    if case.turns:
        first = case.turns[0]
        raw_p = (
            copy.deepcopy(first.payload)
            if first.payload is not None
            else {"messages": [{"role": "user", "content": first.user or ""}]}
        )
        stream_val = first.stream if first.stream is not None else case.stream
        ep = first.endpoint or case.endpoint
    else:
        raw_p = copy.deepcopy(case.payload or {})
        stream_val = case.stream
        ep = case.endpoint

    prepared = prepare_payload(
        raw_p,
        model=model,
        override_payload=override_payload,
        stream=stream_val,
    )
    redacted = redact_secrets(
        {
            "case_id": case.case_id,
            "endpoint": ep,
            "stream": stream_val,
            "turn_count": len(case.turns) if case.turns else 1,
            "payload": prepared,
        }
    )
    sec_list = list(dict.fromkeys([api_key, *extra_secrets]))
    return sanitize_json_value(_redact_strings(redacted, sec_list))


def _build_probe_response_summary(
    norm_resp: NormalizedResponse | None,
    *,
    api_key: str,
    extra_secrets: Sequence[str] = (),
) -> dict[str, Any] | None:
    if norm_resp is None:
        return None
    tool_names: list[str] = []
    for tc in norm_resp.tool_calls or []:
        if isinstance(tc, Mapping):
            fn = tc.get("function")
            if isinstance(fn, Mapping) and fn.get("name"):
                tool_names.append(str(fn["name"]))
    preview_raw = (norm_resp.content or "")[:160]
    sec_list = list(dict.fromkeys([api_key, *extra_secrets]))
    preview = redact_log_text(preview_raw, sec_list) if preview_raw else ""
    return sanitize_json_value(
        {
            "http_status": norm_resp.http_status,
            "finish_reason": norm_resp.finish_reason,
            "content_length": len(norm_resp.content or ""),
            "content_digest": compute_text_digest(norm_resp.content or ""),
            "reasoning_length": len(norm_resp.reasoning_content or ""),
            "tool_call_count": len(norm_resp.tool_calls or []),
            "tool_call_names": tool_names,
            "content_preview": preview,
        }
    )


async def _emit_progress(
    progress_cb: Callable[[dict[str, Any]], Any] | None,
    payload: dict[str, Any],
) -> None:
    if progress_cb is None:
        return
    try:
        res = progress_cb(payload)
        if inspect.isawaitable(res):
            await res
    except Exception:
        pass


def _build_sanitized_config_snapshot(
    config: StressRunConfig,
    tiers: Sequence[StressTierSpec],
    resolved_groups: Sequence[str],
    workload_count: int,
) -> dict[str, Any]:
    sampling = sanitize_sampling_params(config.override_payload)
    return sanitize_json_value(
        {
            "base_url": config.base_url,
            "model": config.model,
            "label": config.label,
            "service_version": config.service_version,
            "seed": config.seed,
            "duration_s": parse_duration_seconds(config.duration_s),
            "probe_interval_s": parse_duration_seconds(config.probe_interval_s),
            "probe_concurrency": int(config.probe_concurrency),
            "probe_mode": config.probe_mode,
            "total_inflight_cap": config.total_inflight_cap,
            "warmup_requests": int(config.warmup_requests),
            "probe_timeout_s": parse_duration_seconds(config.probe_timeout_s),
            "request_timeout_s": parse_duration_seconds(config.request_timeout_s),
            "drain_timeout_s": parse_duration_seconds(
                config.drain_timeout_s, allow_zero=True
            ),
            "window_bucket_s": parse_duration_seconds(config.window_bucket_s),
            "workload_count": workload_count,
            "specialty_groups": list(resolved_groups),
            "allow_isolated_specialty": bool(config.allow_isolated_specialty),
            "allow_custom_checker": bool(config.allow_custom_checker),
            "min_valid_probes": int(config.min_valid_probes),
            "min_overlap_probes": int(config.min_overlap_probes),
            "repro_rate_threshold": config.repro_rate_threshold,
            "override_params": sampling,
            "tiers": [
                {
                    "tier_index": t.tier_index,
                    "tier_label": t.tier_label,
                    "max_concurrency": t.max_concurrency,
                    "qps": t.qps,
                    "duration_s": t.duration_s,
                    "total_inflight_cap": t.total_inflight_cap,
                }
                for t in tiers
            ],
        }
    )


def _summarize_background_tier(
    outputs: Sequence[OutputMetric],
    duration_s: float,
    tier: StressTierSpec,
) -> dict[str, Any]:
    eff_duration = max(float(duration_s), 1e-9)
    eff_rate = tier.qps if tier.qps is not None else float("inf")
    stats = _OutputStats(
        list(outputs),
        eff_duration,
        tier.max_concurrency,
        eff_rate,
        label=tier.tier_label,
        ts=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    yaml_rec = stats.build_yaml_record()
    summary_part = dict(yaml_rec.get("summary") or {})
    metrics_part = dict(yaml_rec.get("metrics") or {})

    total = int(summary_part.get("total_requests") or 0)
    succeeded = int(summary_part.get("successful_requests") or 0)
    failed = int(summary_part.get("failed_requests") or 0)
    failure_rate = (failed / total) if total > 0 else None

    return sanitize_json_value(
        {
            "total_requests": total,
            "successful_requests": succeeded,
            "failed_requests": failed,
            "failure_rate": (
                round(failure_rate, 6) if failure_rate is not None else None
            ),
            "truncated_requests": int(summary_part.get("truncated_requests") or 0),
            "status": str(summary_part.get("status") or "error"),
            "duration_s": round(eff_duration, 6),
            "request_throughput_rps": summary_part.get("request_throughput_rps"),
            "input_throughput_tps": summary_part.get("input_throughput_tps"),
            "output_throughput_tps": summary_part.get("output_throughput_tps"),
            "total_token_throughput_tps": summary_part.get(
                "total_token_throughput_tps"
            ),
            "total_prompt_tokens": int(summary_part.get("total_prompt_tokens") or 0),
            "total_completion_tokens": int(
                summary_part.get("total_completion_tokens") or 0
            ),
            "ttft_ms": metrics_part.get("ttft_ms"),
            "tpot_ms": metrics_part.get("tpot_ms"),
            "itl_ms": metrics_part.get("itl_ms"),
            "latency_ms": metrics_part.get("latency_ms"),
        }
    )


def _summarize_overall_background(
    all_bg_outputs: Sequence[OutputMetric],
    total_duration_s: float,
) -> dict[str, Any]:
    eff_duration = max(float(total_duration_s), 1e-9)
    stats = _OutputStats(
        list(all_bg_outputs),
        eff_duration,
        None,
        float("inf"),
        label="overall",
        ts=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    yaml_rec = stats.build_yaml_record()
    summary_part = dict(yaml_rec.get("summary") or {})
    metrics_part = dict(yaml_rec.get("metrics") or {})

    total = int(summary_part.get("total_requests") or 0)
    succeeded = int(summary_part.get("successful_requests") or 0)
    failed = int(summary_part.get("failed_requests") or 0)
    failure_rate = (failed / total) if total > 0 else None

    return sanitize_json_value(
        {
            "total_requests": total,
            "successful_requests": succeeded,
            "failed_requests": failed,
            "failure_rate": (
                round(failure_rate, 6) if failure_rate is not None else None
            ),
            "truncated_requests": int(summary_part.get("truncated_requests") or 0),
            "status": str(summary_part.get("status") or "error"),
            "duration_s": round(eff_duration, 6),
            "request_throughput_rps": summary_part.get("request_throughput_rps"),
            "input_throughput_tps": summary_part.get("input_throughput_tps"),
            "output_throughput_tps": summary_part.get("output_throughput_tps"),
            "total_token_throughput_tps": summary_part.get(
                "total_token_throughput_tps"
            ),
            "total_prompt_tokens": int(summary_part.get("total_prompt_tokens") or 0),
            "total_completion_tokens": int(
                summary_part.get("total_completion_tokens") or 0
            ),
            "ttft_ms": metrics_part.get("ttft_ms"),
            "tpot_ms": metrics_part.get("tpot_ms"),
            "itl_ms": metrics_part.get("itl_ms"),
            "latency_ms": metrics_part.get("latency_ms"),
        }
    )


def _compute_failure_windows(
    probe_rows: Sequence[Mapping[str, Any]],
    *,
    window_bucket_s: float,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, str, int], list[Mapping[str, Any]]] = {}
    for row in probe_rows:
        t_idx = int(row.get("tier_index") or 1)
        t_lbl = str(row.get("tier_label") or f"tier-{t_idx}")
        wb = int(row.get("window_bucket") or 0)
        grouped.setdefault((t_idx, t_lbl, wb), []).append(row)

    windows: list[dict[str, Any]] = []
    for (t_idx, t_lbl, wb), rows in sorted(grouped.items()):
        assertion_fails = sum(
            1
            for r in rows
            if r.get("failure_type") == "assertion_failed" or r.get("passed") is False
        )
        req_errors = sum(1 for r in rows if r.get("failure_type") == "request_error")
        chk_errors = sum(1 for r in rows if r.get("failure_type") == "checker_error")
        unverif = sum(1 for r in rows if r.get("failure_type") == "unverifiable")
        if assertion_fails + req_errors + chk_errors + unverif == 0:
            continue

        ts_vals = [float(r["ts_unix"]) for r in rows if r.get("ts_unix") is not None]
        bg_vals = [int(r.get("bg_inflight_at_dispatch") or 0) for r in rows]
        peak_vals = [int(r.get("bg_inflight_peak_during_probe") or 0) for r in rows]
        failed_rows = [
            r
            for r in rows
            if r.get("failure_type")
            in ("assertion_failed", "request_error", "checker_error", "unverifiable")
            or r.get("passed") is False
        ]
        windows.append(
            {
                "tier_index": t_idx,
                "tier_label": t_lbl,
                "window_bucket": wb,
                "window_label": f"{t_lbl}:w{wb}",
                "offset_start_s": round(wb * window_bucket_s, 3),
                "offset_end_s": round((wb + 1) * window_bucket_s, 3),
                "ts_start_unix": min(ts_vals) if ts_vals else None,
                "ts_end_unix": max(ts_vals) if ts_vals else None,
                "probe_count": len(rows),
                "assertion_failures": assertion_fails,
                "request_errors": req_errors,
                "checker_errors": chk_errors,
                "unverifiable_count": unverif,
                "case_ids": sorted(
                    {str(r.get("case_id")) for r in failed_rows if r.get("case_id")}
                ),
                "request_ids": [
                    str(r["request_id"]) for r in failed_rows if r.get("request_id")
                ],
                "bg_inflight_at_dispatch_min": min(bg_vals) if bg_vals else 0,
                "bg_inflight_at_dispatch_max": max(bg_vals) if bg_vals else 0,
                "bg_inflight_peak_during_probe_max": max(peak_vals) if peak_vals else 0,
            }
        )
    return windows


def _compute_tier_coverage(
    suite: BadcaseSuiteSpec,
    probe_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    req_prios = set(suite.required_priorities)
    explicit_req = set(suite.required_case_ids)
    all_case_ids = [c.case_id for c in suite.cases]
    required_ids = sorted(
        c.case_id
        for c in suite.cases
        if c.priority in req_prios or c.case_id in explicit_req
    )

    covered = sorted({str(r["case_id"]) for r in probe_rows if r.get("case_id")})
    valid_covered = sorted(
        {
            str(r["case_id"])
            for r in probe_rows
            if r.get("case_id")
            and r.get("failure_type")
            not in ("request_error", "checker_error", "skipped")
        }
    )
    missing = [cid for cid in all_case_ids if cid not in covered]
    missing_req = [cid for cid in required_ids if cid not in valid_covered]
    total = len(all_case_ids)

    return sanitize_json_value(
        {
            "selected_cases": total,
            "probed_cases": len(covered),
            "valid_probed_cases": len(valid_covered),
            "coverage_ratio": round(len(covered) / total, 4) if total > 0 else None,
            "valid_coverage_ratio": (
                round(len(valid_covered) / total, 4) if total > 0 else None
            ),
            "covered_case_ids": covered,
            "valid_covered_case_ids": valid_covered,
            "missing_case_ids": missing,
            "required_case_ids": required_ids,
            "missing_required_case_ids": missing_req,
        }
    )


def _extract_first_failure_info(
    probe_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    first_assertion_row: Mapping[str, Any] | None = None
    first_any_row: Mapping[str, Any] | None = None
    for row in probe_rows:
        ft = str(row.get("failure_type") or "ok")
        if ft == "assertion_failed" or row.get("passed") is False:
            first_assertion_row = row
            break
        if ft != "ok" and first_any_row is None:
            first_any_row = row

    chosen = first_assertion_row or first_any_row
    if chosen is None:
        return {
            "first_failure_payload": None,
            "first_failure_request_id": None,
            "first_failure_case_id": None,
            "first_failure_tier": None,
            "first_failure_window_bucket": None,
            "first_failure_bg_inflight_at_dispatch": None,
            "first_failure_type": None,
        }
    return {
        "first_failure_payload": chosen.get("failure_payload"),
        "first_failure_request_id": chosen.get("request_id"),
        "first_failure_case_id": chosen.get("case_id"),
        "first_failure_tier": chosen.get("tier_label"),
        "first_failure_window_bucket": chosen.get("window_bucket"),
        "first_failure_bg_inflight_at_dispatch": chosen.get("bg_inflight_at_dispatch"),
        "first_failure_type": chosen.get("failure_type"),
    }


def _summarize_tier(
    *,
    tier: StressTierSpec,
    suite: BadcaseSuiteSpec,
    bg_outputs: Sequence[OutputMetric],
    probe_rows: Sequence[Mapping[str, Any]],
    actual_duration_s: float,
    drain_duration_s: float,
    incomplete_drain: bool,
    stragglers_cancelled: int,
    issued_bg_requests: int,
    issued_probe_requests: int,
    issued_probe_attempts: int,
    observed_peak_bg_inflight: int,
    observed_peak_total_inflight: int,
    missed_probe_intervals: int,
    min_valid_probes: int,
    min_overlap_probes: int,
    repro_rate_threshold: float | None,
    window_bucket_s: float,
    cancelled: bool,
) -> dict[str, Any]:
    bg_metrics = _summarize_background_tier(bg_outputs, actual_duration_s, tier)
    fault_counts = count_faults_by_type(probe_rows)
    denom = fault_counts["denominators"]

    sent_probes = int(denom["sent_attempts"])
    valid_probes = int(denom["valid_attempts"])
    judged_probes = int(denom["judged_attempts"])
    passed_probes = int(denom["passed_attempts"])
    assertion_failed = int(denom["assertion_failed_attempts"])
    request_errors = int(denom["request_errors"])
    timeout_errors = int(denom["timeout_errors"])
    checker_errors = int(denom["checker_errors"])
    unverifiable_probes = int(denom["unverifiable_attempts"])
    observed_only_probes = int(denom["observed_only_attempts"])

    probe_accuracy = (
        round(passed_probes / judged_probes, 6) if judged_probes > 0 else None
    )

    overlap_count = sum(
        1 for r in probe_rows if int(r.get("bg_inflight_at_dispatch") or 0) > 0
    )
    valid_overlap_count = sum(
        1
        for r in probe_rows
        if int(r.get("bg_inflight_at_dispatch") or 0) > 0
        and r.get("failure_type") not in ("request_error", "checker_error", "skipped")
    )
    overlap_during_probe_count = sum(
        1 for r in probe_rows if int(r.get("bg_inflight_peak_during_probe") or 0) > 0
    )
    zero_overlap = overlap_count == 0

    coverage = _compute_tier_coverage(suite, probe_rows)
    failure_windows = _compute_failure_windows(
        probe_rows, window_bucket_s=window_bucket_s
    )
    first_fail = _extract_first_failure_info(probe_rows)

    bg_all_failed = (
        bg_metrics["total_requests"] == 0 or bg_metrics["successful_requests"] == 0
    )

    incomplete_reasons: list[str] = []
    if cancelled:
        incomplete_reasons.append("cancelled")
    if incomplete_drain:
        incomplete_reasons.append(
            f"incomplete_drain (stragglers_cancelled={stragglers_cancelled})"
        )
    if bg_all_failed:
        incomplete_reasons.append("background_all_failed")
    if zero_overlap:
        incomplete_reasons.append(
            "zero_overlap (no probe dispatched while bg_inflight > 0)"
        )
    elif valid_overlap_count < min_overlap_probes:
        incomplete_reasons.append(
            f"insufficient_overlap (valid_overlap_count={valid_overlap_count} < {min_overlap_probes})"
        )
    if valid_probes == 0:
        incomplete_reasons.append("zero_valid_probes")
    elif valid_probes < min_valid_probes:
        incomplete_reasons.append(
            f"insufficient_valid_probes (valid_probes={valid_probes} < {min_valid_probes})"
        )
    if request_errors > 0:
        incomplete_reasons.append(f"probe_request_errors={request_errors}")
    if checker_errors > 0:
        incomplete_reasons.append(f"probe_checker_errors={checker_errors}")
    if unverifiable_probes > 0:
        incomplete_reasons.append(f"probe_unverifiable={unverifiable_probes}")
    if judged_probes == 0 and valid_probes > 0:
        incomplete_reasons.append("observed_only_probes (no judged assertions)")
    if coverage["missing_required_case_ids"]:
        incomplete_reasons.append(
            f"missing_required_cases={','.join(coverage['missing_required_case_ids'])}"
        )

    required_failed = any(
        bool(r.get("required"))
        and (r.get("failure_type") == "assertion_failed" or r.get("passed") is False)
        for r in probe_rows
    )
    a_rate = denom["assertion_failure_rate"]
    if repro_rate_threshold is None or repro_rate_threshold <= 0.0:
        threshold_failed = assertion_failed > 0
    else:
        threshold_failed = a_rate is not None and a_rate >= float(repro_rate_threshold)
    assertion_gate_failed = required_failed or threshold_failed

    if incomplete_reasons:
        if cancelled:
            tier_status = "cancelled"
        elif bg_all_failed and valid_probes == 0:
            tier_status = "error"
        else:
            tier_status = "incomplete"
        tier_passed: bool | None = None
        tier_exit_code = 2
    elif assertion_gate_failed:
        tier_status = "ok"
        tier_passed = False
        tier_exit_code = 1
    else:
        tier_status = "ok"
        tier_passed = True
        tier_exit_code = 0

    probe_metrics = {
        "probe_accuracy": probe_accuracy,
        "assertion_failure_rate": a_rate,
        "assertion_failure_ratio": denom["assertion_failure_ratio"],
        "assertion_failure_rate_pct": denom["assertion_failure_rate_pct"],
        "sent_probes": sent_probes,
        "valid_probes": valid_probes,
        "judged_probes": judged_probes,
        "passed_probes": passed_probes,
        "assertion_failed_probes": assertion_failed,
        "request_errors": request_errors,
        "timeout_errors": timeout_errors,
        "checker_errors": checker_errors,
        "unverifiable_probes": unverifiable_probes,
        "observed_only_probes": observed_only_probes,
        "repro_count": assertion_failed,
        **first_fail,
        "tier_coverage": coverage,
        "failure_windows": failure_windows,
        "fault_counts": fault_counts,
    }

    return sanitize_json_value(
        {
            "tier_index": tier.tier_index,
            "tier_label": tier.tier_label,
            "max_concurrency": tier.max_concurrency,
            "qps": tier.qps,
            "duration_s": tier.duration_s,
            "actual_duration_s": round(actual_duration_s, 6),
            "drain_duration_s": round(drain_duration_s, 6),
            "incomplete_drain": incomplete_drain,
            "stragglers_cancelled": stragglers_cancelled,
            "total_inflight_cap": tier.total_inflight_cap,
            "status": tier_status,
            "passed": tier_passed,
            "exit_code": tier_exit_code,
            "incomplete_reasons": incomplete_reasons,
            "counters": {
                "issued_bg_requests": issued_bg_requests,
                "issued_probe_requests": issued_probe_requests,
                "issued_probe_attempts": issued_probe_attempts,
                "observed_peak_bg_inflight": observed_peak_bg_inflight,
                "observed_peak_total_inflight": observed_peak_total_inflight,
                "missed_probe_intervals": missed_probe_intervals,
            },
            "overlap_proof": {
                "overlap_count": overlap_count,
                "valid_overlap_count": valid_overlap_count,
                "overlap_during_probe_count": overlap_during_probe_count,
                "zero_overlap": zero_overlap,
            },
            "background_metrics": bg_metrics,
            "probe_metrics": probe_metrics,
        }
    )


async def _execute_probe_attempt(
    session: aiohttp.ClientSession,
    *,
    probe_sem: asyncio.Semaphore,
    total_sem: asyncio.Semaphore | None,
    stop_dispatch_event: asyncio.Event,
    cancel_event: Any,
    counters: StressRuntimeCounters,
    case: BadcaseSpec,
    is_required: bool,
    run_id: str,
    tier: StressTierSpec,
    tier_start_mono: float,
    probe_seq: int,
    window_bucket_s: float,
    base_url: str,
    api_key: str,
    model: str | None,
    override_payload: str | Mapping[str, Any] | None,
    allow_custom_checker: bool,
    extra_secrets: Sequence[str] = (),
) -> dict[str, Any] | None:
    """Execute one badcase probe attempt with exact dispatch-time load instrumentation."""
    probe_key = f"t{tier.tier_index}-p{probe_seq}-{case.case_id}"
    request_id = f"{run_id}-t{tier.tier_index}-p{probe_seq}-{case.case_id}"
    attempt_id = request_id
    redaction_secrets = list(dict.fromkeys([api_key, *extra_secrets]))

    async with AsyncExitStack() as stack:
        await stack.enter_async_context(probe_sem)
        if total_sem is not None:
            await stack.enter_async_context(total_sem)

        if stop_dispatch_event.is_set() or _is_cancelled(cancel_event):
            return None

        dispatch_mono = _monotonic()
        ts_unix = time.time()
        offset_s = max(0.0, dispatch_mono - tier_start_mono)
        window_bucket = int(offset_s // window_bucket_s)
        bg_at_dispatch, probe_at_dispatch = counters.on_probe_dispatch(probe_key)
        probe_start_perf = time.perf_counter()

        try:
            context = {
                "case_id": case.case_id,
                "priority": case.priority,
                "round": tier.tier_index,
                "attempt": probe_seq,
                "run_id": run_id,
                "tier_label": tier.tier_label,
            }

            if not case.turns:
                assert case.payload is not None
                counters.on_probe_http_dispatch()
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
                probe_latency_ms = (time.perf_counter() - probe_start_perf) * 1000.0
                assertions = evaluate_assertions(
                    norm_resp,
                    case.assert_rules,
                    allow_custom_checker=allow_custom_checker,
                    custom_checker=case.custom_checker,
                    checker_timeout_s=case.checker_timeout_s,
                    context=context,
                )
                status, passed, failure_type = _classify_assertions(assertions)
                turn_records: list[dict[str, Any]] = []
                last_http_status = norm_resp.http_status
                first_error_msg = norm_resp.error_message
                last_norm_resp: NormalizedResponse | None = norm_resp
            else:
                history: list[dict[str, Any]] = []
                turn_records = []
                all_assertions: list[AssertionResult] = []
                prior_failed = False
                last_http_status = None
                first_error_msg = None
                last_norm_resp = None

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

                    turn_req_id = f"{request_id}-turn{t_idx}"
                    turn_payload = _build_turn_payload(turn, t_idx, history)
                    turn_endpoint = turn.endpoint or case.endpoint
                    turn_stream = (
                        turn.stream if turn.stream is not None else case.stream
                    )
                    counters.on_probe_http_dispatch()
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
                    last_norm_resp = norm_resp
                    last_http_status = norm_resp.http_status
                    if norm_resp.error_message and first_error_msg is None:
                        first_error_msg = norm_resp.error_message

                    _append_assistant_history(history, norm_resp)
                    turn_ctx = {**context, "turn_index": t_idx}
                    t_assertions = evaluate_assertions(
                        norm_resp,
                        turn.assert_rules,
                        allow_custom_checker=allow_custom_checker,
                        custom_checker=turn.custom_checker,
                        checker_timeout_s=turn.checker_timeout_s
                        or case.checker_timeout_s,
                        context=turn_ctx,
                    )
                    if t_idx == len(case.turns) - 1 and (
                        case.assert_rules or case.custom_checker
                    ):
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
                            "assertions": [
                                _serialize_assertion(a) for a in t_assertions
                            ],
                        }
                    )
                    if t_ft in ("assertion_failed", "request_error", "checker_error"):
                        prior_failed = True

                probe_latency_ms = (time.perf_counter() - probe_start_perf) * 1000.0
                assertions = all_assertions
                status, passed, failure_type = _classify_assertions(assertions)
        finally:
            peak_bg_during_probe = counters.on_probe_finish(probe_key)

    eff_conc = tier.max_concurrency if tier.max_concurrency is not None else 1
    row: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "request_id": request_id,
        "tier_index": tier.tier_index,
        "tier_label": tier.tier_label,
        "tier_concurrency": tier.max_concurrency,
        "tier_qps": tier.qps,
        "max_concurrency": eff_conc,
        "concurrency_level": eff_conc,
        "round": tier.tier_index,
        "attempt": probe_seq,
        "case_id": case.case_id,
        "priority": case.priority,
        "required": is_required,
        "tags": list(case.tags),
        "endpoint": case.endpoint,
        "stream": case.stream,
        "ts_unix": round(ts_unix, 6),
        "offset_s": round(offset_s, 6),
        "window_bucket": window_bucket,
        "bg_inflight_at_dispatch": bg_at_dispatch,
        "bg_inflight_peak_during_probe": peak_bg_during_probe,
        "probe_inflight_at_dispatch": probe_at_dispatch,
        "overlapped": bg_at_dispatch > 0,
        "probe_latency_ms": round(probe_latency_ms, 3),
        "latency_ms": round(probe_latency_ms, 3),
        "request_digest": case.request_digest,
        "rule_digest": case.rule_digest,
        "status": status,
        "passed": passed,
        "failure_type": failure_type,
        "http_status": last_http_status,
        "error_message": (
            redact_log_text(first_error_msg, redaction_secrets)
            if first_error_msg
            else None
        ),
        "response_summary": _build_probe_response_summary(
            last_norm_resp, api_key=api_key, extra_secrets=redaction_secrets
        ),
        "assertions": [_serialize_assertion(a) for a in assertions],
    }
    if turn_records:
        row["turns"] = turn_records
    if failure_type != "ok" or passed is False:
        row["failure_payload"] = _build_redacted_payload_snapshot(
            case,
            model=model,
            override_payload=override_payload,
            api_key=api_key,
            extra_secrets=redaction_secrets,
        )
    return sanitize_json_value(row)


def _write_jsonl_line(fh: Any, record: Mapping[str, Any]) -> None:
    fh.write(json.dumps(sanitize_json_value(record), ensure_ascii=False) + "\n")
    fh.flush()


async def _cancel_and_gather(tasks: Sequence[asyncio.Task[Any]]) -> None:
    pending = [t for t in tasks if not t.done()]
    for task in pending:
        task.cancel()
    if pending:
        try:
            await asyncio.shield(asyncio.gather(*pending, return_exceptions=True))
        except asyncio.CancelledError:
            await asyncio.gather(*pending, return_exceptions=True)


async def _run_warmup_phase(
    config: StressRunConfig,
    *,
    workload_requests: Sequence[Mapping[str, Any]],
    bg_request_url: str,
    parsed_override: Any,
    counters: StressRuntimeCounters,
    first_tier_concurrency: int | None,
    cancel_event: Any,
) -> dict[str, Any]:
    requested = int(config.warmup_requests)
    if requested <= 0:
        return summarize_warmup_outputs(None, enabled=False, mode="once", requested=0)
    if _is_cancelled(cancel_event):
        return summarize_warmup_outputs(
            [], enabled=True, mode="once", requested=requested
        )

    warmup_payloads = [
        copy.deepcopy(workload_requests[idx % len(workload_requests)])
        for idx in range(requested)
    ]
    worker_count = min(requested, max(1, first_tier_concurrency or 8))
    req_timeout = parse_duration_seconds(
        config.request_timeout_s, field_name="request_timeout"
    )
    bg_fn = config.bg_request_fn or perf_bench.request_func

    queue: asyncio.Queue[Mapping[str, Any] | None] = asyncio.Queue()
    for p in warmup_payloads:
        queue.put_nowait(p)
    for _ in range(worker_count):
        queue.put_nowait(None)

    outputs: list[OutputMetric] = []
    session_kwargs: dict[str, Any] = {}
    if config.headers:
        session_kwargs["extra_headers"] = config.headers
    session = _create_bench_client_session(
        max_concurrency=worker_count,
        api_key=config.api_key,
        request_timeout=req_timeout,
        **session_kwargs,
    )

    async def warmup_worker() -> None:
        while True:
            item = await queue.get()
            try:
                if item is None or _is_cancelled(cancel_event):
                    return
                prepared = prepare_payload(dict(item), config.model, parsed_override)
                counters.on_warmup_dispatch()
                out = await bg_fn(session, bg_request_url, prepared)
                outputs.append(out)
            finally:
                queue.task_done()

    workers = [asyncio.create_task(warmup_worker()) for _ in range(worker_count)]
    try:
        async with session:
            while not all(w.done() for w in workers):
                if _is_cancelled(cancel_event):
                    await _cancel_and_gather(workers)
                    break
                await asyncio.sleep(0.02)
            await asyncio.gather(*workers)
    except asyncio.CancelledError:
        await _cancel_and_gather(workers)
        raise
    finally:
        await _cancel_and_gather(workers)

    return summarize_warmup_outputs(
        outputs,
        enabled=True,
        mode="once",
        requested=requested,
    )


def _aggregate_overall_summary(
    *,
    run_id: str,
    config: StressRunConfig,
    tiers: Sequence[StressTierSpec],
    tier_summaries: Sequence[dict[str, Any]],
    suite: BadcaseSuiteSpec,
    resolved_groups: Sequence[str],
    workload_count: int,
    counters: StressRuntimeCounters,
    warmup_info: Mapping[str, Any],
    all_bg_outputs: Sequence[OutputMetric],
    all_probe_rows: Sequence[Mapping[str, Any]],
    total_tier_duration_s: float,
    cancelled: bool,
    error_message: str | None,
    result_dir: Path,
    expected_file: Path,
    probes_file: Path,
    background_file: Path,
) -> dict[str, Any]:
    window_bucket_s = parse_duration_seconds(
        config.window_bucket_s, field_name="window_bucket_s"
    )
    overall_bg = _summarize_overall_background(all_bg_outputs, total_tier_duration_s)
    fault_counts = count_faults_by_type(all_probe_rows)
    denom = fault_counts["denominators"]

    sent_probes = int(denom["sent_attempts"])
    valid_probes = int(denom["valid_attempts"])
    judged_probes = int(denom["judged_attempts"])
    passed_probes = int(denom["passed_attempts"])
    assertion_failed = int(denom["assertion_failed_attempts"])
    request_errors = int(denom["request_errors"])
    timeout_errors = int(denom["timeout_errors"])
    checker_errors = int(denom["checker_errors"])
    unverifiable_probes = int(denom["unverifiable_attempts"])
    observed_only_probes = int(denom["observed_only_attempts"])

    probe_accuracy = (
        round(passed_probes / judged_probes, 6) if judged_probes > 0 else None
    )
    overlap_count = sum(
        1 for r in all_probe_rows if int(r.get("bg_inflight_at_dispatch") or 0) > 0
    )
    valid_overlap_count = sum(
        1
        for r in all_probe_rows
        if int(r.get("bg_inflight_at_dispatch") or 0) > 0
        and r.get("failure_type") not in ("request_error", "checker_error", "skipped")
    )
    tiers_with_zero_overlap = [
        ts["tier_label"] for ts in tier_summaries if ts["overlap_proof"]["zero_overlap"]
    ]
    zero_overlap = overlap_count == 0 or bool(tiers_with_zero_overlap)

    tier_cov_map = {
        ts["tier_label"]: ts["probe_metrics"]["tier_coverage"] for ts in tier_summaries
    }
    overall_cov = _compute_tier_coverage(suite, all_probe_rows)
    failure_windows = _compute_failure_windows(
        all_probe_rows, window_bucket_s=window_bucket_s
    )
    first_fail = _extract_first_failure_info(all_probe_rows)

    incomplete_reasons: list[str] = []
    if cancelled:
        incomplete_reasons.append("cancelled")
    if error_message:
        incomplete_reasons.append(f"execution_error: {error_message}")
    if len(tier_summaries) < len(tiers):
        incomplete_reasons.append(
            f"tiers_incomplete ({len(tier_summaries)}/{len(tiers)} tiers completed)"
        )
    for ts in tier_summaries:
        for reason in ts.get("incomplete_reasons") or []:
            incomplete_reasons.append(f"[{ts['tier_label']}] {reason}")
    if not tier_summaries and not incomplete_reasons:
        incomplete_reasons.append("no_tiers_executed")

    dedup_reasons = list(dict.fromkeys(incomplete_reasons))

    # Strict exit code precedence: 2 > 1 > 0
    any_tier_incomplete = any(ts["exit_code"] == 2 for ts in tier_summaries)
    any_tier_failed = any(ts["exit_code"] == 1 for ts in tier_summaries)
    all_bg_failed = (
        overall_bg["total_requests"] == 0 or overall_bg["successful_requests"] == 0
    )

    if (
        cancelled
        or error_message
        or dedup_reasons
        or any_tier_incomplete
        or all_bg_failed
        or zero_overlap
        or valid_probes == 0
        or request_errors > 0
        or checker_errors > 0
        or unverifiable_probes > 0
        or judged_probes == 0
    ):
        exit_code = 2
        passed: bool | None = None
        if cancelled:
            status = "cancelled"
        elif error_message or (all_bg_failed and valid_probes == 0):
            status = "error"
        else:
            status = "incomplete"
    elif any_tier_failed:
        exit_code = 1
        passed = False
        status = "ok"
    else:
        exit_code = 0
        passed = True
        status = "ok"

    details_dir = expected_file.parent
    summary_file = result_dir / "summary.json"
    rel_expected = f"{details_dir.name}/{expected_file.name}"
    rel_probes = f"{details_dir.name}/{probes_file.name}"
    rel_bg = f"{details_dir.name}/{background_file.name}"

    return sanitize_json_value(
        {
            "schema_version": 1,
            "kind": "stress",
            "run_id": run_id,
            "label": config.label,
            "model": config.model,
            "service_version": config.service_version,
            "status": status,
            "passed": passed,
            "exit_code": exit_code,
            "cancelled": cancelled,
            "incomplete_reasons": dedup_reasons,
            "config": _build_sanitized_config_snapshot(
                config, tiers, resolved_groups, workload_count
            ),
            "warmup": {
                **dict(warmup_info),
                "issued_warmup_requests": counters.issued_warmup_requests,
            },
            "counters": {
                "bg_inflight": counters.bg_inflight,
                "probe_inflight": counters.probe_inflight,
                "issued_warmup_requests": counters.issued_warmup_requests,
                "issued_bg_requests": counters.issued_bg_requests,
                "issued_probe_requests": counters.issued_probe_requests,
                "issued_probe_attempts": counters.issued_probe_attempts,
                "total_issued_requests": (
                    counters.issued_warmup_requests
                    + counters.issued_bg_requests
                    + counters.issued_probe_requests
                ),
                "observed_peak_bg_inflight": counters.observed_peak_bg_inflight,
                "observed_peak_total_inflight": counters.observed_peak_total_inflight,
                "missed_probe_intervals": counters.total_missed_probe_intervals,
            },
            "overlap_proof": {
                "overlap_count": overlap_count,
                "valid_overlap_count": valid_overlap_count,
                "zero_overlap": zero_overlap,
                "tiers_with_zero_overlap": tiers_with_zero_overlap,
            },
            "background_metrics": overall_bg,
            "probe_metrics": {
                "probe_accuracy": probe_accuracy,
                "assertion_failure_rate": denom["assertion_failure_rate"],
                "assertion_failure_ratio": denom["assertion_failure_ratio"],
                "assertion_failure_rate_pct": denom["assertion_failure_rate_pct"],
                "sent_probes": sent_probes,
                "valid_probes": valid_probes,
                "judged_probes": judged_probes,
                "passed_probes": passed_probes,
                "assertion_failed_probes": assertion_failed,
                "request_errors": request_errors,
                "timeout_errors": timeout_errors,
                "checker_errors": checker_errors,
                "unverifiable_probes": unverifiable_probes,
                "observed_only_probes": observed_only_probes,
                "repro_count": assertion_failed,
                **first_fail,
                "tier_coverage": {
                    "by_tier": tier_cov_map,
                    "overall": overall_cov,
                },
                "failure_windows": failure_windows,
                "fault_counts": fault_counts,
            },
            "tiers": list(tier_summaries),
            "artifacts": {
                "result_dir": str(result_dir),
                "summary_path": summary_file.name,
                "expected_path": rel_expected,
                "expected_digest": (
                    compute_file_digest(expected_file)
                    if expected_file.is_file()
                    else None
                ),
                "probes_path": rel_probes,
                "probes_digest": (
                    compute_file_digest(probes_file) if probes_file.is_file() else None
                ),
                "background_path": rel_bg,
                "background_digest": (
                    compute_file_digest(background_file)
                    if background_file.is_file()
                    else None
                ),
            },
        }
    )


async def execute_stress_run(
    config: StressRunConfig,
    *,
    cancel_event: Any = None,
    progress_cb: Callable[[dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Execute coordinated background load + correctness probes across tiers.

    Callable directly from Studio (`monitor/runner.py`) or `stress/cli.py:main`.
    Always persists partial evidence (`details/expected.json`, `details/probes.jsonl`,
    `details/background.jsonl`, `summary.json`) on completion, error, or cancellation.
    """
    tiers, workload_requests, suite, resolved_groups = validate_stress_config(config)

    eff_run_id = config.run_id or f"stress-{uuid.uuid4().hex[:12]}"
    if config.details_dir is not None:
        details_dir = Path(config.details_dir)
        result_dir = (
            Path(config.result_dir)
            if config.result_dir is not None
            else details_dir.parent
        )
    else:
        slug = (
            re.sub(r"[^A-Za-z0-9_.-]+", "_", config.label or "default").strip("_")
            or "default"
        )
        result_dir = (
            Path(config.result_dir)
            if config.result_dir is not None
            else Path("results") / "stress" / slug
        )
        details_dir = result_dir / "details"

    result_dir.mkdir(parents=True, exist_ok=True)
    details_dir.mkdir(parents=True, exist_ok=True)

    expected_file = details_dir / "expected.json"
    probes_file = details_dir / "probes.jsonl"
    background_file = details_dir / "background.jsonl"
    summary_file = result_dir / "summary.json"

    probe_interval_s = parse_duration_seconds(
        config.probe_interval_s, field_name="probe_interval"
    )
    probe_timeout_s = parse_duration_seconds(
        config.probe_timeout_s, field_name="probe_timeout"
    )
    req_timeout_s = parse_duration_seconds(
        config.request_timeout_s, field_name="request_timeout"
    )
    drain_timeout_s = parse_duration_seconds(
        config.drain_timeout_s, field_name="drain_timeout", allow_zero=True
    )
    window_bucket_s = parse_duration_seconds(
        config.window_bucket_s, field_name="window_bucket_s"
    )

    probe_manifest = build_expected_manifest(suite, rounds=len(tiers))
    expected_doc = {
        "schema_version": 1,
        "kind": "stress",
        "run_id": eff_run_id,
        "probe_interval_s": probe_interval_s,
        "probe_concurrency": int(config.probe_concurrency),
        "probe_mode": config.probe_mode,
        "warmup_requests": int(config.warmup_requests),
        "workload_count": len(workload_requests),
        "specialty_groups": list(resolved_groups),
        "tiers": [
            {
                "tier_index": t.tier_index,
                "tier_label": t.tier_label,
                "max_concurrency": t.max_concurrency,
                "qps": t.qps,
                "duration_s": t.duration_s,
                "total_inflight_cap": t.total_inflight_cap,
            }
            for t in tiers
        ],
        "probe_manifest": probe_manifest,
    }
    # Persist expected.json BEFORE any HTTP request is sent.
    expected_file.write_text(
        json.dumps(sanitize_json_value(expected_doc), indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )

    bg_request_url = perf_bench.request_url_for_payloads(
        config.base_url, workload_requests
    )
    parsed_override = (
        parse_override_payload(config.override_payload)
        if isinstance(config.override_payload, str)
        else config.override_payload
    )
    bg_fn = config.bg_request_fn or perf_bench.request_func
    required_ids = set(probe_manifest["required_case_ids"])

    counters = StressRuntimeCounters()
    warmup_info: dict[str, Any] = summarize_warmup_outputs(
        None, enabled=False, mode="once", requested=0
    )
    tier_summaries: list[dict[str, Any]] = []
    all_bg_outputs: list[OutputMetric] = []
    all_probe_rows: list[dict[str, Any]] = []
    total_tier_duration_s = 0.0
    cancelled = False
    error_message: str | None = None

    probes_fh = probes_file.open("w", encoding="utf-8")
    bg_fh = background_file.open("w", encoding="utf-8")

    def _persist_summary() -> dict[str, Any]:
        summary = _aggregate_overall_summary(
            run_id=eff_run_id,
            config=config,
            tiers=tiers,
            tier_summaries=tier_summaries,
            suite=suite,
            resolved_groups=resolved_groups,
            workload_count=len(workload_requests),
            counters=counters,
            warmup_info=warmup_info,
            all_bg_outputs=all_bg_outputs,
            all_probe_rows=all_probe_rows,
            total_tier_duration_s=total_tier_duration_s,
            cancelled=cancelled,
            error_message=error_message,
            result_dir=result_dir,
            expected_file=expected_file,
            probes_file=probes_file,
            background_file=background_file,
        )
        summary_file.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return summary

    try:
        # Warmup phase (isolated from tier timing and background throughput metrics)
        if config.warmup_requests > 0:
            await _emit_progress(
                progress_cb,
                {
                    "stage": "warmup",
                    "pct": 2,
                    "warmup_requests": int(config.warmup_requests),
                },
            )
            warmup_info = await _run_warmup_phase(
                config,
                workload_requests=workload_requests,
                bg_request_url=bg_request_url,
                parsed_override=parsed_override,
                counters=counters,
                first_tier_concurrency=tiers[0].max_concurrency,
                cancel_event=cancel_event,
            )
            if _is_cancelled(cancel_event):
                cancelled = True
                return _persist_summary()

        # Coordinated stress tiers
        for t_pos, tier in enumerate(tiers):
            if _is_cancelled(cancel_event):
                cancelled = True
                break

            await _emit_progress(
                progress_cb,
                {
                    "stage": f"tier {tier.tier_label} ({t_pos + 1}/{len(tiers)})",
                    "tier_label": tier.tier_label,
                    "tier_index": tier.tier_index,
                    "pct": int(5 + 90 * (t_pos / max(len(tiers), 1))),
                },
            )

            counters.reset_tier_counters()
            tier_bg_outputs: list[OutputMetric] = []
            tier_probe_rows: list[dict[str, Any]] = []
            stop_dispatch_event = asyncio.Event()

            total_sem = (
                asyncio.Semaphore(tier.total_inflight_cap)
                if tier.total_inflight_cap is not None
                else None
            )
            bg_sem = (
                asyncio.Semaphore(tier.max_concurrency)
                if tier.max_concurrency is not None
                else None
            )
            probe_sem = asyncio.Semaphore(int(config.probe_concurrency))
            probe_queue: asyncio.Queue[tuple[BadcaseSpec, int] | None] = asyncio.Queue(
                maxsize=int(config.probe_queue_maxsize)
            )

            session_kwargs: dict[str, Any] = {}
            if config.headers:
                session_kwargs["extra_headers"] = config.headers
            bg_session = _create_bench_client_session(
                max_concurrency=tier.max_concurrency,
                api_key=config.api_key,
                request_timeout=req_timeout_s,
                **session_kwargs,
            )
            probe_session = _create_bench_client_session(
                max_concurrency=None,
                api_key=config.api_key,
                request_timeout=probe_timeout_s,
                **session_kwargs,
            )

            bg_seq_counter = 0
            probe_seq_counter = 0
            active_bg_tasks: set[asyncio.Task[Any]] = set()
            active_probe_tasks: set[asyncio.Task[Any]] = set()
            bg_worker_tasks: list[asyncio.Task[Any]] = []
            probe_worker_tasks: list[asyncio.Task[Any]] = []
            scheduler_task: asyncio.Task[Any] | None = None

            # Tier monotonic clock starts AFTER warmup completes.
            tier_start_mono = _monotonic()
            tier_deadline = tier_start_mono + tier.duration_s

            async def _run_one_bg_request(raw_payload: Mapping[str, Any]) -> None:
                nonlocal bg_seq_counter
                async with AsyncExitStack() as stack:
                    if bg_sem is not None:
                        await stack.enter_async_context(bg_sem)
                    if total_sem is not None:
                        await stack.enter_async_context(total_sem)

                    if (
                        stop_dispatch_event.is_set()
                        or _is_cancelled(cancel_event)
                        or _monotonic() >= tier_deadline
                    ):
                        return

                    bg_seq_counter += 1
                    seq = bg_seq_counter
                    bg_req_id = f"{eff_run_id}-t{tier.tier_index}-bg{seq}"
                    prepared = prepare_payload(
                        dict(raw_payload), config.model, parsed_override
                    )
                    offset_s = max(0.0, _monotonic() - tier_start_mono)
                    ts_unix = time.time()
                    wb = int(offset_s // window_bucket_s)

                    counters.on_bg_start()
                    try:
                        out = await bg_fn(bg_session, bg_request_url, prepared)
                    finally:
                        counters.on_bg_finish()

                tier_bg_outputs.append(out)
                all_bg_outputs.append(out)
                bg_record = {
                    "schema_version": 1,
                    "run_id": eff_run_id,
                    "tier_index": tier.tier_index,
                    "tier_label": tier.tier_label,
                    "request_id": bg_req_id,
                    "seq": seq,
                    "ts_unix": round(ts_unix, 6),
                    "offset_s": round(offset_s, 6),
                    "window_bucket": wb,
                    "success": bool(out.success),
                    "latency_ms": round(float(out.latency_ms), 3),
                    "ttft_ms": round(float(out.ttft_ms), 3),
                    "tpot_ms": (
                        round(float(tpot), 3)
                        if (tpot := out.calculate_tpot_ms()) is not None
                        else None
                    ),
                    "prompt_tokens": int(out.prompt_tokens),
                    "completion_tokens": int(out.completion_tokens),
                    "finish_reason": out.finish_reason,
                    "error_message": (
                        redact_log_text(
                            out.error_message,
                            collect_secret_strings(
                                {"api_key": config.api_key, "headers": config.headers}
                            ),
                        )
                        if out.error_message
                        else None
                    ),
                }
                _write_jsonl_line(bg_fh, bg_record)

            async def _closed_loop_bg_worker(worker_idx: int) -> None:
                idx = worker_idx
                n_wl = len(workload_requests)
                while (
                    not stop_dispatch_event.is_set()
                    and not _is_cancelled(cancel_event)
                    and _monotonic() < tier_deadline
                ):
                    raw_payload = workload_requests[idx % n_wl]
                    idx += max(1, int(tier.max_concurrency or 1))
                    await _run_one_bg_request(raw_payload)
                    if tier.qps is not None and not stop_dispatch_event.is_set():
                        await _interruptible_sleep(
                            stop_dispatch_event,
                            1.0 / max(tier.qps, 1e-6),
                            cancel_event,
                        )

            async def _open_loop_qps_pacer() -> None:
                assert tier.qps is not None
                idx = 0
                n_wl = len(workload_requests)
                while (
                    not stop_dispatch_event.is_set()
                    and not _is_cancelled(cancel_event)
                    and _monotonic() < tier_deadline
                ):
                    raw_payload = workload_requests[idx % n_wl]
                    idx += 1
                    task = asyncio.create_task(_run_one_bg_request(raw_payload))
                    active_bg_tasks.add(task)
                    task.add_done_callback(active_bg_tasks.discard)

                    # Reuse bench_utils.wait_for_request_interval for QPS arrival distribution
                    wait_task = asyncio.create_task(
                        wait_for_request_interval(tier.qps, config.burstiness)
                    )
                    stop_wait_task = asyncio.create_task(stop_dispatch_event.wait())
                    try:
                        done, pending = await asyncio.wait(
                            [wait_task, stop_wait_task],
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for p in pending:
                            p.cancel()
                        if pending:
                            await asyncio.gather(*pending, return_exceptions=True)
                        _ = done
                    except asyncio.CancelledError:
                        wait_task.cancel()
                        stop_wait_task.cancel()
                        await asyncio.gather(
                            wait_task, stop_wait_task, return_exceptions=True
                        )
                        raise

            async def _probe_scheduler() -> None:
                interval = probe_interval_s
                if interval < tier.duration_s:
                    next_probe_at = tier_start_mono + interval
                else:
                    next_probe_at = tier_start_mono + (tier.duration_s * 0.5)
                tick_idx = 0

                while not stop_dispatch_event.is_set() and not _is_cancelled(
                    cancel_event
                ):
                    now = _monotonic()
                    if now >= tier_deadline:
                        break
                    if now < next_probe_at:
                        wait_s = min(next_probe_at - now, max(0.0, tier_deadline - now))
                        await _interruptible_sleep(
                            stop_dispatch_event, wait_s, cancel_event
                        )
                        continue

                    behind = now - next_probe_at
                    skipped_ticks = int(behind // interval)
                    if skipped_ticks > 0:
                        counters.on_missed_probe_interval(skipped_ticks)
                        next_probe_at += skipped_ticks * interval

                    if config.probe_mode == "round_robin":
                        selected_cases = [suite.cases[tick_idx % len(suite.cases)]]
                    else:
                        selected_cases = list(suite.cases)

                    for case in selected_cases:
                        try:
                            probe_queue.put_nowait((case, tick_idx + 1))
                        except asyncio.QueueFull:
                            counters.on_missed_probe_interval(1)
                            break

                    tick_idx += 1
                    next_probe_at += interval

            async def _probe_worker() -> None:
                nonlocal probe_seq_counter
                while True:
                    item = await probe_queue.get()
                    try:
                        if item is None:
                            return
                        if stop_dispatch_event.is_set() or _is_cancelled(cancel_event):
                            continue
                        case, _tick_num = item
                        probe_seq_counter += 1
                        p_seq = probe_seq_counter
                        probe_task = asyncio.create_task(
                            _execute_probe_attempt(
                                probe_session,
                                probe_sem=probe_sem,
                                total_sem=total_sem,
                                stop_dispatch_event=stop_dispatch_event,
                                cancel_event=cancel_event,
                                counters=counters,
                                case=case,
                                is_required=case.case_id in required_ids,
                                run_id=eff_run_id,
                                tier=tier,
                                tier_start_mono=tier_start_mono,
                                probe_seq=p_seq,
                                window_bucket_s=window_bucket_s,
                                base_url=config.base_url,
                                api_key=config.api_key,
                                model=config.model,
                                override_payload=config.override_payload,
                                allow_custom_checker=bool(config.allow_custom_checker),
                                extra_secrets=collect_secret_strings(
                                    {
                                        "api_key": config.api_key,
                                        "headers": config.headers,
                                    }
                                ),
                            )
                        )
                        active_probe_tasks.add(probe_task)
                        probe_task.add_done_callback(active_probe_tasks.discard)
                        row = await probe_task
                        if row is not None:
                            tier_probe_rows.append(row)
                            all_probe_rows.append(row)
                            _write_jsonl_line(probes_fh, row)
                    finally:
                        probe_queue.task_done()

            actual_duration_s = 0.0
            drain_duration_s = 0.0
            incomplete_drain = False
            stragglers_cancelled = 0
            tier_cancelled = False

            try:
                async with bg_session, probe_session:
                    if tier.max_concurrency is not None and tier.qps is None:
                        bg_worker_tasks = [
                            asyncio.create_task(_closed_loop_bg_worker(i))
                            for i in range(tier.max_concurrency)
                        ]
                    elif tier.max_concurrency is not None and tier.qps is not None:
                        bg_worker_tasks = [
                            asyncio.create_task(_closed_loop_bg_worker(i))
                            for i in range(tier.max_concurrency)
                        ]
                    else:
                        bg_worker_tasks = [asyncio.create_task(_open_loop_qps_pacer())]

                    probe_worker_tasks = [
                        asyncio.create_task(_probe_worker())
                        for _ in range(int(config.probe_concurrency))
                    ]
                    scheduler_task = asyncio.create_task(_probe_scheduler())

                    # Wait until tier deadline or external cancel_event
                    while not _is_cancelled(cancel_event):
                        remaining = tier_deadline - _monotonic()
                        if remaining <= 0.0:
                            break
                        if isinstance(cancel_event, asyncio.Event):
                            try:
                                await asyncio.wait_for(
                                    cancel_event.wait(), timeout=remaining
                                )
                            except asyncio.TimeoutError:
                                pass
                        else:
                            await asyncio.sleep(min(0.05, remaining))

                    if _is_cancelled(cancel_event):
                        cancelled = True
                        tier_cancelled = True

                    # Stop timing BEFORE drain begins
                    actual_duration_s = max(_monotonic() - tier_start_mono, 1e-9)
                    stop_dispatch_event.set()

                    # Clear unstarted queued probes so they cannot run after load stops
                    while True:
                        try:
                            probe_queue.get_nowait()
                            probe_queue.task_done()
                        except asyncio.QueueEmpty:
                            break

                    if tier_cancelled:
                        all_tasks = [
                            *([scheduler_task] if scheduler_task else []),
                            *bg_worker_tasks,
                            *list(active_bg_tasks),
                            *probe_worker_tasks,
                            *list(active_probe_tasks),
                        ]
                        await _cancel_and_gather(all_tasks)
                    else:
                        if scheduler_task is not None and not scheduler_task.done():
                            await _cancel_and_gather([scheduler_task])
                        for _ in probe_worker_tasks:
                            try:
                                probe_queue.put_nowait(None)
                            except asyncio.QueueFull:
                                break

                        drain_start = _monotonic()
                        drain_targets = [
                            *bg_worker_tasks,
                            *list(active_bg_tasks),
                            *probe_worker_tasks,
                            *list(active_probe_tasks),
                        ]
                        pending_drain = [t for t in drain_targets if not t.done()]
                        if pending_drain:
                            if drain_timeout_s > 0.0:
                                done_d, pending_d = await asyncio.wait(
                                    pending_drain, timeout=drain_timeout_s
                                )
                                _ = done_d
                            else:
                                pending_d = set(pending_drain)
                            if pending_d:
                                incomplete_drain = True
                                stragglers_cancelled = len(pending_d)
                                await _cancel_and_gather(list(pending_d))
                        drain_duration_s = max(_monotonic() - drain_start, 0.0)

                    await asyncio.sleep(0)
            except asyncio.CancelledError:
                cancelled = True
                tier_cancelled = True
                if actual_duration_s <= 0.0:
                    actual_duration_s = max(_monotonic() - tier_start_mono, 1e-9)
                stop_dispatch_event.set()
                all_tasks = [
                    *([scheduler_task] if scheduler_task else []),
                    *bg_worker_tasks,
                    *list(active_bg_tasks),
                    *probe_worker_tasks,
                    *list(active_probe_tasks),
                ]
                await _cancel_and_gather(all_tasks)
                raise
            finally:
                total_tier_duration_s += actual_duration_s
                if (
                    tier_bg_outputs
                    or tier_probe_rows
                    or not tier_cancelled
                    or counters.tier_issued_bg_requests > 0
                ):
                    tier_summary = _summarize_tier(
                        tier=tier,
                        suite=suite,
                        bg_outputs=tier_bg_outputs,
                        probe_rows=tier_probe_rows,
                        actual_duration_s=actual_duration_s,
                        drain_duration_s=drain_duration_s,
                        incomplete_drain=incomplete_drain,
                        stragglers_cancelled=stragglers_cancelled,
                        issued_bg_requests=counters.tier_issued_bg_requests,
                        issued_probe_requests=counters.tier_issued_probe_requests,
                        issued_probe_attempts=counters.tier_issued_probe_attempts,
                        observed_peak_bg_inflight=counters.tier_observed_peak_bg_inflight,
                        observed_peak_total_inflight=counters.tier_observed_peak_total_inflight,
                        missed_probe_intervals=counters.tier_missed_probe_intervals,
                        min_valid_probes=int(config.min_valid_probes),
                        min_overlap_probes=int(config.min_overlap_probes),
                        repro_rate_threshold=config.repro_rate_threshold,
                        window_bucket_s=window_bucket_s,
                        cancelled=tier_cancelled,
                    )
                    tier_summaries.append(tier_summary)

            if cancelled:
                break

        await _emit_progress(
            progress_cb,
            {
                "stage": "cancelled" if cancelled else "completed",
                "pct": 100,
                "issued_bg_requests": counters.issued_bg_requests,
                "issued_probe_requests": counters.issued_probe_requests,
            },
        )
        return _persist_summary()
    except asyncio.CancelledError:
        cancelled = True
        probes_fh.flush()
        bg_fh.flush()
        _persist_summary()
        raise
    except Exception as exc:
        error_message = redact_log_text(
            f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__,
            (config.api_key,),
        )
        raise
    finally:
        probes_fh.close()
        bg_fh.close()
        _persist_summary()


async def _interruptible_sleep(
    stop_event: asyncio.Event,
    timeout_s: float,
    cancel_event: Any,
) -> None:
    if timeout_s <= 0.0 or stop_event.is_set() or _is_cancelled(cancel_event):
        return
    if cancel_event is None:
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=timeout_s)
        except asyncio.TimeoutError:
            pass
        return

    if isinstance(cancel_event, asyncio.Event):
        stop_t = asyncio.create_task(stop_event.wait())
        cancel_t = asyncio.create_task(cancel_event.wait())
        try:
            _, pending = await asyncio.wait(
                [stop_t, cancel_t],
                timeout=timeout_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        except asyncio.CancelledError:
            stop_t.cancel()
            cancel_t.cancel()
            await asyncio.gather(stop_t, cancel_t, return_exceptions=True)
            raise
        return

    deadline = _monotonic() + timeout_s
    while not stop_event.is_set() and not _is_cancelled(cancel_event):
        rem = deadline - _monotonic()
        if rem <= 0.0:
            break
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=min(0.05, rem))
        except asyncio.TimeoutError:
            pass
