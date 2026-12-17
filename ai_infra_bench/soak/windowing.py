"""Half-open completion windowing, telemetry alignment, and degradation/recovery evaluation."""

from __future__ import annotations

import collections
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from ai_infra_bench.monitor.sanitize import sanitize_json_value
from ai_infra_bench.monitor.telemetry import parse_prometheus_text
from ai_infra_bench.performance.request_events import classify_error_category
from ai_infra_bench.performance.stats import compute_round_statistics
from ai_infra_bench.performance.struct import OutputMetric
from ai_infra_bench.utils.req import compute_execution_status

UNKNOWN = "unknown"

_DURATION_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(ms|s|m|h|d)?\s*$",
    re.IGNORECASE,
)
_DURATION_MULTIPLIERS: Dict[str, float] = {
    "ms": 0.001,
    "s": 1.0,
    "m": 60.0,
    "h": 3600.0,
    "d": 86400.0,
}

_METRIC_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|[+-]?Inf|NaN)"
    r"(?:\s+\d+)?$"
)

_GPU_MEM_MB_KEYS = (
    "gpu_memory_used_mb",
    "nvml_memory_used_mb",
)
_GPU_MEM_BYTES_KEYS = (
    "gpu_memory_used_bytes",
    "nvml_memory_used_bytes",
    "vllm:gpu_memory_used_bytes",
    "sglang:gpu_memory_used_bytes",
    "gpu_memory_allocated_bytes",
    "torch_cuda_memory_allocated_bytes",
)
_GPU_MEM_MIB_KEYS = ("DCGM_FI_DEV_FB_USED",)
_PROC_MEM_BYTES_KEYS = (
    "process_resident_memory_bytes",
    "resident_memory_bytes",
)
_PROC_MEM_MB_KEYS = ("process_memory_mb",)
_PROC_START_TIME_KEYS = (
    "process_start_time_seconds",
    "sglang:process_start_time_seconds",
    "vllm:process_start_time_seconds",
)
_PROC_UPTIME_KEYS = (
    "process_uptime_seconds",
    "sglang:uptime_seconds",
    "vllm:uptime_seconds",
    "uptime_seconds",
)


class SoakConfigError(ValueError):
    """Raised when soak configuration or pre-flight validation fails."""


def parse_duration_seconds(
    value: str | int | float,
    *,
    field_name: str = "duration",
    allow_zero: bool = False,
) -> float:
    """Parse a duration string (e.g. '12h', '60s', '5m', '1d', '500ms') or number into seconds."""
    if isinstance(value, bool):
        raise SoakConfigError(f"{field_name} cannot be a boolean")
    if isinstance(value, (int, float)):
        secs = float(value)
    elif isinstance(value, str):
        match = _DURATION_RE.match(value)
        if not match:
            raise SoakConfigError(
                f"Invalid {field_name} {value!r}; expected seconds or suffix ms/s/m/h/d"
            )
        num_str, unit = match.groups()
        try:
            num = float(num_str)
        except ValueError as exc:
            raise SoakConfigError(f"Invalid {field_name} {value!r}: {exc}") from exc
        secs = num * _DURATION_MULTIPLIERS[(unit or "s").lower()]
    else:
        raise SoakConfigError(
            f"{field_name} must be a duration string or number, got {type(value).__name__}"
        )

    if not math.isfinite(secs):
        raise SoakConfigError(f"{field_name} must be finite, got {value!r}")
    if allow_zero:
        if secs < 0.0:
            raise SoakConfigError(f"{field_name} must be >= 0, got {value!r}")
    else:
        if secs <= 0.0:
            raise SoakConfigError(f"{field_name} must be > 0, got {value!r}")
    return secs


def _finite_float(value: Any, digits: int | None = None) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return round(num, digits) if digits is not None else num


def parse_soak_prometheus_text(metrics_text: str) -> Dict[str, Any]:
    """Parse Prometheus `/metrics` text using `monitor.telemetry` plus GPU/process metrics."""
    parsed = dict(parse_prometheus_text(metrics_text))
    sums: Dict[str, float] = {}
    maxes: Dict[str, float] = {}

    for raw_line in metrics_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _METRIC_LINE_RE.match(line)
        if not match:
            continue
        name, _labels, raw_val = match.groups()
        try:
            val = float(raw_val)
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        sums[name] = sums.get(name, 0.0) + val
        if name not in maxes or val > maxes[name]:
            maxes[name] = val

    def _first_sum(keys: Sequence[str]) -> float | None:
        for k in keys:
            if k in sums:
                return sums[k]
        return None

    def _first_max(keys: Sequence[str]) -> float | None:
        for k in keys:
            if k in maxes:
                return maxes[k]
        return None

    gpu_mem_mb: float | None = None
    if (val := _first_sum(_GPU_MEM_MB_KEYS)) is not None:
        gpu_mem_mb = round(val, 2)
    elif (val := _first_sum(_GPU_MEM_BYTES_KEYS)) is not None:
        gpu_mem_mb = round(val / (1024.0 * 1024.0), 2)
    elif (val := _first_sum(_GPU_MEM_MIB_KEYS)) is not None:
        gpu_mem_mb = round(val * (1048576.0 / 1000000.0), 2)

    proc_mem_mb: float | None = None
    if (val := _first_sum(_PROC_MEM_MB_KEYS)) is not None:
        proc_mem_mb = round(val, 2)
    elif (val := _first_sum(_PROC_MEM_BYTES_KEYS)) is not None:
        proc_mem_mb = round(val / (1024.0 * 1024.0), 2)

    proc_start = _first_max(_PROC_START_TIME_KEYS)
    proc_uptime = _first_max(_PROC_UPTIME_KEYS)

    parsed["gpu_memory_used_mb"] = gpu_mem_mb
    parsed["process_memory_mb"] = proc_mem_mb
    parsed["process_start_time_seconds"] = (
        round(proc_start, 3) if proc_start is not None else None
    )
    parsed["process_uptime_seconds"] = (
        round(proc_uptime, 3) if proc_uptime is not None else None
    )
    return parsed


def normalize_telemetry_sample(
    raw: Mapping[str, Any],
    *,
    t_mono: float | None = None,
    ts_unix: float | None = None,
) -> Dict[str, Any]:
    """Normalize a raw telemetry dict (from poller or test fixture) into soak schema."""
    sample: Dict[str, Any] = {
        "kv_cache_pct": _finite_float(raw.get("kv_cache_pct"), 2),
        "running_reqs": (
            int(round(float(raw["running_reqs"])))
            if _finite_float(raw.get("running_reqs")) is not None
            else None
        ),
        "waiting_reqs": (
            int(round(float(raw["waiting_reqs"])))
            if _finite_float(raw.get("waiting_reqs")) is not None
            else None
        ),
        "gen_throughput_tps": _finite_float(raw.get("gen_throughput_tps"), 2),
        "cache_hit_pct": _finite_float(raw.get("cache_hit_pct"), 2),
        "gpu_memory_used_mb": _finite_float(
            (
                raw.get("gpu_memory_used_mb")
                if raw.get("gpu_memory_used_mb") is not None
                else (
                    float(raw["gpu_memory_bytes"]) / (1024.0 * 1024.0)
                    if _finite_float(raw.get("gpu_memory_bytes")) is not None
                    else None
                )
            ),
            2,
        ),
        "process_memory_mb": _finite_float(
            (
                raw.get("process_memory_mb")
                if raw.get("process_memory_mb") is not None
                else (
                    float(raw["process_resident_memory_bytes"]) / (1024.0 * 1024.0)
                    if _finite_float(raw.get("process_resident_memory_bytes"))
                    is not None
                    else None
                )
            ),
            2,
        ),
        "process_start_time_seconds": _finite_float(
            raw.get("process_start_time_seconds"), 3
        ),
        "process_uptime_seconds": _finite_float(raw.get("process_uptime_seconds"), 3),
    }

    eff_mono = _finite_float(
        raw.get("t_mono") if raw.get("t_mono") is not None else t_mono, 6
    )
    eff_ts = _finite_float(
        (
            raw.get("ts")
            if raw.get("ts") is not None
            else (raw.get("timestamp") if raw.get("timestamp") is not None else ts_unix)
        ),
        6,
    )
    sample["t_mono"] = eff_mono
    sample["ts"] = eff_ts
    return sample


def window_index_for_elapsed(rel_s: float, window_s: float) -> int:
    """Return 0-based half-open window index for elapsed seconds in `[k*w, (k+1)*w)`."""
    if rel_s <= 0.0:
        return 0
    return max(0, int(math.floor((rel_s / window_s) + 1e-9)))


@dataclass
class _OpenWindowState:
    window_index: int
    win_start_s: float
    win_end_s: float
    win_start_mono: float
    win_end_mono: float
    win_start_unix: float
    win_end_unix: float
    arrived_count: int = 0
    timeout_count: int = 0
    stall_count: int = 0
    inflight_start: int = 0
    inflight_peak: int = 0
    _inflight_area: float = 0.0
    _last_inflight_mono: float = 0.0
    _last_inflight_val: int = 0
    outputs: List[OutputMetric] = field(default_factory=list)
    request_ids: collections.deque[str] = field(default_factory=collections.deque)
    failed_request_ids: collections.deque[str] = field(
        default_factory=collections.deque
    )
    timeout_request_ids: collections.deque[str] = field(
        default_factory=collections.deque
    )
    stall_request_ids: collections.deque[str] = field(default_factory=collections.deque)
    total_correlated_ids: int = 0
    telemetry_samples: List[Dict[str, Any]] = field(default_factory=list)


class WindowAggregator:
    """Incrementally buckets arrivals, inflight counts, completions, and telemetry into half-open windows."""

    def __init__(
        self,
        *,
        t0_mono: float,
        t0_unix: float,
        window_s: float,
        windows_jsonl_path: Path | None = None,
        max_window_request_ids: int = 200,
        stall_threshold_ms: float = 2000.0,
        max_retained_windows: int | None = None,
    ) -> None:
        if window_s <= 0.0:
            raise ValueError("window_s must be > 0")
        self.t0_mono = float(t0_mono)
        self.t0_unix = float(t0_unix)
        self.window_s = float(window_s)
        self.max_window_request_ids = max(0, int(max_window_request_ids))
        self.stall_threshold_ms = float(stall_threshold_ms)
        self.windows_jsonl_path = (
            Path(windows_jsonl_path) if windows_jsonl_path else None
        )
        self.max_retained_windows = max_retained_windows

        self._fh: Any = None
        if self.windows_jsonl_path is not None:
            self.windows_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.windows_jsonl_path.open("w", encoding="utf-8")

        self._current_inflight = 0
        self._peak_inflight = 0
        self._next_close_idx = 0
        self._open_windows: Dict[int, _OpenWindowState] = {}
        self.closed_windows: List[Dict[str, Any]] = []
        self._closed_window_count = 0

        self.total_arrived = 0
        self.total_completed_success = 0
        self.total_completed_failed = 0
        self.total_timeouts = 0
        self.total_stalls = 0

        self._ensure_window(0, initial_inflight=0)

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.flush()
            finally:
                self._fh.close()
                self._fh = None

    def _ensure_window(
        self, idx: int, *, initial_inflight: int | None = None
    ) -> _OpenWindowState:
        win = self._open_windows.get(idx)
        if win is not None:
            return win
        w_start_s = idx * self.window_s
        w_end_s = (idx + 1) * self.window_s
        w_start_mono = self.t0_mono + w_start_s
        w_end_mono = self.t0_mono + w_end_s
        w_start_unix = self.t0_unix + w_start_s
        w_end_unix = self.t0_unix + w_end_s
        inflight_now = (
            self._current_inflight if initial_inflight is None else initial_inflight
        )
        win = _OpenWindowState(
            window_index=idx,
            win_start_s=round(w_start_s, 6),
            win_end_s=round(w_end_s, 6),
            win_start_mono=w_start_mono,
            win_end_mono=w_end_mono,
            win_start_unix=round(w_start_unix, 6),
            win_end_unix=round(w_end_unix, 6),
            inflight_start=inflight_now,
            inflight_peak=inflight_now,
            _last_inflight_mono=w_start_mono,
            _last_inflight_val=inflight_now,
            request_ids=collections.deque(maxlen=self.max_window_request_ids),
            failed_request_ids=collections.deque(maxlen=self.max_window_request_ids),
            timeout_request_ids=collections.deque(maxlen=self.max_window_request_ids),
            stall_request_ids=collections.deque(maxlen=self.max_window_request_ids),
        )
        self._open_windows[idx] = win
        return win

    def _advance_inflight_area(self, win: _OpenWindowState, up_to_mono: float) -> None:
        clamped = min(max(up_to_mono, win.win_start_mono), win.win_end_mono)
        dt = max(0.0, clamped - win._last_inflight_mono)
        if dt > 0.0:
            win._inflight_area += dt * win._last_inflight_val
            win._last_inflight_mono = clamped

    def advance_to(self, now_mono: float) -> List[Dict[str, Any]]:
        """Close and incrementally flush any half-open windows whose `win_end_mono <= now_mono`."""
        rel_s = max(0.0, now_mono - self.t0_mono)
        target_idx = window_index_for_elapsed(rel_s, self.window_s)
        newly_closed: List[Dict[str, Any]] = []
        while self._next_close_idx < target_idx:
            win = self._ensure_window(self._next_close_idx)
            closed_doc = self._seal_and_flush_window(
                win,
                actual_end_mono=win.win_end_mono,
                is_partial=False,
                interrupt_reason=None,
            )
            newly_closed.append(closed_doc)
            self._next_close_idx += 1
            # Carry current inflight into the next open window.
            self._ensure_window(self._next_close_idx)
        return newly_closed

    def record_arrival(
        self, sent_at_mono: float, *, request_id: str | None = None
    ) -> int:
        """Record a request arrival/dispatch into its half-open arrival window."""
        self.advance_to(sent_at_mono)
        rel_s = max(0.0, sent_at_mono - self.t0_mono)
        arr_idx = max(
            self._next_close_idx, window_index_for_elapsed(rel_s, self.window_s)
        )
        win = self._ensure_window(arr_idx)
        self._advance_inflight_area(win, sent_at_mono)
        self._current_inflight += 1
        if self._current_inflight > self._peak_inflight:
            self._peak_inflight = self._current_inflight
        win._last_inflight_val = self._current_inflight
        if self._current_inflight > win.inflight_peak:
            win.inflight_peak = self._current_inflight
        win.arrived_count += 1
        self.total_arrived += 1
        if request_id is not None:
            win.total_correlated_ids += 1
            if self.max_window_request_ids > 0:
                win.request_ids.append(str(request_id))
        return arr_idx

    def record_completion(
        self,
        output: OutputMetric,
        finished_at_mono: float,
        *,
        request_id: str | None = None,
    ) -> int:
        """Record a completed request into its half-open completion window."""
        self.advance_to(finished_at_mono)
        rel_s = max(0.0, finished_at_mono - self.t0_mono)
        comp_idx = max(
            self._next_close_idx, window_index_for_elapsed(rel_s, self.window_s)
        )
        win = self._ensure_window(comp_idx)
        self._advance_inflight_area(win, finished_at_mono)
        self._current_inflight = max(0, self._current_inflight - 1)
        win._last_inflight_val = self._current_inflight

        win.outputs.append(output)
        if output.success:
            self.total_completed_success += 1
        else:
            self.total_completed_failed += 1
            if request_id is not None and self.max_window_request_ids > 0:
                win.failed_request_ids.append(str(request_id))

        err_cat = classify_error_category(output)
        if err_cat == "timeout":
            win.timeout_count += 1
            self.total_timeouts += 1
            if request_id is not None and self.max_window_request_ids > 0:
                win.timeout_request_ids.append(str(request_id))

        itl_vals = getattr(output, "itl_ms", None) or []
        max_gap = max((float(x) for x in itl_vals), default=0.0)
        if max_gap >= self.stall_threshold_ms:
            win.stall_count += 1
            self.total_stalls += 1
            if request_id is not None and self.max_window_request_ids > 0:
                win.stall_request_ids.append(str(request_id))

        if request_id is not None and str(request_id) not in win.request_ids:
            win.total_correlated_ids += 1
            if self.max_window_request_ids > 0:
                win.request_ids.append(str(request_id))

        return comp_idx

    def record_telemetry(self, sample: Mapping[str, Any]) -> int | None:
        """Align a telemetry sample to its half-open window."""
        norm = normalize_telemetry_sample(sample)
        t_mono = norm.get("t_mono")
        ts_unix = norm.get("ts")
        if t_mono is not None:
            rel_s = float(t_mono) - self.t0_mono
        elif ts_unix is not None:
            rel_s = float(ts_unix) - self.t0_unix
        else:
            return None
        if rel_s < 0.0:
            return None
        win_idx = window_index_for_elapsed(rel_s, self.window_s)
        if win_idx < self._next_close_idx:
            return None
        win = self._ensure_window(win_idx)
        win.telemetry_samples.append(norm)
        return win_idx

    def finalize(
        self,
        end_mono: float,
        *,
        incomplete_requests: int = 0,
        interrupt_reason: str | None = None,
    ) -> List[Dict[str, Any]]:
        """Close all remaining windows up to `end_mono`, flushing the final (possibly partial) window."""
        rel_s = max(0.0, end_mono - self.t0_mono)
        # Advance full windows strictly before end_mono
        self.advance_to(end_mono)

        remaining_indices = sorted(
            idx for idx in self._open_windows if idx >= self._next_close_idx
        )
        final_closed: List[Dict[str, Any]] = []
        if not remaining_indices:
            return final_closed

        last_idx = max(remaining_indices)
        for idx in remaining_indices:
            win = self._open_windows[idx]
            is_last = idx == last_idx
            is_partial = False
            actual_end = win.win_end_mono
            if is_last:
                actual_dur = max(0.0, end_mono - win.win_start_mono)
                if interrupt_reason is not None or actual_dur + 1e-6 < self.window_s:
                    is_partial = (
                        actual_dur + 1e-6 < self.window_s
                        or interrupt_reason is not None
                    )
                    actual_end = max(
                        win.win_start_mono, min(win.win_end_mono, end_mono)
                    )
                # Skip an empty trailing stub window caused by tiny wall-clock overshoot
                # after normal duration completion when no requests arrived/completed/inflight.
                overshoot_tol = min(0.05, 0.1 * self.window_s)
                if (
                    interrupt_reason is None
                    and actual_dur <= max(1e-6, overshoot_tol)
                    and win.arrived_count == 0
                    and not win.outputs
                    and win.inflight_peak == 0
                    and incomplete_requests == 0
                ):
                    self._open_windows.pop(idx, None)
                    continue
            closed_doc = self._seal_and_flush_window(
                win,
                actual_end_mono=actual_end,
                is_partial=is_partial,
                interrupt_reason=interrupt_reason if is_last else None,
                incomplete_requests=incomplete_requests if is_last else 0,
            )
            final_closed.append(closed_doc)
            self._next_close_idx = idx + 1
        return final_closed

    def _summarize_window_telemetry(
        self, samples: Sequence[Mapping[str, Any]]
    ) -> Dict[str, Any]:
        if not samples:
            return {
                "sample_count": 0,
                "coverage_present": False,
                "kv_cache_pct_mean": UNKNOWN,
                "kv_cache_pct_peak": UNKNOWN,
                "waiting_reqs_mean": UNKNOWN,
                "waiting_reqs_max": UNKNOWN,
                "running_reqs_max": UNKNOWN,
                "gpu_memory_used_mb": UNKNOWN,
                "process_memory_mb": UNKNOWN,
                "process_start_time_seconds": UNKNOWN,
                "process_uptime_seconds": UNKNOWN,
            }

        kv_vals = [
            float(s["kv_cache_pct"])
            for s in samples
            if s.get("kv_cache_pct") is not None
        ]
        wait_vals = [
            int(s["waiting_reqs"]) for s in samples if s.get("waiting_reqs") is not None
        ]
        run_vals = [
            int(s["running_reqs"]) for s in samples if s.get("running_reqs") is not None
        ]
        gpu_vals = [
            float(s["gpu_memory_used_mb"])
            for s in samples
            if s.get("gpu_memory_used_mb") is not None
        ]
        pmem_vals = [
            float(s["process_memory_mb"])
            for s in samples
            if s.get("process_memory_mb") is not None
        ]
        start_vals = [
            float(s["process_start_time_seconds"])
            for s in samples
            if s.get("process_start_time_seconds") is not None
        ]
        uptime_vals = [
            float(s["process_uptime_seconds"])
            for s in samples
            if s.get("process_uptime_seconds") is not None
        ]

        return {
            "sample_count": len(samples),
            "coverage_present": True,
            "kv_cache_pct_mean": (
                round(sum(kv_vals) / len(kv_vals), 2) if kv_vals else UNKNOWN
            ),
            "kv_cache_pct_peak": round(max(kv_vals), 2) if kv_vals else UNKNOWN,
            "waiting_reqs_mean": (
                round(sum(wait_vals) / len(wait_vals), 2) if wait_vals else UNKNOWN
            ),
            "waiting_reqs_max": max(wait_vals) if wait_vals else UNKNOWN,
            "running_reqs_max": max(run_vals) if run_vals else UNKNOWN,
            "gpu_memory_used_mb": (
                round(sum(gpu_vals) / len(gpu_vals), 2) if gpu_vals else UNKNOWN
            ),
            "gpu_memory_used_mb_peak": round(max(gpu_vals), 2) if gpu_vals else UNKNOWN,
            "process_memory_mb": (
                round(sum(pmem_vals) / len(pmem_vals), 2) if pmem_vals else UNKNOWN
            ),
            "process_memory_mb_peak": (
                round(max(pmem_vals), 2) if pmem_vals else UNKNOWN
            ),
            "process_start_time_seconds": start_vals[-1] if start_vals else UNKNOWN,
            "process_uptime_seconds": uptime_vals[-1] if uptime_vals else UNKNOWN,
            "_start_series": start_vals,
            "_uptime_series": uptime_vals,
        }

    def _seal_and_flush_window(
        self,
        win: _OpenWindowState,
        *,
        actual_end_mono: float,
        is_partial: bool,
        interrupt_reason: str | None,
        incomplete_requests: int = 0,
    ) -> Dict[str, Any]:
        self._advance_inflight_area(win, actual_end_mono)
        eff_duration_s = max(actual_end_mono - win.win_start_mono, 1e-9)
        inflight_mean = round(win._inflight_area / eff_duration_s, 3)

        outputs = win.outputs
        stats = compute_round_statistics(outputs, eff_duration_s)
        completed_count = len(outputs)
        success_count = int(stats.get("successful_requests") or 0)
        failed_count = int(stats.get("failed_requests") or 0)
        error_rate = (
            round(failed_count / completed_count, 6) if completed_count > 0 else None
        )
        error_rate_pct = (
            round(100.0 * failed_count / completed_count, 2)
            if completed_count > 0
            else None
        )

        # Ensure throughput keys exist even when 0 requests succeeded in an active window.
        req_rps = stats.get("request_throughput_rps")
        out_tps = stats.get("output_throughput_tps")
        in_tps = stats.get("input_throughput_tps")
        tot_tps = stats.get("total_token_throughput_tps")
        if success_count == 0:
            req_rps = 0.0
            out_tps = 0.0
            in_tps = 0.0
            tot_tps = 0.0

        tel_summary = self._summarize_window_telemetry(win.telemetry_samples)
        raw_starts = tel_summary.pop("_start_series", [])
        raw_uptimes = tel_summary.pop("_uptime_series", [])

        record: Dict[str, Any] = sanitize_json_value(
            {
                "window_index": win.window_index,
                "win_start_s": win.win_start_s,
                "win_end_s": round(
                    actual_end_mono - self.t0_mono if is_partial else win.win_end_s, 6
                ),
                "nominal_end_s": win.win_end_s,
                "duration_s": round(eff_duration_s, 6),
                "win_start_unix": win.win_start_unix,
                "win_end_unix": round(
                    self.t0_unix + (actual_end_mono - self.t0_mono), 6
                ),
                "is_partial": bool(is_partial),
                "interrupt_reason": interrupt_reason,
                "status": (
                    stats.get("status")
                    if completed_count > 0
                    else ("incomplete" if interrupt_reason else "idle")
                ),
                "arrived_count": win.arrived_count,
                "completed_count": completed_count,
                "success_count": success_count,
                "failed_count": failed_count,
                "timeout_count": win.timeout_count,
                "stall_count": win.stall_count,
                "incomplete_count": int(incomplete_requests),
                "inflight_start": win.inflight_start,
                "inflight_end": self._current_inflight,
                "inflight_peak": win.inflight_peak,
                "inflight_mean": inflight_mean,
                "error_rate": error_rate,
                "error_rate_pct": error_rate_pct,
                "request_throughput_rps": _finite_float(req_rps, 4),
                "input_throughput_tps": _finite_float(in_tps, 2),
                "output_throughput_tps": _finite_float(out_tps, 2),
                "total_token_throughput_tps": _finite_float(tot_tps, 2),
                "total_prompt_tokens": int(stats.get("total_prompt_tokens") or 0),
                "total_completion_tokens": int(
                    stats.get("total_completion_tokens") or 0
                ),
                "metrics": stats.get("metrics") or {},
                "telemetry": tel_summary,
                "correlated_request_ids": list(win.request_ids),
                "failed_request_ids": list(win.failed_request_ids),
                "timeout_request_ids": list(win.timeout_request_ids),
                "stall_request_ids": list(win.stall_request_ids),
                "request_ids_truncated": win.total_correlated_ids
                > len(win.request_ids),
                "_lifecycle_starts": raw_starts,
                "_lifecycle_uptimes": raw_uptimes,
            }
        )

        # Strip internal lifecycle series before writing JSONL line.
        disk_record = {k: v for k, v in record.items() if not k.startswith("_")}
        if self._fh is not None:
            self._fh.write(
                json.dumps(disk_record, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )
            self._fh.flush()

        # Release raw OutputMetric objects and telemetry sample dicts immediately.
        win.outputs.clear()
        win.telemetry_samples.clear()
        self._open_windows.pop(win.window_index, None)

        self.closed_windows.append(record)
        self._closed_window_count += 1
        if (
            self.max_retained_windows is not None
            and self.max_retained_windows > 0
            and len(self.closed_windows) > self.max_retained_windows
        ):
            self.closed_windows.pop(0)
        return disk_record


def _extract_stat(
    window: Mapping[str, Any], metric_key: str, stat_name: str
) -> float | None:
    metrics = window.get("metrics") or {}
    block = metrics.get(metric_key)
    if not isinstance(block, Mapping):
        return None
    return _finite_float(block.get(stat_name))


def _check_monotonic_growth(
    values: Sequence[float | None],
    *,
    min_points: int = 3,
    min_rel_increase: float = 0.10,
    min_step_ratio: float = 0.75,
) -> tuple[bool, float | None, float]:
    """Detect sustained upward trend across a numeric window series."""
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if len(clean) < min_points:
        return False, None, 0.0
    start_val = clean[0]
    end_val = clean[-1]
    if end_val <= start_val:
        return False, None, 0.0
    if start_val > 0.0:
        rel_inc = (end_val - start_val) / start_val
    else:
        rel_inc = 1.0 if end_val > 0.0 else 0.0
    if rel_inc < min_rel_increase:
        return False, round(rel_inc, 4), 0.0

    steps = len(clean) - 1
    non_decreasing = sum(1 for i in range(steps) if clean[i + 1] >= clean[i])
    strictly_up = sum(1 for i in range(steps) if clean[i + 1] > clean[i])
    step_ratio = non_decreasing / steps
    is_growing = step_ratio >= min_step_ratio and strictly_up >= max(1, steps // 2)
    return is_growing, round(rel_inc, 4), round(step_ratio, 4)


def _detect_process_restarts(
    windows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Detect process restarts from start_time jumps or uptime resets across windows."""
    start_points: List[tuple[int, float]] = []
    uptime_points: List[tuple[int, float]] = []

    for w in windows:
        w_idx = int(w.get("window_index", 0))
        for val in w.get("_lifecycle_starts") or []:
            start_points.append((w_idx, float(val)))
        for val in w.get("_lifecycle_uptimes") or []:
            uptime_points.append((w_idx, float(val)))
        tel = w.get("telemetry") or {}
        if not (w.get("_lifecycle_starts")) and isinstance(
            tel.get("process_start_time_seconds"), (int, float)
        ):
            start_points.append((w_idx, float(tel["process_start_time_seconds"])))
        if not (w.get("_lifecycle_uptimes")) and isinstance(
            tel.get("process_uptime_seconds"), (int, float)
        ):
            uptime_points.append((w_idx, float(tel["process_uptime_seconds"])))

    if len(start_points) < 2 and len(uptime_points) < 2:
        return {
            "status": UNKNOWN,
            "restart_detected": UNKNOWN,
            "restart_count": UNKNOWN,
            "events": [],
            "evidence": "insufficient_process_lifecycle_samples",
        }

    events: List[Dict[str, Any]] = []
    restart_windows: set[int] = set()

    for i in range(1, len(start_points)):
        prev_idx, prev_val = start_points[i - 1]
        curr_idx, curr_val = start_points[i]
        if curr_val - prev_val > 1.0:
            restart_windows.add(curr_idx)
            events.append(
                {
                    "window_index": curr_idx,
                    "prev_window_index": prev_idx,
                    "signal": "process_start_time_seconds",
                    "prev_value": round(prev_val, 3),
                    "curr_value": round(curr_val, 3),
                }
            )

    for i in range(1, len(uptime_points)):
        prev_idx, prev_val = uptime_points[i - 1]
        curr_idx, curr_val = uptime_points[i]
        if curr_val + 0.5 < prev_val:
            if curr_idx not in restart_windows:
                events.append(
                    {
                        "window_index": curr_idx,
                        "prev_window_index": prev_idx,
                        "signal": "process_uptime_seconds",
                        "prev_value": round(prev_val, 3),
                        "curr_value": round(curr_val, 3),
                    }
                )
                restart_windows.add(curr_idx)

    if events:
        return {
            "status": "detected",
            "restart_detected": True,
            "restart_count": len(events),
            "events": events,
            "evidence": "process_lifecycle_reset_observed",
        }
    return {
        "status": "not_detected",
        "restart_detected": False,
        "restart_count": 0,
        "events": [],
        "evidence": "process_lifecycle_continuous",
    }


def _compute_telemetry_coverage(
    windows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    total_w = len(windows)
    if total_w == 0:
        return {
            "total_windows": 0,
            "overall_coverage": 0.0,
            "sources": {},
        }

    def _cov(predicate: Callable[[Mapping[str, Any]], bool]) -> Dict[str, Any]:
        covered = sum(1 for w in windows if predicate(w))
        return {
            "covered_windows": covered,
            "total_windows": total_w,
            "coverage": round(covered / total_w, 4),
        }

    scrape_cov = _cov(
        lambda w: bool((w.get("telemetry") or {}).get("coverage_present"))
    )
    kv_cov = _cov(
        lambda w: isinstance(
            (w.get("telemetry") or {}).get("kv_cache_pct_mean"), (int, float)
        )
    )
    wait_cov = _cov(
        lambda w: isinstance(
            (w.get("telemetry") or {}).get("waiting_reqs_max"), (int, float)
        )
    )
    gpu_cov = _cov(
        lambda w: isinstance(
            (w.get("telemetry") or {}).get("gpu_memory_used_mb"), (int, float)
        )
    )
    pmem_cov = _cov(
        lambda w: isinstance(
            (w.get("telemetry") or {}).get("process_memory_mb"), (int, float)
        )
    )
    lifecycle_cov = _cov(
        lambda w: isinstance(
            (w.get("telemetry") or {}).get("process_start_time_seconds"), (int, float)
        )
        or isinstance(
            (w.get("telemetry") or {}).get("process_uptime_seconds"), (int, float)
        )
    )

    return {
        "total_windows": total_w,
        "overall_coverage": scrape_cov["coverage"],
        "sources": {
            "scrape": scrape_cov,
            "kv_cache": kv_cov,
            "waiting_queue": wait_cov,
            "gpu_memory": gpu_cov,
            "process_memory": pmem_cov,
            "process_lifecycle": lifecycle_cov,
        },
    }


def _assess_growth_and_leak(
    windows: Sequence[Mapping[str, Any]],
    *,
    latency_stat: str,
    consecutive_windows: int,
    restart_info: Mapping[str, Any],
    telemetry_coverage: Mapping[str, Any],
) -> Dict[str, Any]:
    min_trend = max(3, int(consecutive_windows))
    signals: Dict[str, Sequence[float | None]] = {
        "ttft_ms": [_extract_stat(w, "ttft_ms", latency_stat) for w in windows],
        "tpot_ms": [_extract_stat(w, "tpot_ms", latency_stat) for w in windows],
        "kv_cache_pct": [
            (
                w["telemetry"]["kv_cache_pct_mean"]
                if isinstance(
                    (w.get("telemetry") or {}).get("kv_cache_pct_mean"), (int, float)
                )
                else None
            )
            for w in windows
        ],
        "waiting_reqs": [
            (
                float(w["telemetry"]["waiting_reqs_mean"])
                if isinstance(
                    (w.get("telemetry") or {}).get("waiting_reqs_mean"), (int, float)
                )
                else None
            )
            for w in windows
        ],
        "gpu_memory_used_mb": [
            (
                w["telemetry"]["gpu_memory_used_mb"]
                if isinstance(
                    (w.get("telemetry") or {}).get("gpu_memory_used_mb"), (int, float)
                )
                else None
            )
            for w in windows
        ],
        "process_memory_mb": [
            (
                w["telemetry"]["process_memory_mb"]
                if isinstance(
                    (w.get("telemetry") or {}).get("process_memory_mb"), (int, float)
                )
                else None
            )
            for w in windows
        ],
    }

    growing_signals: List[str] = []
    signal_details: Dict[str, Any] = {}
    for name, series in signals.items():
        is_growing, rel_inc, step_ratio = _check_monotonic_growth(
            series, min_points=min_trend
        )
        signal_details[name] = {
            "sustained_growth": is_growing,
            "relative_increase": rel_inc,
            "non_decreasing_step_ratio": step_ratio,
        }
        if is_growing:
            growing_signals.append(name)

    observed_sustained_growth = len(growing_signals) > 0

    # Strict criteria for proven_resource_leak:
    # Requires direct memory telemetry (GPU or process RSS) with >=4 windows, >=0.5 coverage,
    # no confounding process restart, and strictly sustained monotonic growth >= 15%.
    sources = telemetry_coverage.get("sources") or {}
    gpu_cov = float((sources.get("gpu_memory") or {}).get("coverage") or 0.0)
    pmem_cov = float((sources.get("process_memory") or {}).get("coverage") or 0.0)
    has_memory_evidence = (gpu_cov >= 0.5) or (pmem_cov >= 0.5)
    restart_detected = restart_info.get("restart_detected") is True

    proven_memory_signals: List[str] = []
    if has_memory_evidence and not restart_detected and len(windows) >= 4:
        for mem_key, cov in (
            ("gpu_memory_used_mb", gpu_cov),
            ("process_memory_mb", pmem_cov),
        ):
            if cov < 0.5:
                continue
            mem_growing, rel_inc, step_ratio = _check_monotonic_growth(
                signals[mem_key],
                min_points=4,
                min_rel_increase=0.15,
                min_step_ratio=0.80,
            )
            if (
                mem_growing
                and rel_inc is not None
                and rel_inc >= 0.15
                and step_ratio >= 0.80
            ):
                proven_memory_signals.append(mem_key)

    proven_resource_leak = len(proven_memory_signals) > 0

    if proven_resource_leak:
        evidence_status = "proven_leak"
        explanation = (
            f"Verified monotonic memory growth (>=15%, >=80% non-decreasing steps) in "
            f"{', '.join(proven_memory_signals)} without confounding restarts."
        )
    elif observed_sustained_growth and not has_memory_evidence:
        evidence_status = "observed_growth_unproven_leak"
        explanation = (
            f"Observed sustained growth in {', '.join(growing_signals)}, but GPU/process "
            "memory telemetry is unavailable or below coverage threshold; leak is unproven."
        )
    elif observed_sustained_growth:
        evidence_status = "observed_growth_unproven_leak"
        explanation = (
            f"Observed sustained growth in {', '.join(growing_signals)}, but direct memory "
            "series did not meet monotonic resource-leak criteria."
        )
    elif not has_memory_evidence:
        evidence_status = "insufficient_memory_telemetry"
        explanation = (
            "No sustained growth observed in available metrics; GPU/process memory "
            "telemetry is absent (unknown)."
        )
    else:
        evidence_status = "no_growth"
        explanation = (
            "Metrics and memory telemetry remained stable without sustained growth."
        )

    return {
        "observed_sustained_growth": observed_sustained_growth,
        "growing_signals": growing_signals,
        "proven_resource_leak": proven_resource_leak,
        "proven_leak_signals": proven_memory_signals,
        "evidence_status": evidence_status,
        "explanation": explanation,
        "signals": signal_details,
    }


def evaluate_soak_windows(
    windows: Sequence[Mapping[str, Any]],
    *,
    steady_windows: int = 3,
    latency_stat: str = "p95",
    ttft_degradation_pct: float | None = 50.0,
    tpot_degradation_pct: float | None = 50.0,
    throughput_drop_pct: float | None = 30.0,
    max_error_rate_pct: float | None = 5.0,
    consecutive_windows: int = 2,
    recovery_timeout_s: float = 300.0,
    telemetry_enabled: bool = False,
    min_telemetry_coverage: float = 0.0,
    allow_process_restart: bool = False,
    interrupt_reason: str | None = None,
    incomplete_requests: int = 0,
    total_arrived: int = 0,
    total_success: int = 0,
    total_failed: int = 0,
) -> Dict[str, Any]:
    """Evaluate closed soak windows for baseline establishment, degradation, recovery, and final verdict."""
    clean_windows = [dict(w) for w in windows]
    total_win_count = len(clean_windows)
    telemetry_coverage = _compute_telemetry_coverage(clean_windows)
    restart_info = _detect_process_restarts(clean_windows)
    leak_assessment = _assess_growth_and_leak(
        clean_windows,
        latency_stat=latency_stat,
        consecutive_windows=consecutive_windows,
        restart_info=restart_info,
        telemetry_coverage=telemetry_coverage,
    )

    incomplete_reasons: List[str] = []
    violations: List[Dict[str, Any]] = []

    if interrupt_reason is not None:
        incomplete_reasons.append(f"interrupted:{interrupt_reason}")
    if incomplete_requests > 0:
        incomplete_reasons.append(f"incomplete_requests:{incomplete_requests}")
    if total_arrived == 0 or (total_success == 0 and total_failed == 0):
        incomplete_reasons.append("no_completed_requests")

    if telemetry_enabled and min_telemetry_coverage > 0.0:
        cov_val = float(telemetry_coverage.get("overall_coverage") or 0.0)
        if cov_val < min_telemetry_coverage:
            incomplete_reasons.append(
                f"telemetry_coverage_below_threshold ({cov_val:.4f} < {min_telemetry_coverage:.4f})"
            )

    if total_win_count < steady_windows:
        incomplete_reasons.append(
            f"insufficient_steady_windows ({total_win_count} < {steady_windows})"
        )
    elif total_win_count == steady_windows:
        incomplete_reasons.append("no_evaluation_windows_after_steady")

    # Compute steady baseline from initial `steady_windows` windows.
    steady_slice = clean_windows[:steady_windows]
    eval_slice = clean_windows[steady_windows:]

    def _steady_mean(vals: Sequence[float | None]) -> float | None:
        clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
        if not clean:
            return None
        return round(sum(clean) / len(clean), 4)

    baseline_ttft = _steady_mean(
        [_extract_stat(w, "ttft_ms", latency_stat) for w in steady_slice]
    )
    baseline_tpot = _steady_mean(
        [_extract_stat(w, "tpot_ms", latency_stat) for w in steady_slice]
    )
    baseline_tps = _steady_mean(
        [
            _finite_float(w.get("output_throughput_tps"))
            for w in steady_slice
            if int(w.get("completed_count") or 0) > 0
        ]
    )
    baseline_err_pct = _steady_mean(
        [
            _finite_float(w.get("error_rate_pct"))
            for w in steady_slice
            if w.get("error_rate_pct") is not None
        ]
    )

    if total_win_count >= steady_windows:
        if ttft_degradation_pct is not None and (
            baseline_ttft is None or baseline_ttft <= 0.0
        ):
            incomplete_reasons.append("missing_steady_metric:ttft_ms")
        if tpot_degradation_pct is not None and (
            baseline_tpot is None or baseline_tpot < 0.0
        ):
            incomplete_reasons.append("missing_steady_metric:tpot_ms")
        if throughput_drop_pct is not None and (
            baseline_tps is None or baseline_tps <= 0.0
        ):
            incomplete_reasons.append("missing_steady_metric:output_throughput_tps")
        if max_error_rate_pct is not None and baseline_err_pct is None:
            incomplete_reasons.append("missing_steady_metric:error_rate_pct")

        if (
            max_error_rate_pct is not None
            and baseline_err_pct is not None
            and round(baseline_err_pct, 9) >= max_error_rate_pct
        ):
            violations.append(
                {
                    "type": "baseline_unhealthy_error_rate",
                    "message": (
                        f"Steady baseline error rate {baseline_err_pct:.2f}% >= "
                        f"max_error_rate_pct {max_error_rate_pct:.2f}%"
                    ),
                }
            )

    if restart_info.get("restart_detected") is True and not allow_process_restart:
        violations.append(
            {
                "type": "process_restart",
                "restart_count": restart_info.get("restart_count"),
                "events": restart_info.get("events"),
                "message": "Detected server process restart during soak stability run.",
            }
        )

    baseline = {
        "steady_windows": steady_windows,
        "latency_stat": latency_stat,
        "ttft_ms": baseline_ttft,
        "tpot_ms": baseline_tpot,
        "output_throughput_tps": baseline_tps,
        "error_rate_pct": baseline_err_pct,
    }

    # Evaluate post-steady windows for degradation & recovery transitions.
    anomalies: List[Dict[str, Any]] = []
    transient_breaches: List[Dict[str, Any]] = []
    window_timeline: List[Dict[str, Any]] = []

    consecutive_breach = 0
    candidate_windows: List[Mapping[str, Any]] = []
    in_anomaly = False
    active_anomaly: Dict[str, Any] | None = None

    for w in steady_slice:
        w_idx = int(w.get("window_index", 0))
        window_timeline.append(
            {
                "window_index": w_idx,
                "phase": "steady",
                "win_start_s": w.get("win_start_s"),
                "win_end_s": w.get("win_end_s"),
                "breached": False,
                "breach_reasons": [],
                "ttft_ms": _extract_stat(w, "ttft_ms", latency_stat),
                "ttft_change_pct": 0.0 if baseline_ttft else None,
                "tpot_ms": _extract_stat(w, "tpot_ms", latency_stat),
                "tpot_change_pct": 0.0 if baseline_tpot else None,
                "output_throughput_tps": _finite_float(w.get("output_throughput_tps")),
                "throughput_drop_pct": 0.0 if baseline_tps else None,
                "error_rate_pct": _finite_float(w.get("error_rate_pct")),
                "timeout_count": int(w.get("timeout_count") or 0),
                "stall_count": int(w.get("stall_count") or 0),
                "kv_cache_pct_mean": (w.get("telemetry") or {}).get(
                    "kv_cache_pct_mean"
                ),
                "waiting_reqs_max": (w.get("telemetry") or {}).get("waiting_reqs_max"),
            }
        )

    for w in eval_slice:
        w_idx = int(w.get("window_index", 0))
        cur_ttft = _extract_stat(w, "ttft_ms", latency_stat)
        cur_tpot = _extract_stat(w, "tpot_ms", latency_stat)
        cur_tps = _finite_float(w.get("output_throughput_tps"))
        cur_err_pct = _finite_float(w.get("error_rate_pct"))

        breach_reasons: List[str] = []
        ttft_change_pct: float | None = None
        tpot_change_pct: float | None = None
        tps_drop_pct_val: float | None = None

        if (
            ttft_degradation_pct is not None
            and baseline_ttft is not None
            and baseline_ttft > 0.0
            and cur_ttft is not None
        ):
            ttft_change_pct = ((cur_ttft - baseline_ttft) / baseline_ttft) * 100.0
            if round(ttft_change_pct, 9) >= ttft_degradation_pct:
                breach_reasons.append("ttft_degradation")

        if (
            tpot_degradation_pct is not None
            and baseline_tpot is not None
            and baseline_tpot > 0.0
            and cur_tpot is not None
        ):
            tpot_change_pct = ((cur_tpot - baseline_tpot) / baseline_tpot) * 100.0
            if round(tpot_change_pct, 9) >= tpot_degradation_pct:
                breach_reasons.append("tpot_degradation")

        is_idle_stub = (
            bool(w.get("is_partial"))
            and int(w.get("completed_count") or 0) == 0
            and int(w.get("arrived_count") or 0) == 0
            and int(w.get("inflight_peak") or 0) == 0
        )

        if (
            throughput_drop_pct is not None
            and baseline_tps is not None
            and baseline_tps > 0.0
            and cur_tps is not None
            and not is_idle_stub
        ):
            tps_drop_pct_val = ((baseline_tps - cur_tps) / baseline_tps) * 100.0
            if round(tps_drop_pct_val, 9) >= throughput_drop_pct:
                breach_reasons.append("throughput_drop")

        if max_error_rate_pct is not None and cur_err_pct is not None:
            if round(cur_err_pct, 9) >= max_error_rate_pct:
                breach_reasons.append("error_rate")

        # If window has active traffic/failures or missing required metric when all succeeded:
        if (
            int(w.get("completed_count") or 0) > 0
            and int(w.get("success_count") or 0) > 0
        ):
            if ttft_degradation_pct is not None and cur_ttft is None:
                incomplete_reasons.append(f"missing_eval_metric:ttft_ms@window_{w_idx}")
            if tpot_degradation_pct is not None and cur_tpot is None:
                incomplete_reasons.append(f"missing_eval_metric:tpot_ms@window_{w_idx}")

        breached = len(breach_reasons) > 0
        window_timeline.append(
            {
                "window_index": w_idx,
                "phase": "eval",
                "win_start_s": w.get("win_start_s"),
                "win_end_s": w.get("win_end_s"),
                "breached": breached,
                "breach_reasons": list(breach_reasons),
                "ttft_ms": cur_ttft,
                "ttft_change_pct": (
                    round(ttft_change_pct, 2) if ttft_change_pct is not None else None
                ),
                "tpot_ms": cur_tpot,
                "tpot_change_pct": (
                    round(tpot_change_pct, 2) if tpot_change_pct is not None else None
                ),
                "output_throughput_tps": cur_tps,
                "throughput_drop_pct": (
                    round(tps_drop_pct_val, 2) if tps_drop_pct_val is not None else None
                ),
                "error_rate_pct": cur_err_pct,
                "timeout_count": int(w.get("timeout_count") or 0),
                "stall_count": int(w.get("stall_count") or 0),
                "kv_cache_pct_mean": (w.get("telemetry") or {}).get(
                    "kv_cache_pct_mean"
                ),
                "waiting_reqs_max": (w.get("telemetry") or {}).get("waiting_reqs_max"),
            }
        )

        def _compute_win_metrics(win_obj: Mapping[str, Any]) -> tuple[
            float | None,
            float | None,
            float | None,
            float | None,
            float | None,
            float | None,
            float | None,
            List[str],
        ]:
            wt_ttft = _extract_stat(win_obj, "ttft_ms", latency_stat)
            wt_tpot = _extract_stat(win_obj, "tpot_ms", latency_stat)
            wt_tps = _finite_float(win_obj.get("output_throughput_tps"))
            wt_err = _finite_float(win_obj.get("error_rate_pct"))
            c_reasons: List[str] = []
            c_ttft_pct = None
            c_tpot_pct = None
            c_tps_drop = None
            if (
                ttft_degradation_pct is not None
                and baseline_ttft
                and wt_ttft is not None
            ):
                c_ttft_pct = ((wt_ttft - baseline_ttft) / baseline_ttft) * 100.0
                if round(c_ttft_pct, 9) >= ttft_degradation_pct:
                    c_reasons.append("ttft_degradation")
            if (
                tpot_degradation_pct is not None
                and baseline_tpot
                and wt_tpot is not None
            ):
                c_tpot_pct = ((wt_tpot - baseline_tpot) / baseline_tpot) * 100.0
                if round(c_tpot_pct, 9) >= tpot_degradation_pct:
                    c_reasons.append("tpot_degradation")
            if throughput_drop_pct is not None and baseline_tps and wt_tps is not None:
                c_tps_drop = ((baseline_tps - wt_tps) / baseline_tps) * 100.0
                if round(c_tps_drop, 9) >= throughput_drop_pct:
                    c_reasons.append("throughput_drop")
            if max_error_rate_pct is not None and wt_err is not None:
                if round(wt_err, 9) >= max_error_rate_pct:
                    c_reasons.append("error_rate")
            return (
                wt_ttft,
                wt_tpot,
                wt_tps,
                wt_err,
                c_ttft_pct,
                c_tpot_pct,
                c_tps_drop,
                c_reasons,
            )

        def _update_peak(anom: Dict[str, Any], win_obj: Mapping[str, Any]) -> None:
            (
                wt_ttft,
                wt_tpot,
                wt_tps,
                wt_err,
                c_ttft_pct,
                c_tpot_pct,
                c_tps_drop,
                c_reasons,
            ) = _compute_win_metrics(win_obj)
            score = 0.0
            if c_ttft_pct is not None and c_ttft_pct > 0:
                score = max(score, c_ttft_pct)
            if c_tpot_pct is not None and c_tpot_pct > 0:
                score = max(score, c_tpot_pct)
            if c_tps_drop is not None and c_tps_drop > 0:
                score = max(score, c_tps_drop)
            if wt_err is not None and wt_err > 0:
                score = max(score, wt_err)

            if score >= anom["_peak_score"]:
                anom["_peak_score"] = score
                anom["peak_window"] = int(win_obj.get("window_index", 0))
                anom["peak_values"] = {
                    "ttft_ms": wt_ttft,
                    "tpot_ms": wt_tpot,
                    "output_throughput_tps": wt_tps,
                    "error_rate_pct": wt_err,
                }
            for reason in c_reasons:
                if reason not in anom["reasons"]:
                    anom["reasons"].append(reason)
            for req_id in win_obj.get("correlated_request_ids") or []:
                if (
                    len(anom["correlated_request_ids"]) < 200
                    and req_id not in anom["correlated_request_ids"]
                ):
                    anom["correlated_request_ids"].append(req_id)

        if breached:
            consecutive_breach += 1
            candidate_windows.append(w)
            if not in_anomaly and consecutive_breach >= consecutive_windows:
                in_anomaly = True
                first_w = candidate_windows[0]
                active_anomaly = {
                    "anomaly_id": len(anomalies) + 1,
                    "start_window": int(first_w.get("window_index", w_idx)),
                    "start_s": float(first_w.get("win_start_s", 0.0)),
                    "confirmed_window": w_idx,
                    "end_window": w_idx,
                    "end_s": float(w.get("win_end_s", 0.0)),
                    "peak_window": w_idx,
                    "peak_values": {},
                    "reasons": [],
                    "recovered": False,
                    "recovery_window": None,
                    "recovery_time_s": None,
                    "within_recovery_timeout": None,
                    "correlated_request_ids": [],
                    "_peak_score": -1.0,
                }
                for cw in candidate_windows:
                    _update_peak(active_anomaly, cw)
            elif in_anomaly and active_anomaly is not None:
                active_anomaly["end_window"] = w_idx
                active_anomaly["end_s"] = float(w.get("win_end_s", 0.0))
                _update_peak(active_anomaly, w)
        else:
            if in_anomaly and active_anomaly is not None:
                recovery_time_s = round(
                    max(0.0, active_anomaly["end_s"] - active_anomaly["start_s"]), 6
                )
                within_timeout = round(recovery_time_s, 9) <= recovery_timeout_s
                active_anomaly["recovered"] = True
                active_anomaly["recovery_window"] = w_idx
                active_anomaly["recovery_time_s"] = recovery_time_s
                active_anomaly["within_recovery_timeout"] = within_timeout
                active_anomaly.pop("_peak_score", None)
                anomalies.append(active_anomaly)
                if not within_timeout:
                    violations.append(
                        {
                            "type": "recovery_timeout_exceeded",
                            "anomaly_id": active_anomaly["anomaly_id"],
                            "start_window": active_anomaly["start_window"],
                            "end_window": active_anomaly["end_window"],
                            "recovery_time_s": recovery_time_s,
                            "recovery_timeout_s": recovery_timeout_s,
                            "message": (
                                f"Anomaly #{active_anomaly['anomaly_id']} recovered in "
                                f"{recovery_time_s:.2f}s (> recovery_timeout {recovery_timeout_s:.2f}s)."
                            ),
                        }
                    )
                active_anomaly = None
                in_anomaly = False
            elif consecutive_breach > 0:
                for tw in candidate_windows:
                    transient_breaches.append(
                        {
                            "window_index": int(tw.get("window_index", 0)),
                            "win_start_s": tw.get("win_start_s"),
                            "win_end_s": tw.get("win_end_s"),
                        }
                    )
            consecutive_breach = 0
            candidate_windows = []

    if in_anomaly and active_anomaly is not None:
        active_anomaly["recovered"] = False
        active_anomaly["within_recovery_timeout"] = False
        active_anomaly.pop("_peak_score", None)
        anomalies.append(active_anomaly)
        violations.append(
            {
                "type": "non_recovery",
                "anomaly_id": active_anomaly["anomaly_id"],
                "start_window": active_anomaly["start_window"],
                "end_window": active_anomaly["end_window"],
                "peak_window": active_anomaly["peak_window"],
                "recovery_timeout_s": recovery_timeout_s,
                "message": (
                    f"Anomaly #{active_anomaly['anomaly_id']} starting at window "
                    f"{active_anomaly['start_window']} did not recover before soak end."
                ),
            }
        )

    dedup_incomplete = list(dict.fromkeys(incomplete_reasons))
    completed_total = total_success + total_failed
    exec_status = compute_execution_status(completed_total, total_success, total_failed)

    # Verdict precedence: 2 (incomplete/error) > 1 (rule violation) > 0 (pass)
    if dedup_incomplete:
        status = (
            "incomplete"
            if (total_success > 0 or interrupt_reason is not None)
            else "error"
        )
        if total_win_count < steady_windows or any(
            r.startswith(("missing_", "telemetry_", "insufficient_", "no_evaluation"))
            for r in dedup_incomplete
        ):
            status = "incomplete"
        if total_arrived == 0 or (
            total_success == 0 and total_failed == 0 and interrupt_reason is None
        ):
            status = "error" if total_win_count == 0 else "incomplete"
        passed: bool | None = None
        exit_code = 2
    elif total_success <= 0 and not violations:
        status = "error"
        passed = None
        exit_code = 2
    elif violations:
        status = exec_status
        passed = False
        exit_code = 1
    else:
        status = exec_status
        passed = True
        exit_code = 0

    return sanitize_json_value(
        {
            "status": status,
            "passed": passed,
            "exit_code": exit_code,
            "incomplete_reasons": dedup_incomplete,
            "violations": violations,
            "baseline": baseline,
            "anomalies": anomalies,
            "transient_breaches": transient_breaches,
            "window_timeline": window_timeline,
            "telemetry_coverage": telemetry_coverage,
            "process_restart": restart_info,
            "leak_assessment": leak_assessment,
        }
    )
