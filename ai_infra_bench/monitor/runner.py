"""Background async job runner and live telemetry poller for the AIB Studio platform."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import inspect
import json
import logging
import math
import queue
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Mapping

from ai_infra_bench.monitor.case_pairing import compute_stable_sample_id
from ai_infra_bench.monitor.sanitize import (
    collect_secret_strings,
    extract_job_secrets,
    inject_job_secrets,
    redact_log_text,
    redact_secrets,
)
from ai_infra_bench.monitor.storage import StoreConflictError
from ai_infra_bench.monitor.suite_config import validate_and_normalize_job
from ai_infra_bench.monitor.telemetry import (
    parse_prometheus_text,
    post_grafana_annotation,
    probe_service_info,
    scrape_metrics_point,
    summarize_telemetry_points,
)
from ai_infra_bench.utils.req import api_url, compute_execution_status, sanitize_url

if TYPE_CHECKING:
    from ai_infra_bench.monitor.shell import TargetRegistry
    from ai_infra_bench.monitor.storage import PlatformStore

logger = logging.getLogger(__name__)


class EventBroker:
    """Thread-safe Server-Sent Events (SSE) fan-out broker."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: set[queue.Queue[dict[str, Any] | None]] = set()
        self._closed = False

    def subscribe(self) -> queue.Queue[dict[str, Any] | None]:
        q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=128)
        with self._lock:
            if self._closed:
                q.put_nowait(None)
                return q
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: queue.Queue[dict[str, Any] | None]) -> None:
        with self._lock:
            self._subscribers.discard(q)

    def publish(self, event_type: str, data: Any) -> None:
        # Always ensure SSE frames never leak credentials or non-finite values.
        safe_data = redact_secrets(data)
        payload = {"event": event_type, "data": safe_data, "ts": round(time.time(), 3)}
        with self._lock:
            if self._closed:
                return
            subscribers = list(self._subscribers)
        for q in subscribers:
            try:
                q.put_nowait(payload)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(payload)
                except queue.Empty:
                    pass

    def close_all(self) -> None:
        with self._lock:
            self._closed = True
            subscribers = list(self._subscribers)
            self._subscribers.clear()
        for q in subscribers:
            try:
                q.put_nowait(None)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(None)
                except (queue.Empty, queue.Full):
                    pass


class _JobProgressBar:
    """Task-local progress tracker that streams progress to SQLite + SSE."""

    def __init__(
        self,
        total: int,
        on_progress: Callable[[dict[str, Any]], None],
        stage_prefix: str = "",
    ) -> None:
        self.total = max(int(total), 1)
        self.completed = 0
        self.stage = stage_prefix
        self.live_tps: float | None = None
        self._on_progress = on_progress
        self._last_emit = 0.0

    def set_description(self, desc: str) -> None:
        self.stage = desc
        self._emit(force=True)

    def set_postfix(self, info: Mapping[str, Any]) -> None:
        avg_str = str(info.get("Avg TPS") or "")
        if avg_str:
            try:
                prev_tps = self.live_tps
                self.live_tps = round(float(avg_str.split()[0]), 2)
                if (
                    prev_tps is None
                    or self.completed >= self.total
                    or (time.monotonic() - self._last_emit) >= 0.35
                ):
                    self._emit(force=True)
            except ValueError:
                pass

    def update(self, n: int = 1) -> None:
        self.completed += n
        self._emit(force=self.completed >= self.total)

    def _emit(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_emit) < 0.35:
            return
        self._last_emit = now
        pct = min(99, int(round(100.0 * self.completed / self.total)))
        data: dict[str, Any] = {
            "completed": self.completed,
            "total": self.total,
            "pct": pct,
            "stage": self.stage,
        }
        if self.live_tps is not None:
            data["live_tps"] = self.live_tps
        self._on_progress(data)

    def close(self) -> None:
        return None

    def __enter__(self) -> "_JobProgressBar":
        return self

    def __exit__(self, *args: Any) -> bool:
        self.close()
        return False


def _job_sse_snapshot(job: Mapping[str, Any]) -> dict[str, Any]:
    """Build a compact, redacted job payload for SSE updates (avoiding 64KB log floods)."""
    snap = redact_secrets(dict(job))
    snap.setdefault("name", "")
    snap.setdefault("notes", "")
    logs = snap.get("logs_text")
    if isinstance(logs, str) and len(logs) > 4000:
        snap["logs_text"] = logs[-4000:]
        snap["logs_truncated_in_event"] = True
    return snap


class PlatformRunner:
    """Async execution engine for benchmarks, correctness checks, and live polling."""

    def __init__(
        self,
        store: "PlatformStore",
        registry: "TargetRegistry | None" = None,
        *,
        prometheus_url: str | None = None,
        grafana_url: str | None = None,
        poll_interval_s: float = 5.0,
    ) -> None:
        self.store = store
        self.registry = registry
        self.prometheus_url = prometheus_url
        self.grafana_url = grafana_url
        self.poll_interval_s = max(poll_interval_s, 1.0)
        self.events = EventBroker()

        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stop_async: asyncio.Event | None = None
        self._target_locks: dict[str, asyncio.Lock] = {}
        self._job_tasks: dict[str, asyncio.Task[Any]] = {}
        self._job_secrets: dict[str, dict[str, Any]] = {}
        self._secrets_lock = threading.Lock()
        self._started_lock = threading.Lock()

    def start(self) -> None:
        with self._started_lock:
            if self._thread is not None:
                return
            ready = threading.Event()

            def _run_loop() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                self._loop = loop
                self._stop_async = asyncio.Event()
                poll_task = loop.create_task(self._poll_targets_loop())
                ready.set()
                try:
                    loop.run_until_complete(self._stop_async.wait())
                finally:
                    poll_task.cancel()
                    for task in list(self._job_tasks.values()):
                        task.cancel()
                    loop.run_until_complete(
                        asyncio.gather(
                            poll_task, *self._job_tasks.values(), return_exceptions=True
                        )
                    )
                    loop.close()

            self._thread = threading.Thread(
                target=_run_loop, name="aib-platform-runner", daemon=True
            )
            self._thread.start()
            ready.wait(timeout=5.0)

    def stop(self) -> None:
        with self._started_lock:
            if self._thread is None or self._loop is None:
                return
            if self._stop_async is not None:
                self._loop.call_soon_threadsafe(self._stop_async.set)
            self.events.close_all()
            self._thread.join(timeout=2.5)
            self._thread = None
            self._loop = None
            with self._secrets_lock:
                self._job_secrets.clear()

    def submit_job(
        self,
        session_id: str,
        job_type: str,
        params: Mapping[str, Any],
        *,
        name: str | None = None,
        notes: str | None = None,
        idempotency_key: str | None = None,
        request_fingerprint: str | None = None,
    ) -> dict[str, Any]:
        job, _replayed = self.submit_job_ex(
            session_id,
            job_type,
            params,
            name=name,
            notes=notes,
            idempotency_key=idempotency_key,
            request_fingerprint=request_fingerprint,
        )
        return job

    def submit_job_ex(
        self,
        session_id: str,
        job_type: str,
        params: Mapping[str, Any],
        *,
        name: str | None = None,
        notes: str | None = None,
        idempotency_key: str | None = None,
        request_fingerprint: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        norm_type, norm_params = validate_and_normalize_job(job_type, params)
        safe_params, secret_bundle = extract_job_secrets(norm_type, norm_params)

        if idempotency_key and request_fingerprint:
            existing = self.store.lookup_idempotency(
                idempotency_key, request_fingerprint
            )
            if existing is not None:
                return existing, True

        self.start()
        job = self.store.create_job(
            session_id,
            norm_type,
            safe_params,
            name=name,
            notes=notes,
            idempotency_key=idempotency_key,
            request_fingerprint=request_fingerprint,
        )
        job_id = job["job_id"]
        if secret_bundle:
            with self._secrets_lock:
                self._job_secrets[job_id] = secret_bundle

        self.events.publish("job_updated", _job_sse_snapshot(job))
        assert self._loop is not None

        def _schedule() -> None:
            assert self._loop is not None
            task = self._loop.create_task(self._execute_job(job_id))
            self._job_tasks[job_id] = task
            task.add_done_callback(lambda _t: self._job_tasks.pop(job_id, None))

        self._loop.call_soon_threadsafe(_schedule)
        return job, False

    def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        job = self.store.get_job(job_id)
        if job is None:
            return None

        cur_status = job["status"]
        # Terminal-state protection (S01):
        # - Repeat cancel on already-cancelled job is idempotent (keeps state unchanged).
        # - Already succeeded/failed jobs cannot be transitioned to cancelled (409).
        if cur_status == "cancelled":
            return job
        if cur_status in {"succeeded", "failed"}:
            raise StoreConflictError(
                f"任务 {job_id} 已处于终态 ({cur_status})，无法取消",
                code="job_already_terminal",
                field="job_id",
                extra={"job": job},
            )

        with self._secrets_lock:
            self._job_secrets.pop(job_id, None)

        updated = self.store.update_job(
            job_id,
            status="cancelled",
            append_log="Job cancelled by user.",
            only_if_status_in=("queued", "running"),
        )
        if updated and updated["status"] != "cancelled":
            raise StoreConflictError(
                f"任务 {job_id} 已处于终态 ({updated['status']})，无法取消",
                code="job_already_terminal",
                field="job_id",
                extra={"job": updated},
            )
        if self._loop is not None and job_id in self._job_tasks:
            self._loop.call_soon_threadsafe(self._job_tasks[job_id].cancel)
        if updated:
            self.events.publish("job_updated", _job_sse_snapshot(updated))
        return updated

    def cleanup_deleted_job(self, job_id: str) -> None:
        with self._secrets_lock:
            self._job_secrets.pop(job_id, None)

    # ------------------------------------------------------------------
    # Background live metrics polling for active Pull targets
    # ------------------------------------------------------------------
    async def _poll_targets_loop(self) -> None:
        while self._stop_async is not None and not self._stop_async.is_set():
            if self.registry is not None:
                targets = self.registry.snapshot()
                pull_targets = [t for t in targets if t.mode == "pull"]
                if pull_targets:
                    await asyncio.gather(
                        *(self._poll_one_target(t) for t in pull_targets),
                        return_exceptions=True,
                    )
            try:
                await asyncio.wait_for(
                    self._stop_async.wait(), timeout=self.poll_interval_s
                )
            except asyncio.TimeoutError:
                pass

    async def _poll_one_target(self, target: Any) -> None:
        point = await asyncio.to_thread(scrape_metrics_point, target.metrics_url, 1.8)
        if point is not None:
            enriched = self.store.record_live_point(target.label, point)
            self.store.touch_target(target.label)
            self.events.publish(
                "monitor_tick", {"target": target.label, "point": enriched}
            )

    def _sample_target_now(
        self,
        session: Mapping[str, Any],
        *,
        api_key: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any] | None:
        target_label = session.get("target_label")
        if self.registry is not None and target_label and session.get("mode") == "push":
            pushed = self.registry.get_pushed_metrics(str(target_label))
            if pushed:
                pt = parse_prometheus_text(pushed)
                pt["ts"] = round(time.time(), 3)
                return pt
        metrics_url = session.get("metrics_url") or api_url(
            session["base_url"], "/metrics"
        )
        if str(metrics_url).startswith("push://"):
            return None
        return scrape_metrics_point(
            str(metrics_url), timeout=1.5, api_key=api_key, headers=headers
        )

    async def _window_sampler(
        self,
        session: Mapping[str, Any],
        stop_evt: asyncio.Event,
        samples: list[dict[str, Any]],
        *,
        api_key: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        while not stop_evt.is_set():
            pt = await asyncio.to_thread(
                self._sample_target_now,
                session,
                api_key=api_key,
                headers=headers,
            )
            if pt is not None:
                samples.append(pt)
                if lbl := session.get("target_label"):
                    self.store.record_live_point(str(lbl), pt)
            try:
                await asyncio.wait_for(stop_evt.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                pass

    # ------------------------------------------------------------------
    # Job Dispatcher
    # ------------------------------------------------------------------
    async def _execute_job(self, job_id: str) -> None:
        with self._secrets_lock:
            secret_bundle = self._job_secrets.pop(job_id, None)
        secret_strings = collect_secret_strings(secret_bundle)

        try:
            job = self.store.get_job(job_id, include_logs=False)
            if job is None or job["status"] != "queued":
                return
            session = self.store.get_session(job["session_id"])
            if session is None:
                failed = self.store.update_job(
                    job_id,
                    status="failed",
                    result_status="error",
                    error_message="Target session not found",
                    only_if_status_in=("queued", "running"),
                )
                if failed:
                    self.events.publish("job_updated", _job_sse_snapshot(failed))
                return

            if str(session["base_url"]).startswith("push://"):
                failed = self.store.update_job(
                    job_id,
                    status="failed",
                    result_status="error",
                    error_message="该 Push 目标缺少可直连的推理 HTTP 地址，请在发起测试时填写可访问的 Backend URL",
                    append_log="ERROR: target base_url is push-only and cannot receive inference requests.",
                    only_if_status_in=("queued", "running"),
                )
                if failed:
                    self.events.publish("job_updated", _job_sse_snapshot(failed))
                return

            lock_key = sanitize_url(session["base_url"])
            lock = self._target_locks.setdefault(lock_key, asyncio.Lock())
            if lock.locked():
                queued_job = self.store.update_job(
                    job_id,
                    progress={
                        "pct": 0,
                        "stage": "Waiting for active run on same backend",
                    },
                    append_log=f"Waiting for another active job on {lock_key} to finish...",
                    only_if_status_in=("queued",),
                )
                if queued_job:
                    self.events.publish("job_updated", _job_sse_snapshot(queued_job))

            async with lock:
                latest_job = self.store.get_job(job_id, include_logs=False)
                if latest_job is None or latest_job["status"] != "queued":
                    return

                runtime_params = inject_job_secrets(
                    latest_job["job_type"], latest_job["params"], secret_bundle
                )

                # Refresh server fingerprint if not yet populated.
                if not (session.get("server_info") or {}).get("reachable"):
                    probe_kwargs: dict[str, Any] = {}
                    if hdrs := runtime_params.get("headers"):
                        probe_kwargs["headers"] = hdrs
                    probed = await asyncio.to_thread(
                        probe_service_info,
                        session["base_url"],
                        runtime_params.get("api_key"),
                        **probe_kwargs,
                    )
                    if probed.get("reachable"):
                        session = (
                            self.store.update_session(
                                session["session_id"], server_info=probed
                            )
                            or session
                        )

                running_job = self.store.update_job(
                    job_id,
                    status="running",
                    progress={"pct": 2, "stage": f"Starting {latest_job['job_type']}"},
                    append_log=f"Started {latest_job['job_type']} against {session['base_url']}",
                    only_if_status_in=("queued",),
                    extra_secrets=secret_strings,
                )
                if running_job is None or running_job["status"] != "running":
                    return
                self.events.publish("job_updated", _job_sse_snapshot(running_job))

                try:
                    jtype = latest_job["job_type"]
                    if jtype == "bench":
                        outcome = await self._run_bench_job(
                            job_id, session, runtime_params, secret_strings
                        )
                    elif jtype == "slo":
                        outcome = await self._run_slo_job(
                            job_id, session, runtime_params, secret_strings
                        )
                    elif jtype == "eval_dataset":
                        outcome = await self._run_eval_dataset_job(
                            job_id, session, runtime_params, secret_strings
                        )
                    elif jtype == "eval_logits":
                        outcome = await self._run_eval_logits_job(
                            job_id, session, runtime_params, secret_strings
                        )
                    elif jtype == "eval_hidden_states":
                        outcome = await self._run_eval_hidden_states_job(
                            job_id, session, runtime_params, secret_strings
                        )
                    elif jtype == "badcase":
                        outcome = await self._run_badcase_job(
                            job_id, session, runtime_params, secret_strings
                        )
                    elif jtype == "stress":
                        outcome = await self._run_stress_job(
                            job_id, session, runtime_params, secret_strings
                        )
                    elif jtype == "suite":
                        outcome = await self._run_suite_job(
                            job_id, session, runtime_params, secret_strings
                        )
                    else:
                        raise ValueError(f"Unsupported job_type: {jtype!r}")

                    res_status = str(outcome.get("status") or "ok")
                    res_passed = outcome.get("passed")
                    inc_reason = outcome.get("incomplete_reason")

                    if res_status == "error":
                        fail_msg = inc_reason or "所有请求均执行失败"
                        failed_job = self.store.update_job(
                            job_id,
                            status="failed",
                            result_status="error",
                            result_passed=False if res_passed is False else None,
                            error_message=fail_msg,
                            progress={"pct": 100, "stage": "Failed"},
                            append_log=f"ERROR: {fail_msg}",
                            only_if_status_in=("running",),
                            extra_secrets=secret_strings,
                        )
                        if failed_job:
                            self.events.publish(
                                "job_updated", _job_sse_snapshot(failed_job)
                            )
                            self.events.publish(
                                "session_updated",
                                self.store.get_session_detail(
                                    session["session_id"], view="summary"
                                ),
                            )
                        return

                    if res_passed is False:
                        done_stage = "执行完成，校验未通过"
                        done_log = "Job finished; verification checks failed."
                    elif res_status == "partial":
                        done_stage = f"部分完成 ({inc_reason or '存在失败请求'})"
                        done_log = f"Job completed partially: {inc_reason or 'some requests failed'}"
                    else:
                        done_stage = "Completed"
                        done_log = "Job finished successfully."

                    done_job = self.store.update_job(
                        job_id,
                        status="succeeded",
                        result_status=res_status,
                        result_passed=res_passed,
                        progress={"pct": 100, "stage": done_stage},
                        append_log=done_log,
                        only_if_status_in=("running",),
                        extra_secrets=secret_strings,
                    )
                    if done_job:
                        self.events.publish("job_updated", _job_sse_snapshot(done_job))
                        self.events.publish(
                            "session_updated",
                            self.store.get_session_detail(
                                session["session_id"], view="summary"
                            ),
                        )
                except asyncio.CancelledError:
                    cancelled = self.store.update_job(
                        job_id,
                        status="cancelled",
                        append_log="Execution cancelled.",
                        only_if_status_in=("queued", "running"),
                        extra_secrets=secret_strings,
                    )
                    if cancelled:
                        self.events.publish("job_updated", _job_sse_snapshot(cancelled))
                    raise
                except Exception as exc:
                    safe_err = redact_log_text(str(exc), secret_strings)
                    logger.warning("Platform job %s failed: %s", job_id, safe_err)
                    failed = self.store.update_job(
                        job_id,
                        status="failed",
                        result_status="error",
                        error_message=safe_err,
                        append_log=f"ERROR: {safe_err}",
                        only_if_status_in=("queued", "running"),
                        extra_secrets=secret_strings,
                    )
                    if failed:
                        self.events.publish("job_updated", _job_sse_snapshot(failed))
                        self.events.publish(
                            "session_updated",
                            self.store.get_session_detail(
                                session["session_id"], view="summary"
                            ),
                        )
        finally:
            secret_bundle = None

    def _emit_job_progress(
        self,
        job_id: str,
        progress: Mapping[str, Any],
        log_line: str | None = None,
        extra_secrets: Sequence[str] = (),
    ) -> None:
        updated = self.store.update_job(
            job_id,
            progress=progress,
            append_log=log_line,
            only_if_status_in=("queued", "running"),
            extra_secrets=extra_secrets,
        )
        if updated:
            self.events.publish("job_updated", _job_sse_snapshot(updated))

    # ------------------------------------------------------------------
    # Concrete Runners (bench, slo, eval_dataset, eval_logits, hidden_states, suite)
    # ------------------------------------------------------------------
    def _resolve_model(
        self, session: Mapping[str, Any], params: Mapping[str, Any]
    ) -> str | None:
        return (
            params.get("model")
            or session.get("model")
            or (session.get("server_info") or {}).get("model")
            or (session.get("labels") or {}).get("model")
        )

    async def _run_bench_job(
        self,
        job_id: str,
        session: Mapping[str, Any],
        params: Mapping[str, Any],
        secret_strings: Sequence[str] = (),
    ) -> dict[str, Any]:
        from ai_infra_bench.performance.bench import (
            BenchRoundResult,
            execute_benchmark_rounds,
            load_requests,
            sanitized_bench_config,
        )
        from ai_infra_bench.performance.bench_utils import (
            BENCH_AIOHTTP_TIMEOUT_SECONDS,
            format_benchmark_tables,
            parse_goodput,
            set_seed,
            validate_args,
        )
        from ai_infra_bench.performance.struct import _OutputStats

        dataset = params.get("dataset")
        if (
            dataset is None
            and not params.get("prompt")
            and not params.get("payload_path")
        ):
            dataset = "random"
        raw_qps = params.get("qps")
        qps_list = (
            [float(x) for x in raw_qps]
            if isinstance(raw_qps, list) and raw_qps
            else ([float(raw_qps)] if isinstance(raw_qps, (int, float)) else None)
        )
        raw_mc = params.get("max_concurrency")
        if isinstance(raw_mc, list) and raw_mc:
            mc_list: list[int | None] = [
                int(x) if x is not None else None for x in raw_mc
            ]
        elif isinstance(raw_mc, int):
            mc_list = [raw_mc]
        else:
            mc_list = [None] if qps_list else [32]

        goodput_raw = params.get("goodput")
        if isinstance(goodput_raw, str):
            goodput_items = [tok for tok in goodput_raw.split() if tok]
        elif isinstance(goodput_raw, list):
            goodput_items = [str(tok) for tok in goodput_raw if tok]
        else:
            goodput_items = None

        model = self._resolve_model(session, params)
        input_len = (
            int(params["input_len"])
            if params.get("input_len") is not None
            else (1024 if dataset == "random" else None)
        )
        output_len = (
            int(params["output_len"]) if params.get("output_len") is not None else 256
        )
        num_requests = (
            int(params["num_requests"])
            if params.get("num_requests") is not None
            else (
                64
                if (dataset == "random" or params.get("prompt") is not None)
                else None
            )
        )
        num_warmup = (
            int(params["num_warmup_requests"])
            if params.get("num_warmup_requests") is not None
            else 5
        )
        cache_ratio = (
            float(params["cache_ratio"])
            if params.get("cache_ratio") is not None
            else 0.0
        )
        range_ratio = (
            float(params["random_range_ratio"])
            if params.get("random_range_ratio") is not None
            else 1.0
        )
        repeat = int(params["repeat"]) if params.get("repeat") is not None else 1
        burstiness = (
            float(params["burstiness"]) if params.get("burstiness") is not None else 1.0
        )
        seed = int(params["seed"]) if params.get("seed") is not None else 42
        disable_flush = bool(params.get("disable_flush_cache", False))
        disable_warmup = bool(params.get("disable_warmup", False)) or num_warmup == 0
        req_rate = (
            float(params["request_rate"])
            if params.get("request_rate") is not None
            else float("inf")
        )
        req_timeout = (
            float(params["request_timeout"])
            if params.get("request_timeout") is not None
            else float(BENCH_AIOHTTP_TIMEOUT_SECONDS)
        )
        label = str(params.get("label") or session["name"])
        workload_name = params.get("workload_name")

        ns = argparse.Namespace(
            base_url=sanitize_url(session["base_url"]),
            api_key=str(params.get("api_key") or "EMPTY"),
            headers=params.get("headers"),
            model=model,
            seed=seed,
            override_payload=params.get("override_payload"),
            dump_path=None,
            dump_content="all",
            dump_finish_reason_length=False,
            metric_path=None,
            result_path=None,
            report_to=None,
            label=label,
            service_version=(session.get("server_info") or {}).get("version"),
            goodput=goodput_items,
            num_requests=num_requests,
            num_warmup_requests=num_warmup,
            filter_constrained_grammar_requests=False,
            max_concurrency=mc_list,
            qps=qps_list,
            request_rate=req_rate,
            burstiness=burstiness,
            request_timeout=req_timeout,
            prompt=params.get("prompt"),
            payload_path=params.get("payload_path"),
            payload_regex_path=params.get("payload_path"),
            dataset=dataset,
            input_len=input_len,
            output_len=output_len,
            random_range_ratio=range_ratio,
            cache_ratio=cache_ratio,
            tokenizer=params.get("tokenizer"),
            repeat=repeat,
            with_ts=False,
            debug=False,
            disable_flush_cache=disable_flush,
            disable_warmup=disable_warmup,
        )
        validate_args(ns)
        set_seed(ns.seed)

        requests = await asyncio.to_thread(load_requests, ns)
        goodput_thresholds = parse_goodput(ns.goodput)
        workload_desc = (
            str(workload_name)
            if workload_name
            else (
                f"{dataset or 'custom'} {input_len}/{output_len}"
                if input_len is not None
                else f"{dataset or 'custom'} max_out={output_len}"
            )
            + (f" cache={cache_ratio:g}" if cache_ratio else "")
        )
        current_stage: dict[str, Any] = {
            "base_pct": 10,
            "total_rounds": 1,
            "name": "bench",
        }
        saved_runs: list[dict[str, Any]] = []
        round_statuses: list[str] = []
        incomplete_reasons: list[str] = []

        def _on_warmup_start(count: int, mode: str) -> None:
            self._emit_job_progress(
                job_id,
                {"pct": 5, "stage": f"Warmup ({count} reqs, {mode})"},
                f"Running {mode} warmup ({count} requests)...",
                extra_secrets=secret_strings,
            )

        def _progress_factory(total: int, desc: str) -> _JobProgressBar:
            if desc == "Warmup":
                return _JobProgressBar(total, lambda _p: None, "Warmup")

            base_pct = current_stage["base_pct"]
            tot = current_stage["total_rounds"]
            stage_name = current_stage["name"]

            def _on_prog(p: dict[str, Any]) -> None:
                scaled = base_pct + int((85 / max(tot, 1)) * (p["pct"] / 100.0))
                self._emit_job_progress(
                    job_id,
                    {**p, "pct": min(98, scaled), "stage": stage_name},
                    extra_secrets=secret_strings,
                )

            return _JobProgressBar(total, _on_prog, stage_name)

        async def _before_round(
            global_idx: int,
            total_rounds: int,
            rate: float,
            max_conc: int | None,
        ) -> dict[str, Any]:
            step_tag = (
                f"qps={rate:g}"
                if max_conc is None
                else f"c={max_conc}"
                + (f", qps={rate:g}" if rate != float("inf") else "")
            )
            stage_name = f"bench [{global_idx}/{total_rounds}] ({step_tag})"
            base_pct = int(10 + 85 * ((global_idx - 1) / max(total_rounds, 1)))
            current_stage["base_pct"] = base_pct
            current_stage["total_rounds"] = total_rounds
            current_stage["name"] = stage_name
            self._emit_job_progress(
                job_id,
                {"pct": base_pct, "stage": stage_name},
                f"Starting {stage_name}...",
                extra_secrets=secret_strings,
            )
            samples: list[dict[str, Any]] = []
            stop_sample = asyncio.Event()
            sampler_task = asyncio.create_task(
                self._window_sampler(
                    session,
                    stop_sample,
                    samples,
                    api_key=params.get("api_key"),
                    headers=params.get("headers"),
                )
            )
            return {
                "step_tag": step_tag,
                "stage_name": stage_name,
                "samples": samples,
                "stop_sample": stop_sample,
                "sampler_task": sampler_task,
            }

        async def _after_round(round_res: BenchRoundResult, ctx: Any) -> None:
            ctx["stop_sample"].set()
            await asyncio.gather(ctx["sampler_task"], return_exceptions=True)

            final_pt = await asyncio.to_thread(
                self._sample_target_now,
                session,
                api_key=params.get("api_key"),
                headers=params.get("headers"),
            )
            if final_pt is not None:
                ctx["samples"].append(final_pt)

            telemetry_slice = summarize_telemetry_points(ctx["samples"])
            ts_str = time.strftime(
                "%Y-%m-%d %H:%M:%S", time.localtime(round_res.t_end_unix)
            )
            stats = _OutputStats(
                round_res.outputs,
                round_res.duration_s,
                round_res.max_concurrency,
                round_res.request_rate,
                label=label,
                ts=ts_str,
                goodput_thresholds=goodput_thresholds,
                peak_concurrency=round_res.peak_concurrency,
            )
            yaml_record = stats.build_yaml_record()
            rendered_tables = format_benchmark_tables(stats)
            yaml_record["warmup"] = dict(round_res.warmup_info)
            yaml_record["flush_cache"] = dict(round_res.flush_cache_info)

            num_total = len(round_res.outputs)
            num_succ = sum(1 for o in round_res.outputs if o.success)
            num_fail = num_total - num_succ
            inc_reason = (
                f"{num_fail}/{num_total} requests failed" if num_fail > 0 else None
            )
            if inc_reason:
                incomplete_reasons.append(f"{ctx['step_tag']}: {inc_reason}")

            from ai_infra_bench.result import (
                compute_override_payload_digest,
                compute_payload_digest,
            )

            dataset_kind, payload_digest = compute_payload_digest(
                payload_path=getattr(ns, "payload_path", None),
                prompt=getattr(ns, "prompt", None),
                dataset=ns.dataset,
            )
            sampling_overrides, override_digest = compute_override_payload_digest(
                getattr(ns, "override_payload", None)
            )
            base_snap = sanitized_bench_config(ns)
            config_snapshot = redact_secrets(
                {
                    **base_snap,
                    "model": model,
                    "revision": session.get("revision"),
                    "workload_name": workload_name,
                    "dataset": dataset_kind,
                    "input_len": (
                        ns.input_len if dataset_kind in {"random", "sharegpt"} else None
                    ),
                    "output_len": ns.output_len,
                    "random_range_ratio": (
                        ns.random_range_ratio if dataset_kind == "random" else None
                    ),
                    "cache_ratio": ns.cache_ratio if dataset_kind == "random" else None,
                    "num_requests": (
                        len(requests[: ns.num_requests])
                        if ns.num_requests
                        else len(requests)
                    ),
                    "burstiness": (
                        ns.burstiness
                        if round_res.request_rate != float("inf")
                        else None
                    ),
                    "seed": ns.seed,
                    "payload_digest": payload_digest,
                    "sampling": sampling_overrides,
                    "override_payload_digest": override_digest,
                    "num_warmup_requests": ns.num_warmup_requests,
                    "disable_warmup": ns.disable_warmup,
                    "disable_flush_cache": ns.disable_flush_cache,
                    "goodput": goodput_items,
                    "goodput_slo_ms": (
                        dict(goodput_thresholds) if goodput_thresholds else None
                    ),
                    "warmup": dict(round_res.warmup_info),
                    "flush_cache": dict(round_res.flush_cache_info),
                    "round": round_res.round_index,
                    "server_args": (session.get("server_info") or {}).get("server_args")
                    or {},
                    "labels": session.get("labels") or {},
                }
            )
            yaml_record["workload_config"] = config_snapshot

            saved_run = self.store.add_bench_run(
                session_id=session["session_id"],
                job_id=job_id,
                subcommand="bench",
                workload=workload_desc,
                yaml_record=yaml_record,
                telemetry=telemetry_slice,
                config_snapshot=config_snapshot,
                status=round_res.status,
                incomplete_reason=inc_reason,
                round_num=round_res.round_index,
                t_start=round_res.t_start_unix,
                t_end=round_res.t_end_unix,
            )
            saved_runs.append(saved_run)
            round_statuses.append(round_res.status)

            try:
                from ai_infra_bench.performance.request_events import (
                    build_request_event_from_metric,
                )

                capture_chunks = bool(params.get("capture_chunks", False))
                run_events = [
                    build_request_event_from_metric(
                        out,
                        run_id=saved_run["run_id"],
                        request_id=f"{saved_run['run_id']}-{idx:05d}",
                        load_point=workload_desc,
                        round_num=round_res.round_index,
                        attempt=1,
                        role="background",
                        seq=idx,
                        capture_chunks=capture_chunks,
                    )
                    for idx, out in enumerate(round_res.outputs, start=1)
                ]
                self.store.save_bench_run_requests(saved_run["run_id"], run_events)
            except Exception:
                logger.debug("Failed to persist bench request events", exc_info=True)

            out_tps = (yaml_record.get("summary") or {}).get(
                "output_throughput_tps", 0.0
            )
            tpot_p95 = (yaml_record.get("metrics") or {}).get("tpot_ms", {}).get("p95")
            kv_peak = (telemetry_slice.get("summary") or {}).get("kv_cache_peak_pct")
            summary_line = f"Finished {ctx['step_tag']} (rep {round_res.round_index}, status={round_res.status}): " f"output_tps={out_tps} tok/s, tpot_p95={tpot_p95} ms" + (
                f", kv_peak={kv_peak}%" if kv_peak is not None else ""
            ) + (
                f", {inc_reason}" if inc_reason else ""
            )
            full_log_block = (
                f"{summary_line}\n{rendered_tables}"
                if rendered_tables
                else summary_line
            )
            round_prog: dict[str, Any] = {
                "pct": min(
                    98,
                    int(
                        10
                        + 85
                        * (
                            round_res.global_round_index
                            / max(round_res.total_rounds, 1)
                        )
                    ),
                ),
                "stage": ctx["stage_name"],
            }
            if isinstance(out_tps, (int, float)):
                round_prog["live_tps"] = round(float(out_tps), 2)
            self._emit_job_progress(
                job_id,
                round_prog,
                full_log_block,
                extra_secrets=secret_strings,
            )
            self.events.publish("bench_run_added", saved_run)

            await asyncio.to_thread(
                post_grafana_annotation,
                self.grafana_url,
                time_ms=int(round_res.t_start_unix * 1000),
                time_end_ms=int(round_res.t_end_unix * 1000),
                tags=[
                    "aib-bench",
                    str(session.get("target_label") or ""),
                    label,
                ],
                text=f"aib bench {ctx['step_tag']} ({workload_desc}) -> {out_tps} tok/s",
            )

        await execute_benchmark_rounds(
            ns,
            requests=requests,
            progress_factory=_progress_factory,
            on_warmup_start=_on_warmup_start,
            before_round=_before_round,
            after_round=_after_round,
        )

        if not round_statuses or all(s == "error" for s in round_statuses):
            agg_status = "error"
        elif any(s in {"error", "partial"} for s in round_statuses):
            agg_status = "partial"
        else:
            agg_status = "ok"

        return {
            "status": agg_status,
            "passed": None,
            "run_ids": [r["run_id"] for r in saved_runs],
            "eval_ids": [],
            "incomplete_reason": (
                "; ".join(incomplete_reasons) if incomplete_reasons else None
            ),
        }

    async def _run_slo_job(
        self,
        job_id: str,
        session: Mapping[str, Any],
        params: Mapping[str, Any],
        secret_strings: Sequence[str] = (),
    ) -> dict[str, Any]:
        from ai_infra_bench.slo import parse_slo_config, run_slo

        model = self._resolve_model(session, params)
        slo_dict = {
            "endpoint": {
                "base_url": sanitize_url(session["base_url"]),
                "api_key": str(params.get("api_key") or "EMPTY"),
                "model": model,
                **(
                    {"headers": params["headers"]}
                    if isinstance(params.get("headers"), Mapping) and params["headers"]
                    else {}
                ),
            },
            "request": {
                "input_len": (
                    int(params["input_len"])
                    if params.get("input_len") is not None
                    else 1024
                ),
                "output_len": (
                    int(params["output_len"])
                    if params.get("output_len") is not None
                    else 256
                ),
            },
            "benchmark": {
                "num_requests": (
                    int(params["num_requests"])
                    if params.get("num_requests") is not None
                    else 50
                ),
                "warmup_requests": (
                    int(params["warmup_requests"])
                    if params.get("warmup_requests") is not None
                    else 3
                ),
                "seed": int(params["seed"]) if params.get("seed") is not None else 42,
            },
            "search": {
                "parameter": str(params.get("parameter") or "qps"),
                "min": int(params["min"]) if params.get("min") is not None else 1,
                "max": int(params["max"]) if params.get("max") is not None else 32,
            },
            "conditions": params.get("conditions")
            or [
                {"metric": "success_rate", "operator": ">=", "value": 0.99},
                {"metric": "p99_ttft_ms", "operator": "<=", "value": 800.0},
            ],
        }
        config = parse_slo_config(slo_dict)
        t_start = time.time()
        self._emit_job_progress(
            job_id,
            {"pct": 25, "stage": f"SLO binary search ({config.search.parameter})"},
            f"Searching {config.search.parameter} in [{config.search.minimum}, {config.search.maximum}]...",
            extra_secrets=secret_strings,
        )
        result = await run_slo(config)
        t_end = time.time()

        best = result.get("best_value")
        best_probe = next(
            (r for r in reversed(result.get("runs") or []) if r.get("passed")),
            (result.get("runs") or [{}])[-1],
        )
        probe_metrics = best_probe.get("metrics") or {}
        yaml_rec = {
            "label": str(params.get("label") or session["name"]),
            "mode": "slo",
            "max_concurrency": probe_metrics.get("max_concurrency"),
            "request_rate": probe_metrics.get("request_rate"),
            "summary": {
                "slo_status": result.get("status"),
                "slo_parameter": result.get("search_parameter"),
                "slo_best_value": best,
                "output_throughput_tps": round(
                    float(probe_metrics.get("output_throughput") or 0.0), 2
                ),
                "total_token_throughput_tps": round(
                    float(probe_metrics.get("total_token_throughput") or 0.0), 2
                ),
                "request_throughput_rps": round(
                    float(probe_metrics.get("request_throughput") or 0.0), 4
                ),
                "probes": result.get("runs"),
            },
            "metrics": {},
        }
        saved = self.store.add_bench_run(
            session_id=session["session_id"],
            job_id=job_id,
            subcommand="slo",
            workload=f"slo:{config.search.parameter}[{config.search.minimum}..{config.search.maximum}]",
            yaml_record=yaml_rec,
            config_snapshot=redact_secrets(
                {
                    "model": model,
                    "revision": session.get("revision"),
                    "parameter": config.search.parameter,
                    "min": config.search.minimum,
                    "max": config.search.maximum,
                    "conditions": slo_dict["conditions"],
                }
            ),
            t_start=t_start,
            t_end=t_end,
        )
        self._emit_job_progress(
            job_id,
            {"pct": 95, "stage": "SLO search done"},
            f"SLO result: status={result.get('status')}, best {config.search.parameter}={best}",
            extra_secrets=secret_strings,
        )
        self.events.publish("bench_run_added", saved)
        return {
            "status": "ok",
            "passed": best is not None,
            "run_ids": [saved["run_id"]],
            "eval_ids": [],
        }

    async def _run_eval_dataset_job(
        self,
        job_id: str,
        session: Mapping[str, Any],
        params: Mapping[str, Any],
        secret_strings: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Run eval-dataset with task-local progress (zero global tqdm mutation)."""
        from ai_infra_bench.correctness.eval_dataset import base as eval_base

        evals_raw = params.get("evals") or ["gsm8k"]
        evals = (
            [str(x) for x in evals_raw]
            if isinstance(evals_raw, list)
            else [str(evals_raw)]
        )
        model = self._resolve_model(session, params)
        ns = argparse.Namespace(
            base_url=sanitize_url(session["base_url"]),
            api_key=str(params.get("api_key") or "EMPTY"),
            headers=params.get("headers"),
            model=model,
            override_payload=params.get("override_payload"),
            max_concurrency=(
                int(params["max_concurrency"])
                if params.get("max_concurrency") is not None
                else 32
            ),
            repeat=int(params["repeat"]) if params.get("repeat") is not None else 1,
            evals=evals,
            config=params.get("config"),
            dataset_path=params.get("dataset_path"),
            num_shots=(
                int(params["num_shots"]) if params.get("num_shots") is not None else 5
            ),
            num_questions=(
                int(params["num_questions"])
                if params.get("num_questions") is not None
                else None
            ),
            seed=int(params["seed"]) if params.get("seed") is not None else None,
        )
        self._emit_job_progress(
            job_id,
            {"pct": 12, "stage": f"Loading datasets: {', '.join(evals)}"},
            f"Initializing eval-dataset for {evals}...",
            extra_secrets=secret_strings,
        )
        runtime = await asyncio.to_thread(eval_base.EvalRuntime, ns)
        total_q = runtime.repeat * sum(e.get_length() for e in runtime.evals)
        if total_q <= 0:
            return {
                "status": "error",
                "passed": None,
                "run_ids": [],
                "eval_ids": [],
                "incomplete_reason": "评测数据集为空（0 题）",
            }

        pbar = _JobProgressBar(
            total_q,
            lambda p: self._emit_job_progress(job_id, p, extra_secrets=secret_strings),
            "eval-dataset",
        )
        runtime.sem = asyncio.Semaphore(runtime.max_concurrency)
        eval_sess_kwargs: dict[str, Any] = {}
        if hdrs := params.get("headers"):
            eval_sess_kwargs["extra_headers"] = hdrs
        runtime.session = eval_base._create_bench_client_session(
            runtime.max_concurrency,
            runtime.api_key,
            **eval_sess_kwargs,
        )
        recorded_runs: list[dict[str, Any]] = []
        try:
            async with runtime.session:
                for ev in runtime.evals:
                    round_rates: list[float] = []
                    round_records: list[dict[str, Any]] = []
                    all_cases: list[dict[str, Any]] = []
                    eval_t_start = time.time()
                    snap_sig = inspect.signature(ev.snapshot_cases)
                    accepts_round = "round_number" in snap_sig.parameters

                    for rep_idx in range(runtime.repeat):
                        round_num = rep_idx + 1
                        desc = (
                            f"Eval {ev.name}"
                            if runtime.repeat == 1
                            else f"Eval {ev.name} [{round_num}/{runtime.repeat}]"
                        )
                        pbar.set_description(desc)
                        tasks = [
                            asyncio.create_task(
                                runtime._run_one(
                                    ev, payload, answer, pbar, case_index=q_idx
                                )
                            )
                            for q_idx, (payload, answer) in enumerate(
                                ev.get_payload_and_answer(runtime.override_payload)
                            )
                        ]
                        t0 = time.perf_counter()
                        await asyncio.gather(*tasks)
                        dur_s = max(time.perf_counter() - t0, 1e-9)

                        r_total = len(ev.results)
                        r_succ = sum(1 for r in ev.results if not r.is_failed)
                        r_fail = sum(1 for r in ev.results if r.is_failed)
                        r_corr = sum(
                            1 for r in ev.results if r.is_right and not r.is_failed
                        )
                        r_wrong = r_total - r_corr - r_fail
                        r_trunc = sum(
                            1 for r in ev.results if r.is_truncated and not r.is_failed
                        )
                        r_status = compute_execution_status(r_total, r_succ, r_fail)
                        if r_total:
                            round_rates.append(r_corr / r_total)

                        round_cases = (
                            ev.snapshot_cases(round_number=round_num)
                            if accepts_round
                            else ev.snapshot_cases()
                        )
                        for c in round_cases:
                            c.setdefault("round", round_num)
                            if not c.get("sample_id"):
                                sid = compute_stable_sample_id(c)
                                if sid:
                                    c["sample_id"] = sid
                        all_cases.extend(round_cases)

                        r_tok = ev.token_usage()
                        round_records.append(
                            {
                                "round": round_num,
                                "status": r_status,
                                "passed": None,
                                "total_requests": r_total,
                                "successful_requests": r_succ,
                                "failed_requests": r_fail,
                                "correct_count": r_corr,
                                "wrong_count": r_wrong,
                                "truncated_requests": r_trunc,
                                "correct_rate": r_corr / r_total if r_total else 0.0,
                                "wrong_rate": r_wrong / r_total if r_total else 0.0,
                                "failed_rate": r_fail / r_total if r_total else 0.0,
                                "truncated_rate": r_trunc / r_total if r_total else 0.0,
                                "duration_s": round(dur_s, 4),
                                "tps": round(
                                    r_tok["completion_tokens"]["total"] / dur_s, 2
                                ),
                                "token_usage": r_tok,
                            }
                        )
                        # Clear ev.results for the next round cleanly.
                        ev.summary()

                    eval_t_end = time.time()
                    agg_total = sum(r["total_requests"] for r in round_records)
                    agg_succ = sum(r["successful_requests"] for r in round_records)
                    agg_fail = sum(r["failed_requests"] for r in round_records)
                    agg_corr = sum(r["correct_count"] for r in round_records)
                    agg_wrong = sum(r["wrong_count"] for r in round_records)
                    agg_trunc = sum(r["truncated_requests"] for r in round_records)
                    agg_status = compute_execution_status(agg_total, agg_succ, agg_fail)

                    multi_round: dict[str, Any] | None = None
                    if runtime.repeat > 1 and round_rates:
                        mean_rate = math.fsum(round_rates) / len(round_rates)
                        var = math.fsum(
                            (r - mean_rate) ** 2 for r in round_rates
                        ) / len(round_rates)
                        multi_round = {
                            "rounds": len(round_rates),
                            "mean_correct_rate": round(mean_rate, 6),
                            "std_correct_rate": round(math.sqrt(var), 6),
                            "min_correct_rate": round(min(round_rates), 6),
                            "max_correct_rate": round(max(round_rates), 6),
                        }

                    inc_reason = (
                        f"{agg_fail}/{agg_total} requests failed"
                        if agg_fail > 0
                        else None
                    )
                    recorded_runs.append(
                        {
                            "suite_name": ev.name,
                            "status": agg_status,
                            "passed": None,
                            "incomplete_reason": inc_reason,
                            "correct_rate": (
                                round(agg_corr / agg_total, 6) if agg_total else 0.0
                            ),
                            "wrong_rate": (
                                round(agg_wrong / agg_total, 6) if agg_total else 0.0
                            ),
                            "failed_rate": (
                                round(agg_fail / agg_total, 6) if agg_total else 0.0
                            ),
                            "truncated_rate": (
                                round(agg_trunc / agg_total, 6) if agg_total else 0.0
                            ),
                            "t_start": eval_t_start,
                            "t_end": eval_t_end,
                            "eval_meta": (
                                ev.result_metadata()
                                if hasattr(ev, "result_metadata")
                                else {
                                    "dataset": ev.name.lower().replace(" ", "_"),
                                    "num_shots": ns.num_shots,
                                    "num_questions": ev.get_length(),
                                    "prompt_template": getattr(
                                        ev, "prompt_template", None
                                    ),
                                    "default_payload": {},
                                }
                            ),
                            "summary": {
                                "max_concurrency": runtime.max_concurrency,
                                "repeat": runtime.repeat,
                                "total_requests": agg_total,
                                "successful_requests": agg_succ,
                                "failed_requests": agg_fail,
                                "correct_count": agg_corr,
                                "wrong_count": agg_wrong,
                                "truncated_requests": agg_trunc,
                                "rounds": round_records,
                                "multi_round": multi_round,
                            },
                            "cases": all_cases,
                        }
                    )
        finally:
            pbar.close()
            runtime.session = None
            runtime.sem = None

        from ai_infra_bench.result import (
            compute_file_digest,
            compute_override_payload_digest,
            compute_prompt_template_digest,
        )
        from ai_infra_bench.utils.req import sanitize_sampling_params

        override_sampling, override_digest = compute_override_payload_digest(
            params.get("override_payload")
        )
        resolved_dataset_version = params.get("dataset_version") or compute_file_digest(
            ns.dataset_path
        )

        saved_evals: list[dict[str, Any]] = []
        statuses: list[str] = []
        inc_reasons: list[str] = []
        for rec in recorded_runs:
            eval_meta = rec.get("eval_meta") or {}
            default_sampling = sanitize_sampling_params(
                eval_meta.get("default_payload")
            )
            merged_sampling = {**default_sampling, **override_sampling}
            merged_sampling.pop("model", None)
            prompt_tpl_digest = compute_prompt_template_digest(
                eval_meta.get("prompt_template")
            )
            eff_num_shots = (
                int(eval_meta["num_shots"])
                if eval_meta.get("num_shots") is not None
                else ns.num_shots
            )
            rounds_list = (rec.get("summary") or {}).get("rounds") or []
            per_round_q = (
                int(rounds_list[0].get("total_requests") or 0)
                if rounds_list and isinstance(rounds_list[0], Mapping)
                else 0
            )
            eff_num_questions = (
                int(eval_meta["num_questions"])
                if eval_meta.get("num_questions") is not None
                else (
                    ns.num_questions
                    if ns.num_questions is not None
                    else (per_round_q or None)
                )
            )
            config_snap = redact_secrets(
                {
                    "model": model,
                    "revision": session.get("revision"),
                    "suite_name": rec["suite_name"],
                    "dataset": str(
                        eval_meta.get("dataset")
                        or rec["suite_name"].lower().replace(" ", "_")
                    ),
                    "dataset_version": resolved_dataset_version,
                    "num_shots": eff_num_shots,
                    "num_questions": eff_num_questions,
                    "prompt_template_digest": prompt_tpl_digest,
                    "sampling": merged_sampling,
                    "override_payload_digest": override_digest,
                    "seed": ns.seed,
                    "max_concurrency": ns.max_concurrency,
                    "repeat": ns.repeat,
                }
            )
            saved = self.store.add_correctness_run(
                session_id=session["session_id"],
                job_id=job_id,
                eval_type="dataset",
                suite_name=rec["suite_name"],
                status=rec["status"],
                passed=None,  # Dataset accuracy without threshold is always unruled (null).
                incomplete_reason=rec["incomplete_reason"],
                dataset_version=resolved_dataset_version,
                config_snapshot=config_snap,
                correct_rate=rec["correct_rate"],
                wrong_rate=rec["wrong_rate"],
                failed_rate=rec["failed_rate"],
                truncated_rate=rec["truncated_rate"],
                summary=rec["summary"],
                cases=rec.get("cases"),
                t_start=rec.get("t_start"),
                t_end=rec.get("t_end"),
            )
            saved_evals.append(saved)
            statuses.append(rec["status"])
            if rec["incomplete_reason"]:
                inc_reasons.append(f"{rec['suite_name']}: {rec['incomplete_reason']}")
            self._emit_job_progress(
                job_id,
                {"pct": 95, "stage": f"Saved {rec['suite_name']}"},
                f"Eval {rec['suite_name']} (status={rec['status']}): "
                f"correct={rec['correct_rate']:.2%}, failed={rec['failed_rate']:.2%}, "
                f"truncated={rec['truncated_rate']:.2%}",
                extra_secrets=secret_strings,
            )
            self.events.publish("correctness_run_added", saved)

        if not statuses or all(s == "error" for s in statuses):
            agg = "error"
        elif any(s in {"error", "partial"} for s in statuses):
            agg = "partial"
        else:
            agg = "ok"
        return {
            "status": agg,
            "passed": None,
            "run_ids": [],
            "eval_ids": [e["eval_id"] for e in saved_evals],
            "incomplete_reason": "; ".join(inc_reasons) if inc_reasons else None,
        }

    def _resolve_reference_provenance(
        self,
        ref_url: str,
        session: Mapping[str, Any],
        params: Mapping[str, Any],
    ) -> dict[str, Any]:
        tgt_url = sanitize_url(session["base_url"])
        ref_sid = params.get("ref_session_id")
        ref_rev = params.get("ref_revision")
        if not ref_sid and ref_url != tgt_url:
            matched = self.store.find_online_session_by_base_url(
                ref_url, exclude_session_id=session["session_id"]
            )
            if matched is not None:
                ref_sid = matched.get("session_id")
                if not ref_rev:
                    ref_rev = matched.get("revision")
        return {
            "reference_mode": "live",
            "ref_base_url": ref_url,
            "ref_session_id": ref_sid,
            "ref_revision": ref_rev,
            "ref_eval_id": params.get("ref_eval_id"),
            "ref_file_digest": params.get("ref_file_digest"),
            "target_session_id": session["session_id"],
            "target_revision": session.get("revision"),
            "target_base_url": tgt_url,
        }

    async def _run_eval_logits_job(
        self,
        job_id: str,
        session: Mapping[str, Any],
        params: Mapping[str, Any],
        secret_strings: Sequence[str] = (),
        *,
        suite_step_index: int | None = None,
    ) -> dict[str, Any]:
        from ai_infra_bench.correctness import logits
        from ai_infra_bench.correctness.common import fetch_chat_completions
        from ai_infra_bench.result import (
            compute_override_payload_digest,
            compute_text_digest,
        )

        raw_ref = params.get("ref_base_url")
        ref_url = (
            sanitize_url(str(raw_ref).strip())
            if isinstance(raw_ref, str) and raw_ref.strip()
            else None
        )
        tgt_url = sanitize_url(session["base_url"])
        rtol = float(params["rtol"]) if params.get("rtol") is not None else 0.0
        atol = float(params["atol"]) if params.get("atol") is not None else 1e-2
        max_tokens = (
            int(params["max_tokens"]) if params.get("max_tokens") is not None else 8
        )
        top_k = (
            int(params["top_logprobs"]) if params.get("top_logprobs") is not None else 3
        )
        seed = int(params["seed"]) if params.get("seed") is not None else None
        prompt = str(params.get("prompt") or logits.PROMPT)
        model = self._resolve_model(session, params)
        step_name = str(params.get("name") or params.get("suite_name") or "").strip()
        suite_name = step_name or "eval-logits"
        step_id = (
            f"logits:{suite_name}:step_{suite_step_index}"
            if suite_step_index is not None
            else f"logits:{suite_name}"
        )

        ns = argparse.Namespace(
            base_urls=[ref_url, tgt_url] if ref_url else [tgt_url],
            api_key=str(params.get("api_key") or "EMPTY"),
            model=model,
            override_payload=params.get("override_payload"),
            prompt=prompt,
            max_tokens=max_tokens,
            top_logprobs=top_k,
            seed=seed,
            rtol=rtol,
            atol=atol,
            enable_thinking=bool(params.get("enable_thinking")),
            disable_thinking=bool(params.get("disable_thinking")),
        )
        payload = logits.build_payload(ns)
        # F02: Extract effective output-affecting parameters from the ACTUAL outgoing payload!
        effective_model = payload.get("model") or model
        effective_seed = payload.get("seed")
        effective_max_tokens = payload.get("max_tokens", max_tokens)
        effective_top_k = payload.get("top_logprobs", top_k)
        prompt_digest = compute_text_digest(
            json.dumps(
                {
                    "messages": payload.get("messages"),
                    "prompt": payload.get("prompt"),
                },
                sort_keys=True,
                ensure_ascii=False,
            )
        )
        sampling_dict, override_digest = compute_override_payload_digest(
            {
                k: v
                for k, v in payload.items()
                if k
                not in {
                    "model",
                    "stream",
                    "logprobs",
                    "top_logprobs",
                    "max_tokens",
                    "seed",
                }
            }
        )
        t_start = time.time()

        if ref_url is None:
            # Capture-only mode: never implicitly compare target against itself!
            self._emit_job_progress(
                job_id,
                {"pct": 30, "stage": "eval-logits (capture)"},
                f"Capturing target logprobs (no ref_base_url): target={tgt_url}",
                extra_secrets=secret_strings,
            )
            fetch_kwargs: dict[str, Any] = {}
            if hdrs := params.get("headers"):
                fetch_kwargs["extra_headers"] = hdrs
            responses = await fetch_chat_completions(
                [tgt_url],
                payload,
                ns.api_key,
                **fetch_kwargs,
            )
            tgt_res = logits.extract_logprobs(tgt_url, responses[0])
            t_end = time.time()

            captured_tokens = [
                {
                    "pos": idx,
                    "token_text": tok.token,
                    **(
                        {"bytes": list(tok.token_bytes)}
                        if tok.token_bytes is not None
                        else {}
                    ),
                    "logprob": round(float(tok.logprob), 8),
                    "top_logprobs": [
                        {
                            "token_text": cand.token,
                            **(
                                {"bytes": list(cand.token_bytes)}
                                if cand.token_bytes is not None
                                else {}
                            ),
                            "logprob": round(float(cand.logprob), 8),
                        }
                        for cand in tok.top_logprobs
                    ],
                }
                for idx, tok in enumerate(tgt_res.tokens)
            ]
            summary = {
                "reference_mode": "capture",
                "target_url": tgt_url,
                "step_name": step_name or None,
                "step_id": step_id,
                "suite_step_index": suite_step_index,
                "mode": tgt_res.mode,
                "endpoint": tgt_res.endpoint,
                "finish_reason": tgt_res.finish_reason,
                "prompt": prompt,
                "prompt_digest": prompt_digest,
                "total_positions": len(captured_tokens),
                "tolerances": {"rtol": rtol, "atol": atol},
                "tokens": captured_tokens,
            }
            saved = self.store.add_correctness_run(
                session_id=session["session_id"],
                job_id=job_id,
                eval_type="logits",
                suite_name=suite_name,
                status="ok",
                passed=None,  # Capture-only without reference is always unjudged.
                config_snapshot=redact_secrets(
                    {
                        "model": effective_model,
                        "revision": session.get("revision"),
                        "reference_mode": "capture",
                        "step_name": step_name or None,
                        "step_id": step_id,
                        "suite_step_index": suite_step_index,
                        "prompt_digest": prompt_digest,
                        "seed": effective_seed,
                        "sampling": sampling_dict,
                        "override_payload_digest": override_digest,
                        "rtol": rtol,
                        "atol": atol,
                        "max_tokens": effective_max_tokens,
                        "top_logprobs": effective_top_k,
                    }
                ),
                correct_rate=None,
                ref_base_url=None,
                summary=summary,
                cases=captured_tokens,
                t_start=t_start,
                t_end=t_end,
            )
            self._emit_job_progress(
                job_id,
                {"pct": 95, "stage": "eval-logits capture done"},
                f"Logits captured ({len(captured_tokens)} positions, unjudged; pair with baseline capture in Compare)",
                extra_secrets=secret_strings,
            )
            self.events.publish("correctness_run_added", saved)
            return {
                "status": "ok",
                "passed": None,
                "run_ids": [],
                "eval_ids": [saved["eval_id"]],
            }

        ref_prov = self._resolve_reference_provenance(ref_url, session, params)
        self._emit_job_progress(
            job_id,
            {"pct": 30, "stage": "eval-logits"},
            f"Comparing logprobs: ref={ref_url} vs target={tgt_url} (atol={atol:g}, rtol={rtol:g})",
            extra_secrets=secret_strings,
        )
        fetch_kwargs: dict[str, Any] = {}
        if hdrs := params.get("headers"):
            fetch_kwargs["extra_headers"] = hdrs
        responses = await fetch_chat_completions(
            [ref_url, tgt_url],
            payload,
            ns.api_key,
            **fetch_kwargs,
        )
        ref_res = logits.extract_logprobs(ref_url, responses[0])
        tgt_res = logits.extract_logprobs(tgt_url, responses[1])
        cmp_res = logits.compare_results(ref_res, tgt_res, rtol, atol, True)
        serialized = logits.serialize_comparison(cmp_res, rtol=rtol, atol=atol)
        t_end = time.time()

        positions = serialized.pop("positions", [])
        passed = bool(serialized["passed"])
        saved = self.store.add_correctness_run(
            session_id=session["session_id"],
            job_id=job_id,
            eval_type="logits",
            suite_name=suite_name,
            status="ok",
            passed=passed,
            config_snapshot=redact_secrets(
                {
                    "model": effective_model,
                    "revision": session.get("revision"),
                    "step_name": step_name or None,
                    "step_id": step_id,
                    "suite_step_index": suite_step_index,
                    "prompt_digest": prompt_digest,
                    "seed": effective_seed,
                    "sampling": sampling_dict,
                    "override_payload_digest": override_digest,
                    "rtol": rtol,
                    "atol": atol,
                    "max_tokens": effective_max_tokens,
                    "top_logprobs": effective_top_k,
                    **ref_prov,
                }
            ),
            correct_rate=serialized["token_match_rate"],
            ref_base_url=ref_url,
            summary={
                **serialized,
                "step_name": step_name or None,
                "step_id": step_id,
                "suite_step_index": suite_step_index,
                "prompt": prompt,
                "prompt_digest": prompt_digest,
                "reference_mode": "live",
                "reference_provenance": ref_prov,
            },
            cases=positions,
            t_start=t_start,
            t_end=t_end,
        )
        self._emit_job_progress(
            job_id,
            {"pct": 95, "stage": "eval-logits done"},
            f"Logits check {'PASSED' if passed else 'FAILED (执行完成，校验未通过)'} "
            f"(max |Δ| = {serialized['max_abs_diff']})",
            extra_secrets=secret_strings,
        )
        self.events.publish("correctness_run_added", saved)
        return {
            "status": "ok",
            "passed": passed,
            "run_ids": [],
            "eval_ids": [saved["eval_id"]],
        }

    async def _run_eval_hidden_states_job(
        self,
        job_id: str,
        session: Mapping[str, Any],
        params: Mapping[str, Any],
        secret_strings: Sequence[str] = (),
        *,
        suite_step_index: int | None = None,
    ) -> dict[str, Any]:
        if importlib.util.find_spec("numpy") is None:
            raise RuntimeError(
                "eval-hidden-states requires numpy; install with: pip install 'ai-infra-bench[numerical]'"
            )
        from ai_infra_bench.correctness import hidden_states
        from ai_infra_bench.correctness.common import fetch_chat_completions
        from ai_infra_bench.result import compute_text_digest

        raw_ref = params.get("ref_base_url")
        if not isinstance(raw_ref, str) or not raw_ref.strip():
            raise ValueError(
                "eval-hidden-states requires an explicit ref_base_url (implicit self-comparison is disabled)"
            )
        ref_url = sanitize_url(raw_ref.strip())
        tgt_url = sanitize_url(session["base_url"])
        ref_prov = self._resolve_reference_provenance(ref_url, session, params)
        rtol = float(params["rtol"]) if params.get("rtol") is not None else 1e-2
        atol = float(params["atol"]) if params.get("atol") is not None else 1e-2
        max_tokens = (
            int(params["max_tokens"]) if params.get("max_tokens") is not None else 1
        )
        prompt = str(params.get("prompt") or hidden_states.PROMPT)
        model = self._resolve_model(session, params)
        step_name = str(params.get("name") or params.get("suite_name") or "").strip()
        suite_name = step_name or "eval-hidden-states"
        step_id = (
            f"hidden_states:{suite_name}:step_{suite_step_index}"
            if suite_step_index is not None
            else f"hidden_states:{suite_name}"
        )
        prompt_digest = compute_text_digest(prompt)

        ns = argparse.Namespace(
            base_urls=[ref_url, tgt_url],
            api_key=str(params.get("api_key") or "EMPTY"),
            model=model,
            override_payload=params.get("override_payload"),
            prompt=prompt,
            max_tokens=max_tokens,
            rtol=rtol,
            atol=atol,
        )
        payload = hidden_states.build_payload(ns)
        t_start = time.time()
        self._emit_job_progress(
            job_id,
            {"pct": 30, "stage": "eval-hidden-states"},
            f"Comparing hidden states: ref={ref_url} vs target={tgt_url} (atol={atol:g}, rtol={rtol:g})",
            extra_secrets=secret_strings,
        )
        fetch_kwargs: dict[str, Any] = {}
        if hdrs := params.get("headers"):
            fetch_kwargs["extra_headers"] = hdrs
        responses = await fetch_chat_completions(
            [ref_url, tgt_url],
            payload,
            ns.api_key,
            **fetch_kwargs,
        )
        ref_res = hidden_states.extract_hidden_states(ref_url, responses[0])
        tgt_res = hidden_states.extract_hidden_states(tgt_url, responses[1])
        cmp_res = hidden_states.compare_results(ref_res, tgt_res, rtol, atol)
        serialized = hidden_states.serialize_comparison(cmp_res, rtol=rtol, atol=atol)
        t_end = time.time()

        passed = bool(serialized["passed"])
        saved = self.store.add_correctness_run(
            session_id=session["session_id"],
            job_id=job_id,
            eval_type="hidden_states",
            suite_name=suite_name,
            status="ok",
            passed=passed,
            config_snapshot=redact_secrets(
                {
                    "model": model,
                    "revision": session.get("revision"),
                    "step_name": step_name or None,
                    "step_id": step_id,
                    "suite_step_index": suite_step_index,
                    "prompt_digest": prompt_digest,
                    "rtol": rtol,
                    "atol": atol,
                    "max_tokens": max_tokens,
                    **ref_prov,
                }
            ),
            correct_rate=serialized["close_ratio"],
            ref_base_url=ref_url,
            summary={
                **serialized,
                "step_name": step_name or None,
                "step_id": step_id,
                "suite_step_index": suite_step_index,
                "prompt": prompt,
                "prompt_digest": prompt_digest,
                "reference_mode": "live",
                "reference_provenance": ref_prov,
            },
            t_start=t_start,
            t_end=t_end,
        )
        cos_val = serialized.get("cosine_similarity")
        cos_str = f"{cos_val:.6f}" if isinstance(cos_val, (int, float)) else "N/A"
        self._emit_job_progress(
            job_id,
            {"pct": 95, "stage": "eval-hidden-states done"},
            f"Hidden states {'PASSED' if passed else 'FAILED (执行完成，校验未通过)'} "
            f"(shape_match={serialized.get('shape_match')}, cosine={cos_str}, max|Δ|={serialized.get('max_abs_diff')})",
            extra_secrets=secret_strings,
        )
        self.events.publish("correctness_run_added", saved)
        return {
            "status": "ok",
            "passed": passed,
            "run_ids": [],
            "eval_ids": [saved["eval_id"]],
        }

    async def _run_badcase_job(
        self,
        job_id: str,
        session: Mapping[str, Any],
        params: Mapping[str, Any],
        secret_strings: Sequence[str] = (),
        *,
        suite_step_index: int | None = None,
    ) -> dict[str, Any]:
        from ai_infra_bench.badcase.runner import _read_jsonl, execute_badcases
        from ai_infra_bench.badcase.schema import (
            load_badcase_file,
            validate_badcase_spec,
        )
        from ai_infra_bench.monitor.suite_config import (
            JobValidationError,
            assert_no_custom_checker,
        )

        assert_no_custom_checker(params, prefix="badcase")
        t_start = time.time()
        model = self._resolve_model(session, params)
        suite_id = params.get("suite_id")
        suite_name = str(params.get("name") or "badcases")
        req_prios = params.get("required_priorities")
        req_cids = params.get("required_case_ids")
        case_ids = params.get("case_ids")
        tags = params.get("tags")

        if suite_id:
            stored_suite = self.store.get_badcase_suite(str(suite_id))
            if stored_suite is None:
                raise ValueError(f"Badcase 回归集不存在: {suite_id}")
            if params.get("name") in (None, "", "badcases"):
                suite_name = stored_suite["name"]
            if req_prios is None:
                req_prios = stored_suite.get("required_priorities")
            if req_cids is None:
                req_cids = stored_suite.get("required_case_ids")
            raw_doc = {
                "version": 1,
                "cases": stored_suite["cases"],
                "required_priorities": req_prios or ["P0"],
                "required_case_ids": req_cids or [],
            }
            assert_no_custom_checker(raw_doc, prefix=f"suite:{suite_id}")
            spec = validate_badcase_spec(
                raw_doc,
                case_ids=case_ids,
                tags=tags,
                required_priorities=req_prios,
                required_case_ids=req_cids,
            )
        elif params.get("cases"):
            raw_doc = {
                "version": 1,
                "cases": params["cases"],
                "required_priorities": req_prios or ["P0"],
                "required_case_ids": req_cids or [],
            }
            assert_no_custom_checker(raw_doc, prefix="badcase")
            spec = validate_badcase_spec(
                raw_doc,
                case_ids=case_ids,
                tags=tags,
                required_priorities=req_prios,
                required_case_ids=req_cids,
            )
        elif params.get("path"):
            spec = load_badcase_file(
                str(params["path"]),
                case_ids=case_ids,
                tags=tags,
                required_priorities=req_prios,
                required_case_ids=req_cids,
            )
        else:
            raise JobValidationError(
                "badcase 任务需要 suite_id、cases 或 path",
                code="missing_field",
                field="params",
            )

        if any(
            c.custom_checker or any(t.custom_checker for t in c.turns)
            for c in spec.cases
        ):
            raise JobValidationError(
                "共享 Studio 禁用自定义 Python custom_checker",
                code="custom_checker_forbidden",
                field="custom_checker",
            )

        repeat = max(1, int(params.get("repeat") or 1))
        attempts_override = (
            int(params["attempts"]) if params.get("attempts") is not None else None
        )
        max_concurrency = max(1, int(params.get("max_concurrency") or 1))
        req_timeout = float(params.get("request_timeout") or 60.0)
        override_payload = params.get("override_payload")
        import os

        api_key = str(
            params.get("api_key") or os.environ.get("OPENAI_API_KEY", "EMPTY")
        )
        step_tag = f"s{suite_step_index}" if suite_step_index is not None else "single"
        details_dir = self.store.artifacts_dir / f"badcase_{job_id}_{step_tag}"

        self._emit_job_progress(
            job_id,
            {
                "pct": 10,
                "stage": f"running badcases ({len(spec.cases)} cases, {repeat} rounds)",
            },
            f"Running badcase suite '{suite_name}' ({len(spec.cases)} case(s), repeat={repeat}, max_concurrency={max_concurrency})",
            extra_secrets=secret_strings,
        )

        badcase_extra_kwargs: dict[str, Any] = {}
        if hdrs := params.get("headers"):
            badcase_extra_kwargs["extra_headers"] = hdrs
        round_outcomes: list[dict[str, Any]] = []
        for round_idx in range(1, repeat + 1):
            out = await execute_badcases(
                spec,
                base_url=session["base_url"],
                api_key=api_key,
                model=model,
                details_dir=details_dir,
                run_id=job_id,
                round_index=round_idx,
                rounds=repeat,
                max_concurrency=max_concurrency,
                allow_custom_checker=False,
                request_timeout_s=req_timeout,
                attempts_override=attempts_override,
                override_payload=override_payload,
                **badcase_extra_kwargs,
            )
            round_outcomes.append(out)
            pct = 10 + int(80 * round_idx / repeat)
            self._emit_job_progress(
                job_id,
                {"pct": pct, "stage": f"badcase round {round_idx}/{repeat} done"},
                extra_secrets=secret_strings,
            )

        t_end = time.time()
        expected_manifest = json.loads(
            (details_dir / "expected.json").read_text(encoding="utf-8")
        )
        attempt_rows = _read_jsonl(details_dir / "cases.jsonl")

        statuses = [str(o.get("status") or "ok") for o in round_outcomes]
        if all(s == "error" for s in statuses):
            agg_status = "error"
        elif any(s != "ok" for s in statuses):
            agg_status = "partial"
        else:
            agg_status = "ok"

        total_att = sum(
            int((o.get("counts") or {}).get("total_attempts") or 0)
            for o in round_outcomes
        )
        passed_att = sum(
            int((o.get("counts") or {}).get("passed_attempts") or 0)
            for o in round_outcomes
        )
        failed_att = sum(
            int((o.get("counts") or {}).get("failed_attempts") or 0)
            for o in round_outcomes
        )
        req_errs = sum(
            int((o.get("counts") or {}).get("request_errors") or 0)
            for o in round_outcomes
        )
        chk_errs = sum(
            int((o.get("counts") or {}).get("checker_errors") or 0)
            for o in round_outcomes
        )
        unverif_att = sum(
            int((o.get("counts") or {}).get("unverifiable_attempts") or 0)
            for o in round_outcomes
        )

        agg_counts = {
            "total_cases": len(spec.cases),
            "total_attempts": total_att,
            "passed_attempts": passed_att,
            "failed_attempts": failed_att,
            "request_errors": req_errs,
            "checker_errors": chk_errs,
            "unverifiable_attempts": unverif_att,
        }
        inc_reason = None
        if agg_status != "ok" or unverif_att > 0:
            agg_passed: bool | None = None
            inc_reason = (
                f"status={agg_status}, request_errors={req_errs}, "
                f"checker_errors={chk_errs}, unverifiable={unverif_att}"
            )
            if agg_status == "ok" and unverif_att > 0:
                agg_status = "incomplete"
        elif any(
            o.get("passed") is False or o.get("required_passed") is False
            for o in round_outcomes
        ):
            agg_passed = False
        else:
            agg_passed = True

        correct_rate = (passed_att / total_att) if total_att > 0 else None
        wrong_rate = (failed_att / total_att) if total_att > 0 else None
        failed_rate = ((req_errs + chk_errs) / total_att) if total_att > 0 else None

        saved = self.store.add_correctness_run(
            session_id=session["session_id"],
            eval_type="badcase",
            suite_name=suite_name,
            passed=agg_passed,
            status=agg_status,
            incomplete_reason=inc_reason,
            round_num=repeat,
            correct_rate=correct_rate,
            wrong_rate=wrong_rate,
            failed_rate=failed_rate,
            config_snapshot=redact_secrets(
                {
                    "suite_id": suite_id,
                    "name": suite_name,
                    "model": model,
                    "required_priorities": list(spec.required_priorities),
                    "required_case_ids": list(spec.required_case_ids),
                    "repeat": repeat,
                    "attempts": attempts_override,
                    "max_concurrency": max_concurrency,
                    "allow_custom_checker": False,
                }
            ),
            summary={
                "suite_id": suite_id,
                "name": suite_name,
                "rounds": repeat,
                "required_priorities": list(spec.required_priorities),
                "required_case_ids": list(spec.required_case_ids),
                "counts": agg_counts,
                "expected_manifest": expected_manifest,
                "cases": round_outcomes[-1].get("cases") or [],
            },
            cases=attempt_rows,
            job_id=job_id,
            t_start=t_start,
            t_end=t_end,
        )
        self._emit_job_progress(
            job_id,
            {"pct": 95, "stage": "badcases done"},
            f"Badcases '{suite_name}' finished: status={agg_status}, passed={agg_passed}, "
            f"passed_attempts={passed_att}/{total_att}",
            extra_secrets=secret_strings,
        )
        self.events.publish("correctness_run_added", saved)
        return {
            "status": agg_status,
            "passed": agg_passed,
            "run_ids": [],
            "eval_ids": [saved["eval_id"]],
            "incomplete_reason": inc_reason,
        }

    async def _run_stress_job(
        self,
        job_id: str,
        session: Mapping[str, Any],
        params: Mapping[str, Any],
        secret_strings: Sequence[str] = (),
        *,
        suite_step_index: int | None = None,
    ) -> dict[str, Any]:
        import os

        from ai_infra_bench.monitor.suite_config import assert_no_custom_checker
        from ai_infra_bench.stress.runner import StressRunConfig, execute_stress_run

        assert_no_custom_checker(params, prefix="stress")
        model = self._resolve_model(session, params)
        suite_id = params.get("suite_id")
        cases_data: Mapping[str, Any] | None = None
        req_prios = params.get("required_priorities")
        req_cids = params.get("required_case_ids")
        suite_name = str(params.get("name") or "stress-check")

        if suite_id:
            stored_suite = self.store.get_badcase_suite(str(suite_id))
            if stored_suite is None:
                raise ValueError(f"Badcase 回归集不存在: {suite_id}")
            if params.get("name") in (None, "", "stress-check"):
                suite_name = f"stress:{stored_suite['name']}"
            if req_prios is None:
                req_prios = stored_suite.get("required_priorities")
            if req_cids is None:
                req_cids = stored_suite.get("required_case_ids")
            cases_data = {
                "version": 1,
                "cases": stored_suite["cases"],
                "required_priorities": req_prios or ["P0"],
                "required_case_ids": req_cids or [],
            }
            assert_no_custom_checker(cases_data, prefix=f"suite:{suite_id}")
        elif params.get("cases"):
            cases_data = {
                "version": 1,
                "cases": params["cases"],
                "required_priorities": req_prios or ["P0"],
                "required_case_ids": req_cids or [],
            }

        workload_requests = params.get("workload_requests")
        if workload_requests is None and params.get("workload_path") is None:
            in_len = max(1, int(params.get("input_len") or 64))
            out_len = max(1, int(params.get("output_len") or 16))
            filler = "hello " * max(1, in_len // 2)
            workload_requests = [
                {
                    "messages": [
                        {"role": "user", "content": f"Load test prompt: {filler}"}
                    ],
                    "max_tokens": out_len,
                    "temperature": 0,
                }
            ]

        class _JobCancelSignal:
            def __init__(self, store: Any, jid: str) -> None:
                self._store = store
                self._jid = jid

            def is_set(self) -> bool:
                cur = self._store.get_job(self._jid, include_logs=False)
                return bool(cur and cur.get("status") == "cancelled")

        step_tag = f"s{suite_step_index}" if suite_step_index is not None else "single"
        details_dir = self.store.artifacts_dir / f"stress_{job_id}_{step_tag}"
        api_key = str(
            params.get("api_key") or os.environ.get("OPENAI_API_KEY", "EMPTY")
        )
        cfg = StressRunConfig(
            base_url=session["base_url"],
            api_key=api_key,
            headers=params.get("headers"),
            model=model,
            label=suite_name,
            workload_path=params.get("workload_path"),
            workload_requests=workload_requests,
            cases_path=params.get("path"),
            cases_data=cases_data,
            specialty_groups=params.get("specialty_groups"),
            case_ids=params.get("case_ids"),
            tags=params.get("tags"),
            required_priorities=req_prios,
            required_case_ids=req_cids,
            allow_custom_checker=False,
            max_concurrency=params.get("max_concurrency"),
            qps=params.get("qps"),
            duration_s=float(params.get("duration_s") or 10.0),
            probe_interval_s=float(params.get("probe_interval_s") or 2.0),
            probe_concurrency=int(params.get("probe_concurrency") or 1),
            total_inflight_cap=params.get("total_inflight_cap"),
            warmup_requests=int(params.get("warmup_requests") or 0),
            override_payload=params.get("override_payload"),
            details_dir=details_dir,
            result_dir=details_dir.parent,
            run_id=job_id,
        )

        def _on_progress(prog: dict[str, Any]) -> None:
            self._emit_job_progress(
                job_id,
                prog,
                prog.get("stage"),
                extra_secrets=secret_strings,
            )

        t_start = time.time()
        out = await execute_stress_run(
            cfg,
            cancel_event=_JobCancelSignal(self.store, job_id),
            progress_cb=_on_progress,
        )
        t_end = time.time()

        probe_rows = []
        probes_path = details_dir / "probes.jsonl"
        if probes_path.is_file():
            for line in probes_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    probe_rows.append(json.loads(line))
        expected_manifest = None
        exp_path = details_dir / "expected.json"
        if exp_path.is_file():
            expected_manifest = json.loads(exp_path.read_text(encoding="utf-8"))

        # Persist background summary run + correctness probe run inside this session
        run_ids: list[str] = []
        bg_m = out.get("background_metrics") or {}
        if bg_m:
            saved_run = self.store.add_bench_run(
                session_id=session["session_id"],
                job_id=job_id,
                subcommand="stress",
                workload=suite_name,
                yaml_record={
                    "kind": "stress",
                    "tiers": out.get("tiers") or [],
                    "summary": bg_m,
                    "metrics": bg_m,
                },
                telemetry={},
                config_snapshot=redact_secrets(
                    {
                        "name": suite_name,
                        "max_concurrency": params.get("max_concurrency"),
                        "qps": params.get("qps"),
                        "duration_s": params.get("duration_s"),
                        "probe_interval_s": params.get("probe_interval_s"),
                    }
                ),
                status=str(out.get("status") or "ok"),
                incomplete_reason="; ".join(out.get("incomplete_reasons") or [])
                or None,
                round_num=1,
                t_start=t_start,
                t_end=t_end,
            )
            run_ids.append(saved_run["run_id"])
            self.events.publish("bench_run_added", saved_run)

            try:
                stress_events: list[dict[str, Any]] = []
                bg_file = details_dir / "background.jsonl"
                if bg_file.is_file():
                    for line in bg_file.read_text(encoding="utf-8").splitlines():
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        e2e = row.get("latency_ms")
                        ttft = row.get("ttft_ms")
                        stress_events.append(
                            {
                                "schema_version": 1,
                                "run_id": saved_run["run_id"],
                                "request_id": row.get("request_id")
                                or f"{saved_run['run_id']}-bg-{len(stress_events)+1}",
                                "load_point": row.get("tier_label") or suite_name,
                                "round": 1,
                                "attempt": 1,
                                "role": "background",
                                "seq": len(stress_events) + 1,
                                "sent_offset_ms": (
                                    (float(row["offset_s"]) * 1000.0)
                                    if row.get("offset_s") is not None
                                    else None
                                ),
                                "ttft_ms": ttft,
                                "tpot_ms": row.get("tpot_ms"),
                                "e2e_ms": e2e,
                                "max_chunk_gap_ms": None,
                                "prompt_tokens": int(row.get("prompt_tokens") or 0),
                                "completion_tokens": int(
                                    row.get("completion_tokens") or 0
                                ),
                                "cached_tokens": 0,
                                "cache_status": "unknown",
                                "success": bool(row.get("success", False)),
                                "error_category": (
                                    "none" if row.get("success") else "network_error"
                                ),
                                "error_message": row.get("error_message"),
                                "timeline_note": "Stress background request event summary",
                            }
                        )
                for p_idx, prow in enumerate(probe_rows, start=1):
                    stress_events.append(
                        {
                            "schema_version": 1,
                            "run_id": saved_run["run_id"],
                            "request_id": prow.get("request_id")
                            or f"{saved_run['run_id']}-probe-{p_idx}",
                            "load_point": prow.get("tier_label") or suite_name,
                            "round": int(prow.get("round") or 1),
                            "attempt": int(prow.get("attempt") or 1),
                            "case_id": prow.get("case_id"),
                            "role": "probe",
                            "seq": len(stress_events) + 1,
                            "e2e_ms": prow.get("latency_ms"),
                            "ttft_ms": prow.get("latency_ms"),
                            "success": bool(
                                prow.get("passed") is not False
                                and prow.get("failure_type") == "ok"
                            ),
                            "cache_status": "unknown",
                            "error_category": (
                                "none"
                                if prow.get("failure_type") == "ok"
                                else str(prow.get("failure_type") or "assertion_failed")
                            ),
                            "timeline_note": "Coordinated stress probe event",
                        }
                    )
                if stress_events:
                    self.store.save_bench_run_requests(
                        saved_run["run_id"], stress_events
                    )
            except Exception:
                logger.debug("Failed to persist stress request events", exc_info=True)

        probe_metrics = out.get("probe_metrics") or {}
        denoms = (probe_metrics.get("fault_counts") or {}).get("denominators") or {}
        valid_att = int(denoms.get("valid_attempts") or 0)
        passed_att = int(denoms.get("passed_attempts") or 0)
        failed_att = int(denoms.get("assertion_failed_attempts") or 0)
        req_errs = int(denoms.get("request_errors") or 0)
        saved_eval = self.store.add_correctness_run(
            session_id=session["session_id"],
            eval_type="badcase",
            suite_name=suite_name,
            passed=out.get("passed"),
            status=str(out.get("status") or "ok"),
            incomplete_reason="; ".join(out.get("incomplete_reasons") or []) or None,
            round_num=1,
            correct_rate=(passed_att / valid_att) if valid_att > 0 else None,
            wrong_rate=(failed_att / valid_att) if valid_att > 0 else None,
            failed_rate=(
                (req_errs / max(1, int(denoms.get("sent_attempts") or 0)))
                if int(denoms.get("sent_attempts") or 0) > 0
                else None
            ),
            config_snapshot=redact_secrets(
                {
                    "name": suite_name,
                    "suite_id": suite_id,
                    "specialty_groups": params.get("specialty_groups") or [],
                    "max_concurrency": params.get("max_concurrency"),
                    "qps": params.get("qps"),
                    "allow_custom_checker": False,
                }
            ),
            summary={
                "stress_run_id": out.get("run_id"),
                "name": suite_name,
                "overlap_proof": out.get("overlap_proof"),
                "tiers": out.get("tiers"),
                "counters": out.get("counters"),
                "probe_metrics": probe_metrics,
                "expected_manifest": expected_manifest,
            },
            cases=probe_rows,
            job_id=job_id,
            t_start=t_start,
            t_end=t_end,
        )
        self.events.publish("correctness_run_added", saved_eval)

        return {
            "status": str(out.get("status") or "ok"),
            "passed": out.get("passed"),
            "run_ids": run_ids,
            "eval_ids": [saved_eval["eval_id"]],
            "incomplete_reason": "; ".join(out.get("incomplete_reasons") or []) or None,
        }

    async def _run_suite_job(
        self,
        job_id: str,
        session: Mapping[str, Any],
        params: Mapping[str, Any],
        secret_strings: Sequence[str] = (),
    ) -> dict[str, Any]:
        steps = params.get("steps") or []
        if not isinstance(steps, list) or not steps:
            raise ValueError("suite job requires a non-empty 'steps' list")

        total_steps = len(steps)
        step_reports: list[dict[str, Any]] = [
            {
                "index": i + 1,
                "type": step.get("type"),
                "status": "pending",
                "result_status": None,
                "result_passed": None,
                "run_ids": [],
                "eval_ids": [],
                "error": None,
            }
            for i, step in enumerate(steps)
        ]
        completed_steps = 0
        all_run_ids: list[str] = []
        all_eval_ids: list[str] = []
        step_statuses: list[str] = []
        step_passed_values: list[bool] = []
        inc_reasons: list[str] = []

        for idx, step in enumerate(steps, start=1):
            stype = step.get("type")
            sparams = step.get("params") or {}
            step_reports[idx - 1]["status"] = "running"
            self._emit_job_progress(
                job_id,
                {
                    "step_index": idx,
                    "total_steps": total_steps,
                    "completed_steps": completed_steps,
                    "steps": step_reports,
                    "stage": f"Suite [{idx}/{total_steps}]: {stype}",
                },
                f"=== Suite Step [{idx}/{total_steps}]: {stype} ===",
                extra_secrets=secret_strings,
            )

            try:
                if stype == "eval_logits":
                    out = await self._run_eval_logits_job(
                        job_id, session, sparams, secret_strings, suite_step_index=idx
                    )
                elif stype == "eval_hidden_states":
                    out = await self._run_eval_hidden_states_job(
                        job_id, session, sparams, secret_strings, suite_step_index=idx
                    )
                elif stype == "eval_dataset":
                    out = await self._run_eval_dataset_job(
                        job_id, session, sparams, secret_strings
                    )
                elif stype == "badcase":
                    out = await self._run_badcase_job(
                        job_id, session, sparams, secret_strings, suite_step_index=idx
                    )
                elif stype == "stress":
                    out = await self._run_stress_job(
                        job_id, session, sparams, secret_strings, suite_step_index=idx
                    )
                elif stype == "bench":
                    out = await self._run_bench_job(
                        job_id, session, sparams, secret_strings
                    )
                elif stype == "slo":
                    out = await self._run_slo_job(
                        job_id, session, sparams, secret_strings
                    )
                else:
                    raise ValueError(f"Unknown suite step type: {stype!r}")
            except Exception as exc:
                safe_err = redact_log_text(str(exc), secret_strings)
                step_reports[idx - 1]["status"] = "failed"
                step_reports[idx - 1]["result_status"] = "error"
                step_reports[idx - 1]["error"] = safe_err
                self._emit_job_progress(
                    job_id,
                    {
                        "step_index": idx,
                        "total_steps": total_steps,
                        "completed_steps": completed_steps,
                        "steps": step_reports,
                    },
                    f"Suite Step [{idx}/{total_steps}] ({stype}) failed: {safe_err}",
                    extra_secrets=secret_strings,
                )
                raise

            st = str(out.get("status") or "ok")
            ps = out.get("passed")
            r_ids = list(out.get("run_ids") or [])
            e_ids = list(out.get("eval_ids") or [])
            all_run_ids.extend(r_ids)
            all_eval_ids.extend(e_ids)
            step_statuses.append(st)
            if isinstance(ps, bool):
                step_passed_values.append(ps)
            if out.get("incomplete_reason"):
                inc_reasons.append(f"step {idx} ({stype}): {out['incomplete_reason']}")

            step_reports[idx - 1].update(
                {
                    "status": "failed" if st == "error" else "succeeded",
                    "result_status": st,
                    "result_passed": ps,
                    "run_ids": r_ids,
                    "eval_ids": e_ids,
                    "error": out.get("incomplete_reason") if st == "error" else None,
                }
            )
            if st != "error":
                completed_steps += 1
            self._emit_job_progress(
                job_id,
                {
                    "step_index": idx,
                    "total_steps": total_steps,
                    "completed_steps": completed_steps,
                    "steps": step_reports,
                },
                extra_secrets=secret_strings,
            )
            if st == "error":
                raise RuntimeError(
                    out.get("incomplete_reason")
                    or f"Suite step {idx} ({stype}) failed with 0 successful requests"
                )

        agg_status = "partial" if any(s == "partial" for s in step_statuses) else "ok"
        agg_passed: bool | None = None
        if step_passed_values:
            agg_passed = all(step_passed_values) and agg_status == "ok"

        return {
            "status": agg_status,
            "passed": agg_passed,
            "run_ids": all_run_ids,
            "eval_ids": all_eval_ids,
            "incomplete_reason": "; ".join(inc_reasons) if inc_reasons else None,
        }
