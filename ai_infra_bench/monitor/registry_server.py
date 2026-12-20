"""Unified cross-cluster registry, NAT push relay, and Web Studio HTTP/Agent API server."""

from __future__ import annotations

import functools
import hmac
import http.cookies
import importlib.util
import ipaddress
import json
import logging
import os
import queue
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from ai_infra_bench.monitor.config import (
    DEFAULT_METRICS_PATH,
    ConfigurationError,
    ScrapeTarget,
    _datasource_host,
    _format_host_port,
    build_file_sd_targets,
    parse_labels,
)
from ai_infra_bench.monitor.report_html import (
    render_offline_compare_html,
    sanitize_export_payload,
)
from ai_infra_bench.monitor.runner import _job_sse_snapshot
from ai_infra_bench.monitor.sanitize import redact_secrets, sanitize_json_value
from ai_infra_bench.monitor.shell import ReloadError, TargetRegistry
from ai_infra_bench.monitor.storage import StoreConflictError, StoreNotFoundError
from ai_infra_bench.monitor.suite_config import (
    SUPPORTED_JOB_TYPES,
    JobValidationError,
    build_job_preview,
    compute_request_fingerprint,
    validate_and_normalize_job,
    validate_headers_opt,
)
from ai_infra_bench.monitor.telemetry import (
    parse_prometheus_text,
    probe_service_info,
    query_prometheus_range,
    resolve_studio_auth_token,
    scrape_metrics_point,
)
from ai_infra_bench.utils.req import sanitize_url
from ai_infra_bench.version import __version__

if TYPE_CHECKING:
    from ai_infra_bench.monitor.runner import PlatformRunner
    from ai_infra_bench.monitor.storage import PlatformStore

logger = logging.getLogger(__name__)

API_VERSION = "1.0"
MAX_PUSH_BODY_BYTES = 16 * 1024 * 1024
TELEMETRY_STALE_SECONDS = 30.0

_PUSHED_METRICS_ROUTE = re.compile(r"^/pushed/([^/]+)/metrics$")
_SESSION_DETAIL_ROUTE = re.compile(r"^/api/sessions/([^/]+)$")
_JOB_DETAIL_ROUTE = re.compile(r"^/api/jobs/([^/]+)$")
_JOB_CANCEL_ROUTE = re.compile(r"^/api/jobs/([^/]+)/cancel$")
_RUN_DETAIL_ROUTE = re.compile(r"^/api/runs/([^/]+)$")
_RUN_REQUESTS_ROUTE = re.compile(r"^/api/runs/([^/]+)/requests$")
_RUN_REQUEST_DETAIL_ROUTE = re.compile(r"^/api/runs/([^/]+)/requests/([^/]+)$")
_EVAL_DETAIL_ROUTE = re.compile(r"^/api/evals/([^/]+)$")
_EVAL_CASES_ROUTE = re.compile(r"^/api/evals/([^/]+)/cases$")
_BADCASE_SUITE_DETAIL_ROUTE = re.compile(r"^/api/badcases/([^/]+)$")
_BADCASE_SUITE_CASES_ROUTE = re.compile(r"^/api/badcases/([^/]+)/cases$")

_COMPARE_RULE_PARAMS = (
    "max_throughput_drop_pct",
    "max_goodput_drop_pct",
    "max_ttft_increase_pct",
    "max_tpot_increase_pct",
    "max_e2e_increase_pct",
    "max_latency_increase_pct",
    "max_accuracy_drop_pp",
    "max_failure_rate_increase_pp",
)


_AUTH_COOKIE_NAME = "aib_studio_token"


def _extract_provided_token(headers: Mapping[str, Any]) -> str:
    auth_hdr = str(headers.get("Authorization") or "").strip()
    if auth_hdr.lower().startswith("bearer "):
        return auth_hdr[7:].strip()
    if headers.get("X-AIB-Token"):
        return str(headers.get("X-AIB-Token")).strip()
    raw_cookie = str(headers.get("Cookie") or "").strip()
    if raw_cookie:
        jar: http.cookies.SimpleCookie = http.cookies.SimpleCookie()
        try:
            jar.load(raw_cookie)
        except http.cookies.CookieError:
            return ""
        morsel = jar.get(_AUTH_COOKIE_NAME)
        if morsel is not None and morsel.value:
            return str(morsel.value).strip()
    return ""


def _resolve_token_scope(
    auth_tokens: Mapping[str, str], provided: str
) -> str | None:
    if not auth_tokens:
        return "admin"
    if not provided:
        return None
    for scope in ("admin", "execute", "read"):
        expected = auth_tokens.get(scope)
        if expected and hmac.compare_digest(provided, expected):
            return scope
    return None


def _is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def _opener_for_url(url: str) -> urllib.request.OpenerDirector:
    parsed = urllib.parse.urlsplit(url)
    if _is_loopback_host(parsed.hostname):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def _can_pull_metrics(metrics_url: str, timeout: float = 2.0) -> bool:
    request = urllib.request.Request(
        metrics_url, headers={"User-Agent": "ai-infra-bench-monitoring"}
    )
    try:
        with _opener_for_url(metrics_url).open(request, timeout=timeout) as response:
            if not 200 <= response.status < 300:
                return False
            sample = response.read(4096).lstrip()
            return bool(sample) and not sample[:15].lower().startswith(
                (b"<!doctype", b"<html")
            )
    except (OSError, urllib.error.URLError):
        return False


def _serialize_target(target: ScrapeTarget) -> dict[str, Any]:
    return {
        "label": target.label,
        "base_url": target.base_url,
        "metrics_url": target.metrics_url,
        "mode": target.mode,
        "labels": target.label_dict,
    }


def _default_push_target_id(target: ScrapeTarget) -> str:
    raw = f"{socket.gethostname()}-{target.address}"
    sanitized = re.sub(r"[^a-zA-Z0-9_.-]+", "-", raw).strip("-")
    return sanitized[:120] or "pushed-0"


def _load_studio_html() -> bytes:
    asset = resources.files("ai_infra_bench.monitor").joinpath("assets", "studio.html")
    return asset.read_text(encoding="utf-8").encode("utf-8")


@functools.lru_cache(maxsize=1)
def _load_local_plotly_js() -> bytes | None:
    """Return local ``plotly.min.js`` bytes when installed, enabling 100% offline plots."""
    spec = importlib.util.find_spec("plotly")
    if spec is None or not spec.origin:
        return None
    plotly_js = Path(spec.origin).resolve().parent / "package_data" / "plotly.min.js"
    if not plotly_js.is_file():
        return None
    try:
        return plotly_js.read_bytes()
    except OSError:
        return None


def _parse_int_param(
    params: Mapping[str, list[str]],
    name: str,
    *,
    default: int | None = None,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int | None:
    vals = params.get(name)
    if not vals or vals[0] == "":
        return default
    raw = vals[0].strip()
    try:
        val = int(raw)
    except ValueError as exc:
        raise JobValidationError(
            f"查询参数 {name!r} 必须是整数，收到 {raw!r}",
            code="invalid_limit" if name == "limit" else "invalid_param",
            field=name,
        ) from exc
    if min_value is not None and val < min_value:
        raise JobValidationError(
            f"查询参数 {name!r} 必须 >= {min_value}，收到 {val}",
            code="invalid_limit" if name == "limit" else "invalid_param",
            field=name,
        )
    if max_value is not None and val > max_value:
        raise JobValidationError(
            f"查询参数 {name!r} 必须 <= {max_value}，收到 {val}",
            code="invalid_limit" if name == "limit" else "invalid_param",
            field=name,
        )
    return val


def _parse_float_param(
    params: Mapping[str, list[str]],
    name: str,
    *,
    default: float | None = None,
) -> float | None:
    vals = params.get(name)
    if not vals or vals[0] == "":
        return default
    raw = vals[0].strip()
    try:
        val = float(raw)
    except ValueError as exc:
        raise JobValidationError(
            f"查询参数 {name!r} 必须是数值，收到 {raw!r}",
            code="invalid_param",
            field=name,
        ) from exc
    if val != val or val in (float("inf"), float("-inf")):
        raise JobValidationError(
            f"查询参数 {name!r} 必须是有限数值",
            code="invalid_param",
            field=name,
        )
    return val


def _parse_bool_param(
    params: Mapping[str, list[str]], name: str, default: bool = False
) -> bool:
    vals = params.get(name)
    if not vals or vals[0] == "":
        return default
    return vals[0].strip().lower() in {"1", "true", "yes", "on"}


def _first_param(params: Mapping[str, list[str]], name: str) -> str | None:
    vals = params.get(name)
    if not vals:
        return None
    s = vals[0].strip()
    return s if s else None


class _IPv6ThreadingHTTPServer(ThreadingHTTPServer):
    address_family = socket.AF_INET6
    daemon_threads = True
    block_on_close = False


class _IPv4ThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False


class RegistryServer:
    """Unified HTTP control plane for monitoring registration and Benchmark Studio."""

    def __init__(
        self,
        registry: TargetRegistry,
        listen_address: str,
        port: int,
        *,
        store: "PlatformStore | None" = None,
        runner: "PlatformRunner | None" = None,
        prometheus_port: int | None = None,
        grafana_port: int | None = None,
        auth_tokens: Mapping[str, str] | None = None,
    ):
        self.registry = registry
        self.listen_address = listen_address
        self.prometheus_port = prometheus_port
        self.grafana_port = grafana_port

        # Optional scoped access tokens (read / execute / admin).
        # Defaults to open local access when unset so lightweight startup is preserved.
        env_tokens = {
            "read": os.environ.get("AIB_STUDIO_READ_TOKEN", "").strip(),
            "execute": os.environ.get("AIB_STUDIO_EXEC_TOKEN", "").strip(),
            "admin": os.environ.get("AIB_STUDIO_ADMIN_TOKEN", "").strip(),
        }
        merged_tokens = {k: v for k, v in env_tokens.items() if v}
        if auth_tokens:
            for k, v in auth_tokens.items():
                if v:
                    merged_tokens[str(k)] = str(v)
        self._auth_tokens: dict[str, str] = merged_tokens

        self._owns_store = False
        self._owns_runner = False
        if store is None:
            from ai_infra_bench.monitor.storage import PlatformStore

            base_dir = (
                registry.sd_file_path.parent
                if registry.sd_file_path is not None
                else registry.config_path.parent
            )
            store = PlatformStore(Path(base_dir) / "platform.db")
            self._owns_store = True
        self.store = store

        if runner is None:
            from ai_infra_bench.monitor.runner import PlatformRunner

            graf_url = (
                f"http://{_datasource_host(listen_address)}:{grafana_port}"
                if grafana_port is not None
                else None
            )
            runner = PlatformRunner(
                self.store,
                self.registry,
                prometheus_url=self.registry.prometheus_url,
                grafana_url=graf_url,
            )
            self._owns_runner = True
        self.runner = runner

        # Sync any initial static targets into online ServiceSessions.
        for initial_target in self.registry.snapshot():
            self.store.upsert_online_session(
                base_url=initial_target.base_url,
                target_label=initial_target.label,
                metrics_url=initial_target.metrics_url,
                mode=initial_target.mode,
                labels=initial_target.label_dict,
            )

        bind_host = listen_address.strip("[]")
        relay_host = _datasource_host(listen_address).strip("[]")
        server_cls = (
            _IPv6ThreadingHTTPServer if ":" in bind_host else _IPv4ThreadingHTTPServer
        )
        self._server = server_cls((bind_host, port), self._make_handler())
        self.port = self._server.server_port
        self.relay_address = _format_host_port(relay_host, self.port)
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        if self._owns_runner:
            self.runner.start()
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="aib-monitor-registry",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self.runner.events.close_all()
        if self._thread is None:
            self._server.server_close()
            if self._owns_runner:
                self.runner.stop()
            if self._owns_store:
                self.store.close()
            return
        # Shutdown and close the HTTP server first so the listening port is
        # released immediately without waiting for background runner teardown.
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)
        self._thread = None
        if self._owns_runner:
            self.runner.stop()
        if self._owns_store:
            self.store.close()

    def _sync_expired_push_sessions(
        self, active_targets: Sequence[ScrapeTarget]
    ) -> None:
        active_labels = {t.label for t in active_targets}
        push_labels = self.store.list_online_push_target_labels()
        stale = [lbl for lbl in push_labels if lbl not in active_labels]
        if stale:
            self.store.mark_targets_offline(stale)

    def _probe_and_enrich_async(
        self,
        session_id: str,
        base_url: str,
        *,
        api_key: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        hdr_copy = dict(headers) if headers else None

        def _bg() -> None:
            if base_url.startswith("push://"):
                return
            info = probe_service_info(
                base_url, api_key=api_key, timeout=2.0, headers=hdr_copy
            )
            if info.get("reachable"):
                updated = self.store.update_session(session_id, server_info=info)
                if updated:
                    self.runner.events.publish("session_updated", updated)

        threading.Thread(target=_bg, daemon=True).start()

    def _check_scope_auth(self, scope: str, headers: Mapping[str, Any]) -> bool:
        """Enforce optional token auth when configured for ``read``/``execute``/``admin``."""
        if not self._auth_tokens:
            return True
        required = self._auth_tokens.get(scope)
        if not required:
            return True
        provided = _extract_provided_token(headers)
        if not provided:
            return False
        # Admin token supersedes execute & read; execute supersedes read.
        allowed = [required]
        if scope == "read":
            for k in ("execute", "admin"):
                if tok := self._auth_tokens.get(k):
                    allowed.append(tok)
        elif scope == "execute":
            if tok := self._auth_tokens.get("admin"):
                allowed.append(tok)
        return any(hmac.compare_digest(provided, tok) for tok in allowed)

    def _request_auth_scope(self, headers: Mapping[str, Any]) -> str | None:
        if not self._auth_tokens:
            return "admin"
        return _resolve_token_scope(self._auth_tokens, _extract_provided_token(headers))

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _send_json(
                self,
                status: int,
                payload: Any,
                *,
                extra_headers: Mapping[str, str] | None = None,
            ) -> None:
                safe = sanitize_json_value(redact_secrets(payload))
                body = (json.dumps(safe, ensure_ascii=False) + "\n").encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_error_json(
                self,
                status: int,
                message: str,
                *,
                code: str,
                field: str | None = None,
                extra: Mapping[str, Any] | None = None,
            ) -> None:
                payload: dict[str, Any] = {"error": message, "code": code}
                if field:
                    payload["field"] = field
                if extra:
                    payload.update(extra)
                self._send_json(status, payload)

            def _send_bytes(
                self,
                status: int,
                body: bytes,
                content_type: str,
                *,
                extra_headers: Mapping[str, str] | None = None,
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-store")
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_text(
                self,
                status: int,
                text: str,
                content_type: str = "text/plain; version=0.0.4; charset=utf-8",
            ) -> None:
                self._send_bytes(status, text.encode("utf-8"), content_type)

            def _require_scope(self, scope: str) -> bool:
                if outer._check_scope_auth(scope, self.headers):
                    return True
                self._send_error_json(
                    401,
                    f"需要 {scope} 权限令牌",
                    code="unauthorized",
                )
                return False

            def _read_body(self) -> bytes:
                raw_len = self.headers.get("Content-Length")
                if raw_len is None:
                    raise JobValidationError(
                        "Content-Length header is required",
                        code="missing_header",
                        field="Content-Length",
                    )
                length = int(raw_len)
                if length < 0 or length > MAX_PUSH_BODY_BYTES:
                    raise JobValidationError(
                        f"payload size {length} exceeds limit",
                        code="payload_too_large",
                    )
                return self.rfile.read(length)

            def _read_json_object(self) -> Mapping[str, Any]:
                raw = self._read_body()
                if not raw.strip():
                    return {}
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, ValueError) as exc:
                    raise JobValidationError(
                        f"无效的 JSON 请求体: {exc}", code="invalid_json"
                    ) from exc
                if not isinstance(parsed, Mapping):
                    raise JobValidationError(
                        "request body must be a JSON object", code="invalid_json"
                    )
                return parsed

            def _parse_compare_args(
                self, params: Mapping[str, list[str]]
            ) -> dict[str, Any]:
                raw_ids = _first_param(params, "sessions") or ""
                ids = [s.strip() for s in raw_ids.split(",") if s.strip()]
                if not ids:
                    raise JobValidationError(
                        "缺少必需的 sessions 参数（例如 sessions=sess_a,sess_b）",
                        code="missing_field",
                        field="sessions",
                    )
                if len(ids) > 2:
                    raise JobValidationError(
                        "sessions 最多支持 2 个会话 ID（基线,候选）",
                        code="invalid_param",
                        field="sessions",
                    )
                stat = (_first_param(params, "stat") or "p95").lower()
                if stat not in {"mean", "p50", "p95", "p99"}:
                    raise JobValidationError(
                        f"不支持的统计口径 {stat!r}，可选: p95, p50, p99, mean",
                        code="invalid_param",
                        field="stat",
                    )
                view = (_first_param(params, "view") or "full").lower()
                if view not in {"full", "summary"}:
                    raise JobValidationError(
                        f"不支持的视图模式 {view!r}，可选: full, summary",
                        code="invalid_param",
                        field="view",
                    )
                rules: dict[str, float] = {}
                for rname in _COMPARE_RULE_PARAMS:
                    rval = _parse_float_param(params, rname)
                    if rval is not None:
                        if rval < 0:
                            raise JobValidationError(
                                f"阈值 {rname} 必须 >= 0",
                                code="invalid_param",
                                field=rname,
                            )
                        rules[rname] = rval
                return {
                    "session_ids": ids,
                    "baseline_job_id": _first_param(params, "baseline_job_id"),
                    "candidate_job_id": _first_param(params, "candidate_job_id"),
                    "workload": _first_param(params, "workload"),
                    "workload_q": _first_param(params, "workload_q"),
                    "stat": stat,
                    "rules": rules or None,
                    "view": view,
                    "allow_different_repeat": _parse_bool_param(
                        params, "allow_different_repeat", False
                    ),
                }

            def _handle_trend(self, params: Mapping[str, list[str]]) -> None:
                raw_groups = params.get("sessions") or params.get("session_ids") or []
                session_ids: list[str] = []
                for chunk in raw_groups:
                    for item in str(chunk).split(","):
                        cleaned = item.strip()
                        if cleaned:
                            session_ids.append(cleaned)
                if not session_ids:
                    raise JobValidationError(
                        "缺少必需的 sessions 参数（例如 sessions=sess_1,sess_2,sess_3）",
                        code="missing_field",
                        field="sessions",
                    )

                stat = (_first_param(params, "stat") or "p95").lower()
                if stat not in {"mean", "p50", "p95", "p99"}:
                    raise JobValidationError(
                        f"不支持的统计口径 {stat!r}，可选: p95, p50, p99, mean",
                        code="invalid_param",
                        field="stat",
                    )
                sort_by = (_first_param(params, "sort_by") or "input_order").lower()
                if sort_by not in {"input_order", "time"}:
                    raise JobValidationError(
                        f"不支持的 sort_by {sort_by!r}，可选: input_order, time",
                        code="invalid_param",
                        field="sort_by",
                    )
                compare_mode = (_first_param(params, "compare_mode") or "both").lower()
                if compare_mode not in {"fixed_baseline", "adjacent", "both"}:
                    raise JobValidationError(
                        f"不支持的 compare_mode {compare_mode!r}，可选: both, fixed_baseline, adjacent",
                        code="invalid_param",
                        field="compare_mode",
                    )

                job_map: dict[str, str] = {}
                for raw_jm in params.get("job_ids") or []:
                    for pair in str(raw_jm).split(","):
                        if ":" in pair:
                            k, v = pair.split(":", 1)
                            if k.strip() and v.strip():
                                job_map[k.strip()] = v.strip()

                rules: dict[str, float] = {}
                for rname in _COMPARE_RULE_PARAMS:
                    rval = _parse_float_param(params, rname)
                    if rval is not None:
                        if rval < 0:
                            raise JobValidationError(
                                f"阈值 {rname} 必须 >= 0",
                                code="invalid_param",
                                field=rname,
                            )
                        rules[rname] = rval

                required_rounds = _parse_int_param(
                    params, "required_rounds", default=None, min_value=1
                )
                gpu_price = _parse_float_param(params, "gpu_price_per_hour")
                if gpu_price is not None and gpu_price < 0:
                    raise JobValidationError(
                        "gpu_price_per_hour 必须 >= 0",
                        code="invalid_param",
                        field="gpu_price_per_hour",
                    )
                gpu_count_override = _parse_int_param(
                    params, "gpu_count_override", default=None, min_value=1
                )
                req_cases: list[str] = []
                for raw_c in params.get("require_case_id") or []:
                    for citem in str(raw_c).split(","):
                        if citem.strip():
                            req_cases.append(citem.strip())

                from ai_infra_bench.trend.aggregator import (
                    TrendError,
                    build_trend_report,
                    trend_versions_from_studio_sessions,
                )

                try:
                    entries = trend_versions_from_studio_sessions(
                        outer.store,
                        session_ids,
                        job_ids=job_map or None,
                        expected_rounds=required_rounds,
                    )
                    report = build_trend_report(
                        entries,
                        baseline=_first_param(params, "baseline"),
                        sort_by=sort_by,
                        compare_mode=compare_mode,
                        stat=stat,
                        rules=rules or None,
                        required_case_ids=req_cases or None,
                        gpu_price_per_hour=gpu_price,
                        currency=_first_param(params, "currency"),
                        gpu_count_override=gpu_count_override,
                        required_rounds=required_rounds,
                        allow_different_repeat=_parse_bool_param(
                            params, "allow_different_repeat", False
                        ),
                    )
                except TrendError as exc:
                    msg = str(exc)
                    if "not found" in msg.lower():
                        self._send_error_json(
                            404, msg, code="session_not_found", field="sessions"
                        )
                    else:
                        self._send_error_json(
                            400, msg, code="invalid_param", field="sessions"
                        )
                    return

                self._send_json(200, report)

            def _handle_compare_plot_metrics(
                self, params: Mapping[str, list[str]]
            ) -> None:
                from ai_infra_bench.monitor.compare_engine import (
                    build_sessions_plot_metrics_payload,
                )
                from ai_infra_bench.utils.draw import render_metric_tables_html

                raw_groups = params.get("sessions") or params.get("session_ids") or []
                session_ids: list[str] = []
                for chunk in raw_groups:
                    for item in str(chunk).split(","):
                        cleaned = item.strip()
                        if cleaned:
                            session_ids.append(cleaned)
                if not session_ids:
                    raise JobValidationError(
                        "缺少必需的 sessions 参数（例如 sessions=sess_a,sess_b）",
                        code="missing_field",
                        field="sessions",
                    )
                if len(session_ids) > 20:
                    raise JobValidationError(
                        "sessions 最多支持 20 个会话 ID",
                        code="invalid_param",
                        field="sessions",
                    )

                stat = (_first_param(params, "stat") or "p95").lower()
                stat_map = {"mean": "Mean", "p50": "P50", "p95": "P95", "p99": "P99"}
                if stat not in stat_map:
                    raise JobValidationError(
                        f"不支持的统计口径 {stat!r}，可选: p95, p50, p99, mean",
                        code="invalid_param",
                        field="stat",
                    )
                mapped_stat = stat_map[stat]

                theme_raw = (_first_param(params, "theme") or "").lower()
                theme = theme_raw if theme_raw in {"light", "dark"} else None
                embed = _parse_bool_param(params, "embed", False)
                download = _parse_bool_param(params, "download", False)
                frame_id = _first_param(params, "frame_id")

                session_details: list[dict[str, Any]] = []
                for sid in session_ids:
                    detail = outer.store.get_session_detail(sid)
                    if detail is None:
                        raise StoreNotFoundError(
                            f"会话不存在: {sid}",
                            code="session_not_found",
                            field="sessions",
                        )
                    session_details.append(detail)

                baseline_job_id = _first_param(params, "baseline_job_id")
                candidate_job_id = _first_param(params, "candidate_job_id")
                if baseline_job_id:
                    bjob = outer.store.get_job(baseline_job_id, include_logs=False)
                    if bjob is None:
                        raise StoreNotFoundError(
                            f"基线任务不存在: {baseline_job_id}",
                            code="job_not_found",
                            field="baseline_job_id",
                        )
                    if bjob["session_id"] != session_details[0]["session_id"]:
                        raise ValueError(
                            f"baseline_job_id {baseline_job_id!r} 不属于会话 {session_details[0]['session_id']!r}"
                        )
                if candidate_job_id:
                    cjob = outer.store.get_job(candidate_job_id, include_logs=False)
                    if cjob is None:
                        raise StoreNotFoundError(
                            f"候选任务不存在: {candidate_job_id}",
                            code="job_not_found",
                            field="candidate_job_id",
                        )
                    target_sess = session_details[1 if len(session_details) > 1 else 0]
                    if cjob["session_id"] != target_sess["session_id"]:
                        raise ValueError(
                            f"candidate_job_id {candidate_job_id!r} 不属于会话 {target_sess['session_id']!r}"
                        )

                records, default_baseline, title = build_sessions_plot_metrics_payload(
                    session_details,
                    baseline_job_id=baseline_job_id,
                    candidate_job_id=candidate_job_id,
                    baseline_session_id=_first_param(params, "baseline"),
                    workload_filter=_first_param(params, "workload"),
                    workload_q=_first_param(params, "workload_q"),
                )
                plotly_script_src = (
                    "/assets/plotly.min.js"
                    if (not download and _load_local_plotly_js() is not None)
                    else None
                )
                html_text = render_metric_tables_html(
                    records,
                    title=title,
                    default_baseline=default_baseline,
                    default_stat=mapped_stat,
                    embed=embed and not download,
                    frame_id=frame_id,
                    plotly_script_src=plotly_script_src,
                    default_theme=theme,
                )
                extra_headers = None
                if download:
                    slug = re.sub(
                        r"[^a-zA-Z0-9_.-]+", "-", "-vs-".join(session_ids[:3])
                    )[:80].strip("-")
                    fname = f"aib-plot-metrics-{slug or 'compare'}.html"
                    extra_headers = {
                        "Content-Disposition": f'attachment; filename="{fname}"'
                    }
                self._send_bytes(
                    200,
                    html_text.encode("utf-8"),
                    "text/html; charset=utf-8",
                    extra_headers=extra_headers,
                )

            # -------------------- GET --------------------
            def do_GET(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                route = parsed.path.rstrip("/") or "/"
                params = urllib.parse.parse_qs(parsed.query)

                try:
                    if route in {"/", "/studio"}:
                        self._send_bytes(
                            200, _load_studio_html(), "text/html; charset=utf-8"
                        )
                        return
                    if route == "/assets/plotly.min.js":
                        plotly_js = _load_local_plotly_js()
                        if plotly_js is None:
                            self._send_error_json(
                                404,
                                "local plotly.min.js not installed",
                                code="not_found",
                            )
                        else:
                            self.send_response(200)
                            self.send_header(
                                "Content-Type",
                                "application/javascript; charset=utf-8",
                            )
                            self.send_header("Cache-Control", "public, max-age=86400")
                            self.send_header("Content-Length", str(len(plotly_js)))
                            self.end_headers()
                            self.wfile.write(plotly_js)
                        return
                    if route == "/health":
                        self._send_json(200, {"status": "ok"})
                        return
                    if route == "/api/platform/info":
                        numpy_ok = importlib.util.find_spec("numpy") is not None
                        self._send_json(
                            200,
                            {
                                "status": "ok",
                                "version": __version__,
                                "api_version": API_VERSION,
                                "registry_port": outer.port,
                                "prometheus_port": outer.prometheus_port,
                                "grafana_port": outer.grafana_port,
                                "prometheus_enabled": outer.prometheus_port is not None,
                                "grafana_enabled": outer.grafana_port is not None,
                                "supported_job_types": list(SUPPORTED_JOB_TYPES),
                                "capabilities": {
                                    "compare_summary": True,
                                    "case_pagination": True,
                                    "idempotent_jobs": True,
                                    "yaml_suite": True,
                                    "offline_export": True,
                                    "eval_logits": True,
                                    "eval_hidden_states": numpy_ok,
                                    "badcase": True,
                                    "stress": True,
                                    "request_drilldown": True,
                                    "trend": True,
                                    "suite_ingest": True,
                                    "prometheus": outer.prometheus_port is not None,
                                    "grafana": outer.grafana_port is not None,
                                    "auth_enabled": bool(outer._auth_tokens),
                                    "auth_scopes": ["read", "execute", "admin"],
                                },
                                "auth_scope": outer._request_auth_scope(self.headers),
                            },
                        )
                        return

                    if not self._require_scope("read"):
                        return

                    if route == "/api/targets":
                        self._handle_list_targets(params)
                        return
                    if route == "/api/sd/prometheus":
                        self._send_json(
                            200, build_file_sd_targets(outer.registry.snapshot())
                        )
                        return
                    if match := _PUSHED_METRICS_ROUTE.fullmatch(route):
                        target_id = urllib.parse.unquote(match.group(1))
                        metrics_text = outer.registry.get_pushed_metrics(target_id)
                        if metrics_text is None:
                            self._send_text(
                                404,
                                "target expired or not found\n",
                                content_type="text/plain; charset=utf-8",
                            )
                        else:
                            self._send_text(200, metrics_text)
                        return
                    if route == "/api/monitor/live":
                        self._handle_monitor_live(params)
                        return
                    if route == "/api/monitor/timeseries":
                        self._handle_monitor_timeseries(params)
                        return
                    if route == "/api/sessions":
                        limit = _parse_int_param(
                            params, "limit", default=200, min_value=1, max_value=500
                        )
                        assert limit is not None
                        view = (_first_param(params, "view") or "full").lower()
                        if view not in {"full", "summary"}:
                            raise JobValidationError(
                                f"无效的 view 参数 {view!r}",
                                code="invalid_param",
                                field="view",
                            )
                        archived_filter = (
                            _first_param(params, "archived") or "active"
                        ).lower()
                        if archived_filter not in {"active", "archived", "all"}:
                            raise JobValidationError(
                                f"无效的 archived 参数 {archived_filter!r}，可选: active, archived, all",
                                code="invalid_param",
                                field="archived",
                            )
                        page = outer.store.list_sessions_page(
                            status=_first_param(params, "status"),
                            archived=archived_filter,
                            model=_first_param(params, "model"),
                            revision=_first_param(params, "revision"),
                            cluster=_first_param(params, "cluster"),
                            q=_first_param(params, "q"),
                            since=_parse_float_param(params, "since"),
                            until=_parse_float_param(params, "until"),
                            limit=limit,
                            cursor=_first_param(params, "cursor"),
                            view=view,
                        )
                        self._send_json(200, page)
                        return
                    if match := _SESSION_DETAIL_ROUTE.fullmatch(route):
                        sid = urllib.parse.unquote(match.group(1))
                        view = (_first_param(params, "view") or "full").lower()
                        detail = outer.store.get_session_detail(sid, view=view)
                        if detail is None:
                            self._send_error_json(
                                404,
                                f"会话不存在: {sid}",
                                code="session_not_found",
                                field="session_id",
                            )
                        else:
                            self._send_json(200, detail)
                        return
                    if route == "/api/jobs":
                        limit = _parse_int_param(
                            params, "limit", default=50, min_value=1, max_value=500
                        )
                        assert limit is not None
                        archived_filter = (
                            _first_param(params, "archived") or "active"
                        ).lower()
                        if archived_filter not in {"active", "archived", "all"}:
                            raise JobValidationError(
                                f"无效的 archived 参数 {archived_filter!r}，可选: active, archived, all",
                                code="invalid_param",
                                field="archived",
                            )
                        page = outer.store.list_jobs_page(
                            session_id=_first_param(params, "session_id"),
                            status=_first_param(params, "status"),
                            archived=archived_filter,
                            job_type=_first_param(params, "job_type"),
                            model=_first_param(params, "model"),
                            revision=_first_param(params, "revision"),
                            q=_first_param(params, "q"),
                            since=_parse_float_param(params, "since"),
                            until=_parse_float_param(params, "until"),
                            limit=limit,
                            cursor=_first_param(params, "cursor"),
                            include_logs=_parse_bool_param(
                                params, "include_logs", False
                            ),
                            include_params=_parse_bool_param(
                                params, "include_params", False
                            ),
                        )
                        self._send_json(200, page)
                        return
                    if match := _JOB_DETAIL_ROUTE.fullmatch(route):
                        jid = urllib.parse.unquote(match.group(1))
                        include_logs = _parse_bool_param(params, "include_logs", True)
                        job = outer.store.get_job(jid, include_logs=include_logs)
                        if job is None:
                            self._send_error_json(
                                404,
                                f"任务不存在: {jid}",
                                code="job_not_found",
                                field="job_id",
                            )
                        else:
                            self._send_json(200, job)
                        return
                    if match := _RUN_DETAIL_ROUTE.fullmatch(route):
                        rid = urllib.parse.unquote(match.group(1))
                        run = outer.store.get_bench_run(rid)
                        if run is None:
                            self._send_error_json(
                                404,
                                f"性能记录不存在: {rid}",
                                code="run_not_found",
                                field="run_id",
                            )
                        else:
                            self._send_json(200, run)
                        return
                    if match := _RUN_REQUESTS_ROUTE.fullmatch(route):
                        rid = urllib.parse.unquote(match.group(1))
                        sort_by = _first_param(params, "sort_by") or "e2e_ms"
                        order = _first_param(params, "order") or "desc"
                        offset = (
                            _parse_int_param(params, "offset", default=0, min_value=0)
                            or 0
                        )
                        limit = (
                            _parse_int_param(
                                params, "limit", default=50, min_value=1, max_value=500
                            )
                            or 50
                        )
                        min_in = _parse_int_param(
                            params, "min_input_tokens", default=None, min_value=0
                        )
                        max_in = _parse_int_param(
                            params, "max_input_tokens", default=None, min_value=0
                        )
                        cache_st = _first_param(params, "cache_status")
                        raw_succ = _first_param(params, "success")
                        succ_val: bool | None = (
                            True
                            if raw_succ == "true"
                            else (False if raw_succ == "false" else None)
                        )
                        role_val = _first_param(params, "role")
                        lp_val = _first_param(params, "load_point")
                        res = outer.store.query_bench_run_requests(
                            rid,
                            sort_by=sort_by,
                            order=order,
                            offset=offset,
                            limit=limit,
                            min_input_tokens=min_in,
                            max_input_tokens=max_in,
                            cache_status=cache_st,
                            success=succ_val,
                            role=role_val,
                            load_point=lp_val,
                        )
                        if res is None:
                            self._send_error_json(
                                404,
                                f"性能记录不存在: {rid}",
                                code="run_not_found",
                                field="run_id",
                            )
                        else:
                            self._send_json(200, res)
                        return
                    if match := _RUN_REQUEST_DETAIL_ROUTE.fullmatch(route):
                        rid = urllib.parse.unquote(match.group(1))
                        req_id = urllib.parse.unquote(match.group(2))
                        detail = outer.store.get_bench_run_request_detail(rid, req_id)
                        if detail is None:
                            self._send_error_json(
                                404,
                                f"未找到请求明细: {rid}/{req_id}",
                                code="request_not_found",
                                field="request_id",
                            )
                        else:
                            self._send_json(200, detail)
                        return
                    if match := _EVAL_DETAIL_ROUTE.fullmatch(route):
                        eid = urllib.parse.unquote(match.group(1))
                        ev = outer.store.get_correctness_run(eid)
                        if ev is None:
                            self._send_error_json(
                                404,
                                f"正确性评测记录不存在: {eid}",
                                code="eval_not_found",
                                field="eval_id",
                            )
                        else:
                            self._send_json(200, ev)
                        return
                    if route == "/api/compare":
                        cmp_args = self._parse_compare_args(params)
                        self._send_json(200, outer.store.compare_sessions(**cmp_args))
                        return
                    if route == "/api/compare/export":
                        cmp_args = self._parse_compare_args(params)
                        cmp_args["view"] = "summary"
                        summary = outer.store.compare_sessions(**cmp_args)
                        fmt = (_first_param(params, "format") or "html").lower()
                        if fmt == "json":
                            safe_doc = sanitize_export_payload(summary)
                            body = (
                                json.dumps(safe_doc, ensure_ascii=False, indent=2)
                                + "\n"
                            ).encode("utf-8")
                            fname = f"aib-compare-{summary['baseline_session_id']}-vs-{summary['candidate_session_id']}.json"
                            self._send_bytes(
                                200,
                                body,
                                "application/json; charset=utf-8",
                                extra_headers={
                                    "Content-Disposition": f'attachment; filename="{fname}"'
                                },
                            )
                            return
                        if fmt == "html":
                            html_text = render_offline_compare_html(summary)
                            fname = f"aib-compare-{summary['baseline_session_id']}-vs-{summary['candidate_session_id']}.html"
                            self._send_bytes(
                                200,
                                html_text.encode("utf-8"),
                                "text/html; charset=utf-8",
                                extra_headers={
                                    "Content-Disposition": f'attachment; filename="{fname}"'
                                },
                            )
                            return
                        raise JobValidationError(
                            f"不支持的导出格式 {fmt!r}，可选: html, json",
                            code="invalid_param",
                            field="format",
                        )
                    if route == "/api/compare/plot-metrics":
                        self._handle_compare_plot_metrics(params)
                        return
                    if route == "/api/trend":
                        self._handle_trend(params)
                        return
                    if match := _EVAL_CASES_ROUTE.fullmatch(route):
                        eid = urllib.parse.unquote(match.group(1))
                        limit = _parse_int_param(
                            params, "limit", default=500, min_value=1, max_value=2000
                        )
                        assert limit is not None
                        round_filter = _parse_int_param(
                            params, "round", default=None, min_value=1
                        )
                        raw_eval_ids = _first_param(params, "eval_ids") or ""
                        eval_ids_list = [
                            s.strip() for s in raw_eval_ids.split(",") if s.strip()
                        ] or None
                        raw_base_eval_ids = (
                            _first_param(params, "baseline_eval_ids") or ""
                        )
                        base_eval_ids_list = [
                            s.strip() for s in raw_base_eval_ids.split(",") if s.strip()
                        ] or None
                        cases_doc = outer.store.get_eval_cases(
                            eid,
                            eval_ids=eval_ids_list,
                            baseline_eval_id=_first_param(params, "baseline_eval_id"),
                            baseline_eval_ids=base_eval_ids_list,
                            change=_first_param(params, "change") or "all",
                            round_filter=round_filter,
                            case_name=_first_param(params, "case_name"),
                            limit=limit,
                            cursor=_first_param(params, "cursor"),
                        )
                        if cases_doc is None:
                            self._send_error_json(
                                404,
                                f"评测记录不存在: {eid}",
                                code="eval_not_found",
                                field="eval_id",
                            )
                        else:
                            self._send_json(200, cases_doc)
                        return
                    if route == "/api/badcases":
                        if not self._require_scope("read"):
                            return
                        self._send_json(
                            200, {"suites": outer.store.list_badcase_suites()}
                        )
                        return
                    if match := _BADCASE_SUITE_DETAIL_ROUTE.fullmatch(route):
                        if not self._require_scope("read"):
                            return
                        sid = urllib.parse.unquote(match.group(1))
                        fmt = (_first_param(params, "format") or "json").lower()
                        if fmt == "yaml":
                            yaml_text = outer.store.export_badcase_suite_yaml(sid)
                            if yaml_text is None:
                                self._send_error_json(
                                    404,
                                    f"回归集不存在: {sid}",
                                    code="badcase_suite_not_found",
                                    field="suite_id",
                                )
                                return
                            self._send_bytes(
                                200,
                                yaml_text.encode("utf-8"),
                                "application/x-yaml; charset=utf-8",
                                extra_headers={
                                    "Content-Disposition": f'attachment; filename="{sid}.yaml"'
                                },
                            )
                            return
                        suite = outer.store.get_badcase_suite(sid)
                        if suite is None:
                            self._send_error_json(
                                404,
                                f"回归集不存在: {sid}",
                                code="badcase_suite_not_found",
                                field="suite_id",
                            )
                            return
                        self._send_json(200, suite)
                        return
                    if route == "/api/events":
                        self._handle_sse()
                        return

                    self._send_error_json(
                        404, f"unknown endpoint: {route}", code="not_found"
                    )
                except StoreNotFoundError as error:
                    self._send_error_json(
                        404, str(error), code=error.code, field=error.field
                    )
                except JobValidationError as error:
                    self._send_error_json(
                        400, str(error), code=error.code, field=error.field
                    )
                except ValueError as error:
                    err_str = str(error)
                    code = (
                        "invalid_cursor"
                        if "cursor" in err_str.lower()
                        else "invalid_param"
                    )
                    self._send_error_json(400, err_str, code=code)
                except Exception as error:
                    logger.exception("GET %s failed", route)
                    self._send_error_json(500, str(error), code="internal_error")

            # -------------------- POST --------------------
            def do_POST(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                route = parsed.path.rstrip("/") or "/"
                try:
                    if route == "/api/auth/session":
                        body = self._read_json_object()
                        raw_tok = str(body.get("token") or "").strip()
                        if not outer._auth_tokens:
                            self._send_json(
                                200,
                                {
                                    "status": "ok",
                                    "auth_enabled": False,
                                    "auth_scope": "admin",
                                },
                            )
                            return
                        if "\r" in raw_tok or "\n" in raw_tok or ";" in raw_tok:
                            self._send_error_json(
                                400,
                                "Token 包含非法字符",
                                code="invalid_param",
                                field="token",
                            )
                            return
                        granted = _resolve_token_scope(outer._auth_tokens, raw_tok)
                        if not granted:
                            self._send_error_json(
                                401,
                                "Token 无效或权限不匹配",
                                code="unauthorized",
                                field="token",
                            )
                            return
                        self._send_json(
                            200,
                            {
                                "status": "ok",
                                "auth_enabled": True,
                                "auth_scope": granted,
                            },
                            extra_headers={
                                "Set-Cookie": f"{_AUTH_COOKIE_NAME}={raw_tok}; HttpOnly; SameSite=Strict; Path=/"
                            },
                        )
                        return
                    if route == "/api/probe":
                        if not self._require_scope("read"):
                            return
                        self._handle_probe()
                    elif route == "/api/jobs/validate":
                        if not self._require_scope("read"):
                            return
                        self._handle_validate_job()
                    elif route == "/api/badcases":
                        if not self._require_scope("execute"):
                            return
                        body = self._read_json_object()
                        created = outer.store.create_badcase_suite(
                            name=str(body.get("name") or ""),
                            description=str(body.get("description") or ""),
                            cases=body.get("cases"),
                            badcase_yaml=body.get("badcase_yaml"),
                            required_priorities=body.get("required_priorities"),
                            required_case_ids=body.get("required_case_ids"),
                            suite_id=body.get("suite_id"),
                        )
                        self._send_json(201, created)
                    elif route == "/api/badcases/draft-from-case":
                        if not self._require_scope("read"):
                            return
                        body = self._read_json_object()
                        draft = outer.store.build_badcase_draft_from_case(
                            eval_id=body.get("eval_id"),
                            case_id=body.get("case_id"),
                            raw_case=body.get("raw_case"),
                        )
                        self._send_json(200, draft)
                    elif match := _BADCASE_SUITE_CASES_ROUTE.fullmatch(route):
                        if not self._require_scope("execute"):
                            return
                        sid = urllib.parse.unquote(match.group(1))
                        body = self._read_json_object()
                        raw_cases = body.get("cases")
                        if raw_cases is None and isinstance(body.get("case"), Mapping):
                            raw_cases = [body["case"]]
                        if not isinstance(raw_cases, list) or not raw_cases:
                            raise JobValidationError(
                                "需要非空 cases 数组或 case 对象",
                                code="missing_field",
                                field="cases",
                            )
                        updated, added_ids, updated_ids = (
                            outer.store.add_cases_to_badcase_suite(sid, raw_cases)
                        )
                        self._send_json(
                            200,
                            {
                                "suite": updated,
                                "added_case_ids": added_ids,
                                "updated_case_ids": updated_ids,
                            },
                        )
                    elif match := _BADCASE_SUITE_DETAIL_ROUTE.fullmatch(route):
                        if not self._require_scope("execute"):
                            return
                        sid = urllib.parse.unquote(match.group(1))
                        body = self._read_json_object()
                        updated = outer.store.update_badcase_suite(
                            sid,
                            name=body.get("name"),
                            description=body.get("description"),
                            cases=body.get("cases"),
                            badcase_yaml=body.get("badcase_yaml"),
                            required_priorities=body.get("required_priorities"),
                            required_case_ids=body.get("required_case_ids"),
                        )
                        if updated is None:
                            self._send_error_json(
                                404,
                                f"回归集不存在: {sid}",
                                code="badcase_suite_not_found",
                                field="suite_id",
                            )
                        else:
                            self._send_json(200, updated)
                    elif route == "/api/jobs":
                        self._handle_create_job()
                    elif match := _JOB_CANCEL_ROUTE.fullmatch(route):
                        if not self._require_scope("execute"):
                            return
                        jid = urllib.parse.unquote(match.group(1))
                        job = outer.runner.cancel_job(jid)
                        if job is None:
                            self._send_error_json(
                                404,
                                f"任务不存在: {jid}",
                                code="job_not_found",
                                field="job_id",
                            )
                        else:
                            self._send_json(200, job)
                    elif route == "/api/ingest":
                        if not self._require_scope("execute"):
                            return
                        self._handle_ingest()
                    elif route == "/api/register":
                        if not self._require_scope("admin"):
                            return
                        self._handle_register()
                    elif route == "/api/deregister":
                        if not self._require_scope("admin"):
                            return
                        self._handle_deregister(parsed.query)
                    elif route == "/api/push":
                        if not self._require_scope("admin"):
                            return
                        self._handle_push(parsed.query)
                    elif route == "/api/sessions":
                        if not self._require_scope("admin"):
                            return
                        self._handle_create_session()
                    elif match := _SESSION_DETAIL_ROUTE.fullmatch(route):
                        if not self._require_scope("admin"):
                            return
                        self._handle_update_session(
                            urllib.parse.unquote(match.group(1))
                        )
                    else:
                        self._send_error_json(
                            404, f"unknown endpoint: {route}", code="not_found"
                        )
                except StoreNotFoundError as error:
                    self._send_error_json(
                        404, str(error), code=error.code, field=error.field
                    )
                except StoreConflictError as error:
                    self._send_error_json(
                        409,
                        str(error),
                        code=error.code,
                        field=error.field,
                        extra=error.extra,
                    )
                except JobValidationError as error:
                    self._send_error_json(
                        400, str(error), code=error.code, field=error.field
                    )
                except (ConfigurationError, ValueError, json.JSONDecodeError) as error:
                    self._send_error_json(400, str(error), code="invalid_param")
                except ReloadError as error:
                    self._send_error_json(500, str(error), code="reload_failed")

            def do_PUT(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                route = parsed.path.rstrip("/") or "/"
                try:
                    if match := _BADCASE_SUITE_DETAIL_ROUTE.fullmatch(route):
                        if not self._require_scope("execute"):
                            return
                        sid = urllib.parse.unquote(match.group(1))
                        body = self._read_json_object()
                        updated = outer.store.update_badcase_suite(
                            sid,
                            name=body.get("name"),
                            description=body.get("description"),
                            cases=body.get("cases"),
                            badcase_yaml=body.get("badcase_yaml"),
                            required_priorities=body.get("required_priorities"),
                            required_case_ids=body.get("required_case_ids"),
                        )
                        if updated is None:
                            self._send_error_json(
                                404,
                                f"回归集不存在: {sid}",
                                code="badcase_suite_not_found",
                                field="suite_id",
                            )
                        else:
                            self._send_json(200, updated)
                    else:
                        self._send_error_json(
                            404, f"unknown endpoint: {route}", code="not_found"
                        )
                except StoreNotFoundError as error:
                    self._send_error_json(
                        404, str(error), code=error.code, field=error.field
                    )
                except JobValidationError as error:
                    self._send_error_json(
                        400, str(error), code=error.code, field=error.field
                    )
                except (ConfigurationError, ValueError, json.JSONDecodeError) as error:
                    self._send_error_json(400, str(error), code="invalid_param")

            # -------------------- PATCH --------------------
            def do_PATCH(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                route = parsed.path.rstrip("/") or "/"
                try:
                    if match := _SESSION_DETAIL_ROUTE.fullmatch(route):
                        if not self._require_scope("admin"):
                            return
                        self._handle_update_session(
                            urllib.parse.unquote(match.group(1))
                        )
                    elif match := _JOB_DETAIL_ROUTE.fullmatch(route):
                        if not self._require_scope("execute"):
                            return
                        self._handle_update_job(urllib.parse.unquote(match.group(1)))
                    else:
                        self._send_error_json(
                            404, f"unknown endpoint: {route}", code="not_found"
                        )
                except StoreConflictError as error:
                    self._send_error_json(
                        409,
                        str(error),
                        code=error.code,
                        field=error.field,
                        extra=error.extra,
                    )
                except JobValidationError as error:
                    self._send_error_json(
                        400, str(error), code=error.code, field=error.field
                    )
                except (ConfigurationError, ValueError, json.JSONDecodeError) as error:
                    self._send_error_json(400, str(error), code="invalid_param")

            # -------------------- DELETE --------------------
            def do_DELETE(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                route = parsed.path.rstrip("/") or "/"
                try:
                    if route == "/api/auth/session":
                        self._send_json(
                            200,
                            {
                                "status": "ok",
                                "auth_enabled": bool(outer._auth_tokens),
                                "auth_scope": (
                                    "admin" if not outer._auth_tokens else None
                                ),
                            },
                            extra_headers={
                                "Set-Cookie": f"{_AUTH_COOKIE_NAME}=; Max-Age=0; HttpOnly; SameSite=Strict; Path=/"
                            },
                        )
                        return
                    if match := _BADCASE_SUITE_DETAIL_ROUTE.fullmatch(route):
                        if not self._require_scope("execute"):
                            return
                        sid = urllib.parse.unquote(match.group(1))
                        deleted = outer.store.delete_badcase_suite(sid)
                        if not deleted:
                            self._send_error_json(
                                404,
                                f"回归集不存在: {sid}",
                                code="badcase_suite_not_found",
                                field="suite_id",
                            )
                        else:
                            self._send_json(200, {"status": "ok", "deleted": sid})
                        return
                    if match := _JOB_DETAIL_ROUTE.fullmatch(route):
                        if not self._require_scope("execute"):
                            return
                        self._handle_delete_job(urllib.parse.unquote(match.group(1)))
                        return
                    if not self._require_scope("admin"):
                        return
                    if route in {"/api/register", "/api/targets"}:
                        self._handle_deregister(parsed.query)
                    elif route.startswith("/api/targets/"):
                        ident = urllib.parse.unquote(
                            route.removeprefix("/api/targets/")
                        )
                        result = outer.registry.delete([ident])
                        removed_labels = [t.label for t in result.removed]
                        outer.store.mark_targets_offline(removed_labels)
                        outer.runner.events.publish(
                            "target_changed", {"removed": removed_labels}
                        )
                        self._send_json(
                            200,
                            {
                                "status": "ok",
                                "removed": removed_labels,
                                "missing": list(result.missing),
                            },
                        )
                    elif match := _SESSION_DETAIL_ROUTE.fullmatch(route):
                        sid = urllib.parse.unquote(match.group(1))
                        deleted = outer.store.delete_session(sid)
                        if not deleted:
                            self._send_error_json(
                                404,
                                f"会话不存在: {sid}",
                                code="session_not_found",
                                field="session_id",
                            )
                        else:
                            outer.runner.events.publish(
                                "session_updated", {"session_id": sid, "deleted": True}
                            )
                            self._send_json(200, {"status": "ok", "deleted": sid})
                    else:
                        self._send_error_json(
                            404, f"unknown endpoint: {route}", code="not_found"
                        )
                except StoreConflictError as error:
                    self._send_error_json(
                        409,
                        str(error),
                        code=error.code,
                        field=error.field,
                        extra=error.extra,
                    )
                except JobValidationError as error:
                    self._send_error_json(
                        400, str(error), code=error.code, field=error.field
                    )
                except (ConfigurationError, ValueError, json.JSONDecodeError) as error:
                    self._send_error_json(400, str(error), code="invalid_param")
                except ReloadError as error:
                    self._send_error_json(500, str(error), code="reload_failed")

            # -------------------- Handlers --------------------
            def _handle_sse(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                sub = outer.runner.events.subscribe()
                try:
                    self.wfile.write(b": connected\n\n")
                    self.wfile.flush()
                    while True:
                        try:
                            msg = sub.get(timeout=15.0)
                        except queue.Empty:
                            self.wfile.write(b": ping\n\n")
                            self.wfile.flush()
                            continue
                        if msg is None:
                            break
                        encoded = json.dumps(
                            sanitize_json_value(redact_secrets(msg)),
                            ensure_ascii=False,
                        )
                        frame = f"event: {msg['event']}\ndata: {encoded}\n\n".encode(
                            "utf-8"
                        )
                        self.wfile.write(frame)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    outer.runner.events.unsubscribe(sub)

            def _matches_target_filters(
                self,
                *,
                label: str,
                base_url: str,
                labels: Mapping[str, Any],
                model: str | None,
                revision: str | None,
                params: Mapping[str, list[str]],
            ) -> bool:
                f_model = _first_param(params, "model")
                f_rev = _first_param(params, "revision")
                f_cluster = _first_param(params, "cluster")
                f_q = _first_param(params, "q")

                if f_model and (model or "").lower() != f_model.lower():
                    return False
                if f_rev and (revision or "") != f_rev:
                    return False
                if f_cluster:
                    t_cluster = labels.get("cluster") or labels.get("env") or ""
                    if str(t_cluster) != f_cluster:
                        return False
                if f_q:
                    ql = f_q.lower()
                    hay = " ".join(
                        str(x)
                        for x in (
                            label,
                            base_url,
                            model or "",
                            revision or "",
                            labels.get("cluster") or "",
                        )
                    ).lower()
                    if ql not in hay:
                        return False
                return True

            def _handle_list_targets(self, params: Mapping[str, list[str]]) -> None:
                targets = outer.registry.snapshot()
                outer._sync_expired_push_sessions(targets)
                sessions_by_label = outer.store.get_online_sessions_by_target_labels(
                    [t.label for t in targets]
                )
                now = time.time()
                out = []
                for t in targets:
                    session = sessions_by_label.get(t.label)
                    model = (session or {}).get("model") or t.label_dict.get("model")
                    revision = (session or {}).get("revision") or t.label_dict.get(
                        "revision"
                    )
                    if not self._matches_target_filters(
                        label=t.label,
                        base_url=t.base_url,
                        labels=t.label_dict,
                        model=model,
                        revision=revision,
                        params=params,
                    ):
                        continue
                    latest = outer.store.get_latest_point(t.label)
                    last_ts = latest.get("ts") if latest else None
                    age_s = (
                        round(max(0.0, now - float(last_ts)), 2)
                        if isinstance(last_ts, (int, float))
                        else None
                    )
                    out.append(
                        {
                            **_serialize_target(t),
                            "session_id": (session or {}).get("session_id"),
                            "model": model,
                            "revision": revision,
                            "last_sample_at": last_ts,
                            "telemetry_age_s": age_s,
                        }
                    )
                self._send_json(200, {"targets": out})

            def _handle_monitor_live(self, params: Mapping[str, list[str]]) -> None:
                targets = outer.registry.snapshot()
                outer._sync_expired_push_sessions(targets)
                sessions_by_label = outer.store.get_online_sessions_by_target_labels(
                    [t.label for t in targets]
                )
                now = time.time()
                items = []
                for t in targets:
                    session = sessions_by_label.get(t.label)
                    if session is None:
                        session = outer.store.upsert_online_session(
                            base_url=t.base_url,
                            target_label=t.label,
                            metrics_url=t.metrics_url,
                            mode=t.mode,
                            labels=t.label_dict,
                        )
                    model = session.get("model") or t.label_dict.get("model")
                    revision = session.get("revision") or t.label_dict.get("revision")
                    if not self._matches_target_filters(
                        label=t.label,
                        base_url=t.base_url,
                        labels=session.get("labels") or t.label_dict,
                        model=model,
                        revision=revision,
                        params=params,
                    ):
                        continue

                    latest = outer.store.get_latest_point(t.label)
                    if latest is None and t.mode == "pull":
                        scraped = scrape_metrics_point(t.metrics_url, timeout=1.2)
                        if scraped is not None:
                            latest = outer.store.record_live_point(t.label, scraped)
                    series = outer.store.get_live_series(t.label, limit=40)
                    last_ts = latest.get("ts") if latest else None
                    age_s = (
                        round(max(0.0, now - float(last_ts)), 2)
                        if isinstance(last_ts, (int, float))
                        else None
                    )
                    if age_s is None:
                        freshness = "none"
                    elif age_s > TELEMETRY_STALE_SECONDS:
                        freshness = "stale"
                    else:
                        freshness = "fresh"

                    srv_info = session.get("server_info") or {}
                    if str(t.base_url).startswith("push://"):
                        inf_reach: Any = "missing_url"
                    elif "reachable" in srv_info:
                        inf_reach = bool(srv_info["reachable"])
                    else:
                        inf_reach = "unknown"

                    items.append(
                        {
                            **_serialize_target(t),
                            "session_id": session["session_id"],
                            "session_name": session["name"],
                            "model": model,
                            "revision": revision,
                            "server_info": srv_info,
                            "hardware_info": session["hardware_info"],
                            "latest": latest or {},
                            "series": series,
                            "last_sample_at": last_ts,
                            "telemetry_age_s": age_s,
                            "telemetry_freshness": freshness,
                            "inference_reachable": inf_reach,
                        }
                    )
                self._send_json(200, {"targets": items, "server_time": round(now, 3)})

            def _handle_monitor_timeseries(
                self, params: Mapping[str, list[str]]
            ) -> None:
                target_lbl = _first_param(params, "target") or ""
                minutes = _parse_int_param(
                    params, "minutes", default=15, min_value=1, max_value=180
                )
                assert minutes is not None
                if not target_lbl:
                    raise JobValidationError(
                        "missing 'target' query param",
                        code="missing_field",
                        field="target",
                    )
                series = outer.store.get_live_series(target_lbl, limit=90)
                if not series and outer.prometheus_port is not None:
                    end_ts = time.time()
                    start_ts = end_ts - minutes * 60
                    prom_url = outer.registry.prometheus_url
                    kv_pts = query_prometheus_range(
                        prom_url,
                        f'sglang:token_usage{{aib_target="{target_lbl}"}} * 100 '
                        f'or vllm:gpu_cache_usage_perc{{aib_target="{target_lbl}"}} * 100',
                        start_ts,
                        end_ts,
                        step_s=max(5.0, minutes * 60 / 90.0),
                    )
                    tps_pts = query_prometheus_range(
                        prom_url,
                        f'sglang:gen_throughput{{aib_target="{target_lbl}"}}',
                        start_ts,
                        end_ts,
                        step_s=max(5.0, minutes * 60 / 90.0),
                    )
                    tps_map = {round(ts, 1): val for ts, val in tps_pts}
                    series = [
                        {
                            "ts": ts,
                            "kv_cache_pct": round(val, 2),
                            "gen_throughput_tps": tps_map.get(round(ts, 1)),
                        }
                        for ts, val in kv_pts
                    ]

                ts_vals = [
                    float(p["ts"])
                    for p in series
                    if isinstance(p.get("ts"), (int, float))
                ]
                self._send_json(
                    200,
                    {
                        "target": target_lbl,
                        "series": series,
                        "sample_count": len(series),
                        "window_start_ts": min(ts_vals) if ts_vals else None,
                        "window_end_ts": max(ts_vals) if ts_vals else None,
                        "last_sample_at": max(ts_vals) if ts_vals else None,
                    },
                )

            def _handle_register(self) -> None:
                body = self._read_json_object()
                urls: list[str] = []
                for single_key in ("url", "base_url"):
                    if val := body.get(single_key):
                        if not isinstance(val, str):
                            raise ValueError(f"{single_key!r} must be a string")
                        urls.append(val)
                for list_key in ("urls", "base_urls"):
                    if vals := body.get(list_key):
                        if not isinstance(vals, list) or not all(
                            isinstance(x, str) for x in vals
                        ):
                            raise ValueError(f"{list_key!r} must be a list of strings")
                        urls.extend(vals)
                if not urls:
                    raise JobValidationError(
                        "missing 'url' or 'urls' in registration payload",
                        code="missing_field",
                        field="url",
                    )

                raw_labels = body.get("labels")
                if raw_labels is not None and not isinstance(
                    raw_labels, (Mapping, list)
                ):
                    raise ValueError("'labels' must be an object or KEY=VALUE list")
                metrics_path = body.get("metrics_path")
                if metrics_path is not None and not isinstance(metrics_path, str):
                    raise ValueError("'metrics_path' must be a string")
                target_id = body.get("target")
                if target_id is not None and not isinstance(target_id, str):
                    raise ValueError("'target' must be a string")
                verify_pull = bool(body.get("verify_pull", False))
                force_new_session = bool(body.get("force_new_session", False))
                model = (
                    body.get("model") if isinstance(body.get("model"), str) else None
                )
                revision = (
                    body.get("revision")
                    if isinstance(body.get("revision"), str)
                    else None
                )
                srv_info = (
                    body.get("server_info")
                    if isinstance(body.get("server_info"), Mapping)
                    else None
                )
                hw_info = (
                    body.get("hardware_info")
                    if isinstance(body.get("hardware_info"), Mapping)
                    else None
                )
                raw_api_key = body.get("api_key")
                if raw_api_key is not None and not isinstance(raw_api_key, str):
                    raise JobValidationError(
                        "'api_key' must be a string",
                        code="invalid_param",
                        field="api_key",
                    )
                probe_api_key = (
                    raw_api_key.strip()
                    if isinstance(raw_api_key, str) and raw_api_key.strip()
                    else None
                )
                probe_headers = validate_headers_opt(body.get("headers"), "headers")

                if verify_pull:
                    from ai_infra_bench.monitor.config import parse_targets

                    candidates = parse_targets(
                        urls, metrics_path or outer.registry.metrics_path
                    )
                    if not all(
                        _can_pull_metrics(c.metrics_url, timeout=2.0)
                        for c in candidates
                    ):
                        self._send_json(
                            200,
                            {
                                "status": "ok",
                                "mode": "push_required",
                                "added": [],
                                "existing": [],
                            },
                        )
                        return

                result = outer.registry.add(
                    urls,
                    labels=raw_labels,
                    metrics_path=metrics_path,
                    target_id=target_id,
                )
                created_sessions = []
                for item in (*result.added, *result.existing):
                    sess = outer.store.upsert_online_session(
                        base_url=item.base_url,
                        target_label=item.label,
                        metrics_url=item.metrics_url,
                        mode="pull",
                        labels=item.label_dict,
                        server_info=srv_info,
                        hardware_info=hw_info,
                        model=model,
                        revision=revision,
                        force_new=force_new_session,
                    )
                    created_sessions.append(sess)
                    if not srv_info:
                        outer._probe_and_enrich_async(
                            sess["session_id"],
                            item.base_url,
                            api_key=probe_api_key,
                            headers=probe_headers,
                        )

                outer.runner.events.publish(
                    "target_changed",
                    {"added": [t.label for t in result.added]},
                )
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "mode": "pull",
                        "added": [_serialize_target(t) for t in result.added],
                        "existing": [_serialize_target(t) for t in result.existing],
                        "sessions": created_sessions,
                    },
                )

            def _handle_deregister(self, query: str) -> None:
                params = urllib.parse.parse_qs(query)
                identifiers: list[str] = []
                for key in ("target", "url"):
                    identifiers.extend(params.get(key, []))

                if self.headers.get("Content-Length") not in (None, "0"):
                    body = self._read_json_object()
                    for single_key in ("target", "url", "base_url"):
                        if val := body.get(single_key):
                            if not isinstance(val, str):
                                raise ValueError(f"{single_key!r} must be a string")
                            identifiers.append(val)
                    for list_key in ("targets", "urls"):
                        if vals := body.get(list_key):
                            if not isinstance(vals, list) or not all(
                                isinstance(x, str) for x in vals
                            ):
                                raise ValueError(
                                    f"{list_key!r} must be a list of strings"
                                )
                            identifiers.extend(vals)

                if not identifiers:
                    raise JobValidationError(
                        "missing 'target' or 'url' to deregister",
                        code="missing_field",
                        field="target",
                    )

                result = outer.registry.delete(identifiers)
                removed_labels = [t.label for t in result.removed]
                outer.store.mark_targets_offline(removed_labels)
                outer.runner.events.publish(
                    "target_changed", {"removed": removed_labels}
                )
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "removed": removed_labels,
                        "missing": list(result.missing),
                    },
                )

            def _handle_push(self, query: str) -> None:
                content_type = (self.headers.get("Content-Type") or "").lower()
                params = urllib.parse.parse_qs(query)
                srv_info = None
                hw_info = None
                model = None
                revision = None

                if "application/json" in content_type:
                    body = self._read_json_object()
                    target_id = (
                        body.get("target") or (params.get("target") or [None])[0]
                    )
                    metrics_text = body.get("metrics")
                    base_url = body.get("base_url")
                    raw_labels = body.get("labels")
                    model = (
                        body.get("model")
                        if isinstance(body.get("model"), str)
                        else None
                    )
                    revision = (
                        body.get("revision")
                        if isinstance(body.get("revision"), str)
                        else None
                    )
                    srv_info = (
                        body.get("server_info")
                        if isinstance(body.get("server_info"), Mapping)
                        else None
                    )
                    hw_info = (
                        body.get("hardware_info")
                        if isinstance(body.get("hardware_info"), Mapping)
                        else None
                    )
                    if not isinstance(target_id, str) or not target_id.strip():
                        raise JobValidationError(
                            "'target' is required when pushing metrics",
                            code="missing_field",
                            field="target",
                        )
                    if not isinstance(metrics_text, str):
                        raise JobValidationError(
                            "'metrics' string is required",
                            code="missing_field",
                            field="metrics",
                        )
                    if base_url is not None and not isinstance(base_url, str):
                        raise ValueError("'base_url' must be a string")
                    if raw_labels is not None and not isinstance(
                        raw_labels, (Mapping, list)
                    ):
                        raise ValueError("'labels' must be an object or KEY=VALUE list")
                    labels = parse_labels(raw_labels)
                else:
                    target_id = (params.get("target") or [None])[0]
                    if not target_id:
                        raise JobValidationError(
                            "missing '?target=<id>' query parameter for raw metrics push",
                            code="missing_field",
                            field="target",
                        )
                    base_url = (params.get("base_url") or [None])[0]
                    query_labels = {
                        k: vals[-1]
                        for k, vals in params.items()
                        if k not in {"target", "base_url"} and vals
                    }
                    labels = parse_labels(query_labels)
                    metrics_text = self._read_body().decode("utf-8")

                target = outer.registry.upsert_pushed(
                    target_id,
                    outer.relay_address,
                    metrics_text,
                    labels=labels,
                    base_url=base_url,
                )
                parsed_pt = parse_prometheus_text(metrics_text)
                enriched = outer.store.record_live_point(target.label, parsed_pt)
                outer.store.upsert_online_session(
                    base_url=target.base_url,
                    target_label=target.label,
                    metrics_url=target.metrics_url,
                    mode="push",
                    labels=target.label_dict,
                    server_info=srv_info,
                    hardware_info=hw_info,
                    model=model,
                    revision=revision,
                )
                outer.runner.events.publish(
                    "monitor_tick", {"target": target.label, "point": enriched}
                )
                self._send_json(
                    200,
                    {"status": "ok", "target": _serialize_target(target)},
                )

            def _handle_probe(self) -> None:
                body = self._read_json_object()
                raw_url = body.get("base_url") or body.get("url")
                if not isinstance(raw_url, str) or not raw_url.strip():
                    raise JobValidationError(
                        "'base_url' is required",
                        code="missing_field",
                        field="base_url",
                    )
                raw_api_key = body.get("api_key")
                if raw_api_key is not None and not isinstance(raw_api_key, str):
                    raise JobValidationError(
                        "'api_key' must be a string",
                        code="invalid_param",
                        field="api_key",
                    )
                api_key = (
                    raw_api_key.strip()
                    if isinstance(raw_api_key, str) and raw_api_key.strip()
                    else None
                )
                headers = validate_headers_opt(body.get("headers"), "headers")
                info = probe_service_info(raw_url, api_key=api_key, headers=headers)
                metrics_pt = scrape_metrics_point(
                    f"{sanitize_url(raw_url)}/metrics",
                    timeout=1.5,
                    api_key=api_key,
                    headers=headers,
                )
                self._send_json(
                    200,
                    {
                        "server_info": info,
                        "metrics_available": metrics_pt is not None,
                        "latest_metrics": metrics_pt,
                    },
                )

            def _handle_create_session(self) -> None:
                body = self._read_json_object()
                raw_url = body.get("base_url") or body.get("url")
                if not isinstance(raw_url, str) or not raw_url.strip():
                    raise JobValidationError(
                        "'base_url' is required",
                        code="missing_field",
                        field="base_url",
                    )
                name = body.get("name")
                force_new = bool(body.get("force_new", False))
                labels = (
                    parse_labels(body.get("labels"))
                    if body.get("labels") is not None
                    else ()
                )
                model = (
                    body.get("model") if isinstance(body.get("model"), str) else None
                )
                revision = (
                    body.get("revision")
                    if isinstance(body.get("revision"), str)
                    else None
                )
                info = probe_service_info(raw_url, timeout=2.0)
                sess = outer.store.upsert_online_session(
                    base_url=raw_url,
                    target_label=body.get("target_label"),
                    mode="external",
                    labels=dict(labels),
                    server_info=info if info.get("reachable") else {},
                    name=str(name).strip() if name else None,
                    model=model,
                    revision=revision,
                    force_new=force_new,
                )
                outer.runner.events.publish("session_updated", sess)
                self._send_json(200, sess)

            def _handle_update_session(self, session_id: str) -> None:
                body = self._read_json_object()
                kwargs: dict[str, Any] = {
                    "name": body.get("name"),
                    "notes": body.get("notes"),
                    "labels": body.get("labels"),
                    "is_baseline": body.get("is_baseline"),
                }
                if "model" in body:
                    raw_model = body.get("model")
                    if raw_model is not None and not isinstance(raw_model, str):
                        raise JobValidationError(
                            "'model' 必须是字符串或 null",
                            code="invalid_param",
                            field="model",
                        )
                    kwargs["model"] = raw_model
                if "revision" in body:
                    raw_rev = body.get("revision")
                    if raw_rev is not None and not isinstance(raw_rev, str):
                        raise JobValidationError(
                            "'revision' 必须是字符串或 null",
                            code="invalid_param",
                            field="revision",
                        )
                    kwargs["revision"] = raw_rev
                if "archived" in body:
                    raw_arch = body.get("archived")
                    if not isinstance(raw_arch, bool):
                        raise JobValidationError(
                            "'archived' 必须是布尔值",
                            code="invalid_param",
                            field="archived",
                        )
                    kwargs["archived"] = raw_arch
                updated = outer.store.update_session(session_id, **kwargs)
                if updated is None:
                    self._send_error_json(
                        404,
                        f"会话不存在: {session_id}",
                        code="session_not_found",
                        field="session_id",
                    )
                else:
                    outer.runner.events.publish("session_updated", updated)
                    self._send_json(200, updated)

            def _handle_update_job(self, job_id: str) -> None:
                body = self._read_json_object()
                raw_name = body.get("name")
                raw_notes = body.get("notes")
                raw_archived = body.get("archived")
                if (
                    "name" in body
                    and raw_name is not None
                    and not isinstance(raw_name, str)
                ):
                    raise JobValidationError(
                        "'name' 必须是字符串",
                        code="invalid_param",
                        field="name",
                    )
                if (
                    "notes" in body
                    and raw_notes is not None
                    and not isinstance(raw_notes, str)
                ):
                    raise JobValidationError(
                        "'notes' 必须是字符串",
                        code="invalid_param",
                        field="notes",
                    )
                if "archived" in body and not isinstance(raw_archived, bool):
                    raise JobValidationError(
                        "'archived' 必须是布尔值",
                        code="invalid_param",
                        field="archived",
                    )
                sess_patch: dict[str, Any] = {}
                if "model" in body:
                    raw_model = body.get("model")
                    if raw_model is not None and not isinstance(raw_model, str):
                        raise JobValidationError(
                            "'model' 必须是字符串或 null",
                            code="invalid_param",
                            field="model",
                        )
                    sess_patch["model"] = raw_model
                if "revision" in body:
                    raw_rev = body.get("revision")
                    if raw_rev is not None and not isinstance(raw_rev, str):
                        raise JobValidationError(
                            "'revision' 必须是字符串或 null",
                            code="invalid_param",
                            field="revision",
                        )
                    sess_patch["revision"] = raw_rev

                updated = outer.store.update_job_meta(
                    job_id,
                    name=raw_name if "name" in body else None,
                    notes=raw_notes if "notes" in body else None,
                    archived=raw_archived if "archived" in body else None,
                )
                if updated is None:
                    self._send_error_json(
                        404,
                        f"任务不存在: {job_id}",
                        code="job_not_found",
                        field="job_id",
                    )
                    return

                if sess_patch:
                    sess_updated = outer.store.update_session(
                        updated["session_id"], **sess_patch
                    )
                    if sess_updated is not None:
                        outer.runner.events.publish("session_updated", sess_updated)
                    refreshed = outer.store.get_job(job_id)
                    if refreshed is not None:
                        updated = refreshed

                outer.runner.events.publish("job_updated", _job_sse_snapshot(updated))
                self._send_json(200, updated)

            def _handle_delete_job(self, job_id: str) -> None:
                res = outer.store.delete_job(job_id)
                if res is None:
                    self._send_error_json(
                        404,
                        f"任务不存在: {job_id}",
                        code="job_not_found",
                        field="job_id",
                    )
                    return
                outer.runner.cleanup_deleted_job(job_id)
                outer.runner.events.publish(
                    "job_deleted",
                    {"job_id": job_id, "session_id": res["session_id"]},
                )
                sess_summary = outer.store.get_session_detail(
                    res["session_id"], view="summary"
                )
                if sess_summary is not None:
                    outer.runner.events.publish("session_updated", sess_summary)
                self._send_json(
                    200,
                    {
                        "status": "deleted",
                        "deleted": job_id,
                        "session_id": res["session_id"],
                        "deleted_bench_runs": res["deleted_bench_runs"],
                        "deleted_eval_runs": res["deleted_eval_runs"],
                    },
                )

            def _handle_validate_job(self) -> None:
                body = self._read_json_object()
                job_type = body.get("job_type")
                if not isinstance(job_type, str) or not job_type:
                    raise JobValidationError(
                        "'job_type' is required",
                        code="missing_field",
                        field="job_type",
                    )
                params = body.get("params") or {}
                norm_type, norm_params = validate_and_normalize_job(job_type, params)
                safe_params = redact_secrets(norm_params)
                self._send_json(
                    200,
                    {
                        "valid": True,
                        "job_type": norm_type,
                        "effective_params": safe_params,
                        "preview": build_job_preview(norm_type, safe_params),
                    },
                )

            def _handle_create_job(self) -> None:
                body = self._read_json_object()
                validate_only = bool(body.get("validate_only", False))
                if validate_only:
                    if not self._require_scope("read"):
                        return
                else:
                    if not self._require_scope("execute"):
                        return

                job_type = body.get("job_type")
                if not isinstance(job_type, str) or not job_type:
                    raise JobValidationError(
                        "'job_type' is required",
                        code="missing_field",
                        field="job_type",
                    )
                params = body.get("params") or {}
                if not isinstance(params, Mapping):
                    raise JobValidationError(
                        "'params' must be a JSON object",
                        code="invalid_param",
                        field="params",
                    )

                # Validate ALL job parameters before touching any session or queue!
                norm_type, norm_params = validate_and_normalize_job(job_type, params)
                safe_params = redact_secrets(norm_params)

                if validate_only:
                    self._send_json(
                        200,
                        {
                            "valid": True,
                            "job_type": norm_type,
                            "effective_params": safe_params,
                            "preview": build_job_preview(norm_type, safe_params),
                        },
                    )
                    return

                job_name_raw = body.get("name")
                if job_name_raw is not None and not isinstance(job_name_raw, str):
                    raise JobValidationError(
                        "'name' 必须是字符串",
                        code="invalid_param",
                        field="name",
                    )
                job_notes_raw = body.get("notes")
                if job_notes_raw is not None and not isinstance(job_notes_raw, str):
                    raise JobValidationError(
                        "'notes' 必须是字符串",
                        code="invalid_param",
                        field="notes",
                    )
                session_id = body.get("session_id")
                target_label = body.get("target") or body.get("target_label")
                raw_url = body.get("base_url")
                session_name = body.get("session_name")
                force_new_session = bool(body.get("force_new_session", False))
                revision = (
                    str(body["revision"]).strip()
                    if isinstance(body.get("revision"), str)
                    and body["revision"].strip()
                    else None
                )
                model = (
                    str(body["model"]).strip()
                    if isinstance(body.get("model"), str) and body["model"].strip()
                    else (
                        str(safe_params["model"]).strip()
                        if isinstance(safe_params.get("model"), str)
                        and safe_params["model"].strip()
                        else None
                    )
                )
                extra_labels = (
                    dict(parse_labels(body.get("labels")))
                    if body.get("labels") is not None
                    else {}
                )

                # Check idempotency BEFORE creating any new session!
                idem_key = str(self.headers.get("Idempotency-Key") or "").strip() or (
                    str(body["idempotency_key"]).strip()
                    if isinstance(body.get("idempotency_key"), str)
                    and body["idempotency_key"].strip()
                    else None
                )
                req_fingerprint: str | None = None
                if idem_key:
                    session_ref = {
                        "session_id": session_id,
                        "target": target_label,
                        "base_url": (
                            sanitize_url(raw_url)
                            if isinstance(raw_url, str) and raw_url.strip()
                            else None
                        ),
                        "revision": revision,
                        "model": model,
                        "session_name": session_name,
                        "force_new_session": force_new_session,
                    }
                    req_fingerprint = compute_request_fingerprint(
                        session_ref=session_ref,
                        job_type=norm_type,
                        safe_params=safe_params,
                    )
                    replayed = outer.store.lookup_idempotency(idem_key, req_fingerprint)
                    if replayed is not None:
                        self._send_json(200, {**replayed, "idempotent_replay": True})
                        return

                if session_id:
                    existing_sess = outer.store.get_session(str(session_id))
                    if existing_sess is None:
                        raise StoreNotFoundError(
                            f"会话不存在: {session_id}",
                            code="session_not_found",
                            field="session_id",
                        )
                    if (
                        revision
                        and existing_sess.get("revision")
                        and existing_sess["revision"] != revision
                    ):
                        # Different revision on explicitly passed session -> create new session cleanly!
                        created = outer.store.upsert_online_session(
                            base_url=raw_url or existing_sess["base_url"],
                            target_label=existing_sess.get("target_label"),
                            metrics_url=existing_sess.get("metrics_url"),
                            mode=existing_sess.get("mode", "external"),
                            labels={
                                **(existing_sess.get("labels") or {}),
                                **extra_labels,
                            },
                            name=session_name,
                            model=model or existing_sess.get("model"),
                            revision=revision,
                            force_new=True,
                        )
                        session_id = created["session_id"]
                else:
                    if target_label:
                        tgt = next(
                            (
                                t
                                for t in outer.registry.snapshot()
                                if t.label == target_label
                            ),
                            None,
                        )
                        if tgt is None and not raw_url:
                            raise StoreNotFoundError(
                                f"未找到监控目标 {target_label!r}；请先注册或传入 base_url",
                                code="target_not_found",
                                field="target",
                            )
                        effective_url = (
                            raw_url.strip()
                            if isinstance(raw_url, str) and raw_url.strip()
                            else (tgt.base_url if tgt else "")
                        )
                        if effective_url.startswith("push://"):
                            raise JobValidationError(
                                f"目标 {target_label!r} 仅支持 Push 遥测且缺少推理 HTTP 地址，请补充 base_url",
                                code="missing_inference_url",
                                field="base_url",
                            )
                        merged_lbls = {
                            **(tgt.label_dict if tgt else {}),
                            **extra_labels,
                        }
                        created = outer.store.upsert_online_session(
                            base_url=effective_url,
                            target_label=tgt.label if tgt else str(target_label),
                            metrics_url=tgt.metrics_url if tgt else None,
                            mode=tgt.mode if tgt else "pull",
                            labels=merged_lbls,
                            name=session_name,
                            model=model,
                            revision=revision,
                            force_new=force_new_session,
                        )
                        session_id = created["session_id"]
                    elif isinstance(raw_url, str) and raw_url.strip():
                        info = probe_service_info(
                            raw_url,
                            api_key=norm_params.get("api_key"),
                            timeout=2.0,
                            headers=norm_params.get("headers"),
                        )
                        created = outer.store.upsert_online_session(
                            base_url=raw_url,
                            mode="external",
                            labels=extra_labels,
                            server_info=info if info.get("reachable") else {},
                            name=session_name,
                            model=model,
                            revision=revision,
                            force_new=force_new_session,
                        )
                        session_id = created["session_id"]
                    else:
                        raise JobValidationError(
                            "必须提供 session_id、target 或 base_url 之一",
                            code="missing_field",
                            field="base_url",
                        )

                if session_name and not force_new_session:
                    outer.store.update_session(str(session_id), name=str(session_name))

                job, was_replayed = outer.runner.submit_job_ex(
                    str(session_id),
                    norm_type,
                    norm_params,
                    name=(
                        job_name_raw.strip() if isinstance(job_name_raw, str) else None
                    ),
                    notes=job_notes_raw if isinstance(job_notes_raw, str) else None,
                    idempotency_key=idem_key,
                    request_fingerprint=req_fingerprint,
                )
                resp_payload = (
                    {**job, "idempotent_replay": True} if was_replayed else job
                )
                self._send_json(200, resp_payload)

            def _handle_ingest(self) -> None:
                body = self._read_json_object()
                kind = str(body.get("kind") or "")
                raw_url = str(body.get("base_url") or "")
                explicit_sid = body.get("session_id")
                revision = (
                    str(body["revision"]).strip()
                    if isinstance(body.get("revision"), str)
                    and body["revision"].strip()
                    else None
                )
                model = (
                    str(body["model"]).strip()
                    if isinstance(body.get("model"), str) and body["model"].strip()
                    else None
                )
                session_name = (
                    str(body["session_name"]).strip()
                    if isinstance(body.get("session_name"), str)
                    and body["session_name"].strip()
                    else None
                )
                force_new = bool(body.get("force_new_session", False))
                extra_labels = (
                    dict(parse_labels(body.get("labels")))
                    if body.get("labels") is not None
                    else {}
                )
                if model:
                    extra_labels.setdefault("model", model)
                if revision:
                    extra_labels["revision"] = revision

                suite_bench_items: list[Any] = []
                suite_corr_items: list[Any] = []
                inferred_srv_info: dict[str, Any] | None = None
                inferred_hw_info: dict[str, Any] | None = None
                if kind == "suite":
                    from ai_infra_bench.monitor.ingest import (
                        convert_schema_v1_records_to_ingest_items,
                    )

                    suite_bench_items = list(body.get("bench_runs") or [])
                    suite_corr_items = list(body.get("correctness_runs") or [])
                    raw_records = body.get("records")
                    if isinstance(raw_records, list) and raw_records:
                        converted = convert_schema_v1_records_to_ingest_items(
                            raw_records
                        )
                        suite_bench_items.extend(converted["bench_runs"])
                        suite_corr_items.extend(converted["correctness_runs"])
                        if converted.get("server_info"):
                            inferred_srv_info = converted["server_info"]
                        if converted.get("hardware_info"):
                            inferred_hw_info = converted["hardware_info"]
                        if not model and converted.get("model"):
                            model = converted["model"]
                            extra_labels.setdefault("model", model)
                        if not revision and converted.get("revision"):
                            revision = converted["revision"]
                            extra_labels["revision"] = revision
                        if not session_name and converted.get("label"):
                            session_name = converted["label"]

                    if not suite_bench_items and not suite_corr_items:
                        raise JobValidationError(
                            "suite 上报至少需要 1 条 bench_runs、correctness_runs 或 schema v1 records",
                            code="missing_field",
                            field="records",
                        )

                    if not explicit_sid and not raw_url:
                        raw_url = f"offline://{session_name or revision or model or 'import'}"

                if explicit_sid:
                    sess = outer.store.get_session(str(explicit_sid))
                    if sess is None:
                        raise StoreNotFoundError(
                            f"指定归属会话不存在: {explicit_sid}",
                            code="session_not_found",
                            field="session_id",
                        )
                    sid = sess["session_id"]
                else:
                    if not raw_url:
                        raise JobValidationError(
                            "'base_url' 或 'session_id' 在上报数据中为必填项",
                            code="missing_field",
                            field="base_url",
                        )
                    provided_srv_info = (
                        dict(body["server_info"])
                        if isinstance(body.get("server_info"), Mapping)
                        else inferred_srv_info
                    )
                    provided_hw_info = (
                        dict(body["hardware_info"])
                        if isinstance(body.get("hardware_info"), Mapping)
                        else inferred_hw_info
                    )
                    info = None
                    if provided_srv_info:
                        info = provided_srv_info
                    elif not raw_url.startswith(("offline://", "push://")):
                        probed = probe_service_info(raw_url, timeout=1.5)
                        if probed.get("reachable"):
                            info = probed
                    sess = outer.store.upsert_online_session(
                        base_url=raw_url,
                        labels=extra_labels or None,
                        server_info=info,
                        hardware_info=provided_hw_info,
                        name=session_name,
                        model=model,
                        revision=revision,
                        force_new=force_new,
                        mode=(
                            "offline"
                            if raw_url.startswith("offline://")
                            else "pull"
                        ),
                    )
                    sid = sess["session_id"]

                if kind == "suite":
                    bench_items = suite_bench_items
                    corr_items = suite_corr_items

                    job_name = (
                        str(body.get("job_name") or "").strip()
                        or session_name
                        or f"CLI Import ({revision or model or sid})"
                    )
                    job_notes = str(body.get("notes") or "").strip()
                    step_types: list[str] = []
                    if bench_items:
                        step_types.append("bench")
                    for ci in corr_items:
                        et = str((ci or {}).get("eval_type") or "dataset")
                        mapped = (
                            f"eval_{et}"
                            if et in {"dataset", "logits", "hidden_states"}
                            else et
                        )
                        if mapped not in step_types:
                            step_types.append(mapped)

                    created_job = outer.store.create_job(
                        sid,
                        "suite",
                        {
                            "source": "ingest",
                            "steps": [{"type": st, "params": {}} for st in step_types],
                            "model": model,
                            "revision": revision,
                        },
                        name=job_name,
                        notes=job_notes,
                    )
                    jid = created_job["job_id"]

                    saved_runs: list[dict[str, Any]] = []
                    saved_evals: list[dict[str, Any]] = []
                    statuses: list[str] = []
                    passed_flags: list[bool] = []

                    for b_item in bench_items:
                        if not isinstance(b_item, Mapping):
                            continue
                        rec = dict(b_item.get("record") or {})
                        cfg_snap = dict(
                            b_item.get("config_snapshot")
                            or rec.get("workload_config")
                            or {}
                        )
                        if model and "model" not in cfg_snap:
                            cfg_snap["model"] = model
                        if revision and "revision" not in cfg_snap:
                            cfg_snap["revision"] = revision
                        saved_b = outer.store.add_bench_run(
                            session_id=sid,
                            job_id=jid,
                            subcommand=str(b_item.get("subcommand") or "bench"),
                            workload=str(b_item.get("workload") or ""),
                            yaml_record=rec,
                            config_snapshot=cfg_snap,
                            status=b_item.get("status"),
                            incomplete_reason=b_item.get("incomplete_reason"),
                            round_num=int(b_item.get("round") or 1),
                            t_start=b_item.get("t_start"),
                            t_end=b_item.get("t_end"),
                        )
                        saved_runs.append(saved_b)
                        statuses.append(str(saved_b.get("status") or "ok"))
                        outer.runner.events.publish("bench_run_added", saved_b)

                    for c_item in corr_items:
                        if not isinstance(c_item, Mapping):
                            continue
                        raw_p = c_item.get("passed")
                        p_val = None if raw_p is None else bool(raw_p)
                        saved_e = outer.store.add_correctness_run(
                            session_id=sid,
                            job_id=jid,
                            eval_type=str(c_item.get("eval_type") or "dataset"),
                            suite_name=str(c_item.get("suite_name") or "dataset"),
                            status=str(c_item.get("status") or "ok"),
                            passed=p_val,
                            incomplete_reason=c_item.get("incomplete_reason"),
                            round_num=int(c_item.get("round") or 1),
                            dataset_version=c_item.get("dataset_version"),
                            config_snapshot=c_item.get("config_snapshot") or {},
                            correct_rate=c_item.get("correct_rate"),
                            wrong_rate=c_item.get("wrong_rate"),
                            failed_rate=c_item.get("failed_rate"),
                            truncated_rate=c_item.get("truncated_rate"),
                            ref_base_url=c_item.get("ref_base_url"),
                            summary=c_item.get("summary") or {},
                            cases=c_item.get("cases"),
                            t_start=c_item.get("t_start"),
                            t_end=c_item.get("t_end"),
                        )
                        saved_evals.append(saved_e)
                        statuses.append(str(saved_e.get("status") or "ok"))
                        if isinstance(p_val, bool):
                            passed_flags.append(p_val)
                        outer.runner.events.publish("correctness_run_added", saved_e)

                    agg_result_status = (
                        "error"
                        if any(st == "error" for st in statuses)
                        else (
                            "partial"
                            if any(st == "partial" for st in statuses)
                            else "ok"
                        )
                    )
                    agg_passed = (
                        (all(passed_flags) and agg_result_status == "ok")
                        if passed_flags
                        else None
                    )
                    final_job = outer.store.update_job(
                        jid,
                        status="succeeded" if agg_result_status != "error" else "failed",
                        result_status=agg_result_status,
                        result_passed=agg_passed,
                        progress={
                            "pct": 100,
                            "stage": f"Imported {len(saved_runs)} bench / {len(saved_evals)} eval",
                            "total_steps": len(step_types),
                            "completed_steps": len(step_types),
                        },
                        append_log=(
                            f"Ingested CLI suite: {len(saved_runs)} bench run(s), "
                            f"{len(saved_evals)} correctness eval(s)."
                        ),
                    )
                    if final_job:
                        outer.runner.events.publish(
                            "job_updated", _job_sse_snapshot(final_job)
                        )
                    updated_sess = outer.store.get_session(sid)
                    if updated_sess:
                        outer.runner.events.publish("session_updated", updated_sess)
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "session_id": sid,
                            "job_id": jid,
                            "job": final_job,
                            "runs": saved_runs,
                            "evals": saved_evals,
                        },
                    )
                    return

                if kind == "badcase":
                    raw_passed = body.get("passed")
                    saved = outer.store.add_correctness_run(
                        session_id=sid,
                        eval_type="badcase",
                        suite_name=str(body.get("suite_name") or "badcases"),
                        status=str(body.get("status") or "ok"),
                        passed=None if raw_passed is None else bool(raw_passed),
                        incomplete_reason=body.get("incomplete_reason"),
                        round_num=int(body.get("round") or 1),
                        config_snapshot=body.get("config_snapshot") or {},
                        correct_rate=body.get("correct_rate"),
                        wrong_rate=body.get("wrong_rate"),
                        failed_rate=body.get("failed_rate"),
                        summary=body.get("summary") or {},
                        cases=body.get("cases"),
                        t_start=body.get("t_start"),
                        t_end=body.get("t_end"),
                    )
                    outer.runner.events.publish("correctness_run_added", saved)
                    self._send_json(
                        200, {"status": "ok", "session_id": sid, "eval": saved}
                    )
                    return

                if kind == "bench":
                    record = dict(body.get("record") or {})
                    config_snap = (
                        body.get("config_snapshot")
                        or record.get("workload_config")
                        or {}
                    )
                    if model and "model" not in config_snap:
                        config_snap = {**config_snap, "model": model}
                    if revision and "revision" not in config_snap:
                        config_snap = {**config_snap, "revision": revision}
                    saved = outer.store.add_bench_run(
                        session_id=sid,
                        subcommand=str(body.get("subcommand") or "bench"),
                        workload=str(body.get("workload") or ""),
                        yaml_record=record,
                        config_snapshot=config_snap,
                        status=body.get("status"),
                        incomplete_reason=body.get("incomplete_reason"),
                        round_num=int(body.get("round") or 1),
                        t_start=body.get("t_start"),
                        t_end=body.get("t_end"),
                    )
                    outer.runner.events.publish("bench_run_added", saved)
                    self._send_json(
                        200, {"status": "ok", "session_id": sid, "run": saved}
                    )
                    return

                if kind == "correctness":
                    saved_list = []
                    for rec in body.get("runs") or []:
                        raw_passed = rec.get("passed")
                        passed_val = None if raw_passed is None else bool(raw_passed)
                        saved = outer.store.add_correctness_run(
                            session_id=sid,
                            eval_type=str(rec.get("eval_type") or "dataset"),
                            suite_name=str(rec.get("suite_name") or "dataset"),
                            status=str(rec.get("status") or "ok"),
                            passed=passed_val,
                            incomplete_reason=rec.get("incomplete_reason"),
                            round_num=int(rec.get("round") or 1),
                            dataset_version=rec.get("dataset_version")
                            or body.get("dataset_version"),
                            config_snapshot=rec.get("config_snapshot")
                            or body.get("config_snapshot")
                            or {},
                            correct_rate=rec.get("correct_rate"),
                            wrong_rate=rec.get("wrong_rate"),
                            failed_rate=rec.get("failed_rate"),
                            truncated_rate=rec.get("truncated_rate"),
                            summary=rec.get("summary") or {},
                            cases=rec.get("cases"),
                            t_start=rec.get("t_start"),
                            t_end=rec.get("t_end"),
                        )
                        saved_list.append(saved)
                        outer.runner.events.publish("correctness_run_added", saved)
                    self._send_json(
                        200, {"status": "ok", "session_id": sid, "evals": saved_list}
                    )
                    return

                if kind == "logits":
                    res = dict(body.get("result") or {})
                    # Support both single-case (positions) and multi-case suite (cases)
                    positions = res.pop("positions", None)
                    suite_cases = res.get("cases")
                    if positions is not None:
                        cases_to_store = positions
                    elif isinstance(suite_cases, list):
                        cases_to_store = suite_cases
                        # Keep compact case metadata in summary without huge positions arrays
                        res["cases"] = [
                            {k: v for k, v in c.items() if k != "positions"}
                            for c in suite_cases
                            if isinstance(c, Mapping)
                        ]
                    else:
                        cases_to_store = []

                    raw_passed = res.get("passed")
                    saved = outer.store.add_correctness_run(
                        session_id=sid,
                        eval_type="logits",
                        suite_name=str(body.get("suite_name") or "eval-logits"),
                        status=str(body.get("status") or "ok"),
                        passed=None if raw_passed is None else bool(raw_passed),
                        incomplete_reason=body.get("incomplete_reason"),
                        config_snapshot=body.get("config_snapshot") or {},
                        correct_rate=res.get("token_match_rate"),
                        ref_base_url=body.get("ref_base_url")
                        or res.get("reference_url"),
                        summary=res,
                        cases=cases_to_store,
                    )
                    outer.runner.events.publish("correctness_run_added", saved)
                    self._send_json(
                        200, {"status": "ok", "session_id": sid, "eval": saved}
                    )
                    return

                if kind == "hidden_states":
                    res = dict(body.get("result") or {})
                    raw_passed = res.get("passed")
                    saved = outer.store.add_correctness_run(
                        session_id=sid,
                        eval_type="hidden_states",
                        suite_name=str(body.get("suite_name") or "eval-hidden-states"),
                        status=str(body.get("status") or "ok"),
                        passed=None if raw_passed is None else bool(raw_passed),
                        incomplete_reason=body.get("incomplete_reason"),
                        config_snapshot=body.get("config_snapshot") or {},
                        correct_rate=res.get("close_ratio"),
                        ref_base_url=body.get("ref_base_url")
                        or res.get("reference_url"),
                        summary=res,
                    )
                    outer.runner.events.publish("correctness_run_added", saved)
                    self._send_json(
                        200, {"status": "ok", "session_id": sid, "eval": saved}
                    )
                    return

                raise JobValidationError(
                    f"unsupported ingest kind: {kind!r}",
                    code="invalid_param",
                    field="kind",
                )

            def log_message(self, *_args: Any) -> None:
                return None

        return Handler


def _post_json(
    url: str,
    payload: Mapping[str, Any],
    timeout: float,
    *,
    token: str | None = None,
) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req_headers: dict[str, str] = {
        "Content-Type": "application/json",
        "User-Agent": "ai-infra-bench-monitoring",
    }
    if resolved_token := resolve_studio_auth_token(token):
        req_headers["Authorization"] = f"Bearer {resolved_token}"
    request = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers=req_headers,
    )
    try:
        with _opener_for_url(url).open(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read(4096).decode("utf-8", errors="replace").strip()
        raise ReloadError(
            f"registry request to {url} failed (HTTP {error.code}): {detail}"
        ) from error
    except (OSError, ValueError, urllib.error.URLError) as error:
        raise ReloadError(f"registry request to {url} failed: {error}") from error


def register_remote_targets(
    registry_url: str,
    base_urls: Sequence[str],
    *,
    metrics_path: str = DEFAULT_METRICS_PATH,
    labels: tuple[tuple[str, str], ...] = (),
    timeout: float = 5.0,
) -> dict[str, Any]:
    endpoint = f"{sanitize_url(registry_url)}/api/register"
    payload: dict[str, Any] = {
        "urls": list(base_urls),
        "metrics_path": metrics_path,
    }
    if labels:
        payload["labels"] = dict(labels)
    return _post_json(endpoint, payload, timeout)


def deregister_remote_targets(
    registry_url: str,
    identifiers: Sequence[str],
    *,
    timeout: float = 5.0,
) -> dict[str, Any]:
    endpoint = f"{sanitize_url(registry_url)}/api/deregister"
    return _post_json(endpoint, {"targets": list(identifiers)}, timeout)


def push_metrics_once(
    registry_url: str,
    target: ScrapeTarget,
    *,
    target_id: str | None = None,
    timeout: float = 5.0,
    base_url_override: str | None = None,
    server_info: Mapping[str, Any] | None = None,
    hardware_info: Mapping[str, Any] | None = None,
) -> str:
    assigned_id = target_id or _default_push_target_id(target)
    scrape_req = urllib.request.Request(
        target.metrics_url,
        headers={"User-Agent": "ai-infra-bench-monitoring"},
    )
    with _opener_for_url(target.metrics_url).open(scrape_req, timeout=timeout) as resp:
        metrics_text = resp.read(MAX_PUSH_BODY_BYTES).decode("utf-8", errors="replace")

    endpoint = f"{sanitize_url(registry_url)}/api/push"
    body: dict[str, Any] = {
        "target": assigned_id,
        "base_url": base_url_override or target.base_url,
        "labels": target.label_dict,
        "metrics": metrics_text,
    }
    if server_info is not None:
        body["server_info"] = dict(server_info)
    if hardware_info is not None:
        body["hardware_info"] = dict(hardware_info)
    _post_json(endpoint, body, timeout)
    return assigned_id


def run_push_agent(
    registry_url: str,
    targets: Sequence[ScrapeTarget],
    interval_s: float,
    *,
    target_timeout: float = 5.0,
    stop_event: threading.Event | None = None,
) -> int:
    stopper = stop_event or threading.Event()
    target_ids = [
        (
            f"{_default_push_target_id(t)}-{idx}"
            if len(targets) > 1
            else _default_push_target_id(t)
        )
        for idx, t in enumerate(targets)
    ]
    normalized_registry = sanitize_url(registry_url)
    print(f"Push registry: {normalized_registry}")
    for tid, target in zip(target_ids, targets):
        print(f"  {tid}: {target.metrics_url} -> {normalized_registry}/api/push")

    registered_ids: set[str] = set()
    try:
        while not stopper.is_set():
            for tid, target in zip(target_ids, targets):
                try:
                    push_metrics_once(
                        registry_url,
                        target,
                        target_id=tid,
                        timeout=target_timeout,
                    )
                    registered_ids.add(tid)
                except Exception as error:
                    logger.warning(
                        "Failed to push metrics for %s (%s): %s",
                        tid,
                        target.metrics_url,
                        error,
                    )
            stopper.wait(interval_s)
    except KeyboardInterrupt:
        print("\nStopping metrics push agent...")
    finally:
        if registered_ids:
            try:
                deregister_remote_targets(
                    registry_url, sorted(registered_ids), timeout=target_timeout
                )
            except Exception as error:
                logger.debug("Best-effort deregister on shutdown failed: %s", error)
    return 0
