import argparse
import concurrent.futures
import ipaddress
import logging
import os
import signal
import sys
import threading
import urllib.error
import urllib.request
import webbrowser
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, List, Optional, Sequence

from ai_infra_bench.monitor.binaries import BinaryError, resolve_binary
from ai_infra_bench.monitor.config import (
    DEFAULT_METRICS_PATH,
    ConfigurationError,
    ScrapeTarget,
    create_runtime_layout,
    default_cache_dir,
    parse_duration_seconds,
    parse_labels,
    parse_targets,
    validate_duration,
    write_runtime_config,
)
from ai_infra_bench.monitor.process import (
    MonitoringStack,
    ProcessError,
    ensure_port_available,
    grafana_command,
    prometheus_command,
)
from ai_infra_bench.monitor.registry_server import (
    RegistryServer,
    _opener_for_url,
    register_remote_targets,
    run_push_agent,
)
from ai_infra_bench.monitor.shell import MonitorShell, ReloadError, TargetRegistry

logger = logging.getLogger(__name__)


def _port(value: str) -> int:
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("must be between 1 and 65535")
    return port


def _positive_float(value: str) -> float:
    number = float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def _duration(value: str) -> str:
    try:
        return validate_duration(value)
    except ConfigurationError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def _display_host(listen_address: str) -> str:
    host = listen_address.strip("[]")
    if host == "0.0.0.0":
        return "127.0.0.1"
    if host == "::":
        return "[::1]"
    return f"[{host}]" if ":" in host else host


@contextmanager
def _sigterm_interrupt() -> Iterator[None]:
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def _raise_interrupt(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt

    previous_handlers: list[tuple[int, object]] = []
    try:
        for sig_name in ("SIGTERM", "SIGHUP"):
            sig = getattr(signal, sig_name, None)
            if sig is None:
                continue
            previous_handlers.append((sig, signal.signal(sig, _raise_interrupt)))
        yield
    finally:
        for sig, previous in reversed(previous_handlers):
            signal.signal(sig, previous)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    wrapped_command: List[str] = []
    if "--" in raw_argv:
        sep = raw_argv.index("--")
        wrapped_command = raw_argv[sep + 1 :]
        raw_argv = raw_argv[:sep]

    parser = argparse.ArgumentParser(
        prog="aib monitor",
        usage="aib monitor [options] [-- <service_command> ...]",
        description=(
            "Run Prometheus + Grafana with cross-cluster HTTP target registration, "
            "NAT metrics push, or wrap an inference command to auto-register on startup"
        ),
    )
    parser.add_argument(
        "--base-urls",
        nargs="+",
        default=[],
        metavar="URL",
        help="Optional initial server URLs (or local URLs when using --register / --push-to)",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        default=[],
        metavar="KEY=VALUE",
        help="Labels attached to targets (e.g. cluster=bj model=qwen3; also reads $AIB_MONITOR_LABELS)",
    )
    parser.add_argument(
        "--server",
        default=os.environ.get("AIB_MONITOR_URL"),
        metavar="MONITOR_URL",
        help="Central aib monitor registry URL when wrapping '-- <command>' (default: $AIB_MONITOR_URL)",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--register",
        metavar="MONITOR_URL",
        help="Register --base-urls with a running aib monitor registry and exit",
    )
    mode_group.add_argument(
        "--push-to",
        metavar="MONITOR_URL",
        help="Continuously push local --base-urls /metrics to a remote aib monitor registry",
    )
    mode_group.add_argument(
        "--import-dir",
        type=Path,
        metavar="RESULT_PATH",
        help="Import an offline aib run/bench/eval result directory or JSONL file into a running Studio (--server)",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional revision tag used with --import-dir",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional model name override used with --import-dir",
    )
    parser.add_argument(
        "--session-name",
        default=None,
        help="Optional session name override used with --import-dir",
    )
    parser.add_argument(
        "--force-new-session",
        action="store_true",
        help="Always create a new session when importing with --import-dir",
    )
    parser.add_argument(
        "--studio-token",
        default=None,
        help="Optional Studio auth token (defaults to $AIB_STUDIO_TOKEN / $AIB_STUDIO_EXEC_TOKEN)",
    )
    parser.add_argument(
        "--runtime",
        choices=["auto", "system", "download"],
        default="auto",
        help="Use system binaries or download verified standalone binaries (default: %(default)s)",
    )
    parser.add_argument(
        "--proxy",
        default=os.environ.get("AIB_MONITOR_PROXY"),
        metavar="PROXY_URL",
        help=(
            "HTTP/HTTPS/SOCKS5 proxy URL for downloading Prometheus/Grafana "
            "(default: $AIB_MONITOR_PROXY, or $HTTPS_PROXY/$HTTP_PROXY/$ALL_PROXY)"
        ),
    )
    parser.add_argument("--prometheus-bin", type=Path, help="Prometheus executable")
    parser.add_argument("--grafana-bin", type=Path, help="Grafana executable")
    parser.add_argument(
        "--grafana-home", type=Path, help="Grafana home containing conf/defaults.ini"
    )
    parser.add_argument(
        "--listen-address", default="127.0.0.1", help="Service bind address"
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Allow a non-loopback bind address",
    )
    parser.add_argument("--prometheus-port", type=_port, default=9090)
    parser.add_argument(
        "--registry-port",
        "--port",
        dest="registry_port",
        type=_port,
        default=9091,
        help="HTTP port for Studio Web UI, /api/register, and /api/push (default: %(default)s)",
    )
    parser.add_argument("--grafana-port", type=_port, default=3000)
    parser.add_argument(
        "--dashboard",
        type=Path,
        help="Custom Grafana dashboard .json file or directory of .json files",
    )
    parser.add_argument(
        "--metric-path",
        default=DEFAULT_METRICS_PATH,
        help="Path suffix appended to each target URL (default: %(default)s)",
    )
    parser.add_argument("--scrape-interval", type=_duration, default="5s")
    parser.add_argument("--retention-time", type=_duration, default="24h")
    parser.add_argument("--runtime-dir", type=Path)
    parser.add_argument("--data-dir", type=Path, help="Prometheus TSDB directory")
    parser.add_argument("--cache-dir", type=Path, default=default_cache_dir())
    parser.add_argument("--startup-timeout", type=_positive_float, default=30.0)
    parser.add_argument("--target-timeout", type=_positive_float, default=2.0)
    parser.add_argument("--skip-target-check", action="store_true")
    parser.add_argument(
        "--no-prometheus",
        action="store_true",
        help="Run Studio Web UI & Registry without starting Prometheus/Grafana binaries",
    )
    parser.add_argument("--no-grafana", action="store_true", help="Run without Grafana")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without interactive prompt (auto-enabled when stdin is not a TTY)",
    )
    parser.add_argument("--open", action="store_true", help="Open Grafana in a browser")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate configuration without resolving or starting binaries",
    )
    parsed = parser.parse_args(raw_argv)
    parsed.command = wrapped_command
    return parsed


def _probe_target(
    target: ScrapeTarget, timeout: float
) -> tuple[ScrapeTarget, str | None]:
    request = urllib.request.Request(
        target.metrics_url, headers={"User-Agent": "ai-infra-bench-monitoring"}
    )
    try:
        with _opener_for_url(target.metrics_url).open(
            request, timeout=timeout
        ) as response:
            body = response.read(1024 * 1024)
            if not 200 <= response.status < 300:
                return target, f"HTTP {response.status}"
            stripped = body.lstrip()
            if not stripped or stripped[:15].lower().startswith(
                (b"<!doctype", b"<html")
            ):
                return (
                    target,
                    "endpoint did not return Prometheus text metrics; check --enable-metrics",
                )
    except (OSError, urllib.error.URLError) as error:
        return target, str(error)
    return target, None


def probe_targets(targets: Sequence[ScrapeTarget], timeout: float) -> None:
    if not targets:
        return
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(8, len(targets))
    ) as executor:
        checks = [executor.submit(_probe_target, target, timeout) for target in targets]
        for check in concurrent.futures.as_completed(checks):
            target, error = check.result()
            if error:
                logger.warning(
                    "Metrics check failed for %s: %s",
                    target.metrics_url,
                    error,
                )
            else:
                logger.info("Metrics ready: %s", target.metrics_url)


def _print_urls(
    listen_address: str,
    prometheus_port: int | None,
    registry_port: int,
    grafana_port: int | None,
    custom_dashboard: bool = False,
) -> tuple[str | None, str, str | None]:
    host = _display_host(listen_address)
    prometheus_url = (
        f"http://{host}:{prometheus_port}" if prometheus_port is not None else None
    )
    registry_url = f"http://{host}:{registry_port}"
    grafana_url = None
    print(f"Studio Web: {registry_url} (Web UI, POST /api/register, POST /api/push)")
    if prometheus_url is not None:
        print(f"Prometheus: {prometheus_url}")
    if grafana_port is not None:
        grafana_url = (
            f"http://{host}:{grafana_port}"
            if custom_dashboard
            else f"http://{host}:{grafana_port}/d/sglang-dashboard/sglang-overview?orgId=1&refresh=5s"
        )
        print(f"Grafana:    {grafana_url}")
    return prometheus_url, registry_url, grafana_url


def _run_register_mode(
    args: argparse.Namespace, labels: tuple[tuple[str, str], ...]
) -> int:
    targets = parse_targets(
        args.base_urls, args.metric_path, allow_empty=False, labels=labels
    )
    response = register_remote_targets(
        args.register,
        [target.base_url for target in targets],
        metrics_path=args.metric_path,
        labels=labels,
        timeout=max(args.target_timeout, 5.0),
    )
    for item in response.get("added", []):
        print(f"Registered {item['label']}: {item['metrics_url']}")
    for item in response.get("existing", []):
        print(f"Updated/existing {item['label']}: {item['metrics_url']}")
    return 0


def _run_push_mode(
    args: argparse.Namespace, labels: tuple[tuple[str, str], ...]
) -> int:
    targets = parse_targets(
        args.base_urls, args.metric_path, allow_empty=False, labels=labels
    )
    interval_s = parse_duration_seconds(args.scrape_interval)
    stop_event = threading.Event()
    if threading.current_thread() is threading.main_thread() and hasattr(
        signal, "SIGTERM"
    ):
        previous = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, lambda *_: stop_event.set())
        try:
            return run_push_agent(
                args.push_to,
                targets,
                interval_s,
                target_timeout=max(args.target_timeout, 5.0),
                stop_event=stop_event,
            )
        finally:
            signal.signal(signal.SIGTERM, previous)

    return run_push_agent(
        args.push_to,
        targets,
        interval_s,
        target_timeout=max(args.target_timeout, 5.0),
        stop_event=stop_event,
    )


def run(args: argparse.Namespace) -> int:
    env_label_raw = os.environ.get("AIB_MONITOR_LABELS", "").strip()
    env_labels = dict(parse_labels([env_label_raw] if env_label_raw else None))
    cli_labels = dict(parse_labels(args.labels))
    labels = parse_labels({**env_labels, **cli_labels})

    if getattr(args, "command", None):
        monitor_url = (
            args.server
            or args.register
            or args.push_to
            or os.environ.get("AIB_MONITOR_URL", "").strip()
        )
        if not monitor_url:
            raise ConfigurationError(
                "wrapping a service command with '--' requires --server MONITOR_URL "
                "or $AIB_MONITOR_URL"
            )
        from ai_infra_bench.monitor.launcher import run_wrapped_service

        return run_wrapped_service(
            args.command,
            monitor_url,
            base_urls=args.base_urls,
            labels=labels,
            metrics_path=args.metric_path,
            scrape_interval=args.scrape_interval,
        )

    if args.import_dir:
        monitor_url = (
            args.server
            or os.environ.get("AIB_MONITOR_URL", "").strip()
            or os.environ.get("AIB_REPORT_URL", "").strip()
        )
        if not monitor_url:
            raise ConfigurationError(
                "--import-dir requires --server STUDIO_URL or $AIB_MONITOR_URL"
            )
        from ai_infra_bench.monitor.ingest import upload_result_dir_to_studio

        res = upload_result_dir_to_studio(
            args.import_dir,
            monitor_url,
            base_url=args.base_urls[0] if args.base_urls else None,
            model=args.model,
            revision=args.revision,
            session_name=args.session_name,
            force_new_session=bool(args.force_new_session),
            labels=dict(labels),
            token=args.studio_token,
        )
        if not res or not res.get("session_id"):
            raise ProcessError(
                f"failed to import {args.import_dir} into Studio {monitor_url}"
            )
        print(
            f"Imported {args.import_dir} -> Studio {monitor_url}\n"
            f"  session_id: {res['session_id']}\n"
            f"  job_id:     {res.get('job_id') or '-'}\n"
            f"  runs:       {len(res.get('runs') or [])} bench, {len(res.get('evals') or [])} eval"
        )
        return 0

    if args.register:
        return _run_register_mode(args, labels)
    if args.push_to:
        return _run_push_mode(args, labels)

    use_prometheus = not args.no_prometheus
    use_grafana = use_prometheus and not args.no_grafana

    service_ports = [("Registry", args.registry_port)]
    if use_prometheus:
        service_ports.insert(0, ("Prometheus", args.prometheus_port))
    if use_grafana:
        service_ports.append(("Grafana", args.grafana_port))
    if len({port for _, port in service_ports}) != len(service_ports):
        raise ConfigurationError(
            "Prometheus, Grafana, and Registry must use different ports"
        )
    if not _is_loopback(args.listen_address) and not args.allow_remote:
        raise ConfigurationError(
            "a non-loopback --listen-address exposes the monitoring services; "
            "pass --allow-remote to confirm"
        )

    targets: List[ScrapeTarget] = parse_targets(
        args.base_urls, args.metric_path, allow_empty=True, labels=labels
    )
    layout = create_runtime_layout(args.runtime_dir, args.data_dir)
    write_runtime_config(
        layout,
        targets,
        args.listen_address,
        args.prometheus_port,
        args.grafana_port,
        args.scrape_interval,
        metrics_path=args.metric_path,
        dashboard=args.dashboard,
    )
    print(f"Targets:    {len(targets)}")
    for target in targets:
        print(f"  {target.label}: {target.metrics_url}")
    print(f"Runtime:    {layout.root}")
    if args.dry_run:
        print(f"Config:     {layout.prometheus_config}")
        print(f"SD Targets: {layout.targets_sd_path}")
        print("Dry run complete; no services were started.")
        return 0

    for service_name, service_port in service_ports:
        ensure_port_available(args.listen_address, service_port, service_name)
    if targets and not args.skip_target_check:
        probe_targets(targets, args.target_timeout)

    prometheus = None
    if use_prometheus:
        prometheus = resolve_binary(
            "prometheus",
            args.runtime,
            args.cache_dir,
            explicit=args.prometheus_bin,
            proxy=args.proxy,
        )
    grafana = None
    if use_grafana:
        grafana = resolve_binary(
            "grafana",
            args.runtime,
            args.cache_dir,
            explicit=args.grafana_bin,
            grafana_home=args.grafana_home,
            proxy=args.proxy,
        )

    host = _display_host(args.listen_address)
    prometheus_health = f"http://{host}:{args.prometheus_port}/-/ready"
    grafana_health = f"http://{host}:{args.grafana_port}/api/health"
    stack = MonitoringStack()
    registry_server: RegistryServer | None = None
    try:
        with _sigterm_interrupt():
            if prometheus is not None:
                stack.start(
                    "Prometheus",
                    prometheus_command(
                        prometheus.executable,
                        layout.prometheus_config,
                        layout.prometheus_data,
                        args.listen_address,
                        args.prometheus_port,
                        args.retention_time,
                    ),
                    layout.logs / "prometheus.log",
                    prometheus_health,
                    args.startup_timeout,
                )
            if grafana is not None:
                assert grafana.home_path is not None
                environment = os.environ.copy()
                environment["GF_PATHS_PROVISIONING"] = str(layout.grafana_provisioning)
                stack.start(
                    "Grafana",
                    grafana_command(
                        grafana.executable, grafana.home_path, layout.grafana_config
                    ),
                    layout.logs / "grafana.log",
                    grafana_health,
                    args.startup_timeout,
                    env=environment,
                )

            prometheus_url, registry_url, grafana_url = _print_urls(
                args.listen_address,
                args.prometheus_port if use_prometheus else None,
                args.registry_port,
                args.grafana_port if use_grafana else None,
                custom_dashboard=args.dashboard is not None,
            )

            push_ttl_s = max(parse_duration_seconds(args.scrape_interval) * 4, 30.0)
            registry = TargetRegistry(
                targets=targets,
                config_path=layout.prometheus_config,
                scrape_interval=args.scrape_interval,
                metrics_path=args.metric_path,
                prometheus_url=prometheus_url
                or f"http://{host}:{args.prometheus_port}",
                sd_file_path=layout.targets_sd_path,
                push_ttl_s=push_ttl_s,
            )

            from ai_infra_bench.monitor.storage import PlatformStore

            store = PlatformStore(layout.root / "platform.db")
            # Restore previously registered online pull targets across daemon restarts.
            for persisted in store.list_sessions(status="online"):
                if persisted.get("mode") == "pull" and persisted.get("base_url"):
                    try:
                        registry.add(
                            [persisted["base_url"]],
                            labels=persisted.get("labels") or {},
                        )
                    except Exception:
                        pass

            registry_server = RegistryServer(
                registry,
                args.listen_address,
                args.registry_port,
                store=store,
                prometheus_port=args.prometheus_port if use_prometheus else None,
                grafana_port=args.grafana_port if use_grafana else None,
            )
            registry_server._owns_store = True
            registry_server.start()

            if args.open:
                webbrowser.open(registry_url)

            if args.headless or not sys.stdin.isatty():
                print("Running in headless server mode (Ctrl+C to stop)...")
                stack.wait()
            else:
                MonitorShell(registry, process_check=stack.check).cmdloop()
    except KeyboardInterrupt:
        print("\nStopping monitoring services...")
    finally:
        try:
            if registry_server is not None:
                registry_server.stop()
        finally:
            stack.stop()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser_args = parse_args(argv)
    try:
        return run(parser_args)
    except (BinaryError, ConfigurationError, ProcessError, ReloadError) as error:
        print(f"aib monitor: error: {error}", file=sys.stderr)
        return 1
    except OSError as error:
        print(f"aib monitor: error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nMonitoring startup cancelled.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
