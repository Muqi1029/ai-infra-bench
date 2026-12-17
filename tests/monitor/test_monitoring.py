import io
import json
import socket
import sys
import tarfile

import pytest

from ai_infra_bench.monitor.binaries import (
    ArchiveSpec,
    BinaryError,
    _download,
    _validate_archive,
)
from ai_infra_bench.monitor.cli import _display_host, main
from ai_infra_bench.monitor.config import (
    ConfigurationError,
    _datasource_host,
    build_prometheus_config,
    create_runtime_layout,
    parse_targets,
    write_runtime_config,
)
from ai_infra_bench.monitor.process import (
    ProcessError,
    ensure_port_available,
    prometheus_command,
)
from ai_infra_bench.monitor.registry_server import (
    RegistryServer,
    _opener_for_url,
    push_metrics_once,
    run_push_agent,
)
from ai_infra_bench.monitor.shell import (
    MonitorShell,
    ReloadError,
    TargetRegistry,
    reload_prometheus,
)


def test_parse_targets_normalizes_v1_deduplicates_and_preserves_ipv6():
    targets = parse_targets(
        [
            "localhost:30000/v1/",
            "http://localhost:30000",
            "https://[::1]:30001/v1",
        ]
    )

    assert [target.base_url for target in targets] == [
        "http://localhost:30000",
        "https://[::1]:30001",
    ]
    assert targets[1].metrics_url == "https://[::1]:30001/metrics"
    assert [target.label for target in targets] == ["server-0", "server-1"]


@pytest.mark.parametrize(
    "url",
    [
        "http://user:pass@example.test:30000",
        "http://example.test:30000/v1/extra",
        "http://example.test:30000?source=test",
        "ftp://example.test:30000",
    ],
)
def test_parse_targets_rejects_unsafe_or_ambiguous_urls(url):
    with pytest.raises(ConfigurationError):
        parse_targets([url])


def test_prometheus_config_groups_scheme_and_path():
    targets = parse_targets(["http://a.test:30000", "https://b.test:30001"])
    config = build_prometheus_config(targets, "2s")

    assert config["global"] == {
        "scrape_interval": "2s",
        "evaluation_interval": "2s",
    }
    assert [entry["scheme"] for entry in config["scrape_configs"]] == ["http", "https"]
    assert (
        config["scrape_configs"][1]["static_configs"][0]["labels"]["aib_target"]
        == "server-1"
    )


def test_wildcard_listen_addresses_use_matching_loopback_family():
    assert _display_host("0.0.0.0") == "127.0.0.1"
    assert _datasource_host("0.0.0.0") == "127.0.0.1"
    assert _display_host("::") == "[::1]"
    assert _datasource_host("::") == "[::1]"


def test_write_runtime_config_provisions_dashboard(tmp_path):
    layout = create_runtime_layout(tmp_path / "runtime")
    targets = parse_targets(["127.0.0.1:30000"])

    write_runtime_config(layout, targets, "127.0.0.1", 19090, 13000, "5s")

    prometheus_config = json.loads(layout.prometheus_config.read_text())
    assert prometheus_config["scrape_configs"][0]["job_name"] == "sglang"
    datasource = json.loads(
        (layout.grafana_provisioning / "datasources" / "prometheus.yaml").read_text()
    )
    assert datasource["datasources"][0]["url"] == "http://127.0.0.1:19090"
    dashboard = json.loads(layout.dashboard_path.read_text())
    assert dashboard["uid"] == "sglang-dashboard"
    assert dashboard["templating"]["list"][0]["name"] == "aib_target"


def test_monitor_dry_run_does_not_resolve_or_start_services(tmp_path, capsys):
    result = main(
        [
            "--base-urls",
            "localhost:30000",
            "--metric-path",
            "/custom-metrics",
            "--runtime-dir",
            str(tmp_path / "runtime"),
            "--dry-run",
        ]
    )

    assert result == 0
    output = capsys.readouterr().out
    assert "Dry run complete" in output
    prometheus_config = json.loads(
        (tmp_path / "runtime" / "prometheus.yml").read_text()
    )
    assert prometheus_config["scrape_configs"][0]["metrics_path"] == "/custom-metrics"


def test_ensure_port_available_detects_bound_socket():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        with pytest.raises(ProcessError, match="cannot bind"):
            ensure_port_available("127.0.0.1", port, "Prometheus")


def test_validate_archive_rejects_path_traversal(tmp_path):
    archive_path = tmp_path / "malicious.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        info = tarfile.TarInfo("../../outside")
        info.size = 0
        archive.addfile(info)

    destination = tmp_path / "extract"
    destination.mkdir()
    with tarfile.open(archive_path, "r:gz") as archive:
        with pytest.raises(BinaryError, match="unsafe path"):
            _validate_archive(archive, destination)


def test_download_wraps_network_timeout(tmp_path, monkeypatch):
    def timeout(*args, **kwargs):
        raise TimeoutError("network stalled")

    monkeypatch.setattr("urllib.request.urlopen", timeout)
    spec = ArchiveSpec("service", "1.0", "https://example.test/archive", "0" * 64)

    with pytest.raises(BinaryError, match="failed to download service"):
        _download(spec, tmp_path / "archive.tar.gz", attempts=1)


def test_monitoring_stack_waits_for_and_stops_real_process(tmp_path, monkeypatch):
    from ai_infra_bench.monitor.process import MonitoringStack

    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)

    (tmp_path / "index.html").write_text("ok", encoding="utf-8")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    stack = MonitoringStack()
    try:
        managed = stack.start(
            "test server",
            [
                sys.executable,
                "-m",
                "http.server",
                str(port),
                "--bind",
                "127.0.0.1",
                "--directory",
                str(tmp_path),
            ],
            tmp_path / "server.log",
            f"http://127.0.0.1:{port}/index.html",
            timeout=5,
        )
        assert managed.process.poll() is None
    finally:
        stack.stop()

    assert managed.process.poll() is not None


def test_prometheus_command_enables_lifecycle_reload(tmp_path):
    command = prometheus_command(
        tmp_path / "prometheus",
        tmp_path / "prometheus.yml",
        tmp_path / "data",
        "127.0.0.1",
        9090,
        "24h",
    )

    assert "--web.enable-lifecycle" in command


def test_target_registry_add_delete_and_stable_labels(tmp_path):
    config_path = tmp_path / "prometheus.yml"
    initial = parse_targets(["localhost:30000"])
    write_runtime_config(
        create_runtime_layout(tmp_path / "runtime"),
        initial,
        "127.0.0.1",
        9090,
        3000,
        "5s",
    )
    config_path = tmp_path / "runtime" / "prometheus.yml"
    reloads = []
    registry = TargetRegistry(
        initial,
        config_path,
        "5s",
        "/metrics",
        "http://127.0.0.1:9090",
        reload_func=reloads.append,
    )

    added = registry.add(["localhost:30001", "localhost:30000"])
    assert [target.label for target in added.added] == ["server-1"]
    assert [target.label for target in added.existing] == ["server-0"]
    assert reloads == ["http://127.0.0.1:9090"]

    deleted = registry.delete(["server-0", "missing"])
    assert [target.label for target in deleted.removed] == ["server-0"]
    assert deleted.missing == ("missing",)
    assert [target.label for target in registry.targets] == ["server-1"]

    added_again = registry.add(["localhost:30002"])
    assert [target.label for target in added_again.added] == ["server-2"]
    config = json.loads(config_path.read_text())
    labels = [
        item["labels"]["aib_target"]
        for job in config["scrape_configs"]
        for item in job["static_configs"]
    ]
    assert labels == ["server-1", "server-2"]


def test_target_registry_rolls_back_rejected_reload(tmp_path):
    layout = create_runtime_layout(tmp_path / "runtime")
    initial = parse_targets(["localhost:30000"])
    write_runtime_config(layout, initial, "127.0.0.1", 9090, 3000, "5s")
    reload_calls = 0

    def reject_first_reload(url):
        nonlocal reload_calls
        reload_calls += 1
        if reload_calls == 1:
            raise ReloadError("invalid config")

    registry = TargetRegistry(
        initial,
        layout.prometheus_config,
        "5s",
        "/metrics",
        "http://127.0.0.1:9090",
        reload_func=reject_first_reload,
    )

    with pytest.raises(ReloadError, match="invalid config"):
        registry.add(["localhost:30001"])

    assert reload_calls == 2
    assert [target.label for target in registry.targets] == ["server-0"]
    assert registry.next_label == 1
    config = json.loads(layout.prometheus_config.read_text())
    assert len(config["scrape_configs"][0]["static_configs"]) == 1


def test_monitor_shell_add_list_delete_and_quit(tmp_path, capsys):
    layout = create_runtime_layout(tmp_path / "runtime")
    initial = parse_targets(["localhost:30000"])
    write_runtime_config(layout, initial, "127.0.0.1", 9090, 3000, "5s")
    registry = TargetRegistry(
        initial,
        layout.prometheus_config,
        "5s",
        "/metrics",
        "http://127.0.0.1:9090",
        reload_func=lambda url: None,
    )
    shell = MonitorShell(registry)

    shell.onecmd("add localhost:30001")
    shell.onecmd("list")
    shell.onecmd("delete http://localhost:30000")

    output = capsys.readouterr().out
    assert "Added server-1" in output
    assert "server-0: http://localhost:30000/metrics" in output
    assert "Deleted server-0" in output
    assert shell.onecmd("quit") is True


def test_reload_prometheus_uses_post(monkeypatch):
    requests = []

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    def open_request(request, timeout):
        requests.append((request, timeout))
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", open_request)

    reload_prometheus("http://127.0.0.1:9090", timeout=7)

    request, timeout = requests[0]
    assert request.full_url == "http://127.0.0.1:9090/-/reload"
    assert request.get_method() == "POST"
    assert timeout == 7


def test_monitor_shell_cmdloop_processes_input_stream(tmp_path, capsys):
    layout = create_runtime_layout(tmp_path / "runtime")
    initial = parse_targets(["localhost:30000"])
    write_runtime_config(layout, initial, "127.0.0.1", 9090, 3000, "5s")
    reloads = []
    checks = []
    registry = TargetRegistry(
        initial,
        layout.prometheus_config,
        "5s",
        "/metrics",
        "http://127.0.0.1:9090",
        reload_func=reloads.append,
    )
    shell = MonitorShell(registry, process_check=lambda: checks.append(True))
    shell.use_rawinput = False
    shell.stdin = io.StringIO("add localhost:30001\nlist\ndelete server-0\nquit\n")

    shell.cmdloop()

    output = capsys.readouterr().out
    assert "Interactive monitor shell" in output
    assert "Added server-1" in output
    assert "Deleted server-0" in output
    assert len(reloads) == 2
    assert len(checks) == 4
    assert [target.label for target in registry.targets] == ["server-1"]


def test_monitor_supports_empty_initial_targets_and_custom_dashboard(tmp_path):
    custom_dash = tmp_path / "my-cluster.json"
    custom_dash.write_text(
        json.dumps({"uid": "custom-1", "title": "My Cluster", "panels": []}),
        encoding="utf-8",
    )
    runtime_dir = tmp_path / "runtime"

    result = main(
        [
            "--runtime-dir",
            str(runtime_dir),
            "--dashboard",
            str(custom_dash),
            "--dry-run",
        ]
    )
    assert result == 0

    sd_targets = json.loads((runtime_dir / "targets.json").read_text(encoding="utf-8"))
    assert sd_targets == []

    prom_cfg = json.loads((runtime_dir / "prometheus.yml").read_text(encoding="utf-8"))
    scrape = prom_cfg["scrape_configs"][0]
    assert scrape["job_name"] == "sglang"
    assert scrape["file_sd_configs"][0]["files"] == [str(runtime_dir / "targets.json")]

    grafana_ini = (runtime_dir / "grafana" / "grafana.ini").read_text(encoding="utf-8")
    assert "org_role = Admin" in grafana_ini
    assert (
        f"default_home_dashboard_path = {runtime_dir / 'grafana' / 'dashboards' / 'my-cluster.json'}"
        in grafana_ini
    )

    provider = json.loads(
        (
            runtime_dir / "grafana" / "provisioning" / "dashboards" / "dashboard.yaml"
        ).read_text(encoding="utf-8")
    )
    assert provider["providers"][0]["allowUiUpdates"] is True
    assert provider["providers"][0]["disableDeletion"] is False

    default_dash_path = runtime_dir / "grafana" / "dashboards" / "sglang-dashboard.json"
    builtin_dash = json.loads(default_dash_path.read_text(encoding="utf-8"))
    var_names = [v["name"] for v in builtin_dash["templating"]["list"]]
    assert {"aib_target", "cluster", "model", "instance"} <= set(var_names)

    # User edits on disk must survive restarts without being overwritten.
    default_dash_path.write_text('{"uid":"edited"}', encoding="utf-8")
    assert main(["--runtime-dir", str(runtime_dir), "--dry-run"]) == 0
    assert json.loads(default_dash_path.read_text(encoding="utf-8")) == {
        "uid": "edited"
    }


def test_registry_server_pull_registration_and_deregistration(tmp_path):
    layout = create_runtime_layout(tmp_path / "runtime")
    write_runtime_config(layout, [], "127.0.0.1", 19090, 13000, "5s")
    registry = TargetRegistry(
        [],
        layout.prometheus_config,
        "5s",
        "/metrics",
        "http://127.0.0.1:19090",
        sd_file_path=layout.targets_sd_path,
    )
    server = RegistryServer(registry, "127.0.0.1", 0)
    server.start()
    registry_url = f"http://127.0.0.1:{server.port}"
    opener = _opener_for_url(registry_url)

    try:
        assert (
            main(
                [
                    "--register",
                    registry_url,
                    "--base-urls",
                    "http://10.12.8.5:30000",
                    "--labels",
                    "cluster=bj-h800",
                    "model=qwen3",
                ]
            )
            == 0
        )

        sd_entries = json.loads(layout.targets_sd_path.read_text(encoding="utf-8"))
        assert len(sd_entries) == 1
        assert sd_entries[0]["targets"] == ["10.12.8.5:30000"]
        assert sd_entries[0]["labels"]["cluster"] == "bj-h800"
        assert sd_entries[0]["labels"]["model"] == "qwen3"
        assert sd_entries[0]["labels"]["aib_target"] == "server-0"
        assert sd_entries[0]["labels"]["__meta_aib_scheme"] == "http"
        assert sd_entries[0]["labels"]["__meta_aib_metrics_path"] == "/metrics"

        with opener.open(f"{registry_url}/api/targets", timeout=3) as resp:
            listed = json.loads(resp.read().decode("utf-8"))
        assert listed["targets"][0]["mode"] == "pull"
        assert listed["targets"][0]["labels"] == {
            "cluster": "bj-h800",
            "model": "qwen3",
        }

        import urllib.request

        dereg_req = urllib.request.Request(
            f"{registry_url}/api/deregister",
            data=b'{"target":"server-0"}',
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with opener.open(dereg_req, timeout=3) as resp:
            dereg = json.loads(resp.read().decode("utf-8"))
        assert dereg["removed"] == ["server-0"]
        assert json.loads(layout.targets_sd_path.read_text(encoding="utf-8")) == []
    finally:
        server.stop()


def test_registry_server_nat_push_relay_and_ttl_expiry(tmp_path):
    import threading
    import time
    import urllib.error
    import urllib.request
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    metrics_body = (
        "# TYPE vllm:num_requests_running gauge\n" "vllm:num_requests_running 7\n"
    )

    class PodMetricsHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            encoded = metrics_body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, *_args):
            return None

    pod_server = ThreadingHTTPServer(("127.0.0.1", 0), PodMetricsHandler)
    pod_thread = threading.Thread(target=pod_server.serve_forever, daemon=True)
    pod_thread.start()

    layout = create_runtime_layout(tmp_path / "runtime")
    write_runtime_config(layout, [], "127.0.0.1", 19090, 13000, "5s")
    registry = TargetRegistry(
        [],
        layout.prometheus_config,
        "5s",
        "/metrics",
        "http://127.0.0.1:19090",
        sd_file_path=layout.targets_sd_path,
        push_ttl_s=1.0,
    )
    server = RegistryServer(registry, "127.0.0.1", 0)
    server.start()
    registry_url = f"http://127.0.0.1:{server.port}"
    opener = _opener_for_url(registry_url)

    try:
        # 1) Test raw curl-style text push from a NAT-isolated pod
        raw_push = urllib.request.Request(
            f"{registry_url}/api/push?target=nat-pod-1&cluster=sh-nat&model=deepseek",
            data=metrics_body.encode("utf-8"),
            method="POST",
            headers={"Content-Type": "text/plain"},
        )
        with opener.open(raw_push, timeout=3) as resp:
            assert resp.status == 200

        sd_entries = json.loads(layout.targets_sd_path.read_text(encoding="utf-8"))
        assert len(sd_entries) == 1
        assert sd_entries[0]["targets"] == [f"127.0.0.1:{server.port}"]
        assert (
            sd_entries[0]["labels"]["__meta_aib_metrics_path"]
            == "/pushed/nat-pod-1/metrics"
        )
        assert sd_entries[0]["labels"]["cluster"] == "sh-nat"
        assert sd_entries[0]["labels"]["model"] == "deepseek"

        with opener.open(f"{registry_url}/pushed/nat-pod-1/metrics", timeout=3) as resp:
            assert resp.read().decode("utf-8") == metrics_body

        # Wait for TTL expiry -> auto-prunes stale NAT pod
        time.sleep(1.15)
        with pytest.raises(urllib.error.HTTPError) as http_err:
            opener.open(f"{registry_url}/pushed/nat-pod-1/metrics", timeout=3)
        assert http_err.value.code == 404
        assert json.loads(layout.targets_sd_path.read_text(encoding="utf-8")) == []

        # 2) Test run_push_agent lifecycle (scrape local pod -> push -> auto deregister on stop)
        local_targets = parse_targets(
            [f"http://127.0.0.1:{pod_server.server_port}"],
            labels=(("cluster", "gz-nat"),),
        )
        pushed_id = push_metrics_once(
            registry_url, local_targets[0], target_id="agent-pod"
        )
        assert pushed_id == "agent-pod"
        with opener.open(f"{registry_url}/pushed/agent-pod/metrics", timeout=3) as resp:
            assert "vllm:num_requests_running 7" in resp.read().decode("utf-8")

        stop_event = threading.Event()
        agent_thread = threading.Thread(
            target=run_push_agent,
            args=(registry_url, local_targets, 0.2),
            kwargs={"stop_event": stop_event},
            daemon=True,
        )
        agent_thread.start()
        time.sleep(0.25)
        stop_event.set()
        agent_thread.join(timeout=3)

        # Agent deregistered its pushed target on clean stop; only earlier manual agent-pod remains or expires
        active_labels = {t.label for t in registry.snapshot()}
        assert not any(
            lbl.startswith(f"{local_targets[0].address}") for lbl in active_labels
        )
    finally:
        server.stop()
        pod_server.shutdown()
        pod_server.server_close()
        pod_thread.join(timeout=5)


def test_infer_command_metadata_extracts_port_and_model():
    from ai_infra_bench.monitor.launcher import infer_command_metadata

    port, path, labels = infer_command_metadata(
        [
            "python3",
            "-m",
            "sglang.launch_server",
            "--model-path",
            "/models/Qwen3-32B-FP8/",
            "--port",
            "30008",
        ]
    )
    assert port == 30008
    assert path == "/metrics"
    assert labels == {"model": "Qwen3-32B-FP8"}

    vllm_port, _, vllm_labels = infer_command_metadata(
        ["vllm", "serve", "deepseek-ai/DeepSeek-R1", "--port=8010"]
    )
    assert vllm_port == 8010
    assert vllm_labels == {"model": "DeepSeek-R1"}


def test_wrapped_command_auto_registers_and_deregisters_on_exit(tmp_path):
    from ai_infra_bench.cli import main as cli_entry

    layout = create_runtime_layout(tmp_path / "runtime")
    write_runtime_config(layout, [], "127.0.0.1", 19090, 13000, "5s")
    registry = TargetRegistry(
        [],
        layout.prometheus_config,
        "5s",
        "/metrics",
        "http://127.0.0.1:19090",
        sd_file_path=layout.targets_sd_path,
    )
    reg_server = RegistryServer(registry, "127.0.0.1", 0)
    reg_server.start()
    registry_url = f"http://127.0.0.1:{reg_server.port}"

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        service_port = sock.getsockname()[1]

    # Tiny mock inference server that serves /metrics, waits until registered in
    # targets.json, and exits cleanly so we can verify automatic deregistration.
    mock_service_code = f"""
import json, pathlib, time
from http.server import BaseHTTPRequestHandler, HTTPServer

sd_file = pathlib.Path({str(layout.targets_sd_path)!r})

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"# TYPE sglang:num_running_reqs gauge\\nsglang:num_running_reqs 2\\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a):
        pass

srv = HTTPServer(("127.0.0.1", {service_port}), H)
srv.timeout = 0.1
deadline = time.monotonic() + 5.0
saw_registered = False
while time.monotonic() < deadline:
    srv.handle_request()
    entries = json.loads(sd_file.read_text(encoding="utf-8"))
    if entries:
        saw_registered = True
        assert entries[0]["labels"]["cluster"] == "bj-auto"
        assert entries[0]["labels"]["model"] == "Qwen3-8B"
        break
srv.server_close()
raise SystemExit(0 if saw_registered else 3)
"""

    try:
        rc = cli_entry(
            [
                "monitor",
                "--server",
                registry_url,
                "--labels",
                "cluster=bj-auto",
                "--",
                sys.executable,
                "-c",
                mock_service_code,
                "--model-path",
                "/weights/Qwen3-8B",
                "--port",
                str(service_port),
            ]
        )
        assert rc == 0
        # Upon process exit, wrapper automatically deregistered the target!
        assert json.loads(layout.targets_sd_path.read_text(encoding="utf-8")) == []
    finally:
        reg_server.stop()


def test_auto_register_falls_back_to_nat_push_when_pull_unreachable(tmp_path):
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from ai_infra_bench.monitor import auto_register

    class LocalPodMetrics(BaseHTTPRequestHandler):
        def do_GET(self):
            body = b"vllm:gpu_cache_usage_perc 0.42\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    pod = ThreadingHTTPServer(("127.0.0.1", 0), LocalPodMetrics)
    pod_thread = threading.Thread(target=pod.serve_forever, daemon=True)
    pod_thread.start()

    layout = create_runtime_layout(tmp_path / "runtime")
    write_runtime_config(layout, [], "127.0.0.1", 19090, 13000, "5s")
    registry = TargetRegistry(
        [],
        layout.prometheus_config,
        "5s",
        "/metrics",
        "http://127.0.0.1:19090",
        sd_file_path=layout.targets_sd_path,
    )
    reg_server = RegistryServer(registry, "127.0.0.1", 0)
    reg_server.start()
    registry_url = f"http://127.0.0.1:{reg_server.port}"
    opener = _opener_for_url(registry_url)

    try:
        # Advertise an unreachable RFC 5737 TEST-NET IP (203.0.113.1:1) or closed
        # loopback IP/port: use 127.0.0.254 where nothing listens on a separate port?
        # Wait: LocalPodMetrics listens on 127.0.0.1:pod.server_port, while
        # advertise_host="127.0.0.2" has nothing listening on 127.0.0.2:pod.server_port!
        close = auto_register(
            registry_url,
            port=pod.server_port,
            advertise_host="127.0.0.2",
            labels={"cluster": "nat-zone", "model": "r1"},
            scrape_interval_s=0.2,
        )
        try:
            deadline = time.monotonic() + 5.0
            pushed_target = None
            while time.monotonic() < deadline:
                snap = registry.snapshot()
                if snap and snap[0].mode == "push":
                    pushed_target = snap[0]
                    break
                time.sleep(0.1)
            assert pushed_target is not None
            assert pushed_target.label_dict == {"cluster": "nat-zone", "model": "r1"}
            with opener.open(
                f"{registry_url}{pushed_target.metrics_path}", timeout=3
            ) as resp:
                assert "0.42" in resp.read().decode("utf-8")
        finally:
            close()

        assert registry.snapshot() == []
    finally:
        reg_server.stop()
        pod.shutdown()
        pod.server_close()
        pod_thread.join(timeout=5)


def test_s07_monitor_live_push_only_freshness_filters_and_deregister(tmp_path):
    """S07: Push-only metadata, telemetry freshness vs true zero load, filters, and deregister retention."""
    import time
    import urllib.error
    import urllib.request

    layout = create_runtime_layout(tmp_path / "runtime")
    write_runtime_config(layout, [], "127.0.0.1", 19090, 13000, "5s")
    registry = TargetRegistry(
        [],
        layout.prometheus_config,
        "5s",
        "/metrics",
        "http://127.0.0.1:19090",
        sd_file_path=layout.targets_sd_path,
    )
    server = RegistryServer(registry, "127.0.0.1", 0)
    server.start()
    base = f"http://127.0.0.1:{server.port}"
    opener = _opener_for_url(base)

    def _req(path, method="GET", payload=None):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(
            f"{base}{path}", data=data, method=method, headers=headers
        )
        try:
            with opener.open(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    try:
        # 1. Register pull target with true zero load sample (fresh)
        st, reg = _req(
            "/api/register",
            "POST",
            {
                "url": "http://10.20.0.1:30000",
                "target": "svc-idle",
                "model": "qwen3-32b",
                "revision": "rev-a",
                "labels": {"cluster": "hz"},
                "server_info": {"reachable": True, "models": ["qwen3-32b"]},
            },
        )
        assert st == 200
        idle_sess_id = reg["sessions"][0]["session_id"]
        now = time.time()
        server.store.record_live_point(
            "svc-idle",
            {
                "ts": now,
                "kv_cache_pct": 0.0,
                "running_reqs": 0,
                "waiting_reqs": 0,
                "gen_throughput_tps": 0.0,
            },
        )

        # 2. Register second pull target with stale telemetry sample (>30s old)
        st, _ = _req(
            "/api/register",
            "POST",
            {
                "url": "http://10.20.0.2:30000",
                "target": "svc-stale",
                "model": "qwen3-32b",
                "revision": "rev-b",
                "labels": {"cluster": "sh"},
                "server_info": {"reachable": True, "models": ["qwen3-32b"]},
            },
        )
        assert st == 200
        server.store.record_live_point(
            "svc-stale",
            {
                "ts": now - 120.0,
                "kv_cache_pct": 12.5,
                "running_reqs": 2,
                "waiting_reqs": 0,
                "gen_throughput_tps": 50.0,
            },
        )

        # 3. Push-only target (missing inference HTTP URL)
        push_req = urllib.request.Request(
            f"{base}/api/push?target=nat-push&labels=cluster=nat,model=llama3,revision=rev-p",
            data=b"sglang:token_usage 0.25\nsglang:num_running_reqs 0\n",
            method="POST",
            headers={"Content-Type": "text/plain"},
        )
        with opener.open(push_req, timeout=5) as resp:
            assert resp.status == 200

        # Check /api/monitor/live metadata
        st, live = _req("/api/monitor/live")
        assert st == 200
        by_label = {t["label"]: t for t in live["targets"]}
        assert set(by_label.keys()) == {"svc-idle", "svc-stale", "nat-push"}

        assert by_label["svc-idle"]["telemetry_freshness"] == "fresh"
        assert by_label["svc-idle"]["latest"]["gen_throughput_tps"] == 0.0
        assert by_label["svc-idle"]["latest"]["running_reqs"] == 0
        assert by_label["svc-idle"]["inference_reachable"] is True

        assert by_label["svc-stale"]["telemetry_freshness"] == "stale"
        assert by_label["svc-stale"]["telemetry_age_s"] >= 100.0

        assert by_label["nat-push"]["inference_reachable"] == "missing_url"
        assert by_label["nat-push"]["base_url"].startswith("push://")

        # Attempting to submit a job against push-only target without base_url returns 400
        st, err = _req(
            "/api/jobs",
            "POST",
            {
                "target": "nat-push",
                "job_type": "bench",
                "params": {
                    "dataset": "random",
                    "num_requests": 2,
                    "max_concurrency": [1],
                },
            },
        )
        assert st == 400
        assert err["code"] == "missing_inference_url"
        assert err["field"] == "base_url"

        # Filters work on /api/targets and /api/monitor/live
        st, filt_targets = _req(
            "/api/targets?model=qwen3-32b&revision=rev-a&cluster=hz"
        )
        assert st == 200
        assert [t["label"] for t in filt_targets["targets"]] == ["svc-idle"]

        st, filt_live = _req("/api/monitor/live?cluster=sh")
        assert st == 200
        assert [t["label"] for t in filt_live["targets"]] == ["svc-stale"]

        # Timeseries returns coverage metadata
        st, ts_doc = _req("/api/monitor/timeseries?target=svc-idle&minutes=15")
        assert st == 200
        assert ts_doc["sample_count"] == 1
        assert ts_doc["window_start_ts"] is not None
        assert ts_doc["last_sample_at"] == ts_doc["window_end_ts"]

        # Deregister removes from online targets but preserves historical session (offline)
        st, _ = _req("/api/targets/svc-idle", "DELETE")
        assert st == 200
        st, after_targets = _req("/api/targets")
        assert "svc-idle" not in {t["label"] for t in after_targets["targets"]}
        st, hist_detail = _req(f"/api/sessions/{idle_sess_id}")
        assert st == 200
        assert hist_detail["status"] == "offline"
    finally:
        server.stop()


def test_download_reports_progress_and_supports_all_proxy_and_redaction(
    tmp_path, monkeypatch
):
    from ai_infra_bench.monitor import binaries
    from ai_infra_bench.monitor.cli import parse_args

    assert binaries._redact_proxy_url("socks5://user:secret@127.0.0.1:1080") == (
        "socks5://user:***@127.0.0.1:1080"
    )
    with pytest.raises(BinaryError, match="unsupported proxy URL"):
        binaries._normalize_proxy_url("ftp://127.0.0.1:21")

    monkeypatch.delenv("AIB_MONITOR_PROXY", raising=False)
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("http_proxy", raising=False)
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.delenv("https_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:10808")

    resolved, use_custom = binaries._resolve_proxy("https://github.com/a.tar.gz")
    assert resolved == "socks5://127.0.0.1:10808"
    assert use_custom is True

    args = parse_args(["--proxy", "http://127.0.0.1:7890", "--no-prometheus"])
    assert args.proxy == "http://127.0.0.1:7890"

    payload = b"hello-prometheus-archive"
    import hashlib

    sha = hashlib.sha256(payload).hexdigest()
    observed_tqdm = {}

    class FakeTqdm:
        def __init__(self, **kwargs):
            observed_tqdm["init"] = kwargs
            observed_tqdm["updates"] = []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def update(self, n):
            observed_tqdm["updates"].append(n)

    class FakeResponse:
        status = 200
        headers = {"Content-Length": str(len(payload))}

        def __init__(self):
            self._buf = io.BytesIO(payload)

        def read(self, size):
            return self._buf.read(size)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(binaries, "tqdm", FakeTqdm)
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda req, timeout=120: FakeResponse()
    )

    dest = tmp_path / "archive.tar.gz"
    spec = ArchiveSpec("prometheus", "3.13.2", "https://example.test/a.tar.gz", sha)
    _download(spec, dest, attempts=1)

    assert dest.read_bytes() == payload
    assert observed_tqdm["init"]["total"] == len(payload)
    assert sum(observed_tqdm["updates"]) == len(payload)


def test_download_through_socks5_proxy(tmp_path):
    import hashlib
    import http.server
    import struct
    import threading

    from ai_infra_bench.monitor.binaries import _download

    payload = b"socks5-verified-archive-payload"
    sha = hashlib.sha256(payload).hexdigest()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            return

    http_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    http_port = http_srv.server_port
    http_thread = threading.Thread(target=http_srv.serve_forever, daemon=True)
    http_thread.start()

    proxy_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    proxy_sock.bind(("127.0.0.1", 0))
    proxy_sock.listen(4)
    proxy_port = proxy_sock.getsockname()[1]
    saw_connect = []

    def _relay(src: socket.socket, dst: socket.socket):
        try:
            while True:
                data = src.recv(4096)
                if not data:
                    break
                dst.sendall(data)
        except OSError:
            pass
        finally:
            try:
                dst.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    def _serve_socks5():
        while True:
            try:
                client, _ = proxy_sock.accept()
            except OSError:
                break
            ver, nmethods = client.recv(2)
            assert ver == 5
            client.recv(nmethods)
            client.sendall(b"\x05\x00")
            ver, cmd, _, atyp = client.recv(4)
            assert ver == 5 and cmd == 1
            if atyp == 1:
                host = socket.inet_ntoa(client.recv(4))
            elif atyp == 3:
                dlen = client.recv(1)[0]
                host = client.recv(dlen).decode("ascii")
            else:
                raise AssertionError(f"unexpected atyp {atyp}")
            port = struct.unpack("!H", client.recv(2))[0]
            saw_connect.append((host, port))
            upstream = socket.create_connection((host, port), timeout=5)
            client.sendall(b"\x05\x00\x00\x01\x00\x00\x00\x00\x00\x00")
            t1 = threading.Thread(target=_relay, args=(client, upstream), daemon=True)
            t2 = threading.Thread(target=_relay, args=(upstream, client), daemon=True)
            t1.start()
            t2.start()

    proxy_thread = threading.Thread(target=_serve_socks5, daemon=True)
    proxy_thread.start()

    try:
        dest = tmp_path / "proxied.tar.gz"
        spec = ArchiveSpec(
            "prometheus",
            "3.13.2",
            f"http://127.0.0.1:{http_port}/prometheus.tar.gz",
            sha,
        )
        _download(
            spec,
            dest,
            attempts=1,
            proxy=f"socks5h://127.0.0.1:{proxy_port}",
        )
        assert dest.read_bytes() == payload
        assert saw_connect == [("127.0.0.1", http_port)]
    finally:
        proxy_sock.close()
        http_srv.shutdown()
        http_srv.server_close()


def test_registry_server_stop_releases_port_promptly_with_active_sse(tmp_path):
    import time

    from ai_infra_bench.monitor.runner import EventBroker

    broker = EventBroker()
    full_q = broker.subscribe()
    for i in range(full_q.maxsize):
        broker.publish("tick", {"i": i})
    broker.close_all()
    # Even when full, close_all delivers the None sentinel and closes future subscriptions.
    items = []
    while not full_q.empty():
        items.append(full_q.get_nowait())
    assert items[-1] is None
    assert broker.subscribe().get_nowait() is None

    layout = create_runtime_layout(tmp_path / "runtime")
    registry = TargetRegistry(
        targets=[],
        config_path=layout.prometheus_config,
        scrape_interval="5s",
        metrics_path="/metrics",
        prometheus_url="http://127.0.0.1:19090",
        sd_file_path=layout.targets_sd_path,
    )
    server = RegistryServer(registry, "127.0.0.1", 0)
    server.start()
    sse_resp = None
    try:
        sse_url = f"http://127.0.0.1:{server.port}/api/events"
        sse_resp = _opener_for_url(sse_url).open(sse_url, timeout=5)
        assert sse_resp.readline().startswith(b": connected")
        port = server.port
        t0 = time.monotonic()
        server.stop()
        elapsed = time.monotonic() - t0
        assert elapsed < 1.5
        # Port must pass preflight and be re-bindable immediately after stop()
        # (both with an open SSE client and after closing it into TIME_WAIT).
        ensure_port_available("127.0.0.1", port, "Registry")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", port))
        sse_resp.close()
        sse_resp = None
        ensure_port_available("127.0.0.1", port, "Registry")
    finally:
        if sse_resp is not None:
            sse_resp.close()
        server.stop()


def test_ensure_port_available_allows_time_wait_after_http_stop(tmp_path):
    layout = create_runtime_layout(tmp_path / "runtime")
    registry = TargetRegistry(
        targets=[],
        config_path=layout.prometheus_config,
        scrape_interval="5s",
        metrics_path="/metrics",
        prometheus_url="http://127.0.0.1:19090",
        sd_file_path=layout.targets_sd_path,
    )
    server = RegistryServer(registry, "127.0.0.1", 0)
    server.start()
    restarted = None
    try:
        port = server.port
        url = f"http://127.0.0.1:{port}/api/targets"
        with _opener_for_url(url).open(url, timeout=5) as resp:
            assert resp.status == 200
            resp.read()
        server.stop()

        # Server-side HTTP/1.0 close places the socket in TIME_WAIT; preflight
        # and restart must succeed immediately without waiting 60s.
        ensure_port_available("127.0.0.1", port, "Registry")
        restarted = RegistryServer(registry, "127.0.0.1", port)
        restarted.start()
        assert restarted.port == port
    finally:
        server.stop()
        if restarted is not None:
            restarted.stop()


def test_sigterm_interrupt_registers_and_restores_term_and_hup():
    import os
    import signal

    from ai_infra_bench.monitor.cli import _sigterm_interrupt

    watched = [
        sig
        for name in ("SIGTERM", "SIGHUP")
        if (sig := getattr(signal, name, None)) is not None
    ]
    assert watched
    originals = {sig: signal.getsignal(sig) for sig in watched}

    for sig in watched:
        with pytest.raises(KeyboardInterrupt):
            with _sigterm_interrupt():
                assert signal.getsignal(sig) is not originals[sig]
                os.kill(os.getpid(), sig)
        for check_sig, orig in originals.items():
            assert signal.getsignal(check_sig) is orig


def test_cli_run_stops_stack_when_registry_stop_interrupted(tmp_path, monkeypatch):
    from ai_infra_bench.monitor import cli
    from ai_infra_bench.monitor.process import MonitoringStack

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        free_port = probe.getsockname()[1]

    orig_registry_stop = RegistryServer.stop
    orig_stack_stop = MonitoringStack.stop
    stack_stop_calls = []

    def interrupted_registry_stop(self):
        orig_registry_stop(self)
        raise KeyboardInterrupt

    def tracked_stack_stop(self):
        stack_stop_calls.append(self)
        orig_stack_stop(self)

    monkeypatch.setattr(RegistryServer, "stop", interrupted_registry_stop)
    monkeypatch.setattr(MonitoringStack, "stop", tracked_stack_stop)
    monkeypatch.setattr(
        MonitoringStack, "wait", lambda self: (_ for _ in ()).throw(KeyboardInterrupt())
    )

    args = cli.parse_args(
        [
            "--no-prometheus",
            "--headless",
            "--runtime-dir",
            str(tmp_path / "runtime"),
            "--registry-port",
            str(free_port),
        ]
    )
    with pytest.raises(KeyboardInterrupt):
        cli.run(args)

    assert len(stack_stop_calls) == 1
