import hashlib
import http.client
import logging
import os
import platform
import shutil
import socket
import stat
import struct
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

logger = logging.getLogger(__name__)
_DEFAULT_URLOPEN = urllib.request.urlopen


class BinaryError(RuntimeError):
    """Raised when a monitoring service binary cannot be resolved."""


@dataclass(frozen=True)
class ArchiveSpec:
    product: str
    version: str
    url: str
    sha256: str


@dataclass(frozen=True)
class ResolvedBinary:
    product: str
    executable: Path
    home_path: Path | None = None


PROMETHEUS_VERSION = "3.13.2"
GRAFANA_VERSION = "13.1.3"


_PROMETHEUS_SHA256 = {
    (
        "darwin",
        "amd64",
    ): "e57095aed0b69e10edaee28b92718d4a65f46d466bf93aeda54075e901d15c2a",
    (
        "darwin",
        "arm64",
    ): "f68ca4f1dbedd6366bbfdd8ac5d2c0b7ba1f273474acc8d38eb33202fbeec7a4",
    (
        "linux",
        "amd64",
    ): "0e8c4d46101bd025ea8265e377d2caabc57f488fc1be1c367f37db69ea41be6f",
    (
        "linux",
        "arm64",
    ): "7cecb17a6f41d59814e1a0581a1f81f79051ad5973d1ecf39e23a9f747d6572a",
}


_GRAFANA_PACKAGES = {
    ("darwin", "amd64"): (
        "https://dl.grafana.com/grafana/release/13.1.3/"
        "grafana_13.1.3_31135815010_darwin_amd64.tar.gz",
        "abdb13038f8604c8fbb3d355e728ea217d4f67b41baf3e66369cff2f758179ca",
    ),
    ("darwin", "arm64"): (
        "https://dl.grafana.com/grafana/release/13.1.3/"
        "grafana_13.1.3_31135815010_darwin_arm64.tar.gz",
        "cbd4fc856fa5817a7fbc141d1e11cb1d79ca21cea15294cd32d9c82a666d382a",
    ),
    ("linux", "amd64"): (
        "https://dl.grafana.com/grafana/release/13.1.3/"
        "grafana_13.1.3_31135815010_linux_amd64.tar.gz",
        "e0fd22aa63901ebc961ee64195da60eef8624a831683ca10b26c7b068082e92b",
    ),
    ("linux", "arm64"): (
        "https://dl.grafana.com/grafana/release/13.1.3/"
        "grafana_13.1.3_31135815010_linux_arm64.tar.gz",
        "83eef49ccc6529da5ef3ffd2bc76dadfa66cca9a9684278bf858346cf2271b5d",
    ),
}


def _platform_key() -> tuple[str, str]:
    os_name = platform.system().lower()
    machine = platform.machine().lower()
    os_key = {"linux": "linux", "darwin": "darwin"}.get(os_name)
    arch_key = {
        "x86_64": "amd64",
        "amd64": "amd64",
        "aarch64": "arm64",
        "arm64": "arm64",
    }.get(machine)
    if not os_key or not arch_key:
        raise BinaryError(
            f"automatic downloads do not support {os_name}/{machine}; "
            "install Prometheus and Grafana and use --runtime system"
        )
    return os_key, arch_key


def archive_spec(product: str) -> ArchiveSpec:
    key = _platform_key()
    if product == "prometheus":
        archive_name = f"prometheus-{PROMETHEUS_VERSION}.{key[0]}-{key[1]}.tar.gz"
        return ArchiveSpec(
            product=product,
            version=PROMETHEUS_VERSION,
            url=(
                "https://github.com/prometheus/prometheus/releases/download/"
                f"v{PROMETHEUS_VERSION}/{archive_name}"
            ),
            sha256=_PROMETHEUS_SHA256[key],
        )
    if product == "grafana":
        url, sha256 = _GRAFANA_PACKAGES[key]
        return ArchiveSpec(product, GRAFANA_VERSION, url, sha256)
    raise BinaryError(f"unknown monitoring product: {product}")


def _grafana_home(executable: Path) -> Path | None:
    candidates = []
    configured = os.environ.get("GF_PATHS_HOME")
    if configured:
        candidates.append(Path(configured))
    candidates.extend(
        [
            executable.parent.parent,
            Path("/usr/share/grafana"),
            Path("/usr/local/share/grafana"),
        ]
    )
    for candidate in candidates:
        if (candidate / "conf" / "defaults.ini").is_file():
            return candidate.resolve()
    return None


def _resolve_explicit(product: str, executable: Path, home_path: Path | None = None):
    executable = executable.expanduser().resolve()
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise BinaryError(f"{product} executable is not runnable: {executable}")
    if product == "grafana":
        resolved_home = (
            home_path.expanduser().resolve() if home_path else _grafana_home(executable)
        )
        if (
            resolved_home is None
            or not (resolved_home / "conf" / "defaults.ini").is_file()
        ):
            raise BinaryError(
                "could not locate Grafana home (conf/defaults.ini); pass --grafana-home"
            )
        return ResolvedBinary(product, executable, resolved_home)
    return ResolvedBinary(product, executable)


def find_system_binary(
    product: str,
    explicit: Path | None = None,
    grafana_home: Path | None = None,
) -> ResolvedBinary | None:
    if explicit is not None:
        return _resolve_explicit(product, explicit, grafana_home)

    names = ["prometheus"] if product == "prometheus" else ["grafana", "grafana-server"]
    for name in names:
        found = shutil.which(name)
        if not found:
            continue
        executable = Path(found).resolve()
        if product == "grafana":
            home = (
                grafana_home.expanduser().resolve()
                if grafana_home
                else _grafana_home(executable)
            )
            if home is None:
                continue
            return ResolvedBinary(product, executable, home)
        return ResolvedBinary(product, executable)
    return None


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


_SUPPORTED_PROXY_SCHEMES = {"http", "https", "socks5", "socks5h"}


def _normalize_proxy_url(proxy: str | None) -> str | None:
    if proxy is None:
        return None
    cleaned = proxy.strip()
    if not cleaned:
        return None
    if "://" not in cleaned:
        cleaned = f"http://{cleaned}"
    parsed = urllib.parse.urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in _SUPPORTED_PROXY_SCHEMES or not parsed.hostname:
        raise BinaryError(
            f"unsupported proxy URL {proxy!r}; expected http://, https://, socks5://, or socks5h://"
        )
    return cleaned


def _redact_proxy_url(proxy_url: str) -> str:
    parsed = urllib.parse.urlsplit(proxy_url)
    if parsed.password is None:
        return proxy_url
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{parsed.username}:***@{host}"
    if parsed.port is not None:
        netloc = f"{netloc}:{parsed.port}"
    return urllib.parse.urlunsplit(
        (parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment)
    )


def _resolve_proxy(url: str, proxy: str | None = None) -> tuple[str | None, bool]:
    explicit = _normalize_proxy_url(proxy) or _normalize_proxy_url(
        os.environ.get("AIB_MONITOR_PROXY")
    )
    if explicit is not None:
        return explicit, True

    parsed_target = urllib.parse.urlsplit(url)
    target_host = parsed_target.hostname or ""
    if target_host and urllib.request.proxy_bypass(target_host):
        return None, False

    proxies = urllib.request.getproxies()
    scheme = parsed_target.scheme.lower()
    env_proxy = proxies.get(scheme) or proxies.get("all")
    if not env_proxy:
        env_proxy = os.environ.get("ALL_PROXY") or os.environ.get("all_proxy")
        from_all_proxy = bool(env_proxy)
    else:
        from_all_proxy = False
    normalized = _normalize_proxy_url(env_proxy)
    if normalized is None:
        return None, False
    proxy_scheme = urllib.parse.urlsplit(normalized).scheme.lower()
    use_custom_opener = from_all_proxy or proxy_scheme in {"socks5", "socks5h"}
    return normalized, use_custom_opener


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    chunks: list[bytes] = []
    remaining = count
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise OSError("SOCKS5 proxy closed connection unexpectedly")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _socks5_connect(
    proxy_url: str,
    target_host: str,
    target_port: int,
    timeout: float | None = None,
    source_address: tuple[str, int] | None = None,
) -> socket.socket:
    parsed = urllib.parse.urlsplit(proxy_url)
    scheme = parsed.scheme.lower()
    proxy_host = parsed.hostname
    if not proxy_host:
        raise BinaryError(f"invalid SOCKS5 proxy URL: {proxy_url}")
    proxy_port = parsed.port or 1080
    username = (
        urllib.parse.unquote(parsed.username) if parsed.username is not None else None
    )
    password = (
        urllib.parse.unquote(parsed.password) if parsed.password is not None else None
    )

    sock = socket.create_connection(
        (proxy_host, proxy_port),
        timeout=timeout,
        source_address=source_address,
    )
    try:
        if username is not None and password is not None:
            sock.sendall(b"\x05\x02\x00\x02")
        else:
            sock.sendall(b"\x05\x01\x00")
        ver, method = _recv_exact(sock, 2)
        if ver != 5:
            raise OSError(f"unexpected SOCKS version from proxy: {ver}")
        if method == 0x02:
            if username is None or password is None:
                raise OSError("SOCKS5 proxy requires username/password authentication")
            u_bytes = username.encode("utf-8")
            p_bytes = password.encode("utf-8")
            if len(u_bytes) > 255 or len(p_bytes) > 255:
                raise OSError("SOCKS5 username/password exceeds 255 bytes")
            sock.sendall(
                b"\x01"
                + bytes([len(u_bytes)])
                + u_bytes
                + bytes([len(p_bytes)])
                + p_bytes
            )
            auth_ver, auth_status = _recv_exact(sock, 2)
            if auth_ver != 1 or auth_status != 0:
                raise OSError("SOCKS5 username/password authentication failed")
        elif method != 0x00:
            raise OSError(f"SOCKS5 proxy rejected authentication method: {method:#x}")

        addr_payload: bytes | None = None
        for family, atyp in ((socket.AF_INET, b"\x01"), (socket.AF_INET6, b"\x04")):
            try:
                addr_payload = atyp + socket.inet_pton(family, target_host)
                break
            except OSError:
                continue

        if addr_payload is None and scheme == "socks5":
            try:
                infos = socket.getaddrinfo(
                    target_host, target_port, type=socket.SOCK_STREAM
                )
                for family, _, _, _, sockaddr in infos:
                    if family == socket.AF_INET:
                        addr_payload = b"\x01" + socket.inet_pton(
                            socket.AF_INET, sockaddr[0]
                        )
                        break
                    if family == socket.AF_INET6:
                        addr_payload = b"\x04" + socket.inet_pton(
                            socket.AF_INET6, sockaddr[0]
                        )
                        break
            except OSError:
                addr_payload = None

        if addr_payload is None:
            host_bytes = target_host.encode("idna")
            if len(host_bytes) > 255:
                raise OSError(f"hostname too long for SOCKS5: {target_host}")
            addr_payload = b"\x03" + bytes([len(host_bytes)]) + host_bytes

        sock.sendall(b"\x05\x01\x00" + addr_payload + struct.pack("!H", target_port))
        reply = _recv_exact(sock, 4)
        if reply[0] != 5:
            raise OSError(f"unexpected SOCKS5 reply version: {reply[0]}")
        if reply[1] != 0:
            raise OSError(f"SOCKS5 CONNECT failed with code {reply[1]:#x}")
        atyp = reply[3]
        if atyp == 1:
            _recv_exact(sock, 6)
        elif atyp == 4:
            _recv_exact(sock, 18)
        elif atyp == 3:
            domain_len = _recv_exact(sock, 1)[0]
            _recv_exact(sock, domain_len + 2)
        else:
            raise OSError(f"unexpected SOCKS5 ATYP in reply: {atyp:#x}")
        return sock
    except Exception:
        sock.close()
        raise


def _build_socks5_opener(proxy_url: str) -> urllib.request.OpenerDirector:
    class _Socks5HTTPConnection(http.client.HTTPConnection):
        def connect(self) -> None:
            self.sock = _socks5_connect(
                proxy_url,
                self.host,
                self.port,
                timeout=self.timeout,
                source_address=self.source_address,
            )

    class _Socks5HTTPSConnection(http.client.HTTPSConnection):
        def connect(self) -> None:
            target_host = self._tunnel_host or self.host
            target_port = self._tunnel_port or self.port
            sock = _socks5_connect(
                proxy_url,
                target_host,
                target_port,
                timeout=self.timeout,
                source_address=self.source_address,
            )
            server_hostname = self._tunnel_host if self._tunnel_host else self.host
            self.sock = self._context.wrap_socket(sock, server_hostname=server_hostname)

    class _Socks5HTTPHandler(urllib.request.HTTPHandler):
        def http_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
            return self.do_open(_Socks5HTTPConnection, req)

    class _Socks5HTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
            return self.do_open(_Socks5HTTPSConnection, req, context=self._context)

    return urllib.request.build_opener(_Socks5HTTPHandler(), _Socks5HTTPSHandler())


def _open_request(
    request: urllib.request.Request,
    timeout: float,
    proxy: str | None = None,
):
    if proxy is None and urllib.request.urlopen is not _DEFAULT_URLOPEN:
        return urllib.request.urlopen(request, timeout=timeout)

    resolved_proxy, use_custom_opener = _resolve_proxy(request.full_url, proxy)
    if resolved_proxy is None or not use_custom_opener:
        return urllib.request.urlopen(request, timeout=timeout)

    scheme = urllib.parse.urlsplit(resolved_proxy).scheme.lower()
    if scheme in {"socks5", "socks5h"}:
        return _build_socks5_opener(resolved_proxy).open(request, timeout=timeout)
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": resolved_proxy, "https": resolved_proxy})
    )
    return opener.open(request, timeout=timeout)


def _parse_total_bytes(headers: object, downloaded: int, status: int) -> int | None:
    if headers is None or not hasattr(headers, "get"):
        return None
    if status == 206:
        content_range = headers.get("Content-Range")
        if isinstance(content_range, str) and "/" in content_range:
            total_part = content_range.rsplit("/", 1)[-1].strip()
            if total_part.isdigit():
                return int(total_part)
    content_length = headers.get("Content-Length")
    if isinstance(content_length, str) and content_length.strip().isdigit():
        length = int(content_length.strip())
        return downloaded + length if status == 206 else length
    return None


def _download(
    spec: ArchiveSpec,
    destination: Path,
    attempts: int = 3,
    proxy: str | None = None,
) -> None:
    resolved_proxy, _ = _resolve_proxy(spec.url, proxy)
    if resolved_proxy:
        logger.info(
            "Downloading %s %s from %s (via proxy %s)",
            spec.product,
            spec.version,
            spec.url,
            _redact_proxy_url(resolved_proxy),
        )
    else:
        logger.info("Downloading %s %s from %s", spec.product, spec.version, spec.url)
    last_error: Exception | None = None

    for attempt in range(1, attempts + 1):
        downloaded = destination.stat().st_size if destination.exists() else 0
        if downloaded and _file_sha256(destination) == spec.sha256:
            return
        headers = {"User-Agent": "ai-infra-bench-monitoring"}
        if downloaded:
            headers["Range"] = f"bytes={downloaded}-"
            logger.info(
                "Resuming %s download at %.0f MiB (attempt %d/%d)",
                spec.product,
                downloaded / 1024 / 1024,
                attempt,
                attempts,
            )
        request = urllib.request.Request(spec.url, headers=headers)

        try:
            with _open_request(request, timeout=120, proxy=proxy) as response:
                status = (
                    response.status
                    if hasattr(response, "status")
                    else response.getcode()
                )
                append = downloaded > 0 and status == 206
                if not append:
                    downloaded = 0
                total_bytes = _parse_total_bytes(
                    getattr(response, "headers", None), downloaded, status
                )
                mode = "ab" if append else "wb"
                is_tty = sys.stderr.isatty()
                with (
                    destination.open(mode) as output,
                    tqdm(
                        total=total_bytes,
                        initial=downloaded,
                        unit="B",
                        unit_scale=True,
                        unit_divisor=1024,
                        desc=f"{spec.product} {spec.version}",
                        mininterval=0.2 if is_tty else 5.0,
                        leave=True,
                    ) as progress,
                ):
                    while True:
                        chunk = response.read(256 * 1024)
                        if not chunk:
                            break
                        downloaded += len(chunk)
                        if downloaded > 1024 * 1024 * 1024:
                            raise BinaryError(f"{spec.product} download exceeded 1 GiB")
                        output.write(chunk)
                        progress.update(len(chunk))

            actual = _file_sha256(destination)
            if actual == spec.sha256:
                return
            last_error = BinaryError(
                f"SHA256 mismatch for {spec.product}: expected {spec.sha256}, got {actual}"
            )
            destination.unlink(missing_ok=True)
        except BinaryError:
            raise
        except (
            OSError,
            TimeoutError,
            urllib.error.URLError,
            http.client.HTTPException,
        ) as error:
            last_error = error

        if attempt < attempts:
            logger.warning(
                "%s download failed on attempt %d/%d: %s",
                spec.product,
                attempt,
                attempts,
                last_error,
            )
            time.sleep(attempt)

    raise BinaryError(
        f"failed to download {spec.product} after {attempts} attempts: {last_error}"
    ) from last_error


def _validate_archive(archive: tarfile.TarFile, destination: Path) -> None:
    root = destination.resolve()
    for member in archive.getmembers():
        target = (destination / member.name).resolve()
        if root != target and root not in target.parents:
            raise BinaryError(f"unsafe path in {archive.name}: {member.name}")
        if member.issym() or member.islnk():
            link_target = (target.parent / member.linkname).resolve()
            if root != link_target and root not in link_target.parents:
                raise BinaryError(f"unsafe link in {archive.name}: {member.name}")


def _find_executable(product: str, root: Path) -> Path:
    names = ["prometheus"] if product == "prometheus" else ["grafana", "grafana-server"]
    matches = [path for name in names for path in root.rglob(name) if path.is_file()]
    if not matches:
        raise BinaryError(f"{product} archive did not contain an executable")
    matches.sort(key=lambda path: ("/bin/" not in path.as_posix(), len(path.parts)))
    executable = matches[0]
    executable.chmod(executable.stat().st_mode | stat.S_IXUSR)
    return executable


def download_binary(
    product: str,
    cache_dir: Path,
    proxy: str | None = None,
) -> ResolvedBinary:
    spec = archive_spec(product)
    os_key, arch_key = _platform_key()
    install_dir = cache_dir.expanduser().resolve() / (
        f"{product}-{spec.version}-{os_key}-{arch_key}"
    )
    if install_dir.is_dir():
        try:
            executable = _find_executable(product, install_dir)
            home = executable.parent.parent if product == "grafana" else None
            if product != "grafana" or (home / "conf" / "defaults.ini").is_file():
                return ResolvedBinary(product, executable, home)
        except BinaryError:
            shutil.rmtree(install_dir)

    install_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{product}-", dir=install_dir.parent
    ) as temporary_dir:
        temporary = Path(temporary_dir)
        archive_path = temporary / "download.tar.gz"
        extracted = temporary / "extracted"
        extracted.mkdir()
        _download(spec, archive_path, proxy=proxy)
        try:
            with tarfile.open(archive_path, "r:gz") as archive:
                _validate_archive(archive, extracted)
                archive.extractall(extracted)
        except (OSError, tarfile.TarError) as error:
            raise BinaryError(f"failed to extract {product}: {error}") from error

        try:
            extracted.rename(install_dir)
        except FileExistsError:
            # Another concurrent invocation completed the same cache entry.
            pass

    executable = _find_executable(product, install_dir)
    home = executable.parent.parent if product == "grafana" else None
    if product == "grafana" and not (home / "conf" / "defaults.ini").is_file():
        raise BinaryError(f"downloaded Grafana home is invalid: {home}")
    return ResolvedBinary(product, executable, home)


def resolve_binary(
    product: str,
    runtime: str,
    cache_dir: Path,
    explicit: Path | None = None,
    grafana_home: Path | None = None,
    proxy: str | None = None,
) -> ResolvedBinary:
    if runtime != "download":
        found = find_system_binary(product, explicit, grafana_home)
        if found is not None:
            logger.info("Using system %s: %s", product, found.executable)
            return found
        if runtime == "system":
            raise BinaryError(
                f"{product} was not found; install it, pass --{product}-bin, "
                "or use --runtime auto"
            )
    if explicit is not None:
        return _resolve_explicit(product, explicit, grafana_home)
    return download_binary(product, cache_dir, proxy=proxy)
