from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:
    import aiohttp

BENCH_AIOHTTP_TIMEOUT_SECONDS = 6 * 60 * 60  # 6 hours
BENCH_AIOHTTP_READ_BUFSIZE_BYTES = 10 * 1024**2  # 10 MB


def build_request_headers(
    api_key: str | None = "EMPTY",
    extra_headers: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Merge explicit HTTP headers with fallback ``Authorization: Bearer <api_key>``.

    Caller-supplied ``Authorization`` (matched case-insensitively) takes precedence
    over the fallback bearer header so custom gateway tokens are not overwritten.
    """
    headers: dict[str, str] = {}
    has_auth = False
    if extra_headers:
        existing_ci: dict[str, str] = {}
        for raw_k, raw_v in extra_headers.items():
            k = str(raw_k).strip()
            v = str(raw_v)
            if not k or "\r" in k or "\n" in k or "\r" in v or "\n" in v:
                raise ValueError(f"Invalid HTTP header name or value for {raw_k!r}")
            lower_k = k.lower()
            if lower_k in existing_ci:
                headers.pop(existing_ci[lower_k], None)
            existing_ci[lower_k] = k
            headers[k] = v
            if lower_k == "authorization":
                has_auth = True
    if api_key and not has_auth:
        if "\r" in api_key or "\n" in api_key:
            raise ValueError("Invalid api_key containing newline characters")
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _create_bench_client_session(
    max_concurrency: int | None = 32,
    api_key: str | None = "EMPTY",
    request_timeout: float = BENCH_AIOHTTP_TIMEOUT_SECONDS,
    extra_headers: Mapping[str, str] | None = None,
) -> aiohttp.ClientSession:
    import aiohttp

    # In open-loop QPS mode (max_concurrency=None), pass 0 to disable aiohttp's
    # default 100-connection ceiling so arrivals are never client-throttled.
    conn_limit = 0 if max_concurrency is None else max_concurrency
    aiohttp_timeout = aiohttp.ClientTimeout(total=request_timeout)
    connector_kwargs = {
        "limit": conn_limit,
        "limit_per_host": conn_limit,
        # Expire pooled connections before SGLang's default 5s idle timeout.
        # Large payload preparation can block the loop from observing a peer's
        # close; aiohttp also checks this age synchronously before reuse.
        "keepalive_timeout": 1.0,
    }
    if sys.version_info < (3, 12, 7):
        connector_kwargs["enable_cleanup_closed"] = True
    connector = aiohttp.TCPConnector(**connector_kwargs)
    headers = build_request_headers(api_key, extra_headers)
    return aiohttp.ClientSession(
        timeout=aiohttp_timeout,
        read_bufsize=BENCH_AIOHTTP_READ_BUFSIZE_BYTES,
        connector=connector,
        headers=headers,
    )
