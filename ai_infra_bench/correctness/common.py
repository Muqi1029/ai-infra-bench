"""Shared CLI, HTTP, and terminal formatting helpers for correctness inspection."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from typing import Any, Mapping, Optional, Sequence, Union

logger = logging.getLogger(__name__)

DEFAULT_PROMPT = "Hello, ai-infra-bench! I am Muqi Li, who are you?"


def nonnegative_float(value: str) -> float:
    number = float(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return number


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def should_use_color(no_color: bool) -> bool:
    return not no_color and sys.stdout.isatty() and "NO_COLOR" not in os.environ


def style(text: str, code: str, use_color: bool) -> str:
    return f"\033[{code}m{text}\033[0m" if use_color else text


def status_badge(passed: bool, use_color: bool) -> str:
    return (
        style("✓ PASS", "32;1", use_color)
        if passed
        else style("✗ FAIL", "31;1", use_color)
    )


def print_section(title: str, use_color: bool) -> None:
    print(f"\n{style(title, '36;1', use_color)}\n{'-' * len(title)}")


def read_prompt_arg(prompt: Optional[str], default: str = DEFAULT_PROMPT) -> str:
    if prompt is None:
        return default
    return sys.stdin.read() if prompt == "-" else prompt


def _auth_headers(
    api_key: Optional[str],
    extra_headers: Optional[Mapping[str, str]] = None,
) -> Optional[dict[str, str]]:
    if not api_key and not extra_headers:
        return None
    from ai_infra_bench.utils.client import build_request_headers

    return build_request_headers(api_key, extra_headers)


async def discover_model(
    session: Any,
    base_url: str,
    api_key: Optional[str] = None,
    extra_headers: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Best-effort probe of ``GET /v1/models`` returning the first served model ID."""
    url = f"{base_url.rstrip('/')}/v1/models"
    try:
        hdrs = _auth_headers(api_key, extra_headers)
        req_kwargs: dict[str, Any] = {"headers": hdrs} if hdrs else {}
        async with session.get(url, **req_kwargs) as response:
            if response.status != 200:
                return None
            body = json.loads(await response.text())
    except Exception as exc:
        logger.debug("Model discovery skipped for %s: %s", base_url, exc)
        return None
    data = body.get("data") if isinstance(body, Mapping) else None
    if isinstance(data, list) and data and isinstance(data[0], Mapping):
        model_id = data[0].get("id")
        if isinstance(model_id, str) and model_id:
            return model_id
    return None


async def try_flush_cache(
    base_url: str,
    api_key: Optional[str] = "EMPTY",
    extra_headers: Optional[Mapping[str, str]] = None,
) -> tuple[bool, str]:
    """Best-effort KV/prefix cache flush supporting SGLang and vLLM endpoints."""
    from ai_infra_bench.utils.client import _create_bench_client_session

    session = _create_bench_client_session(
        max_concurrency=1, api_key=api_key, extra_headers=extra_headers
    )
    last_reason = "no flush endpoint responded"
    async with session:
        for path in ("/flush_cache", "/reset_prefix_cache"):
            url = f"{base_url.rstrip('/')}{path}"
            try:
                async with session.post(url) as response:
                    if response.status == 200:
                        return True, path
                    last_reason = f"{path} returned HTTP {response.status}"
            except Exception as exc:
                last_reason = f"{path} failed: {exc}"
    return False, last_reason


async def _request_completion(
    session: Any,
    base_url: str,
    payload: Mapping[str, Any],
    endpoint: str = "/v1/chat/completions",
    api_key: Optional[str] = None,
    extra_headers: Optional[Mapping[str, str]] = None,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/{endpoint.lstrip('/')}"
    kwargs: dict[str, Any] = {"json": dict(payload)}
    if api_key is not None:
        hdrs = _auth_headers(api_key, extra_headers)
        if hdrs:
            kwargs["headers"] = hdrs
    async with session.post(url, **kwargs) as response:
        raw_body = await response.text()
        try:
            body = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"{base_url} returned invalid JSON (HTTP {response.status}): "
                f"{raw_body[:300]!r}"
            ) from exc
        if response.status != 200:
            raise RuntimeError(
                f"{base_url} returned HTTP {response.status}: "
                f"{json.dumps(body, ensure_ascii=False)[:500]}"
            )
        logger.debug("Response from %s:\n%s", base_url, json.dumps(body, indent=2))
        return body


async def fetch_completions(
    base_urls: Sequence[str],
    payload: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
    api_key: Union[str, Sequence[str]] = "EMPTY",
    endpoint: str = "/v1/chat/completions",
    *,
    auto_discover_model: bool = False,
    extra_headers: Optional[Mapping[str, str]] = None,
) -> list[dict[str, Any]]:
    from ai_infra_bench.utils.client import _create_bench_client_session

    count = len(base_urls)
    if isinstance(payload, Mapping):
        payloads: list[dict[str, Any]] = [dict(payload) for _ in range(count)]
    else:
        if len(payload) != count:
            raise ValueError(
                f"Expected {count} payloads to match base_urls, got {len(payload)}"
            )
        payloads = [dict(item) for item in payload]

    if isinstance(api_key, str):
        api_keys: list[str] = [api_key] * count
        session_key: Optional[str] = api_key
        per_request_keys: list[Optional[str]] = [None] * count
    else:
        if len(api_key) != count:
            raise ValueError(
                f"Expected {count} api_keys to match base_urls, got {len(api_key)}"
            )
        api_keys = list(api_key)
        session_key = None
        per_request_keys = list(api_keys)

    session = _create_bench_client_session(
        max_concurrency=max(1, count),
        api_key=session_key,
        extra_headers=extra_headers,
    )
    async with session:
        if auto_discover_model:
            missing_targets = {
                (base_url, key)
                for base_url, item, key in zip(base_urls, payloads, api_keys)
                if not item.get("model")
            }
            if missing_targets:
                discovered_list = await asyncio.gather(
                    *(
                        discover_model(session, url, key, extra_headers=extra_headers)
                        for url, key in missing_targets
                    )
                )
                discovered = dict(zip(missing_targets, discovered_list))
                for base_url, item, key in zip(base_urls, payloads, api_keys):
                    if not item.get("model") and (
                        model_id := discovered.get((base_url, key))
                    ):
                        item["model"] = model_id

        requests = [
            _request_completion(
                session,
                base_url,
                item,
                endpoint=endpoint,
                api_key=req_key,
                extra_headers=extra_headers,
            )
            for base_url, item, req_key in zip(base_urls, payloads, per_request_keys)
        ]
        return await asyncio.gather(*requests)


async def fetch_chat_completions(
    base_urls: Sequence[str],
    payload: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
    api_key: Union[str, Sequence[str]] = "EMPTY",
    *,
    auto_discover_model: bool = False,
    extra_headers: Optional[Mapping[str, str]] = None,
) -> list[dict[str, Any]]:
    return await fetch_completions(
        base_urls,
        payload,
        api_key=api_key,
        endpoint="/v1/chat/completions",
        auto_discover_model=auto_discover_model,
        extra_headers=extra_headers,
    )
