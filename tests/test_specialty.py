"""Comprehensive unit and integration tests for Task A02 (Built-in Engine Specialty Suite)."""

from __future__ import annotations

import ast
import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import pytest

from ai_infra_bench.badcase import (
    execute_badcases,
    load_badcase_file,
    validate_badcase_spec,
)
from ai_infra_bench.correctness.eval_dataset.constrained_decoding import (
    check_answer,
    check_function,
)
from ai_infra_bench.specialty import (
    A04_COMPATIBLE_GROUPS,
    DEFAULT_BOUNDARY_THRESHOLDS,
    ISOLATED_ONLY_GROUPS,
    SPECIALTY_GROUPS,
    SpecialtyRunConfig,
    compute_specialty_exit_code,
    execute_specialty_suite,
    export_badcases_yaml,
    generate_long_context_boundary_cases,
    generate_specialty_cases,
    resolve_groups,
    to_badcase_suite_dict,
)
from ai_infra_bench.specialty.cli import main as specialty_cli_main


class _SpecialtyMockServer:
    """Thread-safe local mock HTTP server supporting GET/POST and SSE streaming."""

    def __init__(
        self,
        post_handler: Callable[[str, dict[str, Any]], tuple[int, Any]],
        get_handler: Callable[[str], tuple[int, Any, str]] | None = None,
    ) -> None:
        self.post_handler = post_handler
        self.get_handler = get_handler
        self.requests: list[tuple[str, str, dict[str, Any] | None]] = []
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "_SpecialtyMockServer":
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                with parent._lock:
                    parent.requests.append(("GET", self.path, None))
                if parent.get_handler is None:
                    if self.path == "/v1/models":
                        body = json.dumps({"data": [{"id": "mock-model"}]}).encode(
                            "utf-8"
                        )
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                status, resp_body, ctype = parent.get_handler(self.path)
                payload = (
                    resp_body.encode("utf-8")
                    if isinstance(resp_body, str)
                    else json.dumps(resp_body, ensure_ascii=False).encode("utf-8")
                )
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length).decode("utf-8") if length else "{}"
                body = json.loads(raw) if raw else {}
                with parent._lock:
                    parent.requests.append(("POST", self.path, body))
                status, resp = parent.post_handler(self.path, body)
                if isinstance(resp, list):
                    self.send_response(status)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    try:
                        for item in resp:
                            if isinstance(item, tuple) and item[0] == "SLEEP":
                                time.sleep(float(item[1]))
                                continue
                            self.wfile.write((str(item) + "\n").encode("utf-8"))
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                else:
                    payload = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address
        return f"http://{host}:{port}"


def _make_chat_logprobs_resp(
    content: str,
    *,
    token_lp: float = -0.1,
    cached_tokens: int | None = None,
    batch_size: int | None = None,
    prompt_tokens: int | None = None,
    finish_reason: str = "stop",
) -> dict[str, Any]:
    tokens = content.split() or [content or "ok"]
    lp_items = [
        {
            "token": tok,
            "logprob": token_lp,
            "top_logprobs": [{"token": tok, "logprob": token_lp}],
        }
        for tok in tokens
    ]
    usage: dict[str, Any] = {
        "prompt_tokens": prompt_tokens if prompt_tokens is not None else 32,
        "completion_tokens": len(tokens),
        "total_tokens": (prompt_tokens if prompt_tokens is not None else 32)
        + len(tokens),
    }
    if cached_tokens is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    resp: dict[str, Any] = {
        "id": "chatcmpl-mock",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
                "logprobs": {"content": lp_items},
            }
        ],
        "usage": usage,
    }
    if batch_size is not None:
        resp["meta_info"] = {"batch_size": batch_size}
    return resp


def _whitespace_tokenize(body: dict[str, Any]) -> list[int]:
    if isinstance(body.get("prompt"), str):
        words = body["prompt"].split()
        return [1000 + (abs(hash(w)) % 5000) for w in words]
    if isinstance(body.get("messages"), list):
        # Deterministic chat template overhead of 4 tokens per message + words
        toks: list[int] = []
        for msg in body["messages"]:
            toks.extend([1, 2, 3, 4])
            content = str(msg.get("content") or "")
            toks.extend(1000 + (abs(hash(w)) % 5000) for w in content.split())
        return toks
    return []


# ---------------------------------------------------------------------------
# 1. Python 3.10 AST Compatibility & Constrained Decoding Regression
# ---------------------------------------------------------------------------


def test_python_310_ast_parse_and_no_nested_same_quote_fstrings() -> None:
    root = Path(__file__).resolve().parents[1]
    targets = [
        root
        / "ai_infra_bench"
        / "correctness"
        / "eval_dataset"
        / "constrained_decoding.py",
        *sorted((root / "ai_infra_bench" / "specialty").glob("*.py")),
    ]
    assert len(targets) >= 5
    for path in targets:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path), feature_version=(3, 10))
        assert tree is not None

    # Verify constrained_decoding.py fixed lines behave identically on malformed JSON
    assert check_function({"name": "select_name", "arguments": "{bad-json"}) is False
    assert (
        check_answer(
            {
                "choices": [
                    {"message": {"content": "{bad-json", "reasoning_content": None}}
                ]
            },
            "response_format_json_schema",
            is_thinking=False,
        )
        is False
    )


# ---------------------------------------------------------------------------
# 2. Group Metadata, Isolation Exports & A01 Badcase Conversion
# ---------------------------------------------------------------------------


def test_group_exports_and_a01_badcase_conversion(tmp_path: Path) -> None:
    assert set(A04_COMPATIBLE_GROUPS).isdisjoint(ISOLATED_ONLY_GROUPS)
    assert set(A04_COMPATIBLE_GROUPS) | set(ISOLATED_ONLY_GROUPS) == set(
        SPECIALTY_GROUPS
    )
    assert "cancel_recovery" in ISOLATED_ONLY_GROUPS
    assert "prefix_cache" in ISOLATED_ONLY_GROUPS
    assert "long_context_boundary" in A04_COMPATIBLE_GROUPS
    assert "streaming_thinking_tools" in A04_COMPATIBLE_GROUPS
    assert "tokenizer" in A04_COMPATIBLE_GROUPS

    # Selecting prefix_cache and batch_invariance individually or combined
    assert resolve_groups(["prefix_cache"]) == ("prefix_cache",)
    assert resolve_groups(["batch_invariance"]) == ("batch_invariance",)
    assert resolve_groups(["prefix_cache_batch_invariance"]) == (
        "prefix_cache",
        "batch_invariance",
    )

    cases = generate_specialty_cases(
        ["long_context_boundary", "streaming_thinking_tools"], seed=42
    )
    suite_dict = to_badcase_suite_dict(cases, name="a02-exported")
    validated = validate_badcase_spec(suite_dict)
    assert len(validated.cases) == len(suite_dict["cases"])

    yaml_path = export_badcases_yaml(cases, tmp_path / "exported.yaml")
    reloaded = load_badcase_file(yaml_path)
    assert len(reloaded.cases) == len(validated.cases)

    # Execute exported A01 badcases against a quick mock server
    def _post(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        msgs = body.get("messages") or []
        last_content = str((msgs[-1] if msgs else {}).get("content") or "")
        if "AIB-NEEDLE-" in last_content:
            for tok in last_content.split():
                if tok.startswith("AIB-NEEDLE-"):
                    return 200, _make_chat_logprobs_resp(tok.strip("."))
        return 200, _make_chat_logprobs_resp("OK-128-MINUS1")

    needle_cases = [c for c in cases if c.metadata.get("subtest") == "needle"]
    needle_yaml = export_badcases_yaml(needle_cases, tmp_path / "needles.yaml")
    needle_suite = load_badcase_file(needle_yaml)
    with _SpecialtyMockServer(_post) as srv:
        out = asyncio.run(
            execute_badcases(
                needle_suite,
                base_url=srv.base_url,
                details_dir=tmp_path / "badcase_details",
            )
        )
    assert out["status"] == "ok"
    assert out["passed"] is True


# ---------------------------------------------------------------------------
# 3. Long Context & Boundary Length (128, 256, 4096 N-1/N/N+1)
# ---------------------------------------------------------------------------


def test_long_context_boundary_exact_lengths_and_paths(tmp_path: Path) -> None:
    # A. Exact generator counts for 128, 256, 4096 (prompt & total modes)
    cases_prompt = generate_long_context_boundary_cases(
        thresholds=DEFAULT_BOUNDARY_THRESHOLDS,
        output_budget=16,
        template_overhead_tokens=4,
        boundary_mode="prompt",
        endpoint="/v1/completions",
        use_token_ids=True,
    )
    boundary_cases = [
        c for c in cases_prompt if c.metadata.get("subtest") == "boundary"
    ]
    assert len(boundary_cases) == 9
    expected_lengths = [
        (128, -1, 127),
        (128, 0, 128),
        (128, 1, 129),
        (256, -1, 255),
        (256, 0, 256),
        (256, 1, 257),
        (4096, -1, 4095),
        (4096, 0, 4096),
        (4096, 1, 4097),
    ]
    for case_obj, (thresh, delta, exp_pt) in zip(boundary_cases, expected_lengths):
        assert case_obj.metadata["threshold"] == thresh
        assert case_obj.metadata["delta"] == delta
        assert case_obj.metadata["expected_prompt_tokens"] == exp_pt
        assert len(case_obj.payload["prompt"]) == exp_pt  # type: ignore[index]

    cases_total = generate_long_context_boundary_cases(
        thresholds=(128, 256, 4096),
        output_budget=16,
        template_overhead_tokens=4,
        context_limit=4096,
        boundary_mode="total",
        endpoint="/v1/completions",
        use_token_ids=True,
    )
    b_total = [c for c in cases_total if c.metadata.get("subtest") == "boundary"]
    assert b_total[-1].metadata["expected_total_tokens"] == 4097
    assert b_total[-1].metadata["expected_prompt_tokens"] == 4081
    assert b_total[-1].metadata["expect_overflow"] is True

    # B. Live mock server with /tokenize + chat template overhead + overflow 400 rejection (PASS)
    def _post_pass(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        if path == "/tokenize":
            return 200, {"tokens": _whitespace_tokenize(body)}
        toks = _whitespace_tokenize(body)
        pt = len(toks)
        max_toks = int(body.get("max_tokens") or 16)
        if pt + max_toks > 4096:
            return 400, {"error": {"message": "context length exceeded"}}
        content_text = str((body.get("messages") or [{}])[-1].get("content") or "")
        for word in content_text.split():
            w = word.strip(".")
            if w.startswith(("AIB-NEEDLE-", "OK-")):
                return 200, _make_chat_logprobs_resp(w, prompt_tokens=pt)
        return 200, _make_chat_logprobs_resp("OK", prompt_tokens=pt)

    with _SpecialtyMockServer(_post_pass) as srv:
        cfg = SpecialtyRunConfig(
            groups=["long_context_boundary"],
            base_url=srv.base_url,
            boundary_thresholds=(128, 256, 4096),
            boundary_mode="total",
            output_budget=16,
            context_limit=4096,
            require_token_count=True,
        )
        res_pass = asyncio.run(execute_specialty_suite(cfg))
    assert res_pass["exit_code"] == 0
    assert res_pass["status"] == "ok"
    assert res_pass["passed"] is True
    grp_cases = res_pass["groups"]["long_context_boundary"]["cases"]
    # Verify exact prompt token counts recorded for 128, 256, 4096 (-1, 0, +1)
    by_id = {c["case_id"]: c for c in grp_cases}
    assert by_id["long-ctx-boundary-128-minus1"]["actual_prompt_tokens"] == 111
    assert by_id["long-ctx-boundary-128-exact"]["actual_prompt_tokens"] == 112
    assert by_id["long-ctx-boundary-128-plus1"]["actual_prompt_tokens"] == 113
    assert by_id["long-ctx-boundary-256-minus1"]["actual_prompt_tokens"] == 239
    assert by_id["long-ctx-boundary-256-exact"]["actual_prompt_tokens"] == 240
    assert by_id["long-ctx-boundary-256-plus1"]["actual_prompt_tokens"] == 241
    assert by_id["long-ctx-boundary-4096-minus1"]["actual_prompt_tokens"] == 4079
    assert by_id["long-ctx-boundary-4096-exact"]["actual_prompt_tokens"] == 4080
    assert by_id["long-ctx-boundary-4096-plus1"]["http_status"] == 400
    assert by_id["long-ctx-boundary-4096-plus1"]["passed"] is True

    # C. Fault path: overflow NOT rejected + middle needle lost -> exit_code=1
    def _post_fault(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        if path == "/tokenize":
            return 200, {"tokens": _whitespace_tokenize(body)}
        toks = _whitespace_tokenize(body)
        pt = len(toks)
        content_text = str((body.get("messages") or [{}])[-1].get("content") or "")
        if "AIB-NEEDLE-MIDDLE-" in content_text:
            return 200, _make_chat_logprobs_resp("FORGOT-NEEDLE", prompt_tokens=pt)
        for word in content_text.split():
            w = word.strip(".")
            if w.startswith(("AIB-NEEDLE-", "OK-")):
                return 200, _make_chat_logprobs_resp(w, prompt_tokens=pt)
        return 200, _make_chat_logprobs_resp("ACCEPTED-OVERFLOW", prompt_tokens=pt)

    with _SpecialtyMockServer(_post_fault) as srv:
        cfg_fail = SpecialtyRunConfig(
            groups=["long_context_boundary"],
            base_url=srv.base_url,
            boundary_thresholds=(128,),
            boundary_mode="total",
            output_budget=16,
            context_limit=128,
        )
        res_fail = asyncio.run(execute_specialty_suite(cfg_fail))
    assert res_fail["exit_code"] == 1
    assert res_fail["status"] == "ok"
    assert res_fail["passed"] is False

    # D. Missing capability path: require_token_count=True without /tokenize or usage -> exit_code=2
    def _post_no_usage(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        if path == "/tokenize":
            return 404, {"error": "not implemented"}
        content_text = str((body.get("messages") or [{}])[-1].get("content") or "")
        ans = "OK"
        for word in content_text.split():
            w = word.strip(".")
            if w.startswith(("AIB-NEEDLE-", "OK-")):
                ans = w
                break
        return 200, {
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": ans},
                    "finish_reason": "stop",
                }
            ]
        }

    with _SpecialtyMockServer(_post_no_usage) as srv:
        cfg_unv = SpecialtyRunConfig(
            groups=["long_context_boundary"],
            base_url=srv.base_url,
            boundary_thresholds=(128,),
            require_token_count=True,
        )
        res_unv = asyncio.run(execute_specialty_suite(cfg_unv))
    assert res_unv["exit_code"] == 2
    assert res_unv["status"] == "incomplete"
    assert res_unv["passed"] is None


# ---------------------------------------------------------------------------
# 4. Prefix Cache & Batch Invariance (Pass, Fault, Missing Capability, Non-Claim)
# ---------------------------------------------------------------------------


def test_prefix_cache_paths_and_non_claim() -> None:
    state = {"flushed": 0, "calls": 0}

    def _post_pass(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        if path == "/flush_cache":
            state["flushed"] += 1
            return 200, {"status": "ok"}
        state["calls"] += 1
        # Second call after flush gets cached_tokens > 0
        cached = 40 if state["calls"] in (2, 5) else 0
        return 200, _make_chat_logprobs_resp(
            "AIB-PC-OK", token_lp=-0.05, cached_tokens=cached
        )

    with _SpecialtyMockServer(_post_pass) as srv:
        res_pass = asyncio.run(
            execute_specialty_suite(
                SpecialtyRunConfig(groups=["prefix_cache"], base_url=srv.base_url)
            )
        )
    assert res_pass["exit_code"] == 0
    assert res_pass["passed"] is True
    assert (
        res_pass["groups"]["prefix_cache"]["evidence_claims"]["cache_hit_claimed"]
        is True
    )

    # Non-claim path: logprobs match, NO cached_tokens and NO /metrics -> passed MUST NOT be True!
    def _post_no_telemetry(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        if path == "/flush_cache":
            return 404, {"error": "unsupported"}
        return 200, _make_chat_logprobs_resp(
            "AIB-PC-OK", token_lp=-0.05, cached_tokens=None
        )

    with _SpecialtyMockServer(_post_no_telemetry) as srv:
        res_obs = asyncio.run(
            execute_specialty_suite(
                SpecialtyRunConfig(groups=["prefix_cache"], base_url=srv.base_url)
            )
        )
        assert res_obs["exit_code"] == 0
        assert res_obs["passed"] is None
        grp_obs = res_obs["groups"]["prefix_cache"]
        assert grp_obs["telemetry"]["cache_hit_observed"] is False
        assert grp_obs["evidence_claims"]["cache_hit_claimed"] is False
        assert (
            grp_obs["evidence_claims"]["evidence_level"] == "observed_conditions_only"
        )

        # With require_telemetry=True -> exit_code=2, status="incomplete"
        res_req = asyncio.run(
            execute_specialty_suite(
                SpecialtyRunConfig(
                    groups=["prefix_cache"],
                    base_url=srv.base_url,
                    require_telemetry=True,
                )
            )
        )
        assert res_req["exit_code"] == 2
        assert res_req["status"] == "incomplete"

    # Fault path: warm cache hit returns drifted logprob/token -> exit_code=1
    fault_state = {"calls": 0}

    def _post_fault(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        if path == "/flush_cache":
            return 200, {"status": "ok"}
        fault_state["calls"] += 1
        if fault_state["calls"] == 2:
            return 200, _make_chat_logprobs_resp(
                "CORRUPTED", token_lp=-2.5, cached_tokens=40
            )
        return 200, _make_chat_logprobs_resp(
            "AIB-PC-OK", token_lp=-0.05, cached_tokens=0
        )

    with _SpecialtyMockServer(_post_fault) as srv:
        res_fail = asyncio.run(
            execute_specialty_suite(
                SpecialtyRunConfig(groups=["prefix_cache"], base_url=srv.base_url)
            )
        )
    assert res_fail["exit_code"] == 1
    assert res_fail["passed"] is False

    # Missing capability path: no logprobs returned -> exit_code=2, status="incomplete"
    def _post_no_lp(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        return 200, {
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]
        }

    with _SpecialtyMockServer(_post_no_lp) as srv:
        res_unv = asyncio.run(
            execute_specialty_suite(
                SpecialtyRunConfig(groups=["prefix_cache"], base_url=srv.base_url)
            )
        )
    assert res_unv["exit_code"] == 2
    assert res_unv["status"] == "incomplete"


def test_batch_invariance_paths_and_non_claim() -> None:
    calls = {"n": 0}

    def _post_pass(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        calls["n"] += 1
        bs = 4 if calls["n"] >= 2 else 1
        return 200, _make_chat_logprobs_resp(
            "Invariance ok", token_lp=-0.05, batch_size=bs
        )

    with _SpecialtyMockServer(_post_pass) as srv:
        res_pass = asyncio.run(
            execute_specialty_suite(
                SpecialtyRunConfig(
                    groups=["batch_invariance"], base_url=srv.base_url, batch_size=4
                )
            )
        )
    assert res_pass["exit_code"] == 0
    assert res_pass["passed"] is True
    assert (
        res_pass["groups"]["batch_invariance"]["evidence_claims"]["same_batch_claimed"]
        is True
    )

    # Non-claim path: no server batch_size or /metrics running_reqs -> passed is None!
    def _post_no_batch_tel(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        return 200, _make_chat_logprobs_resp("Invariance ok", token_lp=-0.05)

    with _SpecialtyMockServer(_post_no_batch_tel) as srv:
        res_obs = asyncio.run(
            execute_specialty_suite(
                SpecialtyRunConfig(
                    groups=["batch_invariance"], base_url=srv.base_url, batch_size=3
                )
            )
        )
        assert res_obs["exit_code"] == 0
        assert res_obs["passed"] is None
        grp_obs = res_obs["groups"]["batch_invariance"]
        assert grp_obs["telemetry"]["co_batch_observed"] is False
        assert grp_obs["evidence_claims"]["same_batch_claimed"] is False

        res_req = asyncio.run(
            execute_specialty_suite(
                SpecialtyRunConfig(
                    groups=["batch_invariance"],
                    base_url=srv.base_url,
                    batch_size=3,
                    require_telemetry=True,
                )
            )
        )
        assert res_req["exit_code"] == 2
        assert res_req["status"] == "incomplete"

    # Fault path: concurrent request drifts numerically beyond atol -> exit_code=1
    drift_calls = {"n": 0}

    def _post_drift(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        drift_calls["n"] += 1
        msg = str((body.get("messages") or [{}])[0].get("content") or "")
        if "batch-filler" not in msg and drift_calls["n"] > 1:
            return 200, _make_chat_logprobs_resp(
                "Invariance ok", token_lp=-1.5, batch_size=4
            )
        return 200, _make_chat_logprobs_resp(
            "Invariance ok", token_lp=-0.05, batch_size=4
        )

    with _SpecialtyMockServer(_post_drift) as srv:
        res_fail = asyncio.run(
            execute_specialty_suite(
                SpecialtyRunConfig(
                    groups=["batch_invariance"], base_url=srv.base_url, batch_size=3
                )
            )
        )
    assert res_fail["exit_code"] == 1
    assert res_fail["passed"] is False

    # Missing capability path: no logprobs -> exit_code=2
    def _post_no_lp(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        return 200, {
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]
        }

    with _SpecialtyMockServer(_post_no_lp) as srv:
        res_unv = asyncio.run(
            execute_specialty_suite(
                SpecialtyRunConfig(groups=["batch_invariance"], base_url=srv.base_url)
            )
        )
    assert res_unv["exit_code"] == 2
    assert res_unv["status"] == "incomplete"


# ---------------------------------------------------------------------------
# 5. Speculative Decoding (Deterministic, Sampling, Artifacts, Missing Endpoint)
# ---------------------------------------------------------------------------


def test_speculative_decoding_paths(tmp_path: Path) -> None:
    # Missing second endpoint -> exit_code=2, status="incomplete"
    def _post_single(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        return 200, _make_chat_logprobs_resp("ok")

    with _SpecialtyMockServer(_post_single) as srv:
        res_missing = asyncio.run(
            execute_specialty_suite(
                SpecialtyRunConfig(
                    groups=["speculative_decoding"], base_url=srv.base_url
                )
            )
        )
    assert res_missing["exit_code"] == 2
    assert res_missing["status"] == "incomplete"
    assert res_missing["passed"] is None

    # Live dual endpoints deterministic PASS & FAIL
    def _post_dis(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        return 200, _make_chat_logprobs_resp("exact match output", token_lp=-0.1)

    def _post_en_fail(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        return 200, _make_chat_logprobs_resp("diverged spec output", token_lp=-0.1)

    with (
        _SpecialtyMockServer(_post_dis) as srv_dis,
        _SpecialtyMockServer(_post_dis) as srv_en_ok,
        _SpecialtyMockServer(_post_en_fail) as srv_en_bad,
    ):
        res_det_ok = asyncio.run(
            execute_specialty_suite(
                SpecialtyRunConfig(
                    groups=["speculative_decoding"],
                    spec_disabled_url=srv_dis.base_url,
                    spec_enabled_url=srv_en_ok.base_url,
                    spec_mode="deterministic",
                )
            )
        )
        assert res_det_ok["exit_code"] == 0
        assert res_det_ok["passed"] is True

        res_det_bad = asyncio.run(
            execute_specialty_suite(
                SpecialtyRunConfig(
                    groups=["speculative_decoding"],
                    spec_disabled_url=srv_dis.base_url,
                    spec_enabled_url=srv_en_bad.base_url,
                    spec_mode="deterministic",
                )
            )
        )
        assert res_det_bad["exit_code"] == 1
        assert res_det_bad["passed"] is False

    # Offline artifacts sampling mode PASS & FAIL
    dis_art = tmp_path / "dis.json"
    en_ok_art = tmp_path / "en_ok.json"
    en_bad_art = tmp_path / "en_bad.json"
    dis_art.write_text(
        json.dumps(
            {
                "responses": [
                    {"content": "alpha beta", "finish_reason": "stop"},
                    {"content": "gamma delta", "finish_reason": "stop"},
                    {"content": "alpha beta", "finish_reason": "stop"},
                    {"content": "gamma delta", "finish_reason": "stop"},
                ]
            }
        ),
        encoding="utf-8",
    )
    en_ok_art.write_text(dis_art.read_text(encoding="utf-8"), encoding="utf-8")
    en_bad_art.write_text(
        json.dumps(
            {
                "responses": [
                    {"content": "zzz yyy xxx www vvv uuu", "finish_reason": "length"},
                    {"content": "zzz yyy xxx www vvv uuu", "finish_reason": "length"},
                    {"content": "zzz yyy xxx www vvv uuu", "finish_reason": "length"},
                    {"content": "zzz yyy xxx www vvv uuu", "finish_reason": "length"},
                ]
            }
        ),
        encoding="utf-8",
    )
    res_samp_ok = asyncio.run(
        execute_specialty_suite(
            SpecialtyRunConfig(
                groups=["speculative_decoding"],
                spec_disabled_artifact=dis_art,
                spec_enabled_artifact=en_ok_art,
                spec_mode="sampling",
            )
        )
    )
    assert res_samp_ok["exit_code"] == 0
    assert res_samp_ok["passed"] is True

    res_samp_bad = asyncio.run(
        execute_specialty_suite(
            SpecialtyRunConfig(
                groups=["speculative_decoding"],
                spec_disabled_artifact=dis_art,
                spec_enabled_artifact=en_bad_art,
                spec_mode="sampling",
            )
        )
    )
    assert res_samp_bad["exit_code"] == 1
    assert res_samp_bad["passed"] is False


# ---------------------------------------------------------------------------
# 6. Streaming, Thinking & Tool Calling (Pass, Fault, Missing Capability)
# ---------------------------------------------------------------------------


def _sse_chunk(delta: dict[str, Any], finish_reason: str | None = None) -> str:
    return "data: " + json.dumps(
        {
            "id": "chatcmpl-stream",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        },
        ensure_ascii=False,
    )


def test_streaming_thinking_tools_paths() -> None:
    def _post_pass(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        stream = bool(body.get("stream"))
        msgs = body.get("messages") or []
        tools = body.get("tools") or []
        resp_fmt = body.get("response_format") or {}
        ctk = body.get("chat_template_kwargs") or {}

        # Multi-turn turn 2 (tool role already in messages)
        if any(m.get("role") == "tool" for m in msgs):
            if stream:
                return 200, [
                    _sse_chunk({"role": "assistant", "content": "Shanghai is sunny, "}),
                    _sse_chunk({"content": "temperature is 23C."}, "stop"),
                    "data: [DONE]",
                ]
            return 200, {
                "id": "cmpl-mt2",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Shanghai is sunny, temperature is 23C.",
                        },
                        "finish_reason": "stop",
                    }
                ],
            }

        # Parallel tool calls (2 tools)
        if len(tools) == 2:
            if stream:
                return 200, [
                    _sse_chunk(
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 1,
                                    "id": "call_t",
                                    "type": "function",
                                    "function": {
                                        "name": "get_time",
                                        "arguments": '{"ci',
                                    },
                                }
                            ],
                        }
                    ),
                    _sse_chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_w",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": '{"city":',
                                    },
                                }
                            ]
                        }
                    ),
                    _sse_chunk(
                        {
                            "tool_calls": [
                                {"index": 1, "function": {"arguments": 'ty": "Tokyo"}'}}
                            ]
                        }
                    ),
                    _sse_chunk(
                        {
                            "tool_calls": [
                                {"index": 0, "function": {"arguments": ' "Shanghai"}'}}
                            ]
                        },
                        "tool_calls",
                    ),
                    "data: [DONE]",
                ]
            return 200, {
                "id": "cmpl-par",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_w",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": '{"city": "Shanghai"}',
                                    },
                                },
                                {
                                    "id": "call_t",
                                    "type": "function",
                                    "function": {
                                        "name": "get_time",
                                        "arguments": '{"city": "Tokyo"}',
                                    },
                                },
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            }

        # Multi-turn turn 1 (get_weather)
        if (
            len(tools) == 1
            and (tools[0].get("function") or {}).get("name") == "get_weather"
        ):
            if stream:
                return 200, [
                    _sse_chunk(
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_wx_99",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": '{"city": ',
                                    },
                                }
                            ],
                        }
                    ),
                    _sse_chunk(
                        {
                            "tool_calls": [
                                {"index": 0, "function": {"arguments": '"Shanghai"}'}}
                            ]
                        },
                        "tool_calls",
                    ),
                    "data: [DONE]",
                ]
            return 200, {
                "id": "cmpl-mt1",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_wx_99",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": '{"city": "Shanghai"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            }

        # Constrained decoding tool_choice_fc with cross-chunk split JSON args
        if tools:
            if stream:
                return 200, [
                    _sse_chunk(
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_sel",
                                    "type": "function",
                                    "function": {
                                        "name": "select_name",
                                        "arguments": '{"na',
                                    },
                                }
                            ],
                        }
                    ),
                    _sse_chunk(
                        {
                            "tool_calls": [
                                {"index": 0, "function": {"arguments": 'me_": "Muqi '}}
                            ]
                        }
                    ),
                    _sse_chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {"arguments": 'Li", "_age": 24}'},
                                }
                            ]
                        },
                        "tool_calls",
                    ),
                    "data: [DONE]",
                ]
            return 200, {
                "id": "cmpl-fc",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_sel",
                                    "type": "function",
                                    "function": {
                                        "name": "select_name",
                                        "arguments": '{"name_": "Muqi Li", "_age": 24}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            }

        # JSON Schema response_format
        if resp_fmt.get("type") == "json_schema":
            js_txt = '{"name_": "Muqi Li", "_age": 24}'
            if stream:
                return 200, [
                    _sse_chunk({"role": "assistant", "content": js_txt[:15]}),
                    _sse_chunk({"content": js_txt[15:]}, "stop"),
                    "data: [DONE]",
                ]
            return 200, {
                "id": "cmpl-js",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": js_txt},
                        "finish_reason": "stop",
                    }
                ],
            }

        # Thinking enabled vs disabled
        if ctk.get("enable_thinking") is True:
            if stream:
                return 200, [
                    _sse_chunk(
                        {
                            "role": "assistant",
                            "reasoning_content": "17*20=340, 17*3=51, ",
                        }
                    ),
                    _sse_chunk({"reasoning_content": "340+51=391."}),
                    _sse_chunk({"content": "391"}, "stop"),
                    "data: [DONE]",
                ]
            return 200, {
                "id": "cmpl-th1",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "17*20=340, 17*3=51, 340+51=391.",
                            "content": "391",
                        },
                        "finish_reason": "stop",
                    }
                ],
            }

        if stream:
            return 200, [
                _sse_chunk({"role": "assistant", "content": "4"}),
                _sse_chunk({"content": "2"}, "stop"),
                "data: [DONE]",
            ]
        return 200, {
            "id": "cmpl-th0",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "42"},
                    "finish_reason": "stop",
                }
            ],
        }

    with _SpecialtyMockServer(_post_pass) as srv:
        res_pass = asyncio.run(
            execute_specialty_suite(
                SpecialtyRunConfig(
                    groups=["streaming_thinking_tools"], base_url=srv.base_url
                )
            )
        )
    assert res_pass["exit_code"] == 0
    assert res_pass["status"] == "ok"
    assert res_pass["passed"] is True

    # Fault path: streaming drops part of content vs non-streaming -> exit_code=1
    def _post_fault(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        status, resp = _post_pass(path, body)
        if body.get("stream") and isinstance(resp, list):
            # Corrupt finish_reason in stream
            return status, [
                _sse_chunk({"role": "assistant", "content": "MISMATCH"}, "length"),
                "data: [DONE]",
            ]
        return status, resp

    with _SpecialtyMockServer(_post_fault) as srv:
        res_fail = asyncio.run(
            execute_specialty_suite(
                SpecialtyRunConfig(
                    groups=["streaming_thinking_tools"], base_url=srv.base_url
                )
            )
        )
    assert res_fail["exit_code"] == 1
    assert res_fail["passed"] is False

    # Missing capability path: streaming returns HTTP 501 -> exit_code=2, status="incomplete"
    def _post_unv(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        if body.get("stream"):
            return 501, {"error": {"message": "streaming not supported"}}
        return _post_pass(path, body)

    with _SpecialtyMockServer(_post_unv) as srv:
        res_unv = asyncio.run(
            execute_specialty_suite(
                SpecialtyRunConfig(
                    groups=["streaming_thinking_tools"], base_url=srv.base_url
                )
            )
        )
    assert res_unv["exit_code"] == 2
    assert res_unv["status"] == "incomplete"


# ---------------------------------------------------------------------------
# 7. Cancel & Recovery (Pass, Fault, Missing Telemetry Non-Claim)
# ---------------------------------------------------------------------------


def test_cancel_recovery_paths_and_non_claim() -> None:
    metrics_state = {"running": 0, "kv": 0.10}

    def _post_pass(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        if body.get("stream"):
            # Simulate stream in flight; returns first chunk then sleeps briefly
            return 200, [
                _sse_chunk({"role": "assistant", "content": "1\n"}),
                ("SLEEP", 0.05),
                _sse_chunk({"content": "2\n"}, "stop"),
                "data: [DONE]",
            ]
        return 200, _make_chat_logprobs_resp("RECOVERY-OK")

    def _get_pass(path: str) -> tuple[int, Any, str]:
        if path == "/health":
            return 200, {"status": "ok"}, "application/json"
        if path == "/metrics":
            txt = (
                f"sglang:num_running_reqs {metrics_state['running']}\n"
                f"sglang:token_usage {metrics_state['kv']}\n"
            )
            return 200, txt, "text/plain"
        return 404, {"error": "not found"}, "application/json"

    with _SpecialtyMockServer(_post_pass, _get_pass) as srv:
        res_pass = asyncio.run(
            execute_specialty_suite(
                SpecialtyRunConfig(
                    groups=["cancel_recovery"],
                    base_url=srv.base_url,
                    cancel_settle_s=0.05,
                )
            )
        )
    assert res_pass["exit_code"] == 0
    assert res_pass["status"] == "ok"
    assert res_pass["passed"] is True
    grp_pass = res_pass["groups"]["cancel_recovery"]
    assert grp_pass["evidence_claims"]["kv_reclaim_claimed"] is True
    assert grp_pass["evidence_claims"]["serviceability_passed"] is True

    # Fault path: KV & running_reqs leak after cancel -> exit_code=1
    leak_scrapes = {"n": 0}

    def _get_leak(path: str) -> tuple[int, Any, str]:
        if path == "/health":
            return 200, {"status": "ok"}, "application/json"
        if path == "/metrics":
            leak_scrapes["n"] += 1
            if leak_scrapes["n"] == 1:
                return (
                    200,
                    "sglang:num_running_reqs 0\nsglang:token_usage 0.10\n",
                    "text/plain",
                )
            return (
                200,
                "sglang:num_running_reqs 1\nsglang:token_usage 0.75\n",
                "text/plain",
            )
        return 404, {}, "application/json"

    with _SpecialtyMockServer(_post_pass, _get_leak) as srv:
        res_fail = asyncio.run(
            execute_specialty_suite(
                SpecialtyRunConfig(
                    groups=["cancel_recovery"],
                    base_url=srv.base_url,
                    cancel_settle_s=0.02,
                )
            )
        )
    assert res_fail["exit_code"] == 1
    assert res_fail["passed"] is False

    # Missing telemetry path: /metrics 404 -> NEVER claim KV reclaimed, serviceability separated, exit_code=2
    def _get_no_metrics(path: str) -> tuple[int, Any, str]:
        if path == "/health":
            return 200, {"status": "ok"}, "application/json"
        return 404, {"error": "metrics disabled"}, "application/json"

    with _SpecialtyMockServer(_post_pass, _get_no_metrics) as srv:
        res_unv = asyncio.run(
            execute_specialty_suite(
                SpecialtyRunConfig(
                    groups=["cancel_recovery"],
                    base_url=srv.base_url,
                    cancel_settle_s=0.02,
                )
            )
        )
    assert res_unv["exit_code"] == 2
    assert res_unv["status"] == "incomplete"
    assert res_unv["passed"] is None
    grp_unv = res_unv["groups"]["cancel_recovery"]
    assert grp_unv["evidence_claims"]["serviceability_passed"] is True
    assert grp_unv["evidence_claims"]["kv_reclaim_claimed"] is False
    assert grp_unv["telemetry"]["telemetry_available"] is False
    assert grp_unv["telemetry"]["kv_cache_reclaimed"] is None


# ---------------------------------------------------------------------------
# 8. Tokenizer (Pass, Fault, Missing Capability)
# ---------------------------------------------------------------------------


def test_tokenizer_paths() -> None:
    vocab: dict[str, int] = {}
    rev_vocab: dict[int, str] = {}

    def _encode_chars(text: str) -> list[int]:
        ids: list[int] = []
        for ch in text:
            if ch not in vocab:
                tid = len(vocab) + 10
                vocab[ch] = tid
                rev_vocab[tid] = ch
            ids.append(vocab[ch])
        return ids

    def _post_pass(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        if path == "/tokenize":
            if isinstance(body.get("prompt"), str):
                return 200, {"tokens": _encode_chars(body["prompt"])}
            if isinstance(body.get("messages"), list):
                joined = "|".join(
                    f"{m.get('role')}:{m.get('content')}" for m in body["messages"]
                )
                return 200, {"tokens": _encode_chars(joined)}
        if path == "/detokenize":
            ids = body.get("tokens") or []
            return 200, {
                "prompt": "".join(rev_vocab.get(int(i), "\ufffd") for i in ids)
            }
        return 404, {"error": "not found"}

    with _SpecialtyMockServer(_post_pass) as srv:
        res_pass = asyncio.run(
            execute_specialty_suite(
                SpecialtyRunConfig(groups=["tokenizer"], base_url=srv.base_url)
            )
        )
    assert res_pass["exit_code"] == 0
    assert res_pass["status"] == "ok"
    assert res_pass["passed"] is True

    # Fault path: detokenize corrupts Unicode with U+FFFD -> exit_code=1
    def _post_fault(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        if path == "/detokenize":
            return 200, {"prompt": "corrupted \ufffd output"}
        return _post_pass(path, body)

    with _SpecialtyMockServer(_post_fault) as srv:
        res_fail = asyncio.run(
            execute_specialty_suite(
                SpecialtyRunConfig(groups=["tokenizer"], base_url=srv.base_url)
            )
        )
    assert res_fail["exit_code"] == 1
    assert res_fail["passed"] is False

    # Missing capability path: endpoint lacks /tokenize -> exit_code=2, status="incomplete"
    def _post_missing(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        return 404, {"error": "tokenize unsupported"}

    with _SpecialtyMockServer(_post_missing) as srv:
        res_unv = asyncio.run(
            execute_specialty_suite(
                SpecialtyRunConfig(groups=["tokenizer"], base_url=srv.base_url)
            )
        )
    assert res_unv["exit_code"] == 2
    assert res_unv["status"] == "incomplete"
    assert res_unv["passed"] is None


# ---------------------------------------------------------------------------
# 9. CLI & Exit Code Precedence + No Secret Leaks
# ---------------------------------------------------------------------------


def test_cli_list_export_and_secret_redaction(tmp_path: Path, capsys: Any) -> None:
    assert specialty_cli_main(["--list-groups", "--format", "json"]) == 0
    out_json = json.loads(capsys.readouterr().out)
    assert set(out_json["a04_compatible_groups"]) == set(A04_COMPATIBLE_GROUPS)
    assert set(out_json["isolated_only_groups"]) == set(ISOLATED_ONLY_GROUPS)

    exported_yaml = tmp_path / "exported.yaml"
    assert (
        specialty_cli_main(
            [
                "--groups",
                "long_context_boundary",
                "streaming_thinking_tools",
                "--export-badcases",
                str(exported_yaml),
                "--offline-export",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert load_badcase_file(exported_yaml).cases

    # Exit code precedence 2 > 1 > 0
    assert (
        compute_specialty_exit_code(
            [
                {
                    "status": "ok",
                    "passed": False,
                    "counts": {"unverifiable": 0, "error": 0},
                },
                {
                    "status": "incomplete",
                    "passed": None,
                    "counts": {"unverifiable": 1, "error": 0},
                },
            ]
        )
        == 2
    )
    assert (
        compute_specialty_exit_code(
            [
                {
                    "status": "ok",
                    "passed": True,
                    "counts": {"unverifiable": 0, "error": 0},
                },
                {
                    "status": "ok",
                    "passed": False,
                    "counts": {"unverifiable": 0, "error": 0},
                },
            ]
        )
        == 1
    )

    # CLI run against mock server checks secret redaction & artifact creation
    secret = "sk-super-secret-token-987654321"

    def _post_tok(path: str, body: dict[str, Any]) -> tuple[int, Any]:
        return 404, {"error": f"unauthorized with {secret}"}

    res_dir = tmp_path / "cli_run"
    with _SpecialtyMockServer(_post_tok) as srv:
        rc = specialty_cli_main(
            [
                "--groups",
                "tokenizer",
                "--base-url",
                srv.base_url,
                "--api-key",
                secret,
                "--result-dir",
                str(res_dir),
                "--format",
                "json",
            ]
        )
    assert rc == 2
    cli_out = capsys.readouterr().out
    assert secret not in cli_out
    summary_text = (res_dir / "summary.json").read_text(encoding="utf-8")
    assert secret not in summary_text
    assert (res_dir / "details" / "expected.json").is_file()
    assert (res_dir / "details" / "cases.jsonl").is_file()
