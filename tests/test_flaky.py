"""Comprehensive unit and integration tests for Task A03 (determinism & flaky fault measurement)."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import pytest

from ai_infra_bench.badcase.flaky import (
    analyze_flaky_bucket,
    compare_aligned_logprobs,
    count_faults_by_type,
    first_divergence_pos,
    run_flaky_matrix,
    token_length_diff,
    token_match_rate,
)
from ai_infra_bench.badcase.flaky_cli import main as flaky_cli_main
from ai_infra_bench.badcase.schema import load_badcase_file, validate_badcase_spec


class _FlakyMockServer:
    """Thread-safe local HTTP server recording requests and supporting delays/concurrency."""

    def __init__(
        self,
        handler_fn: Callable[
            [str, dict[str, Any], dict[str, str], int], tuple[int, Any]
        ],
    ) -> None:
        self.handler_fn = handler_fn
        self.requests: list[tuple[str, dict[str, Any], str | None]] = []
        self._lock = threading.Lock()
        self._counter = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "_FlakyMockServer":
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length).decode("utf-8") if length else "{}"
                body = json.loads(raw) if raw else {}
                req_id = self.headers.get("X-Request-ID")
                headers_lower = {k.lower(): v for k, v in self.headers.items()}
                with parent._lock:
                    parent._counter += 1
                    seq = parent._counter
                    parent.requests.append((self.path, body, req_id))
                status_code, resp = parent.handler_fn(
                    self.path, body, headers_lower, seq
                )
                payload = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                self.send_response(status_code)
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


def _chat_resp(
    content: str,
    *,
    finish_reason: str = "stop",
    token_ids: list[int] | None = None,
    logprobs: dict[str, Any] | None = None,
    req_id: str = "chatcmpl-flaky",
) -> dict[str, Any]:
    choice: dict[str, Any] = {
        "index": 0,
        "message": {"role": "assistant", "content": content},
        "finish_reason": finish_reason,
    }
    if token_ids is not None:
        choice["token_ids"] = token_ids
    if logprobs is not None:
        choice["logprobs"] = logprobs
    return {"id": req_id, "choices": [choice]}


# ---------------------------------------------------------------------------
# 1. Pure sequence & logprob metric unit tests
# ---------------------------------------------------------------------------


def test_token_match_rate_and_first_divergence_and_length_diff() -> None:
    assert token_match_rate([], []) is None
    assert token_match_rate(None, [1, 2]) is None
    assert token_match_rate([1, 2], None) is None
    assert token_match_rate([1, 2], []) == 0.0
    assert token_match_rate([1, 2, 3], [1, 2]) == pytest.approx(2.0 / 3.0)
    assert token_match_rate([1, 2], [1, 2, 3]) == pytest.approx(2.0 / 3.0)
    assert token_match_rate([1, 2, 3], [1, 9, 3]) == pytest.approx(2.0 / 3.0)
    assert token_match_rate([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)

    assert first_divergence_pos([1, 2, 3], [1, 2, 3]) is None
    assert first_divergence_pos([1, 2, 3], [1, 9, 3]) == 1
    assert first_divergence_pos([1, 2, 3], [1, 2]) == 2
    assert first_divergence_pos([1, 2], [1, 2, 3]) == 2
    assert first_divergence_pos([], []) is None
    assert first_divergence_pos(None, [1]) is None

    assert token_length_diff([1, 2], [1, 2, 3]) == -1
    assert token_length_diff([1, 2, 3], [1, 2]) == 1
    assert token_length_diff(None, [1, 2]) is None


def test_identical_tokens_with_logprob_drift_exceeding_tolerance() -> None:
    ref_lp = {
        "content": [
            {"token": "4", "logprob": -0.05},
            {"token": "2", "logprob": -0.10},
        ]
    }
    cand_lp_ok = {
        "content": [
            {"token": "4", "logprob": -0.052},
            {"token": "2", "logprob": -0.103},
        ]
    }
    cand_lp_drift = {
        "content": [
            {"token": "4", "logprob": -0.05},
            {"token": "2", "logprob": -0.35},
        ]
    }

    ok_cmp = compare_aligned_logprobs(
        ref_lp, cand_lp_ok, ref_token_ids=[19, 17], cand_token_ids=[19, 17], atol=0.01
    )
    assert ok_cmp["available"] is True
    assert ok_cmp["within_tolerance"] is True
    assert ok_cmp["max_abs_logprob_diff"] == pytest.approx(0.003)

    drift_cmp = compare_aligned_logprobs(
        ref_lp,
        cand_lp_drift,
        ref_token_ids=[19, 17],
        cand_token_ids=[19, 17],
        atol=0.01,
    )
    assert drift_cmp["available"] is True
    assert drift_cmp["within_tolerance"] is False
    assert drift_cmp["max_abs_logprob_diff"] == pytest.approx(0.25)
    assert drift_cmp["mean_abs_logprob_diff"] == pytest.approx(0.125)


# ---------------------------------------------------------------------------
# 2. P0.md#a03 denominator, threshold, missing attempt, and 0-valid checks
# ---------------------------------------------------------------------------


def test_p0_10_attempts_2_http_errors_8_valid_2_assertion_failures(
    tmp_path: Path,
) -> None:
    """Exact P0 scenario: 10 planned, 2 HTTP errors, 8 valid with 2 failing exact -> 2/8, 25%, incomplete, exit 2."""
    suite = validate_badcase_spec(
        {
            "version": 1,
            "name": "p0-10-attempts",
            "cases": [
                {
                    "case_id": "c-flaky",
                    "priority": "P0",
                    "attempts": 10,
                    "payload": {
                        "messages": [{"role": "user", "content": "6*7?"}],
                        "temperature": 0,
                        "seed": 7,
                    },
                    "assert": {"exact": "42"},
                }
            ],
        }
    )

    def handler(
        path: str, body: dict[str, Any], headers: dict[str, str], seq: int
    ) -> tuple[int, Any]:
        if seq in (2, 7):
            return 503, {"error": {"message": "backend busy"}}
        if seq in (4, 9):
            return 200, _chat_resp("43", token_ids=[19, 18])
        return 200, _chat_resp("42", token_ids=[19, 17])

    with _FlakyMockServer(handler) as srv:
        summary = asyncio.run(
            run_flaky_matrix(
                suite,
                base_url=srv.base_url,
                result_dir=tmp_path / "run_10",
                concurrency_levels=[1],
                repeat=1,
                repro_rate_threshold=0.25,
            )
        )

    assert summary["status"] == "incomplete"
    assert summary["passed"] is None
    assert summary["exit_code"] == 2

    counts = summary["counts"]
    assert counts["planned_attempts"] == 10
    assert counts["sent_attempts"] == 10
    assert counts["valid_attempts"] == 8
    assert counts["assertion_failed_attempts"] == 2
    assert counts["passed_attempts"] == 6
    assert counts["request_errors"] == 2
    assert counts["incomplete_attempts"] == 2
    assert counts["assertion_failure_rate"] == pytest.approx(0.25)
    assert counts["assertion_failure_ratio"] == "2/8"
    assert counts["assertion_failure_rate_pct"] == pytest.approx(25.0)

    bucket = summary["buckets"][0]
    assert bucket["assertion_failure_ratio"] == "2/8"
    assert bucket["assertion_failure_rate"] == pytest.approx(0.25)
    assert bucket["assertion_failure_rate_pct"] == pytest.approx(25.0)
    assert bucket["threshold_triggered"] is True
    assert bucket["per_rule"]["exact"]["failed_count"] == 2
    assert bucket["per_rule"]["exact"]["valid_judge_count"] == 8
    assert bucket["per_rule"]["exact"]["failure_ratio"] == "2/8"
    assert bucket["per_rule"]["exact"]["failure_rate"] == pytest.approx(0.25)

    # Every single attempt preserved individually in details/cases.jsonl
    cases_lines = (
        (tmp_path / "run_10" / "details" / "cases.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert len(cases_lines) == 10
    parsed_rows = [json.loads(line) for line in cases_lines]
    attempt_ids = [r["attempt_id"] for r in parsed_rows]
    assert len(set(attempt_ids)) == 10


def test_zero_valid_attempts_returns_none_rate_and_exit_2(tmp_path: Path) -> None:
    suite = validate_badcase_spec(
        {
            "version": 1,
            "cases": [
                {
                    "case_id": "all-err",
                    "attempts": 3,
                    "payload": {"messages": [{"role": "user", "content": "hi"}]},
                    "assert": {"exact": "ok"},
                }
            ],
        }
    )

    def handler(
        path: str, body: dict[str, Any], headers: dict[str, str], seq: int
    ) -> tuple[int, Any]:
        return 500, {"error": {"message": "server down"}}

    with _FlakyMockServer(handler) as srv:
        summary = asyncio.run(
            run_flaky_matrix(
                suite,
                base_url=srv.base_url,
                result_dir=tmp_path / "zero_valid",
                concurrency_levels=[1],
            )
        )

    assert summary["status"] == "incomplete"
    assert summary["passed"] is None
    assert summary["exit_code"] == 2
    assert summary["counts"]["valid_attempts"] == 0
    assert summary["counts"]["request_errors"] == 3
    assert summary["counts"]["assertion_failure_rate"] is None
    assert summary["counts"]["assertion_failure_ratio"] is None
    assert summary["buckets"][0]["assertion_failure_rate"] is None
    assert summary["buckets"][0]["determinism"]["exact_match_rate"] is None
    assert summary["buckets"][0]["determinism"]["token_match_rate"] is None


def test_repro_rate_threshold_exact_equality_vs_below_and_min_valid() -> None:
    case = validate_badcase_spec(
        {
            "version": 1,
            "cases": [
                {
                    "case_id": "thresh",
                    "attempts": 4,
                    "payload": {
                        "messages": [{"role": "user", "content": "hi"}],
                        "temperature": 0,
                    },
                    "assert": {"exact": "ok"},
                }
            ],
        }
    ).cases[0]

    records_1_of_4 = [
        {
            "attempt_id": f"a-{i}",
            "case_id": "thresh",
            "round": 1,
            "attempt": i,
            "max_concurrency": 1,
            "status": "ok",
            "passed": i != 3,
            "failure_type": "assertion_failed" if i == 3 else "ok",
            "content": "bad" if i == 3 else "ok",
            "assertions": [
                {
                    "rule": "exact",
                    "passed": i != 3,
                    "failure_type": "assertion_failed" if i == 3 else "ok",
                }
            ],
        }
        for i in range(1, 5)
    ]

    # Exact equality: 1/4 == 0.25 >= 0.25 -> triggers fail (exit_code=1)
    eq_bucket = analyze_flaky_bucket(
        records_1_of_4,
        case=case,
        planned_attempts=4,
        attempts_per_round=4,
        repro_rate_threshold=0.25,
    )
    assert eq_bucket["status"] == "complete"
    assert eq_bucket["threshold_triggered"] is True
    assert eq_bucket["passed"] is False
    assert eq_bucket["exit_code"] == 1

    # Below threshold: 1/4 == 0.25 < 0.30 -> does not trigger fail (exit_code=0)
    below_bucket = analyze_flaky_bucket(
        records_1_of_4,
        case=case,
        planned_attempts=4,
        attempts_per_round=4,
        repro_rate_threshold=0.30,
    )
    assert below_bucket["status"] == "complete"
    assert below_bucket["threshold_triggered"] is False
    assert below_bucket["passed"] is True
    assert below_bucket["exit_code"] == 0

    # min_valid_attempts not met -> incomplete (exit_code=2)
    min_valid_bucket = analyze_flaky_bucket(
        records_1_of_4,
        case=case,
        planned_attempts=4,
        attempts_per_round=4,
        repro_rate_threshold=0.25,
        min_valid_attempts=5,
    )
    assert min_valid_bucket["status"] == "incomplete"
    assert min_valid_bucket["passed"] is None
    assert min_valid_bucket["exit_code"] == 2

    # Missing 1 expected attempt (planned=5, received=4) -> incomplete (exit_code=2)
    missing_bucket = analyze_flaky_bucket(
        records_1_of_4,
        case=case,
        planned_attempts=5,
        attempts_per_round=5,
        repro_rate_threshold=0.25,
    )
    assert missing_bucket["status"] == "incomplete"
    assert missing_bucket["counts"]["missing_attempts"] == 1
    assert missing_bucket["counts"]["incomplete_attempts"] == 1
    assert missing_bucket["passed"] is None
    assert missing_bucket["exit_code"] == 2


# ---------------------------------------------------------------------------
# 3. Multi-round, out-of-order responses, and separate concurrency buckets
# ---------------------------------------------------------------------------


def test_multi_round_out_of_order_and_separate_concurrency_buckets(
    tmp_path: Path,
) -> None:
    """Verify repeat/attempts independence, out-of-order completion, and strict per-concurrency isolation."""
    suite = validate_badcase_spec(
        {
            "version": 1,
            "name": "conc-matrix",
            "cases": [
                {
                    "case_id": "conc-sensitive",
                    "priority": "P0",
                    "attempts": 3,
                    "payload": {
                        "messages": [{"role": "user", "content": "ping"}],
                        "temperature": 0,
                        "seed": 123,
                    },
                    "assert": {"exact": "pong"},
                }
            ],
        }
    )

    in_flight = 0
    in_flight_lock = threading.Lock()

    def handler(
        path: str, body: dict[str, Any], headers: dict[str, str], seq: int
    ) -> tuple[int, Any]:
        nonlocal in_flight
        req_id = headers.get("x-request-id", "")
        with in_flight_lock:
            in_flight += 1
            cur_in_flight = in_flight
        try:
            # Make attempt 1 slower than attempt 2/3 so responses arrive out of order.
            if "-a1" in req_id:
                time.sleep(0.06)
            else:
                time.sleep(0.01)
            # Fail only when concurrency >= 2 actually overlaps (or round 2 attempt 2 at c=4).
            if "-c4-" in req_id and ("-r2-" in req_id and "-a2" in req_id):
                return 200, _chat_resp("corrupt", token_ids=[99, 88])
            if cur_in_flight >= 2 and "-c4-r1-conc-sensitive-a3" in req_id:
                return 200, _chat_resp("corrupt", token_ids=[99, 88])
            return 200, _chat_resp("pong", token_ids=[10, 20])
        finally:
            with in_flight_lock:
                in_flight -= 1

    with _FlakyMockServer(handler) as srv:
        summary = asyncio.run(
            run_flaky_matrix(
                suite,
                base_url=srv.base_url,
                result_dir=tmp_path / "matrix",
                concurrency_levels=[1, 4],
                repeat=2,
            )
        )

    # Total = 2 concurrency levels * 2 rounds * 3 attempts = 12
    assert summary["counts"]["planned_attempts"] == 12
    assert summary["counts"]["sent_attempts"] == 12
    assert summary["exit_code"] == 1
    assert summary["passed"] is False

    # Concurrency 1 bucket must be 100% passing (never polluted by c=4 failures)
    c1 = summary["by_concurrency"]["1"]
    assert c1["status"] == "complete"
    assert c1["passed"] is True
    assert c1["exit_code"] == 0
    assert c1["counts"]["planned_attempts"] == 6
    assert c1["counts"]["assertion_failed_attempts"] == 0

    c1_case = c1["cases"]["conc-sensitive"]
    # Reference attempt must deterministically pick round=1, attempt=1 despite a1 finishing later!
    assert c1_case["provenance"]["reference"]["source"] == "fixed_reference_attempt"
    assert (
        "-c1-r1-conc-sensitive-a1" in c1_case["provenance"]["reference"]["attempt_id"]
    )
    assert c1_case["provenance"]["max_concurrency"] == 1
    assert c1_case["provenance"]["seed"] == 123
    assert c1_case["determinism"]["exact_match_rate"] == pytest.approx(1.0)
    assert c1_case["determinism"]["token_match_rate"] == pytest.approx(1.0)

    # Concurrency 4 bucket has failures preserved across rounds
    c4 = summary["by_concurrency"]["4"]
    assert c4["status"] == "complete"
    assert c4["passed"] is False
    assert c4["exit_code"] == 1
    assert c4["counts"]["planned_attempts"] == 6
    assert c4["counts"]["assertion_failed_attempts"] >= 1
    c4_case = c4["cases"]["conc-sensitive"]
    assert (
        "-c4-r1-conc-sensitive-a1" in c4_case["provenance"]["reference"]["attempt_id"]
    )
    assert c4_case["determinism"]["first_divergence"] is not None
    assert "-c4-" in c4_case["determinism"]["first_divergence"]["attempt_id"]

    # Out-of-order completion occurred (a1 completed after a2/a3 in c=4)
    c4_comp_seqs = {
        cmp_item["attempt"]: cmp_item["completion_seq"]
        for cmp_item in c4_case["attempt_comparisons"]
        if cmp_item["round"] == 1
    }
    assert len(c4_comp_seqs) >= 2


# ---------------------------------------------------------------------------
# 4. Fixed token sequences, logprob drift, stochastic sampling, missing tokens
# ---------------------------------------------------------------------------


def test_fixed_token_sequences_and_prefix_length_and_logprob_drift(
    tmp_path: Path,
) -> None:
    """Verify explicit golden vs fixed reference, [1,2,3] vs [1,2] == 2/3, first divergence, and logprob drift."""
    suite = validate_badcase_spec(
        {
            "version": 1,
            "cases": [
                {
                    "case_id": "seq-fixed-ref",
                    "attempts": 3,
                    "payload": {
                        "messages": [{"role": "user", "content": "seq"}],
                        "temperature": 0,
                        "seed": 11,
                    },
                    "assert": {"non_empty": True},
                },
                {
                    "case_id": "seq-lp-drift",
                    "attempts": 2,
                    "payload": {
                        "messages": [{"role": "user", "content": "lp"}],
                        "temperature": 0,
                        "seed": 11,
                    },
                    "assert": {"exact": "ok"},
                },
            ],
        }
    )

    def handler(
        path: str, body: dict[str, Any], headers: dict[str, str], seq: int
    ) -> tuple[int, Any]:
        prompt_text = body["messages"][0]["content"]
        if prompt_text == "seq":
            # attempt 1 -> [1, 2, 3], attempt 2 -> [1, 2], attempt 3 -> [1, 9, 3]
            if seq == 1:
                return 200, _chat_resp("abc", token_ids=[1, 2, 3])
            if seq == 2:
                return 200, _chat_resp("ab", token_ids=[1, 2])
            return 200, _chat_resp("axc", token_ids=[1, 9, 3])
        # seq-lp-drift: identical tokens [10, 20], logprob drifts by 0.25 > atol=0.01
        if seq == 4:
            return 200, _chat_resp(
                "ok",
                token_ids=[10, 20],
                logprobs={
                    "content": [
                        {"token": "o", "logprob": -0.05},
                        {"token": "k", "logprob": -0.10},
                    ]
                },
            )
        return 200, _chat_resp(
            "ok",
            token_ids=[10, 20],
            logprobs={
                "content": [
                    {"token": "o", "logprob": -0.05},
                    {"token": "k", "logprob": -0.35},
                ]
            },
        )

    with _FlakyMockServer(handler) as srv:
        summary = asyncio.run(
            run_flaky_matrix(
                suite,
                base_url=srv.base_url,
                result_dir=tmp_path / "tok_lp",
                concurrency_levels=[1],
                logprob_atol=0.01,
                fail_on_nondeterminism=True,
            )
        )

    assert summary["exit_code"] == 1
    b_seq = summary["by_concurrency"]["1"]["cases"]["seq-fixed-ref"]
    assert b_seq["provenance"]["reference"]["source"] == "fixed_reference_attempt"
    ref_aid = b_seq["provenance"]["reference"]["attempt_id"]
    assert "-a1" in ref_aid
    det_seq = b_seq["determinism"]
    # Candidate 1 ([1,2] vs [1,2,3]) -> 2/3; Candidate 2 ([1,9,3] vs [1,2,3]) -> 2/3
    assert det_seq["token_match_rate"] == pytest.approx(2.0 / 3.0)
    assert det_seq["exact_match_rate"] == pytest.approx(0.0)
    assert det_seq["first_divergence"]["position"] == 2
    assert det_seq["first_divergence"]["length_diff"] == -1
    assert "-a2" in det_seq["first_divergence"]["attempt_id"]
    assert det_seq["determinism_passed"] is False

    b_lp = summary["by_concurrency"]["1"]["cases"]["seq-lp-drift"]
    det_lp = b_lp["determinism"]
    assert det_lp["token_exact_match_rate"] == pytest.approx(1.0)
    assert det_lp["first_divergence"] is None
    assert det_lp["logprob_drift"]["max_abs_logprob_diff"] == pytest.approx(0.25)
    assert det_lp["logprob_drift"]["mean_abs_logprob_diff"] == pytest.approx(0.125)
    assert det_lp["logprob_drift"]["within_tolerance"] is False
    assert det_lp["determinism_passed"] is False


def test_explicit_golden_and_stochastic_distribution_observation(
    tmp_path: Path,
) -> None:
    suite = validate_badcase_spec(
        {
            "version": 1,
            "cases": [
                {
                    "case_id": "golden-case",
                    "attempts": 2,
                    "payload": {
                        "messages": [{"role": "user", "content": "g"}],
                        "temperature": 0,
                    },
                    "assert": {"token_ids": [1, 2, 3]},
                },
                {
                    "case_id": "stochastic-case",
                    "attempts": 4,
                    "payload": {
                        "messages": [{"role": "user", "content": "s"}],
                        "temperature": 0.8,
                        "top_p": 0.95,
                        "seed": 42,
                    },
                    "assert": {"non_empty": True},
                },
            ],
        }
    )

    def handler(
        path: str, body: dict[str, Any], headers: dict[str, str], seq: int
    ) -> tuple[int, Any]:
        if body["messages"][0]["content"] == "g":
            if seq == 1:
                return 200, _chat_resp("ok", token_ids=[1, 2, 3])
            return 200, _chat_resp("short", token_ids=[1, 2])
        # Stochastic outputs vary across attempts ("alpha" appears twice with same token_ids)
        variants = [("alpha", [10]), ("beta", [11]), ("alpha", [10]), ("gamma", [12])]
        idx = (seq - 3) % len(variants)
        text, tids = variants[idx]
        return 200, _chat_resp(text, token_ids=tids)

    with _FlakyMockServer(handler) as srv:
        summary = asyncio.run(
            run_flaky_matrix(
                suite,
                base_url=srv.base_url,
                result_dir=tmp_path / "golden_stoch",
                concurrency_levels=[1],
            )
        )

    b_gold = summary["by_concurrency"]["1"]["cases"]["golden-case"]
    assert b_gold["provenance"]["reference"]["source"] == "explicit_golden"
    assert b_gold["provenance"]["reference"]["attempt_id"] is None
    assert b_gold["determinism"]["compared_attempts"] == 2
    assert b_gold["determinism"]["exact_match_rate"] == pytest.approx(0.5)
    assert b_gold["determinism"]["token_match_rate"] == pytest.approx(
        (1.0 + 2.0 / 3.0) / 2.0
    )
    assert b_gold["determinism"]["first_divergence"]["position"] == 2

    b_stoch = summary["by_concurrency"]["1"]["cases"]["stochastic-case"]
    assert b_stoch["provenance"]["is_stochastic"] is True
    assert b_stoch["provenance"]["sampling_mode"] == "stochastic"
    assert b_stoch["provenance"]["sampling"]["temperature"] == pytest.approx(0.8)
    assert b_stoch["determinism"]["determinism_passed"] is None
    dist = b_stoch["distribution_observation"]
    assert dist["is_stochastic"] is True
    assert dist["valid_responses"] == 4
    assert dist["unique_response_count"] == 3
    assert dist["unique_token_sequence_count"] == 3


def test_missing_token_ids_degrades_gracefully_without_fake_1_0(
    tmp_path: Path,
) -> None:
    """When token_ids and logprobs are absent, report text/assertion metrics only and leave token/logprob metrics None."""
    suite = validate_badcase_spec(
        {
            "version": 1,
            "cases": [
                {
                    "case_id": "no-tokens",
                    "attempts": 3,
                    "payload": {
                        "messages": [{"role": "user", "content": "q"}],
                        "temperature": 0,
                    },
                    "assert": {"exact": "42"},
                }
            ],
        }
    )

    def handler(
        path: str, body: dict[str, Any], headers: dict[str, str], seq: int
    ) -> tuple[int, Any]:
        return 200, _chat_resp("42")  # No token_ids, no logprobs

    with _FlakyMockServer(handler) as srv:
        summary = asyncio.run(
            run_flaky_matrix(
                suite,
                base_url=srv.base_url,
                result_dir=tmp_path / "no_toks",
                concurrency_levels=[1],
            )
        )

    assert summary["status"] == "complete"
    assert summary["passed"] is True
    assert summary["exit_code"] == 0
    det = summary["buckets"][0]["determinism"]
    assert det["token_match_rate"] is None
    assert det["min_token_match_rate"] is None
    assert det["token_exact_match_rate"] is None
    assert det["first_divergence"] is None
    assert det["length_diff"] is None
    assert det["logprob_drift"]["max_abs_logprob_diff"] is None
    assert det["logprob_drift"]["within_tolerance"] is None
    assert det["exact_match_basis"] == "text"
    assert det["exact_match_rate"] == pytest.approx(1.0)
    assert det["text_exact_match_rate"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 5. Reusable count_faults_by_type & multi-turn + CLI + examples + redaction
# ---------------------------------------------------------------------------


def test_count_faults_by_type_mixed_rows_and_buckets() -> None:
    rows = [
        # Concurrency 1: 1 ok, 1 assertion_failed
        {
            "attempt_id": "c1-a1",
            "request_id": "req-1",
            "case_id": "case-a",
            "round": 1,
            "attempt": 1,
            "max_concurrency": 1,
            "status": "ok",
            "passed": True,
            "failure_type": "ok",
            "assertions": [{"rule": "exact", "passed": True, "failure_type": "ok"}],
        },
        {
            "attempt_id": "c1-a2",
            "request_id": "req-2",
            "case_id": "case-a",
            "round": 1,
            "attempt": 2,
            "max_concurrency": 1,
            "status": "ok",
            "passed": False,
            "failure_type": "assertion_failed",
            "assertions": [
                {
                    "rule": "exact",
                    "passed": False,
                    "failure_type": "assertion_failed",
                    "expected_summary": "42",
                    "actual_summary": "43",
                    "detail": "exact mismatch",
                }
            ],
        },
        # Concurrency 8: 1 HTTP 503, 1 TimeoutError, 1 unverifiable, 1 skipped, 1 checker_error, 1 ok
        {
            "attempt_id": "c8-a1",
            "request_id": "req-3",
            "case_id": "case-a",
            "round": 1,
            "attempt": 1,
            "max_concurrency": 8,
            "status": "error",
            "passed": None,
            "failure_type": "request_error",
            "http_status": 503,
            "error_message": "HTTP 503",
            "assertions": [
                {"rule": "request", "passed": None, "failure_type": "request_error"}
            ],
        },
        {
            "attempt_id": "c8-a2",
            "request_id": "req-4",
            "case_id": "case-a",
            "round": 1,
            "attempt": 2,
            "max_concurrency": 8,
            "status": "error",
            "passed": None,
            "failure_type": "request_error",
            "http_status": None,
            "error_message": "TimeoutError: request timed out",
            "assertions": [
                {"rule": "request", "passed": None, "failure_type": "request_error"}
            ],
        },
        {
            "attempt_id": "c8-a3",
            "request_id": "req-5",
            "case_id": "case-a",
            "round": 1,
            "attempt": 3,
            "max_concurrency": 8,
            "status": "ok",
            "passed": None,
            "failure_type": "unverifiable",
            "assertions": [
                {
                    "rule": "token_ids",
                    "passed": None,
                    "failure_type": "unverifiable",
                    "detail": "response lacks token_ids",
                }
            ],
        },
        {
            "attempt_id": "c8-a4",
            "request_id": "req-6",
            "case_id": "case-a",
            "round": 1,
            "attempt": 4,
            "max_concurrency": 8,
            "status": "skipped",
            "passed": None,
            "failure_type": "skipped",
            "assertions": [],
        },
        {
            "attempt_id": "c8-a5",
            "request_id": "req-7",
            "case_id": "case-a",
            "round": 1,
            "attempt": 5,
            "max_concurrency": 8,
            "status": "error",
            "passed": None,
            "failure_type": "checker_error",
            "assertions": [
                {
                    "rule": "custom_checker",
                    "passed": None,
                    "failure_type": "checker_error",
                }
            ],
        },
        {
            "attempt_id": "c8-a6",
            "request_id": "req-8",
            "case_id": "case-a",
            "round": 1,
            "attempt": 6,
            "max_concurrency": 8,
            "status": "ok",
            "passed": True,
            "failure_type": "ok",
            "assertions": [{"rule": "exact", "passed": True, "failure_type": "ok"}],
        },
    ]

    res = count_faults_by_type(
        rows, planned_by_concurrency={1: 2, 8: 7}, planned_attempts=9
    )
    assert res["concurrency_levels"] == [1, 8]
    d = res["denominators"]
    assert d["planned_attempts"] == 9
    assert d["sent_attempts"] == 8
    assert d["missing_attempts"] == 1
    assert d["passed_attempts"] == 2
    assert d["assertion_failed_attempts"] == 1
    assert d["valid_attempts"] == 3
    assert d["request_errors"] == 2
    assert d["timeout_errors"] == 1
    assert d["checker_errors"] == 1
    assert d["unverifiable_attempts"] == 1
    assert d["skipped_attempts"] == 1
    assert d["assertion_failure_ratio"] == "1/3"
    assert d["assertion_failure_rate"] == pytest.approx(1.0 / 3.0)

    # HTTP/network errors are NEVER counted in rule failure denominators
    assert res["by_rule"]["exact"]["valid_judge_count"] == 3
    assert res["by_rule"]["exact"]["failed_count"] == 1
    assert res["by_rule"]["exact"]["failure_ratio"] == "1/3"
    assert res["by_rule"]["exact"]["first_failure_sample"]["attempt_id"] == "c1-a2"

    assert res["by_rule"]["token_ids"]["valid_judge_count"] == 0
    assert res["by_rule"]["token_ids"]["unverifiable_count"] == 1
    assert res["by_rule"]["token_ids"]["failure_rate"] is None

    assert res["by_failure_type"]["request_error"]["attempt_ids"] == ["c8-a1", "c8-a2"]
    assert res["by_failure_type"]["assertion_failed"]["attempt_ids"] == ["c1-a2"]

    # Isolated concurrency buckets
    assert res["by_concurrency"][1]["denominators"]["assertion_failure_ratio"] == "1/2"
    assert res["by_concurrency"][8]["denominators"]["assertion_failure_ratio"] == "0/1"
    assert res["by_concurrency"][8]["denominators"]["missing_attempts"] == 1
    assert res["by_concurrency"][8]["denominators"]["request_errors"] == 2


def test_multiturn_flaky_and_cli_and_no_secret_leak(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    yaml_path = tmp_path / "mt_flaky.yaml"
    yaml_path.write_text(
        """
version: 1
name: mt-flaky
cases:
  - case_id: mt-01
    priority: P0
    attempts: 2
    turns:
      - user: "step 1"
        assert:
          exact: "ready"
      - user: "step 2"
        assert:
          exact: "done"
""",
        encoding="utf-8",
    )

    secret_key = "sk-super-secret-do-not-leak-999"

    def handler(
        path: str, body: dict[str, Any], headers: dict[str, str], seq: int
    ) -> tuple[int, Any]:
        msgs = body.get("messages") or []
        if len(msgs) == 1:
            # First attempt fails turn 0, second attempt succeeds turn 0
            if seq == 1:
                return 200, _chat_resp("not-ready")
            return 200, _chat_resp("ready")
        return 200, _chat_resp("done")

    out_dir = tmp_path / "cli_out"
    with _FlakyMockServer(handler) as srv:
        exit_code = flaky_cli_main(
            [
                str(yaml_path),
                "--base-url",
                srv.base_url,
                "--api-key",
                secret_key,
                "--repeat",
                "1",
                "--concurrency-levels",
                "1",
                "--result-dir",
                str(out_dir),
                "--format",
                "json",
            ]
        )
        # Attempt 1 aborted on turn 0 (so 1 request), attempt 2 ran turn 0 + turn 1 (2 requests) -> 3 requests total
        assert len(srv.requests) == 3

    assert exit_code == 1
    captured = capsys.readouterr().out
    assert secret_key not in captured
    summary = json.loads(captured)
    assert summary["status"] == "complete"
    assert summary["passed"] is False
    assert summary["counts"]["assertion_failed_attempts"] == 1
    assert summary["counts"]["passed_attempts"] == 1
    assert summary["counts"]["assertion_failure_ratio"] == "1/2"

    summary_disk = (out_dir / "summary.json").read_text(encoding="utf-8")
    cases_disk = (out_dir / "details" / "cases.jsonl").read_text(encoding="utf-8")
    assert secret_key not in summary_disk
    assert secret_key not in cases_disk
    # Raw user prompt text should not leak into summary.json
    assert "step 1" not in summary_disk


def test_example_flaky_yaml_loads_and_runs_cli_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    example_yaml = repo_root / "examples" / "badcases" / "flaky.yaml"
    suite = load_badcase_file(example_yaml)
    assert len(suite.cases) == 3

    def handler(
        path: str, body: dict[str, Any], headers: dict[str, str], seq: int
    ) -> tuple[int, Any]:
        user_msg = body["messages"][-1]["content"]
        if "6 * 7" in user_msg:
            return 200, _chat_resp("42", token_ids=[19, 17])
        if "JSON" in user_msg:
            return 200, _chat_resp('{"status": "ok"}', token_ids=[1, 2, 3])
        return 200, _chat_resp(f"hello-{seq}", token_ids=[5, seq])

    out_dir = tmp_path / "example_out"
    with _FlakyMockServer(handler) as srv:
        code = flaky_cli_main(
            [
                str(example_yaml),
                "--base-url",
                srv.base_url,
                "--repeat",
                "1",
                "--concurrency-levels",
                "1",
                "2",
                "--result-dir",
                str(out_dir),
                "--format",
                "text",
            ]
        )

    assert code == 0
    out_text = capsys.readouterr().out
    assert "Flaky Run: status=complete passed=True exit_code=0" in out_text
    assert "distribution_observation:" in out_text
