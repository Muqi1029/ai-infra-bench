import io

import pytest

from ai_infra_bench.correctness import hidden_states, logits


def test_logits_extract_compare_and_mae():
    ref = logits.extract_logprobs(
        "http://ref",
        {
            "choices": [
                {
                    "logprobs": {
                        "content": [
                            {
                                "token": "a",
                                "logprob": -0.1,
                                "top_logprobs": [{"token": "a", "logprob": -0.1}],
                            }
                        ]
                    }
                }
            ]
        },
    )
    tgt = logits.extract_logprobs(
        "http://tgt",
        {
            "choices": [
                {
                    "logprobs": {
                        "content": [
                            {
                                "token": "a",
                                "logprob": -0.105,
                                "top_logprobs": [{"token": "a", "logprob": -0.105}],
                            }
                        ]
                    }
                }
            ]
        },
    )
    cmp_res = logits.compare_results(ref, tgt, rtol=0.0, atol=0.01)
    assert cmp_res.passed is True
    assert abs(cmp_res.mean_selected_diff - 0.005) < 1e-9


def test_hidden_states_shared_args_and_comparison(monkeypatch):
    monkeypatch.setattr(
        "ai_infra_bench.correctness.common.sys.stdin",
        io.StringIO("stdin prompt"),
    )
    args = hidden_states.parse_args(
        [
            "--base-url",
            "http://127.0.0.1:30000",
            "--model",
            "demo",
            "--prompt",
            "-",
            "--output-len",
            "2",
        ]
    )
    payload = hidden_states.build_payload(args)
    assert payload["model"] == "demo"
    assert payload["max_tokens"] == 2
    assert payload["messages"] == [{"role": "user", "content": "stdin prompt"}]

    ref = hidden_states.extract_hidden_states(
        "http://ref", {"choices": [{"hidden_states": [[1.0, 0.0]]}]}
    )
    tgt = hidden_states.extract_hidden_states(
        "http://tgt", {"choices": [{"hidden_states": [[1.001, 0.0]]}]}
    )
    cmp_res = hidden_states.compare_results(ref, tgt, rtol=0.0, atol=0.01)
    assert cmp_res.passed is True
    assert cmp_res.cosine_similarity > 0.999


def _chat_resp(items):
    return {"choices": [{"logprobs": {"content": items}}]}


def test_logits_token_aligned_vs_strict_rank_and_bytes_identity():
    ref = logits.extract_logprobs(
        "http://ref",
        _chat_resp(
            [
                {
                    "token": "A",
                    "logprob": -0.1,
                    "top_logprobs": [
                        {"token": "A", "logprob": -0.1},
                        {"token": "B", "logprob": -2.8},
                        {"token": "C", "logprob": -2.801},
                    ],
                }
            ]
        ),
    )
    # Near-tie swap between Rank 2 and Rank 3 (true numerical drift = 0.001)
    tgt = logits.extract_logprobs(
        "http://tgt",
        _chat_resp(
            [
                {
                    "token": "A",
                    "logprob": -0.1,
                    "top_logprobs": [
                        {"token": "A", "logprob": -0.1},
                        {"token": "C", "logprob": -2.8},
                        {"token": "B", "logprob": -2.801},
                    ],
                }
            ]
        ),
    )
    aligned = logits.compare_results(ref, tgt, rtol=0.0, atol=0.01)
    assert aligned.passed is True
    assert aligned.max_top_diff == pytest.approx(0.001, abs=1e-9)
    assert aligned.top_k_overlap_rate == 1.0
    assert aligned.rank_match_rate == 0.0
    assert aligned.max_kl_div is not None and aligned.max_kl_div < 1e-4

    strict = logits.compare_results(ref, tgt, rtol=0.0, atol=0.01, strict_rank=True)
    assert strict.passed is False
    assert strict.top_tokens_match is False

    # Partial UTF-8 replacement character tokens with distinct bytes must not collide
    ref_bytes = logits.extract_logprobs(
        "http://ref",
        _chat_resp(
            [
                {
                    "token": "\ufffd",
                    "bytes": [228, 189],
                    "logprob": -0.2,
                    "top_logprobs": [
                        {"token": "\ufffd", "bytes": [228, 189], "logprob": -0.2}
                    ],
                }
            ]
        ),
    )
    tgt_bytes = logits.extract_logprobs(
        "http://tgt",
        _chat_resp(
            [
                {
                    "token": "\ufffd",
                    "bytes": [228, 190],
                    "logprob": -0.2,
                    "top_logprobs": [
                        {"token": "\ufffd", "bytes": [228, 190], "logprob": -0.2}
                    ],
                }
            ]
        ),
    )
    cmp_bytes = logits.compare_results(ref_bytes, tgt_bytes, rtol=0.0, atol=0.01)
    assert cmp_bytes.passed is False
    assert cmp_bytes.tokens_match is False


def test_logits_prob_atol_kl_tol_and_non_finite_guard():
    ref = logits.extract_logprobs(
        "http://ref",
        _chat_resp(
            [
                {
                    "token": "A",
                    "logprob": -0.05,
                    "top_logprobs": [
                        {"token": "A", "logprob": -0.05},
                        {"token": "B", "logprob": -3.2},
                        {"token": "C", "logprob": -7.0},
                    ],
                }
            ]
        ),
    )
    # Tail token C drops out of Top-3 (exp(-7.0) ≈ 0.0009), replaced by D at -7.1
    tgt = logits.extract_logprobs(
        "http://tgt",
        _chat_resp(
            [
                {
                    "token": "A",
                    "logprob": -0.051,
                    "top_logprobs": [
                        {"token": "A", "logprob": -0.051},
                        {"token": "B", "logprob": -3.25},
                        {"token": "D", "logprob": -7.1},
                    ],
                }
            ]
        ),
    )
    lp_cmp = logits.compare_results(ref, tgt, rtol=0.0, atol=0.01)
    assert lp_cmp.passed is False

    prob_cmp = logits.compare_results(ref, tgt, rtol=0.0, atol=0.01, prob_atol=0.01)
    assert prob_cmp.passed is True
    assert prob_cmp.max_prob_diff is not None and prob_cmp.max_prob_diff < 0.002
    assert prob_cmp.max_kl_div is not None and prob_cmp.max_kl_div < 0.01
    assert prob_cmp.max_js_div is not None and prob_cmp.max_js_div >= 0.0

    # Strict KL tolerance catches distribution shift
    kl_fail = logits.compare_results(
        ref, tgt, rtol=0.0, atol=0.01, prob_atol=0.01, kl_tol=1e-6
    )
    assert kl_fail.passed is False

    # NaN / -inf must always fail and report non_finite_count
    nan_tgt = logits.extract_logprobs(
        "http://nan",
        _chat_resp(
            [
                {
                    "token": "A",
                    "logprob": float("nan"),
                    "top_logprobs": [{"token": "A", "logprob": float("nan")}],
                }
            ]
        ),
    )
    nan_cmp = logits.compare_results(ref, nan_tgt, rtol=0.0, atol=1.0)
    assert nan_cmp.passed is False
    assert nan_cmp.non_finite_count == 2


def test_logits_tracks_first_divergence_and_pre_divergence_metrics():
    ref = logits.extract_logprobs(
        "http://ref",
        _chat_resp(
            [
                {
                    "token": "t0",
                    "logprob": -0.10,
                    "top_logprobs": [{"token": "t0", "logprob": -0.10}],
                },
                {
                    "token": "t1",
                    "logprob": -0.20,
                    "top_logprobs": [{"token": "t1", "logprob": -0.20}],
                },
                {
                    "token": "t2",
                    "logprob": -0.70,
                    "top_logprobs": [{"token": "t2", "logprob": -0.70}],
                },
                {
                    "token": "t3",
                    "logprob": -0.15,
                    "top_logprobs": [{"token": "t3", "logprob": -0.15}],
                },
            ]
        ),
    )
    tgt = logits.extract_logprobs(
        "http://tgt",
        _chat_resp(
            [
                {
                    "token": "t0",
                    "logprob": -0.101,
                    "top_logprobs": [{"token": "t0", "logprob": -0.101}],
                },
                {
                    "token": "t1",
                    "logprob": -0.202,
                    "top_logprobs": [{"token": "t1", "logprob": -0.202}],
                },
                {
                    "token": "alt",
                    "logprob": -0.69,
                    "top_logprobs": [{"token": "alt", "logprob": -0.69}],
                },
                {
                    "token": "diff",
                    "logprob": -2.50,
                    "top_logprobs": [{"token": "diff", "logprob": -2.50}],
                },
            ]
        ),
    )
    cmp_res = logits.compare_results(ref, tgt, rtol=0.0, atol=0.01)
    assert cmp_res.first_divergence_pos == 2
    assert cmp_res.pre_divergence_max_abs_diff == pytest.approx(0.002, abs=1e-9)
    assert cmp_res.token_diffs[0].post_divergence is False
    assert cmp_res.token_diffs[2].post_divergence is False
    assert cmp_res.token_diffs[3].post_divergence is True

    serialized = logits.serialize_comparison(cmp_res, rtol=0.0, atol=0.01)
    assert serialized["first_divergence_pos"] == 2
    assert serialized["pre_divergence_max_abs_diff"] == pytest.approx(0.002, abs=1e-9)
    assert serialized["positions"][3]["post_divergence"] is True


def test_logits_offline_golden_ref_and_teacher_forcing_http(tmp_path):
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    received = []
    drift_mode = {"delta": 0.0}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, payload))
            d = drift_mode["delta"]

            if self.path == "/v1/completions":
                if payload.get("echo"):
                    forced = payload["prompt"]
                    body = {
                        "choices": [
                            {
                                "text": forced + "!",
                                "logprobs": {
                                    "tokens": ["Hello", " world", " ok", "!"],
                                    "token_logprobs": [None, -0.5 + d, -0.2 + d, -0.1],
                                    "top_logprobs": [
                                        None,
                                        {" world": -0.5 + d, " there": -1.5},
                                        {" ok": -0.2 + d, " yes": -2.0},
                                        {"!": -0.1},
                                    ],
                                },
                            }
                        ]
                    }
                else:
                    body = {"choices": [{"text": " ok"}]}
            else:
                body = _chat_resp(
                    [
                        {
                            "token": "Paris",
                            "bytes": [80, 97, 114, 105, 115],
                            "logprob": -0.05 + d,
                            "top_logprobs": [
                                {
                                    "token": "Paris",
                                    "bytes": [80, 97, 114, 105, 115],
                                    "logprob": -0.05 + d,
                                },
                                {
                                    "token": "Lyon",
                                    "bytes": [76, 121, 111, 110],
                                    "logprob": -3.1,
                                },
                            ],
                        }
                    ]
                )
            encoded = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        # 1. Save offline golden reference (generate mode) & verify single-endpoint metric-path
        golden_yaml = tmp_path / "golden.yaml"
        single_metric = tmp_path / "single.json"
        rc = logits.main(
            [
                "--base-url",
                url,
                "--prompt",
                "Capital of France:",
                "--save-ref",
                str(golden_yaml),
                "--metric-path",
                str(single_metric),
                "--no-color",
            ]
        )
        assert rc == 0
        assert golden_yaml.exists()
        assert single_metric.exists()

        # 2. Replay offline golden against aligned target -> PASS
        drift_mode["delta"] = 0.002
        rc = logits.main(
            [
                "--ref-file",
                str(golden_yaml),
                "--base-url",
                url,
                "--atol",
                "0.01",
                "--no-color",
            ]
        )
        assert rc == 0

        # 3. Replay offline golden against drifted target -> FAIL
        drift_mode["delta"] = 0.25
        rc = logits.main(
            [
                "--ref-file",
                str(golden_yaml),
                "--base-url",
                url,
                "--atol",
                "0.01",
                "--no-color",
            ]
        )
        assert rc == 1

        # 4. Teacher-forcing save-ref -> ref-file roundtrip
        drift_mode["delta"] = 0.0
        tf_golden = tmp_path / "tf_golden.json"
        rc = logits.main(
            [
                "--base-url",
                url,
                "--teacher-forcing",
                "--prompt",
                "Hello world",
                "--max-tokens",
                "2",
                "--save-ref",
                str(tf_golden),
                "--no-color",
            ]
        )
        assert rc == 0
        ref_res, saved_payload = logits.load_reference(tf_golden)
        assert ref_res.mode == "teacher-forcing"
        assert ref_res.forced_text == "Hello world ok"
        # Leading BOS (None) and trailing extra generated token ("!") both trimmed -> 2 scored positions
        assert [t.token for t in ref_res.tokens] == [" world", " ok"]
        assert saved_payload["echo"] is True

        # Replay teacher-forcing golden against drifted target
        drift_mode["delta"] = 0.001
        tf_metrics = tmp_path / "tf_metrics.json"
        rc = logits.main(
            [
                "--ref-file",
                str(tf_golden),
                "--base-url",
                url,
                "--atol",
                "0.01",
                "--metric-path",
                str(tf_metrics),
                "--no-color",
            ]
        )
        assert rc == 0
        saved_cmp = json.loads(tf_metrics.read_text(encoding="utf-8"))
        assert saved_cmp[0]["mode"] == "teacher-forcing"
        assert saved_cmp[0]["total_positions"] == 2
        assert saved_cmp[0]["passed"] is True

        # 5. Prompt-only teacher-forcing (--completion "") skips generation request
        received.clear()
        rc = logits.main(
            [
                "--base-urls",
                url,
                url,
                "--teacher-forcing",
                "--prompt",
                "Hello world",
                "--completion",
                "",
                "--only-diff",
                "--no-color",
            ]
        )
        assert rc == 0
        assert len(received) == 2
        assert all(
            path == "/v1/completions" and p.get("echo") is True for path, p in received
        )
        assert all(p["prompt"] == "Hello world" for _, p in received)
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)


def test_logits_cli_validation_echo_clamping_eos_trim_and_cjk_table():
    # Mutually exclusive / invalid flag combinations
    for bad_args in (
        ["--base-url", "http://a", "--completion", "x"],
        ["--base-url", "http://a", "--ref-file", "r.json", "--prompt", "hi"],
        ["--base-url", "http://a", "--ref-file", "r.json", "--teacher-forcing"],
        ["--base-url", "http://a", "--ref-file", "r.json", "--save-ref", "o.json"],
        ["--base-url", "http://a", "--only-diff", "--show-all"],
    ):
        with pytest.raises(SystemExit) as exc:
            logits.parse_args(bad_args)
        assert exc.value.code == 2

    # Echo payload clamps max_tokens > 1 and preserves forced_text / echo / logprobs
    echo_p = logits.build_teacher_forcing_echo_payload(
        "fixed text",
        top_logprobs=5,
        override_payload='{"max_tokens": 64, "prompt": "ignored", "echo": false, "seed": 7}',
    )
    assert echo_p["prompt"] == "fixed text"
    assert echo_p["max_tokens"] == 1
    assert echo_p["echo"] is True
    assert echo_p["logprobs"] == 5
    assert echo_p["seed"] == 7

    echo_zero = logits.build_teacher_forcing_echo_payload(
        "fixed text",
        top_logprobs=3,
        override_payload='{"max_tokens": 0}',
    )
    assert echo_zero["max_tokens"] == 0

    # Trailing EOS token with empty decoded text is trimmed via usage token counts
    eos_resp = {
        "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        "choices": [
            {
                "text": "Hello world",  # EOS decoded as ""
                "logprobs": {
                    "tokens": ["Hello", " ", "world", "<|eos|>"],
                    "token_logprobs": [None, -0.4, -0.2, -0.05],
                    "top_logprobs": [
                        None,
                        {" ": -0.4},
                        {"world": -0.2},
                        {"<|eos|>": -0.05},
                    ],
                },
            }
        ],
    }
    extracted = logits.extract_logprobs(
        "http://eos",
        eos_resp,
        mode="teacher-forcing",
        endpoint="/v1/completions",
        forced_text="Hello world",
    )
    assert [t.token for t in extracted.tokens] == [" ", "world"]

    # CJK table rows align to identical terminal display widths
    table = logits._format_aligned_table(
        ["Pos", "Token", "Val"],
        [["0", '"你好"', "0.01"], ["1", '"ab"', "0.02"]],
        right_align_cols=(0, 2),
    )
    line_widths = {logits._display_width(line) for line in table.splitlines()}
    assert len(line_widths) == 1


def test_logits_p1_cli_validation_thinking_seed_and_finish_reason():
    for bad_args in (
        ["--base-url", "http://a", "--model", "m1", "--models", "m2"],
        ["--base-urls", "http://a", "http://b", "--models", "m1", "m2", "m3"],
        ["--base-urls", "http://a", "http://b", "--api-keys", "k1", "k2", "k3"],
        ["--base-url", "http://a", "--prompt", "hi", "--probe-suite"],
        ["--base-url", "http://a", "--payload-path", "p.json", "--input-len", "16"],
        [
            "--base-url",
            "http://a",
            "--input-len",
            "16",
            "--teacher-forcing",
            "--completion",
            "x",
        ],
        ["--base-url", "http://a", "--raw-prompt", "--input-len", "16"],
        ["--base-urls", "http://a", "http://b", "--check-cache-consistency"],
        ["--base-url", "http://a", "--check-batch-invariance", "--batch-size", "1"],
        ["--base-url", "http://a", "--enable-thinking", "--disable-thinking"],
        ["--base-url", "http://a", "--ref-file", "r.json", "--enable-thinking"],
    ):
        with pytest.raises(SystemExit) as exc:
            logits.parse_args(bad_args)
        assert exc.value.code == 2

    # Thinking flags + seed propagation
    args_on = logits.parse_args(
        ["--base-url", "http://a", "--enable-thinking", "--seed", "42"]
    )
    p_on = logits.build_payload(args_on)
    assert p_on["chat_template_kwargs"] == {"thinking": True, "enable_thinking": True}
    assert p_on["thinking"] == {"type": "enabled"}
    assert p_on["seed"] == 42

    args_off = logits.parse_args(["--base-url", "http://a", "--disable-thinking"])
    p_off = logits.build_payload(args_off)
    assert p_off["chat_template_kwargs"] == {
        "enable_thinking": False,
        "thinking": False,
    }
    assert p_off["thinking"] == {"type": "disabled"}
    assert p_off["seed"] == 0

    # Abnormal finish_reason ("abort" / "error") must fail comparison even if logprobs match
    ok_resp = {
        "choices": [
            {
                "finish_reason": "stop",
                "logprobs": {
                    "content": [
                        {
                            "token": "ok",
                            "logprob": -0.1,
                            "top_logprobs": [{"token": "ok", "logprob": -0.1}],
                        }
                    ]
                },
            }
        ]
    }
    abort_resp = {
        "choices": [
            {
                "finish_reason": "abort",
                "logprobs": {
                    "content": [
                        {
                            "token": "ok",
                            "logprob": -0.1,
                            "top_logprobs": [{"token": "ok", "logprob": -0.1}],
                        }
                    ]
                },
            }
        ]
    }
    ref = logits.extract_logprobs("http://ref", ok_resp)
    tgt = logits.extract_logprobs("http://tgt", abort_resp)
    cmp_res = logits.compare_results(ref, tgt, rtol=0.0, atol=0.01)
    assert cmp_res.has_failed_finish_reason is True
    assert cmp_res.passed is False
    ser = logits.serialize_comparison(cmp_res, rtol=0.0, atol=0.01)
    assert ser["ref_finish_reason"] == "stop"
    assert ser["tgt_finish_reason"] == "abort"
    assert ser["has_failed_finish_reason"] is True


def test_logits_p1_models_keys_auto_discover_suites_and_self_checks(tmp_path):
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    events = []
    state = {
        "call_count": 0,
        "flush_404_on_sgl": False,
        "cache_drift": 0.0,
        "batch_drift": 0.0,
        "in_flight": 0,
        "max_in_flight": 0,
    }
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/v1/models":
                body = {"data": [{"id": "auto-served-model"}]}
                encoded = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            payload = json.loads(raw) if raw else {}
            auth = self.headers.get("Authorization")

            if self.path in ("/flush_cache", "/reset_prefix_cache"):
                events.append((self.path, auth, payload))
                if self.path == "/flush_cache" and state["flush_404_on_sgl"]:
                    self.send_response(404)
                    self.end_headers()
                    return
                encoded = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
                return

            with lock:
                state["in_flight"] += 1
                state["max_in_flight"] = max(state["max_in_flight"], state["in_flight"])
                call_idx = state["call_count"]
                state["call_count"] += 1
            try:
                events.append((self.path, auth, payload))
                delta = 0.0
                if state["cache_drift"] and call_idx % 2 == 1:
                    delta = state["cache_drift"]
                if state["batch_drift"] and call_idx >= 1:
                    delta = state["batch_drift"]

                if self.path == "/v1/completions":
                    if payload.get("echo"):
                        prompt = payload["prompt"]
                        if isinstance(prompt, list):
                            toks = [f"tok{i}" for i in range(len(prompt))] + ["<eos>"]
                            lps = [None] + [-0.3 + delta] * (len(prompt) - 1) + [-0.1]
                            tops = (
                                [None]
                                + [
                                    {f"tok{i}": -0.3 + delta}
                                    for i in range(1, len(prompt))
                                ]
                                + [{"<eos>": -0.1}]
                            )
                            body = {
                                "usage": {
                                    "prompt_tokens": len(prompt),
                                    "completion_tokens": 1,
                                },
                                "choices": [
                                    {
                                        "finish_reason": "length",
                                        "text": "",
                                        "logprobs": {
                                            "tokens": toks,
                                            "token_logprobs": lps,
                                            "top_logprobs": tops,
                                        },
                                    }
                                ],
                            }
                        else:
                            body = {
                                "choices": [
                                    {
                                        "finish_reason": "length",
                                        "text": str(prompt) + "!",
                                        "logprobs": {
                                            "tokens": ["P0", "P1", "!"],
                                            "token_logprobs": [
                                                None,
                                                -0.25 + delta,
                                                -0.1,
                                            ],
                                            "top_logprobs": [
                                                None,
                                                {"P1": -0.25 + delta, "alt": -2.0},
                                                {"!": -0.1},
                                            ],
                                        },
                                    }
                                ]
                            }
                    else:
                        body = {
                            "choices": [
                                {
                                    "finish_reason": "stop",
                                    "text": "ok",
                                    "logprobs": {
                                        "tokens": ["ok"],
                                        "token_logprobs": [-0.2 + delta],
                                        "top_logprobs": [
                                            {"ok": -0.2 + delta, "no": -2.5}
                                        ],
                                    },
                                }
                            ]
                        }
                else:
                    body = {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "logprobs": {
                                    "content": [
                                        {
                                            "token": "Hi",
                                            "logprob": -0.1 + delta,
                                            "top_logprobs": [
                                                {
                                                    "token": "Hi",
                                                    "logprob": -0.1 + delta,
                                                },
                                                {"token": "Hey", "logprob": -2.5},
                                            ],
                                        }
                                    ]
                                },
                            }
                        ]
                    }

                encoded = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
            finally:
                with lock:
                    state["in_flight"] -= 1

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        # 1. Per-endpoint --models and --api-keys
        events.clear()
        rc = logits.main(
            [
                "--base-urls",
                url,
                url,
                "--models",
                "m-bf16",
                "m-fp8",
                "--api-keys",
                "key-1",
                "key-2",
                "--no-color",
            ]
        )
        assert rc == 0
        seen_pairs = {(auth, p.get("model")) for _, auth, p in events}
        assert seen_pairs == {("Bearer key-1", "m-bf16"), ("Bearer key-2", "m-fp8")}

        # 2. Auto-discover /v1/models when --model/--models omitted, without locking model in golden ref
        events.clear()
        auto_ref = tmp_path / "auto_ref.yaml"
        rc = logits.main(["--base-url", url, "--save-ref", str(auto_ref), "--no-color"])
        assert rc == 0
        assert events[0][2]["model"] == "auto-served-model"
        _, saved_payload = logits.load_reference(auto_ref)
        assert "model" not in saved_payload

        # 3. --probe-suite --num-prompts 3 -> v2 golden save & replay
        suite_ref = tmp_path / "suite_ref.json"
        suite_metrics = tmp_path / "suite_metrics.json"
        rc = logits.main(
            [
                "--base-url",
                url,
                "--probe-suite",
                "--num-prompts",
                "3",
                "--save-ref",
                str(suite_ref),
                "--no-color",
            ]
        )
        assert rc == 0
        loaded_suite = logits.load_reference_suite(suite_ref)
        assert len(loaded_suite) == 3
        assert [r.case_name for r, _ in loaded_suite] == [
            "en_factual",
            "zh_cjk",
            "math_step",
        ]

        rc = logits.main(
            [
                "--ref-file",
                str(suite_ref),
                "--base-url",
                url,
                "--metric-path",
                str(suite_metrics),
                "--no-color",
            ]
        )
        assert rc == 0
        suite_report = json.loads(suite_metrics.read_text(encoding="utf-8"))
        assert suite_report[0]["passed"] is True
        assert suite_report[0]["passed_cases"] == 3
        assert suite_report[0]["total_cases"] == 3

        # 4. --payload-path mixed chat & raw completion JSONL
        batch_jsonl = tmp_path / "batch.jsonl"
        batch_jsonl.write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "name": "chat_case",
                            "messages": [{"role": "user", "content": "hi"}],
                        }
                    ),
                    json.dumps({"name": "raw_case", "prompt": "Complete me:"}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        events.clear()
        rc = logits.main(
            [
                "--base-urls",
                url,
                url,
                "--payload-path",
                str(batch_jsonl),
                "--model",
                "demo",
                "--no-color",
            ]
        )
        assert rc == 0
        paths = [path for path, _, _ in events]
        assert paths.count("/v1/chat/completions") == 2
        assert paths.count("/v1/completions") == 2

        # 5. --raw-prompt and --input-len (generate + teacher-forcing token-ID echo)
        events.clear()
        rc = logits.main(
            [
                "--base-urls",
                url,
                url,
                "--raw-prompt",
                "--prompt",
                "Raw prompt text",
                "--model",
                "demo",
                "--no-color",
            ]
        )
        assert rc == 0
        assert all(path == "/v1/completions" for path, _, _ in events)

        events.clear()
        rc = logits.main(
            [
                "--base-urls",
                url,
                url,
                "--input-len",
                "12",
                "--seed",
                "7",
                "--teacher-forcing",
                "--model",
                "demo",
                "--no-color",
            ]
        )
        assert rc == 0
        assert len(events) == 2
        assert all(
            path == "/v1/completions"
            and p.get("echo") is True
            and isinstance(p.get("prompt"), list)
            and len(p["prompt"]) == 12
            for path, _, p in events
        )

        # 6. --check-cache-consistency (tests vLLM /reset_prefix_cache fallback & drift detection)
        events.clear()
        state["call_count"] = 0
        state["flush_404_on_sgl"] = True
        state["cache_drift"] = 0.0
        rc = logits.main(
            [
                "--base-url",
                url,
                "--check-cache-consistency",
                "--model",
                "demo",
                "--no-color",
            ]
        )
        assert rc == 0
        flush_paths = [p for p, _, _ in events if "cache" in p]
        assert flush_paths == ["/flush_cache", "/reset_prefix_cache"]

        state["call_count"] = 0
        state["cache_drift"] = 0.25
        rc = logits.main(
            [
                "--base-url",
                url,
                "--check-cache-consistency",
                "--model",
                "demo",
                "--atol",
                "0.01",
                "--no-color",
            ]
        )
        assert rc == 1
        state["cache_drift"] = 0.0
        state["flush_404_on_sgl"] = False

        # 7. --check-batch-invariance (BS=1 vs BS=4)
        events.clear()
        state["call_count"] = 0
        state["batch_drift"] = 0.0
        rc = logits.main(
            [
                "--base-url",
                url,
                "--check-batch-invariance",
                "--batch-size",
                "4",
                "--model",
                "demo",
                "--no-color",
            ]
        )
        assert rc == 0
        # 1 baseline + 4 concurrent batch requests = 5 POST requests
        assert len(events) == 5

        state["call_count"] = 0
        state["batch_drift"] = 0.3
        rc = logits.main(
            [
                "--base-url",
                url,
                "--check-batch-invariance",
                "--batch-size",
                "4",
                "--model",
                "demo",
                "--atol",
                "0.01",
                "--no-color",
            ]
        )
        assert rc == 1
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
