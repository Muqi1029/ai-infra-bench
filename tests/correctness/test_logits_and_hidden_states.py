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
