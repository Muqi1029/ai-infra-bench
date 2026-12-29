from __future__ import annotations

import http.server
import json
import threading
from pathlib import Path
from typing import Any

from ai_infra_bench.cli import main as aib_main
from ai_infra_bench.correctness import weights


def _make_dump(
    *,
    engine_sha: str = "e" * 64,
    ranks: list[dict[str, Any]] | None = None,
    success: bool = True,
    message: str | None = None,
) -> dict[str, Any]:
    if ranks is None:
        ranks = [
            {
                "parallelism_info": [
                    {
                        "rank": 0,
                        "tp_rank": 0,
                        "dp_rank": 0,
                        "pp_rank": 0,
                        "role": "target",
                    },
                    {
                        "rank": 0,
                        "tp_rank": 0,
                        "dp_rank": 0,
                        "pp_rank": 0,
                        "role": "draft",
                    },
                ],
                "per_gpu_checksum": "a" * 64,
                "checksums": {
                    "model.layers.0.self_attn.q_proj.weight": "1" * 64,
                    "model.layers.0.engram.embed.weight": "2" * 64,
                    "draft.layers.0.mlp.weight": "3" * 64,
                },
            },
            {
                "parallelism_info": [
                    {
                        "rank": 1,
                        "tp_rank": 1,
                        "dp_rank": 0,
                        "pp_rank": 0,
                        "role": "target",
                    },
                ],
                "per_gpu_checksum": "b" * 64,
                "checksums": {
                    "model.layers.0.self_attn.q_proj.weight": "4" * 64,
                    "model.layers.0.engram.embed.weight": "5" * 64,
                },
            },
        ]
    payload: dict[str, Any] = {
        "success": success,
        "per_engine_checksum": engine_sha,
        "ranks": ranks,
    }
    if message is not None:
        payload["message"] = message
    return payload


class _MockServer:
    def __init__(self, response: dict[str, Any], *, token: str | None = None):
        self.response = response
        self.token = token
        self.requests: list[dict[str, Any]] = []
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n).decode("utf-8") if n else "{}"
                auth = self.headers.get("Authorization")
                parent.requests.append(
                    {"path": self.path, "auth": auth, "body": json.loads(raw)}
                )
                if parent.token and auth != f"Bearer {parent.token}":
                    self.send_response(403)
                    self.end_headers()
                    self.wfile.write(b'{"detail":"forbidden"}')
                    return
                body = json.dumps(parent.response).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):  # noqa: A002
                return

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2)


def test_compare_weights_pass_fail_and_gates():
    base = _make_dump()
    assert weights.compare_weights(
        base, _make_dump(), require_engram=True, require_draft=True
    )["passed"]

    cand = _make_dump(engine_sha="f" * 64)
    cand["ranks"][0]["per_gpu_checksum"] = "9" * 64
    cand["ranks"][0]["checksums"]["model.layers.0.engram.embed.weight"] = "8" * 64
    del cand["ranks"][0]["checksums"]["draft.layers.0.mlp.weight"]
    cand["ranks"][0]["checksums"]["model.layers.0.extra.weight"] = "7" * 64

    res = weights.compare_weights(base, cand)
    assert res["passed"] is False
    assert res["ranks"][0]["missing"] == ["draft.layers.0.mlp.weight"]
    assert res["ranks"][0]["extra"] == ["model.layers.0.extra.weight"]
    assert res["ranks"][0]["mismatched"][0]["group"] == "engram"
    assert res["ranks"][1]["passed"] is True

    plain = _make_dump(
        ranks=[
            {
                "parallelism_info": [
                    {
                        "rank": 0,
                        "tp_rank": 0,
                        "dp_rank": 0,
                        "pp_rank": 0,
                        "role": "target",
                    }
                ],
                "per_gpu_checksum": "a" * 64,
                "checksums": {"model.w": "1" * 64},
            }
        ]
    )
    assert weights.compare_weights(plain, plain)["passed"] is True
    assert weights.compare_weights(plain, plain, require_engram=True)["passed"] is False
    assert weights.compare_weights(plain, plain, require_draft=True)["passed"] is False
    assert (
        weights.compare_weights(_make_dump(success=False, message="err"), plain)[
            "passed"
        ]
        is False
    )


def test_cli_offline_compare_and_inspect(tmp_path: Path, capsys):
    base_p, cand_p = tmp_path / "base.json", tmp_path / "cand.json"
    base_p.write_text(json.dumps(_make_dump()), encoding="utf-8")

    cand = _make_dump(engine_sha="f" * 64)
    cand["ranks"][0]["per_gpu_checksum"] = "9" * 64
    cand["ranks"][0]["checksums"]["model.layers.0.self_attn.q_proj.weight"] = "0" * 64
    cand_p.write_text(json.dumps(cand), encoding="utf-8")

    assert (
        aib_main(
            ["verify-weights", str(base_p), str(cand_p), "--no-color", "--only-diff"]
        )
        == 1
    )
    out = capsys.readouterr().out
    assert "Weight Verification: base.json → cand.json" in out
    assert "model.layers.0.self_attn.q_proj.weight" in out
    assert "1 passing rank(s) hidden by --only-diff" in out

    assert aib_main(["verify-weights", str(base_p), str(cand_p), "--json"]) == 1
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["passed"] is False
    assert len(parsed["ranks"][0]["mismatched"]) == 1

    assert aib_main(["verify-sgl-weights", str(base_p), "--no-color"]) == 0
    assert "Weight Dump: base.json" in capsys.readouterr().out


def test_cli_dump_verify_live_and_errors(tmp_path: Path, capsys):
    dump_path = tmp_path / "baseline.json"
    cand_path = tmp_path / "candidate.json"
    save_dir = tmp_path / "live_saved"

    with (
        _MockServer(_make_dump(), token="check123") as srv_a,
        _MockServer(_make_dump(), token="check123") as srv_b,
    ):
        # 1. Dump single server (with /v1 suffix normalization)
        assert (
            aib_main(
                [
                    "verify-weights",
                    f"{srv_a.url}/v1",
                    "-o",
                    str(dump_path),
                    "-k",
                    "check123",
                    "--no-color",
                ]
            )
            == 0
        )
        assert dump_path.is_file()
        assert srv_a.requests[0]["path"] == "/weights_checker"
        assert srv_a.requests[0]["auth"] == "Bearer check123"
        capsys.readouterr()

        # 2. Saved file vs live server
        assert (
            aib_main(
                [
                    "verify-weights",
                    str(dump_path),
                    f"127.0.0.1:{srv_b.port}",
                    "-o",
                    str(cand_path),
                    "-k",
                    "check123",
                    "--require-engram",
                    "--require-draft",
                    "--json",
                ]
            )
            == 0
        )
        assert cand_path.is_file()
        assert json.loads(capsys.readouterr().out)["passed"] is True

        # 3. Live vs live with --save-dir
        assert (
            aib_main(
                [
                    "verify-weights",
                    srv_a.url,
                    srv_b.url,
                    "-k",
                    "check123",
                    "--save-dir",
                    str(save_dir),
                    "--no-color",
                ]
            )
            == 0
        )
        assert (save_dir / "baseline.json").is_file()
        assert (save_dir / "candidate.json").is_file()
        assert "PASS" in capsys.readouterr().out

        # 4. Swapped URL + file and HTTP 403 return exit code 2
        assert (
            aib_main(["verify-weights", srv_a.url, str(dump_path), "--no-color"]) == 2
        )
        assert aib_main(["verify-weights", srv_a.url, "-k", "wrong", "--no-color"]) == 2
        assert "HTTP 403" in capsys.readouterr().err
