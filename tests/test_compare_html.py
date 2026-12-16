"""Tests for T11: standalone offline HTML comparison report."""

from __future__ import annotations

import json
import re

import pytest

from ai_infra_bench.cli import main as cli_main
from ai_infra_bench.compare import compare
from ai_infra_bench.compare_html import render_comparison_html
from ai_infra_bench.result import append_result_record
from tests.test_compare import _dataset_record, _logits_capture_record, _perf_record


def _extract_embedded_json(html_doc: str) -> dict:
    marker = '<script id="comparison-data" type="application/json">'
    start = html_doc.index(marker) + len(marker)
    end = html_doc.index("</script>", start)
    return json.loads(html_doc[start:end])


def test_offline_html_report_zero_external_assets_matches_json_and_escapes_xss(
    tmp_path,
):
    xss_base = 'base<script>alert("xss")</script>&"v1'
    xss_cand = "cand</script><img src=x onerror=alert(1)>"

    base_file = tmp_path / "base.jsonl"
    cand_file = tmp_path / "cand.jsonl"
    out_html = tmp_path / "comparison.html"
    out_json = tmp_path / "comparison.json"

    append_result_record(
        base_file, _perf_record(label=xss_base, output_tps=100.0, ttft_p95=10.0)
    )
    append_result_record(
        base_file,
        _dataset_record(
            label=xss_base,
            accuracy=0.90,
            samples=[
                {
                    "sample_id": "q1",
                    "round": 1,
                    "status": "correct",
                    "is_right": True,
                    "is_failed": False,
                },
            ],
        ),
    )
    append_result_record(
        base_file,
        _logits_capture_record(
            label=xss_base,
            tokens=[
                {
                    "token": "Hi",
                    "logprob": -0.1,
                    "top_logprobs": [{"token": "Hi", "logprob": -0.1}],
                }
            ],
        ),
    )

    append_result_record(
        cand_file, _perf_record(label=xss_cand, output_tps=120.0, ttft_p95=15.0)
    )
    append_result_record(
        cand_file,
        _dataset_record(
            label=xss_cand,
            accuracy=0.80,
            samples=[
                {
                    "sample_id": "q1",
                    "round": 1,
                    "status": "wrong",
                    "is_right": False,
                    "is_failed": False,
                },
            ],
        ),
    )
    append_result_record(
        cand_file,
        _logits_capture_record(
            label=xss_cand,
            tokens=[
                {
                    "token": "Hi",
                    "logprob": -0.102,
                    "top_logprobs": [{"token": "Hi", "logprob": -0.102}],
                }
            ],
        ),
    )

    assert (
        cli_main(
            [
                "compare",
                str(base_file),
                str(cand_file),
                "--format",
                "json",
                "-o",
                str(out_json),
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "compare",
                str(base_file),
                str(cand_file),
                "--format",
                "html",
                "-o",
                str(out_html),
            ]
        )
        == 0
    )

    doc = out_html.read_text(encoding="utf-8")
    expected_json = json.loads(out_json.read_text(encoding="utf-8"))

    # 1. Zero external network resource URLs
    assert "http://" not in doc
    assert "https://" not in doc
    assert "cdn.plot.ly" not in doc

    # 2. Safe XSS escaping (no raw script injection in HTML or JSON script block)
    assert '<script>alert("xss")</script>' not in doc
    assert "<img src=x onerror=alert(1)>" not in doc
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in doc

    # 3. Embedded data matches JSON 1:1
    embedded = _extract_embedded_json(doc)
    assert embedded == expected_json

    # 4. Non-color symbols & accessibility semantics present
    assert "▲ IMPROVED" in doc
    assert "▼ REGRESSED" in doc
    assert "✓ PASS" in doc
    assert "✗ FAIL" in doc
    assert 'meta name="color-scheme" content="light dark"' in doc
    assert 'role="tablist"' in doc
    assert 'role="tabpanel"' in doc
    assert "hidden" in doc and "until-found" in doc


def test_offline_html_displays_missing_and_unmatched_items():
    res = compare(
        [_perf_record(label="b", concurrency=1, output_tps=100.0)],
        [
            _perf_record(label="c", concurrency=1, output_tps=110.0),
            _perf_record(label="c", concurrency=8, output_tps=400.0),
        ],
    )
    doc = render_comparison_html(res)
    embedded = _extract_embedded_json(doc)
    assert embedded["verdict"] == "incomplete"
    assert len(embedded["unmatched"]) == 1
    assert "UNCONFIGURED" in doc
    assert "Unmatched / Missing Workloads" in doc
