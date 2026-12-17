import json

import pytest

from ai_infra_bench.cli import main as cli_main
from ai_infra_bench.utils import draw
from ai_infra_bench.utils.draw import (
    export_metric_tables_html,
    render_metric_tables_html,
)


def _metrics(label, throughput, concurrency=1, ttft=10, dynamic_summary=False):
    summary_title = (
        f"Benchmark Summary ({label} 2026-08-28 12:00:00)"
        if dynamic_summary
        else "Benchmark Summary"
    )
    return {
        "label": label,
        "max_concurrency": concurrency,
        summary_title: [
            {"Metric": "Max concurrency", "Value": str(concurrency)},
            {
                "Metric": "Mean finished requests per second",
                "Value": f"{throughput / 10} req/s",
            },
            {"Metric": "Duration", "Value": f"{concurrency * 2} s"},
            {"Metric": "Output throughput", "Value": f"{throughput} tokens/s"},
            {
                "Metric": "Total cached tokens device",
                "Value": "20 (25.00%) tokens",
            },
        ],
        "Latency & Token Metrics": [
            {"Metric": "TTFT", "Mean": str(ttft), "P99": str(ttft * 2), "Unit": "ms"}
        ],
        "Finish Reason Statistics": [
            {"Finish reason": "stop", "Requests": 2, "Percentage": "100.00%"}
        ],
        "Spec Tokens Statistics": [
            {"Metric": "Total Spec Correct Drafts Histogram", "Value": [1, 2, 1]}
        ],
    }


def test_export_metric_tables_html_from_jsonl(tmp_path):
    source = tmp_path / "metrics.jsonl"
    source.write_text(
        "\n".join(
            json.dumps(
                _metrics(
                    label,
                    throughput,
                    concurrency,
                    ttft,
                    dynamic_summary=label == "run-a",
                )
            )
            for label, throughput, concurrency, ttft in (
                ("run-a", 100, 1, 10),
                ("run-a", 180, 2, 18),
                ("run-b", 120, 1, 12),
                ("run-b", 210, 2, 21),
            )
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "comparison.html"

    result = export_metric_tables_html(source, output, sample_size=1, seed=7)

    assert result == output
    document = output.read_text(encoding="utf-8")
    assert "https://cdn.plot.ly/plotly-2.35.2.min.js" in document
    assert "Randomize" in document
    assert "Export selected HTML" in document
    assert "AI Infra Bench &copy; 2026" in document
    assert 'id="label-select"' in document
    assert 'id="metric-select"' not in document
    assert '"selected_labels":["run-b"]' in document

    data_start = document.index('<script id="metrics-data" type="application/json">')
    data_start = document.index(">", data_start) + 1
    data_end = document.index("</script>", data_start)
    page_data = json.loads(document[data_start:data_end])
    assert page_data["labels"] == ["run-a", "run-b"]
    categories = {category["name"]: category for category in page_data["categories"]}
    summary_metrics = {
        metric["name"]: metric for metric in categories["Benchmark Summary"]["metrics"]
    }
    assert summary_metrics["Output throughput"]["series"]["run-a"] == [
        {"x": 1.0, "y": 100.0, "concurrency": 1.0},
        {"x": 2.0, "y": 180.0, "concurrency": 2.0},
    ]
    assert "Total cached tokens device / Ratio" in summary_metrics
    latency_names = {
        metric["name"] for metric in categories["Latency & Token Metrics"]["metrics"]
    }
    assert latency_names == {"TTFT / Mean", "TTFT / P99"}
    histogram_names = {
        metric["name"] for metric in categories["Spec Tokens Statistics"]["metrics"]
    }
    assert histogram_names == {
        "Total Spec Correct Drafts Histogram / bin 0",
        "Total Spec Correct Drafts Histogram / bin 1",
        "Total Spec Correct Drafts Histogram / bin 2",
    }


def test_export_metric_tables_html_accepts_mapping_and_validates_sample_size(tmp_path):
    output = tmp_path / "comparison.html"

    export_metric_tables_html(_metrics("single", 100), output)

    assert output.exists()
    assert "single" in output.read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="sample_size must be >= 1"):
        export_metric_tables_html([], output, sample_size=0)


def test_dashboard_defaults_to_all_labels_and_groups_metrics(tmp_path):
    records = [_metrics("run-a", 100), _metrics("run-b", 120)]
    for record in records:
        record["Latency & Token Metrics"].extend(
            [
                {"Metric": "Prompt tokens", "Mean": "64", "Unit": "tokens"},
                {"Metric": "Cached tokens", "Mean": "16", "Unit": "tokens"},
            ]
        )
    output = tmp_path / "comparison.html"

    export_metric_tables_html(records, output)

    document = output.read_text(encoding="utf-8")
    assert 'id="sample-size"' not in document
    assert 'id="label-chips"' in document
    assert 'id="xaxis-tabs"' in document
    assert 'id="stat-tabs"' in document
    assert "Trade-off & Pareto Frontier" in document
    assert 'className = "metric-title"' in document
    assert "groupMetrics" in document
    data_start = document.index('<script id="metrics-data" type="application/json">')
    data_start = document.index(">", data_start) + 1
    data_end = document.index("</script>", data_start)
    page_data = json.loads(document[data_start:data_end])
    assert page_data["selected_labels"] == ["run-a", "run-b"]

    metrics = {
        metric["name"]: metric
        for category in page_data["categories"]
        for metric in category["metrics"]
    }
    assert metrics["TTFT / Mean"]["sections"] == ["Latency"]
    assert metrics["Prompt tokens / Mean"]["sections"] == ["Token Usage"]
    assert metrics["Cached tokens / Mean"]["sections"] == ["Cache"]
    assert metrics["Duration"]["sections"] == ["Overview"]
    assert metrics["Output throughput"]["sections"] == ["Overview"]
    assert metrics["Mean finished requests per second"]["sections"] == ["Overview"]
    assert metrics["Total cached tokens device"]["sections"] == ["Cache"]
    assert metrics["Total cached tokens device"]["unit"] == "tokens"
    assert "Max concurrency" not in metrics


def test_plot_metrics_command_uses_default_output_path(tmp_path, capsys):
    metrics_path = tmp_path / "metrics.jsonl"
    metrics_path.write_text(json.dumps(_metrics("run-a", 100)) + "\n", encoding="utf-8")

    assert draw.main([str(metrics_path), "--sample-size", "1", "--seed", "7"]) == 0

    output_path = metrics_path.with_suffix(".html")
    assert output_path.exists()
    assert str(output_path) in capsys.readouterr().out


def test_cli_dispatches_plot_metrics(monkeypatch):
    calls = []
    monkeypatch.setattr(draw, "main", lambda argv: calls.append(argv) or 0)

    assert cli_main(["plot-metrics", "metrics.jsonl", "-o", "metrics.html"]) == 0
    assert calls == [["metrics.jsonl", "-o", "metrics.html"]]


def test_export_metric_tables_html_reports_invalid_jsonl_line(tmp_path):
    source = tmp_path / "metrics.jsonl"
    source.write_text('{"label": "ok"}\nnot-json\n', encoding="utf-8")

    with pytest.raises(ValueError, match=r"metrics\.jsonl:2: invalid JSON"):
        export_metric_tables_html(source, tmp_path / "comparison.html")


def test_export_metric_tables_html_rejects_non_object_records(tmp_path):
    source = tmp_path / "metrics.json"
    source.write_text('[{"label": "ok"}, 3]', encoding="utf-8")

    with pytest.raises(ValueError, match=r"record 2 must be a JSON/YAML object"):
        export_metric_tables_html(source, tmp_path / "comparison.html")


def test_legacy_timestamp_labels_are_grouped_and_repeats_are_averaged(tmp_path):
    output = tmp_path / "comparison.html"
    records = [
        _metrics("server(2026-08-16 10:00:00)", 100, concurrency=2),
        _metrics("server(2026-08-16 10:00:01)", 120, concurrency=2),
        _metrics("server(2026-08-16 10:00:02)", 180, concurrency=4),
    ]

    export_metric_tables_html(records, output)

    document = output.read_text(encoding="utf-8")
    data_start = document.index('<script id="metrics-data" type="application/json">')
    data_start = document.index(">", data_start) + 1
    data_end = document.index("</script>", data_start)
    page_data = json.loads(document[data_start:data_end])
    assert page_data["labels"] == ["server"]
    summary = page_data["categories"][0]
    throughput = next(
        metric for metric in summary["metrics"] if metric["name"] == "Output throughput"
    )
    assert throughput["series"]["server"] == [
        {"x": 2.0, "y": 110.0, "concurrency": 2.0},
        {"x": 4.0, "y": 180.0, "concurrency": 4.0},
    ]


def test_plot_metrics_reads_yaml_and_filters_by_labels(tmp_path):
    from ai_infra_bench.performance.bench_utils import handle_outputs
    from ai_infra_bench.performance.struct import OutputMetric

    yaml_a = tmp_path / "sglang.yaml"
    yaml_b = tmp_path / "vllm.yaml"
    for path, label, qps, tokens in (
        (yaml_a, "sglang-fp8", 4.0, 200),
        (yaml_a, "sglang-fp8", 8.0, 380),
        (yaml_a, "sglang-bf16", 4.0, 150),
        (yaml_b, "vllm-fp8", 4.0, 190),
    ):
        handle_outputs(
            [
                OutputMetric(
                    success=True,
                    ttft_ms=35.0,
                    latency_ms=400.0,
                    prompt_tokens=64,
                    completion_tokens=tokens,
                    finish_reason="stop",
                )
            ],
            duration_s=1.0,
            max_concurrency=None,
            request_rate=qps,
            metric_path=str(path),
            label=label,
            peak_concurrency=12,
        )

    out_html = tmp_path / "filtered.html"
    rc = draw.main(
        [
            str(yaml_a),
            str(yaml_b),
            "--labels",
            "sglang-fp8",
            "vllm-fp8",
            "-o",
            str(out_html),
        ]
    )
    assert rc == 0
    doc = out_html.read_text(encoding="utf-8")
    data_start = doc.index('<script id="metrics-data" type="application/json">')
    data_start = doc.index(">", data_start) + 1
    data_end = doc.index("</script>", data_start)
    page_data = json.loads(doc[data_start:data_end])

    assert page_data["labels"] == ["sglang-fp8", "vllm-fp8"]
    assert "sglang-bf16" not in page_data["labels"]
    assert page_data["default_x_mode"] == "qps"

    summary_metrics = {m["name"]: m for m in page_data["categories"][0]["metrics"]}
    assert summary_metrics["Output throughput"]["series"]["sglang-fp8"] == [
        {"x": 4.0, "y": 200.0, "concurrency": 12.0, "qps": 4.0},
        {"x": 8.0, "y": 380.0, "concurrency": 12.0, "qps": 8.0},
    ]

    with pytest.raises(ValueError, match="no records matched --labels"):
        export_metric_tables_html(
            yaml_a, tmp_path / "none.html", labels_filter=["nonexistent"]
        )


def test_plot_metrics_includes_storage_tokens_and_skips_storage_backend_label(tmp_path):
    from ai_infra_bench.performance.bench_utils import handle_outputs
    from ai_infra_bench.performance.struct import OutputMetric

    yaml_path = tmp_path / "l3.yaml"
    json_path = tmp_path / "l3.json"
    output = OutputMetric(
        success=True,
        ttft_ms=20.0,
        latency_ms=100.0,
        prompt_tokens=101,
        completion_tokens=10,
        cached_tokens=80,
        cached_tokens_device=10,
        cached_tokens_host=20,
        cached_tokens_storage=50,
        cached_tokens_storage_backend="3fs",
        finish_reason="stop",
    )
    for path in (yaml_path, json_path):
        handle_outputs(
            [output],
            duration_s=1.0,
            max_concurrency=2,
            request_rate=float("inf"),
            metric_path=str(path),
            label="hicache-l3",
        )

    for source in (yaml_path, json_path):
        out_html = tmp_path / f"{source.stem}_{source.suffix.lstrip('.')}.html"
        export_metric_tables_html(source, out_html)
        doc = out_html.read_text(encoding="utf-8")
        data_start = doc.index('<script id="metrics-data" type="application/json">')
        data_start = doc.index(">", data_start) + 1
        data_end = doc.index("</script>", data_start)
        page_data = json.loads(doc[data_start:data_end])

        summary_metrics = {m["name"]: m for m in page_data["categories"][0]["metrics"]}
        assert summary_metrics["Total cached tokens storage"]["sections"] == ["Cache"]
        assert summary_metrics["Total cached tokens storage"]["series"][
            "hicache-l3"
        ] == [{"x": 2.0, "y": 50.0, "concurrency": 2.0}]
        assert "Cache storage backend" not in summary_metrics
        assert page_data["runs"][0]["storage_backend"] == "3fs"


def test_dashboard_includes_modern_comparison_controls_and_a11y_hooks(tmp_path):
    output = tmp_path / "report.html"
    export_metric_tables_html([_metrics("baseline", 100), _metrics("fp8", 140)], output)
    doc = output.read_text(encoding="utf-8")

    assert '<meta name="color-scheme" content="light dark">' in doc
    assert "light-dark(" in doc
    assert 'id="baseline-select"' in doc
    assert 'id="slo-ttft"' in doc
    assert 'id="slo-tpot"' in doc
    assert 'id="log-y-toggle"' in doc
    assert 'id="chart-style-tabs"' in doc
    assert 'commandfor="run-ledger-table"' in doc
    assert 'command="--sort"' in doc
    assert "computeParetoHull" in doc
    assert "renderCacheHierarchyPanel" in doc
    assert "renderFinishReasonPanel" in doc


def test_render_metric_tables_html_embed_options_and_empty():
    doc = render_metric_tables_html(
        [_metrics("run-a", 100), _metrics("run-b", 150)],
        title="Embedded Compare",
        default_baseline="run-a",
        default_stat="P95",
        embed=True,
        frame_id="frame-test",
        plotly_script_src="/assets/plotly.min.js",
        default_theme="dark",
    )
    assert '<html lang="en" class="aib-embed">' in doc
    assert '<meta name="color-scheme" content="dark">' in doc
    assert 'src="/assets/plotly.min.js"' in doc
    assert "aib-plot-metrics-height" in doc

    data_start = doc.index('<script id="metrics-data" type="application/json">')
    data_start = doc.index(">", data_start) + 1
    data_end = doc.index("</script>", data_start)
    page_data = json.loads(doc[data_start:data_end])
    assert page_data["default_baseline"] == "run-a"
    assert page_data["default_stat"] == "P95"
    assert page_data["embed"] is True
    assert page_data["frame_id"] == "frame-test"

    empty_doc = render_metric_tables_html([], title="Empty Plot", embed=True)
    assert "Empty Plot" in empty_doc
    empty_start = empty_doc.index('<script id="metrics-data" type="application/json">')
    empty_start = empty_doc.index(">", empty_start) + 1
    empty_end = empty_doc.index("</script>", empty_start)
    empty_data = json.loads(empty_doc[empty_start:empty_end])
    assert empty_data["labels"] == []
    assert empty_data["runs"] == []
