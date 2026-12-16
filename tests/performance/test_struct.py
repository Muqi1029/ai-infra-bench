import json
from dataclasses import asdict

import pytest

from ai_infra_bench.performance import struct
from ai_infra_bench.performance.struct import FinishReason, OutputMetric, TextType
from ai_infra_bench.utils.table import (
    mean_value,
    percentile_value,
    percentiles_value,
    summarize_series,
)


def test_finish_reason_preserves_string_enum_behavior():
    assert FinishReason.STOP == "stop"
    assert str(FinishReason.STOP) == "stop"
    assert f"{FinishReason.STOP}" == "stop"
    assert json.dumps(FinishReason.STOP) == '"stop"'


def test_update_stream_output_matches_reference_clock_across_chunk_types(monkeypatch):
    # Fixed clock (seconds): start=10.0, then chunks at 10.05, 10.08, 10.12, 10.20, 10.25
    # Empty chunks must not consume clock ticks or emit ITL entries.
    clock_ticks = iter([10.05, 10.08, 10.12, 10.20, 10.25])
    monkeypatch.setattr(struct.time, "perf_counter", lambda: next(clock_ticks))

    metric = OutputMetric()
    start = 10.0

    # Empty chunk before first token is ignored
    metric.update_stream_output("", start, TextType.CONTENT)
    assert metric.ttft_ms == 0.0
    assert metric.itl_ms == []

    # 1st valid chunk: reasoning text -> sets TTFT = 50ms
    metric.update_stream_output("think ", start, TextType.REASONING)
    # Empty chunk mid-stream is ignored
    metric.update_stream_output("", start, TextType.CONTENT)
    # 2nd valid chunk: content -> ITL = 30ms
    metric.update_stream_output("hello", start, TextType.CONTENT)
    # 3rd valid chunk: content (may represent multiple tokens) -> ITL = 40ms
    metric.update_stream_output(" world!", start, TextType.CONTENT)
    # 4th valid chunk: tool call name -> ITL = 80ms
    metric.update_stream_output(
        [{"function": {"name": "calc"}}], start, TextType.TOOL_CALLS
    )
    # 5th valid chunk: tool call arguments -> ITL = 50ms
    metric.update_stream_output(
        [{"function": {"arguments": '{"x": 1}'}}], start, TextType.TOOL_CALLS
    )

    metric.latency_ms = 260.0
    metric.completion_tokens = 11

    assert metric.ttft_ms == pytest.approx(50.0)
    assert metric.itl_ms == pytest.approx([30.0, 40.0, 80.0, 50.0])
    assert metric.calculate_tpot_ms() == pytest.approx((260.0 - 50.0) / 10.0)
    assert metric.reasoning_content == "think "
    assert metric.content == "hello world!"
    assert "Function=calc" in metric.tool_calls
    assert '{"x": 1}' in metric.tool_calls
    # Internal tracking attribute must not leak into serialized dataclass dicts.
    assert "_last_stream_ms" not in asdict(metric)


def test_update_stream_output_matches_legacy_sum_formula_with_clock_jitter(monkeypatch):
    # Include identical and backward timestamps to ensure clamping matches legacy formula.
    elapsed_seconds = [0.015, 0.025, 0.025, 0.020, 0.040, 0.075]
    start = 100.0
    ticks = iter([start + s for s in elapsed_seconds])
    monkeypatch.setattr(struct.time, "perf_counter", lambda: next(ticks))

    metric = OutputMetric()
    for i in range(len(elapsed_seconds)):
        metric.update_stream_output(f"tok{i}", start, TextType.CONTENT)

    # Legacy reference calculation
    ref_ttft = 0.0
    ref_itl = []
    for s in elapsed_seconds:
        ms = s * 1000.0
        if ref_ttft == 0.0:
            ref_ttft = ms
        else:
            prev_ms = ref_ttft + sum(ref_itl)
            ref_itl.append(max(0.0, ms - prev_ms))

    assert metric.ttft_ms == pytest.approx(ref_ttft, rel=1e-12, abs=1e-12)
    assert metric.itl_ms == pytest.approx(ref_itl, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize(
    "values",
    [
        [],
        [42.0],
        [10, 20],
        [5.5, 1.2, 9.8, 3.3, 7.1, 2.0, 8.4],
    ],
)
def test_summarize_series_matches_individual_helpers(values):
    avg, pcts = summarize_series(values, (50, 90, 95, 99))
    assert avg == mean_value(values)
    assert pcts == percentiles_value(values, (50, 90, 95, 99))
    for p, actual in zip((50, 90, 95, 99), pcts):
        expected = percentile_value(values, p)
        if expected is None:
            assert actual is None
        else:
            assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)
