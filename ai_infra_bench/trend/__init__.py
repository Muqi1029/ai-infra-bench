"""Multi-version trend analysis package for offline CLI and Studio (A09)."""

from __future__ import annotations

from ai_infra_bench.trend.aggregator import (
    TrendVersionInput,
    build_trend_report,
    load_trend_version_from_path,
    summarize_trend,
    trend_version_from_studio_session,
    trend_versions_from_studio_sessions,
)
from ai_infra_bench.trend.report import (
    render_trend_json,
    render_trend_markdown,
    render_trend_text,
)

__all__ = [
    "TrendVersionInput",
    "build_trend_report",
    "load_trend_version_from_path",
    "render_trend_json",
    "render_trend_markdown",
    "render_trend_text",
    "summarize_trend",
    "trend_version_from_studio_session",
    "trend_versions_from_studio_sessions",
]
