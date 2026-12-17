"""Long-duration soak stability and post-burst recovery testing (Task A06)."""

from __future__ import annotations

from typing import Any

__all__ = [
    "SoakConfig",
    "SoakConfigError",
    "SoakResult",
    "parse_duration_seconds",
    "run_soak",
]


def __getattr__(name: str) -> Any:
    if name in {"SoakConfig", "SoakConfigError", "SoakResult", "run_soak"}:
        from ai_infra_bench.soak import runner

        return getattr(runner, name)
    if name == "parse_duration_seconds":
        from ai_infra_bench.soak import windowing

        return windowing.parse_duration_seconds
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
