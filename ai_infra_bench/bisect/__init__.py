"""Automated regression localization (``aib bisect``, A10)."""

from __future__ import annotations

__all__ = ["BisectConfigError", "main", "run_bisect"]


def __getattr__(name: str):
    if name in {"BisectConfigError", "run_bisect"}:
        from ai_infra_bench.bisect import runner

        return getattr(runner, name)
    if name == "main":
        from ai_infra_bench.bisect import cli

        return cli.main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
