"""Inference service configuration search (``aib tune``, Task A11)."""

from __future__ import annotations

from typing import Any

__all__ = [
    "CandidateOutcome",
    "PlannedCandidate",
    "TuneCandidateSpec",
    "TuneConfig",
    "TuneConfigError",
    "TuneResult",
    "build_dry_run_summary",
    "evaluate_candidate_records",
    "format_dry_run_text",
    "format_tune_report_text",
    "load_tune_config",
    "parse_tune_config",
    "plan_candidates",
    "rank_and_build_result",
    "run_tune",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from ai_infra_bench.tune import runner

        return getattr(runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
