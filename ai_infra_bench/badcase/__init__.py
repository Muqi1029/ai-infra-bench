"""Custom badcase definitions, assertions, execution, and offline gating."""

from __future__ import annotations

from ai_infra_bench.badcase.assertions import (
    AssertionResult,
    NormalizedResponse,
    evaluate_assertions,
    merge_streaming_tool_calls,
    normalize_chat_or_completion_response,
)
from ai_infra_bench.badcase.runner import compare_badcase_runs, execute_badcases
from ai_infra_bench.badcase.schema import (
    BadcaseConfigError,
    BadcaseSpec,
    BadcaseSuiteSpec,
    BadcaseTurnSpec,
    build_expected_manifest,
    load_badcase_file,
    redact_case_for_export,
    validate_badcase_spec,
)

__all__ = [
    "AssertionResult",
    "BadcaseConfigError",
    "BadcaseSpec",
    "BadcaseSuiteSpec",
    "BadcaseTurnSpec",
    "NormalizedResponse",
    "build_expected_manifest",
    "compare_badcase_runs",
    "evaluate_assertions",
    "execute_badcases",
    "load_badcase_file",
    "merge_streaming_tool_calls",
    "normalize_chat_or_completion_response",
    "redact_case_for_export",
    "validate_badcase_spec",
]
