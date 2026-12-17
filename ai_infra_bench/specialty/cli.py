"""CLI entry point for built-in engine specialty tests (A02)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from ai_infra_bench.specialty.generators import (
    A04_COMPATIBLE_GROUPS,
    DEFAULT_BOUNDARY_THRESHOLDS,
    GROUP_ALIASES,
    ISOLATED_ONLY_GROUPS,
    SPECIALTY_GROUPS,
    export_badcases_yaml,
    generate_specialty_cases,
    resolve_groups,
)
from ai_infra_bench.specialty.runner import (
    SpecialtyConfigError,
    SpecialtyRunConfig,
    execute_specialty_suite,
    load_specialty_config,
)
from ai_infra_bench.utils.req import sanitize_url


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {value!r}") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def _nonneg_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {value!r}") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return parsed


def _positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid number: {value!r}") from exc
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be > 0")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    valid_group_choices = sorted(set(SPECIALTY_GROUPS) | set(GROUP_ALIASES))
    parser = argparse.ArgumentParser(
        prog="aib specialty",
        description="Run built-in inference engine specialty test groups.",
    )
    parser.add_argument(
        "config",
        nargs="?",
        default=None,
        help="Optional path to specialty YAML configuration file",
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=valid_group_choices,
        default=None,
        help="Specialty scenario group(s) to run (default: all)",
    )
    parser.add_argument(
        "--list-groups",
        action="store_true",
        help="List built-in specialty groups with A04 concurrency compatibility and exit",
    )
    parser.add_argument(
        "--export-badcases",
        type=Path,
        default=None,
        help="Export generated A01-compatible badcase YAML to this path and exit if --offline-export",
    )
    parser.add_argument(
        "--offline-export",
        action="store_true",
        help="Only generate and export badcases without running HTTP requests",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        type=sanitize_url,
        help="Target endpoint base URL (default: http://127.0.0.1:30000)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Bearer API key (default: OPENAI_API_KEY or EMPTY)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional model name (auto-discovered via /v1/models when omitted)",
    )
    parser.add_argument(
        "--metrics-url",
        default=None,
        help="Optional Prometheus /metrics URL (defaults to <base_url>/metrics probe)",
    )
    parser.add_argument(
        "--endpoint",
        choices=["/v1/chat/completions", "/v1/completions"],
        default=None,
        help="Default generation endpoint for applicable groups (default: /v1/chat/completions)",
    )
    parser.add_argument(
        "--override-payload",
        default=None,
        help="Optional JSON object overriding top-level request fields",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Deterministic random seed (default: 42)",
    )
    parser.add_argument(
        "--request-timeout",
        type=_positive_float,
        default=None,
        help="Per-request HTTP timeout in seconds (default: 60.0)",
    )
    parser.add_argument(
        "--no-flush-cache",
        action="store_true",
        help="Skip best-effort /flush_cache before prefix_cache checks",
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=None,
        help="Concurrent batch size for batch_invariance (default: 4)",
    )
    parser.add_argument(
        "--require-telemetry",
        action="store_true",
        help="Treat missing cache-hit or co-batch server telemetry as incomplete (exit_code=2)",
    )
    parser.add_argument(
        "--boundary-thresholds",
        nargs="+",
        type=_positive_int,
        default=None,
        help="Boundary thresholds for N-1/N/N+1 generation (default: 128 256 4096)",
    )
    parser.add_argument(
        "--boundary-mode",
        choices=["prompt", "total"],
        default=None,
        help="Boundary length mode: 'prompt' or 'total' (prompt + output_budget)",
    )
    parser.add_argument(
        "--output-budget",
        type=_positive_int,
        default=None,
        help="Output token budget reserved for boundary tests (default: 16)",
    )
    parser.add_argument(
        "--template-overhead-tokens",
        type=_nonneg_int,
        default=None,
        help="Fallback chat template token overhead when /tokenize is unavailable (default: 0)",
    )
    parser.add_argument(
        "--context-limit",
        type=_positive_int,
        default=None,
        help="Explicit context length limit for overflow N+1 rejection checks",
    )
    parser.add_argument(
        "--use-token-ids",
        action="store_true",
        help="Use exact token-ID prompts on /v1/completions for boundary checks",
    )
    parser.add_argument(
        "--require-token-count",
        action="store_true",
        help="Require /tokenize or usage.prompt_tokens verification on boundary checks",
    )
    parser.add_argument(
        "--allow-truncation-on-overflow",
        action="store_true",
        help="Accept finish_reason='length' in addition to HTTP 4xx on context overflow",
    )
    parser.add_argument(
        "--spec-disabled-url",
        default=None,
        type=sanitize_url,
        help="Explicitly labeled speculative-disabled reference endpoint URL",
    )
    parser.add_argument(
        "--spec-enabled-url",
        default=None,
        type=sanitize_url,
        help="Explicitly labeled speculative-enabled target endpoint URL",
    )
    parser.add_argument(
        "--spec-disabled-artifact",
        default=None,
        help="Offline JSON/YAML response artifact for speculative-disabled reference",
    )
    parser.add_argument(
        "--spec-enabled-artifact",
        default=None,
        help="Offline JSON/YAML response artifact for speculative-enabled target",
    )
    parser.add_argument(
        "--spec-mode",
        choices=["deterministic", "sampling"],
        default=None,
        help="Speculative decoding comparison mode (default: deterministic)",
    )
    parser.add_argument(
        "--spec-samples",
        type=_positive_int,
        default=None,
        help="Number of samples in speculative sampling mode (default: 8)",
    )
    parser.add_argument(
        "--reference-tokenizer",
        default=None,
        help="Optional HuggingFace tokenizer ID/path (lazy-imported) for tokenizer reference ID check",
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=None,
        help="Output directory for summary.json and details/ (default: results/specialty/run)",
    )
    parser.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Stdout output format (default: text)",
    )
    return parser.parse_args(argv)


def _build_run_config(args: argparse.Namespace) -> SpecialtyRunConfig:
    if args.config is not None:
        cfg = load_specialty_config(args.config)
    else:
        cfg = SpecialtyRunConfig(
            api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"),
        )

    if args.groups is not None:
        cfg.groups = args.groups
    if args.base_url is not None:
        cfg.base_url = args.base_url
    if args.api_key is not None:
        cfg.api_key = args.api_key
    if args.model is not None:
        cfg.model = args.model
    if args.metrics_url is not None:
        cfg.metrics_url = args.metrics_url
    if args.endpoint is not None:
        cfg.endpoint = args.endpoint
    if args.override_payload is not None:
        cfg.override_payload = args.override_payload
    if args.seed is not None:
        cfg.seed = args.seed
    if args.request_timeout is not None:
        cfg.request_timeout_s = args.request_timeout
    if args.no_flush_cache:
        cfg.no_flush_cache = True
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.require_telemetry:
        cfg.require_telemetry = True
    if args.boundary_thresholds is not None:
        cfg.boundary_thresholds = tuple(args.boundary_thresholds)
    if args.boundary_mode is not None:
        cfg.boundary_mode = args.boundary_mode
    if args.output_budget is not None:
        cfg.output_budget = args.output_budget
    if args.template_overhead_tokens is not None:
        cfg.template_overhead_tokens = args.template_overhead_tokens
    if args.context_limit is not None:
        cfg.context_limit = args.context_limit
    if args.use_token_ids:
        cfg.use_token_ids = True
    if args.require_token_count:
        cfg.require_token_count = True
    if args.allow_truncation_on_overflow:
        cfg.allow_truncation_on_overflow = True
    if args.spec_disabled_url is not None:
        cfg.spec_disabled_url = args.spec_disabled_url
    if args.spec_enabled_url is not None:
        cfg.spec_enabled_url = args.spec_enabled_url
    if args.spec_disabled_artifact is not None:
        cfg.spec_disabled_artifact = args.spec_disabled_artifact
    if args.spec_enabled_artifact is not None:
        cfg.spec_enabled_artifact = args.spec_enabled_artifact
    if args.spec_mode is not None:
        cfg.spec_mode = args.spec_mode
    if args.spec_samples is not None:
        cfg.spec_samples = args.spec_samples
    if args.reference_tokenizer is not None:
        cfg.reference_tokenizer_id = args.reference_tokenizer
    return cfg


def _render_text(summary: dict[str, Any]) -> str:
    lines = [
        f"Specialty Suite: status={summary.get('status')} passed={summary.get('passed')} exit_code={summary.get('exit_code')}",
        f"Groups: {', '.join(summary.get('selected_groups') or [])}",
        f"A04-Compatible: {', '.join(summary.get('a04_compatible_groups') or []) or 'none'}",
        f"Isolated-Only: {', '.join(summary.get('isolated_only_groups') or []) or 'none'}",
    ]
    if summary.get("result_dir"):
        lines.append(f"Result Dir: {summary['result_dir']}")
    for grp_name, grp in (summary.get("groups") or {}).items():
        lines.append(
            f"  - {grp_name}: status={grp.get('status')} passed={grp.get('passed')} "
            f"counts={grp.get('counts')}"
        )
        for note in grp.get("notes") or []:
            lines.append(f"      note: {note}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    if args.list_groups:
        payload = {
            "groups": list(SPECIALTY_GROUPS),
            "aliases": {k: list(v) for k, v in GROUP_ALIASES.items()},
            "a04_compatible_groups": list(A04_COMPATIBLE_GROUPS),
            "isolated_only_groups": list(ISOLATED_ONLY_GROUPS),
            "default_boundary_thresholds": list(DEFAULT_BOUNDARY_THRESHOLDS),
        }
        if args.format == "json":
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print("Specialty Groups:")
            for grp in SPECIALTY_GROUPS:
                compat = (
                    "A04-compatible"
                    if grp in A04_COMPATIBLE_GROUPS
                    else "isolated-only"
                )
                print(f"  - {grp} ({compat})")
        return 0

    try:
        cfg = _build_run_config(args)
        selected = resolve_groups(cfg.groups)
    except (SpecialtyConfigError, ValueError) as exc:
        print(f"Specialty configuration error: {exc}", file=sys.stderr)
        return 2

    if args.export_badcases is not None:
        cases = generate_specialty_cases(
            selected,
            seed=cfg.seed,
            batch_size=cfg.batch_size,
            boundary_thresholds=cfg.boundary_thresholds,
            output_budget=cfg.output_budget,
            template_overhead_tokens=cfg.template_overhead_tokens,
            context_limit=cfg.context_limit,
            boundary_mode=cfg.boundary_mode,
            use_token_ids=cfg.use_token_ids,
            spec_mode=cfg.spec_mode,
            spec_samples=cfg.spec_samples,
            endpoint=cfg.endpoint,
        )
        out_path = export_badcases_yaml(cases, args.export_badcases)
        if args.offline_export:
            print(f"Exported badcases to {out_path}")
            return 0

    result_dir = (
        args.result_dir
        if args.result_dir is not None
        else Path("results")
        / "specialty"
        / (Path(args.config).stem if args.config else "run")
    )
    result_dir.mkdir(parents=True, exist_ok=True)
    details_dir = result_dir / "details"

    try:
        summary = asyncio.run(execute_specialty_suite(cfg, details_dir=details_dir))
    except SpecialtyConfigError as exc:
        print(f"Specialty configuration error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Specialty execution error: {exc}", file=sys.stderr)
        return 2

    summary["result_dir"] = str(result_dir)
    summary_file = result_dir / "summary.json"
    summary_file.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if args.format == "json":
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(_render_text(summary))
    return int(summary.get("exit_code", 2))


if __name__ == "__main__":
    raise SystemExit(main())
