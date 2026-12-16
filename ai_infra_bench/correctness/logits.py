"""Inspect and compare token log probabilities from OpenAI-compatible endpoints."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from ai_infra_bench.correctness.common import (
    DEFAULT_PROMPT,
    fetch_completions,
    nonnegative_float,
    positive_int,
    print_section,
    read_prompt_arg,
    should_use_color,
    status_badge,
    style,
    try_flush_cache,
)
from ai_infra_bench.correctness.logits_io import (
    _REF_SCHEMA_VERSION,
    _REF_SUITE_SCHEMA_VERSION,
    _extract_chat_logprobs,
    _extract_legacy_completion_logprobs,
    _parse_ref_entry,
    _round_opt,
    _serialize_ref_entry,
    _write_metrics_file,
    extract_logprobs,
    load_reference,
    load_reference_suite,
    save_reference,
    save_reference_suite,
    serialize_comparison,
    serialize_suite_comparison,
)
from ai_infra_bench.correctness.logits_math import (
    _KL_EPS,
    AlignedCandidate,
    ComparisonResult,
    LogProbResult,
    TokenDiff,
    TokenLogProb,
    TopLogProb,
    _compute_topk_divergences,
    _is_close,
    _parse_token_bytes,
    _safe_max,
    _safe_mean,
    _safe_prob,
    _tokens_equal,
    compare_results,
)
from ai_infra_bench.correctness.logits_report import (
    _DEFAULT_COMPACT_ROW_LIMIT,
    _DEFAULT_DETAIL_LIMIT,
    _display_width,
    _format_aligned_table,
    _number,
    _pad_cell,
    _print_check,
    _quoted,
    _sci,
    print_comparison,
    print_endpoint_summary,
    print_single_result,
    print_suite_comparison,
)
from ai_infra_bench.utils.io import read_requests
from ai_infra_bench.utils.req import add_request_args, prepare_payload

logger = logging.getLogger(__name__)

PROMPT = DEFAULT_PROMPT
PAYLOAD = {
    "messages": [{"role": "user", "content": PROMPT}],
    "temperature": 0.0,
    "max_tokens": 1,
    "logprobs": True,
    "top_logprobs": 3,
}

_RANDOM_TOKEN_UPPER_BOUND = 10_000

BUILTIN_PROBES: tuple[tuple[str, str], ...] = (
    (
        "en_factual",
        "Answer concisely in one sentence: why does floating-point addition fail associativity?",
    ),
    (
        "zh_cjk",
        "请用一句话简明解释大模型推理中 KV Cache 的核心作用。",
    ),
    (
        "math_step",
        "Compute 137 * 29 + 418 step by step and give the final integer.",
    ),
    (
        "code_python",
        "Write a short Python function `merge_intervals(intervals)` without extra commentary.",
    ),
    (
        "json_struct",
        'Return only a valid JSON object with keys "status", "count", and "tags" (a list of 3 strings).',
    ),
)


@dataclass(frozen=True)
class CaseSpec:
    name: str
    endpoint: str
    payload: dict[str, Any]
    mode: str = "generate"
    forced_text: Optional[str] = None
    prompt_text: Optional[str] = None


@dataclass(frozen=True)
class CaseExecution:
    name: str
    results: tuple[LogProbResult, ...]
    payload: dict[str, Any]
    compare_top_logprobs: bool
    note: Optional[str] = None


def _top_k(value: str) -> int:
    number = int(value)
    if not 1 <= number <= 20:
        raise argparse.ArgumentTypeError("must be between 1 and 20")
    return number


def parse_args(args: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="aib eval-logits", description=__doc__)
    add_request_args(parser, multiple_base_urls=True)
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help=(
            "Per-endpoint model names matching --base-urls (pass 1 shared model or "
            "one per endpoint; omit to auto-discover via /v1/models)"
        ),
    )
    parser.add_argument(
        "--api-keys",
        nargs="+",
        default=None,
        help="Per-endpoint Bearer tokens matching --base-urls (overrides --api-key)",
    )
    parser.add_argument(
        "--rtol",
        type=nonnegative_float,
        default=0.0,
        help="Relative tolerance for logprob comparison (default: %(default)s)",
    )
    parser.add_argument(
        "--atol",
        type=nonnegative_float,
        default=1e-2,
        help="Absolute tolerance for logprob comparison (default: %(default)s)",
    )
    parser.add_argument(
        "--prob-atol",
        type=nonnegative_float,
        default=None,
        help=(
            "Optional absolute tolerance in probability space |exp(lp_ref)-exp(lp_tgt)|; "
            "when set, replaces logprob atol/rtol gating and avoids low-prob tail false positives"
        ),
    )
    parser.add_argument(
        "--kl-tol",
        type=nonnegative_float,
        default=None,
        help="Optional maximum Top-K KL divergence D_KL(P_ref || P_tgt) per position",
    )
    parser.add_argument(
        "--strict-rank",
        action="store_true",
        help="Require exact rank-by-rank Top-K token ordering instead of token-aligned matching",
    )
    parser.add_argument(
        "--prompt", "--user-prompt", help="User prompt, or '-' to read from stdin"
    )
    parser.add_argument(
        "--raw-prompt",
        action="store_true",
        help="Send prompt directly to /v1/completions without chat template wrapping",
    )
    parser.add_argument(
        "--payload-path",
        type=str,
        default=None,
        help="JSON/JSONL file (or '-' for stdin) with one or more request payloads",
    )
    parser.add_argument(
        "--probe-suite",
        action="store_true",
        help="Run built-in multi-domain probe suite (EN, CJK, math, Python code, JSON)",
    )
    parser.add_argument(
        "--input-len",
        type=positive_int,
        default=None,
        help="Generate deterministic random token-ID prompt of this length via /v1/completions",
    )
    parser.add_argument(
        "--num-prompts",
        type=positive_int,
        default=None,
        help="Optional cap on the number of prompts executed from --payload-path or --probe-suite",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic seed for sampling requests and --input-len prompt generation (default: %(default)s)",
    )
    parser.add_argument(
        "--max-tokens",
        "--output-len",
        type=positive_int,
        default=PAYLOAD["max_tokens"],
        help="Maximum output tokens (default: %(default)s)",
    )
    parser.add_argument(
        "--top-logprobs",
        type=_top_k,
        default=PAYLOAD["top_logprobs"],
        help="Number of Top-K candidates to compare (default: %(default)s)",
    )
    thinking_group = parser.add_mutually_exclusive_group()
    thinking_group.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Explicitly enable reasoning/thinking mode in chat_template_kwargs",
    )
    thinking_group.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Explicitly disable reasoning/thinking mode in chat_template_kwargs",
    )
    parser.add_argument(
        "--teacher-forcing",
        "--echo",
        dest="teacher_forcing",
        action="store_true",
        help=(
            "Force-evaluate all endpoints on the exact same token sequence via "
            "/v1/completions (echo=true) to eliminate autoregressive divergence"
        ),
    )
    parser.add_argument(
        "--completion",
        type=str,
        default=None,
        help=(
            "Optional fixed continuation appended to prompt in --teacher-forcing mode "
            "(skips reference generation; pass '' to evaluate prompt tokens only)"
        ),
    )
    self_check_group = parser.add_mutually_exclusive_group()
    self_check_group.add_argument(
        "--check-cache-consistency",
        action="store_true",
        help=(
            "Single-endpoint self-check: flush cache then compare cold run vs "
            "prefix-cache-hit run to catch KV cache corruption"
        ),
    )
    self_check_group.add_argument(
        "--check-batch-invariance",
        action="store_true",
        help=(
            "Single-endpoint self-check: compare isolated BS=1 run vs concurrent "
            "BS=N run (--batch-size) to catch batch-size numerical drift"
        ),
    )
    parser.add_argument(
        "--no-flush-cache",
        action="store_true",
        help="Skip best-effort /flush_cache (/reset_prefix_cache) before --check-cache-consistency",
    )
    parser.add_argument(
        "--batch-size",
        type=positive_int,
        default=4,
        help="Concurrent batch size for --check-batch-invariance (default: %(default)s)",
    )
    parser.add_argument(
        "--save-ref",
        type=str,
        default=None,
        help="Save reference endpoint logprobs and payload to a golden .json/.yaml file",
    )
    parser.add_argument(
        "--ref-file",
        type=str,
        default=None,
        help="Compare target --base-urls against an offline golden reference .json/.yaml file",
    )
    display_group = parser.add_mutually_exclusive_group()
    display_group.add_argument(
        "--only-diff",
        action="store_true",
        help="Only display failed or diverged positions in terminal output",
    )
    display_group.add_argument(
        "--show-all",
        action="store_true",
        help="Display every position and expand Top-K details for all positions",
    )
    parser.add_argument(
        "--no-color", action="store_true", help="Disable ANSI colors in terminal output"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Log raw responses"
    )
    parser.add_argument(
        "--metric-path",
        type=str,
        help="Optional path to save logprob comparison (.json or .yaml)",
    )
    parser.add_argument(
        "--result-path",
        type=str,
        default=None,
        help="Optional path to append unified machine-readable JSONL result records",
    )
    parser.add_argument(
        "--label",
        type=str,
        default=None,
        help="Optional label describing this evaluation run",
    )
    parser.add_argument(
        "--service-version",
        type=str,
        default=None,
        help="Optional tested inference service version recorded in result metadata",
    )
    parser.add_argument(
        "--report-to",
        default=os.environ.get("AIB_REPORT_URL"),
        help="Optional AIB platform URL to upload logprob comparison ($AIB_REPORT_URL)",
    )
    parsed = parser.parse_args(args)

    if parsed.model is not None and parsed.models is not None:
        parser.error("--model and --models cannot be combined")
    if parsed.models is not None and len(parsed.models) not in (
        1,
        len(parsed.base_urls),
    ):
        parser.error(
            f"--models expects 1 or {len(parsed.base_urls)} value(s) matching --base-urls"
        )
    if parsed.api_keys is not None and len(parsed.api_keys) not in (
        1,
        len(parsed.base_urls),
    ):
        parser.error(
            f"--api-keys expects 1 or {len(parsed.base_urls)} value(s) matching --base-urls"
        )

    input_sources = [
        name
        for name, enabled in (
            ("--prompt", parsed.prompt is not None),
            ("--payload-path", parsed.payload_path is not None),
            ("--probe-suite", parsed.probe_suite),
            ("--input-len", parsed.input_len is not None),
            ("--ref-file", parsed.ref_file is not None),
        )
        if enabled
    ]
    if len(input_sources) > 1:
        parser.error(
            f"cannot combine mutually exclusive input options: {', '.join(input_sources)}"
        )

    if parsed.completion is not None and not parsed.teacher_forcing:
        parser.error("--completion requires --teacher-forcing")
    if parsed.completion is not None and parsed.input_len is not None:
        parser.error("--completion cannot be combined with --input-len")
    if parsed.raw_prompt and (
        parsed.payload_path is not None or parsed.input_len is not None
    ):
        parser.error(
            "--raw-prompt cannot be combined with --payload-path or --input-len"
        )
    if parsed.ref_file:
        for flag, active in (
            ("--teacher-forcing", parsed.teacher_forcing),
            ("--save-ref", parsed.save_ref is not None),
            ("--raw-prompt", parsed.raw_prompt),
            ("--check-cache-consistency", parsed.check_cache_consistency),
            ("--check-batch-invariance", parsed.check_batch_invariance),
            ("--enable-thinking", parsed.enable_thinking),
            ("--disable-thinking", parsed.disable_thinking),
        ):
            if active:
                parser.error(f"{flag} cannot be combined with --ref-file")

    if parsed.check_cache_consistency or parsed.check_batch_invariance:
        if len(parsed.base_urls) != 1:
            parser.error(
                "--check-cache-consistency and --check-batch-invariance require exactly 1 --base-url"
            )
        if parsed.save_ref is not None:
            parser.error(
                "--save-ref cannot be combined with --check-cache-consistency or --check-batch-invariance"
            )
    if parsed.check_batch_invariance and parsed.batch_size < 2:
        parser.error("--batch-size must be at least 2 for --check-batch-invariance")
    if parsed.result_path and not parsed.result_path.lower().endswith(".jsonl"):
        parser.error("--result-path must end with .jsonl")
    return parsed


def _apply_thinking_kwargs(payload: dict[str, Any], args: argparse.Namespace) -> None:
    if getattr(args, "enable_thinking", False):
        payload["chat_template_kwargs"] = {
            "thinking": True,
            "enable_thinking": True,
        }
        payload["thinking"] = {"type": "enabled"}
    elif getattr(args, "disable_thinking", False):
        payload["chat_template_kwargs"] = {
            "enable_thinking": False,
            "thinking": False,
        }
        payload["thinking"] = {"type": "disabled"}


def _apply_seed(payload: dict[str, Any], args: argparse.Namespace) -> None:
    seed = getattr(args, "seed", None)
    if seed is not None and "seed" not in payload:
        payload["seed"] = seed


def _resolve_endpoint_models(args: argparse.Namespace) -> list[Optional[str]]:
    count = len(args.base_urls)
    models = getattr(args, "models", None)
    if models is not None:
        return list(models) * count if len(models) == 1 else list(models)
    return [getattr(args, "model", None)] * count


def _resolve_endpoint_api_keys(args: argparse.Namespace) -> list[str]:
    count = len(args.base_urls)
    api_keys = getattr(args, "api_keys", None)
    if api_keys is not None:
        return list(api_keys) * count if len(api_keys) == 1 else list(api_keys)
    return [args.api_key] * count


def _endpoint_payloads(
    base_payload: Mapping[str, Any],
    models: Sequence[Optional[str]],
    override_payload: Optional[str] = None,
    *,
    preserve_echo: bool = False,
) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for model in models:
        prepared = prepare_payload(base_payload, model, override_payload)
        if prepared.get("stream"):
            raise ValueError(
                "streaming responses are not supported; set stream to false"
            )
        if preserve_echo:
            prepared["prompt"] = deepcopy(base_payload["prompt"])
            if (
                not isinstance(prepared.get("max_tokens"), int)
                or prepared["max_tokens"] > 1
            ):
                prepared["max_tokens"] = 1
            prepared["echo"] = True
            if "logprobs" in base_payload:
                prepared["logprobs"] = base_payload["logprobs"]
        payloads.append(prepared)
    return payloads


def build_payload(
    args: argparse.Namespace, *, prompt_override: Optional[str] = None
) -> dict[str, Any]:
    prompt_text = (
        prompt_override
        if prompt_override is not None
        else read_prompt_arg(getattr(args, "prompt", None), PROMPT)
    )
    payload: dict[str, Any] = {
        **PAYLOAD,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": args.max_tokens,
        "top_logprobs": args.top_logprobs,
    }
    _apply_thinking_kwargs(payload, args)
    _apply_seed(payload, args)
    payload = prepare_payload(
        payload,
        getattr(args, "model", None),
        getattr(args, "override_payload", None),
    )
    if payload.get("stream"):
        raise ValueError("streaming responses are not supported; set stream to false")
    return payload


def build_raw_completion_payload(
    prompt: str | Sequence[int],
    args: argparse.Namespace,
    *,
    ignore_eos: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "prompt": (
            list(prompt)
            if isinstance(prompt, Sequence) and not isinstance(prompt, str)
            else prompt
        ),
        "temperature": 0.0,
        "max_tokens": args.max_tokens,
        "logprobs": args.top_logprobs,
    }
    if ignore_eos:
        payload["ignore_eos"] = True
    _apply_seed(payload, args)
    payload = prepare_payload(
        payload,
        getattr(args, "model", None),
        getattr(args, "override_payload", None),
    )
    if payload.get("stream"):
        raise ValueError("streaming responses are not supported; set stream to false")
    return payload


def build_teacher_forcing_gen_payload(
    prompt_text: str, args: argparse.Namespace
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "prompt": prompt_text,
        "temperature": 0.0,
        "max_tokens": args.max_tokens,
    }
    _apply_seed(payload, args)
    payload = prepare_payload(
        payload,
        getattr(args, "model", None),
        getattr(args, "override_payload", None),
    )
    if payload.get("stream"):
        raise ValueError("streaming responses are not supported; set stream to false")
    return payload


def build_teacher_forcing_echo_payload(
    forced_prompt: str | Sequence[int],
    top_logprobs: int,
    model: Optional[str] = None,
    override_payload: Optional[str] = None,
    seed: Optional[int] = None,
) -> dict[str, Any]:
    prompt_val: Any = (
        list(forced_prompt)
        if isinstance(forced_prompt, Sequence) and not isinstance(forced_prompt, str)
        else forced_prompt
    )
    payload: dict[str, Any] = {
        "prompt": prompt_val,
        "temperature": 0.0,
        "max_tokens": 1,
        "echo": True,
        "logprobs": top_logprobs,
    }
    if seed is not None:
        payload["seed"] = seed
    payload = prepare_payload(payload, model, override_payload)
    if payload.get("stream"):
        raise ValueError("streaming responses are not supported; set stream to false")
    payload["prompt"] = prompt_val
    if not isinstance(payload.get("max_tokens"), int) or payload["max_tokens"] > 1:
        payload["max_tokens"] = 1
    payload["echo"] = True
    payload["logprobs"] = top_logprobs
    return payload


def _extract_prompt_text_from_payload(item: Mapping[str, Any]) -> str:
    if isinstance(item.get("prompt"), str):
        return item["prompt"]
    messages = item.get("messages")
    if isinstance(messages, list):
        parts: list[str] = []
        for msg in messages:
            if isinstance(msg, Mapping) and isinstance(msg.get("content"), str):
                parts.append(msg["content"])
        if parts:
            return "\n".join(parts)
    raise ValueError(
        "payload item must contain a string 'prompt' or text 'messages' for --teacher-forcing"
    )


def _build_case_specs(args: argparse.Namespace) -> list[CaseSpec]:
    teacher_forcing = bool(getattr(args, "teacher_forcing", False))
    raw_prompt = bool(getattr(args, "raw_prompt", False))
    num_prompts = getattr(args, "num_prompts", None)
    seed = getattr(args, "seed", 0)
    seed_val = 0 if seed is None else seed

    # 1. Long-context synthetic token-ID prompt via /v1/completions
    if (input_len := getattr(args, "input_len", None)) is not None:
        input_ids = random.Random(seed_val).choices(
            range(_RANDOM_TOKEN_UPPER_BOUND), k=input_len
        )
        if teacher_forcing:
            echo_payload = build_teacher_forcing_echo_payload(
                input_ids,
                top_logprobs=args.top_logprobs,
                model=getattr(args, "model", None),
                override_payload=getattr(args, "override_payload", None),
                seed=seed,
            )
            return [
                CaseSpec(
                    name=f"input_len_{input_len}",
                    endpoint="/v1/completions",
                    payload=echo_payload,
                    mode="teacher-forcing",
                    forced_text=None,
                    prompt_text=None,
                )
            ]
        return [
            CaseSpec(
                name=f"input_len_{input_len}",
                endpoint="/v1/completions",
                payload=build_raw_completion_payload(input_ids, args, ignore_eos=True),
                mode="generate",
            )
        ]

    # 2. Batch payloads from JSON/JSONL file or stdin
    if (payload_path := getattr(args, "payload_path", None)) is not None:
        raw_items = read_requests(payload_path)
        if num_prompts is not None:
            raw_items = raw_items[:num_prompts]
        if not raw_items:
            raise ValueError(f"no request payloads found in {payload_path!r}")
        specs: list[CaseSpec] = []
        for idx, raw_item in enumerate(raw_items):
            if not isinstance(raw_item, Mapping):
                raise ValueError(
                    f"payload #{idx} in {payload_path!r} must be a JSON object"
                )
            item = deepcopy(dict(raw_item))
            case_name = str(
                item.pop("name", None) or item.pop("id", None) or f"case_{idx}"
            )
            if teacher_forcing:
                if isinstance(item.get("prompt"), list):
                    echo_payload = build_teacher_forcing_echo_payload(
                        item["prompt"],
                        top_logprobs=args.top_logprobs,
                        model=getattr(args, "model", None),
                        override_payload=getattr(args, "override_payload", None),
                        seed=seed,
                    )
                    specs.append(
                        CaseSpec(
                            name=case_name,
                            endpoint="/v1/completions",
                            payload=echo_payload,
                            mode="teacher-forcing",
                        )
                    )
                else:
                    prompt_text = _extract_prompt_text_from_payload(item)
                    specs.append(
                        CaseSpec(
                            name=case_name,
                            endpoint="/v1/completions",
                            payload={},
                            mode="teacher-forcing",
                            prompt_text=prompt_text,
                        )
                    )
                continue

            is_completion = "prompt" in item and "messages" not in item
            item.setdefault("temperature", 0.0)
            item.setdefault("max_tokens", args.max_tokens)
            _apply_seed(item, args)
            if is_completion:
                item.setdefault("logprobs", args.top_logprobs)
                endpoint = "/v1/completions"
            else:
                item.setdefault("logprobs", True)
                item.setdefault("top_logprobs", args.top_logprobs)
                _apply_thinking_kwargs(item, args)
                endpoint = "/v1/chat/completions"
            prepared = prepare_payload(
                item,
                getattr(args, "model", None),
                getattr(args, "override_payload", None),
            )
            if prepared.get("stream"):
                raise ValueError(
                    "streaming responses are not supported; set stream to false"
                )
            specs.append(
                CaseSpec(
                    name=case_name,
                    endpoint=endpoint,
                    payload=prepared,
                    mode="generate",
                )
            )
        return specs

    # 3. Built-in multi-domain probe suite
    if getattr(args, "probe_suite", False):
        probes = (
            BUILTIN_PROBES[:num_prompts] if num_prompts is not None else BUILTIN_PROBES
        )
        specs = []
        for probe_name, probe_text in probes:
            if teacher_forcing:
                specs.append(
                    CaseSpec(
                        name=probe_name,
                        endpoint="/v1/completions",
                        payload={},
                        mode="teacher-forcing",
                        prompt_text=probe_text,
                    )
                )
            elif raw_prompt:
                specs.append(
                    CaseSpec(
                        name=probe_name,
                        endpoint="/v1/completions",
                        payload=build_raw_completion_payload(probe_text, args),
                        mode="generate",
                    )
                )
            else:
                specs.append(
                    CaseSpec(
                        name=probe_name,
                        endpoint="/v1/chat/completions",
                        payload=build_payload(args, prompt_override=probe_text),
                        mode="generate",
                    )
                )
        return specs

    # 4. Single prompt (default or --prompt)
    prompt_text = read_prompt_arg(getattr(args, "prompt", None), PROMPT)
    if teacher_forcing:
        return [
            CaseSpec(
                name="default",
                endpoint="/v1/completions",
                payload={},
                mode="teacher-forcing",
                prompt_text=prompt_text,
            )
        ]
    if raw_prompt:
        return [
            CaseSpec(
                name="default",
                endpoint="/v1/completions",
                payload=build_raw_completion_payload(prompt_text, args),
                mode="generate",
            )
        ]
    return [
        CaseSpec(
            name="default",
            endpoint="/v1/chat/completions",
            payload=build_payload(args, prompt_override=prompt_text),
            mode="generate",
        )
    ]


def _extract_completion_text(base_url: str, response: Mapping[str, Any]) -> str:
    choices = response.get("choices")
    if (
        not isinstance(choices, list)
        or not choices
        or not isinstance(choices[0], Mapping)
    ):
        raise ValueError(f"{base_url} response has no choices[0]")
    choice = choices[0]
    if isinstance(choice.get("text"), str):
        return choice["text"]
    message = choice.get("message")
    if isinstance(message, Mapping) and isinstance(message.get("content"), str):
        return message["content"]
    raise ValueError(f"{base_url} response contained no generated text")


def _payload_has_top_logprobs(
    payload: Mapping[str, Any], ref_result: Optional[LogProbResult] = None
) -> bool:
    if payload.get("top_logprobs"):
        return True
    lp_val = payload.get("logprobs")
    if isinstance(lp_val, int) and not isinstance(lp_val, bool) and lp_val > 0:
        return True
    return bool(
        ref_result is not None and any(t.top_logprobs for t in ref_result.tokens)
    )


def _make_batch_filler_payloads(
    base_payload: Mapping[str, Any],
    endpoint: str,
    count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Build diverse concurrent sibling payloads to force mixed-shape continuous batching."""
    rng = random.Random(seed + 1337)
    fillers: list[dict[str, Any]] = []
    for idx in range(count):
        filler = deepcopy(dict(base_payload))
        if endpoint == "/v1/completions":
            if isinstance(filler.get("prompt"), list):
                filler_len = max(8, min(len(filler["prompt"]), 32 + idx * 17))
                filler["prompt"] = rng.choices(
                    range(_RANDOM_TOKEN_UPPER_BOUND), k=filler_len
                )
            else:
                filler["prompt"] = f"[batch-filler-{idx}] " + " ".join(
                    f"w{rng.randrange(1000)}" for _ in range(12 + idx * 8)
                )
        else:
            filler["messages"] = [
                {
                    "role": "user",
                    "content": (
                        f"Concurrent batch probe #{idx}: summarize numbers "
                        + ", ".join(
                            str(rng.randrange(10_000)) for _ in range(10 + idx * 6)
                        )
                    ),
                }
            ]
        fillers.append(filler)
    return fillers


async def _resolve_case_payload(
    spec: CaseSpec,
    args: argparse.Namespace,
    ref_url: str,
    ref_model: Optional[str],
    ref_api_key: str,
) -> tuple[dict[str, Any], Optional[str]]:
    """Resolve canonical payload (without auto-discovered model) and forced_text."""
    if spec.mode != "teacher-forcing" or spec.prompt_text is None:
        return deepcopy(spec.payload), spec.forced_text

    completion_override = getattr(args, "completion", None)
    if completion_override is not None:
        forced_text = spec.prompt_text + completion_override
    else:
        gen_payload = build_teacher_forcing_gen_payload(spec.prompt_text, args)
        gen_ep_payload = prepare_payload(
            gen_payload, ref_model, getattr(args, "override_payload", None)
        )
        gen_responses = await fetch_completions(
            [ref_url],
            [gen_ep_payload],
            [ref_api_key],
            endpoint="/v1/completions",
            auto_discover_model=True,
        )
        ref_completion = _extract_completion_text(ref_url, gen_responses[0])
        forced_text = spec.prompt_text + ref_completion

    echo_payload = build_teacher_forcing_echo_payload(
        forced_text,
        top_logprobs=args.top_logprobs,
        model=getattr(args, "model", None),
        override_payload=getattr(args, "override_payload", None),
        seed=getattr(args, "seed", None),
    )
    return echo_payload, forced_text


async def _execute_cases(args: argparse.Namespace) -> list[CaseExecution]:
    ref_file = getattr(args, "ref_file", None)
    models = _resolve_endpoint_models(args)
    api_keys = _resolve_endpoint_api_keys(args)
    override_payload = getattr(args, "override_payload", None)

    if ref_file:
        ref_entries = load_reference_suite(ref_file)
        executions: list[CaseExecution] = []
        for idx, (ref_result, saved_payload) in enumerate(ref_entries):
            per_ep_payloads = _endpoint_payloads(
                saved_payload,
                models,
                override_payload,
                preserve_echo=ref_result.mode == "teacher-forcing",
            )
            responses = await fetch_completions(
                args.base_urls,
                per_ep_payloads,
                api_keys,
                endpoint=ref_result.endpoint,
                auto_discover_model=True,
            )
            case_name = ref_result.case_name or f"case_{idx}"
            target_results = [
                extract_logprobs(
                    base_url,
                    response,
                    mode=ref_result.mode,
                    endpoint=ref_result.endpoint,
                    forced_text=ref_result.forced_text,
                    case_name=case_name,
                )
                for base_url, response in zip(args.base_urls, responses)
            ]
            executions.append(
                CaseExecution(
                    name=case_name,
                    results=(ref_result, *target_results),
                    payload=saved_payload,
                    compare_top_logprobs=_payload_has_top_logprobs(
                        per_ep_payloads[0], ref_result
                    ),
                )
            )
        return executions

    specs = _build_case_specs(args)
    check_cache = bool(getattr(args, "check_cache_consistency", False))
    check_batch = bool(getattr(args, "check_batch_invariance", False))
    executions = []

    for spec in specs:
        canonical_payload, forced_text = await _resolve_case_payload(
            spec, args, args.base_urls[0], models[0], api_keys[0]
        )

        if check_cache:
            base_url = args.base_urls[0]
            ep_payload = _endpoint_payloads(
                canonical_payload,
                [models[0]],
                override_payload,
                preserve_echo=spec.mode == "teacher-forcing",
            )[0]
            note: Optional[str] = None
            if not getattr(args, "no_flush_cache", False):
                flushed, detail = await try_flush_cache(base_url, api_keys[0])
                note = (
                    f"cache flushed via {detail}"
                    if flushed
                    else f"cache flush skipped ({detail})"
                )
            else:
                note = "cache flush disabled (--no-flush-cache)"

            cold_resp = (
                await fetch_completions(
                    [base_url],
                    [ep_payload],
                    [api_keys[0]],
                    endpoint=spec.endpoint,
                    auto_discover_model=True,
                )
            )[0]
            warm_resp = (
                await fetch_completions(
                    [base_url],
                    [ep_payload],
                    [api_keys[0]],
                    endpoint=spec.endpoint,
                    auto_discover_model=True,
                )
            )[0]
            cold_res = extract_logprobs(
                f"{base_url} [cold]",
                cold_resp,
                mode=spec.mode,
                endpoint=spec.endpoint,
                forced_text=forced_text,
                case_name=spec.name,
            )
            warm_res = extract_logprobs(
                f"{base_url} [cached]",
                warm_resp,
                mode=spec.mode,
                endpoint=spec.endpoint,
                forced_text=forced_text,
                case_name=spec.name,
            )
            executions.append(
                CaseExecution(
                    name=spec.name,
                    results=(cold_res, warm_res),
                    payload=canonical_payload,
                    compare_top_logprobs=_payload_has_top_logprobs(ep_payload),
                    note=note,
                )
            )
            continue

        if check_batch:
            base_url = args.base_urls[0]
            batch_size = int(getattr(args, "batch_size", 4))
            ep_payload = _endpoint_payloads(
                canonical_payload,
                [models[0]],
                override_payload,
                preserve_echo=spec.mode == "teacher-forcing",
            )[0]
            bs1_resp = (
                await fetch_completions(
                    [base_url],
                    [ep_payload],
                    [api_keys[0]],
                    endpoint=spec.endpoint,
                    auto_discover_model=True,
                )
            )[0]
            seed_val = getattr(args, "seed", 0)
            fillers = _make_batch_filler_payloads(
                ep_payload,
                spec.endpoint,
                batch_size - 1,
                0 if seed_val is None else seed_val,
            )
            batch_resps = await fetch_completions(
                [base_url] * batch_size,
                [ep_payload, *fillers],
                [api_keys[0]] * batch_size,
                endpoint=spec.endpoint,
                auto_discover_model=True,
            )
            bs1_res = extract_logprobs(
                f"{base_url} [bs=1]",
                bs1_resp,
                mode=spec.mode,
                endpoint=spec.endpoint,
                forced_text=forced_text,
                case_name=spec.name,
            )
            bsn_res = extract_logprobs(
                f"{base_url} [bs={batch_size}]",
                batch_resps[0],
                mode=spec.mode,
                endpoint=spec.endpoint,
                forced_text=forced_text,
                case_name=spec.name,
            )
            executions.append(
                CaseExecution(
                    name=spec.name,
                    results=(bs1_res, bsn_res),
                    payload=canonical_payload,
                    compare_top_logprobs=_payload_has_top_logprobs(ep_payload),
                    note=f"batch_size={batch_size} (1 target + {batch_size - 1} concurrent siblings)",
                )
            )
            continue

        per_ep_payloads = _endpoint_payloads(
            canonical_payload,
            models,
            override_payload,
            preserve_echo=spec.mode == "teacher-forcing",
        )
        responses = await fetch_completions(
            args.base_urls,
            per_ep_payloads,
            api_keys,
            endpoint=spec.endpoint,
            auto_discover_model=True,
        )
        results = tuple(
            extract_logprobs(
                base_url,
                response,
                mode=spec.mode,
                endpoint=spec.endpoint,
                forced_text=forced_text,
                case_name=spec.name,
            )
            for base_url, response in zip(args.base_urls, responses)
        )
        executions.append(
            CaseExecution(
                name=spec.name,
                results=results,
                payload=canonical_payload,
                compare_top_logprobs=_payload_has_top_logprobs(per_ep_payloads[0]),
            )
        )

    return executions


def _payload_top_k_value(payload: Mapping[str, Any]) -> int:
    if payload.get("top_logprobs") is not None:
        return int(payload["top_logprobs"])
    lp = payload.get("logprobs")
    if isinstance(lp, int) and not isinstance(lp, bool):
        return lp
    return 0


async def run(args: argparse.Namespace, *, use_color: Optional[bool] = None) -> bool:
    if use_color is None:
        use_color = should_use_color(getattr(args, "no_color", False))

    executions = await _execute_cases(args)
    prob_atol = getattr(args, "prob_atol", None)
    kl_tol = getattr(args, "kl_tol", None)
    strict_rank = bool(getattr(args, "strict_rank", False))

    if save_ref_path := getattr(args, "save_ref", None):
        saved_path = save_reference_suite(
            save_ref_path, [(e.results[0], e.payload) for e in executions]
        )
        logger.info("Saved golden reference to %s", saved_path)

    first_exec = executions[0]
    top_k_val = _payload_top_k_value(first_exec.payload)
    gate_desc = (
        f"prob_atol={prob_atol:g}"
        if prob_atol is not None
        else f"rtol={args.rtol:g}  │  atol={args.atol:g}"
    )
    if kl_tol is not None:
        gate_desc += f"  │  kl_tol={kl_tol:g}"

    case_desc = f"  │  cases={len(executions)}" if len(executions) > 1 else ""
    print(style("\nLOGPROB INSPECTION", "36;1", use_color))
    print(
        f"Reference: {first_exec.results[0].base_url}  │  mode={first_exec.results[0].mode}{case_desc}  │  "
        f"{gate_desc}  │  Top-K={top_k_val} ({'strict-rank' if strict_rank else 'token-aligned'})"
    )
    if first_exec.note:
        print(f"Self-check: {first_exec.note}")
    if save_ref_path := getattr(args, "save_ref", None):
        print(f"Saved golden reference: {save_ref_path}")

    only_diff = bool(getattr(args, "only_diff", False))
    show_all = bool(getattr(args, "show_all", False))
    endpoint_models = _resolve_endpoint_models(args)

    # Single-case path (100% legacy terminal layout & serialized JSON/YAML schema)
    if len(executions) == 1:
        results = first_exec.results
        comparisons = [
            compare_results(
                results[0],
                result,
                args.rtol,
                args.atol,
                first_exec.compare_top_logprobs,
                prob_atol=prob_atol,
                kl_tol=kl_tol,
                strict_rank=strict_rank,
            )
            for result in results[1:]
        ]
        print_endpoint_summary(results, comparisons, use_color=use_color)
        if len(results) == 1:
            print_single_result(results[0], use_color=use_color)
            if getattr(args, "metric_path", None):
                _write_metrics_file(
                    args.metric_path,
                    {
                        "base_url": results[0].base_url,
                        "mode": results[0].mode,
                        "finish_reason": results[0].finish_reason,
                        "tokens": [
                            {
                                "position": pos,
                                "token": tok.token,
                                "logprob": _round_opt(tok.logprob),
                                "top_logprobs": [
                                    {
                                        "rank": r,
                                        "token": c.token,
                                        "logprob": _round_opt(c.logprob),
                                    }
                                    for r, c in enumerate(tok.top_logprobs, start=1)
                                ],
                            }
                            for pos, tok in enumerate(results[0].tokens)
                        ],
                    },
                )
            if getattr(args, "result_path", None):
                from ai_infra_bench.result import (
                    append_result_record,
                    build_eval_logits_result_record,
                )

                rec = build_eval_logits_result_record(
                    args=args,
                    executions=executions,
                    comparisons=None,
                    passed=None,
                    status="ok",
                    reference_mode="capture",
                    model=(
                        endpoint_models[0]
                        if endpoint_models
                        else getattr(args, "model", None)
                    ),
                    include_captured_tokens=True,
                )
                append_result_record(args.result_path, rec)
            return True

        for index, comparison in enumerate(comparisons, start=1):
            print_comparison(
                comparison,
                index,
                use_color=use_color,
                only_diff=only_diff,
                show_all=show_all,
            )

        passed = all(comparison.passed for comparison in comparisons)
        print_section("Final result", use_color)
        message = (
            "All endpoints match the reference."
            if passed
            else "Differences detected; see failed checks above."
        )
        print(f"{status_badge(passed, use_color)}  {message}")

        serialized = [
            serialize_comparison(c, rtol=args.rtol, atol=args.atol) for c in comparisons
        ]
        if getattr(args, "metric_path", None) and serialized:
            _write_metrics_file(args.metric_path, serialized)
        if getattr(args, "result_path", None) and serialized:
            from ai_infra_bench.result import (
                append_result_record,
                build_eval_logits_result_record,
            )

            ref_mode = (
                "ref_file"
                if getattr(args, "ref_file", None)
                else (
                    "self_check"
                    if getattr(args, "check_cache_consistency", False)
                    or getattr(args, "check_batch_invariance", False)
                    else "live"
                )
            )
            rec = build_eval_logits_result_record(
                args=args,
                executions=executions,
                comparisons=serialized,
                passed=passed,
                status="ok",
                reference_mode=ref_mode,
                model=(
                    endpoint_models[-1]
                    if endpoint_models
                    else getattr(args, "model", None)
                ),
            )
            append_result_record(args.result_path, rec)
        if getattr(args, "report_to", None) and serialized:
            from ai_infra_bench.monitor.telemetry import report_to_platform

            for idx, item in enumerate(serialized):
                model_idx = idx if getattr(args, "ref_file", None) else idx + 1
                reported_model = (
                    endpoint_models[model_idx]
                    if model_idx < len(endpoint_models)
                    else getattr(args, "model", None)
                )
                report_to_platform(
                    args.report_to,
                    {
                        "kind": "logits",
                        "base_url": item["target_url"],
                        "ref_base_url": item["reference_url"],
                        "model": reported_model,
                        "result": item,
                    },
                )
        return passed

    # Multi-case path (--probe-suite, batch --payload-path, or v2 --ref-file)
    num_endpoints = len(first_exec.results)
    if num_endpoints == 1:
        print_section("Single-endpoint suite summary", use_color)
        rows = [
            [
                ex.name,
                ex.results[0].mode,
                str(len(ex.results[0].tokens)),
                ex.results[0].finish_reason or "—",
            ]
            for ex in executions
        ]
        print(
            _format_aligned_table(
                ["Case", "Mode", "Tokens", "Finish"],
                rows,
                right_align_cols=(2,),
            )
        )
        if getattr(args, "metric_path", None):
            _write_metrics_file(
                args.metric_path,
                {
                    "base_url": first_exec.results[0].base_url,
                    "mode": first_exec.results[0].mode,
                    "cases": [
                        {
                            "case_name": ex.name,
                            "finish_reason": ex.results[0].finish_reason,
                            "tokens": [
                                {
                                    "position": pos,
                                    "token": tok.token,
                                    "logprob": _round_opt(tok.logprob),
                                }
                                for pos, tok in enumerate(ex.results[0].tokens)
                            ],
                        }
                        for ex in executions
                    ],
                },
            )
        if getattr(args, "result_path", None):
            from ai_infra_bench.result import (
                append_result_record,
                build_eval_logits_result_record,
            )

            rec = build_eval_logits_result_record(
                args=args,
                executions=executions,
                comparisons=None,
                passed=None,
                status="ok",
                reference_mode="capture",
                model=(
                    endpoint_models[0]
                    if endpoint_models
                    else getattr(args, "model", None)
                ),
                include_captured_tokens=True,
            )
            append_result_record(args.result_path, rec)
        return True

    suite_comparisons_by_target: list[list[tuple[str, ComparisonResult]]] = [
        [] for _ in range(num_endpoints - 1)
    ]
    for ex in executions:
        for tgt_idx in range(1, num_endpoints):
            comp = compare_results(
                ex.results[0],
                ex.results[tgt_idx],
                args.rtol,
                args.atol,
                ex.compare_top_logprobs,
                prob_atol=prob_atol,
                kl_tol=kl_tol,
                strict_rank=strict_rank,
            )
            suite_comparisons_by_target[tgt_idx - 1].append((ex.name, comp))

    for index, case_comps in enumerate(suite_comparisons_by_target, start=1):
        print_suite_comparison(
            case_comps,
            index,
            use_color=use_color,
            only_diff=only_diff,
            show_all=show_all,
        )

    passed = all(
        comp.passed
        for case_comps in suite_comparisons_by_target
        for _, comp in case_comps
    )
    print_section("Final result", use_color)
    message = (
        f"All endpoints passed all {len(executions)} cases."
        if passed
        else "Differences detected in one or more cases; see failed checks above."
    )
    print(f"{status_badge(passed, use_color)}  {message}")

    serialized_suites = [
        serialize_suite_comparison(case_comps, rtol=args.rtol, atol=args.atol)
        for case_comps in suite_comparisons_by_target
    ]
    if getattr(args, "metric_path", None) and serialized_suites:
        _write_metrics_file(args.metric_path, serialized_suites)
    if getattr(args, "result_path", None) and serialized_suites:
        from ai_infra_bench.result import (
            append_result_record,
            build_eval_logits_result_record,
        )

        ref_mode = (
            "ref_file"
            if getattr(args, "ref_file", None)
            else (
                "self_check"
                if getattr(args, "check_cache_consistency", False)
                or getattr(args, "check_batch_invariance", False)
                else "live"
            )
        )
        rec = build_eval_logits_result_record(
            args=args,
            executions=executions,
            comparisons=serialized_suites,
            passed=passed,
            status="ok",
            reference_mode=ref_mode,
            model=(
                endpoint_models[-1] if endpoint_models else getattr(args, "model", None)
            ),
        )
        append_result_record(args.result_path, rec)
    if getattr(args, "report_to", None) and serialized_suites:
        from ai_infra_bench.monitor.telemetry import report_to_platform

        for idx, item in enumerate(serialized_suites):
            model_idx = idx if getattr(args, "ref_file", None) else idx + 1
            reported_model = (
                endpoint_models[model_idx]
                if model_idx < len(endpoint_models)
                else getattr(args, "model", None)
            )
            report_to_platform(
                args.report_to,
                {
                    "kind": "logits",
                    "base_url": item["target_url"],
                    "ref_base_url": item["reference_url"],
                    "model": reported_model,
                    "result": item,
                },
            )
    return passed


def main(args: Optional[Sequence[str]] = None) -> int:
    import sys

    parsed_args = parse_args(args)
    use_color = should_use_color(parsed_args.no_color)
    if parsed_args.verbose:
        logger.setLevel(logging.DEBUG)
    try:
        passed = asyncio.run(run(parsed_args, use_color=use_color))
    except Exception as exc:
        print(style(f"ERROR: {exc}", "31;1", use_color), file=sys.stderr)
        logger.debug("logprob inspection failed", exc_info=True)
        return 2
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
