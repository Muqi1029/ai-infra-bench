"""Logprobs response extraction, golden reference I/O, and serialization (T07)."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from ai_infra_bench.correctness.logits_math import (
    ComparisonResult,
    LogProbResult,
    TokenLogProb,
    TopLogProb,
    _parse_token_bytes,
    _safe_max,
    _safe_mean,
)

_REF_SCHEMA_VERSION = 1
_REF_SUITE_SCHEMA_VERSION = 2


def _extract_chat_logprobs(
    base_url: str, content: list[Any]
) -> tuple[TokenLogProb, ...]:
    tokens: list[TokenLogProb] = []
    for position, item in enumerate(content):
        if not isinstance(item, dict) or "token" not in item or "logprob" not in item:
            raise ValueError(
                f"{base_url} has invalid logprob item at position {position}"
            )
        try:
            candidates = tuple(
                TopLogProb(
                    str(candidate["token"]),
                    float(candidate["logprob"]),
                    _parse_token_bytes(candidate.get("bytes")),
                )
                for candidate in (item.get("top_logprobs") or [])
            )
            tokens.append(
                TokenLogProb(
                    str(item["token"]),
                    float(item["logprob"]),
                    candidates,
                    _parse_token_bytes(item.get("bytes")),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"{base_url} has invalid numeric logprob data at position {position}"
            ) from exc
    return tuple(tokens)


def _extract_legacy_completion_logprobs(
    base_url: str,
    choice: Mapping[str, Any],
    logprobs: Mapping[str, Any],
    *,
    forced_text: Optional[str] = None,
    trim_echo_generated: bool = False,
    usage: Optional[Mapping[str, Any]] = None,
) -> tuple[TokenLogProb, ...]:
    raw_tokens = logprobs.get("tokens")
    raw_token_lps = logprobs.get("token_logprobs")
    raw_top_lps = logprobs.get("top_logprobs")
    if not isinstance(raw_tokens, list) or not isinstance(raw_token_lps, list):
        raise ValueError(
            f"{base_url} returned no legacy completion logprobs; ensure echo=true and logprobs>=1 are supported"
        )
    if len(raw_tokens) != len(raw_token_lps):
        raise ValueError(
            f"{base_url} returned mismatched tokens ({len(raw_tokens)}) and token_logprobs ({len(raw_token_lps)})"
        )

    # Trim trailing generated token(s) when echo=true was sent with max_tokens=1
    # solely to satisfy servers requiring max_tokens>=1.
    trim_end = 0
    if forced_text is not None or trim_echo_generated:
        prompt_toks = (
            usage.get("prompt_tokens")
            if isinstance(usage, Mapping)
            and isinstance(usage.get("prompt_tokens"), int)
            and not isinstance(usage.get("prompt_tokens"), bool)
            else None
        )
        comp_toks = (
            usage.get("completion_tokens")
            if isinstance(usage, Mapping)
            and isinstance(usage.get("completion_tokens"), int)
            and not isinstance(usage.get("completion_tokens"), bool)
            else None
        )
        text_offsets = logprobs.get("text_offset")
        returned_text = choice.get("text")
        if (
            prompt_toks is not None
            and comp_toks is not None
            and comp_toks > 0
            and len(raw_tokens) == prompt_toks + comp_toks
        ):
            trim_end = comp_toks
        elif (
            forced_text is not None
            and isinstance(text_offsets, list)
            and len(text_offsets) == len(raw_tokens)
            and all(
                isinstance(o, int) and not isinstance(o, bool) for o in text_offsets
            )
            and text_offsets
            and text_offsets[-1] >= len(forced_text)
        ):
            while trim_end < len(text_offsets) and text_offsets[
                len(text_offsets) - 1 - trim_end
            ] >= len(forced_text):
                trim_end += 1
        elif forced_text is not None and isinstance(returned_text, str):
            if len(returned_text) > len(forced_text):
                trim_end = 1
        elif comp_toks == 1:
            trim_end = 1
        elif forced_text is None and trim_echo_generated and len(raw_tokens) > 1:
            trim_end = 1

    end_index = (
        len(raw_tokens) - trim_end
        if 0 < trim_end < len(raw_tokens)
        else len(raw_tokens)
    )
    tokens: list[TokenLogProb] = []
    for position in range(end_index):
        lp_raw = raw_token_lps[position]
        if lp_raw is None:
            # Position 0 (BOS / first prompt token) has no prior context.
            continue
        try:
            lp_val = float(lp_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{base_url} has invalid numeric logprob at position {position}"
            ) from exc

        top_entry = (
            raw_top_lps[position]
            if isinstance(raw_top_lps, list) and position < len(raw_top_lps)
            else None
        )
        candidates: list[TopLogProb] = []
        if isinstance(top_entry, Mapping):
            try:
                for tok_str, cand_lp in top_entry.items():
                    candidates.append(TopLogProb(str(tok_str), float(cand_lp)))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{base_url} has invalid top_logprobs at position {position}"
                ) from exc
            candidates.sort(
                key=lambda c: c.logprob if math.isfinite(c.logprob) else float("-inf"),
                reverse=True,
            )
        tokens.append(
            TokenLogProb(str(raw_tokens[position]), lp_val, tuple(candidates))
        )

    if not tokens:
        raise ValueError(
            f"{base_url} returned no scored prompt/completion logprobs (sequence may be too short)"
        )
    return tuple(tokens)


def extract_logprobs(
    base_url: str,
    response: dict[str, Any],
    *,
    mode: str = "generate",
    endpoint: str = "/v1/chat/completions",
    forced_text: Optional[str] = None,
    case_name: Optional[str] = None,
) -> LogProbResult:
    """Validate and normalize an OpenAI chat-completion or completion response."""
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError(f"{base_url} response has no choices[0]")

    choice = choices[0]
    raw_finish_reason = choice.get("finish_reason")
    finish_reason = str(raw_finish_reason) if raw_finish_reason is not None else None
    logprobs = choice.get("logprobs")
    if not isinstance(logprobs, dict):
        raise ValueError(
            f"{base_url} returned no token logprobs; ensure logprobs=true is supported"
        )

    content = logprobs.get("content")
    if isinstance(content, list) and content:
        tokens = _extract_chat_logprobs(base_url, content)
    elif "tokens" in logprobs and "token_logprobs" in logprobs:
        usage = response.get("usage")
        tokens = _extract_legacy_completion_logprobs(
            base_url,
            choice,
            logprobs,
            forced_text=forced_text,
            trim_echo_generated=mode == "teacher-forcing",
            usage=usage if isinstance(usage, Mapping) else None,
        )
    else:
        raise ValueError(
            f"{base_url} returned no token logprobs; ensure logprobs=true is supported"
        )

    return LogProbResult(
        base_url=base_url,
        tokens=tokens,
        mode=mode,
        endpoint=endpoint,
        forced_text=forced_text,
        finish_reason=finish_reason,
        case_name=case_name,
    )


def _serialize_ref_entry(
    result: LogProbResult, payload: Mapping[str, Any]
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "mode": result.mode,
        "endpoint": result.endpoint,
        "forced_text": result.forced_text,
        "finish_reason": result.finish_reason,
        "payload": dict(payload),
        "tokens": [
            {
                "token": tok.token,
                **(
                    {"bytes": list(tok.token_bytes)}
                    if tok.token_bytes is not None
                    else {}
                ),
                "logprob": tok.logprob,
                "top_logprobs": [
                    {
                        "token": cand.token,
                        **(
                            {"bytes": list(cand.token_bytes)}
                            if cand.token_bytes is not None
                            else {}
                        ),
                        "logprob": cand.logprob,
                    }
                    for cand in tok.top_logprobs
                ],
            }
            for tok in result.tokens
        ],
    }
    if result.case_name is not None:
        entry["name"] = result.case_name
    return entry


def save_reference(
    path: str | Path,
    result: LogProbResult,
    payload: Mapping[str, Any],
) -> Path:
    """Persist a single reference LogProbResult and its request payload as a golden file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "version": _REF_SCHEMA_VERSION,
        "base_url": result.base_url,
        **_serialize_ref_entry(result, payload),
    }
    _write_metrics_file(out_path, doc)
    return out_path


def save_reference_suite(
    path: str | Path,
    entries: Sequence[tuple[LogProbResult, Mapping[str, Any]]],
) -> Path:
    """Persist one (v1) or multiple (v2) reference cases into a golden file."""
    if not entries:
        raise ValueError("cannot save empty reference suite")
    if len(entries) == 1:
        return save_reference(path, entries[0][0], entries[0][1])
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "version": _REF_SUITE_SCHEMA_VERSION,
        "base_url": entries[0][0].base_url,
        "mode": entries[0][0].mode,
        "cases": [_serialize_ref_entry(result, payload) for result, payload in entries],
    }
    _write_metrics_file(out_path, doc)
    return out_path


def _parse_ref_entry(
    ref_path: Path, entry: Mapping[str, Any], default_name: Optional[str] = None
) -> tuple[LogProbResult, dict[str, Any]]:
    if not isinstance(entry.get("tokens"), list):
        raise ValueError(
            f"{ref_path}: invalid golden reference file (missing 'tokens')"
        )
    if not isinstance(entry.get("payload"), Mapping):
        raise ValueError(
            f"{ref_path}: invalid golden reference file (missing 'payload')"
        )
    tokens = _extract_chat_logprobs(str(ref_path), entry["tokens"])
    result = LogProbResult(
        base_url=f"file:{ref_path}",
        tokens=tokens,
        mode=str(entry.get("mode") or "generate"),
        endpoint=str(entry.get("endpoint") or "/v1/chat/completions"),
        forced_text=(
            str(entry["forced_text"]) if entry.get("forced_text") is not None else None
        ),
        finish_reason=(
            str(entry["finish_reason"])
            if entry.get("finish_reason") is not None
            else None
        ),
        case_name=(
            str(entry["name"]) if entry.get("name") is not None else default_name
        ),
    )
    return result, deepcopy(dict(entry["payload"]))


def load_reference_suite(
    path: str | Path,
) -> list[tuple[LogProbResult, dict[str, Any]]]:
    """Load a v1 (single-case) or v2 (multi-case) offline golden reference file."""
    ref_path = Path(path)
    raw_text = ref_path.read_text(encoding="utf-8")
    if ref_path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        doc = yaml.safe_load(raw_text)
    else:
        doc = json.loads(raw_text)

    if not isinstance(doc, Mapping):
        raise ValueError(f"{ref_path}: invalid golden reference file")
    if isinstance(doc.get("cases"), list):
        if not doc["cases"]:
            raise ValueError(
                f"{ref_path}: invalid golden reference file ('cases' is empty)"
            )
        loaded: list[tuple[LogProbResult, dict[str, Any]]] = []
        for idx, entry in enumerate(doc["cases"]):
            if not isinstance(entry, Mapping):
                raise ValueError(
                    f"{ref_path}: invalid golden case #{idx} (expected mapping)"
                )
            loaded.append(_parse_ref_entry(ref_path, entry, default_name=f"case_{idx}"))
        return loaded
    return [_parse_ref_entry(ref_path, doc)]


def load_reference(path: str | Path) -> tuple[LogProbResult, dict[str, Any]]:
    """Load an offline golden reference saved by ``save_reference``."""
    entries = load_reference_suite(path)
    if len(entries) != 1:
        raise ValueError(
            f"{path}: contains {len(entries)} cases; use load_reference_suite()"
        )
    return entries[0]


def _round_opt(value: Optional[float], digits: int = 8) -> Optional[float]:
    if value is None or not math.isfinite(value):
        return None
    return round(value, digits)


def serialize_comparison(
    comparison: ComparisonResult, *, rtol: float, atol: float
) -> dict[str, Any]:
    positions: list[dict[str, Any]] = []
    for diff in comparison.token_diffs:
        ref = diff.reference
        tgt = diff.target
        candidates = []
        for cand in diff.aligned_candidates:
            candidates.append(
                {
                    "rank": cand.rank,
                    "ref_rank": cand.ref_rank,
                    "tgt_rank": cand.tgt_rank,
                    "ref_token": cand.reference.token if cand.reference else None,
                    "ref_logprob": _round_opt(
                        cand.reference.logprob if cand.reference else None
                    ),
                    "tgt_token": cand.target.token if cand.target else None,
                    "tgt_logprob": _round_opt(
                        cand.target.logprob if cand.target else None
                    ),
                    "abs_diff": _round_opt(cand.abs_diff),
                    "prob_diff": _round_opt(cand.prob_diff),
                    "rank_match": cand.rank_match,
                    "passed": cand.passed,
                }
            )
        positions.append(
            {
                "position": diff.position,
                "ref_token": ref.token if ref else None,
                "ref_logprob": _round_opt(ref.logprob if ref else None),
                "tgt_token": tgt.token if tgt else None,
                "tgt_logprob": _round_opt(tgt.logprob if tgt else None),
                "abs_diff": _round_opt(diff.abs_diff),
                "prob_diff": _round_opt(diff.prob_diff),
                "kl_div": _round_opt(diff.kl_div),
                "js_div": _round_opt(diff.js_div),
                "top_k_overlap": _round_opt(diff.top_k_overlap, 4),
                "token_match": diff.token_match,
                "logprob_close": diff.logprob_close,
                "post_divergence": diff.post_divergence,
                "passed": diff.passed(comparison.compare_top_logprobs),
                "top_k": candidates,
            }
        )

    matched_tokens = sum(d.token_match for d in comparison.token_diffs)
    total_pos = len(comparison.token_diffs)
    return {
        **(
            {"case_name": comparison.reference.case_name}
            if comparison.reference.case_name is not None
            else {}
        ),
        "mode": comparison.reference.mode,
        "reference_url": comparison.reference.base_url,
        "target_url": comparison.target.base_url,
        "ref_finish_reason": comparison.reference.finish_reason,
        "tgt_finish_reason": comparison.target.finish_reason,
        "has_failed_finish_reason": comparison.has_failed_finish_reason,
        "rtol": rtol,
        "atol": atol,
        "prob_atol": comparison.prob_atol,
        "kl_tol": comparison.kl_tol,
        "strict_rank": comparison.strict_rank,
        "passed": comparison.passed,
        "length_match": comparison.length_match,
        "tokens_match": comparison.tokens_match,
        "matched_positions": matched_tokens,
        "total_positions": total_pos,
        "token_match_rate": matched_tokens / total_pos if total_pos else 1.0,
        "first_divergence_pos": comparison.first_divergence_pos,
        "non_finite_count": comparison.non_finite_count,
        "max_abs_diff": _round_opt(comparison.max_selected_diff),
        "mean_abs_diff": _round_opt(comparison.mean_selected_diff),
        "pre_divergence_max_abs_diff": _round_opt(
            comparison.pre_divergence_max_abs_diff
        ),
        "pre_divergence_mean_abs_diff": _round_opt(
            comparison.pre_divergence_mean_abs_diff
        ),
        "max_prob_diff": _round_opt(comparison.max_prob_diff),
        "mean_prob_diff": _round_opt(comparison.mean_prob_diff),
        "max_top_k_abs_diff": _round_opt(comparison.max_top_diff),
        "max_top_k_prob_diff": _round_opt(comparison.max_top_prob_diff),
        "max_kl_div": _round_opt(comparison.max_kl_div),
        "mean_kl_div": _round_opt(comparison.mean_kl_div),
        "max_js_div": _round_opt(comparison.max_js_div),
        "mean_js_div": _round_opt(comparison.mean_js_div),
        "top_k_overlap_rate": _round_opt(comparison.top_k_overlap_rate, 4),
        "rank_match_rate": _round_opt(comparison.rank_match_rate, 4),
        "top_k_passed": comparison.top_k_passed,
        "positions": positions,
    }


def serialize_suite_comparison(
    case_comparisons: Sequence[tuple[str, ComparisonResult]],
    *,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    cases_serialized = [
        {"case_name": name, **serialize_comparison(comp, rtol=rtol, atol=atol)}
        for name, comp in case_comparisons
    ]
    comps = [comp for _, comp in case_comparisons]
    passed_cases = sum(1 for c in comps if c.passed)
    total_cases = len(comps)
    total_pos = sum(len(c.token_diffs) for c in comps)
    matched_pos = sum(sum(d.token_match for d in c.token_diffs) for c in comps)
    first_ref = comps[0].reference
    first_tgt = comps[0].target
    return {
        "mode": first_ref.mode,
        "reference_url": first_ref.base_url,
        "target_url": first_tgt.base_url,
        "rtol": rtol,
        "atol": atol,
        "prob_atol": comps[0].prob_atol,
        "kl_tol": comps[0].kl_tol,
        "strict_rank": comps[0].strict_rank,
        "passed": passed_cases == total_cases,
        "passed_cases": passed_cases,
        "total_cases": total_cases,
        "case_pass_rate": passed_cases / total_cases if total_cases else 1.0,
        "matched_positions": matched_pos,
        "total_positions": total_pos,
        "token_match_rate": matched_pos / total_pos if total_pos else 1.0,
        "non_finite_count": sum(c.non_finite_count for c in comps),
        "max_abs_diff": _round_opt(
            _safe_max(
                [c.max_selected_diff for c in comps if c.max_selected_diff is not None]
            )
        ),
        "max_prob_diff": _round_opt(
            _safe_max([c.max_prob_diff for c in comps if c.max_prob_diff is not None])
        ),
        "max_kl_div": _round_opt(
            _safe_max([c.max_kl_div for c in comps if c.max_kl_div is not None])
        ),
        "mean_kl_div": _round_opt(
            _safe_mean([c.mean_kl_div for c in comps if c.mean_kl_div is not None])
        ),
        "max_js_div": _round_opt(
            _safe_max([c.max_js_div for c in comps if c.max_js_div is not None])
        ),
        "cases": cases_serialized,
    }


def _write_metrics_file(path: str | Path, data: Any) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        out_path.write_text(
            yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
    else:
        out_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
