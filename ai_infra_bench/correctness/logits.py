"""Inspect and compare token log probabilities from OpenAI-compatible endpoints."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import random
import unicodedata
from copy import deepcopy
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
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
from ai_infra_bench.utils.io import read_requests
from ai_infra_bench.utils.req import (
    add_request_args,
    is_failed_finish_reason,
    prepare_payload,
)

logger = logging.getLogger(__name__)

PROMPT = DEFAULT_PROMPT
PAYLOAD = {
    "messages": [{"role": "user", "content": PROMPT}],
    "temperature": 0.0,
    "max_tokens": 1,
    "logprobs": True,
    "top_logprobs": 3,
}

_KL_EPS = 1e-12
_REF_SCHEMA_VERSION = 1
_REF_SUITE_SCHEMA_VERSION = 2
_DEFAULT_COMPACT_ROW_LIMIT = 16
_DEFAULT_DETAIL_LIMIT = 10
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


def _parse_token_bytes(raw: Any) -> Optional[tuple[int, ...]]:
    if isinstance(raw, (list, tuple)) and all(
        isinstance(b, int) and not isinstance(b, bool) for b in raw
    ):
        return tuple(raw)
    return None


def _tokens_equal(
    left_token: str,
    left_bytes: Optional[tuple[int, ...]],
    right_token: str,
    right_bytes: Optional[tuple[int, ...]],
) -> bool:
    if left_bytes is not None and right_bytes is not None:
        return left_bytes == right_bytes
    return left_token == right_token


def _safe_prob(logprob: float) -> Optional[float]:
    if not math.isfinite(logprob):
        return None
    if logprob > 0.0:
        return 1.0
    return math.exp(logprob)


def _is_close(reference: float, target: float, rtol: float, atol: float) -> bool:
    if not (math.isfinite(reference) and math.isfinite(target)):
        return False
    return math.isclose(reference, target, rel_tol=rtol, abs_tol=atol)


def _safe_max(values: Sequence[float]) -> Optional[float]:
    finite = [v for v in values if math.isfinite(v)]
    return max(finite) if finite else None


def _safe_mean(values: Sequence[float]) -> Optional[float]:
    finite = [v for v in values if math.isfinite(v)]
    return math.fsum(finite) / len(finite) if finite else None


@dataclass(frozen=True)
class TopLogProb:
    token: str
    logprob: float
    token_bytes: Optional[tuple[int, ...]] = None

    def matches_token(self, other: TopLogProb) -> bool:
        return _tokens_equal(
            self.token, self.token_bytes, other.token, other.token_bytes
        )


@dataclass(frozen=True)
class TokenLogProb:
    token: str
    logprob: float
    top_logprobs: tuple[TopLogProb, ...]
    token_bytes: Optional[tuple[int, ...]] = None

    def matches_token(self, other: TokenLogProb) -> bool:
        return _tokens_equal(
            self.token, self.token_bytes, other.token, other.token_bytes
        )


@dataclass(frozen=True)
class LogProbResult:
    base_url: str
    tokens: tuple[TokenLogProb, ...]
    mode: str = "generate"
    endpoint: str = "/v1/chat/completions"
    forced_text: Optional[str] = None
    finish_reason: Optional[str] = None
    case_name: Optional[str] = None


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


@dataclass(frozen=True)
class AlignedCandidate:
    rank: int
    ref_rank: Optional[int]
    tgt_rank: Optional[int]
    reference: Optional[TopLogProb]
    target: Optional[TopLogProb]
    token_match: bool
    rank_match: bool
    logprob_close: bool
    prob_close: bool
    abs_diff: Optional[float]
    prob_diff: Optional[float]
    passed: bool


def _compute_topk_divergences(
    reference: tuple[TopLogProb, ...],
    target: tuple[TopLogProb, ...],
) -> tuple[Optional[float], Optional[float]]:
    """Compute (KL(P_ref || P_tgt), JS(P_ref, P_tgt)) over aligned Top-K + tail mass."""
    if not reference or not target:
        return None, None
    if any(not math.isfinite(c.logprob) for c in reference) or any(
        not math.isfinite(c.logprob) for c in target
    ):
        return None, None

    # Deduplicate/align by token identity (bytes when both available, else token str).
    ref_entries: list[tuple[TopLogProb, float]] = [
        (c, min(1.0, math.exp(min(c.logprob, 0.0)))) for c in reference
    ]
    tgt_entries: list[tuple[TopLogProb, float]] = [
        (c, min(1.0, math.exp(min(c.logprob, 0.0)))) for c in target
    ]

    ref_sum = math.fsum(p for _, p in ref_entries)
    tgt_sum = math.fsum(q for _, q in tgt_entries)
    ref_rest = max(0.0, 1.0 - ref_sum)
    tgt_rest = max(0.0, 1.0 - tgt_sum)
    min_ref_p = min(p for _, p in ref_entries)
    min_tgt_q = min(q for _, q in tgt_entries)

    used_tgt: set[int] = set()
    pairs: list[tuple[Optional[float], Optional[float]]] = []
    ref_only_count = 0
    for rc, p in ref_entries:
        match_idx = next(
            (
                i
                for i, (tc, _) in enumerate(tgt_entries)
                if i not in used_tgt and rc.matches_token(tc)
            ),
            None,
        )
        if match_idx is not None:
            used_tgt.add(match_idx)
            pairs.append((p, tgt_entries[match_idx][1]))
        else:
            ref_only_count += 1
            pairs.append((p, None))

    tgt_only_count = 0
    for i, (_, q) in enumerate(tgt_entries):
        if i not in used_tgt:
            tgt_only_count += 1
            pairs.append((None, q))

    # Estimate missing-from-top-k probability mass bounded by both min top-k prob and tail mass.
    missing_q = (
        max(_KL_EPS, min(min_tgt_q, tgt_rest / ref_only_count))
        if ref_only_count
        else 0.0
    )
    missing_p = (
        max(_KL_EPS, min(min_ref_p, ref_rest / tgt_only_count))
        if tgt_only_count
        else 0.0
    )

    p_vec: list[float] = []
    q_vec: list[float] = []
    for p_val, q_val in pairs:
        p_vec.append(missing_p if p_val is None else p_val)
        q_vec.append(missing_q if q_val is None else q_val)

    p_other = max(0.0, 1.0 - math.fsum(p_vec))
    q_other = max(0.0, 1.0 - math.fsum(q_vec))
    if p_other > 0.0 or q_other > 0.0:
        p_vec.append(max(p_other, _KL_EPS if q_other > 0.0 else 0.0))
        q_vec.append(max(q_other, _KL_EPS if p_other > 0.0 else 0.0))

    p_norm_sum = math.fsum(p_vec)
    q_norm_sum = math.fsum(q_vec)
    if p_norm_sum <= 0.0 or q_norm_sum <= 0.0:
        return None, None

    p_dist = [x / p_norm_sum for x in p_vec]
    q_dist = [x / q_norm_sum for x in q_vec]

    kl_terms: list[float] = []
    js_terms: list[float] = []
    for p_i, q_i in zip(p_dist, q_dist):
        m_i = 0.5 * (p_i + q_i)
        if p_i > 0.0:
            q_safe = max(q_i, _KL_EPS)
            kl_terms.append(p_i * math.log(p_i / q_safe))
            js_terms.append(0.5 * p_i * math.log(p_i / m_i))
        if q_i > 0.0:
            js_terms.append(0.5 * q_i * math.log(q_i / m_i))

    return max(0.0, math.fsum(kl_terms)), max(0.0, math.fsum(js_terms))


@dataclass(frozen=True)
class TokenDiff:
    position: int
    reference: Optional[TokenLogProb]
    target: Optional[TokenLogProb]
    rtol: float
    atol: float
    prob_atol: Optional[float] = None
    kl_tol: Optional[float] = None
    strict_rank: bool = False
    post_divergence: bool = False

    @property
    def non_finite_count(self) -> int:
        count = 0
        for tok in (self.reference, self.target):
            if tok is None:
                continue
            if not math.isfinite(tok.logprob):
                count += 1
            for cand in tok.top_logprobs:
                if not math.isfinite(cand.logprob):
                    count += 1
        return count

    @property
    def has_non_finite(self) -> bool:
        return self.non_finite_count > 0

    @property
    def token_match(self) -> bool:
        return (
            self.reference is not None
            and self.target is not None
            and self.reference.matches_token(self.target)
        )

    @property
    def abs_diff(self) -> Optional[float]:
        if (
            self.reference is None
            or self.target is None
            or not (
                math.isfinite(self.reference.logprob)
                and math.isfinite(self.target.logprob)
            )
        ):
            return None
        return abs(self.reference.logprob - self.target.logprob)

    @property
    def prob_diff(self) -> Optional[float]:
        if self.reference is None or self.target is None:
            return None
        p_ref = _safe_prob(self.reference.logprob)
        p_tgt = _safe_prob(self.target.logprob)
        if p_ref is None or p_tgt is None:
            return None
        return abs(p_ref - p_tgt)

    @property
    def logprob_close(self) -> bool:
        if self.reference is None or self.target is None:
            return False
        if self.prob_atol is not None:
            p_diff = self.prob_diff
            return p_diff is not None and p_diff <= self.prob_atol
        return _is_close(
            self.reference.logprob,
            self.target.logprob,
            self.rtol,
            self.atol,
        )

    @property
    def candidates(
        self,
    ) -> tuple[tuple[Optional[TopLogProb], Optional[TopLogProb]], ...]:
        reference = self.reference.top_logprobs if self.reference else ()
        target = self.target.top_logprobs if self.target else ()
        return tuple(zip_longest(reference, target))

    def _pair_numeric_close(self, ref_lp: float, tgt_lp: float) -> tuple[bool, bool]:
        lp_close = _is_close(ref_lp, tgt_lp, self.rtol, self.atol)
        p_ref = _safe_prob(ref_lp)
        p_tgt = _safe_prob(tgt_lp)
        p_diff = (
            abs(p_ref - p_tgt) if (p_ref is not None and p_tgt is not None) else None
        )
        p_close = (
            p_diff is not None and p_diff <= self.prob_atol
            if self.prob_atol is not None
            else lp_close
        )
        return lp_close, p_close

    def _make_aligned_candidate(
        self,
        *,
        rank: int,
        ref_rank: Optional[int],
        tgt_rank: Optional[int],
        rc: Optional[TopLogProb],
        tc: Optional[TopLogProb],
        token_match: bool,
        rank_match: bool,
        allow_tail_prob_ok: bool,
    ) -> AlignedCandidate:
        if rc is not None and tc is not None:
            lp_close, p_close = self._pair_numeric_close(rc.logprob, tc.logprob)
            a_diff = (
                abs(rc.logprob - tc.logprob)
                if math.isfinite(rc.logprob) and math.isfinite(tc.logprob)
                else None
            )
            pr_ref, pr_tgt = _safe_prob(rc.logprob), _safe_prob(tc.logprob)
            p_diff = (
                abs(pr_ref - pr_tgt)
                if pr_ref is not None and pr_tgt is not None
                else None
            )
            num_ok = p_close if self.prob_atol is not None else lp_close
            passed = token_match and num_ok
        else:
            solo = rc if rc is not None else tc
            solo_prob = _safe_prob(solo.logprob) if solo is not None else None
            tail_ok = (
                allow_tail_prob_ok
                and self.prob_atol is not None
                and solo_prob is not None
                and solo_prob <= self.prob_atol
            )
            lp_close = False
            p_close = tail_ok
            a_diff = None
            p_diff = solo_prob if allow_tail_prob_ok else None
            passed = tail_ok
        return AlignedCandidate(
            rank=rank,
            ref_rank=ref_rank,
            tgt_rank=tgt_rank,
            reference=rc,
            target=tc,
            token_match=token_match,
            rank_match=rank_match,
            logprob_close=lp_close,
            prob_close=p_close,
            abs_diff=a_diff,
            prob_diff=p_diff,
            passed=passed,
        )

    @property
    def aligned_candidates(self) -> tuple[AlignedCandidate, ...]:
        ref_cands = self.reference.top_logprobs if self.reference else ()
        tgt_cands = self.target.top_logprobs if self.target else ()

        if self.strict_rank:
            return tuple(
                self._make_aligned_candidate(
                    rank=rank,
                    ref_rank=rank if rc is not None else None,
                    tgt_rank=rank if tc is not None else None,
                    rc=rc,
                    tc=tc,
                    token_match=(
                        rc is not None and tc is not None and rc.matches_token(tc)
                    ),
                    rank_match=(
                        rc is not None and tc is not None and rc.matches_token(tc)
                    ),
                    allow_tail_prob_ok=False,
                )
                for rank, (rc, tc) in enumerate(
                    zip_longest(ref_cands, tgt_cands), start=1
                )
            )

        # Token-aligned mode: match each reference candidate to the same token in target.
        used_tgt: set[int] = set()
        aligned: list[AlignedCandidate] = []
        row_idx = 0
        for ref_rank, rc in enumerate(ref_cands, start=1):
            row_idx += 1
            match_idx = next(
                (
                    i
                    for i, tc in enumerate(tgt_cands)
                    if i not in used_tgt and rc.matches_token(tc)
                ),
                None,
            )
            if match_idx is not None:
                used_tgt.add(match_idx)
                tgt_rank = match_idx + 1
                aligned.append(
                    self._make_aligned_candidate(
                        rank=row_idx,
                        ref_rank=ref_rank,
                        tgt_rank=tgt_rank,
                        rc=rc,
                        tc=tgt_cands[match_idx],
                        token_match=True,
                        rank_match=ref_rank == tgt_rank,
                        allow_tail_prob_ok=True,
                    )
                )
            else:
                aligned.append(
                    self._make_aligned_candidate(
                        rank=row_idx,
                        ref_rank=ref_rank,
                        tgt_rank=None,
                        rc=rc,
                        tc=None,
                        token_match=False,
                        rank_match=False,
                        allow_tail_prob_ok=True,
                    )
                )

        for idx, tc in enumerate(tgt_cands):
            if idx in used_tgt:
                continue
            row_idx += 1
            aligned.append(
                self._make_aligned_candidate(
                    rank=row_idx,
                    ref_rank=None,
                    tgt_rank=idx + 1,
                    rc=None,
                    tc=tc,
                    token_match=False,
                    rank_match=False,
                    allow_tail_prob_ok=True,
                )
            )
        return tuple(aligned)

    @property
    def kl_div(self) -> Optional[float]:
        ref_cands = self.reference.top_logprobs if self.reference else ()
        tgt_cands = self.target.top_logprobs if self.target else ()
        kl, _ = _compute_topk_divergences(ref_cands, tgt_cands)
        return kl

    @property
    def js_div(self) -> Optional[float]:
        ref_cands = self.reference.top_logprobs if self.reference else ()
        tgt_cands = self.target.top_logprobs if self.target else ()
        _, js = _compute_topk_divergences(ref_cands, tgt_cands)
        return js

    @property
    def kl_passed(self) -> bool:
        if self.kl_tol is None:
            return True
        kl = self.kl_div
        return kl is not None and kl <= self.kl_tol

    @property
    def top_k_overlap(self) -> Optional[float]:
        aligned = self.aligned_candidates
        if not aligned:
            return None
        if self.strict_rank:
            # Compute token-set Jaccard even when strict_rank is enabled.
            ref_cands = self.reference.top_logprobs if self.reference else ()
            tgt_cands = self.target.top_logprobs if self.target else ()
            used: set[int] = set()
            matched = 0
            for rc in ref_cands:
                idx = next(
                    (
                        i
                        for i, tc in enumerate(tgt_cands)
                        if i not in used and rc.matches_token(tc)
                    ),
                    None,
                )
                if idx is not None:
                    used.add(idx)
                    matched += 1
            union = len(ref_cands) + len(tgt_cands) - matched
            return matched / union if union else 1.0
        matched = sum(1 for c in aligned if c.token_match)
        return matched / len(aligned)

    @property
    def rank_order_match(self) -> bool:
        ref_cands = self.reference.top_logprobs if self.reference else ()
        tgt_cands = self.target.top_logprobs if self.target else ()
        if not ref_cands or len(ref_cands) != len(tgt_cands):
            return False
        return all(rc.matches_token(tc) for rc, tc in zip(ref_cands, tgt_cands))

    @staticmethod
    def candidate_token_match(
        reference: Optional[TopLogProb], target: Optional[TopLogProb]
    ) -> bool:
        return (
            reference is not None
            and target is not None
            and reference.matches_token(target)
        )

    def candidate_logprob_close(
        self, reference: Optional[TopLogProb], target: Optional[TopLogProb]
    ) -> bool:
        if reference is None or target is None:
            return False
        lp_close, p_close = self._pair_numeric_close(reference.logprob, target.logprob)
        return p_close if self.prob_atol is not None else lp_close

    def candidate_passed(
        self, reference: Optional[TopLogProb], target: Optional[TopLogProb]
    ) -> bool:
        return self.candidate_token_match(
            reference, target
        ) and self.candidate_logprob_close(reference, target)

    @property
    def top_tokens_match(self) -> bool:
        aligned = self.aligned_candidates
        if not aligned:
            return False
        if self.strict_rank:
            return all(c.rank_match for c in aligned)
        if self.prob_atol is not None:
            return all(c.token_match or c.prob_close for c in aligned)
        return all(c.token_match for c in aligned)

    @property
    def top_logprobs_close(self) -> bool:
        aligned = self.aligned_candidates
        if not aligned:
            return False
        if self.has_non_finite:
            return False
        if self.strict_rank:
            return all(
                c.prob_close if self.prob_atol is not None else c.logprob_close
                for c in aligned
            )
        return all(c.passed for c in aligned)

    @property
    def top_k_passed(self) -> bool:
        if self.has_non_finite:
            return False
        return self.top_tokens_match and self.top_logprobs_close and self.kl_passed

    def passed(self, compare_top_logprobs: bool) -> bool:
        if self.has_non_finite:
            return False
        selected_token_passed = self.token_match and self.logprob_close
        return selected_token_passed and (not compare_top_logprobs or self.top_k_passed)


@dataclass(frozen=True)
class ComparisonResult:
    reference: LogProbResult
    target: LogProbResult
    token_diffs: tuple[TokenDiff, ...]
    compare_top_logprobs: bool
    strict_rank: bool = False
    prob_atol: Optional[float] = None
    kl_tol: Optional[float] = None

    @property
    def length_match(self) -> bool:
        return len(self.reference.tokens) == len(self.target.tokens)

    @property
    def non_finite_count(self) -> int:
        return sum(diff.non_finite_count for diff in self.token_diffs)

    @property
    def has_failed_finish_reason(self) -> bool:
        return is_failed_finish_reason(
            self.reference.finish_reason
        ) or is_failed_finish_reason(self.target.finish_reason)

    @property
    def finish_reason_match(self) -> bool:
        ref_fr = self.reference.finish_reason
        tgt_fr = self.target.finish_reason
        return ref_fr is None or tgt_fr is None or ref_fr == tgt_fr

    @property
    def first_divergence_pos(self) -> Optional[int]:
        for diff in self.token_diffs:
            if not diff.token_match:
                return diff.position
        return None

    @property
    def tokens_match(self) -> bool:
        return self.length_match and all(diff.token_match for diff in self.token_diffs)

    @property
    def selected_logprobs_close(self) -> bool:
        return (
            self.length_match
            and self.non_finite_count == 0
            and all(diff.logprob_close for diff in self.token_diffs)
        )

    @property
    def top_tokens_match(self) -> bool:
        return not self.compare_top_logprobs or (
            self.length_match
            and all(diff.top_tokens_match for diff in self.token_diffs)
        )

    @property
    def top_logprobs_close(self) -> bool:
        return not self.compare_top_logprobs or (
            self.length_match
            and self.non_finite_count == 0
            and all(diff.top_logprobs_close for diff in self.token_diffs)
        )

    @property
    def kl_passed(self) -> bool:
        return not self.compare_top_logprobs or all(
            diff.kl_passed for diff in self.token_diffs
        )

    @property
    def top_k_passed(self) -> bool:
        return self.top_tokens_match and self.top_logprobs_close and self.kl_passed

    @property
    def passed(self) -> bool:
        return (
            not self.has_failed_finish_reason
            and self.non_finite_count == 0
            and self.tokens_match
            and self.selected_logprobs_close
            and self.top_k_passed
        )

    @property
    def mean_selected_diff(self) -> Optional[float]:
        return _safe_mean(
            [diff.abs_diff for diff in self.token_diffs if diff.abs_diff is not None]
        )

    @property
    def max_selected_diff(self) -> Optional[float]:
        return _safe_max(
            [diff.abs_diff for diff in self.token_diffs if diff.abs_diff is not None]
        )

    @property
    def pre_divergence_diffs(self) -> tuple[TokenDiff, ...]:
        div = self.first_divergence_pos
        if div is None:
            return self.token_diffs
        return tuple(d for d in self.token_diffs if d.position < div)

    @property
    def pre_divergence_max_abs_diff(self) -> Optional[float]:
        return _safe_max(
            [d.abs_diff for d in self.pre_divergence_diffs if d.abs_diff is not None]
        )

    @property
    def pre_divergence_mean_abs_diff(self) -> Optional[float]:
        return _safe_mean(
            [d.abs_diff for d in self.pre_divergence_diffs if d.abs_diff is not None]
        )

    @property
    def max_prob_diff(self) -> Optional[float]:
        return _safe_max(
            [diff.prob_diff for diff in self.token_diffs if diff.prob_diff is not None]
        )

    @property
    def mean_prob_diff(self) -> Optional[float]:
        return _safe_mean(
            [diff.prob_diff for diff in self.token_diffs if diff.prob_diff is not None]
        )

    @property
    def max_top_diff(self) -> Optional[float]:
        return _safe_max(
            [
                c.abs_diff
                for diff in self.token_diffs
                for c in diff.aligned_candidates
                if c.abs_diff is not None
            ]
        )

    @property
    def max_top_prob_diff(self) -> Optional[float]:
        return _safe_max(
            [
                c.prob_diff
                for diff in self.token_diffs
                for c in diff.aligned_candidates
                if c.prob_diff is not None
            ]
        )

    @property
    def max_kl_div(self) -> Optional[float]:
        return _safe_max(
            [diff.kl_div for diff in self.token_diffs if diff.kl_div is not None]
        )

    @property
    def mean_kl_div(self) -> Optional[float]:
        return _safe_mean(
            [diff.kl_div for diff in self.token_diffs if diff.kl_div is not None]
        )

    @property
    def max_js_div(self) -> Optional[float]:
        return _safe_max(
            [diff.js_div for diff in self.token_diffs if diff.js_div is not None]
        )

    @property
    def mean_js_div(self) -> Optional[float]:
        return _safe_mean(
            [diff.js_div for diff in self.token_diffs if diff.js_div is not None]
        )

    @property
    def top_k_overlap_rate(self) -> Optional[float]:
        return _safe_mean(
            [
                diff.top_k_overlap
                for diff in self.token_diffs
                if diff.top_k_overlap is not None
            ]
        )

    @property
    def rank_match_rate(self) -> Optional[float]:
        if not self.token_diffs or not self.compare_top_logprobs:
            return None
        return sum(1 for d in self.token_diffs if d.rank_order_match) / len(
            self.token_diffs
        )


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


def compare_results(
    reference: LogProbResult,
    target: LogProbResult,
    rtol: float,
    atol: float,
    compare_top_logprobs: bool = True,
    *,
    prob_atol: Optional[float] = None,
    kl_tol: Optional[float] = None,
    strict_rank: bool = False,
) -> ComparisonResult:
    token_diffs: list[TokenDiff] = []
    diverged = False

    for position, (reference_token, target_token) in enumerate(
        zip_longest(reference.tokens, target.tokens)
    ):
        is_post_div = diverged and reference.mode != "teacher-forcing"
        diff = TokenDiff(
            position=position,
            reference=reference_token,
            target=target_token,
            rtol=rtol,
            atol=atol,
            prob_atol=prob_atol,
            kl_tol=kl_tol,
            strict_rank=strict_rank,
            post_divergence=is_post_div,
        )
        token_diffs.append(diff)
        if not diff.token_match:
            diverged = True
    return ComparisonResult(
        reference=reference,
        target=target,
        token_diffs=tuple(token_diffs),
        compare_top_logprobs=compare_top_logprobs,
        strict_rank=strict_rank,
        prob_atol=prob_atol,
        kl_tol=kl_tol,
    )


def _quoted(text: str, max_len: int = 18) -> str:
    rendered = json.dumps(text, ensure_ascii=False)
    if len(rendered) > max_len:
        return rendered[: max_len - 1] + "…"
    return rendered


def _number(value: Optional[float], precision: int = 6) -> str:
    if value is None:
        return "—"
    if not math.isfinite(value):
        return str(value)
    return f"{value:.{precision}f}"


def _sci(value: Optional[float]) -> str:
    if value is None:
        return "—"
    if not math.isfinite(value):
        return str(value)
    return f"{value:.3e}"


def _print_check(
    name: str, passed: bool, details: str, use_color: bool = False
) -> None:
    print(f"  {status_badge(passed, use_color)}  {name}: {details}")


def print_endpoint_summary(
    results: Sequence[LogProbResult],
    comparisons: Sequence[ComparisonResult],
    *,
    use_color: bool = False,
) -> None:
    print_section("Endpoint summary", use_color)
    for index, result in enumerate(results):
        status = (
            style("● REF", "36;1", use_color)
            if index == 0
            else status_badge(comparisons[index - 1].passed, use_color)
        )
        top_k = max((len(token.top_logprobs) for token in result.tokens), default=0)
        fr_note = (
            f", finish_reason={result.finish_reason}"
            if result.finish_reason is not None
            else ""
        )
        print(f"  {status}  #{index + 1} {result.base_url}")
        print(
            f"       mode={result.mode}, tokens={len(result.tokens)}, top-k={top_k}{fr_note}"
        )


def print_single_result(result: LogProbResult, *, use_color: bool = False) -> None:
    print_section("Token logprobs", use_color)
    for position, token in enumerate(result.tokens):
        prob = _safe_prob(token.logprob)
        prob_str = f"{prob:.4%}" if prob is not None else "NaN"
        print(f"  Position {position}")
        print(
            f"    Selected token: {json.dumps(token.token, ensure_ascii=False)}, "
            f"logprob={_number(token.logprob, 8)}, "
            f"probability={prob_str}"
        )
        if token.top_logprobs:
            print("    Top-K candidates (may include the selected token):")
            for rank, candidate in enumerate(token.top_logprobs, 1):
                c_prob = _safe_prob(candidate.logprob)
                c_prob_str = f"{c_prob:.4%}" if c_prob is not None else "NaN"
                print(
                    f"      rank={rank}: {json.dumps(candidate.token, ensure_ascii=False)}, "
                    f"logprob={_number(candidate.logprob, 8)}, prob={c_prob_str}"
                )


def _display_width(text: str) -> int:
    width = 0
    for ch in text:
        width += 2 if unicodedata.east_asian_width(ch) in {"W", "F"} else 1
    return width


def _pad_cell(text: str, target_width: int, *, right_align: bool = False) -> str:
    pad = max(0, target_width - _display_width(text))
    return (" " * pad + text) if right_align else (text + " " * pad)


def _format_aligned_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    right_align_cols: Sequence[int] = (),
) -> str:
    right_set = set(right_align_cols)
    widths = [
        (
            max(_display_width(headers[i]), *(_display_width(row[i]) for row in rows))
            if rows
            else _display_width(headers[i])
        )
        for i in range(len(headers))
    ]
    border = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    lines = [
        border,
        "| "
        + " | ".join(
            _pad_cell(h, widths[i], right_align=i in right_set)
            for i, h in enumerate(headers)
        )
        + " |",
        border,
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                _pad_cell(cell, widths[i], right_align=i in right_set)
                for i, cell in enumerate(row)
            )
            + " |"
        )
    lines.append(border)
    return "\n".join(lines)


def print_comparison(
    comparison: ComparisonResult,
    index: int,
    *,
    use_color: bool = False,
    only_diff: bool = False,
    show_all: bool = False,
) -> None:
    reference_count = len(comparison.reference.tokens)
    target_count = len(comparison.target.tokens)
    total_positions = len(comparison.token_diffs)
    matched_tokens = sum(diff.token_match for diff in comparison.token_diffs)
    div_pos = comparison.first_divergence_pos

    print_section(
        f"Comparison #{index}: reference → {comparison.target.base_url}", use_color
    )
    _print_check(
        "Token count",
        comparison.length_match,
        f"{reference_count} vs {target_count}",
        use_color,
    )
    div_note = (
        f", first divergence @ pos {div_pos}"
        if div_pos is not None and comparison.reference.mode != "teacher-forcing"
        else ""
    )
    _print_check(
        "Selected tokens",
        comparison.tokens_match,
        f"{matched_tokens}/{total_positions} positions match{div_note}",
        use_color,
    )
    pre_div_note = ""
    if (
        div_pos is not None
        and div_pos > 0
        and comparison.reference.mode != "teacher-forcing"
    ):
        pre_div_note = (
            f" (pre-div pos 0..{div_pos - 1}: "
            f"max |Δlp|={_sci(comparison.pre_divergence_max_abs_diff)}, "
            f"mean={_sci(comparison.pre_divergence_mean_abs_diff)})"
        )
    _print_check(
        "Selected logprobs",
        comparison.selected_logprobs_close,
        (
            f"max |Δlp| = {_sci(comparison.max_selected_diff)}, "
            f"mean |Δlp| = {_sci(comparison.mean_selected_diff)}, "
            f"max |Δp| = {_sci(comparison.max_prob_diff)}"
            f"{pre_div_note}"
        ),
        use_color,
    )
    if comparison.non_finite_count > 0:
        _print_check(
            "Finite values",
            False,
            f"{comparison.non_finite_count} non-finite (NaN/Inf) logprob(s) detected",
            use_color,
        )
    if comparison.has_failed_finish_reason:
        _print_check(
            "Finish reason",
            False,
            f"abnormal finish_reason detected (ref={comparison.reference.finish_reason!r}, tgt={comparison.target.finish_reason!r})",
            use_color,
        )
    if comparison.compare_top_logprobs:
        rank_mode = "strict-rank" if comparison.strict_rank else "token-aligned"
        matched_top = sum(diff.top_tokens_match for diff in comparison.token_diffs)
        overlap_str = (
            f"{comparison.top_k_overlap_rate:.2%}"
            if comparison.top_k_overlap_rate is not None
            else "—"
        )
        rank_str = (
            f"{comparison.rank_match_rate:.2%}"
            if comparison.rank_match_rate is not None
            else "—"
        )
        _print_check(
            f"Top-K tokens ({rank_mode})",
            comparison.top_tokens_match,
            f"{matched_top}/{total_positions} pass, overlap={overlap_str}, exact-rank={rank_str}",
            use_color,
        )
        _print_check(
            "Top-K distribution",
            comparison.top_logprobs_close and comparison.kl_passed,
            (
                f"max |Δlp| = {_sci(comparison.max_top_diff)}, "
                f"max |Δp| = {_sci(comparison.max_top_prob_diff)}, "
                f"max KL = {_sci(comparison.max_kl_div)}, "
                f"max JS = {_sci(comparison.max_js_div)}"
            ),
            use_color,
        )
    _print_check("Overall", comparison.passed, "all checks must pass", use_color)

    # Select rows for the compact summary table.
    diffs = list(comparison.token_diffs)
    failed_diffs = [d for d in diffs if not d.passed(comparison.compare_top_logprobs)]
    if only_diff:
        shown_diffs = failed_diffs
    elif show_all or len(diffs) <= _DEFAULT_COMPACT_ROW_LIMIT:
        shown_diffs = diffs
    else:
        shown_set = {d.position for d in failed_diffs}
        worst = sorted(
            diffs,
            key=lambda d: d.abs_diff if d.abs_diff is not None else -1.0,
            reverse=True,
        )[:5]
        shown_set.update(d.position for d in worst)
        shown_set.add(diffs[0].position)
        shown_diffs = [d for d in diffs if d.position in shown_set]

    print("\nPer-position summary")
    if not shown_diffs:
        print("  All positions passed (use --show-all to inspect every row).")
    else:
        headers = [
            "Pos",
            "Ref Token",
            "Tgt Token",
            "Ref lp",
            "Tgt lp",
            "|Δlp|",
            "|Δp|",
            "KL",
            "Top-K",
            "Status",
        ]
        table_rows: list[list[str]] = []
        for diff in shown_diffs:
            pos_passed = diff.passed(comparison.compare_top_logprobs)
            ref = diff.reference
            tgt = diff.target
            matched_k = sum(1 for c in diff.aligned_candidates if c.token_match)
            total_k = max(
                len(ref.top_logprobs) if ref else 0,
                len(tgt.top_logprobs) if tgt else 0,
            )
            status_text = "PASS" if pos_passed else "FAIL"
            if diff.post_divergence:
                status_text += " [post-div]"
            table_rows.append(
                [
                    str(diff.position),
                    _quoted(ref.token) if ref else "—",
                    _quoted(tgt.token) if tgt else "—",
                    _number(ref.logprob if ref else None),
                    _number(tgt.logprob if tgt else None),
                    _sci(diff.abs_diff),
                    _sci(diff.prob_diff),
                    _sci(diff.kl_div),
                    f"{matched_k}/{total_k}" if total_k else "—",
                    status_text,
                ]
            )
        print(
            _format_aligned_table(
                headers, table_rows, right_align_cols=(0, 3, 4, 5, 6, 7)
            )
        )
        omitted = len(diffs) - len(shown_diffs)
        if omitted > 0:
            print(
                f"  ({omitted} passing position(s) omitted; pass --show-all to display all {len(diffs)} positions)"
            )

    # Expand Top-K candidate details for failed positions (or all if --show-all / single position).
    if comparison.compare_top_logprobs:
        if show_all:
            detail_diffs = diffs
        elif failed_diffs:
            detail_diffs = failed_diffs[:_DEFAULT_DETAIL_LIMIT]
        elif len(diffs) == 1 and not only_diff:
            detail_diffs = diffs
        else:
            detail_diffs = []

        if detail_diffs:
            mode_label = "strict-rank" if comparison.strict_rank else "token-aligned"
            print(f"\nTop-K candidate details ({mode_label}):")
            for diff in detail_diffs:
                pos_passed = diff.passed(comparison.compare_top_logprobs)
                post_tag = " [post-div]" if diff.post_divergence else ""
                print(
                    f"\n  Position {diff.position}: {status_badge(pos_passed, use_color)}{post_tag} "
                    f"(KL={_sci(diff.kl_div)}, JS={_sci(diff.js_div)})"
                )
                if not diff.aligned_candidates:
                    print("    No candidates were returned.")
                    continue
                cand_headers = [
                    "Ref#→Tgt#",
                    "Ref Token",
                    "Tgt Token",
                    "Ref lp",
                    "Tgt lp",
                    "|Δlp|",
                    "|Δp|",
                    "Status",
                ]
                cand_rows: list[list[str]] = []
                for cand in diff.aligned_candidates:
                    r_str = str(cand.ref_rank) if cand.ref_rank is not None else "—"
                    t_str = str(cand.tgt_rank) if cand.tgt_rank is not None else "—"
                    rank_cell = f"{r_str}→{t_str}"
                    if cand.token_match and not cand.rank_match:
                        rank_cell += "*"
                    cand_rows.append(
                        [
                            rank_cell,
                            _quoted(cand.reference.token) if cand.reference else "—",
                            _quoted(cand.target.token) if cand.target else "—",
                            _number(cand.reference.logprob if cand.reference else None),
                            _number(cand.target.logprob if cand.target else None),
                            _sci(cand.abs_diff),
                            _sci(cand.prob_diff),
                            "PASS" if cand.passed else "FAIL",
                        ]
                    )
                print(
                    _format_aligned_table(
                        cand_headers, cand_rows, right_align_cols=(3, 4, 5, 6)
                    )
                )
            if not show_all and len(failed_diffs) > _DEFAULT_DETAIL_LIMIT:
                print(
                    f"\n  ({len(failed_diffs) - _DEFAULT_DETAIL_LIMIT} more failed position(s) omitted; pass --show-all to display all)"
                )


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


def print_suite_comparison(
    case_comparisons: Sequence[tuple[str, ComparisonResult]],
    index: int,
    *,
    use_color: bool = False,
    only_diff: bool = False,
    show_all: bool = False,
) -> None:
    target_url = case_comparisons[0][1].target.base_url
    passed_cases = sum(1 for _, c in case_comparisons if c.passed)
    total_cases = len(case_comparisons)
    print_section(f"Suite Comparison #{index}: reference → {target_url}", use_color)
    _print_check(
        "Cases passed",
        passed_cases == total_cases,
        f"{passed_cases}/{total_cases} prompt cases passed",
        use_color,
    )
    headers = [
        "Case",
        "Pos",
        "Match",
        "First Div",
        "Max |Δlp|",
        "Max |Δp|",
        "Max KL",
        "Status",
    ]
    rows: list[list[str]] = []
    for name, comp in case_comparisons:
        matched = sum(d.token_match for d in comp.token_diffs)
        total = len(comp.token_diffs)
        div_str = (
            str(comp.first_divergence_pos)
            if comp.first_divergence_pos is not None
            else "—"
        )
        rows.append(
            [
                name,
                str(total),
                f"{matched}/{total}",
                div_str,
                _sci(comp.max_selected_diff),
                _sci(comp.max_prob_diff),
                _sci(comp.max_kl_div),
                "PASS" if comp.passed else "FAIL",
            ]
        )
    print(_format_aligned_table(headers, rows, right_align_cols=(1, 3, 4, 5, 6)))

    detail_cases = [
        (name, comp) for name, comp in case_comparisons if show_all or not comp.passed
    ]
    for sub_idx, (name, comp) in enumerate(detail_cases, start=1):
        print(f"\n  >>> Case: {name}")
        print_comparison(
            comp,
            sub_idx,
            use_color=use_color,
            only_diff=only_diff,
            show_all=show_all,
        )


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
