"""Pure data structures and numerical comparison for token logprobs (T07)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import zip_longest
from typing import Any, Optional, Sequence

from ai_infra_bench.utils.req import is_failed_finish_reason

_KL_EPS = 1e-12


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
