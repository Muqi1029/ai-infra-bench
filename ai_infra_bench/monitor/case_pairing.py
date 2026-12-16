"""Stable sample pairing, full-dataset filtering, and cursor pagination for eval cases."""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Any, Callable, Iterable, Mapping, Sequence

FLAG_RIGHT = 1
FLAG_FAILED = 2
FLAG_TRUNCATED = 4

VALID_CHANGE_FILTERS = frozenset(
    {
        "all",
        "regressed",
        "improved",
        "both_wrong",
        "both_right",
        "failed",
        "truncated",
        "missing",
        "changed",
        "wrong",
    }
)


def encode_cursor(payload: Any) -> str:
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def decode_cursor(cursor: str) -> Any:
    if not cursor or not isinstance(cursor, str):
        raise ValueError("cursor must be a non-empty string")
    padded = cursor + "=" * (-len(cursor) % 4)
    try:
        raw = base64.urlsafe_b64decode(padded.encode("ascii"))
        return json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"invalid pagination cursor: {cursor!r}") from exc


def compute_stable_sample_id(case: Mapping[str, Any]) -> str | None:
    """Derive a stable sample identity independent of response arrival order."""
    for key in ("sample_id", "case_id", "question_id", "id"):
        val = case.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()

    prompt = case.get("prompt")
    expected = case.get("expected")
    if prompt is not None and str(prompt).strip():
        digest_src = f"{str(prompt).strip()}\n<<<EXPECTED>>>\n{'' if expected is None else str(expected).strip()}"
        digest = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:16]
        return f"q_{digest}"
    return None


def deduplicate_eval_cases(
    cases: Sequence[Mapping[str, Any]],
    *,
    default_job_id: str | None = None,
    default_round: int | None = None,
) -> list[dict[str, Any]]:
    """Deduplicate dataset cases by (job_id, round, sample_id) deterministically."""
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, int, str]] = set()
    for pos, raw in enumerate(cases):
        item = dict(raw)
        if default_round is not None and (
            not isinstance(item.get("round"), int) or item["round"] < 1
        ):
            item["round"] = int(default_round)
        rnum = _case_round(item)
        job_key = str(item.get("job_id") or default_job_id or "")
        sid = compute_stable_sample_id(item)
        if sid is None:
            idx_val = item.get("index")
            sid = f"__idx_{idx_val}" if isinstance(idx_val, int) else f"__pos_{pos}"
        dkey = (job_key, rnum, sid)
        if dkey in seen:
            continue
        seen.add(dkey)
        deduped.append(item)
    return deduped


def _case_round(case: Mapping[str, Any]) -> int:
    raw = case.get("round")
    if isinstance(raw, int) and raw >= 1:
        return raw
    return 1


def _case_index(case: Mapping[str, Any], fallback: int) -> int:
    raw = case.get("index")
    if isinstance(raw, int):
        return raw
    return fallback


def _is_truncated(case: Mapping[str, Any] | None) -> bool:
    if not case:
        return False
    return bool(case.get("is_truncated") or case.get("finish_reason") == "length")


def _is_failed(case: Mapping[str, Any] | None) -> bool:
    if not case:
        return False
    return bool(case.get("is_failed"))


def _is_right(case: Mapping[str, Any] | None) -> bool:
    if not case:
        return False
    return bool(case.get("is_right") and not case.get("is_failed"))


def _classify_pair(
    base_case: Mapping[str, Any] | None,
    cand_case: Mapping[str, Any] | None,
) -> str:
    if base_case is None and cand_case is not None:
        return "missing_baseline"
    if cand_case is None and base_case is not None:
        return "missing_candidate"
    if base_case is None and cand_case is None:
        return "missing"

    b_right = _is_right(base_case)
    c_right = _is_right(cand_case)
    if b_right and not c_right:
        return "regressed"
    if not b_right and c_right:
        return "improved"
    if b_right and c_right:
        return "both_right"
    return "both_wrong"


def pair_dataset_cases(
    cand_cases: Sequence[Mapping[str, Any]],
    base_cases: Sequence[Mapping[str, Any]] | None = None,
    *,
    cand_dataset_version: str | None = None,
    base_dataset_version: str | None = None,
    round_filter: int | None = None,
) -> dict[str, Any]:
    """Pair baseline and candidate dataset cases deterministically.

    Pairing prefers ``(round, sample_id)`` (explicit ID or prompt+expected hash),
    falling back to ``(round, index)`` only for legacy records that lack prompt/ID
    metadata. If dataset versions conflict or stable keys do not overlap on legacy
    unidentifiable records, marks ``pairing_mode='unpaired'`` and exposes only
    single-side candidate details with a clear warning.
    """
    filtered_cand = [
        dict(c)
        for c in cand_cases
        if round_filter is None or _case_round(c) == round_filter
    ]
    filtered_base = (
        [
            dict(c)
            for c in base_cases
            if round_filter is None or _case_round(c) == round_filter
        ]
        if base_cases is not None
        else None
    )

    available_rounds = sorted(
        {
            *(_case_round(c) for c in cand_cases),
            *(_case_round(c) for c in (base_cases or ())),
        }
    )

    # Single-session mode (no baseline)
    if filtered_base is None:
        rows: list[dict[str, Any]] = []
        counts = _empty_counts()
        for pos, c in enumerate(filtered_cand):
            sid = compute_stable_sample_id(c) or f"idx_{_case_index(c, pos)}"
            rnum = _case_round(c)
            failed = _is_failed(c)
            trunc = _is_truncated(c)
            right = _is_right(c)
            if failed:
                counts["failed"] += 1
            if trunc:
                counts["truncated"] += 1
            if not right and not failed:
                counts["wrong"] += 1
            rows.append(
                {
                    **c,
                    "sample_id": sid,
                    "round": rnum,
                    "change": (
                        "single_right"
                        if right
                        else ("single_failed" if failed else "single_wrong")
                    ),
                    "is_truncated": trunc,
                    "is_failed": failed,
                    "is_right": right,
                    "baseline": None,
                    "candidate": dict(c),
                }
            )
        rows.sort(
            key=lambda item: (
                item["round"],
                _case_index(item, 0),
                str(item["sample_id"]),
            )
        )
        counts["total"] = len(rows)
        return {
            "pairing_mode": "single",
            "pairing_warning": None,
            "available_rounds": available_rounds,
            "counts": counts,
            "rows": rows,
        }

    # Check explicit dataset version mismatch
    if (
        cand_dataset_version
        and base_dataset_version
        and cand_dataset_version != base_dataset_version
    ):
        warning = (
            f"数据集版本不一致（基线 {base_dataset_version} vs 候选 {cand_dataset_version}），"
            "仅展示单侧候选明细"
        )
        single = pair_dataset_cases(cand_cases, None, round_filter=round_filter)
        single["pairing_mode"] = "unpaired"
        single["pairing_warning"] = warning
        return single

    # Determine whether stable sample IDs can be used
    cand_sids = [compute_stable_sample_id(c) for c in filtered_cand]
    base_sids = [compute_stable_sample_id(c) for c in filtered_base]
    both_have_stable = (
        bool(filtered_cand)
        and bool(filtered_base)
        and all(s is not None for s in cand_sids)
        and all(s is not None for s in base_sids)
    )

    pairing_mode = "stable_id"
    pairing_warning: str | None = None

    if both_have_stable:
        key_fn_cand = lambda c, i: (_case_round(c), compute_stable_sample_id(c))
        key_fn_base = lambda c, i: (_case_round(c), compute_stable_sample_id(c))
        # Verify uniqueness per (round, sample_id); if duplicates exist, disambiguate by occurrence
        cand_map, cand_order = _build_unique_key_map(filtered_cand, key_fn_cand)
        base_map, base_order = _build_unique_key_map(filtered_base, key_fn_base)
    else:
        # Legacy fallback: check whether explicit integer indices exist and are unique per round
        cand_has_idx = all(isinstance(c.get("index"), int) for c in filtered_cand)
        base_has_idx = all(isinstance(c.get("index"), int) for c in filtered_base)
        if cand_has_idx and base_has_idx:
            cand_raw_keys = [(_case_round(c), c["index"]) for c in filtered_cand]
            base_raw_keys = [(_case_round(c), c["index"]) for c in filtered_base]
            if len(set(cand_raw_keys)) == len(cand_raw_keys) and len(
                set(base_raw_keys)
            ) == len(base_raw_keys):
                pairing_mode = "legacy_index"
                pairing_warning = (
                    "旧记录缺少稳定样本标识，已按题号配对；请确认两侧使用同一数据集"
                )
                cand_map = {k: c for k, c in zip(cand_raw_keys, filtered_cand)}
                base_map = {k: c for k, c in zip(base_raw_keys, filtered_base)}
                cand_order = list(cand_raw_keys)
                base_order = list(base_raw_keys)
            else:
                single = pair_dataset_cases(cand_cases, None, round_filter=round_filter)
                single["pairing_mode"] = "unpaired"
                single["pairing_warning"] = (
                    "旧数据存在重复题号且缺少稳定样本 ID，无法可靠配对，仅展示候选单侧明细"
                )
                return single
        else:
            single = pair_dataset_cases(cand_cases, None, round_filter=round_filter)
            single["pairing_mode"] = "unpaired"
            single["pairing_warning"] = (
                "旧数据缺少稳定样本 ID 与题号，无法可靠配对，仅展示候选单侧明细"
            )
            return single

    all_keys_ordered: list[Any] = []
    seen_keys: set[Any] = set()
    for k in (*cand_order, *base_order):
        if k not in seen_keys:
            seen_keys.add(k)
            all_keys_ordered.append(k)

    # Check if zero keys overlap when both sides are non-empty -> incompatible sample sets
    overlap_count = sum(1 for k in all_keys_ordered if k in cand_map and k in base_map)
    if (
        filtered_cand
        and filtered_base
        and overlap_count == 0
        and pairing_mode == "stable_id"
    ):
        # Both have stable IDs (e.g. different prompts/datasets); keep explicit missing counts
        pairing_warning = "两侧样本无交集，所有题目均标记为单侧缺失"

    counts = _empty_counts()
    paired_rows: list[dict[str, Any]] = []
    for k in all_keys_ordered:
        b = base_map.get(k)
        c = cand_map.get(k)
        primary = c if c is not None else b
        assert primary is not None
        change = _classify_pair(b, c)
        b_trunc = _is_truncated(b)
        c_trunc = _is_truncated(c)
        b_fail = _is_failed(b)
        c_fail = _is_failed(c)

        if change == "regressed":
            counts["regressed"] += 1
        elif change == "improved":
            counts["improved"] += 1
        elif change == "both_wrong":
            counts["both_wrong"] += 1
        elif change == "both_right":
            counts["both_right"] += 1
        elif change in {"missing_baseline", "missing_candidate", "missing"}:
            counts["missing"] += 1
            if change == "missing_baseline":
                counts["missing_baseline"] += 1
            elif change == "missing_candidate":
                counts["missing_candidate"] += 1

        if b_fail or c_fail:
            counts["failed"] += 1
        if b_fail:
            counts["failed_baseline"] += 1
        if c_fail:
            counts["failed_candidate"] += 1
        if c_trunc:
            counts["truncated"] += 1
            counts["truncated_candidate"] += 1
        if b_trunc:
            counts["truncated_baseline"] += 1
        if c is not None and not _is_right(c) and not c_fail:
            counts["wrong"] += 1

        sample_id = compute_stable_sample_id(primary) or (
            str(k[1]) if isinstance(k, tuple) and len(k) > 1 else str(k)
        )
        rnum = _case_round(primary)
        sort_idx = _case_index(c if c is not None else b, 0)
        paired_rows.append(
            {
                **primary,
                "index": sort_idx,
                "sample_id": sample_id,
                "round": rnum,
                "change": change,
                "is_right": _is_right(c) if c is not None else None,
                "is_failed": c_fail if c is not None else None,
                "is_truncated": c_trunc if c is not None else None,
                "baseline_is_right": _is_right(b) if b is not None else None,
                "baseline_is_failed": b_fail if b is not None else None,
                "baseline_is_truncated": b_trunc if b is not None else None,
                "baseline": dict(b) if b is not None else None,
                "candidate": dict(c) if c is not None else None,
            }
        )

    paired_rows.sort(
        key=lambda item: (
            item["round"],
            item["index"] if isinstance(item.get("index"), int) else 0,
            str(item.get("sample_id") or ""),
        )
    )
    counts["total"] = len(paired_rows)
    counts["paired"] = overlap_count
    return {
        "pairing_mode": pairing_mode,
        "pairing_warning": pairing_warning,
        "available_rounds": available_rounds,
        "counts": counts,
        "rows": paired_rows,
    }


def _empty_counts() -> dict[str, int]:
    return {
        "total": 0,
        "paired": 0,
        "regressed": 0,
        "improved": 0,
        "both_wrong": 0,
        "both_right": 0,
        "wrong": 0,
        "failed": 0,
        "failed_baseline": 0,
        "failed_candidate": 0,
        "truncated": 0,
        "truncated_baseline": 0,
        "truncated_candidate": 0,
        "missing": 0,
        "missing_baseline": 0,
        "missing_candidate": 0,
    }


def _build_unique_key_map(
    items: Sequence[dict[str, Any]],
    key_fn: Any,
) -> tuple[dict[Any, dict[str, Any]], list[Any]]:
    seen_counts: dict[Any, int] = {}
    out: dict[Any, dict[str, Any]] = {}
    order: list[Any] = []
    for idx, item in enumerate(items):
        base_key = key_fn(item, idx)
        occ = seen_counts.get(base_key, 0)
        seen_counts[base_key] = occ + 1
        final_key = base_key if occ == 0 else (*base_key, occ)
        out[final_key] = item
        order.append(final_key)
    return out, order


def filter_and_paginate_cases(
    paired_result: Mapping[str, Any],
    *,
    change: str = "all",
    limit: int = 500,
    cursor: str | None = None,
) -> dict[str, Any]:
    """Filter paired cases on the FULL dataset first, then apply cursor pagination."""
    change_norm = (change or "all").strip().lower()
    if change_norm not in VALID_CHANGE_FILTERS:
        raise ValueError(
            f"invalid 'change' filter {change!r}; expected one of {sorted(VALID_CHANGE_FILTERS)}"
        )
    if limit < 1 or limit > 2000:
        raise ValueError("'limit' must be between 1 and 2000")

    offset = 0
    if cursor is not None:
        decoded = decode_cursor(cursor)
        if not isinstance(decoded, Mapping) or not isinstance(
            decoded.get("offset"), int
        ):
            raise ValueError("invalid cases pagination cursor")
        offset = decoded["offset"]
        if offset < 0:
            raise ValueError("invalid negative pagination offset")

    all_rows: list[dict[str, Any]] = list(paired_result.get("rows") or [])
    if change_norm == "all":
        matched = all_rows
    elif change_norm == "regressed":
        matched = [r for r in all_rows if r.get("change") == "regressed"]
    elif change_norm == "improved":
        matched = [r for r in all_rows if r.get("change") == "improved"]
    elif change_norm == "both_wrong":
        matched = [
            r
            for r in all_rows
            if r.get("change") == "both_wrong"
            and not r.get("is_failed")
            and not r.get("baseline_is_failed")
        ]
    elif change_norm == "both_right":
        matched = [r for r in all_rows if r.get("change") == "both_right"]
    elif change_norm == "changed":
        matched = [r for r in all_rows if r.get("change") in {"regressed", "improved"}]
    elif change_norm == "wrong":
        matched = [
            r for r in all_rows if r.get("is_right") is False and not r.get("is_failed")
        ]
    elif change_norm == "failed":
        matched = [
            r for r in all_rows if r.get("is_failed") or r.get("baseline_is_failed")
        ]
    elif change_norm == "truncated":
        matched = [
            r
            for r in all_rows
            if r.get("is_truncated") or r.get("baseline_is_truncated")
        ]
    elif change_norm == "missing":
        matched = [
            r for r in all_rows if str(r.get("change") or "").startswith("missing")
        ]
    else:
        matched = all_rows

    total_matched = len(matched)
    page = matched[offset : offset + limit]
    next_offset = offset + len(page)
    has_more = next_offset < total_matched
    next_cursor = encode_cursor({"offset": next_offset}) if has_more else None

    return {
        "cases": page,
        "total": total_matched,
        "total_cases": len(all_rows),
        "has_more": has_more,
        "next_cursor": next_cursor,
        "counts": paired_result.get("counts") or {},
        "pairing_mode": paired_result.get("pairing_mode"),
        "pairing_warning": paired_result.get("pairing_warning"),
        "available_rounds": paired_result.get("available_rounds") or [],
        "change": change_norm,
    }


# ---------------------------------------------------------------------------
# R10: Lightweight streaming / single-side indexed pairing without retaining
# case bodies (prompt / expected / answer_text) in RAM.
# ---------------------------------------------------------------------------

CaseStub = tuple[int, str | None, int | None, int, str, Any]
PairedStubRef = tuple[int, int, str, str, int | None, int | None, Any, Any]


def case_stub_from_dict(
    case: Mapping[str, Any],
    *,
    default_round: int = 1,
    default_job_id: str = "",
    loc: Any = None,
) -> CaseStub:
    """Extract only pairing key, round, index, bit-flags, job_id, and file locator."""
    raw_round = case.get("round")
    rnum = raw_round if isinstance(raw_round, int) and raw_round >= 1 else default_round
    sid = compute_stable_sample_id(case)
    raw_idx = case.get("index")
    idx = raw_idx if isinstance(raw_idx, int) else None
    is_fail = bool(case.get("is_failed"))
    is_right = bool(case.get("is_right") and not is_fail)
    is_trunc = bool(case.get("is_truncated") or case.get("finish_reason") == "length")
    flags = (
        (FLAG_RIGHT if is_right else 0)
        | (FLAG_FAILED if is_fail else 0)
        | (FLAG_TRUNCATED if is_trunc else 0)
    )
    job_val = case.get("job_id")
    job_id = str(job_val) if job_val else default_job_id
    return (rnum, sid, idx, flags, job_id, loc)


def _classify_flags(b_flags: int | None, c_flags: int | None) -> str:
    if b_flags is None and c_flags is not None:
        return "missing_baseline"
    if c_flags is None and b_flags is not None:
        return "missing_candidate"
    if b_flags is None and c_flags is None:
        return "missing"
    b_right = bool(b_flags & FLAG_RIGHT)
    c_right = bool(c_flags & FLAG_RIGHT)
    if b_right and not c_right:
        return "regressed"
    if not b_right and c_right:
        return "improved"
    if b_right and c_right:
        return "both_right"
    return "both_wrong"


def _matches_change_flags(
    change_norm: str,
    change: str,
    b_flags: int | None,
    c_flags: int | None,
) -> bool:
    if change_norm == "all":
        return True
    if change_norm == "regressed":
        return change == "regressed"
    if change_norm == "improved":
        return change == "improved"
    if change_norm == "both_right":
        return change == "both_right"
    if change_norm == "changed":
        return change in {"regressed", "improved"}
    if change_norm == "missing":
        return change.startswith("missing")
    b_fail = bool(b_flags & FLAG_FAILED) if b_flags is not None else False
    c_fail = bool(c_flags & FLAG_FAILED) if c_flags is not None else False
    if change_norm == "both_wrong":
        return change == "both_wrong" and not c_fail and not b_fail
    if change_norm == "wrong":
        return c_flags is not None and not bool(c_flags & FLAG_RIGHT) and not c_fail
    if change_norm == "failed":
        return c_fail or b_fail
    if change_norm == "truncated":
        b_trunc = bool(b_flags & FLAG_TRUNCATED) if b_flags is not None else False
        c_trunc = bool(c_flags & FLAG_TRUNCATED) if c_flags is not None else False
        return c_trunc or b_trunc
    return True


def _update_paired_counts(
    counts: dict[str, int],
    change: str,
    b_flags: int | None,
    c_flags: int | None,
) -> None:
    if change == "regressed":
        counts["regressed"] += 1
    elif change == "improved":
        counts["improved"] += 1
    elif change == "both_wrong":
        counts["both_wrong"] += 1
    elif change == "both_right":
        counts["both_right"] += 1
    elif change == "missing_baseline":
        counts["missing"] += 1
        counts["missing_baseline"] += 1
    elif change == "missing_candidate":
        counts["missing"] += 1
        counts["missing_candidate"] += 1

    b_fail = bool(b_flags & FLAG_FAILED) if b_flags is not None else False
    c_fail = bool(c_flags & FLAG_FAILED) if c_flags is not None else False
    b_trunc = bool(b_flags & FLAG_TRUNCATED) if b_flags is not None else False
    c_trunc = bool(c_flags & FLAG_TRUNCATED) if c_flags is not None else False

    if b_fail or c_fail:
        counts["failed"] += 1
    if b_fail:
        counts["failed_baseline"] += 1
    if c_fail:
        counts["failed_candidate"] += 1
    if c_trunc:
        counts["truncated"] += 1
        counts["truncated_candidate"] += 1
    if b_trunc:
        counts["truncated_baseline"] += 1
    if c_flags is not None and not bool(c_flags & FLAG_RIGHT) and not c_fail:
        counts["wrong"] += 1


def _validate_page_args(change: str, limit: int, cursor: str | None) -> tuple[str, int]:
    change_norm = (change or "all").strip().lower()
    if change_norm not in VALID_CHANGE_FILTERS:
        raise ValueError(
            f"invalid 'change' filter {change!r}; expected one of {sorted(VALID_CHANGE_FILTERS)}"
        )
    if limit < 1 or limit > 2000:
        raise ValueError("'limit' must be between 1 and 2000")
    offset = 0
    if cursor is not None:
        decoded = decode_cursor(cursor)
        if not isinstance(decoded, Mapping) or not isinstance(
            decoded.get("offset"), int
        ):
            raise ValueError("invalid cases pagination cursor")
        offset = decoded["offset"]
        if offset < 0:
            raise ValueError("invalid negative pagination offset")
    return change_norm, offset


def _iter_deduped_stubs(
    stubs: Iterable[CaseStub],
    *,
    dup_by_round: dict[int, int] | None = None,
) -> Iterable[tuple[int, str | None, int | None, int, str, Any]]:
    seen: set[Any] = set()
    for pos, stub in enumerate(stubs):
        rnum, sid, idx, flags, job_id, loc = stub
        dedup_sid = (
            sid
            if sid is not None
            else (f"__idx_{idx}" if idx is not None else f"__pos_{pos}")
        )
        dkey: Any = (rnum, dedup_sid) if not job_id else (job_id, rnum, dedup_sid)
        if dkey in seen:
            if dup_by_round is not None:
                dup_by_round[rnum] = dup_by_round.get(rnum, 0) + 1
            continue
        seen.add(dkey)
        yield (rnum, sid, idx, flags, job_id, loc)


def _finalize_page_refs(
    matched_refs: list[PairedStubRef],
    *,
    total_cases: int,
    offset: int,
    limit: int,
    change_norm: str,
    counts: dict[str, int],
    pairing_mode: str,
    pairing_warning: str | None,
    available_rounds: list[int],
    cand_total: int,
    base_total: int | None,
) -> dict[str, Any]:
    matched_refs.sort(key=lambda item: (item[0], item[1], item[2]))
    total_matched = len(matched_refs)
    page_refs = matched_refs[offset : offset + limit]
    next_offset = offset + len(page_refs)
    has_more = next_offset < total_matched
    next_cursor = encode_cursor({"offset": next_offset}) if has_more else None
    return {
        "page_refs": page_refs,
        "total": total_matched,
        "total_cases": total_cases,
        "has_more": has_more,
        "next_cursor": next_cursor,
        "counts": counts,
        "pairing_mode": pairing_mode,
        "pairing_warning": pairing_warning,
        "available_rounds": available_rounds,
        "change": change_norm,
        "cand_total": cand_total,
        "base_total": base_total,
    }


def _pair_single_side_streaming(
    cand_iter: Iterable[CaseStub],
    *,
    round_filter: int | None,
    collect_page: bool,
    change_norm: str,
    limit: int,
    offset: int,
    pairing_mode: str = "single",
    pairing_warning: str | None = None,
    base_total: int | None = None,
) -> dict[str, Any]:
    counts = _empty_counts()
    available_rounds_set: set[int] = set()
    matched_refs: list[PairedStubRef] = []
    cand_unique_by_round: dict[int, int] = {}
    cand_dup_by_round: dict[int, int] = {}
    cand_total = 0
    filtered_total = 0

    for rnum, sid, idx, flags, _job_id, loc in _iter_deduped_stubs(
        cand_iter, dup_by_round=cand_dup_by_round
    ):
        cand_total += 1
        cand_unique_by_round[rnum] = cand_unique_by_round.get(rnum, 0) + 1
        available_rounds_set.add(rnum)
        if round_filter is not None and rnum != round_filter:
            continue
        pos = filtered_total
        filtered_total += 1
        right = bool(flags & FLAG_RIGHT)
        failed = bool(flags & FLAG_FAILED)
        trunc = bool(flags & FLAG_TRUNCATED)
        if failed:
            counts["failed"] += 1
        if trunc:
            counts["truncated"] += 1
        if not right and not failed:
            counts["wrong"] += 1
        if collect_page:
            ch = (
                "single_right"
                if right
                else ("single_failed" if failed else "single_wrong")
            )
            if _matches_change_flags(change_norm, ch, None, flags):
                eff_sid = (
                    sid if sid is not None else f"idx_{idx if idx is not None else pos}"
                )
                sort_idx = idx if idx is not None else 0
                matched_refs.append(
                    (rnum, sort_idx, eff_sid, ch, None, flags, None, loc)
                )

    counts["total"] = filtered_total
    avail_rounds = sorted(available_rounds_set)
    if not collect_page:
        return {
            "pairing_mode": pairing_mode,
            "pairing_warning": pairing_warning,
            "available_rounds": avail_rounds,
            "counts": counts,
            "cand_total": cand_total,
            "base_total": base_total,
            "cand_unique_by_round": cand_unique_by_round,
            "cand_dup_by_round": cand_dup_by_round,
            "base_unique_by_round": {},
            "base_dup_by_round": {},
        }
    return _finalize_page_refs(
        matched_refs,
        total_cases=filtered_total,
        offset=offset,
        limit=limit,
        change_norm=change_norm,
        counts=counts,
        pairing_mode=pairing_mode,
        pairing_warning=pairing_warning,
        available_rounds=avail_rounds,
        cand_total=cand_total,
        base_total=base_total,
    )


def _pair_stubs_fallback(
    cand_iter_factory: Callable[[], Iterable[CaseStub]],
    base_iter_factory: Callable[[], Iterable[CaseStub]],
    *,
    round_filter: int | None,
    collect_page: bool,
    change_norm: str,
    limit: int,
    offset: int,
) -> dict[str, Any]:
    """Lightweight stub fallback for legacy records lacking stable IDs or empty sides."""
    cand_dup_by_round: dict[int, int] = {}
    base_dup_by_round: dict[int, int] = {}
    cand_all = list(
        _iter_deduped_stubs(cand_iter_factory(), dup_by_round=cand_dup_by_round)
    )
    base_all = list(
        _iter_deduped_stubs(base_iter_factory(), dup_by_round=base_dup_by_round)
    )
    cand_unique_by_round: dict[int, int] = {}
    for s in cand_all:
        cand_unique_by_round[s[0]] = cand_unique_by_round.get(s[0], 0) + 1
    base_unique_by_round: dict[int, int] = {}
    for s in base_all:
        base_unique_by_round[s[0]] = base_unique_by_round.get(s[0], 0) + 1
    available_rounds = sorted({*(s[0] for s in cand_all), *(s[0] for s in base_all)})
    filtered_cand = [
        s for s in cand_all if round_filter is None or s[0] == round_filter
    ]
    filtered_base = [
        s for s in base_all if round_filter is None or s[0] == round_filter
    ]

    cand_has_idx = all(s[2] is not None for s in filtered_cand)
    base_has_idx = all(s[2] is not None for s in filtered_base)
    if not (cand_has_idx and base_has_idx):
        return _pair_single_side_streaming(
            cand_iter_factory(),
            round_filter=round_filter,
            collect_page=collect_page,
            change_norm=change_norm,
            limit=limit,
            offset=offset,
            pairing_mode="unpaired",
            pairing_warning="旧数据缺少稳定样本 ID 与题号，无法可靠配对，仅展示候选单侧明细",
            base_total=len(base_all),
        )

    cand_keys = [(s[0], s[2]) for s in filtered_cand]
    base_keys = [(s[0], s[2]) for s in filtered_base]
    if len(set(cand_keys)) != len(cand_keys) or len(set(base_keys)) != len(base_keys):
        return _pair_single_side_streaming(
            cand_iter_factory(),
            round_filter=round_filter,
            collect_page=collect_page,
            change_norm=change_norm,
            limit=limit,
            offset=offset,
            pairing_mode="unpaired",
            pairing_warning="旧数据存在重复题号且缺少稳定样本 ID，无法可靠配对，仅展示候选单侧明细",
            base_total=len(base_all),
        )

    base_map = {k: s for k, s in zip(base_keys, filtered_base)}
    counts = _empty_counts()
    matched_refs: list[PairedStubRef] = []
    overlap_count = 0
    total_rows = 0

    for k, cs in zip(cand_keys, filtered_cand):
        bs = base_map.pop(k, None)
        b_flags = bs[3] if bs is not None else None
        c_flags = cs[3]
        if bs is not None:
            overlap_count += 1
        ch = _classify_flags(b_flags, c_flags)
        _update_paired_counts(counts, ch, b_flags, c_flags)
        total_rows += 1
        if collect_page and _matches_change_flags(change_norm, ch, b_flags, c_flags):
            eff_sid = cs[1] or str(k[1])
            sort_idx = cs[2] if cs[2] is not None else 0
            matched_refs.append(
                (
                    cs[0],
                    sort_idx,
                    eff_sid,
                    ch,
                    b_flags,
                    c_flags,
                    bs[5] if bs else None,
                    cs[5],
                )
            )

    for k, bs in base_map.items():
        b_flags = bs[3]
        _update_paired_counts(counts, "missing_candidate", b_flags, None)
        total_rows += 1
        if collect_page and _matches_change_flags(
            change_norm, "missing_candidate", b_flags, None
        ):
            eff_sid = bs[1] or str(k[1])
            sort_idx = bs[2] if bs[2] is not None else 0
            matched_refs.append(
                (
                    bs[0],
                    sort_idx,
                    eff_sid,
                    "missing_candidate",
                    b_flags,
                    None,
                    bs[5],
                    None,
                )
            )

    counts["total"] = total_rows
    counts["paired"] = overlap_count
    pairing_mode = "legacy_index"
    pairing_warning = "旧记录缺少稳定样本标识，已按题号配对；请确认两侧使用同一数据集"
    if not collect_page:
        return {
            "pairing_mode": pairing_mode,
            "pairing_warning": pairing_warning,
            "available_rounds": available_rounds,
            "counts": counts,
            "cand_total": len(cand_all),
            "base_total": len(base_all),
            "cand_unique_by_round": cand_unique_by_round,
            "cand_dup_by_round": cand_dup_by_round,
            "base_unique_by_round": base_unique_by_round,
            "base_dup_by_round": base_dup_by_round,
        }
    return _finalize_page_refs(
        matched_refs,
        total_cases=total_rows,
        offset=offset,
        limit=limit,
        change_norm=change_norm,
        counts=counts,
        pairing_mode=pairing_mode,
        pairing_warning=pairing_warning,
        available_rounds=available_rounds,
        cand_total=len(cand_all),
        base_total=len(base_all),
    )


def pair_dataset_stubs_streaming(
    cand_iter_factory: Callable[[], Iterable[CaseStub]],
    base_iter_factory: Callable[[], Iterable[CaseStub]] | None = None,
    *,
    cand_dataset_version: str | None = None,
    base_dataset_version: str | None = None,
    round_filter: int | None = None,
    collect_page: bool = False,
    change: str = "all",
    limit: int = 500,
    cursor: str | None = None,
) -> dict[str, Any]:
    """Single-side lightweight index + streaming second-side pairing (R10).

    Retains only compact keys/flags/byte-offsets (never prompt or answer bodies),
    preserves exact full-dataset filtering before pagination, and matches
    ``pair_dataset_cases`` + ``filter_and_paginate_cases`` semantics.
    """
    change_norm, offset = (
        _validate_page_args(change, limit, cursor) if collect_page else ("all", 0)
    )

    if base_iter_factory is None:
        return _pair_single_side_streaming(
            cand_iter_factory(),
            round_filter=round_filter,
            collect_page=collect_page,
            change_norm=change_norm,
            limit=limit,
            offset=offset,
        )

    if (
        cand_dataset_version
        and base_dataset_version
        and cand_dataset_version != base_dataset_version
    ):
        warning = (
            f"数据集版本不一致（基线 {base_dataset_version} vs 候选 {cand_dataset_version}），"
            "仅展示单侧候选明细"
        )
        base_total = (
            sum(1 for _ in _iter_deduped_stubs(base_iter_factory()))
            if not collect_page
            else None
        )
        return _pair_single_side_streaming(
            cand_iter_factory(),
            round_filter=round_filter,
            collect_page=collect_page,
            change_norm=change_norm,
            limit=limit,
            offset=offset,
            pairing_mode="unpaired",
            pairing_warning=warning,
            base_total=base_total,
        )

    # Pass 1: Build compact single-side index for baseline (no bodies retained!)
    base_index: dict[Any, tuple[int | None, int, Any]] = {}
    base_occ: dict[tuple[int, str], int] = {}
    seen_base_dedup: set[Any] | None = None
    first_base_job: str | None = None
    base_single_job = True
    available_rounds_set: set[int] = set()
    base_unique_by_round: dict[int, int] = {}
    base_dup_by_round: dict[int, int] = {}
    base_total = 0
    base_filtered = 0
    base_all_stable = True

    for pos, (rnum, sid, idx, flags, job_id, loc) in enumerate(base_iter_factory()):
        if sid is None:
            if round_filter is None or rnum == round_filter:
                base_all_stable = False
                break
            available_rounds_set.add(rnum)
            continue

        if first_base_job is None:
            first_base_job = job_id
        elif job_id != first_base_job and base_single_job:
            base_single_job = False
            # Promote existing keys into explicit dedup set for multi-job deduplication
            seen_base_dedup = {(first_base_job, k[0], k[1]) for k in base_index}

        key2 = (rnum, sid)
        if base_single_job:
            if round_filter is None:
                if key2 in base_index:
                    base_dup_by_round[rnum] = base_dup_by_round.get(rnum, 0) + 1
                    continue
                base_total += 1
                base_unique_by_round[rnum] = base_unique_by_round.get(rnum, 0) + 1
                available_rounds_set.add(rnum)
                base_filtered += 1
                base_index[key2] = (idx, flags, loc)
            else:
                if seen_base_dedup is None:
                    seen_base_dedup = set()
                if key2 in seen_base_dedup:
                    base_dup_by_round[rnum] = base_dup_by_round.get(rnum, 0) + 1
                    continue
                seen_base_dedup.add(key2)
                base_total += 1
                base_unique_by_round[rnum] = base_unique_by_round.get(rnum, 0) + 1
                available_rounds_set.add(rnum)
                if rnum == round_filter:
                    base_filtered += 1
                    base_index[key2] = (idx, flags, loc)
        else:
            assert seen_base_dedup is not None
            dkey = (job_id, rnum, sid)
            if dkey in seen_base_dedup:
                base_dup_by_round[rnum] = base_dup_by_round.get(rnum, 0) + 1
                continue
            seen_base_dedup.add(dkey)
            base_total += 1
            base_unique_by_round[rnum] = base_unique_by_round.get(rnum, 0) + 1
            available_rounds_set.add(rnum)
            if round_filter is not None and rnum != round_filter:
                continue
            base_filtered += 1
            if key2 not in base_index:
                base_index[key2] = (idx, flags, loc)
            else:
                occ = base_occ.get(key2, 1)
                base_occ[key2] = occ + 1
                base_index[(rnum, sid, occ)] = (idx, flags, loc)

    # Free dedup set before streaming candidate side
    seen_base_dedup = None
    base_occ.clear()

    if not base_all_stable or base_filtered == 0:
        base_index.clear()
        return _pair_stubs_fallback(
            cand_iter_factory,
            base_iter_factory,
            round_filter=round_filter,
            collect_page=collect_page,
            change_norm=change_norm,
            limit=limit,
            offset=offset,
        )

    # Pass 2: Stream candidate stubs one at a time against base_index
    counts = _empty_counts()
    matched_refs: list[PairedStubRef] = []
    overlap_count = 0
    total_rows = 0
    cand_unique_by_round: dict[int, int] = {}
    cand_dup_by_round: dict[int, int] = {}
    cand_total = 0
    cand_filtered = 0
    cand_occ: dict[tuple[int, str], int] = {}
    seen_cand_dedup: set[Any] = set()
    first_cand_job: str | None = None
    cand_single_job = True

    for rnum, sid, idx, flags, job_id, loc in cand_iter_factory():
        if sid is None:
            if round_filter is None or rnum == round_filter:
                base_index.clear()
                seen_cand_dedup.clear()
                return _pair_stubs_fallback(
                    cand_iter_factory,
                    base_iter_factory,
                    round_filter=round_filter,
                    collect_page=collect_page,
                    change_norm=change_norm,
                    limit=limit,
                    offset=offset,
                )
            available_rounds_set.add(rnum)
            continue

        if first_cand_job is None:
            first_cand_job = job_id
        elif job_id != first_cand_job and cand_single_job:
            cand_single_job = False
            seen_cand_dedup = {(first_cand_job, k[0], k[1]) for k in seen_cand_dedup}

        key2 = (rnum, sid)
        if cand_single_job:
            if key2 in seen_cand_dedup:
                cand_dup_by_round[rnum] = cand_dup_by_round.get(rnum, 0) + 1
                continue
            seen_cand_dedup.add(key2)
            lookup_key: Any = key2
        else:
            dkey = (job_id, rnum, sid)
            if dkey in seen_cand_dedup:
                cand_dup_by_round[rnum] = cand_dup_by_round.get(rnum, 0) + 1
                continue
            seen_cand_dedup.add(dkey)
            occ = cand_occ.get(key2, 0)
            cand_occ[key2] = occ + 1
            lookup_key = key2 if occ == 0 else (rnum, sid, occ)

        cand_total += 1
        cand_unique_by_round[rnum] = cand_unique_by_round.get(rnum, 0) + 1
        available_rounds_set.add(rnum)
        if round_filter is not None and rnum != round_filter:
            continue
        cand_filtered += 1

        b_entry = base_index.pop(lookup_key, None)
        if b_entry is not None:
            overlap_count += 1
            _b_idx, b_flags, b_loc = b_entry
        else:
            b_flags, b_loc = None, None

        ch = _classify_flags(b_flags, flags)
        _update_paired_counts(counts, ch, b_flags, flags)
        total_rows += 1
        if collect_page and _matches_change_flags(change_norm, ch, b_flags, flags):
            sort_idx = idx if idx is not None else 0
            matched_refs.append((rnum, sort_idx, sid, ch, b_flags, flags, b_loc, loc))

    seen_cand_dedup.clear()
    cand_occ.clear()

    if cand_filtered == 0:
        base_index.clear()
        return _pair_stubs_fallback(
            cand_iter_factory,
            base_iter_factory,
            round_filter=round_filter,
            collect_page=collect_page,
            change_norm=change_norm,
            limit=limit,
            offset=offset,
        )

    # Process remaining unmatched baseline entries -> missing_candidate
    for b_key, (b_idx, b_flags, b_loc) in base_index.items():
        rnum = b_key[0]
        sid = str(b_key[1])
        _update_paired_counts(counts, "missing_candidate", b_flags, None)
        total_rows += 1
        if collect_page and _matches_change_flags(
            change_norm, "missing_candidate", b_flags, None
        ):
            sort_idx = b_idx if b_idx is not None else 0
            matched_refs.append(
                (rnum, sort_idx, sid, "missing_candidate", b_flags, None, b_loc, None)
            )
    base_index.clear()

    counts["total"] = total_rows
    counts["paired"] = overlap_count
    pairing_warning: str | None = None
    if cand_filtered > 0 and base_filtered > 0 and overlap_count == 0:
        pairing_warning = "两侧样本无交集，所有题目均标记为单侧缺失"
    avail_rounds = sorted(available_rounds_set)

    if not collect_page:
        return {
            "pairing_mode": "stable_id",
            "pairing_warning": pairing_warning,
            "available_rounds": avail_rounds,
            "counts": counts,
            "cand_total": cand_total,
            "base_total": base_total,
            "cand_unique_by_round": cand_unique_by_round,
            "cand_dup_by_round": cand_dup_by_round,
            "base_unique_by_round": base_unique_by_round,
            "base_dup_by_round": base_dup_by_round,
        }
    return _finalize_page_refs(
        matched_refs,
        total_cases=total_rows,
        offset=offset,
        limit=limit,
        change_norm=change_norm,
        counts=counts,
        pairing_mode="stable_id",
        pairing_warning=pairing_warning,
        available_rounds=avail_rounds,
        cand_total=cand_total,
        base_total=base_total,
    )
