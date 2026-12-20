"""Offline result-directory and schema v1 JSONL ingestion helpers for AIB Studio."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from ai_infra_bench.monitor.sanitize import redact_secrets, sanitize_json_value
from ai_infra_bench.monitor.telemetry import report_to_platform
from ai_infra_bench.utils.req import sanitize_url

logger = logging.getLogger(__name__)

_MAX_INLINE_DETAILS_PER_RUN = 5000


def _read_jsonl_bounded(
    path: Path, *, max_rows: int = _MAX_INLINE_DETAILS_PER_RUN
) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                text = line.strip()
                if not text:
                    continue
                obj = json.loads(text)
                if isinstance(obj, Mapping):
                    rows.append(dict(obj))
                if len(rows) >= max_rows:
                    break
    except (OSError, ValueError) as exc:
        logger.debug("Skipping unreadable detail JSONL %s: %s", path, exc)
    return rows


def _extract_server_info_from_revision(
    revision_obj: Mapping[str, Any] | None,
    *,
    model: str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not isinstance(revision_obj, Mapping):
        return None, None
    srv_args = (
        dict(revision_obj["server_args"])
        if isinstance(revision_obj.get("server_args"), Mapping)
        else {}
    )
    parallel = (
        revision_obj.get("parallel")
        if isinstance(revision_obj.get("parallel"), Mapping)
        else {}
    )
    server_info: dict[str, Any] = {}
    if engine := revision_obj.get("engine"):
        if engine != "unknown":
            server_info["engine"] = str(engine)
    if ver := revision_obj.get("service_version"):
        if ver != "unknown":
            server_info["version"] = str(ver)
    if model:
        server_info["model"] = model
    if quant := revision_obj.get("quantization"):
        if quant != "unknown":
            server_info["quantization"] = quant
    for pk in ("tp_size", "dp_size", "ep_size", "pp_size"):
        if parallel.get(pk) not in (None, "unknown"):
            server_info[pk] = parallel[pk]
            srv_args.setdefault(pk, parallel[pk])
    if srv_args:
        server_info["server_args"] = redact_secrets(srv_args)

    hw_raw = revision_obj.get("hardware")
    hardware_info: dict[str, Any] | None = None
    if isinstance(hw_raw, Mapping) and hw_raw:
        hardware_info = redact_secrets(dict(hw_raw))
    elif isinstance(hw_raw, str) and hw_raw.strip() and hw_raw.strip() != "unknown":
        hardware_info = {"summary": hw_raw.strip()}

    return (server_info or None), hardware_info


def _convert_perf_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    wl = rec.get("workload") if isinstance(rec.get("workload"), Mapping) else {}
    summary = dict(rec.get("summary") or {})
    metrics = dict(rec.get("metrics") or {})
    round_num = int(rec.get("round") or 1)
    model = rec.get("model")
    mode = str(wl.get("mode") or "concurrency")
    max_conc = wl.get("max_concurrency")
    req_rate = wl.get("request_rate")

    config_snapshot: dict[str, Any] = {
        "model": model,
        "dataset": wl.get("dataset"),
        "input_len": wl.get("input_len"),
        "output_len": wl.get("output_len"),
        "random_range_ratio": wl.get("random_range_ratio"),
        "cache_ratio": wl.get("cache_ratio"),
        "num_requests": wl.get("num_requests"),
        "max_concurrency": max_conc,
        "request_rate": req_rate,
        "burstiness": wl.get("burstiness"),
        "seed": wl.get("seed"),
        "payload_digest": wl.get("payload_digest"),
        "override_payload_digest": wl.get("override_payload_digest"),
        "override_params": wl.get("sampling"),
        "override_payload": wl.get("override_payload"),
        "warmup": wl.get("warmup"),
        "num_warmup_requests": wl.get("num_warmup_requests"),
        "disable_warmup": wl.get("disable_warmup"),
        "flush_cache": wl.get("flush_cache"),
        "disable_flush_cache": wl.get("disable_flush_cache"),
        "goodput_slo_ms": wl.get("goodput_slo_ms"),
    }
    config_snapshot = {k: v for k, v in config_snapshot.items() if v is not None}

    yaml_record: dict[str, Any] = {
        "label": str(rec.get("label") or ""),
        "mode": mode,
        "max_concurrency": max_conc if isinstance(max_conc, int) else None,
        "peak_concurrency": summary.get("peak_concurrency"),
        "request_rate": req_rate,
        "summary": summary,
        "metrics": metrics,
        "spec_tokens": metrics.get("spec_tokens") or {},
        "finish_reasons": summary.get("finish_reasons") or {},
    }
    if rec.get("service_version") not in (None, "", "unknown"):
        config_snapshot["service_version"] = rec["service_version"]

    return {
        "subcommand": str(rec.get("subcommand") or "bench"),
        "workload": str(wl.get("name") or wl.get("dataset") or "bench"),
        "round": round_num,
        "status": str(rec.get("status") or "ok"),
        "incomplete_reason": rec.get("incomplete_reason"),
        "record": yaml_record,
        "config_snapshot": redact_secrets(config_snapshot),
    }


def _convert_dataset_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    wl = rec.get("workload") if isinstance(rec.get("workload"), Mapping) else {}
    summary = dict(rec.get("summary") or {})
    dataset_name = str(wl.get("dataset") or wl.get("name") or "dataset")
    round_num = int(rec.get("round") or 1)
    samples = rec.get("samples") if isinstance(rec.get("samples"), list) else []
    config_snapshot = {
        "model": rec.get("model"),
        "dataset": dataset_name,
        "workload_name": wl.get("name"),
        "num_shots": wl.get("num_shots"),
        "num_questions": wl.get("num_questions"),
        "max_concurrency": wl.get("max_concurrency"),
        "seed": wl.get("seed"),
        "dataset_digest": wl.get("dataset_digest"),
        "prompt_template_digest": wl.get("prompt_template_digest"),
        "sampling": wl.get("sampling"),
    }
    config_snapshot = {k: v for k, v in config_snapshot.items() if v is not None}
    return {
        "eval_type": "dataset",
        "suite_name": str(wl.get("name") or dataset_name),
        "status": str(rec.get("status") or "ok"),
        "passed": rec.get("passed"),
        "incomplete_reason": rec.get("incomplete_reason"),
        "round": round_num,
        "dataset_version": wl.get("dataset_digest"),
        "correct_rate": summary.get("accuracy"),
        "wrong_rate": summary.get("wrong_rate"),
        "failed_rate": summary.get("failed_rate"),
        "truncated_rate": summary.get("truncated_rate"),
        "config_snapshot": redact_secrets(config_snapshot),
        "summary": summary,
        "cases": samples,
    }


def _convert_logits_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    wl = rec.get("workload") if isinstance(rec.get("workload"), Mapping) else {}
    summary = dict(rec.get("summary") or {})
    suite_name = str(wl.get("name") or "eval-logits")
    captured = (
        rec.get("captured_tokens")
        if isinstance(rec.get("captured_tokens"), list)
        else []
    )
    comparisons = (
        rec.get("comparisons") if isinstance(rec.get("comparisons"), list) else []
    )
    cases: list[Any] = []
    out_summary = dict(summary)
    out_summary.setdefault("reference_mode", wl.get("reference_mode") or "capture")
    if captured:
        cases = captured
        out_summary.setdefault("tokens", captured)
        out_summary.setdefault("total_positions", len(captured))
    elif comparisons:
        first = comparisons[0] if isinstance(comparisons[0], Mapping) else {}
        if isinstance(first.get("positions"), list):
            cases = list(first["positions"])
        elif isinstance(first.get("cases"), list):
            cases = list(first["cases"])
        for k, v in first.items():
            if k != "positions":
                out_summary.setdefault(k, v)

    config_snapshot = {
        "model": rec.get("model"),
        "step_name": suite_name,
        "reference_mode": wl.get("reference_mode"),
        "prompt_digest": wl.get("prompt_digest"),
        "seed": wl.get("seed"),
        "sampling": wl.get("sampling"),
        "override_payload_digest": wl.get("override_payload_digest"),
        "rtol": wl.get("rtol"),
        "atol": wl.get("atol"),
        "max_tokens": wl.get("max_tokens"),
        "top_logprobs": wl.get("top_logprobs"),
    }
    config_snapshot = {k: v for k, v in config_snapshot.items() if v is not None}
    return {
        "eval_type": "logits",
        "suite_name": suite_name,
        "status": str(rec.get("status") or "ok"),
        "passed": rec.get("passed"),
        "incomplete_reason": rec.get("incomplete_reason"),
        "round": int(rec.get("round") or 1),
        "correct_rate": out_summary.get("token_match_rate"),
        "ref_base_url": wl.get("ref_base_url") or out_summary.get("reference_url"),
        "config_snapshot": redact_secrets(config_snapshot),
        "summary": out_summary,
        "cases": cases,
    }


def _convert_hidden_states_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    wl = rec.get("workload") if isinstance(rec.get("workload"), Mapping) else {}
    summary = dict(rec.get("summary") or {})
    return {
        "eval_type": "hidden_states",
        "suite_name": str(wl.get("name") or "eval-hidden-states"),
        "status": str(rec.get("status") or "ok"),
        "passed": rec.get("passed"),
        "incomplete_reason": rec.get("incomplete_reason"),
        "round": int(rec.get("round") or 1),
        "correct_rate": summary.get("close_ratio"),
        "ref_base_url": wl.get("ref_base_url") or summary.get("reference_url"),
        "config_snapshot": redact_secrets(dict(wl)),
        "summary": summary,
        "cases": [],
    }


def _convert_badcase_or_specialty_record(
    rec: Mapping[str, Any],
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    kind = str(rec.get("kind") or "badcase")
    wl = rec.get("workload") if isinstance(rec.get("workload"), Mapping) else {}
    summary = dict(rec.get("summary") or {})
    suite_name = str(wl.get("name") or kind)
    round_num = int(rec.get("round") or 1)
    cases: list[dict[str, Any]] = []
    if isinstance(rec.get("cases"), list):
        cases = [dict(c) for c in rec["cases"] if isinstance(c, Mapping)]
    elif base_dir is not None:
        details_rel = rec.get("details_path") or summary.get("details_path")
        cand_paths: list[Path] = []
        if isinstance(details_rel, str) and details_rel.strip():
            cand_paths.append((base_dir / details_rel).resolve())
        cand_paths.extend(
            [
                (base_dir / "cases.jsonl").resolve(),
                (base_dir / "details" / "cases.jsonl").resolve(),
            ]
        )
        root_resolved = base_dir.resolve()
        for cand_path in cand_paths:
            try:
                cand_path.relative_to(root_resolved)
            except ValueError:
                continue
            if cand_path.is_file():
                cases = _read_jsonl_bounded(cand_path)
                break

    # Load sibling expected.json manifest when present so Studio badcase compare reconciles cleanly.
    if base_dir is not None and "expected_manifest" not in summary:
        exp_rel = rec.get("expected_path") or summary.get("expected_path")
        exp_cands: list[Path] = []
        if isinstance(exp_rel, str) and exp_rel.strip():
            exp_cands.append((base_dir / exp_rel).resolve())
        exp_cands.extend(
            [
                (base_dir / "expected.json").resolve(),
                (base_dir / "details" / "expected.json").resolve(),
            ]
        )
        root_resolved = base_dir.resolve()
        for exp_path in exp_cands:
            try:
                exp_path.relative_to(root_resolved)
            except ValueError:
                continue
            if exp_path.is_file():
                try:
                    loaded_manifest = json.loads(exp_path.read_text(encoding="utf-8"))
                    if isinstance(loaded_manifest, Mapping):
                        summary["expected_manifest"] = dict(loaded_manifest)
                        break
                except (OSError, ValueError):
                    pass

    normalized_cases: list[dict[str, Any]] = []
    for row in cases:
        item = dict(row)
        if item.get("case_id"):
            item.setdefault("round", round_num)
            item.setdefault("attempt", 1)
            if "failure_type" not in item and "passed" in item:
                item["failure_type"] = "ok" if item["passed"] else "assertion_failed"
        normalized_cases.append(item)
    cases = normalized_cases
    total = summary.get("total_cases") or summary.get("valid_attempts") or len(cases)
    passed_cnt = summary.get("passed_cases") or summary.get("passed_attempts")
    correct_rate = summary.get("pass_rate")
    if correct_rate is None and isinstance(total, (int, float)) and total > 0:
        if isinstance(passed_cnt, (int, float)):
            correct_rate = round(float(passed_cnt) / float(total), 6)
    return {
        "eval_type": "badcase" if kind in {"badcase", "stress"} else kind,
        "suite_name": suite_name,
        "status": str(rec.get("status") or "ok"),
        "passed": rec.get("passed"),
        "incomplete_reason": rec.get("incomplete_reason"),
        "round": int(rec.get("round") or 1),
        "correct_rate": correct_rate,
        "wrong_rate": summary.get("assertion_fail_rate"),
        "failed_rate": summary.get("request_error_rate"),
        "config_snapshot": redact_secrets(dict(wl)),
        "summary": summary,
        "cases": redact_secrets(cases),
    }


def convert_schema_v1_records_to_ingest_items(
    records: Sequence[Mapping[str, Any]],
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Convert schema v1 result records into Studio ``kind='suite'`` ingest items."""
    bench_runs: list[dict[str, Any]] = []
    correctness_runs: list[dict[str, Any]] = []
    inferred_model: str | None = None
    inferred_revision: str | None = None
    inferred_label: str | None = None
    server_info: dict[str, Any] | None = None
    hardware_info: dict[str, Any] | None = None

    for raw in records:
        if not isinstance(raw, Mapping):
            continue
        kind = str(raw.get("kind") or "")
        if not inferred_model and isinstance(raw.get("model"), str) and raw["model"].strip():
            inferred_model = raw["model"].strip()
        if (
            not inferred_revision
            and isinstance(raw.get("service_version"), str)
            and raw["service_version"].strip()
            and raw["service_version"].strip() != "unknown"
        ):
            inferred_revision = raw["service_version"].strip()
        if not inferred_label and isinstance(raw.get("label"), str) and raw["label"].strip():
            inferred_label = raw["label"].strip()

        if server_info is None or hardware_info is None:
            si, hi = _extract_server_info_from_revision(
                raw.get("revision") if isinstance(raw.get("revision"), Mapping) else None,
                model=inferred_model,
            )
            if server_info is None and si:
                server_info = si
            if hardware_info is None and hi:
                hardware_info = hi

        if kind == "performance":
            bench_runs.append(_convert_perf_record(raw))
        elif kind == "eval_dataset":
            correctness_runs.append(_convert_dataset_record(raw))
        elif kind == "eval_logits":
            correctness_runs.append(_convert_logits_record(raw))
        elif kind == "eval_hidden_states":
            correctness_runs.append(_convert_hidden_states_record(raw))
        elif kind in {"badcase", "specialty", "flaky", "stress"}:
            correctness_runs.append(
                _convert_badcase_or_specialty_record(raw, base_dir=base_dir)
            )

    return {
        "bench_runs": bench_runs,
        "correctness_runs": correctness_runs,
        "model": inferred_model,
        "revision": inferred_revision,
        "label": inferred_label,
        "server_info": server_info,
        "hardware_info": hardware_info,
    }


def build_ingest_payload_from_result_dir(
    result_path: str | Path,
    *,
    base_url: str | None = None,
    model: str | None = None,
    revision: str | None = None,
    session_name: str | None = None,
    session_id: str | None = None,
    force_new_session: bool = False,
    labels: Mapping[str, str] | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Read an offline result file or ``results/<label>/`` directory into a Studio suite ingest payload."""
    from ai_infra_bench.result import load_results

    target = Path(result_path).expanduser().resolve()
    records = load_results(target)
    base_dir = target if target.is_dir() else target.parent
    converted = convert_schema_v1_records_to_ingest_items(records, base_dir=base_dir)

    eff_model = model or converted["model"]
    eff_revision = revision or converted["revision"] or converted["label"]
    eff_label = converted["label"] or target.name
    eff_base_url = (
        sanitize_url(base_url)
        if base_url
        else f"offline://{eff_label}"
    )

    payload: dict[str, Any] = {
        "kind": "suite",
        "base_url": eff_base_url,
        "session_id": session_id,
        "session_name": session_name or eff_label,
        "job_name": f"CLI Import · {eff_label}",
        "model": eff_model,
        "revision": eff_revision,
        "force_new_session": bool(force_new_session),
        "labels": dict(labels or {}),
        "notes": notes or "",
        "bench_runs": converted["bench_runs"],
        "correctness_runs": converted["correctness_runs"],
        "t_end": time.time(),
    }
    if converted["server_info"]:
        payload["server_info"] = converted["server_info"]
    if converted["hardware_info"]:
        payload["hardware_info"] = converted["hardware_info"]
    return sanitize_json_value(redact_secrets(payload))


def upload_result_dir_to_studio(
    result_path: str | Path,
    studio_url: str,
    *,
    base_url: str | None = None,
    model: str | None = None,
    revision: str | None = None,
    session_name: str | None = None,
    session_id: str | None = None,
    force_new_session: bool = False,
    labels: Mapping[str, str] | None = None,
    notes: str | None = None,
    token: str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any] | None:
    """Build and upload an offline result file/directory to AIB Studio ``POST /api/ingest``."""
    payload = build_ingest_payload_from_result_dir(
        result_path,
        base_url=base_url,
        model=model,
        revision=revision,
        session_name=session_name,
        session_id=session_id,
        force_new_session=force_new_session,
        labels=labels,
        notes=notes,
    )
    return report_to_platform(studio_url, payload, timeout=timeout, token=token)
