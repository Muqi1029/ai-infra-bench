import html
import json
import math
import random
import re
import statistics
from argparse import SUPPRESS, ArgumentParser
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ai_infra_bench.utils._draw_template import REPORT_HTML_TEMPLATE
from ai_infra_bench.utils.table import (
    fmt,
    format_histogram_percentages,
    format_mean,
    format_percentile,
    print_table,
)

__all__ = [
    "fmt",
    "format_histogram_percentages",
    "format_mean",
    "format_percentile",
    "print_table",
    "render_metric_tables_html",
    "export_metric_tables_html",
    "plot_metric_tables",
    "export_metrics_html",
    "parse_plot_metrics_args",
    "main",
]

SUPPORTED_METRIC_SUFFIXES = {".yaml", ".yml", ".json", ".jsonl"}
_NUMBER_PATTERN = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
_LEGACY_LABEL_PATTERN = re.compile(
    r"^(?P<label>.*)\(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\)$"
)
_PAREN_PERCENT_PATTERN = re.compile(r"\(([-+]?\d+(?:\.\d+)?)%\)")

_YAML_SUMMARY_LABELS = {
    "duration_s": ("Duration", "s"),
    "request_throughput_rps": ("Request Throughput", "req/s"),
    "request_goodput_rps": ("Request goodput", "req/s"),
    "input_throughput_tps": ("Input throughput", "tokens/s"),
    "output_throughput_tps": ("Output throughput", "tokens/s"),
    "total_token_throughput_tps": ("Total token throughput", "tokens/s"),
    "total_prompt_tokens": ("Total prompt tokens", "tokens"),
    "total_completion_tokens": ("Total completion tokens", "tokens"),
    "total_reasoning_tokens": ("Total reasoning tokens", "tokens"),
    "total_cached_tokens": ("Total cached tokens", "tokens"),
    "cached_tokens_device": ("Total cached tokens device", "tokens"),
    "cached_tokens_host": ("Total cached tokens host", "tokens"),
    "cached_tokens_storage": ("Total cached tokens storage", "tokens"),
    "global_cache_ratio_pct": ("Global cache ratio", "%"),
}

_YAML_METRIC_LABELS = {
    "ttft_ms": ("TTFT", "ms"),
    "tpot_ms": ("TPOT(ecl the ttft)", "ms"),
    "itl_ms": ("ITL", "ms"),
    "latency_ms": ("Latency", "ms"),
    "prompt_tokens": ("Prompt tokens", "tokens"),
    "reasoning_tokens": ("Reasoning tokens", "tokens"),
    "cached_tokens": ("Cached tokens", "tokens"),
    "completion_tokens": ("Completion tokens", "tokens"),
    "cached_token_ratio_pct": ("Cached token ratio", "%"),
}


def _parse_plot_value(value: Any) -> float | List[float] | None:
    """Parse values emitted by ``handle_outputs`` into Plotly-friendly numbers."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    if isinstance(value, list):
        parsed = [_parse_plot_value(item) for item in value]
        if all(isinstance(item, (int, float)) for item in parsed):
            return [float(item) for item in parsed]
        return None
    if not isinstance(value, str):
        return None

    text = value.strip()
    if not text or text.upper() in {"N/A", "NA", "NONE", "UNLIMITED"}:
        return None
    if text.startswith("unlimited"):
        return None
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed_json = json.loads(text)
        except json.JSONDecodeError:
            parsed_json = [
                item.strip() for item in text[1:-1].split(",") if item.strip()
            ]
        return _parse_plot_value(parsed_json)

    match = _NUMBER_PATTERN.search(text)
    return float(match.group(0)) if match else None


def _extract_workload_group(record: Mapping[str, Any]) -> str:
    """Build a canonical workload identifier when metadata is available."""
    raw_wl = record.get("workload")
    wl_cfg = record.get("workload_config")
    wl: Mapping[str, Any] | None = (
        raw_wl
        if isinstance(raw_wl, Mapping)
        else (wl_cfg if isinstance(wl_cfg, Mapping) else None)
    )
    if wl is not None:
        name = wl.get("name") or wl.get("workload_name")
        ds = wl.get("dataset")
        in_len = wl.get("input_len")
        out_len = wl.get("output_len")
        cache_ratio = wl.get("cache_ratio")

        def _valid_meta(v: Any) -> bool:
            return v is not None and v != "unknown" and not isinstance(v, bool)

        len_part = (
            f"{int(in_len)}/{int(out_len)}"
            if _valid_meta(in_len)
            and _valid_meta(out_len)
            and isinstance(in_len, (int, float))
            and isinstance(out_len, (int, float))
            else ""
        )
        ds_part = str(ds) if _valid_meta(ds) and str(ds) else ""
        cache_part = (
            f"cache={float(cache_ratio):g}"
            if _valid_meta(cache_ratio)
            and isinstance(cache_ratio, (int, float))
            and float(cache_ratio) != 0.0
            else ""
        )
        core = " ".join(p for p in (ds_part, len_part, cache_part) if p).strip()
        if _valid_meta(name) and str(name).strip():
            name_str = str(name).strip()
            if core and len_part and len_part not in name_str:
                return f"{name_str} ({core})"
            return name_str
        return core
    if isinstance(raw_wl, str) and raw_wl.strip():
        return raw_wl.strip()
    return ""


def _convert_structured_yaml_record(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize a human-readable YAML or schema v1 JSONL record into canonical table rows."""
    kind = record.get("kind")
    if isinstance(kind, str) and kind not in {"", "performance"}:
        return {
            "_skip_plot": True,
            "kind": kind,
            "label": record.get("label", "default"),
        }

    summary = record.get("summary")
    if not isinstance(summary, Mapping):
        out = dict(record)
        wl_group = _extract_workload_group(record)
        if wl_group:
            out.setdefault("workload_group", wl_group)
        return out

    wl = record.get("workload") if isinstance(record.get("workload"), Mapping) else {}
    max_conc = (
        record.get("max_concurrency")
        if record.get("max_concurrency") is not None
        else wl.get("max_concurrency")
    )
    peak_conc = (
        record.get("peak_concurrency")
        if record.get("peak_concurrency") is not None
        else wl.get("peak_concurrency")
    )
    req_rate = (
        record.get("request_rate")
        if record.get("request_rate") is not None
        else wl.get("request_rate")
    )
    mode = record.get("mode") or wl.get("mode") or "concurrency"
    wl_group = _extract_workload_group(record)

    converted: Dict[str, Any] = {
        "label": record.get("label", "default"),
        "timestamp": record.get("timestamp", ""),
        "mode": mode,
        "max_concurrency": max_conc,
        "peak_concurrency": peak_conc,
        "request_rate": req_rate,
        "workload_group": wl_group,
    }
    if storage_backend := summary.get("cached_tokens_storage_backend"):
        converted["storage_backend"] = str(storage_backend)

    # Normalize schema v1 ratio fields (0..1) into percentage equivalents if pct absent
    norm_summary = dict(summary)
    if norm_summary.get("global_cache_ratio_pct") is None and isinstance(
        norm_summary.get("global_cache_ratio"), (int, float)
    ):
        norm_summary["global_cache_ratio_pct"] = round(
            float(norm_summary["global_cache_ratio"]) * 100.0, 4
        )
    if (
        norm_summary.get("request_goodput_pct") is None
        and norm_summary.get("request_goodput_rps") is not None
        and isinstance(norm_summary.get("request_goodput_rate"), (int, float))
    ):
        norm_summary["request_goodput_pct"] = round(
            float(norm_summary["request_goodput_rate"]) * 100.0, 4
        )

    summary_rows: List[Dict[str, Any]] = []
    for key, (display_name, unit) in _YAML_SUMMARY_LABELS.items():
        if key not in norm_summary or norm_summary[key] is None:
            continue
        val = norm_summary[key]
        if (
            key == "request_goodput_rps"
            and norm_summary.get("request_goodput_pct") is not None
        ):
            summary_rows.append(
                {
                    "Metric": display_name,
                    "Value": f"{val} req/s ({norm_summary['request_goodput_pct']}%)",
                }
            )
        else:
            suffix = (
                f" {unit}" if unit and unit != "%" else ("%" if unit == "%" else "")
            )
            summary_rows.append({"Metric": display_name, "Value": f"{val}{suffix}"})
    converted["Benchmark Summary"] = summary_rows

    metrics_map = record.get("metrics")
    if isinstance(metrics_map, Mapping):
        latency_rows: List[Dict[str, Any]] = []
        for key, stats in metrics_map.items():
            if not isinstance(stats, Mapping):
                continue
            display_name, unit = _YAML_METRIC_LABELS.get(key, (str(key), ""))
            row: Dict[str, Any] = {"Metric": display_name}
            for stat_key, col_name in (
                ("mean", "Mean"),
                ("p50", "P50"),
                ("p95", "P95"),
                ("p99", "P99"),
            ):
                if stats.get(stat_key) is not None:
                    row[col_name] = stats[stat_key]
            row["Unit"] = unit
            latency_rows.append(row)
        converted["Latency & Token Metrics"] = latency_rows

    spec_map = record.get("spec_tokens")
    if isinstance(spec_map, Mapping):
        spec_rows: List[Dict[str, Any]] = []
        spec_labels = {
            "total_proposed_drafts": "Total Proposed Drafts",
            "total_correct_drafts": "Total Correct Drafts",
            "total_verify_count": "Total Verify Count",
            "accept_rate_pct": "Avg Spec Accept Rate(All Verify)",
            "accept_length": "Avg Spec Accept Length(All Verify)",
            "correct_drafts_histogram": "Agg Spec Correct Drafts Histogram",
        }
        for key, value in spec_map.items():
            if value is None:
                continue
            label_text = spec_labels.get(key, str(key))
            formatted = f"{value}%" if key == "accept_rate_pct" else value
            spec_rows.append({"Metric": label_text, "Value": formatted})
        if spec_rows:
            converted["Spec Tokens Statistics"] = spec_rows

    finish_map = record.get("finish_reasons")
    if isinstance(finish_map, Mapping):
        finish_rows: List[Dict[str, Any]] = []
        for reason, details in finish_map.items():
            if isinstance(details, Mapping):
                finish_rows.append(
                    {
                        "Finish reason": str(reason),
                        "Requests": details.get("requests", 0),
                        "Percentage": f"{details.get('pct', 0)}%",
                    }
                )
        if finish_rows:
            converted["Finish Reason Statistics"] = finish_rows

    return converted


def _validate_metric_records(
    records: Any, source_name: str = "metrics source"
) -> List[Mapping[str, Any]]:
    if isinstance(records, Mapping):
        return [_convert_structured_yaml_record(records)]
    if isinstance(records, Sequence) and not isinstance(records, (str, bytes)):
        validated: List[Mapping[str, Any]] = []
        for index, record in enumerate(records, start=1):
            if not isinstance(record, Mapping):
                raise ValueError(
                    f"{source_name}: record {index} must be a JSON/YAML object"
                )
            validated.append(_convert_structured_yaml_record(record))
        return validated
    raise TypeError("metrics source must be a path, mapping, or sequence of mappings")


def _load_single_path(source_path: Path) -> List[Mapping[str, Any]]:
    suffix = source_path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        import yaml

        records: List[Mapping[str, Any]] = []
        with source_path.open("r", encoding="utf-8") as stream:
            try:
                documents = list(yaml.safe_load_all(stream))
            except yaml.YAMLError as error:
                raise ValueError(f"{source_path}: invalid YAML ({error})") from error
        for doc_index, doc in enumerate(documents, start=1):
            if doc is None:
                continue
            if isinstance(doc, list):
                records.extend(
                    _validate_metric_records(doc, f"{source_path}#{doc_index}")
                )
            elif isinstance(doc, Mapping):
                records.append(_convert_structured_yaml_record(doc))
            else:
                raise ValueError(
                    f"{source_path}: YAML document {doc_index} must be a mapping or list"
                )
        return records

    if suffix == ".jsonl":
        records = []
        with source_path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"{source_path}:{line_number}: invalid JSON ({error.msg})"
                    ) from error
                if not isinstance(record, Mapping):
                    raise ValueError(
                        f"{source_path}:{line_number}: record must be a JSON object"
                    )
                records.append(_convert_structured_yaml_record(record))
        return records

    with source_path.open("r", encoding="utf-8") as stream:
        try:
            loaded = json.load(stream)
        except json.JSONDecodeError as error:
            raise ValueError(f"{source_path}: invalid JSON ({error.msg})") from error
    return _validate_metric_records(loaded, str(source_path))


def _load_metric_records(source: Any) -> List[Mapping[str, Any]]:
    if isinstance(source, (str, Path)):
        return _load_single_path(Path(source))
    if (
        isinstance(source, Sequence)
        and not isinstance(source, (str, bytes))
        and source
        and all(isinstance(item, (str, Path)) for item in source)
    ):
        merged: List[Mapping[str, Any]] = []
        for item in source:
            merged.extend(_load_single_path(Path(item)))
        return merged
    return _validate_metric_records(source)


def _normalize_label(raw_label: Any, fallback_index: int) -> str:
    label = str(raw_label or f"run-{fallback_index}")
    if legacy_match := _LEGACY_LABEL_PATTERN.fullmatch(label):
        return legacy_match.group("label") or "benchmark"
    return label


def _metric_sections(table_title: str, metric_name: str) -> List[str]:
    table = table_title.lower()
    metric = metric_name.lower()
    if "storage backend" in metric:
        return []
    sections: List[str] = []
    is_summary = "benchmark summary" in table
    if is_summary and metric in {
        "duration",
        "output throughput",
        "input throughput",
        "total token throughput",
        "request throughput",
        "request goodput",
        "mean finished requests per second",
    }:
        sections.append("Overview")
    if "finish reason" in table:
        sections.append("Finish Reason")
    elif "spec" in table:
        sections.append("Spec")
    if "cache" in metric:
        sections.append("Cache")
    elif any(
        token in metric
        for token in ("prompt tokens", "completion tokens", "reasoning tokens")
    ):
        sections.append("Token Usage")
    elif any(token in metric for token in ("ttft", "tpot", "itl", "latency")):
        sections.append("Latency")
    if is_summary and not sections:
        return []
    return list(dict.fromkeys(sections or ["Other"]))


def _normalize_table_title(table_title: str) -> str:
    if table_title.startswith("Benchmark Summary ("):
        return "Benchmark Summary"
    return table_title


def _extract_load_axes(
    record: Mapping[str, Any], fallback_index: int
) -> tuple[float | None, float | None]:
    concurrency_val = _parse_plot_value(record.get("max_concurrency"))
    if not isinstance(concurrency_val, float):
        peak_val = _parse_plot_value(record.get("peak_concurrency"))
        concurrency_val = peak_val if isinstance(peak_val, float) else None

    qps_val = _parse_plot_value(record.get("request_rate"))
    if not isinstance(qps_val, float):
        qps_val = None

    summary_rows = next(
        (
            rows
            for title, rows in record.items()
            if _normalize_table_title(str(title)) == "Benchmark Summary"
            and isinstance(rows, list)
        ),
        [],
    )
    for row in summary_rows:
        if not isinstance(row, Mapping):
            continue
        key = str(row.get("Metric", "")).lower()
        if key == "max concurrency" and concurrency_val is None:
            parsed = _parse_plot_value(row.get("Value"))
            if isinstance(parsed, float):
                concurrency_val = parsed
        elif key == "request rate" and qps_val is None:
            parsed = _parse_plot_value(row.get("Value"))
            if isinstance(parsed, float):
                qps_val = parsed

    if concurrency_val is None and qps_val is None:
        concurrency_val = float(fallback_index)
    return concurrency_val, qps_val


def _resolve_axis_mode(
    record: Mapping[str, Any], conc_val: float | None, qps_val: float | None
) -> str:
    explicit_mc = _parse_plot_value(record.get("max_concurrency"))
    has_explicit_mc = isinstance(explicit_mc, float)
    if qps_val is not None and has_explicit_mc:
        return "qps+concurrency"
    if record.get("mode") == "qps" or (qps_val is not None and not has_explicit_mc):
        return "qps"
    return "concurrency"


def _aggregate_run_rows(run_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate repeated rounds in Python using order-independent median.

    Groups strictly by (label, workload_group, axis_mode, concurrency, qps, x) so
    different workloads and mixed concurrency/QPS runs never collide, and never
    substitutes Request Throughput for an unconfigured Request goodput.
    """
    buckets: Dict[tuple[Any, ...], Dict[str, Any]] = {}
    for row in run_rows:
        key = (
            row.get("label", ""),
            row.get("workload_group", ""),
            row.get("axis_mode", row.get("mode", "")),
            row.get("concurrency"),
            row.get("qps"),
            row.get("x"),
        )
        bucket = buckets.get(key)
        if bucket is None:
            match_key = (
                f"{row.get('workload_group', '')}::"
                f"{row.get('axis_mode', row.get('mode', ''))}::"
                f"{row.get('concurrency') if row.get('concurrency') is not None else ''}::"
                f"{row.get('qps') if row.get('qps') is not None else ''}"
            )
            bucket = {
                "label": row.get("label", ""),
                "base_label": row.get("base_label", row.get("label", "")),
                "workload_group": row.get("workload_group", ""),
                "axis_mode": row.get("axis_mode", row.get("mode", "")),
                "mode": row.get("mode", ""),
                "concurrency": row.get("concurrency"),
                "qps": row.get("qps"),
                "x": row.get("x"),
                "match_key": match_key,
                "storage_backend": row.get("storage_backend") or "",
                "rounds": 0,
                "values": {},
            }
            buckets[key] = bucket
        bucket["rounds"] += 1
        if not bucket["storage_backend"] and row.get("storage_backend"):
            bucket["storage_backend"] = str(row["storage_backend"])
        for k, v in row.items():
            if k in {
                "label",
                "base_label",
                "timestamp",
                "mode",
                "axis_mode",
                "workload_group",
                "concurrency",
                "qps",
                "x",
                "storage_backend",
            }:
                continue
            if (
                isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(float(v))
            ):
                bucket["values"].setdefault(k, []).append(float(v))

    aggregated: List[Dict[str, Any]] = []
    for bucket in buckets.values():
        item: Dict[str, Any] = {
            "label": bucket["label"],
            "base_label": bucket["base_label"],
            "workload_group": bucket["workload_group"],
            "axis_mode": bucket["axis_mode"],
            "mode": bucket["mode"],
            "concurrency": bucket["concurrency"],
            "qps": bucket["qps"],
            "x": bucket["x"],
            "match_key": bucket["match_key"],
            "rounds": bucket["rounds"],
        }
        if bucket["storage_backend"]:
            item["storage_backend"] = bucket["storage_backend"]
        for metric_key, vals in bucket["values"].items():
            item[metric_key] = float(statistics.median(vals))
        # Explicit Goodput configuration flag: NEVER substitute Request Throughput!
        item["goodput_configured"] = "Request goodput" in bucket["values"]
        if not item["goodput_configured"]:
            item["Request goodput"] = None
        aggregated.append(item)
    return aggregated


def _metric_specs(
    records: Sequence[Mapping[str, Any]],
) -> tuple[List[str], str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    plot_records = [r for r in records if not r.get("_skip_plot")]
    labels: List[str] = []
    categories: Dict[str, Dict[str, Any]] = {}
    run_rows: List[Dict[str, Any]] = []

    qps_modes = 0
    distinct_qps: set[float] = set()
    distinct_conc: set[float] = set()
    raw_axes: List[tuple[str, str, str, float | None, float | None]] = []
    label_wl_groups: Dict[str, set[str]] = {}
    label_axis_modes: Dict[str, set[str]] = {}

    for idx, record in enumerate(plot_records, start=1):
        base_label = _normalize_label(record.get("label") or record.get("Label"), idx)
        conc_val, qps_val = _extract_load_axes(record, idx)
        wl_group = str(
            record.get("workload_group") or _extract_workload_group(record) or ""
        )
        axis_mode = _resolve_axis_mode(record, conc_val, qps_val)
        if axis_mode == "qps" or record.get("mode") == "qps":
            qps_modes += 1
        if qps_val is not None:
            distinct_qps.add(qps_val)
        if conc_val is not None:
            distinct_conc.add(conc_val)
        label_wl_groups.setdefault(base_label, set()).add(wl_group)
        label_axis_modes.setdefault(base_label, set()).add(axis_mode)
        raw_axes.append((base_label, wl_group, axis_mode, conc_val, qps_val))

    resolved_axes: List[tuple[str, str, str, str, float | None, float | None]] = []
    for base_label, wl_group, axis_mode, conc_val, qps_val in raw_axes:
        # Disambiguate series labels ONLY when a label mixes multiple workloads or
        # concurrency/QPS modes, preventing silent mixing while preserving exact
        # label names for single-workload / legacy inputs.
        qualifiers: List[str] = []
        if len(label_wl_groups.get(base_label, set())) > 1:
            qualifiers.append(wl_group or "default")
        if len(label_axis_modes.get(base_label, set())) > 1:
            qualifiers.append(axis_mode)
        series_label = (
            f"{base_label} [{' · '.join(qualifiers)}]" if qualifiers else base_label
        )
        if series_label not in labels:
            labels.append(series_label)
        resolved_axes.append(
            (series_label, base_label, wl_group, axis_mode, conc_val, qps_val)
        )

    prefer_qps = qps_modes > 0 or (len(distinct_qps) > 1 and len(distinct_conc) <= 1)
    default_x_mode = "qps" if prefer_qps else "concurrency"

    def add_point(
        category: str,
        metric_name: str,
        unit: str,
        label: str,
        primary_x: float,
        conc_val: float | None,
        qps_val: float | None,
        value: float,
        sections: Sequence[str],
    ) -> None:
        category_entry = categories.setdefault(
            category, {"name": category, "metrics": {}}
        )
        metric_entry = category_entry["metrics"].setdefault(
            metric_name,
            {
                "name": metric_name,
                "unit": unit,
                "section": sections[0],
                "sections": list(sections),
                "samples": {},
            },
        )
        label_samples = metric_entry["samples"].setdefault(label, {})
        bucket = label_samples.setdefault(
            primary_x, {"ys": [], "conc": conc_val, "qps": qps_val}
        )
        bucket["ys"].append(value)

    for record_index, (
        record,
        (label, base_label, wl_group, axis_mode, conc_val, qps_val),
    ) in enumerate(zip(plot_records, resolved_axes), start=1):
        if axis_mode in {"qps", "qps+concurrency"} and qps_val is not None:
            primary_x = qps_val
        elif axis_mode == "concurrency" and conc_val is not None:
            primary_x = conc_val
        else:
            primary_x = (
                (qps_val if qps_val is not None else (conc_val or float(record_index)))
                if prefer_qps
                else (
                    conc_val
                    if conc_val is not None
                    else (qps_val or float(record_index))
                )
            )
        flat_summary: Dict[str, Any] = {
            "label": label,
            "base_label": base_label,
            "workload_group": wl_group,
            "axis_mode": axis_mode,
            "timestamp": str(record.get("timestamp") or ""),
            "mode": str(record.get("mode") or axis_mode),
            "concurrency": conc_val,
            "qps": qps_val,
            "x": primary_x,
        }
        if record.get("storage_backend"):
            flat_summary["storage_backend"] = str(record["storage_backend"])

        for table_title, rows in record.items():
            if not isinstance(rows, list):
                continue
            category = _normalize_table_title(str(table_title))
            for row in rows:
                if not isinstance(row, Mapping):
                    continue
                row_label_key = "Metric" if "Metric" in row else "Finish reason"
                row_label = row.get(row_label_key)
                if row_label is None:
                    continue
                if "storage backend" in str(row_label).lower():
                    raw_backend = row.get("Value")
                    if raw_backend:
                        flat_summary["storage_backend"] = str(raw_backend)
                    continue
                for column, raw_value in row.items():
                    if column in {row_label_key, "Unit"}:
                        continue
                    value = _parse_plot_value(raw_value)
                    if value is None:
                        continue
                    suffix = "" if str(column).lower() == "value" else f" / {column}"
                    metric_name = f"{row_label}{suffix}"
                    unit = _plot_unit(raw_value, str(row.get("Unit") or ""))
                    sections = _metric_sections(category, str(row_label))
                    if not sections:
                        continue
                    if isinstance(value, list):
                        for bin_index, bin_value in enumerate(value):
                            add_point(
                                category,
                                f"{metric_name} / bin {bin_index}",
                                unit,
                                label,
                                primary_x,
                                conc_val,
                                qps_val,
                                bin_value,
                                sections,
                            )
                    else:
                        flat_summary[metric_name] = value
                        add_point(
                            category,
                            metric_name,
                            unit,
                            label,
                            primary_x,
                            conc_val,
                            qps_val,
                            value,
                            sections,
                        )
                        if ratio_match := _PAREN_PERCENT_PATTERN.search(str(raw_value)):
                            ratio_val = float(ratio_match.group(1))
                            flat_summary[f"{metric_name} / Ratio"] = ratio_val
                            add_point(
                                category,
                                f"{metric_name} / Ratio",
                                "%",
                                label,
                                primary_x,
                                conc_val,
                                qps_val,
                                ratio_val,
                                sections,
                            )
        run_rows.append(flat_summary)

    category_order = [
        "Benchmark Summary",
        "Latency & Token Metrics",
        "Spec Tokens Statistics",
        "Finish Reason Statistics",
    ]
    category_order.extend(c for c in categories if c not in category_order)

    normalized_categories = []
    for category_name in category_order:
        category = categories.get(category_name)
        if category is None:
            continue
        metrics = []
        for metric in category["metrics"].values():
            series = {}
            for label, samples in metric.pop("samples").items():
                points = []
                for x_val, bucket in sorted(samples.items()):
                    point: Dict[str, Any] = {
                        "x": x_val,
                        "y": float(statistics.median(bucket["ys"])),
                    }
                    if bucket["conc"] is not None:
                        point["concurrency"] = bucket["conc"]
                    if bucket["qps"] is not None:
                        point["qps"] = bucket["qps"]
                    points.append(point)
                series[label] = points
            metrics.append({**metric, "series": series})
        normalized_categories.append({"name": category["name"], "metrics": metrics})

    return labels, default_x_mode, normalized_categories, run_rows


def _plot_unit(raw_value: Any, explicit_unit: str) -> str:
    text = str(raw_value).lower()
    if "%" in text and "tokens" not in text:
        return "%"
    for unit in ("tokens/s", "req/s", "ms", "tokens", "s"):
        if unit in text:
            return unit
    if "%" in text:
        return "%"
    return explicit_unit


def _json_for_script(value: Any) -> str:
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def render_metric_tables_html(
    metrics_source: Any,
    *,
    labels_filter: Sequence[str] | None = None,
    sample_size: int | None = None,
    seed: int | None = None,
    title: str = "AI Infra Bench Report",
    default_baseline: str | None = None,
    default_stat: str | None = None,
    embed: bool = False,
    frame_id: str | None = None,
    plotly_script_src: str | None = None,
    default_theme: str | None = None,
) -> str:
    """Render YAML/JSON/JSONL benchmark metrics into an interactive HTML dashboard string."""
    if sample_size is not None and sample_size < 1:
        raise ValueError("sample_size must be >= 1")
    records = _load_metric_records(metrics_source)

    if labels_filter:
        wanted = {item.strip() for item in labels_filter if item.strip()}
        available_all = list(
            dict.fromkeys(
                _normalize_label(r.get("label") or r.get("Label"), idx)
                for idx, r in enumerate(records, start=1)
            )
        )
        records = [
            r
            for idx, r in enumerate(records, start=1)
            if _normalize_label(r.get("label") or r.get("Label"), idx) in wanted
        ]
        if not records:
            raise ValueError(
                f"no records matched --labels {sorted(wanted)}; "
                f"available labels: {available_all}"
            )

    labels, default_x_mode, categories, run_rows = _metric_specs(records)
    aggregated_runs = _aggregate_run_rows(run_rows)
    if sample_size is None:
        initial_labels = labels[:8]
    else:
        initial_labels = random.Random(seed).sample(
            labels, min(sample_size, len(labels))
        )

    page_data: Dict[str, Any] = {
        "title": title,
        "default_x_mode": default_x_mode,
        "aggregation_method": "median",
        "labels": labels,
        "selected_labels": initial_labels,
        "categories": categories,
        "runs": run_rows,
        "aggregated_runs": aggregated_runs,
    }
    if default_baseline and default_baseline in labels:
        page_data["default_baseline"] = default_baseline
    if default_stat:
        page_data["default_stat"] = default_stat
    if embed:
        page_data["embed"] = True
    if frame_id:
        page_data["frame_id"] = frame_id

    data_json = _json_for_script(page_data)
    safe_title = html.escape(title, quote=True)
    html_document = REPORT_HTML_TEMPLATE.replace("__AIB_TITLE__", safe_title).replace(
        "__AIB_DATA_JSON__", data_json
    )
    if embed:
        html_document = html_document.replace(
            '<html lang="en">', '<html lang="en" class="aib-embed">', 1
        )
    if default_theme in {"light", "dark"}:
        html_document = html_document.replace(
            '<meta name="color-scheme" content="light dark">',
            f'<meta name="color-scheme" content="{default_theme}">',
            1,
        )
    if plotly_script_src:
        html_document = html_document.replace(
            "https://cdn.plot.ly/plotly-2.35.2.min.js",
            html.escape(plotly_script_src, quote=True),
            1,
        )
    return html_document


def export_metric_tables_html(
    metrics_source: Any,
    output_path: str | Path,
    *,
    labels_filter: Sequence[str] | None = None,
    sample_size: int | None = None,
    seed: int | None = None,
    title: str = "AI Infra Bench Report",
) -> Path:
    """Export YAML/JSON/JSONL benchmark metrics as an interactive HTML dashboard."""
    html_document = render_metric_tables_html(
        metrics_source,
        labels_filter=labels_filter,
        sample_size=sample_size,
        seed=seed,
        title=title,
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html_document, encoding="utf-8")
    return output


plot_metric_tables = export_metric_tables_html
export_metrics_html = export_metric_tables_html


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise ValueError("must be >= 1")
    return parsed


def parse_plot_metrics_args(argv: Optional[Sequence[str]] = None):
    parser = ArgumentParser(
        prog="aib plot-metrics",
        description="Render YAML/JSON/JSONL benchmark metrics into an interactive HTML dashboard",
    )
    parser.add_argument(
        "metrics_paths",
        nargs="+",
        type=Path,
        metavar="METRICS_PATH",
        help="One or more .yaml/.yml/.json/.jsonl metric files produced by aib bench",
    )
    parser.add_argument(
        "-l",
        "--labels",
        nargs="+",
        metavar="LABEL",
        help="Only include specific benchmark labels from the input YAML/JSON files",
    )
    parser.add_argument(
        "-o",
        "--output-path",
        type=Path,
        help="Output HTML path (defaults to <first-input>.html or metrics-comparison.html)",
    )
    parser.add_argument(
        "--sample-size",
        type=_positive_int,
        default=None,
        help=SUPPRESS,
    )
    parser.add_argument("--seed", type=int, help=SUPPRESS)
    parser.add_argument(
        "--title",
        default="AI Infra Bench Report",
        help="HTML page and dashboard title",
    )
    args = parser.parse_args(argv)

    for path in args.metrics_paths:
        if path.suffix.lower() not in SUPPORTED_METRIC_SUFFIXES:
            parser.error(
                f"{path}: METRICS_PATH must end with .yaml, .yml, .json, or .jsonl"
            )
    if args.output_path is None:
        args.output_path = (
            args.metrics_paths[0].with_suffix(".html")
            if len(args.metrics_paths) == 1
            else Path("metrics-comparison.html")
        )
    elif args.output_path.suffix.lower() != ".html":
        parser.error("--output-path must end with .html")
    args.metrics_path = args.metrics_paths[0]
    return parser, args


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser, args = parse_plot_metrics_args(argv)
    source: Any = (
        args.metrics_paths[0] if len(args.metrics_paths) == 1 else args.metrics_paths
    )
    try:
        output_path = export_metric_tables_html(
            source,
            args.output_path,
            labels_filter=args.labels,
            sample_size=args.sample_size,
            seed=args.seed,
            title=args.title,
        )
    except (json.JSONDecodeError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(f"Exported metrics HTML to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
