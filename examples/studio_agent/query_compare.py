#!/usr/bin/env python3
"""Read-only Agent example: discover Studio capabilities, locate A/B sessions by
model + revision, fetch same-workload comparison summary, and drill down into
regressed correctness cases.

Uses only the Python standard library (zero third-party dependencies).
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


def _is_loopback(url: str) -> bool:
    host = urllib.parse.urlsplit(url).hostname
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


class StudioClient:
    def __init__(
        self, base_url: str, *, token: str | None = None, timeout: float = 15.0
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self._opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if _is_loopback(self.base_url)
            else urllib.request.build_opener()
        )

    def get_json(
        self, path: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        if params:
            filtered = {k: v for k, v in params.items() if v is not None and v != ""}
            if filtered:
                url = f"{url}?{urllib.parse.urlencode(filtered)}"
        headers = {"Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            try:
                err_doc = json.loads(body)
            except ValueError:
                err_doc = {"error": body or str(exc), "code": f"http_{exc.code}"}
            raise RuntimeError(
                f"GET {path} failed (HTTP {exc.code}, code={err_doc.get('code')}, "
                f"field={err_doc.get('field')}): {err_doc.get('error')}"
            ) from exc


def _resolve_session(
    client: StudioClient,
    *,
    role: str,
    session_id: str | None,
    model: str | None,
    revision: str | None,
) -> tuple[dict[str, Any], int]:
    if session_id:
        detail = client.get_json(
            f"/api/sessions/{urllib.parse.quote(session_id, safe='')}",
            {"view": "summary"},
        )
        return detail, 1

    page = client.get_json(
        "/api/sessions",
        {"model": model, "revision": revision, "limit": 20, "view": "summary"},
    )
    sessions = page.get("sessions") or []
    if not sessions:
        raise RuntimeError(
            f"No {role} session found for model={model!r}, revision={revision!r}"
        )
    # Deterministic selection: sessions are returned newest-first by updated_at/created_at.
    chosen = sessions[0]
    return chosen, int(page.get("total") or len(sessions))


def _fetch_regressed_cases(
    client: StudioClient,
    *,
    candidate_eval_id: str,
    baseline_eval_id: str,
    candidate_eval_ids: list[str] | None = None,
    baseline_eval_ids: list[str] | None = None,
    max_cases: int = 50,
) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    cursor: str | None = None
    total = 0
    while len(cases) < max_cases:
        page_limit = min(50, max_cases - len(cases))
        params: dict[str, Any] = {
            "baseline_eval_id": baseline_eval_id,
            "change": "regressed",
            "limit": page_limit,
            "cursor": cursor,
        }
        if candidate_eval_ids and len(candidate_eval_ids) > 1:
            params["eval_ids"] = ",".join(candidate_eval_ids)
        if baseline_eval_ids and len(baseline_eval_ids) > 1:
            params["baseline_eval_ids"] = ",".join(baseline_eval_ids)
        page = client.get_json(
            f"/api/evals/{urllib.parse.quote(candidate_eval_id, safe='')}/cases",
            params,
        )
        total = int(page.get("total") or 0)
        batch = page.get("cases") or []
        cases.extend(batch)
        if not page.get("has_more") or not page.get("next_cursor"):
            break
        cursor = str(page["next_cursor"])
    return {
        "baseline_eval_id": baseline_eval_id,
        "candidate_eval_id": candidate_eval_id,
        "baseline_eval_ids": list(baseline_eval_ids or [baseline_eval_id]),
        "candidate_eval_ids": list(candidate_eval_ids or [candidate_eval_id]),
        "total_regressed": total,
        "cases": cases,
    }


def _extract_stat_delta(
    row: dict[str, Any], metric_key: str, stat: str
) -> dict[str, Any]:
    nested = row.get(metric_key)
    if isinstance(nested, dict):
        entry = nested.get(stat)
        if isinstance(entry, dict):
            return entry
    legacy_prefix = metric_key[:-3] if metric_key.endswith("_ms") else metric_key
    legacy = row.get(f"{legacy_prefix}_{stat}_ms")
    return legacy if isinstance(legacy, dict) else {}


def _fmt_val(val: Any) -> str:
    if val is None:
        return "N/A"
    return str(val)


def _fmt_pct(val: Any) -> str:
    if val is None:
        return "N/A"
    return f"{val}%"


def _fmt_load_desc(row: dict[str, Any]) -> str:
    conc = row.get("max_concurrency")
    rate = row.get("request_rate")
    if rate is None:
        rate = row.get("qps")
    parts: list[str] = []
    if conc is not None:
        parts.append(f"conc={conc}")
    if rate is not None:
        parts.append(f"qps={rate}")
    if not parts:
        parts.append(f"mode={row.get('mode') or 'unknown'}")
    return " ".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only AIB Studio Agent query: locate A/B sessions, summarize diff, fetch regressed cases."
    )
    parser.add_argument(
        "--studio", default="http://127.0.0.1:9091", help="Studio base URL"
    )
    parser.add_argument("--model", help="Model filter for session lookup")
    parser.add_argument("--baseline-rev", help="Baseline revision tag")
    parser.add_argument("--candidate-rev", help="Candidate revision tag")
    parser.add_argument(
        "--baseline-session", help="Explicit baseline session_id override"
    )
    parser.add_argument(
        "--candidate-session", help="Explicit candidate session_id override"
    )
    parser.add_argument("--baseline-job", help="Optional baseline job_id filter")
    parser.add_argument("--candidate-job", help="Optional candidate job_id filter")
    parser.add_argument("--stat", default="p95", choices=["p95", "p50", "p99", "mean"])
    parser.add_argument("--workload", help="Optional workload scope filter")
    parser.add_argument("--max-throughput-drop-pct", type=float)
    parser.add_argument("--max-goodput-drop-pct", type=float)
    parser.add_argument("--max-ttft-increase-pct", type=float)
    parser.add_argument("--max-tpot-increase-pct", type=float)
    parser.add_argument("--max-e2e-increase-pct", type=float)
    parser.add_argument("--max-latency-increase-pct", type=float)
    parser.add_argument("--max-failure-rate-increase-pp", type=float)
    parser.add_argument("--max-accuracy-drop-pp", type=float)
    parser.add_argument(
        "--max-cases",
        type=int,
        default=20,
        help="Max regressed cases to fetch per eval pair",
    )
    parser.add_argument("--token", help="Optional Studio bearer token")
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print structured JSON output",
    )
    args = parser.parse_args(argv)

    if not args.baseline_session and not args.baseline_rev:
        parser.error("Provide --baseline-rev or --baseline-session")
    if not args.candidate_session and not args.candidate_rev:
        parser.error("Provide --candidate-rev or --candidate-session")

    client = StudioClient(args.studio, token=args.token)

    try:
        info = client.get_json("/api/platform/info")
        base_sess, base_matches = _resolve_session(
            client,
            role="baseline",
            session_id=args.baseline_session,
            model=args.model,
            revision=args.baseline_rev,
        )
        cand_sess, cand_matches = _resolve_session(
            client,
            role="candidate",
            session_id=args.candidate_session,
            model=args.model,
            revision=args.candidate_rev,
        )

        compare_params: dict[str, Any] = {
            "sessions": f"{base_sess['session_id']},{cand_sess['session_id']}",
            "view": "summary",
            "stat": args.stat,
            "baseline_job_id": args.baseline_job,
            "candidate_job_id": args.candidate_job,
            "workload": args.workload,
            "max_throughput_drop_pct": args.max_throughput_drop_pct,
            "max_goodput_drop_pct": args.max_goodput_drop_pct,
            "max_ttft_increase_pct": args.max_ttft_increase_pct,
            "max_tpot_increase_pct": args.max_tpot_increase_pct,
            "max_e2e_increase_pct": args.max_e2e_increase_pct,
            "max_latency_increase_pct": args.max_latency_increase_pct,
            "max_failure_rate_increase_pp": args.max_failure_rate_increase_pp,
            "max_accuracy_drop_pp": args.max_accuracy_drop_pp,
        }
        summary = client.get_json("/api/compare", compare_params)

        regressed_details: list[dict[str, Any]] = []
        for corr in summary.get("correctness") or []:
            if (
                corr.get("eval_type") == "dataset"
                and (corr.get("regressed") or 0) > 0
                and corr.get("baseline_eval_id")
                and corr.get("candidate_eval_id")
            ):
                regressed_details.append(
                    _fetch_regressed_cases(
                        client,
                        candidate_eval_id=str(corr["candidate_eval_id"]),
                        baseline_eval_id=str(corr["baseline_eval_id"]),
                        candidate_eval_ids=list(corr.get("candidate_eval_ids") or []),
                        baseline_eval_ids=list(corr.get("baseline_eval_ids") or []),
                        max_cases=args.max_cases,
                    )
                )

        ui_path = summary.get("ui_path") or ""
        report = {
            "platform": {
                "version": info.get("version"),
                "api_version": info.get("api_version"),
                "capabilities": info.get("capabilities"),
            },
            "selection": {
                "baseline_session_id": base_sess["session_id"],
                "baseline_matches": base_matches,
                "candidate_session_id": cand_sess["session_id"],
                "candidate_matches": cand_matches,
            },
            "comparison": summary,
            "regressed_cases": regressed_details,
            "studio_url": f"{args.studio.rstrip('/')}{ui_path}" if ui_path else None,
        }
    except Exception as exc:
        if args.as_json:
            print(
                json.dumps(
                    {"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2
                )
            )
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps({"ok": True, **report}, ensure_ascii=False, indent=2))
        return 0

    print(
        f"AIB Studio v{info.get('version')} (api={info.get('api_version')}) | "
        f"Baseline={base_sess['session_id']} ({base_sess.get('revision') or '-'}) vs "
        f"Candidate={cand_sess['session_id']} ({cand_sess.get('revision') or '-'})"
    )
    if base_matches > 1 or cand_matches > 1:
        print(
            f"Note: matched {base_matches} baseline / {cand_matches} candidate sessions; "
            "selected most recent for each."
        )
    server_verdict = summary.get("verdict")
    if not server_verdict:
        passed_val = summary.get("passed")
        server_verdict = (
            "pass"
            if passed_val is True
            else ("fail" if passed_val is False else "observed")
        )
    server_exit_code = summary.get("exit_code")
    match_mode = summary.get("workload_match_mode")
    scope_desc = (
        f" | Scope: workload={summary.get('workload')}"
        + (" (fuzzy_fallback)" if match_mode == "fuzzy_fallback" else "")
        if summary.get("workload")
        else ""
    )
    print(
        f"Comparison status: {summary.get('status')} | Stat: {summary.get('stat') or args.stat}{scope_desc} | "
        f"Verdict: {server_verdict} (exit_code={server_exit_code})"
    )
    if summary.get("workload_match_note"):
        print(f"Workload match note: {summary['workload_match_note']}")
    if summary.get("incomparable_reason"):
        print(f"Incomplete reason: {summary['incomparable_reason']}")
    triggered_rules = summary.get("triggered_rules") or []
    if triggered_rules:
        print(f"Triggered rules ({len(triggered_rules)}):")
        for tr in triggered_rules:
            print(f"  - {tr.get('message') or tr.get('rule')}")

    matched = summary.get("matched") or []
    print(f"\nMatched performance load points ({len(matched)}):")
    for row in matched:
        tp = row.get("output_throughput_tps") or {}
        ttft = _extract_stat_delta(row, "ttft_ms", args.stat)
        tpot = _extract_stat_delta(row, "tpot_ms", args.stat)
        e2e = _extract_stat_delta(row, "latency_ms", args.stat)
        print(
            f"  - {row.get('workload')} | {_fmt_load_desc(row)} | "
            f"out_tps: {_fmt_val(tp.get('baseline'))} -> {_fmt_val(tp.get('candidate'))} tok/s ({_fmt_pct(tp.get('delta_pct'))}) | "
            f"ttft_{args.stat}: {_fmt_val(ttft.get('baseline'))} -> {_fmt_val(ttft.get('candidate'))} ms ({_fmt_pct(ttft.get('delta_pct'))}) | "
            f"tpot_{args.stat}: {_fmt_val(tpot.get('baseline'))} -> {_fmt_val(tpot.get('candidate'))} ms ({_fmt_pct(tpot.get('delta_pct'))}) | "
            f"e2e_{args.stat}: {_fmt_val(e2e.get('baseline'))} -> {_fmt_val(e2e.get('candidate'))} ms ({_fmt_pct(e2e.get('delta_pct'))})"
        )

    if regressed_details:
        print("\nRegressed correctness samples:")
        for item in regressed_details:
            print(
                f"  - eval {item['baseline_eval_id']} -> {item['candidate_eval_id']}: "
                f"{item['total_regressed']} regressed (showing {len(item['cases'])})"
            )
            for case in item["cases"][:5]:
                b_ok = (
                    case["baseline_is_right"]
                    if "baseline_is_right" in case
                    else case.get("baseline_correct")
                )
                c_ok = (
                    case["is_right"]
                    if "is_right" in case
                    else case.get("candidate_correct")
                )
                print(
                    f"      sample_id={case.get('sample_id')} round={case.get('round')} "
                    f"baseline={_fmt_val(b_ok)} -> candidate={_fmt_val(c_ok)}"
                )

    if report["studio_url"]:
        print(f"\nOpen in Studio UI: {report['studio_url']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
