#!/usr/bin/env python3
"""Authorized Agent example: discover capabilities, pre-validate a job, submit
with Idempotency-Key, poll to terminal state, fetch produced run/eval summaries,
and optionally demonstrate cancellation and terminal-state safety.

Uses only the Python standard library (zero third-party dependencies).
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import pathlib
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any

TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled"})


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


class StudioAPIError(RuntimeError):
    def __init__(self, status: int, payload: dict[str, Any]) -> None:
        self.status = status
        self.payload = payload
        super().__init__(
            f"HTTP {status} (code={payload.get('code')}, field={payload.get('field')}): "
            f"{payload.get('error')}"
        )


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

    def request_json(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        if params:
            filtered = {k: v for k, v in params.items() if v is not None and v != ""}
            if filtered:
                url = f"{url}?{urllib.parse.urlencode(filtered)}"
        req_headers = {"Accept": "application/json"}
        if self.token:
            req_headers["Authorization"] = f"Bearer {self.token}"
        if headers:
            req_headers.update(headers)
        data: bytes | None = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            req_headers["Content-Type"] = "application/json"
            req_headers["Content-Length"] = str(len(data))
        elif method == "POST":
            data = b""
            req_headers["Content-Length"] = "0"

        req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                err_doc = json.loads(raw)
            except ValueError:
                err_doc = {"error": raw or str(exc), "code": f"http_{exc.code}"}
            raise StudioAPIError(exc.code, err_doc) from exc


def _poll_job(
    client: StudioClient,
    job_id: str,
    *,
    poll_interval: float,
    timeout_s: float,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_job: dict[str, Any] | None = None
    consecutive_errors = 0
    while time.monotonic() < deadline:
        try:
            job = client.request_json(
                "GET",
                f"/api/jobs/{urllib.parse.quote(job_id, safe='')}",
                params={"include_logs": "false"},
            )
            consecutive_errors = 0
            last_job = job
            if job.get("status") in TERMINAL_STATUSES:
                return job
        except StudioAPIError as exc:
            if exc.status in (400, 401, 404):
                raise
            consecutive_errors += 1
            if consecutive_errors >= 5:
                raise
        except OSError:
            consecutive_errors += 1
            if consecutive_errors >= 5:
                raise
        time.sleep(poll_interval)
    raise TimeoutError(
        f"Job {job_id} did not reach terminal state within {timeout_s}s "
        f"(last status: {(last_job or {}).get('status')})"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Submit an authorized AIB Studio job with validation, idempotency, polling, and optional cancel demo."
    )
    parser.add_argument(
        "--studio", default="http://127.0.0.1:9091", help="Studio base URL"
    )
    parser.add_argument("--session-id", help="Target existing session_id")
    parser.add_argument("--target", help="Registered target label")
    parser.add_argument("--base-url", help="Inference service HTTP base URL")
    parser.add_argument("--model", default="demo-model")
    parser.add_argument("--revision", help="Version / revision tag for the session")
    parser.add_argument(
        "--job-type",
        default="bench",
        choices=["bench", "eval_dataset", "eval_logits", "eval_hidden_states", "suite"],
    )
    parser.add_argument(
        "--yaml",
        dest="yaml_path",
        help="Path to YAML suite file (implies --job-type suite)",
    )
    parser.add_argument(
        "--concurrency",
        default="1,2",
        help="Comma-separated concurrency levels for bench",
    )
    parser.add_argument("--num-requests", type=int, default=4)
    parser.add_argument("--input-len", type=int, default=32)
    parser.add_argument("--output-len", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--idempotency-key",
        help="Optional explicit Idempotency-Key (auto-generated if omitted)",
    )
    parser.add_argument("--poll-interval", type=float, default=0.3)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument(
        "--demo-cancel",
        action="store_true",
        help="Demonstrate cancelling a queued/running job",
    )
    parser.add_argument("--token", help="Optional Studio bearer token")
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print structured JSON output",
    )
    args = parser.parse_args(argv)

    if not any([args.session_id, args.target, args.base_url]):
        parser.error("Provide at least one of --session-id, --target, or --base-url")

    client = StudioClient(args.studio, token=args.token)

    try:
        # 1. Capability discovery before submission
        info = client.request_json("GET", "/api/platform/info")
        caps = info.get("capabilities") or {}
        job_type = "suite" if args.yaml_path else args.job_type
        if job_type not in (info.get("supported_job_types") or []):
            raise RuntimeError(
                f"Unsupported job_type {job_type!r} on Studio {info.get('api_version')}"
            )
        if job_type == "eval_hidden_states" and not caps.get("eval_hidden_states"):
            raise RuntimeError(
                "Studio capability 'eval_hidden_states' is unavailable (optional dependency numpy is missing); "
                "other job types (bench, eval_dataset, eval_logits, suite) remain available."
            )

        # 2. Build job params
        if args.yaml_path:
            yaml_text = pathlib.Path(args.yaml_path).read_text(encoding="utf-8")
            params: dict[str, Any] = {"yaml_config": yaml_text}
        elif job_type == "bench":
            conc_list = [
                int(x.strip()) for x in args.concurrency.split(",") if x.strip()
            ]
            params = {
                "model": args.model,
                "dataset": "random",
                "input_len": args.input_len,
                "output_len": args.output_len,
                "num_requests": args.num_requests,
                "num_warmup_requests": 0,
                "disable_flush_cache": True,
                "max_concurrency": conc_list,
                "repeat": args.repeat,
                "seed": args.seed,
            }
        elif job_type == "eval_dataset":
            params = {
                "model": args.model,
                "evals": ["gsm8k"],
                "num_shots": 0,
                "num_questions": 2,
                "max_concurrency": 2,
                "repeat": args.repeat,
            }
        elif job_type == "eval_logits":
            params = {
                "model": args.model,
                "ref_base_url": args.base_url,
                "max_tokens": 4,
                "top_logprobs": 3,
                "atol": 0.01,
                "rtol": 0.0,
            }
        else:
            params = {
                "model": args.model,
                "ref_base_url": args.base_url,
                "max_tokens": 1,
                "atol": 0.01,
                "rtol": 0.01,
            }

        # 3. Pre-submit validation (never enqueues)
        validation = client.request_json(
            "POST",
            "/api/jobs/validate",
            body={"job_type": job_type, "params": params},
        )

        # 4. Idempotent submit
        idem_key = args.idempotency_key or f"agent-{uuid.uuid4().hex[:12]}"
        submit_body: dict[str, Any] = {
            "job_type": job_type,
            "params": params,
            "model": args.model,
        }
        if args.session_id:
            submit_body["session_id"] = args.session_id
        if args.target:
            submit_body["target"] = args.target
        if args.base_url:
            submit_body["base_url"] = args.base_url
        if args.revision:
            submit_body["revision"] = args.revision

        submitted = client.request_json(
            "POST",
            "/api/jobs",
            body=submit_body,
            headers={"Idempotency-Key": idem_key},
        )
        # Verify safe retry with the same Idempotency-Key returns the same job_id
        replayed = client.request_json(
            "POST",
            "/api/jobs",
            body=submit_body,
            headers={"Idempotency-Key": idem_key},
        )

        # 5. Poll until terminal state
        final_job = _poll_job(
            client,
            str(submitted["job_id"]),
            poll_interval=args.poll_interval,
            timeout_s=args.timeout,
        )

        # 6. Fetch produced run / eval summaries using shared IDs
        runs = [
            client.request_json(
                "GET", f"/api/runs/{urllib.parse.quote(str(rid), safe='')}"
            )
            for rid in (final_job.get("run_ids") or [])
        ]
        evals = [
            client.request_json(
                "GET", f"/api/evals/{urllib.parse.quote(str(eid), safe='')}"
            )
            for eid in (final_job.get("eval_ids") or [])
        ]

        # 7. Optional cancel demonstration
        cancel_demo: dict[str, Any] | None = None
        if args.demo_cancel:
            # First verify terminal-state cancel protection (409) on the finished job
            terminal_cancel_status: int | None = None
            terminal_cancel_code: str | None = None
            try:
                client.request_json(
                    "POST",
                    f"/api/jobs/{urllib.parse.quote(str(final_job['job_id']), safe='')}/cancel",
                )
            except StudioAPIError as exc:
                terminal_cancel_status = exc.status
                terminal_cancel_code = exc.payload.get("code")

            # Submit a larger job on the same session and immediately cancel it
            cancel_submit = client.request_json(
                "POST",
                "/api/jobs",
                body={
                    "session_id": final_job["session_id"],
                    "job_type": "bench",
                    "params": {
                        "model": args.model,
                        "dataset": "random",
                        "input_len": max(32, args.input_len),
                        "output_len": max(8, args.output_len),
                        "num_requests": 200,
                        "num_warmup_requests": 0,
                        "disable_flush_cache": True,
                        "max_concurrency": [1, 2, 4, 8],
                        "repeat": 3,
                        "seed": args.seed,
                    },
                },
            )
            cancel_job_id = str(cancel_submit["job_id"])
            try:
                cancelled_resp = client.request_json(
                    "POST",
                    f"/api/jobs/{urllib.parse.quote(cancel_job_id, safe='')}/cancel",
                )
                cancelled_final = _poll_job(
                    client,
                    cancel_job_id,
                    poll_interval=args.poll_interval,
                    timeout_s=args.timeout,
                )
                cancel_demo = {
                    "terminal_cancel_http_status": terminal_cancel_status,
                    "terminal_cancel_code": terminal_cancel_code,
                    "cancelled_job_id": cancel_job_id,
                    "cancel_response_status": cancelled_resp.get("status"),
                    "final_status": cancelled_final.get("status"),
                }
            except StudioAPIError as exc:
                # If the mock backend was extremely fast and finished before cancel arrived
                cancel_demo = {
                    "terminal_cancel_http_status": terminal_cancel_status,
                    "terminal_cancel_code": terminal_cancel_code,
                    "cancelled_job_id": cancel_job_id,
                    "cancel_http_status": exc.status,
                    "cancel_code": exc.payload.get("code"),
                }

        output = {
            "ok": True,
            "platform": {
                "version": info.get("version"),
                "api_version": info.get("api_version"),
                "capabilities": caps,
            },
            "validation_preview": validation.get("preview"),
            "idempotency_key": idem_key,
            "idempotent_replay_verified": (
                replayed.get("job_id") == submitted.get("job_id")
                and bool(replayed.get("idempotent_replay"))
            ),
            "job": {
                "job_id": final_job.get("job_id"),
                "session_id": final_job.get("session_id"),
                "status": final_job.get("status"),
                "result_status": final_job.get("result_status"),
                "result_passed": final_job.get("result_passed"),
                "run_ids": final_job.get("run_ids"),
                "eval_ids": final_job.get("eval_ids"),
            },
            "runs": runs,
            "evals": evals,
            "cancel_demo": cancel_demo,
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
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0

    print(
        f"Validated & submitted job {final_job['job_id']} (session={final_job['session_id']}, "
        f"idempotency_key={idem_key}, replay_ok={output['idempotent_replay_verified']})"
    )
    print(
        f"Final status: {final_job['status']} | result_status={final_job.get('result_status')} | "
        f"result_passed={final_job.get('result_passed')}"
    )
    print(f"Produced {len(runs)} performance run(s), {len(evals)} correctness eval(s).")
    if cancel_demo:
        print(f"Cancel demo: {json.dumps(cancel_demo, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
