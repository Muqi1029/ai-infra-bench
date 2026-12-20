"""SQLite (WAL) persistence, migrations, pagination, and comparison store for AIB Studio."""

from __future__ import annotations

import collections
import json
import math
import shutil
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Deque, Iterable, Mapping, Sequence

from ai_infra_bench.monitor.case_pairing import (
    FLAG_FAILED,
    FLAG_RIGHT,
    FLAG_TRUNCATED,
    CaseStub,
    PairedStubRef,
    case_stub_from_dict,
    decode_cursor,
    deduplicate_eval_cases,
    encode_cursor,
    filter_and_paginate_cases,
    pair_dataset_cases,
    pair_dataset_stubs_streaming,
)
from ai_infra_bench.monitor.compare_engine import compare_sessions_summary
from ai_infra_bench.monitor.sanitize import (
    redact_log_text,
    redact_secrets,
    sanitize_json_value,
)
from ai_infra_bench.utils.req import sanitize_url

_UNSET = object()

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS service_sessions (
    session_id TEXT PRIMARY KEY,
    target_label TEXT,
    name TEXT NOT NULL,
    base_url TEXT NOT NULL,
    metrics_url TEXT,
    mode TEXT NOT NULL DEFAULT 'pull',
    status TEXT NOT NULL DEFAULT 'online',
    is_baseline INTEGER NOT NULL DEFAULT 0,
    archived INTEGER NOT NULL DEFAULT 0,
    model TEXT,
    revision TEXT,
    labels_json TEXT NOT NULL DEFAULT '{}',
    server_info_json TEXT NOT NULL DEFAULT '{}',
    hardware_info_json TEXT NOT NULL DEFAULT '{}',
    notes TEXT NOT NULL DEFAULT '',
    started_at REAL NOT NULL,
    last_seen_at REAL NOT NULL,
    stopped_at REAL
);

CREATE INDEX IF NOT EXISTS idx_sessions_status ON service_sessions(status, started_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_target ON service_sessions(target_label, status);
CREATE INDEX IF NOT EXISTS idx_sessions_started_id ON service_sessions(started_at DESC, session_id DESC);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    job_type TEXT NOT NULL,
    name TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'queued',
    result_status TEXT,
    result_passed INTEGER,
    archived INTEGER NOT NULL DEFAULT 0,
    idempotency_key TEXT,
    params_json TEXT NOT NULL DEFAULT '{}',
    progress_json TEXT NOT NULL DEFAULT '{}',
    logs_text TEXT NOT NULL DEFAULT '',
    error_message TEXT,
    created_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL,
    FOREIGN KEY(session_id) REFERENCES service_sessions(session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_jobs_created_id ON jobs(created_at DESC, job_id DESC);
CREATE INDEX IF NOT EXISTS idx_jobs_session_created ON jobs(session_id, created_at DESC, job_id DESC);

CREATE TABLE IF NOT EXISTS job_idempotency (
    idempotency_key TEXT PRIMARY KEY,
    request_fingerprint TEXT NOT NULL,
    job_id TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS bench_runs (
    run_id TEXT PRIMARY KEY,
    job_id TEXT,
    session_id TEXT NOT NULL,
    subcommand TEXT NOT NULL DEFAULT 'bench',
    label TEXT NOT NULL DEFAULT '',
    workload TEXT NOT NULL DEFAULT '',
    mode TEXT NOT NULL DEFAULT 'concurrency',
    max_concurrency INTEGER,
    peak_concurrency INTEGER,
    request_rate REAL,
    status TEXT NOT NULL DEFAULT 'ok',
    incomplete_reason TEXT,
    round INTEGER NOT NULL DEFAULT 1,
    output_throughput_tps REAL,
    config_snapshot_json TEXT NOT NULL DEFAULT '{}',
    summary_json TEXT NOT NULL DEFAULT '{}',
    metrics_json TEXT NOT NULL DEFAULT '{}',
    spec_tokens_json TEXT NOT NULL DEFAULT '{}',
    finish_reasons_json TEXT NOT NULL DEFAULT '{}',
    telemetry_json TEXT NOT NULL DEFAULT '{}',
    t_start REAL NOT NULL,
    t_end REAL NOT NULL,
    created_at REAL NOT NULL,
    FOREIGN KEY(session_id) REFERENCES service_sessions(session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_bench_session ON bench_runs(session_id, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_bench_job ON bench_runs(job_id);

CREATE TABLE IF NOT EXISTS correctness_runs (
    eval_id TEXT PRIMARY KEY,
    job_id TEXT,
    session_id TEXT NOT NULL,
    eval_type TEXT NOT NULL,
    suite_name TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ok',
    passed INTEGER,
    incomplete_reason TEXT,
    round INTEGER NOT NULL DEFAULT 1,
    dataset_version TEXT,
    cases_count INTEGER,
    correct_rate REAL,
    wrong_rate REAL,
    failed_rate REAL,
    truncated_rate REAL,
    ref_base_url TEXT,
    config_snapshot_json TEXT NOT NULL DEFAULT '{}',
    summary_json TEXT NOT NULL DEFAULT '{}',
    cases_file TEXT,
    t_start REAL NOT NULL,
    t_end REAL NOT NULL,
    created_at REAL NOT NULL,
    FOREIGN KEY(session_id) REFERENCES service_sessions(session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_eval_session ON correctness_runs(session_id, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_eval_job ON correctness_runs(job_id);

CREATE TABLE IF NOT EXISTS badcase_suites (
    suite_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    required_priorities_json TEXT NOT NULL DEFAULT '["P0"]',
    required_case_ids_json TEXT NOT NULL DEFAULT '[]',
    cases_json TEXT NOT NULL DEFAULT '[]',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_badcase_suites_name ON badcase_suites(name, updated_at DESC);
"""

_KEY_DEPLOYMENT_CONFIG_KEYS = (
    "quant",
    "quantization",
    "dtype",
    "tp_size",
    "dp_size",
    "ep_size",
    "pp_size",
    "kv_cache_dtype",
    "fp8_gemm_backend",
    "enable_cp_attn",
    "enable_dp_attention",
    "enable_two_batch_overlap",
    "enable_torch_compile",
    "enable_hierarchical_cache",
    "enable_deepep_moe",
    "speculative_algorithm",
    "attention_backend",
    "mla_attention_backend",
    "moe_a2a_backend",
    "moe_runner_backend",
    "page_size",
    "schedule_policy",
    "schedule_conservativeness",
    "chunked_prefill_size",
    "cuda_graph_max_bs",
    "disable_cuda_graph",
    "disable_radix_cache",
    "context_length",
    "mem_fraction_static",
    "reasoning_parser",
    "tool_call_parser",
    "disaggregation_mode",
    "disaggregation_transfer_backend",
)


class StoreNotFoundError(LookupError):
    def __init__(
        self, message: str, *, code: str = "not_found", field: str | None = None
    ):
        super().__init__(message)
        self.code = code
        self.field = field


class StoreConflictError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        code: str = "conflict",
        field: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.field = field
        self.extra = dict(extra or {})


def _new_id(prefix: str) -> str:
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    return f"{prefix}_{stamp}_{uuid.uuid4().hex[:12]}"


def _json_loads(raw: str | None, fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except ValueError:
        return fallback


def _json_dumps(value: Any) -> str:
    return json.dumps(
        sanitize_json_value(value), ensure_ascii=False, separators=(",", ":")
    )


def _clean_opt_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _extract_model(
    explicit_model: str | None,
    labels: Mapping[str, Any],
    server_info: Mapping[str, Any],
) -> str | None:
    raw = (
        explicit_model
        or labels.get("model")
        or server_info.get("model")
        or (server_info.get("server_args") or {}).get("served_model_name")
        or (server_info.get("server_args") or {}).get("model_path")
    )
    cleaned = _clean_opt_str(raw)
    if cleaned and "/" in cleaned:
        cleaned = cleaned.rstrip("/").rsplit("/", 1)[-1] or cleaned
    return cleaned


def _extract_revision(
    explicit_revision: str | None,
    labels: Mapping[str, Any],
    server_info: Mapping[str, Any],
) -> str | None:
    raw = (
        explicit_revision
        or labels.get("revision")
        or labels.get("rev")
        or labels.get("version")
        or server_info.get("revision")
    )
    return _clean_opt_str(raw)


def _default_session_name(
    base_url: str,
    labels: Mapping[str, Any],
    server_info: Mapping[str, Any],
    target_label: str | None,
    *,
    model: str | None = None,
    revision: str | None = None,
) -> str:
    resolved_model = _extract_model(model, labels, server_info)
    resolved_rev = _extract_revision(revision, labels, server_info)
    cluster = labels.get("cluster") or labels.get("env")
    parts = [p for p in (resolved_model, resolved_rev, cluster, target_label) if p]
    if parts:
        return " · ".join(str(p) for p in parts)
    return base_url


def _extract_deployment_signature(
    labels: Mapping[str, Any], server_info: Mapping[str, Any]
) -> dict[str, Any]:
    sargs = (
        server_info.get("server_args")
        if isinstance(server_info.get("server_args"), Mapping)
        else {}
    )
    sig: dict[str, Any] = {}
    for key in _KEY_DEPLOYMENT_CONFIG_KEYS:
        if key in labels and labels[key] not in (None, ""):
            sig[key] = str(labels[key])
        elif key in sargs and sargs[key] is not None:
            sig[key] = sargs[key]
        elif key in server_info and server_info[key] is not None:
            sig[key] = server_info[key]
    return sig


def _params_summary(job_type: str, params: Mapping[str, Any]) -> dict[str, Any]:
    if job_type == "suite":
        steps = params.get("steps") or []
        return {
            "step_count": len(steps) if isinstance(steps, list) else 0,
            "step_types": [
                s.get("type") for s in steps if isinstance(s, Mapping) and s.get("type")
            ],
        }
    if job_type == "bench":
        return {
            "model": params.get("model"),
            "dataset": params.get("dataset"),
            "input_len": params.get("input_len"),
            "output_len": params.get("output_len"),
            "num_requests": params.get("num_requests"),
            "max_concurrency": params.get("max_concurrency"),
            "qps": params.get("qps"),
            "repeat": params.get("repeat", 1),
        }
    if job_type == "eval_dataset":
        return {
            "model": params.get("model"),
            "evals": params.get("evals"),
            "num_questions": params.get("num_questions"),
            "repeat": params.get("repeat", 1),
        }
    if job_type in {"eval_logits", "eval_hidden_states"}:
        return {
            "model": params.get("model"),
            "ref_base_url": params.get("ref_base_url"),
            "atol": params.get("atol"),
            "rtol": params.get("rtol"),
        }
    if job_type == "badcase":
        return {
            "name": params.get("name"),
            "suite_id": params.get("suite_id"),
            "repeat": params.get("repeat", 1),
            "max_concurrency": params.get("max_concurrency", 1),
        }
    if job_type == "stress":
        return {
            "name": params.get("name"),
            "suite_id": params.get("suite_id"),
            "max_concurrency": params.get("max_concurrency"),
            "qps": params.get("qps"),
            "duration_s": params.get("duration_s"),
            "probe_interval_s": params.get("probe_interval_s"),
        }
    if job_type == "slo":
        return {
            "model": params.get("model"),
            "parameter": params.get("parameter"),
            "min": params.get("min"),
            "max": params.get("max"),
        }
    return {}


class PlatformStore:
    """Thread-safe SQLite store for sessions, jobs, benchmarks, and evaluations."""

    def __init__(self, db_path: Path, artifacts_dir: Path | None = None):
        self.db_path = db_path.expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir = (
            artifacts_dir.expanduser().resolve()
            if artifacts_dir is not None
            else self.db_path.parent / "artifacts"
        )
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._live_buffers: dict[str, Deque[dict[str, Any]]] = {}
        self._conn = sqlite3.connect(
            str(self.db_path), check_same_thread=False, timeout=30.0
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(_SCHEMA_SQL)
            self._migrate_schema_locked()
            # Recover any orphaned 'queued'/'running' jobs from a prior crash/restart.
            self._conn.execute(
                "UPDATE jobs SET status='failed', result_status='error', "
                "error_message='Interrupted by server restart', "
                "finished_at=? WHERE status IN ('queued', 'running')",
                (time.time(),),
            )
            self._conn.commit()

    def _table_columns_locked(self, table: str) -> dict[str, sqlite3.Row]:
        rows = self._conn.execute(f"PRAGMA table_info({table})").fetchall()
        return {r["name"]: r for r in rows}

    def _migrate_schema_locked(self) -> None:
        # 1. service_sessions: add model, revision, archived and backfill
        sess_cols = self._table_columns_locked("service_sessions")
        if "model" not in sess_cols:
            self._conn.execute("ALTER TABLE service_sessions ADD COLUMN model TEXT")
        if "revision" not in sess_cols:
            self._conn.execute("ALTER TABLE service_sessions ADD COLUMN revision TEXT")
        if "archived" not in sess_cols:
            self._conn.execute(
                "ALTER TABLE service_sessions ADD COLUMN archived INTEGER NOT NULL DEFAULT 0"
            )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_sessions_model_rev "
            "ON service_sessions(model, revision, started_at DESC)"
        )
        # Backfill model & revision from existing JSON if NULL
        rows = self._conn.execute(
            "SELECT session_id, labels_json, server_info_json, model, revision "
            "FROM service_sessions WHERE model IS NULL OR revision IS NULL"
        ).fetchall()
        for r in rows:
            labels = _json_loads(r["labels_json"], {})
            sinfo = _json_loads(r["server_info_json"], {})
            m = r["model"] or _extract_model(None, labels, sinfo)
            rev = r["revision"] or _extract_revision(None, labels, sinfo)
            if m != r["model"] or rev != r["revision"]:
                self._conn.execute(
                    "UPDATE service_sessions SET model=?, revision=? WHERE session_id=?",
                    (m, rev, r["session_id"]),
                )

        # 2. jobs: add result_status, result_passed, idempotency_key, name, notes, archived
        job_cols = self._table_columns_locked("jobs")
        if "result_status" not in job_cols:
            self._conn.execute("ALTER TABLE jobs ADD COLUMN result_status TEXT")
        if "result_passed" not in job_cols:
            self._conn.execute("ALTER TABLE jobs ADD COLUMN result_passed INTEGER")
        if "archived" not in job_cols:
            self._conn.execute(
                "ALTER TABLE jobs ADD COLUMN archived INTEGER NOT NULL DEFAULT 0"
            )
        if "idempotency_key" not in job_cols:
            self._conn.execute("ALTER TABLE jobs ADD COLUMN idempotency_key TEXT")
        if "name" not in job_cols:
            self._conn.execute(
                "ALTER TABLE jobs ADD COLUMN name TEXT NOT NULL DEFAULT ''"
            )
        if "notes" not in job_cols:
            self._conn.execute(
                "ALTER TABLE jobs ADD COLUMN notes TEXT NOT NULL DEFAULT ''"
            )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_jobs_status_type "
            "ON jobs(status, job_type, created_at DESC)"
        )

        # 3. bench_runs: add status, incomplete_reason, round, output_throughput_tps, config_snapshot_json
        bench_cols = self._table_columns_locked("bench_runs")
        if "status" not in bench_cols:
            self._conn.execute(
                "ALTER TABLE bench_runs ADD COLUMN status TEXT NOT NULL DEFAULT 'ok'"
            )
        if "incomplete_reason" not in bench_cols:
            self._conn.execute(
                "ALTER TABLE bench_runs ADD COLUMN incomplete_reason TEXT"
            )
        if "round" not in bench_cols:
            self._conn.execute(
                "ALTER TABLE bench_runs ADD COLUMN round INTEGER NOT NULL DEFAULT 1"
            )
        if "output_throughput_tps" not in bench_cols:
            self._conn.execute(
                "ALTER TABLE bench_runs ADD COLUMN output_throughput_tps REAL"
            )
        if "config_snapshot_json" not in bench_cols:
            self._conn.execute(
                "ALTER TABLE bench_runs ADD COLUMN config_snapshot_json TEXT NOT NULL DEFAULT '{}'"
            )
        # Backfill output_throughput_tps for legacy rows
        legacy_bench = self._conn.execute(
            "SELECT run_id, summary_json FROM bench_runs WHERE output_throughput_tps IS NULL"
        ).fetchall()
        for r in legacy_bench:
            summary = _json_loads(r["summary_json"], {})
            tps = summary.get("output_throughput_tps")
            if isinstance(tps, (int, float)):
                self._conn.execute(
                    "UPDATE bench_runs SET output_throughput_tps=? WHERE run_id=?",
                    (float(tps), r["run_id"]),
                )

        # 4. correctness_runs: migrate passed column from NOT NULL to nullable + add new columns
        eval_cols = self._table_columns_locked("correctness_runs")
        needs_rebuild = "passed" in eval_cols and eval_cols["passed"]["notnull"] == 1
        if needs_rebuild:
            self._conn.execute("PRAGMA foreign_keys=OFF;")
            try:
                self._conn.execute("DROP TABLE IF EXISTS correctness_runs_v2")
                self._conn.execute(
                    """
                    CREATE TABLE correctness_runs_v2 (
                        eval_id TEXT PRIMARY KEY,
                        job_id TEXT,
                        session_id TEXT NOT NULL,
                        eval_type TEXT NOT NULL,
                        suite_name TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'ok',
                        passed INTEGER,
                        incomplete_reason TEXT,
                        round INTEGER NOT NULL DEFAULT 1,
                        dataset_version TEXT,
                        cases_count INTEGER,
                        correct_rate REAL,
                        wrong_rate REAL,
                        failed_rate REAL,
                        truncated_rate REAL,
                        ref_base_url TEXT,
                        config_snapshot_json TEXT NOT NULL DEFAULT '{}',
                        summary_json TEXT NOT NULL DEFAULT '{}',
                        cases_file TEXT,
                        t_start REAL NOT NULL,
                        t_end REAL NOT NULL,
                        created_at REAL NOT NULL,
                        FOREIGN KEY(session_id) REFERENCES service_sessions(session_id) ON DELETE CASCADE
                    )
                    """
                )
                self._conn.execute(
                    """
                    INSERT INTO correctness_runs_v2 (
                        eval_id, job_id, session_id, eval_type, suite_name,
                        status, passed, incomplete_reason, round, dataset_version,
                        cases_count, correct_rate, wrong_rate, failed_rate, truncated_rate,
                        ref_base_url, config_snapshot_json, summary_json, cases_file,
                        t_start, t_end, created_at
                    )
                    SELECT
                        eval_id, job_id, session_id, eval_type, suite_name,
                        CASE WHEN failed_rate IS NOT NULL AND failed_rate >= 1.0 THEN 'error'
                             WHEN failed_rate IS NOT NULL AND failed_rate > 0.0 THEN 'partial'
                             ELSE 'ok' END,
                        CASE WHEN eval_type = 'dataset' THEN NULL ELSE passed END,
                        NULL, 1, NULL, NULL,
                        correct_rate, wrong_rate, failed_rate, truncated_rate,
                        ref_base_url, '{}', summary_json, cases_file,
                        t_start, t_end, created_at
                    FROM correctness_runs
                    """
                )
                self._conn.execute("DROP TABLE correctness_runs")
                self._conn.execute(
                    "ALTER TABLE correctness_runs_v2 RENAME TO correctness_runs"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_eval_session "
                    "ON correctness_runs(session_id, created_at ASC)"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_eval_job ON correctness_runs(job_id)"
                )
            finally:
                self._conn.execute("PRAGMA foreign_keys=ON;")
        else:
            for col_name, col_def in (
                ("status", "TEXT NOT NULL DEFAULT 'ok'"),
                ("incomplete_reason", "TEXT"),
                ("round", "INTEGER NOT NULL DEFAULT 1"),
                ("dataset_version", "TEXT"),
                ("cases_count", "INTEGER"),
                ("config_snapshot_json", "TEXT NOT NULL DEFAULT '{}'"),
            ):
                if col_name not in eval_cols:
                    self._conn.execute(
                        f"ALTER TABLE correctness_runs ADD COLUMN {col_name} {col_def}"
                    )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Live in-memory rolling metrics buffer (fast UI & non-Prom fallback)
    # ------------------------------------------------------------------
    def record_live_point(
        self, target_label: str, point: Mapping[str, Any], maxlen: int = 90
    ) -> dict[str, Any]:
        with self._lock:
            buf = self._live_buffers.get(target_label)
            if buf is None:
                buf = collections.deque(maxlen=maxlen)
                self._live_buffers[target_label] = buf
            item = dict(point)
            item.setdefault("ts", round(time.time(), 3))

            # Derive instantaneous gen_throughput_tps from counter delta if needed.
            if item.get("gen_throughput_tps") is None and buf:
                prev = buf[-1]
                cur_tok = item.get("gen_tokens_total")
                prev_tok = prev.get("gen_tokens_total")
                dt = float(item["ts"]) - float(prev.get("ts") or 0.0)
                if (
                    isinstance(cur_tok, (int, float))
                    and isinstance(prev_tok, (int, float))
                    and dt > 0.1
                    and cur_tok >= prev_tok
                ):
                    item["gen_throughput_tps"] = round((cur_tok - prev_tok) / dt, 2)

            buf.append(item)
            return item

    def get_live_series(
        self, target_label: str, limit: int = 60
    ) -> list[dict[str, Any]]:
        with self._lock:
            buf = self._live_buffers.get(target_label)
            if not buf:
                return []
            return list(buf)[-limit:]

    def get_latest_point(self, target_label: str) -> dict[str, Any] | None:
        with self._lock:
            buf = self._live_buffers.get(target_label)
            return dict(buf[-1]) if buf else None

    # ------------------------------------------------------------------
    # Service Sessions
    # ------------------------------------------------------------------
    def _deserialize_session(
        self, row: sqlite3.Row, *, summary_only: bool = False
    ) -> dict[str, Any]:
        labels = redact_secrets(_json_loads(row["labels_json"], {}))
        srv_info = redact_secrets(_json_loads(row["server_info_json"], {}))
        hw_info = redact_secrets(_json_loads(row["hardware_info_json"], {}))
        model = row["model"] or _extract_model(None, labels, srv_info)
        revision = row["revision"] or _extract_revision(None, labels, srv_info)

        if summary_only:
            srv_info = {
                k: v
                for k, v in srv_info.items()
                if k
                in {
                    "reachable",
                    "engine",
                    "model",
                    "version",
                    "tp_size",
                    "quantization",
                }
            }
            hw_info = (
                {"summary": hw_info.get("summary")} if hw_info.get("summary") else {}
            )

        row_keys = row.keys()
        return {
            "session_id": row["session_id"],
            "target_label": row["target_label"],
            "name": row["name"],
            "base_url": row["base_url"],
            "metrics_url": row["metrics_url"],
            "mode": row["mode"],
            "status": row["status"],
            "is_baseline": bool(row["is_baseline"]),
            "archived": bool(row["archived"]) if "archived" in row_keys else False,
            "model": model,
            "revision": revision,
            "labels": labels,
            "server_info": srv_info,
            "hardware_info": hw_info,
            "notes": row["notes"] or "",
            "started_at": row["started_at"],
            "last_seen_at": row["last_seen_at"],
            "stopped_at": row["stopped_at"],
        }

    def _session_has_records_locked(self, session_id: str) -> bool:
        for table in ("bench_runs", "correctness_runs", "jobs"):
            hit = self._conn.execute(
                f"SELECT 1 FROM {table} WHERE session_id=? LIMIT 1", (session_id,)
            ).fetchone()
            if hit is not None:
                return True
        return False

    def _is_session_compatible_locked(
        self,
        existing: Mapping[str, Any],
        *,
        incoming_model: str | None,
        incoming_revision: str | None,
        incoming_labels: Mapping[str, Any],
        incoming_srv: Mapping[str, Any],
    ) -> bool:
        ex_rev = _clean_opt_str(existing.get("revision"))
        ex_model = _clean_opt_str(existing.get("model"))
        has_records = self._session_has_records_locked(existing["session_id"])

        # Explicit revision change MUST create a new session so versions never mix!
        if incoming_revision is not None:
            if ex_rev is not None and incoming_revision != ex_rev:
                return False
            if ex_rev is None and has_records:
                return False

        # Model change creates a new session.
        if (
            incoming_model is not None
            and ex_model is not None
            and incoming_model != ex_model
        ):
            return False

        # Key deployment config change creates a new session.
        ex_sig = _extract_deployment_signature(
            existing.get("labels") or {}, existing.get("server_info") or {}
        )
        in_sig = _extract_deployment_signature(incoming_labels, incoming_srv)
        for key, new_val in in_sig.items():
            if key in ex_sig and ex_sig[key] != new_val:
                return False
        return True

    def upsert_online_session(
        self,
        *,
        base_url: str,
        target_label: str | None = None,
        metrics_url: str | None = None,
        mode: str = "pull",
        labels: Mapping[str, Any] | None = None,
        server_info: Mapping[str, Any] | None = None,
        hardware_info: Mapping[str, Any] | None = None,
        name: str | None = None,
        model: str | None = None,
        revision: str | None = None,
        force_new: bool = False,
    ) -> dict[str, Any]:
        normalized_url = (
            base_url
            if base_url.startswith(("push://", "offline://"))
            else sanitize_url(base_url)
        )
        now = time.time()
        lbl_dict = redact_secrets({str(k): str(v) for k, v in (labels or {}).items()})
        srv_dict = redact_secrets(dict(server_info or {}))
        hw_dict = redact_secrets(dict(hardware_info or {}))

        resolved_model = _extract_model(model, lbl_dict, srv_dict)
        resolved_revision = _extract_revision(revision, lbl_dict, srv_dict)
        if resolved_revision is not None:
            lbl_dict["revision"] = resolved_revision
        if resolved_model is not None and "model" not in lbl_dict:
            lbl_dict["model"] = resolved_model

        is_offline_mode = mode == "offline" or normalized_url.startswith("offline://")
        target_status = "offline" if is_offline_mode else "online"

        with self._lock:
            existing_row = None
            if target_label and not is_offline_mode:
                existing_row = self._conn.execute(
                    "SELECT * FROM service_sessions "
                    "WHERE target_label=? AND status='online' AND COALESCE(archived, 0) = 0 "
                    "ORDER BY started_at DESC LIMIT 1",
                    (target_label,),
                ).fetchone()
            if existing_row is None:
                existing_row = self._conn.execute(
                    "SELECT * FROM service_sessions "
                    "WHERE base_url=? AND status=? AND COALESCE(archived, 0) = 0 "
                    "ORDER BY started_at DESC LIMIT 1",
                    (normalized_url, target_status),
                ).fetchone()

            if existing_row is not None and not force_new:
                cur = self._deserialize_session(existing_row)
                if self._is_session_compatible_locked(
                    cur,
                    incoming_model=resolved_model,
                    incoming_revision=resolved_revision,
                    incoming_labels=lbl_dict,
                    incoming_srv=srv_dict,
                ):
                    merged_labels = {**cur["labels"], **lbl_dict}
                    merged_srv = {**cur["server_info"], **srv_dict}
                    merged_hw = {**cur["hardware_info"], **hw_dict}
                    merged_model = resolved_model or cur["model"]
                    merged_rev = resolved_revision or cur["revision"]
                    updated_name = name or cur["name"]
                    if (
                        not name
                        and cur["name"] in {cur["base_url"], cur["target_label"]}
                        and (merged_labels or merged_srv)
                    ):
                        updated_name = _default_session_name(
                            normalized_url,
                            merged_labels,
                            merged_srv,
                            target_label,
                            model=merged_model,
                            revision=merged_rev,
                        )
                    self._conn.execute(
                        "UPDATE service_sessions SET "
                        "target_label=COALESCE(?, target_label), "
                        "name=?, base_url=?, "
                        "metrics_url=COALESCE(?, metrics_url), "
                        "mode=?, model=?, revision=?, "
                        "labels_json=?, server_info_json=?, "
                        "hardware_info_json=?, last_seen_at=? "
                        "WHERE session_id=?",
                        (
                            target_label,
                            updated_name,
                            normalized_url,
                            metrics_url,
                            mode,
                            merged_model,
                            merged_rev,
                            _json_dumps(merged_labels),
                            _json_dumps(merged_srv),
                            _json_dumps(merged_hw),
                            now,
                            cur["session_id"],
                        ),
                    )
                    self._conn.commit()
                    return self.get_session(cur["session_id"])  # type: ignore[return-value]

                # Incompatible deployment replaced an active online session on same target/URL:
                # archive old session cleanly so its historical results stay bound to old version.
                self._conn.execute(
                    "UPDATE service_sessions SET status='offline', stopped_at=?, last_seen_at=? "
                    "WHERE session_id=?",
                    (now, now, cur["session_id"]),
                )

            session_id = _new_id("sess")
            resolved_name = name or _default_session_name(
                normalized_url,
                lbl_dict,
                srv_dict,
                target_label,
                model=resolved_model,
                revision=resolved_revision,
            )
            self._conn.execute(
                "INSERT INTO service_sessions ("
                "session_id, target_label, name, base_url, metrics_url, mode, "
                "status, is_baseline, model, revision, labels_json, server_info_json, "
                "hardware_info_json, notes, started_at, last_seen_at, stopped_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, '', ?, ?, ?)",
                (
                    session_id,
                    target_label,
                    resolved_name,
                    normalized_url,
                    metrics_url,
                    mode,
                    target_status,
                    resolved_model,
                    resolved_revision,
                    _json_dumps(lbl_dict),
                    _json_dumps(srv_dict),
                    _json_dumps(hw_dict),
                    now,
                    now,
                    now if is_offline_mode else None,
                ),
            )
            self._conn.commit()
            return self.get_session(session_id)  # type: ignore[return-value]

    def mark_targets_offline(self, target_labels: Sequence[str]) -> int:
        if not target_labels:
            return 0
        now = time.time()
        placeholders = ",".join("?" for _ in target_labels)
        with self._lock:
            for lbl in target_labels:
                self._live_buffers.pop(lbl, None)
            cur = self._conn.execute(
                f"UPDATE service_sessions SET status='offline', stopped_at=?, last_seen_at=? "
                f"WHERE status='online' AND target_label IN ({placeholders})",
                (now, now, *target_labels),
            )
            self._conn.commit()
            return cur.rowcount

    def touch_target(self, target_label: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE service_sessions SET last_seen_at=? "
                "WHERE target_label=? AND status='online'",
                (time.time(), target_label),
            )
            self._conn.commit()

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM service_sessions WHERE session_id=?", (session_id,)
            ).fetchone()
            return self._deserialize_session(row) if row else None

    def get_online_session_for_target(self, target_label: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM service_sessions "
                "WHERE target_label=? AND status='online' "
                "ORDER BY started_at DESC LIMIT 1",
                (target_label,),
            ).fetchone()
            return self._deserialize_session(row) if row else None

    def find_online_session_by_base_url(
        self, base_url: str, *, exclude_session_id: str | None = None
    ) -> dict[str, Any] | None:
        normalized_url = (
            base_url
            if base_url.startswith(("push://", "offline://"))
            else sanitize_url(base_url)
        )
        with self._lock:
            if exclude_session_id:
                row = self._conn.execute(
                    "SELECT * FROM service_sessions "
                    "WHERE base_url=? AND status='online' AND COALESCE(archived, 0) = 0 "
                    "AND session_id!=? ORDER BY started_at DESC LIMIT 1",
                    (normalized_url, exclude_session_id),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT * FROM service_sessions "
                    "WHERE base_url=? AND status='online' AND COALESCE(archived, 0) = 0 "
                    "ORDER BY started_at DESC LIMIT 1",
                    (normalized_url,),
                ).fetchone()
            return self._deserialize_session(row) if row else None

    def get_online_sessions_by_target_labels(
        self, target_labels: Sequence[str]
    ) -> dict[str, dict[str, Any]]:
        """Batch-fetch latest online session per target label in a single SQL query (S12)."""
        labels = [str(lbl) for lbl in dict.fromkeys(target_labels) if lbl]
        if not labels:
            return {}
        out: dict[str, dict[str, Any]] = {}
        with self._lock:
            # Chunk defensively under SQLite's default 999 parameter limit
            for offset in range(0, len(labels), 500):
                chunk = labels[offset : offset + 500]
                placeholders = ",".join("?" for _ in chunk)
                rows = self._conn.execute(
                    f"SELECT * FROM service_sessions "
                    f"WHERE status='online' AND COALESCE(archived, 0) = 0 "
                    f"AND target_label IN ({placeholders}) "
                    f"ORDER BY started_at DESC, session_id DESC",
                    chunk,
                ).fetchall()
                for row in rows:
                    lbl = row["target_label"]
                    if lbl and lbl not in out:
                        out[str(lbl)] = self._deserialize_session(row)
        return out

    def list_online_push_target_labels(self) -> list[str]:
        """Lightweight single-query lookup of active push-mode target labels (S12)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT target_label FROM service_sessions "
                "WHERE status='online' AND mode='push' AND target_label IS NOT NULL"
            ).fetchall()
            return [str(r["target_label"]) for r in rows if r["target_label"]]

    def _enrich_sessions_summary_locked(
        self, sessions: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        if not sessions:
            return sessions
        ids = [s["session_id"] for s in sessions]
        placeholders = ",".join("?" for _ in ids)

        bench_agg = self._conn.execute(
            f"SELECT session_id, COUNT(*) AS cnt, MAX(output_throughput_tps) AS peak_tps "
            f"FROM bench_runs WHERE session_id IN ({placeholders}) GROUP BY session_id",
            ids,
        ).fetchall()
        bench_counts = {r["session_id"]: int(r["cnt"]) for r in bench_agg}
        peaks = {
            r["session_id"]: float(r["peak_tps"])
            for r in bench_agg
            if r["peak_tps"] is not None
        }

        eval_counts = dict(
            self._conn.execute(
                f"SELECT session_id, COUNT(*) FROM correctness_runs "
                f"WHERE session_id IN ({placeholders}) GROUP BY session_id",
                ids,
            ).fetchall()
        )
        job_counts = dict(
            self._conn.execute(
                f"SELECT session_id, COUNT(*) FROM jobs "
                f"WHERE session_id IN ({placeholders}) GROUP BY session_id",
                ids,
            ).fetchall()
        )

        eval_rows = self._conn.execute(
            f"SELECT session_id, eval_id, eval_type, suite_name, status, passed, correct_rate "
            f"FROM correctness_runs WHERE session_id IN ({placeholders}) "
            f"ORDER BY created_at ASC, eval_id ASC",
            ids,
        ).fetchall()
        eval_briefs: dict[str, dict[str, Any]] = {}
        for r in eval_rows:
            sid = r["session_id"]
            b = eval_briefs.setdefault(sid, {})
            passed_val = None if r["passed"] is None else bool(r["passed"])
            b[r["suite_name"]] = {
                "eval_id": r["eval_id"],
                "eval_type": r["eval_type"],
                "status": r["status"],
                "passed": passed_val,
                "correct_rate": r["correct_rate"],
            }

        for s in sessions:
            sid = s["session_id"]
            s["bench_count"] = bench_counts.get(sid, 0)
            s["eval_count"] = eval_counts.get(sid, 0)
            s["job_count"] = job_counts.get(sid, 0)
            s["peak_output_tps"] = peaks.get(sid)
            s["eval_brief"] = eval_briefs.get(sid, {})
        return sessions

    def list_sessions_page(
        self,
        *,
        status: str | None = None,
        archived: str = "active",
        model: str | None = None,
        revision: str | None = None,
        cluster: str | None = None,
        q: str | None = None,
        since: float | None = None,
        until: float | None = None,
        limit: int = 200,
        cursor: str | None = None,
        view: str = "full",
    ) -> dict[str, Any]:
        if limit < 1 or limit > 500:
            raise ValueError("'limit' must be between 1 and 500")
        if archived not in {"active", "archived", "all"}:
            raise ValueError("'archived' must be one of: active, archived, all")
        where: list[str] = []
        args: list[Any] = []
        if archived == "active":
            where.append("COALESCE(archived, 0) = 0")
        elif archived == "archived":
            where.append("COALESCE(archived, 0) = 1")
        if status:
            where.append("status = ?")
            args.append(status)
        if model:
            where.append("LOWER(COALESCE(model, '')) = LOWER(?)")
            args.append(model.strip())
        if revision:
            where.append("COALESCE(revision, '') = ?")
            args.append(revision.strip())
        if since is not None:
            where.append("started_at >= ?")
            args.append(float(since))
        if until is not None:
            where.append("started_at <= ?")
            args.append(float(until))
        if cluster:
            # Match cluster or env label inside labels_json safely
            where.append("(labels_json LIKE ? OR labels_json LIKE ?)")
            c_pat = f'%"{cluster.strip()}"%'
            args.extend([c_pat, c_pat])
        if q:
            like_q = f"%{q.strip().lower()}%"
            where.append(
                "(LOWER(name) LIKE ? OR LOWER(session_id) LIKE ? OR LOWER(base_url) LIKE ? "
                "OR LOWER(COALESCE(model,'')) LIKE ? OR LOWER(COALESCE(revision,'')) LIKE ?)"
            )
            args.extend([like_q, like_q, like_q, like_q, like_q])

        if cursor is not None:
            decoded = decode_cursor(cursor)
            if (
                not isinstance(decoded, Mapping)
                or not isinstance(decoded.get("t"), (int, float))
                or not isinstance(decoded.get("id"), str)
            ):
                raise ValueError("invalid sessions pagination cursor")
            where.append("(started_at < ? OR (started_at = ? AND session_id < ?))")
            args.extend([float(decoded["t"]), float(decoded["t"]), decoded["id"]])

        where_sql = f"WHERE {' AND '.join(where)}" if where else ""
        sql = (
            f"SELECT * FROM service_sessions {where_sql} "
            f"ORDER BY started_at DESC, session_id DESC LIMIT ?"
        )
        args.append(limit + 1)

        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
            has_more = len(rows) > limit
            page_rows = rows[:limit]
            summary_only = view == "summary"
            sessions = [
                self._deserialize_session(r, summary_only=summary_only)
                for r in page_rows
            ]
            # Exact cluster filter post-check if cluster was given (avoid substring false positive)
            if cluster:
                c_val = cluster.strip()
                sessions = [
                    s
                    for s in sessions
                    if (s.get("labels") or {}).get("cluster") == c_val
                    or (s.get("labels") or {}).get("env") == c_val
                ]
            self._enrich_sessions_summary_locked(sessions)

        next_cursor = (
            encode_cursor(
                {
                    "t": page_rows[-1]["started_at"],
                    "id": page_rows[-1]["session_id"],
                }
            )
            if has_more and page_rows
            else None
        )
        return {
            "sessions": sessions,
            "next_cursor": next_cursor,
            "has_more": has_more,
        }

    def list_sessions(
        self, *, status: str | None = None, limit: int = 200
    ) -> list[dict[str, Any]]:
        return self.list_sessions_page(status=status, limit=limit)["sessions"]

    def get_session_detail(
        self, session_id: str, *, view: str = "full"
    ) -> dict[str, Any] | None:
        session = self.get_session(session_id)
        if session is None:
            return None
        bench_runs = self.list_bench_runs(session_id=session_id)
        eval_runs = self.list_correctness_runs(session_id=session_id)
        with self._lock:
            job_rows = self._conn.execute(
                "SELECT job_id FROM jobs WHERE session_id=? ORDER BY created_at DESC, job_id DESC",
                (session_id,),
            ).fetchall()
        session["bench_run_ids"] = [r["run_id"] for r in bench_runs]
        session["eval_ids"] = [r["eval_id"] for r in eval_runs]
        session["job_ids"] = [r["job_id"] for r in job_rows]
        session["bench_count"] = len(bench_runs)
        session["eval_count"] = len(eval_runs)
        session["job_count"] = len(job_rows)
        if view == "summary":
            session["bench_runs"] = [
                {k: v for k, v in r.items() if k != "telemetry"} for r in bench_runs
            ]
            session["correctness_runs"] = eval_runs
        else:
            session["bench_runs"] = bench_runs
            session["correctness_runs"] = eval_runs
        return session

    def update_session(
        self,
        session_id: str,
        *,
        name: str | None = None,
        notes: str | None = None,
        labels: Mapping[str, Any] | None = None,
        server_info: Mapping[str, Any] | None = None,
        hardware_info: Mapping[str, Any] | None = None,
        model: Any = _UNSET,
        revision: Any = _UNSET,
        is_baseline: bool | None = None,
        archived: bool | None = None,
        status: str | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            cur = self.get_session(session_id)
            if cur is None:
                return None
            if is_baseline is True:
                self._conn.execute("UPDATE service_sessions SET is_baseline=0")
            new_name = name if name is not None else cur["name"]
            new_notes = notes if notes is not None else cur["notes"]
            new_labels = (
                redact_secrets(
                    {**cur["labels"], **{str(k): str(v) for k, v in labels.items()}}
                )
                if labels is not None
                else cur["labels"]
            )
            new_srv = (
                redact_secrets({**cur["server_info"], **dict(server_info)})
                if server_info is not None
                else cur["server_info"]
            )
            new_hw = (
                redact_secrets({**cur["hardware_info"], **dict(hardware_info)})
                if hardware_info is not None
                else cur["hardware_info"]
            )
            if model is not _UNSET:
                new_model = _clean_opt_str(model)
                if new_model is not None:
                    new_labels["model"] = new_model
                else:
                    new_labels.pop("model", None)
            else:
                new_model = cur["model"] or _extract_model(None, new_labels, new_srv)
            if revision is not _UNSET:
                new_revision = _clean_opt_str(revision)
                if new_revision is not None:
                    new_labels["revision"] = new_revision
                else:
                    new_labels.pop("revision", None)
            else:
                new_revision = cur["revision"] or _extract_revision(
                    None, new_labels, new_srv
                )
            new_base = (
                int(bool(is_baseline))
                if is_baseline is not None
                else int(cur["is_baseline"])
            )
            new_archived = (
                int(bool(archived))
                if archived is not None
                else int(bool(cur.get("archived")))
            )
            new_status = (
                status
                if status in {"online", "offline"}
                else str(cur.get("status") or "online")
            )
            new_stopped_at = cur.get("stopped_at")
            if new_status == "offline" and new_stopped_at is None:
                new_stopped_at = time.time()
            elif new_status == "online":
                new_stopped_at = None
            self._conn.execute(
                "UPDATE service_sessions SET name=?, notes=?, model=?, revision=?, "
                "labels_json=?, server_info_json=?, hardware_info_json=?, is_baseline=?, "
                "archived=?, status=?, stopped_at=? WHERE session_id=?",
                (
                    new_name,
                    new_notes,
                    new_model,
                    new_revision,
                    _json_dumps(new_labels),
                    _json_dumps(new_srv),
                    _json_dumps(new_hw),
                    new_base,
                    new_archived,
                    new_status,
                    new_stopped_at,
                    session_id,
                ),
            )
            self._conn.commit()
            return self.get_session(session_id)

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            run_rows = self._conn.execute(
                "SELECT run_id FROM bench_runs WHERE session_id=?",
                (session_id,),
            ).fetchall()
            job_rows = self._conn.execute(
                "SELECT job_id FROM jobs WHERE session_id=?",
                (session_id,),
            ).fetchall()
            eval_rows = self._conn.execute(
                "SELECT cases_file FROM correctness_runs WHERE session_id=?",
                (session_id,),
            ).fetchall()
            job_ids = [r["job_id"] for r in job_rows]
            if job_ids:
                placeholders = ",".join("?" for _ in job_ids)
                self._conn.execute(
                    f"DELETE FROM job_idempotency WHERE job_id IN ({placeholders})",
                    job_ids,
                )
            cur = self._conn.execute(
                "DELETE FROM service_sessions WHERE session_id=?", (session_id,)
            )
            self._conn.commit()
            for r in run_rows:
                self._bench_run_requests_path(r["run_id"]).unlink(missing_ok=True)
            for r in eval_rows:
                if r["cases_file"]:
                    (self.artifacts_dir / r["cases_file"]).unlink(missing_ok=True)
            for jid in job_ids:
                for p in self.artifacts_dir.glob(f"badcase_{jid}_*"):
                    shutil.rmtree(p, ignore_errors=True)
                for p in self.artifacts_dir.glob(f"stress_{jid}_*"):
                    shutil.rmtree(p, ignore_errors=True)
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Jobs & Idempotency
    # ------------------------------------------------------------------
    def lookup_idempotency(
        self, idempotency_key: str, request_fingerprint: str
    ) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT request_fingerprint, job_id FROM job_idempotency WHERE idempotency_key=?",
                (idempotency_key,),
            ).fetchone()
            if row is None:
                return None
            if row["request_fingerprint"] != request_fingerprint:
                raise StoreConflictError(
                    f"幂等键 {idempotency_key!r} 已绑定到不同的任务请求",
                    code="idempotency_conflict",
                    field="idempotency_key",
                    extra={"existing_job_id": row["job_id"]},
                )
            existing = self.get_job(row["job_id"])
            if existing is not None:
                return existing
            # Original job was deleted; clean up stale key so caller can re-use or recreate
            self._conn.execute(
                "DELETE FROM job_idempotency WHERE idempotency_key=?",
                (idempotency_key,),
            )
            self._conn.commit()
            return None

    def create_job(
        self,
        session_id: str,
        job_type: str,
        params: Mapping[str, Any],
        *,
        name: str | None = None,
        notes: str | None = None,
        idempotency_key: str | None = None,
        request_fingerprint: str | None = None,
    ) -> dict[str, Any]:
        safe_params = redact_secrets(dict(params))
        clean_name = str(name).strip() if name is not None else ""
        clean_notes = str(notes) if notes is not None else ""
        job_id = _new_id("job")
        now = time.time()
        with self._lock:
            if idempotency_key and request_fingerprint:
                existing = self.lookup_idempotency(idempotency_key, request_fingerprint)
                if existing is not None:
                    return existing
            self._conn.execute(
                "INSERT INTO jobs ("
                "job_id, session_id, job_type, name, notes, status, result_status, result_passed, "
                "idempotency_key, params_json, progress_json, logs_text, error_message, "
                "created_at, started_at, finished_at"
                ") VALUES (?, ?, ?, ?, ?, 'queued', NULL, NULL, ?, ?, ?, '', NULL, ?, NULL, NULL)",
                (
                    job_id,
                    session_id,
                    job_type,
                    clean_name,
                    clean_notes,
                    idempotency_key,
                    _json_dumps(safe_params),
                    _json_dumps({"pct": 0, "stage": "queued"}),
                    now,
                ),
            )
            if idempotency_key and request_fingerprint:
                self._conn.execute(
                    "INSERT INTO job_idempotency (idempotency_key, request_fingerprint, job_id, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    (idempotency_key, request_fingerprint, job_id, now),
                )
            self._conn.commit()
            return self.get_job(job_id)  # type: ignore[return-value]

    def update_job_meta(
        self,
        job_id: str,
        *,
        name: str | None = None,
        notes: str | None = None,
        archived: bool | None = None,
    ) -> dict[str, Any] | None:
        """Update mutable user-facing metadata (``name``, ``notes``, ``archived``) for a job."""
        with self._lock:
            row = self._conn.execute(
                "SELECT name, notes, status, archived FROM jobs WHERE job_id=?",
                (job_id,),
            ).fetchone()
            if row is None:
                return None
            if archived is True and row["status"] in {"queued", "running"}:
                raise StoreConflictError(
                    "运行中或排队中的任务无法归档，请先等待完成或取消",
                    code="job_active",
                    field="job_id",
                )
            new_name = str(name).strip() if name is not None else (row["name"] or "")
            new_notes = str(notes) if notes is not None else (row["notes"] or "")
            new_archived = (
                int(bool(archived))
                if archived is not None
                else int(row["archived"] or 0)
            )
            self._conn.execute(
                "UPDATE jobs SET name=?, notes=?, archived=? WHERE job_id=?",
                (new_name, new_notes, new_archived, job_id),
            )
            self._conn.commit()
            return self.get_job(job_id)

    def delete_job(self, job_id: str) -> dict[str, Any] | None:
        """Delete a terminal/inactive job along with its runs, evals, and local artifact files."""
        with self._lock:
            row = self._conn.execute(
                "SELECT job_id, session_id, status FROM jobs WHERE job_id=?",
                (job_id,),
            ).fetchone()
            if row is None:
                return None
            if row["status"] in {"queued", "running"}:
                raise StoreConflictError(
                    f"任务 {job_id} 正在执行或排队中，请先取消后再删除",
                    code="job_active",
                    field="job_id",
                )
            run_rows = self._conn.execute(
                "SELECT run_id FROM bench_runs WHERE job_id=?", (job_id,)
            ).fetchall()
            eval_rows = self._conn.execute(
                "SELECT cases_file FROM correctness_runs WHERE job_id=?", (job_id,)
            ).fetchall()

            self._conn.execute("DELETE FROM bench_runs WHERE job_id=?", (job_id,))
            self._conn.execute("DELETE FROM correctness_runs WHERE job_id=?", (job_id,))
            self._conn.execute("DELETE FROM job_idempotency WHERE job_id=?", (job_id,))
            self._conn.execute("DELETE FROM jobs WHERE job_id=?", (job_id,))
            self._conn.commit()

            for r in run_rows:
                self._bench_run_requests_path(r["run_id"]).unlink(missing_ok=True)
            for r in eval_rows:
                if r["cases_file"]:
                    (self.artifacts_dir / r["cases_file"]).unlink(missing_ok=True)
            for p in self.artifacts_dir.glob(f"badcase_{job_id}_*"):
                shutil.rmtree(p, ignore_errors=True)
            for p in self.artifacts_dir.glob(f"stress_{job_id}_*"):
                shutil.rmtree(p, ignore_errors=True)
            return {
                "job_id": job_id,
                "session_id": row["session_id"],
                "deleted_bench_runs": len(run_rows),
                "deleted_eval_runs": len(eval_rows),
            }

    def update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        result_status: str | None = None,
        result_passed: Any = _UNSET,
        progress: Mapping[str, Any] | None = None,
        append_log: str | None = None,
        error_message: str | None = None,
        only_if_status_in: Sequence[str] | None = None,
        extra_secrets: Sequence[str] = (),
    ) -> dict[str, Any] | None:
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE job_id=?", (job_id,)
            ).fetchone()
            if row is None:
                return None
            if only_if_status_in is not None and row["status"] not in only_if_status_in:
                return self.get_job(job_id)

            new_status = status or row["status"]
            new_res_status = (
                result_status if result_status is not None else row["result_status"]
            )
            if result_passed is _UNSET:
                new_res_passed = row["result_passed"]
            elif result_passed is None:
                new_res_passed = None
            else:
                new_res_passed = int(bool(result_passed))

            started_at = row["started_at"]
            finished_at = row["finished_at"]
            if new_status == "running" and started_at is None:
                started_at = now
            if (
                new_status in {"succeeded", "failed", "cancelled"}
                and finished_at is None
            ):
                finished_at = now
            cur_prog = _json_loads(row["progress_json"], {})
            if progress is not None:
                cur_prog.update(redact_secrets(dict(progress)))
            logs = row["logs_text"] or ""
            if append_log:
                safe_line = redact_log_text(append_log.rstrip(), extra_secrets)
                stamp = time.strftime("%H:%M:%S", time.localtime(now))
                line = f"[{stamp}] {safe_line}\n"
                logs = (logs + line)[-262144:]
            err = (
                redact_log_text(error_message, extra_secrets)
                if error_message is not None
                else row["error_message"]
            )
            self._conn.execute(
                "UPDATE jobs SET status=?, result_status=?, result_passed=?, "
                "progress_json=?, logs_text=?, error_message=?, started_at=?, finished_at=? "
                "WHERE job_id=?",
                (
                    new_status,
                    new_res_status,
                    new_res_passed,
                    _json_dumps(cur_prog),
                    logs,
                    err,
                    started_at,
                    finished_at,
                    job_id,
                ),
            )
            self._conn.commit()
            return self.get_job(job_id)

    def _job_artifacts_map_locked(self, job_ids: Sequence[str]) -> tuple[
        dict[str, list[str]],
        dict[str, list[str]],
        dict[str, list[dict[str, Any]]],
        dict[str, float],
    ]:
        if not job_ids:
            return {}, {}, {}, {}
        placeholders = ",".join("?" for _ in job_ids)
        run_map: dict[str, list[str]] = {jid: [] for jid in job_ids}
        peak_tps_map: dict[str, float] = {}
        for r in self._conn.execute(
            f"SELECT job_id, run_id, output_throughput_tps FROM bench_runs "
            f"WHERE job_id IN ({placeholders}) ORDER BY created_at ASC, run_id ASC",
            list(job_ids),
        ).fetchall():
            jid = r["job_id"]
            run_map.setdefault(jid, []).append(r["run_id"])
            tps = r["output_throughput_tps"]
            if (
                isinstance(tps, (int, float))
                and not isinstance(tps, bool)
                and math.isfinite(float(tps))
            ):
                cur_peak = peak_tps_map.get(jid)
                val = float(tps)
                if cur_peak is None or val > cur_peak:
                    peak_tps_map[jid] = val

        eval_map: dict[str, list[str]] = {jid: [] for jid in job_ids}
        eval_summary_map: dict[str, list[dict[str, Any]]] = {jid: [] for jid in job_ids}
        for r in self._conn.execute(
            f"SELECT job_id, eval_id, eval_type, suite_name, status, passed, "
            f"correct_rate, cases_count FROM correctness_runs "
            f"WHERE job_id IN ({placeholders}) ORDER BY created_at ASC, eval_id ASC",
            list(job_ids),
        ).fetchall():
            jid = r["job_id"]
            eval_map.setdefault(jid, []).append(r["eval_id"])
            eval_summary_map.setdefault(jid, []).append(
                {
                    "eval_id": r["eval_id"],
                    "eval_type": r["eval_type"],
                    "suite_name": r["suite_name"],
                    "status": r["status"],
                    "passed": None if r["passed"] is None else bool(r["passed"]),
                    "correct_rate": r["correct_rate"],
                    "cases_count": r["cases_count"],
                }
            )
        return run_map, eval_map, eval_summary_map, peak_tps_map

    def _deserialize_job(
        self,
        row: sqlite3.Row,
        *,
        run_ids: list[str] | None = None,
        eval_ids: list[str] | None = None,
        eval_summary: list[dict[str, Any]] | None = None,
        peak_output_tps: float | None = None,
        include_logs: bool = True,
        include_params: bool = True,
        session_meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        params = redact_secrets(_json_loads(row["params_json"], {}))
        res_passed = (
            None if row["result_passed"] is None else bool(row["result_passed"])
        )
        row_keys = row.keys()
        out: dict[str, Any] = {
            "job_id": row["job_id"],
            "session_id": row["session_id"],
            "job_type": row["job_type"],
            "name": (row["name"] if "name" in row_keys else "") or "",
            "notes": (row["notes"] if "notes" in row_keys else "") or "",
            "status": row["status"],
            "result_status": row["result_status"],
            "result_passed": res_passed,
            "archived": bool(row["archived"]) if "archived" in row_keys else False,
            "progress": _json_loads(row["progress_json"], {}),
            "error_message": row["error_message"],
            "created_at": row["created_at"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "run_ids": list(run_ids or []),
            "eval_ids": list(eval_ids or []),
            "eval_summary": list(eval_summary or []),
            "peak_output_tps": peak_output_tps,
            "params_summary": _params_summary(row["job_type"], params),
        }
        if session_meta:
            out["session_name"] = session_meta.get("name")
            out["model"] = session_meta.get("model")
            out["revision"] = session_meta.get("revision")
            out["base_url"] = session_meta.get("base_url")
        if include_params:
            out["params"] = params
            out["effective_params"] = params
        if include_logs:
            out["logs_text"] = row["logs_text"] or ""
            out["has_logs"] = bool(row["logs_text"])
        else:
            logs_len = row["logs_len"] if "logs_len" in row.keys() else 0
            out["has_logs"] = bool(logs_len and logs_len > 0)
        return out

    def get_job(
        self, job_id: str, *, include_logs: bool = True
    ) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE job_id=?", (job_id,)
            ).fetchone()
            if row is None:
                return None
            run_map, eval_map, eval_summary_map, peak_tps_map = (
                self._job_artifacts_map_locked([job_id])
            )
            srow = self._conn.execute(
                "SELECT name, model, revision, base_url FROM service_sessions WHERE session_id=?",
                (row["session_id"],),
            ).fetchone()
            smeta = dict(srow) if srow else None
            return self._deserialize_job(
                row,
                run_ids=run_map.get(job_id, []),
                eval_ids=eval_map.get(job_id, []),
                eval_summary=eval_summary_map.get(job_id, []),
                peak_output_tps=peak_tps_map.get(job_id),
                include_logs=include_logs,
                include_params=True,
                session_meta=smeta,
            )

    def list_jobs_page(
        self,
        *,
        session_id: str | None = None,
        status: str | None = None,
        archived: str = "active",
        job_type: str | None = None,
        model: str | None = None,
        revision: str | None = None,
        q: str | None = None,
        since: float | None = None,
        until: float | None = None,
        limit: int = 50,
        cursor: str | None = None,
        include_logs: bool = False,
        include_params: bool = False,
    ) -> dict[str, Any]:
        if limit < 1 or limit > 500:
            raise ValueError("'limit' must be between 1 and 500")
        if archived not in {"active", "archived", "all"}:
            raise ValueError("'archived' must be one of: active, archived, all")
        where: list[str] = []
        args: list[Any] = []
        if archived == "active":
            where.append("COALESCE(j.archived, 0) = 0")
        elif archived == "archived":
            where.append("COALESCE(j.archived, 0) = 1")
        if session_id:
            where.append("j.session_id = ?")
            args.append(session_id)
        if status:
            where.append("j.status = ?")
            args.append(status)
        if job_type:
            where.append("j.job_type = ?")
            args.append(job_type)
        if model:
            where.append("LOWER(COALESCE(s.model, '')) = LOWER(?)")
            args.append(model.strip())
        if revision:
            where.append("COALESCE(s.revision, '') = ?")
            args.append(revision.strip())
        if q:
            like_q = f"%{q.strip().lower()}%"
            where.append(
                "(LOWER(j.job_id) LIKE ? OR LOWER(j.session_id) LIKE ? "
                "OR LOWER(j.job_type) LIKE ? OR LOWER(COALESCE(j.name, '')) LIKE ? "
                "OR LOWER(COALESCE(j.notes, '')) LIKE ? OR LOWER(COALESCE(s.name, '')) LIKE ? "
                "OR LOWER(COALESCE(s.model, '')) LIKE ? OR LOWER(COALESCE(s.revision, '')) LIKE ?)"
            )
            args.extend([like_q] * 8)
        if since is not None:
            where.append("j.created_at >= ?")
            args.append(float(since))
        if until is not None:
            where.append("j.created_at <= ?")
            args.append(float(until))

        if cursor is not None:
            decoded = decode_cursor(cursor)
            if (
                not isinstance(decoded, Mapping)
                or not isinstance(decoded.get("t"), (int, float))
                or not isinstance(decoded.get("id"), str)
            ):
                raise ValueError("invalid jobs pagination cursor")
            where.append("(j.created_at < ? OR (j.created_at = ? AND j.job_id < ?))")
            args.extend([float(decoded["t"]), float(decoded["t"]), decoded["id"]])

        where_sql = f"WHERE {' AND '.join(where)}" if where else ""
        log_col = "j.logs_text" if include_logs else "LENGTH(j.logs_text) AS logs_len"
        sql = (
            f"SELECT j.job_id, j.session_id, j.job_type, j.name, j.notes, j.status, "
            f"j.result_status, j.result_passed, j.archived, j.idempotency_key, "
            f"j.params_json, j.progress_json, {log_col}, j.error_message, "
            f"j.created_at, j.started_at, j.finished_at, "
            f"s.name AS session_name, s.model AS session_model, "
            f"s.revision AS session_revision, s.base_url AS session_base_url "
            f"FROM jobs j LEFT JOIN service_sessions s ON j.session_id = s.session_id "
            f"{where_sql} ORDER BY j.created_at DESC, j.job_id DESC LIMIT ?"
        )
        args.append(limit + 1)

        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
            has_more = len(rows) > limit
            page_rows = rows[:limit]
            jids = [r["job_id"] for r in page_rows]
            run_map, eval_map, eval_summary_map, peak_tps_map = (
                self._job_artifacts_map_locked(jids)
            )
            jobs = [
                self._deserialize_job(
                    r,
                    run_ids=run_map.get(r["job_id"], []),
                    eval_ids=eval_map.get(r["job_id"], []),
                    eval_summary=eval_summary_map.get(r["job_id"], []),
                    peak_output_tps=peak_tps_map.get(r["job_id"]),
                    include_logs=include_logs,
                    include_params=include_params,
                    session_meta={
                        "name": r["session_name"],
                        "model": r["session_model"],
                        "revision": r["session_revision"],
                        "base_url": r["session_base_url"],
                    },
                )
                for r in page_rows
            ]

        next_cursor = (
            encode_cursor(
                {"t": page_rows[-1]["created_at"], "id": page_rows[-1]["job_id"]}
            )
            if has_more and page_rows
            else None
        )
        return {
            "jobs": jobs,
            "next_cursor": next_cursor,
            "has_more": has_more,
        }

    def list_jobs(
        self, *, session_id: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        return self.list_jobs_page(session_id=session_id, limit=limit)["jobs"]

    # ------------------------------------------------------------------
    # Benchmark Runs
    # ------------------------------------------------------------------
    def add_bench_run(
        self,
        *,
        session_id: str,
        yaml_record: Mapping[str, Any],
        job_id: str | None = None,
        subcommand: str = "bench",
        workload: str = "",
        telemetry: Mapping[str, Any] | None = None,
        config_snapshot: Mapping[str, Any] | None = None,
        status: str | None = None,
        incomplete_reason: str | None = None,
        round_num: int = 1,
        t_start: float | None = None,
        t_end: float | None = None,
    ) -> dict[str, Any]:
        run_id = _new_id("bench")
        now = time.time()
        raw_mc = yaml_record.get("max_concurrency")
        max_conc = int(raw_mc) if isinstance(raw_mc, int) else None
        raw_peak = yaml_record.get("peak_concurrency")
        peak_conc = int(raw_peak) if isinstance(raw_peak, int) else None
        raw_rr = yaml_record.get("request_rate")
        req_rate = (
            float(raw_rr)
            if isinstance(raw_rr, (int, float)) and raw_rr != float("inf")
            else None
        )

        summary = sanitize_json_value(dict(yaml_record.get("summary") or {}))
        out_tps_raw = summary.get("output_throughput_tps")
        out_tps = float(out_tps_raw) if isinstance(out_tps_raw, (int, float)) else None

        if status is None:
            tot = summary.get("total_requests")
            succ = summary.get("successful_requests")
            if isinstance(tot, int) and isinstance(succ, int):
                if tot <= 0 or succ <= 0:
                    status = "error"
                elif succ < tot:
                    status = "partial"
                else:
                    status = "ok"
            else:
                status = "ok"

        if status != "ok" and not incomplete_reason:
            tot = summary.get("total_requests")
            fail = summary.get("failed_requests")
            if isinstance(tot, int) and isinstance(fail, int):
                incomplete_reason = f"{fail}/{tot} requests failed"
            elif summary.get("status"):
                incomplete_reason = str(summary["status"])

        safe_snapshot = redact_secrets(dict(config_snapshot or {}))

        with self._lock:
            self._conn.execute(
                "INSERT INTO bench_runs ("
                "run_id, job_id, session_id, subcommand, label, workload, mode, "
                "max_concurrency, peak_concurrency, request_rate, status, "
                "incomplete_reason, round, output_throughput_tps, config_snapshot_json, "
                "summary_json, metrics_json, spec_tokens_json, finish_reasons_json, "
                "telemetry_json, t_start, t_end, created_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    job_id,
                    session_id,
                    subcommand,
                    str(yaml_record.get("label") or ""),
                    workload,
                    str(yaml_record.get("mode") or "concurrency"),
                    max_conc,
                    peak_conc,
                    req_rate,
                    status,
                    incomplete_reason,
                    max(1, int(round_num)),
                    out_tps,
                    _json_dumps(safe_snapshot),
                    _json_dumps(summary),
                    _json_dumps(yaml_record.get("metrics") or {}),
                    _json_dumps(yaml_record.get("spec_tokens") or {}),
                    _json_dumps(yaml_record.get("finish_reasons") or {}),
                    _json_dumps(dict(telemetry or {})),
                    t_start if t_start is not None else now,
                    t_end if t_end is not None else now,
                    now,
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM bench_runs WHERE run_id=?", (run_id,)
            ).fetchone()
            return self._deserialize_bench_run(row)

    @staticmethod
    def _deserialize_bench_run(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "run_id": row["run_id"],
            "job_id": row["job_id"],
            "session_id": row["session_id"],
            "subcommand": row["subcommand"],
            "label": row["label"],
            "workload": row["workload"],
            "mode": row["mode"],
            "max_concurrency": row["max_concurrency"],
            "peak_concurrency": row["peak_concurrency"],
            "request_rate": row["request_rate"],
            "status": row["status"],
            "incomplete_reason": row["incomplete_reason"],
            "round": row["round"],
            "config_snapshot": redact_secrets(
                _json_loads(row["config_snapshot_json"], {})
            ),
            "summary": _json_loads(row["summary_json"], {}),
            "metrics": _json_loads(row["metrics_json"], {}),
            "spec_tokens": _json_loads(row["spec_tokens_json"], {}),
            "finish_reasons": _json_loads(row["finish_reasons_json"], {}),
            "telemetry": _json_loads(row["telemetry_json"], {}),
            "t_start": row["t_start"],
            "t_end": row["t_end"],
            "created_at": row["created_at"],
        }

    def get_bench_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM bench_runs WHERE run_id=?", (run_id,)
            ).fetchone()
            if row is None:
                return None
            rec = self._deserialize_bench_run(row)
            srow = self._conn.execute(
                "SELECT name, model, revision, base_url FROM service_sessions WHERE session_id=?",
                (rec["session_id"],),
            ).fetchone()
            if srow:
                rec["session_name"] = srow["name"]
                rec["model"] = srow["model"]
                rec["revision"] = srow["revision"]
                rec["base_url"] = srow["base_url"]
            return rec

    def list_bench_runs(
        self, *, session_id: str | None = None, job_id: str | None = None
    ) -> list[dict[str, Any]]:
        with self._lock:
            if session_id and job_id:
                rows = self._conn.execute(
                    "SELECT * FROM bench_runs WHERE session_id=? AND job_id=? "
                    "ORDER BY created_at ASC, run_id ASC",
                    (session_id, job_id),
                ).fetchall()
            elif session_id:
                rows = self._conn.execute(
                    "SELECT * FROM bench_runs WHERE session_id=? "
                    "ORDER BY created_at ASC, run_id ASC",
                    (session_id,),
                ).fetchall()
            elif job_id:
                rows = self._conn.execute(
                    "SELECT * FROM bench_runs WHERE job_id=? "
                    "ORDER BY created_at ASC, run_id ASC",
                    (job_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM bench_runs ORDER BY created_at DESC LIMIT 500"
                ).fetchall()
            return [self._deserialize_bench_run(r) for r in rows]

    # ------------------------------------------------------------------
    # Request-Level Performance Drilldown Artifacts (A08)
    # ------------------------------------------------------------------
    def _bench_run_requests_path(self, run_id: str) -> Path:
        safe_id = "".join(
            ch if (ch.isalnum() or ch in {"-", "_"}) else "_" for ch in str(run_id)
        )
        return self.artifacts_dir / f"req_{safe_id}.jsonl"

    def save_bench_run_requests(
        self, run_id: str, events: Sequence[Mapping[str, Any]]
    ) -> Path:
        out_path = self._bench_run_requests_path(run_id)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            for ev in events:
                fh.write(_json_dumps(sanitize_json_value(dict(ev))) + "\n")
        return out_path

    def query_bench_run_requests(
        self,
        run_id: str,
        *,
        sort_by: str = "e2e_ms",
        order: str = "desc",
        offset: int = 0,
        limit: int = 50,
        min_input_tokens: int | None = None,
        max_input_tokens: int | None = None,
        cache_status: str | None = None,
        success: bool | None = None,
        role: str | None = None,
        load_point: str | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any] | None:
        from ai_infra_bench.performance.request_events import query_request_events

        run = self.get_bench_run(run_id)
        if run is None:
            return None
        req_path = self._bench_run_requests_path(run_id)
        if not req_path.is_file():
            return sanitize_json_value(
                {
                    "run_id": run_id,
                    "has_details": False,
                    "historical_no_details": True,
                    "message": "该运行未保存逐请求明细（历史运行或未开启明细采集）。",
                    "events": [],
                    "total": 0,
                    "offset": int(offset),
                    "limit": int(limit),
                    "has_more": False,
                    "summary": {"total": 0},
                    "groups": {"cache_status": {}, "success": {}},
                }
            )
        res = query_request_events(
            req_path,
            sort_by=sort_by,
            order=order,
            offset=offset,
            limit=limit,
            min_input_tokens=min_input_tokens,
            max_input_tokens=max_input_tokens,
            cache_status=cache_status,
            success=success,
            role=role,
            load_point=load_point,
            request_id=request_id,
        )
        res["run_id"] = run_id
        res["has_details"] = True
        res["historical_no_details"] = False
        return res

    def get_bench_run_request_detail(
        self, run_id: str, request_id: str
    ) -> dict[str, Any] | None:
        from ai_infra_bench.performance.request_events import get_request_event_detail

        run = self.get_bench_run(run_id)
        if run is None:
            return None
        req_path = self._bench_run_requests_path(run_id)
        if not req_path.is_file():
            return None
        telem = run.get("telemetry") or {}
        telem_points = (
            telem.get("points") if isinstance(telem.get("points"), list) else []
        )
        detail = get_request_event_detail(
            req_path, request_id, telemetry_points=telem_points
        )
        if detail is not None:
            detail["run_id"] = run_id
        return detail

    # ------------------------------------------------------------------
    # Correctness Runs
    # ------------------------------------------------------------------
    def add_correctness_run(
        self,
        *,
        session_id: str,
        eval_type: str,
        suite_name: str,
        passed: bool | None,
        summary: Mapping[str, Any],
        job_id: str | None = None,
        status: str = "ok",
        incomplete_reason: str | None = None,
        round_num: int = 1,
        dataset_version: str | None = None,
        config_snapshot: Mapping[str, Any] | None = None,
        correct_rate: float | None = None,
        wrong_rate: float | None = None,
        failed_rate: float | None = None,
        truncated_rate: float | None = None,
        ref_base_url: str | None = None,
        cases: Sequence[Mapping[str, Any]] | None = None,
        t_start: float | None = None,
        t_end: float | None = None,
    ) -> dict[str, Any]:
        eval_id = _new_id("eval")
        now = time.time()
        cases_file: str | None = None
        cases_count: int | None = None
        if cases is not None:
            cases_list = list(cases)
            cases_count = len(cases_list)
            if cases_list:
                cases_file = f"{eval_id}.jsonl"
                out_path = self.artifacts_dir / cases_file
                with out_path.open("w", encoding="utf-8") as stream:
                    for item in cases_list:
                        stream.write(_json_dumps(item) + "\n")

        passed_db = None if passed is None else int(bool(passed))
        safe_summary = redact_secrets(dict(summary))
        safe_snapshot = redact_secrets(dict(config_snapshot or {}))

        with self._lock:
            self._conn.execute(
                "INSERT INTO correctness_runs ("
                "eval_id, job_id, session_id, eval_type, suite_name, status, passed, "
                "incomplete_reason, round, dataset_version, cases_count, "
                "correct_rate, wrong_rate, failed_rate, truncated_rate, "
                "ref_base_url, config_snapshot_json, summary_json, cases_file, "
                "t_start, t_end, created_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    eval_id,
                    job_id,
                    session_id,
                    eval_type,
                    suite_name,
                    status,
                    passed_db,
                    incomplete_reason,
                    max(1, int(round_num)),
                    dataset_version,
                    cases_count,
                    correct_rate,
                    wrong_rate,
                    failed_rate,
                    truncated_rate,
                    ref_base_url,
                    _json_dumps(safe_snapshot),
                    _json_dumps(safe_summary),
                    cases_file,
                    t_start if t_start is not None else now,
                    t_end if t_end is not None else now,
                    now,
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM correctness_runs WHERE eval_id=?", (eval_id,)
            ).fetchone()
            return self._deserialize_correctness_run(row)

    def _deserialize_correctness_run(self, row: sqlite3.Row) -> dict[str, Any]:
        passed_val = None if row["passed"] is None else bool(row["passed"])
        cases_file = row["cases_file"]
        cases_count = row["cases_count"]
        cases_expected = bool(cases_file) or (
            isinstance(cases_count, int) and cases_count > 0
        )
        cases_file_missing = bool(
            cases_file and not (self.artifacts_dir / cases_file).is_file()
        )
        if cases_expected and not cases_file:
            cases_file_missing = True
        return {
            "eval_id": row["eval_id"],
            "job_id": row["job_id"],
            "session_id": row["session_id"],
            "eval_type": row["eval_type"],
            "suite_name": row["suite_name"],
            "status": row["status"],
            "passed": passed_val,
            "incomplete_reason": row["incomplete_reason"],
            "round": row["round"],
            "dataset_version": row["dataset_version"],
            "cases_count": cases_count,
            "correct_rate": row["correct_rate"],
            "wrong_rate": row["wrong_rate"],
            "failed_rate": row["failed_rate"],
            "truncated_rate": row["truncated_rate"],
            "ref_base_url": row["ref_base_url"],
            "config_snapshot": redact_secrets(
                _json_loads(row["config_snapshot_json"], {})
            ),
            "summary": redact_secrets(_json_loads(row["summary_json"], {})),
            "has_cases": bool(cases_file) and not cases_file_missing,
            "cases_expected": cases_expected,
            "cases_file_missing": cases_file_missing,
            "t_start": row["t_start"],
            "t_end": row["t_end"],
            "created_at": row["created_at"],
        }

    def get_correctness_run(self, eval_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM correctness_runs WHERE eval_id=?", (eval_id,)
            ).fetchone()
            if row is None:
                return None
            rec = self._deserialize_correctness_run(row)
            srow = self._conn.execute(
                "SELECT name, model, revision, base_url FROM service_sessions WHERE session_id=?",
                (rec["session_id"],),
            ).fetchone()
            if srow:
                rec["session_name"] = srow["name"]
                rec["model"] = srow["model"]
                rec["revision"] = srow["revision"]
                rec["base_url"] = srow["base_url"]
            return rec

    def list_correctness_runs(
        self, *, session_id: str | None = None, job_id: str | None = None
    ) -> list[dict[str, Any]]:
        with self._lock:
            if session_id and job_id:
                rows = self._conn.execute(
                    "SELECT * FROM correctness_runs WHERE session_id=? AND job_id=? "
                    "ORDER BY created_at ASC, eval_id ASC",
                    (session_id, job_id),
                ).fetchall()
            elif session_id:
                rows = self._conn.execute(
                    "SELECT * FROM correctness_runs WHERE session_id=? "
                    "ORDER BY created_at ASC, eval_id ASC",
                    (session_id,),
                ).fetchall()
            elif job_id:
                rows = self._conn.execute(
                    "SELECT * FROM correctness_runs WHERE job_id=? "
                    "ORDER BY created_at ASC, eval_id ASC",
                    (job_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM correctness_runs ORDER BY created_at DESC LIMIT 500"
                ).fetchall()
            return [self._deserialize_correctness_run(r) for r in rows]

    def load_all_eval_cases(self, eval_id: str) -> list[dict[str, Any]]:
        """Read EVERY case in the JSONL artifact (no implicit 500 cap)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT cases_file FROM correctness_runs WHERE eval_id=?", (eval_id,)
            ).fetchone()
            if row is None:
                return []
            cases_file = row["cases_file"]

        if not cases_file:
            return []
        path = self.artifacts_dir / cases_file
        if not path.is_file():
            return []
        items: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                stripped = line.strip()
                if stripped:
                    items.append(_json_loads(stripped, {}))
        return items

    def _resolve_eval_cases_sources(
        self, eval_rows: Sequence[Mapping[str, Any]]
    ) -> tuple[list[tuple[Path, int, str]], bool, bool]:
        """Resolve JSONL artifact paths for a list of correctness_run records in one SQL query."""
        if not eval_rows:
            return [], False, False
        eval_ids = [str(r["eval_id"]) for r in eval_rows]
        placeholders = ",".join("?" for _ in eval_ids)
        with self._lock:
            db_rows = self._conn.execute(
                f"SELECT eval_id, cases_file FROM correctness_runs WHERE eval_id IN ({placeholders})",
                eval_ids,
            ).fetchall()
        file_by_id = {str(r["eval_id"]): r["cases_file"] for r in db_rows}

        sources: list[tuple[Path, int, str]] = []
        any_expected = False
        any_missing = False
        for r in eval_rows:
            eid = str(r["eval_id"])
            cases_file = file_by_id.get(eid)
            row_expected = bool(
                r.get("cases_expected") or r.get("has_cases") or cases_file
            )
            if row_expected:
                any_expected = True
            if r.get("cases_file_missing"):
                any_missing = True
            if not cases_file:
                if row_expected:
                    any_missing = True
                continue
            path = self.artifacts_dir / cases_file
            if not path.is_file():
                any_missing = True
                continue
            if path.stat().st_size == 0:
                if row_expected:
                    any_missing = True
                continue
            r_round = int(r.get("round") or 1)
            r_job = str(r.get("job_id") or "")
            sources.append((path, r_round, r_job))
        return sources, any_expected, any_missing

    @staticmethod
    def _iter_sources_stubs(
        sources: Sequence[tuple[Path, int, str]],
        *,
        keep_offsets: bool = False,
        scan_stats: dict[str, Any] | None = None,
    ) -> Iterable[CaseStub]:
        """Stream lightweight CaseStub tuples line-by-line without retaining case bodies."""
        if scan_stats is not None:
            scan_stats["physical_lines"] = 0
            scan_stats["invalid_lines"] = 0
            scan_stats["lines_by_round"] = {}
        for file_idx, (path, r_round, r_job) in enumerate(sources):
            with path.open("rb") as fh:
                while True:
                    offset = fh.tell() if keep_offsets else 0
                    raw = fh.readline()
                    if not raw:
                        break
                    stripped = raw.strip()
                    if not stripped:
                        continue
                    if scan_stats is not None:
                        scan_stats["physical_lines"] += 1
                    try:
                        obj = json.loads(stripped)
                    except (ValueError, UnicodeDecodeError):
                        if scan_stats is not None:
                            scan_stats["invalid_lines"] += 1
                        continue
                    if not isinstance(obj, Mapping):
                        if scan_stats is not None:
                            scan_stats["invalid_lines"] += 1
                        continue
                    stub = case_stub_from_dict(
                        obj,
                        default_round=r_round,
                        default_job_id=r_job,
                        loc=(file_idx, offset) if keep_offsets else None,
                    )
                    if scan_stats is not None:
                        lbr = scan_stats["lines_by_round"]
                        lbr[stub[0]] = lbr.get(stub[0], 0) + 1
                    yield stub

    @staticmethod
    def _materialize_page_refs(
        page_refs: Sequence[PairedStubRef],
        cand_sources: Sequence[tuple[Path, int, str]],
        base_sources: Sequence[tuple[Path, int, str]] | None,
        *,
        single_side: bool,
    ) -> list[dict[str, Any]]:
        """Seek-read full JSON case dicts ONLY for the <= limit rows on the requested page."""
        open_cand: dict[int, Any] = {}
        open_base: dict[int, Any] = {}

        def _read_one(
            sources: Sequence[tuple[Path, int, str]],
            handles: dict[int, Any],
            loc: Any,
        ) -> dict[str, Any] | None:
            if loc is None:
                return None
            file_idx, byte_offset = loc
            path, r_round, r_job = sources[file_idx]
            fh = handles.get(file_idx)
            if fh is None:
                fh = path.open("rb")
                handles[file_idx] = fh
            fh.seek(byte_offset)
            raw = fh.readline().strip()
            try:
                parsed = json.loads(raw) if raw else {}
            except (ValueError, UnicodeDecodeError):
                parsed = {}
            obj = dict(parsed) if isinstance(parsed, Mapping) else {}
            if not isinstance(obj.get("round"), int) or obj["round"] < 1:
                obj["round"] = r_round
            if r_job and "job_id" not in obj:
                obj["job_id"] = r_job
            return obj

        rows: list[dict[str, Any]] = []
        try:
            for rnum, sort_idx, sid, ch, b_flags, c_flags, b_loc, c_loc in page_refs:
                c_obj = _read_one(cand_sources, open_cand, c_loc)
                if single_side:
                    assert c_obj is not None
                    rows.append(
                        {
                            **c_obj,
                            "sample_id": sid,
                            "round": rnum,
                            "change": ch,
                            "is_truncated": (
                                bool(c_flags & FLAG_TRUNCATED)
                                if c_flags is not None
                                else False
                            ),
                            "is_failed": (
                                bool(c_flags & FLAG_FAILED)
                                if c_flags is not None
                                else False
                            ),
                            "is_right": (
                                bool(c_flags & FLAG_RIGHT)
                                if c_flags is not None
                                else False
                            ),
                            "baseline": None,
                            "candidate": dict(c_obj),
                        }
                    )
                else:
                    b_obj = (
                        _read_one(base_sources, open_base, b_loc)
                        if base_sources is not None
                        else None
                    )
                    primary = c_obj if c_obj is not None else (b_obj or {})
                    rows.append(
                        {
                            **primary,
                            "index": sort_idx,
                            "sample_id": sid,
                            "round": rnum,
                            "change": ch,
                            "is_right": (
                                bool(c_flags & FLAG_RIGHT)
                                if c_flags is not None
                                else None
                            ),
                            "is_failed": (
                                bool(c_flags & FLAG_FAILED)
                                if c_flags is not None
                                else None
                            ),
                            "is_truncated": (
                                bool(c_flags & FLAG_TRUNCATED)
                                if c_flags is not None
                                else None
                            ),
                            "baseline_is_right": (
                                bool(b_flags & FLAG_RIGHT)
                                if b_flags is not None
                                else None
                            ),
                            "baseline_is_failed": (
                                bool(b_flags & FLAG_FAILED)
                                if b_flags is not None
                                else None
                            ),
                            "baseline_is_truncated": (
                                bool(b_flags & FLAG_TRUNCATED)
                                if b_flags is not None
                                else None
                            ),
                            "baseline": dict(b_obj) if b_obj is not None else None,
                            "candidate": dict(c_obj) if c_obj is not None else None,
                        }
                    )
        finally:
            for fh in open_cand.values():
                fh.close()
            for fh in open_base.values():
                fh.close()
        return rows

    def summarize_dataset_eval_pair(
        self,
        cand_rows: Sequence[Mapping[str, Any]] | None,
        base_rows: Sequence[Mapping[str, Any]] | None = None,
        *,
        cand_dataset_version: str | None = None,
        base_dataset_version: str | None = None,
    ) -> dict[str, Any]:
        """Stream dataset eval stubs for comparison summary without loading case bodies."""
        c_sources, c_exp, c_missing = self._resolve_eval_cases_sources(cand_rows or ())
        if base_rows is not None:
            b_sources, b_exp, b_missing = self._resolve_eval_cases_sources(base_rows)
        else:
            b_sources, b_exp, b_missing = [], False, False

        paired: dict[str, Any] | None = None
        c_scan: dict[str, Any] = {
            "physical_lines": 0,
            "invalid_lines": 0,
            "lines_by_round": {},
        }
        b_scan: dict[str, Any] = {
            "physical_lines": 0,
            "invalid_lines": 0,
            "lines_by_round": {},
        }
        if not b_missing and not c_missing:
            if base_rows is None:
                if c_sources:
                    paired = pair_dataset_stubs_streaming(
                        lambda: self._iter_sources_stubs(
                            c_sources, keep_offsets=False, scan_stats=c_scan
                        ),
                        None,
                        collect_page=False,
                    )
            elif c_sources and b_sources:
                paired = pair_dataset_stubs_streaming(
                    lambda: self._iter_sources_stubs(
                        c_sources, keep_offsets=False, scan_stats=c_scan
                    ),
                    lambda: self._iter_sources_stubs(
                        b_sources, keep_offsets=False, scan_stats=b_scan
                    ),
                    cand_dataset_version=cand_dataset_version,
                    base_dataset_version=base_dataset_version,
                    collect_page=False,
                )

        return {
            "base_expected": b_exp,
            "base_file_missing": b_missing,
            "base_has_cases": bool(b_sources),
            "base_scan_stats": b_scan,
            "cand_expected": c_exp,
            "cand_file_missing": c_missing,
            "cand_has_cases": bool(c_sources),
            "cand_scan_stats": c_scan,
            "paired": paired,
        }

    def get_eval_cases(
        self,
        eval_id: str,
        *,
        eval_ids: Sequence[str] | None = None,
        baseline_eval_id: str | None = None,
        baseline_eval_ids: Sequence[str] | None = None,
        change: str = "all",
        round_filter: int | None = None,
        case_name: str | None = None,
        limit: int = 500,
        cursor: str | None = None,
    ) -> dict[str, Any] | None:
        if limit < 1 or limit > 2000:
            raise ValueError("'limit' must be between 1 and 2000")
        record = self.get_correctness_run(eval_id)
        if record is None:
            return None

        cand_id_list = list(dict.fromkeys(eval_ids)) if eval_ids else [eval_id]
        if eval_id not in cand_id_list:
            cand_id_list.insert(0, eval_id)
        cand_records: list[dict[str, Any]] = []
        for cid in cand_id_list:
            rec_i = record if cid == eval_id else self.get_correctness_run(cid)
            if rec_i is None:
                raise StoreNotFoundError(
                    f"候选评测记录不存在: {cid}",
                    code="eval_not_found",
                    field="eval_ids",
                )
            cand_records.append(rec_i)

        raw_base_ids: list[str] = []
        if baseline_eval_ids:
            raw_base_ids = [b for b in dict.fromkeys(baseline_eval_ids) if b]
        elif baseline_eval_id:
            raw_base_ids = [baseline_eval_id]
        # Avoid self-pairing when single eval_id matches baseline
        if raw_base_ids == cand_id_list:
            raw_base_ids = []

        base_records: list[dict[str, Any]] = []
        for bid in raw_base_ids:
            brec = self.get_correctness_run(bid)
            if brec is None:
                raise StoreNotFoundError(
                    f"基线评测记录不存在: {bid}",
                    code="eval_not_found",
                    field="baseline_eval_id",
                )
            base_records.append(brec)
        base_record = base_records[0] if base_records else None

        if record["eval_type"] == "dataset":
            c_sources, _, cand_missing_file = self._resolve_eval_cases_sources(
                cand_records
            )
            if base_records:
                b_sources, _, base_missing_file = self._resolve_eval_cases_sources(
                    base_records
                )
            else:
                b_sources, base_missing_file = None, False

            stream_res = pair_dataset_stubs_streaming(
                lambda: self._iter_sources_stubs(c_sources, keep_offsets=True),
                (
                    (lambda: self._iter_sources_stubs(b_sources, keep_offsets=True))
                    if b_sources is not None
                    else None
                ),
                cand_dataset_version=record.get("dataset_version"),
                base_dataset_version=(
                    base_record.get("dataset_version") if base_record else None
                ),
                round_filter=round_filter,
                collect_page=True,
                change=change,
                limit=limit,
                cursor=cursor,
            )
            single_side = (
                b_sources is None or stream_res.get("pairing_mode") == "unpaired"
            )
            page_rows = self._materialize_page_refs(
                stream_res["page_refs"],
                c_sources,
                b_sources,
                single_side=single_side,
            )
            record.update(
                {
                    "cases": page_rows,
                    "total": stream_res["total"],
                    "total_cases": stream_res["total_cases"],
                    "has_more": stream_res["has_more"],
                    "next_cursor": stream_res["next_cursor"],
                    "counts": stream_res["counts"],
                    "pairing_mode": stream_res["pairing_mode"],
                    "pairing_warning": stream_res["pairing_warning"],
                    "available_rounds": stream_res["available_rounds"],
                    "change": stream_res["change"],
                }
            )
            record["baseline_eval_id"] = base_record["eval_id"] if base_record else None
            record["candidate_eval_ids"] = cand_id_list
            record["baseline_eval_ids"] = [b["eval_id"] for b in base_records]
            record["cases_file_missing"] = cand_missing_file or base_missing_file
            if record["cases_file_missing"] and not record.get("pairing_warning"):
                record["pairing_warning"] = (
                    "声明的逐题明细文件缺失，无法完整读取所有样本"
                )
            return record

        all_cases = self.load_all_eval_cases(eval_id)

        if record["eval_type"] == "logits":
            # Support both single-case (positions list) and multi-case suite (cases list)
            suite_cases = (record.get("summary") or {}).get("cases")
            if isinstance(suite_cases, list) and suite_cases and not all_cases:
                all_cases = suite_cases
            if (
                case_name
                and all_cases
                and isinstance(all_cases[0], Mapping)
                and "case_name" in all_cases[0]
            ):
                selected_case = next(
                    (c for c in all_cases if str(c.get("case_name")) == case_name),
                    None,
                )
                if selected_case is not None and isinstance(
                    selected_case.get("positions"), list
                ):
                    items = list(selected_case["positions"])
                    record["selected_case"] = {
                        k: v for k, v in selected_case.items() if k != "positions"
                    }
                else:
                    items = []
            else:
                items = list(all_cases)

            offset = 0
            if cursor is not None:
                decoded = decode_cursor(cursor)
                if not isinstance(decoded, Mapping) or not isinstance(
                    decoded.get("offset"), int
                ):
                    raise ValueError("invalid cases pagination cursor")
                offset = max(0, decoded["offset"])
            total = len(items)
            page = items[offset : offset + limit]
            next_offset = offset + len(page)
            has_more = next_offset < total
            record["cases"] = page
            record["total"] = total
            record["total_cases"] = total
            record["has_more"] = has_more
            record["next_cursor"] = (
                encode_cursor({"offset": next_offset}) if has_more else None
            )
            if isinstance(suite_cases, list):
                record["case_names"] = [
                    str(c.get("case_name") or f"case_{i}")
                    for i, c in enumerate(suite_cases)
                    if isinstance(c, Mapping)
                ]
            return record

        # hidden_states or badcase or other eval types
        if record["eval_type"] == "badcase":
            offset = 0
            if cursor is not None:
                decoded = decode_cursor(cursor)
                if not isinstance(decoded, Mapping) or not isinstance(
                    decoded.get("offset"), int
                ):
                    raise ValueError("invalid cases pagination cursor")
                offset = max(0, decoded["offset"])
            items = list(all_cases)
            if change == "failed":
                items = [c for c in items if c.get("passed") is False]
            elif change == "passed":
                items = [c for c in items if c.get("passed") is True]
            total = len(items)
            page = items[offset : offset + limit]
            next_offset = offset + len(page)
            has_more = next_offset < total
            record["cases"] = page
            record["total"] = total
            record["total_cases"] = total
            record["has_more"] = has_more
            record["next_cursor"] = (
                encode_cursor({"offset": next_offset}) if has_more else None
            )
            return record

        record["cases"] = all_cases[:limit]
        record["total"] = len(all_cases)
        record["total_cases"] = len(all_cases)
        record["has_more"] = len(all_cases) > limit
        record["next_cursor"] = (
            encode_cursor({"offset": limit}) if len(all_cases) > limit else None
        )
        return record

    # ------------------------------------------------------------------
    # Multi-Session Comparison
    # ------------------------------------------------------------------
    def compare_sessions(
        self,
        session_ids: Sequence[str],
        *,
        baseline_job_id: str | None = None,
        candidate_job_id: str | None = None,
        workload: str | None = None,
        workload_q: str | None = None,
        stat: str = "p95",
        rules: Mapping[str, float] | None = None,
        view: str = "full",
        allow_different_repeat: bool = False,
    ) -> dict[str, Any]:
        if not session_ids:
            raise ValueError("'sessions' query parameter is required")
        if len(session_ids) > 2:
            raise ValueError("at most 2 session IDs (baseline,candidate) are supported")

        details: list[dict[str, Any]] = []
        for idx, sid in enumerate(session_ids):
            detail = self.get_session_detail(sid)
            if detail is None:
                role = "基线" if idx == 0 else "候选"
                raise StoreNotFoundError(
                    f"{role}会话不存在: {sid}",
                    code="session_not_found",
                    field=f"sessions[{idx}]",
                )
            details.append(detail)

        base = details[0]
        cand = details[1] if len(details) >= 2 else details[0]

        if baseline_job_id:
            bjob = self.get_job(baseline_job_id, include_logs=False)
            if bjob is None:
                raise StoreNotFoundError(
                    f"基线任务不存在: {baseline_job_id}",
                    code="job_not_found",
                    field="baseline_job_id",
                )
            if bjob["session_id"] != base["session_id"]:
                raise ValueError(
                    f"baseline_job_id {baseline_job_id!r} 不属于基线会话 {base['session_id']!r}"
                )
        if candidate_job_id:
            cjob = self.get_job(candidate_job_id, include_logs=False)
            if cjob is None:
                raise StoreNotFoundError(
                    f"候选任务不存在: {candidate_job_id}",
                    code="job_not_found",
                    field="candidate_job_id",
                )
            if cjob["session_id"] != cand["session_id"]:
                raise ValueError(
                    f"candidate_job_id {candidate_job_id!r} 不属于候选会话 {cand['session_id']!r}"
                )

        summary = compare_sessions_summary(
            base,
            cand,
            baseline_job_id=baseline_job_id,
            candidate_job_id=candidate_job_id,
            workload_filter=workload,
            workload_q=workload_q,
            stat=stat,
            rules=rules,
            cases_loader=self.load_all_eval_cases,
            dataset_pair_summarizer=self.summarize_dataset_eval_pair,
            allow_different_repeat=allow_different_repeat,
        )

        if view == "summary":
            return summary

        # Full / default response keeps backward-compatible top-level `sessions` & `config_diffs`
        # AND includes all unified summary fields so UI & Agent use the exact same truth.
        return {
            **summary,
            "sessions": details,
        }

    # ------------------------------------------------------------------
    # Badcase Regression Suites (A01)
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_badcase_suite_payload(
        *,
        cases: Sequence[Mapping[str, Any]] | None = None,
        badcase_yaml: str | None = None,
        required_priorities: Sequence[str] | None = None,
        required_case_ids: Sequence[str] | None = None,
    ) -> tuple[list[dict[str, Any]], list[str], list[str]]:
        import yaml

        from ai_infra_bench.badcase.schema import (
            BadcaseConfigError,
            redact_case_for_export,
            validate_badcase_spec,
        )
        from ai_infra_bench.monitor.suite_config import (
            JobValidationError,
            assert_no_custom_checker,
        )

        raw_doc: dict[str, Any] = {}
        if badcase_yaml not in (None, ""):
            if not isinstance(badcase_yaml, str):
                raise JobValidationError(
                    "badcase_yaml 必须是字符串",
                    code="invalid_param",
                    field="badcase_yaml",
                )
            try:
                loaded = yaml.safe_load(badcase_yaml)
            except yaml.YAMLError as exc:
                raise JobValidationError(
                    f"badcase_yaml 解析失败: {exc}",
                    code="invalid_yaml",
                    field="badcase_yaml",
                ) from exc
            if not isinstance(loaded, Mapping):
                raise JobValidationError(
                    "badcase_yaml 根节点必须是映射",
                    code="invalid_param",
                    field="badcase_yaml",
                )
            assert_no_custom_checker(loaded, prefix="badcase_yaml")
            raw_doc = dict(loaded)
        else:
            raw_doc = {
                "version": 1,
                "cases": [dict(c) for c in (cases or [])],
            }
            if required_priorities is not None:
                raw_doc["required_priorities"] = list(required_priorities)
            if required_case_ids is not None:
                raw_doc["required_case_ids"] = list(required_case_ids)

        if not raw_doc.get("cases"):
            raise JobValidationError(
                "badcase 回归集至少需要包含 1 个用例",
                code="missing_field",
                field="cases",
            )
        assert_no_custom_checker(raw_doc, prefix="badcase")

        # Deduplicate by case_id (later entry updates earlier) before strict schema validation
        dedup_map: dict[str, dict[str, Any]] = {}
        passthrough_invalid: list[dict[str, Any]] = []
        for item in raw_doc.get("cases") or []:
            if not isinstance(item, Mapping):
                raise JobValidationError(
                    "cases 中的每一项必须是对象",
                    code="invalid_param",
                    field="cases",
                )
            redacted = redact_case_for_export(item)
            cid = str(redacted.get("case_id") or "").strip()
            if cid:
                dedup_map[cid] = redacted
            else:
                passthrough_invalid.append(redacted)
        raw_doc["cases"] = [*dedup_map.values(), *passthrough_invalid]

        try:
            spec = validate_badcase_spec(
                raw_doc,
                required_priorities=(
                    list(required_priorities)
                    if required_priorities is not None
                    else raw_doc.get("required_priorities")
                ),
                required_case_ids=(
                    list(required_case_ids)
                    if required_case_ids is not None
                    else raw_doc.get("required_case_ids")
                ),
            )
        except BadcaseConfigError as exc:
            raise JobValidationError(
                f"badcase 配置非法: {exc}",
                code="invalid_param",
                field="cases",
            ) from exc

        cleaned_cases = [redact_case_for_export(c) for c in raw_doc["cases"]]
        return (
            cleaned_cases,
            list(spec.required_priorities),
            list(spec.required_case_ids),
        )

    @staticmethod
    def _deserialize_badcase_suite(row: sqlite3.Row) -> dict[str, Any]:
        cases = _json_loads(row["cases_json"], [])
        req_prios = _json_loads(row["required_priorities_json"], ["P0"])
        req_ids = _json_loads(row["required_case_ids_json"], [])
        return {
            "suite_id": row["suite_id"],
            "name": row["name"],
            "description": row["description"],
            "required_priorities": req_prios,
            "required_case_ids": req_ids,
            "cases_count": len(cases),
            "cases": cases,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_badcase_suites(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM badcase_suites ORDER BY updated_at DESC, name ASC"
            ).fetchall()
            return [self._deserialize_badcase_suite(r) for r in rows]

    def get_badcase_suite(self, suite_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM badcase_suites WHERE suite_id=?", (suite_id,)
            ).fetchone()
            if row is None:
                return None
            return self._deserialize_badcase_suite(row)

    def create_badcase_suite(
        self,
        *,
        name: str,
        description: str = "",
        cases: Sequence[Mapping[str, Any]] | None = None,
        badcase_yaml: str | None = None,
        required_priorities: Sequence[str] | None = None,
        required_case_ids: Sequence[str] | None = None,
        suite_id: str | None = None,
    ) -> dict[str, Any]:
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("回归集 name 不能为空")
        cleaned_cases, req_prios, req_ids = self._normalize_badcase_suite_payload(
            cases=cases,
            badcase_yaml=badcase_yaml,
            required_priorities=required_priorities,
            required_case_ids=required_case_ids,
        )
        sid = str(suite_id).strip() if suite_id else _new_id("bcs")
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO badcase_suites ("
                "suite_id, name, description, required_priorities_json, "
                "required_case_ids_json, cases_json, created_at, updated_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    sid,
                    clean_name,
                    str(description or ""),
                    _json_dumps(req_prios),
                    _json_dumps(req_ids),
                    _json_dumps(cleaned_cases),
                    now,
                    now,
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM badcase_suites WHERE suite_id=?", (sid,)
            ).fetchone()
            return self._deserialize_badcase_suite(row)

    def update_badcase_suite(
        self,
        suite_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        cases: Sequence[Mapping[str, Any]] | None = None,
        badcase_yaml: str | None = None,
        required_priorities: Sequence[str] | None = None,
        required_case_ids: Sequence[str] | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            existing = self.get_badcase_suite(suite_id)
            if existing is None:
                return None
            new_name = str(name).strip() if name is not None else existing["name"]
            if not new_name:
                raise ValueError("回归集 name 不能为空")
            new_desc = (
                str(description) if description is not None else existing["description"]
            )
            if cases is not None or badcase_yaml not in (None, ""):
                cleaned_cases, req_prios, req_ids = (
                    self._normalize_badcase_suite_payload(
                        cases=cases,
                        badcase_yaml=badcase_yaml,
                        required_priorities=(
                            required_priorities
                            if required_priorities is not None
                            else existing["required_priorities"]
                        ),
                        required_case_ids=(
                            required_case_ids
                            if required_case_ids is not None
                            else existing["required_case_ids"]
                        ),
                    )
                )
            else:
                cleaned_cases = existing["cases"]
                req_prios = (
                    list(required_priorities)
                    if required_priorities is not None
                    else existing["required_priorities"]
                )
                req_ids = (
                    list(required_case_ids)
                    if required_case_ids is not None
                    else existing["required_case_ids"]
                )
            now = time.time()
            self._conn.execute(
                "UPDATE badcase_suites SET name=?, description=?, "
                "required_priorities_json=?, required_case_ids_json=?, "
                "cases_json=?, updated_at=? WHERE suite_id=?",
                (
                    new_name,
                    new_desc,
                    _json_dumps(req_prios),
                    _json_dumps(req_ids),
                    _json_dumps(cleaned_cases),
                    now,
                    suite_id,
                ),
            )
            self._conn.commit()
            return self.get_badcase_suite(suite_id)

    def add_cases_to_badcase_suite(
        self, suite_id: str, new_cases: Sequence[Mapping[str, Any]]
    ) -> tuple[dict[str, Any], list[str], list[str]]:
        if not new_cases:
            raise ValueError("new_cases 不能为空")
        with self._lock:
            existing = self.get_badcase_suite(suite_id)
            if existing is None:
                raise StoreNotFoundError(
                    f"回归集不存在: {suite_id}",
                    code="badcase_suite_not_found",
                    field="suite_id",
                )
            existing_ids = {str(c.get("case_id")) for c in existing["cases"]}
            added_ids: list[str] = []
            updated_ids: list[str] = []
            for item in new_cases:
                if isinstance(item, Mapping):
                    cid = str(item.get("case_id") or "").strip()
                    if cid:
                        if cid in existing_ids:
                            if cid not in updated_ids:
                                updated_ids.append(cid)
                        else:
                            if cid not in added_ids:
                                added_ids.append(cid)
            merged = [*existing["cases"], *new_cases]
            updated = self.update_badcase_suite(suite_id, cases=merged)
            assert updated is not None
            return updated, added_ids, updated_ids

    def delete_badcase_suite(self, suite_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM badcase_suites WHERE suite_id=?", (suite_id,)
            )
            self._conn.commit()
            return cur.rowcount > 0

    def export_badcase_suite_yaml(self, suite_id: str) -> str | None:
        import yaml

        from ai_infra_bench.badcase.schema import redact_case_for_export

        suite = self.get_badcase_suite(suite_id)
        if suite is None:
            return None
        doc: dict[str, Any] = {
            "version": 1,
            "required_priorities": list(suite.get("required_priorities") or ["P0"]),
            "cases": [redact_case_for_export(c) for c in suite.get("cases") or []],
        }
        if suite.get("required_case_ids"):
            doc["required_case_ids"] = list(suite["required_case_ids"])
        return yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)

    def build_badcase_draft_from_case(
        self,
        *,
        eval_id: str | None = None,
        case_id: str | None = None,
        raw_case: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build an editable, secret-redacted badcase draft from a stored or inline sample.

        Never automatically marks a baseline answer as expected ground truth.
        """
        from ai_infra_bench.badcase.schema import redact_case_for_export

        source_row: dict[str, Any] = dict(raw_case or {})
        eval_record: dict[str, Any] | None = None
        if eval_id:
            eval_record = self.get_correctness_run(eval_id)
            if eval_record is None:
                raise StoreNotFoundError(
                    f"评测记录不存在: {eval_id}",
                    code="eval_not_found",
                    field="eval_id",
                )
            if case_id and not source_row:
                for row in self.load_all_eval_cases(eval_id):
                    row_cid = str(
                        row.get("case_id")
                        or row.get("question_id")
                        or row.get("index")
                        or ""
                    )
                    if row_cid == str(case_id):
                        source_row = dict(row)
                        break

        cid_seed = (
            case_id
            or source_row.get("case_id")
            or source_row.get("question_id")
            or (
                f"sample-{source_row['index']}"
                if source_row.get("index") is not None
                else "case-01"
            )
        )
        safe_cid = (
            "".join(
                ch if (ch.isalnum() or ch in {"-", "_", "."}) else "-"
                for ch in str(cid_seed)
            ).strip("-")
            or "case-01"
        )

        payload: dict[str, Any] | None = None
        if isinstance(source_row.get("payload"), Mapping):
            payload = redact_secrets(dict(source_row["payload"]))
        else:
            req_msgs = source_row.get("messages")
            req_prompt = source_row.get("prompt") or source_row.get("question")
            if isinstance(req_msgs, list) and req_msgs:
                payload = {"messages": redact_secrets(req_msgs)}
            elif isinstance(req_prompt, str) and req_prompt.strip():
                payload = {"messages": [{"role": "user", "content": req_prompt}]}
            if payload is not None and source_row.get("temperature") is not None:
                payload["temperature"] = source_row["temperature"]
            elif payload is not None:
                payload["temperature"] = 0

        missing_request_body = payload is None
        baseline_output_preview = (
            source_row.get("baseline_prediction")
            or source_row.get("baseline_output")
            or source_row.get("prediction")
            or source_row.get("response_text")
        )
        gold_ref = source_row.get("gold") or source_row.get("reference")
        assertions: dict[str, Any] = {"non_empty": True, "no_repetition": True}
        if isinstance(gold_ref, str) and gold_ref.strip():
            assertions["exact"] = gold_ref.strip()

        draft_case: dict[str, Any] = {
            "case_id": safe_cid,
            "priority": "P0",
            "tags": ["from-studio"],
            "payload": (
                payload
                if payload is not None
                else {"messages": [{"role": "user", "content": ""}]}
            ),
            "assert": assertions,
        }
        redacted_case = redact_case_for_export(draft_case)
        return sanitize_json_value(
            {
                "draft": redacted_case,
                "missing_request_body": missing_request_body,
                "missing_request_warning": (
                    "该历史样本缺少完整请求正文，请手动补充 payload 或关联原始用例 YAML。"
                    if missing_request_body
                    else None
                ),
                "baseline_output_preview": (
                    str(baseline_output_preview)[:500]
                    if baseline_output_preview is not None
                    else None
                ),
                "auto_ground_truth_applied": False,
                "notice": (
                    "基线输出仅供参考，未自动设为预期正确答案；"
                    + (
                        "已提取参考标准答案到 assert.exact，请保存前复核。"
                        if isinstance(gold_ref, str) and gold_ref.strip()
                        else "请确认或补充 assert 断言规则后再保存到回归集。"
                    )
                ),
                "source_eval_id": eval_id,
                "source_suite_name": (
                    eval_record.get("suite_name") if eval_record else None
                ),
            }
        )
