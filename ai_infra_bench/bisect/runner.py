"""Core bisect execution engine for automated regression localization (A10)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ai_infra_bench.monitor.sanitize import (
    redact_log_text,
    redact_secrets,
    sanitize_json_value,
)
from ai_infra_bench.utils.req import sanitize_url

BISECT_SCHEMA_VERSION = 1

RULE_NAMES: Tuple[str, ...] = (
    "max_throughput_drop_pct",
    "max_goodput_drop_pct",
    "max_ttft_increase_pct",
    "max_tpot_increase_pct",
    "max_latency_increase_pct",
    "max_failure_rate_increase_pp",
    "max_accuracy_drop_pp",
)

_DECISIVE_OUTCOMES = frozenset({"pass", "fail"})
_VERIFY_MODES = frozenset({"monotonic", "prefix", "auto"})


class BisectConfigError(ValueError):
    """Raised when bisect configuration or preflight validation fails."""


@dataclass
class VersionTarget:
    """Normalized specification for one ordered version candidate."""

    index: int
    version_id: str
    label: str
    kind: str  # "offline_result" | "live_url" | "local_cmd" | "git_commit" | "missing"
    result_path: str | List[str] | None = None
    base_url: str | None = None
    prepare_cmd: List[str] | None = None
    service_cmd: List[str] | None = None
    health_url: str | None = None
    port: int | None = None
    cwd: str | None = None
    env: Dict[str, str] = field(default_factory=dict)
    commit_sha: str | None = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def digest_payload(self) -> Dict[str, Any]:
        """Return deterministic, secret-free dictionary for digest computation."""
        return {
            "index": self.index,
            "id": self.version_id,
            "label": self.label,
            "kind": self.kind,
            "result_path": self.result_path,
            "base_url": self.base_url,
            "prepare_cmd": self.prepare_cmd,
            "service_cmd": self.service_cmd,
            "health_url": self.health_url,
            "port": self.port,
            "cwd": self.cwd,
            "env_keys": sorted(self.env.keys()),
            "commit_sha": self.commit_sha,
            "metadata": redact_secrets(self.metadata),
        }


@dataclass
class BisectConfig:
    """Validated runtime configuration for ``run_bisect``."""

    manifest_path: Path | None = None
    repo: Path | None = None
    good_ref: str | None = None
    bad_ref: str | None = None
    prepare_script: Path | None = None
    first_parent: bool = True
    suite_path: Path | None = None
    baseline_result: str | None = None
    baseline_url: str | None = None
    model: str | None = None
    api_key: str = "JustKeepMe"
    results_dir: Path = Path("results")
    seed: int | None = None
    repeats: int = 1
    max_probes: int | None = None
    budget_seconds: float | None = None
    startup_timeout: float = 120.0
    workdir: Path | None = None
    checkpoint_path: Path | None = None
    resume: bool = False
    verify_mode: str = "auto"
    rules: Dict[str, float] = field(default_factory=dict)
    require_case_ids: List[str] = field(default_factory=list)
    logits_tolerances: Dict[str, float] = field(default_factory=dict)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_canonical(obj: Any) -> str:
    raw = json.dumps(
        sanitize_json_value(obj),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _normalize_cmd(raw: Any, field_name: str) -> List[str] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        parts = shlex.split(raw)
    elif isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        parts = [str(x) for x in raw]
    else:
        raise BisectConfigError(f"{field_name} must be a command list or string")
    if not parts:
        raise BisectConfigError(f"{field_name} must not be empty")
    return parts


def _resolve_manifest_path(raw: str, base_dir: Path) -> str:
    p = Path(raw).expanduser()
    if p.is_absolute():
        return str(p.resolve())
    return str((base_dir / p).resolve())


def _run_git(
    repo: Path, args: Sequence[str], *, check: bool = True
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
    )
    if check and proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()
        raise BisectConfigError(f"git {' '.join(args)} failed: {msg}")
    return proc


def _resolve_git_targets(
    repo: Path,
    good_ref: str,
    bad_ref: str,
    prepare_script: Path,
    *,
    first_parent: bool,
) -> Tuple[List[VersionTarget], Dict[str, Any]]:
    if not repo.exists():
        raise BisectConfigError(f"git repository does not exist: {repo}")
    _run_git(repo, ["rev-parse", "--git-dir"])

    if not prepare_script.is_file():
        raise BisectConfigError(f"prepare script not found: {prepare_script}")

    good_sha = _run_git(
        repo, ["rev-parse", "--verify", f"{good_ref}^{{commit}}"]
    ).stdout.strip()
    bad_sha = _run_git(
        repo, ["rev-parse", "--verify", f"{bad_ref}^{{commit}}"]
    ).stdout.strip()

    if good_sha == bad_sha:
        raise BisectConfigError(
            f"good and bad refs resolve to the same commit ({good_sha[:12]})"
        )

    is_anc = _run_git(
        repo, ["merge-base", "--is-ancestor", good_sha, bad_sha], check=False
    )
    if is_anc.returncode != 0:
        raise BisectConfigError(
            f"good commit {good_sha[:12]} is not an ancestor of bad commit {bad_sha[:12]}"
        )

    rev_args = ["rev-list"]
    if first_parent:
        rev_args.append("--first-parent")
    rev_args.extend(["--reverse", f"{good_sha}..{bad_sha}"])
    raw_lines = _run_git(repo, rev_args).stdout.splitlines()
    commits = [good_sha] + [line.strip() for line in raw_lines if line.strip()]

    if len(commits) < 2 or commits[-1] != bad_sha:
        mode_label = "--first-parent" if first_parent else "full ancestry"
        raise BisectConfigError(
            f"commit range {good_sha[:12]}..{bad_sha[:12]} under {mode_label} "
            "did not produce an ordered path ending at bad commit; check merge history or --no-first-parent"
        )

    targets: List[VersionTarget] = []
    for idx, sha in enumerate(commits):
        short_sha = sha[:12]
        targets.append(
            VersionTarget(
                index=idx,
                version_id=sha,
                label=short_sha,
                kind="git_commit",
                commit_sha=sha,
                metadata={"short_sha": short_sha},
            )
        )

    git_meta = {
        "repo": str(repo.resolve()),
        "good_ref": good_ref,
        "bad_ref": bad_ref,
        "good_sha": good_sha,
        "bad_sha": bad_sha,
        "first_parent": bool(first_parent),
        "history_mode": "first_parent" if first_parent else "full_ancestry",
        "prepare_script": str(prepare_script.resolve()),
        "commits": commits,
    }
    return targets, git_meta


def _load_manifest(
    manifest_path: Path,
) -> Tuple[List[VersionTarget], Dict[str, Any]]:
    import yaml

    resolved = manifest_path.expanduser().resolve()
    if not resolved.is_file():
        raise BisectConfigError(f"manifest file not found: {resolved}")
    try:
        doc = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise BisectConfigError(f"{resolved}: invalid YAML ({exc})") from exc

    if not isinstance(doc, Mapping):
        raise BisectConfigError(f"{resolved}: manifest root must be a YAML mapping")

    base_dir = resolved.parent
    raw_versions = doc.get("versions")
    if not isinstance(raw_versions, list) or len(raw_versions) < 2:
        raise BisectConfigError(
            f"{resolved}: 'versions' must be an ordered list with at least 2 versions"
        )

    seen_ids: set[str] = set()
    targets: List[VersionTarget] = []
    for idx, entry in enumerate(raw_versions):
        if not isinstance(entry, Mapping):
            raise BisectConfigError(f"{resolved}: versions[{idx}] must be a mapping")
        raw_id = (
            entry.get("id")
            or entry.get("version")
            or entry.get("name")
            or entry.get("label")
        )
        if raw_id is None or not str(raw_id).strip():
            raise BisectConfigError(
                f"{resolved}: versions[{idx}] must specify a non-empty 'id' (or 'version'/'name')"
            )
        vid = str(raw_id).strip()
        if vid in seen_ids:
            raise BisectConfigError(
                f"{resolved}: duplicate version id {vid!r} at versions[{idx}]"
            )
        seen_ids.add(vid)
        label = str(entry.get("label") or vid)

        raw_res_path = entry.get("result_path")
        raw_res_paths = entry.get("result_paths")
        raw_base_url = entry.get("base_url")
        raw_prepare = entry.get("prepare_cmd")
        raw_service = entry.get("service_cmd")
        is_missing = bool(entry.get("missing"))

        if is_missing:
            kind = "missing"
            res_path: str | List[str] | None = None
        elif raw_res_path is not None or raw_res_paths is not None:
            kind = "offline_result"
            if raw_res_paths is not None:
                if not isinstance(raw_res_paths, list) or not raw_res_paths:
                    raise BisectConfigError(
                        f"{resolved}: versions[{idx}].result_paths must be a non-empty list"
                    )
                res_path = [
                    _resolve_manifest_path(str(p), base_dir) for p in raw_res_paths
                ]
            else:
                res_path = _resolve_manifest_path(str(raw_res_path), base_dir)
        elif raw_base_url is not None:
            kind = "live_url"
            res_path = None
        elif raw_service is not None:
            kind = "local_cmd"
            res_path = None
        else:
            raise BisectConfigError(
                f"{resolved}: versions[{idx}] ({vid}) must define result_path, base_url, service_cmd, or missing: true"
            )

        base_url = sanitize_url(str(raw_base_url)) if raw_base_url else None
        prep_cmd = _normalize_cmd(raw_prepare, f"versions[{idx}].prepare_cmd")
        svc_cmd = _normalize_cmd(raw_service, f"versions[{idx}].service_cmd")
        health_url = (
            str(entry["health_url"]) if entry.get("health_url") is not None else None
        )
        raw_port = entry.get("port")
        port: int | None = None
        if raw_port is not None:
            if (
                isinstance(raw_port, bool)
                or not isinstance(raw_port, int)
                or raw_port <= 0
            ):
                raise BisectConfigError(
                    f"{resolved}: versions[{idx}].port must be a positive integer"
                )
            port = raw_port

        cwd = (
            _resolve_manifest_path(str(entry["cwd"]), base_dir)
            if entry.get("cwd") is not None
            else str(base_dir)
        )
        raw_env = entry.get("env") or {}
        if not isinstance(raw_env, Mapping):
            raise BisectConfigError(
                f"{resolved}: versions[{idx}].env must be a mapping"
            )
        env = {str(k): str(v) for k, v in raw_env.items()}
        raw_meta = entry.get("metadata") or {}
        metadata = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}

        targets.append(
            VersionTarget(
                index=idx,
                version_id=vid,
                label=label,
                kind=kind,
                result_path=res_path,
                base_url=base_url,
                prepare_cmd=prep_cmd,
                service_cmd=svc_cmd,
                health_url=health_url,
                port=port,
                cwd=cwd,
                env=env,
                metadata=metadata,
            )
        )

    defaults: Dict[str, Any] = {"base_dir": base_dir}
    for key in (
        "suite",
        "baseline_result",
        "baseline_url",
        "seed",
        "repeats",
        "verify_mode",
        "startup_timeout",
        "rules",
        "model",
    ):
        if key in doc and doc[key] is not None:
            defaults[key] = doc[key]
    return targets, defaults


def _merge_rules(
    cli_rules: Mapping[str, float | None],
    cli_require_ids: Sequence[str],
    manifest_rules: Mapping[str, Any] | None,
) -> Tuple[Dict[str, float], List[str]]:
    merged: Dict[str, float] = {}
    req_ids: List[str] = []

    if isinstance(manifest_rules, Mapping):
        for name in RULE_NAMES:
            if name in manifest_rules and manifest_rules[name] is not None:
                val = float(manifest_rules[name])
                if not math.isfinite(val) or val < 0:
                    raise BisectConfigError(f"manifest rules.{name} must be >= 0")
                merged[name] = val
        if (
            "max_e2e_increase_pct" in manifest_rules
            and manifest_rules["max_e2e_increase_pct"] is not None
            and "max_latency_increase_pct" not in merged
        ):
            val = float(manifest_rules["max_e2e_increase_pct"])
            if not math.isfinite(val) or val < 0:
                raise BisectConfigError(
                    "manifest rules.max_e2e_increase_pct must be >= 0"
                )
            merged["max_latency_increase_pct"] = val
        raw_req = manifest_rules.get("require_case_id") or manifest_rules.get(
            "require_case_ids"
        )
        if isinstance(raw_req, str):
            req_ids.extend([p.strip() for p in raw_req.split(",") if p.strip()])
        elif isinstance(raw_req, Sequence):
            for item in raw_req:
                s = str(item).strip()
                if s:
                    req_ids.append(s)

    for name in RULE_NAMES:
        val_cli = cli_rules.get(name)
        if val_cli is not None:
            val_f = float(val_cli)
            if not math.isfinite(val_f) or val_f < 0:
                raise BisectConfigError(f"rule {name} must be finite and >= 0")
            merged[name] = val_f

    for item in cli_require_ids:
        for part in str(item).split(","):
            cleaned = part.strip()
            if cleaned:
                req_ids.append(cleaned)

    dedup_req = list(dict.fromkeys(req_ids))
    return merged, dedup_req


def _override_suite_seed(suite_cfg: Any, seed: int) -> None:
    suite_cfg.seed = int(seed)
    for wl in (
        *suite_cfg.performance,
        *suite_cfg.correctness_datasets,
        *suite_cfg.correctness_logits,
        *suite_cfg.correctness_specialty,
    ):
        wl.seed = int(seed)


def _compute_digests(
    *,
    targets: Sequence[VersionTarget],
    git_meta: Mapping[str, Any] | None,
    suite_path: Path | None,
    suite_cfg: Any | None,
    baseline_result: str | None,
    baseline_url: str | None,
    repeats: int,
    verify_mode: str,
    seed: int | None,
    model: str | None,
    rules: Mapping[str, float],
    require_case_ids: Sequence[str],
    logits_tolerances: Mapping[str, float],
) -> Dict[str, str]:
    versions_payload: Dict[str, Any] = {
        "targets": [t.digest_payload() for t in targets],
    }
    if git_meta is not None:
        versions_payload["git"] = dict(git_meta)
    versions_digest = _sha256_canonical(versions_payload)

    if suite_path is not None and suite_path.is_file():
        suite_bytes = suite_path.read_bytes()
        suite_file_hash = hashlib.sha256(suite_bytes).hexdigest()
        suite_payload = {
            "suite_file_sha256": suite_file_hash,
            "seed_override": seed,
            "model_override": model,
        }
    else:
        suite_payload = {"suite": None, "seed_override": seed, "model_override": model}
    suite_digest = _sha256_canonical(suite_payload)

    baseline_sig: Dict[str, Any] = {
        "baseline_result": (
            str(Path(baseline_result).resolve())
            if baseline_result and Path(baseline_result).exists()
            else baseline_result
        ),
        "baseline_url": baseline_url,
    }
    if baseline_result and Path(baseline_result).is_file():
        baseline_sig["baseline_file_sha256"] = hashlib.sha256(
            Path(baseline_result).read_bytes()
        ).hexdigest()

    env_payload = {
        "baseline": baseline_sig,
        "repeats": int(repeats),
        "verify_mode": verify_mode,
        "seed": seed,
        "model": model,
        "python_major_minor": f"{sys.version_info.major}.{sys.version_info.minor}",
    }
    env_digest = _sha256_canonical(env_payload)

    rules_payload = {
        "rules": {k: float(v) for k, v in sorted(rules.items())},
        "require_case_ids": sorted(require_case_ids),
        "logits_tolerances": {
            k: float(v) for k, v in sorted(logits_tolerances.items())
        },
    }
    rules_digest = _sha256_canonical(rules_payload)

    return {
        "versions_digest": versions_digest,
        "suite_digest": suite_digest,
        "env_digest": env_digest,
        "rules_digest": rules_digest,
    }


def _evaluate_required_case_ids(
    comp: Mapping[str, Any],
    cand_records: Sequence[Mapping[str, Any]],
    require_case_ids: Sequence[str],
) -> Tuple[List[str], List[str]]:
    """Verify explicit ``--require-case-id`` entries across badcases, datasets, and logits."""
    if not require_case_ids:
        return [], []

    badcase_map: Dict[str, Mapping[str, Any]] = {}
    for bc in comp.get("badcases") or []:
        for case in bc.get("cases") or []:
            cid = str(case.get("case_id") or "")
            if cid:
                badcase_map[cid] = case

    ds_sample_map: Dict[str, Dict[str, Any]] = {}
    for rec in cand_records:
        if rec.get("kind") == "eval_dataset":
            for smp in rec.get("samples") or []:
                sid = str(smp.get("sample_id") or "")
                if sid:
                    ds_sample_map[sid] = dict(smp)

    logits_case_map: Dict[str, Mapping[str, Any]] = {}
    for lg in comp.get("eval_logits") or []:
        for case in lg.get("cases") or []:
            cname = str(case.get("case_name") or "")
            if cname:
                logits_case_map[cname] = case

    failed_rules: List[str] = []
    incomplete_reasons: List[str] = []

    for cid in require_case_ids:
        if cid in badcase_map:
            entry = badcase_map[cid]
            cand_passed = entry.get("candidate_passed")
            if cand_passed is False:
                failed_rules.append(f"require_case_id:{cid}")
            elif cand_passed is None:
                incomplete_reasons.append(
                    f"required case_id {cid!r} is unverifiable in badcases"
                )
        elif cid in ds_sample_map:
            smp = ds_sample_map[cid]
            if smp.get("is_failed") or smp.get("status") == "failed":
                incomplete_reasons.append(
                    f"required case_id {cid!r} errored during dataset evaluation"
                )
            elif not smp.get("is_right"):
                failed_rules.append(f"require_case_id:{cid}")
        elif cid in logits_case_map:
            entry = logits_case_map[cid]
            if entry.get("passed") is False:
                failed_rules.append(f"require_case_id:{cid}")
            elif entry.get("passed") is None:
                incomplete_reasons.append(
                    f"required case_id {cid!r} is unverifiable in logits"
                )
        else:
            incomplete_reasons.append(
                f"required case_id {cid!r} missing from candidate records"
            )

    return failed_rules, incomplete_reasons


def _compare_records_against_baseline(
    baseline_records: Sequence[Mapping[str, Any]],
    cand_records: Sequence[Mapping[str, Any]],
    *,
    baseline_label: str,
    candidate_label: str,
    rules: Mapping[str, float],
    require_case_ids: Sequence[str],
    logits_tolerances: Mapping[str, float],
) -> Dict[str, Any]:
    from ai_infra_bench.compare import compare

    comp = compare(
        baseline_records,
        cand_records,
        rules=dict(rules),
        logits_tolerances=dict(logits_tolerances) if logits_tolerances else None,
        baseline_label=baseline_label,
        candidate_label=candidate_label,
    )
    req_failed, req_incomplete = _evaluate_required_case_ids(
        comp, cand_records, require_case_ids
    )

    failed_rules = [
        str(r.get("rule"))
        for r in (comp.get("rule_results") or [])
        if r.get("passed") is False
    ]
    failed_rules.extend(req_failed)
    failed_rules = list(dict.fromkeys(failed_rules))

    incomplete_reasons = list(comp.get("incomparable_reasons") or [])
    incomplete_reasons.extend(req_incomplete)
    incomplete_reasons = list(dict.fromkeys(incomplete_reasons))

    comp_rc = int(comp.get("exit_code", 2))
    if comp_rc == 2 or req_incomplete:
        outcome = "incomplete"
        exit_code = 2
    elif comp_rc == 1 or req_failed:
        outcome = "fail"
        exit_code = 1
    else:
        outcome = "pass"
        exit_code = 0

    return {
        "outcome": outcome,
        "exit_code": exit_code,
        "failed_rules": failed_rules,
        "incomplete_reasons": incomplete_reasons,
        "compare_verdict": comp.get("verdict"),
        "compare_status": comp.get("status"),
    }


def _terminate_process_group(proc: subprocess.Popen[str]) -> Dict[str, Any]:
    """Safely terminate a child process group (SIGTERM -> wait -> SIGKILL)."""
    info: Dict[str, Any] = {
        "pid": proc.pid,
        "pgid": None,
        "process_terminated": False,
        "signal_sequence": [],
    }
    if proc.poll() is not None:
        info["process_terminated"] = True
        info["returncode"] = proc.returncode
        return info

    try:
        pgid = os.getpgid(proc.pid)
        info["pgid"] = pgid
    except OSError:
        pgid = None

    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGTERM)
        else:
            proc.terminate()
        info["signal_sequence"].append("SIGTERM")
    except OSError:
        pass

    try:
        proc.wait(timeout=3.0)
        info["process_terminated"] = True
        info["returncode"] = proc.returncode
        return info
    except subprocess.TimeoutExpired:
        pass

    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGKILL)
        else:
            proc.kill()
        info["signal_sequence"].append("SIGKILL")
    except OSError:
        pass

    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass
    info["process_terminated"] = proc.poll() is not None
    info["returncode"] = proc.returncode
    return info


def _probe_http_ready(url: str, timeout_s: float = 0.5) -> bool:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return 200 <= int(resp.status) < 300
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, ValueError):
        return False


def _wait_for_service_ready(
    proc: subprocess.Popen[str],
    *,
    base_url: str,
    health_url: str | None,
    startup_timeout: float,
    stop_requested: Callable[[], bool] | None = None,
) -> Tuple[bool, str, str | None]:
    """Poll health endpoints until ready, exited, cancelled, or timed out."""
    candidates = (
        [health_url]
        if health_url
        else [f"{base_url}/v1/models", f"{base_url}/health", f"{base_url}/version"]
    )
    deadline = time.monotonic() + max(0.1, float(startup_timeout))
    while True:
        if stop_requested and stop_requested():
            return False, "cancelled", "cancelled while waiting for service startup"
        rc = proc.poll()
        if rc is not None:
            return (
                False,
                "error",
                f"service process exited early with code {rc} before becoming ready",
            )
        for url in candidates:
            if _probe_http_ready(url, timeout_s=0.4):
                return True, "ok", None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return (
                False,
                "timeout",
                f"startup timeout after {startup_timeout:.2f}s waiting for {candidates[0]}",
            )
        time.sleep(min(0.05, remaining))


def _create_git_worktree(repo: Path, worktree_dir: Path, sha: str) -> None:
    worktree_dir.parent.mkdir(parents=True, exist_ok=True)
    _run_git(repo, ["worktree", "add", "--detach", str(worktree_dir), sha])


def _remove_git_worktree(repo: Path, worktree_dir: Path) -> Tuple[bool, str | None]:
    err_msg: str | None = None
    proc = _run_git(
        repo, ["worktree", "remove", "--force", str(worktree_dir)], check=False
    )
    if proc.returncode != 0 and worktree_dir.exists():
        err_msg = (proc.stderr or proc.stdout or "").strip()
        try:
            shutil.rmtree(worktree_dir)
        except OSError as exc:
            err_msg = f"{err_msg}; rmtree failed: {exc}"
    _run_git(repo, ["worktree", "prune"], check=False)
    removed = not worktree_dir.exists()
    return removed, None if removed else (err_msg or "worktree still exists")


def _run_suite_sync(
    suite_cfg: Any,
    *,
    base_url: str,
    label: str,
    output_dir: Path,
    api_key: str,
) -> int:
    from ai_infra_bench.suite import execute_suite

    return asyncio.run(
        execute_suite(
            suite_cfg,
            base_url=base_url,
            label=label,
            output_dir=output_dir,
            api_key=api_key,
            overwrite=True,
            probe_server=True,
        )
    )


def _write_checkpoint(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp_path.write_text(
        json.dumps(sanitize_json_value(dict(payload)), ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def _load_checkpoint(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise BisectConfigError(f"checkpoint file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BisectConfigError(f"failed to read checkpoint {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise BisectConfigError(f"invalid checkpoint format in {path}")
    return data


def _find_non_monotonic_pair(
    outcomes: Mapping[int, Mapping[str, Any]],
) -> Tuple[int, int] | None:
    """Return ``(fail_idx, pass_idx)`` with ``fail_idx < pass_idx`` if observed."""
    decisive_fails = sorted(
        idx for idx, rec in outcomes.items() if rec.get("outcome") == "fail"
    )
    decisive_passes = sorted(
        idx for idx, rec in outcomes.items() if rec.get("outcome") == "pass"
    )
    for f_idx in decisive_fails:
        for p_idx in decisive_passes:
            if f_idx < p_idx:
                return f_idx, p_idx
    return None


def _compute_bounds_and_candidate_range(
    *,
    num_versions: int,
    outcomes: Mapping[int, Mapping[str, Any]],
    targets: Sequence[VersionTarget],
    non_monotonic_detected: bool,
    verify_mode: str,
) -> Dict[str, Any]:
    """Compute last_known_good, first_confirmed_bad, remaining interval, and isolation status."""
    decisive_fails = sorted(
        idx for idx, rec in outcomes.items() if rec.get("outcome") == "fail"
    )
    first_bad_idx = decisive_fails[0] if decisive_fails else None

    # Compute contiguous passing prefix from 0 up to first_bad_idx (or end).
    contig_good_idx: int | None = None
    if outcomes.get(0, {}).get("outcome") == "pass":
        contig_good_idx = 0
        limit = first_bad_idx if first_bad_idx is not None else num_versions
        for i in range(1, limit):
            if outcomes.get(i, {}).get("outcome") == "pass":
                contig_good_idx = i
            else:
                break

    # Under monotonic binary search (without full prefix verification), the highest
    # passing index below first_bad_idx serves as last_known_good.
    if verify_mode == "monotonic" or (
        verify_mode == "auto" and not non_monotonic_detected
    ):
        passes_before_bad = [
            idx
            for idx, rec in outcomes.items()
            if rec.get("outcome") == "pass"
            and (first_bad_idx is None or idx < first_bad_idx)
        ]
        last_good_idx = max(passes_before_bad) if passes_before_bad else None
    else:
        last_good_idx = contig_good_idx

    # Unchecked & uncertain indices within the remaining candidate window.
    if last_good_idx is not None and first_bad_idx is not None:
        window_start = last_good_idx + 1
        window_end = first_bad_idx
    elif first_bad_idx is not None:
        window_start = 0
        window_end = first_bad_idx
    else:
        window_start = (last_good_idx + 1) if last_good_idx is not None else 0
        window_end = num_versions - 1

    unchecked = [i for i in range(window_start, window_end + 1) if i not in outcomes]
    uncertain = [
        i
        for i in range(window_start, window_end + 1)
        if i in outcomes and outcomes[i].get("outcome") not in _DECISIVE_OUTCOMES
    ]

    def _ref(idx: int | None) -> Dict[str, Any] | None:
        if idx is None:
            return None
        t = targets[idx]
        return {"index": idx, "id": t.version_id, "label": t.label}

    isolated = (
        last_good_idx is not None
        and first_bad_idx is not None
        and first_bad_idx == last_good_idx + 1
        and not uncertain
        and not unchecked
    )

    if verify_mode == "prefix" and first_bad_idx is not None:
        # Prefix mode requires every index 0..first_bad_idx-1 to be decisively verified.
        if contig_good_idx != first_bad_idx - 1:
            isolated = False

    if window_start <= window_end:
        rem_range = {
            "start_index": window_start,
            "end_index": window_end,
            "start_id": targets[window_start].version_id,
            "end_id": targets[window_end].version_id,
        }
    else:
        rem_range = None

    return {
        "last_known_good": _ref(last_good_idx),
        "first_confirmed_bad": _ref(first_bad_idx),
        "last_known_good_index": last_good_idx,
        "first_confirmed_bad_index": first_bad_idx,
        "remaining_candidate_range": rem_range,
        "unchecked_indices": unchecked,
        "uncertain_indices": uncertain,
        "isolated": isolated,
    }


def _pick_next_binary_index(
    outcomes: Mapping[int, Mapping[str, Any]],
    num_versions: int,
) -> int | None:
    """Pick the next unchecked index inside the active ``(lo, hi)`` bracket."""
    decisive_fails = [
        idx for idx, rec in outcomes.items() if rec.get("outcome") == "fail"
    ]
    hi = min(decisive_fails) if decisive_fails else (num_versions - 1)
    decisive_passes = [
        idx
        for idx, rec in outcomes.items()
        if rec.get("outcome") == "pass" and idx < hi
    ]
    lo = max(decisive_passes) if decisive_passes else 0

    unchecked = [i for i in range(lo + 1, hi) if i not in outcomes]
    if not unchecked:
        return None
    # Pick the unchecked index closest to the true midpoint (lo + hi) // 2.
    mid = (lo + hi) // 2
    if mid in unchecked:
        return mid
    return min(unchecked, key=lambda idx: (abs(idx - mid), idx))


def _pick_next_linear_index(
    outcomes: Mapping[int, Mapping[str, Any]],
    num_versions: int,
) -> int | None:
    """Pick the earliest unchecked index prior to the earliest confirmed failure."""
    decisive_fails = [
        idx for idx, rec in outcomes.items() if rec.get("outcome") == "fail"
    ]
    hi = min(decisive_fails) if decisive_fails else (num_versions - 1)
    for idx in range(1, hi):
        if idx not in outcomes:
            return idx
    return None


def _build_result_payload(
    *,
    mode: str,
    targets: Sequence[VersionTarget],
    outcomes: Mapping[int, Mapping[str, Any]],
    probe_history: Sequence[Mapping[str, Any]],
    cleanup_records: Sequence[Mapping[str, Any]],
    digests: Mapping[str, str],
    rules: Mapping[str, float],
    require_case_ids: Sequence[str],
    verify_mode: str,
    search_strategy: str,
    non_monotonic_detected: bool,
    non_monotonic_evidence: Sequence[Mapping[str, Any]],
    git_meta: Mapping[str, Any] | None,
    baseline_info: Mapping[str, Any],
    checkpoint_path: Path | None,
    extra_incomplete_reasons: Sequence[str] = (),
    verdict_override: str | None = None,
    cancelled: bool = False,
) -> Dict[str, Any]:
    bounds = _compute_bounds_and_candidate_range(
        num_versions=len(targets),
        outcomes=outcomes,
        targets=targets,
        non_monotonic_detected=non_monotonic_detected,
        verify_mode=verify_mode,
    )

    incomplete_reasons = list(extra_incomplete_reasons)
    for idx in bounds["uncertain_indices"]:
        rec = outcomes.get(idx) or {}
        reason = rec.get("reason") or rec.get("outcome") or "uncertain"
        incomplete_reasons.append(
            f"version[{idx}] ({targets[idx].label}) inconclusive ({rec.get('outcome')}): {reason}"
        )
    if bounds["unchecked_indices"]:
        incomplete_reasons.append(
            f"{len(bounds['unchecked_indices'])} unchecked candidate version(s) remain: {bounds['unchecked_indices']}"
        )
    incomplete_reasons = list(dict.fromkeys(incomplete_reasons))

    if (
        verdict_override == "invalid_boundary"
        or verdict_override == "boundary_unverified"
    ):
        status = "incomplete"
        verdict = verdict_override
        passed: bool | None = None
        exit_code = 2
    elif bounds["isolated"] and not incomplete_reasons and not cancelled:
        status = "complete"
        verdict = "isolated"
        passed = False
        exit_code = 1
    else:
        status = "incomplete"
        verdict = "incomplete"
        passed = None
        exit_code = 2

    if verify_mode == "monotonic":
        assumption = (
            "Monotonic single persistent regression assumed (binary search); "
            "versions before last_known_good were not exhaustively scanned."
        )
    elif verify_mode == "prefix":
        assumption = (
            "Exhaustive prefix verification: all versions before first_confirmed_bad "
            "are verified sequentially."
        )
    else:
        assumption = (
            "Auto mode: binary search under monotonic single persistent regression assumption, "
            "with automatic fallback to linear scan if failure-then-recovery is observed."
        )

    return sanitize_json_value(
        {
            "schema_version": BISECT_SCHEMA_VERSION,
            "mode": mode,
            "status": status,
            "verdict": verdict,
            "passed": passed,
            "exit_code": exit_code,
            "cancelled": bool(cancelled),
            "assumption": assumption,
            "verify_mode": verify_mode,
            "search_strategy": search_strategy,
            "non_monotonic_detected": bool(non_monotonic_detected),
            "non_monotonic_evidence": list(non_monotonic_evidence),
            "rules": dict(rules),
            "require_case_ids": list(require_case_ids),
            "digests": dict(digests),
            "git": dict(git_meta) if git_meta is not None else None,
            "baseline": dict(baseline_info),
            "total_versions": len(targets),
            "total_probes_executed": len(probe_history),
            "last_known_good": bounds["last_known_good"],
            "first_confirmed_bad": bounds["first_confirmed_bad"],
            "remaining_candidate_range": bounds["remaining_candidate_range"],
            "unchecked_indices": bounds["unchecked_indices"],
            "uncertain_indices": bounds["uncertain_indices"],
            "incomplete_reasons": incomplete_reasons,
            "probe_order": [int(p["index"]) for p in probe_history],
            "probe_history": list(probe_history),
            "cleanup_records": list(cleanup_records),
            "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
        }
    )


def run_bisect(
    config: BisectConfig,
    *,
    stop_requested: Callable[[], bool] | None = None,
    cancel_after_probes: int | None = None,
) -> Dict[str, Any]:
    """Execute deterministic regression bisection and return structured JSON payload."""
    from ai_infra_bench.result import ResultFormatError, load_results
    from ai_infra_bench.suite import SuiteConfigError, load_and_validate_suite

    # 1. Validate mode & load targets
    is_git_mode = config.repo is not None
    if is_git_mode and config.manifest_path is not None:
        raise BisectConfigError("cannot specify both manifest file and --repo")
    if not is_git_mode and config.manifest_path is None:
        raise BisectConfigError(
            "must specify either a manifest YAML file or --repo/--good/--bad"
        )

    if config.verify_mode not in _VERIFY_MODES:
        raise BisectConfigError(
            f"verify_mode must be one of {sorted(_VERIFY_MODES)}, got {config.verify_mode!r}"
        )
    if config.repeats < 1:
        raise BisectConfigError(f"repeats must be >= 1, got {config.repeats}")
    if config.max_probes is not None and config.max_probes < 1:
        raise BisectConfigError(f"max_probes must be >= 1, got {config.max_probes}")
    if config.budget_seconds is not None and config.budget_seconds <= 0:
        raise BisectConfigError(
            f"budget_seconds must be > 0, got {config.budget_seconds}"
        )
    if config.startup_timeout <= 0:
        raise BisectConfigError(
            f"startup_timeout must be > 0, got {config.startup_timeout}"
        )

    git_meta: Dict[str, Any] | None = None
    manifest_defaults: Dict[str, Any] = {}
    if is_git_mode:
        if not config.good_ref or not config.bad_ref:
            raise BisectConfigError("Git mode requires --good and --bad")
        if config.prepare_script is None:
            raise BisectConfigError(
                "Git mode requires explicit --prepare-script (never executes arbitrary repo scripts implicitly)"
            )
        targets, git_meta = _resolve_git_targets(
            config.repo.expanduser().resolve(),
            config.good_ref,
            config.bad_ref,
            config.prepare_script.expanduser().resolve(),
            first_parent=config.first_parent,
        )
        mode = "git"
    else:
        assert config.manifest_path is not None
        targets, manifest_defaults = _load_manifest(config.manifest_path)
        mode = "manifest"

    # Merge manifest defaults with CLI overrides
    base_dir = manifest_defaults.get("base_dir")
    suite_path = config.suite_path
    if suite_path is None and manifest_defaults.get("suite") is not None:
        raw_suite = str(manifest_defaults["suite"])
        suite_path = (
            Path(_resolve_manifest_path(raw_suite, base_dir))
            if base_dir is not None
            else Path(raw_suite).expanduser().resolve()
        )
    elif suite_path is not None:
        suite_path = suite_path.expanduser().resolve()

    baseline_result = config.baseline_result
    if baseline_result is None and manifest_defaults.get("baseline_result") is not None:
        raw_br = str(manifest_defaults["baseline_result"])
        baseline_result = (
            _resolve_manifest_path(raw_br, base_dir) if base_dir is not None else raw_br
        )

    baseline_url = config.baseline_url
    if baseline_url is None and manifest_defaults.get("baseline_url") is not None:
        baseline_url = sanitize_url(str(manifest_defaults["baseline_url"]))
    elif baseline_url is not None:
        baseline_url = sanitize_url(baseline_url)

    if baseline_result and baseline_url:
        raise BisectConfigError(
            "cannot specify both --baseline-result and --baseline-url"
        )

    model_override = config.model or manifest_defaults.get("model")
    seed_override = (
        config.seed
        if config.seed is not None
        else (
            int(manifest_defaults["seed"])
            if manifest_defaults.get("seed") is not None
            else None
        )
    )
    repeats = int(
        config.repeats
        if config.repeats != 1 or manifest_defaults.get("repeats") is None
        else manifest_defaults["repeats"]
    )
    verify_mode = (
        config.verify_mode
        if config.verify_mode != "auto" or manifest_defaults.get("verify_mode") is None
        else str(manifest_defaults["verify_mode"])
    )
    if verify_mode not in _VERIFY_MODES:
        raise BisectConfigError(
            f"verify_mode must be one of {sorted(_VERIFY_MODES)}, got {verify_mode!r}"
        )

    startup_timeout = float(
        config.startup_timeout
        if config.startup_timeout != 120.0
        or manifest_defaults.get("startup_timeout") is None
        else manifest_defaults["startup_timeout"]
    )

    rules, require_case_ids = _merge_rules(
        config.rules, config.require_case_ids, manifest_defaults.get("rules")
    )
    if not rules and not require_case_ids:
        raise BisectConfigError(
            "at least one regression rule or --require-case-id must be configured"
        )

    has_live_targets = any(
        t.kind in {"live_url", "local_cmd", "git_commit"} for t in targets
    ) or bool(baseline_url)

    suite_cfg: Any | None = None
    if has_live_targets:
        if suite_path is None:
            raise BisectConfigError(
                "--suite is required when probing live URLs, local launchers, Git commits, or --baseline-url"
            )
        try:
            suite_cfg = load_and_validate_suite(
                suite_path, model_override=model_override
            )
        except SuiteConfigError as exc:
            raise BisectConfigError(f"invalid suite config: {exc}") from exc
        if seed_override is not None:
            _override_suite_seed(suite_cfg, seed_override)
    elif suite_path is not None:
        try:
            suite_cfg = load_and_validate_suite(
                suite_path, model_override=model_override
            )
        except SuiteConfigError as exc:
            raise BisectConfigError(f"invalid suite config: {exc}") from exc
        if seed_override is not None:
            _override_suite_seed(suite_cfg, seed_override)

    # Setup workdir & checkpoint path
    created_temp_workdir = False
    if config.workdir is not None:
        workdir = config.workdir.expanduser().resolve()
        workdir.mkdir(parents=True, exist_ok=True)
    elif has_live_targets:
        workdir = Path(tempfile.mkdtemp(prefix="aib_bisect_"))
        created_temp_workdir = True
    else:
        workdir = None

    checkpoint_path: Path | None = config.checkpoint_path
    if checkpoint_path is not None:
        checkpoint_path = checkpoint_path.expanduser().resolve()
    elif workdir is not None and not created_temp_workdir:
        checkpoint_path = workdir / "checkpoint.json"

    digests = _compute_digests(
        targets=targets,
        git_meta=git_meta,
        suite_path=suite_path,
        suite_cfg=suite_cfg,
        baseline_result=baseline_result,
        baseline_url=baseline_url,
        repeats=repeats,
        verify_mode=verify_mode,
        seed=seed_override,
        model=model_override,
        rules=rules,
        require_case_ids=require_case_ids,
        logits_tolerances=config.logits_tolerances,
    )

    # Resume state if requested
    outcomes: Dict[int, Dict[str, Any]] = {}
    probe_history: List[Dict[str, Any]] = []
    cleanup_records: List[Dict[str, Any]] = []
    non_monotonic_detected = False
    non_monotonic_evidence: List[Dict[str, Any]] = []
    search_strategy = "prefix_verify" if verify_mode == "prefix" else "binary_search"
    seen_offline_files: set[Tuple[str, str]] = set()

    baseline_records: List[Dict[str, Any]] | None = None
    baseline_info: Dict[str, Any] = {"source": "versions[0]", "label": targets[0].label}
    ckpt_baseline_evidence_path: str | None = None

    if config.resume:
        if checkpoint_path is None:
            raise BisectConfigError("--resume requires --checkpoint or --workdir")
        ckpt = _load_checkpoint(checkpoint_path)
        saved_digests = ckpt.get("digests") or {}
        mismatches = [
            f"{k}: checkpoint={saved_digests.get(k)!r} != current={v!r}"
            for k, v in digests.items()
            if saved_digests.get(k) != v
        ]
        if mismatches:
            raise BisectConfigError(
                "checkpoint digest mismatch; refusing to resume: "
                + "; ".join(mismatches)
            )
        for raw_idx, rec in (ckpt.get("outcomes") or {}).items():
            outcomes[int(raw_idx)] = dict(rec)
        probe_history = [dict(p) for p in (ckpt.get("probe_history") or [])]
        cleanup_records = [dict(c) for c in (ckpt.get("cleanup_records") or [])]
        non_monotonic_detected = bool(ckpt.get("non_monotonic_detected", False))
        non_monotonic_evidence = [
            dict(e) for e in (ckpt.get("non_monotonic_evidence") or [])
        ]
        search_strategy = str(ckpt.get("search_strategy") or search_strategy)
        ckpt_baseline_evidence_path = ckpt.get("baseline_evidence_path")

    # Resolve or capture fixed baseline
    if baseline_result is not None:
        try:
            baseline_records = load_results(
                baseline_result, results_dir=config.results_dir
            )
        except (ResultFormatError, OSError, ValueError) as exc:
            raise BisectConfigError(
                f"failed to load baseline result {baseline_result!r}: {exc}"
            ) from exc
        baseline_info = {
            "source": "baseline_result",
            "path": str(baseline_result),
            "label": targets[0].label,
            "record_count": len(baseline_records),
        }
    elif baseline_url is not None:
        assert suite_cfg is not None and workdir is not None
        base_dir_out = workdir / "baseline_capture"
        baseline_info = {
            "source": "baseline_url",
            "url": baseline_url,
            "evidence_path": str(base_dir_out),
        }
        if not (config.resume and base_dir_out.is_dir()):
            rc_base = _run_suite_sync(
                suite_cfg,
                base_url=baseline_url,
                label="baseline",
                output_dir=base_dir_out,
                api_key=config.api_key,
            )
            if rc_base == 2:
                raise BisectConfigError(
                    f"baseline suite execution against {baseline_url} returned error status (2)"
                )
        baseline_records = load_results(base_dir_out)
        baseline_info["record_count"] = len(baseline_records)
    elif config.resume and 0 in outcomes:
        # Restore baseline from v0's saved evidence path on resume
        v0_ev = ckpt_baseline_evidence_path
        if not v0_ev:
            v0_trials = outcomes[0].get("trials") or []
            if v0_trials and v0_trials[0].get("evidence_path"):
                v0_ev = str(v0_trials[0]["evidence_path"])
            elif (
                targets[0].kind == "offline_result"
                and targets[0].result_path is not None
            ):
                v0_ev = (
                    targets[0].result_path[0]
                    if isinstance(targets[0].result_path, list)
                    else str(targets[0].result_path)
                )
        if v0_ev:
            try:
                baseline_records = load_results(v0_ev, results_dir=config.results_dir)
                baseline_info["record_count"] = len(baseline_records)
                baseline_info["evidence_path"] = v0_ev
            except (ResultFormatError, OSError, ValueError) as exc:
                raise BisectConfigError(
                    f"failed to restore baseline evidence from checkpoint ({v0_ev}): {exc}"
                ) from exc

    start_mono = time.monotonic()
    probes_this_run = 0
    cancelled = False
    extra_incomplete: List[str] = []

    def _check_stop() -> bool:
        if stop_requested and stop_requested():
            return True
        if cancel_after_probes is not None and probes_this_run >= cancel_after_probes:
            return True
        return False

    def _check_budget() -> str | None:
        if config.max_probes is not None and len(probe_history) >= config.max_probes:
            return (
                f"max_probes budget reached ({len(probe_history)}/{config.max_probes})"
            )
        if (
            config.budget_seconds is not None
            and (time.monotonic() - start_mono) >= config.budget_seconds
        ):
            return f"budget_seconds exhausted ({config.budget_seconds:.2f}s)"
        return None

    def _save_ckpt_if_configured() -> None:
        if checkpoint_path is None:
            return
        ckpt_doc = {
            "schema_version": BISECT_SCHEMA_VERSION,
            "updated_at": _utc_now_iso(),
            "digests": digests,
            "mode": mode,
            "verify_mode": verify_mode,
            "search_strategy": search_strategy,
            "non_monotonic_detected": non_monotonic_detected,
            "non_monotonic_evidence": non_monotonic_evidence,
            "outcomes": {str(k): v for k, v in sorted(outcomes.items())},
            "probe_history": probe_history,
            "cleanup_records": cleanup_records,
            "baseline_evidence_path": baseline_info.get("evidence_path"),
        }
        _write_checkpoint(checkpoint_path, ckpt_doc)

    def _probe_version(idx: int, role: str) -> Dict[str, Any]:
        nonlocal baseline_records, probes_this_run, cancelled
        target = targets[idx]
        step_num = len(probe_history) + 1
        evidence_paths: List[str] = []
        trials_detail: List[Dict[str, Any]] = []

        if target.kind == "missing":
            rec = {
                "step": step_num,
                "index": idx,
                "id": target.version_id,
                "label": target.label,
                "role": role,
                "outcome": "missing",
                "exit_code": 2,
                "independent_trials": 0,
                "calculation_reverified": False,
                "evidence_paths": [],
                "failed_rules": [],
                "reason": f"version {target.label} marked missing",
                "trials": [],
            }
            outcomes[idx] = rec
            probe_history.append(rec)
            probes_this_run += 1
            _save_ckpt_if_configured()
            return rec

        if target.kind == "offline_result":
            res_spec = target.result_path
            assert res_spec is not None
            evidence_paths = (
                [str(p) for p in res_spec]
                if isinstance(res_spec, list)
                else [str(res_spec)]
            )
            try:
                cand_records = load_results(res_spec, results_dir=config.results_dir)
            except (ResultFormatError, OSError, ValueError) as exc:
                rec = {
                    "step": step_num,
                    "index": idx,
                    "id": target.version_id,
                    "label": target.label,
                    "role": role,
                    "outcome": "missing",
                    "exit_code": 2,
                    "independent_trials": 0,
                    "calculation_reverified": False,
                    "evidence_paths": evidence_paths,
                    "failed_rules": [],
                    "reason": f"missing or unreadable offline result: {exc}",
                    "trials": [],
                }
                outcomes[idx] = rec
                probe_history.append(rec)
                probes_this_run += 1
                _save_ckpt_if_configured()
                return rec

            if baseline_records is None and idx == 0:
                baseline_records = cand_records
                baseline_info["record_count"] = len(baseline_records)
                baseline_info["evidence_path"] = evidence_paths[0]

            file_key = (
                ",".join(evidence_paths),
                _sha256_canonical(cand_records),
            )
            reverified = file_key in seen_offline_files or repeats > 1
            seen_offline_files.add(file_key)

            eval_res = _compare_records_against_baseline(
                baseline_records or cand_records,
                cand_records,
                baseline_label=str(baseline_info.get("label") or targets[0].label),
                candidate_label=target.label,
                rules=rules,
                require_case_ids=require_case_ids,
                logits_tolerances=config.logits_tolerances,
            )
            if reverified:
                # Re-verify pure calculation only; never add independent trials for static files.
                eval_check = _compare_records_against_baseline(
                    baseline_records or cand_records,
                    cand_records,
                    baseline_label=str(baseline_info.get("label") or targets[0].label),
                    candidate_label=target.label,
                    rules=rules,
                    require_case_ids=require_case_ids,
                    logits_tolerances=config.logits_tolerances,
                )
                if eval_check["outcome"] != eval_res["outcome"]:
                    eval_res["outcome"] = "uncertain"
                    eval_res["exit_code"] = 2

            reason = (
                "; ".join(eval_res["failed_rules"])
                if eval_res["failed_rules"]
                else (
                    "; ".join(eval_res["incomplete_reasons"])
                    if eval_res["incomplete_reasons"]
                    else "all rules passed"
                )
            )
            if reverified:
                reason += " (offline static file: calculation re-verified, independent_trials=1)"

            rec = {
                "step": step_num,
                "index": idx,
                "id": target.version_id,
                "label": target.label,
                "role": role,
                "outcome": eval_res["outcome"],
                "exit_code": eval_res["exit_code"],
                "independent_trials": 1,
                "calculation_reverified": reverified,
                "evidence_paths": evidence_paths,
                "failed_rules": eval_res["failed_rules"],
                "reason": reason,
                "trials": [
                    {
                        "trial": 1,
                        "outcome": eval_res["outcome"],
                        "exit_code": eval_res["exit_code"],
                        "evidence_path": evidence_paths[0],
                    }
                ],
            }
            outcomes[idx] = rec
            probe_history.append(rec)
            probes_this_run += 1
            _save_ckpt_if_configured()
            return rec

        # Live target modes: live_url, local_cmd, git_commit
        assert workdir is not None and suite_cfg is not None
        probe_dir = workdir / f"probe_{idx}_{target.label}"
        probe_dir.mkdir(parents=True, exist_ok=True)
        worktree_dir: Path | None = None
        proc: subprocess.Popen[str] | None = None
        target_url = target.base_url
        cleanup_entry: Dict[str, Any] = {
            "index": idx,
            "id": target.version_id,
            "kind": target.kind,
            "worktree_path": None,
            "worktree_removed": None,
            "pid": None,
            "pgid": None,
            "process_terminated": None,
            "detail": None,
        }

        try:
            if target.kind == "git_commit":
                assert config.repo is not None and config.prepare_script is not None
                assert target.commit_sha is not None
                repo_resolved = config.repo.expanduser().resolve()
                script_resolved = config.prepare_script.expanduser().resolve()
                worktree_dir = (
                    workdir
                    / "worktrees"
                    / f"wt_{idx}_{target.label}_{uuid.uuid4().hex[:6]}"
                )
                cleanup_entry["worktree_path"] = str(worktree_dir)
                _create_git_worktree(repo_resolved, worktree_dir, target.commit_sha)
                port = _pick_free_port()
                target_url = f"http://127.0.0.1:{port}"
                cmd = (
                    [str(script_resolved)]
                    if os.access(script_resolved, os.X_OK)
                    else [sys.executable, str(script_resolved)]
                )
                cmd.extend(
                    [
                        "--commit",
                        target.commit_sha,
                        "--worktree",
                        str(worktree_dir),
                        "--port",
                        str(port),
                        "--host",
                        "127.0.0.1",
                    ]
                )
                child_env = dict(os.environ)
                child_env.update(
                    {
                        "AIB_BISECT_COMMIT": target.commit_sha,
                        "AIB_BISECT_WORKTREE": str(worktree_dir),
                        "AIB_BISECT_PORT": str(port),
                        "AIB_BISECT_HOST": "127.0.0.1",
                        "AIB_BISECT_INDEX": str(idx),
                    }
                )
                log_path = probe_dir / "launcher.log"
                with log_path.open("w", encoding="utf-8") as log_f:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(worktree_dir),
                        env=child_env,
                        stdout=log_f,
                        stderr=subprocess.STDOUT,
                        text=True,
                        start_new_session=True,
                    )
                cleanup_entry["pid"] = proc.pid
                evidence_paths.append(str(log_path))
                ready, ready_state, ready_reason = _wait_for_service_ready(
                    proc,
                    base_url=target_url,
                    health_url=target.health_url,
                    startup_timeout=startup_timeout,
                    stop_requested=stop_requested,
                )
                if not ready:
                    outcome_name = ready_state
                    rec = {
                        "step": step_num,
                        "index": idx,
                        "id": target.version_id,
                        "label": target.label,
                        "role": role,
                        "outcome": outcome_name,
                        "exit_code": 2,
                        "independent_trials": 0,
                        "calculation_reverified": False,
                        "evidence_paths": evidence_paths,
                        "failed_rules": [],
                        "reason": ready_reason or f"service {outcome_name}",
                        "trials": [],
                    }
                    if outcome_name == "cancelled":
                        cancelled = True
                    else:
                        outcomes[idx] = rec
                    probe_history.append(rec)
                    probes_this_run += 1
                    return rec

            elif target.kind == "local_cmd":
                port = target.port or _pick_free_port()
                target_url = target.base_url or f"http://127.0.0.1:{port}"
                subs = {
                    "id": target.version_id,
                    "label": target.label,
                    "port": str(port),
                    "host": "127.0.0.1",
                }
                child_env = dict(os.environ)
                child_env.update(target.env)
                child_env.update(
                    {"AIB_BISECT_PORT": str(port), "AIB_BISECT_HOST": "127.0.0.1"}
                )

                if target.prepare_cmd:
                    prep_cmd = [tok.format(**subs) for tok in target.prepare_cmd]
                    try:
                        prep_res = subprocess.run(
                            prep_cmd,
                            cwd=target.cwd,
                            env=child_env,
                            capture_output=True,
                            text=True,
                            timeout=startup_timeout,
                        )
                    except subprocess.TimeoutExpired:
                        rec = {
                            "step": step_num,
                            "index": idx,
                            "id": target.version_id,
                            "label": target.label,
                            "role": role,
                            "outcome": "timeout",
                            "exit_code": 2,
                            "independent_trials": 0,
                            "calculation_reverified": False,
                            "evidence_paths": evidence_paths,
                            "failed_rules": [],
                            "reason": f"prepare_cmd timeout after {startup_timeout:.2f}s",
                            "trials": [],
                        }
                        outcomes[idx] = rec
                        probe_history.append(rec)
                        probes_this_run += 1
                        return rec
                    if prep_res.returncode != 0:
                        rec = {
                            "step": step_num,
                            "index": idx,
                            "id": target.version_id,
                            "label": target.label,
                            "role": role,
                            "outcome": "error",
                            "exit_code": 2,
                            "independent_trials": 0,
                            "calculation_reverified": False,
                            "evidence_paths": evidence_paths,
                            "failed_rules": [],
                            "reason": redact_log_text(
                                f"prepare_cmd failed (rc={prep_res.returncode}): {(prep_res.stderr or '')[-240:]}"
                            ),
                            "trials": [],
                        }
                        outcomes[idx] = rec
                        probe_history.append(rec)
                        probes_this_run += 1
                        return rec

                assert target.service_cmd is not None
                svc_cmd = [tok.format(**subs) for tok in target.service_cmd]
                log_path = probe_dir / "launcher.log"
                with log_path.open("w", encoding="utf-8") as log_f:
                    proc = subprocess.Popen(
                        svc_cmd,
                        cwd=target.cwd,
                        env=child_env,
                        stdout=log_f,
                        stderr=subprocess.STDOUT,
                        text=True,
                        start_new_session=True,
                    )
                cleanup_entry["pid"] = proc.pid
                evidence_paths.append(str(log_path))
                ready, ready_state, ready_reason = _wait_for_service_ready(
                    proc,
                    base_url=target_url,
                    health_url=target.health_url,
                    startup_timeout=startup_timeout,
                    stop_requested=stop_requested,
                )
                if not ready:
                    rec = {
                        "step": step_num,
                        "index": idx,
                        "id": target.version_id,
                        "label": target.label,
                        "role": role,
                        "outcome": ready_state,
                        "exit_code": 2,
                        "independent_trials": 0,
                        "calculation_reverified": False,
                        "evidence_paths": evidence_paths,
                        "failed_rules": [],
                        "reason": ready_reason or f"service {ready_state}",
                        "trials": [],
                    }
                    if ready_state == "cancelled":
                        cancelled = True
                    else:
                        outcomes[idx] = rec
                    probe_history.append(rec)
                    probes_this_run += 1
                    return rec

            assert target_url is not None
            for trial_idx in range(1, repeats + 1):
                trial_dir = probe_dir / f"trial_{trial_idx}"
                evidence_paths.append(str(trial_dir))
                try:
                    rc_suite = _run_suite_sync(
                        suite_cfg,
                        base_url=target_url,
                        label=f"{target.label}_t{trial_idx}",
                        output_dir=trial_dir,
                        api_key=config.api_key,
                    )
                except Exception as exc:
                    trials_detail.append(
                        {
                            "trial": trial_idx,
                            "outcome": "error",
                            "exit_code": 2,
                            "evidence_path": str(trial_dir),
                            "failed_rules": [],
                            "reason": redact_log_text(
                                f"{type(exc).__name__}: {exc}", (config.api_key,)
                            ),
                        }
                    )
                    continue

                if rc_suite == 2:
                    trials_detail.append(
                        {
                            "trial": trial_idx,
                            "outcome": "error",
                            "exit_code": 2,
                            "evidence_path": str(trial_dir),
                            "failed_rules": [],
                            "reason": "suite execution returned error status (2)",
                        }
                    )
                    continue

                try:
                    cand_records = load_results(trial_dir)
                except (ResultFormatError, OSError, ValueError) as exc:
                    trials_detail.append(
                        {
                            "trial": trial_idx,
                            "outcome": "incomplete",
                            "exit_code": 2,
                            "evidence_path": str(trial_dir),
                            "failed_rules": [],
                            "reason": f"failed to load trial results: {exc}",
                        }
                    )
                    continue

                if baseline_records is None and idx == 0:
                    baseline_records = cand_records
                    baseline_info["record_count"] = len(baseline_records)
                    baseline_info["evidence_path"] = str(trial_dir)

                eval_res = _compare_records_against_baseline(
                    baseline_records or cand_records,
                    cand_records,
                    baseline_label=str(baseline_info.get("label") or targets[0].label),
                    candidate_label=target.label,
                    rules=rules,
                    require_case_ids=require_case_ids,
                    logits_tolerances=config.logits_tolerances,
                )
                trials_detail.append(
                    {
                        "trial": trial_idx,
                        "outcome": eval_res["outcome"],
                        "exit_code": eval_res["exit_code"],
                        "evidence_path": str(trial_dir),
                        "failed_rules": eval_res["failed_rules"],
                        "incomplete_reasons": eval_res["incomplete_reasons"],
                    }
                )

            trial_outcomes = {t["outcome"] for t in trials_detail}
            all_failed_rules = list(
                dict.fromkeys(
                    fr for t in trials_detail for fr in (t.get("failed_rules") or [])
                )
            )
            if "pass" in trial_outcomes and "fail" in trial_outcomes:
                agg_outcome = "uncertain"
                agg_rc = 2
                agg_reason = (
                    f"conflicting repeat outcomes across {repeats} trials: "
                    + ", ".join(f"t{t['trial']}={t['outcome']}" for t in trials_detail)
                )
            elif trial_outcomes == {"pass"}:
                agg_outcome = "pass"
                agg_rc = 0
                agg_reason = f"all {repeats} trial(s) passed"
            elif trial_outcomes == {"fail"}:
                agg_outcome = "fail"
                agg_rc = 1
                agg_reason = (
                    "; ".join(all_failed_rules)
                    if all_failed_rules
                    else f"all {repeats} trial(s) failed"
                )
            else:
                non_dec = sorted(trial_outcomes - _DECISIVE_OUTCOMES)
                agg_outcome = non_dec[0] if len(non_dec) == 1 else "incomplete"
                agg_rc = 2
                reasons = [
                    str(t.get("reason") or "; ".join(t.get("incomplete_reasons") or []))
                    for t in trials_detail
                    if t.get("outcome") not in _DECISIVE_OUTCOMES
                ]
                agg_reason = (
                    "; ".join(r for r in reasons if r)
                    or f"inconclusive trials ({sorted(trial_outcomes)})"
                )

            rec = {
                "step": step_num,
                "index": idx,
                "id": target.version_id,
                "label": target.label,
                "role": role,
                "outcome": agg_outcome,
                "exit_code": agg_rc,
                "independent_trials": len(trials_detail),
                "calculation_reverified": False,
                "evidence_paths": evidence_paths,
                "failed_rules": all_failed_rules,
                "reason": agg_reason,
                "trials": trials_detail,
            }
            outcomes[idx] = rec
            probe_history.append(rec)
            probes_this_run += 1
            return rec
        finally:
            if proc is not None:
                term_info = _terminate_process_group(proc)
                cleanup_entry.update(term_info)
            if worktree_dir is not None and config.repo is not None:
                removed, rm_err = _remove_git_worktree(
                    config.repo.expanduser().resolve(), worktree_dir
                )
                cleanup_entry["worktree_removed"] = removed
                if rm_err:
                    cleanup_entry["detail"] = rm_err
            if proc is not None or worktree_dir is not None:
                cleanup_records.append(cleanup_entry)
            _save_ckpt_if_configured()

    # 2. Execute bisect state machine
    verdict_override: str | None = None
    try:
        # Step 2a: Verify boundaries (0 and N-1) first
        if 0 not in outcomes:
            if _check_stop():
                cancelled = True
            elif (b_msg := _check_budget()) is not None:
                extra_incomplete.append(b_msg)
            else:
                _probe_version(0, "boundary_good")

        if not cancelled and not extra_incomplete and 0 in outcomes:
            out0 = outcomes[0]["outcome"]
            if out0 == "fail":
                verdict_override = "invalid_boundary"
                extra_incomplete.append(
                    f"invalid good boundary: version[0] ({targets[0].label}) failed ({outcomes[0].get('reason')})"
                )
            elif out0 != "pass":
                verdict_override = "boundary_unverified"
                extra_incomplete.append(
                    f"cannot verify good boundary version[0] ({targets[0].label}): {out0} ({outcomes[0].get('reason')})"
                )

        last_idx = len(targets) - 1
        if (
            not cancelled
            and not extra_incomplete
            and verdict_override is None
            and last_idx not in outcomes
        ):
            if _check_stop():
                cancelled = True
            elif (b_msg := _check_budget()) is not None:
                extra_incomplete.append(b_msg)
            else:
                _probe_version(last_idx, "boundary_bad")

        if (
            not cancelled
            and not extra_incomplete
            and verdict_override is None
            and last_idx in outcomes
        ):
            out_bad = outcomes[last_idx]["outcome"]
            if out_bad == "pass":
                verdict_override = "invalid_boundary"
                extra_incomplete.append(
                    f"invalid bad boundary: version[{last_idx}] ({targets[last_idx].label}) passed all rules"
                )
            elif out_bad != "fail":
                verdict_override = "boundary_unverified"
                extra_incomplete.append(
                    f"cannot verify bad boundary version[{last_idx}] ({targets[last_idx].label}): {out_bad} ({outcomes[last_idx].get('reason')})"
                )

        # Step 2b: Main search loop (binary search / prefix / fallback linear scan)
        while not cancelled and not extra_incomplete and verdict_override is None:
            # Check for observed failure-then-recovery at every iteration
            if not non_monotonic_detected:
                nm_pair = _find_non_monotonic_pair(outcomes)
                if nm_pair is not None:
                    f_idx, p_idx = nm_pair
                    non_monotonic_detected = True
                    non_monotonic_evidence.append(
                        {
                            "fail_index": f_idx,
                            "fail_id": targets[f_idx].version_id,
                            "recovered_index": p_idx,
                            "recovered_id": targets[p_idx].version_id,
                        }
                    )
                    search_strategy = "fallback_linear_scan"
                    _save_ckpt_if_configured()

            if non_monotonic_detected or search_strategy == "fallback_linear_scan":
                next_idx = _pick_next_linear_index(outcomes, len(targets))
                role = "linear_fallback"
            elif verify_mode == "prefix":
                # Binary search to bracket upper bound, then linearly verify prefix
                next_idx = _pick_next_binary_index(outcomes, len(targets))
                if next_idx is not None:
                    role = "bisect"
                else:
                    next_idx = _pick_next_linear_index(outcomes, len(targets))
                    role = "prefix_verify"
            else:
                next_idx = _pick_next_binary_index(outcomes, len(targets))
                role = "bisect"

            if next_idx is None:
                break

            if _check_stop():
                cancelled = True
                break
            if (b_msg := _check_budget()) is not None:
                extra_incomplete.append(b_msg)
                break

            _probe_version(next_idx, role)

            # Re-check non-monotonicity immediately after probing
            if not non_monotonic_detected:
                nm_pair = _find_non_monotonic_pair(outcomes)
                if nm_pair is not None:
                    f_idx, p_idx = nm_pair
                    non_monotonic_detected = True
                    non_monotonic_evidence.append(
                        {
                            "fail_index": f_idx,
                            "fail_id": targets[f_idx].version_id,
                            "recovered_index": p_idx,
                            "recovered_id": targets[p_idx].version_id,
                        }
                    )
                    search_strategy = "fallback_linear_scan"
                    _save_ckpt_if_configured()

        if cancelled:
            extra_incomplete.append("bisect cancelled mid-run")
            _save_ckpt_if_configured()
    except KeyboardInterrupt:
        cancelled = True
        extra_incomplete.append("bisect interrupted by user (KeyboardInterrupt)")
        _save_ckpt_if_configured()
    finally:
        if created_temp_workdir and workdir is not None and workdir.exists():
            # Preserve temp workdir only if evidence paths are needed? Keep clean if only git worktrees
            pass

    return _build_result_payload(
        mode=mode,
        targets=targets,
        outcomes=outcomes,
        probe_history=probe_history,
        cleanup_records=cleanup_records,
        digests=digests,
        rules=rules,
        require_case_ids=require_case_ids,
        verify_mode=verify_mode,
        search_strategy=search_strategy,
        non_monotonic_detected=non_monotonic_detected,
        non_monotonic_evidence=non_monotonic_evidence,
        git_meta=git_meta,
        baseline_info=baseline_info,
        checkpoint_path=checkpoint_path,
        extra_incomplete_reasons=extra_incomplete,
        verdict_override=verdict_override,
        cancelled=cancelled,
    )
