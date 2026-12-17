# `aib bisect` Examples (A10)

`aib bisect` automatically localizes the first version or Git commit that introduced a performance or correctness regression against a fixed baseline, suite, seed, and rule set.

## 1. Offline Manifest Mode

List versions in publication order in [`versions.yaml`](./versions.yaml) (index `0` = known-good, index `-1` = known-bad), then run:

```bash
python -m ai_infra_bench.bisect.cli examples/bisect/versions.yaml \
  --max-throughput-drop-pct 5 \
  --format json -o bisect_report.json
```

If `versions[0]` is not itself the baseline, pass `--baseline-result <path>` (or `--baseline-url <url>` with `--suite`).

## 2. Git Mode (Isolated Worktrees + Explicit Launcher)

Provide a Git repository, `--good` / `--bad` refs, a fixed `--suite`, and an explicit user-supplied `--prepare-script`:

```bash
python -m ai_infra_bench.bisect.cli \
  --repo /path/to/repo \
  --good v1.0.0 \
  --bad HEAD \
  --first-parent \
  --prepare-script ./launch_server.py \
  --suite examples/suite.yaml \
  --seed 42 \
  --repeats 2 \
  --startup-timeout 60 \
  --max-throughput-drop-pct 5 \
  --workdir ./bisect_work \
  --checkpoint ./bisect_work/checkpoint.json
```

Each probed commit is checked out into an isolated `git worktree` under `--workdir/worktrees/`, leaving your main repository branch and uncommitted edits untouched. `--prepare-script` receives `--commit <sha> --worktree <dir> --port <port> --host 127.0.0.1` via `argv` (never `shell=True`), and both child process groups and worktrees are cleaned up after every probe (including timeouts and cancellations).

## 3. Resuming from Checkpoints

If interrupted or stopped by `--max-probes` / `--budget-seconds`, resume with `--resume`:

```bash
python -m ai_infra_bench.bisect.cli examples/bisect/versions.yaml \
  --max-throughput-drop-pct 5 \
  --checkpoint ./bisect_work/checkpoint.json \
  --resume
```

Resume verifies `(versions_digest, suite_digest, env_digest, rules_digest)` and refuses to continue if any input changed.

## 4. Exit Codes

- `1`: Regression culprit uniquely isolated (`verdict: "isolated"`, `first_confirmed_bad` identified).
- `2`: Incomplete or invalid run (`verdict: "incomplete"` / `"invalid_boundary"` / `"boundary_unverified"`, budget exhausted, missing/uncertain evidence, digest mismatch, or preflight error).
