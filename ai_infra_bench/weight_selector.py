"""Discover, select, and list local or remote model weight files."""

from __future__ import annotations

import fnmatch
import os
import re
from dataclasses import dataclass, replace
from glob import escape as glob_escape
from glob import glob, has_magic

from ai_infra_bench.utils.table import print_table

SHARD_OF_RE = re.compile(r"[-_.](\d+)[-_.]of[-_.]\d+\.safetensors$", re.IGNORECASE)
SHARD_SUFFIX_RE = re.compile(r"[-_.](\d+)\.safetensors$", re.IGNORECASE)
SHARD_RANGE_RE = re.compile(r"^(\d+)(?:-(\d*)(?::(\d+))?)?$")


@dataclass(frozen=True)
class WeightSelection:
    files: list[str]
    format: str  # "safetensors" or "bin"
    config_dir: str | None
    total_available: int
    display_source: str | None
    is_single_file: bool = False


# ---------------------------------------------------------------------------
# Shard numbering & selector matching
# ---------------------------------------------------------------------------


def extract_shard_numbers(files: list[str]) -> tuple[dict[str, int], bool]:
    """Map safetensors files to shard numbers from filenames, or 1-based index."""
    if not files:
        return {}, False

    # 1. Explicit N-of-M names (e.g. model-00001-of-00048.safetensors).
    of_map = {
        p: int(m.group(1))
        for p in files
        if (m := SHARD_OF_RE.search(os.path.basename(p)))
    }
    if of_map:
        return of_map, True

    # 2. Numbered series with one varying digit slot (consolidated.00, mp_rank_00, ...).
    groups: dict[tuple[str, ...], list[tuple[str, list[int]]]] = {}
    for p in files:
        name = os.path.basename(p)
        nums = [int(n) for n in re.findall(r"\d+", name)]
        if nums:
            groups.setdefault(tuple(re.split(r"\d+", name)), []).append((p, nums))

    series: dict[str, int] = {}
    for entries in groups.values():
        if len(entries) < 2:
            continue
        slots = range(len(entries[0][1]))
        varying = [i for i in slots if len({n[i] for _, n in entries}) > 1]
        if len(varying) == 1:
            series.update({p: n[varying[0]] for p, n in entries})
    if series:
        return series, True

    # 3. Single file with trailing shard number (e.g. consolidated.00.safetensors).
    if len(files) == 1 and (m := SHARD_SUFFIX_RE.search(os.path.basename(files[0]))):
        return {files[0]: int(m.group(1))}, True

    return {p: i for i, p in enumerate(files, 1)}, False


def _match_shard_expr(
    files: list[str], selector: str, shard_map: dict[str, int], has_named: bool
) -> list[str] | None:
    lower = selector.lower()
    if lower in ("first", "last"):
        if not files:
            return []
        if has_named and len(shard_map) == len(files):
            pick = min if lower == "first" else max
            return [pick(files, key=shard_map.__getitem__)]
        return [files[0 if lower == "first" else -1]]

    match = SHARD_RANGE_RE.match(selector)
    if match is None:
        return None

    lo_s, hi_s, step_s = match.groups()
    lo, step = int(lo_s), int(step_s or 1)
    hi = lo if hi_s is None else (None if hi_s == "" else int(hi_s))
    if step <= 0:
        raise ValueError(f"Invalid shard range {selector!r}: step must be >= 1")
    if hi is not None and lo > hi:
        raise ValueError(f"Invalid shard range {selector!r}: start > end")
    if not shard_map:
        return []

    hi = max(shard_map.values()) if hi is None else hi
    ordered = sorted(
        (num, i, p)
        for i, p in enumerate(files)
        if (num := shard_map.get(p)) is not None
    )
    return [p for num, _, p in ordered if lo <= num <= hi and (num - lo) % step == 0]


def _split_selectors(selectors) -> list[str]:
    items = [selectors] if isinstance(selectors, str) else list(selectors)
    tokens = [
        part.strip() for item in items for part in item.split(",") if part.strip()
    ]
    if not tokens:
        raise ValueError("--safetensors must specify at least one file or pattern.")
    return tokens


def _match_one(
    selector: str,
    available: list[str],
    shard_map: dict[str, int],
    has_named: bool,
    base_dir: str | None,
) -> list[str]:
    expanded = os.path.expanduser(selector)
    has_sep = os.sep in selector or "/" in selector

    # 1. Explicit local file path (prefer base_dir for relative names).
    if base_dir is not None:
        candidates = (
            [expanded]
            if os.path.isabs(expanded)
            else [os.path.join(base_dir, selector), *([expanded] if has_sep else [])]
        )
        for path in candidates:
            if os.path.isfile(path):
                if not path.endswith(".safetensors"):
                    raise ValueError(f"Expected a .safetensors file, got: {path}")
                return [path]

    # 2. Glob pattern (*, ?, [...]).
    if has_magic(selector):
        if base_dir is not None and (os.path.isabs(expanded) or has_sep):
            pat = (
                expanded
                if os.path.isabs(expanded)
                else os.path.join(glob_escape(base_dir), selector)
            )
            return sorted(
                p for p in glob(pat) if os.path.isfile(p) and p.endswith(".safetensors")
            )
        return [
            p
            for p in available
            if fnmatch.fnmatch(p if has_sep else os.path.basename(p), selector)
        ]

    # 3. Exact name/stem -> 4. Shard number/range/keyword -> 5. Literal substring.
    exact = [
        p
        for p in available
        if p == selector or os.path.basename(p) in (selector, f"{selector}.safetensors")
    ]
    if exact:
        return exact
    if (
        shard := _match_shard_expr(available, selector, shard_map, has_named)
    ) is not None:
        return shard
    return [p for p in available if selector in os.path.basename(p)]


def _raise_unmatched(selector, available, shard_map, base_dir):
    if base_dir is not None:
        expanded = os.path.expanduser(selector)
        is_dir = os.path.isdir(expanded) or (
            not os.path.isabs(expanded)
            and os.path.isdir(os.path.join(base_dir, selector))
        )
        if is_dir:
            raise ValueError(
                f"--safetensors expects file paths or patterns, not a directory: "
                f"{selector} (use --model-path for directories)"
            )

    loc = f" in {base_dir}" if base_dir else ""
    if not available:
        raise FileNotFoundError(
            f"No .safetensors files found{loc} matching {selector!r}"
        )

    sample = ", ".join(os.path.basename(p) for p in available[:5])
    more = f", ... ({len(available)} total)" if len(available) > 5 else ""
    shards = (
        f" Shards: {min(shard_map.values())}..{max(shard_map.values())}."
        if shard_map
        else ""
    )
    raise FileNotFoundError(
        f"No .safetensors files{loc} matched {selector!r}.{shards} Available: {sample}{more}"
    )


def select_safetensors_files(
    available_files: list[str], selectors, base_dir: str | None = None
) -> list[str]:
    """Select .safetensors files by path, glob, name, shard number/range, or substring."""
    shard_map, has_named = extract_shard_numbers(available_files)
    deduped: dict[str, str] = {}
    for selector in _split_selectors(selectors):
        matched = _match_one(selector, available_files, shard_map, has_named, base_dir)
        if not matched:
            _raise_unmatched(selector, available_files, shard_map, base_dir)
        for path in matched:
            key = (
                os.path.normpath(os.path.abspath(path))
                if os.path.exists(path)
                else path
            )
            deduped.setdefault(key, path)
    return list(deduped.values())


# ---------------------------------------------------------------------------
# Local & Hugging Face Hub resolution
# ---------------------------------------------------------------------------


def _is_local_path_hint(path: str) -> bool:
    return (
        path.endswith((".safetensors", ".bin"))
        or os.path.isabs(os.path.expanduser(path))
        or path.startswith((".", "~"))
        or path.count("/") > 1
        or "\\" in path
    )


def _discover_dir(dir_path: str, safetensors_only: bool) -> tuple[list[str], str]:
    escaped = glob_escape(dir_path)
    st = sorted(
        p for p in glob(os.path.join(escaped, "*.safetensors")) if os.path.isfile(p)
    )
    if st or safetensors_only:
        return st, "safetensors"
    return (
        sorted(p for p in glob(os.path.join(escaped, "*.bin")) if os.path.isfile(p)),
        "bin",
    )


def _resolve_dir(
    dir_path: str, safetensors=None, *, cwd_mode: bool = False
) -> WeightSelection:
    available, fmt = _discover_dir(dir_path, safetensors_only=safetensors is not None)
    if safetensors is not None:
        files = select_safetensors_files(available, safetensors, base_dir=dir_path)
    elif available:
        files = available
    else:
        raise FileNotFoundError(
            f"No .safetensors or .bin weight files found in {dir_path}"
        )

    if not cwd_mode:
        return WeightSelection(files, fmt, dir_path, len(available), dir_path)

    parents = {os.path.dirname(os.path.abspath(p)) for p in files}
    config_dir = next(iter(parents)) if len(parents) == 1 else None
    total = len(available) if config_dir == os.path.abspath(dir_path) else len(files)
    return WeightSelection(files, fmt, config_dir, total, config_dir)


def _resolve_file(path: str, safetensors=None) -> WeightSelection:
    if safetensors is not None:
        raise ValueError(
            "--safetensors cannot be used when --model-path points to a single file; "
            "pass a directory or pass paths directly to --safetensors."
        )
    fmt = {".safetensors": "safetensors", ".bin": "bin"}.get(os.path.splitext(path)[1])
    if fmt is None:
        raise ValueError(
            f"Unsupported weight file: {path} (expected .safetensors or .bin)"
        )
    return WeightSelection(
        [path],
        fmt,
        os.path.dirname(os.path.abspath(path)),
        1,
        path,
        is_single_file=True,
    )


def _import_hub():
    try:
        import huggingface_hub
    except ImportError as exc:
        raise ImportError(
            "Accessing remote models requires: pip install huggingface-hub"
        ) from exc
    return huggingface_hub


def _list_remote_files(repo_id: str, safetensors=None) -> tuple[list[str], str, int]:
    repo_files = sorted(_import_hub().HfApi().list_repo_files(repo_id))
    top_st = [p for p in repo_files if "/" not in p and p.endswith(".safetensors")]
    if safetensors is not None:
        tokens = _split_selectors(safetensors)
        candidates = (
            [p for p in repo_files if p.endswith(".safetensors")]
            if any("/" in s for s in tokens)
            else top_st
        )
        return (
            select_safetensors_files(candidates, tokens),
            "safetensors",
            len(candidates),
        )

    if top_st:
        return top_st, "safetensors", len(top_st)
    bins = [p for p in repo_files if "/" not in p and p.endswith(".bin")]
    if not bins:
        raise FileNotFoundError(
            f"No .safetensors or .bin weight files found in {repo_id}"
        )
    return bins, "bin", len(bins)


def _resolve_hub(
    repo_id: str, cache_dir: str | None, safetensors, list_files: bool
) -> WeightSelection:
    if list_files:
        files, fmt, total = _list_remote_files(repo_id, safetensors)
        return WeightSelection(files, fmt, None, total, repo_id)

    snapshot_download = _import_hub().snapshot_download
    if safetensors is None:
        return _resolve_dir(snapshot_download(repo_id, cache_dir=cache_dir))

    remote_files, _, remote_total = _list_remote_files(repo_id, safetensors)
    dir_path = snapshot_download(
        repo_id, cache_dir=cache_dir, allow_patterns=["config.json", *remote_files]
    )
    selection = _resolve_dir(dir_path, safetensors=remote_files)
    return replace(
        selection, total_available=max(selection.total_available, remote_total)
    )


def resolve_weight_files(
    model_path: str | None = None,
    cache_dir: str | None = None,
    max_checkpoints: int = -1,
    safetensors=None,
    list_files: bool = False,
) -> WeightSelection:
    """Resolve local/remote model path and optional safetensors selectors."""
    if model_path is None:
        if safetensors is None and not list_files:
            raise ValueError("Provide a model path, --safetensors, or --list-files.")
        selection = _resolve_dir(os.getcwd(), safetensors, cwd_mode=True)
    else:
        expanded = os.path.expanduser(model_path)
        if os.path.isfile(expanded):
            selection = _resolve_file(expanded, safetensors)
        elif os.path.isdir(expanded):
            selection = _resolve_dir(expanded, safetensors)
        elif _is_local_path_hint(model_path):
            raise FileNotFoundError(f"Model path not found: {model_path}")
        else:
            selection = _resolve_hub(model_path, cache_dir, safetensors, list_files)

    if max_checkpoints != -1:
        selection = replace(selection, files=selection.files[:max_checkpoints])
    return selection


# ---------------------------------------------------------------------------
# File list display
# ---------------------------------------------------------------------------


def _format_size(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "N/A"
    size = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{int(size)} B" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1024


def print_weight_file_list(
    weight_files: list[str],
    base_dir: str | None = None,
    total_available: int | None = None,
) -> None:
    shard_map, has_named = extract_shard_numbers(weight_files)
    abs_base = os.path.abspath(base_dir) if base_dir else None
    rows = [["Shard" if has_named else "#", "File", "Size"]]

    for idx, path in enumerate(weight_files, 1):
        name = path
        if abs_base and os.path.exists(path):
            try:
                rel = os.path.relpath(os.path.abspath(path), abs_base)
                if not rel.startswith(".."):
                    name = rel
            except ValueError:
                pass
        num = shard_map.get(path)
        label = str(num) if num is not None else ("-" if has_named else str(idx))
        size = os.path.getsize(path) if os.path.isfile(path) else None
        rows.append([label, name, _format_size(size)])

    count = (
        f"{len(weight_files)} / {total_available} selected"
        if total_available and total_available > len(weight_files)
        else str(len(weight_files))
    )
    print_table(f"Weight Files ({count})", rows)
