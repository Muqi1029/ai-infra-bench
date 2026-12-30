import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass

from ai_infra_bench.utils.table import print_table
from ai_infra_bench.weight_selector import print_weight_file_list, resolve_weight_files

MIN_NAME_WIDTH = 60
SHAPE_WIDTH = 24
DTYPE_WIDTH = 20
NUMEL_WIDTH = 16
ROUTED_EXPERT_PATTERN = re.compile(r"\.(?:mlp|ffn)\.experts\.\d+\.")
SHARED_EXPERT_PATTERN = re.compile(r"\.(?:mlp|ffn)\.shared_experts?\.")
# N-gram memory modules: Gemma PLE (``*.ple.*``) and DeepSeek Engram
# (``layers.N.engram.*``). Matched before the embedding pattern because the
# Engram lookup table is stored as ``engram.embed.weight``.
NGRAM_PLE_PATTERN = re.compile(r"(?:^|\.)(?:ple|engram)\.")
MTP_PATTERN = re.compile(r"(?:^|\.)mtp\.")
LAYER_INDEX_PATTERN = re.compile(r"(?:^|\.)layers\.(\d+)\.")
VISION_PATTERN = re.compile(r"(?:^|\.)(?:visual|vision_model|vision_tower|vision)\.")
EMBEDDING_LM_HEAD_PATTERN = re.compile(
    r"(?:^|\.)(?:embed|embed_tokens|word_embeddings|wte|head|lm_head)\."
)
# Block/channel quantization scales stored next to a quantized ``.weight``
# (DeepSeek FP8/FP4 ``.scale``/``.weight_scale_inv``, ModelOpt ``.weight_scale``/
# ``.weight_scale_2``/``.input_scale``). They are checkpoint metadata, not model
# parameters, so official parameter counts exclude them.
QUANT_SCALE_PATTERN = re.compile(
    r"\.(?:scale|scale_inv|weight_scale|weight_scale_2|weight_scale_inv|input_scale)$"
)


@dataclass
class ParameterStats:
    total: int = 0
    routed_experts: int = 0
    shared_experts: int = 0
    ngram_ple: int = 0
    embedding_lm_head: int = 0
    mtp: int = 0
    mtp_routed_experts: int = 0
    mtp_shared_experts: int = 0
    vision: int = 0
    quant_scales: int = 0


def is_quant_scale(key):
    return QUANT_SCALE_PATTERN.search(key) is not None


def language_model_config(config):
    """Expose nested ``text_config`` fields alongside top-level config keys."""
    if not isinstance(config, dict):
        return {}
    text_config = config.get("text_config", {})
    if isinstance(text_config, dict):
        return text_config | config
    return config


def nextn_layer_indices(config):
    """Return transformer layer indices that store nextn (MTP) weights.

    DeepSeek and GLM checkpoints keep ``num_nextn_predict_layers`` extra
    layers after ``num_hidden_layers``, for example ``layers.45.*`` when
    ``num_hidden_layers`` is 45 and ``num_nextn_predict_layers`` is 1.
    Those tensors do not use the ``mtp.*`` namespace.
    """
    config = language_model_config(config)
    num_hidden_layers = config.get("num_hidden_layers")
    num_nextn_layers = config.get("num_nextn_predict_layers")
    if (
        not isinstance(num_hidden_layers, int)
        or num_hidden_layers < 0
        or not isinstance(num_nextn_layers, int)
        or num_nextn_layers <= 0
    ):
        return frozenset()
    return frozenset(range(num_hidden_layers, num_hidden_layers + num_nextn_layers))


def is_mtp_parameter(key, nextn_layers=()):
    if MTP_PATTERN.search(key):
        return True
    if not nextn_layers:
        return False
    match = LAYER_INDEX_PATTERN.search(key)
    return match is not None and int(match.group(1)) in nextn_layers


def update_parameter_stats(state_dict, stats, items=None, model_config=None):
    items = get_tensor_items(state_dict) if items is None else items
    nextn_layers = nextn_layer_indices(model_config)
    for key, value in items:
        if is_quant_scale(key):
            stats.quant_scales += value.numel()
            continue
        numel = value.numel() * (
            2 if is_packed_fp4_weight(key, value, state_dict, model_config) else 1
        )
        stats.total += numel
        if NGRAM_PLE_PATTERN.search(key):
            stats.ngram_ple += numel
        elif is_mtp_parameter(key, nextn_layers):
            stats.mtp += numel
            if ROUTED_EXPERT_PATTERN.search(key):
                stats.mtp_routed_experts += numel
            elif SHARED_EXPERT_PATTERN.search(key):
                stats.mtp_shared_experts += numel
        elif VISION_PATTERN.search(key):
            stats.vision += numel
        elif EMBEDDING_LM_HEAD_PATTERN.search(key):
            stats.embedding_lm_head += numel
        elif ROUTED_EXPERT_PATTERN.search(key):
            stats.routed_experts += numel
        elif SHARED_EXPERT_PATTERN.search(key):
            stats.shared_experts += numel


def moe_routing(config):
    """Return the configured active and total routed-expert counts."""
    config = language_model_config(config)
    n_routed = config.get("n_routed_experts")
    if n_routed is None:
        n_routed = config.get("num_experts")
    n_active_routed = config.get("num_experts_per_tok", 1)
    if (
        not isinstance(n_routed, int)
        or n_routed <= 0
        or not isinstance(n_active_routed, int)
        or n_active_routed < 0
        or n_active_routed > n_routed
    ):
        return None

    return n_active_routed, n_routed


def moe_activated_parameter_count(total, routed_experts, config):
    """Apply the configured MoE routing fraction to one parameter group."""
    if routed_experts == 0:
        return total

    routing = moe_routing(config)
    if routing is None:
        return None
    n_active_routed, n_routed = routing

    return round(total - routed_experts + routed_experts * n_active_routed / n_routed)


def format_routed_expert_activation_ratio(stats, config):
    routed_experts = stats.routed_experts + stats.mtp_routed_experts
    if routed_experts == 0:
        return "N/A"

    routing = moe_routing(config)
    if routing is None:
        return "N/A"
    n_active_routed, n_routed = routing
    return f"{n_active_routed} / {n_routed} ({n_active_routed / n_routed:.2%})"


def activated_parameter_count(stats, config):
    """Estimate activated parameters in the main language-model backbone.

    N-gram/PLE tables, token embeddings, the output head, MTP, and vision are
    reported separately. Shared experts remain part of the backbone total;
    routed experts are reduced to the configured per-token routing fraction.
    """
    backbone_total = lm_backbone_parameter_count(stats)
    return moe_activated_parameter_count(
        backbone_total,
        stats.routed_experts,
        config,
    )


def lm_backbone_parameter_count(stats):
    return (
        stats.total
        - stats.ngram_ple
        - stats.embedding_lm_head
        - stats.mtp
        - stats.vision
    )


def mtp_activated_parameter_count(stats, config):
    """Estimate activation when optional MTP, nextn, or DSpark weights are used.

    DeepSeek DSpark stages use the ``mtp.<stage>.*`` checkpoint namespace.
    GLM and DeepSeek nextn layers are extra ``layers.N.*`` tensors identified
    from ``num_nextn_predict_layers``. Both are counted in ``stats.mtp``.
    """
    return moe_activated_parameter_count(
        stats.mtp,
        stats.mtp_routed_experts,
        config,
    )


def speculative_module_name(stats, config):
    if stats.mtp == 0:
        return "None detected"

    merged = language_model_config(config)
    if merged.get("dspark_block_size") or merged.get("dspark_target_layer_ids"):
        return "DSpark"
    return "MTP"


def format_parameter_count(value):
    if value is None:
        return "N/A"
    return f"{value / 1_000_000_000:.2f}B ({value:,})"


def load_model_config(model_dir):
    try:
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as stream:
            config = json.load(stream)
    except (OSError, json.JSONDecodeError):
        return {}
    return config if isinstance(config, dict) else {}


def get_tensor_items(state_dict):
    torch = sys.modules.get("torch")
    return [
        (key, value)
        for key, value in state_dict.items()
        if isinstance(value, TensorInfo)
        or (torch is not None and isinstance(value, torch.Tensor))
    ]


def compile_regex(pattern):
    return re.compile(re.escape(pattern))


def format_shape(value):
    return "scalar (0-D)" if value.ndim == 0 else str(tuple(value.shape))


def format_scalar(value):
    item = value.item()
    return f"{item:.9g}" if isinstance(item, (float, complex)) else str(item)


def is_modelopt_nvfp4_weight(key, value, state_dict):
    """Detect ModelOpt NVFP4 weights without treating every uint8 tensor as FP4."""
    if (
        str(value.dtype) not in ("U8", "torch.uint8")
        or value.ndim == 0
        or not key.endswith(".weight")
    ):
        return False

    prefix = key.removesuffix(".weight")
    return (
        f"{prefix}.weight_scale" in state_dict
        and f"{prefix}.weight_scale_2" in state_dict
    )


def is_configured_expert_fp4_weight(key, value, model_config):
    """Detect packed expert FP4 weights declared by the model config."""
    model_config = language_model_config(model_config)
    expert_dtype = model_config.get("expert_dtype")
    return (
        isinstance(expert_dtype, str)
        and expert_dtype.lower() == "fp4"
        and str(value.dtype) in ("I8", "U8", "torch.int8", "torch.uint8")
        and value.ndim > 0
        and key.endswith(".weight")
        and ROUTED_EXPERT_PATTERN.search(key) is not None
    )


def is_packed_fp4_weight(key, value, state_dict, model_config=None):
    return is_modelopt_nvfp4_weight(
        key, value, state_dict
    ) or is_configured_expert_fp4_weight(key, value, model_config)


def tensor_details(key, value, state_dict, model_config=None):
    if value.ndim == 0:
        return f"value={format_scalar(value)}; scalar contains 1 element"

    if value.numel() == 0:
        return "EMPTY tensor: contains 0 elements"

    if is_modelopt_nvfp4_weight(key, value, state_dict):
        logical_shape = list(value.shape)
        logical_shape[-1] *= 2
        return (
            "ModelOpt NVFP4 packed: 2 FP4 values/uint8; "
            f"logical_shape={tuple(logical_shape)}"
        )

    if is_configured_expert_fp4_weight(key, value, model_config):
        logical_shape = list(value.shape)
        logical_shape[-1] *= 2
        return (
            "Packed expert FP4: 2 FP4 values/int8; "
            f"logical_shape={tuple(logical_shape)}"
        )

    return ""


def print_weight_summary(
    state_dict,
    name_filter=None,
    path=None,
    parameter_stats=None,
    model_config=None,
):
    items = get_tensor_items(state_dict)
    displayed_items = [
        item for item in items if name_filter is None or name_filter.search(item[0])
    ]
    total_bytes = sum(value.numel() * value.element_size() for _, value in items)
    if parameter_stats is not None:
        update_parameter_stats(state_dict, parameter_stats, items, model_config)

    # A name filter is often used across sharded checkpoints. Keep shards with
    # no matching tensors out of the per-file report while retaining their
    # tensors in the overall totals.
    if name_filter is not None and not displayed_items:
        return len(items), total_bytes

    if path is not None:
        print(f"\n🔍 Loading weights from: {path}")

    rows = [
        (key, value, tensor_details(key, value, state_dict, model_config))
        for key, value in displayed_items
    ]
    name_width = max(
        MIN_NAME_WIDTH,
        max((len(key) for key, _ in displayed_items), default=len("Layer Name")),
    )
    details_width = max(
        len("Details"),
        max((len(details) for _, _, details in rows), default=0),
    )
    line_width = (
        name_width + SHAPE_WIDTH + DTYPE_WIDTH + NUMEL_WIDTH + details_width + 5
    )

    print("\n📊 Weight Summary:")
    print("-" * line_width)
    print(
        f"{'Layer Name':<{name_width}} "
        f"{'Shape':<{SHAPE_WIDTH}} "
        f"{'Dtype':<{DTYPE_WIDTH}} "
        f"{'Numel':>{NUMEL_WIDTH}}  Details"
    )
    print("-" * line_width)
    for key, value, details in rows:
        print(
            f"{key:<{name_width}} "
            f"{format_shape(value):<{SHAPE_WIDTH}} "
            f"{str(value.dtype):<{DTYPE_WIDTH}} "
            f"{value.numel():>{NUMEL_WIDTH},}  {details}"
        )
    print("-" * line_width)
    print(f"Stored tensor elements: {sum(value.numel() for _, value in items):,}")
    if name_filter is not None:
        print(f"Displayed tensors: {len(displayed_items):,} / {len(items):,}")

    return len(items), total_bytes


@dataclass
class TensorInfo:
    """Only metadata and scalar values are needed for a weight summary."""

    shape: tuple
    dtype: str
    scalar: object = None

    @property
    def ndim(self):
        return len(self.shape)

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        # Safetensors dtype names encode their bit width (except BOOL).
        if self.dtype == "BOOL":
            return 1
        return int(re.search(r"\d+", self.dtype).group()) // 8

    def item(self):
        return self.scalar


def load_file(path):
    try:
        import ml_dtypes  # Registers BF16/FP8 NumPy dtypes for scalar values.
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError(
            'Safetensors inspection requires: pip install "ai-infra-bench[weight]"'
        ) from exc

    with safe_open(path, framework="np") as stream:
        result = {}
        for key in stream.keys():
            tensor = stream.get_slice(key)
            shape = tuple(tensor.get_shape())
            result[key] = TensorInfo(
                shape,
                tensor.get_dtype(),
                stream.get_tensor(key).item() if not shape else None,
            )
        return result


def load_bin_file(path):
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch .bin checkpoints require torch; install torch or use safetensors."
        ) from exc
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        # Compatibility with PyTorch versions that do not support weights_only.
        return torch.load(path, map_location="cpu")


def inspect_weight_files(
    weight_files,
    loader,
    name_filter=None,
    parameter_stats=None,
    model_config=None,
):
    total_tensors = 0
    total_bytes = 0

    for path in weight_files:
        state_dict = loader(path)
        num_tensors, file_bytes = print_weight_summary(
            state_dict,
            name_filter,
            path,
            parameter_stats,
            model_config,
        )
        total_tensors += num_tensors
        total_bytes += file_bytes

    return total_tensors, total_bytes


def _print_summary_tables(
    stats, config, num_files, available_files, total_tensors, total_bytes
):
    fmt = format_parameter_count
    print_table(
        "Model Parameters",
        [
            ["Metric", "Value"],
            ["Total parameters", fmt(stats.total)],
            ["LM backbone parameters", fmt(lm_backbone_parameter_count(stats))],
            [
                "Activated parameters (LM backbone)",
                fmt(activated_parameter_count(stats, config)),
            ],
            ["N-gram (PLE/Engram) parameters", fmt(stats.ngram_ple)],
            ["Embedding/LM head parameters", fmt(stats.embedding_lm_head)],
            ["Vision parameters", fmt(stats.vision)],
            ["Quantization scale elements (excluded)", fmt(stats.quant_scales)],
        ],
    )
    print_table(
        "MoE Parameters",
        [
            ["Metric", "Value"],
            ["Routed expert parameters (LM backbone)", fmt(stats.routed_experts)],
            ["Routed expert parameters (speculative)", fmt(stats.mtp_routed_experts)],
            [
                "Routed expert parameters (total)",
                fmt(stats.routed_experts + stats.mtp_routed_experts),
            ],
            [
                "Routed expert activation ratio",
                format_routed_expert_activation_ratio(stats, config),
            ],
            ["Shared expert parameters (LM backbone)", fmt(stats.shared_experts)],
            ["Shared expert parameters (speculative)", fmt(stats.mtp_shared_experts)],
            [
                "Shared expert parameters (total)",
                fmt(stats.shared_experts + stats.mtp_shared_experts),
            ],
        ],
    )
    print_table(
        "Speculative Parameters",
        [
            ["Metric", "Value"],
            ["Module", speculative_module_name(stats, config)],
            ["Parameters", fmt(stats.mtp)],
            [
                "Activated parameters (when enabled)",
                fmt(mtp_activated_parameter_count(stats, config)),
            ],
        ],
    )
    checkpoint_rows = [
        ["Metric", "Value"],
        ["Num of weight files", f"{num_files:,}"],
    ]
    if available_files is not None:
        checkpoint_rows.append(["Available safetensors files", f"{available_files:,}"])
    checkpoint_rows.extend(
        [
            ["Num of tensors", f"{total_tensors:,}"],
            ["Total storage bytes", f"{total_bytes:,}"],
            ["Total storage size", f"{total_bytes / 1024**3:.2f} GiB"],
        ]
    )
    print_table("Checkpoint Summary", checkpoint_rows)


def download_from_hub(
    model_path=None,
    cache_dir=None,
    max_checkpoints=-1,
    name_filter=None,
    safetensors=None,
    list_files=False,
):
    selection = resolve_weight_files(
        model_path=model_path,
        cache_dir=cache_dir,
        max_checkpoints=max_checkpoints,
        safetensors=safetensors,
        list_files=list_files,
    )
    if list_files:
        total = (
            selection.total_available
            if (safetensors is not None or max_checkpoints != -1)
            else None
        )
        print_weight_file_list(selection.files, selection.config_dir, total)
        return

    if selection.is_single_file:
        print(f"\n📦 Inspecting weight file: {selection.display_source}\n")
    elif selection.display_source is not None:
        print(f"\n📦 Model downloaded to: {selection.display_source}\n")

    if safetensors is not None:
        count = (
            f"{len(selection.files):,} / {selection.total_available:,}"
            if selection.total_available > len(selection.files)
            else f"{len(selection.files):,}"
        )
        print(f"🎯 Selected {count} safetensors file(s)\n")

    loader = load_file if selection.format == "safetensors" else load_bin_file
    config = load_model_config(selection.config_dir) if selection.config_dir else {}
    stats = ParameterStats()
    total_tensors, total_bytes = inspect_weight_files(
        selection.files, loader, name_filter, stats, config
    )
    _print_summary_tables(
        stats,
        config,
        num_files=len(selection.files),
        available_files=(
            selection.total_available
            if safetensors is not None
            and selection.total_available > len(selection.files)
            else None
        ),
        total_tensors=total_tensors,
        total_bytes=total_bytes,
    )


def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="aib check-weight",
        description="Inspect PyTorch or safetensors model weights.",
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help=(
            "Model directory, single .safetensors/.bin file, or Hugging Face repo ID "
            "(positional shorthand for --model-path/--path)."
        ),
    )
    parser.add_argument(
        "-p",
        "--model-path",
        "--path",
        dest="model_path",
        type=str,
        default=None,
        help="Model directory, single .safetensors/.bin file, or Hugging Face repo ID.",
    )
    parser.add_argument(
        "-s",
        "--safetensors",
        "--shards",
        "--files",
        dest="safetensors",
        nargs="+",
        action="extend",
        default=None,
        metavar="SPEC",
        help=(
            "Select specific .safetensors file(s) to inspect. Accepts shard "
            "numbers/ranges (e.g. '1', '1-3', '1-10:2', '160-', 'first', 'last'), "
            "filenames, file paths, glob patterns (e.g. '*00001*'), or substrings; "
            "supports space-separated, comma-separated, or repeated values."
        ),
    )
    parser.add_argument(
        "-l",
        "--list-safetensors",
        "--list-files",
        dest="list_files",
        action="store_true",
        help="List available or selected weight files without loading tensor metadata.",
    )
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--max-checkpoints", type=int, default=-1)
    parser.add_argument(
        "--name-filter",
        type=compile_regex,
        default=None,
        help="Only display tensor names containing this literal filter string.",
    )
    args = parser.parse_args(argv)
    if args.target and args.model_path:
        parser.error(
            "specify model path either positionally or via --model-path/--path, not both."
        )
    if args.target:
        args.model_path = args.target
    if not args.model_path and not args.safetensors and not args.list_files:
        parser.error(
            "provide a model path (positional or --model-path/--path), "
            "--safetensors, or --list-files."
        )
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        download_from_hub(
            args.model_path,
            cache_dir=args.cache_dir,
            max_checkpoints=args.max_checkpoints,
            name_filter=args.name_filter,
            safetensors=args.safetensors,
            list_files=args.list_files,
        )
    except (FileNotFoundError, ValueError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    main()
