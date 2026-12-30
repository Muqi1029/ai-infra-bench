import json
import re

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("huggingface_hub")
pytest.importorskip("safetensors")
from safetensors.torch import save_file

from ai_infra_bench.check_weight import (
    ParameterStats,
    activated_parameter_count,
    compile_regex,
    download_from_hub,
    format_routed_expert_activation_ratio,
    inspect_weight_files,
    lm_backbone_parameter_count,
    mtp_activated_parameter_count,
    nextn_layer_indices,
    parse_args,
    print_weight_summary,
    speculative_module_name,
    update_parameter_stats,
)
from ai_infra_bench.weight_selector import (
    extract_shard_numbers,
    select_safetensors_files,
)


def test_name_filter_treats_dots_as_literal_characters():
    name_filter = compile_regex("layers.1")

    assert name_filter.search("model.layers.1.weight")
    assert not name_filter.search("model.layersX1.weight")


def test_inspect_weight_files_skips_unmatched_shards(capsys):
    state_dicts = {
        "first.safetensors": {
            "model.layers.0.weight": torch.zeros(2, 2),
        },
        "second.safetensors": {
            "model.layers.1.weight": torch.zeros(3, 3),
        },
    }

    totals = inspect_weight_files(
        list(state_dicts),
        state_dicts.__getitem__,
        name_filter=re.compile(r"layers\.1"),
    )

    output = capsys.readouterr().out
    assert "first.safetensors" not in output
    assert "Displayed tensors: 0 / 1" not in output
    assert "second.safetensors" in output
    assert "model.layers.1.weight" in output
    assert totals == (2, 13 * torch.zeros(1).element_size())


def test_print_weight_summary_keeps_unfiltered_output(capsys):
    state_dict = {"model.weight": torch.zeros(2, 2)}

    print_weight_summary(state_dict)

    output = capsys.readouterr().out
    assert "Weight Summary" in output
    assert "model.weight" in output
    assert "Stored tensor elements: 4" in output


def test_final_summary_separates_optional_parameter_groups(tmp_path, capsys):
    save_file(
        {
            "model.layers.0.ple.ple_embedding.weight": torch.zeros(2, 5),
            "model.layers.0.input_layernorm.weight": torch.zeros(4),
            "model.embed_tokens.weight": torch.zeros(3),
            "lm_head.weight": torch.zeros(5),
            "mtp.layers.0.input_layernorm.weight": torch.zeros(6),
            "model.visual.blocks.0.weight": torch.zeros(7),
        },
        tmp_path / "model.safetensors",
    )

    download_from_hub(str(tmp_path))

    output = capsys.readouterr().out
    assert "Model Parameters" in output
    assert "MoE Parameters" in output
    assert "Speculative Parameters" in output
    assert "Checkpoint Summary" in output
    assert "Activated parameters (LM backbone)" in output
    assert "Routed expert parameters (LM backbone)" in output
    assert "Routed expert parameters (speculative)" in output
    assert "Routed expert parameters (total)" in output
    assert "Routed expert activation ratio" in output
    assert "Shared expert parameters (LM backbone)" in output
    assert "Shared expert parameters (speculative)" in output
    assert "Shared expert parameters (total)" in output
    assert "N-gram (PLE/Engram) parameters" in output
    assert "Embedding/LM head parameters" in output
    assert "Activated parameters (when enabled)" in output
    assert "Vision parameters" in output
    assert "0.00B (10)" in output


def test_activated_parameter_count_uses_nested_moe_config():
    stats = ParameterStats(total=16, routed_experts=4, shared_experts=2)
    config = {
        "text_config": {
            "n_routed_experts": 2,
            "n_shared_experts": 1,
            "num_experts_per_tok": 1,
        }
    }

    assert activated_parameter_count(stats, config) == 14


def test_activated_parameter_count_for_dense_model_is_total():
    stats = ParameterStats(total=16)

    assert activated_parameter_count(stats, {}) == 16


def test_activated_parameter_count_excludes_ngram_ple_parameters():
    stats = ParameterStats(
        total=26,
        routed_experts=4,
        shared_experts=2,
        ngram_ple=10,
    )
    config = {"n_routed_experts": 2, "num_experts_per_tok": 1}

    assert activated_parameter_count(stats, config) == 14


def test_main_and_mtp_activation_are_calculated_separately():
    stats = ParameterStats(
        total=100,
        routed_experts=20,
        ngram_ple=10,
        embedding_lm_head=8,
        mtp=30,
        mtp_routed_experts=20,
        mtp_shared_experts=2,
        vision=12,
    )
    config = {"n_routed_experts": 2, "num_experts_per_tok": 1}

    assert activated_parameter_count(stats, config) == 30
    assert lm_backbone_parameter_count(stats) == 40
    assert mtp_activated_parameter_count(stats, config) == 20
    assert format_routed_expert_activation_ratio(stats, config) == "1 / 2 (50.00%)"


def test_speculative_module_name_detects_dspark_from_config():
    stats = ParameterStats(mtp=1)

    assert speculative_module_name(stats, {}) == "MTP"
    assert speculative_module_name(stats, {"dspark_block_size": 5}) == "DSpark"
    assert (
        speculative_module_name(ParameterStats(), {"dspark_block_size": 5})
        == "None detected"
    )


def test_activated_parameter_count_uses_num_experts_and_detected_shared_expert():
    stats = ParameterStats(total=16, routed_experts=4, shared_experts=2)
    config = {
        "text_config": {
            "num_experts": 2,
            "num_experts_per_tok": 1,
        }
    }

    assert activated_parameter_count(stats, config) == 14


def test_activated_parameter_count_rejects_invalid_routing_values():
    stats = ParameterStats(total=16, routed_experts=4)

    assert (
        activated_parameter_count(
            stats,
            {"n_routed_experts": 2, "num_experts_per_tok": 3},
        )
        is None
    )


def test_update_parameter_stats_classifies_expert_tensors():
    state_dict = {
        "model.layers.0.mlp.experts.0.up_proj.weight": torch.zeros(2, 3),
        "model.layers.0.mlp.shared_expert.up_proj.weight": torch.zeros(2),
        "model.layers.0.mlp.shared_experts.up_proj.weight": torch.zeros(2),
        "layers.0.ffn.experts.0.w1.weight": torch.zeros(2, 3),
        "layers.0.ffn.shared_experts.w1.weight": torch.zeros(2),
        "model.layers.1.ple.ple_embedding.weight": torch.zeros(2, 5),
        "layers.1.engram.embed.weight": torch.zeros(3, 2),
        "layers.1.engram.wkv.weight": torch.zeros(4),
        "layers.1.engram.q_weight": torch.zeros(1),
        "model.embed_tokens.weight": torch.zeros(3),
        "lm_head.weight": torch.zeros(5),
        "mtp.layers.0.mlp.experts.0.up_proj.weight": torch.zeros(2, 3),
        "mtp.layers.0.mlp.shared_expert.up_proj.weight": torch.zeros(2),
        "mtp.0.ffn.experts.0.w1.weight": torch.zeros(2, 3),
        "mtp.0.ffn.shared_experts.w1.weight": torch.zeros(2),
        "model.visual.blocks.0.attn.proj.weight": torch.zeros(7),
        "vision.blocks.0.attn.wo.weight": torch.zeros(3),
        "vision.norm.weight": torch.zeros(2),
        "model.layers.0.input_layernorm.weight": torch.zeros(4),
    }
    stats = ParameterStats()

    update_parameter_stats(state_dict, stats)

    assert stats == ParameterStats(
        total=79,
        routed_experts=12,
        shared_experts=6,
        ngram_ple=21,
        embedding_lm_head=8,
        mtp=16,
        mtp_routed_experts=12,
        mtp_shared_experts=4,
        vision=12,
    )


def test_nextn_layer_indices_reads_nested_text_config():
    assert nextn_layer_indices(
        {
            "text_config": {
                "num_hidden_layers": 45,
                "num_nextn_predict_layers": 1,
            }
        }
    ) == frozenset({45})
    assert nextn_layer_indices(
        {"num_hidden_layers": 2, "num_nextn_predict_layers": 2}
    ) == frozenset({2, 3})
    assert nextn_layer_indices({"num_hidden_layers": 45}) == frozenset()


def test_update_parameter_stats_classifies_nextn_layers_from_config():
    state_dict = {
        "model.language_model.layers.44.input_layernorm.weight": torch.zeros(4),
        "model.language_model.layers.44.mlp.experts.0.up_proj.weight": torch.zeros(
            2, 2
        ),
        "model.language_model.layers.45.eh_proj.weight": torch.zeros(8),
        "model.language_model.layers.45.enorm.weight": torch.zeros(3),
        "model.language_model.layers.45.hnorm.weight": torch.zeros(3),
        "model.language_model.layers.45.mlp.experts.0.up_proj.weight": torch.zeros(
            2, 3
        ),
        "model.language_model.layers.45.mlp.shared_experts.up_proj.weight": torch.zeros(
            2
        ),
        "model.language_model.layers.45.shared_head.norm.weight": torch.zeros(5),
        "model.language_model.layers.450.input_layernorm.weight": torch.zeros(7),
    }
    config = {
        "text_config": {
            "num_hidden_layers": 45,
            "num_nextn_predict_layers": 1,
        }
    }
    stats = ParameterStats()

    update_parameter_stats(state_dict, stats, model_config=config)

    assert stats == ParameterStats(
        total=42,
        routed_experts=4,
        mtp=27,
        mtp_routed_experts=6,
        mtp_shared_experts=2,
    )


def test_update_parameter_stats_ignores_nextn_layers_without_config():
    state_dict = {
        "model.language_model.layers.45.eh_proj.weight": torch.zeros(8),
        "model.language_model.layers.45.mlp.experts.0.up_proj.weight": torch.zeros(
            2, 3
        ),
    }
    stats = ParameterStats()

    update_parameter_stats(state_dict, stats)

    assert stats == ParameterStats(total=14, routed_experts=6)


def test_nextn_layers_are_reported_as_speculative_parameters(tmp_path, capsys):
    save_file(
        {
            "model.language_model.layers.0.input_layernorm.weight": torch.zeros(4),
            "model.language_model.layers.1.eh_proj.weight": torch.zeros(6),
            "model.language_model.layers.1.mlp.experts.0.up_proj.weight": torch.zeros(
                2, 3
            ),
        },
        tmp_path / "model.safetensors",
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "text_config": {
                    "num_hidden_layers": 1,
                    "num_nextn_predict_layers": 1,
                    "n_routed_experts": 2,
                    "num_experts_per_tok": 1,
                }
            }
        )
    )

    download_from_hub(str(tmp_path))

    output = capsys.readouterr().out
    assert "Speculative Parameters" in output
    assert "MTP" in output
    assert "None detected" not in output
    assert "0.00B (4)" in output
    assert "0.00B (12)" in output
    assert "0.00B (9)" in output


def test_update_parameter_stats_expands_packed_nvfp4_weights():
    state_dict = {
        "model.weight": torch.zeros(3, dtype=torch.uint8),
        "model.weight_scale": torch.ones(1),
        "model.weight_scale_2": torch.ones(1),
    }
    stats = ParameterStats()

    update_parameter_stats(state_dict, stats)

    assert stats.total == 6
    assert stats.quant_scales == 2


def test_update_parameter_stats_excludes_quantization_scales():
    state_dict = {
        "layers.1.engram.embed.weight": torch.zeros(4, 2),
        "layers.1.engram.embed.scale": torch.zeros(4, 1),
        "layers.0.attn.wq_a.weight": torch.zeros(4),
        "layers.0.attn.wq_a.scale": torch.zeros(2),
        "model.layers.0.mlp.down_proj.weight_scale_inv": torch.zeros(3),
        "model.layers.0.mlp.down_proj.input_scale": torch.zeros(1),
        "model.layers.0.mlp.down_proj.weight": torch.zeros(5),
    }
    stats = ParameterStats()

    update_parameter_stats(state_dict, stats)

    assert stats == ParameterStats(total=17, ngram_ple=8, quant_scales=10)


def test_update_parameter_stats_expands_configured_expert_fp4_weights(capsys):
    state_dict = {
        "mtp.0.ffn.experts.0.w1.weight": torch.zeros(3, dtype=torch.int8),
        "mtp.0.ffn.experts.0.w1.scale": torch.ones(1),
    }
    config = {"expert_dtype": "fp4"}
    stats = ParameterStats()

    update_parameter_stats(state_dict, stats, model_config=config)
    print_weight_summary(state_dict, model_config=config)

    assert stats.total == 6
    assert stats.mtp == 6
    assert stats.mtp_routed_experts == 6
    assert stats.quant_scales == 1
    assert "Packed expert FP4" in capsys.readouterr().out


def _create_sharded_checkpoint(model_dir):
    model_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        {"model.layers.0.input_layernorm.weight": torch.zeros(4)},
        model_dir / "model-00001-of-00003.safetensors",
    )
    save_file(
        {"model.layers.1.mlp.experts.0.up_proj.weight": torch.zeros(2, 3)},
        model_dir / "model-00002-of-00003.safetensors",
    )
    save_file(
        {"mtp.layers.0.input_layernorm.weight": torch.zeros(5)},
        model_dir / "model-00003-of-00003.safetensors",
    )
    (model_dir / "config.json").write_text(
        json.dumps({"n_routed_experts": 2, "num_experts_per_tok": 1}),
        encoding="utf-8",
    )


def test_single_file_path_loads_parent_config_and_validates(tmp_path, capsys):
    _create_sharded_checkpoint(tmp_path)
    shard = tmp_path / "model-00002-of-00003.safetensors"

    download_from_hub(str(shard))
    output = capsys.readouterr().out
    assert "Inspecting weight file:" in output
    assert "model-00002-of-00003.safetensors" in output
    assert "model-00001-of-00003.safetensors" not in output
    assert "1 / 2 (50.00%)" in output
    assert "0.00B (6)" in output

    with pytest.raises(ValueError, match="cannot be used when --model-path"):
        download_from_hub(str(shard), safetensors=["1"])
    with pytest.raises(ValueError, match="Unsupported weight file"):
        download_from_hub(str(tmp_path / "config.json"))
    with pytest.raises(FileNotFoundError, match="Model path not found"):
        download_from_hub(str(tmp_path / "missing.safetensors"))


@pytest.mark.parametrize(
    ("selectors", "expected_indices"),
    [
        (["3"], [2]),
        (["00003,1"], [2, 0]),
        (["1-2"], [0, 1]),
        (["1-3:2"], [0, 2]),
        (["2-"], [1, 2]),
        (["first,last"], [0, 2]),
        (["*0000[1-2]*"], [0, 1]),
        (["model-00002-of-00003"], [1]),
    ],
)
def test_select_safetensors_patterns_and_shard_ranges(
    tmp_path, selectors, expected_indices
):
    _create_sharded_checkpoint(tmp_path)
    shards = [str(tmp_path / f"model-0000{i}-of-00003.safetensors") for i in (1, 2, 3)]
    assert select_safetensors_files(shards, selectors, base_dir=str(tmp_path)) == [
        shards[i] for i in expected_indices
    ]


@pytest.mark.parametrize(
    ("filenames", "expected_nums", "selector", "expected_names"),
    [
        (
            [
                "model_00001_of_00003.safetensors",
                "model_00002_of_00003.safetensors",
                "mtp.safetensors",
            ],
            {0: 1, 1: 2},
            "2",
            ["model_00002_of_00003.safetensors"],
        ),
        (
            [
                "consolidated.00.safetensors",
                "consolidated.01.safetensors",
                "consolidated.02.safetensors",
            ],
            {0: 0, 1: 1, 2: 2},
            "0,2",
            ["consolidated.00.safetensors", "consolidated.02.safetensors"],
        ),
        (
            [
                "mp_rank_00_model_states.safetensors",
                "mp_rank_01_model_states.safetensors",
                "mp_rank_02_model_states.safetensors",
            ],
            {0: 0, 1: 1, 2: 2},
            "1-2",
            [
                "mp_rank_01_model_states.safetensors",
                "mp_rank_02_model_states.safetensors",
            ],
        ),
        (
            ["shard_1.safetensors", "shard_10.safetensors", "shard_2.safetensors"],
            {0: 1, 1: 10, 2: 2},
            "1-10",
            ["shard_1.safetensors", "shard_2.safetensors", "shard_10.safetensors"],
        ),
        (
            ["alpha.safetensors", "beta.safetensors", "gamma.safetensors"],
            {0: 1, 1: 2, 2: 3},
            "2-3",
            ["beta.safetensors", "gamma.safetensors"],
        ),
    ],
)
def test_extract_shard_numbers_naming_conventions(
    tmp_path, filenames, expected_nums, selector, expected_names
):
    paths = [str(tmp_path / name) for name in filenames]
    shard_map, _ = extract_shard_numbers(paths)
    assert shard_map == {paths[idx]: num for idx, num in expected_nums.items()}
    assert select_safetensors_files(paths, [selector]) == [
        str(tmp_path / name) for name in expected_names
    ]


def test_select_safetensors_stem_priority_nested_direct_and_cwd(
    tmp_path, monkeypatch, capsys
):
    # Exact stem wins over substring and ignores unrelated cwd files (and bracket dirs).
    model_dir = tmp_path / "model[v1]"
    model_dir.mkdir()
    save_file({"a": torch.zeros(2)}, model_dir / "mtp.safetensors")
    save_file({"b": torch.zeros(3)}, model_dir / "mtp_extra.safetensors")
    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    (cwd_dir / "mtp").write_text("unrelated", encoding="utf-8")
    monkeypatch.chdir(cwd_dir)

    available = [
        str(model_dir / "mtp.safetensors"),
        str(model_dir / "mtp_extra.safetensors"),
    ]
    assert select_safetensors_files(available, ["mtp"], base_dir=str(model_dir)) == [
        str(model_dir / "mtp.safetensors")
    ]

    # Direct file paths (without model_path), nested subdirs, deduplication, and cwd default.
    ckpt_dir = tmp_path / "ckpt"
    _create_sharded_checkpoint(ckpt_dir)
    nested = ckpt_dir / "extra" / "shard.safetensors"
    nested.parent.mkdir()
    save_file({"nested.weight": torch.zeros(7)}, nested)

    shard1 = ckpt_dir / "model-00001-of-00003.safetensors"
    shard2 = ckpt_dir / "model-00002-of-00003.safetensors"
    download_from_hub(safetensors=[str(shard2), str(shard1), str(shard2)])
    direct_out = capsys.readouterr().out
    assert "Selected 2 safetensors file(s)" in direct_out
    assert "1 / 2 (50.00%)" in direct_out
    assert "0.00B (10)" in direct_out

    download_from_hub(str(ckpt_dir), safetensors=["extra/shard.safetensors"])
    assert "nested.weight" in capsys.readouterr().out

    download_from_hub(str(ckpt_dir), safetensors=["1-3"], max_checkpoints=2)
    trunc_out = capsys.readouterr().out
    assert "model-00002-of-00003.safetensors" in trunc_out
    assert "model-00003-of-00003.safetensors" not in trunc_out

    monkeypatch.chdir(ckpt_dir)
    download_from_hub(safetensors=["2,3"])
    cwd_out = capsys.readouterr().out
    assert "Selected 2 / 3 safetensors file(s)" in cwd_out
    assert "Available safetensors files" in cwd_out
    assert "0.00B (11)" in cwd_out


def test_select_safetensors_errors(tmp_path):
    _create_sharded_checkpoint(tmp_path)

    with pytest.raises(FileNotFoundError, match=r"Shards: 1\.\.3.*Available:"):
        download_from_hub(str(tmp_path), safetensors=["99"])
    with pytest.raises(ValueError, match="start > end"):
        download_from_hub(str(tmp_path), safetensors=["3-1"])
    with pytest.raises(ValueError, match="step must be >= 1"):
        download_from_hub(str(tmp_path), safetensors=["1-3:0"])
    with pytest.raises(ValueError, match="Expected a .safetensors file"):
        download_from_hub(str(tmp_path), safetensors=["config.json"])
    with pytest.raises(ValueError, match="not a directory"):
        download_from_hub(safetensors=[str(tmp_path)])

    bin_only = tmp_path / "bin_only"
    bin_only.mkdir()
    torch.save({"w": torch.zeros(2)}, bin_only / "pytorch_model.bin")
    with pytest.raises(FileNotFoundError, match=r"No \.safetensors files found"):
        download_from_hub(str(bin_only), safetensors=["pytorch_model"])


def test_list_files_and_hub_selective_download(tmp_path, monkeypatch, capsys):
    import huggingface_hub

    _create_sharded_checkpoint(tmp_path)

    # Local listing (all and filtered).
    download_from_hub(str(tmp_path), list_files=True)
    all_out = capsys.readouterr().out
    assert "Weight Files (3)" in all_out
    assert "Shard" in all_out
    assert "Checkpoint Summary" not in all_out

    download_from_hub(str(tmp_path), safetensors=["2"], list_files=True)
    filt_out = capsys.readouterr().out
    assert "Weight Files (1 / 3 selected)" in filt_out
    assert "model-00002-of-00003.safetensors" in filt_out
    assert "model-00001-of-00003.safetensors" not in filt_out

    # Remote listing and selective snapshot_download via HfApi.
    captured = {}

    def fake_snapshot_download(repo_id, cache_dir=None, allow_patterns=None):
        captured.update(
            repo_id=repo_id, cache_dir=cache_dir, allow_patterns=allow_patterns
        )
        return str(tmp_path)

    class FakeHfApi:
        def list_repo_files(self, repo_id):
            captured["listed_repo_id"] = repo_id
            return [
                "config.json",
                "model-00001-of-00003.safetensors",
                "model-00002-of-00003.safetensors",
                "model-00003-of-00003.safetensors",
            ]

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHfApi)

    download_from_hub("org/fake-model", safetensors=["2"], list_files=True)
    assert captured["listed_repo_id"] == "org/fake-model"
    assert "repo_id" not in captured
    assert "Weight Files (1 / 3 selected)" in capsys.readouterr().out

    download_from_hub(
        "org/fake-model", cache_dir="/tmp/hf-cache", safetensors=["first,last"]
    )
    hub_out = capsys.readouterr().out
    assert captured["repo_id"] == "org/fake-model"
    assert captured["cache_dir"] == "/tmp/hf-cache"
    assert captured["allow_patterns"] == [
        "config.json",
        "model-00001-of-00003.safetensors",
        "model-00003-of-00003.safetensors",
    ]
    assert "model-00001-of-00003.safetensors" in hub_out
    assert "model-00003-of-00003.safetensors" in hub_out
    assert "model-00002-of-00003.safetensors" not in hub_out


def test_parse_args_accepts_positional_short_flags_and_aliases():
    args = parse_args(["/models/demo", "-s", "1,3-5", "--shards", "last", "-l"])
    assert args.model_path == "/models/demo"
    assert args.safetensors == ["1,3-5", "last"]
    assert args.list_files is True

    assert (
        parse_args(["-p", "/models/demo", "--files", "1"]).model_path == "/models/demo"
    )
    assert parse_args(["-s", "/models/demo/a.safetensors"]).model_path is None
    assert parse_args(["-l"]).list_files is True

    for invalid in ([], ["/models/a", "--path", "/models/b"]):
        with pytest.raises(SystemExit) as exc:
            parse_args(invalid)
        assert exc.value.code == 2
