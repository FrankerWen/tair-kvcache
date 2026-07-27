import argparse
import json

import run_acc_bench_compare as acc


def make_args(actual_dir, **overrides):
    values = {
        "actual_dir": actual_dir,
        "attention_backend": "",
        "kv_cache_dtype": "",
        "aic_module_kv_cache_dtype": "FP8",
        "cuda_graph_enabled": None,
        "cuda_graph_padding_enabled": None,
        "cuda_graph_batch_sizes": None,
        "model_dir": "/tmp/model",
        "aic_database_path": "",
        "aic_database_mode": "HYBRID",
        "aic_device_name": "h100_sxm",
        "aic_prefill_scale_factor": 1.0,
        "aic_decode_scale_factor": 1.0,
        "aic_workload_distribution": "balanced",
        "aic_strict_workload_distribution": True,
        "aic_moe_backend": "",
        "aic_sim_accelerator_name": "NVIDIA H100 SXM",
        "sim_disk_read_bandwidth_gb": 4.0,
        "sim_disk_write_bandwidth_gb": 4.0,
        "sim_memory_read_bandwidth_gb": 64.0,
        "sim_memory_write_bandwidth_gb": 64.0,
        "tp_size": 1,
        "ep_size": 1,
        "dp_size": 1,
        "sglang_moe_a2a_backend": "none",
        "sglang_moe_runner_backend": "auto",
        "sim_data_type": "FP16",
        "aic_backend_version": "0.5.9",
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_acc_sim_config_inherits_replay_runtime_contract(tmp_path):
    actual_dir = tmp_path / "actual"
    actual_dir.mkdir()
    (actual_dir / "server.log").write_text(
        "ServerArgs(attention_backend='fa3', kv_cache_dtype='auto', "
        "disable_cuda_graph=False, disable_cuda_graph_padding=False, "
        "cuda_graph_bs=[1, 2, 4, 8, 12, 16, 24, 32])\n"
        "Using KV cache dtype: torch.bfloat16\n",
        encoding="utf-8",
    )
    args = make_args(actual_dir)

    runtime = acc.resolve_acc_aic_runtime_config(args)
    output = tmp_path / "sim_config.json"
    acc.write_sim_config(args, output, runtime)
    config = json.loads(output.read_text(encoding="utf-8"))

    assert config["predictor"]["module_kv_cache_data_type"] == "FP8"
    assert config["predictor"]["strict_workload_distribution"] is True
    assert config["scheduler"]["attention_backend"] == "fa3"
    assert config["scheduler"]["kv_cache_data_type"] == "BF16"
    assert config["scheduler"]["cuda_graph_enabled"] is True
    assert config["scheduler"]["cuda_graph_padding_enabled"] is True
    assert config["scheduler"]["cuda_graph_batch_sizes"] == [
        1,
        2,
        4,
        8,
        12,
        16,
        24,
        32,
    ]
