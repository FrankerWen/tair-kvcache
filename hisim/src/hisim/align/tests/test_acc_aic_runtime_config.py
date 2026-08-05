import argparse
import json
import sys

import run_acc_bench_compare as acc
import run_hisim_replay as replay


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


def make_server_args(**overrides):
    values = {
        "model_dir": "/tmp/model",
        "host": "127.0.0.1",
        "tp_size": 8,
        "ep_size": 8,
        "dp_size": 1,
        "sglang_moe_a2a_backend": "none",
        "sglang_moe_runner_backend": "triton",
        "load_format": "auto",
        "mem_fraction_static": "0.91",
        "max_total_tokens": "816792",
        "chunked_prefill_size": "8192",
        "sglang_random_seed": 1,
        "disable_overlap_schedule": False,
        "disable_cuda_graph": False,
        "cuda_graph_max_bs": 64,
        "sglang_ep_dispatch_algorithm": "",
        "init_expert_location": "",
        "expert_distribution_recorder_mode": "",
        "expert_distribution_recorder_buffer_size": "",
        "enable_expert_distribution_metrics": False,
        "sglang_disable_shared_experts_fusion": True,
        "sglang_enable_flashinfer_allreduce_fusion": True,
        "ingress_envelope_mode": "off",
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def option_value(command, option):
    return command[command.index(option) + 1]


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


def test_acc_simulation_separates_framework_and_predictor_topology(tmp_path):
    actual_dir = tmp_path / "actual"
    actual_dir.mkdir()
    (actual_dir / "server.log").write_text(
        "ServerArgs(attention_backend='fa3', kv_cache_dtype='auto', "
        "disable_cuda_graph=True, disable_cuda_graph_padding=False, "
        "cuda_graph_bs=[])\nUsing KV cache dtype: torch.bfloat16\n",
        encoding="utf-8",
    )
    config_args = make_args(actual_dir, tp_size=8, ep_size=8, dp_size=1)
    runtime = acc.resolve_acc_aic_runtime_config(config_args)
    output = tmp_path / "sim_config.json"
    acc.write_sim_config(config_args, output, runtime)
    config = json.loads(output.read_text(encoding="utf-8"))

    framework_command = acc.simulation_server_args(make_server_args(), 31022)

    assert option_value(framework_command, "--tp-size") == "1"
    assert option_value(framework_command, "--ep-size") == "1"
    assert option_value(framework_command, "--dp-size") == "1"
    assert config["scheduler"]["tp_size"] == 8
    assert config["scheduler"]["ep_size"] == 8
    assert config["scheduler"]["dp_size"] == 1


def test_acc_simulation_environment_is_cpu_only_and_drops_rank_binding():
    source = {
        "SGLANG_USE_CPU_ENGINE": "0",
        "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
        "REAL_CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
        "SGLANG_CPU_OMP_THREADS_BIND": "0|1|2|3|4|5|6|7",
    }

    result = acc.simulation_server_env(source)

    assert result["SGLANG_USE_CPU_ENGINE"] == "1"
    assert result["CUDA_VISIBLE_DEVICES"] == ""
    assert result["REAL_CUDA_VISIBLE_DEVICES"] == ""
    assert "SGLANG_CPU_OMP_THREADS_BIND" not in result
    assert source["SGLANG_USE_CPU_ENGINE"] == "0"


def test_process_local_replay_defaults_to_single_rank_cpu_shell(
    monkeypatch, tmp_path
):
    monkeypatch.delenv("HISIM_REPLAY_DEVICE", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_hisim_replay.py",
            "--actual-dir",
            str(tmp_path / "actual"),
            "--out-dir",
            str(tmp_path / "out"),
            "--model-path",
            str(tmp_path / "model"),
            "--tp-size",
            "8",
            "--ep-size",
            "8",
        ],
    )

    args = replay.parse_args()

    assert args.device == "cpu"
    assert args.tp_size == 8
    assert args.ep_size == 8
