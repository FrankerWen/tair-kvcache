import argparse
import hashlib
import json
from pathlib import Path

import run_hisim_replay as replay


def make_args(actual_dir: Path, **overrides):
    values = {
        "actual_dir": str(actual_dir),
        "attention_backend": None,
        "kv_cache_dtype": None,
        "aic_module_kv_cache_dtype": "FP8",
        "cuda_graph_enabled": None,
        "cuda_graph_padding_enabled": None,
        "cuda_graph_batch_sizes": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_runtime_config_defaults_without_actual_record(tmp_path):
    config = replay.resolve_aic_runtime_config(make_args(tmp_path))

    assert config == {
        "attention_backend": "fa3",
        "attention_backend_source": "default",
        "kv_cache_data_type": "BF16",
        "kv_cache_data_type_source": "default",
        "module_kv_cache_data_type": "FP8",
        "cuda_graph_enabled": False,
        "cuda_graph_padding_enabled": False,
        "cuda_graph_batch_sizes": [],
    }


def test_replay_reset_removes_append_only_outputs_only(tmp_path):
    events = tmp_path / "events.jsonl"
    engine_debug = tmp_path / "engine_init_debug.jsonl"
    stdout = tmp_path / "replay.stdout.log"
    events.write_text("old event\n", encoding="utf-8")
    engine_debug.write_text("old debug\n", encoding="utf-8")
    stdout.write_text("open redirect target\n", encoding="utf-8")

    replay.reset_append_only_replay_outputs(tmp_path)

    assert not events.exists()
    assert not engine_debug.exists()
    assert stdout.read_text(encoding="utf-8") == "open redirect target\n"


def test_runtime_config_uses_actual_server_record(tmp_path):
    (tmp_path / "server_info.json").write_text(
        json.dumps({"attention_backend": "flashinfer", "kv_cache_dtype": "auto"}),
        encoding="utf-8",
    )
    (tmp_path / "server.log").write_text(
        "Using KV cache dtype: torch.float8_e4m3fn\n",
        encoding="utf-8",
    )

    config = replay.resolve_aic_runtime_config(make_args(tmp_path))

    assert config["attention_backend"] == "flashinfer"
    assert config["attention_backend_source"] == "actual"
    assert config["kv_cache_data_type"] == "FP8"
    assert config["kv_cache_data_type_source"] == "actual"


def test_runtime_config_manual_values_override_actual_record(tmp_path):
    (tmp_path / "server_info.json").write_text(
        json.dumps({"attention_backend": "flashinfer", "kv_cache_dtype": "fp8_e4m3"}),
        encoding="utf-8",
    )

    config = replay.resolve_aic_runtime_config(
        make_args(
            tmp_path,
            attention_backend="fa3",
            kv_cache_dtype="bf16",
        )
    )

    assert config["attention_backend"] == "fa3"
    assert config["attention_backend_source"] == "manual"
    assert config["kv_cache_data_type"] == "BF16"
    assert config["kv_cache_data_type_source"] == "manual"


def test_runtime_config_converts_to_sglang_server_arg_dtype():
    assert replay.to_sglang_kv_cache_dtype("BF16") == "bfloat16"
    assert replay.to_sglang_kv_cache_dtype("FP8") == "fp8_e4m3"


def test_runtime_config_reads_cuda_graph_settings_from_server_log(tmp_path):
    (tmp_path / "server.log").write_text(
        "ServerArgs(attention_backend='fa3', kv_cache_dtype='auto', "
        "disable_cuda_graph=False, disable_cuda_graph_padding=False, "
        "cuda_graph_bs=[1, 2, 4, 8, 12, 16, 24, 32])\n"
        "Using KV cache dtype: torch.bfloat16\n",
        encoding="utf-8",
    )

    config = replay.resolve_aic_runtime_config(make_args(tmp_path))

    assert config["cuda_graph_enabled"] is True
    assert config["cuda_graph_padding_enabled"] is True
    assert config["cuda_graph_batch_sizes"] == [1, 2, 4, 8, 12, 16, 24, 32]


def test_manual_cuda_graph_config_supports_standalone_simulation(tmp_path):
    config = replay.resolve_aic_runtime_config(
        make_args(
            tmp_path,
            cuda_graph_enabled=True,
            cuda_graph_padding_enabled=True,
            cuda_graph_batch_sizes="1,2,4,8,12,16,24,32",
        )
    )

    assert config["cuda_graph_enabled"] is True
    assert config["cuda_graph_padding_enabled"] is True
    assert config["cuda_graph_batch_sizes"] == [1, 2, 4, 8, 12, 16, 24, 32]


def test_sim_config_records_canonical_workload_identity(tmp_path):
    workload = tmp_path / "canonical.jsonl"
    workload.write_bytes(b'{"rid":"r0"}\n')
    identity = replay.workload_identity(workload)
    args = argparse.Namespace(
        aic_device_name="h100_pcie",
        model_path="model",
        aic_database_mode="HYBRID",
        aic_prefill_scale_factor=1.0,
        aic_decode_scale_factor=1.0,
        aic_workload_distribution="balanced",
        aic_strict_workload_distribution=True,
        aic_database_path=None,
        aic_moe_backend=None,
        predictor_source="aiconfigurator",
        replay_duration_source="actual",
        sim_accelerator_name="NVIDIA H100 PCIe",
        tp_size=4,
        ep_size=4,
        dp_size=1,
        moe_a2a_backend="none",
        moe_runner_backend="auto",
        backend_version="0.5.9",
    )
    runtime = {
        "attention_backend": "fa3",
        "module_kv_cache_data_type": "FP8",
        "cuda_graph_enabled": True,
        "cuda_graph_padding_enabled": True,
        "cuda_graph_batch_sizes": [1, 2, 4],
    }

    config_path = replay.write_sim_config(
        args, tmp_path, runtime, canonical_workload=identity
    )
    config = json.loads(config_path.read_text(encoding="utf-8"))

    assert identity == {
        "path": str(workload.resolve()),
        "sha256": hashlib.sha256(workload.read_bytes()).hexdigest(),
    }
    assert config["workload"] == identity
    assert config["predictor"]["workload_path"] == identity["path"]
    assert config["predictor"]["workload_sha256"] == identity["sha256"]
    assert config["predictor"]["strict_workload_distribution"] is True
    assert config["scheduler"]["attention_backend"] == "fa3"


def test_trace_replay_sim_config_does_not_claim_aic_provenance(tmp_path):
    workload = tmp_path / "canonical.jsonl"
    workload.write_bytes(b'{"rid":"r0"}\n')
    identity = replay.workload_identity(workload)
    args = argparse.Namespace(
        aic_device_name="h20_pcie",
        model_path="model",
        aic_database_mode="SILICON",
        aic_prefill_scale_factor=1.0,
        aic_decode_scale_factor=1.0,
        aic_workload_distribution="recorded",
        aic_strict_workload_distribution=True,
        aic_database_path="/not/used/by/trace/replay",
        aic_moe_backend=None,
        predictor_source="trace_replay",
        replay_duration_source="actual",
        sim_accelerator_name="NVIDIA H20",
        tp_size=8,
        ep_size=8,
        dp_size=1,
        moe_a2a_backend="none",
        moe_runner_backend="triton",
        backend_version="0.5.9",
    )
    runtime = {
        "attention_backend": "fa3",
        "module_kv_cache_data_type": "FP8",
        "cuda_graph_enabled": True,
        "cuda_graph_padding_enabled": True,
        "cuda_graph_batch_sizes": [1],
    }

    config_path = replay.write_sim_config(
        args, tmp_path, runtime, canonical_workload=identity
    )
    config = json.loads(config_path.read_text(encoding="utf-8"))

    assert config["platform"]["accelerator"]["name"] == "NVIDIA H20"
    assert config["predictor"] == {
        "name": "trace_replay",
        "duration_source": "actual",
        "model_path": "model",
        "workload_path": identity["path"],
        "workload_sha256": identity["sha256"],
    }
