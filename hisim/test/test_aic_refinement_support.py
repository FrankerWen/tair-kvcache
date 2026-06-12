import json
from types import SimpleNamespace

from hisim.dataset import DatasetArgs
from hisim.dataset.random import RandomIDsDataset
from hisim.simulation.manager.config import ConfigManager
from hisim.simulation.types import SchedulerConfig
from hisim.spec.data_type import DataType
from hisim.spec.model import ModelInfo
from hisim.time_predictor import aiconfigurator as aic


def _hf_config():
    return {
        "name": "test-qwen",
        "model_type": "qwen3",
        "hidden_size": 128,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "num_hidden_layers": 2,
        "vocab_size": 1024,
        "intermediate_size": 512,
        "max_position_embeddings": 4096,
        "torch_dtype": "float16",
    }


def test_scheduler_config_accepts_pp_and_moe_tp_from_json(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "scheduler": {
                    "tp_size": 4,
                    "pp_size": 2,
                    "dp_size": 3,
                    "moe_tp_size": 2,
                    "ep_size": 6,
                    "data_type": "FP16",
                    "kv_cache_data_type": "FP16",
                    "backend_name": "trtllm",
                    "backend_version": "0.5.6.post2",
                }
            }
        )
    )
    monkeypatch.setenv("HISIM_CONFIG_PATH", str(config_path))

    sched = ConfigManager.get_scheduler_config(
        {
            "tp_size": 1,
            "pp_size": 1,
            "dp_size": 1,
            "ep_size": 1,
            "moe_tp_size": 1,
            "max_running_requests": 16,
        },
        "sglang",
        hf_config=_hf_config(),
    )

    assert sched.tp_size == 4
    assert sched.pp_size == 2
    assert sched.dp_size == 3
    assert sched.moe_tp_size == 2
    assert sched.ep_size == 6
    assert sched.max_running_requests == 16
    assert sched.backend_name == "trtllm"


def test_get_perf_model_uses_scheduler_moe_tp(monkeypatch):
    captured = {}

    def fake_get_model(model_name, model_config, backend_name):
        captured["model_config"] = model_config
        captured["backend_name"] = backend_name
        return SimpleNamespace(model_name=model_name, config=model_config)

    monkeypatch.setattr(aic.models, "get_model", fake_get_model)
    model = ModelInfo.from_config(_hf_config())
    sched = SchedulerConfig(
        model=model,
        data_type=DataType.FP16,
        kv_cache_data_type=DataType.FP16,
        tp_size=4,
        pp_size=2,
        dp_size=3,
        moe_tp_size=2,
        ep_size=6,
        backend_name="sglang",
    )

    aic.get_perf_model(sched, model)

    assert captured["model_config"].tp_size == 4
    assert captured["model_config"].pp_size == 2
    assert captured["model_config"].attention_dp_size == 3
    assert captured["model_config"].moe_tp_size == 2
    assert captured["model_config"].moe_ep_size == 6


def test_random_ids_seed_and_fixed_lengths_are_deterministic():
    tokenizer = SimpleNamespace(vocab_size=1000)
    args = DatasetArgs(
        "random_ids",
        num_prompts=4,
        min_input_len=16,
        max_input_len=16,
        min_output_len=8,
        max_output_len=8,
        seed=123,
    )

    first = RandomIDsDataset(tokenizer, args)
    second = RandomIDsDataset(tokenizer, args)

    first_reqs = [first[i] for i in range(len(first))]
    second_reqs = [second[i] for i in range(len(second))]

    assert [req.input_length for req in first_reqs] == [16] * 4
    assert [req.output_length for req in first_reqs] == [8] * 4
    assert [req.token_ids for req in first_reqs] == [
        req.token_ids for req in second_reqs
    ]
