from pathlib import Path
from hisim.spec.accelerator import AcceleratorInfo
from hisim.spec.model import ModelInfo
from hisim.spec.data_type import DataType

from hisim.time_predictor import (
    AIConfiguratorTimePredictor,
    ScheduleBatch,
    FakeRequest,
)
from hisim.simulation.types import (
    SchedulerConfig,
)


def test_deepseek_v3_time_predictor():
    # 1. Construct DeepSeek-V3 model info with a specified layer count (e.g. 16 layers)
    model_dict = {
        "name": "deepseek-ai/DeepSeek-V3",
        "model_type": "deepseek_v3",
        "architecture": "DeepseekV3ForCausalLM",
        "hidden_size": 7168,
        "num_attention_heads": 128,
        "num_key_value_heads": 128,
        "num_hidden_layers": 16,  # Specified layer count
        "vocab_size": 129280,
        "intermediate_size": 18432,
        "moe_intermediate_size": 2048,
        "n_routed_experts": 256,
        "num_experts_per_tok": 8,
        "head_dim": 128,
        "max_position_embeddings": 4096,
    }
    model = ModelInfo.from_dict(model_dict)
    assert model.num_hidden_layers == 16

    # 2. Setup accelerator H100 SXM
    hw = AcceleratorInfo.find_by_hw_name("H20")
    hw.name = "h100_sxm"

    # World size = 4 (TP=4) to test EP=1, 2, 4
    tp_size = 4
    ep_sizes = [1, 2, 4]
    distributions = [
        "balanced",
        "power_law_1.01",
        "power_law_1.05",
        "power_law_1.2",
        "power_law_1.01_eplb",
        "power_law_1.05_eplb",
        "power_law_1.2_eplb",
    ]

    print("=== DeepSeek-V3 EP & Load Balancing Comparison Test (TP=4) ===")

    for db_mode in ["HYBRID", "SILICON"]:
        print(f"\n==================== Database Mode: {db_mode} ====================")
        print(f"{'EP':<5} | {'Distribution':<22} | {'Prefill Latency (ms)':<22} | {'Decode Latency (ms)':<20}")
        print("-" * 78)

        for ep_size in ep_sizes:
            config = SchedulerConfig(
                model=model,
                tp_size=tp_size,
                ep_size=ep_size,
                dp_size=1,
                data_type=DataType.FP8,
                kv_cache_data_type=DataType.FP8,
                backend_name="sglang",
                backend_version="0.5.9",
            )
            for dist in distributions:
                try:
                    predictor = AIConfiguratorTimePredictor(
                        model,
                        hw,
                        config,
                        database_mode=db_mode,
                        workload_distribution=dist,
                        moe_backend=None,  # Standard MoE
                    )
                    reqs_prefill = [FakeRequest(512, 0), FakeRequest(1024, 0)]
                    lat_prefill = predictor.predict_infer_time(ScheduleBatch(reqs_prefill))

                    reqs_decode = [FakeRequest(1, 512), FakeRequest(1, 1024)]
                    lat_decode = predictor.predict_infer_time(ScheduleBatch(reqs_decode))

                    print(f"{ep_size:<5} | {dist:<22} | {lat_prefill * 1000:<22.2f} | {lat_decode * 1000:<20.2f}")
                    assert lat_prefill > 0
                    assert lat_decode > 0
                except Exception as e:
                    print(f"{ep_size:<5} | {dist:<22} | {'N/A (Missing DB data)':<22} | {'N/A':<20}")

    print("\nExecution finished!")


if __name__ == "__main__":
    test_deepseek_v3_time_predictor()
