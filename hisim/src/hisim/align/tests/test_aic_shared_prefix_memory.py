import json
from types import SimpleNamespace

from hisim.dataset.hisim_collection import (
    infer_shared_prefix_metadata,
    shared_prefix_metadata,
)
from aiconfigurator.sdk.config import RuntimeConfig
from hisim.time_predictor import FakeRequest, ScheduleBatch
from hisim.time_predictor.aiconfigurator import AIConfiguratorTimePredictor
from hisim.simulation.bench_serving import sample_hisim_collection_requests


class _Summary:
    def get_generation_latency_dict(self):
        return {"generation_test": 1.0}

    def get_generation_source_dict(self):
        return {"generation_test": "silicon"}

    def check_oom(self):
        return False


class _Session:
    def __init__(self):
        self.runtime_config = None
        self.mode = None

    def run_static(self, runtime_config, mode):
        self.runtime_config = runtime_config
        self.mode = mode
        return _Summary()


def test_shared_prefix_metadata_is_content_addressed():
    first = shared_prefix_metadata([1, 2, 3, 10], 3)
    same = shared_prefix_metadata([1, 2, 3, 20], 3)
    different = shared_prefix_metadata([1, 2, 4, 10], 3)

    assert first["shared_prefix_length"] == 3
    assert first["shared_prefix_id"] == same["shared_prefix_id"]
    assert first["shared_prefix_id"] != different["shared_prefix_id"]
    assert shared_prefix_metadata([1, 2], 0) == {
        "shared_prefix_length": 0,
        "shared_prefix_id": None,
    }


def test_bench_serving_preserves_shared_prefix_metadata(tmp_path):
    dataset = tmp_path / "requests.jsonl"
    rows = [
        {
            "rid": f"r{idx}",
            "timestamp": float(idx),
            "input_ids": [1, 2, 3, 10 + idx],
            "input_length": 4,
            "output_length": 2,
            "final_prefix_cache_len": 3,
        }
        for idx in range(2)
    ]
    dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n")

    requests = sample_hisim_collection_requests(str(dataset), 2, tokenizer=None)

    assert requests[0].simulation["shared_prefix_length"] == 3
    assert (
        requests[0].simulation["shared_prefix_id"]
        == requests[1].simulation["shared_prefix_id"]
    )


def test_inference_restores_prefix_for_request_that_built_the_cache():
    rows = [
        {
            "input_ids": [1, 2, 3, 10],
            "final_prefix_cache_len": 0,
        },
        {
            "input_ids": [1, 2, 3, 20],
            "final_prefix_cache_len": 2,
        },
        {
            "input_ids": [1, 2, 3, 30],
            "final_prefix_cache_len": 3,
        },
    ]

    metadata = infer_shared_prefix_metadata(rows)

    assert [item["shared_prefix_length"] for item in metadata] == [3, 3, 3]
    assert len({item["shared_prefix_id"] for item in metadata}) == 1


def test_explicit_prefix_metadata_wins_over_cache_observation():
    rows = [
        {
            "input_ids": [1, 2, 3, 10],
            "shared_prefix_length": 2,
            "shared_prefix_id": "canonical-group",
            "final_prefix_cache_len": 0,
        },
        {
            "input_ids": [1, 2, 3, 20],
            "shared_prefix_length": 2,
            "shared_prefix_id": "canonical-group",
            "final_prefix_cache_len": 3,
        },
        {
            "input_ids": [1, 2, 3, 30],
            "shared_prefix_length": 0,
            "shared_prefix_id": None,
            "final_prefix_cache_len": 3,
        },
        {
            "input_ids": [1, 2, 3, 40],
            "final_prefix_cache_len": 3,
        },
    ]

    metadata = infer_shared_prefix_metadata(rows)

    assert metadata[0] == {
        "shared_prefix_length": 2,
        "shared_prefix_id": "canonical-group",
    }
    assert metadata[1] == metadata[0]
    # Explicit zero is meaningful and must not be replaced by the measured hit.
    assert metadata[2] == {"shared_prefix_length": 0, "shared_prefix_id": None}
    # A row without structural fields retains the legacy inference behavior.
    assert metadata[3]["shared_prefix_length"] == 3
    assert metadata[3]["shared_prefix_id"].startswith("sha256:")


def test_schedule_batch_deduplicates_each_known_prefix_group_once():
    batch = ScheduleBatch(
        [
            FakeRequest(1, 100, shared_prefix_length=80, shared_prefix_id="a"),
            FakeRequest(1, 110, shared_prefix_length=80, shared_prefix_id="a"),
            FakeRequest(1, 70, shared_prefix_length=60, shared_prefix_id="b"),
            FakeRequest(1, 50),
        ]
    )

    # group a: 80 + 20 + 30, group b: 60 + 10, independent: 50.
    assert batch.unique_kv_cache_tokens() == 250
    assert batch.unique_kv_cache_tokens(per_request_extra=2) == 258


def test_decode_predictor_passes_unique_kv_tokens_without_changing_latency_shape():
    predictor = object.__new__(AIConfiguratorTimePredictor)
    predictor.config = SimpleNamespace(
        cuda_graph_enabled=True,
        cuda_graph_padding_enabled=True,
        cuda_graph_batch_sizes=[1, 2, 4, 8],
    )
    predictor.xgb_bucket_models = []
    predictor.decode_scale_factor = 1.0
    predictor.prefill_scale_factor = 1.0
    predictor.ignore_oom_sign = True
    predictor._last_breakdown = None
    predictor._session = _Session()
    predictor._record_breakdown = lambda **kwargs: None

    batch = ScheduleBatch(
        [
            FakeRequest(1, 100, shared_prefix_length=80, shared_prefix_id="a"),
            FakeRequest(1, 100, shared_prefix_length=80, shared_prefix_id="a"),
            FakeRequest(1, 100, shared_prefix_length=80, shared_prefix_id="a"),
        ]
    )

    latency = predictor.predict_infer_time(batch)

    runtime = predictor._session.runtime_config
    assert predictor._session.mode == "static_gen"
    assert runtime.batch_size == 4  # CUDA Graph shape is still padded.
    assert runtime.generation_active_tokens == 3
    assert runtime.isl == 100
    assert runtime.kv_cache_num_tokens == 146
    assert latency == 0.001


def test_breakdown_reads_component_latency_from_inference_summary():
    predictor = object.__new__(AIConfiguratorTimePredictor)
    predictor.decode_scale_factor = 1.0
    predictor.prefill_scale_factor = 1.0
    predictor.ignore_oom_sign = True
    predictor.workload_distribution = "recorded"
    predictor.strict_workload_distribution = True
    predictor.moe_backend = "triton"
    predictor.database_path = "/tmp/aic-data"
    predictor.database_mode = "SILICON"
    predictor.model = SimpleNamespace()
    predictor.hw = SimpleNamespace(name="h20_pcie")

    summary = SimpleNamespace(
        get_generation_component_latency_dict=lambda: {
            "generation_allreduce_residual_rmsnorm": {
                "Communication/reduce": 5.0,
                "Norm": 4.0,
            }
        },
        check_oom=lambda: False,
        check_kv_cache_oom=lambda: False,
        get_memory=lambda: {},
    )
    batch = ScheduleBatch([FakeRequest(1, 100)])

    predictor._record_breakdown(
        batch=batch,
        runtime_config=RuntimeConfig(batch_size=1, isl=100, osl=2),
        static_mode="static_gen",
        latency_dict={"generation_allreduce_residual_rmsnorm": 9.0},
        source_dict={
            "generation_allreduce_residual_rmsnorm": "estimated",
        },
        summary=summary,
    )

    assert predictor._last_breakdown["op_component_latency_ms"] == {
        "generation_allreduce_residual_rmsnorm": {
            "Communication/reduce": 5.0,
            "Norm": 4.0,
        }
    }
    assert predictor._last_breakdown["family_latency_ms"] == {
        "Communication/reduce": 5.0,
        "Norm": 4.0,
    }
