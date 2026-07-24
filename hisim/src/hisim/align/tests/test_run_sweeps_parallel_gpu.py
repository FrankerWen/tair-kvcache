import pytest

from hisim.align.run_sweeps import (
    build_runtime_env,
    parse_gpu_count,
    validate_parallel_sweep_config,
)


def test_parallel_sweep_gpu_validation_uses_count_not_physical_index():
    assert parse_gpu_count("4") == parse_gpu_count("7") == 1
    assert parse_gpu_count("0,1,2,3") == parse_gpu_count("4,5,6,7") == 4
    assert parse_gpu_count("") == 0


def test_parallel_sweep_accepts_independent_tp1_single_gpu_instance():
    validate_parallel_sweep_config(
        {
            "PARALLEL_SWEEP": "1",
            "TP_SIZE": "1",
            "CUDA_VISIBLE_DEVICES": "7",
        }
    )


@pytest.mark.parametrize(
    ("tp_size", "devices"),
    [("2", "4,5"), ("1", "4,5")],
)
def test_parallel_sweep_rejects_multi_gpu_instance(tp_size, devices):
    with pytest.raises(ValueError, match="only supported.*TP=1"):
        validate_parallel_sweep_config(
            {
                "PARALLEL_SWEEP": "1",
                "TP_SIZE": tp_size,
                "CUDA_VISIBLE_DEVICES": devices,
            }
        )


def test_non_parallel_sweep_keeps_tp_greater_than_one_supported():
    validate_parallel_sweep_config(
        {
            "PARALLEL_SWEEP": "0",
            "TP_SIZE": "4",
            "CUDA_VISIBLE_DEVICES": "4,5,6,7",
        }
    )


def test_num_layers_override_derives_matching_model_dir():
    env = build_runtime_env({"NUM_LAYERS": "6"})
    assert env["MODEL_DIR"].endswith("DeepSeek-V3_layers6_maxpos163840")


def test_explicit_model_dir_wins_over_shape_derived_path():
    env = build_runtime_env(
        {
            "NUM_LAYERS": "6",
            "MODEL_DIR": "/models/custom-six-layer",
        }
    )
    assert env["MODEL_DIR"] == "/models/custom-six-layer"
