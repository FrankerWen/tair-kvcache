import json
from pathlib import Path

import pytest

from alignment_test_config import (
    CONFIG_FILENAME,
    ConfigError,
    DEFAULT_ENVIRONMENT,
    config_from_environment,
    load_config,
    prepare_compare_root,
    review_contract_sha256,
    validate_config,
)
from configured_sweep_runner import ConfiguredRunner, RunError
import run_sweeps as sweeps


ALIGN_DIR = Path(__file__).resolve().parents[1]


def test_complete_example_covers_every_supported_environment_key():
    config = load_config(ALIGN_DIR / "alignment_test.example.toml")

    assert set(config["environment"]) == set(DEFAULT_ENVIRONMENT)
    assert config["environment"]["LOAD_FORMAT"] == "auto"
    assert config["environment"]["SGLANG_KV_CACHE_DTYPE"] == ""
    assert config["environment"]["AIC_MODULE_KV_CACHE_DTYPE"] == "FP8"
    assert config["environment"]["AIC_WORKLOAD_DISTRIBUTION"] == "recorded"
    assert config["environment"]["ACTUAL_SGLANG_WARMUP_REQUESTS"] == "2"
    assert config["environment"]["RAW_SGLANG_WARMUP_REQUESTS"] == "2"
    assert config["environment"]["ACC_REAL_WARMUP_REQUESTS"] == "2"
    assert config["validation"]["expected_dense_layers"] == 3
    assert config["validation"]["expected_moe_layers"] == 17
    assert config["validation"]["mape_threshold_percent"] == 5.0

    runner_owned_stage_controls = {
        "SKIP_COLLECT",
        "SKIP_REPLAY",
        "SKIP_COMPARE",
    }
    assert (
        set(sweeps.ENV_DEFAULTS)
        - set(DEFAULT_ENVIRONMENT)
        - {
            "COMPARE_ROOT",
            "COMPARE_PACKAGE_ROOT",
            "CUDA_VISIBLE_DEVICES",
            "REAL_CUDA_VISIBLE_DEVICES",
            "PYTHONPATH",
        }
    ) == runner_owned_stage_controls


def test_new_compare_root_is_initialized_from_environment_and_defaults(
    tmp_path,
):
    compare_root = tmp_path / "new_compare"
    resolved, generated = prepare_compare_root(
        compare_root,
        {
            "NUM_LAYERS": "20",
            "TP_SIZE": "4",
            "EP_SIZE": "4",
            "LOAD_FORMAT": "auto",
            "CUDA_VISIBLE_DEVICES": "4,5,6,7",
            "AIC_WORKLOAD_DISTRIBUTION": "recorded",
            "AIC_STRICT_WORKLOAD_DISTRIBUTION": "1",
            "AIC_MODULE_KV_CACHE_DTYPE": "FP8",
            "SGLANG_KV_CACHE_DTYPE": "",
        },
    )

    assert generated is True
    assert (compare_root / CONFIG_FILENAME).is_file()
    assert (compare_root / "resolved_run_contract.json").is_file()
    assert (compare_root / "run_contract.env").is_file()
    assert (compare_root / "RUN_CONTRACT.md").is_file()
    assert (compare_root / "logs").is_dir()
    assert resolved.environment["NUM_LAYERS"] == "20"
    assert resolved.environment["LOAD_FORMAT"] == "auto"
    assert resolved.environment["CUDA_VISIBLE_DEVICES"] == "4,5,6,7"
    assert resolved.environment["COMPARE_ROOT"] == str(compare_root.resolve())
    assert resolved.environment["ALIGN_RUNTIME_ROOT"] == (
        "/workspace/hisim_align/hisim_sglang_align"
    )
    assert resolved.environment["SGLANG_ROOT"] == "/workspace/hisim_align/sglang"
    assert resolved.environment["SGLANG_KV_CACHE_DTYPE"] == ""
    assert resolved.environment["AIC_MODULE_KV_CACHE_DTYPE"] == "FP8"
    assert resolved.environment["ACTUAL_SGLANG_WARMUP_REQUESTS"] == "2"
    assert resolved.environment["RAW_SGLANG_WARMUP_REQUESTS"] == "2"
    assert resolved.environment["ACC_REAL_WARMUP_REQUESTS"] == "2"

    payload = json.loads(
        (compare_root / "resolved_run_contract.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["config_sha256"] == resolved.config_sha256
    assert (
        payload["review_contract_sha256"]
        == resolved.review_contract_sha256
    )


def test_review_contract_ignores_only_candidate_search_controls():
    config = config_from_environment({})
    baseline = review_contract_sha256(config)

    for key, value in (
        ("WORKLOAD_TEXT_VALIDATION_MAX_ATTEMPTS", "32"),
        ("WORKLOAD_TOKEN_BASE_STEP", "10000"),
        ("WORKLOAD_CPU_TOKEN_PREFLIGHT", "0"),
    ):
        changed = {
            **config,
            "environment": {**config["environment"], key: value},
        }
        assert review_contract_sha256(changed) == baseline

    changed_model = {
        **config,
        "environment": {**config["environment"], "NUM_LAYERS": "39"},
    }
    assert review_contract_sha256(changed_model) != baseline


def test_single_nonstandard_toml_is_discovered(tmp_path):
    compare_root = tmp_path / "compare"
    compare_root.mkdir()
    source = ALIGN_DIR / "alignment_test.example.toml"
    target = compare_root / "my_conditions.toml"
    target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")

    resolved, generated = prepare_compare_root(compare_root)

    assert generated is False
    assert resolved.config_path == target.resolve()


def test_multiple_nonstandard_toml_files_fail_closed(tmp_path):
    compare_root = tmp_path / "compare"
    compare_root.mkdir()
    (compare_root / "one.toml").write_text("schema_version = 1\n")
    (compare_root / "two.toml").write_text("schema_version = 1\n")

    with pytest.raises(ConfigError, match="multiple TOML"):
        prepare_compare_root(compare_root)


def test_contract_change_with_existing_artifacts_requires_explicit_adoption(
    tmp_path,
):
    compare_root = tmp_path / "compare"
    resolved, _ = prepare_compare_root(compare_root)
    (compare_root / "sweep_a_single_batch_point_1").mkdir()
    config_path = compare_root / CONFIG_FILENAME
    text = config_path.read_text(encoding="utf-8")
    config_path.write_text(
        text.replace(
            'name = "hisim-sglang-alignment"',
            'name = "changed-alignment"',
        ),
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="config changed"):
        prepare_compare_root(compare_root)

    adopted, _ = prepare_compare_root(
        compare_root,
        allow_contract_change=True,
    )
    assert adopted.config_sha256 != resolved.config_sha256


def test_static_contract_rejects_physical_fp8_but_keeps_aic_lookup_label(
    tmp_path,
):
    compare_root = tmp_path / "compare"
    resolved, _ = prepare_compare_root(compare_root)
    runner = ConfiguredRunner(resolved, "test")

    runner.validate_static_contract()
    resolved.environment["SGLANG_KV_CACHE_DTYPE"] = "fp8_e4m3"

    with pytest.raises(RunError, match="must not use FP8"):
        runner.validate_static_contract()


def test_runner_uses_configured_target_sets(tmp_path):
    resolved, _ = prepare_compare_root(tmp_path / "compare")
    runner = ConfiguredRunner(resolved, "test")

    args = runner.target_args(
        methods=["single_batch"],
        scenarios=["a", "c"],
        points=[1, 8],
    )

    assert args == [
        "--scenarios",
        "a",
        "c",
        "--methods",
        "single_batch",
        "--points",
        "1",
        "8",
        "--chain",
        "acc-debug",
    ]


def test_full_gpu_environment_forces_physical_collection(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("SKIP_COLLECT", "1")
    monkeypatch.setenv("SKIP_RAW_SGLANG_COLLECT", "1")
    resolved, _ = prepare_compare_root(tmp_path / "compare")

    env = ConfiguredRunner(resolved, "full").gpu_env()

    assert env["SKIP_COLLECT"] == "0"
    assert env["SKIP_RAW_SGLANG_COLLECT"] == "0"


def test_resume_gpu_environment_delegates_to_point_validation(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("SKIP_COLLECT", "0")
    monkeypatch.setenv("SKIP_RAW_SGLANG_COLLECT", "0")
    resolved, _ = prepare_compare_root(tmp_path / "compare")

    env = ConfiguredRunner(resolved, "resume").gpu_env(
        reuse_existing=True
    )

    assert "SKIP_COLLECT" not in env
    assert "SKIP_RAW_SGLANG_COLLECT" not in env
    assert env["FORCE_RECOLLECT"] == "0"
    assert env["FORCE_RAW_LEAD"] == "0"


def test_selected_point_gpu_environment_delegates_to_artifact_validation(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("SKIP_COLLECT", "0")
    monkeypatch.setenv("SKIP_RAW_SGLANG_COLLECT", "0")
    resolved, _ = prepare_compare_root(tmp_path / "compare")

    env = ConfiguredRunner(resolved, "single_batch").gpu_env(
        reuse_existing=True
    )

    assert "SKIP_COLLECT" not in env
    assert "SKIP_RAW_SGLANG_COLLECT" not in env


def test_forced_cpu_refresh_never_recollects_gpu_artifacts(
    tmp_path,
):
    resolved, _ = prepare_compare_root(tmp_path / "compare")
    runner = ConfiguredRunner(resolved, "pointwise")

    env = runner.cpu_env(force_acc=False, force_replay=True)

    assert env["SKIP_COLLECT"] == "1"
    assert env["SKIP_RAW_SGLANG_COLLECT"] == "1"
    assert env["ACC_BENCH_REUSE_RAW"] == "1"
    assert env["FORCE_RECOLLECT"] == "0"
    assert env["SKIP_REPLAY"] == "0"
    assert env["SKIP_AIC_REPLAY"] == "0"
    assert env["SKIP_COMPARE"] == "0"
    assert env["SKIP_AIC_COMPARE"] == "0"
    assert env["SGLANG_USE_CPU_ENGINE"] == "1"
    assert env["CUDA_VISIBLE_DEVICES"] == resolved.environment["CUDA_VISIBLE_DEVICES"]
    assert (
        env["REAL_CUDA_VISIBLE_DEVICES"]
        == resolved.environment["REAL_CUDA_VISIBLE_DEVICES"]
    )


def test_pointwise_execution_order_is_supported():
    config = config_from_environment(
        {
            "ALIGN_TEST_EXECUTION_ORDER": "pointwise",
            "ALIGN_MAPE_THRESHOLD_PERCENT": "4.5",
        }
    )

    validated = validate_config(config)

    assert validated["suite"]["execution_order"] == ["pointwise"]
    assert validated["validation"]["mape_threshold_percent"] == 4.5


def test_unknown_execution_order_is_rejected():
    config = config_from_environment(
        {"ALIGN_TEST_EXECUTION_ORDER": "cpu_processing,gpu_collection"}
    )

    with pytest.raises(ConfigError, match="execution_order"):
        validate_config(config)


def test_pointwise_compare_semantic_integrity_failure_retries_cpu():
    gate = {
        "integrity": {
            "issues": [
                "compare_semantic_two_axis:semantic_mismatch_count=6",
                "compare_aic:strict_mismatch_count=1",
            ]
        }
    }

    assert ConfiguredRunner._gate_integrity_is_cpu_retryable(gate) is True


def test_pointwise_physical_integrity_failure_does_not_retry_cpu():
    gate = {
        "integrity": {
            "issues": [
                "compare_semantic_two_axis:semantic_mismatch_count=6",
                "actual_request_count:request_count=0:expected=1",
            ]
        }
    }

    assert ConfiguredRunner._gate_integrity_is_cpu_retryable(gate) is False


def test_rps_high_mape_review_can_be_deferred(tmp_path):
    resolved, _ = prepare_compare_root(tmp_path / "compare")
    runner = ConfiguredRunner(
        resolved,
        "pointwise",
        defer_rps_review=True,
    )

    assert runner._defer_mape_review("rps", 3) is True
    assert runner._defer_mape_review("single_batch", 3) is False
    assert runner._defer_mape_review("rps", 0) is False


def test_rps_review_is_fail_fast_by_default(tmp_path):
    resolved, _ = prepare_compare_root(tmp_path / "compare")
    runner = ConfiguredRunner(resolved, "pointwise")

    assert runner._defer_mape_review("rps", 3) is False


def test_gpu_complete_cpu_missing_is_pending_cpu_processing(
    tmp_path,
    monkeypatch,
):
    resolved, _ = prepare_compare_root(tmp_path / "compare")
    runner = ConfiguredRunner(resolved, "pointwise")
    point_name = "sweep_a_single_batch_point_1"
    (runner.root / "gpu_phase_validation.json").write_text(
        json.dumps({"points": {point_name: {"ok": True}}}),
        encoding="utf-8",
    )
    (runner.root / "full_validation.json").write_text(
        json.dumps(
            {
                "points": {
                    point_name: {
                        "ok": False,
                        "issues": [
                            f"{point_name}: "
                            "missing_or_empty=hisim_aic/events.jsonl",
                            f"{point_name}: aic_replay_not_reusable",
                        ],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(runner, "validate_phase", lambda *args, **kwargs: False)

    progress = runner._initialize_pointwise_progress()

    assert progress["single_batch/a/1"]["status"] == "pending_cpu_processing"
    assert progress["single_batch/a/1"]["gpu_artifacts_ok"] is True
    assert progress["single_batch/a/1"]["complete_artifacts_ok"] is False
    assert (
        progress["single_batch/a/1"]["cpu_processing_reason"]
        == "cpu_artifacts_missing"
    )
    assert progress["single_batch/a/1"]["cpu_validation_issues"] == [
        f"{point_name}: missing_or_empty=hisim_aic/events.jsonl",
        f"{point_name}: aic_replay_not_reusable",
    ]


def test_gpu_complete_cpu_stale_is_pending_cpu_processing(
    tmp_path,
    monkeypatch,
):
    resolved, _ = prepare_compare_root(tmp_path / "compare")
    runner = ConfiguredRunner(resolved, "pointwise")
    point_name = "sweep_a_single_batch_point_1"
    (runner.root / "gpu_phase_validation.json").write_text(
        json.dumps({"points": {point_name: {"ok": True}}}),
        encoding="utf-8",
    )
    (runner.root / "full_validation.json").write_text(
        json.dumps(
            {
                "points": {
                    point_name: {
                        "ok": False,
                        "issues": [f"{point_name}: aic_config_stale"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(runner, "validate_phase", lambda *args, **kwargs: False)

    progress = runner._initialize_pointwise_progress()

    assert (
        progress["single_batch/a/1"]["cpu_processing_reason"]
        == "cpu_artifacts_stale_or_nonreusable"
    )
