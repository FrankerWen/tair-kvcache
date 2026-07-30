import json

import run_sweeps as sweeps


def _base_env() -> dict:
    return {
        "WORKLOAD_MODE": "generate_batch",
        "WORKLOAD_TEXT_VALIDATION": "0",
        "GENERATE_TOKEN_BASE": "1000",
        "TP_SIZE": "4",
        "EP_SIZE": "4",
        "DP_SIZE": "1",
        "CUDA_VISIBLE_DEVICES": "4,5,6,7",
        "REAL_CUDA_VISIBLE_DEVICES": "4,5,6,7",
        "SGLANG_MOE_A2A_BACKEND": "none",
        "SGLANG_MOE_RUNNER_BACKEND": "triton",
        "SGLANG_ENABLE_JIT_DEEPGEMM": "1",
        "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM": "1",
        "SGLANG_EP_DISPATCH_ALGORITHM": "",
        "SGLANG_DISABLE_SHARED_EXPERTS_FUSION": "1",
        "SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION": "0",
        "SGLANG_ATTENTION_BACKEND": "",
        "SGLANG_KV_CACHE_DTYPE": "",
        "ACTUAL_SGLANG_TORCH_PROFILE": "1",
        "ACTUAL_SGLANG_TORCH_PROFILE_ACTIVITIES": "CPU,GPU",
    }


def _write_actual_contract(
    run_root,
    *,
    profile_enabled: bool,
    with_profile_artifact: bool,
) -> None:
    actual_dir = run_root / "actual"
    profile_dir = actual_dir / "torch_profile"
    profile_dir.mkdir(parents=True)
    collect_config = {
        "event": "collect_config",
        "generate_token_base": 1000,
        "tp_size": 4,
        "ep_size": 4,
        "dp_size": 1,
        "sglang_moe_a2a_backend": "none",
        "sglang_moe_runner_backend": "triton",
        "cuda_visible_devices": "4,5,6,7",
        "sglang_enable_jit_deepgemm": "1",
        "sglang_batch_invariant_ops_enable_mm_deepgemm": "1",
        "sglang_ep_dispatch_algorithm": "",
        "sglang_disable_shared_experts_fusion": True,
        "sglang_enable_flashinfer_allreduce_fusion": False,
        "actual_torch_profile_enabled": profile_enabled,
        "actual_torch_profile_activities": "CPU,GPU",
    }
    events = [collect_config]
    if with_profile_artifact:
        trace_path = profile_dir / "rank0.trace.json"
        trace_path.write_text('{"traceEvents": []}\n', encoding="utf-8")
        manifest = {
            "event": "actual_torch_profile_manifest",
            "profile_dir": str(profile_dir),
            "trace_files": [str(trace_path)],
        }
        (actual_dir / "torch_profile_manifest.json").write_text(
            json.dumps(manifest) + "\n",
            encoding="utf-8",
        )
        events.append(manifest)
    (actual_dir / "events.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in events),
        encoding="utf-8",
    )


def test_profiler_is_enabled_by_default():
    assert sweeps.ENV_DEFAULTS["ACTUAL_SGLANG_TORCH_PROFILE"] == "1"
    assert sweeps.actual_torch_profile_enabled({}) is True
    assert (
        sweeps.actual_torch_profile_enabled(
            {
                "WORKLOAD_MODE": "bench_serving",
                "ACTUAL_SGLANG_TORCH_PROFILE": "1",
            }
        )
        is False
    )


def test_actual_profile_toggle_invalidates_unprofiled_actual(tmp_path):
    run_root = tmp_path / "sweep_a_single_batch_point_1"
    _write_actual_contract(
        run_root,
        profile_enabled=False,
        with_profile_artifact=False,
    )

    assert sweeps.is_actual_config_stale(run_root, _base_env()) is True


def test_rps_does_not_require_profiler_artifacts(tmp_path):
    run_root = tmp_path / "sweep_a_rps_point_1"
    _write_actual_contract(
        run_root,
        profile_enabled=False,
        with_profile_artifact=False,
    )
    env = _base_env()
    env["WORKLOAD_MODE"] = "bench_serving"

    assert sweeps.actual_torch_profile_enabled(env) is False
    assert sweeps.is_actual_config_stale(run_root, env) is False


def test_enabled_profile_requires_manifest_and_trace(tmp_path):
    run_root = tmp_path / "sweep_a_single_batch_point_1"
    _write_actual_contract(
        run_root,
        profile_enabled=True,
        with_profile_artifact=False,
    )

    assert sweeps.actual_torch_profile_available(run_root) is False
    assert sweeps.is_actual_config_stale(run_root, _base_env()) is True


def test_profiled_actual_satisfies_resume_contract(tmp_path):
    run_root = tmp_path / "sweep_a_single_batch_point_1"
    _write_actual_contract(
        run_root,
        profile_enabled=True,
        with_profile_artifact=True,
    )

    assert sweeps.actual_torch_profile_available(run_root) is True
    assert sweeps.is_actual_config_stale(run_root, _base_env()) is False
