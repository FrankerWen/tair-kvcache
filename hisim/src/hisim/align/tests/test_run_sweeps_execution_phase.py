import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import run_sweeps as sweeps


ALIGN_DIR = Path(__file__).resolve().parents[1]


def test_cpu_phase_forces_physical_collection_off():
    env = {
        "SKIP_COLLECT": "0",
        "SKIP_RAW_SGLANG_COLLECT": "0",
        "ACC_BENCH_REUSE_RAW": "0",
        "SKIP_REPLAY": "0",
    }

    sweeps.apply_execution_phase_contract("cpu", env)

    assert env["SKIP_COLLECT"] == "1"
    assert env["SKIP_RAW_SGLANG_COLLECT"] == "1"
    assert env["ACC_BENCH_REUSE_RAW"] == "1"
    assert env["ACC_BENCH_FORCE_RAW"] == "0"
    assert env["FORCE_RECOLLECT"] == "0"
    assert env["FORCE_RAW_LEAD"] == "0"
    assert env["SKIP_REPLAY"] == "0"
    assert env["SGLANG_USE_CPU_ENGINE"] == "1"
    assert "CUDA_VISIBLE_DEVICES" not in env
    assert "REAL_CUDA_VISIBLE_DEVICES" not in env


@pytest.mark.parametrize(
    "control",
    ("FORCE_RECOLLECT", "FORCE_RAW_LEAD", "ACC_BENCH_FORCE_RAW"),
)
def test_cpu_phase_rejects_physical_collection_controls(control):
    with pytest.raises(ValueError, match=control):
        sweeps.apply_execution_phase_contract("cpu", {control: "1"})


def test_gpu_phase_does_not_rewrite_collection_policy():
    env = {"SKIP_COLLECT": "0", "SKIP_RAW_SGLANG_COLLECT": "0"}

    sweeps.apply_execution_phase_contract("gpu", env)

    assert env == {
        "SKIP_COLLECT": "0",
        "SKIP_RAW_SGLANG_COLLECT": "0",
    }


def test_gpu_pipeline_defers_every_cpu_stage(monkeypatch, tmp_path):
    captured = {}

    monkeypatch.setattr(sweeps, "COMPARE_ROOT", tmp_path)
    monkeypatch.setenv("SKIP_COLLECT", "0")
    monkeypatch.setattr(
        sweeps,
        "build_point_workload_env",
        lambda *_: (
            {
                "WORKLOAD_MODE": "generate_batch",
                "SWEEP_POINT_TIMEOUT_SEC": "1",
            },
            1,
            float("inf"),
        ),
    )
    monkeypatch.setattr(sweeps, "actual_data_available", lambda *_: True)
    monkeypatch.setattr(sweeps, "hisim_replay_available", lambda *_: False)
    monkeypatch.setattr(sweeps, "aic_replay_available", lambda *_: False)
    monkeypatch.setattr(sweeps, "is_actual_config_stale", lambda *_: False)
    monkeypatch.setattr(sweeps, "is_aic_config_stale", lambda *_: False)
    monkeypatch.setattr(
        sweeps,
        "actual_torch_profile_enabled",
        lambda *_: False,
    )
    monkeypatch.setattr(
        sweeps,
        "workload_text_validation_applicable",
        lambda *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        sweeps,
        "record_pipeline_workload_text_guards",
        lambda *_args, **_kwargs: [],
    )
    monkeypatch.setattr(sweeps, "free_ports", lambda: None)

    def fake_run(*_args, **kwargs):
        captured.update(kwargs["env"])
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(sweeps.subprocess, "run", fake_run)

    result = sweeps.run_pipeline(
        "a",
        "single_batch",
        1,
        mape_use_raw=True,
        raw_lead_ready=True,
        execution_phase="gpu",
    )

    assert result["ok"] is True
    assert captured["SKIP_COLLECT"] == "0"
    assert captured["SKIP_RAW_SGLANG_COLLECT"] == "1"
    assert captured["HISIM_SWEEP_EXECUTION_PHASE"] == "gpu"
    assert captured["SKIP_REPLAY"] == "1"
    assert captured["SKIP_COMPARE"] == "1"
    assert captured["SKIP_AIC_REPLAY"] == "1"
    assert captured["SKIP_AIC_COMPARE"] == "1"


def _run_incremental_gpu_point(
    monkeypatch,
    tmp_path,
    *,
    existing_actual,
    actual_stale,
):
    captured = {}
    state = {"collected": False}

    monkeypatch.setattr(sweeps, "COMPARE_ROOT", tmp_path)
    monkeypatch.delenv("SKIP_COLLECT", raising=False)
    monkeypatch.delenv("SKIP_RAW_SGLANG_COLLECT", raising=False)
    monkeypatch.delenv("FORCE_RECOLLECT", raising=False)
    monkeypatch.setattr(
        sweeps,
        "build_point_workload_env",
        lambda *_: (
            {
                "WORKLOAD_MODE": "generate_batch",
                "SWEEP_POINT_TIMEOUT_SEC": "1",
            },
            1,
            float("inf"),
        ),
    )
    monkeypatch.setattr(
        sweeps,
        "actual_data_available",
        lambda *_: existing_actual or state["collected"],
    )
    monkeypatch.setattr(sweeps, "hisim_replay_available", lambda *_: False)
    monkeypatch.setattr(sweeps, "aic_replay_available", lambda *_: False)
    monkeypatch.setattr(
        sweeps,
        "is_actual_config_stale",
        lambda *_: actual_stale and not state["collected"],
    )
    monkeypatch.setattr(sweeps, "is_aic_config_stale", lambda *_: False)
    monkeypatch.setattr(
        sweeps,
        "actual_torch_profile_enabled",
        lambda *_: False,
    )
    monkeypatch.setattr(
        sweeps,
        "workload_text_validation_applicable",
        lambda *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        sweeps,
        "record_pipeline_workload_text_guards",
        lambda *_args, **_kwargs: [],
    )
    monkeypatch.setattr(sweeps, "free_ports", lambda: None)

    def fake_run(*_args, **kwargs):
        captured.update(kwargs["env"])
        if kwargs["env"]["SKIP_COLLECT"] == "0":
            state["collected"] = True
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(sweeps.subprocess, "run", fake_run)

    result = sweeps.run_pipeline(
        "a",
        "single_batch",
        1,
        mape_use_raw=True,
        raw_lead_ready=True,
        execution_phase="gpu",
    )
    return captured, state, result


def test_incremental_gpu_point_reuses_valid_actual(monkeypatch, tmp_path):
    captured, state, result = _run_incremental_gpu_point(
        monkeypatch,
        tmp_path,
        existing_actual=True,
        actual_stale=False,
    )

    assert result["ok"] is True
    assert captured["SKIP_COLLECT"] == "1"
    assert captured["SKIP_RAW_SGLANG_COLLECT"] == "1"
    assert state["collected"] is False


@pytest.mark.parametrize(
    ("existing_actual", "actual_stale"),
    (
        (False, True),
        (True, True),
    ),
)
def test_incremental_gpu_point_collects_missing_or_stale_actual(
    monkeypatch,
    tmp_path,
    existing_actual,
    actual_stale,
):
    captured, state, result = _run_incremental_gpu_point(
        monkeypatch,
        tmp_path,
        existing_actual=existing_actual,
        actual_stale=actual_stale,
    )

    assert result["ok"] is True
    assert captured["SKIP_COLLECT"] == "0"
    assert captured["SKIP_RAW_SGLANG_COLLECT"] == "1"
    assert state["collected"] is True


def _run_deferred_pipeline_shell(tmp_path, execution_phase):
    run_root = tmp_path / "point"
    actual_dir = run_root / "actual"
    raw_dir = run_root / "raw_sglang"
    actual_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    (actual_dir / "events.jsonl").write_text("{}\n", encoding="utf-8")
    (actual_dir / "requests.jsonl").write_text("{}\n", encoding="utf-8")
    (raw_dir / "raw_events.jsonl").write_text("{}\n", encoding="utf-8")

    env = dict(os.environ)
    env.update(
        {
            "RUN_ROOT": str(run_root),
            "ACTUAL_DIR": str(actual_dir),
            "HISIM_DIR": str(run_root / "hisim_real"),
            "COMPARE_DIR": str(run_root / "compare_semantic_two_axis"),
            "RAW_DIR": str(raw_dir),
            "AIC_HISIM_DIR": str(run_root / "hisim_aic"),
            "AIC_COMPARE_DIR": str(run_root / "compare_aic"),
            "HISIM_SWEEP_EXECUTION_PHASE": execution_phase,
            "SKIP_COLLECT": "1",
            "SKIP_RAW_SGLANG_COLLECT": "1",
            "SKIP_REPLAY": "1",
            "SKIP_COMPARE": "1",
            "AIC_HISIM_REPLAY": "1",
            "SKIP_AIC_REPLAY": "1",
            "SKIP_AIC_COMPARE": "1",
            "RAW_SGLANG_COLLECT": "1",
        }
    )
    return subprocess.run(
        ["bash", str(ALIGN_DIR / "run_align_pipeline.sh")],
        cwd=ALIGN_DIR,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_gpu_pipeline_shell_defers_missing_replay_artifacts(tmp_path):
    result = _run_deferred_pipeline_shell(tmp_path, "gpu")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "deferred to the CPU phase" in result.stdout
    assert not (tmp_path / "point/hisim_real/iteration.jsonl").exists()
    assert not (tmp_path / "point/hisim_aic/iteration.jsonl").exists()


def test_generated_run_command_atomically_replaces_itself(tmp_path):
    initial = _run_deferred_pipeline_shell(tmp_path, "gpu")
    assert initial.returncode == 0, initial.stdout + initial.stderr
    command = tmp_path / "point/run_command.sh"

    replay = subprocess.run(
        ["bash", str(command)],
        cwd=ALIGN_DIR,
        capture_output=True,
        text=True,
        check=False,
    )

    assert replay.returncode == 0, replay.stdout + replay.stderr
    assert replay.stdout.count("[pipeline] RUN_ROOT=") == 1
    assert f"[pipeline] RUN_ROOT={tmp_path / 'point'}" in replay.stdout


def test_non_gpu_pipeline_shell_keeps_replay_reuse_fail_closed(tmp_path):
    result = _run_deferred_pipeline_shell(tmp_path, "all")

    assert result.returncode == 1
    assert "missing required file" in result.stderr
    assert "hisim_real/iteration.jsonl" in result.stderr
