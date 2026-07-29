import json
from types import SimpleNamespace

import run_sweeps as sweeps


def test_explicit_acc_raw_reuse_never_launches_physical_collection(
    tmp_path, monkeypatch
):
    run_root = tmp_path / "sweep_a_rps_point_1"
    raw_dir = run_root / "raw_sglang"
    raw_dir.mkdir(parents=True)
    (raw_dir / "raw_events.jsonl").write_text("{}\n", encoding="utf-8")
    (raw_dir / "client_metrics.jsonl").write_text(
        json.dumps({"completed": 30}) + "\n", encoding="utf-8"
    )
    (run_root / "bench_serving_dataset.jsonl").write_text(
        "{}\n", encoding="utf-8"
    )

    monkeypatch.setattr(sweeps, "COMPARE_ROOT", tmp_path)
    monkeypatch.setenv("ACC_BENCH_REUSE_RAW", "1")
    monkeypatch.setenv("WORKLOAD_TEXT_VALIDATION", "0")
    monkeypatch.delenv("SKIP_RAW_SGLANG_COLLECT", raising=False)

    def fail_if_run(*args, **kwargs):
        raise AssertionError("physical raw collection was launched")

    monkeypatch.setattr(sweeps.subprocess, "run", fail_if_run)

    assert sweeps.ensure_raw_lead_point("a", "rps", 1) is True
    assert (raw_dir / "summary.json").exists()


def test_incremental_raw_lead_reuses_valid_artifacts(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(sweeps, "COMPARE_ROOT", tmp_path)
    monkeypatch.delenv("ACC_BENCH_REUSE_RAW", raising=False)
    monkeypatch.delenv("SKIP_RAW_SGLANG_COLLECT", raising=False)
    monkeypatch.delenv("FORCE_RECOLLECT", raising=False)
    monkeypatch.delenv("FORCE_RAW_LEAD", raising=False)
    monkeypatch.setattr(
        sweeps,
        "build_point_workload_env",
        lambda *_: ({}, 1, float("inf")),
    )
    monkeypatch.setattr(sweeps, "raw_lead_available", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(sweeps, "write_raw_summary_from_metrics", lambda *_: True)

    def fail_if_run(*_args, **_kwargs):
        raise AssertionError("valid raw artifacts were recollected")

    monkeypatch.setattr(sweeps.subprocess, "run", fail_if_run)

    assert sweeps.ensure_raw_lead_point("a", "rps", 1) is True


def test_incremental_raw_lead_collects_invalid_artifacts(
    tmp_path,
    monkeypatch,
):
    calls = {"validation": 0, "collection": 0}

    monkeypatch.setattr(sweeps, "COMPARE_ROOT", tmp_path)
    monkeypatch.delenv("ACC_BENCH_REUSE_RAW", raising=False)
    monkeypatch.delenv("SKIP_RAW_SGLANG_COLLECT", raising=False)
    monkeypatch.delenv("FORCE_RECOLLECT", raising=False)
    monkeypatch.delenv("FORCE_RAW_LEAD", raising=False)
    monkeypatch.setattr(
        sweeps,
        "build_point_workload_env",
        lambda *_: (
            {"SWEEP_POINT_TIMEOUT_SEC": "1"},
            1,
            float("inf"),
        ),
    )

    def fake_raw_validation(*_args, **_kwargs):
        calls["validation"] += 1
        return calls["validation"] > 1

    def fake_run(*_args, **_kwargs):
        calls["collection"] += 1
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(sweeps, "raw_lead_available", fake_raw_validation)
    monkeypatch.setattr(sweeps, "free_ports", lambda: None)
    monkeypatch.setattr(sweeps.subprocess, "run", fake_run)
    monkeypatch.setattr(sweeps, "record_workload_text_guard", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(sweeps, "write_raw_summary_from_metrics", lambda *_: True)

    assert sweeps.ensure_raw_lead_point("a", "rps", 1) is True
    assert calls == {"validation": 2, "collection": 1}
