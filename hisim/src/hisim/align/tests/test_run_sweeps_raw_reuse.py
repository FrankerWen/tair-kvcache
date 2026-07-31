import json
from types import SimpleNamespace

import run_sweeps as sweeps


def _write_minimal_acc_reuse_artifacts(run_root):
    acc_dir = run_root / sweeps.ACC_BENCH_DIR
    compare_dir = run_root / sweeps.ACC_BENCH_COMPARE_DIR
    (run_root / "raw_sglang").mkdir(parents=True)
    (run_root / "bench_serving_dataset.jsonl").write_text("{}\n", encoding="utf-8")
    (run_root / "raw_sglang" / "client_metrics.jsonl").write_text(
        "{}\n", encoding="utf-8"
    )
    for subdir in ("hisim", "hisim_aic"):
        target = acc_dir / subdir
        target.mkdir(parents=True)
        (target / "bench_metrics.json").write_text(
            json.dumps({"schema": "hisim_acc_bench_metrics_summary.v1"}) + "\n",
            encoding="utf-8",
        )
    compare_dir.mkdir(parents=True)
    (compare_dir / sweeps.ACC_BENCH_HISIM_MAPE_FILENAME).write_text(
        json.dumps(
            {
                "schema": "hisim_acc_bench_compare.v2",
                "prediction": "hisim",
                "prediction_time_domain": "bench_serving_simulation",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (acc_dir / "run_commands.json").write_text(
        json.dumps(
            {
                "schema": "hisim_acc_bench_run_commands.v2",
                "commands": {
                    "raw_client": [],
                    "hisim_client": [],
                    "hisim_server": [],
                    "hisim_aic_client": [],
                },
                "steps": {
                    "hisim_client": {"ran": True},
                    "hisim_server": {"ran": True},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "artifacts": {
            "raw_output_jsonl": str(
                run_root / "raw_sglang" / "client_metrics.jsonl"
            )
        },
        "dataset": {
            "path": str(run_root / "bench_serving_dataset.jsonl"),
            "token_base": 1000,
        },
        "workload": {"method": "rps"},
    }


def test_acc_raw_reuse_legacy_workload_does_not_require_gsp_manifest(
    tmp_path, monkeypatch
):
    run_root = tmp_path / "sweep_a_rps_point_1"
    report = _write_minimal_acc_reuse_artifacts(run_root)
    monkeypatch.setattr(sweeps, "workload_text_guard_matches", lambda *_: True)
    monkeypatch.setattr(
        sweeps,
        "workload_manifest_matches_env",
        lambda *_: (_ for _ in ()).throw(
            AssertionError("legacy workload must not require a GSP manifest")
        ),
    )

    assert sweeps.acc_bench_result_matches_raw_lead(
        run_root,
        report,
        {"GENERATE_TOKEN_BASE": "1000"},
    )


def test_acc_raw_reuse_canonical_workload_still_requires_matching_manifest(
    tmp_path, monkeypatch
):
    run_root = tmp_path / "sweep_b_mixed_rps_point_1"
    report = _write_minimal_acc_reuse_artifacts(run_root)
    monkeypatch.setattr(sweeps, "workload_text_guard_matches", lambda *_: True)
    monkeypatch.setattr(sweeps, "workload_manifest_matches_env", lambda *_: False)

    assert not sweeps.acc_bench_result_matches_raw_lead(
        run_root,
        report,
        {
            "CANONICAL_WORKLOAD_PATH": str(
                run_root / "bench_serving_dataset.jsonl"
            ),
            "GENERATE_TOKEN_BASE": "1000",
        },
    )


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
