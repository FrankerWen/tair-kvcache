import json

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
