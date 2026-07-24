"""Tests for opt-in fixed-schedule batch diagnostics in sweep reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_sweeps


def _write_point(
    root: Path,
    *,
    mismatches: dict[str, int] | None = None,
) -> None:
    compare_dir = root / "sweep_a_rps_point_1" / "compare_aic"
    compare_dir.mkdir(parents=True)
    summary = {
        "actual_batch_count": 2,
        "hisim_batch_count": 2,
        "actual_total_batch_time_s": 3.0,
        "hisim_total_batch_time_s": 2.7,
        "strict_mismatch_count": 0,
        "batch_index_mismatch_count": 0,
        "rank_mismatch_count": 0,
        "mode_mismatch_count": 0,
        "rid_list_mismatch_count": 0,
        "shape_mismatch_count": 0,
        "order_mismatch_count": 0,
    }
    summary.update(mismatches or {})
    (compare_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    rows = [
        {
            "mode_actual": "EXTEND",
            "actual_duration_s": 1.0,
            "hisim_duration_s": 0.9,
        },
        {
            "mode_actual": "DECODE",
            "actual_duration_s": 2.0,
            "hisim_duration_s": 1.8,
        },
    ]
    (compare_dir / "batch_compare.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def _build(root: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.setattr(run_sweeps, "COMPARE_ROOT", root)
    return run_sweeps.build_fixed_schedule_batch_diagnostics(
        ["rps"],
        ["a"],
        [1],
    )


def test_exact_schedule_reports_only_batch_and_mode_totals(tmp_path, monkeypatch):
    _write_point(tmp_path)

    record = _build(tmp_path, monkeypatch)["records"][0]

    assert record["exact_schedule"] is True
    assert record["batch_total_mape_percent"] == pytest.approx(10.0)
    assert record["batch_aic_over_actual_ratio"] == pytest.approx(0.9)
    assert record["modes"]["EXTEND"]["total_mape_percent"] == pytest.approx(10.0)
    assert record["modes"]["DECODE"]["total_mape_percent"] == pytest.approx(10.0)
    assert "actual_schedule_mean_mape_percent" not in record
    assert "phase_amplification_percentage_points" not in record


def test_semantic_mismatch_hides_all_fixed_schedule_mapes(tmp_path, monkeypatch):
    _write_point(tmp_path, mismatches={"shape_mismatch_count": 1})

    record = _build(tmp_path, monkeypatch)["records"][0]

    assert record["exact_schedule"] is False
    assert record["batch_total_mape_percent"] is None
    assert record["modes"]["EXTEND"]["total_mape_percent"] is None
    assert record["modes"]["DECODE"]["total_mape_percent"] is None


def test_batch_count_mismatch_hides_fixed_schedule_mape(tmp_path, monkeypatch):
    _write_point(tmp_path, mismatches={"hisim_batch_count": 3})

    record = _build(tmp_path, monkeypatch)["records"][0]

    assert record["exact_schedule"] is False
    assert record["batch_total_mape_percent"] is None


def test_markdown_excludes_request_level_mape(tmp_path, monkeypatch):
    _write_point(tmp_path)
    summary = _build(tmp_path, monkeypatch)

    markdown = run_sweeps.generate_fixed_schedule_batch_markdown(summary)

    assert "Auxiliary Fixed-Schedule Batch Timing" in markdown
    assert "`10.00%`" in markdown
    assert "`0.900x`" in markdown
    assert "request-level MAPE are intentionally excluded" in markdown
    assert "TTFT" in markdown
    assert "Free ACC" not in markdown
    assert "`exact`" in markdown


def test_free_ports_only_checks_configured_ports(monkeypatch, capsys):
    checked = []
    monkeypatch.setenv("PARALLEL_SWEEP", "1")
    monkeypatch.setenv("PORT", "32120")
    monkeypatch.setenv("RAW_PORT", "32121")
    monkeypatch.setenv("ACC_BENCH_REAL_PORT", "32120")
    monkeypatch.setenv("ACC_BENCH_SIM_PORT", "32122")
    monkeypatch.setattr(
        run_sweeps,
        "_port_has_listener",
        lambda port: checked.append(port) or False,
    )

    run_sweeps.free_ports()

    assert checked == [32120, 32121, 32122]
    assert "ports are free: 32120, 32121, 32122" in capsys.readouterr().out


def test_free_ports_fails_closed_when_port_is_occupied(monkeypatch):
    monkeypatch.setenv("PORT", "32120")
    monkeypatch.setenv("RAW_PORT", "32121")
    monkeypatch.setenv("ACC_BENCH_REAL_PORT", "32120")
    monkeypatch.setenv("ACC_BENCH_SIM_PORT", "32122")
    monkeypatch.setattr(
        run_sweeps,
        "_port_has_listener",
        lambda port: port == 32121,
    )

    with pytest.raises(RuntimeError, match="32121"):
        run_sweeps.free_ports()


def test_apply_scenario_env_overrides_updates_lengths():
    scenarios = {
        "b": {"input_len": 32768, "output_len": 128, "prefix_len": 29491}
    }

    run_sweeps.apply_scenario_env_overrides(
        scenarios,
        {
            "SCENARIO_B_INPUT_LEN": "16384",
            "SCENARIO_B_PREFIX_LEN": "14745",
        },
    )

    assert scenarios["b"] == {
        "input_len": 16384,
        "output_len": 128,
        "prefix_len": 14745,
    }


def test_apply_scenario_env_overrides_rejects_invalid_prefix():
    scenarios = {
        "b": {"input_len": 32768, "output_len": 128, "prefix_len": 29491}
    }

    with pytest.raises(ValueError, match="prefix_len"):
        run_sweeps.apply_scenario_env_overrides(
            scenarios,
            {"SCENARIO_B_INPUT_LEN": "16384"},
        )
