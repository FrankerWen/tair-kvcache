"""Tests for timing-source-safe top-level layer contributions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_sweeps


def _write_op_breakdown(run_root: Path) -> None:
    path = (
        run_root
        / "compare_aic"
        / "op_breakdown_visual"
        / "aic_sglang_op_breakdown.json"
    )
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "sglang": {
                    "stages": {
                        "prefill_sum": {"aic_aligned_total_ms": 100.0},
                        "decode_avg_per_token": {
                            "aic_aligned_total_ms": 4.0,
                            "decode_weight": 32,
                        },
                    }
                },
                "aic": {
                    "stages": {
                        "prefill_sum": {"total_ms": 108.0},
                        "decode_avg_per_token": {
                            "total_ms": 5.0,
                            "decode_weight": 32,
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )


def test_single_batch_operator_signal_uses_profile_gpu_totals(tmp_path):
    run_root = tmp_path / "sweep_a_single_batch_point_2"
    _write_op_breakdown(run_root)

    signal = run_sweeps.load_single_batch_profile_operator_signal(
        run_root,
        request_count=2,
    )

    assert signal is not None
    # ((108 + 5*32) - (100 + 4*32)) / 2 = 20 ms/request.
    assert signal["operator_gap_per_request_abs_ms"] == pytest.approx(20.0)
    assert signal["operator_profile_gap_per_request_signed_ms"] == pytest.approx(20.0)
    assert signal["operator_contribution_source"] == (
        "torch_profiler_gpu_kernel+aic_op_breakdown"
    )


def test_single_batch_operator_signal_rejects_decode_weight_mismatch(tmp_path):
    run_root = tmp_path / "sweep_a_single_batch_point_2"
    _write_op_breakdown(run_root)
    path = (
        run_root
        / "compare_aic"
        / "op_breakdown_visual"
        / "aic_sglang_op_breakdown.json"
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    data["aic"]["stages"]["decode_avg_per_token"]["decode_weight"] = 31
    path.write_text(json.dumps(data), encoding="utf-8")

    assert (
        run_sweeps.load_single_batch_profile_operator_signal(
            run_root,
            request_count=2,
        )
        is None
    )


def test_sweep_summary_replaces_host_only_operator_gap(tmp_path, monkeypatch):
    run_root = tmp_path / "sweep_a_single_batch_point_2"
    compare_dir = run_root / "compare_aic"
    compare_dir.mkdir(parents=True)
    (compare_dir / "error_attribution.json").write_text(
        json.dumps(
            {
                "prediction": "hisim_aic",
                "layers": {
                    "test_operation": {},
                    "serving_streaming": {"matched_request_count": 2},
                    "scheduling_launch": {},
                    "operator_model": {
                        "batch_duration_reliability": "host_timing_only",
                        "actual_vs_prediction_metric_mape_percent": {
                            "mean_e2e_latency_ms": 1.0
                        },
                    },
                },
                "visualization_values_ms": {
                    "operator_batch_gap_per_request_abs": 999.0
                },
            }
        ),
        encoding="utf-8",
    )
    _write_op_breakdown(run_root)
    monkeypatch.setattr(run_sweeps, "COMPARE_ROOT", tmp_path)

    summary = run_sweeps.build_sweep_error_attribution_summary(
        ["single_batch"],
        ["a"],
        [2],
    )

    record = summary["records"][0]
    assert record["operator_host_batch_gap_per_request_abs_ms"] == pytest.approx(999.0)
    assert record["operator_gap_per_request_abs_ms"] == pytest.approx(20.0)
    assert record["operator_contribution_source"] == (
        "torch_profiler_gpu_kernel+aic_op_breakdown"
    )


def test_rps_summary_anchors_top_level_mape_to_acc_artifact(tmp_path, monkeypatch):
    run_root = tmp_path / "sweep_d_rps_point_1"
    compare_dir = run_root / "compare_aic"
    compare_dir.mkdir(parents=True)
    (compare_dir / "error_attribution.json").write_text(
        json.dumps(
            {
                "prediction": "hisim_aic",
                "layers": {
                    "test_operation": {},
                    "serving_streaming": {"matched_request_count": 30},
                    "scheduling_launch": {},
                    "operator_model": {
                        "actual_vs_prediction_metric_mape_percent": {
                            "mean_ttft_ms": 1343.24,
                            "mean_e2e_latency_ms": 12.48,
                        }
                    },
                },
                "visualization_values_ms": {},
            }
        ),
        encoding="utf-8",
    )
    acc_dir = run_root / "acc_bench" / "compare"
    acc_dir.mkdir(parents=True)
    (acc_dir / "acc_bench_mape.json").write_text(
        json.dumps(
            {
                "mean_mape_percent": 9.97,
                "metrics": {"mean_ttft_ms": {"mape_percent": 41.90}},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(run_sweeps, "COMPARE_ROOT", tmp_path)

    summary = run_sweeps.build_sweep_error_attribution_summary(
        ["rps"],
        ["d"],
        [1],
    )

    record = summary["records"][0]
    assert record["trace_actual_vs_prediction_mean_mape_percent"] == pytest.approx(677.86)
    assert record["acc_mean_mape_percent"] == pytest.approx(9.97)
    assert record["acc_metric_mape_percent"]["mean_ttft_ms"] == pytest.approx(41.90)


def test_single_batch_layer_markdown_uses_acc_mape_and_absolute_signals():
    markdown = run_sweeps.generate_per_point_layer_markdown(
        {
            "records": [
                {
                    "method": "single_batch",
                    "scenario": "a",
                    "point": 1,
                    "prediction": "hisim_aic",
                    "trace_actual_vs_prediction_mean_mape_percent": 273.46,
                    "acc_mean_mape_percent": 9.97,
                    "test_jitter_ttft_abs_ms": 1.0,
                    "scheduling_queue_admission_ms": 2.0,
                    "operator_gap_per_request_abs_ms": 3.0,
                    "operator_aic_skipping_interpolation_count": 4,
                    "operator_aic_oom_warning_count": 0,
                }
            ]
        },
        ["single_batch"],
        ["a"],
        [1],
    )

    assert "ACC-Driven Per-Point Diagnostic Signals" in markdown
    assert "ACC MAPE" in markdown
    assert "`9.97%`" in markdown
    assert "273.46" not in markdown
    assert "AIC timing gap/request ms" in markdown
    assert "invented contribution percentages" in markdown
    assert "Dominant" not in markdown
