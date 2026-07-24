from __future__ import annotations

import json

import pytest

import gsp_workload
from gsp_workload_diagnostics import build_diagnostics


def _write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_decode_diagnostics_report_signed_error_groups_and_unique_kv(tmp_path):
    workload_path = tmp_path / "canonical.jsonl"
    gsp_workload.materialize_workload(
        workload_path,
        order_policy="mixed",
        num_groups=2,
        prompts_per_group=2,
        input_length=10,
        output_length=3,
        shared_prefix_length=6,
        vocab_size=101,
    )
    rows = gsp_workload.load_workload(workload_path)
    rids = [row["rid"] for row in rows]
    actual_path = tmp_path / "actual.jsonl"
    predicted_path = tmp_path / "predicted.jsonl"
    actual = [
        {
            "batch_index": 4,
            "mode": "DECODE",
            "rid_list": rids,
            "request_info": [[1, 10]] * 4,
            "forward_latency": 0.010,
        },
        {
            "batch_index": 5,
            "mode": "DECODE",
            "rid_list": rids[:2],
            "request_info": [[1, 11]] * 2,
            "forward_latency": 0.020,
        },
    ]
    predicted = [
        {**actual[0], "forward_latency": 0.012},
        {**actual[1], "forward_latency": 0.018},
    ]
    _write_jsonl(actual_path, actual)
    _write_jsonl(predicted_path, predicted)

    result = build_diagnostics(workload_path, actual_path, predicted_path)

    assert result["steady_state"]["batch_size"] == 4
    assert result["steady_state"]["signed_error_percent"] == pytest.approx(20.0)
    assert result["stdout_tpot_role"] == "secondary"
    first = result["decode_batches"][0]
    assert first["unique_group_count"] == 2
    assert first["max_group_multiplicity"] == 2
    assert first["unique_kv_tokens"] == 28


def test_session_diagnostics_require_one_group_per_measured_decode_request(tmp_path):
    workload_path = tmp_path / "session.jsonl"
    gsp_workload.materialize_workload(
        workload_path,
        order_policy="mixed",
        num_groups=4,
        prompts_per_group=1,
        input_length=10,
        output_length=3,
        shared_prefix_length=6,
        vocab_size=101,
        session_prefix_prewarm=True,
    )
    rids = [row["rid"] for row in gsp_workload.load_workload(workload_path)]
    iteration = [
        {
            "batch_index": 0,
            "mode": "DECODE",
            "rid_list": rids,
            "request_info": [[1, 10]] * 4,
            "forward_latency": 0.01,
        }
    ]
    actual_path = tmp_path / "actual.jsonl"
    predicted_path = tmp_path / "predicted.jsonl"
    _write_jsonl(actual_path, iteration)
    _write_jsonl(predicted_path, iteration)

    result = build_diagnostics(workload_path, actual_path, predicted_path)

    assert result["session_prefix_prewarm"] is True
    assert result["session_group_uniqueness_required"] is True
    assert result["session_group_uniqueness_passed"] is True
    assert result["session_group_uniqueness_violation_count"] == 0
    assert result["decode_batches"][0]["unique_group_count"] == 4
    assert result["decode_batches"][0]["max_group_multiplicity"] == 1


def test_rps_session_group_collisions_are_reported_without_strict_failure(tmp_path):
    workload_path = tmp_path / "session_rps.jsonl"
    gsp_workload.materialize_workload(
        workload_path,
        order_policy="round_robin",
        num_groups=2,
        prompts_per_group=2,
        request_rate=8.0,
        input_length=10,
        output_length=3,
        shared_prefix_length=6,
        vocab_size=101,
        session_prefix_prewarm=True,
    )
    rids = [row["rid"] for row in gsp_workload.load_workload(workload_path)]
    iteration = [
        {
            "batch_index": 0,
            "mode": "DECODE",
            "rid_list": rids,
            "request_info": [[1, 10]] * 4,
            "forward_latency": 0.01,
        }
    ]
    actual_path = tmp_path / "actual.jsonl"
    predicted_path = tmp_path / "predicted.jsonl"
    _write_jsonl(actual_path, iteration)
    _write_jsonl(predicted_path, iteration)

    result = build_diagnostics(workload_path, actual_path, predicted_path)

    assert result["session_group_uniqueness_required"] is False
    assert result["session_group_uniqueness_passed"] is None
    assert result["session_group_collision_batch_count"] == 1
    assert result["session_group_uniqueness_violation_batch_indices"] == [0]
