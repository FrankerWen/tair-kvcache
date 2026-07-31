from __future__ import annotations

import hashlib
import json

from hisim.align import gsp_workload
from hisim.align.validate_stream_text_output import (
    validate_stream_text_output,
    workload_shape_sha256,
)
from hisim.simulation.bench_serving import (
    RequestFuncOutput,
    build_stream_text_validation,
    observe_sglang_stream_frame,
)


def _write_dataset(path, *, token_base: int = 1000) -> None:
    rows = [
        {
            "rid": "rid-0",
            "timestamp": 0.0,
            "input_length": 3,
            "output_length": 2,
            "input_ids": [token_base, token_base + 1, token_base + 2],
            "output_ids": [],
            "final_prefix_cache_len": 0,
        },
        {
            "rid": "rid-1",
            "timestamp": 0.25,
            "input_length": 3,
            "output_length": 2,
            "input_ids": [token_base + 10, token_base + 11, token_base + 12],
            "output_ids": [],
            "final_prefix_cache_len": 0,
        },
    ]
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _write_metrics(path, validation: dict) -> None:
    path.write_text(
        json.dumps(
            {
                "completed": 2,
                "stream_text_validation": validation,
            }
        )
        + "\n",
        encoding="utf-8",
    )


def _validation_summary(
    *,
    empty_first: bool = False,
    first_replacement: bool = False,
    post_replacement: bool = False,
    unclassified_replacement: bool = False,
    legacy_replacement: bool = False,
):
    replacement_rids = []
    if first_replacement or post_replacement or unclassified_replacement:
        replacement_rids.append("rid-1")
    if legacy_replacement:
        replacement_rids.append("rid-1")
    invalid_rids = []
    if empty_first:
        invalid_rids.append("rid-0")
    if first_replacement or unclassified_replacement or legacy_replacement:
        invalid_rids.append("rid-1")
    summary = {
        "schema": (
            "hisim_stream_text_validation.v1"
            if legacy_replacement
            else "hisim_stream_text_validation.v2"
        ),
        "applicable": True,
        "passed": not invalid_rids,
        "request_count": 2,
        "successful_request_count": 2,
        "failed_request_count": 0,
        "failed_request_rids": [],
        "first_token_not_observed_count": 0,
        "first_token_not_observed_rids": [],
        "first_token_payload_empty_count": 1 if empty_first else 0,
        "first_token_payload_empty_rids": ["rid-0"] if empty_first else [],
        "replacement_char_request_count": len(replacement_rids),
        "replacement_char_rids": replacement_rids,
        "invalid_request_count": len(set(invalid_rids)),
        "invalid_rids": sorted(set(invalid_rids)),
        "warning_request_count": int(post_replacement),
        "warning_rids": ["rid-1"] if post_replacement else [],
    }
    if not legacy_replacement:
        summary.update(
            {
                "first_token_replacement_char_request_count": int(
                    first_replacement
                ),
                "first_token_replacement_char_rids": (
                    ["rid-1"] if first_replacement else []
                ),
                "post_first_token_replacement_char_request_count": int(
                    post_replacement
                ),
                "post_first_token_replacement_char_rids": (
                    ["rid-1"] if post_replacement else []
                ),
                "unclassified_replacement_char_request_count": int(
                    unclassified_replacement
                ),
                "unclassified_replacement_char_rids": (
                    ["rid-1"] if unclassified_replacement else []
                ),
            }
        )
    return summary


def test_stream_observation_records_empty_token_one_and_replacement_character():
    output = RequestFuncOutput(rid="rid-0", success=True)

    observe_sglang_stream_frame(
        output, {"text": "", "meta_info": {"completion_tokens": 1}}
    )
    observe_sglang_stream_frame(
        output, {"text": "ok�", "meta_info": {"completion_tokens": 2}}
    )

    summary = build_stream_text_validation([output], applicable=True)
    assert output.first_stream_completion_tokens == 1
    assert output.first_stream_text == ""
    assert summary["first_token_payload_empty_rids"] == ["rid-0"]
    assert summary["replacement_char_rids"] == ["rid-0"]
    assert summary["first_token_replacement_char_rids"] == []
    assert summary["post_first_token_replacement_char_rids"] == ["rid-0"]
    assert summary["warning_rids"] == ["rid-0"]
    assert summary["passed"] is False


def test_stream_observation_rejects_first_token_replacement_character():
    output = RequestFuncOutput(rid="rid-0", success=True)

    observe_sglang_stream_frame(
        output, {"text": "�", "meta_info": {"completion_tokens": 1}}
    )
    observe_sglang_stream_frame(
        output, {"text": "ok", "meta_info": {"completion_tokens": 2}}
    )

    summary = build_stream_text_validation([output], applicable=True)
    assert summary["first_token_replacement_char_rids"] == ["rid-0"]
    assert summary["post_first_token_replacement_char_rids"] == []
    assert summary["invalid_rids"] == ["rid-0"]
    assert summary["passed"] is False


def test_stream_observation_warns_for_post_first_token_replacement_character():
    output = RequestFuncOutput(rid="rid-0", success=True)

    observe_sglang_stream_frame(
        output, {"text": "ok", "meta_info": {"completion_tokens": 1}}
    )
    observe_sglang_stream_frame(
        output, {"text": "later�", "meta_info": {"completion_tokens": 2}}
    )

    summary = build_stream_text_validation([output], applicable=True)
    assert summary["first_token_replacement_char_rids"] == []
    assert summary["post_first_token_replacement_char_rids"] == ["rid-0"]
    assert summary["invalid_rids"] == []
    assert summary["warning_rids"] == ["rid-0"]
    assert summary["passed"] is True


def test_guard_passes_and_preserves_shape_when_only_input_ids_change(tmp_path):
    dataset = tmp_path / "dataset.jsonl"
    metrics = tmp_path / "metrics.jsonl"
    _write_dataset(dataset, token_base=1000)
    expected_shape = workload_shape_sha256(dataset)
    _write_metrics(metrics, _validation_summary())

    result = validate_stream_text_output(
        metrics_path=metrics,
        dataset_path=dataset,
        expected_request_count=2,
        expected_shape_sha256=expected_shape,
        phase="raw",
        content_parameter="GENERATE_TOKEN_BASE",
        content_value="1000",
    )
    assert result["passed"] is True
    assert result["retryable"] is False
    assert result["dataset_sha256"] == hashlib.sha256(dataset.read_bytes()).hexdigest()

    _write_dataset(dataset, token_base=2000)
    assert workload_shape_sha256(dataset) == expected_shape


def test_workload_shape_hash_tracks_timestamp_changes(tmp_path):
    dataset = tmp_path / "dataset.jsonl"
    _write_dataset(dataset)
    expected_shape = workload_shape_sha256(dataset)
    rows = [json.loads(line) for line in dataset.read_text().splitlines()]
    rows[1]["timestamp"] = 0.5
    dataset.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )

    assert workload_shape_sha256(dataset) != expected_shape


def test_guard_marks_empty_first_payload_and_first_replacement_as_retryable(tmp_path):
    dataset = tmp_path / "dataset.jsonl"
    metrics = tmp_path / "metrics.jsonl"
    _write_dataset(dataset)
    _write_metrics(
        metrics,
        _validation_summary(empty_first=True, first_replacement=True),
    )

    result = validate_stream_text_output(
        metrics_path=metrics,
        dataset_path=dataset,
        expected_request_count=2,
        phase="actual",
        content_parameter="GENERATE_TOKEN_BASE",
        content_value="1000",
    )
    assert result["passed"] is False
    assert result["retryable"] is True
    assert result["retryable_reasons"] == [
        "first_token_payload_empty",
        "first_token_replacement_character",
    ]
    assert result["warning_reasons"] == []
    assert result["infrastructure_reasons"] == []


def test_guard_passes_with_warning_for_post_first_replacement(tmp_path):
    dataset = tmp_path / "dataset.jsonl"
    metrics = tmp_path / "metrics.jsonl"
    _write_dataset(dataset)
    _write_metrics(metrics, _validation_summary(post_replacement=True))

    result = validate_stream_text_output(
        metrics_path=metrics,
        dataset_path=dataset,
        expected_request_count=2,
        phase="actual",
        content_parameter="GENERATE_TOKEN_BASE",
        content_value="1000",
    )
    assert result["passed"] is True
    assert result["retryable"] is False
    assert result["retryable_reasons"] == []
    assert result["warning_reasons"] == [
        "post_first_token_replacement_character"
    ]


def test_guard_keeps_empty_first_payload_retryable_when_later_text_warns(tmp_path):
    dataset = tmp_path / "dataset.jsonl"
    metrics = tmp_path / "metrics.jsonl"
    _write_dataset(dataset)
    _write_metrics(
        metrics,
        _validation_summary(empty_first=True, post_replacement=True),
    )

    result = validate_stream_text_output(
        metrics_path=metrics,
        dataset_path=dataset,
        expected_request_count=2,
        phase="raw",
        content_parameter="GENERATE_TOKEN_BASE",
        content_value="1000",
    )
    assert result["passed"] is False
    assert result["retryable"] is True
    assert result["retryable_reasons"] == ["first_token_payload_empty"]
    assert result["warning_reasons"] == [
        "post_first_token_replacement_character"
    ]


def test_guard_fails_closed_for_legacy_unclassified_replacement(tmp_path):
    dataset = tmp_path / "dataset.jsonl"
    metrics = tmp_path / "metrics.jsonl"
    _write_dataset(dataset)
    _write_metrics(metrics, _validation_summary(legacy_replacement=True))

    result = validate_stream_text_output(
        metrics_path=metrics,
        dataset_path=dataset,
        expected_request_count=2,
        phase="raw",
        content_parameter="GENERATE_TOKEN_BASE",
        content_value="1000",
    )
    assert result["passed"] is False
    assert result["retryable"] is True
    assert result["retryable_reasons"] == [
        "replacement_character_unclassified"
    ]
    assert result["warning_reasons"] == []


def test_guard_treats_shape_change_as_non_retryable(tmp_path):
    dataset = tmp_path / "dataset.jsonl"
    metrics = tmp_path / "metrics.jsonl"
    _write_dataset(dataset)
    _write_metrics(metrics, _validation_summary(empty_first=True))

    result = validate_stream_text_output(
        metrics_path=metrics,
        dataset_path=dataset,
        expected_request_count=2,
        expected_shape_sha256="different-shape",
        phase="raw",
        content_parameter="GENERATE_TOKEN_BASE",
        content_value="1000",
    )
    assert result["passed"] is False
    assert result["retryable"] is False
    assert result["retryable_reasons"] == ["first_token_payload_empty"]
    assert result["infrastructure_reasons"][0].startswith("workload_shape_changed:")


def test_gsp_content_seed_changes_content_but_not_semantic_shape(tmp_path):
    dataset = tmp_path / "gsp.jsonl"
    gsp_workload.materialize_workload(
        dataset,
        order_policy="mixed",
        num_groups=2,
        prompts_per_group=2,
        input_length=8,
        output_length=2,
        shared_prefix_length=4,
        content_seed=11,
        order_seed=7,
        arrival_seed=5,
        request_rate=3.0,
        vocab_size=257,
    )
    first_shape = workload_shape_sha256(dataset)
    first_rows = gsp_workload.load_workload(dataset)

    gsp_workload.materialize_workload(
        dataset,
        order_policy="mixed",
        num_groups=2,
        prompts_per_group=2,
        input_length=8,
        output_length=2,
        shared_prefix_length=4,
        content_seed=12,
        order_seed=7,
        arrival_seed=5,
        request_rate=3.0,
        vocab_size=257,
    )
    second_rows = gsp_workload.load_workload(dataset)

    assert workload_shape_sha256(dataset) == first_shape
    assert [row["input_ids"] for row in second_rows] != [
        row["input_ids"] for row in first_rows
    ]
    assert [row["dispatch_index"] for row in second_rows] == [
        row["dispatch_index"] for row in first_rows
    ]
