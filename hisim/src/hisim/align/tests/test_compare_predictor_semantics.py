import json

from compare_traces import compare_predictor_events


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_aic_breakdown_proves_predictor_batch_semantics(tmp_path):
    write_jsonl(
        tmp_path / "events.jsonl",
        [{"event": "hisim_aic_predictor_config"}],
    )
    write_jsonl(
        tmp_path / "iteration.jsonl",
        [
            {"batch_index": 0, "request_info": [[8192, 0]]},
            {"batch_index": 1, "request_info": [[1, 8192]]},
        ],
    )
    write_jsonl(
        tmp_path / "aic_op_breakdown.jsonl",
        [
            {
                "batch_index": 0,
                "request_info": [[8192, 0]],
                "final_predicted_latency_s": 0.5,
            },
            {
                "batch_index": 1,
                "request_info": [[1, 8192]],
                "final_predicted_latency_s": 0.01,
            },
        ],
    )

    rows = compare_predictor_events(tmp_path, expected_count=2)

    assert len(rows) == 2
    assert all(row["strict_match"] for row in rows)
    assert all(row["mismatch_kind"] is None for row in rows)
    assert all(
        row["raw"]["source_artifact"] == "aic_op_breakdown.jsonl"
        for row in rows
    )


def test_aic_breakdown_request_shape_mismatch_is_an_error(tmp_path):
    write_jsonl(
        tmp_path / "iteration.jsonl",
        [{"batch_index": 0, "request_info": [[8192, 0]]}],
    )
    write_jsonl(
        tmp_path / "aic_op_breakdown.jsonl",
        [
            {
                "batch_index": 0,
                "request_info": [[4096, 0]],
                "final_predicted_latency_s": 0.5,
            }
        ],
    )

    rows = compare_predictor_events(tmp_path, expected_count=1)

    assert len(rows) == 1
    assert rows[0]["strict_match"] is False
    assert rows[0]["mismatch_kind"] == "predictor_request_info_mismatch"


def test_missing_predictor_evidence_keeps_count_mismatch(tmp_path):
    write_jsonl(
        tmp_path / "iteration.jsonl",
        [{"batch_index": 0, "request_info": [[8192, 0]]}],
    )

    rows = compare_predictor_events(tmp_path, expected_count=1)

    assert rows == [
        {
            "index": 0,
            "semantic_type": "predictor_replay",
            "severity": "error",
            "strict_match": False,
            "mismatch_kind": "predictor_event_count_mismatch",
            "predictor_event_count": 0,
            "expected_count": 1,
        }
    ]


def test_session_prefix_prewarm_predictor_events_are_excluded(tmp_path):
    write_jsonl(
        tmp_path / "events.jsonl",
        [
            {
                "event": "hisim_session_prefix_prewarm_begin",
                "excluded_from_metrics": True,
            },
            {
                "event": "trace_replay_predictor",
                "batch_index": 0,
                "request_info": [[8192, 0]],
                "expected_request_info": [[3277, 29491]],
                "matched": False,
            },
            {
                "event": "hisim_session_prefix_prewarm_end",
                "excluded_from_metrics": True,
            },
            {
                "event": "trace_replay_predictor",
                "batch_index": 1,
                "request_info": [[3277, 29491]],
                "expected_request_info": [[3277, 29491]],
                "matched": True,
            },
        ],
    )

    rows = compare_predictor_events(tmp_path, expected_count=1)

    assert len(rows) == 1
    assert rows[0]["strict_match"] is True
    assert rows[0]["request_info"] == [[3277, 29491]]


def test_explicitly_excluded_predictor_event_is_ignored(tmp_path):
    write_jsonl(
        tmp_path / "events.jsonl",
        [
            {
                "event": "trace_replay_predictor",
                "batch_index": 0,
                "request_info": [[8192, 0]],
                "expected_request_info": [[3277, 29491]],
                "matched": False,
                "excluded_from_metrics": True,
            },
            {
                "event": "trace_replay_predictor",
                "batch_index": 1,
                "request_info": [[3277, 29491]],
                "expected_request_info": [[3277, 29491]],
                "matched": True,
            },
        ],
    )

    rows = compare_predictor_events(tmp_path, expected_count=1)

    assert len(rows) == 1
    assert rows[0]["strict_match"] is True
