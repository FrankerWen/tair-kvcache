import json
import sys
from pathlib import Path

import pytest
from hisim.dataset.dataset_args import DatasetArgs
from hisim.dataset.hisim_collection import HisimCollectionDataset
from hisim.simulation.types import BenchmarkConfig

CUSTOM_ALIGN_ROOT = Path(__file__).resolve().parents[3] / "hisim_sglang_align"
if CUSTOM_ALIGN_ROOT.exists() and str(CUSTOM_ALIGN_ROOT) not in sys.path:
    sys.path.insert(0, str(CUSTOM_ALIGN_ROOT))

replay = pytest.importorskip("run_hisim_replay")
JsonlReplayDataset = replay.JsonlReplayDataset


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_custom_requests_jsonl_loads_in_official_and_custom_replay(tmp_path):
    requests_path = tmp_path / "requests.jsonl"
    rows = [
        {
            "rid": "req-0",
            "timestamp": 100.0,
            "input_ids": [1, 2, 3],
            "input_length": 3,
            "output_length": 5,
            "requested_output_length": 5,
            "actual_output_length": 4,
            "queue_start": 100.125,
            "queue_end": 100.25,
            "finish_time": 101.0,
            "final_prefix_cache_len": 0,
        },
        {
            "rid": "req-1",
            "timestamp": 101.0,
            "input_ids": [4, 5],
            "input_length": 2,
            "requested_output_length": 7,
            "actual_output_length": 6,
            "queue_start": 101.5,
            "queue_end": 101.75,
            "finish_time": 102.5,
            "final_prefix_cache_len": 1,
        },
    ]
    _write_jsonl(requests_path, rows)

    official = HisimCollectionDataset(
        tokenizer=None,
        args=DatasetArgs(name="hisim_collection", filepath=str(requests_path)),
    )
    assert len(official) == 2
    assert official[0].token_ids == [1, 2, 3]
    assert official[0].input_length == 3
    assert official[0].output_length == 5
    assert official[1].output_length == 7
    assert getattr(official[0], "rid") == "req-0"
    assert official[0].custom_params["rid"] == "req-0"
    assert official[0].custom_params["created_time"] == 0.0
    assert official[1].custom_params["created_time"] == 1.0
    assert official[0].custom_params["queue_start"] == 0.125
    assert official[0].custom_params["queue_end"] == 0.25
    assert official[0].custom_params["finish_time"] == 1.0
    assert official[1].custom_params["requested_output_length"] == 7
    assert official[1].custom_params["actual_output_length"] == 6
    assert official[0].custom_params["shared_prefix_length"] == 0
    assert official[0].custom_params["shared_prefix_id"] is None
    # A declared cached prefix that is not shared by another request remains
    # independent for memory accounting.
    assert official[1].custom_params["shared_prefix_length"] == 0
    assert official[1].custom_params["shared_prefix_id"] is None

    custom_no_queue = JsonlReplayDataset(
        requests_path,
        with_queue_start=False,
        output_length_source="requested",
        clock=None,
    )
    assert custom_no_queue.requests[0].output_length == 5
    assert custom_no_queue.requests[1].output_length == 7
    assert custom_no_queue.requests[0].custom_params["created_time"] == 0.0
    assert custom_no_queue.requests[1].custom_params["created_time"] == 1.0
    assert "queue_start" not in custom_no_queue.requests[0].custom_params

    custom_with_queue = JsonlReplayDataset(
        requests_path,
        with_queue_start=True,
        output_length_source="requested",
        clock=None,
    )
    assert custom_with_queue.requests[0].custom_params["queue_start"] == 0.125
    assert custom_with_queue.requests[1].custom_params["queue_start"] == 1.5


def test_official_loader_keeps_legacy_schema_and_defaults(tmp_path):
    requests_path = tmp_path / "official_requests.jsonl"
    _write_jsonl(
        requests_path,
        [
            {
                "created_time": 9.0,
                "input_ids": [11, 12],
                "input_length": 2,
                "output_length": 3,
            },
            {
                "created_time": 10.5,
                "input_ids": [13],
                "input_length": 1,
                "output_length": 4,
            },
        ],
    )

    official = HisimCollectionDataset(
        tokenizer=None,
        args=DatasetArgs(name="hisim_collection", filepath=str(requests_path)),
    )
    assert [req.output_length for req in official] == [3, 4]
    assert [req.custom_params["created_time"] for req in official] == [0.0, 1.5]
    assert BenchmarkConfig().with_queue_start is False


def test_replay_injects_canonical_metadata_by_rid_without_changing_cache_hit(
    tmp_path,
):
    requests_path = tmp_path / "requests.jsonl"
    actual_rows = [
        {
            "rid": "r1",
            "timestamp": 10.0,
            "input_ids": [1, 2, 3, 11],
            "requested_output_length": 2,
            "final_prefix_cache_len": 0,
        },
        {
            "rid": "r0",
            "timestamp": 11.0,
            "input_ids": [4, 5, 6, 10],
            "requested_output_length": 2,
            "final_prefix_cache_len": 1,
        },
    ]
    workload_rows = [
        {
            "rid": "r0",
            "input_ids": [4, 5, 6, 10],
            "shared_prefix_length": 3,
            "shared_prefix_id": "group-0",
            "final_prefix_cache_len": 999,
        },
        {
            "rid": "r1",
            "input_ids": [1, 2, 3, 11],
            "shared_prefix_length": 3,
            "shared_prefix_id": "group-1",
            "final_prefix_cache_len": 999,
        },
    ]
    _write_jsonl(requests_path, actual_rows)

    merged = replay.inject_workload_shared_prefix_metadata(actual_rows, workload_rows)
    dataset = JsonlReplayDataset(requests_path, request_rows=merged)

    assert [row["rid"] for row in merged] == ["r1", "r0"]
    assert [row["final_prefix_cache_len"] for row in merged] == [0, 1]
    assert dataset.requests[0].custom_params["shared_prefix_id"] == "group-1"
    assert dataset.requests[1].custom_params["shared_prefix_id"] == "group-0"
    assert dataset.requests[0].custom_params["final_prefix_cache_len"] == 0
    assert dataset.requests[1].custom_params["final_prefix_cache_len"] == 1


def test_replay_rejects_duplicate_or_mismatched_workload_rids():
    actual_rows = [
        {"rid": "r0", "input_ids": [1], "final_prefix_cache_len": 0},
        {"rid": "r1", "input_ids": [2], "final_prefix_cache_len": 0},
    ]
    canonical = {
        "rid": "r0",
        "input_ids": [1],
        "shared_prefix_length": 0,
        "shared_prefix_id": None,
    }

    with pytest.raises(ValueError, match="duplicate rid"):
        replay.inject_workload_shared_prefix_metadata(
            actual_rows, [canonical, canonical]
        )

    with pytest.raises(ValueError, match="rid set does not match"):
        replay.inject_workload_shared_prefix_metadata(actual_rows, [canonical])

    second = {
        "rid": "r1",
        "input_ids": [999],
        "output_length": 0,
        "shared_prefix_length": 0,
        "shared_prefix_id": None,
    }
    with pytest.raises(ValueError, match="input_ids mismatch"):
        replay.inject_workload_shared_prefix_metadata(actual_rows, [canonical, second])
