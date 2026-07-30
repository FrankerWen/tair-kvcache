import json
from pathlib import Path

import pytest

from compare_traces import (
    collapse_torch_profile_rank_summaries,
    load_reusable_torch_profile_batch_summary,
    profile_rank_from_trace_path,
    torch_profile_source,
    torch_profile_trace_files,
    write_torch_profile_batch_summary_outputs,
)
from hisim.align.run_sweeps import (
    model_parallel_topology,
    validate_model_parallel_config,
    validate_parallel_sweep_config,
)


def test_tp2_ep2_topology_uses_two_visible_gpus():
    env = {
        "TP_SIZE": "2",
        "EP_SIZE": "2",
        "DP_SIZE": "1",
        "CUDA_VISIBLE_DEVICES": "4,5",
        "SGLANG_MOE_A2A_BACKEND": "none",
        "SGLANG_MOE_RUNNER_BACKEND": "auto",
    }

    validate_model_parallel_config(env)
    topology = model_parallel_topology(env)

    assert topology["world_size"] == 2
    assert topology["visible_gpu_count"] == 2
    assert topology["moe_a2a_backend"] == "none"


def test_model_parallel_topology_rejects_insufficient_visible_gpus():
    with pytest.raises(ValueError, match="does not contain enough GPUs"):
        validate_model_parallel_config(
            {
                "TP_SIZE": "2",
                "EP_SIZE": "2",
                "DP_SIZE": "1",
                "CUDA_VISIBLE_DEVICES": "4",
            }
        )


def test_parallel_sweep_rejects_ep_even_when_tp_is_one():
    with pytest.raises(ValueError, match="TP=1, EP=1, DP=1"):
        validate_parallel_sweep_config(
            {
                "PARALLEL_SWEEP": "1",
                "TP_SIZE": "1",
                "EP_SIZE": "2",
                "DP_SIZE": "1",
                "CUDA_VISIBLE_DEVICES": "4,5",
            }
        )


def test_profile_rank_parser_reads_tp_ep_rank():
    rank = profile_rank_from_trace_path(
        Path("actual_profile-123-TP-1-DP-0-EP-1.trace.json.gz")
    )

    assert rank == {"tp": 1, "dp": 0, "pp": 0, "ep": 1}


def test_profile_trace_files_prefer_per_rank_over_merged(tmp_path):
    profile_dir = tmp_path / "torch_profile"
    profile_dir.mkdir()
    rank0 = profile_dir / "p-TP-0.trace.json.gz"
    rank1 = profile_dir / "p-TP-1.trace.json.gz"
    merged = profile_dir / "merged-p.trace.json.gz"
    for path in (rank0, rank1, merged):
        path.write_bytes(b"placeholder")
    (tmp_path / "torch_profile_manifest.json").write_text(
        json.dumps({"trace_files": [str(merged), str(rank0), str(rank1)]}),
        encoding="utf-8",
    )

    assert torch_profile_trace_files(tmp_path) == sorted(
        [rank0.resolve(), rank1.resolve()]
    )


def test_incremental_profile_sidecar_wins_without_replacing_actual_events(tmp_path):
    actual_events = [{"event": "batch_forward", "rid": "measured"}]
    sidecar = tmp_path / "op_profile"
    profile_dir = sidecar / "torch_profile"
    profile_dir.mkdir(parents=True)
    trace = profile_dir / "p-TP-0.trace.json.gz"
    trace.write_bytes(b"placeholder")
    (sidecar / "torch_profile_manifest.json").write_text(
        json.dumps({"trace_files": [str(trace)]}),
        encoding="utf-8",
    )
    sidecar_events = [
        {
            "event": "actual_torch_profile_probe_request_begin",
            "rid_list": ["actual_op_profile_probe_0"],
        }
    ]
    (sidecar / "events.jsonl").write_text(
        "\n".join(json.dumps(row) for row in sidecar_events) + "\n",
        encoding="utf-8",
    )

    profile_root, profile_events, source = torch_profile_source(
        tmp_path,
        actual_events,
    )

    assert profile_root == sidecar
    assert profile_events == sidecar_events
    assert source == "incremental_sidecar"
    assert actual_events == [{"event": "batch_forward", "rid": "measured"}]


def test_multi_rank_profile_selects_critical_path_without_summing():
    common = {
        "profile_batch_order": 0,
        "forward_ct": 1,
        "batch_id": 7,
        "batch_index": 0,
        "mode": "EXTEND",
        "rid_list": ["r0"],
        "request_info": [[512, 0]],
    }
    rows = [
        {
            **common,
            "profile_rank": {"tp": 0, "dp": 0, "pp": 0, "ep": 0},
            "profile_trace_file": "p-TP-0.trace.json.gz",
            "gpu_busy_span_s": 0.010,
            "gpu_kernel_total_s": 0.020,
            "cpu_duration_s": 0.030,
        },
        {
            **common,
            "profile_rank": {"tp": 1, "dp": 0, "pp": 0, "ep": 1},
            "profile_trace_file": "p-TP-1.trace.json.gz",
            "gpu_busy_span_s": 0.015,
            "gpu_kernel_total_s": 0.025,
            "cpu_duration_s": 0.032,
        },
    ]

    selected = collapse_torch_profile_rank_summaries(rows)

    assert len(selected) == 1
    assert selected[0]["profile_rank"]["tp"] == 1
    assert selected[0]["gpu_kernel_total_s"] == pytest.approx(0.025)
    assert selected[0]["profile_rank_count"] == 2
    assert selected[0]["profile_rank_selection"] == "critical_path_max_gpu_busy_span"


def test_profile_summary_reports_all_ranks_separately_from_selected_paths(
    tmp_path,
):
    rows = [
        {
            "profile_trace_file": "p-TP-1.trace.json.gz",
            "profile_rank_summaries": [
                {"profile_trace_file": "p-TP-0.trace.json.gz"},
                {"profile_trace_file": "p-TP-1.trace.json.gz"},
            ],
        }
    ]

    write_torch_profile_batch_summary_outputs(tmp_path, rows)

    summary = json.loads(
        (tmp_path / "torch_profile_batch_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["trace_files"] == [
        "p-TP-0.trace.json.gz",
        "p-TP-1.trace.json.gz",
    ]
    assert summary["selected_critical_path_trace_files"] == [
        "p-TP-1.trace.json.gz"
    ]


def test_profile_summary_reuse_requires_trace_and_batch_identity(tmp_path):
    trace0 = tmp_path / "p-TP-0.trace.json.gz"
    trace1 = tmp_path / "p-TP-1.trace.json.gz"
    trace0.write_bytes(b"placeholder")
    trace1.write_bytes(b"placeholder")
    (tmp_path / "torch_profile_manifest.json").write_text(
        json.dumps({"trace_files": [str(trace0), str(trace1)]}),
        encoding="utf-8",
    )
    actual = {
        "batch_index": 0,
        "mode": "EXTEND",
        "batch_size": 1,
        "rid_list": ["r0"],
        "request_info": [[512, 0]],
    }
    summary_path = tmp_path / "cached.json"
    summary_path.write_text(
        json.dumps(
            {
                "trace_files": [str(trace0), str(trace1)],
                "batches": [
                    {
                        **actual,
                        "profile_trace_file": str(trace1),
                        "profile_rank_summaries": [
                            {"profile_trace_file": str(trace0)},
                            {"profile_trace_file": str(trace1)},
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    reused = load_reusable_torch_profile_batch_summary(
        summary_path,
        actual_dir=tmp_path,
        actual_events=[],
        actual_batches=[actual],
    )

    assert len(reused) == 1
    assert reused[0]["profile_summary_reuse_source"] == str(
        summary_path.resolve()
    )

    mismatched = {**actual, "request_info": [[256, 0]]}
    assert (
        load_reusable_torch_profile_batch_summary(
            summary_path,
            actual_dir=tmp_path,
            actual_events=[],
            actual_batches=[mismatched],
        )
        == []
    )
