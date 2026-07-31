from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import pytest

import actual_sglang_client
import gsp_workload
import raw_sglang_client
import run_acc_bench_compare
import run_sweeps
from hisim.simulation import bench_serving


def test_b_mixed_point_contracts(tmp_path, monkeypatch):
    monkeypatch.setattr(run_sweeps, "COMPARE_ROOT", tmp_path)
    monkeypatch.delenv("GSP_ORDER_POLICY", raising=False)
    monkeypatch.delenv("GSP_SESSION_PREFIX_PREWARM", raising=False)
    monkeypatch.delenv("GSP_RPS_NUM_GROUPS", raising=False)
    monkeypatch.delenv("GSP_RPS_ACTIVE_REQUESTS", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)

    b2, _, _ = run_sweeps.build_point_workload_env("b_mixed", "single_batch", 2)
    b32, n32, rate32 = run_sweeps.build_point_workload_env(
        "b_mixed", "single_batch", 32
    )
    rps, nrps, rate = run_sweeps.build_point_workload_env("b_mixed", "rps", 16)

    assert (b2["GSP_ORDER_POLICY"], b2["GSP_NUM_GROUPS"], b2["GSP_PROMPTS_PER_GROUP"]) == (
        "mixed",
        "2",
        "1",
    )
    assert b2["GSP_SESSION_PREFIX_PREWARM"] == "1"
    assert b2["SGLANG_RANDOM_SEED"] == "1"
    assert (n32, rate32) == (32, float("inf"))
    assert (b32["GSP_NUM_GROUPS"], b32["GSP_PROMPTS_PER_GROUP"]) == ("24", "2")
    assert b32["GSP_SESSION_PREFIX_PREWARM"] == "1"
    assert "PYTORCH_CUDA_ALLOC_CONF" not in b32
    assert b32["CUDA_GRAPH_MAX_BS"] == "32"
    assert int(b32["MAX_TOTAL_TOKENS"]) == (
        24 * 29_491 + 32 * (32_768 - 29_491 + 128) + 24
    )
    assert float(b32["MEM_FRACTION_STATIC"]) >= 0.91
    assert (nrps, rate) == (96, 16.0)
    assert rps["GSP_ORDER_POLICY"] == "round_robin"
    assert (
        rps["GSP_NUM_GROUPS"],
        rps["GSP_PROMPTS_PER_GROUP"],
        rps["GSP_RPS_ACTIVE_REQUESTS"],
    ) == ("16", "6", "64")
    assert rps["GSP_SESSION_PREFIX_PREWARM"] == "1"
    assert "PYTORCH_CUDA_ALLOC_CONF" not in rps
    assert rps["CUDA_GRAPH_MAX_BS"] == "64"
    assert int(rps["MAX_TOTAL_TOKENS"]) == (
        16 * 29_491 + 64 * (32_768 - 29_491 + 128) + 16
    )
    assert float(rps["MEM_FRACTION_STATIC"]) >= 0.91
    assert rps["CANONICAL_WORKLOAD_PATH"] == rps["BENCH_DATASET_PATH"]

    monkeypatch.setenv("GSP_RPS_NUM_GROUPS", "16")
    monkeypatch.setenv("GSP_RPS_ACTIVE_REQUESTS", "64")
    lower_share_rps, _, _ = run_sweeps.build_point_workload_env(
        "b_mixed", "rps", 4
    )
    assert (
        lower_share_rps["GSP_NUM_GROUPS"],
        lower_share_rps["GSP_PROMPTS_PER_GROUP"],
        lower_share_rps["GSP_RPS_ACTIVE_REQUESTS"],
    ) == ("16", "6", "64")
    assert int(lower_share_rps["MAX_TOTAL_TOKENS"]) == (
        16 * 29_491 + 64 * (32_768 - 29_491 + 128) + 16
    )

    monkeypatch.delenv("GSP_RPS_ACTIVE_REQUESTS")
    monkeypatch.delenv("GSP_RPS_NUM_GROUPS")

    monkeypatch.setenv("GSP_ORDER_POLICY", "legacy")
    legacy_single, _, _ = run_sweeps.build_point_workload_env(
        "b_mixed", "single_batch", 32
    )
    legacy_rps, legacy_n, _ = run_sweeps.build_point_workload_env(
        "b_mixed", "rps", 16
    )
    assert (
        legacy_single["GSP_ORDER_POLICY"],
        legacy_single["GSP_NUM_GROUPS"],
        legacy_single["GSP_PROMPTS_PER_GROUP"],
    ) == (
        "mixed",
        "24",
        "2",
    )
    assert legacy_n == 96
    assert (legacy_rps["GSP_NUM_GROUPS"], legacy_rps["GSP_PROMPTS_PER_GROUP"]) == (
        "1",
        "96",
    )

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
    explicit_allocator, _, _ = run_sweeps.build_point_workload_env(
        "b_mixed", "rps", 4
    )
    assert (
        explicit_allocator["PYTORCH_CUDA_ALLOC_CONF"]
        == "expandable_segments:False"
    )


@pytest.mark.parametrize(
    ("scenario", "method", "point", "expected"),
    [
        ("c", "rps", 8, "64"),
        ("c", "rps", 16, "128"),
        ("c", "rps", 32, "128"),
        ("d", "rps", 1, "128"),
        ("d", "rps", 32, "128"),
        ("d", "single_batch", 32, "64"),
        ("a", "rps", 32, "64"),
    ],
)
def test_rps_cuda_graph_policy_is_pointwise(
    tmp_path, monkeypatch, scenario, method, point, expected
):
    monkeypatch.setattr(run_sweeps, "COMPARE_ROOT", tmp_path)
    env, _, _ = run_sweeps.build_point_workload_env(scenario, method, point)
    assert env["CUDA_GRAPH_MAX_BS"] == expected


@pytest.mark.parametrize(
    ("required", "passed", "expected"),
    [
        (True, False, True),
        (True, True, False),
        (False, None, False),
        (False, False, False),
    ],
)
def test_session_group_uniqueness_failure_honors_manifest_contract(
    required, passed, expected
):
    diagnostics = {
        "session_prefix_prewarm": True,
        "session_group_uniqueness_required": required,
        "session_group_uniqueness_passed": passed,
    }

    assert run_sweeps.gsp_session_group_uniqueness_failed(diagnostics) is expected


def test_expected_round_robin_dispatch_handles_nonuniform_group_sizes():
    manifest = {
        "num_groups": 20,
        "prompts_per_group": 5,
        "group_sizes": [5] * 16 + [4] * 4,
    }

    dispatch = run_sweeps.expected_round_robin_dispatch(manifest)

    assert len(dispatch) == 96
    assert dispatch[:20] == [(group_id, 0) for group_id in range(20)]
    assert dispatch[-16:] == [(group_id, 4) for group_id in range(16)]


def _canonical_actual_rows():
    canonical = [
        {
            "rid": f"rid-{index}",
            "input_ids": [index, index + 1],
            "input_length": 2,
            "output_length": 3,
            "dispatch_index": index,
        }
        for index in range(3)
    ]
    actual = [
        {
            "rid": row["rid"],
            "input_ids": list(row["input_ids"]),
            "input_length": row["input_length"],
            "requested_output_length": row["output_length"],
            "output_length": row["output_length"],
        }
        for row in canonical
    ]
    return canonical, actual


def test_actual_canonical_integrity_accepts_ingress_reorder_with_diagnostics():
    canonical, actual = _canonical_actual_rows()
    actual[1], actual[2] = actual[2], actual[1]

    diagnostics, issues = run_sweeps.actual_canonical_workload_integrity(
        canonical, actual
    )

    assert issues == []
    assert diagnostics["actual_rid_order_mismatch_count"] == 2
    assert diagnostics["actual_rid_order_inversion_count"] == 1
    assert diagnostics["actual_missing_rid_count"] == 0
    assert diagnostics["actual_extra_rid_count"] == 0


def test_actual_canonical_integrity_rejects_missing_and_duplicate_rids():
    canonical, actual = _canonical_actual_rows()
    actual[2] = dict(actual[1])

    diagnostics, issues = run_sweeps.actual_canonical_workload_integrity(
        canonical, actual
    )

    assert diagnostics["actual_duplicate_rid_count"] == 1
    assert diagnostics["actual_missing_rid_count"] == 1
    assert "actual duplicate RID count=1" in issues
    assert "actual missing RID count=1" in issues


def test_actual_canonical_integrity_rejects_invalid_and_extra_rids():
    canonical, actual = _canonical_actual_rows()
    invalid = dict(actual[0], rid=None)
    actual.append(invalid)

    diagnostics, issues = run_sweeps.actual_canonical_workload_integrity(
        canonical, actual
    )

    assert diagnostics["actual_invalid_rid_count"] == 1
    assert diagnostics["actual_extra_rid_count"] == 1
    assert "actual invalid RID count=1" in issues
    assert "actual extra RID count=1" in issues


def test_actual_canonical_integrity_rejects_content_and_shape_changes():
    canonical, actual = _canonical_actual_rows()
    actual[0]["input_ids"] = [9, 9]
    actual[1]["input_length"] = 7
    actual[2]["requested_output_length"] = 4
    actual[2]["output_length"] = 2

    diagnostics, issues = run_sweeps.actual_canonical_workload_integrity(
        canonical, actual
    )

    assert diagnostics["actual_input_ids_mismatch_count"] == 1
    assert diagnostics["actual_input_length_mismatch_count"] == 1
    assert diagnostics["actual_requested_output_length_mismatch_count"] == 1
    assert diagnostics["actual_output_length_mismatch_count"] == 1
    assert len(issues) == 4


def _client_args(workload_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        generate_batch_size=4,
        generate_input_len=19,
        generate_output_len=5,
        generate_shared_prefix_len=13,
        generate_token_base=1000,
        generate_request_id_prefix="unused",
        workload_path=str(workload_path),
        model_dir=str(workload_path.parent),
        stream=True,
    )


def test_actual_and_raw_generate_clients_consume_identical_canonical_rows(tmp_path):
    workload_path = tmp_path / "canonical.jsonl"
    gsp_workload.materialize_workload(
        workload_path,
        order_policy="mixed",
        num_groups=2,
        prompts_per_group=2,
        input_length=19,
        output_length=5,
        shared_prefix_length=13,
        vocab_size=257,
    )
    expected = gsp_workload.load_workload(workload_path)

    actual_payload = actual_sglang_client.build_generate_batch_payload(
        _client_args(workload_path)
    )
    raw_payload = raw_sglang_client.build_generate_batch_payload(
        _client_args(workload_path)
    )

    assert actual_payload == raw_payload
    assert actual_payload["rid"] == [row["rid"] for row in expected]
    assert actual_payload["input_ids"] == [row["input_ids"] for row in expected]


def test_actual_and_raw_clients_derive_identical_session_prefix_prewarm(tmp_path):
    workload_path = tmp_path / "session.jsonl"
    gsp_workload.materialize_workload(
        workload_path,
        order_policy="round_robin",
        num_groups=2,
        prompts_per_group=3,
        request_rate=8.0,
        input_length=19,
        output_length=5,
        shared_prefix_length=13,
        vocab_size=257,
        session_prefix_prewarm=True,
    )
    args = _client_args(workload_path)

    actual_payload = actual_sglang_client.session_prefix_prewarm_payload(args)
    raw_payload = raw_sglang_client.session_prefix_prewarm_payload(args)

    assert actual_payload == raw_payload
    assert actual_payload is not None
    assert len(actual_payload["rid"]) == 2
    assert all(len(input_ids) == 13 for input_ids in actual_payload["input_ids"])
    assert actual_payload["sampling_params"]["max_new_tokens"] == 1


def test_actual_and_raw_clients_dispatch_session_prefix_prewarm_sequentially(
    tmp_path, monkeypatch
):
    workload_path = tmp_path / "session_sequential.jsonl"
    gsp_workload.materialize_workload(
        workload_path,
        order_policy="round_robin",
        num_groups=3,
        prompts_per_group=2,
        request_rate=8.0,
        input_length=19,
        output_length=5,
        shared_prefix_length=13,
        vocab_size=257,
        session_prefix_prewarm=True,
    )
    args = _client_args(workload_path)

    for client in (actual_sglang_client, raw_sglang_client):
        observed = []

        def fake_post_generate(
            _args,
            payload,
            *,
            event_path,
            start_ts,
            rid_list,
            excluded_from_compare,
            record_stream_events,
        ):
            observed.append((payload["rid"], payload["input_ids"], list(rid_list)))
            rid = rid_list[0]
            return {
                "end_ts": start_ts + 0.01,
                "per_rid": {rid: {"output_count": 1}},
                "response_payload": [],
            }

        monkeypatch.setattr(client, "post_generate", fake_post_generate)
        row = client.run_session_prefix_prewarm(
            args,
            tmp_path / f"{client.__name__}.events.jsonl",
            client.session_prefix_prewarm_payload(args),
        )

        assert row is not None
        assert row["request_count"] == 3
        assert row["successful_request_count"] == 3
        assert row["dispatch_policy"] == "sequential"
        assert row["max_concurrency"] == 1
        assert len(observed) == 3
        assert all(isinstance(rid, str) for rid, _, _ in observed)
        assert all(len(input_ids) == 13 for _, input_ids, _ in observed)
        assert all(len(one_rid_list) == 1 for _, _, one_rid_list in observed)


def test_session_prefix_prewarm_rejects_http_success_without_a_token(
    tmp_path, monkeypatch
):
    workload_path = tmp_path / "session_empty_response.jsonl"
    gsp_workload.materialize_workload(
        workload_path,
        order_policy="round_robin",
        num_groups=1,
        prompts_per_group=1,
        request_rate=8.0,
        input_length=19,
        output_length=5,
        shared_prefix_length=13,
        vocab_size=257,
        session_prefix_prewarm=True,
    )
    args = _client_args(workload_path)

    def fake_post_generate(
        _args,
        payload,
        *,
        event_path,
        start_ts,
        rid_list,
        excluded_from_compare,
        record_stream_events,
    ):
        return {
            "end_ts": start_ts + 0.01,
            "per_rid": {},
            "response_payload": [],
        }

    monkeypatch.setattr(raw_sglang_client, "post_generate", fake_post_generate)
    with pytest.raises(RuntimeError, match="returned no usable token"):
        raw_sglang_client.run_session_prefix_prewarm(
            args,
            tmp_path / "empty.events.jsonl",
            raw_sglang_client.session_prefix_prewarm_payload(args),
        )


def test_bench_serving_executes_prefix_prewarm_outside_measured_requests(tmp_path):
    workload_path = tmp_path / "session_rps.jsonl"
    gsp_workload.materialize_workload(
        workload_path,
        order_policy="round_robin",
        num_groups=3,
        prompts_per_group=2,
        request_rate=8.0,
        input_length=19,
        output_length=5,
        shared_prefix_length=13,
        vocab_size=257,
        session_prefix_prewarm=True,
    )
    observed = []
    in_flight = 0
    max_in_flight = 0

    async def fake_request(*, request_func_input, pbar=None):
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        observed.append(request_func_input)
        await asyncio.sleep(0)
        output = bench_serving.RequestFuncOutput(
            rid=request_func_input.rid,
            success=True,
            output_len=request_func_input.output_len,
        )
        in_flight -= 1
        return output

    summary = asyncio.run(
        bench_serving.execute_session_prefix_prewarm(
            request_func=fake_request,
            workload_path=workload_path,
            rid_prefix="test_prefix_warmup",
            api_url="http://127.0.0.1:30000/generate",
            model_id="test-model",
            lora_name=None,
            extra_request_body={},
            max_concurrency=1,
        )
    )

    assert summary["request_count"] == 3
    assert summary["successful_request_count"] == 3
    assert summary["dispatch_policy"] == "sequential"
    assert summary["max_concurrency"] == 1
    assert summary["prefix_lengths"] == [13]
    assert summary["excluded_from_benchmark_metrics"] is True
    assert len(observed) == 3
    assert max_in_flight == 1
    assert all(item.prompt_len == 13 and item.output_len == 1 for item in observed)
    assert all(item.rid.startswith("test_prefix_warmup_") for item in observed)
    assert all(item.simulation["total_request"] == 3 for item in observed)


def test_acc_dataset_summary_accepts_structural_rids_and_carries_manifest_hash(
    tmp_path,
):
    workload_path = tmp_path / "canonical.jsonl"
    manifest = gsp_workload.materialize_workload(
        workload_path,
        order_policy="mixed",
        num_groups=2,
        prompts_per_group=2,
        input_length=19,
        output_length=5,
        shared_prefix_length=13,
        vocab_size=257,
    )
    args = argparse.Namespace(
        num_prompts=4,
        input_len=19,
        output_len=5,
        prefix_len=13,
        request_rate=float("inf"),
        seed=1,
        token_base=1000,
        request_id_prefix="different_legacy_prefix",
        model_dir=str(tmp_path),
    )

    summary = run_acc_bench_compare.summarize_hisim_collection_dataset(
        args, workload_path
    )

    assert summary["workload_sha256"] == manifest["workload_sha256"]
    assert summary["order_policy"] == "mixed"
    assert summary["num_groups"] == 2
    assert summary["structural_shared_prefix_lens"] == [13]
    assert summary["observed_prefix_lens"] == []
    assert summary["rids"] == [row["rid"] for row in gsp_workload.load_workload(workload_path)]


def test_workload_hash_rejects_mutated_jsonl(tmp_path):
    workload_path = tmp_path / "canonical.jsonl"
    manifest = gsp_workload.materialize_workload(
        workload_path,
        order_policy="mixed",
        num_groups=2,
        prompts_per_group=2,
        input_length=19,
        output_length=5,
        shared_prefix_length=13,
        vocab_size=257,
    )
    assert run_sweeps.workload_sha256(workload_path) == manifest["workload_sha256"]

    workload_path.write_bytes(workload_path.read_bytes() + b"\n")
    assert run_sweeps.workload_sha256(workload_path) is None
