from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest

ALIGN_DIR = Path(__file__).resolve().parents[1]


def load_builder_module():
    spec = importlib.util.spec_from_file_location(
        "gsp_workload_for_test", ALIGN_DIR / "gsp_workload.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gsp = load_builder_module()


def materialize_small(path: Path, **overrides):
    options = {
        "order_policy": "mixed",
        "num_groups": 3,
        "prompts_per_group": 3,
        "content_seed": 11,
        "order_seed": 11,
        "arrival_seed": 11,
        "request_rate": float("inf"),
        "input_length": 19,
        "output_length": 5,
        "shared_prefix_length": 13,
        "vocab_size": 257,
        "rid_prefix": "test_gsp",
    }
    options.update(overrides)
    return gsp.materialize_workload(path, **options)


def test_strict_scenario_b_shape_and_content_invariants(tmp_path):
    workload_path = tmp_path / "scenario_b.jsonl"
    manifest = gsp.materialize_workload(
        workload_path,
        order_policy="mixed",
        num_groups=2,
        prompts_per_group=2,
    )
    rows = gsp.load_workload(workload_path)

    assert len(rows) == 4
    assert all(set(row) == set(gsp.ROW_FIELDS) for row in rows)
    assert all(row["input_length"] == 32_768 for row in rows)
    assert all(len(row["input_ids"]) == 32_768 for row in rows)
    assert all(row["output_length"] == 128 for row in rows)
    assert all(row["shared_prefix_length"] == 29_491 for row in rows)

    rows_by_group = {
        group_id: [row for row in rows if row["group_id"] == group_id]
        for group_id in range(2)
    }
    prefixes = {
        group_id: group_rows[0]["input_ids"][:29_491]
        for group_id, group_rows in rows_by_group.items()
    }
    assert prefixes[0] != prefixes[1]
    for group_id, group_rows in rows_by_group.items():
        assert len(group_rows) == 2
        assert all(
            row["input_ids"][:29_491] == prefixes[group_id] for row in group_rows
        )
        assert len({row["shared_prefix_id"] for row in group_rows}) == 1

    suffixes = {tuple(row["input_ids"][29_491:]) for row in rows}
    assert len(suffixes) == 4
    assert len({row["shared_prefix_id"] for row in rows}) == 2
    assert all(row["dispatch_index"] == index for index, row in enumerate(rows))
    assert all(row["timestamp"] == 0.0 for row in rows)

    assert manifest["schema"] == gsp.MANIFEST_SCHEMA
    assert manifest["shape"] == {
        "input_length": 32_768,
        "output_length": 128,
        "shared_prefix_length": 29_491,
        "unique_suffix_length": 3_277,
    }
    assert (manifest["G"], manifest["K"], manifest["N"]) == (2, 2, 4)
    assert manifest["num_groups"] == 2
    assert manifest["prompts_per_group"] == 2
    assert manifest["num_prompts"] == 4
    assert manifest["prompt_unique_kv_tokens"] == 72_090
    assert manifest["estimated_total_kv_tokens"] == 72_602
    assert (
        manifest["workload_sha256"]
        == hashlib.sha256(workload_path.read_bytes()).hexdigest()
    )
    assert gsp.load_manifest(workload_path) == manifest
    assert gsp.load_manifest(gsp.manifest_path_for(workload_path)) == manifest


def test_mixed_is_occurrence_major_and_has_no_adjacent_group(tmp_path):
    workload_path = tmp_path / "mixed.jsonl"
    materialize_small(workload_path, num_groups=4, prompts_per_group=5, order_seed=23)
    rows = gsp.load_workload(workload_path)

    for occurrence_id in range(5):
        round_rows = rows[occurrence_id * 4 : (occurrence_id + 1) * 4]
        assert {row["group_id"] for row in round_rows} == set(range(4))
        assert {row["occurrence_id"] for row in round_rows} == {occurrence_id}
    assert all(
        left["group_id"] != right["group_id"] for left, right in zip(rows, rows[1:])
    )


def test_round_robin_repeats_all_groups_with_fixed_dispatch_distance(tmp_path):
    workload_path = tmp_path / "round_robin.jsonl"
    materialize_small(
        workload_path,
        order_policy="round_robin",
        num_groups=32,
        prompts_per_group=3,
        request_rate=16.0,
    )
    rows = gsp.load_workload(workload_path)

    assert [row["group_id"] for row in rows] == list(range(32)) * 3
    assert [row["occurrence_id"] for row in rows] == [
        occurrence_id for occurrence_id in range(3) for _ in range(32)
    ]
    positions_by_group = {
        group_id: [
            index for index, row in enumerate(rows) if row["group_id"] == group_id
        ]
        for group_id in range(32)
    }
    assert all(
        [right - left for left, right in zip(positions, positions[1:])] == [32, 32]
        for positions in positions_by_group.values()
    )
    assert all(
        later > earlier
        for earlier, later in zip(
            [row["timestamp"] for row in rows],
            [row["timestamp"] for row in rows][1:],
        )
    )


def test_uneven_groups_preserve_requested_count_and_prewarm_contract(tmp_path):
    workload_path = tmp_path / "uneven.jsonl"
    manifest = gsp.materialize_workload(
        workload_path,
        order_policy="round_robin",
        num_groups=24,
        prompts_per_group=2,
        num_prompts=32,
        input_length=19,
        output_length=5,
        shared_prefix_length=13,
        vocab_size=512,
        rid_prefix="uneven",
        session_prefix_prewarm=True,
    )

    rows = gsp.load_workload(workload_path)
    identities = [(row["group_id"], row["occurrence_id"]) for row in rows]
    assert len(rows) == 32
    assert identities[:24] == [(group_id, 0) for group_id in range(24)]
    assert identities[24:] == [(group_id, 1) for group_id in range(8)]
    assert manifest["N"] == 32
    assert manifest["G"] == 24
    assert manifest["K"] == 2
    assert manifest["group_sizes"] == [2] * 8 + [1] * 16
    assert manifest["uniform_prompts_per_group"] is False
    assert manifest["independent_prefix_ratio"] == pytest.approx(0.75)

    warmup_rows = gsp.build_session_prefix_warmup_rows(workload_path)
    assert len(warmup_rows) == 24
    assert {row["group_id"] for row in warmup_rows} == set(range(24))


def test_explicit_uniform_num_prompts_preserves_workload_bytes(tmp_path):
    implicit_path = tmp_path / "implicit.jsonl"
    explicit_path = tmp_path / "explicit.jsonl"
    options = {
        "order_policy": "mixed",
        "num_groups": 4,
        "prompts_per_group": 3,
        "input_length": 19,
        "output_length": 5,
        "shared_prefix_length": 13,
        "vocab_size": 512,
        "rid_prefix": "stable",
    }

    implicit = gsp.materialize_workload(implicit_path, **options)
    explicit = gsp.materialize_workload(
        explicit_path, num_prompts=12, **options
    )

    assert implicit_path.read_bytes() == explicit_path.read_bytes()
    assert implicit["workload_sha256"] == explicit["workload_sha256"]


def test_uneven_groups_reject_inadequate_capacity(tmp_path):
    with pytest.raises(ValueError, match="exceeds num_groups"):
        gsp.materialize_workload(
            tmp_path / "invalid.jsonl",
            order_policy="round_robin",
            num_groups=24,
            prompts_per_group=1,
            num_prompts=32,
            input_length=19,
            output_length=5,
            shared_prefix_length=13,
            vocab_size=512,
        )


def test_blocked_and_mixed_share_content_but_not_dispatch(tmp_path):
    blocked_path = tmp_path / "blocked.jsonl"
    mixed_path = tmp_path / "mixed.jsonl"
    blocked_manifest = materialize_small(blocked_path, order_policy="blocked")
    mixed_manifest = materialize_small(mixed_path, order_policy="mixed")
    blocked = gsp.load_workload(blocked_path)
    mixed = gsp.load_workload(mixed_path)

    assert [(row["group_id"], row["occurrence_id"]) for row in blocked] == [
        (group_id, occurrence_id) for group_id in range(3) for occurrence_id in range(3)
    ]
    blocked_content = {row["rid"]: row["input_ids"] for row in blocked}
    mixed_content = {row["rid"]: row["input_ids"] for row in mixed}
    assert blocked_content == mixed_content
    assert blocked_manifest["content_sha256"] == mixed_manifest["content_sha256"]
    assert (
        blocked_manifest["arrival_base_sha256"] == mixed_manifest["arrival_base_sha256"]
    )
    assert blocked_manifest["workload_sha256"] != mixed_manifest["workload_sha256"]


def test_fixed_seeds_are_byte_reproducible(tmp_path):
    first_path = tmp_path / "first.jsonl"
    second_path = tmp_path / "second.jsonl"
    first = materialize_small(first_path)
    second = materialize_small(second_path)

    assert first_path.read_bytes() == second_path.read_bytes()
    assert first["content_sha256"] == second["content_sha256"]
    assert first["arrival_base_sha256"] == second["arrival_base_sha256"]
    assert first["workload_sha256"] == second["workload_sha256"]


def test_rps_scales_one_shared_unit_exponential_trace(tmp_path):
    slow_path = tmp_path / "rps4.jsonl"
    fast_path = tmp_path / "rps16.jsonl"
    slow_manifest = materialize_small(slow_path, request_rate=4.0, arrival_seed=47)
    fast_manifest = materialize_small(fast_path, request_rate=16.0, arrival_seed=47)
    slow_timestamps = [row["timestamp"] for row in gsp.load_workload(slow_path)]
    fast_timestamps = [row["timestamp"] for row in gsp.load_workload(fast_path)]

    assert slow_manifest["content_sha256"] == fast_manifest["content_sha256"]
    assert slow_manifest["arrival_base_sha256"] == fast_manifest["arrival_base_sha256"]
    assert slow_manifest["workload_sha256"] != fast_manifest["workload_sha256"]
    assert [timestamp * 4.0 for timestamp in slow_timestamps] == pytest.approx(
        [timestamp * 16.0 for timestamp in fast_timestamps]
    )
    assert all(
        later > earlier for earlier, later in zip(slow_timestamps, slow_timestamps[1:])
    )


def test_legacy_is_explicitly_single_group(tmp_path):
    workload_path = tmp_path / "legacy.jsonl"
    materialize_small(
        workload_path,
        order_policy="legacy",
        num_groups=1,
        prompts_per_group=4,
    )
    rows = gsp.load_workload(workload_path)
    assert [(row["group_id"], row["occurrence_id"]) for row in rows] == [
        (0, occurrence_id) for occurrence_id in range(4)
    ]

    with pytest.raises(ValueError, match="requires num_groups=1"):
        materialize_small(tmp_path / "invalid.jsonl", order_policy="legacy")


def test_session_prefix_prewarm_derives_one_distinct_prefix_request_per_group(
    tmp_path,
):
    workload_path = tmp_path / "session_single_batch.jsonl"
    manifest = gsp.materialize_workload(
        workload_path,
        order_policy="mixed",
        num_groups=4,
        prompts_per_group=1,
        input_length=19,
        output_length=5,
        shared_prefix_length=13,
        vocab_size=257,
        session_prefix_prewarm=True,
    )
    measured = gsp.load_workload(workload_path)
    warmup = gsp.build_session_prefix_warmup_rows(workload_path)
    payload = gsp.build_session_prefix_warmup_payload(workload_path, stream=True)

    assert manifest["session_prefix_prewarm"] is True
    assert manifest["session_prefix_warmup_request_count"] == 4
    assert manifest["session_prefix_warmup_kv_tokens"] == 4 * (13 + 1)
    assert len({row["group_id"] for row in measured}) == 4
    assert len({row["shared_prefix_id"] for row in measured}) == 4
    assert len(warmup) == 4
    assert all(row["input_length"] == 13 for row in warmup)
    assert all(row["output_length"] == 1 for row in warmup)
    assert all(row["shared_prefix_length"] == 0 for row in warmup)
    assert [row["input_ids"] for row in warmup] == [
        row["input_ids"][:13] for row in measured
    ]
    assert payload is not None
    assert payload["rid"] == [row["rid"] for row in warmup]
    assert payload["sampling_params"]["max_new_tokens"] == 1
    assert payload["stream"] is True


def test_session_prefix_prewarm_supports_finite_rps_and_one_warmup_per_group(
    tmp_path,
):
    workload_path = tmp_path / "session_rps.jsonl"
    manifest = gsp.materialize_workload(
        workload_path,
        order_policy="round_robin",
        num_groups=32,
        prompts_per_group=3,
        request_rate=8.0,
        input_length=19,
        output_length=5,
        shared_prefix_length=13,
        vocab_size=257,
        session_prefix_prewarm=True,
    )
    measured = gsp.load_workload(workload_path)
    warmup = gsp.build_session_prefix_warmup_rows(workload_path)

    assert manifest["session_prefix_warmup_request_count"] == 32
    assert len(warmup) == 32
    assert [row["group_id"] for row in warmup] == list(range(32))
    assert [row["group_id"] for row in measured] == list(range(32)) * 3
    for warmup_row in warmup:
        group_rows = [
            row for row in measured if row["group_id"] == warmup_row["group_id"]
        ]
        assert all(
            row["input_ids"][:13] == warmup_row["input_ids"] for row in group_rows
        )


def test_cli_writes_custom_manifest_and_required_metadata(tmp_path, capsys):
    workload_path = tmp_path / "cli.jsonl"
    manifest_path = tmp_path / "canonical-manifest.json"
    result = gsp.main(
        [
            "--workload-path",
            str(workload_path),
            "--manifest-path",
            str(manifest_path),
            "--order-policy",
            "mixed",
            "--num-groups",
            "2",
            "--prompts-per-group",
            "2",
            "--content-seed",
            "23",
            "--order-seed",
            "47",
            "--arrival-seed",
            "11",
            "--request-rate",
            "8",
            "--input-length",
            "12",
            "--output-length",
            "3",
            "--shared-prefix-length",
            "9",
            "--vocab-size",
            "101",
            "--rid-prefix",
            "cli_gsp",
        ]
    )

    assert result == 0
    assert workload_path.is_file()
    assert manifest_path.is_file()
    manifest = gsp.load_manifest(workload_path, manifest_path)
    assert manifest["content_seed"] == 23
    assert manifest["order_seed"] == 47
    assert manifest["arrival_seed"] == 11
    assert manifest["order_policy"] == "mixed"
    assert manifest["request_rate"] == 8.0
    assert manifest["manifest_path"] == str(manifest_path)
    assert '"workload_sha256"' in capsys.readouterr().out


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"order_policy": "mixed", "num_groups": 1}, "num_groups>=2"),
        ({"shared_prefix_length": 20}, "must be in"),
        ({"shared_prefix_length": 19}, "non-empty unique suffix"),
        ({"request_rate": 0.0}, "request_rate"),
    ],
)
def test_invalid_shapes_and_rates_are_rejected(tmp_path, overrides, message):
    with pytest.raises(ValueError, match=message):
        materialize_small(tmp_path / "invalid.jsonl", **overrides)
