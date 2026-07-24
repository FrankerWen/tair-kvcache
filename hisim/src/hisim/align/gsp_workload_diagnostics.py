#!/usr/bin/env python3
"""Batch-level diagnostics for canonical generated-shared-prefix workloads."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

from gsp_workload import load_manifest, load_workload


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                value = json.loads(line)
                if isinstance(value, dict):
                    rows.append(value)
    return rows


def _sequence_lengths(row: dict[str, Any], count: int) -> list[int]:
    request_info = row.get("request_info") or row.get("requests") or []
    values: list[int] = []
    for item in request_info[:count]:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            values.append(int(item[1] or 0))
        elif isinstance(item, dict):
            values.append(int(item.get("seq_len") or item.get("input_length") or 0))
    return values + [0] * (count - len(values))


def _batch_group_metrics(
    row: dict[str, Any], workload_by_rid: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    rids = [str(rid) for rid in row.get("rid_list") or []]
    canonical = [workload_by_rid[rid] for rid in rids]
    groups = Counter(int(item["group_id"]) for item in canonical)
    seq_lens = _sequence_lengths(row, len(rids))

    unique_kv = sum(seq_lens)
    for group_id, multiplicity in groups.items():
        group_prefix = min(
            int(item["shared_prefix_length"])
            for item in canonical
            if int(item["group_id"]) == group_id
        )
        group_seq_lens = [
            seq_len
            for item, seq_len in zip(canonical, seq_lens)
            if int(item["group_id"]) == group_id
        ]
        if group_seq_lens:
            shared_now = min(group_prefix, min(group_seq_lens))
            unique_kv -= max(multiplicity - 1, 0) * shared_now

    return {
        "batch_size": len(rids),
        "unique_group_count": len(groups),
        "group_multiplicity": dict(sorted(groups.items())),
        "max_group_multiplicity": max(groups.values(), default=0),
        "mean_group_multiplicity": (
            len(rids) / len(groups) if groups else 0.0
        ),
        "unique_kv_tokens": unique_kv,
    }


def build_diagnostics(
    workload_path: Path,
    actual_iteration_path: Path,
    predicted_iteration_path: Path,
) -> dict[str, Any]:
    workload = load_workload(workload_path)
    manifest = load_manifest(workload_path)
    workload_by_rid = {str(row["rid"]): row for row in workload}
    actual_rows = {
        int(row["batch_index"]): row for row in _load_jsonl(actual_iteration_path)
    }
    predicted_rows = _load_jsonl(predicted_iteration_path)

    decode_batches = []
    for predicted in predicted_rows:
        if str(predicted.get("mode", "")).upper() != "DECODE":
            continue
        batch_index = int(predicted["batch_index"])
        actual = actual_rows.get(batch_index)
        if actual is None or str(actual.get("mode", "")).upper() != "DECODE":
            continue
        if [str(rid) for rid in actual.get("rid_list") or []] != [
            str(rid) for rid in predicted.get("rid_list") or []
        ]:
            raise ValueError(f"decode RID order mismatch at batch {batch_index}")
        actual_s = float(actual.get("forward_latency") or 0.0)
        predicted_s = float(predicted.get("forward_latency") or 0.0)
        if actual_s <= 0:
            continue
        group_metrics = _batch_group_metrics(predicted, workload_by_rid)
        decode_batches.append(
            {
                "batch_index": batch_index,
                **group_metrics,
                "actual_duration_ms": actual_s * 1000.0,
                "predicted_duration_ms": predicted_s * 1000.0,
                "signed_error_percent": (predicted_s - actual_s) / actual_s * 100.0,
            }
        )

    max_batch_size = max(
        (row["batch_size"] for row in decode_batches), default=0
    )
    steady = [
        row for row in decode_batches if row["batch_size"] == max_batch_size
    ]
    actual_mean = mean(row["actual_duration_ms"] for row in steady) if steady else None
    predicted_mean = (
        mean(row["predicted_duration_ms"] for row in steady) if steady else None
    )
    aggregate_signed_error = (
        None
        if not actual_mean
        else (predicted_mean - actual_mean) / actual_mean * 100.0
    )
    session_prefix_prewarm = bool(manifest.get("session_prefix_prewarm", False))
    session_group_uniqueness_required = bool(
        session_prefix_prewarm
        and str(manifest.get("request_rate", "")).lower() == "inf"
        and int(manifest.get("prompts_per_group") or 0) == 1
    )
    session_group_uniqueness_violations = [
        row["batch_index"]
        for row in decode_batches
        if row["max_group_multiplicity"] > 1
    ]

    return {
        "schema": "hisim_gsp_workload_diagnostics.v1",
        "workload_path": str(workload_path),
        "workload_sha256": manifest.get("workload_sha256"),
        "order_policy": manifest.get("order_policy"),
        "steady_state_definition": "DECODE batches at the maximum observed batch size",
        "primary_metric": "steady_state_decode_batch_duration_signed_error_percent",
        "stdout_tpot_role": "secondary",
        "session_prefix_prewarm": session_prefix_prewarm,
        "session_group_uniqueness_required": session_group_uniqueness_required,
        "session_group_uniqueness_contract": (
            "max_group_multiplicity == 1 for every measured decode batch"
            if session_group_uniqueness_required
            else (
                "diagnostic only: round-robin increases same-group dispatch "
                "distance but RPS concurrency may still create collisions"
                if session_prefix_prewarm
                else None
            )
        ),
        "session_group_uniqueness_violation_count": len(
            session_group_uniqueness_violations
        ),
        "session_group_uniqueness_violation_batch_indices": (
            session_group_uniqueness_violations[:100]
        ),
        "session_group_uniqueness_passed": (
            not session_group_uniqueness_violations
            if session_group_uniqueness_required
            else None
        ),
        "session_group_collision_batch_count": len(
            session_group_uniqueness_violations
        ),
        "decode_batch_count": len(decode_batches),
        "steady_state": {
            "batch_size": max_batch_size,
            "batch_count": len(steady),
            "actual_mean_duration_ms": actual_mean,
            "predicted_mean_duration_ms": predicted_mean,
            "signed_error_percent": aggregate_signed_error,
            "mean_per_batch_signed_error_percent": (
                mean(row["signed_error_percent"] for row in steady)
                if steady
                else None
            ),
        },
        "decode_batches": decode_batches,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload-path", type=Path, required=True)
    parser.add_argument("--actual-iteration-path", type=Path, required=True)
    parser.add_argument("--predicted-iteration-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    args = parser.parse_args(argv)
    result = build_diagnostics(
        args.workload_path,
        args.actual_iteration_path,
        args.predicted_iteration_path,
    )
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
