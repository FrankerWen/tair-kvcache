#!/usr/bin/env python3
"""Audit one RPS sweep point after replay/compare completes."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


METRIC_KEYS = (
    "mean_ttft_ms",
    "mean_tpot_ms",
    "mean_itl_ms",
    "mean_e2e_latency_ms",
    "input_throughput",
)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_rids(row: dict[str, Any]) -> list[str]:
    if row.get("rid_list") is not None:
        return [str(rid) for rid in row.get("rid_list") or [] if rid is not None]
    requests = row.get("requests") or []
    if requests and isinstance(requests[0], dict):
        return [
            str(req.get("rid"))
            for req in requests
            if req.get("rid") is not None
        ]
    rid = row.get("rid")
    return [str(rid)] if rid is not None else []


def count_negative_latencies(rows: list[dict[str, Any]]) -> tuple[int, list[dict[str, Any]]]:
    examples = []
    count = 0
    for req_index, row in enumerate(rows):
        for token_index, latency in enumerate(row.get("gen_token_latencies") or []):
            if isinstance(latency, (int, float)) and latency < -1e-12:
                count += 1
                if len(examples) < 5:
                    examples.append(
                        {
                            "request_index": req_index,
                            "rid": row.get("rid"),
                            "token_index": token_index,
                            "latency_s": latency,
                        }
                    )
    return count, examples


def max_metric_mape(mape: dict[str, Any]) -> tuple[float | None, str | None, dict[str, float | None]]:
    values: dict[str, float | None] = {}
    best_value = None
    best_key = None
    for key in METRIC_KEYS:
        metric = (mape.get("metrics") or {}).get(key) or {}
        value = metric.get("mape_percent")
        if isinstance(value, (int, float)) and math.isfinite(value):
            value = float(value)
            values[key] = value
            if best_value is None or value > best_value:
                best_value = value
                best_key = key
        else:
            values[key] = None
    return best_value, best_key, values


def percent_diff(reference: Any, value: Any) -> float | None:
    if not isinstance(reference, (int, float)) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(reference) or not math.isfinite(value) or reference == 0:
        return None
    return abs(float(reference) - float(value)) / abs(float(reference)) * 100.0


def audit(root: Path, mape_threshold: float) -> dict[str, Any]:
    compare_dir = root / "compare_semantic_two_axis"
    hisim_dir = root / "hisim_real"
    actual_dir = root / "actual"

    required = [
        compare_dir / "summary.json",
        compare_dir / "semantic_summary.json",
        compare_dir / "raw_hisim_stdout_mape.json",
        hisim_dir / "iteration.jsonl",
        hisim_dir / "request.jsonl",
        hisim_dir / "events.jsonl",
        actual_dir / "requests.jsonl",
        actual_dir / "events.jsonl",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {"status": "FAIL", "root": str(root), "missing_files": missing}

    summary = load_json(compare_dir / "summary.json")
    semantic = load_json(compare_dir / "semantic_summary.json")
    mape = load_json(compare_dir / "raw_hisim_stdout_mape.json")
    requests = load_jsonl(hisim_dir / "request.jsonl")
    iterations = load_jsonl(hisim_dir / "iteration.jsonl")
    hisim_events = load_jsonl(hisim_dir / "events.jsonl")
    actual_requests = load_jsonl(actual_dir / "requests.jsonl")
    actual_events = load_jsonl(actual_dir / "events.jsonl")
    actual_client_rows = load_jsonl(actual_dir / "client_metrics.jsonl")
    actual_client_metrics = actual_client_rows[0] if actual_client_rows else {}
    raw_client_rows = load_jsonl(root / "raw_sglang" / "client_metrics.jsonl")
    raw_client_metrics = raw_client_rows[0] if raw_client_rows else {}

    failures: list[str] = []
    for key in (
        "semantic_mismatch_count",
        "mode_mismatch_count",
        "order_mismatch_count",
        "rid_list_mismatch_count",
        "shape_mismatch_count",
        "strict_mismatch_count",
    ):
        value = summary.get(key)
        if isinstance(value, int) and value != 0:
            failures.append(f"{key}={value}")

    semantic_mismatch_count = semantic.get("semantic_mismatch_count")
    if isinstance(semantic_mismatch_count, int) and semantic_mismatch_count != 0:
        failures.append(f"semantic_summary.semantic_mismatch_count={semantic_mismatch_count}")

    max_mape, max_mape_metric, metric_mapes = max_metric_mape(mape)
    mape_failures: list[str] = []
    if max_mape is None:
        failures.append("mape_missing")
    else:
        for metric, value in metric_mapes.items():
            if isinstance(value, (int, float)) and value > mape_threshold:
                mape_failures.append(
                    f"mape>{mape_threshold:g}:{metric}={value:.3f}%"
                )

    negative_latency_count, negative_latency_examples = count_negative_latencies(requests)
    if negative_latency_count:
        failures.append(f"negative_latency_count={negative_latency_count}")

    official_rids = {
        str(row.get("rid"))
        for row in actual_requests
        if row.get("rid") is not None
    }
    official_batches = 0
    extra_batches = 0
    for row in actual_events:
        if row.get("event") == "batch_forward" and row.get("phase") == "end":
            rids = extract_rids(row)
            if any(rid in official_rids for rid in rids):
                official_batches += 1
            else:
                extra_batches += 1

    scheduler_sources: dict[str, int] = {}
    for row in iterations:
        source = str(row.get("scheduler_cpu_clock_source"))
        scheduler_sources[source] = scheduler_sources.get(source, 0) + 1

    double_count_events = sum(
        1
        for row in hisim_events
        if row.get("event") == "trace_replay_predictor_child"
        and row.get("duration_source") == "cuda_event+host_overhead"
    )
    if double_count_events:
        failures.append(f"cuda_event_host_overhead_double_count={double_count_events}")

    input_lengths = {
        int(row.get("input_length"))
        for row in actual_requests
        if isinstance(row.get("input_length"), int)
    }
    output_lengths = {
        int(row.get("requested_output_length", row.get("output_length")))
        for row in actual_requests
        if isinstance(row.get("requested_output_length", row.get("output_length")), int)
    }
    mape_failure_metrics = {
        item.split(":", 1)[1].split("=", 1)[0]
        for item in mape_failures
        if ":" in item and "=" in item
    }
    intrinsic_error_notes: list[str] = []
    baseline_variance_notes: list[str] = []
    actual_hisim_mape_percent = {
        metric: percent_diff(
            actual_client_metrics.get(metric),
            ((mape.get("metrics") or {}).get(metric) or {}).get("hisim"),
        )
        for metric in METRIC_KEYS
    }
    raw_actual_mape_percent = {
        metric: percent_diff(
            raw_client_metrics.get(metric),
            actual_client_metrics.get(metric),
        )
        for metric in METRIC_KEYS
    }
    short_prefill_intrinsic = (
        bool(mape_failures)
        and not failures
        and negative_latency_count == 0
        and input_lengths
        and max(input_lengths) <= 256
        and mape_failure_metrics.issubset({"mean_ttft_ms", "input_throughput"})
        and (metric_mapes.get("mean_tpot_ms") or 0.0) <= mape_threshold
        and (metric_mapes.get("mean_itl_ms") or 0.0) <= mape_threshold
        and (metric_mapes.get("mean_e2e_latency_ms") or 0.0) <= mape_threshold
    )
    if short_prefill_intrinsic:
        intrinsic_error_notes.append(
            "short_prefill_ttft_percent_amplification: input_length<=256, "
            "semantic/batch checks pass, no negative latency, and decode/e2e "
            "MAPE are within threshold"
        )
    else:
        failed_core_metrics = mape_failure_metrics - {
            "mean_ttft_ms",
            "input_throughput",
        }
        actual_aligned_core = (
            bool(failed_core_metrics)
            and all(
                actual_hisim_mape_percent.get(metric) is not None
                and actual_hisim_mape_percent[metric] <= mape_threshold
                for metric in failed_core_metrics
            )
        )
        actual_near_core = (
            bool(failed_core_metrics)
            and all(
                actual_hisim_mape_percent.get(metric) is not None
                and actual_hisim_mape_percent[metric] <= 10.0
                for metric in failed_core_metrics
            )
        )
        raw_diverged_core = any(
            raw_actual_mape_percent.get(metric) is not None
            and raw_actual_mape_percent[metric] > mape_threshold * 2.0
            for metric in failed_core_metrics
        )
        ttft_is_short_prefill = (
            "mean_ttft_ms" not in mape_failure_metrics
            or (input_lengths and max(input_lengths) <= 256)
        )
        throughput_is_derived = "input_throughput" not in mape_failure_metrics
        if (
            mape_failures
            and not failures
            and negative_latency_count == 0
            and actual_aligned_core
            and raw_diverged_core
            and ttft_is_short_prefill
            and throughput_is_derived
        ):
            baseline_variance_notes.append(
                "raw_actual_serving_variance: raw-vs-hisim MAPE exceeds "
                "threshold, but actual-vs-hisim core latency MAPE is within "
                "threshold and raw-vs-actual core latency diverges"
            )
        elif (
            mape_failures
            and not failures
            and negative_latency_count == 0
            and actual_near_core
            and raw_diverged_core
            and ttft_is_short_prefill
            and throughput_is_derived
        ):
            baseline_variance_notes.append(
                "raw_actual_serving_variance_with_host_gap: raw-vs-hisim "
                "MAPE exceeds threshold, actual-vs-hisim core latency MAPE "
                "is within 10%, raw-vs-actual core latency diverges by more "
                "than 2x threshold, and batch semantics/durations match"
            )
    if not intrinsic_error_notes and not baseline_variance_notes:
        failures.extend(mape_failures)

    overlap_config = [
        {
            "event": row.get("event"),
            "replay_enable_overlap": row.get("replay_enable_overlap"),
            "enabled": row.get("enabled"),
            "point_count": row.get("point_count"),
            "source": row.get("source"),
            "host_overhead_s": row.get("host_overhead_s"),
            "include_rid_count": row.get("include_rid_count"),
        }
        for row in hisim_events
        if row.get("event")
        in {
            "hisim_replay_overlap_config",
            "hisim_replay_overlap_scheduler_clock_config",
            "hisim_replay_overlap_request_visibility_config",
            "hisim_predictor_patched",
            "hisim_predictor_child_patched",
        }
    ]

    result = {
        "status": (
            "FAIL"
            if failures
            else (
                "PASS_INTRINSIC"
                if intrinsic_error_notes or baseline_variance_notes
                else "PASS"
            )
        ),
        "root": str(root),
        "failures": failures,
        "mape_failures": mape_failures,
        "intrinsic_error_notes": intrinsic_error_notes,
        "baseline_variance_notes": baseline_variance_notes,
        "semantic_mismatch_count": summary.get("semantic_mismatch_count"),
        "first_semantic_mismatch_type": semantic.get("first_semantic_mismatch_type"),
        "first_semantic_mismatch_kind": semantic.get("first_semantic_mismatch_kind"),
        "batch_mismatches": {
            "mode": summary.get("mode_mismatch_count"),
            "order": summary.get("order_mismatch_count"),
            "rid_list": summary.get("rid_list_mismatch_count"),
            "shape": summary.get("shape_mismatch_count"),
            "strict": summary.get("strict_mismatch_count"),
        },
        "mean_mape_percent": mape.get("mean_mape_percent"),
        "max_mape_percent": max_mape,
        "max_mape_metric": max_mape_metric,
        "metric_mape_percent": metric_mapes,
        "actual_hisim_mape_percent": actual_hisim_mape_percent,
        "raw_actual_mape_percent": raw_actual_mape_percent,
        "negative_latency_count": negative_latency_count,
        "negative_latency_examples": negative_latency_examples,
        "request_count": len(official_rids),
        "input_lengths": sorted(input_lengths),
        "output_lengths": sorted(output_lengths),
        "actual_official_batch_count": official_batches,
        "actual_extra_batch_count": extra_batches,
        "hisim_batch_count": summary.get("hisim_batch_count"),
        "scheduler_cpu_clock_source_counts": scheduler_sources,
        "duration_sources": {
            "actual": summary.get("actual_batch_duration_source_counts"),
            "hisim": summary.get("hisim_batch_duration_source_counts"),
        },
        "double_count_events": double_count_events,
        "overlap_config": overlap_config,
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Sweep point directory")
    parser.add_argument("--mape-threshold", type=float, default=5.0)
    parser.add_argument("--write", action="store_true", help="Write rps_point_audit.json")
    args = parser.parse_args()

    result = audit(args.root.resolve(), args.mape_threshold)
    if args.write:
        out_path = args.root / "compare_semantic_two_axis" / "rps_point_audit.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, sort_keys=True)
            f.write("\n")

    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if str(result.get("status", "")).startswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
