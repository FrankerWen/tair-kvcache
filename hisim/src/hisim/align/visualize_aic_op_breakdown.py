#!/usr/bin/env python3
"""Build AIC-vs-SGLang per-op breakdown artifacts for an align run.

The AIC side is consumed from hisim_aic/aic_op_breakdown.jsonl, which is
captured during replay. The SGLang side is reconstructed from torch profile
CUDA kernel events using compare_traces.py's torch_profile_batch_summary.jsonl.
"""

from __future__ import annotations

import argparse
import base64
import bisect
import binascii
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


FAMILY_ORDER = [
    "GEMM/linear",
    "MoE",
    "Rank arrival wait (non-MoE)",
    "MLA/attention",
    "FP8 quant",
    "FP8 quant (unmodeled)",
    "FP8 quant (unattributed)",
    "Norm",
    "Activation",
    "Mem/elem",
    "Communication/reduce",
    "Sampling/reduce",
    "Other",
]

STAGE_ORDER = ["prefill_sum", "decode_avg_per_token"]
FP8_ATTRIBUTABLE_FAMILIES = {"GEMM/linear", "MLA/attention", "MoE", "Activation"}
FP8_AIC_MODELED_FAMILIES = {"GEMM/linear", "MLA/attention", "MoE"}

FAMILY_COLORS = {
    "GEMM/linear": "#4c78a8",
    "MoE": "#f58518",
    "Rank arrival wait (non-MoE)": "#9467bd",
    "MLA/attention": "#54a24b",
    "FP8 quant": "#e45756",
    "FP8 quant (unmodeled)": "#d62728",
    "FP8 quant (unattributed)": "#8c1d1d",
    "Norm": "#72b7b2",
    "Activation": "#b279a2",
    "Mem/elem": "#ff9da6",
    "Communication/reduce": "#7f7f7f",
    "Sampling/reduce": "#9d755d",
    "Other": "#bab0ac",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def manifest_trace_files(actual_dir: Path) -> set[Path]:
    manifest_path = actual_dir / "torch_profile_manifest.json"
    if not manifest_path.is_file():
        return set()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    trace_files: set[Path] = set()
    for value in manifest.get("trace_files") or []:
        path = Path(str(value)).expanduser()
        if not path.is_absolute():
            path = actual_dir / path
        trace_files.add(path.resolve())
    return trace_files


def profile_summary_trace_files(rows: list[dict[str, Any]]) -> set[Path]:
    trace_files: set[Path] = set()
    for row in rows:
        values = [row.get("profile_trace_file")]
        values.extend(
            item.get("profile_trace_file")
            for item in row.get("profile_rank_summaries") or []
            if isinstance(item, dict)
        )
        for value in values:
            if value:
                trace_files.add(Path(str(value)).expanduser().resolve())
    return trace_files


def profile_summary_staleness(
    actual_dir: Path,
    rows: list[dict[str, Any]],
) -> tuple[bool, str]:
    manifest_files = manifest_trace_files(actual_dir)
    referenced_files = profile_summary_trace_files(rows)
    missing_references = sorted(
        str(path) for path in referenced_files if not path.is_file()
    )
    if not rows:
        return True, "missing_profile_summary_rows"
    if missing_references:
        return True, "profile_summary_references_missing_trace"
    if manifest_files and referenced_files != manifest_files:
        return True, "profile_summary_manifest_trace_mismatch"
    if manifest_files and any(not path.is_file() for path in manifest_files):
        return True, "profile_manifest_references_missing_trace"
    return False, "current"


def load_current_profile_rows(
    actual_dir: Path,
    compare_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    summary_path = compare_dir / "torch_profile_batch_summary.jsonl"
    rows = read_jsonl(summary_path)
    stale, reason = profile_summary_staleness(actual_dir, rows)
    if not stale:
        return rows, {
            "rebuilt": False,
            "reason": reason,
            "batch_count": len(rows),
            "trace_files": sorted(str(path) for path in profile_summary_trace_files(rows)),
        }

    try:
        from . import compare_traces
    except ImportError:
        import compare_traces  # type: ignore[no-redef]

    actual_events = compare_traces.event_log.load_jsonl(actual_dir / "events.jsonl")
    actual_batches = compare_traces.normalize_actual_batches(actual_dir)
    actual_base_s = compare_traces.actual_trace_base_s(
        actual_batches,
        actual_events,
    )
    rows = compare_traces.build_torch_profile_batch_summary(
        actual_dir,
        actual_events,
        actual_base_s,
        actual_batches,
    )
    if not rows:
        raise RuntimeError(
            "torch profile summary is stale and could not be rebuilt from the "
            f"current manifest: {reason}"
        )
    compare_dir.mkdir(parents=True, exist_ok=True)
    compare_traces.write_torch_profile_batch_summary_outputs(compare_dir, rows)
    stale_after, reason_after = profile_summary_staleness(actual_dir, rows)
    if stale_after:
        raise RuntimeError(
            "rebuilt torch profile summary does not match the current manifest: "
            f"{reason_after}"
        )
    return rows, {
        "rebuilt": True,
        "reason": reason,
        "batch_count": len(rows),
        "trace_files": sorted(str(path) for path in profile_summary_trace_files(rows)),
    }


def load_json_trace(path: Path) -> dict[str, Any]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            return json.load(f)
    with path.open("r", encoding="utf-8", errors="replace") as f:
        return json.load(f)


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(out):
        return default
    return out


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def mode_to_stage(mode: Any) -> str | None:
    text = str(mode or "").upper()
    if text == "EXTEND":
        return "prefill_sum"
    if text == "DECODE":
        return "decode_avg_per_token"
    return None


def ordered_families(*dicts: dict[str, float]) -> list[str]:
    keys = set()
    for item in dicts:
        keys.update(item.keys())
    ordered = [family for family in FAMILY_ORDER if family in keys]
    ordered.extend(sorted(keys.difference(ordered)))
    return ordered


def sglang_kernel_family(name: str, launch_cpu_name: str | None = None) -> str:
    lower = name.lower()
    cpu_lower = str(launch_cpu_name or "").lower()
    if any(
        token in lower
        for token in (
            "allreduce",
            "all_reduce",
            "cross_device_reduce",
            "reduce_scatter",
            "all_gather",
            "nccl",
        )
    ):
        return "Communication/reduce"
    if "fused_moe" in lower or "moe" in lower or "grouped" in lower:
        return "MoE"
    if (
        "flashattn" in lower
        or "attention" in lower
        or "attn" in lower
        or "mla" in lower
        or "qk" in lower
        or "rotary" in lower
        or "concat_mla" in lower
        or "concat_mha" in lower
        or "concat_and_cast" in lower
        or "mha_k" in lower
        or "get_mla" in lower
        or "flash::prepare_varlen" in lower
        or "sgl_kernel::fwd" in cpu_lower
        or "concat_mla" in cpu_lower
    ):
        return "MLA/attention"
    if "quant" in lower:
        return "FP8 quant"
    if (
        "gemm" in lower
        or "w8a8" in lower
        or "cutlass" in lower
        or "nvjet" in lower
        or "matmul" in lower
        or "cublas" in lower
        or "linear" in lower
    ):
        return "GEMM/linear"
    if "norm" in lower:
        return "Norm"
    if "silu" in lower or "act_and_mul" in lower or "activation" in lower:
        return "Activation"
    if (
        "topk" in lower
        or "sampling" in lower
        or "argmax" in lower
        or "reduce" in lower
    ):
        return "Sampling/reduce"
    if (
        "memcpy" in lower
        or "memset" in lower
        or "copy" in lower
        or "fill" in lower
        or "cast" in lower
        or "cat" in lower
        or "index" in lower
        or "scatter" in lower
        or "gather" in lower
        or "elementwise" in lower
    ):
        return "Mem/elem"
    return "Other"


def aic_op_family(name: str) -> str:
    lower = name.lower()
    if any(
        token in lower
        for token in (
            "allreduce",
            "all_reduce",
            "reduce_scatter",
            "all_gather",
            "communication",
            "residual_rmsnorm",
        )
    ):
        return "Communication/reduce"
    if "moe" in lower:
        return "MoE"
    if "mla" in lower or "attention" in lower or "attn" in lower:
        return "MLA/attention"
    if "norm" in lower:
        return "Norm"
    if "act" in lower:
        return "Activation"
    if any(
        token in lower
        for token in (
            "gemm",
            "logits",
            "router",
            "downscale",
            "dense",
            "shared",
            "linear",
        )
    ):
        return "GEMM/linear"
    return "Other"


def is_kernel_event(event: dict[str, Any]) -> bool:
    return event.get("ph") == "X" and str(event.get("cat", "")).lower() == "kernel"


def decode_b64_json(value: str) -> Any:
    try:
        return json.loads(base64.b64decode(value).decode("utf-8"))
    except (
        binascii.Error,
        UnicodeDecodeError,
        ValueError,
        TypeError,
        json.JSONDecodeError,
    ):
        return None


def parse_hisim_batch_annotation(name: str) -> dict[str, Any] | None:
    if not name.startswith("hisim_batch_forward"):
        return None
    out: dict[str, Any] = {"profiler_range": "hisim_batch_forward"}
    for part in name.split("|")[1:]:
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        if key.endswith("_b64json"):
            out[key[: -len("_b64json")]] = decode_b64_json(value)
        elif key in {"forward_ct", "batch_index", "batch_size"}:
            out[key] = safe_int(value, default=-1) if value else None
        else:
            out[key] = value or None
    return out


def trace_profile_data(trace_file: Path) -> dict[str, Any]:
    trace = load_json_trace(trace_file)
    trace_events = trace.get("traceEvents") or []
    cpu_name_by_external_id: dict[str, str] = {}
    launch_ts_by_correlation: dict[str, float] = {}
    batch_ranges: list[dict[str, Any]] = []
    for event in trace_events:
        if not isinstance(event, dict):
            continue
        category = str(event.get("cat", "")).lower()
        if event.get("ph") == "X" and "gpu" not in category:
            batch_info = parse_hisim_batch_annotation(
                str(event.get("name", ""))
            )
            if batch_info is not None:
                ts_us = safe_float(event.get("ts"), default=-1.0)
                dur_us = safe_float(event.get("dur"), default=0.0)
                if ts_us >= 0.0 and dur_us > 0.0:
                    batch_ranges.append(
                        {
                            **batch_info,
                            "ts_us": ts_us,
                            "dur_us": dur_us,
                            "end_us": ts_us + dur_us,
                        }
                    )
        args = event.get("args")
        if not isinstance(args, dict):
            continue
        if category == "cpu_op":
            external_id = args.get("External id")
            if external_id is not None:
                cpu_name_by_external_id[str(external_id)] = str(
                    event.get("name", "")
                )
        elif event.get("ph") == "X" and "cuda" in category:
            correlation = args.get("correlation")
            launch_ts_us = safe_float(event.get("ts"), default=-1.0)
            if correlation is not None and launch_ts_us >= 0.0:
                launch_ts_by_correlation[str(correlation)] = launch_ts_us

    events = []
    for event in trace_events:
        if not isinstance(event, dict) or not is_kernel_event(event):
            continue
        ts_us = safe_float(event.get("ts"), default=-1.0)
        dur_us = safe_float(event.get("dur"), default=0.0)
        if ts_us < 0.0 or dur_us <= 0.0:
            continue
        args = event.get("args")
        if not isinstance(args, dict):
            args = {}
        external_id = args.get("External id")
        correlation = args.get("correlation")
        events.append(
            {
                "name": str(event.get("name", "")),
                "launch_cpu_name": cpu_name_by_external_id.get(str(external_id), ""),
                "launch_ts_us": launch_ts_by_correlation.get(str(correlation)),
                "stream": args.get("stream"),
                "ts_us": ts_us,
                "dur_us": dur_us,
                "mid_us": ts_us + dur_us / 2.0,
            }
        )
    batch_ranges.sort(key=lambda item: item["ts_us"])
    batch_starts = [safe_float(item.get("ts_us")) for item in batch_ranges]
    for batch_range in batch_ranges:
        batch_range["_correlated_kernels"] = []
    for event in events:
        launch_ts_us = event.get("launch_ts_us")
        if launch_ts_us is None:
            continue
        launch_ts_us = safe_float(launch_ts_us, default=-1.0)
        batch_index = bisect.bisect_right(batch_starts, launch_ts_us) - 1
        if batch_index < 0:
            continue
        batch_range = batch_ranges[batch_index]
        if launch_ts_us < safe_float(batch_range.get("end_us"), default=-1.0):
            batch_range["_correlated_kernels"].append(event)
    return {
        "kernels": events,
        "batch_ranges": batch_ranges,
    }


def trace_kernel_events(trace_file: Path) -> list[dict[str, Any]]:
    return trace_profile_data(trace_file)["kernels"]


def profile_batch_kernel_window(
    row: dict[str, Any], stage: str
) -> tuple[float, float, str] | None:
    """Resolve the fallback GPU time window for one profiler batch.

    New traces should use CUDA launch correlation in ``profile_batch_kernel_events``.
    The time-window path is retained for older traces. Decode uses the envelope of
    meaningful compute streams instead of only the stream with the largest summed
    kernel duration, because CUDA Graph output/logits kernels can finish on another
    stream after the routed-MoE stream has ended.
    """

    start_us = safe_float(row.get("gpu_start_profile_us"), default=-1.0)
    end_us = safe_float(row.get("gpu_end_profile_us"), default=-1.0)
    source = "primary_gpu_stream_window"

    if stage == "decode_avg_per_token":
        streams = [
            stream
            for stream in row.get("gpu_streams") or []
            if isinstance(stream, dict)
            and safe_float(stream.get("gpu_kernel_total_s")) > 0.0
        ]
        max_kernel_total_s = max(
            (safe_float(stream.get("gpu_kernel_total_s")) for stream in streams),
            default=0.0,
        )
        if max_kernel_total_s > 0.0:
            # Tiny two-kernel profiler/control streams are typically below 1% of
            # the real compute stream. Keep any substantial secondary stream,
            # including shared-expert and CUDA Graph output tails.
            compute_streams = [
                stream
                for stream in streams
                if safe_float(stream.get("gpu_kernel_total_s"))
                >= max_kernel_total_s * 0.01
            ]
            stream_starts = [
                safe_float(stream.get("gpu_start_profile_us"), default=-1.0)
                for stream in compute_streams
            ]
            stream_ends = [
                safe_float(stream.get("gpu_end_profile_us"), default=-1.0)
                for stream in compute_streams
            ]
            stream_starts = [value for value in stream_starts if value >= 0.0]
            stream_ends = [value for value in stream_ends if value >= 0.0]
            if stream_starts and stream_ends:
                start_us = min(stream_starts)
                end_us = max(stream_ends)
                source = "decode_compute_stream_envelope"

    if start_us < 0.0 or end_us <= start_us:
        return None
    return start_us, end_us, source


def profile_batch_kernel_events(
    trace_events: list[dict[str, Any]],
    row: dict[str, Any],
    stage: str,
) -> tuple[list[dict[str, Any]], str]:
    """Assign kernels to a profiler batch using launch correlation when possible."""

    cpu_start_us = safe_float(row.get("cpu_start_profile_us"), default=-1.0)
    cpu_end_us = safe_float(row.get("cpu_end_profile_us"), default=-1.0)
    if cpu_start_us >= 0.0 and cpu_end_us > cpu_start_us:
        correlated_events = [
            event
            for event in trace_events
            if event.get("launch_ts_us") is not None
            and cpu_start_us
            <= safe_float(event.get("launch_ts_us"), default=-1.0)
            < cpu_end_us
        ]
        if correlated_events:
            return correlated_events, "cuda_launch_correlation"

    window = profile_batch_kernel_window(row, stage)
    if window is None:
        return [], "missing"
    start_us, end_us, source = window
    return (
        [
            event
            for event in trace_events
            if start_us <= event["mid_us"] <= end_us
        ],
        source,
    )


def rank_key(rank: Any) -> str:
    rank_dict = rank if isinstance(rank, dict) else {}
    return "/".join(
        f"{field}{safe_int(rank_dict.get(field))}"
        for field in ("dp", "pp", "tp", "ep")
    )


def rank_label(rank: Any) -> str:
    rank_dict = rank if isinstance(rank, dict) else {}
    tp = safe_int(rank_dict.get("tp"))
    ep = safe_int(rank_dict.get("ep"))
    return f"TP{tp}/EP{ep}"


def matching_trace_batch(
    batch_ranges: list[dict[str, Any]],
    row: dict[str, Any],
) -> dict[str, Any] | None:
    mode = str(row.get("mode") or "").upper()
    forward_ct = row.get("forward_ct")
    if forward_ct is not None:
        exact = [
            item
            for item in batch_ranges
            if str(item.get("mode") or "").upper() == mode
            and safe_int(item.get("forward_ct"), default=-1)
            == safe_int(forward_ct, default=-2)
        ]
        if len(exact) == 1:
            return exact[0]

    rid_list = row.get("rid_list") or row.get("profile_probe_rid_list")
    request_info = row.get("request_info") or row.get("profile_probe_request_info")
    semantic = [
        item
        for item in batch_ranges
        if str(item.get("mode") or "").upper() == mode
        and (not rid_list or item.get("rid_list") == rid_list)
        and (not request_info or item.get("request_info") == request_info)
    ]
    if len(semantic) == 1:
        return semantic[0]

    profile_order = safe_int(row.get("profile_batch_order"), default=-1)
    if 0 <= profile_order < len(batch_ranges):
        candidate = batch_ranges[profile_order]
        if str(candidate.get("mode") or "").upper() == mode:
            return candidate

    mode_ranges = [
        item
        for item in batch_ranges
        if str(item.get("mode") or "").upper() == mode
    ]
    return mode_ranges[0] if len(mode_ranges) == 1 else None


def indexed_profile_batch_kernel_events(
    trace_data: dict[str, Any],
    row: dict[str, Any],
) -> list[dict[str, Any]] | None:
    batch_range = matching_trace_batch(trace_data.get("batch_ranges") or [], row)
    if batch_range is None:
        return None
    events = batch_range.get("_correlated_kernels")
    if not isinstance(events, list) or not events:
        return None
    return list(events)


def is_flashinfer_fused_collective(event: dict[str, Any]) -> bool:
    lower = str(event.get("name", "")).lower()
    return "allreduce_fusion_kernel" in lower and "lamport" in lower


def is_collective_event(event: dict[str, Any]) -> bool:
    return (
        sglang_kernel_family(
            str(event.get("name", "")),
            str(event.get("launch_cpu_name", "")),
        )
        == "Communication/reduce"
    )


def collective_kind(event: dict[str, Any]) -> str:
    lower = str(event.get("name", "")).lower()
    if is_flashinfer_fused_collective(event):
        return "flashinfer_fused_allreduce"
    if "allreduce" in lower or "all_reduce" in lower:
        return "nccl_allreduce" if "nccl" in lower else "custom_allreduce"
    if "allgather" in lower or "all_gather" in lower:
        return "nccl_allgather" if "nccl" in lower else "custom_allgather"
    if "reduce_scatter" in lower:
        return "reduce_scatter"
    if "cross_device_reduce" in lower:
        return "cross_device_reduce"
    return "collective_other"


def build_kernel_interval_index(
    events: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Index non-collective kernel occupancy for repeated wall-time queries."""

    intervals: list[tuple[float, float]] = []
    for event in events:
        event_start = safe_float(event.get("ts_us"), default=-1.0)
        event_end = event_start + safe_float(event.get("dur_us"))
        if event_end > event_start:
            intervals.append((event_start, event_end))

    def coverage_index(
        source: list[tuple[float, float]],
    ) -> dict[str, Any]:
        if not source:
            return {
                "origin_us": 0.0,
                "starts_us": [],
                "ends_us": [],
                "start_prefix_us": [0.0],
                "end_prefix_us": [0.0],
            }
        origin_us = min(start for start, _ in source)
        starts_us = sorted(start - origin_us for start, _ in source)
        ends_us = sorted(end - origin_us for _, end in source)
        start_prefix_us = [0.0]
        end_prefix_us = [0.0]
        for value in starts_us:
            start_prefix_us.append(start_prefix_us[-1] + value)
        for value in ends_us:
            end_prefix_us.append(end_prefix_us[-1] + value)
        return {
            "origin_us": origin_us,
            "starts_us": starts_us,
            "ends_us": ends_us,
            "start_prefix_us": start_prefix_us,
            "end_prefix_us": end_prefix_us,
        }

    merged: list[tuple[float, float]] = []
    for start_us, end_us in sorted(intervals):
        if not merged or start_us > merged[-1][1]:
            merged.append((start_us, end_us))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end_us))
    return {
        "kernel_sum": coverage_index(intervals),
        "gpu_busy": coverage_index(merged),
    }


def interval_coverage_integral(index: dict[str, Any], ts_us: float) -> float:
    starts_us = index["starts_us"]
    ends_us = index["ends_us"]
    if not starts_us:
        return 0.0
    offset_us = ts_us - safe_float(index["origin_us"])
    start_count = bisect.bisect_left(starts_us, offset_us)
    end_count = bisect.bisect_left(ends_us, offset_us)
    return (
        offset_us * (start_count - end_count)
        - index["start_prefix_us"][start_count]
        + index["end_prefix_us"][end_count]
    )


def indexed_interval_kernel_metrics(
    index: dict[str, dict[str, Any]],
    start_us: float,
    end_us: float,
) -> tuple[float, float]:
    if end_us <= start_us:
        return 0.0, 0.0
    kernel_sum_us = interval_coverage_integral(
        index["kernel_sum"], end_us
    ) - interval_coverage_integral(index["kernel_sum"], start_us)
    gpu_busy_us = interval_coverage_integral(
        index["gpu_busy"], end_us
    ) - interval_coverage_integral(index["gpu_busy"], start_us)
    return max(kernel_sum_us, 0.0) / 1000.0, max(gpu_busy_us, 0.0) / 1000.0


def interval_kernel_metrics(
    events: list[dict[str, Any]],
    start_us: float,
    end_us: float,
) -> tuple[float, float]:
    """Return summed and union GPU-kernel occupancy inside one wall interval."""

    non_collective_events = [
        event for event in events if not is_collective_event(event)
    ]
    return indexed_interval_kernel_metrics(
        build_kernel_interval_index(non_collective_events),
        start_us,
        end_us,
    )


def aggregate_rank_collective_skew(
    profile_rows: list[dict[str, Any]],
    trace_data_cache: dict[Path, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Reconstruct per-collective rank arrival and causal critical-path time.

    A collective kernel on an early rank contains rendezvous wait.  Pairing the
    same NCCL/custom/FlashInfer collective across ranks lets us retain the raw
    rank-local kernel duration while estimating communication after the last
    rank arrives.  Wait embedded in the selected rank is attributed to the
    preceding MoE interval when that interval contains MoE work.
    """

    if trace_data_cache is None:
        trace_data_cache = {}
    batches: list[dict[str, Any]] = []
    collectives: list[dict[str, Any]] = []
    intervals: list[dict[str, Any]] = []
    rank_summaries: list[dict[str, Any]] = []
    late_rank_counts: Counter[str] = Counter()
    stage_weights = {stage: 0 for stage in STAGE_ORDER}
    stage_batch_counts = {stage: 0 for stage in STAGE_ORDER}
    stage_attribution_raw: dict[str, defaultdict[str, float]] = {
        stage: defaultdict(float) for stage in STAGE_ORDER
    }
    stage_collective_counts = {stage: 0 for stage in STAGE_ORDER}
    kind_mismatch_count = 0

    candidate_rows = [
        row
        for row in profile_rows
        if mode_to_stage(row.get("mode")) in STAGE_ORDER
        and len(row.get("profile_rank_summaries") or []) > 1
    ]
    for batch_ordinal, row in enumerate(candidate_rows):
        stage = mode_to_stage(row.get("mode"))
        if stage is None:
            continue
        weight = stage_decode_weight(row) if stage == "decode_avg_per_token" else 1
        stage_weights[stage] += weight
        stage_batch_counts[stage] += 1
        per_rank: list[dict[str, Any]] = []
        for summary in row.get("profile_rank_summaries") or []:
            trace_file_value = summary.get("profile_trace_file")
            if not trace_file_value:
                continue
            trace_file = Path(str(trace_file_value)).expanduser()
            if not trace_file.exists():
                continue
            if trace_file not in trace_data_cache:
                trace_data_cache[trace_file] = trace_profile_data(trace_file)
            trace_data = trace_data_cache[trace_file]
            batch_range = matching_trace_batch(
                trace_data.get("batch_ranges") or [], row
            )
            if batch_range is None:
                continue

            cpu_start_us = safe_float(batch_range.get("ts_us"), default=-1.0)
            cpu_end_us = safe_float(batch_range.get("end_us"), default=-1.0)
            kernels = trace_data.get("kernels") or []
            batch_events = list(batch_range.get("_correlated_kernels") or [])
            assignment_source = "cuda_launch_correlation"
            if not batch_events:
                gpu_span_us = max(
                    safe_float(summary.get("gpu_busy_span_s")) * 1e6,
                    cpu_end_us - cpu_start_us,
                )
                batch_events = [
                    event
                    for event in kernels
                    if cpu_start_us
                    <= safe_float(event.get("mid_us"), default=-1.0)
                    <= cpu_start_us + gpu_span_us
                ]
                assignment_source = "cpu_start_plus_gpu_span_fallback"
            batch_events.sort(key=lambda event: safe_float(event.get("ts_us")))
            families, _ = assign_sglang_batch_families(batch_events, stage)
            family_by_event_id = {
                id(event): family for event, family in zip(batch_events, families)
            }
            collective_flags = [is_collective_event(event) for event in batch_events]
            collectives_for_rank = [
                event
                for event, is_collective in zip(batch_events, collective_flags)
                if is_collective
            ]
            non_collective_events = [
                event
                for event, is_collective in zip(batch_events, collective_flags)
                if not is_collective
            ]
            rank = summary.get("rank") or {}
            per_rank.append(
                {
                    "rank": rank,
                    "rank_key": rank_key(rank),
                    "rank_label": rank_label(rank),
                    "trace_file": str(trace_file),
                    "cpu_start_us": cpu_start_us,
                    "cpu_end_us": cpu_end_us,
                    "cpu_duration_ms": (cpu_end_us - cpu_start_us) / 1000.0,
                    "gpu_busy_span_ms": safe_float(
                        summary.get("gpu_busy_span_s")
                    )
                    * 1000.0,
                    "gpu_kernel_total_ms": safe_float(
                        summary.get("gpu_kernel_total_s")
                    )
                    * 1000.0,
                    "assignment_source": assignment_source,
                    "events": batch_events,
                    "non_collective_events": non_collective_events,
                    "kernel_interval_index": build_kernel_interval_index(
                        non_collective_events
                    ),
                    "family_by_event_id": family_by_event_id,
                    "collectives": collectives_for_rank,
                }
            )

        if len(per_rank) < 2:
            continue
        collective_count = min(len(item["collectives"]) for item in per_rank)
        if collective_count <= 0:
            continue
        selected_rank_key = rank_key(row.get("profile_rank"))
        selected_rank = next(
            (item for item in per_rank if item["rank_key"] == selected_rank_key),
            None,
        )
        if selected_rank is None:
            selected_trace = str(row.get("profile_trace_file") or "")
            selected_rank = next(
                (item for item in per_rank if item["trace_file"] == selected_trace),
                None,
            )
        if selected_rank is None:
            selected_rank = max(
                per_rank,
                key=lambda item: (
                    safe_float(item.get("gpu_busy_span_ms")),
                    safe_float(item.get("gpu_kernel_total_ms")),
                ),
            )
        batch_id = safe_int(row.get("index"), default=batch_ordinal)
        batch_entry = {
            "batch_ordinal": batch_ordinal,
            "batch_index": batch_id,
            "forward_ct": row.get("forward_ct"),
            "stage": stage,
            "rank_count": len(per_rank),
            "collective_count": collective_count,
            "rank_collective_counts": {
                item["rank_key"]: len(item["collectives"]) for item in per_rank
            },
            "selected_rank_key": selected_rank["rank_key"],
            "selected_rank_label": selected_rank["rank_label"],
            "matched_collective_count": 0,
        }
        batches.append(batch_entry)
        for item in per_rank:
            rank_summaries.append(
                {
                    key: value
                    for key, value in item.items()
                    if key
                    not in {
                        "events",
                        "non_collective_events",
                        "kernel_interval_index",
                        "family_by_event_id",
                        "collectives",
                    }
                }
                | {
                    "batch_ordinal": batch_ordinal,
                    "batch_index": batch_id,
                    "stage": stage,
                }
            )

        for collective_index in range(collective_count):
            kinds = {
                collective_kind(item["collectives"][collective_index])
                for item in per_rank
            }
            if len(kinds) != 1:
                kind_mismatch_count += 1
                continue
            kind = next(iter(kinds))
            rank_events = []
            for item in per_rank:
                event = item["collectives"][collective_index]
                start_us = safe_float(event.get("ts_us"))
                duration_us = safe_float(event.get("dur_us"))
                rank_events.append(
                    {
                        "rank": item["rank"],
                        "rank_key": item["rank_key"],
                        "rank_label": item["rank_label"],
                        "start_us": start_us,
                        "duration_ms": duration_us / 1000.0,
                        "end_us": start_us + duration_us,
                        "rank_item": item,
                    }
                )
            earliest_start_us = min(item["start_us"] for item in rank_events)
            latest_start_us = max(item["start_us"] for item in rank_events)
            earliest_end_us = min(item["end_us"] for item in rank_events)
            latest_end_us = max(item["end_us"] for item in rank_events)
            late_rank = max(rank_events, key=lambda item: item["start_us"])
            late_rank_counts[late_rank["rank_key"]] += 1
            selected_event = next(
                item
                for item in rank_events
                if item["rank_key"] == selected_rank["rank_key"]
            )
            critical_communication_ms = max(
                latest_end_us - latest_start_us, 0.0
            ) / 1000.0
            selected_collective_ms = safe_float(selected_event["duration_ms"])
            selected_wait_ms = max(
                selected_collective_ms - critical_communication_ms,
                0.0,
            )
            late_rank_item = late_rank["rank_item"]
            if collective_index > 0:
                previous_event = late_rank_item["collectives"][collective_index - 1]
                preceding_start_us = safe_float(previous_event.get("ts_us")) + safe_float(
                    previous_event.get("dur_us")
                )
            else:
                preceding_start_us = min(
                    (
                        safe_float(event.get("ts_us"), default=latest_start_us)
                        for event in late_rank_item["events"]
                    ),
                    default=latest_start_us,
                )
            preceding_events = [
                event
                for event in late_rank_item["non_collective_events"]
                if preceding_start_us
                <= safe_float(event.get("mid_us"), default=-1.0)
                <= latest_start_us
            ]
            preceding_contains_moe = any(
                late_rank_item["family_by_event_id"].get(id(event)) == "MoE"
                for event in preceding_events
            )
            wait_family = (
                "MoE" if preceding_contains_moe else "Rank arrival wait (non-MoE)"
            )
            overlap_service_ms = max(
                earliest_end_us - latest_start_us, 0.0
            ) / 1000.0
            end_spread_ms = (latest_end_us - earliest_end_us) / 1000.0

            attribution = stage_attribution_raw[stage]
            attribution["selected_collective_kernel_ms"] += (
                selected_collective_ms * weight
            )
            attribution["critical_communication_ms"] += (
                critical_communication_ms * weight
            )
            attribution["communication_delta_ms"] += (
                critical_communication_ms - selected_collective_ms
            ) * weight
            attribution["arrival_wait_reclassified_ms"] += selected_wait_ms * weight
            attribution["arrival_skew_ms"] += (
                latest_start_us - earliest_start_us
            ) / 1000.0 * weight
            attribution["service_overlap_ms"] += overlap_service_ms * weight
            attribution["end_spread_ms"] += end_spread_ms * weight
            if preceding_contains_moe:
                attribution["moe_attributed_wait_ms"] += selected_wait_ms * weight
            else:
                attribution["non_moe_arrival_wait_ms"] += selected_wait_ms * weight
            stage_collective_counts[stage] += 1
            batch_entry["matched_collective_count"] += 1

            for rank_event in rank_events:
                rank_event["arrival_delay_ms"] = (
                    rank_event["start_us"] - earliest_start_us
                ) / 1000.0
                rank_event["end_offset_ms"] = (
                    rank_event["end_us"] - earliest_end_us
                ) / 1000.0
                rank_event.pop("start_us")
                rank_event.pop("end_us")
                rank_event.pop("rank_item")
            collective = {
                "global_index": len(collectives),
                "batch_ordinal": batch_ordinal,
                "batch_index": batch_id,
                "stage": stage,
                "collective_index": collective_index,
                "collective_kind": kind,
                "arrival_skew_ms": (latest_start_us - earliest_start_us)
                / 1000.0,
                "service_overlap_ms": overlap_service_ms,
                "end_spread_ms": end_spread_ms,
                "critical_communication_ms": critical_communication_ms,
                "selected_rank_key": selected_rank["rank_key"],
                "selected_rank_label": selected_rank["rank_label"],
                "selected_collective_kernel_ms": selected_collective_ms,
                "selected_wait_ms": selected_wait_ms,
                "arrival_wait_family": wait_family,
                "preceding_contains_moe": preceding_contains_moe,
                "late_rank_key": late_rank["rank_key"],
                "late_rank_label": late_rank["rank_label"],
                "ranks": rank_events,
            }
            collectives.append(collective)

        for collective_index in range(1, collective_count):
            rank_intervals = []
            for item in per_rank:
                previous = item["collectives"][collective_index - 1]
                current = item["collectives"][collective_index]
                previous_end_us = safe_float(previous.get("ts_us")) + safe_float(
                    previous.get("dur_us")
                )
                current_start_us = safe_float(current.get("ts_us"))
                wall_gap_ms = max(current_start_us - previous_end_us, 0.0) / 1000.0
                kernel_sum_ms, gpu_busy_ms = indexed_interval_kernel_metrics(
                    item["kernel_interval_index"],
                    previous_end_us,
                    current_start_us,
                )
                rank_intervals.append(
                    {
                        "rank": item["rank"],
                        "rank_key": item["rank_key"],
                        "rank_label": item["rank_label"],
                        "wall_gap_ms": wall_gap_ms,
                        "kernel_sum_ms": kernel_sum_ms,
                        "gpu_busy_ms": gpu_busy_ms,
                        "gpu_uncovered_gap_ms": max(
                            wall_gap_ms - gpu_busy_ms, 0.0
                        ),
                    }
                )
            max_gap_rank = max(
                rank_intervals,
                key=lambda item: item["gpu_uncovered_gap_ms"],
            )
            intervals.append(
                {
                    "global_index": len(intervals),
                    "batch_ordinal": batch_ordinal,
                    "batch_index": batch_id,
                    "stage": stage,
                    "from_collective_index": collective_index - 1,
                    "to_collective_index": collective_index,
                    "max_gpu_uncovered_gap_ms": max_gap_rank[
                        "gpu_uncovered_gap_ms"
                    ],
                    "max_gap_rank_key": max_gap_rank["rank_key"],
                    "max_gap_rank_label": max_gap_rank["rank_label"],
                    "ranks": rank_intervals,
                }
            )

    if not collectives:
        return {
            "available": False,
            "stage": "prefill_and_decode",
            "reason": "no matched multi-rank collectives found",
            "batch_count": len(batches),
            "rank_count": 0,
            "summary": {},
            "rank_summary": rank_summaries,
            "batches": batches,
            "collectives": [],
            "intervals": intervals,
            "stages": {},
        }

    dominant_rank_key, dominant_count = late_rank_counts.most_common(1)[0]
    dominant_summary = next(
        item for item in rank_summaries if item["rank_key"] == dominant_rank_key
    )
    arrival_skews = [safe_float(item["arrival_skew_ms"]) for item in collectives]
    end_spreads = [safe_float(item["end_spread_ms"]) for item in collectives]
    uncovered_gaps = [
        safe_float(item["max_gpu_uncovered_gap_ms"]) for item in intervals
    ]
    stages: dict[str, dict[str, Any]] = {}
    for stage in STAGE_ORDER:
        divisor = stage_weights[stage] if stage == "decode_avg_per_token" else 1
        if divisor <= 0:
            divisor = 1
        stage_values = {
            key: value / divisor
            for key, value in stage_attribution_raw[stage].items()
        }
        stage_values.update(
            {
                "batch_count": stage_batch_counts[stage],
                "decode_weight": stage_weights[stage],
                "collective_count": stage_collective_counts[stage],
            }
        )
        stages[stage] = dict(sorted(stage_values.items()))
    return {
        "available": True,
        "stage": "prefill_and_decode",
        "batch_count": len(batches),
        "rank_count": max((item["rank_count"] for item in batches), default=0),
        "summary": {
            "collective_count": len(collectives),
            "interval_count": len(intervals),
            "dominant_late_rank_key": dominant_rank_key,
            "dominant_late_rank_label": dominant_summary["rank_label"],
            "dominant_late_count": dominant_count,
            "dominant_late_fraction": dominant_count / len(collectives),
            "mean_arrival_skew_ms": sum(arrival_skews) / len(arrival_skews),
            "max_arrival_skew_ms": max(arrival_skews),
            "mean_end_spread_ms": sum(end_spreads) / len(end_spreads),
            "max_end_spread_ms": max(end_spreads),
            "mean_max_gpu_uncovered_gap_ms": (
                sum(uncovered_gaps) / len(uncovered_gaps)
                if uncovered_gaps
                else 0.0
            ),
            "max_gpu_uncovered_gap_ms": max(uncovered_gaps, default=0.0),
            "collective_kind_mismatch_count": kind_mismatch_count,
        },
        "stages": stages,
        "rank_summary": rank_summaries,
        "batches": batches,
        "collectives": collectives,
        "intervals": intervals,
    }


def stage_decode_weight(row: dict[str, Any]) -> int:
    return max(safe_int(row.get("batch_size"), default=1), 1)


def request_prefix(row: dict[str, Any]) -> int | None:
    request_info = row.get("request_info") or row.get("profile_probe_request_info")
    if not isinstance(request_info, list) or not request_info:
        return None
    first = request_info[0]
    if not isinstance(first, (list, tuple)) or len(first) < 2:
        return None
    return safe_int(first[1], default=0)


def is_sglang_mla_attention_core(event: dict[str, Any]) -> bool:
    lower = str(event.get("name", "")).lower()
    return (
        "flashattnfwd" in lower
        or "flashattn_fwd" in lower
        or "context_attention" in lower
        or "mla_attention" in lower
    )


def is_sglang_generic_fp8_gemm(event: dict[str, Any]) -> bool:
    lower = str(event.get("name", "")).lower()
    cpu_lower = str(event.get("launch_cpu_name", "")).lower()
    if (
        "flashattn" in lower
        or "flash::" in lower
        or "fused_moe" in lower
        or "moe" in lower
    ):
        return False
    if "deep_gemm::" in lower and "fp8_gemm" in lower:
        return True
    if "sgl_kernel::fp8_blockwise_scaled_mm" in cpu_lower:
        return True
    return "cutlass" in lower and "gemmuniversal" in lower and "blockwisefp8" in lower


def is_sglang_router_gemm(event: dict[str, Any]) -> bool:
    lower = str(event.get("name", "")).lower()
    cpu_lower = str(event.get("launch_cpu_name", "")).lower()
    return "router_gemm" in lower or "router_gemm" in cpu_lower


def is_sglang_deepseek_topk(event: dict[str, Any]) -> bool:
    lower = str(event.get("name", "")).lower()
    return "deepseek_v3_topk" in lower or "deepseek_topk" in lower


def is_sglang_fused_moe_compute(event: dict[str, Any]) -> bool:
    lower = str(event.get("name", "")).lower()
    return "fused_moe_kernel" in lower or "fused_experts" in lower


def is_sglang_moe_combine(event: dict[str, Any]) -> bool:
    lower = str(event.get("name", "")).lower()
    return "moe_sum_reduce" in lower or (
        "triton_per_fused" in lower and "mul_sum" in lower
    )


def find_decode_moe_route_windows(
    events: list[dict[str, Any]],
    families: list[str],
) -> list[dict[str, Any]]:
    windows: list[dict[str, Any]] = []
    for topk_idx, topk_event in enumerate(events):
        if not is_sglang_deepseek_topk(topk_event):
            continue

        stream = topk_event.get("stream")
        router_idx = None
        for event_idx in range(topk_idx - 1, -1, -1):
            event = events[event_idx]
            if event.get("stream") != stream:
                continue
            if is_sglang_router_gemm(event):
                router_idx = event_idx
                break
            if families[event_idx] == "GEMM/linear":
                router_idx = event_idx
                break
            if is_sglang_deepseek_topk(event) or families[event_idx] == "Norm":
                break
        if router_idx is None:
            continue

        first_compute_idx = None
        last_compute_idx = None
        end_idx = None
        for event_idx in range(topk_idx, len(events)):
            event = events[event_idx]
            if event.get("stream") != stream:
                continue
            if event_idx > topk_idx and is_sglang_router_gemm(event):
                break
            if is_sglang_fused_moe_compute(event):
                if first_compute_idx is None:
                    first_compute_idx = event_idx
                last_compute_idx = event_idx
            if last_compute_idx is not None and is_sglang_moe_combine(event):
                end_idx = event_idx
                break
            if last_compute_idx is not None and families[event_idx] in {
                "GEMM/linear",
                "MLA/attention",
                "Norm",
                "Sampling/reduce",
            }:
                break
        if end_idx is None:
            end_idx = last_compute_idx
        if end_idx is None:
            continue
        windows.append(
            {
                "stream": stream,
                "router_idx": router_idx,
                "topk_idx": topk_idx,
                "first_compute_idx": first_compute_idx,
                "last_compute_idx": last_compute_idx,
                "end_idx": end_idx,
            }
        )
    return windows


def reclassify_decode_moe_route_windows(
    events: list[dict[str, Any]],
    families: list[str],
) -> None:
    """Align SGLang's routed-MoE boundary with the AIC MoE collector.

    The AIC SGLang MoE table times generic TopK/output copies together with
    activation quantization and fused MoE compute. Production DeepSeek fake
    routing executes a different sequence: router-logit randomization, grouped
    TopK, logical/physical mapping, balanced-ID construction, align/sort, fused
    MoE, and combine. These kernels run on the routed branch stream and must be
    compared as one MoE block instead of appearing as unrelated Mem/elem or
    Sampling/reduce work.

    Decode AIC wraps router, routed experts, and the concurrent shared-expert
    branch in generation_moe_overlap. Keep FP8 quant visible in the raw view;
    the AIC-aligned view folds it into MoE through FP8_AIC_MODELED_FAMILIES.
    """
    windows = find_decode_moe_route_windows(events, families)
    for window in windows:
        stream = window["stream"]
        router_idx = window["router_idx"]
        end_idx = window["end_idx"]

        families[router_idx] = "MoE"
        for event_idx in range(router_idx + 1, end_idx + 1):
            event = events[event_idx]
            if event.get("stream") != stream:
                continue
            if families[event_idx] != "FP8 quant":
                families[event_idx] = "MoE"

        route_start_us = safe_float(events[router_idx].get("ts_us"), default=-1.0)
        route_end_event = events[end_idx]
        route_end_us = safe_float(route_end_event.get("ts_us"), default=-1.0) + safe_float(
            route_end_event.get("dur_us")
        )
        if route_start_us < 0.0 or route_end_us <= route_start_us:
            continue
        for event_idx, event in enumerate(events):
            if event.get("stream") == stream:
                continue
            event_start_us = safe_float(event.get("ts_us"), default=-1.0)
            event_end_us = event_start_us + safe_float(event.get("dur_us"))
            if event_start_us < route_end_us and event_end_us > route_start_us:
                # The other-stream GEMM/activation work overlapping the routed
                # branch is DeepSeek's shared-expert branch. AIC includes this
                # branch inside generation_moe_overlap via max(shared, routed).
                if families[event_idx] in {"GEMM/linear", "Activation"}:
                    families[event_idx] = "MoE"


def same_stream(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_stream = left.get("stream")
    right_stream = right.get("stream")
    return left_stream is None or right_stream is None or left_stream == right_stream


def decode_moe_overlap_metrics(
    events: list[dict[str, Any]],
    families: list[str],
    base_families: list[str],
) -> dict[str, float]:
    """Measure decode MoE with the same max(branch A, branch B) as AIC."""
    metrics: defaultdict[str, float] = defaultdict(float)
    windows = find_decode_moe_route_windows(events, base_families)
    for window in windows:
        stream = window["stream"]
        router_idx = window["router_idx"]
        topk_idx = window["topk_idx"]
        first_compute_idx = window["first_compute_idx"]
        last_compute_idx = window["last_compute_idx"]
        end_idx = window["end_idx"]
        route_raw_ms = 0.0
        route_aligned_ms = 0.0
        for event_idx in range(router_idx, end_idx + 1):
            event = events[event_idx]
            if event.get("stream") != stream:
                continue
            latency_ms = safe_float(event.get("dur_us")) / 1000.0
            route_aligned_ms += latency_ms
            if families[event_idx] != "FP8 quant":
                route_raw_ms += latency_ms

        def same_stream_latency(start_idx: int, stop_idx: int) -> float:
            return sum(
                safe_float(events[event_idx].get("dur_us")) / 1000.0
                for event_idx in range(start_idx, stop_idx)
                if events[event_idx].get("stream") == stream
            )

        metrics["route_router_ms"] += same_stream_latency(
            router_idx,
            router_idx + 1,
        )
        metrics["route_fake_logits_ms"] += same_stream_latency(
            router_idx + 1,
            topk_idx,
        )
        metrics["route_topk_ms"] += same_stream_latency(topk_idx, topk_idx + 1)
        if first_compute_idx is not None:
            for event_idx in range(topk_idx + 1, first_compute_idx):
                event = events[event_idx]
                if event.get("stream") != stream:
                    continue
                latency_ms = safe_float(event.get("dur_us")) / 1000.0
                lower = str(event.get("name", "")).lower()
                if families[event_idx] == "FP8 quant":
                    metrics["route_first_quant_ms"] += latency_ms
                elif (
                    "moe_align_block_size" in lower
                    or "count_and_sort_expert_tokens" in lower
                    or "devicescan" in lower
                ):
                    metrics["route_align_sort_ms"] += latency_ms
                else:
                    metrics["route_fake_id_mapping_ms"] += latency_ms
        if first_compute_idx is not None and last_compute_idx is not None:
            metrics["route_expert_compute_ms"] += same_stream_latency(
                first_compute_idx,
                last_compute_idx + 1,
            )
            metrics["route_combine_ms"] += same_stream_latency(
                last_compute_idx + 1,
                end_idx + 1,
            )

        route_start_us = safe_float(events[router_idx].get("ts_us"), default=-1.0)
        route_end_event = events[end_idx]
        route_end_us = safe_float(route_end_event.get("ts_us"), default=-1.0) + safe_float(
            route_end_event.get("dur_us")
        )
        shared_raw_ms = 0.0
        shared_aligned_ms = 0.0
        if route_start_us >= 0.0 and route_end_us > route_start_us:
            for event_idx, event in enumerate(events):
                if event.get("stream") == stream:
                    continue
                event_start_us = safe_float(event.get("ts_us"), default=-1.0)
                event_end_us = event_start_us + safe_float(event.get("dur_us"))
                if event_start_us >= route_end_us or event_end_us <= route_start_us:
                    continue
                latency_ms = safe_float(event.get("dur_us")) / 1000.0
                if families[event_idx] == "MoE":
                    shared_raw_ms += latency_ms
                    shared_aligned_ms += latency_ms
                    continue
                if families[event_idx] != "FP8 quant":
                    continue
                next_family = None
                for next_event, candidate_family in zip(
                    events[event_idx + 1 :],
                    families[event_idx + 1 :],
                ):
                    if not same_stream(event, next_event):
                        continue
                    if candidate_family in FP8_ATTRIBUTABLE_FAMILIES:
                        next_family = candidate_family
                        break
                if next_family == "MoE":
                    shared_aligned_ms += latency_ms

        metrics["route_raw_ms"] += route_raw_ms
        metrics["route_aligned_ms"] += route_aligned_ms
        metrics["shared_raw_ms"] += shared_raw_ms
        metrics["shared_aligned_ms"] += shared_aligned_ms
        metrics["summed_raw_ms"] += route_raw_ms + shared_raw_ms
        metrics["summed_aligned_ms"] += route_aligned_ms + shared_aligned_ms
        metrics["critical_raw_ms"] += max(route_raw_ms, shared_raw_ms)
        metrics["critical_aligned_ms"] += max(route_aligned_ms, shared_aligned_ms)
        metrics["overlap_credit_raw_ms"] += min(route_raw_ms, shared_raw_ms)
        metrics["overlap_credit_aligned_ms"] += min(
            route_aligned_ms,
            shared_aligned_ms,
        )
        metrics["window_count"] += 1
    return dict(metrics)


def is_sglang_mla_scan_barrier(
    event: dict[str, Any],
    *,
    include_norm: bool = True,
) -> bool:
    family = sglang_kernel_family(event["name"], event.get("launch_cpu_name"))
    if family == "Norm":
        return include_norm
    return family in {"Activation", "MoE", "Sampling/reduce"}


def assign_sglang_prefill_families(
    events: list[dict[str, Any]],
) -> tuple[list[str], list[str]]:
    """Move context MLA block GEMMs into MLA while keeping downscale separate."""
    base_families = [
        sglang_kernel_family(event["name"], event.get("launch_cpu_name"))
        for event in events
    ]
    families = list(base_families)

    for core_idx, core_event in enumerate(events):
        if not is_sglang_mla_attention_core(core_event):
            continue

        moved_prev = 0
        prev_idx = core_idx - 1
        while prev_idx >= 0 and moved_prev < 2:
            event = events[prev_idx]
            if same_stream(core_event, event) and is_sglang_mla_attention_core(event):
                break
            if same_stream(core_event, event) and is_sglang_mla_scan_barrier(
                event,
                include_norm=False,
            ):
                break
            if (
                same_stream(core_event, event)
                and is_sglang_generic_fp8_gemm(event)
                and base_families[prev_idx] == "GEMM/linear"
            ):
                families[prev_idx] = "MLA/attention"
                moved_prev += 1
            prev_idx -= 1

        next_idx = core_idx + 1
        while next_idx < len(events):
            event = events[next_idx]
            if same_stream(core_event, event) and is_sglang_mla_attention_core(event):
                break
            if same_stream(core_event, event) and is_sglang_mla_scan_barrier(event):
                break
            if (
                same_stream(core_event, event)
                and is_sglang_generic_fp8_gemm(event)
                and base_families[next_idx] == "GEMM/linear"
            ):
                families[next_idx] = "MLA/attention"
                break
            next_idx += 1

    return families, base_families


def assign_sglang_decode_families(
    events: list[dict[str, Any]],
) -> tuple[list[str], list[str]]:
    """Match the SGLang generation MLA module collector boundary.

    AIC models qkv_a/downscale separately before generation_mla_module. The
    collected module starts at q_b and also includes the pre-attention BMM,
    attention kernels, post-attention BMM, and output projection.
    """
    base_families = [
        sglang_kernel_family(event["name"], event.get("launch_cpu_name"))
        for event in events
    ]
    families = list(base_families)

    for core_idx, core_event in enumerate(events):
        if not is_sglang_mla_attention_core(core_event):
            continue

        prev_idx = core_idx - 1
        while prev_idx >= 0:
            event = events[prev_idx]
            if same_stream(core_event, event) and is_sglang_mla_attention_core(
                event
            ):
                break
            if same_stream(core_event, event) and is_sglang_mla_scan_barrier(
                event,
                include_norm=False,
            ):
                break
            if (
                same_stream(core_event, event)
                and is_sglang_generic_fp8_gemm(event)
                and base_families[prev_idx] == "GEMM/linear"
            ):
                # The nearest generic FP8 GEMM before attention is q_b. Move
                # it and intervening GEMM kernels (for example the q/k BMM)
                # into the module, but leave the earlier qkv_a/downscale GEMM
                # outside as generation_downscale_gemm.
                for module_idx in range(prev_idx, core_idx):
                    module_event = events[module_idx]
                    if (
                        same_stream(core_event, module_event)
                        and base_families[module_idx] == "GEMM/linear"
                    ):
                        families[module_idx] = "MLA/attention"
                break
            prev_idx -= 1

        post_gemm_indices: list[int] = []
        next_idx = core_idx + 1
        while next_idx < len(events):
            event = events[next_idx]
            if same_stream(core_event, event) and is_sglang_mla_attention_core(event):
                break
            if same_stream(core_event, event) and is_sglang_mla_scan_barrier(event):
                break
            if (
                same_stream(core_event, event)
                and base_families[next_idx] == "GEMM/linear"
            ):
                post_gemm_indices.append(next_idx)
            if (
                same_stream(core_event, event)
                and is_sglang_generic_fp8_gemm(event)
                and base_families[next_idx] == "GEMM/linear"
            ):
                # The first generic FP8 GEMM after attention is the output
                # projection. Include any intervening post-attention BMMs.
                for module_idx in post_gemm_indices:
                    families[module_idx] = "MLA/attention"
                break
            next_idx += 1

    reclassify_decode_moe_route_windows(events, families)

    return families, base_families


def assign_sglang_batch_families(
    events: list[dict[str, Any]],
    stage: str,
) -> tuple[list[str], list[str]]:
    if stage == "decode_avg_per_token":
        return assign_sglang_decode_families(events)
    return assign_sglang_prefill_families(events)


def attribute_fp8_quant(
    events: list[dict[str, Any]],
    families: list[str],
) -> tuple[dict[str, float], dict[str, int]]:
    attributed_ms: defaultdict[str, float] = defaultdict(float)
    attributed_count: defaultdict[str, int] = defaultdict(int)
    for event_idx, (event, family) in enumerate(zip(events, families)):
        if family != "FP8 quant":
            continue
        next_family = "Unattributed"
        for next_event, candidate_family in zip(
            events[event_idx + 1 :],
            families[event_idx + 1 :],
        ):
            if not same_stream(event, next_event):
                continue
            if candidate_family in FP8_ATTRIBUTABLE_FAMILIES:
                next_family = candidate_family
                break
        latency_ms = event["dur_us"] / 1000.0
        attributed_ms[next_family] += latency_ms
        attributed_count[next_family] += 1
    return dict(attributed_ms), dict(attributed_count)


def aic_aligned_sglang_family_ms(
    sglang_family: dict[str, float],
    fp8_attributed: dict[str, float],
) -> dict[str, float]:
    """Fold only confirmed AIC-modeled SGLang FP8 quant into families.

    Attribution to a downstream family is not enough to prove that AIC modeled
    the quant kernel. Keep unconfirmed or known-missing quant visible.
    """
    aligned: defaultdict[str, float] = defaultdict(float)
    for family, ms in sglang_family.items():
        if family == "FP8 quant":
            continue
        aligned[str(family)] += safe_float(ms)
    for family, ms in fp8_attributed.items():
        if family == "Unattributed":
            aligned["FP8 quant (unattributed)"] += safe_float(ms)
        elif family in FP8_AIC_MODELED_FAMILIES:
            aligned[str(family)] += safe_float(ms)
        else:
            aligned["FP8 quant (unmodeled)"] += safe_float(ms)
    raw_fp8 = safe_float(sglang_family.get("FP8 quant"))
    attributed_total = sum(safe_float(ms) for ms in fp8_attributed.values())
    residual_fp8 = raw_fp8 - attributed_total
    if residual_fp8 > 1e-9:
        aligned["FP8 quant (unattributed)"] += residual_fp8
    return dict(sorted(aligned.items()))


def split_fp8_quant_by_aic_model_status(
    fp8_attributed: dict[str, float],
    raw_fp8_ms: float,
) -> dict[str, Any]:
    modeled: defaultdict[str, float] = defaultdict(float)
    unmodeled: defaultdict[str, float] = defaultdict(float)
    unattributed = 0.0
    for family, ms in fp8_attributed.items():
        latency_ms = safe_float(ms)
        if family == "Unattributed":
            unattributed += latency_ms
        elif family in FP8_AIC_MODELED_FAMILIES:
            modeled[str(family)] += latency_ms
        else:
            unmodeled[str(family)] += latency_ms
    residual = safe_float(raw_fp8_ms) - sum(
        safe_float(ms) for ms in fp8_attributed.values()
    )
    if residual > 1e-9:
        unattributed += residual
    return {
        "modeled_ms": dict(sorted(modeled.items())),
        "unmodeled_ms": dict(sorted(unmodeled.items())),
        "unattributed_ms": unattributed,
    }


def aggregate_aic(rows: list[dict[str, Any]]) -> dict[str, Any]:
    stage_family_raw: dict[str, defaultdict[str, float]] = {
        stage: defaultdict(float) for stage in STAGE_ORDER
    }
    stage_op_raw: dict[str, defaultdict[str, float]] = {
        stage: defaultdict(float) for stage in STAGE_ORDER
    }
    stage_weights = {stage: 0 for stage in STAGE_ORDER}
    batch_counts = {stage: 0 for stage in STAGE_ORDER}

    for row in rows:
        stage = mode_to_stage(row.get("mode") or row.get("phase"))
        if stage is None:
            continue
        op_dict = row.get("scaled_op_latency_ms") or row.get("op_latency_ms") or {}
        if not isinstance(op_dict, dict):
            continue
        weight = stage_decode_weight(row) if stage == "decode_avg_per_token" else 1
        batch_counts[stage] += 1
        stage_weights[stage] += weight
        component_dict = (
            row.get("scaled_op_component_latency_ms")
            or row.get("op_component_latency_ms")
            or {}
        )
        for op_name, latency_ms in op_dict.items():
            op_name = str(op_name)
            op_latency_ms = safe_float(latency_ms)
            stage_op_raw[stage][op_name] += op_latency_ms * weight
            components = component_dict.get(op_name)
            component_total_ms = 0.0
            if isinstance(components, dict):
                for family, component_latency_ms in components.items():
                    value = safe_float(component_latency_ms)
                    component_total_ms += value
                    stage_family_raw[stage][str(family)] += value * weight
            residual_ms = op_latency_ms - component_total_ms
            if not isinstance(components, dict) or abs(residual_ms) > 1e-9:
                stage_family_raw[stage][aic_op_family(op_name)] += (
                    residual_ms * weight
                )

    stages: dict[str, dict[str, Any]] = {}
    for stage in STAGE_ORDER:
        divisor = stage_weights[stage] if stage == "decode_avg_per_token" else 1
        if divisor <= 0:
            divisor = 1
        family_ms = {
            family: value / divisor
            for family, value in stage_family_raw[stage].items()
        }
        op_ms = {
            op_name: value / divisor
            for op_name, value in stage_op_raw[stage].items()
        }
        stages[stage] = {
            "family_ms": dict(sorted(family_ms.items())),
            "op_ms": dict(sorted(op_ms.items())),
            "total_ms": sum(family_ms.values()),
            "batch_count": batch_counts[stage],
            "decode_weight": stage_weights[stage],
        }

    return {
        "row_count": len(rows),
        "stages": stages,
    }


def aggregate_sglang(
    profile_rows: list[dict[str, Any]],
    trace_data_cache: dict[Path, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if trace_data_cache is None:
        trace_data_cache = {}
    used_trace_files: set[Path] = set()
    stage_family_raw: dict[str, defaultdict[str, float]] = {
        stage: defaultdict(float) for stage in STAGE_ORDER
    }
    stage_kernel_raw: dict[str, defaultdict[str, float]] = {
        stage: defaultdict(float) for stage in STAGE_ORDER
    }
    stage_family_kernel_raw: dict[str, defaultdict[str, defaultdict[str, float]]] = {
        stage: defaultdict(lambda: defaultdict(float)) for stage in STAGE_ORDER
    }
    stage_kernel_family_raw: dict[str, defaultdict[str, defaultdict[str, float]]] = {
        stage: defaultdict(lambda: defaultdict(float)) for stage in STAGE_ORDER
    }
    reclassified_raw: dict[str, defaultdict[str, float]] = {
        stage: defaultdict(float) for stage in STAGE_ORDER
    }
    fp8_attr_raw: dict[str, defaultdict[str, float]] = {
        stage: defaultdict(float) for stage in STAGE_ORDER
    }
    fp8_attr_count_raw: dict[str, defaultdict[str, int]] = {
        stage: defaultdict(int) for stage in STAGE_ORDER
    }
    moe_overlap_raw: dict[str, defaultdict[str, float]] = {
        stage: defaultdict(float) for stage in STAGE_ORDER
    }
    stage_weights = {stage: 0 for stage in STAGE_ORDER}
    batch_counts = {stage: 0 for stage in STAGE_ORDER}
    collector_boundary_source_counts: dict[str, defaultdict[str, int]] = {
        stage: defaultdict(int) for stage in STAGE_ORDER
    }
    collector_boundary_added_kernel_count = {stage: 0 for stage in STAGE_ORDER}
    collector_boundary_added_kernel_ms = {stage: 0.0 for stage in STAGE_ORDER}
    assigned_kernel_count = 0

    for row in profile_rows:
        stage = mode_to_stage(row.get("mode"))
        if stage is None:
            continue
        trace_file_value = row.get("profile_trace_file")
        if not trace_file_value:
            continue
        trace_file = Path(str(trace_file_value)).expanduser()
        if not trace_file.exists():
            continue
        if trace_file not in trace_data_cache:
            trace_data_cache[trace_file] = trace_profile_data(trace_file)
        used_trace_files.add(trace_file)

        weight = stage_decode_weight(row) if stage == "decode_avg_per_token" else 1
        batch_counts[stage] += 1
        stage_weights[stage] += weight
        trace_data = trace_data_cache[trace_file]
        batch_events = indexed_profile_batch_kernel_events(trace_data, row)
        if batch_events is not None:
            collector_source = "cuda_launch_correlation"
        else:
            batch_events, collector_source = profile_batch_kernel_events(
                trace_data["kernels"], row, stage
            )
        collector_boundary_source_counts[stage][collector_source] += 1
        primary_start_us = safe_float(
            row.get("gpu_start_profile_us"), default=-1.0
        )
        primary_end_us = safe_float(row.get("gpu_end_profile_us"), default=-1.0)
        if primary_start_us >= 0.0 and primary_end_us > primary_start_us:
            added_events = [
                event
                for event in batch_events
                if not primary_start_us <= event["mid_us"] <= primary_end_us
            ]
            collector_boundary_added_kernel_count[stage] += len(added_events)
            collector_boundary_added_kernel_ms[stage] += (
                sum(safe_float(event.get("dur_us")) for event in added_events)
                / 1000.0
                * weight
            )
        families, base_families = assign_sglang_batch_families(batch_events, stage)
        if stage == "decode_avg_per_token":
            overlap_metrics = decode_moe_overlap_metrics(
                batch_events,
                families,
                base_families,
            )
            for metric, value in overlap_metrics.items():
                if metric == "window_count":
                    moe_overlap_raw[stage][metric] += value
                else:
                    moe_overlap_raw[stage][metric] += value * weight
        fp8_attr_ms, fp8_attr_count = attribute_fp8_quant(batch_events, families)
        for family, latency_ms in fp8_attr_ms.items():
            fp8_attr_raw[stage][family] += latency_ms * weight
        for family, count in fp8_attr_count.items():
            fp8_attr_count_raw[stage][family] += count
        for event, family, base_family in zip(batch_events, families, base_families):
            latency_ms = event["dur_us"] / 1000.0
            weighted_latency_ms = latency_ms * weight
            kernel_name = event["name"]
            stage_family_raw[stage][family] += weighted_latency_ms
            stage_kernel_raw[stage][kernel_name] += weighted_latency_ms
            stage_family_kernel_raw[stage][family][kernel_name] += weighted_latency_ms
            stage_kernel_family_raw[stage][kernel_name][family] += weighted_latency_ms
            if family != base_family:
                reclassified_raw[stage][f"{base_family}->{family}"] += (
                    weighted_latency_ms
                )
            assigned_kernel_count += 1

    stages: dict[str, dict[str, Any]] = {}
    for stage in STAGE_ORDER:
        divisor = stage_weights[stage] if stage == "decode_avg_per_token" else 1
        if divisor <= 0:
            divisor = 1
        family_ms = {
            family: value / divisor
            for family, value in stage_family_raw[stage].items()
        }
        kernel_ms = {
            kernel_name: value / divisor
            for kernel_name, value in stage_kernel_raw[stage].items()
        }
        kernel_family = {
            kernel_name: max(family_ms.items(), key=lambda kv: kv[1])[0]
            for kernel_name, family_ms in stage_kernel_family_raw[stage].items()
            if family_ms
        }
        reclassified_ms = {
            transition: value / divisor
            for transition, value in reclassified_raw[stage].items()
        }
        fp8_attr_ms = {
            family: value / divisor
            for family, value in fp8_attr_raw[stage].items()
        }
        fp8_model_status = split_fp8_quant_by_aic_model_status(
            fp8_attr_ms,
            safe_float(family_ms.get("FP8 quant")),
        )
        fp8_attr_count = dict(fp8_attr_count_raw[stage])
        moe_overlap = {
            metric: (
                value
                if metric == "window_count"
                else value / divisor
            )
            for metric, value in moe_overlap_raw[stage].items()
        }
        family_kernel_ms = {
            family: {
                kernel_name: value / divisor
                for kernel_name, value in kernel_values.items()
            }
            for family, kernel_values in stage_family_kernel_raw[stage].items()
        }
        aligned_family_ms = aic_aligned_sglang_family_ms(
            family_ms,
            fp8_attr_ms,
        )
        if safe_float(moe_overlap.get("critical_aligned_ms")) > 0.0:
            aligned_family_ms["MoE"] = safe_float(
                moe_overlap.get("critical_aligned_ms")
            )
        stages[stage] = {
            "family_ms": dict(sorted(family_ms.items())),
            "aic_aligned_family_ms": dict(sorted(aligned_family_ms.items())),
            "aic_aligned_total_ms": sum(aligned_family_ms.values()),
            "decode_moe_overlap": dict(sorted(moe_overlap.items())),
            "fp8_quant_attributed_ms": dict(sorted(fp8_attr_ms.items())),
            "fp8_quant_attributed_count": dict(sorted(fp8_attr_count.items())),
            "fp8_quant_aic_model_status": fp8_model_status,
            "kernel_ms": dict(sorted(kernel_ms.items())),
            "family_kernel_ms": {
                family: dict(sorted(kernel_values.items()))
                for family, kernel_values in sorted(family_kernel_ms.items())
            },
            "kernel_family": dict(sorted(kernel_family.items())),
            "reclassified_ms": dict(sorted(reclassified_ms.items())),
            "total_ms": sum(family_ms.values()),
            "batch_count": batch_counts[stage],
            "decode_weight": stage_weights[stage],
            "collector_boundary_source_counts": dict(
                sorted(collector_boundary_source_counts[stage].items())
            ),
            "collector_boundary_added_kernel_count": (
                collector_boundary_added_kernel_count[stage]
            ),
            "collector_boundary_added_kernel_ms": (
                collector_boundary_added_kernel_ms[stage] / divisor
            ),
        }

    return {
        "profile_batch_count": len(profile_rows),
        "assigned_kernel_count": assigned_kernel_count,
        "trace_files": sorted(str(path) for path in used_trace_files),
        "stages": stages,
    }


def apply_rank_critical_path_attribution(
    sglang: dict[str, Any],
    rank_collective_skew: dict[str, Any],
) -> None:
    """Make the main AIC-aligned view causal across rank synchronization.

    The raw profiler view remains unchanged.  For each paired collective, the
    main view replaces the selected rank's kernel duration with the interval
    from last arrival to last completion.  Removed rendezvous wait is assigned
    to the preceding MoE critical path, or to an explicit non-MoE arrival-wait
    family when no MoE work precedes that collective.
    """

    rank_stages = rank_collective_skew.get("stages") or {}
    for stage in STAGE_ORDER:
        sglang_stage = (sglang.get("stages") or {}).get(stage) or {}
        aligned = dict(sglang_stage.get("aic_aligned_family_ms") or {})
        sglang_stage["raw_aic_aligned_family_ms"] = dict(sorted(aligned.items()))
        attribution = dict(rank_stages.get(stage) or {})
        if safe_int(attribution.get("collective_count")) <= 0:
            sglang_stage["critical_path_attribution"] = attribution
            continue

        communication_delta_ms = safe_float(
            attribution.get("communication_delta_ms")
        )
        aligned["Communication/reduce"] = max(
            safe_float(aligned.get("Communication/reduce"))
            + communication_delta_ms,
            0.0,
        )
        moe_wait_ms = safe_float(attribution.get("moe_attributed_wait_ms"))
        if moe_wait_ms > 0.0:
            aligned["MoE"] = safe_float(aligned.get("MoE")) + moe_wait_ms
        non_moe_wait_ms = safe_float(
            attribution.get("non_moe_arrival_wait_ms")
        )
        if non_moe_wait_ms > 0.0:
            aligned["Rank arrival wait (non-MoE)"] = (
                safe_float(aligned.get("Rank arrival wait (non-MoE)"))
                + non_moe_wait_ms
            )
        attribution["raw_aic_aligned_total_ms"] = sum(
            safe_float(value)
            for value in sglang_stage["raw_aic_aligned_family_ms"].values()
        )
        attribution["critical_path_aic_aligned_total_ms"] = sum(
            safe_float(value) for value in aligned.values()
        )
        attribution["view_contract"] = (
            "per_collective_last_arrival_causal_attribution"
        )
        sglang_stage["critical_path_attribution"] = attribution
        sglang_stage["aic_aligned_family_ms"] = dict(sorted(aligned.items()))
        sglang_stage["aic_aligned_total_ms"] = sum(aligned.values())

    sglang["aic_aligned_view"] = (
        "per_collective_last_arrival_causal_critical_path"
    )


def fp8_attributed_family_comparison(
    sglang_family: dict[str, float],
    aic_family: dict[str, float],
    fp8_attributed: dict[str, float],
) -> list[dict[str, Any]]:
    rows = []
    aligned_family = aic_aligned_sglang_family_ms(sglang_family, fp8_attributed)
    families = ordered_families(sglang_family, aic_family, aligned_family)
    for family in families:
        if family == "FP8 quant":
            continue
        sglang_ms = safe_float(sglang_family.get(family))
        attributed_ms = (
            safe_float(fp8_attributed.get(family))
            if family in FP8_AIC_MODELED_FAMILIES
            else 0.0
        )
        adjusted_sglang_ms = safe_float(aligned_family.get(family))
        aic_ms = safe_float(aic_family.get(family))
        rows.append(
            {
                "family": family,
                "sglang_ms": sglang_ms,
                "fp8_attributed_ms": attributed_ms,
                "sglang_with_attributed_fp8_ms": adjusted_sglang_ms,
                "aic_ms": aic_ms,
                "sglang_with_attributed_fp8_minus_aic_ms": adjusted_sglang_ms
                - aic_ms,
            }
        )
    return rows


def aggregate_prefill_diagnostics(
    *,
    profile_rows: list[dict[str, Any]],
    aic_rows: list[dict[str, Any]],
    trace_data_cache: dict[Path, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build prefill-only split views that help explain AIC/SGLang deltas."""
    if trace_data_cache is None:
        trace_data_cache = {}

    sglang_by_prefix: dict[str, dict[str, Any]] = {}
    for row in profile_rows:
        if mode_to_stage(row.get("mode")) != "prefill_sum":
            continue
        trace_file_value = row.get("profile_trace_file")
        if not trace_file_value:
            continue
        trace_file = Path(str(trace_file_value)).expanduser()
        if not trace_file.exists():
            continue
        if trace_file not in trace_data_cache:
            trace_data_cache[trace_file] = trace_profile_data(trace_file)

        prefix = request_prefix(row)
        prefix_key = "unknown" if prefix is None else str(prefix)
        entry = sglang_by_prefix.setdefault(
            prefix_key,
            {
                "batch_count": 0,
                "family_ms": defaultdict(float),
                "kernel_ms": defaultdict(float),
                "fp8_quant_attributed_ms": defaultdict(float),
                "fp8_quant_attributed_count": defaultdict(int),
            },
        )
        entry["batch_count"] += 1

        trace_data = trace_data_cache[trace_file]
        batch_events = indexed_profile_batch_kernel_events(trace_data, row)
        if batch_events is None:
            batch_events, _collector_source = profile_batch_kernel_events(
                trace_data["kernels"], row, "prefill_sum"
            )
        families, _base_families = assign_sglang_batch_families(
            batch_events,
            "prefill_sum",
        )
        for event, family in zip(batch_events, families):
            latency_ms = event["dur_us"] / 1000.0
            entry["family_ms"][family] += latency_ms
            entry["kernel_ms"][event["name"]] += latency_ms

        fp8_attr_ms, fp8_attr_count = attribute_fp8_quant(batch_events, families)
        for next_family, latency_ms in fp8_attr_ms.items():
            entry["fp8_quant_attributed_ms"][next_family] += latency_ms
        for next_family, count in fp8_attr_count.items():
            entry["fp8_quant_attributed_count"][next_family] += count

    aic_by_prefix: dict[str, dict[str, Any]] = {}
    for row in aic_rows:
        if mode_to_stage(row.get("mode") or row.get("phase")) != "prefill_sum":
            continue
        runtime_config = row.get("runtime_config") or {}
        prefix = runtime_config.get("prefix")
        prefix_key = "unknown" if prefix is None else str(safe_int(prefix, default=0))
        entry = aic_by_prefix.setdefault(
            prefix_key,
            {
                "batch_count": 0,
                "family_ms": defaultdict(float),
                "op_ms": defaultdict(float),
            },
        )
        entry["batch_count"] += 1
        op_dict = row.get("scaled_op_latency_ms") or {}
        component_dict = row.get("scaled_op_component_latency_ms") or {}
        for op_name, latency_ms in op_dict.items():
            op_name = str(op_name)
            op_latency_ms = safe_float(latency_ms)
            entry["op_ms"][op_name] += op_latency_ms
            components = component_dict.get(op_name)
            component_total_ms = 0.0
            if isinstance(components, dict):
                for family, component_latency_ms in components.items():
                    value = safe_float(component_latency_ms)
                    component_total_ms += value
                    entry["family_ms"][str(family)] += value
            residual_ms = op_latency_ms - component_total_ms
            if not isinstance(components, dict) or abs(residual_ms) > 1e-9:
                entry["family_ms"][aic_op_family(op_name)] += residual_ms

    prefix_rows: list[dict[str, Any]] = []
    for prefix_key in sorted(
        set(sglang_by_prefix).union(aic_by_prefix),
        key=lambda value: (value == "unknown", safe_int(value, default=0)),
    ):
        s_entry = sglang_by_prefix.get(prefix_key) or {}
        a_entry = aic_by_prefix.get(prefix_key) or {}
        s_family = {
            str(family): safe_float(ms)
            for family, ms in (s_entry.get("family_ms") or {}).items()
        }
        a_family = {
            str(family): safe_float(ms)
            for family, ms in (a_entry.get("family_ms") or {}).items()
        }
        fp8_attr = {
            str(family): safe_float(ms)
            for family, ms in (
                s_entry.get("fp8_quant_attributed_ms") or {}
            ).items()
        }
        s_aligned_family = aic_aligned_sglang_family_ms(s_family, fp8_attr)
        s_total = sum(s_family.values())
        a_total = sum(a_family.values())
        s_without_fp8 = s_total - safe_float(s_family.get("FP8 quant"))
        fp8_model_status = split_fp8_quant_by_aic_model_status(
            fp8_attr,
            safe_float(s_family.get("FP8 quant")),
        )
        prefix_rows.append(
            {
                "prefix": prefix_key,
                "sglang_batch_count": safe_int(s_entry.get("batch_count")),
                "aic_batch_count": safe_int(a_entry.get("batch_count")),
                "sglang_total_ms": s_total,
                "aic_total_ms": a_total,
                "sglang_minus_aic_ms": s_total - a_total,
                "sglang_minus_aic_per_batch_ms": (
                    (s_total - a_total) / safe_int(s_entry.get("batch_count"))
                    if safe_int(s_entry.get("batch_count")) > 0
                    else 0.0
                ),
                "sglang_without_fp8_quant_ms": s_without_fp8,
                "sglang_without_fp8_minus_aic_ms": s_without_fp8 - a_total,
                "family_comparison": [
                    {
                        "family": family,
                        "sglang_ms": safe_float(s_family.get(family)),
                        "aic_ms": safe_float(a_family.get(family)),
                        "sglang_minus_aic_ms": safe_float(s_family.get(family))
                        - safe_float(a_family.get(family)),
                    }
                    for family in ordered_families(s_family, a_family)
                ],
                "aic_aligned_family_ms": s_aligned_family,
                "fp8_quant_aic_model_status": fp8_model_status,
                "aic_aligned_family_comparison": [
                    {
                        "family": family,
                        "sglang_ms": safe_float(s_aligned_family.get(family)),
                        "aic_ms": safe_float(a_family.get(family)),
                        "sglang_minus_aic_ms": safe_float(
                            s_aligned_family.get(family)
                        )
                        - safe_float(a_family.get(family)),
                    }
                    for family in ordered_families(s_aligned_family, a_family)
                ],
                "sglang_fp8_quant_attributed_ms": dict(
                    sorted(fp8_attr.items())
                ),
                "sglang_fp8_quant_attributed_count": dict(
                    sorted(
                        {
                            str(family): safe_int(count)
                            for family, count in (
                                s_entry.get("fp8_quant_attributed_count") or {}
                            ).items()
                        }.items()
                    )
                ),
                "family_with_fp8_attributed_comparison": (
                    fp8_attributed_family_comparison(
                        s_family,
                        a_family,
                        {
                            str(family): safe_float(ms)
                            for family, ms in (
                                s_entry.get("fp8_quant_attributed_ms") or {}
                            ).items()
                        },
                    )
                ),
                "top_sglang_kernels": [
                    {"kernel": name, "ms": ms}
                    for name, ms in top_items(
                        {
                            str(name): safe_float(ms)
                            for name, ms in (s_entry.get("kernel_ms") or {}).items()
                        },
                        limit=10,
                    )
                ],
                "top_aic_ops": [
                    {"op": name, "ms": ms, "family": aic_op_family(name)}
                    for name, ms in top_items(
                        {
                            str(name): safe_float(ms)
                            for name, ms in (a_entry.get("op_ms") or {}).items()
                        },
                        limit=10,
                    )
                ],
            }
        )

    total_sglang_family: defaultdict[str, float] = defaultdict(float)
    total_aic_family: defaultdict[str, float] = defaultdict(float)
    total_fp8_attr: defaultdict[str, float] = defaultdict(float)
    for prefix_key, entry in sglang_by_prefix.items():
        del prefix_key
        for family, ms in (entry.get("family_ms") or {}).items():
            total_sglang_family[str(family)] += safe_float(ms)
        for family, ms in (entry.get("fp8_quant_attributed_ms") or {}).items():
            total_fp8_attr[str(family)] += safe_float(ms)
    for prefix_key, entry in aic_by_prefix.items():
        del prefix_key
        for family, ms in (entry.get("family_ms") or {}).items():
            total_aic_family[str(family)] += safe_float(ms)

    s_total = sum(total_sglang_family.values())
    a_total = sum(total_aic_family.values())
    s_without_fp8 = s_total - safe_float(total_sglang_family.get("FP8 quant"))
    total_sglang_family_dict = dict(total_sglang_family)
    total_aic_family_dict = dict(total_aic_family)
    total_fp8_attr_dict = dict(total_fp8_attr)
    total_sglang_aligned_family_dict = aic_aligned_sglang_family_ms(
        total_sglang_family_dict,
        total_fp8_attr_dict,
    )
    total_fp8_model_status = split_fp8_quant_by_aic_model_status(
        total_fp8_attr_dict,
        safe_float(total_sglang_family.get("FP8 quant")),
    )
    return {
        "prefix_rows": prefix_rows,
        "summary": {
            "sglang_total_ms": s_total,
            "aic_total_ms": a_total,
            "sglang_minus_aic_ms": s_total - a_total,
            "sglang_without_fp8_quant_ms": s_without_fp8,
            "sglang_without_fp8_minus_aic_ms": s_without_fp8 - a_total,
            "sglang_fp8_quant_ms": safe_float(
                total_sglang_family.get("FP8 quant")
            ),
            "sglang_fp8_quant_attributed_ms": dict(
                sorted(total_fp8_attr_dict.items())
            ),
            "sglang_fp8_quant_aic_model_status": total_fp8_model_status,
            "aic_aligned_family_ms": total_sglang_aligned_family_dict,
            "aic_aligned_family_comparison": [
                {
                    "family": family,
                    "sglang_ms": safe_float(
                        total_sglang_aligned_family_dict.get(family)
                    ),
                    "aic_ms": safe_float(total_aic_family_dict.get(family)),
                    "sglang_minus_aic_ms": safe_float(
                        total_sglang_aligned_family_dict.get(family)
                    )
                    - safe_float(total_aic_family_dict.get(family)),
                }
                for family in ordered_families(
                    total_sglang_aligned_family_dict,
                    total_aic_family_dict,
                )
            ],
            "family_with_fp8_attributed_comparison": (
                fp8_attributed_family_comparison(
                    total_sglang_family_dict,
                    total_aic_family_dict,
                    total_fp8_attr_dict,
                )
            ),
        },
    }


def family_comparison(
    aic: dict[str, Any],
    sglang: dict[str, Any],
    *,
    sglang_family_key: str = "family_ms",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for stage in STAGE_ORDER:
        aic_family = ((aic.get("stages") or {}).get(stage) or {}).get("family_ms") or {}
        sglang_stage = ((sglang.get("stages") or {}).get(stage) or {})
        sglang_family = sglang_stage.get(sglang_family_key) or {}
        for family in ordered_families(aic_family, sglang_family):
            aic_ms = safe_float(aic_family.get(family))
            sglang_ms = safe_float(sglang_family.get(family))
            rows.append(
                {
                    "stage": stage,
                    "family": family,
                    "sglang_ms": sglang_ms,
                    "aic_ms": aic_ms,
                    "sglang_minus_aic_ms": sglang_ms - aic_ms,
                    "aic_over_sglang": None if sglang_ms == 0 else aic_ms / sglang_ms,
                }
            )
    return rows


def top_items(items: dict[str, float], limit: int = 12) -> list[tuple[str, float]]:
    return sorted(items.items(), key=lambda kv: kv[1], reverse=True)[:limit]


def short_name(value: str, limit: int = 150) -> str:
    if len(value) <= limit:
        return value
    return value[: limit - 3] + "..."


def fmt_ms(value: Any) -> str:
    return f"{safe_float(value):.3f}"


def fmt_ratio(value: Any) -> str:
    if value is None:
        return ""
    return f"{safe_float(value):.3f}"


def write_markdown(
    out_path: Path,
    *,
    payload: dict[str, Any],
    png_name: str | None,
    stacked_png_name: str | None,
    rank_skew_png_name: str | None,
) -> None:
    lines = [
        "# AIC vs SGLang Op Breakdown",
        "",
        "SGLang side groups only torch profile CUDA events with `cat=kernel`. "
        "Kernels are assigned to profiler batches by the CUDA runtime launch "
        "correlation whose launch timestamp falls inside the batch CPU range. "
        "This captures the complete multi-stream CUDA Graph boundary, including "
        "output/logits and sampling tails after the routed-MoE stream ends. "
        "Older traces without launch correlation fall back to a stage-aware GPU "
        "window; decode uses the envelope of meaningful compute streams rather "
        "than only the stream with the largest summed kernel duration. "
        "DeepSeek MLA projection GEMMs, including generic CUTLASS and DeepGEMM "
        "FP8 kernels, are reclassified with stage-aware rules: prefill follows "
        "AIC `context_mla_block` boundaries, while decode keeps "
        "`generation_downscale_gemm` in `GEMM/linear` and groups q_b, "
        "pre/post-attention BMMs, attention kernels, and the output projection "
        "into `generation_mla_module`. Decode "
        "DeepSeek routed-MoE windows are also stream-aware: fake-routing "
        "randomization, TopK/ID mapping, align/sort, internal activation, and "
        "combine kernels, router GEMM, and the overlapping shared-expert branch "
        "are grouped into `MoE` to match `generation_moe_overlap`. "
        "For decode MoE, the aligned comparison uses the critical path "
        "`sum(max(routed, shared))` rather than summing both CUDA streams, "
        "matching AIC `OverlapOp`. "
        "The main comparison and plots use a conservative AIC-aligned SGLang "
        "critical-path view. The same collective is paired across all retained "
        "ranks; communication is measured from the last rank arrival to the last "
        "rank completion. Rendezvous wait embedded in the selected rank's "
        "collective kernel is moved to the preceding MoE family when that interval "
        "contains MoE work, matching AIC's highest-load-rank MoE contract. Other "
        "arrival wait stays explicit as `Rank arrival wait (non-MoE)`. Raw rank-local "
        "kernel totals remain in the diagnostics below. Raw SGLang FP8 quant "
        "kernels are preserved in diagnostics; only "
        "quant that is confirmed to be included in the corresponding AIC "
        "collector/model boundary is folded into the compute family. "
        "Unconfirmed or known-missing quant remains explicit as "
        "`FP8 quant (unmodeled)` or `FP8 quant (unattributed)`. "
        "AIC side uses `hisim_aic/aic_op_breakdown.jsonl` captured during replay, "
        "so this report does not recompute old runs with current AIC code.",
        "",
    ]
    if png_name:
        lines.extend([f"![op breakdown]({png_name})", ""])
    if stacked_png_name:
        lines.extend(
            [
                "## Stacked Total Comparison",
                "",
                f"![stacked op breakdown]({stacked_png_name})",
                "",
            ]
        )

    rank_skew = payload.get("rank_collective_skew") or {}
    if rank_skew.get("available"):
        summary = rank_skew.get("summary") or {}
        lines.extend(
            [
                "## Per-Rank Collective Arrival Skew",
                "",
                "This view aligns the same prefill or decode `hisim_batch_forward` "
                "range across all retained rank traces. NCCL, SGLang custom, and "
                "FlashInfer collective kernel duration can include waiting for a "
                "late rank, so the "
                "diagnostic separates collective start spread (arrival skew), "
                "collective end spread (post-collective convergence), and the "
                "interval between adjacent collectives. `GPU-uncovered gap` is "
                "the wall interval minus the union of non-collective GPU kernel "
                "occupancy; it is a host-launch/stream-idle proxy, not a direct "
                "OS off-CPU measurement.",
                "",
            ]
        )
        if rank_skew_png_name:
            lines.extend(
                [
                    f"![per-rank collective skew]({rank_skew_png_name})",
                    "",
                ]
            )
        lines.extend(
            [
                "| Metric | Value |",
                "|---|---:|",
                f"| Profile batches | {safe_int(rank_skew.get('batch_count'))} |",
                f"| Ranks | {safe_int(rank_skew.get('rank_count'))} |",
                f"| Matched collectives | {safe_int(summary.get('collective_count'))} |",
                f"| Collective kind mismatches | {safe_int(summary.get('collective_kind_mismatch_count'))} |",
                f"| Dominant late rank | `{summary.get('dominant_late_rank_label')}` |",
                f"| Dominant late fraction | {safe_float(summary.get('dominant_late_fraction')):.1%} |",
                f"| Mean arrival skew | {fmt_ms(summary.get('mean_arrival_skew_ms'))} ms |",
                f"| Max arrival skew | {fmt_ms(summary.get('max_arrival_skew_ms'))} ms |",
                f"| Mean collective end spread | {fmt_ms(summary.get('mean_end_spread_ms'))} ms |",
                f"| Max GPU-uncovered interval gap | {fmt_ms(summary.get('max_gpu_uncovered_gap_ms'))} ms |",
                "",
                "A repeated dominant late rank together with a much smaller end "
                "spread means the devices reconverge at each collective, while "
                "the skew is generated again in later local execution/launch "
                "intervals. Similar kernel sums but different GPU-uncovered gaps "
                "argue against per-rank GPU compute load as the primary cause.",
                "",
                "### Per-Rank Batch Range",
                "",
                "| Batch | Rank | CPU range ms | GPU busy span ms | GPU kernel sum incl. collective ms | Assignment |",
                "|---:|---|---:|---:|---:|---|",
            ]
        )
        for item in rank_skew.get("rank_summary") or []:
            lines.append(
                f"| {safe_int(item.get('batch_index'))} | `{item.get('rank_label')}` | "
                f"{fmt_ms(item.get('cpu_duration_ms'))} | "
                f"{fmt_ms(item.get('gpu_busy_span_ms'))} | "
                f"{fmt_ms(item.get('gpu_kernel_total_ms'))} | "
                f"`{item.get('assignment_source')}` |"
            )
        lines.append("")

        top_collectives = sorted(
            rank_skew.get("collectives") or [],
            key=lambda item: safe_float(item.get("arrival_skew_ms")),
            reverse=True,
        )[:10]
        if top_collectives:
            lines.extend(
                [
                    "### Largest Collective Arrival Skews",
                    "",
                    "| Stage | Batch | Collective | Kind | Late rank | Arrival skew ms | Critical communication ms | Selected wait ms | Wait family |",
                    "|---|---:|---:|---|---|---:|---:|---:|---|",
                ]
            )
            for item in top_collectives:
                lines.append(
                    f"| `{item.get('stage')}` | {safe_int(item.get('batch_index'))} | "
                    f"{safe_int(item.get('collective_index'))} | "
                    f"`{item.get('collective_kind')}` | "
                    f"`{item.get('late_rank_label')}` | "
                    f"{fmt_ms(item.get('arrival_skew_ms'))} | "
                    f"{fmt_ms(item.get('critical_communication_ms'))} | "
                    f"{fmt_ms(item.get('selected_wait_ms'))} | "
                    f"{item.get('arrival_wait_family')} |"
                )
            lines.append("")

        top_intervals = sorted(
            rank_skew.get("intervals") or [],
            key=lambda item: safe_float(item.get("max_gpu_uncovered_gap_ms")),
            reverse=True,
        )[:10]
        if top_intervals:
            lines.extend(
                [
                    "### Largest Between-Collective GPU-Uncovered Gaps",
                    "",
                    "| Batch | Interval | Rank | Wall gap ms | Kernel sum ms | GPU busy union ms | GPU-uncovered ms |",
                    "|---:|---|---|---:|---:|---:|---:|",
                ]
            )
            for item in top_intervals:
                rank_item = next(
                    (
                        rank_row
                        for rank_row in item.get("ranks") or []
                        if rank_row.get("rank_key")
                        == item.get("max_gap_rank_key")
                    ),
                    {},
                )
                lines.append(
                    f"| {safe_int(item.get('batch_index'))} | "
                    f"AR{safe_int(item.get('from_collective_index'))}→"
                    f"AR{safe_int(item.get('to_collective_index'))} | "
                    f"`{item.get('max_gap_rank_label')}` | "
                    f"{fmt_ms(rank_item.get('wall_gap_ms'))} | "
                    f"{fmt_ms(rank_item.get('kernel_sum_ms'))} | "
                    f"{fmt_ms(rank_item.get('gpu_busy_ms'))} | "
                    f"{fmt_ms(rank_item.get('gpu_uncovered_gap_ms'))} |"
                )
            lines.append("")

    aic = payload["aic"]
    sglang = payload["sglang"]
    lines.extend(
        [
            "## Totals",
            "| Metric | ms | batches | decode_weight |",
            "|---|---:|---:|---:|",
        ]
    )
    for stage in STAGE_ORDER:
        label = "prefill_sum" if stage == "prefill_sum" else "decode_avg_per_token"
        s_stage = sglang["stages"].get(stage, {})
        a_stage = aic["stages"].get(stage, {})
        lines.append(
            f"| `sglang_{label}` | {fmt_ms(s_stage.get('total_ms'))} | "
            f"{safe_int(s_stage.get('batch_count'))} | {safe_int(s_stage.get('decode_weight'))} |"
        )
        lines.append(
            f"| `aic_{label}` | {fmt_ms(a_stage.get('total_ms'))} | "
            f"{safe_int(a_stage.get('batch_count'))} | {safe_int(a_stage.get('decode_weight'))} |"
        )
    lines.append("")

    lines.extend(
        [
            "## Collector Boundary Diagnostics",
            "",
            "`Added kernels` are kernels assigned to the batch by CUDA launch "
            "correlation (or the multi-stream fallback) whose midpoint lies "
            "outside the legacy primary-stream window.",
            "",
            "| Stage | Boundary sources | Added kernels | Added kernel ms |",
            "|---|---|---:|---:|",
        ]
    )
    for stage in STAGE_ORDER:
        s_stage = sglang["stages"].get(stage, {})
        sources = s_stage.get("collector_boundary_source_counts") or {}
        source_text = ", ".join(
            f"`{source}`={safe_int(count)}"
            for source, count in sorted(sources.items())
        ) or "N/A"
        lines.append(
            f"| `{stage}` | {source_text} | "
            f"{safe_int(s_stage.get('collector_boundary_added_kernel_count'))} | "
            f"{fmt_ms(s_stage.get('collector_boundary_added_kernel_ms'))} |"
        )
    lines.append("")

    lines.extend(
        [
            "## Critical-Path Collective Attribution",
            "",
            "The two main PNGs use these adjusted SGLang values. `Selected kernel` "
            "is the raw collective time on the batch-level selected rank. "
            "`Critical communication` starts at the last rank arrival and ends "
            "at the last rank completion. The removed rendezvous wait is moved "
            "to its causal family without changing the total when the selected "
            "kernel already spans the full barrier.",
            "",
            "| Stage | Collectives | Selected kernel ms | Critical communication ms | Reclassified wait ms | To MoE ms | To non-MoE wait ms |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for stage in STAGE_ORDER:
        attribution = (
            (sglang.get("stages") or {})
            .get(stage, {})
            .get("critical_path_attribution", {})
        )
        lines.append(
            f"| `{stage}` | {safe_int(attribution.get('collective_count'))} | "
            f"{fmt_ms(attribution.get('selected_collective_kernel_ms'))} | "
            f"{fmt_ms(attribution.get('critical_communication_ms'))} | "
            f"{fmt_ms(attribution.get('arrival_wait_reclassified_ms'))} | "
            f"{fmt_ms(attribution.get('moe_attributed_wait_ms'))} | "
            f"{fmt_ms(attribution.get('non_moe_arrival_wait_ms'))} |"
        )
    lines.append("")

    lines.extend(
        [
            "## AIC-Aligned Family Comparison",
            "| Stage | Family | SGLang aligned ms | AIC ms | SGLang - AIC ms | AIC/SGLang |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in payload["family_comparison"]:
        lines.append(
            f"| `{row['stage']}` | {row['family']} | {fmt_ms(row['sglang_ms'])} | "
            f"{fmt_ms(row['aic_ms'])} | {fmt_ms(row['sglang_minus_aic_ms'])} | "
            f"{fmt_ratio(row['aic_over_sglang'])} |"
        )
    lines.append("")

    decode_moe_overlap = (
        (sglang.get("stages") or {})
        .get("decode_avg_per_token", {})
        .get("decode_moe_overlap", {})
    )
    if safe_float(decode_moe_overlap.get("critical_aligned_ms")) > 0.0:
        aic_decode_moe_ms = safe_float(
            ((aic.get("stages") or {}).get("decode_avg_per_token") or {})
            .get("family_ms", {})
            .get("MoE")
        )
        lines.extend(
            [
                "## Decode MoE Overlap Diagnostics",
                "",
                "SGLang raw kernel sums count both CUDA streams. The aligned MoE "
                "value below applies the same routed/shared critical-path rule as "
                "AIC `generation_moe_overlap`.",
                "",
                "| Metric | ms/token |",
                "|---|---:|",
                f"| Routed branch | {fmt_ms(decode_moe_overlap.get('route_aligned_ms'))} |",
                f"| Shared-expert branch | {fmt_ms(decode_moe_overlap.get('shared_aligned_ms'))} |",
                f"| Kernel sum before overlap | {fmt_ms(decode_moe_overlap.get('summed_aligned_ms'))} |",
                f"| Overlap credit | {fmt_ms(decode_moe_overlap.get('overlap_credit_aligned_ms'))} |",
                f"| SGLang critical path | {fmt_ms(decode_moe_overlap.get('critical_aligned_ms'))} |",
                f"| AIC `generation_moe_overlap` | {fmt_ms(aic_decode_moe_ms)} |",
                f"| SGLang critical - AIC | {fmt_ms(safe_float(decode_moe_overlap.get('critical_aligned_ms')) - aic_decode_moe_ms)} |",
                "",
                "### Routed Branch Components",
                "",
                "| Component | ms/token |",
                "|---|---:|",
                f"| Router GEMM | {fmt_ms(decode_moe_overlap.get('route_router_ms'))} |",
                f"| Fake router-logit randomization | {fmt_ms(decode_moe_overlap.get('route_fake_logits_ms'))} |",
                f"| DeepSeek TopK | {fmt_ms(decode_moe_overlap.get('route_topk_ms'))} |",
                f"| Fake balanced-ID / physical mapping | {fmt_ms(decode_moe_overlap.get('route_fake_id_mapping_ms'))} |",
                f"| Expert align/sort | {fmt_ms(decode_moe_overlap.get('route_align_sort_ms'))} |",
                f"| First activation quant | {fmt_ms(decode_moe_overlap.get('route_first_quant_ms'))} |",
                f"| Routed expert compute | {fmt_ms(decode_moe_overlap.get('route_expert_compute_ms'))} |",
                f"| Combine | {fmt_ms(decode_moe_overlap.get('route_combine_ms'))} |",
                "",
            ]
        )

    raw_family_comparison = payload.get("raw_family_comparison") or []
    if raw_family_comparison:
        lines.extend(
            [
                "## Raw SGLang Kernel Family Comparison",
                "",
                "This view keeps SGLang FP8 quant kernels as a separate family.",
                "",
                "| Stage | Family | SGLang raw ms | AIC ms | SGLang - AIC ms | AIC/SGLang |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for row in raw_family_comparison:
            lines.append(
                f"| `{row['stage']}` | {row['family']} | {fmt_ms(row['sglang_ms'])} | "
                f"{fmt_ms(row['aic_ms'])} | {fmt_ms(row['sglang_minus_aic_ms'])} | "
                f"{fmt_ratio(row['aic_over_sglang'])} |"
            )
        lines.append("")

    stage_fp8_rows = []
    for stage in STAGE_ORDER:
        stage_info = sglang["stages"].get(stage) or {}
        raw_fp8_ms = safe_float((stage_info.get("family_ms") or {}).get("FP8 quant"))
        fp8_attr = stage_info.get("fp8_quant_attributed_ms") or {}
        for family, ms in sorted(
            fp8_attr.items(),
            key=lambda item: safe_float(item[1]),
            reverse=True,
        ):
            status = "modeled" if family in FP8_AIC_MODELED_FAMILIES else "unmodeled"
            stage_fp8_rows.append((stage, family, status, safe_float(ms), raw_fp8_ms))
        model_status = stage_info.get("fp8_quant_aic_model_status") or {}
        unattributed_ms = safe_float(model_status.get("unattributed_ms"))
        if unattributed_ms > 0:
            stage_fp8_rows.append(
                (stage, "Unattributed", "unattributed", unattributed_ms, raw_fp8_ms)
            )
    if stage_fp8_rows:
        lines.extend(
            [
                "## FP8 Quant Attribution By Stage",
                "",
                "| Stage | Next family | AIC model status | FP8 quant ms | Raw stage FP8 quant ms |",
                "|---|---|---|---:|---:|",
            ]
        )
        for stage, family, status, ms, raw_fp8_ms in stage_fp8_rows:
            lines.append(
                f"| `{stage}` | {family} | {status} | {fmt_ms(ms)} | {fmt_ms(raw_fp8_ms)} |"
            )
        lines.append("")

    prefill_diag = payload.get("prefill_diagnostics") or {}
    prefill_summary = prefill_diag.get("summary") or {}
    prefix_rows = prefill_diag.get("prefix_rows") or []
    if prefill_summary or prefix_rows:
        lines.extend(
            [
                "## Prefill Diagnostics",
                "",
                "| Metric | ms |",
                "|---|---:|",
                f"| SGLang prefill total | {fmt_ms(prefill_summary.get('sglang_total_ms'))} |",
                f"| AIC prefill total | {fmt_ms(prefill_summary.get('aic_total_ms'))} |",
                f"| SGLang - AIC | {fmt_ms(prefill_summary.get('sglang_minus_aic_ms'))} |",
                f"| SGLang FP8 quant | {fmt_ms(prefill_summary.get('sglang_fp8_quant_ms'))} |",
                f"| SGLang without FP8 quant - AIC | {fmt_ms(prefill_summary.get('sglang_without_fp8_minus_aic_ms'))} |",
                "",
            ]
        )
        fp8_attr = prefill_summary.get("sglang_fp8_quant_attributed_ms") or {}
        if fp8_attr:
            lines.extend(
                [
                    "### FP8 Quant Attribution",
                    "",
                    "SGLang FP8 quant kernels are attributed to the next real compute family on the same stream, then marked as modeled only when the AIC collector/model boundary is confirmed to include that quant.",
                    "",
                    "| Next family | AIC model status | FP8 quant ms |",
                    "|---|---|---:|",
                ]
            )
            for family, ms in sorted(
                fp8_attr.items(),
                key=lambda item: safe_float(item[1]),
                reverse=True,
            ):
                status = "modeled" if family in FP8_AIC_MODELED_FAMILIES else "unmodeled"
                lines.append(f"| {family} | {status} | {fmt_ms(ms)} |")
            model_status = prefill_summary.get(
                "sglang_fp8_quant_aic_model_status"
            ) or {}
            unattributed_ms = safe_float(model_status.get("unattributed_ms"))
            if unattributed_ms > 0:
                lines.append(
                    f"| Unattributed | unattributed | {fmt_ms(unattributed_ms)} |"
                )
            lines.append("")
        adjusted_rows = prefill_summary.get(
            "family_with_fp8_attributed_comparison"
        ) or []
        if adjusted_rows:
            lines.extend(
                [
                    "### AIC-Aligned Family Comparison With Confirmed FP8 Quant Folded",
                    "",
                    "| Family | SGLang raw ms | Confirmed folded FP8 ms | SGLang aligned ms | AIC ms | Aligned SGLang - AIC ms |",
                    "|---|---:|---:|---:|---:|---:|",
                ]
            )
            for item in adjusted_rows:
                lines.append(
                    f"| {item.get('family')} | {fmt_ms(item.get('sglang_ms'))} | "
                    f"{fmt_ms(item.get('fp8_attributed_ms'))} | "
                    f"{fmt_ms(item.get('sglang_with_attributed_fp8_ms'))} | "
                    f"{fmt_ms(item.get('aic_ms'))} | "
                    f"{fmt_ms(item.get('sglang_with_attributed_fp8_minus_aic_ms'))} |"
                )
            lines.append("")
        if prefix_rows:
            lines.extend(
                [
                    "### Prefix Split",
                    "",
                    "| Prefix | SGLang batches | AIC batches | SGLang ms | AIC ms | SGLang - AIC ms | Per batch diff ms | Without FP8 quant - AIC ms |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in prefix_rows:
                lines.append(
                    f"| `{row.get('prefix')}` | {safe_int(row.get('sglang_batch_count'))} | "
                    f"{safe_int(row.get('aic_batch_count'))} | "
                    f"{fmt_ms(row.get('sglang_total_ms'))} | "
                    f"{fmt_ms(row.get('aic_total_ms'))} | "
                    f"{fmt_ms(row.get('sglang_minus_aic_ms'))} | "
                    f"{fmt_ms(row.get('sglang_minus_aic_per_batch_ms'))} | "
                    f"{fmt_ms(row.get('sglang_without_fp8_minus_aic_ms'))} |"
                )
            lines.append("")

            for row in prefix_rows:
                lines.extend(
                    [
                        f"### Prefix {row.get('prefix')} Family Detail",
                        "",
                        "| Family | SGLang raw ms | AIC ms | SGLang - AIC ms |",
                        "|---|---:|---:|---:|",
                    ]
                )
                for item in row.get("family_comparison") or []:
                    lines.append(
                        f"| {item.get('family')} | {fmt_ms(item.get('sglang_ms'))} | "
                        f"{fmt_ms(item.get('aic_ms'))} | "
                        f"{fmt_ms(item.get('sglang_minus_aic_ms'))} |"
                    )
                lines.append("")

                fp8_prefix = row.get("sglang_fp8_quant_attributed_ms") or {}
                if fp8_prefix:
                    lines.extend(
                        [
                            f"### Prefix {row.get('prefix')} FP8 Quant Attribution",
                            "",
                            "| Next family | AIC model status | FP8 quant ms | Kernel count |",
                            "|---|---|---:|---:|",
                        ]
                    )
                    fp8_counts = row.get("sglang_fp8_quant_attributed_count") or {}
                    for family, ms in sorted(
                        fp8_prefix.items(),
                        key=lambda item: safe_float(item[1]),
                        reverse=True,
                    ):
                        status = "modeled" if family in FP8_AIC_MODELED_FAMILIES else "unmodeled"
                        lines.append(
                            f"| {family} | {status} | {fmt_ms(ms)} | {safe_int(fp8_counts.get(family))} |"
                        )
                    model_status = row.get("fp8_quant_aic_model_status") or {}
                    unattributed_ms = safe_float(model_status.get("unattributed_ms"))
                    if unattributed_ms > 0:
                        lines.append(
                            f"| Unattributed | unattributed | {fmt_ms(unattributed_ms)} | 0 |"
                        )
                    lines.append("")

                adjusted_prefix_rows = (
                    row.get("aic_aligned_family_comparison") or []
                )
                if adjusted_prefix_rows:
                    lines.extend(
                        [
                            f"### Prefix {row.get('prefix')} AIC-Aligned Family Comparison",
                            "",
                            "| Family | SGLang aligned ms | AIC ms | SGLang - AIC ms |",
                            "|---|---:|---:|---:|",
                        ]
                    )
                    for item in adjusted_prefix_rows:
                        lines.append(
                            f"| {item.get('family')} | {fmt_ms(item.get('sglang_ms'))} | "
                            f"{fmt_ms(item.get('aic_ms'))} | "
                            f"{fmt_ms(item.get('sglang_minus_aic_ms'))} |"
                        )
                    lines.append("")

    if sglang.get("assigned_kernel_count", 0) > 0:
        lines.append("## Top SGLang Kernels")
        for stage in STAGE_ORDER:
            s_stage = sglang["stages"].get(stage) or {}
            family_kernel_ms = s_stage.get("family_kernel_ms") or {}
            if not family_kernel_ms:
                continue
            family_kernel_rows = []
            for family, kernel_values in family_kernel_ms.items():
                if not isinstance(kernel_values, dict):
                    continue
                for name, ms in kernel_values.items():
                    family_kernel_rows.append((family, str(name), safe_float(ms)))
            lines.extend(
                [
                    "",
                    f"### {stage}",
                    "| Family | ms | Kernel |",
                    "|---|---:|---|",
                ]
            )
            for family, name, ms in sorted(
                family_kernel_rows, key=lambda item: item[2], reverse=True
            )[:12]:
                lines.append(
                    f"| {family} | {fmt_ms(ms)} | `{short_name(name)}` |"
                )
        lines.append("")

    lines.append("## Top AIC Ops")
    for stage in STAGE_ORDER:
        op_ms = (aic["stages"].get(stage) or {}).get("op_ms") or {}
        if not op_ms:
            continue
        lines.extend(
            [
                "",
                f"### {stage}",
                "| Family | ms | Op |",
                "|---|---:|---|",
            ]
        )
        for name, ms in top_items(op_ms):
            lines.append(f"| {aic_op_family(name)} | {fmt_ms(ms)} | `{name}` |")

    out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def write_plot(out_path: Path, payload: dict[str, Any]) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    aic = payload["aic"]["stages"]
    sglang = payload["sglang"]["stages"]
    stages = [
        stage
        for stage in STAGE_ORDER
        if (aic.get(stage) or {}).get("family_ms")
        and (sglang.get(stage) or {}).get("aic_aligned_family_ms")
    ]
    if not stages:
        return False

    fig, axes = plt.subplots(1, len(stages), figsize=(7 * len(stages), 4.8))
    if len(stages) == 1:
        axes = [axes]

    colors = {"SGLang": "#4c78a8", "AIC": "#f58518"}
    for ax, stage in zip(axes, stages):
        aic_family = aic[stage].get("family_ms") or {}
        sglang_family = sglang[stage].get("aic_aligned_family_ms") or {}
        families = ordered_families(sglang_family, aic_family)
        x = list(range(len(families)))
        width = 0.38
        ax.bar(
            [idx - width / 2 for idx in x],
            [sglang_family.get(family, 0.0) for family in families],
            width,
            label="SGLang (critical path, AIC-aligned)",
            color=colors["SGLang"],
        )
        ax.bar(
            [idx + width / 2 for idx in x],
            [aic_family.get(family, 0.0) for family in families],
            width,
            label="AIC",
            color=colors["AIC"],
        )
        ax.set_title(stage)
        ax.set_ylabel("ms")
        ax.set_xticks(x)
        ax.set_xticklabels(families, rotation=35, ha="right")
        ax.grid(axis="y", alpha=0.25)
        ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return True


def write_stacked_plot(out_path: Path, payload: dict[str, Any]) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    aic = payload["aic"]["stages"]
    sglang = payload["sglang"]["stages"]
    stages = [
        stage
        for stage in STAGE_ORDER
        if (aic.get(stage) or {}).get("family_ms")
        or (sglang.get(stage) or {}).get("aic_aligned_family_ms")
    ]
    if not stages:
        return False

    fig, axes = plt.subplots(1, len(stages), figsize=(6.4 * len(stages), 5.0))
    if len(stages) == 1:
        axes = [axes]

    legend_handles = {}
    for ax, stage in zip(axes, stages):
        aic_family = (aic.get(stage) or {}).get("family_ms") or {}
        sglang_family = (sglang.get(stage) or {}).get("aic_aligned_family_ms") or {}
        families = ordered_families(sglang_family, aic_family)
        labels = ["SGLang\ncritical path\nAIC-aligned", "AIC"]
        x_positions = [0, 1]
        bottoms = [0.0, 0.0]
        for family in families:
            values = [
                safe_float(sglang_family.get(family)),
                safe_float(aic_family.get(family)),
            ]
            bars = ax.bar(
                x_positions,
                values,
                bottom=bottoms,
                width=0.55,
                color=FAMILY_COLORS.get(family, "#8f8f8f"),
                label=family,
                edgecolor="white",
                linewidth=0.4,
            )
            if family not in legend_handles:
                legend_handles[family] = bars[0]
            bottoms = [bottom + value for bottom, value in zip(bottoms, values)]

        for x, total in zip(x_positions, bottoms):
            if total > 0:
                ax.text(
                    x,
                    total,
                    f"{total:.2f} ms",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )
        ax.set_title(stage)
        ax.set_ylabel("ms")
        ax.set_xticks(x_positions)
        ax.set_xticklabels(labels)
        ax.grid(axis="y", alpha=0.25)
        ax.margins(y=0.14)

    fig.legend(
        [legend_handles[family] for family in ordered_families(legend_handles)],
        [family for family in ordered_families(legend_handles)],
        loc="lower center",
        ncol=min(5, max(1, len(legend_handles))),
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return True


def write_rank_collective_skew_plot(
    out_path: Path, payload: dict[str, Any]
) -> bool:
    skew = payload.get("rank_collective_skew") or {}
    collectives = skew.get("collectives") or []
    intervals = skew.get("intervals") or []
    rank_summaries = skew.get("rank_summary") or []
    if not skew.get("available") or not collectives:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    rank_labels = []
    rank_keys = []
    for item in rank_summaries:
        key = str(item.get("rank_key"))
        if key not in rank_keys:
            rank_keys.append(key)
            rank_labels.append(str(item.get("rank_label")))
    colors = plt.get_cmap("tab10")
    color_by_rank = {
        key: colors(index % 10) for index, key in enumerate(rank_keys)
    }

    fig, axes = plt.subplots(3, 1, figsize=(13.5, 11.0))
    arrival_ax, gap_ax, range_ax = axes

    collective_x = [safe_int(item.get("global_index")) for item in collectives]
    for key, label in zip(rank_keys, rank_labels):
        values = []
        for collective in collectives:
            rank_event = next(
                (
                    item
                    for item in collective.get("ranks") or []
                    if item.get("rank_key") == key
                ),
                {},
            )
            values.append(safe_float(rank_event.get("arrival_delay_ms")))
        arrival_ax.plot(
            collective_x,
            values,
            marker="o",
            markersize=3.2,
            linewidth=1.35,
            label=label,
            color=color_by_rank[key],
        )
    arrival_ax.plot(
        collective_x,
        [safe_float(item.get("end_spread_ms")) for item in collectives],
        color="#222222",
        linestyle="--",
        linewidth=1.2,
        label="collective end spread",
    )
    arrival_ax.set_title(
        "FlashInfer fused collective arrival delay relative to earliest rank"
    )
    arrival_ax.set_ylabel("ms")
    arrival_ax.grid(alpha=0.25)
    arrival_ax.legend(ncol=min(5, len(rank_keys) + 1), fontsize=9)

    interval_x = [safe_int(item.get("global_index")) for item in intervals]
    for key, label in zip(rank_keys, rank_labels):
        values = []
        for interval in intervals:
            rank_interval = next(
                (
                    item
                    for item in interval.get("ranks") or []
                    if item.get("rank_key") == key
                ),
                {},
            )
            values.append(
                safe_float(rank_interval.get("gpu_uncovered_gap_ms"))
            )
        gap_ax.plot(
            interval_x,
            values,
            marker="o",
            markersize=3.0,
            linewidth=1.3,
            label=label,
            color=color_by_rank[key],
        )
    gap_ax.set_title(
        "Between adjacent collectives: wall time not covered by GPU kernels"
    )
    gap_ax.set_ylabel("GPU-uncovered gap (ms)")
    gap_ax.set_xlabel("collective interval index")
    gap_ax.grid(alpha=0.25)
    gap_ax.legend(ncol=min(4, len(rank_keys)), fontsize=9)

    first_batch = min(
        (safe_int(item.get("batch_ordinal")) for item in rank_summaries),
        default=0,
    )
    first_rank_summaries = [
        item
        for item in rank_summaries
        if safe_int(item.get("batch_ordinal")) == first_batch
    ]
    x = list(range(len(first_rank_summaries)))
    width = 0.25
    range_ax.bar(
        [value - width for value in x],
        [safe_float(item.get("cpu_duration_ms")) for item in first_rank_summaries],
        width,
        label="CPU batch range",
        color="#4c78a8",
    )
    range_ax.bar(
        x,
        [safe_float(item.get("gpu_busy_span_ms")) for item in first_rank_summaries],
        width,
        label="GPU busy span",
        color="#f58518",
    )
    range_ax.bar(
        [value + width for value in x],
        [
            safe_float(item.get("gpu_kernel_total_ms"))
            for item in first_rank_summaries
        ],
        width,
        label="GPU kernel sum (incl. collective wait)",
        color="#54a24b",
    )
    range_ax.set_title("Per-rank prefill range summary (first profiled batch)")
    range_ax.set_ylabel("ms")
    range_ax.set_xticks(x)
    range_ax.set_xticklabels(
        [str(item.get("rank_label")) for item in first_rank_summaries]
    )
    range_ax.grid(axis="y", alpha=0.25)
    range_ax.legend(ncol=3, fontsize=9)

    summary = skew.get("summary") or {}
    fig.suptitle(
        "Repeated rank skew: "
        f"dominant late {summary.get('dominant_late_rank_label')} "
        f"({safe_float(summary.get('dominant_late_fraction')):.0%} of collectives), "
        f"mean end spread {safe_float(summary.get('mean_end_spread_ms')):.3f} ms",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return True


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    actual_dir = Path(args.actual_dir).resolve()
    hisim_dir = Path(args.hisim_dir).resolve()
    compare_dir = Path(args.compare_dir).resolve()
    aic_rows = read_jsonl(hisim_dir / "aic_op_breakdown.jsonl")
    profile_rows, profile_summary_refresh = load_current_profile_rows(
        actual_dir,
        compare_dir,
    )
    trace_data_cache: dict[Path, dict[str, Any]] = {}

    aic = aggregate_aic(aic_rows)
    sglang = aggregate_sglang(profile_rows, trace_data_cache)
    prefill_diagnostics = aggregate_prefill_diagnostics(
        profile_rows=profile_rows,
        aic_rows=aic_rows,
        trace_data_cache=trace_data_cache,
    )
    rank_collective_skew = aggregate_rank_collective_skew(
        profile_rows, trace_data_cache
    )
    apply_rank_critical_path_attribution(sglang, rank_collective_skew)
    return {
        "schema": "hisim_aic_sglang_op_breakdown.v10",
        "inputs": {
            "actual_dir": str(actual_dir),
            "hisim_dir": str(hisim_dir),
            "compare_dir": str(compare_dir),
            "aic_op_breakdown_jsonl": str(hisim_dir / "aic_op_breakdown.jsonl"),
            "torch_profile_batch_summary_jsonl": str(
                compare_dir / "torch_profile_batch_summary.jsonl"
            ),
            "torch_profile_summary_refresh": profile_summary_refresh,
        },
        "aic": aic,
        "sglang": sglang,
        "prefill_diagnostics": prefill_diagnostics,
        "rank_collective_skew": rank_collective_skew,
        "family_comparison": family_comparison(
            aic,
            sglang,
            sglang_family_key="aic_aligned_family_ms",
        ),
        "raw_family_comparison": family_comparison(aic, sglang),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actual-dir", required=True)
    parser.add_argument("--hisim-dir", required=True)
    parser.add_argument("--compare-dir", required=True)
    parser.add_argument("--out-dir", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    compare_dir = Path(args.compare_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else compare_dir / "op_breakdown_visual"
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = build_payload(args)
    json_path = out_dir / "aic_sglang_op_breakdown.json"
    md_path = out_dir / "aic_sglang_op_breakdown.md"
    png_path = out_dir / "aic_sglang_op_breakdown.png"
    stacked_png_path = out_dir / "aic_sglang_op_breakdown_stacked.png"
    rank_skew_png_path = out_dir / "aic_sglang_rank_collective_skew.png"

    png_written = write_plot(png_path, payload)
    stacked_png_written = write_stacked_plot(stacked_png_path, payload)
    rank_skew_png_written = write_rank_collective_skew_plot(
        rank_skew_png_path, payload
    )
    payload["outputs"] = {
        "json": str(json_path),
        "markdown": str(md_path),
        "png": str(png_path) if png_written else None,
        "stacked_png": str(stacked_png_path) if stacked_png_written else None,
        "rank_collective_skew_png": (
            str(rank_skew_png_path) if rank_skew_png_written else None
        ),
    }
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_markdown(
        md_path,
        payload=payload,
        png_name=png_path.name if png_written else None,
        stacked_png_name=stacked_png_path.name if stacked_png_written else None,
        rank_skew_png_name=(
            rank_skew_png_path.name if rank_skew_png_written else None
        ),
    )
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    if png_written:
        print(f"Wrote {png_path}")
    if stacked_png_written:
        print(f"Wrote {stacked_png_path}")
    if rank_skew_png_written:
        print(f"Wrote {rank_skew_png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
