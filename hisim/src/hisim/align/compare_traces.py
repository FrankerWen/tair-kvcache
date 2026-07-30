#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import re
from statistics import mean
from typing import Any

from hisim_sglang_compare import event_log
from hisim_sglang_compare.trace_replay_predictor import (
    normalize_actual_decode_batch,
)

STDOUT_SUMMARY_PREFIX = "HISIM_SGLANG_STDOUT_SUMMARY "


RANK_FIELDS = ("tp", "dp", "pp", "ep")
ACTUAL_KV_MICRO_NAMES = (
    "alloc_for_extend",
    "alloc_for_extend.allocate_req_slots",
    "alloc_for_extend.allocate_slots",
    "alloc_for_extend.req_to_token_pool.write",
    "alloc_for_decode",
    "alloc_for_decode.allocate_slots",
    "req_to_token_pool.write",
    "req_to_token_pool.index_put",
    "prepare_for_decode.request_kv_bookkeeping",
    "release_kv_cache",
    "release_kv_cache.free_overallocated",
    "release_kv_cache.req_pool.free",
)
ACTUAL_ALLOCATOR_MICRO_RESOURCES = ("actual_kv", "actual_req_pool")
HISIM_KV_EVENT_PREFIXES = ("hisim_kv_", "hisim_req_pool_")
ACTUAL_ALLOCATOR_EVENT_PREFIXES = ("kv_", "req_pool_")
TID_BATCH_FORWARD = 1
TID_SCHEDULER_DECISION = 2
TID_SCHEDULER_CONTROL = 3
TID_KV_CACHE_OPS = 4
TID_REQ_POOL_OPS = 5
TID_KV_EFFECTIVE_AVAILABLE = 6
TID_REQ_POOL_EFFECTIVE_AVAILABLE = 7
TID_BATCH_FORWARD_HOST_DEBUG = 8
TID_TORCH_PROFILE_BATCH_GPU = 9
TID_REQUEST_LIFECYCLE_DEBUG = 20
TID_CUDA_MEMORY_DEBUG = 21
TID_CUDA_FORWARD_DEBUG = 22
TID_ACTUAL_PHYSICAL_KV_AVAILABLE_DEBUG = 24
TID_ACTUAL_PHYSICAL_REQ_POOL_AVAILABLE_DEBUG = 25
TRACE_VIEW_THREADS = {
    TID_BATCH_FORWARD: "01_batch_forward",
    TID_SCHEDULER_DECISION: "02_scheduler_decision",
    TID_SCHEDULER_CONTROL: "03_scheduler_control",
    TID_KV_CACHE_OPS: "04_kv_cache_ops",
    TID_REQ_POOL_OPS: "05_req_pool_ops",
    TID_KV_EFFECTIVE_AVAILABLE: "06_kv_effective_available",
    TID_REQ_POOL_EFFECTIVE_AVAILABLE: "07_req_pool_effective_available",
}
ACTUAL_WALL_THREADS = {
    TID_BATCH_FORWARD: "01_cuda_event_timeline",
    TID_SCHEDULER_DECISION: "02_scheduler_decision",
    TID_SCHEDULER_CONTROL: "03_scheduler_control",
    TID_KV_CACHE_OPS: "04_kv_cache_ops",
    TID_REQ_POOL_OPS: "05_req_pool_ops",
    TID_KV_EFFECTIVE_AVAILABLE: "06_kv_effective_available",
    TID_REQ_POOL_EFFECTIVE_AVAILABLE: "07_req_pool_effective_available",
    TID_BATCH_FORWARD_HOST_DEBUG: "08_batch_forward_host_wall_debug",
}
ACTUAL_DEBUG_THREADS = {
    TID_REQUEST_LIFECYCLE_DEBUG: "20_request_lifecycle_debug",
    TID_CUDA_MEMORY_DEBUG: "21_cuda_memory_debug",
    TID_CUDA_FORWARD_DEBUG: "22_cuda_enqueue_anchored_debug",
    TID_ACTUAL_PHYSICAL_KV_AVAILABLE_DEBUG: "24_actual_physical_kv_available_debug",
    TID_ACTUAL_PHYSICAL_REQ_POOL_AVAILABLE_DEBUG: "25_actual_physical_req_pool_available_debug",
}
TORCH_PROFILE_PROBE_THREADS = {
    1: "01_torch_profile_batch_cpu",
    2: "02_torch_profile_batch_gpu",
}


def actual_wall_threads(
    *,
    has_torch_profile: bool,
    has_cuda_event: bool,
) -> dict[int, str]:
    if not has_torch_profile and has_cuda_event:
        return {**ACTUAL_WALL_THREADS, **ACTUAL_DEBUG_THREADS}
    if not has_torch_profile:
        return {
            TID_BATCH_FORWARD: "01_batch_forward_host_wall",
            TID_SCHEDULER_DECISION: "02_scheduler_decision",
            TID_SCHEDULER_CONTROL: "03_scheduler_control",
            TID_KV_CACHE_OPS: "04_kv_cache_ops",
            TID_REQ_POOL_OPS: "05_req_pool_ops",
            TID_KV_EFFECTIVE_AVAILABLE: "06_kv_effective_available",
            TID_REQ_POOL_EFFECTIVE_AVAILABLE: "07_req_pool_effective_available",
            TID_BATCH_FORWARD_HOST_DEBUG: "08_batch_forward_host_wall_debug",
            **ACTUAL_DEBUG_THREADS,
        }
    return {
        TID_BATCH_FORWARD: "01_batch_forward_host_wall",
        TID_SCHEDULER_DECISION: "02_scheduler_decision",
        TID_SCHEDULER_CONTROL: "03_scheduler_control",
        TID_KV_CACHE_OPS: "04_kv_cache_ops",
        TID_REQ_POOL_OPS: "05_req_pool_ops",
        TID_KV_EFFECTIVE_AVAILABLE: "06_kv_effective_available",
        TID_REQ_POOL_EFFECTIVE_AVAILABLE: "07_req_pool_effective_available",
        TID_BATCH_FORWARD_HOST_DEBUG: "08_batch_forward_host_wall_debug",
        **ACTUAL_DEBUG_THREADS,
    }
SERVER_LOG_INT_PATTERNS = {
    "max_total_num_tokens": re.compile(r"\bmax_total_num_tokens=(\d+)"),
    "max_total_tokens": re.compile(r"\bmax_total_tokens=(\d+)"),
    "max_running_requests": re.compile(r"\bmax_running_requests=(\d+)"),
}


def is_actual_allocator_micro(row: dict[str, Any]) -> bool:
    if row.get("event") != "scheduler_micro":
        return False
    if row.get("resource") in ACTUAL_ALLOCATOR_MICRO_RESOURCES:
        return True
    return row.get("name") in ACTUAL_KV_MICRO_NAMES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare actual SGLang trace with hisim replay outputs.")
    parser.add_argument("--actual-dir", required=True)
    parser.add_argument("--hisim-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--raw-dir", default=None, help="Optional low-intrusion raw SGLang client timing directory.")
    parser.add_argument(
        "--torch-profile-summary-json",
        default=None,
        help=(
            "Optional immediately preceding compare output whose actual-side "
            "torch profile batch summary can be reused after trace and batch "
            "identity validation."
        ),
    )
    return parser.parse_args()


def infer_mode(request_info: list[list[int]]) -> str:
    if not request_info:
        return "UNKNOWN"
    return "DECODE" if all(item[0] == 1 for item in request_info) else "EXTEND"


def normalize_rank(rank: dict[str, Any] | None) -> dict[str, int]:
    rank = rank or {}
    return {field: int(rank.get(field, 0) or 0) for field in RANK_FIELDS}


def is_primary_rank(row: dict[str, Any]) -> bool:
    rank = row.get("rank") or {}
    return (
        int(rank.get("tp", 0) or 0) == 0
        and int(rank.get("dp", 0) or 0) == 0
        and int(rank.get("pp", 0) or 0) == 0
    )


def extract_rid_list(row: dict[str, Any]) -> list[str]:
    if row.get("rid_list") is not None:
        return [str(rid) for rid in row.get("rid_list") or [] if rid is not None]
    requests = row.get("requests") or []
    if requests and isinstance(requests[0], dict):
        return [
            str(req.get("rid", ""))
            for req in requests
            if req.get("rid") is not None
        ]
    return []


def row_matches_rids(row: dict[str, Any], include_rids: set[str] | None) -> bool:
    if include_rids is None:
        return True
    return any(rid in include_rids for rid in extract_rid_list(row))


def load_actual_request_rids(actual_dir: Path) -> set[str] | None:
    path = actual_dir / "requests.jsonl"
    if not path.exists():
        return None
    rids = {
        str(row.get("rid"))
        for row in event_log.load_jsonl(path)
        if row.get("rid") is not None
    }
    return rids or None


def extract_request_info(row: dict[str, Any]) -> list[list[int]]:
    request_info = row.get("request_info")
    if request_info is None:
        request_info = row.get("requests") or []
    return request_info or []


def parse_server_log_int(actual_dir: Path, field: str) -> int | None:
    pattern = SERVER_LOG_INT_PATTERNS[field]
    path = actual_dir / "server.log"
    if not path.exists():
        return None
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    match = pattern.search(text)
    return int(match.group(1)) if match else None


def request_info_token_count(request_info: list[list[int]]) -> int:
    total = 0
    for item in request_info or []:
        if not item:
            continue
        try:
            total += int(item[0])
        except (TypeError, ValueError):
            continue
    return total


def parse_actual_capacities(actual_dir: Path) -> tuple[int | None, int | None]:
    kv_capacity = parse_server_log_int(actual_dir, "max_total_num_tokens")
    if kv_capacity is None:
        kv_capacity = parse_server_log_int(actual_dir, "max_total_tokens")
    req_pool_capacity = parse_server_log_int(actual_dir, "max_running_requests")
    return kv_capacity, req_pool_capacity


def finished_rids_from_row(row: dict[str, Any]) -> list[str]:
    out = []
    for req in row.get("requests") or []:
        if not isinstance(req, dict):
            continue
        if req.get("finished"):
            rid = str(req.get("rid", ""))
            if rid:
                out.append(rid)
    return out


def build_actual_projection_for_batch(
    row: dict[str, Any],
    *,
    kv_available: int | None,
    req_pool_available: int | None,
    active_rids: set[str],
    released_rids_since_previous_batch: list[str],
) -> tuple[dict[str, Any], int | None, int | None]:
    request_info = extract_request_info(row)
    rid_list = extract_rid_list(row)
    scheduled_kv_tokens = request_info_token_count(request_info)
    active_before = len(active_rids)
    new_rids = [rid for rid in rid_list if rid and rid not in active_rids]

    kv_available_before = kv_available
    kv_available_after = (
        None if kv_available_before is None else kv_available_before - scheduled_kv_tokens
    )
    req_pool_available_before = req_pool_available
    req_pool_available_after = (
        None
        if req_pool_available_before is None
        else req_pool_available_before - len(new_rids)
    )

    for rid in new_rids:
        active_rids.add(rid)

    projection = {
        "projection": "actual_scheduler_token_capacity",
        "projection_source": "derived_from_actual_batch_request_info_and_server_log",
        "alignment_standard": "sglang_scheduler_visible_decision_state",
        "alignment_basis": "decision_effective_available_size",
        "projection_space": "scheduler_decision_state_proxy",
        "projection_is_observed_allocator_state": False,
        "projection_note": (
            "Derived from actual batch semantics as a proxy for scheduler-visible "
            "decision state. The alignment basis is the effective available size "
            "that can constrain scheduling, i.e. the minimum of scheduler-visible "
            "resource limits at the decision point. It is not a dump of SGLang "
            "physical allocator free_pages/free_slots."
        ),
        "resource": "actual_kv_scheduler_projection",
        "available_before": kv_available_before,
        "available_after": kv_available_after,
        "available_delta": (
            None
            if kv_available_before is None or kv_available_after is None
            else kv_available_after - kv_available_before
        ),
        "kv_available_before": kv_available_before,
        "kv_available_after": kv_available_after,
        "kv_available_delta": (
            None
            if kv_available_before is None or kv_available_after is None
            else kv_available_after - kv_available_before
        ),
        "scheduled_kv_tokens": scheduled_kv_tokens,
        "kv_projection_role": "scheduler_effective_token_budget_proxy",
        "kv_effective_available_rule": (
            "SGLang prefill uses allocator available plus prefix-cache evictable "
            "tokens minus scheduler reservations; this proxy currently uses "
            "max_total_num_tokens minus scheduled request_info tokens."
        ),
        "kv_projection_capacity_source": "server_log.max_total_num_tokens",
        "kv_projection_compare_target": "hisim_kv",
        "req_pool_available_before": req_pool_available_before,
        "req_pool_available_after": req_pool_available_after,
        "req_pool_available_delta": (
            None
            if req_pool_available_before is None or req_pool_available_after is None
            else req_pool_available_after - req_pool_available_before
        ),
        "req_pool_projection_role": "scheduler_effective_req_pool_available_proxy",
        "req_pool_effective_available_rule": (
            "min(max_running_requests-active_requests, "
            "scheduler-visible physical req_pool available)"
        ),
        "req_pool_projection_capacity_source": "server_log.max_running_requests",
        "req_pool_projection_compare_target": "hisim_req_pool",
        "new_rid_count": len(new_rids),
        "new_rids": new_rids,
        "active_rid_count_before": active_before,
        "active_rid_count_after": len(active_rids),
        "released_rids_since_previous_batch": released_rids_since_previous_batch,
        "released_rid_count_since_previous_batch": len(released_rids_since_previous_batch),
    }
    return projection, kv_available_after, req_pool_available_after


def build_actual_scheduler_projections(
    actual_dir: Path,
    actual: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    kv_capacity, req_pool_capacity = parse_actual_capacities(actual_dir)
    if kv_capacity is None and req_pool_capacity is None:
        return {}

    events = event_log.load_jsonl(actual_dir / "events.jsonl")
    projection_by_batch: dict[int, dict[str, Any]] = {}
    kv_available = kv_capacity
    req_pool_available = req_pool_capacity
    active_rids: set[str] = set()
    released_since_previous_batch: list[str] = []
    selected_index = 0

    for row in sorted(events, key=lambda item: (item.get("ts", 0), item.get("start_ts", 0))):
        if not is_primary_rank(row):
            continue
        event = row.get("event")
        if event == "batch_process_result":
            for rid in finished_rids_from_row(row):
                if rid in active_rids:
                    active_rids.remove(rid)
                    released_since_previous_batch.append(rid)
                    if req_pool_available is not None:
                        req_pool_available = min(req_pool_capacity or req_pool_available, req_pool_available + 1)
        elif event == "batch_selected":
            batch_index = int(row.get("batch_index", selected_index) or selected_index)
            projection, kv_available, req_pool_available = build_actual_projection_for_batch(
                row,
                kv_available=kv_available,
                req_pool_available=req_pool_available,
                active_rids=active_rids,
                released_rids_since_previous_batch=released_since_previous_batch,
            )
            projection["batch_index"] = batch_index
            projection["kv_capacity"] = kv_capacity
            projection["req_pool_capacity"] = req_pool_capacity
            projection_by_batch[batch_index] = projection
            released_since_previous_batch = []
            selected_index += 1

    if projection_by_batch or not actual:
        return projection_by_batch

    for row in actual:
        batch_index = int(row.get("batch_index", row.get("index", len(projection_by_batch))) or 0)
        projection, kv_available, req_pool_available = build_actual_projection_for_batch(
            row,
            kv_available=kv_available,
            req_pool_available=req_pool_available,
            active_rids=active_rids,
            released_rids_since_previous_batch=[],
        )
        projection["batch_index"] = batch_index
        projection["kv_capacity"] = kv_capacity
        projection["req_pool_capacity"] = req_pool_capacity
        projection_by_batch[batch_index] = projection
    return projection_by_batch


def actual_scheduler_projection_args(projection: dict[str, Any] | None) -> dict[str, Any]:
    return dict(projection or {})


def row_batch_id(row: dict[str, Any]) -> int:
    try:
        return int(row.get("batch_id") or 0)
    except Exception:
        return 0


def merge_actual_cuda_duration_updates(
    events: list[dict[str, Any]],
    include_rids: set[str] | None = None,
) -> list[dict[str, Any]]:
    updates: dict[int, list[dict[str, Any]]] = {}
    for row in events:
        if row.get("event") != "batch_forward_cuda_duration":
            continue
        if not is_primary_rank(row):
            continue
        if not row_matches_rids(row, include_rids):
            continue
        batch_id = row_batch_id(row)
        if batch_id:
            updates.setdefault(batch_id, []).append(row)

    merged_rows = []
    for row in events:
        if not (
            row.get("event") == "batch_forward"
            and row.get("phase") == "end"
            and is_primary_rank(row)
        ):
            continue
        if not row_matches_rids(row, include_rids):
            continue
        merged = dict(row)
        batch_id = row_batch_id(row)
        candidates = updates.get(batch_id) or []
        update = None
        if candidates:
            row_rids = set(extract_rid_list(row))
            matching = [
                candidate
                for candidate in candidates
                if set(extract_rid_list(candidate)) == row_rids
            ]
            if not matching and row_rids:
                matching = [
                    candidate
                    for candidate in candidates
                    if row_rids.intersection(extract_rid_list(candidate))
                ]
            update_pool = matching or candidates
            row_ts = float(row.get("end_ts") or row.get("ts") or 0.0)
            update = min(
                update_pool,
                key=lambda candidate: abs(
                    float(candidate.get("ts") or candidate.get("end_ts") or 0.0) - row_ts
                ),
            )
        if update:
            for key in (
                "duration_cuda_s",
                "duration_cuda_ms",
                "cuda_timing_enabled",
                "cuda_timing_pending",
                "cuda_timing_device",
                "cuda_timing_reason",
                "cuda_timing_error",
                "cuda_record_start_ts",
                "cuda_record_end_ts",
                "cuda_wall_start_ts",
                "cuda_wall_end_ts",
                "cuda_wall_time_estimated",
                "cuda_stream_id",
                "cuda_stream_repr",
                "inter_cuda_gap_ms",
                "inter_cuda_gap_s",
                "inter_cuda_gap_source",
                "inter_cuda_gap_error",
                "previous_cuda_batch_id",
                "previous_cuda_batch_index",
            ):
                if key in update:
                    merged[key] = update.get(key)
            merged["cuda_duration_update_event"] = update
        merged_rows.append(merged)
    return merged_rows


def normalize_actual_batches(actual_dir: Path) -> list[dict[str, Any]]:
    events = event_log.load_jsonl(actual_dir / "events.jsonl")
    include_rids = load_actual_request_rids(actual_dir)
    batches = merge_actual_cuda_duration_updates(events, include_rids=include_rids)
    out = []
    for idx, row in enumerate(sorted(batches, key=lambda r: (r.get("start_ts", r.get("ts", 0)), r.get("batch_id", 0)))):
        row = normalize_actual_decode_batch(row)
        request_info = extract_request_info(row)
        forward_duration, duration_source = batch_forward_duration_s(row)
        host_duration = host_duration_s(row)
        start_s = float(row.get("start_ts") or row.get("ts") or 0)
        out.append(
            {
                "index": idx,
                "batch_index": int(row.get("batch_index", idx) or 0),
                "source": "actual",
                "mode": row.get("mode") or infer_mode(request_info),
                "rank": normalize_rank(row.get("rank")),
                "rid_list": extract_rid_list(row),
                "request_info": request_info,
                "batch_size": len(request_info),
                "duration_s": forward_duration,
                "duration_source": duration_source,
                "host_duration_s": host_duration,
                "duration_cuda_s": row.get("duration_cuda_s"),
                "duration_cuda_ms": row.get("duration_cuda_ms"),
                "cuda_record_start_ts": row.get("cuda_record_start_ts"),
                "cuda_record_end_ts": row.get("cuda_record_end_ts"),
                "cuda_wall_start_ts": row.get("cuda_wall_start_ts"),
                "cuda_wall_end_ts": row.get("cuda_wall_end_ts"),
                "cuda_wall_time_estimated": row.get("cuda_wall_time_estimated"),
                "cuda_stream_id": row.get("cuda_stream_id"),
                "cuda_stream_repr": row.get("cuda_stream_repr"),
                "inter_cuda_gap_ms": row.get("inter_cuda_gap_ms"),
                "inter_cuda_gap_s": row.get("inter_cuda_gap_s"),
                "inter_cuda_gap_source": row.get("inter_cuda_gap_source"),
                "inter_cuda_gap_error": row.get("inter_cuda_gap_error"),
                "previous_cuda_batch_id": row.get("previous_cuda_batch_id"),
                "previous_cuda_batch_index": row.get("previous_cuda_batch_index"),
                "start_s": start_s,
                "end_s": start_s + forward_duration,
                "host_end_s": float(row.get("end_ts") or row.get("ts") or 0),
                "raw": row,
            }
        )
    if out:
        base = out[0]["start_s"]
        for row in out:
            row["start_s"] -= base
            row["end_s"] -= base
    return out


def normalize_actual_selected_batches(actual_dir: Path) -> list[dict[str, Any]]:
    events = event_log.load_jsonl(actual_dir / "events.jsonl")
    include_rids = load_actual_request_rids(actual_dir)
    rows = [
        row
        for row in events
        if row.get("event") == "batch_selected" and is_primary_rank(row)
        and row_matches_rids(row, include_rids)
    ]
    out = []
    for idx, row in enumerate(sorted(rows, key=lambda r: (r.get("ts", 0), r.get("batch_id", 0)))):
        row = normalize_actual_decode_batch(row)
        request_info = extract_request_info(row)
        out.append(
            {
                "index": idx,
                "batch_index": int(row.get("batch_index", idx) or idx),
                "source": "actual",
                "mode": row.get("mode") or infer_mode(request_info),
                "rank": normalize_rank(row.get("rank")),
                "rid_list": extract_rid_list(row),
                "request_info": request_info,
                "batch_size": len(request_info),
                "duration_s": 0.0,
                "start_s": float(row.get("ts") or 0),
                "end_s": float(row.get("ts") or 0),
                "raw": row,
            }
        )
    if out:
        base = out[0]["start_s"]
        for row in out:
            row["start_s"] -= base
            row["end_s"] -= base
    return out


def normalize_hisim_batches(hisim_dir: Path) -> list[dict[str, Any]]:
    """Build per-batch wall-clock projection from iteration.jsonl.

    Projection priority for each batch's start_s / end_s:
      1. ``gpu_clock_after_batch`` present: ``end_s = gpu_clock_after_batch``,
         ``start_s = end_s - duration_s``. Idle gaps between batches are
         preserved (no busy-time cursor compression).
      2. ``start_time`` / ``end_time`` present (legacy format): use directly.
      3. Fallback: accumulate a busy-time cursor (original behavior).

    The last batch's ``end_s`` is aligned to ``max(last_event_time)`` from
    ``request.jsonl`` so that the batch-forward span matches the request
    lifecycle span.
    """
    rows = event_log.load_jsonl(hisim_dir / "iteration.jsonl")
    replay_batches_by_index: dict[int, dict[str, Any]] = {}
    replay_batches_path = hisim_dir / "trace_replay_batches.json"
    if replay_batches_path.exists():
        try:
            replay_payload = json.loads(replay_batches_path.read_text(encoding="utf-8"))
            for index, replay_row in enumerate(replay_payload.get("batches") or []):
                if isinstance(replay_row, dict):
                    replay_batches_by_index[index] = replay_row
        except Exception:
            replay_batches_by_index = {}
    out = []
    cursor = 0.0  # busy-time cursor fallback
    has_gpu_clock = any(row.get("gpu_clock_after_batch") not in (None, 0) for row in rows)
    has_legacy_ts = any(row.get("start_time") is not None for row in rows)
    for idx, row in enumerate(rows):
        raw = dict(row)
        replay_row = replay_batches_by_index.get(idx) or {}
        if raw.get("forward_latency_source") is None and replay_row.get("replay_duration_source") is not None:
            raw["forward_latency_source"] = replay_row.get("replay_duration_source")
        if raw.get("replay_duration_override") is None and replay_row.get("replay_duration_override") is not None:
            raw["replay_duration_override"] = replay_row.get("replay_duration_override")
        request_info = extract_request_info(row)
        forward = float(row.get("forward_latency") or 0)
        l2_load = float(row.get("l2_load_latency") or 0)
        l2_backup = float(row.get("l2_backup_latency") or 0)
        duration = forward + l2_load + l2_backup
        gpu_clock_after = row.get("gpu_clock_after_batch")
        legacy_start = row.get("start_time")
        legacy_end = row.get("end_time")

        wall_clock_source = "cursor_fallback"
        idle_gap_before_s = 0.0
        if has_gpu_clock and gpu_clock_after not in (None, 0):
            end_s = float(gpu_clock_after)
            start_s = end_s - duration
            wall_clock_source = "iteration_gpu_clock_after_batch"
            if out:
                idle_gap_before_s = max(start_s - out[-1]["end_s"], 0.0)
        elif has_legacy_ts and legacy_start is not None and legacy_end is not None:
            start_s = float(legacy_start)
            end_s = float(legacy_end)
            wall_clock_source = "iteration_start_end_time"
            if out:
                idle_gap_before_s = max(start_s - out[-1]["end_s"], 0.0)
        else:
            start_s = cursor
            end_s = cursor + duration
            cursor += duration

        out.append({
            "index": idx,
            "batch_index": int(row.get("batch_index", row.get("iteration", idx)) or 0),
            "source": "hisim",
            "mode": row.get("mode") or infer_mode(request_info),
            "rank": normalize_rank(row.get("rank")),
            "rid_list": extract_rid_list(row),
            "request_info": request_info,
            "batch_size": len(request_info),
            "duration_s": duration,
            "forward_latency_s": forward,
            "l2_load_latency_s": l2_load,
            "l2_backup_latency_s": l2_backup,
            "forward_latency_source": raw.get("forward_latency_source"),
            "start_s": start_s,
            "end_s": end_s,
            "idle_gap_before_s": idle_gap_before_s,
            "wall_clock_source": wall_clock_source,
            "time_domain": "hisim_replay_wall_clock",
            "raw": raw,
        })
    _align_hisim_batches_to_request_finish(out, hisim_dir)
    return out



def _align_hisim_batches_to_request_finish(
    batches: list[dict[str, Any]],
    hisim_dir: Path,
) -> None:
    """Align the last batch_forward end to max(request.last_event_time).

    This ensures the batch-forward span matches the request lifecycle span
    in the combined trace view. Only adjusts when gpu_clock projection is
    in use and the request.jsonl file is available.
    """
    if not batches:
        return
    request_path = hisim_dir / "request.jsonl"
    if not request_path.exists():
        return
    try:
        import json as _json
        max_finish = 0.0
        for line in request_path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            row = _json.loads(line)
            finish = float(row.get("last_event_time", 0.0) or 0.0)
            if finish > max_finish:
                max_finish = finish
    except Exception:
        return
    if max_finish <= 0:
        return
    last = batches[-1]
    if last.get("wall_clock_source") != "iteration_gpu_clock_after_batch":
        return
    # Only nudge if the difference is within a small tolerance (microseconds)
    # to avoid distorting the projection for genuinely different data.
    diff = max_finish - last["end_s"]
    if abs(diff) < 2e-6:
        last["end_s"] = max_finish
        last["start_s"] = last["end_s"] - last["duration_s"]


def normalize_hisim_decisions(hisim_dir: Path) -> list[dict[str, Any]]:
    decisions = normalize_hisim_batches(hisim_dir)
    for row in decisions:
        row["source"] = "hisim_decision"
        row["duration_s"] = 0.0
    return decisions


def load_output_length_mismatches(actual_dir: Path) -> list[dict[str, Any]]:
    rows = event_log.load_jsonl(actual_dir / "requests.jsonl")
    mismatches = []
    for row in rows:
        requested = int(row.get("requested_output_length", row.get("output_length", 0)) or 0)
        actual = int(row.get("actual_output_length", len(row.get("output_ids", []))) or 0)
        if requested > 0 and actual > 0 and requested != actual:
            mismatches.append(
                {
                    "rid": row.get("rid"),
                    "requested_output_length": requested,
                    "actual_output_length": actual,
                }
            )
    return mismatches


def compare_batch_units(
    actual: list[dict[str, Any]],
    hisim: list[dict[str, Any]],
    *,
    semantic_type: str = "batch_forward",
) -> list[dict[str, Any]]:
    rows = []
    n = max(len(actual), len(hisim))
    for idx in range(n):
        a = actual[idx] if idx < len(actual) else None
        h = hisim[idx] if idx < len(hisim) else None
        a_info = a.get("request_info", []) if a else []
        h_info = h.get("request_info", []) if h else []
        actual_present = a is not None
        hisim_present = h is not None
        batch_index_match = bool(a and h and a.get("batch_index") == h.get("batch_index"))
        rank_match = bool(a and h and a.get("rank") == h.get("rank"))
        mode_match = bool(a and h and a.get("mode") == h.get("mode"))
        rid_list_match = bool(a and h and a.get("rid_list") == h.get("rid_list"))
        request_info_match = bool(a and h and a_info == h_info)
        request_info_shape_match = bool(a and h and sorted(a_info) == sorted(h_info))
        strict_match = (
            actual_present
            and hisim_present
            and batch_index_match
            and rank_match
            and mode_match
            and rid_list_match
            and request_info_match
        )
        mismatch_kind = None
        if not actual_present or not hisim_present:
            mismatch_kind = "missing_batch"
        elif not batch_index_match:
            mismatch_kind = "batch_index_mismatch"
        elif not rank_match:
            mismatch_kind = "rank_mismatch"
        elif not mode_match:
            mismatch_kind = "mode_mismatch"
        elif not rid_list_match:
            mismatch_kind = "rid_list_mismatch"
        elif not request_info_shape_match:
            mismatch_kind = "shape_mismatch"
        elif not request_info_match:
            mismatch_kind = "order_mismatch"
        rows.append(
            {
                "index": idx,
                "semantic_type": semantic_type,
                "severity": "error",
                "actual_present": actual_present,
                "hisim_present": hisim_present,
                "actual_batch_index": a.get("batch_index") if a else None,
                "hisim_batch_index": h.get("batch_index") if h else None,
                "batch_index_match": batch_index_match,
                "rank_actual": a.get("rank") if a else None,
                "rank_hisim": h.get("rank") if h else None,
                "rank_match": rank_match,
                "mode_actual": a.get("mode") if a else None,
                "mode_hisim": h.get("mode") if h else None,
                "mode_match": mode_match,
                "rid_list_actual": a.get("rid_list") if a else None,
                "rid_list_hisim": h.get("rid_list") if h else None,
                "rid_list_match": rid_list_match,
                "shape_match": request_info_shape_match,
                "order_match": request_info_match,
                "strict_match": strict_match,
                "mismatch_kind": mismatch_kind,
                "actual_batch_size": len(a_info),
                "hisim_batch_size": len(h_info),
                "actual_request_info": a_info,
                "hisim_request_info": h_info,
                "actual_duration_s": a.get("duration_s") if a else None,
                "hisim_duration_s": h.get("duration_s") if h else None,
                "duration_diff_s": (
                    (h.get("duration_s", 0) - a.get("duration_s", 0)) if a and h else None
                ),
                "actual_raw": a.get("raw") if a else None,
                "hisim_raw": h.get("raw") if h else None,
            }
        )
    return rows


def compare_batches(actual: list[dict[str, Any]], hisim: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return compare_batch_units(actual, hisim, semantic_type="batch_forward")


def request_sort_key(row: dict[str, Any]) -> tuple[float, str]:
    return (
        float(row.get("timestamp", row.get("created_time", 0.0)) or 0.0),
        str(row.get("rid", "")),
    )


def normalize_request_row(row: dict[str, Any], source: str) -> dict[str, Any]:
    requested_output = int(
        row.get("requested_output_length", row.get("output_length", 0)) or 0
    )
    actual_output = int(
        row.get("actual_output_length", len(row.get("output_ids", []))) or 0
    )
    if source == "hisim":
        actual_output = int(row.get("output_length", actual_output) or 0)
    final_reused = row.get("final_reused_tokens")
    if final_reused is None:
        final_reused = row.get("final_prefix_cache_len")
    return {
        "rid": str(row.get("rid", "")),
        "source": source,
        "input_length": int(row.get("input_length", 0) or 0),
        "requested_output_length": requested_output,
        "actual_output_length": actual_output,
        "final_reused_tokens": int(final_reused or 0),
        "queue_start_present": row.get("queue_start") is not None,
        "queue_end_present": row.get("queue_end") is not None,
        "finish_present": row.get("finish_time") is not None or row.get("last_event_time") is not None,
        "raw": row,
    }


def compare_requests(actual_dir: Path, hisim_dir: Path) -> list[dict[str, Any]]:
    actual_rows = sorted(
        event_log.load_jsonl(actual_dir / "requests.jsonl"),
        key=request_sort_key,
    )
    hisim_rows = sorted(
        event_log.load_jsonl(hisim_dir / "request.jsonl"),
        key=request_sort_key,
    )
    actual_by_rid = {
        row["rid"]: row for row in (normalize_request_row(row, "actual") for row in actual_rows)
    }
    hisim_by_rid = {
        row["rid"]: row for row in (normalize_request_row(row, "hisim") for row in hisim_rows)
    }
    ordered_rids = [str(row.get("rid", "")) for row in actual_rows]
    ordered_rids.extend(rid for rid in hisim_by_rid if rid not in set(ordered_rids))
    rows = []
    for idx, rid in enumerate(ordered_rids):
        a = actual_by_rid.get(rid)
        h = hisim_by_rid.get(rid)
        present_match = a is not None and h is not None
        input_match = bool(a and h and a["input_length"] == h["input_length"])
        output_match = bool(
            a
            and h
            and a["requested_output_length"] == h["requested_output_length"]
        )
        reuse_match = bool(
            a and h and a["final_reused_tokens"] == h["final_reused_tokens"]
        )
        strict_match = present_match and input_match and output_match and reuse_match
        mismatch_kind = None
        if not present_match:
            mismatch_kind = "missing_request"
        elif not input_match:
            mismatch_kind = "request_input_length_mismatch"
        elif not output_match:
            mismatch_kind = "request_output_length_mismatch"
        elif not reuse_match:
            mismatch_kind = "request_prefix_reuse_mismatch"
        rows.append(
            {
                "index": idx,
                "semantic_type": "request_lifecycle",
                "severity": "error",
                "rid": rid,
                "strict_match": strict_match,
                "mismatch_kind": mismatch_kind,
                "actual_present": a is not None,
                "hisim_present": h is not None,
                "input_length_match": input_match,
                "output_length_match": output_match,
                "prefix_reuse_match": reuse_match,
                "actual": a,
                "hisim": h,
            }
        )
    return rows


def compare_predictor_events(hisim_dir: Path, expected_count: int) -> list[dict[str, Any]]:
    events = event_log.load_jsonl(hisim_dir / "events.jsonl")
    predictor_rows = []
    session_prefix_prewarm_depth = 0
    for row in events:
        event = row.get("event")
        if event == "hisim_session_prefix_prewarm_begin":
            session_prefix_prewarm_depth += 1
            continue
        if event == "hisim_session_prefix_prewarm_end":
            session_prefix_prewarm_depth = max(0, session_prefix_prewarm_depth - 1)
            continue
        if event not in ("trace_replay_predictor", "trace_replay_predictor_child"):
            continue
        if row.get("excluded_from_metrics") or session_prefix_prewarm_depth:
            continue
        predictor_rows.append(row)
    if not predictor_rows:
        aic_rows = event_log.load_jsonl(hisim_dir / "aic_op_breakdown.jsonl")
        iteration_rows = event_log.load_jsonl(hisim_dir / "iteration.jsonl")
        if aic_rows:
            predictor_rows = []
            for idx, row in enumerate(aic_rows):
                expected_request_info = (
                    iteration_rows[idx].get("request_info")
                    if idx < len(iteration_rows)
                    else None
                )
                request_info = row.get("request_info")
                matched = (
                    expected_request_info is not None
                    and sorted(expected_request_info or [])
                    == sorted(request_info or [])
                )
                predictor_rows.append(
                    {
                        "event": "aic_op_breakdown_predictor",
                        "batch_index": row.get("batch_index", idx),
                        "request_info": request_info,
                        "expected_request_info": expected_request_info,
                        "matched": matched,
                        "duration_s": row.get(
                            "final_predicted_latency_s",
                            row.get("predicted_latency_s"),
                        ),
                        "source_artifact": "aic_op_breakdown.jsonl",
                    }
                )
    duplicate_count = 0
    if (
        expected_count > 0
        and len(predictor_rows) > expected_count
        and len(predictor_rows) % expected_count == 0
    ):
        def predictor_signature(row: dict[str, Any]) -> tuple[str, str, bool]:
            return (
                json.dumps(row.get("request_info"), sort_keys=True),
                json.dumps(row.get("expected_request_info"), sort_keys=True),
                bool(row.get("matched", False)),
            )

        first_chunk = predictor_rows[:expected_count]
        first_signatures = [predictor_signature(row) for row in first_chunk]
        repeated = True
        for start in range(expected_count, len(predictor_rows), expected_count):
            chunk = predictor_rows[start : start + expected_count]
            if [predictor_signature(row) for row in chunk] != first_signatures:
                repeated = False
                break
        if repeated:
            duplicate_count += len(predictor_rows) - expected_count
            predictor_rows = first_chunk
    predictor_rows = sorted(
        predictor_rows,
        key=lambda row: (int(row.get("batch_index", 0) or 0), row.get("ts", 0)),
    )
    deduped_rows = []
    seen_predictor_keys = set()
    for row in predictor_rows:
        key = (
            row.get("event"),
            row.get("batch_index"),
            json.dumps(row.get("request_info"), sort_keys=True),
            json.dumps(row.get("expected_request_info"), sort_keys=True),
            bool(row.get("matched", False)),
        )
        if key in seen_predictor_keys:
            duplicate_count += 1
            continue
        seen_predictor_keys.add(key)
        deduped_rows.append(row)
    predictor_rows = deduped_rows
    out = []
    for idx, row in enumerate(predictor_rows):
        matched = bool(row.get("matched", False))
        request_info = row.get("request_info")
        expected_request_info = row.get("expected_request_info")
        request_info_match = (
            expected_request_info is None
            or sorted(expected_request_info or []) == sorted(request_info or [])
        )
        try:
            batch_index = int(row.get("batch_index", idx) or 0)
        except Exception:
            batch_index = idx
        batch_index_offset = batch_index - idx
        # Child-process predictor events have used both 0-based and 1-based
        # batch_index conventions. Keep the field as diagnostics, but do not
        # make it a semantic failure when the replayed request shape matched.
        batch_index_match = batch_index in (idx, idx + 1)
        strict_match = matched and request_info_match
        mismatch_kind = None
        if not matched or not request_info_match:
            mismatch_kind = "predictor_request_info_mismatch"
        out.append(
            {
                "index": idx,
                "semantic_type": "predictor_replay",
                "severity": "error",
                "batch_index": row.get("batch_index"),
                "strict_match": strict_match,
                "mismatch_kind": mismatch_kind,
                "matched": matched,
                "request_info_match": request_info_match,
                "batch_index_match": batch_index_match,
                "batch_index_offset": batch_index_offset,
                "request_info": request_info,
                "expected_request_info": expected_request_info,
                "duration_s": row.get("duration_s"),
                "duplicate_predictor_event_count": duplicate_count,
                "raw": row,
            }
        )
    if len(predictor_rows) != expected_count:
        out.append(
            {
                "index": len(out),
                "semantic_type": "predictor_replay",
                "severity": "error",
                "strict_match": False,
                "mismatch_kind": "predictor_event_count_mismatch",
                "predictor_event_count": len(predictor_rows),
                "expected_count": expected_count,
            }
        )
    return out


def event_counter(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    return dict(Counter(str(row.get(field, "")) for row in rows if row.get(field)))


def allocator_available_values(rows: list[dict[str, Any]]) -> list[int]:
    values = []
    for row in rows:
        allocator = row.get("allocator") or {}
        value = allocator.get("available_size")
        if isinstance(value, int):
            values.append(value)
    return values


def allocator_transition(row: dict[str, Any]) -> dict[str, Any]:
    allocator = row.get("allocator") or {}
    before = row.get("before") or {}
    available_before = before.get("available_size")
    available_after = allocator.get("available_size")
    delta = None
    if isinstance(available_before, int) and isinstance(available_after, int):
        delta = available_after - available_before
    return {
        "allocator_class": allocator.get("class"),
        "available_before": available_before,
        "available_after": available_after,
        "available_delta": delta,
        "size": allocator.get("size"),
        "page_size": allocator.get("page_size"),
        "result": row.get("result"),
    }


def is_actual_allocator_event(row: dict[str, Any]) -> bool:
    name = str(row.get("event", ""))
    return row.get("phase") == "end" and any(
        name.startswith(prefix) for prefix in ACTUAL_ALLOCATOR_EVENT_PREFIXES
    )


def row_time_s(row: dict[str, Any], base_s: float) -> float:
    return float(row.get("start_ts", row.get("ts", 0.0)) or 0.0) - base_s


def actual_cuda_wall_start_s(row: dict[str, Any], base_s: float) -> float:
    raw = row.get("raw") or row
    start_ts = (
        row.get("cuda_wall_start_ts")
        or raw.get("cuda_wall_start_ts")
        or raw.get("start_ts")
        or raw.get("ts")
        or 0.0
    )
    return float(start_ts or 0.0) - base_s


def actual_cuda_wall_end_s(row: dict[str, Any], base_s: float) -> float | None:
    raw = row.get("raw") or row
    end_ts = row.get("cuda_wall_end_ts") or raw.get("cuda_wall_end_ts")
    if end_ts is None:
        return None
    return float(end_ts or 0.0) - base_s


def actual_cuda_wall_args(row: dict[str, Any]) -> dict[str, Any]:
    raw = row.get("raw") or row
    return {
        "cuda_record_start_ts": row.get(
            "cuda_record_start_ts", raw.get("cuda_record_start_ts")
        ),
        "cuda_record_end_ts": row.get(
            "cuda_record_end_ts", raw.get("cuda_record_end_ts")
        ),
        "cuda_wall_start_ts": row.get(
            "cuda_wall_start_ts", raw.get("cuda_wall_start_ts")
        ),
        "cuda_wall_end_ts": row.get("cuda_wall_end_ts", raw.get("cuda_wall_end_ts")),
        "cuda_wall_time_estimated": row.get(
            "cuda_wall_time_estimated", raw.get("cuda_wall_time_estimated")
        ),
        "cuda_stream_id": row.get("cuda_stream_id", raw.get("cuda_stream_id")),
        "cuda_stream_repr": row.get("cuda_stream_repr", raw.get("cuda_stream_repr")),
        "inter_cuda_gap_ms": row.get(
            "inter_cuda_gap_ms", raw.get("inter_cuda_gap_ms")
        ),
        "inter_cuda_gap_s": row.get("inter_cuda_gap_s", raw.get("inter_cuda_gap_s")),
        "inter_cuda_gap_source": row.get(
            "inter_cuda_gap_source", raw.get("inter_cuda_gap_source")
        ),
        "inter_cuda_gap_error": row.get(
            "inter_cuda_gap_error", raw.get("inter_cuda_gap_error")
        ),
        "previous_cuda_batch_id": row.get(
            "previous_cuda_batch_id", raw.get("previous_cuda_batch_id")
        ),
        "previous_cuda_batch_index": row.get(
            "previous_cuda_batch_index", raw.get("previous_cuda_batch_index")
        ),
        "cuda_wall_start_fallback": raw.get("cuda_wall_start_ts") is None,
    }


def batch_forward_duration_s(row: dict[str, Any]) -> tuple[float, str]:
    if row.get("replay_duration_s") is not None:
        return float(row.get("replay_duration_s") or 0.0), str(
            row.get("replay_duration_source") or "replay_duration_s"
        )
    if row.get("duration_cuda_s") is not None:
        return float(row.get("duration_cuda_s") or 0.0), "cuda_event"
    if row.get("duration_cuda_ms") is not None:
        return float(row.get("duration_cuda_ms") or 0.0) / 1000.0, "cuda_event"
    if row.get("duration_s") is not None:
        return float(row.get("duration_s") or 0.0), "host_wall"
    if row.get("start_ts") is not None and row.get("end_ts") is not None:
        return float(row["end_ts"]) - float(row["start_ts"]), "host_wall"
    return 0.0, "missing"


def host_duration_s(row: dict[str, Any]) -> float:
    if row.get("host_duration_s") is not None:
        return float(row.get("host_duration_s") or 0.0)
    if row.get("duration_s") is not None:
        return float(row.get("duration_s") or 0.0)
    if row.get("start_ts") is not None and row.get("end_ts") is not None:
        return float(row["end_ts"]) - float(row["start_ts"])
    return 0.0


def event_duration_s(row: dict[str, Any]) -> float:
    if row.get("duration_s") is not None:
        return float(row.get("duration_s") or 0.0)
    if row.get("start_ts") is not None and row.get("end_ts") is not None:
        return float(row["end_ts"]) - float(row["start_ts"])
    return 0.0


def compact_request_details(requests: list[Any]) -> list[dict[str, Any]]:
    details = []
    for req in requests or []:
        if not isinstance(req, dict):
            continue
        details.append(
            {
                "rid": req.get("rid"),
                "input_length": req.get("input_length"),
                "past_kv_length": req.get("past_kv_length"),
                "prefix_len": req.get("prefix_len"),
                "cached_tokens": req.get("cached_tokens"),
                "output_length_so_far": req.get("output_length_so_far"),
                "req_pool_idx": req.get("req_pool_idx"),
                "finished": req.get("finished"),
            }
        )
    return details


def batch_trace_args(row: dict[str, Any]) -> dict[str, Any]:
    raw = row.get("raw") or row
    duration_s = row.get("duration_s", raw.get("duration_s"))
    args = {
        "batch_index": row.get("batch_index", raw.get("batch_index")),
        "mode": row.get("mode", raw.get("mode")),
        "rank": row.get("rank", normalize_rank(raw.get("rank"))),
        "batch_size": row.get("batch_size", raw.get("batch_size")),
        "request_info": row.get("request_info", extract_request_info(raw)),
        "rid_list": row.get("rid_list", extract_rid_list(raw)),
        "duration_ms": None if duration_s is None else float(duration_s) * 1000.0,
        "duration_source": row.get("duration_source", raw.get("duration_source")),
        "host_duration_ms": None
        if row.get("host_duration_s", raw.get("host_duration_s")) is None
        else float(row.get("host_duration_s", raw.get("host_duration_s"))) * 1000.0,
        "duration_cuda_ms": row.get("duration_cuda_ms", raw.get("duration_cuda_ms")),
        "cuda_timing_enabled": raw.get("cuda_timing_enabled"),
        "extend_num_tokens": raw.get("extend_num_tokens"),
        "seq_lens_cpu": raw.get("seq_lens_cpu"),
        "requests": compact_request_details(raw.get("requests") or []),
    }
    memory = raw.get("memory")
    if memory:
        args["memory"] = memory
    return args


def chrome_metadata(
    events: list[dict[str, Any]],
    pid: int,
    process_name: str,
    threads: dict[int, str],
    *,
    process_sort_index: int | None = None,
) -> None:
    process_args: dict[str, Any] = {"name": process_name}
    if process_sort_index is not None:
        process_args["sort_index"] = process_sort_index
    events.append({"name": "process_name", "ph": "M", "pid": pid, "args": process_args})
    for tid, name in sorted(threads.items(), key=lambda item: (item[1], item[0])):
        events.append(
            {
                "name": "thread_name",
                "ph": "M",
                "pid": pid,
                "tid": tid,
                "args": {"name": name},
            }
        )
        events.append(
            {
                "name": "thread_sort_index",
                "ph": "M",
                "pid": pid,
                "tid": tid,
                "args": {"sort_index": tid},
            }
        )


def remap_trace_processes_for_main_view(events: list[dict[str, Any]]) -> None:
    pid_map = {
        4: 1,  # raw_sglang: primary observed baseline
        2: 2,  # hisim_simulation: primary simulation target
        1: 3,  # actual_sglang_wall: debug/source collection
        5: 4,  # torch_profile_probe_aligned: debug/source collection
    }
    for event in events:
        pid = event.get("pid")
        if pid in pid_map:
            event["pid"] = pid_map[pid]


def build_coverage_rows(actual_dir: Path, hisim_dir: Path) -> list[dict[str, Any]]:
    actual_events = event_log.load_jsonl(actual_dir / "events.jsonl")
    hisim_events = event_log.load_jsonl(hisim_dir / "events.jsonl")
    actual_micro = [
        row for row in actual_events if row.get("event") == "scheduler_micro"
    ]
    actual_kv = [
        row
        for row in actual_micro
        if is_actual_allocator_micro(row)
    ]
    hisim_kv = [
        row
        for row in hisim_events
        if any(str(row.get("event", "")).startswith(prefix) for prefix in HISIM_KV_EVENT_PREFIXES)
    ]
    hisim_allocator_available = allocator_available_values(hisim_kv)
    return [
        {
            "index": 0,
            "semantic_type": "trace_coverage",
            "severity": "warn",
            "strict_match": bool(actual_micro),
            "mismatch_kind": None if actual_micro else "actual_scheduler_micro_missing",
            "actual_scheduler_micro_event_count": len(actual_micro),
            "actual_scheduler_micro_names": event_counter(actual_micro, "name"),
        },
        {
            "index": 1,
            "semantic_type": "trace_coverage",
            "severity": "warn",
            "strict_match": bool(actual_kv),
            "mismatch_kind": None if actual_kv else "actual_kv_micro_missing",
            "actual_kv_micro_event_count": len(actual_kv),
            "actual_kv_micro_names": event_counter(actual_kv, "name"),
        },
        {
            "index": 2,
            "semantic_type": "trace_coverage",
            "severity": "warn",
            "strict_match": bool(hisim_kv),
            "mismatch_kind": None if hisim_kv else "hisim_kv_trace_missing",
            "hisim_kv_event_count": len(hisim_kv),
            "hisim_kv_event_names": event_counter(hisim_kv, "event"),
            "hisim_allocator_available_min": min(hisim_allocator_available)
            if hisim_allocator_available
            else None,
            "hisim_allocator_available_max": max(hisim_allocator_available)
            if hisim_allocator_available
            else None,
        },
    ]


def build_semantic_compare(
    actual_dir: Path,
    hisim_dir: Path,
    actual_forward: list[dict[str, Any]],
    hisim_forward: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    selected_rows = compare_batch_units(
        normalize_actual_selected_batches(actual_dir),
        normalize_hisim_decisions(hisim_dir),
        semantic_type="scheduler_decision",
    )
    for row in selected_rows:
        row["actual_raw_event"] = "batch_selected"
        row["hisim_raw_event"] = "iteration.jsonl"

    forward_rows = compare_batch_units(
        actual_forward,
        hisim_forward,
        semantic_type="batch_forward",
    )
    request_rows = compare_requests(actual_dir, hisim_dir)
    predictor_rows = compare_predictor_events(hisim_dir, expected_count=len(hisim_forward))
    coverage_rows = build_coverage_rows(actual_dir, hisim_dir)
    return selected_rows + forward_rows + request_rows + predictor_rows + coverage_rows


def write_semantic_summary(out_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    error_rows = [row for row in rows if row.get("severity") == "error"]
    warn_rows = [row for row in rows if row.get("severity") == "warn"]
    error_mismatches = [row for row in error_rows if not row.get("strict_match")]
    warn_mismatches = [row for row in warn_rows if not row.get("strict_match")]
    counts_by_type = Counter(str(row.get("semantic_type")) for row in rows)
    error_mismatch_counts_by_type = Counter(
        str(row.get("semantic_type")) for row in error_mismatches
    )
    warning_counts_by_type = Counter(
        str(row.get("semantic_type")) for row in warn_mismatches
    )
    summary = {
        "semantic_row_count": len(rows),
        "semantic_error_row_count": len(error_rows),
        "semantic_warn_row_count": len(warn_rows),
        "semantic_mismatch_count": len(error_mismatches),
        "semantic_warning_count": len(warn_mismatches),
        "semantic_counts_by_type": dict(counts_by_type),
        "semantic_error_mismatch_counts_by_type": dict(error_mismatch_counts_by_type),
        "semantic_warning_counts_by_type": dict(warning_counts_by_type),
        "first_semantic_mismatch_type": error_mismatches[0].get("semantic_type")
        if error_mismatches
        else None,
        "first_semantic_mismatch_kind": error_mismatches[0].get("mismatch_kind")
        if error_mismatches
        else None,
        "first_semantic_warning_kind": warn_mismatches[0].get("mismatch_kind")
        if warn_mismatches
        else None,
    }
    with (out_dir / "semantic_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    return summary


def chrome_event(name: str, pid: int, tid: int, start_s: float, dur_s: float, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "cat": "hisim_sglang_compare",
        "ph": "X",
        "pid": pid,
        "tid": tid,
        "ts": int(start_s * 1_000_000),
        "dur": max(int(dur_s * 1_000_000), 1),
        "args": args,
    }


def chrome_instant(name: str, pid: int, tid: int, ts_s: float, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "cat": "hisim_sglang_compare",
        "ph": "i",
        "s": "t",
        "pid": pid,
        "tid": tid,
        "ts": int(ts_s * 1_000_000),
        "args": args,
    }


def chrome_counter(name: str, pid: int, tid: int, ts_s: float, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "cat": "hisim_sglang_compare",
        "ph": "C",
        "pid": pid,
        "tid": tid,
        "ts": int(ts_s * 1_000_000),
        "args": args,
    }


def actual_micro_tid(row: dict[str, Any]) -> int:
    resource = row.get("resource")
    if resource == "actual_kv":
        return TID_KV_CACHE_OPS
    if resource == "actual_req_pool":
        return TID_REQ_POOL_OPS
    if row.get("name") in ACTUAL_KV_MICRO_NAMES:
        return TID_KV_CACHE_OPS
    return TID_SCHEDULER_CONTROL


def actual_trace_base_s(actual: list[dict[str, Any]], actual_events: list[dict[str, Any]]) -> float:
    starts = []
    for row in actual_events:
        event = row.get("event")
        if event == "actual_client_request_begin":
            starts.append(float(row.get("ts", 0.0) or 0.0))
        elif event == "request_recv":
            starts.append(
                float(row.get("timestamp", row.get("ts", 0.0)) or 0.0)
            )
        elif event in ("batch_forward", "batch_selected", "batch_process_result"):
            starts.append(float(row.get("start_ts", row.get("ts", 0.0)) or 0.0))
    if starts:
        return min(starts)
    if actual:
        return float(actual[0].get("raw", {}).get("start_ts", 0.0) or 0.0)
    return 0.0



def _populate_actual_metric_start_by_rid(
    actual_dir: Path,
    out: dict[str, float],
) -> None:
    """Populate metric-aligned TTFT start per request from requests.jsonl.

    Uses ``queue_start`` as the metric start (when the scheduler begins
    processing the request). Falls back to ``timestamp`` (request creation)
    when ``queue_start`` is unavailable.
    """
    path = actual_dir / "requests.jsonl"
    if not path.exists():
        return
    try:
        for line in path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rid = str(row.get("rid", ""))
            if not rid:
                continue
            queue_start = row.get("queue_start")
            if queue_start is not None:
                out[rid] = float(queue_start)
            else:
                ts = row.get("timestamp")
                if ts is not None:
                    out[rid] = float(ts)
    except Exception:
        pass


def write_actual_semantic_trace(
    events: list[dict[str, Any]],
    actual_events: list[dict[str, Any]],
    base_s: float,
    projection_by_batch: dict[int, dict[str, Any]],
    actual_dir: Path | None = None,
) -> None:
    selected_index = 0
    process_result_index = 0
    request_start_by_rid: dict[str, float] = {}
    request_created_by_rid: dict[str, float] = {}
    request_metric_start_by_rid: dict[str, float] = {}
    request_first_output_ts_by_rid: dict[str, float] = {}
    request_last_output_ts_by_rid: dict[str, float] = {}
    request_output_count_by_rid: dict[str, int] = {}
    if actual_dir is not None:
        _populate_actual_metric_start_by_rid(actual_dir, request_metric_start_by_rid)
    for row in sorted(actual_events, key=lambda item: (item.get("ts", 0), item.get("start_ts", 0))):
        event = row.get("event")
        phase = row.get("phase")
        ts_s = row_time_s(row, base_s)
        if ts_s < 0:
            if event == "batch_selected":
                ts_s = 0.0
            else:
                continue

        if event == "batch_selected" and is_primary_rank(row):
            batch_index = int(row.get("batch_index", selected_index) or selected_index)
            args = batch_trace_args(row)
            args["batch_index"] = batch_index
            args.update(actual_scheduler_projection_args(projection_by_batch.get(batch_index)))
            events.append(
                chrome_instant(
                    f"actual_select_{row.get('mode', 'UNKNOWN')}",
                    1,
                    TID_SCHEDULER_DECISION,
                    ts_s,
                    args,
                )
            )
            projection = projection_by_batch.get(batch_index)
            if projection:
                kv_available = projection.get("kv_available_after")
                req_pool_available = projection.get("req_pool_available_after")
                if isinstance(kv_available, int):
                    events.append(
                        chrome_counter(
                            "kv_effective_available_size",
                            1,
                            TID_KV_EFFECTIVE_AVAILABLE,
                            ts_s,
                            {
                                "available_size": kv_available,
                                "source_value": "actual_scheduler_projection",
                                "projection": projection.get("projection"),
                                "alignment_standard": projection.get("alignment_standard"),
                                "alignment_basis": projection.get("alignment_basis"),
                                "projection_space": projection.get("projection_space"),
                                "projection_role": projection.get("kv_projection_role"),
                                "effective_available_rule": projection.get("kv_effective_available_rule"),
                                "capacity_source": projection.get("kv_projection_capacity_source"),
                                "compare_target": projection.get("kv_projection_compare_target"),
                            },
                        )
                    )
                if isinstance(req_pool_available, int):
                    events.append(
                        chrome_counter(
                            "req_pool_effective_available_size",
                            1,
                            TID_REQ_POOL_EFFECTIVE_AVAILABLE,
                            ts_s,
                            {
                                "available_size": req_pool_available,
                                "source_value": "actual_scheduler_projection",
                                "projection": projection.get("projection"),
                                "alignment_standard": projection.get("alignment_standard"),
                                "alignment_basis": projection.get("alignment_basis"),
                                "projection_space": projection.get("projection_space"),
                                "projection_role": projection.get("req_pool_projection_role"),
                                "effective_available_rule": projection.get("req_pool_effective_available_rule"),
                                "capacity_source": projection.get("req_pool_projection_capacity_source"),
                                "compare_target": projection.get("req_pool_projection_compare_target"),
                            },
                        )
                    )
            selected_index += 1
        elif event == "batch_process_result" and is_primary_rank(row):
            batch_index = int(row.get("batch_index", process_result_index) or process_result_index)
            args = batch_trace_args(row)
            args["batch_index"] = batch_index
            args.update(actual_scheduler_projection_args(projection_by_batch.get(batch_index)))
            events.append(
                chrome_instant(
                    f"actual_process_result_{row.get('mode', 'UNKNOWN')}",
                    1,
                    TID_SCHEDULER_DECISION,
                    ts_s,
                    args,
                )
            )
            process_result_index += 1
            process_ts_abs = float(row.get("ts", 0.0) or 0.0)
            for req in row.get("requests") or []:
                if not isinstance(req, dict):
                    continue
                rid = str(req.get("rid", ""))
                if not rid:
                    continue
                try:
                    output_len = int(req.get("output_length_so_far") or 0)
                except (TypeError, ValueError):
                    output_len = 0
                previous_output_len = request_output_count_by_rid.get(rid, 0)
                if output_len <= previous_output_len:
                    continue
                request_output_count_by_rid[rid] = output_len
                token_args = {
                    "rid": rid,
                    "batch_index": batch_index,
                    "mode": row.get("mode"),
                    "output_length_so_far": output_len,
                    "finished": req.get("finished"),
                    "input_length": req.get("input_length"),
                    "past_kv_length": req.get("past_kv_length"),
                    "prefix_len": req.get("prefix_len"),
                    "ttft_origin": "metric_aligned_queue_start",
                    "client_to_scheduler_excluded_from_ttft": False,
                }
                request_start_abs = request_start_by_rid.get(rid)
                metric_start_abs = request_metric_start_by_rid.get(rid, request_start_abs)
                if output_len == 1 and metric_start_abs is not None:
                    token_args["ttft_s"] = process_ts_abs - metric_start_abs
                    if request_start_abs is not None and request_start_abs != metric_start_abs:
                        token_args["scheduler_ttft_s"] = process_ts_abs - request_start_abs
                    created_abs = request_created_by_rid.get(rid)
                    if created_abs is not None:
                        token_args["request_created_to_scheduler_s"] = (
                            metric_start_abs - created_abs
                        )
                    token_name = "actual_first_token"
                    request_first_output_ts_by_rid.setdefault(rid, process_ts_abs)
                else:
                    last_output_ts = request_last_output_ts_by_rid.get(rid)
                    if last_output_ts is not None:
                        token_args["itl_s"] = process_ts_abs - last_output_ts
                    token_name = "actual_token_output"
                request_last_output_ts_by_rid[rid] = process_ts_abs
                events.append(
                    chrome_instant(
                        token_name,
                        1,
                        TID_REQUEST_LIFECYCLE_DEBUG,
                        ts_s,
                        token_args,
                    )
                )
        elif event == "scheduler_micro":
            name = str(row.get("name", "scheduler_micro"))
            tid = actual_micro_tid(row)
            args = {
                "name": name,
                "phase": phase,
                "mode": row.get("mode"),
                "duration_ms": event_duration_s(row) * 1000.0,
                "batch_size": row.get("batch_size"),
                "rid_list": row.get("rid_list"),
                "seq_lens_cpu": row.get("seq_lens_cpu"),
                "request_info": row.get("request_info"),
                "resource": row.get("resource"),
                "allocator_class": row.get("allocator_class"),
                "available_before": row.get("available_before"),
                "available_after": row.get("available_after"),
                "available_delta": row.get("available_delta"),
                "allocator_before": row.get("allocator_before"),
                "allocator_after": row.get("allocator_after"),
                "req_pool_available_before": row.get("req_pool_available_before"),
                "req_pool_available_after": row.get("req_pool_available_after"),
                "req_pool_available_delta": row.get("req_pool_available_delta"),
                "req_pool_allocator_before": row.get("req_pool_allocator_before"),
                "req_pool_allocator_after": row.get("req_pool_allocator_after"),
            }
            if phase == "end" and event_duration_s(row) > 0:
                events.append(
                    chrome_event(
                        f"actual_{name}",
                        1,
                        tid,
                        ts_s,
                        event_duration_s(row),
                        args,
                    )
                )
                available = row.get("available_after")
                resource = row.get("resource")
                if isinstance(available, int) and resource in ("actual_kv", "actual_req_pool"):
                    counter_tid = (
                        TID_ACTUAL_PHYSICAL_KV_AVAILABLE_DEBUG
                        if resource == "actual_kv"
                        else TID_ACTUAL_PHYSICAL_REQ_POOL_AVAILABLE_DEBUG
                    )
                    events.append(
                        chrome_counter(
                            f"{resource}_physical_available_size",
                            1,
                            counter_tid,
                            ts_s,
                            {
                                "available_size": available,
                                "source_value": "actual_physical_allocator",
                            },
                        )
                    )
            elif phase == "instant":
                events.append(chrome_instant(f"actual_{name}", 1, tid, ts_s, args))
        elif is_actual_allocator_event(row):
            name = str(event)
            family = "actual_kv" if name.startswith("kv_") else "actual_req_pool"
            tid = TID_KV_CACHE_OPS if family == "actual_kv" else TID_REQ_POOL_OPS
            args = {
                "time_domain": "actual_wall_clock_aligned_to_first_observed_event",
                "event": name,
                "family": family,
                **allocator_transition(row),
            }
            events.append(chrome_instant(f"actual_{name}", 1, tid, ts_s, args))
            available = args.get("available_after")
            if isinstance(available, int):
                counter_tid = (
                    TID_ACTUAL_PHYSICAL_KV_AVAILABLE_DEBUG
                    if family == "actual_kv"
                    else TID_ACTUAL_PHYSICAL_REQ_POOL_AVAILABLE_DEBUG
                )
                events.append(
                    chrome_counter(
                        f"{family}_physical_available_size",
                        1,
                        counter_tid,
                        ts_s,
                        {
                            "available_size": available,
                            "source_value": "actual_physical_allocator",
                        },
                    )
                )
        elif event == "request_recv":
            rid = str(row.get("rid", ""))
            request_start_abs = float(
                row.get("timestamp", row.get("ts", 0.0)) or 0.0
            )
            request_start_s = request_start_abs - base_s
            if rid:
                request_created_by_rid[rid] = request_start_abs
                request_start_by_rid[rid] = float(row.get("ts", 0.0) or 0.0)
            if request_start_s >= 0:
                events.append(
                    chrome_instant(
                        "actual_request_client_start",
                        1,
                        TID_REQUEST_LIFECYCLE_DEBUG,
                        request_start_s,
                        {
                            "rid": row.get("rid"),
                            "input_length": row.get("input_length"),
                            "requested_output_length": row.get("requested_output_length"),
                            "rank": row.get("rank"),
                            "time_domain": "actual_request_created_time",
                            "note": (
                                "This is SGLang request created_time, not the raw "
                                "client POST start. The scheduler-internal TTFT "
                                "origin is actual_request_recv."
                            ),
                        },
                    )
                )
                if ts_s > request_start_s:
                    events.append(
                        chrome_event(
                            "actual_request_client_to_scheduler",
                            1,
                            TID_REQUEST_LIFECYCLE_DEBUG,
                            request_start_s,
                            ts_s - request_start_s,
                            {
                                "rid": row.get("rid"),
                                "duration_ms": (ts_s - request_start_s) * 1000.0,
                                "time_domain": "actual_wall_clock",
                                "note": (
                                    "Client/API ingress to scheduler receive interval "
                                    "from request timestamp to request_recv trace event."
                                ),
                            },
                        )
                    )
            events.append(
                chrome_instant(
                    "actual_request_recv",
                    1,
                    TID_REQUEST_LIFECYCLE_DEBUG,
                    ts_s,
                    {
                        "rid": row.get("rid"),
                        "input_length": row.get("input_length"),
                        "requested_output_length": row.get("requested_output_length"),
                        "rank": row.get("rank"),
                    },
                )
            )
        elif event == "batch_forward" and row.get("memory"):
            memory = row.get("memory") or {}
            counter_args = {
                key: value
                for key, value in memory.items()
                if isinstance(value, (int, float)) and key.endswith("_bytes")
            }
            if counter_args:
                events.append(
                    chrome_counter(
                        "actual_cuda_memory",
                        1,
                        TID_CUDA_MEMORY_DEBUG,
                        ts_s,
                        counter_args,
                    )
                )
    for rid, first_output_ts in request_first_output_ts_by_rid.items():
        last_output_ts = request_last_output_ts_by_rid.get(rid)
        output_count = request_output_count_by_rid.get(rid, 0)
        if last_output_ts is None or last_output_ts <= first_output_ts or output_count <= 1:
            continue
        tpot_s = (last_output_ts - first_output_ts) / max(output_count - 1, 1)
        events.append(
            chrome_event(
                "actual_tpot_window",
                1,
                TID_REQUEST_LIFECYCLE_DEBUG,
                first_output_ts - base_s,
                last_output_ts - first_output_ts,
                {
                    "rid": rid,
                    "output_count": output_count,
                    "tpot_excluding_first_s": tpot_s,
                },
            )
        )


def write_actual_request_summary_trace(
    events: list[dict[str, Any]],
    actual_dir: Path,
    base_s: float,
) -> None:
    path = actual_dir / "requests.jsonl"
    if not path.exists():
        return
    client_metrics_by_rid = load_actual_client_metrics(actual_dir)
    for row in event_log.load_jsonl(path):
        rid = str(row.get("rid", ""))
        request_created = row.get("timestamp")
        queue_start_val = row.get("queue_start")
        finish = row.get("finish_time") or row.get("last_event_time")
        e2e_source = "requests_jsonl_timestamp_to_finish"
        client_metrics = client_metrics_by_rid.get(rid) or {}
        client_e2e = client_metrics.get("e2e_latency")
        client_response_ts = client_metrics.get("response_sent_to_client_ts")
        client_start_ts = client_metrics.get("request_start_ts")
        if client_start_ts is not None:
            client_start_s = float(client_start_ts) - base_s
        elif client_response_ts is not None and client_e2e is not None:
            client_start_s = float(client_response_ts) - float(client_e2e) - base_s
        else:
            client_start_s = None
        if client_start_s is None and request_created is not None:
            client_start_s = float(request_created) - base_s

        if client_start_s is not None and client_start_s >= 0 and client_e2e is not None and float(client_e2e) >= 0:
            events.append(
                chrome_event(
                        "actual_client_request_e2e",
                        1,
                        TID_REQUEST_LIFECYCLE_DEBUG,
                        client_start_s,
                        float(client_e2e or 0.0),
                        {
                            "rid": rid,
                            "duration_ms": float(client_e2e or 0.0) * 1000.0,
                            "e2e_source": "client_metrics",
                            "time_domain": "actual_client_visible_serving",
                            "includes_http_client_to_scheduler": True,
                            "client_response_sent_to_client_ts": client_response_ts,
                            "first_byte_latency_s": client_metrics.get("first_byte_latency"),
                            "warmup_request_count": client_metrics.get("warmup_request_count"),
                            "flush_cache_after_warmup": client_metrics.get("flush_cache_after_warmup"),
                        },
                    )
                )
        # Main actual_request_e2e uses metric-aligned start: timestamp -> finish_time.
        # Queue/scheduler wait is preserved as a debug sub-interval below.
        if request_created is not None and finish is not None:
            start_s = float(request_created) - base_s
            dur_s = float(finish) - float(request_created)
            if start_s >= 0 and dur_s >= 0:
                scheduler_wait_s = None
                if queue_start_val is not None:
                    scheduler_wait_s = float(queue_start_val) - float(request_created)
                events.append(
                    chrome_event(
                        "actual_request_e2e",
                        1,
                        TID_REQUEST_LIFECYCLE_DEBUG,
                        start_s,
                        dur_s,
                        {
                            "rid": rid,
                            "input_length": row.get("input_length"),
                            "requested_output_length": row.get("requested_output_length"),
                            "actual_output_length": row.get("actual_output_length"),
                            "e2e_latency_s": dur_s,
                            "e2e_source": e2e_source,
                            "time_domain": "actual_request_created_to_finish",
                            "e2e_origin": "request_created_to_finish",
                            "client_to_scheduler_included": True,
                            "request_created_to_scheduler_s": scheduler_wait_s,
                            "client_response_sent_to_client_ts": client_response_ts,
                            "first_byte_latency_s": client_metrics.get("first_byte_latency"),
                            "warmup_request_count": client_metrics.get("warmup_request_count"),
                            "flush_cache_after_warmup": client_metrics.get("flush_cache_after_warmup"),
                        },
                    )
                )
        queue_start = row.get("queue_start")
        queue_end = row.get("queue_end")
        if queue_start is not None and queue_end is not None:
            start_s = float(queue_start or 0.0) - base_s
            dur_s = float(queue_end or 0.0) - float(queue_start or 0.0)
            if start_s >= 0 and dur_s >= 0:
                events.append(
                    chrome_event(
                        "actual_request_queue_to_selected",
                        1,
                        TID_REQUEST_LIFECYCLE_DEBUG,
                        start_s,
                        dur_s,
                        {
                            "rid": rid,
                            "duration_ms": dur_s * 1000.0,
                        },
                    )
                )


def load_json_payload_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return []
    if not text:
        return []

    def coerce_rows(payload: Any) -> list[dict[str, Any]]:
        if isinstance(payload, dict):
            return [payload]
        if isinstance(payload, list):
            return [row for row in payload if isinstance(row, dict)]
        return []

    try:
        return coerce_rows(json.loads(text))
    except json.JSONDecodeError:
        rows: list[dict[str, Any]] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.extend(coerce_rows(json.loads(line)))
            except json.JSONDecodeError:
                continue
        return rows


def load_stdout_summary(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    last_payload = None
    for line in lines:
        if STDOUT_SUMMARY_PREFIX not in line:
            continue
        try:
            prefix_idx = line.find(STDOUT_SUMMARY_PREFIX)
            payload = json.loads(line[prefix_idx + len(STDOUT_SUMMARY_PREFIX) :])
            if isinstance(payload, dict):
                last_payload = payload
        except json.JSONDecodeError:
            continue
    return last_payload


def mean_or_none(values: list[float]) -> float | None:
    return mean(values) if values else None


def ms_or_none(value_s: float | None) -> float | None:
    return None if value_s is None else value_s * 1000.0


def trace_summary_from_actual(actual_dir: Path) -> dict[str, Any]:
    rows = event_log.load_jsonl(actual_dir / "events.jsonl")
    e2e = []
    ttft = []
    tpot = []
    for row in rows:
        event = row.get("event")
        if event == "actual_client_request_e2e" and row.get("excluded_from_compare") is not True:
            duration_s = row.get("duration_s")
            if duration_s is not None:
                e2e.append(float(duration_s))
        elif event in ("actual_stream_first_token", "actual_first_token"):
            first_token_latency = row.get("first_token_latency_s")
            if first_token_latency is not None:
                ttft.append(float(first_token_latency))
        elif event in ("actual_stream_token_output", "actual_token_output"):
            pass
        elif event == "actual_tpot_window":
            tpot_s = row.get("tpot_excluding_first_s") or row.get("tpot_s")
            if tpot_s is not None:
                tpot.append(float(tpot_s))
    return {
        "completed": len(e2e),
        "num_requests": len(e2e),
        "mean_e2e_latency_ms": ms_or_none(mean_or_none(e2e)),
        "mean_ttft_ms": ms_or_none(mean_or_none(ttft)),
        "mean_tpot_ms": ms_or_none(mean_or_none(tpot)),
    }


def trace_summary_from_hisim(hisim_dir: Path) -> dict[str, Any]:
    rows = event_log.load_jsonl(hisim_dir / "request.jsonl")
    e2e = []
    ttft = []
    tpot = []
    itl = []
    total_input = 0
    total_output = 0
    created_times: list[float] = []
    last_event_times: list[float] = []
    for row in rows:
        created_times.append(float(row.get("created_time", 0.0) or 0.0))
        last_event_times.append(float(row.get("last_event_time", 0.0) or 0.0))
        gen_latencies = row.get("gen_token_latencies") or []
        if not gen_latencies:
            continue
        try:
            gen_latencies_f = [float(x or 0.0) for x in gen_latencies]
        except (TypeError, ValueError):
            continue
        total_input += int(row.get("input_length") or 0)
        output_length = int(row.get("output_length") or len(gen_latencies_f))
        total_output += output_length
        e2e.append(sum(gen_latencies_f))
        ttft.append(gen_latencies_f[0])
        if len(gen_latencies_f) > 1:
            inter_token_latencies = gen_latencies_f[1:]
            # Match SGLang's TPOT definition: first-to-last token window
            # divided by output_tokens - 1.  A HiSim request can contain an
            # extra scheduler/response-completion interval, so list length is
            # not the denominator.
            tpot_value = sum(inter_token_latencies) / max(output_length - 1, 1)
            tpot.append(tpot_value)
            itl.append(tpot_value)
    # Workload wall span: from earliest request creation to latest request finish.
    if created_times and last_event_times:
        duration = max(last_event_times) - min(created_times)
    else:
        duration = max(e2e) if e2e else None
    return {
        "completed": len(e2e),
        "num_requests": len(e2e),
        "duration": duration,
        "total_input": total_input or None,
        "total_output": total_output or None,
        "input_throughput": (
            None if duration is None or duration <= 0 else total_input / duration
        ),
        "mean_e2e_latency_ms": ms_or_none(mean_or_none(e2e)),
        "mean_ttft_ms": ms_or_none(mean_or_none(ttft)),
        "mean_tpot_ms": ms_or_none(mean_or_none(tpot)),
        "mean_itl_ms": ms_or_none(mean_or_none(itl)),
    }


def trace_summary_from_raw(raw_dir: Path) -> dict[str, Any]:
    rows = event_log.load_jsonl(raw_dir / "raw_events.jsonl")
    e2e: list[float] = []
    completed = 0
    total_input = 0
    total_output = 0
    request_start_ts: float | None = None
    all_start_ts: list[float] = []
    all_end_ts: list[float] = []
    token_state_by_rid: dict[str, dict[str, Any]] = {}
    itl: list[float] = []
    for row in rows:
        if row.get("excluded_from_compare"):
            continue
        event = row.get("event")
        if event == "raw_request_e2e":
            start_ts = row.get("start_ts")
            if start_ts is not None:
                try:
                    start_f = float(start_ts)
                except (TypeError, ValueError):
                    start_f = None
                if start_f is not None:
                    request_start_ts = start_f
                    all_start_ts.append(start_f)
            duration_s = row.get("duration_s")
            rid_list = row.get("rid_list") or []
            if duration_s is not None:
                try:
                    duration_f = float(duration_s)
                except (TypeError, ValueError):
                    duration_f = None
                if duration_f is not None:
                    count = len(rid_list) or 1
                    total_input += count * int(
                        row.get("payload_summary", {}).get("input_len", 0) or 0
                    )
                    e2e.extend([duration_f] * count)
                    completed += count
                    total_output += count * int(
                        row.get("payload_summary", {}).get("output_len", 0) or 0
                    )
                    if start_f is not None:
                        all_end_ts.append(start_f + duration_f)
        elif event in ("raw_first_token", "raw_token_output"):
            rid = str(row.get("rid", ""))
            if not rid:
                continue
            try:
                ts = float(row.get("ts"))
            except (TypeError, ValueError):
                continue
            state = token_state_by_rid.setdefault(
                rid,
                {
                    "first_ts": None,
                    "first_token_latency_s": None,
                    "last_ts": None,
                    "output_count": 0,
                },
            )
            output_count = row.get("output_count") or row.get("output_length_so_far")
            itl_s = row.get("itl_s")
            if itl_s is not None:
                try:
                    itl.append(float(itl_s))
                except (TypeError, ValueError):
                    pass
            try:
                output_count_int = int(output_count or 0)
            except (TypeError, ValueError):
                output_count_int = 0
            state["output_count"] = max(int(state["output_count"] or 0), output_count_int)
            state["last_ts"] = ts
            if event == "raw_first_token" or state["first_ts"] is None:
                state["first_ts"] = ts
                first_token_latency = row.get("first_token_latency_s")
                if first_token_latency is not None:
                    try:
                        state["first_token_latency_s"] = float(first_token_latency)
                    except (TypeError, ValueError):
                        state["first_token_latency_s"] = None

    ttft: list[float] = []
    tpot: list[float] = []
    token_total_output = 0
    for state in token_state_by_rid.values():
        output_count = int(state.get("output_count") or 0)
        token_total_output += output_count
        first_ts = state.get("first_ts")
        last_ts = state.get("last_ts")
        first_token_latency = state.get("first_token_latency_s")
        if first_token_latency is None and request_start_ts is not None and first_ts is not None:
            first_token_latency = float(first_ts) - request_start_ts
        if first_token_latency is not None:
            ttft.append(float(first_token_latency))
        if first_ts is not None and last_ts is not None and output_count > 1:
            tpot.append((float(last_ts) - float(first_ts)) / (output_count - 1))

    if not total_output:
        total_output = token_total_output
    # Workload wall span: from earliest request start to latest request end.
    if all_start_ts and all_end_ts:
        duration = max(all_end_ts) - min(all_start_ts)
    else:
        duration = max(e2e) if e2e else None
    return {
        "completed": completed or len(ttft),
        "num_requests": completed or len(ttft),
        "duration": duration,
        "total_input": total_input or None,
        "total_output": total_output or None,
        "input_throughput": (
            None
            if duration is None or duration <= 0
            else total_input / duration
        ),
        "mean_e2e_latency_ms": ms_or_none(mean_or_none(e2e)),
        "mean_ttft_ms": ms_or_none(mean_or_none(ttft)),
        "mean_tpot_ms": ms_or_none(mean_or_none(tpot)),
        "mean_itl_ms": ms_or_none(mean_or_none(itl)),
    }


def merge_summary_values(prefix: str, stdout_metrics: dict[str, Any], trace_metrics: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "completed",
        "num_requests",
        "mean_e2e_latency_ms",
        "mean_ttft_ms",
        "mean_tpot_ms",
        "mean_itl_ms",
        "request_throughput",
        "input_throughput",
        "output_throughput",
        "total_input",
        "total_output",
        "duration",
    )
    out: dict[str, Any] = {
        "source": prefix,
        "stdout_metrics": stdout_metrics,
        "trace_metrics": trace_metrics,
    }
    for key in keys:
        stdout_value = stdout_metrics.get(key)
        trace_value = trace_metrics.get(key)
        out[key] = {
            "stdout": stdout_value,
            "trace": trace_value,
            "delta": (
                None
                if stdout_value is None or trace_value is None
                else float(trace_value) - float(stdout_value)
            ),
        }
    return out


def load_stdout_metrics_from_dir(
    out_dir: Path,
    *,
    stdout_log_name: str,
    fallback_json_name: str,
) -> tuple[dict[str, Any], str]:
    stdout_summary = load_stdout_summary(out_dir / stdout_log_name)
    if stdout_summary and isinstance(stdout_summary.get("metrics"), dict):
        return stdout_summary["metrics"], "stdout"

    fallback_path = out_dir / fallback_json_name
    if fallback_path.exists():
        try:
            text = fallback_path.read_text(encoding="utf-8")
            if fallback_json_name.endswith(".jsonl") or "\n" in text.strip():
                lines = [l.strip() for l in text.splitlines() if l.strip()]
                data = json.loads(lines[-1]) if lines else None
            else:
                data = json.loads(text)
        except Exception:
            data = None
        if isinstance(data, dict):
            return data, "json_fallback"
        if isinstance(data, list):
            if data and isinstance(data[0], dict) and "meta_info" in data[0]:
                metrics = []
                for row in data:
                    meta = row.get("meta_info") or {}
                    if not isinstance(meta, dict):
                        continue
                    metrics.append(meta)
                if metrics:
                    ttft = [
                        float(m.get("first_token_latency") or 0.0)
                        for m in metrics
                        if m.get("first_token_latency") is not None
                    ]
                    e2e = [
                        float(m.get("e2e_latency") or 0.0)
                        for m in metrics
                        if m.get("e2e_latency") is not None
                    ]
                    tpot: list[float] = []
                    output_counts: list[int] = []
                    for m in metrics:
                        try:
                            completion_tokens = int(
                                m.get("completion_tokens") or m.get("output_count") or 0
                            )
                        except (TypeError, ValueError):
                            completion_tokens = 0
                        output_counts.append(completion_tokens)
                        tpot_s = m.get("tpot_s")
                        if tpot_s is not None:
                            try:
                                tpot.append(float(tpot_s))
                            except (TypeError, ValueError):
                                pass
                            continue
                        first_token_ts = m.get("first_token_ts")
                        last_token_ts = m.get("last_token_ts")
                        if (
                            first_token_ts is not None
                            and last_token_ts is not None
                            and completion_tokens > 1
                        ):
                            try:
                                tpot.append(
                                    (float(last_token_ts) - float(first_token_ts))
                                    / (completion_tokens - 1)
                                )
                            except (TypeError, ValueError):
                                pass
                    return {
                        "completed": len(metrics),
                        "num_requests": len(metrics),
                        "total_output": sum(output_counts) or None,
                        "mean_e2e_latency_ms": ms_or_none(mean_or_none(e2e)),
                        "mean_ttft_ms": ms_or_none(mean_or_none(ttft)),
                        "mean_tpot_ms": ms_or_none(mean_or_none(tpot)),
                    }, "json_fallback"
    return {}, "missing"


STDOUT_MAPE_KEYS = (
    "mean_ttft_ms",
    "mean_tpot_ms",
    "mean_e2e_latency_ms",
    "mean_itl_ms",
    "input_throughput",
)


def metric_mape_percent(predicted: Any, actual: Any) -> float | None:
    if predicted is None or actual is None:
        return None
    try:
        predicted_f = float(predicted)
        actual_f = float(actual)
    except (TypeError, ValueError):
        return None
    if actual_f == 0.0:
        return None
    return abs(predicted_f - actual_f) / abs(actual_f) * 100.0


def stdout_pair_mape(
    sections: dict[str, Any],
    *,
    baseline: str,
    prediction: str,
) -> dict[str, Any]:
    baseline_metrics = (sections.get(baseline) or {}).get("stdout_metrics") or {}
    prediction_metrics = (sections.get(prediction) or {}).get("stdout_metrics") or {}
    metrics: dict[str, Any] = {}
    values: list[float] = []
    for key in STDOUT_MAPE_KEYS:
        baseline_value = baseline_metrics.get(key)
        prediction_value = prediction_metrics.get(key)
        mape = metric_mape_percent(prediction_value, baseline_value)
        if mape is not None:
            values.append(mape)
        metrics[key] = {
            baseline: baseline_value,
            prediction: prediction_value,
            "mape_percent": mape,
        }
    return {
        "baseline": baseline,
        "prediction": prediction,
        "metrics": metrics,
        "mean_mape_percent": mean(values) if values else None,
    }


def pair_mape_from_metrics(
    *,
    baseline: str,
    prediction: str,
    baseline_metrics: dict[str, Any],
    prediction_metrics: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    values: list[float] = []
    for key in STDOUT_MAPE_KEYS:
        baseline_value = baseline_metrics.get(key)
        prediction_value = prediction_metrics.get(key)
        mape = metric_mape_percent(prediction_value, baseline_value)
        if mape is not None:
            values.append(mape)
        metrics[key] = {
            baseline: baseline_value,
            prediction: prediction_value,
            "mape_percent": mape,
        }
    out = {
        "baseline": baseline,
        "prediction": prediction,
        "metrics": metrics,
        "mean_mape_percent": mean(values) if values else None,
    }
    if extra:
        out.update(extra)
    return out


def raw_hisim_stdout_mape(sections: dict[str, Any]) -> dict[str, Any]:
    return stdout_pair_mape(sections, baseline="raw", prediction="hisim")


def write_stdout_mape_report(
    out_dir: Path,
    *,
    stem: str,
    title: str,
    mape: dict[str, Any],
) -> None:
    with (out_dir / f"{stem}.json").open("w", encoding="utf-8") as f:
        json.dump(mape, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    baseline = str(mape.get("baseline"))
    prediction = str(mape.get("prediction"))
    with (out_dir / f"{stem}.md").open("w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n")
        f.write(f"- `baseline`: `{baseline}`\n")
        f.write(f"- `prediction`: `{prediction}`\n")
        f.write(f"- `mean_mape_percent`: `{mape.get('mean_mape_percent')}`\n")
        for key, row in (mape.get("metrics") or {}).items():
            f.write(
                f"- `{key}`: {baseline}=`{row.get(baseline)}`, "
                f"{prediction}=`{row.get(prediction)}`, "
                f"mape_percent=`{row.get('mape_percent')}`\n"
            )


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        value_f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value_f):
        return None
    return value_f


def _safe_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def summarize_client_visible_prediction(
    *,
    actual_dir: Path,
    hisim_dir: Path,
    overhead_source: str = "actual_measured_client_server_envelope",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Project HiSim request latencies into the client-visible benchmark domain.

    The replay request timeline is server-side. For completed actual requests we can
    measure the client->server ingress delay and server-finish->client-done drain,
    then add those boundary costs to the predicted HiSim/AIC server timeline. This
    keeps batch/operator diagnostics unchanged while making the primary request MAPE
    comparable to SGLang bench/client metrics.
    """

    actual_client_by_rid = load_actual_client_metrics(actual_dir)
    actual_request_by_rid = {
        str(row.get("rid")): row
        for row in event_log.load_jsonl(actual_dir / "requests.jsonl")
        if row.get("rid") is not None
    }
    hisim_rows = event_log.load_jsonl(hisim_dir / "request.jsonl")

    e2e: list[float] = []
    ttft: list[float] = []
    tpot: list[float] = []
    itl: list[float] = []
    client_starts: list[float] = []
    client_dones: list[float] = []
    ingress_values: list[float] = []
    drain_values: list[float] = []
    server_e2e_values: list[float] = []
    predicted_server_e2e_values: list[float] = []
    total_input = 0
    total_output = 0
    missing_client = 0
    missing_request = 0
    invalid_rows = 0

    for row in hisim_rows:
        rid = str(row.get("rid", ""))
        client = actual_client_by_rid.get(rid)
        actual_req = actual_request_by_rid.get(rid)
        if not client:
            missing_client += 1
            continue
        if not actual_req:
            missing_request += 1
            continue

        actual_created = _safe_float(actual_req.get("timestamp"))
        actual_finish = _safe_float(actual_req.get("finish_time"))
        client_e2e = _safe_float(client.get("e2e_latency"))
        client_start = _safe_float(client.get("request_start_ts"))
        response_ts = _safe_float(client.get("response_sent_to_client_ts"))
        if client_start is None and response_ts is not None and client_e2e is not None:
            client_start = response_ts - client_e2e
        if client_start is None and actual_created is not None:
            client_start = actual_created
        if response_ts is None and client_start is not None and client_e2e is not None:
            response_ts = client_start + client_e2e
        gen_latencies_raw = row.get("gen_token_latencies") or []
        try:
            gen_latencies = [float(x or 0.0) for x in gen_latencies_raw]
        except (TypeError, ValueError):
            gen_latencies = []
        if (
            client_start is None
            or client_e2e is None
            or actual_created is None
            or actual_finish is None
            or not gen_latencies
        ):
            invalid_rows += 1
            continue

        output_len = (
            _safe_int(row.get("output_length"))
            or _safe_int(actual_req.get("requested_output_length"))
            or _safe_int(actual_req.get("output_length"))
            or len(gen_latencies)
        )
        input_len = _safe_int(row.get("input_length")) or _safe_int(actual_req.get("input_length")) or 0

        ingress_s = max(0.0, actual_created - client_start)
        client_done = client_start + client_e2e
        drain_s = max(0.0, client_done - actual_finish)
        predicted_server_e2e = sum(gen_latencies)
        predicted_ttft = ingress_s + gen_latencies[0]
        predicted_e2e = ingress_s + predicted_server_e2e + drain_s

        if output_len > 1:
            predicted_tpot = max(0.0, predicted_e2e - predicted_ttft) / (output_len - 1)
            tpot.append(predicted_tpot)
            itl.append(predicted_tpot)

        e2e.append(predicted_e2e)
        ttft.append(predicted_ttft)
        client_starts.append(client_start)
        client_dones.append(client_start + predicted_e2e)
        ingress_values.append(ingress_s)
        drain_values.append(drain_s)
        server_e2e_values.append(max(0.0, actual_finish - actual_created))
        predicted_server_e2e_values.append(predicted_server_e2e)
        total_input += int(input_len or 0)
        total_output += int(output_len or 0)

    duration = (
        max(client_dones) - min(client_starts)
        if client_starts and client_dones and max(client_dones) >= min(client_starts)
        else None
    )
    metrics = {
        "completed": len(e2e),
        "num_requests": len(e2e),
        "duration": duration,
        "total_input": total_input or None,
        "total_output": total_output or None,
        "request_throughput": None if duration is None or duration <= 0 else len(e2e) / duration,
        "input_throughput": None if duration is None or duration <= 0 else total_input / duration,
        "output_throughput": None if duration is None or duration <= 0 else total_output / duration,
        "mean_e2e_latency_ms": ms_or_none(mean_or_none(e2e)),
        "mean_ttft_ms": ms_or_none(mean_or_none(ttft)),
        "mean_tpot_ms": ms_or_none(mean_or_none(tpot)),
        "mean_itl_ms": ms_or_none(mean_or_none(itl)),
    }
    decomposition = {
        "schema": "hisim_client_visible_prediction.v1",
        "overhead_source": overhead_source,
        "hisim_dir": str(hisim_dir),
        "matched_request_count": len(e2e),
        "hisim_request_count": len(hisim_rows),
        "missing_client_metrics_count": missing_client,
        "missing_actual_request_count": missing_request,
        "invalid_row_count": invalid_rows,
        "mean_ingress_delay_s": mean_or_none(ingress_values),
        "mean_server_finish_to_client_done_drain_s": mean_or_none(drain_values),
        "mean_actual_server_e2e_s": mean_or_none(server_e2e_values),
        "mean_predicted_server_e2e_s": mean_or_none(predicted_server_e2e_values),
        "metrics": metrics,
    }
    return metrics, decomposition


def write_client_visible_mape_reports(
    out_dir: Path,
    *,
    actual_dir: Path,
    raw_dir: Path | None,
    hisim_dir: Path,
    sections: dict[str, Any],
) -> None:
    hisim_client_metrics, decomposition = summarize_client_visible_prediction(
        actual_dir=actual_dir,
        hisim_dir=hisim_dir,
    )
    with (out_dir / "client_time_domain_decomposition.json").open("w", encoding="utf-8") as f:
        json.dump(decomposition, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")

    actual_metrics = (sections.get("actual") or {}).get("stdout_metrics") or {}
    write_stdout_mape_report(
        out_dir,
        stem="actual_hisim_client_mape",
        title="Actual vs HiSim Client-Visible MAPE",
        mape=pair_mape_from_metrics(
            baseline="actual",
            prediction="hisim",
            baseline_metrics=actual_metrics,
            prediction_metrics=hisim_client_metrics,
            extra={
                "prediction_time_domain": "client_visible",
                "client_overhead_source": decomposition.get("overhead_source"),
            },
        ),
    )
    if raw_dir is not None and "raw" in sections:
        raw_metrics = (sections.get("raw") or {}).get("stdout_metrics") or {}
        write_stdout_mape_report(
            out_dir,
            stem="raw_hisim_client_mape",
            title="Raw vs HiSim Client-Visible MAPE",
            mape=pair_mape_from_metrics(
                baseline="raw",
                prediction="hisim",
                baseline_metrics=raw_metrics,
                prediction_metrics=hisim_client_metrics,
                extra={
                    "prediction_time_domain": "client_visible",
                    "client_overhead_source": decomposition.get("overhead_source"),
                    "raw_client_overhead_note": "prediction uses actual measured client/server boundary envelope",
                },
            ),
        )


def _json_file(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def _request_rows_by_rid(path: Path) -> dict[str, dict[str, Any]]:
    return {
        str(row.get("rid")): row
        for row in event_log.load_jsonl(path)
        if isinstance(row, dict) and row.get("rid") is not None
    }


def _first_token_events_by_rid(actual_dir: Path, event_name: str, field: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for row in event_log.load_jsonl(actual_dir / "events.jsonl"):
        if not isinstance(row, dict) or row.get("event") != event_name:
            continue
        rid = str(row.get("rid", ""))
        value = _safe_float(row.get(field) or row.get("ts"))
        if not rid or value is None:
            continue
        prev = out.get(rid)
        if prev is None or value < prev:
            out[rid] = value
    return out


def _mean_ms(values: list[float]) -> float | None:
    return ms_or_none(mean_or_none(values))


def _metric_delta_ms(
    metrics: dict[str, Any],
    *,
    left: str,
    right: str,
    metric: str,
) -> float | None:
    row = (metrics.get(metric) or {}) if isinstance(metrics, dict) else {}
    left_v = _safe_float(row.get(left))
    right_v = _safe_float(row.get(right))
    if left_v is None or right_v is None:
        return None
    return right_v - left_v


def _batch_duration_layer(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_mode: dict[str, dict[str, Any]] = {}
    total_actual = 0.0
    total_pred = 0.0
    total_host_overhead = 0.0
    host_overhead_count = 0
    cuda_timing_count = 0
    for row in rows:
        mode = str(row.get("mode_actual") or row.get("mode") or "UNKNOWN")
        actual_s = _safe_float(row.get("actual_duration_s")) or 0.0
        pred_s = _safe_float(row.get("hisim_duration_s")) or 0.0
        item = by_mode.setdefault(
            mode,
            {
                "batch_count": 0,
                "actual_duration_s": 0.0,
                "predicted_duration_s": 0.0,
                "predicted_minus_actual_s": 0.0,
            },
        )
        item["batch_count"] += 1
        item["actual_duration_s"] += actual_s
        item["predicted_duration_s"] += pred_s
        item["predicted_minus_actual_s"] += pred_s - actual_s
        total_actual += actual_s
        total_pred += pred_s

        raw = row.get("actual_raw") or {}
        if isinstance(raw, dict):
            host_s = _safe_float(raw.get("host_duration_s"))
            cuda_s = _safe_float(raw.get("duration_cuda_s"))
            if bool(raw.get("cuda_timing_enabled")) and cuda_s is not None:
                cuda_timing_count += 1
            if host_s is not None and cuda_s is not None:
                total_host_overhead += max(0.0, host_s - cuda_s)
                host_overhead_count += 1

    for item in by_mode.values():
        actual = item["actual_duration_s"]
        pred = item["predicted_duration_s"]
        item["actual_duration_ms"] = actual * 1000.0
        item["predicted_duration_ms"] = pred * 1000.0
        item["predicted_minus_actual_ms"] = (pred - actual) * 1000.0
        item["predicted_over_actual"] = None if actual <= 0 else pred / actual

    return {
        "batch_count": len(rows),
        "actual_total_batch_time_s": total_actual,
        "predicted_total_batch_time_s": total_pred,
        "predicted_minus_actual_batch_time_s": total_pred - total_actual,
        "predicted_minus_actual_batch_time_ms": (total_pred - total_actual) * 1000.0,
        "predicted_over_actual": None if total_actual <= 0 else total_pred / total_actual,
        "actual_host_minus_cuda_overhead_s": total_host_overhead,
        "actual_host_minus_cuda_overhead_ms": total_host_overhead * 1000.0,
        "actual_host_minus_cuda_batch_count": host_overhead_count,
        "actual_cuda_timing_batch_count": cuda_timing_count,
        "batch_duration_reliability": "cuda_timing"
        if cuda_timing_count > 0
        else "host_timing_only",
        "by_mode": by_mode,
    }


def _log_warning_counts(path: Path) -> dict[str, int]:
    if not path.exists():
        return {
            "aic_oom_warning_count": 0,
            "aic_skipping_interpolation_count": 0,
        }
    text = path.read_text(encoding="utf-8", errors="ignore")
    return {
        "aic_oom_warning_count": text.count("Out of memory detected during estimation"),
        "aic_skipping_interpolation_count": text.count("Skipping interpolation"),
    }


def build_error_attribution(
    *,
    actual_dir: Path,
    raw_dir: Path | None,
    hisim_dir: Path,
    out_dir: Path,
    batch_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    actual_client_by_rid = load_actual_client_metrics(actual_dir)
    raw_client_by_rid = load_actual_client_metrics(raw_dir) if raw_dir is not None else {}
    actual_req_by_rid = _request_rows_by_rid(actual_dir / "requests.jsonl")
    hisim_by_rid = _request_rows_by_rid(hisim_dir / "request.jsonl")
    ready_event_by_rid = _first_token_events_by_rid(
        actual_dir,
        "request_first_token_ready",
        "first_token_ready_time",
    )
    sent_event_by_rid = _first_token_events_by_rid(
        actual_dir,
        "request_first_token_sent",
        "first_token_sent_time",
    )

    ingress_s: list[float] = []
    server_finish_to_client_done_s: list[float] = []
    queue_admission_s: list[float] = []
    first_ready_from_server_s: list[float] = []
    queue_end_to_first_ready_s: list[float] = []
    first_ready_to_sent_s: list[float] = []
    first_sent_to_client_seen_s: list[float] = []
    first_token_boundary_residual_s: list[float] = []
    first_token_actual_minus_pred_s: list[float] = []
    first_ready_minus_pred_s: list[float] = []
    matched = 0
    ready_seen = 0
    sent_seen = 0

    for rid, client in actual_client_by_rid.items():
        actual_req = actual_req_by_rid.get(rid)
        hisim_req = hisim_by_rid.get(rid)
        if not actual_req:
            continue
        client_start = _safe_float(client.get("request_start_ts"))
        client_e2e = _safe_float(client.get("e2e_latency"))
        client_ttft = _safe_float(client.get("first_token_latency") or client.get("first_byte_latency"))
        actual_created = _safe_float(actual_req.get("timestamp"))
        actual_finish = _safe_float(actual_req.get("finish_time"))
        if client_start is None and actual_created is not None:
            client_start = actual_created
        queue_end = _safe_float(actual_req.get("queue_end"))
        ready = _safe_float(actual_req.get("first_token_ready_time"))
        if ready is None or ready <= 0:
            ready = ready_event_by_rid.get(rid)
        sent = _safe_float(actual_req.get("first_token_sent_time"))
        if sent is None or sent <= 0:
            sent = sent_event_by_rid.get(rid)
        gen_latencies = (hisim_req or {}).get("gen_token_latencies") or []
        hisim_first = _safe_float(gen_latencies[0]) if gen_latencies else None
        if client_start is None or actual_created is None:
            continue
        matched += 1
        ingress = max(0.0, actual_created - client_start)
        ingress_s.append(ingress)
        if actual_finish is not None and client_e2e is not None:
            server_finish_to_client_done_s.append(
                max(0.0, client_start + client_e2e - actual_finish)
            )
        if queue_end is not None:
            queue_admission_s.append(max(0.0, queue_end - actual_created))
        if ready is not None and ready > 0:
            ready_seen += 1
            first_ready_from_server_s.append(max(0.0, ready - actual_created))
            if queue_end is not None:
                queue_end_to_first_ready_s.append(max(0.0, ready - queue_end))
            if hisim_first is not None:
                first_ready_minus_pred_s.append((ready - actual_created) - hisim_first)
        if ready is not None and ready > 0 and sent is not None and sent > 0:
            first_ready_to_sent_s.append(max(0.0, sent - ready))
        if sent is not None and sent > 0:
            sent_seen += 1
            if client_ttft is not None:
                client_first = client_start + client_ttft
                first_sent_to_client_seen_s.append(max(0.0, client_first - sent))
        if client_ttft is not None and hisim_first is not None:
            first_token_actual_minus_pred_s.append(client_ttft - ingress - hisim_first)
        if client_ttft is not None:
            observed = ingress
            if ready is not None and ready > 0:
                observed += max(0.0, ready - actual_created)
            elif queue_end is not None:
                observed += max(0.0, queue_end - actual_created)
            if ready is not None and ready > 0 and sent is not None and sent > 0:
                observed += max(0.0, sent - ready)
            if sent is not None and sent > 0:
                client_first = client_start + client_ttft
                observed += max(0.0, client_first - sent)
            first_token_boundary_residual_s.append(client_ttft - observed)

    raw_actual_mape = _json_file(out_dir / "raw_actual_stdout_mape.json") or {}
    actual_hisim_client_mape = _json_file(out_dir / "actual_hisim_client_mape.json") or {}
    batch_layer = _batch_duration_layer(batch_rows)
    raw_actual_metrics = raw_actual_mape.get("metrics") or {}
    actual_hisim_metrics = actual_hisim_client_mape.get("metrics") or {}

    raw_actual_matched_ttft_deltas_ms: list[float] = []
    for rid, actual_client in actual_client_by_rid.items():
        raw_client = raw_client_by_rid.get(rid)
        if not raw_client:
            continue
        a = _safe_float(actual_client.get("first_token_latency") or actual_client.get("first_byte_latency"))
        r = _safe_float(raw_client.get("first_token_latency") or raw_client.get("first_byte_latency"))
        if a is not None and r is not None:
            raw_actual_matched_ttft_deltas_ms.append((r - a) * 1000.0)

    attribution = {
        "schema": "hisim_error_attribution.v1",
        "prediction": "hisim_aic" if hisim_dir.name.endswith("aic") else "hisim",
        "actual_dir": str(actual_dir),
        "raw_dir": None if raw_dir is None else str(raw_dir),
        "hisim_dir": str(hisim_dir),
        "compare_dir": str(out_dir),
        "layers": {
            "test_operation": {
                "description": "Real-machine repeatability/noise floor from raw_sglang vs actual client benchmark.",
                "raw_vs_actual_mean_mape_percent": raw_actual_mape.get("mean_mape_percent"),
                "metric_mape_percent": {
                    key: (row or {}).get("mape_percent")
                    for key, row in raw_actual_metrics.items()
                    if isinstance(row, dict)
                },
                "mean_ttft_delta_raw_minus_actual_ms": mean_or_none(raw_actual_matched_ttft_deltas_ms),
                "matched_request_count": len(raw_actual_matched_ttft_deltas_ms),
            },
            "serving_streaming": {
                "description": "Client/server boundary, detokenization/streaming, and first-token visibility costs.",
                "matched_request_count": matched,
                "first_token_ready_coverage": None if matched == 0 else ready_seen / matched,
                "first_token_sent_coverage": None if matched == 0 else sent_seen / matched,
                "mean_client_to_server_ingress_ms": _mean_ms(ingress_s),
                "mean_server_finish_to_client_done_ms": _mean_ms(server_finish_to_client_done_s),
                "mean_first_ready_to_sent_ms": _mean_ms(first_ready_to_sent_s),
                "mean_first_sent_to_client_seen_ms": _mean_ms(first_sent_to_client_seen_s),
                "mean_first_token_boundary_residual_ms": _mean_ms(first_token_boundary_residual_s),
                "mean_first_token_actual_minus_predicted_server_ms": _mean_ms(first_token_actual_minus_pred_s),
            },
            "scheduling_launch": {
                "description": "Scheduler admission and host-side batch overhead observed in actual traces.",
                "mean_timestamp_to_queue_end_ms": _mean_ms(queue_admission_s),
                "mean_first_ready_from_server_timestamp_ms": _mean_ms(first_ready_from_server_s),
                "mean_queue_end_to_first_ready_ms": _mean_ms(queue_end_to_first_ready_s),
                "actual_host_minus_cuda_overhead_ms": batch_layer.get("actual_host_minus_cuda_overhead_ms"),
                "actual_host_minus_cuda_batch_count": batch_layer.get("actual_host_minus_cuda_batch_count"),
            },
            "operator_model": {
                "description": "Predicted-vs-actual batch duration gap; for AIC this isolates latency/database/operator coverage.",
                **batch_layer,
                **_log_warning_counts(hisim_dir / "replay.stderr.log"),
                "mean_first_ready_minus_predicted_server_ms": _mean_ms(first_ready_minus_pred_s),
                "actual_vs_prediction_metric_mape_percent": {
                    key: (row or {}).get("mape_percent")
                    for key, row in actual_hisim_metrics.items()
                    if isinstance(row, dict)
                },
            },
        },
        "visualization_values_ms": {
            "raw_actual_ttft_delta_abs": None
            if mean_or_none(raw_actual_matched_ttft_deltas_ms) is None
            else abs(mean_or_none(raw_actual_matched_ttft_deltas_ms)),
            "serving_first_token_boundary_residual_abs": None
            if _mean_ms(first_token_boundary_residual_s) is None
            else abs(_mean_ms(first_token_boundary_residual_s)),
            "scheduling_queue_admission": _mean_ms(queue_admission_s),
            "operator_batch_gap_per_request_abs": None
            if matched <= 0
            else abs(batch_layer.get("predicted_minus_actual_batch_time_ms") or 0.0) / matched,
        },
    }
    return attribution


def write_error_attribution_report(attribution: dict[str, Any], out_dir: Path) -> None:
    with (out_dir / "error_attribution.json").open("w", encoding="utf-8") as f:
        json.dump(attribution, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    layers = attribution.get("layers") or {}
    with (out_dir / "error_attribution.md").open("w", encoding="utf-8") as f:
        f.write("# Error Attribution\n\n")
        f.write(f"- `schema`: `{attribution.get('schema')}`\n")
        f.write(f"- `prediction`: `{attribution.get('prediction')}`\n")
        f.write("\n| Layer | Key Signal |\n|---|---|\n")
        test = layers.get("test_operation") or {}
        serving = layers.get("serving_streaming") or {}
        scheduling = layers.get("scheduling_launch") or {}
        operator = layers.get("operator_model") or {}
        f.write(
            "| Test operation | "
            f"raw-vs-actual mean MAPE `{test.get('raw_vs_actual_mean_mape_percent')}`%, "
            f"matched TTFT delta `{test.get('mean_ttft_delta_raw_minus_actual_ms')}` ms |\n"
        )
        f.write(
            "| Serving/streaming | "
            f"first ready coverage `{serving.get('first_token_ready_coverage')}`, "
            f"first sent coverage `{serving.get('first_token_sent_coverage')}`, "
            f"first-token residual `{serving.get('mean_first_token_boundary_residual_ms')}` ms |\n"
        )
        f.write(
            "| Scheduling/launch | "
            f"timestamp->queue_end `{scheduling.get('mean_timestamp_to_queue_end_ms')}` ms, "
            f"queue_end->ready `{scheduling.get('mean_queue_end_to_first_ready_ms')}` ms, "
            f"host-cuda overhead `{scheduling.get('actual_host_minus_cuda_overhead_ms')}` ms |\n"
        )
        f.write(
            "| Operator model | "
            f"predicted/actual batch ratio `{operator.get('predicted_over_actual')}`, "
            f"first ready-pred `{operator.get('mean_first_ready_minus_predicted_server_ms')}` ms, "
            f"batch gap `{operator.get('predicted_minus_actual_batch_time_ms')}` ms, "
            f"basis `{operator.get('batch_duration_reliability')}`, "
            f"skip interpolation `{operator.get('aic_skipping_interpolation_count')}`, "
            f"OOM warnings `{operator.get('aic_oom_warning_count')}` |\n"
        )
        f.write("\n## Notes\n\n")
        if serving.get("first_token_ready_coverage") in (None, 0) or serving.get("first_token_sent_coverage") in (None, 0):
            f.write(
                "- `first_token_ready_time` / `first_token_sent_time` are missing or not yet recollected for this run; "
                "first-token boundary cost is reported as residual until the point is recollected with the new server trace fields.\n"
            )
        if operator.get("batch_duration_reliability") == "host_timing_only":
            f.write(
                "- Actual batch timing is host-only for this run; use the operator-model layer as a coarse signal, "
                "and prefer CUDA-timed/profiled points for operator conclusions.\n"
            )

    values = attribution.get("visualization_values_ms") or {}
    labels = []
    heights = []
    for key, label in (
        ("raw_actual_ttft_delta_abs", "Test jitter"),
        ("serving_first_token_boundary_residual_abs", "Serving residual"),
        ("scheduling_queue_admission", "Scheduling"),
        ("operator_batch_gap_per_request_abs", "Operator"),
    ):
        value = values.get(key)
        if isinstance(value, (int, float)) and math.isfinite(value):
            labels.append(label)
            heights.append(float(value))
    if not labels:
        return
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 3.5))
        colors = ["#8c564b", "#ff7f0e", "#1f77b4", "#2ca02c"]
        ax.bar(labels, heights, color=colors[: len(labels)])
        ax.set_ylabel("ms")
        ax.set_title("Layered Error Signals")
        ax.grid(axis="y", alpha=0.25)
        for idx, value in enumerate(heights):
            ax.text(idx, value, f"{value:.1f}", ha="center", va="bottom", fontsize=9)
        fig.tight_layout()
        fig.savefig(out_dir / "error_attribution.png", dpi=150)
        plt.close(fig)
    except Exception:
        return


def write_stdout_trace_summary_compare(
    out_dir: Path,
    *,
    actual_dir: Path,
    raw_dir: Path | None,
    hisim_dir: Path,
) -> dict[str, Any]:
    sections: dict[str, Any] = {}
    actual_stdout_metrics, actual_stdout_source = load_stdout_metrics_from_dir(
        actual_dir,
        stdout_log_name="client.stdout.log",
        fallback_json_name="client_metrics.jsonl",
    )
    actual_trace_metrics = trace_summary_from_actual(actual_dir)
    sections["actual"] = {
        "stdout_source": actual_stdout_source,
        "trace_source": "events.jsonl",
        **merge_summary_values("actual", actual_stdout_metrics, actual_trace_metrics),
    }

    if raw_dir is not None:
        raw_stdout_metrics, raw_stdout_source = load_stdout_metrics_from_dir(
            raw_dir,
            stdout_log_name="client.stdout.log",
            fallback_json_name="client_metrics.jsonl",
        )
        raw_trace_metrics = trace_summary_from_raw(raw_dir)
        sections["raw"] = {
            "stdout_source": raw_stdout_source,
            "trace_source": "raw_events.jsonl",
            **merge_summary_values("raw", raw_stdout_metrics, raw_trace_metrics),
        }

    hisim_stdout_metrics, hisim_stdout_source = load_stdout_metrics_from_dir(
        hisim_dir,
        stdout_log_name="replay.stdout.log",
        fallback_json_name="replay_metrics.json",
    )
    hisim_trace_metrics = trace_summary_from_hisim(hisim_dir)
    sections["hisim"] = {
        "stdout_source": hisim_stdout_source,
        "trace_source": "request.jsonl",
        **merge_summary_values("hisim", hisim_stdout_metrics, hisim_trace_metrics),
    }

    with (out_dir / "stdout_trace_summary_compare.json").open("w", encoding="utf-8") as f:
        json.dump(sections, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")

    with (out_dir / "stdout_trace_summary_compare.md").open("w", encoding="utf-8") as f:
        f.write("# Stdout vs Trace Summary\n\n")
        for name, section in sections.items():
            f.write(f"## {name}\n")
            f.write(f"- `stdout_source`: `{section.get('stdout_source')}`\n")
            f.write(f"- `trace_source`: `{section.get('trace_source')}`\n")
            for key in (
                "mean_e2e_latency_ms",
                "mean_ttft_ms",
                "mean_tpot_ms",
                "mean_itl_ms",
                "input_throughput",
                "completed",
                "num_requests",
                "total_input",
                "total_output",
            ):
                value = section.get(key)
                if isinstance(value, dict):
                    f.write(f"- `{key}`: stdout=`{value.get('stdout')}`, trace=`{value.get('trace')}`, delta=`{value.get('delta')}`\n")
        f.write("\n")

    write_stdout_mape_report(
        out_dir,
        stem="actual_hisim_stdout_mape",
        title="Actual vs HiSim Stdout MAPE",
        mape=stdout_pair_mape(sections, baseline="actual", prediction="hisim"),
    )
    if "raw" in sections:
        write_stdout_mape_report(
            out_dir,
            stem="raw_hisim_stdout_mape",
            title="Raw vs HiSim Stdout MAPE",
            mape=raw_hisim_stdout_mape(sections),
        )
        write_stdout_mape_report(
            out_dir,
            stem="raw_actual_stdout_mape",
            title="Raw vs Actual Stdout MAPE",
            mape=stdout_pair_mape(sections, baseline="raw", prediction="actual"),
        )

    write_client_visible_mape_reports(
        out_dir,
        actual_dir=actual_dir,
        raw_dir=raw_dir,
        hisim_dir=hisim_dir,
        sections=sections,
    )

    return sections


def load_actual_client_metrics(actual_dir: Path) -> dict[str, dict[str, Any]]:
    rows = load_json_payload_rows(actual_dir / "client_metrics.jsonl")
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        candidate_rows = [row]
        per_request_metrics = row.get("per_request_metrics")
        if isinstance(per_request_metrics, list):
            candidate_rows.extend(
                item for item in per_request_metrics if isinstance(item, dict)
            )
        for candidate in candidate_rows:
            meta = candidate.get("meta_info") or {}
            if not isinstance(meta, dict):
                continue
            rid = str(meta.get("id", ""))
            if rid:
                out[rid] = meta
    return out


def write_hisim_request_summary_trace(events: list[dict[str, Any]], hisim_dir: Path) -> None:
    path = hisim_dir / "request.jsonl"
    if not path.exists():
        return
    for row in event_log.load_jsonl(path):
        rid = str(row.get("rid", ""))
        start_s = float(row.get("created_time", row.get("queue_start", 0.0)) or 0.0)
        finish_s = float(row.get("last_event_time", 0.0) or 0.0)
        output_length = int(row.get("output_length", 0) or 0)
        gen_latencies = row.get("gen_token_latencies") or []
        ttft_s = float(gen_latencies[0]) if gen_latencies else None
        if finish_s >= start_s:
            tpot_s = None
            if ttft_s is not None and output_length > 0:
                tpot_s = (
                    max(finish_s - start_s - ttft_s, 0.0)
                    / max(output_length - 1, 1)
                )
            gen_latency_count = len(gen_latencies)
            token_latency_count = min(output_length, gen_latency_count)
            trailing_latency_s = (
                sum(float(value or 0.0) for value in gen_latencies[token_latency_count:])
                if gen_latency_count > token_latency_count
                else 0.0
            )
            events.append(
                chrome_event(
                    "hisim_request_e2e",
                    2,
                    TID_REQUEST_LIFECYCLE_DEBUG,
                    start_s,
                    finish_s - start_s,
                    {
                        "rid": rid,
                        "input_length": row.get("input_length"),
                        "output_length": output_length,
                        "e2e_latency_s": finish_s - start_s,
                        "ttft_s": ttft_s,
                        "tpot_s": tpot_s,
                        "client_to_scheduler_included": False,
                        "request_client_to_scheduler_s": 0.0,
                        "time_origin": "hisim_replay_created_time",
                        "gen_token_latency_count": gen_latency_count,
                        "token_event_latency_count": token_latency_count,
                        "trailing_latency_s": trailing_latency_s,
                    },
                )
            )
            if ttft_s is not None:
                first_token_s = start_s + ttft_s
                events.append(
                    chrome_instant(
                        "hisim_first_token",
                        2,
                        TID_REQUEST_LIFECYCLE_DEBUG,
                        first_token_s,
                        {
                            "rid": rid,
                            "ttft_s": ttft_s,
                            "output_length_so_far": 1,
                            "output_length": output_length,
                            "client_to_scheduler_included": False,
                        },
                    )
                )
                cumulative_s = 0.0
                for output_index, latency_s in enumerate(
                    gen_latencies[:token_latency_count],
                    start=1,
                ):
                    cumulative_s += float(latency_s or 0.0)
                    token_ts_s = start_s + cumulative_s
                    if output_index == 1:
                        continue
                    events.append(
                        chrome_instant(
                            "hisim_token_output",
                            2,
                            TID_REQUEST_LIFECYCLE_DEBUG,
                            token_ts_s,
                            {
                                "rid": rid,
                                "output_length_so_far": output_index,
                                "output_length": output_length,
                                "itl_s": float(latency_s or 0.0),
                                "latency_source": "gen_token_latencies",
                            },
                        )
                    )
                if finish_s > first_token_s:
                    events.append(
                        chrome_event(
                            "hisim_tpot_window",
                            2,
                            TID_REQUEST_LIFECYCLE_DEBUG,
                            first_token_s,
                            finish_s - first_token_s,
                            {
                                "rid": rid,
                                "output_length": output_length,
                                "tpot_s": tpot_s,
                                "client_to_scheduler_included": False,
                                "gen_token_latency_count": gen_latency_count,
                                "trailing_latency_s": trailing_latency_s,
                            },
                        )
                    )


def raw_trace_base_s(
    raw_events: list[dict[str, Any]],
    raw_client_rows: list[dict[str, Any]],
) -> float:
    starts = []
    for row in raw_events:
        if row.get("event") == "raw_request_e2e":
            starts.append(float(row.get("start_ts", row.get("ts", 0.0)) or 0.0))
        elif row.get("event") == "raw_request_begin":
            starts.append(float(row.get("ts", 0.0) or 0.0))
    if starts:
        return min(starts)

    for row in raw_client_rows:
        meta = row.get("meta_info") or {}
        if not isinstance(meta, dict):
            continue
        response_ts = meta.get("response_sent_to_client_ts")
        e2e_latency = meta.get("e2e_latency")
        if response_ts is None or e2e_latency is None:
            continue
        starts.append(float(response_ts or 0.0) - float(e2e_latency or 0.0))
    if starts:
        return min(starts)

    config_times = [
        float(row.get("ts", 0.0) or 0.0)
        for row in raw_events
        if row.get("event") == "raw_collect_config"
    ]
    return min(config_times) if config_times else 0.0


def raw_request_start_from_events(raw_events: list[dict[str, Any]], base_s: float) -> float:
    starts = []
    for row in raw_events:
        if row.get("event") == "raw_request_e2e":
            starts.append(float(row.get("start_ts", row.get("ts", 0.0)) or 0.0) - base_s)
        elif row.get("event") == "raw_request_begin":
            starts.append(float(row.get("ts", 0.0) or 0.0) - base_s)
    return min(starts) if starts else 0.0


def raw_stream_token_rids(raw_events: list[dict[str, Any]]) -> set[str]:
    return {
        str(row.get("rid", ""))
        for row in raw_events
        if row.get("event") in ("raw_first_token", "raw_token_output")
        and row.get("rid")
        and not row.get("excluded_from_compare")
    }


def response_rows_by_rid(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in load_json_payload_rows(path):
        meta = row.get("meta_info") or {}
        rid = row.get("rid") or row.get("id") or meta.get("id")
        if rid is None:
            continue
        output_ids = row.get("output_ids") or row.get("output_token_ids")
        output_count = None
        if isinstance(output_ids, list):
            output_count = len(output_ids)
        elif meta.get("completion_tokens") is not None:
            output_count = int(meta.get("completion_tokens") or 0)
        out[str(rid)] = {
            "rid": str(rid),
            "output_count": output_count,
            "prompt_tokens": meta.get("prompt_tokens"),
            "completion_tokens": meta.get("completion_tokens"),
            "cached_tokens": meta.get("cached_tokens"),
            "finish_reason": meta.get("finish_reason"),
            "meta_info": meta,
        }
    return out


def write_raw_client_metric_trace(
    events: list[dict[str, Any]],
    raw_client_rows: list[dict[str, Any]],
    *,
    raw_events: list[dict[str, Any]],
    base_s: float,
    response_by_rid: dict[str, dict[str, Any]],
    stream_token_rids: set[str],
    get_tid: callable,
) -> None:
    fallback_start_s = raw_request_start_from_events(raw_events, base_s)
    for row in raw_client_rows:
        meta = row.get("meta_info") or {}
        if not isinstance(meta, dict):
            continue
        rid = str(meta.get("id", ""))
        if not rid:
            continue
        e2e_latency = meta.get("e2e_latency")
        if e2e_latency is None:
            continue
        duration_s = float(e2e_latency or 0.0)
        response_ts = meta.get("response_sent_to_client_ts")
        request_start_ts = meta.get("request_start_ts")
        if request_start_ts is not None:
            start_s = float(request_start_ts) - base_s
        elif response_ts is not None:
            start_s = float(response_ts or 0.0) - duration_s - base_s
        else:
            start_s = fallback_start_s
        events.append(
            chrome_event(
                "raw_client_request_e2e",
                4,
                get_tid(rid),
                start_s,
                duration_s,
                {
                    "rid": rid,
                    "duration_ms": duration_s * 1000.0,
                    "first_byte_latency_s": meta.get("first_byte_latency"),
                    "response_sent_to_client_ts": response_ts,
                    "prompt_tokens": meta.get("prompt_tokens"),
                    "completion_tokens": meta.get("completion_tokens"),
                    "cached_tokens": meta.get("cached_tokens"),
                    "finish_reason": meta.get("finish_reason"),
                    "collector": meta.get("source", "raw_sglang_client"),
                    "time_domain": "raw_sglang_client_timing",
                    "warmup_request_count": meta.get("warmup_request_count"),
                    "flush_cache_after_warmup": meta.get("flush_cache_after_warmup"),
                },
            )
        )
        # Skip raw_client_first_byte to avoid misleading info
        first_token_latency = meta.get("first_token_latency")
        if first_token_latency is not None and rid not in stream_token_rids:
            events.append(
                chrome_instant(
                    "raw_first_token",
                    4,
                    get_tid(rid),
                    start_s + float(first_token_latency or 0.0),
                    {
                        "rid": rid,
                        "first_token_latency_s": first_token_latency,
                        "stream": meta.get("stream"),
                        "source": "client_metrics",
                    },
                )
            )
        response_info = response_by_rid.get(rid) or {}
        output_count = meta.get("completion_tokens")
        if output_count is None:
            output_count = response_info.get("output_count")
        try:
            output_count = int(output_count or 0)
        except (TypeError, ValueError):
            output_count = 0
        if output_count > 0 and rid not in stream_token_rids:
            # Fallback for legacy stream=false raw baselines: token timestamps were
            # not observable, so these markers are only a visual aid.
            token_times = [
                start_s + duration_s * (idx + 1) / output_count
                for idx in range(output_count)
            ]
            for idx, token_ts_s in enumerate(token_times, start=1):
                events.append(
                    chrome_instant(
                        "raw_first_token_estimated" if idx == 1 else "raw_token_output_estimated",
                        4,
                        get_tid(rid),
                        token_ts_s,
                        {
                            "rid": rid,
                            "output_length_so_far": idx,
                            "output_count": output_count,
                            "estimated": True,
                            "estimate_source": "uniform_from_non_stream_client_e2e",
                            "note": (
                                "Raw baseline uses stream=false client-only timing; "
                                "real token emission timestamps are not observable."
                            ),
                        },
                    )
                )
            if output_count > 1:
                events.append(
                    chrome_event(
                        "raw_tpot_window_estimated",
                        4,
                        TID_REQUEST_LIFECYCLE_DEBUG,
                        token_times[0],
                        token_times[-1] - token_times[0],
                        {
                            "rid": rid,
                            "output_count": output_count,
                            "estimated": True,
                            "tpot_s": (token_times[-1] - token_times[0]) / (output_count - 1),
                            "estimate_source": "uniform_from_non_stream_client_e2e",
                        },
                    )
                )


def write_raw_bench_summary_trace(
    events: list[dict[str, Any]],
    raw_client_rows: list[dict[str, Any]],
) -> None:
    for row in raw_client_rows:
        if "meta_info" in row:
            continue
        if "completed" not in row and "mean_e2e_latency_ms" not in row:
            continue
        duration_s = float(row.get("duration") or 0.0)
        args = {
            "backend": row.get("backend"),
            "dataset_name": row.get("dataset_name"),
            "request_rate": row.get("request_rate"),
            "completed": row.get("completed"),
            "duration_s": duration_s,
            "request_throughput": row.get("request_throughput"),
            "output_throughput": row.get("output_throughput"),
            "mean_e2e_latency_ms": row.get("mean_e2e_latency_ms"),
            "p90_e2e_latency_ms": row.get("p90_e2e_latency_ms"),
            "p99_e2e_latency_ms": row.get("p99_e2e_latency_ms"),
            "mean_ttft_ms": row.get("mean_ttft_ms"),
            "p99_ttft_ms": row.get("p99_ttft_ms"),
            "mean_tpot_ms": row.get("mean_tpot_ms"),
            "p99_tpot_ms": row.get("p99_tpot_ms"),
            "collector": "raw_sglang_bench_serving",
        }
        if duration_s > 0:
            events.append(
                chrome_event(
                    "raw_bench_serving_run",
                    4,
                    TID_BATCH_FORWARD,
                    0.0,
                    duration_s,
                    args,
                )
            )
        else:
            events.append(
                chrome_instant(
                    "raw_bench_serving_summary",
                    4,
                    TID_BATCH_FORWARD,
                    0.0,
                    args,
                )
            )


def write_raw_sglang_trace(
    events: list[dict[str, Any]],
    raw_dir: Path | None,
) -> bool:
    if raw_dir is None:
        return False
    raw_event_path = raw_dir / "raw_events.jsonl"
    raw_client_rows = load_json_payload_rows(raw_dir / "client_metrics.jsonl")
    raw_events = event_log.load_jsonl(raw_event_path) if raw_event_path.exists() else []
    response_by_rid = response_rows_by_rid(raw_dir / "response.json")
    if not raw_events and not raw_client_rows:
        return False

    chrome_metadata(
        events,
        4,
        "raw_sglang",
        {
            TID_BATCH_FORWARD: "01_raw_request_e2e",
            TID_SCHEDULER_CONTROL: "02_raw_config_summary",
            TID_REQUEST_LIFECYCLE_DEBUG: "20_raw_client_timing",
        },
        process_sort_index=1,
    )

    rid_to_tid = {}
    next_tid = [100]

    def get_tid(rid: str) -> int:
        rid_str = str(rid)
        if rid_str not in rid_to_tid:
            tid = next_tid[0]
            next_tid[0] += 1
            rid_to_tid[rid_str] = tid
            events.append({
                "name": "thread_name",
                "ph": "M",
                "pid": 4,
                "tid": tid,
                "args": {"name": f"request: {rid_str}"}
            })
        return rid_to_tid[rid_str]

    base_s = raw_trace_base_s(raw_events, raw_client_rows)
    for row in raw_events:
        event = row.get("event")
        if event == "raw_collect_config":
            ts_s = float(row.get("ts", 0.0) or 0.0) - base_s
            events.append(
                chrome_instant(
                    "raw_collect_config",
                    4,
                    TID_SCHEDULER_CONTROL,
                    max(ts_s, 0.0),
                    {
                        "relative_to_raw_base_s": ts_s,
                        "collector": row.get("collector"),
                        "server_entrypoint": row.get("server_entrypoint"),
                        "warmup_request_count": row.get("warmup_request_count"),
                        "flush_cache_after_warmup": row.get("flush_cache_after_warmup"),
                        "stream": row.get("stream"),
                        "disable_overlap_schedule": row.get("disable_overlap_schedule"),
                        "disable_cuda_graph": row.get("disable_cuda_graph"),
                    },
                )
            )
        elif event == "raw_request_begin":
            ts_s = float(row.get("ts", 0.0) or 0.0) - base_s
            events.append(
                chrome_instant(
                    "raw_request_begin",
                    4,
                    TID_REQUEST_LIFECYCLE_DEBUG,
                    ts_s,
                    {
                        "rid_list": row.get("rid_list"),
                        "mode": row.get("mode"),
                        "endpoint": row.get("endpoint"),
                        "stream": row.get("stream"),
                    },
                )
            )
        elif event == "raw_request_e2e":
            start_s = float(row.get("start_ts", row.get("ts", 0.0)) or 0.0) - base_s
            duration_s = float(row.get("duration_s", 0.0) or 0.0)
            events.append(
                chrome_event(
                    "raw_request_e2e",
                    4,
                    TID_BATCH_FORWARD,
                    start_s,
                    duration_s,
                    {
                        "rid_list": row.get("rid_list"),
                        "mode": row.get("mode"),
                        "endpoint": row.get("endpoint"),
                        "duration_ms": duration_s * 1000.0,
                        "first_byte_latency_s": row.get("first_byte_latency_s"),
                        "stream": row.get("stream"),
                        "stream_chunk_count": row.get("stream_chunk_count"),
                        "stream_done_ts": row.get("stream_done_ts"),
                        "payload_summary": row.get("payload_summary"),
                        "warmup_request_count": row.get("warmup_request_count"),
                        "warmup_durations_s": row.get("warmup_durations_s"),
                        "flush_cache_after_warmup": row.get("flush_cache_after_warmup"),
                        "flush_cache_duration_s": row.get("flush_cache_duration_s"),
                        "collector": "raw_sglang_client_only",
                        "note": (
                            "Low-intrusion calibration baseline: official SGLang "
                            "server entrypoint plus client-side timing only."
                        ),
                    },
                )
            )
            # Skip raw_first_byte to avoid misleading info
            pass
        elif event in ("raw_first_token", "raw_token_output"):
            if row.get("excluded_from_compare"):
                continue
            ts_s = float(row.get("ts", 0.0) or 0.0) - base_s
            rid = str(row.get("rid", ""))
            events.append(
                chrome_instant(
                    str(event),
                    4,
                    get_tid(rid),
                    ts_s,
                    {
                        "rid": rid,
                        "output_length_so_far": row.get("output_length_so_far"),
                        "output_count": row.get("output_count"),
                        "chunk_index": row.get("chunk_index"),
                        "first_token_latency_s": row.get("first_token_latency_s"),
                        "itl_s": row.get("itl_s"),
                        "stream": row.get("stream"),
                        "source": "raw_sglang_sse",
                    },
                )
            )
        elif event == "raw_stream_done":
            if row.get("excluded_from_compare"):
                continue
            ts_s = float(row.get("ts", 0.0) or 0.0) - base_s
            events.append(
                chrome_instant(
                    "raw_stream_done",
                    4,
                    TID_REQUEST_LIFECYCLE_DEBUG,
                    ts_s,
                    {
                        "rid_list": row.get("rid_list"),
                        "chunk_index": row.get("chunk_index"),
                    },
                )
            )
    stream_token_rids = raw_stream_token_rids(raw_events)
    write_raw_client_metric_trace(
        events,
        raw_client_rows,
        raw_events=raw_events,
        base_s=base_s,
        response_by_rid=response_by_rid,
        stream_token_rids=stream_token_rids,
        get_tid=get_tid,
    )
    write_raw_bench_summary_trace(events, raw_client_rows)
    return True


def predictor_events_by_index(hisim_dir: Path) -> dict[int, dict[str, Any]]:
    rows = event_log.load_jsonl(hisim_dir / "events.jsonl")
    out = {}
    for row in rows:
        if row.get("event") not in ("trace_replay_predictor", "trace_replay_predictor_child"):
            continue
        try:
            idx = int(row.get("batch_index", len(out)) or 0)
        except Exception:
            idx = len(out)
        out[idx] = row
    return out


def write_hisim_simulated_semantic_trace(
    events: list[dict[str, Any]],
    hisim: list[dict[str, Any]],
    hisim_dir: Path,
) -> None:
    predictor_by_index = predictor_events_by_index(hisim_dir)
    for row in hisim:
        index = int(row.get("index", 0) or 0)
        events.append(
            chrome_instant(
                f"hisim_select_{row.get('mode', 'UNKNOWN')}",
                2,
                TID_SCHEDULER_DECISION,
                row["start_s"],
                batch_trace_args(row),
            )
        )
        predictor = predictor_by_index.get(index)
        if predictor:
            events.append(
                chrome_instant(
                    "hisim_predictor_replay",
                    2,
                    TID_SCHEDULER_CONTROL,
                    row["start_s"],
                    {
                        "batch_index": predictor.get("batch_index"),
                        "matched": predictor.get("matched"),
                        "duration_ms": float(predictor.get("duration_s") or 0.0) * 1000.0,
                        "request_info": predictor.get("request_info"),
                        "expected_request_info": predictor.get("expected_request_info"),
                    },
                )
            )


def hisim_allocator_events(hisim_dir: Path) -> list[dict[str, Any]]:
    return [
        row
        for row in event_log.load_jsonl(hisim_dir / "events.jsonl")
        if any(str(row.get("event", "")).startswith(prefix) for prefix in HISIM_KV_EVENT_PREFIXES)
    ]


def projected_hisim_allocator_events(
    hisim: list[dict[str, Any]],
    hisim_dir: Path,
) -> list[dict[str, Any]]:
    rows = [
        row
        for row in hisim_allocator_events(hisim_dir)
        if row.get("phase") == "end"
    ]
    if not rows or not hisim:
        return []

    predictor_rows = sorted(
        predictor_events_by_index(hisim_dir).values(),
        key=lambda row: float(row.get("ts", 0.0) or 0.0),
    )
    if not predictor_rows:
        return []

    def assign_batch(row: dict[str, Any]) -> tuple[int, str]:
        row_ts = float(row.get("ts", 0.0) or 0.0)
        for predictor in predictor_rows:
            pred_ts = float(predictor.get("ts", 0.0) or 0.0)
            if row_ts <= pred_ts:
                return int(predictor.get("batch_index", 0) or 0), "prepare_batch"
        return int(predictor_rows[-1].get("batch_index", len(hisim) - 1) or 0), "post_batch_cleanup"

    grouped: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for row in sorted(rows, key=lambda item: (item.get("ts", 0), item.get("start_ts", 0))):
        batch_index, role = assign_batch(row)
        grouped.setdefault((batch_index, role), []).append(row)

    projected = []
    by_index = {int(row["index"]): row for row in hisim}
    for (batch_index, role), group in grouped.items():
        batch = by_index.get(batch_index) or hisim[min(max(batch_index, 0), len(hisim) - 1)]
        if role == "post_batch_cleanup":
            base = float(batch["end_s"])
        else:
            base = float(batch["start_s"])
        window_s = min(max(float(batch["duration_s"]) * 0.01, 0.001), 0.010)
        for offset_index, row in enumerate(group, start=1):
            projected_ts = base + window_s * offset_index / (len(group) + 1)
            projected.append(
                {
                    "batch_index": batch_index,
                    "role": role,
                    "projected_ts_s": projected_ts,
                    "raw": row,
                }
            )
    return sorted(projected, key=lambda row: row["projected_ts_s"])


def write_hisim_simulated_allocator_trace(
    events: list[dict[str, Any]],
    hisim: list[dict[str, Any]],
    hisim_dir: Path,
) -> None:
    for item in projected_hisim_allocator_events(hisim, hisim_dir):
        row = item["raw"]
        name = str(row.get("event", "hisim_allocator"))
        family = row.get("family")
        method = row.get("method")
        tid = TID_KV_CACHE_OPS if family == "hisim_kv" else TID_REQ_POOL_OPS
        ts_s = float(item["projected_ts_s"])
        args = {
            "time_domain": "hisim_simulated_projected_to_batch",
            "batch_index": item["batch_index"],
            "role": item["role"],
            "event": name,
            "family": family,
            "method": method,
            **allocator_transition(row),
            "wall_duration_ms": event_duration_s(row) * 1000.0,
        }
        events.append(chrome_instant(name, 2, tid, ts_s, args))
        available = args.get("available_after")
        if isinstance(available, int):
            counter_name = (
                "kv_effective_available_size"
                if family == "hisim_kv"
                else "req_pool_effective_available_size"
            )
            counter_tid = (
                TID_KV_EFFECTIVE_AVAILABLE
                if family == "hisim_kv"
                else TID_REQ_POOL_EFFECTIVE_AVAILABLE
            )
            events.append(
                chrome_counter(
                    counter_name,
                    2,
                    counter_tid,
                    ts_s,
                    {
                        "available_size": available,
                        "source_value": "hisim_allocator",
                    },
                )
            )


def load_json_trace(path: Path) -> dict[str, Any]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            return json.load(f)
    with path.open("r", encoding="utf-8", errors="replace") as f:
        return json.load(f)


def torch_profile_trace_files(actual_dir: Path) -> list[Path]:
    paths: list[Path] = []
    manifest_path = actual_dir / "torch_profile_manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in manifest.get("trace_files") or []:
                path = Path(str(item)).expanduser()
                if path.exists() and path.is_file():
                    paths.append(path.resolve())
        except Exception:
            pass
    if not paths:
        profile_dir = actual_dir / "torch_profile"
        if profile_dir.exists():
            paths.extend(path.resolve() for path in profile_dir.rglob("*.trace.json*"))
    out = []
    seen = set()
    for path in paths:
        if path in seen or not path.exists() or not path.is_file():
            continue
        seen.add(path)
        out.append(path)
    out = sorted(out)
    rank_files = [path for path in out if profile_rank_from_trace_path(path) is not None]
    # SGLang can leave both per-rank traces and a merged trace in the same
    # profile directory.  Loading both would duplicate every logical batch.
    return rank_files or out


def torch_profile_source(
    actual_dir: Path,
    actual_events: list[dict[str, Any]],
) -> tuple[Path, list[dict[str, Any]], str]:
    """Resolve inline or incremental sidecar profiler artifacts.

    Incremental operator profiling must not replace the measured actual trace,
    request rows, or client metrics.  A sidecar under ``actual/op_profile`` can
    therefore provide only the excluded same-shape profiler probe and its torch
    traces, while batch semantics continue to come from the original actual
    collection.
    """
    sidecar_dir = actual_dir / "op_profile"
    sidecar_manifest = sidecar_dir / "torch_profile_manifest.json"
    sidecar_events = sidecar_dir / "events.jsonl"
    if sidecar_manifest.is_file() and sidecar_events.is_file():
        rows = event_log.load_jsonl(sidecar_events)
        if rows and torch_profile_trace_files(sidecar_dir):
            return sidecar_dir, rows, "incremental_sidecar"
    return actual_dir, actual_events, "inline_actual"


def profile_rank_from_trace_path(path: Path) -> dict[str, int] | None:
    name = path.name
    tp_match = re.search(r"(?:^|-)TP-(\d+)(?:-|\.)", name)
    if tp_match is None:
        return None
    rank = {field: 0 for field in RANK_FIELDS}
    rank["tp"] = int(tp_match.group(1))
    for field, label in (("dp", "DP"), ("pp", "PP"), ("ep", "EP")):
        match = re.search(rf"(?:^|-){label}-(\d+)(?:-|\.)", name)
        if match is not None:
            rank[field] = int(match.group(1))
    return rank


def collapse_torch_profile_rank_summaries(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Select one critical-path rank for each logical multi-rank batch.

    Request latency is a wall-clock quantity, not the sum of GPU time across
    ranks.  For TP/EP profiles choose the rank with the largest GPU busy span
    (falling back to kernel total/CPU range), while retaining compact per-rank
    diagnostics on the selected row.
    """
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    order: list[tuple[Any, ...]] = []
    for row in rows:
        key = (
            row.get("profile_batch_order"),
            row.get("forward_ct"),
            row.get("batch_id"),
            row.get("batch_index"),
            row.get("mode"),
            json.dumps(row.get("rid_list") or [], sort_keys=True),
            json.dumps(row.get("request_info") or [], sort_keys=True),
        )
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(row)

    selected_rows = []
    for key in order:
        candidates = grouped[key]

        def critical_path_score(row: dict[str, Any]) -> tuple[float, float, float]:
            return (
                float(row.get("gpu_busy_span_s") or 0.0),
                float(row.get("gpu_kernel_total_s") or 0.0),
                float(row.get("cpu_duration_s") or 0.0),
            )

        selected = dict(max(candidates, key=critical_path_score))
        selected["profile_rank_count"] = len(candidates)
        selected["profile_rank_selection"] = (
            "critical_path_max_gpu_busy_span"
            if len(candidates) > 1
            else "single_rank"
        )
        selected["profile_rank_summaries"] = [
            {
                "rank": candidate.get("profile_rank"),
                "profile_trace_file": candidate.get("profile_trace_file"),
                "gpu_busy_span_s": candidate.get("gpu_busy_span_s"),
                "gpu_kernel_total_s": candidate.get("gpu_kernel_total_s"),
                "cpu_duration_s": candidate.get("cpu_duration_s"),
            }
            for candidate in sorted(
                candidates,
                key=lambda item: tuple(
                    (item.get("profile_rank") or {}).get(field, 0)
                    for field in RANK_FIELDS
                ),
            )
        ]
        selected_rows.append(selected)

    for index, row in enumerate(selected_rows):
        row["index"] = index
    return selected_rows


def parse_hisim_profiler_batch_name(name: str) -> dict[str, Any] | None:
    if not name.startswith("hisim_batch_forward"):
        return None
    out: dict[str, Any] = {"profiler_range": "hisim_batch_forward"}
    for part in name.split("|")[1:]:
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        if value == "":
            out[key] = None
            continue
        if key.endswith("_b64json"):
            base_key = key[: -len("_b64json")]
            try:
                padded = value + "=" * (-len(value) % 4)
                out[base_key] = json.loads(
                    base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
                )
            except Exception:
                out[key] = value
            continue
        if key.endswith("_json"):
            try:
                out[key[: -len("_json")]] = json.loads(value)
            except Exception:
                out[key] = value
            continue
        if key in {"forward_ct", "batch_id", "batch_index", "batch_size"}:
            try:
                out[key] = int(value)
            except ValueError:
                out[key] = value
            continue
        out[key] = value
    return out


def profile_event_ts_us(event: dict[str, Any]) -> float | None:
    try:
        return float(event.get("ts"))
    except (TypeError, ValueError):
        return None


def profile_event_dur_us(event: dict[str, Any]) -> float:
    try:
        return max(float(event.get("dur", 0.0) or 0.0), 0.0)
    except (TypeError, ValueError):
        return 0.0


def profile_event_stream_id(event: dict[str, Any]) -> str:
    args = event.get("args") or {}
    for key in ("stream", "stream_id", "Stream", "cuda_stream"):
        value = args.get(key)
        if value is not None:
            return str(value)
    return "unknown"


def is_torch_profile_gpu_event(event: dict[str, Any]) -> bool:
    if event.get("ph") != "X":
        return False
    name = str(event.get("name", ""))
    if name.startswith("hisim_batch_forward"):
        return False
    cat = str(event.get("cat", "")).lower()
    args = event.get("args") or {}
    if "kernel" in cat or "gpu_memcpy" in cat or "gpu_memset" in cat:
        return True
    if "stream" in args and "cpu" not in cat and "cuda_runtime" not in cat:
        return True
    return False


def actual_profile_probe_anchor_s(
    actual_events: list[dict[str, Any]],
    actual_base_s: float,
) -> float | None:
    begin_ts = None
    for row in actual_events:
        if row.get("event") == "actual_torch_profile_probe_request_begin":
            begin_ts = row.get("ts")
            break
    if begin_ts is None:
        for row in actual_events:
            if row.get("event") == "actual_torch_profile_start":
                begin_ts = row.get("end_ts") or row.get("ts")
                break
    if begin_ts is None:
        return None
    try:
        return float(begin_ts or 0.0) - actual_base_s
    except (TypeError, ValueError):
        return None


def build_torch_profile_batch_summary(
    actual_dir: Path,
    actual_events: list[dict[str, Any]],
    actual_base_s: float,
    actual_batches: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    profile_dir, profile_events, profile_source = torch_profile_source(
        actual_dir,
        actual_events,
    )
    trace_files = torch_profile_trace_files(profile_dir)
    if not trace_files:
        return []

    anchor_s = actual_profile_probe_anchor_s(profile_events, actual_base_s)
    summaries: list[dict[str, Any]] = []
    summary_index = 0
    for trace_file in trace_files:
        try:
            trace = load_json_trace(trace_file)
        except Exception:
            continue
        trace_events = trace.get("traceEvents") or []
        batch_events = []
        gpu_events = []
        for event in trace_events:
            if not isinstance(event, dict):
                continue
            ts_us = profile_event_ts_us(event)
            if ts_us is None:
                continue
            dur_us = profile_event_dur_us(event)
            parsed = parse_hisim_profiler_batch_name(str(event.get("name", "")))
            cat = str(event.get("cat", "")).lower()
            if event.get("ph") == "X" and parsed is not None and "gpu" not in cat:
                batch_events.append(
                    {
                        "event": event,
                        "meta": parsed,
                        "start_us": ts_us,
                        "end_us": ts_us + dur_us,
                        "duration_us": dur_us,
                    }
                )
            elif is_torch_profile_gpu_event(event):
                gpu_events.append(
                    {
                        "event": event,
                        "start_us": ts_us,
                        "end_us": ts_us + dur_us,
                        "duration_us": dur_us,
                        "stream_id": profile_event_stream_id(event),
                    }
                )
        if not batch_events:
            continue
        batch_events.sort(key=lambda item: (item["start_us"], item["end_us"]))
        gpu_events.sort(key=lambda item: (item["start_us"], item["end_us"]))
        profile_anchor_us = batch_events[0]["start_us"]
        alignment_offset_s = None
        if anchor_s is not None:
            alignment_offset_s = anchor_s - profile_anchor_us / 1_000_000.0

        # Use PyTorch Profile correlation ID mapping for exact CPU-GPU trace tracking (optimized with binary search)
        import bisect
        batch_starts = [b["start_us"] for b in batch_events]
        correlation_to_batch = {}
        for event in trace_events:
            if not isinstance(event, dict):
                continue
            cat = str(event.get("cat", "")).lower()
            if event.get("ph") == "X" and "cuda" in cat and "correlation" in event.get("args", {}):
                ts_us = event.get("ts")
                corr_id = event["args"]["correlation"]
                
                # Check which batch CPU interval contains this launch using binary search
                idx = bisect.bisect_right(batch_starts, ts_us) - 1
                if 0 <= idx < len(batch_events):
                    batch = batch_events[idx]
                    if batch["start_us"] <= ts_us < batch["end_us"]:
                        correlation_to_batch[corr_id] = idx

        assigned_gpu_by_batch = {idx: [] for idx in range(len(batch_events))}
        for item in gpu_events:
            corr_id = item["event"].get("args", {}).get("correlation")
            if corr_id is not None and corr_id in correlation_to_batch:
                batch_idx = correlation_to_batch[corr_id]
                assigned_gpu_by_batch[batch_idx].append(item)

        previous_stream_end_us: dict[str, float] = {}
        for idx, batch in enumerate(batch_events):
            assigned_gpu = assigned_gpu_by_batch[idx]

            stream_groups: dict[str, list[dict[str, Any]]] = {}
            for item in assigned_gpu:
                stream_groups.setdefault(item["stream_id"], []).append(item)

            stream_summaries = []
            for stream_id, items in sorted(stream_groups.items(), key=lambda kv: kv[0]):
                start_us = min(item["start_us"] for item in items)
                end_us = max(item["end_us"] for item in items)
                previous_end_us = previous_stream_end_us.get(stream_id)
                inter_batch_gap_s = (
                    None
                    if previous_end_us is None
                    else (start_us - previous_end_us) / 1_000_000.0
                )
                previous_stream_end_us[stream_id] = end_us
                stream_summaries.append(
                    {
                        "stream_id": stream_id,
                        "kernel_count": len(items),
                        "gpu_start_profile_us": start_us,
                        "gpu_end_profile_us": end_us,
                        "gpu_busy_span_s": (end_us - start_us) / 1_000_000.0,
                        "gpu_kernel_total_s": sum(
                            item["duration_us"] for item in items
                        )
                        / 1_000_000.0,
                        "inter_batch_gap_s": inter_batch_gap_s,
                    }
                )

            gpu_start_us = None
            gpu_end_us = None
            if assigned_gpu:
                stream_durs = {}
                for item in assigned_gpu:
                    stream_id = item["stream_id"]
                    stream_durs[stream_id] = stream_durs.get(stream_id, 0.0) + item["duration_us"]
                if stream_durs:
                    primary_stream = max(stream_durs, key=stream_durs.get)
                    primary_events = [item for item in assigned_gpu if item["stream_id"] == primary_stream]
                    gpu_start_us = min(item["start_us"] for item in primary_events)
                    gpu_end_us = max(item["end_us"] for item in primary_events)
            meta = batch["meta"]
            row = {
                "index": summary_index,
                "source": "torch_profile_batch_summary",
                "profile_artifact_source": profile_source,
                "profile_artifact_dir": str(profile_dir),
                "profile_trace_file": str(trace_file),
                "profile_rank": profile_rank_from_trace_path(trace_file)
                or {field: 0 for field in RANK_FIELDS},
                "profile_batch_order": idx,
                "forward_ct": meta.get("forward_ct"),
                "batch_id": meta.get("batch_id"),
                "batch_index": meta.get("batch_index"),
                "mode": meta.get("mode"),
                "batch_size": meta.get("batch_size"),
                "rid_list": meta.get("rid_list") or [],
                "request_info": meta.get("request_info") or [],
                "cpu_start_profile_us": batch["start_us"],
                "cpu_end_profile_us": batch["end_us"],
                "cpu_duration_s": batch["duration_us"] / 1_000_000.0,
                "duration_s": batch["duration_us"] / 1_000_000.0,
                "host_duration_s": batch["duration_us"] / 1_000_000.0,
                "duration_source": "torch_profile_cpu_range",
                "gpu_start_profile_us": gpu_start_us,
                "gpu_end_profile_us": gpu_end_us,
                "gpu_busy_span_s": None
                if gpu_start_us is None or gpu_end_us is None
                else (gpu_end_us - gpu_start_us) / 1_000_000.0,
                "gpu_kernel_total_s": sum(
                    item["duration_us"] for item in assigned_gpu
                )
                / 1_000_000.0,
                "gpu_kernel_count": len(assigned_gpu),
                "gpu_stream_count": len(stream_summaries),
                "gpu_streams": stream_summaries,
                "alignment_source": (
                    "first_profile_batch_to_actual_torch_profile_probe_request_begin"
                    if alignment_offset_s is not None
                    else "profile_trace_zero"
                ),
                "alignment_offset_s": alignment_offset_s,
            }
            if alignment_offset_s is None:
                row["actual_cpu_start_s"] = (
                    batch["start_us"] - profile_anchor_us
                ) / 1_000_000.0
                row["actual_cpu_end_s"] = (
                    batch["end_us"] - profile_anchor_us
                ) / 1_000_000.0
            else:
                row["actual_cpu_start_s"] = (
                    alignment_offset_s + batch["start_us"] / 1_000_000.0
                )
                row["actual_cpu_end_s"] = (
                    alignment_offset_s + batch["end_us"] / 1_000_000.0
                )
            if gpu_start_us is not None and gpu_end_us is not None:
                if alignment_offset_s is None:
                    row["actual_gpu_start_s"] = (
                        gpu_start_us - profile_anchor_us
                    ) / 1_000_000.0
                    row["actual_gpu_end_s"] = (
                        gpu_end_us - profile_anchor_us
                    ) / 1_000_000.0
                else:
                    row["actual_gpu_start_s"] = (
                        alignment_offset_s + gpu_start_us / 1_000_000.0
                    )
                    row["actual_gpu_end_s"] = (
                        alignment_offset_s + gpu_end_us / 1_000_000.0
                    )
            summaries.append(row)
            summary_index += 1

    summaries = collapse_torch_profile_rank_summaries(summaries)
    if actual_batches:
        project_torch_profile_batches_to_measured(
            summaries,
            actual_batches,
            actual_base_s,
        )
    return summaries


def project_torch_profile_batches_to_measured(
    profile_rows: list[dict[str, Any]],
    actual_batches: list[dict[str, Any]],
    actual_base_s: float,
) -> None:
    first_actual_raw = (actual_batches[0].get("raw") or actual_batches[0]) if actual_batches else None
    first_profile_cpu_start_us = profile_rows[0].get("cpu_start_profile_us") if profile_rows else None
    profile_to_measured_offset_s = None
    if first_actual_raw is not None and first_profile_cpu_start_us is not None:
        profile_to_measured_offset_s = row_time_s(
            first_actual_raw,
            actual_base_s,
        ) - float(first_profile_cpu_start_us) / 1_000_000.0

    for idx, row in enumerate(profile_rows):
        if idx >= len(actual_batches):
            row["projection_status"] = "missing_measured_actual_batch"
            continue
        actual_row = actual_batches[idx]
        actual_raw = actual_row.get("raw") or actual_row
        measured_start_s = row_time_s(actual_raw, actual_base_s)
        cpu_start_profile_us = row.get("cpu_start_profile_us")
        cpu_end_profile_us = row.get("cpu_end_profile_us")
        gpu_start_profile_us = row.get("gpu_start_profile_us")
        gpu_end_profile_us = row.get("gpu_end_profile_us")
        original_cpu_start_s = row.get("actual_cpu_start_s")
        original_cpu_end_s = row.get("actual_cpu_end_s")
        original_gpu_start_s = row.get("actual_gpu_start_s")
        original_gpu_end_s = row.get("actual_gpu_end_s")
        profile_probe_rid_list = row.get("rid_list") or []
        profile_probe_request_info = row.get("request_info") or []

        row.update(
            {
                "batch_index": actual_row.get("batch_index", idx),
                "mode": actual_row.get("mode"),
                "rank": actual_row.get("rank"),
                "batch_size": actual_row.get("batch_size"),
                "rid_list": actual_row.get("rid_list") or [],
                "request_info": actual_row.get("request_info") or [],
                "raw": actual_raw,
                "measured_actual_batch_index": actual_row.get("batch_index", idx),
                "measured_actual_batch_order": idx,
                "measured_actual_host_start_s": measured_start_s,
                "measured_actual_host_duration_s": actual_row.get("host_duration_s"),
                "profile_probe_rid_list": profile_probe_rid_list,
                "profile_probe_request_info": profile_probe_request_info,
                "profile_probe_cpu_start_s": original_cpu_start_s,
                "profile_probe_cpu_end_s": original_cpu_end_s,
                "profile_probe_gpu_start_s": original_gpu_start_s,
                "profile_probe_gpu_end_s": original_gpu_end_s,
                "alignment_source": "torch_profile_probe_timeline_anchored_to_first_measured_batch",
                "profile_to_measured_offset_s": profile_to_measured_offset_s,
                "projection_status": "projected_to_measured_actual_batch",
                "projection_note": (
                    "CPU/GPU timings and inter-batch gaps come from the excluded "
                    "same-shape torch profiler probe. The whole profiler timeline is "
                    "anchored to the first measured actual batch; batch semantics come "
                    "from the measured actual trace."
                ),
            }
        )
        if (
            profile_to_measured_offset_s is not None
            and cpu_start_profile_us is not None
            and cpu_end_profile_us is not None
        ):
            row["actual_cpu_start_s"] = (
                profile_to_measured_offset_s
                + float(cpu_start_profile_us) / 1_000_000.0
            )
            row["actual_cpu_end_s"] = (
                profile_to_measured_offset_s
                + float(cpu_end_profile_us) / 1_000_000.0
            )
        else:
            row["actual_cpu_start_s"] = measured_start_s
            row["actual_cpu_end_s"] = measured_start_s + float(row.get("cpu_duration_s") or 0.0)

        if (
            profile_to_measured_offset_s is not None
            and gpu_start_profile_us is not None
            and gpu_end_profile_us is not None
        ):
            row["actual_gpu_start_s"] = (
                profile_to_measured_offset_s
                + float(gpu_start_profile_us) / 1_000_000.0
            )
            row["actual_gpu_end_s"] = (
                profile_to_measured_offset_s
                + float(gpu_end_profile_us) / 1_000_000.0
            )


def write_torch_profile_batch_summary_outputs(
    out_dir: Path,
    rows: list[dict[str, Any]],
) -> None:
    event_log.dump_jsonl(out_dir / "torch_profile_batch_summary.jsonl", rows)
    selected_trace_files = {
        str(row["profile_trace_file"])
        for row in rows
        if row.get("profile_trace_file")
    }
    all_trace_files = set(selected_trace_files)
    for row in rows:
        for rank_summary in row.get("profile_rank_summaries") or []:
            trace_file = rank_summary.get("profile_trace_file")
            if trace_file:
                all_trace_files.add(str(trace_file))
    summary = {
        "source": "torch_profile_batch_summary",
        "batch_count": len(rows),
        "trace_files": sorted(all_trace_files),
        "selected_critical_path_trace_files": sorted(selected_trace_files),
        "batches": rows,
    }
    with (out_dir / "torch_profile_batch_summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


def load_reusable_torch_profile_batch_summary(
    summary_path: Path | None,
    *,
    actual_dir: Path,
    actual_events: list[dict[str, Any]],
    actual_batches: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if summary_path is None or not summary_path.is_file():
        return []
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    rows = payload.get("batches")
    if not isinstance(rows, list) or len(rows) != len(actual_batches):
        return []

    profile_dir, _, _ = torch_profile_source(actual_dir, actual_events)
    current_trace_files = {
        str(path.resolve()) for path in torch_profile_trace_files(profile_dir)
    }
    cached_trace_files = {
        str(Path(str(path)).expanduser().resolve())
        for path in payload.get("trace_files") or []
    }
    if current_trace_files != cached_trace_files:
        return []

    for row, actual in zip(rows, actual_batches):
        for key in ("batch_index", "mode", "batch_size", "rid_list", "request_info"):
            if row.get(key) != actual.get(key):
                return []

    reused_rows = []
    for row in rows:
        reused = dict(row)
        reused["profile_summary_reuse_source"] = str(summary_path.resolve())
        reused_rows.append(reused)
    return reused_rows


def write_torch_profile_batch_trace(
    events: list[dict[str, Any]],
    rows: list[dict[str, Any]],
) -> None:
    pid = 5
    for row in rows:
        cpu_start_s = float(row.get("actual_cpu_start_s") or 0.0)
        cpu_duration_s = float(row.get("cpu_duration_s") or 0.0)
        events.append(
            chrome_event(
                f"torch_profile_cpu_{row.get('mode', 'UNKNOWN')}_{row.get('index')}",
                pid,
                1,
                cpu_start_s,
                cpu_duration_s,
                {
                    **batch_trace_args(row),
                    "time_domain": "torch_profile_batch_cpu",
                    "profile_trace_file": row.get("profile_trace_file"),
                    "profile_batch_order": row.get("profile_batch_order"),
                    "forward_ct": row.get("forward_ct"),
                    "cpu_duration_ms": cpu_duration_s * 1000.0,
                    "alignment_source": row.get("alignment_source"),
                    "alignment_offset_s": row.get("alignment_offset_s"),
                    "projection_status": row.get("projection_status"),
                    "projection_note": row.get("projection_note"),
                    "measured_actual_host_start_s": row.get("measured_actual_host_start_s"),
                    "measured_actual_host_duration_s": row.get("measured_actual_host_duration_s"),
                    "profile_probe_rid_list": row.get("profile_probe_rid_list"),
                    "profile_probe_cpu_start_s": row.get("profile_probe_cpu_start_s"),
                    "profile_probe_cpu_end_s": row.get("profile_probe_cpu_end_s"),
                    "note": (
                        "Batch CPU range distilled from SGLang torch profiler "
                        "record_function('hisim_batch_forward|...') and projected "
                        "onto the measured actual time axis when available. This is "
                        "an excluded same-shape profiler probe, not the measured request."
                    ),
                },
            )
        )
        gpu_start_s = row.get("actual_gpu_start_s")
        gpu_end_s = row.get("actual_gpu_end_s")
        if gpu_start_s is None or gpu_end_s is None:
            continue
        gpu_duration_s = max(float(gpu_end_s) - float(gpu_start_s), 0.0)
        events.append(
            chrome_event(
                f"torch_profile_gpu_{row.get('mode', 'UNKNOWN')}_{row.get('index')}",
                pid,
                2,
                float(gpu_start_s),
                gpu_duration_s,
                {
                    **batch_trace_args(row),
                    "time_domain": "torch_profile_batch_gpu",
                    "profile_trace_file": row.get("profile_trace_file"),
                    "profile_batch_order": row.get("profile_batch_order"),
                    "forward_ct": row.get("forward_ct"),
                    "gpu_busy_span_ms": gpu_duration_s * 1000.0,
                    "gpu_kernel_total_ms": float(
                        row.get("gpu_kernel_total_s") or 0.0
                    )
                    * 1000.0,
                    "gpu_kernel_count": row.get("gpu_kernel_count"),
                    "gpu_stream_count": row.get("gpu_stream_count"),
                    "gpu_streams": row.get("gpu_streams"),
                    "alignment_source": row.get("alignment_source"),
                    "projection_status": row.get("projection_status"),
                    "projection_note": row.get("projection_note"),
                    "measured_actual_host_start_s": row.get("measured_actual_host_start_s"),
                    "profile_probe_gpu_start_s": row.get("profile_probe_gpu_start_s"),
                    "profile_probe_gpu_end_s": row.get("profile_probe_gpu_end_s"),
                    "note": (
                        "Batch GPU span distilled from CUDA/kernel events in the "
                        "SGLang torch profiler trace. Per-stream details are in args; "
                        "placement is projected onto the measured actual time axis when "
                        "available. This is an excluded same-shape profiler probe."
                    ),
                },
            )
        )


def write_chrome_trace(
    actual: list[dict[str, Any]],
    hisim: list[dict[str, Any]],
    out_path: Path,
    *,
    actual_dir: Path,
    hisim_dir: Path,
    raw_dir: Path | None = None,
    torch_profile_summary_json: Path | None = None,
) -> int:
    actual_events = event_log.load_jsonl(actual_dir / "events.jsonl")
    actual_base_s = actual_trace_base_s(actual, actual_events)
    actual_projection_by_batch = build_actual_scheduler_projections(actual_dir, actual)
    torch_profile_batches = load_reusable_torch_profile_batch_summary(
        torch_profile_summary_json,
        actual_dir=actual_dir,
        actual_events=actual_events,
        actual_batches=actual,
    )
    if not torch_profile_batches:
        torch_profile_batches = build_torch_profile_batch_summary(
            actual_dir,
            actual_events,
            actual_base_s,
            actual,
        )
    if torch_profile_batches:
        write_torch_profile_batch_summary_outputs(out_path.parent, torch_profile_batches)
    has_cuda_event_batches = any(
        row.get("duration_source") == "cuda_event"
        or row.get("duration_cuda_s") is not None
        or row.get("duration_cuda_ms") is not None
        for row in actual
    )
    events = []
    chrome_metadata(
        events,
        1,
        "actual_sglang_wall",
        actual_wall_threads(
            has_torch_profile=bool(torch_profile_batches),
            has_cuda_event=has_cuda_event_batches,
        ),
        process_sort_index=3,
    )
    chrome_metadata(
        events,
        2,
        "hisim_simulation",
        {
            **TRACE_VIEW_THREADS,
            TID_REQUEST_LIFECYCLE_DEBUG: "20_request_lifecycle",
        },
        process_sort_index=2,
    )
    if torch_profile_batches:
        chrome_metadata(
            events,
            5,
            "torch_profile_probe_aligned",
            TORCH_PROFILE_PROBE_THREADS,
            process_sort_index=4,
        )
    actual_cuda_event_cursor_s: float | None = None
    actual_cuda_event_anchor_s: float | None = None
    use_cuda_event_fallback = not bool(torch_profile_batches) and has_cuda_event_batches
    use_host_forward_primary = bool(torch_profile_batches) or not has_cuda_event_batches
    write_torch_profile_batch_trace(events, torch_profile_batches)
    for row in actual:
        batch_index = int(row.get("batch_index", row.get("index", 0)) or 0)
        args = batch_trace_args(row)
        args.update(actual_scheduler_projection_args(actual_projection_by_batch.get(batch_index)))
        actual_host_start_s = row_time_s(row.get("raw", {}), actual_base_s)
        actual_cuda_start_s = actual_cuda_wall_start_s(row, actual_base_s)
        actual_cuda_end_s = actual_cuda_wall_end_s(row, actual_base_s)
        host_duration = float(row.get("host_duration_s") or row["duration_s"])
        actual_host_end_s = actual_host_start_s + host_duration
        cuda_duration = float(row["duration_s"])
        cuda_enqueue_estimated_end_s = actual_cuda_start_s + cuda_duration
        cuda_wall_fields = actual_cuda_wall_args(row)
        row_has_cuda_event = (
            row.get("duration_source") == "cuda_event"
            or row.get("duration_cuda_s") is not None
            or row.get("duration_cuda_ms") is not None
        )
        if use_host_forward_primary:
            events.append(
                chrome_event(
                    f"actual_host_batch_forward_{row['mode']}_{row['index']}",
                    1,
                    TID_BATCH_FORWARD,
                    actual_host_start_s,
                    host_duration,
                    {
                        **args,
                        "time_domain": "actual_host_wall_semantic_trace",
                        "duration_ms": host_duration * 1000.0,
                        "duration_source": row.get("duration_source"),
                        "cuda_timing_enabled": False,
                        "note": (
                            "Measured actual CUDA event timing is disabled; CPU/GPU "
                            "batch view should come from the torch profiler probe."
                        ),
                    },
                )
            )
        if use_cuda_event_fallback and row_has_cuda_event:
            measured_gap_s = row.get("inter_cuda_gap_s")
            try:
                measured_gap_s = (
                    None if measured_gap_s is None else float(measured_gap_s or 0.0)
                )
            except (TypeError, ValueError):
                measured_gap_s = None
            if actual_cuda_event_cursor_s is None:
                cuda_event_start_s = actual_cuda_start_s
                actual_cuda_event_anchor_s = actual_cuda_start_s
                cuda_event_alignment_source = "first_cuda_start_event_host_record_ts"
            elif measured_gap_s is not None:
                cuda_event_start_s = actual_cuda_event_cursor_s + measured_gap_s
                cuda_event_alignment_source = "previous_end_event_to_current_start_event"
                if measured_gap_s > 0:
                    events.append(
                        chrome_event(
                            f"actual_cuda_gap_before_{row['mode']}_{row['index']}",
                            1,
                            TID_BATCH_FORWARD,
                            actual_cuda_event_cursor_s,
                            measured_gap_s,
                            {
                                "batch_index": batch_index,
                                "mode": row.get("mode"),
                                "duration_ms": measured_gap_s * 1000.0,
                                "time_domain": "actual_cuda_event_timeline_fallback",
                                "gap_source": row.get("inter_cuda_gap_source"),
                                "previous_cuda_batch_id": row.get(
                                    "previous_cuda_batch_id"
                                ),
                                "previous_cuda_batch_index": row.get(
                                    "previous_cuda_batch_index"
                                ),
                                "cuda_stream_id": row.get("cuda_stream_id"),
                                "alignment_anchor_s": actual_cuda_event_anchor_s,
                            },
                        )
                    )
                elif measured_gap_s < 0:
                    events.append(
                        chrome_instant(
                            f"actual_cuda_negative_gap_before_{row['mode']}_{row['index']}",
                            1,
                            TID_BATCH_FORWARD,
                            actual_cuda_event_cursor_s,
                            {
                                "batch_index": batch_index,
                                "mode": row.get("mode"),
                                "inter_cuda_gap_s": measured_gap_s,
                                "time_domain": "actual_cuda_event_timeline_fallback",
                                "gap_source": row.get("inter_cuda_gap_source"),
                                "note": (
                                    "Negative event gap means the compared CUDA events were "
                                    "not serialized in this event ordering, likely different streams."
                                ),
                            },
                        )
                    )
            else:
                cuda_event_start_s = max(actual_cuda_event_cursor_s, actual_cuda_start_s)
                cuda_event_alignment_source = "fallback_host_record_ts_missing_inter_gap"
            events.append(
                chrome_event(
                    f"actual_cuda_{row['mode']}_{row['index']}",
                    1,
                    TID_BATCH_FORWARD,
                    cuda_event_start_s,
                    cuda_duration,
                    {
                        **args,
                        **cuda_wall_fields,
                        "time_domain": "actual_cuda_event_timeline_fallback",
                        "alignment_anchor_s": actual_cuda_event_anchor_s,
                        "alignment_anchor_source": "first_cuda_start_event_host_record_ts",
                        "cuda_event_alignment_source": cuda_event_alignment_source,
                        "duration_ms": cuda_duration * 1000.0,
                        "duration_cuda_ms": cuda_duration * 1000.0,
                        "host_wall_start_s": actual_host_start_s,
                        "host_duration_s": host_duration,
                        "cuda_event_start_s": cuda_event_start_s,
                        "cuda_event_end_s": cuda_event_start_s + cuda_duration,
                        "cuda_enqueue_start_s": actual_cuda_start_s,
                        "cuda_enqueue_estimated_end_s": cuda_enqueue_estimated_end_s,
                        "cuda_wall_end_s": actual_cuda_end_s,
                        "note": (
                            "Fallback CUDA event summary used only when no SGLang "
                            "torch profiler batch summary is available."
                        ),
                    },
                )
            )
            events.append(
                chrome_instant(
                    f"actual_cuda_select_{row.get('mode', 'UNKNOWN')}",
                    1,
                    TID_SCHEDULER_DECISION,
                    cuda_event_start_s,
                    {
                        **batch_trace_args(row),
                        "time_domain": "actual_cuda_event_timeline_fallback",
                        "cuda_event_alignment_source": cuda_event_alignment_source,
                    },
                )
            )
            actual_cuda_event_cursor_s = cuda_event_start_s + cuda_duration
        if row_has_cuda_event:
            events.append(
                chrome_event(
                    f"actual_cuda_enqueue_anchored_{row['mode']}_{row['index']}",
                    1,
                    TID_CUDA_FORWARD_DEBUG,
                    actual_cuda_start_s,
                    cuda_duration,
                    {
                        **args,
                        **cuda_wall_fields,
                        "time_domain": "host_enqueue_anchored_debug",
                        "duration_ms": cuda_duration * 1000.0,
                        "cuda_enqueue_start_s": actual_cuda_start_s,
                        "cuda_enqueue_estimated_end_s": cuda_enqueue_estimated_end_s,
                        "debug_only": True,
                        "note": (
                            "Raw debug placement anchored to the host time when the CUDA "
                            "start event was recorded. This can overlap under async "
                            "enqueue and is not proof of overlapping execution on one stream."
                        ),
                    },
                )
            )
        events.append(
            chrome_event(
                f"actual_host_run_batch_{row['mode']}_{row['index']}",
                1,
                TID_BATCH_FORWARD_HOST_DEBUG,
                actual_host_start_s,
                host_duration,
                {
                    **args,
                    **cuda_wall_fields,
                    "time_domain": "actual_wall_clock",
                    "duration_ms": host_duration * 1000.0,
                    "duration_source": "host_wall_debug",
                    "cuda_forward_duration_ms": cuda_duration * 1000.0,
                    "cuda_enqueue_start_s": actual_cuda_start_s,
                    "cuda_enqueue_estimated_end_s": cuda_enqueue_estimated_end_s,
                    "note": (
                        "Host Scheduler.run_batch span. This includes Python/control "
                        "work, enqueue/copy/result handling. It should only overlap "
                        "with another host span if CPU scheduling itself overlaps."
                    ),
                },
            )
        )
        if row_has_cuda_event and cuda_enqueue_estimated_end_s > actual_host_end_s:
            events.append(
                chrome_event(
                    f"actual_cuda_pending_after_host_{row['mode']}_{row['index']}",
                    1,
                    TID_BATCH_FORWARD_HOST_DEBUG,
                    actual_host_end_s,
                    cuda_enqueue_estimated_end_s - actual_host_end_s,
                    {
                        "batch_index": batch_index,
                        "mode": row.get("mode"),
                        "duration_ms": (
                            cuda_enqueue_estimated_end_s - actual_host_end_s
                        )
                        * 1000.0,
                        "time_domain": "host_enqueue_anchored_debug",
                        "debug_only": True,
                        "note": (
                            "Estimated CUDA pending window after host run_batch returns, "
                            "using enqueue-anchored CUDA elapsed duration. This shows why "
                            "the next host batch may start before the previous CUDA elapsed "
                            "span has completed, without implying host run_batch overlap."
                        ),
                    },
                )
            )
    for row in hisim:
        events.append(
            chrome_event(
                f"hisim_{row['mode']}_{row['index']}",
                2,
                TID_BATCH_FORWARD,
                row["start_s"],
                row["duration_s"],
                {
                    **batch_trace_args(row),
                    "forward_latency_s": row.get("forward_latency_s"),
                    "l2_load_latency_s": row.get("l2_load_latency_s"),
                    "l2_backup_latency_s": row.get("l2_backup_latency_s"),
                    "time_domain": row.get("time_domain", "hisim_replay_wall_clock"),
                    "wall_clock_source": row.get("wall_clock_source", "cursor_fallback"),
                    "idle_gap_before_s": row.get("idle_gap_before_s", 0.0),
                },
            )
        )
    write_actual_semantic_trace(
        events,
        actual_events,
        actual_base_s,
        actual_projection_by_batch,
        actual_dir=actual_dir,
    )
    write_actual_request_summary_trace(events, actual_dir, actual_base_s)
    write_hisim_simulated_semantic_trace(events, hisim, hisim_dir)
    write_hisim_simulated_allocator_trace(events, hisim, hisim_dir)
    write_hisim_request_summary_trace(events, hisim_dir)
    write_raw_sglang_trace(events, raw_dir)
    remap_trace_processes_for_main_view(events)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump({"traceEvents": events, "displayTimeUnit": "ms"}, f, ensure_ascii=False)
        f.write("\n")
    return len(torch_profile_batches)


def write_resource_timeline(actual_dir: Path, hisim_dir: Path, out_path: Path) -> None:
    rows = []
    actual_events = event_log.load_jsonl(actual_dir / "events.jsonl")
    actual_forward = normalize_actual_batches(actual_dir)
    actual_base_s = actual_trace_base_s(actual_forward, actual_events)
    actual_projection_by_batch = build_actual_scheduler_projections(actual_dir, actual_forward)
    for batch in actual_forward:
        batch_index = int(batch.get("batch_index", batch.get("index", 0)) or 0)
        projection = actual_projection_by_batch.get(batch_index)
        if not projection:
            continue
        batch_ts_s = row_time_s(batch.get("raw", {}), actual_base_s)
        rows.append(
            {
                "source": "actual",
                "time_domain": "actual_wall_clock_aligned_to_first_observed_event",
                "resource": "actual_kv_scheduler_projection",
                "index": batch.get("index"),
                "batch_index": batch_index,
                "name": "actual_scheduler_token_capacity",
                "mode": batch.get("mode"),
                "rid_list": batch.get("rid_list"),
                "request_info": batch.get("request_info"),
                "ts_s": batch_ts_s,
                "projection_is_observed_allocator_state": False,
                "alignment_standard": projection.get("alignment_standard"),
                "alignment_basis": projection.get("alignment_basis"),
                "projection_space": projection.get("projection_space"),
                "projection_role": projection.get("kv_projection_role"),
                "effective_available_rule": projection.get("kv_effective_available_rule"),
                "capacity_source": projection.get("kv_projection_capacity_source"),
                "compare_target": projection.get("kv_projection_compare_target"),
                "capacity": projection.get("kv_capacity"),
                "available_before": projection.get("kv_available_before"),
                "available_after": projection.get("kv_available_after"),
                "available_delta": projection.get("kv_available_delta"),
                "scheduled_kv_tokens": projection.get("scheduled_kv_tokens"),
                "projection_note": projection.get("projection_note"),
            }
        )
        rows.append(
            {
                "source": "actual",
                "time_domain": "actual_wall_clock_aligned_to_first_observed_event",
                "resource": "actual_req_pool_scheduler_projection",
                "index": batch.get("index"),
                "batch_index": batch_index,
                "name": "actual_scheduler_req_pool_capacity",
                "mode": batch.get("mode"),
                "rid_list": batch.get("rid_list"),
                "ts_s": batch_ts_s,
                "projection_is_observed_allocator_state": False,
                "alignment_standard": projection.get("alignment_standard"),
                "alignment_basis": projection.get("alignment_basis"),
                "projection_space": projection.get("projection_space"),
                "projection_role": projection.get("req_pool_projection_role"),
                "effective_available_rule": projection.get("req_pool_effective_available_rule"),
                "capacity_source": projection.get("req_pool_projection_capacity_source"),
                "compare_target": projection.get("req_pool_projection_compare_target"),
                "capacity": projection.get("req_pool_capacity"),
                "available_before": projection.get("req_pool_available_before"),
                "available_after": projection.get("req_pool_available_after"),
                "available_delta": projection.get("req_pool_available_delta"),
                "new_rid_count": projection.get("new_rid_count"),
                "new_rids": projection.get("new_rids"),
                "released_rid_count_since_previous_batch": projection.get(
                    "released_rid_count_since_previous_batch"
                ),
                "released_rids_since_previous_batch": projection.get(
                    "released_rids_since_previous_batch"
                ),
                "projection_note": projection.get("projection_note"),
            }
        )
    for index, row in enumerate(actual_events):
        if is_actual_allocator_micro(row):
            ts_s = row_time_s(row, actual_base_s)
            if ts_s < 0:
                continue
            resource = row.get("resource")
            if resource not in ACTUAL_ALLOCATOR_MICRO_RESOURCES:
                resource = "actual_kv_micro"
            rows.append(
                {
                    "source": "actual",
                    "time_domain": "actual_wall_clock_aligned_to_first_observed_event",
                    "resource": resource,
                    "index": index,
                    "name": row.get("name"),
                    "phase": row.get("phase"),
                    "ts_s": ts_s,
                    "duration_s": event_duration_s(row),
                    "mode": row.get("mode"),
                    "rid_list": row.get("rid_list"),
                    "allocator_class": row.get("allocator_class"),
                    "available_before": row.get("available_before"),
                    "available_after": row.get("available_after"),
                    "available_delta": row.get("available_delta"),
                    "allocator_before": row.get("allocator_before"),
                    "allocator_after": row.get("allocator_after"),
                    "req_pool_available_before": row.get("req_pool_available_before"),
                    "req_pool_available_after": row.get("req_pool_available_after"),
                    "req_pool_available_delta": row.get("req_pool_available_delta"),
                    "req_pool_allocator_before": row.get("req_pool_allocator_before"),
                    "req_pool_allocator_after": row.get("req_pool_allocator_after"),
                }
            )
        elif row.get("event") == "batch_forward" and row.get("memory"):
            memory = row.get("memory") or {}
            rows.append(
                {
                    "source": "actual",
                    "time_domain": "actual_wall_clock_aligned_to_first_observed_event",
                    "resource": "cuda_memory",
                    "index": index,
                    "name": row.get("event"),
                    "phase": row.get("phase"),
                    "ts_s": row_time_s(row, actual_base_s),
                    "allocated_bytes": memory.get("allocated_bytes"),
                    "reserved_bytes": memory.get("reserved_bytes"),
                    "max_allocated_bytes": memory.get("max_allocated_bytes"),
                    "max_reserved_bytes": memory.get("max_reserved_bytes"),
                }
            )
        elif is_actual_allocator_event(row):
            name = str(row.get("event"))
            family = "actual_kv" if name.startswith("kv_") else "actual_req_pool"
            rows.append(
                {
                    "source": "actual",
                    "time_domain": "actual_wall_clock_aligned_to_first_observed_event",
                    "resource": family,
                    "index": index,
                    "name": name,
                    "phase": row.get("phase"),
                    "ts_s": row_time_s(row, actual_base_s),
                    "wall_duration_s": event_duration_s(row),
                    **allocator_transition(row),
                }
            )

    hisim_forward = normalize_hisim_batches(hisim_dir)
    for index, item in enumerate(projected_hisim_allocator_events(hisim_forward, hisim_dir)):
        row = item["raw"]
        rows.append(
            {
                "source": "hisim",
                "time_domain": "hisim_simulated_projected_to_batch",
                "resource": row.get("family") or row.get("event"),
                "index": index,
                "batch_index": item["batch_index"],
                "role": item["role"],
                "name": row.get("event"),
                "method": row.get("method"),
                "phase": row.get("phase"),
                "ts_s": item["projected_ts_s"],
                "wall_duration_s": event_duration_s(row),
                **allocator_transition(row),
            }
        )
    rows.sort(
        key=lambda row: (
            str(row.get("source", "")),
            str(row.get("time_domain", "")),
            float(row.get("ts_s") or 0.0),
            str(row.get("resource", "")),
            int(row.get("index") or 0),
        )
    )
    event_log.dump_jsonl(out_path, rows)


def write_summary(
    out_dir: Path,
    actual: list[dict[str, Any]],
    hisim: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    output_length_mismatches: list[dict[str, Any]],
    semantic_summary: dict[str, Any] | None = None,
) -> None:
    strict_mismatches = [row for row in rows if not row["strict_match"]]
    shape_mismatches = [
        row
        for row in rows
        if not row["actual_present"] or not row["hisim_present"] or not row["shape_match"]
    ]
    duration_diffs = [abs(row["duration_diff_s"]) for row in rows if row.get("duration_diff_s") is not None]
    duration_source_counts = Counter(
        str(row.get("duration_source", "unknown")) for row in actual
    )
    hisim_duration_source_counts = Counter(
        str(row.get("raw", {}).get("forward_latency_source", "unknown")) for row in hisim
    )
    summary = {
        "actual_batch_count": len(actual),
        "hisim_batch_count": len(hisim),
        "strict_mismatch_count": len(strict_mismatches),
        "shape_mismatch_count": len(shape_mismatches),
        "batch_index_mismatch_count": sum(1 for row in rows if not row["batch_index_match"]),
        "rank_mismatch_count": sum(1 for row in rows if not row["rank_match"]),
        "mode_mismatch_count": sum(1 for row in rows if not row["mode_match"]),
        "rid_list_mismatch_count": sum(1 for row in rows if not row["rid_list_match"]),
        "order_mismatch_count": sum(1 for row in rows if not row["order_match"]),
        "first_mismatch_index": strict_mismatches[0]["index"] if strict_mismatches else None,
        "first_mismatch_kind": strict_mismatches[0]["mismatch_kind"] if strict_mismatches else None,
        "mean_abs_duration_diff_s": mean(duration_diffs) if duration_diffs else None,
        "output_length_mismatch_count": len(output_length_mismatches),
        "actual_total_batch_time_s": sum(row["duration_s"] for row in actual),
        "hisim_total_batch_time_s": sum(row["duration_s"] for row in hisim),
        "actual_batch_duration_source_counts": dict(duration_source_counts),
        "hisim_batch_duration_source_counts": dict(hisim_duration_source_counts),
        "actual_total_host_batch_time_s": sum(
            float(row.get("host_duration_s") or 0.0) for row in actual
        ),
        "actual_total_cuda_batch_time_s": sum(
            float(row.get("duration_cuda_s") or 0.0) for row in actual
        ),
    }
    if semantic_summary is not None:
        summary.update(semantic_summary)
    torch_profile_summary_path = out_dir / "torch_profile_batch_summary.json"
    torch_profile_summary = None
    if torch_profile_summary_path.exists():
        try:
            torch_profile_summary = json.loads(
                torch_profile_summary_path.read_text(encoding="utf-8")
            )
            summary["torch_profile_batch_count"] = torch_profile_summary.get(
                "batch_count", 0
            )
            summary["torch_profile_trace_file_count"] = len(
                torch_profile_summary.get("trace_files") or []
            )
        except Exception:
            torch_profile_summary = None
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    with (out_dir / "summary.md").open("w", encoding="utf-8") as f:
        f.write("# hisim/SGLang Compare Summary\n\n")
        for key, value in summary.items():
            f.write(f"- `{key}`: `{value}`\n")
        if output_length_mismatches:
            f.write("\n## Output Length Mismatch\n\n")
            f.write("Dummy load or shallow real weights can emit EOS/repeated tokens early. The replay default uses requested length; use `--replay-output-length-source actual` only for diagnostic replay.\n\n")
            f.write("```json\n")
            f.write(json.dumps(output_length_mismatches[:5], ensure_ascii=False, indent=2, sort_keys=True))
            f.write("\n```\n")
        if strict_mismatches:
            f.write("\n## First Batch Mismatch\n\n")
            f.write("```json\n")
            f.write(json.dumps(strict_mismatches[0], ensure_ascii=False, indent=2, sort_keys=True))
            f.write("\n```\n")
        if semantic_summary is not None:
            f.write("\n## Semantic Compare\n\n")
            for key, value in semantic_summary.items():
                f.write(f"- `{key}`: `{value}`\n")
        if torch_profile_summary is not None:
            f.write("\n## Torch Profile Batch Summary\n\n")
            f.write(
                f"- `batch_count`: `{torch_profile_summary.get('batch_count', 0)}`\n"
            )
            for path in torch_profile_summary.get("trace_files") or []:
                f.write(f"- `trace_file`: `{path}`\n")


def main() -> None:
    args = parse_args()
    actual_dir = Path(args.actual_dir).resolve()
    hisim_dir = Path(args.hisim_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    raw_dir = Path(args.raw_dir).resolve() if args.raw_dir else None
    torch_profile_summary_json = (
        Path(args.torch_profile_summary_json).resolve()
        if args.torch_profile_summary_json
        else None
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    actual = normalize_actual_batches(actual_dir)
    hisim = normalize_hisim_batches(hisim_dir)
    rows = compare_batches(actual, hisim)
    output_length_mismatches = load_output_length_mismatches(actual_dir)
    semantic_rows = build_semantic_compare(actual_dir, hisim_dir, actual, hisim)
    semantic_summary = write_semantic_summary(out_dir, semantic_rows)
    event_log.dump_jsonl(out_dir / "batch_compare.jsonl", rows)
    event_log.dump_jsonl(out_dir / "semantic_compare.jsonl", semantic_rows)
    torch_profile_batch_count = write_chrome_trace(
        actual,
        hisim,
        out_dir / "combined_trace.json",
        actual_dir=actual_dir,
        hisim_dir=hisim_dir,
        raw_dir=raw_dir,
        torch_profile_summary_json=torch_profile_summary_json,
    )
    write_resource_timeline(actual_dir, hisim_dir, out_dir / "resource_timeline.jsonl")
    write_summary(out_dir, actual, hisim, rows, output_length_mismatches, semantic_summary)
    stdout_trace_summary = write_stdout_trace_summary_compare(
        out_dir,
        actual_dir=actual_dir,
        raw_dir=raw_dir,
        hisim_dir=hisim_dir,
    )
    error_attribution = build_error_attribution(
        actual_dir=actual_dir,
        raw_dir=raw_dir,
        hisim_dir=hisim_dir,
        out_dir=out_dir,
        batch_rows=rows,
    )
    write_error_attribution_report(error_attribution, out_dir)
    print(
        json.dumps(
            {
                "out_dir": str(out_dir),
                "actual_batches": len(actual),
                "hisim_batches": len(hisim),
                "torch_profile_batches": torch_profile_batch_count,
                "semantic_mismatches": semantic_summary["semantic_mismatch_count"],
                "semantic_warnings": semantic_summary["semantic_warning_count"],
                "stdout_trace_summary_compare": {
                    name: {
                        "stdout_source": section.get("stdout_source"),
                        "trace_source": section.get("trace_source"),
                    }
                    for name, section in stdout_trace_summary.items()
                },
                "error_attribution": str(out_dir / "error_attribution.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
