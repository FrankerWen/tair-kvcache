from __future__ import annotations

import importlib
import json
import os
import time
from dataclasses import dataclass
from typing import Any

from hisim_sglang_compare import event_log
from hisim.time_predictor.base import normalize_decode_request_info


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


def is_primary_rank(row: dict[str, Any]) -> bool:
    rank = row.get("rank") or {}
    return (
        int(rank.get("tp", 0) or 0) == 0
        and int(rank.get("dp", 0) or 0) == 0
        and int(rank.get("pp", 0) or 0) == 0
    )


def row_matches_rids(row: dict[str, Any], include_rids: set[str] | None) -> bool:
    if include_rids is None:
        return True
    return any(rid in include_rids for rid in extract_rid_list(row))


def row_batch_id(row: dict[str, Any]) -> int:
    try:
        return int(row.get("batch_id") or 0)
    except Exception:
        return 0


def normalize_actual_decode_batch(row: dict[str, Any]) -> dict[str, Any]:
    mode = str(row.get("mode") or "").upper()
    request_info = row.get("request_info") or []
    if mode != "DECODE" or not request_info:
        return row
    normalized = normalize_decode_request_info(
        request_info,
        row.get("seq_lens_cpu"),
    )
    if normalized == request_info:
        return row

    out = dict(row)
    out["request_info_raw"] = request_info
    out["request_info"] = normalized
    out["request_info_source"] = "seq_lens_cpu_minus_current_decode_token"
    requests = row.get("requests")
    if (
        isinstance(requests, list)
        and len(requests) == len(normalized)
        and all(isinstance(request, dict) for request in requests)
    ):
        normalized_requests = []
        for request, (_, past_kv_length) in zip(requests, normalized):
            normalized_request = dict(request)
            normalized_request["past_kv_length"] = past_kv_length
            normalized_requests.append(normalized_request)
        out["requests"] = normalized_requests
    return out


def actual_forward_batches(
    events: list[dict[str, Any]],
    include_rids: set[str] | None = None,
) -> list[dict[str, Any]]:
    include_rids = {str(rid) for rid in include_rids} if include_rids else None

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

    batches = []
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
            ):
                if key in update:
                    merged[key] = update.get(key)
            merged["cuda_duration_update_event"] = update
        batches.append(normalize_actual_decode_batch(merged))
    return sorted(batches, key=lambda row: (row.get("start_ts", row.get("ts", 0)), row.get("batch_id", 0)))


def replay_forward_duration_s(row: dict[str, Any], fallback_s: float) -> tuple[float, str]:
    if row.get("replay_duration_s") is not None:
        return float(row.get("replay_duration_s") or fallback_s), str(
            row.get("replay_duration_source") or "replay_duration_s"
        )
    if row.get("duration_cuda_s") is not None:
        return float(row.get("duration_cuda_s") or fallback_s), "cuda_event"
    if row.get("duration_cuda_ms") is not None:
        return float(row.get("duration_cuda_ms") or 0.0) / 1000.0, "cuda_event"
    if row.get("duration_s") is not None:
        return float(row.get("duration_s") or fallback_s), "host_wall"
    return fallback_s, "fallback"


def apply_replay_duration_override(
    row: dict[str, Any],
    index: int,
    duration_overrides_by_index: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    if not duration_overrides_by_index or index >= len(duration_overrides_by_index):
        return row
    override = duration_overrides_by_index[index] or {}
    if override.get("duration_s") is None:
        return row
    out = dict(row)
    out["replay_duration_s"] = float(override.get("duration_s") or 0.0)
    out["replay_duration_source"] = str(
        override.get("duration_source") or "duration_override"
    )
    out["replay_duration_override"] = override
    return out


@dataclass
class TraceReplayTimePredictor:
    batches: list[dict[str, Any]]
    fallback_s: float = 0.001
    host_overhead_s: float = 0.0

    def __post_init__(self) -> None:
        self.index = 0

    def predict_infer_time(self, batch) -> float:
        request_info = batch.request_info() if hasattr(batch, "request_info") else []
        mode = "DECODE" if (hasattr(batch, "is_decode") and batch.is_decode()) else "EXTEND"
        batch_size = len(request_info)

        matched_row = None
        # 1. Try sequential match first
        if self.index < len(self.batches):
            row = self.batches[self.index]
            expected = row.get("request_info") or []
            if sorted(expected) == sorted(request_info):
                matched_row = row
                self.index += 1

        # 2. Try exact shape lookup across all batches
        if matched_row is None:
            exact_matches = []
            for row in self.batches:
                expected = row.get("request_info") or []
                if sorted(expected) == sorted(request_info):
                    exact_matches.append(row)
            if exact_matches:
                exact_matches.sort(key=lambda r: replay_forward_duration_s(r, self.fallback_s)[0])
                matched_row = exact_matches[len(exact_matches) // 2]

        # 3. Fall back to mode + closest tokens/size lookup
        if matched_row is None:
            candidates = [r for r in self.batches if r.get("mode") == mode]
            if candidates:
                if mode == "EXTEND":
                    query_tokens = sum(item[0] for item in request_info)
                    min_dist = min(abs(sum(x[0] for x in (r.get("request_info") or [])) - query_tokens) for r in candidates)
                    best_candidates = [r for r in candidates if abs(sum(x[0] for x in (r.get("request_info") or [])) - query_tokens) == min_dist]
                else:
                    min_dist = min(abs(len(r.get("request_info") or []) - batch_size) for r in candidates)
                    best_candidates = [r for r in candidates if abs(len(r.get("request_info") or []) - batch_size) == min_dist]
                
                durations_with_rows = []
                for r in best_candidates:
                    dur_s, dur_src = replay_forward_duration_s(r, self.fallback_s)
                    durations_with_rows.append((dur_s, dur_src, r))
                durations_with_rows.sort(key=lambda item: item[0])
                median_item = durations_with_rows[len(durations_with_rows) // 2]
                matched_row = median_item[2]

        if matched_row is not None:
            duration_s, duration_source = replay_forward_duration_s(matched_row, self.fallback_s)
            expected = matched_row.get("request_info")
            row = matched_row
        else:
            row = {}
            duration_s = self.fallback_s
            duration_source = "fallback"
            expected = None

        if mode == "DECODE":
            duration_s += self.host_overhead_s
            if self.host_overhead_s > 0:
                duration_source = f"{duration_source}+host_overhead"

        event_log.write_event(
            "trace_replay_predictor",
            phase="instant",
            batch_index=self.index,
            duration_s=duration_s,
            duration_source=duration_source,
            host_duration_s=row.get("host_duration_s"),
            duration_cuda_s=row.get("duration_cuda_s"),
            request_info=request_info,
            expected_request_info=expected,
            matched=(expected is None or sorted(expected) == sorted(request_info)),
        )
        return duration_s


def install_h100_accelerator(
    name: str = "H100",
    hbm_capacity_gb: int = 80,
    hbm_bandwidth_gb: int = 3350,
) -> None:
    acc_mod = importlib.import_module("hisim.spec.accelerator.base")
    AcceleratorInfo = getattr(acc_mod, "AcceleratorInfo")
    if AcceleratorInfo.find_by_hw_name(name) is not None:
        return
    AcceleratorInfo.from_dict(
        {
            "name": "NVIDIA H100 SXM",
            "device_alias": [name, "h100", "h100_sxm", "H100_SXM"],
            "hbm_capacity_gb": hbm_capacity_gb,
            "hbm_bandwidth_gb": hbm_bandwidth_gb,
            "inter_node_bandwidth_gb": 64,
            "intra_node_bandwidth_gb": 900,
            "vendor": "NVIDIA",
            "tflops": {
                "FP8_TENSOR": 1979,
                "FP16_TENSOR": 989,
                "BF16_TENSOR": 989,
                "FP32": 67,
            },
            "ref": "runtime registered by hisim_sglang_compare",
        },
        save_to_registry=True,
    )


def patch_hisim_predictor(
    actual_events: list[dict[str, Any]],
    fallback_s: float = 0.001,
    duration_overrides_by_index: list[dict[str, Any]] | None = None,
    host_overhead_s: float = 0.0,
    include_rids: set[str] | None = None,
) -> TraceReplayTimePredictor:
    batches = []
    for index, row in enumerate(actual_forward_batches(actual_events, include_rids=include_rids)):
        replay_duration, replay_source = replay_forward_duration_s(row, fallback_s)
        row = dict(row)
        row["host_duration_s"] = row.get("host_duration_s", row.get("duration_s"))
        row = apply_replay_duration_override(
            row,
            index,
            duration_overrides_by_index,
        )
        replay_duration, replay_source = replay_forward_duration_s(row, fallback_s)
        row["replay_duration_s"] = replay_duration
        row["replay_duration_source"] = replay_source
        batches.append(row)
    batches_path = event_log.out_dir() / "trace_replay_batches.json"
    with batches_path.open("w", encoding="utf-8") as f:
        json.dump({"batches": batches}, f, ensure_ascii=False, sort_keys=True)
        f.write("\n")
    os.environ["HISIM_TRACE_REPLAY_BATCHES_PATH"] = str(batches_path)
    os.environ["HISIM_TRACE_REPLAY_FALLBACK_S"] = str(fallback_s)
    os.environ["HISIM_TRACE_REPLAY_HOST_OVERHEAD_S"] = str(host_overhead_s)
    predictor = TraceReplayTimePredictor(batches=batches, fallback_s=fallback_s, host_overhead_s=host_overhead_s)
    config_mod = importlib.import_module("hisim.simulation.manager.config")
    ConfigManager = getattr(config_mod, "ConfigManager")
    ConfigManager.get_inference_time_predictor = classmethod(lambda cls, model, hw, sched_config: predictor)
    event_log.write_event(
        "hisim_predictor_patched",
        phase="instant",
        replay_batch_count=len(batches),
        fallback_s=fallback_s,
        host_overhead_s=host_overhead_s,
        include_rid_count=0 if include_rids is None else len(include_rids),
        replay_duration_sources=sorted(
            {str(row.get("replay_duration_source", "unknown")) for row in batches}
        ),
        batches_path=str(batches_path),
    )
    return predictor


def patch_hisim_mock_allocators() -> None:
    mock_mod = importlib.import_module("hisim.simulation.sglang.sglang_mock_class")

    def patch_method(cls, method_name: str, family: str) -> None:
        original = getattr(cls, method_name, None)
        if original is None or getattr(original, "_hisim_cmp_wrapped", False):
            return

        def wrapped(self, *args, **kwargs):
            before = event_log.allocator_snapshot(self)
            start = time.time()
            event_log.write_event(
                f"{family}_{method_name}",
                phase="begin",
                allocator=before,
                method=method_name,
                family=family,
                arg_count=len(args),
                kwarg_keys=sorted(kwargs),
            )
            ret = original(self, *args, **kwargs)
            end = time.time()
            after = event_log.allocator_snapshot(self)
            event_log.write_event(
                f"{family}_{method_name}",
                phase="end",
                allocator=after,
                before=before,
                duration_s=end - start,
                method=method_name,
                family=family,
                result=str(ret)[:512],
            )
            return ret

        setattr(wrapped, "_hisim_cmp_wrapped", True)
        setattr(cls, method_name, wrapped)

    for cls_name in ("MockTokenToKVPoolAllocator", "MockPagedTokenToKVPoolAllocator"):
        cls = getattr(mock_mod, cls_name, None)
        if cls is not None:
            for method_name in ("alloc", "alloc_extend", "alloc_decode", "free", "clear"):
                patch_method(cls, method_name, "hisim_kv")
    cls = getattr(mock_mod, "MockReqToTokenPool", None)
    if cls is not None:
        for method_name in ("alloc", "free", "clear", "write"):
            patch_method(cls, method_name, "hisim_req_pool")
    event_log.write_event("hisim_mock_allocators_patched", phase="instant")
