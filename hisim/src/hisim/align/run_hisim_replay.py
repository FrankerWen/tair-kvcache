#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from hisim_sglang_compare import event_log
from hisim_sglang_compare.trace_replay_predictor import (
    apply_replay_duration_override,
    actual_forward_batches,
    install_h100_accelerator,
    patch_hisim_mock_allocators,
    patch_hisim_predictor,
    replay_forward_duration_s,
)

STDOUT_SUMMARY_PREFIX = "HISIM_SGLANG_STDOUT_SUMMARY "


def ensure_runtime_cache_env() -> None:
    cache_root = Path(os.getenv("HISIM_SGLANG_CACHE_ROOT", "/tmp/hisim_sglang_cache"))
    defaults = {
        "XDG_CACHE_HOME": cache_root / "xdg",
        "HF_HOME": cache_root / "hf",
        "TORCH_HOME": cache_root / "torch",
        "TRITON_CACHE_DIR": cache_root / "triton",
        "FLASHINFER_WORKSPACE_BASE": cache_root / "flashinfer",
    }
    for key, path in defaults.items():
        os.environ.setdefault(key, str(path))
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)

    hf_home = Path(os.environ["HF_HOME"])
    os.environ.setdefault("HF_HUB_CACHE", str(hf_home / "hub"))
    os.environ.setdefault("HF_MODULES_CACHE", str(hf_home / "modules"))
    flashinfer_base = Path(os.environ["FLASHINFER_WORKSPACE_BASE"])
    os.environ.setdefault("FLASHINFER_CUBIN_DIR", str(flashinfer_base / ".cache" / "flashinfer" / "cubins"))
    Path(os.environ["HF_HUB_CACHE"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["HF_MODULES_CACHE"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["FLASHINFER_CUBIN_DIR"]).mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay collected SGLang requests in hisim using actual batch latencies.")
    parser.add_argument("--actual-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--hisim-root", default="/workspace/hisim_align/tair-kvcache/hisim")
    parser.add_argument("--sglang-root", default="/workspace/hisim_align/sglang")
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--ep-size", type=int, default=1)
    parser.add_argument("--dp-size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--load-format", default="dummy")
    parser.add_argument("--backend-version", default="0.5.9")
    parser.add_argument("--sim-accelerator-name", default="NVIDIA H100 PCIe")
    parser.add_argument(
        "--predictor-source",
        choices=["trace_replay", "aiconfigurator"],
        default="trace_replay",
        help="Use collected batch durations for the standard replay, or native AIC timing prediction.",
    )
    parser.add_argument("--aic-device-name", default="h100_pcie")
    parser.add_argument("--aic-database-mode", default="HYBRID")
    parser.add_argument("--aic-database-path", default=None)
    parser.add_argument("--aic-workload-distribution", default="balanced")
    parser.add_argument(
        "--aic-strict-workload-distribution",
        action="store_true",
        help="Require the requested MoE distribution and shape; never fall back.",
    )
    parser.add_argument("--aic-moe-backend", default=None)
    parser.add_argument("--aic-prefill-scale-factor", type=float, default=1.0)
    parser.add_argument("--aic-decode-scale-factor", type=float, default=1.0)
    parser.add_argument("--hbm-capacity-gb", type=int, default=80)
    parser.add_argument("--hbm-bandwidth-gb", type=int, default=3350)
    parser.add_argument("--max-total-tokens", type=int, default=1024)
    parser.add_argument("--mem-fraction-static", type=float, default=0.70)
    parser.add_argument("--chunked-prefill-size", type=int, default=128)
    parser.add_argument("--fallback-latency-s", type=float, default=0.001)
    parser.add_argument(
        "--with-queue-start",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Replay actual queue_start timestamps by default so offline scheduling sees the same queue release times.",
    )
    parser.add_argument(
        "--no-clock-project-arrival",
        action="store_true",
        help="Disable timeline clock projection for request arrival times (essential for Poisson serving/RPS modes).",
    )
    parser.add_argument(
        "--offline-event-replay",
        action="store_true",
        help="Write minimal HiSim-shaped replay files from collected actual events without launching SGLang Engine.",
    )
    parser.add_argument(
        "--replay-output-length-source",
        choices=["requested", "actual"],
        default="requested",
        help="Use requested max_new_tokens by default. Use actual only to diagnose early-stop/dummy-output drift.",
    )
    parser.add_argument(
        "--replay-duration-source",
        choices=[
            "actual",
            "torch_profile_gpu_busy_span",
            "torch_profile_gpu_kernel_total",
        ],
        default="actual",
        help=(
            "Choose the batch service time source for HiSim replay. 'actual' keeps "
            "the collected actual batch duration chain. torch_profile_* uses the "
            "excluded same-shape profiler probe if available."
        ),
    )
    return parser.parse_args()


def ensure_paths(args: argparse.Namespace) -> None:
    for path in (Path(args.hisim_root) / "src", Path(args.sglang_root) / "python", Path(__file__).resolve().parent):
        s = str(path)
        if s not in sys.path:
            sys.path.insert(0, s)


def print_stdout_summary(out_dir: Path, metrics: dict[str, object]) -> None:
    payload = {
        "schema": "hisim_sglang_stdout_summary.v1",
        "source": "hisim_replay",
        "out_dir": str(out_dir),
        "metrics": metrics,
    }
    print("\n" + STDOUT_SUMMARY_PREFIX + json.dumps(payload, ensure_ascii=False, sort_keys=True))


def actual_overlap_enabled(actual_events: list[dict]) -> bool:
    for row in actual_events:
        if row.get("event") == "collect_config":
            return not bool(row.get("disable_overlap_schedule", True))
    return False


def request_rids(rows: list[dict]) -> set[str]:
    return {
        str(row.get("rid"))
        for row in rows
        if row.get("rid") is not None
    }


def event_rid_list(row: dict) -> list[str]:
    if row.get("rid") is not None:
        return [str(row.get("rid"))]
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


def is_primary_rank(row: dict) -> bool:
    rank = row.get("rank") or {}
    return (
        int(rank.get("tp", 0) or 0) == 0
        and int(rank.get("dp", 0) or 0) == 0
        and int(rank.get("pp", 0) or 0) == 0
    )


def row_matches_rids(row: dict, include_rids: set[str] | None) -> bool:
    if include_rids is None:
        return True
    return any(rid in include_rids for rid in event_rid_list(row))


def write_sim_config(args: argparse.Namespace, out_dir: Path) -> Path:
    predictor_config = {
        "name": "aiconfigurator",
        "device_name": args.aic_device_name,
        "model_path": args.model_path,
        "database_mode": args.aic_database_mode,
        "prefill_scale_factor": args.aic_prefill_scale_factor,
        "decode_scale_factor": args.aic_decode_scale_factor,
        "workload_distribution": args.aic_workload_distribution,
        "strict_workload_distribution": args.aic_strict_workload_distribution,
        "ignore_oom_sign": True,
    }
    if args.aic_database_path:
        predictor_config["database_path"] = args.aic_database_path
    if args.aic_moe_backend:
        predictor_config["moe_backend"] = args.aic_moe_backend
    config = {
        "platform": {
            "accelerator": {"name": args.sim_accelerator_name},
            "disk_read_bandwidth_gb": 8,
            "disk_write_bandwidth_gb": 8,
            "memory_read_bandwidth_gb": 64,
            "memory_write_bandwidth_gb": 64,
            "num_device_per_node": 8,
        },
        "predictor": predictor_config,
        "scheduler": {
            "tp_size": args.tp_size,
            "ep_size": args.ep_size,
            "dp_size": args.dp_size,
            "backend_name": "sglang",
            "backend_version": args.backend_version,
        },
    }
    path = out_dir / "hisim_config.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    return path


def write_offline_event_replay(
    actual_events: list[dict],
    actual_requests: list[dict],
    out_dir: Path,
    fallback_latency_s: float,
    duration_overrides_by_index: list[dict] | None = None,
    include_rids: set[str] | None = None,
) -> dict:
    batches = actual_forward_batches(actual_events, include_rids=include_rids)
    iteration_rows = []
    cursor = 0.0
    for index, row in enumerate(batches):
        row = apply_replay_duration_override(
            row,
            index,
            duration_overrides_by_index,
        )
        forward_latency, forward_latency_source = replay_forward_duration_s(
            row, fallback_latency_s
        )
        request_info = row.get("request_info") or []
        iteration_rows.append(
            {
                "batch_index": index,
                "iteration": index,
                "rank": row.get("rank") or {"tp": 0, "dp": 0, "pp": 0, "ep": 0},
                "mode": row.get("mode"),
                "rid_list": event_rid_list(row),
                "request_info": request_info,
                "requests": request_info,
                "forward_latency": forward_latency,
                "forward_latency_source": forward_latency_source,
                "replay_duration_override": row.get("replay_duration_override"),
                "host_forward_latency": row.get("host_duration_s", row.get("duration_s")),
                "cuda_forward_latency": row.get("duration_cuda_s"),
                "l2_load_latency": 0.0,
                "l2_backup_latency": 0.0,
                "start_time": cursor,
                "end_time": cursor + forward_latency,
                "source_batch_id": row.get("batch_id"),
            }
        )
        event_log.write_event(
            "offline_iteration_replayed",
            phase="instant",
            iteration=index,
            request_info=request_info,
            duration_s=forward_latency,
            duration_source=forward_latency_source,
            source_batch_id=row.get("batch_id"),
        )
        cursor += forward_latency

    request_rows = []
    for row in actual_requests:
        request_rows.append(
            {
                "rid": row.get("rid"),
                "input_length": row.get("input_length"),
                "output_length": row.get("requested_output_length", row.get("output_length")),
                "actual_output_length": row.get("actual_output_length"),
                "created_time": row.get("timestamp"),
                "queue_start": row.get("queue_start"),
                "queue_end": row.get("queue_end"),
                "finish_time": row.get("finish_time"),
            }
        )

    event_log.dump_jsonl(out_dir / "iteration.jsonl", iteration_rows)
    event_log.dump_jsonl(out_dir / "request.jsonl", request_rows)
    metrics = {
        "offline_event_replay": True,
        "iteration_count": len(iteration_rows),
        "request_count": len(request_rows),
        "total_forward_latency_s": sum(float(row["forward_latency"]) for row in iteration_rows),
    }
    event_log.write_summary("replay_metrics.json", metrics)
    event_log.write_event("offline_event_replay_done", phase="instant", metrics=metrics)
    return metrics


@dataclass
class ReplayRequest:
    token_ids: list[int]
    input_length: int
    output_length: int
    custom_params: dict
    rid: str | None = None
    prompt: str | None = None


class ForwardOnlyClock:
    def __init__(
        self,
        actual_events: list[dict],
        base_ts: float,
        fallback_latency_s: float,
        duration_overrides_by_index: list[dict] | None = None,
        include_rids: set[str] | None = None,
    ) -> None:
        self.base_ts = base_ts
        self.points: list[tuple[float, float]] = []
        cursor = 0.0
        for index, row in enumerate(actual_forward_batches(actual_events, include_rids=include_rids)):
            row = apply_replay_duration_override(
                row,
                index,
                duration_overrides_by_index,
            )
            start = float(row.get("start_ts") or row.get("ts") or 0.0) - base_ts
            end = float(row.get("end_ts") or row.get("ts") or 0.0) - base_ts
            duration, _ = replay_forward_duration_s(row, fallback_latency_s)
            self.points.append((start, cursor))
            cursor += duration
            self.points.append((end, cursor))
        self.total_forward_s = cursor

    def project(self, ts: float) -> float:
        rel = ts - self.base_ts
        if rel <= 0 or not self.points:
            return max(rel, 0.0)
        previous_actual = 0.0
        previous_replay = 0.0
        for actual, replay in self.points:
            if rel < actual:
                return previous_replay
            previous_actual = actual
            previous_replay = replay
        return previous_replay + max(rel - previous_actual, 0.0)


def _relative_or_projected_ts(
    ts: float,
    base_ts: float,
    clock: ForwardOnlyClock | None,
) -> float:
    if clock is not None:
        return clock.project(ts)
    return max(ts - base_ts, 0.0)


def build_overlap_scheduler_clock_points(
    actual_events: list[dict],
    base_ts: float,
    clock: ForwardOnlyClock | None,
    include_rids: set[str] | None = None,
) -> tuple[list[dict], str]:
    selected_rows = [
        row
        for row in actual_events
        if row.get("event") == "batch_selected"
        and is_primary_rank(row)
        and row_matches_rids(row, include_rids)
        and row.get("ts") is not None
    ]
    selected_rows.sort(key=lambda row: float(row.get("ts") or 0.0))

    recv_rows = [
        row
        for row in actual_events
        if row.get("event") == "request_recv"
        and is_primary_rank(row)
        and row_matches_rids(row, include_rids)
        and row.get("ts") is not None
    ]
    recv_rows.sort(key=lambda row: float(row.get("ts") or 0.0))

    points = []
    if selected_rows and recv_rows:
        recv_index = 0
        current_recv_ts = None
        for batch_index, selected in enumerate(selected_rows):
            selected_ts = float(selected.get("ts") or 0.0)
            while (
                recv_index < len(recv_rows)
                and float(recv_rows[recv_index].get("ts") or 0.0)
                <= selected_ts + 1e-9
            ):
                current_recv_ts = float(recv_rows[recv_index].get("ts") or 0.0)
                recv_index += 1
            raw_ts = current_recv_ts if current_recv_ts is not None else selected_ts
            points.append(
                {
                    "batch_index": batch_index,
                    "cpu_time_s": _relative_or_projected_ts(raw_ts, base_ts, clock),
                    "raw_ts": raw_ts,
                }
            )
        return points, "request_recv_sampled_by_batch_selected"

    if selected_rows:
        for batch_index, row in enumerate(selected_rows):
            raw_ts = float(row.get("ts") or 0.0)
            points.append(
                {
                    "batch_index": batch_index,
                    "cpu_time_s": _relative_or_projected_ts(raw_ts, base_ts, clock),
                    "raw_ts": raw_ts,
                }
            )
        return points, "batch_selected"

    for batch_index, row in enumerate(
        actual_forward_batches(actual_events, include_rids=include_rids)
    ):
        raw_ts = float(row.get("start_ts") or row.get("ts") or 0.0)
        points.append(
            {
                "batch_index": batch_index,
                "cpu_time_s": _relative_or_projected_ts(raw_ts, base_ts, clock),
                "raw_ts": raw_ts,
            }
        )
    return points, "batch_forward_start"


def write_overlap_scheduler_clock(
    out_dir: Path,
    actual_events: list[dict],
    base_ts: float,
    clock: ForwardOnlyClock | None,
    include_rids: set[str] | None = None,
) -> tuple[Path, list[dict], str]:
    points, source = build_overlap_scheduler_clock_points(
        actual_events,
        base_ts=base_ts,
        clock=clock,
        include_rids=include_rids,
    )
    path = out_dir / "overlap_scheduler_clock.json"
    payload = {
        "schema": "hisim_overlap_scheduler_clock.v1",
        "source": source,
        "time_domain": "projected_forward_time" if clock is not None else "raw_relative_time",
        "base_ts": base_ts,
        "points": points,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path, points, source


def build_request_cpu_visible_times(
    actual_events: list[dict],
    base_ts: float,
    clock: ForwardOnlyClock | None,
    include_rids: set[str] | None = None,
) -> dict[str, float]:
    visible_times: dict[str, float] = {}
    for row in actual_events:
        if row.get("event") != "request_recv":
            continue
        if not is_primary_rank(row):
            continue
        if not row_matches_rids(row, include_rids):
            continue
        rid = row.get("rid")
        if rid is None or row.get("ts") is None:
            continue
        raw_ts = float(row.get("ts") or 0.0)
        visible_time = _relative_or_projected_ts(raw_ts, base_ts, clock)
        key = str(rid)
        if key not in visible_times or visible_time < visible_times[key]:
            visible_times[key] = visible_time
    return visible_times


def load_torch_profile_duration_overrides(
    actual_dir: Path,
    source: str,
) -> list[dict] | None:
    if source == "actual":
        return None
    summary_path = actual_dir / "torch_profile_batch_summary.json"
    if not summary_path.exists():
        summary_path = actual_dir.parent / "compare_semantic_two_axis" / "torch_profile_batch_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        rows = summary.get("batches") or []
    else:
        from compare_traces import (
            actual_trace_base_s,
            build_torch_profile_batch_summary,
            normalize_actual_batches,
        )

        actual_events = event_log.load_jsonl(actual_dir / "events.jsonl")
        actual_batches = normalize_actual_batches(actual_dir)
        actual_base_s = actual_trace_base_s(actual_batches, actual_events)
        rows = build_torch_profile_batch_summary(
            actual_dir,
            actual_events,
            actual_base_s,
            actual_batches,
        )
        if not rows:
            return None
    field = {
        "torch_profile_gpu_busy_span": "gpu_busy_span_s",
        "torch_profile_gpu_kernel_total": "gpu_kernel_total_s",
    }[source]
    overrides = []
    for index, row in enumerate(rows):
        duration_s = row.get(field)
        if duration_s is None:
            overrides.append({})
            continue
        overrides.append(
            {
                "index": index,
                "duration_s": float(duration_s or 0.0),
                "duration_source": source,
                "profile_trace_file": row.get("profile_trace_file"),
                "profile_batch_order": row.get("profile_batch_order"),
                "profile_probe_rid_list": row.get("profile_probe_rid_list") or row.get("rid_list"),
                "gpu_kernel_count": row.get("gpu_kernel_count"),
                "gpu_stream_count": row.get("gpu_stream_count"),
                "gpu_busy_span_s": row.get("gpu_busy_span_s"),
                "gpu_kernel_total_s": row.get("gpu_kernel_total_s"),
            }
        )
    return overrides


class JsonlReplayDataset:
    def __init__(
        self,
        path: Path,
        with_queue_start: bool = False,
        output_length_source: str = "requested",
        clock: ForwardOnlyClock | None = None,
        request_cpu_visible_times: dict[str, float] | None = None,
    ):
        rows = event_log.load_jsonl(path)
        if not rows:
            raise ValueError(f"No replay requests found in {path}")
        time_field = "created_time" if "created_time" in rows[0] else "timestamp"
        min_created = min(float(row.get(time_field, 0.0) or 0.0) for row in rows)
        self.requests = []
        for row in rows:
            raw_created = float(row.get(time_field, 0.0) or 0.0)
            created_time = (
                clock.project(raw_created)
                if clock is not None
                else raw_created - min_created
            )
            custom_params = {"created_time": created_time}
            rid = row.get("rid")
            if rid is not None and request_cpu_visible_times is not None:
                cpu_visible_time = request_cpu_visible_times.get(str(rid))
                if cpu_visible_time is not None:
                    custom_params["cpu_visible_time"] = max(
                        float(cpu_visible_time),
                        created_time,
                    )
            if with_queue_start and row.get("queue_start"):
                raw_queue_start = float(row["queue_start"])
                custom_params["queue_start"] = (
                    clock.project(raw_queue_start)
                    if clock is not None
                    else raw_queue_start - min_created
                )
            input_ids = list(row["input_ids"])
            requested_output_length = int(
                row.get("requested_output_length", row.get("output_length", 0)) or 0
            )
            actual_output_length = int(
                row.get("actual_output_length", len(row.get("output_ids", []))) or 0
            )
            output_length = requested_output_length
            if output_length_source == "actual" and actual_output_length > 0:
                output_length = actual_output_length
            self.requests.append(
                ReplayRequest(
                    token_ids=input_ids,
                    input_length=len(input_ids),
                    output_length=output_length,
                    custom_params=custom_params,
                    rid=rid,
                )
            )

    def __len__(self) -> int:
        return len(self.requests)

    def __iter__(self):
        return iter(self.requests)


def main() -> None:
    ensure_runtime_cache_env()
    args = parse_args()
    ensure_paths(args)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    os.environ["HISIM_OUTPUT_DIR"] = str(out_dir)
    os.environ["HISIM_SIMULATION_MODE"] = "OFFLINE"
    os.environ["HISIM_NUM_WARMUP"] = "0"
    os.environ["HISIM_SGLANG_CMP_OUT_DIR"] = str(out_dir)
    os.environ["HISIM_SGLANG_CMP_SOURCE"] = "hisim_replay"
    os.environ["FLASHINFER_DISABLE_VERSION_CHECK"] = os.getenv("FLASHINFER_DISABLE_VERSION_CHECK", "1")
    event_log.configure(out_dir, source="hisim_replay")

    sim_config = write_sim_config(args, out_dir)
    os.environ["HISIM_CONFIG_PATH"] = str(sim_config)

    actual_events = event_log.load_jsonl(Path(args.actual_dir) / "events.jsonl")
    requests_path = Path(args.actual_dir) / "requests.jsonl"
    if not requests_path.exists():
        raise FileNotFoundError(f"Missing actual requests dataset: {requests_path}")
    actual_request_rows = event_log.load_jsonl(requests_path)
    official_rids = request_rids(actual_request_rows)

    duration_overrides_by_index = load_torch_profile_duration_overrides(
        Path(args.actual_dir),
        args.replay_duration_source,
    )
    event_log.write_event(
        "hisim_replay_duration_source",
        phase="instant",
        requested_source=args.replay_duration_source,
        predictor_source=args.predictor_source,
        override_count=0 if duration_overrides_by_index is None else len(duration_overrides_by_index),
        effective_source=(
            "actual"
            if duration_overrides_by_index is None
            else args.replay_duration_source
        ),
    )
    event_log.write_event(
        "hisim_replay_official_request_filter",
        phase="instant",
        official_request_count=len(actual_request_rows),
        official_request_rid_count=len(official_rids),
    )

    if args.offline_event_replay:
        metrics = write_offline_event_replay(
            actual_events,
            actual_request_rows,
            out_dir,
            args.fallback_latency_s,
            duration_overrides_by_index,
            include_rids=official_rids,
        )
        print_stdout_summary(out_dir, metrics or {})
        print(json.dumps({"out_dir": str(out_dir), "metrics": metrics}, ensure_ascii=False, indent=2, sort_keys=True))
        return

    install_h100_accelerator(
        name=args.sim_accelerator_name,
        hbm_capacity_gb=args.hbm_capacity_gb,
        hbm_bandwidth_gb=args.hbm_bandwidth_gb,
    )

    replay_batches = actual_forward_batches(actual_events, include_rids=official_rids)
    has_cuda_event_durations = any(
        row.get("duration_cuda_s") is not None or row.get("duration_cuda_ms") is not None
        for row in replay_batches
    )

    host_overhead_s = 0.0
    client_metrics_path = Path(args.actual_dir) / "client_metrics.jsonl"
    if has_cuda_event_durations:
        print("[hisim] Skipping Host CPU/API overhead because CUDA event batch durations are available.")
    elif client_metrics_path.exists():
        try:
            text = client_metrics_path.read_text(encoding="utf-8")
            lines = [l.strip() for l in text.splitlines() if l.strip()]
            for line in lines:
                try:
                    metrics = json.loads(line)
                    mean_tpot_ms = metrics.get("mean_tpot_ms")
                    if mean_tpot_ms is not None:
                        host_overhead_s = max(0.0, (mean_tpot_ms / 1000.0) - 0.001)
                        print(f"[hisim] Calculated Host CPU/API overhead: {host_overhead_s:.4f}s per decode token step")
                        break
                except Exception:
                    continue
        except Exception as e:
            print(f"[hisim] Warning failed to parse client_metrics.jsonl for Host overhead: {e}")
    event_log.write_event(
        "hisim_replay_host_overhead_config",
        phase="instant",
        host_overhead_s=host_overhead_s,
        skipped_for_cuda_event_durations=has_cuda_event_durations,
        client_metrics_path=str(client_metrics_path),
    )

    if args.predictor_source == "trace_replay":
        patch_hisim_predictor(
            actual_events,
            fallback_s=args.fallback_latency_s,
            duration_overrides_by_index=duration_overrides_by_index,
            host_overhead_s=host_overhead_s,
            include_rids=official_rids,
        )
    else:
        os.environ.pop("HISIM_TRACE_REPLAY_BATCHES_PATH", None)
        os.environ.pop("HISIM_TRACE_REPLAY_FALLBACK_S", None)
        os.environ.pop("HISIM_TRACE_REPLAY_HOST_OVERHEAD_S", None)
        event_log.write_event(
            "hisim_aic_predictor_config",
            phase="instant",
            device_name=args.aic_device_name,
            backend_version=args.backend_version,
            database_mode=args.aic_database_mode,
            database_path=args.aic_database_path,
            workload_distribution=args.aic_workload_distribution,
            strict_workload_distribution=args.aic_strict_workload_distribution,
            moe_backend=args.aic_moe_backend,
            prefill_scale_factor=args.aic_prefill_scale_factor,
            decode_scale_factor=args.aic_decode_scale_factor,
            deepgemm_disabled=os.environ.get("SGLANG_ENABLE_JIT_DEEPGEMM") == "0",
        )
    event_log.write_event(
        "hisim_replay_predictor_source",
        phase="instant",
        predictor_source=args.predictor_source,
    )
    patch_hisim_mock_allocators()
    replay_enable_overlap = actual_overlap_enabled(actual_events)
    os.environ["HISIM_SGLANG_REPLAY_ENABLE_OVERLAP"] = "1" if replay_enable_overlap else "0"
    os.environ.pop("HISIM_OVERLAP_SCHEDULER_CLOCK_PATH", None)
    event_log.write_event(
        "hisim_replay_overlap_config",
        phase="instant",
        replay_enable_overlap=replay_enable_overlap,
        source="actual_collect_config",
    )

    event_log.write_event("hisim_replay_imports_begin", phase="instant")
    from hisim.simulation.types import BenchmarkConfig
    from hisim.simulation.sglang.sglang_bench import SGLangBenchmarkRunner
    from sglang.srt.server_args import ServerArgs
    event_log.write_event("hisim_replay_imports_end", phase="instant")

    event_log.write_event("hisim_replay_server_args_begin", phase="instant")
    server_args = ServerArgs(
        model_path=args.model_path,
        load_format=args.load_format,
        trust_remote_code=True,
        device=args.device,
        tp_size=args.tp_size,
        mem_fraction_static=args.mem_fraction_static,
        max_total_tokens=args.max_total_tokens,
        chunked_prefill_size=args.chunked_prefill_size,
        disable_cuda_graph=True,
        disable_overlap_schedule=not replay_enable_overlap,
    )
    event_log.write_event("hisim_replay_server_args_end", phase="instant")
    time_field = "created_time" if "created_time" in actual_request_rows[0] else "timestamp"
    min_created = min(float(row.get(time_field, 0.0) or 0.0) for row in actual_request_rows)
    replay_clock = ForwardOnlyClock(
        actual_events,
        base_ts=min_created,
        fallback_latency_s=args.fallback_latency_s,
        duration_overrides_by_index=duration_overrides_by_index,
        include_rids=official_rids,
    )
    event_log.write_event(
        "hisim_replay_forward_only_clock",
        phase="instant",
        total_forward_s=replay_clock.total_forward_s,
        point_count=len(replay_clock.points),
    )
    scheduler_clock_path = None
    scheduler_clock_points = []
    scheduler_clock_source = None
    request_cpu_visible_times: dict[str, float] | None = None
    if replay_enable_overlap:
        scheduler_projection_clock = None if args.no_clock_project_arrival else replay_clock
        (
            scheduler_clock_path,
            scheduler_clock_points,
            scheduler_clock_source,
        ) = write_overlap_scheduler_clock(
            out_dir,
            actual_events,
            base_ts=min_created,
            clock=scheduler_projection_clock,
            include_rids=official_rids,
        )
        request_cpu_visible_times = build_request_cpu_visible_times(
            actual_events,
            base_ts=min_created,
            clock=scheduler_projection_clock,
            include_rids=official_rids,
        )
        if scheduler_clock_points:
            os.environ["HISIM_OVERLAP_SCHEDULER_CLOCK_PATH"] = str(scheduler_clock_path)
    event_log.write_event(
        "hisim_replay_overlap_scheduler_clock_config",
        phase="instant",
        enabled=bool(replay_enable_overlap and scheduler_clock_points),
        path=str(scheduler_clock_path) if scheduler_clock_path is not None else None,
        point_count=len(scheduler_clock_points),
        source=scheduler_clock_source,
        time_domain=(
            "raw_relative_time"
            if args.no_clock_project_arrival
            else "projected_forward_time"
        ),
    )
    event_log.write_event(
        "hisim_replay_overlap_request_visibility_config",
        phase="instant",
        enabled=bool(replay_enable_overlap and request_cpu_visible_times),
        point_count=0 if request_cpu_visible_times is None else len(request_cpu_visible_times),
        source="request_recv" if request_cpu_visible_times else None,
        time_domain=(
            "raw_relative_time"
            if args.no_clock_project_arrival
            else "projected_forward_time"
        ),
    )
    dataset = JsonlReplayDataset(
        requests_path,
        with_queue_start=args.with_queue_start,
        output_length_source=args.replay_output_length_source,
        clock=None if args.no_clock_project_arrival else replay_clock,
        request_cpu_visible_times=request_cpu_visible_times,
    )
    event_log.write_event("hisim_replay_runner_init_begin", phase="instant")
    runner = SGLangBenchmarkRunner(server_args=server_args)
    event_log.write_event("hisim_replay_runner_init_end", phase="instant")
    try:
        event_log.write_event("hisim_replay_benchmark_begin", phase="instant")
        metrics = runner.benchmark(
            BenchmarkConfig(with_queue_start=args.with_queue_start),
            dataset=dataset,
        )
        event_log.write_event("hisim_replay_benchmark_end", phase="instant")
        event_log.write_summary("replay_metrics.json", metrics or {})
        event_log.write_event("hisim_replay_done", phase="instant", metrics=metrics)
    finally:
        runner.shutdown()

    print_stdout_summary(out_dir, metrics or {})
    print(json.dumps({"out_dir": str(out_dir), "metrics": metrics}, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
