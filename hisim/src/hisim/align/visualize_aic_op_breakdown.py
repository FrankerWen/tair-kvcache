#!/usr/bin/env python3
"""Build AIC-vs-SGLang per-op breakdown artifacts for an align run.

The AIC side is consumed from hisim_aic/aic_op_breakdown.jsonl, which is
captured during replay. The SGLang side is reconstructed from torch profile
CUDA kernel events using compare_traces.py's torch_profile_batch_summary.jsonl.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


FAMILY_ORDER = [
    "GEMM/linear",
    "MoE",
    "MLA/attention",
    "FP8 quant",
    "FP8 quant (unmodeled)",
    "FP8 quant (unattributed)",
    "Norm",
    "Activation",
    "Mem/elem",
    "Sampling/reduce",
    "Other",
]

STAGE_ORDER = ["prefill_sum", "decode_avg_per_token"]
FP8_ATTRIBUTABLE_FAMILIES = {"GEMM/linear", "MLA/attention", "MoE", "Activation"}
FP8_AIC_MODELED_FAMILIES = {"GEMM/linear", "MLA/attention"}

FAMILY_COLORS = {
    "GEMM/linear": "#4c78a8",
    "MoE": "#f58518",
    "MLA/attention": "#54a24b",
    "FP8 quant": "#e45756",
    "FP8 quant (unmodeled)": "#d62728",
    "FP8 quant (unattributed)": "#8c1d1d",
    "Norm": "#72b7b2",
    "Activation": "#b279a2",
    "Mem/elem": "#ff9da6",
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


def trace_kernel_events(trace_file: Path) -> list[dict[str, Any]]:
    trace = load_json_trace(trace_file)
    trace_events = trace.get("traceEvents") or []
    cpu_name_by_external_id: dict[str, str] = {}
    for event in trace_events:
        if not isinstance(event, dict):
            continue
        if str(event.get("cat", "")).lower() != "cpu_op":
            continue
        args = event.get("args")
        if not isinstance(args, dict):
            continue
        external_id = args.get("External id")
        if external_id is not None:
            cpu_name_by_external_id[str(external_id)] = str(event.get("name", ""))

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
        events.append(
            {
                "name": str(event.get("name", "")),
                "launch_cpu_name": cpu_name_by_external_id.get(str(external_id), ""),
                "stream": args.get("stream"),
                "ts_us": ts_us,
                "dur_us": dur_us,
                "mid_us": ts_us + dur_us / 2.0,
            }
        )
    return events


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


def same_stream(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_stream = left.get("stream")
    right_stream = right.get("stream")
    return left_stream is None or right_stream is None or left_stream == right_stream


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
    """Move only generation MLA-module output GEMMs into MLA.

    AIC models generation_downscale_gemm before generation_mla_module, so the
    generic FP8 GEMM before decode attention stays in GEMM/linear.
    """
    base_families = [
        sglang_kernel_family(event["name"], event.get("launch_cpu_name"))
        for event in events
    ]
    families = list(base_families)

    for core_idx, core_event in enumerate(events):
        if not is_sglang_mla_attention_core(core_event):
            continue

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
        family_dict = row.get("scaled_family_latency_ms") or row.get("family_latency_ms") or {}
        op_dict = row.get("scaled_op_latency_ms") or row.get("op_latency_ms") or {}
        if not isinstance(family_dict, dict) or not isinstance(op_dict, dict):
            continue
        weight = stage_decode_weight(row) if stage == "decode_avg_per_token" else 1
        batch_counts[stage] += 1
        stage_weights[stage] += weight
        for family, latency_ms in family_dict.items():
            stage_family_raw[stage][str(family)] += safe_float(latency_ms) * weight
        for op_name, latency_ms in op_dict.items():
            stage_op_raw[stage][str(op_name)] += safe_float(latency_ms) * weight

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
) -> dict[str, Any]:
    trace_cache: dict[Path, list[dict[str, Any]]] = {}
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
    stage_weights = {stage: 0 for stage in STAGE_ORDER}
    batch_counts = {stage: 0 for stage in STAGE_ORDER}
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
        start_us = row.get("gpu_start_profile_us")
        end_us = row.get("gpu_end_profile_us")
        if start_us is None or end_us is None:
            continue
        start_us = safe_float(start_us, default=-1.0)
        end_us = safe_float(end_us, default=-1.0)
        if start_us < 0.0 or end_us <= start_us:
            continue
        if trace_file not in trace_cache:
            trace_cache[trace_file] = trace_kernel_events(trace_file)

        weight = stage_decode_weight(row) if stage == "decode_avg_per_token" else 1
        batch_counts[stage] += 1
        stage_weights[stage] += weight
        batch_events = [
            event
            for event in trace_cache[trace_file]
            if start_us <= event["mid_us"] <= end_us
        ]
        families, base_families = assign_sglang_batch_families(batch_events, stage)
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
        family_kernel_ms = {
            family: {
                kernel_name: value / divisor
                for kernel_name, value in kernel_values.items()
            }
            for family, kernel_values in stage_family_kernel_raw[stage].items()
        }
        stages[stage] = {
            "family_ms": dict(sorted(family_ms.items())),
            "aic_aligned_family_ms": aic_aligned_sglang_family_ms(
                family_ms,
                fp8_attr_ms,
            ),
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
        }

    return {
        "profile_batch_count": len(profile_rows),
        "assigned_kernel_count": assigned_kernel_count,
        "trace_files": sorted(str(path) for path in trace_cache),
        "stages": stages,
    }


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
) -> dict[str, Any]:
    """Build prefill-only split views that help explain AIC/SGLang deltas."""
    trace_cache: dict[Path, list[dict[str, Any]]] = {}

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
        start_us = safe_float(row.get("gpu_start_profile_us"), default=-1.0)
        end_us = safe_float(row.get("gpu_end_profile_us"), default=-1.0)
        if start_us < 0.0 or end_us <= start_us:
            continue
        if trace_file not in trace_cache:
            trace_cache[trace_file] = trace_kernel_events(trace_file)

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

        batch_events = [
            event
            for event in trace_cache[trace_file]
            if start_us <= event["mid_us"] <= end_us
        ]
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
        for family, latency_ms in (
            (row.get("scaled_family_latency_ms") or {}).items()
        ):
            entry["family_ms"][str(family)] += safe_float(latency_ms)
        for op_name, latency_ms in ((row.get("scaled_op_latency_ms") or {}).items()):
            entry["op_ms"][str(op_name)] += safe_float(latency_ms)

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
) -> None:
    lines = [
        "# AIC vs SGLang Op Breakdown",
        "",
        "SGLang side groups only torch profile CUDA events with `cat=kernel`. "
        "DeepSeek MLA projection GEMMs, including generic CUTLASS and DeepGEMM "
        "FP8 kernels, are reclassified with stage-aware rules: prefill follows "
        "AIC `context_mla_block` boundaries, while decode keeps "
        "`generation_downscale_gemm` in `GEMM/linear` and only moves "
        "`generation_mla_module` output GEMMs into `MLA/attention`. "
        "The main comparison and plots use a conservative AIC-aligned SGLang "
        "view: raw SGLang FP8 quant kernels are preserved in diagnostics; only "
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
            label="SGLang (AIC-aligned)",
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
        labels = ["SGLang\nAIC-aligned", "AIC"]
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


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    actual_dir = Path(args.actual_dir).resolve()
    hisim_dir = Path(args.hisim_dir).resolve()
    compare_dir = Path(args.compare_dir).resolve()
    aic_rows = read_jsonl(hisim_dir / "aic_op_breakdown.jsonl")
    profile_rows = read_jsonl(compare_dir / "torch_profile_batch_summary.jsonl")

    aic = aggregate_aic(aic_rows)
    sglang = aggregate_sglang(profile_rows)
    prefill_diagnostics = aggregate_prefill_diagnostics(
        profile_rows=profile_rows,
        aic_rows=aic_rows,
    )
    return {
        "schema": "hisim_aic_sglang_op_breakdown.v3",
        "inputs": {
            "actual_dir": str(actual_dir),
            "hisim_dir": str(hisim_dir),
            "compare_dir": str(compare_dir),
            "aic_op_breakdown_jsonl": str(hisim_dir / "aic_op_breakdown.jsonl"),
            "torch_profile_batch_summary_jsonl": str(
                compare_dir / "torch_profile_batch_summary.jsonl"
            ),
        },
        "aic": aic,
        "sglang": sglang,
        "prefill_diagnostics": prefill_diagnostics,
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

    png_written = write_plot(png_path, payload)
    stacked_png_written = write_stacked_plot(stacked_png_path, payload)
    payload["outputs"] = {
        "json": str(json_path),
        "markdown": str(md_path),
        "png": str(png_path) if png_written else None,
        "stacked_png": str(stacked_png_path) if stacked_png_written else None,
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
    )
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    if png_written:
        print(f"Wrote {png_path}")
    if stacked_png_written:
        print(f"Wrote {stacked_png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
