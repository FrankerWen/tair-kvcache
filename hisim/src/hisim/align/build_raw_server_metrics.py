#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path


METRIC_KEYS = [
    "mean_ttft_ms",
    "mean_tpot_ms",
    "mean_itl_ms",
    "mean_e2e_latency_ms",
    "input_throughput",
]


def latest_jsonl(path: Path) -> dict | None:
    latest = None
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row, dict):
                latest = row
    return latest


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct / 100.0
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    weight = rank - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def std(values: list[float]) -> float | None:
    avg = mean(values)
    if avg is None:
        return None
    return math.sqrt(sum((v - avg) ** 2 for v in values) / len(values))


def metric_mape(baseline, prediction) -> float | None:
    if not is_number(baseline) or not is_number(prediction):
        return None
    base = float(baseline)
    if base == 0.0:
        return 0.0 if float(prediction) == 0.0 else None
    return abs(float(prediction) - base) / abs(base) * 100.0


def request_meta_rows(raw_metrics: dict) -> list[dict]:
    rows = []
    for item in raw_metrics.get("per_request_metrics") or []:
        if not isinstance(item, dict):
            continue
        meta = item.get("meta_info")
        if isinstance(meta, dict) and meta.get("success", True):
            rows.append(meta)
    return rows


def reconstruct_raw_server_metrics(raw_metrics: dict, *, source_jsonl: Path) -> dict:
    metas = request_meta_rows(raw_metrics)
    starts: list[float] = []
    ends: list[float] = []
    ttfts: list[float] = []
    tpots: list[float] = []
    e2es: list[float] = []
    total_input = 0
    total_output = 0
    rids = []

    for meta in metas:
        start = meta.get("request_start_ts")
        first = meta.get("first_token_ts")
        end = meta.get("response_sent_to_client_ts", meta.get("last_token_ts"))
        e2e = meta.get("e2e_latency")
        ttft = meta.get("first_token_latency")
        output_len = int(meta.get("output_count", meta.get("completion_tokens", 0)) or 0)

        if not is_number(start):
            continue
        if not is_number(end) and is_number(e2e):
            end = float(start) + float(e2e)
        if not is_number(end):
            continue

        if not is_number(ttft) and is_number(first):
            ttft = float(first) - float(start)
        if not is_number(e2e):
            e2e = float(end) - float(start)

        tpot = meta.get("tpot_s")
        if not is_number(tpot) and output_len > 1 and is_number(e2e) and is_number(ttft):
            tpot = max(0.0, float(e2e) - float(ttft)) / (output_len - 1)

        starts.append(float(start))
        ends.append(float(end))
        if is_number(ttft):
            ttfts.append(float(ttft))
        if is_number(tpot):
            tpots.append(float(tpot))
        if is_number(e2e):
            e2es.append(float(e2e))
        total_input += int(meta.get("prompt_tokens", 0) or 0)
        total_output += output_len
        if meta.get("id") is not None:
            rids.append(str(meta.get("id")))

    duration = max(ends) - min(starts) if starts and ends else None
    completed = len(starts)
    # Raw SGLang server meta only exposes per-request TPOT, not every token's ITL.
    itls = list(tpots)

    def ms_stats(prefix: str, values: list[float], out: dict) -> None:
        out[f"mean_{prefix}_ms"] = None if mean(values) is None else mean(values) * 1000.0
        out[f"median_{prefix}_ms"] = None if percentile(values, 50) is None else percentile(values, 50) * 1000.0
        out[f"std_{prefix}_ms"] = None if std(values) is None else std(values) * 1000.0
        out[f"p90_{prefix}_ms"] = None if percentile(values, 90) is None else percentile(values, 90) * 1000.0
        out[f"p95_{prefix}_ms"] = None if percentile(values, 95) is None else percentile(values, 95) * 1000.0
        out[f"p99_{prefix}_ms"] = None if percentile(values, 99) is None else percentile(values, 99) * 1000.0

    metrics = {
        "schema": "hisim_raw_client_meta_metrics.v1",
        "time_domain": "raw_sglang_client_stream_meta_info",
        "metric_source": "raw_sglang.client_metrics.per_request_metrics.meta_info",
        "source_jsonl": str(source_jsonl),
        "duration": duration,
        "duration_source": "max(client response_sent_to_client_ts)-min(client request_start_ts)",
        "completed": completed,
        "num_requests": completed,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "request_throughput": None if not duration else completed / duration,
        "input_throughput": None if not duration else total_input / duration,
        "output_throughput": None if not duration else total_output / duration,
        "total_throughput": None if not duration else (total_input + total_output) / duration,
        "mean_queue_ms": None,
        "itl_source": "tpot_s_per_request_fallback",
        "rids": rids,
    }
    ms_stats("ttft", ttfts, metrics)
    ms_stats("tpot", tpots, metrics)
    ms_stats("itl", itls, metrics)
    metrics["max_itl_ms"] = None if not itls else max(itls) * 1000.0
    ms_stats("e2e_latency", e2es, metrics)
    return metrics


def build_compare_report(raw_server: dict, prediction: dict, *, run_root: Path, prediction_name: str) -> dict:
    metrics = {}
    values = []
    for key in METRIC_KEYS:
        base_value = raw_server.get(key)
        pred_value = prediction.get(key)
        mape = metric_mape(base_value, pred_value)
        if mape is not None:
            values.append(mape)
        metrics[key] = {
            "raw_client_meta": base_value,
            prediction_name: pred_value,
            "mape_percent": mape,
        }
    return {
        "schema": "hisim_raw_client_meta_compare.v1",
        "baseline": "raw_client_meta",
        "prediction": prediction_name,
        "baseline_time_domain": raw_server.get("time_domain"),
        "prediction_time_domain": prediction.get("time_domain", "bench_serving_simulation"),
        "mean_mape_percent": sum(values) / len(values) if values else None,
        "metrics": metrics,
        "artifacts": {
            "raw_client_meta_metrics": str(run_root / "raw_sglang" / "server_metrics.json"),
            f"{prediction_name}_metrics_jsonl": str(
                run_root / "acc_bench" / prediction_name / "bench_metrics.jsonl"
            ),
        },
    }


def point_dirs(compare_root: Path, scenario: str | None, point: int | None) -> list[Path]:
    pattern = "sweep_*_rps_point_*"
    dirs = []
    for path in sorted(compare_root.glob(pattern)):
        match = re.fullmatch(r"sweep_([a-d])_rps_point_(\d+)", path.name)
        if not match:
            continue
        if scenario and match.group(1) != scenario:
            continue
        if point is not None and int(match.group(2)) != point:
            continue
        dirs.append(path)
    return dirs


def process_point(run_root: Path, *, compare_aic: bool) -> bool:
    raw_path = run_root / "raw_sglang" / "client_metrics.jsonl"
    raw_metrics = latest_jsonl(raw_path)
    if not raw_metrics:
        print(f"[raw-server] skip {run_root.name}: missing raw metrics")
        return False

    server_metrics = reconstruct_raw_server_metrics(raw_metrics, source_jsonl=raw_path)
    out_json = run_root / "raw_sglang" / "server_metrics.json"
    out_jsonl = run_root / "raw_sglang" / "server_metrics.jsonl"
    write_json(out_json, server_metrics)
    out_jsonl.write_text(json.dumps(server_metrics, sort_keys=True) + "\n", encoding="utf-8")

    msg = (
        f"[raw-client-meta] wrote {run_root.name}: "
        f"completed={server_metrics.get('completed')} "
        f"ttft={server_metrics.get('mean_ttft_ms'):.3f}ms "
        f"tpot={server_metrics.get('mean_tpot_ms'):.3f}ms "
        f"e2e={server_metrics.get('mean_e2e_latency_ms'):.3f}ms"
    )

    if compare_aic:
        pred_path = run_root / "acc_bench" / "hisim_aic" / "bench_metrics.jsonl"
        pred = latest_jsonl(pred_path)
        if pred:
            report = build_compare_report(server_metrics, pred, run_root=run_root, prediction_name="hisim_aic")
            write_json(run_root / "acc_bench" / "compare" / "raw_server_hisim_aic_mape.json", report)
            msg += f" raw_client_meta_vs_hisim_aic_mape={report.get('mean_mape_percent'):.3f}%"
    print(msg)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Re-aggregate raw SGLang client streaming meta_info metrics for RPS diagnostics."
    )
    parser.add_argument("--compare-root", type=Path, required=True)
    parser.add_argument("--scenario", choices=["a", "b", "c", "d"], default=None)
    parser.add_argument("--point", type=int, default=None)
    parser.add_argument("--no-compare-aic", action="store_true")
    args = parser.parse_args()

    runs = point_dirs(args.compare_root, args.scenario, args.point)
    if not runs:
        print(f"[raw-client-meta] no RPS point dirs found under {args.compare_root}")
        return 1

    ok = 0
    for run_root in runs:
        if process_point(run_root, compare_aic=not args.no_compare_aic):
            ok += 1
    print(f"[raw-client-meta] processed {ok}/{len(runs)} RPS points")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
