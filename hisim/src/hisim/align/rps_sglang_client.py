#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import json
import math
import random
import threading
import time
from pathlib import Path
from typing import Any
from urllib import request

import actual_sglang_client
import raw_sglang_client


STDOUT_SUMMARY_PREFIX = "HISIM_SGLANG_STDOUT_SUMMARY "


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local RPS /generate client for alignment sweeps.")
    parser.add_argument("--source", choices=("actual", "raw"), required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--num-prompts", type=int, required=True)
    parser.add_argument("--request-rate", type=float, required=True)
    parser.add_argument("--input-len", type=int, required=True)
    parser.add_argument("--output-len", type=int, required=True)
    parser.add_argument("--random-range-ratio", type=float, default=1.0)
    parser.add_argument("--request-id-prefix", default="bench_serving")
    parser.add_argument("--token-base", type=int, default=1000)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--warmup-requests", type=int, default=0)
    stream_group = parser.add_mutually_exclusive_group()
    stream_group.add_argument("--stream", dest="stream", action="store_true", default=True)
    stream_group.add_argument("--no-stream", dest="stream", action="store_false")
    return parser.parse_args()


def mean_or_none(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def ms_or_none(value_s: float | None) -> float | None:
    return None if value_s is None else value_s * 1000.0


def dump_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def print_stdout_summary(source: str, out_dir: Path, metrics: dict[str, Any]) -> None:
    payload = {
        "schema": "hisim_sglang_stdout_summary.v1",
        "source": source,
        "out_dir": str(out_dir),
        "metrics": metrics,
    }
    print(STDOUT_SUMMARY_PREFIX + json.dumps(payload, ensure_ascii=False, sort_keys=True))


def token_fn(model_dir: Path, base: int):
    vocab_size = actual_sglang_client.load_vocab_size(model_dir)
    max_token_id = max(vocab_size - 1, 1)

    def token(offset: int) -> int:
        return 1 + ((base + offset) % max_token_id)

    return token


def varied_length(target: int, ratio: float, rng: random.Random) -> int:
    if ratio >= 1.0:
        return target
    low = max(1, int(target * max(0.0, ratio)))
    high = max(low, target)
    return rng.randint(low, high)


def make_payloads(args: argparse.Namespace) -> list[tuple[str, dict[str, Any], int, int]]:
    if args.num_prompts <= 0:
        raise SystemExit("--num-prompts must be > 0")
    if args.input_len <= 0:
        raise SystemExit("--input-len must be > 0")
    if args.output_len < 0:
        raise SystemExit("--output-len must be >= 0")

    rng = random.Random(0)
    token = token_fn(Path(args.model_dir), args.token_base)
    payloads = []
    for idx in range(args.num_prompts):
        input_len = varied_length(args.input_len, args.random_range_ratio, rng)
        output_len = varied_length(args.output_len, args.random_range_ratio, rng)
        token_offset = idx * max(input_len, 1) + 100_000
        input_ids = [token(token_offset + j) for j in range(input_len)]
        rid = f"{args.request_id_prefix}_{idx}"
        payloads.append(
            (
                rid,
                {
                    "input_ids": input_ids,
                    "rid": rid,
                    "sampling_params": {
                        "temperature": 0.0,
                        "max_new_tokens": output_len,
                        "ignore_eos": True,
                    },
                    "stream": bool(args.stream),
                },
                input_len,
                output_len,
            )
        )
    return payloads


def arrival_offsets(num_prompts: int, request_rate: float) -> list[float]:
    if math.isinf(request_rate):
        return [0.0 for _ in range(num_prompts)]
    if request_rate <= 0:
        raise SystemExit("--request-rate must be > 0 or inf")
    rng = random.Random(1)
    offsets = []
    current = 0.0
    for idx in range(num_prompts):
        if idx > 0:
            current += rng.expovariate(request_rate)
        offsets.append(current)
    return offsets


def flush_cache(args: argparse.Namespace, event_path: Path, source_name: str) -> None:
    url = f"http://{args.host}:{args.port}/flush_cache"
    start_ts = time.time()
    status_code = None
    response_text = ""
    try:
        req = request.Request(url, data=b"", method="POST")
        with request.urlopen(req, timeout=args.timeout) as resp:
            status_code = int(getattr(resp, "status", resp.getcode()))
            response_text = resp.read().decode("utf-8", errors="replace")
    finally:
        end_ts = time.time()
        dump_jsonl(
            event_path,
            [
                {
                    "schema": "hisim_sglang_compare.v1",
                    "source": source_name,
                    "event": "actual_client_flush_cache" if source_name == "sglang_actual" else "raw_flush_cache",
                    "phase": "duration",
                    "start_ts": start_ts,
                    "end_ts": end_ts,
                    "ts": end_ts,
                    "duration_s": end_ts - start_ts,
                    "endpoint": "/flush_cache",
                    "status_code": status_code,
                    "ok": status_code is not None and 200 <= status_code < 300,
                    "response_text": response_text,
                    "excluded_from_compare": True,
                }
            ],
        )


def response_meta_for_rid(response_payload: Any, rid: str) -> dict[str, Any]:
    for response_rid, _, item in actual_sglang_client.parse_response_items(response_payload, [rid]):
        if response_rid == rid:
            return item.get("meta_info") or {}
    return {}


def metric_for_result(
    *,
    args: argparse.Namespace,
    rid: str,
    input_len: int,
    output_len: int,
    result: dict[str, Any],
    start_ts: float,
    end_ts: float,
    source_label: str,
) -> dict[str, Any]:
    response_payload = result.get("response_payload")
    stream_state = (result.get("per_rid") or {}).get(rid, {})
    response_meta = response_meta_for_rid(response_payload, rid)
    output_count = response_meta.get("completion_tokens", stream_state.get("output_count", output_len))
    try:
        output_count_int = int(output_count or 0)
    except (TypeError, ValueError):
        output_count_int = 0
    first_token_ts = stream_state.get("first_token_ts")
    last_token_ts = stream_state.get("last_token_ts")
    first_byte_ts = result.get("first_byte_ts")
    tpot_s = None
    if first_token_ts is not None and last_token_ts is not None and output_count_int > 1:
        tpot_s = (float(last_token_ts) - float(first_token_ts)) / (output_count_int - 1)
    return {
        "meta_info": {
            "id": rid,
            "e2e_latency": end_ts - start_ts,
            "request_start_ts": start_ts,
            "first_byte_latency": None if first_byte_ts is None else float(first_byte_ts) - start_ts,
            "first_token_latency": stream_state.get("first_token_latency_s"),
            "first_token_ts": first_token_ts,
            "last_token_ts": last_token_ts,
            "tpot_s": tpot_s,
            "response_sent_to_client_ts": end_ts,
            "source": source_label,
            "stream": bool(result.get("stream")),
            "stream_chunk_count": stream_state.get("stream_chunk_count"),
            "completion_tokens": output_count_int,
            "output_count": stream_state.get("output_count", output_count_int),
            "prompt_tokens": response_meta.get("prompt_tokens", input_len),
            "cached_tokens": response_meta.get("cached_tokens"),
            "finish_reason": response_meta.get("finish_reason"),
            "requested_output_len": output_len,
            "warmup_request_count": args.warmup_requests,
            "flush_cache_after_warmup": False,
        }
    }


def summarize_metrics(metrics: list[dict[str, Any]], duration_s: float) -> dict[str, Any]:
    metas = [row.get("meta_info") or {} for row in metrics]
    e2e = [float(m["e2e_latency"]) for m in metas if m.get("e2e_latency") is not None]
    ttft = [float(m["first_token_latency"]) for m in metas if m.get("first_token_latency") is not None]
    tpot = [float(m["tpot_s"]) for m in metas if m.get("tpot_s") is not None]
    itl = tpot
    total_input = sum(int(m.get("prompt_tokens") or 0) for m in metas)
    total_output = sum(int(m.get("completion_tokens") or m.get("output_count") or 0) for m in metas)
    return {
        "completed": len(metrics),
        "num_requests": len(metrics),
        "duration": duration_s,
        "mean_e2e_latency_ms": ms_or_none(mean_or_none(e2e)),
        "mean_ttft_ms": ms_or_none(mean_or_none(ttft)),
        "mean_tpot_ms": ms_or_none(mean_or_none(tpot)),
        "mean_itl_ms": ms_or_none(mean_or_none(itl)),
        "request_throughput": None if duration_s <= 0 else len(metrics) / duration_s,
        "input_throughput": None if duration_s <= 0 else total_input / duration_s,
        "output_throughput": None if duration_s <= 0 else total_output / duration_s,
        "ttft_request_count": len(ttft),
        "tpot_request_count": len(tpot),
        "total_input": total_input,
        "total_output": total_output,
    }


def run_one_request(
    args: argparse.Namespace,
    *,
    payload: dict[str, Any],
    rid: str,
    input_len: int,
    output_len: int,
    scheduled_ts: float,
    event_path: Path,
    event_lock: threading.Lock,
    source_name: str,
) -> dict[str, Any]:
    sleep_s = scheduled_ts - time.time()
    if sleep_s > 0:
        time.sleep(sleep_s)
    start_ts = time.time()
    begin_event = "actual_client_request_begin" if args.source == "actual" else "raw_request_begin"
    e2e_event = "actual_client_request_e2e" if args.source == "actual" else "raw_request_e2e"
    with event_lock:
        dump_jsonl(
            event_path,
            [
                {
                    "schema": "hisim_sglang_compare.v1",
                    "source": source_name,
                    "event": begin_event,
                    "phase": "instant",
                    "ts": start_ts,
                    "rid_list": [rid],
                    "mode": "bench_serving",
                    "endpoint": "/generate",
                    "stream": bool(payload.get("stream")),
                    "scheduled_ts": scheduled_ts,
                    "arrival_delay_s": start_ts - scheduled_ts,
                    "payload_summary": {
                        "batch_size": 1,
                        "input_len": input_len,
                        "output_len": output_len,
                        "shared_prefix_len": 0,
                        "stream": bool(payload.get("stream")),
                    },
                    "warmup_request_count": args.warmup_requests,
                }
            ],
        )
    post_generate = (
        actual_sglang_client.post_generate
        if args.source == "actual"
        else raw_sglang_client.post_generate
    )
    result = post_generate(
        args,
        payload,
        event_path=None,
        start_ts=start_ts,
        rid_list=[rid],
        excluded_from_compare=False,
        record_stream_events=False,
    )
    end_ts = float(result.get("end_ts", time.time()) or time.time())
    first_byte_ts = result.get("first_byte_ts")
    stream_state = (result.get("per_rid") or {}).get(rid, {})
    event_row = {
        "schema": "hisim_sglang_compare.v1",
        "source": source_name,
        "event": e2e_event,
        "phase": "duration",
        "start_ts": start_ts,
        "end_ts": end_ts,
        "ts": end_ts,
        "duration_s": end_ts - start_ts,
        "first_byte_ts": first_byte_ts,
        "first_byte_latency_s": None if first_byte_ts is None else float(first_byte_ts) - start_ts,
        "stream": bool(result.get("stream")),
        "stream_chunk_count": result.get("chunk_count"),
        "stream_done_ts": result.get("done_ts"),
        "rid_list": [rid],
        "mode": "bench_serving",
        "endpoint": "/generate",
        "payload_summary": {
            "batch_size": 1,
            "input_len": input_len,
            "output_len": output_len,
            "shared_prefix_len": 0,
            "stream": bool(payload.get("stream")),
        },
        "warmup_request_count": args.warmup_requests,
        "first_token_latency_s": stream_state.get("first_token_latency_s"),
    }
    with event_lock:
        dump_jsonl(event_path, [event_row])
    metric = metric_for_result(
        args=args,
        rid=rid,
        input_len=input_len,
        output_len=output_len,
        result=result,
        start_ts=start_ts,
        end_ts=end_ts,
        source_label="actual_rps_sglang_client" if args.source == "actual" else "raw_rps_sglang_client",
    )
    return {
        "rid": rid,
        "start_ts": start_ts,
        "end_ts": end_ts,
        "response_payload": result.get("response_payload"),
        "metric": metric,
    }


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    event_path = out_dir / ("client_events.jsonl" if args.source == "actual" else "raw_events.jsonl")
    metrics_path = out_dir / "client_metrics.jsonl"
    response_path = out_dir / "response.json"
    source_name = "sglang_actual" if args.source == "actual" else "raw_sglang"
    stdout_source = "actual_sglang" if args.source == "actual" else "raw_sglang"

    payloads = make_payloads(args)
    offsets = arrival_offsets(len(payloads), args.request_rate)
    event_lock = threading.Lock()
    run_start_ts = time.time()
    scheduled_base_ts = run_start_ts
    if args.warmup_requests > 0:
        for idx, (rid, payload, input_len, output_len) in enumerate(payloads[: args.warmup_requests]):
            warmup_payload = dict(payload)
            warmup_payload["rid"] = f"{args.request_id_prefix}_warmup_{idx}"
            run_one_request(
                args,
                payload=warmup_payload,
                rid=str(warmup_payload["rid"]),
                input_len=input_len,
                output_len=output_len,
                scheduled_ts=time.time(),
                event_path=event_path,
                event_lock=event_lock,
                source_name=source_name,
            )
        flush_cache(args, event_path, source_name)
        scheduled_base_ts = time.time()

    results = []
    max_workers = min(max(len(payloads), 1), 128)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_rid = {}
        for (rid, payload, input_len, output_len), offset_s in zip(payloads, offsets):
            future = executor.submit(
                run_one_request,
                args,
                payload=payload,
                rid=rid,
                input_len=input_len,
                output_len=output_len,
                scheduled_ts=scheduled_base_ts + offset_s,
                event_path=event_path,
                event_lock=event_lock,
                source_name=source_name,
            )
            future_to_rid[future] = rid
        for future in concurrent.futures.as_completed(future_to_rid):
            results.append(future.result())

    results.sort(key=lambda row: row["start_ts"])
    metrics = [row["metric"] for row in results]
    responses = [row["response_payload"] for row in results]
    run_end_ts = max((float(row["end_ts"]) for row in results), default=time.time())
    duration_s = max(run_end_ts - scheduled_base_ts, 0.0)

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    with response_path.open("w", encoding="utf-8") as f:
        json.dump(responses, f, ensure_ascii=False, indent=2)
        f.write("\n")

    summary = summarize_metrics(metrics, duration_s)
    summary.update(
        {
            "backend": "sglang",
            "dataset_name": "random",
            "request_rate": args.request_rate,
        }
    )
    print_stdout_summary(stdout_source, out_dir, summary)
    print(
        json.dumps(
            {
                "out_dir": str(out_dir),
                "source": args.source,
                "num_prompts": args.num_prompts,
                "request_rate": args.request_rate,
                "duration_s": duration_s,
                "completed": len(metrics),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
