#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time
from typing import Any
from urllib import error, request


SCHEMA_VERSION = "hisim_sglang_compare.v1"
STDOUT_SUMMARY_PREFIX = "HISIM_SGLANG_STDOUT_SUMMARY "


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Actual SGLang request client with measurement warmup.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mode", choices=("direct", "generate", "generate_batch", "direct_batch"), default="direct")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--direct-prompt", default="The capital of France is")
    parser.add_argument("--random-output-len", type=int, default=2)
    parser.add_argument("--generate-batch-size", type=int, default=1)
    parser.add_argument("--generate-input-len", type=int, default=16)
    parser.add_argument("--generate-output-len", type=int, default=2)
    parser.add_argument("--generate-shared-prefix-len", type=int, default=0)
    parser.add_argument("--generate-token-base", type=int, default=1000)
    parser.add_argument("--generate-request-id-prefix", default="generate_batch")
    parser.add_argument(
        "--workload-path",
        default=None,
        help="Optional canonical workload JSONL used to build a batched /generate payload.",
    )
    stream_group = parser.add_mutually_exclusive_group()
    stream_group.add_argument(
        "--stream",
        dest="stream",
        action="store_true",
        default=True,
        help="Send /generate with stream=true and parse SSE chunks.",
    )
    stream_group.add_argument(
        "--no-stream",
        dest="stream",
        action="store_false",
        help="Send /generate with stream=false and collect only full-response timing.",
    )
    parser.add_argument("--warmup-requests", type=int, default=0)
    parser.add_argument("--warmup-rid-prefix", default="actual_warmup")
    flush_group = parser.add_mutually_exclusive_group()
    flush_group.add_argument(
        "--flush-cache-after-warmup",
        dest="flush_cache_after_warmup",
        action="store_true",
        default=True,
    )
    flush_group.add_argument(
        "--no-flush-cache-after-warmup",
        dest="flush_cache_after_warmup",
        action="store_false",
    )
    parser.add_argument(
        "--torch-profile-dir",
        default=None,
        help="Optional SGLang torch profiler output directory for an excluded same-shape probe request.",
    )
    parser.add_argument(
        "--torch-profile-activities",
        default="CPU,GPU",
        help="Comma-separated SGLang profiler activities, for example CPU,GPU.",
    )
    parser.add_argument("--torch-profile-prefix", default="actual_profile")
    parser.add_argument("--profile-probe-rid-prefix", default="actual_profile_probe")
    profile_stack_group = parser.add_mutually_exclusive_group()
    profile_stack_group.add_argument(
        "--torch-profile-with-stack",
        dest="torch_profile_with_stack",
        action="store_true",
        default=False,
    )
    profile_stack_group.add_argument(
        "--no-torch-profile-with-stack",
        dest="torch_profile_with_stack",
        action="store_false",
    )
    profile_shapes_group = parser.add_mutually_exclusive_group()
    profile_shapes_group.add_argument(
        "--torch-profile-record-shapes",
        dest="torch_profile_record_shapes",
        action="store_true",
        default=False,
    )
    profile_shapes_group.add_argument(
        "--no-torch-profile-record-shapes",
        dest="torch_profile_record_shapes",
        action="store_false",
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    return parser.parse_args()


def dump_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def mean_or_none(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def ms_or_none(value_s: float | None) -> float | None:
    return None if value_s is None else value_s * 1000.0


def build_stdout_metrics(
    *,
    rid_list: list[str],
    duration_s: float,
    result: dict[str, Any],
    response_payload: Any,
) -> dict[str, Any]:
    per_rid = result.get("per_rid") or {}
    response_by_rid = {
        rid: item
        for rid, _, item in parse_response_items(response_payload, rid_list)
    }

    ttft_s: list[float] = []
    tpot_s: list[float] = []
    itl_s: list[float] = []
    e2e_s: list[float] = []
    output_counts: list[int] = []
    input_counts: list[int] = []
    for rid in rid_list:
        state = per_rid.get(rid) or {}
        first_token_ts = state.get("first_token_ts")
        last_token_ts = state.get("last_token_ts")
        for value in state.get("itl_s") or []:
            itl_s.append(float(value or 0.0))
        output_count = state.get("output_count")
        if output_count is None:
            output_count = output_count_from_item(response_by_rid.get(rid, {}))
        try:
            output_count_int = int(output_count or 0)
        except (TypeError, ValueError):
            output_count_int = 0
        output_counts.append(output_count_int)
        meta = response_by_rid.get(rid, {}).get("meta_info") or {}
        try:
            input_counts.append(int(meta.get("prompt_tokens") or 0))
        except (TypeError, ValueError):
            input_counts.append(0)
        rid_last_ts = state.get("last_token_ts")
        rid_first_ts = state.get("first_token_ts")
        rid_first_latency = state.get("first_token_latency_s")
        if rid_last_ts is not None and rid_first_ts is not None and rid_first_latency is not None:
            rid_start_ts = float(rid_first_ts) - float(rid_first_latency)
            e2e_s.append(float(rid_last_ts) - rid_start_ts)
        else:
            e2e_s.append(float(duration_s))

        first_token_latency_s = state.get("first_token_latency_s")
        if first_token_latency_s is not None:
            ttft_s.append(float(first_token_latency_s or 0.0))
        if (
            first_token_ts is not None
            and last_token_ts is not None
            and output_count_int > 1
        ):
            tpot_s.append(
                (float(last_token_ts or 0.0) - float(first_token_ts or 0.0))
                / (output_count_int - 1)
            )

    request_throughput = None
    output_throughput = None
    input_throughput = None
    if duration_s > 0 and rid_list:
        request_throughput = len(rid_list) / duration_s
        input_throughput = sum(input_counts) / duration_s
        output_throughput = sum(output_counts) / duration_s

    return {
        "completed": len(rid_list),
        "num_requests": len(rid_list),
        "duration": duration_s,
        "mean_e2e_latency_ms": ms_or_none(mean_or_none(e2e_s)),
        "mean_ttft_ms": ms_or_none(mean_or_none(ttft_s)),
        "mean_tpot_ms": ms_or_none(mean_or_none(tpot_s)),
        "mean_itl_ms": ms_or_none(mean_or_none(itl_s)),
        "request_throughput": request_throughput,
        "input_throughput": input_throughput,
        "output_throughput": output_throughput,
        "ttft_request_count": len(ttft_s),
        "tpot_request_count": len(tpot_s),
        "total_input": sum(input_counts),
        "total_output": sum(output_counts),
    }


def print_stdout_summary(source: str, out_dir: Path, metrics: dict[str, Any]) -> None:
    payload = {
        "schema": "hisim_sglang_stdout_summary.v1",
        "source": source,
        "out_dir": str(out_dir),
        "metrics": metrics,
    }
    print(STDOUT_SUMMARY_PREFIX + json.dumps(payload, ensure_ascii=False, sort_keys=True))


def load_vocab_size(model_dir: Path) -> int:
    config_path = model_dir / "config.json"
    if not config_path.exists():
        return 32000
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    return int(config.get("vocab_size", 32000))


def build_generate_batch_payload(args: argparse.Namespace) -> dict[str, Any]:
    if args.generate_batch_size <= 0:
        raise SystemExit("--generate-batch-size must be > 0")
    if args.generate_input_len <= 0:
        raise SystemExit("--generate-input-len must be > 0")
    if args.generate_output_len < 0:
        raise SystemExit("--generate-output-len must be >= 0")
    if args.generate_shared_prefix_len < 0 or args.generate_shared_prefix_len > args.generate_input_len:
        raise SystemExit("--generate-shared-prefix-len must be in [0, --generate-input-len]")

    if args.workload_path:
        from gsp_workload import compute_workload_sha256, load_manifest, load_workload

        workload_path = Path(args.workload_path)
        rows = load_workload(workload_path)
        manifest = load_manifest(workload_path)
        if manifest.get("workload_sha256") != compute_workload_sha256(workload_path):
            raise SystemExit("canonical workload SHA256 does not match its manifest")
        if len(rows) != args.generate_batch_size:
            raise SystemExit(
                f"canonical workload row count {len(rows)} does not match "
                f"--generate-batch-size {args.generate_batch_size}"
            )
        for row in rows:
            if int(row.get("input_length", -1)) != args.generate_input_len:
                raise SystemExit("canonical workload input length does not match --generate-input-len")
            if int(row.get("output_length", -1)) != args.generate_output_len:
                raise SystemExit("canonical workload output length does not match --generate-output-len")
            if len(row.get("input_ids") or []) != args.generate_input_len:
                raise SystemExit("canonical workload input_ids length does not match --generate-input-len")
        return {
            "input_ids": [list(row["input_ids"]) for row in rows],
            "rid": [str(row["rid"]) for row in rows],
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": args.generate_output_len,
                "ignore_eos": True,
            },
            "stream": bool(args.stream),
        }

    vocab_size = load_vocab_size(Path(args.model_dir))
    max_token_id = max(vocab_size - 1, 1)

    def token(seed: int) -> int:
        return 1 + (seed % max_token_id)

    shared_prefix = [token(args.generate_token_base + i) for i in range(args.generate_shared_prefix_len)]
    suffix_len = args.generate_input_len - args.generate_shared_prefix_len
    input_ids = []
    for req_idx in range(args.generate_batch_size):
        suffix_base = args.generate_token_base + 100_000 + req_idx * max(suffix_len, 1)
        suffix = [token(suffix_base + j) for j in range(suffix_len)]
        input_ids.append(shared_prefix + suffix)

    return {
        "input_ids": input_ids,
        "rid": [f"{args.generate_request_id_prefix}_{i}" for i in range(args.generate_batch_size)],
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": args.generate_output_len,
            "ignore_eos": True,
        },
        "stream": bool(args.stream),
    }


def build_payload(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    if args.mode in ("generate_batch", "direct_batch"):
        payload = build_generate_batch_payload(args)
        return payload, [str(rid) for rid in payload.get("rid", [])]

    payload = {
        "text": args.direct_prompt,
        "rid": "actual_direct_0",
        "sampling_params": {
            "max_new_tokens": args.random_output_len,
            "ignore_eos": True,
        },
        "stream": bool(args.stream),
    }
    return payload, ["actual_direct_0"]


def payload_rids(payload: dict[str, Any]) -> list[str]:
    rid = payload.get("rid")
    if isinstance(rid, list):
        return [str(item) for item in rid]
    if rid is None:
        return []
    return [str(rid)]


def warmup_payload(args: argparse.Namespace, payload: dict[str, Any], warmup_index: int) -> dict[str, Any]:
    out = copy.deepcopy(payload)
    rid = out.get("rid")
    if isinstance(rid, list):
        out["rid"] = [f"{args.warmup_rid_prefix}_{warmup_index}_{item}" for item in rid]
    elif rid is not None:
        out["rid"] = f"{args.warmup_rid_prefix}_{warmup_index}_{rid}"

    input_ids = out.get("input_ids")
    if isinstance(input_ids, list):
        vocab_size = load_vocab_size(Path(args.model_dir))
        max_token_id = max(vocab_size - 1, 1)
        offset = 7919 + warmup_index * 104729
        out["input_ids"] = [
            [1 + ((int(token_id) + offset) % max_token_id) for token_id in row]
            for row in input_ids
        ]
    elif isinstance(out.get("text"), str):
        out["text"] = f"{out['text']}\n[actual warmup {warmup_index}]"
    return out


def payload_summary(args: argparse.Namespace, payload: dict[str, Any], rid_list: list[str]) -> dict[str, Any]:
    is_batch = args.mode in ("generate_batch", "direct_batch")
    return {
        "batch_size": len(rid_list),
        "stream": bool(payload.get("stream")),
        "input_len": args.generate_input_len if is_batch else None,
        "output_len": args.generate_output_len if is_batch else args.random_output_len,
        "shared_prefix_len": args.generate_shared_prefix_len if is_batch else None,
        "workload_path": args.workload_path if is_batch else None,
    }


def parse_response_items(payload: Any, rid_list: list[str]) -> list[tuple[str, int, dict[str, Any]]]:
    if isinstance(payload, list):
        items = [item for item in payload if isinstance(item, dict)]
    elif isinstance(payload, dict):
        items = [payload]
    else:
        return []

    out = []
    for index, item in enumerate(items):
        meta = item.get("meta_info") or {}
        rid = item.get("rid") or item.get("id") or meta.get("id")
        if rid is None and index < len(rid_list):
            rid = rid_list[index]
        if rid is None:
            continue
        out.append((str(rid), index, item))
    return out


def output_count_from_item(item: dict[str, Any]) -> int | None:
    output_ids = item.get("output_ids") or item.get("output_token_ids")
    if isinstance(output_ids, list):
        return len(output_ids)
    meta = item.get("meta_info") or {}
    if meta.get("completion_tokens") is not None:
        try:
            return int(meta.get("completion_tokens") or 0)
        except (TypeError, ValueError):
            return None
    return None


def compact_meta_info(meta: Any) -> dict[str, Any]:
    if not isinstance(meta, dict):
        return {}
    keys = (
        "id",
        "prompt_tokens",
        "completion_tokens",
        "cached_tokens",
        "finish_reason",
        "e2e_latency",
        "response_sent_to_client_ts",
    )
    return {key: meta.get(key) for key in keys if key in meta}


def post_generate_non_stream(args: argparse.Namespace, payload: dict[str, Any]) -> dict[str, Any]:
    url = f"http://{args.host}:{args.port}/generate"
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    first_byte_ts = None
    with request.urlopen(req, timeout=args.timeout) as resp:
        first = resp.read(1)
        if first:
            first_byte_ts = time.time()
        rest = resp.read()
    end_ts = time.time()
    response_body = first + rest
    try:
        response_payload: Any = json.loads(response_body.decode("utf-8"))
    except Exception:
        response_payload = {"raw_text": response_body.decode("utf-8", errors="replace")}
    return {
        "response_payload": response_payload,
        "first_byte_ts": first_byte_ts,
        "end_ts": end_ts,
        "stream": False,
        "chunk_count": 0,
        "per_rid": {},
    }


def post_generate_streaming(
    args: argparse.Namespace,
    payload: dict[str, Any],
    *,
    event_path: Path | None,
    start_ts: float,
    rid_list: list[str],
    excluded_from_compare: bool,
    record_stream_events: bool,
) -> dict[str, Any]:
    url = f"http://{args.host}:{args.port}/generate"
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )

    first_byte_ts = None
    chunk_index = 0
    done_ts = None
    event_data_lines: list[str] = []
    final_by_rid: dict[str, dict[str, Any]] = {}
    output_count_by_rid: dict[str, int] = {}
    per_rid: dict[str, dict[str, Any]] = {}

    def rid_state(rid: str) -> dict[str, Any]:
        state = per_rid.get(rid)
        if state is None:
            state = {
                "first_token_ts": None,
                "first_token_latency_s": None,
                "last_token_ts": None,
                "itl_s": [],
                "output_count": 0,
                "stream_chunk_count": 0,
            }
            per_rid[rid] = state
        return state

    def emit_rows(rows: list[dict[str, Any]]) -> None:
        if record_stream_events and event_path is not None and rows:
            dump_jsonl(event_path, rows)

    def handle_sse_data(data_text: str, frame_ts: float) -> bool:
        nonlocal chunk_index, done_ts
        if data_text.strip() == "[DONE]":
            done_ts = frame_ts
            emit_rows(
                [
                    {
                        "schema": SCHEMA_VERSION,
                        "source": "sglang_actual",
                        "event": "actual_stream_done",
                        "phase": "instant",
                        "ts": frame_ts,
                        "chunk_index": chunk_index,
                        "rid_list": rid_list,
                        "excluded_from_compare": excluded_from_compare,
                    }
                ]
            )
            return True

        try:
            response_payload = json.loads(data_text)
        except json.JSONDecodeError as exc:
            emit_rows(
                [
                    {
                        "schema": SCHEMA_VERSION,
                        "source": "sglang_actual",
                        "event": "actual_stream_parse_error",
                        "phase": "instant",
                        "ts": frame_ts,
                        "chunk_index": chunk_index,
                        "error": str(exc),
                        "raw_data": data_text,
                        "excluded_from_compare": excluded_from_compare,
                    }
                ]
            )
            chunk_index += 1
            return False

        rows: list[dict[str, Any]] = []
        for rid, item_index, item in parse_response_items(response_payload, rid_list):
            final_by_rid[rid] = item
            state = rid_state(rid)
            state["stream_chunk_count"] = int(state["stream_chunk_count"] or 0) + 1
            previous_output_count = output_count_by_rid.get(rid, 0)
            output_count = output_count_from_item(item)
            if output_count is None:
                output_count = previous_output_count
            output_count = max(int(output_count or 0), previous_output_count)
            output_count_by_rid[rid] = output_count
            state["output_count"] = output_count
            new_token_count = output_count - previous_output_count

            rows.append(
                {
                    "schema": SCHEMA_VERSION,
                    "source": "sglang_actual",
                    "event": "actual_stream_chunk",
                    "phase": "instant",
                    "ts": frame_ts,
                    "chunk_index": chunk_index,
                    "item_index": item_index,
                    "rid": rid,
                    "output_count": output_count,
                    "previous_output_count": previous_output_count,
                    "new_token_count": new_token_count,
                    "meta_info": compact_meta_info(item.get("meta_info")),
                    "text_len": len(str(item.get("text", ""))),
                    "excluded_from_compare": excluded_from_compare,
                }
            )

            for output_index in range(previous_output_count + 1, output_count + 1):
                event_name = "actual_stream_first_token" if output_index == 1 else "actual_stream_token_output"
                token_row = {
                    "schema": SCHEMA_VERSION,
                    "source": "sglang_actual",
                    "event": event_name,
                    "phase": "instant",
                    "ts": frame_ts,
                    "chunk_index": chunk_index,
                    "rid": rid,
                    "output_length_so_far": output_index,
                    "output_count": output_count,
                    "new_token_count_in_chunk": new_token_count,
                    "stream": True,
                    "excluded_from_compare": excluded_from_compare,
                }
                if output_index == 1:
                    first_token_latency_s = frame_ts - start_ts
                    state["first_token_ts"] = frame_ts
                    state["first_token_latency_s"] = first_token_latency_s
                    token_row["first_token_latency_s"] = first_token_latency_s
                else:
                    last_token_ts = state.get("last_token_ts")
                    if last_token_ts is not None:
                        itl_s = frame_ts - float(last_token_ts)
                        state["itl_s"].append(itl_s)
                        token_row["itl_s"] = itl_s
                state["last_token_ts"] = frame_ts
                rows.append(token_row)

        emit_rows(rows)
        chunk_index += 1
        return False

    with request.urlopen(req, timeout=args.timeout) as resp:
        while True:
            line = resp.readline()
            if not line:
                break
            line_ts = time.time()
            if first_byte_ts is None:
                first_byte_ts = line_ts
            decoded = line.decode("utf-8", errors="replace").rstrip("\r\n")
            if decoded == "":
                if event_data_lines:
                    frame_ts = line_ts
                    data_text = "\n".join(event_data_lines)
                    event_data_lines = []
                    if handle_sse_data(data_text, frame_ts):
                        break
                continue
            if decoded.startswith("data:"):
                event_data_lines.append(decoded[5:].lstrip())

        if event_data_lines:
            handle_sse_data("\n".join(event_data_lines), time.time())

    end_ts = time.time()
    ordered_final = [final_by_rid[rid] for rid in rid_list if rid in final_by_rid]
    if not ordered_final:
        response_payload: Any = []
    elif len(ordered_final) == 1 and not isinstance(payload.get("rid"), list):
        response_payload = ordered_final[0]
    else:
        response_payload = ordered_final

    return {
        "response_payload": response_payload,
        "first_byte_ts": first_byte_ts,
        "end_ts": end_ts,
        "stream": True,
        "chunk_count": chunk_index,
        "done_ts": done_ts,
        "per_rid": per_rid,
    }


def post_generate(
    args: argparse.Namespace,
    payload: dict[str, Any],
    *,
    event_path: Path | None = None,
    start_ts: float | None = None,
    rid_list: list[str] | None = None,
    excluded_from_compare: bool = False,
    record_stream_events: bool = False,
) -> dict[str, Any]:
    if payload.get("stream"):
        if start_ts is None:
            start_ts = time.time()
        return post_generate_streaming(
            args,
            payload,
            event_path=event_path,
            start_ts=start_ts,
            rid_list=rid_list or payload_rids(payload),
            excluded_from_compare=excluded_from_compare,
            record_stream_events=record_stream_events,
        )
    return post_generate_non_stream(args, payload)


def flush_cache(args: argparse.Namespace, event_path: Path) -> dict[str, Any] | None:
    if args.warmup_requests <= 0 or not args.flush_cache_after_warmup:
        return None

    url = f"http://{args.host}:{args.port}/flush_cache"
    req = request.Request(url, data=b"", method="POST")
    start_ts = time.time()
    status_code = None
    response_body = b""
    flush_error = None
    try:
        with request.urlopen(req, timeout=args.timeout) as resp:
            response_body = resp.read()
            status_code = int(getattr(resp, "status", resp.getcode()))
    except error.HTTPError as exc:
        status_code = int(exc.code)
        response_body = exc.read()
        flush_error = str(exc)
    end_ts = time.time()
    response_text = response_body.decode("utf-8", errors="replace")
    row = {
        "schema": SCHEMA_VERSION,
        "source": "sglang_actual",
        "event": "actual_client_flush_cache",
        "phase": "duration",
        "start_ts": start_ts,
        "end_ts": end_ts,
        "ts": end_ts,
        "duration_s": end_ts - start_ts,
        "endpoint": "/flush_cache",
        "status_code": status_code,
        "ok": status_code is not None and 200 <= status_code < 300,
        "response_text": response_text,
        "after_warmup_request_count": args.warmup_requests,
        "excluded_from_compare": True,
    }
    if flush_error is not None:
        row["error"] = flush_error
    dump_jsonl(event_path, [row])
    if not row["ok"]:
        raise RuntimeError(
            f"/flush_cache failed after actual warmup: status={status_code}, "
            f"response={response_text.strip()!r}"
        )
    return row


def comma_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def post_control_endpoint(
    args: argparse.Namespace,
    event_path: Path,
    *,
    event_name: str,
    endpoint: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    url = f"http://{args.host}:{args.port}{endpoint}"
    body = b"" if payload is None else json.dumps(payload, separators=(",", ":")).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start_ts = time.time()
    status_code = None
    response_body = b""
    control_error = None
    try:
        with request.urlopen(req, timeout=args.timeout) as resp:
            response_body = resp.read()
            status_code = int(getattr(resp, "status", resp.getcode()))
    except error.HTTPError as exc:
        status_code = int(exc.code)
        response_body = exc.read()
        control_error = str(exc)
    end_ts = time.time()
    row = {
        "schema": SCHEMA_VERSION,
        "source": "sglang_actual",
        "event": event_name,
        "phase": "duration",
        "start_ts": start_ts,
        "end_ts": end_ts,
        "ts": end_ts,
        "duration_s": end_ts - start_ts,
        "endpoint": endpoint,
        "status_code": status_code,
        "ok": status_code is not None and 200 <= status_code < 300,
        "response_text": response_body.decode("utf-8", errors="replace"),
        "payload": payload,
        "excluded_from_compare": True,
    }
    if control_error is not None:
        row["error"] = control_error
    dump_jsonl(event_path, [row])
    if not row["ok"]:
        raise RuntimeError(
            f"{endpoint} failed: status={status_code}, "
            f"response={row['response_text'].strip()!r}"
        )
    return row


def profile_probe_payload(
    args: argparse.Namespace,
    payload: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    out = copy.deepcopy(payload)
    rid = out.get("rid")
    if isinstance(rid, list):
        out["rid"] = [f"{args.profile_probe_rid_prefix}_{item}" for item in rid]
    elif rid is not None:
        out["rid"] = f"{args.profile_probe_rid_prefix}_{rid}"
    else:
        out["rid"] = f"{args.profile_probe_rid_prefix}_0"
    return out, payload_rids(out)


def run_torch_profile_probe(
    args: argparse.Namespace,
    event_path: Path,
    payload: dict[str, Any],
    *,
    measured_flush_cache_after_warmup: bool,
    session_prewarm_payload: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if not args.torch_profile_dir:
        return None

    profile_dir = Path(args.torch_profile_dir)
    if profile_dir.exists():
        for path in profile_dir.glob("*.trace.json*"):
            try:
                if path.is_file():
                    path.unlink()
            except Exception:
                pass
    profile_dir.mkdir(parents=True, exist_ok=True)
    profile_payload, profile_rids = profile_probe_payload(args, payload)
    response_path = Path(args.out_dir) / "torch_profile_probe_response.json"
    profile_start_payload = {
        "output_dir": str(profile_dir),
        "activities": comma_list(args.torch_profile_activities),
        "with_stack": bool(args.torch_profile_with_stack),
        "record_shapes": bool(args.torch_profile_record_shapes),
        "profile_prefix": args.torch_profile_prefix,
    }

    if measured_flush_cache_after_warmup or session_prewarm_payload is not None:
        post_control_endpoint(
            args,
            event_path,
            event_name="actual_torch_profile_probe_flush_cache",
            endpoint="/flush_cache",
        )
    if session_prewarm_payload is not None:
        run_session_prefix_prewarm(
            args,
            event_path,
            session_prewarm_payload,
            event_prefix="actual_torch_profile_session_prefix_prewarm",
            rid_prefix=args.profile_probe_rid_prefix,
        )

    post_control_endpoint(
        args,
        event_path,
        event_name="actual_torch_profile_start",
        endpoint="/start_profile",
        payload=profile_start_payload,
    )

    request_row = None
    stop_row = None
    try:
        start_ts = time.time()
        dump_jsonl(
            event_path,
            [
                {
                    "schema": SCHEMA_VERSION,
                    "source": "sglang_actual",
                    "event": "actual_torch_profile_probe_request_begin",
                    "phase": "instant",
                    "ts": start_ts,
                    "rid_list": profile_rids,
                    "mode": args.mode,
                    "endpoint": "/generate",
                    "payload_summary": payload_summary(args, profile_payload, profile_rids),
                    "excluded_from_compare": True,
                }
            ],
        )
        result = post_generate(
            args,
            profile_payload,
            event_path=event_path,
            start_ts=start_ts,
            rid_list=profile_rids,
            excluded_from_compare=True,
            record_stream_events=False,
        )
        response_payload = result.get("response_payload")
        first_byte_ts = result.get("first_byte_ts")
        end_ts = float(result.get("end_ts", time.time()) or time.time())
        duration_s = end_ts - start_ts
        first_byte_latency_s = None if first_byte_ts is None else first_byte_ts - start_ts
        with response_path.open("w", encoding="utf-8") as f:
            json.dump(response_payload, f, ensure_ascii=False, indent=2)
            f.write("\n")
        request_row = {
            "schema": SCHEMA_VERSION,
            "source": "sglang_actual",
            "event": "actual_torch_profile_probe_request_e2e",
            "phase": "duration",
            "start_ts": start_ts,
            "end_ts": end_ts,
            "ts": end_ts,
            "duration_s": duration_s,
            "first_byte_ts": first_byte_ts,
            "first_byte_latency_s": first_byte_latency_s,
            "stream": bool(result.get("stream")),
            "stream_chunk_count": result.get("chunk_count"),
            "stream_done_ts": result.get("done_ts"),
            "rid_list": profile_rids,
            "mode": args.mode,
            "endpoint": "/generate",
            "payload_summary": payload_summary(args, profile_payload, profile_rids),
            "excluded_from_compare": True,
        }
        dump_jsonl(event_path, [request_row])
    finally:
        stop_row = post_control_endpoint(
            args,
            event_path,
            event_name="actual_torch_profile_stop",
            endpoint="/stop_profile",
        )

    trace_files = []
    for _ in range(10):
        trace_files = sorted(
            str(path)
            for path in profile_dir.glob("*.trace.json*")
            if path.is_file()
        )
        if trace_files:
            break
        time.sleep(0.5)
    manifest = {
        "schema": SCHEMA_VERSION,
        "source": "sglang_actual",
        "event": "actual_torch_profile_manifest",
        "profile_dir": str(profile_dir),
        "profile_start_payload": profile_start_payload,
        "profile_probe_rid_list": profile_rids,
        "profile_probe_request": request_row,
        "profile_stop": stop_row,
        "trace_files": trace_files,
        "note": (
            "Profiler probe is a same-shape request excluded from compare so that "
            "torch profiler overhead does not change measured request metrics."
        ),
    }
    with (Path(args.out_dir) / "torch_profile_manifest.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    dump_jsonl(event_path, [{**manifest, "phase": "instant", "ts": time.time()}])
    return manifest


def run_warmup_requests(args: argparse.Namespace, event_path: Path, payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for idx in range(args.warmup_requests):
        one_payload = warmup_payload(args, payload, idx)
        rid_list = payload_rids(one_payload)
        start_ts = time.time()
        dump_jsonl(
            event_path,
            [
                {
                    "schema": SCHEMA_VERSION,
                    "source": "sglang_actual",
                    "event": "actual_client_warmup_request_begin",
                    "phase": "instant",
                    "warmup_index": idx,
                    "ts": start_ts,
                    "rid_list": rid_list,
                    "mode": args.mode,
                    "endpoint": "/generate",
                    "warmup_payload_variant": "same_shape_shifted_tokens",
                    "excluded_from_compare": True,
                }
            ],
        )
        result = post_generate(
            args,
            one_payload,
            event_path=event_path,
            start_ts=start_ts,
            rid_list=rid_list,
            excluded_from_compare=True,
            record_stream_events=False,
        )
        first_byte_ts = result.get("first_byte_ts")
        end_ts = float(result.get("end_ts", time.time()) or time.time())
        duration_s = end_ts - start_ts
        first_byte_latency_s = None if first_byte_ts is None else first_byte_ts - start_ts
        row = {
            "schema": SCHEMA_VERSION,
            "source": "sglang_actual",
            "event": "actual_client_warmup_request_e2e",
            "phase": "duration",
            "warmup_index": idx,
            "start_ts": start_ts,
            "end_ts": end_ts,
            "ts": end_ts,
            "duration_s": duration_s,
            "first_byte_ts": first_byte_ts,
            "first_byte_latency_s": first_byte_latency_s,
            "rid_list": rid_list,
            "mode": args.mode,
            "endpoint": "/generate",
            "stream": bool(one_payload.get("stream")),
            "stream_chunk_count": result.get("chunk_count"),
            "stream_done_ts": result.get("done_ts"),
            "warmup_payload_variant": "same_shape_shifted_tokens",
            "payload_summary": payload_summary(args, one_payload, rid_list),
            "excluded_from_compare": True,
        }
        rows.append(row)
        dump_jsonl(event_path, [row])
    return rows


def session_prefix_prewarm_payload(
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    if not args.workload_path:
        return None
    from gsp_workload import build_session_prefix_warmup_payload

    return build_session_prefix_warmup_payload(
        args.workload_path,
        stream=bool(args.stream),
    )


def run_session_prefix_prewarm(
    args: argparse.Namespace,
    event_path: Path,
    payload: dict[str, Any] | None,
    *,
    event_prefix: str = "actual_session_prefix_prewarm",
    rid_prefix: str | None = None,
) -> dict[str, Any] | None:
    if payload is None:
        return None
    one_payload = copy.deepcopy(payload)
    if rid_prefix:
        one_payload["rid"] = [
            f"{rid_prefix}_{rid}" for rid in payload_rids(one_payload)
        ]
    rid_list = payload_rids(one_payload)
    start_ts = time.time()
    dump_jsonl(
        event_path,
        [
            {
                "schema": SCHEMA_VERSION,
                "source": "sglang_actual",
                "event": f"{event_prefix}_begin",
                "phase": "instant",
                "ts": start_ts,
                "rid_list": rid_list,
                "endpoint": "/generate",
                "excluded_from_compare": True,
            }
        ],
    )
    input_ids = one_payload.get("input_ids")
    if not isinstance(input_ids, list) or len(input_ids) != len(rid_list):
        raise ValueError(
            "session prefix prewarm payload must contain one input_ids row per rid"
        )
    expected_output_count = int(
        (one_payload.get("sampling_params") or {}).get("max_new_tokens") or 1
    )
    request_durations_s: list[float] = []
    successful_rids: list[str] = []
    for rid, one_input_ids in zip(rid_list, input_ids):
        request_payload = copy.deepcopy(one_payload)
        request_payload["input_ids"] = one_input_ids
        request_payload["rid"] = rid
        request_start_ts = time.time()
        result = post_generate(
            args,
            request_payload,
            event_path=event_path,
            start_ts=request_start_ts,
            rid_list=[rid],
            excluded_from_compare=True,
            record_stream_events=False,
        )
        request_end_ts = float(result.get("end_ts", time.time()) or time.time())
        request_durations_s.append(request_end_ts - request_start_ts)
        stream_state = (result.get("per_rid") or {}).get(rid) or {}
        output_count = stream_state.get("output_count")
        if output_count is None:
            response_items = parse_response_items(
                result.get("response_payload"), [rid]
            )
            output_count = (
                output_count_from_item(response_items[0][2])
                if response_items
                else 0
            )
        try:
            observed_output_count = int(output_count or 0)
        except (TypeError, ValueError):
            observed_output_count = 0
        if observed_output_count < expected_output_count:
            raise RuntimeError(
                "session prefix prewarm request returned no usable token: "
                f"rid={rid!r}, observed_output_count={observed_output_count}, "
                f"expected={expected_output_count}"
            )
        successful_rids.append(rid)
    end_ts = time.time()
    row = {
        "schema": SCHEMA_VERSION,
        "source": "sglang_actual",
        "event": f"{event_prefix}_e2e",
        "phase": "duration",
        "start_ts": start_ts,
        "end_ts": end_ts,
        "ts": end_ts,
        "duration_s": end_ts - start_ts,
        "rid_list": rid_list,
        "request_count": len(rid_list),
        "successful_request_count": len(successful_rids),
        "successful_rids": successful_rids,
        "dispatch_policy": "sequential",
        "max_concurrency": 1,
        "request_durations_s": request_durations_s,
        "prefix_lengths": sorted({len(row) for row in one_payload["input_ids"]}),
        "endpoint": "/generate",
        "excluded_from_compare": True,
    }
    dump_jsonl(event_path, [row])
    return row


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    event_path = out_dir / "events.jsonl"
    metrics_path = out_dir / "client_metrics.jsonl"
    response_path = out_dir / "response.json"

    payload, rid_list = build_payload(args)
    prefix_prewarm_payload = session_prefix_prewarm_payload(args)
    if args.mode in ("generate_batch", "direct_batch"):
        with (out_dir / "generate_batch_payload.json").open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
            f.write("\n")

    warmup_rows = run_warmup_requests(args, event_path, payload)
    flush_row = flush_cache(args, event_path)
    prefix_prewarm_row = run_session_prefix_prewarm(
        args,
        event_path,
        prefix_prewarm_payload,
    )

    start_ts = time.time()
    dump_jsonl(
        event_path,
        [
            {
                "schema": SCHEMA_VERSION,
                "source": "sglang_actual",
                "event": "actual_client_request_begin",
                "phase": "instant",
                "ts": start_ts,
                "rid_list": rid_list,
                "mode": args.mode,
                "endpoint": "/generate",
                "warmup_request_count": args.warmup_requests,
                "session_prefix_prewarm_request_count": (
                    0
                    if prefix_prewarm_row is None
                    else prefix_prewarm_row["request_count"]
                ),
            }
        ],
    )
    result = post_generate(
        args,
        payload,
        event_path=event_path,
        start_ts=start_ts,
        rid_list=rid_list,
        excluded_from_compare=False,
        record_stream_events=False,
    )
    response_payload = result.get("response_payload")
    first_byte_ts = result.get("first_byte_ts")
    end_ts = float(result.get("end_ts", time.time()) or time.time())
    duration_s = end_ts - start_ts
    first_byte_latency_s = None if first_byte_ts is None else first_byte_ts - start_ts

    with response_path.open("w", encoding="utf-8") as f:
        json.dump(response_payload, f, ensure_ascii=False, indent=2)
        f.write("\n")

    dump_jsonl(
        event_path,
        [
            {
                "schema": SCHEMA_VERSION,
                "source": "sglang_actual",
                "event": "actual_client_request_e2e",
                "phase": "duration",
                "start_ts": start_ts,
                "end_ts": end_ts,
                "ts": end_ts,
                "duration_s": duration_s,
                "first_byte_ts": first_byte_ts,
                "first_byte_latency_s": first_byte_latency_s,
                "stream": bool(result.get("stream")),
                "stream_chunk_count": result.get("chunk_count"),
                "stream_done_ts": result.get("done_ts"),
                "rid_list": rid_list,
                "mode": args.mode,
                "endpoint": "/generate",
                "payload_summary": payload_summary(args, payload, rid_list),
                "warmup_request_count": args.warmup_requests,
                "warmup_durations_s": [row.get("duration_s") for row in warmup_rows],
                "session_prefix_prewarm_request_count": (
                    0
                    if prefix_prewarm_row is None
                    else prefix_prewarm_row["request_count"]
                ),
                "session_prefix_prewarm_duration_s": (
                    None
                    if prefix_prewarm_row is None
                    else prefix_prewarm_row["duration_s"]
                ),
                "flush_cache_after_warmup": bool(flush_row),
                "flush_cache_duration_s": None if flush_row is None else flush_row.get("duration_s"),
            }
        ],
    )

    metrics = []
    for rid in rid_list:
        stream_state = (result.get("per_rid") or {}).get(rid, {})
        response_meta = {}
        for response_rid, _, item in parse_response_items(response_payload, rid_list):
            if response_rid == rid:
                response_meta = item.get("meta_info") or {}
                break
        output_count = response_meta.get("completion_tokens", stream_state.get("output_count"))
        first_token_ts = stream_state.get("first_token_ts")
        last_token_ts = stream_state.get("last_token_ts")
        tpot_s = None
        try:
            output_count_int = int(output_count or 0)
        except (TypeError, ValueError):
            output_count_int = 0
        if first_token_ts is not None and last_token_ts is not None and output_count_int > 1:
            tpot_s = (float(last_token_ts) - float(first_token_ts)) / (output_count_int - 1)
        metrics.append(
            {
                "meta_info": {
                    "id": rid,
                    "e2e_latency": (float(last_token_ts) - start_ts) if last_token_ts is not None else duration_s,
                    "request_start_ts": start_ts,
                    "first_byte_latency": first_byte_latency_s,
                    "first_token_latency": stream_state.get("first_token_latency_s"),
                    "first_token_ts": first_token_ts,
                    "last_token_ts": last_token_ts,
                    "tpot_s": tpot_s,
                    "response_sent_to_client_ts": end_ts,
                    "source": "actual_sglang_client",
                    "stream": bool(result.get("stream")),
                    "stream_chunk_count": stream_state.get("stream_chunk_count"),
                    "completion_tokens": output_count,
                    "output_count": stream_state.get("output_count"),
                    "prompt_tokens": response_meta.get("prompt_tokens"),
                    "cached_tokens": response_meta.get("cached_tokens"),
                    "finish_reason": response_meta.get("finish_reason"),
                    "warmup_request_count": args.warmup_requests,
                    "session_prefix_prewarm_request_count": (
                        0
                        if prefix_prewarm_row is None
                        else prefix_prewarm_row["request_count"]
                    ),
                    "flush_cache_after_warmup": bool(flush_row),
                }
            }
        )
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")

    summary_metrics = build_stdout_metrics(
        rid_list=rid_list,
        duration_s=duration_s,
        result=result,
        response_payload=response_payload,
    )
    if prefix_prewarm_row is not None:
        summary_metrics["session_prefix_prewarm"] = {
            key: prefix_prewarm_row.get(key)
            for key in (
                "request_count",
                "successful_request_count",
                "duration_s",
                "dispatch_policy",
                "max_concurrency",
                "rid_list",
                "prefix_lengths",
            )
        }
    print_stdout_summary("actual_sglang", out_dir, summary_metrics)

    profile_manifest = run_torch_profile_probe(
        args,
        event_path,
        payload,
        measured_flush_cache_after_warmup=bool(flush_row),
        session_prewarm_payload=prefix_prewarm_payload,
    )

    print(
        json.dumps(
            {
                "out_dir": str(out_dir),
                "rid_list": rid_list,
                "duration_s": duration_s,
                "first_byte_latency_s": first_byte_latency_s,
                "stream": bool(result.get("stream")),
                "stream_chunk_count": result.get("chunk_count"),
                "warmup_request_count": args.warmup_requests,
                "warmup_durations_s": [row.get("duration_s") for row in warmup_rows],
                "session_prefix_prewarm_request_count": (
                    0
                    if prefix_prewarm_row is None
                    else prefix_prewarm_row["request_count"]
                ),
                "session_prefix_prewarm_duration_s": (
                    None
                    if prefix_prewarm_row is None
                    else prefix_prewarm_row["duration_s"]
                ),
                "flush_cache_after_warmup": bool(flush_row),
                "flush_cache_duration_s": None if flush_row is None else flush_row.get("duration_s"),
                "torch_profile_dir": None
                if profile_manifest is None
                else profile_manifest.get("profile_dir"),
                "torch_profile_trace_files": []
                if profile_manifest is None
                else profile_manifest.get("trace_files", []),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
