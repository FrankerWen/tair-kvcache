from __future__ import annotations

import dataclasses
import fcntl
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Iterable

from hisim_sglang_compare import SCHEMA_VERSION
from hisim.time_predictor.base import normalize_decode_request_info


_LOCK = threading.RLock()
_OUT_DIR: Path | None = None
_EVENT_PATH: Path | None = None
_SOURCE = os.getenv("HISIM_SGLANG_CMP_SOURCE", "unknown")
_BATCH_ID = 0


def configure(out_dir: str | os.PathLike[str] | None = None, source: str | None = None) -> Path:
    global _OUT_DIR, _EVENT_PATH, _SOURCE
    if source:
        _SOURCE = source
    out = (
        out_dir
        or os.getenv("HISIM_SGLANG_CMP_OUT_DIR")
        or "/workspace/hisim_align/hisim_sglang_compare"
    )
    _OUT_DIR = Path(out).resolve()
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    _EVENT_PATH = _OUT_DIR / "events.jsonl"
    return _OUT_DIR


def out_dir() -> Path:
    if _OUT_DIR is None:
        configure()
    assert _OUT_DIR is not None
    return _OUT_DIR


def event_path() -> Path:
    if _EVENT_PATH is None:
        configure()
    assert _EVENT_PATH is not None
    return _EVENT_PATH


def next_batch_id() -> int:
    global _BATCH_ID
    with _LOCK:
        _BATCH_ID += 1
        return _BATCH_ID


def _json_default(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        return dataclasses.asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, set):
        return sorted(obj)
    if hasattr(obj, "name") and obj.__class__.__module__ == "enum":
        return obj.name
    if hasattr(obj, "tolist"):
        try:
            data = obj.tolist()
            if isinstance(data, list) and len(data) > 64:
                return {"type": "tensor", "len": len(data), "head": data[:16]}
            return data
        except Exception:
            pass
    if hasattr(obj, "shape"):
        return {
            "type": obj.__class__.__name__,
            "shape": [int(x) for x in getattr(obj, "shape", [])],
            "dtype": str(getattr(obj, "dtype", "")),
        }
    return str(obj)


def write_event(event: str, **payload: Any) -> None:
    if os.getenv("HISIM_SGLANG_CMP_ENABLE", "1") == "0":
        return
    ts = time.time()
    row = {
        "schema": SCHEMA_VERSION,
        "source": _SOURCE,
        "event": event,
        "ts": ts,
        "ts_ns": time.time_ns(),
        **payload,
    }
    line = json.dumps(row, default=_json_default, ensure_ascii=False, sort_keys=True)
    with _LOCK:
        path = event_path()
        with path.open("a", encoding="utf-8") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                f.write(line + "\n")
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def load_jsonl(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    rows: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    pending = ""
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if pending:
                line = pending + line
                pending = ""
            pos = 0
            while pos < len(line):
                while pos < len(line) and line[pos].isspace():
                    pos += 1
                if pos >= len(line):
                    break
                try:
                    row, end = decoder.raw_decode(line, pos)
                except json.JSONDecodeError:
                    pending = line[pos:]
                    break
                if isinstance(row, dict):
                    rows.append(row)
                pos = end
    return rows


def dump_jsonl(path: str | os.PathLike[str], rows: Iterable[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def rank_info(obj: Any) -> dict[str, int]:
    return {
        "tp": int(getattr(obj, "tp_rank", 0) or 0),
        "dp": int(getattr(obj, "dp_rank", 0) or getattr(obj, "attn_dp_rank", 0) or 0),
        "pp": int(getattr(obj, "pp_rank", 0) or 0),
        "ep": int(getattr(obj, "moe_ep_rank", 0) or 0),
    }


def forward_mode_name(batch: Any) -> str:
    mode = getattr(batch, "forward_mode", None)
    if mode is None:
        return "UNKNOWN"
    return getattr(mode, "name", str(mode))


def _safe_len(value: Any) -> int:
    try:
        return len(value)
    except Exception:
        return 0


def request_summary(req: Any, mode: str | None = None) -> dict[str, Any]:
    prefix_len = _safe_len(getattr(req, "prefix_indices", []))
    output_len = _safe_len(getattr(req, "output_ids", []))
    origin_input_ids = getattr(req, "origin_input_ids", None)
    if origin_input_ids is None:
        origin_input_ids = getattr(req, "input_ids", None)
    if origin_input_ids is None:
        origin_input_ids = []
    fill_ids = getattr(req, "fill_ids", None)
    if fill_ids is None:
        fill_ids = []
    mode_upper = (mode or "").upper()

    if "DECODE" in mode_upper:
        input_length = 1
    else:
        input_length = getattr(req, "extend_input_len", None)
        if input_length is None:
            input_length = max(_safe_len(fill_ids) - prefix_len, 0)
        if input_length == 0:
            input_length = _safe_len(origin_input_ids)

    return {
        "rid": getattr(req, "rid", ""),
        "input_length": int(input_length or 0),
        "origin_input_length": _safe_len(origin_input_ids),
        "output_length_so_far": output_len,
        "past_kv_length": int(prefix_len + output_len),
        "prefix_len": prefix_len,
        "cached_tokens": int(getattr(req, "cached_tokens", 0) or 0),
        "req_pool_idx": getattr(req, "req_pool_idx", None),
        "finished": bool(req.finished()) if hasattr(req, "finished") else False,
    }


def batch_summary(batch: Any) -> dict[str, Any]:
    mode = forward_mode_name(batch)
    reqs_value = getattr(batch, "reqs", None)
    reqs = list(reqs_value) if reqs_value is not None else []
    requests = [request_summary(req, mode) for req in reqs]
    request_info = [[r["input_length"], r["past_kv_length"]] for r in requests]
    seq_lens_cpu = getattr(batch, "seq_lens_cpu", None)
    request_info_source = "request_object"
    if "DECODE" in mode.upper() and seq_lens_cpu is not None:
        normalized = normalize_decode_request_info(request_info, seq_lens_cpu)
        if normalized != request_info:
            request_info_source = "seq_lens_cpu_minus_current_decode_token"
            request_info = normalized
            for request, (_, past_kv_length) in zip(requests, request_info):
                request["past_kv_length"] = past_kv_length
    return {
        "mode": mode,
        "batch_size": len(reqs),
        "requests": requests,
        "request_info": request_info,
        "request_info_source": request_info_source,
        "extend_num_tokens": getattr(batch, "extend_num_tokens", None),
        "seq_lens_cpu": _json_default(seq_lens_cpu) if seq_lens_cpu is not None else None,
    }


def allocator_snapshot(allocator: Any) -> dict[str, Any]:
    snap = {
        "class": allocator.__class__.__name__,
        "size": getattr(allocator, "size", None),
        "page_size": getattr(allocator, "page_size", None),
    }
    for name in ("available_size", "full_available_size", "swa_available_size"):
        method = getattr(allocator, name, None)
        if callable(method):
            try:
                snap[name] = method()
            except Exception as exc:
                snap[name] = f"error:{exc}"
    for name in ("free_pages", "release_pages", "free_slots"):
        value = getattr(allocator, name, None)
        if value is not None:
            snap[f"{name}_len"] = _safe_len(value)
    return snap


def cuda_memory_snapshot() -> dict[str, Any]:
    try:
        import torch

        if not torch.cuda.is_available():
            return {"cuda_available": False}
        device = torch.cuda.current_device()
        return {
            "cuda_available": True,
            "device": int(device),
            "allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "reserved_bytes": int(torch.cuda.memory_reserved(device)),
            "max_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "max_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        }
    except Exception as exc:
        return {"cuda_available": False, "error": str(exc)}


def write_summary(name: str, data: dict[str, Any]) -> Path:
    p = out_dir() / name
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    return p
