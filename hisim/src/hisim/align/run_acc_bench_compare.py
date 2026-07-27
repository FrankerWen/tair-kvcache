#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import requests


SCRIPT_DIR = Path(__file__).parent.resolve()
METRIC_KEYS = [
    "mean_ttft_ms",
    "mean_tpot_ms",
    "mean_itl_ms",
    "mean_e2e_latency_ms",
    "input_throughput",
]


def env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def env_str(name: str, default: str) -> str:
    return os.environ.get(name, default)


def is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def load_vocab_size(model_dir: Path) -> int:
    config_path = model_dir / "config.json"
    if not config_path.exists():
        return 32000
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    return int(config.get("vocab_size", 32000))


def model_ready(model_dir: Path) -> bool:
    return (
        (model_dir / "config.json").exists()
        and (model_dir / "tokenizer.json").exists()
        and (model_dir / "tokenizer_config.json").exists()
        and (model_dir / "modeling_deepseek.py").exists()
    )


def prepare_model(args: argparse.Namespace, env: dict[str, str]) -> None:
    model_dir = Path(args.model_dir)
    if not args.force_prepare_model and model_ready(model_dir):
        return
    model_src = Path(args.model_src)
    if not model_src.exists():
        raise RuntimeError(
            f"Model cache is missing/incomplete and MODEL_SRC does not exist: {model_src}"
        )
    cmd = [
        args.python,
        str(SCRIPT_DIR / "prepare_deepseek_min_config.py"),
        "--source",
        str(model_src),
        "--dest",
        str(model_dir),
        "--num-hidden-layers",
        str(args.num_layers),
        "--max-position-embeddings",
        str(args.max_position_embeddings),
    ]
    subprocess.run(cmd, cwd=str(SCRIPT_DIR), env=env, check=True)


def token_id(seed: int, max_token_id: int) -> int:
    return 1 + (seed % max(max_token_id, 1))


def build_arrival_timestamps_s(
    *, method_key: str, num_prompts: int, request_rate: float, seed: int
) -> list[float]:
    if method_key == "single_batch" or request_rate == float("inf"):
        return [0.0 for _ in range(num_prompts)]
    if request_rate <= 0:
        raise ValueError("--request-rate must be positive for rps ACC bench")
    rng = random.Random(seed)
    timestamps = []
    cur_s = 0.0
    for idx in range(num_prompts):
        timestamps.append(cur_s)
        if idx != num_prompts - 1:
            cur_s += rng.expovariate(request_rate)
    return timestamps


def write_hisim_collection_dataset(args: argparse.Namespace, out_path: Path) -> dict:
    vocab_size = load_vocab_size(Path(args.model_dir))
    max_token_id = max(vocab_size - 1, 1)
    shared_prefix = [
        token_id(args.token_base + idx, max_token_id)
        for idx in range(args.prefix_len)
    ]
    suffix_len = args.input_len - args.prefix_len
    if suffix_len < 0:
        raise ValueError("--prefix-len must be <= --input-len")

    timestamps_s = build_arrival_timestamps_s(
        method_key=args.method_key,
        num_prompts=args.num_prompts,
        request_rate=args.request_rate,
        seed=args.seed,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for req_idx in range(args.num_prompts):
            suffix_base = args.token_base + 100_000 + req_idx * max(suffix_len, 1)
            suffix = [
                token_id(suffix_base + offset, max_token_id)
                for offset in range(suffix_len)
            ]
            row = {
                "rid": f"{args.request_id_prefix}_{req_idx:06d}",
                "timestamp": timestamps_s[req_idx],
                "input_length": args.input_len,
                "output_length": args.output_len,
                "input_ids": shared_prefix + suffix,
                "output_ids": [],
                "final_prefix_cache_len": args.prefix_len,
            }
            f.write(json.dumps(row, sort_keys=True) + "\n")

    return {
        "path": str(out_path),
        "num_prompts": args.num_prompts,
        "input_len": args.input_len,
        "output_len": args.output_len,
        "prefix_len": args.prefix_len,
        "timestamp_unit": "s",
        "first_timestamp_s": timestamps_s[0] if timestamps_s else None,
        "last_timestamp_s": timestamps_s[-1] if timestamps_s else None,
        "request_rate": "inf" if args.request_rate == float("inf") else args.request_rate,
        "seed": args.seed,
        "token_base": args.token_base,
        "request_id_prefix": args.request_id_prefix,
        "vocab_size": vocab_size,
    }


def summarize_hisim_collection_dataset(args: argparse.Namespace, path: Path) -> dict:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if isinstance(row, dict):
                    rows.append(row)
    if len(rows) != args.num_prompts:
        raise RuntimeError(
            f"Reusable dataset row count mismatch: {path}: "
            f"rows={len(rows)}, expected={args.num_prompts}"
        )

    input_lens = [row.get("input_length") or len(row.get("input_ids") or []) for row in rows]
    output_lens = [row.get("output_length") for row in rows]
    expected_rids = {f"{args.request_id_prefix}_{idx:06d}" for idx in range(args.num_prompts)}
    actual_rids = {str(row.get("rid")) for row in rows}
    if any(value != args.input_len for value in input_lens):
        raise RuntimeError(f"Reusable dataset input length mismatch: {path}")
    if any(value != args.output_len for value in output_lens):
        raise RuntimeError(f"Reusable dataset output length mismatch: {path}")
    if actual_rids != expected_rids:
        missing = sorted(expected_rids - actual_rids)[:3]
        extra = sorted(actual_rids - expected_rids)[:3]
        raise RuntimeError(
            f"Reusable dataset rid set mismatch: {path}: missing={missing}, extra={extra}"
        )

    timestamps = [row.get("timestamp") for row in rows]
    prefix_lens = [row.get("final_prefix_cache_len", args.prefix_len) for row in rows]
    vocab_size = load_vocab_size(Path(args.model_dir))
    return {
        "path": str(path),
        "source": "reused_raw_lead_dataset",
        "num_prompts": len(rows),
        "input_len": args.input_len,
        "output_len": args.output_len,
        "prefix_len": args.prefix_len,
        "observed_prefix_lens": sorted({int(v or 0) for v in prefix_lens}),
        "timestamp_unit": "s",
        "first_timestamp_s": timestamps[0] if timestamps else None,
        "last_timestamp_s": timestamps[-1] if timestamps else None,
        "request_rate": "inf" if args.request_rate == float("inf") else args.request_rate,
        "seed": args.seed,
        "token_base": args.token_base,
        "request_id_prefix": args.request_id_prefix,
        "vocab_size": vocab_size,
    }


def common_env(args: argparse.Namespace) -> dict[str, str]:
    env = dict(os.environ)
    pythonpath_parts = [
        str(SCRIPT_DIR),
        args.compare_package_root,
        str(Path(args.hisim_root) / "src"),
        str(Path(args.sglang_root) / "python"),
    ]
    existing_pythonpath = env.get("PYTHONPATH")
    if existing_pythonpath:
        pythonpath_parts.append(existing_pythonpath)
    env["PYTHONPATH"] = ":".join(pythonpath_parts)
    env["PYTHONDONTWRITEBYTECODE"] = env.get("PYTHONDONTWRITEBYTECODE", "1")
    cache_root = args.cache_root
    env["XDG_CACHE_HOME"] = env.get("XDG_CACHE_HOME", f"{cache_root}/xdg")
    env["HF_HOME"] = env.get("HF_HOME", f"{cache_root}/hf")
    env["HF_HUB_CACHE"] = env.get("HF_HUB_CACHE", f"{env['HF_HOME']}/hub")
    env["HF_MODULES_CACHE"] = env.get("HF_MODULES_CACHE", f"{env['HF_HOME']}/modules")
    env["TORCH_HOME"] = env.get("TORCH_HOME", f"{cache_root}/torch")
    env["TRITON_CACHE_DIR"] = env.get("TRITON_CACHE_DIR", f"{cache_root}/triton")
    env["FLASHINFER_WORKSPACE_BASE"] = env.get(
        "FLASHINFER_WORKSPACE_BASE", f"{cache_root}/flashinfer"
    )
    env["FLASHINFER_CUBIN_DIR"] = env.get(
        "FLASHINFER_CUBIN_DIR",
        f"{env['FLASHINFER_WORKSPACE_BASE']}/.cache/flashinfer/cubins",
    )
    env["FLASHINFER_DISABLE_VERSION_CHECK"] = env.get(
        "FLASHINFER_DISABLE_VERSION_CHECK", "1"
    )
    env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    env["SGLANG_ENABLE_JIT_DEEPGEMM"] = str(args.sglang_enable_jit_deepgemm)
    env["SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM"] = str(
        args.sglang_batch_invariant_ops_enable_mm_deepgemm
    )
    return env


def clean_real_env(env: dict[str, str]) -> dict[str, str]:
    out = dict(env)
    for name in list(out):
        if name.startswith("SGLANG_HISIM_TRACE_"):
            out.pop(name, None)
    out.pop("HISIM_OUTPUT_DIR", None)
    out.pop("HISIM_CONFIG_PATH", None)
    out.pop("HISIM_SGLANG_CMP_OUT_DIR", None)
    return out


def base_server_args(args: argparse.Namespace, port: int) -> list[str]:
    cmd = [
        "--model-path",
        args.model_dir,
        "--host",
        args.host,
        "--port",
        str(port),
        "--tp-size",
        str(args.tp_size),
        "--load-format",
        args.load_format,
        "--trust-remote-code",
        "--skip-server-warmup",
        "--mem-fraction-static",
        str(args.mem_fraction_static),
        "--max-total-tokens",
        str(args.max_total_tokens),
        "--chunked-prefill-size",
        str(args.chunked_prefill_size),
    ]
    if args.disable_overlap_schedule:
        cmd.append("--disable-overlap-schedule")
    if args.disable_cuda_graph:
        cmd.append("--disable-cuda-graph")
    else:
        cmd.extend(["--cuda-graph-max-bs", str(args.cuda_graph_max_bs)])
    if args.sglang_ep_dispatch_algorithm:
        cmd.extend(["--ep-dispatch-algorithm", args.sglang_ep_dispatch_algorithm])
    if args.init_expert_location:
        cmd.extend(["--init-expert-location", args.init_expert_location])
    if args.expert_distribution_recorder_mode:
        cmd.extend(
            [
                "--expert-distribution-recorder-mode",
                args.expert_distribution_recorder_mode,
            ]
        )
    if args.expert_distribution_recorder_buffer_size:
        cmd.extend(
            [
                "--expert-distribution-recorder-buffer-size",
                str(args.expert_distribution_recorder_buffer_size),
            ]
        )
    if args.enable_expert_distribution_metrics:
        cmd.append("--enable-expert-distribution-metrics")
    if args.sglang_disable_shared_experts_fusion:
        cmd.append("--disable-shared-experts-fusion")
    return cmd


def write_sim_config(args: argparse.Namespace, path: Path) -> None:
    predictor_config = {
        "name": "aiconfigurator",
        "model_path": args.model_dir,
        "database_path": args.aic_database_path or None,
        "database_mode": args.aic_database_mode,
        "device_name": args.aic_device_name or None,
        "prefill_scale_factor": args.aic_prefill_scale_factor,
        "decode_scale_factor": args.aic_decode_scale_factor,
        "workload_distribution": args.aic_workload_distribution,
        "strict_workload_distribution": args.aic_strict_workload_distribution,
        "ignore_oom_sign": True,
    }
    if args.aic_moe_backend:
        predictor_config["moe_backend"] = args.aic_moe_backend
    config = {
        "platform": {
            "accelerator": {"name": args.aic_sim_accelerator_name},
            "disk_read_bandwidth_gb": args.sim_disk_read_bandwidth_gb,
            "disk_write_bandwidth_gb": args.sim_disk_write_bandwidth_gb,
            "memory_read_bandwidth_gb": args.sim_memory_read_bandwidth_gb,
            "memory_write_bandwidth_gb": args.sim_memory_write_bandwidth_gb,
        },
        "predictor": predictor_config,
        "scheduler": {
            "tp_size": args.tp_size,
            "ep_size": args.ep_size,
            "dp_size": args.dp_size,
            "data_type": args.sim_data_type,
            "kv_cache_data_type": args.sim_kv_cache_data_type,
            "backend_name": "sglang",
            "backend_version": args.aic_backend_version,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def launch_server(cmd: list[str], env: dict[str, str], log_path: Path) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(SCRIPT_DIR),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
    finally:
        log_file.close()
    return proc


def stop_process(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=15)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    proc.wait(timeout=10)


def url_ok(url: str, timeout_s: float = 2.0) -> bool:
    try:
        with urlopen(url, timeout=timeout_s) as resp:
            return 200 <= resp.status < 500
    except (URLError, TimeoutError, OSError):
        return False


def log_has_ready_signal(log_path: Path) -> bool:
    if not log_path.exists():
        return False
    try:
        text = "\n".join(log_path.read_text(errors="ignore").splitlines()[-200:])
    except OSError:
        return False
    return (
        "The server is fired up and ready" in text
        or "Application startup complete" in text
        or "Uvicorn running" in text
    )


def wait_for_server(proc: subprocess.Popen, host: str, port: int, log_path: Path, timeout_s: int) -> None:
    deadline = time.time() + timeout_s
    server_info_url = f"http://{host}:{port}/server_info"
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = ""
            if log_path.exists():
                tail = "\n".join(log_path.read_text(errors="ignore").splitlines()[-80:])
            raise RuntimeError(f"Server exited before ready. Log tail:\n{tail}")
        if log_has_ready_signal(log_path):
            return
        if url_ok(server_info_url, timeout_s=1.0):
            return
        time.sleep(1)
    tail = ""
    if log_path.exists():
        tail = "\n".join(log_path.read_text(errors="ignore").splitlines()[-80:])
    raise RuntimeError(f"Timed out waiting for server on {host}:{port}. Log tail:\n{tail}")


def build_bench_client_cmd(
    *,
    args: argparse.Namespace,
    bench_mode: str,
    port: int,
    warmup_requests: int,
    output_file: Path,
    request_id_prefix: str | None = None,
    warmup_rid_prefix: str | None = None,
) -> list[str]:
    return [
        args.python,
        "-m",
        "hisim.simulation.bench_serving",
        "--bench-mode",
        bench_mode,
        "--backend",
        "sglang",
        "--host",
        args.host,
        "--port",
        str(port),
        "--model",
        args.model_dir,
        "--tokenizer",
        args.model_dir,
        "--dataset-name",
        "hisim-collection",
        "--dataset-path",
        str(args.dataset_path),
        "--num-prompts",
        str(args.num_prompts),
        "--request-rate",
        "inf" if args.request_rate == float("inf") else str(args.request_rate),
        "--warmup-requests",
        str(warmup_requests),
        "--request-id-prefix",
        request_id_prefix or args.request_id_prefix,
        "--warmup-rid-prefix",
        warmup_rid_prefix or args.warmup_rid_prefix,
        "--use-trace-timestamps",
        "--disable-tqdm",
        "--output-details",
        "--seed",
        str(args.seed),
        "--output-file",
        str(output_file),
    ]


def run_bench_client(
    *,
    args: argparse.Namespace,
    bench_mode: str,
    port: int,
    warmup_requests: int,
    output_file: Path,
    stdout_log: Path,
    env: dict[str, str],
) -> list[str]:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    if output_file.exists():
        output_file.unlink()
    cmd = build_bench_client_cmd(
        args=args,
        bench_mode=bench_mode,
        port=port,
        warmup_requests=warmup_requests,
        output_file=output_file,
    )
    if args.acc_bench_flush_cache:
        cmd.append("--flush-cache")
    stdout_log.parent.mkdir(parents=True, exist_ok=True)
    with stdout_log.open("w", encoding="utf-8") as f:
        subprocess.run(
            cmd,
            cwd=str(SCRIPT_DIR),
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=args.acc_bench_client_timeout,
            check=True,
        )
    return cmd


def run_manual_real_warmup(args: argparse.Namespace) -> None:
    if args.acc_real_warmup_requests <= 0:
        return
    vocab_size = load_vocab_size(Path(args.model_dir))
    max_token_id = max(vocab_size - 1, 1)
    url = f"http://{args.host}:{args.real_port}/generate"
    output_len = min(max(args.output_len, 1), 32)
    for warmup_idx in range(args.acc_real_warmup_requests):
        base = args.token_base + 9_000_000 + warmup_idx * max(args.input_len, 1)
        input_ids = [
            token_id(base + offset, max_token_id)
            for offset in range(args.input_len)
        ]
        payload = {
            "input_ids": input_ids,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": output_len,
                "ignore_eos": True,
            },
            "stream": True,
            "return_logprob": False,
            "logprob_start_len": -1,
        }
        with requests.post(
            url,
            json=payload,
            stream=True,
            timeout=(5, args.acc_bench_client_timeout),
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line and line.strip() == b"data: [DONE]":
                    break


def latest_jsonl(path: Path) -> dict:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise RuntimeError(f"No JSON rows found in {path}")
    return rows[-1]


DETAIL_FIELD_KEYS = {
    "e2e_latencies",
    "errors",
    "generated_texts",
    "input_lens",
    "itls",
    "output_lens",
    "per_request_metrics",
    "rids",
    "start_time_unix",
    "ttfts",
}


def bench_metrics_summary(metrics: dict, *, time_domain: str, source_jsonl: Path) -> dict:
    """Keep ACC JSON summaries scalar-only; detailed arrays stay in JSONL."""
    omitted_fields = sorted(k for k in DETAIL_FIELD_KEYS if k in metrics)
    scalar_view = {
        key: value
        for key, value in metrics.items()
        if key not in DETAIL_FIELD_KEYS
    }
    scalar_view.update(
        {
            "schema": "hisim_acc_bench_metrics_summary.v1",
            "time_domain": time_domain,
            "metric_source": "hisim.simulation.bench_serving",
            "source_jsonl": str(source_jsonl),
            "omitted_detail_fields": omitted_fields,
            "detail_fields_note": (
                "Per-request arrays and wall-clock client details are intentionally "
                "omitted from this JSON summary. Use source_jsonl for raw audit data."
            ),
        }
    )
    return scalar_view


def _all_equal(values, expected) -> bool:
    if not isinstance(values, list) or not values:
        return False
    return all(value == expected for value in values)


def validate_reusable_raw_metrics(args: argparse.Namespace, metrics: dict, path: Path) -> None:
    problems = []
    completed = metrics.get("completed")
    if completed != args.num_prompts:
        problems.append(f"completed={completed!r}, expected {args.num_prompts}")

    input_lens = metrics.get("input_lens")
    if input_lens is not None and not _all_equal(input_lens, args.input_len):
        problems.append(f"input_lens do not all equal {args.input_len}")
    total_input_tokens = metrics.get("total_input_tokens")
    expected_input_tokens = args.num_prompts * args.input_len
    if total_input_tokens is not None and total_input_tokens != expected_input_tokens:
        problems.append(
            f"total_input_tokens={total_input_tokens!r}, expected {expected_input_tokens}"
        )

    output_lens = metrics.get("output_lens")
    if output_lens is not None and not _all_equal(output_lens, args.output_len):
        problems.append(f"output_lens do not all equal {args.output_len}")
    total_output_tokens = metrics.get("total_output_tokens")
    expected_output_tokens = args.num_prompts * args.output_len
    if total_output_tokens is not None and total_output_tokens != expected_output_tokens:
        problems.append(
            f"total_output_tokens={total_output_tokens!r}, expected {expected_output_tokens}"
        )

    rids = metrics.get("rids")
    if isinstance(rids, list) and rids:
        expected_rids = {f"{args.request_id_prefix}_{idx:06d}" for idx in range(args.num_prompts)}
        actual_rids = set(rids)
        if actual_rids != expected_rids:
            missing = sorted(expected_rids - actual_rids)[:3]
            extra = sorted(actual_rids - expected_rids)[:3]
            problems.append(f"rid set mismatch, missing={missing}, extra={extra}")

    for key in METRIC_KEYS:
        if not is_finite_number(metrics.get(key)):
            problems.append(f"{key} is missing or non-finite")

    if problems:
        joined = "; ".join(problems)
        raise RuntimeError(f"Reusable raw metrics are not compatible with this ACC workload: {path}: {joined}")


def metric_mape(baseline, prediction) -> float | None:
    if not is_finite_number(baseline) or not is_finite_number(prediction):
        return None
    baseline_f = float(baseline)
    if baseline_f == 0:
        return 0.0 if float(prediction) == 0.0 else None
    return abs(float(prediction) - baseline_f) / abs(baseline_f) * 100.0


def build_mape_report(
    *,
    args: argparse.Namespace,
    raw_metrics: dict,
    sim_metrics: dict,
    dataset_info: dict,
    raw_output: Path,
    sim_output: Path,
    prediction: str = "hisim_aic",
) -> dict:
    metrics = {}
    mape_values = []
    baseline = "raw"
    for key in METRIC_KEYS:
        base_value = raw_metrics.get(key)
        pred_value = sim_metrics.get(key)
        mape = metric_mape(base_value, pred_value)
        if mape is not None:
            mape_values.append(mape)
        metrics[key] = {
            baseline: base_value,
            prediction: pred_value,
            "mape_percent": mape,
        }
    return {
        "schema": "hisim_acc_bench_compare.v2",
        "baseline": baseline,
        "prediction": prediction,
        "baseline_time_domain": "bench_serving_client",
        "prediction_time_domain": "bench_serving_simulation",
        "metric_source": "hisim.simulation.bench_serving_jsonl",
        "mean_mape_percent": sum(mape_values) / len(mape_values) if mape_values else None,
        "metrics": metrics,
        "workload": {
            "method": args.method_key,
            "point": args.point,
            "input_len": args.input_len,
            "output_len": args.output_len,
            "prefix_len": args.prefix_len,
            "num_prompts": args.num_prompts,
            "request_rate": "inf" if args.request_rate == float("inf") else args.request_rate,
            "uses_trace_timestamps": True,
        },
        "dataset": dataset_info,
        "completed": {
            baseline: raw_metrics.get("completed"),
            prediction: sim_metrics.get("completed"),
        },
        "artifacts": {
            "raw_output_jsonl": str(raw_output),
            f"{prediction}_output_jsonl": str(sim_output),
            "real_output_jsonl": str(raw_output),
            "simulation_output_jsonl": str(sim_output),
            "raw_reuse_source": str(args.reuse_raw_output) if args.reuse_raw_output else None,
        },
    }


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def make_run_command_manifest(args: argparse.Namespace, dataset_info: dict) -> dict:
    return {
        "schema": "hisim_acc_bench_run_commands.v2",
        "cwd": str(SCRIPT_DIR),
        "dataset": dataset_info,
        "commands": {},
        "steps": {},
    }


def record_command(
    manifest: dict,
    name: str,
    command: list[str] | None,
    *,
    ran: bool,
    reason: str | None = None,
    **extra,
) -> None:
    if command is not None:
        manifest["commands"][name] = command
        # Keep the v1 top-level command keys for quick grepping and old notebooks.
        manifest[name] = command
    step = {"ran": ran}
    if command is not None:
        step["command"] = command
    if reason:
        step["reason"] = reason
    step.update({k: v for k, v in extra.items() if v is not None})
    manifest["steps"][name] = step


def trace_replay_batches_path(args: argparse.Namespace) -> Path:
    return Path(args.run_root) / "hisim_real" / "trace_replay_batches.json"


def actual_overlap_enabled(run_root: Path) -> bool | None:
    path = run_root / "actual" / "events.jsonl"
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if row.get("event") == "collect_config":
                    return not bool(row.get("disable_overlap_schedule", True))
    except OSError:
        return None
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ACC bench_serving-compatible real-vs-HiSim comparison."
    )
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--method-key", required=True, choices=["single_batch", "rps"])
    parser.add_argument("--scenario-key", required=True)
    parser.add_argument("--point", type=int, required=True)
    parser.add_argument("--input-len", type=int, required=True)
    parser.add_argument("--output-len", type=int, required=True)
    parser.add_argument("--prefix-len", type=int, default=0)
    parser.add_argument("--num-prompts", type=int, required=True)
    parser.add_argument("--request-rate", type=float, required=True)
    parser.add_argument("--seed", type=int, default=int(env_str("ACC_BENCH_SEED", "1")))
    parser.add_argument("--token-base", type=int, default=int(env_str("GENERATE_TOKEN_BASE", "1000")))
    parser.add_argument("--request-id-prefix", default=env_str("BENCH_REQUEST_ID_PREFIX", "acc_bench"))
    parser.add_argument("--warmup-rid-prefix", default=env_str("ACC_BENCH_WARMUP_RID_PREFIX", "acc_bench_warmup"))
    parser.add_argument("--host", default=env_str("HOST", "127.0.0.1"))
    parser.add_argument("--real-port", type=int, default=int(env_str("ACC_BENCH_REAL_PORT", env_str("PORT", "31020"))))
    parser.add_argument("--sim-port", type=int, default=int(env_str("ACC_BENCH_SIM_PORT", "31022")))
    parser.add_argument("--raw-lead-port", type=int, default=int(env_str("RAW_PORT", "31021")))
    parser.add_argument("--python", default=env_str("PYTHON", "/workspace/hisim_align/hisim_sglang_align/.venv-hisim/bin/python"))
    parser.add_argument("--hisim-root", default=env_str("HISIM_ROOT", "/workspace/hisim_align/tair-kvcache/hisim"))
    parser.add_argument("--sglang-root", default=env_str("SGLANG_ROOT", "/workspace/hisim_align/sglang"))
    parser.add_argument("--compare-package-root", default=env_str("COMPARE_PACKAGE_ROOT", str(SCRIPT_DIR)))
    parser.add_argument("--align-runtime-root", default=env_str("ALIGN_RUNTIME_ROOT", "/workspace/hisim_align/hisim_sglang_align"))
    parser.add_argument("--model-src", default=env_str("MODEL_SRC", "/workspace/models/DeepSeek-V3"))
    parser.add_argument("--model-dir", default=env_str("MODEL_DIR", "/workspace/hisim_align/hisim_sglang_align/model_cache/DeepSeek-V3_layers6_maxpos163840"))
    parser.add_argument("--num-layers", type=int, default=int(env_str("NUM_LAYERS", "6")))
    parser.add_argument("--max-position-embeddings", type=int, default=int(env_str("MAX_POSITION_EMBEDDINGS", "163840")))
    parser.add_argument("--tp-size", type=int, default=int(env_str("TP_SIZE", "1")))
    parser.add_argument("--ep-size", type=int, default=int(env_str("EP_SIZE", "1")))
    parser.add_argument("--dp-size", type=int, default=int(env_str("DP_SIZE", "1")))
    parser.add_argument("--load-format", default=env_str("LOAD_FORMAT", "dummy"))
    parser.add_argument("--mem-fraction-static", default=env_str("MEM_FRACTION_STATIC", "0.70"))
    parser.add_argument("--max-total-tokens", default=env_str("MAX_TOTAL_TOKENS", "655360"))
    parser.add_argument("--chunked-prefill-size", default=env_str("CHUNKED_PREFILL_SIZE", "8192"))
    parser.add_argument("--cache-root", default=env_str("HISIM_SGLANG_CACHE_ROOT", "/tmp/hisim_sglang_cache"))
    parser.add_argument("--cuda-visible-devices", default=env_str("CUDA_VISIBLE_DEVICES", env_str("REAL_CUDA_VISIBLE_DEVICES", "4")))
    parser.add_argument("--server-ready-timeout", type=int, default=int(env_str("SERVER_READY_TIMEOUT", "180")))
    parser.add_argument("--acc-bench-client-timeout", type=int, default=int(env_str("ACC_BENCH_CLIENT_TIMEOUT", env_str("CLIENT_TIMEOUT", "180"))))
    parser.add_argument("--acc-real-warmup-requests", type=int, default=int(env_str("ACC_REAL_WARMUP_REQUESTS", env_str("RAW_SGLANG_WARMUP_REQUESTS", "3"))))
    parser.add_argument("--acc-sim-warmup-requests", type=int, default=int(env_str("ACC_SIM_WARMUP_REQUESTS", "0")))
    parser.add_argument("--acc-bench-flush-cache", action=argparse.BooleanOptionalAction, default=env_bool("ACC_BENCH_FLUSH_CACHE", False))
    parser.add_argument("--disable-overlap-schedule", action=argparse.BooleanOptionalAction, default=env_bool("DISABLE_OVERLAP_SCHEDULE", False))
    parser.add_argument("--disable-cuda-graph", action=argparse.BooleanOptionalAction, default=env_bool("DISABLE_CUDA_GRAPH", False))
    parser.add_argument("--cuda-graph-max-bs", default=env_str("CUDA_GRAPH_MAX_BS", "64"))
    parser.add_argument("--sglang-enable-jit-deepgemm", default=env_str("SGLANG_ENABLE_JIT_DEEPGEMM", "0"))
    parser.add_argument("--sglang-batch-invariant-ops-enable-mm-deepgemm", default=env_str("SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM", "0"))
    parser.add_argument("--sglang-ep-dispatch-algorithm", default=env_str("SGLANG_EP_DISPATCH_ALGORITHM", ""))
    parser.add_argument("--init-expert-location", default=env_str("INIT_EXPERT_LOCATION", ""))
    parser.add_argument("--expert-distribution-recorder-mode", default=env_str("EXPERT_DISTRIBUTION_RECORDER_MODE", ""))
    parser.add_argument("--expert-distribution-recorder-buffer-size", default=env_str("EXPERT_DISTRIBUTION_RECORDER_BUFFER_SIZE", ""))
    parser.add_argument("--enable-expert-distribution-metrics", action=argparse.BooleanOptionalAction, default=env_bool("ENABLE_EXPERT_DISTRIBUTION_METRICS", False))
    parser.add_argument("--sglang-disable-shared-experts-fusion", action=argparse.BooleanOptionalAction, default=env_bool("SGLANG_DISABLE_SHARED_EXPERTS_FUSION", False))
    parser.add_argument("--aic-sim-accelerator-name", default=env_str("AIC_SIM_ACCELERATOR_NAME", "NVIDIA H100 PCIe"))
    parser.add_argument("--aic-device-name", default=env_str("AIC_DEVICE_NAME", "h100_pcie"))
    parser.add_argument("--aic-database-mode", default=env_str("AIC_DATABASE_MODE", "HYBRID"))
    parser.add_argument("--aic-database-path", default=env_str("AIC_DATABASE_PATH", ""))
    parser.add_argument("--aic-workload-distribution", default=env_str("AIC_WORKLOAD_DISTRIBUTION", "balanced"))
    parser.add_argument(
        "--aic-strict-workload-distribution",
        action=argparse.BooleanOptionalAction,
        default=env_bool("AIC_STRICT_WORKLOAD_DISTRIBUTION", False),
        help="Require the requested MoE distribution and shape; never fall back.",
    )
    parser.add_argument("--aic-prefill-scale-factor", type=float, default=float(env_str("AIC_PREFILL_SCALE_FACTOR", "1.0")))
    parser.add_argument("--aic-decode-scale-factor", type=float, default=float(env_str("AIC_DECODE_SCALE_FACTOR", "1.0")))
    parser.add_argument("--aic-moe-backend", default=env_str("AIC_MOE_BACKEND", ""))
    parser.add_argument("--aic-backend-version", default=env_str("AIC_BACKEND_VERSION", "0.5.9"))
    parser.add_argument("--sim-disk-read-bandwidth-gb", type=float, default=float(env_str("SIM_DISK_READ_BANDWIDTH_GB", "4.0")))
    parser.add_argument("--sim-disk-write-bandwidth-gb", type=float, default=float(env_str("SIM_DISK_WRITE_BANDWIDTH_GB", "4.0")))
    parser.add_argument("--sim-memory-read-bandwidth-gb", type=float, default=float(env_str("SIM_MEMORY_READ_BANDWIDTH_GB", "64.0")))
    parser.add_argument("--sim-memory-write-bandwidth-gb", type=float, default=float(env_str("SIM_MEMORY_WRITE_BANDWIDTH_GB", "64.0")))
    parser.add_argument("--sim-data-type", default=env_str("SIM_DATA_TYPE", "FP16"))
    parser.add_argument("--sim-kv-cache-data-type", default=env_str("SIM_KV_CACHE_DATA_TYPE", "FP16"))
    parser.add_argument("--force-prepare-model", action=argparse.BooleanOptionalAction, default=env_bool("FORCE_PREPARE_MODEL", False))
    parser.add_argument(
        "--reuse-raw-output",
        type=Path,
        default=None,
        help="Reuse an existing bench_serving normal metrics JSONL as the ACC raw baseline.",
    )
    parser.add_argument(
        "--reuse-dataset-path",
        type=Path,
        default=None,
        help="Reuse the canonical raw-lead hisim-collection dataset instead of writing a new ACC dataset.",
    )
    parser.add_argument(
        "--hisim-only",
        action=argparse.BooleanOptionalAction,
        default=env_bool("ACC_BENCH_HISIM_ONLY", False),
        help="Only refresh the non-AIC HiSim actual-duration simulation artifact.",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    bench_root = Path(args.run_root) / "acc_bench"
    args.bench_root = bench_root
    args.real_dir = bench_root / "raw"
    args.hisim_dir = bench_root / "hisim"
    args.sim_dir = bench_root / "hisim_aic"
    args.compare_dir = bench_root / "compare"
    args.dataset_path = args.reuse_dataset_path or (bench_root / "dataset.jsonl")
    return args


def main() -> int:
    args = parse_args()
    env = common_env(args)
    prepare_model(args, env)

    if args.reuse_dataset_path:
        dataset_info = summarize_hisim_collection_dataset(args, Path(args.dataset_path))
    else:
        dataset_info = write_hisim_collection_dataset(args, Path(args.dataset_path))
    write_json(args.bench_root / "dataset_summary.json", dataset_info)

    raw_output = args.real_dir / "bench_metrics.jsonl"
    sim_output = args.sim_dir / "bench_metrics.jsonl"
    raw_proc: subprocess.Popen | None = None
    sim_proc: subprocess.Popen | None = None
    commands = make_run_command_manifest(args, dataset_info)

    if args.reuse_raw_output:
        raw_output = args.reuse_raw_output
        raw_metrics = latest_jsonl(raw_output)
        validate_reusable_raw_metrics(args, raw_metrics, raw_output)
        args.real_dir.mkdir(parents=True, exist_ok=True)
        raw_mirror_output = args.real_dir / "bench_metrics.jsonl"
        raw_mirror_output.write_text(
            json.dumps(raw_metrics, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (args.real_dir / "bench.stdout.log").write_text(
            f"[acc-bench] raw client not run; reused {raw_output}\n",
            encoding="utf-8",
        )
        (args.real_dir / "server.log").write_text(
            f"[acc-bench] raw server not launched; reused {raw_output}\n",
            encoding="utf-8",
        )
        write_json(
            args.real_dir / "reuse_raw.json",
            {
                "schema": "hisim_acc_bench_raw_reuse.v1",
                "source_metrics_jsonl": str(raw_output),
                "completed": raw_metrics.get("completed"),
                "workload": {
                    "input_len": args.input_len,
                    "output_len": args.output_len,
                    "num_prompts": args.num_prompts,
                    "request_rate": "inf" if args.request_rate == float("inf") else args.request_rate,
                    "request_id_prefix": args.request_id_prefix,
                },
            },
        )
        raw_lead_server_cmd = [
            args.python,
            "-m",
            "sglang.launch_server",
            *base_server_args(args, args.raw_lead_port),
        ]
        raw_lead_client_cmd = build_bench_client_cmd(
            args=args,
            bench_mode="normal",
            port=args.raw_lead_port,
            warmup_requests=args.acc_real_warmup_requests,
            output_file=raw_output,
            warmup_rid_prefix="raw_warmup",
        )
        if env_bool("RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP", True):
            raw_lead_client_cmd.append("--flush-cache")
        record_command(
            commands,
            "raw_reuse",
            [str(raw_output)],
            ran=True,
            source_metrics_jsonl=str(raw_output),
            source_dataset_path=str(args.dataset_path),
        )
        record_command(
            commands,
            "raw_server",
            raw_lead_server_cmd,
            ran=False,
            reason="raw baseline reused from canonical raw lead",
            source_metrics_jsonl=str(raw_output),
        )
        record_command(
            commands,
            "raw_client",
            raw_lead_client_cmd,
            ran=False,
            reason="raw baseline reused from canonical raw lead",
            source_metrics_jsonl=str(raw_output),
        )
        print(f"[acc-bench] reusing raw metrics from {raw_output}")
    else:
        try:
            real_env = clean_real_env(env)
            real_cmd = [
                args.python,
                "-m",
                "sglang.launch_server",
                *base_server_args(args, args.real_port),
            ]
            record_command(commands, "raw_server", real_cmd, ran=True)
            raw_proc = launch_server(real_cmd, real_env, args.real_dir / "server.log")
            wait_for_server(
                raw_proc,
                args.host,
                args.real_port,
                args.real_dir / "server.log",
                args.server_ready_timeout,
            )
            raw_client_cmd = run_bench_client(
                args=args,
                bench_mode="normal",
                port=args.real_port,
                warmup_requests=args.acc_real_warmup_requests,
                output_file=raw_output,
                stdout_log=args.real_dir / "bench.stdout.log",
                env=real_env,
            )
            record_command(commands, "raw_client", raw_client_cmd, ran=True)
        finally:
            stop_process(raw_proc)
        raw_metrics = latest_jsonl(raw_output)

    hisim_actual_metrics = None
    hisim_actual_output = args.hisim_dir / "bench_metrics.jsonl"
    hisim_trace_batches_path = trace_replay_batches_path(args)
    if args.method_key == "rps" and hisim_trace_batches_path.exists():
        hisim_config_path = args.hisim_dir / "sim_config.json"
        write_sim_config(args, hisim_config_path)
        hisim_output_dir = args.hisim_dir / "hisim_output"
        if hisim_output_dir.exists():
            shutil.rmtree(hisim_output_dir)
        hisim_env = dict(env)
        hisim_env["HISIM_OUTPUT_DIR"] = str(hisim_output_dir)
        hisim_env["HISIM_SGLANG_CMP_OUT_DIR"] = str(args.hisim_dir)
        hisim_env["HISIM_SGLANG_CMP_SOURCE"] = "hisim_acc_actual_duration"
        hisim_env["HISIM_CONFIG_PATH"] = str(hisim_config_path)
        hisim_env["HISIM_TRACE_REPLAY_BATCHES_PATH"] = str(hisim_trace_batches_path)
        hisim_env["HISIM_TRACE_REPLAY_FALLBACK_S"] = env_str("HISIM_TRACE_REPLAY_FALLBACK_S", "0.001")
        hisim_env["HISIM_TRACE_REPLAY_HOST_OVERHEAD_S"] = env_str("HISIM_TRACE_REPLAY_HOST_OVERHEAD_S", "0.0")
        overlap_enabled = actual_overlap_enabled(Path(args.run_root))
        if overlap_enabled is not None:
            hisim_env["HISIM_SGLANG_REPLAY_ENABLE_OVERLAP"] = "1" if overlap_enabled else "0"

        try:
            hisim_cmd = [
                args.python,
                "-m",
                "hisim.simulation.sglang.launch_server",
                *base_server_args(args, args.sim_port),
                "--sim-config-path",
                str(hisim_config_path),
            ]
            record_command(
                commands,
                "hisim_server",
                hisim_cmd,
                ran=True,
                trace_replay_batches_path=str(hisim_trace_batches_path),
                duration_source="actual",
            )
            sim_proc = launch_server(hisim_cmd, hisim_env, args.hisim_dir / "server.log")
            wait_for_server(
                sim_proc,
                args.host,
                args.sim_port,
                args.hisim_dir / "server.log",
                args.server_ready_timeout,
            )
            hisim_client_cmd = run_bench_client(
                args=args,
                bench_mode="simulation",
                port=args.sim_port,
                warmup_requests=args.acc_sim_warmup_requests,
                output_file=hisim_actual_output,
                stdout_log=args.hisim_dir / "bench.stdout.log",
                env=hisim_env,
            )
            record_command(
                commands,
                "hisim_client",
                hisim_client_cmd,
                ran=True,
                trace_replay_batches_path=str(hisim_trace_batches_path),
                duration_source="actual",
            )
        finally:
            stop_process(sim_proc)

        hisim_actual_metrics = latest_jsonl(hisim_actual_output)
        write_json(
            args.hisim_dir / "bench_metrics.json",
            bench_metrics_summary(
                hisim_actual_metrics,
                time_domain="bench_serving_simulation",
                source_jsonl=hisim_actual_output,
            ),
        )
        hisim_report = build_mape_report(
            args=args,
            raw_metrics=raw_metrics,
            sim_metrics=hisim_actual_metrics,
            dataset_info=dataset_info,
            raw_output=raw_output,
            sim_output=hisim_actual_output,
            prediction="hisim",
        )
        write_json(args.compare_dir / "acc_bench_hisim_mape.json", hisim_report)
        write_json(
            args.compare_dir / "hisim_summary.json",
            {
                "schema": "hisim_acc_bench_summary.v1",
                "mape_path": str(args.compare_dir / "acc_bench_hisim_mape.json"),
                "mean_mape_percent": hisim_report.get("mean_mape_percent"),
                "completed": hisim_report.get("completed"),
                "trace_replay_batches_path": str(hisim_trace_batches_path),
                "duration_source": "actual",
            },
        )
    else:
        record_command(
            commands,
            "hisim_client",
            None,
            ran=False,
            reason=(
                "only RPS ACC bench uses actual-duration HiSim simulation"
                if args.method_key != "rps"
                else f"missing trace replay batches: {hisim_trace_batches_path}"
            ),
        )

    if args.hisim_only:
        write_json(
            args.real_dir / "bench_metrics.json",
            bench_metrics_summary(
                raw_metrics,
                time_domain="bench_serving_client",
                source_jsonl=raw_output,
            ),
        )
        write_json(args.bench_root / "run_commands.json", commands)
        if hisim_actual_metrics is None:
            print(
                "[acc-bench] hisim-only requested, but the actual-duration "
                "HiSim simulation artifact was not generated."
            )
            return 1
        print(
            "[acc-bench] wrote "
            f"{args.compare_dir / 'acc_bench_hisim_mape.json'} "
            f"mean_mape={hisim_report.get('mean_mape_percent')}"
        )
        return 0

    sim_config_path = args.sim_dir / "sim_config.json"
    write_sim_config(args, sim_config_path)
    sim_output_dir = args.sim_dir / "hisim_output"
    if sim_output_dir.exists():
        shutil.rmtree(sim_output_dir)
    sim_env = dict(env)
    sim_env["HISIM_OUTPUT_DIR"] = str(sim_output_dir)
    sim_env["HISIM_SGLANG_CMP_OUT_DIR"] = str(args.sim_dir)
    sim_env["HISIM_CONFIG_PATH"] = str(sim_config_path)
    sim_env.setdefault("SGLANG_USE_CPU_ENGINE", os.environ.get("SGLANG_USE_CPU_ENGINE", "0"))
    try:
        sim_cmd = [
            args.python,
            "-m",
            "hisim.simulation.sglang.launch_server",
            *base_server_args(args, args.sim_port),
            "--sim-config-path",
            str(sim_config_path),
        ]
        record_command(commands, "hisim_aic_server", sim_cmd, ran=True)
        sim_proc = launch_server(sim_cmd, sim_env, args.sim_dir / "server.log")
        wait_for_server(
            sim_proc,
            args.host,
            args.sim_port,
            args.sim_dir / "server.log",
            args.server_ready_timeout,
        )
        sim_client_cmd = run_bench_client(
            args=args,
            bench_mode="simulation",
            port=args.sim_port,
            warmup_requests=args.acc_sim_warmup_requests,
            output_file=sim_output,
            stdout_log=args.sim_dir / "bench.stdout.log",
            env=sim_env,
        )
        record_command(commands, "hisim_aic_client", sim_client_cmd, ran=True)
    finally:
        stop_process(sim_proc)

    sim_metrics = latest_jsonl(sim_output)
    write_json(
        args.real_dir / "bench_metrics.json",
        bench_metrics_summary(
            raw_metrics,
            time_domain="bench_serving_client",
            source_jsonl=raw_output,
        ),
    )
    write_json(
        args.sim_dir / "bench_metrics.json",
        bench_metrics_summary(
            sim_metrics,
            time_domain="bench_serving_simulation",
            source_jsonl=sim_output,
        ),
    )
    report = build_mape_report(
        args=args,
        raw_metrics=raw_metrics,
        sim_metrics=sim_metrics,
        dataset_info=dataset_info,
        raw_output=raw_output,
        sim_output=sim_output,
    )
    write_json(args.compare_dir / "acc_bench_mape.json", report)
    write_json(
        args.compare_dir / "summary.json",
        {
            "schema": "hisim_acc_bench_summary.v1",
            "mape_path": str(args.compare_dir / "acc_bench_mape.json"),
            "mean_mape_percent": report.get("mean_mape_percent"),
            "completed": report.get("completed"),
        },
    )
    write_json(args.bench_root / "run_commands.json", commands)
    print(
        "[acc-bench] wrote "
        f"{args.compare_dir / 'acc_bench_mape.json'} "
        f"mean_mape={report.get('mean_mape_percent')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
