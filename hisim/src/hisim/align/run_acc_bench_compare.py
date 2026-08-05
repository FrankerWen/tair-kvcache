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
SIMULATION_FRAMEWORK_TOPOLOGY = {
    "tp_size": 1,
    "ep_size": 1,
    "dp_size": 1,
}


def env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def env_str(name: str, default: str) -> str:
    return os.environ.get(name, default)


def resolve_ingress_envelope_mode(
    method_key: str, configured_mode: str | None
) -> str:
    """Keep the historical RPS ingress projection unless explicitly overridden."""
    if configured_mode:
        if configured_mode not in {"off", "auto"}:
            raise ValueError(
                "ingress envelope mode must be 'off' or 'auto'; "
                f"got {configured_mode!r}"
            )
        return configured_mode
    return "auto" if method_key == "rps" else "off"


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
        "rids": [f"{args.request_id_prefix}_{idx:06d}" for idx in range(args.num_prompts)],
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
    rid_list = [str(row.get("rid")) for row in rows]
    actual_rids = set(rid_list)
    if any(value != args.input_len for value in input_lens):
        raise RuntimeError(f"Reusable dataset input length mismatch: {path}")
    if any(value != args.output_len for value in output_lens):
        raise RuntimeError(f"Reusable dataset output length mismatch: {path}")
    if len(actual_rids) != args.num_prompts or any(rid in {"", "None"} for rid in rid_list):
        raise RuntimeError(f"Reusable dataset RIDs must be non-empty and unique: {path}")

    timestamps = [row.get("timestamp") for row in rows]
    observed_prefix_lens = [
        row.get("final_prefix_cache_len")
        for row in rows
        if row.get("final_prefix_cache_len") is not None
    ]
    structural_prefix_lens = [
        row.get("shared_prefix_length", args.prefix_len) for row in rows
    ]
    vocab_size = load_vocab_size(Path(args.model_dir))
    summary = {
        "path": str(path),
        "source": "reused_raw_lead_dataset",
        "num_prompts": len(rows),
        "input_len": args.input_len,
        "output_len": args.output_len,
        "prefix_len": args.prefix_len,
        "structural_shared_prefix_lens": sorted(
            {int(v or 0) for v in structural_prefix_lens}
        ),
        "observed_prefix_lens": sorted({int(v or 0) for v in observed_prefix_lens}),
        "timestamp_unit": "s",
        "first_timestamp_s": timestamps[0] if timestamps else None,
        "last_timestamp_s": timestamps[-1] if timestamps else None,
        "request_rate": "inf" if args.request_rate == float("inf") else args.request_rate,
        "seed": args.seed,
        "token_base": args.token_base,
        "request_id_prefix": args.request_id_prefix,
        "vocab_size": vocab_size,
        "rids": rid_list,
    }
    manifest_path = path.with_suffix(".manifest.json")
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as stream:
            manifest = json.load(stream)
        from gsp_workload import compute_workload_sha256

        computed_sha256 = compute_workload_sha256(path)
        if manifest.get("workload_sha256") != computed_sha256:
            raise RuntimeError(
                "Reusable canonical workload SHA256 does not match its manifest: "
                f"{path}"
            )
        summary.update(
            {
                "workload_manifest_path": str(manifest_path),
                "workload_sha256": manifest.get("workload_sha256"),
                "content_sha256": manifest.get("content_sha256"),
                "arrival_base_sha256": manifest.get("arrival_base_sha256"),
                "order_policy": manifest.get("order_policy"),
                "num_groups": manifest.get("num_groups"),
                "prompts_per_group": manifest.get("prompts_per_group"),
                "content_seed": manifest.get("content_seed"),
                "order_seed": manifest.get("order_seed"),
                "arrival_seed": manifest.get("arrival_seed"),
            }
        )
    return summary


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


def enable_native_collection_env(
    args: argparse.Namespace, env: dict[str, str]
) -> dict[str, str]:
    out = dict(env)
    hook_root = str(
        Path(args.collection_hook_root)
        if args.collection_hook_root
        else Path(args.hisim_root) / "benchmark" / "collection" / "serving_hook"
    )
    hook_root_path = Path(hook_root)
    hook_hisim_src = (
        hook_root_path.parents[2] / "src"
        if len(hook_root_path.parents) >= 3
        else Path(args.hisim_root) / "src"
    )
    existing = out.get("PYTHONPATH", "")
    parts = [hook_root]
    if hook_hisim_src.exists():
        parts.append(str(hook_hisim_src))
    if existing:
        parts.append(existing)
    out["PYTHONPATH"] = ":".join(parts)
    out["HISIM_BENCHMARK_OUT_DIR"] = str(args.collection_export_dir)
    return out


def base_server_args(
    args: argparse.Namespace,
    port: int,
    *,
    tp_size: int | None = None,
    ep_size: int | None = None,
    dp_size: int | None = None,
) -> list[str]:
    framework_tp_size = args.tp_size if tp_size is None else tp_size
    framework_ep_size = args.ep_size if ep_size is None else ep_size
    framework_dp_size = args.dp_size if dp_size is None else dp_size
    cmd = [
        "--model-path",
        args.model_dir,
        "--host",
        args.host,
        "--port",
        str(port),
        "--tp-size",
        str(framework_tp_size),
        "--ep-size",
        str(framework_ep_size),
        "--dp-size",
        str(framework_dp_size),
        "--moe-a2a-backend",
        args.sglang_moe_a2a_backend,
        "--moe-runner-backend",
        args.sglang_moe_runner_backend,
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
        "--random-seed",
        str(args.sglang_random_seed),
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
    if args.sglang_enable_flashinfer_allreduce_fusion:
        cmd.append("--enable-flashinfer-allreduce-fusion")
    if args.ingress_envelope_mode == "auto":
        cmd.append("--enable-metrics")
    return cmd


def simulation_server_args(args: argparse.Namespace, port: int) -> list[str]:
    """Launch one CPU SGLang rank while the predictor models target topology."""
    return base_server_args(
        args,
        port,
        **SIMULATION_FRAMEWORK_TOPOLOGY,
    )


def simulation_server_env(env: dict[str, str]) -> dict[str, str]:
    """Keep formal HiSim simulation independent from physical GPU availability."""
    out = dict(env)
    out["SGLANG_USE_CPU_ENGINE"] = "1"
    out["CUDA_VISIBLE_DEVICES"] = ""
    out["REAL_CUDA_VISIBLE_DEVICES"] = ""
    out["FLASHINFER_DISABLE_VERSION_CHECK"] = "1"
    # A caller's physical multi-rank binding is incompatible with the official
    # single-rank simulation framework topology.
    out.pop("SGLANG_CPU_OMP_THREADS_BIND", None)
    return out


def resolve_acc_aic_runtime_config(args: argparse.Namespace) -> dict[str, object]:
    """Use the same actual-runtime contract as trace/AIC replay."""
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    from run_hisim_replay import resolve_aic_runtime_config

    return resolve_aic_runtime_config(args)


def write_sim_config(
    args: argparse.Namespace,
    path: Path,
    aic_runtime_config: dict[str, object],
) -> None:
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
        "module_kv_cache_data_type": aic_runtime_config[
            "module_kv_cache_data_type"
        ],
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
            "moe_a2a_backend": args.sglang_moe_a2a_backend,
            "moe_runner_backend": args.sglang_moe_runner_backend,
            "data_type": args.sim_data_type,
            "kv_cache_data_type": aic_runtime_config["kv_cache_data_type"],
            "attention_backend": aic_runtime_config["attention_backend"],
            "cuda_graph_enabled": aic_runtime_config["cuda_graph_enabled"],
            "cuda_graph_padding_enabled": aic_runtime_config[
                "cuda_graph_padding_enabled"
            ],
            "cuda_graph_batch_sizes": aic_runtime_config[
                "cuda_graph_batch_sizes"
            ],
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


def process_group_exists(pgid: int) -> bool:
    """Return whether the caller can still address process group *pgid*."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def live_process_group_members(pgid: int) -> list[int] | None:
    """Return live members, or ``None`` when /proc uses another PID namespace."""
    members: list[int] = []
    group_seen = False
    for stat_path in Path("/proc").glob("[0-9]*/stat"):
        try:
            raw = stat_path.read_text(encoding="utf-8")
            fields = raw.rsplit(")", 1)[1].split()
            state = fields[0]
            process_group = int(fields[2])
        except (IndexError, OSError, ValueError):
            continue
        if process_group != pgid:
            continue
        group_seen = True
        if state != "Z":
            members.append(int(stat_path.parent.name))
    if group_seen or not process_group_exists(pgid):
        return members
    return None


def process_group_has_live_members(pgid: int) -> bool:
    members = live_process_group_members(pgid)
    return process_group_exists(pgid) if members is None else bool(members)


def stop_process(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    pgid = proc.pid
    if not process_group_has_live_members(pgid):
        try:
            proc.wait(timeout=0)
        except (subprocess.TimeoutExpired, ChildProcessError):
            pass
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 15
    while process_group_has_live_members(pgid) and time.monotonic() < deadline:
        time.sleep(0.1)
    if not process_group_has_live_members(pgid):
        try:
            proc.wait(timeout=0)
        except (subprocess.TimeoutExpired, ChildProcessError):
            pass
        return
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 10
    while process_group_has_live_members(pgid) and time.monotonic() < deadline:
        time.sleep(0.1)
    remaining = live_process_group_members(pgid)
    try:
        proc.wait(timeout=0)
    except (subprocess.TimeoutExpired, ChildProcessError):
        pass
    if remaining:
        raise RuntimeError(
            f"server process group {pgid} did not exit after SIGKILL; "
            f"live members={remaining}"
        )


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
    cmd = [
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
    if bench_mode == "normal":
        # The ACC driver may intentionally export auto ingress settings for the
        # simulation client.  Keep those environment defaults from leaking into
        # the real baseline, whose client timestamps already include ingress.
        cmd.extend(
            [
                "--simulation-ingress-envelope-mode",
                "off",
                "--simulation-ingress-envelope-ms",
                "0",
            ]
        )
    if bench_mode == "simulation" and args.ingress_envelope_ms > 0:
        cmd.extend(
            [
                "--simulation-ingress-envelope-ms",
                str(args.ingress_envelope_ms),
                "--simulation-ingress-envelope-source",
                args.ingress_envelope_source,
            ]
        )
    if bench_mode == "simulation" and args.ingress_envelope_mode == "auto":
        cmd.extend(["--simulation-ingress-envelope-mode", "auto"])
        if args.ingress_profile_dir:
            cmd.extend(["--simulation-ingress-profile-dir", args.ingress_profile_dir])
        cmd.extend(["--simulation-ingress-probe-sizes", str(args.ingress_probe_sizes)])
        cmd.extend(["--simulation-ingress-probe-repeats", str(args.ingress_probe_repeats)])
    if getattr(args, "session_prefix_prewarm", False):
        workload_path = getattr(args, "workload_path", None) or args.dataset_path
        cmd.extend(
            [
                "--session-prefix-prewarm",
                "--session-prefix-prewarm-workload-path",
                str(workload_path),
                "--session-prefix-warmup-rid-prefix",
                getattr(
                    args,
                    "session_prefix_warmup_rid_prefix",
                    "session_prefix_warmup",
                ),
            ]
        )
    return cmd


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
    # The simulation server is freshly launched and already has an empty cache.
    # Its TP/EP control response can block after every rank finishes flushing,
    # so keep the explicit pre-benchmark flush on the real client only.
    if args.acc_bench_flush_cache and bench_mode == "normal":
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


def trigger_native_collection_export(
    args: argparse.Namespace, *, port: int, commands: dict
) -> dict:
    url = f"http://{args.host}:{port}/start_profile"
    response = requests.get(url, timeout=args.collection_profile_timeout)
    response.raise_for_status()
    payload: dict[str, object]
    try:
        payload = response.json()
    except Exception:
        payload = {"text": response.text[:1000]}
    record_command(
        commands,
        "real_collection_export",
        ["GET", url],
        ran=True,
        status_code=response.status_code,
        response=payload,
    )
    return {
        "schema": "hisim_acc_native_collection_export.v1",
        "url": url,
        "status_code": response.status_code,
        "response": payload,
    }


def materialize_real_collection_dataset(args: argparse.Namespace) -> Path:
    files = sorted(args.collection_export_dir.glob("*.requests.jsonl"))
    if not files:
        raise RuntimeError(
            "Native collection did not produce any *.requests.jsonl files under "
            f"{args.collection_export_dir}"
        )

    expected_rids = {
        f"{args.request_id_prefix}_{idx:06d}" for idx in range(args.num_prompts)
    }
    rows_by_rid: dict[str, dict] = {}
    duplicate_rids: set[str] = set()
    for path in files:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    continue
                rid = str(row.get("rid", ""))
                if rid not in expected_rids:
                    continue
                if rid in rows_by_rid:
                    duplicate_rids.add(rid)
                    continue
                rows_by_rid[rid] = row

    missing = sorted(expected_rids - set(rows_by_rid))
    if missing:
        raise RuntimeError(
            "Native collection is missing official ACC request rows: "
            f"missing_count={len(missing)}, examples={missing[:5]}"
        )

    def ts_key(row: dict) -> tuple[float, str]:
        raw_ts = row.get("created_time", row.get("timestamp", 0.0))
        try:
            ts = float(raw_ts)
        except Exception:
            ts = 0.0
        return (ts, str(row.get("rid", "")))

    rows = sorted(rows_by_rid.values(), key=ts_key)
    args.collection_dataset_path.parent.mkdir(parents=True, exist_ok=True)
    with args.collection_dataset_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    write_json(
        args.collection_dataset_path.with_suffix(".summary.json"),
        {
            "schema": "hisim_acc_real_collection_dataset.v1",
            "source_files": [str(path) for path in files],
            "dataset_path": str(args.collection_dataset_path),
            "num_rows": len(rows),
            "expected_rows": args.num_prompts,
            "duplicate_rids_ignored": sorted(duplicate_rids),
            "first_timestamp": rows[0].get("created_time", rows[0].get("timestamp")),
            "last_timestamp": rows[-1].get("created_time", rows[-1].get("timestamp")),
        },
    )
    return args.collection_dataset_path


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
        expected_rids = set(
            getattr(args, "expected_dataset_rids", None)
            or (
                f"{args.request_id_prefix}_{idx:06d}"
                for idx in range(args.num_prompts)
            )
        )
        actual_rids = set(rids)
        if actual_rids != expected_rids:
            missing = sorted(expected_rids - actual_rids)[:3]
            extra = sorted(actual_rids - expected_rids)[:3]
            problems.append(f"rid set mismatch, missing={missing}, extra={extra}")

    prewarm = metrics.get("session_prefix_prewarm")
    if getattr(args, "session_prefix_prewarm", False):
        if not isinstance(prewarm, dict):
            problems.append("session_prefix_prewarm evidence is missing")
        else:
            expected_groups = int(getattr(args, "num_groups", 0) or 0)
            if prewarm.get("request_count") != expected_groups:
                problems.append(
                    "session_prefix_prewarm request_count="
                    f"{prewarm.get('request_count')!r}, expected {expected_groups}"
                )
            if prewarm.get("successful_request_count") != expected_groups:
                problems.append(
                    "session_prefix_prewarm successful_request_count="
                    f"{prewarm.get('successful_request_count')!r}, "
                    f"expected {expected_groups}"
                )
    elif prewarm:
        problems.append("unexpected session_prefix_prewarm evidence")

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
    ingress_envelope: dict | None = None,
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
    report = {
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
    if ingress_envelope:
        report["ingress_envelope"] = ingress_envelope
    return report


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def make_run_command_manifest(args: argparse.Namespace, dataset_info: dict) -> dict:
    return {
        "schema": "hisim_acc_bench_run_commands.v2",
        "cwd": str(SCRIPT_DIR),
        "dataset": dataset_info,
        "topology": {
            "framework": {
                **SIMULATION_FRAMEWORK_TOPOLOGY,
                "device": "cpu",
            },
            "predictor": {
                "tp_size": args.tp_size,
                "ep_size": args.ep_size,
                "dp_size": args.dp_size,
            },
        },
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
    parser.add_argument(
        "--workload-path",
        type=Path,
        default=(Path(env_str("CANONICAL_WORKLOAD_PATH", "")) if env_str("CANONICAL_WORKLOAD_PATH", "") else None),
        help="Canonical GSP JSONL consumed unchanged by real, HiSim, and HiSim+AIC.",
    )
    parser.add_argument(
        "--order-policy",
        choices=["legacy", "blocked", "mixed", "round_robin"],
        default=env_str("GSP_ORDER_POLICY", "legacy"),
    )
    parser.add_argument("--num-groups", type=int, default=int(env_str("GSP_NUM_GROUPS", "1")))
    parser.add_argument(
        "--prompts-per-group",
        type=int,
        default=int(env_str("GSP_PROMPTS_PER_GROUP", "1")),
    )
    parser.add_argument("--content-seed", type=int, default=int(env_str("GSP_CONTENT_SEED", "11")))
    parser.add_argument("--order-seed", type=int, default=int(env_str("GSP_ORDER_SEED", "11")))
    parser.add_argument("--arrival-seed", type=int, default=int(env_str("GSP_ARRIVAL_SEED", "11")))
    parser.add_argument(
        "--session-prefix-prewarm",
        action=argparse.BooleanOptionalAction,
        default=env_bool("GSP_SESSION_PREFIX_PREWARM", False),
    )
    parser.add_argument("--seed", type=int, default=int(env_str("ACC_BENCH_SEED", "1")))
    parser.add_argument("--token-base", type=int, default=int(env_str("GENERATE_TOKEN_BASE", "1000")))
    parser.add_argument("--request-id-prefix", default=env_str("BENCH_REQUEST_ID_PREFIX", "acc_bench"))
    parser.add_argument("--warmup-rid-prefix", default=env_str("ACC_BENCH_WARMUP_RID_PREFIX", "acc_bench_warmup"))
    parser.add_argument(
        "--session-prefix-warmup-rid-prefix",
        default=env_str(
            "GSP_SESSION_PREFIX_WARMUP_RID_PREFIX", "session_prefix_warmup"
        ),
    )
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
    parser.add_argument(
        "--sglang-moe-a2a-backend",
        default=env_str("SGLANG_MOE_A2A_BACKEND", "none"),
    )
    parser.add_argument(
        "--sglang-moe-runner-backend",
        default=env_str("SGLANG_MOE_RUNNER_BACKEND", "auto"),
    )
    parser.add_argument("--load-format", default=env_str("LOAD_FORMAT", "dummy"))
    parser.add_argument("--mem-fraction-static", default=env_str("MEM_FRACTION_STATIC", "0.70"))
    parser.add_argument("--max-total-tokens", default=env_str("MAX_TOTAL_TOKENS", "655360"))
    parser.add_argument("--chunked-prefill-size", default=env_str("CHUNKED_PREFILL_SIZE", "8192"))
    parser.add_argument(
        "--sglang-random-seed",
        type=int,
        default=int(env_str("SGLANG_RANDOM_SEED", "1")),
    )
    parser.add_argument("--cache-root", default=env_str("HISIM_SGLANG_CACHE_ROOT", "/tmp/hisim_sglang_cache"))
    parser.add_argument("--cuda-visible-devices", default=env_str("CUDA_VISIBLE_DEVICES", env_str("REAL_CUDA_VISIBLE_DEVICES", "4")))
    parser.add_argument("--server-ready-timeout", type=int, default=int(env_str("SERVER_READY_TIMEOUT", "180")))
    parser.add_argument("--acc-bench-client-timeout", type=int, default=int(env_str("ACC_BENCH_CLIENT_TIMEOUT", env_str("CLIENT_TIMEOUT", "180"))))
    parser.add_argument(
        "--acc-real-warmup-requests",
        type=int,
        default=int(
            env_str(
                "ACC_REAL_WARMUP_REQUESTS",
                env_str("RAW_SGLANG_WARMUP_REQUESTS", "2"),
            )
        ),
    )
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
    parser.add_argument(
        "--sglang-enable-flashinfer-allreduce-fusion",
        action=argparse.BooleanOptionalAction,
        default=env_bool(
            "SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION",
            False,
        ),
    )
    parser.add_argument("--aic-sim-accelerator-name", default=env_str("AIC_SIM_ACCELERATOR_NAME", "NVIDIA H100 PCIe"))
    parser.add_argument("--aic-device-name", default=env_str("AIC_DEVICE_NAME", "h100_pcie"))
    parser.add_argument("--aic-database-mode", default=env_str("AIC_DATABASE_MODE", "HYBRID"))
    parser.add_argument("--aic-database-path", default=env_str("AIC_DATABASE_PATH", ""))
    parser.add_argument("--aic-workload-distribution", default=env_str("AIC_WORKLOAD_DISTRIBUTION", "balanced"))
    parser.add_argument(
        "--aic-strict-workload-distribution",
        action=argparse.BooleanOptionalAction,
        default=env_bool("AIC_STRICT_WORKLOAD_DISTRIBUTION", False),
        help="Fail instead of falling back when the requested AIC MoE distribution is unavailable.",
    )
    parser.add_argument(
        "--attention-backend",
        default=env_str("SGLANG_ATTENTION_BACKEND", ""),
        help="Manual attention backend override; otherwise inherit the actual run.",
    )
    parser.add_argument(
        "--kv-cache-dtype",
        default=env_str("SGLANG_KV_CACHE_DTYPE", ""),
        help="Manual runtime KV cache dtype override; otherwise inherit the actual run.",
    )
    parser.add_argument(
        "--aic-module-kv-cache-dtype",
        default=env_str("AIC_MODULE_KV_CACHE_DTYPE", "FP8"),
        help="Compatibility lookup dtype for legacy WideEP MLA module tables.",
    )
    parser.add_argument(
        "--cuda-graph-enabled",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Manual predictor-side CUDA Graph enable override.",
    )
    parser.add_argument(
        "--cuda-graph-padding-enabled",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Manual predictor-side CUDA Graph padding override.",
    )
    parser.add_argument(
        "--cuda-graph-batch-sizes",
        default=None,
        help="Comma-separated predictor-side CUDA Graph capture batch sizes.",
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
        "--acc-dataset-source",
        choices=["generated", "real-collection"],
        default=env_str("ACC_BENCH_DATASET_SOURCE", "generated"),
        help=(
            "Dataset used by HiSim simulation. 'generated' keeps the existing "
            "prebuilt workload path. 'real-collection' enables the native HiSim "
            "SGLang collection hook for the real raw run, exports the observed "
            "requests, and replays that exported dataset in simulation."
        ),
    )
    parser.add_argument(
        "--collection-profile-timeout",
        type=int,
        default=int(env_str("ACC_COLLECTION_PROFILE_TIMEOUT", "60")),
        help="Timeout in seconds for the native collection /start_profile export.",
    )
    parser.add_argument(
        "--collection-hook-root",
        default=env_str("ACC_COLLECTION_HOOK_ROOT", ""),
        help=(
            "Optional path to benchmark/collection/serving_hook. Use this to test "
            "the official native collection hook independently from --hisim-root."
        ),
    )
    parser.add_argument(
        "--hisim-only",
        action=argparse.BooleanOptionalAction,
        default=env_bool("ACC_BENCH_HISIM_ONLY", False),
        help="Only refresh the non-AIC HiSim actual-duration simulation artifact.",
    )
    parser.add_argument(
        "--ingress-envelope-ms",
        type=float,
        default=float(
            env_str(
                "HISIM_SIMULATION_INGRESS_ENVELOPE_MS",
                env_str("ACC_INGRESS_ENVELOPE_MS", "0"),
            )
        ),
        help=(
            "Add a fixed, independently measured client-to-server ingress delay to "
            "simulation TTFT and E2E after simulation. Scheduler arrivals, TPOT, ITL, "
            "and throughput remain unchanged. Intended for RPS diagnostics."
        ),
    )
    parser.add_argument(
        "--ingress-envelope-source",
        default=env_str(
            "HISIM_SIMULATION_INGRESS_ENVELOPE_SOURCE",
            env_str("ACC_INGRESS_ENVELOPE_SOURCE", "explicit_fixed_ms"),
        ),
        help="Audit label describing where --ingress-envelope-ms came from.",
    )
    parser.add_argument(
        "--ingress-envelope-mode",
        choices=["off", "auto"],
        default=env_str(
            "HISIM_SIMULATION_INGRESS_ENVELOPE_MODE",
            env_str("ACC_INGRESS_ENVELOPE_MODE", ""),
        )
        or None,
        help=(
            "Pass automatic ingress probing through to simulation bench_serving. "
            "Defaults to auto for RPS and off for single-batch; explicit CLI or "
            "environment configuration takes precedence."
        ),
    )
    parser.add_argument(
        "--ingress-profile-dir",
        default=env_str(
            "HISIM_SIMULATION_INGRESS_PROFILE_DIR",
            env_str("ACC_INGRESS_PROFILE_DIR", ""),
        ),
        help="Cache directory for automatic simulation ingress profiles.",
    )
    parser.add_argument(
        "--ingress-probe-sizes",
        type=int,
        default=int(
            env_str(
                "HISIM_SIMULATION_INGRESS_PROBE_SIZES",
                env_str("ACC_INGRESS_PROBE_SIZES", "3"),
            )
        ),
        help="Maximum representative input lengths sampled by automatic probing.",
    )
    parser.add_argument(
        "--ingress-probe-repeats",
        type=int,
        default=int(
            env_str(
                "HISIM_SIMULATION_INGRESS_PROBE_REPEATS",
                env_str("ACC_INGRESS_PROBE_REPEATS", "3"),
            )
        ),
        help="Probe repetitions per representative input length.",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    args.ingress_envelope_mode = resolve_ingress_envelope_mode(
        args.method_key, args.ingress_envelope_mode
    )

    bench_root = Path(args.run_root) / "acc_bench"
    args.bench_root = bench_root
    args.real_dir = bench_root / "raw"
    args.hisim_dir = bench_root / "hisim"
    args.sim_dir = bench_root / "hisim_aic"
    args.compare_dir = bench_root / "compare"
    args.dataset_path = args.reuse_dataset_path or args.workload_path or (bench_root / "dataset.jsonl")
    args.generated_dataset_path = args.dataset_path
    args.collection_export_dir = bench_root / "real_collection"
    args.collection_dataset_path = args.collection_export_dir / "requests.jsonl"
    args.actual_dir = Path(args.run_root) / "actual"
    return args


def main() -> int:
    args = parse_args()
    if args.ingress_envelope_ms < 0 or not math.isfinite(args.ingress_envelope_ms):
        raise ValueError("--ingress-envelope-ms must be finite and non-negative")
    if args.ingress_probe_sizes <= 0:
        raise ValueError("--ingress-probe-sizes must be positive")
    if args.ingress_probe_repeats <= 0:
        raise ValueError("--ingress-probe-repeats must be positive")
    if (
        args.ingress_envelope_ms > 0 or args.ingress_envelope_mode == "auto"
    ) and args.method_key != "rps":
        raise ValueError("ingress envelope is only supported for RPS ACC diagnostics")
    env = common_env(args)
    prepare_model(args, env)
    aic_runtime_config = resolve_acc_aic_runtime_config(args)

    if (
        args.acc_dataset_source == "real-collection"
        and args.reuse_raw_output
        and not args.reuse_dataset_path
    ):
        raise RuntimeError(
            "--acc-dataset-source real-collection requires a real raw run to export "
            "the collection dataset. When reusing raw metrics, also pass "
            "--reuse-dataset-path pointing at an existing collected requests.jsonl."
        )

    if args.reuse_dataset_path:
        dataset_info = summarize_hisim_collection_dataset(args, Path(args.dataset_path))
    elif args.workload_path:
        from gsp_workload import materialize_workload

        manifest = materialize_workload(
            args.workload_path,
            order_policy=args.order_policy,
            num_groups=args.num_groups,
            prompts_per_group=args.prompts_per_group,
            num_prompts=args.num_prompts,
            content_seed=args.content_seed,
            order_seed=args.order_seed,
            arrival_seed=args.arrival_seed,
            request_rate=args.request_rate,
            input_length=args.input_len,
            output_length=args.output_len,
            shared_prefix_length=args.prefix_len,
            vocab_size=load_vocab_size(Path(args.model_dir)),
            rid_prefix=args.request_id_prefix,
            session_prefix_prewarm=args.session_prefix_prewarm,
        )
        if manifest["num_prompts"] != args.num_prompts:
            raise RuntimeError(
                "canonical workload N does not match --num-prompts: "
                f"{manifest['num_prompts']} != {args.num_prompts}"
            )
        dataset_info = summarize_hisim_collection_dataset(args, args.workload_path)
        dataset_info["source"] = "canonical_gsp_workload"
    else:
        dataset_info = write_hisim_collection_dataset(args, Path(args.dataset_path))
        dataset_info["source"] = "generated_acc_bench_workload"
    args.expected_dataset_rids = list(dataset_info.get("rids") or [])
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
            real_client_env = clean_real_env(env)
            if args.acc_dataset_source == "real-collection":
                if args.collection_export_dir.exists():
                    shutil.rmtree(args.collection_export_dir)
                args.collection_export_dir.mkdir(parents=True, exist_ok=True)
                real_env = enable_native_collection_env(args, real_env)
            real_cmd = [
                args.python,
                "-m",
                "sglang.launch_server",
                *base_server_args(args, args.real_port),
            ]
            record_command(
                commands,
                "raw_server",
                real_cmd,
                ran=True,
                native_collection_enabled=args.acc_dataset_source == "real-collection",
                collection_export_dir=str(args.collection_export_dir)
                if args.acc_dataset_source == "real-collection"
                else None,
            )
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
                env=real_client_env,
            )
            record_command(commands, "raw_client", raw_client_cmd, ran=True)
            if args.acc_dataset_source == "real-collection":
                export_info = trigger_native_collection_export(
                    args, port=args.real_port, commands=commands
                )
                collected_dataset_path = materialize_real_collection_dataset(args)
                args.dataset_path = collected_dataset_path
                collection_dataset_info = summarize_hisim_collection_dataset(
                    args, collected_dataset_path
                )
                collection_dataset_info.update(
                    {
                        "source": "real_sglang_native_collection",
                        "raw_client_dataset_path": str(args.generated_dataset_path),
                        "collection_export_dir": str(args.collection_export_dir),
                        "collection_export": export_info,
                    }
                )
                dataset_info = collection_dataset_info
                commands["dataset"] = dataset_info
                write_json(args.bench_root / "dataset_summary.json", dataset_info)
        finally:
            stop_process(raw_proc)
        raw_metrics = latest_jsonl(raw_output)

    hisim_actual_metrics = None
    hisim_actual_output = args.hisim_dir / "bench_metrics.jsonl"
    hisim_trace_batches_path = trace_replay_batches_path(args)
    if args.method_key == "rps" and hisim_trace_batches_path.exists():
        hisim_config_path = args.hisim_dir / "sim_config.json"
        write_sim_config(args, hisim_config_path, aic_runtime_config)
        hisim_output_dir = args.hisim_dir / "hisim_output"
        if hisim_output_dir.exists():
            shutil.rmtree(hisim_output_dir)
        hisim_env = simulation_server_env(env)
        hisim_env["HISIM_OUTPUT_DIR"] = str(hisim_output_dir)
        hisim_env["HISIM_SIMULATION_MODE"] = "OFFLINE"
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
                *simulation_server_args(args, args.sim_port),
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
            ingress_envelope=hisim_actual_metrics.get("simulation_ingress_envelope"),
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
    write_sim_config(args, sim_config_path, aic_runtime_config)
    sim_output_dir = args.sim_dir / "hisim_output"
    if sim_output_dir.exists():
        shutil.rmtree(sim_output_dir)
    sim_env = simulation_server_env(env)
    sim_env["HISIM_OUTPUT_DIR"] = str(sim_output_dir)
    sim_env["HISIM_SIMULATION_MODE"] = "OFFLINE"
    sim_env["HISIM_SGLANG_CMP_OUT_DIR"] = str(args.sim_dir)
    sim_env["HISIM_CONFIG_PATH"] = str(sim_config_path)
    try:
        sim_cmd = [
            args.python,
            "-m",
            "hisim.simulation.sglang.launch_server",
            *simulation_server_args(args, args.sim_port),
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
        ingress_envelope=sim_metrics.get("simulation_ingress_envelope"),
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
