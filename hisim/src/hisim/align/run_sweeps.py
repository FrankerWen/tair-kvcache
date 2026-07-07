import os
import sys
import json
import time
import subprocess
import argparse
import shutil
import math
from pathlib import Path
import matplotlib.pyplot as plt

# Define paths
SCRIPT_DIR = Path(__file__).parent.resolve()
ALIGN_RUNTIME_ROOT = Path(os.environ.get("ALIGN_RUNTIME_ROOT", "/workspace/hisim_align/hisim_sglang_align"))
COMPARE_ROOT = Path(os.environ.get("COMPARE_ROOT", "/workspace/hisim_align/hisim_sglang_compare_20260706"))


# Config defaults
ENV_DEFAULTS = {
    "ALIGN_RUNTIME_ROOT": str(ALIGN_RUNTIME_ROOT),
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHON": str(ALIGN_RUNTIME_ROOT / ".venv-hisim/bin/python"),
    "HISIM_ROOT": "/workspace/hisim_align/tair-kvcache/hisim",
    "SGLANG_ROOT": "/workspace/hisim_align/sglang",
    "COMPARE_ROOT": str(COMPARE_ROOT),
    "COMPARE_PACKAGE_ROOT": str(SCRIPT_DIR),
    "MODEL_SRC": "/workspace/models/DeepSeek-V3",
    "MODEL_CACHE_ROOT": str(ALIGN_RUNTIME_ROOT / "model_cache"),
    "MODEL_DIR": str(ALIGN_RUNTIME_ROOT / "model_cache/DeepSeek-V3_layers6_maxpos163840"),
    "NUM_LAYERS": "6",
    "MAX_POSITION_EMBEDDINGS": "163840",
    "TP_SIZE": "1",
    "LOAD_FORMAT": "dummy",
    "MAX_TOTAL_TOKENS": "655360",
    "MEM_FRACTION_STATIC": "0.70",
    "CHUNKED_PREFILL_SIZE": "8192",
    "REPLAY_OUTPUT_LENGTH_SOURCE": "requested",
    "ACTUAL_SGLANG_WARMUP_REQUESTS": "1",
    "ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP": "1",
    "ACTUAL_SGLANG_WARMUP_RID_PREFIX": "actual_warmup",
    "ACTUAL_SGLANG_CUDA_TIMING_MODE": "off",
    "ACTUAL_SGLANG_STREAM": "1",
    "HISIM_REPLAY_DURATION_SOURCE": "torch_profile_gpu_kernel_total",
    "AIC_HISIM_REPLAY": "1",
    "AIC_REPLAY_DURATION_SOURCE": "actual",
    "AIC_SIM_ACCELERATOR_NAME": "NVIDIA H100 SXM",
    "AIC_DEVICE_NAME": "h100_sxm",
    "AIC_DATABASE_MODE": "HYBRID",
    "SGLANG_EP_DISPATCH_ALGORITHM": "fake",
    "SGLANG_DISABLE_SHARED_EXPERTS_FUSION": "1",
    "AIC_WORKLOAD_DISTRIBUTION": "balanced",
    "AIC_MOE_BACKEND": "",
    "SGLANG_ENABLE_JIT_DEEPGEMM": "0",
    "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM": "0",
    "REAL_CUDA_VISIBLE_DEVICES": "4",
    "CUDA_VISIBLE_DEVICES": "4",
    "SKIP_COLLECT": "1",
    "SKIP_REPLAY": "0",
    "SKIP_COMPARE": "0",
    "RAW_SGLANG_WARMUP_REQUESTS": "1",
    "RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP": "1",
    "RAW_SGLANG_STREAM": "1",
    "MAPE_USE_RAW": "1",
    "DISABLE_OVERLAP_SCHEDULE": "0",
    "DISABLE_CUDA_GRAPH": "0",
    "CUDA_GRAPH_MAX_BS": "64",
    "PORT": "31020",
    "RAW_PORT": "31021",
    "CLIENT_TIMEOUT": "180",
    "SERVER_READY_TIMEOUT": "180"
}

SCENARIOS = {
    "a": {"input_len": 16384, "output_len": 128, "prefix_len": 0, "name": "Long Input, Short Output (No Prefix)"},
    "b": {"input_len": 16384, "output_len": 128, "prefix_len": 14745, "name": "Long Input, Short Output (90% Prefix)"},
    "c": {"input_len": 128, "output_len": 128, "prefix_len": 0, "name": "Short Input, Short Output (No Prefix)"},
    "d": {"input_len": 128, "output_len": 1024, "prefix_len": 0, "name": "Short Input, Long Output (No Prefix)"}
}

METHODS = {
    "single_batch": {
        "workload_mode": "generate_batch",
        "xlabel": "Batch Size",
        "sweep_key": "batch_size"
    },
    "rps": {
        "workload_mode": "bench_serving",
        "xlabel": "Request Rate (RPS)",
        "sweep_key": "request_rate"
    }
}

METRIC_KEYS = ["mean_ttft_ms", "mean_tpot_ms", "mean_itl_ms", "mean_e2e_latency_ms", "input_throughput"]
METRIC_LABELS = {
    "mean_ttft_ms": "Mean TTFT (ms)",
    "mean_tpot_ms": "Mean TPOT (ms)",
    "mean_itl_ms": "Mean ITL (ms)",
    "mean_e2e_latency_ms": "Mean E2E (ms)",
    "input_throughput": "Input Throughput (tok/s)"
}

def selected_mape_filename(mape_use_raw: bool) -> str:
    return "raw_hisim_client_mape.json" if mape_use_raw else "actual_hisim_client_mape.json"


def selected_aic_mape_filename(mape_use_raw: bool) -> str:
    return "raw_hisim_aic_client_mape.json" if mape_use_raw else "actual_hisim_aic_client_mape.json"


def selected_compare_dir(aic: bool = False) -> str:
    return "compare_aic" if aic else "compare_semantic_two_axis"


def empty_results() -> dict:
    return {
        method_key: {scenario_key: {} for scenario_key in SCENARIOS}
        for method_key in METHODS
    }


def raw_data_available(run_root: Path) -> bool:
    raw_dir = run_root / "raw_sglang"
    return (raw_dir / "raw_events.jsonl").exists() and (raw_dir / "client_metrics.jsonl").exists()


def actual_data_available(run_root: Path) -> bool:
    actual_dir = run_root / "actual"
    return (
        (actual_dir / "events.jsonl").exists()
        and (actual_dir / "requests.jsonl").exists()
        and (actual_dir / "summary.json").exists()
    )


def hisim_replay_available(run_root: Path) -> bool:
    hisim_dir = run_root / "hisim_real"
    return (hisim_dir / "iteration.jsonl").exists() and (hisim_dir / "request.jsonl").exists()


def aic_replay_available(run_root: Path) -> bool:
    hisim_dir = run_root / "hisim_aic"
    return (hisim_dir / "iteration.jsonl").exists() and (hisim_dir / "request.jsonl").exists()


def configure_raw_baseline(env: dict, run_root: Path, *, mape_use_raw: bool, force_recollect: bool) -> None:
    """Configure raw baseline collection; the skip flag only matters when raw is enabled."""
    if not mape_use_raw:
        env["RAW_SGLANG_COLLECT"] = "0"
        env.pop("SKIP_RAW_SGLANG_COLLECT", None)
        return

    env["RAW_SGLANG_COLLECT"] = "1"
    if "SKIP_RAW_SGLANG_COLLECT" in os.environ:
        return

    # If actual collect is re-run (SKIP_COLLECT=0), raw collect must also re-run!
    if env.get("SKIP_COLLECT") == "0":
        env["SKIP_RAW_SGLANG_COLLECT"] = "0"
        return

    should_reuse_raw = raw_data_available(run_root) and not force_recollect
    env["SKIP_RAW_SGLANG_COLLECT"] = "1" if should_reuse_raw else "0"


def get_metric_pair(run_data: dict, metric: str) -> tuple[float | None, float | None, str, str]:
    baseline = str(run_data.get("baseline") or "actual")
    prediction = str(run_data.get("prediction") or "hisim")
    row = ((run_data.get("metrics") or {}).get(metric)) or {}
    return row.get(baseline), row.get(prediction), baseline, prediction


def is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def find_event(path: Path, event_name: str) -> dict | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if row.get("event") == event_name:
                    return row
    except Exception:
        return None
    return None


def parse_gpu_count(gpu_str: str | None) -> int:
    """Parse comma-separated CUDA_VISIBLE_DEVICES string into GPU count."""
    if not gpu_str:
        return 0
    tokens = [t.strip() for t in str(gpu_str).split(",") if t.strip()]
    return len(tokens)


def is_actual_config_stale(run_root: Path, env: dict) -> bool:
    """Check if actual trace collection config has changed.

    Triggers invalidation if GPU count or key software flags change.
    Note: Changing specific physical GPU indices (e.g. CUDA_VISIBLE_DEVICES=0 vs 4)
    does NOT invalidate cache if GPU count and model remain unchanged.
    """
    config = find_event(run_root / "actual" / "events.jsonl", "collect_config")
    if not config:
        return True

    # 1. Compare GPU Count (ignore physical index differences like "0,1,2,3" vs "4,5,6,7")
    past_devices = config.get("cuda_visible_devices")
    current_devices = env.get("CUDA_VISIBLE_DEVICES") or env.get("REAL_CUDA_VISIBLE_DEVICES")
    past_count = parse_gpu_count(past_devices)
    current_count = parse_gpu_count(current_devices)
    if past_count != current_count:
        print(
            f"[sweeps] Trace config invalidated for {run_root.name}: "
            f"GPU count changed ({past_count} -> {current_count})"
        )
        return True

    # 2. Compare SGLang DeepGEMM software configs
    if str(config.get("sglang_enable_jit_deepgemm")) != str(env.get("SGLANG_ENABLE_JIT_DEEPGEMM", "0")):
        print(f"[sweeps] Trace config invalidated for {run_root.name}: SGLANG_ENABLE_JIT_DEEPGEMM changed.")
        return True
    if str(config.get("sglang_batch_invariant_ops_enable_mm_deepgemm")) != str(
        env.get("SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM", "0")
    ):
        print(f"[sweeps] Trace config invalidated for {run_root.name}: SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM changed.")
        return True

    # 3. Compare EP dispatch algorithm & shared experts fusion
    current_ep = str(env.get("SGLANG_EP_DISPATCH_ALGORITHM", "fake"))
    past_ep = config.get("sglang_ep_dispatch_algorithm")
    if past_ep is not None and str(past_ep) != current_ep:
        print(f"[sweeps] Trace config invalidated for {run_root.name}: SGLANG_EP_DISPATCH_ALGORITHM changed ({past_ep!r} -> {current_ep!r}).")
        return True

    current_fusion = str(env.get("SGLANG_DISABLE_SHARED_EXPERTS_FUSION", "1"))
    past_fusion = config.get("sglang_disable_shared_experts_fusion")
    if past_fusion is not None:
        past_fusion_str = "1" if past_fusion in (True, "1", "true") else "0"
        current_fusion_str = "1" if current_fusion in (True, "1", "true") else "0"
        if past_fusion_str != current_fusion_str:
            print(f"[sweeps] Trace config invalidated for {run_root.name}: SGLANG_DISABLE_SHARED_EXPERTS_FUSION changed ({past_fusion_str!r} -> {current_fusion_str!r}).")
            return True

    return False


def is_aic_config_stale(run_root: Path, env: dict) -> bool:
    """Check if AIC replay predictor config has changed (e.g. GPU model or workload distribution)."""
    config = find_event(run_root / "hisim_aic" / "events.jsonl", "hisim_aic_predictor_config")
    if not config:
        return True

    # 1. Compare GPU Model / Accelerator Name
    past_device = config.get("device_name")
    current_device = env.get("AIC_DEVICE_NAME", "h100_sxm")
    if past_device and current_device and past_device != current_device:
        print(
            f"[sweeps] AIC replay config invalidated for {run_root.name}: "
            f"GPU model changed ({past_device!r} -> {current_device!r})"
        )
        return True

    # 2. Compare Workload Distribution
    past_dist = config.get("workload_distribution")
    current_dist = env.get("AIC_WORKLOAD_DISTRIBUTION", "balanced")
    if past_dist and current_dist and past_dist != current_dist:
        print(
            f"[sweeps] AIC replay config invalidated for {run_root.name}: "
            f"Workload distribution changed ({past_dist!r} -> {current_dist!r})"
        )
        return True

    return False


def count_negative_aic_latencies(run_root: Path) -> dict:
    counts = {
        "negative_forward_latency_count": 0,
        "negative_request_latency_count": 0,
    }
    iter_path = run_root / "hisim_aic" / "iteration.jsonl"
    if iter_path.exists():
        with iter_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                value = row.get("forward_latency")
                if is_finite_number(value) and float(value) < 0:
                    counts["negative_forward_latency_count"] += 1

    request_path = run_root / "hisim_aic" / "request.jsonl"
    if request_path.exists():
        with request_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                for value in row.get("gen_token_latencies") or []:
                    if is_finite_number(value) and float(value) < 0:
                        counts["negative_request_latency_count"] += 1
    return counts


def validate_mape_payload(
    payload: dict | None,
    *,
    expected_baseline: str,
    expected_prediction: str,
) -> list[str]:
    issues = []
    if not payload:
        return ["missing or unreadable MAPE payload"]
    baseline = payload.get("baseline")
    prediction = payload.get("prediction")
    if baseline != expected_baseline:
        issues.append(f"baseline={baseline!r}, expected {expected_baseline!r}")
    if prediction != expected_prediction:
        issues.append(f"prediction={prediction!r}, expected {expected_prediction!r}")
    metrics = payload.get("metrics") or {}
    for metric in METRIC_KEYS:
        row = metrics.get(metric) or {}
        for key in (expected_baseline, expected_prediction, "mape_percent"):
            if not is_finite_number(row.get(key)):
                issues.append(f"{metric}.{key} is missing or non-finite")
    if not is_finite_number(payload.get("mean_mape_percent")):
        issues.append("mean_mape_percent is missing or non-finite")
    return issues


def check_scenario_method_results(
    method_key: str,
    scenario_key: str,
    sweep_points: list[int],
    *,
    mape_use_raw: bool,
) -> bool:
    expected_baseline = "raw" if mape_use_raw else "actual"
    expected_cuda_devices = str(
        os.environ.get(
            "CUDA_VISIBLE_DEVICES",
            os.environ.get("REAL_CUDA_VISIBLE_DEVICES", ENV_DEFAULTS["CUDA_VISIBLE_DEVICES"]),
        )
    )
    expected_deepgemm = str(
        os.environ.get(
            "SGLANG_ENABLE_JIT_DEEPGEMM",
            ENV_DEFAULTS["SGLANG_ENABLE_JIT_DEEPGEMM"],
        )
    )
    expected_batch_invariant_deepgemm = str(
        os.environ.get(
            "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM",
            ENV_DEFAULTS["SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM"],
        )
    )
    expected_aic_deepgemm_disabled = expected_deepgemm == "0"
    check = {
        "schema": "hisim_sweep_scenario_method_check.v1",
        "scenario": scenario_key,
        "scenario_name": SCENARIOS[scenario_key]["name"],
        "method": method_key,
        "points": {},
        "ok": True,
        "issues": [],
    }

    print(
        f"[sweeps] Checking completed block: Scenario {scenario_key} | Method {method_key}"
    )
    for pt in sweep_points:
        run_root = COMPARE_ROOT / f"sweep_{scenario_key}_{method_key}_point_{pt}"
        point_issues = []
        standard = load_pair_mape(
            run_root,
            selected_mape_filename(mape_use_raw),
            compare_dir="compare_semantic_two_axis",
        )
        aic = load_pair_mape(
            run_root,
            selected_aic_mape_filename(mape_use_raw),
            compare_dir="compare_aic",
        )
        point_issues.extend(
            f"standard_mape: {issue}"
            for issue in validate_mape_payload(
                standard,
                expected_baseline=expected_baseline,
                expected_prediction="hisim",
            )
        )
        point_issues.extend(
            f"aic_mape: {issue}"
            for issue in validate_mape_payload(
                aic,
                expected_baseline=expected_baseline,
                expected_prediction="hisim_aic",
            )
        )

        actual_config = find_event(run_root / "actual" / "events.jsonl", "collect_config")
        if actual_config is None:
            point_issues.append("actual collect_config event missing")
        else:
            if str(actual_config.get("cuda_visible_devices")) != expected_cuda_devices:
                point_issues.append(
                    f"actual CUDA_VISIBLE_DEVICES={actual_config.get('cuda_visible_devices')!r}, expected {expected_cuda_devices!r}"
                )
            if str(actual_config.get("sglang_enable_jit_deepgemm")) != expected_deepgemm:
                point_issues.append(
                    f"SGLANG_ENABLE_JIT_DEEPGEMM was recorded as {actual_config.get('sglang_enable_jit_deepgemm')!r}, expected {expected_deepgemm!r}"
                )
            if str(actual_config.get("sglang_batch_invariant_ops_enable_mm_deepgemm")) != expected_batch_invariant_deepgemm:
                point_issues.append(
                    "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM was recorded as "
                    f"{actual_config.get('sglang_batch_invariant_ops_enable_mm_deepgemm')!r}, "
                    f"expected {expected_batch_invariant_deepgemm!r}"
                )

        aic_config = find_event(
            run_root / "hisim_aic" / "events.jsonl", "hisim_aic_predictor_config"
        )
        if aic_config is None:
            point_issues.append("hisim_aic_predictor_config event missing")
        else:
            if aic_config.get("device_name") != "h100_sxm":
                point_issues.append(f"AIC device_name={aic_config.get('device_name')!r}, expected 'h100_sxm'")
            if aic_config.get("backend_version") != "0.5.9":
                point_issues.append(
                    f"AIC backend_version={aic_config.get('backend_version')!r}, expected '0.5.9'"
                )
            if aic_config.get("workload_distribution") != "balanced":
                point_issues.append(
                    f"AIC workload_distribution={aic_config.get('workload_distribution')!r}, expected 'balanced'"
                )
            if aic_config.get("deepgemm_disabled") is not expected_aic_deepgemm_disabled:
                point_issues.append(
                    "AIC replay recorded deepgemm_disabled="
                    f"{aic_config.get('deepgemm_disabled')!r}, expected {expected_aic_deepgemm_disabled!r}"
                )

        latency_counts = count_negative_aic_latencies(run_root)
        for key, value in latency_counts.items():
            if value:
                point_issues.append(f"{key}={value}")

        point_ok = not point_issues
        check["points"][str(pt)] = {
            "ok": point_ok,
            "standard_mean_mape_percent": (standard or {}).get("mean_mape_percent"),
            "aic_mean_mape_percent": (aic or {}).get("mean_mape_percent"),
            **latency_counts,
            "issues": point_issues,
        }
        if not point_ok:
            check["ok"] = False
            check["issues"].append({"point": pt, "issues": point_issues})

    check_dir = SCRIPT_DIR / "sweep_checks"
    check_dir.mkdir(parents=True, exist_ok=True)
    check_path = check_dir / f"{scenario_key}_{method_key}_check.json"
    check_path.write_text(json.dumps(check, indent=2, sort_keys=True), encoding="utf-8")

    if check["ok"]:
        aic_mapes = [
            row.get("aic_mean_mape_percent")
            for row in check["points"].values()
            if is_finite_number(row.get("aic_mean_mape_percent"))
        ]
        mean_aic_mape = sum(float(v) for v in aic_mapes) / len(aic_mapes) if aic_mapes else float("nan")
        print(
            f"[sweeps] Block check passed: Scenario {scenario_key} | Method {method_key} "
            f"| mean AIC MAPE={mean_aic_mape:.2f}% | {check_path}"
        )
    else:
        print(
            f"[sweeps] Block check FAILED: Scenario {scenario_key} | Method {method_key} | {check_path}"
        )
        for item in check["issues"][:5]:
            print(f"[sweeps]   point {item['point']}: {item['issues'][:5]}")
    return bool(check["ok"])

def free_ports():
    print("[sweeps] Ensuring ports 31020 and 31021 are free...")
    fuser = shutil.which("fuser")
    if fuser:
        subprocess.run([fuser, "-k", "-n", "tcp", "31020", "31021"], check=False)
    pkill = shutil.which("pkill")
    if pkill:
        for pattern in ("sglang.launch_server", "sglang.srt", "sglang.bench_serving"):
            subprocess.run([pkill, "-9", "-f", pattern], check=False)
    time.sleep(2)

def run_pipeline(scenario_key, method_key, point_val, *, mape_use_raw=False):
    scenario = SCENARIOS[scenario_key]
    method = METHODS[method_key]
    
    # Setup run directories
    run_name = f"sweep_{scenario_key}_{method_key}_point_{point_val}"
    run_root = COMPARE_ROOT / run_name
    
    env = dict(ENV_DEFAULTS)
    env.update(os.environ)
    
    env["RUN_ROOT"] = str(run_root)
    env["ACTUAL_DIR"] = str(run_root / "actual")
    env["HISIM_DIR"] = str(run_root / "hisim_real")
    env["COMPARE_DIR"] = str(run_root / "compare_semantic_two_axis")
    env["RAW_DIR"] = str(run_root / "raw_sglang")
    env["MAPE_USE_RAW"] = "1" if mape_use_raw else "0"
    
    force_recollect = os.environ.get("FORCE_RECOLLECT", "0") == "1"
    existing_actual = actual_data_available(run_root)
    existing_hisim = hisim_replay_available(run_root)
    existing_aic = aic_replay_available(run_root)
    
    actual_stale = is_actual_config_stale(run_root, env)
    aic_stale = is_aic_config_stale(run_root, env)

    # Honor user-specified SKIP_* environment variables if explicitly set,
    # otherwise default to skipping only if existing data files are complete, config is matching, and force_recollect is false.
    if "SKIP_COLLECT" in os.environ:
        env["SKIP_COLLECT"] = "0" if (force_recollect or actual_stale) else os.environ["SKIP_COLLECT"]
    else:
        env["SKIP_COLLECT"] = "1" if (existing_actual and not force_recollect and not actual_stale) else "0"

    if "SKIP_REPLAY" in os.environ:
        env["SKIP_REPLAY"] = "0" if (force_recollect or env["SKIP_COLLECT"] == "0") else os.environ["SKIP_REPLAY"]
    else:
        env["SKIP_REPLAY"] = "1" if (existing_actual and existing_hisim and not force_recollect and env["SKIP_COLLECT"] == "1") else "0"

    if "SKIP_AIC_REPLAY" in os.environ:
        env["SKIP_AIC_REPLAY"] = "0" if (force_recollect or env["SKIP_COLLECT"] == "0" or aic_stale) else os.environ["SKIP_AIC_REPLAY"]
    else:
        env["SKIP_AIC_REPLAY"] = "1" if (existing_actual and existing_aic and not force_recollect and env["SKIP_COLLECT"] == "1" and not aic_stale) else "0"
    
    env["WORKLOAD_MODE"] = method["workload_mode"]
    env["GENERATE_INPUT_LEN"] = str(scenario["input_len"])
    env["GENERATE_OUTPUT_LEN"] = str(scenario["output_len"])
    env["GENERATE_SHARED_PREFIX_LEN"] = str(scenario["prefix_len"])
    
    if method_key == "single_batch":
        env["BATCH_SIZE"] = str(point_val)
        env["GENERATE_BATCH_SIZE"] = str(point_val)
    else:  # rps
        env["REQUEST_RATE"] = str(point_val)
        # Scale NUM_PROMPTS dynamically with request rate to ensure the system runs for at least 30 seconds
        # and reaches a steady state under load (capped at 120 to keep physical GPU compute times reasonable).
        env["NUM_PROMPTS"] = str(min(120, max(30, int(point_val * 30))))
        # For bench_serving we want to generate prompts of input_len and output_len
        env["RANDOM_INPUT_LEN"] = str(scenario["input_len"])
        env["RANDOM_OUTPUT_LEN"] = str(scenario["output_len"])
        env["GENERATE_INPUT_LEN"] = str(scenario["input_len"])
        env["GENERATE_OUTPUT_LEN"] = str(scenario["output_len"])
        # Configure recommended timing parameters for RPS serving workloads
        env["ACTUAL_SGLANG_CUDA_TIMING_MODE"] = "async"
        env["ACTUAL_SGLANG_TORCH_PROFILE"] = "0"
        env["HISIM_REPLAY_DURATION_SOURCE"] = "actual"
        if not actual_data_available(run_root) or force_recollect:
            env["SKIP_COLLECT"] = "0"
    configure_raw_baseline(
        env,
        run_root,
        mape_use_raw=mape_use_raw,
        force_recollect=force_recollect,
    )

    # Cascading rule: if collect or replay is re-run (not skipped), compare / MAPE MUST be recomputed!
    if env["SKIP_COLLECT"] == "0" or env["SKIP_REPLAY"] == "0":
        env["SKIP_COMPARE"] = "0"
    elif "SKIP_COMPARE" in os.environ:
        env["SKIP_COMPARE"] = os.environ["SKIP_COMPARE"]

    if env["SKIP_COLLECT"] == "0" or env["SKIP_AIC_REPLAY"] == "0":
        env["SKIP_AIC_COMPARE"] = "0"
    elif "SKIP_AIC_COMPARE" in os.environ:
        env["SKIP_AIC_COMPARE"] = os.environ["SKIP_AIC_COMPARE"]

        
    # Remove old MAPE files before running pipeline to avoid returning stale cache on error
    mape_json_path = run_root / "compare_semantic_two_axis" / selected_mape_filename(mape_use_raw)
    aic_mape_json_path = run_root / "compare_aic" / selected_aic_mape_filename(mape_use_raw)
    if env.get("SKIP_COMPARE") == "0" and mape_json_path.exists():
        mape_json_path.unlink()
    if env.get("SKIP_AIC_COMPARE") == "0" and aic_mape_json_path.exists():
        aic_mape_json_path.unlink()

    print(f"\n========================================================")
    print(f"[sweeps] RUNNING: Scenario {scenario_key} ({scenario['name']}) | Method {method_key} | Point {point_val}")
    print(f"[sweeps] RUN_ROOT={run_root}")
    print(f"========================================================")
    
    free_ports()
    
    cmd = ["bash", "./run_align_pipeline.sh"]
    
    start_time = time.time()
    try:
        timeout_s = int(env.get("SWEEP_POINT_TIMEOUT_SEC", "2400"))
        res = subprocess.run(
            cmd,
            cwd=str(SCRIPT_DIR),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
        )
        duration = time.time() - start_time
        print(f"[sweeps] Completed in {duration:.1f}s with code {res.returncode}")

        if res.returncode != 0:
            print(f"[sweeps] Error: run_align_pipeline.sh failed with returncode {res.returncode}!")
            print(f"[sweeps] Run log tail:\n" + "\n".join(res.stdout.splitlines()[-40:]))
            return None
        
        # Verify result output
        if not mape_json_path.exists():
            print(f"[sweeps] Error: selected MAPE JSON missing at {mape_json_path}!")
            print(f"[sweeps] Run log tail:\n" + "\n".join(res.stdout.splitlines()[-40:]))
            return None
        if not aic_mape_json_path.exists():
            print(f"[sweeps] Error: selected AIC MAPE JSON missing at {aic_mape_json_path}!")
            print(f"[sweeps] Run log tail:\n" + "\n".join(res.stdout.splitlines()[-40:]))
            return None
        
        with mape_json_path.open("r") as f:
            return json.load(f)
            
    except subprocess.TimeoutExpired as e:
        timeout_s = int(env.get("SWEEP_POINT_TIMEOUT_SEC", "2400"))
        print(f"[sweeps] Timeout expired after {timeout_s} seconds!")
        free_ports()
        return None
    except Exception as e:
        print(f"[sweeps] Run encountered exception: {e}")
        return None

def plot_curves(
    results,
    method_key,
    sweep_points,
    output_png,
    *,
    target_scenarios=None,
    mape_use_raw=False,
    aic_results=None,
):
    print(f"[sweeps] Generating plots for {method_key}...")
    
    if "seaborn-v0_8-whitegrid" in plt.style.available:
        plt.style.use("seaborn-v0_8-whitegrid")
    else:
        plt.style.use("ggplot")
        
    scenario_keys = list(target_scenarios or sorted(SCENARIOS.keys()))
    fig_height = max(4, 4 * len(scenario_keys))
    fig, axes = plt.subplots(len(scenario_keys), 5, figsize=(25, fig_height), sharex=True, squeeze=False)
    baseline_name = "Raw SGLang" if mape_use_raw else "Actual SGLang"
    fig.suptitle(f"Performance Comparison: HiSim Simulation vs {baseline_name} ({METHODS[method_key]['xlabel']} Sweep)", fontsize=22, weight="bold")
    
    method = METHODS[method_key]
    
    for r_idx, scenario_key in enumerate(scenario_keys):
        scenario = SCENARIOS[scenario_key]
        for c_idx, metric in enumerate(METRIC_KEYS):
            ax = axes[r_idx, c_idx]
            
            # Collect points for curves
            x_vals = []
            y_baseline = []
            y_hisim = []
            y_aic = []
            x_vals_aic = []
            baseline_key = "raw" if mape_use_raw else "actual"
            
            for pt in sweep_points:
                run_data = results[method_key].get(scenario_key, {}).get(str(pt))
                if run_data and "metrics" in run_data and metric in run_data["metrics"]:
                    baseline_value, hisim_value, baseline_key, _ = get_metric_pair(run_data, metric)
                    x_vals.append(pt)
                    y_baseline.append(baseline_value)
                    y_hisim.append(hisim_value)
                if aic_results is not None:
                    aic_run_data = aic_results[method_key].get(scenario_key, {}).get(str(pt))
                    if aic_run_data and "metrics" in aic_run_data and metric in aic_run_data["metrics"]:
                        _, aic_value, _, _ = get_metric_pair(aic_run_data, metric)
                        x_vals_aic.append(pt)
                        y_aic.append(aic_value)
            
            if x_vals:
                ax.plot(x_vals, y_hisim, label="simulate (hisim)", color="#1f77b4", linewidth=2.5, marker="o")
                ax.plot(x_vals, y_baseline, label=f"real ({baseline_key})", color="#ff7f0e", linestyle="--", linewidth=2.5, marker="x")
            if x_vals_aic:
                ax.plot(x_vals_aic, y_aic, label="simulate (aic)", color="#2ca02c", linewidth=2.5, marker="s")
                
            ax.set_title(f"{scenario['name']}\n{METRIC_LABELS[metric]}", fontsize=10, weight="semibold")
            if r_idx == len(scenario_keys) - 1:
                ax.set_xlabel(method["xlabel"], fontsize=10)
            
            ax.grid(True, linestyle="--", alpha=0.6)
            
            # Place legend inside only once
            if r_idx == 0 and c_idx == 0:
                ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", shadow=True)
                
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(output_png, dpi=150)
    plt.close()
    print(f"[sweeps] Plots saved to {output_png}")

def generate_mape_markdown_table(
    results,
    method_key,
    sweep_points,
    *,
    target_scenarios=None,
    mape_use_raw=False,
    pair_label=None,
):
    method = METHODS[method_key]
    pair = pair_label or ("Raw vs HiSim (Client-Visible)" if mape_use_raw else "Actual vs HiSim (Client-Visible)")
    md = f"### {pair} MAPE Summary Table for {method_key.replace('_', ' ').title()} Sweep\n\n"
    
    md += "| Scenario | Metric | " + " | ".join(f"{method['xlabel']}={pt}" for pt in sweep_points) + " | Average MAPE |\n"
    md += "| :--- | :--- | " + " | ".join("---" for _ in sweep_points) + " | :--- |\n"
    
    scenario_keys = list(target_scenarios or sorted(SCENARIOS.keys()))
    for scenario_key in scenario_keys:
        scenario = SCENARIOS[scenario_key]
        for idx, metric in enumerate(METRIC_KEYS):
            row_prefix = f"**{scenario['name']}**" if idx == 0 else ""
            row_str = f"| {row_prefix} | `{metric.replace('_ms', '').replace('mean_', '')}` |"
            
            mape_vals = []
            for pt in sweep_points:
                run_data = results[method_key].get(scenario_key, {}).get(str(pt))
                if run_data and "metrics" in run_data and metric in run_data["metrics"]:
                    m_mape = run_data["metrics"][metric]["mape_percent"]
                    if m_mape is not None:
                        mape_vals.append(m_mape)
                        row_str += f" `{m_mape:.2f}%` |"
                    else:
                        row_str += " `N/A` |"
                else:
                    row_str += " `N/A` |"
            
            valid_mape_vals = [v for v in mape_vals if v is not None]
            avg_mape = sum(valid_mape_vals) / len(valid_mape_vals) if valid_mape_vals else 0.0
            row_str += f" **`{avg_mape:.2f}%`** |\n"
            md += row_str
        md += "| | | " + " | ".join("" for _ in sweep_points) + " | |\n" # empty row separator
        
    return md


def load_pair_mape(run_root: Path, filename: str, *, compare_dir: str = "compare_semantic_two_axis") -> dict | None:
    path = run_root / compare_dir / filename
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def load_existing_mape_results(method_keys, scenario_keys, sweep_points, *, mape_use_raw: bool, aic: bool = False) -> dict:
    results = empty_results()
    filename = selected_aic_mape_filename(mape_use_raw) if aic else selected_mape_filename(mape_use_raw)
    compare_dir = selected_compare_dir(aic)
    for method_key in method_keys:
        for scenario_key in scenario_keys:
            for pt in sweep_points:
                run_root = COMPARE_ROOT / f"sweep_{scenario_key}_{method_key}_point_{pt}"
                mape = load_pair_mape(run_root, filename, compare_dir=compare_dir)
                if mape:
                    results[method_key][scenario_key][str(pt)] = mape
    return results


def build_op_breakdown_visual(scenario_key: str, method_key: str, point_val: int) -> bool:
    run_root = COMPARE_ROOT / f"sweep_{scenario_key}_{method_key}_point_{point_val}"
    actual_dir = run_root / "actual"
    hisim_dir = run_root / "hisim_aic"
    compare_dir = run_root / "compare_aic"
    aic_breakdown_path = hisim_dir / "aic_op_breakdown.jsonl"
    visualizer = SCRIPT_DIR / "visualize_aic_op_breakdown.py"

    if not aic_breakdown_path.exists():
        print(
            "[sweeps] Missing AIC op breakdown JSONL; rerun AIC replay first: "
            f"{aic_breakdown_path}"
        )
        return False
    if not actual_dir.exists():
        print(f"[sweeps] Missing actual dir: {actual_dir}")
        return False
    if not compare_dir.exists():
        compare_dir.mkdir(parents=True, exist_ok=True)

    python = os.environ.get("PYTHON", ENV_DEFAULTS["PYTHON"])
    out_dir = compare_dir / "op_breakdown_visual"
    cmd = [
        python,
        str(visualizer),
        "--actual-dir",
        str(actual_dir),
        "--hisim-dir",
        str(hisim_dir),
        "--compare-dir",
        str(compare_dir),
        "--out-dir",
        str(out_dir),
    ]
    print(
        "[sweeps] Rebuilding AIC/SGLang op breakdown visual: "
        f"Scenario {scenario_key} | Method {method_key} | Point {point_val}"
    )
    res = subprocess.run(
        cmd,
        cwd=str(SCRIPT_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if res.returncode != 0:
        print(f"[sweeps] Op breakdown visualizer failed with code {res.returncode}")
        print("[sweeps] Visualizer log tail:\n" + "\n".join(res.stdout.splitlines()[-40:]))
        return False
    print("[sweeps] " + "\n[sweeps] ".join(res.stdout.strip().splitlines()))
    print(f"[sweeps] Op breakdown visual output dir: {out_dir}")
    return True


def results_have_method_data(results, method_key, scenario_keys, sweep_points) -> bool:
    for scenario_key in scenario_keys:
        for pt in sweep_points:
            if results.get(method_key, {}).get(scenario_key, {}).get(str(pt)):
                return True
    return False


def generate_raw_actual_diagnostic_table(method_key, target_scenarios, sweep_points):
    method = METHODS[method_key]
    rows = []
    for scenario_key in target_scenarios:
        scenario = SCENARIOS[scenario_key]
        scenario_rows = []
        for idx, metric in enumerate(METRIC_KEYS):
            row_values = []
            has_value = False
            for pt in sweep_points:
                run_root = COMPARE_ROOT / f"sweep_{scenario_key}_{method_key}_point_{pt}"
                mape = load_pair_mape(run_root, "raw_actual_stdout_mape.json")
                value = None
                if mape:
                    value = (((mape.get("metrics") or {}).get(metric)) or {}).get("mape_percent")
                if value is None:
                    row_values.append("`N/A`")
                else:
                    has_value = True
                    row_values.append(f"`{value:.2f}%`")
            if has_value:
                row_prefix = f"**{scenario['name']}**" if not scenario_rows else ""
                metric_label = metric.replace("_ms", "").replace("mean_", "")
                scenario_rows.append(
                    f"| {row_prefix} | `{metric_label}` | "
                    + " | ".join(row_values)
                    + " |\n"
                )
        if scenario_rows:
            rows.extend(scenario_rows)
            rows.append("| | | " + " | ".join("" for _ in sweep_points) + " |\n")

    if not rows:
        return ""

    md = f"### Raw vs Actual Diagnostic MAPE for {method_key.replace('_', ' ').title()} Sweep\n\n"
    md += "This table is populated only for points that already have raw SGLang data.\n\n"
    md += "| Scenario | Metric | " + " | ".join(f"{method['xlabel']}={pt}" for pt in sweep_points) + " |\n"
    md += "| :--- | :--- | " + " | ".join("---" for _ in sweep_points) + " |\n"
    md += "".join(rows)

    return md + "\n"

def main():
    parser = argparse.ArgumentParser(description="Run sweeps for SGLang/HiSim timing comparison.")
    parser.add_argument("--pilot", action="store_true", help="Run a quick pilot sweep of BATCH_SIZE=[1, 2] on Scenario C only.")
    parser.add_argument("--full", action="store_true", help="Run the full sweep suite.")
    parser.add_argument("--scenario", type=str, default=None, choices=["a", "b", "c", "d"], help="Scenario to run (a, b, c, or d).")
    parser.add_argument("--method", type=str, default=None, choices=["single_batch", "rps"], help="Method to run (single_batch or rps).")
    parser.add_argument("--point", type=int, default=None, help="Sweep point value (e.g. Batch Size or RPS).")
    parser.add_argument("--op-breakdown-only", action="store_true", help="Only rebuild compare_aic/op_breakdown_visual from existing actual/compare/AIC replay artifacts.")
    parser.add_argument("--MAPE_use_raw", action="store_true", default=True, help="Use raw-vs-HiSim MAPE and enable raw collection/reuse. Set SKIP_RAW_SGLANG_COLLECT=0 to force raw recollection.")
    args = parser.parse_args()
    
    # Check if single point parameters are specified
    has_single_point = (args.scenario is not None or args.method is not None or args.point is not None)
    
    if not args.pilot and not args.full and not has_single_point and not args.op_breakdown_only:
        print("Please specify --pilot, --full, --op-breakdown-only, or at least one of --scenario/--method/--point.")
        sys.exit(1)
        
    if has_single_point:
        sweep_points = [args.point] if args.point is not None else [1, 2, 4, 8, 16, 24, 32]
        target_scenarios = [args.scenario] if args.scenario else ["a", "b", "c", "d"]
        target_methods = [args.method] if args.method else ["single_batch", "rps"]
        print(f"[sweeps] Running custom sweep: Scenarios={target_scenarios}, Methods={target_methods}, Points={sweep_points}...")
    elif args.pilot:
        sweep_points = [1, 2]
        target_scenarios = ["c"]
        target_methods = ["single_batch"]
        print("[sweeps] Running PILOT sweep...")
    else:
        sweep_points = [1, 2, 4, 8, 16, 24, 32]
        target_scenarios = ["a", "b", "c", "d"]
        target_methods = ["single_batch", "rps"]
        print("[sweeps] Running FULL sweep...")

    if args.op_breakdown_only:
        failures = []
        for method_key in target_methods:
            for scenario_key in target_scenarios:
                for pt in sweep_points:
                    if not build_op_breakdown_visual(scenario_key, method_key, pt):
                        failures.append((scenario_key, method_key, pt))
        if failures:
            print(f"[sweeps] Warning: {len(failures)} op breakdown rebuilds failed: {failures}")
            sys.exit(1)
        print("[sweeps] Op breakdown visuals rebuilt successfully.")
        return
        
    # Load existing database if any
    db_path = SCRIPT_DIR / "sweep_results.json"
    aic_db_path = SCRIPT_DIR / "sweep_results_aic.json"
    if db_path.exists():
        try:
            with db_path.open("r") as f:
                results = json.load(f)
        except Exception:
            results = empty_results()
    else:
        results = empty_results()

    if aic_db_path.exists():
        try:
            with aic_db_path.open("r") as f:
                aic_results = json.load(f)
        except Exception:
            aic_results = empty_results()
    else:
        aic_results = empty_results()
        
    # Initialize keys if missing
    for m in METHODS:
        if m not in results:
            results[m] = {}
        if m not in aic_results:
            aic_results[m] = {}
        for s in SCENARIOS:
            if s not in results[m]:
                results[m][s] = {}
            if s not in aic_results[m]:
                aic_results[m][s] = {}
                
    # Run the sweeps
    failures = []
    for method_key in target_methods:
        for scenario_key in target_scenarios:
            for pt in sweep_points:
                # Check if already computed to save time, and verify output folder and comparison results exist
                existing = results[method_key][scenario_key].get(str(pt))
                run_name = f"sweep_{scenario_key}_{method_key}_point_{pt}"
                run_root = COMPARE_ROOT / run_name
                mape_json_path = run_root / "compare_semantic_two_axis" / selected_mape_filename(args.MAPE_use_raw)
                aic_mape_json_path = run_root / "compare_aic" / selected_aic_mape_filename(args.MAPE_use_raw)
                
                temp_env = dict(ENV_DEFAULTS)
                temp_env.update(os.environ)

                force_recollect = os.environ.get("FORCE_RECOLLECT", "0") == "1"
                user_requested_recollect = os.environ.get("SKIP_COLLECT") == "0"
                user_requested_rereplay = os.environ.get("SKIP_REPLAY") == "0"
                user_requested_aic_rereplay = os.environ.get("SKIP_AIC_REPLAY") == "0"
                user_requested_recompare = os.environ.get("SKIP_COMPARE") == "0" or os.environ.get("SKIP_AIC_COMPARE") == "0"
                user_requested_raw_recollect = args.MAPE_use_raw and os.environ.get("SKIP_RAW_SGLANG_COLLECT") == "0"

                config_stale = is_actual_config_stale(run_root, temp_env) or is_aic_config_stale(run_root, temp_env)

                any_recompute_requested = (
                    force_recollect
                    or user_requested_recollect
                    or user_requested_rereplay
                    or user_requested_aic_rereplay
                    or user_requested_recompare
                    or user_requested_raw_recollect
                    or config_stale
                )

                has_all_data = (
                    actual_data_available(run_root)
                    and hisim_replay_available(run_root)
                    and aic_replay_available(run_root)
                    and mape_json_path.exists()
                    and aic_mape_json_path.exists()
                    and (not args.MAPE_use_raw or raw_data_available(run_root))
                )

                if has_all_data and not any_recompute_requested:
                    with mape_json_path.open("r", encoding="utf-8") as f:
                        results[method_key][scenario_key][str(pt)] = json.load(f)
                    with aic_mape_json_path.open("r", encoding="utf-8") as f:
                        aic_results[method_key][scenario_key][str(pt)] = json.load(f)
                    with db_path.open("w", encoding="utf-8") as f:
                        json.dump(results, f, indent=2, sort_keys=True)
                    with aic_db_path.open("w", encoding="utf-8") as f:
                        json.dump(aic_results, f, indent=2, sort_keys=True)
                    print(f"[sweeps] Skipping Scenario {scenario_key} | Method {method_key} | Point {pt} (All trace, replay & MAPE results exist with matching config).")
                    continue
                    
                run_data = run_pipeline(
                    scenario_key,
                    method_key,
                    pt,
                    mape_use_raw=args.MAPE_use_raw,
                )
                if run_data:
                    results[method_key][scenario_key][str(pt)] = run_data
                    # Save incremental results to prevent data loss
                    with db_path.open("w") as f:
                        json.dump(results, f, indent=2, sort_keys=True)
                    aic_mape = load_pair_mape(
                        run_root,
                        selected_aic_mape_filename(args.MAPE_use_raw),
                        compare_dir="compare_aic",
                    )
                    if aic_mape:
                        aic_results[method_key][scenario_key][str(pt)] = aic_mape
                        with aic_db_path.open("w") as f:
                            json.dump(aic_results, f, indent=2, sort_keys=True)
                else:
                    failures.append((scenario_key, method_key, pt))

            if not check_scenario_method_results(
                method_key,
                scenario_key,
                sweep_points,
                mape_use_raw=args.MAPE_use_raw,
            ):
                failures.append((scenario_key, method_key, "result_check"))
                    
    print("\n[sweeps] Sweeps executed.")
    if failures:
        print(f"[sweeps] Warning: {len(failures)} runs failed: {failures}")
    else:
        print("[sweeps] All runs succeeded!")
        
    # Generate plots and markdown
    md_content = "# Benchmark Sweep Report\n\n"
    actual_hisim_results = (
        load_existing_mape_results(
            target_methods,
            target_scenarios,
            sweep_points,
            mape_use_raw=False,
        )
        if args.MAPE_use_raw
        else None
    )
    
    for method_key in target_methods:
        png_name = f"{method_key}_sweep.png"
        png_path = SCRIPT_DIR / png_name
        plot_curves(
            results,
            method_key,
            sweep_points,
            png_path,
            target_scenarios=target_scenarios,
            mape_use_raw=args.MAPE_use_raw,
            aic_results=aic_results,
        )
        
        md_content += f"## {method_key.replace('_', ' ').title()} Sweep Analysis\n\n"
        md_content += f"![{method_key.title()} Curve Graph]({png_name})\n\n"
        md_content += generate_mape_markdown_table(
            results,
            method_key,
            sweep_points,
            target_scenarios=target_scenarios,
            mape_use_raw=args.MAPE_use_raw,
        )
        md_content += "\n"
        if results_have_method_data(aic_results, method_key, target_scenarios, sweep_points):
            md_content += generate_mape_markdown_table(
                aic_results,
                method_key,
                sweep_points,
                target_scenarios=target_scenarios,
                mape_use_raw=args.MAPE_use_raw,
                pair_label=(
                    "Raw vs AIC-HiSim (Client-Visible)"
                    if args.MAPE_use_raw
                    else "Actual vs AIC-HiSim (Client-Visible)"
                ),
            )
            md_content += "\n"
        if args.MAPE_use_raw and actual_hisim_results and results_have_method_data(
            actual_hisim_results,
            method_key,
            target_scenarios,
            sweep_points,
        ):
            actual_png_name = f"{method_key}_actual_hisim_sweep.png"
            actual_png_path = SCRIPT_DIR / actual_png_name
            plot_curves(
                actual_hisim_results,
                method_key,
                sweep_points,
                actual_png_path,
                target_scenarios=target_scenarios,
                mape_use_raw=False,
            )
            md_content += "### Actual vs HiSim Comparison\n\n"
            md_content += f"![{method_key.title()} Actual vs HiSim Curve Graph]({actual_png_name})\n\n"
            md_content += generate_mape_markdown_table(
                actual_hisim_results,
                method_key,
                sweep_points,
                target_scenarios=target_scenarios,
                mape_use_raw=False,
            )
            md_content += "\n"
        md_content += generate_raw_actual_diagnostic_table(method_key, target_scenarios, sweep_points)
        md_content += "\n\n---\n\n"
        
    # Write report file
    report_path = SCRIPT_DIR / "sweep_report.md"
    report_path.write_text(md_content, encoding="utf-8")
        
if __name__ == "__main__":
    main()
