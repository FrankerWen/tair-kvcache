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
ACC_BENCH_DIR = "acc_bench"
ACC_BENCH_COMPARE_DIR = f"{ACC_BENCH_DIR}/compare"
ACC_BENCH_MAPE_FILENAME = "acc_bench_mape.json"
ACC_BENCH_HISIM_MAPE_FILENAME = "acc_bench_hisim_mape.json"
ACC_BENCH_DB_FILENAME = "sweep_results_acc_bench.json"
ACC_REPORT_FILENAME = "sweep_acc_report.md"
DIAGNOSTIC_REPORT_FILENAME = "sweep_diagnostic_report.md"
REPORT_INDEX_FILENAME = "sweep_report.md"


def report_root() -> Path:
    COMPARE_ROOT.mkdir(parents=True, exist_ok=True)
    return COMPARE_ROOT


def report_output_path(filename: str) -> Path:
    return report_root() / filename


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
    "MODEL_DIR": str(ALIGN_RUNTIME_ROOT / "model_cache/DeepSeek-V3_layers7_maxpos163840"),
    "NUM_LAYERS": "7",
    "MAX_POSITION_EMBEDDINGS": "163840",
    "TP_SIZE": "1",
    "LOAD_FORMAT": "dummy",
    "MAX_TOTAL_TOKENS": "655360",
    "MEM_FRACTION_STATIC": "0.8",
    "CHUNKED_PREFILL_SIZE": "8192",
    "REPLAY_OUTPUT_LENGTH_SOURCE": "requested",
    "ACTUAL_SGLANG_WARMUP_REQUESTS": "3",
    "ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP": "1",
    "ACTUAL_SGLANG_WARMUP_RID_PREFIX": "actual_warmup",
    "ACTUAL_SGLANG_CUDA_TIMING_MODE": "off",
    "ACTUAL_SGLANG_STREAM": "1",
    "HISIM_REPLAY_DURATION_SOURCE": "torch_profile_gpu_kernel_total",
    "AIC_HISIM_REPLAY": "1",
    "AIC_REPLAY_DURATION_SOURCE": "actual",
    "AIC_SIM_ACCELERATOR_NAME": "NVIDIA H100 PCIe",
    "AIC_DEVICE_NAME": "h100_pcie",
    "AIC_DATABASE_MODE": "HYBRID",
    "AIC_STRICT_WORKLOAD_DISTRIBUTION": "0",
    "SGLANG_EP_DISPATCH_ALGORITHM": "fake",
    "SGLANG_DISABLE_SHARED_EXPERTS_FUSION": "1",
    "AIC_WORKLOAD_DISTRIBUTION": "balanced",
    "AIC_MOE_BACKEND": "",
    "SGLANG_ENABLE_JIT_DEEPGEMM": "1",
    "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM": "1",
    "REAL_CUDA_VISIBLE_DEVICES": "4",
    "CUDA_VISIBLE_DEVICES": "4",
    "SKIP_COLLECT": "1",
    "SKIP_REPLAY": "0",
    "SKIP_COMPARE": "0",
    "RAW_SGLANG_WARMUP_REQUESTS": "3",
    "RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP": "1",
    "RAW_SGLANG_STREAM": "1",
    "MAPE_USE_RAW": "1",
    "DISABLE_OVERLAP_SCHEDULE": "0",
    "DISABLE_CUDA_GRAPH": "0",
    "CUDA_GRAPH_MAX_BS": "64",
    "PORT": "31020",
    "RAW_PORT": "31021",
    "CLIENT_TIMEOUT": "180",
    "SERVER_READY_TIMEOUT": "180",
    "ACC_BENCH_COMPARE": "1",
    "ACC_BENCH_REAL_PORT": "31020",
    "ACC_BENCH_SIM_PORT": "31022",
    "ACC_REAL_WARMUP_REQUESTS": "3",
    "ACC_SIM_WARMUP_REQUESTS": "0",
    "ACC_BENCH_FLUSH_CACHE": "0",
    "BENCH_REQUEST_ID_PREFIX": "acc_bench",
    "BENCH_SEED": "1"
}


def expected_aic_workload_distribution(env: dict | None = None) -> str:
    """Return the AIC distribution contract used to validate replay artifacts."""
    source = os.environ if env is None else env
    return str(source.get("AIC_WORKLOAD_DISTRIBUTION", ENV_DEFAULTS["AIC_WORKLOAD_DISTRIBUTION"]))


SCENARIOS = {
    "a": {"input_len": 32768, "output_len": 128, "prefix_len": 0, "name": "Long Input, Short Output (No Prefix)"},
    "b": {"input_len": 32768, "output_len": 128, "prefix_len": 29491, "name": "Long Input, Short Output (90% Prefix)"},
    "c": {"input_len": 512, "output_len": 128, "prefix_len": 0, "name": "Short Input, Short Output (No Prefix)"},
    "d": {"input_len": 512, "output_len": 1024, "prefix_len": 0, "name": "Short Input, Long Output (No Prefix)"}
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


def selected_server_mape_filename(mape_use_raw: bool) -> str:
    return "raw_hisim_stdout_mape.json" if mape_use_raw else "actual_hisim_stdout_mape.json"


def selected_aic_server_mape_filename(mape_use_raw: bool) -> str:
    return "raw_hisim_aic_stdout_mape.json" if mape_use_raw else "actual_hisim_aic_stdout_mape.json"


def selected_compare_dir(aic: bool = False) -> str:
    return "compare_aic" if aic else "compare_semantic_two_axis"


def env_value(env: dict, name: str, default: str | None = None) -> str | None:
    if name in env:
        return env[name]
    return default


def env_enabled(name: str, default: str = "0") -> bool:
    value = env_value(os.environ, name, default)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def acc_bench_compare_dir() -> str:
    return ACC_BENCH_COMPARE_DIR


def acc_bench_mape_filename() -> str:
    return ACC_BENCH_MAPE_FILENAME


def acc_bench_hisim_mape_filename() -> str:
    return ACC_BENCH_HISIM_MAPE_FILENAME


def acc_bench_mape_locations() -> tuple[tuple[str, str], ...]:
    return (
        (ACC_BENCH_COMPARE_DIR, ACC_BENCH_MAPE_FILENAME),
    )


def acc_bench_hisim_mape_locations() -> tuple[tuple[str, str], ...]:
    return (
        (ACC_BENCH_COMPARE_DIR, ACC_BENCH_HISIM_MAPE_FILENAME),
    )


def acc_bench_result_path(run_root: Path) -> Path:
    return run_root / acc_bench_compare_dir() / acc_bench_mape_filename()


def existing_acc_bench_result_path(run_root: Path) -> Path | None:
    path = acc_bench_result_path(run_root)
    return path if path.exists() else None


def _load_latest_jsonl_row(path: Path) -> dict | None:
    if not path.exists():
        return None
    latest = None
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if isinstance(row, dict):
                    latest = row
    except Exception:
        return None
    return latest


def _load_json_file(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            row = json.load(f)
    except Exception:
        return None
    return row if isinstance(row, dict) else None


def acc_raw_metrics_path(run_root: Path) -> Path | None:
    report = None
    result_path = existing_acc_bench_result_path(run_root)
    if result_path is not None:
        try:
            with result_path.open("r", encoding="utf-8") as f:
                report = json.load(f)
        except Exception:
            report = None
    artifacts = (report or {}).get("artifacts") or {}
    candidates = [
        artifacts.get("raw_output_jsonl"),
        artifacts.get("real_output_jsonl"),
        str(run_root / ACC_BENCH_DIR / "raw" / "bench_metrics.jsonl"),
        str(run_root / ACC_BENCH_DIR / "real" / "bench_metrics.jsonl"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if path.exists():
            return path
    return None


def materialize_raw_from_acc_bench(run_root: Path, *, force: bool = False) -> bool:
    """Create the raw_sglang summary files from an existing ACC raw bench run.

    The debug compare path can consume aggregate bench_serving metrics from
    raw_sglang/client_metrics.jsonl plus a minimal raw_events.jsonl config row.
    This lets ACC+debug skip a second raw collection when ACC already measured it.
    """
    raw_dir = run_root / "raw_sglang"
    raw_metrics_path = raw_dir / "client_metrics.jsonl"
    raw_events_path = raw_dir / "raw_events.jsonl"
    if not force and raw_metrics_path.exists() and raw_events_path.exists():
        return True

    source_path = acc_raw_metrics_path(run_root)
    if source_path is None:
        return False
    row = _load_latest_jsonl_row(source_path)
    if not row:
        return False

    raw_dir.mkdir(parents=True, exist_ok=True)
    row = dict(row)
    row.setdefault("source", "acc_bench_raw")
    row.setdefault("collector", "raw_sglang_bench_serving")
    raw_metrics_path.write_text(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (raw_dir / "summary.json").write_text(
        json.dumps(row, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    event = {
        "schema": "hisim_sglang_raw.v1",
        "source": "raw_sglang",
        "event": "raw_collect_config",
        "phase": "instant",
        "ts": time.time(),
        "collector": "acc_bench_raw_reuse",
        "server_entrypoint": "hisim.simulation.bench_serving --bench-mode normal",
        "acc_bench_metrics_path": str(source_path),
        "acc_bench_raw_dir": str(source_path.parent),
        "warmup_request_count": int(
            os.environ.get(
                "ACC_REAL_WARMUP_REQUESTS",
                os.environ.get("RAW_SGLANG_WARMUP_REQUESTS", ENV_DEFAULTS["RAW_SGLANG_WARMUP_REQUESTS"]),
            )
            or 0
        ),
    }
    raw_events_path.write_text(
        json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    copy_map = {
        "server.log": "server.log",
        "bench.stdout.log": "client.stdout.log",
        "bench_metrics.json": "bench_metrics.json",
    }
    for src_name, dst_name in copy_map.items():
        src = source_path.parent / src_name
        if src.exists():
            try:
                shutil.copyfile(src, raw_dir / dst_name)
            except OSError:
                pass
    return True


def empty_results() -> dict:
    return {
        method_key: {scenario_key: {} for scenario_key in SCENARIOS}
        for method_key in METHODS
    }


def raw_data_available(run_root: Path) -> bool:
    raw_dir = run_root / "raw_sglang"
    return (raw_dir / "raw_events.jsonl").exists() and (raw_dir / "client_metrics.jsonl").exists()


def write_raw_summary_from_metrics(raw_dir: Path) -> bool:
    row = _load_latest_jsonl_row(raw_dir / "client_metrics.jsonl")
    if not row:
        return False
    (raw_dir / "summary.json").write_text(
        json.dumps(row, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return True


def raw_lead_dataset_path(run_root: Path) -> Path | None:
    path = run_root / "bench_serving_dataset.jsonl"
    return path if path.exists() else None


def raw_sglang_uses_generate(run_root: Path) -> bool:
    path = run_root / "raw_sglang" / "raw_events.jsonl"
    if not path.exists():
        return False
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if row.get("endpoint") == "/generate" and row.get("event") in {
                    "raw_request_begin",
                    "raw_request_e2e",
                }:
                    return True
    except OSError:
        return False
    return False


def raw_baseline_available_for_method(run_root: Path, method_key: str) -> bool:
    if not raw_data_available(run_root):
        return False
    if method_key == "single_batch":
        return raw_sglang_uses_generate(run_root)
    return True


def raw_lead_available(
    run_root: Path,
    method_key: str,
    *,
    input_len: int,
    output_len: int,
    num_prompts: int,
) -> bool:
    if not raw_baseline_available_for_method(run_root, method_key):
        return False
    metrics_path = reusable_raw_sglang_metrics_path(
        run_root,
        input_len=input_len,
        output_len=output_len,
        num_prompts=num_prompts,
    )
    if metrics_path is None:
        return False
    if method_key == "single_batch":
        return True
    return raw_lead_dataset_path(run_root) is not None


def build_point_workload_env(
    scenario_key: str,
    method_key: str,
    point_val: int,
) -> tuple[dict, int, float]:
    scenario = SCENARIOS[scenario_key]
    method = METHODS[method_key]
    run_root = COMPARE_ROOT / f"sweep_{scenario_key}_{method_key}_point_{point_val}"

    env = dict(ENV_DEFAULTS)
    env.update(os.environ)
    env["RUN_ROOT"] = str(run_root)
    env["RAW_DIR"] = str(run_root / "raw_sglang")
    env["WORKLOAD_MODE"] = method["workload_mode"]
    env["GENERATE_INPUT_LEN"] = str(scenario["input_len"])
    env["GENERATE_OUTPUT_LEN"] = str(scenario["output_len"])
    env["GENERATE_SHARED_PREFIX_LEN"] = str(scenario["prefix_len"])
    env["BENCH_DATASET_PATH"] = str(run_root / "bench_serving_dataset.jsonl")

    if method_key == "single_batch":
        num_prompts = int(point_val)
        request_rate = float("inf")
        env["BATCH_SIZE"] = str(point_val)
        env["GENERATE_BATCH_SIZE"] = str(point_val)
        env["NUM_PROMPTS"] = str(num_prompts)
        env["REQUEST_RATE"] = "inf"
        env["RANDOM_INPUT_LEN"] = str(scenario["input_len"])
        env["RANDOM_OUTPUT_LEN"] = str(scenario["output_len"])
    else:
        num_prompts, request_rate = acc_bench_workload(method_key, point_val)
        env["REQUEST_RATE"] = str(point_val)
        env["NUM_PROMPTS"] = str(num_prompts)
        env["RANDOM_INPUT_LEN"] = str(scenario["input_len"])
        env["RANDOM_OUTPUT_LEN"] = str(scenario["output_len"])

    return env, num_prompts, request_rate


def ensure_raw_lead_point(scenario_key: str, method_key: str, point_val: int) -> bool:
    scenario = SCENARIOS[scenario_key]
    run_root = COMPARE_ROOT / f"sweep_{scenario_key}_{method_key}_point_{point_val}"
    env, num_prompts, _ = build_point_workload_env(scenario_key, method_key, point_val)
    force_raw = (
        os.environ.get("FORCE_RECOLLECT", "0") == "1"
        or os.environ.get("SKIP_RAW_SGLANG_COLLECT") == "0"
        or env_enabled("FORCE_RAW_LEAD")
    )

    if raw_lead_available(
        run_root,
        method_key,
        input_len=int(scenario["input_len"]),
        output_len=int(scenario["output_len"]),
        num_prompts=num_prompts,
    ) and not force_raw:
        print(
            f"[sweeps] Reusing raw lead baseline: Scenario {scenario_key} | "
            f"Method {method_key} | Point {point_val}"
        )
        write_raw_summary_from_metrics(run_root / "raw_sglang")
        return True

    print(
        f"[sweeps] RUNNING raw lead baseline: Scenario {scenario_key} "
        f"({scenario['name']}) | Method {method_key} | Point {point_val}"
    )
    free_ports()
    start_time = time.time()
    try:
        timeout_s = int(
            env_value(
                env,
                "RAW_LEAD_POINT_TIMEOUT_SEC",
                env.get("SWEEP_POINT_TIMEOUT_SEC", "2400"),
            )
        )
        res = subprocess.run(
            ["bash", "./run_raw_sglang_collect.sh"],
            cwd=str(SCRIPT_DIR),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        print(f"[sweeps] Raw lead timeout after {timeout_s} seconds.")
        free_ports()
        return False

    duration = time.time() - start_time
    print(f"[sweeps] Raw lead completed in {duration:.1f}s with code {res.returncode}")
    if res.returncode != 0:
        print("[sweeps] Raw lead failed. Log tail:\n" + "\n".join(res.stdout.splitlines()[-60:]))
        return False

    ok = raw_lead_available(
        run_root,
        method_key,
        input_len=int(scenario["input_len"]),
        output_len=int(scenario["output_len"]),
        num_prompts=num_prompts,
    )
    if not ok:
        print(f"[sweeps] Raw lead output failed validation under {run_root / 'raw_sglang'}")
    else:
        write_raw_summary_from_metrics(run_root / "raw_sglang")
    return ok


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


def configure_raw_baseline(
    env: dict,
    run_root: Path,
    *,
    method_key: str,
    mape_use_raw: bool,
    force_recollect: bool,
    raw_lead_ready: bool = False,
) -> None:
    """Configure raw baseline collection; the skip flag only matters when raw is enabled."""
    if not mape_use_raw:
        env["RAW_SGLANG_COLLECT"] = "0"
        env.pop("SKIP_RAW_SGLANG_COLLECT", None)
        return

    env["RAW_SGLANG_COLLECT"] = "1"
    if raw_lead_ready:
        env["SKIP_RAW_SGLANG_COLLECT"] = "1"
        return
    if "SKIP_RAW_SGLANG_COLLECT" in os.environ:
        return

    # If actual collect is re-run (SKIP_COLLECT=0), raw collect must also re-run!
    if env.get("SKIP_COLLECT") == "0":
        env["SKIP_RAW_SGLANG_COLLECT"] = "0"
        return

    should_reuse_raw = raw_baseline_available_for_method(run_root, method_key) and not force_recollect
    env["SKIP_RAW_SGLANG_COLLECT"] = "1" if should_reuse_raw else "0"


def get_metric_pair(run_data: dict, metric: str) -> tuple[float | None, float | None, str, str]:
    baseline = str(run_data.get("baseline") or "actual")
    prediction = str(run_data.get("prediction") or "hisim")
    row = ((run_data.get("metrics") or {}).get(metric)) or {}
    return row.get(baseline), row.get(prediction), baseline, prediction


def metric_value_for_series(run_data: dict | None, metric: str, series: str):
    if not run_data:
        return None
    row = ((run_data.get("metrics") or {}).get(metric)) or {}
    baseline = str(run_data.get("baseline") or "")
    prediction = str(run_data.get("prediction") or "")

    if series == "raw":
        for key in ("raw", "raw_sglang", "raw_sglang_bench_serving"):
            if key in row:
                return row.get(key)
        if baseline in {"actual_bench_serving", "real", "actual_sglang_bench_serving"}:
            return row.get(baseline)
        return row.get(baseline) if baseline and baseline != "actual" else None

    if series == "hisim":
        if "hisim" in row:
            return row.get("hisim")
        if prediction == "hisim":
            return row.get(prediction)
        return None

    if series == "hisim_aic":
        for key in ("hisim_aic", "aic_hisim", "hisim_simulation_bench_serving"):
            if key in row:
                return row.get(key)
        if prediction in {"hisim_aic", "hisim_simulation_bench_serving"}:
            return row.get(prediction)
        return None

    return row.get(series)


def acc_bench_applies_to_method(method_key: str) -> bool:
    return method_key != "single_batch"


def mape_for_series_pair(
    baseline_run: dict | None,
    metric: str,
    *,
    baseline_series: str,
    prediction_series: str,
):
    baseline_value = metric_value_for_series(baseline_run, metric, baseline_series)
    prediction_value = metric_value_for_series(baseline_run, metric, prediction_series)
    if not is_finite_number(baseline_value) or not is_finite_number(prediction_value):
        return None
    baseline_float = float(baseline_value)
    if baseline_float == 0.0:
        return 0.0 if float(prediction_value) == 0.0 else None
    return abs(float(prediction_value) - baseline_float) / abs(baseline_float) * 100.0


def mape_between_series(
    baseline_run: dict | None,
    prediction_run: dict | None,
    metric: str,
    *,
    baseline_series: str,
    prediction_series: str,
):
    baseline_value = metric_value_for_series(baseline_run, metric, baseline_series)
    prediction_value = metric_value_for_series(prediction_run, metric, prediction_series)
    if not is_finite_number(baseline_value) or not is_finite_number(prediction_value):
        return None
    baseline_float = float(baseline_value)
    if baseline_float == 0.0:
        return 0.0 if float(prediction_value) == 0.0 else None
    return abs(float(prediction_value) - baseline_float) / abs(baseline_float) * 100.0


def is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def reusable_raw_sglang_metrics_path(
    run_root: Path,
    *,
    input_len: int,
    output_len: int,
    num_prompts: int,
) -> Path | None:
    path = run_root / "raw_sglang" / "client_metrics.jsonl"
    row = _load_latest_jsonl_row(path)
    if not row:
        return None
    if row.get("completed") != num_prompts:
        return None

    input_lens = row.get("input_lens")
    if isinstance(input_lens, list) and input_lens:
        if any(value != input_len for value in input_lens):
            return None
    elif row.get("total_input_tokens") not in (None, input_len * num_prompts):
        return None

    output_lens = row.get("output_lens")
    if isinstance(output_lens, list) and output_lens:
        if any(value != output_len for value in output_lens):
            return None
    elif row.get("total_output_tokens") not in (None, output_len * num_prompts):
        return None

    if not all(is_finite_number(row.get(metric)) for metric in METRIC_KEYS):
        return None
    return path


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
    current_device = env.get("AIC_DEVICE_NAME", ENV_DEFAULTS["AIC_DEVICE_NAME"])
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

    past_strict = config.get("strict_workload_distribution")
    current_strict = str(
        env.get("AIC_STRICT_WORKLOAD_DISTRIBUTION", ENV_DEFAULTS["AIC_STRICT_WORKLOAD_DISTRIBUTION"])
    ).strip().lower() in {"1", "true", "yes", "on"}
    if past_strict is not None and bool(past_strict) != current_strict:
        print(
            f"[sweeps] AIC replay config invalidated for {run_root.name}: "
            f"strict_workload_distribution changed ({bool(past_strict)!r} -> {current_strict!r})"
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
    expected_aic_distribution = expected_aic_workload_distribution()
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
            expected_aic_device = env.get(
                "AIC_DEVICE_NAME", ENV_DEFAULTS["AIC_DEVICE_NAME"]
            )
            if aic_config.get("device_name") != expected_aic_device:
                point_issues.append(
                    f"AIC device_name={aic_config.get('device_name')!r}, "
                    f"expected {expected_aic_device!r}"
                )
            if aic_config.get("backend_version") != "0.5.9":
                point_issues.append(
                    f"AIC backend_version={aic_config.get('backend_version')!r}, expected '0.5.9'"
                )
            if aic_config.get("workload_distribution") != expected_aic_distribution:
                point_issues.append(
                    "AIC workload_distribution="
                    f"{aic_config.get('workload_distribution')!r}, expected {expected_aic_distribution!r}"
                )
            expected_aic_strict = str(
                env.get(
                    "AIC_STRICT_WORKLOAD_DISTRIBUTION",
                    ENV_DEFAULTS["AIC_STRICT_WORKLOAD_DISTRIBUTION"],
                )
            ).strip().lower() in {"1", "true", "yes", "on"}
            if aic_config.get("strict_workload_distribution") is None or bool(
                aic_config.get("strict_workload_distribution")
            ) != expected_aic_strict:
                point_issues.append(
                    "AIC strict_workload_distribution="
                    f"{aic_config.get('strict_workload_distribution')!r}, "
                    f"expected {expected_aic_strict!r}"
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

    check_dir = report_root() / "sweep_checks"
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
    print("[sweeps] Ensuring ports 31020, 31021, and 31022 are free...")
    fuser = shutil.which("fuser")
    if fuser:
        subprocess.run([fuser, "-k", "-n", "tcp", "31020", "31021", "31022"], check=False)
    pkill = shutil.which("pkill")
    if pkill:
        for pattern in ("sglang.launch_server", "sglang.srt", "sglang.bench_serving"):
            subprocess.run([pkill, "-9", "-f", pattern], check=False)
    time.sleep(2)

def run_pipeline(
    scenario_key,
    method_key,
    point_val,
    *,
    mape_use_raw=False,
    raw_lead_ready=False,
    raw_lead_refreshed=False,
):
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
        method_key=method_key,
        mape_use_raw=mape_use_raw,
        force_recollect=force_recollect,
        raw_lead_ready=raw_lead_ready,
    )

    # Cascading rule: if collect or replay is re-run (not skipped), compare / MAPE MUST be recomputed!
    if env["SKIP_COLLECT"] == "0" or env["SKIP_REPLAY"] == "0":
        env["SKIP_COMPARE"] = "0"
    elif raw_lead_refreshed:
        env["SKIP_COMPARE"] = "0"
    elif "SKIP_COMPARE" in os.environ:
        env["SKIP_COMPARE"] = os.environ["SKIP_COMPARE"]

    if env["SKIP_COLLECT"] == "0" or env["SKIP_AIC_REPLAY"] == "0":
        env["SKIP_AIC_COMPARE"] = "0"
    elif raw_lead_refreshed:
        env["SKIP_AIC_COMPARE"] = "0"
    elif "SKIP_AIC_COMPARE" in os.environ:
        env["SKIP_AIC_COMPARE"] = os.environ["SKIP_AIC_COMPARE"]

        
    # Remove old MAPE files before running pipeline to avoid returning stale cache on error
    mape_json_path = run_root / "compare_semantic_two_axis" / selected_mape_filename(mape_use_raw)
    aic_mape_json_path = run_root / "compare_aic" / selected_aic_mape_filename(mape_use_raw)
    mape_json_paths = [
        mape_json_path,
        run_root / "compare_semantic_two_axis" / selected_server_mape_filename(mape_use_raw),
    ]
    aic_mape_json_paths = [
        aic_mape_json_path,
        run_root / "compare_aic" / selected_aic_server_mape_filename(mape_use_raw),
    ]
    if env.get("SKIP_COMPARE") == "0":
        for path in mape_json_paths:
            if path.exists():
                path.unlink()
    if env.get("SKIP_AIC_COMPARE") == "0":
        for path in aic_mape_json_paths:
            if path.exists():
                path.unlink()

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


def plot_acc_curves(
    acc_results,
    hisim_server_results,
    aic_server_results,
    method_key,
    sweep_points,
    output_png,
    *,
    target_scenarios=None,
):
    print(f"[sweeps] Generating ACC plots for {method_key}...")
    if "seaborn-v0_8-whitegrid" in plt.style.available:
        plt.style.use("seaborn-v0_8-whitegrid")
    else:
        plt.style.use("ggplot")

    scenario_keys = list(target_scenarios or sorted(SCENARIOS.keys()))
    fig_height = max(4, 4 * len(scenario_keys))
    fig, axes = plt.subplots(len(scenario_keys), 5, figsize=(25, fig_height), sharex=True, squeeze=False)
    if method_key == "single_batch":
        source_label = "/generate raw vs HiSim server replay / HiSim+AIC"
        hisim_label = "hisim (actual replay)"
    else:
        source_label = "bench_serving raw vs HiSim simulation (actual batch duration) / HiSim+AIC"
        hisim_label = "hisim (simulation, actual duration)"
    fig.suptitle(
        f"ACC Accuracy Comparison: {source_label} ({METHODS[method_key]['xlabel']} Sweep)",
        fontsize=22,
        weight="bold",
    )

    method = METHODS[method_key]
    for r_idx, scenario_key in enumerate(scenario_keys):
        scenario = SCENARIOS[scenario_key]
        for c_idx, metric in enumerate(METRIC_KEYS):
            ax = axes[r_idx, c_idx]
            x_raw, y_raw = [], []
            x_hisim, y_hisim = [], []
            x_aic, y_aic = [], []

            for pt in sweep_points:
                acc_run = (
                    acc_results.get(method_key, {}).get(scenario_key, {}).get(str(pt))
                    if acc_bench_applies_to_method(method_key)
                    else None
                )
                hisim_run = hisim_server_results.get(method_key, {}).get(scenario_key, {}).get(str(pt))
                aic_run = aic_server_results.get(method_key, {}).get(scenario_key, {}).get(str(pt))

                raw_value = (
                    metric_value_for_series(acc_run, metric, "raw")
                    if acc_run
                    else (
                        metric_value_for_series(hisim_run, metric, "raw")
                        if hisim_run
                        else metric_value_for_series(aic_run, metric, "raw")
                    )
                )
                aic_value = (
                    metric_value_for_series(acc_run, metric, "hisim_aic")
                    if acc_run
                    else metric_value_for_series(aic_run, metric, "hisim_aic")
                )
                hisim_value = metric_value_for_series(hisim_run, metric, "hisim")

                if raw_value is not None:
                    x_raw.append(pt)
                    y_raw.append(raw_value)
                if hisim_value is not None:
                    x_hisim.append(pt)
                    y_hisim.append(hisim_value)
                if aic_value is not None:
                    x_aic.append(pt)
                    y_aic.append(aic_value)

            if x_raw:
                ax.plot(x_raw, y_raw, label="raw", color="#ff7f0e", linestyle="--", linewidth=2.5, marker="x", zorder=2)
            if x_aic:
                ax.plot(x_aic, y_aic, label="hisim+aic", color="#2ca02c", linewidth=2.5, marker="s", zorder=3)
            if x_hisim:
                ax.plot(
                    x_hisim,
                    y_hisim,
                    label=hisim_label,
                    color="#1f77b4",
                    linewidth=2.5,
                    marker="o",
                    markersize=8,
                    markerfacecolor="white",
                    markeredgewidth=2,
                    zorder=4,
                )

            ax.set_title(f"{scenario['name']}\n{METRIC_LABELS[metric]}", fontsize=10, weight="semibold")
            if r_idx == len(scenario_keys) - 1:
                ax.set_xlabel(method["xlabel"], fontsize=10)
            ax.grid(True, linestyle="--", alpha=0.6)
            if r_idx == 0 and c_idx == 0:
                ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", shadow=True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(output_png, dpi=150)
    plt.close()
    print(f"[sweeps] ACC plots saved to {output_png}")


def generate_mape_markdown_table(
    results,
    method_key,
    sweep_points,
    *,
    target_scenarios=None,
    mape_use_raw=False,
    pair_label=None,
    heading_level=3,
):
    method = METHODS[method_key]
    pair = pair_label or ("Raw vs HiSim (Client-Visible)" if mape_use_raw else "Actual vs HiSim (Client-Visible)")
    heading = "#" * heading_level
    md = f"{heading} {pair} MAPE Summary Table for {method_key.replace('_', ' ').title()} Sweep\n\n"
    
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


def generate_acc_mape_markdown_table(
    acc_results,
    hisim_server_results,
    aic_server_results,
    method_key,
    sweep_points,
    *,
    target_scenarios=None,
):
    method = METHODS[method_key]
    source_label = "/generate Raw vs HiSim+AIC" if method_key == "single_batch" else "ACC Raw vs HiSim+AIC"
    md = f"### {source_label} MAPE Summary Table for {method_key.replace('_', ' ').title()} Sweep\n\n"
    md += "| Scenario | Metric | " + " | ".join(f"{method['xlabel']}={pt}" for pt in sweep_points) + " | Average MAPE |\n"
    md += "| :--- | :--- | " + " | ".join("---" for _ in sweep_points) + " | :--- |\n"

    scenario_keys = list(target_scenarios or sorted(SCENARIOS.keys()))
    for scenario_key in scenario_keys:
        scenario = SCENARIOS[scenario_key]
        scenario_started = False
        for metric in METRIC_KEYS:
            row_values = []
            mape_vals = []
            has_value = False
            for pt in sweep_points:
                acc_run = (
                    acc_results.get(method_key, {}).get(scenario_key, {}).get(str(pt))
                    if acc_bench_applies_to_method(method_key)
                    else None
                )
                aic_run = aic_server_results.get(method_key, {}).get(scenario_key, {}).get(str(pt))
                value = mape_between_series(
                    acc_run or aic_run,
                    acc_run or aic_run,
                    metric,
                    baseline_series="raw",
                    prediction_series="hisim_aic",
                )
                if value is None:
                    row_values.append("`N/A`")
                else:
                    has_value = True
                    mape_vals.append(value)
                    row_values.append(f"`{value:.2f}%`")
            if not has_value:
                continue
            row_prefix = f"**{scenario['name']}**" if not scenario_started else ""
            scenario_started = True
            metric_label = metric.replace("_ms", "").replace("mean_", "")
            avg = sum(mape_vals) / len(mape_vals) if mape_vals else None
            avg_str = "`N/A`" if avg is None else f"**`{avg:.2f}%`**"
            md += (
                f"| {row_prefix} | `{metric_label}` | "
                + " | ".join(row_values)
                + f" | {avg_str} |\n"
            )
        if scenario_started:
            md += "| | | " + " | ".join("" for _ in sweep_points) + " | |\n"

    return md + "\n"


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
    filename = selected_aic_mape_filename(mape_use_raw) if aic else selected_mape_filename(mape_use_raw)
    compare_dir = selected_compare_dir(aic)
    return load_existing_named_mape_results(
        method_keys,
        scenario_keys,
        sweep_points,
        filename,
        compare_dir=compare_dir,
    )


def load_existing_server_mape_results(method_keys, scenario_keys, sweep_points, *, mape_use_raw: bool, aic: bool = False) -> dict:
    filename = selected_aic_server_mape_filename(mape_use_raw) if aic else selected_server_mape_filename(mape_use_raw)
    compare_dir = selected_compare_dir(aic)
    return load_existing_named_mape_results(
        method_keys,
        scenario_keys,
        sweep_points,
        filename,
        compare_dir=compare_dir,
    )


def load_existing_named_mape_results(
    method_keys,
    scenario_keys,
    sweep_points,
    filename: str,
    *,
    compare_dir: str = "compare_semantic_two_axis",
) -> dict:
    results = empty_results()
    for method_key in method_keys:
        for scenario_key in scenario_keys:
            for pt in sweep_points:
                run_root = COMPARE_ROOT / f"sweep_{scenario_key}_{method_key}_point_{pt}"
                if (
                    method_key == "single_batch"
                    and filename.startswith("raw_")
                    and not raw_sglang_uses_generate(run_root)
                ):
                    continue
                mape = load_pair_mape(run_root, filename, compare_dir=compare_dir)
                if mape:
                    results[method_key][scenario_key][str(pt)] = mape
    return results


def ensure_raw_server_aic_compare_results(method_keys, scenario_keys, sweep_points) -> None:
    if "rps" not in method_keys:
        return
    try:
        from build_raw_server_metrics import process_point
    except Exception as exc:
        print(f"[sweeps] WARNING: cannot import raw client meta metrics builder: {exc}")
        return

    for scenario_key in scenario_keys:
        for pt in sweep_points:
            run_root = COMPARE_ROOT / f"sweep_{scenario_key}_rps_point_{pt}"
            raw_path = run_root / "raw_sglang" / "client_metrics.jsonl"
            pred_path = run_root / ACC_BENCH_DIR / "hisim_aic" / "bench_metrics.jsonl"
            compare_path = run_root / ACC_BENCH_COMPARE_DIR / "raw_server_hisim_aic_mape.json"
            server_path = run_root / "raw_sglang" / "server_metrics.json"
            if not raw_path.exists() or not pred_path.exists():
                continue
            source_mtime = max(raw_path.stat().st_mtime, pred_path.stat().st_mtime)
            compare_current = compare_path.exists() and compare_path.stat().st_mtime >= source_mtime
            server_current = server_path.exists() and server_path.stat().st_mtime >= raw_path.stat().st_mtime
            if compare_current and server_current:
                continue
            try:
                process_point(run_root, compare_aic=True)
            except Exception as exc:
                print(f"[sweeps] WARNING: failed to build raw client meta metrics for {run_root.name}: {exc}")


def load_existing_acc_bench_results(method_keys, scenario_keys, sweep_points) -> dict:
    results = empty_results()
    for method_key in method_keys:
        for scenario_key in scenario_keys:
            for pt in sweep_points:
                run_root = COMPARE_ROOT / f"sweep_{scenario_key}_{method_key}_point_{pt}"
                mape = None
                for compare_dir, filename in acc_bench_mape_locations():
                    mape = load_pair_mape(run_root, filename, compare_dir=compare_dir)
                    if mape:
                        break
                if mape:
                    results[method_key][scenario_key][str(pt)] = mape
    return results


def load_existing_acc_hisim_bench_results(method_keys, scenario_keys, sweep_points) -> dict:
    results = empty_results()
    for method_key in method_keys:
        for scenario_key in scenario_keys:
            for pt in sweep_points:
                run_root = COMPARE_ROOT / f"sweep_{scenario_key}_{method_key}_point_{pt}"
                mape = None
                for compare_dir, filename in acc_bench_hisim_mape_locations():
                    mape = load_pair_mape(run_root, filename, compare_dir=compare_dir)
                    if mape:
                        break
                if mape:
                    results[method_key][scenario_key][str(pt)] = mape
    return results


def acc_bench_result_available(run_root: Path) -> bool:
    return existing_acc_bench_result_path(run_root) is not None


def acc_bench_result_matches_raw_lead(run_root: Path, report: dict) -> bool:
    artifacts = report.get("artifacts") or {}
    raw_path = str(run_root / "raw_sglang" / "client_metrics.jsonl")
    dataset_path = str(run_root / "bench_serving_dataset.jsonl")
    raw_artifact = artifacts.get("raw_output_jsonl") or artifacts.get("real_output_jsonl")
    dataset = report.get("dataset") or {}
    if str(raw_artifact) != raw_path or str(dataset.get("path")) != dataset_path:
        return False

    command_manifest = _load_json_file(run_root / ACC_BENCH_DIR / "run_commands.json") or {}
    if command_manifest.get("schema") != "hisim_acc_bench_run_commands.v2":
        return False
    command_map = command_manifest.get("commands") or {}
    if "raw_client" not in command_map or "hisim_aic_client" not in command_map:
        return False

    sim_summary = _load_json_file(run_root / ACC_BENCH_DIR / "hisim_aic" / "bench_metrics.json") or {}
    if sim_summary.get("schema") != "hisim_acc_bench_metrics_summary.v1":
        return False
    if any(key in sim_summary for key in ("ttfts", "e2e_latencies", "per_request_metrics")):
        return False
    workload = report.get("workload") or {}
    if workload.get("method") == "rps":
        steps = command_manifest.get("steps") or {}
        hisim_step = steps.get("hisim_client") or {}
        hisim_server_step = steps.get("hisim_server") or {}
        if "hisim_client" not in command_map or "hisim_server" not in command_map:
            return False
        if not hisim_step.get("ran") or not hisim_server_step.get("ran"):
            return False
        hisim_report = _load_json_file(
            run_root / ACC_BENCH_COMPARE_DIR / ACC_BENCH_HISIM_MAPE_FILENAME
        ) or {}
        if hisim_report.get("schema") != "hisim_acc_bench_compare.v2":
            return False
        if hisim_report.get("prediction") != "hisim":
            return False
        if hisim_report.get("prediction_time_domain") != "bench_serving_simulation":
            return False
        hisim_summary = _load_json_file(run_root / ACC_BENCH_DIR / "hisim" / "bench_metrics.json") or {}
        if hisim_summary.get("schema") != "hisim_acc_bench_metrics_summary.v1":
            return False
        if any(key in hisim_summary for key in ("ttfts", "e2e_latencies", "per_request_metrics")):
            return False
    return True


def acc_bench_workload(method_key: str, point_val: int) -> tuple[int, float]:
    if method_key == "single_batch":
        return int(point_val), float("inf")
    return min(120, max(30, int(point_val * 30))), float(point_val)


def run_acc_bench_point(scenario_key: str, method_key: str, point_val: int) -> dict | None:
    scenario = SCENARIOS[scenario_key]
    run_root = COMPARE_ROOT / f"sweep_{scenario_key}_{method_key}_point_{point_val}"
    result_path = acc_bench_result_path(run_root)
    existing_result_path = existing_acc_bench_result_path(run_root)
    force_recollect = os.environ.get("FORCE_RECOLLECT", "0") == "1"
    force_acc = env_enabled("FORCE_ACC_BENCH")
    hisim_only = env_enabled("ACC_BENCH_HISIM_ONLY")

    env = dict(ENV_DEFAULTS)
    env.update(os.environ)
    env["RUN_ROOT"] = str(run_root)
    env["WORKLOAD_MODE"] = "bench_serving"
    env["GENERATE_INPUT_LEN"] = str(scenario["input_len"])
    env["GENERATE_OUTPUT_LEN"] = str(scenario["output_len"])
    env["GENERATE_SHARED_PREFIX_LEN"] = str(scenario["prefix_len"])
    num_prompts, request_rate = acc_bench_workload(method_key, point_val)

    if existing_result_path and not force_recollect and not force_acc:
        with existing_result_path.open("r", encoding="utf-8") as f:
            existing_report = json.load(f)
        if acc_bench_result_matches_raw_lead(run_root, existing_report):
            print(
                f"[sweeps] Skipping ACC bench: Scenario {scenario_key} | "
                f"Method {method_key} | Point {point_val} (raw lead result exists)."
            )
            return existing_report
        print(
            f"[sweeps] Rebuilding ACC bench: Scenario {scenario_key} | "
            f"Method {method_key} | Point {point_val} (existing result is not raw-lead based)."
        )

    reuse_raw_path = None
    if (
        env_enabled("ACC_BENCH_REUSE_RAW", "1")
        and not env_enabled("ACC_BENCH_FORCE_RAW", "0")
    ):
        reuse_raw_path = reusable_raw_sglang_metrics_path(
            run_root,
            input_len=int(scenario["input_len"]),
            output_len=int(scenario["output_len"]),
            num_prompts=num_prompts,
        )
    reuse_dataset_path = raw_lead_dataset_path(run_root) if reuse_raw_path is not None else None

    cmd = [
        env.get("PYTHON", ENV_DEFAULTS["PYTHON"]),
        str(SCRIPT_DIR / "run_acc_bench_compare.py"),
        "--run-root",
        str(run_root),
        "--scenario-key",
        scenario_key,
        "--method-key",
        method_key,
        "--point",
        str(point_val),
        "--input-len",
        str(scenario["input_len"]),
        "--output-len",
        str(scenario["output_len"]),
        "--prefix-len",
        str(scenario["prefix_len"]),
        "--num-prompts",
        str(num_prompts),
        "--request-rate",
        "inf" if request_rate == float("inf") else str(request_rate),
    ]
    if reuse_raw_path is not None:
        cmd.extend(["--reuse-raw-output", str(reuse_raw_path)])
    if reuse_dataset_path is not None:
        cmd.extend(["--reuse-dataset-path", str(reuse_dataset_path)])

    print(
        f"[sweeps] RUNNING ACC bench: Scenario {scenario_key} ({scenario['name']}) "
        f"| Method {method_key} | Point {point_val}"
    )
    if reuse_raw_path is not None:
        print(f"[sweeps] Reusing raw lead metrics for ACC baseline: {reuse_raw_path}")
    free_ports()
    start_time = time.time()
    try:
        timeout_s = int(
            env_value(
                env,
                "ACC_BENCH_POINT_TIMEOUT_SEC",
                env.get("SWEEP_POINT_TIMEOUT_SEC", "2400"),
            )
        )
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
        print(f"[sweeps] ACC bench completed in {duration:.1f}s with code {res.returncode}")
        if res.returncode != 0:
            print("[sweeps] ACC bench failed. Log tail:\n" + "\n".join(res.stdout.splitlines()[-60:]))
            return None
        if hisim_only:
            hisim_result_path = run_root / ACC_BENCH_COMPARE_DIR / ACC_BENCH_HISIM_MAPE_FILENAME
            if not hisim_result_path.exists():
                print(f"[sweeps] ACC HiSim-only MAPE missing at {hisim_result_path}")
                print("[sweeps] ACC bench log tail:\n" + "\n".join(res.stdout.splitlines()[-60:]))
                return None
            if result_path.exists():
                with result_path.open("r", encoding="utf-8") as f:
                    return json.load(f)
            with hisim_result_path.open("r", encoding="utf-8") as f:
                return json.load(f)
        if not result_path.exists():
            print(f"[sweeps] ACC bench MAPE missing at {result_path}")
            print("[sweeps] ACC bench log tail:\n" + "\n".join(res.stdout.splitlines()[-60:]))
            return None
        with result_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except subprocess.TimeoutExpired:
        timeout_s = int(
            env_value(
                env,
                "ACC_BENCH_POINT_TIMEOUT_SEC",
                env.get("SWEEP_POINT_TIMEOUT_SEC", "2400"),
            )
        )
        print(f"[sweeps] ACC bench timeout after {timeout_s} seconds.")
        free_ports()
        return None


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


def _mean_or_none(values):
    finite = [float(v) for v in values if is_finite_number(v)]
    if not finite:
        return None
    return sum(finite) / len(finite)


def _fmt_ms(value) -> str:
    return "`N/A`" if value is None else f"`{value:.2f}`"


def _fmt_ms_signed(value) -> str:
    return "`N/A`" if value is None else f"`{value:+.2f}`"


def _fmt_percent(value) -> str:
    return "`N/A`" if value is None else f"`{value:.0%}`"


def _fmt_mape_percent(value) -> str:
    return "`N/A`" if not is_finite_number(value) else f"`{float(value):.2f}%`"


def _fmt_share(value) -> str:
    return "`N/A`" if value is None else f"{value:.0%}"


def _safe_nested(data: dict, *keys):
    cur = data
    for key in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def load_error_attribution(run_root: Path, *, aic: bool = False) -> dict | None:
    compare_dir = selected_compare_dir(aic)
    path = run_root / compare_dir / "error_attribution.json"
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _attribution_point_row(data: dict, *, point: int) -> dict:
    layers = data.get("layers") or {}
    values = data.get("visualization_values_ms") or {}
    serving = layers.get("serving_streaming") or {}
    scheduling = layers.get("scheduling_launch") or {}
    operator = layers.get("operator_model") or {}
    test = layers.get("test_operation") or {}

    actual_vs_pred_mapes = operator.get("actual_vs_prediction_metric_mape_percent") or {}
    actual_vs_pred_vals = [
        v for v in actual_vs_pred_mapes.values() if is_finite_number(v)
    ]

    return {
        "point": point,
        "prediction": data.get("prediction") or "hisim",
        "test_jitter_ttft_abs_ms": values.get("raw_actual_ttft_delta_abs"),
        "test_raw_actual_mean_mape_percent": test.get("raw_vs_actual_mean_mape_percent"),
        "serving_residual_abs_ms": values.get("serving_first_token_boundary_residual_abs"),
        "serving_first_ready_coverage": serving.get("first_token_ready_coverage"),
        "serving_first_sent_coverage": serving.get("first_token_sent_coverage"),
        "serving_ingress_ms": serving.get("mean_client_to_server_ingress_ms"),
        "serving_ready_to_sent_ms": serving.get("mean_first_ready_to_sent_ms"),
        "serving_sent_to_client_ms": serving.get("mean_first_sent_to_client_seen_ms"),
        "scheduling_queue_admission_ms": values.get("scheduling_queue_admission"),
        "scheduling_queue_end_to_ready_ms": scheduling.get("mean_queue_end_to_first_ready_ms"),
        "scheduling_host_cuda_overhead_ms": scheduling.get("actual_host_minus_cuda_overhead_ms"),
        "operator_gap_per_request_abs_ms": values.get("operator_batch_gap_per_request_abs"),
        "operator_predicted_over_actual": operator.get("predicted_over_actual"),
        "operator_first_ready_minus_predicted_server_ms": operator.get("mean_first_ready_minus_predicted_server_ms"),
        "operator_batch_duration_reliability": operator.get("batch_duration_reliability"),
        "operator_aic_skipping_interpolation_count": operator.get("aic_skipping_interpolation_count"),
        "operator_aic_oom_warning_count": operator.get("aic_oom_warning_count"),
        "actual_vs_prediction_mean_mape_percent": _mean_or_none(actual_vs_pred_vals),
    }


def build_sweep_error_attribution_summary(method_keys, scenario_keys, sweep_points) -> dict:
    records: list[dict] = []
    aggregates: list[dict] = []
    for method_key in method_keys:
        for scenario_key in scenario_keys:
            for pt in sweep_points:
                run_root = COMPARE_ROOT / f"sweep_{scenario_key}_{method_key}_point_{pt}"
                for aic in (False, True):
                    data = load_error_attribution(run_root, aic=aic)
                    if not data:
                        continue
                    row = _attribution_point_row(data, point=pt)
                    row.update(
                        {
                            "method": method_key,
                            "scenario": scenario_key,
                            "scenario_name": SCENARIOS[scenario_key]["name"],
                            "compare_dir": selected_compare_dir(aic),
                        }
                    )
                    records.append(row)

    for method_key in method_keys:
        for scenario_key in scenario_keys:
            for prediction in ("hisim", "hisim_aic"):
                rows = [
                    r
                    for r in records
                    if r.get("method") == method_key
                    and r.get("scenario") == scenario_key
                    and r.get("prediction") == prediction
                ]
                if not rows:
                    continue
                aggregates.append(
                    {
                        "method": method_key,
                        "scenario": scenario_key,
                        "scenario_name": SCENARIOS[scenario_key]["name"],
                        "prediction": prediction,
                        "point_count": len(rows),
                        "test_jitter_ttft_abs_ms": _mean_or_none(
                            [r.get("test_jitter_ttft_abs_ms") for r in rows]
                        ),
                        "test_raw_actual_mean_mape_percent": _mean_or_none(
                            [r.get("test_raw_actual_mean_mape_percent") for r in rows]
                        ),
                        "serving_residual_abs_ms": _mean_or_none(
                            [r.get("serving_residual_abs_ms") for r in rows]
                        ),
                        "serving_first_ready_coverage": _mean_or_none(
                            [r.get("serving_first_ready_coverage") for r in rows]
                        ),
                        "serving_first_sent_coverage": _mean_or_none(
                            [r.get("serving_first_sent_coverage") for r in rows]
                        ),
                        "serving_ingress_ms": _mean_or_none(
                            [r.get("serving_ingress_ms") for r in rows]
                        ),
                        "serving_ready_to_sent_ms": _mean_or_none(
                            [r.get("serving_ready_to_sent_ms") for r in rows]
                        ),
                        "serving_sent_to_client_ms": _mean_or_none(
                            [r.get("serving_sent_to_client_ms") for r in rows]
                        ),
                        "scheduling_queue_admission_ms": _mean_or_none(
                            [r.get("scheduling_queue_admission_ms") for r in rows]
                        ),
                        "scheduling_queue_end_to_ready_ms": _mean_or_none(
                            [r.get("scheduling_queue_end_to_ready_ms") for r in rows]
                        ),
                        "scheduling_host_cuda_overhead_ms": _mean_or_none(
                            [r.get("scheduling_host_cuda_overhead_ms") for r in rows]
                        ),
                        "operator_gap_per_request_abs_ms": _mean_or_none(
                            [r.get("operator_gap_per_request_abs_ms") for r in rows]
                        ),
                        "operator_predicted_over_actual": _mean_or_none(
                            [r.get("operator_predicted_over_actual") for r in rows]
                        ),
                        "operator_first_ready_minus_predicted_server_ms": _mean_or_none(
                            [r.get("operator_first_ready_minus_predicted_server_ms") for r in rows]
                        ),
                        "operator_aic_skipping_interpolation_count": _mean_or_none(
                            [r.get("operator_aic_skipping_interpolation_count") for r in rows]
                        ),
                        "operator_aic_oom_warning_count": _mean_or_none(
                            [r.get("operator_aic_oom_warning_count") for r in rows]
                        ),
                        "actual_vs_prediction_mean_mape_percent": _mean_or_none(
                            [r.get("actual_vs_prediction_mean_mape_percent") for r in rows]
                        ),
                    }
                )

    return {
        "schema": "hisim_sweep_error_attribution.v1",
        "compare_root": str(COMPARE_ROOT),
        "records": records,
        "aggregates": aggregates,
    }


def layer_signal_specs(method_key: str) -> list[tuple[str, str, str]]:
    specs = [
        ("test_jitter_ttft_abs_ms", "Test jitter", "#7f7f7f"),
    ]
    if method_key != "single_batch":
        specs.append(("serving_residual_abs_ms", "Serving residual", "#ff7f0e"))
    specs.extend(
        [
            ("scheduling_queue_admission_ms", "Scheduling", "#1f77b4"),
            ("operator_gap_per_request_abs_ms", "Operator gap", "#2ca02c"),
        ]
    )
    return specs


def layer_contribution_predictions() -> tuple[tuple[str, str], ...]:
    return (("hisim_aic", "AIC-HiSim"),)


def layer_signal_values(row: dict, method_key: str) -> list[tuple[str, str, float | None]]:
    values = []
    for key, label, _ in layer_signal_specs(method_key):
        raw = row.get(key)
        value = float(raw) if is_finite_number(raw) else None
        values.append((key, label, value))
    return values


def layer_signal_shares(row: dict, method_key: str) -> dict[str, float | None]:
    values = layer_signal_values(row, method_key)
    total = sum(float(value) for _, _, value in values if value is not None and value > 0)
    if total <= 0:
        return {key: None for key, _, _ in values}
    return {
        key: (float(value) / total if value is not None and value > 0 else 0.0)
        for key, _, value in values
    }


def plot_sweep_error_attribution(summary: dict, output_png: Path, method_keys, scenario_keys) -> bool:
    records = summary.get("records") or []
    if not records:
        return False
    fig, axes = plt.subplots(
        len(method_keys),
        1,
        figsize=(max(14, len(scenario_keys) * 7.0), 5.2 * len(method_keys)),
        squeeze=False,
    )
    for row_idx, method_key in enumerate(method_keys):
        ax = axes[row_idx][0]
        bars = []
        labels = []
        for scenario_key in scenario_keys:
            scenario_records = [
                item
                for item in records
                if item.get("method") == method_key and item.get("scenario") == scenario_key
            ]
            points = sorted({int(item.get("point")) for item in scenario_records if item.get("point") is not None})
            for point in points:
                for prediction, pred_label in layer_contribution_predictions():
                    match = next(
                        (
                            item
                            for item in scenario_records
                            if item.get("point") == point and item.get("prediction") == prediction
                        ),
                        None,
                    )
                    if match:
                        bars.append(match)
                        labels.append(f"{scenario_key.upper()}-{point} {pred_label}")
        if not bars:
            ax.set_axis_off()
            ax.set_title(f"{method_key.replace('_', ' ').title()} Per-Point Layer Signals (no data)")
            continue
        x_vals = list(range(len(bars)))
        bottoms = [0.0] * len(bars)
        for key, label, color in layer_signal_specs(method_key):
            heights = [
                float(item.get(key) or 0.0)
                if is_finite_number(item.get(key))
                else 0.0
                for item in bars
            ]
            ax.bar(x_vals, heights, bottom=bottoms, label=label, color=color)
            bottoms = [b + h for b, h in zip(bottoms, heights)]
        ax.set_title(f"{method_key.replace('_', ' ').title()} Per-Point Layer Signals")
        ax.set_ylabel("diagnostic signal (ms)")
        ax.set_xticks(x_vals)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="upper left", ncols=min(4, len(layer_signal_specs(method_key))), frameon=True)
    fig.tight_layout()
    fig.savefig(output_png, dpi=150)
    plt.close(fig)
    return True


def generate_per_point_layer_markdown(summary: dict, method_keys, scenario_keys, sweep_points) -> str:
    records = summary.get("records") or []
    if not records:
        return ""
    md = "## Per-Point Layer Contributions\n\n"
    md += (
        "Layer shares are computed independently for each point from positive "
        "diagnostic signals. They are a localization aid, not an additive latency equation. "
        "Rows show AIC-HiSim only; single-batch tables omit serving residuals because "
        "that view uses `/generate` raw/replay metrics.\n\n"
    )
    for method_key in method_keys:
        specs = layer_signal_specs(method_key)
        md += f"### {method_key.replace('_', ' ').title()}\n\n"
        header_cells = ["Scenario", "Point", "MAPE"] + [label for _, label, _ in specs] + ["Dominant"]
        align_cells = [":---", "---:", "---:"] + ["---:"] * len(specs) + [":---"]
        md += "| " + " | ".join(header_cells) + " |\n"
        md += "| " + " | ".join(align_cells) + " |\n"
        contribution_rows = []
        for scenario_key in scenario_keys:
            for pt in sweep_points:
                for prediction, _pred_label in layer_contribution_predictions():
                    row = next(
                        (
                            item
                            for item in records
                            if item.get("method") == method_key
                            and item.get("scenario") == scenario_key
                            and item.get("point") == pt
                            and item.get("prediction") == prediction
                        ),
                        None,
                    )
                    if not row:
                        continue
                    contribution_rows.append((scenario_key, pt, row))
        contribution_rows.sort(
            key=lambda item: (
                float(item[2].get("actual_vs_prediction_mean_mape_percent"))
                if is_finite_number(item[2].get("actual_vs_prediction_mean_mape_percent"))
                else float("-inf")
            ),
            reverse=True,
        )
        if not contribution_rows:
            md += "| `N/A` |  | `N/A` | " + " | ".join("`N/A`" for _ in specs) + " | `N/A` |\n"
        for scenario_key, pt, row in contribution_rows:
            shares = layer_signal_shares(row, method_key)
            dominant = None
            dominant_value = -1.0
            label_by_key = {key: label for key, label, _ in specs}
            for key, value in shares.items():
                if value is not None and value > dominant_value:
                    dominant = label_by_key.get(key, key)
                    dominant_value = value

            def cell(key: str) -> str:
                if not is_finite_number(row.get(key)):
                    return "`N/A`"
                return f"`{_fmt_ms(row.get(key)).strip('`')} / {_fmt_share(shares.get(key))}`"

            row_cells = [
                SCENARIOS[scenario_key]["name"],
                f"`{pt}`",
                _fmt_mape_percent(row.get("actual_vs_prediction_mean_mape_percent")),
            ]
            row_cells.extend(cell(key) for key, _, _ in specs)
            row_cells.append(f"`{dominant or 'N/A'}`")
            md += "| " + " | ".join(row_cells) + " |\n"
        md += "\n"
    return md


def plot_sweep_error_attribution_aggregate(summary: dict, output_png: Path, method_keys, scenario_keys) -> bool:
    aggregates = summary.get("aggregates") or []
    if not aggregates:
        return False

    layers = [
        ("test_jitter_ttft_abs_ms", "Test jitter", "#7f7f7f"),
        ("serving_residual_abs_ms", "Serving residual", "#ff7f0e"),
        ("scheduling_queue_admission_ms", "Scheduling", "#1f77b4"),
        ("operator_gap_per_request_abs_ms", "Operator gap", "#2ca02c"),
    ]
    fig, axes = plt.subplots(
        len(method_keys),
        1,
        figsize=(max(12, len(scenario_keys) * 3.4), 4.2 * len(method_keys)),
        squeeze=False,
    )
    for row_idx, method_key in enumerate(method_keys):
        ax = axes[row_idx][0]
        bars = []
        labels = []
        for scenario_key in scenario_keys:
            for prediction in ("hisim", "hisim_aic"):
                match = next(
                    (
                        item
                        for item in aggregates
                        if item.get("method") == method_key
                        and item.get("scenario") == scenario_key
                        and item.get("prediction") == prediction
                    ),
                    None,
                )
                if match:
                    bars.append(match)
                    pred_label = "AIC" if prediction == "hisim_aic" else "HiSim"
                    labels.append(f"{scenario_key.upper()} {pred_label}")
        x_vals = list(range(len(bars)))
        bottoms = [0.0] * len(bars)
        for key, label, color in layers:
            heights = [
                float(item.get(key) or 0.0)
                if is_finite_number(item.get(key))
                else 0.0
                for item in bars
            ]
            ax.bar(x_vals, heights, bottom=bottoms, label=label, color=color)
            bottoms = [b + h for b, h in zip(bottoms, heights)]
        ax.set_title(f"{method_key.replace('_', ' ').title()} Layered Error Signals")
        ax.set_ylabel("mean diagnostic signal (ms)")
        ax.set_xticks(x_vals)
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.grid(axis="y", alpha=0.25)
        if row_idx == 0:
            ax.legend(loc="upper left", ncols=4, frameon=True)
    fig.tight_layout()
    fig.savefig(output_png, dpi=150)
    plt.close(fig)
    return True


def plot_error_contribution_pie(summary: dict, output_png: Path) -> bool:
    aggregates = summary.get("aggregates") or []
    if not aggregates:
        return False
    layers = [
        ("test_jitter_ttft_abs_ms", "Test jitter", "#7f7f7f"),
        ("serving_residual_abs_ms", "Serving", "#ff7f0e"),
        ("scheduling_queue_admission_ms", "Scheduling", "#1f77b4"),
        ("operator_gap_per_request_abs_ms", "Operator", "#2ca02c"),
    ]
    values = []
    labels = []
    colors = []
    for key, label, color in layers:
        value = _mean_or_none([row.get(key) for row in aggregates])
        if value is not None and value > 0:
            values.append(float(value))
            labels.append(label)
            colors.append(color)
    if not values:
        return False
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.pie(
        values,
        labels=labels,
        colors=colors,
        autopct=lambda pct: f"{pct:.1f}%" if pct >= 2 else "",
        startangle=90,
        counterclock=False,
        wedgeprops={"linewidth": 1, "edgecolor": "white"},
    )
    ax.set_title("Layered Difference Contribution")
    ax.axis("equal")
    fig.tight_layout()
    fig.savefig(output_png, dpi=150)
    plt.close(fig)
    return True


def generate_error_attribution_markdown(summary: dict, image_name: str, method_keys, scenario_keys) -> str:
    aggregates = summary.get("aggregates") or []
    if not aggregates:
        return ""
    md = "## Layered Error Attribution\n\n"
    md += (
        "The stack chart above aggregates per-point `error_attribution.json` diagnostics. "
        "These are layer signals in milliseconds, not an additive latency equation.\n\n"
    )
    if image_name:
        md += f"![Layered Error Attribution]({image_name})\n\n"
    md += (
        "| Method | Scenario | Prediction | Points | Test jitter TTFT ms | Serving residual ms | "
        "Ready/Sent coverage | Scheduling queue ms | Operator gap/request ms | Actual-vs-pred MAPE |\n"
    )
    md += "| :--- | :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |\n"
    for method_key in method_keys:
        for scenario_key in scenario_keys:
            for prediction in ("hisim", "hisim_aic"):
                row = next(
                    (
                        item
                        for item in aggregates
                        if item.get("method") == method_key
                        and item.get("scenario") == scenario_key
                        and item.get("prediction") == prediction
                    ),
                    None,
                )
                if not row:
                    continue
                pred_label = "AIC-HiSim" if prediction == "hisim_aic" else "HiSim"
                coverage = (
                    f"{_fmt_percent(row.get('serving_first_ready_coverage'))}/"
                    f"{_fmt_percent(row.get('serving_first_sent_coverage'))}"
                )
                actual_mape = row.get("actual_vs_prediction_mean_mape_percent")
                actual_mape_str = "`N/A`" if actual_mape is None else f"`{actual_mape:.2f}%`"
                md += (
                    f"| `{method_key}` | {SCENARIOS[scenario_key]['name']} | `{pred_label}` | "
                    f"{row.get('point_count', 0)} | "
                    f"{_fmt_ms(row.get('test_jitter_ttft_abs_ms'))} | "
                    f"{_fmt_ms(row.get('serving_residual_abs_ms'))} | "
                    f"{coverage} | "
                    f"{_fmt_ms(row.get('scheduling_queue_admission_ms'))} | "
                    f"{_fmt_ms(row.get('operator_gap_per_request_abs_ms'))} | "
                    f"{actual_mape_str} |\n"
                )
    md += "\n"
    if any((row.get("serving_first_ready_coverage") or 0.0) == 0.0 for row in aggregates):
        md += (
            "Note: rows with `0%/0%` ready/sent coverage were collected before "
            "`server_first_token_ready/sent`; their serving value is a residual diagnostic.\n\n"
        )
    return md


def load_operator_breakdown_summary(run_root: Path) -> list[dict]:
    path = run_root / "compare_aic" / "op_breakdown_visual" / "aic_sglang_op_breakdown.json"
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return []
    rows = data.get("family_comparison") or []
    if not isinstance(rows, list):
        return []

    summaries = []
    for stage in ("prefill_sum", "decode_avg_per_token"):
        stage_rows = [
            row
            for row in rows
            if isinstance(row, dict) and row.get("stage") == stage
        ]
        if not stage_rows:
            continue
        sglang_total = sum(
            float(row.get("sglang_ms") or 0.0)
            for row in stage_rows
            if is_finite_number(row.get("sglang_ms"))
        )
        aic_total = sum(
            float(row.get("aic_ms") or 0.0)
            for row in stage_rows
            if is_finite_number(row.get("aic_ms"))
        )
        if sglang_total <= 0:
            continue
        top_rows = sorted(
            stage_rows,
            key=lambda row: abs(float(row.get("sglang_minus_aic_ms") or 0.0))
            if is_finite_number(row.get("sglang_minus_aic_ms"))
            else 0.0,
            reverse=True,
        )[:3]
        top = []
        for row in top_rows:
            family = row.get("family") or "unknown"
            diff = row.get("sglang_minus_aic_ms")
            top.append(f"{family} {_fmt_ms_signed(diff).strip('`')}")
        summaries.append(
            {
                "stage": stage,
                "sglang_ms": sglang_total,
                "aic_ms": aic_total,
                "diff_ms": sglang_total - aic_total,
                "top_families": ", ".join(top),
                "markdown_path": path.with_suffix(".md"),
            }
        )
    return summaries


def generate_operator_breakdown_markdown(method_key: str, target_scenarios, sweep_points) -> str:
    rows = []
    for scenario_key in target_scenarios:
        for pt in sweep_points:
            run_root = COMPARE_ROOT / f"sweep_{scenario_key}_{method_key}_point_{pt}"
            for item in load_operator_breakdown_summary(run_root):
                rows.append((scenario_key, pt, run_root, item))
    if not rows:
        return "`N/A`: AIC/SGLang operator breakdown artifacts are not available.\n\n"

    md = (
        "| Scenario | Point | Stage | SGLang ms | AIC ms | SGLang-AIC ms | Top family gaps | Detail |\n"
    )
    md += "| :--- | ---: | :--- | ---: | ---: | ---: | :--- | :--- |\n"
    for scenario_key, pt, run_root, item in rows:
        stage = item["stage"]
        stage_label = "prefill total" if stage == "prefill_sum" else "decode avg/token"
        detail = item.get("markdown_path")
        detail_link = "`N/A`"
        if isinstance(detail, Path) and detail.exists():
            try:
                rel = detail.relative_to(COMPARE_ROOT)
            except ValueError:
                rel = detail
            detail_link = f"[breakdown]({rel.as_posix()})"
        md += (
            f"| {SCENARIOS[scenario_key]['name']} | `{pt}` | `{stage_label}` | "
            f"{_fmt_ms(item.get('sglang_ms'))} | "
            f"{_fmt_ms(item.get('aic_ms'))} | "
            f"{_fmt_ms_signed(item.get('diff_ms'))} | "
            f"{item.get('top_families') or '`N/A`'} | {detail_link} |\n"
        )
    md += "\n"
    return md


def write_acc_report(
    results,
    aic_results,
    target_methods,
    target_scenarios,
    sweep_points,
    *,
    acc_results=None,
) -> Path:
    acc_results = acc_results or empty_results()
    hisim_server_results = load_existing_server_mape_results(
        target_methods,
        target_scenarios,
        sweep_points,
        mape_use_raw=True,
        aic=False,
    )
    hisim_acc_results = load_existing_acc_hisim_bench_results(
        target_methods,
        target_scenarios,
        sweep_points,
    )
    hisim_plot_results = empty_results()
    for method_key in target_methods:
        source_results = hisim_acc_results if method_key == "rps" else hisim_server_results
        for scenario_key in target_scenarios:
            for pt in sweep_points:
                run = source_results.get(method_key, {}).get(scenario_key, {}).get(str(pt))
                if run:
                    hisim_plot_results[method_key][scenario_key][str(pt)] = run
    aic_server_results = load_existing_server_mape_results(
        target_methods,
        target_scenarios,
        sweep_points,
        mape_use_raw=True,
        aic=True,
    )
    md_content = "# ACC Accuracy Report\n\n"
    md_content += (
        "This report is restricted to accuracy results. RPS rows use the canonical "
        "bench_serving normal baseline when available. Single-batch rows use the "
        "`/generate` raw baseline and server replay metrics, so HTTP streaming "
        "service-layer differences are kept out of the single-batch view. Curves "
        "compare `raw`, `hisim+aic`, and the optional non-AIC `hisim` line. For "
        "RPS, that non-AIC line is generated with `bench_mode=simulation` while "
        "using actual replay batch durations; for single batch it remains the "
        "`/generate` server replay diagnostic. Client-visible envelope projections "
        "are kept out of this report. Trace/debug diagnostics are kept in the "
        "separate diagnostic report.\n\n"
    )

    for method_key in target_methods:
        md_content += f"## {method_key.replace('_', ' ').title()} Sweep\n\n"
        has_acc_data = (
            acc_bench_applies_to_method(method_key)
            and results_have_method_data(acc_results, method_key, target_scenarios, sweep_points)
        )
        has_data = (
            has_acc_data
            or results_have_method_data(hisim_plot_results, method_key, target_scenarios, sweep_points)
            or results_have_method_data(aic_server_results, method_key, target_scenarios, sweep_points)
        )
        if not has_data:
            md_content += "`N/A`: no ACC or raw-vs-simulation artifacts are available for this method yet.\n\n"
            continue

        png_name = f"{method_key}_acc_sweep.png"
        plot_acc_curves(
            acc_results,
            hisim_plot_results,
            aic_server_results,
            method_key,
            sweep_points,
            report_output_path(png_name),
            target_scenarios=target_scenarios,
        )
        md_content += f"![{method_key.title()} ACC Curve Graph]({png_name})\n\n"
        md_content += generate_acc_mape_markdown_table(
            acc_results,
            hisim_plot_results,
            aic_server_results,
            method_key,
            sweep_points,
            target_scenarios=target_scenarios,
        )

    report_path = report_output_path(ACC_REPORT_FILENAME)
    report_path.write_text(md_content, encoding="utf-8")
    return report_path


def write_diagnostic_report(
    results,
    aic_results,
    target_methods,
    target_scenarios,
    sweep_points,
    *,
    mape_use_raw: bool,
) -> Path:
    md_content = "# Alignment Diagnostic Report\n\n"
    md_content += (
        "This report is for alignment debugging only. It separates the layered "
        "diagnostic views from the ACC accuracy report.\n\n"
    )
    ensure_raw_server_aic_compare_results(target_methods, target_scenarios, sweep_points)
    serving_hisim_results = load_existing_named_mape_results(
        target_methods,
        target_scenarios,
        sweep_points,
        "actual_hisim_client_mape.json",
        compare_dir="compare_semantic_two_axis",
    )
    serving_aic_results = load_existing_named_mape_results(
        target_methods,
        target_scenarios,
        sweep_points,
        "actual_hisim_aic_client_mape.json",
        compare_dir="compare_aic",
    )
    serving_raw_server_aic_results = load_existing_named_mape_results(
        target_methods,
        target_scenarios,
        sweep_points,
        "raw_server_hisim_aic_mape.json",
        compare_dir=ACC_BENCH_COMPARE_DIR,
    )
    scheduling_hisim_results = load_existing_named_mape_results(
        target_methods,
        target_scenarios,
        sweep_points,
        "actual_hisim_stdout_mape.json",
        compare_dir="compare_semantic_two_axis",
    )

    attribution_summary = build_sweep_error_attribution_summary(
        target_methods,
        target_scenarios,
        sweep_points,
    )
    summary_path = report_output_path("sweep_error_attribution_summary.json")
    summary_path.write_text(
        json.dumps(attribution_summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    stale_outputs = [report_output_path("sweep_diagnostic_contribution_pie.png")]
    if "single_batch" in target_methods:
        stale_outputs.append(report_output_path("single_batch_client_projection_diagnostic_sweep.png"))
    for path in stale_outputs:
        if path.exists():
            try:
                path.unlink()
            except OSError:
                pass
    stack_png_name = "sweep_diagnostic_layer_stack.png"
    if plot_sweep_error_attribution(
        attribution_summary,
        report_output_path(stack_png_name),
        target_methods,
        target_scenarios,
    ):
        md_content += "## Per-Point Layer Stack\n\n"
        md_content += f"![Layer Stack]({stack_png_name})\n\n"
    md_content += generate_per_point_layer_markdown(
        attribution_summary,
        target_methods,
        target_scenarios,
        sweep_points,
    )

    for method_key in target_methods:
        md_content += f"## {method_key.replace('_', ' ').title()} Diagnostics\n\n"

        md_content += "### Test Jitter Layer\n\n"
        jitter_table = generate_raw_actual_diagnostic_table(
            method_key,
            target_scenarios,
            sweep_points,
        )
        md_content += jitter_table if jitter_table else "`N/A`: raw-vs-actual diagnostics are not available.\n\n"

        if method_key != "single_batch":
            md_content += "### Serving Layer\n\n"
            md_content += "Actual-envelope client projection keeps measured client/server boundary overhead visible.\n\n"
            if results_have_method_data(serving_hisim_results, method_key, target_scenarios, sweep_points):
                diag_png_name = f"{method_key}_client_projection_diagnostic_sweep.png"
                plot_curves(
                    serving_hisim_results,
                    method_key,
                    sweep_points,
                    report_output_path(diag_png_name),
                    target_scenarios=target_scenarios,
                    mape_use_raw=False,
                    aic_results=serving_aic_results,
                )
                md_content += f"![{method_key.title()} Client Projection Diagnostic Curve Graph]({diag_png_name})\n\n"
                md_content += generate_mape_markdown_table(
                    serving_hisim_results,
                    method_key,
                    sweep_points,
                    target_scenarios=target_scenarios,
                    mape_use_raw=False,
                    pair_label="Actual vs HiSim Actual-Envelope Client Projection",
                )
                md_content += "\n"
            else:
                md_content += "`N/A`: client projection artifacts are not available.\n\n"
            if results_have_method_data(serving_aic_results, method_key, target_scenarios, sweep_points):
                md_content += generate_mape_markdown_table(
                    serving_aic_results,
                    method_key,
                    sweep_points,
                    target_scenarios=target_scenarios,
                    mape_use_raw=False,
                    pair_label="Actual vs AIC-HiSim Actual-Envelope Client Projection",
                )
                md_content += "\n"
            if results_have_method_data(serving_raw_server_aic_results, method_key, target_scenarios, sweep_points):
                md_content += "#### Raw Client Meta-Info vs AIC-HiSim Metrics\n\n"
                md_content += (
                    "This view re-aggregates raw SGLang client streaming timestamps "
                    "from `raw_sglang/client_metrics.jsonl` per-request `meta_info` "
                    "and compares them with `acc_bench/hisim_aic` simulation metrics. "
                    "It is not an independent raw server-side observation; current "
                    "raw RPS collection is `client_only`. Use it as a consistency "
                    "check for the ACC raw aggregate, not as proof that the "
                    "client/server boundary is negligible. ITL is TPOT-derived when "
                    "per-token timestamps are unavailable.\n\n"
                )
                md_content += generate_mape_markdown_table(
                    serving_raw_server_aic_results,
                    method_key,
                    sweep_points,
                    target_scenarios=target_scenarios,
                    mape_use_raw=False,
                    pair_label="Raw Client Meta-Info vs AIC-HiSim Metrics",
                    heading_level=4,
                )
                md_content += "\n"

        md_content += "### Scheduling Layer\n\n"
        if results_have_method_data(scheduling_hisim_results, method_key, target_scenarios, sweep_points):
            actual_png_name = f"{method_key}_actual_hisim_sweep.png"
            plot_curves(
                scheduling_hisim_results,
                method_key,
                sweep_points,
                report_output_path(actual_png_name),
                target_scenarios=target_scenarios,
                mape_use_raw=False,
            )
            md_content += f"![{method_key.title()} Actual vs HiSim Curve Graph]({actual_png_name})\n\n"
            md_content += generate_mape_markdown_table(
                scheduling_hisim_results,
                method_key,
                sweep_points,
                target_scenarios=target_scenarios,
                mape_use_raw=False,
                pair_label="Actual vs HiSim",
            )
            md_content += "\n"
        else:
            md_content += "`N/A`: Actual-vs-HiSim scheduling diagnostics are not available.\n\n"

        md_content += "### Operator Layer\n\n"
        md_content += generate_operator_breakdown_markdown(
            method_key,
            target_scenarios,
            sweep_points,
        )

        md_content += "\n---\n\n"

    report_path = report_output_path(DIAGNOSTIC_REPORT_FILENAME)
    report_path.write_text(md_content, encoding="utf-8")
    return report_path


def write_report_index(acc_report_path: Path, diagnostic_report_path: Path) -> Path:
    md_content = "# Benchmark Sweep Reports\n\n"
    md_content += "The former combined report has been split into focused artifacts:\n\n"
    md_content += f"- [ACC Accuracy Report]({acc_report_path.name})\n"
    md_content += f"- [Alignment Diagnostic Report]({diagnostic_report_path.name})\n"
    report_path = report_output_path(REPORT_INDEX_FILENAME)
    report_path.write_text(md_content, encoding="utf-8")
    return report_path


def write_sweep_report(
    results,
    aic_results,
    target_methods,
    target_scenarios,
    sweep_points,
    *,
    mape_use_raw: bool,
    acc_results=None,
) -> Path:
    acc_report_path = write_acc_report(
        results,
        aic_results,
        target_methods,
        target_scenarios,
        sweep_points,
        acc_results=acc_results,
    )
    diagnostic_report_path = write_diagnostic_report(
        results,
        aic_results,
        target_methods,
        target_scenarios,
        sweep_points,
        mape_use_raw=mape_use_raw,
    )
    return write_report_index(acc_report_path, diagnostic_report_path)


def main():
    parser = argparse.ArgumentParser(description="Run sweeps for SGLang/HiSim timing comparison.")
    parser.add_argument("--pilot", action="store_true", help="Run a quick pilot sweep of BATCH_SIZE=[1, 2] on Scenario C only.")
    parser.add_argument("--full", action="store_true", help="Run the full sweep suite.")
    parser.add_argument("--scenario", type=str, default=None, choices=["a", "b", "c", "d"], help="Scenario to run (a, b, c, or d).")
    parser.add_argument("--method", type=str, default=None, choices=["single_batch", "rps"], help="Method to run (single_batch or rps).")
    parser.add_argument("--point", type=int, default=None, help="Sweep point value (e.g. Batch Size or RPS).")
    parser.add_argument(
        "--chain",
        choices=["acc", "acc-debug", "debug", "all"],
        default=os.environ.get("SWEEP_CHAIN", "acc-debug"),
        help=(
            "Which product chain to run: acc=accuracy only; "
            "acc-debug=accuracy plus trace/replay diagnostics. "
            "Legacy debug/all aliases resolve to acc-debug."
        ),
    )
    parser.add_argument("--report-only", action="store_true", help="Only regenerate sweep_acc_report.md, sweep_diagnostic_report.md, and the sweep_report.md index from existing artifacts.")
    parser.add_argument("--acc-bench-only", action="store_true", help="Run only the ACC bench chain.")
    parser.add_argument("--debug-only", action="store_true", help="Compatibility alias for --chain acc-debug; standalone debug is no longer a product chain.")
    parser.add_argument("--op-breakdown-only", action="store_true", help="Only rebuild compare_aic/op_breakdown_visual from existing actual/compare/AIC replay artifacts.")
    parser.add_argument("--MAPE_use_raw", action="store_true", default=True, help="Use raw-vs-HiSim MAPE and enable raw collection/reuse. Set SKIP_RAW_SGLANG_COLLECT=0 to force raw recollection.")
    args = parser.parse_args()
    if args.acc_bench_only and args.debug_only:
        print("--acc-bench-only and --debug-only are mutually exclusive.")
        sys.exit(1)
    if args.acc_bench_only:
        args.chain = "acc"
    if args.debug_only:
        args.chain = "acc-debug"
    if args.chain in ("debug", "all"):
        print(f"[sweeps] Legacy --chain {args.chain!r} resolved to --chain acc-debug.")
        args.chain = "acc-debug"
    run_debug_chain = args.chain == "acc-debug"
    run_acc_chain = args.chain in ("acc", "acc-debug")
    if run_acc_chain and env_enabled("SKIP_ACC_BENCH"):
        run_acc_chain = False
    
    # Check if single point parameters are specified
    has_single_point = (args.scenario is not None or args.method is not None or args.point is not None)
    
    if not args.pilot and not args.full and not has_single_point and not args.op_breakdown_only and not args.report_only:
        print("Please specify --pilot, --full, --report-only, --op-breakdown-only, --acc-bench-only with a target, or at least one of --scenario/--method/--point.")
        sys.exit(1)
        
    if has_single_point:
        sweep_points = [args.point] if args.point is not None else [1, 2, 4, 8, 16, 24, 32]
        target_scenarios = [args.scenario] if args.scenario else ["a", "b", "c", "d"]
        target_methods = [args.method] if args.method else ["single_batch", "rps"]
        print(
            f"[sweeps] Running custom sweep: Scenarios={target_scenarios}, "
            f"Methods={target_methods}, Points={sweep_points}, Chain={args.chain}..."
        )
    elif args.pilot:
        sweep_points = [1, 2]
        target_scenarios = ["c"]
        target_methods = ["single_batch"]
        print(f"[sweeps] Running PILOT sweep, Chain={args.chain}...")
    else:
        sweep_points = [1, 2, 4, 8, 16, 24, 32]
        target_scenarios = ["a", "b", "c", "d"]
        target_methods = ["single_batch", "rps"]
        if args.report_only:
            print("[sweeps] Regenerating FULL sweep report from existing artifacts...")
        else:
            print(f"[sweeps] Running FULL sweep, Chain={args.chain}...")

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

    db_path = report_output_path("sweep_results.json")
    aic_db_path = report_output_path("sweep_results_aic.json")
    acc_db_path = report_output_path(ACC_BENCH_DB_FILENAME)

    if args.report_only:
        results = load_existing_mape_results(
            target_methods,
            target_scenarios,
            sweep_points,
            mape_use_raw=args.MAPE_use_raw,
        )
        aic_results = load_existing_mape_results(
            target_methods,
            target_scenarios,
            sweep_points,
            mape_use_raw=args.MAPE_use_raw,
            aic=True,
        )
        acc_results = load_existing_acc_bench_results(
            target_methods,
            target_scenarios,
            sweep_points,
        )
        report_path = write_sweep_report(
            results,
            aic_results,
            target_methods,
            target_scenarios,
            sweep_points,
            mape_use_raw=args.MAPE_use_raw,
            acc_results=acc_results,
        )
        print(f"[sweeps] Report regenerated: {report_path}")
        return
        
    # Load existing database if any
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

    if acc_db_path.exists():
        try:
            with acc_db_path.open("r") as f:
                acc_results = json.load(f)
        except Exception:
            acc_results = empty_results()
    else:
        acc_results = empty_results()
        
    # Initialize keys if missing
    for m in METHODS:
        if m not in results:
            results[m] = {}
        if m not in aic_results:
            aic_results[m] = {}
        if m not in acc_results:
            acc_results[m] = {}
        for s in SCENARIOS:
            if s not in results[m]:
                results[m][s] = {}
            if s not in aic_results[m]:
                aic_results[m][s] = {}
            if s not in acc_results[m]:
                acc_results[m][s] = {}

    existing_acc_results = load_existing_acc_bench_results(
        target_methods,
        target_scenarios,
        sweep_points,
    )
    for method_key in target_methods:
        for scenario_key in target_scenarios:
            for pt, data in existing_acc_results.get(method_key, {}).get(scenario_key, {}).items():
                acc_results[method_key][scenario_key][pt] = data
                
    # Run the sweeps
    failures = []
    for method_key in target_methods:
        run_replay_chain_for_method = run_debug_chain or (
            run_acc_chain and method_key == "single_batch"
        )
        for scenario_key in target_scenarios:
            for pt in sweep_points:
                # Check if already computed to save time, and verify output folder and comparison results exist
                run_name = f"sweep_{scenario_key}_{method_key}_point_{pt}"
                run_root = COMPARE_ROOT / run_name
                mape_json_path = run_root / "compare_semantic_two_axis" / selected_mape_filename(args.MAPE_use_raw)
                aic_mape_json_path = run_root / "compare_aic" / selected_aic_mape_filename(args.MAPE_use_raw)

                raw_lead_ready = False
                raw_lead_refreshed = False
                if run_acc_chain or run_replay_chain_for_method:
                    scenario = SCENARIOS[scenario_key]
                    num_prompts, _ = acc_bench_workload(method_key, pt)
                    raw_lead_was_ready = raw_lead_available(
                        run_root,
                        method_key,
                        input_len=int(scenario["input_len"]),
                        output_len=int(scenario["output_len"]),
                        num_prompts=num_prompts,
                    )
                    raw_lead_ready = ensure_raw_lead_point(scenario_key, method_key, pt)
                    if not raw_lead_ready:
                        failures.append((scenario_key, method_key, pt, "raw_lead"))
                        continue
                    raw_lead_refreshed = not raw_lead_was_ready

                def run_acc_for_current_point() -> None:
                    if acc_bench_applies_to_method(method_key):
                        acc_data = run_acc_bench_point(scenario_key, method_key, pt)
                        if acc_data:
                            acc_results[method_key][scenario_key][str(pt)] = acc_data
                            with acc_db_path.open("w", encoding="utf-8") as f:
                                json.dump(acc_results, f, indent=2, sort_keys=True)
                        else:
                            failures.append((scenario_key, method_key, pt, "acc_bench"))
                    else:
                        print(
                            f"[sweeps] Skipping ACC bench_serving for single_batch: "
                            f"Scenario {scenario_key} | Point {pt}; using /generate raw/replay metrics."
                        )

                defer_acc_until_after_replay = (
                    run_acc_chain
                    and run_replay_chain_for_method
                    and method_key == "rps"
                    and acc_bench_applies_to_method(method_key)
                )
                if run_acc_chain and defer_acc_until_after_replay:
                    print(
                        f"[sweeps] Deferring RPS ACC bench until after debug replay: "
                        f"Scenario {scenario_key} | Method {method_key} | Point {pt}"
                    )
                elif run_acc_chain:
                    run_acc_for_current_point()

                if (
                    run_replay_chain_for_method
                    and args.MAPE_use_raw
                    and method_key == "rps"
                    and not raw_data_available(run_root)
                    and os.environ.get("FORCE_RECOLLECT", "0") != "1"
                    and os.environ.get("SKIP_RAW_SGLANG_COLLECT") != "0"
                ):
                    if materialize_raw_from_acc_bench(run_root):
                        print(
                            f"[sweeps] Reusing ACC raw bench metrics for debug raw baseline: "
                            f"Scenario {scenario_key} | Method {method_key} | Point {pt}"
                        )

                if run_replay_chain_for_method:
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
                        or raw_lead_refreshed
                    )

                    has_all_data = (
                        actual_data_available(run_root)
                        and hisim_replay_available(run_root)
                        and aic_replay_available(run_root)
                        and mape_json_path.exists()
                        and aic_mape_json_path.exists()
                        and (not args.MAPE_use_raw or raw_baseline_available_for_method(run_root, method_key))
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
                    else:
                        run_data = run_pipeline(
                            scenario_key,
                            method_key,
                            pt,
                            mape_use_raw=args.MAPE_use_raw,
                            raw_lead_ready=raw_lead_ready,
                            raw_lead_refreshed=raw_lead_refreshed,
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

                if defer_acc_until_after_replay:
                    run_acc_for_current_point()

            if run_replay_chain_for_method:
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
        
    report_path = write_sweep_report(
        results,
        aic_results,
        target_methods,
        target_scenarios,
        sweep_points,
        mape_use_raw=args.MAPE_use_raw,
        acc_results=acc_results,
    )
    print(f"[sweeps] Report regenerated: {report_path}")
        
if __name__ == "__main__":
    main()
