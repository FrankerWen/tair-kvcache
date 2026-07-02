import os
import sys
import json
import time
import subprocess
import argparse
import shutil
from pathlib import Path
import matplotlib.pyplot as plt

# Define paths
SCRIPT_DIR = Path(__file__).parent.resolve()
COMPARE_ROOT = Path("/workspace/hisim_align/hisim_sglang_compare")
ARTIFACTS_DIR = Path("/root/.gemini/antigravity-ide/brain/fc0b0a7a-18a9-4a6e-8dd3-6115778c9824")


# Config defaults
ENV_DEFAULTS = {
    "PYTHON": "/workspace/hisim_align/hisim_sglang_align/.venv-hisim/bin/python",
    "HISIM_ROOT": "/workspace/hisim_align/tair-kvcache/hisim",
    "SGLANG_ROOT": "/workspace/hisim_align/sglang",
    "COMPARE_ROOT": str(COMPARE_ROOT),
    "MODEL_SRC": "/workspace/models/DeepSeek-V3",
    "MODEL_DIR": "/workspace/hisim_align/hisim_sglang_align/model_cache/DeepSeek-V3_layers4_maxpos163840",
    "NUM_LAYERS": "4",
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
    "SKIP_COLLECT": "1",
    "SKIP_REPLAY": "0",
    "SKIP_COMPARE": "0",
    "RAW_SGLANG_COLLECT": "0",
    "SKIP_RAW_SGLANG_COLLECT": "1",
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
    return "raw_hisim_stdout_mape.json" if mape_use_raw else "actual_hisim_stdout_mape.json"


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
    return (actual_dir / "events.jsonl").exists() and (actual_dir / "requests.jsonl").exists()


def hisim_replay_available(run_root: Path) -> bool:
    hisim_dir = run_root / "hisim_real"
    return (hisim_dir / "iteration.jsonl").exists() and (hisim_dir / "request.jsonl").exists()


def get_metric_pair(run_data: dict, metric: str) -> tuple[float | None, float | None, str, str]:
    baseline = str(run_data.get("baseline") or "actual")
    prediction = str(run_data.get("prediction") or "hisim")
    row = ((run_data.get("metrics") or {}).get(metric)) or {}
    return row.get(baseline), row.get(prediction), baseline, prediction

def free_ports():
    print("[sweeps] Ensuring ports 31020 and 31021 are free...")
    try:
        subprocess.run("fuser -k -n tcp 31020 31021 || /usr/bin/fuser -k -n tcp 31020 31021 || true", shell=True, check=True)
        subprocess.run("pkill -9 -f sglang.launch_server || pkill -9 -f sglang.srt || true", shell=True, check=True)
        time.sleep(2)
    except Exception as e:
        print(f"[sweeps] Warning free_ports failed: {e}")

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
    if existing_actual and not force_recollect:
        env["SKIP_COLLECT"] = "1"
    else:
        env["SKIP_COLLECT"] = "0"
        
    if existing_actual and existing_hisim and not force_recollect:
        env["SKIP_REPLAY"] = "1"
    else:
        env["SKIP_REPLAY"] = "0"
    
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
    if mape_use_raw:
        env["RAW_SGLANG_COLLECT"] = "1"
        skip_raw_collect_explicit = "SKIP_RAW_SGLANG_COLLECT" in os.environ
        if raw_data_available(run_root) and not force_recollect:
            if not skip_raw_collect_explicit:
                env["SKIP_RAW_SGLANG_COLLECT"] = "1"
        else:
            env["SKIP_RAW_SGLANG_COLLECT"] = "0"
    else:
        env["RAW_SGLANG_COLLECT"] = "0"
        env["SKIP_RAW_SGLANG_COLLECT"] = "1"

        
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
        
        # Verify result output
        mape_json_path = run_root / "compare_semantic_two_axis" / selected_mape_filename(mape_use_raw)
        if not mape_json_path.exists():
            print(f"[sweeps] Error: selected MAPE JSON missing at {mape_json_path}!")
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
            baseline_key = "raw" if mape_use_raw else "actual"
            
            for pt in sweep_points:
                run_data = results[method_key].get(scenario_key, {}).get(str(pt))
                if run_data and "metrics" in run_data and metric in run_data["metrics"]:
                    baseline_value, hisim_value, baseline_key, _ = get_metric_pair(run_data, metric)
                    x_vals.append(pt)
                    y_baseline.append(baseline_value)
                    y_hisim.append(hisim_value)
            
            if x_vals:
                ax.plot(x_vals, y_hisim, label="simulate (hisim)", color="#1f77b4", linewidth=2.5, marker="o")
                ax.plot(x_vals, y_baseline, label=f"real ({baseline_key})", color="#ff7f0e", linestyle="--", linewidth=2.5, marker="x")
                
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
):
    method = METHODS[method_key]
    pair = "Raw vs HiSim" if mape_use_raw else "Actual vs HiSim"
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


def load_pair_mape(run_root: Path, filename: str) -> dict | None:
    path = run_root / "compare_semantic_two_axis" / filename
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def load_existing_mape_results(method_keys, scenario_keys, sweep_points, *, mape_use_raw: bool) -> dict:
    results = empty_results()
    filename = selected_mape_filename(mape_use_raw)
    for method_key in method_keys:
        for scenario_key in scenario_keys:
            for pt in sweep_points:
                run_root = COMPARE_ROOT / f"sweep_{scenario_key}_{method_key}_point_{pt}"
                mape = load_pair_mape(run_root, filename)
                if mape:
                    results[method_key][scenario_key][str(pt)] = mape
    return results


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
    parser.add_argument("--MAPE_use_raw", action="store_true", default=True, help="Use raw-vs-HiSim MAPE and enable raw collection/reuse. Set SKIP_RAW_SGLANG_COLLECT=0 to force raw recollection.")
    args = parser.parse_args()
    
    # Check if single point parameters are specified
    has_single_point = (args.scenario is not None or args.method is not None or args.point is not None)
    
    if not args.pilot and not args.full and not has_single_point:
        print("Please specify --pilot, --full, or at least one of --scenario/--method/--point.")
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
        
    # Load existing database if any
    db_path = SCRIPT_DIR / "sweep_results.json"
    if db_path.exists():
        try:
            with db_path.open("r") as f:
                results = json.load(f)
        except Exception:
            results = empty_results()
    else:
        results = empty_results()
        
    # Initialize keys if missing
    for m in METHODS:
        if m not in results:
            results[m] = {}
        for s in SCENARIOS:
            if s not in results[m]:
                results[m][s] = {}
                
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
                
                force_recollect = os.environ.get("FORCE_RECOLLECT", "0") == "1"
                force_selected_mape = (
                    args.MAPE_use_raw
                    and os.environ.get("SKIP_RAW_SGLANG_COLLECT") == "0"
                ) or force_recollect
                if mape_json_path.exists() and not force_selected_mape:

                    with mape_json_path.open("r", encoding="utf-8") as f:
                        results[method_key][scenario_key][str(pt)] = json.load(f)
                    with db_path.open("w", encoding="utf-8") as f:
                        json.dump(results, f, indent=2, sort_keys=True)
                    print(f"[sweeps] Skipping Scenario {scenario_key} | Method {method_key} | Point {pt} (Selected MAPE already exists).")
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
                else:
                    failures.append((scenario_key, method_key, pt))
                    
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
        )
        
        # Copy to artifacts directory so we can render it
        if ARTIFACTS_DIR.exists():
            shutil.copy(str(png_path), str(ARTIFACTS_DIR / png_name))
            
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
            if ARTIFACTS_DIR.exists():
                shutil.copy(str(actual_png_path), str(ARTIFACTS_DIR / actual_png_name))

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
    
    if ARTIFACTS_DIR.exists():
        shutil.copy(str(report_path), str(ARTIFACTS_DIR / "sweep_report.md"))
        print(f"[sweeps] Report saved to artifacts: {ARTIFACTS_DIR / 'sweep_report.md'}")
        
if __name__ == "__main__":
    main()
