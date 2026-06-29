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
ARTIFACTS_DIR = Path("/root/.gemini/antigravity-ide/brain/1211e98e-1148-48af-827a-a28ba88c4cbf")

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
    "RAW_SGLANG_COLLECT": "1",
    "SKIP_RAW_SGLANG_COLLECT": "1",
    "RAW_SGLANG_WARMUP_REQUESTS": "1",
    "RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP": "1",
    "RAW_SGLANG_STREAM": "1",
    "DISABLE_OVERLAP_SCHEDULE": "0",
    "DISABLE_CUDA_GRAPH": "0",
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

def free_ports():
    print("[sweeps] Ensuring ports 31020 and 31021 are free...")
    try:
        subprocess.run("fuser -k -n tcp 31020 31021 || /usr/bin/fuser -k -n tcp 31020 31021 || true", shell=True, check=True)
        subprocess.run("pkill -9 -f sglang.launch_server || pkill -9 -f sglang.srt || true", shell=True, check=True)
        time.sleep(2)
    except Exception as e:
        print(f"[sweeps] Warning free_ports failed: {e}")

def run_pipeline(scenario_key, method_key, point_val):
    scenario = SCENARIOS[scenario_key]
    method = METHODS[method_key]
    
    # Setup run directories
    run_name = f"sweep_{scenario_key}_{method_key}_point_{point_val}"
    run_root = COMPARE_ROOT / run_name
    
    env = os.environ.copy()
    env.update(ENV_DEFAULTS)
    
    env["RUN_ROOT"] = str(run_root)
    env["ACTUAL_DIR"] = str(run_root / "actual")
    env["HISIM_DIR"] = str(run_root / "hisim_real")
    env["COMPARE_DIR"] = str(run_root / "compare_semantic_two_axis")
    env["RAW_DIR"] = str(run_root / "raw_sglang")
    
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
        
    print(f"\n========================================================")
    print(f"[sweeps] RUNNING: Scenario {scenario_key} ({scenario['name']}) | Method {method_key} | Point {point_val}")
    print(f"[sweeps] RUN_ROOT={run_root}")
    print(f"========================================================")
    
    free_ports()
    
    cmd = ["bash", "./run_align_pipeline.sh"]
    
    start_time = time.time()
    try:
        res = subprocess.run(cmd, cwd=str(SCRIPT_DIR), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=1200)
        duration = time.time() - start_time
        print(f"[sweeps] Completed in {duration:.1f}s with code {res.returncode}")
        
        # Verify result output
        mape_json_path = run_root / "compare_semantic_two_axis" / "raw_hisim_stdout_mape.json"
        if not mape_json_path.exists():
            print(f"[sweeps] Error: raw_hisim_stdout_mape.json missing at {mape_json_path}!")
            print(f"[sweeps] Run log tail:\n" + "\n".join(res.stdout.splitlines()[-40:]))
            return None
        
        with mape_json_path.open("r") as f:
            return json.load(f)
            
    except subprocess.TimeoutExpired as e:
        print(f"[sweeps] Timeout expired after 5 minutes!")
        free_ports()
        return None
    except Exception as e:
        print(f"[sweeps] Run encountered exception: {e}")
        return None

def plot_curves(results, method_key, sweep_points, output_png):
    print(f"[sweeps] Generating plots for {method_key}...")
    
    if "seaborn-v0_8-whitegrid" in plt.style.available:
        plt.style.use("seaborn-v0_8-whitegrid")
    else:
        plt.style.use("ggplot")
        
    fig, axes = plt.subplots(4, 5, figsize=(25, 16), sharex=True)
    fig.suptitle(f"Performance Comparison: HiSim Simulation vs Raw SGLang ({METHODS[method_key]['xlabel']} Sweep)", fontsize=22, weight="bold")
    
    method = METHODS[method_key]
    
    for r_idx, scenario_key in enumerate(sorted(SCENARIOS.keys())):
        scenario = SCENARIOS[scenario_key]
        for c_idx, metric in enumerate(METRIC_KEYS):
            ax = axes[r_idx, c_idx]
            
            # Collect points for curves
            x_vals = []
            y_raw = []
            y_hisim = []
            
            for pt in sweep_points:
                run_data = results[method_key].get(scenario_key, {}).get(str(pt))
                if run_data and "metrics" in run_data and metric in run_data["metrics"]:
                    x_vals.append(pt)
                    y_raw.append(run_data["metrics"][metric]["raw"])
                    y_hisim.append(run_data["metrics"][metric]["hisim"])
            
            if x_vals:
                ax.plot(x_vals, y_hisim, label="simulate (hisim)", color="#1f77b4", linewidth=2.5, marker="o")
                ax.plot(x_vals, y_raw, label="real (raw)", color="#ff7f0e", linestyle="--", linewidth=2.5, marker="x")
                
            ax.set_title(f"{scenario['name']}\n{METRIC_LABELS[metric]}", fontsize=10, weight="semibold")
            if r_idx == 3:
                ax.set_xlabel(method["xlabel"], fontsize=10)
            
            ax.grid(True, linestyle="--", alpha=0.6)
            
            # Place legend inside only once
            if r_idx == 0 and c_idx == 0:
                ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", shadow=True)
                
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(output_png, dpi=150)
    plt.close()
    print(f"[sweeps] Plots saved to {output_png}")

def generate_mape_markdown_table(results, method_key, sweep_points):
    method = METHODS[method_key]
    md = f"### MAPE Summary Table for {method_key.replace('_', ' ').title()} Sweep\n\n"
    
    md += "| Scenario | Metric | " + " | ".join(f"{method['xlabel']}={pt}" for pt in sweep_points) + " | Average MAPE |\n"
    md += "| :--- | :--- | " + " | ".join("---" for _ in sweep_points) + " | :--- |\n"
    
    for scenario_key in sorted(SCENARIOS.keys()):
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

def main():
    parser = argparse.ArgumentParser(description="Run sweeps for SGLang/HiSim timing comparison.")
    parser.add_argument("--pilot", action="store_true", help="Run a quick pilot sweep of BATCH_SIZE=[1, 2] on Scenario C only.")
    parser.add_argument("--full", action="store_true", help="Run the full sweep suite.")
    args = parser.parse_args()
    
    if not args.pilot and not args.full:
        print("Please specify either --pilot or --full.")
        sys.exit(1)
        
    if args.pilot:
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
            results = {"single_batch": {}, "rps": {}}
    else:
        results = {"single_batch": {}, "rps": {}}
        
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
                # Check if already computed to save time
                existing = results[method_key][scenario_key].get(str(pt))
                if existing:
                    print(f"[sweeps] Skipping Scenario {scenario_key} | Method {method_key} | Point {pt} (Already computed).")
                    continue
                    
                run_data = run_pipeline(scenario_key, method_key, pt)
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
    
    for method_key in target_methods:
        png_name = f"{method_key}_sweep.png"
        png_path = SCRIPT_DIR / png_name
        plot_curves(results, method_key, sweep_points, png_path)
        
        # Copy to artifacts directory so we can render it
        if ARTIFACTS_DIR.exists():
            shutil.copy(str(png_path), str(ARTIFACTS_DIR / png_name))
            
        md_content += f"## {method_key.replace('_', ' ').title()} Sweep Analysis\n\n"
        md_content += f"![{method_key.title()} Curve Graph]({png_name})\n\n"
        md_content += generate_mape_markdown_table(results, method_key, sweep_points)
        md_content += "\n\n---\n\n"
        
    # Write report file
    report_path = SCRIPT_DIR / "sweep_report.md"
    report_path.write_text(md_content, encoding="utf-8")
    
    if ARTIFACTS_DIR.exists():
        shutil.copy(str(report_path), str(ARTIFACTS_DIR / "sweep_report.md"))
        print(f"[sweeps] Report saved to artifacts: {ARTIFACTS_DIR / 'sweep_report.md'}")
        
if __name__ == "__main__":
    main()
