import argparse
import json
import math
import numpy as np
import os
import heapq

from transformers import AutoTokenizer, AutoConfig

from hisim.spec.model.base import ModelInfo
from hisim.spec.accelerator.base import AcceleratorInfo
import hisim.spec.accelerator.info  # noqa
from hisim.spec.data_type import DataType
from hisim.simulation.types import SchedulerConfig
from hisim.simulation.utils import estimate_kv_cache_pool_capacity


def get_random_valid_ids(tokenizer, length: int) -> list[int]:
    """Sample valid token IDs based on the model's tokenizer vocab size."""
    vocab_size = getattr(tokenizer, "vocab_size", None)
    if vocab_size is None:
        vocab_size = len(tokenizer)
        
    safe_start = min(100, vocab_size - 2)
    safe_end = max(safe_start + 1, vocab_size - 100)
    
    if safe_end <= safe_start:
        safe_start = 1
        safe_end = max(2, vocab_size - 1)
        
    return np.random.randint(safe_start, safe_end, size=length).tolist()


def get_normal_length(mean: float, std: float) -> int:
    """Sample a length from normal distribution, bound it to be at least 1."""
    if std <= 0:
        return int(mean)
    val = int(round(np.random.normal(mean, std)))
    return max(1, val)


def main():
    parser = argparse.ArgumentParser(description="Generate Causality-Aware Interleaved Trace using a Virtual Client Simulator")
    parser.add_argument("--output-path", type=str, default="l3_interleaved_trace.jsonl", help="Output JSONL trace path")
    parser.add_argument("--model-path", type=str, required=True, help="Path or name of the HF model")
    parser.add_argument("--device-name", type=str, default="H20", help="HW accelerator name for capacity estimate (e.g., H20, A100_80GB)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    
    parser.add_argument("--num-sessions", type=int, default=None, help="Number of distinct sessions (calculated automatically if not provided)")
    parser.add_argument("--initial-context-len-mean", type=float, default=4096.0, help="Mean length of initial documents/contexts")
    parser.add_argument("--initial-context-len-std", type=float, default=128.0, help="Std dev of initial documents/contexts")
    
    parser.add_argument("--num-iters", type=int, default=4, help="Number of conversation rounds (queries) per session")
    
    parser.add_argument("--append-len-mean", type=float, default=64.0, help="Mean length of newly appended tokens per iteration")
    parser.add_argument("--append-len-std", type=float, default=16.0, help="Std dev of newly appended tokens")
    
    parser.add_argument("--output-len-mean", type=float, default=256.0, help="Mean length of generated output tokens per request")
    parser.add_argument("--output-len-std", type=float, default=32.0, help="Std dev of output tokens")
    
    parser.add_argument("--request-rate", type=float, default=10.0, help="Overall System Requests per second (RPS). Controls pacing of all requests.")
    parser.add_argument("--user-think-time", type=float, default=0.0, help="Agentic think time between rounds (seconds)")
    
    # Mock latency parameters to simulate causal completion times
    parser.add_argument("--mock-ttft", type=float, default=0.2, help="Simulated TTFT (Time To First Token) in seconds")
    parser.add_argument("--mock-tpot", type=float, default=0.03, help="Simulated TPOT (Time Per Output Token) in seconds")
    
    parser.add_argument("--hicache-ratio", type=float, default=2.0, help="Ratio of DRAM cache size to HBM cache size (for automatic num-sessions)")
    
    args = parser.parse_args()
    np.random.seed(args.seed)

    print(f"Loading tokenizer and config from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    hf_config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    
    if args.num_sessions is None:
        print(f"num_sessions not provided. Calculating required sessions using HW info: {args.device_name}")
        model = ModelInfo.from_config(hf_config.__dict__)
        hw = AcceleratorInfo.find_by_hw_name(args.device_name)
        if hw is None:
            available = list(AcceleratorInfo.list_all_hws().keys())
            raise ValueError(f"Unknown device: {args.device_name}. Available devices: {available}")
            
        sched_config = SchedulerConfig(
            model=model, max_prefill_tokens=4096, chunked_prefill_size=4096,
            mem_fraction_static=0.9, tp_size=1, ep_size=1, dp_size=1,
            data_type=DataType.FP16, kv_cache_data_type=DataType.FP16,
            page_size=16, backend_name="sglang", backend_version=None
        )
        
        hbm_max_tokens = estimate_kv_cache_pool_capacity(model, hw, sched_config)
        dram_max_tokens = int(hbm_max_tokens * args.hicache_ratio)
        total_cache_tokens = hbm_max_tokens + dram_max_tokens
        
        # Factor 1.5 guarantees L3 evictions
        args.num_sessions = math.ceil((total_cache_tokens * 1.5) / args.initial_context_len_mean)
        print(f" -> Auto-calculated num_sessions = {args.num_sessions} (HBM: {hbm_max_tokens:,}, DRAM: {dram_max_tokens:,})")

    # 1. Generate core static lengths for each session
    print("Pre-generating context lengths for all sessions...")
    session_data = [] # stores dict per session
    for s_idx in range(args.num_sessions):
        ctx_len = get_normal_length(args.initial_context_len_mean, args.initial_context_len_std)
        session_dict = {
            "docs": get_random_valid_ids(tokenizer, ctx_len),
            "appends": [],
            "outputs": []
        }
        for _ in range(args.num_iters):
            q_len = get_normal_length(args.append_len_mean, args.append_len_std)
            o_len = get_normal_length(args.output_len_mean, args.output_len_std)
            session_dict["appends"].append(get_random_valid_ids(tokenizer, q_len))
            session_dict["outputs"].append(o_len)
            
        session_data.append(session_dict)

    print("Running Virtual Client Event Simulator...")
    trace_requests = []
    
    # Priority queue for event timeline
    # Elements: (task_ready_time, session_idx, round_idx, current_prefix_ids)
    ready_queue = []
    
    # Populate initial rounds (Round 0)
    for s_idx in range(args.num_sessions):
        initial_prefix = list(session_data[s_idx]["docs"])
        heapq.heappush(ready_queue, (0.0, s_idx, 0, initial_prefix))

    global_poisson_time = 0.0

    while ready_queue:
        task_ready_time, session_idx, round_idx, current_prefix_ids = heapq.heappop(ready_queue)
        
        # Determine strict Global RPS Poisson enforcement
        if args.request_rate > 0:
            gap = np.random.exponential(1.0 / args.request_rate)
            global_poisson_time += gap
        else:
            global_poisson_time = 0.0
            
        # The request fires only when BOTH its causal dependency is met AND the global token bucket allows it.
        # This accurately models requests piling up if RPS > simulation concurrency
        send_time = max(task_ready_time, global_poisson_time)
        
        # Construct current request's fully accumulated input_ids
        # Context + Outputs from previous rounds + Append for THIS round
        append_ids = session_data[session_idx]["appends"][round_idx]
        request_input_ids = current_prefix_ids + append_ids
        
        output_len = session_data[session_idx]["outputs"][round_idx]
        
        trace_requests.append({
            "input_ids": request_input_ids,
            "input_length": len(request_input_ids),
            "output_length": output_len,
            "timestamp": send_time
        })
        
        # If this session has more rounds, simulate the completion and schedule the next round
        if round_idx < args.num_iters - 1:
            # 1. Simulate Decode Latency
            mock_decode_latency = args.mock_ttft + (args.mock_tpot * output_len)
            completion_time = send_time + mock_decode_latency
            
            # 2. Add Output Tokens to the prefix context (Zero-copy logical extension)
            # In a real engine, the output tokens become part of the ongoing prompt
            mock_output_ids = get_random_valid_ids(tokenizer, output_len)
            next_prefix_ids = request_input_ids + mock_output_ids
            
            # 3. Schedule next round after User Think Time
            next_ready_time = completion_time + args.user_think_time
            heapq.heappush(ready_queue, (next_ready_time, session_idx, round_idx + 1))

    # Optional: Sort requests strictly by timestamp just in case
    trace_requests.sort(key=lambda x: x["timestamp"])

    out_dir = os.path.dirname(args.output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        
    print(f"Saving {len(trace_requests)} requests to {args.output_path} (hisim-collection format)...")
    with open(args.output_path, "w") as f:
        for idx, req in enumerate(trace_requests):
            f.write(json.dumps(req) + "\n")

    print(f"End Time (simulated): {trace_requests[-1]['timestamp']:.2f}s")
    print("Success! Virtual Client simulator trace generated.")

if __name__ == "__main__":
    main()
