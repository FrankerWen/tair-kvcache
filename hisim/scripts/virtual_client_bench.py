import argparse
import asyncio
import json
import math
import time
import aiohttp
import numpy as np
import datetime
import os

from transformers import AutoTokenizer

from hisim.simulation.manager.config import ConfigManager
from hisim.simulation.utils import estimate_kv_cache_pool_capacity
import hisim.spec.accelerator.info  # noqa


def get_random_valid_ids(tokenizer, length: int, rng) -> list[int]:
    """Sample valid token IDs based on the model's tokenizer vocab size."""
    vocab_size = getattr(tokenizer, "vocab_size", None)
    if vocab_size is None:
        vocab_size = len(tokenizer)
        
    safe_start = min(100, vocab_size - 2)
    safe_end = max(safe_start + 1, vocab_size - 100)
    
    if safe_end <= safe_start:
        safe_start = 1
        safe_end = max(2, vocab_size - 1)
        
    return rng.integers(safe_start, safe_end, size=length).tolist()


def get_normal_length(mean: float, std: float, rng) -> int:
    if std <= 0:
        return int(mean)
    val = int(round(rng.normal(mean, std)))
    return max(1, val)


class RateLimiter:
    """Poisson arrival rate limiter. Each acquire() consumes one send credit."""
    def __init__(self, rps: float, rng, simulation: bool = False):
        self.rps = rps
        self.rng = rng
        self.simulation = simulation
        self._next_credit_at_physical = time.monotonic()
        self._next_credit_at_simulated = 0.0

    async def acquire(self, requested_sim_time=0.0) -> float:
        """Block until a send credit is available, then consume it."""
        if self.rps <= 0:
            return requested_sim_time
            
        if self.simulation:
            assigned_time = max(requested_sim_time, self._next_credit_at_simulated)
            self._next_credit_at_simulated = assigned_time + self.rng.exponential(1.0 / self.rps)
            return assigned_time
        else:
            now = time.monotonic()
            wait = self._next_credit_at_physical - now
            if wait > 0:
                await asyncio.sleep(wait)
            self._next_credit_at_physical = time.monotonic() + self.rng.exponential(1.0 / self.rps)
            return time.time()



class EventType:
    ISSUE_REQ = 1
    RECEIVE_RESP = 2

class ChatSession:
    def __init__(self, session_id: int, args, tokenizer, rng, trace_queue=None):
        self.session_id = session_id
        self.args = args
        self.tokenizer = tokenizer
        self.rng = rng
        self.trace_queue = trace_queue
        
        ctx_len = get_normal_length(args.initial_context_len_mean, args.initial_context_len_std, self.rng)
        self.input_ids = get_random_valid_ids(tokenizer, ctx_len, self.rng)

class VirtualClientManager:
    def __init__(self, args, tokenizer, rng):
        self.args = args
        self.tokenizer = tokenizer
        self.rng = rng
        
        limiter_rng = np.random.default_rng(int(self.rng.integers(1<<31)))
        self.limiter = RateLimiter(args.request_rate, limiter_rng, getattr(args, "bench_mode", "normal") == "simulation")
        
        self.active_requests = 0
        self.completed_requests = 0
        self.successful_requests = 0
        self.total_latency = 0.0
        self.completed_sessions = 0
        self.total_sessions = args.num_sessions
        self.results = []
        self.bench_start_time = 0.0
        self.bench_end_time = 0.0
        
        self.trace_file = None
        self.trace_queue = None
        if args.save_trace_path:
            out_dir = os.path.dirname(args.save_trace_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            self.trace_queue = asyncio.Queue()
            self.trace_file = open(args.save_trace_path, "w")

        import heapq
        self.pq = [] # (sim_time, event_type, session_id, round_idx, data)
        self.inflight_req_times = []
        self.global_clock = 0.0
        self.event_cond = asyncio.Condition()

    async def trace_writer_loop(self):
        while True:
            item = await self.trace_queue.get()
            if item is None:
                break
            self.trace_file.write(json.dumps(item) + "\n")
            self.trace_file.flush()

    async def monitor_loop(self):
        start_time = time.time()
        prev_completed = self.completed_requests
        try:
            while True:
                interval_start = time.monotonic()
                await asyncio.sleep(5.0)
                actual_interval = time.monotonic() - interval_start
                
                now = time.time()
                elapsed = now - start_time
                avg_qps = self.completed_requests / elapsed if elapsed > 0 else 0.0
                
                delta = self.completed_requests - prev_completed
                instant_qps = delta / actual_interval if actual_interval > 0 else 0.0
                prev_completed = self.completed_requests
                avg_latency = (self.total_latency / self.successful_requests) if self.successful_requests > 0 else 0.0
                
                print(f"[Monitor] Active HTTP reqs: {self.active_requests} | Completed reqs: {self.completed_requests} "
                      f"| Completed Sessions: {self.completed_sessions}/{self.total_sessions} "
                      f"| Avg QPS: {avg_qps:.2f} | Instant QPS: {instant_qps:.2f} | Avg Latency: {avg_latency:.3f}s", flush=True)
        except asyncio.CancelledError:
            pass

    async def _async_issue_request(self, http_session, chat_session, round_idx, req_time):
        args = self.args
        rng = chat_session.rng
        
        output_len = get_normal_length(args.output_len_mean, args.output_len_std, rng)
        
        if chat_session.trace_queue:
            trace_req = {
                "input_ids": list(chat_session.input_ids),
                "input_length": len(chat_session.input_ids),
                "output_length": output_len,
                "timestamp": time.time(),
                "session_id": chat_session.session_id,
                "round_idx": round_idx
            }
            await chat_session.trace_queue.put(trace_req)
            
        total_requests = args.num_sessions if getattr(args, "bench_mode", "normal") == "simulation" else (args.num_sessions * args.num_iters)
        
        if args.log_level == "debug":
            print(f"DEBUG [Time: {req_time:.4f}] Session {chat_session.session_id} Round {round_idx} request creating")
        
        payload = {
            "input_ids": list(chat_session.input_ids),
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": output_len,
                "ignore_eos": True,
            },
            "stream": False
        }
        if getattr(args, "bench_mode", "normal") == "simulation":
            payload["sampling_params"]["custom_params"] = {
                "simulation": {
                    "created_time": req_time,
                    "total_request": total_requests
                }
            }
            
        api_url = f"http://{args.host}:{args.port}/generate"
        
        self.active_requests += 1
        st = time.perf_counter()
        success = False
        data = None
        try:
            async with http_session.post(api_url, json=payload) as response:
                if response.status == 200:
                    data = await response.json()
                    success = True
                else:
                    error_text = await response.text()
                    print(f"Error on Session {chat_session.session_id} Round {round_idx}: HTTP {response.status} {error_text}")
        except Exception as e:
            print(f"Exception on Session {chat_session.session_id} Round {round_idx}: {e}")
        finally:
            latency = time.perf_counter() - st
            if success:
                self.total_latency += latency
                self.successful_requests += 1
            self.active_requests -= 1
            self.completed_requests += 1
            
            actual_output_len = payload["sampling_params"]["max_new_tokens"]
            sim_finish = req_time
            if success and data and "meta_info" in data:
                if "completion_tokens" in data["meta_info"]:
                    actual_output_len = data["meta_info"]["completion_tokens"]
                if getattr(args, "bench_mode", "normal") == "simulation":
                    sim_finish = data["meta_info"].get("simulation_finish_time", req_time)
                if args.log_level == "debug":
                    print(f"DEBUG [Time: {sim_finish:.4f}] Session {chat_session.session_id} Round {round_idx} response received (latency={sim_finish - req_time:.4f})")
            
            if success:
                appended_output = [1] * actual_output_len
                chat_session.input_ids.extend(appended_output)
            
            async with self.event_cond:
                import heapq
                heapq.heappush(self.pq, (sim_finish, EventType.RECEIVE_RESP, chat_session.session_id, round_idx, success))
                self.inflight_req_times.remove(req_time)
                
                # Record result for benchmark report
                self.results.append({
                    "success": success,
                    "latency": latency,
                    "sim_latency": sim_finish - req_time if success else 0,
                    "ttft": latency, # Non-streaming fallback
                    "sim_ttft": sim_finish - req_time if success else 0, # Non-streaming fallback
                    "input_len": len(chat_session.input_ids) - (actual_output_len if success else 0),
                    "output_len": actual_output_len if success else 0,
                })
                
                self.event_cond.notify()

    async def run_all(self):
        trace_task = None
        if self.trace_file:
            trace_task = asyncio.create_task(self.trace_writer_loop())
            
        timeout = aiohttp.ClientTimeout(total=None)
        # Simulation mode requires all requests to be issued
        if getattr(self.args, "bench_mode", "normal") == "simulation":
            max_connections = max(self.total_sessions, self.args.max_connections)
        else:
            max_connections = min(self.total_sessions, self.args.max_connections)
        connector = aiohttp.TCPConnector(limit=max_connections)
        
        chat_sessions = {}
        import heapq
        
        async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
            for i in range(self.total_sessions):
                session_rng = np.random.default_rng(int(self.rng.integers(1<<31)))
                cs = ChatSession(session_id=i, args=self.args, tokenizer=self.tokenizer, rng=session_rng, trace_queue=self.trace_queue)
                chat_sessions[i] = cs
                
                t_issue = await self.limiter.acquire(0.0)
                heapq.heappush(self.pq, (t_issue, EventType.ISSUE_REQ, i, 0, True))
                
            monitor_task = asyncio.create_task(self.monitor_loop())
            
            # Start profile/simulation on server
            if getattr(self.args, "bench_mode", "normal") == "simulation":
                try:
                    await session.post(f"http://{self.args.host}:{self.args.port}/start_profile")
                except Exception as e:
                    print(f"Warning: Failed to start profile on server: {e}")

            self.bench_start_time = time.perf_counter()
            
            while self.pq or self.inflight_req_times:
                async with self.event_cond:
                    while not self.pq:
                        await self.event_cond.wait()
                    
                    ev_time, ev_type, sid, ridx, data = heapq.heappop(self.pq)
                    self.global_clock = max(self.global_clock, ev_time)
                
                cs = chat_sessions[sid]
                
                if ev_type == EventType.ISSUE_REQ:
                    async with self.event_cond:
                        self.inflight_req_times.append(ev_time)
                    asyncio.create_task(self._async_issue_request(session, cs, ridx, ev_time))
                    
                elif ev_type == EventType.RECEIVE_RESP:
                    success = data
                    if success and ridx < self.args.num_iters - 1:
                        q_len = get_normal_length(self.args.append_len_mean, self.args.append_len_std, cs.rng)
                        next_prompt = get_random_valid_ids(self.tokenizer, q_len, cs.rng)
                        cs.input_ids.extend(next_prompt)
                        
                        t_next = ev_time
                        think_time = 0.0
                        if self.args.user_think_time > 0:
                            think_time = cs.rng.exponential(self.args.user_think_time)
                            t_next += think_time
                            
                        assigned_time = await self.limiter.acquire(t_next)
                        if self.args.log_level == "debug":
                            if assigned_time != t_next:
                                print(f"DEBUG [Time: {self.global_clock:.4f}] Session {sid} Round {ridx+1} delayed by RPS from {t_next:.4f} to {assigned_time:.4f} (think_time={think_time:.4f})")
                            else:
                                print(f"DEBUG [Time: {self.global_clock:.4f}] Session {sid} Round {ridx+1} scheduling at {t_next:.4f} (think_time={think_time:.4f})")
                        
                        async with self.event_cond:
                            heapq.heappush(self.pq, (assigned_time, EventType.ISSUE_REQ, sid, ridx + 1, True))
                            self.event_cond.notify()
                    else:
                        self.completed_sessions += 1

            self.bench_end_time = time.perf_counter()
            monitor_task.cancel()
            
            # Stop profile/simulation on server
            if getattr(self.args, "bench_mode", "normal") == "simulation":
                try:
                    await session.post(f"http://{self.args.host}:{self.args.port}/stop_profile")
                except Exception as e:
                    print(f"Warning: Failed to stop profile on server: {e}")
            
        if self.trace_file:
            await self.trace_queue.put(None)
            await trace_task
            self.trace_file.close()

    def print_benchmark_results(self):
        """Calculate and print benchmark results similar to bench_serving.py"""
        if not self.results:
            print("No results to display.")
            return

        success_results = [r for r in self.results if r["success"]]
        if not success_results:
            print("All requests failed.")
            return

        is_sim = getattr(self.args, "bench_mode", "normal") == "simulation"
        
        # Pre-compute TPS/u for individual requests
        tps_us = []
        if is_sim:
            out_dir = os.getenv("HISIM_OUTPUT_DIR", "/tmp/hisim/output/")
            requests_path = os.path.join(out_dir, "request.jsonl")
            if os.path.exists(requests_path):
                try:
                    with open(requests_path, "r") as req_file:
                        for line in req_file:
                            req_stat = json.loads(line)
                            latencies = req_stat.get("gen_token_latencies", [])
                            out_len = req_stat.get("output_length", 0)
                            if out_len > 1 and len(latencies) > 1:
                                tpot = sum(latencies[1:]) / (out_len - 1)
                                if tpot > 0:
                                    tps_us.append(1.0 / tpot)
                except Exception:
                    pass
        else:
            for r in success_results:
                if r["output_len"] > 1:
                    tpot = (r["latency"] - r["ttft"]) / (r["output_len"] - 1)
                    if tpot > 0:
                        tps_us.append(1.0 / tpot)
                    
        # Try to load metrics from server if in simulation mode
        if is_sim:
            out_dir = os.getenv("HISIM_OUTPUT_DIR", "/tmp/hisim/output/")
            metrics_path = os.path.join(out_dir, "metrics.json")
            if os.path.exists(metrics_path):
                try:
                    with open(metrics_path, "r") as f:
                        metrics = json.load(f)
                    
                    print("\n{s:{c}^{n}}".format(s=" Serving Benchmark Result (Sim) ", n=50, c="="))
                    print("{:<40} {:<10}".format("Backend:", "sglang"))
                    print("{:<40} {:<10.2f}".format("Traffic request rate:", self.args.request_rate if getattr(self.args, 'request_rate', None) else float('inf')))
                    print("{:<40} {:<10}".format("Max request concurrency:", self.args.max_connections if getattr(self.args, 'max_connections', None) else "not set"))
                    print("{:<40} {:<10}".format("Benchmark Mode:", "simulation"))
                    print("{:<40} {:<10}".format("Successful requests:", metrics.get("completed", 0)))
                    print("{:<40} {:<10.2f}".format("Benchmark duration (s):", metrics.get("duration", 0.0)))
                    print("{:<40} {:<10}".format("Total input tokens:", metrics.get("total_input", 0)))
                    print("{:<40} {:<10}".format("Total input text tokens:", metrics.get("total_input_text", 0)))
                    print("{:<40} {:<10}".format("Total input vision tokens:", metrics.get("total_input_vision", 0)))
                    print("{:<40} {:<10}".format("Total generated tokens:", metrics.get("total_output", 0)))
                    print("{:<40} {:<10}".format("Total generated tokens (retokenized):", metrics.get("total_output_retokenized", 0)))
                    print("{:<40} {:<10.2f}".format("Request throughput (req/s):", metrics.get("request_throughput", 0.0)))
                    print("{:<40} {:<10.2f}".format("Input token throughput (tok/s):", metrics.get("input_throughput", 0.0)))
                    print("{:<40} {:<10.2f}".format("Output token throughput (tok/s):", metrics.get("output_throughput", 0.0)))
                    print("{:<40} {:<10.2f}".format("Peak output token throughput (tok/s):", metrics.get("max_output_tokens_per_s", 0.0)))
                    print("{:<40} {:<10}".format("Peak concurrent requests:", metrics.get("max_concurrent_requests", 0)))
                    print("{:<40} {:<10.2f}".format("Total token throughput (tok/s):", metrics.get("total_throughput", 0.0)))
                    print("{:<40} {:<10.2f}".format("Concurrency:", metrics.get("concurrency", 0.0)))
                    if "accept_length" in metrics and metrics["accept_length"] is not None:
                        print("{:<40} {:<10.2f}".format("Accept length:", metrics["accept_length"]))
                    
                    print("{s:{c}^{n}}".format(s="End-to-End Latency", n=50, c="-"))
                    print("{:<40} {:<10.2f}".format("Mean E2E Latency (ms):", metrics.get("mean_e2e_latency_ms", 0.0)))
                    print("{:<40} {:<10.2f}".format("Median E2E Latency (ms):", metrics.get("median_e2e_latency_ms", 0.0)))
                    
                    print("{s:{c}^{n}}".format(s="Time to First Token", n=50, c="-"))
                    print("{:<40} {:<10.2f}".format("Mean TTFT (ms):", metrics.get("mean_ttft_ms", 0.0)))
                    print("{:<40} {:<10.2f}".format("Median TTFT (ms):", metrics.get("median_ttft_ms", 0.0)))
                    print("{:<40} {:<10.2f}".format("P99 TTFT (ms):", metrics.get("p99_ttft_ms", 0.0)))
                    
                    print("{s:{c}^{n}}".format(s="Time per Output Token (excl. 1st token)", n=50, c="-"))
                    print("{:<40} {:<10.2f}".format("Mean TPOT (ms):", metrics.get("mean_tpot_ms", 0.0)))
                    print("{:<40} {:<10.2f}".format("Median TPOT (ms):", metrics.get("median_tpot_ms", 0.0)))
                    print("{:<40} {:<10.2f}".format("P99 TPOT (ms):", metrics.get("p99_tpot_ms", 0.0)))
                    
                    print("{s:{c}^{n}}".format(s="Inter-Token Latency", n=50, c="-"))
                    print("{:<40} {:<10.2f}".format("Mean ITL (ms):", metrics.get("mean_itl_ms", 0.0)))
                    print("{:<40} {:<10.2f}".format("Median ITL (ms):", metrics.get("median_itl_ms", 0.0)))
                    print("{:<40} {:<10.2f}".format("P95 ITL (ms):", metrics.get("p95_itl_ms", 0.0)))
                    print("{:<40} {:<10.2f}".format("P99 ITL (ms):", metrics.get("p99_itl_ms", 0.0)))
                    print("{:<40} {:<10.2f}".format("Max ITL (ms):", metrics.get("max_itl_ms", 0.0)))
                    
                    print("{s:{c}^{n}}".format(s="User Output Throughput (TPS/u)", n=50, c="-"))
                    print("{:<40} {:<10.2f}".format("Mean TPS/u (tok/s):", np.mean(tps_us) if tps_us else 0.0))
                    print("{:<40} {:<10.2f}".format("Median TPS/u (tok/s):", np.median(tps_us) if tps_us else 0.0))
                    print("{:<40} {:<10.2f}".format("P99 TPS/u (tok/s):", np.percentile(tps_us, 99) if tps_us else 0.0))
                    print("="*50)
                    return
                except Exception as e:
                    print(f"Warning: Failed to load simulation metrics: {e}")

        # Fallback to local calculation
        dur = self.bench_end_time - self.bench_start_time
        if is_sim:
            # In simulation, use the simulated total time (global_clock)
            dur = self.global_clock
            latencies = [r["sim_latency"] for r in success_results]
            ttfts = [r["sim_ttft"] for r in success_results]
        else:
            latencies = [r["latency"] for r in success_results]
            ttfts = [r["ttft"] for r in success_results]

        total_input = sum(r["input_len"] for r in success_results)
        total_output = sum(r["output_len"] for r in success_results)
        
        tpots = []
        for r in success_results:
            lat = r["sim_latency"] if is_sim else r["latency"]
            ttft = r["sim_ttft"] if is_sim else r["ttft"]
            if r["output_len"] > 1:
                tpots.append((lat - ttft) / (r["output_len"] - 1))

        print("\n{s:{c}^{n}}".format(s=f" Serving Benchmark Result {'(Sim Local)' if is_sim else ''} ", n=50, c="="))
        print("{:<40} {:<10}".format("Backend:", "sglang"))
        print("{:<40} {:<10.2f}".format("Traffic request rate:", self.args.request_rate if getattr(self.args, 'request_rate', None) else float('inf')))
        print("{:<40} {:<10}".format("Max request concurrency:", self.args.max_connections if getattr(self.args, 'max_connections', None) else "not set"))
        print("{:<40} {:<10}".format("Benchmark Mode:", self.args.bench_mode))
        print("{:<40} {:<10}".format("Successful requests:", len(success_results)))
        print("{:<40} {:<10.2f}".format("Benchmark duration (s):", dur))
        print("{:<40} {:<10}".format("Total input tokens:", total_input))
        print("{:<40} {:<10}".format("Total generated tokens:", total_output))
        print("{:<40} {:<10.2f}".format("Request throughput (req/s):", len(success_results) / dur if dur > 0 else 0))
        print("{:<40} {:<10.2f}".format("Input token throughput (tok/s):", total_input / dur if dur > 0 else 0))
        print("{:<40} {:<10.2f}".format("Output token throughput (tok/s):", total_output / dur if dur > 0 else 0))
        print("{:<40} {:<10.2f}".format("Total token throughput (tok/s):", (total_input + total_output) / dur if dur > 0 else 0))
        concurrency = sum(latencies) / dur if dur > 0 else 0
        print("{:<40} {:<10.2f}".format("Concurrency:", concurrency))
        
        print("{s:{c}^{n}}".format(s="End-to-End Latency", n=50, c="-"))
        print("{:<40} {:<10.2f}".format("Mean E2E Latency (ms):", np.mean(latencies) * 1000 if latencies else 0))
        print("{:<40} {:<10.2f}".format("Median E2E Latency (ms):", np.median(latencies) * 1000 if latencies else 0))
        
        print("{s:{c}^{n}}".format(s="Time to First Token", n=50, c="-"))
        print("{:<40} {:<10.2f}".format("Mean TTFT (ms):", np.mean(ttfts) * 1000 if ttfts else 0))
        print("{:<40} {:<10.2f}".format("Median TTFT (ms):", np.median(ttfts) * 1000 if ttfts else 0))
        print("{:<40} {:<10.2f}".format("P99 TTFT (ms):", np.percentile(ttfts, 99) * 1000 if ttfts else 0))
        
        print("{s:{c}^{n}}".format(s="Time per Output Token (excl. 1st token)", n=50, c="-"))
        print("{:<40} {:<10.2f}".format("Mean TPOT (ms):", np.mean(tpots) * 1000 if tpots else 0))
        print("{:<40} {:<10.2f}".format("Median TPOT (ms):", np.median(tpots) * 1000 if tpots else 0))
        print("{:<40} {:<10.2f}".format("P99 TPOT (ms):", np.percentile(tpots, 99) * 1000 if tpots else 0))
        
        print("{s:{c}^{n}}".format(s="Inter-Token Latency", n=50, c="-"))
        print("{:<40} {:<10.2f}".format("Mean ITL (ms):", np.mean(tpots) * 1000 if tpots else 0))
        print("{:<40} {:<10.2f}".format("Median ITL (ms):", np.median(tpots) * 1000 if tpots else 0))
        print("{:<40} {:<10.2f}".format("P95 ITL (ms):", np.percentile(tpots, 95) * 1000 if tpots else 0))
        print("{:<40} {:<10.2f}".format("P99 ITL (ms):", np.percentile(tpots, 99) * 1000 if tpots else 0))
        print("{:<40} {:<10.2f}".format("Max ITL (ms):", np.max(tpots) * 1000 if tpots else 0))
        
        print("{s:{c}^{n}}".format(s="User Output Throughput (TPS/u)", n=50, c="-"))
        print("{:<40} {:<10.2f}".format("Mean TPS/u (tok/s):", np.mean(tps_us) if tps_us else 0.0))
        print("{:<40} {:<10.2f}".format("Median TPS/u (tok/s):", np.median(tps_us) if tps_us else 0.0))
        print("{:<40} {:<10.2f}".format("P99 TPS/u (tok/s):", np.percentile(tps_us, 99) if tps_us else 0.0))
        print("="*50)

def apply_sim_config(args):
    """
    Synchronize the capacity calculation closely with `launch_server.py` and `sglang_hook.py`.
    Reads HW config, calculates capacity, and configures num_sessions.
    """
    if args.sim_config_path:
        os.environ["HISIM_CONFIG_PATH"] = args.sim_config_path
    else:
        config_path = os.getenv("HISIM_CONFIG_PATH")
        if config_path and os.path.exists(config_path):
             args.sim_config_path = config_path
        else:
             print("Warning: no sim_config_path found, using ConfigManager defaults.")

    if not args.num_sessions:
        print("Calculating target `num_sessions` from Server SimulationArgs...")
        
        # Mock HF config for ModelInfo retrieval
        config_path = os.path.join(args.model_path, "config.json")
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                model_info_dict = json.load(f)
        else:
            print(f"Warning: config.json not found in {args.model_path}. Using empty mock config.")
            model_info_dict = {}
            
        model_info_dict["pretrained_model_name_or_path"] = args.model_path
        model_info_dict["trust_remote_code"] = True
        
        from sglang.srt.server_args import ServerArgs
        server_args = ServerArgs(model_path=args.model_path)
        
        model = ConfigManager.get_model_info(model_info_dict)
        hw = ConfigManager.get_accelerator_info()
        sched_config = ConfigManager.get_scheduler_config(
            server_args.__dict__,
            "sglang",
            model_info_dict
        )
        
        # Provide a safe fallback for abstract simulations where physical GPUs aren't present
        if sched_config.mem_fraction_static is None:
            sched_config.mem_fraction_static = 0.9
        
        hbm_max_tokens = estimate_kv_cache_pool_capacity(model, hw, sched_config)
        
        # Dram ratio
        dram_max_tokens = int(hbm_max_tokens * args.hicache_ratio)
        total_cache_tokens = hbm_max_tokens + dram_max_tokens
        
        # Formula: total_cache_tokens * 1.5 / context_len
        args.num_sessions = math.ceil((total_cache_tokens * 1.5) / args.initial_context_len_mean)
        
        print(f" -> Detected HBM Tokens: {hbm_max_tokens:,}")
        print(f" -> Detected DRAM Tokens ({args.hicache_ratio}x): {dram_max_tokens:,}")
        print(f" -> Total Capacity Limit: {total_cache_tokens:,}")
        print(f" -> Set `num_sessions` to {args.num_sessions} to safely guarantee L3 eviction.")
        

def main():
    parser = argparse.ArgumentParser(description="Online Virtual Client Benchmark for SGLang")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="SGLang server host")
    parser.add_argument("--port", type=str, default="30000", help="SGLang server port")
    parser.add_argument("--model-path", type=str, required=True, help="Path or name of the HF model")
    
    parser.add_argument("--bench-mode", type=str, default="normal", choices=["normal", "simulation"], help="Benchmark mode")
    
    # Server configuration sync
    parser.add_argument("--sim-config-path", type=str, default=None, help="Path to HISIM_CONFIG_PATH JSON file")
    parser.add_argument("--hicache-ratio", type=float, default=2.0, help="Ratio of DRAM cache size to HBM cache size")
    
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--num-sessions", type=int, default=None, help="Number of distinct sessions (calculated automatically if not provided)")
    parser.add_argument("--max-connections", type=int, default=1024, help="Maximum concurrent requests/connections for the client")
    
    parser.add_argument("--initial-context-len-mean", type=float, default=4096.0, help="Mean length of initial documents/contexts")
    parser.add_argument("--initial-context-len-std", type=float, default=128.0, help="Std dev of initial documents/contexts")
    parser.add_argument("--num-iters", type=int, default=4, help="Number of conversation rounds (queries) per session")
    parser.add_argument("--append-len-mean", type=float, default=64.0, help="Mean length of newly appended tokens per iteration")
    parser.add_argument("--append-len-std", type=float, default=16.0, help="Std dev of newly appended tokens")
    parser.add_argument("--output-len-mean", type=float, default=256.0, help="Mean length of generated output tokens per request")
    parser.add_argument("--output-len-std", type=float, default=32.0, help="Std dev of output tokens")
    
    parser.add_argument("--request-rate", type=float, default=10.0, help="Requests per second (RPS) constraint globally for all iterations. (0 for unlimited burst)")
    parser.add_argument("--user-think-time", type=float, default=0.0, help="Agentic think time between rounds (seconds)")
    
    # Management
    parser.add_argument("--save-trace-path", type=str, default=None, help="Optional: save the dynamically generated trace stream to highly-compatible JSONL format")
    parser.add_argument("--log-level", type=str, default="info", choices=["info", "debug"], help="Log level (info, debug)")
    
    args = parser.parse_args()

    print(f"Loading tokenizer from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    
    apply_sim_config(args)

    print("\nStarting Virtual Client Manager...")
    print(f" -> Sessions: {args.num_sessions}, Iters/Session: {args.num_iters}")
    print(f" -> RPS Constraint: {args.request_rate}, Think Time: {args.user_think_time}s")
    
    master_rng = np.random.default_rng(args.seed)
    manager = VirtualClientManager(args, tokenizer, master_rng)
    asyncio.run(manager.run_all())
    
    manager.print_benchmark_results()
    print("Benchmark complete!")

if __name__ == "__main__":
    main()
