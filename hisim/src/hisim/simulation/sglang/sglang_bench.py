from dataclasses import asdict
import asyncio
import json
import os
import time
from typing import Iterator, Optional
import numpy as np
import torch

from hisim.utils.logger import get_logger

import hisim.hook as hisim_hook
from hisim.simulation.sglang import sgl_kernel_hook
from hisim.simulation.sglang import sglang_hook
from hisim.simulation.base.runner import BaseBenchmarkRunner
from hisim.simulation.types import BenchmarkConfig
from hisim.dataset import (
    DatasetArgs,
    get_dataset,
    GenericRequest,
    BaseDataset,
)

if os.getenv("HISIM_SIMULATION_MODE") is None:
    os.environ["HISIM_SIMULATION_MODE"] = "OFFLINE"

# hook the sglang implementation
if os.getenv("HISIM_SIMULATION_MODE") or not torch.cuda.is_available():
    hisim_hook.install_module_hooks([sgl_kernel_hook.M_SGLangKernelLoadUtilHook])
hisim_hook.install_class_hooks(
    [
        sglang_hook.C_SchedulerHook,
        sglang_hook.C_ModelRunnerHook,
        sglang_hook.C_TokenizerManagerHook,
        sglang_hook.C_StorageBackendFactory,
        sglang_hook.C_HiCacheController,
        sglang_hook.C_HiRadixCacheHook,
    ]
)

HISIM_OUTPUT_DIR = os.getenv("HISIM_OUTPUT_DIR", "/tmp/hisim/simulation")
HISIM_METRICS_PATH = f"{HISIM_OUTPUT_DIR}/metrics.json"
os.environ["HISIM_OUTPUT_DIR"] = HISIM_OUTPUT_DIR

# The sglang must be imported after the hook installer
from sglang.srt.entrypoints.engine import Engine  # noqa
from sglang.srt.server_args import ServerArgs  # noqa
from transformers import AutoTokenizer  # noqa

from sglang.version import __version__ as sglang_version  # noqa
from hisim.simulation.sglang.version import COMPATIBLE_VERSIONS  # noqa


logger = get_logger("hisim")

_MINIMAL_REPLAY_MAX_TOTAL_TOKENS = 1024
_MINIMAL_REPLAY_CHUNKED_PREFILL_SIZE = 128


def _env_flag(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).lower() not in ("0", "false", "no", "off")


def _minimal_replay_enabled() -> bool:
    return _env_flag("HISIM_SGLANG_MINIMAL_PROTOTYPE", "1")


def _minimal_capacity_clamp_enabled() -> bool:
    return _env_flag("HISIM_SGLANG_MINIMAL_CAPACITY_CLAMP", "0")


def _replay_overlap_enabled() -> bool:
    return _env_flag("HISIM_SGLANG_REPLAY_ENABLE_OVERLAP", "0")


def _replay_overlap_configured() -> bool:
    return os.getenv("HISIM_SGLANG_REPLAY_ENABLE_OVERLAP") is not None


def _cuda_device_count() -> int:
    try:
        if torch.cuda.is_available():
            return int(torch.cuda.device_count())
    except Exception:
        pass
    return 0


def _runtime_snapshot() -> dict:
    snapshot = {
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "cpu_count": os.cpu_count(),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": _cuda_device_count(),
    }
    try:
        import resource

        snapshot["rss_kb"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:
        pass
    return snapshot


def _server_args_snapshot(server_args: ServerArgs) -> dict:
    fields = (
        "model_path",
        "served_model_name",
        "device",
        "load_format",
        "tp_size",
        "pp_size",
        "dp_size",
        "ep_size",
        "mem_fraction_static",
        "max_total_tokens",
        "chunked_prefill_size",
        "disable_cuda_graph",
        "disable_overlap_schedule",
        "skip_server_warmup",
        "tokenizer_worker_num",
        "page_size",
    )
    return {name: getattr(server_args, name, None) for name in fields}


def _append_engine_init_debug(phase: str, server_args: ServerArgs, **extra) -> None:
    try:
        os.makedirs(HISIM_OUTPUT_DIR, exist_ok=True)
        debug_path = os.path.join(HISIM_OUTPUT_DIR, "engine_init_debug.jsonl")
        payload = {
            "phase": phase,
            "ts": time.time(),
            "server_args": _server_args_snapshot(server_args),
            "runtime": _runtime_snapshot(),
            **extra,
        }
        with open(debug_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
    except Exception as exc:
        logger.warning("Failed to write engine init debug record: %s", exc)


class _EnvTraceReplayTimePredictor:
    def __init__(
        self, batches: list[dict], fallback_s: float, host_overhead_s: float = 0.0
    ) -> None:
        self.batches = batches
        self.fallback_s = fallback_s
        self.host_overhead_s = host_overhead_s
        self.index = 0

    def predict_infer_time(self, batch) -> float:
        request_info = batch.request_info() if hasattr(batch, "request_info") else []
        mode = (
            "DECODE"
            if (hasattr(batch, "is_decode") and batch.is_decode())
            else "EXTEND"
        )
        batch_size = len(request_info)

        def get_row_duration(row: dict) -> tuple[float, str]:
            if row.get("replay_duration_s") is not None:
                return float(row.get("replay_duration_s") or self.fallback_s), str(
                    row.get("replay_duration_source") or "replay_duration_s"
                )
            if row.get("duration_cuda_s") is not None:
                return float(
                    row.get("duration_cuda_s") or self.fallback_s
                ), "cuda_event"
            if row.get("duration_cuda_ms") is not None:
                return float(row.get("duration_cuda_ms") or 0.0) / 1000.0, "cuda_event"
            if row.get("duration_s") is not None:
                return float(row.get("duration_s") or self.fallback_s), "host_wall"
            return self.fallback_s, "fallback"

        matched_row = None
        # 1. Try sequential match first
        if self.index < len(self.batches):
            row = self.batches[self.index]
            expected = row.get("request_info") or []
            if sorted(expected) == sorted(request_info):
                matched_row = row
                self.index += 1

        # 2. Try exact shape lookup across all batches
        if matched_row is None:
            exact_matches = []
            for row in self.batches:
                expected = row.get("request_info") or []
                if sorted(expected) == sorted(request_info):
                    exact_matches.append(row)
            if exact_matches:
                exact_matches.sort(key=lambda r: get_row_duration(r)[0])
                matched_row = exact_matches[len(exact_matches) // 2]

        # 3. Fall back to mode + closest tokens/size lookup
        if matched_row is None:
            candidates = [r for r in self.batches if r.get("mode") == mode]
            if candidates:
                if mode == "EXTEND":
                    query_tokens = sum(item[0] for item in request_info)
                    min_dist = min(
                        abs(
                            sum(x[0] for x in (r.get("request_info") or []))
                            - query_tokens
                        )
                        for r in candidates
                    )
                    best_candidates = [
                        r
                        for r in candidates
                        if abs(
                            sum(x[0] for x in (r.get("request_info") or []))
                            - query_tokens
                        )
                        == min_dist
                    ]
                else:
                    min_dist = min(
                        abs(len(r.get("request_info") or []) - batch_size)
                        for r in candidates
                    )
                    best_candidates = [
                        r
                        for r in candidates
                        if abs(len(r.get("request_info") or []) - batch_size)
                        == min_dist
                    ]

                durations_with_rows = []
                for r in best_candidates:
                    dur_s, dur_src = get_row_duration(r)
                    durations_with_rows.append((dur_s, dur_src, r))
                durations_with_rows.sort(key=lambda item: item[0])
                median_item = durations_with_rows[len(durations_with_rows) // 2]
                matched_row = median_item[2]

        if matched_row is not None:
            duration_s, duration_source = get_row_duration(matched_row)
            expected_request_info = matched_row.get("request_info")
            row = matched_row
        else:
            row = {}
            duration_s = self.fallback_s
            duration_source = "fallback"
            expected_request_info = None

        if mode == "DECODE":
            duration_s += self.host_overhead_s
            if self.host_overhead_s > 0:
                duration_source = f"{duration_source}+host_overhead"

        _write_compare_event(
            "trace_replay_predictor_child",
            batch_index=self.index,
            duration_s=duration_s,
            duration_source=duration_source,
            host_duration_s=row.get("host_duration_s") if matched_row else None,
            duration_cuda_s=row.get("duration_cuda_s") if matched_row else None,
            request_info=request_info,
            expected_request_info=expected_request_info,
            matched=(
                expected_request_info is None
                or sorted(expected_request_info) == sorted(request_info)
            ),
        )
        return duration_s


def _write_compare_event(event: str, **payload) -> None:
    try:
        from hisim_sglang_compare import event_log

        event_log.configure(
            os.getenv("HISIM_SGLANG_CMP_OUT_DIR") or HISIM_OUTPUT_DIR,
            source=os.getenv("HISIM_SGLANG_CMP_SOURCE", "hisim_replay"),
        )
        event_log.write_event(event, phase="instant", **payload)
    except Exception:
        pass


def _install_trace_replay_predictor_from_env() -> None:
    path = os.getenv("HISIM_TRACE_REPLAY_BATCHES_PATH")
    if not path:
        return
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        batches = data.get("batches", data) if isinstance(data, dict) else data
        if not isinstance(batches, list):
            raise ValueError("trace replay batches payload is not a list")
        fallback_s = float(os.getenv("HISIM_TRACE_REPLAY_FALLBACK_S", "0.001"))
        host_overhead_s = float(os.getenv("HISIM_TRACE_REPLAY_HOST_OVERHEAD_S", "0.0"))
    except Exception as exc:
        logger.error(
            "Failed to load trace replay predictor batches from %s: %s",
            path,
            exc,
        )
        raise

    predictor = _EnvTraceReplayTimePredictor(
        batches=batches, fallback_s=fallback_s, host_overhead_s=host_overhead_s
    )
    from hisim.simulation.manager.config import ConfigManager

    ConfigManager.get_inference_time_predictor = classmethod(
        lambda cls, model, hw, sched_config: predictor
    )
    _write_compare_event(
        "hisim_predictor_child_patched",
        replay_batch_count=len(batches),
        fallback_s=fallback_s,
        host_overhead_s=host_overhead_s,
        batches_path=path,
    )


def _install_compare_allocator_trace_from_env() -> None:
    if os.getenv("HISIM_SGLANG_CMP_TRACE_ALLOCATORS", "1").lower() in (
        "0",
        "false",
        "no",
    ):
        return
    try:
        from hisim_sglang_compare.trace_replay_predictor import (
            patch_hisim_mock_allocators,
        )

        patch_hisim_mock_allocators()
        _write_compare_event("hisim_allocator_trace_child_patched")
    except Exception as exc:
        _write_compare_event(
            "hisim_allocator_trace_child_patch_failed", error=repr(exc)
        )


def _normalize_minimal_replay_args(server_args: ServerArgs) -> None:
    server_args.disable_cuda_graph = True
    if not _minimal_replay_enabled():
        return

    if _replay_overlap_configured():
        server_args.disable_overlap_schedule = not _replay_overlap_enabled()

    if getattr(server_args, "device", None) == "cpu":
        attention_backend = getattr(server_args, "attention_backend", None)
        if attention_backend != "torch_native":
            logger.warning(
                "Minimal CPU replay changes scheduler-shell attention_backend "
                "from %s to torch_native; predictor backend is unchanged.",
                attention_backend,
            )
            server_args.attention_backend = "torch_native"

    if getattr(server_args, "device", None) == "cuda":
        visible_gpus = _cuda_device_count()
        if visible_gpus and server_args.tp_size > visible_gpus:
            logger.warning(
                "Clamping replay tp_size from %s to visible CUDA device count %s.",
                server_args.tp_size,
                visible_gpus,
            )
            server_args.tp_size = visible_gpus

    if server_args.tp_size != 1:
        logger.warning(
            "Minimal replay mode reduces tp_size from %s to 1 for the scheduler shell.",
            server_args.tp_size,
        )
        server_args.tp_size = 1

    # The replay Engine is only a single-rank scheduler shell.  The requested
    # TP/EP/DP topology remains in HISIM_CONFIG_PATH for the time predictor;
    # keeping multi-rank values on this minimal Engine would create an invalid
    # SGLang topology after TP is reduced above.
    for field in ("ep_size", "dp_size"):
        value = int(getattr(server_args, field, 1) or 1)
        if value != 1:
            logger.warning(
                "Minimal replay mode reduces %s from %s to 1; predictor topology is unchanged.",
                field,
                value,
            )
            setattr(server_args, field, 1)
    if getattr(server_args, "moe_a2a_backend", "none") != "none":
        logger.warning(
            "Minimal replay mode disables moe_a2a_backend=%s on the scheduler shell; "
            "predictor topology is unchanged.",
            server_args.moe_a2a_backend,
        )
        server_args.moe_a2a_backend = "none"

    if not _minimal_capacity_clamp_enabled():
        logger.info(
            "Minimal replay mode preserves max_total_tokens=%s and chunked_prefill_size=%s. "
            "Set HISIM_SGLANG_MINIMAL_CAPACITY_CLAMP=1 to use the legacy 1024/128 clamps.",
            server_args.max_total_tokens,
            server_args.chunked_prefill_size,
        )
        return

    if (
        server_args.max_total_tokens is None
        or server_args.max_total_tokens > _MINIMAL_REPLAY_MAX_TOTAL_TOKENS
    ):
        logger.warning(
            "Minimal replay mode clamps max_total_tokens from %s to %s.",
            server_args.max_total_tokens,
            _MINIMAL_REPLAY_MAX_TOTAL_TOKENS,
        )
        server_args.max_total_tokens = _MINIMAL_REPLAY_MAX_TOTAL_TOKENS

    if (
        server_args.chunked_prefill_size is None
        or server_args.chunked_prefill_size > _MINIMAL_REPLAY_CHUNKED_PREFILL_SIZE
    ):
        logger.warning(
            "Minimal replay mode clamps chunked_prefill_size from %s to %s.",
            server_args.chunked_prefill_size,
            _MINIMAL_REPLAY_CHUNKED_PREFILL_SIZE,
        )
        server_args.chunked_prefill_size = _MINIMAL_REPLAY_CHUNKED_PREFILL_SIZE


def _run_hisim_scheduler_process(*args, **kwargs):
    _install_trace_replay_predictor_from_env()
    _install_compare_allocator_trace_from_env()

    from sglang.srt.managers.scheduler import run_scheduler_process

    return run_scheduler_process(*args, **kwargs)


if sglang_version not in COMPATIBLE_VERSIONS:
    logger.warning(
        f"Current SGLang version {sglang_version} is not in the compatible versions "
        f"{COMPATIBLE_VERSIONS}, so errors may occur."
    )


class SGLangBenchmarkRunner(BaseBenchmarkRunner):
    def __init__(self, server_args: ServerArgs):
        # disable some features which is not necessary for simulation.
        _normalize_minimal_replay_args(server_args)
        # server_args.__post_init__()  # recall `__post_init__` due to some args had been modified.
        self.server_args = server_args
        Engine.run_scheduler_process_func = staticmethod(_run_hisim_scheduler_process)
        _append_engine_init_debug("before_engine_init", self.server_args)
        logger.info(
            "Initializing SGLang Engine for hisim replay: %s",
            json.dumps(
                _server_args_snapshot(self.server_args),
                ensure_ascii=False,
                sort_keys=True,
            ),
        )
        self.engine = Engine(**asdict(server_args))
        _append_engine_init_debug("after_engine_init", self.server_args)

        self._tokenizer: AutoTokenizer = None

    def flush_cache(self):
        self.engine.flush_cache()

    def reset_storage_cache(self):
        self.engine.clear_hicache_storage()

    def get_request(
        self,
        dataset: BaseDataset,
        ignore_timestamp: bool = False,
        with_queue_start: bool = False,
        request_rate: float = float("inf"),
    ) -> Iterator[tuple[GenericRequest, dict]]:
        yield_delay = 0
        for req in dataset:
            if ignore_timestamp:
                created_time = yield_delay
                yield_delay += np.random.exponential(1.0 / request_rate)
            else:
                created_time = req.custom_params.get("created_time", 0)

            simulation_params = {
                "total_request": len(dataset),  # include the warmup requests.
                "created_time": created_time,
            }
            for key in ("shared_prefix_length", "shared_prefix_id"):
                if req.custom_params.get(key) is not None:
                    simulation_params[key] = req.custom_params[key]
            if req.custom_params.get("cpu_visible_time") is not None:
                simulation_params["cpu_visible_time"] = req.custom_params.get(
                    "cpu_visible_time"
                )
            if with_queue_start:
                simulation_params["queue_start"] = req.custom_params.get("queue_start")

            yield (req, simulation_params)

    async def async_benchmark(
        self,
        benchmark_config: BenchmarkConfig,
        dataset: Optional[BaseDataset] = None,
        dataset_args: Optional[DatasetArgs] = None,
    ):
        if (dataset is None) == (dataset_args is None):
            raise ValueError(
                "Exactly one of `dataset` or `dataset_args` must be provided."
            )

        if dataset is None and dataset_args is not None:
            if self._tokenizer is None:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.server_args.model_path
                )
            dataset = get_dataset(
                dataset_args,
                tokenizer=self._tokenizer,
            )

        await self.engine.tokenizer_manager.start_profile(profile_prefix="reset")

        if os.path.exists(HISIM_METRICS_PATH):
            with open(HISIM_METRICS_PATH, "w") as f:
                # clear data
                pass

        tasks = []
        logger.info(f"Created {len(dataset)} request tasks.")
        for req, simulation_params in self.get_request(
            dataset,
            ignore_timestamp=benchmark_config.ignore_request_timestamp,
            with_queue_start=benchmark_config.with_queue_start,
            request_rate=benchmark_config.request_rate,
        ):
            task = asyncio.create_task(
                self.engine.async_generate(
                    prompt=req.prompt,
                    input_ids=req.token_ids,
                    rid=getattr(req, "rid", None),
                    sampling_params={
                        "ignore_eos": True,
                        "max_new_tokens": req.output_length,
                        "custom_params": {
                            # (tmp) Transfer simulation arguments to the scheduler through the custom_params in sampling_params
                            "simulation": simulation_params
                        },
                    },
                )
            )
            tasks.append(task)

        _ = await asyncio.gather(*tasks)

        # dump result
        await self.engine.tokenizer_manager.start_profile()

        if os.path.exists(HISIM_METRICS_PATH):
            with open(HISIM_METRICS_PATH, "r") as f:
                metrics = json.loads(f.readline())
        else:
            logger.error(
                f"Failed to load metrics from serving backend. The metrics file should be loaded from {HISIM_METRICS_PATH}."
            )
            return None

        return metrics

    def benchmark(
        self,
        benchmark_config: BenchmarkConfig,
        dataset: Optional[BaseDataset] = None,
        dataset_args: Optional[DatasetArgs] = None,
    ):
        return self.engine.loop.run_until_complete(
            self.async_benchmark(benchmark_config, dataset, dataset_args)
        )

    def get_iteration_stats(self) -> list[dict]:
        data = []
        file_path = f"{HISIM_OUTPUT_DIR}/iteration.jsonl"
        if os.path.exists(file_path):
            with open(file_path) as f:
                line = f.readline()
                while line:
                    data.append(json.loads(line))
                    line = f.readline()
        else:
            logger.error(f"The iteration statistics data({file_path}) does not exist.")
        return data

    def get_request_stats(self) -> list[dict]:
        data = []
        file_path = f"{HISIM_OUTPUT_DIR}/request.jsonl"
        if os.path.exists(file_path):
            with open(file_path) as f:
                line = f.readline()
                while line:
                    data.append(json.loads(line))
                    line = f.readline()
        else:
            logger.error(f"The request statistics data({file_path}) does not exist.")
        return data

    def shutdown(self):
        logger.info("Attempting to shut down the SGLang backend engine.")
        return self.engine.shutdown()
