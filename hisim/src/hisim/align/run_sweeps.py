import os
import sys
import json
import time
import subprocess
import argparse
import shutil
import math
import hashlib
import socket
from pathlib import Path
import matplotlib.pyplot as plt

from aic_database_fingerprint import aic_database_sha256, aic_source_sha256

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
    "EP_SIZE": "1",
    "DP_SIZE": "1",
    "LOAD_FORMAT": "dummy",
    "MAX_TOTAL_TOKENS": "655360", ##先严格复现实机调度，后期验证 SGLang 默认行为，应不传 --max-total-tokens
    "MEM_FRACTION_STATIC": "0.8",
    "CHUNKED_PREFILL_SIZE": "8192",
    "REPLAY_OUTPUT_LENGTH_SOURCE": "requested",
    "ACTUAL_SGLANG_WARMUP_REQUESTS": "2",
    "ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP": "1",
    "ACTUAL_SGLANG_WARMUP_RID_PREFIX": "actual_warmup",
    "ACTUAL_SGLANG_TORCH_PROFILE": "1",
    "ACTUAL_SGLANG_TORCH_PROFILE_ACTIVITIES": "CPU,GPU",
    "ACTUAL_SGLANG_TORCH_PROFILE_PREFIX": "actual_profile",
    "ACTUAL_SGLANG_PROFILE_RID_PREFIX": "actual_profile_probe",
    "ACTUAL_SGLANG_CUDA_TIMING_MODE": "off",
    "ACTUAL_SGLANG_STREAM": "1",
    "HISIM_REPLAY_DURATION_SOURCE": "torch_profile_gpu_kernel_total",
    "AIC_HISIM_REPLAY": "1",
    "AIC_REPLAY_DURATION_SOURCE": "actual",
    "AIC_SIM_ACCELERATOR_NAME": "NVIDIA H100 PCIe",
    "AIC_DEVICE_NAME": "h100_pcie",
    "AIC_DATABASE_MODE": "HYBRID",
    "SGLANG_EP_DISPATCH_ALGORITHM": "fake",
    "SGLANG_DISABLE_SHARED_EXPERTS_FUSION": "1",
    "SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION": "0",
    "SGLANG_MOE_A2A_BACKEND": "none",
    "SGLANG_MOE_RUNNER_BACKEND": "auto",
    "AIC_WORKLOAD_DISTRIBUTION": "balanced",
    "AIC_STRICT_WORKLOAD_DISTRIBUTION": "0",
    "AIC_MOE_BACKEND": "",
    "SGLANG_ATTENTION_BACKEND": "",
    "SGLANG_KV_CACHE_DTYPE": "",
    "AIC_MODULE_KV_CACHE_DTYPE": "FP8",
    "SGLANG_ENABLE_JIT_DEEPGEMM": "1",
    "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM": "1",
    "SGLANG_RANDOM_SEED": "1",
    "REAL_CUDA_VISIBLE_DEVICES": "4",
    "CUDA_VISIBLE_DEVICES": "4",
    "SKIP_COLLECT": "1",
    "SKIP_REPLAY": "0",
    "SKIP_COMPARE": "0",
    "RAW_SGLANG_WARMUP_REQUESTS": "2",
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
    "ACC_REAL_WARMUP_REQUESTS": "2",
    "ACC_SIM_WARMUP_REQUESTS": "0",
    "ACC_BENCH_FLUSH_CACHE": "0",
    "BENCH_REQUEST_ID_PREFIX": "acc_bench",
    "BENCH_SEED": "1",
    "GSP_ORDER_POLICY": "round_robin",
    "GSP_CONTENT_SEED": "11",
    "GSP_ORDER_SEED": "11",
    "GSP_ARRIVAL_SEED": "11",
    "GSP_SESSION_PREFIX_PREWARM": "0",
    "GSP_SESSION_PREFIX_WARMUP_RID_PREFIX": "session_prefix_warmup",
    "GSP_SESSION_PREFIX_MIN_MEM_FRACTION_STATIC": "0.91",
    "GSP_SINGLE_BATCH_MAX_NUM_GROUPS": "24",
    "GSP_SINGLE_BATCH_MIN_INDEPENDENT_PREFIX_RATIO": "0.60",
    "GSP_RPS_NUM_PROMPTS": "96",
    "GSP_RPS_NUM_GROUPS": "16",
    "GSP_RPS_ACTIVE_REQUESTS": "64",
    "GENERATE_TOKEN_BASE": "1000",
    "WORKLOAD_TEXT_VALIDATION": "1",
    "WORKLOAD_TEXT_VALIDATION_MAX_ATTEMPTS": "8",
    "WORKLOAD_TOKEN_BASE_STEP": "1000",
    "WORKLOAD_CPU_TOKEN_PREFLIGHT": "1",
    "WORKLOAD_CONTENT_SEED_STEP": "1",
    "WORKLOAD_EXPECTED_SHAPE_SHA256": "",
    "WORKLOAD_TEXT_CANDIDATE_CACHE": "1",
    "WORKLOAD_TEXT_CANDIDATE_CACHE_DIR": "",
}


def expected_aic_workload_distribution(env: dict | None = None) -> str:
    """Return the configured AIC MoE workload distribution contract."""
    source = os.environ if env is None else env
    return str(
        source.get(
            "AIC_WORKLOAD_DISTRIBUTION",
            ENV_DEFAULTS["AIC_WORKLOAD_DISTRIBUTION"],
        )
    )


def expected_aic_strict_workload_distribution(env: dict | None = None) -> bool:
    """Return whether AIC MoE distribution fallback must be rejected."""
    source = os.environ if env is None else env
    return str(
        source.get(
            "AIC_STRICT_WORKLOAD_DISTRIBUTION",
            ENV_DEFAULTS["AIC_STRICT_WORKLOAD_DISTRIBUTION"],
        )
    ).strip().lower() in {"1", "true", "yes", "on"}

SCENARIOS = {
    "a": {"input_len": 32768, "output_len": 128, "prefix_len": 0, "name": "Long Input, Short Output (No Prefix)"},
    "b": {"input_len": 32768, "output_len": 128, "prefix_len": 29491, "name": "Long Input, Short Output (90% Prefix)"},
    "b_mixed": {
        "input_len": 32768,
        "output_len": 128,
        "prefix_len": 29491,
        "name": "Long Input, Short Output (90% Prefix, Multi-Group Mixed)",
        "workload_kind": "generated_shared_prefix",
    },
    "c": {"input_len": 512, "output_len": 128, "prefix_len": 0, "name": "Short Input, Short Output (No Prefix)"},
    "d": {"input_len": 512, "output_len": 1024, "prefix_len": 0, "name": "Short Input, Long Output (No Prefix)"}
}

RPS_CUDA_GRAPH_MAX_BS_OVERRIDE = 128
RPS_CUDA_GRAPH_C_HIGH_POINT = 16


def apply_scenario_env_overrides(scenarios: dict, environ: dict) -> None:
    fields = {
        "INPUT_LEN": "input_len",
        "OUTPUT_LEN": "output_len",
        "PREFIX_LEN": "prefix_len",
    }
    for scenario_key, scenario in scenarios.items():
        for suffix, field in fields.items():
            value = environ.get(f"SCENARIO_{scenario_key.upper()}_{suffix}")
            if value not in (None, ""):
                scenario[field] = int(value)
        if scenario["input_len"] <= 0 or scenario["output_len"] <= 0:
            raise ValueError(f"Scenario {scenario_key} input/output lengths must be positive")
        if not 0 <= scenario["prefix_len"] < scenario["input_len"]:
            raise ValueError(
                f"Scenario {scenario_key} prefix_len={scenario['prefix_len']} must be "
                f"in [0, input_len={scenario['input_len']})"
            )


apply_scenario_env_overrides(SCENARIOS, os.environ)


def is_generated_shared_prefix_scenario(scenario_key: str) -> bool:
    return SCENARIOS[scenario_key].get("workload_kind") == "generated_shared_prefix"


def gsp_session_group_uniqueness_failed(diagnostics: dict) -> bool:
    """Fail only when group uniqueness is an explicit workload contract."""
    return bool(diagnostics.get("session_group_uniqueness_required")) and (
        diagnostics.get("session_group_uniqueness_passed") is False
    )


def expected_round_robin_dispatch(manifest: dict) -> list[tuple[int, int]]:
    """Build the canonical dispatch order, including nonuniform group sizes."""
    num_groups = int(manifest.get("num_groups") or 0)
    prompts_per_group = int(manifest.get("prompts_per_group") or 0)
    manifest_group_sizes = manifest.get("group_sizes")
    if manifest_group_sizes is None:
        group_sizes = [prompts_per_group] * num_groups
    elif (
        isinstance(manifest_group_sizes, list)
        and len(manifest_group_sizes) == num_groups
    ):
        group_sizes = [int(size) for size in manifest_group_sizes]
    else:
        raise ValueError("manifest group_sizes does not match num_groups")
    if any(size <= 0 or size > prompts_per_group for size in group_sizes):
        raise ValueError("manifest group_sizes contains an invalid group size")
    return [
        (group_id, occurrence_id)
        for occurrence_id in range(prompts_per_group)
        for group_id, group_size in enumerate(group_sizes)
        if occurrence_id < group_size
    ]


def generated_shared_prefix_shape(
    scenario_key: str,
    method_key: str,
    point_val: int,
) -> tuple[int, int, int]:
    """Return (num_prompts, num_groups, prompts_per_group) for canonical GSP."""
    if not is_generated_shared_prefix_scenario(scenario_key):
        raise ValueError(f"Scenario {scenario_key!r} is not a generated shared-prefix workload")
    if method_key == "single_batch":
        num_prompts = int(point_val)
        if num_prompts <= 0:
            raise ValueError("single-batch point must be positive")
        max_groups = int(
            os.environ.get(
                "GSP_SINGLE_BATCH_MAX_NUM_GROUPS",
                ENV_DEFAULTS["GSP_SINGLE_BATCH_MAX_NUM_GROUPS"],
            )
        )
        min_independent_ratio = float(
            os.environ.get(
                "GSP_SINGLE_BATCH_MIN_INDEPENDENT_PREFIX_RATIO",
                ENV_DEFAULTS[
                    "GSP_SINGLE_BATCH_MIN_INDEPENDENT_PREFIX_RATIO"
                ],
            )
        )
        if max_groups <= 0:
            raise ValueError("GSP_SINGLE_BATCH_MAX_NUM_GROUPS must be positive")
        if not 0 < min_independent_ratio <= 1:
            raise ValueError(
                "GSP_SINGLE_BATCH_MIN_INDEPENDENT_PREFIX_RATIO must be in (0, 1]"
            )
        num_groups = min(num_prompts, max_groups)
        if num_groups / num_prompts < min_independent_ratio:
            raise ValueError(
                "single-batch independent prefix ratio is below the configured "
                f"minimum: {num_groups}/{num_prompts} < {min_independent_ratio}"
            )
        return num_prompts, num_groups, math.ceil(num_prompts / num_groups)
    if method_key == "rps":
        num_prompts = int(
            os.environ.get(
                "GSP_RPS_NUM_PROMPTS", ENV_DEFAULTS["GSP_RPS_NUM_PROMPTS"]
            )
        )
        num_groups = int(
            os.environ.get(
                "GSP_RPS_NUM_GROUPS", ENV_DEFAULTS["GSP_RPS_NUM_GROUPS"]
            )
        )
        if num_prompts <= 0 or num_groups <= 0:
            raise ValueError("RPS generated-prefix prompt/group counts must be positive")
        if num_groups > num_prompts:
            raise ValueError("GSP_RPS_NUM_GROUPS must not exceed GSP_RPS_NUM_PROMPTS")
        return num_prompts, num_groups, math.ceil(num_prompts / num_groups)
    raise ValueError(f"Unsupported method for generated shared-prefix workload: {method_key}")


def workload_manifest_path(workload_path: Path) -> Path:
    return workload_path.with_suffix(".manifest.json")


def workload_sha256(workload_path: Path) -> str | None:
    manifest = _load_json_file(workload_manifest_path(workload_path))
    value = (manifest or {}).get("workload_sha256")
    if not value or not workload_path.is_file():
        return None
    digest = hashlib.sha256(workload_path.read_bytes()).hexdigest()
    return digest if digest == str(value) else None


def workload_manifest_matches_env(workload_path: Path, env: dict | None) -> bool:
    if env is None:
        return True
    manifest = _load_json_file(workload_manifest_path(workload_path)) or {}
    expected = {
        "order_policy": env.get("GSP_ORDER_POLICY"),
        "num_groups": env.get("GSP_NUM_GROUPS"),
        "prompts_per_group": env.get("GSP_PROMPTS_PER_GROUP"),
        "content_seed": env.get("GSP_CONTENT_SEED"),
        "order_seed": env.get("GSP_ORDER_SEED"),
        "arrival_seed": env.get("GSP_ARRIVAL_SEED"),
        "input_length": env.get("GENERATE_INPUT_LEN"),
        "output_length": env.get("GENERATE_OUTPUT_LEN"),
        "shared_prefix_length": env.get("GENERATE_SHARED_PREFIX_LEN"),
        "session_prefix_prewarm": env.get("GSP_SESSION_PREFIX_PREWARM"),
    }
    for key, expected_value in expected.items():
        if expected_value not in (None, "") and str(manifest.get(key)) != str(
            expected_value
        ):
            if key != "session_prefix_prewarm" or bool(
                manifest.get(key)
            ) != (str(expected_value).lower() not in {"0", "false", "no", "off"}):
                return False
    request_rate = str(env.get("REQUEST_RATE", "") or "").lower()
    if request_rate:
        manifest_rate = str(manifest.get("request_rate", "")).lower()
        if request_rate == "inf":
            if manifest_rate != "inf":
                return False
        elif not math.isclose(float(manifest_rate), float(request_rate)):
            return False
    return True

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


def build_runtime_env(environ: dict | None = None) -> dict:
    """Resolve sweep defaults while keeping model shape overrides coherent."""
    overrides = os.environ if environ is None else environ
    env = dict(ENV_DEFAULTS)
    env.update(overrides)
    if "MODEL_DIR" not in overrides and (
        "NUM_LAYERS" in overrides or "MAX_POSITION_EMBEDDINGS" in overrides
    ):
        model_name = Path(env["MODEL_SRC"]).name
        env["MODEL_DIR"] = str(
            Path(env["MODEL_CACHE_ROOT"])
            / (
                f"{model_name}_layers{env['NUM_LAYERS']}_"
                f"maxpos{env['MAX_POSITION_EMBEDDINGS']}"
            )
        )
    return env

METRIC_KEYS = ["mean_ttft_ms", "mean_tpot_ms", "mean_itl_ms", "mean_e2e_latency_ms", "input_throughput"]
METRIC_LABELS = {
    "mean_ttft_ms": "Mean TTFT (ms)",
    "mean_tpot_ms": "Mean TPOT (ms)",
    "mean_itl_ms": "Mean ITL (ms)",
    "mean_e2e_latency_ms": "Mean E2E (ms)",
    "input_throughput": "Input Throughput (tok/s)"
}

POINT_WORKLOAD_CONTENT_OVERRIDES: dict[str, dict[str, str]] = {}
WORKLOAD_TEXT_RETRY_EXIT_CODE = 86
WORKLOAD_TEXT_STATE_FILENAME = "workload_text_validation.json"
WORKLOAD_TEXT_GUARD_POLICY = "first_token_strict.v1"
WORKLOAD_SHAPE_SHA256_SCHEMA = "hisim_workload_shape_sha256.v1"
EXECUTION_PHASES = ("all", "gpu", "cpu")
WORKLOAD_TEXT_CANDIDATE_CACHE_SCHEMA = "hisim_workload_text_candidate_cache.v1"
WORKLOAD_TEXT_REQUEST_CACHE_SCHEMA = "hisim_workload_text_request_cache.v1"
WORKLOAD_TEXT_REQUEST_CACHE_USAGE_SCHEMA = "hisim_workload_text_request_cache_usage.v1"
LEGACY_WORKLOAD_TEXT_CANDIDATE_FINGERPRINT_SCHEMA = (
    "hisim_workload_text_candidate_fingerprint.v1"
)
WORKLOAD_TEXT_CANDIDATE_FINGERPRINT_SCHEMA = (
    "hisim_workload_text_candidate_fingerprint.v2"
)
_WORKLOAD_TEXT_FILE_SHA_CACHE: dict[tuple[str, int, int], str] = {}


def _truthy(value: object) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def apply_execution_phase_contract(
    execution_phase: str,
    environ: dict,
) -> None:
    """Make CPU processing fail closed against physical SGLang collection."""
    if execution_phase not in EXECUTION_PHASES:
        raise ValueError(
            f"execution phase must be one of {EXECUTION_PHASES}; "
            f"got {execution_phase!r}"
        )
    if execution_phase != "cpu":
        return

    incompatible_controls = (
        "FORCE_RECOLLECT",
        "FORCE_RAW_LEAD",
        "ACC_BENCH_FORCE_RAW",
    )
    enabled = [name for name in incompatible_controls if _truthy(environ.get(name))]
    if enabled:
        raise ValueError(
            "CPU execution phase cannot enable physical collection controls: "
            + ", ".join(enabled)
        )

    environ["SKIP_COLLECT"] = "1"
    environ["SKIP_RAW_SGLANG_COLLECT"] = "1"
    environ["ACC_BENCH_REUSE_RAW"] = "1"
    environ["ACC_BENCH_FORCE_RAW"] = "0"
    environ["FORCE_RECOLLECT"] = "0"
    environ["FORCE_RAW_LEAD"] = "0"
    environ["SGLANG_USE_CPU_ENGINE"] = "1"
    environ.pop("SGLANG_CPU_OMP_THREADS_BIND", None)


def workload_text_validation_applicable(
    env: dict, *, phase: str | None = None
) -> bool:
    stream_name = "RAW_SGLANG_STREAM" if phase == "raw" else "ACTUAL_SGLANG_STREAM"
    return _truthy(env.get("WORKLOAD_TEXT_VALIDATION", "1")) and str(
        env.get("WORKLOAD_MODE", "")
    ) in {"bench", "bench_serving"} and _truthy(env.get(stream_name, "1"))


def workload_content_parameter(env: dict) -> str:
    if str(env.get("CANONICAL_WORKLOAD_PATH", "") or "").strip():
        return "GSP_CONTENT_SEED"
    return "GENERATE_TOKEN_BASE"


def workload_text_state_path(run_root: Path) -> Path:
    return run_root / WORKLOAD_TEXT_STATE_FILENAME


def workload_text_candidate_cache_enabled(env: dict) -> bool:
    return _truthy(env.get("WORKLOAD_TEXT_CANDIDATE_CACHE", "1"))


def workload_text_candidate_cache_dir(env: dict) -> Path:
    configured = str(env.get("WORKLOAD_TEXT_CANDIDATE_CACHE_DIR", "") or "").strip()
    if configured:
        return Path(configured).expanduser()
    xdg_cache_home = str(env.get("XDG_CACHE_HOME", "") or "").strip()
    cache_home = Path(xdg_cache_home).expanduser() if xdg_cache_home else Path.home() / ".cache"
    return cache_home / "hisim" / "workload_text_candidates" / "v1"


def _stable_file_sha256(path: Path) -> str | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    key = (str(path.resolve()), int(stat.st_mtime_ns), int(stat.st_size))
    cached = _WORKLOAD_TEXT_FILE_SHA_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None
    _WORKLOAD_TEXT_FILE_SHA_CACHE[key] = digest
    return digest


def _git_head_revision(root: Path) -> str | None:
    git_dir = root / ".git"
    if git_dir.is_file():
        try:
            marker = git_dir.read_text(encoding="utf-8").strip()
        except OSError:
            return None
        if not marker.startswith("gitdir:"):
            return None
        git_dir = (root / marker.split(":", 1)[1].strip()).resolve()
    if not git_dir.is_dir():
        return None
    try:
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not head.startswith("ref:"):
        return head or None
    ref_name = head.split(":", 1)[1].strip()
    ref_path = git_dir / ref_name
    try:
        return ref_path.read_text(encoding="utf-8").strip() or None
    except OSError:
        pass
    try:
        packed_refs = (git_dir / "packed-refs").read_text(encoding="utf-8")
    except OSError:
        return None
    for line in packed_refs.splitlines():
        if not line or line.startswith(("#", "^")):
            continue
        revision, _, packed_ref_name = line.partition(" ")
        if packed_ref_name == ref_name:
            return revision or None
    return None


def _path_file_fingerprints(root: Path, relative_paths: tuple[str, ...]) -> dict:
    return {
        relative_path: _stable_file_sha256(root / relative_path)
        for relative_path in relative_paths
    }


def workload_text_candidate_fingerprint_payload(_run_root: Path, env: dict) -> dict:
    model_dir = Path(str(env.get("MODEL_DIR", ""))).expanduser()
    sglang_root = Path(str(env.get("SGLANG_ROOT", ""))).expanduser()
    workload_fields = (
        "WORKLOAD_MODE",
        "GENERATE_INPUT_LEN",
        "GENERATE_OUTPUT_LEN",
        "GENERATE_SHARED_PREFIX_LEN",
        "BENCH_REQUEST_ID_PREFIX",
        "BENCH_SEED",
        "RANDOM_RANGE_RATIO",
        "GSP_ORDER_POLICY",
        "GSP_NUM_GROUPS",
        "GSP_PROMPTS_PER_GROUP",
        "GSP_ORDER_SEED",
        "GSP_ARRIVAL_SEED",
        "GSP_SESSION_PREFIX_PREWARM",
    )
    runtime_fields = (
        "NUM_LAYERS",
        "MAX_POSITION_EMBEDDINGS",
        "TP_SIZE",
        "EP_SIZE",
        "DP_SIZE",
        "LOAD_FORMAT",
        "DISABLE_OVERLAP_SCHEDULE",
        "DISABLE_CUDA_GRAPH",
        "CUDA_GRAPH_MAX_BS",
        "CHUNKED_PREFILL_SIZE",
        "MAX_TOTAL_TOKENS",
        "MEM_FRACTION_STATIC",
        "SGLANG_ATTENTION_BACKEND",
        "SGLANG_KV_CACHE_DTYPE",
        "SGLANG_EP_DISPATCH_ALGORITHM",
        "SGLANG_DISABLE_SHARED_EXPERTS_FUSION",
        "SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION",
        "SGLANG_MOE_A2A_BACKEND",
        "SGLANG_MOE_RUNNER_BACKEND",
        "SGLANG_ENABLE_JIT_DEEPGEMM",
        "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM",
        "SGLANG_RANDOM_SEED",
    )
    return {
        "schema": WORKLOAD_TEXT_CANDIDATE_FINGERPRINT_SCHEMA,
        "guard_policy": WORKLOAD_TEXT_GUARD_POLICY,
        "content_parameter": workload_content_parameter(env),
        "workload": {field: str(env.get(field, "")) for field in workload_fields},
        "runtime": {field: str(env.get(field, "")) for field in runtime_fields},
        "model": {
            "path": str(model_dir.resolve()),
            "files": _path_file_fingerprints(
                model_dir,
                (
                    "config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "special_tokens_map.json",
                    "generation_config.json",
                ),
            ),
        },
        "sglang": {
            "path": str(sglang_root.resolve()),
            "revision": _git_head_revision(sglang_root),
            "files": _path_file_fingerprints(
                sglang_root,
                (
                    "python/sglang/version.py",
                    "python/sglang/srt/managers/detokenizer_manager.py",
                    "python/sglang/srt/managers/tokenizer_manager.py",
                    "python/sglang/srt/sampling/sampling_params.py",
                ),
            ),
        },
    }


def workload_text_candidate_fingerprint(run_root: Path, env: dict) -> tuple[str, dict]:
    payload = workload_text_candidate_fingerprint_payload(run_root, env)
    serialized = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest(), payload


def workload_text_candidate_cache_path(run_root: Path, env: dict) -> Path:
    fingerprint, _ = workload_text_candidate_fingerprint(run_root, env)
    return workload_text_candidate_cache_dir(env) / f"{fingerprint}.json"


def workload_text_request_cache_path(run_root: Path, env: dict) -> Path:
    """Return the input-shape scoped cache for individually safe requests.

    The cache deliberately shares the candidate fingerprint (which excludes
    point/rate/request-count) but stores rows by RID.  A point can therefore
    reuse only the request indices that have already passed a real guard; it
    never reuses a whole point's guard or shape hash.
    """
    fingerprint, _ = workload_text_candidate_fingerprint(run_root, env)
    return workload_text_candidate_cache_dir(env) / f"{fingerprint}.requests.json"


def _request_cache_usage_path(run_root: Path) -> Path:
    return run_root / "workload_text_request_cache_usage.json"


def _request_cache_eligible(env: dict) -> bool:
    # Shared-prefix rows must keep one common prefix.  Until the canonical
    # GSP materializer has equivalent per-request suffix merging, fail closed
    # for those workloads and only reuse legacy no-prefix rows.
    return (
        workload_content_parameter(env) == "GENERATE_TOKEN_BASE"
        and not str(env.get("CANONICAL_WORKLOAD_PATH", "") or "").strip()
        and int(env.get("GENERATE_SHARED_PREFIX_LEN", "0") or 0) == 0
    )


def _load_workload_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows: list[dict] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if isinstance(row, dict):
                    rows.append(row)
    except (OSError, ValueError, json.JSONDecodeError):
        return []
    return rows


def _request_cache_compatible(cache: dict, env: dict) -> bool:
    return (
        cache.get("schema") == WORKLOAD_TEXT_REQUEST_CACHE_SCHEMA
        and int(cache.get("input_length", -1))
        == int(env.get("GENERATE_INPUT_LEN", -2))
        and int(cache.get("output_length", -1))
        == int(env.get("GENERATE_OUTPUT_LEN", -2))
        and int(cache.get("shared_prefix_length", -1))
        == int(env.get("GENERATE_SHARED_PREFIX_LEN", -2))
    )


def _merge_request_cache_from_guard(
    run_root: Path, env: dict, guard: dict, *, cache_path: Path | None = None
) -> dict | None:
    """Persist rows whose token-one payload was valid in the latest guard.

    Failed rows are removed so a transiently unsafe cached row cannot poison
    later candidates.  This function stores only input rows, never output text,
    timings, expert routing, or a passed whole-workload guard.
    """
    if not _request_cache_eligible(env):
        return None
    validation = guard.get("stream_text_validation") or {}
    if guard.get("infrastructure_reasons"):
        return None
    dataset_path = Path(str(guard.get("dataset_path") or env.get("BENCH_DATASET_PATH", "")))
    rows = _load_workload_rows(dataset_path)
    if not rows:
        return None
    path = cache_path or workload_text_request_cache_path(run_root, env)
    cache = _load_json_file(path) or {}
    if not _request_cache_compatible(cache, env):
        cache = {
            "schema": WORKLOAD_TEXT_REQUEST_CACHE_SCHEMA,
            "input_length": int(env.get("GENERATE_INPUT_LEN", "0") or 0),
            "output_length": int(env.get("GENERATE_OUTPUT_LEN", "0") or 0),
            "shared_prefix_length": int(env.get("GENERATE_SHARED_PREFIX_LEN", "0") or 0),
            "rows": {},
        }
    cached_rows = {
        str(key): dict(value)
        for key, value in (cache.get("rows") or {}).items()
        if isinstance(value, dict)
    }
    invalid_rids = {
        str(rid)
        for rid in (
            validation.get("invalid_rids")
            or validation.get("failed_request_rids")
            or []
        )
    }
    for rid in invalid_rids:
        cached_rows.pop(rid, None)
    for row in rows:
        rid = str(row.get("rid", ""))
        input_ids = row.get("input_ids")
        if not rid or rid in invalid_rids or not isinstance(input_ids, list):
            continue
        if len(input_ids) != int(row.get("input_length", -1)):
            continue
        cached_rows[rid] = {
            "input_ids": [int(token_id) for token_id in input_ids],
            "input_length": int(row.get("input_length", 0)),
            "final_prefix_cache_len": int(row.get("final_prefix_cache_len", 0) or 0),
            "source_content_value": str(guard.get("content_value", "")),
        }
    cache["rows"] = cached_rows
    cache["updated_at_unix"] = time.time()
    _atomic_write_json(path, cache)
    return {
        "schema": WORKLOAD_TEXT_REQUEST_CACHE_USAGE_SCHEMA,
        "cache_path": str(path),
        "cached_request_count": len(cached_rows),
        "invalid_rids": sorted(invalid_rids),
    }


def _bootstrap_workload_text_request_cache(run_root: Path, env: dict) -> None:
    """Migrate safe request rows from already completed sibling points."""
    if not _request_cache_eligible(env):
        return
    path = workload_text_request_cache_path(run_root, env)
    if path.is_file():
        return
    input_len = int(env.get("GENERATE_INPUT_LEN", "0") or 0)
    output_len = int(env.get("GENERATE_OUTPUT_LEN", "0") or 0)
    for sibling in sorted(COMPARE_ROOT.glob("sweep_*")):
        if sibling == run_root:
            continue
        for phase in ("actual", "raw"):
            guard = _load_json_file(workload_text_guard_path(sibling, phase))
            if not guard or not guard.get("passed"):
                continue
            if not guard.get("stream_text_validation", {}).get("applicable", True):
                continue
            source_env = dict(env)
            source_env["BENCH_DATASET_PATH"] = str(sibling / "bench_serving_dataset.jsonl")
            source_env["GENERATE_INPUT_LEN"] = str(input_len)
            source_env["GENERATE_OUTPUT_LEN"] = str(output_len)
            source_env["GENERATE_SHARED_PREFIX_LEN"] = "0"
            merged = _merge_request_cache_from_guard(
                sibling, source_env, guard, cache_path=path
            )
            if merged and merged.get("cached_request_count", 0):
                return


def _normalized_legacy_workload_text_fingerprint_payload(
    payload: dict,
) -> dict | None:
    if payload.get("schema") != LEGACY_WORKLOAD_TEXT_CANDIDATE_FINGERPRINT_SCHEMA:
        return None
    normalized = dict(payload)
    normalized["schema"] = WORKLOAD_TEXT_CANDIDATE_FINGERPRINT_SCHEMA
    normalized.pop("point", None)
    workload = dict(normalized.get("workload") or {})
    workload.pop("REQUEST_RATE", None)
    workload.pop("NUM_PROMPTS", None)
    normalized["workload"] = workload
    return normalized


def _workload_text_candidate_cache_rank(candidate: dict) -> tuple[bool, bool, float]:
    return (
        bool(candidate.get("actual_passed")),
        bool(candidate.get("raw_passed")),
        float(candidate.get("updated_at_unix") or 0.0),
    )


def _migrate_legacy_workload_text_candidate_cache(
    run_root: Path, env: dict, *, fingerprint: str, payload: dict
) -> dict | None:
    cache_dir = workload_text_candidate_cache_dir(env)
    if not cache_dir.is_dir():
        return None

    merged_candidates: dict[tuple[str, str], dict] = {}
    source_fingerprints = []
    for legacy_path in sorted(cache_dir.glob("*.json")):
        legacy_cache = _load_json_file(legacy_path)
        if (
            not legacy_cache
            or legacy_cache.get("schema") != WORKLOAD_TEXT_CANDIDATE_CACHE_SCHEMA
            or _normalized_legacy_workload_text_fingerprint_payload(
                legacy_cache.get("fingerprint_payload") or {}
            )
            != payload
        ):
            continue
        source_fingerprints.append(str(legacy_cache.get("fingerprint") or ""))
        for candidate in legacy_cache.get("candidates") or []:
            if (
                not isinstance(candidate, dict)
                or candidate.get("content_parameter") in (None, "")
                or candidate.get("content_value") in (None, "")
                or not (candidate.get("raw_passed") or candidate.get("actual_passed"))
            ):
                continue
            key = (
                str(candidate["content_parameter"]),
                str(candidate["content_value"]),
            )
            previous = merged_candidates.get(key)
            if previous is None:
                merged_candidates[key] = dict(candidate)
                continue
            preferred = max(
                (previous, candidate), key=_workload_text_candidate_cache_rank
            )
            merged = dict(preferred)
            for phase in ("raw", "actual"):
                merged[f"{phase}_passed"] = bool(
                    previous.get(f"{phase}_passed")
                    or candidate.get(f"{phase}_passed")
                )
                passed_times = [
                    float(item.get(f"{phase}_passed_at_unix") or 0.0)
                    for item in (previous, candidate)
                ]
                if max(passed_times):
                    merged[f"{phase}_passed_at_unix"] = max(passed_times)
            merged["updated_at_unix"] = max(
                float(previous.get("updated_at_unix") or 0.0),
                float(candidate.get("updated_at_unix") or 0.0),
            )
            merged_candidates[key] = merged

    if not merged_candidates:
        return None

    cache = {
        "schema": WORKLOAD_TEXT_CANDIDATE_CACHE_SCHEMA,
        "fingerprint": fingerprint,
        "fingerprint_payload": payload,
        "candidates": list(merged_candidates.values()),
        "migrated_from_fingerprints": sorted(set(source_fingerprints)),
        "updated_at_unix": time.time(),
    }
    cache_path = cache_dir / f"{fingerprint}.json"
    _atomic_write_json(cache_path, cache)
    print(
        f"[sweeps] Migrated {len(source_fingerprints)} point-scoped stream-text "
        f"candidate caches into input-shape fingerprint {fingerprint[:12]} "
        f"for {run_root.name}."
    )
    return cache


def _load_workload_text_candidate_cache(run_root: Path, env: dict) -> dict | None:
    if not workload_text_candidate_cache_enabled(env):
        return None
    fingerprint, payload = workload_text_candidate_fingerprint(run_root, env)
    cache = _load_json_file(
        workload_text_candidate_cache_dir(env) / f"{fingerprint}.json"
    )
    if (
        cache
        and cache.get("schema") == WORKLOAD_TEXT_CANDIDATE_CACHE_SCHEMA
        and cache.get("fingerprint") == fingerprint
        and cache.get("fingerprint_payload") == payload
    ):
        return cache
    return _migrate_legacy_workload_text_candidate_cache(
        run_root, env, fingerprint=fingerprint, payload=payload
    )


def _select_cached_workload_text_candidate(
    run_root: Path, env: dict
) -> dict | None:
    cache = _load_workload_text_candidate_cache(run_root, env)
    if not cache:
        return None
    parameter = workload_content_parameter(env)
    candidates = [
        candidate
        for candidate in cache.get("candidates") or []
        if isinstance(candidate, dict)
        and candidate.get("content_parameter") == parameter
        and candidate.get("content_value") not in (None, "")
        and (candidate.get("raw_passed") or candidate.get("actual_passed"))
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=_workload_text_candidate_cache_rank,
    )


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp"
    )
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _update_workload_text_candidate_cache(
    run_root: Path, env: dict, *, phase: str, guard: dict
) -> None:
    if not workload_text_candidate_cache_enabled(env) or not guard.get("passed"):
        return
    if guard.get("request_cache_reused") or guard.get("content_mode") == "mixed_request_cache":
        # A mixed candidate contains input rows from multiple seeds.  It is
        # valid only after this point's raw/actual guard and must not be
        # advertised as a reusable whole-workload seed to another point.
        return
    parameter = workload_content_parameter(env)
    content_value = str(env.get(parameter, ""))
    if (
        guard.get("phase") != phase
        or guard.get("content_parameter") != parameter
        or str(guard.get("content_value")) != content_value
        or int(guard.get("expected_request_count") or -1)
        != int(env.get("NUM_PROMPTS", "0"))
        or not guard.get("dataset_sha256")
        or not guard.get("shape_sha256")
    ):
        return
    fingerprint, payload = workload_text_candidate_fingerprint(run_root, env)
    cache_path = workload_text_candidate_cache_dir(env) / f"{fingerprint}.json"
    cache = _load_json_file(cache_path) or {}
    if (
        cache.get("schema") != WORKLOAD_TEXT_CANDIDATE_CACHE_SCHEMA
        or cache.get("fingerprint") != fingerprint
        or cache.get("fingerprint_payload") != payload
    ):
        cache = {
            "schema": WORKLOAD_TEXT_CANDIDATE_CACHE_SCHEMA,
            "fingerprint": fingerprint,
            "fingerprint_payload": payload,
            "candidates": [],
        }
    candidates = [
        dict(candidate)
        for candidate in cache.get("candidates") or []
        if isinstance(candidate, dict)
    ]
    candidate = next(
        (
            item
            for item in candidates
            if item.get("content_parameter") == parameter
            and str(item.get("content_value")) == content_value
        ),
        None,
    )
    if candidate is None:
        candidate = {
            "content_parameter": parameter,
            "content_value": content_value,
            "raw_passed": False,
            "actual_passed": False,
        }
        candidates.append(candidate)
    candidate[f"{phase}_passed"] = True
    candidate[f"{phase}_passed_at_unix"] = time.time()
    candidate["dataset_sha256"] = guard.get("dataset_sha256")
    candidate["shape_sha256"] = guard.get("shape_sha256")
    candidate["shape_sha256_schema"] = guard.get("shape_sha256_schema")
    candidate["warning_reasons"] = list(guard.get("warning_reasons") or [])
    candidate["source_point"] = run_root.name
    candidate["updated_at_unix"] = time.time()
    cache["candidates"] = candidates
    cache["updated_at_unix"] = time.time()
    _atomic_write_json(cache_path, cache)


def _matching_workload_text_state(run_root: Path, env: dict) -> dict | None:
    state = _load_json_file(workload_text_state_path(run_root))
    if not state or state.get("schema") != "hisim_workload_text_validation.v1":
        return None
    parameter = workload_content_parameter(env)
    base_value = str(
        env.get("WORKLOAD_CONTENT_BASE_VALUE", env.get(parameter, ""))
    )
    if (
        state.get("content_parameter") != parameter
        or str(state.get("base_content_value")) != base_value
    ):
        return None
    if state.get("shape_sha256_schema") != WORKLOAD_SHAPE_SHA256_SCHEMA:
        state = dict(state)
        state["expected_shape_sha256"] = ""
        state["shape_sha256_schema"] = WORKLOAD_SHAPE_SHA256_SCHEMA
    return state


def _write_workload_text_state(run_root: Path, state: dict) -> None:
    run_root.mkdir(parents=True, exist_ok=True)
    workload_text_state_path(run_root).write_text(
        json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _set_point_workload_content_override(
    run_root: Path,
    env: dict,
    *,
    content_value: str,
    expected_shape_sha256: str = "",
    candidate_source: str = "",
    candidate_cache_fingerprint: str = "",
) -> None:
    parameter = workload_content_parameter(env)
    POINT_WORKLOAD_CONTENT_OVERRIDES[str(run_root)] = {
        "content_parameter": parameter,
        "content_value": str(content_value),
        "base_content_value": str(
            env.get("WORKLOAD_CONTENT_BASE_VALUE", env.get(parameter, ""))
        ),
        "expected_shape_sha256": str(expected_shape_sha256 or ""),
        "candidate_source": str(candidate_source or "point_override"),
        "candidate_cache_fingerprint": str(candidate_cache_fingerprint or ""),
    }


def apply_point_workload_content_override(run_root: Path, env: dict) -> None:
    parameter = workload_content_parameter(env)
    base_value = str(env.get(parameter, ""))
    env["WORKLOAD_CONTENT_PARAMETER"] = parameter
    env["WORKLOAD_CONTENT_BASE_VALUE"] = base_value

    override = POINT_WORKLOAD_CONTENT_OVERRIDES.get(str(run_root))
    if override and (
        override.get("content_parameter") != parameter
        or str(override.get("base_content_value")) != base_value
    ):
        POINT_WORKLOAD_CONTENT_OVERRIDES.pop(str(run_root), None)
        override = None

    if override is None:
        state = _matching_workload_text_state(run_root, env)
        if state:
            content_value = state.get("current_content_value") or state.get(
                "selected_content_value"
            )
            if content_value not in (None, ""):
                override = {
                    "content_parameter": parameter,
                    "content_value": str(content_value),
                    "base_content_value": base_value,
                    "expected_shape_sha256": str(
                        state.get("expected_shape_sha256") or ""
                    ),
                    "candidate_source": "point_state",
                    "candidate_cache_fingerprint": str(
                        state.get("candidate_cache_fingerprint") or ""
                    ),
                }
                POINT_WORKLOAD_CONTENT_OVERRIDES[str(run_root)] = override

    if override is None:
        cached_candidate = _select_cached_workload_text_candidate(run_root, env)
        if cached_candidate:
            fingerprint, _ = workload_text_candidate_fingerprint(run_root, env)
            override = {
                "content_parameter": parameter,
                "content_value": str(cached_candidate["content_value"]),
                "base_content_value": base_value,
                "expected_shape_sha256": "",
                "candidate_source": "fingerprint_cache",
                "candidate_cache_fingerprint": fingerprint,
            }
            POINT_WORKLOAD_CONTENT_OVERRIDES[str(run_root)] = override
            print(
                f"[sweeps] Using cached stream-text candidate for {run_root.name}: "
                f"{parameter}={override['content_value']} "
                f"(actual_passed={bool(cached_candidate.get('actual_passed'))}, "
                f"raw_passed={bool(cached_candidate.get('raw_passed'))}, "
                f"fingerprint={fingerprint[:12]})."
            )

    if override:
        env[parameter] = str(override["content_value"])
        env["WORKLOAD_EXPECTED_SHAPE_SHA256"] = str(
            override.get("expected_shape_sha256") or ""
        )
        env["WORKLOAD_TEXT_CANDIDATE_SOURCE"] = str(
            override.get("candidate_source") or "point_override"
        )
        env["WORKLOAD_TEXT_CANDIDATE_CACHE_FINGERPRINT"] = str(
            override.get("candidate_cache_fingerprint") or ""
        )


def workload_text_guard_path(run_root: Path, phase: str) -> Path:
    if phase not in {"raw", "actual"}:
        raise ValueError(f"Unsupported workload text guard phase: {phase}")
    subdir = "raw_sglang" if phase == "raw" else "actual"
    return run_root / subdir / "workload_text_guard.json"


def workload_text_guard_matches(run_root: Path, phase: str, env: dict) -> bool:
    if not workload_text_validation_applicable(env, phase=phase):
        return True
    guard = _load_json_file(workload_text_guard_path(run_root, phase))
    if not guard or not guard.get("passed"):
        return False
    parameter = workload_content_parameter(env)
    if (
        guard.get("phase") != phase
        or guard.get("content_parameter") != parameter
        or str(guard.get("content_value")) != str(env.get(parameter, ""))
        or int(guard.get("expected_request_count") or -1)
        != int(env.get("NUM_PROMPTS", "0"))
    ):
        return False
    dataset_path = Path(str(env.get("BENCH_DATASET_PATH", "")))
    if not dataset_path.is_file():
        return False
    if guard.get("dataset_sha256") != hashlib.sha256(
        dataset_path.read_bytes()
    ).hexdigest():
        return False
    expected_shape = str(env.get("WORKLOAD_EXPECTED_SHAPE_SHA256", "") or "")
    if expected_shape and guard.get("shape_sha256") != expected_shape:
        return False
    return True


def record_workload_text_guard(
    run_root: Path,
    phase: str,
    env: dict,
    *,
    returncode: int,
) -> dict | None:
    if not workload_text_validation_applicable(env, phase=phase):
        return None
    guard = _load_json_file(workload_text_guard_path(run_root, phase))
    if not guard:
        return None

    # The raw materializer may have reused individually safe input rows from
    # an earlier candidate.  Carry that provenance into the guard/state and
    # keep it out of the whole-candidate cache: a mixed dataset must still pass
    # the current point's real guard before it can be used.
    usage = _load_json_file(_request_cache_usage_path(run_root)) or {}
    if usage.get("schema") == WORKLOAD_TEXT_REQUEST_CACHE_USAGE_SCHEMA:
        guard = dict(guard)
        guard["request_cache_path"] = usage.get("cache_path")
        guard["request_cache_hits"] = list(usage.get("cache_hits") or [])
        guard["request_cache_reused"] = bool(usage.get("cache_hits"))
        guard["content_mode"] = (
            "mixed_request_cache"
            if usage.get("cache_hits")
            else "generated_sequence"
        )
        _atomic_write_json(workload_text_guard_path(run_root, phase), guard)

    parameter = workload_content_parameter(env)
    content_value = str(env.get(parameter, ""))
    base_value = str(
        env.get("WORKLOAD_CONTENT_BASE_VALUE", env.get(parameter, ""))
    )
    state = _matching_workload_text_state(run_root, env) or {
        "schema": "hisim_workload_text_validation.v1",
        "scenario": run_root.name,
        "content_parameter": parameter,
        "base_content_value": base_value,
        "shape_sha256_schema": WORKLOAD_SHAPE_SHA256_SCHEMA,
        "candidate_values": [],
        "attempts": [],
    }
    candidate_values = [str(value) for value in state.get("candidate_values") or []]
    if content_value not in candidate_values:
        candidate_values.append(content_value)
    state["candidate_values"] = candidate_values

    shape_sha256 = str(guard.get("shape_sha256") or "")
    expected_shape = str(state.get("expected_shape_sha256") or "")
    if not expected_shape and shape_sha256:
        expected_shape = shape_sha256
        state["expected_shape_sha256"] = expected_shape

    state["attempts"].append(
        {
            "attempt_index": candidate_values.index(content_value) + 1,
            "phase": phase,
            "content_parameter": parameter,
            "content_value": content_value,
            "returncode": int(returncode),
            "guard": guard,
        }
    )
    state["current_content_value"] = content_value
    state["shape_sha256_schema"] = str(
        guard.get("shape_sha256_schema") or WORKLOAD_SHAPE_SHA256_SCHEMA
    )
    state["candidate_source"] = str(
        env.get("WORKLOAD_TEXT_CANDIDATE_SOURCE", "generated_sequence")
    )
    state["candidate_cache_fingerprint"] = str(
        env.get("WORKLOAD_TEXT_CANDIDATE_CACHE_FINGERPRINT", "")
    )
    state["last_phase"] = phase
    state["last_passed"] = bool(guard.get("passed"))
    state["updated_at_unix"] = time.time()
    if guard.get("passed"):
        state["selected_content_value"] = content_value
    elif guard.get("retryable"):
        state["selected_content_value"] = None
    _write_workload_text_state(run_root, state)
    _merge_request_cache_from_guard(run_root, env, guard)
    _update_workload_text_candidate_cache(
        run_root,
        env,
        phase=phase,
        guard=guard,
    )
    _set_point_workload_content_override(
        run_root,
        env,
        content_value=content_value,
        expected_shape_sha256=expected_shape,
        candidate_source="validated_guard",
        candidate_cache_fingerprint=str(
            env.get("WORKLOAD_TEXT_CANDIDATE_CACHE_FINGERPRINT", "")
        ),
    )
    return guard


def record_pipeline_workload_text_guards(
    run_root: Path, env: dict, *, returncode: int
) -> list[tuple[str, dict]]:
    recorded: list[tuple[str, dict]] = []
    parameter = workload_content_parameter(env)
    content_value = str(env.get(parameter, ""))
    for phase in ("actual", "raw"):
        guard = _load_json_file(workload_text_guard_path(run_root, phase))
        if not guard:
            continue
        if (
            guard.get("content_parameter") != parameter
            or str(guard.get("content_value")) != content_value
        ):
            continue
        if returncode == WORKLOAD_TEXT_RETRY_EXIT_CODE and guard.get("passed"):
            continue
        if returncode == 0 and phase == "raw" and recorded:
            continue
        saved = record_workload_text_guard(
            run_root, phase, env, returncode=returncode
        )
        if saved:
            recorded.append((phase, saved))
    return recorded


def advance_workload_content_candidate(run_root: Path, env: dict) -> bool:
    state = _matching_workload_text_state(run_root, env)
    if not state:
        print(f"[sweeps] Cannot advance workload content without guard state: {run_root}")
        return False
    max_attempts = int(env.get("WORKLOAD_TEXT_VALIDATION_MAX_ATTEMPTS", "8"))
    candidate_values = [str(value) for value in state.get("candidate_values") or []]
    if max_attempts <= 0 or len(candidate_values) >= max_attempts:
        print(
            f"[sweeps] Workload text validation exhausted {len(candidate_values)}/"
            f"{max_attempts} candidates for {run_root.name}."
        )
        return False

    parameter = workload_content_parameter(env)
    step_name = (
        "WORKLOAD_CONTENT_SEED_STEP"
        if parameter == "GSP_CONTENT_SEED"
        else "WORKLOAD_TOKEN_BASE_STEP"
    )
    try:
        step = int(env.get(step_name, "1"))
        current = int(env.get(parameter, "0"))
    except (TypeError, ValueError):
        print(
            f"[sweeps] Invalid workload content retry values: "
            f"{parameter}={env.get(parameter)!r}, {step_name}={env.get(step_name)!r}"
        )
        return False
    if step <= 0:
        print(f"[sweeps] {step_name} must be positive, got {step}.")
        return False
    next_value = str(current + step)
    while next_value in candidate_values:
        next_value = str(int(next_value) + step)

    state["current_content_value"] = next_value
    state["selected_content_value"] = None
    state["last_advance_reason"] = "retryable_stream_text_validation_failure"
    state["updated_at_unix"] = time.time()
    _write_workload_text_state(run_root, state)
    _set_point_workload_content_override(
        run_root,
        env,
        content_value=next_value,
        expected_shape_sha256=str(state.get("expected_shape_sha256") or ""),
        candidate_source="retry_sequence",
        candidate_cache_fingerprint=str(
            state.get("candidate_cache_fingerprint") or ""
        ),
    )
    print(
        f"[sweeps] Retrying {run_root.name} with {parameter}={next_value}; "
        f"shape_sha256={state.get('expected_shape_sha256')}."
    )
    return True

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


def _load_jsonl_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.is_file():
        return rows
    try:
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                value = json.loads(line)
                if isinstance(value, dict):
                    rows.append(value)
    except (OSError, ValueError):
        return []
    return rows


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
        "tp_size": int(os.environ.get("TP_SIZE", ENV_DEFAULTS["TP_SIZE"])),
        "ep_size": int(os.environ.get("EP_SIZE", ENV_DEFAULTS["EP_SIZE"])),
        "dp_size": int(os.environ.get("DP_SIZE", ENV_DEFAULTS["DP_SIZE"])),
        "sglang_moe_a2a_backend": os.environ.get(
            "SGLANG_MOE_A2A_BACKEND", ENV_DEFAULTS["SGLANG_MOE_A2A_BACKEND"]
        ),
        "sglang_moe_runner_backend": os.environ.get(
            "SGLANG_MOE_RUNNER_BACKEND", ENV_DEFAULTS["SGLANG_MOE_RUNNER_BACKEND"]
        ),
    }
    canonical_path = run_root / "bench_serving_dataset.jsonl"
    canonical_manifest = _load_json_file(workload_manifest_path(canonical_path)) or {}
    if canonical_manifest:
        event.update(
            {
                "canonical_workload_path": str(canonical_path),
                "workload_sha256": canonical_manifest.get("workload_sha256"),
                "workload_content_sha256": canonical_manifest.get("content_sha256"),
                "workload_arrival_base_sha256": canonical_manifest.get(
                    "arrival_base_sha256"
                ),
                "gsp_order_policy": canonical_manifest.get("order_policy"),
                "gsp_num_groups": canonical_manifest.get("num_groups"),
                "gsp_prompts_per_group": canonical_manifest.get(
                    "prompts_per_group"
                ),
                "gsp_session_prefix_prewarm": bool(
                    canonical_manifest.get("session_prefix_prewarm", False)
                ),
                "gsp_session_prefix_warmup_request_count": int(
                    canonical_manifest.get(
                        "session_prefix_warmup_request_count", 0
                    )
                    or 0
                ),
            }
        )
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
    workload_path: Path | None = None,
    workload_env: dict | None = None,
) -> bool:
    if not raw_baseline_available_for_method(run_root, method_key):
        return False
    metrics_path = reusable_raw_sglang_metrics_path(
        run_root,
        input_len=input_len,
        output_len=output_len,
        num_prompts=num_prompts,
        workload_path=workload_path,
        workload_env=workload_env,
    )
    if metrics_path is None:
        return False
    if method_key == "single_batch":
        return True
    return raw_lead_dataset_path(run_root) is not None


def apply_rps_cuda_graph_policy(
    scenario_key: str,
    method_key: str,
    point_val: int,
    env: dict,
) -> None:
    """Raise the capture ceiling for RPS points known to cross the graph boundary."""
    if method_key != "rps":
        return
    is_c_high_point = (
        scenario_key == "c" and int(point_val) >= RPS_CUDA_GRAPH_C_HIGH_POINT
    )
    if scenario_key != "d" and not is_c_high_point:
        return
    configured_max_bs = int(
        env.get("CUDA_GRAPH_MAX_BS", ENV_DEFAULTS["CUDA_GRAPH_MAX_BS"])
    )
    env["CUDA_GRAPH_MAX_BS"] = str(
        max(configured_max_bs, RPS_CUDA_GRAPH_MAX_BS_OVERRIDE)
    )


def build_point_workload_env(
    scenario_key: str,
    method_key: str,
    point_val: int,
) -> tuple[dict, int, float]:
    scenario = SCENARIOS[scenario_key]
    method = METHODS[method_key]
    run_root = COMPARE_ROOT / f"sweep_{scenario_key}_{method_key}_point_{point_val}"

    env = build_runtime_env()
    env["RUN_ROOT"] = str(run_root)
    env["RAW_DIR"] = str(run_root / "raw_sglang")
    env["WORKLOAD_MODE"] = method["workload_mode"]
    env["GENERATE_INPUT_LEN"] = str(scenario["input_len"])
    env["GENERATE_OUTPUT_LEN"] = str(scenario["output_len"])
    env["GENERATE_SHARED_PREFIX_LEN"] = str(scenario["prefix_len"])
    env["BENCH_DATASET_PATH"] = str(run_root / "bench_serving_dataset.jsonl")

    if is_generated_shared_prefix_scenario(scenario_key):
        num_prompts, num_groups, prompts_per_group = generated_shared_prefix_shape(
            scenario_key, method_key, point_val
        )
        if method_key == "single_batch":
            session_prefix_prewarm = True
            order_policy = "mixed"
        else:
            session_prefix_prewarm = str(
                os.environ.get(
                    "GSP_SESSION_PREFIX_PREWARM",
                    "1",
                )
            ).strip().lower() in {"1", "true", "yes", "on"}
            order_policy = os.environ.get(
                "GSP_ORDER_POLICY", ENV_DEFAULTS["GSP_ORDER_POLICY"]
            )
        if order_policy == "legacy":
            num_groups = 1
            prompts_per_group = num_prompts
        env["CANONICAL_WORKLOAD_PATH"] = env["BENCH_DATASET_PATH"]
        env["GSP_ORDER_POLICY"] = order_policy
        env["GSP_NUM_GROUPS"] = str(num_groups)
        env["GSP_PROMPTS_PER_GROUP"] = str(prompts_per_group)
        env["GSP_CONTENT_SEED"] = os.environ.get("GSP_CONTENT_SEED", "11")
        env["GSP_ORDER_SEED"] = os.environ.get("GSP_ORDER_SEED", "11")
        env["GSP_ARRIVAL_SEED"] = os.environ.get("GSP_ARRIVAL_SEED", "11")
        env["GSP_SESSION_PREFIX_PREWARM"] = (
            "1" if session_prefix_prewarm else "0"
        )
        env["ACC_BENCH_FLUSH_CACHE"] = "1"
    else:
        # Session-prefix prewarm is a canonical GSP-only contract.  Do not let
        # a global environment override leak into legacy/non-prefix scenarios.
        env["GSP_SESSION_PREFIX_PREWARM"] = "0"
        num_prompts = int(point_val) if method_key == "single_batch" else None

    if method_key == "single_batch":
        num_prompts = int(num_prompts if num_prompts is not None else point_val)
        request_rate = float("inf")
        env["BATCH_SIZE"] = str(point_val)
        env["GENERATE_BATCH_SIZE"] = str(point_val)
        env["NUM_PROMPTS"] = str(num_prompts)
        env["REQUEST_RATE"] = "inf"
        env["RANDOM_INPUT_LEN"] = str(scenario["input_len"])
        env["RANDOM_OUTPUT_LEN"] = str(scenario["output_len"])
        if (
            is_generated_shared_prefix_scenario(scenario_key)
            and env.get("GSP_SESSION_PREFIX_PREWARM") == "1"
        ):
            # Independent prefixes retain a much larger RadixCache working set.
            # Capturing decode graphs above the only measured batch size wastes
            # activation headroom without changing this point's execution path.
            env["CUDA_GRAPH_MAX_BS"] = str(
                min(int(env["CUDA_GRAPH_MAX_BS"]), int(point_val))
            )
    else:
        if num_prompts is None:
            num_prompts, request_rate = acc_bench_workload(
                method_key, point_val, scenario_key=scenario_key
            )
        else:
            request_rate = float(point_val)
        env["REQUEST_RATE"] = str(point_val)
        env["NUM_PROMPTS"] = str(num_prompts)
        env["RANDOM_INPUT_LEN"] = str(scenario["input_len"])
        env["RANDOM_OUTPUT_LEN"] = str(scenario["output_len"])

    apply_rps_cuda_graph_policy(scenario_key, method_key, point_val, env)

    if (
        is_generated_shared_prefix_scenario(scenario_key)
        and env.get("GSP_SESSION_PREFIX_PREWARM") == "1"
    ):
        if method_key == "single_batch":
            active_measured_requests = num_prompts
        else:
            configured_active_requests = str(
                env.get("GSP_RPS_ACTIVE_REQUESTS", "") or ""
            ).strip()
            active_measured_requests = (
                num_groups
                if not configured_active_requests
                else int(configured_active_requests)
            )
            if active_measured_requests <= 0:
                raise ValueError("GSP_RPS_ACTIVE_REQUESTS must be positive")
            # Every prewarmed group remains resident, while RPS serving can have
            # more simultaneous requests than groups.  Keep at least one active
            # request per group and allow a measured concurrency budget to be
            # supplied without changing the CUDA graph capture policy.
            active_measured_requests = min(
                num_prompts, max(num_groups, active_measured_requests)
            )
            env["GSP_RPS_ACTIVE_REQUESTS"] = str(active_measured_requests)
        prefix_len = int(scenario["prefix_len"])
        unique_suffix_len = int(scenario["input_len"]) - prefix_len
        required_tokens = (
            num_groups * prefix_len
            + active_measured_requests
            * (unique_suffix_len + int(scenario["output_len"]))
            + num_groups  # one generated token retained by each prefix-only warmup
        )
        env["MAX_TOTAL_TOKENS"] = str(
            max(int(env["MAX_TOTAL_TOKENS"]), required_tokens)
        )
        min_mem_fraction = float(
            env["GSP_SESSION_PREFIX_MIN_MEM_FRACTION_STATIC"]
        )
        env["MEM_FRACTION_STATIC"] = str(
            max(float(env["MEM_FRACTION_STATIC"]), min_mem_fraction)
        )

    apply_point_workload_content_override(run_root, env)
    request_cache_path = workload_text_request_cache_path(run_root, env)
    env["WORKLOAD_TEXT_REQUEST_CACHE_PATH"] = str(request_cache_path)
    _bootstrap_workload_text_request_cache(run_root, env)
    return env, num_prompts, request_rate


def ensure_raw_lead_point(scenario_key: str, method_key: str, point_val: int) -> bool:
    scenario = SCENARIOS[scenario_key]
    run_root = COMPARE_ROOT / f"sweep_{scenario_key}_{method_key}_point_{point_val}"
    env, num_prompts, _ = build_point_workload_env(scenario_key, method_key, point_val)
    explicit_raw_reuse = (
        os.environ.get("ACC_BENCH_REUSE_RAW") == "1"
        and os.environ.get("ACC_BENCH_FORCE_RAW", "0") != "1"
    )
    explicit_skip_raw = (
        (
            os.environ.get("SKIP_RAW_SGLANG_COLLECT") == "1"
            or explicit_raw_reuse
        )
        and os.environ.get("FORCE_RECOLLECT", "0") != "1"
        and not env_enabled("FORCE_RAW_LEAD")
    )
    if explicit_skip_raw:
        reusable = raw_lead_available(
            run_root,
            method_key,
            input_len=int(scenario["input_len"]),
            output_len=int(scenario["output_len"]),
            num_prompts=num_prompts,
            workload_path=(
                Path(env["CANONICAL_WORKLOAD_PATH"])
                if env.get("CANONICAL_WORKLOAD_PATH")
                else None
            ),
            workload_env=env,
        )
        if (
            not reusable
            and not env.get("CANONICAL_WORKLOAD_PATH")
            and not workload_text_validation_applicable(env, phase="raw")
            and raw_data_available(run_root)
            and (method_key == "single_batch" or raw_lead_dataset_path(run_root))
        ):
            reusable = True
        if reusable:
            print(
                f"[sweeps] Reusing raw lead baseline under explicit "
                f"raw-reuse policy: Scenario {scenario_key} | "
                f"Method {method_key} | Point {point_val}"
            )
            write_raw_summary_from_metrics(run_root / "raw_sglang")
            return True
        print(
            f"[sweeps] Raw lead is unavailable for Scenario {scenario_key} | "
            f"Method {method_key} | Point {point_val}, and physical raw "
            "collection is disabled by the explicit raw-reuse policy."
        )
        return False

    force_raw = (
        os.environ.get("FORCE_RECOLLECT", "0") == "1"
        or os.environ.get("SKIP_RAW_SGLANG_COLLECT") == "0"
        or env_enabled("FORCE_RAW_LEAD")
    )

    while True:
        env, num_prompts, _ = build_point_workload_env(
            scenario_key, method_key, point_val
        )
        workload_path = (
            Path(env["CANONICAL_WORKLOAD_PATH"])
            if env.get("CANONICAL_WORKLOAD_PATH")
            else None
        )
        if raw_lead_available(
            run_root,
            method_key,
            input_len=int(scenario["input_len"]),
            output_len=int(scenario["output_len"]),
            num_prompts=num_prompts,
            workload_path=workload_path,
            workload_env=env,
        ) and not force_raw:
            print(
                f"[sweeps] Reusing raw lead baseline: Scenario {scenario_key} | "
                f"Method {method_key} | Point {point_val}"
            )
            write_raw_summary_from_metrics(run_root / "raw_sglang")
            return True

        print(
            f"[sweeps] RUNNING raw lead baseline: Scenario {scenario_key} "
            f"({scenario['name']}) | Method {method_key} | Point {point_val} | "
            f"{workload_content_parameter(env)}="
            f"{env.get(workload_content_parameter(env))}"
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
        print(
            f"[sweeps] Raw lead completed in {duration:.1f}s "
            f"with code {res.returncode}"
        )
        guard = record_workload_text_guard(
            run_root, "raw", env, returncode=res.returncode
        )
        if res.returncode == WORKLOAD_TEXT_RETRY_EXIT_CODE:
            if guard and guard.get("retryable") and advance_workload_content_candidate(
                run_root, env
            ):
                force_raw = True
                continue
            print(
                "[sweeps] Raw lead stream-text validation could not be retried. "
                "Log tail:\n" + "\n".join(res.stdout.splitlines()[-60:])
            )
            return False
        if res.returncode != 0:
            print(
                "[sweeps] Raw lead failed. Log tail:\n"
                + "\n".join(res.stdout.splitlines()[-60:])
            )
            return False

        ok = raw_lead_available(
            run_root,
            method_key,
            input_len=int(scenario["input_len"]),
            output_len=int(scenario["output_len"]),
            num_prompts=num_prompts,
            workload_path=workload_path,
            workload_env=env,
        )
        if not ok:
            print(
                f"[sweeps] Raw lead output failed validation under "
                f"{run_root / 'raw_sglang'}"
            )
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
    workload_path: Path | None = None,
    workload_env: dict | None = None,
) -> Path | None:
    path = run_root / "raw_sglang" / "client_metrics.jsonl"
    config = find_event(
        run_root / "raw_sglang" / "raw_events.jsonl", "raw_collect_config"
    )
    if not config:
        return None
    if workload_path is not None:
        expected_sha = workload_sha256(workload_path)
        manifest = _load_json_file(workload_manifest_path(workload_path)) or {}
        expected_prewarm = bool(manifest.get("session_prefix_prewarm", False))
        expected_warmup_count = int(
            manifest.get("session_prefix_warmup_request_count", 0) or 0
        )
        if (
            not expected_sha
            or config.get("workload_sha256") != expected_sha
            or not workload_manifest_matches_env(workload_path, workload_env)
            or bool(config.get("gsp_session_prefix_prewarm", False))
            != expected_prewarm
            or int(
                config.get("gsp_session_prefix_warmup_request_count", 0) or 0
            )
            != expected_warmup_count
        ):
            return None
    topology = model_parallel_topology(workload_env or os.environ)
    for field, expected_value in (
        ("tp_size", topology["tp_size"]),
        ("ep_size", topology["ep_size"]),
        ("dp_size", topology["dp_size"]),
        ("sglang_moe_a2a_backend", topology["moe_a2a_backend"]),
        ("sglang_moe_runner_backend", topology["moe_runner_backend"]),
    ):
        if str(config.get(field)) != str(expected_value):
            return None
    if workload_env is not None:
        if workload_path is None and str(config.get("generate_token_base")) != str(
            workload_env.get("GENERATE_TOKEN_BASE", "1000")
        ):
            return None
        if not workload_text_guard_matches(run_root, "raw", workload_env):
            return None
    row = _load_latest_jsonl_row(path)
    if not row:
        return None
    if workload_path is not None:
        prewarm = row.get("session_prefix_prewarm")
        if expected_prewarm:
            if not isinstance(prewarm, dict):
                return None
            if int(prewarm.get("request_count") or 0) != expected_warmup_count:
                return None
            if int(prewarm.get("successful_request_count") or 0) != (
                expected_warmup_count
            ):
                return None
        elif prewarm:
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
        latest = None
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if row.get("event") == event_name:
                    latest = row
        return latest
    except Exception:
        return None
    return None


def parse_gpu_count(gpu_str: str | None) -> int:
    """Parse comma-separated CUDA_VISIBLE_DEVICES string into GPU count."""
    if not gpu_str:
        return 0
    tokens = [t.strip() for t in str(gpu_str).split(",") if t.strip()]
    return len(tokens)


def model_parallel_topology(environ: dict) -> dict[str, object]:
    tp_size = int(str(environ.get("TP_SIZE", ENV_DEFAULTS["TP_SIZE"])).strip())
    ep_size = int(str(environ.get("EP_SIZE", ENV_DEFAULTS["EP_SIZE"])).strip())
    dp_size = int(str(environ.get("DP_SIZE", ENV_DEFAULTS["DP_SIZE"])).strip())
    visible_devices = environ.get("CUDA_VISIBLE_DEVICES") or environ.get(
        "REAL_CUDA_VISIBLE_DEVICES", ENV_DEFAULTS["CUDA_VISIBLE_DEVICES"]
    )
    return {
        "tp_size": tp_size,
        "ep_size": ep_size,
        "dp_size": dp_size,
        "world_size": tp_size * dp_size,
        "visible_devices": str(visible_devices or ""),
        "visible_gpu_count": parse_gpu_count(str(visible_devices or "")),
        "moe_a2a_backend": str(
            environ.get(
                "SGLANG_MOE_A2A_BACKEND",
                ENV_DEFAULTS["SGLANG_MOE_A2A_BACKEND"],
            )
        ),
        "moe_runner_backend": str(
            environ.get(
                "SGLANG_MOE_RUNNER_BACKEND",
                ENV_DEFAULTS["SGLANG_MOE_RUNNER_BACKEND"],
            )
        ),
    }


def validate_model_parallel_config(environ: dict) -> None:
    topology = model_parallel_topology(environ)
    tp_size = int(topology["tp_size"])
    ep_size = int(topology["ep_size"])
    dp_size = int(topology["dp_size"])
    world_size = int(topology["world_size"])
    gpu_count = int(topology["visible_gpu_count"])

    if min(tp_size, ep_size, dp_size) <= 0:
        raise ValueError(
            f"TP_SIZE, EP_SIZE, and DP_SIZE must be positive; got "
            f"TP_SIZE={tp_size}, EP_SIZE={ep_size}, DP_SIZE={dp_size}."
        )
    if world_size % ep_size != 0:
        raise ValueError(
            "The MoE parallel domain must divide the model world size; got "
            f"TP_SIZE*DP_SIZE={world_size}, EP_SIZE={ep_size}."
        )
    if gpu_count and gpu_count < world_size:
        raise ValueError(
            "CUDA_VISIBLE_DEVICES does not contain enough GPUs for the configured "
            f"model world: need {world_size}, got {gpu_count} "
            f"({topology['visible_devices']!r})."
        )


def validate_parallel_sweep_config(environ: dict) -> None:
    """Keep independent-instance parallelism limited to single-GPU points."""
    if str(environ.get("PARALLEL_SWEEP", "0")).strip().lower() not in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return

    topology = model_parallel_topology(environ)
    tp_size = int(topology["tp_size"])
    ep_size = int(topology["ep_size"])
    dp_size = int(topology["dp_size"])
    visible_devices = str(topology["visible_devices"])
    gpu_count = int(topology["visible_gpu_count"])
    if tp_size != 1 or ep_size != 1 or dp_size != 1 or gpu_count != 1:
        raise ValueError(
            "PARALLEL_SWEEP=1 is only supported for independent TP=1, EP=1, DP=1, single-GPU "
            f"instances; got TP_SIZE={tp_size}, EP_SIZE={ep_size}, DP_SIZE={dp_size}, "
            f"CUDA_VISIBLE_DEVICES={visible_devices!r}. "
            "For model-parallel points, unset PARALLEL_SWEEP and launch one process with the complete "
            "multi-GPU device group."
        )


def normalize_kv_cache_dtype(value: object) -> str:
    text = str(value or "").strip().lower()
    if text in ("bf16", "bfloat16", "torch.bfloat16"):
        return "BF16"
    if text.startswith("fp8") or text.startswith("torch.float8"):
        return "FP8"
    return text.upper()


def actual_torch_profile_enabled(env: dict) -> bool:
    if str(env.get("WORKLOAD_MODE") or "").strip() in {
        "bench",
        "bench_serving",
    }:
        return False
    return _truthy(
        env.get(
            "ACTUAL_SGLANG_TORCH_PROFILE",
            ENV_DEFAULTS["ACTUAL_SGLANG_TORCH_PROFILE"],
        )
    )


def actual_torch_profile_available(run_root: Path) -> bool:
    actual_dir = run_root / "actual"
    manifest_path = actual_dir / "torch_profile_manifest.json"
    manifest = _load_json_file(manifest_path) or {}
    if manifest.get("event") != "actual_torch_profile_manifest":
        return False

    trace_files = []
    for value in manifest.get("trace_files") or []:
        path = Path(str(value))
        if not path.is_absolute():
            path = actual_dir / path
        if path.is_file() and path.stat().st_size > 0:
            trace_files.append(path)
    if not trace_files:
        profile_dir_value = str(manifest.get("profile_dir") or "").strip()
        profile_dir = (
            Path(profile_dir_value)
            if profile_dir_value
            else actual_dir / "torch_profile"
        )
        if not profile_dir.is_absolute():
            profile_dir = actual_dir / profile_dir
        trace_files = [
            path
            for path in profile_dir.rglob("*.trace.json*")
            if path.is_file() and path.stat().st_size > 0
        ]
    if not trace_files:
        return False

    return (
        find_event(
            actual_dir / "events.jsonl",
            "actual_torch_profile_manifest",
        )
        is not None
    )


def is_actual_config_stale(run_root: Path, env: dict) -> bool:
    """Check if actual trace collection config has changed.

    Triggers invalidation if GPU count or key software flags change.
    Note: Changing specific physical GPU indices (e.g. CUDA_VISIBLE_DEVICES=0 vs 4)
    does NOT invalidate cache if GPU count and model remain unchanged.
    """
    config = find_event(run_root / "actual" / "events.jsonl", "collect_config")
    if not config:
        return True

    workload_path_value = str(env.get("CANONICAL_WORKLOAD_PATH", "") or "").strip()
    if workload_path_value:
        workload_path = Path(workload_path_value)
        expected_sha = workload_sha256(workload_path)
        manifest = _load_json_file(workload_manifest_path(workload_path)) or {}
        expected_prewarm = bool(manifest.get("session_prefix_prewarm", False))
        expected_warmup_count = int(
            manifest.get("session_prefix_warmup_request_count", 0) or 0
        )
        if (
            not expected_sha
            or config.get("workload_sha256") != expected_sha
            or not workload_manifest_matches_env(workload_path, env)
            or bool(config.get("gsp_session_prefix_prewarm", False))
            != expected_prewarm
            or int(
                config.get("gsp_session_prefix_warmup_request_count", 0) or 0
            )
            != expected_warmup_count
        ):
            print(
                f"[sweeps] Trace config invalidated for {run_root.name}: "
                f"canonical workload changed ({config.get('workload_sha256')!r} -> {expected_sha!r})"
            )
            return True
    elif str(config.get("generate_token_base")) != str(
        env.get("GENERATE_TOKEN_BASE", "1000")
    ):
        print(
            f"[sweeps] Trace config invalidated for {run_root.name}: "
            "GENERATE_TOKEN_BASE changed "
            f"({config.get('generate_token_base')!r} -> "
            f"{env.get('GENERATE_TOKEN_BASE')!r})"
        )
        return True

    if not workload_text_guard_matches(run_root, "actual", env):
        print(
            f"[sweeps] Trace config invalidated for {run_root.name}: "
            "stream-text guard is missing, failed, or belongs to another workload."
        )
        return True

    topology = model_parallel_topology(env)
    topology_fields = {
        "tp_size": int(topology["tp_size"]),
        "ep_size": int(topology["ep_size"]),
        "dp_size": int(topology["dp_size"]),
        "sglang_moe_a2a_backend": str(topology["moe_a2a_backend"]),
        "sglang_moe_runner_backend": str(topology["moe_runner_backend"]),
    }
    for field, current_value in topology_fields.items():
        past_value = config.get(field)
        if past_value is None or str(past_value) != str(current_value):
            print(
                f"[sweeps] Trace config invalidated for {run_root.name}: "
                f"{field} changed or was not recorded ({past_value!r} -> {current_value!r})"
            )
            return True

    # Compare GPU Count (ignore physical index differences like "0,1,2,3" vs "4,5,6,7")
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

    # Compare SGLang DeepGEMM software configs
    if str(config.get("sglang_enable_jit_deepgemm")) != str(env.get("SGLANG_ENABLE_JIT_DEEPGEMM", "0")):
        print(f"[sweeps] Trace config invalidated for {run_root.name}: SGLANG_ENABLE_JIT_DEEPGEMM changed.")
        return True
    if str(config.get("sglang_batch_invariant_ops_enable_mm_deepgemm")) != str(
        env.get("SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM", "0")
    ):
        print(f"[sweeps] Trace config invalidated for {run_root.name}: SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM changed.")
        return True

    # Compare EP dispatch algorithm and fusion controls.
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

    current_allreduce_fusion = _truthy(
        env.get("SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION", "0")
    )
    past_allreduce_fusion = config.get(
        "sglang_enable_flashinfer_allreduce_fusion"
    )
    if (
        past_allreduce_fusion is None
        or bool(past_allreduce_fusion) != current_allreduce_fusion
    ):
        print(
            f"[sweeps] Trace config invalidated for {run_root.name}: "
            "SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION changed or was not "
            f"recorded ({past_allreduce_fusion!r} -> "
            f"{current_allreduce_fusion!r})."
        )
        return True

    manual_attention = str(env.get("SGLANG_ATTENTION_BACKEND", "") or "").strip()
    if manual_attention and config.get("attention_backend") != manual_attention:
        print(
            f"[sweeps] Trace config invalidated for {run_root.name}: "
            f"attention backend changed ({config.get('attention_backend')!r} -> {manual_attention!r})"
        )
        return True

    manual_kv = normalize_kv_cache_dtype(env.get("SGLANG_KV_CACHE_DTYPE", ""))
    if manual_kv and normalize_kv_cache_dtype(config.get("kv_cache_dtype")) != manual_kv:
        print(
            f"[sweeps] Trace config invalidated for {run_root.name}: "
            f"KV cache dtype changed ({config.get('kv_cache_dtype')!r} -> {manual_kv!r})"
        )
        return True

    expected_profile = actual_torch_profile_enabled(env)
    past_profile = bool(config.get("actual_torch_profile_enabled", False))
    if past_profile != expected_profile:
        print(
            f"[sweeps] Trace config invalidated for {run_root.name}: "
            "ACTUAL_SGLANG_TORCH_PROFILE changed "
            f"({past_profile!r} -> {expected_profile!r})"
        )
        return True
    if expected_profile:
        expected_activities = {
            item.strip().upper()
            for item in str(
                env.get(
                    "ACTUAL_SGLANG_TORCH_PROFILE_ACTIVITIES",
                    ENV_DEFAULTS["ACTUAL_SGLANG_TORCH_PROFILE_ACTIVITIES"],
                )
            ).split(",")
            if item.strip()
        }
        past_activities = {
            item.strip().upper()
            for item in str(
                config.get("actual_torch_profile_activities") or ""
            ).split(",")
            if item.strip()
        }
        if past_activities != expected_activities:
            print(
                f"[sweeps] Trace config invalidated for {run_root.name}: "
                "ACTUAL_SGLANG_TORCH_PROFILE_ACTIVITIES changed "
                f"({sorted(past_activities)!r} -> "
                f"{sorted(expected_activities)!r})"
            )
            return True
        if not actual_torch_profile_available(run_root):
            print(
                f"[sweeps] Trace config invalidated for {run_root.name}: "
                "profiler is enabled but its manifest or trace files are missing."
            )
            return True

    return False


def is_aic_config_stale(run_root: Path, env: dict) -> bool:
    """Check if AIC replay predictor config has changed (e.g. GPU model or workload distribution)."""
    config = find_event(run_root / "hisim_aic" / "events.jsonl", "hisim_aic_predictor_config")
    if not config:
        return True

    current_database_sha256 = aic_database_sha256(
        str(env.get("AIC_DATABASE_PATH", "") or "") or None,
        device_name=str(env.get("AIC_DEVICE_NAME", "h100_pcie")),
        backend="sglang",
        backend_version=str(env.get("AIC_BACKEND_VERSION", "0.5.9")),
    )
    past_database_sha256 = config.get("database_sha256")
    if current_database_sha256 and past_database_sha256 != current_database_sha256:
        print(
            f"[sweeps] AIC replay config invalidated for {run_root.name}: "
            "performance database content changed "
            f"({past_database_sha256!r} -> {current_database_sha256!r})"
        )
        return True

    current_source_sha256 = aic_source_sha256(
        str(env.get("AIC_ROOT", "") or "") or None
    )
    past_source_sha256 = config.get("aiconfigurator_source_sha256")
    if current_source_sha256 and past_source_sha256 != current_source_sha256:
        print(
            f"[sweeps] AIC replay config invalidated for {run_root.name}: "
            "Aiconfigurator implementation changed "
            f"({past_source_sha256!r} -> {current_source_sha256!r})"
        )
        return True

    workload_path_value = str(env.get("CANONICAL_WORKLOAD_PATH", "") or "").strip()
    if workload_path_value:
        workload_path = Path(workload_path_value)
        expected_sha = workload_sha256(workload_path)
        if (
            not expected_sha
            or config.get("workload_sha256") != expected_sha
            or not workload_manifest_matches_env(workload_path, env)
        ):
            print(
                f"[sweeps] AIC replay config invalidated for {run_root.name}: "
                "canonical workload changed "
                f"({config.get('workload_sha256')!r} -> {expected_sha!r})"
            )
            return True

    # New runtime-contract fields must be present so old empirical-module
    # replay artifacts are not silently reused. This invalidates only AIC
    # replay; the recorded real trace remains reusable.
    for key in (
        "attention_backend",
        "kv_cache_data_type",
        "module_kv_cache_data_type",
    ):
        if not config.get(key):
            print(
                f"[sweeps] AIC replay config invalidated for {run_root.name}: "
                f"missing {key}"
            )
            return True
    for key in (
        "cuda_graph_enabled",
        "cuda_graph_padding_enabled",
        "cuda_graph_batch_sizes",
    ):
        if key not in config:
            print(
                f"[sweeps] AIC replay config invalidated for {run_root.name}: "
                f"missing {key}"
            )
            return True

    # 1. Compare GPU Model / Accelerator Name
    past_device = config.get("device_name")
    current_device = env.get("AIC_DEVICE_NAME", "h100_pcie")
    if past_device and current_device and past_device != current_device:
        print(
            f"[sweeps] AIC replay config invalidated for {run_root.name}: "
            f"GPU model changed ({past_device!r} -> {current_device!r})"
        )
        return True

    # 2. Compare Workload Distribution
    past_dist = config.get("workload_distribution")
    current_dist = expected_aic_workload_distribution(env)
    if past_dist and current_dist and past_dist != current_dist:
        print(
            f"[sweeps] AIC replay config invalidated for {run_root.name}: "
            f"Workload distribution changed ({past_dist!r} -> {current_dist!r})"
        )
        return True

    past_strict = config.get("strict_workload_distribution")
    current_strict = expected_aic_strict_workload_distribution(env)
    if past_strict is None or bool(past_strict) != current_strict:
        print(
            f"[sweeps] AIC replay config invalidated for {run_root.name}: "
            "strict workload distribution changed "
            f"({past_strict!r} -> {current_strict!r})"
        )
        return True

    topology = model_parallel_topology(env)
    aic_topology_fields = {
        "tp_size": int(topology["tp_size"]),
        "ep_size": int(topology["ep_size"]),
        "dp_size": int(topology["dp_size"]),
        "sglang_moe_a2a_backend": str(topology["moe_a2a_backend"]),
        "sglang_moe_runner_backend": str(topology["moe_runner_backend"]),
    }
    for field, current_value in aic_topology_fields.items():
        past_value = config.get(field)
        if past_value is None or str(past_value) != str(current_value):
            print(
                f"[sweeps] AIC replay config invalidated for {run_root.name}: "
                f"{field} changed or was not recorded ({past_value!r} -> {current_value!r})"
            )
            return True


    manual_attention = str(env.get("SGLANG_ATTENTION_BACKEND", "") or "").strip()
    if manual_attention and config.get("attention_backend") != manual_attention:
        print(
            f"[sweeps] AIC replay config invalidated for {run_root.name}: "
            f"attention backend changed ({config.get('attention_backend')!r} -> {manual_attention!r})"
        )
        return True

    manual_kv = normalize_kv_cache_dtype(env.get("SGLANG_KV_CACHE_DTYPE", ""))
    if manual_kv and normalize_kv_cache_dtype(config.get("kv_cache_data_type")) != manual_kv:
        print(
            f"[sweeps] AIC replay config invalidated for {run_root.name}: "
            f"KV cache dtype changed ({config.get('kv_cache_data_type')!r} -> {manual_kv!r})"
        )
        return True

    module_kv = str(env.get("AIC_MODULE_KV_CACHE_DTYPE", "FP8") or "FP8").upper()
    if str(config.get("module_kv_cache_data_type", "")).upper() != module_kv:
        print(
            f"[sweeps] AIC replay config invalidated for {run_root.name}: "
            "module KV lookup dtype changed "
            f"({config.get('module_kv_cache_data_type')!r} -> {module_kv!r})"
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


def actual_canonical_workload_integrity(
    canonical_rows: list[dict], actual_rows: list[dict]
) -> tuple[dict[str, int], list[str]]:
    """Validate actual request identity while treating ingress order as diagnostic."""
    canonical_rids = [str(row.get("rid")) for row in canonical_rows]
    actual_rids = [str(row.get("rid")) for row in actual_rows]
    canonical_rid_set = set(canonical_rids)

    actual_rid_counts: dict[str, int] = {}
    for rid in actual_rids:
        actual_rid_counts[rid] = actual_rid_counts.get(rid, 0) + 1
    actual_rid_set = set(actual_rids)
    invalid_rid_count = sum(rid in {"", "None"} for rid in actual_rids)
    duplicate_rid_count = sum(
        count - 1 for count in actual_rid_counts.values() if count > 1
    )
    missing_rid_count = len(canonical_rid_set - actual_rid_set)
    extra_rid_count = len(actual_rid_set - canonical_rid_set)
    order_mismatch_count = sum(
        actual != canonical
        for actual, canonical in zip(actual_rids, canonical_rids)
    ) + abs(len(actual_rids) - len(canonical_rids))

    order_inversion_count = 0
    if not any(
        (
            invalid_rid_count,
            duplicate_rid_count,
            missing_rid_count,
            extra_rid_count,
        )
    ):
        canonical_position = {
            rid: index for index, rid in enumerate(canonical_rids)
        }
        actual_positions = [canonical_position[rid] for rid in actual_rids]
        order_inversion_count = sum(
            left > right
            for index, left in enumerate(actual_positions)
            for right in actual_positions[index + 1 :]
        )

    actual_by_rid = {str(row.get("rid")): row for row in actual_rows}
    input_ids_mismatch_count = 0
    input_length_mismatch_count = 0
    requested_output_length_mismatch_count = 0
    output_length_mismatch_count = 0
    for canonical_row in canonical_rows:
        actual_row = actual_by_rid.get(str(canonical_row.get("rid")))
        if actual_row is None:
            continue
        if actual_row.get("input_ids") != canonical_row.get("input_ids"):
            input_ids_mismatch_count += 1
        if actual_row.get("input_length") != canonical_row.get("input_length"):
            input_length_mismatch_count += 1
        expected_output_length = canonical_row.get("output_length")
        if actual_row.get("requested_output_length") != expected_output_length:
            requested_output_length_mismatch_count += 1
        if actual_row.get("output_length") != expected_output_length:
            output_length_mismatch_count += 1

    diagnostics = {
        "actual_request_count": len(actual_rows),
        "actual_invalid_rid_count": invalid_rid_count,
        "actual_duplicate_rid_count": duplicate_rid_count,
        "actual_missing_rid_count": missing_rid_count,
        "actual_extra_rid_count": extra_rid_count,
        "actual_rid_order_mismatch_count": order_mismatch_count,
        "actual_rid_order_inversion_count": order_inversion_count,
        "actual_input_ids_mismatch_count": input_ids_mismatch_count,
        "actual_input_length_mismatch_count": input_length_mismatch_count,
        "actual_requested_output_length_mismatch_count": (
            requested_output_length_mismatch_count
        ),
        "actual_output_length_mismatch_count": output_length_mismatch_count,
    }
    issues = [
        f"{name}={count}"
        for name, count in (
            ("actual invalid RID count", invalid_rid_count),
            ("actual duplicate RID count", duplicate_rid_count),
            ("actual missing RID count", missing_rid_count),
            ("actual extra RID count", extra_rid_count),
            ("actual input_ids mismatch count", input_ids_mismatch_count),
            ("actual input_length mismatch count", input_length_mismatch_count),
            (
                "actual requested_output_length mismatch count",
                requested_output_length_mismatch_count,
            ),
            ("actual output_length mismatch count", output_length_mismatch_count),
        )
        if count
    ]
    return diagnostics, issues


def canonical_workload_integrity(
    run_root: Path, env: dict
) -> tuple[dict[str, object], list[str]]:
    """Audit the one canonical GSP artifact across every completed consumer."""
    workload_value = str(env.get("CANONICAL_WORKLOAD_PATH", "") or "").strip()
    if not workload_value:
        return {}, []
    path = Path(workload_value)
    manifest = _load_json_file(workload_manifest_path(path)) or {}
    expected_sha = workload_sha256(path)
    issues: list[str] = []
    if not expected_sha:
        issues.append("canonical workload or byte-accurate manifest SHA256 is missing")
        return {"path": str(path), "workload_sha256": None}, issues
    if not workload_manifest_matches_env(path, env):
        issues.append("canonical manifest semantic mode/order/shape/seed mismatch")

    rows = _load_jsonl_rows(path)
    expected_n = int(manifest.get("num_prompts") or 0)
    if len(rows) != expected_n:
        issues.append(f"canonical request count={len(rows)}, expected {expected_n}")
    expected_input = int(manifest.get("input_length") or 0)
    expected_output = int(manifest.get("output_length") or 0)
    expected_prefix = int(manifest.get("shared_prefix_length") or 0)
    if any(
        int(row.get("input_length") or -1) != expected_input
        or len(row.get("input_ids") or []) != expected_input
        or int(row.get("output_length") or -1) != expected_output
        or int(row.get("shared_prefix_length") or -1) != expected_prefix
        for row in rows
    ):
        issues.append("canonical rid/shape mismatch")
    rids = [str(row.get("rid")) for row in rows]
    if len(set(rids)) != len(rids) or any(rid in {"", "None"} for rid in rids):
        issues.append("canonical RID values are missing or duplicated")
    if any(int(row.get("dispatch_index", -1)) != index for index, row in enumerate(rows)):
        issues.append("canonical dispatch order mismatch")
    adjacent_same_group_count = sum(
        left.get("group_id") == right.get("group_id")
        for left, right in zip(rows, rows[1:])
    )
    round_robin_dispatch_mismatch_count = 0
    if manifest.get("order_policy") == "mixed" and adjacent_same_group_count:
        issues.append(
            f"mixed canonical workload has {adjacent_same_group_count} adjacent same-group pairs"
        )
    if manifest.get("order_policy") == "round_robin":
        try:
            expected_dispatch = expected_round_robin_dispatch(manifest)
        except (TypeError, ValueError) as exc:
            issues.append(f"invalid round-robin group sizes: {exc}")
            expected_dispatch = []
        actual_dispatch = [
            (int(row.get("group_id") or 0), int(row.get("occurrence_id") or 0))
            for row in rows
        ]
        round_robin_dispatch_mismatch_count = sum(
            actual != expected
            for actual, expected in zip(actual_dispatch, expected_dispatch)
        ) + abs(len(actual_dispatch) - len(expected_dispatch))
        if round_robin_dispatch_mismatch_count:
            issues.append(
                "round-robin canonical dispatch mismatch count="
                f"{round_robin_dispatch_mismatch_count}"
            )
    session_prefix_prewarm = bool(manifest.get("session_prefix_prewarm", False))
    session_prefix_warmup_request_count = 0
    if session_prefix_prewarm:
        try:
            from gsp_workload import build_session_prefix_warmup_rows

            session_prefix_warmup_request_count = len(
                build_session_prefix_warmup_rows(path)
            )
        except (KeyError, TypeError, ValueError) as exc:
            issues.append(f"invalid session prefix prewarm groups: {exc}")
        expected_warmup_count = int(manifest.get("num_groups") or 0)
        if session_prefix_warmup_request_count != expected_warmup_count:
            issues.append(
                "session prefix warmup request count="
                f"{session_prefix_warmup_request_count}, expected {expected_warmup_count}"
            )

    consumers = {
        "raw": find_event(
            run_root / "raw_sglang" / "raw_events.jsonl", "raw_collect_config"
        ),
        "actual": find_event(
            run_root / "actual" / "events.jsonl", "collect_config"
        ),
        "hisim": find_event(
            run_root / "hisim_real" / "events.jsonl",
            "hisim_replay_workload_metadata",
        ),
        "hisim_aic": find_event(
            run_root / "hisim_aic" / "events.jsonl",
            "hisim_replay_workload_metadata",
        ),
    }
    consumer_hashes: dict[str, str | None] = {}
    for name, config in consumers.items():
        observed_sha = None if config is None else config.get("workload_sha256")
        consumer_hashes[name] = str(observed_sha) if observed_sha else None
        if observed_sha != expected_sha:
            issues.append(
                f"{name} workload SHA256={observed_sha!r}, expected {expected_sha!r}"
            )

    actual_rows = _load_jsonl_rows(run_root / "actual" / "requests.jsonl")
    actual_workload, actual_workload_issues = actual_canonical_workload_integrity(
        rows, actual_rows
    )
    issues.extend(actual_workload_issues)
    actual_by_rid = {str(row.get("rid")): row for row in actual_rows}
    unexpected_radix_eviction_count = 0
    missing_cache_observation_count = 0
    for canonical_row in rows:
        if (
            not session_prefix_prewarm
            and int(canonical_row.get("occurrence_id") or 0) == 0
        ):
            continue
        actual_row = actual_by_rid.get(str(canonical_row.get("rid"))) or {}
        observed = actual_row.get("final_prefix_cache_len")
        if observed is None:
            missing_cache_observation_count += 1
        elif int(observed or 0) <= 0:
            unexpected_radix_eviction_count += 1
    if unexpected_radix_eviction_count:
        issues.append(
            "unexpected radix eviction/cache miss count="
            f"{unexpected_radix_eviction_count}"
        )
    if missing_cache_observation_count:
        issues.append(
            "missing final_prefix_cache_len count="
            f"{missing_cache_observation_count}"
        )

    session_actual_group_violation_count = 0
    session_group_uniqueness_required = bool(
        session_prefix_prewarm
        and str(manifest.get("request_rate", "")).lower() == "inf"
        and int(manifest.get("prompts_per_group") or 0) == 1
    )
    if session_prefix_prewarm:
        group_by_rid = {
            str(row["rid"]): int(row["group_id"])
            for row in rows
        }
        for event in _load_jsonl_rows(run_root / "actual" / "events.jsonl"):
            if event.get("event") != "batch_forward" or event.get("phase") != "end":
                continue
            if str(event.get("mode", "")).upper() != "DECODE":
                continue
            event_rids = [
                str(rid)
                for rid in event.get("rid_list") or []
                if str(rid) in group_by_rid
            ]
            groups = [group_by_rid[rid] for rid in event_rids]
            if len(groups) != len(set(groups)):
                session_actual_group_violation_count += 1
        if session_actual_group_violation_count and session_group_uniqueness_required:
            issues.append(
                "session actual decode batch group multiplicity violations="
                f"{session_actual_group_violation_count}"
            )

        raw_metrics_prewarm = (
            _load_latest_jsonl_row(
                run_root / "raw_sglang" / "client_metrics.jsonl"
            )
            or {}
        ).get("session_prefix_prewarm")
        actual_metrics_prewarm = (
            _load_latest_jsonl_row(run_root / "actual" / "client_metrics.jsonl")
            or {}
        ).get("session_prefix_prewarm")
        required_evidence = {
            "raw": find_event(
                run_root / "raw_sglang" / "raw_events.jsonl",
                "raw_session_prefix_prewarm_e2e",
            )
            or raw_metrics_prewarm,
            "actual": find_event(
                run_root / "actual" / "events.jsonl",
                "actual_session_prefix_prewarm_e2e",
            )
            or actual_metrics_prewarm,
            "hisim": find_event(
                run_root / "hisim_real" / "events.jsonl",
                "hisim_session_prefix_prewarm_end",
            ),
            "hisim_aic": find_event(
                run_root / "hisim_aic" / "events.jsonl",
                "hisim_session_prefix_prewarm_end",
            ),
        }
        for source, evidence in required_evidence.items():
            if not isinstance(evidence, dict):
                issues.append(f"{source} session prefix prewarm evidence is missing")
            elif int(evidence.get("request_count") or 0) != (
                session_prefix_warmup_request_count
            ):
                issues.append(
                    f"{source} session prefix prewarm request count="
                    f"{evidence.get('request_count')}, expected "
                    f"{session_prefix_warmup_request_count}"
                )

    raw_metrics = _load_latest_jsonl_row(
        run_root / "raw_sglang" / "client_metrics.jsonl"
    ) or {}
    raw_rids = raw_metrics.get("rids")
    if isinstance(raw_rids, list) and [str(rid) for rid in raw_rids] != rids:
        issues.append("raw/canonical RID order mismatch")
    client_error_count = 0
    for metrics_path in (
        run_root / "raw_sglang" / "client_metrics.jsonl",
        run_root / "actual" / "client_metrics.jsonl",
    ):
        metrics = _load_latest_jsonl_row(metrics_path) or {}
        errors = metrics.get("errors")
        if isinstance(errors, list):
            client_error_count += sum(bool(str(error or "").strip()) for error in errors)
    if client_error_count:
        issues.append(f"client/OOM error count={client_error_count}")

    acc_path = existing_acc_bench_result_path(run_root)
    if acc_path is not None:
        acc_report = _load_json_file(acc_path) or {}
        acc_sha = (acc_report.get("dataset") or {}).get("workload_sha256")
        consumer_hashes["acc"] = str(acc_sha) if acc_sha else None
        if acc_sha != expected_sha:
            issues.append(
                f"ACC workload SHA256={acc_sha!r}, expected {expected_sha!r}"
            )

    return (
        {
            "path": str(path),
            "workload_sha256": expected_sha,
            "content_sha256": manifest.get("content_sha256"),
            "arrival_base_sha256": manifest.get("arrival_base_sha256"),
            "order_policy": manifest.get("order_policy"),
            "session_prefix_prewarm": session_prefix_prewarm,
            "session_prefix_warmup_request_count": (
                session_prefix_warmup_request_count
            ),
            "num_groups": manifest.get("num_groups"),
            "prompts_per_group": manifest.get("prompts_per_group"),
            "request_count": len(rows),
            **actual_workload,
            "adjacent_same_group_count": adjacent_same_group_count,
            "round_robin_dispatch_mismatch_count": (
                round_robin_dispatch_mismatch_count
            ),
            "unexpected_radix_eviction_count": unexpected_radix_eviction_count,
            "missing_cache_observation_count": missing_cache_observation_count,
            "session_actual_group_violation_count": (
                session_actual_group_violation_count
            ),
            "session_group_uniqueness_required": (
                session_group_uniqueness_required
            ),
            "client_error_count": client_error_count,
            "consumer_workload_sha256": consumer_hashes,
        },
        issues,
    )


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
    expected_gpu_count = parse_gpu_count(expected_cuda_devices)
    expected_topology = model_parallel_topology(os.environ)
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
    expected_aic_strict_distribution = expected_aic_strict_workload_distribution()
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
        workload_integrity = {}
        if is_generated_shared_prefix_scenario(scenario_key):
            point_env, _, _ = build_point_workload_env(
                scenario_key, method_key, pt
            )
            workload_integrity, workload_issues = canonical_workload_integrity(
                run_root, point_env
            )
            point_issues.extend(
                f"canonical_workload: {issue}" for issue in workload_issues
            )
            diagnostics_path = (
                run_root / "compare_aic" / "gsp_workload_diagnostics.json"
            )
            workload_diagnostics = _load_json_file(diagnostics_path) or {}
            if not workload_diagnostics:
                point_issues.append("canonical_workload: batch diagnostics missing")
        else:
            workload_diagnostics = {}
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
            actual_cuda_devices = actual_config.get("cuda_visible_devices")
            actual_gpu_count = parse_gpu_count(actual_cuda_devices)
            if actual_gpu_count != expected_gpu_count:
                point_issues.append(
                    "actual GPU count from CUDA_VISIBLE_DEVICES="
                    f"{actual_cuda_devices!r} is {actual_gpu_count}, expected "
                    f"{expected_gpu_count} from {expected_cuda_devices!r}"
                )
            for field, expected_value in (
                ("tp_size", expected_topology["tp_size"]),
                ("ep_size", expected_topology["ep_size"]),
                ("dp_size", expected_topology["dp_size"]),
                ("sglang_moe_a2a_backend", expected_topology["moe_a2a_backend"]),
                ("sglang_moe_runner_backend", expected_topology["moe_runner_backend"]),
            ):
                if str(actual_config.get(field)) != str(expected_value):
                    point_issues.append(
                        f"actual {field}={actual_config.get(field)!r}, expected {expected_value!r}"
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
            expected_aic_device = os.environ.get("AIC_DEVICE_NAME", "h100_pcie")
            if aic_config.get("device_name") != expected_aic_device:
                point_issues.append(
                    f"AIC device_name={aic_config.get('device_name')!r}, expected {expected_aic_device!r}"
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
            if bool(aic_config.get("strict_workload_distribution", False)) != expected_aic_strict_distribution:
                point_issues.append(
                    "AIC strict_workload_distribution="
                    f"{aic_config.get('strict_workload_distribution')!r}, "
                    f"expected {expected_aic_strict_distribution!r}"
                )
            for field, expected_value in (
                ("tp_size", expected_topology["tp_size"]),
                ("ep_size", expected_topology["ep_size"]),
                ("dp_size", expected_topology["dp_size"]),
                ("sglang_moe_a2a_backend", expected_topology["moe_a2a_backend"]),
                ("sglang_moe_runner_backend", expected_topology["moe_runner_backend"]),
            ):
                if str(aic_config.get(field)) != str(expected_value):
                    point_issues.append(
                        f"AIC {field}={aic_config.get(field)!r}, expected {expected_value!r}"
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
            "canonical_workload": workload_integrity,
            "gsp_workload_diagnostics": workload_diagnostics,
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

def _configured_sweep_ports() -> list[int]:
    ports: list[int] = []
    for name, default in (
        ("PORT", "31020"),
        ("RAW_PORT", "31021"),
        ("ACC_BENCH_REAL_PORT", "31020"),
        ("ACC_BENCH_SIM_PORT", "31022"),
    ):
        value = str(os.environ.get(name, default)).strip()
        if not value:
            continue
        port = int(value)
        if port not in ports:
            ports.append(port)
    return ports


def _port_has_listener(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex((host, port)) == 0


def free_ports():
    ports = _configured_sweep_ports()
    occupied = [port for port in ports if _port_has_listener(port)]
    if occupied:
        raise RuntimeError(
            "Refusing to terminate external processes on occupied sweep ports: "
            + ", ".join(str(port) for port in occupied)
        )
    print(
        "[sweeps] Verified configured sweep ports are free: "
        + ", ".join(str(port) for port in ports)
    )

def run_pipeline(
    scenario_key,
    method_key,
    point_val,
    *,
    mape_use_raw=False,
    raw_lead_ready=False,
    raw_lead_refreshed=False,
    execution_phase="all",
):
    if execution_phase not in EXECUTION_PHASES:
        raise ValueError(f"unsupported execution phase: {execution_phase!r}")
    collection_only = execution_phase == "gpu"
    scenario = SCENARIOS[scenario_key]
    method = METHODS[method_key]
    
    # Setup run directories
    run_name = f"sweep_{scenario_key}_{method_key}_point_{point_val}"
    run_root = COMPARE_ROOT / run_name
    
    env, point_num_prompts, point_request_rate = build_point_workload_env(
        scenario_key, method_key, point_val
    )
    
    env["RUN_ROOT"] = str(run_root)
    env["ACTUAL_DIR"] = str(run_root / "actual")
    env["HISIM_DIR"] = str(run_root / "hisim_real")
    env["COMPARE_DIR"] = str(run_root / "compare_semantic_two_axis")
    env["RAW_DIR"] = str(run_root / "raw_sglang")
    env["MAPE_USE_RAW"] = "1" if mape_use_raw else "0"
    env["HISIM_SWEEP_EXECUTION_PHASE"] = execution_phase
    
    force_recollect = os.environ.get("FORCE_RECOLLECT", "0") == "1"
    existing_actual = actual_data_available(run_root)
    existing_hisim = hisim_replay_available(run_root)
    existing_aic = aic_replay_available(run_root)
    
    actual_stale = is_actual_config_stale(run_root, env)
    if (
        collection_only
        and existing_actual
        and workload_text_validation_applicable(env, phase="actual")
        and not workload_text_guard_matches(run_root, "actual", env)
    ):
        print(
            f"[sweeps] GPU collection invalidated for {run_root.name}: "
            "the actual stream-text guard is missing, failed, or belongs "
            "to another workload."
        )
        actual_stale = True
    aic_stale = is_aic_config_stale(run_root, env)

    if (
        existing_actual
        and os.environ.get("SKIP_COLLECT") == "1"
        and not force_recollect
        and workload_text_validation_applicable(env, phase="actual")
        and not workload_text_guard_matches(run_root, "actual", env)
    ):
        print(
            f"[sweeps] Refusing to reuse {run_root.name}: SKIP_COLLECT=1 but "
            "the actual stream-text guard is missing, failed, or belongs to "
            "another workload. Recollection is required."
        )
        return None

    # Honor an explicit SKIP_COLLECT=1 as a hard no-recollection contract.
    # Config staleness still forces replay/compare regeneration below, but must
    # not silently turn a reuse-only refresh into a physical SGLang collection.
    # FORCE_RECOLLECT remains the sole override for an explicit skip.
    if "SKIP_COLLECT" in os.environ:
        env["SKIP_COLLECT"] = "0" if force_recollect else os.environ["SKIP_COLLECT"]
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

    if method_key == "single_batch":
        env["BATCH_SIZE"] = str(point_val)
        env["GENERATE_BATCH_SIZE"] = str(point_val)
    else:  # rps
        env["REQUEST_RATE"] = str(point_val)
        # Legacy scenarios scale request count with RPS; canonical GSP scenarios
        # keep one fixed request set across points and only scale arrival time.
        env["NUM_PROMPTS"] = str(point_num_prompts)
        # For bench_serving we want to generate prompts of input_len and output_len
        env["RANDOM_INPUT_LEN"] = str(scenario["input_len"])
        env["RANDOM_OUTPUT_LEN"] = str(scenario["output_len"])
        env["GENERATE_INPUT_LEN"] = str(scenario["input_len"])
        env["GENERATE_OUTPUT_LEN"] = str(scenario["output_len"])
        # Configure recommended timing parameters for RPS serving workloads
        env["ACTUAL_SGLANG_CUDA_TIMING_MODE"] = "async"
        # RPS profiler traces are prohibitively large and do not have the same
        # shape-aligned op-breakdown contract as the single-batch probe.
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

    if collection_only:
        # The GPU phase materializes only physical raw/actual artifacts.  Keep
        # every replay, simulator, compare, visualization, and report step for
        # the later CPU phase even when collection was refreshed.  The explicit
        # phase marker tells the shell pipeline that "skip" means "defer", not
        # "reuse and require an already-materialized CPU artifact".
        env["SKIP_REPLAY"] = "1"
        env["SKIP_COMPARE"] = "1"
        env["SKIP_AIC_REPLAY"] = "1"
        env["SKIP_AIC_COMPARE"] = "1"

        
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

        guard_records = record_pipeline_workload_text_guards(
            run_root, env, returncode=res.returncode
        )
        if res.returncode == WORKLOAD_TEXT_RETRY_EXIT_CODE:
            retryable_guard = next(
                (
                    guard
                    for _, guard in guard_records
                    if guard.get("retryable") and not guard.get("passed")
                ),
                None,
            )
            if retryable_guard and advance_workload_content_candidate(run_root, env):
                if not ensure_raw_lead_point(scenario_key, method_key, point_val):
                    print(
                        "[sweeps] Replacement workload failed raw validation; "
                        "the point will not enter HiSim replay."
                    )
                    return None
                return run_pipeline(
                    scenario_key,
                    method_key,
                    point_val,
                    mape_use_raw=mape_use_raw,
                    raw_lead_ready=True,
                    raw_lead_refreshed=True,
                    execution_phase=execution_phase,
                )
            print(
                "[sweeps] Stream-text validation failed without a usable "
                "retryable guard or exhausted the candidate limit."
            )
            print(f"[sweeps] Run log tail:\n" + "\n".join(res.stdout.splitlines()[-40:]))
            return None

        if res.returncode != 0:
            print(f"[sweeps] Error: run_align_pipeline.sh failed with returncode {res.returncode}!")
            print(f"[sweeps] Run log tail:\n" + "\n".join(res.stdout.splitlines()[-40:]))
            return None

        if collection_only:
            collection_issues = []
            if not actual_data_available(run_root):
                collection_issues.append("actual artifacts are incomplete")
            if (
                method_key == "single_batch"
                and actual_torch_profile_enabled(env)
                and not actual_torch_profile_available(run_root)
            ):
                collection_issues.append(
                    "single-batch torch profiler artifacts are incomplete"
                )
            if is_actual_config_stale(run_root, env):
                collection_issues.append(
                    "actual artifacts do not match the current point config"
                )
            if (
                workload_text_validation_applicable(env, phase="actual")
                and not workload_text_guard_matches(run_root, "actual", env)
            ):
                collection_issues.append(
                    "actual stream-text guard is missing or stale"
                )
            if collection_issues:
                print(
                    f"[sweeps] GPU collection validation failed for "
                    f"{run_root.name}: {'; '.join(collection_issues)}"
                )
                return None
            return {
                "schema": "hisim_gpu_collection_point.v1",
                "run_root": str(run_root),
                "ok": True,
            }
        
        # Verify result output
        if not mape_json_path.exists():
            print(f"[sweeps] Error: selected MAPE JSON missing at {mape_json_path}!")
            print(f"[sweeps] Run log tail:\n" + "\n".join(res.stdout.splitlines()[-40:]))
            return None
        if not aic_mape_json_path.exists():
            print(f"[sweeps] Error: selected AIC MAPE JSON missing at {aic_mape_json_path}!")
            print(f"[sweeps] Run log tail:\n" + "\n".join(res.stdout.splitlines()[-40:]))
            return None

        if is_generated_shared_prefix_scenario(scenario_key):
            from gsp_workload_diagnostics import build_diagnostics

            diagnostics = build_diagnostics(
                Path(env["CANONICAL_WORKLOAD_PATH"]),
                run_root / "hisim_real" / "iteration.jsonl",
                run_root / "hisim_aic" / "iteration.jsonl",
            )
            diagnostics_path = run_root / "compare_aic" / "gsp_workload_diagnostics.json"
            diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
            diagnostics_path.write_text(
                json.dumps(diagnostics, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            if gsp_session_group_uniqueness_failed(diagnostics):
                raise RuntimeError(
                    "session prefix workload produced duplicate groups in measured "
                    "decode batches: violation_count="
                    f"{diagnostics.get('session_group_uniqueness_violation_count')}"
                )
        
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


def build_fixed_schedule_batch_diagnostics(
    method_keys,
    scenario_keys,
    sweep_points,
) -> dict:
    records = []
    if "rps" not in method_keys:
        return {
            "schema": "hisim_fixed_schedule_batch_diagnostics.v1",
            "compare_root": str(COMPARE_ROOT),
            "records": records,
        }

    mismatch_keys = (
        "strict_mismatch_count",
        "batch_index_mismatch_count",
        "rank_mismatch_count",
        "mode_mismatch_count",
        "rid_list_mismatch_count",
        "shape_mismatch_count",
        "order_mismatch_count",
    )
    for scenario_key in scenario_keys:
        for pt in sweep_points:
            run_root = COMPARE_ROOT / f"sweep_{scenario_key}_rps_point_{pt}"
            summary_path = run_root / "compare_aic" / "summary.json"
            batch_path = run_root / "compare_aic" / "batch_compare.jsonl"
            if not summary_path.exists() or not batch_path.exists():
                continue
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                batch_rows = [
                    json.loads(line)
                    for line in batch_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            except Exception:
                continue

            actual_count = int(summary.get("actual_batch_count") or 0)
            hisim_count = int(summary.get("hisim_batch_count") or 0)
            exact_schedule = (
                actual_count > 0
                and actual_count == hisim_count
                and all(int(summary.get(key) or 0) == 0 for key in mismatch_keys)
            )
            by_mode = {}
            for mode in ("EXTEND", "DECODE"):
                mode_rows = [row for row in batch_rows if row.get("mode_actual") == mode]
                actual_total = sum(
                    float(row.get("actual_duration_s") or 0.0) for row in mode_rows
                )
                predicted_total = sum(
                    float(row.get("hisim_duration_s") or 0.0) for row in mode_rows
                )
                by_mode[mode] = {
                    "batch_count": len(mode_rows),
                    "actual_total_s": actual_total,
                    "aic_total_s": predicted_total,
                    "total_mape_percent": (
                        abs(predicted_total - actual_total) / actual_total * 100.0
                        if exact_schedule and actual_total > 0
                        else None
                    ),
                    "aic_over_actual_ratio": (
                        predicted_total / actual_total
                        if exact_schedule and actual_total > 0
                        else None
                    ),
                }

            actual_total = float(summary.get("actual_total_batch_time_s") or 0.0)
            predicted_total = float(summary.get("hisim_total_batch_time_s") or 0.0)
            records.append(
                {
                    "scenario": scenario_key,
                    "point": pt,
                    "exact_schedule": exact_schedule,
                    "semantic_status": "exact" if exact_schedule else "mismatch",
                    "actual_batch_count": actual_count,
                    "aic_batch_count": hisim_count,
                    "mismatch_counts": {
                        key: int(summary.get(key) or 0) for key in mismatch_keys
                    },
                    "batch_total_mape_percent": (
                        abs(predicted_total - actual_total) / actual_total * 100.0
                        if exact_schedule and actual_total > 0
                        else None
                    ),
                    "batch_aic_over_actual_ratio": (
                        predicted_total / actual_total
                        if exact_schedule and actual_total > 0
                        else None
                    ),
                    "modes": by_mode,
                }
            )
    return {
        "schema": "hisim_fixed_schedule_batch_diagnostics.v1",
        "compare_root": str(COMPARE_ROOT),
        "records": records,
    }


def generate_fixed_schedule_batch_markdown(summary: dict) -> str:
    records = summary.get("records") or []
    if not records:
        return "`N/A`: fixed-schedule batch diagnostics are not available.\n\n"
    md = "#### Auxiliary Fixed-Schedule Batch Timing\n\n"
    md += (
        "This auxiliary view fixes the real batch count, mode, rid list, shape, and "
        "order, then compares only AIC batch durations. It is an operator/timing "
        "control experiment, not request-level accuracy; TTFT, TPOT, E2E, throughput, "
        "and request-level MAPE are intentionally excluded.\n\n"
    )
    md += (
        "| Scenario | Point | Batch total | AIC/actual | EXTEND | DECODE | Semantic |\n"
    )
    md += "|:---|---:|---:|---:|---:|---:|:---|\n"
    records = sorted(
        records,
        key=lambda row: (
            float(row.get("batch_total_mape_percent"))
            if is_finite_number(row.get("batch_total_mape_percent"))
            else float("-inf")
        ),
        reverse=True,
    )
    for row in records:
        modes = row.get("modes") or {}
        ratio = row.get("batch_aic_over_actual_ratio")
        ratio_cell = "`N/A`" if not is_finite_number(ratio) else f"`{float(ratio):.3f}x`"
        md += (
            f"| {SCENARIOS[row['scenario']]['name']} | `{row['point']}` | "
            f"{_fmt_mape_percent(row.get('batch_total_mape_percent'))} | "
            f"{ratio_cell} | "
            f"{_fmt_mape_percent((modes.get('EXTEND') or {}).get('total_mape_percent'))} | "
            f"{_fmt_mape_percent((modes.get('DECODE') or {}).get('total_mape_percent'))} | "
            f"`{row.get('semantic_status', 'N/A')}` |\n"
        )
    return md + "\n"


def generate_acc_timing_impact_markdown(
    acc_results: dict,
    hisim_results: dict,
    aic_server_results: dict,
    method_key: str,
    scenario_keys,
    sweep_points,
) -> str:
    rows = []
    for scenario_key in scenario_keys:
        for pt in sweep_points:
            aic_run = acc_reference_result(
                acc_results,
                aic_server_results,
                method_key,
                scenario_key,
                pt,
            )
            no_aic_run = (
                hisim_results.get(method_key, {})
                .get(scenario_key, {})
                .get(str(pt))
            )
            aic_mape = (aic_run or {}).get("mean_mape_percent")
            no_aic_mape = (no_aic_run or {}).get("mean_mape_percent")
            if not is_finite_number(aic_mape) and not is_finite_number(no_aic_mape):
                continue
            delta = (
                float(aic_mape) - float(no_aic_mape)
                if is_finite_number(aic_mape) and is_finite_number(no_aic_mape)
                else None
            )
            rows.append((scenario_key, pt, aic_mape, no_aic_mape, delta))
    if not rows:
        return "`N/A`: ACC timing-impact diagnostics are not available.\n\n"

    no_aic_label = (
        "ACC with actual batch durations"
        if method_key == "rps"
        else "Raw vs non-AIC server replay"
    )
    md = "#### ACC AIC Timing Impact\n\n"
    md += (
        f"The `{no_aic_label}` column is the non-AIC line already used by the ACC "
        "report. The signed delta is a routing signal for investigation, not an "
        "additive error decomposition.\n\n"
    )
    md += (
        f"| Scenario | Point | ACC HiSim+AIC | {no_aic_label} | Signed delta |\n"
    )
    md += "|:---|---:|---:|---:|---:|\n"
    rows.sort(
        key=lambda item: float(item[2]) if is_finite_number(item[2]) else float("-inf"),
        reverse=True,
    )
    for scenario_key, pt, aic_mape, no_aic_mape, delta in rows:
        delta_cell = (
            "`N/A`" if not is_finite_number(delta) else f"`{float(delta):+.2f} pp`"
        )
        md += (
            f"| {SCENARIOS[scenario_key]['name']} | `{pt}` | "
            f"{_fmt_mape_percent(aic_mape)} | {_fmt_mape_percent(no_aic_mape)} | "
            f"{delta_cell} |\n"
        )
    return md + "\n"


TRACE_CORE_MISMATCH_KEYS = (
    "strict_mismatch_count",
    "batch_index_mismatch_count",
    "rank_mismatch_count",
    "mode_mismatch_count",
    "rid_list_mismatch_count",
    "shape_mismatch_count",
    "order_mismatch_count",
    "output_length_mismatch_count",
)


def _trace_core_status(summary: dict) -> str:
    actual_count = int(summary.get("actual_batch_count") or 0)
    hisim_count = int(summary.get("hisim_batch_count") or 0)
    exact = (
        actual_count > 0
        and actual_count == hisim_count
        and all(int(summary.get(key) or 0) == 0 for key in TRACE_CORE_MISMATCH_KEYS)
    )
    return "exact" if exact else "mismatch"


def _duration_source_label(summary: dict) -> str:
    counts = summary.get("actual_batch_duration_source_counts") or {}
    if not isinstance(counts, dict) or not counts:
        return "N/A"
    return ", ".join(f"{key}:{value}" for key, value in sorted(counts.items()))


def generate_trace_semantic_health_markdown(
    method_key: str,
    scenario_keys,
    sweep_points,
) -> str:
    rows = []
    for scenario_key in scenario_keys:
        for pt in sweep_points:
            run_root = COMPARE_ROOT / f"sweep_{scenario_key}_{method_key}_point_{pt}"
            summaries = {}
            for label, compare_dir in (
                ("HiSim", "compare_semantic_two_axis"),
                ("AIC", "compare_aic"),
            ):
                path = run_root / compare_dir / "summary.json"
                if path.exists():
                    try:
                        summaries[label] = json.loads(path.read_text(encoding="utf-8"))
                    except Exception:
                        pass
            if not summaries:
                continue
            base = summaries.get("HiSim") or summaries.get("AIC") or {}
            rows.append((scenario_key, pt, summaries, _duration_source_label(base)))
    if not rows:
        return "`N/A`: trace semantic diagnostics are not available.\n\n"

    md = "#### Trace Semantic Health\n\n"
    md += (
        "This table checks whether replay reproduces batch count, mode, rid list, "
        "shape, order, rank, and output length. Predictor child-event observability "
        "warnings are not treated as scheduler mismatches. Request-level replay MAPE "
        "is intentionally omitted because it is not the ACC metric contract.\n\n"
    )
    md += (
        "| Scenario | Point | HiSim batches | HiSim core semantic | AIC batches | "
        "AIC core semantic | Actual timing source |\n"
    )
    md += "|:---|---:|---:|:---|---:|:---|:---|\n"
    for scenario_key, pt, summaries, duration_source in rows:
        hisim = summaries.get("HiSim") or {}
        aic = summaries.get("AIC") or {}
        hisim_batches = (
            f"{int(hisim.get('actual_batch_count') or 0)}/"
            f"{int(hisim.get('hisim_batch_count') or 0)}"
            if hisim
            else "N/A"
        )
        aic_batches = (
            f"{int(aic.get('actual_batch_count') or 0)}/"
            f"{int(aic.get('hisim_batch_count') or 0)}"
            if aic
            else "N/A"
        )
        md += (
            f"| {SCENARIOS[scenario_key]['name']} | `{pt}` | `{hisim_batches}` | "
            f"`{_trace_core_status(hisim) if hisim else 'N/A'}` | `{aic_batches}` | "
            f"`{_trace_core_status(aic) if aic else 'N/A'}` | `{duration_source}` |\n"
        )
    return md + "\n"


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


def acc_bench_result_matches_raw_lead(
    run_root: Path, report: dict, workload_env: dict | None = None
) -> bool:
    artifacts = report.get("artifacts") or {}
    raw_path = str(run_root / "raw_sglang" / "client_metrics.jsonl")
    dataset_path = str(run_root / "bench_serving_dataset.jsonl")
    raw_artifact = artifacts.get("raw_output_jsonl") or artifacts.get("real_output_jsonl")
    dataset = report.get("dataset") or {}
    if str(raw_artifact) != raw_path or str(dataset.get("path")) != dataset_path:
        return False
    expected_workload_sha = workload_sha256(Path(dataset_path))
    if workload_env and workload_env.get("CANONICAL_WORKLOAD_PATH") and not expected_workload_sha:
        return False
    if expected_workload_sha and dataset.get("workload_sha256") != expected_workload_sha:
        return False
    if (
        workload_env
        and workload_env.get("CANONICAL_WORKLOAD_PATH")
        and not workload_manifest_matches_env(Path(dataset_path), workload_env)
    ):
        return False
    if workload_env:
        if (
            not workload_env.get("CANONICAL_WORKLOAD_PATH")
            and str(dataset.get("token_base"))
            != str(workload_env.get("GENERATE_TOKEN_BASE", "1000"))
        ):
            return False
        if not workload_text_guard_matches(run_root, "raw", workload_env):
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


def acc_bench_workload(
    method_key: str,
    point_val: int,
    *,
    scenario_key: str | None = None,
) -> tuple[int, float]:
    if method_key == "single_batch":
        return int(point_val), float("inf")
    if scenario_key is not None and is_generated_shared_prefix_scenario(scenario_key):
        num_prompts, _, _ = generated_shared_prefix_shape(
            scenario_key, method_key, point_val
        )
        return num_prompts, float(point_val)
    return min(120, max(30, int(point_val * 30))), float(point_val)


def run_acc_bench_point(scenario_key: str, method_key: str, point_val: int) -> dict | None:
    scenario = SCENARIOS[scenario_key]
    run_root = COMPARE_ROOT / f"sweep_{scenario_key}_{method_key}_point_{point_val}"
    result_path = acc_bench_result_path(run_root)
    existing_result_path = existing_acc_bench_result_path(run_root)
    force_recollect = os.environ.get("FORCE_RECOLLECT", "0") == "1"
    force_acc = env_enabled("FORCE_ACC_BENCH")
    hisim_only = env_enabled("ACC_BENCH_HISIM_ONLY")

    env, _, _ = build_point_workload_env(scenario_key, method_key, point_val)
    env["RUN_ROOT"] = str(run_root)
    env["WORKLOAD_MODE"] = "bench_serving"
    env["GENERATE_INPUT_LEN"] = str(scenario["input_len"])
    env["GENERATE_OUTPUT_LEN"] = str(scenario["output_len"])
    env["GENERATE_SHARED_PREFIX_LEN"] = str(scenario["prefix_len"])
    num_prompts, request_rate = acc_bench_workload(
        method_key, point_val, scenario_key=scenario_key
    )

    if existing_result_path and not force_recollect and not force_acc:
        with existing_result_path.open("r", encoding="utf-8") as f:
            existing_report = json.load(f)
        if acc_bench_result_matches_raw_lead(run_root, existing_report, env):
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
    reuse_raw_enabled = (
        env_enabled("ACC_BENCH_REUSE_RAW", "1")
        and not env_enabled("ACC_BENCH_FORCE_RAW", "0")
    )
    if reuse_raw_enabled:
        reuse_raw_path = reusable_raw_sglang_metrics_path(
            run_root,
            input_len=int(scenario["input_len"]),
            output_len=int(scenario["output_len"]),
            num_prompts=num_prompts,
            workload_path=(
                Path(env["CANONICAL_WORKLOAD_PATH"])
                if env.get("CANONICAL_WORKLOAD_PATH")
                else None
            ),
            workload_env=env,
        )
    explicit_reuse_raw = (
        os.environ.get("ACC_BENCH_REUSE_RAW") == "1"
        and not env_enabled("ACC_BENCH_FORCE_RAW", "0")
        and not force_recollect
    )
    if explicit_reuse_raw and reuse_raw_path is None:
        candidate = run_root / "raw_sglang" / "client_metrics.jsonl"
        candidate_dataset = raw_lead_dataset_path(run_root)
        canonical_required = bool(env.get("CANONICAL_WORKLOAD_PATH"))
        if (
            not canonical_required
            and not workload_text_validation_applicable(env, phase="raw")
            and candidate.is_file()
            and candidate.stat().st_size > 0
            and candidate_dataset is not None
        ):
            reuse_raw_path = candidate
            print(
                "[sweeps] Reusing canonical raw metrics under explicit "
                f"ACC_BENCH_REUSE_RAW=1 despite legacy metadata: {candidate}"
            )
        else:
            print(
                "[sweeps] ACC raw baseline is unavailable and physical real "
                "collection is disabled by explicit ACC_BENCH_REUSE_RAW=1."
            )
            return None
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
    if env.get("CANONICAL_WORKLOAD_PATH"):
        cmd.extend(
            [
                "--workload-path",
                env["CANONICAL_WORKLOAD_PATH"],
                "--order-policy",
                env["GSP_ORDER_POLICY"],
                "--num-groups",
                env["GSP_NUM_GROUPS"],
                "--prompts-per-group",
                env["GSP_PROMPTS_PER_GROUP"],
                "--content-seed",
                env["GSP_CONTENT_SEED"],
                "--order-seed",
                env["GSP_ORDER_SEED"],
                "--arrival-seed",
                env["GSP_ARRIVAL_SEED"],
            ]
        )
    if (
        is_generated_shared_prefix_scenario(scenario_key)
        and env.get("GSP_SESSION_PREFIX_PREWARM") == "1"
    ):
            cmd.extend(
                [
                    "--session-prefix-prewarm",
                    "--session-prefix-warmup-rid-prefix",
                    env["GSP_SESSION_PREFIX_WARMUP_RID_PREFIX"],
                ]
            )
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


def _fmt_mape_percent(value) -> str:
    return "`N/A`" if not is_finite_number(value) else f"`{float(value):.2f}%`"


def _fmt_count(value) -> str:
    return "`N/A`" if not is_finite_number(value) else f"`{int(value)}`"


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


def load_single_batch_profile_operator_signal(
    run_root: Path,
    *,
    request_count: int,
) -> dict | None:
    """Build a per-request operator gap from profiled GPU kernels and AIC ops.

    Single-batch trace collection can intentionally run without CUDA-event batch
    timing.  In that case ``batch_compare.actual_duration_s`` is host wall time
    and must not drive the top-level operator contribution.  The op-breakdown
    artifact has a like-for-like GPU view instead: AIC-aligned SGLang profiler
    kernels versus captured AIC operator latency.
    """
    path = (
        run_root
        / "compare_aic"
        / "op_breakdown_visual"
        / "aic_sglang_op_breakdown.json"
    )
    if request_count <= 0 or not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None

    sglang_stages = _safe_nested(data, "sglang", "stages") or {}
    aic_stages = _safe_nested(data, "aic", "stages") or {}
    stage_details = {}
    sglang_total_ms = 0.0
    aic_total_ms = 0.0
    for stage in ("prefill_sum", "decode_avg_per_token"):
        sglang = sglang_stages.get(stage) or {}
        aic = aic_stages.get(stage) or {}
        sglang_ms = sglang.get("aic_aligned_total_ms")
        aic_ms = aic.get("total_ms")
        if not is_finite_number(sglang_ms) or not is_finite_number(aic_ms):
            continue

        weight = 1
        if stage == "decode_avg_per_token":
            sglang_weight = sglang.get("decode_weight")
            aic_weight = aic.get("decode_weight")
            if (
                not is_finite_number(sglang_weight)
                or not is_finite_number(aic_weight)
                or int(sglang_weight) <= 0
                or int(sglang_weight) != int(aic_weight)
            ):
                return None
            weight = int(sglang_weight)

        weighted_sglang_ms = float(sglang_ms) * weight
        weighted_aic_ms = float(aic_ms) * weight
        sglang_total_ms += weighted_sglang_ms
        aic_total_ms += weighted_aic_ms
        stage_details[stage] = {
            "weight": weight,
            "sglang_ms": float(sglang_ms),
            "aic_ms": float(aic_ms),
            "sglang_weighted_ms": weighted_sglang_ms,
            "aic_weighted_ms": weighted_aic_ms,
            "aic_minus_sglang_weighted_ms": weighted_aic_ms
            - weighted_sglang_ms,
        }

    if not stage_details:
        return None
    signed_gap_per_request_ms = (aic_total_ms - sglang_total_ms) / request_count
    return {
        "operator_contribution_source": (
            "torch_profiler_gpu_kernel+aic_op_breakdown"
        ),
        "operator_profile_request_count": request_count,
        "operator_profile_sglang_total_per_request_ms": (
            sglang_total_ms / request_count
        ),
        "operator_profile_aic_total_per_request_ms": aic_total_ms / request_count,
        "operator_profile_gap_per_request_signed_ms": signed_gap_per_request_ms,
        "operator_gap_per_request_abs_ms": abs(signed_gap_per_request_ms),
        "operator_profile_stage_details": stage_details,
        "operator_profile_artifact": str(path),
    }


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
        "matched_request_count": serving.get("matched_request_count"),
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
        "trace_actual_vs_prediction_mean_mape_percent": _mean_or_none(
            actual_vs_pred_vals
        ),
    }


def build_sweep_error_attribution_summary(
    method_keys,
    scenario_keys,
    sweep_points,
    *,
    acc_results: dict | None = None,
    aic_server_results: dict | None = None,
) -> dict:
    acc_results = acc_results or load_existing_acc_bench_results(
        method_keys,
        scenario_keys,
        sweep_points,
    )
    if aic_server_results is None:
        _, aic_server_results = load_acc_report_series(
            method_keys,
            scenario_keys,
            sweep_points,
        )
    records: list[dict] = []
    aggregates: list[dict] = []
    for method_key in method_keys:
        for scenario_key in scenario_keys:
            for pt in sweep_points:
                run_root = COMPARE_ROOT / f"sweep_{scenario_key}_{method_key}_point_{pt}"
                acc_reference = acc_reference_result(
                    acc_results,
                    aic_server_results,
                    method_key,
                    scenario_key,
                    pt,
                )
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
                            "acc_mean_mape_percent": (
                                (acc_reference or {}).get("mean_mape_percent")
                            ),
                            "acc_metric_mape_percent": {
                                key: (value or {}).get("mape_percent")
                                for key, value in ((acc_reference or {}).get("metrics") or {}).items()
                                if isinstance(value, dict)
                            },
                        }
                    )
                    if method_key == "single_batch":
                        row["operator_host_batch_gap_per_request_abs_ms"] = row.get(
                            "operator_gap_per_request_abs_ms"
                        )
                        profile_signal = None
                        if row.get("prediction") == "hisim_aic":
                            request_count = row.get("matched_request_count")
                            if not is_finite_number(request_count) or int(request_count) <= 0:
                                request_count = pt
                            profile_signal = load_single_batch_profile_operator_signal(
                                run_root,
                                request_count=int(request_count),
                            )
                        if profile_signal:
                            row.update(profile_signal)
                        elif row.get("operator_batch_duration_reliability") == "host_timing_only":
                            row["operator_gap_per_request_abs_ms"] = None
                            row["operator_contribution_source"] = (
                                "unavailable_host_batch_timing_excluded"
                            )
                    elif row.get("operator_batch_duration_reliability"):
                        row["operator_contribution_source"] = (
                            f"batch_compare:{row['operator_batch_duration_reliability']}"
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
                        "trace_actual_vs_prediction_mean_mape_percent": _mean_or_none(
                            [
                                r.get("trace_actual_vs_prediction_mean_mape_percent")
                                for r in rows
                            ]
                        ),
                        "acc_mean_mape_percent": _mean_or_none(
                            [r.get("acc_mean_mape_percent") for r in rows]
                        ),
                    }
                )

    return {
        "schema": "hisim_sweep_error_attribution.v2",
        "compare_root": str(COMPARE_ROOT),
        "records": records,
        "aggregates": aggregates,
    }


def layer_contribution_predictions() -> tuple[tuple[str, str], ...]:
    return (("hisim_aic", "AIC-HiSim"),)


def generate_per_point_layer_markdown(summary: dict, method_keys, scenario_keys, sweep_points) -> str:
    records = summary.get("records") or []
    if not records:
        return ""
    md = "## ACC-Driven Per-Point Diagnostic Signals\n\n"
    md += (
        "`ACC MAPE` is loaded from the same artifact and metric contract as "
        "`sweep_acc_report.md`. The remaining columns are absolute diagnostic evidence; "
        "they are not normalized into invented contribution percentages and are not "
        "summed into an error equation. Rows show AIC-HiSim diagnostics only.\n\n"
    )
    if "single_batch" in method_keys:
        md += (
            "For single-batch points, `Operator gap (profile GPU)` is computed from "
            "AIC-aligned Torch Profiler CUDA-kernel totals versus the captured AIC "
            "op breakdown: `abs(AIC - SGLang) / request`, with decode reconstructed "
            "from `decode_avg_per_token * decode_weight`. Host-only batch timing is "
            "explicitly excluded from this signal.\n\n"
        )
    for method_key in method_keys:
        md += f"### {method_key.replace('_', ' ').title()}\n\n"
        header_cells = [
            "Scenario",
            "Point",
            "ACC MAPE",
            "Raw/actual TTFT delta ms",
        ]
        if method_key != "single_batch":
            header_cells.append("Serving boundary residual ms")
        header_cells.extend(
            [
                "Queue admission ms",
                "AIC timing gap/request ms",
                "AIC interpolation misses",
                "AIC OOM warnings",
            ]
        )
        align_cells = [":---"] + ["---:"] * (len(header_cells) - 1)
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
                float(item[2].get("acc_mean_mape_percent"))
                if is_finite_number(item[2].get("acc_mean_mape_percent"))
                else float("-inf")
            ),
            reverse=True,
        )
        if not contribution_rows:
            md += "| `N/A` | " + " | ".join("`N/A`" for _ in header_cells[1:]) + " |\n"
        for scenario_key, pt, row in contribution_rows:
            row_cells = [
                SCENARIOS[scenario_key]["name"],
                f"`{pt}`",
                _fmt_mape_percent(row.get("acc_mean_mape_percent")),
                _fmt_ms(row.get("test_jitter_ttft_abs_ms")),
            ]
            if method_key != "single_batch":
                row_cells.append(_fmt_ms(row.get("serving_residual_abs_ms")))
            row_cells.extend(
                [
                    _fmt_ms(row.get("scheduling_queue_admission_ms")),
                    _fmt_ms(row.get("operator_gap_per_request_abs_ms")),
                    _fmt_count(row.get("operator_aic_skipping_interpolation_count")),
                    _fmt_count(row.get("operator_aic_oom_warning_count")),
                ]
            )
            md += "| " + " | ".join(row_cells) + " |\n"
        md += "\n"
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


def load_acc_report_series(
    target_methods,
    target_scenarios,
    sweep_points,
) -> tuple[dict, dict]:
    """Load the exact non-AIC and AIC series used by the ACC report."""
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
    return hisim_plot_results, aic_server_results


def acc_reference_result(
    acc_results: dict,
    aic_server_results: dict,
    method_key: str,
    scenario_key: str,
    point: int,
) -> dict | None:
    """Return the same primary AIC accuracy payload selected by the ACC report."""
    if acc_bench_applies_to_method(method_key):
        run = acc_results.get(method_key, {}).get(scenario_key, {}).get(str(point))
        if run:
            return run
    return aic_server_results.get(method_key, {}).get(scenario_key, {}).get(str(point))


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
    hisim_plot_results, aic_server_results = load_acc_report_series(
        target_methods,
        target_scenarios,
        sweep_points,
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
        "This report explains the ACC result; it does not define a second accuracy "
        "contract. Every top-level MAPE below is loaded from the same artifact used "
        "by `sweep_acc_report.md`. Trace replay, client-envelope projection, and "
        "fixed-schedule request metrics are secondary evidence only and are excluded "
        "from top-level accuracy.\n\n"
    )
    recovered_actual_points = []
    for method_key in target_methods:
        for scenario_key in target_scenarios:
            for pt in sweep_points:
                run_root = COMPARE_ROOT / f"sweep_{scenario_key}_{method_key}_point_{pt}"
                if (run_root / "actual" / "recovery_manifest.json").exists():
                    recovered_actual_points.append(run_root.name)
    if recovered_actual_points:
        md_content += "## Artifact Freshness and Recovery\n\n"
        md_content += (
            "The current replay, compare, ACC simulation, and operator-breakdown "
            "artifacts were regenerated without a physical actual/raw recollection. "
            "For the points below, collection startup failures had removed a subset "
            "of actual JSONL files; they were reconstructed from the same point's "
            "preserved semantic compare rows, batch compare rows, exact stdout "
            "summary, client-envelope trace, and torch-profile manifest. No data from "
            "a different workload or measurement run was substituted.\n\n"
        )
        for name in recovered_actual_points:
            md_content += f"- `{name}`\n"
        md_content += "\n"
    acc_results = load_existing_acc_bench_results(
        target_methods,
        target_scenarios,
        sweep_points,
    )
    hisim_acc_results, aic_server_results = load_acc_report_series(
        target_methods,
        target_scenarios,
        sweep_points,
    )

    fixed_schedule_summary = None
    old_fixed_path = report_output_path("sweep_actual_schedule_aic_diagnostics.json")
    new_fixed_path = report_output_path("sweep_fixed_schedule_batch_diagnostics.json")
    if old_fixed_path.exists():
        old_fixed_path.unlink()
    if "rps" in target_methods:
        fixed_schedule_summary = build_fixed_schedule_batch_diagnostics(
            target_methods,
            target_scenarios,
            sweep_points,
        )
        new_fixed_path.write_text(
            json.dumps(fixed_schedule_summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    elif new_fixed_path.exists():
        new_fixed_path.unlink()

    attribution_summary = build_sweep_error_attribution_summary(
        target_methods,
        target_scenarios,
        sweep_points,
        acc_results=acc_results,
        aic_server_results=aic_server_results,
    )
    summary_path = report_output_path("sweep_error_attribution_summary.json")
    summary_path.write_text(
        json.dumps(attribution_summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    stale_outputs = [
        report_output_path("sweep_diagnostic_contribution_pie.png"),
        report_output_path("sweep_diagnostic_layer_stack.png"),
        report_output_path("single_batch_client_projection_diagnostic_sweep.png"),
        report_output_path("rps_client_projection_diagnostic_sweep.png"),
        report_output_path("single_batch_actual_hisim_sweep.png"),
        report_output_path("rps_actual_hisim_sweep.png"),
    ]
    for path in stale_outputs:
        if path.exists():
            try:
                path.unlink()
            except OSError:
                pass

    md_content += "## ACC Accuracy Reference\n\n"
    md_content += (
        "These tables are generated with the same selection logic as the ACC report: "
        "RPS uses real `bench_serving` versus free-schedule HiSim+AIC simulation; "
        "single batch uses `/generate` raw versus HiSim+AIC server replay.\n\n"
    )
    for method_key in target_methods:
        md_content += generate_acc_mape_markdown_table(
            acc_results,
            hisim_acc_results,
            aic_server_results,
            method_key,
            sweep_points,
            target_scenarios=target_scenarios,
        )

    md_content += generate_per_point_layer_markdown(
        attribution_summary,
        target_methods,
        target_scenarios,
        sweep_points,
    )

    for method_key in target_methods:
        md_content += f"## {method_key.replace('_', ' ').title()} Diagnostics\n\n"

        md_content += "### Layer 1: Measurement Repeatability\n\n"
        md_content += (
            "Raw-vs-actual differences estimate the physical repeatability/noise floor "
            "of the real benchmark. They do not replace the ACC baseline.\n\n"
        )
        jitter_table = generate_raw_actual_diagnostic_table(
            method_key,
            target_scenarios,
            sweep_points,
        )
        md_content += jitter_table if jitter_table else "`N/A`: raw-vs-actual diagnostics are not available.\n\n"

        md_content += "### Layer 2: ACC Scheduler and Client Baseline\n\n"
        md_content += (
            "This is the non-AIC line from the ACC report. For RPS it runs the same "
            "free-schedule simulation with actual batch durations, isolating scheduler "
            "and client accounting before AIC timing is introduced.\n\n"
        )
        if results_have_method_data(
            hisim_acc_results,
            method_key,
            target_scenarios,
            sweep_points,
        ):
            md_content += generate_mape_markdown_table(
                hisim_acc_results,
                method_key,
                sweep_points,
                target_scenarios=target_scenarios,
                mape_use_raw=True,
                pair_label=(
                    "ACC Raw vs HiSim with Actual Batch Durations"
                    if method_key == "rps"
                    else "/generate Raw vs Non-AIC HiSim Server Replay"
                ),
            )
            md_content += "\n"
        else:
            md_content += "`N/A`: non-AIC ACC baseline is not available.\n\n"

        md_content += "### Layer 3: AIC Timing Impact on ACC\n\n"
        md_content += generate_acc_timing_impact_markdown(
            acc_results,
            hisim_acc_results,
            aic_server_results,
            method_key,
            target_scenarios,
            sweep_points,
        )

        md_content += "### Layer 4: Trace and Semantic Validation\n\n"
        md_content += generate_trace_semantic_health_markdown(
            method_key,
            target_scenarios,
            sweep_points,
        )
        if method_key == "rps" and fixed_schedule_summary:
            md_content += generate_fixed_schedule_batch_markdown(
                fixed_schedule_summary
            )

        md_content += "### Layer 5: Operator Timing Attribution\n\n"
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
    parser.add_argument(
        "--scenario",
        type=str,
        default=None,
        choices=sorted(SCENARIOS),
        help="Scenario to run.",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        choices=sorted(SCENARIOS),
        help="Configured scenario set to run.",
    )
    parser.add_argument("--method", type=str, default=None, choices=["single_batch", "rps"], help="Method to run (single_batch or rps).")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        choices=["single_batch", "rps"],
        help="Configured method set to run.",
    )
    parser.add_argument("--point", type=int, default=None, help="Sweep point value (e.g. Batch Size or RPS).")
    parser.add_argument(
        "--points",
        nargs="+",
        type=int,
        default=None,
        help="Configured sweep point set to run.",
    )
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
    parser.add_argument(
        "--execution-phase",
        choices=EXECUTION_PHASES,
        default="all",
        help=(
            "Execution stage: all keeps the legacy per-point pipeline; "
            "gpu collects raw/actual artifacts only; cpu reuses physical "
            "artifacts and runs replay, simulation, compare, and reports."
        ),
    )
    args = parser.parse_args()
    try:
        apply_execution_phase_contract(args.execution_phase, os.environ)
        validate_model_parallel_config(os.environ)
        validate_parallel_sweep_config(os.environ)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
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
    if args.execution_phase != "all" and (
        args.report_only or args.op_breakdown_only
    ):
        parser.error(
            "--execution-phase gpu/cpu cannot be combined with "
            "--report-only or --op-breakdown-only"
        )
    for singular, plural in (
        ("scenario", "scenarios"),
        ("method", "methods"),
        ("point", "points"),
    ):
        if getattr(args, singular) is not None and getattr(args, plural) is not None:
            parser.error(f"--{singular} and --{plural} are mutually exclusive")
    if args.points is not None and (
        any(point <= 0 for point in args.points)
        or len(args.points) != len(set(args.points))
    ):
        parser.error("--points must contain unique positive integers")
    if args.scenarios is not None and len(args.scenarios) != len(set(args.scenarios)):
        parser.error("--scenarios must not contain duplicates")
    if args.methods is not None and len(args.methods) != len(set(args.methods)):
        parser.error("--methods must not contain duplicates")
    run_debug_chain = args.chain == "acc-debug"
    run_acc_chain = args.chain in ("acc", "acc-debug")
    if run_acc_chain and env_enabled("SKIP_ACC_BENCH"):
        run_acc_chain = False
    
    # Check if a custom target set is specified.
    has_custom_target = any(
        value is not None
        for value in (
            args.scenario,
            args.scenarios,
            args.method,
            args.methods,
            args.point,
            args.points,
        )
    )
    
    if not args.pilot and not args.full and not has_custom_target and not args.op_breakdown_only and not args.report_only:
        print("Please specify --pilot, --full, --report-only, --op-breakdown-only, --acc-bench-only with a target, or at least one custom target option.")
        sys.exit(1)
        
    if has_custom_target:
        sweep_points = (
            list(args.points)
            if args.points is not None
            else [args.point]
            if args.point is not None
            else [1, 2, 4, 8, 16, 24, 32]
        )
        target_scenarios = (
            list(args.scenarios)
            if args.scenarios is not None
            else [args.scenario]
            if args.scenario is not None
            else list(SCENARIOS)
        )
        target_methods = (
            list(args.methods)
            if args.methods is not None
            else [args.method]
            if args.method is not None
            else ["single_batch", "rps"]
        )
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
        target_scenarios = list(SCENARIOS)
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

    if args.execution_phase == "gpu":
        failures = []
        print(
            "[sweeps] GPU phase order: materialize raw lead and actual "
            "artifacts for every selected point; defer all replay/simulation/"
            "compare/report work."
        )
        for method_key in target_methods:
            for scenario_key in target_scenarios:
                for pt in sweep_points:
                    raw_lead_ready = ensure_raw_lead_point(
                        scenario_key,
                        method_key,
                        pt,
                    )
                    if not raw_lead_ready:
                        failures.append(
                            (scenario_key, method_key, pt, "raw_lead")
                        )
                        continue
                    collection = run_pipeline(
                        scenario_key,
                        method_key,
                        pt,
                        mape_use_raw=args.MAPE_use_raw,
                        raw_lead_ready=True,
                        execution_phase="gpu",
                    )
                    if not collection:
                        failures.append(
                            (scenario_key, method_key, pt, "actual")
                        )
        if failures:
            print(
                f"[sweeps] GPU collection phase failed for "
                f"{len(failures)} point stages: {failures}"
            )
            raise SystemExit(1)
        print("[sweeps] GPU collection phase completed successfully.")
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
        db_path.write_text(
            json.dumps(results, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        aic_db_path.write_text(
            json.dumps(aic_results, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        acc_db_path.write_text(
            json.dumps(acc_results, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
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
                    point_workload_env, _, _ = build_point_workload_env(
                        scenario_key, method_key, pt
                    )
                    num_prompts, _ = acc_bench_workload(
                        method_key, pt, scenario_key=scenario_key
                    )
                    raw_lead_was_ready = raw_lead_available(
                        run_root,
                        method_key,
                        input_len=int(scenario["input_len"]),
                        output_len=int(scenario["output_len"]),
                        num_prompts=num_prompts,
                        workload_path=(
                            run_root / "bench_serving_dataset.jsonl"
                            if is_generated_shared_prefix_scenario(scenario_key)
                            else None
                        ),
                        workload_env=point_workload_env,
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
                    temp_env, _, _ = build_point_workload_env(
                        scenario_key, method_key, pt
                    )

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
                            execution_phase=args.execution_phase,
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
    if failures and args.execution_phase == "cpu":
        raise SystemExit(1)
        
if __name__ == "__main__":
    main()
