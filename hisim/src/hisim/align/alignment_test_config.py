#!/usr/bin/env python3
"""Discover, create, validate, and resolve alignment sweep test conditions."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


SCHEMA_VERSION = 1
CONFIG_FILENAME = "alignment_test.toml"
RESOLVED_FILENAME = "resolved_run_contract.json"
CONTRACT_ENV_FILENAME = "run_contract.env"
CONTRACT_DOC_FILENAME = "RUN_CONTRACT.md"
VALID_SCENARIOS = ("a", "b", "b_mixed", "c", "d")
VALID_METHODS = ("single_batch", "rps")
VALID_EXECUTION_ORDERS = (
    ("gpu_collection", "cpu_processing"),
    ("pointwise",),
)
ENV_KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
RESERVED_ENV_KEYS = {
    "COMPARE_ROOT",
    "COMPARE_PACKAGE_ROOT",
    "CUDA_VISIBLE_DEVICES",
    "REAL_CUDA_VISIBLE_DEVICES",
    "PYTHONPATH",
}

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_HISIM_ROOT = SCRIPT_DIR.parents[2]
DEFAULT_WORKSPACE_ROOT = next(
    (
        parent
        for parent in SCRIPT_DIR.parents
        if parent.name == "hisim_align"
    ),
    DEFAULT_HISIM_ROOT.parent,
)
DEFAULT_RUNTIME_ROOT = DEFAULT_WORKSPACE_ROOT / "hisim_sglang_align"


# These are test-condition defaults. Stage controls such as SKIP_COLLECT and
# FORCE_RECOLLECT intentionally live in the runner and are not persisted here.
DEFAULT_ENVIRONMENT: dict[str, str] = {
    "PYTHONUNBUFFERED": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "ALIGN_RUNTIME_ROOT": str(DEFAULT_RUNTIME_ROOT),
    "HISIM_ROOT": str(DEFAULT_HISIM_ROOT),
    "AIC_ROOT": str(DEFAULT_WORKSPACE_ROOT / "aiconfigurator"),
    "SGLANG_ROOT": str(DEFAULT_WORKSPACE_ROOT / "sglang"),
    "PYTHON": "",
    "MODEL_SRC": "/workspace/models/DeepSeek-V3",
    "MODEL_CACHE_ROOT": "",
    "MODEL_DIR": "",
    "NUM_LAYERS": "7",
    "MAX_POSITION_EMBEDDINGS": "163840",
    "TP_SIZE": "1",
    "EP_SIZE": "1",
    "DP_SIZE": "1",
    "LOAD_FORMAT": "dummy",
    "MAX_TOTAL_TOKENS": "655360",
    "MEM_FRACTION_STATIC": "0.8",
    "CHUNKED_PREFILL_SIZE": "8192",
    "REPLAY_OUTPUT_LENGTH_SOURCE": "requested",
    "ACTUAL_SGLANG_WARMUP_REQUESTS": "2",
    "ACTUAL_SGLANG_FLUSH_CACHE_AFTER_WARMUP": "1",
    "ACTUAL_SGLANG_WARMUP_RID_PREFIX": "actual_warmup",
    "ACTUAL_SGLANG_CUDA_TIMING_MODE": "off",
    "ACTUAL_SGLANG_TORCH_PROFILE": "1",
    "ACTUAL_SGLANG_TORCH_PROFILE_ACTIVITIES": "CPU,GPU",
    "ACTUAL_SGLANG_TORCH_PROFILE_PREFIX": "actual_profile",
    "ACTUAL_SGLANG_PROFILE_RID_PREFIX": "actual_profile_probe",
    "ACTUAL_SGLANG_STREAM": "1",
    "HISIM_REPLAY_DURATION_SOURCE": "torch_profile_gpu_kernel_total",
    "AIC_HISIM_REPLAY": "1",
    "AIC_REPLAY_DURATION_SOURCE": "actual",
    "AIC_SIM_ACCELERATOR_NAME": "NVIDIA H100 PCIe",
    "AIC_DEVICE_NAME": "h100_pcie",
    "AIC_DATABASE_MODE": "HYBRID",
    "AIC_DATABASE_PATH": str(
        DEFAULT_WORKSPACE_ROOT / "aic_systems_h100_pcie"
    ),
    "AIC_WORKLOAD_DISTRIBUTION": "balanced",
    "AIC_STRICT_WORKLOAD_DISTRIBUTION": "0",
    "AIC_MOE_BACKEND": "",
    "AIC_MODULE_KV_CACHE_DTYPE": "FP8",
    "AIC_PREFILL_SCALE_FACTOR": "1.0",
    "AIC_DECODE_SCALE_FACTOR": "1.0",
    "RAW_SGLANG_COLLECT": "1",
    "RAW_SGLANG_WARMUP_REQUESTS": "2",
    "RAW_SGLANG_FLUSH_CACHE_AFTER_WARMUP": "1",
    "RAW_SGLANG_STREAM": "1",
    "MAPE_USE_RAW": "1",
    "ACC_BENCH_COMPARE": "1",
    "ACC_REAL_WARMUP_REQUESTS": "2",
    "ACC_SIM_WARMUP_REQUESTS": "0",
    "ACC_BENCH_FLUSH_CACHE": "0",
    "BENCH_REQUEST_ID_PREFIX": "acc_bench",
    "BENCH_SEED": "1",
    "HISIM_OFFLINE_EVENT_REPLAY": "0",
    "HISIM_TRACE_MICRO_EVENTS": "1",
    "DISABLE_OVERLAP_SCHEDULE": "0",
    "DISABLE_CUDA_GRAPH": "0",
    "CUDA_GRAPH_MAX_BS": "64",
    "SGLANG_DISABLE_SHARED_EXPERTS_FUSION": "1",
    "SGLANG_ENABLE_FLASHINFER_ALLREDUCE_FUSION": "0",
    "SGLANG_MOE_A2A_BACKEND": "none",
    "SGLANG_MOE_RUNNER_BACKEND": "auto",
    "SGLANG_EP_DISPATCH_ALGORITHM": "fake",
    "SGLANG_NUMA_NODES": "",
    "SGLANG_ATTENTION_BACKEND": "",
    "SGLANG_KV_CACHE_DTYPE": "",
    "SGLANG_ENABLE_JIT_DEEPGEMM": "1",
    "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM": "1",
    "SGLANG_RANDOM_SEED": "1",
    "GSP_ORDER_POLICY": "round_robin",
    "GSP_RPS_NUM_PROMPTS": "96",
    "GSP_RPS_NUM_GROUPS": "16",
    "GSP_RPS_ACTIVE_REQUESTS": "64",
    "GSP_CONTENT_SEED": "11",
    "GSP_ORDER_SEED": "11",
    "GSP_ARRIVAL_SEED": "11",
    "GSP_SESSION_PREFIX_PREWARM": "0",
    "GSP_SESSION_PREFIX_WARMUP_RID_PREFIX": "session_prefix_warmup",
    "GSP_SESSION_PREFIX_MIN_MEM_FRACTION_STATIC": "0.91",
    "GSP_SINGLE_BATCH_MAX_NUM_GROUPS": "24",
    "GSP_SINGLE_BATCH_MIN_INDEPENDENT_PREFIX_RATIO": "0.60",
    "GENERATE_TOKEN_BASE": "1000",
    "WORKLOAD_TEXT_VALIDATION": "1",
    "WORKLOAD_TEXT_VALIDATION_MAX_ATTEMPTS": "8",
    "WORKLOAD_TOKEN_BASE_STEP": "1000",
    "WORKLOAD_CPU_TOKEN_PREFLIGHT": "1",
    "WORKLOAD_CONTENT_SEED_STEP": "1",
    "WORKLOAD_EXPECTED_SHAPE_SHA256": "",
    "WORKLOAD_TEXT_CANDIDATE_CACHE": "1",
    "WORKLOAD_TEXT_CANDIDATE_CACHE_DIR": "",
    "PORT": "31020",
    "RAW_PORT": "31021",
    "ACC_BENCH_REAL_PORT": "31020",
    "ACC_BENCH_SIM_PORT": "31022",
    "SERVER_READY_TIMEOUT": "180",
    "CLIENT_TIMEOUT": "180",
    "SWEEP_POINT_TIMEOUT_SEC": "14400",
    "ACC_BENCH_POINT_TIMEOUT_SEC": "14400",
}


# These controls only change how candidate content is searched before a real
# collection. They do not change an already-collected point or its MAPE
# artifact, so changing them must not invalidate a completed point review.
REVIEW_NEUTRAL_ENVIRONMENT_KEYS = frozenset(
    {
        "WORKLOAD_TEXT_VALIDATION_MAX_ATTEMPTS",
        "WORKLOAD_TOKEN_BASE_STEP",
        "WORKLOAD_CPU_TOKEN_PREFLIGHT",
    }
)


class ConfigError(ValueError):
    """Raised when a test-condition config is missing or inconsistent."""


@dataclass(frozen=True)
class ResolvedConfig:
    compare_root: Path
    config_path: Path
    config: dict[str, Any]
    config_sha256: str
    environment: dict[str, str]

    @property
    def suite(self) -> dict[str, Any]:
        return self.config["suite"]

    @property
    def topology(self) -> dict[str, Any]:
        return self.config["topology"]

    @property
    def validation(self) -> dict[str, Any]:
        return self.config["validation"]

    @property
    def monitor(self) -> dict[str, Any]:
        return self.config["monitor"]

    @property
    def review_contract_sha256(self) -> str:
        return review_contract_sha256(self.config)


def _env_value(
    environ: Mapping[str, str],
    key: str,
    default: str,
) -> str:
    value = environ.get(key)
    return default if value is None else str(value)


def _parse_gpu_indices(value: str) -> list[int]:
    try:
        indices = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise ConfigError(f"invalid GPU index list: {value!r}") from exc
    if not indices:
        raise ConfigError("at least one GPU index is required")
    if len(indices) != len(set(indices)) or any(index < 0 for index in indices):
        raise ConfigError(f"GPU indices must be unique non-negative integers: {indices}")
    return indices


def config_from_environment(
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build a complete initial config from explicit environment and defaults."""
    source = os.environ if environ is None else environ
    environment = {
        key: _env_value(source, key, default)
        for key, default in DEFAULT_ENVIRONMENT.items()
    }
    visible = source.get(
        "REAL_CUDA_VISIBLE_DEVICES",
        source.get("CUDA_VISIBLE_DEVICES", "4"),
    )
    points_value = source.get("ALIGN_TEST_POINTS", "1,2,4,8,16,24,32")
    scenarios_value = source.get(
        "ALIGN_TEST_SCENARIOS",
        ",".join(VALID_SCENARIOS),
    )
    methods_value = source.get(
        "ALIGN_TEST_METHODS",
        ",".join(VALID_METHODS),
    )
    execution_order_value = source.get(
        "ALIGN_TEST_EXECUTION_ORDER",
        "gpu_collection,cpu_processing",
    )

    required_files = [
        item
        for item in source.get("ALIGN_TEST_REQUIRED_AIC_FILES", "").split(
            os.pathsep
        )
        if item
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "name": source.get("ALIGN_TEST_NAME", "hisim-sglang-alignment"),
        "suite": {
            "scenarios": [
                item.strip()
                for item in scenarios_value.split(",")
                if item.strip()
            ],
            "methods": [
                item.strip() for item in methods_value.split(",") if item.strip()
            ],
            "points": _parse_gpu_indices(points_value),
            "chain": source.get("SWEEP_CHAIN", "acc-debug"),
            "execution_order": [
                item.strip()
                for item in execution_order_value.split(",")
                if item.strip()
            ],
        },
        "topology": {
            "gpu_indices": _parse_gpu_indices(visible),
        },
        "validation": {
            "expected_first_k_dense_replace": int(
                source.get("EXPECTED_FIRST_K_DENSE_REPLACE", "-1")
            ),
            "expected_moe_layer_freq": int(
                source.get("EXPECTED_MOE_LAYER_FREQ", "-1")
            ),
            "expected_dense_layers": int(
                source.get("EXPECTED_DENSE_LAYERS", "-1")
            ),
            "expected_moe_layers": int(
                source.get("EXPECTED_MOE_LAYERS", "-1")
            ),
            "mape_threshold_percent": float(
                source.get("ALIGN_MAPE_THRESHOLD_PERCENT", "5.0")
            ),
            "required_aic_files": required_files,
        },
        "monitor": {
            "interval_seconds": int(
                source.get("GPU_MONITOR_INTERVAL_SECONDS", "600")
            ),
            "required_consecutive_free": int(
                source.get("GPU_MONITOR_REQUIRED_CONSECUTIVE_FREE", "3")
            ),
            "memory_threshold_mib": int(
                source.get("GPU_MONITOR_MEMORY_THRESHOLD_MIB", "1000")
            ),
        },
        "environment": environment,
    }


def _toml_value(value: Any) -> str:
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TypeError(f"unsupported non-finite TOML float: {value!r}")
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    raise TypeError(f"unsupported TOML value: {value!r}")


def render_config(config: Mapping[str, Any]) -> str:
    lines = [
        "# Auto-generated alignment test conditions.",
        "# Review this file before a long run; resume binds to its resolved hash.",
        f"schema_version = {_toml_value(config['schema_version'])}",
        f"name = {_toml_value(config['name'])}",
        "",
    ]
    for section in (
        "suite",
        "topology",
        "validation",
        "monitor",
        "environment",
    ):
        lines.append(f"[{section}]")
        for key, value in config[section].items():
            lines.append(f"{key} = {_toml_value(value)}")
        lines.append("")
    return "\n".join(lines)


def discover_config(compare_root: Path) -> Path | None:
    exact = compare_root / CONFIG_FILENAME
    if exact.is_file():
        return exact
    candidates = sorted(compare_root.glob("*.toml"))
    if not candidates:
        return None
    if len(candidates) != 1:
        names = ", ".join(path.name for path in candidates)
        raise ConfigError(
            f"multiple TOML files in {compare_root}; keep exactly one test "
            f"condition file or name it {CONFIG_FILENAME}: {names}"
        )
    return candidates[0]


def ensure_config(
    compare_root: Path,
    environ: Mapping[str, str] | None = None,
) -> tuple[Path, bool]:
    compare_root.mkdir(parents=True, exist_ok=True)
    config_path = discover_config(compare_root)
    if config_path is not None:
        return config_path, False
    config_path = compare_root / CONFIG_FILENAME
    config_path.write_text(
        render_config(config_from_environment(environ)),
        encoding="utf-8",
    )
    return config_path, True


def _require_string_list(
    section: Mapping[str, Any],
    key: str,
) -> list[str]:
    value = section.get(key)
    if not isinstance(value, list) or not value or not all(
        isinstance(item, str) and item for item in value
    ):
        raise ConfigError(f"{key} must be a non-empty string array")
    return list(value)


def _require_int_list(section: Mapping[str, Any], key: str) -> list[int]:
    value = section.get(key)
    if not isinstance(value, list) or not value or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    ):
        raise ConfigError(f"{key} must be a non-empty integer array")
    return list(value)


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ConfigError(
            f"schema_version must be {SCHEMA_VERSION}, got "
            f"{config.get('schema_version')!r}"
        )
    if not isinstance(config.get("name"), str) or not config["name"].strip():
        raise ConfigError("name must be a non-empty string")
    for section_name in (
        "suite",
        "topology",
        "validation",
        "monitor",
        "environment",
    ):
        if not isinstance(config.get(section_name), dict):
            raise ConfigError(f"missing [{section_name}] table")

    suite = config["suite"]
    scenarios = _require_string_list(suite, "scenarios")
    unknown_scenarios = sorted(set(scenarios) - set(VALID_SCENARIOS))
    if unknown_scenarios:
        raise ConfigError(f"unknown scenarios: {unknown_scenarios}")
    if len(scenarios) != len(set(scenarios)):
        raise ConfigError("suite.scenarios contains duplicates")
    methods = _require_string_list(suite, "methods")
    unknown_methods = sorted(set(methods) - set(VALID_METHODS))
    if unknown_methods:
        raise ConfigError(f"unknown methods: {unknown_methods}")
    if len(methods) != len(set(methods)):
        raise ConfigError("suite.methods contains duplicates")
    points = _require_int_list(suite, "points")
    if any(point <= 0 for point in points) or len(points) != len(set(points)):
        raise ConfigError("suite.points must contain unique positive integers")
    if suite.get("chain") not in {"acc", "acc-debug"}:
        raise ConfigError("suite.chain must be 'acc' or 'acc-debug'")
    execution_order = suite.get("execution_order")
    if (
        not isinstance(execution_order, list)
        or tuple(execution_order) not in VALID_EXECUTION_ORDERS
    ):
        raise ConfigError(
            "suite.execution_order must be either "
            "['gpu_collection', 'cpu_processing'] or ['pointwise']"
        )

    gpu_indices = _require_int_list(config["topology"], "gpu_indices")
    if any(index < 0 for index in gpu_indices) or len(gpu_indices) != len(
        set(gpu_indices)
    ):
        raise ConfigError("topology.gpu_indices must be unique and non-negative")

    validation = config["validation"]
    for key in (
        "expected_first_k_dense_replace",
        "expected_moe_layer_freq",
        "expected_dense_layers",
        "expected_moe_layers",
    ):
        if not isinstance(validation.get(key), int) or isinstance(
            validation.get(key), bool
        ):
            raise ConfigError(f"validation.{key} must be an integer")
    required_files = validation.get("required_aic_files")
    if not isinstance(required_files, list) or not all(
        isinstance(item, str) and item for item in required_files
    ):
        raise ConfigError(
            "validation.required_aic_files must be a string array"
        )
    mape_threshold = validation.get("mape_threshold_percent", 5.0)
    if (
        isinstance(mape_threshold, bool)
        or not isinstance(mape_threshold, (int, float))
        or not math.isfinite(float(mape_threshold))
        or float(mape_threshold) <= 0
    ):
        raise ConfigError(
            "validation.mape_threshold_percent must be a positive finite number"
        )

    monitor = config["monitor"]
    for key in (
        "interval_seconds",
        "required_consecutive_free",
        "memory_threshold_mib",
    ):
        if (
            not isinstance(monitor.get(key), int)
            or isinstance(monitor.get(key), bool)
            or monitor[key] <= 0
        ):
            raise ConfigError(f"monitor.{key} must be a positive integer")

    environment = config["environment"]
    for key, value in environment.items():
        if not isinstance(key, str) or not ENV_KEY_RE.fullmatch(key):
            raise ConfigError(f"invalid environment key: {key!r}")
        if key in RESERVED_ENV_KEYS:
            raise ConfigError(
                f"environment.{key} is derived by the runner and must be removed"
            )
        if not isinstance(value, str):
            raise ConfigError(f"environment.{key} must be a TOML string")
    missing_env = sorted(set(DEFAULT_ENVIRONMENT) - set(environment))
    if missing_env:
        raise ConfigError(
            "environment table is incomplete; missing: "
            + ", ".join(missing_env)
        )
    return config


def load_config(config_path: Path) -> dict[str, Any]:
    try:
        with config_path.open("rb") as stream:
            config = tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"failed to read {config_path}: {exc}") from exc
    return validate_config(config)


def normalized_config_sha256(config: Mapping[str, Any]) -> str:
    payload = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def review_contract_sha256(config: Mapping[str, Any]) -> str:
    """Hash config fields that can change an existing point's attribution."""
    review_config = dict(config)
    review_config["environment"] = {
        key: value
        for key, value in config["environment"].items()
        if key not in REVIEW_NEUTRAL_ENVIRONMENT_KEYS
    }
    return normalized_config_sha256(review_config)


def _derive_environment(
    compare_root: Path,
    config: Mapping[str, Any],
    environ: Mapping[str, str],
) -> dict[str, str]:
    resolved = {
        key: str(value) for key, value in config["environment"].items()
    }
    runtime_root = Path(resolved["ALIGN_RUNTIME_ROOT"]).resolve()
    hisim_root = Path(resolved["HISIM_ROOT"]).resolve()
    aic_root = Path(resolved["AIC_ROOT"]).resolve()
    sglang_root = Path(resolved["SGLANG_ROOT"]).resolve()
    model_src = Path(resolved["MODEL_SRC"])

    if not resolved["PYTHON"]:
        resolved["PYTHON"] = str(runtime_root / ".venv-hisim/bin/python")
    if not resolved["MODEL_CACHE_ROOT"]:
        resolved["MODEL_CACHE_ROOT"] = str(runtime_root / "model_cache")
    if not resolved["MODEL_DIR"]:
        model_name = model_src.name
        resolved["MODEL_DIR"] = str(
            Path(resolved["MODEL_CACHE_ROOT"])
            / (
                f"{model_name}_layers{resolved['NUM_LAYERS']}"
                f"_maxpos{resolved['MAX_POSITION_EMBEDDINGS']}"
            )
        )

    visible = ",".join(str(index) for index in config["topology"]["gpu_indices"])
    python_prefixes = [
        str(aic_root / "src"),
        str(hisim_root / "src"),
        str(sglang_root / "python"),
    ]
    inherited = environ.get("PYTHONPATH", "")
    if inherited:
        python_prefixes.append(inherited)
    resolved.update(
        {
            "COMPARE_ROOT": str(compare_root),
            "COMPARE_PACKAGE_ROOT": str(hisim_root / "src/hisim/align"),
            "CUDA_VISIBLE_DEVICES": visible,
            "REAL_CUDA_VISIBLE_DEVICES": visible,
            "PYTHONPATH": os.pathsep.join(python_prefixes),
            "ALIGN_TEST_CONFIG": str(
                discover_config(compare_root) or compare_root / CONFIG_FILENAME
            ),
            "ALIGN_TEST_SCENARIOS": ",".join(config["suite"]["scenarios"]),
            "ALIGN_TEST_METHODS": ",".join(config["suite"]["methods"]),
            "ALIGN_TEST_POINTS": ",".join(
                str(point) for point in config["suite"]["points"]
            ),
            "ALIGN_TEST_CHAIN": str(config["suite"]["chain"]),
            "ALIGN_TEST_GPU_INDICES": visible,
            "GPU_MONITOR_INTERVAL_SECONDS": str(
                config["monitor"]["interval_seconds"]
            ),
            "GPU_MONITOR_REQUIRED_CONSECUTIVE_FREE": str(
                config["monitor"]["required_consecutive_free"]
            ),
            "GPU_MONITOR_MEMORY_THRESHOLD_MIB": str(
                config["monitor"]["memory_threshold_mib"]
            ),
        }
    )
    return resolved


def _has_existing_run_artifacts(compare_root: Path) -> bool:
    if any(compare_root.glob("sweep_*_point_*")):
        return True
    return any(
        (compare_root / name).exists()
        for name in (
            "full_run_state.json",
            "gpu_collection.complete",
            "full.complete",
            "sweep_results.json",
            "sweep_results_aic.json",
        )
    )


def _resolved_payload(resolved: ResolvedConfig) -> dict[str, Any]:
    return {
        "schema": "hisim_alignment_resolved_contract.v1",
        "config_path": str(resolved.config_path),
        "config_sha256": resolved.config_sha256,
        "review_contract_sha256": resolved.review_contract_sha256,
        "compare_root": str(resolved.compare_root),
        "name": resolved.config["name"],
        "suite": resolved.suite,
        "topology": resolved.topology,
        "validation": resolved.validation,
        "monitor": resolved.monitor,
        "environment": resolved.environment,
    }


def _write_generated_files(resolved: ResolvedConfig) -> None:
    root = resolved.compare_root
    root.mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    payload = _resolved_payload(resolved)
    (root / RESOLVED_FILENAME).write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    env_lines = [
        f"export {key}={shlex.quote(value)}"
        for key, value in sorted(resolved.environment.items())
    ]
    (root / CONTRACT_ENV_FILENAME).write_text(
        "\n".join(env_lines) + "\n",
        encoding="utf-8",
    )
    suite = resolved.suite
    commands = SCRIPT_DIR / "run_configured_sweep.sh"
    if suite["execution_order"] == ["pointwise"]:
        execution_description = (
            "pointwise GPU collection -> CPU replay/simulation/ACC -> "
            "integrity/MAPE gate"
        )
        mode_command = f"{commands} --compare-root {root} pointwise"
    else:
        execution_description = (
            "GPU collection, then CPU replay/simulation/compare"
        )
        mode_command = f"{commands} --compare-root {root} full"
    threshold = float(
        resolved.validation.get("mape_threshold_percent", 5.0)
    )
    doc = f"""# Alignment run contract

This file is generated from `{resolved.config_path.name}`. Edit the TOML file,
not this snapshot.

- Name: `{resolved.config["name"]}`
- Config SHA256: `{resolved.config_sha256}`
- Compare root: `{root}`
- Scenarios: `{",".join(suite["scenarios"])}`
- Methods: `{",".join(suite["methods"])}`
- Points: `{",".join(str(point) for point in suite["points"])}`
- Chain: `{suite["chain"]}`
- GPU indices: `{",".join(str(index) for index in resolved.topology["gpu_indices"])}`
- Execution order: {execution_description}
- Pointwise MAPE threshold: `{threshold:g}%`

Commands:

```bash
{mode_command}
{commands} --compare-root {root} resume
{commands} --compare-root {root} report-only
```
"""
    (root / CONTRACT_DOC_FILENAME).write_text(doc, encoding="utf-8")


def prepare_compare_root(
    compare_root: Path,
    environ: Mapping[str, str] | None = None,
    *,
    allow_contract_change: bool = False,
) -> tuple[ResolvedConfig, bool]:
    source = os.environ if environ is None else environ
    root = compare_root.expanduser().resolve()
    config_path, generated = ensure_config(root, source)
    config = load_config(config_path)
    config_sha256 = normalized_config_sha256(config)
    resolved = ResolvedConfig(
        compare_root=root,
        config_path=config_path.resolve(),
        config=config,
        config_sha256=config_sha256,
        environment=_derive_environment(root, config, source),
    )

    previous_path = root / RESOLVED_FILENAME
    if previous_path.is_file():
        try:
            previous = json.loads(previous_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigError(f"invalid prior resolved contract: {exc}") from exc
        previous_hash = previous.get("config_sha256")
        if (
            previous_hash
            and previous_hash != config_sha256
            and _has_existing_run_artifacts(root)
            and not allow_contract_change
        ):
            raise ConfigError(
                "test-condition config changed after run artifacts were "
                "created; use a new compare root, or pass "
                "--allow-contract-change only after auditing artifact reuse"
            )
    _write_generated_files(resolved)
    return resolved, generated


def apply_environment(resolved: ResolvedConfig) -> None:
    os.environ.update(resolved.environment)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a compare root from alignment_test.toml."
    )
    parser.add_argument("--compare-root", type=Path, required=True)
    parser.add_argument(
        "--allow-contract-change",
        action="store_true",
        help="Replace the resolved snapshot even when artifacts already exist.",
    )
    parser.add_argument(
        "action",
        nargs="?",
        choices=("prepare", "show"),
        default="prepare",
    )
    parser.add_argument(
        "--emit-env0",
        action="store_true",
        help="Emit resolved KEY=value records separated by NUL bytes.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        resolved, generated = prepare_compare_root(
            args.compare_root,
            allow_contract_change=args.allow_contract_change,
        )
    except ConfigError as exc:
        print(f"[config] ERROR: {exc}", file=sys.stderr)
        return 2

    if generated:
        print(
            f"[config] initialized {resolved.config_path} from environment "
            "variables and defaults",
            file=sys.stderr,
        )
    if args.emit_env0:
        for key, value in sorted(resolved.environment.items()):
            if "\0" in value:
                print(
                    f"[config] ERROR: environment value contains NUL: {key}",
                    file=sys.stderr,
                )
                return 2
            sys.stdout.buffer.write(f"{key}={value}".encode("utf-8") + b"\0")
        return 0
    print(
        json.dumps(_resolved_payload(resolved), indent=2, sort_keys=True)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
