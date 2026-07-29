#!/usr/bin/env python3
"""Reusable staged runner for a TOML-configured alignment compare root."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import fcntl
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import IO, Any, Iterable, Mapping, Sequence

from alignment_test_config import (
    ConfigError,
    ResolvedConfig,
    apply_environment,
    prepare_compare_root,
)


SCRIPT_DIR = Path(__file__).resolve().parent
RUN_SWEEPS = SCRIPT_DIR / "run_sweeps.py"
PREPARE_MODEL = SCRIPT_DIR / "prepare_deepseek_min_config.py"
VALIDATOR = SCRIPT_DIR / "validate_configured_sweep.py"
INCREMENTAL_PROFILE = SCRIPT_DIR / "collect_incremental_op_profile.py"

CONTROL_KEYS = {
    "SKIP_COLLECT",
    "SKIP_REPLAY",
    "SKIP_COMPARE",
    "SKIP_AIC_REPLAY",
    "SKIP_AIC_COMPARE",
    "SKIP_RAW_SGLANG_COLLECT",
    "SKIP_ACC_BENCH",
    "FORCE_RECOLLECT",
    "FORCE_RAW_LEAD",
    "FORCE_ACC_BENCH",
    "ACC_BENCH_REUSE_RAW",
    "ACC_BENCH_FORCE_RAW",
    "ACC_BENCH_HISIM_ONLY",
    "PARALLEL_SWEEP",
}


class RunError(RuntimeError):
    pass


def utc_stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def env_enabled(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


class ConfiguredRunner:
    def __init__(
        self,
        resolved: ResolvedConfig,
        mode: str,
    ) -> None:
        self.resolved = resolved
        self.root = resolved.compare_root
        self.mode = mode
        self.python = Path(resolved.environment["PYTHON"])
        self.state_path = self.root / "full_run_state.json"
        self.current_phase = "initializing"
        self.lock_stream: IO[str] | None = None
        self.main_log: IO[str] | None = None

    def log(self, message: str) -> None:
        line = f"[configured] {message}"
        print(line, flush=True)
        if self.main_log is not None:
            self.main_log.write(line + "\n")
            self.main_log.flush()

    def base_env(self) -> dict[str, str]:
        env = dict(os.environ)
        for key in CONTROL_KEYS:
            env.pop(key, None)
        env.update(self.resolved.environment)
        return env

    def gpu_env(self) -> dict[str, str]:
        env = self.base_env()
        env.update(
            {
                "FORCE_RECOLLECT": "0",
                "FORCE_RAW_LEAD": "0",
                "FORCE_ACC_BENCH": "0",
                "ACC_BENCH_REUSE_RAW": "0",
                "ACC_BENCH_FORCE_RAW": "0",
            }
        )
        if self.mode != "resume":
            env.update(
                {
                    "SKIP_COLLECT": "0",
                    "SKIP_RAW_SGLANG_COLLECT": "0",
                }
            )
        # Resume deliberately leaves both SKIP_* collection controls unset.
        # run_sweeps.py can then validate raw, actual, profiler, workload, and
        # point configuration artifacts independently and recollect only the
        # missing or stale physical stages.
        return env

    def cpu_env(self, *, force_acc: bool) -> dict[str, str]:
        env = self.base_env()
        env.update(
            {
                "SKIP_COLLECT": "1",
                "SKIP_RAW_SGLANG_COLLECT": "1",
                "ACC_BENCH_REUSE_RAW": "1",
                "ACC_BENCH_FORCE_RAW": "0",
                "FORCE_RECOLLECT": "0",
                "FORCE_RAW_LEAD": "0",
                "FORCE_ACC_BENCH": "1" if force_acc else "0",
            }
        )
        return env

    def acquire_lock(self, *, wait: bool = False) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "logs").mkdir(parents=True, exist_ok=True)
        self.lock_stream = (self.root / ".run.lock").open(
            "a+",
            encoding="utf-8",
        )
        operation = fcntl.LOCK_EX
        if not wait:
            operation |= fcntl.LOCK_NB
        try:
            fcntl.flock(self.lock_stream.fileno(), operation)
        except BlockingIOError as exc:
            raise RunError(
                f"another run is already using {self.root}"
            ) from exc

    def open_main_log(self) -> None:
        path = self.root / "logs" / f"{self.mode}.{utc_stamp()}.log"
        self.main_log = path.open("a", encoding="utf-8")
        self.log(f"mode={self.mode}")
        self.log(f"compare_root={self.root}")
        self.log(f"config={self.resolved.config_path}")
        self.log(f"config_sha256={self.resolved.config_sha256}")
        self.log(f"log={path}")

    def run_command(
        self,
        label: str,
        command: Sequence[str | Path],
        *,
        env: Mapping[str, str] | None = None,
        check: bool = True,
        markers: bool = True,
    ) -> int:
        command_text = [str(item) for item in command]
        log_path = self.root / "logs" / f"{label}.{utc_stamp()}.log"
        exitcode_path = self.root / f"{label}.exitcode"
        complete_path = self.root / f"{label}.complete"
        if markers:
            exitcode_path.unlink(missing_ok=True)
            complete_path.unlink(missing_ok=True)
        self.log(f"label={label} command={' '.join(command_text)}")
        self.log(f"label={label} log={log_path}")

        with log_path.open("w", encoding="utf-8") as command_log:
            process = subprocess.Popen(
                command_text,
                cwd=self.root,
                env=dict(env) if env is not None else self.base_env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                command_log.write(line)
                command_log.flush()
                if self.main_log is not None:
                    self.main_log.write(line)
                    self.main_log.flush()
            return_code = process.wait()

        if markers:
            exitcode_path.write_text(f"{return_code}\n", encoding="utf-8")
            if return_code == 0:
                complete_path.touch()
            else:
                complete_path.unlink(missing_ok=True)
        self.log(f"label={label} exit_code={return_code}")
        if check and return_code != 0:
            raise subprocess.CalledProcessError(return_code, command_text)
        return return_code

    def validate_static_contract(self) -> None:
        env = self.resolved.environment
        database_root = Path(env["AIC_DATABASE_PATH"])
        for relative in self.resolved.validation["required_aic_files"]:
            path = database_root / relative
            if not path.is_file() or path.stat().st_size == 0:
                raise RunError(f"required AIC data file is missing: {path}")

        physical_kv_dtype = env.get("SGLANG_KV_CACHE_DTYPE", "").strip().lower()
        if physical_kv_dtype.startswith("fp8"):
            raise RunError(
                "SGLANG_KV_CACHE_DTYPE must not use FP8 for this alignment "
                "workflow; keep it empty/auto for BF16"
            )
        if (
            env.get("AIC_WORKLOAD_DISTRIBUTION") == "recorded"
            and not env_enabled(env.get("AIC_STRICT_WORKLOAD_DISTRIBUTION"))
        ):
            raise RunError(
                "recorded AIC workload distribution requires "
                "AIC_STRICT_WORKLOAD_DISTRIBUTION=1"
            )

    def prepare_model(self) -> None:
        env = self.resolved.environment
        model_src = Path(env["MODEL_SRC"])
        model_dir = Path(env["MODEL_DIR"])
        if not (model_src / "config.json").is_file():
            raise RunError(f"model source is incomplete: {model_src}")
        if not self.python.is_file():
            raise RunError(f"configured Python does not exist: {self.python}")

        command: list[str | Path] = [
            self.python,
            PREPARE_MODEL,
            "--source",
            model_src,
            "--dest",
            model_dir,
            "--num-hidden-layers",
            env["NUM_LAYERS"],
            "--max-position-embeddings",
            env["MAX_POSITION_EMBEDDINGS"],
        ]
        if env.get("LOAD_FORMAT", "dummy") != "dummy":
            command.append("--symlink-weights")
        self.run_command(
            "prepare_model",
            command,
            env=self.base_env(),
            markers=False,
        )
        self.validate_model_contract(model_src, model_dir)

    def validate_model_contract(
        self,
        model_src: Path,
        model_dir: Path,
    ) -> None:
        try:
            config = json.loads(
                (model_dir / "config.json").read_text(encoding="utf-8")
            )
            manifest = json.loads(
                (
                    model_dir / "hisim_sglang_compare_manifest.json"
                ).read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as exc:
            raise RunError(f"prepared model contract is invalid: {exc}") from exc
        expected_layers = int(self.resolved.environment["NUM_LAYERS"])
        if int(config.get("num_hidden_layers", -1)) != expected_layers:
            raise RunError("prepared model num_hidden_layers does not match config")
        if Path(manifest.get("source", "")).resolve() != model_src.resolve():
            raise RunError("prepared model source does not match MODEL_SRC")

        validation = self.resolved.validation
        first_dense = int(config.get("first_k_dense_replace", 0))
        moe_frequency = int(config.get("moe_layer_freq", 1))
        expected_first_dense = validation["expected_first_k_dense_replace"]
        expected_frequency = validation["expected_moe_layer_freq"]
        if expected_first_dense >= 0 and first_dense != expected_first_dense:
            raise RunError(
                f"first_k_dense_replace={first_dense}, expected "
                f"{expected_first_dense}"
            )
        if expected_frequency >= 0 and moe_frequency != expected_frequency:
            raise RunError(
                f"moe_layer_freq={moe_frequency}, expected "
                f"{expected_frequency}"
            )
        if moe_frequency <= 0:
            raise RunError("moe_layer_freq must be positive")
        moe_layers = sum(
            1
            for layer_index in range(expected_layers)
            if layer_index >= first_dense
            and layer_index % moe_frequency == 0
        )
        dense_layers = expected_layers - moe_layers
        if (
            validation["expected_dense_layers"] >= 0
            and dense_layers != validation["expected_dense_layers"]
        ):
            raise RunError(
                f"dense layer count={dense_layers}, expected "
                f"{validation['expected_dense_layers']}"
            )
        if (
            validation["expected_moe_layers"] >= 0
            and moe_layers != validation["expected_moe_layers"]
        ):
            raise RunError(
                f"MoE layer count={moe_layers}, expected "
                f"{validation['expected_moe_layers']}"
            )

        if self.resolved.environment.get("LOAD_FORMAT") != "dummy":
            if manifest.get("weight_status", {}).get("status") != "ok":
                raise RunError(
                    "real-weight model preparation did not produce usable shards"
                )
            index_path = model_dir / "model.safetensors.index.json"
            if not index_path.is_file():
                raise RunError(f"filtered weight index is missing: {index_path}")
            index = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = index.get("weight_map") or {}
            if not weight_map:
                raise RunError("filtered model weight map is empty")
            for tensor_name, shard in weight_map.items():
                if tensor_name.startswith("model.layers."):
                    layer_index = int(tensor_name.split(".")[2])
                    if layer_index >= expected_layers:
                        raise RunError(
                            f"out-of-range tensor in filtered index: {tensor_name}"
                        )
                if not (model_dir / shard).exists():
                    raise RunError(f"model weight shard is missing: {shard}")
        self.log(
            f"model contract OK: layers={expected_layers} "
            f"dense={dense_layers} moe={moe_layers} "
            f"load_format={self.resolved.environment['LOAD_FORMAT']}"
        )

    def gpu_preflight(self) -> None:
        if shutil.which("nvidia-smi") is None:
            raise RunError("nvidia-smi is not available")
        inventory_result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        apps_result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        inventory = {
            int(row[0].strip()): row[1].strip()
            for row in csv.reader(inventory_result.stdout.splitlines())
            if len(row) >= 2
        }
        app_rows = [
            row
            for row in csv.reader(apps_result.stdout.splitlines())
            if len(row) >= 2
        ]
        for gpu_index in self.resolved.topology["gpu_indices"]:
            gpu_uuid = inventory.get(gpu_index)
            if gpu_uuid is None:
                raise RunError(f"failed to resolve GPU index {gpu_index}")
            conflicts = [row for row in app_rows if row[0].strip() == gpu_uuid]
            if conflicts:
                details = "; ".join(", ".join(item.strip() for item in row) for row in conflicts)
                raise RunError(
                    f"GPU {gpu_index} ({gpu_uuid}) has conflicting compute "
                    f"apps: {details}"
                )
            self.log(f"GPU {gpu_index} ({gpu_uuid}) is free")

    def target_args(
        self,
        *,
        methods: Iterable[str] | None = None,
        scenarios: Iterable[str] | None = None,
        points: Iterable[int] | None = None,
    ) -> list[str]:
        selected_methods = list(methods or self.resolved.suite["methods"])
        selected_scenarios = list(scenarios or self.resolved.suite["scenarios"])
        selected_points = list(points or self.resolved.suite["points"])
        return [
            "--scenarios",
            *selected_scenarios,
            "--methods",
            *selected_methods,
            "--points",
            *(str(point) for point in selected_points),
            "--chain",
            self.resolved.suite["chain"],
        ]

    def validate_phase(self, phase: str, *, quiet: bool = False) -> bool:
        command: list[str | Path] = [
            self.python,
            VALIDATOR,
            "--compare-root",
            self.root,
            "--phase",
            phase,
        ]
        if quiet:
            command.append("--quiet")
        return_code = self.run_command(
            f"validate_{phase}",
            command,
            env=self.base_env(),
            check=False,
            markers=False,
        )
        return return_code == 0

    def write_state(
        self,
        phase: str,
        status: str,
        exit_code: int | None = None,
        *,
        reset: bool = False,
    ) -> None:
        state: dict[str, Any] = {}
        if not reset and self.state_path.is_file():
            try:
                state = json.loads(self.state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                state = {}
        if not isinstance(state, dict):
            state = {}
        now = utc_iso()
        state.setdefault("schema", "hisim_configured_staged_state.v1")
        state["run_root"] = str(self.root)
        state["config_sha256"] = self.resolved.config_sha256
        state["execution_order"] = [
            "gpu_collection",
            "cpu_processing",
        ]
        state["last_mode"] = self.mode
        state["current_phase"] = phase
        state["status"] = (
            status if phase == "complete" or status == "failed" else "running"
        )
        state["updated_at"] = now
        phases = state.setdefault("phases", {})
        for stage in ("gpu_collection", "cpu_processing"):
            phases.setdefault(stage, {"status": "pending"})
        if phase in phases:
            entry = phases[phase]
            entry["status"] = status
            entry["updated_at"] = now
            if status == "running":
                entry["started_at"] = now
                entry.pop("completed_at", None)
                entry.pop("failed_at", None)
                entry.pop("exit_code", None)
            elif status == "complete":
                entry["completed_at"] = now
                entry["exit_code"] = 0
            elif status == "failed":
                entry["failed_at"] = now
                if exit_code is not None:
                    entry["exit_code"] = exit_code
        if phase == "complete" and status == "complete":
            state["completed_at"] = now
            state["last_exit_code"] = 0
        elif exit_code is not None:
            state["last_exit_code"] = exit_code
        history = state.setdefault("history", [])
        history.append(
            {
                "at": now,
                "mode": self.mode,
                "phase": phase,
                "status": status,
                "exit_code": exit_code,
            }
        )
        state["history"] = history[-200:]
        temporary = self.state_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(state, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.state_path)

    def run_staged(self) -> int:
        mode_exit = self.root / f"{self.mode}.exitcode"
        mode_complete = self.root / f"{self.mode}.complete"
        gpu_complete = self.root / "gpu_collection.complete"
        cpu_complete = self.root / "cpu_processing.complete"
        self.acquire_lock()
        self.open_main_log()
        if self.mode == "full":
            for name in (
                "full.exitcode",
                "full.complete",
                "resume.exitcode",
                "resume.complete",
                "gpu_collection.complete",
                "cpu_processing.complete",
            ):
                (self.root / name).unlink(missing_ok=True)
            self.write_state("initializing", "running", reset=True)
        else:
            mode_exit.unlink(missing_ok=True)
            mode_complete.unlink(missing_ok=True)
            self.write_state("initializing", "running")

        try:
            self.validate_static_contract()
            self.prepare_model()
            if self.mode == "resume" and self.validate_phase(
                "complete",
                quiet=True,
            ):
                self.log(
                    "complete artifacts already validate; no stage rerun needed"
                )
                gpu_complete.touch()
                cpu_complete.touch()
                self.write_state("gpu_collection", "complete", 0)
                self.write_state("cpu_processing", "complete", 0)
                self.write_state("complete", "complete", 0)
                return_code = 0
            else:
                gpu_ready = (
                    self.mode == "resume"
                    and self.validate_phase("gpu", quiet=True)
                )
                if gpu_ready:
                    gpu_complete.touch()
                    self.write_state("gpu_collection", "complete", 0)
                    self.log(
                        "GPU collection artifacts are complete; "
                        "skipping GPU phase"
                    )
                else:
                    self.current_phase = "gpu_collection"
                    gpu_complete.unlink(missing_ok=True)
                    self.write_state("gpu_collection", "running")
                    self.gpu_preflight()
                    self.run_command(
                        "gpu_collection",
                        [
                            self.python,
                            RUN_SWEEPS,
                            *self.target_args(),
                            "--execution-phase",
                            "gpu",
                        ],
                        env=self.gpu_env(),
                    )
                    if not self.validate_phase("gpu"):
                        raise RunError("GPU phase artifact validation failed")
                    gpu_complete.touch()
                    self.write_state("gpu_collection", "complete", 0)
                    self.log(
                        "GPU phase complete; GPUs are no longer needed"
                    )

                self.current_phase = "cpu_processing"
                cpu_complete.unlink(missing_ok=True)
                self.write_state("cpu_processing", "running")
                self.log(
                    "entering CPU phase with physical raw/actual "
                    "collection disabled"
                )
                self.run_command(
                    "cpu_processing",
                    [
                        self.python,
                        RUN_SWEEPS,
                        *self.target_args(),
                        "--execution-phase",
                        "cpu",
                    ],
                    env=self.cpu_env(force_acc=self.mode == "full"),
                )
                self.run_command(
                    "report_only",
                    [
                        self.python,
                        RUN_SWEEPS,
                        *self.target_args(),
                        "--report-only",
                    ],
                    env=self.cpu_env(force_acc=False),
                )
                if not self.validate_phase("complete"):
                    raise RunError("complete artifact validation failed")
                cpu_complete.touch()
                self.write_state("cpu_processing", "complete", 0)
                self.current_phase = "complete"
                self.write_state("complete", "complete", 0)
                return_code = 0
        except BaseException as exc:
            return_code = (
                exc.returncode
                if isinstance(exc, subprocess.CalledProcessError)
                else 130
                if isinstance(exc, KeyboardInterrupt)
                else 1
            )
            self.write_state(self.current_phase, "failed", return_code)
            raise
        finally:
            mode_exit.write_text(f"{return_code}\n", encoding="utf-8")
            if return_code == 0:
                mode_complete.touch()
            else:
                mode_complete.unlink(missing_ok=True)
            self.log(f"mode={self.mode} exit_code={return_code}")
        return return_code

    def run_selected(
        self,
        method: str,
        scenario: str | None,
        point: int | None,
    ) -> int:
        self.acquire_lock()
        self.open_main_log()
        self.validate_static_contract()
        self.prepare_model()
        selected_scenarios = (
            [scenario] if scenario else self.resolved.suite["scenarios"]
        )
        selected_points = [point] if point else self.resolved.suite["points"]
        if scenario and scenario not in self.resolved.suite["scenarios"]:
            raise RunError(f"scenario {scenario!r} is not enabled by the config")
        if point and point not in self.resolved.suite["points"]:
            raise RunError(f"point {point} is not enabled by the config")
        self.gpu_preflight()
        target_args = self.target_args(
            methods=[method],
            scenarios=selected_scenarios,
            points=selected_points,
        )
        self.run_command(
            f"{method}_gpu",
            [
                self.python,
                RUN_SWEEPS,
                *target_args,
                "--execution-phase",
                "gpu",
            ],
            env=self.gpu_env(),
        )
        self.run_command(
            method,
            [
                self.python,
                RUN_SWEEPS,
                *target_args,
                "--execution-phase",
                "cpu",
            ],
            env=self.cpu_env(force_acc=True),
        )
        return 0

    def run_report_only(self) -> int:
        self.acquire_lock()
        self.open_main_log()
        self.validate_static_contract()
        return self.run_command(
            "report_only",
            [
                self.python,
                RUN_SWEEPS,
                *self.target_args(),
                "--report-only",
            ],
            env=self.cpu_env(force_acc=False),
        )

    def run_incremental_profile(
        self,
        *,
        scenario: str | None,
        point: int | None,
        all_completed: bool,
        wait: bool,
        force: bool,
        keep_staging: bool,
    ) -> int:
        self.acquire_lock(wait=wait)
        self.open_main_log()
        self.validate_static_contract()
        self.prepare_model()
        self.gpu_preflight()
        command: list[str | Path] = [
            self.python,
            INCREMENTAL_PROFILE,
            "--compare-root",
            self.root,
            "--python",
            self.python,
            "--align-dir",
            SCRIPT_DIR,
        ]
        if all_completed:
            command.append("--all-completed-single-batch")
        else:
            assert scenario is not None and point is not None
            if scenario not in self.resolved.suite["scenarios"]:
                raise RunError(
                    f"scenario {scenario!r} is not enabled by the config"
                )
            if point not in self.resolved.suite["points"]:
                raise RunError(f"point {point} is not enabled by the config")
            command.extend(
                [
                    "--point-root",
                    self.root
                    / f"sweep_{scenario}_single_batch_point_{point}",
                ]
            )
        if force:
            command.append("--force")
        if keep_staging:
            command.append("--keep-staging")
        self.run_command(
            "incremental_op_breakdown",
            command,
            env=self.base_env(),
        )
        return self.run_command(
            "report_only",
            [
                self.python,
                RUN_SWEEPS,
                *self.target_args(),
                "--report-only",
            ],
            env=self.cpu_env(force_acc=False),
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a TOML-configured HiSim/SGLang alignment sweep."
    )
    parser.add_argument("--compare-root", type=Path, required=True)
    parser.add_argument(
        "--allow-contract-change",
        action="store_true",
        help="Adopt a changed config despite existing artifacts.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in (
        "init",
        "full",
        "resume",
        "report-only",
        "check-gpu-phase",
    ):
        subparsers.add_parser(command)
    for command in ("single-batch", "rps"):
        selected = subparsers.add_parser(command)
        selected.add_argument("scenario", nargs="?")
        selected.add_argument("point", nargs="?", type=int)
    incremental = subparsers.add_parser("incremental-op-breakdown")
    incremental.add_argument("--wait", action="store_true")
    incremental.add_argument("--force", action="store_true")
    incremental.add_argument("--keep-staging", action="store_true")
    target = incremental.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--all-completed-single-batch",
        action="store_true",
    )
    target.add_argument("--scenario")
    incremental.add_argument("--point", type=int)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command in {"single-batch", "rps"} and (
        (args.scenario is None) != (args.point is None)
    ):
        raise SystemExit(
            f"{args.command} accepts either no target or SCENARIO POINT"
        )
    if args.command == "incremental-op-breakdown":
        if args.scenario is not None and args.point is None:
            raise SystemExit("--scenario requires --point")
        if args.scenario is None and args.point is not None:
            raise SystemExit("--point requires --scenario")
    try:
        resolved, generated = prepare_compare_root(
            args.compare_root,
            allow_contract_change=args.allow_contract_change,
        )
        apply_environment(resolved)
        if generated:
            print(
                f"[configured] initialized test conditions: "
                f"{resolved.config_path}"
            )
        if args.command == "init":
            print(f"[configured] compare root ready: {resolved.compare_root}")
            print(f"[configured] config: {resolved.config_path}")
            print(f"[configured] resolved hash: {resolved.config_sha256}")
            return 0

        runner = ConfiguredRunner(resolved, args.command.replace("-", "_"))
        if args.command in {"full", "resume"}:
            runner.mode = args.command
            return runner.run_staged()
        if args.command == "single-batch":
            return runner.run_selected(
                "single_batch",
                args.scenario,
                args.point,
            )
        if args.command == "rps":
            return runner.run_selected("rps", args.scenario, args.point)
        if args.command == "report-only":
            return runner.run_report_only()
        if args.command == "check-gpu-phase":
            return 0 if runner.validate_phase("gpu") else 1
        if args.command == "incremental-op-breakdown":
            return runner.run_incremental_profile(
                scenario=args.scenario,
                point=args.point,
                all_completed=args.all_completed_single_batch,
                wait=args.wait,
                force=args.force,
                keep_staging=args.keep_staging,
            )
        raise AssertionError(args.command)
    except (ConfigError, RunError, subprocess.CalledProcessError) as exc:
        print(f"[configured] ERROR: {exc}", file=sys.stderr)
        return (
            exc.returncode
            if isinstance(exc, subprocess.CalledProcessError)
            else 2
        )


if __name__ == "__main__":
    raise SystemExit(main())
