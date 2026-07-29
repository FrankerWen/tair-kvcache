#!/usr/bin/env python3
"""Wait for configured physical GPUs, then launch full or resume."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from alignment_test_config import ConfigError, prepare_compare_root


SCRIPT_DIR = Path(__file__).resolve().parent
RUNNER = SCRIPT_DIR / "run_configured_sweep.sh"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Wait for configured GPUs, then launch full or resume."
    )
    parser.add_argument("--compare-root", type=Path, required=True)
    parser.add_argument(
        "--target",
        choices=("full", "resume"),
        default="full",
    )
    return parser.parse_args(argv)


class Monitor:
    def __init__(self, compare_root: Path, resolved: Any, target: str) -> None:
        self.root = compare_root
        self.resolved = resolved
        self.target = target
        self.gpus = list(resolved.topology["gpu_indices"])
        self.interval = int(resolved.monitor["interval_seconds"])
        self.required_free = int(
            resolved.monitor["required_consecutive_free"]
        )
        self.memory_threshold = int(
            resolved.monitor["memory_threshold_mib"]
        )
        self.log_path = self.root / "logs/gpu_monitor.log"

    def log(self, message: str) -> None:
        now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{now}] {message}"
        print(line, flush=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    def state_says_gpu_complete(self) -> bool:
        marker = self.root / "gpu_collection.complete"
        state_path = self.root / "full_run_state.json"
        if not marker.is_file() or not state_path.is_file():
            return False
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if state.get("config_sha256") != self.resolved.config_sha256:
            return False
        gpu_state = ((state.get("phases") or {}).get("gpu_collection") or {})
        return gpu_state.get("status") == "complete"

    def resume_can_run_without_gpus(self) -> bool:
        state_claims_complete = self.state_says_gpu_complete()
        probe = subprocess.run(
            [
                RUNNER,
                "--compare-root",
                self.root,
                "check-gpu-phase",
            ],
            cwd=self.root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if state_claims_complete and probe.returncode != 0:
            self.log(
                "GPU-complete state marker is stale; artifact validation "
                "requires the monitor to keep waiting for GPUs"
            )
        return probe.returncode == 0

    def gpu_status(self) -> tuple[dict[int, bool], dict[int, int]]:
        inventory_result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.used",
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
        inventory: dict[int, tuple[str, int]] = {}
        for row in csv.reader(inventory_result.stdout.splitlines()):
            if len(row) < 3:
                continue
            inventory[int(row[0].strip())] = (
                row[1].strip(),
                int(row[2].strip()),
            )
        app_uuids = {
            row[0].strip()
            for row in csv.reader(apps_result.stdout.splitlines())
            if len(row) >= 2
        }
        occupied: dict[int, bool] = {}
        memory: dict[int, int] = {}
        for gpu_index in self.gpus:
            entry = inventory.get(gpu_index)
            if entry is None:
                occupied[gpu_index] = True
                memory[gpu_index] = 0
                continue
            gpu_uuid, memory_used = entry
            memory[gpu_index] = memory_used
            occupied[gpu_index] = (
                gpu_uuid in app_uuids
                or memory_used > self.memory_threshold
            )
        return occupied, memory

    def launch(self) -> int:
        command = [
            RUNNER,
            "--compare-root",
            self.root,
            self.target,
        ]
        self.log(f"launching: {' '.join(str(item) for item in command)}")
        result = subprocess.run(command, cwd=self.root, check=False)
        self.log(f"runner exited with code {result.returncode}")
        return result.returncode

    def run(self) -> int:
        self.log("GPU monitor started")
        self.log(f"target={self.target}")
        self.log(f"GPUs={self.gpus}")
        self.log(
            f"interval={self.interval}s required_free={self.required_free}"
        )
        if self.target == "resume" and self.resume_can_run_without_gpus():
            self.log(
                "resume state/artifacts show GPU collection is complete; "
                "launching CPU/resume path immediately"
            )
            return self.launch()

        consecutive_free = 0
        check_number = 0
        while True:
            check_number += 1
            try:
                occupied, memory = self.gpu_status()
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                self.log(f"nvidia-smi query failed: {exc}")
                occupied = {gpu: True for gpu in self.gpus}
                memory = {gpu: 0 for gpu in self.gpus}
            details = ", ".join(
                f"GPU {gpu}: {'occupied' if occupied[gpu] else 'free'} "
                f"({memory[gpu]} MiB)"
                for gpu in self.gpus
            )
            self.log(f"check #{check_number}: {details}")
            if not any(occupied.values()):
                consecutive_free += 1
                self.log(
                    f"consecutive free checks: "
                    f"{consecutive_free}/{self.required_free}"
                )
            else:
                consecutive_free = 0
            if consecutive_free >= self.required_free:
                return self.launch()
            self.log(f"next check in {self.interval} seconds")
            time.sleep(self.interval)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        resolved, generated = prepare_compare_root(args.compare_root)
    except ConfigError as exc:
        print(f"[monitor] ERROR: {exc}", file=sys.stderr)
        return 2
    if generated:
        print(
            f"[monitor] initialized test conditions: {resolved.config_path}"
        )
    return Monitor(resolved.compare_root, resolved, args.target).run()


if __name__ == "__main__":
    raise SystemExit(main())
