#!/usr/bin/env python3
"""Run only the AIC replay/compare portion for an isolated sweep root."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path


POINT_PATTERN = re.compile(
    r"^sweep_(a|b|b_mixed|c|d)_(single_batch|rps)_point_(1|2|4|8|16|24|32)$"
)


def atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def command_contract(path: Path) -> dict[str, str]:
    text = path.read_text()
    contract = {}
    for key in (
        "SKIP_COLLECT",
        "SKIP_RAW_SGLANG_COLLECT",
        "SKIP_REPLAY",
        "SKIP_COMPARE",
        "SKIP_AIC_REPLAY",
        "SKIP_AIC_COMPARE",
        "AIC_WORKLOAD_DISTRIBUTION",
        "AIC_STRICT_WORKLOAD_DISTRIBUTION",
        "AIC_DATABASE_PATH",
    ):
        match = re.search(rf"(?m)^\s*{key}=([^\\\n]+)", text)
        contract[key] = match.group(1).strip() if match else ""
    return contract


def strict_failure(stderr_path: Path) -> str | None:
    if not stderr_path.exists():
        return None
    text = stderr_path.read_text(errors="replace")
    patterns = (
        "Strict MoE token coverage failed",
        "Strict MoE shape selection failed",
        "Strict MoE workload distribution selection failed",
    )
    for pattern in patterns:
        if pattern in text:
            return pattern
    return None


def replay_config_matches(point: Path, contract: dict[str, str]) -> bool:
    config_path = point / "hisim_aic" / "hisim_config.json"
    result_path = point / "compare_aic" / "raw_hisim_aic_stdout_mape.json"
    if not config_path.exists() or not result_path.exists():
        return False
    try:
        predictor = json.loads(config_path.read_text())["predictor"]
    except (KeyError, json.JSONDecodeError):
        return False
    expected_strict = contract["AIC_STRICT_WORKLOAD_DISTRIBUTION"] == "1"
    return (
        predictor.get("workload_distribution")
        == contract["AIC_WORKLOAD_DISTRIBUTION"]
        and bool(predictor.get("strict_workload_distribution", False))
        == expected_strict
        and predictor.get("database_path") == contract["AIC_DATABASE_PATH"]
    )


def reusable_strict_failure(
    point: Path, previous: object, contract: dict[str, str]
) -> bool:
    if not isinstance(previous, dict):
        return False
    if previous.get("status") != "strict_coverage_failure":
        return False
    if previous.get("contract") != contract:
        return False
    failure = strict_failure(point / "hisim_aic" / "replay.stderr.log")
    return bool(failure and failure == previous.get("strict_failure"))


def run_point(point: Path, pythonpath: str, timeout: int) -> dict[str, object]:
    command_path = point / "run_command.sh"
    contract = command_contract(command_path)
    required = {
        "SKIP_COLLECT": "1",
        "SKIP_RAW_SGLANG_COLLECT": "1",
        "SKIP_REPLAY": "1",
        "SKIP_COMPARE": "1",
        "SKIP_AIC_REPLAY": "0",
        "SKIP_AIC_COMPARE": "0",
    }
    mismatches = {
        key: {"actual": contract.get(key), "expected": value}
        for key, value in required.items()
        if contract.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"unsafe run command contract for {point.name}: {mismatches}")
    if replay_config_matches(point, contract):
        return {
            "status": "reused_complete",
            "returncode": 0,
            "elapsed_s": 0.0,
            "contract": contract,
        }

    log_path = point / "aic_distribution_driver.log"
    env = os.environ.copy()
    env["PYTHONPATH"] = pythonpath
    command_bytes = command_path.read_bytes()
    start = time.monotonic()
    returncode = None
    timed_out = False
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            ["bash", "-s"],
            cwd=point,
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        assert process.stdin is not None
        process.stdin.write(command_bytes)
        process.stdin.close()
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGTERM)
            try:
                returncode = process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                returncode = process.wait()
    elapsed = time.monotonic() - start
    complete = replay_config_matches(point, contract)
    failure = strict_failure(point / "hisim_aic" / "replay.stderr.log")
    return {
        "status": (
            "complete"
            if complete
            else "strict_coverage_failure"
            if failure
            else "timeout"
            if timed_out
            else "failed"
        ),
        "returncode": returncode,
        "elapsed_s": round(elapsed, 3),
        "strict_failure": failure,
        "contract": contract,
        "driver_log": str(log_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--pythonpath", required=True)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()

    points = sorted(
        path
        for path in args.root.iterdir()
        if path.is_dir() and POINT_PATTERN.fullmatch(path.name)
    )
    if len(points) != 70:
        raise RuntimeError(f"expected 70 primary points, found {len(points)}")
    status_path = args.root / "aic_distribution_matrix_status.json"
    status = {}
    if status_path.exists():
        status = json.loads(status_path.read_text()).get("points", {})
    for index, point in enumerate(points, 1):
        print(f"[{index:02d}/70] START {point.name}", flush=True)
        contract = command_contract(point / "run_command.sh")
        previous = status.get(point.name)
        if reusable_strict_failure(point, previous, contract):
            result = dict(previous)
            result["elapsed_s"] = 0.0
            result["reused"] = True
        else:
            result = run_point(point, args.pythonpath, args.timeout)
        status[point.name] = result
        atomic_json(
            status_path,
            {
                "schema": "hisim.aic_distribution_matrix_status.v1",
                "root": str(args.root.resolve()),
                "updated_at_unix": time.time(),
                "points": status,
            },
        )
        print(
            f"[{index:02d}/70] {result['status'].upper()} {point.name} "
            f"elapsed={result['elapsed_s']}s",
            flush=True,
        )
    counts: dict[str, int] = {}
    for result in status.values():
        key = str(result.get("status"))
        counts[key] = counts.get(key, 0) + 1
    print(json.dumps(counts, sort_keys=True), flush=True)
    return 0 if not counts.get("failed") and not counts.get("timeout") else 1


if __name__ == "__main__":
    raise SystemExit(main())
