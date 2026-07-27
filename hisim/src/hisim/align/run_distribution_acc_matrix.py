#!/usr/bin/env python3
"""Run ACC simulation for distribution variants while reusing physical artifacts."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path


POINT_PATTERN = re.compile(
    r"^sweep_(a|b|b_mixed|c|d)_rps_point_(1|2|4|8|16|24|32)$"
)
STRICT_PATTERNS = (
    "Strict MoE token coverage failed",
    "Strict MoE shape selection failed",
    "Strict MoE workload distribution selection failed",
)
GPU_INDICES = (4, 5, 6, 7)


def atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def load_json(path: Path) -> dict:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return data


def assert_gpus_clear(indices: Sequence[int] = GPU_INDICES) -> None:
    gpu_query = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    uuid_by_index: dict[int, str] = {}
    for line in gpu_query.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 2:
            uuid_by_index[int(fields[0])] = fields[1]
    missing = [index for index in indices if index not in uuid_by_index]
    if missing:
        raise RuntimeError(f"failed to resolve GPU UUIDs for indices {missing}")

    app_query = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    target_uuids = {uuid_by_index[index]: index for index in indices}
    conflicts = []
    for line in app_query.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) >= 4 and fields[0] in target_uuids:
            conflicts.append(
                {
                    "gpu_index": target_uuids[fields[0]],
                    "gpu_uuid": fields[0],
                    "pid": fields[1],
                    "process_name": fields[2],
                    "used_memory_mib": fields[3],
                }
            )
    if conflicts:
        raise RuntimeError(
            "target GPUs have active compute processes: "
            + json.dumps(conflicts, sort_keys=True)
        )


def strict_failure(point: Path, driver_log: Path | None = None) -> str | None:
    paths = [point / "acc_bench" / "hisim_aic" / "server.log"]
    if driver_log is not None:
        paths.append(driver_log)
    for path in paths:
        if not path.exists():
            continue
        text = path.read_text(errors="replace")
        for pattern in STRICT_PATTERNS:
            if pattern in text:
                return pattern
    return None


def point_contract(
    *, source_point: Path, target_point: Path, distribution: str, strict: bool
) -> dict[str, object]:
    source_dataset = source_point / "bench_serving_dataset.jsonl"
    target_dataset = target_point / "bench_serving_dataset.jsonl"
    source_raw = source_point / "raw_sglang" / "client_metrics.jsonl"
    target_raw = target_point / "raw_sglang" / "client_metrics.jsonl"
    for source, target in (
        (source_dataset, target_dataset),
        (source_raw, target_raw),
    ):
        if not source.is_file() or not target.is_file():
            raise RuntimeError(f"missing reusable artifact: {source} or {target}")
        if not os.path.samefile(source, target):
            raise RuntimeError(
                f"target artifact is not the source hardlink: {target} != {source}"
            )

    source_acc = source_point / "acc_bench"
    dataset = load_json(source_acc / "dataset_summary.json")
    sim_config = load_json(source_acc / "hisim_aic" / "sim_config.json")
    scheduler = sim_config["scheduler"]
    predictor = sim_config["predictor"]
    platform = sim_config["platform"]
    return {
        "source_point": str(source_point.resolve()),
        "target_point": str(target_point.resolve()),
        "source_dataset": str(source_dataset.resolve()),
        "target_dataset": str(target_dataset.resolve()),
        "source_raw": str(source_raw.resolve()),
        "target_raw": str(target_raw.resolve()),
        "distribution": distribution,
        "strict": strict,
        "database_path": os.environ["AIC_DATABASE_PATH"],
        "dataset": {
            key: dataset.get(key)
            for key in (
                "num_prompts",
                "input_len",
                "output_len",
                "prefix_len",
                "request_rate",
                "seed",
                "token_base",
                "request_id_prefix",
                "order_policy",
                "num_groups",
                "prompts_per_group",
                "content_seed",
                "order_seed",
                "arrival_seed",
                "workload_sha256",
            )
        },
        "runtime": {
            "model_path": predictor["model_path"],
            "module_kv_cache_data_type": predictor.get(
                "module_kv_cache_data_type", "FP8"
            ),
            "accelerator_name": platform["accelerator"]["name"],
            "disk_read_bandwidth_gb": platform["disk_read_bandwidth_gb"],
            "disk_write_bandwidth_gb": platform["disk_write_bandwidth_gb"],
            "memory_read_bandwidth_gb": platform["memory_read_bandwidth_gb"],
            "memory_write_bandwidth_gb": platform["memory_write_bandwidth_gb"],
            "tp_size": scheduler["tp_size"],
            "ep_size": scheduler["ep_size"],
            "dp_size": scheduler["dp_size"],
            "moe_a2a_backend": scheduler["moe_a2a_backend"],
            "moe_runner_backend": scheduler["moe_runner_backend"],
            "data_type": scheduler["data_type"],
            "kv_cache_data_type": scheduler["kv_cache_data_type"],
            "attention_backend": scheduler["attention_backend"],
            "cuda_graph_enabled": scheduler["cuda_graph_enabled"],
            "cuda_graph_padding_enabled": scheduler[
                "cuda_graph_padding_enabled"
            ],
            "cuda_graph_batch_sizes": scheduler["cuda_graph_batch_sizes"],
            "backend_version": scheduler["backend_version"],
        },
    }


def bool_option(name: str, enabled: bool) -> str:
    return f"--{name}" if enabled else f"--no-{name}"


def build_command(
    *, python: str, script: Path, point: Path, contract: dict[str, object]
) -> list[str]:
    match = POINT_PATTERN.fullmatch(point.name)
    if match is None:
        raise RuntimeError(f"invalid primary RPS point name: {point.name}")
    scenario, point_value = match.groups()
    dataset = contract["dataset"]
    runtime = contract["runtime"]
    assert isinstance(dataset, dict) and isinstance(runtime, dict)
    batch_sizes = runtime["cuda_graph_batch_sizes"]
    assert isinstance(batch_sizes, list) and batch_sizes

    command = [
        python,
        str(script),
        "--run-root",
        str(point),
        "--scenario-key",
        scenario,
        "--method-key",
        "rps",
        "--point",
        point_value,
        "--input-len",
        str(dataset["input_len"]),
        "--output-len",
        str(dataset["output_len"]),
        "--prefix-len",
        str(dataset["prefix_len"]),
        "--num-prompts",
        str(dataset["num_prompts"]),
        "--request-rate",
        str(dataset["request_rate"]),
        "--seed",
        str(dataset.get("seed") or 1),
        "--token-base",
        str(dataset["token_base"]),
        "--request-id-prefix",
        str(dataset.get("request_id_prefix") or "acc_bench"),
        "--reuse-raw-output",
        str(contract["target_raw"]),
        "--reuse-dataset-path",
        str(contract["target_dataset"]),
        "--order-policy",
        str(dataset.get("order_policy") or "legacy"),
        "--num-groups",
        str(dataset.get("num_groups") or 1),
        "--prompts-per-group",
        str(dataset.get("prompts_per_group") or dataset["num_prompts"]),
        "--content-seed",
        str(dataset.get("content_seed") or 11),
        "--order-seed",
        str(dataset.get("order_seed") or 11),
        "--arrival-seed",
        str(dataset.get("arrival_seed") or 11),
        "--model-dir",
        str(runtime["model_path"]),
        "--num-layers",
        "20",
        "--max-position-embeddings",
        "163840",
        "--tp-size",
        str(runtime["tp_size"]),
        "--ep-size",
        str(runtime["ep_size"]),
        "--dp-size",
        str(runtime["dp_size"]),
        "--sglang-moe-a2a-backend",
        str(runtime["moe_a2a_backend"]),
        "--sglang-moe-runner-backend",
        str(runtime["moe_runner_backend"]),
        "--load-format",
        "dummy",
        "--mem-fraction-static",
        "0.8",
        "--max-total-tokens",
        "655360",
        "--chunked-prefill-size",
        "8192",
        "--cuda-visible-devices",
        "4,5,6,7",
        "--cuda-graph-max-bs",
        str(max(int(value) for value in batch_sizes)),
        "--sglang-enable-jit-deepgemm",
        "1",
        "--sglang-batch-invariant-ops-enable-mm-deepgemm",
        "1",
        "--sglang-ep-dispatch-algorithm",
        "fake",
        "--sglang-disable-shared-experts-fusion",
        "--aic-sim-accelerator-name",
        str(runtime["accelerator_name"]),
        "--aic-device-name",
        "h100_pcie",
        "--aic-database-mode",
        "HYBRID",
        "--aic-database-path",
        str(contract["database_path"]),
        "--aic-workload-distribution",
        str(contract["distribution"]),
        bool_option("aic-strict-workload-distribution", bool(contract["strict"])),
        "--attention-backend",
        str(runtime["attention_backend"]),
        "--kv-cache-dtype",
        str(runtime["kv_cache_data_type"]),
        "--aic-module-kv-cache-dtype",
        str(runtime["module_kv_cache_data_type"]),
        bool_option("cuda-graph-enabled", bool(runtime["cuda_graph_enabled"])),
        bool_option(
            "cuda-graph-padding-enabled",
            bool(runtime["cuda_graph_padding_enabled"]),
        ),
        "--cuda-graph-batch-sizes",
        ",".join(str(value) for value in batch_sizes),
        "--aic-backend-version",
        str(runtime["backend_version"]),
        "--sim-disk-read-bandwidth-gb",
        str(runtime["disk_read_bandwidth_gb"]),
        "--sim-disk-write-bandwidth-gb",
        str(runtime["disk_write_bandwidth_gb"]),
        "--sim-memory-read-bandwidth-gb",
        str(runtime["memory_read_bandwidth_gb"]),
        "--sim-memory-write-bandwidth-gb",
        str(runtime["memory_write_bandwidth_gb"]),
        "--sim-data-type",
        str(runtime["data_type"]),
        "--sim-kv-cache-data-type",
        str(runtime["kv_cache_data_type"]),
        "--ingress-envelope-mode",
        "auto",
    ]
    return command


def config_matches(point: Path, contract: dict[str, object]) -> bool:
    config_path = point / "acc_bench" / "hisim_aic" / "sim_config.json"
    result_path = point / "acc_bench" / "compare" / "acc_bench_mape.json"
    reuse_path = point / "acc_bench" / "raw" / "reuse_raw.json"
    if not config_path.exists() or not result_path.exists() or not reuse_path.exists():
        return False
    try:
        predictor = load_json(config_path)["predictor"]
        reuse = load_json(reuse_path)
    except (KeyError, json.JSONDecodeError):
        return False
    return (
        predictor.get("workload_distribution") == contract["distribution"]
        and bool(predictor.get("strict_workload_distribution", False))
        == bool(contract["strict"])
        and predictor.get("database_path") == contract["database_path"]
        and reuse.get("source_metrics_jsonl") == contract["target_raw"]
    )


def raw_server_was_not_run(point: Path) -> bool:
    manifest_path = point / "acc_bench" / "run_commands.json"
    if not manifest_path.exists():
        return False
    manifest = load_json(manifest_path)
    steps = manifest.get("steps")
    if not isinstance(steps, dict):
        return False
    return all(
        isinstance(steps.get(name), dict) and steps[name].get("ran") is False
        for name in ("raw_server", "raw_client")
    )


def reusable_strict_failure(
    point: Path, previous: object, contract: dict[str, object]
) -> bool:
    if not isinstance(previous, dict):
        return False
    return (
        previous.get("status") == "strict_coverage_failure"
        and previous.get("contract") == contract
        and strict_failure(point) == previous.get("strict_failure")
    )


def run_point(
    *,
    point: Path,
    source_point: Path,
    distribution: str,
    strict: bool,
    python: str,
    script: Path,
    pythonpath: str,
    timeout: int,
) -> dict[str, object]:
    contract = point_contract(
        source_point=source_point,
        target_point=point,
        distribution=distribution,
        strict=strict,
    )
    if config_matches(point, contract) and raw_server_was_not_run(point):
        return {
            "status": "reused_complete",
            "returncode": 0,
            "elapsed_s": 0.0,
            "contract": contract,
        }

    command = build_command(
        python=python, script=script, point=point, contract=contract
    )
    log_path = point / "acc_distribution_driver.log"
    env = os.environ.copy()
    env["PYTHONPATH"] = pythonpath
    env["AIC_DATABASE_PATH"] = str(contract["database_path"])
    start = time.monotonic()
    timed_out = False
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            command,
            cwd=script.parent,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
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
    failure = strict_failure(point, log_path)
    complete = config_matches(point, contract) and raw_server_was_not_run(point)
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
        "command": command,
        "driver_log": str(log_path),
    }


def status_counts(status: dict[str, dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for result in status.values():
        key = str(result.get("status"))
        counts[key] = counts.get(key, 0) + 1
    return counts


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_root", type=Path)
    parser.add_argument("target_root", type=Path)
    parser.add_argument("--distribution", required=True)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--python", required=True)
    parser.add_argument("--pythonpath", required=True)
    parser.add_argument("--timeout", type=int, default=2400)
    args = parser.parse_args(argv)

    points = sorted(
        path
        for path in args.target_root.iterdir()
        if path.is_dir() and POINT_PATTERN.fullmatch(path.name)
    )
    if len(points) != 35:
        raise RuntimeError(f"expected 35 primary RPS points, found {len(points)}")
    status_path = args.target_root / "acc_distribution_matrix_status.json"
    status: dict[str, dict] = {}
    if status_path.exists():
        status = load_json(status_path).get("points", {})
    script = Path(__file__).with_name("run_acc_bench_compare.py")

    for index, point in enumerate(points, 1):
        print(f"[{index:02d}/35] START {point.name}", flush=True)
        source_point = args.source_root / point.name
        contract = point_contract(
            source_point=source_point,
            target_point=point,
            distribution=args.distribution,
            strict=args.strict,
        )
        previous = status.get(point.name)
        if reusable_strict_failure(point, previous, contract):
            result = dict(previous)
            result["elapsed_s"] = 0.0
            result["reused"] = True
        else:
            assert_gpus_clear()
            result = run_point(
                point=point,
                source_point=source_point,
                distribution=args.distribution,
                strict=args.strict,
                python=args.python,
                script=script,
                pythonpath=args.pythonpath,
                timeout=args.timeout,
            )
        status[point.name] = result
        atomic_json(
            status_path,
            {
                "schema": "hisim.acc_distribution_matrix_status.v1",
                "source_root": str(args.source_root.resolve()),
                "target_root": str(args.target_root.resolve()),
                "distribution": args.distribution,
                "strict": args.strict,
                "updated_at_unix": time.time(),
                "points": status,
            },
        )
        print(
            f"[{index:02d}/35] {result['status'].upper()} {point.name} "
            f"elapsed={result['elapsed_s']}s",
            flush=True,
        )
        if result["status"] in {"failed", "timeout"}:
            print(
                f"[{index:02d}/35] ABORTING after non-coverage failure",
                flush=True,
            )
            break

    counts = status_counts(status)
    print(json.dumps(counts, sort_keys=True), flush=True)
    return 0 if not counts.get("failed") and not counts.get("timeout") else 1


if __name__ == "__main__":
    raise SystemExit(main())
