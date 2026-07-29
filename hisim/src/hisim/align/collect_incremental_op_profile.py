#!/usr/bin/env python3
"""Collect real SGLang operator profiles without replacing measured artifacts."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


POINT_RE = re.compile(
    r"^sweep_(?P<scenario>a|b|b_mixed|c|d)_"
    r"(?P<method>single_batch|rps)_point_(?P<point>\d+)$"
)


def file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            if isinstance(value, dict):
                rows.append(value)
    return rows


def parse_run_command_env(path: Path) -> dict[str, str]:
    """Read the generated one-assignment-per-line ``env`` command."""
    values: dict[str, str] = {}
    in_env = False
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not in_env:
            if stripped == "env \\":
                in_env = True
            continue
        if stripped.startswith("bash "):
            break
        if stripped.endswith("\\"):
            stripped = stripped[:-1].rstrip()
        if not stripped:
            continue
        tokens = shlex.split(stripped)
        if len(tokens) != 1 or "=" not in tokens[0]:
            raise ValueError(f"unsupported generated command line: {raw_line!r}")
        key, value = tokens[0].split("=", 1)
        values[key] = value
    if not values:
        raise ValueError(f"no generated environment found in {path}")
    return values


def completed_single_batch_points(compare_root: Path) -> list[Path]:
    points = []
    for point_root in sorted(compare_root.glob("sweep_*_single_batch_point_*")):
        match = POINT_RE.match(point_root.name)
        if (
            match
            and (point_root / "run_command.sh").is_file()
            and (point_root / "actual/client_metrics.jsonl").is_file()
            and (point_root / "actual/requests.jsonl").is_file()
            and (point_root / "hisim_aic/aic_op_breakdown.jsonl").is_file()
        ):
            points.append(point_root)
    return points


def validate_point(point_root: Path) -> re.Match[str]:
    match = POINT_RE.match(point_root.name)
    if match is None:
        raise ValueError(f"invalid sweep point directory: {point_root}")
    if match.group("method") != "single_batch":
        raise ValueError(
            "incremental real op profiling currently supports single_batch only; "
            "RPS bench_serving requires a separate profiler workload contract"
        )
    required = (
        "run_command.sh",
        "actual/client_metrics.jsonl",
        "actual/events.jsonl",
        "actual/requests.jsonl",
        "hisim_aic/aic_op_breakdown.jsonl",
    )
    missing = [name for name in required if not (point_root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{point_root.name} is incomplete; missing {', '.join(missing)}"
        )
    return match


def staged_environment(
    point_root: Path,
    staging_point: Path,
    align_dir: Path,
) -> dict[str, str]:
    values = os.environ.copy()
    values.update(parse_run_command_env(point_root / "run_command.sh"))
    stage_actual = staging_point / "actual"
    values.update(
        {
            "RUN_ROOT": str(staging_point),
            "ACTUAL_DIR": str(stage_actual),
            "HISIM_DIR": str(staging_point / "hisim_real"),
            "COMPARE_DIR": str(staging_point / "compare_semantic_two_axis"),
            "RAW_DIR": str(staging_point / "raw_sglang"),
            "AIC_HISIM_DIR": str(staging_point / "hisim_aic"),
            "AIC_COMPARE_DIR": str(staging_point / "compare_aic"),
            "ACTUAL_SGLANG_TORCH_PROFILE": "1",
            "ACTUAL_SGLANG_TORCH_PROFILE_DIR": str(
                stage_actual / "torch_profile"
            ),
            "ACTUAL_SGLANG_TORCH_PROFILE_ACTIVITIES": "CPU,GPU",
            "ACTUAL_SGLANG_TORCH_PROFILE_PREFIX": "actual_op_profile",
            "ACTUAL_SGLANG_PROFILE_RID_PREFIX": "actual_op_profile_probe",
            "SKIP_COLLECT": "0",
            "SKIP_REPLAY": "1",
            "SKIP_COMPARE": "1",
            "RAW_SGLANG_COLLECT": "0",
            "SKIP_RAW_SGLANG_COLLECT": "1",
            "AIC_HISIM_REPLAY": "0",
            "SKIP_AIC_REPLAY": "1",
            "SKIP_AIC_COMPARE": "1",
            "FORCE_RECOLLECT": "0",
            "FORCE_PREPARE_MODEL": "0",
        }
    )
    values.setdefault("COMPARE_PACKAGE_ROOT", str(align_dir))
    return values


def validate_staging_profile(stage_actual: Path) -> dict[str, Any]:
    manifest_path = stage_actual / "torch_profile_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"profiler manifest was not produced: {manifest_path}")
    manifest = load_json(manifest_path)
    trace_files = [Path(item) for item in manifest.get("trace_files") or []]
    existing = [path for path in trace_files if path.is_file()]
    if not existing:
        raise RuntimeError(f"profiler manifest contains no usable trace: {manifest_path}")
    events = load_jsonl(stage_actual / "events.jsonl")
    if not any(
        row.get("event") == "actual_torch_profile_probe_request_begin"
        for row in events
    ):
        raise RuntimeError("profile probe begin event is missing")
    if not any(
        row.get("event") == "actual_torch_profile_manifest" for row in events
    ):
        raise RuntimeError("profile manifest event is missing")
    return manifest


def copy_profile_sidecar(
    point_root: Path,
    stage_actual: Path,
    manifest: dict[str, Any],
    *,
    force: bool,
) -> Path:
    actual_dir = point_root / "actual"
    final_dir = actual_dir / "op_profile"
    if final_dir.exists() and not force:
        raise FileExistsError(
            f"{final_dir} already exists; pass --force to replace it recoverably"
        )

    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    promote_dir = actual_dir / f".op_profile.promote.{os.getpid()}"
    if promote_dir.exists():
        shutil.rmtree(promote_dir)
    promote_dir.mkdir(parents=True)

    profile_dest = promote_dir / "torch_profile"
    shutil.copytree(stage_actual / "torch_profile", profile_dest)
    for name in (
        "events.jsonl",
        "server.log",
        "client.stdout.log",
        "client.stderr.log",
        "torch_profile_probe_response.json",
        "generate_batch_payload.json",
    ):
        source = stage_actual / name
        if source.is_file():
            shutil.copy2(source, promote_dir / name)

    copied_traces = sorted(
        path
        for path in profile_dest.rglob("*.trace.json*")
        if path.is_file()
    )
    final_traces = [
        (final_dir / path.relative_to(promote_dir)).resolve()
        for path in copied_traces
    ]
    promoted_manifest = dict(manifest)
    promoted_manifest["profile_dir"] = str((final_dir / "torch_profile").resolve())
    promoted_manifest["trace_files"] = [str(path) for path in final_traces]
    promoted_manifest["incremental_sidecar"] = True
    promoted_manifest["measured_actual_artifacts_replaced"] = False
    (promote_dir / "torch_profile_manifest.json").write_text(
        json.dumps(promoted_manifest, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )

    provenance = {
        "schema": "hisim.incremental_op_profile.v1",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "point_root": str(point_root.resolve()),
        "source_run_command": str((point_root / "run_command.sh").resolve()),
        "source_run_command_sha256": file_sha256(point_root / "run_command.sh"),
        "measured_actual_sha256": {
            name: file_sha256(actual_dir / name)
            for name in (
                "client_metrics.jsonl",
                "events.jsonl",
                "requests.jsonl",
                "summary.json",
            )
        },
        "profile_trace_count": len(final_traces),
        "profile_trace_files": [str(path) for path in final_traces],
        "promotion_policy": (
            "sidecar_only; measured actual/raw/ACC/HiSim/AIC replay artifacts "
            "were not replaced"
        ),
    }
    (promote_dir / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    if final_dir.exists():
        backup = actual_dir / f"op_profile.backup.{timestamp}"
        final_dir.rename(backup)
    promote_dir.rename(final_dir)
    return final_dir


def refresh_diagnostics(
    point_root: Path,
    *,
    python: Path,
    align_dir: Path,
) -> None:
    actual_dir = point_root / "actual"
    aic_dir = point_root / "hisim_aic"
    compare_dir = point_root / "compare_aic"
    raw_dir = point_root / "raw_sglang"
    compare_dir.mkdir(parents=True, exist_ok=True)

    compare_cmd = [
        str(python),
        str(align_dir / "compare_traces.py"),
        "--actual-dir",
        str(actual_dir),
        "--hisim-dir",
        str(aic_dir),
        "--out-dir",
        str(compare_dir),
    ]
    if (raw_dir / "raw_events.jsonl").is_file():
        compare_cmd.extend(["--raw-dir", str(raw_dir)])
    subprocess.run(compare_cmd, cwd=align_dir, env=os.environ, check=True)

    summary_rows = load_jsonl(compare_dir / "torch_profile_batch_summary.jsonl")
    if not summary_rows:
        raise RuntimeError("compare refresh produced no torch profile batch rows")
    if any(
        row.get("profile_artifact_source") != "incremental_sidecar"
        for row in summary_rows
    ):
        raise RuntimeError("compare refresh did not consume the incremental sidecar")
    if not any(int(row.get("gpu_kernel_count") or 0) > 0 for row in summary_rows):
        raise RuntimeError("profile summary contains no GPU kernel evidence")

    visual_cmd = [
        str(python),
        str(align_dir / "visualize_aic_op_breakdown.py"),
        "--actual-dir",
        str(actual_dir),
        "--hisim-dir",
        str(aic_dir),
        "--compare-dir",
        str(compare_dir),
        "--out-dir",
        str(compare_dir / "op_breakdown_visual"),
    ]
    subprocess.run(visual_cmd, cwd=align_dir, env=os.environ, check=True)
    required = (
        compare_dir / "op_breakdown_visual/aic_sglang_op_breakdown.json",
        compare_dir / "op_breakdown_visual/aic_sglang_op_breakdown.md",
        compare_dir / "op_breakdown_visual/aic_sglang_op_breakdown.png",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "op-breakdown refresh is incomplete: " + ", ".join(missing)
        )


def collect_point(
    point_root: Path,
    *,
    compare_root: Path,
    python: Path,
    align_dir: Path,
    force: bool,
    keep_staging: bool,
) -> None:
    validate_point(point_root)
    sidecar = point_root / "actual/op_profile"
    if sidecar.exists() and not force:
        print(f"[op-profile] SKIP existing sidecar: {point_root.name}")
        return

    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    staging_point = (
        compare_root
        / ".op_profile_staging"
        / f"{point_root.name}.{timestamp}.{os.getpid()}"
    )
    staging_point.mkdir(parents=True, exist_ok=False)
    env = staged_environment(point_root, staging_point, align_dir)
    print(f"[op-profile] COLLECT {point_root.name}")
    print(f"[op-profile] staging={staging_point}")
    try:
        subprocess.run(
            ["bash", str(align_dir / "run_align_pipeline.sh")],
            cwd=align_dir,
            env=env,
            check=True,
        )
        stage_actual = staging_point / "actual"
        manifest = validate_staging_profile(stage_actual)
        final_sidecar = copy_profile_sidecar(
            point_root,
            stage_actual,
            manifest,
            force=force,
        )
        refresh_diagnostics(
            point_root,
            python=python,
            align_dir=align_dir,
        )
        print(f"[op-profile] COMPLETE {point_root.name}: {final_sidecar}")
    finally:
        if staging_point.exists() and not keep_staging:
            shutil.rmtree(staging_point)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-root", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--align-dir", type=Path, required=True)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--all-completed-single-batch", action="store_true")
    target.add_argument("--point-root", type=Path)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--keep-staging", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    compare_root = args.compare_root.resolve()
    align_dir = args.align_dir.resolve()
    python = args.python.resolve()
    if args.all_completed_single_batch:
        points = completed_single_batch_points(compare_root)
    else:
        points = [args.point_root.resolve()]
    if not points:
        raise SystemExit("no completed single-batch points found")
    for point_root in points:
        collect_point(
            point_root,
            compare_root=compare_root,
            python=python,
            align_dir=align_dir,
            force=args.force,
            keep_staging=args.keep_staging,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
