#!/usr/bin/env python3
"""Validate GPU-stage or completed artifacts for a configured sweep."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from alignment_test_config import (
    ConfigError,
    ResolvedConfig,
    apply_environment,
    prepare_compare_root,
)


FINAL_REPORTS = (
    "sweep_report.md",
    "sweep_acc_report.md",
    "sweep_diagnostic_report.md",
    "sweep_results.json",
    "sweep_results_aic.json",
    "sweep_results_acc_bench.json",
)


def require_file(
    issues: list[str],
    point_root: Path,
    relative_path: str,
) -> None:
    path = point_root / relative_path
    if not path.is_file() or path.stat().st_size == 0:
        issues.append(f"{point_root.name}: missing_or_empty={relative_path}")


def require_json(
    issues: list[str],
    point_root: Path,
    relative_path: str,
) -> None:
    path = point_root / relative_path
    require_file(issues, point_root, relative_path)
    if not path.is_file() or path.stat().st_size == 0:
        return
    try:
        json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        issues.append(
            f"{point_root.name}: invalid_json={relative_path}: {exc}"
        )


def point_env_and_prompt_count(
    sweeps: Any,
    scenario: str,
    method: str,
    point: int,
) -> tuple[dict[str, str], int]:
    point_env, _, _ = sweeps.build_point_workload_env(
        scenario,
        method,
        point,
    )
    num_prompts, _ = sweeps.acc_bench_workload(
        method,
        point,
        scenario_key=scenario,
    )
    return point_env, num_prompts


def validate_gpu_point(
    sweeps: Any,
    issues: list[str],
    run_root: Path,
    scenario: str,
    method: str,
    point: int,
) -> None:
    point_root = run_root / f"sweep_{scenario}_{method}_point_{point}"
    point_env, num_prompts = point_env_and_prompt_count(
        sweeps,
        scenario,
        method,
        point,
    )
    scenario_config = sweeps.SCENARIOS[scenario]
    workload_path_value = str(
        point_env.get("CANONICAL_WORKLOAD_PATH") or ""
    ).strip()
    workload_path = Path(workload_path_value) if workload_path_value else None

    for relative_path in (
        "raw_sglang/raw_events.jsonl",
        "raw_sglang/client_metrics.jsonl",
        "actual/events.jsonl",
        "actual/requests.jsonl",
        "actual/client_metrics.jsonl",
        "actual/summary.json",
    ):
        require_file(issues, point_root, relative_path)

    if not sweeps.raw_lead_available(
        point_root,
        method,
        input_len=int(scenario_config["input_len"]),
        output_len=int(scenario_config["output_len"]),
        num_prompts=num_prompts,
        workload_path=workload_path,
        workload_env=point_env,
    ):
        issues.append(f"{point_root.name}: raw_lead_not_reusable")
    if not sweeps.actual_data_available(point_root):
        issues.append(f"{point_root.name}: actual_not_reusable")
    if (
        method == "single_batch"
        and sweeps.actual_torch_profile_enabled(point_env)
        and not sweeps.actual_torch_profile_available(point_root)
    ):
        issues.append(
            f"{point_root.name}: actual_torch_profile_not_reusable"
        )
    if sweeps.is_actual_config_stale(point_root, point_env):
        issues.append(f"{point_root.name}: actual_config_stale")
    if (
        sweeps.workload_text_validation_applicable(
            point_env,
            phase="actual",
        )
        and not sweeps.workload_text_guard_matches(
            point_root,
            "actual",
            point_env,
        )
    ):
        issues.append(f"{point_root.name}: actual_text_guard_not_reusable")


def validate(
    sweeps: Any,
    resolved: ResolvedConfig,
    phase: str,
) -> dict[str, Any]:
    run_root = resolved.compare_root
    scenarios = tuple(resolved.suite["scenarios"])
    methods = tuple(resolved.suite["methods"])
    points = tuple(resolved.suite["points"])
    issues: list[str] = []
    point_results: dict[str, dict[str, Any]] = {}
    mape_use_raw = resolved.environment.get("MAPE_USE_RAW", "1") == "1"

    for method in methods:
        for scenario in scenarios:
            if phase == "complete" and not sweeps.check_scenario_method_results(
                method,
                scenario,
                points,
                mape_use_raw=mape_use_raw,
            ):
                issues.append(f"sweep_{scenario}_{method}: block_check_failed")

            for point in points:
                point_root = (
                    run_root / f"sweep_{scenario}_{method}_point_{point}"
                )
                before = len(issues)
                validate_gpu_point(
                    sweeps,
                    issues,
                    run_root,
                    scenario,
                    method,
                    point,
                )

                if phase == "complete":
                    for relative_path in (
                        "hisim_real/events.jsonl",
                        "hisim_real/iteration.jsonl",
                        "hisim_real/request.jsonl",
                        "hisim_aic/events.jsonl",
                        "hisim_aic/iteration.jsonl",
                        "hisim_aic/request.jsonl",
                    ):
                        require_file(issues, point_root, relative_path)

                    require_json(
                        issues,
                        point_root,
                        "compare_semantic_two_axis/"
                        "raw_hisim_client_mape.json",
                    )
                    require_json(
                        issues,
                        point_root,
                        "compare_aic/raw_hisim_aic_client_mape.json",
                    )
                    if not sweeps.hisim_replay_available(point_root):
                        issues.append(
                            f"{point_root.name}: hisim_replay_not_reusable"
                        )
                    if not sweeps.aic_replay_available(point_root):
                        issues.append(
                            f"{point_root.name}: aic_replay_not_reusable"
                        )

                    point_env, _ = point_env_and_prompt_count(
                        sweeps,
                        scenario,
                        method,
                        point,
                    )
                    if sweeps.is_aic_config_stale(point_root, point_env):
                        issues.append(
                            f"{point_root.name}: aic_config_stale"
                        )

                    if method == "rps":
                        require_json(
                            issues,
                            point_root,
                            "acc_bench/compare/acc_bench_mape.json",
                        )
                        acc_path = sweeps.existing_acc_bench_result_path(
                            point_root
                        )
                        if acc_path is None:
                            issues.append(
                                f"{point_root.name}: acc_bench_not_reusable"
                            )
                        else:
                            try:
                                acc_report = json.loads(
                                    acc_path.read_text(encoding="utf-8")
                                )
                            except Exception as exc:
                                issues.append(
                                    f"{point_root.name}: "
                                    f"acc_bench_invalid_json: {exc}"
                                )
                            else:
                                if not (
                                    sweeps.acc_bench_result_matches_raw_lead(
                                        point_root,
                                        acc_report,
                                        point_env,
                                    )
                                ):
                                    issues.append(
                                        f"{point_root.name}: "
                                        "acc_bench_does_not_match_raw_lead"
                                    )

                point_results[point_root.name] = {
                    "ok": len(issues) == before,
                    "issue_count": len(issues) - before,
                }

    if phase == "complete":
        for relative_path in FINAL_REPORTS:
            path = run_root / relative_path
            if not path.is_file() or path.stat().st_size == 0:
                issues.append(
                    f"run_root: missing_or_empty={relative_path}"
                )

    expected_count = len(methods) * len(scenarios) * len(points)
    return {
        "schema": "hisim_configured_sweep_validation.v1",
        "phase": phase,
        "run_root": str(run_root),
        "config_sha256": resolved.config_sha256,
        "expected_point_count": expected_count,
        "observed_point_count": len(point_results),
        "ok": not issues and len(point_results) == expected_count,
        "issues": issues,
        "points": point_results,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate configured GPU or complete sweep artifacts."
    )
    parser.add_argument("--compare-root", type=Path, required=True)
    parser.add_argument(
        "--phase",
        choices=("gpu", "complete"),
        required=True,
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        resolved, _ = prepare_compare_root(args.compare_root)
    except ConfigError as exc:
        print(f"[validate] config error: {exc}", file=sys.stderr)
        return 2
    apply_environment(resolved)

    # Import only after applying COMPARE_ROOT and all test conditions because
    # run_sweeps captures them at module import time.
    from hisim.align import run_sweeps as sweeps

    result = validate(sweeps, resolved, args.phase)
    output = args.output
    if output is None:
        output = resolved.compare_root / (
            "gpu_phase_validation.json"
            if args.phase == "gpu"
            else "full_validation.json"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    if result["ok"]:
        print(
            f"[validate] {args.phase} phase passed: "
            f"points={result['observed_point_count']}/"
            f"{result['expected_point_count']} artifact={output}"
        )
        return 0

    print(
        f"[validate] {args.phase} phase FAILED: "
        f"issues={len(result['issues'])} "
        f"points={result['observed_point_count']}/"
        f"{result['expected_point_count']} artifact={output}",
        file=sys.stderr,
    )
    if not args.quiet:
        for issue in result["issues"][:50]:
            print(f"[validate]   {issue}", file=sys.stderr)
        if len(result["issues"]) > 50:
            print(
                f"[validate]   ... "
                f"{len(result['issues']) - 50} additional issues",
                file=sys.stderr,
            )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
