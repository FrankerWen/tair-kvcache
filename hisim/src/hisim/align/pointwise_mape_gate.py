#!/usr/bin/env python3
"""Fail-closed per-point integrity and MAPE gate for configured sweeps."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

from alignment_test_config import (
    ConfigError,
    VALID_METHODS,
    VALID_SCENARIOS,
    apply_environment,
    prepare_compare_root,
)


GATE_SCHEMA = "hisim_pointwise_mape_gate.v1"
REVIEW_SCHEMA = "hisim_pointwise_mape_reviews.v1"
GATE_FILENAME = "pointwise_gate.json"
REVIEWS_FILENAME = "pointwise_reviews.json"
NATURAL_CLASSIFICATION = "natural_unmodeled"
OPERATOR_CLASSIFICATION = "operator_error"
REVIEW_CLASSIFICATIONS = (
    NATURAL_CLASSIFICATION,
    OPERATOR_CLASSIFICATION,
)
MAPE_REVIEW_EXIT_CODE = 3
INTEGRITY_EXIT_CODE = 2

MISMATCH_FIELDS = (
    "batch_index_mismatch_count",
    "mode_mismatch_count",
    "order_mismatch_count",
    "output_length_mismatch_count",
    "rank_mismatch_count",
    "rid_list_mismatch_count",
    "shape_mismatch_count",
    "strict_mismatch_count",
)


def expected_request_count_from_resolved(
    resolved: Any,
    method: str,
    scenario: str,
    point: int,
) -> int:
    if method == "single_batch":
        return int(point)
    apply_environment(resolved)
    import run_sweeps

    num_prompts, _ = run_sweeps.acc_bench_workload(
        method,
        point,
        scenario_key=scenario,
    )
    return int(num_prompts)


def utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def point_key(method: str, scenario: str, point: int) -> str:
    return f"{method}/{scenario}/{point}"


def point_root_path(
    compare_root: Path,
    method: str,
    scenario: str,
    point: int,
) -> Path:
    return compare_root / f"sweep_{scenario}_{method}_point_{point}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_json(
    path: Path,
    issues: list[str],
    label: str,
) -> dict[str, Any] | None:
    if not path.is_file() or path.stat().st_size == 0:
        issues.append(f"missing_or_empty:{label}")
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        issues.append(f"invalid_json:{label}:{exc}")
        return None
    if not isinstance(payload, dict):
        issues.append(f"invalid_object:{label}")
        return None
    return payload


def _as_finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def check_request_completeness(
    point_root: Path,
    expected_request_count: int,
    issues: list[str],
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "expected_request_count": expected_request_count,
    }
    raw_summary = load_json(
        point_root / "raw_sglang" / "summary.json",
        issues,
        "raw_sglang/summary.json",
    )
    actual_summary = load_json(
        point_root / "actual" / "summary.json",
        issues,
        "actual/summary.json",
    )
    if raw_summary is not None:
        raw_counts = {
            key: raw_summary.get(key)
            for key in ("num_requests", "completed")
        }
        result["raw"] = raw_counts
        present_raw_counts = {
            key: value
            for key, value in raw_counts.items()
            if value is not None
        }
        if not present_raw_counts:
            issues.append("raw_request_count:missing")
        for key, value in raw_counts.items():
            if value is None:
                continue
            if value != expected_request_count:
                issues.append(
                    f"raw_request_count:{key}={value}:"
                    f"expected={expected_request_count}"
                )
    if actual_summary is not None:
        actual_counts = {
            key: actual_summary.get(key)
            for key in (
                "request_count",
                "finished_request_count",
                "output_length_mismatch_count",
            )
        }
        result["actual"] = actual_counts
        for key in ("request_count", "finished_request_count"):
            if actual_counts[key] != expected_request_count:
                issues.append(
                    f"actual_request_count:{key}={actual_counts[key]}:"
                    f"expected={expected_request_count}"
                )
        if actual_counts["output_length_mismatch_count"] != 0:
            issues.append(
                "actual_output_length_mismatch_count="
                f"{actual_counts['output_length_mismatch_count']}"
            )

    requests_path = point_root / "actual" / "requests.jsonl"
    request_rids: list[str] = []
    health_rids: list[str] = []
    invalid_rows = 0
    if not requests_path.is_file() or requests_path.stat().st_size == 0:
        issues.append("missing_or_empty:actual/requests.jsonl")
    else:
        with requests_path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    invalid_rows += 1
                    issues.append(
                        f"invalid_jsonl:actual/requests.jsonl:{line_number}"
                    )
                    continue
                rid = str(
                    row.get("rid")
                    or row.get("request_id")
                    or ""
                )
                if not rid:
                    invalid_rows += 1
                    issues.append(
                        f"missing_rid:actual/requests.jsonl:{line_number}"
                    )
                    continue
                request_rids.append(rid)
                if re.search(r"(^|[_-])health($|[_-])", rid, re.IGNORECASE):
                    health_rids.append(rid)
        if len(request_rids) != expected_request_count:
            issues.append(
                f"actual_request_rows={len(request_rids)}:"
                f"expected={expected_request_count}"
            )
        if len(set(request_rids)) != len(request_rids):
            issues.append("actual_request_rids_not_unique")
        if health_rids:
            issues.append(
                f"health_requests_in_actual={len(health_rids)}"
            )
    result["actual_requests_jsonl"] = {
        "row_count": len(request_rids),
        "unique_rid_count": len(set(request_rids)),
        "health_rid_count": len(health_rids),
        "invalid_row_count": invalid_rows,
    }
    result["_request_rids"] = request_rids
    return result


def check_profile(
    point_root: Path,
    expected_gpu_count: int,
    request_rids: Iterable[str],
    issues: list[str],
) -> dict[str, Any]:
    manifest_path = point_root / "actual" / "torch_profile_manifest.json"
    manifest = load_json(
        manifest_path,
        issues,
        "actual/torch_profile_manifest.json",
    )
    if manifest is None:
        return {
            "expected_trace_file_count": expected_gpu_count,
            "trace_file_count": 0,
        }
    trace_values = manifest.get("trace_files")
    if not isinstance(trace_values, list) or not all(
        isinstance(value, str) and value for value in trace_values
    ):
        issues.append("invalid_profile_trace_files")
        trace_values = []
    trace_paths = [
        Path(value)
        if Path(value).is_absolute()
        else manifest_path.parent / value
        for value in trace_values
    ]
    missing = [
        str(path)
        for path in trace_paths
        if not path.is_file() or path.stat().st_size == 0
    ]
    if len(trace_paths) != expected_gpu_count:
        issues.append(
            f"profile_trace_file_count={len(trace_paths)}:"
            f"expected={expected_gpu_count}"
        )
    if len({str(path.resolve()) for path in trace_paths}) != len(trace_paths):
        issues.append("profile_trace_files_not_unique")
    if missing:
        issues.append(f"profile_trace_files_missing={len(missing)}")

    probe_values = manifest.get("profile_probe_rid_list") or []
    if not isinstance(probe_values, list):
        issues.append("invalid_profile_probe_rid_list")
        probe_values = []
    official = set(request_rids)
    overlap = sorted(official.intersection(str(value) for value in probe_values))
    if overlap:
        issues.append(f"profile_probe_rid_leaked={overlap[0]}")
    return {
        "expected_trace_file_count": expected_gpu_count,
        "trace_file_count": len(trace_paths),
        "existing_nonempty_trace_file_count": len(trace_paths) - len(missing),
        "unique_trace_file_count": len(
            {str(path.resolve()) for path in trace_paths}
        ),
        "profile_probe_rid_count": len(probe_values),
        "profile_probe_official_overlap_count": len(overlap),
        "missing_trace_files": missing,
    }


def check_semantic_summary(
    point_root: Path,
    relative_dir: str,
    *,
    allow_predictor_count_mismatch: bool,
    issues: list[str],
    warnings: list[str],
) -> dict[str, Any]:
    summary = load_json(
        point_root / relative_dir / "summary.json",
        issues,
        f"{relative_dir}/summary.json",
    )
    if summary is None:
        return {}
    selected = {
        key: summary.get(key)
        for key in (
            *MISMATCH_FIELDS,
            "semantic_mismatch_count",
            "torch_profile_trace_file_count",
        )
    }
    for key in MISMATCH_FIELDS:
        if summary.get(key) != 0:
            issues.append(
                f"{relative_dir}:{key}={summary.get(key)}"
            )

    mismatch_count = summary.get("semantic_mismatch_count", 0)
    error_counts = summary.get(
        "semantic_error_mismatch_counts_by_type",
        {},
    )
    if not isinstance(error_counts, dict):
        issues.append(
            f"{relative_dir}:invalid_semantic_error_mismatch_counts"
        )
        error_counts = {}
    non_predictor_errors = {
        str(key): value
        for key, value in error_counts.items()
        if key != "predictor_replay" and value
    }
    if non_predictor_errors:
        issues.append(
            f"{relative_dir}:non_predictor_semantic_errors="
            f"{non_predictor_errors}"
        )
    predictor_count = int(error_counts.get("predictor_replay", 0) or 0)
    if allow_predictor_count_mismatch:
        if predictor_count:
            kind = summary.get("first_semantic_mismatch_kind")
            if kind != "predictor_event_count_mismatch":
                issues.append(
                    f"{relative_dir}:unexpected_predictor_mismatch={kind}"
                )
            else:
                warnings.append(
                    f"{relative_dir}:predictor_event_count_mismatch="
                    f"{predictor_count}"
                )
        unexplained = int(mismatch_count or 0) - predictor_count
        if unexplained > 0:
            issues.append(
                f"{relative_dir}:unexplained_semantic_mismatch_count="
                f"{unexplained}"
            )
    elif mismatch_count != 0:
        issues.append(
            f"{relative_dir}:semantic_mismatch_count={mismatch_count}"
        )
    selected["semantic_error_mismatch_counts_by_type"] = error_counts
    return selected


def check_aic_coverage(
    point_root: Path,
    issues: list[str],
) -> dict[str, Any]:
    breakdown_path = point_root / "hisim_aic" / "aic_op_breakdown.jsonl"
    row_count = 0
    invalid_rows = 0
    oom_count = 0
    kv_cache_oom_count = 0
    nonpositive_latency_count = 0
    source_counts: Counter[str] = Counter()
    if not breakdown_path.is_file() or breakdown_path.stat().st_size == 0:
        issues.append("missing_or_empty:hisim_aic/aic_op_breakdown.jsonl")
    else:
        with breakdown_path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    invalid_rows += 1
                    issues.append(
                        "invalid_jsonl:hisim_aic/aic_op_breakdown.jsonl:"
                        f"{line_number}"
                    )
                    continue
                row_count += 1
                oom_count += int(bool(row.get("oom")))
                kv_cache_oom_count += int(bool(row.get("kv_cache_oom")))
                latency = _as_finite_number(
                    row.get("final_predicted_latency_s")
                )
                if latency is None or latency <= 0:
                    nonpositive_latency_count += 1
                op_source = row.get("op_source") or {}
                if isinstance(op_source, dict):
                    source_counts.update(str(value) for value in op_source.values())
        if row_count == 0:
            issues.append("empty_aic_op_breakdown")
        if oom_count:
            issues.append(f"aic_oom_batch_count={oom_count}")
        if kv_cache_oom_count:
            issues.append(f"aic_kv_cache_oom_batch_count={kv_cache_oom_count}")
        if nonpositive_latency_count:
            issues.append(
                "aic_nonpositive_or_nonfinite_latency_count="
                f"{nonpositive_latency_count}"
            )

    stderr_path = point_root / "hisim_aic" / "replay.stderr.log"
    fatal_patterns = (
        "PerfDataNotAvailableError",
        "No performance data available",
        "CUDA out of memory",
    )
    stderr_hits: list[str] = []
    if stderr_path.is_file():
        text = stderr_path.read_text(encoding="utf-8", errors="replace")
        stderr_hits = [pattern for pattern in fatal_patterns if pattern in text]
        if stderr_hits:
            issues.append(f"aic_replay_fatal_signals={stderr_hits}")
    return {
        "row_count": row_count,
        "invalid_row_count": invalid_rows,
        "oom_batch_count": oom_count,
        "kv_cache_oom_batch_count": kv_cache_oom_count,
        "nonpositive_or_nonfinite_latency_count": nonpositive_latency_count,
        "op_source_counts": dict(sorted(source_counts.items())),
        "replay_fatal_signals": stderr_hits,
    }


def read_mape(
    point_root: Path,
    method: str,
    expected_request_count: int,
    issues: list[str],
) -> tuple[Path, dict[str, Any]]:
    if method == "rps":
        relative = Path("acc_bench/compare/acc_bench_mape.json")
        contract = "formal_acc_bench"
    else:
        relative = Path("compare_aic/raw_hisim_aic_stdout_mape.json")
        contract = "single_batch_diagnostic_raw_vs_hisim_aic"
    path = point_root / relative
    report = load_json(path, issues, str(relative))
    result: dict[str, Any] = {
        "contract": contract,
        "artifact": str(path),
        "artifact_sha256": sha256_file(path) if path.is_file() else None,
        "mean_mape_percent": None,
        "metrics": {},
    }
    if report is None:
        return path, result
    if report.get("baseline") != "raw":
        issues.append(f"mape_baseline={report.get('baseline')}:expected=raw")
    if method == "rps":
        if report.get("schema") != "hisim_acc_bench_compare.v2":
            issues.append(f"unexpected_acc_schema={report.get('schema')}")
        if report.get("baseline_time_domain") != "bench_serving_client":
            issues.append(
                "unexpected_acc_time_domain="
                f"{report.get('baseline_time_domain')}"
            )
        completed = report.get("completed") or {}
        for source in ("raw", "hisim_aic"):
            if completed.get(source) != expected_request_count:
                issues.append(
                    f"acc_completed:{source}={completed.get(source)}:"
                    f"expected={expected_request_count}"
                )
    mean_mape = _as_finite_number(report.get("mean_mape_percent"))
    if mean_mape is None:
        issues.append("invalid_mean_mape_percent")
    result["mean_mape_percent"] = mean_mape
    metric_values: dict[str, float] = {}
    metrics = report.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        issues.append("missing_mape_metrics")
    else:
        for metric, values in metrics.items():
            if not isinstance(values, dict):
                issues.append(f"invalid_mape_metric={metric}")
                continue
            value = _as_finite_number(values.get("mape_percent"))
            if value is None:
                issues.append(f"invalid_metric_mape={metric}")
                continue
            metric_values[str(metric)] = value
    result["metrics"] = dict(sorted(metric_values.items()))
    return path, result


def load_reviews(
    compare_root: Path,
    issues: list[str] | None = None,
) -> dict[str, Any]:
    path = compare_root / REVIEWS_FILENAME
    if not path.exists():
        return {
            "schema": REVIEW_SCHEMA,
            "reviews": {},
        }
    local_issues = issues if issues is not None else []
    payload = load_json(path, local_issues, REVIEWS_FILENAME)
    if payload is None:
        return {
            "schema": REVIEW_SCHEMA,
            "reviews": {},
        }
    if payload.get("schema") != REVIEW_SCHEMA:
        local_issues.append(
            f"invalid_review_schema={payload.get('schema')}"
        )
    if not isinstance(payload.get("reviews"), dict):
        local_issues.append("invalid_reviews_mapping")
        payload["reviews"] = {}
    return payload


def matching_review(
    reviews: Mapping[str, Any],
    key: str,
    *,
    config_sha256: str,
    review_contract_sha256: str,
    mape_sha256: str | None,
) -> tuple[dict[str, Any] | None, str | None]:
    entries = reviews.get("reviews")
    if not isinstance(entries, Mapping):
        return None, "reviews_mapping_missing"
    entry = entries.get(key)
    if entry is None:
        return None, "review_missing"
    if not isinstance(entry, dict):
        return None, "review_not_object"
    if entry.get("classification") not in REVIEW_CLASSIFICATIONS:
        return None, "classification_not_accepted"
    if not str(entry.get("reason") or "").strip():
        return None, "review_reason_missing"
    stored_review_contract_sha256 = entry.get("review_contract_sha256")
    if stored_review_contract_sha256 is None:
        # Preserve fail-closed behavior for reviews written before the
        # dedicated contract existed. They can be explicitly rebound after
        # the current point and MAPE artifact pass integrity checks.
        if entry.get("config_sha256") != config_sha256:
            return None, "review_config_sha256_stale"
    elif stored_review_contract_sha256 != review_contract_sha256:
        return None, "review_contract_sha256_stale"
    if not mape_sha256 or entry.get("mape_sha256") != mape_sha256:
        return None, "review_mape_sha256_stale"
    return entry, None


def evaluate_point(
    *,
    compare_root: Path,
    config_sha256: str,
    chain: str,
    method: str,
    scenario: str,
    point: int,
    threshold_percent: float,
    expected_gpu_count: int,
    expected_request_count: int,
    review_contract_sha256: str | None = None,
) -> tuple[int, dict[str, Any]]:
    point_root = point_root_path(compare_root, method, scenario, point)
    issues: list[str] = []
    warnings: list[str] = []
    request_check = check_request_completeness(
        point_root,
        expected_request_count,
        issues,
    )
    profile_check: dict[str, Any] | None = None
    if method == "single_batch":
        profile_check = check_profile(
            point_root,
            expected_gpu_count,
            request_check.pop("_request_rids", []),
            issues,
        )
    else:
        request_check.pop("_request_rids", None)

    semantic: dict[str, Any] = {}
    if chain == "acc-debug":
        semantic["actual_vs_hisim_real"] = check_semantic_summary(
            point_root,
            "compare_semantic_two_axis",
            allow_predictor_count_mismatch=False,
            issues=issues,
            warnings=warnings,
        )
        semantic["actual_vs_hisim_aic"] = check_semantic_summary(
            point_root,
            "compare_aic",
            allow_predictor_count_mismatch=True,
            issues=issues,
            warnings=warnings,
        )
    aic_coverage = check_aic_coverage(point_root, issues)
    mape_path, mape = read_mape(
        point_root,
        method,
        expected_request_count,
        issues,
    )

    high_metrics = {
        metric: value
        for metric, value in mape.get("metrics", {}).items()
        if value > threshold_percent
    }
    mean_mape = mape.get("mean_mape_percent")
    if isinstance(mean_mape, (int, float)) and mean_mape > threshold_percent:
        high_metrics["mean_mape_percent"] = float(mean_mape)
    high_metrics = dict(
        sorted(high_metrics.items(), key=lambda item: (-item[1], item[0]))
    )

    reviews = load_reviews(compare_root, issues)
    key = point_key(method, scenario, point)
    review, review_mismatch = matching_review(
        reviews,
        key,
        config_sha256=config_sha256,
        review_contract_sha256=(
            review_contract_sha256 or config_sha256
        ),
        mape_sha256=mape.get("artifact_sha256"),
    )
    if issues:
        status = "failed_integrity"
        exit_code = INTEGRITY_EXIT_CODE
    elif high_metrics and review is None:
        status = "requires_review"
        exit_code = MAPE_REVIEW_EXIT_CODE
    elif high_metrics:
        status = (
            "accepted_operator_error"
            if review.get("classification") == OPERATOR_CLASSIFICATION
            else "accepted_natural_deviation"
        )
        exit_code = 0
    else:
        status = "passed"
        exit_code = 0

    payload: dict[str, Any] = {
        "schema": GATE_SCHEMA,
        "created_at": utc_iso(),
        "compare_root": str(compare_root),
        "point_root": str(point_root),
        "point_key": key,
        "method": method,
        "scenario": scenario,
        "point": point,
        "chain": chain,
        "config_sha256": config_sha256,
        "review_contract_sha256": (
            review_contract_sha256 or config_sha256
        ),
        "threshold_percent": threshold_percent,
        "status": status,
        "exit_code": exit_code,
        "integrity": {
            "ok": not issues,
            "issues": issues,
            "warnings": warnings,
            "requests": request_check,
            "torch_profile": profile_check,
            "semantics": semantic,
            "aic_coverage": aic_coverage,
        },
        "mape": mape,
        "high_mape": {
            "present": bool(high_metrics),
            "metrics": high_metrics,
        },
        "review": {
            "accepted": review is not None and bool(high_metrics),
            "entry": review,
            "mismatch_reason": (
                None
                if review is not None or not high_metrics
                else review_mismatch
            ),
        },
    }
    atomic_write_json(point_root / GATE_FILENAME, payload)
    return exit_code, payload


def evaluate_from_resolved(
    compare_root: Path,
    method: str,
    scenario: str,
    point: int,
) -> tuple[int, dict[str, Any]]:
    resolved, _ = prepare_compare_root(compare_root)
    if method not in resolved.suite["methods"]:
        raise ConfigError(f"method is not enabled: {method}")
    if scenario not in resolved.suite["scenarios"]:
        raise ConfigError(f"scenario is not enabled: {scenario}")
    if point not in resolved.suite["points"]:
        raise ConfigError(f"point is not enabled: {point}")
    expected_request_count = expected_request_count_from_resolved(
        resolved,
        method,
        scenario,
        point,
    )
    return evaluate_point(
        compare_root=resolved.compare_root,
        config_sha256=resolved.config_sha256,
        chain=resolved.suite["chain"],
        method=method,
        scenario=scenario,
        point=point,
        threshold_percent=float(
            resolved.validation.get("mape_threshold_percent", 5.0)
        ),
        expected_gpu_count=len(resolved.topology["gpu_indices"]),
        expected_request_count=expected_request_count,
        review_contract_sha256=resolved.review_contract_sha256,
    )


def review_point(
    *,
    compare_root: Path,
    method: str,
    scenario: str,
    point: int,
    classification: str,
    reason: str,
) -> dict[str, Any]:
    if classification not in REVIEW_CLASSIFICATIONS:
        raise ConfigError(
            f"unsupported review classification: {classification}"
        )
    if not reason.strip():
        raise ConfigError("review reason must be non-empty")
    exit_code, gate = evaluate_from_resolved(
        compare_root,
        method,
        scenario,
        point,
    )
    if exit_code != MAPE_REVIEW_EXIT_CODE:
        raise ConfigError(
            "point review is only allowed for an integrity-clean point "
            "currently blocked by high MAPE"
        )
    mape = gate["mape"]
    mape_sha256 = mape.get("artifact_sha256")
    if not mape_sha256:
        raise ConfigError("MAPE artifact SHA256 is unavailable")
    resolved, _ = prepare_compare_root(compare_root)
    reviews = load_reviews(resolved.compare_root)
    entry = {
        "classification": classification,
        "reason": reason.strip(),
        "reviewed_at": utc_iso(),
        "config_sha256": resolved.config_sha256,
        "review_contract_sha256": resolved.review_contract_sha256,
        "mape_artifact": mape["artifact"],
        "mape_sha256": mape_sha256,
        "high_mape_metrics": gate["high_mape"]["metrics"],
    }
    reviews["schema"] = REVIEW_SCHEMA
    reviews["updated_at"] = utc_iso()
    reviews.setdefault("reviews", {})[
        point_key(method, scenario, point)
    ] = entry
    atomic_write_json(resolved.compare_root / REVIEWS_FILENAME, reviews)
    accepted_code, accepted_gate = evaluate_from_resolved(
        compare_root,
        method,
        scenario,
        point,
    )
    if accepted_code != 0:
        raise ConfigError("new review did not satisfy the pointwise gate")
    return accepted_gate


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate or review one configured pointwise MAPE gate."
    )
    parser.add_argument("--compare-root", type=Path, required=True)
    subparsers = parser.add_subparsers(dest="command", required=True)
    evaluate = subparsers.add_parser("evaluate")
    review = subparsers.add_parser("review")
    for selected in (evaluate, review):
        selected.add_argument("method", choices=VALID_METHODS)
        selected.add_argument("scenario", choices=VALID_SCENARIOS)
        selected.add_argument("point", type=int)
    review.add_argument(
        "--classification",
        choices=REVIEW_CLASSIFICATIONS,
        required=True,
    )
    review.add_argument("--reason", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "evaluate":
            exit_code, payload = evaluate_from_resolved(
                args.compare_root,
                args.method,
                args.scenario,
                args.point,
            )
        else:
            payload = review_point(
                compare_root=args.compare_root,
                method=args.method,
                scenario=args.scenario,
                point=args.point,
                classification=args.classification,
                reason=args.reason,
            )
            exit_code = 0
    except ConfigError as exc:
        print(f"[pointwise-gate] ERROR: {exc}", file=sys.stderr)
        return INTEGRITY_EXIT_CODE
    print(
        "[pointwise-gate] "
        f"{payload['point_key']} status={payload['status']} "
        f"mean_mape={payload['mape']['mean_mape_percent']} "
        f"high={payload['high_mape']['metrics']} "
        f"artifact={Path(payload['point_root']) / GATE_FILENAME}"
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
