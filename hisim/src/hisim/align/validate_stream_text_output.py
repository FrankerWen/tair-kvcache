#!/usr/bin/env python3
"""Fail closed when a real streaming benchmark cannot expose token-one text."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path


RETRYABLE_EXIT_CODE = 86
WORKLOAD_SHAPE_SHA256_SCHEMA = "hisim_workload_shape_sha256.v1"
SHAPE_FIELDS = (
    "rid",
    "timestamp",
    "input_length",
    "output_length",
    "output_ids",
    "final_prefix_cache_len",
    "group_id",
    "occurrence_id",
    "shared_prefix_length",
    "dispatch_index",
)


def load_latest_jsonl(path: Path) -> dict | None:
    latest = None
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        if isinstance(value, dict):
            latest = value
    return latest


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def workload_shape_sha256(path: Path) -> str:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows.append({field: row.get(field) for field in SHAPE_FIELDS})
    if not rows:
        raise ValueError(f"workload is empty: {path}")
    payload = json.dumps(
        rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_stream_text_output(
    *,
    metrics_path: Path,
    dataset_path: Path,
    expected_request_count: int,
    expected_shape_sha256: str = "",
    phase: str,
    content_parameter: str,
    content_value: str,
) -> dict:
    infrastructure_reasons: list[str] = []
    retryable_reasons: list[str] = []
    warning_reasons: list[str] = []
    metrics = load_latest_jsonl(metrics_path)
    if metrics is None:
        infrastructure_reasons.append("metrics_missing_or_empty")
        validation = None
    else:
        validation = metrics.get("stream_text_validation")
        if not isinstance(validation, dict):
            infrastructure_reasons.append("stream_text_validation_missing")
        elif not validation.get("applicable"):
            infrastructure_reasons.append("stream_text_validation_not_applicable")
        else:
            if validation.get("failed_request_count"):
                infrastructure_reasons.append("request_failure")
            if validation.get("first_token_not_observed_count"):
                retryable_reasons.append("first_token_not_observed")
            if validation.get("first_token_payload_empty_count"):
                retryable_reasons.append("first_token_payload_empty")
            replacement_count = int(
                validation.get("replacement_char_request_count") or 0
            )
            has_replacement_classification = all(
                field in validation
                for field in (
                    "first_token_replacement_char_request_count",
                    "post_first_token_replacement_char_request_count",
                    "unclassified_replacement_char_request_count",
                )
            )
            if not has_replacement_classification and replacement_count:
                retryable_reasons.append("replacement_character_unclassified")
            else:
                if validation.get("first_token_replacement_char_request_count"):
                    retryable_reasons.append("first_token_replacement_character")
                if validation.get("unclassified_replacement_char_request_count"):
                    retryable_reasons.append("replacement_character_unclassified")
                if validation.get("post_first_token_replacement_char_request_count"):
                    warning_reasons.append("post_first_token_replacement_character")

        if metrics.get("completed") != expected_request_count:
            infrastructure_reasons.append(
                f"completed_request_count:{metrics.get('completed')}!={expected_request_count}"
            )
        if isinstance(validation, dict) and validation.get("request_count") != expected_request_count:
            infrastructure_reasons.append(
                "validation_request_count:"
                f"{validation.get('request_count')}!={expected_request_count}"
            )

    dataset_sha256 = None
    shape_sha256 = None
    dataset_request_count = None
    if not dataset_path.is_file():
        infrastructure_reasons.append("dataset_missing")
    else:
        try:
            dataset_sha256 = file_sha256(dataset_path)
            dataset_request_count = sum(
                1
                for line in dataset_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
            shape_sha256 = workload_shape_sha256(dataset_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            infrastructure_reasons.append(f"dataset_invalid:{exc}")
    if (
        dataset_request_count is not None
        and dataset_request_count != expected_request_count
    ):
        infrastructure_reasons.append(
            f"dataset_request_count:{dataset_request_count}!={expected_request_count}"
        )
    if (
        expected_shape_sha256
        and shape_sha256
        and shape_sha256 != expected_shape_sha256
    ):
        infrastructure_reasons.append(
            f"workload_shape_changed:{expected_shape_sha256}->{shape_sha256}"
        )

    passed = not infrastructure_reasons and not retryable_reasons
    retryable = bool(retryable_reasons) and not infrastructure_reasons
    return {
        "schema": "hisim_workload_text_guard.v2",
        "phase": phase,
        "passed": passed,
        "retryable": retryable,
        "checked_at_unix": time.time(),
        "metrics_path": str(metrics_path),
        "dataset_path": str(dataset_path),
        "dataset_sha256": dataset_sha256,
        "shape_sha256": shape_sha256,
        "shape_sha256_schema": WORKLOAD_SHAPE_SHA256_SCHEMA,
        "expected_shape_sha256": expected_shape_sha256 or None,
        "expected_request_count": expected_request_count,
        "dataset_request_count": dataset_request_count,
        "content_parameter": content_parameter,
        "content_value": content_value,
        "infrastructure_reasons": infrastructure_reasons,
        "retryable_reasons": retryable_reasons,
        "warning_reasons": warning_reasons,
        "stream_text_validation": validation,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-path", type=Path, required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--expected-request-count", type=int, required=True)
    parser.add_argument("--expected-shape-sha256", default="")
    parser.add_argument("--phase", required=True)
    parser.add_argument("--content-parameter", required=True)
    parser.add_argument("--content-value", required=True)
    args = parser.parse_args()

    result = validate_stream_text_output(
        metrics_path=args.metrics_path,
        dataset_path=args.dataset_path,
        expected_request_count=args.expected_request_count,
        expected_shape_sha256=args.expected_shape_sha256,
        phase=args.phase,
        content_parameter=args.content_parameter,
        content_value=args.content_value,
    )
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        "[stream-text-guard] "
        f"phase={args.phase} passed={result['passed']} retryable={result['retryable']} "
        f"content={args.content_parameter}:{args.content_value} "
        f"retryable_reasons={result['retryable_reasons']} "
        f"warning_reasons={result['warning_reasons']} "
        f"infrastructure_reasons={result['infrastructure_reasons']}"
    )
    if result["passed"]:
        return 0
    return RETRYABLE_EXIT_CODE if result["retryable"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
