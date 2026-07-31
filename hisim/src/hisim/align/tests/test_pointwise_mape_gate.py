import json
from pathlib import Path
from types import SimpleNamespace

from pointwise_mape_gate import (
    INTEGRITY_EXIT_CODE,
    MAPE_REVIEW_EXIT_CODE,
    NATURAL_CLASSIFICATION,
    OPERATOR_CLASSIFICATION,
    REVIEW_SCHEMA,
    evaluate_point,
    expected_request_count_from_resolved,
    point_key,
)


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


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def make_single_batch_point(
    compare_root: Path,
    *,
    metric_mape: float,
) -> tuple[Path, Path]:
    point_root = compare_root / "sweep_a_single_batch_point_1"
    write_json(
        point_root / "raw_sglang" / "summary.json",
        {"num_requests": 1, "completed": 1},
    )
    write_json(
        point_root / "actual" / "summary.json",
        {
            "request_count": 1,
            "finished_request_count": 1,
            "output_length_mismatch_count": 0,
        },
    )
    write_jsonl(
        point_root / "actual" / "requests.jsonl",
        [{"rid": "generate_batch_0"}],
    )
    trace_paths = []
    for rank in range(2):
        path = point_root / "actual" / "torch_profile" / f"rank{rank}.json.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"trace")
        trace_paths.append(str(path))
    write_json(
        point_root / "actual" / "torch_profile_manifest.json",
        {
            "trace_files": trace_paths,
            "profile_probe_rid_list": ["actual_profile_probe_0"],
        },
    )
    zero_summary = {
        **{field: 0 for field in MISMATCH_FIELDS},
        "semantic_mismatch_count": 0,
        "semantic_error_mismatch_counts_by_type": {},
        "torch_profile_trace_file_count": 2,
    }
    write_json(
        point_root / "compare_semantic_two_axis" / "summary.json",
        zero_summary,
    )
    write_json(
        point_root / "compare_aic" / "summary.json",
        {
            **zero_summary,
            "semantic_mismatch_count": 1,
            "semantic_error_mismatch_counts_by_type": {
                "predictor_replay": 1,
            },
            "first_semantic_mismatch_kind": "predictor_event_count_mismatch",
        },
    )
    write_jsonl(
        point_root / "hisim_aic" / "aic_op_breakdown.jsonl",
        [
            {
                "final_predicted_latency_s": 0.01,
                "oom": False,
                "kv_cache_oom": False,
                "op_source": {"generation_mla_module": "silicon"},
            }
        ],
    )
    (point_root / "hisim_aic" / "replay.stderr.log").write_text(
        "",
        encoding="utf-8",
    )
    mape_path = (
        point_root
        / "compare_aic"
        / "raw_hisim_aic_stdout_mape.json"
    )
    write_json(
        mape_path,
        {
            "baseline": "raw",
            "prediction": "hisim_aic",
            "mean_mape_percent": metric_mape,
            "metrics": {
                "mean_ttft_ms": {"mape_percent": metric_mape},
                "mean_tpot_ms": {"mape_percent": 1.0},
            },
        },
    )
    return point_root, mape_path


def evaluate_single(
    compare_root: Path,
    *,
    config_sha256: str = "config-a",
    review_contract_sha256: str | None = None,
) -> tuple[int, dict]:
    return evaluate_point(
        compare_root=compare_root,
        config_sha256=config_sha256,
        chain="acc-debug",
        method="single_batch",
        scenario="a",
        point=1,
        threshold_percent=5.0,
        expected_gpu_count=2,
        expected_request_count=1,
        review_contract_sha256=review_contract_sha256,
    )


def test_pointwise_gate_passes_integrity_clean_low_mape(tmp_path):
    make_single_batch_point(tmp_path, metric_mape=4.9)

    exit_code, gate = evaluate_single(tmp_path)

    assert exit_code == 0
    assert gate["status"] == "passed"
    assert gate["integrity"]["ok"] is True
    assert gate["integrity"]["torch_profile"]["trace_file_count"] == 2
    assert gate["high_mape"]["present"] is False


def test_pointwise_gate_stops_on_any_metric_above_threshold(tmp_path):
    make_single_batch_point(tmp_path, metric_mape=5.1)

    exit_code, gate = evaluate_single(tmp_path)

    assert exit_code == MAPE_REVIEW_EXIT_CODE
    assert gate["status"] == "requires_review"
    assert gate["high_mape"]["metrics"]["mean_ttft_ms"] == 5.1


def test_natural_review_is_bound_to_config_and_mape_sha(tmp_path):
    _, mape_path = make_single_batch_point(tmp_path, metric_mape=6.0)
    first_code, _ = evaluate_single(tmp_path)
    assert first_code == MAPE_REVIEW_EXIT_CODE
    reviews = {
        "schema": REVIEW_SCHEMA,
        "reviews": {
            point_key("single_batch", "a", 1): {
                "classification": NATURAL_CLASSIFICATION,
                "reason": "CPU launch overhead is outside the operator model.",
                "config_sha256": "config-a",
                "mape_sha256": __import__("hashlib").sha256(
                    mape_path.read_bytes()
                ).hexdigest(),
            }
        },
    }
    write_json(tmp_path / "pointwise_reviews.json", reviews)

    accepted_code, accepted = evaluate_single(tmp_path)
    stale_code, stale = evaluate_single(tmp_path, config_sha256="config-b")

    assert accepted_code == 0
    assert accepted["status"] == "accepted_natural_deviation"
    assert stale_code == MAPE_REVIEW_EXIT_CODE
    assert stale["review"]["mismatch_reason"] == "review_config_sha256_stale"


def test_operator_error_review_has_distinct_status(tmp_path):
    _, mape_path = make_single_batch_point(tmp_path, metric_mape=6.0)
    first_code, _ = evaluate_single(tmp_path)
    assert first_code == MAPE_REVIEW_EXIT_CODE
    reviews = {
        "schema": REVIEW_SCHEMA,
        "reviews": {
            point_key("single_batch", "a", 1): {
                "classification": OPERATOR_CLASSIFICATION,
                "reason": "Independent silicon truth confirms the operator error.",
                "config_sha256": "config-a",
                "mape_sha256": __import__("hashlib").sha256(
                    mape_path.read_bytes()
                ).hexdigest(),
            }
        },
    }
    write_json(tmp_path / "pointwise_reviews.json", reviews)

    accepted_code, accepted = evaluate_single(tmp_path)

    assert accepted_code == 0
    assert accepted["status"] == "accepted_operator_error"
    assert (
        accepted["review"]["entry"]["classification"]
        == OPERATOR_CLASSIFICATION
    )


def test_review_contract_ignores_neutral_full_config_hash_change(tmp_path):
    _, mape_path = make_single_batch_point(tmp_path, metric_mape=6.0)
    reviews = {
        "schema": REVIEW_SCHEMA,
        "reviews": {
            point_key("single_batch", "a", 1): {
                "classification": NATURAL_CLASSIFICATION,
                "reason": "The reviewed point artifact is unchanged.",
                "config_sha256": "config-a",
                "review_contract_sha256": "review-a",
                "mape_sha256": __import__("hashlib").sha256(
                    mape_path.read_bytes()
                ).hexdigest(),
            }
        },
    }
    write_json(tmp_path / "pointwise_reviews.json", reviews)

    accepted_code, accepted = evaluate_single(
        tmp_path,
        config_sha256="config-b",
        review_contract_sha256="review-a",
    )
    stale_code, stale = evaluate_single(
        tmp_path,
        config_sha256="config-b",
        review_contract_sha256="review-b",
    )

    assert accepted_code == 0
    assert accepted["status"] == "accepted_natural_deviation"
    assert stale_code == MAPE_REVIEW_EXIT_CODE
    assert (
        stale["review"]["mismatch_reason"]
        == "review_contract_sha256_stale"
    )


def test_rps_gate_uses_formal_acc_artifact(tmp_path):
    point_root = tmp_path / "sweep_a_rps_point_1"
    expected = 3
    write_json(
        point_root / "raw_sglang" / "summary.json",
        {"completed": expected},
    )
    write_json(
        point_root / "actual" / "summary.json",
        {
            "request_count": expected,
            "finished_request_count": expected,
            "output_length_mismatch_count": 0,
        },
    )
    write_jsonl(
        point_root / "actual" / "requests.jsonl",
        [{"rid": f"request_{index}"} for index in range(expected)],
    )
    for name in ("compare_semantic_two_axis", "compare_aic"):
        write_json(
            point_root / name / "summary.json",
            {
                **{field: 0 for field in MISMATCH_FIELDS},
                "semantic_mismatch_count": 0,
                "semantic_error_mismatch_counts_by_type": {},
            },
        )
    write_jsonl(
        point_root / "hisim_aic" / "aic_op_breakdown.jsonl",
        [
            {
                "final_predicted_latency_s": 0.01,
                "oom": False,
                "kv_cache_oom": False,
                "op_source": {},
            }
        ],
    )
    write_json(
        point_root / "acc_bench" / "compare" / "acc_bench_mape.json",
        {
            "schema": "hisim_acc_bench_compare.v2",
            "baseline": "raw",
            "baseline_time_domain": "bench_serving_client",
            "completed": {"raw": expected, "hisim_aic": expected},
            "mean_mape_percent": 1.0,
            "metrics": {"mean_ttft_ms": {"mape_percent": 1.0}},
        },
    )

    exit_code, gate = evaluate_point(
        compare_root=tmp_path,
        config_sha256="config-a",
        chain="acc-debug",
        method="rps",
        scenario="a",
        point=1,
        threshold_percent=5.0,
        expected_gpu_count=2,
        expected_request_count=expected,
    )

    assert exit_code == 0
    assert gate["mape"]["contract"] == "formal_acc_bench"
    assert gate["mape"]["artifact"].endswith(
        "acc_bench/compare/acc_bench_mape.json"
    )
    assert gate["integrity"]["requests"]["raw"] == {
        "num_requests": None,
        "completed": expected,
    }


def test_pointwise_gate_rejects_raw_summary_without_request_count(tmp_path):
    point_root, _ = make_single_batch_point(tmp_path, metric_mape=1.0)
    write_json(point_root / "raw_sglang" / "summary.json", {})

    exit_code, gate = evaluate_single(tmp_path)

    assert exit_code == INTEGRITY_EXIT_CODE
    assert gate["status"] == "failed_integrity"
    assert "raw_request_count:missing" in gate["integrity"]["issues"]


def test_expected_request_count_reuses_sweep_workload_contract(monkeypatch):
    resolved = SimpleNamespace(environment={"GSP_RPS_NUM_PROMPTS": "96"})
    monkeypatch.delenv("GSP_RPS_NUM_PROMPTS", raising=False)

    assert expected_request_count_from_resolved(
        resolved, "single_batch", "a", 32
    ) == 32
    assert expected_request_count_from_resolved(resolved, "rps", "a", 1) == 30
    assert expected_request_count_from_resolved(resolved, "rps", "a", 2) == 60
    assert expected_request_count_from_resolved(resolved, "rps", "a", 8) == 120
    assert (
        expected_request_count_from_resolved(resolved, "rps", "b_mixed", 1)
        == 96
    )
