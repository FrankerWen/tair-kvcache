from __future__ import annotations

import hashlib
import json
import subprocess

import pytest

import run_sweeps as sweeps
from validate_stream_text_output import validate_stream_text_output


@pytest.fixture(autouse=True)
def _clear_content_overrides():
    sweeps.POINT_WORKLOAD_CONTENT_OVERRIDES.clear()
    yield
    sweeps.POINT_WORKLOAD_CONTENT_OVERRIDES.clear()


def _stream_validation(*, passed: bool, post_replacement: bool = False) -> dict:
    return {
        "schema": "hisim_stream_text_validation.v2",
        "applicable": True,
        "passed": passed,
        "request_count": 30,
        "successful_request_count": 30,
        "failed_request_count": 0,
        "failed_request_rids": [],
        "first_token_not_observed_count": 0,
        "first_token_not_observed_rids": [],
        "first_token_payload_empty_count": 0 if passed else 1,
        "first_token_payload_empty_rids": [] if passed else ["bench_serving_000000"],
        "replacement_char_request_count": int(post_replacement),
        "replacement_char_rids": (
            ["bench_serving_000001"] if post_replacement else []
        ),
        "first_token_replacement_char_request_count": 0,
        "first_token_replacement_char_rids": [],
        "post_first_token_replacement_char_request_count": int(post_replacement),
        "post_first_token_replacement_char_rids": (
            ["bench_serving_000001"] if post_replacement else []
        ),
        "unclassified_replacement_char_request_count": 0,
        "unclassified_replacement_char_rids": [],
        "invalid_request_count": 0 if passed else 1,
        "invalid_rids": [] if passed else ["bench_serving_000000"],
        "warning_request_count": int(post_replacement),
        "warning_rids": ["bench_serving_000001"] if post_replacement else [],
    }


def _write_dataset(env: dict) -> None:
    path = sweeps.Path(env["BENCH_DATASET_PATH"])
    path.parent.mkdir(parents=True, exist_ok=True)
    token_base = int(env["GENERATE_TOKEN_BASE"])
    input_len = int(env["GENERATE_INPUT_LEN"])
    output_len = int(env["GENERATE_OUTPUT_LEN"])
    num_prompts = int(env["NUM_PROMPTS"])
    rows = []
    for index in range(num_prompts):
        rows.append(
            {
                "rid": f"bench_serving_{index:06d}",
                "timestamp": index * 0.1,
                "input_length": input_len,
                "output_length": output_len,
                "input_ids": [token_base + index + offset for offset in range(input_len)],
                "output_ids": [],
                "final_prefix_cache_len": 0,
            }
        )
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _write_metrics_and_guard(
    env: dict,
    *,
    phase: str,
    passed: bool,
    post_replacement: bool = False,
) -> dict:
    run_root = sweeps.Path(env["RUN_ROOT"])
    out_dir = run_root / ("raw_sglang" if phase == "raw" else "actual")
    out_dir.mkdir(parents=True, exist_ok=True)
    num_prompts = int(env["NUM_PROMPTS"])
    input_len = int(env["GENERATE_INPUT_LEN"])
    output_len = int(env["GENERATE_OUTPUT_LEN"])
    metrics = {
        "completed": num_prompts,
        "input_lens": [input_len] * num_prompts,
        "output_lens": [output_len] * num_prompts,
        "mean_ttft_ms": 1.0,
        "mean_tpot_ms": 2.0,
        "mean_itl_ms": 2.0,
        "mean_e2e_latency_ms": 3.0,
        "input_throughput": 4.0,
        "stream_text_validation": _stream_validation(
            passed=passed,
            post_replacement=post_replacement,
        ),
    }
    metrics_path = out_dir / "client_metrics.jsonl"
    metrics_path.write_text(json.dumps(metrics) + "\n", encoding="utf-8")
    guard = validate_stream_text_output(
        metrics_path=metrics_path,
        dataset_path=sweeps.Path(env["BENCH_DATASET_PATH"]),
        expected_request_count=num_prompts,
        expected_shape_sha256=env.get("WORKLOAD_EXPECTED_SHAPE_SHA256", ""),
        phase=phase,
        content_parameter="GENERATE_TOKEN_BASE",
        content_value=env["GENERATE_TOKEN_BASE"],
    )
    (out_dir / "workload_text_guard.json").write_text(
        json.dumps(guard, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return guard


def _write_raw_config(env: dict) -> None:
    raw_dir = sweeps.Path(env["RUN_ROOT"]) / "raw_sglang"
    topology = sweeps.model_parallel_topology(env)
    row = {
        "event": "raw_collect_config",
        "tp_size": topology["tp_size"],
        "ep_size": topology["ep_size"],
        "dp_size": topology["dp_size"],
        "sglang_moe_a2a_backend": topology["moe_a2a_backend"],
        "sglang_moe_runner_backend": topology["moe_runner_backend"],
        "generate_token_base": int(env["GENERATE_TOKEN_BASE"]),
    }
    (raw_dir / "raw_events.jsonl").write_text(
        json.dumps(row) + "\n", encoding="utf-8"
    )


def _configure_small_rps(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(sweeps, "COMPARE_ROOT", tmp_path)
    monkeypatch.setitem(sweeps.SCENARIOS["a"], "input_len", 4)
    monkeypatch.setitem(sweeps.SCENARIOS["a"], "output_len", 2)
    monkeypatch.setenv("GENERATE_TOKEN_BASE", "1000")
    monkeypatch.setenv("WORKLOAD_TEXT_VALIDATION", "1")
    monkeypatch.setenv("WORKLOAD_TEXT_VALIDATION_MAX_ATTEMPTS", "3")
    monkeypatch.setenv("WORKLOAD_TOKEN_BASE_STEP", "1000")
    monkeypatch.setenv(
        "WORKLOAD_TEXT_CANDIDATE_CACHE_DIR", str(tmp_path / "candidate_cache")
    )
    monkeypatch.setenv("FORCE_RAW_LEAD", "1")
    monkeypatch.delenv("ACC_BENCH_REUSE_RAW", raising=False)
    monkeypatch.delenv("SKIP_RAW_SGLANG_COLLECT", raising=False)
    monkeypatch.setattr(sweeps, "free_ports", lambda: None)


def test_raw_lead_retries_with_new_token_base_and_same_shape(tmp_path, monkeypatch):
    _configure_small_rps(monkeypatch, tmp_path)
    observed_bases = []
    observed_shapes = []

    def fake_run(*args, **kwargs):
        env = kwargs["env"]
        observed_bases.append(env["GENERATE_TOKEN_BASE"])
        _write_dataset(env)
        observed_shapes.append(
            sweeps.workload_text_guard_path(
                sweeps.Path(env["RUN_ROOT"]), "raw"
            )
        )
        passed = env["GENERATE_TOKEN_BASE"] == "2000"
        guard = _write_metrics_and_guard(env, phase="raw", passed=passed)
        _write_raw_config(env)
        code = 0 if guard["passed"] else sweeps.WORKLOAD_TEXT_RETRY_EXIT_CODE
        return subprocess.CompletedProcess(args[0], code, stdout=f"base={env['GENERATE_TOKEN_BASE']}")

    monkeypatch.setattr(sweeps.subprocess, "run", fake_run)

    assert sweeps.ensure_raw_lead_point("a", "rps", 1) is True
    assert observed_bases == ["1000", "2000"]
    state = json.loads(
        (tmp_path / "sweep_a_rps_point_1" / sweeps.WORKLOAD_TEXT_STATE_FILENAME).read_text()
    )
    assert state["candidate_values"] == ["1000", "2000"]
    assert state["selected_content_value"] == "2000"
    assert len(state["attempts"]) == 2
    assert state["attempts"][0]["guard"]["retryable"] is True
    assert state["attempts"][1]["guard"]["passed"] is True
    assert state["attempts"][0]["guard"]["shape_sha256"] == state[
        "attempts"
    ][1]["guard"]["shape_sha256"]


def test_warning_only_raw_guard_does_not_advance_candidate(tmp_path, monkeypatch):
    _configure_small_rps(monkeypatch, tmp_path)
    observed_bases = []

    def fake_run(*args, **kwargs):
        env = kwargs["env"]
        observed_bases.append(env["GENERATE_TOKEN_BASE"])
        _write_dataset(env)
        guard = _write_metrics_and_guard(
            env,
            phase="raw",
            passed=True,
            post_replacement=True,
        )
        _write_raw_config(env)
        return subprocess.CompletedProcess(args[0], 0, stdout="warning-only")

    monkeypatch.setattr(sweeps.subprocess, "run", fake_run)

    assert sweeps.ensure_raw_lead_point("a", "rps", 1) is True
    assert observed_bases == ["1000"]
    state = json.loads(
        (tmp_path / "sweep_a_rps_point_1" / sweeps.WORKLOAD_TEXT_STATE_FILENAME).read_text()
    )
    assert state["candidate_values"] == ["1000"]
    assert state["selected_content_value"] == "1000"
    assert state["attempts"][0]["guard"]["warning_reasons"] == [
        "post_first_token_replacement_character"
    ]


def test_pipeline_restarts_entire_point_after_actual_guard_failure(tmp_path, monkeypatch):
    _configure_small_rps(monkeypatch, tmp_path)
    monkeypatch.setattr(sweeps, "actual_data_available", lambda run_root: False)
    monkeypatch.setattr(sweeps, "hisim_replay_available", lambda run_root: False)
    monkeypatch.setattr(sweeps, "aic_replay_available", lambda run_root: False)
    monkeypatch.setattr(sweeps, "is_actual_config_stale", lambda run_root, env: True)
    monkeypatch.setattr(sweeps, "is_aic_config_stale", lambda run_root, env: True)
    raw_retry_calls = []
    monkeypatch.setattr(
        sweeps,
        "ensure_raw_lead_point",
        lambda scenario, method, point: raw_retry_calls.append((scenario, method, point))
        or True,
    )
    observed_bases = []

    def fake_run(*args, **kwargs):
        env = kwargs["env"]
        observed_bases.append(env["GENERATE_TOKEN_BASE"])
        _write_dataset(env)
        passed = env["GENERATE_TOKEN_BASE"] == "2000"
        guard = _write_metrics_and_guard(env, phase="actual", passed=passed)
        if not guard["passed"]:
            return subprocess.CompletedProcess(
                args[0], sweeps.WORKLOAD_TEXT_RETRY_EXIT_CODE, stdout="retry"
            )

        run_root = sweeps.Path(env["RUN_ROOT"])
        mape_path = (
            run_root
            / "compare_semantic_two_axis"
            / sweeps.selected_mape_filename(True)
        )
        aic_path = run_root / "compare_aic" / sweeps.selected_aic_mape_filename(True)
        mape_path.parent.mkdir(parents=True, exist_ok=True)
        aic_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"metrics": {}, "baseline": "raw", "prediction": "hisim"}
        mape_path.write_text(json.dumps(payload), encoding="utf-8")
        aic_path.write_text(json.dumps(payload), encoding="utf-8")
        return subprocess.CompletedProcess(args[0], 0, stdout="passed")

    monkeypatch.setattr(sweeps.subprocess, "run", fake_run)

    result = sweeps.run_pipeline(
        "a",
        "rps",
        1,
        mape_use_raw=True,
        raw_lead_ready=True,
    )
    assert result is not None
    assert observed_bases == ["1000", "2000"]
    assert raw_retry_calls == [("a", "rps", 1)]
    state = json.loads(
        (tmp_path / "sweep_a_rps_point_1" / sweeps.WORKLOAD_TEXT_STATE_FILENAME).read_text()
    )
    assert state["candidate_values"] == ["1000", "2000"]
    assert state["selected_content_value"] == "2000"
    actual_attempts = [row for row in state["attempts"] if row["phase"] == "actual"]
    assert [row["returncode"] for row in actual_attempts] == [86, 0]


def test_generated_prefix_retry_advances_content_seed(tmp_path, monkeypatch):
    monkeypatch.setattr(sweeps, "COMPARE_ROOT", tmp_path)
    monkeypatch.setenv("WORKLOAD_TEXT_CANDIDATE_CACHE", "0")
    monkeypatch.setenv("GSP_CONTENT_SEED", "11")
    env, _, _ = sweeps.build_point_workload_env("b_mixed", "rps", 1)
    run_root = sweeps.Path(env["RUN_ROOT"])
    state = {
        "schema": "hisim_workload_text_validation.v1",
        "scenario": run_root.name,
        "content_parameter": "GSP_CONTENT_SEED",
        "base_content_value": "11",
        "shape_sha256_schema": sweeps.WORKLOAD_SHAPE_SHA256_SCHEMA,
        "current_content_value": "11",
        "selected_content_value": None,
        "expected_shape_sha256": hashlib.sha256(b"shape").hexdigest(),
        "candidate_values": ["11"],
        "attempts": [],
    }
    sweeps._write_workload_text_state(run_root, state)

    assert sweeps.advance_workload_content_candidate(run_root, env) is True
    retried_env, _, _ = sweeps.build_point_workload_env("b_mixed", "rps", 1)
    assert retried_env["GSP_CONTENT_SEED"] == "12"
    assert retried_env["WORKLOAD_EXPECTED_SHAPE_SHA256"] == state[
        "expected_shape_sha256"
    ]


def test_passed_candidate_cache_is_reused_across_compare_roots_but_raw_guard_is_not(
    tmp_path, monkeypatch
):
    root_a = tmp_path / "compare_a"
    root_b = tmp_path / "compare_b"
    cache_dir = tmp_path / "shared_candidate_cache"
    _configure_small_rps(monkeypatch, root_a)
    monkeypatch.setenv("WORKLOAD_TEXT_CANDIDATE_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("GENERATE_TOKEN_BASE", "5000")

    env_a, _, _ = sweeps.build_point_workload_env("a", "rps", 1)
    run_a = sweeps.Path(env_a["RUN_ROOT"])
    _write_dataset(env_a)
    guard_a = _write_metrics_and_guard(env_a, phase="raw", passed=True)
    sweeps.record_workload_text_guard(run_a, "raw", env_a, returncode=0)
    cache_path = sweeps.workload_text_candidate_cache_path(run_a, env_a)
    assert cache_path.is_file()
    assert guard_a["passed"] is True

    sweeps.POINT_WORKLOAD_CONTENT_OVERRIDES.clear()
    monkeypatch.setattr(sweeps, "COMPARE_ROOT", root_b)
    monkeypatch.setenv("GENERATE_TOKEN_BASE", "1000")
    env_b, _, _ = sweeps.build_point_workload_env("a", "rps", 1)
    run_b = sweeps.Path(env_b["RUN_ROOT"])

    assert env_b["GENERATE_TOKEN_BASE"] == "5000"
    assert env_b["WORKLOAD_TEXT_CANDIDATE_SOURCE"] == "fingerprint_cache"
    assert env_b["WORKLOAD_EXPECTED_SHAPE_SHA256"] == ""
    assert sweeps.workload_text_guard_matches(run_b, "raw", env_b) is False
    assert not sweeps.workload_text_state_path(run_b).exists()


def test_legacy_point_state_does_not_reuse_an_unversioned_shape_hash(
    tmp_path, monkeypatch
):
    _configure_small_rps(monkeypatch, tmp_path)
    env, _, _ = sweeps.build_point_workload_env("a", "rps", 1)
    run_root = sweeps.Path(env["RUN_ROOT"])
    sweeps._write_workload_text_state(
        run_root,
        {
            "schema": "hisim_workload_text_validation.v1",
            "scenario": run_root.name,
            "content_parameter": "GENERATE_TOKEN_BASE",
            "base_content_value": "1000",
            "current_content_value": "2000",
            "expected_shape_sha256": "unversioned-shape",
            "candidate_values": ["1000", "2000"],
            "attempts": [],
        },
    )

    sweeps.POINT_WORKLOAD_CONTENT_OVERRIDES.clear()
    resumed_env, _, _ = sweeps.build_point_workload_env("a", "rps", 1)

    assert resumed_env["GENERATE_TOKEN_BASE"] == "2000"
    assert resumed_env["WORKLOAD_TEXT_CANDIDATE_SOURCE"] == "point_state"
    assert resumed_env["WORKLOAD_EXPECTED_SHAPE_SHA256"] == ""


def test_candidate_cache_fingerprint_is_shared_across_point_and_request_rate(
    tmp_path, monkeypatch
):
    source_root = tmp_path / "source"
    cache_dir = tmp_path / "shared_candidate_cache"
    _configure_small_rps(monkeypatch, source_root)
    monkeypatch.setenv("WORKLOAD_TEXT_CANDIDATE_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("GENERATE_TOKEN_BASE", "5000")
    source_env, _, _ = sweeps.build_point_workload_env("a", "rps", 1)
    source_run = sweeps.Path(source_env["RUN_ROOT"])
    _write_dataset(source_env)
    _write_metrics_and_guard(source_env, phase="raw", passed=True)
    sweeps.record_workload_text_guard(source_run, "raw", source_env, returncode=0)

    def fresh_env(
        compare_root, *, point=1, input_len=4, model_dir=None, tp_size=None
    ):
        sweeps.POINT_WORKLOAD_CONTENT_OVERRIDES.clear()
        monkeypatch.setattr(sweeps, "COMPARE_ROOT", compare_root)
        monkeypatch.setitem(sweeps.SCENARIOS["a"], "input_len", input_len)
        monkeypatch.setenv("GENERATE_TOKEN_BASE", "1000")
        if model_dir is None:
            monkeypatch.delenv("MODEL_DIR", raising=False)
        else:
            monkeypatch.setenv("MODEL_DIR", str(model_dir))
        if tp_size is None:
            monkeypatch.delenv("TP_SIZE", raising=False)
        else:
            monkeypatch.setenv("TP_SIZE", str(tp_size))
        env, _, _ = sweeps.build_point_workload_env("a", "rps", point)
        return env

    point_env = fresh_env(tmp_path / "different_point", point=2)
    input_env = fresh_env(tmp_path / "different_input", input_len=8)
    model_env = fresh_env(
        tmp_path / "different_model", model_dir=tmp_path / "other_model"
    )
    topology_env = fresh_env(tmp_path / "different_topology", tp_size=2)

    source_fingerprint, source_payload = sweeps.workload_text_candidate_fingerprint(
        source_run, source_env
    )
    point_fingerprint, point_payload = sweeps.workload_text_candidate_fingerprint(
        sweeps.Path(point_env["RUN_ROOT"]), point_env
    )

    assert point_env["GENERATE_TOKEN_BASE"] == "5000"
    assert point_env["WORKLOAD_TEXT_CANDIDATE_SOURCE"] == "fingerprint_cache"
    assert source_fingerprint == point_fingerprint
    assert source_payload == point_payload
    assert "point" not in source_payload
    assert "REQUEST_RATE" not in source_payload["workload"]
    assert "NUM_PROMPTS" not in source_payload["workload"]
    assert source_payload["workload"]["GENERATE_INPUT_LEN"] == "4"
    assert input_env["GENERATE_TOKEN_BASE"] == "1000"
    assert model_env["GENERATE_TOKEN_BASE"] == "1000"
    assert topology_env["GENERATE_TOKEN_BASE"] == "1000"


def test_legacy_point_scoped_candidate_cache_is_migrated(tmp_path, monkeypatch):
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    cache_dir = tmp_path / "shared_candidate_cache"
    _configure_small_rps(monkeypatch, source_root)
    monkeypatch.setenv("WORKLOAD_TEXT_CANDIDATE_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("GENERATE_TOKEN_BASE", "5000")
    source_env, _, _ = sweeps.build_point_workload_env("a", "rps", 1)
    source_run = sweeps.Path(source_env["RUN_ROOT"])
    _, current_payload = sweeps.workload_text_candidate_fingerprint(
        source_run, source_env
    )

    legacy_payload = dict(current_payload)
    legacy_payload["schema"] = (
        sweeps.LEGACY_WORKLOAD_TEXT_CANDIDATE_FINGERPRINT_SCHEMA
    )
    legacy_payload["point"] = source_run.name
    legacy_payload["workload"] = dict(current_payload["workload"])
    legacy_payload["workload"]["NUM_PROMPTS"] = source_env["NUM_PROMPTS"]
    legacy_payload["workload"]["REQUEST_RATE"] = source_env["REQUEST_RATE"]
    legacy_serialized = json.dumps(
        legacy_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    legacy_fingerprint = hashlib.sha256(legacy_serialized).hexdigest()
    cache_dir.mkdir(parents=True)
    (cache_dir / f"{legacy_fingerprint}.json").write_text(
        json.dumps(
            {
                "schema": sweeps.WORKLOAD_TEXT_CANDIDATE_CACHE_SCHEMA,
                "fingerprint": legacy_fingerprint,
                "fingerprint_payload": legacy_payload,
                "candidates": [
                    {
                        "content_parameter": "GENERATE_TOKEN_BASE",
                        "content_value": "5000",
                        "raw_passed": True,
                        "actual_passed": True,
                        "shape_sha256": hashlib.sha256(b"shape").hexdigest(),
                        "source_point": source_run.name,
                        "updated_at_unix": 1.0,
                    }
                ],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    sweeps.POINT_WORKLOAD_CONTENT_OVERRIDES.clear()
    monkeypatch.setattr(sweeps, "COMPARE_ROOT", target_root)
    monkeypatch.setenv("GENERATE_TOKEN_BASE", "1000")
    target_env, _, _ = sweeps.build_point_workload_env("a", "rps", 2)
    target_run = sweeps.Path(target_env["RUN_ROOT"])
    migrated_path = sweeps.workload_text_candidate_cache_path(
        target_run, target_env
    )

    assert target_env["GENERATE_TOKEN_BASE"] == "5000"
    assert target_env["WORKLOAD_TEXT_CANDIDATE_SOURCE"] == "fingerprint_cache"
    assert migrated_path.is_file()
    migrated = json.loads(migrated_path.read_text(encoding="utf-8"))
    assert migrated["fingerprint_payload"]["schema"].endswith(".v2")
    assert "NUM_PROMPTS" not in migrated["fingerprint_payload"]["workload"]
    assert "REQUEST_RATE" not in migrated["fingerprint_payload"]["workload"]
    assert migrated["migrated_from_fingerprints"] == [legacy_fingerprint]


def test_actual_passed_candidate_is_preferred_over_raw_only_candidate(
    tmp_path, monkeypatch
):
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    cache_dir = tmp_path / "shared_candidate_cache"
    _configure_small_rps(monkeypatch, source_root)
    monkeypatch.setenv("WORKLOAD_TEXT_CANDIDATE_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("GENERATE_TOKEN_BASE", "1000")
    env, _, _ = sweeps.build_point_workload_env("a", "rps", 1)
    run_root = sweeps.Path(env["RUN_ROOT"])

    env["GENERATE_TOKEN_BASE"] = "5000"
    _write_dataset(env)
    raw_guard = _write_metrics_and_guard(env, phase="raw", passed=True)
    sweeps._update_workload_text_candidate_cache(
        run_root, env, phase="raw", guard=raw_guard
    )

    env["GENERATE_TOKEN_BASE"] = "6000"
    _write_dataset(env)
    actual_guard = _write_metrics_and_guard(env, phase="actual", passed=True)
    sweeps._update_workload_text_candidate_cache(
        run_root, env, phase="actual", guard=actual_guard
    )

    sweeps.POINT_WORKLOAD_CONTENT_OVERRIDES.clear()
    monkeypatch.setattr(sweeps, "COMPARE_ROOT", target_root)
    target_env, _, _ = sweeps.build_point_workload_env("a", "rps", 1)
    assert target_env["GENERATE_TOKEN_BASE"] == "6000"
    assert target_env["WORKLOAD_TEXT_CANDIDATE_SOURCE"] == "fingerprint_cache"


def test_request_cache_retains_only_non_invalid_rows(tmp_path, monkeypatch):
    _configure_small_rps(monkeypatch, tmp_path)
    env, _, _ = sweeps.build_point_workload_env("a", "rps", 1)
    run_root = sweeps.Path(env["RUN_ROOT"])
    _write_dataset(env)

    failed_guard = _write_metrics_and_guard(env, phase="raw", passed=False)
    sweeps.record_workload_text_guard(run_root, "raw", env, returncode=86)
    request_cache = json.loads(
        sweeps.workload_text_request_cache_path(run_root, env).read_text()
    )
    assert "bench_serving_000000" not in request_cache["rows"]
    assert len(request_cache["rows"]) == int(env["NUM_PROMPTS"]) - 1
    assert failed_guard["retryable"] is True

    env["GENERATE_TOKEN_BASE"] = "2000"
    _write_dataset(env)
    _write_metrics_and_guard(env, phase="raw", passed=False)
    # The synthetic helper marks request 0 invalid on every failed guard; the
    # previously safe rows remain reusable until a guard explicitly invalidates
    # them.
    sweeps.record_workload_text_guard(run_root, "raw", env, returncode=86)
    request_cache = json.loads(
        sweeps.workload_text_request_cache_path(run_root, env).read_text()
    )
    assert "bench_serving_000000" not in request_cache["rows"]
    assert len(request_cache["rows"]) == int(env["NUM_PROMPTS"]) - 1


def test_mixed_request_cache_is_not_promoted_to_whole_candidate(tmp_path, monkeypatch):
    _configure_small_rps(monkeypatch, tmp_path)
    env, _, _ = sweeps.build_point_workload_env("a", "rps", 1)
    run_root = sweeps.Path(env["RUN_ROOT"])
    _write_dataset(env)
    guard = _write_metrics_and_guard(env, phase="raw", passed=True)
    guard["request_cache_reused"] = True
    guard["content_mode"] = "mixed_request_cache"
    sweeps._update_workload_text_candidate_cache(
        run_root, env, phase="raw", guard=guard
    )
    assert not sweeps.workload_text_candidate_cache_path(run_root, env).exists()
