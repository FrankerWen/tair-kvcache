import argparse
import importlib.util
from pathlib import Path

from hisim.simulation.bench_serving import (
    BenchmarkMetrics,
    apply_simulation_ingress_envelope,
)


ALIGN_DIR = Path(__file__).resolve().parents[1]


def load_acc_module():
    spec = importlib.util.spec_from_file_location(
        "run_acc_bench_compare_for_ingress_test",
        ALIGN_DIR / "run_acc_bench_compare.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_acc_args(**overrides):
    values = {
        "python": "python",
        "host": "127.0.0.1",
        "model_dir": "/tmp/model",
        "dataset_path": Path("/tmp/dataset.jsonl"),
        "num_prompts": 4,
        "request_rate": float("inf"),
        "request_id_prefix": "OFFICIAL_",
        "warmup_rid_prefix": "WARMUP_",
        "seed": 1,
        "ingress_envelope_ms": 0.0,
        "ingress_envelope_source": "explicit_fixed_ms",
        "ingress_envelope_mode": "auto",
        "ingress_profile_dir": "/tmp/profile",
        "ingress_probe_sizes": 3,
        "ingress_probe_repeats": 3,
        "acc_bench_flush_cache": True,
        "acc_bench_client_timeout": 30,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def option_value(cmd, option):
    return cmd[cmd.index(option) + 1]


def make_metrics() -> BenchmarkMetrics:
    values = {field: 0 for field in BenchmarkMetrics.__dataclass_fields__}
    values.update(
        {
            "bench_mode": "simulation",
            "mean_ttft_ms": 64.0,
            "median_ttft_ms": 60.0,
            "p99_ttft_ms": 90.0,
            "mean_tpot_ms": 10.0,
            "mean_itl_ms": 11.0,
            "mean_e2e_latency_ms": 1378.0,
            "median_e2e_latency_ms": 1300.0,
            "p99_e2e_latency_ms": 1800.0,
            "input_throughput": 125000.0,
        }
    )
    return BenchmarkMetrics(**values)


def test_ingress_envelope_only_adjusts_ttft_and_e2e():
    metrics = make_metrics()

    projected, metadata = apply_simulation_ingress_envelope(metrics, 28.35)

    assert projected.mean_ttft_ms == 92.35
    assert projected.median_ttft_ms == 88.35
    assert projected.p99_ttft_ms == 118.35
    assert projected.mean_e2e_latency_ms == 1406.35
    assert projected.mean_tpot_ms == metrics.mean_tpot_ms
    assert projected.mean_itl_ms == metrics.mean_itl_ms
    assert projected.input_throughput == metrics.input_throughput
    assert metadata["scheduler_arrival_unchanged"] is True
    assert metrics.mean_ttft_ms == 64.0


def test_ingress_envelope_rejects_negative_delay():
    try:
        apply_simulation_ingress_envelope(make_metrics(), -1.0)
    except ValueError as exc:
        assert "non-negative" in str(exc)
    else:
        raise AssertionError("negative ingress delay was accepted")


def test_acc_normal_command_explicitly_disables_inherited_auto_ingress():
    module = load_acc_module()
    cmd = module.build_bench_client_cmd(
        args=make_acc_args(ingress_envelope_mode="auto", ingress_envelope_ms=19.5),
        bench_mode="normal",
        port=30000,
        warmup_requests=1,
        output_file=Path("/tmp/normal.jsonl"),
    )

    assert option_value(cmd, "--simulation-ingress-envelope-mode") == "off"
    assert option_value(cmd, "--simulation-ingress-envelope-ms") == "0"
    assert "--simulation-ingress-profile-dir" not in cmd


def test_acc_simulation_command_keeps_auto_ingress_configuration():
    module = load_acc_module()
    cmd = module.build_bench_client_cmd(
        args=make_acc_args(ingress_envelope_mode="auto"),
        bench_mode="simulation",
        port=30001,
        warmup_requests=0,
        output_file=Path("/tmp/simulation.jsonl"),
    )

    assert option_value(cmd, "--simulation-ingress-envelope-mode") == "auto"
    assert option_value(cmd, "--simulation-ingress-profile-dir") == "/tmp/profile"


def test_acc_clients_receive_canonical_session_prefix_prewarm_configuration():
    module = load_acc_module()
    workload_path = Path("/tmp/canonical-gsp.jsonl")
    args = make_acc_args(
        session_prefix_prewarm=True,
        workload_path=workload_path,
        session_prefix_warmup_rid_prefix="prefix_warmup",
    )

    for bench_mode in ("normal", "simulation"):
        cmd = module.build_bench_client_cmd(
            args=args,
            bench_mode=bench_mode,
            port=30001,
            warmup_requests=0,
            output_file=Path(f"/tmp/{bench_mode}.jsonl"),
        )
        assert "--session-prefix-prewarm" in cmd
        assert (
            option_value(cmd, "--session-prefix-prewarm-workload-path")
            == str(workload_path)
        )
        assert (
            option_value(cmd, "--session-prefix-warmup-rid-prefix")
            == "prefix_warmup"
        )


def test_acc_flush_cache_only_applies_to_normal_client(monkeypatch, tmp_path):
    module = load_acc_module()
    commands = []

    def fake_run(cmd, **kwargs):
        commands.append(cmd)

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    args = make_acc_args()

    for bench_mode in ("normal", "simulation"):
        module.run_bench_client(
            args=args,
            bench_mode=bench_mode,
            port=30000,
            warmup_requests=0,
            output_file=tmp_path / bench_mode / "metrics.jsonl",
            stdout_log=tmp_path / bench_mode / "bench.stdout.log",
            env={},
        )

    assert "--flush-cache" in commands[0]
    assert "--flush-cache" not in commands[1]


def test_acc_ingress_mode_defaults_to_auto_for_rps_only():
    module = load_acc_module()

    assert module.resolve_ingress_envelope_mode("rps", None) == "auto"
    assert module.resolve_ingress_envelope_mode("single_batch", None) == "off"
    assert module.resolve_ingress_envelope_mode("rps", "off") == "off"
