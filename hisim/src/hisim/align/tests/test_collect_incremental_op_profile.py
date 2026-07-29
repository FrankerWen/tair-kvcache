from pathlib import Path

from collect_incremental_op_profile import (
    completed_single_batch_points,
    parse_run_command_env,
)


def test_parse_generated_run_command_environment(tmp_path):
    path = tmp_path / "run_command.sh"
    path.write_text(
        """#!/usr/bin/env bash
env \\
  RUN_ROOT=/tmp/point \\
  ACTUAL_SGLANG_TORCH_PROFILE=0 \\
  AIC_SIM_ACCELERATOR_NAME=NVIDIA\\ H100\\ PCIe \\
  SGLANG_EP_DISPATCH_ALGORITHM='' \\
  bash ./run_align_pipeline.sh
""",
        encoding="utf-8",
    )

    values = parse_run_command_env(path)

    assert values["RUN_ROOT"] == "/tmp/point"
    assert values["ACTUAL_SGLANG_TORCH_PROFILE"] == "0"
    assert values["AIC_SIM_ACCELERATOR_NAME"] == "NVIDIA H100 PCIe"
    assert values["SGLANG_EP_DISPATCH_ALGORITHM"] == ""


def test_completed_points_require_measured_actual_and_aic_breakdown(tmp_path):
    complete = tmp_path / "sweep_a_single_batch_point_1"
    incomplete = tmp_path / "sweep_a_single_batch_point_2"
    for root in (complete, incomplete):
        (root / "actual").mkdir(parents=True)
        (root / "hisim_aic").mkdir()
        (root / "run_command.sh").write_text("placeholder", encoding="utf-8")
        (root / "actual/client_metrics.jsonl").write_text("{}\n", encoding="utf-8")
        (root / "actual/requests.jsonl").write_text("{}\n", encoding="utf-8")
    (complete / "hisim_aic/aic_op_breakdown.jsonl").write_text(
        "{}\n",
        encoding="utf-8",
    )

    assert completed_single_batch_points(tmp_path) == [Path(complete)]
