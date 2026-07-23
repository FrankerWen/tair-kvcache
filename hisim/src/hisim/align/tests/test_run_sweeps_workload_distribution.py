from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_sweeps import expected_aic_workload_distribution


def test_expected_aic_workload_distribution_defaults_to_balanced():
    assert expected_aic_workload_distribution({}) == "balanced"


def test_expected_aic_workload_distribution_accepts_recorded():
    assert expected_aic_workload_distribution({"AIC_WORKLOAD_DISTRIBUTION": "recorded"}) == "recorded"
