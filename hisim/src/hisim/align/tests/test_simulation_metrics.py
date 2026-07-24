"""Regression tests for HiSim benchmark metric definitions."""

from __future__ import annotations

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from hisim.simulation.types import RequestStats
from hisim.simulation.utils import calc_metrics


def test_calc_metrics_tpot_uses_output_tokens_minus_one_denominator():
    req = RequestStats(
        rid="r0",
        output_length=4,
        input_length=8,
        queue_start=0.0,
        queue_end=0.01,
        gen_token_latencies=[0.01, 0.01, 0.02, 0.03, 0.04],
    )

    metrics = calc_metrics([req])

    expected_ms = (0.01 + 0.02 + 0.03 + 0.04) / 3 * 1000
    assert metrics["mean_tpot_ms"] == pytest.approx(expected_ms)
    assert metrics["mean_itl_ms"] == pytest.approx(expected_ms)
