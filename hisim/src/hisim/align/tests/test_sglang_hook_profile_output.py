"""Regression tests for multi-rank simulation profile output publication."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from hisim.simulation.sglang.sglang_hook import _publish_profile_outputs
from hisim.simulation.types import RequestStats


def _publish(tmp_path: Path, *, tp_rank: int) -> bool:
    scheduler = SimpleNamespace(tp_rank=tp_rank, pp_rank=0, dp_rank=0)
    return _publish_profile_outputs(
        scheduler,
        str(tmp_path),
        {"completed": 1, "mean_ttft_ms": 2.5},
        [{"batch_id": 7, "mode": "DECODE"}],
        [RequestStats(rid="r0", created_time=0.0, queue_start=0.0, queue_end=0.1)],
        [{"mode": "DECODE", "latency_ms": 1.25}],
    )


def test_non_primary_rank_does_not_publish_profile_outputs(tmp_path):
    assert _publish(tmp_path, tp_rank=1) is False
    assert list(tmp_path.iterdir()) == []


def test_primary_rank_publishes_valid_atomic_profile_outputs(tmp_path):
    assert _publish(tmp_path, tp_rank=0) is True

    assert json.loads((tmp_path / "metrics.json").read_text()) == {
        "completed": 1,
        "mean_ttft_ms": 2.5,
    }
    assert json.loads((tmp_path / "iteration.jsonl").read_text()) == {
        "batch_id": 7,
        "mode": "DECODE",
    }
    assert json.loads((tmp_path / "request.jsonl").read_text())["rid"] == "r0"
    assert json.loads((tmp_path / "aic_op_breakdown.jsonl").read_text()) == {
        "mode": "DECODE",
        "latency_ms": 1.25,
    }
    assert list(tmp_path.glob("*.tmp")) == []
