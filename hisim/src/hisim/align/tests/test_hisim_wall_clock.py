"""Tests for HiSim wall-clock projection in normalize_hisim_batches().

Covers:
- Clamped batch uses gpu_clock_after_batch - duration as start, preserves gap.
- Old format without gpu_clock_* falls back to cursor (compatibility).
- Total service time (sum of duration_s) unchanged by projection.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# Ensure the module is importable without package install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compare_traces import normalize_hisim_batches


def _iter_row(
    batch_index: int,
    forward: float = 0.01,
    l2_load: float = 0.0,
    l2_backup: float = 0.0,
    gpu_after: float | None = None,
    gpu_before: float | None = None,
    clamped: bool = False,
    mode: str = "DECODE",
    rid_list: list[str] | None = None,
) -> dict:
    """Build a minimal iteration.jsonl row."""
    row = {
        "batch_index": batch_index,
        "forward_latency": forward,
        "l2_load_latency": l2_load,
        "l2_backup_latency": l2_backup,
        "mode": mode,
        "rid_list": rid_list or [f"r{batch_index}"],
        "request_info": [[1, 1]] * (len(rid_list) if rid_list else 1),
    }
    if gpu_after is not None:
        row["gpu_clock_after_batch"] = gpu_after
        row["gpu_clock_before_batch"] = gpu_before if gpu_before is not None else 0.0
        row["gpu_clock_clamped_to_cpu_clock"] = clamped
    return row


def _req_row(
    rid: str,
    created: float,
    last_event: float,
    input_len: int = 128,
    output_len: int = 128,
) -> dict:
    """Build a minimal request.jsonl row."""
    gen = [0.01] * output_len
    return {
        "rid": rid,
        "created_time": created,
        "last_event_time": last_event,
        "input_length": input_len,
        "output_length": output_len,
        "gen_token_latencies": gen,
    }


class TestNormalizeHiSimBatchesWallClock:
    """Verify the wall-clock projection for HiSim batches."""

    def test_clamped_batch_uses_gpu_clock_start(self, tmp_hisim_dir_factory):
        """Batch start = gpu_clock_after_batch - duration, not cursor."""
        iterations = [
            _iter_row(0, forward=0.1, gpu_after=0.21, gpu_before=0.0, clamped=True),
        ]
        requests = [_req_row("r0", created=0.0, last_event=0.5)]
        d = tmp_hisim_dir_factory(iterations=iterations, requests=requests)

        batches = normalize_hisim_batches(d)
        assert len(batches) == 1
        b = batches[0]
        # start = gpu_clock_after - duration = 0.21 - (0.1 + 0 + 0) = 0.11
        assert b["start_s"] == pytest.approx(0.11, abs=1e-9)
        assert b["end_s"] == pytest.approx(0.21, abs=1e-9)
        assert b["wall_clock_source"] == "iteration_gpu_clock_after_batch"
        assert b["time_domain"] == "hisim_replay_wall_clock"

    def test_idle_gap_preserved_between_batches(self, tmp_hisim_dir_factory):
        """Gap between batch 0 end and batch 1 start is preserved."""
        iterations = [
            _iter_row(0, forward=0.1, gpu_after=0.21, gpu_before=0.0, clamped=True),
            # Batch 1 starts later: gpu_clock_after = 0.5, duration = 0.08
            # => start = 0.42, so gap = 0.42 - 0.21 = 0.21
            _iter_row(1, forward=0.08, gpu_after=0.5, gpu_before=0.21, clamped=False),
        ]
        requests = [
            _req_row("r0", created=0.0, last_event=1.0),
            _req_row("r1", created=0.3, last_event=1.0),
        ]
        d = tmp_hisim_dir_factory(iterations=iterations, requests=requests)

        batches = normalize_hisim_batches(d)
        assert len(batches) == 2
        # Gap between batch 0 end (0.21) and batch 1 start (0.42)
        gap = batches[1]["start_s"] - batches[0]["end_s"]
        assert gap == pytest.approx(0.21, abs=1e-9)
        assert batches[1]["idle_gap_before_s"] == pytest.approx(0.21, abs=1e-9)
        # First batch has no gap before it
        assert batches[0]["idle_gap_before_s"] == 0.0

    def test_total_service_time_unchanged(self, tmp_hisim_dir_factory):
        """Sum of duration_s (service time) must equal sum of forward+l2."""
        iterations = [
            _iter_row(0, forward=0.1, l2_load=0.01, l2_backup=0.005, gpu_after=0.25, clamped=True),
            _iter_row(1, forward=0.08, l2_load=0.005, l2_backup=0.002, gpu_after=0.45, clamped=False),
            _iter_row(2, forward=0.05, l2_load=0.0, l2_backup=0.0, gpu_after=0.6, clamped=True),
        ]
        requests = [_req_row(f"r{i}", created=0.0, last_event=2.0) for i in range(3)]
        d = tmp_hisim_dir_factory(iterations=iterations, requests=requests)

        batches = normalize_hisim_batches(d)
        total_service = sum(b["duration_s"] for b in batches)
        expected = (0.1 + 0.01 + 0.005) + (0.08 + 0.005 + 0.002) + 0.05
        assert total_service == pytest.approx(expected, abs=1e-9)

    def test_last_batch_end_aligned_to_max_request_finish(self, tmp_hisim_dir_factory):
        """The last batch end aligns with max(last_event_time) within 2 us."""
        iterations = [
            _iter_row(0, forward=0.1, gpu_after=0.21, clamped=True),
            _iter_row(1, forward=0.05, gpu_after=0.553285309, clamped=False),
        ]
        max_finish = 0.553285309
        requests = [
            _req_row("r0", created=0.0, last_event=0.5),
            _req_row("r1", created=0.3, last_event=max_finish),
        ]
        import tempfile
        d = Path(tempfile.mkdtemp())
        with open(d / "iteration.jsonl", "w") as f:
            for row in iterations:
                f.write(json.dumps(row) + "\n")
        with open(d / "request.jsonl", "w") as f:
            for row in requests:
                f.write(json.dumps(row) + "\n")

        batches = normalize_hisim_batches(d)
        assert batches[-1]["end_s"] == pytest.approx(max_finish, abs=2e-6)

    def test_fallback_to_cursor_when_no_gpu_clock(self, tmp_hisim_dir_factory):
        """Without gpu_clock_* fields, falls back to cursor accumulation."""
        # No gpu_clock_after_batch
        iterations = [
            {"batch_index": 0, "forward_latency": 0.1, "l2_load_latency": 0, "l2_backup_latency": 0,
             "mode": "DECODE", "rid_list": ["r0"], "request_info": [[1, 1]]},
            {"batch_index": 1, "forward_latency": 0.05, "l2_load_latency": 0, "l2_backup_latency": 0,
             "mode": "DECODE", "rid_list": ["r1"], "request_info": [[1, 1]]},
        ]
        requests = [_req_row("r0", 0.0, 1.0), _req_row("r1", 0.0, 1.0)]
        d = tmp_hisim_dir_factory(iterations=iterations, requests=requests)

        batches = normalize_hisim_batches(d)
        assert batches[0]["start_s"] == 0.0
        assert batches[0]["end_s"] == pytest.approx(0.1, abs=1e-9)
        assert batches[1]["start_s"] == pytest.approx(0.1, abs=1e-9)
        assert batches[1]["end_s"] == pytest.approx(0.15, abs=1e-9)
        assert batches[1]["wall_clock_source"] == "cursor_fallback"
        # No gap in cursor mode
        assert batches[1]["idle_gap_before_s"] == 0.0
