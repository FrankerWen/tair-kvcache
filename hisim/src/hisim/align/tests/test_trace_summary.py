"""Tests for trace_summary_from_hisim / trace_summary_from_raw wall-span duration.

Covers:
- HiSim summary duration = max(last_event_time) - min(created_time), not max(e2e).
- Raw summary duration = max(end_ts) - min(start_ts), not single request duration.
- Mean TTFT/TPOT/E2E are unchanged by the duration change.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compare_traces import trace_summary_from_hisim, trace_summary_from_raw


def _req_row(
    rid: str,
    created: float,
    last_event: float,
    input_len: int = 128,
    output_len: int = 4,
    gen_latencies: list[float] | None = None,
) -> dict:
    if gen_latencies is None:
        gen_latencies = [0.01, 0.02, 0.02, 0.02][:output_len]
    return {
        "rid": rid,
        "created_time": created,
        "last_event_time": last_event,
        "input_length": input_len,
        "output_length": output_len,
        "gen_token_latencies": gen_latencies,
    }


class TestTraceSummaryFromHiSim:
    """Verify HiSim trace summary uses workload wall span."""

    def test_duration_is_wall_span_not_max_e2e(self, tmp_hisim_dir_factory):
        """Duration = max(last_event_time) - min(created_time)."""
        # Request 0: created=0.0, last_event=1.0, e2e=0.07
        # Request 1: created=2.0, last_event=3.0, e2e=0.07
        # Wall span = 3.0 - 0.0 = 3.0
        # max(e2e) = 0.07 (wrong)
        requests = [
            _req_row("r0", created=0.0, last_event=1.0),
            _req_row("r1", created=2.0, last_event=3.0),
        ]
        d = tmp_hisim_dir_factory(requests=requests)

        summary = trace_summary_from_hisim(d)
        assert summary["duration"] == pytest.approx(3.0, abs=1e-9)

    def test_mean_ttft_tpot_e2e_unchanged(self, tmp_hisim_dir_factory):
        """Mean TTFT/TPOT/E2E are not affected by duration change."""
        requests = [
            _req_row("r0", created=0.0, last_event=1.0,
                     gen_latencies=[0.01, 0.02, 0.02, 0.02]),
            _req_row("r1", created=2.0, last_event=3.0,
                     gen_latencies=[0.015, 0.025, 0.025, 0.025]),
        ]
        d = tmp_hisim_dir_factory(requests=requests)

        summary = trace_summary_from_hisim(d)
        # TTFT = first gen latency: mean(0.01, 0.015) = 0.0125
        assert summary["mean_ttft_ms"] == pytest.approx(12.5, abs=1e-6)
        # TPOT = mean of inter-token latencies per request
        # r0: mean(0.02, 0.02, 0.02) = 0.02
        # r1: mean(0.025, 0.025, 0.025) = 0.025
        # overall mean = 0.0225
        assert summary["mean_tpot_ms"] == pytest.approx(22.5, abs=1e-6)
        # E2E = sum of gen latencies per request
        # r0: 0.01+0.02+0.02+0.02 = 0.07
        # r1: 0.015+0.025+0.025+0.025 = 0.09
        # mean = 0.08
        assert summary["mean_e2e_latency_ms"] == pytest.approx(80.0, abs=1e-6)

    def test_tpot_uses_output_tokens_minus_one_denominator(self, tmp_hisim_dir_factory):
        """An extra internal latency must not change the TPOT denominator."""
        requests = [
            _req_row(
                "r0",
                created=0.0,
                last_event=1.0,
                output_len=4,
                # TTFT plus four post-first intervals.  The official window
                # is divided by 4 - 1, not by the four list entries.
                gen_latencies=[0.01, 0.01, 0.02, 0.03, 0.04],
            )
        ]
        d = tmp_hisim_dir_factory(requests=requests)

        summary = trace_summary_from_hisim(d)
        assert summary["mean_tpot_ms"] == pytest.approx((0.01 + 0.02 + 0.03 + 0.04) / 3 * 1000)
        assert summary["mean_itl_ms"] == pytest.approx(summary["mean_tpot_ms"])

    def test_input_throughput_uses_wall_span(self, tmp_hisim_dir_factory):
        """input_throughput = total_input / wall_span_duration."""
        requests = [
            _req_row("r0", created=0.0, last_event=1.0, input_len=100),
            _req_row("r1", created=2.0, last_event=3.0, input_len=200),
        ]
        d = tmp_hisim_dir_factory(requests=requests)

        summary = trace_summary_from_hisim(d)
        # total_input = 300, wall_span = 3.0
        assert summary["input_throughput"] == pytest.approx(100.0, abs=1e-6)


class TestTraceSummaryFromRaw:
    """Verify Raw trace summary uses workload wall span."""

    def _raw_e2e(self, rid: str, start_ts: float, dur: float, input_len: int = 128, output_len: int = 4) -> dict:
        return {
            "event": "raw_request_e2e",
            "rid": rid,
            "start_ts": start_ts,
            "duration_s": dur,
            "rid_list": [rid],
            "payload_summary": {"input_len": input_len, "output_len": output_len},
        }

    def test_duration_is_wall_span_not_single_request(self, tmp_raw_dir_factory):
        """Duration = max(end_ts) - min(start_ts), not single request duration."""
        # Request 0: start=10.0, dur=1.0, end=11.0
        # Request 1: start=12.0, dur=0.5, end=12.5
        # Wall span = 12.5 - 10.0 = 2.5
        # Single request dur = 0.5 (wrong)
        raw_events = [
            self._raw_e2e("r0", start_ts=10.0, dur=1.0),
            self._raw_e2e("r1", start_ts=12.0, dur=0.5),
        ]
        d = tmp_raw_dir_factory(raw_events=raw_events)

        summary = trace_summary_from_raw(d)
        assert summary["duration"] == pytest.approx(2.5, abs=1e-9)

    def test_input_throughput_uses_wall_span(self, tmp_raw_dir_factory):
        """input_throughput = total_input / wall_span_duration."""
        raw_events = [
            self._raw_e2e("r0", start_ts=10.0, dur=1.0, input_len=100),
            self._raw_e2e("r1", start_ts=12.0, dur=0.5, input_len=200),
        ]
        d = tmp_raw_dir_factory(raw_events=raw_events)

        summary = trace_summary_from_raw(d)
        # total_input = 300, wall_span = 2.5
        assert summary["input_throughput"] == pytest.approx(120.0, abs=1e-6)
