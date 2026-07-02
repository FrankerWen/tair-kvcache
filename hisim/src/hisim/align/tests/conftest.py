"""Shared fixtures for compare_traces wall-clock alignment tests."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


@pytest.fixture
def tmp_hisim_dir_factory():
    """Factory that creates a temporary HiSim directory with custom data."""

    def _make(
        iterations: list[dict] | None = None,
        requests: list[dict] | None = None,
    ) -> Path:
        d = Path(tempfile.mkdtemp())
        if iterations is not None:
            _write_jsonl(d / "iteration.jsonl", iterations)
        if requests is not None:
            _write_jsonl(d / "request.jsonl", requests)
        return d

    return _make


@pytest.fixture
def tmp_actual_dir_factory():
    """Factory that creates a temporary Actual directory with custom data."""

    def _make(
        events: list[dict] | None = None,
        requests: list[dict] | None = None,
        client_metrics: list[dict] | None = None,
    ) -> Path:
        d = Path(tempfile.mkdtemp())
        if events is not None:
            _write_jsonl(d / "events.jsonl", events)
        if requests is not None:
            _write_jsonl(d / "requests.jsonl", requests)
        if client_metrics is not None:
            _write_jsonl(d / "client_metrics.jsonl", client_metrics)
        return d

    return _make


@pytest.fixture
def tmp_raw_dir_factory():
    """Factory that creates a temporary Raw directory with custom data."""

    def _make(raw_events: list[dict] | None = None) -> Path:
        d = Path(tempfile.mkdtemp())
        if raw_events is not None:
            _write_jsonl(d / "raw_events.jsonl", raw_events)
        return d

    return _make
