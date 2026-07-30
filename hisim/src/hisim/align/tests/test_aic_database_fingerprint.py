from pathlib import Path

import run_sweeps as sweeps
from aic_database_fingerprint import aic_database_sha256, aic_source_sha256


def _fingerprint(root: Path) -> str | None:
    return aic_database_sha256(
        str(root),
        device_name="h20_pcie",
        backend="sglang",
        backend_version="0.5.9",
    )


def test_aic_database_sha256_tracks_operator_content(tmp_path):
    data = tmp_path / "data/h20_pcie/sglang/0.5.9"
    data.mkdir(parents=True)
    table = data / "wideep_generation_mla_perf.txt"
    table.write_text("latency\n0.9\n", encoding="utf-8")
    (tmp_path / "h20_pcie.yaml").write_text("name: h20\n", encoding="utf-8")

    before = _fingerprint(tmp_path)
    table.write_text("latency\n0.8\n", encoding="utf-8")
    after = _fingerprint(tmp_path)

    assert before
    assert after
    assert before != after


def test_aic_database_sha256_ignores_unrelated_staging(tmp_path):
    data = tmp_path / "data/h20_pcie/sglang/0.5.9"
    data.mkdir(parents=True)
    (data / "gemm_perf.txt").write_text("latency\n1.0\n", encoding="utf-8")
    before = _fingerprint(tmp_path)
    staging = tmp_path / ".staging"
    staging.mkdir()
    (staging / "notes.txt").write_text("diagnostic only\n", encoding="utf-8")

    assert _fingerprint(tmp_path) == before


def test_aic_source_sha256_tracks_python_implementation(tmp_path):
    package = tmp_path / "src/aiconfigurator"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    implementation = package / "model.py"
    implementation.write_text("VALUE = 1\n", encoding="utf-8")
    aic_source_sha256.cache_clear()
    before = aic_source_sha256(str(tmp_path))
    implementation.write_text("VALUE = 2\n", encoding="utf-8")
    aic_source_sha256.cache_clear()
    after = aic_source_sha256(str(tmp_path))

    assert before
    assert after
    assert before != after


def test_aic_source_sha256_ignores_non_python_artifacts(tmp_path):
    package = tmp_path / "src/aiconfigurator"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "model.py").write_text("VALUE = 1\n", encoding="utf-8")
    aic_source_sha256.cache_clear()
    before = aic_source_sha256(str(tmp_path))
    (package / "notes.txt").write_text("diagnostic only\n", encoding="utf-8")
    aic_source_sha256.cache_clear()

    assert aic_source_sha256(str(tmp_path)) == before


def test_aic_replay_stale_when_implementation_fingerprint_changes(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        sweeps,
        "find_event",
        lambda *args: {"aiconfigurator_source_sha256": "old"},
    )
    monkeypatch.setattr(sweeps, "aic_database_sha256", lambda *args, **kwargs: None)
    monkeypatch.setattr(sweeps, "aic_source_sha256", lambda *args: "new")

    assert sweeps.is_aic_config_stale(
        tmp_path,
        {"AIC_ROOT": str(tmp_path)},
    )
