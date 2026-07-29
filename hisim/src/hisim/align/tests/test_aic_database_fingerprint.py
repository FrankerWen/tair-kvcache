from pathlib import Path

from aic_database_fingerprint import aic_database_sha256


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
