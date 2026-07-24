from dataclasses import dataclass

import pytest

import hisim.time_predictor.aiconfigurator as aic_predictor


def test_legacy_model_config_omits_disabled_strict_option(monkeypatch):
    @dataclass
    class LegacyModelConfig:
        tp_size: int = 1

    monkeypatch.setattr(aic_predictor, "ModelConfig", LegacyModelConfig)

    config = aic_predictor._build_model_config(
        tp_size=4, strict_workload_distribution=False
    )

    assert config.tp_size == 4


def test_legacy_model_config_rejects_enabled_strict_option(monkeypatch):
    @dataclass
    class LegacyModelConfig:
        tp_size: int = 1

    monkeypatch.setattr(aic_predictor, "ModelConfig", LegacyModelConfig)

    with pytest.raises(RuntimeError, match="requires an aiconfigurator ModelConfig"):
        aic_predictor._build_model_config(
            tp_size=4, strict_workload_distribution=True
        )


def test_supported_model_config_receives_explicit_strict_option(monkeypatch):
    @dataclass
    class StrictModelConfig:
        tp_size: int = 1
        strict_workload_distribution: bool = False

    monkeypatch.setattr(aic_predictor, "ModelConfig", StrictModelConfig)

    config = aic_predictor._build_model_config(
        tp_size=4, strict_workload_distribution=True
    )

    assert config.tp_size == 4
    assert config.strict_workload_distribution is True
