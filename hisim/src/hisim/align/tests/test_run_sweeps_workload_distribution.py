from run_sweeps import (
    expected_aic_strict_workload_distribution,
    expected_aic_workload_distribution,
)


def test_expected_aic_workload_distribution_defaults_to_balanced():
    assert expected_aic_workload_distribution({}) == "balanced"


def test_expected_aic_workload_distribution_accepts_recorded():
    assert (
        expected_aic_workload_distribution(
            {"AIC_WORKLOAD_DISTRIBUTION": "recorded"}
        )
        == "recorded"
    )


def test_expected_aic_strict_workload_distribution_defaults_false():
    assert expected_aic_strict_workload_distribution({}) is False


def test_expected_aic_strict_workload_distribution_accepts_truthy_values():
    for value in ("1", "true", "yes", "on", "TRUE"):
        assert (
            expected_aic_strict_workload_distribution(
                {"AIC_STRICT_WORKLOAD_DISTRIBUTION": value}
            )
            is True
        )
