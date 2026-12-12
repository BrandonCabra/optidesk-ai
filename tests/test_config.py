import logging

import pytest
from pydantic import ValidationError

from src.config import AppSettings, ConfigurationError


def test_settings_defaults_match_design() -> None:
    settings = AppSettings(_env_file=None)

    assert settings.data_source == "local"
    assert settings.observation_days == 90
    assert settings.recurrence_window_days == 30
    assert settings.min_sample_tickets == 10
    assert (settings.ifo_weight_f, settings.ifo_weight_h, settings.ifo_weight_r) == (
        0.40,
        0.35,
        0.25,
    )
    assert settings.aws_region == "us-east-1"
    assert settings.bedrock_model_id == "amazon.nova-lite-v1:0"


def test_settings_read_environment_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OBSERVATION_DAYS", "120")
    monkeypatch.setenv("LOCAL_DATA_DIR", "tmp/input")

    settings = AppSettings(_env_file=None)

    assert settings.observation_days == 120
    assert str(settings.local_data_dir) == "tmp/input"


def test_invalid_ifo_weight_sum_raises_configuration_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with (
        caplog.at_level(logging.ERROR, logger="src.config"),
        pytest.raises(ConfigurationError, match="IFO weights must sum to 1.0"),
    ):
        AppSettings(
            _env_file=None,
            ifo_weight_f=0.5,
            ifo_weight_h=0.35,
            ifo_weight_r=0.25,
        )

    assert "IFO weights must sum to 1.0" in caplog.text


def test_ifo_weight_sum_within_tolerance_is_accepted() -> None:
    settings = AppSettings(
        _env_file=None,
        ifo_weight_f=0.4,
        ifo_weight_h=0.35,
        ifo_weight_r=0.2500000005,
    )

    assert settings.ifo_weight_r == pytest.approx(0.2500000005)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("observation_days", 0),
        ("recurrence_window_days", 0),
        ("min_sample_tickets", 0),
        ("ifo_weight_f", -0.01),
        ("ifo_weight_f", 1.01),
        ("ifo_weight_h", -0.01),
        ("ifo_weight_h", 1.01),
        ("ifo_weight_r", -0.01),
        ("ifo_weight_r", 1.01),
        ("ifo_critical_threshold", -0.01),
        ("ifo_critical_threshold", 100.01),
        ("optimizer_max_candidates", 0),
        ("optimizer_max_candidates", 301),
        ("optimizer_max_budget_usd", 0),
        ("optimizer_max_budget_usd", 10_001),
        ("effectiveness_maintenance", -0.01),
        ("effectiveness_maintenance", 1.01),
        ("effectiveness_reimage", -0.01),
        ("effectiveness_reimage", 1.01),
        ("effectiveness_replace", -0.01),
        ("effectiveness_replace", 1.01),
        ("support_hourly_cost_usd", 0),
    ],
)
def test_field_bounds_reject_invalid_values(field: str, value: float) -> None:
    with pytest.raises(ValidationError):
        AppSettings(_env_file=None, **{field: value})


@pytest.mark.parametrize("s3_bucket", ["", "   "])
def test_s3_data_source_requires_nonempty_bucket(s3_bucket: str) -> None:
    with pytest.raises(ConfigurationError, match="s3_bucket must not be empty"):
        AppSettings(_env_file=None, data_source="s3", s3_bucket=s3_bucket)


def test_s3_data_source_accepts_nonempty_bucket() -> None:
    settings = AppSettings(_env_file=None, data_source="s3", s3_bucket="assets-data")

    assert settings.s3_bucket == "assets-data"
