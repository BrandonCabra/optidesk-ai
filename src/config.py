from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class ConfigurationError(Exception):
    """Raised when cross-field application settings are invalid."""


class AppSettings(BaseSettings):
    data_source: Literal["s3", "local"] = "local"
    s3_bucket: str = ""
    s3_prefix: str = "data/"
    local_data_dir: Path = Path("data/raw")

    observation_days: int = Field(default=90, gt=0)
    recurrence_window_days: int = Field(default=30, gt=0)
    min_sample_tickets: int = Field(default=10, ge=1)

    ifo_weight_f: float = Field(default=0.40, ge=0.0, le=1.0)
    ifo_weight_h: float = Field(default=0.35, ge=0.0, le=1.0)
    ifo_weight_r: float = Field(default=0.25, ge=0.0, le=1.0)
    ifo_critical_threshold: float = Field(default=70.0, ge=0.0, le=100.0)

    optimizer_max_candidates: int = Field(default=300, ge=1, le=300)
    optimizer_max_budget_usd: int = Field(default=10_000, ge=1, le=10_000)

    effectiveness_maintenance: float = Field(default=0.25, ge=0.0, le=1.0)
    effectiveness_reimage: float = Field(default=0.55, ge=0.0, le=1.0)
    effectiveness_replace: float = Field(default=0.85, ge=0.0, le=1.0)
    support_hourly_cost_usd: float = Field(default=50.0, gt=0.0)

    aws_region: str = "us-east-1"
    bedrock_model_id: str = "amazon.nova-lite-v1:0"

    ai_provider: Literal["bedrock", "gemini", "deterministic"] = "bedrock"
    gemini_api_key: str = ""
    gemini_model_id: str = "gemini-3.5-flash-lite"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @model_validator(mode="after")
    def validate_s3_bucket(self) -> Self:
        if self.data_source == "s3" and not self.s3_bucket.strip():
            message = "s3_bucket must not be empty when data_source is 's3'"
            logger.error(message)
            raise ConfigurationError(message)
        return self

    @model_validator(mode="after")
    def validate_ifo_weights(self) -> Self:
        weights_sum = self.ifo_weight_f + self.ifo_weight_h + self.ifo_weight_r
        if not math.isclose(weights_sum, 1.0, rel_tol=0.0, abs_tol=1e-9):
            message = f"IFO weights must sum to 1.0; got {weights_sum:.12g}"
            logger.error(message)
            raise ConfigurationError(message)
        return self
