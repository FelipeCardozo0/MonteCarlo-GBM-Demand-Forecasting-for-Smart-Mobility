"""Configuration management using Pydantic and YAML."""

import os
from pathlib import Path
from typing import Dict, List, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


class PathsConfig(BaseModel):
    """Paths configuration."""

    raw: str = "data/raw"
    interim: str = "data/interim"
    processed: str = "data/processed"
    reports: str = "reports"


class SplitConfig(BaseModel):
    """Train/valid/test split configuration."""

    train_end: str = "2016-12-31 23:59:00"
    valid_end: str = "2017-03-31 23:59:00"
    horizon_hours: List[int] = [168, 720]


class BaselineConfig(BaseModel):
    """Baseline model configuration."""

    model: Literal["glm", "gam", "prophet"] = "gam"
    seasonal_fourier: Dict[str, int] = {"daily": 5, "weekly": 3}
    weather_terms: List[str] = ["t1", "wind_speed", "hum"]
    holiday_effect: bool = True


class GBMConfig(BaseModel):
    """GBM simulation configuration."""

    n_paths: int = 10000
    dt_hours: float = 1.0
    antithetic: bool = True
    control_variate: str = "baseline"
    seed: int = 42
    regime_by_hour: bool = True
    shrinkage_lambda: float = 0.1


class BacktestConfig(BaseModel):
    """Backtesting configuration."""

    window: Literal["rolling", "expanding"] = "rolling"
    step_hours: int = 24
    initial_train_days: int = 365


class PlotsConfig(BaseModel):
    """Plotting configuration."""

    dpi: int = 300
    width: float = 12.0
    height: float = 6.0
    quantiles: List[float] = [0.1, 0.25, 0.5, 0.75, 0.9]


class MetricsConfig(BaseModel):
    """Metrics configuration."""

    coverage_levels: List[float] = [0.8, 0.95]
    pinball_quantiles: List[float] = [0.1, 0.5, 0.9]


class Config(BaseSettings):
    """Main configuration class."""

    paths: PathsConfig = Field(default_factory=PathsConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    baseline: BaselineConfig = Field(default_factory=BaselineConfig)
    gbm: GBMConfig = Field(default_factory=GBMConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    plots: PlotsConfig = Field(default_factory=PlotsConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)

    class Config:
        """Pydantic config."""

        env_prefix = "GBM_"
        env_nested_delimiter = "__"


def load_config(config_path: str | Path = "configs/default.yaml") -> Config:
    """Load configuration from YAML file with environment overrides.

    Args:
        config_path: Path to YAML configuration file.

    Returns:
        Config: Loaded configuration object.
    """
    config_path = Path(config_path)

    if config_path.exists():
        with open(config_path) as f:
            config_dict = yaml.safe_load(f)
        return Config(**config_dict)
    else:
        # Return default config if file doesn't exist
        return Config()


def get_project_root() -> Path:
    """Get project root directory.

    Returns:
        Path: Project root directory.
    """
    # Try to find project root by looking for pyproject.toml
    current = Path.cwd()
    while current != current.parent:
        if (current / "pyproject.toml").exists():
            return current
        current = current.parent

    # Fallback to current directory
    return Path.cwd()

