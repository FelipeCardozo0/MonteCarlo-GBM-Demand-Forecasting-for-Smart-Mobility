"""Test schema validation."""

import numpy as np
import pandas as pd
import pytest

from gbm_demand.io import validate_schema


def test_validate_schema_success():
    """Test successful schema validation."""
    df = pd.DataFrame({
        "timestamp": pd.date_range("2020-01-01", periods=10, freq="H", tz="UTC"),
        "cnt": np.arange(10),
        "t1": np.random.randn(10),
        "t2": np.random.randn(10),
        "hum": np.random.rand(10) * 100,
        "wind_speed": np.random.rand(10) * 20,
        "weather_code": np.random.randint(1, 5, 10).astype(float),
        "is_holiday": np.zeros(10),
        "is_weekend": np.zeros(10),
        "season": np.ones(10) * 3,
    })

    # Should not raise
    validate_schema(df)


def test_validate_schema_missing_columns():
    """Test schema validation with missing columns."""
    df = pd.DataFrame({
        "timestamp": pd.date_range("2020-01-01", periods=10, freq="H", tz="UTC"),
        "cnt": np.arange(10),
    })

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_schema(df)


def test_validate_schema_non_datetime():
    """Test schema validation with non-datetime timestamp."""
    df = pd.DataFrame({
        "timestamp": ["2020-01-01"] * 10,
        "cnt": np.arange(10),
        "t1": np.random.randn(10),
        "t2": np.random.randn(10),
        "hum": np.random.rand(10) * 100,
        "wind_speed": np.random.rand(10) * 20,
        "weather_code": np.random.randint(1, 5, 10).astype(float),
        "is_holiday": np.zeros(10),
        "is_weekend": np.zeros(10),
        "season": np.ones(10) * 3,
    })

    with pytest.raises(ValueError, match="must be datetime type"):
        validate_schema(df)


def test_validate_schema_negative_cnt():
    """Test schema validation with negative cnt."""
    df = pd.DataFrame({
        "timestamp": pd.date_range("2020-01-01", periods=10, freq="H", tz="UTC"),
        "cnt": np.arange(-5, 5),
        "t1": np.random.randn(10),
        "t2": np.random.randn(10),
        "hum": np.random.rand(10) * 100,
        "wind_speed": np.random.rand(10) * 20,
        "weather_code": np.random.randint(1, 5, 10).astype(float),
        "is_holiday": np.zeros(10),
        "is_weekend": np.zeros(10),
        "season": np.ones(10) * 3,
    })

    with pytest.raises(ValueError, match="contains negative values"):
        validate_schema(df)

