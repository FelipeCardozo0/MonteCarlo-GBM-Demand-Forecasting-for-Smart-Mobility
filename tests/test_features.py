"""Test feature engineering."""

import numpy as np
import pandas as pd
import pytest

from gbm_demand.features import add_calendar_features, add_fourier_features


def test_add_calendar_features():
    """Test calendar feature addition."""
    df = pd.DataFrame({
        "timestamp": pd.date_range("2020-01-01", periods=48, freq="H", tz="UTC"),
        "cnt": np.random.randint(0, 100, 48),
    })

    df_feat = add_calendar_features(df)

    # Check new columns exist
    assert "hour" in df_feat.columns
    assert "day_of_week" in df_feat.columns
    assert "month" in df_feat.columns
    assert "is_weekend" in df_feat.columns
    assert "is_holiday" in df_feat.columns

    # Check hour range
    assert df_feat["hour"].min() >= 0
    assert df_feat["hour"].max() <= 23

    # Check day_of_week range
    assert df_feat["day_of_week"].min() >= 0
    assert df_feat["day_of_week"].max() <= 6


def test_add_fourier_features():
    """Test Fourier feature addition."""
    df = pd.DataFrame({
        "timestamp": pd.date_range("2020-01-01", periods=168, freq="H", tz="UTC"),
        "cnt": np.random.randint(0, 100, 168),
    })

    periods = {"daily": 24, "weekly": 168}
    n_terms = {"daily": 3, "weekly": 2}

    df_feat = add_fourier_features(df, periods, n_terms)

    # Check Fourier columns exist
    for period_name in periods.keys():
        for k in range(1, n_terms[period_name] + 1):
            assert f"{period_name}_sin_{k}" in df_feat.columns
            assert f"{period_name}_cos_{k}" in df_feat.columns

    # Check Fourier terms have correct range
    for col in df_feat.columns:
        if "sin" in col or "cos" in col:
            assert df_feat[col].min() >= -1.0
            assert df_feat[col].max() <= 1.0

    # Check mean is close to zero (for full cycles)
    daily_sin_1 = df_feat["daily_sin_1"]
    assert abs(daily_sin_1.mean()) < 0.1  # Should be close to 0 for full cycles

