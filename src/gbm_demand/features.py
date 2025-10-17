"""Feature engineering: calendar, seasonality, weather transforms."""

import logging
from typing import List

import holidays
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def add_calendar_features(df: pd.DataFrame, country: str = "UK") -> pd.DataFrame:
    """Add calendar-based features.

    Args:
        df: DataFrame with timestamp column.
        country: Country code for holidays (default 'UK').

    Returns:
        pd.DataFrame: DataFrame with calendar features.
    """
    df = df.copy()

    # Extract time components
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek  # 0=Monday, 6=Sunday
    df["day_of_month"] = df["timestamp"].dt.day
    df["month"] = df["timestamp"].dt.month
    df["year"] = df["timestamp"].dt.year
    df["quarter"] = df["timestamp"].dt.quarter

    # Weekend flag (if not already present)
    if "is_weekend" not in df.columns:
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(float)

    # Holiday calendar
    country_holidays = holidays.country_holidays(country)

    if "is_holiday" not in df.columns:
        df["is_holiday"] = df["timestamp"].dt.date.apply(lambda x: x in country_holidays).astype(float)

    # School break approximation (UK)
    # Approximate dates - can be refined with actual data
    df["is_school_break"] = 0.0

    for _, row in df.iterrows():
        date = row["timestamp"].date()
        month = date.month
        day = date.day

        # Summer break: mid-July to early September
        if (month == 7 and day >= 15) or month == 8 or (month == 9 and day <= 7):
            df.loc[df["timestamp"] == row["timestamp"], "is_school_break"] = 1.0
        # Christmas break: mid-December to early January
        elif (month == 12 and day >= 20) or (month == 1 and day <= 5):
            df.loc[df["timestamp"] == row["timestamp"], "is_school_break"] = 1.0
        # Half-term breaks (approximate mid-February, May, October)
        elif (month == 2 and 10 <= day <= 18):
            df.loc[df["timestamp"] == row["timestamp"], "is_school_break"] = 1.0
        elif (month == 5 and 25 <= day <= 31):
            df.loc[df["timestamp"] == row["timestamp"], "is_school_break"] = 1.0
        elif (month == 10 and 20 <= day <= 28):
            df.loc[df["timestamp"] == row["timestamp"], "is_school_break"] = 1.0

    n_school_breaks = df["is_school_break"].sum()
    logger.info(f"Added calendar features: {n_school_breaks} school break periods identified")

    return df


def add_fourier_features(
    df: pd.DataFrame,
    periods: dict[str, int],
    n_terms: dict[str, int],
) -> pd.DataFrame:
    """Add Fourier seasonal terms.

    Args:
        df: DataFrame with timestamp column.
        periods: Dictionary mapping period name to hours (e.g., {'daily': 24, 'weekly': 168}).
        n_terms: Dictionary mapping period name to number of Fourier terms.

    Returns:
        pd.DataFrame: DataFrame with Fourier features.
    """
    df = df.copy()

    # Create hour index from start
    start_time = df["timestamp"].min()
    df["hours_since_start"] = (df["timestamp"] - start_time).dt.total_seconds() / 3600

    for period_name, period_hours in periods.items():
        k_terms = n_terms.get(period_name, 3)

        for k in range(1, k_terms + 1):
            # Sine and cosine terms
            theta = 2 * np.pi * k * df["hours_since_start"] / period_hours

            df[f"{period_name}_sin_{k}"] = np.sin(theta)
            df[f"{period_name}_cos_{k}"] = np.cos(theta)

        logger.info(f"Added {k_terms} Fourier terms for {period_name} period ({period_hours}h)")

    # Drop temporary column
    df = df.drop(columns=["hours_since_start"])

    return df


def add_weather_interactions(df: pd.DataFrame, base_features: List[str]) -> pd.DataFrame:
    """Add interaction and polynomial weather features.

    Args:
        df: DataFrame with weather columns.
        base_features: List of base weather feature names.

    Returns:
        pd.DataFrame: DataFrame with interaction features.
    """
    df = df.copy()

    # Add squared terms for non-linear effects
    for feat in base_features:
        if feat in df.columns:
            df[f"{feat}_squared"] = df[feat] ** 2

    # Add interactions (only between different features to avoid redundancy)
    if "t1" in df.columns and "hum" in df.columns:
        df["t1_x_hum"] = df["t1"] * df["hum"]

    if "wind_speed" in df.columns and "hum" in df.columns:
        df["wind_x_hum"] = df["wind_speed"] * df["hum"]

    logger.info(f"Added weather interactions and polynomial terms")

    return df


def engineer_features(
    df: pd.DataFrame,
    fourier_config: dict[str, int],
    weather_terms: List[str],
    add_interactions: bool = False,
) -> pd.DataFrame:
    """Complete feature engineering pipeline.

    Args:
        df: Raw DataFrame.
        fourier_config: Dictionary with 'daily' and 'weekly' Fourier term counts.
        weather_terms: List of weather variables to include.
        add_interactions: Whether to add interaction terms.

    Returns:
        pd.DataFrame: DataFrame with engineered features.
    """
    logger.info("Starting feature engineering")

    # Add calendar features
    df = add_calendar_features(df)

    # Add Fourier seasonal terms
    periods = {"daily": 24, "weekly": 168}
    n_terms = fourier_config
    df = add_fourier_features(df, periods, n_terms)

    # Add weather interactions if requested
    if add_interactions:
        df = add_weather_interactions(df, weather_terms)

    # Log feature count
    feature_cols = [c for c in df.columns if c not in ["timestamp", "cnt"]]
    logger.info(f"Feature engineering complete: {len(feature_cols)} features created")

    return df


def get_feature_names(df: pd.DataFrame, exclude: List[str] = None) -> List[str]:
    """Get list of feature names, excluding specified columns.

    Args:
        df: DataFrame.
        exclude: List of column names to exclude.

    Returns:
        List[str]: Feature column names.
    """
    if exclude is None:
        exclude = ["timestamp", "cnt", "is_closure"]

    features = [c for c in df.columns if c not in exclude]
    return features

