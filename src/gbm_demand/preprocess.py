"""Data preprocessing: cleaning, typing, imputation."""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def clean_data(df: pd.DataFrame, max_gap_hours: int = 3) -> pd.DataFrame:
    """Clean and preprocess raw data.

    Args:
        df: Raw DataFrame.
        max_gap_hours: Maximum gap size (hours) for interpolation.

    Returns:
        pd.DataFrame: Cleaned data.
    """
    df = df.copy()

    logger.info(f"Starting cleaning with {len(df)} records")

    # Remove exact duplicates
    n_duplicates = df.duplicated().sum()
    if n_duplicates > 0:
        logger.warning(f"Removing {n_duplicates} duplicate rows")
        df = df.drop_duplicates()

    # Check for missing timestamps (should not happen after loading)
    if df["timestamp"].isna().any():
        logger.warning("Removing rows with missing timestamps")
        df = df.dropna(subset=["timestamp"])

    # Never impute cnt - drop rows with missing demand
    if df["cnt"].isna().any():
        n_missing = df["cnt"].isna().sum()
        logger.warning(f"Removing {n_missing} rows with missing demand (cnt)")
        df = df.dropna(subset=["cnt"])

    # Interpolate weather variables for small gaps
    weather_cols = ["t1", "t2", "hum", "wind_speed"]

    for col in weather_cols:
        if col in df.columns:
            missing_before = df[col].isna().sum()
            if missing_before > 0:
                # Only interpolate small gaps
                df[col] = df[col].interpolate(method="linear", limit=max_gap_hours, limit_direction="both")

                missing_after = df[col].isna().sum()
                if missing_after > 0:
                    # Fill remaining with forward/backward fill
                    df[col] = df[col].fillna(method="ffill").fillna(method="bfill")

                logger.info(f"Interpolated {col}: {missing_before} -> {missing_after} missing values")

    # Flag potential closures (very low demand for extended periods)
    df["is_closure"] = (df["cnt"] == 0) & (df["cnt"].rolling(window=6, center=True).mean() < 5)
    n_closures = df["is_closure"].sum()
    if n_closures > 0:
        logger.info(f"Flagged {n_closures} potential closure periods")

    # Ensure proper types
    df["cnt"] = df["cnt"].astype(int)

    logger.info(f"Cleaning complete: {len(df)} records remaining")

    return df


def detect_outliers(df: pd.DataFrame, column: str = "cnt", method: str = "iqr", threshold: float = 3.0) -> pd.Series:
    """Detect outliers in a column.

    Args:
        df: DataFrame.
        column: Column name to check.
        method: Detection method ('iqr' or 'zscore').
        threshold: Threshold for outlier detection.

    Returns:
        pd.Series: Boolean mask of outliers.
    """
    if method == "iqr":
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - threshold * IQR
        upper = Q3 + threshold * IQR
        outliers = (df[column] < lower) | (df[column] > upper)

    elif method == "zscore":
        z_scores = np.abs((df[column] - df[column].mean()) / df[column].std())
        outliers = z_scores > threshold

    else:
        raise ValueError(f"Unknown outlier detection method: {method}")

    n_outliers = outliers.sum()
    logger.info(f"Detected {n_outliers} outliers in '{column}' using {method} method")

    return outliers


def create_time_index(df: pd.DataFrame, freq: str = "H") -> pd.DataFrame:
    """Create complete time index with specified frequency.

    Args:
        df: DataFrame with timestamp column.
        freq: Pandas frequency string (default 'H' for hourly).

    Returns:
        pd.DataFrame: DataFrame with complete time index.
    """
    # Create complete time range
    time_range = pd.date_range(
        start=df["timestamp"].min(),
        end=df["timestamp"].max(),
        freq=freq,
        tz=df["timestamp"].dt.tz,
    )

    # Reindex to fill gaps
    df_complete = df.set_index("timestamp").reindex(time_range)
    df_complete.index.name = "timestamp"
    df_complete = df_complete.reset_index()

    n_added = len(df_complete) - len(df)
    if n_added > 0:
        logger.warning(f"Added {n_added} missing time periods to create complete index")

    return df_complete


def split_data(
    df: pd.DataFrame,
    train_end: str,
    valid_end: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data into train/valid/test sets.

    Args:
        df: DataFrame with timestamp column.
        train_end: End timestamp for training data (inclusive).
        valid_end: End timestamp for validation data (inclusive).

    Returns:
        tuple: (train, valid, test) DataFrames.
    """
    train_end_dt = pd.to_datetime(train_end).tz_localize("UTC")
    valid_end_dt = pd.to_datetime(valid_end).tz_localize("UTC")

    train = df[df["timestamp"] <= train_end_dt].copy()
    valid = df[(df["timestamp"] > train_end_dt) & (df["timestamp"] <= valid_end_dt)].copy()
    test = df[df["timestamp"] > valid_end_dt].copy()

    logger.info(
        f"Split data: train={len(train)} ({train['timestamp'].min()} to {train['timestamp'].max()}), "
        f"valid={len(valid)} ({valid['timestamp'].min()} to {valid['timestamp'].max()}), "
        f"test={len(test)} ({test['timestamp'].min()} to {test['timestamp'].max()})"
    )

    return train, valid, test

