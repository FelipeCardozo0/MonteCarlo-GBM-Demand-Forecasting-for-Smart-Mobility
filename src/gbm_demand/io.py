"""Data I/O operations with schema validation."""

import hashlib
import logging
from pathlib import Path
from typing import List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


REQUIRED_COLUMNS = [
    "timestamp",
    "cnt",
    "t1",
    "t2",
    "hum",
    "wind_speed",
    "weather_code",
    "is_holiday",
    "is_weekend",
    "season",
]


EXPECTED_DTYPES = {
    "cnt": "int64",
    "t1": "float64",
    "t2": "float64",
    "hum": "float64",
    "wind_speed": "float64",
    "weather_code": "float64",
    "is_holiday": "float64",
    "is_weekend": "float64",
    "season": "float64",
}


def validate_schema(df: pd.DataFrame, required_columns: Optional[List[str]] = None) -> None:
    """Validate DataFrame schema.

    Args:
        df: DataFrame to validate.
        required_columns: List of required column names. Defaults to REQUIRED_COLUMNS.

    Raises:
        ValueError: If schema validation fails.
    """
    if required_columns is None:
        required_columns = REQUIRED_COLUMNS

    missing = set(required_columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if "timestamp" in df.columns:
        if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
            raise ValueError("Column 'timestamp' must be datetime type")

        if df["timestamp"].dt.tz is None:
            raise ValueError("Column 'timestamp' must be timezone-aware")

        if not df["timestamp"].is_monotonic_increasing:
            raise ValueError("Column 'timestamp' must be monotonically increasing")

    if "cnt" in df.columns:
        if (df["cnt"] < 0).any():
            raise ValueError("Column 'cnt' contains negative values")

    logger.info(f"Schema validation passed for DataFrame with shape {df.shape}")


def compute_checksum(file_path: Path) -> str:
    """Compute SHA256 checksum of file.

    Args:
        file_path: Path to file.

    Returns:
        str: Hexadecimal checksum string.
    """
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def load_raw_data(file_path: Path, validate: bool = True) -> pd.DataFrame:
    """Load raw CSV data from Kaggle.

    Args:
        file_path: Path to CSV file.
        validate: Whether to validate schema.

    Returns:
        pd.DataFrame: Loaded data.
    """
    logger.info(f"Loading raw data from {file_path}")

    if not file_path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")

    df = pd.read_csv(file_path)

    # Parse timestamp and make timezone-aware (assume UTC)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["timestamp"] = df["timestamp"].dt.tz_localize("UTC", ambiguous="infer", nonexistent="shift_forward")

    # Ensure proper dtypes
    for col, dtype in EXPECTED_DTYPES.items():
        if col in df.columns:
            df[col] = df[col].astype(dtype)

    # Sort by timestamp and remove duplicates
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="first")
    df = df.reset_index(drop=True)

    if validate:
        validate_schema(df)

    logger.info(f"Loaded {len(df)} records spanning {df['timestamp'].min()} to {df['timestamp'].max()}")

    return df


def save_interim_data(df: pd.DataFrame, file_path: Path) -> None:
    """Save interim data as parquet.

    Args:
        df: DataFrame to save.
        file_path: Output parquet file path.
    """
    file_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(file_path, index=False, engine="pyarrow")
    logger.info(f"Saved interim data to {file_path} ({len(df)} records)")


def load_interim_data(file_path: Path, validate: bool = True) -> pd.DataFrame:
    """Load interim parquet data.

    Args:
        file_path: Path to parquet file.
        validate: Whether to validate schema.

    Returns:
        pd.DataFrame: Loaded data.
    """
    logger.info(f"Loading interim data from {file_path}")

    if not file_path.exists():
        raise FileNotFoundError(f"Interim data file not found: {file_path}")

    df = pd.read_parquet(file_path, engine="pyarrow")

    if validate:
        validate_schema(df)

    logger.info(f"Loaded {len(df)} records")

    return df


def save_processed_data(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Save processed train/valid/test splits.

    Args:
        train: Training data.
        valid: Validation data.
        test: Test data.
        output_dir: Output directory.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    train.to_parquet(output_dir / "train.parquet", index=False)
    valid.to_parquet(output_dir / "valid.parquet", index=False)
    test.to_parquet(output_dir / "test.parquet", index=False)

    logger.info(
        f"Saved processed data: train={len(train)}, valid={len(valid)}, test={len(test)}"
    )


def load_processed_data(input_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load processed train/valid/test splits.

    Args:
        input_dir: Input directory containing parquet files.

    Returns:
        tuple: (train, valid, test) DataFrames.
    """
    train = pd.read_parquet(input_dir / "train.parquet")
    valid = pd.read_parquet(input_dir / "valid.parquet")
    test = pd.read_parquet(input_dir / "test.parquet")

    logger.info(
        f"Loaded processed data: train={len(train)}, valid={len(valid)}, test={len(test)}"
    )

    return train, valid, test

