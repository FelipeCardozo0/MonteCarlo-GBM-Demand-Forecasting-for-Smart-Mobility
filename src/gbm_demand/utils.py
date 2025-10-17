"""Utility functions for logging, seeding, and time operations."""

import json
import logging
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Set up logging configuration.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR).

    Returns:
        logging.Logger: Configured logger.
    """
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("gbm_demand")


def set_seed(seed: int) -> np.random.Generator:
    """Set random seed for reproducibility using numpy's PCG64 generator.

    Args:
        seed: Random seed.

    Returns:
        np.random.Generator: Random number generator.
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng


def get_git_sha() -> str:
    """Get current git commit SHA.

    Returns:
        str: Git commit SHA or 'unknown' if not in a git repo.
    """
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
        return sha
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def save_run_metadata(
    config: Dict[str, Any],
    metrics: Dict[str, Any],
    output_path: Path,
    start_time: float,
) -> None:
    """Save run metadata including config, metrics, and timing.

    Args:
        config: Configuration dictionary.
        metrics: Metrics dictionary.
        output_path: Path to save metadata JSON.
        start_time: Start time (from time.time()).
    """
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "git_sha": get_git_sha(),
        "config": config,
        "metrics": metrics,
        "runtime_seconds": time.time() - start_time,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)


def ensure_dir(path: Path) -> Path:
    """Ensure directory exists.

    Args:
        path: Directory path.

    Returns:
        Path: Directory path.
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def timestamp_to_str(dt: datetime) -> str:
    """Convert datetime to string.

    Args:
        dt: Datetime object.

    Returns:
        str: ISO format string.
    """
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def str_to_timestamp(s: str) -> datetime:
    """Convert string to datetime.

    Args:
        s: ISO format string.

    Returns:
        datetime: Datetime object.
    """
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")

