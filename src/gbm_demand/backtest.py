"""Walk-forward backtesting framework."""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from gbm_demand.baseline import BaselineModel, compute_residuals, fit_baseline
from gbm_demand.config import Config
from gbm_demand.gbm import GBMModel, calibrate_gbm, recompose, simulate_paths
from gbm_demand.metrics import evaluate_forecast

logger = logging.getLogger(__name__)


def backtest(
    df: pd.DataFrame,
    cfg: Config,
    horizon: int,
    step_hours: int = 24,
    initial_train_days: int = 365,
    max_origins: Optional[int] = None,
) -> pd.DataFrame:
    """Walk-forward backtesting.

    Args:
        df: Full dataset with features and target.
        cfg: Configuration object.
        horizon: Forecast horizon in hours.
        step_hours: Step size between forecast origins.
        initial_train_days: Initial training window in days.
        max_origins: Maximum number of forecast origins (for testing).

    Returns:
        pd.DataFrame: Backtest results with metrics per origin.
    """
    logger.info(
        f"Starting backtest: horizon={horizon}h, step={step_hours}h, "
        f"initial_train={initial_train_days}d"
    )

    # Determine forecast origins
    min_timestamp = df["timestamp"].min()
    max_timestamp = df["timestamp"].max()

    first_origin = min_timestamp + pd.Timedelta(days=initial_train_days)
    last_origin = max_timestamp - pd.Timedelta(hours=horizon)

    origins = pd.date_range(start=first_origin, end=last_origin, freq=f"{step_hours}H")

    if max_origins is not None:
        origins = origins[:max_origins]

    logger.info(f"Backtesting over {len(origins)} forecast origins")

    results = []

    for origin in tqdm(origins, desc="Backtesting"):
        try:
            # Split data
            train = df[df["timestamp"] < origin].copy()
            future = df[
                (df["timestamp"] >= origin) & (df["timestamp"] < origin + pd.Timedelta(hours=horizon))
            ].copy()

            if len(train) < 24 * 30:  # Require at least 30 days
                logger.warning(f"Insufficient training data for origin {origin}, skipping")
                continue

            if len(future) < horizon:
                logger.warning(f"Insufficient future data for origin {origin}, skipping")
                continue

            # Fit baseline
            baseline_model = fit_baseline(train, cfg)
            train_pred = baseline_model.predict(train)
            future_pred = baseline_model.predict(future)

            # Compute residuals
            train_residuals = compute_residuals(train["cnt"], pd.Series(train_pred))

            # Calibrate GBM
            hour_index = train["hour"] if "hour" in train.columns else None
            gbm_model = calibrate_gbm(
                train_residuals,
                hour_index=hour_index,
                by_hour=cfg.gbm.regime_by_hour,
                shrinkage_lambda=cfg.gbm.shrinkage_lambda,
            )

            # Simulate paths
            R0 = train_residuals.iloc[-1]
            hour_sequence = future["hour"].values if "hour" in future.columns else None

            paths_R = simulate_paths(
                gbm_model,
                R0=R0,
                horizon=horizon,
                n_paths=cfg.gbm.n_paths,
                hour_sequence=hour_sequence,
                seed=cfg.gbm.seed + int(origin.timestamp()),  # Vary seed by origin
                antithetic=cfg.gbm.antithetic,
            )

            # Recompose demand
            paths_y = recompose(future_pred, paths_R[:, 1:])  # Exclude t=0

            # Evaluate
            y_true = future["cnt"].values
            metrics = evaluate_forecast(
                y_true,
                paths_y,
                quantile_levels=cfg.metrics.pinball_quantiles,
                coverage_levels=cfg.metrics.coverage_levels,
            )

            # Add metadata
            metrics["origin"] = origin
            metrics["horizon"] = horizon
            metrics["n_train"] = len(train)

            results.append(metrics)

        except Exception as e:
            logger.error(f"Error at origin {origin}: {e}", exc_info=True)
            continue

    results_df = pd.DataFrame(results)

    logger.info(f"Backtest complete: {len(results_df)} valid forecasts")

    return results_df


def aggregate_backtest_results(results_df: pd.DataFrame) -> Dict[str, float]:
    """Aggregate backtest results across forecast origins.

    Args:
        results_df: Backtest results DataFrame.

    Returns:
        Dict[str, float]: Aggregated metrics.
    """
    numeric_cols = results_df.select_dtypes(include=[np.number]).columns
    metric_cols = [c for c in numeric_cols if c not in ["origin", "horizon", "n_train"]]

    aggregated = {}
    for col in metric_cols:
        aggregated[f"{col}_mean"] = results_df[col].mean()
        aggregated[f"{col}_median"] = results_df[col].median()
        aggregated[f"{col}_std"] = results_df[col].std()

    return aggregated


def save_backtest_results(
    results_df: pd.DataFrame,
    output_dir: Path,
    horizon: int,
) -> None:
    """Save backtest results to CSV.

    Args:
        results_df: Backtest results.
        output_dir: Output directory.
        horizon: Forecast horizon.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"backtest_h{horizon}.csv"

    results_df.to_csv(output_path, index=False)

    logger.info(f"Backtest results saved to {output_path}")


def load_backtest_results(input_dir: Path, horizon: int) -> pd.DataFrame:
    """Load backtest results from CSV.

    Args:
        input_dir: Input directory.
        horizon: Forecast horizon.

    Returns:
        pd.DataFrame: Backtest results.
    """
    input_path = input_dir / f"backtest_h{horizon}.csv"

    if not input_path.exists():
        raise FileNotFoundError(f"Backtest results not found: {input_path}")

    results_df = pd.read_csv(input_path)
    results_df["origin"] = pd.to_datetime(results_df["origin"])

    logger.info(f"Loaded backtest results from {input_path}")

    return results_df

