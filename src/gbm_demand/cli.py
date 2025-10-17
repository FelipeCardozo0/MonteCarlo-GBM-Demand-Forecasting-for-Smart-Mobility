"""Command-line interface using Typer."""

import logging
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import typer

from gbm_demand import backtest as bt_module
from gbm_demand import baseline as bl_module
from gbm_demand import gbm as gbm_module
from gbm_demand import viz
from gbm_demand.config import Config, get_project_root, load_config
from gbm_demand.features import engineer_features
from gbm_demand.io import (
    load_interim_data,
    load_processed_data,
    load_raw_data,
    save_interim_data,
    save_processed_data,
)
from gbm_demand.preprocess import clean_data, split_data
from gbm_demand.scenarios import apply_scenario
from gbm_demand.utils import ensure_dir, save_run_metadata, set_seed, setup_logging

app = typer.Typer(help="GBM Demand Forecasting CLI")

# Data commands
data_app = typer.Typer(help="Data management commands")
app.add_typer(data_app, name="data")

# Baseline commands
baseline_app = typer.Typer(help="Baseline model commands")
app.add_typer(baseline_app, name="baseline")

# GBM commands
gbm_app = typer.Typer(help="GBM model commands")
app.add_typer(gbm_app, name="gbm")

# Forecast commands
forecast_app = typer.Typer(help="Forecasting commands")
app.add_typer(forecast_app, name="forecast")

# Backtest commands
backtest_app = typer.Typer(help="Backtesting commands")
app.add_typer(backtest_app, name="backtest")

# Scenario commands
scenario_app = typer.Typer(help="Scenario analysis commands")
app.add_typer(scenario_app, name="scenarios")

logger = setup_logging()


@data_app.command("pull")
def pull_data(
    output_dir: str = typer.Option("data/raw", help="Output directory"),
):
    """Download data from Kaggle."""
    logger.info("Pulling data from Kaggle")

    output_path = Path(output_dir)
    ensure_dir(output_path)

    try:
        # Download using kaggle CLI
        subprocess.run(
            [
                "kaggle",
                "datasets",
                "download",
                "-d",
                "hmavrodiev/london-bike-sharing-dataset",
                "-p",
                str(output_path),
                "--unzip",
            ],
            check=True,
        )
        logger.info(f"Data downloaded to {output_path}")
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to download data: {e}")
        raise typer.Exit(code=1)


@data_app.command("prepare")
def prepare_data(
    config_path: str = typer.Option("configs/default.yaml", help="Config file path"),
):
    """Prepare and split data."""
    start_time = time.time()
    logger.info("Preparing data")

    cfg = load_config(config_path)

    # Load raw data
    raw_path = Path(cfg.paths.raw) / "london_merged.csv"
    df = load_raw_data(raw_path)

    # Clean
    df = clean_data(df)

    # Engineer features
    df = engineer_features(
        df,
        fourier_config=cfg.baseline.seasonal_fourier,
        weather_terms=cfg.baseline.weather_terms,
    )

    # Save interim
    interim_path = Path(cfg.paths.interim) / "clean.parquet"
    save_interim_data(df, interim_path)

    # Split
    train, valid, test = split_data(df, cfg.split.train_end, cfg.split.valid_end)

    # Save processed
    processed_dir = Path(cfg.paths.processed)
    save_processed_data(train, valid, test, processed_dir)

    logger.info(f"Data preparation complete in {time.time() - start_time:.2f}s")


@baseline_app.command("fit")
def fit_baseline_cmd(
    config_path: str = typer.Option("configs/default.yaml", help="Config file path"),
):
    """Fit baseline model."""
    start_time = time.time()
    logger.info("Fitting baseline model")

    cfg = load_config(config_path)

    # Load processed data
    processed_dir = Path(cfg.paths.processed)
    train, valid, test = load_processed_data(processed_dir)

    # Fit model
    model = bl_module.fit_baseline(train, cfg)

    # Save model
    model_path = Path(cfg.paths.reports) / "baseline_model.pkl"
    model.save(model_path)

    # Compute and save predictions
    train_pred = bl_module.predict_baseline(model, train)
    valid_pred = bl_module.predict_baseline(model, valid)
    test_pred = bl_module.predict_baseline(model, test)

    predictions = pd.DataFrame({
        "timestamp": pd.concat([train["timestamp"], valid["timestamp"], test["timestamp"]]),
        "actual": pd.concat([train["cnt"], valid["cnt"], test["cnt"]]),
        "baseline_pred": pd.concat([train_pred, valid_pred, test_pred]),
    })

    pred_path = Path(cfg.paths.processed) / "baseline_predictions.parquet"
    predictions.to_parquet(pred_path, index=False)

    logger.info(f"Baseline model fitted and saved in {time.time() - start_time:.2f}s")


@gbm_app.command("calibrate")
def calibrate_gbm_cmd(
    config_path: str = typer.Option("configs/default.yaml", help="Config file path"),
):
    """Calibrate GBM model."""
    start_time = time.time()
    logger.info("Calibrating GBM model")

    cfg = load_config(config_path)

    # Load data and predictions
    processed_dir = Path(cfg.paths.processed)
    train, _, _ = load_processed_data(processed_dir)

    pred_path = Path(cfg.paths.processed) / "baseline_predictions.parquet"
    predictions = pd.read_parquet(pred_path)

    # Get train predictions
    train_timestamps = train["timestamp"].values
    train_pred = predictions[predictions["timestamp"].isin(train_timestamps)]["baseline_pred"].values
    train_actual = train["cnt"].values

    # Compute residuals
    residuals = bl_module.compute_residuals(
        pd.Series(train_actual),
        pd.Series(train_pred),
    )

    # Calibrate GBM
    hour_index = train["hour"] if "hour" in train.columns else None
    model = gbm_module.calibrate_gbm(
        residuals,
        hour_index=hour_index,
        by_hour=cfg.gbm.regime_by_hour,
        shrinkage_lambda=cfg.gbm.shrinkage_lambda,
    )

    # Save model
    model_path = Path(cfg.paths.reports) / "gbm_model.pkl"
    model.save(model_path)

    # Save parameters table
    params_data = []
    if model.global_params:
        params_data.append({
            "regime": "global",
            "mu": model.global_params.mu,
            "sigma": model.global_params.sigma,
            "n_samples": model.global_params.n_samples,
        })

    for regime_key, params in model.params_map.items():
        params_data.append({
            "regime": regime_key,
            "mu": params.mu,
            "sigma": params.sigma,
            "n_samples": params.n_samples,
        })

    params_df = pd.DataFrame(params_data)
    params_path = Path(cfg.paths.reports) / "gbm_params.csv"
    params_df.to_csv(params_path, index=False)

    # Generate diagnostic plots
    log_residuals = np.log(residuals)
    log_returns = log_residuals.diff().dropna()

    figures_dir = Path(cfg.paths.reports) / "figures"
    ensure_dir(figures_dir)

    viz.qq_plot(
        log_returns.values,
        title="Q-Q Plot: Log-Returns vs Normal",
        output_path=figures_dir / "qq_log_returns.png",
        dpi=cfg.plots.dpi,
    )

    viz.acf_plot(
        log_returns.values,
        lags=40,
        title="Autocorrelation Function: Log-Returns",
        output_path=figures_dir / "acf_log_returns.png",
        dpi=cfg.plots.dpi,
    )

    logger.info(f"GBM model calibrated and saved in {time.time() - start_time:.2f}s")


@forecast_app.command("run")
def run_forecast(
    horizon: int = typer.Option(168, help="Forecast horizon in hours"),
    config_path: str = typer.Option("configs/default.yaml", help="Config file path"),
    scenario: str = typer.Option("base", help="Scenario name"),
):
    """Run forecast for specified horizon."""
    start_time = time.time()
    logger.info(f"Running forecast for horizon={horizon}h, scenario={scenario}")

    cfg = load_config(config_path)
    rng = set_seed(cfg.gbm.seed)

    # Load models
    baseline_model = bl_module.BaselineModel.load(Path(cfg.paths.reports) / "baseline_model.pkl")
    gbm_model = gbm_module.GBMModel.load(Path(cfg.paths.reports) / "gbm_model.pkl")

    # Load data
    processed_dir = Path(cfg.paths.processed)
    train, valid, test = load_processed_data(processed_dir)

    # Use test data for forecast
    forecast_origin = test["timestamp"].min()
    future = test[test["timestamp"] < forecast_origin + pd.Timedelta(hours=horizon)].copy()

    if len(future) < horizon:
        logger.warning(f"Only {len(future)} hours available, adjusting horizon")
        horizon = len(future)

    # Apply scenario
    if scenario != "base":
        future = apply_scenario(future, scenario)

    # Baseline predictions
    baseline_pred = baseline_model.predict(future)

    # Initial residual factor (last from train)
    pred_path = Path(cfg.paths.processed) / "baseline_predictions.parquet"
    predictions = pd.read_parquet(pred_path)
    train_timestamps = train["timestamp"].values
    train_pred = predictions[predictions["timestamp"].isin(train_timestamps)]["baseline_pred"].values
    train_actual = train["cnt"].values
    train_residuals = bl_module.compute_residuals(pd.Series(train_actual), pd.Series(train_pred))
    R0 = train_residuals.iloc[-1]

    # Simulate paths
    hour_sequence = future["hour"].values if "hour" in future.columns else None
    paths_R = gbm_module.simulate_paths(
        gbm_model,
        R0=R0,
        horizon=horizon,
        n_paths=cfg.gbm.n_paths,
        hour_sequence=hour_sequence,
        seed=cfg.gbm.seed,
        antithetic=cfg.gbm.antithetic,
    )

    # Recompose
    paths_y = gbm_module.recompose(baseline_pred, paths_R[:, 1:])

    # Save paths (quantiles only to save space)
    quantiles_array = gbm_module.quantiles(paths_y, cfg.plots.quantiles)
    quantiles_df = pd.DataFrame(
        quantiles_array.T,
        columns=[f"q{int(q*100)}" for q in cfg.plots.quantiles],
    )
    quantiles_df["timestamp"] = future["timestamp"].values
    quantiles_df["actual"] = future["cnt"].values

    output_path = Path(cfg.paths.reports) / f"forecast_h{horizon}_{scenario}.parquet"
    quantiles_df.to_parquet(output_path, index=False)

    # Generate fan chart
    figures_dir = Path(cfg.paths.reports) / "figures"
    viz.fan_chart(
        timestamps=future["timestamp"],
        y_true=future["cnt"].values,
        paths=paths_y,
        quantiles=cfg.plots.quantiles,
        title=f"Demand Forecast (h={horizon}, scenario={scenario})",
        output_path=figures_dir / f"fan_chart_h{horizon}_{scenario}.png",
        dpi=cfg.plots.dpi,
        figsize=(cfg.plots.width, cfg.plots.height),
    )

    # Generate exceedance heatmap
    thresholds = np.quantile(future["cnt"], [0.5, 0.75, 0.9, 0.95])
    viz.exceedance_heatmap(
        timestamps=future["timestamp"],
        paths=paths_y,
        thresholds=thresholds,
        title=f"Exceedance Probability (h={horizon}, scenario={scenario})",
        output_path=figures_dir / f"exceedance_heatmap_h{horizon}_{scenario}.png",
        dpi=cfg.plots.dpi,
        figsize=(cfg.plots.width, cfg.plots.height),
    )

    logger.info(f"Forecast complete in {time.time() - start_time:.2f}s")


@backtest_app.command("run")
def run_backtest(
    hmax: int = typer.Option(168, help="Maximum forecast horizon"),
    step: int = typer.Option(24, help="Step size in hours"),
    max_origins: Optional[int] = typer.Option(None, help="Max number of origins (for testing)"),
    config_path: str = typer.Option("configs/default.yaml", help="Config file path"),
):
    """Run walk-forward backtest."""
    start_time = time.time()
    logger.info(f"Running backtest: hmax={hmax}h, step={step}h")

    cfg = load_config(config_path)

    # Load full dataset
    interim_path = Path(cfg.paths.interim) / "clean.parquet"
    df = load_interim_data(interim_path)

    # Run backtest
    results_df = bt_module.backtest(
        df,
        cfg,
        horizon=hmax,
        step_hours=step,
        initial_train_days=cfg.backtest.initial_train_days,
        max_origins=max_origins,
    )

    # Save results
    reports_dir = Path(cfg.paths.reports)
    bt_module.save_backtest_results(results_df, reports_dir, hmax)

    logger.info(f"Backtest complete in {time.time() - start_time:.2f}s")


@backtest_app.command("report")
def report_backtest(
    config_path: str = typer.Option("configs/default.yaml", help="Config file path"),
):
    """Generate backtest report and visualizations."""
    logger.info("Generating backtest report")

    cfg = load_config(config_path)
    reports_dir = Path(cfg.paths.reports)
    figures_dir = reports_dir / "figures"

    # Load results for all horizons
    for horizon in cfg.split.horizon_hours:
        try:
            results_df = bt_module.load_backtest_results(reports_dir, horizon)

            # Aggregate metrics
            aggregated = bt_module.aggregate_backtest_results(results_df)

            # Save aggregated metrics
            agg_df = pd.DataFrame([aggregated])
            agg_df.to_csv(reports_dir / f"backtest_aggregated_h{horizon}.csv", index=False)

            # Generate plots
            viz.coverage_by_horizon(
                results_df,
                coverage_levels=cfg.metrics.coverage_levels,
                title=f"Coverage by Horizon (h={horizon})",
                output_path=figures_dir / f"coverage_by_horizon_h{horizon}.png",
                dpi=cfg.plots.dpi,
                figsize=(cfg.plots.width, cfg.plots.height),
            )

            viz.metrics_by_horizon(
                results_df,
                metrics=["pinball_50", "crps"],
                title=f"Metrics by Horizon (h={horizon})",
                output_path=figures_dir / f"metrics_by_horizon_h{horizon}.png",
                dpi=cfg.plots.dpi,
                figsize=(cfg.plots.width, cfg.plots.height),
            )

            logger.info(f"Report generated for horizon={horizon}h")

        except FileNotFoundError:
            logger.warning(f"No backtest results found for horizon={horizon}h")

    logger.info("Backtest report generation complete")


@scenario_app.command("run")
def run_scenario(
    scenario: str = typer.Argument(..., help="Scenario name"),
    horizon: int = typer.Option(168, help="Forecast horizon"),
    config_path: str = typer.Option("configs/default.yaml", help="Config file path"),
):
    """Run forecast for a specific scenario."""
    logger.info(f"Running scenario: {scenario}")

    # Delegate to forecast run
    run_forecast(horizon=horizon, config_path=config_path, scenario=scenario)


if __name__ == "__main__":
    app()

