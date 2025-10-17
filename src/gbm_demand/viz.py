"""Visualization functions using matplotlib."""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

logger = logging.getLogger(__name__)


def fan_chart(
    timestamps: pd.DatetimeIndex,
    y_true: Optional[np.ndarray],
    paths: np.ndarray,
    quantiles: List[float] = [0.1, 0.25, 0.5, 0.75, 0.9],
    title: str = "Demand Forecast Fan Chart",
    output_path: Optional[Path] = None,
    dpi: int = 300,
    figsize: tuple = (12, 6),
) -> None:
    """Create fan chart visualization.

    Args:
        timestamps: Time index for forecast.
        y_true: True values (optional).
        paths: Forecast paths of shape (n_paths, horizon).
        quantiles: Quantile levels to plot.
        title: Plot title.
        output_path: Path to save figure. If None, display only.
        dpi: Figure DPI.
        figsize: Figure size.
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Compute quantiles
    q_values = np.quantile(paths, quantiles, axis=0)

    # Plot fan
    colors = plt.cm.Blues(np.linspace(0.3, 0.8, len(quantiles) // 2))

    for i in range(len(quantiles) // 2):
        lower_idx = i
        upper_idx = len(quantiles) - 1 - i

        ax.fill_between(
            timestamps,
            q_values[lower_idx],
            q_values[upper_idx],
            alpha=0.3,
            color=colors[i],
            label=f"{int(quantiles[lower_idx]*100)}-{int(quantiles[upper_idx]*100)}%",
        )

    # Plot median
    median_idx = len(quantiles) // 2
    ax.plot(timestamps, q_values[median_idx], color="darkblue", linewidth=2, label="Median")

    # Plot actuals
    if y_true is not None:
        ax.plot(timestamps, y_true, color="red", linewidth=1.5, label="Actual", marker="o", markersize=2)

    ax.set_xlabel("Time")
    ax.set_ylabel("Demand (cnt)")
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
        logger.info(f"Fan chart saved to {output_path}")

    plt.close()


def exceedance_heatmap(
    timestamps: pd.DatetimeIndex,
    paths: np.ndarray,
    thresholds: List[float],
    title: str = "Exceedance Probability Heatmap",
    output_path: Optional[Path] = None,
    dpi: int = 300,
    figsize: tuple = (12, 6),
) -> None:
    """Create exceedance probability heatmap.

    Args:
        timestamps: Time index.
        paths: Forecast paths of shape (n_paths, horizon).
        thresholds: List of demand thresholds.
        title: Plot title.
        output_path: Output file path.
        dpi: Figure DPI.
        figsize: Figure size.
    """
    # Compute exceedance probabilities
    n_thresholds = len(thresholds)
    n_times = len(timestamps)

    probs = np.zeros((n_thresholds, n_times))

    for i, threshold in enumerate(thresholds):
        probs[i, :] = np.mean(paths >= threshold, axis=0)

    # Create heatmap
    fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(probs, aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=1)

    # Set ticks
    ax.set_yticks(range(n_thresholds))
    ax.set_yticklabels([f"{int(t)}" for t in thresholds])
    ax.set_ylabel("Demand Threshold")

    # Time ticks (show every N hours)
    n_ticks = min(10, n_times)
    tick_indices = np.linspace(0, n_times - 1, n_ticks, dtype=int)
    ax.set_xticks(tick_indices)
    ax.set_xticklabels([timestamps[i].strftime("%m-%d %H:%M") for i in tick_indices], rotation=45)
    ax.set_xlabel("Time")

    ax.set_title(title)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("P(Demand ≥ Threshold)")

    plt.tight_layout()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
        logger.info(f"Heatmap saved to {output_path}")

    plt.close()


def coverage_by_horizon(
    results_df: pd.DataFrame,
    coverage_levels: List[float] = [0.8, 0.95],
    title: str = "Coverage by Forecast Horizon",
    output_path: Optional[Path] = None,
    dpi: int = 300,
    figsize: tuple = (12, 6),
) -> None:
    """Plot coverage vs horizon.

    Args:
        results_df: DataFrame with 'horizon' column and coverage columns.
        coverage_levels: Nominal coverage levels.
        title: Plot title.
        output_path: Output file path.
        dpi: Figure DPI.
        figsize: Figure size.
    """
    fig, ax = plt.subplots(figsize=figsize)

    for level in coverage_levels:
        col_name = f"coverage_{int(level*100)}"
        if col_name in results_df.columns:
            ax.plot(
                results_df["horizon"],
                results_df[col_name],
                marker="o",
                label=f"{int(level*100)}% PI",
            )
            # Plot nominal level
            ax.axhline(level, linestyle="--", alpha=0.5, label=f"Nominal {int(level*100)}%")

    ax.set_xlabel("Forecast Horizon (hours)")
    ax.set_ylabel("Empirical Coverage")
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    plt.tight_layout()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
        logger.info(f"Coverage plot saved to {output_path}")

    plt.close()


def metrics_by_horizon(
    results_df: pd.DataFrame,
    metrics: List[str] = ["pinball_50", "crps"],
    title: str = "Metrics by Forecast Horizon",
    output_path: Optional[Path] = None,
    dpi: int = 300,
    figsize: tuple = (12, 6),
) -> None:
    """Plot metrics vs horizon.

    Args:
        results_df: DataFrame with 'horizon' column and metric columns.
        metrics: List of metric column names.
        title: Plot title.
        output_path: Output file path.
        dpi: Figure DPI.
        figsize: Figure size.
    """
    fig, axes = plt.subplots(1, len(metrics), figsize=figsize)

    if len(metrics) == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        if metric in results_df.columns:
            ax.plot(results_df["horizon"], results_df[metric], marker="o", color="steelblue")
            ax.set_xlabel("Forecast Horizon (hours)")
            ax.set_ylabel(metric.replace("_", " ").title())
            ax.set_title(metric.replace("_", " ").title())
            ax.grid(True, alpha=0.3)

    plt.suptitle(title, y=1.02)
    plt.tight_layout()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
        logger.info(f"Metrics plot saved to {output_path}")

    plt.close()


def qq_plot(
    data: np.ndarray,
    title: str = "Q-Q Plot: Log-Returns vs Normal",
    output_path: Optional[Path] = None,
    dpi: int = 300,
    figsize: tuple = (8, 8),
) -> None:
    """Create Q-Q plot for normality check.

    Args:
        data: Data array.
        title: Plot title.
        output_path: Output file path.
        dpi: Figure DPI.
        figsize: Figure size.
    """
    from scipy import stats

    fig, ax = plt.subplots(figsize=figsize)

    stats.probplot(data, dist="norm", plot=ax)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
        logger.info(f"Q-Q plot saved to {output_path}")

    plt.close()


def acf_plot(
    data: np.ndarray,
    lags: int = 40,
    title: str = "Autocorrelation Function",
    output_path: Optional[Path] = None,
    dpi: int = 300,
    figsize: tuple = (12, 6),
) -> None:
    """Create ACF plot.

    Args:
        data: Data array.
        lags: Number of lags.
        title: Plot title.
        output_path: Output file path.
        dpi: Figure DPI.
        figsize: Figure size.
    """
    from statsmodels.graphics.tsaplots import plot_acf

    fig, ax = plt.subplots(figsize=figsize)

    plot_acf(data, lags=lags, ax=ax, alpha=0.05)
    ax.set_title(title)
    ax.set_xlabel("Lag")
    ax.set_ylabel("Autocorrelation")

    plt.tight_layout()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
        logger.info(f"ACF plot saved to {output_path}")

    plt.close()


def scenario_comparison_panel(
    scenario_results: Dict[str, np.ndarray],
    quantiles: List[float] = [0.5, 0.95],
    title: str = "Scenario Comparison",
    output_path: Optional[Path] = None,
    dpi: int = 300,
    figsize: tuple = (14, 8),
) -> None:
    """Create panel comparison of scenarios.

    Args:
        scenario_results: Dictionary mapping scenario names to path arrays.
        quantiles: Quantiles to compare.
        title: Plot title.
        output_path: Output file path.
        dpi: Figure DPI.
        figsize: Figure size.
    """
    n_scenarios = len(scenario_results)
    fig, axes = plt.subplots(1, n_scenarios, figsize=figsize, sharey=True)

    if n_scenarios == 1:
        axes = [axes]

    for ax, (scenario_name, paths) in zip(axes, scenario_results.items()):
        # Compute quantiles
        q_values = np.quantile(paths, quantiles, axis=0)

        # Plot
        time_steps = np.arange(paths.shape[1])

        for i, q in enumerate(quantiles):
            ax.plot(time_steps, q_values[i], label=f"Q{int(q*100)}", linewidth=2)

        ax.set_title(scenario_name.replace("_", " ").title())
        ax.set_xlabel("Forecast Horizon (hours)")
        if ax == axes[0]:
            ax.set_ylabel("Demand (cnt)")
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)

    plt.suptitle(title, y=1.02)
    plt.tight_layout()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
        logger.info(f"Scenario comparison saved to {output_path}")

    plt.close()

