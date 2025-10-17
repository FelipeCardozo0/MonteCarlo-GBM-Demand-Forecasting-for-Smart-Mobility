"""GBM calibration and Monte Carlo simulation.

Mathematical Background:
-----------------------
We model multiplicative residuals R_t = y_t / ŷ_t as following a Geometric Brownian Motion:

    dR_t = μ R_t dt + σ R_t dW_t

Discretized using Euler-Maruyama scheme with hourly time steps (dt=1):

    R_{t+1} = R_t * exp((μ - 0.5σ²)dt + σ√dt Z_t),  Z_t ~ N(0,1)

Parameters μ (drift) and σ (volatility) are estimated from log-returns:
    g_t = ln(R_t) - ln(R_{t-1})

Using discrete approximation:
    μ ≈ E[g_t]
    σ² ≈ Var[g_t]

Regime-specific estimation:
We optionally estimate (μ, σ) separately for each hour-of-day and weekend/weekday,
with shrinkage toward global estimates to prevent overfitting in low-data regimes.
"""

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass
class GBMParams:
    """GBM parameters for a regime."""

    mu: float  # Drift parameter
    sigma: float  # Volatility parameter
    n_samples: int  # Number of samples used for estimation
    regime_key: Optional[str] = None  # Regime identifier


class GBMModel:
    """GBM model for multiplicative residuals with regime-specific parameters."""

    def __init__(
        self,
        by_hour: bool = True,
        shrinkage_lambda: float = 0.1,
        dt: float = 1.0,
    ):
        """Initialize GBM model.

        Args:
            by_hour: Whether to estimate parameters by hour-of-day.
            shrinkage_lambda: Shrinkage factor for regime parameters toward global (0=no shrinkage, 1=full).
            dt: Time step in hours.
        """
        self.by_hour = by_hour
        self.shrinkage_lambda = shrinkage_lambda
        self.dt = dt
        self.params_map: Dict[str, GBMParams] = {}
        self.global_params: Optional[GBMParams] = None

    def calibrate(self, residuals: pd.Series, hour_index: Optional[pd.Series] = None) -> "GBMModel":
        """Calibrate GBM parameters from residual factors.

        Args:
            residuals: Residual factors R_t = y_t / ŷ_t.
            hour_index: Hour-of-day index (0-23) for regime estimation.

        Returns:
            self: Calibrated model.
        """
        # Compute log-returns
        log_residuals = np.log(residuals)
        log_returns = log_residuals.diff().dropna()

        logger.info(f"Calibrating GBM on {len(log_returns)} log-returns")

        # Global parameters (MLE estimates)
        mu_global = log_returns.mean()
        sigma_global = log_returns.std()
        self.global_params = GBMParams(
            mu=mu_global,
            sigma=sigma_global,
            n_samples=len(log_returns),
            regime_key="global",
        )

        logger.info(f"Global parameters: μ={mu_global:.6f}, σ={sigma_global:.6f}")

        # Regime-specific parameters
        if self.by_hour and hour_index is not None:
            hour_index_aligned = hour_index.iloc[1:].reset_index(drop=True)  # Align with log_returns
            log_returns_df = pd.DataFrame({
                "log_return": log_returns.values,
                "hour": hour_index_aligned.values,
            })

            for hour in range(24):
                hour_returns = log_returns_df[log_returns_df["hour"] == hour]["log_return"]

                if len(hour_returns) >= 10:  # Minimum sample size
                    mu_hour = hour_returns.mean()
                    sigma_hour = hour_returns.std()

                    # Shrinkage toward global estimates (James-Stein style)
                    mu_shrunk = (1 - self.shrinkage_lambda) * mu_hour + self.shrinkage_lambda * mu_global
                    sigma_shrunk = (1 - self.shrinkage_lambda) * sigma_hour + self.shrinkage_lambda * sigma_global

                    self.params_map[f"hour_{hour}"] = GBMParams(
                        mu=mu_shrunk,
                        sigma=sigma_shrunk,
                        n_samples=len(hour_returns),
                        regime_key=f"hour_{hour}",
                    )
                else:
                    # Use global parameters for hours with insufficient data
                    self.params_map[f"hour_{hour}"] = self.global_params

            logger.info(f"Calibrated {len(self.params_map)} hour-specific regimes")

        # Diagnostics
        self._log_diagnostics(log_returns)

        return self

    def _log_diagnostics(self, log_returns: pd.Series) -> None:
        """Log diagnostic statistics for model validation.

        Args:
            log_returns: Log-return series.
        """
        # Normality test (Shapiro-Wilk on sample if large)
        if len(log_returns) > 5000:
            sample_returns = log_returns.sample(5000, random_state=42)
        else:
            sample_returns = log_returns

        _, p_value = stats.shapiro(sample_returns)
        logger.info(f"Normality test (Shapiro-Wilk): p-value={p_value:.4f}")

        # Autocorrelation at lag 1
        acf_1 = log_returns.autocorr(lag=1)
        logger.info(f"Autocorrelation at lag 1: {acf_1:.4f}")

        # Summary statistics
        logger.info(
            f"Log-returns summary: mean={log_returns.mean():.6f}, "
            f"std={log_returns.std():.6f}, skew={log_returns.skew():.4f}, "
            f"kurtosis={log_returns.kurtosis():.4f}"
        )

    def get_params(self, hour: Optional[int] = None) -> GBMParams:
        """Get parameters for a specific regime.

        Args:
            hour: Hour-of-day (0-23). If None, returns global parameters.

        Returns:
            GBMParams: GBM parameters.
        """
        if hour is not None and self.by_hour:
            key = f"hour_{hour}"
            return self.params_map.get(key, self.global_params)
        else:
            return self.global_params

    def simulate_paths(
        self,
        R0: float,
        horizon: int,
        n_paths: int,
        hour_sequence: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
        antithetic: bool = True,
    ) -> np.ndarray:
        """Simulate GBM paths using Euler-Maruyama discretization.

        Args:
            R0: Initial residual factor.
            horizon: Forecast horizon in time steps.
            n_paths: Number of simulation paths.
            hour_sequence: Array of hours (0-23) for each time step. If None, use global params.
            rng: Random number generator. If None, use default.
            antithetic: Whether to use antithetic variance reduction.

        Returns:
            np.ndarray: Simulated paths of shape (n_paths, horizon+1) including initial value.
        """
        if rng is None:
            rng = np.random.default_rng()

        # Initialize paths
        paths = np.zeros((n_paths, horizon + 1))
        paths[:, 0] = R0

        # Determine effective number of base paths
        if antithetic:
            n_base = n_paths // 2
        else:
            n_base = n_paths

        for t in range(horizon):
            # Get parameters for this time step
            if hour_sequence is not None:
                hour = hour_sequence[t]
                params = self.get_params(hour)
            else:
                params = self.global_params

            # Generate standard normal random variables
            Z = rng.standard_normal(n_base)

            if antithetic:
                Z_full = np.concatenate([Z, -Z])
            else:
                Z_full = Z

            # Euler-Maruyama update
            drift_term = (params.mu - 0.5 * params.sigma**2) * self.dt
            diffusion_term = params.sigma * np.sqrt(self.dt) * Z_full

            paths[:, t + 1] = paths[:, t] * np.exp(drift_term + diffusion_term)

        return paths

    def save(self, path: Path) -> None:
        """Save model to disk.

        Args:
            path: Output file path.
        """
        path.parent.mkdir(parents=True, exist_ok=True)

        model_dict = {
            "by_hour": self.by_hour,
            "shrinkage_lambda": self.shrinkage_lambda,
            "dt": self.dt,
            "params_map": self.params_map,
            "global_params": self.global_params,
        }

        with open(path, "wb") as f:
            pickle.dump(model_dict, f)

        logger.info(f"GBM model saved to {path}")

    @classmethod
    def load(cls, path: Path) -> "GBMModel":
        """Load model from disk.

        Args:
            path: Model file path.

        Returns:
            GBMModel: Loaded model.
        """
        with open(path, "rb") as f:
            model_dict = pickle.load(f)

        model = cls(
            by_hour=model_dict["by_hour"],
            shrinkage_lambda=model_dict["shrinkage_lambda"],
            dt=model_dict["dt"],
        )
        model.params_map = model_dict["params_map"]
        model.global_params = model_dict["global_params"]

        logger.info(f"GBM model loaded from {path}")

        return model


def calibrate_gbm(
    residuals: pd.Series,
    hour_index: Optional[pd.Series] = None,
    by_hour: bool = True,
    shrinkage_lambda: float = 0.1,
) -> GBMModel:
    """Calibrate GBM model from residuals.

    Args:
        residuals: Residual factors.
        hour_index: Hour-of-day index for regime estimation.
        by_hour: Whether to estimate by hour.
        shrinkage_lambda: Shrinkage parameter.

    Returns:
        GBMModel: Calibrated model.
    """
    model = GBMModel(by_hour=by_hour, shrinkage_lambda=shrinkage_lambda)
    model.calibrate(residuals, hour_index)
    return model


def simulate_paths(
    model: GBMModel,
    R0: float,
    horizon: int,
    n_paths: int,
    hour_sequence: Optional[np.ndarray] = None,
    seed: int = 42,
    antithetic: bool = True,
) -> np.ndarray:
    """Simulate GBM paths.

    Args:
        model: Calibrated GBM model.
        R0: Initial residual factor.
        horizon: Forecast horizon.
        n_paths: Number of paths.
        hour_sequence: Hour sequence for regime switching.
        seed: Random seed.
        antithetic: Use antithetic sampling.

    Returns:
        np.ndarray: Simulated paths.
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    paths = model.simulate_paths(R0, horizon, n_paths, hour_sequence, rng, antithetic)
    return paths


def recompose(baseline: np.ndarray, residual_paths: np.ndarray) -> np.ndarray:
    """Recompose demand from baseline and residual paths.

    Args:
        baseline: Baseline predictions of shape (horizon+1,) or (horizon,).
        residual_paths: Residual paths of shape (n_paths, horizon+1).

    Returns:
        np.ndarray: Demand paths of shape (n_paths, horizon+1) or (n_paths, horizon).
    """
    # Ensure baseline has correct shape
    if baseline.ndim == 1:
        if len(baseline) == residual_paths.shape[1] - 1:
            # Prepend with first value for t=0
            baseline = np.concatenate([[baseline[0]], baseline])
        baseline = baseline.reshape(1, -1)

    demand_paths = baseline * residual_paths

    return demand_paths


def quantiles(paths: np.ndarray, qs: list[float]) -> np.ndarray:
    """Compute quantiles along path dimension.

    Args:
        paths: Array of shape (n_paths, horizon+1).
        qs: List of quantile levels.

    Returns:
        np.ndarray: Quantiles of shape (len(qs), horizon+1).
    """
    return np.quantile(paths, qs, axis=0)

