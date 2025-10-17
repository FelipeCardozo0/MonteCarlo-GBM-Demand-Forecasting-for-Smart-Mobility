"""Baseline model for seasonality and covariate adjustment (GLM/GAM)."""

import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.gam.api import BSplines, GLMGam
from statsmodels.genmod.families import Poisson

from gbm_demand.config import Config
from gbm_demand.features import get_feature_names

logger = logging.getLogger(__name__)


class BaselineModel:
    """Baseline deterministic demand model using GLM or GAM."""

    def __init__(self, model_type: str = "gam", use_log_link: bool = True):
        """Initialize baseline model.

        Args:
            model_type: Type of model ('glm' or 'gam').
            use_log_link: Whether to use log link (Poisson family).
        """
        self.model_type = model_type
        self.use_log_link = use_log_link
        self.model: Optional[Any] = None
        self.feature_names: List[str] = []
        self.aic: Optional[float] = None

    def fit(self, df: pd.DataFrame, target: str = "cnt", features: Optional[List[str]] = None) -> "BaselineModel":
        """Fit baseline model.

        Args:
            df: Training DataFrame with features and target.
            target: Target column name.
            features: List of feature names. If None, auto-detect.

        Returns:
            self: Fitted model.
        """
        if features is None:
            features = get_feature_names(df)

        self.feature_names = features

        X = df[features].values
        y = df[target].values

        # Add constant
        X = sm.add_constant(X, has_constant="add")

        logger.info(f"Fitting {self.model_type.upper()} baseline with {len(features)} features")

        if self.model_type == "glm":
            # GLM with Poisson family and log link
            if self.use_log_link:
                self.model = sm.GLM(y, X, family=Poisson()).fit()
            else:
                self.model = sm.OLS(y, X).fit()

        elif self.model_type == "gam":
            # GAM with B-splines for smooth terms
            # Use B-splines for continuous weather variables
            weather_cols = [i for i, f in enumerate(features) if any(w in f for w in ["t1", "t2", "hum", "wind"])]

            if weather_cols and self.use_log_link:
                # Create spline basis for weather variables
                bs = BSplines(X[:, 1:], df=[6] * len(features), degree=[3] * len(features))
                self.model = GLMGam(y, exog=X, smoother=bs, family=Poisson()).fit()
            else:
                # Fallback to GLM if no weather columns
                self.model = sm.GLM(y, X, family=Poisson()).fit()

        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        self.aic = self.model.aic
        logger.info(f"Model fitted. AIC: {self.aic:.2f}")

        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict using fitted model.

        Args:
            df: DataFrame with features.

        Returns:
            np.ndarray: Predictions.
        """
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")

        X = df[self.feature_names].values
        X = sm.add_constant(X, has_constant="add")

        predictions = self.model.predict(X)

        return predictions

    def save(self, path: Path) -> None:
        """Save model to disk.

        Args:
            path: Output file path.
        """
        path.parent.mkdir(parents=True, exist_ok=True)

        model_dict = {
            "model": self.model,
            "model_type": self.model_type,
            "use_log_link": self.use_log_link,
            "feature_names": self.feature_names,
            "aic": self.aic,
        }

        with open(path, "wb") as f:
            pickle.dump(model_dict, f)

        logger.info(f"Model saved to {path}")

    @classmethod
    def load(cls, path: Path) -> "BaselineModel":
        """Load model from disk.

        Args:
            path: Model file path.

        Returns:
            BaselineModel: Loaded model.
        """
        with open(path, "rb") as f:
            model_dict = pickle.load(f)

        baseline = cls(
            model_type=model_dict["model_type"],
            use_log_link=model_dict["use_log_link"],
        )
        baseline.model = model_dict["model"]
        baseline.feature_names = model_dict["feature_names"]
        baseline.aic = model_dict["aic"]

        logger.info(f"Model loaded from {path}")

        return baseline


def fit_baseline(df: pd.DataFrame, cfg: Config) -> BaselineModel:
    """Fit baseline model with configuration.

    Args:
        df: Training DataFrame.
        cfg: Configuration object.

    Returns:
        BaselineModel: Fitted baseline model.
    """
    model = BaselineModel(model_type=cfg.baseline.model, use_log_link=True)
    model.fit(df, target="cnt")

    return model


def predict_baseline(model: BaselineModel, df: pd.DataFrame) -> pd.Series:
    """Predict baseline demand.

    Args:
        model: Fitted baseline model.
        df: DataFrame with features.

    Returns:
        pd.Series: Baseline predictions.
    """
    predictions = model.predict(df)
    return pd.Series(predictions, index=df.index, name="baseline_pred")


def compute_residuals(
    actual: pd.Series,
    predicted: pd.Series,
    epsilon: float = 1e-6,
) -> pd.Series:
    """Compute multiplicative residual factors.

    Residual factor R_t = y_t / ŷ_t, clamped to avoid division by zero.

    Args:
        actual: Actual demand values.
        predicted: Predicted demand values.
        epsilon: Small positive constant to prevent division by zero.

    Returns:
        pd.Series: Residual factors.
    """
    # Clamp predictions to avoid division by zero
    predicted_clamped = np.maximum(predicted, epsilon)

    residuals = actual / predicted_clamped

    # Also clamp residuals to be positive
    residuals = np.maximum(residuals, epsilon)

    logger.info(
        f"Computed residuals: mean={residuals.mean():.3f}, "
        f"std={residuals.std():.3f}, min={residuals.min():.3f}, max={residuals.max():.3f}"
    )

    return pd.Series(residuals, index=actual.index, name="residual_factor")

