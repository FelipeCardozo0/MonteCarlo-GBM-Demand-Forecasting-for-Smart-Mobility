"""Scenario analysis with deterministic shocks to baseline covariates."""

import logging
from typing import Dict, List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class Scenario:
    """Scenario definition with covariate adjustments."""

    def __init__(self, name: str, description: str, adjustments: Dict[str, float]):
        """Initialize scenario.

        Args:
            name: Scenario name.
            description: Scenario description.
            adjustments: Dictionary mapping feature names to adjustment values (additive or multiplicative).
        """
        self.name = name
        self.description = description
        self.adjustments = adjustments

    def apply(self, df: pd.DataFrame, mode: str = "additive") -> pd.DataFrame:
        """Apply scenario adjustments to DataFrame.

        Args:
            df: DataFrame with features.
            mode: Adjustment mode ('additive' or 'multiplicative').

        Returns:
            pd.DataFrame: Adjusted DataFrame.
        """
        df_scenario = df.copy()

        for feature, adjustment in self.adjustments.items():
            if feature in df_scenario.columns:
                if mode == "additive":
                    df_scenario[feature] = df_scenario[feature] + adjustment
                elif mode == "multiplicative":
                    df_scenario[feature] = df_scenario[feature] * adjustment
                else:
                    raise ValueError(f"Unknown adjustment mode: {mode}")

                logger.info(f"Applied {mode} adjustment to {feature}: {adjustment:+.2f}")

        return df_scenario


# Pre-defined scenarios
SCENARIOS = {
    "base": Scenario(
        name="base",
        description="Baseline scenario with no adjustments",
        adjustments={},
    ),
    "hot_plus5": Scenario(
        name="hot_plus5",
        description="Hot weather: +5°C temperature",
        adjustments={"t1": 5.0, "t2": 5.0},
    ),
    "cold_minus5": Scenario(
        name="cold_minus5",
        description="Cold weather: -5°C temperature",
        adjustments={"t1": -5.0, "t2": -5.0},
    ),
    "rainy_25p": Scenario(
        name="rainy_25p",
        description="Light rain: 25th percentile of historical rainy days",
        adjustments={"hum": 10.0},  # Increase humidity
    ),
    "rainy_50p": Scenario(
        name="rainy_50p",
        description="Moderate rain: 50th percentile of historical rainy days",
        adjustments={"hum": 15.0},
    ),
    "rainy_75p": Scenario(
        name="rainy_75p",
        description="Heavy rain: 75th percentile of historical rainy days",
        adjustments={"hum": 20.0},
    ),
    "windy": Scenario(
        name="windy",
        description="Windy conditions: +50% wind speed",
        adjustments={},  # Will be applied multiplicatively
    ),
    "holiday": Scenario(
        name="holiday",
        description="Holiday period",
        adjustments={"is_holiday": 1.0},
    ),
    "school_break": Scenario(
        name="school_break",
        description="School break period",
        adjustments={"is_school_break": 1.0},
    ),
}


def apply_scenario(df: pd.DataFrame, scenario_name: str) -> pd.DataFrame:
    """Apply a pre-defined scenario to data.

    Args:
        df: DataFrame with features.
        scenario_name: Name of scenario from SCENARIOS dict.

    Returns:
        pd.DataFrame: Data with scenario applied.
    """
    if scenario_name not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario_name}. Available: {list(SCENARIOS.keys())}")

    scenario = SCENARIOS[scenario_name]

    logger.info(f"Applying scenario: {scenario.name} - {scenario.description}")

    # Special handling for windy scenario (multiplicative)
    if scenario_name == "windy":
        df_scenario = df.copy()
        if "wind_speed" in df_scenario.columns:
            df_scenario["wind_speed"] = df_scenario["wind_speed"] * 1.5
    else:
        df_scenario = scenario.apply(df, mode="additive")

    return df_scenario


def compare_scenarios(
    baseline_paths: Dict[str, np.ndarray],
    scenario_names: List[str],
    quantiles: List[float] = [0.5, 0.95],
) -> pd.DataFrame:
    """Compare forecast distributions across scenarios.

    Args:
        baseline_paths: Dictionary mapping scenario names to path arrays (n_paths, horizon).
        scenario_names: List of scenario names to compare.
        quantiles: Quantiles to compare.

    Returns:
        pd.DataFrame: Comparison table.
    """
    results = []

    for scenario_name in scenario_names:
        if scenario_name not in baseline_paths:
            logger.warning(f"Scenario {scenario_name} not in baseline_paths, skipping")
            continue

        paths = baseline_paths[scenario_name]

        row = {"scenario": scenario_name}

        # Compute statistics
        row["mean"] = np.mean(paths)
        row["std"] = np.std(paths)

        for q in quantiles:
            row[f"q{int(q*100)}"] = np.quantile(paths, q)

        results.append(row)

    return pd.DataFrame(results)


def scenario_exceedance_probability(
    paths: np.ndarray,
    thresholds: List[float],
) -> Dict[float, float]:
    """Compute exceedance probabilities for given thresholds.

    Args:
        paths: Forecast paths of shape (n_paths, horizon).
        thresholds: List of threshold values.

    Returns:
        Dict[float, float]: Mapping from threshold to exceedance probability.
    """
    exceedance = {}

    for threshold in thresholds:
        # Probability that any path exceeds threshold at any time
        max_per_path = paths.max(axis=1)
        prob = np.mean(max_per_path >= threshold)
        exceedance[threshold] = prob

    return exceedance

