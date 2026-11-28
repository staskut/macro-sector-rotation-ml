"""Test whether a strategy's timing gap could have come from luck.

[attribution.py][] measures how much a strategy gained by re-ranking sectors
each month instead of holding its own average weights. This module asks the
next question: is that gain larger than chance would produce?

The null hypothesis is that the baskets a strategy chose carry no information
about *when* it chose them. Shuffling which month each basket is applied to
preserves the exact baskets, their concentration, and the average sector
weights, so the fixed-weight twin is unchanged and the only thing destroyed is
the timing. Comparing the real timing gap with the distribution of shuffled
gaps gives a direct p-value.

Returns here are gross of trading costs. Turnover changes when baskets are
reordered, and the question is whether the ordering carried information, not
what it cost to act on it.

[attribution.py]: ./attribution.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sector_rotation.backtest.attribution import (
    REQUIRED_RETURN_COLUMNS,
    check_columns,
    monthly_weights,
)

MONTHS_PER_YEAR = 12
DEFAULT_TRIALS = 20_000
DEFAULT_SEED = 42
BATCH_SIZE = 2_000


def _cagr(monthly: np.ndarray) -> np.ndarray | float:
    """Annualise one monthly return series, or a stack of them."""

    periods = monthly.shape[-1]
    growth = np.prod(1.0 + monthly, axis=-1)
    return growth ** (MONTHS_PER_YEAR / periods) - 1.0


def _aligned_matrices(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Build matching month-by-ticker weight and return matrices."""

    weight_table = weights.pivot_table(
        index="signal_date", columns="ticker", values="weight", fill_value=0.0
    ).sort_index()
    return_table = returns.pivot_table(
        index="signal_date", columns="ticker", values="future_return_1m"
    ).sort_index()
    return_table = return_table.reindex(
        index=weight_table.index, columns=weight_table.columns
    )
    # A sector the strategy never held contributes nothing, so a gap in its
    # return history must not poison the sum.
    return_table = return_table.fillna(0.0)
    return weight_table.to_numpy(), return_table.to_numpy()


def permutation_timing_test(
    weight_matrix: np.ndarray,
    return_matrix: np.ndarray,
    trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    """Compare one strategy's timing gap with shuffled-month baskets."""

    if weight_matrix.shape != return_matrix.shape:
        raise ValueError("weight and return matrices must have the same shape")
    months = weight_matrix.shape[0]
    if months < 2:
        raise ValueError("a permutation test needs at least two months")

    average_weights = weight_matrix.mean(axis=0)
    actual = (weight_matrix * return_matrix).sum(axis=1)
    twin = return_matrix @ average_weights
    twin_cagr = float(_cagr(twin))
    observed = float(_cagr(actual)) - twin_cagr

    generator = np.random.default_rng(seed)
    gaps = np.empty(trials)
    filled = 0
    while filled < trials:
        size = min(BATCH_SIZE, trials - filled)
        order = np.array([generator.permutation(months) for _ in range(size)])
        shuffled = (weight_matrix[order] * return_matrix).sum(axis=2)
        gaps[filled : filled + size] = _cagr(shuffled) - twin_cagr
        filled += size

    difference = actual - twin
    # A strategy that never changes its holdings matches its twin exactly, and
    # the leftover floating-point noise must not become a huge t statistic.
    if np.allclose(difference, 0.0, atol=1e-12):
        difference = np.zeros_like(difference)
    standard_error = float(difference.std(ddof=1) / np.sqrt(months))
    mean_difference = float(difference.mean())
    return {
        "months": float(months),
        "observed_timing_gap": observed,
        "null_mean": float(gaps.mean()),
        "null_standard_deviation": float(gaps.std(ddof=1)),
        "null_95th_percentile": float(np.percentile(gaps, 95)),
        "p_value": float(np.mean(gaps >= observed)),
        "observed_percentile": float(100.0 * np.mean(gaps < observed)),
        "t_statistic": (
            mean_difference / standard_error if standard_error > 0 else np.nan
        ),
        "annualized_difference": mean_difference * MONTHS_PER_YEAR,
        "annualized_standard_error": standard_error * MONTHS_PER_YEAR,
        "trials": float(trials),
    }


def timing_significance(
    simulations: pd.DataFrame,
    sector_returns: pd.DataFrame,
    trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Run the permutation test for every strategy in a simulation frame.

    A strategy that never changes its holdings produces the same result under
    every shuffle, so it reports a gap of zero and a p-value of one. That is
    the method checking itself, not a finding.
    """

    check_columns(sector_returns, REQUIRED_RETURN_COLUMNS, "sector_returns")
    weights = monthly_weights(simulations)
    if weights.empty:
        return pd.DataFrame()

    returns = sector_returns.copy()
    returns["signal_date"] = pd.to_datetime(returns["signal_date"])
    returns = returns.dropna(subset=["future_return_1m"])

    rows: list[dict[str, object]] = []
    for strategy_name, group in weights.groupby("strategy_name"):
        months = group["signal_date"].drop_duplicates()
        strategy_returns = returns[returns["signal_date"].isin(months)]
        if strategy_returns.empty:
            continue
        weight_matrix, return_matrix = _aligned_matrices(group, strategy_returns)
        if weight_matrix.shape[0] < 2:
            continue
        rows.append(
            {
                "strategy_name": strategy_name,
                **permutation_timing_test(
                    weight_matrix, return_matrix, trials=trials, seed=seed
                ),
            }
        )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values("p_value").reset_index(drop=True)
