"""Monthly top-sector simulation shared by all prediction methods."""

from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_top_n(
    predictions: pd.DataFrame,
    strategy_name: str,
    top_n: int = 3,
    cost_bps: float = 5.0,
) -> pd.DataFrame:
    """Simulate equal-weight monthly holdings selected by predicted return."""

    required = {
        "signal_date",
        "ticker",
        "predicted_excess_return",
        "future_return_1m",
        "spy_future_return_1m",
    }
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise ValueError("predictions are missing columns: " + ", ".join(missing))
    if top_n < 1:
        raise ValueError("top_n must be at least one")

    prior_weights: dict[str, float] = {}
    rows: list[dict[str, object]] = []
    clean = predictions.dropna(
        subset=["predicted_excess_return", "future_return_1m"]
    )
    for signal_date, group in clean.groupby("signal_date", sort=True):
        cutoff = group["predicted_excess_return"].nlargest(top_n).min()
        selected = group[group["predicted_excess_return"].ge(cutoff)]
        if selected.empty:
            continue
        weight = 1.0 / len(selected)
        weights = dict.fromkeys(selected["ticker"], weight)
        names = set(prior_weights) | set(weights)
        turnover = sum(
            abs(weights.get(name, 0.0) - prior_weights.get(name, 0.0))
            for name in names
        )
        gross_return = float((selected["future_return_1m"] * weight).sum())
        trading_cost = turnover * cost_bps / 10_000.0
        net_return = gross_return - trading_cost
        rows.append(
            {
                "signal_date": pd.Timestamp(signal_date),
                "strategy_name": strategy_name,
                "holdings": ",".join(sorted(weights)),
                "gross_return": gross_return,
                "turnover": turnover,
                "trading_cost": trading_cost,
                "strategy_return": net_return,
                "benchmark_return": float(selected["spy_future_return_1m"].iloc[0]),
                "risk_free_return": float(selected.get("rf", pd.Series([0.0])).iloc[0]),
            }
        )
        prior_weights = weights

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["strategy_equity"] = (1.0 + result["strategy_return"]).cumprod()
    result["benchmark_equity"] = (1.0 + result["benchmark_return"]).cumprod()
    return result


def performance_summary(simulation: pd.DataFrame) -> dict[str, float]:
    """Calculate common measurements for one monthly simulation."""

    if simulation.empty:
        raise ValueError("simulation contains no periods")
    returns = simulation["strategy_return"]
    excess = returns - simulation["risk_free_return"]
    total_growth = float((1.0 + returns).prod())
    benchmark_growth = float((1.0 + simulation["benchmark_return"]).prod())
    periods = len(simulation)
    equity = (1.0 + returns).cumprod()
    drawdown = equity / equity.cummax() - 1.0
    benchmark_equity = (1.0 + simulation["benchmark_return"]).cumprod()
    benchmark_drawdown = benchmark_equity / benchmark_equity.cummax() - 1.0
    volatility = float(returns.std(ddof=1) * np.sqrt(12))
    benchmark_volatility = float(
        simulation["benchmark_return"].std(ddof=1) * np.sqrt(12)
    )
    sharpe = (
        float(excess.mean() / excess.std(ddof=1) * np.sqrt(12))
        if excess.std(ddof=1) > 0
        else np.nan
    )
    benchmark_excess = simulation["benchmark_return"] - simulation["risk_free_return"]
    benchmark_sharpe = (
        float(
            benchmark_excess.mean()
            / benchmark_excess.std(ddof=1)
            * np.sqrt(12)
        )
        if benchmark_excess.std(ddof=1) > 0
        else np.nan
    )
    return {
        "months": float(periods),
        "total_return": total_growth - 1.0,
        "cagr": total_growth ** (12.0 / periods) - 1.0,
        "annualized_volatility": volatility,
        "sharpe_ratio": sharpe,
        "max_drawdown": float(drawdown.min()),
        "average_monthly_turnover": float(simulation["turnover"].mean()),
        "benchmark_total_return": benchmark_growth - 1.0,
        "benchmark_cagr": benchmark_growth ** (12.0 / periods) - 1.0,
        "benchmark_annualized_volatility": benchmark_volatility,
        "benchmark_sharpe_ratio": benchmark_sharpe,
        "benchmark_max_drawdown": float(benchmark_drawdown.min()),
    }
