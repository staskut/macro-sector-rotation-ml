"""Separate persistent sector tilt from month-by-month timing.

A monthly ranking strategy can grow for two very different reasons. It may
order sectors correctly each month, or it may simply hold a favourable group
of sectors most of the time. These functions compare every strategy with a
fixed-weight twin that holds the same average sectors and never reacts to a
new prediction. A strategy that does not beat its own twin showed no timing
value in the test period.
"""

from __future__ import annotations

import pandas as pd

from sector_rotation.backtest.simulation import performance_summary

REQUIRED_SIMULATION_COLUMNS = ("signal_date", "strategy_name", "holdings")
REQUIRED_RETURN_COLUMNS = ("signal_date", "ticker", "future_return_1m")


def _check_columns(frame: pd.DataFrame, required: tuple[str, ...], label: str) -> None:
    missing = sorted(set(required).difference(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing columns: " + ", ".join(missing))


def monthly_weights(simulations: pd.DataFrame) -> pd.DataFrame:
    """Expand comma-separated holdings into one equal weight per sector."""

    _check_columns(simulations, REQUIRED_SIMULATION_COLUMNS, "simulations")
    rows: list[dict[str, object]] = []
    for record in simulations.to_dict("records"):
        holdings = str(record["holdings"]).split(",")
        tickers = [ticker.strip() for ticker in holdings if ticker.strip()]
        if not tickers:
            continue
        weight = 1.0 / len(tickers)
        for ticker in tickers:
            rows.append(
                {
                    "signal_date": pd.Timestamp(record["signal_date"]),
                    "strategy_name": record["strategy_name"],
                    "ticker": ticker,
                    "weight": weight,
                }
            )
    columns = ["signal_date", "strategy_name", "ticker", "weight"]
    return pd.DataFrame(rows, columns=columns)


def holdings_frequency(simulations: pd.DataFrame) -> pd.DataFrame:
    """Report how often each strategy held each sector during the test."""

    weights = monthly_weights(simulations)
    if weights.empty:
        return pd.DataFrame()

    months = weights.groupby("strategy_name")["signal_date"].nunique()
    grouped = weights.groupby(["strategy_name", "ticker"])
    summary = grouped.agg(
        months_held=("signal_date", "nunique"),
        total_weight=("weight", "sum"),
    ).reset_index()
    summary["test_months"] = summary["strategy_name"].map(months)
    summary["share_of_months"] = summary["months_held"] / summary["test_months"]
    summary["average_weight"] = summary["total_weight"] / summary["test_months"]
    summary = summary.drop(columns=["total_weight"])
    return summary.sort_values(
        ["strategy_name", "average_weight"], ascending=[True, False]
    ).reset_index(drop=True)


def _static_simulation(
    strategy_name: str,
    average_weights: pd.Series,
    sector_returns: pd.DataFrame,
    signal_dates: pd.Series,
    cost_bps: float,
) -> pd.DataFrame:
    """Hold one fixed weight per sector across every test month."""

    returns = sector_returns[sector_returns["signal_date"].isin(signal_dates)]
    rows: list[dict[str, object]] = []
    for index, (signal_date, group) in enumerate(returns.groupby("signal_date")):
        month = group.set_index("ticker")
        weights = average_weights.reindex(month.index).fillna(0.0)
        if weights.sum() <= 0.0:
            continue
        gross_return = float((weights * month["future_return_1m"]).sum())
        turnover = float(weights.sum()) if index == 0 else 0.0
        trading_cost = turnover * cost_bps / 10_000.0
        rows.append(
            {
                "signal_date": pd.Timestamp(signal_date),
                "strategy_name": f"{strategy_name}_static_twin",
                "gross_return": gross_return,
                "turnover": turnover,
                "trading_cost": trading_cost,
                "strategy_return": gross_return - trading_cost,
                "benchmark_return": float(month["spy_future_return_1m"].iloc[0])
                if "spy_future_return_1m" in month
                else 0.0,
                "risk_free_return": float(month["rf"].iloc[0])
                if "rf" in month
                else 0.0,
            }
        )
    return pd.DataFrame(rows)


def tilt_decomposition(
    simulations: pd.DataFrame,
    sector_returns: pd.DataFrame,
    cost_bps: float = 5.0,
) -> pd.DataFrame:
    """Compare each strategy with a fixed-weight twin holding the same sectors.

    The twin uses each strategy's own average sector weights and never trades
    again. Any growth above the twin is what monthly re-ranking added.
    """

    _check_columns(sector_returns, REQUIRED_RETURN_COLUMNS, "sector_returns")
    weights = monthly_weights(simulations)
    if weights.empty:
        return pd.DataFrame()

    returns = sector_returns.copy()
    returns["signal_date"] = pd.to_datetime(returns["signal_date"])
    returns = returns.dropna(subset=["future_return_1m"])

    rows: list[dict[str, object]] = []
    for strategy_name, group in weights.groupby("strategy_name"):
        signal_dates = group["signal_date"].drop_duplicates()
        month_count = len(signal_dates)
        average_weights = (
            group.groupby("ticker")["weight"].sum() / month_count
        ).sort_values(ascending=False)
        static = _static_simulation(
            strategy_name,
            average_weights,
            returns,
            signal_dates,
            cost_bps,
        )
        actual = simulations[simulations["strategy_name"] == strategy_name]
        if static.empty or actual.empty:
            continue
        actual_summary = performance_summary(actual)
        static_summary = performance_summary(static)
        rows.append(
            {
                "strategy_name": strategy_name,
                "months": actual_summary["months"],
                "actual_cagr": actual_summary["cagr"],
                "static_twin_cagr": static_summary["cagr"],
                "timing_cagr_gap": actual_summary["cagr"] - static_summary["cagr"],
                "actual_sharpe_ratio": actual_summary["sharpe_ratio"],
                "static_twin_sharpe_ratio": static_summary["sharpe_ratio"],
                "timing_sharpe_gap": actual_summary["sharpe_ratio"]
                - static_summary["sharpe_ratio"],
                "actual_max_drawdown": actual_summary["max_drawdown"],
                "static_twin_max_drawdown": static_summary["max_drawdown"],
                "average_monthly_turnover": actual_summary[
                    "average_monthly_turnover"
                ],
                "largest_average_weight_ticker": str(average_weights.index[0]),
                "largest_average_weight": float(average_weights.iloc[0]),
                "effective_sector_count": float(
                    1.0 / (average_weights**2).sum()
                ),
            }
        )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values("timing_cagr_gap", ascending=False).reset_index(drop=True)
