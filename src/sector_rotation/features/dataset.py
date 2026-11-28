"""Build monthly sector features and investable future-return targets."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

IDENTITY_COLUMNS = (
    "signal_date",
    "signal_month",
    "ticker",
    "entry_date",
    "exit_date",
)
TARGET_COLUMNS = (
    "future_return_1m",
    "spy_future_return_1m",
    "future_excess_return_1m",
    "is_top3_next_month",
)

CROSS_SECTIONAL_FEATURES = (
    "return_21d",
    "return_63d",
    "return_126d",
    "return_252d",
    "relative_return_21d",
    "relative_return_63d",
    "relative_return_126d",
    "relative_return_252d",
    "volatility_21d",
    "volatility_63d",
    "volatility_126d",
    "downside_volatility_63d",
    "max_drawdown_63d",
    "max_drawdown_126d",
    "max_drawdown_252d",
    "distance_from_252d_high",
    "price_to_sma_50d",
    "price_to_sma_200d",
    "sma_50d_to_200d",
    "volume_to_63d_average",
    "rsi_14d",
    "beta_to_spy_126d",
    "correlation_to_spy_126d",
)


class DatasetError(ValueError):
    """Raised when source tables cannot form a valid model table."""


def _rolling_max_drawdown(values: np.ndarray) -> float:
    running_high = np.maximum.accumulate(values)
    return float(np.min(values / running_high - 1.0))


def build_price_features(
    prices: pd.DataFrame,
    sector_tickers: Sequence[str],
    benchmark: str = "SPY",
) -> pd.DataFrame:
    """Calculate daily features and retain the final trading date each month."""

    required = {"date", "ticker", "open", "close", "volume"}
    missing = sorted(required.difference(prices.columns))
    if missing:
        raise DatasetError("price data is missing columns: " + ", ".join(missing))

    clean = prices.copy()
    clean["date"] = pd.to_datetime(clean["date"])
    clean = clean.sort_values(["ticker", "date"])
    benchmark_frame = clean[clean["ticker"] == benchmark].set_index("date")
    if benchmark_frame.empty:
        raise DatasetError(f"benchmark {benchmark} is missing from prices")
    spy_close = benchmark_frame["close"]
    spy_daily_return = spy_close.pct_change(fill_method=None)
    spy_volatility_63d = spy_daily_return.rolling(63).std() * np.sqrt(252)
    vix_frame = clean[clean["ticker"] == "^VIX"].set_index("date")
    if vix_frame.empty:
        vix_close = pd.Series(dtype=float)
    else:
        vix_close = vix_frame["close"]
    vix_change_21d = vix_close.pct_change(21, fill_method=None)
    vix_percentile_252d = vix_close.rolling(252).rank(pct=True)

    monthly_frames: list[pd.DataFrame] = []
    for ticker in sector_tickers:
        frame = clean[clean["ticker"] == ticker].set_index("date").copy()
        if frame.empty:
            raise DatasetError(f"sector {ticker} is missing from prices")

        daily_return = frame["close"].pct_change(fill_method=None)
        for days in (21, 63, 126, 252):
            frame[f"return_{days}d"] = frame["close"].pct_change(
                days, fill_method=None
            )
            aligned_spy = spy_close.reindex(frame.index)
            frame[f"relative_return_{days}d"] = (
                frame[f"return_{days}d"]
                - aligned_spy.pct_change(days, fill_method=None)
            )

        for days in (21, 63, 126):
            frame[f"volatility_{days}d"] = (
                daily_return.rolling(days).std() * np.sqrt(252)
            )

        downside = daily_return.where(daily_return < 0, 0.0)
        frame["downside_volatility_63d"] = downside.rolling(63).std() * np.sqrt(252)
        for days in (63, 126, 252):
            frame[f"max_drawdown_{days}d"] = frame["close"].rolling(days).apply(
                _rolling_max_drawdown,
                raw=True,
            )

        rolling_high = frame["close"].rolling(252).max()
        sma_50 = frame["close"].rolling(50).mean()
        sma_200 = frame["close"].rolling(200).mean()
        frame["distance_from_252d_high"] = frame["close"] / rolling_high - 1.0
        frame["price_to_sma_50d"] = frame["close"] / sma_50 - 1.0
        frame["price_to_sma_200d"] = frame["close"] / sma_200 - 1.0
        frame["sma_50d_to_200d"] = sma_50 / sma_200 - 1.0
        frame["volume_to_63d_average"] = (
            frame["volume"] / frame["volume"].rolling(63).mean()
        )

        delta = frame["close"].diff()
        average_gain = delta.clip(lower=0).rolling(14).mean()
        average_loss = -delta.clip(upper=0).rolling(14).mean()
        strength = average_gain / average_loss.replace(0, np.nan)
        frame["rsi_14d"] = 100.0 - 100.0 / (1.0 + strength)

        aligned_spy_return = spy_daily_return.reindex(frame.index)
        spy_variance = aligned_spy_return.rolling(126).var()
        frame["beta_to_spy_126d"] = (
            daily_return.rolling(126).cov(aligned_spy_return) / spy_variance
        )
        frame["correlation_to_spy_126d"] = daily_return.rolling(126).corr(
            aligned_spy_return
        )
        frame["spy_return_126d"] = spy_close.reindex(frame.index).pct_change(
            126, fill_method=None
        )
        frame["spy_volatility_63d"] = spy_volatility_63d.reindex(frame.index)
        frame["vix_level"] = vix_close.reindex(frame.index)
        frame["vix_change_21d"] = vix_change_21d.reindex(frame.index)
        frame["vix_percentile_252d"] = vix_percentile_252d.reindex(frame.index)

        frame["signal_month"] = frame.index.to_period("M")
        frame["signal_date"] = frame.index
        frame["month_of_year"] = frame.index.month
        monthly = (
            frame.groupby("signal_month", sort=True).tail(1).reset_index(drop=True)
        )
        monthly_frames.append(monthly)

    result = (
        pd.concat(monthly_frames, ignore_index=True)
        .sort_values(["signal_date", "ticker"])
        .reset_index(drop=True)
    )
    for column in CROSS_SECTIONAL_FEATURES:
        if column in result.columns:
            result[f"{column}_sector_rank"] = result.groupby("signal_month")[
                column
            ].rank(method="average", pct=True)
    return result


def build_execution_returns(
    prices: pd.DataFrame,
    tickers: Sequence[str],
) -> pd.DataFrame:
    """Create returns between consecutive first-trading-day opening prices."""

    frame = prices[prices["ticker"].isin(tickers)][
        ["date", "ticker", "open"]
    ].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["entry_month"] = frame["date"].dt.to_period("M")
    first = (
        frame.sort_values(["ticker", "date"])
        .groupby(["ticker", "entry_month"], as_index=False)
        .first()
        .rename(columns={"date": "entry_date", "open": "entry_open"})
    )
    first["exit_date"] = first.groupby("ticker")["entry_date"].shift(-1)
    first["exit_open"] = first.groupby("ticker")["entry_open"].shift(-1)
    first["future_return_1m"] = first["exit_open"] / first["entry_open"] - 1.0
    first["signal_month"] = first["entry_month"] - 1
    return first[
        [
            "signal_month",
            "ticker",
            "entry_date",
            "exit_date",
            "future_return_1m",
        ]
    ]


def build_model_table(
    prices: pd.DataFrame,
    macro_features: pd.DataFrame,
    factors: pd.DataFrame,
    sector_tickers: Sequence[str],
    benchmark: str = "SPY",
) -> pd.DataFrame:
    """Combine price, macro, and factor features with future targets."""

    features = build_price_features(prices, sector_tickers, benchmark)
    execution = build_execution_returns(prices, [*sector_tickers, benchmark])
    sector_returns = execution[execution["ticker"].isin(sector_tickers)]
    spy_returns = execution[execution["ticker"] == benchmark][
        ["signal_month", "future_return_1m"]
    ].rename(columns={"future_return_1m": "spy_future_return_1m"})

    result = features.merge(
        sector_returns,
        on=["signal_month", "ticker"],
        how="left",
        validate="one_to_one",
    ).merge(spy_returns, on="signal_month", how="left", validate="many_to_one")
    result["future_excess_return_1m"] = (
        result["future_return_1m"] - result["spy_future_return_1m"]
    )
    result["future_rank"] = result.groupby("signal_month")[
        "future_excess_return_1m"
    ].rank(method="first", ascending=False)
    result["is_top3_next_month"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
    labeled = result["future_rank"].notna()
    result.loc[labeled, "is_top3_next_month"] = (
        result.loc[labeled, "future_rank"].le(3).astype(int)
    )

    if "available_month" not in macro_features.columns:
        raise DatasetError("macro features must contain available_month")
    if "available_month" not in factors.columns:
        raise DatasetError("factor data must contain available_month")

    result = result.merge(
        macro_features,
        left_on="signal_month",
        right_on="available_month",
        how="left",
        validate="many_to_one",
    ).drop(columns="available_month")
    result = result.merge(
        factors.drop(columns=["month"], errors="ignore"),
        left_on="signal_month",
        right_on="available_month",
        how="left",
        validate="many_to_one",
    ).drop(columns="available_month")
    return result.sort_values(["signal_date", "ticker"]).reset_index(drop=True)
