"""Yahoo Finance price download and normalization."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

PRICE_COLUMNS = ("open", "high", "low", "close", "volume")


class PriceDataError(ValueError):
    """Raised when downloaded price data is empty or malformed."""


def _clean_column_name(value: object) -> str:
    return str(value).strip().lower().replace(" ", "_")


def normalize_yahoo_prices(
    raw: pd.DataFrame,
    tickers: Sequence[str],
) -> pd.DataFrame:
    """Convert a Yahoo response to one row per date and ticker."""

    requested = tuple(str(ticker).strip().upper() for ticker in tickers)
    if raw.empty:
        raise PriceDataError("Yahoo Finance returned no price rows")
    if not requested:
        raise PriceDataError("at least one ticker is required")

    frames: list[pd.DataFrame] = []
    if isinstance(raw.columns, pd.MultiIndex):
        ticker_level = next(
            (
                level
                for level in range(raw.columns.nlevels)
                if set(requested).intersection(
                    str(value).upper()
                    for value in raw.columns.get_level_values(level).unique()
                )
            ),
            None,
        )
        if ticker_level is None:
            raise PriceDataError("could not find ticker symbols in Yahoo columns")

        available = {
            str(value).upper() for value in raw.columns.get_level_values(ticker_level)
        }
        for ticker in requested:
            if ticker not in available:
                continue
            ticker_frame = raw.xs(ticker, axis=1, level=ticker_level).copy()
            if isinstance(ticker_frame.columns, pd.MultiIndex):
                ticker_frame.columns = ticker_frame.columns.get_level_values(0)
            ticker_frame["ticker"] = ticker
            frames.append(ticker_frame)
    else:
        if len(requested) != 1:
            raise PriceDataError(
                "Yahoo returned single-level columns for more than one ticker"
            )
        ticker_frame = raw.copy()
        ticker_frame["ticker"] = requested[0]
        frames.append(ticker_frame)

    if not frames:
        raise PriceDataError("none of the requested tickers were returned")

    normalized_frames: list[pd.DataFrame] = []
    for frame in frames:
        clean = frame.copy()
        clean.columns = [_clean_column_name(column) for column in clean.columns]
        clean.index = pd.to_datetime(clean.index).tz_localize(None)
        clean.index.name = "date"
        normalized_frames.append(clean.reset_index())

    result = pd.concat(normalized_frames, ignore_index=True)
    missing_columns = [
        column for column in PRICE_COLUMNS if column not in result.columns
    ]
    if missing_columns:
        raise PriceDataError(
            "Yahoo data is missing price columns: " + ", ".join(missing_columns)
        )

    result = result[["date", "ticker", *PRICE_COLUMNS]].copy()
    result["ticker"] = result["ticker"].str.upper()
    result = result.sort_values(["date", "ticker"]).reset_index(drop=True)

    returned = set(result.loc[result["close"].notna(), "ticker"])
    missing_tickers = [ticker for ticker in requested if ticker not in returned]
    if missing_tickers:
        raise PriceDataError(
            "Yahoo returned no closing prices for: " + ", ".join(missing_tickers)
        )
    if result.duplicated(["date", "ticker"]).any():
        raise PriceDataError("Yahoo data contains duplicate date and ticker rows")
    if (result["close"].dropna() <= 0).any():
        raise PriceDataError("Yahoo data contains a non-positive closing price")

    return result


def download_price_history(
    tickers: Sequence[str],
    start: str,
    end: str | None = None,
) -> pd.DataFrame:
    """Download adjusted daily price history from Yahoo Finance."""

    try:
        import yfinance as yf
    except ImportError as error:
        raise RuntimeError(
            "yfinance is not installed. Install the project dependencies first."
        ) from error

    raw = yf.download(
        tickers=list(tickers),
        start=start,
        end=end,
        auto_adjust=True,
        actions=False,
        progress=False,
        group_by="column",
        threads=True,
    )
    return normalize_yahoo_prices(raw, tickers)
