"""Free FRED CSV downloads and monthly macro feature preparation."""

from __future__ import annotations

import subprocess
from io import BytesIO, StringIO
from urllib.parse import urlencode
from zipfile import ZipFile

import pandas as pd
import requests

FRED_SERIES = {
    "CPIAUCSL": "cpi",
    "UNRATE": "unemployment_rate",
    "FEDFUNDS": "fed_funds_rate",
    "T10Y2Y": "yield_spread_10y_2y",
    "INDPRO": "industrial_production",
    "DGS10": "treasury_10y",
    "DGS2": "treasury_2y",
    "DFII10": "real_treasury_10y",
    "BAA10Y": "credit_spread_baa_10y",
    "NFCI": "financial_conditions",
    "DCOILWTICO": "wti_oil_price",
    "DTWEXBGS": "trade_weighted_dollar",
}


class FredDataError(ValueError):
    """Raised when a FRED response is empty or malformed."""


def normalize_fred_csv(text: str, series_id: str, column_name: str) -> pd.DataFrame:
    """Normalize one FRED graph CSV response."""

    frame = pd.read_csv(StringIO(text), na_values=["."])
    if frame.empty or len(frame.columns) < 2:
        raise FredDataError(f"FRED returned no observations for {series_id}")

    date_column = frame.columns[0]
    value_column = series_id if series_id in frame.columns else frame.columns[1]
    result = frame[[date_column, value_column]].rename(
        columns={date_column: "date", value_column: column_name}
    )
    result["date"] = pd.to_datetime(result["date"], errors="coerce")
    result[column_name] = pd.to_numeric(result[column_name], errors="coerce")
    result = result.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    if result.empty:
        raise FredDataError(f"FRED returned no valid dates for {series_id}")
    return result


def normalize_fred_archive(content: bytes) -> pd.DataFrame:
    """Join the daily and monthly CSV files returned for a multi-series request."""

    frames: list[pd.DataFrame] = []
    with ZipFile(BytesIO(content)) as archive:
        for name in archive.namelist():
            if not name.lower().endswith(".csv"):
                continue
            frame = pd.read_csv(archive.open(name), na_values=["."])
            date_column = frame.columns[0]
            frame = frame.rename(columns={date_column: "date"})
            frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
            frames.append(frame)
    if not frames:
        raise FredDataError("FRED archive contains no CSV tables")

    combined = frames[0]
    for frame in frames[1:]:
        combined = combined.merge(frame, on="date", how="outer")
    combined = combined.rename(columns=FRED_SERIES)
    missing = sorted(set(FRED_SERIES.values()).difference(combined.columns))
    if missing:
        raise FredDataError("FRED archive is missing columns: " + ", ".join(missing))
    for column in FRED_SERIES.values():
        combined[column] = pd.to_numeric(combined[column], errors="coerce")
    return combined.sort_values("date").reset_index(drop=True)


def download_fred_data(start: str, end: str | None = None) -> pd.DataFrame:
    """Download the configured public FRED series without an API key."""

    parameters = {"id": ",".join(FRED_SERIES), "cosd": start}
    if end:
        parameters["coed"] = end
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?" + urlencode(parameters)
    try:
        response = requests.get(
            url,
            headers={"User-Agent": "macro-sector-rotation-ml/0.1"},
            timeout=(10, 20),
        )
        response.raise_for_status()
        content = response.content
    except requests.RequestException:
        try:
            completed = subprocess.run(
                [
                    "curl",
                    "--silent",
                    "--show-error",
                    "--fail",
                    "--location",
                    "--max-time",
                    "60",
                    url,
                ],
                check=True,
                capture_output=True,
            )
        except (FileNotFoundError, subprocess.CalledProcessError) as error:
            raise FredDataError(
                "FRED download failed through both Python and curl"
            ) from error
        content = completed.stdout
    return normalize_fred_archive(content)


def build_monthly_macro_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Create monthly macro features with a conservative one-month delay."""

    expected = set(FRED_SERIES.values())
    missing = sorted(expected.difference(raw.columns))
    if missing:
        raise FredDataError("missing FRED columns: " + ", ".join(missing))

    frame = raw.copy().set_index("date").sort_index()
    monthly = frame.resample("ME").last()
    features = pd.DataFrame(index=monthly.index)
    features["inflation_yoy"] = monthly["cpi"].pct_change(12)
    features["unemployment_rate"] = monthly["unemployment_rate"]
    features["unemployment_change_3m"] = monthly["unemployment_rate"].diff(3)
    features["fed_funds_rate"] = monthly["fed_funds_rate"]
    features["fed_funds_change_3m"] = monthly["fed_funds_rate"].diff(3)
    features["yield_spread_10y_2y"] = monthly["yield_spread_10y_2y"]
    features["industrial_production_yoy"] = monthly[
        "industrial_production"
    ].pct_change(12)
    features["treasury_10y"] = monthly["treasury_10y"]
    features["treasury_10y_change_3m"] = monthly["treasury_10y"].diff(3)
    features["treasury_2y"] = monthly["treasury_2y"]
    features["treasury_2y_change_3m"] = monthly["treasury_2y"].diff(3)
    features["real_treasury_10y"] = monthly["real_treasury_10y"]
    features["real_treasury_10y_change_3m"] = monthly["real_treasury_10y"].diff(3)
    features["credit_spread_baa_10y"] = monthly["credit_spread_baa_10y"]
    features["credit_spread_baa_10y_change_3m"] = monthly[
        "credit_spread_baa_10y"
    ].diff(3)
    features["financial_conditions"] = monthly["financial_conditions"]
    features["financial_conditions_change_3m"] = monthly["financial_conditions"].diff(3)
    for months in (1, 3, 12):
        features[f"wti_oil_return_{months}m"] = monthly["wti_oil_price"].pct_change(
            months
        )
        features[f"dollar_return_{months}m"] = monthly[
            "trade_weighted_dollar"
        ].pct_change(months)
    features["available_month"] = features.index.to_period("M") + 1
    return features.reset_index(drop=True)
