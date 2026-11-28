import unittest

import numpy as np
import pandas as pd

from sector_rotation.features.dataset import (
    build_execution_returns,
    build_model_table,
)


def sample_prices() -> pd.DataFrame:
    dates = pd.bdate_range("2022-01-03", "2022-05-31")
    frames = []
    for ticker, start, slope in (("SPY", 100.0, 1.0), ("XLK", 50.0, 1.5)):
        values = start + slope * np.arange(len(dates))
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "ticker": ticker,
                    "open": values,
                    "high": values + 1,
                    "low": values - 1,
                    "close": values + 0.5,
                    "volume": 1_000 + np.arange(len(dates)),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


class DatasetTests(unittest.TestCase):
    def test_execution_return_uses_next_months_first_open(self) -> None:
        prices = sample_prices()
        result = build_execution_returns(prices, ["XLK"])
        january = result[result["signal_month"] == pd.Period("2022-01", "M")].iloc[0]

        xlk = prices[prices["ticker"] == "XLK"].copy()
        february_open = xlk[xlk["date"].dt.month == 2].iloc[0]["open"]
        march_open = xlk[xlk["date"].dt.month == 3].iloc[0]["open"]
        self.assertAlmostEqual(
            january["future_return_1m"],
            march_open / february_open - 1,
        )

    def test_model_target_is_sector_return_minus_spy_return(self) -> None:
        prices = sample_prices()
        months = pd.period_range("2022-01", "2022-06", freq="M")
        macro = pd.DataFrame(
            {
                "available_month": months,
                "inflation_yoy": np.linspace(0.02, 0.03, len(months)),
            }
        )
        factors = pd.DataFrame(
            {
                "month": months - 1,
                "available_month": months,
                "mkt_rf": np.linspace(0.01, 0.02, len(months)),
                "rf": 0.001,
            }
        )

        result = build_model_table(prices, macro, factors, ["XLK"])
        labeled = result.dropna(subset=["future_excess_return_1m"]).iloc[0]

        self.assertAlmostEqual(
            labeled["future_excess_return_1m"],
            labeled["future_return_1m"] - labeled["spy_future_return_1m"],
        )
        self.assertIn("inflation_yoy", result.columns)
        self.assertIn("mkt_rf", result.columns)
        self.assertIn("return_21d_sector_rank", result.columns)
        self.assertTrue(result["future_excess_return_1m"].isna().any())
        self.assertTrue(
            result.loc[
                result["future_excess_return_1m"].isna(), "is_top3_next_month"
            ].isna().all()
        )


if __name__ == "__main__":
    unittest.main()
