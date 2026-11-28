import unittest

import pandas as pd

from sector_rotation.data.yahoo import PriceDataError, normalize_yahoo_prices


class YahooNormalizationTests(unittest.TestCase):
    def setUp(self) -> None:
        dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
        columns = pd.MultiIndex.from_product(
            [["Open", "High", "Low", "Close", "Volume"], ["XLK", "SPY"]]
        )
        values = [
            [100.0, 200.0, 101.0, 201.0, 99.0, 199.0, 100.5, 200.5, 10, 20],
            [101.0, 201.0, 102.0, 202.0, 100.0, 200.0, 101.5, 201.5, 11, 21],
        ]
        self.raw = pd.DataFrame(values, index=dates, columns=columns)

    def test_normalizes_multi_ticker_response(self) -> None:
        result = normalize_yahoo_prices(self.raw, ["XLK", "SPY"])

        self.assertEqual(
            list(result.columns),
            ["date", "ticker", "open", "high", "low", "close", "volume"],
        )
        self.assertEqual(len(result), 4)
        self.assertEqual(set(result["ticker"]), {"XLK", "SPY"})
        xlk_first = result[result["ticker"] == "XLK"].iloc[0]
        self.assertEqual(xlk_first["close"], 100.5)

    def test_rejects_missing_ticker(self) -> None:
        with self.assertRaisesRegex(PriceDataError, "closing prices for"):
            normalize_yahoo_prices(self.raw, ["XLK", "SPY", "XLF"])

    def test_rejects_empty_response(self) -> None:
        with self.assertRaisesRegex(PriceDataError, "no price rows"):
            normalize_yahoo_prices(pd.DataFrame(), ["XLK"])


if __name__ == "__main__":
    unittest.main()
