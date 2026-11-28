import unittest
from io import BytesIO
from zipfile import ZipFile

import pandas as pd

from sector_rotation.data.fred import (
    build_monthly_macro_features,
    normalize_fred_archive,
    normalize_fred_csv,
)


class FredTests(unittest.TestCase):
    def test_normalizes_public_csv(self) -> None:
        text = "DATE,CPIAUCSL\n2023-01-01,300.1\n2023-02-01,.\n"
        result = normalize_fred_csv(text, "CPIAUCSL", "cpi")

        self.assertEqual(list(result.columns), ["date", "cpi"])
        self.assertEqual(result.loc[0, "cpi"], 300.1)
        self.assertTrue(pd.isna(result.loc[1, "cpi"]))

    def test_monthly_features_are_delayed_one_month(self) -> None:
        dates = pd.date_range("2020-01-01", periods=15, freq="MS")
        raw = pd.DataFrame(
            {
                "date": dates,
                "cpi": range(100, 115),
                "unemployment_rate": [4.0] * 15,
                "fed_funds_rate": [1.0] * 15,
                "yield_spread_10y_2y": [0.5] * 15,
                "industrial_production": range(200, 215),
                "treasury_10y": [4.0] * 15,
                "treasury_2y": [3.5] * 15,
                "real_treasury_10y": [1.5] * 15,
                "credit_spread_baa_10y": [2.0] * 15,
                "financial_conditions": [0.0] * 15,
                "wti_oil_price": range(50, 65),
                "trade_weighted_dollar": range(100, 115),
            }
        )

        result = build_monthly_macro_features(raw)

        self.assertEqual(result.loc[0, "available_month"], pd.Period("2020-02", "M"))
        self.assertAlmostEqual(result.loc[12, "inflation_yoy"], 12 / 100)

    def test_joins_mixed_frequency_archive(self) -> None:
        content = BytesIO()
        with ZipFile(content, "w") as archive:
            archive.writestr(
                "monthly.csv",
                "observation_date,CPIAUCSL,UNRATE,FEDFUNDS,INDPRO\n"
                "2023-01-01,300,4.0,5.0,100\n",
            )
            archive.writestr(
                "daily.csv",
                "observation_date,T10Y2Y,DGS10,DGS2,DFII10,"
                "BAA10Y,DCOILWTICO,DTWEXBGS\n"
                "2023-01-03,0.5,4.0,3.5,1.5,2.0,70,100\n",
            )
            archive.writestr(
                "weekly.csv",
                "observation_date,NFCI\n2023-01-06,-0.2\n",
            )

        result = normalize_fred_archive(content.getvalue())

        self.assertEqual(len(result), 3)
        self.assertIn("yield_spread_10y_2y", result.columns)
        self.assertIn("industrial_production", result.columns)
        self.assertIn("credit_spread_baa_10y", result.columns)
        self.assertIn("financial_conditions", result.columns)


if __name__ == "__main__":
    unittest.main()
