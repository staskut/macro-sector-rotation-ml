import tempfile
import unittest
from pathlib import Path

import pandas as pd

from sector_rotation.figures import build_figures

MONTHS = pd.to_datetime(["2021-01-29", "2021-02-26", "2021-03-31"])


def monthly_returns() -> pd.DataFrame:
    rows = []
    for name in ("logistic_top3", "spy_benchmark"):
        for index, date in enumerate(MONTHS):
            rows.append(
                {
                    "signal_date": date,
                    "strategy_name": name,
                    "holdings": "XLE,XLU,XLK",
                    "strategy_return": 0.01,
                    "benchmark_return": 0.005,
                    "risk_free_return": 0.0,
                    "turnover": 0.0,
                    "strategy_equity": 1.01 ** (index + 1),
                    "benchmark_equity": 1.005 ** (index + 1),
                }
            )
    return pd.DataFrame(rows)


class FigureTests(unittest.TestCase):
    def test_renders_every_chart_it_has_data_for(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            reports = Path(folder) / "reports"
            reports.mkdir()
            monthly_returns().to_csv(reports / "monthly_returns.csv", index=False)
            pd.DataFrame(
                {
                    "strategy_name": ["logistic_top3"],
                    "timing_cagr_gap": [0.026],
                }
            ).to_csv(reports / "tilt_decomposition.csv", index=False)
            pd.DataFrame(
                {
                    "strategy_name": ["logistic_top3"],
                    "p_value": [0.14],
                    "null_standard_deviation": [0.031],
                }
            ).to_csv(reports / "significance.csv", index=False)
            pd.DataFrame(
                {
                    "strategy_name": ["logistic_top3", "logistic_top3"],
                    "cost_bps": [0.0, 20.0],
                    "cagr": [0.20, 0.18],
                }
            ).to_csv(reports / "cost_sensitivity.csv", index=False)
            destination = Path(folder) / "images"

            written = build_figures(reports, destination)

            self.assertEqual(len(written), 3)
            for path in written:
                self.assertTrue(path.exists())
                self.assertGreater(path.stat().st_size, 1_000)

    def test_raises_when_there_are_no_reports(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                build_figures(Path(folder), Path(folder) / "images")


if __name__ == "__main__":
    unittest.main()
