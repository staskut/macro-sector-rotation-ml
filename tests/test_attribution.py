import unittest

import pandas as pd

from sector_rotation.backtest.attribution import (
    holdings_frequency,
    monthly_weights,
    tilt_decomposition,
)

SIMULATION = pd.DataFrame(
    {
        "signal_date": pd.to_datetime(["2021-01-29", "2021-02-26", "2021-03-31"]),
        "strategy_name": ["model"] * 3,
        "holdings": ["A,B", "A,B", "A,C"],
        "turnover": [1.0, 0.0, 0.5],
        "trading_cost": [0.0005, 0.0, 0.00025],
        "strategy_return": [0.0195, 0.03, 0.00975],
        "benchmark_return": [0.01, 0.01, 0.01],
        "risk_free_return": [0.0, 0.0, 0.0],
    }
)

SECTOR_RETURNS = pd.DataFrame(
    {
        "signal_date": pd.to_datetime(
            ["2021-01-29"] * 3 + ["2021-02-26"] * 3 + ["2021-03-31"] * 3
        ),
        "ticker": ["A", "B", "C"] * 3,
        "future_return_1m": [0.03, 0.01, -0.02, 0.04, 0.02, 0.00, 0.01, 0.03, 0.01],
        "spy_future_return_1m": [0.01] * 9,
        "rf": [0.0] * 9,
    }
)


class MonthlyWeightTests(unittest.TestCase):
    def test_splits_holdings_into_equal_weights(self) -> None:
        weights = monthly_weights(SIMULATION)

        self.assertEqual(len(weights), 6)
        self.assertAlmostEqual(weights["weight"].sum(), 3.0)
        first_month = weights[weights["signal_date"] == pd.Timestamp("2021-01-29")]
        self.assertAlmostEqual(first_month["weight"].sum(), 1.0)

    def test_rejects_frame_without_holdings(self) -> None:
        with self.assertRaises(ValueError):
            monthly_weights(SIMULATION.drop(columns=["holdings"]))


class HoldingsFrequencyTests(unittest.TestCase):
    def test_counts_months_and_average_weight(self) -> None:
        summary = holdings_frequency(SIMULATION).set_index("ticker")

        self.assertAlmostEqual(summary.loc["A", "share_of_months"], 1.0)
        self.assertAlmostEqual(summary.loc["B", "share_of_months"], 2.0 / 3.0)
        self.assertAlmostEqual(summary.loc["A", "average_weight"], 0.5)
        self.assertAlmostEqual(summary.loc["C", "average_weight"], 0.5 / 3.0)


class TiltDecompositionTests(unittest.TestCase):
    def test_compares_strategy_with_its_fixed_weight_twin(self) -> None:
        result = tilt_decomposition(SIMULATION, SECTOR_RETURNS, cost_bps=5.0)

        self.assertEqual(len(result), 1)
        row = result.iloc[0]
        self.assertEqual(row["strategy_name"], "model")
        self.assertEqual(row["largest_average_weight_ticker"], "A")
        self.assertAlmostEqual(row["largest_average_weight"], 0.5)
        self.assertAlmostEqual(
            row["timing_cagr_gap"], row["actual_cagr"] - row["static_twin_cagr"]
        )
        # Two sectors at 0.5 and one at 1/6 concentrate into fewer than three names.
        self.assertLess(row["effective_sector_count"], 3.0)

    def test_twin_matches_a_strategy_that_never_changes_holdings(self) -> None:
        steady = SIMULATION.copy()
        steady["holdings"] = "A,B"
        steady["turnover"] = [1.0, 0.0, 0.0]
        steady["trading_cost"] = [0.0005, 0.0, 0.0]
        steady["strategy_return"] = [0.0195, 0.03, 0.02]

        result = tilt_decomposition(steady, SECTOR_RETURNS, cost_bps=5.0)

        self.assertAlmostEqual(result.loc[0, "timing_cagr_gap"], 0.0, places=6)
        self.assertAlmostEqual(result.loc[0, "effective_sector_count"], 2.0)

    def test_rejects_returns_without_future_column(self) -> None:
        with self.assertRaises(ValueError):
            tilt_decomposition(
                SIMULATION, SECTOR_RETURNS.drop(columns=["future_return_1m"])
            )


if __name__ == "__main__":
    unittest.main()
