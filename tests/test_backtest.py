import unittest

import pandas as pd

from sector_rotation.backtest.simulation import performance_summary, simulate_top_n


class BacktestTests(unittest.TestCase):
    def test_selects_top_names_and_applies_turnover_cost(self) -> None:
        predictions = pd.DataFrame(
            {
                "signal_date": pd.to_datetime(
                    ["2021-01-29"] * 3 + ["2021-02-26"] * 3
                ),
                "ticker": ["A", "B", "C", "A", "B", "C"],
                "predicted_excess_return": [0.3, 0.2, 0.1, 0.1, 0.3, 0.2],
                "future_return_1m": [0.03, 0.02, 0.01, 0.00, 0.04, 0.02],
                "spy_future_return_1m": [0.01] * 6,
                "rf": [0.001] * 6,
            }
        )

        result = simulate_top_n(
            predictions,
            strategy_name="test",
            top_n=2,
            cost_bps=10,
        )

        self.assertEqual(result.loc[0, "holdings"], "A,B")
        self.assertEqual(result.loc[1, "holdings"], "B,C")
        self.assertAlmostEqual(result.loc[0, "turnover"], 1.0)
        self.assertAlmostEqual(result.loc[1, "turnover"], 1.0)
        self.assertAlmostEqual(result.loc[0, "trading_cost"], 0.001)
        self.assertAlmostEqual(result.loc[0, "strategy_return"], 0.024)

        summary = performance_summary(result)
        self.assertEqual(summary["months"], 2.0)
        self.assertIn("max_drawdown", summary)
        self.assertIn("benchmark_max_drawdown", summary)
        self.assertIn("benchmark_sharpe_ratio", summary)

    def test_includes_every_name_tied_at_cutoff(self) -> None:
        predictions = pd.DataFrame(
            {
                "signal_date": pd.to_datetime(["2021-01-29"] * 4),
                "ticker": ["A", "B", "C", "D"],
                "predicted_excess_return": [0.2, 0.1, 0.1, 0.1],
                "future_return_1m": [0.04, 0.03, 0.02, 0.01],
                "spy_future_return_1m": [0.01] * 4,
            }
        )

        result = simulate_top_n(predictions, "ties", top_n=3, cost_bps=0)

        self.assertEqual(result.loc[0, "holdings"], "A,B,C,D")


if __name__ == "__main__":
    unittest.main()
