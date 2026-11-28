import unittest

import pandas as pd

from sector_rotation.backtest.simulation import performance_summary, simulate_top_n
from sector_rotation.pipeline import benchmark_rows

PREDICTIONS = pd.DataFrame(
    {
        "signal_date": pd.to_datetime(
            ["2021-01-29"] * 3 + ["2021-02-26"] * 3 + ["2021-03-31"] * 3
        ),
        "ticker": ["A", "B", "C"] * 3,
        "predicted_excess_return": [0.3, 0.2, 0.1, 0.1, 0.3, 0.2, 0.2, 0.1, 0.3],
        "future_return_1m": [0.03, 0.02, 0.01, 0.00, 0.04, 0.02, 0.01, 0.00, 0.05],
        "spy_future_return_1m": [0.02] * 3 + [0.01] * 3 + [0.03] * 3,
        "rf": [0.001] * 9,
    }
)


class BenchmarkRowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.simulation = simulate_top_n(
            PREDICTIONS, strategy_name="model", top_n=2, cost_bps=5.0
        )

    def test_benchmark_row_matches_reported_benchmark_columns(self) -> None:
        summary = performance_summary(self.simulation)
        benchmark = performance_summary(benchmark_rows(self.simulation))

        self.assertAlmostEqual(benchmark["cagr"], summary["benchmark_cagr"])
        self.assertAlmostEqual(
            benchmark["total_return"], summary["benchmark_total_return"]
        )
        self.assertAlmostEqual(
            benchmark["annualized_volatility"],
            summary["benchmark_annualized_volatility"],
        )
        self.assertAlmostEqual(
            benchmark["sharpe_ratio"], summary["benchmark_sharpe_ratio"]
        )
        self.assertAlmostEqual(
            benchmark["max_drawdown"], summary["benchmark_max_drawdown"]
        )

    def test_benchmark_row_never_trades(self) -> None:
        benchmark = benchmark_rows(self.simulation)

        self.assertTrue((benchmark["turnover"] == 0.0).all())
        self.assertTrue((benchmark["trading_cost"] == 0.0).all())
        self.assertEqual(set(benchmark["holdings"]), {"SPY"})
        self.assertEqual(len(benchmark), len(self.simulation))

    def test_rejects_simulation_without_benchmark_column(self) -> None:
        with self.assertRaises(ValueError):
            benchmark_rows(self.simulation.drop(columns=["benchmark_return"]))


if __name__ == "__main__":
    unittest.main()
