import unittest

import numpy as np
import pandas as pd

from sector_rotation.backtest.significance import (
    permutation_timing_test,
    timing_significance,
)

MONTHS = pd.to_datetime(
    ["2021-01-29", "2021-02-26", "2021-03-31", "2021-04-30", "2021-05-31"]
)
TICKERS = ("A", "B", "C")
# Each month a different ticker is the clear winner.
RETURNS = np.array(
    [
        [0.10, 0.00, -0.05],
        [-0.05, 0.10, 0.00],
        [0.00, -0.05, 0.10],
        [0.10, -0.05, 0.00],
        [-0.05, 0.00, 0.10],
    ]
)


def returns_frame() -> pd.DataFrame:
    rows = []
    for row, date in enumerate(MONTHS):
        for column, ticker in enumerate(TICKERS):
            rows.append(
                {
                    "signal_date": date,
                    "ticker": ticker,
                    "future_return_1m": RETURNS[row, column],
                    "spy_future_return_1m": 0.01,
                    "rf": 0.0,
                }
            )
    return pd.DataFrame(rows)


def simulation_frame(holdings: list[str], strategy_name: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "signal_date": MONTHS,
            "strategy_name": strategy_name,
            "holdings": holdings,
            "strategy_return": 0.0,
            "benchmark_return": 0.01,
            "risk_free_return": 0.0,
        }
    )


class PermutationTimingTests(unittest.TestCase):
    def test_a_strategy_that_never_trades_cannot_show_timing(self) -> None:
        weights = np.tile([1.0, 0.0, 0.0], (len(MONTHS), 1))

        result = permutation_timing_test(weights, RETURNS, trials=500, seed=1)

        self.assertAlmostEqual(result["observed_timing_gap"], 0.0, places=12)
        self.assertAlmostEqual(result["null_standard_deviation"], 0.0, places=12)
        self.assertEqual(result["p_value"], 1.0)

    def test_perfect_foresight_beats_almost_every_shuffle(self) -> None:
        weights = np.zeros_like(RETURNS)
        weights[np.arange(len(MONTHS)), RETURNS.argmax(axis=1)] = 1.0

        result = permutation_timing_test(weights, RETURNS, trials=2_000, seed=1)

        self.assertGreater(result["observed_timing_gap"], 0.0)
        self.assertLess(result["p_value"], 0.1)
        self.assertGreater(result["t_statistic"], 1.0)

    def test_rejects_mismatched_shapes(self) -> None:
        with self.assertRaises(ValueError):
            permutation_timing_test(np.zeros((4, 3)), RETURNS, trials=10)

    def test_rejects_a_single_month(self) -> None:
        with self.assertRaises(ValueError):
            permutation_timing_test(RETURNS[:1], RETURNS[:1], trials=10)


class TimingSignificanceTests(unittest.TestCase):
    def test_reports_one_row_per_strategy(self) -> None:
        steady = simulation_frame(["A"] * 5, "steady")
        timing = simulation_frame(["A", "B", "C", "A", "C"], "foresight")
        simulations = pd.concat([steady, timing], ignore_index=True)

        result = timing_significance(
            simulations, returns_frame(), trials=1_000, seed=1
        ).set_index("strategy_name")

        self.assertEqual(set(result.index), {"steady", "foresight"})
        self.assertEqual(result.loc["steady", "p_value"], 1.0)
        self.assertAlmostEqual(
            result.loc["steady", "observed_timing_gap"], 0.0, places=12
        )
        self.assertLess(result.loc["foresight", "p_value"], 0.2)
        self.assertEqual(result.loc["foresight", "months"], 5.0)

    def test_rejects_returns_without_future_column(self) -> None:
        with self.assertRaises(ValueError):
            timing_significance(
                simulation_frame(["A"] * 5, "steady"),
                returns_frame().drop(columns=["future_return_1m"]),
                trials=10,
            )


if __name__ == "__main__":
    unittest.main()
