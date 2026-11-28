import unittest

import numpy as np
import pandas as pd

from sector_rotation.models.train import (
    latest_predictions,
    latest_predictions_by_model,
    training_rows_available_as_of,
    walk_forward_predictions,
    walk_forward_top3_predictions,
)


def sample_model_table() -> pd.DataFrame:
    dates = list(pd.date_range("2010-01-31", "2022-02-28", freq="ME"))
    dates.append(pd.Timestamp("2022-03-15"))
    rows = []
    for date_number, date in enumerate(dates):
        for ticker_number, ticker in enumerate(("A", "B", "C", "D")):
            target = 0.001 * ticker_number + 0.0001 * date_number
            rows.append(
                {
                    "signal_date": date,
                    "signal_month": date.to_period("M"),
                    "exit_date": date + pd.offsets.MonthEnd(2),
                    "ticker": ticker,
                    "month_of_year": date.month,
                    "return_21d": 0.01 * ticker_number,
                    "future_return_1m": target + 0.01,
                    "spy_future_return_1m": 0.01,
                    "future_excess_return_1m": (
                        np.nan if date == dates[-1] else target
                    ),
                    "is_top3_next_month": (
                        pd.NA if date == dates[-1] else int(ticker_number >= 1)
                    ),
                    "rf": 0.001,
                }
            )
    return pd.DataFrame(rows)


class ModelTests(unittest.TestCase):
    def test_walk_forward_keeps_validation_and_test_separate(self) -> None:
        predictions = walk_forward_predictions(
            sample_model_table(),
            model_name="decision_tree",
        )

        self.assertEqual(set(predictions["split"]), {"validation", "test"})
        self.assertTrue(
            (
                predictions.loc[predictions["split"] == "validation", "signal_date"]
                <= pd.Timestamp("2020-12-31")
            ).all()
        )
        self.assertTrue(
            (
                predictions.loc[predictions["split"] == "test", "signal_date"]
                > pd.Timestamp("2020-12-31")
            ).all()
        )

    def test_latest_ranking_skips_partial_month(self) -> None:
        result = latest_predictions(sample_model_table(), "decision_tree")

        self.assertEqual(result["signal_date"].nunique(), 1)
        self.assertEqual(result["signal_date"].iloc[0], pd.Timestamp("2022-02-28"))
        self.assertEqual(result["selected_top3"].sum(), 3)

    def test_training_uses_only_labels_known_by_cutoff(self) -> None:
        frame = sample_model_table()
        frame["exit_date"] = frame["signal_date"] + pd.offsets.MonthEnd(2)

        result = training_rows_available_as_of(frame, "2021-01-01")

        self.assertTrue((result["exit_date"] <= pd.Timestamp("2021-01-01")).all())
        self.assertFalse((result["signal_date"] == pd.Timestamp("2020-12-31")).any())

    def test_latest_ranking_supports_the_classifier(self) -> None:
        result = latest_predictions(sample_model_table(), "logistic_top3")

        self.assertEqual(set(result["score_type"]), {"top3_probability"})
        self.assertTrue(result["predicted_score"].between(0, 1).all())
        self.assertEqual(result["selected_top3"].sum(), 3)

    def test_latest_ranking_reports_every_model(self) -> None:
        result = latest_predictions_by_model(
            sample_model_table(),
            model_names=("logistic_top3", "decision_tree"),
        )

        self.assertEqual(
            set(result["model_name"]), {"logistic_top3", "decision_tree"}
        )
        self.assertEqual(result["signal_date"].nunique(), 1)
        for _, group in result.groupby("model_name"):
            self.assertEqual(group["selected_top3"].sum(), 3)
            self.assertEqual(sorted(group["predicted_rank"])[0], 1)

    def test_top3_classifier_returns_probabilities(self) -> None:
        predictions = walk_forward_top3_predictions(sample_model_table())

        self.assertEqual(set(predictions["split"]), {"validation", "test"})
        self.assertTrue(predictions["predicted_top3_probability"].between(0, 1).all())


if __name__ == "__main__":
    unittest.main()
