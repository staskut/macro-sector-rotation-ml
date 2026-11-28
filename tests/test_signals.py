import hashlib
import json
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from sector_rotation.signals import (
    SCHEMA_VERSION,
    SignalError,
    build_signal_record,
    feature_snapshot,
    is_tradable,
    recorded_signal_months,
    write_signal,
)
from tests.test_models import sample_model_table

MODELS = ("decision_tree", "logistic_top3")
MOMENT = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)


def build() -> tuple[dict, pd.DataFrame]:
    return build_signal_record(
        sample_model_table(), model_names=MODELS, generated_at=MOMENT
    )


class SignalRecordTests(unittest.TestCase):
    def test_record_describes_the_newest_completed_month(self) -> None:
        record, _ = build()

        self.assertEqual(record["schema_version"], SCHEMA_VERSION)
        self.assertEqual(record["signal_date"], "2022-02-28")
        self.assertEqual(record["generated_at"], MOMENT.isoformat())
        self.assertEqual(set(record["models"]), set(MODELS))
        self.assertEqual(len(record["headline_selection"]), 3)
        self.assertIn("code_commit", record)

    def test_snapshot_excludes_every_outcome_column(self) -> None:
        _, features = build()

        for column in (
            "future_return_1m",
            "future_excess_return_1m",
            "is_top3_next_month",
            "future_rank",
            "exit_date",
        ):
            self.assertNotIn(column, features.columns)
        self.assertIn("return_21d", features.columns)

    def test_snapshot_rejects_an_unknown_date(self) -> None:
        with self.assertRaises(SignalError):
            feature_snapshot(sample_model_table(), pd.Timestamp("1999-01-31"))


class TradableWindowTests(unittest.TestCase):
    def test_a_fresh_signal_is_tradable(self) -> None:
        record = {"signal_date": "2026-11-30"}

        self.assertTrue(
            is_tradable(record, datetime(2026, 12, 1, 9, tzinfo=UTC))
        )

    def test_a_signal_whose_execution_has_passed_is_not(self) -> None:
        record = {"signal_date": "2026-10-30"}

        self.assertFalse(
            is_tradable(record, datetime(2026, 11, 28, 12, tzinfo=UTC))
        )

    def test_a_weekend_does_not_expire_a_signal(self) -> None:
        record = {"signal_date": "2026-10-30"}

        self.assertTrue(
            is_tradable(record, datetime(2026, 11, 2, 13, tzinfo=UTC))
        )


class SignalWritingTests(unittest.TestCase):
    def test_writes_once_and_binds_the_snapshot(self) -> None:
        record, features = build()
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)

            written = write_signal(record, features, directory)

            self.assertIsNotNone(written)
            stored = json.loads(written.read_text())
            snapshot = (directory / stored["features_file"]).read_text()
            self.assertEqual(
                stored["features_sha256"],
                hashlib.sha256(snapshot.encode("utf-8")).hexdigest(),
            )
            self.assertEqual(
                json.loads((directory / "latest.json").read_text()), stored
            )
            self.assertEqual(recorded_signal_months(directory), {"2022-02"})

    def test_a_second_run_changes_nothing(self) -> None:
        record, features = build()
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            first = write_signal(record, features, directory)
            original = first.read_text()

            again = write_signal(record, features, directory)

            self.assertIsNone(again)
            self.assertEqual(first.read_text(), original)

    def test_force_cannot_rewrite_an_existing_month(self) -> None:
        record, features = build()
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            first = write_signal(record, features, directory)
            original = first.read_text()

            edited = dict(record)
            edited["headline_selection"] = ["ZZZ"]

            self.assertIsNone(write_signal(edited, features, directory, force=True))
            self.assertEqual(first.read_text(), original)

    def test_recorded_months_ignores_unreadable_files(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            (directory / "broken.json").write_text("{not json")

            self.assertEqual(recorded_signal_months(directory), set())

    def test_recorded_months_is_empty_without_a_directory(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(recorded_signal_months(Path(folder) / "missing"), set())


if __name__ == "__main__":
    unittest.main()
