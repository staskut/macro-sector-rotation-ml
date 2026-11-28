"""Append-only signal records for the forward test.

A backtest can always be rerun until it looks good. A forward test cannot, but
only if the record is written before the outcome exists and is never edited
afterwards. Everything here exists to make that property hold:

- one file per signal month, written once and never rewritten;
- the code commit that produced it, so the rule is pinned, not just the result;
- a snapshot of the inputs, because Yahoo restates history as dividends accrue
  and the feature values behind an old signal are otherwise unreproducible;
- a checksum binding the record to that snapshot.

A worker that places orders reads these files. It never writes them.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from sector_rotation.features.dataset import TARGET_COLUMNS
from sector_rotation.models.train import (
    HEADLINE_MODEL,
    LATEST_SIGNAL_MODELS,
    latest_predictions_by_model,
)

SCHEMA_VERSION = 1
LATEST_POINTER = "latest.json"
# A signal is only forward-looking while its execution date is still ahead.
# Execution is the next trading day, so a few days of slack covers a weekend
# or a holiday; beyond that the month was missed and must stay missed.
MAX_SIGNAL_AGE_DAYS = 5
# An input snapshot must not carry outcomes, even unknown ones.
EXCLUDED_FROM_SNAPSHOT = (*TARGET_COLUMNS, "future_rank", "entry_date", "exit_date")


class SignalError(RuntimeError):
    """Raised when a signal record cannot be produced safely."""


def code_commit() -> str:
    """Identify the exact rule that produced a signal."""

    env_commit = os.environ.get("GITHUB_SHA")
    if env_commit:
        return env_commit
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return completed.stdout.strip() or "unknown"


def recorded_signal_months(directory: Path) -> set[str]:
    """Return the signal months already written to disk."""

    if not directory.exists():
        return set()
    months: set[str] = set()
    for path in directory.glob("*.json"):
        if path.name == LATEST_POINTER:
            continue
        try:
            record = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        month = record.get("signal_month")
        if isinstance(month, str):
            months.add(month)
    return months


def feature_snapshot(
    model_table: pd.DataFrame,
    signal_date: pd.Timestamp,
) -> pd.DataFrame:
    """Return the input rows behind one signal date, without any targets."""

    frame = model_table.copy()
    frame["signal_date"] = pd.to_datetime(frame["signal_date"])
    rows = frame[frame["signal_date"] == signal_date]
    if rows.empty:
        raise SignalError(f"no model rows for signal date {signal_date.date()}")
    columns = [
        column for column in rows.columns if column not in EXCLUDED_FROM_SNAPSHOT
    ]
    return rows[columns].sort_values("ticker").reset_index(drop=True)


def build_signal_record(
    model_table: pd.DataFrame,
    model_names: tuple[str, ...] = LATEST_SIGNAL_MODELS,
    generated_at: datetime | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Rank the newest completed month and describe it as a frozen record."""

    rankings = latest_predictions_by_model(model_table, model_names)
    if rankings.empty:
        raise SignalError("no ranking could be produced")

    signal_date = pd.Timestamp(rankings["signal_date"].iloc[0])
    features = feature_snapshot(model_table, signal_date)
    moment = generated_at or datetime.now(UTC)

    models: dict[str, dict] = {}
    for model_name, group in rankings.groupby("model_name"):
        ordered = group.sort_values("predicted_rank")
        models[str(model_name)] = {
            "score_type": str(ordered["score_type"].iloc[0]),
            "selected": list(ordered.loc[ordered["selected_top3"], "ticker"]),
            "ranking": [
                {
                    "ticker": str(row.ticker),
                    "rank": int(row.predicted_rank),
                    "score": float(row.predicted_score),
                }
                for row in ordered.itertuples()
            ],
        }

    selections = [set(entry["selected"]) for entry in models.values()]
    record = {
        "schema_version": SCHEMA_VERSION,
        "signal_date": signal_date.date().isoformat(),
        "signal_month": str(rankings["signal_month"].iloc[0]),
        "generated_at": moment.isoformat(),
        "code_commit": code_commit(),
        "headline_model": HEADLINE_MODEL,
        "headline_selection": models.get(HEADLINE_MODEL, {}).get("selected", []),
        "agreed_by_every_model": sorted(set.intersection(*selections))
        if selections
        else [],
        "models": models,
        "execution_rule": (
            "Buy the headline selection in equal weight at the open of the next "
            "trading day after signal_date, hold until the next signal."
        ),
        "training_rule": (
            "Each model is refitted on every labelled row whose holding period "
            "ended on or before signal_date. No future row is used."
        ),
        "features_file": "",
        "features_sha256": "",
    }
    return record, features


def is_tradable(
    record: dict,
    as_of: datetime | None = None,
    max_age_days: int = MAX_SIGNAL_AGE_DAYS,
) -> bool:
    """Say whether a signal can still be acted on.

    Execution happens at the next trading day's open. Once that day has passed
    the prediction can no longer be traded, so recording it would add a row to
    the forward test that nobody could have followed. A missed month stays
    missed; backfilling one is how a forward test quietly becomes a backtest.
    """

    moment = as_of or datetime.now(UTC)
    signal_date = datetime.fromisoformat(record["signal_date"]).replace(tzinfo=UTC)
    return (moment - signal_date).days <= max_age_days


def write_signal(
    record: dict,
    features: pd.DataFrame,
    directory: Path,
    force: bool = False,
) -> Path | None:
    """Write a signal once. Returns None when that month is already recorded.

    Records are never overwritten. `force` only bypasses the already-recorded
    check for a month whose file does not exist, so a rerun cannot quietly
    rewrite history.
    """

    directory.mkdir(parents=True, exist_ok=True)
    month = record["signal_month"]
    destination = directory / f"{record['signal_date']}.json"
    if destination.exists():
        return None
    if not force and month in recorded_signal_months(directory):
        return None

    features_name = f"{record['signal_date']}_features.csv"
    features_text = features.to_csv(index=False)
    (directory / features_name).write_text(features_text)
    record = dict(record)
    record["features_file"] = features_name
    record["features_sha256"] = hashlib.sha256(
        features_text.encode("utf-8")
    ).hexdigest()

    payload = json.dumps(record, indent=2, sort_keys=True) + "\n"
    destination.write_text(payload)
    (directory / LATEST_POINTER).write_text(payload)
    return destination
