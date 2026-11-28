"""Command-line entry point for the project workflow."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

from sector_rotation.config import Settings, load_settings
from sector_rotation.data.fred import build_monthly_macro_features, download_fred_data
from sector_rotation.data.french import download_french_factors
from sector_rotation.data.storage import read_parquet, write_parquet
from sector_rotation.data.yahoo import download_price_history
from sector_rotation.features.dataset import build_model_table

DEFAULT_CONFIG = Path("config/project.toml")
COST_LEVELS = (0.0, 2.0, 5.0, 10.0, 20.0)
DEFAULT_COST_BPS = 5.0
SIGNAL_DIRECTORY = "signals"


def _print_settings(settings: Settings) -> None:
    print(f"Project: {settings.project_name}")
    print(f"Project root: {settings.project_root}")
    print(f"Tickers ({len(settings.universe.all_tickers)}):")
    print(", ".join(settings.universe.all_tickers))
    print(f"Price range: {settings.data.start} to {settings.data.end or 'latest'}")
    print(f"Price file: {settings.data.price_file}")


def run_prices(settings: Settings, mode: str) -> None:
    """Download or load the configured Yahoo price table."""

    if mode == "refresh":
        prices = download_price_history(
            tickers=settings.universe.all_tickers,
            start=settings.data.start,
            end=settings.data.end,
        )
        write_parquet(prices, settings.data.price_file)
        action = "Downloaded and saved"
    else:
        prices = read_parquet(settings.data.price_file)
        action = "Loaded"

    print(f"{action} {len(prices):,} price rows")
    print(f"Date range: {prices['date'].min()} to {prices['date'].max()}")
    print(f"Tickers: {prices['ticker'].nunique()}")
    print(f"File: {settings.data.price_file}")


def load_sources(settings: Settings, mode: str) -> tuple[pd.DataFrame, ...]:
    """Download every source or read all three saved source tables."""

    if mode == "refresh":
        prices = download_price_history(
            settings.universe.all_tickers,
            settings.data.start,
            settings.data.end,
        )
        write_parquet(prices, settings.data.price_file)
        fred = download_fred_data(settings.data.start, settings.data.end)
        write_parquet(fred, settings.data.fred_file)
        factors = download_french_factors()
        write_parquet(factors, settings.data.factors_file)
    else:
        prices = read_parquet(settings.data.price_file)
        fred = read_parquet(settings.data.fred_file)
        factors = read_parquet(settings.data.factors_file)
    return prices, fred, factors


def run_data(settings: Settings, mode: str) -> None:
    prices, fred, factors = load_sources(settings, mode)
    print(f"Prices: {len(prices):,} rows -> {settings.data.price_file}")
    print(f"FRED: {len(fred):,} rows -> {settings.data.fred_file}")
    print(f"French factors: {len(factors):,} rows -> {settings.data.factors_file}")


def create_dataset(settings: Settings, mode: str) -> pd.DataFrame:
    prices, fred, factors = load_sources(settings, mode)
    macro = build_monthly_macro_features(fred)
    table = build_model_table(
        prices=prices,
        macro_features=macro,
        factors=factors,
        sector_tickers=settings.universe.core,
        benchmark=settings.universe.benchmarks[0],
    )
    write_parquet(table, settings.data.dataset_file)
    return table


def run_dataset(settings: Settings, mode: str) -> None:
    table = create_dataset(settings, mode)
    feature_count = len(
        [column for column in table if column not in {"signal_date", "ticker"}]
    )
    print(f"Model table: {len(table):,} rows and {feature_count} other columns")
    print(f"Date range: {table['signal_date'].min()} to {table['signal_date'].max()}")
    print(f"File: {settings.data.dataset_file}")


def _momentum_predictions(table: pd.DataFrame) -> pd.DataFrame:
    frame = table.dropna(
        subset=["future_excess_return_1m", "relative_return_126d"]
    ).copy()
    frame["signal_date"] = pd.to_datetime(frame["signal_date"])
    frame = frame[frame["signal_date"] > pd.Timestamp("2016-12-31")]
    columns = [
        "signal_date",
        "signal_month",
        "ticker",
        "future_return_1m",
        "spy_future_return_1m",
        "future_excess_return_1m",
        "rf",
    ]
    output = frame[[column for column in columns if column in frame.columns]].copy()
    output["predicted_excess_return"] = frame["relative_return_126d"]
    output["model_name"] = "momentum_6m"
    output["split"] = "validation"
    output.loc[
        output["signal_date"] > pd.Timestamp("2020-12-31"), "split"
    ] = "test"
    return output


def _equal_weight_predictions(table: pd.DataFrame) -> pd.DataFrame:
    frame = table.dropna(subset=["future_return_1m"]).copy()
    frame["signal_date"] = pd.to_datetime(frame["signal_date"])
    frame = frame[frame["signal_date"] > pd.Timestamp("2020-12-31")]
    columns = [
        "signal_date",
        "signal_month",
        "ticker",
        "future_return_1m",
        "spy_future_return_1m",
        "future_excess_return_1m",
        "rf",
    ]
    output = frame[[column for column in columns if column in frame.columns]].copy()
    output["predicted_excess_return"] = 0.0
    output["model_name"] = "equal_weight_all"
    output["split"] = "test"
    return output


def _validation_static_predictions(
    classifier_predictions: pd.DataFrame,
    top_n: int = 3,
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Pick a fixed sector group using validation data only."""

    validation = classifier_predictions[
        classifier_predictions["split"] == "validation"
    ]
    groups = []
    for _, month in validation.groupby("signal_date"):
        selected = month.nlargest(top_n, "predicted_top3_probability")
        groups.append(tuple(sorted(selected["ticker"])))
    if not groups:
        return pd.DataFrame(), ()

    tickers = Counter(groups).most_common(1)[0][0]
    output = classifier_predictions[
        classifier_predictions["split"] == "test"
    ].copy()
    output["predicted_excess_return"] = output["ticker"].isin(tickers).astype(float)
    output["model_name"] = "validation_static_top3"
    return output, tickers


def benchmark_rows(simulation: pd.DataFrame) -> pd.DataFrame:
    """Shape buy-and-hold `SPY` like a simulation so it joins every comparison.

    Every simulation already carries the benchmark return for its own months,
    so one strategy's rows are enough to rebuild the benchmark path. Turnover
    stays at zero, which keeps this row identical to the `benchmark_` columns
    reported beside every strategy.
    """

    required = {"signal_date", "benchmark_return", "risk_free_return"}
    missing = sorted(required.difference(simulation.columns))
    if missing:
        raise ValueError("simulation is missing columns: " + ", ".join(missing))

    frame = simulation[["signal_date", "benchmark_return", "risk_free_return"]].copy()
    frame["strategy_name"] = "spy_benchmark"
    frame["holdings"] = "SPY"
    frame["gross_return"] = frame["benchmark_return"]
    frame["turnover"] = 0.0
    frame["trading_cost"] = 0.0
    frame["strategy_return"] = frame["benchmark_return"]
    return frame.reset_index(drop=True)


def _yearly_returns(monthly: pd.DataFrame) -> pd.DataFrame:
    """Summarize each strategy and SPY return by calendar year."""

    if monthly.empty:
        return pd.DataFrame()
    monthly = monthly.copy()
    monthly["year"] = pd.to_datetime(monthly["signal_date"]).dt.year
    rows = []
    for (strategy_name, year), group in monthly.groupby(["strategy_name", "year"]):
        rows.append(
            {
                "strategy_name": strategy_name,
                "year": int(year),
                "months": len(group),
                "strategy_return": (1.0 + group["strategy_return"]).prod() - 1.0,
                "benchmark_return": (1.0 + group["benchmark_return"]).prod()
                - 1.0,
            }
        )
    return pd.DataFrame(rows)


def run_research(settings: Settings, mode: str) -> None:
    from sector_rotation.backtest.attribution import (
        holdings_frequency,
        tilt_decomposition,
    )
    from sector_rotation.backtest.significance import timing_significance
    from sector_rotation.backtest.simulation import (
        performance_summary,
        simulate_top_n,
    )
    from sector_rotation.models.train import (
        HEADLINE_MODEL,
        evaluate_predictions,
        evaluate_top3_predictions,
        latest_predictions_by_model,
        walk_forward_predictions,
        walk_forward_top3_predictions,
    )

    if mode == "refresh" or not settings.data.dataset_file.exists():
        table = create_dataset(settings, mode)
    else:
        table = read_parquet(settings.data.dataset_file)

    prediction_sets = [_momentum_predictions(table)]
    for model_name in ("ridge", "decision_tree", "random_forest"):
        prediction_sets.append(walk_forward_predictions(table, model_name))
    predictions = pd.concat(prediction_sets, ignore_index=True)
    model_metrics = evaluate_predictions(predictions)
    primary_classifier_predictions = walk_forward_top3_predictions(table)
    no_ticker_predictions = walk_forward_top3_predictions(
        table,
        include_ticker=False,
        model_name="logistic_top3_no_ticker",
    )
    classifier_predictions = pd.concat(
        [primary_classifier_predictions, no_ticker_predictions],
        ignore_index=True,
    )
    classification_metrics = evaluate_top3_predictions(classifier_predictions)
    static_predictions, static_tickers = _validation_static_predictions(
        primary_classifier_predictions
    )

    simulations = []
    strategy_rows = []
    cost_rows = []
    sector_returns = _equal_weight_predictions(table)
    extra_predictions = [
        classifier_predictions,
        sector_returns,
    ]
    if not static_predictions.empty:
        extra_predictions.append(static_predictions)
    simulation_predictions = pd.concat(
        [predictions, *extra_predictions],
        ignore_index=True,
    )
    for model_name, model_predictions in simulation_predictions.groupby("model_name"):
        test_predictions = model_predictions[model_predictions["split"] == "test"]
        top_n = len(settings.universe.core) if model_name == "equal_weight_all" else 3
        simulation = simulate_top_n(
            test_predictions,
            strategy_name=model_name,
            top_n=top_n,
            cost_bps=DEFAULT_COST_BPS,
        )
        if simulation.empty:
            continue
        simulations.append(simulation)
        strategy_rows.append(
            {"strategy_name": model_name, **performance_summary(simulation)}
        )
        for cost_bps in COST_LEVELS:
            cost_simulation = simulate_top_n(
                test_predictions,
                strategy_name=model_name,
                top_n=top_n,
                cost_bps=cost_bps,
            )
            cost_rows.append(
                {
                    "strategy_name": model_name,
                    "cost_bps": cost_bps,
                    **performance_summary(cost_simulation),
                }
            )

    if simulations:
        benchmark = benchmark_rows(simulations[0])
        benchmark_metrics = performance_summary(benchmark)
        strategy_rows.append(
            {"strategy_name": "spy_benchmark", **benchmark_metrics}
        )
        for cost_bps in COST_LEVELS:
            cost_rows.append(
                {
                    "strategy_name": "spy_benchmark",
                    "cost_bps": cost_bps,
                    **benchmark_metrics,
                }
            )

    strategy_metrics = pd.DataFrame(strategy_rows)
    if not strategy_metrics.empty:
        strategy_metrics = strategy_metrics.sort_values(
            "cagr", ascending=False
        ).reset_index(drop=True)

    monthly = (
        pd.concat(simulations, ignore_index=True) if simulations else pd.DataFrame()
    )
    frequency = holdings_frequency(monthly) if not monthly.empty else pd.DataFrame()
    tilt = (
        tilt_decomposition(monthly, sector_returns, cost_bps=DEFAULT_COST_BPS)
        if not monthly.empty
        else pd.DataFrame()
    )
    significance = (
        timing_significance(monthly, sector_returns)
        if not monthly.empty
        else pd.DataFrame()
    )

    reports = settings.data.results_dir
    reports.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(reports / "predictions.csv", index=False)
    model_metrics.to_csv(reports / "model_metrics.csv", index=False)
    classifier_predictions.to_csv(
        reports / "classification_predictions.csv",
        index=False,
    )
    classification_metrics.to_csv(
        reports / "classification_metrics.csv",
        index=False,
    )
    strategy_metrics.to_csv(reports / "strategy_metrics.csv", index=False)
    pd.DataFrame(cost_rows).to_csv(reports / "cost_sensitivity.csv", index=False)
    if not monthly.empty:
        monthly.to_csv(reports / "monthly_returns.csv", index=False)
    _yearly_returns(monthly).to_csv(reports / "yearly_returns.csv", index=False)
    frequency.to_csv(reports / "holdings_frequency.csv", index=False)
    tilt.to_csv(reports / "tilt_decomposition.csv", index=False)
    significance.to_csv(reports / "significance.csv", index=False)
    latest = latest_predictions_by_model(table)
    latest.to_csv(reports / "latest_signals.csv", index=False)

    print("Research run complete")
    print(model_metrics.to_string(index=False))
    print(classification_metrics.to_string(index=False))
    print(strategy_metrics.to_string(index=False))
    if not tilt.empty:
        print("\nTilt against timing (strategy minus its fixed-weight twin):")
        print(
            tilt[
                [
                    "strategy_name",
                    "actual_cagr",
                    "static_twin_cagr",
                    "timing_cagr_gap",
                    "largest_average_weight_ticker",
                    "largest_average_weight",
                    "effective_sector_count",
                ]
            ].to_string(index=False)
        )
    if not significance.empty:
        print("\nCould the timing gap be luck? (shuffled-month permutation test)")
        print(
            significance[
                [
                    "strategy_name",
                    "observed_timing_gap",
                    "null_standard_deviation",
                    "p_value",
                    "t_statistic",
                ]
            ].to_string(index=False)
        )
    if static_tickers:
        print("Validation-only fixed sectors: " + ", ".join(static_tickers))
    if not latest.empty:
        selected = latest[latest["selected_top3"]]
        print(f"\nLatest completed month: {latest['signal_month'].iloc[0]}")
        for model_name, group in selected.groupby("model_name"):
            print(f"  {model_name}: " + ", ".join(group["ticker"]))
        agreed = set.intersection(
            *(
                set(group["ticker"])
                for _, group in selected.groupby("model_name")
            )
        )
        print(
            "  every model agrees on: "
            + (", ".join(sorted(agreed)) if agreed else "nothing")
        )
        print(f"  headline model: {HEADLINE_MODEL}")
    print(f"Reports: {reports}")


def run_signal(settings: Settings, mode: str, force: bool = False) -> int:
    """Record the newest completed month's ranking, once.

    Safe to run every day. The month already on disk is never rewritten, so a
    delayed or repeated scheduled run cannot alter a prediction after the fact.
    """

    from sector_rotation.signals import (
        build_signal_record,
        is_tradable,
        write_signal,
    )

    if mode == "refresh" or not settings.data.dataset_file.exists():
        table = create_dataset(settings, mode)
    else:
        table = read_parquet(settings.data.dataset_file)

    record, features = build_signal_record(table)
    if not is_tradable(record):
        if not force:
            print(
                f"Signal for {record['signal_month']} can no longer be traded: "
                f"its execution date has passed. Skipping, because backfilling "
                f"a missed month would turn the forward test into a backtest."
            )
            print("Nothing written")
            return 0
        record["backfilled"] = True
        print("WARNING: recording a month whose execution date has passed")
    directory = settings.project_root / SIGNAL_DIRECTORY
    written = write_signal(record, features, directory, force=force)
    if written is None:
        print(f"Signal for {record['signal_month']} is already recorded")
        print("Nothing written")
        return 0

    print(f"Recorded signal for {record['signal_month']} ({record['signal_date']})")
    print(f"Headline model: {record['headline_model']}")
    print("Selection: " + ", ".join(record["headline_selection"]))
    print("Every model agrees on: " + (
        ", ".join(record["agreed_by_every_model"]) or "nothing"
    ))
    print(f"Code commit: {record['code_commit']}")
    print(f"File: {written}")
    return 0


def run_figures(settings: Settings) -> int:
    """Render the README charts from the saved reports."""

    from sector_rotation.figures import FIGURE_DIRECTORY, build_figures

    destination = settings.project_root / FIGURE_DIRECTORY
    written = build_figures(settings.data.results_dir, destination)
    for path in written:
        print(f"Wrote {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sector-rotation",
        description="Macro-aware sector-rotation research pipeline",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="path to the project TOML configuration",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("check-config", help="show and validate configuration")
    subparsers.add_parser("figures", help="render the README charts")

    prices_parser = subparsers.add_parser(
        "prices", help="download or read Yahoo price history"
    )
    prices_parser.add_argument(
        "--mode",
        choices=("refresh", "cached"),
        default="refresh",
        help="download new data or read the saved file",
    )
    for command, help_text in (
        ("data", "download or read all three data sources"),
        ("dataset", "build the combined monthly model table"),
        ("research", "run models, simulations, and latest ranking"),
        ("signal", "record the newest completed month for the forward test"),
    ):
        command_parser = subparsers.add_parser(command, help=help_text)
        command_parser.add_argument(
            "--mode",
            choices=("refresh", "cached"),
            default="cached",
            help="download new data or use saved source files",
        )
    signal_parser = subparsers.choices["signal"]
    signal_parser.add_argument(
        "--force",
        action="store_true",
        help="write a month that is missing even if another month exists",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config)

    if args.command == "check-config":
        _print_settings(settings)
        return 0
    if args.command == "figures":
        return run_figures(settings)
    if args.command == "prices":
        run_prices(settings, args.mode)
        return 0
    if args.command == "data":
        run_data(settings, args.mode)
        return 0
    if args.command == "dataset":
        run_dataset(settings, args.mode)
        return 0
    if args.command == "research":
        run_research(settings, args.mode)
        return 0
    if args.command == "signal":
        return run_signal(settings, args.mode, force=args.force)

    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
