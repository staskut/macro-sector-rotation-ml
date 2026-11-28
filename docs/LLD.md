# Low-Level Design

## 1. Purpose

This document turns the high-level design into files, table shapes, functions,
commands, checks, and an implementation order.

## 2. Package layout

```text
config/project.toml
src/sector_rotation/
    config.py
    pipeline.py
    data/
        yahoo.py
        fred.py
        french.py
        storage.py
    features/
        prices.py
        macro.py
        target.py
        dataset.py
    models/
        split.py
        train.py
        predict.py
        evaluate.py
    strategy/
        weights.py
    backtest/
        vectorized.py
        portfolio.py
        metrics.py
    broker/
        ibkr.py
tests/
```

Only configuration, the pipeline, storage, and the Yahoo module are required
in Phase 1. Later files are added in the order listed in Section 14.

The delivered iteration-1 layout is narrower than the plan above. Price, macro,
and target code live together in `features/dataset.py`; splitting, training,
prediction, and evaluation live together in `models/train.py`; and the
vectorized simulation with its measurements lives in `backtest/simulation.py`,
beside `backtest/attribution.py`, which separates persistent sector tilt from
month-by-month timing. The `strategy/` and `broker/` packages and the exact
portfolio simulator in `backtest/portfolio.py` are not implemented yet. The
split above remains the target if these modules grow.

## 3. Configuration

`config/project.toml` is the committed default configuration.

```toml
[project]
name = "macro-sector-rotation-ml"

[universe]
core = ["XLB", "XLE"]
recent = ["XLRE", "XLC"]
benchmarks = ["SPY"]
defensive = []
volatility = ["^VIX"]

[data]
start = "1998-12-01"
end = ""
price_file = "data/raw/yahoo_prices.parquet"
```

An empty end date means the latest available date. Relative paths are resolved
from the repository root.

## 4. Raw Yahoo price table

File: `data/raw/yahoo_prices.parquet`

Key: `(date, ticker)`

| Column | Type | Rule |
|---|---|---|
| `date` | date/time | Trading date with no timezone |
| `ticker` | text | Uppercase configured symbol |
| `open` | number | Adjusted open |
| `high` | number | Adjusted high |
| `low` | number | Adjusted low |
| `close` | number | Adjusted close |
| `volume` | number | Daily volume |

Checks:

- at least one row exists;
- every requested ticker exists;
- `(date, ticker)` is unique;
- close is positive when present;
- dates and tickers are sorted;
- provider-specific index and column forms are removed.

## 5. Processed source tables

FRED:

```text
observation_date | available_date | series | value
```

`available_date` controls joins. The first implementation makes it the next
month. Exact release dates may replace this later.

Kenneth French factors:

```text
month | available_date | mkt_rf | smb | hml | rmw | cma | mom | rf
```

Percent values are stored as decimals. For example, 1.2 percent becomes 0.012.

## 6. Monthly model table

Key: `(signal_date, ticker)`

```text
signal_date
ticker
entry_date
exit_date
future_return_1m
future_excess_return_1m
is_top3_next_month
```

Feature names are descriptive, for example:

```text
return_21d
relative_return_126d
volatility_63d
max_drawdown_126d
price_to_sma_200d
inflation_yoy
yield_spread_10y_2y
factor_momentum
```

The target is empty for dates whose exit price is not yet available.

## 7. Phase 1 interfaces

Configuration:

```python
load_settings(path: Path) -> Settings
```

Yahoo:

```python
download_price_history(
    tickers: Sequence[str],
    start: str,
    end: str | None,
) -> pandas.DataFrame

normalize_yahoo_prices(
    raw: pandas.DataFrame,
    tickers: Sequence[str],
) -> pandas.DataFrame
```

The downloader imports `yfinance` only when called. Tests can check
normalization without a network request.

Storage:

```python
write_parquet(frame: pandas.DataFrame, path: Path) -> None
read_parquet(path: Path) -> pandas.DataFrame
```

Writing creates parent folders. A temporary file replaces the destination only
after a successful write.

Commands:

```text
sector-rotation check-config
sector-rotation prices --mode refresh
sector-rotation prices --mode cached
```

Each command accepts `--config`. The default is `config/project.toml`.

## 8. Feature calculations

```text
return_nd = close[t] / close[t-n] - 1
relative_return_nd = sector_return_nd - spy_return_nd
volatility_nd = standard_deviation(daily_returns over n days) * sqrt(252)
beta = covariance(sector returns, SPY returns) / variance(SPY returns)
```

For maximum decline, calculate the running high inside the lookback and find
the lowest value of `close / running_high - 1`.

All rolling calculations are grouped by ticker and sorted by date.

## 9. Signal and target timing

For month `M`:

1. `signal_date` is the final trading date of `M`.
2. Features use data ending at that close.
3. `entry_date` is the next trading date.
4. Execution price is that date's adjusted open.
5. `exit_date` is the next strategy execution date.
6. Raw return is `next_entry_open / entry_open - 1`.
7. The main target is sector raw return minus `SPY` raw return.

Training labels use future prices. Feature columns never do.

## 10. Model design

The first models are `DecisionTreeRegressor` and `RandomForestRegressor`.
Numeric and category columns are defined explicitly. Sector and calendar
categories are one-hot encoded. Missing values are filled using values learned
from the training period only.

Model validation groups rows by `signal_date`. No date can appear on both sides
of a split. Model settings are frozen after the 2017-2020 validation period.
The 2021-and-later test uses expanding walk-forward training: each prediction
uses only earlier labeled rows.

Saved predictions contain:

```text
signal_date | ticker | actual_return | predicted_return | split | model_name
```

## 11. Strategy design

```python
make_top_n_weights(predictions, top_n=3) -> DataFrame
```

Rules:

- sort predicted returns from highest to lowest;
- select up to three eligible sectors;
- give each selected sector equal weight;
- weights sum to at most one;
- keep the remainder as cash;
- do not trade a sector without a valid price.

The risk-managed version may add a minimum predicted return, a minimum
top-three probability, and smaller weights for more volatile sectors.

## 12. Exact simulation algorithm

For each execution date:

1. Value current cash and positions.
2. Read target weights created on the prior signal date.
3. Calculate target currency values.
4. Sell excess positions first.
5. Apply costs and update cash.
6. Buy required positions within available cash.
7. Save trades, positions, cash, and total value.

The simulator will support whole or fractional shares through a setting. Costs
are basis points of traded value with an optional minimum commission. Historical
unused cash earns the Kenneth French monthly risk-free return. `BIL` is reserved
for the optional broker iteration.

## 13. Test plan

Unit tests cover configuration and path resolution, duplicate tickers, Yahoo
column normalization, missing tickers, feature formulas, release delays,
targets, time splits, weights, and portfolio cash.

Integration tests cover cached sources through predictions and simulated
trades. A separate manual check uses live services. Unit tests do not depend on
Yahoo, FRED, or IBKR being available.

## 14. Implementation order

1. Configuration, Yahoo prices, storage, and commands.
2. FRED adapter and availability delay.
3. Kenneth French adapter and factor normalization.
4. Monthly price features and target.
5. Combined dataset and validation report.
6. Baselines and time split.
7. Decision tree and random forest.
8. Fast simulation and performance measures.
9. Exact portfolio simulation.
10. End-to-end notebook and scheduled command.
11. Iteration 2: optional XGBoost, dashboard, and IBKR paper adapter.

## 15. Definition of done

A reviewer can start with an empty `data/` folder, follow the README, reproduce
the final test results, and see the latest proposed sector allocation without
editing source code.
