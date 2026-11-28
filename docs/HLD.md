# High-Level Design

## 1. Purpose

This document describes the main system parts and how data moves between them.
Implementation details are in [LLD.md](LLD.md).

## 2. Design goals

- Reproduce every result from source data.
- Prevent the model from seeing future information.
- Keep research, simulation, and broker actions separate.
- Support both fresh downloads and saved local data.
- Make paper trading safe and optional.
- Keep downloaded data and secrets out of Git.

## 3. System view

```text
Yahoo Finance      FRED      Kenneth French
      |               |              |
      +------- data collection ------+
                      |
               local raw storage
                      |
        clean, align, and delay releases
                      |
             monthly feature table
                      |
          train and compare models
                      |
               sector predictions
                      |
        +-------------+-------------+
        |                           |
 historical portfolio simulation   latest target weights
        |                           |
 performance report          paper-order preview / IBKR
```

## 4. Main components

### Configuration

Holds the ETF universe, dates, file paths, and later model and strategy
settings. Commands receive a configuration path instead of relying on hidden
notebook variables.

### Data collection

One adapter exists for each external source. An adapter returns a consistent
table and does not calculate model features. Provider-specific code stays in
one place.

### Local storage

Raw provider results and processed tables are saved as Parquet files. Parquet
keeps dates and numbers accurately and loads faster than CSV. These files are
ignored by Git.

### Data preparation

This layer cleans dates, changes daily series to monthly signal rows, applies
release delays, joins sources, and creates the future return target.

### Feature building

Feature functions use only observations available at the signal date. The same
functions are used for historical training and current predictions.

### Model training and prediction

The model layer creates time-based data splits, tunes settings, fits models,
and saves predictions. It does not decide portfolio weights.

### Strategy

The strategy layer turns predictions into target ETF weights. Top-three
selection, confidence rules, and risk sizing live here.

### Simulation

The fast simulator helps compare ideas. The exact simulator tracks cash,
positions, trades, costs, and portfolio value. Both consume the same target
weights.

### Reporting

Reports contain model results, strategy results, charts, and the latest
proposed trades.

### Broker adapter

The optional IBKR adapter receives target weights and returns an order preview
or paper-trade result. Model and strategy code never calls IBKR directly.

## 5. Main data flow

### Historical research run

1. Load configuration.
2. Download or read saved source data.
3. Validate each source table.
4. Build monthly features and targets.
5. Split dates into training, validation, and test periods.
6. Freeze model choices after validation and create walk-forward predictions.
7. Convert predictions into monthly target weights.
8. Run simulations.
9. Save measurements, trades, and charts.

### Monthly prediction run

1. Update each source through an `as-of` date.
2. Build the newest complete feature rows.
3. Load the approved model.
4. Rank eligible sectors.
5. Create target weights and an order preview.
6. Save a dated report.
7. Submit to IBKR paper trading only when explicitly enabled.

## 6. Storage areas

```text
data/raw/          Exact downloaded provider tables
data/processed/    Clean source tables and combined model table
artifacts/         Trained models and saved settings
reports/           Metrics, latest signals, trades, and figures
```

All four locations are replaceable outputs. Source code and configuration are
the permanent record.

## 7. External boundaries

Yahoo is used for research price history. Empty or incomplete responses stop
the run. FRED and Kenneth French provide slower monthly inputs. Their values are
aligned by availability date, not only the date printed on the observation.

IBKR is used only after a target portfolio exists. The first supported account
is a paper account. The adapter defaults to preview mode.

## 8. Safety and correctness

- Secrets come from environment variables or ignored local files.
- No credentials appear in notebooks, logs, or committed configuration.
- Live broker submission is off by default.
- A paper-account check is required before submission.
- Every historical feature has an availability rule.
- Training and test dates cannot overlap.
- Orders occur after the signal time.
- Historical orders use the next trading day's open.
- Unused cash earns the monthly risk-free rate in the historical simulation.
- Empty downloads, duplicate keys, and invalid prices stop the run.

## 9. Operations

The application is a command-line program. It can run manually, from a monthly
schedule, or later in a container. Each run logs its mode, date range, row
counts, output paths, and newest available date.

A permanent web service is not needed for this monthly capstone.

## 10. Important design choices

| Choice | Reason |
|---|---|
| Monthly decisions | Matches sector rotation and limits noise and trading |
| Nine ETFs for the main test | Gives one consistent long history |
| Separate recent 11-ETF test | Avoids pretending newer ETFs existed earlier |
| Long-form price table | Easy to validate, join, group, and extend |
| Time-based model splits | Random splits would leak future market periods |
| Walk-forward final test | Keeps the model current without using future data |
| Relative-return target | Matches the sector-ranking decision |
| Next-day-open execution | Matches when a month-end signal can first be traded |
| Separate strategy from model | The same predictions can test several rules |
| Broker adapter last | Paper execution should not block core research |
