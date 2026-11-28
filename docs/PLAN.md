# Capstone Project Plan

## 1. Goal

Build an end-to-end machine-learning trading project that answers:

> Can price trends, economic conditions, and market factors predict which US
> stock sectors will perform best next month?

The system will rank sector ETFs once per month. It will invest in up to three
sectors and compare the result with holding the S&P 500 through `SPY`.

Iteration 1 is due on 28 November 2026. It must be clean, reproducible, and
complete before optional scoring features are added.

A reviewer should be able to download the data, rebuild the features, train the
models, run the simulation, and see the latest proposed trades.

## 2. Scope

### Main long-history universe

| ETF | Sector |
|---|---|
| `XLB` | Materials |
| `XLE` | Energy |
| `XLF` | Financials |
| `XLI` | Industrials |
| `XLK` | Technology |
| `XLP` | Consumer staples |
| `XLU` | Utilities |
| `XLV` | Health care |
| `XLY` | Consumer discretionary |

These nine ETFs have a common history starting near the end of 1998. `SPY` is
the benchmark.

### Recent-universe check

`XLRE` and `XLC` started later. A separate test will add them from 2019 onward.
This keeps the long-history comparison fair while covering the modern
11-sector market.

### Out of scope for the first release

- intraday or high-frequency trading;
- short selling, leverage, and options;
- live-money orders;
- promises that past simulation results will continue;
- creating one million rows only to earn a scoring point.

## 3. Trading decision

The model makes one decision after the final trading day of each month closes.

1. Build features using information available by that close.
2. Predict each eligible sector's return for the next holding period.
3. Rank sectors by predicted return.
4. Buy the top three at the following trading day's open.
5. Hold until the following monthly rebalance.
6. Reinvest gains and let unused cash earn the monthly risk-free return.

Using the following day's open makes the rule reproducible. It also stops the
simulation from trading at a price already used to create the signal. A
next-day-close version can be tested later as a robustness check.

## 4. Data sources

| Source | Data | Purpose |
|---|---|---|
| Yahoo Finance through `yfinance` | Adjusted daily prices and volume | Sector returns, trends, risk, and benchmark |
| FRED | Inflation, unemployment, rates, yield spread, industrial production | Economic conditions |
| Kenneth French Data Library | Market, size, value, profitability, investment, and momentum factors | Broader market style conditions |

Downloaded data stays outside Git. The project supports fresh-download and
cached-file modes.

Monthly economic and factor values will be delayed until they could have been
known. The first safe rule is to shift them by one full month. Exact release
dates can replace this rule later.

## 5. Combined model table

One row represents one sector at one month-end signal date:

```text
signal_date | ticker | price features | economic features | factor features | target
```

The main target is the sector return relative to `SPY` between two consecutive
execution dates:

```text
future_excess_return_1m = sector_future_return_1m - spy_future_return_1m
```

The raw sector return is kept as a second target and is always used to calculate
the real portfolio result.

The newest rows have no target. They create the current ranking.

## 6. Planned features

### Sector price and risk

- returns over 1, 3, 6, and 12 months;
- returns relative to `SPY` over 1, 3, 6, and 12 months;
- volatility over 1, 3, and 6 months;
- three-month downside volatility;
- maximum decline over 3, 6, and 12 months;
- distance from the 52-week high;
- price compared with 50-day and 200-day averages;
- 50-day average compared with the 200-day average;
- current volume compared with its three-month average;
- six-month correlation with `SPY`;
- six-month sensitivity to `SPY` movements;
- 14-day relative-strength index.

### Economic conditions

- annual inflation;
- unemployment level and three-month change;
- Federal Funds rate and three-month change;
- 10-year minus 2-year Treasury rate;
- annual industrial-production growth.

### Market factors

- market excess return;
- size, value, profitability, and investment factors;
- momentum factor.

Sector and month-of-year category columns are also included. Every feature has
a definition, a calculation, and a stated reason for inclusion in
[the data dictionary](DATA.md), which also records the delivered feature set.
That set grew beyond the list above to include volatility, rate, credit,
commodity, currency, and cross-sectional rank columns.

## 7. Exploration

The research will show:

- the target-return distribution by sector;
- which sectors most often enter the top three;
- correlations between features and future returns;
- feature values during inflation, rate, and volatility regimes;
- missing-data patterns;
- model success and failure by sector, year, and market condition.

## 8. Models

Baselines:

- `SPY` buy and hold;
- equal weight in every eligible sector;
- top-three sectors ranked by past six-month return.

Course models:

- decision-tree regression;
- random-forest regression.

Both predict the numeric next-month return. An optional classifier will predict
whether a sector will be in next month's top three. Its probability can be used
as a confidence filter.

XGBoost may be added after the full basic workflow works.

## 9. Model evaluation

Dates are never randomly mixed. The first research split is:

- training: 2000 through 2016;
- validation and tuning: 2017 through 2020;
- walk-forward final test: 2021 through the latest complete holding period.

All sector rows from the same month stay in the same split. Model settings are
selected using time-ordered validation and then frozen. During the final test,
the model is regularly retrained using only data that existed before each
prediction.

Measures include average prediction error, predicted-versus-actual sector rank,
top-three accuracy, and results by sector and market condition.

## 10. Trading simulations

The project will implement:

1. a fast simulation based on return columns;
2. an exact portfolio simulation that tracks cash, positions, trades, costs,
   and reinvested gains.

Strategies:

- simple momentum top three;
- model-predicted top three with equal weights;
- a risk-managed model with a confidence filter and smaller weights for more
  volatile sectors.

Results are compared with `SPY` and the equal-sector portfolio. Reports include
annual growth, volatility, risk-adjusted return, largest decline from a prior
high, rolling returns, trade count, and turnover. Trading-cost tests use several
values rather than one convenient assumption.

The real result will be reported even if the model does not beat `SPY`.

## 11. Automation

The final command-line workflow will support:

- `refresh`: download new observations and rebuild affected outputs;
- `cached`: use saved data for fast and repeatable review;
- an `as-of` date for historical reproduction;
- a monthly scheduled run;
- a latest-signal report with proposed trades.

The final demonstration notebook will call functions from Python modules. It
will not contain separate copies of the main logic.

## 12. IBKR paper-trading extension

In iteration 2, after the research simulation works, a separate adapter can:

- connect only to an IBKR paper account by default;
- read cash and current ETF positions;
- compare positions with target weights;
- create an order preview;
- optionally submit paper orders;
- record requested orders and simulated fills.

Preview mode, a paper-account check, and a maximum order value are required
safety controls. Live orders are not part of the first release.

## 13. Delivery phases

### Phase 1: Project foundation

- design documents;
- package and dependency setup;
- configuration;
- Yahoo price download and local storage;
- tests for configuration and price normalization.

Done when one command downloads a consistent price table and cached mode reads
it.

### Phase 2: Remaining data and combined table

- FRED downloader;
- French-factor downloader;
- monthly availability rules;
- unified monthly table;
- data-quality report.

Done when every model row contains only information available on its signal
date.

### Phase 3: Features and exploration

- price, risk, macro, and factor features;
- target construction;
- feature dictionary;
- exploration notebook.

Done when the model table is reproducible and checked for future-data leaks.

### Phase 4: Models

- baselines;
- time-based splits;
- decision tree and random forest;
- model tuning and result breakdowns.

Done when final-test predictions are saved without changing the test period.

### Phase 5: Trading simulation

- fast and exact simulations;
- transaction costs and reinvestment;
- comparison report and charts;
- failure analysis.

Done when both simulators agree under the same simple assumptions.

### Phase 6: Automation and final presentation

- full pipeline command;
- cached and refresh modes;
- latest-signal output;
- scheduled-run example;
- final notebook and reproducible README.

Done when a reviewer can follow the README from an empty data folder.

### Iteration 2: Bonuses

- XGBoost;
- IBKR paper adapter;
- monitoring dashboard;
- container and cloud schedule if time remains.

The first iteration models unused cash with the Kenneth French monthly
risk-free return. `BIL` may be used as a real paper-trading instrument in the
second iteration, but it is not required for the long historical test.

## 14. Expected grading coverage

| Area | Expected points |
|---|---:|
| Problem description | 4/4 |
| Data sources | 3/4 |
| Transformations and exploration | 3/3 |
| Modeling | 4-5/5 |
| Trading simulation | 6-7/8 |
| Automation | 4-5/5 |
| Bonus | 2-4/7 |

A realistic goal is about 26-31 points. This does not assume exceptional
profitability or subjective reviewer points.

## 15. Implementation status

Iteration 1 now includes:

- working downloads for Yahoo, FRED, and Kenneth French data;
- a 3,024-row combined sector-month table with about 90 feature columns;
- price, risk, volatility, rate, credit, commodity, currency, and factor
  features, plus cross-sectional sector ranks;
- next-open raw and relative-to-SPY targets;
- ridge, decision-tree, and random-forest annual walk-forward predictions;
- a top-three logistic classifier with a sector-identity ablation;
- momentum, equal-sector, and validation-chosen fixed-sector baselines;
- a monthly fractional-share simulation with turnover costs and reinvestment;
- a cost-sensitivity sweep at 0, 2, 5, 10, and 20 basis points;
- a tilt-against-timing decomposition that compares every strategy with a
  fixed-weight twin holding its own average sectors;
- SPY return, volatility, and decline comparisons;
- calendar-year results per strategy;
- latest completed-month signals;
- an executable end-to-end notebook;
- offline tests and a style check.

The main research conclusion so far is negative. Six of eight strategies would
have grown faster by freezing their average sector weights and never trading.
The only method that gains from monthly re-ranking gains 2.62 percentage points
a year with an ROC AUC of 0.54, which this test cannot separate from luck.

Deferred to iteration 2:

- exact whole-share cash and position accounting;
- hyperparameter search and feature-group experiments;
- the separate 11-sector recent-history test;
- exact historical macro release versions through ALFRED;
- risk-managed confidence filters;
- IBKR paper orders and a dashboard;
- incremental loading, scheduling, containerization, and cloud deployment.
