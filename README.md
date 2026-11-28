# Macro-Aware Sector Rotation with Machine Learning

A capstone project testing whether price trends, economic conditions, and
market factors can predict which US stock sectors will perform best next month.

At each month end the system ranks nine sector ETFs and buys the best three at
the next day's open, holding until the next rebalance. Everything is compared
with holding the S&P 500 through `SPY`.

**The headline result is negative, and it is reported as such.** The best
strategy beat `SPY` by 4.93 percentage points a year in the untouched test
window, but a permutation test puts the odds of that happening by chance at
about one in seven. The project's contribution is the measurement, not a
profitable strategy.

![Growth of $1 under each strategy](docs/images/equity_curves.png)

---

## Evaluation guide

Everything needed to assess this project is in this file. Detail documents are
linked where they add depth, but no section below depends on reading them.

| Criterion | Section | Code |
|---|---|---|
| Problem description | [1. Problem](#1-problem) | — |
| Data sources | [2. Data sources](#2-data-sources) | [data/](src/sector_rotation/data) |
| Transformations and exploration | [3. Features](#3-features-and-transformations), [4. Exploration](#4-exploration) | [features/dataset.py](src/sector_rotation/features/dataset.py) |
| Modeling | [5. Models and validation](#5-models-and-validation) | [models/train.py](src/sector_rotation/models/train.py) |
| Trading simulation | [6. Trading simulation](#6-trading-simulation) | [backtest/](src/sector_rotation/backtest) |
| Results | [7. Results](#7-results) | `reports/` |
| Automation | [9. Automation](#9-automation) | [pipeline.py](src/sector_rotation/pipeline.py), [signal.yml](.github/workflows/signal.yml) |
| Bonus work | [8. Is the result real?](#8-is-the-result-real), [10. Forward test](#10-forward-test) | [significance.py](src/sector_rotation/backtest/significance.py), [signals.py](src/sector_rotation/signals.py) |
| Reproducibility | [11. Reproducing everything](#11-reproducing-everything) | — |
| Honest limitations | [12. Limitations](#12-limitations) | — |

Detail documents: [project plan](docs/PLAN.md) ·
[data dictionary](docs/DATA.md) · [forward test protocol](docs/FORWARD_TEST.md) ·
[high-level design](docs/HLD.md) · [detailed design](docs/LLD.md)

![Pipeline](docs/images/pipeline.svg)

---

## 1. Problem

**Research question.** Can price trends, economic conditions, and market
factors predict which US stock sectors will outperform next month?

**Why sectors.** Sector returns disperse widely while sharing one market
factor, so a correct ordering is worth something even when the market direction
is unknown. Monthly decisions suit the pace at which macro conditions change
and keep trading costs bounded.

**The decision.** Once per month, after the final trading day closes:

1. build features from information available at that close;
2. predict each sector's next-month return relative to `SPY`;
3. rank the nine sectors;
4. buy the top three in equal weight at the next trading day's open;
5. hold until the next monthly rebalance, with unused cash earning the
   risk-free rate.

Executing at the next open rather than the signal close matters: it stops the
simulation trading at a price that helped build the signal.

**Universe.** Nine SPDR sector ETFs with a common history from late 1998:

`XLB` materials · `XLE` energy · `XLF` financials · `XLI` industrials ·
`XLK` technology · `XLP` staples · `XLU` utilities · `XLV` health care ·
`XLY` discretionary

`XLRE` and `XLC` are downloaded but excluded: they launched in 2015 and 2018,
and including them would either shorten the test or pretend they existed
earlier. `SPY` is the benchmark and `^VIX` supplies a market-state feature.

**Target.** `future_excess_return_1m` — the sector's return between two
consecutive execution opens, minus `SPY`'s return over the identical window.
The raw return is kept separately because the portfolio result must be computed
in real money.

**Out of scope.** Intraday trading, short selling, leverage, options, live
orders, and any claim that past simulation results will continue.

---

## 2. Data sources

Three sources, none requiring an API key or an account.

| Source | Access | Rows | Span | Provides |
|---|---|---:|---|---|
| Yahoo Finance | `yfinance` | 91,572 | 1998-12 → 2026-11 | Daily adjusted prices and volume for 13 tickers |
| FRED | Public CSV endpoint | 17,671 | 1919-01 → 2026-11 | Twelve economic and market series |
| Kenneth French Data Library | Public ZIP | 759 | 1963-07 → 2026-09 | Five-factor and momentum monthly returns |

Prices are downloaded with `auto_adjust=True`, so closes are split- and
dividend-adjusted total-return series, and opens are adjusted on the same basis
— which matters because the simulation buys at the open.

**FRED series.** `CPIAUCSL` inflation · `UNRATE` unemployment · `FEDFUNDS`
policy rate · `T10Y2Y` yield curve · `INDPRO` industrial production · `DGS10`
and `DGS2` Treasury yields · `DFII10` real yield · `BAA10Y` credit spread ·
`NFCI` financial conditions · `DCOILWTICO` oil · `DTWEXBGS` dollar index.

Each adapter separates downloading from parsing, so the parser can be tested
against fixture text with no network. Validation happens at the edge: duplicate
date-ticker rows, non-positive prices, and empty responses all stop the run
rather than silently producing wrong features.

Downloaded data is not committed. Every column is defined in the
[data dictionary](docs/DATA.md).

---

## 3. Features and transformations

The combined table is **3,024 rows × 97 columns** — one row per sector per
month-end, nine sectors across 336 months from December 1998 to November 2026.
Of those columns, **82 are model inputs**: 80 numeric and 2 categorical.

| Group | Count | Examples |
|---|---:|---|
| Trend and relative strength | 9 | Returns over 1/3/6/12 months, the same minus `SPY`, 14-day RSI |
| Risk and drawdown | 8 | Volatility over 1/3/6 months, downside volatility, rolling max drawdown, beta and correlation to `SPY` |
| Price location and flow | 6 | Distance from the 52-week high, price against the 50- and 200-day averages, their crossover, volume against its average |
| Market state | 5 | `SPY` return and volatility, `VIX` level, change, and 252-day percentile |
| Cross-sectional ranks | 23 | Each sector feature's percentile rank among the nine that month |
| Economic conditions | 23 | Inflation, unemployment, policy rate, yield curve, real yield, credit spread, financial conditions, oil, dollar — levels and 3-month changes |
| Market factors | 6 | `mkt_rf`, `smb`, `hml`, `rmw`, `cma`, momentum |
| Categorical | 2 | Sector identity, month of year |

Two design choices are worth singling out.

**Cross-sectional ranks exist because the decision is comparative.** A 6%
six-month return means something different in 2009 than in 2017, but "strongest
of nine sectors" means the same in both. Ranks are bounded, which removes
outliers and the long-run drift in volatility.

**Market-state and factor columns are constant within a month**, so they cannot
by themselves reorder sectors. They are only useful in combination — letting a
tree behave differently in a calm market than a stressed one.

### Keeping future information out

![Time splits and lags](docs/images/temporal_split.svg)

This is the part most worth checking, so the rules are explicit:

- features use only data up to the month-end close;
- macro and factor values are tagged `available_month = reference month + 1` and
  joined on that key, so the delay is part of the join rather than a shift
  applied afterwards;
- returns run open-to-open from the first trading day of the next month, and are
  labelled with the *previous* month, so a target can never be measured at a
  price that built its own signal;
- training rows are filtered on **`exit_date`**, not signal date — a December
  signal has no known label until its holding period closes in February;
- imputation and scaling sit inside the model pipeline, so each walk-forward
  block fits its own medians and no future statistic leaks backwards;
- every join is validated `one_to_one` or `many_to_one` and raises rather than
  silently fanning out rows.

The one-month delay is conservative in two different ways. For released
statistics like CPI it reflects real publication lag. For daily series like
Treasury yields it *discards* information that was genuinely observable at the
close. That trade is deliberate: it removes any argument about leakage.

---

## 4. Exploration

The [research notebook](notebooks/01_end_to_end_research.ipynb) calls the
package's functions rather than duplicating logic, and covers:

- target distribution by sector;
- walk-forward prediction quality per model and split;
- strategy equity curves against `SPY`;
- classifier discrimination (ROC AUC, Brier score);
- the tilt-against-timing decomposition and its significance;
- how often each strategy held each sector;
- trading-cost sensitivity at five levels;
- calendar-year returns;
- the latest ranking from every model.

An executed copy with all outputs is committed at
[reports/01_end_to_end_research.executed.ipynb](reports/01_end_to_end_research.executed.ipynb).

Missing-data patterns are documented in the [data dictionary](docs/DATA.md):
rolling-window warm-up before December 1999, `DFII10` starting in 2003 (14.9%
missing), and `DTWEXBGS` starting in 2006 (up to 29.2%). Missing values are
never filled in the stored table — only inside each training block, with a
missing-value indicator so a model can distinguish "near the median" from
"this market did not exist yet".

---

## 5. Models and validation

### Splits

Dates are never shuffled, and all nine sectors from one month stay together.

| Split | Signal months | Months | Rows | Use |
|---|---|---:|---:|---|
| Training | 1998-12 → 2016-10 | 215 | 1,935 | Initial fit |
| Validation | 2017-01 → 2020-12 | 48 | 432 | Choosing and freezing settings |
| Test | 2021-01 → 2026-09 | 69 | 621 | Untouched walk-forward evaluation |

Training stops at October 2016 rather than December because of the `exit_date`
filter: the November and December 2016 signals had not finished their holding
periods by the cutoff, so their labels did not exist yet. That two-month trim
is the leakage rule showing up in the row counts.

Model settings were frozen on validation before the test period was scored.
During the test, each model is refitted every January using only rows whose
holding period had already ended.

### What is compared

Nine strategies, all scored by the same simulator. They differ only in how they
produce a ranking score.

| Name | Type | Ranking score |
|---|---|---|
| `spy_benchmark` | Baseline | None — buy and hold `SPY` |
| `equal_weight_all` | Baseline | None — hold all nine equally |
| `momentum_6m` | Baseline | Six-month return minus `SPY`'s |
| `ridge` | Regression | Predicted excess return |
| `decision_tree` | Regression | Predicted excess return |
| `random_forest` | Regression | Predicted excess return |
| `logistic_top3` | Classifier | Probability of finishing top three |
| `logistic_top3_no_ticker` | Ablation | Same, without sector identity |
| `validation_static_top3` | Control | Fixed basket chosen on validation |

**The top-three classifier** asks a different question from the regressions.
Rather than predicting *how much* a sector will beat `SPY` by, it predicts the
probability it finishes in the top three — target `is_top3_next_month`, exactly
three positives per nine rows, fitted with strong regularisation (`C=0.1`) and
balanced class weights. The reason is that the portfolio only needs an ordering;
a regression spends most of its capacity on return magnitudes that are mostly
noise.

**The ablation and the control exist to attack that model.**
`logistic_top3_no_ticker` removes sector identity: if the result survives, the
model learned about conditions; if it collapses, it learned that certain sectors
were good in this period. `validation_static_top3` freezes the basket the
classifier most often chose during validation (`XLE`, `XLP`, `XLU`) and makes no
further decisions — a strategy that cannot possibly have timing skill.

### Prediction quality

| Model | Split | MAE | Rank correlation | Top-3 precision |
|---|---|---:|---:|---:|
| `decision_tree` | test | 0.0341 | +0.022 | 0.330 |
| `random_forest` | test | 0.0341 | −0.018 | 0.319 |
| `ridge` | test | 0.0357 | −0.046 | 0.333 |
| `momentum_6m` | test | 0.0885 | −0.061 | 0.324 |

| Classifier | Split | ROC AUC | Brier | Rank correlation |
|---|---|---:|---:|---:|
| `logistic_top3` | validation | **0.494** | 0.269 | −0.073 |
| `logistic_top3` | test | 0.539 | 0.254 | +0.010 |
| `logistic_top3_no_ticker` | validation | 0.490 | 0.271 | −0.089 |
| `logistic_top3_no_ticker` | test | 0.531 | 0.254 | −0.006 |

**No model demonstrates reliable monthly ranking skill.** Rank correlations sit
near zero or below it, and the classifier's validation AUC of 0.494 is slightly
*worse* than chance. Random guessing would give a top-three precision of 0.333;
every model lands near that.

---

## 6. Trading simulation

[`simulate_top_n`](src/sector_rotation/backtest/simulation.py) walks months in
order, carrying previous weights so turnover is the L1 distance between
consecutive weight vectors:

```text
turnover     = Σ |weight_now − weight_before|
trading_cost = turnover × cost_bps / 10,000
```

Positions are equal-weighted, fractional shares are assumed, gains are
reinvested, and uninvested cash earns the Kenneth French monthly risk-free
rate. Reported measures: total and annualised return, volatility, Sharpe ratio,
maximum drawdown, average turnover, and the same figures for the benchmark.

Costs are tested at **0, 2, 5, 10, and 20 basis points** rather than one
convenient assumption, with 5 bps used for headline numbers. `SPY` appears as a
measured row with zero turnover, not only as comparison columns.

**One mechanical detail affects the comparison.** The simulator keeps every
sector tied at the third-place cutoff. Tree predictions contain many identical
values, so `decision_tree` held an average of **8.3 sectors** a month rather
than three — it is not really a top-three strategy, which is why its turnover
is low and its result sits near the equal-weight portfolio. Every other
strategy holds exactly three; `equal_weight_all` holds nine.

---

## 7. Results

Cached results, 69 monthly decisions from January 2021 through September 2026,
at 5 bps per unit of turnover.

| Strategy | Report name | Annual growth | Largest decline | Sharpe | Turnover |
|---|---|---:|---:|---:|---:|
| Top-three classifier | `logistic_top3` | 19.57% | −8.74% | 1.13 | 87% |
| Classifier, no sector identity | `logistic_top3_no_ticker` | 16.31% | −13.26% | 0.90 | 90% |
| Fixed sectors from validation | `validation_static_top3` | 16.16% | −10.31% | 0.90 | 1% |
| **`SPY` benchmark** | `spy_benchmark` | **14.64%** | **−23.31%** | **0.81** | **0%** |
| Equal weight, all sectors | `equal_weight_all` | 14.42% | −14.99% | 0.85 | 1% |
| Decision tree | `decision_tree` | 13.79% | −14.48% | 0.79 | 18% |
| Random forest | `random_forest` | 12.26% | −19.07% | 0.62 | 107% |
| Six-month momentum | `momentum_6m` | 9.53% | −11.62% | 0.48 | 60% |
| Ridge | `ridge` | 9.21% | −13.81% | 0.46 | 80% |

Three strategies beat `SPY`; five do not. The classifier leads — but the
measurements in section 5 give it no demonstrated ranking skill, which is the
tension the rest of this section resolves.

### Tilt against timing

Each strategy is compared with a **fixed-weight twin** holding its own average
sectors for the whole test, never reacting to a prediction. The difference is
what monthly re-ranking added.

| Strategy | Annual growth | Fixed-weight twin | Timing difference |
|---|---:|---:|---:|
| Top-three classifier | 19.57% | 16.95% | **+2.62%** |
| Fixed sectors from validation | 16.16% | 16.16% | 0.00% |
| Equal weight, all sectors | 14.42% | 14.42% | 0.00% |
| Classifier, no sector identity | 16.31% | 16.50% | −0.19% |
| Decision tree | 13.79% | 14.02% | −0.23% |
| Random forest | 12.26% | 14.56% | −2.30% |
| Ridge | 9.21% | 14.66% | −5.45% |
| Six-month momentum | 9.53% | 16.38% | −6.86% |

**Six of eight strategies would have grown faster by freezing their own average
weights on day one and never trading again.** Momentum and ridge give up more
than five points a year to their own monthly decisions.

The classifier is the only method that gains. Its 4.93-point lead over `SPY`
splits into roughly 2.31 points from a favourable average sector mix and 2.62
points from varying that mix over time — so the timing half is the larger one.
It does carry a persistent tilt, holding `XLE` in 80% of months and `XLU` in
73% against a neutral 11% each, but calling the result *mostly* tilt would be
wrong.

The two zero rows are the method checking itself: a strategy that never changes
holdings must equal its own twin, and both do. The twin is a diagnostic, not a
tradable rule — its weights come from realised test-period holdings, so it
could not have been built in advance. `validation_static_top3` at 16.16% is the
fairer tradable control.

### Latest ranking, and how much the models disagree

For the newest completed month, October 2026, the four models produce three
different baskets:

| Model | Top three |
|---|---|
| Top-three classifier (headline) | `XLY`, `XLU`, `XLK` |
| Random forest | `XLP`, `XLU`, `XLK` |
| Ridge | `XLK`, `XLI`, `XLP` |
| Decision tree | all nine, through ties |

They agree on `XLK` and nothing else. `reports/latest_signals.csv` reports all
of them rather than one, because the evidence above does not justify letting a
single model speak for the project — and the disagreement is itself a finding
worth seeing.

### Cost sensitivity

![Annual growth as trading costs rise](docs/images/cost_sensitivity.png)

The classifier earns 20.19% a year at zero cost and 17.73% at 20 bps. `SPY` is
a flat 14.64% line through the sweep, which makes exposure easy to read: at
20 bps the no-ticker classifier falls to 14.45% and drops *below* the
benchmark, while the two low-turnover strategies barely move.

---

## 8. Is the result real?

A backtest can be rerun until it looks good, so the encouraging timing gap is
tested directly against chance.

**The null hypothesis:** a strategy's baskets carry no information about *when*
they were chosen. Shuffling which month each basket applies to preserves the
exact baskets, their concentration, and the average weights — leaving the twin
unchanged and destroying only the timing. 20,000 shuffles per strategy.

![What monthly re-ranking added, against the noise it must clear](docs/images/tilt_against_timing.png)

| Strategy | Timing gap | Null spread | p-value | t |
|---|---:|---:|---:|---:|
| Top-three classifier | +3.23% | 3.11% | **0.139** | 1.16 |
| Classifier, no sector identity | +0.42% | 3.07% | 0.421 | 0.19 |
| Decision tree | −0.12% | 0.83% | 0.561 | −0.09 |
| Random forest | −1.59% | 3.37% | 0.651 | −0.41 |
| Ridge | −4.94% | 3.34% | 0.925 | −1.44 |
| Six-month momentum | −6.47% | 3.67% | 0.958 | −1.64 |

(Gross of costs, hence 3.23% rather than the 2.62% reported after costs.)

**About one shuffle in seven beats the classifier's real ordering.** At
p = 0.139 the gain cannot be separated from chance, and the one-standard-error
band on the annualised timing effect, 2.83% ± 2.44%, includes zero. In the
chart above, its bar sits inside the grey null band.

This is a failure to reject, not proof of absence. The point estimate is
positive and sits at the 86th percentile of the null. But the null's spread is
3.11 points against an observed 3.23, so a gap near 5 points would be needed
for significance here. **Sixty-nine months cannot separate a modest real effect
from noise.**

Two further cautions no p-value captures:

1. The classifier's **validation AUC was 0.494** — below chance. Its apparent
   skill exists only in the test window.
2. That window was examined repeatedly while the method was built, across eight
   strategies. The best of several noisy results looking convincing is exactly
   what this setting produces.

---

## 9. Automation

### Command line

```bash
sector-rotation check-config              # validate settings and paths
sector-rotation prices  --mode refresh    # Yahoo only
sector-rotation data    --mode refresh    # all three sources
sector-rotation dataset --mode cached     # build the model table
sector-rotation research --mode cached    # models, simulations, reports
sector-rotation figures                   # render the charts in this README
sector-rotation signal  --mode cached     # record a forward-test signal
```

`--mode refresh` downloads; `--mode cached` reads saved files and needs no
network, so every result is reproducible offline after one download. Settings
live in [config/project.toml](config/project.toml) — universe, date range, and
output paths — and are validated on load (duplicate tickers, missing sections,
and bad paths all raise).

### Generated reports

| File | Contents |
|---|---|
| `predictions.csv` | Walk-forward regression predictions |
| `model_metrics.csv` | MAE, rank correlation, top-3 precision and recall |
| `classification_predictions.csv` | Top-three probabilities |
| `classification_metrics.csv` | ROC AUC, Brier score |
| `strategy_metrics.csv` | After-cost strategy measures, including `SPY` |
| `monthly_returns.csv` | Monthly holdings, turnover, costs, equity |
| `yearly_returns.csv` | Calendar-year results per strategy |
| `cost_sensitivity.csv` | Every strategy at five cost levels |
| `holdings_frequency.csv` | How often each sector was held |
| `tilt_decomposition.csv` | Tilt against timing per strategy |
| `significance.csv` | Permutation p-value per timing gap |
| `latest_signals.csv` | Newest completed month, one ranking per model |

Every chart in this README is generated from those files by
`sector-rotation figures`, so the pictures can be checked against the numbers
rather than trusted.

### Scheduled runs

[`.github/workflows/signal.yml`](.github/workflows/signal.yml) runs every
weekday at 23:30 UTC. It runs daily rather than monthly on purpose: GitHub's
scheduled runs can be delayed or skipped under load, and a monthly cron that
misses its slot loses the month. The command itself decides whether a new
completed month exists and writes nothing otherwise, so daily runs are
idempotent and a failed download simply retries tomorrow.

---

## 10. Forward test

The backtest cannot settle this question, so a forward test is running. Its
records are the only artifacts in this repository that are committed rather
than generated.

Each signal writes `signals/<date>.json` plus a feature snapshot, carrying:

- the **code commit** that produced it, pinning the rule and not just the result;
- the full ranking from **every** model, with a `score_type` so a probability is
  never mistaken for a return;
- a **SHA-256** binding the record to the inputs behind it — necessary because
  Yahoo restates history as dividends accrue, which would otherwise make an old
  prediction unauditable;
- the frozen execution and training rules, restated inside every record.

**Records are append-only.** `write_signal` cannot overwrite an existing month,
and a signal whose execution date has already passed is refused outright —
backfilling a missed month is how a forward test quietly becomes a backtest. A
gap in the record is more honest than an invented month.

**Order placement is deliberately outside this repository.** IBKR requires a
persistently authenticated gateway with two-factor authentication; an ephemeral
runner cannot provide one. A worker on a machine running IB Gateway polls
`signals/latest.json` instead, so GitHub never holds broker credentials and a
failure there cannot corrupt the research record. Full protocol in
[docs/FORWARD_TEST.md](docs/FORWARD_TEST.md).

Evaluating it will need years, not months: at this effect size the null's
spread is about 3.1 points, so an encouraging six-month result would be the
same mistake in a new costume.

---

## 11. Reproducing everything

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

```bash
sector-rotation data --mode refresh
sector-rotation dataset --mode cached
sector-rotation research --mode cached
sector-rotation figures
```

Starting from an empty `data/` folder, those commands rebuild every number and
every chart in this README. Tests and linting:

```bash
python -m pytest
ruff check --no-cache .
```

**48 tests across 12 files**, none requiring network access: parsers run against
fixture text, and models against synthetic tables. Coverage includes
configuration validation, Yahoo column normalisation, FRED and French parsing,
feature formulas, availability delays, split boundaries, the `exit_date`
training filter, simulator ties and turnover, the attribution decomposition,
the permutation null, and signal append-only behaviour.

### Project layout

```text
config/project.toml                 universe, dates, paths
src/sector_rotation/
    config.py                       settings loading and validation
    pipeline.py                     CLI and orchestration
    figures.py                      README charts
    signals.py                      forward-test records
    data/        yahoo, fred, french, storage
    features/    dataset.py         features, targets, model table
    models/      train.py           walk-forward fitting and metrics
    backtest/    simulation.py      monthly simulator and measures
                 attribution.py     tilt against timing
                 significance.py    permutation test
tests/                              48 offline tests
notebooks/                          end-to-end research notebook
docs/images/                        diagrams and generated charts
.github/workflows/signal.yml        scheduled forward-test signal
```

---

## 12. Limitations

Stated plainly, because several of them bound what the results can mean.

- **The sample is small.** Sixty-nine test months cannot distinguish a modest
  effect from noise at this effect size.
- **The test window was reused.** Eight strategies were scored on the same
  69 months while the method was developed. No p-value corrects for that.
- **The one-month macro delay is not a release calendar.** It uses revised
  figures rather than first prints; real ALFRED vintages are deferred.
- **Adjusted prices are retrospective.** A dividend adjustment applied in 2015
  is reflected in 1999 prices, so the series is not what a trader saw then.
- **Nine sectors, not eleven.** `XLRE` and `XLC` are excluded; the separate
  recent-period test covering all eleven is not built.
- **Fractional shares and no market impact.** The simulator assumes perfect
  fills at the open with costs as a flat turnover charge. The exact whole-share
  portfolio simulator is not built, so the planned cross-check between a fast
  and an exact simulator is unmet.
- **`rf` timing is approximate.** Cash earns the risk-free rate from the month
  before the signal, not during the holding period.
- **Yahoo is not an authoritative price source.** A production system would
  reconcile against a paid vendor.

### Deferred

Exact whole-share accounting · hyperparameter search and feature-group
experiments · the 11-sector recent-history test · ALFRED vintages ·
risk-managed confidence filters and volatility-scaled weights · XGBoost ·
the IBKR worker · a monitoring dashboard · containerisation.

---

## Disclaimer

This project is for education and research only. It is not financial advice.
Past performance does not guarantee future results. The rankings produced here
are research outputs, not trade recommendations.

## License

Original code and documentation are available under the [MIT License](LICENSE).
Third-party data keeps its original provider terms.
