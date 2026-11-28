# Data Sources and Column Dictionary

This document describes every data source the project downloads and every
column in the combined model table. For each feature it gives the definition,
the exact calculation, and the reason the feature might help choose sectors.

The reasons are motivations for including a feature, not findings. The measured
result is in [the project README](../README.md): monthly re-ranking added
nothing reliable in the test period, and most strategies would have done better
by never trading. A plausible reason to include a column is not evidence that
the column works.

## 1. How to rebuild this table

```bash
sector-rotation data --mode refresh
sector-rotation dataset --mode cached
```

The first command downloads all three sources into `data/raw/`. The second
builds `data/processed/model_table.parquet`. Neither folder is committed.

## 2. Sources

| Source | Access | Saved file | What it provides |
|---|---|---|---|
| Yahoo Finance | `yfinance`, no key | `data/raw/yahoo_prices.parquet` | Daily split- and dividend-adjusted prices and volume |
| FRED | Public CSV endpoint, no key | `data/raw/fred_macro.parquet` | Twelve economic and market series |
| Kenneth French Data Library | Public ZIP files, no key | `data/raw/french_factors.parquet` | Five-factor and momentum monthly returns |

None of the three needs an account. Each keeps its own provider terms; this
repository's MIT licence covers only the code and documentation.

### 2.1 Yahoo Finance

Downloaded with `auto_adjust=True`, so `close` is adjusted for splits and
dividends and represents a total-return series. `open` is adjusted on the same
basis, which matters because the simulation buys at the open.

Tickers come from `config/project.toml`:

| Group | Tickers | Role |
|---|---|---|
| `core` | `XLB` `XLE` `XLF` `XLI` `XLK` `XLP` `XLU` `XLV` `XLY` | The nine sectors that are ranked |
| `recent` | `XLRE` `XLC` | Downloaded but not yet used; they start in 2015 and 2018 |
| `benchmarks` | `SPY` | Benchmark and relative-return reference |
| `volatility` | `^VIX` | Market fear gauge, used as a market-state feature |

History starts 1998-12-01. The nine core ETFs share a common history from near
the end of 1998, which is why they form the long test and `XLRE` and `XLC` do
not.

### 2.2 FRED series

Downloaded as one multi-series request. The left column is the FRED series ID.

| Series ID | Internal name | Frequency | Meaning |
|---|---|---|---|
| `CPIAUCSL` | `cpi` | Monthly | Consumer price index, all urban consumers |
| `UNRATE` | `unemployment_rate` | Monthly | Civilian unemployment rate |
| `FEDFUNDS` | `fed_funds_rate` | Monthly | Effective federal funds rate |
| `T10Y2Y` | `yield_spread_10y_2y` | Daily | Ten-year minus two-year Treasury yield |
| `INDPRO` | `industrial_production` | Monthly | Industrial production index |
| `DGS10` | `treasury_10y` | Daily | Ten-year Treasury constant-maturity yield |
| `DGS2` | `treasury_2y` | Daily | Two-year Treasury constant-maturity yield |
| `DFII10` | `real_treasury_10y` | Daily | Ten-year inflation-indexed (TIPS) yield |
| `BAA10Y` | `credit_spread_baa_10y` | Daily | Moody's BAA corporate yield minus ten-year Treasury |
| `NFCI` | `financial_conditions` | Weekly | Chicago Fed National Financial Conditions Index |
| `DCOILWTICO` | `wti_oil_price` | Daily | West Texas Intermediate crude oil spot price |
| `DTWEXBGS` | `trade_weighted_dollar` | Daily | Broad trade-weighted US dollar index |

Every series is resampled to month end with the last observation in the month,
then delayed one full month (section 3).

### 2.3 Kenneth French factors

Two monthly archives are downloaded and joined: the five-factor file and the
momentum file. Values arrive as percentages and are divided by 100, so every
factor column is a decimal monthly return. Factor values are also delayed one
full month.

## 3. Timing and availability rules

Leak prevention is the part of this table most worth checking, so the rules are
stated explicitly.

**Signal date.** One row is one sector at one month-end. `signal_date` is the
last trading day of the month and every price feature uses data up to and
including that day's close.

**Macro and factor delay.** Monthly macro and factor values are tagged with
`available_month = reference month + 1` and joined on `signal_month`. A signal
dated 31 March 2021 therefore sees macro and factor values computed from data
through February 2021.

This is deliberately conservative, and it is conservative in two different ways
depending on the series:

- For released statistics such as CPI, unemployment, and industrial production,
  the shift reflects reality. February CPI is published in mid-March, so it is
  genuinely known by the 31 March signal.
- For daily market series such as Treasury yields, the credit spread, oil, and
  the dollar, the shift throws away information. The 31 March yield curve is
  observable at the 31 March close, but the table uses the February month-end
  value. This costs freshness and prevents any argument about leakage.

The delay is a fixed one-month rule, not a true release calendar. Revised
figures are used rather than the numbers first published. Replacing this with
real ALFRED vintages is deferred to iteration 2 and is the main remaining
timing weakness.

**Execution.** `entry_date` is the first trading day of the month after the
signal, and `exit_date` is the first trading day of the month after that.
Returns run from the entry open to the exit open, so no target is ever measured
at a price that helped build the signal.

**Targets are the future.** Every column in section 4.8 describes what happened
after the signal date. They must never be used as model inputs.

## 4. The model table

`data/processed/model_table.parquet`, 3,024 rows and 97 columns. The grain is
one sector at one month-end signal date: 9 sectors across 336 months, from
December 1998 through November 2026.

Of the 97 columns, 82 are model inputs (80 numeric and 2 categorical). The
remaining 15 are identity columns, raw prices kept for inspection, and targets.

| Group | Columns | Used as model input |
|---|---:|---|
| 4.1 Identity and bookkeeping | 6 | `ticker` and `month_of_year` only |
| 4.2 Raw price columns | 5 | No |
| 4.3 Trend and relative strength | 9 | Yes |
| 4.4 Risk and drawdown | 8 | Yes |
| 4.5 Price location and flow | 6 | Yes |
| 4.6 Market state | 5 | Yes |
| 4.7 Cross-sectional sector ranks | 23 | Yes |
| 4.8 Targets and labels | 5 | No |
| 4.9 Economic conditions | 23 | Yes |
| 4.10 Market factors | 7 | All but `rf` |

### 4.1 Identity and bookkeeping

| Column | Definition | Notes |
|---|---|---|
| `ticker` | Sector ETF symbol | Also a categorical model input; one-hot encoded |
| `signal_date` | Last trading day of the signal month | The decision timestamp |
| `signal_month` | Monthly period of the signal | Join key for macro and factor data |
| `month_of_year` | 1 to 12 | Categorical model input for seasonal effects |
| `entry_date` | First trading day of the next month | Purchase date in the simulation |
| `exit_date` | First trading day of the month after entry | Sale date in the simulation |

`month_of_year` is included because sector seasonality is a common claim; it
lets a tree separate, say, Januaries from Septembers if that genuinely helps.

### 4.2 Raw price columns

`open`, `high`, `low`, `close`, `volume` are the adjusted values on the signal
date. They are kept so a reviewer can trace any feature back to its inputs, and
they are deliberately excluded from the model. A raw price level carries no
comparable meaning across sectors or across decades, and a model that keyed on
it would be fitting the price scale rather than the market.

### 4.3 Trend and relative strength

All use adjusted closes. 21, 63, 126, and 252 trading days stand for roughly 1,
3, 6, and 12 months.

| Column | Calculation | Why it might matter |
|---|---|---|
| `return_21d` | `close / close.shift(21) - 1` | Short-term move; often mean-reverting at one month |
| `return_63d` | Same over 63 days | Quarterly trend |
| `return_126d` | Same over 126 days | The classic momentum window |
| `return_252d` | Same over 252 days | Annual trend, slower and less noisy |
| `relative_return_21d` | `return_21d` minus `SPY` return over the same days | Isolates sector-specific movement from market movement |
| `relative_return_63d` | Same over 63 days | Quarterly sector leadership |
| `relative_return_126d` | Same over 126 days | The baseline momentum signal in this project |
| `relative_return_252d` | Same over 252 days | Persistent leadership or lagging |
| `rsi_14d` | `100 - 100 / (1 + RS)`, where `RS` is the 14-day mean gain over the 14-day mean loss | Overbought and oversold conditions; a short-horizon reversal candidate |

Relative returns subtract the benchmark return rather than dividing by it. The
decision is a choice among sectors, so what matters is which sector beat the
market, not the absolute level of the market.

`rsi_14d` uses a simple moving average of gains and losses. Wilder's original
indicator uses smoothed averages and will give slightly different values.

### 4.4 Risk and drawdown

| Column | Calculation | Why it might matter |
|---|---|---|
| `volatility_21d` | Standard deviation of daily returns over 21 days, multiplied by the square root of 252 | Recent turbulence; volatility clusters, so this predicts near-term risk |
| `volatility_63d` | Same over 63 days | Steadier risk estimate |
| `volatility_126d` | Same over 126 days | Slow-moving risk level |
| `downside_volatility_63d` | Daily returns with positive days replaced by zero, then a 63-day standard deviation annualised | Separates harmful variation from upside variation |
| `max_drawdown_63d` | Within each 63-day window, the lowest value of price divided by the running high, minus one | Worst peak-to-trough fall; a damage measure a standard deviation misses |
| `max_drawdown_126d` | Same over 126 days | Medium-term damage |
| `max_drawdown_252d` | Same over 252 days | Annual damage |
| `beta_to_spy_126d` | 126-day covariance of sector and `SPY` daily returns divided by the 126-day variance of `SPY` | How much market risk the sector carries; high-beta sectors lead in rallies and fall hardest |
| `correlation_to_spy_126d` | 126-day correlation of sector and `SPY` daily returns | Whether the sector is currently moving on its own or with the index |

`downside_volatility_63d` is the standard deviation of the truncated series, not
the textbook downside deviation, which is the root mean square of the negative
part. The two are closely related but not identical; the implemented definition
is the one above.

Drawdown here is measured inside a fixed rolling window, so it resets as the
window moves and is not a drawdown since an all-time high.

### 4.5 Price location and flow

| Column | Calculation | Why it might matter |
|---|---|---|
| `distance_from_252d_high` | `close / 252-day max - 1`; always zero or negative | Nearness to a yearly high; the "52-week high" effect |
| `price_to_sma_50d` | `close / 50-day average - 1` | Short-term trend-following signal |
| `price_to_sma_200d` | `close / 200-day average - 1` | The widely watched long-term trend filter |
| `sma_50d_to_200d` | `50-day average / 200-day average - 1` | The golden-cross and death-cross relationship, as a continuous number |
| `volume_to_63d_average` | `volume / 63-day average volume` | Unusual participation; conviction behind a move |

Note the scale difference: `volume_to_63d_average` is a plain ratio centred near
1.0, while the four price columns above it are ratios minus one, centred near
0.0. Features are standardised before fitting, so this does not affect the
models, but it matters when reading raw values.

### 4.6 Market state

These describe the market, not the sector, so within one signal month they are
identical across all nine rows.

| Column | Calculation | Why it might matter |
|---|---|---|
| `spy_return_126d` | `SPY` return over 126 days | Bull or bear background |
| `spy_volatility_63d` | Annualised 63-day standard deviation of `SPY` daily returns | Calm or stressed market |
| `vix_level` | `^VIX` close on the signal date | Expected volatility priced by the options market |
| `vix_change_21d` | `^VIX` percent change over 21 days | Rising or falling fear, which can matter more than the level |
| `vix_percentile_252d` | Rank of today's `^VIX` within the last 252 days, as a fraction from 0 to 1 | Puts the level in context without depending on a fixed threshold |

Because they are constant within a month, these columns cannot by themselves
change the ordering of sectors. They are useful only in combination: a tree can
use them to behave differently in a calm market than in a stressed one. This is
also why the ranks in section 4.7 exist.

### 4.7 Cross-sectional sector ranks

For each of the 23 sector features in sections 4.3 to 4.5, a matching
`<feature>_sector_rank` column gives that sector's percentile rank among the
nine sectors in the same signal month, from `rank(method="average", pct=True)`.
Values run from about 0.11 for the lowest to 1.0 for the highest.

The full list: `return_21d`, `return_63d`, `return_126d`, `return_252d`,
`relative_return_21d`, `relative_return_63d`, `relative_return_126d`,
`relative_return_252d`, `volatility_21d`, `volatility_63d`, `volatility_126d`,
`downside_volatility_63d`, `max_drawdown_63d`, `max_drawdown_126d`,
`max_drawdown_252d`, `distance_from_252d_high`, `price_to_sma_50d`,
`price_to_sma_200d`, `sma_50d_to_200d`, `volume_to_63d_average`, `rsi_14d`,
`beta_to_spy_126d`, `correlation_to_spy_126d`, each with the `_sector_rank`
suffix.

These exist because the decision is comparative. A 6% six-month return means
something different in 2009 than in 2017, but "the strongest of nine sectors"
means the same thing in both. Ranks are also naturally bounded, which removes
the effect of outliers and of the general drift in volatility over 28 years.

### 4.8 Targets and labels

Never use these as inputs.

| Column | Definition | Role |
|---|---|---|
| `future_return_1m` | `exit_open / entry_open - 1` for the sector | Drives the actual simulated portfolio result |
| `spy_future_return_1m` | The same calculation for `SPY` | Benchmark over the identical holding window |
| `future_excess_return_1m` | `future_return_1m - spy_future_return_1m` | The main regression target |
| `future_rank` | Rank of `future_excess_return_1m` within the month, highest first | Intermediate column used to build the label below |
| `is_top3_next_month` | 1 when `future_rank` is 3 or lower, otherwise 0 | The classifier target |

The excess return is the main target because the decision is which sectors to
prefer, not whether the market will rise. The raw return is kept because the
portfolio result must be calculated in real money.

The newest two signal months have no target, by design. Those rows produce the
current ranking and are excluded from every training and scoring step.

### 4.9 Economic conditions

All from FRED, all delayed one month as described in section 3.

| Column | Calculation | Why it might matter |
|---|---|---|
| `inflation_yoy` | Twelve-month percent change in `CPIAUCSL` | Energy and materials often lead when inflation rises; long-duration growth sectors suffer |
| `unemployment_rate` | `UNRATE` level | Where the economy sits in the cycle |
| `unemployment_change_3m` | Three-month change in `UNRATE` | Direction matters more than level near turning points |
| `fed_funds_rate` | `FEDFUNDS` level | The policy rate; financials and utilities respond in opposite directions |
| `fed_funds_change_3m` | Three-month change in `FEDFUNDS` | Tightening or easing |
| `yield_spread_10y_2y` | `T10Y2Y` level | A flat or inverted curve has often preceded slowdowns and defensive leadership |
| `industrial_production_yoy` | Twelve-month percent change in `INDPRO` | Real activity; industrials and materials track it closely |
| `treasury_10y` | `DGS10` level | Discount rate for long-dated cash flows |
| `treasury_10y_change_3m` | Three-month change | Rate moves hit sector valuations unevenly |
| `treasury_2y` | `DGS2` level | The short end, more sensitive to policy expectations |
| `treasury_2y_change_3m` | Three-month change | Speed of repricing at the short end |
| `real_treasury_10y` | `DFII10` level | The real yield; a cleaner valuation signal than the nominal yield |
| `real_treasury_10y_change_3m` | Three-month change | Real-rate shocks, which hit utilities and technology hardest |
| `credit_spread_baa_10y` | `BAA10Y` level | Corporate stress; widening spreads usually favour defensive sectors |
| `credit_spread_baa_10y_change_3m` | Three-month change | Deterioration or recovery in credit |
| `financial_conditions` | `NFCI` level | A broad measure of tightness; positive is tighter than average |
| `financial_conditions_change_3m` | Three-month change | Whether conditions are loosening or tightening |
| `wti_oil_return_1m` | One-month percent change in `DCOILWTICO` | Energy revenue moves with oil; most other sectors face it as a cost |
| `wti_oil_return_3m` | Three-month percent change | Sustained energy trend |
| `wti_oil_return_12m` | Twelve-month percent change | Full-cycle energy backdrop |
| `dollar_return_1m` | One-month percent change in `DTWEXBGS` | A strong dollar hurts exporters and overseas earnings |
| `dollar_return_3m` | Three-month percent change | Sustained currency trend |
| `dollar_return_12m` | Twelve-month percent change | Long-run currency backdrop |

Levels and three-month changes are both included throughout because sector
responses differ. A 5% policy rate that is falling is a different environment
from a 5% rate that is rising.

### 4.10 Market factors

Monthly returns as decimals, from the Kenneth French library, delayed one month.

| Column | Factor | Why it might matter |
|---|---|---|
| `mkt_rf` | Market return minus the risk-free rate | The broad equity environment |
| `smb` | Small minus big | Whether small companies are leading; sectors differ in average company size |
| `hml` | High minus low book-to-market | The value-versus-growth regime, which maps closely onto sector leadership |
| `rmw` | Robust minus weak profitability | Quality preference |
| `cma` | Conservative minus aggressive investment | Appetite for capital-hungry businesses |
| `momentum` | Winners minus losers | Whether trend-following is currently working at all |

`rf` is the monthly risk-free rate. It is **not** a model input. The simulation
uses it as the return on uninvested cash, so a portfolio holding fewer than
three sectors still earns something on the remainder.

The factor columns describe the style regime rather than any one sector. Like
the market-state columns in section 4.6 they are constant within a month, so
they can only act as conditions that change how other features are read.

## 5. Missing values

Three patterns account for nearly all missing data.

**Warm-up.** Rolling windows need history. A 252-day feature is empty for the
first year of the sample, so `max_drawdown_252d` and `distance_from_252d_high`
are missing in 5.7% of rows, all before December 1999.

**Series that start late.** Two sources do not reach back to 1998.

| Column | First valid signal | Missing | Reason |
|---|---|---:|---|
| `real_treasury_10y` | 2003-02-28 | 14.9% | `DFII10` starts in 2003 |
| `real_treasury_10y_change_3m` | 2003-05-30 | 15.8% | Needs three further months |
| `dollar_return_1m` | 2006-03-31 | 25.9% | `DTWEXBGS` starts in 2006 |
| `dollar_return_3m` | 2006-05-31 | 26.5% | Needs three further months |
| `dollar_return_12m` | 2007-02-28 | 29.2% | Needs twelve further months |
| `inflation_yoy` | 2000-01-31 | 4.5% | Twelve-month change plus the one-month delay |

**Open targets.** The newest two signal months have no target yet, which is 18
rows, or 0.6%. This is correct behaviour, not a defect.

Missing values are never filled in the stored table. Filling happens inside each
model pipeline, fitted only on that block's training rows: a median imputer with
a missing-value indicator for numeric columns, and a most-frequent imputer for
categorical columns, followed by standardisation. Because the imputer is fitted
inside the walk-forward loop, no future median leaks into an earlier prediction.

The indicator column matters for the late-starting series. It lets a model
distinguish "the real yield was near its median" from "there was no TIPS market
yet", which are different states of the world.

## 6. Known limitations

- **One-month delay instead of release dates.** Section 3 explains this. It is
  conservative, but it is not a true vintage reconstruction, and it uses revised
  figures rather than first prints.
- **`rf` timing.** The cash return applied to a holding period is the French
  risk-free rate from the month before the signal, not the rate during the
  holding period itself. The effect is small but it is an approximation.
- **Adjusted prices only.** Yahoo supplies today's adjusted history. A dividend
  adjustment applied in 2015 is reflected in 1999 prices, so the series is not
  exactly what a trader saw at the time.
- **Nine sectors, not eleven.** `XLRE` and `XLC` are downloaded but unused. The
  long history is honest at nine; the separate recent-period test that would
  cover all eleven is deferred.
- **No survivorship question, but no delisting either.** All nine ETFs still
  exist, so the universe has no survivorship bias. It also has no experience of
  a fund closing.
- **Yahoo is not an authoritative price source.** It is free and convenient. A
  production system would reconcile against a paid vendor.

## 7. Related documents

- [Project plan](PLAN.md), sections 4 to 6, for the original data design
- [High-level design](HLD.md) for the availability rules in context
- [Low-level design](LLD.md), section 13, for the test plan covering these rules
- [README](../README.md) for the measured results
