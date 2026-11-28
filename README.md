# Macro-Aware Sector Rotation with Machine Learning

This capstone project tests whether market trends, economic conditions, and
market factors can help select US stock sectors for the next month.

At each month end, the system ranks sector ETFs and invests in the best three.
The result is compared with holding the S&P 500 through `SPY`.

> Status: the first end-to-end research path is working. Optional extensions
> remain for iteration 2.

## Documentation

- [Project plan](docs/PLAN.md)
- [Data sources and column dictionary](docs/DATA.md)
- [Forward test protocol](docs/FORWARD_TEST.md)
- [High-level design](docs/HLD.md)
- [Detailed design](docs/LLD.md)

## Current implementation

The first iteration can:

- load and check the project configuration;
- download adjusted daily ETF prices from Yahoo Finance;
- turn Yahoo's wide response into one consistent table;
- save the result outside Git tracking;
- read the saved result in cached mode.
- download FRED macro data and Kenneth French market factors;
- build a 3,024-row sector-month table with about 90 feature columns, covering
  price, risk, volatility, rates, credit, commodity, currency, and factor
  conditions, plus cross-sectional sector ranks;
- predict next-month sector returns relative to `SPY`;
- produce annual walk-forward predictions from 2021 onward;
- compare momentum, ridge, decision-tree, random-forest, and top-three
  classifier strategies after costs;
- test every strategy at five trading-cost levels;
- separate persistent sector tilt from month-by-month timing;
- test each timing gap against a shuffled-month null;
- generate the latest completed-month sector ranking.

## Quick start

Python 3.11 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Check the configuration:

```bash
sector-rotation check-config
```

Run the complete workflow:

```bash
# Download Yahoo, FRED, and Kenneth French data.
sector-rotation data --mode refresh

# Build the combined monthly model table from saved sources.
sector-rotation dataset --mode cached

# Run walk-forward models, simulations, and the latest ranking.
sector-rotation research --mode cached

# Record the newest completed month for the forward test.
sector-rotation signal --mode cached
```

After the first refresh, the cached commands do not need internet access.

Run tests:

```bash
python -m pytest
ruff check --no-cache .
```

## Outputs

Generated files are not committed to Git:

- `data/raw/`: downloaded source tables;
- `data/processed/model_table.parquet`: the combined monthly table;
- `reports/predictions.csv`: walk-forward regression predictions;
- `reports/model_metrics.csv`: prediction measurements;
- `reports/classification_predictions.csv`: top-three probabilities;
- `reports/classification_metrics.csv`: classifier measurements;
- `reports/strategy_metrics.csv`: after-cost strategy measurements;
- `reports/monthly_returns.csv`: monthly holdings and returns;
- `reports/yearly_returns.csv`: calendar-year results per strategy;
- `reports/cost_sensitivity.csv`: results at 0, 2, 5, 10, and 20 basis points;
- `reports/holdings_frequency.csv`: how often each sector was held;
- `reports/tilt_decomposition.csv`: tilt against timing per strategy;
- `reports/significance.csv`: permutation p-value for each timing gap;
- `reports/latest_signals.csv`: latest completed-month ranking, one per model.

Forward-test records in `signals/` are committed, unlike everything above.
They are the point: a prediction is only evidence if it was written down
before the outcome existed. See the
[forward test protocol](docs/FORWARD_TEST.md).

The [end-to-end research notebook](notebooks/01_end_to_end_research.ipynb)
loads these outputs, performs basic exploration, and presents the results.

## Research timing rules

- Features use information available at the month-end close.
- Monthly macro and factor data is delayed by one full month.
- Simulated purchases use the following trading day's adjusted opening price.
- The main target is each sector's next-month return minus `SPY`'s return.
- Model settings are chosen before 2021.
- From 2021 onward, models are retrained annually using only earlier labels.
- A partial current month is never presented as a completed signal.

## Strategies compared

Each month the nine sectors are ranked and the top three are bought in equal
weight, with two deliberate exceptions noted below. The strategies differ only
in how they produce the ranking score.

### Baselines

| Name | Ranking score |
|---|---|
| `spy_benchmark` | None. Buy and hold `SPY` for the whole test |
| `equal_weight_all` | None. Hold all nine sectors in equal weight |
| `momentum_6m` | The sector's six-month return minus `SPY`'s |

### Regression models

`ridge`, `decision_tree`, and `random_forest` predict a number: next month's
return for that sector minus `SPY`'s return. The ranking score is the predicted
value. All three see the same 82 inputs described in
[the data dictionary](docs/DATA.md).

### Top-three classifier

`logistic_top3` asks a different question. Instead of predicting how much a
sector will beat `SPY` by, it predicts the probability that the sector will
finish in next month's top three. The ranking score is that probability.

- **Target.** `is_top3_next_month`, which is 1 when the sector's next-month
  excess return ranks in the top three of nine, and 0 otherwise. Exactly three
  of every nine rows are positive.
- **Model.** Logistic regression with strong regularisation (`C=0.1`) and
  balanced class weights, on the same 82 inputs as the regressions.
- **Training.** Identical walk-forward scheme to the regressions. Fitted on
  data through 2016, scored on 2017 to 2020 as validation, then refitted each
  January using only rows whose holding period had already ended.

The reason for trying it is that the decision is a choice, not a forecast. A
regression spends its effort predicting the size of returns, most of which is
noise, while the portfolio only needs the ordering. Asking directly which
sectors will finish on top matches what the strategy does with the answer.

`logistic_top3_no_ticker` is the same model with the sector identity removed,
so it sees only conditions and not which ETF it is looking at. It is an
ablation: if performance survives without the ticker, the model learned
something about conditions; if it collapses, the model mostly learned that
certain sectors were good in this period.

`validation_static_top3` is a control rather than a model. It takes the
three-sector basket the classifier chose most often during validation, which
turned out to be `XLE`, `XLP`, and `XLU`, freezes it, and holds it through the
whole test with no further decisions.

### A detail that affects the comparison

The simulator keeps every sector tied at the third-place cutoff. Tree
predictions contain many identical values, so `decision_tree` actually held an
average of 8.3 sectors a month rather than 3, which is why its turnover is low
and its result sits close to the equal-weight portfolio. It is not really a
top-three strategy. `ridge`, `random_forest`, `momentum_6m`, and the two
classifiers produce continuous scores and hold exactly three.

## Current findings

These are the cached results produced on 27 November 2026. The untouched
walk-forward test contains 69 monthly decisions from January 2021 through
September 2026. Trading costs are five basis points per unit of portfolio
turnover.

| Strategy | Report name | Annual growth | Largest decline | Risk-adjusted return | Monthly turnover |
|---|---|---:|---:|---:|---:|
| Top-three classifier | `logistic_top3` | 19.57% | -8.74% | 1.13 | 87% |
| Classifier without sector identity | `logistic_top3_no_ticker` | 16.31% | -13.26% | 0.90 | 90% |
| Fixed sectors chosen on validation | `validation_static_top3` | 16.16% | -10.31% | 0.90 | 1% |
| **`SPY` benchmark** | `spy_benchmark` | **14.64%** | **-23.31%** | **0.81** | **0%** |
| Equal weight, all sectors | `equal_weight_all` | 14.42% | -14.99% | 0.85 | 1% |
| Decision tree, top three | `decision_tree` | 13.79% | -14.48% | 0.79 | 18% |
| Random forest, top three | `random_forest` | 12.26% | -19.07% | 0.62 | 107% |
| Six-month momentum, top three | `momentum_6m` | 9.53% | -11.62% | 0.48 | 60% |
| Ridge, top three | `ridge` | 9.21% | -13.81% | 0.46 | 80% |

`SPY` is a row in `reports/strategy_metrics.csv` and in the cost sweep, not
only a set of comparison columns. It is measured over the same 69 months with
the same formulas, and it carries no trading cost because buy and hold makes no
monthly decision. Three strategies beat it on annual growth and five do not.

The top-three classifier leads the table, but the measurements do not support a
claim of monthly ranking skill. Its test ROC AUC is 0.54 and its average monthly
sector-rank correlation is 0.01. Every regression model has a rank correlation
near zero or below it.

### Tilt against timing

Each strategy is compared with a fixed-weight twin that holds the same average
sectors for the whole test and never reacts to a new prediction. The difference
is what monthly re-ranking added.

| Strategy | Annual growth | Fixed-weight twin | Timing difference |
|---|---:|---:|---:|
| Top-three classifier | 19.57% | 16.95% | +2.62% |
| Fixed sectors chosen on validation | 16.16% | 16.16% | 0.00% |
| Equal weight, all sectors | 14.42% | 14.42% | 0.00% |
| Classifier without sector identity | 16.31% | 16.50% | -0.19% |
| Decision tree, top three | 13.79% | 14.02% | -0.23% |
| Random forest, top three | 12.26% | 14.56% | -2.30% |
| Ridge, top three | 9.21% | 14.66% | -5.45% |
| Six-month momentum, top three | 9.53% | 16.38% | -6.86% |
| **`SPY` benchmark** | **14.64%** | itself | **0.00%** |

`SPY` is included for reference. It holds one thing and makes no monthly
choice, so it is its own fixed-weight twin and its timing difference is zero by
definition rather than by calculation. For that reason
`reports/tilt_decomposition.csv` contains the eight sector strategies only.
Five of those eight ranked below a benchmark that never decided anything.

Six of the eight strategies would have grown faster by freezing their own
average sector weights on the first day and never trading again. Momentum and
ridge lose more than five percentage points a year to their own monthly
decisions. The classifier is the only method that gains from re-ranking.

Its 4.93-point lead over `SPY` splits into roughly 2.31 points from holding a
favourable average mix of sectors and 2.62 points from changing that mix over
time. Both halves matter, and the timing half is the larger one. The classifier
does carry a persistent tilt, holding `XLE` in 80% of months and `XLU` in 73%
against a neutral weight of 11% each, but calling the result mostly tilt would
be wrong: measured against the benchmark any sector strategy should beat, the
monthly decisions contributed more than the average mix did.

### Could the timing gain be luck?

`reports/significance.csv` answers this directly with a permutation test. The
null hypothesis is that a strategy's baskets carry no information about *when*
they were chosen, so shuffling which month each basket applies to leaves the
average weights untouched and destroys only the timing.

| Strategy | Timing gap | Null spread | p-value | t |
|---|---:|---:|---:|---:|
| Top-three classifier | +3.23% | 3.11% | **0.139** | 1.16 |
| Classifier without sector identity | +0.42% | 3.07% | 0.421 | 0.19 |
| Decision tree | -0.12% | 0.83% | 0.561 | -0.09 |
| Random forest | -1.59% | 3.37% | 0.651 | -0.41 |
| Ridge | -4.94% | 3.34% | 0.925 | -1.44 |
| Six-month momentum | -6.47% | 3.67% | 0.958 | -1.64 |

Gaps here are gross of trading costs, which is why the classifier shows 3.23%
rather than the 2.62% reported after costs. Twenty thousand shuffles per
strategy.

**About one shuffle in seven beats the classifier's real ordering.** At p = 0.139
the gain cannot be separated from chance, and the one-standard-error band on the
annualised timing effect, 2.83% ± 2.44%, includes zero.

This is a failure to reject, not a proof of absence. The point estimate is
positive and sits at the 86th percentile of the null. But the null's spread is
3.11 points against an observed 3.23, so a gap near 5 points would be needed for
significance at this sample size. Sixty-nine months cannot separate a modest
real effect from noise.

Two further reasons for caution are not captured by any p-value. The classifier
scored a validation ROC AUC of 0.494, which is below chance, so its apparent
skill exists only in the test window. And that window was examined repeatedly
while the method was being built, across eight strategies, which is exactly the
setting in which the best of several noisy results looks convincing.

The two zero rows in the table above are the method checking itself. A strategy
that never changes its holdings gives the same answer under every shuffle, so it
must report a gap of zero and a p-value of one, and both do.

The two zero rows are a check on the method. A strategy that never changes its
holdings must match its own twin exactly, and both do.

The twin is a diagnostic, not a tradable rule. Its weights are the average of
the strategy's realised test-period holdings, so it could not have been built in
advance. It answers one question only: did the monthly ordering add anything
beyond holding these sectors in these proportions?

Results hold their ranking across trading-cost levels. The classifier earns
20.19% a year at zero cost and 17.73% at twenty basis points. `SPY` is a flat
14.64% line through that sweep because it never trades, which makes the cost
exposure easy to read: at twenty basis points the no-ticker classifier falls to
14.45% and drops below the benchmark, while the two low-turnover strategies
barely move.

### Latest completed-month ranking

The signal file reports every model rather than one, because the evidence above
does not justify letting a single model speak for the project. The latest
completed month is October 2026, signalled on 30 October.

| Model | Top three |
|---|---|
| Top-three classifier (headline) | `XLY`, `XLU`, `XLK` |
| Random forest | `XLP`, `XLU`, `XLK` |
| Ridge | `XLK`, `XLI`, `XLP` |
| Decision tree | all nine, through ties |

The four models agree on `XLK` and on nothing else. That disagreement is the
honest summary of the state of this research: four models given the same 82
inputs for the same month produce three different baskets. Reporting only one
of them would hide that.

This is a research output, not a trade recommendation.

## Data

Downloaded and generated data is not committed to Git. See `.gitignore`.

[Data sources and column dictionary](docs/DATA.md) describes each source, every
column in the model table, the calculation behind each feature, the reason it
was included, the availability rules that keep future information out, and the
missing-value patterns.

## Disclaimer

This project is for education and research only. It is not financial advice.
Past performance does not guarantee future results.

## License

The original code and documentation in this repository are available under
the [MIT License](LICENSE). Third-party data keeps its original provider terms.
