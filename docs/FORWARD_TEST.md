# Forward Test Protocol

The backtest cannot settle whether this strategy works. Its one encouraging
result, a timing gain for the top-three classifier, carries a permutation
p-value of 0.139, and the test window was examined repeatedly while the method
was built. See the findings in [the README](../README.md).

A forward test fixes both problems at once, but only if the record is honest.
This document defines what is frozen, what is recorded, and who is allowed to
write what.

## 1. What is frozen

These were decided before the first forward signal and must not change while
the test runs. Changing any of them ends the test and starts a new one.

| Decision | Value |
|---|---|
| Universe | The nine core sector ETFs |
| Benchmark | `SPY` |
| Signal moment | The last trading day of each month, at the close |
| Execution | Equal weight in the headline selection, at the next trading day's open |
| Holding period | Until the next signal |
| Position count | Three |
| Headline model | `logistic_top3` |
| Training rule | Refit on every labelled row whose holding period ended on or before the signal date |
| Cost assumption for comparison | Five basis points per unit of turnover |

The headline model is the classifier because it is the only method that gained
from re-ranking in the backtest. That is a weak reason, and it is the honest
one: something had to be chosen in advance, and choosing afterwards is what
this test exists to avoid.

Three other models are recorded alongside it. They are evidence about model
disagreement, not candidates to swap in later. Picking the best performer after
the fact would reproduce exactly the problem the test is meant to solve.

## 2. What is recorded

A scheduled GitHub Actions workflow runs every weekday and writes a record when
a new completed month becomes available. Each signal produces two files:

```text
signals/2026-10-30.json           the prediction
signals/2026-10-30_features.csv   the inputs behind it
signals/latest.json               a copy of the newest record
```

The JSON carries:

| Field | Why it is there |
|---|---|
| `signal_date`, `signal_month` | Which month the decision belongs to |
| `generated_at` | When the record was written, in UTC |
| `code_commit` | The exact commit that produced it, so the rule is pinned and not just the result |
| `headline_model`, `headline_selection` | What would be traded |
| `agreed_by_every_model` | Where the four models overlap |
| `models` | Every model's full ranking and score |
| `score_type` | Whether a score is a probability or an excess return; they are never comparable as numbers |
| `features_file`, `features_sha256` | Binds the record to the inputs behind it |
| `execution_rule`, `training_rule` | The frozen rules, restated inside every record |

The input snapshot matters more than it looks. Yahoo adjusts history as
dividends accrue, so the feature values behind an old signal cannot be
reproduced later from a fresh download. Without the snapshot, an old prediction
becomes unauditable.

## 3. Append-only

[`write_signal`](../src/sector_rotation/signals.py) refuses to overwrite a month
that already exists, and `--force` does not override that. It only allows a
month that is missing to be written when another month is already present.
There is no code path that edits a recorded prediction.

The workflow commits each record to `main`, so Git history is the audit trail.
A prediction that was changed after the fact would be visible in the diff.

Running the command twice on the same day is safe and writes nothing the second
time.

### Missed months stay missed

A signal can only be traded at the next trading day's open. Once that day has
passed the prediction is no longer actionable, and recording it would add a row
to the forward test that nobody could have followed. The command refuses to
write a signal more than five days old, which is enough slack for a weekend or
a holiday.

`--force` overrides this and sets `"backfilled": true` on the record. Any record
carrying that flag must be excluded when the forward test is evaluated. It
exists for recovering a run that failed for mechanical reasons, not for filling
gaps. If the workflow is down for a week, that month is simply lost, and a
forward test with a hole in it is worth more than one with a month invented
afterwards.

The first clean record will be the November 2026 signal, dated 30 November and
executable at the open on 1 December.

## 4. The execution worker

Order placement is deliberately **not** part of this repository's automation.

IBKR requires a persistently authenticated gateway: IB Gateway or TWS running,
with two-factor authentication and a daily restart window. A GitHub-hosted
runner is an ephemeral VM with no persistent session and no 2FA device, so
IBKR cannot be driven from it.

The chosen design is decoupled:

```text
GitHub Actions  ──writes──>  signals/latest.json  ──polled by──>  worker on a
(no credentials)             (public, immutable)                  machine you
                                                                  control
```

The worker runs wherever IB Gateway can stay logged in. It reads:

```text
https://raw.githubusercontent.com/staskut/macro-sector-rotation-ml/main/signals/latest.json
```

Rules for the worker, when it is built:

- it **reads** signal records and never writes them;
- it verifies `features_sha256` before acting;
- it refuses to act on a record whose `signal_month` it has already traded;
- it asserts the account is a paper account before every order;
- it previews orders by default and places them only when explicitly enabled;
- it enforces a maximum order value;
- it logs requested orders and fills to its own store, not to this repository.

Keeping credentials out of GitHub is the point of the split. An outage or a
failed login in the worker can then never corrupt the research record, because
the record was already written by a job that knows nothing about IBKR.

## 5. Reading the result

The forward test is not a performance report. It answers one question: does the
timing gain survive outside the window it was found in?

The comparison to make, once enough months exist, is the same permutation test
already in [significance.py](../src/sector_rotation/backtest/significance.py),
run on the forward signals alone. Note what that needs: at this effect size the
backtest's null had a spread of about 3.1 percentage points, so a few months
will prove nothing either way. Several years of forward signals are needed
before the test has real power, and reporting an encouraging interim result
after six months would be the same mistake in a new costume.

Until then, the honest statement is that the forward test is running and has
not concluded.
