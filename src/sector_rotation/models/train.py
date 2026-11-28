"""Decision-tree and random-forest walk-forward predictions."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, mean_absolute_error, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

TARGET = "future_excess_return_1m"
TOP3_TARGET = "is_top3_next_month"
CATEGORY_FEATURES = ("ticker", "month_of_year")
CLASSIFIER_MODELS = ("logistic_top3",)
HEADLINE_MODEL = "logistic_top3"
# No model earned the right to speak alone, so the signal file reports
# every one of them and lets any disagreement show.
LATEST_SIGNAL_MODELS = (
    "logistic_top3",
    "random_forest",
    "decision_tree",
    "ridge",
)
PLANNED_NUMERIC_FEATURES = (
    "return_21d",
    "return_63d",
    "return_126d",
    "return_252d",
    "relative_return_21d",
    "relative_return_63d",
    "relative_return_126d",
    "relative_return_252d",
    "volatility_21d",
    "volatility_63d",
    "volatility_126d",
    "downside_volatility_63d",
    "max_drawdown_63d",
    "max_drawdown_126d",
    "max_drawdown_252d",
    "distance_from_252d_high",
    "price_to_sma_50d",
    "price_to_sma_200d",
    "sma_50d_to_200d",
    "volume_to_63d_average",
    "rsi_14d",
    "beta_to_spy_126d",
    "correlation_to_spy_126d",
    "spy_return_126d",
    "spy_volatility_63d",
    "vix_level",
    "vix_change_21d",
    "vix_percentile_252d",
    "inflation_yoy",
    "unemployment_rate",
    "unemployment_change_3m",
    "fed_funds_rate",
    "fed_funds_change_3m",
    "yield_spread_10y_2y",
    "industrial_production_yoy",
    "treasury_10y",
    "treasury_10y_change_3m",
    "treasury_2y",
    "treasury_2y_change_3m",
    "real_treasury_10y",
    "real_treasury_10y_change_3m",
    "credit_spread_baa_10y",
    "credit_spread_baa_10y_change_3m",
    "financial_conditions",
    "financial_conditions_change_3m",
    "wti_oil_return_1m",
    "wti_oil_return_3m",
    "wti_oil_return_12m",
    "dollar_return_1m",
    "dollar_return_3m",
    "dollar_return_12m",
    "mkt_rf",
    "smb",
    "hml",
    "rmw",
    "cma",
    "momentum",
)


class ModelDataError(ValueError):
    """Raised when the model table cannot support training."""


def available_features(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = [column for column in PLANNED_NUMERIC_FEATURES if column in frame.columns]
    numeric.extend(
        column
        for column in frame.columns
        if column.endswith("_sector_rank") and column not in numeric
    )
    categories = [column for column in CATEGORY_FEATURES if column in frame.columns]
    if not numeric:
        raise ModelDataError("the model table contains no planned numeric features")
    return numeric, categories


def make_model(
    name: str,
    numeric_features: Sequence[str],
    category_features: Sequence[str],
) -> Pipeline:
    """Create a fixed model pipeline chosen before the final test."""

    preparation = make_preparation(numeric_features, category_features)
    if name == "ridge":
        estimator = Ridge(alpha=10.0)
    elif name == "decision_tree":
        estimator = DecisionTreeRegressor(
            max_depth=4,
            min_samples_leaf=20,
            random_state=42,
        )
    elif name == "random_forest":
        estimator = RandomForestRegressor(
            n_estimators=300,
            max_depth=7,
            min_samples_leaf=8,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"unknown model: {name}")
    return Pipeline([("prepare", preparation), ("model", estimator)])


def make_preparation(
    numeric_features: Sequence[str],
    category_features: Sequence[str],
) -> ColumnTransformer:
    """Create preprocessing learned only from each training block."""

    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    category_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, list(numeric_features)),
            ("category", category_pipeline, list(category_features)),
        ]
    )


def make_top3_classifier(
    numeric_features: Sequence[str],
    category_features: Sequence[str],
) -> Pipeline:
    """Create a regularized probability model for next month's top three."""

    classifier = LogisticRegression(
        C=0.1,
        class_weight="balanced",
        max_iter=2_000,
        random_state=42,
    )
    return Pipeline(
        [
            ("prepare", make_preparation(numeric_features, category_features)),
            ("model", classifier),
        ]
    )


def _predict_block(
    train: pd.DataFrame,
    predict: pd.DataFrame,
    model_name: str,
    numeric: Sequence[str],
    categories: Sequence[str],
    split: str,
) -> pd.DataFrame:
    if train.empty or predict.empty:
        return pd.DataFrame()
    model = make_model(model_name, numeric, categories)
    features = [*numeric, *categories]
    model.fit(train[features], train[TARGET])
    output_columns = [
        "signal_date",
        "signal_month",
        "ticker",
        "future_return_1m",
        "spy_future_return_1m",
        "future_excess_return_1m",
        "rf",
    ]
    kept_columns = [column for column in output_columns if column in predict.columns]
    output = predict[kept_columns].copy()
    output["predicted_excess_return"] = model.predict(predict[features])
    output["model_name"] = model_name
    output["split"] = split
    return output


def training_rows_available_as_of(
    frame: pd.DataFrame,
    as_of: str | pd.Timestamp,
    target: str = TARGET,
) -> pd.DataFrame:
    """Return labeled rows whose holding period ended by the given date."""

    if "exit_date" not in frame.columns:
        raise ModelDataError("the model table must contain exit_date")
    cutoff = pd.Timestamp(as_of)
    exit_dates = pd.to_datetime(frame["exit_date"])
    return frame[frame[target].notna() & exit_dates.le(cutoff)].copy()


def walk_forward_predictions(
    model_table: pd.DataFrame,
    model_name: str,
    train_end: str = "2016-12-31",
    validation_end: str = "2020-12-31",
) -> pd.DataFrame:
    """Predict validation once, then retrain at the start of each test year."""

    frame = model_table.dropna(subset=[TARGET]).copy()
    frame["signal_date"] = pd.to_datetime(frame["signal_date"])
    numeric, categories = available_features(frame)

    train_end_date = pd.Timestamp(train_end)
    validation_end_date = pd.Timestamp(validation_end)
    initial_train = training_rows_available_as_of(frame, train_end_date)
    validation = frame[
        (frame["signal_date"] > train_end_date)
        & (frame["signal_date"] <= validation_end_date)
    ]
    outputs = [
        _predict_block(
            initial_train,
            validation,
            model_name,
            numeric,
            categories,
            "validation",
        )
    ]

    test = frame[frame["signal_date"] > validation_end_date]
    for year in sorted(test["signal_date"].dt.year.unique()):
        year_start = pd.Timestamp(year=int(year), month=1, day=1)
        year_end = pd.Timestamp(year=int(year), month=12, day=31)
        past = training_rows_available_as_of(frame, year_start)
        current = test[
            (test["signal_date"] >= year_start) & (test["signal_date"] <= year_end)
        ]
        outputs.append(
            _predict_block(
                past,
                current,
                model_name,
                numeric,
                categories,
                "test",
            )
        )

    non_empty = [output for output in outputs if not output.empty]
    if not non_empty:
        raise ModelDataError("no validation or test rows were available")
    return pd.concat(non_empty, ignore_index=True).sort_values(
        ["signal_date", "ticker"]
    )


def _predict_classifier_block(
    train: pd.DataFrame,
    predict: pd.DataFrame,
    numeric: Sequence[str],
    categories: Sequence[str],
    split: str,
    model_name: str,
) -> pd.DataFrame:
    if train.empty or predict.empty:
        return pd.DataFrame()
    model = make_top3_classifier(numeric, categories)
    features = [*numeric, *categories]
    model.fit(train[features], train[TOP3_TARGET].astype(int))
    output_columns = [
        "signal_date",
        "signal_month",
        "ticker",
        "future_return_1m",
        "spy_future_return_1m",
        "future_excess_return_1m",
        "is_top3_next_month",
        "rf",
    ]
    kept_columns = [column for column in output_columns if column in predict.columns]
    output = predict[kept_columns].copy()
    probability = model.predict_proba(predict[features])[:, 1]
    output["predicted_top3_probability"] = probability
    output["predicted_excess_return"] = probability
    output["model_name"] = model_name
    output["split"] = split
    return output


def walk_forward_top3_predictions(
    model_table: pd.DataFrame,
    train_end: str = "2016-12-31",
    validation_end: str = "2020-12-31",
    include_ticker: bool = True,
    model_name: str = "logistic_top3",
) -> pd.DataFrame:
    """Create time-safe top-three probability predictions."""

    frame = model_table.dropna(subset=[TOP3_TARGET]).copy()
    frame["signal_date"] = pd.to_datetime(frame["signal_date"])
    numeric, categories = available_features(frame)
    if not include_ticker:
        categories = [column for column in categories if column != "ticker"]
    train_end_date = pd.Timestamp(train_end)
    validation_end_date = pd.Timestamp(validation_end)
    initial_train = training_rows_available_as_of(
        frame,
        train_end_date,
        target=TOP3_TARGET,
    )
    validation = frame[
        (frame["signal_date"] > train_end_date)
        & (frame["signal_date"] <= validation_end_date)
    ]
    outputs = [
        _predict_classifier_block(
            initial_train,
            validation,
            numeric,
            categories,
            "validation",
            model_name,
        )
    ]

    test = frame[frame["signal_date"] > validation_end_date]
    for year in sorted(test["signal_date"].dt.year.unique()):
        year_start = pd.Timestamp(year=int(year), month=1, day=1)
        year_end = pd.Timestamp(year=int(year), month=12, day=31)
        past = training_rows_available_as_of(
            frame,
            year_start,
            target=TOP3_TARGET,
        )
        current = test[
            (test["signal_date"] >= year_start) & (test["signal_date"] <= year_end)
        ]
        outputs.append(
            _predict_classifier_block(
                past,
                current,
                numeric,
                categories,
                "test",
                model_name,
            )
        )

    non_empty = [output for output in outputs if not output.empty]
    if not non_empty:
        raise ModelDataError("no classifier validation or test rows were available")
    return pd.concat(non_empty, ignore_index=True).sort_values(
        ["signal_date", "ticker"]
    )


def _top_n_sets(
    group: pd.DataFrame,
    score_column: str,
    top_n: int = 3,
) -> tuple[set[str], set[str]]:
    cutoff = group[score_column].nlargest(top_n).min()
    predicted = set(group.loc[group[score_column].ge(cutoff), "ticker"])
    actual = set(group.nlargest(top_n, "future_excess_return_1m")["ticker"])
    return predicted, actual


def evaluate_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Return error, rank quality, and top-three overlap by split."""

    def rank_correlation(group: pd.DataFrame) -> float:
        predicted = group["predicted_excess_return"]
        actual = group["future_excess_return_1m"]
        if predicted.nunique() < 2 or actual.nunique() < 2:
            return np.nan
        return float(predicted.corr(actual, method="spearman"))

    rows: list[dict[str, object]] = []
    for (model_name, split), frame in predictions.groupby(["model_name", "split"]):
        rank_correlations = frame.groupby("signal_date").apply(
            rank_correlation,
            include_groups=False,
        )
        precisions = []
        recalls = []
        selected_counts = []
        for _, group in frame.groupby("signal_date"):
            predicted, actual = _top_n_sets(group, "predicted_excess_return")
            correct = len(predicted & actual)
            precisions.append(correct / len(predicted))
            recalls.append(correct / len(actual))
            selected_counts.append(len(predicted))
        rows.append(
            {
                "model_name": model_name,
                "split": split,
                "rows": len(frame),
                "mae": mean_absolute_error(
                    frame["future_excess_return_1m"],
                    frame["predicted_excess_return"],
                ),
                "mean_monthly_rank_correlation": rank_correlations.mean(),
                "mean_top3_precision": float(np.mean(precisions)),
                "mean_top3_recall": float(np.mean(recalls)),
                "mean_selected_count": float(np.mean(selected_counts)),
            }
        )
    return pd.DataFrame(rows)


def evaluate_top3_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Evaluate top-three probabilities without treating them as return forecasts."""

    rows: list[dict[str, object]] = []
    for (model_name, split), frame in predictions.groupby(["model_name", "split"]):
        target = frame[TOP3_TARGET].astype(int)
        probability = frame["predicted_top3_probability"]
        correlations = []
        precisions = []
        recalls = []
        for _, group in frame.groupby("signal_date"):
            correlations.append(
                group["predicted_top3_probability"].corr(
                    group["future_excess_return_1m"],
                    method="spearman",
                )
            )
            predicted, actual = _top_n_sets(
                group,
                "predicted_top3_probability",
            )
            correct = len(predicted & actual)
            precisions.append(correct / len(predicted))
            recalls.append(correct / len(actual))
        rows.append(
            {
                "model_name": model_name,
                "split": split,
                "rows": len(frame),
                "roc_auc": roc_auc_score(target, probability),
                "brier_score": brier_score_loss(target, probability),
                "mean_monthly_rank_correlation": float(np.nanmean(correlations)),
                "mean_top3_precision": float(np.mean(precisions)),
                "mean_top3_recall": float(np.mean(recalls)),
            }
        )
    return pd.DataFrame(rows)


def latest_signal_date(frame: pd.DataFrame) -> pd.Timestamp:
    """Return the newest completed signal date, skipping a partial month."""

    signal_dates = sorted(frame["signal_date"].dropna().unique())
    if not signal_dates:
        raise ModelDataError("the model table contains no signal dates")
    newest_date = pd.Timestamp(signal_dates[-1])
    expected_month_end = newest_date + pd.offsets.BMonthEnd(0)
    if newest_date.normalize() < expected_month_end.normalize():
        if len(signal_dates) < 2:
            raise ModelDataError("no completed signal month is available")
        return pd.Timestamp(signal_dates[-2])
    return newest_date


def latest_predictions(
    model_table: pd.DataFrame,
    model_name: str = HEADLINE_MODEL,
) -> pd.DataFrame:
    """Train on every labeled past row and rank the newest completed month.

    Regression models score a sector by its predicted excess return. The
    classifier scores it by the probability of finishing in the top three.
    The two are not comparable as numbers, only as an ordering, which is why
    `score_type` travels with the result.
    """

    frame = model_table.copy()
    frame["signal_date"] = pd.to_datetime(frame["signal_date"])
    numeric, categories = available_features(frame)
    latest_date = latest_signal_date(frame)
    current = frame[frame["signal_date"] == latest_date].copy()

    classifying = model_name in CLASSIFIER_MODELS
    target = TOP3_TARGET if classifying else TARGET
    train = training_rows_available_as_of(frame, latest_date, target=target)
    if train.empty or current.empty:
        raise ModelDataError("latest predictions need past labels and current rows")

    features = [*numeric, *categories]
    if classifying:
        model = make_top3_classifier(numeric, categories)
        model.fit(train[features], train[target].astype(int))
        score = model.predict_proba(current[features])[:, 1]
        score_type = "top3_probability"
    else:
        model = make_model(model_name, numeric, categories)
        model.fit(train[features], train[target])
        score = model.predict(current[features])
        score_type = "excess_return"

    output = current[["signal_date", "signal_month", "ticker"]].copy()
    output["model_name"] = model_name
    output["score_type"] = score_type
    output["predicted_score"] = score
    output["predicted_rank"] = (
        output["predicted_score"].rank(method="min", ascending=False).astype(int)
    )
    cutoff = output["predicted_score"].nlargest(3).min()
    output["selected_top3"] = output["predicted_score"].ge(cutoff)
    return output.sort_values(
        ["predicted_score", "ticker"], ascending=[False, True]
    ).reset_index(drop=True)


def latest_predictions_by_model(
    model_table: pd.DataFrame,
    model_names: Sequence[str] = LATEST_SIGNAL_MODELS,
) -> pd.DataFrame:
    """Rank the newest completed month once per model.

    No single model earned the right to speak for the project, so the signal
    file reports all of them and lets the disagreement show.
    """

    frames = [latest_predictions(model_table, name) for name in model_names]
    return pd.concat(frames, ignore_index=True)
