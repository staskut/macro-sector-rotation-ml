"""Render the report charts used in the README.

Figures are generated from the saved reports rather than drawn by hand, so a
reviewer can rebuild every picture in this project with one command and check
it against the numbers.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

FIGURE_DIRECTORY = Path("docs/images")
BENCHMARK = "spy_benchmark"

# One colour per strategy, shared by every figure so the eye can follow a
# strategy from one chart to the next.
PALETTE = {
    "logistic_top3": "#1f4e79",
    "logistic_top3_no_ticker": "#4a90c2",
    "validation_static_top3": "#7b9e3f",
    "equal_weight_all": "#b58b2c",
    "decision_tree": "#9467bd",
    "random_forest": "#d1733f",
    "momentum_6m": "#8c8c8c",
    "ridge": "#c0504d",
    BENCHMARK: "#111111",
}
LABELS = {
    "logistic_top3": "Top-three classifier",
    "logistic_top3_no_ticker": "Classifier, no sector identity",
    "validation_static_top3": "Fixed sectors from validation",
    "equal_weight_all": "Equal weight, all sectors",
    "decision_tree": "Decision tree",
    "random_forest": "Random forest",
    "momentum_6m": "Six-month momentum",
    "ridge": "Ridge",
    BENCHMARK: "SPY benchmark",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#cccccc",
            "axes.grid": True,
            "grid.color": "#e8e8e8",
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "legend.frameon": False,
        }
    )


def _label(name: str) -> str:
    return LABELS.get(name, name)


def _colour(name: str) -> str:
    return PALETTE.get(name, "#999999")


def equity_curves(monthly: pd.DataFrame, destination: Path) -> Path:
    """Plot the growth of one dollar under each strategy."""

    frame = monthly.copy()
    frame["signal_date"] = pd.to_datetime(frame["signal_date"])
    order = (
        frame.groupby("strategy_name")["strategy_equity"]
        .last()
        .sort_values(ascending=False)
    )

    figure, axes = plt.subplots(figsize=(11, 6.5))
    for name in order.index:
        group = frame[frame["strategy_name"] == name].sort_values("signal_date")
        axes.plot(
            group["signal_date"],
            group["strategy_equity"],
            label=f"{_label(name)}  {group['strategy_equity'].iloc[-1]:.2f}x",
            color=_colour(name),
            linewidth=1.8,
        )

    reference = frame[frame["strategy_name"] == order.index[0]].sort_values(
        "signal_date"
    )
    axes.plot(
        reference["signal_date"],
        reference["benchmark_equity"],
        label=f"SPY benchmark  {reference['benchmark_equity'].iloc[-1]:.2f}x",
        color=PALETTE[BENCHMARK],
        linewidth=2.4,
        linestyle="--",
    )

    axes.set(
        title="Growth of $1 over the untouched walk-forward test",
        ylabel="Portfolio value",
        xlabel=None,
    )
    axes.legend(loc="upper left", fontsize=9.5)
    axes.margins(x=0.01)
    figure.text(
        0.5,
        0.015,
        "69 monthly decisions, January 2021 to September 2026, "
        "5 basis points per unit of turnover.",
        ha="center",
        fontsize=9,
        color="#666666",
    )
    figure.tight_layout(rect=(0, 0.035, 1, 1))
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


def tilt_against_timing(
    tilt: pd.DataFrame,
    significance: pd.DataFrame,
    destination: Path,
) -> Path:
    """Plot what monthly re-ranking added, against the noise it must clear."""

    merged = tilt.merge(
        significance[["strategy_name", "p_value", "null_standard_deviation"]],
        on="strategy_name",
        how="left",
    ).sort_values("timing_cagr_gap")

    gaps = (merged["timing_cagr_gap"] * 100).to_numpy()
    spread = (merged["null_standard_deviation"] * 100).fillna(0.0).to_numpy()
    positions = list(range(len(merged)))

    figure, axes = plt.subplots(figsize=(11, 6))
    limit = max(abs(gaps).max(), spread.max()) * 1.2
    axes.set_xlim(-limit, limit * 1.55)

    # The null band sits behind each bar, so a gap that fails to escape the
    # noise is visibly inside it rather than merely annotated as such.
    for position, deviation in zip(positions, spread, strict=True):
        axes.add_patch(
            Rectangle(
                (-deviation, position - 0.38),
                2 * deviation,
                0.76,
                facecolor="#e4e4e4",
                edgecolor="none",
                zorder=0,
            )
        )

    colours = ["#2e7d32" if gap > 0 else "#c0504d" for gap in gaps]
    axes.barh(positions, gaps, color=colours, height=0.52, zorder=2)
    axes.axvline(0, color="#333333", linewidth=1, zorder=3)

    label_x = limit * 1.18
    axes.text(
        label_x,
        len(merged) - 0.3,
        "p-value",
        fontsize=9.5,
        color="#333333",
        fontweight="bold",
        va="center",
    )
    for position, p_value in zip(positions, merged["p_value"], strict=True):
        text = "—" if pd.isna(p_value) else f"{p_value:.2f}"
        weight = "bold" if not pd.isna(p_value) and p_value < 0.20 else "normal"
        axes.text(
            label_x,
            position,
            text,
            fontsize=9.5,
            color="#555555",
            fontweight=weight,
            va="center",
        )

    axes.set_yticks(positions)
    axes.set_yticklabels([_label(name) for name in merged["strategy_name"]])
    axes.set_ylim(-0.7, len(merged) - 0.1)
    axes.set(
        title="What monthly re-ranking added, against the noise it must clear",
        xlabel="Strategy minus its fixed-weight twin (percentage points a year)",
    )
    axes.grid(axis="y", visible=False)
    # Ticks stop at the data; the space on the right belongs to the p column.
    axes.set_xticks([tick for tick in axes.get_xticks() if abs(tick) <= limit])

    figure.text(
        0.5,
        0.015,
        "The grey band is one standard deviation of the shuffled-month null. "
        "A bar that stays inside it is indistinguishable from chance.",
        ha="center",
        fontsize=9,
        color="#666666",
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


def cost_sensitivity(costs: pd.DataFrame, destination: Path) -> Path:
    """Plot annual growth against the assumed trading cost."""

    table = costs.pivot_table(
        index="cost_bps", columns="strategy_name", values="cagr"
    )
    order = table.iloc[0].sort_values(ascending=False).index

    figure, axes = plt.subplots(figsize=(11, 6))
    for name in order:
        style = "--" if name == BENCHMARK else "-"
        axes.plot(
            table.index,
            table[name] * 100,
            label=_label(name),
            color=_colour(name),
            linewidth=2.4 if name == BENCHMARK else 1.8,
            linestyle=style,
            marker="o",
            markersize=4,
        )

    axes.set(
        title="Annual growth as trading costs rise",
        xlabel="Trading cost (basis points per unit of turnover)",
        ylabel="Annual growth (%)",
    )
    axes.set_xticks(list(table.index))
    axes.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9.5)
    figure.text(
        0.5,
        0.015,
        "SPY is flat because buy and hold never trades. "
        "High-turnover strategies fall fastest.",
        ha="center",
        fontsize=9,
        color="#666666",
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


def build_figures(results_directory: Path, destination: Path) -> list[Path]:
    """Render every README chart from the saved reports."""

    _style()
    destination.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    monthly_path = results_directory / "monthly_returns.csv"
    if monthly_path.exists():
        written.append(
            equity_curves(
                pd.read_csv(monthly_path), destination / "equity_curves.png"
            )
        )

    tilt_path = results_directory / "tilt_decomposition.csv"
    significance_path = results_directory / "significance.csv"
    if tilt_path.exists() and significance_path.exists():
        written.append(
            tilt_against_timing(
                pd.read_csv(tilt_path),
                pd.read_csv(significance_path),
                destination / "tilt_against_timing.png",
            )
        )

    costs_path = results_directory / "cost_sensitivity.csv"
    if costs_path.exists():
        written.append(
            cost_sensitivity(
                pd.read_csv(costs_path), destination / "cost_sensitivity.png"
            )
        )

    if not written:
        raise FileNotFoundError(
            f"no reports found in {results_directory}. Run research first."
        )
    return written
