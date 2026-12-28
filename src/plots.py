import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from src.data import START, END, COOL

BLUE, ORANGE = "#0072B2", "#D55E00"


def save(fig, folder, name):
    fig.tight_layout()
    fig.savefig(folder / (name + ".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def balance_figures(df, base, folder):
    folder.mkdir(parents=True, exist_ok=True)
    data = (
        df[df.date <= COOL].groupby(["date", "assignment"]).response.sum().unstack()
        / 1e6
    )
    fig, ax = plt.subplots(figsize=(9, 4))
    for arm, label, color in [(1, "Treatment", BLUE), (2, "Control", ORANGE)]:
        ax.plot(data.index, data[arm], label=label, color=color, linewidth=1)
    ax.axvspan(
        START, END + pd.Timedelta(days=1), color="#b3cde3", alpha=0.5, label="Test"
    )
    ax.axvspan(
        END + pd.Timedelta(days=1),
        COOL + pd.Timedelta(days=1),
        color="#ddd",
        alpha=0.6,
        label="Cooldown",
    )
    ax.set(
        title="Daily response across the two market groups",
        ylabel="Response (millions)",
        xlabel="2020 · unshaded dates are pretest",
    )
    ax.legend(ncol=4, fontsize=8)
    save(fig, folder, "daily-response")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(
        base.control_response / 1e6,
        base.treatment_response / 1e6,
        color=BLUE,
        alpha=0.65,
    )
    limit = base[["control_response", "treatment_response"]].max().max() / 1e6 * 1.05
    ax.plot([0, limit], [0, limit], color="#555", ls="--", label="Equal response")
    ax.set(
        xlim=(0, limit),
        ylim=(0, limit),
        aspect="equal",
        title="Do matched markets start at similar sizes?",
        xlabel="Control pretest response (millions)",
        ylabel="Treatment pretest response (millions)",
    )
    ax.legend()
    save(fig, folder, "baseline-scatter")
    fig, ax = plt.subplots(figsize=(9, 4))
    v = base.baseline_imbalance.sort_values()
    ax.bar(np.arange(len(v)), v, color=np.where(v >= 0, BLUE, ORANGE))
    ticks = np.arange(0, len(v), 5)
    ax.set_xticks(ticks, v.index[ticks])
    ax.axhline(0, color="#444", lw=0.8)
    for bound in [-0.25, 0.25]:
        ax.axhline(bound, ls=":", color="#777")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(
        title="Baseline response differences within matched pairs",
        xlabel="Pair ID, ordered by imbalance",
        ylabel="Difference / pair mean",
    )
    save(fig, folder, "baseline-imbalance")
