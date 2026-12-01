"""Plot paired differences in CRPS for the rolling medal forecasts."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, StrMethodFormatter
import numpy as np


HERE = Path(__file__).resolve().parent
STYLE = HERE.parents[2] / ".agents" / "skills" / "mcm-paper-figures" / "assets" / "paper.mplstyle"
NAVY = "#235789"
TEAL = "#28766d"
SLATE = "#526275"
INK = "#193b59"


def main():
    plt.style.use(STYLE)
    plt.rcParams["figure.constrained_layout.use"] = False
    with (HERE / "corrected_point_distribution_comparison.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    years = sorted({int(row["year"]) for row in rows})
    scores = {(row["model"], row["outcome"], int(row["year"])): float(row["crps"]) for row in rows}
    comparisons = (("sport_national_anchor", "Sport shares with national calibration", SLATE, "o", -0.13),
                   ("calibrated_anchor", "Same baseline with first-medal calibration", TEAL, "s", 0.13))
    deltas = {outcome: {model: np.array([scores["joint_model", outcome, year] - scores[model, outcome, year]
                                        for year in years]) for model, *_ in comparisons}
              for outcome in ("gold", "total")}
    extent = max(abs(series).max() for values in deltas.values() for series in values.values())
    limit = max(0.04, np.ceil(extent * 100) / 100 + 0.004)
    step = 0.02 if limit <= .085 else 0.04

    fig = plt.figure(figsize=(6.9, 2.95))
    gold = fig.add_axes((.09, .25, .417, .49))
    total = fig.add_axes((.563, .25, .417, .49), sharex=gold, sharey=gold)
    total.tick_params(labelleft=False)
    y = np.arange(len(years))
    for ax, outcome in ((gold, "gold"), (total, "total")):
        panel_left = ax.get_position().x0
        fig.text(panel_left, .862, f"{outcome.title()} medals", fontweight="bold", color=INK, fontsize=10.4)
        primary = deltas[outcome]["calibrated_anchor"]
        fig.text(panel_left, .801, f"Mean {primary.mean():+.3f} vs calibrated anchor  |  lower in {(primary < 0).sum()}/{len(years)} Games",
                 va="bottom", fontsize=7.7, color=TEAL)
        ax.axvspan(-limit, 0, color="#eef6f4", zorder=0)
        ax.axvline(0, color="#778894", linewidth=0.9, zorder=2)
        ax.grid(axis="y", color="#e2eaf0", linewidth=0.65)
        ax.set_axisbelow(True)
        for model, _, color, marker, offset in comparisons:
            x = deltas[outcome][model]
            ax.hlines(y + offset, np.minimum(x, 0), np.maximum(x, 0), color=color, linewidth=0.9, alpha=.85, zorder=2)
            ax.scatter(x, y + offset, marker=marker, color=color, linewidth=.5, edgecolor="white", s=27, zorder=3)
        ax.set(xlim=(-limit, limit), ylim=(len(years) - .55, -.45), yticks=y, yticklabels=years)
        ax.xaxis.set_major_locator(MultipleLocator(step))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
        ax.tick_params(axis="both", length=3, color="#8d9eaa", pad=3)
    fig.text(.535, .118, "Adaptive minus anchor CRPS (medals per delegation)", ha="center", color=INK, fontsize=9)
    fig.text(.535, .055, "Negative values favor the adaptive model.", ha="center", color=SLATE, fontsize=7.8)
    handles = [Line2D([], [], color=color, marker=marker, linestyle="-", markersize=4.4, label=label)
               for _, label, color, marker, _ in comparisons]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.535, 1.012), frameon=False, ncol=2,
               fontsize=8.1, handlelength=1.25, columnspacing=1.4)
    fig.savefig(HERE.parents[1] / "paper_figures" / "rolling_crps_deltas.pdf", bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


if __name__ == "__main__":
    main()
