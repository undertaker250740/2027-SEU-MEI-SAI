"""Build the publication figures from the saved model results."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT = Path(__file__).resolve().parent.parent
STYLE = PROJECT / ".agents" / "skills" / "mcm-paper-figures" / "assets" / "paper.mplstyle"


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def grid(ax, axis="x"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#DCE3E8", linewidth=0.55)


def medal_forecast(folder, output):
    rows = load_csv(folder / "forecast_2028.csv")[:10]
    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.0), sharey=True)
    for ax, color, label in zip(axes, ("gold", "total"), ("Gold medals", "Total medals")):
        mean = np.array([float(r[color + "_mean"]) for r in rows])
        lo = [float(r[color + "_p05"]) for r in rows]
        hi = [float(r[color + "_p95"]) for r in rows]
        prior = [float(r[color + "_2024"]) for r in rows]
        ax.hlines(y, lo, hi, color="#235789", linewidth=1.2)
        ax.scatter(mean, y, color="#235789", s=24, zorder=3, label="2028 forecast and 90% PI")
        ax.scatter(prior, y, marker="D", facecolor="white", edgecolor="#AC4A20",
                   s=22, zorder=4, label="2024 observed")
        ax.set_xlabel(label)
        ax.set_xlim(left=0)
        grid(ax)
    axes[0].set_yticks(y, [r["noc"] for r in rows])
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right")
    fig.suptitle("Los Angeles 2028 medal forecast | Paris 2024 programme assumed", fontsize=10)
    fig.savefig(output / "01_medal_forecast.pdf")
    plt.close(fig)


def first_medals(folder, output):
    rows = load_csv(folder / "first_medal_count_2028.csv")
    n = np.array([int(r["first_medal_delegations"]) for r in rows])
    p = np.array([float(r["probability"]) for r in rows])
    last = np.flatnonzero(p)[-1] + 1
    mode = int(n[p.argmax()])
    simulations = json.loads((folder / "run_metadata.json").read_text(encoding="utf-8"))["simulations"]
    fig, ax = plt.subplots(figsize=(6.1, 3.3))
    bars = ax.bar(n[:last], p[:last] * 100, color="#85A6C3", edgecolor="#235789", linewidth=0.6)
    bars[mode].set_facecolor("#235789")
    ax.annotate(f"Mode: {mode} ({p[mode]:.1%})", (mode, 100 * p[mode]), (0, 7),
                textcoords="offset points", ha="center", fontsize=9)
    ax.set(xlabel="First-time medal-winning delegations", ylabel="Simulated probability (%)",
           ylim=(0, 100 * p.max() + 6), xticks=n[:last],
           title=f"First medals | {simulations:,} draws under the baseline programme")
    grid(ax, "y")
    fig.savefig(output / "02_first_medal_distribution.pdf")
    plt.close(fig)


def errors(folder, output):
    rows = load_csv(folder / "backtest.csv")
    models = [
        ("last_edition", "Previous Games", "#566371", "--", "^"),
        ("national_random_forest", "National random forest", "#AC4A20", ":", "s"),
        ("joint_model", "Joint share model", "#235789", "-", "o"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.45, 3.1), sharex=True)
    for ax, color, label in zip(axes, ("gold", "total"), ("Gold medals", "Total medals")):
        for method, name, ink, linestyle, marker in models:
            selected = [r for r in rows if r["model"] == method]
            years = [int(r["year"]) for r in selected]
            ax.plot(years, [float(r["mae_" + color]) for r in selected], color=ink,
                    linestyle=linestyle, marker=marker, label=name)
        ax.set(title=label, xlabel="Held-out Games", xticks=years)
        grid(ax, "y")
    axes[0].set_ylabel("MAE (medals per delegation)")
    axes[1].legend(loc="upper left")
    fig.savefig(output / "03_rolling_backtest.pdf")
    plt.close(fig)


def programme(folder, output):
    rows = load_csv(folder / "programme_summary.csv")
    labels = {
        "paris_no_home": "Paris mix, no home weight",
        "2016_mix_at_paris_size": "2016 mix, scaled",
        "2020_mix_at_paris_size": "2020 mix, scaled",
        "host_favoured_reallocation": "USA-favoured reallocation",
        "paris_roster_only": "Paris participants only",
    }
    rows = [r for r in rows if r["scenario"] in labels]
    fig, ax = plt.subplots(figsize=(6.8, 3.45))
    y = np.arange(len(rows))
    ax.axvline(0, color="#566371", linewidth=0.8)
    ax.barh(y - .17, [float(r["usa_delta_gold"]) for r in rows], height=.29, label="Gold",
            color="#235789")
    ax.barh(y + .17, [float(r["usa_delta_total"]) for r in rows], height=.29, label="Total",
            facecolor="#D2E2E0", edgecolor="#28766D", linewidth=.7, hatch="//")
    ax.set_yticks(y, [labels[r["scenario"]] for r in rows])
    ax.invert_yaxis()
    ax.set(xlabel="Change in expected USA medals vs. Paris baseline",
           title="Programme, home and roster scenarios | 329 gold medals in each")
    ax.legend(loc="center left")
    grid(ax)
    fig.savefig(output / "04_programme_sensitivity.pdf")
    plt.close(fig)


def additional(folder, output):
    coach = load_csv(folder / "coach_scenarios_2028.csv")
    hhi = load_csv(folder / "concentration_results.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.15), layout="constrained")
    y = np.arange(len(coach))
    point = np.array([float(r["increment_p50"]) for r in coach])
    lo = np.array([float(r["increment_p10"]) for r in coach])
    hi = np.array([float(r["increment_p90"]) for r in coach])
    axes[0].errorbar(point, y, xerr=(point - lo, hi - point), fmt="o", color="#235789", capsize=3)
    axes[0].set(yticks=y, yticklabels=[r["noc"] + " " + r["sport"] for r in coach],
                title="Coaching improvement scenarios", xlabel="Conditional medal gain (P10–P90)", xlim=(0, None))
    axes[0].invert_yaxis()
    y = np.arange(len(hhi))
    point = 100 * np.array([float(r["risk_delta_per_0_1_hhi"]) for r in hhi])
    lo = 100 * np.array([float(r["bootstrap_p025"]) for r in hhi])
    hi = 100 * np.array([float(r["bootstrap_p975"]) for r in hhi])
    axes[1].axvline(0, linewidth=.7, color="#566371", linestyle="--")
    axes[1].errorbar(point, y, xerr=(point - lo, hi - point), fmt="s", color="#28766D", capsize=3)
    axes[1].set(yticks=y, yticklabels=["3+ origin medals", "5+ origin medals"],
                title="Medal concentration and downside risk", xlabel="Risk change per 0.10 HHI (pp, 95% CI)")
    axes[1].invert_yaxis()
    for ax in axes:
        grid(ax)
    fig.savefig(output / "05_coach_and_concentration.pdf")
    plt.close(fig)


def adaptive_evidence(folder, output):
    gates = load_csv(folder / "adaptive_gates.csv")
    validation = load_csv(folder / "athlete_validation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.15))
    years = [int(row["year"]) for row in gates]
    attempted = [sum(int(row[key]) for key in row if key.startswith("grey_") and key != "grey_strength")
                 for row in gates]
    accepted = [int(row["grey_accepted_channels"]) for row in gates]
    fractions = 100 * np.asarray(accepted) / np.asarray(attempted)
    axes[0].plot(years, fractions, marker="o", color="#235789")
    axes[0].set(xlabel="Forecast edition", ylabel="Passing delegation–medal series (%)",
                title="Grey trend admissibility", xticks=years, ylim=(0, None))
    axes[0].tick_params(axis="x", labelrotation=30)
    grid(axes[0], "y")

    cohort, prior, posterior = [], [], []
    for history, text in (("one_edition", "1 edition"), ("multiple_editions", "2+ editions")):
        for medal, label in (("gold", "Gold"), ("non_gold", "Silver/bronze")):
            selection = [r for r in validation if r["athlete_history"] == history and r["medal_type"] == medal]
            n = [int(r["returning_athletes"]) for r in selection]
            prior.append(np.average([float(r["peer_brier"]) for r in selection], weights=n))
            posterior.append(np.average([float(r["posterior_brier"]) for r in selection], weights=n))
            cohort.append(f"{label}\n{text}")
    x = np.arange(len(cohort))
    axes[1].bar(x - 0.18, prior, width=0.32, label="Peer prior", color="#D4DFE8", edgecolor="#566371")
    axes[1].bar(x + 0.18, posterior, width=0.32, label="Athlete posterior", color="#235789")
    axes[1].set_xticks(x, cohort)
    axes[1].set(ylabel="Brier score (lower is better)", title="Athlete forecasts conditional on return", ylim=(0, 0.113))
    axes[1].legend(loc="upper left")
    grid(axes[1], "y")
    fig.savefig(output / "06_adaptive_evidence.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=PROJECT / "output" / "adaptive_model")
    args = parser.parse_args()
    plt.style.use(str(STYLE))
    folder = args.results / "figures"
    folder.mkdir(exist_ok=True)
    for draw in (medal_forecast, first_medals, errors, programme, additional):
        draw(args.results, folder)
    if (args.results / "adaptive_gates.csv").is_file():
        adaptive_evidence(args.results, folder)


if __name__ == "__main__":
    main()
