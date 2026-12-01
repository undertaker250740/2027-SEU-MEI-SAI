"""Draw manuscript figures directly from the final model's published CSVs."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np


FOLDER = Path(__file__).resolve().parent
PROJECT = FOLDER.parent
RESULTS = PROJECT / "output" / "adaptive_model"
VALIDATION = FOLDER / "validation"
STYLE = PROJECT / ".agents" / "skills" / "mcm-paper-figures" / "assets" / "paper.mplstyle"
NAVY = "#235789"
TEAL = "#28766d"
ORANGE = "#ac4a20"
SLATE = "#526275"
PALE = "#b9d4df"


def rows(name):
    return read_csv(RESULTS / name)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def setup_panel(ax, letter, title, grid="x"):
    ax.set_title(f"{letter}   {title}", loc="left", fontsize=10.2, fontweight="bold", color="#193b59", pad=22)
    ax.grid(axis=grid, color="#e3e9ee", linewidth=.65)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=3, color="#a8b8c4", pad=3.5)


def legend_points(ax, entries, *, anchor):
    points = [Line2D([], [], color=color, marker=marker, linestyle="none", markersize=5, label=label)
              for marker, color, label in entries]
    ax.legend(handles=points, loc="lower left", bbox_to_anchor=anchor, ncols=len(entries),
              frameon=False, fontsize=7.5, columnspacing=.9, handletextpad=.3, handlelength=1)


def rolling_backtest(output):
    source = rows("backtest.csv")
    years = sorted({int(r["year"]) for r in source})
    by_model = {(r["model"], int(r["year"])): r for r in source}
    styles = [("last_edition", "Previous Games", SLATE, "s", "--"),
              ("national_random_forest", "Random forest", ORANGE, "^", ":"),
              ("joint_model", "Adaptive", NAVY, "o", "-")]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.1))
    for ax, metric, label, tag in zip(axes, ("mae_gold", "mae_total"), ("Gold medals", "Total medals"), "AB"):
        setup_panel(ax, tag, label, grid="y")
        x = np.arange(len(years))
        ax.axvspan(3.77, 4.23, color="#eef3f6", zorder=0)
        for model, text, color, marker, linestyle in styles:
            values = [float(by_model[model, year][metric]) for year in years]
            ax.plot(x, values, color=color, marker=marker, ls=linestyle, ms=4.8 if model == "joint_model" else 4,
                    lw=1.85 if model == "joint_model" else 1.1, label=text)
        ax.set(xticks=x, xticklabels=years, xlabel="Held-out Summer Games", ylabel="MAE (medals per delegation)")
    axes[0].legend(loc="upper left", fontsize=7.8)
    fig.savefig(output / "rolling_backtest_redrawn.pdf")
    plt.close(fig)


def first_medal_candidates(output):
    candidates = [r for r in rows("forecast_2028.csv") if r["first_medal_candidate"] == "1"]
    leaders = sorted(candidates, key=lambda r: (-float(r["p_first_medal"]), r["noc"]))[:8]
    values = [100 * float(r["p_first_medal"]) for r in leaders]
    labels = [r["delegation"] for r in leaders]
    fig, ax = plt.subplots(figsize=(6.25, 3.30))
    positions = np.arange(len(leaders))
    ax.barh(positions, values, height=0.61, color=[NAVY] * 2 + ["#b9d4df"] * 6, edgecolor=NAVY, linewidth=0.55)
    for pos, value in zip(positions, values):
        ax.text(value + .22, pos, f"{value:.2f}%", va="center", color="#243043", fontsize=8.5)
    ax.set(yticks=positions, yticklabels=labels, xlabel="Probability of at least one medal (%)", xlim=(0, 15.7))
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e0e7ec", linewidth=.65)
    ax.tick_params(axis="y", length=0)
    fig.savefig(output / "first_medal_candidates.pdf")
    plt.close(fig)


def sport_matrix(output):
    source = rows("sport_contributions_2028.csv")
    teams = ["USA", "CHN", "JPN", "AUS", "GBR", "FRA", "NED", "ITA", "GER", "KOR"]
    expected = {(r["noc"], r["sport"]): float(r["expected_total"]) for r in source}
    weights = {(r["noc"], r["sport"]): 100 * float(r["share_of_delegation_total"]) for r in source}
    sports = sorted({key[1] for key in expected}, key=lambda s: (-sum(expected.get((noc, s), 0) for noc in teams), s))[:9]
    matrix = np.array([[weights.get((noc, sport), 0) for sport in sports] for noc in teams])
    fig, ax = plt.subplots(figsize=(6.55, 4.02))
    heat = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=40, aspect="auto")
    ax.set_xticks(range(len(sports)), sports, rotation=34, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(teams)), teams)
    ax.set_xticks(np.arange(-.5, len(sports), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(teams), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:.0f}" if value >= .5 else "·", ha="center", va="center", fontsize=7.6,
                color="white" if value >= 26 else "#172d40")
    bar = fig.colorbar(heat, ax=ax, shrink=.79, pad=.025, ticks=[0, 10, 20, 30, 40])
    bar.set_label("Share of delegation's anticipated medals (%)", fontsize=8)
    bar.outline.set_visible(False)
    fig.savefig(output / "sport_profile.pdf")
    plt.close(fig)


def evidence_weights(output):
    source = {(r["noc"], r["sport"], r["medal_type"]): r for r in rows("adaptive_local_weights_2028.csv")}
    cases = [("AFG", "Aquatics"), ("USA", "Aquatics"), ("JPN", "Wrestling"), ("ITA", "Fencing")]
    keys = ["project_weight", "national_weight", "athlete_weight", "grey_weight"]
    labels = ["Sport baseline", "National strength", "Athlete evidence", "Grey trend"]
    fig, ax = plt.subplots(figsize=(6.5, 2.28))
    y = np.arange(len(cases))
    left = np.zeros(len(cases))
    for key, label, color in zip(keys, labels, (NAVY, TEAL, PALE, ORANGE)):
        weights = 100 * np.array([float(source[(*case, "gold")][key]) for case in cases])
        ax.barh(y, weights, left=left, height=.61, color=color, label=label, edgecolor="white", linewidth=.55)
        for pos, offset, weight in zip(y, left, weights):
            if weight >= 7:
                ax.text(offset + weight / 2, pos, f"{weight:.0f}%", va="center", ha="center", fontsize=8,
                        color="#172d40" if color == PALE else "white")
        left += weights
    ax.set(yticks=y, yticklabels=[f"{noc} · {sport}" for noc, sport in cases], xlabel="Local combination weight (%)",
           xlim=(0, 100), xticks=np.arange(0, 101, 20))
    ax.invert_yaxis()
    ax.legend(ncols=4, loc="upper center", bbox_to_anchor=(.50, 1.24), columnspacing=1.1, handlelength=1.2)
    ax.tick_params(axis="y", length=0)
    fig.savefig(output / "local_evidence_weights.pdf")
    plt.close(fig)


def fixed_pool_example(output):
    baseline = np.array([.60, .30, .10])
    adjusted = baseline * [1, 1, 2]
    adjusted /= adjusted.sum()
    fig, ax = plt.subplots(figsize=(6.5, 1.53))
    labels = ["Delegation A", "Delegation B", "First-medal candidate"]
    allocations = 10 * np.stack([baseline, adjusted])
    left = np.zeros(len(allocations))
    for values, label, color in zip(allocations.T, labels, (NAVY, TEAL, ORANGE)):
        ax.barh([0, 1], values, height=.56, left=left, color=color, label=label, edgecolor="white", linewidth=.7)
        for y, start, value in zip([0, 1], left, values):
            ax.text(start + value/2, y, f"{value:.2f}", color="white", ha="center", va="center", fontsize=8.1)
        left += values
    ax.set(yticks=[0, 1], yticklabels=["Before calibration", "After calibration"], xlim=(0, 10),
           xticks=np.arange(0, 11, 2), xlabel="Expected medals from a fixed pool of ten")
    ax.invert_yaxis()
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(.5, 1.4), columnspacing=1.05)
    ax.tick_params(axis="y", length=0)
    fig.savefig(output / "fixed_pool_example.pdf")
    plt.close(fig)


def ablation(output):
    paris = {r["variant"]: r for r in rows("adaptive_ablation.csv") if r["year"] == "2024"}
    base = paris["adaptive_before_first_calibration"]
    variants = [("project_model_only", "Sport baseline only"), ("adaptive_without_national", "Omit national strength"),
                ("adaptive_without_athletes", "Omit athlete evidence"), ("adaptive_without_grey", "Omit grey trend"),
                ("fixed_all_experts", "Fix global weights")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.95), sharey=True)
    y = np.arange(len(variants))
    for ax, field, title, tag in zip(axes, ("gold_mae", "total_mae"), ("Gold medals", "Total medals"), ("A", "B")):
        delta = [float(paris[key][field]) - float(base[field]) for key, _ in variants]
        setup_panel(ax, tag, title)
        ax.axvline(0, color=SLATE, lw=.85)
        for pos, val in zip(y, delta):
            color = TEAL if val < -0.0005 else ORANGE if val > 0.0005 else SLATE
            ax.hlines(pos, 0, val, lw=2.0, color=color)
            ax.scatter(val, pos, marker="o" if val <= 0 else "s", color=color, s=28, zorder=3)
            label = f"{val:+.3f}" if abs(val) >= .0005 else "0.000"
            ax.annotate(label, (val, pos), xytext=(5 if val >= 0 else -5, 0), textcoords="offset points",
                        ha="left" if val >= 0 else "right", va="center", color=color, fontsize=8, weight="bold")
        ax.set(xlim=(-.036, .033), xticks=[-.02, 0, .02], xlabel="Change in MAE (medals per delegation)")
        ax.xaxis.set_major_formatter("{x:.2f}")
    axes[0].set_yticks(y, [label for _, label in variants])
    axes[0].invert_yaxis()
    fig.savefig(output / "paris_component_ablation.pdf")
    plt.close(fig)


def simulation_stability(output):
    data = read_csv(FOLDER / "forecast_seed_sensitivity.csv")
    y = np.arange(len(data))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.08), sharey=True)
    setup_panel(axes[0], "A", "Two leading first-medal counts")
    setup_panel(axes[1], "B", "Mean first-medal count")
    for pos, row in zip(y, data):
        two, three = [100*float(row[key]) for key in ("p_first_count_2", "p_first_count_3")]
        axes[0].hlines(pos, two, three, color="#a8b8c4", lw=1.3)
        axes[0].scatter(two, pos, color=ORANGE, marker="s", s=23, zorder=3)
        axes[0].scatter(three, pos, color=NAVY, marker="o", s=26, zorder=3)
    axes[0].set(xlim=(20.5, 24.33), xlabel="Simulated probability (%)")
    legend_points(axes[0], [("s", ORANGE, "Exactly two"), ("o", NAVY, "Exactly three")], anchor=(.02, 1.025))
    analytical = 3.12208448006042
    values = [float(r["first_medal_mean"]) for r in data]
    axes[1].axvline(analytical, lw=1, ls=(0, (3, 2)), color=TEAL, zorder=2)
    axes[1].scatter(values, y, color=NAVY, s=26, zorder=3)
    axes[1].set(xlim=(3.09, 3.168), xticks=[3.10, 3.12, 3.14, 3.16], xlabel="Simulated mean (delegations)")
    axes[1].text(.025, 1.045, "Dashed line: analytical mean 3.122", va="bottom", color=TEAL,
                 fontsize=7.4, transform=axes[1].transAxes)
    axes[0].set_yticks(y, [f"Seed {r['seed']}" for r in data])
    axes[0].invert_yaxis()
    fig.savefig(output / "monte_carlo_stability.pdf")
    plt.close(fig)


def programme_responses(output):
    source = {(r["scenario"], r["noc"]): float(r["delta_total"]) for r in rows("programme_scenarios.csv")}
    teams = ["USA", "CHN", "JPN", "AUS", "GBR", "FRA", "NED", "ITA", "GER", "KOR"]
    cases = [("paris_no_home", "No U.S.\nhome weight"), ("2016_mix_at_paris_size", "Rio\nevent mix"),
             ("2020_mix_at_paris_size", "Tokyo\nevent mix"), ("host_favoured_reallocation", "Reassign\neight events"),
             ("paris_roster_only", "Paris\nparticipants")]
    matrix = np.array([[source[key, team] for key, _ in cases] for team in teams])
    limit = np.ceil(np.max(np.abs(matrix)))
    fig, ax = plt.subplots(figsize=(6.6, 3.25))
    heat = ax.imshow(matrix, cmap="RdBu", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), aspect="auto")
    ax.set_xticks(range(len(cases)), [label for _, label in cases])
    ax.set_yticks(range(len(teams)), teams)
    ax.tick_params(axis="both", length=0)
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:+.2f}", ha="center", va="center", fontsize=8.2,
                color="white" if abs(value) > limit * .63 else "#223244")
    ax.set_xticks(np.arange(-.5, len(cases), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(teams), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=.8)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(heat, ax=ax, shrink=.85, pad=.025)
    bar.set_label("Change in expected total medals")
    bar.outline.set_visible(False)
    fig.savefig(output / "programme_responses.pdf")
    plt.close(fig)


def coaching_assumptions(output):
    cases = rows("coach_case_evidence.csv")
    scenarios = rows("coach_scenarios_2028.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.65, 2.6), gridspec_kw={"width_ratios": [1, 1.3]})
    axes[0].axhline(0, color=SLATE, lw=.75, ls="--")
    for case, color, marker in zip(cases, (NAVY, ORANGE), ("o", "s")):
        label = f"{case['noc']} {case['case_year']}"
        axes[0].plot([0, 1], [float(case["matched_gap_year"]), float(case["matched_gap_next"])],
                     color=color, marker=marker, label=label)
    axes[0].set(xticks=[0, 1], xticklabels=["Case Games", "Next Games"], ylim=(-.68, 1.18),
                ylabel="Observed minus matched medals", title="Historical episodes")
    axes[0].legend(loc="lower left")
    ax = axes[1]
    y = np.arange(len(scenarios))
    half = np.array([float(r["increment_p50"]) for r in scenarios])
    full = np.array([float(r["full_transfer_increment_p50"]) for r in scenarios])
    ax.hlines(y, half, full, color=PALE, lw=2)
    ax.scatter(half, y, color=NAVY, s=29, label="Half transfer")
    ax.scatter(full, y, color=ORANGE, marker="s", s=25, label="Full transfer")
    ax.set(yticks=y, yticklabels=[f"{r['noc']} {r['sport']}" for r in scenarios],
           xlim=(0, 5), ylim=(-.45, len(scenarios)-.35), xlabel="Conditional median gain (medals)", title="Transfer sensitivity")
    ax.invert_yaxis()
    ax.legend(ncols=2, loc="upper center", bbox_to_anchor=(.50, 1.03), fontsize=7,
              columnspacing=.65, handletextpad=.3)
    ax.grid(axis="x", color="#e0e7ec", linewidth=.55)
    ax.set_axisbelow(True)
    fig.savefig(output / "coaching_assumptions.pdf")
    plt.close(fig)


def size_validation(output):
    data = [r for r in read_csv(VALIDATION / "rolling" / "rolling_metrics.csv") if r["axis"] == "previous_size"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.95), sharey=True)
    y = np.arange(len(data))
    setup_panel(axes[0], "A", "Total-medal point error")
    setup_panel(axes[1], "B", "Empirical interval coverage")
    for pos, row in zip(y, data):
        current, previous = float(row["mae_total"]), float(row["previous_mae_total"])
        axes[0].hlines(pos, previous, current, color="#a8b8c4", linewidth=1.5)
        axes[0].scatter(previous, pos, marker="s", color=ORANGE, s=25, zorder=3)
        axes[0].scatter(current, pos, marker="o", color=NAVY, s=26, zorder=3)
        diff = (current / previous - 1) * 100
        axes[0].annotate(f"{diff:+.1f}%", (max(previous, current), pos), xytext=(6, 0),
                         textcoords="offset points", va="center", fontsize=8, color=TEAL if diff < 0 else ORANGE)
        gold, total = 100 * float(row["coverage_gold"]), 100 * float(row["coverage_total"])
        axes[1].hlines(pos, gold, total, color="#a8b8c4", linewidth=1.5)
        axes[1].scatter(gold, pos, marker="D", color=NAVY, s=23, zorder=3)
        axes[1].scatter(total, pos, marker="o", color=TEAL, s=27, zorder=3)
        if pos == len(data) - 1:
            axes[1].annotate(f"{gold:.1f}%", (gold, pos), xytext=(-3, -11), textcoords="offset points", ha="center",
                             fontsize=7.5, color=NAVY)
            axes[1].annotate(f"{total:.1f}%", (total, pos), xytext=(3, 8), textcoords="offset points", ha="center",
                             fontsize=7.5, color=TEAL)
    axes[0].set(xscale="log", xlim=(.22, 17), xlabel="MAE (medals per delegation, log scale)")
    axes[0].set_xticks([.25, .5, 1, 2, 4, 8, 16], ["0.25", "0.5", "1", "2", "4", "8", "16"])
    axes[0].set_yticks(y, [f"{r['group']} medals  ·  n={r['n']}" for r in data])
    axes[0].set_ylim(-.57, len(data)-.39)
    axes[0].invert_yaxis()
    axes[1].axvline(90, color=SLATE, lw=.8, ls=(0, (3, 2)))
    axes[1].set(xlim=(80, 100), xticks=[80, 85, 90, 95, 100], xlabel="Coverage of the nominal 90% interval (%)")
    legend_points(axes[0], [("s", ORANGE, "Previous Games"), ("o", NAVY, "Adaptive")], anchor=(.03, 1.03))
    legend_points(axes[1], [("D", NAVY, "Gold"), ("o", TEAL, "Total")], anchor=(.03, 1.03))
    fig.savefig(output / "validation_by_prior_size.pdf")
    plt.close(fig)


def paris_errors(output):
    data = [r for r in read_csv(VALIDATION / "rolling" / "rolling_delegation.csv") if r["year"] == "2024"]
    actual = np.array([float(r["actual_total"]) for r in data])
    mean = np.array([float(r["expected_total"]) for r in data])
    residual = mean - actual
    within = np.array([r["covered_total"] == "1" for r in data])
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 3.07), gridspec_kw={"width_ratios": [1.08, 1]})
    setup_panel(axes[0], "A", "Observed vs. predicted", grid="both")
    setup_panel(axes[1], "B", "Largest signed errors")
    for mask, color, marker in ((within, NAVY, "o"), (~within, ORANGE, "x")):
        axes[0].scatter(actual[mask], mean[mask], s=20 if marker == "x" else 12, color=color,
                        marker=marker, alpha=.78 if marker == "x" else .55, zorder=3)
    bounds = [0, max(actual.max(), mean.max()) * 1.15]
    axes[0].plot(bounds, bounds, ls=(0, (3, 2)), color=SLATE, linewidth=.85)
    axes[0].set(xscale="symlog", yscale="symlog", xlim=bounds, ylim=bounds,
                xlabel="Observed total medals", ylabel="Predicted total medals")
    for axis in (axes[0].xaxis, axes[0].yaxis):
        axis.set_ticks([0, 1, 10, 100], ["0", "1", "10", "100"])
    axes[0].text(.96, .08, f"{int((~within).sum())} of {len(data)} outside 90% PI",
                 ha="right", va="bottom", transform=axes[0].transAxes, fontsize=8, color=ORANGE,
                 bbox={"facecolor": "white", "edgecolor": "none", "alpha": .94, "pad": 3})
    legend_points(axes[0], [("o", NAVY, "Inside 90% PI"), ("x", ORANGE, "Outside")], anchor=(0, 1.03))
    order = np.argsort(np.abs(residual))[-7:][::-1]
    y = np.arange(len(order))
    limits = (min(residual[order]) - 15, max(residual[order]) + 13)
    axes[1].axvline(0, color=SLATE, lw=.7)
    for pos, error in zip(y, residual[order]):
        color = NAVY if error < 0 else ORANGE
        axes[1].hlines(pos, 0, error, color=color, linewidth=2.1)
        axes[1].scatter(error, pos, s=33, marker="o" if error < 0 else "s", color=color, zorder=3)
        axes[1].annotate(f"{error:+.1f}", (error, pos), xytext=(5 if error > 0 else -5, 0),
                         textcoords="offset points", ha="left" if error > 0 else "right", va="center",
                         fontsize=8, color=color, weight="bold")
    names = [data[i]["noc"] + ("*" if data[i]["entered"] == "0" else "") for i in order]
    axes[1].set(xlim=limits, xlabel="Predicted minus observed (medals)", yticks=y, yticklabels=names)
    axes[1].text(.01, 1.04, "* Did not enter under this code", color=SLATE, fontsize=7.4,
                 transform=axes[1].transAxes, va="bottom")
    axes[1].invert_yaxis()
    fig.savefig(output / "paris_prediction_errors.pdf")
    plt.close(fig)


def first_calibration(output):
    path = VALIDATION / "rolling"
    scores = [r for r in read_csv(path / "first_medal_scores.csv") if r["year"] != "pooled"]
    summary = [r for r in read_csv(path / "first_medal_calibration.csv")
               if r["variant"] == "calibrated" and int(r["n"]) > 0]
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 3.14), gridspec_kw={"width_ratios": [1.05, 1]})
    setup_panel(axes[0], "A", "First-medal counts by Games", grid="y")
    setup_panel(axes[1], "B", "Reliability after calibration")
    matched = [r for r in scores if r["variant"] == "calibrated"]
    years = [r["year"] for r in matched]
    x = np.arange(len(years))
    axes[0].bar(x, [int(r["observed_winners"]) for r in matched], color="#d6e4eb", edgecolor="#a7bac8", width=.66,
                label="Observed")
    for variant, marker, color, label in (("unadjusted", "s", ORANGE, "Unadjusted"), ("calibrated", "o", NAVY, "Calibrated")):
        val = [float(r["expected_winners"]) for r in scores if r["variant"] == variant]
        axes[0].plot(x, val, marker=marker, color=color, label=label, markersize=4.5)
    axes[0].set(ylabel="Number of delegations", xticks=x, xticklabels=years, ylim=(0, 8))
    axes[0].legend(ncols=3, loc="lower left", bbox_to_anchor=(-.01, 1.015), fontsize=7,
                   columnspacing=.55, handletextpad=.3, handlelength=1.05)
    y = np.arange(len(summary))
    for pos, row in zip(y, summary):
        pred, obs = 100 * float(row["mean_probability"]), 100 * float(row["observed_rate"])
        axes[1].hlines(pos, pred, obs, color="#a8b8c4", linewidth=1.6)
        axes[1].scatter(pred, pos, marker="o", color=NAVY, s=28, zorder=3)
        axes[1].scatter(obs, pos, marker="D", color=ORANGE, s=24, zorder=3)
        side = max(pred, obs)
        axes[1].annotate(f"{obs - pred:+.1f} pp", (side, pos), xytext=(6, 0), textcoords="offset points",
                         ha="left", va="center", fontsize=8, color=SLATE)
    axes[1].set_yticks(y, [f"{100*float(r['bin_lower']):g}–{100*float(r['bin_upper']):g}%  ·  n={r['n']}"
                          for r in summary])
    axes[1].set(xlim=(0, 18.6), xticks=[0, 4, 8, 12, 16], xlabel="First-medal probability or rate (%)")
    axes[1].set_ylim(-.56, len(summary)-.41)
    axes[1].invert_yaxis()
    legend_points(axes[1], [("o", NAVY, "Predicted mean"), ("D", ORANGE, "Observed rate")], anchor=(.01, 1.03))
    fig.savefig(output / "first_medal_calibration.pdf")
    plt.close(fig)


def data_reconciliation(output):
    source = read_csv(VALIDATION / "robustness" / "edition_reconciliation.csv")
    y = np.arange(len(source))
    fig, axes = plt.subplots(1, 2, figsize=(7.06, 3.08), sharey=True)
    setup_panel(axes[0], "A", "How totals can mask discrepancies")
    setup_panel(axes[1], "B", "Exact delegation matches")
    gaps = [-int(r["undercount"]) for r in source]
    excess = [int(r["overcount"]) for r in source]
    net = [int(r["net_gap"]) for r in source]
    axes[0].barh(y, gaps, height=.55, color=ORANGE)
    axes[0].barh(y, excess, height=.55, color=TEAL)
    axes[0].scatter(net, y, marker="D", color=NAVY, s=16, zorder=4)
    axes[0].axvline(0, color=SLATE, lw=.75)
    axes[0].set(xlabel="Reconstructed minus official medals", xlim=(-42, 42))
    axes[0].text(.01, 1.04, "Shortfall  /  Excess   ◆ Net gap", va="bottom",
                 fontsize=7.4, color=SLATE, transform=axes[0].transAxes)
    rates = [100*int(row["exact_nocs"])/int(row["official_nocs"]) for row in source]
    axes[1].barh(y, rates, height=.52, color=["#cfdee7" if v >= 89 else "#dfad8e" for v in rates])
    for pos, (row, rate) in enumerate(zip(source, rates)):
        axes[1].annotate(f"{row['exact_nocs']}/{row['official_nocs']}", (rate, pos), xytext=(4, 0),
                         textcoords="offset points", va="center", fontsize=7.5, color=NAVY)
    axes[1].set(xlim=(0, 115), xticks=[0, 25, 50, 75, 100], xlabel="All three medal colors match (%)")
    axes[0].set_yticks(y, [r["year"] for r in source])
    axes[0].invert_yaxis()
    fig.savefig(output / "source_reconciliation.pdf")
    plt.close(fig)


def challenger_validation(output):
    data = read_csv(VALIDATION / "challenger" / "challenger_rolling.csv")
    reference = {r["year"]: r for r in data if r["model"] == "uniform"}
    challenger = [r for r in data if r["model"] == "size_conditioned" and r["year"] != "2004"]
    y = np.arange(len(challenger))
    delta = [1000*(float(r["brier"]) - float(reference[r["year"]]["brier"])) for r in challenger]
    beta = [float(r["beta"]) for r in challenger]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.86), sharey=True)
    setup_panel(axes[0], "A", "Additional first-medal Brier error")
    setup_panel(axes[1], "B", "Estimated size effect")
    for ax, values in zip(axes, (delta, beta)):
        ax.axvline(0, color=SLATE, lw=.8)
        for pos, value in zip(y, values):
            color = ORANGE if value > 0 else NAVY
            ax.hlines(pos, 0, value, color=color, lw=1.65)
            ax.scatter(value, pos, color=color, s=24, marker="s" if value > 0 else "o", zorder=3)
            ax.annotate(f"{value:+.3f}", (value, pos), xytext=(4 if value > 0 else -4, 0),
                        textcoords="offset points", ha="left" if value > 0 else "right", va="center",
                        color=color, fontsize=7.5)
    axes[0].set(xlim=(-.13, 2.57), xlabel=r"Challenger minus common multiplier ($\times 10^3$)")
    axes[1].set(xlim=(-.36, .24), xlabel=r"Roster-size coefficient $\beta$")
    axes[0].set_yticks(y, [r["year"] for r in challenger])
    axes[0].invert_yaxis()
    fig.savefig(output / "first_medal_challenger.pdf")
    plt.close(fig)


def downside_sensitivity(output):
    source = read_csv(VALIDATION / "robustness" / "concentration_grid.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.02, 2.7), sharex=True, sharey=True)
    y = np.arange(3)
    for ax, threshold, tag in zip(axes, ("3", "5", "10"), "ABC"):
        matches = [r for r in source if r["min_origin_medals"] == threshold]
        point = [float(r["risk_delta_pp_per_0_1_hhi"]) for r in matches]
        low = [float(r["bootstrap_p025_pp"]) for r in matches]
        high = [float(r["bootstrap_p975_pp"]) for r in matches]
        setup_panel(ax, tag, f"At least {threshold} medals")
        ax.axvline(0, linestyle=(0, (3, 2)), color=SLATE, lw=.8)
        ax.hlines(y, low, high, color=TEAL, lw=1.6)
        ax.scatter(point, y, marker="o", color=NAVY, s=25, zorder=3)
        for pos, estimate in zip(y, point):
            ax.annotate(f"{estimate:+.2f}", (estimate, pos), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=7.5, color=NAVY)
        ax.text(.03, 1.045, f"{matches[0]['rows']} records · {matches[0]['delegations']} delegations",
                transform=ax.transAxes, fontsize=7.2, color=SLATE)
        ax.set(xlim=(-5.25, 19), xticks=[-5, 0, 5, 10, 15])
    axes[0].set_yticks(y, ["20% drop", "25% drop", "33⅓% drop"])
    axes[0].set_ylim(-.45, 2.65)
    axes[0].invert_yaxis()
    fig.supxlabel("Risk change per 0.10 increase in concentration (percentage points)", fontsize=9)
    fig.savefig(output / "downside_threshold_sensitivity.pdf")
    plt.close(fig)


def medal_change_risk(output):
    data = [r for r in rows("forecast_2028.csv") if int(r["total_2024"]) >= 5 and r["special_category"] == "0"]
    fig, axes = plt.subplots(1, 2, figsize=(6.65, 2.95), sharex=True)
    for ax, medal, title in zip(axes, ("gold", "total"), ("Gold medals", "Total medals")):
        rise = sorted(data, key=lambda r: (-float(r[f"p_{medal}_up"]), r["noc"]))[:3]
        fall = sorted(data, key=lambda r: (-float(r[f"p_{medal}_down"]), r["noc"]))[:3]
        values = [100 * float(r[f"p_{medal}_up"]) for r in rise] + [-100 * float(r[f"p_{medal}_down"]) for r in fall]
        labels = [r["noc"] for r in rise + fall]
        y = np.arange(len(labels))
        ax.barh(y, values, color=[TEAL] * 3 + [ORANGE] * 3, height=.56)
        ax.axvline(0, color=SLATE, linewidth=.8)
        ax.set(yticks=y, yticklabels=labels, xlim=(-89, 89), title=title, xticks=[-80, -40, 0, 40, 80],
               xticklabels=["80", "40", "0", "40", "80"], xlabel="Decrease probability    |    Increase probability (%)")
        ax.invert_yaxis()
        ax.grid(axis="x", color="#e0e7ec", linewidth=.55)
        ax.set_axisbelow(True)
        for pos, value in zip(y, values):
            ax.text(value / 2, pos, f"{abs(value):.1f}%", ha="center", va="center", fontsize=7.5, color="white")
    fig.savefig(output / "medal_change_risk.pdf")
    plt.close(fig)


def main():
    plt.style.use(STYLE)
    output = FOLDER / "paper_figures"
    output.mkdir(exist_ok=True)
    first_medal_candidates(output)
    rolling_backtest(output)
    sport_matrix(output)
    evidence_weights(output)
    fixed_pool_example(output)
    ablation(output)
    simulation_stability(output)
    programme_responses(output)
    coaching_assumptions(output)
    size_validation(output)
    paris_errors(output)
    first_calibration(output)
    data_reconciliation(output)
    challenger_validation(output)
    downside_sensitivity(output)
    medal_change_risk(output)


if __name__ == "__main__":
    main()
