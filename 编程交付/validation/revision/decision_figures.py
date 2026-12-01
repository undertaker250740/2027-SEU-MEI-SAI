"""Reproduce the paired scores, supply decomposition and coaching checks."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from revision_checks import BASE, OUT, SOURCE, read_table

sys.path.insert(0, str(OUT.parents[1]))
from coach import comparison_exclusions, historical_cases, matched_shift, matched_trajectory, women_volleyball_panel
from data import YEARS, load_data, save_table
from plot_paper_figures import NAVY, ORANGE, SLATE, STYLE, TEAL, setup_panel


FIGURES = OUT.parents[1] / "paper_figures"
DELEGATIONS = {"USA": "United States", "CHN": "China", "AUS": "Australia"}


def paired_scores():
    archive = read_table(OUT / "matched_ablation.csv")
    scores = {(int(r["year"]), r["medal"], r["model"]): float(r["crps"]) for r in archive}
    years = sorted({int(r["year"]) for r in archive})
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.55), sharex=True, sharey=True)
    for ax, medal, panel in zip(axes, ("gold", "total"), "AB"):
        setup_panel(ax, panel, f"{medal.title()} medals", grid="y")
        delta = np.asarray([scores[y, medal, "joint_model"] - scores[y, medal, "fixed_global_weights"]
                            for y in years])
        delta[np.abs(delta) < 1e-12] = 0
        rows.extend((y, medal, d) for y, d in zip(years, delta))
        x = np.arange(len(years))
        ax.axhline(0, color=SLATE, lw=0.8)
        for color, select in [(ORANGE, delta > 0), (TEAL, delta < 0), (SLATE, delta == 0)]:
            ax.vlines(x[select], 0, delta[select], lw=1.5, color=color)
            ax.scatter(x[select], delta[select], color=color, s=21, zorder=3)
        ax.set(xticks=x, xticklabels=years, xlabel="Held-out Games")
    axes[0].set_ylabel("CRPS difference\n(adaptive minus fixed)")
    save_table(OUT / "paired_crps.csv", ("year", "medal", "adaptive_minus_fixed"), rows)
    fig.savefig(FIGURES / "paired_crps.pdf")
    plt.close(fig)


def programme_decomposition():
    """Apply the paper's baseline-share decomposition to the three examples."""
    base_program, alternate = "paris_programme", "host_reallocation"
    pools = {r["programme"]: int(r["total_slots"]) for r in read_table(OUT / "roster_programme_summary.csv")
             if r["roster"] == "historical"}
    predictions = {(r["programme"], r["noc"]): r for r in read_table(OUT / "roster_programme_sensitivity.csv")
                   if r["roster"] == "historical"}
    np.testing.assert_allclose([sum(float(r["total_mean"]) for (p, _), r in predictions.items() if p == label)
                                for label in (base_program, alternate)], [pools[base_program], pools[alternate]])
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), sharey=True, sharex=True,
                             gridspec_kw={"wspace": .08})
    y = np.arange(len(DELEGATIONS))
    for ax, medal, panel in zip(axes, ("gold", "total"), "AB"):
        setup_panel(ax, panel, f"{medal.title()} medals", grid="x")
        net, redistribution, supply = [], [], []
        ax.axvline(0, color=SLATE, lw=0.8)
        for noc in DELEGATIONS:
            baseline, switched = (float(predictions[p, noc][f"{medal}_mean"]) for p in (base_program, alternate))
            pool_change = 0. if medal == "gold" else baseline * (pools[alternate] / pools[base_program] - 1.)
            share_change = switched - baseline - pool_change
            net.append(switched - baseline)
            redistribution.append(share_change)
            supply.append(pool_change)
            rows.append((noc, medal, baseline, switched, pool_change, share_change, switched - baseline))
        ax.barh(y - .12, redistribution, color=TEAL, height=.21, label="Share redistribution")
        ax.barh(y + .12, supply, color=ORANGE, height=.21, label="Pool-size change")
        ax.plot(net, y, "D", color=NAVY, ms=4, label="Net change", zorder=3)
        ax.set(xlabel="Change in expected medals", xlim=(-1.7, 4.9), yticks=y)
        for level, value in zip(y, net):
            ax.annotate(f"{value:+.2f}", (value, level), xytext=(5 if value >= 0 else -5, 10),
                        textcoords="offset points", ha="left" if value >= 0 else "right", fontsize=7.5)
    axes[0].set_yticklabels(DELEGATIONS.values())
    axes[0].invert_yaxis()
    axes[0].set_ylim(2.5, -.55)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save_table(OUT / "programme_decomposition.csv",
               ("noc", "medal", "reference", "reallocation", "pool_size", "redistribution", "net"), rows)
    fig.savefig(FIGURES / "programme_decomposition.pdf")
    plt.close(fig)


def coaching_checks():
    data = load_data(SOURCE)
    medals, entries = women_volleyball_panel(data, SOURCE)
    archive = {r["noc"]: r for r in read_table(BASE / "coach_case_evidence.csv")}
    with TemporaryDirectory(dir=OUT) as temporary:
        historical_cases(data, SOURCE, Path(temporary))
        rerun = {r["noc"]: r for r in read_table(Path(temporary) / "coach_case_evidence.csv")}
    assert archive.keys() == rerun.keys()
    float_fields = {"matched_gap_year", "matched_gap_next", "pre_period_gap_sd_share", "placebo_upper_tail_share"}
    for noc, archived in archive.items():
        for field, value in archived.items():
            actual = rerun[noc][field]
            if field in float_fields:
                np.testing.assert_allclose(float(actual), float(value), rtol=1e-12, atol=1e-12)
            else:
                assert actual == value, (noc, field)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.78), sharey=True)
    trajectory_rows, sensitivity_rows = [], []
    for ax, (noc, case), panel in zip(axes, archive.items(), "AB"):
        case_year = int(case["case_year"])
        start = YEARS.index(case_year)
        target = data.codes.index(noc)
        excluded = comparison_exclusions(data, start)
        observed, raw, pool, peers = matched_trajectory(medals, entries, start, target, excluded)
        _, expected, _, _, _, _ = matched_shift(medals, entries, start, target, excluded)
        np.testing.assert_allclose(observed * pool, medals[start - 3:start + 2, target])
        refits = []
        for peer in peers:
            trimmed = excluded.copy()
            trimmed[peer] = True
            gap, benchmark, _, _, replacements, _ = matched_shift(medals, entries, start, target, trimmed)
            assert peer not in replacements
            refits.append(benchmark * pool[3:])
            sensitivity_rows.append((noc, case_year, data.codes[peer],
                                     "|".join(data.codes[k] for k in replacements), *gap))
        low, high = np.min(refits, axis=0), np.max(refits, axis=0)
        for i, year in enumerate(YEARS[start - 3:start + 2]):
            trajectory_rows.append((noc, case_year, year, observed[i]*pool[i], raw[i]*pool[i],
                                    "" if i < 3 else expected[i-3]*pool[i],
                                    "" if i < 3 else low[i-3], "" if i < 3 else high[i-3]))
        setup_panel(ax, panel, f"{DELEGATIONS[noc]}, {case_year}", grid="y")
        ax.axvspan(2.5, 4.35, color="#edf4f7")
        ax.plot(range(5), observed*pool, "o-", color=NAVY, label="Observed")
        ax.plot(range(3), raw[:3]*pool[:3], "s--", color=TEAL, label="Weighted peers before")
        ax.fill_between((3, 4), low, high, color=ORANGE, alpha=.22, label="Drop-one-peer range")
        ax.plot((3, 4), expected*pool[3:], "D--", color=ORANGE, label="Adjusted benchmark")
        ax.set(xticks=range(5), xticklabels=YEARS[start - 3:start + 2], xlim=(-.26, 4.31), ylim=(-.06, 1.13))
    axes[0].set_ylabel("Women's volleyball medals")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, fontsize=7.1)
    save_table(OUT / "coaching_trajectory.csv",
               ("noc", "case_year", "year", "observed", "weighted_peers", "adjusted_benchmark",
                "refit_low", "refit_high"), trajectory_rows)
    save_table(OUT / "coaching_drop_peer.csv",
               ("noc", "case_year", "omitted_peer", "refitted_peers", "case_gap", "next_gap"), sensitivity_rows)
    fig.savefig(FIGURES / "coaching_trajectories.pdf")
    plt.close(fig)


if __name__ == "__main__":
    with plt.style.context(STYLE):
        paired_scores()
        programme_decomposition()
        coaching_checks()
