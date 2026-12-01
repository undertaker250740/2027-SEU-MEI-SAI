"""Compare point summaries and marginal distributions in the six rolling origins."""

import csv
import argparse
from pathlib import Path
import sys

import numpy as np


OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[2]
RESULTS = ROOT / "output" / "adaptive_model"
sys.path.insert(0, str(ROOT / "模型"))

from adaptive import AdaptiveShareModel
from data import YEARS, load_data, save_table
from model import DISPERSIONS, ORIGINS, expected_counts, first_probabilities, gold_total, simulate
from run_model import summarize_intervals


MODELS = ("sport_national_anchor", "joint_model")
CALIBRATED_BASELINE = "calibrated_anchor"
POINTS = ("mean", "median")
MEDALS = ("gold", "total")
SUMMARY = ("year", "model", "outcome", "n", "mean_mae", "median_mae", "crps", "first_brier", "first_log_loss", "concentration")
RULE = ("year", "point_summary", "outcome", "selected_model", "n", "mae")
STRATA = ("year", "model", "prior_total", "outcome", "n", "mean_mae", "median_mae", "crps")


def mae(point, truth):
    return np.abs(point - truth).mean(axis=0)


def crps(draws, truth):
    # For sorted draws, the weighted sum equals half the mean pairwise distance.
    size = len(draws)
    ranks = 2 * np.arange(size) + 1 - size
    pairwise = np.tensordot(ranks, np.sort(draws, axis=0), axes=1) / size**2
    return np.abs(draws - truth).mean(axis=0) - pairwise


def metrics(probability, supply, truth, draws):
    mean = gold_total(expected_counts(probability, supply))
    median = np.quantile(draws, 0.5, axis=0, method="inverted_cdf")
    return np.stack((np.abs(mean - truth), np.abs(median - truth), crps(draws, truth)), axis=-1)


def replay(model, simulations):
    data = model.data
    settings, concentrations = {}, {}
    past_origins = []
    interval_history = {candidate: [] for candidate in DISPERSIONS}
    error_history = {name: [] for name in MODELS}
    scores, selection, strata = [], [], []
    for origin in ORIGINS:
        selected = {}
        for i, outcome in enumerate(MEDALS):
            for j, point in enumerate(POINTS):
                # Default to the simpler model in 2004 and when the past losses tie.
                selected[(i, j)] = min(MODELS, key=lambda name: np.mean(
                    [loss[i, j] for loss in error_history[name]]) if past_origins else 0)

        settings[origin] = model.select_settings(origin)
        concentration = min(DISPERSIONS, key=lambda k: np.mean(interval_history[k])) if past_origins else DISPERSIONS[0]
        concentrations[origin] = concentration
        factor = model.calibrate_first(past_origins, settings, concentrations)
        anchor_factor = model.original.calibrate_first(past_origins, settings, concentrations)
        fits = {
            "sport_national_anchor": model.original.shares(origin, settings[origin]),
            CALIBRATED_BASELINE: model.original.shares(origin, settings[origin], anchor_factor),
            "joint_model": model.shares(origin, settings[origin], factor),
        }
        np.testing.assert_array_equal(fits["sport_national_anchor"][1], fits["joint_model"][1])
        np.testing.assert_array_equal(fits[CALIBRATED_BASELINE][1], fits["joint_model"][1])

        # Outcomes of this edition are read after locking the forecasts and the selection rule.
        truth = gold_total(data.official[origin])
        evaluated = (data.people[origin] > 0) | data.eligible(origin) | (truth[:, 1] > 0)
        experienced = (data.official[:origin].sum(axis=(0, 2)) > 0) & evaluated
        first = data.first_candidates(origin)
        observed_first = truth[first, 1] > 0
        prior = gold_total(data.official[origin - 1])
        prior_total = prior[evaluated, 1]
        groups = {"0": prior_total == 0, "1-4": (prior_total >= 1) & (prior_total < 5),
                  "5-19": (prior_total >= 5) & (prior_total < 20), "20+": prior_total >= 20}
        year = YEARS[origin]
        current = {}
        for name, (shares, supply) in fits.items():
            pred = gold_total(simulate(shares, supply, concentration, simulations, 2025 + origin))[:, evaluated]
            individual_metrics = metrics(shares[:, evaluated], supply, truth[evaluated], pred)
            point_metrics = individual_metrics.mean(axis=0)
            p = first_probabilities(shares, supply, first, concentration)
            p_clip = np.clip(p, 1e-8, 1 - 1e-8)
            brier = np.mean((p - observed_first) ** 2)
            log_loss = -np.where(observed_first, np.log(p_clip), np.log1p(-p_clip)).mean()
            current[name] = point_metrics
            for i, outcome in enumerate(MEDALS):
                scores.append((year, name, outcome, evaluated.sum(), *point_metrics[i], brier, log_loss, concentration))
                for label, group in groups.items():
                    strata.append((year, name, label, outcome, group.sum(), *individual_metrics[group, i].mean(axis=0)))
        previous = mae(prior[evaluated], truth[evaluated])
        for i, outcome in enumerate(MEDALS):
            scores.append((year, "last_edition", outcome, evaluated.sum(), previous[i], previous[i], previous[i], "", "", concentration))
            for j, point in enumerate(POINTS):
                model_name = selected[(i, j)]
                selection.append((year, point, outcome, model_name, evaluated.sum(), current[model_name][i, j]))
        for name in MODELS:
            error_history[name].append(current[name])

        for candidate in DISPERSIONS:
            # Keep the original tuning sample size and seed so published concentrations replay exactly.
            sample = gold_total(simulate(*fits["joint_model"], candidate, 1200, 2025 + origin))
            score = summarize_intervals(sample, truth)[-1]
            interval_history[candidate].append(score[experienced].mean())
        past_origins.append(origin)
        print(f"{year}: {current}", flush=True)
    return scores, selection, strata


def verify(scores):
    with (RESULTS / "backtest.csv").open(encoding="utf-8-sig", newline="") as handle:
        published = {(int(row["year"]), row["model"]): row for row in csv.DictReader(handle)}
    for year, name, outcome, n, mean, _, _, brier, *_ in scores:
        if name == CALIBRATED_BASELINE:
            continue
        official = published[year, name]
        assert n == int(official["evaluated_delegations"])
        np.testing.assert_allclose(mean, float(official[f"mae_{outcome}"]))
        if name != "last_edition":
            np.testing.assert_allclose(brier, float(official["brier_first_medal"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulations", type=int, default=10_000)
    args = parser.parse_args()
    source = ROOT / "题目" / "2025_Problem_C_Data"
    scores, selection, strata = replay(AdaptiveShareModel(load_data(source), source), args.simulations)
    verify(scores)
    save_table(OUTPUT / "corrected_point_distribution_comparison.csv", SUMMARY, scores)
    save_table(OUTPUT / "corrected_prequential_point_selection.csv", RULE, selection)
    save_table(OUTPUT / "corrected_comparison_by_prior_total.csv", STRATA, strata)
    print("Verified published mean MAE and first-medal Brier in all six editions.")


if __name__ == "__main__":
    main()
