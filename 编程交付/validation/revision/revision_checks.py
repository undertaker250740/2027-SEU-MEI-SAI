"""Reproduce the matched ablation, roster stress test and first-medal sensitivity."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.stats import beta

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SOURCE = ROOT / "题目" / "2025_Problem_C_Data"
BASE = ROOT / "output" / "adaptive_model"
sys.path.insert(0, str(ROOT / "模型"))
sys.path.insert(0, str(OUT.parent / "m_model"))

from adaptive import AdaptiveShareModel
from compare_point_summaries import crps
from data import YEARS, load_data, save_table
from model import ORIGINS, ShareModel, expected_counts, first_probabilities, gold_total, normalize, simulate
from programme import host_programme


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class EvidenceVariant(ShareModel):
    def __init__(self, model, *, fixed=None, remove_grey=False):
        super().__init__(model.data)
        self.model = model
        self.fixed = fixed
        self.remove_grey = remove_grey

    def shares(self, index, settings, first_factor=1., host=True):
        weights = self.fixed or self.model.select_mixture(index)
        if self.remove_grey:
            weights = (*weights[:2], 0.)
        shares, supply = self.model.mix(index, settings, weights, host)
        mask = self.data.first_candidates(index)
        return normalize(shares * np.where(mask, first_factor, 1.)[None, :, None], 1), supply


def interval_diagnostics(draws, truth):
    lo, hi = np.quantile(draws, (.05, .95), axis=0, method="inverted_cdf")
    miss = np.maximum(np.maximum(lo-truth, truth-hi), 0)
    return (lo <= truth) & (truth <= hi), hi-lo+20*miss


def ablation(model, draws, seed):
    previous = read_table(OUT.parent / "m_model" / "corrected_point_distribution_comparison.csv")
    old = {(int(r["year"]), r["model"], r["outcome"]): r for r in previous}
    fits = {
        "calibrated_anchor": model.original,
        "fixed_global_weights": EvidenceVariant(model, fixed=(.30, .50, .25)),
        "adaptive_no_grey": EvidenceVariant(model, remove_grey=True),
        "joint_model": model,
    }
    past, settings, dispersions, rows = [], {}, {}, []
    for origin in ORIGINS:
        year = YEARS[origin]
        settings[origin] = model.select_settings(origin)
        dispersions[origin] = float(old[year, "joint_model", "gold"]["concentration"])
        actual = gold_total(model.data.official[origin])
        eligible = model.data.eligible(origin)
        evaluated = eligible | (model.data.people[origin] > 0) | (actual[:, 1] > 0)
        strong = gold_total(model.data.official[origin-1])[:, 1] >= 20
        first = model.data.first_candidates(origin)
        winners = actual[first, 1] > 0
        for key, estimator in fits.items():
            factor = estimator.calibrate_first(past, settings, dispersions)
            shares, supply = estimator.shares(origin, settings[origin], factor)
            counts = gold_total(simulate(shares, supply, dispersions[origin], draws, seed+origin))
            predictions = gold_total(expected_counts(shares, supply))
            cover, interval = interval_diagnostics(counts, actual)
            p_first = first_probabilities(shares, supply, first, dispersions[origin])
            score = crps(counts[:, evaluated], actual[evaluated])
            for i, measure in enumerate(("gold", "total")):
                mean_mae = np.abs(predictions[evaluated, i] - actual[evaluated, i]).mean()
                if key in ("calibrated_anchor", "joint_model"):
                    np.testing.assert_allclose(mean_mae, float(old[year, key, measure]["mean_mae"]),
                                               atol=2e-7, rtol=0)
                rows.append((year, key, measure, evaluated.sum(), strong.sum(), draws,
                             dispersions[origin], factor, mean_mae, score[:, i].mean(),
                             score[strong[evaluated], i].mean(), cover[strong, i].mean(),
                             interval[strong, i].mean(), np.mean((p_first-winners)**2)))
        past.append(origin)
        print(f"Matched ablation finished for {year}.", flush=True)
    save_table(OUT / "matched_ablation.csv",
               ("year", "model", "medal", "n", "strong_n", "draws", "concentration", "first_factor",
                "mean_mae", "crps", "strong_crps", "strong_coverage", "strong_interval_score",
                "first_medal_brier"), rows)


def validate_roll_intervals():
    archived = read_table(OUT.parent / "rolling" / "rolling_delegation.csv")
    strong = [r for r in archived if float(r["previous_total"]) >= 20]
    history = {measure: [] for measure in ("gold", "total")}
    rows = []
    for year in sorted({int(r["year"]) for r in strong}):
        selected = [r for r in strong if int(r["year"]) == year]
        for measure, errors in history.items():
            actual = np.array([float(r[f"actual_{measure}"]) for r in selected])
            lo = np.array([int(r[f"lower_{measure}"]) for r in selected])
            hi = np.array([int(r[f"upper_{measure}"]) for r in selected])
            miss = np.maximum(np.maximum(lo-actual, actual-hi), 0)
            unit = np.sqrt(np.maximum(1, hi-lo))
            if errors:
                past = np.array(errors)
                rank = min(len(errors), math.ceil(.90*(len(errors)+1))) - 1
                margin, scaled = np.sort(past, axis=0)[rank]
                changes = {"published": np.zeros_like(lo), "uniform": np.full_like(lo, margin),
                           "width_scaled": np.ceil(unit*scaled).astype(int)}
                for method, change in changes.items():
                    lower, upper = np.maximum(0, lo-change), hi+change
                    loss = np.maximum(np.maximum(lower-actual, actual-upper), 0)
                    rows.append((year, measure, method, len(selected), len(errors),
                                 (loss == 0).sum(), (upper-lower).sum(), (upper-lower+20*loss).sum()))
            errors.extend(zip(miss, miss/unit))
    save_table(OUT / "strong_team_intervals.csv",
               ("year", "medal", "method", "n", "prior_n", "covered", "width_sum", "interval_score_sum"), rows)


def forecast_sensitivities(model, draws, seed):
    data = model.data
    origin = YEARS.index(2028)
    frozen = json.loads((BASE / "run_metadata.json").read_text(encoding="utf8"))
    settings = model.select_settings(origin)
    assert settings == tuple(frozen["params"].values())
    concentration = frozen["dirichlet_concentration"]
    calibrated = frozen["first_medal_calibration_factor"]
    shares, supply = model.shares(origin, settings, calibrated)
    first = data.first_candidates(origin)
    eligible = data.eligible(origin)
    current = eligible & (data.people[origin-1] > 0)
    forecast = gold_total(expected_counts(shares, supply))
    frozen_forecast = {r["noc"]: r for r in read_table(BASE / "forecast_2028.csv")}
    for j in np.flatnonzero(eligible):
        row = frozen_forecast[data.codes[j]]
        np.testing.assert_allclose(forecast[j], [float(row["gold_mean"]), float(row["total_mean"])],
                                   rtol=0, atol=2e-7)

    host = data.hosts[origin]
    altered = host_programme(supply[:, 0], data.events[YEARS.index(2004):origin], shares[:, host, 0])
    rosters = {"historical": eligible, "paris_only": current}
    menus = {"paris_programme": supply,
             "host_reallocation": model.medal_supply(origin, settings[0], altered)}
    rows, run_summary = [], []
    for roster_name, roster in rosters.items():
        masked = shares if roster_name == "historical" else normalize(shares * roster[None, :, None], 1)
        for menu, pool in menus.items():
            assert pool[:, 0].sum() == 329
            counts = gold_total(simulate(masked, pool, concentration, draws, seed+origin))
            mean = gold_total(expected_counts(masked, pool))
            np.testing.assert_allclose(mean.sum(axis=0), [329, pool.sum()])
            lo, hi = np.quantile(counts, (.05, .95), axis=0, method="inverted_cdf")
            p_first = first_probabilities(masked, pool, first & roster, concentration)
            run_summary.append((roster_name, menu, roster.sum(), pool.sum(), p_first.sum()))
            for j in np.flatnonzero(eligible):
                rows.append((roster_name, menu, data.codes[j], int(roster[j]), *mean[j], *lo[j], *hi[j]))
    save_table(OUT / "roster_programme_sensitivity.csv",
               ("roster", "programme", "noc", "included", "gold_mean", "total_mean",
                "gold_low90", "total_low90", "gold_high90", "total_high90"), rows)
    save_table(OUT / "roster_programme_summary.csv",
               ("roster", "programme", "participants", "total_slots", "first_mean"), run_summary)

    # The beta distribution describes uncertainty in a pooled incidence rate.
    # The count and its interval still come from the joint medal allocation.
    observed = sum((model.data.official[j, model.data.first_candidates(j)].sum(axis=1) > 0).sum()
                   for j in ORIGINS)
    exposure = sum(model.data.first_candidates(j).sum() for j in ORIGINS)
    rate = beta(observed+.5, exposure-observed+.5)
    aims = dict(zip(("low_incidence", "pooled_incidence", "high_incidence"),
                    first.sum()*np.array([rate.ppf(.05), rate.mean(), rate.ppf(.95)])))
    raw, _ = model.shares(origin, settings)

    def weights(log_factor):
        return normalize(raw * np.where(first, np.exp(log_factor), 1.)[None, :, None], 1)

    def p_winners(probability):
        return first_probabilities(probability, supply, first, concentration)

    cases = {"published": (calibrated, shares)}
    for label, target in aims.items():
        multiplier = brentq(lambda x: p_winners(weights(x)).sum()-target, -10., 10.)
        cases[label] = (np.exp(multiplier), weights(multiplier))
    summary, candidate_rows = [], []
    for label, (factor, chance) in cases.items():
        p = p_winners(chance)
        samples = simulate(chance, supply, concentration, draws, seed+origin)
        firsts = (samples[:, first].sum(axis=2)>0).sum(axis=1)
        pmf = np.bincount(firsts, minlength=4)/draws
        lo, hi = np.quantile(firsts, (.05, .95), method="inverted_cdf")
        assert abs(p.sum()-firsts.mean()) < .10
        if label == "published" and draws == frozen["simulations"] and seed == frozen["seed"]:
            archived = read_table(BASE / "first_medal_count_2028.csv")
            np.testing.assert_array_equal(pmf, [float(r["probability"]) for r in archived[:len(pmf)]])
        summary.append((label, factor, p.sum(), firsts.mean(), lo, hi, pmf.argmax(), pmf[2], pmf[3], 1-pmf[0]))
        codes = np.array(data.codes)[first]
        candidate_rows.extend((label, codes[j], p[j], rank)
                              for rank, j in enumerate(np.argsort(-p), 1))
    save_table(OUT / "first_incidence_sensitivity.csv",
               ("scenario", "multiplier", "analytic_mean", "simulated_mean", "low90", "high90",
                "mode", "p_two", "p_three", "p_any"), summary)
    save_table(OUT / "first_incidence_candidates.csv",
               ("scenario", "noc", "probability", "rank"), candidate_rows)
    (OUT / "revision_metadata.json").write_text(json.dumps({
        "simulation_draws_per_scenario": draws, "base_seed": seed, "forecast_seed": seed+origin,
        "incidence_candidates": int(first.sum()), "incidence_history_cases": int(observed),
        "incidence_history_exposures": int(exposure)
    }, indent=2), encoding="utf8")
    print("Roster/programme, first medals and frozen point forecasts checked.", flush=True)

    earlier_settings = {j: model.select_settings(j) for j in ORIGINS}
    history = read_table(OUT.parent / "m_model" / "corrected_point_distribution_comparison.csv")
    dispersions = {YEARS.index(int(r["year"])): float(r["concentration"]) for r in history
                   if r["model"] == "joint_model" and r["outcome"] == "gold"}
    choices = {
        "published_adaptive": (model, calibrated),
        "fixed_global_weights": (EvidenceVariant(model, fixed=(.30, .50, .25)), None),
        "adaptive_no_grey": (EvidenceVariant(model, remove_grey=True), None),
    }
    choice_rows = []
    for name, (variant, factor) in choices.items():
        if factor is None:
            factor = variant.calibrate_first(ORIGINS, earlier_settings, dispersions)
        probability, pool = variant.shares(origin, settings, factor)
        mean = gold_total(expected_counts(probability, pool))
        expected_first = first_probabilities(probability, pool, first, concentration).sum()
        for j in np.flatnonzero(eligible):
            choice_rows.append((name, data.codes[j], *mean[j], expected_first))
    save_table(OUT / "model_choice_sensitivity.csv",
               ("model", "noc", "gold_mean", "total_mean", "first_mean"), choice_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--only", choices=("ablation", "sensitivity"))
    args = parser.parse_args()
    model = AdaptiveShareModel(load_data(SOURCE), SOURCE)
    if args.only != "ablation":
        validate_roll_intervals()
        forecast_sensitivities(model, args.draws, 2025)
    if args.only != "sensitivity":
        ablation(model, args.draws, 2025)


if __name__ == "__main__":
    main()
