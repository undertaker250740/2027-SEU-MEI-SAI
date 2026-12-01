"""Run rolling backtests and the 2028 baseline, using only the supplied COMAP data."""

import argparse
import json
from pathlib import Path

import numpy as np

from adaptive import AdaptiveShareModel
from adaptive_diagnostics import write_diagnostics
from coach import historical_cases, investment_scenarios
from concentration import concentration_analysis
from data import SPECIAL_TEAMS, YEARS, load_data, save_table
from model import (DISPERSIONS, ORIGINS, count_metrics, expected_counts,
                   first_probabilities, gold_total, simulate)
from programme import programme_analysis


METHODS = ("last_edition", "national_random_forest", "sport_only", "sport_national_anchor", "joint_model")
ROOT = Path(__file__).resolve().parent.parent


def summarize_intervals(samples, truth):
    lo, hi = np.quantile(samples, (0.05, 0.95), axis=0, method="inverted_cdf").astype(int)
    inside = (lo <= truth) & (truth <= hi)
    width = hi - lo
    score = width + 20 * (np.maximum(lo - truth, 0) + np.maximum(truth - hi, 0))
    return lo, hi, inside, width, score


def backtest(model, seed):
    data = model.data
    table, history = [], []
    settings, concentrations = {}, {}
    scores = {k: [] for k in DISPERSIONS}
    for j in ORIGINS:
        settings[j] = model.select_settings(j)
        kappa = min(DISPERSIONS, key=lambda k: np.mean(scores[k])) if history else DISPERSIONS[0]
        concentrations[j] = kappa
        factor = model.calibrate_first(history, settings, concentrations)
        original = getattr(model, "original", model)
        anchored = original.shares(j, settings[j])
        joint = model.shares(j, settings[j], factor)
        sport_only = original.shares(j, (*settings[j][:2], 0.0))
        forecasts = (data.official[j - 1], model.forest_forecast(j), expected_counts(*sport_only),
                     expected_counts(*anchored), expected_counts(*joint))

        truth = gold_total(data.official[j])
        participants = (data.people[j] > 0) | data.eligible(j) | (truth[:, 1] > 0)
        experienced = (data.official[:j].sum(axis=(0, 2)) > 0) & participants
        interval = None
        for candidate in DISPERSIONS:
            draws = gold_total(simulate(*joint, candidate, 1200, seed + j))
            checked = summarize_intervals(draws, truth)
            scores[candidate].append(checked[-1][experienced].mean())
            if candidate == kappa:
                interval = checked

        first = data.first_candidates(j)
        observed_first = truth[first, 1] > 0
        probabilities = [None, None, first_probabilities(*sport_only, first, kappa),
                         first_probabilities(*anchored, first, kappa), first_probabilities(*joint, first, kappa)]
        for name, prediction, p in zip(METHODS, forecasts, probabilities):
            mae, high = count_metrics(data, j, prediction)
            first_metrics = (p.sum(), np.mean((p - observed_first) ** 2)) if p is not None else (None, None)
            coverage = (None, None, None, None)
            if name == "joint_model":
                _, _, inside, width, _ = interval
                coverage = (*inside[participants].mean(axis=0), *width[participants].mean(axis=0))
            table.append((YEARS[j], name, participants.sum(), *mae, *high, first.sum(), observed_first.sum(),
                          *first_metrics, *coverage))
        j_host = data.hosts[j]
        history.append(j)
        print(f"{YEARS[j]} | model MAE {table[-1][3]:.3f} gold, {table[-1][4]:.3f} total | "
              f"first medals expected {table[-1][9]:.2f}, observed {observed_first.sum()} | "
              f"host {data.codes[j_host]} | concentration {kappa:g}", flush=True)

    concentration = min(DISPERSIONS, key=lambda k: np.mean(scores[k]))
    factor = model.calibrate_first(history, settings, concentrations)
    return table, concentration, factor


def forecast_2028(model, output, concentration, factor, simulations, seed):
    data = model.data
    j = YEARS.index(2028)
    settings = model.select_settings(j)
    chance, supply = model.shares(j, settings, factor)
    means = gold_total(expected_counts(chance, supply))
    draws = gold_total(simulate(chance, supply, concentration, simulations, seed + j))
    lo, hi = np.quantile(draws, (0.05, 0.95), axis=0, method="inverted_cdf").astype(int)
    prior = gold_total(data.official[j - 1])
    up, down = (draws > prior).mean(axis=0), (draws < prior).mean(axis=0)

    first = data.first_candidates(j)
    p_first = first_probabilities(chance, supply, first, concentration)
    p_by_noc = dict(zip(np.flatnonzero(first), p_first))
    first_count = (draws[:, first, 1] > 0).sum(axis=1)
    distribution = np.bincount(first_count, minlength=first.sum() + 1) / simulations
    monte_carlo_error = first_count.std(ddof=1) / np.sqrt(simulations)
    if abs(p_first.sum() - first_count.mean()) > 5 * monte_carlo_error + 1e-8:
        raise RuntimeError("The simulated and analytical first-medal expectations disagree")

    candidates = np.flatnonzero(data.eligible(j))
    ranked = sorted(candidates, key=lambda i: (-means[i, 0], -means[i, 1], data.codes[i]))
    leaders = []
    for rank, i in enumerate(ranked, 1):
        leaders.append((rank, data.codes[i], data.names[i], int(data.codes[i] in SPECIAL_TEAMS),
                        int(data.people[j - 1, i] > 0), int(prior[i, 0]), int(prior[i, 1]),
                        *means[i], *lo[i], *hi[i], *up[i], *down[i], int(first[i]), p_by_noc.get(i)))
    save_table(output / "forecast_2028.csv", (
        "rank_by_expected_gold", "noc", "delegation", "special_category", "participated_2024",
        "gold_2024", "total_2024", "gold_mean", "total_mean", "gold_p05", "total_p05", "gold_p95", "total_p95",
        "p_gold_up", "p_total_up", "p_gold_down", "p_total_down", "first_medal_candidate", "p_first_medal"
    ), leaders)
    save_table(output / "first_medal_count_2028.csv", ("first_medal_delegations", "probability"),
               enumerate(distribution))

    no_host = gold_total(expected_counts(*model.shares(j, settings, factor, host=False)))
    sport_rows = []
    for s in np.flatnonzero(supply.sum(axis=1)):
        contributions = gold_total(chance[s] * supply[s])
        for i in ranked:
            if contributions[i, 1] > 0:
                sport_rows.append((data.codes[i], data.sports[s], *supply[s], *contributions[i],
                                   contributions[i, 1] / means[i, 1]))
    save_table(output / "sport_contributions_2028.csv", (
        "noc", "sport", "sport_gold_supply", "sport_non_gold_supply", "expected_gold",
        "expected_total", "share_of_delegation_total"
    ), sport_rows)
    return {
        "season": 2028,
        "programme_assumption": "2024 programme, with baseline historical eligibility",
        "medal_supply": {"gold": int(supply[:, 0].sum()), "all": int(supply.sum())},
        "candidate_delegations": int(len(ranked)),
        "first_medal_candidates": int(first.sum()),
        "first_medal_expected_analytic": float(p_first.sum()),
        "first_medal_expected_simulated": float(first_count.mean()),
        "first_medal_mode": int(distribution.argmax()),
        "first_medal_mode_probability": float(distribution.max()),
        "first_medal_interval_90": np.quantile(first_count, (0.05, 0.95), method="inverted_cdf").tolist(),
        "host_sensitivity": {"noc": data.codes[data.hosts[j]],
                             "gold_total_with_host": means[data.hosts[j]].tolist(),
                             "gold_total_without_host": no_host[data.hosts[j]].tolist()},
        "params": dict(zip(("recency_decay", "sport_prior_weight", "national_anchor_strength"), settings)),
        "dirichlet_concentration": None if np.isinf(concentration) else concentration,
        "first_medal_calibration_factor": factor,
        "simulations": simulations,
        "seed": seed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_data = ROOT / "2025_Problem_C_Data"
    if not default_data.is_dir():
        default_data = ROOT / "题目" / "2025_Problem_C_Data"
    parser.add_argument("--data", type=Path, default=default_data)
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "adaptive_model")
    parser.add_argument("--simulations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--adaptive", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.simulations < 1_000:
        parser.error("--simulations must be at least 1000 for quantile estimates")

    model = AdaptiveShareModel(load_data(args.data), args.data)
    results, concentration, factor = backtest(model, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = forecast_2028(model, args.output, concentration, factor, args.simulations, args.seed)
    index = YEARS.index(2028)
    settings = model.select_settings(index)
    programme_analysis(model, index, settings, factor, concentration, args.output)
    historical_cases(model.data, args.data, args.output)
    investment_scenarios(model, index, settings, factor, args.output)
    concentration_analysis(model.data, args.output, args.seed + 30)
    metadata["adaptive"] = write_diagnostics(model, args.output, index)
    save_table(args.output / "backtest.csv", (
        "year", "model", "evaluated_delegations", "mae_gold", "mae_total", "mae_gold_20plus", "mae_total_20plus",
        "first_candidates", "actual_first_medal_delegations", "expected_first_medal_delegations", "brier_first_medal",
        "coverage90_gold", "coverage90_total", "avg_interval_width_gold", "avg_interval_width_total"
    ), results)
    (args.output / "run_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
