"""Replay the adaptive model and test a size-conditioned first-medal calibration."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize


WORKSPACE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WORKSPACE / "模型"))

from adaptive import AdaptiveShareModel
from data import YEARS, load_data, save_table
from model import (DISPERSIONS, ORIGINS, count_metrics, expected_counts,
                   first_probabilities, gold_total, normalize, simulate)
from run_model import summarize_intervals


METRICS = ("expected_first", "brier", "log_loss", "first_count_abs_error", "gold_mae", "total_mae")


def size_covariate(data, origin, mask):
    history = data.people[max(0, origin - 3):origin, mask]
    log_size = np.log1p(history.mean(axis=0))
    scale = log_size.std()
    return np.clip((log_size - log_size.mean()) / scale, -3, 3) if scale > 0 else np.zeros_like(log_size)


def calibrated_shares(base_shares, mask, size, coefficients):
    intercept, slope = coefficients
    weights = np.ones(mask.size)
    weights[mask] = np.exp(intercept + slope * size)
    return normalize(base_shares * weights[None, :, None], 1)


def clipped_log_loss(p, truth):
    p = np.clip(p, 1e-8, 1 - 1e-8)
    return float(-np.log(p[truth]).sum() - np.log1p(-p[~truth]).sum())


def fit_challenger(history, initial_alpha):
    if not history:
        return np.zeros(2)

    def objective(coefficients):
        alpha, beta = coefficients
        loss = 0.25 * alpha**2 + 2 * beta**2
        for base, supply, mask, size, concentration, truth in history:
            shares = calibrated_shares(base, mask, size, coefficients)
            loss += clipped_log_loss(first_probabilities(shares, supply, mask, concentration), truth)
        return loss

    fit = minimize(objective, [initial_alpha, 0.0], method="L-BFGS-B",
                   bounds=((-2, 6), (-2, 2)))
    if not fit.success:
        raise RuntimeError(f"Size-conditioned calibration failed: {fit.message}")
    return fit.x


def measure(model, origin, shares, supply, mask, concentration, truth):
    p = first_probabilities(shares, supply, mask, concentration)
    medals = expected_counts(shares, supply)
    if not np.allclose(medals.sum(axis=0), supply.sum(axis=0)):
        raise RuntimeError(f"Medal supply differs in {YEARS[origin]}")
    error, _ = count_metrics(model.data, origin, medals)
    return (float(p.sum()), float(np.mean((p - truth) ** 2)), clipped_log_loss(p, truth) / len(p),
            float(abs(p.sum() - truth.sum())), *error)


def replay(model, seed):
    data = model.data
    history, prior_examples, results = [], [], []
    settings, concentrations = {}, {}
    interval_history = {k: [] for k in DISPERSIONS}
    for origin in ORIGINS:
        # Use the official model's dispersion, selected on its earlier editions only.
        kappa = min(DISPERSIONS, key=lambda k: np.mean(interval_history[k])) if history else DISPERSIONS[0]
        settings[origin] = model.select_settings(origin)
        concentrations[origin] = kappa
        factor = model.calibrate_first(history, settings, concentrations)
        coefficients = fit_challenger(prior_examples, np.log(factor))
        base, supply = model.shares(origin, settings[origin])
        original, _ = model.shares(origin, settings[origin], factor)
        mask = data.first_candidates(origin)
        size = size_covariate(data, origin, mask)
        challenger = calibrated_shares(base, mask, size, coefficients)

        # The current edition's outcomes enter only from this point onward.
        truth = gold_total(data.official[origin])
        first_truth = truth[mask, 1] > 0
        common = (YEARS[origin], kappa, int(mask.sum()), int(first_truth.sum()))
        baseline = measure(model, origin, original, supply, mask, kappa, first_truth)
        alternative = measure(model, origin, challenger, supply, mask, kappa, first_truth)
        results.append((*common, "uniform", np.log(factor), 0.0, *baseline))
        results.append((*common, "size_conditioned", *coefficients, *alternative))
        print(f"{YEARS[origin]}: Brier {baseline[1]:.6f} -> {alternative[1]:.6f}; "
              f"first-count {baseline[0]:.3f} -> {alternative[0]:.3f}; beta={coefficients[1]:.3f}", flush=True)

        participants = (data.people[origin] > 0) | data.eligible(origin) | (truth[:, 1] > 0)
        experienced = (data.official[:origin].sum(axis=(0, 2)) > 0) & participants
        for candidate in DISPERSIONS:
            draws = gold_total(simulate(original, supply, candidate, 1200, seed + origin))
            interval_score = summarize_intervals(draws, truth)[-1]
            interval_history[candidate].append(float(interval_score[experienced].mean()))
        history.append(origin)
        prior_examples.append((base, supply, mask, size, kappa, first_truth))

    return results


def verify_uniform_replay(rows, published_path):
    with published_path.open(encoding="utf-8-sig", newline="") as document:
        official = {int(row["year"]): row for row in csv.DictReader(document) if row["model"] == "joint_model"}
    for year, _, _, _, kind, _, _, *measures in rows:
        if kind != "uniform":
            continue
        fields = ("expected_first_medal_delegations", "brier_first_medal", "mae_gold", "mae_total")
        values = (measures[0], measures[1], measures[4], measures[5])
        if not np.allclose(values, [float(official[year][key]) for key in fields], rtol=1e-7, atol=1e-10):
            raise RuntimeError(f"Uniform calibration does not reproduce the published values in {year}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=WORKSPACE / "题目" / "2025_Problem_C_Data")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    model = AdaptiveShareModel(load_data(args.data), args.data)
    rows = replay(model, seed=2025)
    verify_uniform_replay(rows, WORKSPACE / "output" / "adaptive_model" / "backtest.csv")
    common = ("year", "concentration", "candidates", "actual_first", "model", "alpha", "beta")
    args.out.mkdir(parents=True, exist_ok=True)
    save_table(args.out / "challenger_rolling.csv", common + METRICS, rows)
    uniform, candidate = [np.asarray([r[len(common):] for r in rows if r[4] == name])
                          for name in ("uniform", "size_conditioned")]
    save_table(args.out / "challenger_summary.csv", ("metric", "uniform_mean", "challenger_mean",
               "challenger_minus_uniform", "editions_lower", "editions_tied", "editions_higher"),
               [(name, uniform[:, j].mean(), candidate[:, j].mean(), (candidate[:, j] - uniform[:, j]).mean(),
                 np.count_nonzero(candidate[:, j] < uniform[:, j] - 1e-10),
                 np.count_nonzero(np.isclose(candidate[:, j], uniform[:, j], atol=1e-10, rtol=0)),
                 np.count_nonzero(candidate[:, j] > uniform[:, j] + 1e-10))
                for j, name in enumerate(METRICS)])
    print("Published uniform Brier, first-medal expectations, and medal MAEs reproduced for all six editions.")


if __name__ == "__main__":
    main()
