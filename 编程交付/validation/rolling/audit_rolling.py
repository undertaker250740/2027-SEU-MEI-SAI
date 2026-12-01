"""Export a delegation-level rolling audit of the unchanged COMAP model."""

import csv
from pathlib import Path
import sys

import numpy as np


OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[2]
sys.path.insert(0, str(ROOT / "模型"))

from adaptive import AdaptiveShareModel
from data import SPECIAL_TEAMS, YEARS, load_data, save_table
from model import DISPERSIONS, ORIGINS, expected_counts, first_probabilities, gold_total, simulate
from run_model import summarize_intervals


def rolling_records(model, seed):
    data = model.data
    previous = []
    settings = {}
    concentrations = {}
    scores = {value: [] for value in DISPERSIONS}
    records = []
    for edition in ORIGINS:
        settings[edition] = model.select_settings(edition)
        concentration = min(DISPERSIONS, key=lambda value: np.mean(scores[value])) if previous else DISPERSIONS[0]
        concentrations[edition] = concentration
        factor = model.calibrate_first(previous, settings, concentrations)
        shares, supply = model.shares(edition, settings[edition], factor)
        baseline = gold_total(data.official[edition - 1])
        mean = gold_total(expected_counts(shares, supply))
        truth = gold_total(data.official[edition])
        eligible = data.eligible(edition)
        entered = data.people[edition] > 0
        evaluated = entered | eligible | (truth[:, 1] > 0)
        experienced = (data.official[:edition].sum(axis=(0, 2)) > 0) & evaluated
        for candidate in DISPERSIONS:
            draws = gold_total(simulate(shares, supply, candidate, 1200, seed + edition))
            low, high, covered, width, interval_score = summarize_intervals(draws, truth)
            scores[candidate].append(interval_score[experienced].mean())
            if candidate == concentration:
                interval = low, high, covered, width
        low, high, covered, width = interval
        first = data.first_candidates(edition)
        first_indices = np.flatnonzero(first)
        p = dict(zip(first_indices, first_probabilities(shares, supply, first, concentration)))
        uncalibrated = model.shares(edition, settings[edition], 1)
        p0 = dict(zip(first_indices, first_probabilities(*uncalibrated, first, concentration)))

        for i in np.flatnonzero(evaluated):
            year = YEARS[edition]
            history = "previous_winner" if data.first_year[i] < year else "no_previous_medal"
            group = "special_entry" if data.codes[i] in SPECIAL_TEAMS else history
            last_total = baseline[i, 1]
            size = "0" if last_total == 0 else "1-4" if last_total < 5 else "5-19" if last_total < 20 else "20+"
            records.append(dict(zip(RECORD_COLUMNS, (year, data.codes[i], data.names[i], int(eligible[i]),
                int(entered[i]), group, size, *baseline[i], *truth[i], *mean[i], *low[i], *high[i],
                *covered[i].astype(int), *width[i], int(first[i]), p.get(i), p0.get(i),
                int(truth[i, 1] > 0) if first[i] else None))))
        previous.append(edition)
        print(f"Reproduced {YEARS[edition]} with {evaluated.sum()} evaluated delegations", flush=True)
    return records


RECORD_COLUMNS = (
    "year", "noc", "delegation", "eligible", "entered", "history_group", "previous_size",
    "previous_gold", "previous_total", "actual_gold", "actual_total", "expected_gold", "expected_total",
    "lower_gold", "lower_total", "upper_gold", "upper_total", "covered_gold", "covered_total",
    "width_gold", "width_total", "first_candidate", "p_first_calibrated", "p_first_unadjusted", "actual_first",
)
METRIC_COLUMNS = (
    "axis", "group", "n", "n_eligible", "n_entered", "n_winners", "mae_gold", "mae_total",
    "previous_mae_gold", "previous_mae_total", "coverage_gold", "coverage_total", "width_gold", "width_total",
    "bias_gold", "bias_total",
)


def summary(axis, group, records):
    gold_error = np.array([row["expected_gold"] - row["actual_gold"] for row in records])
    total_error = np.array([row["expected_total"] - row["actual_total"] for row in records])
    base_gold = np.array([row["previous_gold"] - row["actual_gold"] for row in records])
    base_total = np.array([row["previous_total"] - row["actual_total"] for row in records])
    return (axis, group, len(records), sum(row["eligible"] for row in records),
            sum(row["entered"] for row in records), sum(row["actual_total"] > 0 for row in records),
            np.abs(gold_error).mean(), np.abs(total_error).mean(), np.abs(base_gold).mean(), np.abs(base_total).mean(),
            *(np.mean([row[key] for row in records]) for key in ("covered_gold", "covered_total", "width_gold", "width_total")),
            gold_error.mean(), total_error.mean())


def grouped_metrics(records):
    yield summary("all", "pooled", records)
    axes = {"year": tuple(YEARS[i] for i in ORIGINS), "previous_size": ("0", "1-4", "5-19", "20+"),
            "history_group": ("previous_winner", "no_previous_medal", "special_entry"), "eligible": (0, 1)}
    for axis, groups in axes.items():
        for group in groups:
            yield summary(axis, group, [row for row in records if row[axis] == group])


def probability_metrics(first):
    groups = [("pooled", first)] + [(YEARS[i], [row for row in first if row["year"] == YEARS[i]]) for i in ORIGINS]
    for label, subset in groups:
        actual = np.array([row["actual_first"] for row in subset])
        for kind in ("calibrated", "unadjusted"):
            p = np.array([row[f"p_first_{kind}"] for row in subset])
            eps = 1e-8
            log_loss = -np.mean(actual * np.log(np.clip(p, eps, 1)) + (1 - actual) * np.log(np.clip(1 - p, eps, 1)))
            yield label, kind, len(p), actual.sum(), p.sum(), np.mean((p - actual) ** 2), log_loss


def calibration_bins(first):
    bins = [0, 0.02, 0.05, 0.10, 0.20, 1.000001]
    for kind in ("calibrated", "unadjusted"):
        for lo, hi in zip(bins, bins[1:]):
            subset = [row for row in first if lo <= row[f"p_first_{kind}"] < hi]
            actual = sum(row["actual_first"] for row in subset)
            upper = min(hi, 1)
            yield (kind, lo, upper, len(subset), actual,
                   np.mean([row[f"p_first_{kind}"] for row in subset]) if subset else None,
                   actual / len(subset) if subset else None)


def verify_reproduction(metrics, probability):
    source = ROOT / "output" / "adaptive_model" / "backtest.csv"
    with source.open(encoding="utf-8-sig", newline="") as handle:
        published_rows = list(csv.DictReader(handle))
    for values in metrics:
        row = dict(zip(METRIC_COLUMNS, values))
        if row["axis"] != "year":
            continue
        year = str(row["group"])
        final = next(r for r in published_rows if r["year"] == year and r["model"] == "joint_model")
        baseline = next(r for r in published_rows if r["year"] == year and r["model"] == "last_edition")
        for outcome in ("gold", "total"):
            np.testing.assert_allclose(row[f"mae_{outcome}"], float(final[f"mae_{outcome}"]))
            np.testing.assert_allclose(row[f"previous_mae_{outcome}"], float(baseline[f"mae_{outcome}"]))
            np.testing.assert_allclose(row[f"coverage_{outcome}"], float(final[f"coverage90_{outcome}"]))
            np.testing.assert_allclose(row[f"width_{outcome}"], float(final[f"avg_interval_width_{outcome}"]))
        assert row["n"] == int(final["evaluated_delegations"])
    for year, variant, n, actual, expected, brier, _ in probability:
        if year == "pooled" or variant != "calibrated":
            continue
        final = next(r for r in published_rows if r["year"] == str(year) and r["model"] == "joint_model")
        assert n == int(final["first_candidates"]) and actual == int(final["actual_first_medal_delegations"])
        np.testing.assert_allclose([expected, brier], [float(final["expected_first_medal_delegations"]),
                                                      float(final["brier_first_medal"])])


def main():
    source = ROOT / "题目" / "2025_Problem_C_Data"
    if not source.exists():
        source = ROOT / "2025_Problem_C_Data"
    records = rolling_records(AdaptiveShareModel(load_data(source), source), seed=2025)
    metrics = list(grouped_metrics(records))
    first = [row for row in records if row["first_candidate"]]
    probability = list(probability_metrics(first))
    verify_reproduction(metrics, probability)
    save_table(OUTPUT / "rolling_delegation.csv", RECORD_COLUMNS, ([r[c] for c in RECORD_COLUMNS] for r in records))
    save_table(OUTPUT / "rolling_metrics.csv", METRIC_COLUMNS, metrics)
    save_table(OUTPUT / "first_medal_scores.csv", ("year", "variant", "n", "observed_winners", "expected_winners", "brier", "log_loss"), probability)
    save_table(OUTPUT / "first_medal_calibration.csv", ("variant", "bin_lower", "bin_upper", "n", "observed_winners",
                                                       "mean_probability", "observed_rate"), calibration_bins(first))
    print(f"Verified all six published backtests and saved {len(records)} delegation-edition rows and {len(first)} first-medal candidates.")


if __name__ == "__main__":
    main()
