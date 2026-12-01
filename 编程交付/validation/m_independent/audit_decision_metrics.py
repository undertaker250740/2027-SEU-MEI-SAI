"""Check decision-grade performance of the frozen rolling forecasts.

Run with Python 3.11 from any directory. Inputs are the final fold-level
predictions from audit_rolling.py. All calibration uses completed earlier Games.
"""

import csv
import math
from pathlib import Path
from statistics import mean


OUTPUT = Path(__file__).resolve().parent
INPUT = OUTPUT.parent / "rolling" / "rolling_delegation.csv"
OUTCOMES = ("gold", "total")
COVERAGE = 0.90


def scores(rows, outcome, margin=0):
    lower = [max(0, int(row[f"lower_{outcome}"]) - margin) for row in rows]
    upper = [int(row[f"upper_{outcome}"]) + margin for row in rows]
    actual = [float(row[f"actual_{outcome}"]) for row in rows]
    misses_below = sum(value < bound for value, bound in zip(actual, lower))
    misses_above = sum(value > bound for value, bound in zip(actual, upper))
    return {
        "n": len(rows),
        "below": misses_below,
        "above": misses_above,
        "coverage": 1 - (misses_below + misses_above) / len(rows),
        "width": mean(hi - lo for lo, hi in zip(lower, upper)),
        "interval_score": mean(
            hi - lo + 20 * max(lo - value, value - hi, 0)
            for lo, hi, value in zip(lower, upper, actual)
        ),
    }


def required_margin(row, outcome):
    actual = float(row[f"actual_{outcome}"])
    return max(int(row[f"lower_{outcome}"]) - actual, actual - int(row[f"upper_{outcome}"]), 0)


def rolling_intervals(rows, years):
    strong = [row for row in rows if float(row["previous_total"]) >= 20]
    for outcome in OUTCOMES:
        history = []
        for year in years:
            test = [row for row in strong if int(row["year"]) == year]
            if history:
                rank = math.ceil((len(history) + 1) * COVERAGE)
                margin = int(sorted(history)[rank - 1])
                yield {"year": year, "outcome": outcome, "prior_n": len(history), "margin": 0,
                       "procedure": "published", **scores(test, outcome)}
                yield {"year": year, "outcome": outcome, "prior_n": len(history), "margin": margin,
                       "procedure": "rolling_margin", **scores(test, outcome, margin)}
            history.extend(required_margin(row, outcome) for row in test)


def eligibility(rows, years):
    states = {
        "eligible_entered": lambda row: row["eligible"] == row["entered"] == "1",
        "eligible_did_not_enter": lambda row: row["eligible"] == "1" and row["entered"] == "0",
        "ineligible_entered": lambda row: row["eligible"] == "0" and row["entered"] == "1",
    }
    for label, game_rows in [("pooled", rows)] + [(year, [row for row in rows if int(row["year"]) == year]) for year in years]:
        for state, match in states.items():
            subset = [row for row in game_rows if match(row)]
            for outcome in OUTCOMES:
                yield {
                    "year": label, "state": state, "outcome": outcome,
                    "won_any": sum(float(row["actual_total"]) > 0 for row in subset),
                    "expected_medals": sum(float(row[f"expected_{outcome}"]) for row in subset),
                    "actual_medals": sum(float(row[f"actual_{outcome}"]) for row in subset),
                    "absolute_error": sum(abs(float(row[f"expected_{outcome}"]) - float(row[f"actual_{outcome}"])) for row in subset),
                    **(scores(subset, outcome) if subset else {"n": 0, "below": 0, "above": 0, "coverage": "", "width": "", "interval_score": ""}),
                }


def forecast_scores(probabilities, actual):
    return {
        "sum_p": sum(probabilities),
        "brier": mean((p - y) ** 2 for p, y in zip(probabilities, actual)),
        "log_loss": -mean(math.log(max(1e-8, p if y else 1 - p)) for p, y in zip(probabilities, actual)),
    }


def first_medal(rows, years):
    history_wins = 0
    history_n = 0
    for year in years:
        test_all = [row for row in rows if int(row["year"]) == year]
        candidates = sorted(
            (row for row in test_all if row["first_candidate"] == "1"),
            key=lambda row: (-float(row["p_first_calibrated"]), row["noc"]),
        )
        actual = [int(row["actual_first"]) for row in candidates]
        outside = [row["noc"] for row in test_all if row["history_group"] == "no_previous_medal"
                   and row["first_candidate"] == "0" and float(row["actual_total"]) > 0]
        probabilities = [float(row["p_first_calibrated"]) for row in candidates]
        positives = [p for p, y in zip(probabilities, actual) if y]
        negatives = [p for p, y in zip(probabilities, actual) if not y]
        pairs = [int(p > q) + 0.5 * int(p == q) for p in positives for q in negatives]
        yield {"year": year, "n": len(candidates), "n_entered": sum(row["entered"] == "1" for row in candidates),
               "actual_first": sum(actual), "first_outside_candidate_set": " ".join(outside),
               "top_10_hits": sum(actual[:10]), "top_10_random_expected": 10 * sum(actual) / len(actual),
               "within_edition_auc": mean(pairs), "model": "fixed_pool",
               **forecast_scores(probabilities, actual)}
        if history_n:
            frequency = (history_wins + 0.5) / (history_n + 1)
            yield {"year": year, "n": len(candidates), "n_entered": sum(row["entered"] == "1" for row in candidates),
                   "actual_first": sum(actual), "first_outside_candidate_set": " ".join(outside),
                   "top_10_hits": "", "top_10_random_expected": "", "within_edition_auc": 0.5,
                   "model": "past_frequency", **forecast_scores([frequency] * len(actual), actual)}
        history_wins += sum(actual)
        history_n += len(actual)


def write(output, name, records):
    rows = list(records)
    with (output / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    output = OUTPUT / "corrected_decision"
    output.mkdir(exist_ok=True)
    with INPUT.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    years = sorted({int(row["year"]) for row in rows})
    assert len(rows) == len({(row["year"], row["noc"]) for row in rows})
    assert years == [2004, 2008, 2012, 2016, 2020, 2024]
    assert sum(float(row["previous_total"]) >= 20 for row in rows) == 78

    ranges = write(output, "strong_interval_trial.csv", rolling_intervals(rows, years))
    write(output, "eligibility_errors.csv", eligibility(rows, years))
    first = write(output, "first_medal_frequency.csv", first_medal(rows, years))

    for outcome in OUTCOMES:
        for procedure in ("published", "rolling_margin"):
            subset = [row for row in ranges if row["outcome"] == outcome and row["procedure"] == procedure]
            n = sum(row["n"] for row in subset)
            for key in ("coverage", "width", "interval_score"):
                value = sum(row[key] * row["n"] for row in subset) / n
                print(f"Strong, {n=}, {outcome} {procedure} {key}: {value:.6f}")
    for procedure in ("fixed_pool", "past_frequency"):
        subset = [row for row in first if row["model"] == procedure and row["year"] != years[0]]
        print(procedure, {key: mean(row[key] for row in subset) for key in ("brier", "log_loss", "within_edition_auc")})


if __name__ == "__main__":
    main()
