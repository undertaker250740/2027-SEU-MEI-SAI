"""Check that each rolling forecast is invariant to masking future observations."""

import csv
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np


VALIDATION = Path(__file__).resolve().parent
PROJECT = VALIDATION.parents[1]
sys.path.insert(0, str(PROJECT / "模型"))

from adaptive import AdaptiveShareModel
from data import YEARS, load_data
from model import ORIGINS, first_probabilities


def masked(array, origin):
    before = array.copy()
    before[origin:] = 0
    return before


def cutoff_model(data, source, origin):
    # Keep the same codes and known host information so the shares can be compared cell by cell.
    historical = replace(
        data, entries=masked(data.entries, origin), people=masked(data.people, origin),
        medals=masked(data.medals, origin), official=masked(data.official, origin), events=masked(data.events, origin),
        first_year=np.where(data.first_year < YEARS[origin], data.first_year, 9999),
    )
    model = AdaptiveShareModel(historical, source)
    for name in ("active", "wins", "medal_slots"):
        setattr(model.athletes, name, masked(getattr(model.athletes, name), origin))
    return model


def forecast(model, origin):
    earlier = [edition for edition in ORIGINS if edition < origin]
    settings = {edition: model.select_settings(edition) for edition in (*earlier, origin)}
    # Hold dispersion fixed for this test of model information flow.
    dispersion = 50.0
    factor = model.calibrate_first(earlier, settings, dict.fromkeys(earlier, dispersion))
    shares, supply = model.shares(origin, settings[origin], factor)
    candidates = model.data.first_candidates(origin)
    return (settings[origin], model.select_mixture(origin), factor, supply, model.data.eligible(origin),
            candidates, shares, first_probabilities(shares, supply, candidates, dispersion))


def main():
    source = PROJECT / "题目" / "2025_Problem_C_Data"
    if not source.is_dir():
        source = PROJECT / "2025_Problem_C_Data"
    data = load_data(source)
    reference = AdaptiveShareModel(data, source)
    rows = []
    for origin in ORIGINS:
        original = forecast(reference, origin)
        scrubbed = forecast(cutoff_model(data, source, origin), origin)
        for name, full, stripped in zip(("settings", "mixture", "first-medal multiplier", "medal supply", "eligibility",
                                         "first-medal candidates", "sport shares", "first-medal probabilities"),
                                        original, scrubbed):
            np.testing.assert_allclose(full, stripped, rtol=0, atol=1e-12, err_msg=f"{YEARS[origin]}: {name}")
        rows.append((YEARS[origin], np.max(np.abs(original[-2] - scrubbed[-2])),
                     np.max(np.abs(original[-1] - scrubbed[-1])), int(original[-3].sum()), "pass"))
        print(f"{YEARS[origin]} cutoff test passed", flush=True)

    with (VALIDATION / "forecast_cutoff_test.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("year", "max_share_abs_difference", "max_first_medal_probability_abs_difference",
                         "first_medal_candidates", "status"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
