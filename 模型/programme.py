"""Counterfactual programme and roster comparisons using the fitted sport shares."""

import numpy as np

from data import YEARS, save_table
from model import expected_counts, first_probabilities, gold_total, normalize


def equal_size_programme(events, target):
    proportional = events * (target / events.sum())
    seats = np.floor(proportional).astype(int)
    order = np.argsort(-(proportional - seats), kind="stable")
    seats[order[:target - seats.sum()]] += 1
    return seats


def host_programme(events, history, host_gold_share):
    # Allow observed changes in existing sports and keep the number of events fixed.
    movements = np.max(np.abs(np.diff(history, axis=0)), axis=0)
    capacity = np.where(events > 0, movements, 0)
    result = events.copy()
    for _ in range(8):
        add = np.flatnonzero(result < events + capacity)
        drop = np.flatnonzero((result > np.maximum(1, events - capacity)) & (events > 0))
        if len(add) == 0 or len(drop) == 0:
            break
        best = add[np.argmax(host_gold_share[add])]
        worst = drop[np.argmin(host_gold_share[drop])]
        if host_gold_share[best] <= host_gold_share[worst]:
            break
        result[best] += 1
        result[worst] -= 1
    return result


def programme_analysis(model, index, settings, factor, concentration, output):
    data = model.data
    shares, baseline_supply = model.shares(index, settings, factor)
    off, _ = model.shares(index, settings, factor, host=False)
    baseline = gold_total(expected_counts(shares, baseline_supply))
    programme = baseline_supply[:, 0]
    host = data.hosts[index]
    first = data.first_candidates(index)
    historical = data.events[YEARS.index(2004):index]
    target = programme.sum()
    cases = [("paris_baseline", programme, shares, first), ("paris_no_home", programme, off, first)]
    for year in (2016, 2020):
        events = equal_size_programme(data.events[YEARS.index(year)], target)
        cases.append((f"{year}_mix_at_paris_size", events, shares, first))
    favourable = host_programme(programme, historical, shares[:, host, 0])
    cases.append(("host_favoured_reallocation", favourable, shares, first))
    last_roster = data.eligible(index) & (data.people[index - 1] > 0)
    last_shares = normalize(shares * last_roster[None, :, None], 1)
    if not np.allclose(last_shares[programme > 0].sum(axis=1), 1):
        raise RuntimeError("Restricting the roster emptied an active sport")
    cases.append(("paris_roster_only", programme, last_shares, first & last_roster))

    rows, supply_rows, summary = [], [], []
    for label, events, chance, first_mask in cases:
        if events.sum() != target:
            raise RuntimeError("A programme scenario changed the gold pool size")
        supply = model.medal_supply(index, settings[0], events)
        totals = gold_total(expected_counts(chance, supply))
        delta = totals - baseline
        if not np.allclose(totals.sum(axis=0), (supply[:, 0].sum(), supply.sum())):
            raise RuntimeError(f"Unallocated medals in scenario {label}")
        expected_first = first_probabilities(chance, supply, first_mask, concentration).sum()
        summary.append((label, target, supply.sum(), np.abs(events - programme).sum() // 2,
                        *totals[host], *delta[host], first_mask.sum(), expected_first))
        for i in np.flatnonzero(data.eligible(index)):
            rows.append((label, data.codes[i], *totals[i], *delta[i]))
        for s in np.flatnonzero(events + programme):
            supply_rows.append((label, data.sports[s], *supply[s], events[s] - programme[s],
                                (supply[s] * chance[s, host]).sum()))
    save_table(output / "programme_scenarios.csv",
               ("scenario", "noc", "gold_mean", "total_mean", "delta_gold", "delta_total"), rows)
    save_table(output / "programme_supply.csv",
               ("scenario", "sport", "gold_slots", "non_gold_slots", "delta_events", "usa_expected_total"), supply_rows)
    save_table(output / "programme_summary.csv",
               ("scenario", "gold_pool", "medal_pool", "events_reallocated", "usa_gold", "usa_total",
                "usa_delta_gold", "usa_delta_total", "first_candidates", "expected_first_medal_delegations"), summary)
