"""Assess the relation between medal concentration and next-Games downside risk."""

from itertools import product

import numpy as np

from data import SPECIAL_TEAMS, YEARS, save_table


def concentration_analysis(data, output, seed):
    historic = data.medals.sum(axis=3)
    official = data.official.sum(axis=2)
    rows = []
    for y, i in product(range(YEARS.index(2000), YEARS.index(2024)), range(len(data.codes))):
        now, later = official[y:y + 2, i]
        recorded = historic[y, :, i].sum()
        if data.codes[i] in SPECIAL_TEAMS or now < 3 or data.people[y + 1, i] == 0:
            continue
        coverage = recorded / now
        if not 0.85 <= coverage <= 1.15:
            continue
        hhi = np.square(historic[y, :, i] / recorded).sum()
        decline = now - later >= max(2, 0.25 * now)
        trend = np.log1p(now) - np.log1p(official[y - 1, i])
        rows.append((data.codes[i], YEARS[y], int(now), int(later), float(hhi), int(decline),
                     trend, int(i == data.hosts[y]), int(i == data.hosts[y + 1]), coverage))
    save_table(output / "concentration_panel.csv", (
        "noc", "origin_year", "origin_medals", "next_medals", "sport_hhi", "decline_25pct_at_least_2",
        "previous_log_medal_growth", "current_host", "next_host", "sport_record_coverage"
    ), rows)

    code = np.array([r[0] for r in rows])
    season = np.array([r[1] for r in rows])
    initial, _, hhi, decline, trend, host, next_host, _ = np.asarray([r[2:] for r in rows], dtype=float).T
    time = np.column_stack([season == year for year in np.unique(season)[1:]])
    design = np.column_stack((np.ones(len(rows)), hhi * 10, np.log1p(initial), trend, host, next_host, time))

    def coefficient(selection, weights=None):
        x, target = design[selection], decline[selection]
        if weights is not None:
            root = np.sqrt(weights)
            x, target = x * root[:, None], target * root
        return np.linalg.lstsq(x, target, rcond=None)[0][1]

    rng = np.random.default_rng(seed)
    statistics = []
    for label, selection in (("at_least_3", initial >= 3), ("at_least_5", initial >= 5)):
        groups, inverse = np.unique(code[selection], return_inverse=True)
        weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=2000)
        draws = [coefficient(selection, multiplicity[inverse]) for multiplicity in weights]
        leave_one = [coefficient(selection & (season != year)) for year in np.unique(season)]
        estimate = coefficient(selection)
        lo, hi = np.quantile(draws, (0.025, 0.975))
        statistics.append((label, selection.sum(), len(groups), decline[selection].mean(), estimate, lo, hi,
                           min(leave_one), max(leave_one)))
    save_table(output / "concentration_results.csv", (
        "specification", "delegation_editions", "delegations", "decline_frequency", "risk_delta_per_0_1_hhi",
        "bootstrap_p025", "bootstrap_p975", "leave_one_edition_min", "leave_one_edition_max"
    ), statistics)
