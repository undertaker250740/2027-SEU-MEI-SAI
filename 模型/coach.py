"""Matched historical performance comparisons and conditional coaching scenarios."""

import numpy as np

from data import MEDALS, SPECIAL_TEAMS, YEARS, canonical_noc, read_rows, save_table
from model import normalize


def matched_trajectory(medals, entries, start, target, excluded):
    """Return five editions of medal shares for the target and its matched peers."""
    before, window = slice(start - 3, start), slice(start - 3, start + 2)
    active = (entries[before] > 0).sum(axis=0) >= 2
    eligible = np.flatnonzero(active & ~excluded & (np.arange(entries.shape[1]) != target))
    pool = medals.sum(axis=1)
    if not active[target] or len(eligible) < 5 or np.any(pool[window] == 0):
        return None
    shares = normalize(medals, 1)
    pre_size = np.log1p(entries[before].T).mean(axis=1)
    features = np.column_stack((shares[before].T, pre_size))
    scale = np.maximum(features[np.append(eligible, target)].std(axis=0), 0.02)
    distance = np.linalg.norm((features[eligible] - features[target]) / scale, axis=1)
    nearest = np.argsort(distance, kind="stable")[:5]
    peers = eligible[nearest]
    weights = 1 / (distance[nearest] + 0.7)
    weights /= weights.sum()
    comparison = shares[:, peers] @ weights
    return shares[window, target], comparison[window], pool[window], peers


def matched_shift(medals, entries, start, target, excluded):
    """Compare post-period medal shares after correcting the mean pre-period gap."""
    trajectory = matched_trajectory(medals, entries, start, target, excluded)
    if trajectory is None:
        return None
    observed, comparison, pool, peers = trajectory
    pre_gap = observed[:3] - comparison[:3]
    expected = np.clip(comparison[3:] + pre_gap.mean(), 0, 1)
    return (observed[3:] - expected) * pool[3:], expected, observed[3:], pool[3:], peers, np.std(pre_gap)


def comparison_exclusions(data, start):
    excluded = np.isin(data.codes, list(SPECIAL_TEAMS))
    excluded[data.hosts[start:start + 2]] = True
    return excluded


def women_volleyball_panel(data, source):
    codes = {code: i for i, code in enumerate(data.codes)}
    years = {year: i for i, year in enumerate(YEARS[:-1])}
    people, medal_records = set(), set()
    for row in read_rows(source / "summerOly_athletes.csv"):
        year = int(row["Year"])
        if year not in years or row["Sport"] != "Volleyball" or row["Sex"] != "F":
            continue
        y, i = years[year], codes[canonical_noc(row["NOC"])]
        people.add((y, i, row["Name"]))
        if row["Medal"] in MEDALS:
            medal_records.add((y, i, row["Event"], row["Medal"]))
    shape = (len(years), len(codes))
    medals, entries = np.zeros(shape), np.zeros(shape)
    for i, j, _ in people:
        entries[i, j] += 1
    for i, j, _, _ in medal_records:
        medals[i, j] += 1
    return medals, entries


def historical_cases(data, source, output):
    codes = {code: i for i, code in enumerate(data.codes)}
    years = {year: i for i, year in enumerate(YEARS[:-1])}
    medals, entries = women_volleyball_panel(data, source)

    # These two example years are reported for interpretation only.
    # Investment-scenario parameters are estimated separately from the historical panel.
    rows = []
    for year, noc in ((2008, "USA"), (2016, "CHN")):
        start, target = years[year], codes[noc]
        excluded = comparison_exclusions(data, start)
        result = matched_shift(medals, entries, start, target, excluded)
        if result is None:
            raise RuntimeError(f"Insufficient pre-period data to compare {noc} {year} volleyball")
        gap, _, _, _, peers, pre_rmse = result
        placebo = []
        for other in np.flatnonzero(~excluded):
            if other == target:
                continue
            trial_excluded = excluded.copy()
            trial_excluded[target] = True
            trial = matched_shift(medals, entries, start, other, trial_excluded)
            if trial is not None:
                placebo.append(trial[0][0])
        tail = (1 + np.count_nonzero(np.asarray(placebo) >= gap[0])) / (1 + len(placebo))
        rows.append((noc, "Women's indoor volleyball", year, *medals[start:start + 2, target],
                     *gap, pre_rmse, len(placebo), tail, "|".join(data.codes[k] for k in peers)))
    save_table(output / "coach_case_evidence.csv", (
        "noc", "programme", "case_year", "observed_medals_year", "observed_medals_next",
        "matched_gap_year", "matched_gap_next", "pre_period_gap_sd_share",
        "placebo_teams", "placebo_upper_tail_share", "peer_nocs"
    ), rows)


def sustained_odds_uplifts(data, medals, entries):
    uplifts = []
    for year in (2004, 2008, 2012, 2016, 2020):
        start = YEARS.index(year)
        excluded = comparison_exclusions(data, start)
        for target in np.flatnonzero(~excluded & (entries[start:start + 2] > 0).all(axis=0)):
            effect = matched_shift(medals, entries, start, target, excluded)
            if effect is None or np.any(effect[0] <= 0) or np.mean(effect[0]) < 0.5:
                continue
            _, reference, observed, pool, _, _ = effect
            # Half-medal smoothing keeps odds finite when the benchmark predicts zero.
            reference_odds = (reference * pool + 0.5) / ((1 - reference) * pool + 0.5)
            observed_odds = (observed * pool + 0.5) / ((1 - observed) * pool + 0.5)
            uplifts.append(np.exp(np.log(observed_odds / reference_odds).mean()))
    return uplifts


def investment_scenarios(model, index, settings, factor, output):
    data = model.data
    shares, supply = model.shares(index, settings, factor)
    results = []
    for s in np.flatnonzero(supply.sum(axis=1) >= 15):
        medals = data.medals[:index, s].sum(axis=2)
        entries = data.entries[:index, s]
        uplifts = sustained_odds_uplifts(data, medals, entries)
        if len(uplifts) < 8:
            continue
        full_odds = np.quantile(uplifts, (0.10, 0.50, 0.90))
        # Transfer half of the historical positive shift on the log-odds scale.
        # Full transfer is retained as a sensitivity comparison.
        odds = np.sqrt(full_odds)
        base = shares[s] @ supply[s]
        candidates = (base >= 0.5) & (base <= 4) & (entries[-3:] > 0).all(axis=0)
        for i in np.flatnonzero(candidates & data.eligible(index)):
            if data.codes[i] in SPECIAL_TEAMS or i == data.hosts[index]:
                continue
            p = shares[s, i]
            adjusted = p[None, :] * odds[:, None] / (1 - p[None, :] + p[None, :] * odds[:, None])
            increase = (adjusted - p[None, :]) @ supply[s]
            full = p * full_odds[1] / (1 - p + p * full_odds[1])
            full_increment = (full - p) @ supply[s]
            results.append((data.codes[i], data.sports[s], len(uplifts), base[i], *odds, *increase,
                            base[i] + increase[1], full_increment))
    selected, seen_nocs, seen_sports = [], set(), set()
    for row in sorted(results, key=lambda r: (-r[8], r[0], r[1])):
        noc, sport = row[:2]
        if noc in seen_nocs or sport in seen_sports:
            continue
        selected.append(row)
        seen_nocs.add(noc)
        seen_sports.add(sport)
        if len(selected) == 3:
            break
    if len(selected) != 3:
        raise RuntimeError("The screening rules did not identify three coach scenarios")
    save_table(output / "coach_scenarios_2028.csv", (
        "noc", "sport", "historical_positive_windows", "baseline_medals", "odds_p10", "odds_p50", "odds_p90",
        "increment_p10", "increment_p50", "increment_p90", "scenario_medals_p50", "full_transfer_increment_p50"
    ), selected)
