"""Audit the frozen Problem C delivery, without fitting the medal forecast."""

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[2]
MODEL_OUTPUT = ROOT / "output" / "adaptive_model"
SEEDS = OUTPUT.parents[1] / "forecast_seed_sensitivity.csv"
DATA = ROOT / "题目" / "2025_Problem_C_Data"
MEDAL_COLORS = ("Gold", "Silver", "Bronze")

sys.path.insert(0, str(ROOT / "模型"))
from data import ALIASES, YEARS, canonical_noc, load_data, name_key, sport_group  # noqa: E402


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write_rows(filename, rows):
    if not rows:
        raise ValueError(f"No rows for {filename}")
    with (OUTPUT / filename).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def require_close(value, expected, label, atol=1e-8):
    if not np.allclose(value, expected, rtol=0, atol=atol):
        raise ValueError(f"{label}: {value} != {expected}")


def reconstruction():
    model = load_data(DATA)
    aliases = {name_key(label): code for label, code in ALIASES.items()}
    completed = YEARS[:-1]
    all_names = defaultdict(set)
    awards, ambiguous_rows = set(), Counter()
    for row in read_rows(DATA / "summerOly_athletes.csv"):
        year, noc = int(row["Year"]), canonical_noc(row["NOC"])
        if year not in completed:
            continue
        all_names[year, name_key(row["Team"])].add(noc)
        if row["Medal"] not in MEDAL_COLORS:
            continue
        if ", " in row["Sport"]:
            ambiguous_rows[year] += 1
            continue
        awards.add((year, noc, row["Sport"], row["Event"], row["Medal"]))

    official = {}
    for row in read_rows(DATA / "summerOly_medal_counts.csv"):
        year = int(row["Year"])
        if year not in completed:
            continue
        label = name_key(row["NOC"])
        possible = all_names[year, label]
        if len(possible) == 1:
            noc = next(iter(possible))
        else:
            noc = aliases[label]
        counts = np.array([int(row[color]) for color in MEDAL_COLORS])
        if counts.sum() != int(row["Total"]) or min(counts) < 0:
            raise ValueError(f"Invalid source medal counts in {year} {noc}")
        if (year, noc) in official:
            raise ValueError(f"Duplicate official medal row in {year} {noc}")
        official[year, noc] = counts

    by_noc, by_sport = Counter(), Counter()
    for year, noc, discipline, _, medal in awards:
        by_noc[year, noc, medal] += 1
        by_sport[year, sport_group(discipline), medal] += 1

    yearly, teams, sports = [], [], []
    official_codes = set(official)
    all_codes = official_codes | {(year, noc) for year, noc, _ in by_noc}
    model_noc = {code: i for i, code in enumerate(model.codes)}
    model_sport = {sport: i for i, sport in enumerate(model.sports)}
    for idx, year in enumerate(completed):
        zero = np.zeros(3, dtype=int)
        noc_rows = []
        for y, noc in sorted(all_codes):
            if y != year:
                continue
            official_counts = official.get((year, noc), zero)
            athlete_counts = np.array([by_noc[year, noc, color] for color in MEDAL_COLORS])
            official_total, athlete_total = official_counts.sum(), athlete_counts.sum()
            delta = athlete_counts - official_counts
            np.testing.assert_array_equal(
                model.official[idx, model_noc[noc]],
                [official_counts[0], official_counts[1:].sum()],
                err_msg=f"Model official reconciliation {year} {noc}",
            )
            np.testing.assert_array_equal(
                model.medals[idx, :, model_noc[noc]].sum(axis=0),
                [athlete_counts[0], athlete_counts[1:].sum()],
                err_msg=f"Model athlete reconciliation {year} {noc}",
            )
            noc_rows.append(dict(
                year=year, noc=noc, delegation=model.names[model_noc[noc]],
                in_official_medal_table=int((year, noc) in official_codes),
                official_gold=official_counts[0], official_silver=official_counts[1],
                official_bronze=official_counts[2], official_total=official_total,
                reconstructed_gold=athlete_counts[0], reconstructed_silver=athlete_counts[1],
                reconstructed_bronze=athlete_counts[2], reconstructed_total=athlete_total,
                delta_gold=delta[0], delta_silver=delta[1], delta_bronze=delta[2],
                delta_total=athlete_total-official_total,
            ))
        teams.extend(noc_rows)
        official_nocs = [row for row in noc_rows if row["in_official_medal_table"]]
        off = sum(r["official_total"] for r in official_nocs)
        reconstructed = sum(r["reconstructed_total"] for r in official_nocs)
        extra = sum(r["reconstructed_total"] for r in noc_rows if not r["in_official_medal_table"])
        yearly.append(dict(
            year=year, official_nocs=len(official_nocs), official_total=off,
            reconstructed_official_nocs=reconstructed, athlete_only_medals=extra,
            reconstructed_all_nocs=reconstructed+extra, net_gap=reconstructed-off,
            undercount=-sum(min(0, r["delta_total"]) for r in official_nocs),
            overcount=sum(max(0, r["delta_total"]) for r in official_nocs),
            exact_nocs=sum(all(r[f"delta_{color.lower()}"] == 0 for color in MEDAL_COLORS)
                           for r in official_nocs),
            mismatched_nocs=sum(any(r[f"delta_{color.lower()}"] != 0 for color in MEDAL_COLORS)
                                for r in official_nocs),
            programme_events=int(model.events[idx].sum()),
            excluded_multisport_medal_rows=ambiguous_rows[year],
            gold_gap=sum(r["delta_gold"] for r in official_nocs),
            silver_gap=sum(r["delta_silver"] for r in official_nocs),
            bronze_gap=sum(r["delta_bronze"] for r in official_nocs),
            reconstruction_ratio=reconstructed/off,
        ))
        for sport in model.sports:
            gold, silver, bronze = [by_sport[year, sport, color] for color in MEDAL_COLORS]
            events = model.events[idx, model_sport[sport]]
            if events:
                sports.append(dict(
                    year=year, sport=sport, programme_events=events, recorded_gold=gold,
                    recorded_silver=silver, recorded_bronze=bronze,
                    recorded_total=gold+silver+bronze, recorded_gold_minus_events=gold-events,
                ))
    write_rows("edition_reconciliation.csv", yearly)
    write_rows("delegation_reconciliation.csv", teams)
    write_rows("paris_reconciliation_by_noc.csv", [r for r in teams if r["year"] == 2024])
    write_rows("sport_programme_reconciliation.csv", sports)


def programme_sensitivity():
    scenarios = read_rows(MODEL_OUTPUT / "programme_scenarios.csv")
    summary = read_rows(MODEL_OUTPUT / "programme_summary.csv")
    supply = read_rows(MODEL_OUTPUT / "programme_supply.csv")
    forecast = read_rows(MODEL_OUTPUT / "forecast_2028.csv")
    base_label = "paris_baseline"
    baseline = {row["noc"]: row for row in scenarios if row["scenario"] == base_label}
    by_forecast = {row["noc"]: row for row in forecast}
    baseline_summary = next(row for row in summary if row["scenario"] == base_label)
    baseline_pool = float(baseline_summary["medal_pool"])
    baseline_gold = float(baseline_summary["gold_pool"])
    results, audit, supply_effects = [], [], []
    if set(baseline) != set(by_forecast):
        raise ValueError("Programme model does not use the released baseline delegation list")
    for noc, row in baseline.items():
        require_close(float(row["total_mean"]), float(by_forecast[noc]["total_mean"]), f"Baseline total {noc}")
        require_close(float(row["gold_mean"]), float(by_forecast[noc]["gold_mean"]), f"Baseline gold {noc}")
    base_supply = {r["sport"]: r for r in supply if r["scenario"] == base_label}
    for case in summary:
        scenario = case["scenario"]
        case_rows = [row for row in scenarios if row["scenario"] == scenario]
        case_supply = {row["sport"]: row for row in supply if row["scenario"] == scenario}
        gold_pool = float(case["gold_pool"])
        total_pool = float(case["medal_pool"])
        gold_sum = sum(float(row["gold_mean"]) for row in case_rows)
        total_sum = sum(float(row["total_mean"]) for row in case_rows)
        require_close(gold_pool, baseline_gold, f"{scenario}: fixed gold programme")
        require_close(gold_sum, gold_pool, f"{scenario}: gold conservation")
        require_close(total_sum, total_pool, f"{scenario}: total conservation")
        require_close(sum(float(r["gold_slots"]) for r in case_supply.values()), gold_pool, f"{scenario}: supply")
        require_close(sum(float(r["gold_slots"]) + float(r["non_gold_slots"])
                          for r in case_supply.values()), total_pool, f"{scenario}: total supply")
        if len(case_rows) != len(baseline) or {r["noc"] for r in case_rows} != set(baseline):
            raise ValueError(f"{scenario}: duplicate or missing NOC in programme output")
        changes = []
        for row in case_rows:
            noc = row["noc"]
            initial = float(baseline[noc]["total_mean"])
            total = float(row["total_mean"])
            gold_delta = float(row["delta_gold"])
            total_delta = float(row["delta_total"])
            size_delta = initial * (total_pool / baseline_pool - 1)
            redistribution = total_delta - size_delta
            changes.append(redistribution)
            require_close(total_delta, total - initial, f"{scenario}: delta total {noc}")
            require_close(gold_delta, float(row["gold_mean"]) - float(baseline[noc]["gold_mean"]),
                          f"{scenario}: delta gold {noc}")
            results.append(dict(
                scenario=scenario, noc=noc, delegation=by_forecast[noc]["delegation"],
                baseline_total=initial, gold_delta=gold_delta, total_delta=total_delta,
                pure_size_total_delta=size_delta, conditional_redistribution_total_delta=redistribution,
                scenario_total=total, scenario_pool=total_pool,
            ))
        require_close(sum(changes), 0, f"{scenario}: redistribution conserves totals")
        audit.append(dict(
            scenario=scenario, gold_pool=int(gold_pool), total_pool=int(total_pool),
            events_reallocated=int(case["events_reallocated"]), gold_sum=gold_sum, total_sum=total_sum,
            total_delta_sum=total_sum-baseline_pool,
            conditional_redistribution_sum=sum(changes),
            redistribution_half_l1=sum(map(abs, changes))/2,
            active_forecast_delegations=sum(float(row["total_mean"]) > 1e-10 for row in case_rows),
            first_medal_candidates=int(case["first_candidates"]),
            expected_first_medals=float(case["expected_first_medal_delegations"]),
        ))
        for sport, row in sorted(case_supply.items()):
            original = base_supply.get(sport)
            start = float(original["usa_expected_total"]) if original else 0
            final = float(row["usa_expected_total"])
            supply_effects.append(dict(
                scenario=scenario, sport=sport, delta_events=int(row["delta_events"]),
                usa_baseline_total=start, usa_scenario_total=final, usa_delta_total=final-start,
            ))
    write_rows("programme_delegation_effects.csv", results)
    write_rows("programme_checks.csv", audit)
    write_rows("programme_sport_effects.csv", supply_effects)


def seed_precision():
    metadata = json.loads((MODEL_OUTPUT / "run_metadata.json").read_text(encoding="utf-8"))
    issue = read_rows(MODEL_OUTPUT / "first_medal_count_2028.csv")
    count = np.array([int(row["first_medal_delegations"]) for row in issue])
    probabilities = np.array([float(row["probability"]) for row in issue])
    require_close(probabilities.sum(), 1, "First-medal probability sum")
    n = int(metadata["simulations"])
    require_close(n * probabilities, np.rint(n * probabilities), "First-medal integer frequencies")
    expected = count @ probabilities
    first_variance = ((count - expected) ** 2) @ probabilities
    require_close(expected, metadata["first_medal_expected_simulated"], "Published simulated expectation")
    seed_rows = read_rows(SEEDS)
    means = np.array([float(row["first_medal_mean"]) for row in seed_rows])
    event = np.array([float(row["p_first_count_3"]) for row in seed_rows])
    sample_sizes = np.array([int(row["simulations"]) for row in seed_rows])
    reference = next(r for r in seed_rows if int(r["seed"]) == int(metadata["seed"]))
    require_close(float(reference["first_medal_mean"]), expected, "Reference seed mean")
    p3 = probabilities[count == 3][0]
    require_close(float(reference["p_first_count_3"]), p3, "Reference seed modal probability")
    mean_se = math.sqrt(first_variance / n)
    p3_se = math.sqrt(p3 * (1-p3) / n)
    adaptive_mean = metadata["first_medal_expected_analytic"]
    precision = [
        dict(statistic="first_count_mean", reference=expected, reference_mc_se=mean_se,
             between_seed_sd=means.std(ddof=1), min_seed=means.min(), max_seed=means.max(),
             pooled_seed_value=np.average(means, weights=sample_sizes), analytical_reference=adaptive_mean),
        dict(statistic="p_first_count_3", reference=p3, reference_mc_se=p3_se,
             between_seed_sd=event.std(ddof=1), min_seed=event.min(), max_seed=event.max(),
             pooled_seed_value=np.average(event, weights=sample_sizes), analytical_reference=""),
    ]
    write_rows("seed_precision_summary.csv", precision)
    plotting = [dict(row, reference_mean_mc_se=mean_se,
                     p3_mc_se=math.sqrt(p*(1-p)/n_s),
                     analytical_expected_count=adaptive_mean)
                for row, p, n_s in zip(seed_rows, event, sample_sizes)]
    write_rows("seed_precision.csv", plotting)


def coaching_transfer():
    teams = {(r["noc"], r["sport"]): r for r in read_rows(MODEL_OUTPUT / "sport_contributions_2028.csv")}
    cases = read_rows(MODEL_OUTPUT / "coach_scenarios_2028.csv")
    results = []
    for case in cases:
        noc, sport = case["noc"], case["sport"]
        target = teams[noc, sport]
        pool = np.array([float(target[column]) for column in ("sport_gold_supply", "sport_non_gold_supply")])
        gold, total = (float(target[name]) for name in ("expected_gold", "expected_total"))
        probability = np.array([gold, total-gold]) / pool
        odds = np.array([float(case[f"odds_p{q}"]) for q in (10, 50, 90)])
        for fraction in np.linspace(0, 1, 21):
            multiplier = odds[:, None] ** (2 * fraction)
            adjusted = probability * multiplier / (1-probability + probability*multiplier)
            gain = (adjusted - probability) @ pool
            if fraction == 0.5:
                for q, value in zip((10, 50, 90), gain):
                    require_close(value, float(case[f"increment_p{q}"]), f"{noc}: half transfer")
            if fraction == 1:
                require_close(gain[1], float(case["full_transfer_increment_p50"]), f"{noc}: full transfer")
            results.append(dict(
                noc=noc, sport=sport, transfer_fraction=fraction, baseline_total=total,
                increment_p10=gain[0], increment_p50=gain[1], increment_p90=gain[2],
            ))
    write_rows("coaching_transfer.csv", results)


def concentration_grid():
    rows = read_rows(MODEL_OUTPUT / "concentration_panel.csv")
    published = read_rows(MODEL_OUTPUT / "concentration_results.csv")
    teams = np.array([r["noc"] for r in rows])
    years = np.array([int(r["origin_year"]) for r in rows])
    data_columns = ("origin_medals", "next_medals", "sport_hhi",
                    "previous_log_medal_growth", "current_host", "next_host")
    current, following, hhi, trend, host, next_host = np.asarray(
        [[float(r[c]) for c in data_columns] for r in rows],
    ).T
    periods = np.unique(years)
    indicators = np.column_stack([years == year for year in periods[1:]])
    design = np.column_stack((np.ones(len(rows)), hhi*10, np.log1p(current), trend,
                              host, next_host, indicators))
    repeats = 2000
    results, omitted = [], []
    for minimum in (3, 5, 10):
        for cutoff in (0.20, 0.25, 1/3):
            selected = current >= minimum
            event = current-following >= np.maximum(2, cutoff*current)
            x, y = design[selected], event[selected].astype(float)
            groups, inverse = np.unique(teams[selected], return_inverse=True)
            estimate = np.linalg.lstsq(x, y, rcond=None)[0][1]
            if cutoff == 0.25 and minimum < 10:
                original = next(r for r in published if r["specification"] == f"at_least_{minimum}")
                require_close(estimate, float(original["risk_delta_per_0_1_hhi"]), "Concentration point estimate")
            rng = np.random.default_rng(92025)
            draws = rng.multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=repeats)
            coefficients = []
            for draw in draws:
                weight = np.sqrt(draw[inverse])
                coefficients.append(np.linalg.lstsq(x*weight[:, None], y*weight, rcond=None)[0][1])
            lo, hi = np.quantile(coefficients, [0.025, 0.975])
            results.append(dict(
                min_origin_medals=minimum, decline_fraction=cutoff, minimum_absolute_decline=2,
                rows=len(y), delegations=len(groups), decline_frequency=y.mean(),
                risk_delta_pp_per_0_1_hhi=100*estimate, bootstrap_p025_pp=100*lo,
                bootstrap_p975_pp=100*hi, bootstrap_replicates=repeats,
            ))
            for year in periods:
                retained = selected & (years != year)
                b = np.linalg.lstsq(design[retained], event[retained], rcond=None)[0][1]
                omitted.append(dict(
                    min_origin_medals=minimum, decline_fraction=cutoff, omit_year=year,
                    rows=retained.sum(), risk_delta_pp_per_0_1_hhi=100*b,
                ))
    write_rows("concentration_grid.csv", results)
    write_rows("concentration_leave_one_edition.csv", omitted)


if __name__ == "__main__":
    reconstruction()
    programme_sensitivity()
    seed_precision()
    coaching_transfer()
    concentration_grid()
    print("All frozen-result reconciliation checks passed.")
