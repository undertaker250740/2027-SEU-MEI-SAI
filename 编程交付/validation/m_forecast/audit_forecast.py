"""Reconcile the corrected LA 2028 forecasts against the supplied roster and medal files."""

import argparse
import csv
from hashlib import sha256
from collections import defaultdict
import json
from math import fsum, isclose
from pathlib import Path
import re
import unicodedata


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
SOURCE = PROJECT / "\u9898\u76ee" / "2025_Problem_C_Data"
RESULTS = PROJECT / "output" / "adaptive_model"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def name_key(name):
    name = re.sub(r"-\d+$", "", name)
    return "".join(c for c in unicodedata.normalize("NFKD", name).casefold() if c.isalnum())


def count_quantile(rows, cutoff):
    cumulative = 0.0
    for count, probability in rows:
        cumulative += probability
        if cumulative >= cutoff:
            return count
    raise ValueError(f"Count distribution does not reach quantile {cutoff}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--report", type=Path, default=HERE / "forecast_audit.json")
    args = parser.parse_args()
    results = args.results
    metadata = json.loads((results / "run_metadata.json").read_text(encoding="utf-8"))
    forecast = read_csv(results / "forecast_2028.csv")
    by_noc = {row["noc"]: row for row in forecast}
    assert len(by_noc) == len(forecast) == metadata["candidate_delegations"]
    assert len({name_key(row["delegation"]) for row in forecast}) == len(forecast)
    assert [int(r["rank_by_expected_gold"]) for r in forecast] == list(range(1, len(forecast) + 1))
    gold_rank = sorted(forecast, key=lambda row: (-float(row["gold_mean"]), -float(row["total_mean"]), row["noc"]))
    assert forecast == gold_rank

    paris_nocs = set()
    paris_codes_by_name = defaultdict(set)
    recent_nocs = set()
    lebanon_raw_codes = defaultdict(set)
    with (SOURCE / "summerOly_athletes.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            year = int(row["Year"])
            if name_key(row["Team"]) == "lebanon":
                lebanon_raw_codes[row["NOC"]].add(year)
            noc = "LBN" if row["NOC"] == "LIB" else row["NOC"]
            if year in (2016, 2020, 2024):
                recent_nocs.add(noc)
            if year == 2024:
                paris_nocs.add(noc)
                paris_codes_by_name[name_key(row["Team"])].add(noc)
    excluded_special_history = {"ROC", "OAR", "IOA", "IOP", "ROT", "EUN", "ZZX"}
    assert set(by_noc) == (recent_nocs - excluded_special_history) | {"USA"}
    assert "LIB" not in by_noc and by_noc["LBN"]["first_medal_candidate"] == "0"
    assert {r["noc"] for r in forecast if r["participated_2024"] == "1"} == (paris_nocs & set(by_noc))
    assert {r["noc"] for r in forecast if r["special_category"] == "1"} == {"AIN", "EOR"}
    official = read_csv(SOURCE / "summerOly_medal_counts.csv")
    old_lebanon = [row for row in official if row["NOC"] == "Lebanon" and int(row["Total"]) > 0]
    assert old_lebanon and min(int(r["Year"]) for r in old_lebanon) == 1952
    expected_paris = {}
    name_aliases = {"South Korea": "KOR", "Iran": "IRI", "Czech Republic": "CZE", "Hong Kong": "HKG",
                    "Turkey": "TUR", "North Korea": "PRK", "Moldova": "MDA", "Ivory Coast": "CIV",
                    "Refugee Olympic Team": "EOR"}
    for row in (r for r in official if r["Year"] == "2024"):
        label = row["NOC"]
        options = paris_codes_by_name[name_key(label)]
        noc = next(iter(options)) if len(options) == 1 else name_aliases[label]
        assert noc not in expected_paris and noc in by_noc
        expected_paris[noc] = (int(row["Gold"]), int(row["Total"]))
    assert len(expected_paris) == 91 and sum(t for _, t in expected_paris.values()) == 1039
    for noc, row in by_noc.items():
        assert (int(row["gold_2024"]), int(row["total_2024"])) == expected_paris.get(noc, (0, 0))

    for row in forecast:
        gold = float(row["gold_mean"])
        total = float(row["total_mean"])
        gold_prior = int(row["gold_2024"])
        total_prior = int(row["total_2024"])
        assert 0 <= gold <= total
        assert 0 <= gold_prior <= total_prior
        assert int(row["gold_p05"]) <= int(row["total_p05"])
        assert int(row["gold_p95"]) <= int(row["total_p95"])
        assert bool(row["p_first_medal"]) == (row["first_medal_candidate"] == "1")
        for medal in ("gold", "total"):
            lower = int(row[f"{medal}_p05"])
            upper = int(row[f"{medal}_p95"])
            up = float(row[f"p_{medal}_up"])
            down = float(row[f"p_{medal}_down"])
            assert 0 <= lower <= upper
            assert min(up, down) >= 0 and up + down <= 1 + 1e-12

    candidates = [r for r in forecast if r["first_medal_candidate"] == "1"]
    assert len(candidates) == metadata["first_medal_candidates"]
    assert all(0 <= float(r["p_first_medal"]) <= 1 and r["special_category"] == "0" for r in candidates)
    expected_first = fsum(float(r["p_first_medal"]) for r in candidates)
    assert isclose(expected_first, metadata["first_medal_expected_analytic"])
    first_dist = [(int(r["first_medal_delegations"]), float(r["probability"]))
                  for r in read_csv(results / "first_medal_count_2028.csv")]
    assert isclose(fsum(p for _, p in first_dist), 1)
    assert isclose(fsum(k * p for k, p in first_dist), metadata["first_medal_expected_simulated"])
    assert max(first_dist, key=lambda item: item[1]) == (
        metadata["first_medal_mode"], metadata["first_medal_mode_probability"])
    assert [count_quantile(first_dist, cutoff) for cutoff in (0.05, 0.95)] == metadata["first_medal_interval_90"]

    scenarios = read_csv(results / "programme_summary.csv")
    scenario_rows = read_csv(results / "programme_scenarios.csv")
    by_scenario = defaultdict(dict)
    for row in scenario_rows:
        rows = by_scenario[row["scenario"]]
        assert row["noc"] not in rows
        rows[row["noc"]] = row
    baseline = by_scenario["paris_baseline"]
    assert all(r["gold_mean"] == baseline[r["noc"]]["gold_mean"] for r in forecast)
    assert all(r["total_mean"] == baseline[r["noc"]]["total_mean"] for r in forecast)
    assert {"gold": int(scenarios[0]["gold_pool"]), "all": int(scenarios[0]["medal_pool"])} == metadata["medal_supply"]
    for summary in scenarios:
        case_nocs = by_scenario[summary["scenario"]]
        assert set(case_nocs) == set(by_noc)
        assert int(summary["gold_pool"]) == metadata["medal_supply"]["gold"]
        assert isclose(fsum(float(r["gold_mean"]) for r in case_nocs.values()), int(summary["gold_pool"]))
        assert isclose(fsum(float(r["total_mean"]) for r in case_nocs.values()), int(summary["medal_pool"]))
        assert case_nocs["USA"]["gold_mean"] == summary["usa_gold"]
        assert case_nocs["USA"]["total_mean"] == summary["usa_total"]
    roster_omissions = set(by_noc) - paris_nocs
    assert {noc for noc, r in by_scenario["paris_roster_only"].items() if float(r["total_mean"]) == 0} == roster_omissions
    assert not (roster_omissions & {r["noc"] for r in candidates})

    changes = {}
    for minimum in (5, 1, 0):
        eligible = [r for r in forecast if int(r["total_2024"]) >= minimum
                    and r["special_category"] == "0" and r["participated_2024"] == "1"]
        ranks = {"size": len(eligible)}
        for metric in ("gold", "total"):
            for direction in ("up", "down"):
                column = f"p_{metric}_{direction}"
                leaders = sorted(eligible, key=lambda r: (-float(r[column]), r["noc"]))[:3]
                ranks[column] = {r["noc"]: float(r[column]) for r in leaders}
        changes[f"paris_medals_at_least_{minimum}"] = ranks

    with (SOURCE / "summerOly_programs.csv").open(encoding="cp1252", newline="") as stream:
        reader = csv.DictReader(stream)
        assert "2028" not in reader.fieldnames
        paris_events = next(int(row["2024"]) for row in reader if row["Sport"] == "Total events")
    assert paris_events == metadata["medal_supply"]["gold"]
    reallocation = by_scenario["host_favoured_reallocation"]
    fixed_pool_adjustment = (
        int(scenarios[4]["medal_pool"]) - int(scenarios[0]["medal_pool"])
    ) * float(baseline["USA"]["total_mean"]) / int(scenarios[0]["medal_pool"])
    result = {
        "status": "passed",
        "forecast_sha256": sha256((results / "forecast_2028.csv").read_bytes()).hexdigest(),
        "official_paris_medal_winning_nocs": len(expected_paris),
        "official_paris_total_medals": sum(t for _, t in expected_paris.values()),
        "baseline": metadata,
        "lebanon_code_by_edition": {code: sorted(years) for code, years in lebanon_raw_codes.items()},
        "lebanon_historical_medals": sum(int(r["Total"]) for r in old_lebanon),
        "leaders": [r for r in forecast[:10]],
        "first_medal_candidates": {r["noc"]: float(r["p_first_medal"]) for r in sorted(
            candidates, key=lambda r: (-float(r["p_first_medal"]), r["noc"]))},
        "probability_at_least_one_first_medal": 1 - first_dist[0][1],
        "paris_roster_only_omits": sorted(roster_omissions),
        "changes_vs_paris": changes,
        "programme_summary": scenarios,
        "host_reallocation_decomposition": {
            "usa_pool_size_component": fixed_pool_adjustment,
            "usa_redistribution_component": float(reallocation["USA"]["delta_total"]) - fixed_pool_adjustment,
            "chn_gold_change": float(reallocation["CHN"]["delta_gold"]),
            "aus_gold_change": float(reallocation["AUS"]["delta_gold"]),
            "aus_total_change": float(reallocation["AUS"]["delta_total"]),
        },
    }
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("2028 forecast audit passed.")


if __name__ == "__main__":
    main()
