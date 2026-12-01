"""Load the five COMAP tables and align the official result and athlete records."""

import csv
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np


YEARS = tuple(range(1992, 2029, 4))
MEDALS = {"Gold", "Silver", "Bronze"}
SPECIAL_TEAMS = {"AIN", "EOR", "ROT", "IOA", "IOP", "OAR", "ROC", "EUN", "ZZX"}
ALIASES = {
    "British West Indies": "WIF", "Ceylon": "SRI", "Czech Republic": "CZE",
    "Egypt": "EGY", "FR Yugoslavia": "SCG", "Formosa": "TPE", "Hong Kong": "HKG",
    "Independent Olympic Athletes": "IOA", "Independent Olympic Participants": "IOA",
    "Iran": "IRI", "Ivory Coast": "CIV", "Mixed team": "ZZX", "Moldova": "MDA",
    "North Korea": "PRK", "ROC": "ROC", "Refugee Olympic Team": "EOR",
    "Russian Empire": "RU1", "South Korea": "KOR", "Taiwan": "TPE", "Turkey": "TUR",
    "United Team of Germany": "EUA", "Virgin Islands": "ISV",
}


def read_rows(path, encoding="utf-8-sig"):
    with path.open(encoding=encoding, newline="") as source:
        yield from csv.DictReader(source)


def save_table(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(columns)
        writer.writerows(rows)


def canonical_noc(code):
    # The dataset switches Lebanon from LIB to LBN in 2020.
    return "LBN" if code == "LIB" else code


def name_key(value):
    return "".join(c for c in unicodedata.normalize("NFKD", value).casefold() if c.isalnum())


def sport_group(label):
    if label in {"Artistic Swimming", "Synchronized Swimming", "Diving", "Marathon Swimming",
                 "Swimming", "Water Polo"}:
        return "Aquatics"
    if label.startswith("Cycling"):
        return "Cycling"
    if label.startswith("Canoe"):
        return "Canoeing"
    if label.startswith("Equestrian"):
        return "Equestrian"
    if label == "3x3 Basketball":
        return "Basketball"
    if label == "Beach Volleyball":
        return "Volleyball"
    if "Gymnastics" in label or label == "Trampolining":
        return "Gymnastics"
    if "Baseball" in label or "Softball" in label:
        return "Baseball/Softball"
    return {"Hockey": "Field hockey", "Roller Sports": "Skateboarding",
            "Rugby Sevens": "Rugby"}.get(label, label)


@dataclass
class OlympicData:
    codes: list
    names: list
    sports: list
    hosts: list
    entries: np.ndarray
    people: np.ndarray
    medals: np.ndarray
    official: np.ndarray
    first_year: np.ndarray
    events: np.ndarray

    def eligible(self, index):
        eligible = self.people[max(0, index - 3):index].sum(axis=0) > 0
        if YEARS[index] == 2028:
            # ROC is a historical entry label. AIN and EOR remain scenario categories.
            eligible &= ~np.isin(self.codes, ["ROC", "OAR", "IOA", "IOP", "ROT", "EUN", "ZZX"])
        eligible[self.hosts[index]] = True
        return eligible

    def first_candidates(self, index):
        special = np.isin(self.codes, list(SPECIAL_TEAMS))
        return self.eligible(index) & (self.first_year >= YEARS[index]) & ~special


def load_data(root: Path) -> OlympicData:
    programmes = list(read_rows(root / "summerOly_programs.csv", encoding="cp1252"))
    programme_totals = next(r for r in programmes if r["Sport"] == "Total events")
    programmes = [r for r in programmes if r["Sport"] and not r["Sport"].startswith("Total")]
    sports = sorted({sport_group(r["Sport"]) for r in programmes})
    sport_index = {sport: i for i, sport in enumerate(sports)}
    year_index = {year: i for i, year in enumerate(YEARS)}

    names = defaultdict(set)
    label_counts = defaultdict(Counter)
    people, entries, awards = set(), set(), set()
    for row in read_rows(root / "summerOly_athletes.csv"):
        year = int(row["Year"])
        code, team = canonical_noc(row["NOC"]), row["Team"]
        names[year, name_key(team)].add(code)
        if year not in year_index:
            continue
        label_counts[code][year, team] += 1
        i = year_index[year]
        athlete = (row["Name"], row["Sex"])
        people.add((i, code, athlete))
        disciplines = row["Sport"].split(", ")
        for discipline in disciplines:
            sport = sport_index[sport_group(discipline)]
            entries.add((i, sport, code, athlete))
        if row["Medal"] in MEDALS and len(disciplines) == 1:
            awards.add((i, sport, code, disciplines[0], row["Event"], row["Medal"]))

    aliases = {name_key(k): v for k, v in ALIASES.items()}
    official_rows = []
    for row in read_rows(root / "summerOly_medal_counts.csv"):
        year, label = int(row["Year"]), row["NOC"]
        key = name_key(label)
        matches = names[year, key]
        if len(matches) == 1:
            code = next(iter(matches))
        elif key in aliases:
            code = aliases[key]
        else:
            raise ValueError(f"Unmapped official medal table entry: {year} {label}")
        gold, total = int(row["Gold"]), int(row["Total"])
        if min(gold, total) < 0 or gold > total:
            raise ValueError(f"Invalid official medal count: {year} {label}")
        official_rows.append((year, code, gold, total - gold))

    codes = sorted(set(label_counts) | {r[1] for r in official_rows})
    code_index = {code: i for i, code in enumerate(codes)}
    display_names = []
    for code in codes:
        labels = label_counts[code]
        if labels:
            recent_year = max(year for year, _ in labels)
            recent_labels = Counter({label: count for (year, label), count in labels.items()
                                     if year == recent_year and not label.rsplit("-", 1)[-1].isdigit()})
            display_names.append(recent_labels.most_common(1)[0][0] if recent_labels else code)
        else:
            display_names.append(code)

    shape = (len(YEARS), len(sports), len(codes))
    person_counts = np.zeros((len(YEARS), len(codes)))
    entry_counts = np.zeros(shape)
    medal_counts = np.zeros((*shape, 2))
    official = np.zeros((len(YEARS), len(codes), 2))
    first_year = np.full(len(codes), 9999)
    for y, code, _ in people:
        person_counts[y, code_index[code]] += 1
    for y, sport, code, _ in entries:
        entry_counts[y, sport, code_index[code]] += 1
    for y, sport, code, _, _, medal in awards:
        medal_counts[y, sport, code_index[code], int(medal != "Gold")] += 1
    for year, code, gold, other in official_rows:
        i = code_index[code]
        if gold + other > 0:
            first_year[i] = min(first_year[i], year)
        if year in year_index:
            official[year_index[year], i] += (gold, other)

    # Historical entities generally retain their own codes. Serbia is marked as a
    # prior winner, although its historical counts are not merged into its forecasts.
    if "SRB" in code_index and "SCG" in code_index:
        i = code_index["SRB"]
        first_year[i] = min(first_year[i], first_year[code_index["SCG"]])

    events = np.zeros((len(YEARS), len(sports)), dtype=int)
    for row in programmes:
        s = sport_index[sport_group(row["Sport"])]
        for y, year in enumerate(YEARS[:-1]):
            value = row.get(str(year), "").strip()
            if value.isdecimal():
                events[y, s] += int(value)
    for y, year in enumerate(YEARS[:-1]):
        if events[y].sum() != int(programme_totals[str(year)]):
            raise ValueError(f"Programme counts do not reconcile to the official total in {year}")

    host_nocs = {"Spain": "ESP", "United States": "USA", "Australia": "AUS",
                 "Greece": "GRE", "China": "CHN", "United Kingdom": "GBR", "Brazil": "BRA",
                 "Japan": "JPN", "France": "FRA"}
    hosts = {}
    for row in read_rows(root / "summerOly_hosts.csv"):
        year = int(row["Year"])
        if year in year_index:
            country = row["Host"].rsplit(",", 1)[-1].split("(")[0].strip()
            hosts[year] = code_index[host_nocs[country]]
    if official[year_index[2024]].sum() != 1039:
        raise ValueError("Paris medal counts do not reconcile to the official data")

    return OlympicData(codes, display_names, sports, [hosts[y] for y in YEARS],
                       entry_counts, person_counts, medal_counts, official, first_year, events)
