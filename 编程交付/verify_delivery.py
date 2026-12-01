"""Reproduce the adaptive model and verify tables and rendered figures."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import fsum, isclose, isfinite
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


PROJECT = Path(__file__).resolve().parent.parent
PUBLISHED = PurePosixPath("output/adaptive_model")
STYLE = PurePosixPath(".agents/skills/mcm-paper-figures/assets/paper.mplstyle")
DATA = PurePosixPath("题目/2025_Problem_C_Data")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def equal_number(left, right):
    return isclose(float(left), float(right), rel_tol=1e-10, abs_tol=1e-10)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def unpack(archive, destination):
    with ZipFile(archive) as package:
        for entry in package.infolist():
            path = PurePosixPath(entry.filename)
            if entry.is_dir():
                continue
            check(not path.is_absolute() and ".." not in path.parts and "\\" not in entry.filename
                  and ":" not in entry.filename, f"Unsafe archive path: {path}")
            if (path == STYLE or path.is_relative_to(PUBLISHED) or path.is_relative_to(DATA)
                    or path.parts[0] in {"模型", "2025_Problem_C_Data"}):
                target = destination.joinpath(*path.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with package.open(entry) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)


def model_data(root):
    legacy = root / "2025_Problem_C_Data"
    return legacy if legacy.is_dir() else root.joinpath(*DATA.parts)


def verify_tables(published, reproduced):
    files = sorted(published.glob("*.csv"))
    check(files and {p.name for p in files} == {p.name for p in reproduced.glob("*.csv")}, "CSV inventory differs")
    exact = 0
    for expected in files:
        actual = reproduced / expected.name
        if expected.read_bytes() == actual.read_bytes():
            exact += 1
            continue
        columns, original = read_csv(expected)
        other_columns, rerun = read_csv(actual)
        check(columns == other_columns and len(original) == len(rerun), f"CSV structure differs: {expected.name}")
        for index, (left, right) in enumerate(zip(original, rerun), 2):
            for column in columns:
                if left[column] == right[column]:
                    continue
                try:
                    same = equal_number(left[column], right[column])
                except (ValueError, TypeError):
                    same = False
                check(same, f"{expected.name}:{index} {column}: {left[column]} != {right[column]}")
    return len(files), exact


def verify_outputs(folder, metadata):
    _, forecast = read_csv(folder / "forecast_2028.csv")
    by_noc = {row["noc"]: row for row in forecast}
    check(len(by_noc) == len(forecast) == metadata["candidate_delegations"], "Delegation count or NOC uniqueness failed")
    check([int(row["rank_by_expected_gold"]) for row in forecast] == list(range(1, len(forecast) + 1)), "Ranks are not consecutive")
    supply = metadata["medal_supply"]
    for column, key in (("gold_mean", "gold"), ("total_mean", "all")):
        check(equal_number(fsum(float(row[column]) for row in forecast), supply[key]), f"{column} does not match the medal pool")
    for row in forecast:
        for suffix in ("mean", "p05", "p95"):
            gold, total = float(row[f"gold_{suffix}"]), float(row[f"total_{suffix}"])
            check(isfinite(total) and 0 <= gold <= total, f"Inconsistent medal counts: {row['noc']} {suffix}")
        for medal in ("gold", "total"):
            check(int(row[f"{medal}_p05"]) <= int(row[f"{medal}_p95"]), f"Inverted interval: {row['noc']}")
            up, down = float(row[f"p_{medal}_up"]), float(row[f"p_{medal}_down"])
            check(0 <= up <= 1 and 0 <= down <= 1 and up + down <= 1 + 1e-10,
                  f"Invalid change probabilities: {row['noc']}")
    candidates = [row for row in forecast if row["first_medal_candidate"] == "1"]
    p_first = [float(row["p_first_medal"]) for row in candidates]
    check(len(candidates) == metadata["first_medal_candidates"] and all(0 <= p <= 1 for p in p_first), "First-medal candidate mismatch")
    check(equal_number(fsum(p_first), metadata["first_medal_expected_analytic"]), "Analytic first-medal expectation differs")

    _, distribution = read_csv(folder / "first_medal_count_2028.csv")
    counts = [int(row["first_medal_delegations"]) for row in distribution]
    probabilities = [float(row["probability"]) for row in distribution]
    check(counts == list(range(len(candidates) + 1)), "First-medal distribution has missing or duplicate counts")
    simulations = metadata["simulations"]
    frequencies = [round(p * simulations) for p in probabilities]
    check(all(0 <= freq <= simulations and equal_number(p, freq / simulations)
              for p, freq in zip(probabilities, frequencies)) and sum(frequencies) == simulations,
          "First-medal probabilities are inconsistent with the simulation count")
    expectation = fsum(k * p for k, p in zip(counts, probabilities))
    check(equal_number(expectation, metadata["first_medal_expected_simulated"]), "Simulated first-medal expectation differs")
    mode = max(counts, key=probabilities.__getitem__)
    check(mode == metadata["first_medal_mode"] and equal_number(probabilities[mode], metadata["first_medal_mode_probability"]),
          "First-medal mode differs")
    intervals = []
    for percentile in (5, 95):
        running = 0
        for count, frequency in zip(counts, frequencies):
            running += frequency
            if running * 100 >= percentile * simulations:
                intervals.append(count)
                break
    check(intervals == metadata["first_medal_interval_90"], "First-medal interval differs")

    _, sport_rows = read_csv(folder / "sport_contributions_2028.csv")
    sports_by_noc = defaultdict(list)
    for row in sport_rows:
        check(row["noc"] in by_noc, f"Unexpected NOC in sport results: {row['noc']}")
        sports_by_noc[row["noc"]].append(row)
    for noc, forecast_row in by_noc.items():
        for sport_column, forecast_column in (("expected_gold", "gold_mean"), ("expected_total", "total_mean")):
            observed = fsum(float(row[sport_column]) for row in sports_by_noc[noc])
            check(equal_number(observed, forecast_row[forecast_column]), f"Sport contributions do not match {noc} {forecast_column}")
    return forecast


def verify_figures(published, reproduced, preview):
    renderer = shutil.which("pdftoppm")
    check(renderer is not None, "pdftoppm must be on PATH to verify rendered figures")
    files = sorted((published / "figures").glob("*.pdf"))
    check(files and {p.name for p in files} == {p.name for p in (reproduced / "figures").glob("*.pdf")},
          "PDF figure inventory differs")
    for published_pdf in files:
        for source, label in ((published_pdf, "published"), (reproduced / "figures" / published_pdf.name, "rerun")):
            subprocess.run([renderer, "-singlefile", "-r", "120", "-png", str(source), str(preview / label)],
                           check=True)
        check((preview / "published.png").read_bytes() == (preview / "rerun.png").read_bytes(),
              f"Rendered figure differs: {published_pdf.name}")
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Verify the specified archive instead of the extracted project.")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="adaptive-reproduction-", dir=PROJECT / "编程交付") as temporary:
        scratch = Path(temporary)
        root = PROJECT
        provenance = {}
        if args.archive:
            root = scratch / "archive"
            unpack(args.archive, root)
            provenance["archive_sha256"] = sha256(args.archive.read_bytes()).hexdigest()
        published = root.joinpath(*PUBLISHED.parts)
        actual = scratch / "reproduced"
        metadata = json.loads((published / "run_metadata.json").read_text(encoding="utf-8"))
        env = {**os.environ, "MPLCONFIGDIR": str(scratch / "mpl_config")}
        for script, options in (("run_model.py", ["--adaptive", "--seed", str(metadata["seed"]),
                                                   "--simulations", str(metadata["simulations"]), "--output", str(actual)]),
                                ("plot_results.py", ["--results", str(actual)])):
            subprocess.run([sys.executable, "-B", str(root / "模型" / script), *options], cwd=root, env=env, check=True)
        check(metadata == json.loads((actual / "run_metadata.json").read_text(encoding="utf-8")), "Run metadata differs")
        csv_count, csv_exact = verify_tables(published, actual)
        forecasts = verify_outputs(actual, metadata)
        pdf_count = verify_figures(published, actual, scratch)
        print(json.dumps({**provenance, "numerical_csv_matches": csv_count, "byte_identical_csv": csv_exact,
                          "pixel_identical_figures": pdf_count, "delegations": len(forecasts), "seed": metadata["seed"],
                          "simulations": metadata["simulations"], "medal_supply": metadata["medal_supply"],
                          "first_medal_mode": metadata["first_medal_mode"],
                          "first_medal_mode_probability": metadata["first_medal_mode_probability"],
                          "first_medal_interval_90": metadata["first_medal_interval_90"]}, indent=2))


if __name__ == "__main__":
    main()
