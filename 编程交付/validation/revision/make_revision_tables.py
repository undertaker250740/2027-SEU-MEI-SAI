"""Generate manuscript tables from the added validation outputs."""

import csv
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
TEX = HERE.parents[1] / "revision_tables"


def read(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    TEX.mkdir(exist_ok=True)
    content = "\n".join(" & ".join(row) + r" \\" for row in rows)
    (TEX / name).write_text(content + "\n\\bottomrule\n", encoding="ascii")


def percent(value, digits=1):
    return f"{float(value)*100:.{digits}f}" + r"\%"


def formatted(row, field, digits=2):
    return f"{float(row[field]):.{digits}f}"


def interval(row, lo, hi):
    return f"[{int(float(row[lo]))}, {int(float(row[hi]))}]"


def ablation_table():
    data = read("matched_ablation.csv")
    labels = {
        "calibrated_anchor": "Sport and national anchor",
        "fixed_global_weights": "Fixed global weights",
        "adaptive_no_grey": "Adaptive, no grey trend",
        "joint_model": "Adaptive, full",
    }
    rows = []
    for key, label in labels.items():
        results = {m: [r for r in data if r["model"] == key and r["medal"] == m] for m in ("gold", "total")}
        rows.append([label, *[f"{mean(float(r['crps']) for r in group):.4f}" for group in results.values()],
                     f"{mean(float(r['strong_crps']) for r in results['total']):.3f}",
                     f"{mean(float(r['mean_mae']) for r in results['total']):.4f}"])
    write("ablation_rows.tex", rows)


def coverage_table():
    data = read("strong_team_intervals.csv")
    rows = []
    for key, label in [("published", "Published"), ("uniform", "Uniform margin"),
                       ("width_scaled", "Width-scaled margin")]:
        row = [label]
        for medal in ("gold", "total"):
            records = [r for r in data if r["medal"] == medal and r["method"] == key]
            n = sum(int(r["n"]) for r in records)
            row.extend([percent(sum(int(r["covered"]) for r in records)/n),
                        f"{sum(float(r['interval_score_sum']) for r in records)/n:.2f}"])
        rows.append(row)
    write("coverage_rows.tex", rows)


def roster_table():
    data = {(r["roster"], r["programme"], r["noc"]): r for r in read("roster_programme_sensitivity.csv")}
    rows = []
    for roster, roster_label in [("historical", "Historical (208)"), ("paris_only", "Paris-only (206)")]:
        for programme, menu in [("paris_programme", "Paris"), ("host_reallocation", "Host reallocation")]:
            cells = []
            for noc in ("USA", "CHN", "AUS"):
                r = data[roster, programme, noc]
                cells.append(f"{formatted(r, 'total_mean')} {interval(r, 'total_low90', 'total_high90')}")
            rows.append([roster_label, menu, *cells])
    write("roster_rows.tex", rows)


def first_table():
    data = {r["scenario"]: r for r in read("first_incidence_sensitivity.csv")}
    rows = []
    for name, label in [("low_incidence", "Lower historical rate"), ("published", "Reference calibration"),
                        ("pooled_incidence", "Pooled historical rate"), ("high_incidence", "Upper historical rate")]:
        r = data[name]
        rows.append([label, formatted(r, "analytic_mean"), r["mode"], interval(r, "low90", "high90"),
                     percent(r["p_any"], 2)])
    write("first_rows.tex", rows)


if __name__ == "__main__":
    ablation_table()
    coverage_table()
    roster_table()
    first_table()
