"""Write fold-level component ablations and trace the forecast-time reliability gates."""

from collections import Counter

import numpy as np

from data import YEARS, save_table
from model import ORIGINS, count_metrics, expected_counts


def write_diagnostics(model, output, forecast_index):
    data = model.data
    validation, summary, individuals = [], [], []
    for index in (*ORIGINS, forecast_index):
        settings = model.select_settings(index)
        weights = model.select_mixture(index)
        _, _, one_edition, observed = model.athletes.evidence(index)
        _, passed, status = model.grey_evidence(index)
        rejected = Counter(status[data.eligible(index)].ravel())
        summary.append((YEARS[index], observed, one_edition, int(passed.sum()),
                        rejected["level_ratio_failed"], rejected["zero_or_missing"], rejected["short_history"],
                        rejected["internal_hindcast_failed"], rejected["unstable_forecast"], *weights))
        if index == forecast_index:
            continue
        individuals.extend(model.athletes.individual_validation(index))
        variants = [("project_model_only", (0., 0., 0.)), ("adaptive_before_first_calibration", weights),
                    ("adaptive_without_national", (0., weights[1], weights[2])),
                    ("adaptive_without_athletes", (weights[0], 0., weights[2])),
                    ("adaptive_without_grey", (weights[0], weights[1], 0.)),
                    ("fixed_all_experts", (0.30, 0.50, 0.25))]
        for name, mixture in variants:
            mean = expected_counts(*model.mix(index, settings, mixture))
            all_teams, strong = count_metrics(data, index, mean)
            validation.append((YEARS[index], name, *mixture, *all_teams, *strong))

    save_table(output / "adaptive_ablation.csv",
               ("year", "variant", "national_strength", "athlete_strength", "grey_strength",
                "gold_mae", "total_mae", "gold_mae_20plus", "total_mae_20plus"), validation)
    save_table(output / "adaptive_gates.csv",
               ("year", "recent_individual_athletes_considered", "one_edition_athletes", "grey_accepted_channels",
                "grey_level_ratio_failed", "grey_zero_or_missing", "grey_short_history", "grey_internal_hindcast_failed",
                "grey_unstable", "national_strength", "athlete_strength", "grey_strength"), summary)

    save_table(output / "athlete_validation.csv",
               ("year", "athlete_history", "medal_type", "returning_athletes", "observed_winners",
                "peer_brier", "posterior_brier"), individuals)

    settings = model.select_settings(forecast_index)
    _, supply, _, gates = model.components(forecast_index, settings, True)
    _, _, status = model.grey_evidence(forecast_index)
    labels = ("gold", "non_gold")
    rows = []
    for s, color in zip(*np.nonzero(supply)):
        for c in np.flatnonzero(data.eligible(forecast_index)):
            local_gates = (gates[0][s, c, 0], gates[1][s, c, color], gates[2][s, c, color])
            influence = weights * np.asarray(local_gates)
            fraction = np.concatenate(([1.0], influence)) / (1 + influence.sum())
            rows.append((data.codes[c], data.sports[s], labels[color], status[c, color], *local_gates, *fraction))
    save_table(output / "adaptive_local_weights_2028.csv",
               ("noc", "sport", "medal_type", "grey_gate_status", "national_gate", "athlete_gate", "grey_gate",
                "project_weight", "national_weight", "athlete_weight", "grey_weight"), rows)
    return {"expert_strengths": dict(zip(("national", "athlete", "grey"), weights)),
            "grey_accepted_channels": int(passed.sum()), "athletes_one_edition": one_edition,
            "athletes_considered": observed}
