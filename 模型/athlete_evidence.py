"""Condition athlete-based medal scores on observed history and likely return."""

from functools import cache
import re

import numpy as np

from data import YEARS, canonical_noc, name_key, read_rows, sport_group


TEAM_SPORTS = {
    "3x3 Basketball", "Artistic Swimming", "Baseball", "Baseball/Softball", "Basketball",
    "Beach Volleyball", "Field hockey", "Football", "Handball", "Hockey", "Rugby",
    "Rugby Sevens", "Softball", "Synchronized Swimming", "Volleyball", "Water Polo",
}
TEAM_EVENT = re.compile(
    r"\b(team|relay|doubles?|duet|pair|coxless|coxed|fours?|eights?|madison|quadruple)\b|synchron",
    re.IGNORECASE,
)


class AthleteEvidence:
    def __init__(self, data, source):
        self.data = data
        self.sport_index = {name: i for i, name in enumerate(data.sports)}
        self.noc_index = {name: i for i, name in enumerate(data.codes)}
        year_index = {year: i for i, year in enumerate(YEARS[:-1])}
        athletes, entries, outcomes, awards = {}, set(), set(), set()
        for row in read_rows(source / "summerOly_athletes.csv"):
            year = int(row["Year"])
            if year not in year_index:
                continue
            label, event = row["Sport"], row["Event"]
            if ", " in label or label in TEAM_SPORTS or TEAM_EVENT.search(event):
                continue
            # Exclude multi-athlete canoe boats whose records use craft codes.
            if label.startswith("Canoe") and re.search(r"\b[CK][24]\b", event, re.IGNORECASE):
                continue
            if label.startswith("Sailing") and not re.search(r"one person|ILCA|Laser|Finn|Windsurf", event, re.IGNORECASE):
                continue
            s, c, sex = self.sport_index[sport_group(label)], self.noc_index[canonical_noc(row["NOC"])], int(row["Sex"] == "F")
            key = (c, s, sex, name_key(row["Name"]))
            a = athletes.setdefault(key, len(athletes))
            y = year_index[year]
            entries.add((y, a))
            medal = row["Medal"]
            if medal in ("Gold", "Silver", "Bronze"):
                color = int(medal != "Gold")
                outcomes.add((y, a, color))
                awards.add((y, s, c, label, event, medal, color))

        self.active = np.zeros((len(year_index), len(athletes)), dtype=bool)
        self.wins = np.zeros((*self.active.shape, 2), dtype=bool)
        self.medal_slots = np.zeros((len(year_index), len(data.sports), 2))
        self.codes, self.sports, self.sexes = np.asarray([key[:3] for key in athletes]).T
        self.group = self.sports * 2 + self.sexes
        for y, a in entries:
            self.active[y, a] = True
        for y, a, color in outcomes:
            self.wins[y, a, color] = True
        for y, s, _, _, _, _, color in awards:
            self.medal_slots[y, s, color] += 1

    @cache
    def conditional_probabilities(self, index):
        data = self.data
        start = max(0, index - 4)
        active = self.active[start:index]
        history = active.sum(axis=0)
        recent = active[-1] & data.eligible(index)[self.codes]
        n_groups = len(data.sports) * 2
        trials_by_peer = np.bincount(self.group, weights=history, minlength=n_groups)
        posterior, peer_reference = [], []
        for color in range(2):
            awards = self.wins[start:index, :, color].sum(axis=0)
            peer_wins = np.bincount(self.group, weights=awards, minlength=n_groups)
            population_rate = (awards.sum() + 0.5) / (history.sum() + 1)
            prior = (peer_wins + 24 * population_rate) / (trials_by_peer + 24)
            peer = prior[self.group[recent]]
            posterior.append((awards[recent] + 4 * peer) / (history[recent] + 4))
            peer_reference.append(peer)
        return history, recent, np.column_stack(posterior), np.column_stack(peer_reference)

    @cache
    def evidence(self, index):
        data = self.data
        start = max(0, index - 4)
        history, recent, posterior, peer = self.conditional_probabilities(index)
        n_groups = len(data.sports) * 2
        shape = (len(data.sports), len(data.codes))

        # Returning probabilities are estimated by group and previous experience.
        trials, successes = np.zeros(2 * n_groups), np.zeros(2 * n_groups)
        for y in range(start, index - 1):
            returning = self.active[y]
            repeat = self.active[start:y + 1].sum(axis=0) >= 2
            groups = 2 * self.group[returning] + repeat[returning]
            trials += np.bincount(groups, minlength=2 * n_groups)
            successes += np.bincount(groups, weights=self.active[y + 1, returning], minlength=2 * n_groups)
        overall = (successes.sum() + 2) / (trials.sum() + 5)
        chance_return = (successes + 16 * overall) / (trials + 16)
        predicted_return = chance_return[2 * self.group[recent] + (history[recent] >= 2)]

        mass, reference = np.zeros((*shape, 2)), np.zeros((*shape, 2))
        location = (self.sports[recent], self.codes[recent])
        np.add.at(mass, location, posterior * predicted_return[:, None])
        np.add.at(reference, location, peer * predicted_return[:, None])
        ratio = np.clip((mass + 0.20) / (reference + 0.20), 0.50, 2.0)

        credit = history[recent] / (history[recent] + 3)
        credit *= np.where(history[recent] == 1, 0.40, 1.0)
        score, exposure = np.zeros(shape), np.zeros(shape)
        np.add.at(score, location, credit * predicted_return)
        np.add.at(exposure, location, predicted_return)
        gate = np.divide(score, exposure, out=np.zeros_like(score), where=exposure > 0)
        latest = slice(max(0, index - 3), index)
        individual = self.medal_slots[latest].sum(axis=0)
        all_awards = data.medals[latest].sum(axis=(0, 2))
        individual_fraction = np.clip(np.divide(individual, all_awards, out=np.zeros_like(individual),
                                                where=all_awards > 0), 0, 1)
        trust = gate[:, :, None] * individual_fraction[:, None, :]
        return ratio, trust, int(np.count_nonzero(recent & (history == 1))), int(recent.sum())

    def individual_validation(self, index):
        history, recent, posterior, peer = self.conditional_probabilities(index)
        returned = self.active[index, recent]
        actual = self.wins[index, recent]
        rows = []
        for name, group in (("one_edition", history[recent] == 1), ("multiple_editions", history[recent] >= 2)):
            mask = returned & group
            for color, label in enumerate(("gold", "non_gold")):
                brier_prior = np.mean((peer[mask, color] - actual[mask, color]) ** 2)
                brier_posterior = np.mean((posterior[mask, color] - actual[mask, color]) ** 2)
                rows.append((YEARS[index], name, label, mask.sum(), actual[mask, color].sum(), brier_prior, brier_posterior))
        return rows
