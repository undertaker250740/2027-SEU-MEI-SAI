"""Reliability-weighted athlete, delegation, and grey-trend evidence."""

from functools import cache
from itertools import product

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from athlete_evidence import AthleteEvidence
from model import ORIGINS, ShareModel, count_metrics, expected_counts, normalize


MIXTURES = tuple(product((0.10, 0.30, 0.60), (0.0, 0.50, 1.50), (0.0, 0.25, 0.75)))
INITIAL_MIX = (0.30, 0.50, 0.25)


def gm_step(values):
    accumulated = np.cumsum(values)
    background = 0.5 * (accumulated[1:] + accumulated[:-1])
    design = np.column_stack((-background, np.ones(len(background))))
    development, forcing = np.linalg.lstsq(design, values[1:], rcond=None)[0]
    if abs(development) < 1e-8:
        return float(forcing)
    return float((forcing - development * values[0]) * np.exp(-development * (len(values) - 1))
                 * (-np.expm1(-development) / development))


def grey_forecast(sequence):
    """Reject missing, incompatible, or poorly hindcast GM(1,1) sequences."""
    values = np.asarray(sequence, dtype=float)
    if len(values) < 4:
        return None, "short_history"
    if not np.isfinite(values).all() or (values <= 0).any():
        return None, "zero_or_missing"
    limit = 2 / (len(values) + 1)
    if (np.abs(np.diff(np.log(values))) >= limit).any():
        return None, "level_ratio_failed"
    forecast = gm_step(values)
    if not np.isfinite(forecast) or forecast <= 0 or abs(np.log(forecast / values[-1])) > limit:
        return None, "unstable_forecast"
    if len(values) >= 5:
        trial = gm_step(values[:-1])
        if not np.isfinite(trial) or abs(trial - values[-1]) > abs(values[-2] - values[-1]) + 1e-10:
            return None, "internal_hindcast_failed"
    return forecast, "accepted"


class AdaptiveShareModel(ShareModel):
    def __init__(self, data, source):
        super().__init__(data)
        self.original = ShareModel(data)
        self.athletes = AthleteEvidence(data, source)

    @cache
    def select_settings(self, index):
        return self.original.select_settings(index)

    @cache
    def national_features(self, index):
        data = self.data
        past = slice(max(0, index - 3), index)
        recent = data.official[past]
        team_size = data.people[past].mean(axis=0)
        programmes = (data.entries[past].sum(axis=0) > 0).sum(axis=0)
        sport_counts = data.medals[past].sum(axis=(0, 3))
        diversity = 1 - np.square(normalize(sport_counts, 0)).sum(axis=0)
        efficiency = recent.sum(axis=(0, 2)) / np.maximum(1, data.people[past].sum(axis=0))
        trend = np.log1p(recent[-1]) - np.log1p(recent[0])
        return np.column_stack((np.log1p(team_size), np.log1p(programmes), np.log1p(recent.mean(axis=0)),
                                np.log1p(recent[-1]), trend, diversity, efficiency))

    @cache
    def national_strength(self, index):
        data = self.data
        earlier = range(1, index)
        masks = [data.eligible(y) for y in earlier]
        features = np.concatenate([self.national_features(y)[m] for y, m in zip(earlier, masks)])
        outcomes = np.concatenate([data.official[y, m] for y, m in zip(earlier, masks)])
        weights = np.concatenate([np.full(m.sum(), 0.85 ** (index - y - 1)) for y, m in zip(earlier, masks)])
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=6.0))
        ridge.fit(features, np.log1p(outcomes), ridge__sample_weight=weights)
        strength = np.maximum(0.02, np.expm1(ridge.predict(self.national_features(index))))
        return normalize(strength * data.eligible(index)[:, None], 0)

    @cache
    def grey_evidence(self, index):
        data = self.data
        data_shares = normalize(data.official[max(0, index - 5):index], 1)
        prediction = self.national_strength(index).copy()
        status = np.full(prediction.shape, "outside_roster", dtype="<U25")
        passed = np.zeros_like(prediction, dtype=bool)
        for c in np.flatnonzero(data.eligible(index)):
            for color in range(2):
                result, reason = grey_forecast(data_shares[:, c, color])
                status[c, color] = reason
                if result is not None:
                    prediction[c, color] = result
                    passed[c, color] = True
        return normalize(prediction, 0), passed, status

    @cache
    def components(self, index, settings, host):
        home = self.home_weights(index, settings) if host else (1., 1.)
        local, supply = self._project_shares(index, settings, home)
        athlete_ratio, athlete_gate, _, _ = self.athletes.evidence(index)
        strength = self.national_strength(index)
        grey, grey_gate, _ = self.grey_evidence(index)
        recent = self.data.entries[max(0, index - 3):index]
        eligible = self.data.eligible(index)
        exposure = np.sqrt(recent.sum(axis=0)) * eligible[None, :]
        exposure = normalize(exposure, 0)
        host_adjustment = np.ones_like(strength)
        host_adjustment[self.data.hosts[index]] = home
        effective_history = (recent > 0).sum(axis=0)
        national_gate = np.where(exposure > 0, 1 + (3 - effective_history) / 3, 0)[:, :, None]
        national = normalize(exposure[:, :, None] * (strength * host_adjustment)[None, :, :], 1)
        projected_grey = normalize(exposure[:, :, None] * (grey * host_adjustment)[None, :, :], 1)
        # Compare with peer expectations because the project estimate already
        # includes both participation and historical medal volume.
        athlete_share = normalize(local * athlete_ratio, 1)
        gates = (national_gate, athlete_gate, grey_gate[None, :, :] * (exposure[:, :, None] > 0))
        return local, supply, (national, athlete_share, projected_grey), gates

    def mix(self, index, settings, mixture, host=True):
        local, supply, experts, gates = self.components(index, settings, host)
        numerator = local.copy()
        denominator = np.ones_like(local)
        for expert, gate, strength in zip(experts, gates, mixture):
            weight = gate * strength
            numerator += weight * expert
            denominator += weight
        return normalize(numerator / denominator, 1), supply

    @cache
    def mixture_loss(self, index, mixture):
        settings = self.select_settings(index)
        prediction = expected_counts(*self.mix(index, settings, mixture))
        all_teams, strong = count_metrics(self.data, index, prediction)
        return all_teams.sum() + 0.15 * strong.sum()

    @cache
    def select_mixture(self, index):
        earlier = [j for j in ORIGINS if j < index]
        if not earlier:
            return INITIAL_MIX
        return min(MIXTURES, key=lambda mixture: np.mean([self.mixture_loss(j, mixture) for j in earlier]))

    def shares(self, index, settings, first_factor=1., host=True):
        probability, supply = self.mix(index, settings, self.select_mixture(index), host)
        if first_factor != 1:
            weights = np.where(self.data.first_candidates(index), first_factor, 1.)
            probability = normalize(probability * weights[None, :, None], 1)
        return probability, supply
