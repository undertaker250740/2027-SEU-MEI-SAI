"""Forecast shares and allocate a fixed medal pool within each sport."""

from functools import cache
from itertools import product

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.ensemble import RandomForestRegressor


ORIGINS = tuple(range(3, 9))  # 2004 through 2024, in chronological order
INITIAL_SETTINGS = (0.50, 0.01, 0.50)
SETTINGS = tuple(product((0.25, 0.50, 0.75, 1.0), (0.002, 0.01, 0.05), (0.0, 0.50, 1.0)))
DISPERSIONS = (50.0, 150.0, 500.0, np.inf)


def normalize(values, axis):
    total = values.sum(axis=axis, keepdims=True)
    return np.divide(values, total, out=np.zeros_like(values), where=total > 0)


def gold_total(values):
    return np.stack((values[..., 0], values.sum(axis=-1)), axis=-1)


def expected_counts(probability, supply):
    return (supply[:, None, :] * probability).sum(axis=0)


def count_metrics(data, index, forecast):
    truth = gold_total(data.official[index])
    absolute = np.abs(gold_total(forecast) - truth)
    participants = (data.people[index] > 0) | data.eligible(index) | (truth[:, 1] > 0)
    high_medal = truth[:, 1] >= 20
    return absolute[participants].mean(axis=0), absolute[high_medal].mean(axis=0)


def first_probabilities(probability, supply, mask, concentration):
    """Compute first-medal probabilities by summing log zero-count probabilities."""
    log_zero = np.zeros(mask.sum())
    for sport, color in zip(*np.nonzero(supply)):
        count = supply[sport, color]
        chance = probability[sport, mask, color]
        if np.isinf(concentration):
            log_zero += count * np.log1p(-chance)
        else:
            adjustment = concentration / (concentration + np.arange(count))
            log_zero += np.log1p(-adjustment[:, None] * chance).sum(axis=0)
    return -np.expm1(log_zero)


def simulate(probability, supply, concentration, repetitions, seed):
    """Return the number of gold and non-gold awards by draw and delegation."""
    rng = np.random.default_rng(seed)
    simulations = np.zeros((repetitions, probability.shape[1], 2), dtype=np.int32)
    for sport, color in zip(*np.nonzero(supply)):
        count = supply[sport, color]
        share = probability[sport, :, color]
        if np.isinf(concentration):
            draw = rng.multinomial(count, share, size=repetitions)
        else:
            # Gamma-normalization preserves exact zero probabilities for ineligible teams.
            gamma = rng.gamma(concentration * share, size=(repetitions, len(share)))
            draw = rng.multinomial(count, normalize(gamma, 1))
        simulations[:, :, color] += draw
    if not np.all(simulations.sum(axis=1) == supply.sum(axis=0)):
        raise RuntimeError("A simulation violated the fixed medal supply")
    return simulations


class ShareModel:
    def __init__(self, data):
        self.data = data

    def medal_supply(self, index, decay, events):
        history = np.arange(max(0, index - 3), index)
        weights = decay ** np.arange(len(history) - 1, -1, -1, dtype=float)
        exposure = weights @ self.data.events[history]
        observed = np.einsum("y,ysc->sc", weights, self.data.medals[history, :, :, 1]).sum(axis=1)
        other_rate = np.divide(observed, exposure, out=np.zeros_like(exposure), where=exposure > 0)
        return np.column_stack((events, np.rint(events * np.maximum(2, other_rate)).astype(int)))

    @cache
    def _raw_shares(self, index, decay, smoothing):
        data = self.data
        eligible = data.eligible(index)
        history = np.arange(max(0, index - 3), index)
        weights = decay ** np.arange(len(history) - 1, -1, -1, dtype=float)
        medal_records = np.einsum("y,yscm->scm", weights, data.medals[history])
        exposure = np.einsum("y,ysc->sc", weights, data.entries[history]) / weights.sum()
        prior = normalize(np.sqrt(exposure) * eligible[None, :], 1)
        sport_eligible = (exposure > 0) & eligible[None, :]
        sport_medals = medal_records * sport_eligible[:, :, None]
        local = (1 - smoothing) * normalize(sport_medals, 1) + smoothing * prior[:, :, None]

        official_history = np.einsum("y,ycm->cm", weights, data.official[history])
        participation = np.einsum("y,yc->c", weights, data.people[history])
        national = 0.99 * normalize(official_history, 0) + 0.01 * normalize(np.sqrt(participation)[:, None], 0)
        national = normalize(national * eligible[:, None], 0)
        local = np.where(local.sum(axis=1, keepdims=True) > 0, local, national[None, :, :])

        supply = self.medal_supply(index, decay, data.events[index - 1])
        return local, national, supply

    @cache
    def _project_shares(self, index, settings, home_weights):
        decay, smoothing, anchor = settings
        local, national, supply = self._raw_shares(index, decay, smoothing)
        adjustment = np.ones((len(self.data.codes), 2))
        adjustment[self.data.hosts[index]] = home_weights
        probability = normalize(local * adjustment[None, :, :], 1)
        if anchor:
            target = normalize(national * adjustment, 0)
            implied = normalize(expected_counts(probability, supply), 0)
            ratio = np.clip((target + 1e-4) / (implied + 1e-4), 0.25, 4.0)
            probability = normalize(probability * ratio[None, :, :] ** anchor, 1)
        return probability, supply

    @cache
    def home_weights(self, index, settings):
        past_uplift = []
        for old in range(2, index):
            share, supply = self._project_shares(old, settings, (1.0, 1.0))
            host = self.data.hosts[old]
            past_uplift.append(self.data.official[old, host] - expected_counts(share, supply)[host])
        if not past_uplift:
            return (1.0, 1.0)
        increment = np.median(past_uplift, axis=0) * len(past_uplift) / (len(past_uplift) + 2)
        share, supply = self._project_shares(index, settings, (1.0, 1.0))
        base = expected_counts(share, supply)[self.data.hosts[index]]
        pool = supply.sum(axis=0)
        p = np.clip(base / pool, 0.001, 0.99)
        q = np.clip((base + increment) / pool, 0.001, 0.99)
        return tuple((q / (1 - q)) / (p / (1 - p)))

    def shares(self, index, settings, first_factor=1.0, host=True):
        home = self.home_weights(index, settings) if host else (1.0, 1.0)
        probability, supply = self._project_shares(index, settings, home)
        if first_factor != 1:
            weights = np.where(self.data.first_candidates(index), first_factor, 1.0)
            probability = normalize(probability * weights[None, :, None], 1)
        return probability, supply

    @cache
    def point_loss(self, index, settings):
        prediction = expected_counts(*self.shares(index, settings))
        all_teams, high_medal = count_metrics(self.data, index, prediction)
        return all_teams.sum() + 0.15 * high_medal.sum()

    def select_settings(self, index):
        earlier = [j for j in ORIGINS if j < index]
        if not earlier:
            return INITIAL_SETTINGS
        return min(SETTINGS, key=lambda setting: np.mean([self.point_loss(j, setting) for j in earlier]))

    def calibrate_first(self, earlier, settings_by_edition, concentration_by_edition):
        if not earlier:
            return 1.0

        def loss(log_factor):
            score = 0.25 * log_factor ** 2
            for j in earlier:
                mask = self.data.first_candidates(j)
                truth = self.data.official[j, mask].sum(axis=1) > 0
                share, supply = self.shares(j, settings_by_edition[j], np.exp(log_factor))
                p = np.clip(first_probabilities(share, supply, mask, concentration_by_edition[j]), 1e-8, 1 - 1e-8)
                score -= np.log(p[truth]).sum() + np.log1p(-p[~truth]).sum()
            return score

        optimum = minimize_scalar(loss, bounds=(-2, 6), method="bounded")
        if not optimum.success:
            raise RuntimeError("First-medal calibration did not converge")
        return float(np.exp(optimum.x))

    def forest_forecast(self, index):
        data = self.data

        def features(j):
            history = slice(max(0, j - 3), j)
            return np.column_stack((data.people[history].mean(axis=0), data.official[j - 1],
                                    data.official[history].mean(axis=0),
                                    np.arange(len(data.codes)) == data.hosts[j],
                                    np.full(len(data.codes), data.events[j - 1].sum())))

        historical = range(1, index)
        x = np.concatenate([features(j)[data.eligible(j)] for j in historical])
        y = np.concatenate([data.official[j, data.eligible(j)] for j in historical])
        forest = RandomForestRegressor(n_estimators=160, min_samples_leaf=5, max_features=0.85,
                                       random_state=123, n_jobs=1)
        forest.fit(x, y)
        return forest.predict(features(index)) * data.eligible(index)[:, None]
