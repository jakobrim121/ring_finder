"""Propagate readout uncertainty to the probability of countable PMT support."""

import numpy as np
from numba import njit
from wcte.counting import track_counting


@njit(cache=True)
def tail(sensors, threshold):
    """Keep the exact Poisson-binomial distribution below the count cut."""
    p = np.zeros(threshold)
    p[0] = 1.0
    at_least = 0.0
    for support in sensors:
        at_least += support * p[-1]
        for j in range(threshold - 1, 0, -1):
            p[j] = (1.0 - support) * p[j] + support * p[j - 1]
        p[0] *= 1.0 - support
    return min(max(at_least, 0.0), 1.0)


def visibility(ids, likelihood):
    tubes, inverse = np.unique(ids, return_inverse=True)
    absent = np.ones(len(tubes))
    np.multiply.at(absent, inverse, 1.0 - np.clip(likelihood, 0.0, 1.0))
    pmt_support = 1.0 - absent
    threshold = track_counting.get().min_unique_pmts
    probability = tail(pmt_support, threshold) if threshold <= len(tubes) else 0.0
    return float(probability), float(pmt_support.sum())


@njit(cache=True)
def joint_tail(first, second, photons, threshold):
    """Exact probability that two intervals both reach the PMT threshold."""
    probability = np.zeros((threshold + 1, threshold + 1))
    probability[0, 0] = 1.
    update = np.zeros_like(probability)
    for x, y, n in zip(first, second, photons):
        if x <= 0. and y <= 0.:
            continue
        neither = max(0., 1. - x - y) ** n
        only_first = max(0., (1. - y) ** n - neither)
        only_second = max(0., (1. - x) ** n - neither)
        both = max(0., 1. - neither - only_first - only_second)
        update.fill(0.)
        for a in range(threshold + 1):
            for b in range(threshold + 1):
                mass = probability[a, b]
                if mass <= 0.:
                    continue
                c, d = min(threshold, a + 1), min(threshold, b + 1)
                update[a, b] += mass * neither
                update[c, b] += mass * only_first
                update[a, d] += mass * only_second
                update[c, d] += mass * both
        probability, update = update, probability
    return min(1., max(0., probability[-1, -1]))
