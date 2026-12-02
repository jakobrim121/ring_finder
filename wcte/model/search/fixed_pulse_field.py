"""Reuse the detected-time moments of emitters held fixed in a geometry fit."""

import math

from numba import njit
import numpy as np

from gated_photon_time import series, wavefront
from profiled_pulse import no_pulse


@njit(cache=True)
def prepare(hit, times, low, high, centers, rates, resolution):
    common = np.zeros((len(hit), 3))
    for i, index in enumerate(hit):
        for j in range(centers.shape[1]):
            center = centers[i, j]
            if index >= 0:
                first, later, _ = wavefront(times[index] - center, resolution[i])
            else:
                first = wavefront(low - center, resolution[i])[1]
                later = wavefront(high - center, resolution[i])[1]
            value = rates[i, j]
            common[i, 0] += value
            common[i, 1] += value * first
            common[i, 2] += value * later
    return common


@njit(cache=True)
def profile(hit, times, low, high, resolution, offsets, coefficients, miss_one, miss_two,
            background, sky_scale, common, common_scale, signal, center, weights=None):
    """Return exact joint scores, signal derivatives and shared scale derivatives."""
    scores = np.empty(len(hit))
    dr = np.empty(len(hit))
    dt = np.empty(len(hit))
    d_sky = 0.
    d_common = 0.
    uniform = 1. / (high - low)
    delta = .5 * (miss_two - miss_one * miss_one)
    for i, index in enumerate(hit):
        if weights is not None and weights[i] == 0.:
            scores[i], dr[i], dt[i] = 0., 0., 0.
            continue
        sky = sky_scale * background[i]
        amount, old_a, old_b = common[i] * common_scale
        total = sky + amount + signal[i]
        recorded = index >= 0
        if recorded:
            sky_a, sky_b = uniform, (high - times[index]) * uniform
            a, b, d_a = wavefront(times[index] - center[i], resolution[i])
            d_b = a
        else:
            sky_a, sky_b = 1., 0.
            d_a, a, _ = wavefront(low - center[i], resolution[i])
            d_b, b, _ = wavefront(high - center[i], resolution[i])
        first = sky * sky_a + old_a + signal[i] * a
        later = sky * sky_b + old_b + signal[i] * b
        if recorded:
            log_series, slope_b = series(later, coefficients, offsets[index], offsets[index + 1], 1)
            slope_a = 1. / max(first, 1.e-300)
            base = -1.
            scores[i] = -total + math.log(max(first, 1.e-300)) + log_series
        else:
            missing, selected, slope_lo, slope_hi = no_pulse(total, first, later, miss_one, delta)
            inverse = 1. / missing
            base, slope_a, slope_b = selected * inverse, -slope_lo * inverse, slope_hi * inverse
            scores[i] = math.log(missing)
        dr[i] = base + slope_a * a + slope_b * b
        dt[i] = signal[i] * (slope_a * d_a + slope_b * d_b)
        sky_derivative = sky * (base + slope_a * sky_a + slope_b * sky_b)
        common_derivative = amount * base + old_a * slope_a + old_b * slope_b
        if weights is None:
            d_sky += sky_derivative
            d_common += common_derivative
        else:
            weight = weights[i]
            scores[i] *= weight
            dr[i] *= weight
            dt[i] *= weight
            d_sky += weight * sky_derivative
            d_common += weight * common_derivative
    return scores, dr, dt, d_sky, d_common
