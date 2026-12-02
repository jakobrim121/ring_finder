"""Score a fixed optical field with independent, mean-one receiver gain variations.

Integrating a gamma-distributed gain gives a closed form for every power in
both the charge and selected first-pulse series. Times, energy, accepted
collections of PMTs and the within-event optical hypotheses are unchanged.
"""

import math

from numba import njit
import numpy as np


# Ten percent fractional variation isolates the narrow uncertainty model
# before any wider alternatives or per-receiver calibration are considered.
GAIN_CONCENTRATION = 100.


def shifted_coefficients(obs, concentration):
    widths = np.diff(obs.offsets)
    n = np.arange(widths.max())
    correction = np.cumsum(np.log1p(n / concentration))
    coefficient = obs.coefficients.copy()
    for begin, end in zip(obs.offsets[:-1], obs.offsets[1:]):
        coefficient[begin:end] += correction[:end-begin]
    return coefficient


def build():
    from gated_photon_time import series, wavefront

    @njit(cache=True)
    def score(hit, times, low, high, width, offsets, coefficient, miss_one, miss_two, rate, centers, k):
        joint = np.empty(len(hit))
        charge = np.empty(len(hit))
        delta = .5 * (miss_two - miss_one*miss_one)
        uniform = 1. / (high - low)
        for i, index in enumerate(hit):
            sky = rate[i, 0]
            total = sky
            if index >= 0:
                first = sky * uniform
                later = first * (high - times[index])
                for j in range(1, rate.shape[1]):
                    amount = rate[i, j]
                    density, after, _ = wavefront(times[index] - centers[i,j-1], width[i])
                    first += amount * density
                    later += amount * after
                    total += amount
                factor = 1. / (1. + total/k)
                base = -k * math.log1p(total/k)
                begin, end = offsets[index], offsets[index+1]
                joint[i] = (base + math.log(max(first*factor,1.e-300))
                            + series(later*factor, coefficient, begin, end, 1, False)[0])
                charge[i] = base + series(total*factor, coefficient, begin, end, 0, False)[0]
            else:
                c, d = sky, 0.
                for j in range(1, rate.shape[1]):
                    amount = rate[i, j]
                    center = centers[i,j-1]
                    c += amount * wavefront(low-center, width[i])[1]
                    d += amount * wavefront(high-center, width[i])[1]
                    total += amount
                log_zero = -k * math.log1p(total/k)
                factor = 1. / (1. + total/k)
                second = math.exp(log_zero) * (1. + 1./k) * factor*factor
                log_c = -k * math.log1p(max(0., total-c)/k)
                log_d = -k * math.log1p(max(0., total-d)/k)
                miss_c = -k * math.log1p((total-miss_one*c)/k)
                miss_d = -k * math.log1p((total-miss_one*d)/k)
                p = (-math.expm1(log_c) + math.exp(miss_c) - math.exp(log_d)*math.expm1(miss_d-log_d)
                     + delta*(c*c-d*d)*second)
                q = math.exp(-k * math.log1p((1.-miss_one)*total/k)) + delta*total*total*second
                joint[i] = math.log(max(p,1.e-300))
                charge[i] = math.log(max(q,1.e-300))
        return charge, joint

    return score


_kernel = None


def rescore(choice, records):
    """Compare the frozen candidate rates under the same marginalized response."""
    global _kernel
    if any('_template' not in r or '_rates' not in r for r in records):
        return records
    if _kernel is None:
        _kernel = build()
    selection = choice.selection
    obs = selection.obs
    coefficients = shifted_coefficients(obs, GAIN_CONCENTRATION)
    arguments = (selection.hit, selection.time, *selection.gate, selection.width,
                 obs.offsets, coefficients, obs.r, obs.p2)
    output = []
    for row in records:
        template = row['_template']
        times = template.center + np.asarray(row['clocks'])[template.time_groups]
        charge, joint = _kernel(*arguments, row['_rates'], times, GAIN_CONCENTRATION)
        charge_modules = np.bincount(choice.modules, weights=charge)
        joint_modules = np.bincount(choice.modules, weights=joint)
        output.append(dict(row, charge_by_module=charge_modules, joint_by_module=joint_modules,
                           charge=float(charge_modules.sum()), joint=float(joint_modules.sum())))
    return output
