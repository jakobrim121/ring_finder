"""Propose hadronic interactions before the end of a measured beam arc."""

import numpy as np

from branch_emission import fit_branch, seeds
from movable_reaction import optimize
from physical_pulse import wavefront
from short_kink import matched


def shorten(parameters, fraction):
    result = np.asarray(parameters).copy()
    result[6:9] *= fraction
    result[10] *= fraction
    return result


def rank(choice, parent, vertex, particle, path):
    model = choice.model
    rates = parent['_rates']
    template = parent['_template']
    offset = np.asarray(parent['clocks'])[template.time_groups]
    time = template.center + offset
    mean, strength, _ = wavefront(model.pos, model.normals, path, particle, order=4)
    light = np.exp(parent['_transport'][1][-2]) * strength.T
    effective = -np.expm1(-light[model.ix, 0]).sum()
    if effective < 0.55 * choice.minimum:
        return -np.inf
    arrival = mean.T + parent['clocks'][0] + vertex[1]
    joint, _, _ = choice.selection.score(np.column_stack([rates, light]), np.column_stack([time, arrival]))
    charge, _ = model.obs.score(rates.sum(1) + light.sum(1), model.ix)
    return (1.0 - choice.time_weight) * charge + choice.time_weight * joint.sum()


def compare(choice, primary, particle, optics):
    model, state, _, record = primary
    if model is None or record['count'] != 1:
        return []
    parameters = np.asarray(state['parameters'])
    if parameters[9] * parameters[10] < 0.05:
        return []
    proposed = []
    for fraction in (0.21, 0.37, 0.54, 0.71, 0.87):
        x = shorten(parameters, fraction)
        parent = matched(choice, model, {'parameters': x}, ((0,),), 'interior_primary')
        if parent is None or parent['neighborhoods'][0]['gate_pmt_support'] < choice.minimum:
            continue
        parent['_transport'] = (particle,), x
        direct, movable = seeds(choice, parent, optics, movable=True, particles=('pion', 'proton'), mode_limit=3)
        for _, vertex, outgoing, path in movable:
            score = rank(choice, parent, vertex, outgoing, path)
            if not np.isfinite(score):
                continue
            fixed = any(path is trial[3] for trial in direct)
            proposed.append((score, parent, vertex, outgoing, path, fixed))

    attempts = []
    results = []
    for _, parent, vertex, outgoing, path, fixed in sorted(proposed, key=lambda trial: -trial[0]):
        if any(outgoing == kind and np.linalg.norm(vertex[0] - origin) < 0.09 and path[3:6] @ axis > 0.94
               for kind, origin, axis in attempts):
            continue
        attempts.append((outgoing, vertex[0], path[3:6]))
        result = optimize(choice, parent, vertex, outgoing, path)
        if (result is None or result['count'] != 2) and fixed:
            result = fit_branch(choice, parent, vertex, outgoing, path)
        if result is not None and result['count'] == 2:
            results.append(result)
        if len(attempts) == 2:
            break
    return results
