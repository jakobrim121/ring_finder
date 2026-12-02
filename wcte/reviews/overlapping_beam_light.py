"""Keep a second measured beam seed in the comparison when a bright ring is split."""

import numpy as np

from conversion_light import compare as conversion_light
from elastic_changes import compare as elastic_changes
from indirect_light import compare as wall_light
from simultaneous_turns import point


def shares_beam_light(choice, trial):
    shares = trial['fractions']['prompt'][:, 1:]
    if shares.shape[1] < 2:
        return False
    weights = choice.q[:, None] * shares
    photon_mass = weights.sum(axis=0)
    rank = np.argsort(-photon_mass)
    if photon_mass[rank[0]] < .75 * photon_mass.sum():
        return False
    modules = np.unique(choice.event.pmt_ids // 100, return_inverse=True)[1]
    patterns = np.stack([np.bincount(modules, weights=weights[:, j]) for j in rank])
    patterns /= np.maximum(1.e-20, patterns.sum(1, keepdims=True))
    return np.sqrt(patterns[0] * patterns[1:]).sum(axis=1).max() > .5


def compare(choice, records, original_mechanical, optics, particle):
    lead = max(records, key=lambda r: point(r, choice.event))
    if not shares_beam_light(choice, lead):
        return []
    model, state, _, report = choice.finite_primary(particle, delta_scale=0.)
    if model is None or report['count'] != 1:
        return []
    # Keep the surveyed solution in the bank. A separate start using only
    # the measured PMT light prevents that fit from fixing the search basin.
    measured = model, state, None, report
    beam_fits = [r for r in elastic_changes(choice, particle, measured, original_mechanical) if r['count'] == 1]
    if not beam_fits:
        return []
    best = max(beam_fits, key=lambda r: point(r, choice.event))
    luminous = [best, *conversion_light(choice, [best], optics)]
    fits = [*luminous, *wall_light(choice, luminous)]
    for fit in fits:
        fit['label'] = 'independent_beam_start_' + fit['label']
    return fits
