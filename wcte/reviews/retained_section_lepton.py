"""Compare retained direct light with an independently calibrated short lepton."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from charge_starts import weighted_quantile
from conversion_light import attach, fit_spot, point_seeds
from finite_daughter import geometry_fit
from geometry import hardware_margin
from material import material
from physical_pulse import wavefront
from ridge_cascade import omit
from simultaneous_turns import point
from value_only_receiver import receiver_values


def modes(choice, reference, index, daughter, share):
    """Rank stopping electron starts on the fitted emission interval."""
    m = choice.model
    electron = material('electron')
    ceiling = float(electron['energy_at'](electron['margin_mm']))
    t = reference['_template']
    rate = np.delete(reference['_rates'], index, axis=1)
    times = t.center + np.asarray(reference['clocks'])[t.time_groups]
    phase = np.delete(times, index - 1, axis=1)
    weight = share * np.minimum(m.q, 2.)
    centers = daughter[:3] + (daughter[9] * daughter[10]) * np.array([.15, .5, .85])[:, None] * daughter[3:6]
    gain = m.response
    parent = reference.get('_transport')
    if parent is not None:
        gain = np.exp(parent[1][-2])
    out = []
    for energy in ceiling * np.array([.22, .42, .68, .94]):
        ran = .001 * float(electron['range_at'](energy))
        for center in centers:
            path = daughter.copy()
            path[:3] = center - .4 * ran * daughter[3:6]
            path[6:9] = 0.
            path[9:11] = ran, 1.
            if hardware_margin(path) <= 1.e-6:
                continue
            flux = 1000. * gain * ran * receiver_values(m.pos, m.normals, path, 6, 'electron').sum(0)
            if flux.sum() < 2.:
                continue
            arrival = wavefront(m.pos, m.normals, path, 'electron', order=4)[0][1]
            clock = weighted_quantile(choice.selection.time - arrival[m.ix], weight, [.50])[0]
            rates = np.column_stack([rate, flux])
            joint = choice.selection.score(rates, np.column_stack([phase, arrival + clock]))[0].sum()
            charge = m.obs.score(rates.sum(1), m.ix)[0]
            out.append((.65 * charge + .35 * joint, path, clock))
    return sorted(out, key=lambda row: -row[0]), centers, ceiling


def retains(choice, leader, row):
    if row is None or row['count'] != leader['count']:
        return False
    old = leader['fractions']['prompt'][:,1:]
    fitted = row['fractions']['prompt'][:,1:]
    q = np.minimum(choice.model.q, 2.)
    overlap = np.einsum('ijk,i->jk', np.minimum(old[:,:,None],fitted[:,None,:]), q)
    relative = overlap / np.maximum(1.e-20, (q @ old)[:,None])
    i, j = linear_sum_assignment(-relative)
    return np.all(relative[i,j] >= .85)


def compare(choice, leader, reference, column, candidate, added):
    """Keep the measured companions while fitting emission below the margin."""
    share = candidate['fractions']['prompt'][:, 1 + added['index']]
    path = np.asarray(candidate['daughter_path'])
    starts, centers, ceiling = modes(choice, reference, column, path, share)
    options = []
    if starts:
        _, start, clock = starts[0]
        clocks = np.asarray(reference['clocks']).copy()
        clocks[reference['_template'].time_groups[column-1]] = clock
        groups = tuple(g for g in reference.get('_kept', reference['_template'].core_groups) if column not in g)
        base = dict(reference, _kept=groups, clocks=clocks)
        soft = geometry_fit(choice, base, column, 'electron', start, True, below_margin=True, keep_clocks=True)
        if retains(choice, leader, soft):
            soft['_short_lepton_column'] = column
            options.append(soft)
    old = omit(reference, (column,), 8)
    t = old['_template']
    phase = t.center + np.asarray(old['clocks'])[t.time_groups]
    starts = point_seeds(choice, share, old['_rates'], phase, centers)
    if starts:
        _, seed, axis, _ = starts[0]
        spot = fit_spot(choice, old, share, centers, maximum=ceiling*(1.-1.e-6),
                        start=dict(position=seed[:3], axis=axis, energy=np.exp(seed[5]), clock=seed[6]))
        if spot is not None:
            short = attach(choice, old, spot)
            if retains(choice, leader, short):
                short['_short_lepton_column'] = short['_rates'].shape[1] - 1
                options.append(short)
    best = max(options, key=lambda row: point(row,choice.event), default=None)
    if best is not None:
        best['label'] = 'retained_section_lepton_' + best['label']
    return best


def pulse_share(choice, row, column):
    """Return the measured first-pulse share of one optical component."""
    from prompt_ownership import ownership

    t = row['_template']
    phase = t.center + np.asarray(row['clocks'])[t.time_groups]
    sel = choice.selection
    ix = choice.model.ix
    f, _ = ownership(sel.time, sel.gate, row['_rates'][ix], phase[ix], sel.width[ix],
                     sel.obs.offsets, sel.obs.coefficients, np.array([1 << column], dtype=np.int64))
    return f[:, column]


def same_light(choice, above, below, index):
    """Check the corresponding light using the measured first-pulse assignment."""
    light = np.minimum(choice.model.q, 2.)
    old = above['fractions']['prompt'][:,index + 1]
    new = pulse_share(choice, below, below['_short_lepton_column'])
    shared = light @ np.minimum(new, old)
    return bool(2. * shared >= .60 * (light @ (new + old)) and shared >= choice.minimum)


def below_is_preferred(choice, above, below, index):
    """Use the joint detector likelihood for two interpretations of one contour."""
    if below is None:
        return False
    advantage = np.sum(below['joint_by_module'] - above['joint_by_module'])
    dimensions = above['dimension'] + len(above['clocks']) - below['dimension'] - len(below['clocks'])
    penalty = dimensions * np.log(max(2, len(choice.model.q)))
    penalty += above.get('scattering_cost',0.) - below.get('scattering_cost',0.)
    return bool(advantage > 0. and 2.*advantage + penalty > 2.*np.log(3.)
                and same_light(choice, above, below, index))
