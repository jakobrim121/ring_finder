"""Fit a backward recoil from the endpoint of the measured continuous beam shape."""

import numpy as np
from scipy.optimize import minimize

from branch_emission import surplus
from charge_starts import allowed_chord
from geometry import hardware_margin
from indirect_light import extend as wall_return
from light_competition import Template
from local_interaction import direction_chart
from material import material
from physical_pulse import wavefront
from ridge_cascade import omit
from selected_pulse import Selection
from simultaneous_turns import point
from source import trajectory
from value_only_receiver import receiver_values


def build(choice, primary, recoil, length_scale=1., *, fit_width=True):
    particle = recoil['branch_particle']
    seed = np.asarray(recoil['branch_path']).copy()
    t = primary['_template']
    continuous = primary['continuous_paths'].copy()
    hard = 1 + 2 * len(continuous)
    remove = [c for c in range(hard, len(t.amplitudes)) if t.shapes[c].tobytes() in recoil['_replaced_shapes']]
    if recoil['_replaced_shapes'] and not remove:
        return None
    independent = len(np.unique(t.intensity_groups[remove]))
    base = omit(primary, remove, 6 * independent) if remove else primary
    old = base['_template']
    m = choice.model
    material_data = material(particle)
    parent = continuous[-1]
    parent[10] *= length_scale
    if parent[10] > 1. or hardware_margin(parent) <= 1.e-6:
        return None

    power, delays = [], []
    elapsed = 0.
    for p in continuous:
        radiance = receiver_values(m.pos, m.normals, p, 12, particle)
        power.extend((1000. * p[9] * p[10]) * radiance)
        clock, _, flight = wavefront(m.pos, m.normals, p, particle, order=6)
        delays.extend(clock + elapsed)
        elapsed += flight
    source_gain = base['_rates'][:, 1:hard].sum() / max(1.e-20, np.asarray(power).sum())
    if not np.isfinite(source_gain) or source_gain <= 0.:
        return None
    fixed = np.column_stack([base['_rates'][:, 0], source_gain * np.asarray(power).T, base['_rates'][:, hard:]])
    clocks = np.asarray(base['clocks'])
    fixed_times = np.column_stack([np.column_stack(delays) + clocks[0],
                                   old.center[:, hard - 1:] + clocks[old.time_groups[hard - 1:]]])
    origin, tangent, _, _ = trajectory(parent, np.ones(1))
    seed[:3] = .001 * origin[0]
    axes = direction_chart(seed[3:6])
    stop = float(material_data['energy_at'](1000. * parent[9] * (1. - parent[10])))
    energy = material_data['mass'] + stop
    momentum = np.sqrt(max(0., stop * (energy + material_data['mass']))) * tangent[0]
    contact = seed[:3], elapsed, energy, momentum, int(particle == 'proton'), [tangent[0]]
    selector: Selection = choice.selection
    weight = choice.time_weight

    def geometry(z):
        path = seed.copy()
        u = seed[3:6] + z[:2] @ axes
        path[3:6] = u / np.linalg.norm(u)
        path[9] = seed[9] * np.exp(z[2])
        chord = allowed_chord(path[:3], path[3:6])
        if chord is None or chord[0] > .001:
            return None
        path[10] = min(1., .994 * chord[1] / path[9], seed[10] * np.exp(z[3]))
        if path[10] <= 0. or surplus(contact, particle, path[9], path[3:6]) < 0.:
            return None
        if fit_width:
            path[11] += z[4]
        else:
            start = path[9] * 1000.
            stop = min(start, max(material_data['margin_mm'], start * (1. - path[10])))
            variance = max(0., material_data['scatter_at'](stop) - material_data['scatter_at'](start))
            # The mean variance of a Brownian bridge over its interval is
            # one sixth of the unconditioned endpoint variance.
            path[11] = .5 * np.log(np.exp(2. * parent[11]) + variance / 6.)
        return path

    def evaluate(z, report=False):
        p = geometry(z)
        if p is None:
            return np.inf
        length = 1000. * p[9] * p[10]
        light = length * source_gain * receiver_values(m.pos, m.normals, p, 12 if report else 4, particle)
        times, _, _ = wavefront(m.pos, m.normals, p, particle, order=6 if report else 3)
        if report:
            return p, light, times + elapsed
        rates = np.column_stack([fixed, light.T])
        charge = m.obs.score(rates.sum(1), m.ix)[0]
        joint = selector.score(rates, np.column_stack([fixed_times, times.T + elapsed + clocks[0]]))[0].sum()
        return -((1. - weight) * charge + weight * joint) / m.total

    bounds = [(-.22, .22), (-.22, .22), (-.35, .24), (-.65, .48)]
    if fit_width:
        bounds.append((-.55, .85))
    start = np.zeros(len(bounds))
    score = evaluate(start)
    if not np.isfinite(score):
        return None
    opt = minimize(evaluate, start, method='Powell', bounds=bounds,
                   options=dict(maxfev=96, xtol=.004, ftol=1.e-7))
    z = opt.x if np.isfinite(opt.fun) and opt.fun < score else start
    p, light, phase = evaluate(z, True)
    if hardware_margin(p) <= 1.e-6:
        return None
    pair = np.column_stack([fixed[:, :hard], light.T, fixed[:, hard:]])
    center = np.column_stack([*delays, phase.T, old.center[:, hard - 1:]])
    a = pair.sum(0)
    shapes = pair.T / np.maximum(a[:, None], 1.e-300)
    shapes[hard + 2:] = old.shapes[hard:]
    groups = (*base.get('_kept', old.core_groups), (hard,))
    family = 'continuous_beam_and_backward_recoil' if fit_width else 'continuous_beam_and_material_width_recoil'
    template = Template(family, shapes, center, a, groups,
                        np.r_[old.time_groups[:hard - 1], [0, 0], old.time_groups[hard - 1:]],
                        old.dimensions + len(bounds), old.limits,
                        np.r_[old.intensity_groups[:hard], [1, 1], old.intensity_groups[hard:]])
    trial = choice.fit(template, iterations=24)
    if trial is None:
        return None
    candidates = [trial] if trial['count'] == 2 and all(v['gate_pmt_support'] >= choice.minimum for v in trial['neighborhoods']) else []
    # Indirect PEs still belong to the same charged track with the same clock.
    reflected = wall_return(choice, trial)
    if reflected is not None and reflected['count'] == 2:
        candidates.append(reflected)
    return max(candidates, key=lambda r: point(r, choice.event), default=None)


def compare(choice, records, recoils):
    primary = next((row for row in records if 'continuous_paths' in row), None)
    if primary is None or not recoils:
        return []
    ranked = sorted(recoils, key=lambda r: -point(r, choice.event))[:2]
    proposals = [build(choice, primary, recoil, factor, fit_width=fit_width)
                 for recoil in ranked for factor in (.88, .94, 1., 1.08) for fit_width in (False, True)]
    return [row for row in proposals if row is not None]
