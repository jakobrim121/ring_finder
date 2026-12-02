"""Test a measured upstream-going track with its surveyed beam-window return."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np


def render(choice, source, geometry, order):
    from beam_window_light import project
    from physical_pulse import flight_integral
    from wctering.seeding.coherent_timing import C

    m = choice.model
    receivers = SimpleNamespace(pos=m.pos, normals=m.normals, ix=np.arange(len(m.active)))
    gain = np.exp(source['_transport'][1][-2])
    elapsed = 0.
    light, phases = [], []
    for species, path in geometry:
        rate, time, _ = project(receivers, path, species, order)
        light.append(gain * rate)
        phases.append(time + elapsed)
        distance = 1000. * path[9]
        flight = flight_integral(species)
        elapsed += (flight(distance) - flight(distance * (1. - path[10]))) / C
    return np.asarray(light), phases


def fit_return(choice, source, geometry, light, phases, relative_reflection, context):
    soft, soft_time, clocks, gains, limits, _, _, old_shapes = context
    frames, arrival, groups, direct = [], [], [], {}
    for (species, path), rates, times in zip(geometry, light, phases, strict=True):
        power = rates.copy()
        power[2:] *= relative_reflection
        active = np.flatnonzero(power.sum(1) > 1.e-12)
        indices = 1 + len(frames) + np.arange(len(active))
        cores = tuple(indices[np.isin(active, (0, 2))])
        if not cores:
            return None
        groups.append(cores)
        direct[cores[0]] = species, path
        frames.extend(power[active])
        arrival.extend(times[:, active].T)

    t = source['_template']
    field = np.column_stack([source['_rates'][:, 0], *frames, soft])
    strength = field.sum(0)
    shapes = field.T / np.maximum(1.e-30, strength[:, None])
    shapes[1 + len(frames):] = old_shapes
    template = replace(t, label='specular_beam_window_' + source['label'], shapes=shapes,
                       center=np.column_stack([*arrival, soft_time]), core_groups=tuple(groups), amplitudes=strength,
                       time_groups=np.r_[np.zeros(len(frames), int), 1 + clocks],
                       intensity_groups=np.r_[0, np.ones(len(frames), int), 2 + gains], limits=limits)
    row = choice.fit(template, iterations=28, initial_clocks=source['clocks'])
    if row is None or any(r['gate_pmt_support'] < choice.minimum for r in row['neighborhoods']):
        return None
    return dict(row, _kept=tuple(groups), _wall_direct_geometry=direct,
                scattering_cost=source.get('scattering_cost', 0.))


def train_strengths(choice, row, clocks, train):
    from scipy.optimize import minimize
    from calibrated_pulse_profile import evaluate
    from receiver_dispersion import GAIN_CONCENTRATION, shifted_coefficients

    t = row['_template']
    rates = row['_rates']
    phases = t.center + clocks[t.time_groups]
    sel = choice.selection
    obs = sel.obs
    group = t.intensity_groups
    totals = np.bincount(group, weights=rates.sum(axis=0))
    bounds = []
    for j, strength in enumerate(totals):
        limit = t.limits.get(j, (0., 1.e6))
        low, high = (0., limit) if np.isscalar(limit) else limit
        if strength <= 1.e-16 or low == high:
            bounds.append((0., 0.))
        else:
            bounds.append((np.log(np.clip(low / strength, 1.e-7, 1.)), np.log(max(1., high / strength))))
    n = len(totals)
    k = GAIN_CONCENTRATION
    factors = shifted_coefficients(obs, k)
    args = (rates[train], phases[train], group, t.time_groups, n, sel.hit[train], sel.time,
            *sel.gate, sel.width[train], obs.offsets, factors, obs.r, obs.p2, k, choice.time_weight)

    def objective(x):
        value, gradient = evaluate(np.r_[x, np.zeros(len(clocks))], *args)
        return -value / choice.model.total, -gradient[:n] / choice.model.total

    start = np.zeros(n)
    fitted = minimize(objective, start, jac=True, method='L-BFGS-B', bounds=bounds,
                      options=dict(maxiter=22, ftol=2.e-9, gtol=2.e-7))
    shifts = fitted.x if np.isfinite(fitted.fun) and fitted.fun <= objective(start)[0] else start
    return dict(row, clocks=clocks, _rates=rates * np.exp(shifts[group]))


def validate(choice, leader, rival):
    from receiver_geometry_holdout import ReceiverLikelihood, receiver_folds

    if len(leader['clocks']) != len(rival['clocks']):
        return None
    likelihood = ReceiverLikelihood(choice)
    folds = receiver_folds(choice.model.active, choice.model.pos)
    template = replace(leader['_template'], amplitudes=leader['_rates'].sum(0))
    observed = choice.q * rival['fractions']['prompt'][:, 2]
    evidence, light = [], []
    for fold in np.unique(folds):
        held = folds == fold
        original = choice.receiver_weights
        choice.receiver_weights = (~held).astype(float)
        try:
            reference = choice.fit(template, initial_clocks=leader['clocks'], iterations=24)
        finally:
            choice.receiver_weights = original
        if reference is None:
            return None
        a, b = (train_strengths(choice, row, reference['clocks'], ~held) for row in (leader, rival))
        evidence.append((likelihood(b)[held] - likelihood(a)[held]).sum(0))
        light.append(observed[held[choice.model.ix]].sum())
    values = np.asarray(evidence)
    scores = values @ np.array([2., 2. * choice.time_weight])
    illuminated = np.asarray(light) >= choice.minimum / 3.
    if (illuminated.sum() < 2 or np.any(values[illuminated] <= 0.)
            or np.any(scores[illuminated] < np.log(2.)) or scores[~illuminated].sum() < -2.71
            or scores.sum() <= np.log(max(2, len(choice.q)))):
        return None
    return dict(held_out=scores.tolist(), held_out_ring_charge=light)


def compare(choice, rows, particle):
    from beam_window_light import Window, crosses_hardware
    from entrance_track import Aperture
    from linked_pion_tracks import archived_paths
    from receiver_dispersion import rescore
    from simultaneous_turns import nuisance, point
    from source import trajectory
    from visible_charge_comparison import added_ring

    leader = max(rows, key=lambda row: point(row, choice.event))
    if leader['count'] != 1 or particle not in ('pion', 'proton'):
        return []
    nominal = point(leader, choice.event)
    log_hits = np.log(max(2, len(choice.q)))
    port = Aperture()
    window = Window()
    for source in sorted(rows, key=lambda row: -point(row, choice.event)):
        if point(source, choice.event) < nominal - log_hits:
            break
        if source['count'] != 1 or '_transport' not in source or len(source['_transport'][0]) != 2:
            continue
        geometry = archived_paths(source)
        if len(geometry) != 2 or geometry[0][0] != particle or geometry[1][0] not in ('pion', 'proton'):
            continue
        prefix, daughter = (path for _, path in geometry)
        endpoint = trajectory(daughter, np.ones(1))[0][0]
        # Permit numerical slack at the aperture constraint used by the fit.
        if (abs(prefix[2] - port.z) > .012 or np.linalg.norm(prefix[:2]) > port.radius + 1.e-6 or prefix[5] < .96
                or prefix[3:6] @ daughter[3:6] > -.35 or endpoint[2] > window.z + 350.
                or any(crosses_hardware(path) for _, path in geometry)):
            continue
        context = nuisance(source)
        if context is None or context[6] or len(source['clocks']) != len(leader['clocks']):
            continue
        coarse, _ = render(choice, source, geometry, 16)
        light, phases = render(choice, source, geometry, 32)
        if light[1, 2, choice.model.ix].sum() < .4 * choice.minimum:
            continue
        if np.abs(light - coarse).sum() > 1.:
            fine, precise = render(choice, source, geometry, 64)
            if np.abs(fine - light).sum() > 1.:
                continue
            light, phases = fine, precise
        for fraction in (.55 / window.reflectivity, 1.):
            row = fit_return(choice, source, geometry, light, phases, fraction, context)
            if row is None:
                break
            row, = rescore(choice, [row])
            improvement = point(row, choice.event) - nominal
            q = row['charge_by_module'] - leader['charge_by_module']
            t = row['joint_by_module'] - leader['joint_by_module'] - q
            spread = 2. * (q + choice.time_weight * t)
            light_added = added_ring(leader['fractions']['prompt'], row['fractions']['prompt'],
                                    choice.model.q, choice.event.pmt_ids // 100)
            if (improvement < log_hits or spread.sum() <= spread.max(initial=0.) or q.sum() <= 0. or t.sum() <= 0.
                    or light_added['index'] != 1 or light_added['weakest_retention'] < .95
                    or light_added['fresh_share'] < .8 or light_added['fresh_capped_pe'] < 1.5 * choice.minimum
                    or light_added['fresh_dominant_pmts'] < choice.minimum):
                break
            forecast = validate(choice, leader, row)
            if forecast is None:
                break
        else:
            return [dict(row, specular_beam_window=dict(**forecast, **light_added,
                                                        gain=float(improvement)))]
        # Closely ranked shapes that share the same two tracks differ only in
        # their unrelated nuisance sources. The leading eligible route decides.
        break
    return []
