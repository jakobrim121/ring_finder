"""Search for two charged daughters jointly at a measured beam vertex."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize

from branch_emission import mass_budget, scan
from charge_starts import allowed_chord, weighted_quantile
from geometry import hardware_margin
from light_competition import Template
from local_interaction import direction_chart
from matched_light_fields import background_blocks
from material import material
from photon_partition import photon_numbers
from physical_pulse import wavefront
from simultaneous_turns import point
from source import raw, trajectory
from terminal_residual import OPENINGS, support
from timed_charged_light import projected_aperture
from timed_track_fit import interval_flight
from wide_residual_search import directions
from wcte.counting import track_counting
from wctering.likelihood.geometry import NORMALS, UPPER
from wctering.seeding.coherent_timing import C, N_GROUP


@dataclass(frozen=True)
class Background:
    rates: np.ndarray
    times: np.ndarray
    groups: np.ndarray
    clocks: np.ndarray
    bounds: dict
    dimensions: int


def background(row):
    source = row['_template']
    blocks = list(background_blocks(row))
    columns = np.r_[0, np.sort(np.concatenate([b.columns for b in blocks]))] if blocks else np.array([0])
    gains, group = np.unique(source.intensity_groups[columns], return_inverse=True)
    clocks = np.unique(source.time_groups[columns[1:] - 1], return_inverse=True)[1]
    center = source.center + np.asarray(row['clocks'])[source.time_groups]
    limits = {j: source.limits[i] for j, i in enumerate(gains) if i in source.limits}
    return Background(row['_rates'][:, columns], center[:, columns[1:] - 1],
                      group, clocks, limits, sum(b.dimensions for b in blocks))


def energy_momentum(species, residual_range, axis):
    water = material(species)
    mass = water['mass']
    kinetic = float(water['energy_at'](1000. * residual_range))
    return mass + kinetic, np.sqrt(max(0., kinetic * (kinetic + 2. * mass))) * axis


def remainder(species, parent, daughters):
    _, tangent, _, _ = trajectory(parent, np.ones(1))
    energy, momentum = energy_momentum(species, parent[9] * (1. - parent[10]), tangent[0])
    baryons = int(species == 'proton')
    for kind, p in daughters:
        child_energy, child_momentum = energy_momentum(kind, p[9], p[3:6])
        energy -= child_energy
        momentum -= child_momentum
        baryons -= int(kind == 'proton')
    momentum_squared = momentum @ momentum
    return max((energy + a - np.sqrt(b * b + momentum_squared) + .02
                for a, b in mass_budget(baryons)), default=-np.inf)


def profile_beam(choice, path, species, gain, bg):
    model = choice.model
    times, strength, flight = wavefront(model.pos, model.normals, path, species, order=4)
    light = gain * strength.T
    weights = choice.q * light[model.ix].sum(1)
    if weights.sum() > 0.:
        phase = (times.T[model.ix] * light[model.ix]).sum(1)
        phase /= np.maximum(light[model.ix].sum(1), 1.e-30)
        clock = weighted_quantile(choice.selection.time - phase, weights, [.50])[0]
    else:
        clock = float(np.median(choice.selection.time) - 5.)
    rates = np.column_stack([bg.rates[:, 0], light, bg.rates[:, 1:]])
    center = np.column_stack([times.T + clock, bg.times])
    return rates, center, clock, flight


def daughter_paths(choice, origin, tangent, clock, rates, center, axes, gain):
    model, selection = choice.model, choice.selection
    delta = model.pos * .001 - origin
    distance = np.maximum(1.e-5, np.linalg.norm(delta, axis=1))
    ray = delta / distance[:, None]
    arrival = distance * (1000. * N_GROUP / C) + clock
    aperture = projected_aperture((-np.einsum('ij,ij->i', model.normals, ray))[:, None])[:, 0]
    aperture /= distance**2 + .01
    total = rates.sum(1)
    _, charge = model.obs.score(total, model.ix)
    _, slope, _ = selection.score(np.column_stack([rates, np.zeros(len(total))]),
                                  np.column_stack([center, arrival]))
    gradient = np.clip(choice.time_weight * slope[:, -1] - (1. - choice.time_weight) * charge, -1., 12.)
    information = (1. - model.obs.r) / (1. + 1. / model.obs.shape) / np.maximum(total, .045)
    importance, amplitude = scan(ray, aperture, gradient, information, axes, np.cos(OPENINGS))
    importance[axes @ tangent >= track_counting.get().merge_cosine] = 0.
    modes = []
    for i in np.argsort(-importance.ravel()):
        j, k = np.unravel_index(i, importance.shape)
        if importance[j, k] < 1.4:
            break
        axis, angle = axes[j], OPENINGS[k]
        if any(axis @ u > .960 and abs(angle - a) < .115 for u, a, _ in modes):
            continue
        mass = amplitude[j, k] * np.sum(aperture * np.exp(-.5 * ((np.arccos(np.clip(ray @ axis, -1., 1.)) - angle) / .095)**2))
        modes.append((axis, angle, mass))
        if len(modes) >= 7:
            break
    q = photon_numbers(model.q)
    found = []
    for axis, angle, mass in modes:
        chord = allowed_chord(origin, axis)
        if chord is None or chord[0] > .001 or chord[1] < .009:
            continue
        for species in ('pion', 'proton'):
            water = material(species)
            beta = min(.997, 1. / (water['index'] * np.cos(angle)))
            guess = water['mass'] * (1. / np.sqrt(1. - beta**2) - 1.)
            floor = float(water['energy_at'](water['margin_mm']))
            energy = np.clip(guess * 1.08, floor + 4., water['energy'][-1] * .98)
            ran = float(water['range_at'](energy)) * .001
            upper = min(ran * .995, chord[1] * .985, .63)
            if upper < .007:
                continue
            path = np.r_[origin, axis, np.zeros(3), ran, min(.032, upper) / ran, np.log(.065)]
            _, short, _ = wavefront(model.pos, model.normals, path, species, order=3)
            length = np.clip((ran * path[10]) * mass / max(1., gain * short.sum()), .007, upper)
            path[10] = length / ran
            phase, strength, _ = wavefront(model.pos, model.normals, path, species, order=3)
            field = gain * strength.T
            if support(q, field[model.ix, 0], total[model.ix]) >= .50 * choice.minimum:
                found.append((species, path, field, phase.T + clock))
    return found


def probes(choice, leader, input_path, particle, optics, gain):
    model, selection = choice.model, choice.selection
    sky = background(leader)
    axes = np.vstack([directions()[::2], *[np.asarray(g['axes']) for g, _ in optics.values()]])
    path_length = input_path[9] * input_path[10]
    high_range = .000998 * material(particle)['maximum_range_mm']
    active = []
    for fraction in (.14, .30, .48, .69, .87, 1.04, 1.22):
        p = input_path.copy()
        if path_length * fraction < .010:
            continue
        p[6:9] *= fraction
        p[10] *= fraction
        if p[10] >= 1.:
            p[9] = min(high_range, 1.2 * p[9] * p[10])
            p[10] = path_length * fraction / p[9]
        if p[10] >= 1. or hardware_margin(p) <= 1.e-6:
            continue
        position, tangent, _, _ = trajectory(p, np.ones(1))
        rates, center, clock, flight = profile_beam(choice, p, particle, gain, sky)
        zero = detector_score(choice, rates, center)
        seeds = daughter_paths(choice, position[0] * .001, tangent[0], clock + flight, rates, center, axes, gain)
        lifted = p.copy()
        lifted[9] = min(high_range, 2.4 * p[9])
        lifted[10] *= p[9] / lifted[9]
        singles = [detector_score(choice, np.column_stack([rates, s[2]]),
                                  np.column_stack([center, s[3]])) for s in seeds]
        for i, a in enumerate(seeds):
            for j, b in enumerate(seeds[:i]):
                if a[1][3:6] @ b[1][3:6] > .944:
                    continue
                children = tuple((z[0], z[1]) for z in (a, b))
                if remainder(particle, lifted, children) < 0.:
                    continue
                local = detector_score(choice, np.column_stack([rates, a[2], b[2]]),
                                       np.column_stack([center, a[3], b[3]]))
                if local <= max(zero, singles[i], singles[j]):
                    continue
                active.append((local, p, children, sky, clock))
    return sorted(active, key=lambda row: -row[0])


def detector_score(choice, rates, center):
    model = choice.model
    charge = model.obs.score(rates.sum(1), model.ix)[0]
    timing = choice.selection.score(rates, center)[0].sum()
    return (1. - choice.time_weight) * charge + choice.time_weight * timing


def optimize(choice, main, particle, seeds, sky, clock, gain):
    model = choice.model
    full_event = SimpleNamespace(pmt_positions_mm=model.pos)
    particles = (particle, *[p for p, _ in seeds])
    frames = [direction_chart(p[3:6]) for _, p in seeds]
    starts = [main, *[p for _, p in seeds]]
    ranges = []
    for species in particles:
        water = material(species)
        ranges.append((np.log(max(.001, .001 * float(water['range_at'](water['energy'][0] + .4)))),
                       np.log(.000998 * water['maximum_range_mm'])))
    initial = np.r_[np.log(main[9:11]), *[np.r_[0., 0., np.log(p[9:11]), p[11]] for _, p in seeds], 0., 0., 0.]
    size = len(initial)
    bounds = [ranges[0], (np.log(.0001), -.0001)]
    for limits in ranges[1:]:
        bounds.extend([(-1., 1.), (-1., 1.), limits, (np.log(.0001), -.0001), tuple(model.bounds[11])])
    bounds.extend([(model.bounds[-2][0] - np.log(gain), model.bounds[-2][1] - np.log(gain)),
                   (-2., .7), (-3.5, 3.5)])

    def coordinates(z):
        parent = main.copy()
        parent[9:11] = np.exp(z[:2])
        jacobian = np.zeros((12, size))
        jacobian[9, 0], jacobian[10, 1] = parent[9:11]
        end, tangent, dv, _ = trajectory(parent, np.ones(1))
        result = [(parent, jacobian)]
        for k, (p, frame) in enumerate(zip(starts[1:], frames), start=1):
            j = 2 + 5 * (k - 1)
            daughter = p.copy()
            daughter[:3] = end[0] * .001
            v = p[3:6] + z[j:j+2] @ frame
            norm = np.linalg.norm(v)
            u = v / norm
            daughter[3:6] = u
            daughter[9:11] = np.exp(z[j+2:j+4])
            daughter[11] = z[j+4]
            D = np.zeros((12, size))
            D[:3] = .001 * dv[0] @ jacobian
            D[3:6, j:j+2] = (frame - (frame @ u)[:, None] * u).T / norm
            D[9, j+2], D[10, j+3] = daughter[9:11]
            D[11, j+4] = 1.
            result.append((daughter, D))
        return result, tangent[0]

    def constraints(z):
        paths, tangent = coordinates(z)
        end = [trajectory(p, np.ones(1))[0][0] * .001 for p, _ in paths]
        daughter_axes = np.asarray([p[3:6] for p, _ in paths[1:]])
        unused = remainder(particle, paths[0][0], [(sp, p) for sp, (p, _) in zip(particles[1:], paths[1:])])
        return np.r_[(UPPER - np.asarray(end) @ NORMALS.T).ravel() - .0002,
                     .001 * unused, track_counting.get().merge_cosine - daughter_axes @ tangent,
                     .975 - daughter_axes[0] @ daughter_axes[1]]

    def evaluate(z, order=4, report=False):
        paths, _ = coordinates(z)
        gain_z = gain * np.exp(z[-3])
        beam_clock, clock_gradient = clock + z[-1], np.eye(size)[-1]
        child_clock, child_clock_gradient = None, None
        light, centers, derivatives = [], [], []
        for k, ((p, D), species) in enumerate(zip(paths, particles)):
            base, derivative = raw(model.pos, model.normals, p, order, False, species)
            length = 1000. * p[9] * p[10]
            rate = gain_z * length * base
            dlen = D[9] / p[9] + D[10] / p[10]
            phase, dp, flight, df = interval_flight(full_event, p, species)
            if k == 0:
                offset, offset_gradient = beam_clock, clock_gradient
                child_clock, child_clock_gradient = beam_clock + flight, clock_gradient + df @ D
            else:
                offset, offset_gradient = child_clock, child_clock_gradient
            light.extend(rate)
            centers.extend([phase + offset, phase + offset])
            derivatives.append((derivative, gain_z * length, D, dlen, dp, offset_gradient))
        diffuse = sky.rates[:, 0] * np.exp(z[-2])
        rates = np.column_stack([diffuse, *light, sky.rates[:, 1:]])
        center = np.column_stack([*centers, sky.times])
        charge, negative = model.obs.score(rates.sum(1), model.ix)
        timing, dl, dt = choice.selection.score(rates, center)
        score = (1. - choice.time_weight) * charge + choice.time_weight * timing.sum()
        if report:
            return score, rates, [p for p, _ in paths]
        g = choice.time_weight * dl - (1. - choice.time_weight) * negative[:, None]
        grad = np.zeros(size)
        for j, (jac, gl, D, dlen, dp, offset) in enumerate(derivatives):
            c = 2 * j + 1
            local = g[:, c] @ jac[0] + g[:, c+1] @ jac[1]
            brightness = (g[:, c:c+2] * rates[:, c:c+2]).sum()
            grad += gl * local @ D + brightness * dlen
            grad[-3] += brightness
            pick = choice.time_weight * dt[:, c-1:c+1].sum(1)
            grad += (pick @ dp) @ D + pick.sum() * offset
        grad[-2] = g[:, 0] @ diffuse
        return -score / model.total, -grad / model.total

    for lift in (1., 1.15, 1.4, 1.75, 2.25, 3.):
        initial[0] = min(bounds[0][1], np.log(main[9] * lift))
        initial[1] = np.log(main[9] * main[10]) - initial[0]
        if constraints(initial).min() >= -1.e-6:
            break
    else:
        return None
    fitted = minimize(evaluate, initial, jac=True, method='SLSQP', bounds=bounds,
                      constraints=[dict(type='ineq', fun=constraints)], options=dict(maxiter=28, ftol=3.e-7))
    z = fitted.x if np.isfinite(fitted.fun) and constraints(fitted.x).min() >= -1.e-6 and fitted.fun < evaluate(initial)[0] else initial
    score, _, _ = evaluate(z, 12, True)
    checked, rates, paths = evaluate(z, 24, True)
    if not np.isfinite(checked) or abs(score - checked) > .10 or any(hardware_margin(p) <= 1.e-6 for p in paths):
        return None
    final_centers = []
    flight = 0.
    for i, (p, species) in enumerate(zip(paths, particles)):
        centers, _, dt = wavefront(model.pos, model.normals, p, species, order=8)
        final_centers.extend(centers + flight)
        if i == 0:
            flight = dt
    amplitudes = rates.sum(0)
    if min(amplitudes[1:7:2]) < 1.:
        return None
    group = np.r_[0, np.ones(6, dtype=int), 1 + sky.groups[1:]]
    limits = {j + int(j > 0): v for j, v in sky.bounds.items()}
    limits[1] = tuple(amplitudes[1:7].sum() * np.exp(model.bounds[-2] - np.log(gain) - z[-3]))
    template = Template('joint_charged_reaction', rates.T / np.maximum(amplitudes[:, None], 1.e-300),
                        np.column_stack([*final_centers, sky.times]), amplitudes, ((1,), (3,), (5,)),
                        np.r_[np.zeros(6, dtype=int), 1 + sky.clocks], 10 + 10 + sky.dimensions, limits, group)
    trial = choice.fit(template, iterations=24)
    if trial is None:
        return None
    keep = [i for i, region in enumerate(trial['neighborhoods']) if region['gate_pmt_support'] >= choice.minimum]
    if len(keep) < 2:
        return None
    trial['_kept'] = tuple(template.core_groups[i] for i in keep)
    trial['count'] = len(keep)
    trial['neighborhoods'] = [trial['neighborhoods'][i] for i in keep]
    for key, fractions in trial['fractions'].items():
        left = fractions[:, 1 + np.asarray(keep)]
        trial['fractions'][key] = np.column_stack([1. - left.sum(1), left])
    trial['coincident_charged_paths'] = list(zip(particles, paths))
    return trial


def compare(choice, records, beam, particle, optics):
    from chain_sources import paths
    from ridge_cascade import omit

    leader = max(records, key=lambda row: point(row, choice.event))
    if leader['count'] != 1 or beam[0] is None:
        return []
    q = photon_numbers(choice.model.q)
    if q @ leader['fractions']['prompt'][:, 0] < choice.minimum:
        return []
    candidates = list(background_blocks(leader))
    if not candidates:
        return []
    strength = lambda b: leader['_rates'][choice.model.ix][:,b.columns].sum()
    replaced = max(candidates,key=strength)
    if strength(replaced)<choice.minimum*.75:
        return []
    # Let the charged daughters compete for the light presently explained
    # by the strongest independently fitted soft source. Other nuisance
    # light remains in the same candidate and shares the same readout model.
    parent = omit(leader,replaced.columns,replaced.dimensions)
    directions_seen = []
    for r in records:
        if '_transport' in r:
            directions_seen.extend(a[3:6] for a,_ in paths(np.asarray(r['_transport'][1])[:-2]))
        directions_seen.extend(v[1][3:6] for v in r.get('_ridge_paths',{}).values())
    if directions_seen:
        optics={**optics,-1:({'axes':np.asarray(directions_seen)},None)}
    parameters = np.asarray(beam[1]['parameters'])
    path = parameters[:12]
    if path[9] * path[10] < .025:
        return []
    gain = np.exp(parameters[-2])
    selected = []
    results = []
    for _, incoming, children, sky, clock in probes(choice, parent, path, particle, optics, gain):
        axes = np.asarray([p[3:6] for _, p in children])
        length = incoming[9] * incoming[10]
        if any(abs(length - old) < .10 and min(np.max(axes @ u.T, axis=1)) > .90 for old, u in selected):
            continue
        selected.append((length, axes))
        result = optimize(choice, incoming, particle, children, sky, clock, gain)
        if result is not None:
            results.append(result)
        if len(selected) >= 4:
            break
    return results
