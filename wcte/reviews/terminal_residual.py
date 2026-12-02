"""Find coherent residual emitters after the prompt shower fields have been fitted."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from branch_emission import activated_states, directions, scan
from detached_conversion import residual_vertices
from finite_daughter import geometry_fit, seeds
from photon_partition import photon_numbers
from residual_charged_track import trial_seed
from simultaneous_turns import point
from timed_charged_light import projected_aperture


OPENINGS = np.radians([14., 20., 26., 31., 36., 39.5, 41.5])


def vertices(choice, records, leader, optics, fraction):
    from wctering.likelihood.geometry import NORMALS, UPPER

    out = []

    def add(p, t=None):
        if np.min(UPPER - NORMALS @ p) > -.002 and all(np.linalg.norm(p - q) > .11 for q, _ in out):
            out.append((p, t))

    for p in residual_vertices(choice.event, fraction, count=3):
        add(p)
    charged = max((r for r in records if '_transport' in r and r['count'] in (1, 2)),
                  key=lambda r: point(r, choice.event), default=None)
    if charged is not None:
        for origin, flight, *_ in activated_states(charged):
            add(origin, flight + charged['clocks'][0])
    for _, site in leader.get('_shower_sites', ()):
        add(np.asarray(site[0]), site[3])
    for n, (g, _) in sorted(optics.items(), reverse=True):
        if n <= leader['count']:
            continue
        for p in np.asarray(g['vertices']) * .001:
            add(p)
    return out[:7]


def clocks(corrected, weight, known):
    step = .50
    low = np.min(corrected) - step
    index = np.maximum(0, np.floor((corrected - low) / step).astype(int))
    density = np.bincount(index, weights=weight)
    strength = gaussian_filter1d(density, 1.9) - .35 * gaussian_filter1d(density, 5., mode='nearest')
    peak = [float(known)] if known is not None else []
    for i in np.argsort(-strength):
        if strength[i] < 1.15 or len(peak) >= 3:
            break
        t = low + (i + .5) * step
        if all(abs(t - old) >= 1.35 for old in peak):
            peak.append(t)
    return peak


def support(q, source, old):
    f = source / np.maximum(1.e-20, source + old)
    return float(-np.expm1(q * np.log1p(-np.minimum(f, 1. - 1.e-14))).sum())


def shortlist(choice, leader, points, axes, *, count=2, per_clock=2):
    from wctering.seeding.coherent_timing import C, N_GROUP

    m, selection = choice.model, choice.selection
    t, field = leader['_template'], leader['_rates']
    times = t.center + np.asarray(leader['clocks'])[t.time_groups]
    total = field.sum(1)
    charge, grad = m.obs.score(total, m.ix)
    exact = (1. - choice.time_weight) * charge + choice.time_weight * selection.score(field, times)[0].sum()
    q = photon_numbers(m.q)
    leftover = leader['fractions']['prompt'][:, 0] * q
    excess = np.clip(-grad[m.ix] * total[m.ix], 0., 3.)
    weight = np.maximum(leftover, excess)
    info = (1. - m.obs.r) / (1. + 1. / m.obs.shape) / np.maximum(total, .045)
    look = np.column_stack([field, np.zeros(len(total))])
    timer = np.column_stack([times, np.zeros(len(total))])
    out = []
    for origin, known in points:
        delta = m.pos * .001 - origin
        length = np.maximum(1.e-5, np.linalg.norm(delta, axis=1))
        ray = delta / length[:, None]
        flight = (1000. * N_GROUP / C) * length
        corrected = selection.time - flight[m.ix]
        incidence = -np.einsum('ij,ij->i', m.normals, ray)
        aperture = projected_aperture(incidence[:, None])[:, 0] / (length**2 + .01)
        for clock in clocks(corrected, weight, known):
            timer[:, -1] = flight + clock
            _, slope, _ = selection.score(look, timer)
            gradient = np.clip(choice.time_weight * slope[:, -1] - (1. - choice.time_weight) * grad, -1., 12.)
            importance, _ = scan(ray, aperture, gradient, info, axes, np.cos(OPENINGS))
            seen = []
            for i in np.argsort(-importance.ravel())[:8*per_clock]:
                j, a = np.unravel_index(i, importance.shape)
                if importance[j, a] < 1.2:
                    break
                axis = axes[j]
                opening = OPENINGS[a]
                if any(axis @ u > .968 and abs(o - opening) < .10 for u, o in seen):
                    continue
                seen.append((axis, opening))
                width = np.radians(5.)
                gap = np.arccos(np.clip(ray @ axis, -1., 1.)) - opening
                field_new = aperture * np.exp(-.5 * (gap / width)**2)
                if field_new.sum() <= 1.e-12:
                    continue
                shape = field_new / field_new.sum()
                amplitude = np.clip((gradient @ shape) / max(1.e-20, info @ (shape * shape)), 1., .75 * m.total)
                guess = amplitude * shape
                if support(q, guess[m.ix], total[m.ix]) < .50 * choice.minimum:
                    continue
                luminosity = np.column_stack([field, guess])
                score = (1. - choice.time_weight) * m.obs.score(total + guess, m.ix)[0]
                score += choice.time_weight * selection.score(luminosity, timer)[0].sum()
                if score > exact:
                    g = dict(vertices=[1000. * origin], axes=[axis], openings_deg=[np.degrees(opening)],
                             widths_deg=[np.degrees(width)], lengths_mm=[0.])
                    out.append((score, g, shape, amplitude, flight))
                if len(seen) >= per_clock:
                    break
    unique = []
    for row in sorted(out, key=lambda r: -r[0]):
        _, g, *_ = row
        if any(np.linalg.norm(g['vertices'][0] - a[1]['vertices'][0]) < 230. and
               g['axes'][0] @ a[1]['axes'][0] > .926 for a in unique):
            continue
        unique.append(row)
        if len(unique) >= count:
            break
    return unique


def compare(choice, records, optics):
    leader = max(records, key=lambda r: point(r, choice.event))
    if leader['count'] > 2:
        return []
    fraction = leader['fractions']['prompt'][:, 0]
    q = photon_numbers(choice.model.q)
    if fraction @ q < 1.25 * choice.minimum:
        return []
    pts = vertices(choice, records, leader, optics, fraction)
    axes = np.vstack([directions(), *[np.asarray(g['axes']) for g, _ in optics.values()]])
    starts = []
    for proposal in shortlist(choice, leader, pts, axes):
        candidate = trial_seed(choice, leader, proposal)
        if candidate is None:
            continue
        base, column, geo = candidate
        starts.extend((v, species, path, stop, base, column) for v, species, path, stop in seeds(choice, base, column, geo))
    tried = set()
    out = []
    for _, species, path, stop, base, column in sorted(starts, key=lambda a: -a[0]):
        if len(tried) >= 2:
            break
        if species in tried:
            continue
        tried.add(species)
        r = geometry_fit(choice, base, column, species, path, stop)
        if r is not None:
            r['label'] = 'terminal_' + r['label']
            out.append(r)
    return out
