"""Search the part of the water volume illuminated by a backward charged recoil."""

import numpy as np

from branch_emission import activated_states, scan
from charge_starts import allowed_chord
from geometry import hardware_margin
from indirect_light import extend as wall_return
from interior_reaction import shorten
from material import material
from movable_reaction import optimize
from physical_pulse import wavefront
from ridge_cascade import omit
from simultaneous_turns import point
from timed_charged_light import projected_aperture
from value_only_receiver import receiver_values
from wctering.seeding.coherent_timing import C, N_GROUP


OPENINGS = np.radians([12., 16., 20., 24., 28., 32., 36., 39., 41.5])


def nuisance_variants(choice, primary):
    """Profile one possible replacement for light attributed to an independent source."""
    yield primary
    t = primary['_template']
    independent = []
    for group in np.unique(t.intensity_groups[3:]):
        cols = np.flatnonzero(t.intensity_groups == group)
        if np.any(cols < 3):
            continue
        clocks = np.unique(t.time_groups[cols - 1])
        if not np.array_equal(cols, 1 + np.flatnonzero(np.isin(t.time_groups, clocks))):
            continue
        strength = primary['_rates'][choice.model.ix][:, cols].sum()
        if strength >= .5 * choice.minimum:
            independent.append((strength, cols))
    for _, cols in sorted(independent, key=lambda row: -row[0])[:2]:
        trial = omit(primary, cols, 6)
        trial['label'] = 'replaced_independent_light'
        trial['_replaced_shapes'] = tuple(t.shapes[c].tobytes() for c in cols)
        yield trial


def seeds(choice, primary, particle, axes):
    m, s = choice.model, choice.selection
    p0 = np.asarray(primary['_transport'][1])
    t = primary['_template']
    rates = primary['_rates']
    other_times = t.center[:, 2:] + np.asarray(primary['clocks'])[t.time_groups[2:]]
    clock = primary['clocks'][0]
    gain = np.exp(p0[-2])
    water = material(particle)
    core_energy = float(water['energy_at'](water['margin_mm']))
    output = []
    for fraction in (.74, .88, .99, 1.12):
        x = shorten(p0, min(fraction, 1. / p0[10]))
        front = x[:12]
        if hardware_margin(front) <= 1.e-6:
            continue
        moved = dict(primary, _transport=((particle,), x))
        vertex, = activated_states(moved)
        origin, elapsed, _, _, _, tangent = vertex
        backwards = axes[(axes @ tangent[0]) < 0.]
        if not len(backwards):
            continue

        center, _, _ = wavefront(m.pos, m.normals, front, particle, order=4)
        beam_light = gain * (1000. * front[9] * front[10]) * receiver_values(m.pos, m.normals, front, 5, particle)
        base = np.column_stack([rates[:, 0], beam_light.T, rates[:, 3:]])
        times = np.column_stack([center.T + clock, other_times])
        total = base.sum(1)
        charge, neg = m.obs.score(total, m.ix)
        delta = m.pos * .001 - origin
        distance = np.maximum(1.e-6, np.linalg.norm(delta, axis=1))
        ray = delta / distance[:, None]
        aperture = projected_aperture((-np.einsum('ij,ij->i', m.normals, ray))[:, None])[:, 0] / (distance**2 + .01)
        point_time = clock + elapsed + 1000. * N_GROUP / C * distance
        joint, derivative, _ = s.score(np.column_stack([base, np.zeros(len(total))]), np.column_stack([times, point_time]))
        reference = (1. - choice.time_weight) * charge + choice.time_weight * joint.sum()
        gradient = np.clip(choice.time_weight * derivative[:, -1] - (1. - choice.time_weight) * neg, -1., 12.)
        information = (1. - m.obs.r) / (1. + 1. / m.obs.shape) / np.maximum(total, .045)
        importance, _ = scan(ray, aperture, gradient, information, backwards, np.cos(OPENINGS))
        unique = []
        for j in np.argsort(-importance.ravel())[:32]:
            k, a = np.unravel_index(j, importance.shape)
            u, opening = backwards[k], OPENINGS[a]
            if importance[k, a] < 2.0 or len(unique) == 6:
                break
            if any(u @ old > .970 and abs(angle - opening) < .10 for old, angle in unique):
                continue
            unique.append((u, opening))
            chord = allowed_chord(origin, u)
            if chord is None or chord[0] > .001 or chord[1] < .014:
                continue
            beta = min(.997, 1. / (water['index'] * np.cos(opening)))
            energy = water['mass'] * (1. / np.sqrt(1. - beta**2) - 1.)
            energy = np.clip(energy, core_energy + 7., water['energy'][-1] * .99)
            range_m = float(water['range_at'](energy)) * .001
            for span in (.65, 1.):
                length = min(.995 * chord[1], span * range_m)
                path = np.r_[origin, u, np.zeros(3), range_m, length / range_m, max(front[11], np.log(.036))]
                light = gain * (1000. * length) * receiver_values(m.pos, m.normals, path, 4, particle)
                if -np.expm1(-light[0, m.ix]).sum() < .30 * choice.minimum:
                    continue
                measured, _, _ = wavefront(m.pos, m.normals, path, particle, order=3)
                full = np.column_stack([base, light.T])
                phase = np.column_stack([times, measured.T + elapsed + clock])
                charge = m.obs.score(full.sum(1), m.ix)[0]
                joint = s.score(full, phase)[0].sum()
                score = (1. - choice.time_weight) * charge + choice.time_weight * joint
                if score > reference:
                    output.append((score, score - reference, moved, vertex, path))
    return output


def compare(choice, records, optics, particle):
    from wide_residual_search import directions

    lead = max(records, key=lambda r: point(r, choice.event))
    if lead['count'] != 1 and lead['label'] != 'matched_elastic_excursion':
        return []
    primary = max((r for r in records if r['label'] == 'matched_smooth_beam' and r['count'] == 1),
                  key=lambda r: point(r, choice.event), default=None)
    if primary is None:
        return []
    axes = np.vstack([directions(), *[np.asarray(g['axes']) for g, _ in optics.values()]])
    starts = [row for base in nuisance_variants(choice, primary) for row in seeds(choice, base, particle, axes)]
    tried = []
    output = []
    for _, _, base, vertex, path in sorted(starts, key=lambda row: (-row[1], -row[0])):
        if any(np.linalg.norm(path[:3] - previous[:3]) < .08 and path[3:6] @ previous[3:6] > .955
               for previous in tried):
            continue
        tried.append(path)
        fit = optimize(choice, base, vertex, particle, path)
        if fit is not None:
            fit['label'] = 'backward_' + fit['label']
            fit['_replaced_shapes'] = base.get('_replaced_shapes', ())
            if fit['count'] == 2:
                output.append(fit)
            elif fit['_kept'] == ((1,),):
                returned = wall_return(choice, fit, pending_groups=((3,),))
                if returned is not None and returned['count'] == 2:
                    returned.update(branch_particle=fit['branch_particle'], branch_path=fit['branch_path'],
                                    _replaced_shapes=fit['_replaced_shapes'])
                    output.append(returned)
        if len(tried) == 3:
            break
    return output
