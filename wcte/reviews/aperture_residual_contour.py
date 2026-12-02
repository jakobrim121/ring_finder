"""Find an independently illuminated finite track through the beam aperture."""

import numpy as np

from beam_window_light import Window, crosses_hardware
from inelastic_path import InelasticPath


class WaterSideBirth(InelasticPath):
    """Keep the path inside the surveyed opening through the flange."""

    def full(self, coordinates):
        x, jacobian, margin, derivative = super().full(coordinates)
        window = Window()
        radius = .001 * window.radius - .00005
        thickness = max(0., .001 * (window.z + window.flange_thickness) - x[2])
        normal = max(.05, x[5])
        end = x[:2] + thickness * x[3:5] / normal
        slope = jacobian[:2] + thickness * jacobian[3:5] / normal
        if x[5] > .05:
            slope -= thickness * x[3:5, None] * jacobian[5] / normal**2
        margins = np.r_[margin, x[5] - .05, radius**2 - x[:2] @ x[:2], radius**2 - end @ end]
        gradients = np.vstack([derivative, jacobian[5], -2. * x[:2] @ jacobian[:2], -2. * end @ slope])
        return x, jacobian, margins, gradients


def ridges(choice, fraction):
    from branch_emission import directions, scan
    from module_point_vertices import measure
    from terminal_residual import OPENINGS
    from timed_charged_light import projected_aperture
    from wctering.seeding.coherent_timing import C, N_GROUP

    measured = measure(choice.event, fraction)
    if measured is None:
        return []
    vertices, temporal, relative, clocks = measured
    model = choice.model
    axes = directions()
    weight = np.minimum(choice.q, 2.) * fraction
    used = []
    proposals = []
    for j in np.argsort(-(temporal + .5 * relative)):
        origin = vertices[j]
        if any(np.linalg.norm(origin - old) < .21 for old in used):
            continue
        if len(used) == 4:
            break
        used.append(origin)
        delta = model.pos - 1000. * origin
        distance = np.maximum(1., np.linalg.norm(delta, axis=1))
        rays = delta / distance[:, None]
        incidence = -np.einsum('ij,ij->i', rays, model.normals)
        exposure = projected_aperture(incidence[:, None])[:, 0] / (distance**2 + 10000.)
        exposure /= max(exposure.sum(), 1.e-30)
        flight = (N_GROUP / C) * distance[model.ix]
        corrected = choice.selection.time - flight - clocks[j]
        hit = weight * np.exp(-.5 * (corrected / 2.5)**2)
        if hit.sum() < choice.minimum:
            continue
        seen = np.bincount(model.ix, weights=hit, minlength=len(model.active))
        expected = exposure * hit.sum()
        variance = np.maximum(.04, expected)
        merit, _ = scan(rays, exposure, (seen - expected) / variance, 1. / variance, axes, np.cos(OPENINGS))
        for flat in np.argsort(-merit.ravel())[:6]:
            i, k = np.unravel_index(flat, merit.shape)
            angle = np.arccos(np.clip(rays @ axes[i], -1., 1.)) - OPENINGS[k]
            selected = abs(angle) < .095
            local = hit * selected[model.ix]
            by_module = np.bincount(choice.event.pmt_ids // 100, weights=local)
            if local.sum()**2 < 3. * (by_module @ by_module) or np.count_nonzero(local > .20) < choice.minimum:
                continue
            shape = np.exp(-.5 * (angle[model.ix] / .095)**2 - .5 * (corrected / 2.5)**2)
            proposals.append((float(local.sum() - expected[selected].sum()), origin, axes[i], OPENINGS[k], shape))
    return sorted(proposals, key=lambda row: -row[0])[:3]


def crossing(origin, axis):
    window = Window()
    if axis[2] < .24:
        return None
    z = .001 * (window.z + window.thickness)
    point = origin + (z - origin[2]) * axis / axis[2]
    radius = .001 * window.radius
    norm = np.linalg.norm(point[:2])
    if norm > 2. * radius:
        return None
    point[:2] *= min(1., .90 * radius / max(1.e-20, norm))
    return point


def paired_ridges(choice, background):
    from receiver_geometry_holdout import receiver_folds

    model = choice.model
    parts = receiver_folds(model.active, model.pos, 2)[model.ix]
    proposals = [ridges(choice, np.where(parts == k, background, 0.)) for k in (0, 1)]
    weights = np.minimum(choice.q, 2.) * background
    pairs = []
    for first in proposals[0]:
        for second in proposals[1]:
            a, b = weights * first[-1], weights * second[-1]
            common = np.minimum(a, b).sum()
            agreement = 2. * common / max(1.e-20, a.sum() + b.sum())
            if common < 4. * choice.minimum or agreement < .85:
                continue
            for _, origin, axis, opening, _ in (first, second):
                point = crossing(origin, axis)
                if point is not None:
                    pairs.append((common * agreement, point, axis, opening))
    return sorted(pairs, key=lambda row: -row[0])[:2]


def retained_scene(row):
    from matched_elastic_light import matched_light
    from matched_light_fields import counted

    soft, columns = matched_light(dict(row, _kept=()), replace_all=True, regenerate_wall=True, retained_columns=True)
    indices = {int(old): new for new, old in enumerate(columns)}
    groups = counted(row)
    if not all(c in indices for group in groups for c in group):
        return None
    shifted = tuple(tuple(indices[c] for c in group) for group in groups)
    return (*soft[:6], shifted, soft[7])


def starts(choice, old, soft, proposals):
    from charge_starts import allowed_chord
    from material import material
    from physical_pulse import wavefront

    model = choice.model
    diffuse = old['_rates'][:, 0]
    common = diffuse + soft[0].sum(1)
    residual = np.minimum(choice.q, 2.) * old['fractions']['prompt'][:, 0]
    best = []
    for _, point, axis, opening in proposals:
        chord = allowed_chord(point, axis)
        if chord is None or chord[0] > .001:
            continue
        for species in ('pion', 'proton'):
            water = material(species)
            speed = min(.997, 1. / (water['index'] * np.cos(opening)))
            energy = water['mass'] * (1. / np.sqrt(1. - speed**2) - 1.)
            margin = float(water['energy_at'](water['margin_mm']))
            energies = np.unique(np.clip(energy * np.array([.92, 1.08, 1.24]), margin + 6., .994 * water['energy'][-1]))
            for kinetic in energies:
                ran = .001 * float(water['range_at'](kinetic))
                for target in (.045, .085, .15, .23):
                    length = min(target, .99 * chord[1], .996 * ran)
                    if length < .020:
                        continue
                    path = np.r_[point, axis, np.zeros(3), ran, length / ran, np.log(.042)]
                    if crosses_hardware(path):
                        continue
                    _, light, _ = wavefront(model.pos, model.normals, path, species, order=5)
                    field = model.response * light.sum(0)
                    signal = field[model.ix]
                    support = residual @ (signal / (signal + diffuse[model.ix] + .03))
                    if support >= choice.minimum:
                        value = model.obs.score(common + field, model.ix)[0]
                        parameters = np.r_[path, np.log(model.response), np.log(max(1., diffuse.sum()))]
                        best.append((value, species, parameters))
    tried = set()
    for _, species, parameters in sorted(best, key=lambda row: -row[0]):
        if species not in tried:
            tried.add(species)
            yield species, parameters


def independent_gain(choice, old, new, before, threshold):
    from calibrated_receiver_review import module_likelihood_difference, photocathode_forecast
    from expected_dice import partition
    from photon_partition import photon_numbers
    from simultaneous_turns import point
    from visible_charge_comparison import added_ring
    from within_module_pattern import difference

    gain = point(new, choice.event) - point(old, choice.event)
    if gain < threshold:
        return None
    charge, timing, raw = module_likelihood_difference(choice, old, new)
    if charge.sum() <= 0. or timing.sum() <= 0. or raw.sum() - raw.max(initial=0.) <= threshold:
        return None
    event = choice.event
    part = partition(new['fractions']['prompt'], photon_numbers(choice.q), np.minimum(choice.q, 2.), event.pmt_ids)
    extra = added_ring(before, part, choice.q, event.pmt_ids // 100)
    if (extra['index'] != 0 or extra['weakest_retention'] < .95 or extra['fresh_share'] < .85
            or extra['effective_modules'] < 4. or extra['fresh_capped_pe'] < 2. * choice.minimum
            or extra['fresh_dominant_pmts'] < choice.minimum or new['neighborhoods'][0]['gate_pmt_support'] < 2. * choice.minimum):
        return None
    pattern = difference(choice, old, new)
    if pattern is None:
        return None
    dq, dj = pattern
    local = 2. * ((1. - choice.time_weight) * dq + choice.time_weight * dj)
    if local.sum() - local.max(initial=0.) <= threshold or (dj - dq).sum() <= 0.:
        return None
    held = photocathode_forecast(choice, old, new, raw.sum())
    if min(held) <= threshold:
        return None
    return dict(extra,score_gain=float(gain),receiver_forecast=held.tolist())


def compare(choice, rows, particle):
    from causal_track_geometry import refit
    from expected_dice import partition
    from photon_partition import photon_numbers
    from receiver_dispersion import rescore
    from simultaneous_turns import fit_joint, point

    if particle not in ('pion', 'proton'):
        return []
    old = max(rows, key=lambda row: point(row, choice.event))
    if old['count'] not in (1, 2, 3) or old.get('electron_turn_posterior') or '_template' not in old:
        return []
    cap = np.minimum(choice.q, 2.)
    before = partition(old['fractions']['prompt'], photon_numbers(choice.q), cap, choice.event.pmt_ids)
    if cap @ before[:, 0] < 4. * choice.minimum:
        return []
    soft = retained_scene(old)
    if soft is None:
        return []
    nominate = paired_ridges(choice, before[:, 0])
    if not nominate:
        return []
    best = []
    for species, start in starts(choice, old, soft, nominate):
        result = fit_joint(choice, (species,), start, soft, 'inelastic', inelastic_chart=WaterSideBirth)
        if result is None or result['count'] != old['count'] + 1:
            continue
        adjusted = refit(choice, result, 'inelastic', emission_times=True, material_chart=WaterSideBirth, iterations=36)
        forms = [r for r in (result, adjusted) if r is not None and r['count'] == old['count'] + 1
                 and not crosses_hardware(r['_transport'][1][:12])]
        best.extend(rescore(choice, forms))
    threshold = np.log(max(2, len(choice.q)))
    for fitted in sorted(best, key=lambda row: -point(row, choice.event)):
        proof = independent_gain(choice, old, fitted, before, threshold)
        if proof is not None:
            return [dict(fitted, label='aperture_residual_' + fitted['label'], aperture_residual_evidence=proof)]
    return []
