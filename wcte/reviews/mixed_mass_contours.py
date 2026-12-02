"""Resolve two bright contours assigned to one forward charged lineage."""

from dataclasses import replace
from functools import lru_cache

import numpy as np

from intervening_hadron_tracks import AperturePath
from linked_pion_tracks import archived_paths
from simultaneous_turns import point


class ResolvedPath(AperturePath):
    def full(self, coordinates):
        from wcte.counting import track_counting

        x, jac, margin, gradient = super().full(coordinates)
        first, second = slice(3, 6), slice(12, 15)
        a, b = x[first], x[second]
        separation = track_counting.get().merge_cosine - 5.e-5 - a @ b
        return x, jac, np.r_[margin, separation], np.vstack([gradient, -(a @ jac[second] + b @ jac[first])])


@lru_cache(maxsize=1)
def scan_coordinates():
    from scipy.stats import qmc

    return qmc.Sobol(11, scramble=True, seed=20473).random_base2(10)


def starts(choice, donor, soft, particles):
    from charge_probe import charge_state
    from charge_starts import recoil_start
    from finite_chains import factory
    from joint_reaction import remainder
    from local_interaction import direction_chart
    from material import material
    from value_only_receiver import kernel
    from wcte.counting import track_counting

    path = [p for _, p in archived_paths(donor)]
    first, last = path[0], path[-1]
    total = sum(p[9] * p[10] for p in path)
    model = factory(choice.event, choice.model.bg, particles, 3)
    parent, child = (material(kind) for kind in particles)
    minimum = float(child['energy_at'](child['margin_mm'])) + 8.
    maximum = float(child['energy'][-1]) * .98
    offset = soft[0].sum(1)
    merge = track_counting.get().merge_cosine
    response = donor['_transport'][1][-2:]
    beam = np.array([0., 0., 1.])
    basis = direction_chart(last[3:6])
    ranked = []
    for z in scan_coordinates():
        entrance = 1.20 * z[0] * first[:2] + .068 * (z[1:3] - .5)
        if entrance @ entrance >= model.bounds[0][1] ** 2:
            continue
        blend = .20 + .70 * z[3]
        tangent = blend * first[3:6] + (1. - blend) * beam
        tangent[:2] += .09 * (z[4:6] - .5)
        tangent /= np.linalg.norm(tangent)
        length = max(.015, total * (.13 + .93 * z[6]))
        ran = first[9] * (.86 + .31 * z[7])
        if not length < ran <= model.bounds[9][1]:
            continue
        available = float(parent['energy_at'](1000. * (ran - length)))
        upper = min(maximum, available) if np.isfinite(available) else 0.
        if upper <= minimum:
            continue
        phi = 2. * np.pi * z[8]
        tilt = np.radians(6. + 33. * z[9] ** 1.6)
        axis = np.cos(tilt) * last[3:6] + np.sin(tilt) * (np.array([np.cos(phi), np.sin(phi)]) @ basis)
        if axis @ tangent > merge:
            continue
        energy = minimum * (upper / minimum) ** z[10]
        after = .001 * float(child['range_at'](energy))
        span = min(.989 * after, max(.05, (total - length) * (.62 + .70 * z[3])))
        if not 0. < span < after:
            continue
        origin = np.r_[entrance, first[2]]
        head = np.r_[origin, tangent, np.zeros(3), ran, length / ran, first[11]]
        tail = np.r_[origin + length * tangent, axis, np.zeros(3), after, span / after, last[11]]
        if not remainder(particles[0], head, [(particles[1], tail)]) >= 0.:
            continue
        x = np.r_[head, tail[3:], response]
        if model.hardware_margin(x) <= 1.e-6:
            continue
        _, prediction, _ = charge_state(model, x, integrate=kernel)
        score = model.obs.score(prediction + offset, model.ix)[0]
        if np.isfinite(score):
            ranked.append((score, x))
    kept = []
    for _, x in sorted(ranked, key=lambda item: -item[0]):
        length = x[9] * x[10]
        if any(abs(length - earlier) < .092 and axis @ x[12:15] > .989 for earlier, axis in kept):
            continue
        fixed = recoil_start(model, x)
        if fixed is None or model.hardware_margin(fixed) <= 1.e-6:
            continue
        kept.append((length, x[12:15]))
        yield fixed
        if len(kept) == 3:
            break


def donor_tracks(choice, ranked, incoming, scale):
    from entrance_track import Aperture

    leader = ranked[0]
    best = point(leader, choice.event)
    port = Aperture()
    donors = {}
    for row in ranked:
        if best - point(row, choice.event) > 6. * scale:
            break
        transport = row.get('_transport')
        if (transport is None or not 2 <= len(transport[0]) <= 3
                or any(kind != incoming for kind in transport[0]) or row['count'] not in (1, 2, 3)):
            continue
        paths = [p for _, p in archived_paths(row)]
        first = paths[0]
        length = sum(p[9] * p[10] for p in paths)
        if abs(first[2] - port.z) <= .012 and first[5] >= .92 and length >= .35:
            donors.setdefault(row['count'] > 1, row)
    return tuple(donors.values()) if len(donors) == 2 else ()


def measured_evidence(choice, old, new, scale):
    from calibrated_receiver_review import interleaving, profile
    from within_module_pattern import measure

    q = new['charge_by_module'] - old['charge_by_module']
    t = new['joint_by_module'] - old['joint_by_module'] - q
    raw = 2. * (q + choice.time_weight * t)
    gain = point(new, choice.event) - point(old, choice.event)
    if (gain < 5. * scale or raw.sum() - raw.max(initial=0.) < 4. * scale
            or q.sum() <= 3. * scale or t.sum() < -.20 * q.sum()):
        return None
    cap = np.minimum(choice.q, 2.)
    old_ring, pieces = old['fractions']['prompt'][:, 1], new['fractions']['prompt'][:, 1:]
    total = pieces.sum(1)
    pooled = 2. * (cap @ np.minimum(old_ring, total)) / (cap @ (old_ring + total))
    exclusive = cap @ np.maximum(0., 2. * pieces - total[:, None])
    if (pooled < .95 or min(exclusive) < 3. * choice.minimum
            or min(r['gate_pmt_support'] for r in new['neighborhoods']) < 3. * choice.minimum):
        return None
    before, after = (measure(choice, model) for model in (old, new))
    if before is None or after is None:
        return None
    charge, marked = np.subtract(after, before)
    pattern = 2. * ((1. - choice.time_weight) * charge + choice.time_weight * marked)
    if pattern.sum() - pattern.max(initial=0.) <= 2. * scale:
        return None
    active = choice.model.active
    masks = interleaving(choice.model), (active // 100 + active % 100) % 2
    held = raw.sum() + profile(choice, new, masks) - profile(choice, old, masks)
    if min(held) <= 3. * scale:
        return None
    return dict(gain=float(gain), charge_gain=float(q.sum()), conditional_time_gain=float(t.sum()),
                pooled_overlap=float(pooled), exclusive_capped_pe=exclusive.tolist(), receiver_forecast=held.tolist())


def referee(choice, leader, donor, direct, selected, scale):
    from causal_track_geometry import refit
    from indirect_light import extend
    from receiver_geometry_holdout import ReceiverLikelihood, receiver_folds
    from within_module_pattern import measure

    likelihood = ReceiverLikelihood(choice)
    folds = receiver_folds(choice.model.active, choice.model.pos)
    template = replace(leader['_template'], amplitudes=leader['_rates'].sum(0))
    weight = np.array([2., 2. * choice.time_weight])
    original = choice.receiver_weights
    cap = np.minimum(choice.q, 2.)
    absolute, scenes = [], []
    try:
        for fold in np.unique(folds):
            held = folds == fold
            choice.receiver_weights = (~held).astype(float)
            fixed = choice.fit(template, initial_clocks=leader['clocks'], iterations=24)
            same_mass = refit(choice, donor, 'inelastic', emission_times=True,
                              material_chart=AperturePath, iterations=24)
            mixed = refit(choice, direct, 'inelastic', emission_times=True,
                          material_chart=ResolvedPath, iterations=24)
            if fixed is None or same_mass is None or mixed is None or mixed['count'] != 2:
                return None
            if '_wall_return_start' in selected:
                mixed = extend(choice, mixed)
                if mixed is None or mixed['count'] != 2:
                    return None
            prompt = held[choice.model.ix]
            before, after = (row['fractions']['prompt'][prompt, 1:] for row in (selected, mixed))
            overlap = 2. * (cap[prompt] @ np.minimum(before, after))
            mass = cap[prompt] @ (before + after)
            if np.any(overlap <= .85 * mass):
                return None
            fitted = likelihood(mixed)[held].sum(0)
            rivals = [likelihood(row)[held].sum(0) for row in (fixed, same_mass)]
            absolute.append(float(min((fitted - row) @ weight for row in rivals)))
            scenes.append((np.unique(choice.model.active[held] // 100), mixed, fixed, same_mass))
    finally:
        choice.receiver_weights = original
    if sum(absolute) <= 2. * scale:
        return None
    # Condition on each withheld module's total signal to test the
    # distribution across its photocathodes independently of light yield.
    conditioned = []
    for modules, *models in scenes:
        profiles = [measure(choice, row) for row in models]
        if any(pair is None for pair in profiles):
            return None
        modules = modules[modules < len(profiles[0][0])]
        scores = [2. * ((1. - choice.time_weight) * charge[modules].sum() + choice.time_weight * joint[modules].sum())
                  for charge, joint in profiles]
        conditioned.append(float(scores[0] - max(scores[1:])))
    if min(conditioned) < -np.log(2.) or sum(value > scale for value in conditioned) < 2 or sum(conditioned) <= 4. * scale:
        return None
    return dict(raw=absolute, conditioned=conditioned)


def compare(choice, rows, incoming):
    from beam_window_light import crosses_hardware
    from causal_track_geometry import refit
    from indirect_light import extend
    from receiver_dispersion import rescore
    from simultaneous_turns import fit_joint, nuisance
    from track_coordinates import coarse_search

    if incoming not in ('proton', 'pion') or not rows:
        return []
    leader = max(rows, key=lambda row: point(row, choice.event))
    if (leader['count'] != 1 or '_template' not in leader or leader.get('resolved_ring_credit')
            or leader.get('visible_charge_credit') or leader['neighborhoods'][0]['gate_pmt_support'] < 8. * choice.minimum):
        return []
    scale = np.log(max(2, len(choice.q)))
    ranked = sorted(rows, key=lambda row: -point(row, choice.event))
    donors = donor_tracks(choice, ranked, incoming, scale)
    particles = incoming, 'pion' if incoming == 'proton' else 'proton'
    alternatives = []
    for donor in donors:
        soft = nuisance(donor)
        if soft is None or soft[6]:
            continue
        for seed in starts(choice, donor, soft, particles):
            # The broad search can use a reduced receiver set. At this late
            # comparison, several nearby basins differ between those receivers.
            previous = coarse_search.set(None)
            try:
                fit = fit_joint(choice, particles, seed, soft, 'inelastic', inelastic_chart=ResolvedPath)
            finally:
                coarse_search.reset(previous)
            if fit is None or fit['count'] != 2:
                continue
            direct = refit(choice, fit, 'inelastic', emission_times=True, material_chart=ResolvedPath, iterations=30)
            if (direct is None or direct['count'] != 2
                    or any(crosses_hardware(p) for _, p in archived_paths(direct))):
                continue
            for candidate in rescore(choice, [r for r in (direct, extend(choice, direct)) if r is not None and r['count'] == 2]):
                if point(candidate, choice.event) - point(leader, choice.event) >= 5. * scale:
                    alternatives.append((candidate, donor, direct))
            if alternatives:
                break
    for row, donor, direct in sorted(alternatives, key=lambda item: -point(item[0], choice.event)):
        proof = measured_evidence(choice, leader, row, scale)
        if proof is None:
            continue
        mobile = referee(choice, leader, donor, direct, row, scale)
        if mobile is not None:
            proof.update(particles=particles, refitted_module_forecast=mobile)
            return [dict(row, label='mixed_mass_contours_' + row['label'], mixed_mass_contours=proof)]
    return []
