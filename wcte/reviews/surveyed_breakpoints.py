"""Resolve a bright additional bend close to a measured three-section beam."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def search_points():
    from scipy.stats import qmc

    return qmc.Sobol(15, scramble=True, seed=2079).random_base2(10)


def starts(choice, incumbent, records, incoming, measured):
    from charge_probe import charge_state
    from charge_starts import recoil_start
    from entrance_track import Aperture
    from finite_chains import factory
    from local_interaction import direction_chart
    from material import material
    from value_only_receiver import kernel

    aperture = Aperture()
    water = material(incoming)
    model = factory(choice.event, choice.model.bg, (incoming,) * 4, 3)
    origin = measured[0][:3]
    axes = np.stack([p[3:6] for p in measured])
    frames = np.stack([direction_chart(axis) for axis in axes])
    sites = [site[1] for r in records for _, site in r.get('_shower_sites', ())
             if -.2 <= site[1] @ axes[-1] <= .95]
    if not sites:
        return []
    directions = []
    for site in sites:
        if all(site @ other < .993 for other in directions):
            directions.append(site)
    directions = directions[:4]
    tail_frames = [direction_chart(axis) for axis in directions]
    span = np.array([p[9] * p[10] for p in measured])
    energy = float(water['energy_at'](measured[0][9] * 1000.))
    cutoff = float(water['energy_at'](water['margin_mm']))
    width = float(measured[0][11])
    log_gain = incumbent['_transport'][1][-2]
    log_sky = np.log(max(1., incumbent['_rates'][:, 0].sum()))
    trials = []
    for i, point in enumerate(search_points()):
        xy = origin[:2] + .030 * (point[:2] - .5)
        xy *= min(1., .999 * aperture.radius / max(1.e-10, np.linalg.norm(xy)))
        angular = (point[2:8].reshape(3, 2) - .5) * np.array([.06, .44, .34])[:, None]
        head = axes + np.einsum('ij,ijk->ik', angular, frames)
        head /= np.linalg.norm(head, axis=1)[:, None]
        j = i % len(directions)
        tail = directions[j] + .94 * (point[8:10] - .5) @ tail_frames[j]
        directions4 = np.vstack([head, tail / np.linalg.norm(tail)])
        lengths = [span[0] * (.67 + .78 * point[10]),
                   max(.035, span[1] * (.45 + 2.9 * point[11])),
                   max(.065, span[2] * (.40 + .82 * point[12])),
                   .045 + .25 * point[13]]
        remaining = max(cutoff + 25., energy + 125. * (point[14] - .32))
        legs = []
        for j, (axis, length) in enumerate(zip(directions4, lengths, strict=True)):
            if remaining <= cutoff + 1.:
                break
            ran = .001 * float(water['range_at'](remaining))
            if ran < length:
                break
            legs.append(np.r_[axis, np.zeros(3), ran, length / ran, width])
            remaining = float(water['energy_at'](1000. * (ran - length)))
            if j == 2:
                # Allow kinetic energy transfer at the final interaction.
                remaining = cutoff + .72 * (remaining - cutoff)
        if len(legs) != 4:
            continue
        x = np.r_[xy, aperture.z, *legs, log_gain, log_sky]
        if model.hardware_margin(x) > 1.e-6:
            trials.append((charge_state(model, x, integrate=kernel)[0], x))
    selected = []
    measurements = []
    for _, x in sorted(trials, key=lambda pair: -pair[0]):
        duration = x[9:-2:9] * x[10:-2:9]
        if any(np.linalg.norm(duration - t) < .04 and x[-11:-8] @ axis > .97
               for t, axis in measurements):
            continue
        initial = recoil_start(model, x)
        if initial is not None and model.hardware_margin(initial) > 1.e-6:
            measurements.append((duration, x[-11:-8]))
            selected.append(initial)
        if len(selected) == 8:
            break
    return selected


def qualifies(choice, incumbent, row):
    from expected_dice import partition
    from photon_partition import photon_numbers
    from simultaneous_turns import point

    if row['count'] != 4:
        return False
    dq = row['charge_by_module'] - incumbent['charge_by_module']
    dj = row['joint_by_module'] - incumbent['joint_by_module']
    gain = 2. * (.65 * dq + .35 * dj)
    log_hits = np.log(max(2, len(choice.q)))
    advantage = point(row, choice.event) - point(incumbent, choice.event)
    if (advantage < 8. * log_hits or advantage - gain.max(initial=0.) < 4. * log_hits
            or dq.sum() <= 0. or dj.sum() <= 0.):
        return False
    cap = choice.q
    ids = choice.event.pmt_ids
    photons = photon_numbers(choice.model.q)
    old, new = (partition(r['fractions']['prompt'], photons, cap, ids) for r in (incumbent, row))
    recovered = cap * np.maximum(0., old[:, 0] - new[:, 0])
    if recovered.sum() < 4. * choice.minimum or np.count_nonzero(recovered > .8) < 2. * choice.minimum:
        return False
    before = cap[:, None] * old[:, 1:]
    retained = np.minimum(before, (cap * (1. - new[:, 0]))[:, None]).sum(0)
    if np.any(retained < .96 * before.sum(0)):
        return False
    region = np.bincount(choice.modules[choice.model.ix], weights=recovered, minlength=len(gain)) >= 1.
    return bool(np.count_nonzero(region) >= 6 and gain[region].sum() > 0.)


def compare(choice, incumbent, records, incoming):
    if (incoming not in ('pion', 'proton') or incumbent['count'] != 3
            or incumbent.get('electron_turn_posterior') or incumbent.get('resolved_ring_credit')
            or '_transport' not in incumbent or not incumbent.get('_shower_sites')):
        return []
    particles, x = incumbent['_transport']
    if particles != (incoming,) * 3:
        return []
    residual = choice.q * incumbent['fractions']['prompt'][:, 0]
    if residual.sum() < 6. * choice.minimum or np.count_nonzero(residual > .8) < 4. * choice.minimum:
        return []

    from beam_window_light import crosses_hardware
    from chain_sources import paths
    from entrance_track import Aperture
    from indirect_light import extend
    from receiver_dispersion import rescore
    from simultaneous_turns import fit_joint, point

    measured = tuple(p for p, _ in paths(x[:-2]))
    aperture = Aperture()
    first = measured[0]
    if (abs(first[2] - aperture.z) > .006 or np.linalg.norm(first[:2]) > aperture.radius
            or first[5] < .92 or measured[2][9] * measured[2][10] < .25):
        return []
    # This candidate explains the late optical site by connected charged light.
    # Compare the resulting full detector fit before replacing the old history.
    field = np.empty((len(choice.model.pos), 0))
    groups = np.empty(0, dtype=int)
    soft = field, field, groups, groups, {}, 0, (), field.T
    good = []
    for start in starts(choice, incumbent, records, incoming, measured):
        trial = fit_joint(choice, (incoming,) * 4, start, soft, False)
        if (trial is None or trial['count'] != 4
                or any(crosses_hardware(p) for p, _ in paths(trial['parameters'][:-2]))):
            continue
        alternatives = (trial, extend(choice, trial))
        good.extend(r for r in rescore(choice, [r for r in alternatives if r is not None])
                    if qualifies(choice, incumbent, r))
        if good:
            break
    if not good:
        return []
    winner = max(good, key=lambda r: point(r, choice.event))
    return [dict(winner, label='surveyed_breakpoints_' + winner['label'])]
