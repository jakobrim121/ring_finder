"""Test for a discrete late bend on an already measured charged trajectory."""

from dataclasses import replace

import numpy as np

from simultaneous_turns import point


def measured_arc(rows, leader, incoming, minimum):
    from beam_window_light import Window
    from entrance_track import Aperture
    from linked_pion_tracks import archived_paths
    from replace_prompt_pulse import direct_paths
    from source import trajectory

    transport = leader.get('_transport')
    if transport is None or tuple(transport[0]) != (incoming, incoming):
        return None
    groups = leader.get('_kept', leader['_template'].core_groups)
    if (len(groups) != leader['count'] or not any(1 in g for g in groups)
            or not any(3 in g for g in groups)):
        return None
    if leader['count'] == 3:
        geometry = direct_paths(leader)
        if not any(c >= 5 and geometry.get(c, (None,))[0] in ('pion', 'proton') for g in groups for c in g):
            return None
    paths = archived_paths(leader)
    if len(paths) != 2:
        return None
    first, tail = (path for _, path in paths)
    latest = trajectory(tail, np.ones(1))[1][0]
    if (abs(first[2] - Aperture().z) > .012 or first[5] < .90
            or np.linalg.norm(first[:2]) > .001 * Window().radius
            or tail[9] * tail[10] < .28 or latest @ tail[3:6] > np.cos(np.deg2rad(4.))):
        return None
    if min(n['gate_pmt_support'] for n,g in zip(leader['neighborhoods'],groups,strict=True)
           if any(c in g for c in (1,3))) < 2. * minimum:
        return None
    candidates = [r for r in rows if r['count'] == 2 and '_transport' in r
                  and tuple(r['_transport'][0]) == tuple(transport[0])
                  and np.array_equal(r['_transport'][1], transport[1])]
    return first, tail, latest, candidates


def seeds(choice, first, tail, latest, source, particle, soft):
    from charge_probe import charge_state
    from charge_starts import recoil_start
    from finite_chains import factory
    from material import material
    from value_only_receiver import kernel
    from wcte.counting import track_counting

    species = (particle,) * 3
    water = material(particle)
    minimum = .001 * water['margin_mm']
    length = tail[9] * tail[10]
    direction = tail[3:6]
    change = latest - (latest @ direction) * direction
    model = factory(choice.event, choice.model.bg, species, 4)
    offset = soft[0].sum(1)
    cutoff = track_counting.get().merge_cosine
    candidates = []
    for fraction in (.26, .36, .46, .56, .66, .76):
        remaining = tail[9] - length * fraction
        if remaining < minimum:
            continue
        middle = tail[3:].copy()
        middle[3:6] = 0.
        middle[7] *= fraction
        energy = float(water['energy_at'](1000. * remaining))
        if not np.isfinite(energy):
            continue
        for bend in (.9, 1.25, 1.65, 2.15):
            axis = direction + bend * change
            axis /= np.linalg.norm(axis)
            if axis @ direction >= cutoff:
                continue
            for share in (.80, .91, .99):
                ran = .001 * float(water['range_at'](share * energy))
                if not np.isfinite(ran) or ran < minimum:
                    continue
                extent = min(.996, length * (1. - fraction) / ran)
                exit_leg = np.r_[axis, np.zeros(3), ran, extent, tail[11]]
                hypothesis = np.r_[first, middle, exit_leg, source[-2:]]
                if model.hardware_margin(hypothesis) <= 1.e-6:
                    continue
                start = recoil_start(model, hypothesis)
                if start is None or model.hardware_margin(start) <= 1.e-6:
                    continue
                _, field, _ = charge_state(model, start, integrate=kernel)
                score = choice.model.obs.score(field + offset, choice.model.ix)[0]
                candidates.append((score, start))
    chosen = []
    for _, start in sorted(candidates, key=lambda row: -row[0]):
        span = start[18] * start[19]
        axis = start[21:24]
        if any(abs(span - length) < .035 and axis @ old > .997 for length, old in chosen):
            continue
        chosen.append((span, axis))
        yield start
        if len(chosen) == 4:
            break


def mobile_forecast(choice, old, new):
    from causal_track_geometry import refit
    from intervening_hadron_tracks import AperturePath
    from receiver_geometry_holdout import ReceiverLikelihood, receiver_folds

    likelihood = ReceiverLikelihood(choice)
    model = choice.model
    folds = receiver_folds(model.active, model.pos)
    template = replace(old['_template'], amplitudes=old['_rates'].sum(0))
    original = choice.receiver_weights
    gains = []
    try:
        for fold in np.unique(folds):
            held = folds == fold
            choice.receiver_weights = (~held).astype(float)
            reference = choice.fit(template, initial_clocks=old['clocks'], iterations=24)
            alternate = refit(choice, new, 'inelastic', emission_times=True,
                              material_chart=AperturePath, iterations=22)
            if reference is None or alternate is None or alternate['count'] != 3:
                return None
            difference = (likelihood(alternate)[held] - likelihood(reference)[held]).sum(0)
            gains.append(float(difference @ np.array([2., 2. * choice.time_weight])))
    finally:
        choice.receiver_weights = original
    return gains


def predicts_distinct_tracks(choice, incumbent, candidate, scale):
    from calibrated_receiver_review import module_likelihood_difference, photocathode_forecast
    from expected_dice import partition
    from photon_partition import photon_numbers
    from within_module_pattern import difference

    gain = point(candidate, choice.event) - point(incumbent, choice.event)
    delta_q, delta_t, evidence = module_likelihood_difference(choice, incumbent, candidate)
    if (gain < 4. * scale or evidence.sum() - evidence.max(initial=0.) < 2. * scale
            or delta_q.sum() <= 0. or delta_t.sum() <= 0.):
        return None
    ids = choice.event.pmt_ids
    cap = np.minimum(choice.q, 2.)
    photons = photon_numbers(choice.q)
    old, new = (partition(row['fractions']['prompt'], photons, cap, ids)[:, 1:]
                for row in (incumbent, candidate))
    before, after = old.sum(1), new.sum(1)
    pooled = 2. * (cap @ np.minimum(before, after)) / max(1.e-12, cap @ (before + after))
    exclusive = cap @ np.maximum(0., 2. * new - after[:, None])
    entrance = (cap @ np.minimum(old[:, 0], new[:, 0])) / max(1.e-12, cap @ old[:, 0])
    minimum = choice.minimum
    if (pooled < .95 or entrance < .80 or min(exclusive) < minimum
            or min(r['gate_pmt_support'] for r in candidate['neighborhoods']) < 2. * minimum):
        return None
    measured = difference(choice, incumbent, candidate)
    if measured is None:
        return None
    q, joint = measured
    local = 2. * ((1. - choice.time_weight) * q + choice.time_weight * joint)
    if local.sum() - local.max(initial=0.) <= scale:
        return None
    prediction = photocathode_forecast(choice, incumbent, candidate, evidence.sum())
    if min(prediction) <= scale:
        return None
    mobile = mobile_forecast(choice, incumbent, candidate)
    if mobile is None or min(mobile) <= np.log(2.) or sum(mobile) <= 2. * scale:
        return None
    return dict(gain=float(gain), pooled_charge_dice=float(pooled), entrance_retention=float(entrance),
                exclusive_capped_pe=exclusive.tolist(), receiver_forecast=prediction.tolist(),
                refitted_module_forecast=mobile)


def compare(choice, rows, incoming):
    from beam_window_light import crosses_hardware
    from causal_track_geometry import refit
    from intervening_hadron_tracks import AperturePath
    from linked_pion_tracks import archived_paths
    from receiver_dispersion import rescore
    from simultaneous_turns import fit_joint, nuisance

    if incoming not in ('pion', 'proton'):
        return []
    event = choice.event
    leader = max(rows, key=lambda row: point(row, event))
    if (leader['count'] not in (2, 3) or '_template' not in leader
            or leader.get('visible_charge_credit') or leader.get('resolved_ring_credit')
            or leader.get('electron_turn_posterior')):
        return []
    observed = measured_arc(rows, leader, incoming, choice.minimum)
    if observed is None:
        return []
    first, tail, latest, references = observed
    if not references:
        return []
    reference = max(references, key=lambda row: point(row, event))
    soft = nuisance(reference)
    if soft is None or soft[6]:
        return []
    species = (incoming,) * 3
    alternatives = []
    for start in seeds(choice, first, tail, latest, reference['_transport'][1], incoming, soft):
        geometry = fit_joint(choice, species, start, soft, 'inelastic', inelastic_chart=AperturePath)
        if geometry is None or geometry['count'] != 3:
            continue
        timed = refit(choice, geometry, 'inelastic', emission_times=True, material_chart=AperturePath,
                      iterations=28)
        if timed is None or timed['count'] != 3:
            continue
        if not any(crosses_hardware(path) for _, path in archived_paths(timed)):
            alternatives.append(timed)
    if not alternatives:
        return []
    scale = np.log(max(2, len(choice.q)))
    best = max(rescore(choice, alternatives), key=lambda row: point(row, event))
    proof = predicts_distinct_tracks(choice, leader, best, scale)
    if proof is None:
        return []
    return [dict(best, label='downstream_bend_' + best['label'], downstream_bend=proof)]
