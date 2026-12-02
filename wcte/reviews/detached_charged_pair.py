"""Resolve a detached secondary trajectory with a measured change of direction."""

from dataclasses import replace
from functools import lru_cache

import numpy as np

from connected_residual_pair import detached_model
from linked_pion_tracks import archived_paths
from simultaneous_turns import point
from source import trajectory


def retain_primary(row):
    template = row['_template']
    primary = slice(1, 3)
    phase = template.center[:, :2] + np.asarray(row['clocks'])[template.time_groups[:2]]
    modes = np.zeros(2, int)
    return row['_rates'][:, primary], phase, modes, modes, {}, 9, ((0,),), template.shapes[primary]


@lru_cache(maxsize=1)
def scan_coordinates():
    from scipy.stats import qmc

    return qmc.Sobol(12, scramble=True, seed=11525).random_base2(12)


def starts(choice, leader, endpoint, outgoing, soft):
    from charge_probe import charge_state
    from charge_starts import recoil_start
    from detached_emission import measured_origins
    from joint_reaction import remainder
    from local_interaction import direction_chart
    from material import material
    from value_only_receiver import kernel
    from wcte.counting import track_counting

    species = ('pion', 'pion')
    model = detached_model(choice.event, choice.model.bg, species, 3)
    parent_field = leader['_rates'][:, :3].sum(1)
    sites = [site for method in (True, False) for site, _ in measured_origins(choice, parent_field, (), triangulate=method)
             if .12 < np.linalg.norm(site - endpoint) < 1.22]
    if not sites:
        return
    water = material('pion')
    floor = float(water['energy_at'](water['margin_mm']))
    frame = direction_chart(outgoing[3:6])
    merge = track_counting.get().merge_cosine
    response = leader['_transport'][1][-2:]
    width = np.clip(outgoing[11], np.log(.009), np.log(.08))
    beam = np.array([0., 0., 1.])
    offset = soft[0].sum(1)
    ranked = []
    for z in scan_coordinates():
        origin = sites[min(len(sites) - 1, int(z[0] * len(sites)))].copy()
        origin += np.array([.22, .24, .42]) * (z[1:4] - .5)
        if np.linalg.norm(origin - endpoint) < .10:
            continue
        exit_axis = outgoing[3:6] + .52 * (z[4:6] - .5) @ frame
        exit_axis /= np.linalg.norm(exit_axis)
        blend = .15 + .68 * z[6]
        tangent = (1. - blend) * exit_axis + blend * beam + .57 * (z[7:9] - .5) @ frame
        tangent /= np.linalg.norm(tangent)
        if tangent @ exit_axis >= merge:
            continue
        energy = floor + 5. + 365. * z[9] ** 1.55
        ran = .001 * float(water['range_at'](energy))
        length = min(.95 * ran, .026 + .31 * z[10] ** 1.6)
        remaining = float(water['energy_at'](1000. * (ran - length)))
        if not np.isfinite(remaining) or remaining < floor + 8.:
            continue
        exit_energy = floor + 6. + (remaining - floor - 6.) * (.50 + .498 * z[11])
        exit_range = .001 * float(water['range_at'](exit_energy))
        exit_length = min(.996 * exit_range, .19 + .41 * z[10])
        first = np.r_[origin, tangent, np.zeros(3), ran, length / ran, width]
        second = np.r_[origin + length * tangent, exit_axis, np.zeros(3), exit_range, exit_length / exit_range, width]
        if remainder('pion', first, [('pion', second)]) < 0.:
            continue
        x = np.r_[first, second[3:], response]
        if model.hardware_margin(x) <= 1.e-6:
            continue
        _, rates, _ = charge_state(model, x, integrate=kernel)
        merit = model.obs.score(rates + offset, model.ix)[0]
        if np.isfinite(merit):
            ranked.append((merit, x))
    retained = []
    for _, x in sorted(ranked, key=lambda record: -record[0]):
        if any(np.linalg.norm(x[:3] - earlier[:3]) < .082 and x[12:15] @ earlier[12:15] > .984
               for earlier in retained):
            continue
        initial = recoil_start(model, x)
        if initial is None or model.hardware_margin(initial) <= 1.e-6:
            continue
        retained.append(initial)
        yield initial
        if len(retained) == 5:
            return


def smooth_controls(choice, pairs, soft):
    from simultaneous_turns import fit_joint

    for row in pairs[:3]:
        (_, first), (_, last) = archived_paths(row)
        _, direction, _, _ = trajectory(last, np.ones(1))
        bend = direction[0] - (direction[0] @ first[3:6]) * first[3:6]
        length = min(.995 * first[9], first[9] * first[10] + last[9] * last[10])
        for turn in (0., 1.):
            path = first.copy()
            path[6:9], path[10] = turn * bend, length / first[9]
            seed = np.r_[path, row['_transport'][1][-2:]]
            fit = fit_joint(choice, ('pion',), seed, soft, False, model_factory=detached_model)
            if fit is not None and fit['count'] == 2:
                yield fit


def compare_evidence(choice, leader, row, scale):
    from calibrated_receiver_review import module_likelihood_difference, photocathode_forecast
    from receiver_geometry_holdout import ReceiverLikelihood
    from within_module_pattern import difference

    charge, timing, evidence = module_likelihood_difference(choice, leader, row)
    gain = point(row, choice.event) - point(leader, choice.event)
    if (gain < 6. * scale or evidence.sum() - evidence.max(initial=0.) < 4. * scale
            or charge.sum() <= 3. * scale or timing.sum() < -.20 * charge.sum()):
        return None
    old, after = (fit['fractions']['prompt'][:, 1:] for fit in (leader, row))
    cap = np.minimum(choice.q, 2.)
    first = cap @ np.minimum(old[:, 0], after[:, -1]) / (cap @ old[:, 0])
    before, total = old.sum(1), after.sum(1)
    pooled = 2. * (cap @ np.minimum(before, total)) / (cap @ (before + total))
    exclusive = cap @ np.maximum(0., 2. * after - total[:, None])
    if (first < .75 or min(exclusive) < choice.minimum
            or min(r['gate_pmt_support'] for r in row['neighborhoods']) < 2. * choice.minimum):
        return None
    # The incoming geometry is held fixed while the detached source is
    # replaced. Test beam-dominated digits directly, including their times.
    likelihood = ReceiverLikelihood(choice)
    delta = (likelihood(row) - likelihood(leader))[choice.model.ix]
    beam = delta @ np.array([2., 2. * choice.time_weight])
    primary = old[:, 0]
    visible, exclusive_primary = beam[primary >= .5].sum(), beam[primary >= .75].sum()
    if visible <= 0. or exclusive_primary <= -scale:
        return None
    measured = difference(choice, leader, row)
    if measured is None:
        return None
    q, joint = measured
    pattern = 2. * ((1. - choice.time_weight) * q + choice.time_weight * joint)
    if pattern.sum() - pattern.max(initial=0.) <= 2. * scale:
        return None
    held = photocathode_forecast(choice, leader, row, evidence.sum())
    if min(held) <= 4. * scale:
        return None
    return dict(gain=float(gain), receiver_forecast=held.tolist(), primary_retention=float(first),
                primary_prediction=float(visible), primary_core_prediction=float(exclusive_primary),
                pooled_overlap=float(pooled), exclusive_capped_pe=exclusive.tolist())


def cross_validate(choice, leader, candidate, smooth, scale):
    from causal_track_geometry import refit
    from receiver_geometry_holdout import ReceiverLikelihood, receiver_folds
    from track_coordinates import Chart

    likelihood = ReceiverLikelihood(choice)
    model = choice.model
    folds = receiver_folds(model.active, model.pos)
    template = replace(leader['_template'], amplitudes=leader['_rates'].sum(0))
    weight = np.array([2., 2. * choice.time_weight])
    cap = np.minimum(choice.q, 2.)
    original = choice.receiver_weights
    change, null = [], []
    total_overlap, total_mass = np.zeros(3), np.zeros(3)
    try:
        for part in np.unique(folds):
            held = folds == part
            choice.receiver_weights = (~held).astype(float)
            previous = choice.fit(template, initial_clocks=leader['clocks'], iterations=24)
            continuous, split = (refit(choice, row, 'inelastic', emission_times=True, material_chart=Chart,
                                       iterations=30, model_factory=detached_model) for row in (smooth, candidate))
            if previous is None or continuous is None or split is None or continuous['count'] != 2 or split['count'] != 3:
                return None
            use = held[model.ix]
            before, after = (row['fractions']['prompt'][use, 1:] for row in (candidate, split))
            overlap = 2. * cap[use] @ np.minimum(before, after)
            mass = cap[use] @ (before + after)
            if np.any(overlap < (2. / 3.) * mass):
                return None
            total_overlap += overlap
            total_mass += mass
            evidence = [likelihood(row)[held].sum(0) @ weight for row in (previous, continuous, split)]
            change.append(float(evidence[2] - evidence[0]))
            null.append(float(evidence[2] - evidence[1]))
    finally:
        choice.receiver_weights = original
    if (np.any(total_overlap < .85 * total_mass) or min(null) <= scale
            or min(change) < -2. * scale or sum(change) <= 4. * scale):
        return None
    return dict(incumbent=change, continuous_pion=null, ring_overlap=(total_overlap / total_mass).tolist())


def compare(choice, rows, incoming):
    from beam_window_light import crosses_hardware
    from causal_track_geometry import refit
    from physical_pulse import flight_integral
    from receiver_dispersion import rescore
    from simultaneous_turns import fit_joint
    from track_coordinates import Chart, coarse_search
    from wctering.seeding.coherent_timing import C

    if incoming not in ('pion', 'proton') or not rows:
        return []
    leader = max(rows, key=lambda row: point(row, choice.event))
    transport = leader.get('_transport')
    paths = leader.get('_electron_paths', ())
    if (leader['count'] != 2 or '_template' not in leader or transport is None
            or transport[0] != (incoming,) or len(paths) != 1
            or leader.get('resolved_ring_credit') or leader.get('visible_charge_credit')
            or min(r['gate_pmt_support'] for r in leader['neighborhoods']) < 2. * choice.minimum):
        return []
    kept = leader.get('_kept', leader['_template'].core_groups)
    if len(kept) != 2 or 1 not in kept[0] or tuple(paths[0][0]) != tuple(kept[1]):
        return []
    scale = np.log(max(2, len(choice.q)))
    nominal = point(leader, choice.event)
    if not any(row['count'] == 3 and point(row, choice.event) >= nominal - 4. * scale
               and (row.get('branch_particle') == 'pion' or any(v[0] == 'pion' for v in row.get('_ridge_paths', {}).values()))
               for row in rows):
        return []
    parent = archived_paths(leader)[0][1]
    endpoint = trajectory(parent, np.ones(1))[0][0] / 1000.
    clock = flight_integral(incoming)
    ran = 1000. * parent[9]
    before = float(clock(ran) - clock(ran * (1. - parent[10]))) / C
    soft = retain_primary(leader)
    subset = coarse_search.set(None)
    try:
        pairs = []
        for seed in starts(choice, leader, endpoint, paths[0][1], soft):
            option = fit_joint(choice, ('pion', 'pion'), seed, soft, False, model_factory=detached_model)
            if option is not None and option['count'] == 3:
                pairs.append(option)
        pairs = sorted(rescore(choice, pairs), key=lambda row: -point(row, choice.event))
        competitive = [row for row in pairs if point(row, choice.event) >= nominal - scale][:4]
        controls = rescore(choice, list(smooth_controls(choice, competitive, soft)))
    finally:
        coarse_search.reset(subset)
    if not controls:
        return []
    continuous = max(controls, key=lambda row: point(row, choice.event))
    for pair in competitive:
        row = refit(choice, pair, 'inelastic', emission_times=True, material_chart=Chart,
                    iterations=35, model_factory=detached_model)
        if row is None or row['count'] != 3:
            continue
        geometry = archived_paths(row)
        if any(crosses_hardware(p) for _, p in geometry):
            continue
        gap = float(np.linalg.norm(geometry[0][1][:3] - endpoint))
        delay = float(row['clocks'][0] - row['clocks'][1] - leader['clocks'][0] - before)
        if gap < .10 or not 1000. * gap / C <= delay <= 3000. * gap / C:
            continue
        row, = rescore(choice, [row])
        if point(row, choice.event) - point(continuous, choice.event) < 4. * scale:
            continue
        proof = compare_evidence(choice, leader, row, scale)
        if proof is None:
            continue
        held = cross_validate(choice, leader, row, continuous, scale)
        if held is not None:
            proof.update(birth_distance_m=gap, causal_delay_ns=delay, refitted_module_forecast=held)
            return [dict(row, label='detached_charged_pair_' + row['label'], detached_charged_pair=proof)]
    return []
