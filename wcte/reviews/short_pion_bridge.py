"""Test a short charged interval between measured incoming and outgoing light."""

import numpy as np

from linked_pion_tracks import archived_paths, shortlist


def candidate_axes(incoming, outgoing, measured):
    from local_interaction import direction_chart

    azimuth = np.linspace(0., 2.*np.pi, 8, endpoint=False)
    plane = np.column_stack([np.cos(azimuth), np.sin(azimuth)])
    samples = []
    for mix in (.28, .52, .76):
        axis = (1.-mix)*incoming + mix*outgoing
        if np.linalg.norm(axis) < 1.e-3:
            continue
        axis /= np.linalg.norm(axis)
        frame = plane @ direction_chart(axis)
        samples.append(axis)
        samples.extend(np.cos(polar)*axis + np.sin(polar)*frame for polar in np.radians([15., 32.]))
    candidates = np.vstack([*samples, *measured])
    return candidates[(candidates @ incoming < .985) & (candidates @ outgoing < .985)]


def proposal(choice, incumbent, particle, first, late, axes):
    from charge_starts import recoil_start
    from finite_chains import factory
    from geometry import hardware_margin
    from material import material
    from value_only_receiver import receiver_values

    mass = (particle, 'pion', 'pion')
    model = choice.model
    response = model.response
    pion = material('pion')
    parent = material(particle)
    sky = incumbent['_rates'][:, 0]
    transport = factory(choice.event, model.bg, mass, 4)
    initial_length = first[9]*first[10]
    exit_length = late[9]*late[10]
    minimum = float(pion['energy_at'](pion['margin_mm']))
    range_max = .00098 * pion['maximum_range_mm']
    tried = []

    def light(species, path, length):
        return 1000. * response * length * receiver_values(model.pos, model.normals, path, 4, species).sum(0)

    for scale in (.85, 1., 1.14):
        beam = first.copy()
        length = min(.96*beam[9], initial_length*scale)
        beam[6:9] = 0.
        beam[10] = length / beam[9]
        origin = beam[:3] + length*beam[3:6]
        beam_light = sky + light(particle, beam, length)
        available = float(parent['energy_at'](1000.*(beam[9]-length)))
        if available < minimum+12.:
            continue
        direct = late.copy()
        direct[:3] = origin
        expected = beam_light + light('pion', direct, exit_length)
        for share in (.52, .79):
            energy = np.clip(share*available, minimum+10., .98*pion['energy'][-1])
            distance = .001*float(pion['range_at'](energy))
            beta = np.sqrt(1.-(1.+energy/pion['mass'])**-2)
            opening = np.arccos(np.clip(1./(beta*pion['index']), 0., 1.))
            for axis in shortlist(model, origin, beam[3:6], expected, opening, axes):
                for span in (.025, .052, .085):
                    middle = np.r_[origin, axis, np.zeros(3), distance, span/distance, first[11]]
                    if hardware_margin(middle) <= 0.:
                        continue
                    partial = beam_light + light('pion', middle, span)
                    for scale_exit in (1., 1.45):
                        exit_path = direct.copy()
                        exit_path[:3] = origin + span*axis
                        exit_path[6:9] = 0.
                        length_late = min(.95*range_max, scale_exit*exit_length)
                        exit_path[9] = min(range_max, max(late[9], 1.18*length_late))
                        exit_path[10] = length_late/exit_path[9]
                        if hardware_margin(exit_path) <= 0.:
                            continue
                        rate = partial + light('pion', exit_path, length_late)
                        score = model.obs.score(rate, model.ix)[0]
                        x = np.r_[beam, middle[3:], exit_path[3:], np.log(response), np.log(max(1., sky.sum()))]
                        tried.append((score, x))
    seeds = []
    for _, x in sorted(tried, key=lambda row: -row[0]):
        if any(x[12:15] @ y[12:15] > .986 and abs(x[18]*x[19] - y[18]*y[19]) < .035 for y in seeds):
            continue
        start = recoil_start(transport, x)
        if start is not None and transport.hardware_margin(start) > 1.e-6:
            seeds.append(start)
        if len(seeds) == 4:
            break
    return seeds


def accepted(choice, incumbent, trial):
    from expected_dice import partition
    from photon_partition import photon_numbers
    from simultaneous_turns import point

    cap = np.minimum(choice.q, 2.)
    log_hits = np.log(max(2, len(cap)))
    charge = trial['charge_by_module']-incumbent['charge_by_module']
    pulse = trial['joint_by_module']-incumbent['joint_by_module']-charge
    between = 2.*charge+.70*pulse
    gain = point(trial, choice.event)-point(incumbent, choice.event)
    if gain < 4.*log_hits or gain-between.max(initial=0.) < 2.*log_hits or pulse.sum() <= 0.:
        return False
    ids = choice.event.pmt_ids
    photons = photon_numbers(choice.q)
    old, new = (partition(r['fractions']['prompt'], photons, cap, ids) for r in (incumbent, trial))
    recovered = cap * np.maximum(0., old[:, 0]-new[:, 0])
    if recovered.sum() < 3.*choice.minimum or np.count_nonzero(recovered>.8) < 2.*choice.minimum:
        return False
    before = cap[:, None]*old[:, 1:]
    retained = np.minimum(before, (cap*(1.-new[:, 0]))[:, None]).sum(0)
    if np.any(retained < .95*before.sum(0)):
        return False
    # Check the detector likelihood where the new track accounts for light.
    meter = np.bincount(choice.modules[choice.model.ix], weights=recovered, minlength=len(between))
    region = meter >= 1.
    return bool(np.count_nonzero(region) >= 6 and between[region].sum() > 0.)


def compare(choice, incumbent, records, particle):
    if (particle not in ('pion', 'proton') or incumbent['count'] != 3
            or not incumbent.get('_wall_direct_geometry') or incumbent.get('electron_turn_posterior')
            or np.minimum(choice.q, 2.) @ incumbent['fractions']['prompt'][:, 0] < 3.*choice.minimum):
        return []
    from beam_window_light import crosses_hardware
    from causal_track_geometry import refit
    from chain_sources import paths
    from entrance_track import Aperture, EntranceChart
    from indirect_light import extend
    from receiver_dispersion import rescore
    from simultaneous_turns import fit_joint, point

    mass = particle, 'pion', 'pion'
    measured = archived_paths(incumbent)
    if tuple(kind for kind, _ in measured) != mass:
        return []
    first, outgoing, continuation = (p for _, p in measured)
    port = Aperture()
    if (abs(first[2]-port.z) > .012 or first[5] < .90 or first[3:6] @ outgoing[3:6] > .94
            or outgoing[3:6] @ continuation[3:6] < .94):
        return []
    # Use the leading geometry in each measured class to nominate orientations.
    leading = {}
    for row in records:
        route = archived_paths(row)
        if not route:
            continue
        key = row['count'], '_wall_return_start' in row, '_transport' in row
        score = point(row, choice.event)
        if key not in leading or score > leading[key][0]:
            leading[key] = score, route
    axes = candidate_axes(first[3:6], outgoing[3:6], [p[3:6] for _, route in leading.values() for _, p in route])
    if not len(axes):
        return []
    clean = np.empty((len(choice.model.pos), 0))
    index = np.zeros(0, dtype=int)
    soft = clean, clean, index, index, {}, 0, (), clean.T

    def surveyed(model, start):
        return EntranceChart(model, start, port)

    best = []
    for start in proposal(choice, incumbent, particle, first, outgoing, axes):
        row = fit_joint(choice, mass, start, soft, False, track_chart=surveyed)
        if row is None or row['count'] != 3 or any(crosses_hardware(p) for p, _ in paths(row['parameters'][:-2])):
            continue
        alternatives = rescore(choice, [r for r in (row, extend(choice, row)) if r is not None and r['count'] == 3])
        best.append((max(point(r, choice.event) for r in alternatives), row))
    qualified = []
    for _, row in sorted(best, key=lambda pair: -pair[0])[:2]:
        timed = refit(choice, row, 'inelastic', emission_times=True, material_chart=surveyed)
        if timed is None or timed['count'] != 3 or any(crosses_hardware(p) for p, _ in paths(timed['parameters'][:-2])):
            continue
        alternatives = rescore(choice, [r for r in (timed, extend(choice, timed)) if r is not None and r['count'] == 3])
        qualified.extend(dict(r, label='short_pion_bridge_' + r['label']) for r in alternatives if accepted(choice, incumbent, r))
    return [max(qualified, key=lambda row: point(row, choice.event))] if qualified else []
