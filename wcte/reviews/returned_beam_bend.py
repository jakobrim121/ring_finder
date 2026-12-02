"""Compare a bright, short excursion between two nearly aligned beam intervals."""

from functools import lru_cache

import numpy as np
from scipy.stats import qmc

from chain_sources import paths
from entrance_track import Aperture
from local_interaction import direction_chart
from simultaneous_turns import point
from wcte.counting import track_counting


@lru_cache(maxsize=1)
def search_points():
    return qmc.Sobol(11, scramble=True, seed=879).random_base2(10)


def measured_routes(choice, rows, incoming):
    port = Aperture()
    cosine = track_counting.get().merge_cosine
    routes = []
    for row in sorted(rows, key=lambda r: -point(r, choice.event)):
        transport = row.get('_transport')
        if transport is None or tuple(transport[0]) != (incoming, incoming):
            continue
        theta = np.asarray(transport[1])
        first, last = (p for p, _ in paths(theta[:-2]))
        length = np.array([p[9] * p[10] for p in (first, last)])
        if (first[3:6] @ last[3:6] <= cosine or first[5] < .91 or abs(first[2] - port.z) > .014
                or np.linalg.norm(first[:2]) > port.radius + .015 or length.min() < .11 or length.sum() < .48):
            continue
        if any(np.linalg.norm(length - previous[0]) < .09 and first[3:6] @ previous[1][3:6] > .991
               and last[3:6] @ previous[2][3:6] > .985 for previous in routes):
            continue
        routes.append((length, first, last, theta[-2:]))
        if len(routes) == 2:
            break
    return routes


def starts(choice, incumbent, incoming, route):
    from charge_starts import recoil_start
    from finite_chains import factory
    from material import material
    from value_only_receiver import receiver_values

    spans, head, tail, scale = route
    aperture = Aperture()
    water = material(incoming)
    model = choice.model
    transport = factory(choice.event, model.bg, (incoming,) * 3, 4)
    range_ceiling = .000999 * water['maximum_range_mm']
    minimum = float(water['energy_at'](water['margin_mm']))
    frames = np.asarray([direction_chart(p[3:6]) for p in (head, tail)])
    direction = head[3:6] + tail[3:6]
    direction /= np.linalg.norm(direction)
    turn_frame = np.asarray(direction_chart(direction))
    sky = incumbent['_rates'][:, 0]
    gain = np.exp(scale[0])
    log_sky = np.log(max(1., sky.sum()))
    rule = track_counting.get()
    first_axis = head[3:6]
    last_axis = tail[3:6]
    outgoing = float(water['energy_at'](1000. * tail[9]))
    ranked = []

    def light(leg):
        distance = 1000. * leg[9] * leg[10]
        return distance * receiver_values(model.pos, model.normals, leg, 3, incoming).sum(0)

    for q in search_points():
        first = head.copy()
        first[:2] += .072 * (q[:2] - .5)
        first[:2] *= min(1., .999 * aperture.radius / max(np.linalg.norm(first[:2]), 1.e-12))
        first[2] = aperture.z
        azimuth = 2. * np.pi * q[2]
        tilt = rule.merge_angle_rad + .42 * q[3]
        central = np.cos(tilt) * direction + np.sin(tilt) * (np.array([np.cos(azimuth), np.sin(azimuth)]) @ turn_frame)
        head_axis = first_axis + .12 * (q[4:6] - .5) @ frames[0]
        exit_axis = last_axis + .17 * (q[6:8] - .5) @ frames[1]
        first[3:6] = head_axis / np.linalg.norm(head_axis)
        exit_axis /= np.linalg.norm(exit_axis)
        if max(first[3:6] @ central, exit_axis @ central) >= rule.merge_cosine:
            continue
        prefix = spans[0] * (.57 + .61 * q[8])
        middle_length = max(.055, min(.60 * spans.sum(), .065 + .34 * q[9]))
        suffix = spans.sum() * (.93 + .11 * q[10]) - prefix - middle_length
        if suffix < .075 or prefix > .96 * first[9]:
            continue
        first[6:9], first[10] = 0., prefix / first[9]
        kinetic = float(water['energy_at'](1000. * (first[9] - prefix)))
        middle_energy = max(minimum + 8., min(kinetic, outgoing + (.26 + .53*q[10]) * (kinetic - outgoing)))
        middle_range = .001 * float(water['range_at'](middle_energy))
        final_range = min(range_ceiling, max(tail[9], 1.01 * suffix))
        if middle_length > .99 * middle_range or suffix >= final_range:
            continue
        middle_origin = first[:3] + first[3:6] * prefix
        last_origin = middle_origin + central * middle_length
        middle = np.r_[middle_origin, central, np.zeros(3), middle_range, middle_length / middle_range, head[11]]
        last = np.r_[last_origin, exit_axis, np.zeros(3), final_range, suffix / final_range, tail[11]]
        estimate = np.r_[first, middle[3:], last[3:], scale[0], log_sky]
        if transport.hardware_margin(estimate) <= 1.e-6:
            continue
        optical = light(first) + light(middle) + light(last)
        value = max(model.obs.score(sky + gain * s * optical, model.ix)[0] for s in (.82, 1., 1.22))
        ranked.append((value, estimate))

    result = []
    for value, estimate in sorted(ranked, key=lambda a: -a[0]):
        if any(estimate[12:15] @ p[12:15] > .984 and abs(estimate[9]*estimate[10] - p[9]*p[10]) < .065
               for _, p in result):
            continue
        repaired = recoil_start(transport, estimate)
        if repaired is not None and transport.hardware_margin(repaired) > 1.e-6:
            result.append((value, repaired))
        if len(result) == 4:
            break
    return result


def measured_improvement(choice, incumbent, candidate, log_hits):
    from calibrated_receiver_review import interleaving, profile
    from within_module_pattern import measure

    dq = candidate['charge_by_module'] - incumbent['charge_by_module']
    pulse = candidate['joint_by_module'] - incumbent['joint_by_module'] - dq
    improvement = point(candidate, choice.event) - point(incumbent, choice.event)
    per_module = 2. * (dq + choice.time_weight * pulse)
    # The conditional timing term can lose at most two coordinate penalties
    # and must be small against the charge evidence for this shared track.
    timing_budget = min(2. * log_hits, .5 * dq.sum())
    if (improvement < 4. * log_hits or improvement - per_module.max(initial=0.) < 2. * log_hits
            or dq.sum() <= 0. or 2. * choice.time_weight * pulse.sum() < -timing_budget):
        return False

    new = candidate['fractions']['prompt'][:, 1:]
    existing = incumbent['fractions']['prompt'][:, 1]
    cap = choice.q
    if cap @ np.minimum(existing, new.sum(1)) < .96 * (cap @ existing):
        return False
    strong = new > .5
    if np.any(strong.sum(0) < choice.minimum):
        return False
    modules = choice.event.pmt_ids // 100
    for weights in (cap[:, None] * new * strong).T:
        by_module = np.bincount(modules, weights=weights)
        if weights.sum() < choice.minimum or weights.sum() ** 2 < 3. * (by_module @ by_module):
            return False

    before, after = measure(choice, incumbent), measure(choice, candidate)
    if before is None or after is None:
        return False
    charge, joint = np.subtract(after, before)
    if charge.sum() - charge.max(initial=0.) <= log_hits or 2. * choice.time_weight * (joint - charge).sum() < -log_hits:
        return False
    model = choice.model
    layouts = interleaving(model), (model.active // 100 + model.active % 100) % 2
    relative = profile(choice, candidate, layouts) - profile(choice, incumbent, layouts) + improvement
    return bool(np.min(relative) > log_hits)


def compare(choice, rows, incoming):
    from beam_window_light import crosses_hardware
    from indirect_light import extend
    from joint_reaction import remainder
    from linked_pion_tracks import matched_light
    from receiver_dispersion import rescore
    from simultaneous_turns import fit_joint

    if incoming not in ('pion', 'proton'):
        return []
    incumbent = max(rows, key=lambda r: point(r, choice.event))
    event = choice.event
    if (incumbent['count'] != 1 or '_rates' not in incumbent or incumbent.get('visible_charge_credit')
            or incumbent.get('resolved_ring_credit') or incumbent.get('electron_turn_posterior')
            or choice.q @ incumbent['fractions']['prompt'][:, 1] < 8. * choice.minimum):
        return []
    log_hits = np.log(max(2, len(choice.q)))
    reference = point(incumbent, event)
    if not any(row['count'] == 2 and point(row, event) >= reference - 3. * log_hits
               and min(r['gate_pmt_support'] for r in row['neighborhoods']) >= 2. * choice.minimum for row in rows):
        return []
    routes = measured_routes(choice, rows, incoming)
    proposals = [trial for route in routes for trial in starts(choice, incumbent, incoming, route)]
    particles = (incoming,) * 3
    accepted = []
    for _, start in sorted(proposals, key=lambda r: -r[0])[:4]:
        _, soft, _ = matched_light(choice, incumbent, particles, start)
        candidate = fit_joint(choice, particles, start, soft, False)
        if candidate is None or candidate['count'] != 3:
            continue
        geometry = [p for p, _ in paths(candidate['parameters'][:-2])]
        if (np.linalg.norm(geometry[0][:2]) > Aperture().radius + 1.e-6
                or any(crosses_hardware(p) for p in geometry)
                or any(remainder(incoming, p, [(incoming, q)]) < -.02 for p, q in zip(geometry, geometry[1:]))):
            continue
        variants = [row for row in (candidate, extend(choice, candidate)) if row is not None and row['count'] == 3]
        for row in rescore(choice, variants):
            if measured_improvement(choice, incumbent, row, log_hits):
                accepted.append(dict(row, label='returned_beam_bend_' + row['label']))
    return [max(accepted, key=lambda r: point(r, event))] if accepted else []
