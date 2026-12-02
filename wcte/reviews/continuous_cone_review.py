"""Reprofile the measured light of a shallow turn within one counting cone."""

from math import cos

import numpy as np

from chain_sources import paths
from entrance_track import Aperture, EntranceChart
from source import trajectory
from wcte.counting import track_counting


class ContinuousCone(EntranceChart):
    def __init__(self, model, start):
        super().__init__(model, start, Aperture())

    def full(self, coordinates):
        parameters, jacobian, margin, gradient = super().full(coordinates)
        (first, first_jacobian), (second, second_jacobian) = paths(parameters[:-2])
        _, tangent, _, tangent_jacobian = trajectory(first, np.ones(1))
        outgoing = tangent[0]
        incoming = second[3:6]
        turn_margin = outgoing @ incoming - track_counting.get().merge_cosine - 2.e-6
        turn_slope = incoming @ tangent_jacobian[0] @ first_jacobian + outgoing @ second_jacobian[3:6]
        return (parameters, jacobian, np.r_[margin, turn_margin],
                np.vstack([gradient, turn_slope @ jacobian[:-2]]))


def entrance_paths(row, incoming, port):
    transport = row.get('_transport')
    if transport is None or tuple(transport[0]) != (incoming, incoming):
        return None
    geometry = np.stack([path for path, _ in paths(np.asarray(transport[1])[:-2])])
    if abs(geometry[0, 2] - port.z) > .010 or geometry[0, 5] < .89:
        return None
    return geometry


def starting_parameters(choice, incumbent, geometry, incoming, port):
    from charge_starts import recoil_start
    from finite_chains import factory

    legs = geometry.copy()
    legs[0, 2] = port.z
    legs[0, :2] *= min(1., .999 * port.radius / max(.001, np.linalg.norm(legs[0, :2])))
    _, tangent, _, _ = trajectory(legs[0], np.ones(1))
    direction = tangent[0]
    alignment = direction @ legs[1, 3:6]
    opening = .93 * track_counting.get().merge_angle_rad
    perpendicular = legs[1, 3:6] - alignment * direction
    if alignment < np.cos(opening) and np.linalg.norm(perpendicular) > 1.e-7:
        legs[1, 3:6] = (np.cos(opening) * direction
                        + np.sin(opening) * perpendicular / np.linalg.norm(perpendicular))
    model = factory(choice.event, choice.model.bg, (incoming, incoming), 4)
    background = max(1., incumbent['_rates'][:, 0].sum())
    guess = np.r_[legs[0, :3], legs[:, 3:].ravel(), np.log(choice.model.response), np.log(background)]
    start = recoil_start(model, guess)
    return start if start is not None and model.hardware_margin(start) > 1.e-6 else None


def evidence(choice, incumbent, alternative, before, capped, gain):
    from calibrated_receiver_review import module_likelihood_difference, photocathode_forecast
    from continuous_aperture_path import matches
    from within_module_pattern import difference

    if gain <= np.log(2.) or not matches(capped, before, alternative, .97, .98):
        return None
    charge, timing, _ = module_likelihood_difference(choice, incumbent, alternative)
    if charge.sum() <= 0. or timing.sum() <= 0.:
        return None

    pattern = difference(choice, incumbent, alternative)
    if pattern is None:
        return None
    pattern_charge, pattern_joint = pattern
    supported = 2. * (pattern_charge + choice.time_weight * (pattern_joint - pattern_charge))
    if (pattern_charge.sum() <= 0. or (pattern_joint - pattern_charge).sum() <= 0.
            or supported.sum() <= supported.max(initial=0.)):
        return None

    transferred = photocathode_forecast(choice, incumbent, alternative, gain)
    if not np.all(transferred > 0.):
        return None
    return dict(point_gain=gain, charge_gain=float(charge.sum()), conditional_time_gain=float(timing.sum()),
                pattern_gain_without_best_module=float(supported.sum() - supported.max(initial=0.)),
                receiver_transfer=transferred.tolist())


def compare(choice, rows, incoming):
    from beam_window_light import crosses_hardware
    from charge_time_merge import independently_illuminated
    from continuous_aperture_path import matches
    from indirect_light import extend
    from linked_pion_tracks import matched_light
    from receiver_dispersion import rescore
    from simultaneous_turns import fit_joint, point

    event = choice.event
    incumbent = max(rows, key=lambda row: point(row, event))
    if (incoming not in ('pion', 'proton') or incumbent['count'] != 2
            or incumbent.get('_kept') != ((1,), (3,)) or incumbent.get('electron_turn_posterior')
            or incumbent.get('resolved_ring_credit') or incumbent.get('visible_charge_credit')):
        return []
    port = Aperture()
    original = entrance_paths(incumbent, incoming, port)
    if original is None:
        return []
    _, tangent, _, _ = trajectory(original[0], np.ones(1))
    alignment = tangent[0] @ original[1, 3:6]
    rules = track_counting.get()
    widest = min(1.25 * rules.merge_angle_rad, np.radians(rules.turn_offset(2.)))
    if not cos(widest) <= alignment < rules.merge_cosine:
        return []
    capped = np.minimum(choice.q, 2.)
    before = incumbent['fractions']['prompt'][:, 1:]
    if independently_illuminated(incumbent, (0, 1), event, capped):
        return []
    reference = point(incumbent, event)
    minimum = reference - 1.25 * np.log(max(2, len(capped)))
    nearby = [row for row in rows if row['count'] == 1 and point(row, event) >= minimum
              and matches(capped, before, row, .96, .85)]
    if not nearby:
        return []
    seeds = [original]
    for row in sorted(nearby, key=lambda row: -point(row, event)):
        geometry = entrance_paths(row, incoming, port)
        if geometry is None:
            continue
        if not any(np.max(abs(geometry[:, 3:] - seed[:, 3:])) < .075 for seed in seeds):
            seeds.append(geometry)
        if len(seeds) == 3:
            break

    candidates = []
    parts = (incoming, incoming)
    for geometry in seeds:
        start = starting_parameters(choice, incumbent, geometry, incoming, port)
        if start is None:
            continue
        _, soft, _ = matched_light(choice, incumbent, parts, start)
        one = fit_joint(choice, parts, start, soft, False, track_chart=ContinuousCone)
        if one is None or one['count'] != 1 or any(crosses_hardware(p) for p, _ in paths(one['parameters'][:-2])):
            continue
        returned = extend(choice, one)
        options = [row for row in (one, returned) if row is not None and row['count'] == 1]
        for row in rescore(choice, options):
            supported = evidence(choice, incumbent, row, before, capped, point(row, event) - reference)
            if supported is not None:
                candidates.append(dict(row, label='continuous_cone_' + row['label'], continuous_cone=supported))
    return [max(candidates, key=lambda row: point(row, event))] if candidates else []
