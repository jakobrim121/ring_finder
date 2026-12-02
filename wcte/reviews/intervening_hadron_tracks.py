"""Resolve an emitting hadron between the fitted entrance and exit arcs."""

from functools import lru_cache

import numpy as np

from linked_pion_tracks import SurveyedInelasticPath


class AperturePath(SurveyedInelasticPath):
    """Keep the incident path inside the bore all the way past the flange."""

    def full(self, coordinates):
        from beam_window_light import Window

        x, jacobian, margin, gradient = super().full(coordinates)
        window = Window()
        radius = .001 * window.radius - 5.e-5
        thickness = .001 * window.flange_thickness
        normal = max(.2, x[5])
        end = x[:2] + thickness * x[3:5] / normal
        derivative = jacobian[:2] + thickness * jacobian[3:5] / normal
        if x[5] > .2:
            derivative -= thickness * x[3:5, None] * jacobian[5] / normal**2
        margin = np.r_[margin, x[5] - .85, radius**2 - x[:2] @ x[:2], radius**2 - end @ end]
        gradient = np.vstack([gradient, jacobian[5],
                              -2. * x[:2] @ jacobian[:2], -2. * end @ derivative])
        return x, jacobian, margin, gradient


@lru_cache(maxsize=1)
def samples():
    from scipy.stats import qmc

    return qmc.Sobol(11, scramble=True, seed=3367).random_base2(10)


def starts(choice, model, observed, parameters, soft):
    from charge_probe import charge_state
    from charge_starts import recoil_start
    from local_interaction import direction_chart
    from material import material
    from value_only_receiver import kernel
    from wcte.counting import track_counting

    first, last = observed
    incoming, middle, outgoing = model.particles
    water_in, water_middle, water_out = (material(kind) for kind in model.particles)
    before_length = first[9] * first[10]
    after_length = last[9] * last[10]
    tangent, exit_axis = first[3:6], last[3:6]
    frame = direction_chart(tangent)
    split = track_counting.get().merge_cosine - 2.e-5
    gap = .04 + min(.12, .18 * before_length)
    span_limit = min(.85, .75 * before_length + .12)
    last_energy = float(water_out['energy_at'](1000. * last[9]))
    minimum = float(water_middle['energy_at'](water_middle['margin_mm']))
    end_minimum = float(water_out['energy_at'](water_out['margin_mm']))
    offset = soft[0].sum(1)
    candidates = []
    entrance, exit_leg = first.copy(), last[3:].copy()
    entrance[6:9] = exit_leg[3:6] = 0.

    for z in samples():
        # Shorten the fitted incoming path while holding the downstream
        # contour close to its measured position and direction.
        span = .025 + (span_limit - .025) * z[0]**1.3
        length = before_length - span * (.66 + .45 * z[1]) + gap * (z[2] - .5)
        entrance[9] = first[9] * (.92 + .20 * z[3])
        entrance[10] = length / entrance[9]
        if length < .017 or entrance[10] >= .999:
            continue
        available = float(water_in['energy_at'](1000. * (entrance[9] - length)))
        if incoming == middle:
            energy = available * (.82 + .177 * z[4])
        else:
            low = max(minimum + 5., .92 * last_energy if middle == outgoing else 0.)
            high = min(.98 * water_middle['energy'][-1], available - 15., max(low + 90., 1.64 * last_energy))
            if high <= low:
                continue
            energy = low + (high - low) * z[4]
        distance = .001 * float(water_middle['range_at'](energy))
        if energy <= minimum or distance <= span:
            continue
        phi = 2. * np.pi * z[5]
        tilt = np.radians(7.3 + 49. * z[6]**1.72)
        axis = np.cos(tilt) * tangent + np.sin(tilt) * (np.array([np.cos(phi), np.sin(phi)]) @ frame)
        if max(axis @ tangent, axis @ exit_axis) >= split:
            continue
        offset_from_exit = entrance[:3] + length * tangent + span * axis - last[:3]
        if np.linalg.norm(np.cross(offset_from_exit, exit_axis)) > .22:
            continue
        after = float(water_middle['energy_at'](1000. * (distance - span)))
        exit_energy = last_energy * (.80 + .38 * z[7])
        if middle == outgoing:
            exit_energy = min(exit_energy, after * (.82 + .176 * z[8]))
        elif after < exit_energy + 10.:
            continue
        if exit_energy <= end_minimum:
            continue
        exit_leg[6] = .001 * float(water_out['range_at'](exit_energy))
        exit_leg[7] = min(.994, after_length * (.66 + .61 * z[9]) / exit_leg[6])
        width = first[11] * (.94 + .12 * z[10])
        intervening = np.r_[axis, np.zeros(3), distance, span / distance, width]
        x = np.r_[entrance, intervening, exit_leg, parameters[-2:]]
        if model.hardware_margin(x) <= 1.e-6:
            continue
        _, field, _ = charge_state(model, x, integrate=kernel)
        score = choice.model.obs.score(field + offset, choice.model.ix)[0]
        candidates.append((score, x))

    kept = []
    for _, x in sorted(candidates, key=lambda item: -item[0])[:40]:
        if any(x[12:15] @ old[12:15] > .989 and abs(x[18]*x[19] - old[18]*old[19]) < .051 for old in kept):
            continue
        proposed = recoil_start(model, x)
        if proposed is None or model.hardware_margin(proposed) <= 1.e-6:
            continue
        kept.append(proposed)
        yield proposed
        if len(kept) == 3:
            return


def evidence(choice, incumbent, candidate, log_hits):
    from calibrated_receiver_review import interleaving, profile
    from merged_charge_support import merge_assignments
    from simultaneous_turns import point
    from within_module_pattern import measure

    gain = point(candidate, choice.event) - point(incumbent, choice.event)
    q = candidate['charge_by_module'] - incumbent['charge_by_module']
    timing = candidate['joint_by_module'] - incumbent['joint_by_module'] - q
    improvement = 2. * (q + choice.time_weight * timing)
    if (gain < 4. * log_hits or improvement.sum() - improvement.max(initial=0.) < 2. * log_hits
            or q.sum() <= 0. or timing.sum() <= 0.):
        return None
    old, new = (r['fractions']['prompt'] for r in (incumbent, candidate))
    cap = np.minimum(choice.q, 2.)
    compatible = [min(score) for pair, score in merge_assignments(dict(charges=cap, fractions=new), old)
                  if pair in ((0, 1), (1, 2))]
    if max(compatible) < .85:
        return None
    parts = new[:, 1:]
    exclusive = cap @ np.maximum(0., 2. * parts - parts.sum(1, keepdims=True))
    if min(exclusive) < choice.minimum or min(r['gate_pmt_support'] for r in candidate['neighborhoods']) < 2. * choice.minimum:
        return None

    model = choice.model
    masks = (interleaving(model), (model.active//100 + model.active%100) % 2)
    held = improvement.sum() + profile(choice, candidate, masks) - profile(choice, incumbent, masks)
    if min(held) <= log_hits:
        return None
    first, second = (measure(choice, row) for row in (incumbent, candidate))
    if first is None or second is None:
        return None
    delta_q, delta_joint = np.subtract(second, first)
    local = 2. * ((1. - choice.time_weight)*delta_q + choice.time_weight*delta_joint)
    if local.sum() - local.max(initial=0.) <= 0.:
        return None
    return dict(score_gain=float(gain), receiver_forecast=held.tolist(),
                exclusive_capped_pe=exclusive.tolist(), grouped_light_retention=float(max(compatible)))


def compare(choice, rows, incoming):
    from beam_window_light import crosses_hardware
    from causal_track_geometry import refit
    from entrance_track import Aperture
    from finite_chains import factory
    from indirect_light import extend
    from linked_pion_tracks import archived_paths
    from receiver_dispersion import rescore
    from simultaneous_turns import fit_joint, nuisance, point

    leader = max(rows, key=lambda row: point(row, choice.event))
    if incoming not in ('pion', 'proton') or leader['count'] != 2 or '_transport' not in leader:
        return []
    observed = archived_paths(leader)
    if len(observed) != 2 or observed[0][0] != incoming or observed[1][0] not in ('pion', 'proton'):
        return []
    first, last = (path for _, path in observed)
    if (abs(first[2] - Aperture().z) > .012 or first[5] < .90 or first[9] * first[10] < .12
            or first[3:6] @ last[3:6] > np.cos(np.radians(12.))
            or min(r['gate_pmt_support'] for r in leader['neighborhoods']) < 2. * choice.minimum
            or np.minimum(choice.q, 2.) @ leader['fractions']['prompt'][:, 0] < 3. * choice.minimum):
        return []
    soft = nuisance(leader)
    if soft is None or soft[6]:
        return []
    log_hits = np.log(max(2, len(choice.q)))
    baseline = point(leader, choice.event)
    last_kind = observed[1][0]
    results = []
    for kind in dict.fromkeys((incoming, last_kind, 'pion')):
        parts = incoming, kind, last_kind
        model = factory(choice.event, choice.model.bg, parts, 4)
        for start in starts(choice, model, (first, last), leader['_transport'][1], soft):
            fitted = fit_joint(choice, parts, start, soft, 'inelastic', inelastic_chart=AperturePath)
            if fitted is not None and fitted['count'] == 3 and len(fitted['_kept']) == 3:
                results.append(fitted)
    reasonable = [row for row in rescore(choice, results) if point(row, choice.event) >= baseline - log_hits]
    for row in sorted(reasonable, key=lambda trial: -point(trial, choice.event))[:2]:
        timed = refit(choice, row, 'inelastic', emission_times=True, material_chart=AperturePath, iterations=36)
        if (timed is None or timed['count'] != 3
                or any(crosses_hardware(path) for _, path in archived_paths(timed))):
            continue
        alternatives = [v for v in (timed, extend(choice, timed)) if v is not None and v['count'] == 3]
        for candidate in sorted(rescore(choice, alternatives), key=lambda trial: -point(trial, choice.event)):
            verified = evidence(choice, leader, candidate, log_hits)
            if verified is not None:
                return [dict(candidate, label='intervening_hadron_' + candidate['label'],
                             intervening_hadron=verified)]
    return []
