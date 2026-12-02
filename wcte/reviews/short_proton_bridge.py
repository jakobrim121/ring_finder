"""Test a short resolved interaction between two timed proton sections."""

import numpy as np

from linked_pion_tracks import SurveyedInelasticPath


class ResolvedProtonSections(SurveyedInelasticPath):
    def full(self, coordinates):
        from wcte.counting import track_counting

        x, jac, slack, gradient = super().full(coordinates)
        length = x[18] * x[19]
        d_length = x[19] * jac[18] + x[18] * jac[19]
        limit = track_counting.get().merge_cosine - 2.e-5
        a, b, c = (slice(j, j+3) for j in (3, 12, 21))
        bounds = [length-.024, .15-length, limit-x[a]@x[b], limit-x[b]@x[c]]
        change = [d_length, -d_length, -(x[a]@jac[b]+x[b]@jac[a]), -(x[b]@jac[c]+x[c]@jac[b])]
        return x, jac, np.r_[slack, bounds], np.vstack([gradient, *change])


def bridge_starts(choice, row, soft):
    from charge_probe import charge_state
    from charge_starts import recoil_start
    from finite_chains import factory
    from linked_pion_tracks import archived_paths
    from local_interaction import direction_chart
    from material import material
    from scipy.stats import qmc
    from value_only_receiver import kernel

    m = choice.model
    geom = archived_paths(row)
    first, last = (p for _, p in geom)
    first_length, last_length = (p[9] * p[10] for _, p in geom)
    background = soft[0].sum(1)
    species = ('proton',) * 3
    water = material('proton')
    minimum = float(water['energy_at'](water['margin_mm']))
    chart = direction_chart(first[3:6])
    model = factory(choice.event, m.bg, species, 3)
    clock_params = row['_transport'][1][-2:]
    candidates = []
    for z in qmc.Sobol(8, scramble=True, seed=114682).random_base2(9):
        parent = first.copy()
        parent[6:9] = 0.
        parent[9] *= .92 + .21*z[0]
        length = first_length*(.87 + .27*z[1])
        parent[10] = length/parent[9]
        if parent[10] >= 1.:
            continue
        incoming = float(water['energy_at'](1000.*(parent[9]-length)))
        mid_length = .028 + .092*z[2]
        energy = incoming*(.82 + .18*z[3])
        middle_range = .001*float(water['range_at'](energy))
        if not middle_range > mid_length or energy <= minimum:
            continue
        azimuth = 2.*np.pi*z[4]
        tilt = np.radians(10. + 30.*z[5])
        mid_axis = np.cos(tilt)*parent[3:6] + np.sin(tilt)*(np.array([np.cos(azimuth), np.sin(azimuth)])@chart)
        after = float(water['energy_at'](1000.*(middle_range-mid_length)))*(.80+.19*z[6])
        if after <= minimum:
            continue
        final_range = .001*float(water['range_at'](after))
        last_piece = last[3:].copy()
        last_piece[3:6] = 0.
        last_piece[6:8] = final_range, min(.995, last_length*(.72+.34*z[7])/final_range)
        mid_piece = np.r_[mid_axis, np.zeros(3), middle_range, mid_length/middle_range, parent[11]]
        params = np.r_[parent, mid_piece, last_piece, clock_params]
        try:
            predicted = charge_state(model, params, integrate=kernel)[1] + background
        except (ArithmeticError, ValueError):
            continue
        value = m.obs.score(predicted, m.ix)[0]
        if np.isfinite(value):
            candidates.append((value, params))
    kept = []
    for value, params in sorted(candidates, key=lambda pair: -pair[0]):
        if any(params[12:15]@old[12:15] > .984 and abs(params[18]*params[19]-old[18]*old[19]) < .027
               for old in kept):
            continue
        proposal = recoil_start(model, params)
        if proposal is None or model.hardware_margin(proposal) <= 1.e-6:
            continue
        kept.append(proposal)
        if len(kept) == 6:
            break
    return [(species, value, ResolvedProtonSections) for value in kept]


def comparison(choice, leader, candidate, log_hits):
    from calibrated_receiver_review import interleaving, profile
    from matched_light_fields import counted
    from shared_residual_ring import combine
    from simultaneous_turns import point
    from within_module_pattern import measure

    old = leader['fractions']['prompt'][:, 1]
    parts = candidate['fractions']['prompt'][:, 1:]
    total = parts.sum(axis=1)
    charge = candidate['charge_by_module'] - leader['charge_by_module']
    conditional = candidate['joint_by_module'] - leader['joint_by_module'] - charge
    distributed = 2.*(charge + choice.time_weight*conditional)
    gain = point(candidate, choice.event) - point(leader, choice.event)
    if (gain < log_hits or charge.sum() <= 0. or conditional.sum() <= 0.
            or distributed.sum() <= distributed.max(initial=0.)
            or choice.q @ np.minimum(total, old) < .96*(choice.q @ old)):
        return None
    exclusive = choice.q @ np.maximum(0., 2.*parts - total[:, None])
    if min(exclusive[0], exclusive[2]) < 3.*choice.minimum:
        return None
    ids = choice.model.active
    masks = (interleaving(choice.model), (ids//100 + ids%100)%2)
    held = distributed.sum() + profile(choice, candidate, masks) - profile(choice, leader, masks)
    if min(held) <= 0.:
        return None
    previous, revised = (measure(choice, row) for row in (leader, candidate))
    if previous is None or revised is None:
        return None
    q, marked = (b - a for a, b in zip(previous, revised, strict=True))
    patterns = 2.*(q + choice.time_weight*(marked-q))
    if (marked-q).sum() <= 0. or patterns.sum() <= patterns.max(initial=0.):
        return None
    detail = dict(gain=float(gain), held_out=held.tolist(), distinct_capped_pe=exclusive.tolist())
    if exclusive[1] < choice.minimum:
        # The fitted middle path can improve the geometry of the two bright
        # end sections without itself having enough distinct measured light.
        groups = list(counted(candidate))
        overlap = choice.q @ np.minimum(parts[:, 1, None], parts[:, [0, 2]])
        adjacent = (0, 2)[int(np.argmax(overlap))]
        candidate = combine(choice, candidate, groups, adjacent, 1, '')
    return dict(candidate, label='resolved_proton_sections_' + candidate['label'], proton_sections=detail)


def compare(choice, rows, particle):
    from beam_window_light import crosses_hardware
    from chain_sources import paths
    from entrance_track import Aperture
    from indirect_light import extend
    from linked_pion_tracks import archived_paths
    from receiver_dispersion import rescore
    from simultaneous_turns import fit_joint, nuisance, point

    if particle != 'proton':
        return []
    ranked = sorted(rows, key=lambda row: -point(row, choice.event))
    leader = ranked[0]
    if leader['count'] != 1 or '_wall_return_start' not in leader:
        return []
    nominal = point(leader, choice.event)
    log_hits = np.log(max(2, len(choice.q)))
    if not any(row['count'] == 2 and point(row, choice.event) >= nominal-2.*log_hits
               and any(kind == 'proton' for kind, _, _ in row.get('_ridge_paths', {}).values()) for row in ranked):
        return []

    port = Aperture()
    for donor in ranked:
        if point(donor, choice.event) < nominal-4.*log_hits:
            return []
        if donor['count'] != 1 or donor.get('_transport', (None,))[0] != ('proton', 'proton'):
            continue
        first, second = (path for _, path in archived_paths(donor))
        if (abs(first[2]-port.z) > .012 or first[5] < .92 or first[3:6] @ second[3:6] < .92
                or min(path[9]*path[10] for path in (first, second)) <= .12):
            continue
        soft = nuisance(donor)
        if soft is not None and not soft[6]:
            break
    else:
        return []

    alternatives = []
    for kinds, seed, chart in bridge_starts(choice, donor, soft):
        fitted = fit_joint(choice, kinds, seed, soft, 'inelastic', inelastic_chart=chart)
        if fitted is None or fitted['count'] != 3 or len(fitted['_kept']) != 3:
            continue
        geometry = [p for p, _ in paths(fitted['parameters'][:-2])]
        if any(crosses_hardware(path) for path in geometry):
            continue
        returned = extend(choice, fitted)
        if returned is not None and returned['count'] == 3:
            alternatives.append(returned)
    for row in sorted(rescore(choice, alternatives), key=lambda row: -point(row, choice.event)):
        if point(row, choice.event) < nominal+log_hits:
            break
        verified = comparison(choice, leader, row, log_hits)
        if verified is not None:
            return [verified]
    return []
