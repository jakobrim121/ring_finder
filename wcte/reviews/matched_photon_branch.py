"""Compare two photon branches conditional on the same measured optical site."""

import numpy as np

from continuous_aperture_path import matches
from simultaneous_turns import point
from wcte.counting import track_counting


def compare(choice, rows):
    from charge_time_merge import independently_illuminated
    from pair_conversion_evidence import pair_probability

    event = choice.event
    lead = max(rows, key=lambda row: point(row, event))
    site = lead.get('_photon_site')
    if (lead['count'] != 2 or site is None or site[3] is not None or lead.get('electron_turn_posterior')
            or lead.get('resolved_ring_credit') or lead.get('visible_charge_credit')):
        return rows
    capped = np.minimum(choice.q, 2.)
    if independently_illuminated(lead, (0, 1), event, capped):
        return rows
    reference = point(lead, event)
    before = lead['fractions']['prompt'][:, 1:]
    second_score = max((point(row, event) for row in rows if row is not lead), default=-np.inf)
    maximum_gap = np.log(max(2, len(capped)))
    candidates = []
    for row in rows:
        other = row.get('_photon_site')
        if (row['count'] != 1 or other is None or other[0] is not site[0] or other[3] is None
                or row['dimension'] != lead['dimension'] or len(row['clocks']) != len(lead['clocks'])):
            continue
        if (other[2] @ site[2] < track_counting.get().merge_cosine
                or np.linalg.norm(other[1] - site[1]) > .10
                or not matches(capped, before, row, .985, .985)):
            continue
        score = point(row, event)
        penalty = -2. * np.log(max(1.e-12, 1. - pair_probability(other[3])))
        advantage = score - reference + penalty
        if advantage <= 0. or score < second_score or reference - score > maximum_gap:
            continue
        charge = row['charge_by_module'] - lead['charge_by_module']
        conditional_time = row['joint_by_module'] - lead['joint_by_module'] - charge
        if charge.sum() > 0. and conditional_time.sum() > 0.:
            candidates.append((advantage, penalty, row, float(charge.sum()), float(conditional_time.sum())))
    if not candidates:
        return rows

    from calibrated_receiver_review import interleaving, profile
    from within_module_pattern import measure

    active = choice.model.active
    patterns = interleaving(choice.model), (active // 100 + active % 100) % 2
    lead_transfer = profile(choice, lead, patterns)
    lead_pattern = measure(choice, lead)
    if lead_pattern is None:
        return rows
    for advantage, penalty, row, charge, time in sorted(candidates, key=lambda item: -item[0]):
        data_gain = 2. * (charge + choice.time_weight * time)
        transferred = data_gain + profile(choice, row, patterns) - lead_transfer
        if not np.all(transferred > 0.):
            continue
        other_pattern = measure(choice, row)
        if other_pattern is None:
            continue
        dq, dj = np.subtract(other_pattern, lead_pattern)
        pattern = 2. * (dq + choice.time_weight * (dj - dq))
        without_best = float(pattern.sum() - pattern.max(initial=0.))
        local_timing = 2. * choice.time_weight * (dj - dq).sum()
        if without_best <= 0. or local_timing < -without_best:
            continue
        result = dict(single_branch_penalty=penalty, adjusted_point_gain=advantage,
                      detector_transfer=transferred.tolist(), pattern_gain_without_best_module=without_best,
                      conditional_timing_contrast=float(local_timing))
        corrected = dict(lead, scattering_cost=lead.get('scattering_cost', 0.) + penalty)
        updates = {id(lead): corrected, id(row): dict(row, matched_photon_branch=result)}
        return [updates.get(id(candidate), candidate) for candidate in rows]
    return rows
