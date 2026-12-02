"""Compare a localized, timed recoil using the receivers that resolve it."""

import numpy as np

from simultaneous_turns import point
from visible_charge_comparison import added_ring


def supported_recoil(choice, incumbent, candidate):
    from beam_window_light import crosses_hardware
    from entrance_track import Aperture

    proof = candidate['_localized_recoil']
    entrance, outgoing = proof['entrance'], proof['outgoing']
    if abs(entrance[2] - Aperture().z) > .012 or entrance[5] < .90 or crosses_hardware(outgoing):
        return None
    template = candidate['_template']
    parent, daughter = proof['parent'], proof['daughter']
    if template.time_groups[parent-1] != template.time_groups[daughter-1]:
        return None
    old, new = (r['fractions']['prompt'] for r in (incumbent, candidate))
    recovered = added_ring(old, new, choice.q, choice.event.pmt_ids // 100)
    index = recovered['index']
    groups = candidate.get('_kept', template.core_groups)
    minimum = choice.minimum
    if (daughter not in groups[index] or parent in groups[index]
            or recovered['weakest_retention'] < .95 or recovered['fresh_share'] < .80
            or recovered['fresh_dominant_pmts'] < 2. * minimum
            or recovered['fresh_capped_pe'] < 3. * minimum or recovered['effective_modules'] < 5.
            or candidate['neighborhoods'][index]['gate_pmt_support'] < 2. * minimum):
        return None
    signal = np.minimum(new[:, index+1], np.maximum(0., old[:, 0] - new[:, 0]))
    weights = np.minimum(choice.q, 2.) * signal
    effective = weights.sum()**2 / (weights @ weights)
    return recovered, effective


def compare(choice, rows):
    from calibrated_receiver_review import interleaving, profile
    from within_module_pattern import measure

    winner = max(rows, key=lambda row: point(row, choice.event))
    if winner['count'] not in (1, 2) or '_template' not in winner or winner.get('electron_turn_posterior'):
        return []
    count = winner['count']
    baseline = point(winner, choice.event)
    n = max(2, len(choice.q))
    logarithm = np.log(n)
    fitness = []
    for row in rows:
        if row['count'] != count + 1 or '_localized_recoil' not in row:
            continue
        gap = baseline - point(row, choice.event)
        if not 0. < gap < logarithm:
            continue
        measured = supported_recoil(choice, winner, row)
        if measured is None:
            continue
        support, effective = measured
        # Only newly fitted recoil coordinates can receive a local
        # sample-size adjustment. Bound it by one full-event coordinate.
        delta = row['dimension'] + len(row['clocks']) - winner['dimension'] - len(winner['clocks'])
        credit = min(logarithm, min(5, delta) * np.log(n / np.clip(effective, 2., n)))
        if credit <= gap:
            continue
        charge = row['charge_by_module'] - winner['charge_by_module']
        timing = row['joint_by_module'] - winner['joint_by_module'] - charge
        raw = 2. * (charge + choice.time_weight * timing)
        strongest = int(np.argmax(raw))
        if (raw.sum() - raw[strongest] <= logarithm
                or charge.sum() <= max(0., charge[strongest]) or timing.sum() <= max(0., timing[strongest])):
            continue
        fitness.append((gap, row, support, effective, credit, raw.sum()))
    if not fitness:
        return []
    model = choice.model
    masks = interleaving(model), (model.active//100 + model.active%100) % 2
    reference = profile(choice, winner, masks)
    pattern = measure(choice, winner)
    if pattern is None:
        return []
    for gap, row, support, effective, credit, raw in sorted(fitness, key=lambda v: v[0] - v[4])[:2]:
        held = raw + profile(choice, row, masks) - reference
        if min(held) <= logarithm:
            continue
        relative = measure(choice, row)
        if relative is None:
            continue
        dq, dj = np.subtract(relative, pattern)
        local = 2. * ((1. - choice.time_weight) * dq + choice.time_weight * dj)
        if (dj - dq).sum() <= 0. or local.sum() - local.max(initial=0.) <= logarithm:
            continue
        detail = dict(support, effective_prompt_pmts=float(effective), raw_gain=float(raw),
                      score_gap=float(-gap), receiver_forecast=held.tolist())
        return [dict(row, label='localized_recoil_' + row['label'],
                     resolved_ring_credit=float(credit), resolved_ring_evidence=detail)]
    return []
