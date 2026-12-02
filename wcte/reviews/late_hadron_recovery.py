"""Reopen an early one-ring fit when its measured interaction may hide a recoil."""

import numpy as np

from simultaneous_turns import point


def eligible(choice, row, incoming):
    from material import material

    transport = row.get('_transport')
    if row['count'] != 1 or transport is None or not 2 <= len(transport[0]) <= 3:
        return False
    if not all(kind == incoming for kind in transport[0]):
        return False
    template = row['_template']
    groups = row.get('_kept', template.core_groups)
    if len(groups) != 1 or not set(range(1, 2 * len(transport[0]), 2)).issubset(groups[0]):
        return False
    water = material('electron')
    electron_margin = float(water['energy_at'](water['margin_mm']))
    if not any(site[2] < electron_margin and not set(groups[0]).intersection(columns)
               for columns, site in row.get('_shower_sites', ())):
        return False
    bg = np.minimum(choice.q, 2.) * row['fractions']['prompt'][:, 0]
    spread = np.bincount(choice.event.pmt_ids // 100, weights=bg)
    return bg.sum() >= 4. * choice.minimum and bg.sum() ** 2 >= 6. * (spread @ spread)


def compare(choice, incumbent, candidates):
    from beam_window_light import crosses_hardware
    from calibrated_receiver_review import interleaving, profile
    from expected_dice import partition
    from material import material
    from photon_partition import photon_numbers
    from visible_charge_comparison import added_ring
    from within_module_pattern import measure

    event, raw = choice.event, choice.q
    ids = event.pmt_ids
    scale = np.log(max(2, len(ids)))
    minimum = choice.minimum
    cap = np.minimum(raw, 2.)
    photons = photon_numbers(raw)
    score = point(incumbent, event)
    old = partition(incumbent['fractions']['prompt'], photons, cap, ids)
    for row in sorted(candidates, key=lambda rival: -point(rival, event)):
        gain = point(row, event) - score
        if gain < 4. * scale:
            break
        branch = row.get('_retained_branch')
        if row['count'] != 2 or branch is None:
            continue
        column, species, trajectory = branch
        if (species not in ('pion', 'proton')
                or 1000. * trajectory[9] <= material(species)['margin_mm']
                or crosses_hardware(trajectory)):
            continue
        updated = partition(row['fractions']['prompt'], photons, cap, ids)
        added = added_ring(old, updated, raw, ids // 100)
        if added is None:
            continue
        j = added['index']
        groups = row.get('_kept', row['_template'].core_groups)
        if (column not in groups[j] or added['weakest_retention'] < .85
                or added['fresh_capped_pe'] < minimum or added['new_capped_pe'] < 2. * minimum
                or added['effective_modules'] < 3.
                or row['neighborhoods'][j]['gate_pmt_support'] < 2. * minimum):
            continue
        pooled_old, pooled_new = 1. - old[:, 0], 1. - updated[:, 0]
        if 2. * (cap @ np.minimum(pooled_old, pooled_new)) < .93 * (cap @ (pooled_old + pooled_new)):
            continue
        charge = row['charge_by_module'] - incumbent['charge_by_module']
        timing = row['joint_by_module'] - incumbent['joint_by_module'] - charge
        evidence = 2. * (charge + choice.time_weight * timing)
        if (charge.sum() <= 0. or timing.sum() <= 0.
                or evidence.sum() - evidence.max(initial=0.) < 2. * scale):
            continue
        first, second = (measure(choice, fit) for fit in (incumbent, row))
        if first is None or second is None:
            continue
        q, joint = np.subtract(second, first)
        local = 2. * ((1. - choice.time_weight) * q + choice.time_weight * joint)
        if local.sum() - local.max(initial=0.) <= scale:
            continue
        model = choice.model
        masks = interleaving(model), (model.active // 100 + model.active % 100) % 2
        held = evidence.sum() + profile(choice, row, masks) - profile(choice, incumbent, masks)
        if min(held) <= scale:
            continue
        proof = dict(**added, gain=float(gain), species=species, receiver_forecast=held.tolist())
        return [dict(row, label='late_recoil_' + row['label'], late_recoil=proof)]
    return []
