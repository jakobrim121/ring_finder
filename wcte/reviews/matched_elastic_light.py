"""Compare a short deflection using the same light outside the beam trajectory."""

import numpy as np

from finite_chains import factory
from photon_partition import photon_numbers
from short_elastic_excursion import ResolvedTurns, short_starts
from simultaneous_turns import WithSoftLight, fit_joint, point
from wcte.counting import track_counting


def matched_light(trial, *, replace_all=False, regenerate_wall=False, retained_columns=False):
    """Keep independent prompt sources and replace the whole fitted beam field."""
    t = trial['_template']
    groups = trial.get('_kept', t.core_groups)
    if replace_all:
        group = sorted({column for group in groups for column in group})
    else:
        group, = groups
    limit = trial.get('_wall_return_start', len(t.amplitudes)) if regenerate_wall else len(t.amplitudes)
    available = np.arange(len(t.amplitudes)) < limit
    group = np.asarray(group, dtype=int)
    group = group[available[group]]
    intensity = np.unique(t.intensity_groups[group])
    time = np.unique(t.time_groups[group - 1])
    removed = np.isin(t.intensity_groups, intensity) & available
    removed[1:] |= np.isin(t.time_groups, time) & available[1:]
    if replace_all:
        # A multi-column physical emitter may share both clocks and gains.
        # Retain it whole or replace it whole, including any dependent tails.
        for _ in range(len(removed)):
            connected = np.isin(t.intensity_groups, t.intensity_groups[removed]) & available
            connected[1:] |= np.isin(t.time_groups, t.time_groups[removed[1:]]) & available[1:]
            if np.array_equal(connected, removed):
                break
            removed = connected
    selected = np.flatnonzero(available[1:] & ~removed[1:]) + 1
    if not len(selected) and not replace_all:
        return None
    rates = trial['_rates'][:, selected]
    gains, addresses = np.unique(t.intensity_groups[selected], return_inverse=True)
    gain_mass = np.bincount(addresses, weights=rates.sum(0))
    selected = selected[gain_mass[addresses] >= 2.]
    if not len(selected) and not replace_all:
        return None
    rates = trial['_rates'][:, selected]
    gains, intensity_groups = np.unique(t.intensity_groups[selected], return_inverse=True)
    clock_groups, timers = np.unique(t.time_groups[selected - 1], return_inverse=True)
    center = t.center[:, selected - 1] + np.asarray(trial['clocks'])[clock_groups][timers]
    limits = {2 + int(j): t.limits[g] for j, g in enumerate(gains) if g in t.limits}
    soft = rates, center, timers, intensity_groups, limits, 6 * len(gains), (), t.shapes[selected]
    return (soft, selected) if retained_columns else soft


def compare(choice, records, beam, particle):
    lead = max(records, key=lambda r: point(r, choice.event))
    if lead['count'] != 1 or beam[0] is None or beam[3]['count'] != 1:
        return []
    core_pe = lead['fractions']['prompt'][:, 1] @ photon_numbers(choice.model.q)
    if core_pe < 3. * choice.minimum:
        return []
    rules = track_counting.get()
    start = np.asarray(beam[1]['parameters'])
    if not .03 <= rules.merge_angle_rad <= .30 or start[9] * start[10] < .15:
        return []
    soft = matched_light(lead)
    if soft is None:
        return []
    straight = fit_joint(choice, (particle,), start, soft, True)
    if straight is None or straight['count'] != 1:
        return []
    parts = (particle,) * 3
    probe = factory(choice.event, choice.model.bg, parts, 3)
    probe.obs = WithSoftLight(probe.obs, soft[0].sum(1))
    starts = short_starts(probe, np.asarray(straight['parameters']), rules.merge_angle_rad)
    rows = []
    for _, seed in starts[:2]:
        trial = fit_joint(choice, parts, seed, soft, True, elastic_chart=ResolvedTurns)
        if trial is None or trial['count'] != 3:
            continue
        candidate = np.asarray(trial['parameters'])
        axes = np.stack([candidate[i:i + 3] for i in (3, 12, 21)])
        if np.any(np.einsum('ij,ij->i', axes[:-1], axes[1:]) >= rules.merge_cosine):
            continue
        trial['label'] = 'matched_elastic_excursion'
        rows.append(trial)
    straight['label'] = 'matched_smooth_beam'
    return [straight, *rows]
