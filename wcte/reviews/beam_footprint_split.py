"""Combine strongly overlapping light using a surveyed, physically timed beam path."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from entrance_track import Aperture
from matched_light_fields import counted
from material import material
from replace_prompt_pulse import direct_paths
from shared_residual_ring import combine, cone_distance, group_clocks
from simultaneous_turns import point
from wcte.counting import track_counting


def resolved_section(row, group):
    """Keep countable sections of an explicitly joined charged trajectory."""
    if '_transport' in row:
        particles, _ = row['_transport']
        return any(column in range(1, 2 * len(particles), 2) for column in group)
    from source import trajectory

    direct = row.get('_wall_direct_geometry', {})
    phase = row['_template'].time_groups
    for column in group:
        if column not in direct:
            continue
        path = direct[column][1]
        for neighbor in (column - 2, column + 2):
            if neighbor not in direct or phase[neighbor-1] != phase[column-1]:
                continue
            other = direct[neighbor][1]
            first, second = (other, path) if neighbor < column else (path, other)
            endpoint = .001 * trajectory(first, np.ones(1))[0][0]
            if np.linalg.norm(endpoint - second[:3]) < .002:
                return True
    return False


def matches(choice, incumbent, alternative, incoming):
    candidate_groups = counted(alternative)
    if len(candidate_groups) != alternative['count']:
        return None
    charge = choice.q
    high = incumbent['fractions']['prompt'][:, 1:] * charge[:, None]
    low = alternative['fractions']['prompt'][:, 1:] * charge[:, None]
    old, new = linear_sum_assignment(-np.minimum(high[:, :, None], low[:, None, :]).sum(0))
    remainder, = np.setdiff1d(np.arange(len(high.T)), old)
    if resolved_section(incumbent, counted(incumbent)[remainder]):
        return None
    split = high[:, remainder]
    mass = split.sum()
    if mass < choice.minimum or mass > .25 * high[:, old].max(axis=1).sum():
        return None
    pooled, resolved = high.sum(1), low.sum(1)
    if 2. * np.minimum(pooled, resolved).sum() < .965 * (pooled + resolved).sum():
        return None
    common = np.minimum(high[:, old], low[:, new]).sum(0)
    if np.any(common < .94 * high[:, old].sum(0)):
        return None

    physical = {**alternative.get('_wall_direct_geometry', {}), **direct_paths(alternative)}
    port = Aperture()
    ix = choice.model.ix
    position = choice.model.pos[ix]
    width = choice.selection.width[ix]
    hit_time = choice.selection.time
    radius = track_counting.get().merge_angle_rad / np.sqrt(2.)
    time = group_clocks(incumbent, counted(incumbent), ix)[:, remainder]
    for anchor, relative in zip(old, new, strict=True):
        if (high[:, anchor].sum() < 4. * mass
                or np.minimum(split, low[:, relative]).sum() < .98 * mass):
            continue
        group = candidate_groups[relative]
        paths = {c: physical[c][1] for c in group if c in physical and physical[c][0] == incoming}
        if not paths:
            continue
        if not any(abs(p[2] - port.z) <= .006 and np.linalg.norm(p[:2]) <= port.radius
                   and p[5] > .90 and p[9] * p[10] >= .10 for p in paths.values()):
            continue
        # All illuminated pieces of the beam use one detector time reference.
        phase = alternative['_template'].time_groups
        if len({phase[c-1] for c in paths}) != 1:
            continue
        paths = {c: p for c, p in paths.items() if 1000. * p[9] >= material(incoming)['margin_mm']}
        if not paths:
            continue
        centers = group_clocks(alternative, [(c,) for c in paths], ix)
        geometry = np.column_stack([cone_distance(position, path, incoming) <= radius
                                    for path in paths.values()])
        measured = geometry & (abs(centers - hit_time[:, None]) <= 2. * width[:, None])
        comparable = geometry & (abs(centers - time[:, None]) <= 3. * width[:, None])
        if (split @ geometry.any(1) >= .98 * mass and split @ measured.any(1) >= .90 * mass
                and split @ comparable.any(1) >= .97 * mass):
            return int(anchor), int(remainder)
    return None


def compare(choice, rows, incoming):
    if incoming not in ('pion', 'proton'):
        return rows
    index = max(range(len(rows)), key=lambda i: point(rows[i], choice.event))
    incumbent = rows[index]
    if (incumbent['count'] not in (2, 3) or '_template' not in incumbent
            or incumbent.get('visible_charge_credit') or incumbent.get('resolved_ring_credit')
            or incumbent.get('electron_turn_posterior') or incumbent.get('_shared_residual_group')
            or incumbent['label'] in ('replaced_uncounted_prompt_pulse', 'near_wall_stopping_electron')
            or len(counted(incumbent)) != incumbent['count'] or len(incumbent['_template'].amplitudes) >= 63):
        return rows
    baseline = point(incumbent, choice.event)
    bound = 3. * np.log(max(2, len(choice.q)))
    nearby = sorted((r for r in rows if r['count'] == incumbent['count'] - 1 and '_template' in r
                     and point(r, choice.event) >= baseline - bound), key=lambda r: -point(r, choice.event))
    for alternative in nearby:
        # Require the common beam description to improve timing conditional on charge.
        pulse = (alternative['joint_by_module'] - alternative['charge_by_module']
                 - incumbent['joint_by_module'] + incumbent['charge_by_module'])
        if pulse.sum() <= 0.:
            continue
        pair = matches(choice, incumbent, alternative, incoming)
        if pair is not None:
            revised = combine(choice, incumbent, list(counted(incumbent)), *pair, 'shared_beam_footprint_')
            return [*rows[:index], revised, *rows[index+1:]]
    return rows
