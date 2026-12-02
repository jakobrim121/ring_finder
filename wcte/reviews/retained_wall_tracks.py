"""Compare a connected pair of wall-return tracks with one fewer soft light source."""

import numpy as np

from matched_light_fields import background_blocks, counted
from receiver_dispersion import rescore
from ridge_cascade import omit
from simultaneous_turns import point
from source import trajectory
from visible_charge_comparison import added_ring


def connected_pair(row):
    """Find the emitting paths for two distinct groups on one resolved clock."""
    geometry = row.get('_wall_direct_geometry', {})
    groups = counted(row)
    if len(groups) != 2:
        return None
    primary, child = (tuple(c for c in group if c in geometry) for group in groups)
    if len(primary) != 1 or len(child) != 1:
        return None
    primary, child = primary[0], child[0]
    clocks = row['_template'].time_groups
    if clocks[primary - 1] != clocks[child - 1]:
        return None
    _, parent_path = geometry[primary]
    _, child_path = geometry[child]
    end = trajectory(parent_path, np.ones(1))[0][0] / 1000.
    if np.linalg.norm(end - child_path[:3]) > .001:
        return None
    return primary, child


def resolved(choice, incumbent, candidate, log_hits):
    """Require independent charge and pulse evidence away from the strongest module."""
    if any(x['gate_pmt_support'] < choice.minimum for x in candidate['neighborhoods']):
        return False
    module = choice.event.pmt_ids // 100
    light = added_ring(incumbent['fractions']['prompt'], candidate['fractions']['prompt'], choice.model.q, module)
    if (light['weakest_retention'] < .90 or light['fresh_share'] < .85
            or light['effective_modules'] < 4. or light['fresh_dominant_pmts'] < choice.minimum
            or light['fresh_capped_pe'] < 1.25 * choice.minimum):
        return False
    if point(candidate,choice.event) - point(incumbent,choice.event) < log_hits:
        return False
    charge = candidate['charge_by_module'] - incumbent['charge_by_module']
    conditional = candidate['joint_by_module'] - incumbent['joint_by_module'] - charge
    gain = 2. * charge + .70 * conditional
    strongest = int(np.argmax(gain))
    # Interleave the surveyed module slots to look for measured improvement
    # in each of three disjoint groups in addition to the strongest-module check.
    return (charge.sum() > charge[strongest] and conditional.sum() > conditional[strongest]
            and all(gain[i::3].sum() > 0. for i in range(3)))


def compare(choice, incumbent, records):
    """Refit promising paired paths after excising an independent soft pulse."""
    if incumbent['count'] != 1 or not incumbent.get('_wall_direct_geometry'):
        return []
    baseline = point(incumbent, choice.event)
    log_hits = np.log(max(2, len(choice.event.pmt_ids)))
    rivals = sorted((r for r in records if r['count'] == 2 and '_wall_return_start' in r),
                    key=lambda r: -point(r, choice.event))
    accepted = []
    trials = 0
    for row in rivals:
        cores = connected_pair(row)
        if cores is None:
            continue
        score = point(row, choice.event)
        for block in background_blocks(row):
            if (block.columns.min() <= max(cores) or block.columns.max() >= row['_wall_return_start']
                    or score + block.dimensions * log_hits <= baseline):
                continue
            reduced = omit(row, block.columns, block.dimensions)
            fitted = choice.fit(reduced['_template'], iterations=38, initial_clocks=reduced['clocks'])
            trials += 1
            if fitted is not None:
                fitted['scattering_cost'] = reduced['scattering_cost']
                fitted, = rescore(choice, [fitted])
                if resolved(choice, incumbent, fitted, log_hits):
                    accepted.append(dict(fitted, label='connected_wall_tracks'))
            if trials >= 3:
                return accepted
    return accepted
