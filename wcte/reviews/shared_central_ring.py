"""Refit a split incoming cone while retaining a separate measured track."""

from itertools import combinations

import numpy as np

from matched_light_fields import background_blocks, block, counted
from simultaneous_turns import point
from unresolved_beam import segments


def nearby_groups(choice, lead, primary):
    """Rank the PMT footprints of counted groups that share the measured beam."""
    q = choice.q
    fractions = lead['fractions']['prompt'][:, 1:]
    light = q[:, None] * fractions
    base = primary['fractions']['prompt'][:, 1]
    measured = np.array([base @ x / max(1.e-20, x.sum()) for x in light.T])
    _, module = np.unique(choice.event.pmt_ids // 100, return_inverse=True)
    patterns = np.stack([np.bincount(module, weights=x) for x in light.T])
    patterns /= np.maximum(1.e-20, patterns.sum(1, keepdims=True))
    pairs = []
    for i, j in combinations(range(3), 2):
        if min(measured[i], measured[j]) < .50:
            continue
        affinity = np.sqrt(patterns[i] * patterns[j]).sum()
        if affinity >= .60:
            pairs.append((affinity, 3 - i - j))
    return [companion for _, companion in sorted(pairs, reverse=True)]


def retain(row, companion):
    t = row['_template']
    tail = list(background_blocks(row))
    selected = np.unique(np.r_[companion.columns, *[source.columns for source in tail]])
    gains, amplitude_groups = np.unique(t.intensity_groups[selected], return_inverse=True)
    _, time_groups = np.unique(t.time_groups[selected - 1], return_inverse=True)
    phase = t.center[:, selected - 1] + np.asarray(row['clocks'])[t.time_groups[selected - 1]]
    limits = {2 + j: t.limits[gain] for j, gain in enumerate(gains) if gain in t.limits}
    mapping = {int(c): j for j, c in enumerate(selected)}
    keep = (tuple(mapping[c] for c in companion.core),)
    dimensions = companion.dimensions + sum(source.dimensions for source in tail)
    return row['_rates'][:, selected], phase, time_groups, amplitude_groups, limits, dimensions, keep, t.shapes[selected]


def compare(choice, records, beam, particle):
    lead = max(records, key=lambda r: point(r, choice.event))
    if lead['count'] != 3 or beam[0] is None or beam[3]['count'] != 1:
        return []
    anchor = np.asarray(beam[1]['parameters'])
    if anchor[9] * anchor[10] < .10:
        return []
    candidate = max((r for r in records if r['count'] == 1 and r['label'] in ('short_primary', 'matched_smooth_beam')),
                    key=lambda r: point(r, choice.event), default=None)
    if candidate is None:
        return []
    groups = counted(lead)
    for index in nearby_groups(choice, lead, candidate):
        companion = block(lead, groups[index])
        if companion is not None:
            soft = retain(lead, companion)
            return segments(choice, anchor, particle, soft, 2, 'unresolved_beam_with_companion')
    return []
