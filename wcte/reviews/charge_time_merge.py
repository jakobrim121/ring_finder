"""Check that a proposed split adds separate measured charge or timing evidence."""

import numpy as np

from material import material
from merged_charge_support import merge_assignments
from replace_prompt_pulse import direct_paths
from rounded_elastic_turns import short_return
from shared_residual_ring import cone_distance
from wcte.counting import track_counting


def independently_illuminated(row, pair, event, capped):
    """Protect a pair of fitted tracks that each predicts a distinct bright contour."""
    template = row.get('_template')
    if template is None:
        return False
    groups = row.get('_kept', template.core_groups)
    if len(groups) != row['count']:
        return False
    paths = {**row.get('_wall_direct_geometry', {}), **direct_paths(row)}
    for columns, path in row.get('_electron_paths', ()):
        if columns:
            paths.setdefault(columns[0], ('electron', path))
    rules = track_counting.get()
    width = rules.merge_angle_rad/np.sqrt(2.)
    contours = []
    for index in pair:
        masks = []
        for column in groups[index]:
            if column not in paths:
                continue
            kind, path = paths[column]
            if path[10] > 0. and 1000.*path[9] > material(kind)['margin_mm']:
                masks.append(cone_distance(event.pmt_positions_mm, path, kind) <= width)
        if not masks:
            return False
        contours.append(np.logical_or.reduce(masks))
    fractions = row['fractions']['prompt'][:, 1+np.asarray(pair)]
    own = np.column_stack(contours)
    distinct = own & ~own[:, ::-1]
    bright = distinct & (fractions >= .5)
    if np.any(bright.sum(0) < rules.min_unique_pmts):
        return False
    weights = capped[:, None]*fractions
    if (np.any((weights*own).sum(0) < .75*weights.sum(0))
            or np.any((weights*distinct).sum(0) < 2.*rules.min_track_pmts)):
        return False
    modules = event.pmt_ids//100
    return all(np.count_nonzero(np.bincount(modules, weights=q) > 2.) >= 3
               for q in (weights*distinct).T)


def preferred(trials, reports, selected, event):
    """Test a nearby lower count with the same illuminated detector contour."""
    lead = trials[selected]
    count = lead['count']
    if count not in (2, 3):
        return selected, None
    if (lead.get('resolved_ring_credit', 0.) or lead.get('visible_charge_credit', 0.)
            or lead['label'] in ('replaced_uncounted_prompt_pulse', 'near_wall_stopping_electron')):
        return selected, None
    if count == 3 and lead.get('electron_turn_posterior'):
        # These rings were resolved jointly within a fitted electron.
        # Better pooled light is insufficient evidence to discard a turn.
        return selected, None
    ceiling = 2. * np.log(max(2, len(event.pmt_ids)))
    reference = reports[selected]['score']
    eligible = (1, 2) if count == 3 and short_return(lead) else (count-1,)
    competitors = [j for j, item in enumerate(reports)
                   if item['count'] in eligible and item['score'] >= reference - ceiling]
    if not competitors:
        return selected, None
    before = lead['fractions']['prompt']
    cap = np.minimum(event.charges_pe, 2.)
    pooled = before[:, 1:].sum(1)
    for j in sorted(competitors, key=lambda index: -reports[index]['score']):
        other = trials[j]
        charge = np.asarray(other['charge_by_module']) - np.asarray(lead['charge_by_module'])
        timing = np.asarray(other['joint_by_module']) - np.asarray(lead['joint_by_module']) - charge
        independent = charge + .35 * timing
        if (charge.sum() <= 1.e-9 or timing.sum() <= 1.e-9
                or independent.sum() - independent.max() <= 1.e-9):
            continue
        after = other['fractions']['prompt']
        coverage = after[:, 1:].sum(1)
        overlap = 2. * (cap @ np.minimum(pooled, coverage)) / max(1.e-20, cap @ (pooled + coverage))
        if overlap < .97:
            continue
        if count == 3 and other['count'] == 1:
            # Both outer sections are aligned. Check that the single fit
            # also accounts for the separately assigned middle contour.
            old = before[:, 1:]
            shared = cap @ np.minimum(old, coverage[:, None])
            retention = float(np.min(shared / np.maximum(1.e-20, cap @ old)))
            protected = False
        else:
            matches = merge_assignments(dict(charges=cap, fractions=before), after)
            pair, agreement = max(matches, key=lambda match: min(match[1]))
            retention = min(agreement)
            protected = retention >= .90 and independently_illuminated(lead, pair, event, cap)
        if retention >= .90 and not protected:
            return j, dict(previous_count=count, pooled_dice=float(overlap), weakest_retention=retention,
                           charge_improvement=float(charge.sum()), conditional_time_improvement=float(timing.sum()))
    return selected, None
