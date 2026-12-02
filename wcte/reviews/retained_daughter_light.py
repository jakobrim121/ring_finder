"""Refit a locally identified charged path with the leading event's other light."""

import numpy as np

from finite_daughter import geometry_fit, seeds
from shower_recoil import collapse
from visible_charge_comparison import added_ring, qualified


def proposals(choice, leader, records):
    template = leader['_template']
    occupied = {column for group in leader.get('_kept', template.core_groups) for column in group}
    sites = []
    for columns, site in leader['_shower_sites']:
        if occupied.intersection(columns):
            continue
        field = leader['_rates'][:, columns].sum(1)
        if field.sum() > 1.:
            sites.append((columns, site, field / field.sum()))

    cap = np.minimum(choice.model.q, 2.)
    modules = choice.event.pmt_ids // 100
    background = leader['fractions']['prompt'][:, 0]
    for row in records:
        if row['count'] <= leader['count'] or not row.get('_ridge_paths'):
            continue
        candidate = row['_template']
        groups = row.get('_kept', candidate.core_groups)
        if len(groups) != row['count']:
            continue
        for i, group in enumerate(groups):
            fraction = row['fractions']['prompt'][:, i + 1]
            fresh = cap * np.minimum(background, fraction)
            pe = fresh.sum()
            by_module = np.bincount(modules, weights=fresh)
            if pe < 2. * choice.minimum or pe * pe < 4. * (by_module @ by_module):
                continue
            if pe < .75 * (cap @ fraction):
                continue
            for column in group:
                if column not in row['_ridge_paths']:
                    continue
                species, path, _ = row['_ridge_paths'][column]
                field = row['_rates'][:, column]
                if field.sum() <= 1.:
                    continue
                shape = field / field.sum()
                clock = row['clocks'][candidate.time_groups[column - 1]]
                for columns, site, original in sites:
                    overlap = np.minimum(shape, original).sum()
                    if overlap >= .35:
                        yield pe * overlap, columns, site, species, np.asarray(path), clock


def compare(choice, leader, records):
    if not leader.get('_shower_sites') or not 1 <= leader['count'] <= 3:
        return []
    alternatives = []
    used = set()
    before = leader['fractions']['prompt']
    modules = choice.event.pmt_ids // 100
    for _, columns, site, species, path, clock in sorted(proposals(choice, leader, records), key=lambda row: -row[0]):
        identifier = tuple(columns), species
        if identifier in used:
            continue
        used.add(identifier)
        collapsed = collapse(choice, leader, columns, site)
        if collapsed is None:
            continue
        reference, column, geometries, _ = collapsed
        reference['clocks'][-1] = clock
        trial = geometry_fit(choice, reference, column, species, path, path[10] >= .9999)
        if trial is None or trial['count'] != leader['count'] + 1:
            if len(used) >= 2:
                break
            continue
        added = added_ring(before, trial['fractions']['prompt'], choice.model.q, modules)
        support = trial['neighborhoods'][added['index']]['gate_pmt_support']
        if qualified(added, support, choice.minimum) and added['weakest_retention'] >= .88:
            trial['label'] = 'retained_daughter_' + trial['label']
            alternatives.append(trial)
            stopped = [(value, start) for geometry in geometries for value, _, start, _ in
                       seeds(choice, reference, column, (geometry, 0), particles=('electron',))]
            if stopped:
                _, start = max(stopped, key=lambda row: row[0])
                soft = geometry_fit(choice, reference, column, 'electron', start, True, below_margin=True)
                if soft is not None and soft['count'] == leader['count']:
                    alternatives.append(soft)
        if len(used) >= 2:
            break
    return alternatives
