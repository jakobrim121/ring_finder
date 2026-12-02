"""Revisit concentrated prompt background after competing shower fits settle."""

import numpy as np

from finite_daughter import geometry_fit, interrupted_electron, seeds
from module_point_vertices import nominate
from residual_charged_track import trial_seed
from terminal_residual import shortlist
from visible_charge_comparison import added_ring, qualified
from wide_residual_search import directions, references


def stopping_alternatives(choice, trial, column, geometry, species, path):
    """Fit light below the counting margin in the disputed slot."""
    template = trial['_template']
    groups = trial.get('_kept', template.core_groups)
    reference = dict(trial, _kept=tuple(group for group in groups if column not in group))
    fitted = []
    electron = seeds(choice, trial, column, geometry, particles=('electron',))
    starts = [('electron', electron[0][2])] if electron else []
    if species != 'electron':
        starts.append((species, path))
    for kind, seed in starts:
        soft = geometry_fit(choice, reference, column, kind, seed, True, below_margin=True)
        if soft is not None and soft['count']==len(reference['_kept']):
            soft['label'] = 'prompt_residual_' + soft['label']
            fitted.append(soft)
    return fitted


def compare(choice, lead, optics):
    if lead['count'] < 3 or '_template' not in lead:
        return [], []
    before = lead['fractions']['prompt']
    charge = choice.model.q
    modules = choice.event.pmt_ids // 100
    minimum = choice.minimum
    unassigned = np.minimum(charge, 2.) * before[:, 0]
    dominant = before[:, 0] >= .5
    if np.count_nonzero(dominant) < 2. * minimum or unassigned[dominant].sum() < 2. * minimum:
        return [], []
    module_pe = np.bincount(modules, weights=unassigned * dominant)
    if module_pe.sum()**2 < 3. * (module_pe @ module_pe):
        return [], []
    axes = np.vstack([directions()[::2], *[np.asarray(geo['axes']) for geo, _ in optics.values()]])
    starts = []
    for base in references(choice, lead):
        fraction = base['fractions']['prompt'][:, 0]
        sites = [(p, None) for p in nominate(choice.event, fraction, count=3, angular_weight=.5)]
        sites.extend((np.asarray(site[0]), site[3]) for _, site in lead.get('_shower_sites', ()))
        for geometry, _ in optics.values():
            for point in np.asarray(geometry['vertices']) * .001:
                if all(np.linalg.norm(point - old) > .10 for old, _ in sites):
                    sites.append((point, None))
        for proposal in shortlist(choice, base, sites[:6], axes, count=2, per_clock=2):
            ready = trial_seed(choice, base, proposal)
            if ready is None:
                continue
            trial, column, geometry = ready
            starts.extend((value, species, path, stop, trial, column, geometry)
                          for value, species, path, stop in seeds(choice, trial, column, geometry))
    tried = set()
    result = []
    controls = []
    for _, species, path, stop, trial, column, geometry in sorted(starts, key=lambda row: -row[0]):
        if len(tried) >= 2:
            break
        if species in tried:
            continue
        tried.add(species)
        proposed = geometry_fit(choice, trial, column, species, path, stop)
        if proposed is None:
            continue
        profile = False
        for fit in (proposed, interrupted_electron(choice, trial, column, proposed)):
            if fit is None or fit['count'] != lead['count'] + 1:
                continue
            added = added_ring(before, fit['fractions']['prompt'], charge, modules)
            support = fit['neighborhoods'][added['index']]['gate_pmt_support']
            if qualified(added, support, minimum):
                fit['label'] = 'prompt_residual_' + fit['label']
                result.append(fit)
                profile |= support < 3. * minimum
        if profile:
            controls.extend(stopping_alternatives(choice, trial, column, geometry, species, path))
    return result, controls
