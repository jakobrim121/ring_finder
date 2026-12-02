"""Fit a distinct terminal pion arc after a measured charged interaction."""

import numpy as np

from conservation import ELECTRON, ISOBARS, U
from elastic_changes import water_recoil
from entrance_track import Aperture
from inelastic_path import InelasticPath
from material import material
from simultaneous_turns import point


class ElasticTerminalPion(InelasticPath):
    """Use a free first reaction and an elastic second reaction in water."""

    def __init__(self, model, start):
        super().__init__(model, start)
        self.water = material('pion')
        self.target = ISOBARS[16][0] * U - 8. * ELECTRON
        self.port = Aperture()
        self.last_range_minimum = model.bounds[27][0]
        self.unconstrained = self.initial.copy()
        # The last range follows from elastic recoil. Its travelled fraction remains free.
        self.fitted_coordinates = np.arange(len(self.initial)) != 15
        self.initial = self.initial[self.fitted_coordinates]
        self.bounds = self.bounds[self.fitted_coordinates]

    def full(self, coordinates):
        expanded = self.unconstrained.copy()
        fitted = self.fitted_coordinates
        expanded[fitted] = coordinates
        p, j, margins, derivatives = (a.copy() for a in super().full(expanded))
        incoming, outgoing = p[12:15], p[21:24]
        alignment = float(incoming @ outgoing)
        available = p[18] * (1. - p[19])
        ran, from_range, from_angle = water_recoil(self.water, self.target, available, alignment)
        p[27] = ran
        j[27] = (from_range * ((1. - p[19]) * j[18] - p[18] * j[19])
                 + from_angle * (outgoing @ j[12:15] + incoming @ j[21:24]))
        margins[2] = ran - self.last_range_minimum
        derivatives[2] = j[27]
        radius = self.port.radius
        inside = (radius**2 - p[:2] @ p[:2]) / radius
        boundary = -2. * (p[:2] @ j[:2]) / radius
        return p, j[:, fitted], np.r_[margins, inside], np.vstack([derivatives, boundary])[:, fitted]


def footprints(choice, incumbent, rows, reference, log_hits):
    from visible_charge_comparison import added_ring

    modules = choice.event.pmt_ids // 100
    before = incumbent['fractions']['prompt']
    alternatives = sorted((row for row in rows if row['count'] == 3 and point(row, choice.event) >= reference - 4. * log_hits),
                          key=lambda row: -point(row, choice.event))
    visited = []
    for row in alternatives:
        after = row['fractions']['prompt']
        support = added_ring(before, after, choice.q, modules)
        if (support['weakest_retention'] < .85 or support['fresh_share'] < .70
                or support['fresh_capped_pe'] < 1.5 * choice.minimum):
            continue
        ring = after[:, 1 + support['index']]
        strength = choice.q @ ring
        if any(choice.q @ np.minimum(ring, old) >= .90 * min(strength, weight) for old, weight in visited):
            continue
        visited.append((ring, strength))
        yield ring
        if len(visited) == 2:
            return


def qualifies(choice, incumbent, candidate, gain, log_hits):
    from visible_charge_comparison import added_ring

    charge = candidate['charge_by_module'] - incumbent['charge_by_module']
    time = candidate['joint_by_module'] - incumbent['joint_by_module'] - charge
    per_module = 2. * (charge + choice.time_weight * time)
    timing_budget = min(log_hits, .5 * charge.sum())
    if (gain < 4. * log_hits or gain - per_module.max(initial=0.) < 2. * log_hits
            or charge.sum() <= 0. or 2. * choice.time_weight * time.sum() < -timing_budget):
        return False
    prior, new = (row['fractions']['prompt'] for row in (incumbent, candidate))
    support = added_ring(prior, new, choice.q, choice.event.pmt_ids // 100)
    return (support['weakest_retention'] >= .93 and support['fresh_share'] >= .75
            and support['fresh_capped_pe'] >= 2. * choice.minimum and support['effective_modules'] >= 4.
            and support['fresh_dominant_pmts'] >= choice.minimum)


def compare(choice, rows, incoming):
    from beam_window_light import crosses_hardware
    from calibrated_receiver_review import interleaving, profile
    from chain_sources import paths
    from downstream_pion_review import nominate, routes
    from indirect_light import extend
    from joint_reaction import remainder
    from linked_pion_tracks import matched_light
    from receiver_dispersion import rescore
    from simultaneous_turns import fit_joint
    from within_module_pattern import measure

    if incoming not in ('pion', 'proton'):
        return []
    event = choice.event
    incumbent = max(rows, key=lambda row: point(row, event))
    if (incumbent['count'] != 2 or incumbent.get('visible_charge_credit') or incumbent.get('resolved_ring_credit')
            or incumbent.get('electron_turn_posterior') or '_rates' not in incumbent
            or np.min(choice.q @ incumbent['fractions']['prompt'][:, 1:]) < 4. * choice.minimum):
        return []
    reference = point(incumbent, event)
    log_hits = np.log(max(2, len(choice.q)))
    observed = list(footprints(choice, incumbent, rows, reference, log_hits))
    if not observed:
        return []
    measured = routes(choice, rows, incoming, reference - 15. * log_hits)
    parts = incoming, 'pion', 'pion'
    candidates = []
    for footprint in observed:
        seeds = [seed for route in measured for seed in nominate(choice, incumbent, route, incoming, footprint)]
        for _, start in sorted(seeds, key=lambda row: -row[0])[:6]:
            _, soft, _ = matched_light(choice, incumbent, parts, start)
            trial = fit_joint(choice, parts, start, soft, 'inelastic', inelastic_chart=ElasticTerminalPion)
            if trial is None or trial['_kept'] != ((1,), (3,), (5,)):
                continue
            first, middle, last = (path for path, _ in paths(trial['parameters'][:-2]))
            if (any(crosses_hardware(path) for path in (first, middle, last))
                    or remainder(incoming, first, [('pion', middle)]) < -.02):
                continue
            options = [row for row in (trial, extend(choice, trial)) if row is not None and row['count'] == 3]
            for row in rescore(choice, options):
                gain = point(row, event) - reference
                if qualifies(choice, incumbent, row, gain, log_hits):
                    candidates.append((gain, row))
    if not candidates:
        return []

    baseline = measure(choice, incumbent)
    if baseline is None:
        return []
    active = choice.model.active
    folds = interleaving(choice.model), (active // 100 + active % 100) % 2
    reference_folds = profile(choice, incumbent, folds)
    for gain, candidate in sorted(candidates, key=lambda row: -row[0]):
        local = measure(choice, candidate)
        if local is None:
            continue
        charge, joint = np.subtract(local, baseline)
        source_support = float(charge.sum() - charge.max(initial=0.))
        timing = float((joint - charge).sum())
        if source_support <= .5 * log_hits or 2. * choice.time_weight * timing < -log_hits:
            continue
        transferred = gain + profile(choice, candidate, folds) - reference_folds
        if np.min(transferred) > 2. * log_hits:
            report = dict(point_gain=gain, local_charge_without_best=source_support, receiver_transfer=transferred.tolist())
            return [dict(candidate, label='elastic_terminal_pion_' + candidate['label'], elastic_terminal_pion=report)]
    return []
