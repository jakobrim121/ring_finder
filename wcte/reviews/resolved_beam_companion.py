"""Resolve a bright beam bend while retaining the measured optical shower."""

import numpy as np

from matched_light_fields import counted
from photon_partition import photon_numbers
from prompt_ownership import ownership
from simultaneous_turns import fit_joint, nuisance, point


def independent_light(choice, shares):
    cap = np.minimum(choice.model.q, 2.)
    light = cap[:, None] * np.maximum(0., shares - shares[:, ::-1])
    modules = choice.event.pmt_ids // 100
    for ring in light.T:
        pattern = np.bincount(modules, weights=ring)
        if ring.sum() < 2.*choice.minimum or ring.sum()**2 < 3.*(pattern @ pattern):
            return False
    return True


def beam_and_shower(row, particle):
    if row['count'] != 2 or '_transport' not in row:
        return None
    kinds, _ = row['_transport']
    if len(kinds) < 2 or any(species != particle for species in kinds):
        return None
    boundary = 1 + 2*len(kinds)
    groups = counted(row)
    if len(groups) != 2 or groups[0] != tuple(range(1,boundary,2)) or len(groups[1]) != 1:
        return None
    core, = groups[1]
    if core < boundary:
        return None
    t = row['_template']
    gain = t.intensity_groups[core]
    site = np.flatnonzero(t.intensity_groups == gain)
    if (gain not in t.limits or len(site) != 4 or np.any(np.diff(site) != 1)
            or len(np.unique(t.time_groups[site-1])) != 1 or core not in site[::2]):
        return None
    return core - boundary, int(site[::2][site[::2] != core][0]) - boundary


def counted_without_shared_companion(choice, row, core, sibling):
    t = row['_template']
    m, s = choice.model, choice.selection
    phase = t.center + np.asarray(row['clocks'])[t.time_groups]
    raw, _ = ownership(s.time, s.gate, row['_rates'][m.ix], phase[m.ix], s.width[m.ix],
                       s.obs.offsets, s.obs.coefficients, np.array([1 << core, 1 << sibling], dtype=np.int64))
    exclusive = np.clip(raw[:, core] - raw[:, sibling], 0., 1.-1.e-14)
    support = -np.expm1(photon_numbers(m.q) * np.log1p(-exclusive)).sum()
    if support >= choice.minimum:
        return None
    share = row['fractions']['prompt'][:,1:3]
    if not independent_light(choice, share):
        return None
    return dict(row, label='resolved_beam_with_retained_shower', count=2,
                _kept=counted(row)[:2], neighborhoods=row['neighborhoods'][:2],
                fractions={k: np.column_stack([1.-f[:,1:3].sum(1), f[:,1:3]])
                           for k,f in row['fractions'].items()})


def compare(choice, leader, rows, particle):
    pair = beam_and_shower(leader, particle)
    if pair is None:
        return []
    light = nuisance(leader)
    if light is None:
        return []
    t = leader['_template']
    boundary = 1 + 2*len(leader['_transport'][0])
    phase = t.center[:,boundary-1:] + np.asarray(leader['clocks'])[t.time_groups[boundary-1:]]
    light = (*light[:1], phase, *light[2:])
    # The rest of the optical scene must remain in the fit. Only the
    # incoming track's two sections are reoptimized.
    candidates = []
    parts = (particle, particle)
    for row in rows:
        if row['count'] != 2 or tuple(row.get('particles', ())) != parts or '_transport' not in row:
            continue
        start = np.asarray(row['_transport'][1]).copy()
        if start.shape != (23,) or start[5] < .92:
            continue
        shares = row['fractions']['prompt'][:,1:]
        if independent_light(choice, shares):
            candidates.append((point(row, choice.event), start, shares.sum(1)))
    best = point(leader, choice.event)
    seeds = []
    accepted = None
    cap = np.minimum(choice.model.q,2.)
    previous = leader['fractions']['prompt'][:,1]
    required = .90*(cap @ previous)
    for _, start, beam in sorted(candidates, key=lambda entry: -entry[0]):
        if any(np.mean(np.abs(beam - old)) < .06 for old in seeds):
            continue
        seeds.append(beam)
        try:
            row = fit_joint(choice, parts, start, light, 'inelastic')
        except ValueError as exc:
            if str(exc) != 'Unphysical range':
                raise
            row = None
        if row is not None and row['count'] == 3 and counted(row) == ((1,), (3,), (5+pair[0],)):
            coverage = cap @ np.minimum(previous,row['fractions']['prompt'][:,1:3].sum(1))
            if coverage >= required:
                candidate = counted_without_shared_companion(choice, row, 5+pair[0], 5+pair[1])
                merit = point(row, choice.event)
                if candidate is not None and merit > best:
                    accepted, best = candidate, merit
        if len(seeds) >= 3:
            break
    return [] if accepted is None else [accepted]
