"""Compare previously unassigned entrance light with a finite beam prefix."""

from functools import lru_cache

import numpy as np

from beam_endpoint_grid import library
from beam_prefix import fit_prefix
from light_competition import Template
from photon_partition import photon_numbers
from simultaneous_turns import point
from visible_charge_comparison import added_ring


@lru_cache(maxsize=2)
def aperture_paths(particle):
    from staged_physics.primary import Aperture
    from value_only_receiver import receiver_values
    from wctering.likelihood.geometry import active_geometry

    active, base = library(particle)
    _, positions, normals = active_geometry()
    aperture = Aperture()
    angle = 2. * np.pi * np.arange(6) / 6. - np.pi / 2.
    positions_xy = .72 * aperture.radius * np.column_stack([np.cos(angle), np.sin(angle)])
    all_paths = list(base)
    for path, _ in base:
        if path[9] * path[10] > .75:
            continue
        for xy in positions_xy:
            candidate = path.copy()
            candidate[:2] = xy
            length = candidate[9] * candidate[10] * 1000.
            shape = length * receiver_values(positions, normals, candidate, 3, particle).sum(0)
            if shape.sum() > 1.e-12:
                all_paths.append((candidate, shape))
    return active, tuple(all_paths)


def starts(choice, trial, particle):
    from wctering.seeding.coherent_timing import C, N_GROUP

    m = choice.model
    t = trial['_template']
    active, entries = aperture_paths(particle)
    if not entries or not np.array_equal(active, m.active):
        return []
    beams = np.asarray([x[1] for x in entries]) * m.response
    rates = trial['_rates']
    kept = trial.get('_kept', t.core_groups)
    observed = {c for g in kept for c in g}
    recorded = trial['fractions']['prompt']
    q = photon_numbers(m.q)
    in_gate = (choice.selection.time >= choice.selection.gate[0]) & (choice.selection.time < choice.selection.gate[1])
    eta = beams[:, m.ix] / (beams[:, m.ix] + .45)
    share = np.maximum(0., recorded[:, 0])
    residual = eta @ (q * in_gate * share)
    total = beams.sum(1)
    total_prompt = eta @ choice.q
    overlaps = np.stack([(2. * np.minimum(eta, g) @ choice.q) /
                         np.maximum(1.e-10, total_prompt + g @ choice.q) for g in recorded[:, 1:].T])
    eligible = (residual >= choice.minimum) & (total <= 1.45 * m.total) & (overlaps.max(0) < .70)
    if not eligible.any():
        return []
    bank = np.flatnonzero(eligible)
    choices = [np.empty(0, int)]
    for uid in t.limits:
        use = np.flatnonzero(t.intensity_groups == uid)
        if len(use) == 0 or 0 in use or set(use) & observed:
            continue
        clock = np.unique(t.time_groups[use - 1])
        if len(clock) == 1 and np.array_equal(use, 1 + np.flatnonzero(t.time_groups == clock[0])):
            choices.append(use)
    current = rates.sum(1)
    reference = m.obs.score(current, m.ix)[0]
    paths = np.asarray([entries[i][0] for i in bank])
    midpoint = paths[:, :3] + .5 * (paths[:, 9] * paths[:, 10])[:, None] * paths[:, 3:6]
    light_time = (N_GROUP / C) * np.linalg.norm(m.pos[m.ix][None] - 1000. * midpoint[:, None], axis=2)
    measured = choice.selection.time[None] - light_time
    evidence = eta[bank] * (choice.q * in_gate * share)[None]
    offset = (measured * evidence).sum(1) / np.maximum(1.e-10, evidence.sum(1))
    coherent = np.exp(-.5 * ((measured - offset[:, None]) / 1.8)**2)
    timed_strength = (evidence * coherent).sum(1)
    options = []
    for use in choices:
        rest = np.maximum(1.e-20, current - rates[:, use].sum(1))
        degrees = 6 if len(use) else 0
        exact = np.array([m.obs.score(rest + beams[i], m.ix)[0] for i in bank])
        for j in np.argsort(-(exact + .35 * timed_strength))[:3]:
            score = 2. * (exact[j] - reference) + degrees * np.log(len(q))
            options.append((score, paths[j], use))
    return [r for r in sorted(options, key=lambda row: -row[0]) if r[0] >= -4. * np.log(len(q))][:2]


def fit(choice, trial, particle, start, remove):
    from observable_electron_turns import electron_fields
    from physical_pulse import components

    old = trial['_template']
    existing = trial['_rates']
    cols = np.setdiff1d(np.arange(existing.shape[1]), remove)
    fixed = existing[:, cols]
    result, _ = fit_prefix(choice.event, particle, fixed.sum(1), start=start)
    if result is None:
        return None
    beam, state = result
    field, wave = components(choice.event, beam, state, separate_knockon=True, all_receivers=True)
    light = field[:, 1:]
    mass = light.sum(0)
    if mass[0] < 2.:
        return None
    mapping = {c: j for j, c in enumerate(cols)}
    kept = tuple(tuple(mapping[c] for c in g) for g in trial.get('_kept', old.core_groups))
    arc = len(cols)
    gain, ag = np.unique(old.intensity_groups[cols], return_inverse=True)
    timer, tg = np.unique(old.time_groups[cols[1:] - 1], return_inverse=True)
    limits = {j: old.limits[g] for j, g in enumerate(gain) if g in old.limits}
    response = np.exp(state['parameters'][-2])
    limits[len(gain)] = tuple(mass.sum() * np.exp(beam.bounds[-2]) / response)
    history = old.center[:, cols[1:] - 1] + np.asarray(trial['clocks'])[timer][tg]
    # The measured charged prefix has the same aperture, water transport and
    # stopping-tail law as an incoming-only fit. The other prompt fields stay.
    template = Template('entrance_beam_prefix', np.vstack([old.shapes[cols], light.T / np.maximum(1.e-20, mass[:, None])]),
                        np.column_stack([history, wave]), np.r_[fixed.sum(0), mass], (*kept, (arc,)),
                        np.r_[tg, np.full(2, len(timer))], old.dimensions + beam.dimension - 6 * bool(len(remove)),
                        limits, np.r_[ag, np.full(2, len(gain))])
    r = choice.fit(template, iterations=22)
    if r is None or any(p['gate_pmt_support'] < choice.minimum for p in r['neighborhoods']):
        return None
    if r['neighborhoods'][-1]['gate_pmt_support'] < 2. * choice.minimum:
        evidence = added_ring(trial['fractions']['prompt'], r['fractions']['prompt'],
                              choice.model.q, choice.event.pmt_ids // 100)
        if evidence['index'] == r['count'] - 1 and evidence['fresh_capped_pe'] < choice.minimum:
            return None
    r['_electron_paths'] = [(tuple(mapping[c] for c in g), p) for _, g, p in electron_fields(trial)
                            if all(c in mapping for c in g)]
    r['_kept'] = template.core_groups
    r['scattering_cost'] = trial.get('scattering_cost', 0.)
    return r


def compare(choice, records, particle):
    leader = max(records, key=lambda r: point(r, choice.event))
    if leader['count'] not in (1, 2):
        return []
    r = leader.get('_transport')
    if r is not None and r[0][0] == particle and any(1 in g for g in leader.get('_kept', ())):
        return []
    proposals = []
    for _, start, remove in starts(choice, leader, particle):
        row = fit(choice, leader, particle, start, remove)
        if row is not None:
            proposals.append(row)
    return proposals
