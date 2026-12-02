"""Test a curved beam trajectory when a bright pair nearly fits one ring."""

import numpy as np


def matches(charge, before, candidate, threshold, retention):
    if candidate['count'] != 1:
        return False
    one = candidate['fractions']['prompt'][:, 1]
    shared = np.minimum(before, one[:, None])
    if np.any(charge @ shared < retention * (charge @ before)):
        return False
    total = before.sum(1)
    return 2. * (charge @ np.minimum(one, total)) >= threshold * (charge @ (one + total))


def entrance_start(result, incoming, port):
    state = result.get('_transport')
    if state is None:
        return None
    pieces, x = state
    if set(pieces) != {incoming} or len(pieces) > 3 or abs(x[2] - port.z) > .015 or x[5] < .90:
        return None
    path = x[:12].copy()
    if len(pieces) > 1:
        travel = x[9:-2:9] @ x[10:-2:9]
        path[6:9] = 0.
        path[9] = max(path[9], 1.01 * travel)
        path[10] = travel / path[9]
    return np.r_[path, x[-2:]]


def genuine_improvement(choice, incumbent, candidate, before, capped, log_hits):
    from simultaneous_turns import point

    if not matches(capped, before, candidate, .95, .98):
        return False
    charge = candidate['charge_by_module'] - incumbent['charge_by_module']
    joint = candidate['joint_by_module'] - incumbent['joint_by_module']
    gains = 2. * (.65 * charge + .35 * joint)
    delta = point(candidate, choice.event) - point(incumbent, choice.event)
    return bool(delta >= log_hits and delta > gains.max(initial=0.) and charge.sum() >= 0.
                and (joint - charge).sum() > 0.)


def compare(choice, incumbent, records, incoming):
    if (incoming not in ('pion', 'proton') or incumbent['count'] != 2
            or incumbent.get('visible_charge_credit') or incumbent.get('resolved_ring_credit')
            or incumbent.get('electron_turn_posterior')):
        return []
    from beam_window_light import crosses_hardware
    from chain_sources import paths
    from entrance_track import Aperture
    from indirect_light import extend
    from receiver_dispersion import rescore
    from simultaneous_turns import fit_joint, nuisance, point
    from smooth_beam_core import SmoothChart, make_model

    capped = np.minimum(choice.q, 2.)
    before = incumbent['fractions']['prompt'][:, 1:]
    if np.min(capped @ before) < 2. * choice.minimum:
        return []
    log_hits = np.log(max(2, len(capped)))
    baseline = point(incumbent, choice.event)
    nearby = [r for r in records if r['count'] == 1 and point(r, choice.event) >= baseline - 2. * log_hits
              and matches(capped, before, r, .94, .96)]
    if not nearby:
        return []
    port = Aperture()
    proposals = []
    for row in sorted(nearby, key=lambda candidate: -point(candidate, choice.event)):
        start = entrance_start(row, incoming, port)
        if start is None or any(np.max(np.abs(start - previous)) < .05 for previous, _ in proposals):
            continue
        soft = nuisance(row)
        if soft is not None and not soft[6]:
            proposals.append((start, soft))
        if len(proposals) == 2:
            break
    if not proposals:
        return []

    def model_factory(event, background, parts, order):
        return make_model(event, background, parts[0], order)

    built = []
    parts = (incoming, incoming)
    for start, soft in proposals:
        def smooth_chart(model, parameters):
            return SmoothChart(model, start)

        model = model_factory(choice.event, choice.model.bg, parts, 4)
        try:
            original = smooth_chart(model, None)
            seed = original.full(original.initial)[0]
            row = fit_joint(choice, parts, seed, soft, True, elastic_chart=smooth_chart,
                            model_factory=model_factory)
        except ArithmeticError:
            continue
        if row is None or row['count'] != 1 or any(crosses_hardware(p) for p, _ in paths(row['parameters'][:-2])):
            continue
        alternatives = [r for r in (row, extend(choice, row)) if r is not None and r['count'] == 1]
        built.extend(dict(r, label='continuous_aperture_' + r['label']) for r in rescore(choice, alternatives)
                     if genuine_improvement(choice, incumbent, r, before, capped, log_hits))
    return [max(built, key=lambda row: point(row, choice.event))] if built else []
