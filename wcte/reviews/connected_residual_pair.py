"""Refit two measured pion contours as a charged path born in the water."""

from itertools import permutations

import numpy as np

from beam_window_light import crosses_hardware
from chain_sources import paths
from charge_starts import recoil_start
from coupled_model import Model
from receiver_dispersion import rescore
from retained_section_lepton import pulse_share
from simultaneous_turns import fit_joint, point
from source import trajectory
from wcte.counting import track_counting


def detached_model(event, background, particles, order):
    model = Model(event.pmt_ids, event.charges_pe, background, particles, 4, order)
    model.delta_scale = 0.
    return model


def pairs(choice, records):
    """Collect nearby paths with distinct measured PMT ownership."""
    candidates = []
    for row in records:
        if row['count'] != 1 or row.get('daughter_particle') != 'pion' or 'daughter_path' not in row:
            continue
        path = np.asarray(row['daughter_path'])
        light = row['fractions']['prompt'][:, 1]
        charge = choice.q @ light
        if charge >= 1.25 * choice.minimum:
            candidates.append((float(charge), path, light))
    paths_found = []
    for charge, path, light in sorted(candidates, key=lambda value: -value[0]):
        if any(np.linalg.norm(path[:3]-old[:3]) < .065 and path[3:6] @ old[3:6] > .98
               for _, old, _ in paths_found):
            continue
        paths_found.append((charge, path, light))
    starts = []
    for a, b in permutations(paths_found, 2):
        first, second = a[1], b[1]
        if first[3:6] @ second[3:6] >= track_counting.get().merge_cosine:
            continue
        end = trajectory(first, np.ones(1))[0][0] / 1000.
        separation = np.linalg.norm(end-second[:3])
        common = choice.q @ np.minimum(a[2], b[2])
        if separation < .17 and common < .30 * min(a[0], b[0]):
            starts.append((separation, a, b))
    return sorted(starts, key=lambda value: value[0])[:2]


def retained_light(choice, incumbent, first, second):
    """Retain the bounded light sources outside the proposed joined path."""
    template = incumbent['_template']
    selected = []
    covered = np.minimum(1., first + second)
    for group in sorted(template.limits):
        columns = np.flatnonzero(template.intensity_groups == group)
        if not len(columns) or 0 in columns:
            continue
        measured = choice.q * sum(pulse_share(choice, incumbent, c) for c in columns)
        if measured @ covered <= .25 * measured.sum():
            selected.extend(columns.tolist())
    columns = np.asarray(selected, dtype=int)
    amplitude, ag = np.unique(template.intensity_groups[columns], return_inverse=True)
    clock, tg = np.unique(template.time_groups[columns - 1], return_inverse=True)
    center = template.center[:, columns - 1] + np.asarray(incumbent['clocks'])[clock][tg]
    limits = {j + 2:template.limits[old] for j, old in enumerate(amplitude)}
    return incumbent['_rates'][:, columns], center, tg, ag, limits, 6 * len(amplitude), (), template.shapes[columns]


def measured_pair(choice, incumbent, candidate):
    if candidate['count'] != 2:
        return False
    fractions = candidate['fractions']['prompt'][:, 1:]
    modules = choice.event.pmt_ids // 100
    for assigned in fractions.T:
        charge = choice.q * assigned
        by_module = np.bincount(modules, weights=charge)
        weight = charge.sum()
        if (weight < 1.5 * choice.minimum or np.count_nonzero(assigned >= .5) < choice.minimum
                or weight * weight < 3. * (by_module @ by_module)):
            return False
    charge = candidate['charge_by_module'] - incumbent['charge_by_module']
    joint = candidate['joint_by_module'] - incumbent['joint_by_module']
    evidence = 2. * (.65 * charge + .35 * joint)
    strongest = int(np.argmax(evidence))
    gain = point(candidate, choice.event) - point(incumbent, choice.event)
    return (gain - max(0.,evidence[strongest]) >= np.log(max(2,len(choice.q)))
            and charge.sum() > charge[strongest] and joint.sum() > joint[strongest])


def compare(choice, incumbent, records, incoming_particle):
    """Require two resolved fit sections and penalized evidence across modules."""
    if (incoming_particle not in ('pion', 'proton') or incumbent['count'] != 0 or not incumbent.get('_shower_sites')
            or choice.q.sum() < 4. * choice.minimum):
        return []
    candidates = pairs(choice, records)
    if not candidates:
        return []
    parts = ('pion', 'pion')
    model = detached_model(choice.event, choice.model.bg, parts, 8)
    for _, first, second in candidates:
        soft = retained_light(choice, incumbent, first[2], second[2])
        if not soft[0].shape[1]:
            continue
        x = np.r_[first[1], second[1][3:], np.log(model.response), np.log(max(1.,.2*model.total))]
        start = recoil_start(model, x)
        if start is None:
            continue
        row = fit_joint(choice,parts,start,soft,False,model_factory=detached_model)
        if row is None or any(crosses_hardware(path) for path, _ in paths(row['parameters'][:-2])):
            continue
        row, = rescore(choice, [row])
        if measured_pair(choice, incumbent, row):
            return [dict(row, label='connected_detached_pions')]
    return []
