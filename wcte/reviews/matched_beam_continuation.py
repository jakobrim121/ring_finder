"""Replace competing beam light with a finite trajectory through a resolved bend."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from elastic_changes import ElasticPath
from matched_elastic_light import matched_light
from matched_light_fields import background_blocks, counted
from simultaneous_turns import fit_joint, point
from wcte.counting import track_counting


class BoundedTurn(ElasticPath):
    def full(self, coordinates):
        physical, jacobian, margins, slopes = super().full(coordinates)
        a, b = physical[3:6], physical[12:15]
        da, db = jacobian[3:6], jacobian[12:15]
        limit = track_counting.get().merge_cosine - 1.e-6
        return physical, jacobian, np.r_[margins, limit-a@b], np.vstack([slopes, -(b@da+a@db)])


def candidates(choice, leader, records, particle):
    capped = np.minimum(choice.model.q, 2.)
    background = leader['fractions']['prompt'][:, 0]
    modules = choice.event.pmt_ids//100
    out = []
    for row in records:
        if (row['count'] != 2 or tuple(row.get('particles', ())) != (particle, particle)
                or '_transport' not in row or not all(r['gate_pmt_support'] >= 2.*choice.minimum for r in row['neighborhoods'])):
            continue
        start = np.asarray(row['parameters'])
        if start[5] < .92 or start[9]*start[10] < .04:
            continue
        beam = row['fractions']['prompt'][:,1:].sum(1)
        new = capped*np.minimum(beam, background)
        mass = new.sum()
        if mass < 3.*choice.minimum or mass < .25*(capped@beam):
            continue
        by_module = np.bincount(modules, weights=new)
        if mass**2 >= 4.*(by_module @ by_module):
            out.append((mass, point(row, choice.event), start, beam))
    return sorted(out, key=lambda row:(-row[0],-row[1]))


def matched_scene(choice, row, beam):
    capped = np.minimum(choice.model.q, 2.)
    existing = capped[:, None]*row['fractions']['prompt'][:,1:]
    groups = counted(row)
    affected = (beam @ existing) >= .42*np.maximum(1.e-20, existing.sum(0))
    remove = [group for i,group in enumerate(groups) if affected[i]]
    retained = [group for i,group in enumerate(groups) if not affected[i]]
    receivers = choice.model.ix
    rates = row['_rates'][receivers]
    total = np.maximum(1.e-20, rates.sum(1))
    for block in background_blocks(row):
        intensity = capped*rates[:,block.columns].sum(1)/total
        if float(beam@intensity) >= .52*max(1.e-20, intensity.sum()):
            remove.append(tuple(block.columns))
    if not remove:
        return None
    base = dict(row, _kept=tuple(remove))
    soft, selected = matched_light(base, replace_all=True, regenerate_wall=True, retained_columns=True)
    ids = {int(c): i for i,c in enumerate(selected)}
    if any(c not in ids for group in retained for c in group):
        return None
    outside = tuple(tuple(ids[c] for c in group) for group in retained)
    return (*soft[:6], outside, soft[7]), np.flatnonzero(~affected)


def preserve(choice, leader, contender, external):
    if not len(external):
        return True
    capped = np.minimum(choice.model.q, 2.)
    former = leader['fractions']['prompt'][:, external+1]
    current = contender['fractions']['prompt'][:,1:]
    overlap = np.einsum('ijk,i->jk', np.minimum(former[:,:,None], current[:,None,:]), capped)
    rel = overlap / np.maximum(1.e-20, (capped @ former)[:,None])
    old, new = linear_sum_assignment(-rel)
    return len(old) == len(external) and min(rel[old,new]) >= .85


def compare(choice, leader, records, beam_anchor, particle):
    from indirect_light import extend

    if (beam_anchor is None or beam_anchor[0] is None or beam_anchor[3]['count'] != 1
            or not 1 <= leader['count'] <= 4 or '_template' not in leader):
        return []
    if not .03 <= track_counting.get().merge_angle_rad <= .30:
        return []
    anchor = np.asarray(beam_anchor[1]['parameters'])
    hypotheses = candidates(choice, leader, records, particle)
    scene = None
    for _, _, start, beam in hypotheses[:3]:
        scene = matched_scene(choice, leader, beam)
        if scene is not None:
            break
    if scene is None:
        return []
    soft, external = scene
    options = []
    trials = (
        ('smooth_beam_with_matched_light', (particle,), anchor, True, None),
        ('beam_turn_with_matched_light', (particle,particle), start, True, BoundedTurn),
        ('beam_loss_with_matched_light', (particle,particle), start, 'inelastic', None),
    )
    for label, parts, seed, rule, chart in trials:
        row = fit_joint(choice, parts, seed, soft, rule, elastic_chart=chart)
        if row is None or not preserve(choice, leader, row, external):
            continue
        row['label'] = label
        options.append(row)
    if options and '_wall_return_start' in leader:
        best = max(options, key=lambda row: point(row, choice.event))
        reflected = extend(choice, best)
        if reflected is not None and preserve(choice, leader, reflected, external):
            options.append(reflected)
    return options
